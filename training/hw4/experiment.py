"""Prepare once, train four models, then evaluate all frozen models together."""
import argparse
import csv
import hashlib
import json
import platform
import random
import shutil
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import rankdata
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from training.data import (activation_frames, concatenate_cases, load_mat_case,
                           load_web_case, standardization, subset_case)
from training.hw4.models import ActivationClassifier


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False))


def validate_case(case):
    if not all(np.isfinite(a).all() for a in [case.points, case.signals, case.time]):
        raise ValueError(f"Nonfinite data: {case.case_id}")
    if not np.all(np.diff(case.time) > 0):
        raise ValueError(f"Nonincreasing time: {case.case_id}")
    return {"case": case.case_id, "points": len(case.points), "frames": len(case.time)}


def natural_windows(case, stride, limit, seed):
    validate_case(case)
    indices = np.arange(len(case.points))
    if limit and len(indices) > limit:
        indices = np.sort(np.random.default_rng(seed).choice(indices, limit, replace=False))
    frames = np.arange(39, len(case.time)-20, stride, dtype=np.int64)
    point_ids = np.repeat(indices, len(frames))
    frame_ids = np.tile(frames, len(indices))
    x = np.empty((len(point_ids), 44), dtype=np.float32)
    for start in range(0, len(x), 8192):
        stop = start + 8192
        points, times = point_ids[start:stop], frame_ids[start:stop]
        x[start:stop, :40] = case.signals[points[:, None], times[:, None] + np.arange(-39, 1)]
        x[start:stop, 40:43] = case.points[points]
        x[start:stop, 43] = times / (len(case.time)-1)
    activations = activation_frames(case.signals)[point_ids]
    y = ((activations > frame_ids) & (activations <= frame_ids+20)).astype(np.int64)
    return x, y, point_ids, frame_ids


def describe(x, y):
    return {"samples": len(y), "positiveCount": int(y.sum()), "positiveFraction": float(y.mean()),
            "negativeOnlyAccuracy": float(1-y.mean()), "features": x.shape[1]}


def prepare(args):
    config = json.loads(args.config.read_text())
    ids = config["trainCases"] + [config["validationCase"], config["testCase"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Cases must be disjoint")
    root = args.run_dir
    root.mkdir(parents=True, exist_ok=False)
    write_json(root/"config.json", config)
    write_json(root/"plan.json", {"prototype": args.smoke, "testCase": config["testCase"],
        "selection": "Minimum natural-validation cross-entropy; final model ranked on validation only.",
        "threshold": 0.5, "testSelection": "First available unused case after cases 0001-0005; fixed before model training.",
        "evaluation": "Uniform points and every 20th valid current frame, without label balancing.",
        "history": 40, "horizon": 20})
    source = root/"source"
    source.mkdir()
    for name in ["models.py", "experiment.py", "config.json", "run_hw4.slurm"]:
        shutil.copy2(Path(__file__).parent/name, source/name)
    if args.smoke:
        case = load_web_case(Path("public/data/case_0004"))
        train = [subset_case(case, np.arange(100), "smoke-train")]
        val = subset_case(case, np.arange(100, 130), "smoke-val")
        config["epochs"] = 2
        write_json(root/"config.json", config)
    else:
        directory = Path(config["dataDir"])
        train = [load_mat_case(directory/f"{case_id}.mat") for case_id in config["trainCases"]]
        val = load_mat_case(directory/f"{config['validationCase']}.mat")
        # Test audit checks only integrity and shapes, without scoring/selection.
        audit_test = load_mat_case(directory/f"{config['testCase']}.mat")
        write_json(root/"test_integrity.json", validate_case(audit_test))
        del audit_test
    audit = [validate_case(case) for case in train] + [validate_case(val)]
    tx, ty, sampling = concatenate_cases(train, config["dataSeed"])
    vx, vy, vp, vf = natural_windows(val, config["evaluationStride"], config["validationPointLimit"], config["dataSeed"])
    if args.smoke:
        tx, ty = tx[:128], ty[:128]
        vx, vy, vp, vf = vx[:128], vy[:128], vp[:128], vf[:128]
    mean, std = standardization(tx)
    np.savez(root/"normalization.npz", mean=mean, std=std)
    np.savez(root/"data.npz", train_x=(tx-mean)/std, train_y=ty,
             val_x=(vx-mean)/std, val_y=vy, val_points=vp, val_frames=vf)
    write_json(root/"data_summary.json", {"integrity": audit, "trainingSampling": sampling,
        "training": describe(tx, ty), "validation": describe(vx, vy)})
    print("Prepared:", root, describe(vx, vy), flush=True)


def loader(x, y, batch, shuffle=False, seed=7400):
    return DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), batch_size=batch,
                      shuffle=shuffle, generator=torch.Generator().manual_seed(seed), num_workers=0)


def metrics(labels, scores, loss):
    pred = scores >= .5
    pos = labels == 1
    tp, fp = int((pred & pos).sum()), int((pred & ~pos).sum())
    fn, tn = int((~pred & pos).sum()), int((~pred & ~pos).sum())
    precision, recall = tp/max(tp+fp, 1), tp/max(tp+fn, 1)
    npos, nneg = int(pos.sum()), int((~pos).sum())
    auc = float((rankdata(scores)[pos].sum()-npos*(npos+1)/2)/(npos*nneg)) if npos and nneg else None
    # Average precision at distinct score thresholds; ties share one threshold.
    order = np.argsort(-scores, kind="stable")
    sorted_scores, truth = scores[order], pos[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(scores)-1]
    positives = np.cumsum(truth)[ends]
    ap = float(np.sum(np.diff(np.r_[0, positives/npos]) * positives/(ends+1))) if npos else None
    return {"accuracy": (tp+tn)/len(labels), "precision": precision, "recall": recall,
            "f1": 2*precision*recall/max(precision+recall, 1e-12), "auroc": auc,
            "averagePrecision": ap, "loss": loss, "confusionMatrix": [[tn, fp], [fn, tp]],
            "sampleCount": len(labels), "positiveFraction": float(pos.mean()),
            "negativeOnlyAccuracy": nneg/len(labels), "threshold": .5}


@torch.no_grad()
def score(model, batches):
    model.eval()
    labels, scores = [], []
    total, count = 0., 0
    for x, y in batches:
        logits = model(x)
        total += nn.functional.cross_entropy(logits, y, reduction="sum").item()
        count += len(y)
        labels.append(y.numpy())
        scores.append(logits.softmax(1)[:, 1].numpy())
    labels, scores = np.concatenate(labels), np.concatenate(scores)
    return metrics(labels, scores, total/count), scores


def plot_history(history, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for ax, key, title in zip(axes, ["loss", "accuracy"], ["Cross-entropy", "Accuracy"]):
        for split in ["training", "validation"]:
            ax.plot([r["epoch"] for r in history], [r[split][key] for r in history], label=split)
        ax.set(xlabel="Epoch", ylabel=title)
        ax.grid(alpha=.2)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def train(args):
    root = args.run_dir
    config = json.loads((root/"config.json").read_text())
    name = config["models"][args.index]
    config["learningRate"] = config.get("modelLearningRates", {}).get(name, config["learningRate"])
    seed = config["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)
    with np.load(root/"data.npz") as data:
        tx, ty, vx, vy = [data[key] for key in ["train_x", "train_y", "val_x", "val_y"]]
    out = root/name
    out.mkdir(exist_ok=False)
    model = ActivationClassifier(name)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learningRate"], weight_decay=config["weightDecay"])
    train_batches = loader(tx, ty, config["batchSize"], True, seed)
    val_batches = loader(vx, vy, config["batchSize"])
    history, best = [], float("inf")
    started = time.perf_counter()
    for epoch in range(1, config["epochs"]+1):
        t0 = time.perf_counter()
        model.train()
        loss_sum, correct, count = 0., 0, 0
        for x, y in train_batches:
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()*len(y)
            correct += int((logits.argmax(1) == y).sum())
            count += len(y)
        val_metrics, _ = score(model, val_batches)
        row = {"epoch": epoch, "seconds": time.perf_counter()-t0,
               "training": {"loss": loss_sum/count, "accuracy": correct/count}, "validation": val_metrics}
        history.append(row)
        if val_metrics["loss"] < best:
            best = val_metrics["loss"]
            torch.save({"model": name, "modelState": model.state_dict(), "config": config,
                        "bestEpoch": epoch, "validation": val_metrics}, out/"best_model.pt")
        write_json(out/"history.json", history)
        print(f"{name} epoch={epoch}/{config['epochs']} train_loss={loss_sum/count:.5f} val_loss={val_metrics['loss']:.5f} val_f1={val_metrics['f1']:.4f} seconds={row['seconds']:.2f}", flush=True)
    saved = torch.load(out/"best_model.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(saved["modelState"])
    model.eval()
    # Standardized speed checks on the same CPU shape, independent of sampling.
    with torch.no_grad():
        example = torch.from_numpy(vx[:1])
        for _ in range(10): model(example)
        start = time.perf_counter()
        for _ in range(100): model(example)
        ms = (time.perf_counter()-start)*10
    write_json(out/"results.json", {"model": name, "bestEpoch": saved["bestEpoch"],
        "learningRate": config["learningRate"],
        "validation": saved["validation"], "trainingSeconds": time.perf_counter()-started,
        "parameters": sum(p.numel() for p in model.parameters()), "singleSampleCpuMs": ms,
        "hardware": platform.node(), "torch": torch.__version__, "threads": config["threads"],
        "latencyCaution": "Same input shape/procedure, but nodes may differ; rerun on one device for final latency comparison."})
    plot_history(history, out/"learning_curves.png")
    print("Completed training:", name, flush=True)


def evaluate(args):
    root = args.run_dir
    config = json.loads((root/"config.json").read_text())
    if config.get("validationOnly", False):
        raise ValueError("Test scoring is disabled for validation-only tuning runs")
    plan = json.loads((root/"plan.json").read_text())
    torch.set_num_threads(config["threads"])
    # Freeze validation-based ranking BEFORE loading or scoring test windows.
    records = [json.loads((root/name/"results.json").read_text()) for name in config["models"]]
    ranked = sorted(records, key=lambda r:r["validation"]["loss"])
    out = root/"test"
    out.mkdir(exist_ok=False)
    write_json(out/"selection.json", {"rankedOnValidation": [r["model"] for r in ranked],
                "selectedModel": ranked[0]["model"], "threshold": .5, "prototype": plan["prototype"]})
    if plan["prototype"]:
        case = load_web_case("public/data/case_0004")
        case = subset_case(case, np.arange(130, 160), "smoke-test")
    else:
        case = load_mat_case(Path(config["dataDir"])/f"{config['testCase']}.mat")
    x, y, points, frames = natural_windows(case, config["evaluationStride"], None, config["dataSeed"])
    if plan["prototype"]:
        x, y, points, frames = x[:128], y[:128], points[:128], frames[:128]
    with np.load(root/"normalization.npz") as norm:
        x = (x-norm["mean"])/norm["std"]
    write_json(out/"data_summary.json", {"integrity": validate_case(case), **describe(x,y)})
    batches = loader(x,y,config["batchSize"])
    comparison = []
    for record in records:
        name = record["model"]
        path = root/name/"best_model.pt"
        saved = torch.load(path,map_location="cpu",weights_only=False)
        model = ActivationClassifier(name)
        model.load_state_dict(saved["modelState"], strict=True)
        scores, probability = score(model,batches)
        result = {"model":name, "metrics":scores,"bestEpoch":saved["bestEpoch"],
                  "checkpointSHA256":hashlib.sha256(path.read_bytes()).hexdigest()}
        write_json(out/f"{name}_metrics.json",result)
        np.savez_compressed(out/f"{name}_predictions.npz", pointIndex=points,frame=frames,label=y,probability=probability)
        # Deterministic first examples, including errors, not just successful cases.
        examples = {}
        pred = probability >= .5
        for kind, mask in [("truePositive",(y==1)&pred),("falsePositive",(y==0)&pred),
                           ("falseNegative",(y==1)&~pred),("trueNegative",(y==0)&~pred)]:
            examples[kind] = [{"point":int(points[i]),"frame":int(frames[i]),"label":int(y[i]),
                               "probability":float(probability[i])} for i in np.flatnonzero(mask)[:5]]
        write_json(out/f"{name}_examples.json",examples)
        fig, ax = plt.subplots(figsize=(4,4))
        matrix = scores["confusionMatrix"]
        ax.imshow(matrix,cmap="Blues")
        for i in range(2):
            for j in range(2): ax.text(j,i,str(matrix[i][j]),ha="center",va="center")
        ax.set(xticks=[0,1],yticks=[0,1],xlabel="Predicted",ylabel="Actual",title=name)
        fig.tight_layout(); fig.savefig(out/f"{name}_confusion.png",dpi=160); plt.close(fig)
        comparison.append({"model":name,"parameters":record["parameters"],**{k:v for k,v in scores.items() if k!="confusionMatrix"}})
        print(json.dumps(result),flush=True)
    write_json(out/"comparison.json",comparison)
    with (out/"comparison.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(comparison[0]))
        writer.writeheader(); writer.writerows(comparison)
    print("Completed test suite:",out,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["prepare","train","evaluate"])
    parser.add_argument("--run-dir",type=Path,required=True)
    parser.add_argument("--config",type=Path,default=Path("training/hw4/config.json"))
    parser.add_argument("--index",type=int,choices=range(4),default=0)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    {"prepare":prepare,"train":train,"evaluate":evaluate}[args.stage](args)


if __name__=="__main__":
    main()
