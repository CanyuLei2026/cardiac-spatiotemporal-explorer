"""Reuse frozen windows, and report validation-only follow-up comparisons."""
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path


def prepare(parent, root, config_path):
    config = json.loads(config_path.read_text())
    previous = json.loads((parent/"config.json").read_text())
    # Ensure reuse is an exact data/normalization/budget comparison.
    for key in ["trainCases", "validationCase", "testCase", "seed", "dataSeed", "epochs",
                "batchSize", "weightDecay", "contextDropout", "threshold", "evaluationStride", "validationPointLimit"]:
        if config[key] != previous[key]:
            raise ValueError(f"Inconsistent parent setting: {key}")
    if not config["validationOnly"]:
        raise ValueError("This follow-up must be validation-only")
    root.mkdir(parents=True, exist_ok=False)
    (root/"config.json").write_text(json.dumps(config, indent=2))
    provenance = {"parentRun": str(parent.resolve()), "files": {},
        "purpose": "Lower LR for GRU/Transformer; temporal readout and receptive-field ablations for CNN.",
        "selection": "Compare minimum validation cross-entropy, with F1/AP reported; fixed threshold 0.5.",
        "limitations": "One seed; CNN capacity changes; case_0006 has already been evaluated in the initial suite.",
        "testEvaluation": "Not scheduled; no test labels or metrics used in this follow-up."}
    for filename in ["data.npz", "normalization.npz", "data_summary.json"]:
        source = (parent/filename).resolve(strict=True)
        (root/filename).symlink_to(source)
        provenance["files"][filename] = hashlib.sha256(source.read_bytes()).hexdigest()
    (root/"plan.json").write_text(json.dumps(provenance, indent=2))
    snapshot = root/"source"
    snapshot.mkdir()
    for name in ["models.py", "experiment.py", "followup.py", "followup_config.json", "run_hw4.slurm", "submit_followup.sh"]:
        shutil.copy2(Path(__file__).parent/name, snapshot/name)
    print(f"Prepared validation-only follow-up: {root}", flush=True)


def compare(root):
    plan = json.loads((root/"plan.json").read_text())
    parent = Path(plan["parentRun"])
    rows = []
    for directory, stage in [(parent, "initial"), (root, "followup")]:
        config = json.loads((directory/"config.json").read_text())
        for name in config["models"]:
            record = json.loads((directory/name/"results.json").read_text())
            v = record["validation"]
            rows.append({"stage": stage, "model": name,
                "learningRate": record.get("learningRate", config["learningRate"]),
                "bestEpoch": record["bestEpoch"], "parameters": record["parameters"],
                **{key:v[key] for key in ["loss", "accuracy", "precision", "recall", "f1", "averagePrecision"]}})
    rows.sort(key=lambda row:row["loss"])
    (root/"validation_comparison.json").write_text(json.dumps(rows, indent=2))
    with (root/"validation_comparison.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    print(json.dumps(rows,indent=2),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["prepare","compare"])
    p.add_argument("--run-dir",type=Path,required=True)
    p.add_argument("--parent",type=Path)
    p.add_argument("--config",type=Path,default=Path("training/hw4/followup_config.json"))
    a=p.parse_args()
    if a.stage=="prepare":prepare(a.parent,a.run_dir,a.config)
    else:compare(a.run_dir)
