"""Assemble the validation-selected checkpoints without modifying prior runs."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


def prepare(initial, followup, output):
    initial, followup = initial.resolve(), followup.resolve()
    config = json.loads((initial/"config.json").read_text())
    later = json.loads((followup/"config.json").read_text())
    for key in ["trainCases", "validationCase", "testCase", "seed", "dataSeed", "epochs",
                "batchSize", "weightDecay", "contextDropout", "threshold", "evaluationStride"]:
        if config[key] != later[key]:
            raise ValueError(f"Inconsistent evaluation setting: {key}")
    if (initial/"normalization.npz").read_bytes() != (followup/"normalization.npz").read_bytes():
        raise ValueError("Normalization differs between experiment runs")
    sources = {"mlp": initial/"mlp", "cnn_dilated_position": followup/"cnn_dilated_position",
               "gru": initial/"gru", "transformer": initial/"transformer"}
    checkpoints = {}
    for name, source in sources.items():
        path = source/"best_model.pt"
        record = json.loads((source/"results.json").read_text())
        if record["model"] != name:
            raise ValueError(f"Unexpected model: {source}")
        checkpoints[name] = {"source": str(path), "bestEpoch": record["bestEpoch"],
            "validationLoss": record["validation"]["loss"],
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    output.mkdir(parents=True, exist_ok=False)
    config.update(models=list(sources), validationOnly=False)
    (output/"config.json").write_text(json.dumps(config, indent=2))
    (output/"plan.json").write_text(json.dumps({
        "prototype": False, "checkpoints": checkpoints,
        "selection": "CNN structure selected using validation loss; retain original lr=0.0003 GRU/Transformer and MLP.",
        "threshold": 0.5,
        "limitation": "case_0006 was unseen for the first suite, but has now been evaluated. This follow-up test is exploratory, not a new untouched test.",
        "fitting": "No training, score calibration, or threshold tuning in this evaluation."}, indent=2))
    (output/"normalization.npz").symlink_to(initial/"normalization.npz")
    for name, source in sources.items():
        (output/name).symlink_to(source)
    snapshot = output/"source"
    snapshot.mkdir()
    for name in ["models.py", "experiment.py", "prepare_final_test.py", "run_hw4.slurm"]:
        shutil.copy2(Path(__file__).parent/name, snapshot/name)
    print(f"Prepared frozen final comparison: {output}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--initial", type=Path, required=True)
    p.add_argument("--followup", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    prepare(a.initial, a.followup, a.output)
