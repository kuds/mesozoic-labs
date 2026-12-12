"""Extract the training and handoff evidence from local SB3 final pairs without unpickling them."""

import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile


def digest(path):
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def record(path):
    stage = path.parent.parent
    config = json.loads((stage / "stage_config.json").read_text())
    with ZipFile(path) as archive:
        data = json.loads(archive.read("data"))
    run = config["run"]
    entry = dict(
        stage=config["name"],
        algorithm=config["algorithm"],
        seed=data["seed"],
        steps=data["num_timesteps"],
        cumulative_updates=data["_n_updates"],
        recipe=run["hyperparameters_sha256"],
        parent=run.get("parent_checkpoint_sha256"),
        task=data["mesozoic_task_fingerprint"]["task_sha256"],
        checkpoint=digest(path),
        normalization=digest(path.with_name(path.stem + "_vecnorm.pkl")),
        mirror=data.get("mesozoic_symmetry"),
        neutralized=data.get("mesozoic_task_lineage", {}).get("zeroed_command_parameters", []),
        entropy=data["ent_coef"],
        ramp=data.get("mesozoic_cruise_ramp"),
    )
    if (entry["seed"], entry["steps"], entry["task"]) != (
        run["seed"],
        run["timesteps"],
        config["task_fingerprint"]["task_sha256"],
    ):
        raise ValueError(f"Training metadata mismatch in {stage}")
    choice = path.parent / "handoff_choice.json"
    if choice.exists():
        handoff = json.loads(choice.read_text())
        final = next(row for row in handoff["candidates"] if row["name"] == path.stem)
        if (entry["checkpoint"], entry["normalization"]) != (final["checkpoint_sha256"], final["normalization_sha256"]):
            raise ValueError(f"Scored pair mismatch in {stage}")
        entry["handoff"] = dict(
            gate=handoff["gate_sha256"],
            selected=handoff["selected"],
            final_passed=final["passed"],
            families=final.get("families"),
        )
    return entry


if __name__ == "__main__":
    runs = Path(sys.argv[1])
    pairs = {path.parent.parent.name: record(path) for path in sorted(runs.glob("*/models/*_final.zip"))}
    for seed in (42, 44):
        stock, trial = pairs[f"stock_{seed}"], pairs[f"trial_{seed}"]
        if not (
            stock["seed"] == trial["seed"] == seed
            and stock["parent"] == trial["parent"] == pairs["hold"]["checkpoint"]
            and stock["steps"] == trial["steps"] == 8192
            and stock["task"] != trial["task"]
            and stock["recipe"] == trial["recipe"]
        ):
            raise ValueError(f"Unmatched run for seed {seed}")
    print(json.dumps(pairs, indent=2, allow_nan=False))
