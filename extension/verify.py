"""Check every supplementary gate and unit, optionally repeating training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from aft.model import evaluate
from aft.storage import fingerprint, load_unit, sha
from aft.tasks import panels
from aft.verify import inspect_evidence, same
from extension.extract import MODEL_DIGEST, REVISION
from extension.readout import FEATURES, DigitProjection, check_table, variant
from extension.study import ACTIONS, AGE, START, simulate


def check_gate(folder):
    spec = json.loads((folder / "gate.json").read_text())
    same(spec["features"], sha(FEATURES), "feature file changed")
    same(spec["llama_cpp"], REVISION, "runtime changed")
    same(spec["model_sha256"], MODEL_DIGEST, "model changed")
    same(
        spec["protocol"],
        sha(Path(__file__).with_name("protocol.md")),
        "protocol changed",
    )
    for i, row in enumerate(spec["attempts"]):
        same(row["warm"], (0, 4, 12, 24, 48)[i], "schedule order")
        same([r["seed"] for r in row["seeds"]], list(range(401, 409)), "gate seeds")
        gains = [r["after"]["target"] - r["before"]["target"] for r in row["seeds"]]
        same(float(np.mean(gains)), row["gain"], "clean gain")
        passes = bool(np.mean(gains) >= 0.1 and sum(v > 0 for v in gains) >= 6)
        same(passes, row["passed"], "clean gate")
        if passes:
            same(len(spec["attempts"]), i + 1, "continued after gate")
            same(spec["design"]["warm_steps"], row["warm"], "wrong schedule")
    if not spec["attempts"][-1]["passed"] and (
        len(spec["attempts"]) != 5 or "design" in spec
    ):
        raise ValueError("incomplete gate")
    return spec


def verify_unit(folder, spec):
    data = load_unit(folder)
    d = variant(data["task"], spec["design"]["warm_steps"])
    same(data["features"], spec["features"], "backbone outputs")
    same(data["rates"], [v["p"] for v in spec["schedule"]], "rates")
    if (
        data["design"] != spec["design"]
        or data["phase"] != "extension"
        or data["split"] != "test"
    ):
        raise ValueError("different plan")
    refs = panels(d.task, "test", data["size"])
    inspect_evidence(folder, data, d, refs, (AGE,), audit=False)
    rows = data["rows"]
    same(len(rows), 4 + 3 * 20 + 2 * len(ACTIONS) * 12, "branch count")
    grouped = {}
    with np.load(folder / "states.npz", allow_pickle=False) as z:
        for key in z.files:
            name, k = key.split("/", 1)
            grouped.setdefault(name, {})[k] = z[key]
    for label, group in grouped.items():
        same(fingerprint(group), data["checkpoints"][label], label)
        if label.endswith("_end") or "." in label:
            path = label.removesuffix("_end")
            latest = next(r for r in reversed(rows) if r["path"] == path)
            net = DigitProjection()
            net.load_state_dict({"offset": torch.from_numpy(group["model.offset"])})
            scores, _ = evaluate(net, d.task, data["seed"], "test", data["size"])
            for field, v in scores.items():
                same(latest[field], v, label + " terminal " + field)
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--retrain-first", action="store_true")
    args = p.parse_args()
    check_table()
    for task, first in START.items():
        folder = args.root / task
        spec = check_gate(folder)
        if "design" not in spec:
            print(task, "all clean schedules failed", flush=True)
            continue
        for seed in range(first, first + 12):
            data = verify_unit(folder / str(seed), spec)
            same(data["seed"], seed, "wrong seed")
            same(data["task"], task, "wrong task")
            if seed == first and args.retrain_first:
                with TemporaryDirectory(dir=args.root) as temp:
                    dest = Path(temp) / "fresh"
                    simulate(spec, seed, dest)
                    if load_unit(dest) != data:
                        raise ValueError("different unit on retrain")
            print(task, seed, "verified", flush=True)


if __name__ == "__main__":
    main()
