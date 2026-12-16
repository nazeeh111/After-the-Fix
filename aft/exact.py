"""Sensitivity check for sampling noise, separate from the registered outcomes.

The unique correct trace has a known path probability. At a saved checkpoint
we can integrate the sampling distribution exactly on the fixed panel, without
feeding the reference into any update or changing the primary estimand.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from .analyze import interval, table
from .model import TraceNet, address
from .policy import DELAYS, EXCHANGES, FAULTS, FIXED, GENERATORS, HORIZON, START
from .run import ROOT, seeds
from .storage import load_unit
from .tasks import panels


def probability(task, x, truth, distribution):
    prev = np.column_stack((x[:, 0], truth[:, :-1]))
    ids = address(task, x[:, 1:], prev, np.arange(truth.shape[1]) == 0)
    return distribution[ids, truth].prod(axis=1)


def checkpoint_stats(folder):
    data = load_unit(folder)
    task = data["task"]
    _, x, y = panels(task, data["split"], data["size"])["target"]
    net = TraceNet(data["design"]["kind"])
    obs = {(r["path"], r["t"]): r for r in data["rows"]}
    prefix = data["design"]["prefix"]
    labels = {}
    for fault in ("clean", *FAULTS):
        for delay in DELAYS:
            labels[f"{fault}_{delay}"] = (fault, prefix + delay)
        labels[f"{fault}_end"] = (fault, prefix + max(DELAYS) + HORIZON)
    for fault in FAULTS:
        for delay in DELAYS:
            for arm in (*FIXED, *EXCHANGES, *GENERATORS):
                name = f"{fault}.{delay}.{arm}"
                if name in data["checkpoints"]:
                    labels[name] = (name, prefix + delay + HORIZON)
    result = []
    with np.load(folder / "states.npz", allow_pickle=False) as z:
        for label, key in labels.items():
            net.load_state_dict(
                {
                    k: torch.from_numpy(z[label + "/model." + k])
                    for k in net.state_dict()
                }
            )
            p = probability(task, x, y, net.table(task))
            exact = float(p.mean())
            score = obs[key]["target"]
            result.append(
                {
                    "task": task,
                    "seed": data["seed"],
                    "state": label,
                    "exact": exact,
                    "draw": score,
                    "error": score - exact,
                    "conditional_se": float(np.sqrt((p * (1 - p)).sum()) / len(p)),
                }
            )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "results" / "confirm")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows, contrasts = [], []
    for task in START:
        vals = []
        for seed in seeds("confirm", task):
            s = checkpoint_stats(args.root / task / str(seed))
            rows.extend(s)
            vals.append({item["state"]: item for item in s})
        for a, b in (
            ("random.8.patch", "shortcut.8.patch"),
            ("clean_end", "shortcut.8.patch"),
            ("clean_end", "random.8.patch"),
            ("shortcut.8.revalidate", "shortcut.8.patch"),
            ("shortcut.8.exposed_clean", "shortcut.8.patch"),
            ("shortcut.8.feed_clean", "shortcut.8.feed_exposed"),
        ):
            for field in ("draw", "exact", "error"):
                contrasts.append(
                    {
                        "task": task,
                        "a": a,
                        "b": b,
                        "method": field,
                        **interval([v[a][field] - v[b][field] for v in vals]),
                    }
                )
        print(task, len(vals), "units", flush=True)
    args.out.mkdir(exist_ok=True, parents=True)
    table(args.out / "checkpoint_scores.csv", rows)
    table(args.out / "terminal_sensitivity.csv", contrasts)


if __name__ == "__main__":
    main()
