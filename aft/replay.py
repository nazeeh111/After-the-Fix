"""Restore a public fork and independently replay its matched branches.

Restores data-only arrays, Adam step counters and moments. The key for fresh
randomness is (task, seed, absolute round), so a branch has no RNG cursor to
guess. By default repeat all sampled evaluations and match every metric.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .loop import design, step
from .model import evaluate
from .policy import DELAYS, EXCHANGES, FAULTS, FIXED, GENERATORS, HORIZON
from .run import ROOT, intervention, rate_at, validate
from .storage import fingerprint, load_unit, restore, snapshot, unpack_panels
from .verify import same


def replay(folder, full=True):
    data = load_unit(folder)
    validate(data)
    d = design(data["task"])
    seed = data["seed"]
    states = folder / "states.npz"
    with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
        panels = unpack_panels(saved) if full else None
        traces = saved["proposal"]
    rows = {(r["path"], r["t"]): (i, r) for i, r in enumerate(data["rows"])}
    checked = set()
    matched = set()

    def checkpoint(label, state):
        same(
            fingerprint(snapshot(state)),
            data["checkpoints"][label],
            f"{label} checkpoint",
        )
        matched.add(label)

    def verify_score(label, state, t):
        idx, row = rows[label, t]
        if full:
            metrics, pred = evaluate(
                state.learner.model, d.task, seed, data["split"], data["size"]
            )
            for k, v in metrics.items():
                same(v, row[k], f"{label} {t} {k}")
            for k, v in pred.items():
                same(v, panels[k][idx], f"{label} {t} full {k} predictions")
        checked.add((label, t))

    def advance(label, state, t, fault="clean", donor=None):
        idx, row = rows[label, t]
        rate = rate_at(fault, data["rates"], t - d.prefix)
        log, ev = step(state, d, seed, t, fault, rate, donor, True)
        same(ev["traces"], traces[idx - 1], f"{label} {t} traces")
        for k, v in log.items():
            same(v, row[k], f"{label} {t} {k}")
        verify_score(label, state, t)

    base = restore(states, "initial", d)
    checkpoint("initial", base)
    verify_score("prefix", base, 0)
    for t in range(1, d.prefix + 1):
        advance("prefix", base, t)
    checkpoint("fork", base)
    base = restore(states, "fork", d)
    for branch in ("clean", *FAULTS):
        state = base.fork()
        for age in range(1, max(DELAYS) + HORIZON + 1):
            advance(branch, state, d.prefix + age, branch)
            if age in DELAYS:
                checkpoint(f"{branch}_{age}", state)
        checkpoint(f"{branch}_end", state)

    for delay in DELAYS:
        clean = restore(states, f"clean_{delay}", d)
        for fault in FAULTS:
            exposed = restore(states, f"{fault}_{delay}", d)
            actions = (
                FIXED if data["phase"] == "pilot" else FIXED + EXCHANGES + GENERATORS
            )
            for action in actions:
                state, donor, fees = intervention(action, d, base, clean, exposed)
                key = f"{fault}.{delay}"
                same(fees, data["conditions"][key]["rechecks"][action], "revalidation")
                name = f"{key}.{action}"
                for k in range(1, HORIZON + 1):
                    advance(name, state, d.prefix + delay + k, donor=donor)
                checkpoint(name, state)
            checkpoint(f"{fault}_{delay}", exposed)
        checkpoint(f"clean_{delay}", clean)
        checkpoint("fork", base)
    if matched != set(data["checkpoints"]) or checked != set(rows):
        raise ValueError("partial replay")
    return {
        "task": d.task,
        "seed": seed,
        "observations": len(checked),
        "states": len(matched),
        "full_panel_replay": full,
        "digest": data["prediction_digest"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "folders", nargs="*", type=Path, help="one or more complete task/seed folders"
    )
    p.add_argument("--updates-only", action="store_true")
    args = p.parse_args()
    dirs = args.folders or [
        ROOT / "results" / "confirm" / "add" / "1001",
        ROOT / "results" / "confirm" / "route" / "2001",
    ]
    for path in dirs:
        print(replay(path, not args.updates_only), flush=True)


if __name__ == "__main__":
    main()
