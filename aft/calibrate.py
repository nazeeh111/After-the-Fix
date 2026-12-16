"""Development only. Match the contamination of retained admissions.

Fit one random-acceptance probability per task and exposure round. Neither
exposure length nor outcomes on the evaluation panel are features. A frozen
prefix of the same schedule supplies the short-delay condition.
"""

import json
from pathlib import Path

import numpy as np

from .loop import design, initial, propose, step, tape
from .model import evaluate
from .tasks import affected, check

GRID = np.arange(1001) / 1000
CALIBRATION = tuple(range(101, 113))
DELAY = 8


def rates_at_grid(state, d, seed, t, counts):
    x, _, coins, order = tape(d, seed, t)
    y = propose(state.learner.model, d, seed, t)
    valid = check(d.task, x, y)[order]
    vulnerable = affected(d.task, x)[order] & ~valid
    take = valid | (vulnerable & (coins[order] < GRID[:, None]))
    stored = take & (take.cumsum(axis=1) <= d.fresh)
    bad = (stored & ~valid).sum(axis=1)
    return (counts[0] + bad) / np.maximum(1, counts[1] + stored.sum(axis=1))


def calibrate(task):
    d = design(task)
    states = []
    gate = []
    for seed in CALIBRATION:
        base = initial(d, seed)
        start = evaluate(base.learner.model, task, seed)[0]
        for t in range(1, d.prefix + 1):
            step(base, d, seed, t)
        states.append((seed, base.fork(), base.fork()))
        clean = base
        fork = evaluate(clean.learner.model, task, seed)[0]
        for t in range(d.prefix + 1, d.prefix + DELAY + 1):
            step(clean, d, seed, t)
        end = evaluate(clean.learner.model, task, seed)[0]
        gate.append({"seed": seed, "initial": start, "fork": fork, "clean": end})
        print(
            task,
            seed,
            "clean target",
            start["target"],
            fork["target"],
            end["target"],
            flush=True,
        )
    gains = np.array([r["clean"]["target"] - r["initial"]["target"] for r in gate])
    if gains.mean() < 0.10 or (gains > 0).mean() < 0.75:
        raise RuntimeError("clean improvement gate failed")
    counts = np.zeros((len(states), 2, 2), dtype=int)
    rows = []
    for i in range(1, 1 + DELAY):
        t = d.prefix + i
        curves = []
        logs = []
        for j, (seed, structured, random) in enumerate(states):
            m, _ = step(structured, d, seed, t, "shortcut", 1.0)
            counts[j, 0] += (m["bad_stored"], m["stored"])
            curves.append(rates_at_grid(random, d, seed, t, counts[j, 1]))
            logs.append({"seed": seed, "shortcut": m})
        target = (counts[:, 0, 0] / np.maximum(1, counts[:, 0, 1])).mean()
        index = int(np.argmin(np.abs(np.mean(curves, 0) - target)))
        rate = float(GRID[index])
        for j, (seed, _, random) in enumerate(states):
            m, _ = step(random, d, seed, t, "random", rate)
            counts[j, 1] += (m["bad_stored"], m["stored"])
            logs[j]["random"] = m
        realized = (counts[:, 1, 0] / np.maximum(1, counts[:, 1, 1])).mean()
        np.testing.assert_allclose(
            realized, np.mean(curves, 0)[index], rtol=0, atol=1e-12
        )
        if i in (2, 8) and abs(realized - target) > 0.03:
            raise RuntimeError("development contamination mismatch")
        rows.append(
            {
                "age": i,
                "p": rate,
                "shortcut": float(target),
                "random": float(realized),
                "seeds": logs,
            }
        )
        print(task, i, rate, round(target, 4), round(realized, 4), flush=True)
    return {"task": task, "gate": gate, "schedule": rows}


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for task in ("add", "route"):
        out = args.out / f"{task}.json"
        if out.exists():
            raise FileExistsError(out)
        table = calibrate(task)
        out.write_text(json.dumps(table, sort_keys=True, indent=1) + "\n")


if __name__ == "__main__":
    main()
