"""One-step replay deletion at matched count, plus consistency checks."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from .analyze import interval, table
from .endpoints import CELLS
from .exact import probability
from .loop import X, Y, design, digest, tape
from .model import evaluate
from .policy import FIXED, START
from .run import ROOT, seeds
from .storage import load_unit, restore
from .tasks import check, panels, rng

REPEATS = 8


def first_update(folder):
    unit = load_unit(folder)
    seed = unit["seed"]
    d = design(unit["task"])
    with np.load(folder / "predictions.npz", allow_pickle=False) as z:
        props, chosen = z["proposal"], z["chosen"]
    _, panel_x, truth = panels(d.task, unit["split"], unit["size"])["target"]
    results = []
    for fault, delay in CELLS:
        state = restore(folder / "states.npz", f"{fault}_{delay}", d)
        learner = state.learner
        t = d.prefix + delay + 1
        tag = f"{fault}.{delay}.patch"
        i, record = next(
            (j, r)
            for j, r in enumerate(unit["rows"])
            if r["path"] == tag and r["t"] == t
        )
        x = tape(d, seed, t)[0]
        new = chosen[i - 1]
        keep = new[new >= 0]
        fresh_x = x[keep]
        fresh_y = props[i - 1, keep].astype(int)
        archive = state.archive
        picks = rng("replay", d.task, seed, t).choice(
            len(archive), min(d.replay, len(archive)), replace=False
        )
        old = archive[picks]
        mask = check(d.task, old[:, X], old[:, Y])
        bad = int((~mask).sum())
        if digest(old) != record["replay_id"] or bad != record["bad_replayed"]:
            raise ValueError("wrong replay set")
        if not check(d.task, fresh_x, fresh_y).all():
            raise ValueError("new invalid acceptance")

        def measure(
            rows,
            verify=False,
            learner=learner,
            fresh_x=fresh_x,
            fresh_y=fresh_y,
            record=record,
        ):
            target = learner.clone()
            xx = np.concatenate([fresh_x, rows[:, X]])
            yy = np.concatenate([fresh_y, rows[:, Y]])
            target.update(d.task, xx, yy)
            if verify:
                scores, _ = evaluate(
                    target.model, d.task, seed, unit["split"], unit["size"]
                )
                if any(record[k] != v for k, v in scores.items()):
                    raise ValueError("first patch update did not reproduce")
            return float(
                probability(d.task, panel_x, truth, target.model.table(d.task)).mean()
            )

        intact = measure(old, True)
        target = measure(old[mask]) if bad else intact
        controls = []
        for trial in range(REPEATS):
            if bad:
                selected = rng("deletion", d.task, seed, delay, trial).choice(
                    len(old), len(old) - bad, replace=False
                )
                controls.append(measure(old[np.sort(selected)]))
            else:
                controls.append(intact)
        random = float(np.mean(controls))
        results.append(
            {
                "task": d.task,
                "seed": seed,
                "fault": fault,
                "delay": delay,
                "fresh": len(keep),
                "replayed": len(old),
                "removed": bad,
                "checks": len(old),
                "intact": intact,
                "targeted": target,
                "random": random,
                "vs_random": target - random,
                "vs_intact": target - intact,
                **{f"random_{j}": v for j, v in enumerate(controls)},
            }
        )
    return results


def additional(tables):
    groups = defaultdict(dict)
    with (tables / "seed_outcomes.csv").open() as f:
        for row in csv.DictReader(f):
            key = row["task"], row["fault"], int(row["delay"]), int(row["seed"])
            groups[key][row["arm"]] = row
    paired = defaultdict(list)
    for (task, fault, delay, _seed), arms in groups.items():
        ee, ec, ce, cc = [
            float(arms[k]["matched"])
            for k in ("patch", "exposed_clean", "clean_exposed", "clean")
        ]
        archive = ((ec - ee) + (cc - ce)) / 2
        learner = ((ce - ee) + (cc - ec)) / 2
        if abs(archive + learner - float(arms["patch"]["gap"])) > 1e-9:
            raise ValueError("inconsistent swap contrasts")
        for a in (*FIXED[1:], "adaptive", "persistent"):
            for field in ("confirmed", "terminal", "maintained"):
                diff = int(arms[a][field]) - int(arms["patch"][field])
                paired[task, fault, delay, a, field].append(diff)
    out = []
    for (task, fault, delay, a, field), x in sorted(paired.items()):
        if len(x) != len(seeds("confirm", task)):
            raise ValueError("missing pair")
        ci = interval(x, 0.05, task)
        plus = x.count(1)
        minus = x.count(-1)
        out.append(
            {
                "task": task,
                "fault": fault,
                "delay": delay,
                "arm": a,
                "event": field,
                "n": len(x),
                "arm_only": plus,
                "patch_only": minus,
                "difference": ci["mean"],
                "boot_lo": ci["boot_lo"] if plus + minus else "",
                "boot_hi": ci["boot_hi"] if plus + minus else "",
                "status": "exploratory_power_unresolved",
            }
        )
    table(tables / "discordance.csv", out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "results" / "confirm")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    detail = []
    stats = []
    for task in START:
        for seed in seeds("confirm", task):
            detail.extend(first_update(a.root / task / str(seed)))
        for fault, delay in CELLS:
            subset = [
                z
                for z in detail
                if (z["task"], z["fault"], z["delay"]) == (task, fault, delay)
            ]
            for effect in ("vs_random", "vs_intact", "removed"):
                stats.append(
                    {
                        "task": task,
                        "fault": fault,
                        "delay": delay,
                        "metric": effect,
                        **interval([z[effect] for z in subset], 0.05, task),
                    }
                )
        print(task, "first corrected updates reproduced", flush=True)
    table(a.out / "deletion_seeds.csv", detail)
    table(a.out / "deletion.csv", stats)
    additional(a.out)


if __name__ == "__main__":
    main()
