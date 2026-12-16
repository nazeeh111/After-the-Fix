"""Exploratory comparison under separate resource ceilings."""

from __future__ import annotations

import argparse
from pathlib import Path

from .analyze import interval, table
from .endpoints import CELLS, paths
from .policy import FIXED, HORIZON, PILOT, START
from .run import ROOT, seeds
from .storage import load_unit

POLICIES = (*FIXED, "adaptive")
SPARES = (0, 256, 511)


def component_endpoint(rows, charges, spare):
    """Do not trade one kind of work for another. Count entire completed rounds."""
    left = [17 * 512, 17 * 320, 17, 17 * 512 + spare - charges]
    count = 0
    for row in rows:
        resources = [row["attempts"], row["fitted"], row["updates"], row["attempts"]]
        if any(spend > limit for spend, limit in zip(resources, left, strict=True)):
            break
        left = [limit - spend for spend, limit in zip(resources, left, strict=True)]
        count += 1
    return count


def collect(r, spare):
    g = paths(r)
    result = {}
    for a in POLICIES:
        scores = []
        rounds = []
        for fault, d in CELLS:
            key = f"{fault}.{d}"
            e = r["conditions"][key]
            diag = e["diagnostic"]
            action = diag["action"] if a == "adaptive" else a
            charges = e["rechecks"][action]
            if a == "adaptive":
                charges += diag["sampled"] + diag["probe"]
            before = g["prefix"][1:] + g[fault][:d]
            after = g[key + "." + action]
            k = component_endpoint(before + after, charges, spare) - len(before)
            if not 0 < k <= HORIZON:
                raise ValueError("resource endpoint outside recovery")
            scores.append(after[k - 1]["target"])
            rounds.append(k)
        result[a] = (sum(scores) / len(scores), sum(rounds) / len(rounds))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    summary, raw = [], []
    for task in START:
        pilot = [load_unit(args.results / "pilot" / task / str(seed)) for seed in PILOT]
        test = [
            load_unit(args.results / "confirm" / task / str(seed))
            for seed in seeds("confirm", task)
        ]
        for spare in SPARES:
            dev = [collect(x, spare) for x in pilot]
            fixed = max(FIXED, key=lambda a: sum(z[a][0] for z in dev))
            observed = [collect(x, spare) for x in test]
            best = max(FIXED, key=lambda a: sum(z[a][0] for z in observed))
            for a in POLICIES:
                v = []
                for item, z in zip(test, observed, strict=True):
                    v.append(z[a][0] - z[fixed][0])
                    raw.append(
                        {
                            "task": task,
                            "seed": item["seed"],
                            "spare": spare,
                            "action": a,
                            "score": z[a][0],
                            "updates": z[a][1],
                            "delta": v[-1],
                        }
                    )
                summary.append(
                    {
                        "task": task,
                        "spare": spare,
                        "action": a,
                        "pilot_best": fixed,
                        "test_best": best,
                        "score": sum(z[a][0] for z in observed) / len(test),
                        "updates": sum(z[a][1] for z in observed) / len(test),
                        **interval(v, 0.05, task),
                        "status": "exploratory_power_unresolved",
                    }
                )
    args.out.mkdir(parents=True, exist_ok=True)
    table(args.out / "separate_caps.csv", summary)
    table(args.out / "separate_cap_seeds.csv", raw)


if __name__ == "__main__":
    main()
