"""Independently recompute the repair comparison with Python's standard library.

Works on the lightweight outcomes archive and on the full checkout. No model
imports, optimizer, network, hidden evaluation inputs, or NumPy required.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1] / "results"
FIXED = ("patch", "revalidate", "quarantine", "rollback")
POLICIES = (*FIXED, "adaptive")
PRICES = {"matched": None, "cost1": 1, "cost0": 0, "cost5": 5}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def choose(audit):
    b = audit["bad"] / max(1, audit["sampled"])
    y = audit["valid"] / audit["probe"]
    if b >= 0.5 and y < 0.08:
        return "rollback"
    if b >= 0.45:
        return "quarantine"
    return "revalidate" if b > 0.12 else "patch"


def read_unit(root, phase, task, seed):
    folder = root / phase / task / str(seed)
    payload = (folder / "outcomes.json.gz").read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    receipt = json.loads((folder / "complete.json").read_text())
    require(digest == receipt["outcomes.json.gz"], f"checksum: {folder}")
    data = json.loads(gzip.decompress(payload))
    require(
        (data["phase"], data["task"], data["seed"]) == (phase, task, seed), "wrong unit"
    )
    return data, digest


def score_unit(data):
    branches = {}
    for row in data["rows"]:
        if row["t"] > 0:
            branches.setdefault(row["path"], []).append(row)
    cells = {b: {a: [] for a in POLICIES} for b in PRICES}
    for fault in ("shortcut", "random"):
        for delay in (2, 8):
            spec = data["conditions"][f"{fault}.{delay}"]
            audit = spec["diagnostic"]
            before = branches["prefix"] + branches[fault][:delay]
            require(len(before) == 3 + delay, "exposure length")
            for a in POLICIES:
                actual = choose(audit) if a == "adaptive" else a
                require(choose(audit) == audit["action"], "policy action")
                checks = (audit["sampled"] + audit["probe"]) if a == "adaptive" else 0
                if actual == "revalidate":
                    checks += sum(r["stored"] for r in branches[fault][:delay])
                after = branches[f"{fault}.{delay}.{actual}"]
                require(
                    len(after) == 12 and all(r["bad_stored"] == 0 for r in after),
                    "patch",
                )
                cells["matched"][a].append(mean(r["target"] for r in after))
                for key, price in PRICES.items():
                    if price is None:
                        continue
                    # Identical supervised work appears on both sides and cancels.
                    remaining = 17 * (512 * (5 + price) + 320 * 15) - checks * price
                    last = None
                    for i, r in enumerate(before + after):
                        require(r["attempts"] == 512, "generation count")
                        require(r["stored"] + r["shortfall"] == 128, "admissions")
                        require(r["replayed"] + r["replay_shortfall"] == 192, "replay")
                        remaining -= 512 * (5 + price) + 15 * (
                            r["stored"] + r["replayed"]
                        )
                        if remaining < 0:
                            break
                        if i >= len(before):
                            last = r["target"]
                    require(last is not None, "budget exhausted before first repair")
                    cells[key][a].append(last)
    return {b: {a: mean(values) for a, values in v.items()} for b, v in cells.items()}


def regenerate(root):
    lock = json.loads((root / "lock.json").read_text())
    output = []
    for task, start in (("add", 1001), ("route", 2001)):
        pilot = []
        tests = []
        plan = lock["tasks"][task]
        for seed in range(301, 313):
            data, digest = read_unit(root, "pilot", task, seed)
            require(digest == plan["outcomes"][str(seed)], "pilot changed")
            pilot.append(score_unit(data))
        ids = list(range(start, start + lock["n"]))
        require(plan["seeds"] == ids, "confirmation plan")
        for seed in ids:
            data, _ = read_unit(root, "confirm", task, seed)
            require(
                data["calibration_sha256"] == lock["calibration"][task], "calibration"
            )
            tests.append(score_unit(data))
        for budget in PRICES:
            best = max(FIXED, key=lambda arm: mean(row[budget][arm] for row in pilot))
            require(best == plan["best"][budget], "pilot selection")
            empirical = max(
                FIXED, key=lambda arm: mean(row[budget][arm] for row in tests)
            )
            for arm in POLICIES:
                values = [row[budget][arm] for row in tests]
                delta = [row[budget][arm] - row[budget][best] for row in tests]
                output.append(
                    {
                        "task": task,
                        "budget": budget,
                        "arm": arm,
                        "n": len(tests),
                        "pilot_best": best,
                        "test_best": empirical,
                        "mean": mean(values),
                        "se": stdev(values) / math.sqrt(len(values)),
                        "delta": mean(delta),
                    }
                )
    return output


def check(result, path):
    with path.open(newline="") as f:
        published = list(csv.DictReader(f))
    require(len(result) == len(published), "missing rows")
    for actual, saved in zip(result, published, strict=True):
        for k in ("task", "budget", "arm", "pilot_best", "test_best", "n"):
            require(str(actual[k]) == saved[k], f"identity: {k}")
        for k in ("mean", "se", "delta"):
            require(abs(actual[k] - float(saved[k])) < 1e-10, f"statistic: {k}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT)
    p.add_argument(
        "--out", type=Path, help="also write the independently computed comparison"
    )
    a = p.parse_args()
    result = regenerate(a.results)
    check(result, a.results / "tables" / "repairs.csv")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(result[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(result)
    print("Task    Budget     Pilot choice    Fixed (%)  Rule (%)  Difference (pp)")
    for row in result:
        if row["arm"] != "adaptive":
            continue
        print(
            f"{row['task']:7} {row['budget']:10} {row['pilot_best']:14} "
            f"{100 * (row['mean'] - row['delta']):9.2f} {100 * row['mean']:9.2f} {100 * row['delta']:14.2f}"
        )
    print(f"Verified {len(result)} rows against the published repair table.")


if __name__ == "__main__":
    main()
