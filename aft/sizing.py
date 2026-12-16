"""Prospective variance sizing and fixed-policy selection from pilot records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr
from scipy.stats import chi2, nct, t

from .endpoints import BUDGETS, paired_effects, summarize_unit
from .policy import FIXED, PILOT, START
from .run import CALIBRATION, ROOT, validate
from .storage import atomic, load_unit, sha

PRIMARY = "structured_minus_random.d8"
EFFECT = 0.04
MIN_N, MAX_N = 24, 64


def power(n, sd, alpha, effect=EFFECT):
    if sd == 0:
        return 1.0
    cutoff = t.ppf(1 - alpha / 2, n - 1)
    delta = effect * np.sqrt(n) / sd
    estimate = float(nct.cdf(-cutoff, n - 1, delta) + nct.sf(cutoff, n - 1, delta))
    if np.isfinite(estimate) and 0 <= estimate <= 1:
        return estimate
    # Some extreme noncentralities yield NaN in the library tail evaluation.
    # Use the defining normal/chi-square mixture in that case.
    df = n - 1

    def conditional(z):
        scaled = cutoff * np.sqrt(z / df)
        return (ndtr(-scaled - delta) + ndtr(delta - scaled)) * chi2.pdf(z, df)

    value, error = quad(
        conditional, 0, chi2.ppf(1 - 1e-13, df), points=[df], epsabs=1e-10
    )
    if not np.isfinite(value) or error > 1e-6 or not -1e-8 <= value <= 1 + 1e-8:
        raise ArithmeticError("noncentral t calculation failed")
    return float(np.clip(value, 0, 1))


def planning(x, alpha):
    sd = float(np.std(x, ddof=1))
    upper = float(sd * np.sqrt((len(x) - 1) / chi2.ppf(0.2, len(x) - 1)))
    low, high = 1, 2
    while power(high, upper, alpha) < 0.8:
        low, high = high, 2 * high
    while low + 1 < high:
        mid = (low + high) // 2
        if power(mid, upper, alpha) >= 0.8:
            high = mid
        else:
            low = mid
    return {"sd": sd, "upper_sd": upper, "required": high, "alpha": alpha}


def lock(pilot):
    tasks = {}
    for task in START:
        res = []
        digests = {}
        for seed in PILOT:
            path = pilot / task / str(seed)
            data = load_unit(path)
            if (data["seed"], data["phase"], data["task"], data["split"]) != (
                seed,
                "pilot",
                task,
                "dev",
            ):
                raise ValueError("unexpected pilot")
            validate(data)
            digests[str(seed)] = sha(path / "outcomes.json.gz")
            res.append(summarize_unit(data))
        values = {
            b: {a: float(np.mean([s[c][a][b] for s in res for c in s])) for a in FIXED}
            for b in BUDGETS
        }
        best = {b: max(FIXED, key=values[b].get) for b in BUDGETS}
        estimates = [paired_effects(r, best) for r in res]
        req = {
            k: planning([e[k] for e in estimates], 0.025 if k == PRIMARY else 0.05)
            for k in estimates[0]
        }
        tasks[task] = {
            "values": values,
            "best": best,
            "requirements": req,
            "outcomes": digests,
        }
    n = min(
        MAX_N,
        max(MIN_N, *[v["requirements"][PRIMARY]["required"] for v in tasks.values()]),
    )
    for task, spec in tasks.items():
        spec["seeds"] = list(range(START[task], START[task] + n))
        for row in spec["requirements"].values():
            row["planned_power"] = power(n, row["upper_sd"], row["alpha"])
            row["sufficient"] = bool(n >= row["required"])
    return {
        "n": n,
        "tasks": tasks,
        "primary": PRIMARY,
        "effect": EFFECT,
        "power_target": 0.8,
        "calibration": {k: sha(CALIBRATION / f"{k}.json") for k in tasks},
        "protocol": sha(ROOT / "docs" / "protocol.md"),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", type=Path, default=ROOT / "results" / "pilot")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    spec = lock(a.pilot)
    if a.out.exists() and json.loads(a.out.read_text()) != spec:
        raise ValueError("existing lock differs")
    atomic(
        a.out,
        (json.dumps(spec, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(),
    )
    print("pairs per task", spec["n"])
    for task, row in spec["tasks"].items():
        print(task, row["requirements"][PRIMARY], row["best"])


if __name__ == "__main__":
    main()
