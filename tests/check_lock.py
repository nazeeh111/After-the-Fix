"""Standalone cross-check using raw scores and quadrature instead of nct."""

import gzip
import json
import math
from pathlib import Path
from statistics import mean, stdev

from scipy.integrate import quad
from scipy.special import ndtr
from scipy.stats import chi2, t


def power(n, s):
    if s == 0:
        return 1.0
    df = n - 1
    c = t.ppf(0.9875, df)
    delta = 0.04 * math.sqrt(n) / s

    def integrand(z):
        x = c * math.sqrt(z / df)
        return (ndtr(delta - x) + ndtr(-delta - x)) * chi2.pdf(z, df)

    return quad(integrand, 0, chi2.ppf(1 - 1e-12, df), points=[df], epsabs=1e-9)[0]


def check(root):
    lock = json.loads((root / "lock.json").read_text())
    requirements = []
    for task in ("add", "route"):
        values = []
        arms = ("patch", "revalidate", "quarantine", "rollback")
        scores = {
            b: {a: [] for a in arms} for b in ("matched", "cost1", "cost0", "cost5")
        }
        for seed in range(301, 313):
            with gzip.open(
                root / "pilot" / task / str(seed) / "outcomes.json.gz", "rt"
            ) as f:
                unit = json.load(f)
            rows = unit["rows"]

            def get(label, rows=rows):
                return [row for row in rows if row["path"] == label and row["t"] > 0]

            values.append(
                mean(r["target"] for r in get("random.8.patch"))
                - mean(r["target"] for r in get("shortcut.8.patch"))
            )
            for fault in ("shortcut", "random"):
                for d in (2, 8):
                    before = get("prefix") + get(fault)[:d]
                    for a in arms:
                        rec = get(f"{fault}.{d}.{a}")
                        scores["matched"][a].append(mean(r["target"] for r in rec))
                        for price in (0, 1, 5):
                            left = 17 * (512 * (5 + price) + 320 * 15)
                            if a == "revalidate":
                                left -= price * sum(r["stored"] for r in get(fault)[:d])
                            for j, r in enumerate(before + rec):
                                left -= 512 * (5 + price) + 15 * (
                                    r["stored"] + r["replayed"]
                                )
                                if left < 0:
                                    break
                                last = j
                            scores["cost" + str(price)][a].append(
                                rec[last - len(before)]["target"]
                            )
        spec = lock["tasks"][task]
        plan = spec["requirements"]["structured_minus_random.d8"]
        upper = stdev(values) * math.sqrt(11 / chi2.ppf(0.2, 11))
        n = plan["required"]
        requirements.append(n)
        assert math.isclose(upper, plan["upper_sd"], abs_tol=1e-12)
        assert (n == 2 or power(n - 1, upper) < 0.8) and power(n, upper) >= 0.8
        assert abs(power(lock["n"], upper) - plan["planned_power"]) < 1e-7
        for b, vals in scores.items():
            assert max(arms, key=lambda a: mean(vals[a])) == spec["best"][b]
            for a in arms:
                assert abs(mean(vals[a]) - spec["values"][b][a]) < 1e-12
        print(
            task,
            "required",
            n,
            "actual",
            lock["n"],
            "planning power",
            round(power(lock["n"], upper), 4),
            "fixed",
            spec["best"],
            flush=True,
        )
    assert lock["n"] == min(64, max([24] + requirements))


if __name__ == "__main__":
    check(Path("results"))
