"""Standalone cross-check using raw scores and quadrature instead of nct."""

import gzip
import json
import math
from pathlib import Path
from statistics import mean, stdev

from scipy.integrate import quad
from scipy.special import ndtr
from scipy.stats import chi2, t


def power(n, s, alpha=0.025):
    if s == 0:
        return 1.0
    df = n - 1
    c = t.ppf(1 - alpha / 2, df)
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


def check_followup(root):
    spec = json.loads((root / "replication" / "lock.json").read_text())
    alpha = 0.05 / 6
    contrasts = {
        "archive": ("exposed_clean", "patch"),
        "generator": ("feed_clean", "feed_exposed"),
        "rollback": ("rollback", "patch"),
    }
    for task, first in (("add", 5001), ("route", 6001)):
        plan = spec["tasks"][task]
        paired = {k: [] for k in contrasts}
        for seed in range(301, 313):
            with gzip.open(
                root / "replication" / "pilot" / task / str(seed) / "outcomes.json.gz",
                "rt",
            ) as f:
                rows = json.load(f)["rows"]
            grouped = {}
            for r in rows:
                grouped.setdefault(r["path"], []).append(r["target"])
            for k, (a, b) in contrasts.items():
                x = grouped["shortcut.8." + a]
                y = grouped["shortcut.8." + b]
                assert len(x) == len(y) == 12
                paired[k].append(mean(u - v for u, v in zip(x, y, strict=True)))
        ns = []
        for k, vals in paired.items():
            entry = plan["estimates"][k]
            upper = stdev(vals) * math.sqrt(11 / chi2.ppf(0.2, 11))
            n = entry["required"]
            assert math.isclose(upper, entry["upper_sd"], abs_tol=1e-12)
            assert n == 2 or power(n - 1, upper, alpha) < 0.8
            assert power(n, upper, alpha) >= 0.8
            assert abs(power(plan["n"], upper, alpha) - entry["power"]) < 1e-7
            ns.append(n)
        assert plan["n"] == min(80, max([24] + ns))
        assert plan["seeds"] == list(range(first, first + plan["n"]))
        print(task, "follow-up requirements", ns, "planned", plan["n"])


if __name__ == "__main__":
    check(Path("results"))
    if (Path("results") / "replication" / "lock.json").is_file():
        check_followup(Path("results"))
