"""Regenerate numerical exhibits from saved outcomes only, with complete pairs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import t

from .endpoints import (
    BUDGETS,
    CELLS,
    PANELS,
    exposure,
    paired_effects,
    paths,
    starting_row,
    summarize_unit,
)
from .policy import FIXED, HORIZON, START, WINDOW
from .run import ROOT, validate
from .sizing import PRIMARY, lock
from .storage import load_unit
from .tasks import rng

REPS = 20_000


@lru_cache(None)
def critical(n, alpha):
    return float(t.ppf(1 - alpha / 2, n - 1))


@lru_cache(4)
def indices(task, n):
    return rng("paired-bootstrap", task, n).integers(n, size=(REPS, n))


def interval(values, alpha=0.05, bootstrap=None):
    a = np.asarray(values, dtype=float)
    if not np.isfinite(a).all() or len(a) < 2:
        raise ValueError("nonfinite or insufficient seed pairs")
    se = float(a.std(ddof=1) / math.sqrt(len(a)))
    avg = float(a.mean())
    radius = se * critical(len(a), alpha)
    out = {
        "n": len(a),
        "mean": avg,
        "se": se,
        "lo": avg - radius,
        "hi": avg + radius,
        "level": 1 - alpha,
    }
    if bootstrap is not None:
        samples = a[indices(bootstrap, len(a))].mean(axis=1)
        low, high = np.quantile(samples, [alpha / 2, 1 - alpha / 2])
        out.update({"boot_lo": float(low), "boot_hi": float(high)})
    return out


def table(path, rows):
    if not rows:
        raise ValueError(f"empty table: {path}")
    fields = list(rows[0])

    def value(v):
        if isinstance(v, (float, np.floating)):
            if not math.isfinite(v):
                raise ValueError("nonfinite result")
            return format(v, ".12g")
        return v

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            if row.keys() != rows[0].keys():
                raise ValueError(f"inconsistent columns: {path}")
            writer.writerow({k: value(v) for k, v in row.items()})


def event_curves(groups, cond, summary):
    fault, delay = cond
    for a, rec in summary.items():
        actual = rec["selected"]
        if a == "clean":
            seq = groups["clean"][delay - 1 : delay + HORIZON]
        elif a == "persistent":
            seq = groups[fault][delay - 1 : delay + HORIZON]
        else:
            initial = (
                starting_row(groups, fault, delay, actual)
                if actual.startswith("feed_") or actual == "clean_exposed"
                else groups[fault][delay - 1]
            )
            seq = [initial] + groups[f"{fault}.{delay}.{actual}"]
        start = 0
        if a in ("clean", "persistent", "patch"):
            branch = "clean" if a == "clean" else fault
            seq = [groups["prefix"][-1]] + groups[branch][: delay - 1] + seq
            start = -delay
        for k, row in enumerate(seq, start):
            ref = (
                groups["prefix"][-1] if k == -delay else groups["clean"][delay - 1 + k]
            )
            yield (
                a,
                k,
                {
                    "target": row["target"],
                    "gap": ref["target"] - row["target"],
                    "shortcut": row["shortcut"],
                    "yield": row["valid"] / row["attempts"],
                    "bad_replayed": row["bad_replayed"],
                    "shortfall": row["shortfall"],
                },
            )


def contrast(task, key, values, spec):
    primary = key == PRIMARY
    stats = interval(values, 0.025 if primary else 0.05, task)
    design = spec["requirements"].get(key)
    status = "unresolved"
    if design is None:
        status = "exploratory_power_unresolved"
    elif not design["sufficient"]:
        status = "underpowered_unresolved"
    elif stats["lo"] > 0 or stats["hi"] < 0:
        status = (
            "primary_interval_excludes_zero"
            if primary
            else "descriptive_interval_excludes_zero"
        )
    return {
        "task": task,
        "contrast": key,
        **stats,
        "required": design["required"] if design else "",
        "planned_power": design["planned_power"] if design else "",
        "status": status,
    }


def aggregate(task, units, spec, tables):
    raw, by_cell, curves, observed, clean, paired, policies = (
        [],
        defaultdict(list),
        defaultdict(list),
        defaultdict(list),
        defaultdict(list),
        defaultdict(list),
        defaultdict(list),
    )
    for data in units:
        seed = data["seed"]
        g = paths(data)
        s = summarize_unit(data)
        for field in PANELS:
            initial = g["prefix"][0][field]
            for name, row in [
                ("initial", g["prefix"][0]),
                ("fork", g["prefix"][-1]),
                ("age8", g["clean"][7]),
                ("final", g["clean"][-1]),
            ]:
                clean[field, name].append(row[field])
                if name != "initial":
                    clean[field, name + "_gain"].append(row[field] - initial)
        effects = paired_effects(s, spec["best"])
        for key, v in effects.items():
            paired[key].append(v)
            tables["paired_seeds"].append(
                {"task": task, "seed": seed, "contrast": key, "value": v}
            )
        for cond, summary in s.items():
            fault, delay = cond
            identity = {"task": task, "fault": fault, "delay": delay}
            exp = exposure(data, g, fault, delay)
            observed[cond].append(exp)
            tables["exposure_seeds"].append({**identity, "seed": seed, **exp})
            for arm, stats in summary.items():
                if (
                    stats["work_total"]
                    != 5 * stats["generated_total"]
                    + 15 * stats["fitted_total"]
                    + stats["checks_total"]
                ):
                    raise ValueError("inconsistent compute")
                if stats["nonrecovery"] + stats["confirmed"] != 1:
                    raise ValueError("censoring error")
                if stats["terminal"] > stats["confirmed"]:
                    raise ValueError("impossible terminal success")
                by_cell[cond, arm].append(stats)
                raw.append({**identity, "arm": arm, "seed": seed, **stats})
            for arm, k, metrics in event_curves(g, cond, summary):
                curves[cond, arm, k].append(metrics)
        for a in (*FIXED, "adaptive"):
            for b in BUDGETS:
                policies[b, a].append(float(np.mean([v[a][b] for v in s.values()])))
    tables["seed_outcomes"].extend(raw)
    for (panel, stage), vals in clean.items():
        tables["clean"].append(
            {"task": task, "panel": panel, "stage": stage, **interval(vals)}
        )
    for key, vals in paired.items():
        tables["contrasts"].append(contrast(task, key, vals, spec))
    for (fault, delay), items in observed.items():
        for key in items[0]:
            tables["exposure"].append(
                {
                    "task": task,
                    "fault": fault,
                    "delay": delay,
                    "metric": key,
                    **interval([v[key] for v in items]),
                }
            )
    for delay in sorted({d for _, d in CELLS}):
        for key in (
            "contamination",
            "shortcut",
            "valid_fraction",
            "bad_stored",
            "stored",
        ):
            diff = [
                a[key] - b[key]
                for a, b in zip(
                    observed["shortcut", delay], observed["random", delay], strict=True
                )
            ]
            tables["dose"].append(
                {"task": task, "delay": delay, "metric": key, **interval(diff)}
            )
    for ((fault, delay), arm), stats in by_cell.items():
        base = {"task": task, "fault": fault, "delay": delay, "arm": arm}
        counts = Counter(
            (s["in_at_discovery"], s["confirmed"], s["terminal"]) for s in stats
        )
        for (inside, ok, end), num in sorted(counts.items()):
            tables["windows"].append(
                {
                    **base,
                    "inside": inside,
                    "confirmed": ok,
                    "terminal": end,
                    "count": num,
                }
            )
        for k in range(WINDOW, HORIZON + 1):
            tables["recovery"].append(
                {
                    **base,
                    "k": k,
                    "confirmed_by": sum(
                        v["first"] is not None and v["first"] <= k for v in stats
                    ),
                    "n": len(stats),
                }
            )
        totals = {
            m: sum(z[m] for z in stats)
            for m in (
                "confirmed",
                "nonrecovery",
                "terminal",
                "maintained",
                "in_at_discovery",
                "subsequent_breach",
            )
        }
        for m in ("lost0", "lost1", "lost5"):
            totals[m + "_cases"] = sum(z[m] > 0 for z in stats)
        totals["outside_at_discovery_confirmed"] = sum(
            z["confirmed"] * (1 - z["in_at_discovery"]) for z in stats
        )
        fields = [
            k for k in stats[0] if k not in {"first", "selected"} and k not in totals
        ]
        means = {k: float(np.mean([z[k] for z in stats])) for k in fields}
        tables["branches"].append({**base, "n": len(stats), **totals, **means})
        for m in (
            "gap",
            "end_gap",
            "work_to_stop",
            "restricted",
            "excess_errors",
            "valid_yield",
            "shortcut_rate",
            "bad_replayed",
            "unaffected_delta",
            "compose_delta",
            "independent_delta",
            "greedy_delta",
            "unaffected_vs_fork",
            "compose_vs_fork",
            "independent_vs_fork",
        ):
            tables["branch_intervals"].append(
                {**base, "metric": m, **interval([z[m] for z in stats])}
            )
        if arm == "adaptive":
            counts = Counter(z["selected"] for z in stats)
            tables["actions"].append({**base, **{k: counts[k] for k in FIXED}})
    for ((fault, delay), arm, k), items in curves.items():
        for metric in items[0]:
            tables["curves"].append(
                {
                    "task": task,
                    "fault": fault,
                    "delay": delay,
                    "arm": arm,
                    "k": k,
                    "metric": metric,
                    **interval([v[metric] for v in items]),
                }
            )
    for b in BUDGETS:
        best = spec["best"][b]
        observed_best = max(FIXED, key=lambda a: np.mean(policies[b, a]))
        for a in (*FIXED, "adaptive"):
            x = policies[b, a]
            vs = interval(np.subtract(x, policies[b, best]))
            tables["repairs"].append(
                {
                    "task": task,
                    "budget": b,
                    "arm": a,
                    "pilot_best": best,
                    "test_best": observed_best,
                    **interval(x),
                    "delta": vs["mean"],
                    "delta_lo": vs["lo"],
                    "delta_hi": vs["hi"],
                }
            )


def analyze(root, out):
    plan = json.loads((root / "lock.json").read_text())
    if plan != lock(root / "pilot"):
        raise ValueError("sizing or fixed comparator differs from pilot lock")
    tables = defaultdict(list)
    for task, start in START.items():
        spec = plan["tasks"][task]
        expected = list(range(start, start + plan["n"]))
        if spec["seeds"] != expected:
            raise ValueError("nonconsecutive seeds")
        group = []
        for seed in expected:
            unit = load_unit(root / "confirm" / task / str(seed))
            if (unit["phase"], unit["task"], unit["seed"], unit["split"]) != (
                "confirm",
                task,
                seed,
                "test",
            ):
                raise ValueError("test identity mismatch")
            if unit["calibration_sha256"] != plan["calibration"][task]:
                raise ValueError("test schedule changed")
            validate(unit)
            group.append(unit)
        aggregate(task, group, spec, tables)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        table(out / (name + ".csv"), rows)
    for row in tables["contrasts"]:
        if row["contrast"] in (
            PRIMARY,
            "adaptive_minus_best.matched",
            "adaptive_minus_best.cost1",
        ):
            print(json.dumps(row, sort_keys=True))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    analyze(a.results, a.out)


if __name__ == "__main__":
    main()
