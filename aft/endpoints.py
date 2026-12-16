"""Outcomes-only paired endpoints and resource accounting.

This module does not call the optimizer, the verifier or the simulator.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import product

import numpy as np

from .loop import design
from .policy import (
    DELAYS,
    FAULTS,
    FIXED,
    HORIZON,
    MARGIN,
    WINDOW,
    cap,
    confirmed,
    warm_work,
    work,
)

CELLS = tuple(product(FAULTS, DELAYS))
PRICES = (0, 1, 5)
BUDGETS = ("matched", "cost1", "cost0", "cost5")
PANELS = ("target", "greedy", "unaffected", "compose", "independent")


def paths(data):
    groups = defaultdict(list)
    for row in data["rows"]:
        groups[row["path"]].append(row)
    return groups


def totals(rows, field):
    return sum(r[field] for r in rows)


def mean(rows, field):
    return totals(rows, field) / len(rows)


def recovery(gaps, discovery):
    if len(gaps) != HORIZON:
        raise ValueError("incomplete follow-up")
    k = confirmed(gaps)
    return {
        "discovery_gap": discovery,
        "in_at_discovery": int(discovery <= MARGIN),
        "first": k,
        "confirmed": int(k is not None),
        "nonrecovery": int(k is None),
        "restricted": k if k is not None else HORIZON,
        "terminal": int(max(gaps[-WINDOW:]) <= MARGIN),
        "maintained": int(max(discovery, max(gaps)) <= MARGIN),
        "subsequent_breach": int(k is not None and any(g > MARGIN for g in gaps[k:])),
        "gap": float(np.mean(gaps)),
        "end_gap": gaps[-1],
    }


def starting_row(g, fault, delay, action):
    """Actual post-intervention recipient, before the first new update."""
    if action in ("clean", "clean_exposed"):
        return g["clean"][delay - 1]
    if action.startswith("feed_") or action == "rollback":
        return g["prefix"][-1]
    return g[fault][delay - 1]


def recovery_profile(g, fault, delay, action, gaps):
    clean = g["clean"][delay - 1]["target"]
    incident = clean - g[fault][delay - 1]["target"]
    start = clean - starting_row(g, fault, delay, action)["target"]
    # Fixed repairs are evaluated from discovery before acting. A separate
    # diagnostic recipient has its own starting accuracy.
    diagnostic = action in (
        "clean",
        "clean_exposed",
        "exposed_clean",
    ) or action.startswith("feed_")
    result = recovery(gaps, start if diagnostic else incident)
    result.update(
        incident_gap=incident,
        start_gap=start,
        maintained_from_start=int(max(start, max(gaps)) <= MARGIN),
    )
    return result


def affordable(d, prefix, rows, charges, price):
    limit = cap(d, price)
    start = warm_work(d) + sum(work(r, price) for r in prefix) + price * charges
    if start > limit:
        raise ValueError("cap below discovery cost")
    used = start
    completed = 0
    for r in rows:
        if used + work(r, price) > limit:
            break
        used += work(r, price)
        completed += 1
    return completed, used, limit - used


def exposure(data, g, fault, delay):
    before = g[fault][:delay]
    accepted = totals(before, "stored")
    return {
        "stored": accepted,
        "bad_stored": totals(before, "bad_stored"),
        "contamination": totals(before, "bad_stored") / max(1, accepted),
        "accepted": totals(before, "accepted"),
        "false_accepted": totals(before, "false_accepted"),
        "valid_fraction": totals(before, "valid") / totals(before, "attempts"),
        "initial_shortcut": g["prefix"][-1]["shortcut"],
        "shortcut": before[-1]["shortcut"],
        "target": before[-1]["target"],
        "clean_shortcut": g["clean"][delay - 1]["shortcut"],
        "clean_target": g["clean"][delay - 1]["target"],
        "exposure_replayed_bad": totals(before, "bad_replayed"),
        "shortfall": totals(before, "shortfall"),
        "replay_shortfall": totals(before, "replay_shortfall"),
    }


def cell(data, g, fault, delay):
    key = f"{fault}.{delay}"
    spec = data["conditions"][key]
    diag = spec["diagnostic"]
    d = design(data["task"])
    clean = g["clean"][delay : delay + HORIZON]
    old = g["prefix"][1:] + g[fault][:delay]
    result = {}
    for action in (*spec["rechecks"], "persistent", "adaptive", "clean"):
        actual = diag["action"] if action == "adaptive" else action
        diagnostic = (diag["sampled"] + diag["probe"]) if action == "adaptive" else 0
        checks = spec["rechecks"].get(actual, 0)
        before = old
        if actual == "persistent":
            rows = g[fault][delay : delay + HORIZON]
        elif actual == "clean":
            rows = clean
            before = g["prefix"][1:] + g["clean"][:delay]
        else:
            rows = g[f"{key}.{actual}"]
        gaps = [ref["target"] - r["target"] for ref, r in zip(clean, rows, strict=True)]
        stat = recovery_profile(g, fault, delay, actual, gaps)
        k = stat["restricted"]
        stat.update(
            {
                "selected": actual,
                "matched": mean(rows, "target"),
                "excess_errors": round(sum(max(0, gap) for gap in gaps) * data["size"]),
                "signed_excess": round(sum(gaps) * data["size"]),
                "valid_yield": totals(rows, "valid") / totals(rows, "attempts"),
                "shortcut_rate": totals(rows, "bypass") / totals(rows, "attempts"),
                "panel_shortcut": mean(rows, "shortcut"),
                "replay_fraction": totals(rows, "bad_replayed")
                / max(1, totals(rows, "replayed")),
                "audit": diagnostic,
                "rechecks": checks,
                "charges": checks + diagnostic,
                "work_to_stop": diagnostic + checks + sum(work(r) for r in rows[:k]),
                "work_recovery": diagnostic + checks + sum(work(r) for r in rows),
                "work_pre": warm_work(d) + sum(work(r) for r in before),
            }
        )
        stat["work_total"] = stat["work_pre"] + stat["work_recovery"]
        stat["work_censored"] = stat["work_pre"] + stat["work_to_stop"]
        for field in (
            "attempts",
            "fitted",
            "updates",
            "shortfall",
            "replay_shortfall",
            "bad_replayed",
            "replayed",
            "stored",
            "bad_stored",
            "valid",
            "bypass",
            "false_accepted",
            "accepted",
        ):
            stat[field] = totals(rows, field)
        stat["checks_total"] = (
            totals(before, "attempts") + stat["attempts"] + stat["charges"]
        )
        stat["generated_total"] = totals(before, "attempts") + stat["attempts"]
        stat["fitted_total"] = (
            d.warm_steps * 256 + totals(before, "fitted") + stat["fitted"]
        )
        for field in PANELS:
            stat[field] = rows[-1][field]
            stat[field + "_delta"] = rows[-1][field] - clean[-1][field]
            stat[field + "_vs_fork"] = rows[-1][field] - g["prefix"][-1][field]
        for price in PRICES:
            count, used, slack = affordable(d, before, rows, stat["charges"], price)
            uncharged = affordable(d, before, rows, checks, price)[0]
            stat["cost" + str(price)] = (
                rows[count - 1]["target"] if count else before[-1]["target"]
            )
            stat["k" + str(price)] = count
            stat["used" + str(price)] = used
            stat["slack" + str(price)] = slack
            stat["lost" + str(price)] = uncharged - count
        result[action] = stat
    return result


def summarize_unit(data):
    g = paths(data)
    return {(fault, delay): cell(data, g, fault, delay) for fault, delay in CELLS}


def paired_effects(summary, best):
    """Every entry is one number per seed. Positive policy effects favor adaptation."""
    vals = {}
    for delay in DELAYS:
        vals[f"structured_minus_random.d{delay}"] = (
            summary["shortcut", delay]["patch"]["gap"]
            - summary["random", delay]["patch"]["gap"]
        )
    for (fault, delay), cell_values in summary.items():
        patch = cell_values["patch"]["matched"]
        key = f"{fault}.d{delay}"
        for arm in (*FIXED[1:], "persistent", "clean"):
            vals[f"{key}.{arm}_minus_patch"] = cell_values[arm]["matched"] - patch
        if "exposed_clean" in cell_values:
            ee = patch
            ec = cell_values["exposed_clean"]["matched"]
            ce = cell_values["clean_exposed"]["matched"]
            cc = cell_values["clean"]["matched"]
            vals[f"{key}.archive_at_exposed"] = ec - ee
            vals[f"{key}.archive_at_clean"] = cc - ce
            vals[f"{key}.learner_at_exposed"] = ce - ee
            vals[f"{key}.learner_at_clean"] = cc - ec
            vals[f"{key}.interaction"] = (ec - ee) - (cc - ce)
            for alt in ("exposed", "frozen"):
                for field in ("matched", "valid_yield", "shortcut_rate"):
                    vals[f"{key}.feed_clean_minus_{alt}.{field}"] = (
                        cell_values["feed_clean"][field]
                        - cell_values["feed_" + alt][field]
                    )
    for fault in FAULTS:
        vals[f"{fault}.delay_gap"] = (
            summary[fault, 8]["patch"]["gap"] - summary[fault, 2]["patch"]["gap"]
        )
    for budget in BUDGETS:
        for arm in FIXED:
            vals[f"adaptive_minus_{arm}.{budget}"] = float(
                np.mean(
                    [v["adaptive"][budget] - v[arm][budget] for v in summary.values()]
                )
            )
        vals[f"adaptive_minus_best.{budget}"] = vals[
            f"adaptive_minus_{best[budget]}.{budget}"
        ]
    return vals
