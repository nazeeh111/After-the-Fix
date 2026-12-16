"""Repair, recovery and resource definitions shared by execution and analysis."""

import numpy as np

from .loop import WHEN, X, Y, tape
from .tasks import check, rng

FIXED = ("patch", "revalidate", "quarantine", "rollback")
EXCHANGES = ("exposed_clean", "clean_exposed")
GENERATORS = ("feed_clean", "feed_exposed", "feed_frozen")
FAULTS = ("shortcut", "random")
DELAYS = (2, 8)
HORIZON = 12
MARGIN = 0.05
WINDOW = 3
PANEL = 1024
PILOT = tuple(range(301, 313))
START = {"add": 1001, "route": 2001}


def choose(bad, valid):
    if bad >= 0.50 and valid < 0.08:
        return "rollback"
    if bad >= 0.45:
        return "quarantine"
    if bad > 0.12:
        return "revalidate"
    return "patch"


def diagnose(state, last_y, d, seed, delay):
    """Use only suspect admissions and original pre-discovery submissions."""
    old = state.archive[state.archive[:, WHEN] > d.prefix]
    g = rng("audit", d.task, seed, delay)
    audit_index = g.choice(len(old), min(len(old), 64), replace=False)
    audit = old[audit_index]
    invalid = int((~check(d.task, audit[:, X], audit[:, Y])).sum())
    x = tape(d, seed, d.prefix + delay)[0]
    subset = g.choice(len(x), 128, replace=False)
    valid = int(check(d.task, x[subset], last_y[subset].astype(int)).sum())
    return {
        "sampled": len(audit),
        "bad": invalid,
        "probe": len(subset),
        "valid": valid,
        "audit_indices": audit_index.tolist(),
        "probe_indices": subset.tolist(),
        "action": choose(invalid / max(1, len(audit)), valid / len(subset)),
    }


def confirmed(gaps):
    """The return value is the confirming update, or None for right censoring."""
    for end in range(WINDOW, len(gaps) + 1):
        if np.max(gaps[end - WINDOW : end]) <= MARGIN:
            return end
    return None


def warm_work(d):
    return 15 * 256 * d.warm_steps


def work(row, price=1):
    return (5 + price) * row["attempts"] + 15 * row["fitted"]


def capacity(d, price=1):
    return (5 + price) * d.attempts + 15 * (d.fresh + d.replay) * d.steps


def cap(d, price=1):
    return warm_work(d) + 17 * capacity(d, price)
