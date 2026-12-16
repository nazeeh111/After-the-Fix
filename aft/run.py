"""Execute and resume paired units. One unit is an entire seed and task."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

from .loop import correct_archive, design, initial, step
from .model import evaluate
from .policy import (
    DELAYS,
    EXCHANGES,
    FAULTS,
    FIXED,
    GENERATORS,
    HORIZON,
    PANEL,
    PILOT,
    START,
    diagnose,
)
from .storage import Recorder, load_unit, sha

ROOT = Path(__file__).resolve().parents[1]
CALIBRATION = ROOT / "results" / "calibration"


def schedule(task):
    spec = json.loads((CALIBRATION / f"{task}.json").read_text())
    assert spec["task"] == task
    assert [r["age"] for r in spec["schedule"]] == list(range(1, 9))
    return [r["p"] for r in spec["schedule"]]


def rate_at(fault, rates, age):
    if fault == "clean":
        return 0.0
    if fault == "shortcut":
        return 1.0
    if fault == "random":
        return rates[min(age, len(rates)) - 1]
    raise ValueError(fault)


def intervention(action, d, base, clean, exposed):
    """Intervene on exactly one factor for swaps and transfers."""
    if action == "rollback":
        return base.fork(), None, 0
    if action in FIXED:
        state = exposed.fork()
        return state, None, correct_archive(state, d, action)
    if action == "exposed_clean":
        return exposed.fork(clean.archive), None, 0
    if action == "clean_exposed":
        return clean.fork(exposed.archive), None, 0
    donors = {"feed_clean": clean, "feed_exposed": exposed, "feed_frozen": base}
    return base.fork(), donors[action].learner.model, 0


def run_unit(d, seed, phase, out):
    split = "test" if phase == "confirm" else "dev"
    rates = schedule(d.task)
    rec = Recorder(d, PANEL)
    rows = []
    conditions = {}
    base = initial(d, seed)
    rec.checkpoint("initial", base)

    def observe(key, state, log, evidence):
        scores, pred = evaluate(state.learner.model, d.task, seed, split, PANEL)
        rec.append(pred, evidence)
        rows.append({"path": key, **log, **scores})

    def advance(key, state, t, fault="clean", donor=None):
        age = t - d.prefix
        rate = rate_at(fault, rates, age)
        log, ev = step(state, d, seed, t, fault, rate, donor, record=True)
        observe(key, state, log, ev)
        return ev["traces"]

    observe("prefix", base, {"t": 0}, None)
    for t in range(1, d.prefix + 1):
        advance("prefix", base, t)
    rec.checkpoint("fork", base)
    saved, last_proposals = {}, {}
    for label in ("clean",) + FAULTS:
        state = base.fork()
        for age in range(1, max(DELAYS) + HORIZON + 1):
            proposals = advance(label, state, d.prefix + age, label)
            if age in DELAYS:
                saved[label, age] = state.fork()
                rec.checkpoint(f"{label}_{age}", state)
                last_proposals[label, age] = proposals
        rec.checkpoint(f"{label}_end", state)

    actions = FIXED if phase == "pilot" else FIXED + EXCHANGES + GENERATORS
    for fault in FAULTS:
        for delay in DELAYS:
            clean = saved["clean", delay]
            expired = saved[fault, delay]
            key = f"{fault}.{delay}"
            diagnostic = diagnose(expired, last_proposals[fault, delay], d, seed, delay)
            expenses = {}
            for action in actions:
                label = f"{key}.{action}"
                state, donor, expenses[action] = intervention(
                    action, d, base, clean, expired
                )
                for k in range(1, HORIZON + 1):
                    advance(label, state, d.prefix + delay + k, donor=donor)
                rec.checkpoint(label, state)
            conditions[key] = {"diagnostic": diagnostic, "rechecks": expenses}
    result = {
        "schema": 1,
        "phase": phase,
        "task": d.task,
        "seed": seed,
        "split": split,
        "size": PANEL,
        "design": asdict(d),
        "rates": rates,
        "conditions": conditions,
        "rows": rows,
        "calibration_sha256": sha(CALIBRATION / f"{d.task}.json"),
    }
    validate(result)
    rec.finish(out, result)
    return result


def validate(result):
    """Fail closed on pairing, switch semantics and missing checkpoints."""
    d = design(result["task"])
    by_t = {}
    groups = {}
    for r in result["rows"]:
        if not r["t"]:
            continue
        if r["attempts"] != d.attempts or r["stored"] + r["shortfall"] != d.fresh:
            raise ValueError("unequal generation or missing shortfall")
        if r["replayed"] + r["replay_shortfall"] != d.replay:
            raise ValueError("replay accounting")
        if by_t.setdefault(r["t"], r["prompt_id"]) != r["prompt_id"]:
            raise ValueError("different prompt tape")
        path = r["path"]
        if path not in FAULTS and (r["false_accepted"] or r["bad_stored"]):
            raise ValueError("false acceptance under corrected checker")
        if (
            path.endswith((".quarantine", ".revalidate", ".rollback", ".exposed_clean"))
            and r["bad_replayed"]
        ):
            raise ValueError("invalid example escaped cleaning")
        groups.setdefault(path, []).append(r)
    expected = {
        "prefix": d.prefix,
        **{p: max(DELAYS) + HORIZON for p in (*FAULTS, "clean")},
    }
    actions = FIXED if result["phase"] == "pilot" else FIXED + EXCHANGES + GENERATORS
    for fault in FAULTS:
        if groups[fault][0]["proposal_id"] != groups["clean"][0]["proposal_id"]:
            raise ValueError("unmatched initial exposure")
        for delay in DELAYS:
            key = f"{fault}.{delay}"
            for action in actions:
                name = key + "." + action
                expected[name] = HORIZON
                rows = groups[name]
                if [r["t"] for r in rows] != list(
                    range(d.prefix + delay + 1, d.prefix + delay + HORIZON + 1)
                ):
                    raise ValueError("recovery clock")
                p = rows[0]["proposal_id"]
                if (
                    action
                    in (
                        "patch",
                        "quarantine",
                        "revalidate",
                        "exposed_clean",
                        "feed_exposed",
                    )
                    and p != groups[fault][delay]["proposal_id"]
                ):
                    raise ValueError("exposed proposer mismatch")
                if (
                    action in ("clean_exposed", "feed_clean")
                    and p != groups["clean"][delay]["proposal_id"]
                ):
                    raise ValueError("clean proposer mismatch")
                if (
                    action == "patch"
                    and rows[0]["replay_id"] != groups[fault][delay]["replay_id"]
                ):
                    raise ValueError("patch altered old acceptances")
                if (
                    action in GENERATORS
                    and rows[0]["replay_id"]
                    != groups[key + ".rollback"][0]["replay_id"]
                ):
                    raise ValueError("recipient misalignment")
    if expected != {k: len(v) for k, v in groups.items()}:
        raise ValueError("incomplete branch set")


def seeds(phase, task):
    if phase == "pilot":
        return PILOT
    if phase == "confirm":
        lock = json.loads((ROOT / "results" / "lock.json").read_text())
        if lock["calibration"][task] != sha(CALIBRATION / f"{task}.json"):
            raise ValueError("calibration changed")
        if lock["protocol"] != sha(ROOT / "docs" / "protocol.md"):
            raise ValueError("protocol changed")
        planned = range(START[task], START[task] + lock["n"])
        if lock["tasks"][task]["seeds"] != list(planned):
            raise ValueError("confirmation seeds changed")
        return planned
    return [51]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("smoke", "pilot", "confirm"))
    p.add_argument(
        "--out", type=Path, required=True, help="new root, or same root to resume"
    )
    p.add_argument("--task", choices=("add", "route"))
    p.add_argument("--seed", type=int)
    args = p.parse_args()
    for task in (args.task,) if args.task else ("add", "route"):
        planned = seeds(args.phase, task)
        if args.seed is not None and args.seed not in planned:
            raise ValueError(f"seed outside {task} plan")
        for seed in planned if args.seed is None else (args.seed,):
            start = time.monotonic()
            path = args.out / task / str(seed)
            if (path / "complete.json").exists():
                old = load_unit(path)
                if (
                    old["task"],
                    old["seed"],
                    old["phase"],
                    old["rates"],
                    old["design"],
                ) != (task, seed, args.phase, schedule(task), asdict(design(task))):
                    raise ValueError("completed unit has different design")
                validate(old)
                print(task, seed, "verified before skip", flush=True)
                continue
            print(task, seed, "start", flush=True)
            r = run_unit(design(task), seed, args.phase, path)
            if load_unit(path) != r:
                raise ValueError("readback failed")
            print(
                task,
                seed,
                len(r["rows"]),
                "records",
                round(time.monotonic() - start, 1),
                "s",
                flush=True,
            )


if __name__ == "__main__":
    main()
