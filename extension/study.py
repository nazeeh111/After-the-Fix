"""Supplementary open-weight readout study. The primary protocol is unchanged."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from aft.analyze import interval, table
from aft.calibrate import GRID, rates_at_grid
from aft.endpoints import paths, recovery
from aft.loop import step
from aft.model import evaluate
from aft.policy import EXCHANGES, FAULTS, FIXED, GENERATORS, HORIZON, PANEL
from aft.run import intervention, rate_at
from aft.storage import Recorder, atomic, canonical, load_unit, sha
from extension.extract import MODEL_DIGEST, REVISION
from extension.readout import FEATURES, check_table, start, variant

DEV = tuple(range(401, 409))
START = {"add": 3001, "route": 4001}
AGE = 8
ACTIONS = FIXED + EXCHANGES + GENERATORS


def clean_gate(d):
    rows = []
    for seed in DEV:
        base = start(d, seed)
        before = evaluate(base.learner.model, d.task, seed, "dev", PANEL)[0]
        valid = []
        for t in range(1, d.prefix + AGE + 1):
            log, _ = step(base, d, seed, t)
            valid.append(log["valid"])
        end = evaluate(base.learner.model, d.task, seed, "dev", PANEL)[0]
        rows.append({"seed": seed, "before": before, "after": end, "valid": valid})
    gains = [r["after"]["target"] - r["before"]["target"] for r in rows]
    return {
        "warm": d.warm_steps,
        "gain": float(np.mean(gains)),
        "seeds": rows,
        "passed": bool(np.mean(gains) >= 0.1 and sum(x > 0 for x in gains) >= 6),
    }


def calibrate(d):
    branches = []
    for seed in DEV:
        state = start(d, seed)
        for t in range(1, d.prefix + 1):
            step(state, d, seed, t)
        branches.append((seed, state, state.fork()))
    progress = np.zeros((len(DEV), 2, 2), dtype=int)
    schedule = []
    for age in range(1, AGE + 1):
        t = d.prefix + age
        curves = []
        for i, (seed, s, r) in enumerate(branches):
            log, _ = step(s, d, seed, t, "shortcut", 1.0)
            progress[i, 0] += (log["bad_stored"], log["stored"])
            curves.append(rates_at_grid(r, d, seed, t, progress[i, 1]))
        target = float(np.mean(progress[:, 0, 0] / np.maximum(1, progress[:, 0, 1])))
        best = int(np.argmin(np.abs(np.mean(curves, axis=0) - target)))
        p = float(GRID[best])
        for i, (seed, _, r) in enumerate(branches):
            log, _ = step(r, d, seed, t, "random", p)
            progress[i, 1] += (log["bad_stored"], log["stored"])
        matched = float(np.mean(progress[:, 1, 0] / np.maximum(1, progress[:, 1, 1])))
        np.testing.assert_allclose(
            matched, np.mean(curves, axis=0)[best], rtol=0, atol=1e-12
        )
        schedule.append(
            {
                "age": age,
                "p": p,
                "shortcut": target,
                "random": matched,
                "counts": progress.tolist(),
            }
        )
    return schedule


def gate(task, out):
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "model_sha256": MODEL_DIGEST,
        "llama_cpp": REVISION,
        "features": sha(FEATURES),
        "protocol": sha(Path(__file__).with_name("protocol.md")),
        "task": task,
        "attempts": [],
    }
    for steps in (0, 4, 12, 24, 48):
        d = variant(task, steps)
        path = out / f"warm-{steps}.json"
        if path.exists():
            checkpoint = json.loads(path.read_text())
            if checkpoint["previous"] != meta:
                raise ValueError("gate inputs changed")
            row = checkpoint["result"]
        else:
            row = clean_gate(d)
            atomic(path, canonical({"previous": meta, "result": row}))
        meta["attempts"].append(row)
        print(task, steps, row["gain"], row["passed"], flush=True)
        if row["passed"]:
            meta["schedule"] = calibrate(d)
            meta["design"] = asdict(d)
            break
    path = out / "gate.json"
    if path.exists() and json.loads(path.read_text()) != meta:
        raise ValueError("different frozen extension plan")
    atomic(path, canonical(meta))
    return meta


def simulate(spec, seed, out):
    d = variant(spec["task"], spec["design"]["warm_steps"])
    if asdict(d) != spec["design"] or sha(FEATURES) != spec["features"]:
        raise ValueError("frozen language model changed")
    rates = [r["p"] for r in spec["schedule"]]
    state = start(d, seed)
    rec = Recorder(d, PANEL)
    rows = []

    def observe(path, s, log, ev):
        metrics, pred = evaluate(s.learner.model, d.task, seed, "test", PANEL)
        rec.append(pred, ev)
        rows.append({"path": path, **log, **metrics})

    def advance(path, s, t, fault="clean", donor=None):
        log, ev = step(
            s, d, seed, t, fault, rate_at(fault, rates, t - d.prefix), donor, True
        )
        observe(path, s, log, ev)

    rec.checkpoint("initial", state)
    observe("prefix", state, {"t": 0}, None)
    for t in range(1, d.prefix + 1):
        advance("prefix", state, t)
    rec.checkpoint("fork", state)
    at = {}
    for fault in ("clean", *FAULTS):
        branch = state.fork()
        for age in range(1, AGE + HORIZON + 1):
            advance(fault, branch, d.prefix + age, fault)
            if age == AGE:
                at[fault] = branch.fork()
                rec.checkpoint(f"{fault}_8", branch)
        rec.checkpoint(f"{fault}_end", branch)
    expenses = {}
    for fault in FAULTS:
        for arm in ACTIONS:
            name = f"{fault}.8.{arm}"
            branch, donor, expenses[name] = intervention(
                arm, d, state, at["clean"], at[fault]
            )
            for k in range(1, HORIZON + 1):
                advance(name, branch, d.prefix + AGE + k, donor=donor)
            rec.checkpoint(name, branch)
    result = {
        "phase": "extension",
        "task": d.task,
        "design": asdict(d),
        "size": PANEL,
        "seed": seed,
        "rates": rates,
        "rows": rows,
        "rechecks": expenses,
        "split": "test",
        "features": spec["features"],
    }
    g = paths(result)
    for fault in FAULTS:
        if g[fault][0]["proposal_id"] != g["clean"][0]["proposal_id"]:
            raise ValueError("unequal start")
        for arm in ACTIONS:
            r = g[f"{fault}.8.{arm}"]
            if len(r) != HORIZON or any(z["bad_stored"] for z in r):
                raise ValueError("broken correction")
            if arm == "patch" and (r[0]["proposal_id"], r[0]["replay_id"]) != (
                g[fault][AGE]["proposal_id"],
                g[fault][AGE]["replay_id"],
            ):
                raise ValueError("patch changed discovery state")
    rec.finish(out, result)
    if load_unit(out) != result:
        raise ValueError("failed readback")


def metrics(result):
    g = paths(result)
    end = g["clean"][AGE:]
    gain = g["clean"][AGE - 1]["target"] - g["prefix"][0]["target"]
    values = {}
    for fault in FAULTS:
        incident = g[fault][:AGE]
        values[fault + ".dose"] = sum(r["bad_stored"] for r in incident) / max(
            1, sum(r["stored"] for r in incident)
        )
        values[fault + ".shortcut"] = incident[-1]["shortcut"]
        for arm in (*ACTIONS, "persistent"):
            rows = g[f"{fault}.8.{arm}"] if arm != "persistent" else g[fault][AGE:]
            m = recovery(
                [c["target"] - z["target"] for c, z in zip(end, rows, strict=True)],
                g["clean"][AGE - 1]["target"] - incident[-1]["target"],
            )
            for field in ("gap", "end_gap", "nonrecovery", "restricted", "terminal"):
                values[f"{fault}.{arm}.{field}"] = m[field]
            values[f"{fault}.{arm}.yield"] = sum(r["valid"] for r in rows) / sum(
                r["attempts"] for r in rows
            )
    values["clean_gain"] = gain
    values["clean_start"] = g["prefix"][0]["target"]
    values["clean_age8"] = g["clean"][AGE - 1]["target"]
    values["primary"] = values["shortcut.patch.gap"] - values["random.patch.gap"]
    return values


def report(root, out=None):
    details, summary = [], []
    for task, first in START.items():
        spec = json.loads((root / task / "gate.json").read_text())
        if "design" not in spec:
            print(task, "no passing schedule")
            continue
        items = []
        for seed in range(first, first + 12):
            unit = load_unit(root / task / str(seed))
            if (
                unit["task"] != task
                or seed != unit["seed"]
                or unit["features"] != spec["features"]
            ):
                raise ValueError("unexpected extension unit")
            m = metrics(unit)
            items.append(m)
            for k, v in m.items():
                details.append({"task": task, "seed": seed, "metric": k, "value": v})
        for k in items[0]:
            row = {
                "task": task,
                "metric": k,
                **interval([v[k] for v in items], 0.05, task),
            }
            if k in ("primary", "clean_gain", "shortcut.dose", "random.dose"):
                print(row)
            summary.append(row)
    if summary:
        out = out or root
        out.mkdir(parents=True, exist_ok=True)
        table(out / "seeds.csv", details)
        table(out / "summary.csv", summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("gate", "run", "report"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, help="separate destination for report tables")
    a = p.parse_args()
    if a.out and a.stage != "report":
        p.error("--out is only used for report")
    if a.stage == "report":
        report(a.root, a.out)
        return
    check_table()
    for task, first in START.items():
        folder = a.root / task
        if a.stage == "gate":
            gate(task, folder)
            continue
        spec = json.loads((folder / "gate.json").read_text())
        if "design" not in spec:
            print(task, "clean gate failed", flush=True)
            continue
        for seed in range(first, first + 12):
            unit = folder / str(seed)
            if (unit / "complete.json").exists():
                data = load_unit(unit)
                if (
                    data["seed"] != seed
                    or data["design"] != spec["design"]
                    or data["features"] != spec["features"]
                ):
                    raise ValueError("resume mismatch")
                continue
            start_time = time.monotonic()
            simulate(spec, seed, unit)
            print(task, seed, round(time.monotonic() - start_time, 1), flush=True)


if __name__ == "__main__":
    main()
