"""Fresh paired mechanism replication. See docs/replication.md."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .analyze import interval, table
from .endpoints import paths, recovery_profile
from .loop import design, initial, step
from .model import decode, eval_draws, evaluate
from .policy import EXCHANGES, GENERATORS, HORIZON, PANEL, PILOT
from .run import ROOT, intervention
from .sizing import planning, power
from .storage import Recorder, atomic, load_unit, restore, sha
from .tasks import codes, panels, prompts, reference, shortcut

FIRST = {"add": 5001, "route": 6001}
TRIALS = {
    "archive": ("exposed_clean", "patch"),
    "generator": ("feed_clean", "feed_exposed"),
    "rollback": ("rollback", "patch"),
}
ARMS = ("patch", "rollback", *EXCHANGES, *GENERATORS)
ALPHA = 0.05 / 6
PLAN = ROOT / "docs" / "replication.md"
AGE = 8


@lru_cache(2)
def reserved(task):
    """Restrict to test support and exclude every original panel question."""
    out = {}
    for label, (name, old, _) in panels(task, "test", PANEL).items():
        group = {
            "target": "affected",
            "compose": "affected",
            "unaffected": "unaffected",
            "independent": "all",
        }[label]
        pool = prompts(
            name, 3 * PANEL, old.shape[1] - 1, "test", "replicate", group=group
        )
        x = pool[~np.isin(codes(name, pool), codes(name, old))][:PANEL]
        if len(x) != PANEL or np.intersect1d(codes(name, x), codes(name, old)).size:
            raise ValueError("overlapping or insufficient reserved support")
        out[label] = (name, x, reference(name, x))
    return out


def score(net, task, seed, pilot):
    if pilot:
        return evaluate(net, task, seed, "dev", PANEL)
    pred, stats = {}, {}
    cache = {k: net.table(k) for k in (task, "peak")}
    for label, (name, x, truth) in reserved(task).items():
        u = eval_draws("replication", name, label, PANEL, seed, truth.shape[1])
        y = decode(name, cache[name], x, u)
        pred[label] = y.astype("u1")
        stats[label] = float(np.all(y == truth, axis=1).mean())
        if label == "target":
            greedy = decode(name, cache[name], x)
            pred["greedy"] = greedy.astype("u1")
            stats["greedy"] = float(np.all(greedy == truth, axis=1).mean())
            stats["shortcut"] = float(shortcut(name, x, y).mean())
    return stats, pred


def pilot_digest(task, seed):
    plan = json.loads((ROOT / "results" / "lock.json").read_text())
    expected = plan["tasks"][task]["outcomes"][str(seed)]
    if (
        sha(ROOT / "results" / "pilot" / task / str(seed) / "outcomes.json.gz")
        != expected
    ):
        raise ValueError("original pilot does not match the original sizing lock")
    return expected


def simulate(d, seed, pilot, dest, restart=None):
    source = ROOT / "results" / "pilot" / d.task / str(seed)
    if pilot:
        pilot_digest(d.task, seed)
    origin = load_unit(source) if pilot else None
    branch_source = source if pilot else restart
    base = (
        restore(branch_source / "states.npz", "initial", d)
        if branch_source
        else initial(d, seed)
    )
    rec = Recorder(d, PANEL)
    rows = []

    def observe(path, state, log, ev):
        z, pred = score(state.learner.model, d.task, seed, pilot)
        rows.append({"path": path, **log, **z})
        rec.append(pred, ev)

    def move(path, state, t, unfixed=False, donor=None):
        log, ev = step(
            state,
            d,
            seed,
            t,
            "shortcut" if unfixed else "clean",
            float(unfixed),
            donor,
            True,
        )
        observe(path, state, log, ev)

    def save(label, state):
        rec.checkpoint(label, state)
        if (
            origin is not None
            and label in origin["checkpoints"]
            and origin["checkpoints"][label] != rec.hashes[label]
        ):
            raise ValueError("failed to reproduce pilot " + label)

    save("initial", base)
    observe("prefix", base, {"t": 0}, None)
    for t in range(1, d.prefix + 1):
        move("prefix", base, t)
    save("fork", base)
    if branch_source:
        base = restore(branch_source / "states.npz", "fork", d)
    discovery = {}
    for name in ("clean", "shortcut"):
        state = base.fork()
        for age in range(1, AGE + HORIZON + 1):
            move(name, state, d.prefix + age, name == "shortcut")
            if age == AGE:
                label = name + "_8"
                save(label, state)
                discovery[name] = (
                    restore(branch_source / "states.npz", label, d)
                    if branch_source
                    else state.fork()
                )
        save(name + "_end", state)
    for arm in ARMS:
        path = "shortcut.8." + arm
        state, donor, cost = intervention(
            arm, d, base, discovery["clean"], discovery["shortcut"]
        )
        if cost:
            raise ValueError("unexpected extra checks")
        for k in range(1, HORIZON + 1):
            move(path, state, d.prefix + AGE + k, donor=donor)
        save(path, state)

    result = {
        "phase": "replication_pilot" if pilot else "replication",
        "task": d.task,
        "seed": seed,
        "design": asdict(d),
        "split": "dev" if pilot else "reserved",
        "size": PANEL,
        "rows": rows,
        "protocol": sha(PLAN),
    }
    g = paths(result)
    if origin:
        old = paths(origin)
        for key in (
            "prefix",
            "clean",
            "shortcut",
            "shortcut.8.patch",
            "shortcut.8.rollback",
        ):
            if g[key] != old[key]:
                raise ValueError("pilot history mismatch " + key)
        result["original"] = sha(source / "outcomes.json.gz")
    if g["clean"][0]["proposal_id"] != g["shortcut"][0]["proposal_id"]:
        raise ValueError("different fork")
    p = g["shortcut"][AGE]
    for arm in ARMS:
        trial = g["shortcut.8." + arm]
        if len(trial) != HORIZON or any(r["bad_stored"] for r in trial):
            raise ValueError("invalid corrected branch")
        if [r["prompt_id"] for r in trial] != [
            r["prompt_id"] for r in g["clean"][AGE:]
        ]:
            raise ValueError("different post-fault prompts")
        if arm == "patch" and (trial[0]["proposal_id"], trial[0]["replay_id"]) != (
            p["proposal_id"],
            p["replay_id"],
        ):
            raise ValueError("patch changed state")
        if (
            arm in ("exposed_clean", "feed_exposed")
            and trial[0]["proposal_id"] != p["proposal_id"]
        ):
            raise ValueError("wrong exposed proposal source")
        if (
            arm in ("clean_exposed", "feed_clean")
            and trial[0]["proposal_id"] != g["clean"][AGE]["proposal_id"]
        ):
            raise ValueError("wrong clean proposal source")
    rec.finish(dest, result)
    if load_unit(dest) != result:
        raise ValueError("readback failed")
    return result


def effects(data):
    g = paths(data)
    clean = g["clean"][AGE:]
    measures = {}
    for a in (*ARMS, "clean", "persistent"):
        rows = (
            clean
            if a == "clean"
            else (g["shortcut"][AGE:] if a == "persistent" else g["shortcut.8." + a])
        )
        gaps = [c["target"] - r["target"] for c, r in zip(clean, rows, strict=True)]
        profile = recovery_profile(g, "shortcut", AGE, a, gaps)
        measures[a] = {
            **profile,
            "score": float(np.mean([r["target"] for r in rows])),
            "valid_yield": sum(r["valid"] for r in rows)
            / sum(r["attempts"] for r in rows),
            "bad_replayed": sum(r["bad_replayed"] for r in rows),
            "shortfall": sum(r["shortfall"] for r in rows),
        }
    contrasts = {
        name: measures[x]["score"] - measures[y]["score"]
        for name, (x, y) in TRIALS.items()
    }
    return measures, contrasts


def load_checked(folder, task, seed, pilot):
    d = load_unit(folder)
    identity = ("replication_pilot" if pilot else "replication", task, seed, sha(PLAN))
    if (d["phase"], d["task"], d["seed"], d["protocol"]) != identity:
        raise ValueError("unexpected replication unit")
    if pilot and d["original"] != pilot_digest(task, seed):
        raise ValueError("original pilot changed")
    return d


def size(root):
    plans = {}
    for task, first_seed in FIRST.items():
        pilot = []
        digest = {}
        for seed in PILOT:
            folder = root / "pilot" / task / str(seed)
            data = load_checked(folder, task, seed, True)
            pilot.append(effects(data)[1])
            digest[str(seed)] = sha(folder / "outcomes.json.gz")
        estimates = {key: planning([p[key] for p in pilot], ALPHA) for key in TRIALS}
        n = min(80, max(24, *[v["required"] for v in estimates.values()]))
        for v in estimates.values():
            v["power"] = power(n, v["upper_sd"], ALPHA)
            v["sufficient"] = bool(n >= v["required"])
        plans[task] = {
            "n": n,
            "seeds": list(range(first_seed, first_seed + n)),
            "estimates": estimates,
            "sources": digest,
        }
    return {"tasks": plans, "alpha": ALPHA, "effect": 0.04, "protocol": sha(PLAN)}


def report(root, plan, out=None):
    if size(root) != plan:
        raise ValueError("replication lock changed")
    raw, detail, stats = [], [], []
    for task, p in plan["tasks"].items():
        units = []
        for seed in p["seeds"]:
            d = load_checked(root / "confirm" / task / str(seed), task, seed, False)
            m, e = effects(d)
            for arm, v in m.items():
                detail.append({"task": task, "seed": seed, "arm": arm, **v})
            raw.append({"task": task, "seed": seed, **e})
            units.append(e)
        for label, f in p["estimates"].items():
            ci = interval([r[label] for r in units], ALPHA, "replication-" + task)
            if not f["sufficient"]:
                status = "underpowered_unresolved"
            elif ci["lo"] <= 0 <= ci["hi"]:
                status = "unresolved"
            else:
                status = "interval_excludes_zero"
            row = {"task": task, "contrast": label, **ci, **f, "status": status}
            stats.append(row)
            print(row, flush=True)
    out = out or root
    out.mkdir(parents=True, exist_ok=True)
    table(out / "contrasts.csv", stats)
    table(out / "paired.csv", raw)
    table(out / "branches.csv", detail)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("pilot", "size", "confirm", "report", "replay"))
    p.add_argument("--root", type=Path, default=ROOT / "results" / "replication")
    p.add_argument("--task", choices=("add", "route"))
    p.add_argument("--seed", type=int)
    p.add_argument("--out", type=Path, help="separate destination for report tables")
    args = p.parse_args()
    if args.out and args.stage != "report":
        p.error("--out is only used for report")
    root = args.root
    planfile = root / "lock.json"
    if args.stage == "size":
        plan = size(root)
        if planfile.exists() and json.loads(planfile.read_text()) != plan:
            raise ValueError("will not overwrite a different plan")
        atomic(
            planfile,
            (
                json.dumps(plan, indent=2, sort_keys=True, allow_nan=False) + "\n"
            ).encode(),
        )
        print({k: (v["n"], v["estimates"]) for k, v in plan["tasks"].items()})
        return
    pilot = args.stage == "pilot"
    if not pilot:
        plan = json.loads(planfile.read_text())
        if plan != size(root):
            raise ValueError("replication plan differs from pilot recomputation")
        if args.stage == "report":
            report(root, plan, args.out)
            return
    for task in [args.task] if args.task else list(FIRST):
        ids = PILOT if pilot else plan["tasks"][task]["seeds"]
        if args.seed is not None and args.seed not in ids:
            raise ValueError("not a planned seed")
        for seed in ids if args.seed is None else [args.seed]:
            folder = root / ("pilot" if pilot else "confirm") / task / str(seed)
            if args.stage == "replay":
                actual = load_checked(folder, task, seed, False)
                with TemporaryDirectory() as tmp:
                    result = simulate(design(task), seed, False, Path(tmp), folder)
                    if result != actual:
                        raise ValueError("replication replay diverged")
                print(task, seed, "replayed", flush=True)
            elif (folder / "complete.json").exists():
                load_checked(folder, task, seed, pilot)
                print(task, seed, "verified before skip", flush=True)
            else:
                start = time.monotonic()
                print(task, seed, "start", flush=True)
                simulate(design(task), seed, pilot, folder)
                print(
                    task,
                    seed,
                    "complete",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )


if __name__ == "__main__":
    main()
