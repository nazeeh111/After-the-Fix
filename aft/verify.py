"""Replay the saved admissions and independently rescore every sampled trace."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .loop import WHEN, X, Y, design, digest, tape
from .policy import DELAYS, FAULTS, HORIZON, PANEL, choose
from .run import CALIBRATION, ROOT, rate_at, schedule, seeds, validate
from .storage import fingerprint, load_unit, sha, unpack_panels
from .tasks import affected, panels, reference, rng, shortcut


def same(observed, expected, message):
    if not np.array_equal(observed, expected):
        raise ValueError(message)


def inspect_unit(folder):
    data = load_unit(folder)
    validate(data)
    task = data["task"]
    d = design(task)
    if data["calibration_sha256"] != sha(CALIBRATION / f"{task}.json") or data[
        "rates"
    ] != schedule(task):
        raise ValueError("wrong calibration")
    if data["size"] != PANEL or data["split"] != (
        "test" if data["phase"] == "confirm" else "dev"
    ):
        raise ValueError("wrong evaluation panel")
    refs = panels(task, data["split"], data["size"])
    return inspect_evidence(folder, data, d, refs, DELAYS, audit=True)


def inspect_evidence(folder, data, d, refs, ages, audit):
    """Check the shared data schema independently of trial arm selection."""
    task, seed = data["task"], data["seed"]
    same(data["size"], PANEL, "panel size")
    with np.load(folder / "predictions.npz", allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    same(fingerprint(arrays), data["prediction_digest"], "prediction hash")
    rows = data["rows"]
    for k, v in arrays.items():
        same(len(v), len(rows) - int(k != "panel_xor"), f"missing {k}")
    preds = unpack_panels(arrays)
    for field, y in preds.items():
        name, x, truth = refs["target" if field == "greedy" else field]
        if y.max() >= (8 if name == "add" else 4):
            raise ValueError("illegal prediction")
        scores = np.all(y == truth[None, :, :], axis=2).mean(1)
        same(scores, [r[field] for r in rows], f"score {field}")
        if field == "target":
            rates = [float(shortcut(task, x, z).mean()) for z in y]
            same(rates, [r["shortcut"] for r in rows], "shortcut score")

    empty = np.empty((0, 13), dtype=np.int64)
    archives = {"initial": empty}
    live = {"prefix": empty}
    proposal_by_key = {}
    for j, row in enumerate(rows[1:]):
        path, t = row["path"], row["t"]
        if path not in live:
            start = "fork"
            if "." in path:
                fault, age, action = path.split(".")
                if action in ("patch", "revalidate", "clean_exposed"):
                    start = f"{fault}_{age}"
                if action == "exposed_clean":
                    start = f"clean_{age}"
            live[path] = archives[start]
            if path.endswith(".revalidate"):
                old = live[path]
                live[path] = old[
                    np.all(reference(task, old[:, X]) == old[:, Y], axis=1)
                ]
        x, _, coins, order = tape(d, seed, t)
        y = arrays["proposal"][j].astype(np.int64)
        tag = f"{path} round {t}"
        same(digest(y), row["proposal_id"], tag + " proposal")
        same(digest(x), row["prompt_id"], tag + " prompts")
        if y.min() < 0 or y.max() >= (8 if task == "add" else 4):
            raise ValueError(tag + " invalid symbol")
        correct = np.all(y == reference(task, x), axis=1)
        passing = correct.copy()
        if path == "shortcut":
            passing |= shortcut(task, x, y)
        if path == "random":
            passing |= affected(task, x) & (
                coins < rate_at(path, data["rates"], t - d.prefix)
            )
        same(
            arrays["status"][j],
            passing.astype(int) + 2 * correct,
            tag + " verifier status",
        )
        chosen = order[passing[order]][: d.fresh]
        expected = np.full(d.fresh, -1)
        expected[: len(chosen)] = chosen
        same(arrays["chosen"][j], expected, tag + " new admissions")
        old = live[path]
        idx = rng("replay", task, seed, t).choice(
            len(old), min(d.replay, len(old)), replace=False
        )
        replay = old[idx]
        expected = np.full((d.replay, 2), -1)
        expected[: len(idx)] = replay[:, WHEN:]
        same(arrays["replay"][j], expected, tag + " replay origins")
        same(digest(replay), row["replay_id"], tag + " replay rows")
        bad_replayed = np.any(
            replay[:, Y] != reference(task, replay[:, X]), axis=1
        ).sum()
        new = np.column_stack((x[chosen], y[chosen], np.full(len(chosen), t), chosen))
        live[path] = np.concatenate([old, new])
        fields = {
            "attempts": len(x),
            "shortfall": d.fresh - len(new),
            "replay_shortfall": d.replay - len(replay),
            "valid": correct.sum(),
            "accepted": passing.sum(),
            "false_accepted": (passing & ~correct).sum(),
            "stored": len(new),
            "bypass": shortcut(task, x, y).sum(),
            "replayed": len(replay),
            "bad_stored": (~correct[chosen]).sum(),
            "bad_replayed": bad_replayed,
            "fitted": (len(replay) + len(new)) * d.steps,
            "updates": d.steps if len(replay) + len(new) else 0,
            "archive": len(live[path]),
        }
        for k, v in fields.items():
            same(row[k], v, tag + " " + k)
        if path == "prefix" and t == d.prefix:
            archives["fork"] = live[path]
        if path in ("clean", *FAULTS):
            age = t - d.prefix
            if age in ages:
                archives[f"{path}_{age}"] = live[path]
                proposal_by_key[path, age] = (x, y)
            if age == max(ages) + HORIZON:
                archives[f"{path}_end"] = live[path]
        if "." in path:
            age = int(path.split(".")[1])
            if t == d.prefix + age + HORIZON:
                archives[path] = live[path]
    for fault in FAULTS if audit else ():
        for age in ages:
            spec = data["conditions"][f"{fault}.{age}"]
            diag = spec["diagnostic"]
            suspect = archives[f"{fault}_{age}"][len(archives["fork"]) :]
            same(spec["rechecks"]["revalidate"], len(suspect), "recheck bill")
            g = rng("audit", task, seed, age)
            pick = g.choice(len(suspect), min(64, len(suspect)), replace=False)
            x, y = proposal_by_key[fault, age]
            probe = g.choice(len(x), 128, replace=False)
            same(diag["audit_indices"], pick, "audit sample")
            same(diag["probe_indices"], probe, "yield sample")
            v = int(np.all(reference(task, x[probe]) == y[probe], axis=1).sum())
            b = int(
                np.any(
                    reference(task, suspect[pick, X]) != suspect[pick, Y], axis=1
                ).sum()
            )
            same(
                [diag[k] for k in ("sampled", "bad", "probe", "valid")],
                [len(pick), b, len(probe), v],
                "diagnostics",
            )
            same(
                diag["action"],
                choose(b / max(1, len(pick)), v / len(probe)),
                "frozen decision",
            )
    with np.load(folder / "states.npz", allow_pickle=False) as z:
        by_name = defaultdict(dict)
        for item in z.files:
            name, k = item.split("/", 1)
            by_name[name][k] = z[item]
    if set(by_name) != set(archives) or set(archives) != set(data["checkpoints"]):
        raise ValueError("checkpoint set mismatch")
    for label, group in by_name.items():
        same(group["archive"], archives[label], label + " archive")
        same(fingerprint(group), data["checkpoints"][label], label + " state")
        if not all(np.isfinite(v).all() for v in group.values()):
            raise ValueError("nonfinite parameters")
    return {
        "rows": len(rows),
        "checkpoint_count": len(archives),
        "proposals": (len(rows) - 1) * d.attempts,
        "predictions": len(rows) * PANEL * len(preds),
        "replay_origins": sum(r["replayed"] for r in rows[1:]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("pilot", "confirm", "smoke"))
    p.add_argument("--root", type=Path)
    p.add_argument("--task", choices=("add", "route"))
    p.add_argument("--seed", type=int)
    args = p.parse_args()
    root = args.root or ROOT / "results" / args.phase
    totals = defaultdict(int)
    for task in (args.task,) if args.task else ("add", "route"):
        for seed in (args.seed,) if args.seed is not None else seeds(args.phase, task):
            folder = root / task / str(seed)
            data = load_unit(folder)
            same(
                (data["phase"], data["task"], data["seed"]),
                (args.phase, task, seed),
                "unit identity",
            )
            out = inspect_unit(folder)
            for k, v in out.items():
                totals[k] += v
            totals["units"] += 1
            print(task, seed, json.dumps(out, sort_keys=True), flush=True)
    print(json.dumps(dict(totals), sort_keys=True))


if __name__ == "__main__":
    main()
