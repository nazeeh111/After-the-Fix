"""A distinct exploratory joint-admission intervention on fresh seeds."""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .analyze import interval, table
from .endpoints import paths, recovery
from .loop import WHEN, X, Y, design, digest, initial, propose, step, tape
from .model import evaluate
from .policy import HORIZON, PANEL
from .run import ROOT
from .storage import Recorder, fingerprint, load_unit, sha, unpack_panels
from .tasks import affected, check, panels, reference, rng, shortcut
from .verify import same

STARTS = {"add": 7001, "route": 8001}
PROTOCOL = ROOT / "docs" / "equal-counts.md"
ARMS = ("structured", "randomized")
DELAY = 8


def pairs(eligible, random):
    """A uniform matching without replacement inside each two-candidate prompt."""
    left, right = eligible
    if len(left) != len(right) or len(left) % 2:
        raise ValueError("each question must have two attempts per policy")
    count = len(left) // 2
    usable = np.minimum(left.reshape(-1, 2).sum(1), right.reshape(-1, 2).sum(1))
    out = []
    for mask in eligible:
        noise = random.random((count, 2))
        order = np.argsort(noise + (~mask.reshape(-1, 2)) * 2.0, axis=1)
        ix = order + 2 * np.arange(count)[:, None]
        out.append(ix[np.arange(2) < usable[:, None]])
    return np.column_stack(out)


def paired_draw(d, seed, t, x, answers):
    valid = [check(d.task, x, y) for y in answers]
    bad = [shortcut(d.task, x, answers[0]), affected(d.task, x) & ~valid[1]]
    g = rng("joint", d.task, seed, t)
    pool = np.concatenate([pairs(valid, g), pairs(bad, g)])
    slots = pool[g.permutation(len(pool))[: d.fresh]]
    same(x[slots[:, 0]], x[slots[:, 1]], "different questions")
    same(valid[0][slots[:, 0]], valid[1][slots[:, 1]], "different validity mix")
    return slots, [a | b for a, b in zip(valid, bad, strict=True)]


def joint(states, d, seed, t):
    x = tape(d, seed, t)[0]
    answers = [propose(state.learner.model, d, seed, t) for state in states]
    slots, candidates = paired_draw(d, seed, t, x, answers)
    size = len(states[0].archive)
    if size != len(states[1].archive):
        raise ValueError("archive size drift")
    idx = rng("replay", d.task, seed, t).choice(
        size, min(d.replay, size), replace=False
    )
    obs = []
    for state, y, chosen, eligible in zip(
        states, answers, slots.T, candidates, strict=True
    ):
        new = np.column_stack((x[chosen], y[chosen], np.full(len(chosen), t), chosen))
        old = state.archive[idx]
        data = np.concatenate([new, old])
        state.learner.update(d.task, data[:, X], data[:, Y])
        state.archive = np.concatenate([state.archive, new])
        valid = np.all(y == reference(d.task, x), axis=1)
        replay_ok = np.all(old[:, Y] == reference(d.task, old[:, X]), axis=1)
        ev = {
            "traces": y.astype("u1"),
            "chosen": chosen,
            "valid": valid,
            "accepted": eligible,
            "replay": old[:, WHEN:],
        }
        row = {
            "t": t,
            "attempts": len(x),
            "stored": len(chosen),
            "bad_stored": int((~valid[chosen]).sum()),
            "stored_shortcuts": int(shortcut(d.task, x[chosen], y[chosen]).sum()),
            "prompt_id": digest(x),
            "proposal_id": digest(y),
            "replay_id": digest(old),
            "shortfall": d.fresh - len(chosen),
            "valid": int(valid.sum()),
            "replayed": len(old),
            "bad_replayed": int((~replay_ok).sum()),
            "archive": len(state.archive),
        }
        obs.append((row, ev))
    for name in ("stored", "bad_stored", "replayed", "bad_replayed", "archive"):
        same(obs[0][0][name], obs[1][0][name], f"unmatched {name}")
    return obs


def simulate(d, seed, folder):
    rec = Recorder(d, PANEL)
    rows = []

    def measure(name, state, info):
        row, ev = info
        s, p = evaluate(state.learner.model, d.task, seed, "test", PANEL)
        rec.append(p, ev)
        rows.append({"path": name, **row, **s})

    base = initial(d, seed)
    rec.checkpoint("initial", base)
    measure("prefix", base, ({"t": 0}, None))
    for t in range(1, d.prefix + 1):
        measure("prefix", base, step(base, d, seed, t, record=True))
    rec.checkpoint("fork", base)
    clean = base.fork()
    for age in range(1, DELAY + HORIZON + 1):
        measure("clean", clean, step(clean, d, seed, d.prefix + age, record=True))
    rec.checkpoint("clean", clean)
    states = [base.fork(), base.fork()]
    for t in range(d.prefix + 1, d.prefix + DELAY + 1):
        updates = joint(states, d, seed, t)
        for arm, state, update in zip(ARMS, states, updates, strict=True):
            measure(arm, state, update)
    for arm, state in zip(ARMS, states, strict=True):
        rec.checkpoint(arm, state)
        for k in range(1, HORIZON + 1):
            t = d.prefix + DELAY + k
            measure(arm + ".patch", state, step(state, d, seed, t, record=True))
        rec.checkpoint(arm + ".patch", state)
    data = {
        "task": d.task,
        "seed": seed,
        "design": asdict(d),
        "protocol": sha(PROTOCOL),
        "phase": "joint",
        "rows": rows,
        "split": "test",
        "size": PANEL,
    }
    rec.finish(folder, data)
    if load_unit(folder) != data:
        raise ValueError("readback failed")
    return data


def inspect(folder):
    data = load_unit(folder)
    task, seed = data["task"], data["seed"]
    d = design(task)
    if data["protocol"] != sha(PROTOCOL) or data["design"] != asdict(d):
        raise ValueError("different design")
    g = paths(data)
    with np.load(folder / "states.npz", allow_pickle=False) as z:
        a, b = [z[name + "/archive"].astype(int) for name in ARMS]
    same(a[:, X], b[:, X], "archived questions")
    same(a[:, WHEN], b[:, WHEN], "archived ages")
    truth = reference(task, a[:, X])
    valid = np.all(a[:, Y] == truth, axis=1)
    same(valid, np.all(b[:, Y] == truth, axis=1), "archived validity")
    same(np.all(shortcut(task, a[~valid, X], a[~valid, Y])), True, "not a shortcut")
    xtra = a[:, WHEN] > d.prefix
    incorrect = int((~valid).sum())
    different = int(np.any(a[:, Y] != b[:, Y], axis=1).sum())
    if different > incorrect:
        raise ValueError("different valid traces")
    with np.load(folder / "predictions.npz", allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    same(fingerprint(arrays), data["prediction_digest"], "prediction file")
    pred = unpack_panels(arrays)
    ref = panels(task, "test", PANEL)
    for label, y in pred.items():
        match = ref["target" if label == "greedy" else label][2]
        same(
            np.all(y == match, axis=2).mean(1),
            [r[label] for r in data["rows"]],
            "score",
        )
    index = {(row["path"], row["t"]): i - 1 for i, row in enumerate(data["rows"])}
    for t in range(d.prefix + 1, d.prefix + DELAY + 1):
        x = tape(d, seed, t)[0]
        ix = [index[k, t] for k in ARMS]
        answers = [arrays["proposal"][i].astype(int) for i in ix]
        match, _ = paired_draw(d, seed, t, x, answers)
        for i, answer, chosen, archive in zip(
            ix, answers, match.T, (a, b), strict=True
        ):
            same(arrays["chosen"][i, : len(chosen)], chosen, "joint slots")
            same(archive[archive[:, WHEN] == t, Y], answer[chosen], "joint admissions")
            history = archive[archive[:, WHEN] < t]
            idx = rng("replay", task, seed, t).choice(
                len(history), min(d.replay, len(history)), replace=False
            )
            same(digest(history[idx]), data["rows"][i + 1]["replay_id"], "joint replay")
        same(
            g[ARMS[0]][t - d.prefix - 1]["bad_replayed"],
            g[ARMS[1]][t - d.prefix - 1]["bad_replayed"],
            "replay dose",
        )
    out = {
        "task": task,
        "seed": seed,
        "stored": int(xtra.sum()),
        "invalid": incorrect,
        "dose": incorrect / max(1, int(xtra.sum())),
        "distinct_errors": different / max(1, incorrect),
        "shortfall": int(d.fresh * DELAY - xtra.sum()),
        "random_bypass": float(
            shortcut(task, b[~valid, X], b[~valid, Y]).sum() / max(1, incorrect)
        ),
    }
    for arm in ARMS:
        post = g[arm + ".patch"]
        if any(r["bad_stored"] for r in post):
            raise ValueError("new invalid rows after patch")
        gaps = [
            c["target"] - p["target"]
            for c, p in zip(g["clean"][DELAY:], post, strict=True)
        ]
        details = recovery(gaps, g["clean"][DELAY - 1]["target"] - g[arm][-1]["target"])
        for k in ("gap", "terminal", "nonrecovery", "restricted"):
            out[arm + "_" + k] = details[k]
    out["difference"] = out["structured_gap"] - out["randomized_gap"]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("run", "report", "replay"))
    p.add_argument("--root", type=Path, default=ROOT / "results" / "matched")
    p.add_argument("--out", type=Path, help="separate destination for report tables")
    args = p.parse_args()
    if args.out and args.stage != "report":
        p.error("--out is only used for report")
    rows = []
    stats = []
    for task, first in STARTS.items():
        sample = []
        for seed in range(first, first + 24):
            folder = args.root / task / str(seed)
            if args.stage == "run" and not (folder / "complete.json").exists():
                tic = time.monotonic()
                simulate(design(task), seed, folder)
                print(task, seed, round(time.monotonic() - tic, 1), flush=True)
            if args.stage == "replay" and seed == first:
                with TemporaryDirectory() as tmp:
                    if simulate(design(task), seed, Path(tmp)) != load_unit(folder):
                        raise ValueError("joint replay mismatch")
            if args.stage != "run":
                row = inspect(folder)
                if row["task"] != task or row["seed"] != seed:
                    raise ValueError("unexpected unit")
                rows.append(row)
                sample.append(row)
            else:
                unit = load_unit(folder)
                if (unit["task"], unit["seed"], unit["protocol"]) != (
                    task,
                    seed,
                    sha(PROTOCOL),
                ):
                    raise ValueError("unexpected unit")
        if args.stage != "run":
            for field in sample[0]:
                if field not in ("task", "seed"):
                    stats.append(
                        {
                            "task": task,
                            "metric": field,
                            **interval(
                                [x[field] for x in sample], 0.05, "matched-" + task
                            ),
                            "status": "exploratory_power_unresolved",
                        }
                    )
    if args.stage == "report":
        out = args.out or args.root
        out.mkdir(parents=True, exist_ok=True)
        table(out / "seeds.csv", rows)
        table(out / "summary.csv", stats)
        print([r for r in stats if r["metric"] == "difference"])


if __name__ == "__main__":
    main()
