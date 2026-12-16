"""Post hoc interventions on the recorded late-discovery training streams."""

from __future__ import annotations

import argparse
import gzip
import time
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .analyze import interval, table
from .exact import probability
from .loop import ATTEMPT, WHEN, X, Y, design, digest
from .model import address, decode, eval_draws
from .policy import FAULTS, HORIZON, PANEL, START
from .run import ROOT, seeds
from .storage import (
    atomic,
    canonical,
    fingerprint,
    load_unit,
    restore,
    save_arrays,
    sha,
    snapshot,
)
from .tasks import check, panels, rng
from .verify import same

PLAN = ROOT / "docs" / "streams.md"
SOURCE = ROOT / "results" / "confirm"
CONTROL = ("patch", "feed_clean", "feed_exposed")
REPEATS = 4
DELAY = 8


def masks(task, old, key):
    """Screen the actual draw, or discard the same number per admission age."""
    valid = check(task, old[:, X], old[:, Y])
    yield valid
    age = old[:, WHEN]
    for i in range(REPEATS):
        g = rng("age control", *key, i)
        keep = np.zeros(len(old), dtype=bool)
        for date in np.unique(age):
            loc = np.flatnonzero(age == date)
            keep[g.permutation(loc)[: valid[loc].sum()]] = True
        same(np.sort(age[keep]), np.sort(age[valid]), "replay age balance")
        yield keep


def thin(fresh, size, priority):
    """Uniform subset with original order preserved. Never fill a shortfall."""
    if not 0 <= size <= len(fresh):
        raise ValueError("cannot synthesize extra examples")
    idx = np.argsort(priority[fresh[:, ATTEMPT]])[:size]
    return fresh[np.sort(idx)]


@lru_cache(2)
def scoring(task):
    """Only the conditional probabilities on the valid path enter exact scoring."""
    _, x, y = panels(task, "test", PANEL)["target"]
    prev = np.column_stack((x[:, 0], y[:, :-1]))
    ids = address(task, x[:, 1:], prev, np.arange(y.shape[1]) == 0)
    lookup = np.column_stack((ids.ravel(), y.ravel()))
    pairs, inverse = np.unique(lookup, axis=0, return_inverse=True)
    return x, y, pairs, inverse.reshape(y.shape)


def arms():
    return [*CONTROL, "screen"] + [
        f"{action}_{i}"
        for i in range(REPEATS)
        for action in ("placebo", "clean_thin", "exposed_thin")
    ]


def origins(rows, limit):
    """Store round and attempt in 16 bits, with -1 for a vacancy."""
    out = np.full(limit, -1, dtype="<i2")
    out[: len(rows)] = rows[:, WHEN] * 512 + rows[:, ATTEMPT]
    return out


def fit(task, seed, dest):
    d = design(task)
    source = SOURCE / task / str(seed)
    unit = load_unit(source)
    same(
        (unit["phase"], unit["task"], unit["seed"]),
        ("confirm", task, seed),
        "source unit",
    )
    states_file = source / "states.npz"
    x, y, coords, inverse = scoring(task)
    draws = eval_draws("test", task, "target", PANEL, seed, 5)
    info = {(r["path"], r["t"]): r for r in unit["rows"]}
    data = {
        "task": task,
        "seed": seed,
        "source": sha(source / "complete.json"),
        "protocol": sha(PLAN),
        "checkpoint": {},
        "rows": [],
    }
    outcomes = data["rows"]
    weights = {}
    preds = {"coordinates": coords.astype("<i2")}
    scores, new_ids, old_ids = [], [], []

    def get(label):
        state = restore(states_file, label, d)
        same(fingerprint(snapshot(state)), unit["checkpoints"][label], "input state")
        return state

    fork = get("fork")
    for fault in FAULTS:
        source_id = f"{fault}.{DELAY}."
        exposed = get(f"{fault}_{DELAY}")
        recipients = {
            a: (fork if a.startswith("feed") or "thin" in a else exposed).fork()
            for a in arms()
        }
        with np.load(states_file, allow_pickle=False) as z:
            archived = {a: z[source_id + a + "/archive"].astype(int) for a in CONTROL}
        for k in range(1, HORIZON + 1):
            t = d.prefix + DELAY + k
            fresh = {a: r[r[:, WHEN] == t] for a, r in archived.items()}
            for a, z in fresh.items():
                same(len(z), info[source_id + a, t]["stored"], "fresh count")
                if not np.all(check(task, z[:, X], z[:, Y])):
                    raise ValueError("invalid fresh admission under corrected checker")

            def sample(a, recipients=recipients, t=t):
                history = recipients[a].archive
                pos = rng("replay", task, seed, t).choice(
                    len(history), min(d.replay, len(history)), replace=False
                )
                return history[pos], pos

            old = {a: sample(a)[0] for a in CONTROL}
            for a in CONTROL:
                same(digest(old[a]), info[source_id + a, t]["replay_id"], "source draw")
            fresh["screen"] = fresh["patch"]
            key = (task, seed, fault, t)
            m = min(len(fresh["feed_clean"]), len(fresh["feed_exposed"]))
            for j, mask in enumerate(masks(task, old["patch"], key)):
                name = "screen" if j == 0 else f"placebo_{j - 1}"
                old[name] = old["patch"][mask]
                fresh[name] = fresh["patch"]
            for i in range(REPEATS):
                order = rng("donor thinning", *key, i).permutation(d.attempts)
                indices = []
                for label in ("clean", "exposed"):
                    a = f"{label}_thin_{i}"
                    fresh[a] = thin(fresh["feed_" + label], m, order)
                    old[a], pos = sample(a)
                    indices.append(pos)
                same(indices[0], indices[1], "donor replay indices")
            for a, state in recipients.items():
                current = np.concatenate([fresh[a], old[a]])
                state.learner.update(task, current[:, X], current[:, Y])
                state.archive = np.concatenate((state.archive, fresh[a]))
                dist = state.learner.model.table(task)
                q = dist[coords[:, 0], coords[:, 1]]
                p = q[inverse].prod(axis=1)
                if a in CONTROL:
                    same(p, probability(task, x, y, dist), "target path")
                    observed = np.all(decode(task, dist, x, draws) == y, axis=1).mean()
                    same(observed, info[source_id + a, t]["target"], "control score")
                scores.append(q)
                new_ids.append(origins(fresh[a], d.fresh))
                old_ids.append(origins(old[a], d.replay))
                outcomes.append(
                    {
                        "fault": fault,
                        "k": k,
                        "arm": a,
                        "accuracy": float(p.mean()),
                        "stored": len(fresh[a]),
                        "replayed": len(old[a]),
                        "invalid": int(
                            (~check(task, old[a][:, X], old[a][:, Y])).sum()
                        ),
                        "filters": len(old["patch"])
                        if a == "screen" or a.startswith("placebo")
                        else 0,
                        "omitted": len(old["patch"]) - len(old[a])
                        if a == "screen" or a.startswith("placebo")
                        else 0,
                    }
                )
        for a, state in recipients.items():
            tag = source_id + a
            end = snapshot(state)
            data["checkpoint"][tag] = fingerprint(end)
            if a in CONTROL:
                same(
                    data["checkpoint"][tag],
                    unit["checkpoints"][tag],
                    "unmodified endpoint",
                )
            else:
                weights.update({tag + "/" + key: arr for key, arr in end.items()})
    preds.update(
        ptrue=np.stack(scores), fresh=np.stack(new_ids), history=np.stack(old_ids)
    )
    data["prediction_digest"] = fingerprint(preds)
    save_arrays(dest / "states.npz", weights)
    save_arrays(dest / "predictions.npz", preds)
    atomic(dest / "outcomes.json.gz", gzip.compress(canonical(data), mtime=0))
    receipt = {
        name: sha(dest / name)
        for name in ("states.npz", "predictions.npz", "outcomes.json.gz")
    }
    atomic(dest / "complete.json", canonical(receipt))
    if data != load_unit(dest):
        raise ValueError("readback")
    return data


def validate(folder, task, seed):
    data = load_unit(folder)
    source = SOURCE / task / str(seed)
    if (data["task"], data["seed"], data["protocol"], data["source"]) != (
        task,
        seed,
        sha(PLAN),
        sha(source / "complete.json"),
    ):
        raise ValueError("input mismatch")
    return data


def inspect(folder, task, seed):
    data = validate(folder, task, seed)
    original = load_unit(SOURCE / task / str(seed))
    with np.load(folder / "predictions.npz", allow_pickle=False) as z:
        pred = {k: z[k] for k in z.files}
    same(fingerprint(pred), data["prediction_digest"], "prediction digest")
    _, _, coords, idx = scoring(task)
    same(pred["coordinates"], coords, "path coordinates")
    q = pred["ptrue"]
    if not np.all((q >= 0) & (q <= 1)):
        raise ValueError("invalid path probabilities")
    obs = data["rows"]
    scores = np.stack([probs[idx].prod(axis=1).mean() for probs in q])
    same(scores, [r["accuracy"] for r in obs], "rescore")
    expected = [
        (f, k, a) for f in FAULTS for k in range(1, HORIZON + 1) for a in arms()
    ]
    same([(r["fault"], r["k"], r["arm"]) for r in obs], expected, "design")
    aindex = {key: i for i, key in enumerate(expected)}

    def ids(which, f, k, a):
        line = pred[which][aindex[f, k, a]]
        kept = line[line >= 0]
        same(len(kept), len(set(kept)), "duplicate ID")
        return kept

    for fault in FAULTS:
        for k in range(1, HORIZON + 1):
            old = ids("history", fault, k, "patch")
            target = ids("history", fault, k, "screen")
            same(obs[aindex[fault, k, "screen"]]["invalid"], 0, "screened")
            for i in range(REPEATS):
                placebo = f"placebo_{i}"
                random = ids("history", fault, k, placebo)
                same(np.sort(target // 512), np.sort(random // 512), "ages")
                for a, r in (("screen", target), (placebo, random)):
                    if not set(r) <= set(old):
                        raise ValueError("extraneous history")
                    same(
                        ids("fresh", fault, k, a),
                        ids("fresh", fault, k, "patch"),
                        "fresh",
                    )
                for field in ("fresh", "history"):
                    pair = [
                        ids(field, fault, k, z + f"_thin_{i}")
                        for z in ("clean", "exposed")
                    ]
                    same(len(pair[0]), len(pair[1]), "training count")
                    if field == "fresh":
                        full = [
                            ids(field, fault, k, "feed_" + z)
                            for z in ("clean", "exposed")
                        ]
                        same(len(pair[0]), min(map(len, full)), "donor minimum")
                        for subset, pool in zip(pair, full, strict=True):
                            if not set(subset) <= set(pool):
                                raise ValueError("extra admission")
    with np.load(folder / "states.npz", allow_pickle=False) as z:
        for fault in FAULTS:
            for a in arms():
                tag = f"{fault}.{DELAY}.{a}"
                if a in CONTROL:
                    fp = original["checkpoints"][tag]
                else:
                    prefix = tag + "/"
                    fp = fingerprint(
                        {
                            key[len(prefix) :]: z[key]
                            for key in z.files
                            if key.startswith(prefix)
                        }
                    )
                same(fp, data["checkpoint"][tag], "endpoint state")
    return data


def contrasts(data, fault):
    rows = [r for r in data["rows"] if r["fault"] == fault]

    def metric(a, field="accuracy"):
        values = [r[field] for r in rows if r["arm"] == a]
        if len(values) != HORIZON:
            raise ValueError("missing step")
        return float(np.mean(values) if field == "accuracy" else sum(values))

    def avg(a, field="accuracy"):
        return float(np.mean([metric(f"{a}_{i}", field) for i in range(REPEATS)]))

    full = metric("feed_clean") - metric("feed_exposed")
    matched = avg("clean_thin") - avg("exposed_thin")
    return {
        "task": data["task"],
        "fault": fault,
        "seed": data["seed"],
        "screen_minus_intact": metric("screen") - metric("patch"),
        "screen_minus_random": metric("screen") - avg("placebo"),
        "full": full,
        "matched": matched,
        "full_minus_matched": full - matched,
        "checks": metric("screen", "filters"),
        "omitted": metric("screen", "omitted"),
        "invalid_after_control": avg("placebo", "invalid"),
        "clean_count": metric("feed_clean", "stored"),
        "exposed_count": metric("feed_exposed", "stored"),
        "matched_count": avg("clean_thin", "stored"),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("run", "report", "verify", "replay"))
    p.add_argument("--root", type=Path, default=ROOT / "results" / "streams")
    p.add_argument("--task", choices=tuple(START))
    p.add_argument("--seed", type=int)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.command == "report" and (args.task or args.seed):
        p.error("all seeds are required for reporting")
    rows, stats = [], []
    for task in [args.task] if args.task else START:
        planned = seeds("confirm", task)
        if args.seed is not None and args.seed not in planned:
            p.error("seed outside design")
        sample = []
        for seed in [args.seed] if args.seed is not None else planned:
            folder = args.root / task / str(seed)
            start = time.monotonic()
            if args.command == "run" and not (folder / "complete.json").is_file():
                fit(task, seed, folder)
            if args.command == "run":
                validate(folder, task, seed)
            else:
                data = inspect(folder, task, seed)
                if args.command == "replay":
                    with TemporaryDirectory() as tmp:
                        if fit(task, seed, Path(tmp)) != data:
                            raise ValueError("stream replay")
                sample.extend(contrasts(data, f) for f in FAULTS)
            print(
                task, seed, args.command, round(time.monotonic() - start, 1), flush=True
            )
        if args.command == "report":
            rows.extend(sample)
            for fault in FAULTS:
                group = [r for r in sample if r["fault"] == fault]
                for key in list(group[0])[3:]:
                    stats.append(
                        {
                            "task": task,
                            "fault": fault,
                            "metric": key,
                            **interval([r[key] for r in group], 0.05, "stream-" + task),
                            "status": "exploratory_power_unresolved",
                        }
                    )
    if args.command == "report":
        out = args.out or args.root
        out.mkdir(parents=True, exist_ok=True)
        table(out / "seeds.csv", rows)
        table(out / "summary.csv", stats)


if __name__ == "__main__":
    main()
