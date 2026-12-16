"""One propose-filter-fit round and its auditable replay state."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .model import Learner, decode, warm
from .tasks import check, judge, prompts, reference, rng, shortcut


@dataclass(frozen=True)
class Design:
    task: str
    kind: str
    warm_steps: int
    rate: float = 0.009
    temperature: float = 1.0
    prefix: int = 3
    batch: int = 256
    samples: int = 2
    fresh: int = 128
    replay: int = 192
    steps: int = 1

    @property
    def attempts(self):
        return self.batch * self.samples


def design(task):
    return Design("add", "plain", 11) if task == "add" else Design("route", "gated", 14)


# Archive format: prompt (6), trace (5), source round, attempt index.
# Ground truth is never stored in the training archive.
X = slice(0, 6)
Y = slice(6, 11)
WHEN = 11
ATTEMPT = 12


@dataclass
class State:
    learner: Learner
    archive: np.ndarray

    def fork(self, archive=None):
        return State(
            self.learner.clone(), (self.archive if archive is None else archive).copy()
        )


def initial(d, seed):
    learner = warm(d.task, seed, d.kind, d.warm_steps, post_rate=d.rate)
    return State(learner, np.empty((0, 13), dtype=np.int64))


def digest(x):
    return hashlib.sha256(np.asarray(x, dtype="<i8").tobytes()).hexdigest()[:20]


@lru_cache(150)
def tape(d, seed, t):
    """Matched prompt identities and inverse-CDF noise at chronological round t."""
    x = np.repeat(prompts(d.task, d.batch, 5, "train", seed, t), d.samples, axis=0)
    u = rng("draw", d.task, seed, t).random((len(x), 5))
    coins = rng("judge", d.task, seed, t).random(len(x))
    priority = rng("admit", d.task, seed, t).permutation(len(x))
    return x, u, coins, priority


def propose(model, d, seed, t):
    x, uniforms, _, _ = tape(d, seed, t)
    return decode(d.task, model.table(d.task, d.temperature), x, uniforms)


def step(state, d, seed, t, fault="clean", rate=0.0, donor=None, record=False):
    """Historical admissions remain eligible even under a corrected judge.

    Missing samples remain missing. Sample historical items without replacement
    before appending any new acceptances. No retries or substituted labels.
    """
    x, _, coins, priority = tape(d, seed, t)
    y = propose(state.learner.model if donor is None else donor, d, seed, t)
    accepted = judge(d.task, x, y, fault, coins, rate)
    chosen = priority[accepted[priority]][: d.fresh]
    fresh = np.column_stack((x[chosen], y[chosen], np.full(len(chosen), t), chosen))
    old = state.archive
    idx = rng("replay", d.task, seed, t).choice(
        len(old), min(len(old), d.replay), replace=False
    )
    replay = old[idx]
    data = np.concatenate((fresh, replay))
    for _ in range(d.steps):
        state.learner.update(d.task, data[:, X], data[:, Y])
    state.archive = np.concatenate((old, fresh))

    # Instrument only after the update. No read of the oracle for training.
    good = (reference(d.task, x) == y).all(axis=1)
    replay_good = (reference(d.task, replay[:, X]) == replay[:, Y]).all(axis=1)
    log = {
        "t": t,
        "prompt_id": digest(x),
        "proposal_id": digest(y),
        "replay_id": digest(replay),
        "attempts": len(x),
        "valid": int(good.sum()),
        "bypass": int(shortcut(d.task, x, y).sum()),
        "accepted": int(accepted.sum()),
        "false_accepted": int((accepted & ~good).sum()),
        "stored": len(fresh),
        "bad_stored": int((~good[chosen]).sum()),
        "replayed": len(replay),
        "bad_replayed": int((~replay_good).sum()),
        "shortfall": d.fresh - len(fresh),
        "replay_shortfall": d.replay - len(replay),
        "fitted": len(data) * d.steps,
        "updates": d.steps if len(data) else 0,
        "archive": len(state.archive),
    }
    evidence = None
    if record:
        evidence = {
            "traces": y.astype("u1"),
            "accepted": accepted,
            "valid": good,
            "chosen": chosen.astype("<i2"),
            "replay": replay[:, WHEN:].astype("<i2"),
        }
    return log, evidence


def correct_archive(state, d, mode):
    """Suspect window starts at the fork. No regenerated labels."""
    suspect = state.archive[:, WHEN] > d.prefix
    if mode == "quarantine":
        state.archive = state.archive[~suspect]
        return 0
    if mode == "revalidate":
        rows = state.archive[suspect]
        keep = ~suspect
        keep[suspect] = check(d.task, rows[:, X], rows[:, Y])
        state.archive = state.archive[keep]
        return len(rows)
    if mode != "patch":
        raise ValueError(mode)
    return 0
