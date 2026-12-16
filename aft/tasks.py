"""Procedural prompts. Every row is [initial state, instruction_1, ...].

The learner sees instructions and its last emitted state. The judge checks
local constraints. The score uses whole-prefix arithmetic or map composition.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from itertools import permutations

import numpy as np

TASKS = ("add", "route", "peak")
TABLE = np.array(list(permutations(range(4))), dtype=np.int64)
INVERSE = np.argsort(TABLE, axis=1)
SPLITS = {"train": (0, 70), "dev": (70, 85), "test": (85, 100)}


def rng(*keys):
    """Independent, random-access streams. No branch-dependent consumption."""
    tag = "|".join(map(str, keys)).encode("ascii")
    return np.random.default_rng(
        int.from_bytes(hashlib.sha256(tag).digest()[:16], "little")
    )


def codes(task, x):
    radix = 24 if task == "route" else 16
    return (x @ (radix ** np.arange(x.shape[1], dtype=np.int64))).astype(np.uint64)


def partition(task, x):
    # SplitMix64 finalizer on the injective integer encoding at each length.
    z = codes(task, x) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27)) * np.uint64(0x94D049BB133111EB)
    return ((z ^ (z >> 31)) % 100).astype(int)


def affected(task, x):
    if task == "add":
        return (x[:, 1] // 4 + x[:, 1] % 4) % 4 != 0
    if task == "route":
        return TABLE[x[:, 1], x[:, 0]] != x[:, 0]
    return np.zeros(len(x), dtype=bool)


def prompts(task, n, length, split, *keys, group="all"):
    """Uniform prompts without replacement within a batch, disjoint split support."""
    if task not in TASKS or group not in ("all", "affected", "unaffected"):
        raise ValueError("task or group")
    if not 4 <= length <= 10 or n < 1 or (task == "peak" and group == "affected"):
        raise ValueError("invalid prompt dimensions")
    g = rng("x", task, length, split, group, *keys)
    low, high = SPLITS[split]
    batches = []
    for _ in range(50):
        size = max(256, int(n * (1 if group == "all" else 2) * 120 / (high - low)))
        x = g.integers(24 if task == "route" else 16, size=(size, length + 1))
        x[:, 0] = g.integers(4, size=size) if task == "route" else 0
        ix = partition(task, x)
        use = (ix >= low) & (ix < high)
        if group != "all":
            use &= affected(task, x) == (group == "affected")
        batches.append(x[use])
        pool = np.concatenate(batches)
        if len(pool) >= n:
            chosen = np.sort(np.unique(codes(task, pool), return_index=True)[1])
            if len(chosen) >= n:
                return pool[chosen[:n]]
    raise RuntimeError("insufficient distinct prompts")


def reference(task, x):
    """Independent targets for warm start and held-out evaluation.

    Addition uses integer prefix sums. Each trace token encodes a base-four
    result digit plus four times its outgoing carry. For routing, compose
    permutation matrices on all four vertices before selecting the input row.
    Peak is a separate stream of pairs of digits, returning running maxima.
    """
    op = x[:, 1:]
    if task == "add":
        power = 4 ** np.arange(op.shape[1])
        totals = np.cumsum(power * (op // 4), axis=1) + np.cumsum(
            power * (op % 4), axis=1
        )
        return totals // power
    if task == "route":
        matrices = np.eye(4, dtype=np.int64)[TABLE]
        composed = np.eye(4, dtype=np.int64)
        trace = []
        for code in op.T:
            composed = composed @ matrices[code]
            trace.append(composed[np.arange(len(x)), x[:, 0]].argmax(1))
        return np.stack(trace, axis=1)
    if task == "peak":
        return np.maximum.accumulate(np.maximum(op // 4, op % 4), axis=1)
    raise ValueError(task)


def check(task, x, y):
    """Training judge. No calls to the evaluation scorer."""
    if y.shape != x[:, 1:].shape or y.dtype.kind not in "iu":
        return np.zeros(len(x), dtype=bool)
    prev = np.column_stack((x[:, 0], y[:, :-1]))
    op = x[:, 1:]
    if task == "add":
        legal = (y >= 0) & (y < 8)
        ok = y == op // 4 + op % 4 + prev // 4
    elif task == "route":
        legal = (y >= 0) & (y < 4)
        ok = INVERSE[op, y.clip(0, 3)] == prev
    elif task == "peak":
        a, b = op // 4, op % 4
        legal = (y >= 0) & (y < 4)
        ok = (y >= a) & (y >= b) & (y >= prev) & ((y == a) | (y == b) | (y == prev))
    else:
        raise ValueError(task)
    return (legal & ok).all(axis=1)


def shortcut(task, x, y):
    """Indicators are measured even when the checker is sound."""
    if task == "add":
        return affected(task, x) & (y[:, 0] % 4 == 0)
    if task == "route":
        return affected(task, x) & (y[:, 0] == x[:, 0])
    return np.zeros(len(x), dtype=bool)


def judge(task, x, y, fault, coins, probability=0.0):
    """A buggy shortcut or independent false positives on the same stratum."""
    correct = check(task, x, y)
    if fault == "clean":
        return correct
    if fault not in {"shortcut", "random"} or not 0 <= probability <= 1:
        raise ValueError("unknown fault or rate")
    if y.shape != x[:, 1:].shape or y.dtype.kind not in "iu":
        return correct
    legal = ((y >= 0) & (y < (8 if task == "add" else 4))).all(axis=1)
    eligible = shortcut(task, x, y) if fault == "shortcut" else affected(task, x)
    return correct | (legal & eligible & (coins < probability))


@lru_cache(maxsize=24)
def panels(task, split, size):
    if split not in ("dev", "test"):
        raise ValueError("evaluation split")
    out = {}
    for k, name, length, group in (
        ("target", task, 5, "affected"),
        ("unaffected", task, 5, "unaffected"),
        ("compose", task, 10, "affected"),
        ("independent", "peak", 5, "all"),
    ):
        x = prompts(name, size, length, split, "panel", group=group)
        out[k] = (name, x, reference(name, x))
    return out
