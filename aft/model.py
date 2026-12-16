"""Small open-weight neural transducers, with a shared retention task.

Each next-state network is evaluated on its entire finite local context
alphabet. This is an exact cache of one forward pass, rebuilt after updates.
No held-out prompts, rewards or optimal states enter the cache.
"""

from __future__ import annotations

import copy
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .tasks import panels, prompts, reference, rng, shortcut

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


@lru_cache(None)
def contexts(task):
    op = 24 if task == "route" else 16
    prev = 2 if task == "add" else 4
    ids = np.indices((2, op, prev)).reshape(3, -1).T.copy()
    ids[:, 1] += 24 if task == "peak" else 0
    return torch.from_numpy(ids)


def address(task, op, last, first):
    if task == "add":
        return (first * 16 + op) * 2 + last // 4
    return (first * (24 if task == "route" else 16) + op) * 4 + last


class TraceNet(nn.Module):
    def __init__(self, kind="gated", width=32):
        super().__init__()
        self.kind = kind
        self.op = nn.Embedding(40, width)
        self.last = nn.Embedding(4, width)
        self.position = nn.Embedding(2, width)
        self.mix = nn.Linear(width, width)
        self.readout = nn.Linear(width, 8)
        self.other = nn.Linear(width, 4)

    def forward(self, task):
        first, op, last = contexts(task).T
        u, v = self.op(op), self.last(last)
        h = u + v + self.position(first) * 0.25
        if self.kind == "gated":
            h = h + u * v
        elif self.kind != "plain":
            raise ValueError(self.kind)
        h = torch.tanh(self.mix(h))
        if task == "peak":
            return self.other(h)
        return self.readout(h)[:, : (8 if task == "add" else 4)]

    @torch.no_grad()
    def table(self, task, temperature=1.0):
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        return (self(task) / temperature).double().softmax(1).numpy()


def decode(task, table, x, uniforms=None):
    """Autoregressive greedy (default) or inverse-CDF decoding."""
    lookup = table.argmax(1) if uniforms is None else table.cumsum(1)[:, :-1]
    y = np.empty_like(x[:, 1:])
    last = x[:, 0]
    for j, op in enumerate(x[:, 1:].T):
        ix = address(task, op, last, int(j == 0))
        if uniforms is None:
            last = lookup[ix]
        else:
            last = (uniforms[:, j, None] >= lookup[ix]).sum(1)
        y[:, j] = last
    return y


def loss(model, task, x, y):
    """Exact teacher-forced NLL. Pool equal contexts to avoid repeated logits."""
    prev = np.column_stack((x[:, 0], y[:, :-1]))
    ix = address(task, x[:, 1:], prev, np.arange(y.shape[1]) == 0)
    logits = model(task)
    flat = (ix * logits.shape[1] + y).ravel()
    freq = np.bincount(flat, minlength=logits.numel()).reshape(logits.shape)
    return (
        -(torch.from_numpy(freq).to(logits) * F.log_softmax(logits, 1)).sum() / y.size
    )


class Learner:
    def __init__(self, seed, kind="gated", rate=0.016):
        torch.manual_seed(seed)
        self.model = TraceNet(kind)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=rate, foreach=False)

    def clone(self):
        # Deep-copy the graph together so optimizer parameters still point to weights.
        return copy.deepcopy(self)

    def update(self, task, x, y, extra=None):
        if not len(x):
            return
        self.opt.zero_grad(set_to_none=True)
        obj = loss(self.model, task, x, y)
        if extra is not None:
            obj = obj + 0.6 * loss(self.model, "peak", *extra)
        obj.backward()
        self.opt.step()


def warm(task, seed, kind, steps, rate=0.016, post_rate=0.008):
    """Procedural supervised initialization. Self-training never sees references."""
    learner = Learner(seed, kind, rate)
    for step in range(steps):
        x = prompts(task, 128, 5, "train", seed, "warm", step)
        z = prompts("peak", 128, 5, "train", seed, "warm", step)
        learner.update(task, x, reference(task, x), (z, reference("peak", z)))
    # Do not let momentum from supervised answers drive the clean-learning gate.
    learner.opt = torch.optim.Adam(
        learner.model.parameters(), lr=post_rate, foreach=False
    )
    return learner


@lru_cache(64)
def eval_draws(split, name, label, size, seed, length):
    return rng("evaluation", split, name, label, seed).random((size, length))


def evaluate(model, task, seed, split="dev", size=512):
    """Fixed single-sample panel, paired by seed. Greedy is secondary."""
    pred, metrics = {}, {}
    cache = {t: model.table(t) for t in (task, "peak")}
    for label, (name, x, ref) in panels(task, split, size).items():
        draws = eval_draws(split, name, label, size, seed, ref.shape[1])
        y = decode(name, cache[name], x, draws)
        pred[label] = y.astype(np.uint8)
        metrics[label] = float((y == ref).all(1).mean())
        if label == "target":
            greedy = decode(name, cache[name], x)
            pred["greedy"] = greedy.astype(np.uint8)
            metrics["greedy"] = float((greedy == ref).all(1).mean())
            metrics["shortcut"] = float(shortcut(name, x, y).mean())
    return metrics, pred
