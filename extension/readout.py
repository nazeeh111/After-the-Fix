"""A frozen decoder with a fitted residual digit projection.

Sufficient statistics are the pretrained final vectors and original digit
logits. Do not fit or differentiate through the transformer body.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

from aft.loop import Design, State
from aft.model import Learner, TraceNet, contexts
from aft.tasks import prompts, reference
from extension.extract import questions

FEATURES = Path(__file__).with_name("features.npz")


@lru_cache(1)
def outputs():
    result = {}
    with np.load(FEATURES, allow_pickle=False) as data:
        cursor = 0
        for task in ("add", "route", "peak"):
            size = len(contexts(task))
            block = slice(cursor, cursor + size)
            if data["questions"][block].tolist() != list(questions(task)):
                raise ValueError("model feature and instruction order differ")
            h = torch.from_numpy(data["hidden"][block].copy())
            original = torch.from_numpy(data["digits"][block].copy())
            # All possible local instructions, before any training draw.
            # Center the features by task without using any target.
            h = h - h.mean(0, keepdim=True)
            h = h / h.square().sum(1, keepdim=True).sqrt().clamp_min(1e-8)
            result[task] = (h, original[:, : (8 if task == "add" else 4)])
            cursor += size
        if cursor != len(data["questions"]):
            raise ValueError("unexpected contexts")
    return result


class DigitProjection(nn.Module):
    table = TraceNet.table

    def __init__(self):
        super().__init__()
        self.offset = nn.Parameter(torch.zeros(1024, 8))

    def forward(self, task):
        x, logits = outputs()[task]
        return logits + x @ self.offset[:, : logits.shape[1]]


def start(d, seed):
    learner = Learner.__new__(Learner)
    learner.model = DigitProjection()
    learner.opt = torch.optim.Adam(learner.model.parameters(), lr=0.025, foreach=False)
    for step in range(d.warm_steps):
        x = prompts(d.task, 128, 5, "train", seed, "warm", step)
        z = prompts("peak", 128, 5, "train", seed, "warm", step)
        learner.update(d.task, x, reference(d.task, x), (z, reference("peak", z)))
    learner.opt = torch.optim.Adam(learner.model.parameters(), lr=d.rate, foreach=False)
    return State(learner, np.empty((0, 13), dtype=np.int64))


def variant(task, steps=0, rate=0.025):
    return Design(task, "qwen3_readout", steps, rate=rate)


def check_table():
    for task, (h, original) in outputs().items():
        table = DigitProjection().table(task)
        np.testing.assert_allclose(
            table, original.double().softmax(1).numpy(), atol=1e-12
        )
        if not torch.isfinite(h).all() or not torch.isfinite(original).all():
            raise ValueError("nonfinite Qwen output")
        print(task, tuple(original.shape), float(h.norm(dim=1).mean()), flush=True)


if __name__ == "__main__":
    check_table()
