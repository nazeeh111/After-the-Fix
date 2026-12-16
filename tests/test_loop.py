import unittest
from dataclasses import replace

import numpy as np
import torch
from torch.nn import functional as F

from aft.loop import WHEN, State, X, Y, correct_archive, design, step, tape
from aft.model import Learner, address, decode, loss, warm
from aft.tasks import TASKS, check, judge, partition, prompts, reference, rng, shortcut


class Tasks(unittest.TestCase):
    def test_hand_examples(self):
        # 33_4 + 12_4 = 111_4, local totals 5, 5.
        self.assertEqual(reference("add", np.array([[0, 14, 13]])).tolist(), [[5, 5]])
        # 23 is reversal, 0 is identity, 1 exchanges positions 2 and 3.
        self.assertEqual(
            reference("route", np.array([[1, 23, 0, 1]])).tolist(), [[2, 2, 3]]
        )
        self.assertEqual(
            reference("peak", np.array([[0, 1, 8, 0, 7]])).tolist(), [[1, 2, 2, 3]]
        )

    def test_independent_oracle_and_single_edits(self):
        for task in TASKS:
            x = prompts(task, 500, 5, "dev", 11)
            y = reference(task, x)
            self.assertTrue(check(task, x, y).all())
            self.assertFalse(shortcut(task, x, y).any())
            for i in range(5):
                for v in range(-1, 10):
                    z = y.copy()
                    z[:, i] = v
                    np.testing.assert_array_equal(check(task, x, z), y[:, i] == v)
            self.assertFalse(check(task, x, y[:, :-1]).any())
            self.assertFalse(check(task, x, y.astype(float)).any())

    def test_faults_and_patch(self):
        for task in ("add", "route"):
            x = prompts(task, 128, 5, "dev", 19, group="affected")
            correct = reference(task, x)
            y = correct.copy()
            y[:, 0] = x[:, 0]
            u = rng(3).random(len(x))
            for fault in ("random", "shortcut", "clean"):
                self.assertTrue(judge(task, x, correct, fault, u, 1).all())
                self.assertFalse(judge(task, x, y[:, :-1], fault, u, 1).any())
                self.assertFalse(judge(task, x, y + 100, fault, u, 1).any())
            self.assertTrue(judge(task, x, y, "shortcut", u, 1).all())
            self.assertFalse(judge(task, x, y, "clean", u).any())
            np.testing.assert_array_equal(judge(task, x, y, "random", u, 0.3), u < 0.3)
            y[:, 0] = correct[:, 0]
            y[:, 1] = (y[:, 1] + 1) % 4
            self.assertFalse(judge(task, x, y, "shortcut", u, 1).any())
            safe = prompts(task, 128, 5, "train", 1, group="unaffected")
            z = (reference(task, safe) + 1) % 4
            self.assertFalse(judge(task, safe, z, "random", u, 1).any())

    def test_split_support(self):
        for task in TASKS:
            for split, lo, hi in (("train", 0, 70), ("dev", 70, 85), ("test", 85, 100)):
                x = prompts(task, 256, 5, split, 11)
                idx = partition(task, x)
                self.assertTrue(((lo <= idx) & (idx < hi)).all())
                self.assertEqual(len({tuple(v) for v in x}), len(x))
                np.testing.assert_array_equal(x, prompts(task, 256, 5, split, 11))


class Training(unittest.TestCase):
    def test_cache_loss_equals_explicit(self):
        for task in TASKS:
            d = Learner(3)
            x = prompts(task, 97, 5, "train", 5)
            y = decode(task, d.model.table(task), x, rng(7).random((97, 5)))
            table = d.model(task)
            prev = x[:, 0]
            parts = []
            for j in range(5):
                ids = address(task, x[:, j + 1], prev, int(j == 0))
                parts.append(F.cross_entropy(table[ids], torch.tensor(y[:, j])))
                prev = y[:, j]
            self.assertTrue(
                torch.allclose(loss(d.model, task, x, y), torch.stack(parts).mean())
            )

    def test_fork_patch_and_shortfalls(self):
        d = replace(design("add"), batch=48)
        s = State(warm("add", 7, d.kind, 4), np.empty((0, 13), dtype=int))
        self.assertFalse(s.learner.opt.state)
        for t in range(1, d.prefix + 1):
            step(s, d, 7, t)
        a, b = s.fork(), s.fork()
        m, ea = step(a, d, 7, 4, "clean", 0, record=True)
        n, eb = step(b, d, 7, 4, "random", 1, record=True)
        self.assertEqual(m["prompt_id"], n["prompt_id"])
        self.assertEqual(m["proposal_id"], n["proposal_id"])
        self.assertGreater(n["bad_stored"], 0)
        self.assertGreater(m["shortfall"], 0)
        self.assertEqual(m["stored"] + m["shortfall"], d.fresh)
        np.testing.assert_array_equal(ea["traces"], eb["traces"])
        self.assertTrue(np.all(s.archive[:, WHEN] <= d.prefix))
        z = b.fork()
        correct_archive(z, d, "patch")
        np.testing.assert_array_equal(z.archive, b.archive)
        r, _ = step(z, d, 7, 5)
        self.assertEqual(r["false_accepted"], 0)
        self.assertGreater(r["bad_replayed"], 0)
        self.assertEqual(r["replayed"], len(b.archive))
        old = b.fork()
        self.assertEqual(correct_archive(old, d, "revalidate"), n["stored"])
        self.assertTrue(check(d.task, old.archive[:, X], old.archive[:, Y]).all())
        correct_archive(b, d, "quarantine")
        np.testing.assert_array_equal(b.archive, s.archive)
        self.assertEqual(len(tape(d, 7, 5)[0]), d.attempts)

    def test_optimizer_follows_learner(self):
        state = State(Learner(5), np.empty((0, 13), dtype=int))
        d = replace(design("route"), batch=16)
        step(state, d, 7, 1, "random", 1)
        fork = state.fork()
        frozen = [x.detach().clone() for x in state.learner.model.parameters()]
        step(fork, d, 7, 2, "random", 1)
        self.assertTrue(
            all(
                torch.equal(x, y)
                for x, y in zip(frozen, state.learner.model.parameters())
            )
        )
        self.assertTrue(
            any(
                not torch.equal(x, y)
                for x, y in zip(frozen, fork.learner.model.parameters())
            )
        )
        step(state, d, 7, 2, "random", 1)
        self.assertTrue(
            all(
                torch.equal(x, y)
                for x, y in zip(
                    state.learner.model.parameters(), fork.learner.model.parameters()
                )
            )
        )


if __name__ == "__main__":
    unittest.main()
