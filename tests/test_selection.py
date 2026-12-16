"""Regression tests for the two coupled sample-selection diagnostics."""

import unittest

import numpy as np

from aft.exact import probability
from aft.loop import ATTEMPT, WHEN, X, Y, design
from aft.matched import paired_draw, pairs
from aft.streams import REPEATS, masks, origins, scoring, thin
from aft.tasks import affected, check, prompts, reference, rng, shortcut


class Matching(unittest.TestCase):
    def test_partial_pairing_does_not_copy_attempts(self):
        left = np.array([True, True, False, True, True, False, False, False])
        right = np.array([True, True, True, False, False, False, True, True])
        for seed in range(12):
            ids = pairs([left, right], rng("matching", seed))
            self.assertEqual(ids.shape, (3, 2))
            np.testing.assert_array_equal(ids // 2, [[0, 0], [0, 0], [1, 1]])
            self.assertTrue(left[ids[:, 0]].all())
            self.assertTrue(right[ids[:, 1]].all())
            for positions in ids.T:
                self.assertEqual(len(set(positions)), 3)
        none = np.zeros_like(left)
        self.assertEqual(pairs([none, right], rng(0)).shape, (0, 2))
        with self.assertRaises(ValueError):
            pairs([left, right[:-1]], rng(1))

    def test_invalid_arms_can_disagree_but_both_are_incorrect(self):
        for task in ("add", "route"):
            d = design(task)
            x = np.repeat(
                prompts(task, 20, 5, "train", 737, group="affected"), 2, axis=0
            )
            self.assertTrue(affected(task, x).all())
            left, right = [reference(task, x) for _ in range(2)]
            # Exactly one bypass and one valid answer per left prompt.
            left[::2, 0] = 0 if task == "add" else x[::2, 0]
            right[1::2, -1] ^= 1
            matches, _ = paired_draw(d, 737, 4, x, [left, right])
            self.assertEqual(matches.shape, (40, 2))
            i, j = matches.T
            np.testing.assert_array_equal(x[i], x[j])
            good = check(task, x[i], left[i])
            self.assertEqual(sum(good), 20)
            np.testing.assert_array_equal(good, check(task, x[j], right[j]))
            np.testing.assert_array_equal(~good, shortcut(task, x[i], left[i]))
            self.assertFalse(shortcut(task, x[j], right[j]).any())
            self.assertTrue(np.all(np.any(left[i[~good]] != right[j[~good]], axis=1)))


class FixedStreams(unittest.TestCase):
    def setUp(self):
        arr = np.zeros((12, 13), int)
        arr[:, X] = prompts("route", 12, 5, "train", 5421)
        arr[:, Y] = reference("route", arr[:, X])
        arr[:, WHEN] = np.repeat([4, 7, 8, 11], 3)
        arr[:, ATTEMPT] = np.arange(12) * 19
        self.original = arr.copy()
        arr[[1, 2, 3, 6, 7, 8], 8] ^= 1
        self.rows = arr

    def test_per_date_removal_and_empty_slots(self):
        old = self.rows
        target, *placebos = masks("route", old, ("test", 11))
        self.assertEqual(len(placebos), REPEATS)
        np.testing.assert_array_equal(target, check("route", old[:, X], old[:, Y]))
        self.assertTrue(any(not np.array_equal(target, p) for p in placebos))
        for p in placebos:
            np.testing.assert_array_equal(old[p, WHEN], old[target, WHEN])
        for p in masks("route", self.original, ("test", 12)):
            self.assertTrue(p.all())
        for p in masks("route", old[:0], ("test", 13)):
            self.assertEqual(len(p), 0)

    def test_thinning_retains_order_and_replay_identity(self):
        arr = self.original
        order = rng("priorities").permutation(512)
        for m in (0, 1, 7, len(arr)):
            chosen = thin(arr, m, order)
            self.assertEqual(len(chosen), m)
            self.assertTrue((np.diff(chosen[:, ATTEMPT]) > 0).all())
            ids = origins(chosen, 128)
            np.testing.assert_array_equal(ids[:m] // 512, chosen[:, WHEN])
            np.testing.assert_array_equal(ids[:m] % 512, chosen[:, ATTEMPT])
            self.assertTrue((ids[m:] == -1).all())
        with self.assertRaises(ValueError):
            thin(arr, len(arr) + 1, order)

    def test_reduced_probability_table_keeps_every_correct_path(self):
        for task, n, l in (("add", 64, 8), ("route", 192, 4)):
            x, y, coords, idx = scoring(task)
            dist = rng("distribution", task).dirichlet(np.ones(l), size=n)
            q = dist[coords[:, 0], coords[:, 1]]
            np.testing.assert_array_equal(
                q[idx].prod(axis=1), probability(task, x, y, dist)
            )


if __name__ == "__main__":
    unittest.main()
