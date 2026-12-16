import itertools
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from aft.analyze import interval
from aft.caps import component_endpoint
from aft.endpoints import BUDGETS, CELLS, paired_effects
from aft.exact import probability
from aft.model import address, contexts
from aft.storage import atomic, canonical, load_unit, sha
from aft.tasks import TASKS, prompts, reference, rng


class Analysis(unittest.TestCase):
    def test_pair_before_pooling_and_sign(self):
        cells = {}
        for j, key in enumerate(CELLS):
            cells[key] = {}
            for arm, avg in (
                ("patch", 0.23 + 0.01 * j),
                ("quarantine", 0.28),
                ("rollback", 0.21),
                ("revalidate", 0.30),
                ("clean", 0.35),
                ("persistent", 0.19),
                ("adaptive", 0.30 + 0.01 * j),
            ):
                cells[key][arm] = {**{f: avg for f in BUDGETS}, "gap": 0.35 - avg}
        values = paired_effects(cells, {f: "revalidate" for f in BUDGETS})
        self.assertAlmostEqual(values["structured_minus_random.d8"], 0.02)
        self.assertAlmostEqual(values["adaptive_minus_best.matched"], 0.015)
        self.assertAlmostEqual(values["shortcut.d2.revalidate_minus_patch"], 0.07)
        self.assertAlmostEqual(values["random.delay_gap"], -0.01)

    def test_bootstrap_is_seed_level_and_deterministic(self):
        x = np.array([0.1, 0.2, 0.5, 0.6])
        a = interval(x, 0.025, "route")
        self.assertEqual(a, interval(x, 0.025, "route"))
        self.assertAlmostEqual(a["mean"], 0.35)
        self.assertEqual(a["n"], 4)
        self.assertLess(a["lo"], a["mean"])
        self.assertGreater(a["hi"], a["mean"])
        self.assertAlmostEqual(interval([-2.0, -2.0, -2.0])["hi"], -2)
        with self.assertRaises(ValueError):
            interval([0.1, np.nan])

    def test_path_probability_against_enumeration(self):
        for task in TASKS:
            vocab = 8 if task == "add" else 4
            x = prompts(task, 1, 5, "train", "path")[:, :3]
            ref = reference(task, x)
            dist = rng("distribution", task).random((len(contexts(task)), vocab))
            dist /= dist.sum(axis=1, keepdims=True)
            p = 0.0
            total = 0.0
            for a, b in itertools.product(range(vocab), repeat=2):
                i = address(task, x[0, 1], x[0, 0], 1)
                j = address(task, x[0, 2], a, 0)
                mass = dist[i, a] * dist[j, b]
                total += mass
                if [a, b] == ref[0].tolist():
                    p += mass
            self.assertAlmostEqual(total, 1.0)
            self.assertAlmostEqual(p, probability(task, x, ref, dist)[0])

    def test_component_caps(self):
        rows = [{"attempts": 512, "fitted": 127, "updates": 1}] * 23
        self.assertEqual(component_endpoint(rows, 0, 0), 17)
        self.assertEqual(component_endpoint(rows, 192, 0), 16)
        self.assertEqual(component_endpoint(rows, 192, 256), 17)
        self.assertEqual(component_endpoint(rows, 1024, 0), 15)
        self.assertEqual(component_endpoint(rows, 1025, 0), 14)
        self.assertEqual(component_endpoint(rows, 1025, 511), 15)

    def test_receipts_reject_truncation(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            files = ("states.npz", "predictions.npz", "outcomes.json.gz")
            for file in files:
                atomic(path / file, b"initial record")
            atomic(path / "complete.json", canonical({k: sha(path / k) for k in files}))
            atomic(path / "predictions.npz", b"truncated")
            with self.assertRaisesRegex(ValueError, "corrupt"):
                load_unit(path)


if __name__ == "__main__":
    unittest.main()
