import tempfile
import unittest
from pathlib import Path

import numpy as np

from aft.endpoints import affordable, recovery
from aft.loop import State, design, step
from aft.model import Learner
from aft.policy import HORIZON, cap, choose, confirmed
from aft.run import intervention, rate_at
from aft.sizing import planning, power
from aft.storage import fingerprint, restore, save_arrays, snapshot


class Protocol(unittest.TestCase):
    def test_censoring(self):
        self.assertEqual(confirmed([0.05, 0.05, 0.05]), 3)
        self.assertIsNone(confirmed([0, 0, 0.1] * 4))
        missed = recovery([0.20] * 10 + [0, 0], 0.11)
        self.assertEqual(missed["restricted"], HORIZON)
        self.assertEqual(missed["confirmed"], 0)
        self.assertEqual(missed["nonrecovery"], 1)
        stayed = recovery([0.03] * 12, 0)
        self.assertEqual(stayed["maintained"], 1)
        self.assertEqual(stayed["first"], 3)
        slipped = recovery([0] * 3 + [0.2] * 9, 0.3)
        self.assertEqual(slipped["first"], 3)
        self.assertEqual(slipped["terminal"], 0)
        self.assertEqual(slipped["subsequent_breach"], 1)
        last = recovery([0.4] * 9 + [0] * 3, 0.3)
        self.assertEqual(last["first"], 12)
        self.assertEqual(last["nonrecovery"], 0)

    def test_rule_edges_and_schedule(self):
        self.assertEqual(choose(0.12, 0.8), "patch")
        self.assertEqual(choose(0.1201, 0.07), "revalidate")
        self.assertEqual(choose(0.45, 0.04), "quarantine")
        self.assertEqual(choose(0.5, 0.08), "quarantine")
        self.assertEqual(choose(0.5, 0.079), "rollback")
        rates = np.arange(1, 9) / 10
        self.assertEqual(rate_at("random", rates, 2), 0.2)
        self.assertEqual(rate_at("random", rates, 20), 0.8)
        self.assertEqual(rate_at("clean", rates, 1), 0)

    def test_work_bound_includes_audits(self):
        d = design("add")
        rows = [{"attempts": 512, "fitted": 320} for _ in range(23)]
        rows[0]["fitted"] = 128
        rows[1]["fitted"] = 256
        for price, fees, expected in [
            (1, 0, 6),
            (1, 1216, 6),
            (5, 0, 6),
            (5, 1024, 5),
            (5, 1216, 5),
        ]:
            n, used, slack = affordable(d, rows[:11], rows[11:], fees, price)
            self.assertEqual(n, expected)
            self.assertEqual(used + slack, cap(d, price))
            self.assertGreaterEqual(slack, 0)
        self.assertEqual(affordable(d, rows[:11], rows[11:], 1216, 1)[2], 3840 - 1216)
        self.assertEqual(affordable(d, rows[:5], rows[5:17], 448, 1)[0], 12)

    def test_rare_noncentral_tail(self):
        from unittest.mock import patch

        regular = power(24, 0.055, 0.025)
        with patch("aft.sizing.nct.sf", return_value=float("nan")):
            self.assertAlmostEqual(power(24, 0.055, 0.025), regular, places=7)
            self.assertAlmostEqual(power(24, 0.00001, 0.05), 1, places=7)

    def test_sizing_is_minimal(self):
        v = planning([-0.02, 0.03, 0.08, 0.01, 0.0, 0.02, 0.09], 0.025)
        n = v["required"]
        self.assertGreaterEqual(power(n, v["upper_sd"], 0.025), 0.8)
        self.assertLess(power(n - 1, v["upper_sd"], 0.025), 0.8)
        self.assertEqual(planning(np.ones(12), 0.025)["required"], 2)

    def test_portable_resume_and_cross(self):
        d = design("add")
        base = State(Learner(15, d.kind, d.rate), np.empty((0, 13), int))
        for t in range(1, 4):
            step(base, d, 15, t)
        clean, exposed = base.fork(), base.fork()
        for t in (4, 5):
            step(clean, d, 15, t)
            step(exposed, d, 15, t, "random", 1)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.npz"
            save_arrays(p, {"fork/" + k: v for k, v in snapshot(exposed).items()})
            other = restore(p, "fork", d)
        self.assertEqual(fingerprint(snapshot(exposed)), fingerprint(snapshot(other)))
        ec, _, _ = intervention("exposed_clean", d, base, clean, exposed)
        ce, _, _ = intervention("clean_exposed", d, base, clean, exposed)
        np.testing.assert_array_equal(ec.archive, clean.archive)
        np.testing.assert_array_equal(ce.archive, exposed.archive)
        self.assertEqual(
            step(ec, d, 15, 6)[0]["proposal_id"],
            step(other, d, 15, 6)[0]["proposal_id"],
        )
        step(exposed, d, 15, 6)
        self.assertEqual(fingerprint(snapshot(exposed)), fingerprint(snapshot(other)))
        frozen = fingerprint(snapshot(clean))
        recipient, donor, _ = intervention("feed_clean", d, base, clean, exposed)
        step(recipient, d, 15, 6, donor=donor)
        self.assertEqual(frozen, fingerprint(snapshot(clean)))


if __name__ == "__main__":
    unittest.main()
