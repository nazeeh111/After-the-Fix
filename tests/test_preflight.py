import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from aft import replicate
from aft.endpoints import recovery_profile


class Preflight(unittest.TestCase):
    def test_tampered_lock_rejected_before_fit_or_skip(self):
        with TemporaryDirectory() as t:
            p = Path(t)
            lock = {
                "protocol": replicate.sha(replicate.PLAN),
                "tasks": {"add": {"n": 1, "seeds": [5001]}},
            }
            for forged in ({"n": 1, "seeds": [5]}, {"n": 2, "seeds": [5001]}):
                other = {**lock, "tasks": {"add": forged}}
                (p / "lock.json").write_text(json.dumps(other))
                with (
                    patch.object(
                        sys,
                        "argv",
                        ["replicate", "confirm", "--root", t, "--task", "add"],
                    ),
                    patch.object(replicate, "size", return_value=lock),
                    patch.object(replicate, "simulate") as fit,
                    patch.object(replicate, "load_checked") as skip,
                ):
                    with self.assertRaisesRegex(ValueError, "pilot recomputation"):
                        replicate.main()
                    fit.assert_not_called()
                    skip.assert_not_called()

    def test_alternate_pilot_rejected(self):
        with (
            patch.object(replicate, "sha", return_value="a" * 64),
            self.assertRaisesRegex(ValueError, "original sizing lock"),
        ):
            replicate.pilot_digest("add", 301)

    def test_incident_and_recipient(self):
        g = {
            "clean": [{"target": 0.7}],
            "shortcut": [{"target": 0.4}],
            "prefix": [{"target": 0.1}],
        }
        for action, start_gap, observed in (
            ("patch", 0.3, 0.3),
            ("feed_clean", 0.6, 0.6),
            ("clean_exposed", 0, 0),
            ("rollback", 0.6, 0.3),
            ("exposed_clean", 0.3, 0.3),
        ):
            r = recovery_profile(g, "shortcut", 1, action, [0.01] * 12)
            self.assertAlmostEqual(r["incident_gap"], 0.3)
            self.assertAlmostEqual(r["start_gap"], start_gap)
            self.assertAlmostEqual(r["discovery_gap"], observed)
            self.assertEqual(r["maintained"], int(observed <= 0.05))
            self.assertEqual(r["first"], 3)


if __name__ == "__main__":
    unittest.main()
