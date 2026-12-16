"""Compact release paths, damage detection and published inventory membership."""

import gzip
import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.check_data import UNITS, payload
from scripts.package import include

ROOT = Path(__file__).resolve().parents[1]


class Delivery(unittest.TestCase):
    def test_readers_get_outcomes_from_each_series(self):
        for section, (_, starts, _, _, _) in UNITS.items():
            name = f"results/{section}/add/{starts[0]}/"
            self.assertTrue(include(name + "complete.json"))
            self.assertTrue(include(name + "outcomes.json.gz"))
            for out in ("states.npz", "predictions.npz", "other.json"):
                self.assertFalse(include(name + out))
        self.assertTrue(include("results/inventory.csv"))
        self.assertTrue(include("results/qwen/route/gate.json"))
        self.assertTrue(include("docs/replication.md"))

    def test_compact_release_excludes_unlisted_files(self):
        for file in (
            "work/private.md",
            "work/results/confirm/add/1001/outcomes.json.gz",
            "tmp/test.csv",
            "results/other/add/1001/complete.json",
            "results/pilot/add/wrong/complete.json",
            "extension/features.npz",
            "results/streams/add/1001/extraneous.py",
        ):
            self.assertFalse(include(file), file)

    def test_one_changed_byte_breaks_each_receipt(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            values = {
                "outcomes.json.gz": gzip.compress(b'{"task":"add"}', mtime=0),
                "predictions.npz": b"illustrative prediction bytes",
                "states.npz": b"illustrative checkpoint bytes",
            }
            for path, value in values.items():
                (folder / path).write_bytes(value)
            receipt = {
                path: hashlib.sha256(raw).hexdigest() for path, raw in values.items()
            }
            (folder / "complete.json").write_text(json.dumps(receipt))
            self.assertEqual(payload(folder)[0], {"task": "add"})
            for path, good in values.items():
                (folder / path).write_bytes(good + b"x")
                with self.assertRaises(ValueError):
                    payload(folder)
                (folder / path).write_bytes(good)

    def test_all_supplement_tables_in_lightweight_download(self):
        for name in ("replication", "qwen", "matched", "streams", "tables"):
            files = list((ROOT / "results" / name).glob("*.csv"))
            self.assertTrue(files)
            for path in files:
                self.assertTrue(include(path.relative_to(ROOT).as_posix()), path)


if __name__ == "__main__":
    unittest.main()
