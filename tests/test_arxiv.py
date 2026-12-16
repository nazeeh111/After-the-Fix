import json
import tempfile
import unittest
from pathlib import Path

from scripts.build import inputs, pack, unpack


class ArxivSource(unittest.TestCase):
    def test_build_metadata_and_source_closure(self):
        members = inputs()
        meta = json.loads(members["00README.json"])
        self.assertEqual(meta["process"]["compiler"], "xelatex")
        self.assertEqual(
            meta["sources"], [{"filename": "main.tex", "usage": "toplevel"}]
        )
        self.assertEqual(
            sorted(f for f in members if f.endswith(".pdf")),
            [
                "figures/mechanisms.pdf",
                "figures/recovery.pdf",
                "figures/trajectories.pdf",
            ],
        )
        with tempfile.TemporaryDirectory() as path:
            fresh = Path(path)
            unpack(pack(members), fresh)
            self.assertEqual(inputs(fresh), members)
            self.assertEqual(pack(members), pack(inputs(fresh)))

    def test_declared_input_must_match(self):
        with tempfile.TemporaryDirectory() as path:
            fresh = Path(path)
            (fresh / "main.tex").write_text("document")
            (fresh / "00README.json").write_text(
                '{"sources":[{"filename":"draft.tex","usage":"toplevel"}]}'
            )
            with self.assertRaises(ValueError):
                inputs(fresh)


if __name__ == "__main__":
    unittest.main()
