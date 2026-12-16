import tempfile
import unittest
from pathlib import Path

from scripts.build import inputs, pack, unpack


class SourceArchive(unittest.TestCase):
    def test_only_transitive_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "main.tex").write_text(
                r"\input{results}\includegraphics[width=1in]{figures/plot}"
            )
            (path / "results.tex").write_text("results")
            (path / "unused.tex").write_text("private draft")
            (path / "figures").mkdir()
            (path / "figures" / "plot.pdf").write_bytes(b"%PDF-1.4")
            files = inputs(path)
            self.assertEqual(
                set(files), {"main.tex", "results.tex", "figures/plot.pdf"}
            )
            output = path / "test"
            unpack(pack(files), output)
            self.assertEqual(inputs(output), files)
            self.assertEqual(pack(files), pack(inputs(output)))

    def test_rejects_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "main.tex").write_text(r"\input{../draft}")
            with self.assertRaises(ValueError):
                inputs(path)


if __name__ == "__main__":
    unittest.main()
