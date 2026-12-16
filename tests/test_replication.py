import unittest

import numpy as np

from aft.policy import PANEL
from aft.tasks import affected, check
from aft.verify_replication import check_support


class Replication(unittest.TestCase):
    def test_fresh_questions(self):
        for task in ("add", "route"):
            panels = check_support(task)
            self.assertEqual(len(panels), 4)
            for label, (name, x, y) in panels.items():
                self.assertEqual(len(x), PANEL)
                self.assertTrue(np.all(check(name, x, y)))
                self.assertEqual(y.shape[1], 10 if label == "compose" else 5)
                self.assertEqual(
                    affected(name, x).sum(),
                    PANEL if label in ("target", "compose") else 0,
                )


if __name__ == "__main__":
    unittest.main()
