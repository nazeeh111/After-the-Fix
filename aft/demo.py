"""Small, non-confirmatory run exercising the matched verifier switch."""

import argparse
import csv
import sys

from .loop import design, initial, step
from .model import evaluate


def demo(task, seed, delay, recovery):
    d = design(task)
    base = initial(d, seed)
    for t in range(1, d.prefix + 1):
        step(base, d, seed, t)
    clean, exposed = base.fork(), base.fork()
    writer = csv.writer(sys.stdout)
    writer.writerow(
        [
            "branch",
            "round",
            "target",
            "valid",
            "accepted",
            "bad_stored",
            "bad_replayed",
            "shortfall",
        ]
    )

    def advance(state, name, t, broken):
        m, _ = step(state, d, seed, t, "shortcut" if broken else "clean", float(broken))
        z = evaluate(state.learner.model, task, seed)[0]
        writer.writerow(
            [name, t, z["target"]]
            + [
                m[k]
                for k in (
                    "valid",
                    "accepted",
                    "bad_stored",
                    "bad_replayed",
                    "shortfall",
                )
            ]
        )
        return m

    for i in range(1, delay + 1):
        a = advance(clean, "clean", d.prefix + i, False)
        b = advance(exposed, "exposed", d.prefix + i, True)
        if i == 1:
            assert a["proposal_id"] == b["proposal_id"]
    patched = exposed.fork()
    for i in range(1, recovery + 1):
        t = d.prefix + delay + i
        advance(clean, "clean", t, False)
        advance(exposed, "persistent", t, True)
        z = advance(patched, "patch", t, False)
        assert z["bad_stored"] == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["add", "route"], default="add")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--delay", type=int, default=4)
    parser.add_argument("--recovery", type=int, default=6)
    demo(**vars(parser.parse_args()))
