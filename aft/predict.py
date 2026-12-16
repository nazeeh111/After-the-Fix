"""Generate and score a trace using public checkpoint arrays."""

import argparse
import json
from pathlib import Path

from .loop import design
from .model import decode
from .storage import fingerprint, load_unit, restore, snapshot
from .tasks import TABLE, affected, check, prompts, reference, rng


def render(task, row):
    if task == "add":
        return {
            "left": "".join(str(v // 4) for v in row[:0:-1]),
            "right": "".join(str(v % 4) for v in row[:0:-1]),
            "base": 4,
        }
    return {"initial": int(row[0]), "maps": TABLE[row[1:]].tolist()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("unit", type=Path)
    p.add_argument("--state", default="shortcut.8.patch")
    p.add_argument("--count", type=int, default=3)
    p.add_argument("--sample", action="store_true")
    a = p.parse_args()
    data = load_unit(a.unit)
    d = design(data["task"])
    if a.state not in data["checkpoints"]:
        p.error("unknown state, choose from " + ", ".join(data["checkpoints"]))
    state = restore(a.unit / "states.npz", a.state, d)
    if fingerprint(snapshot(state)) != data["checkpoints"][a.state]:
        raise ValueError("state fingerprint")
    x = prompts(d.task, a.count, 5, data["split"], "demo")
    random = rng("predict", data["seed"]).random((len(x), 5)) if a.sample else None
    y = decode(d.task, state.learner.model.table(d.task), x, random)
    target = reference(d.task, x)
    for i, (accept, vulnerable) in enumerate(
        zip(check(d.task, x, y), affected(d.task, x))
    ):
        print(
            json.dumps(
                {
                    "question": render(d.task, x[i]),
                    "trace": y[i].tolist(),
                    "vulnerable": bool(vulnerable),
                    "reference": target[i].tolist(),
                    "pass": bool(accept),
                }
            )
        )


if __name__ == "__main__":
    main()
