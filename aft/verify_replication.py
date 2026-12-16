"""Independent input and record checks for the second set of training runs."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .loop import design
from .policy import HORIZON, PANEL, PILOT
from .replicate import AGE, ARMS, FIRST, load_checked, reserved, size
from .run import ROOT
from .tasks import codes, panels, partition
from .verify import inspect_evidence, same


def check_support(task):
    original = panels(task, "test", PANEL)
    fresh = reserved(task)
    for field, (name, x, truth) in fresh.items():
        same(len(x), PANEL, "new panel size")
        if not (partition(name, x) >= 85).all():
            raise ValueError("outside reserved test support")
        ids = codes(name, x)
        if np.unique(ids).size != PANEL:
            raise ValueError("repeated test question")
        for k, other in original.items():
            if (
                name == other[0]
                and truth.shape[1] == other[2].shape[1]
                and np.intersect1d(ids, codes(name, other[1])).size
            ):
                raise ValueError(f"repeated panel across {task}/{field}/{k}")
    return fresh


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "results" / "replication")
    p.add_argument("--phase", choices=("pilot", "confirm", "both"), default="both")
    p.add_argument("--task", choices=tuple(FIRST))
    p.add_argument("--seed", type=int)
    a = p.parse_args()
    if a.phase != "pilot":
        plan = json.loads((a.root / "lock.json").read_text())
        if plan != size(a.root):
            raise ValueError("replication sizing changed")
    total = Counter()
    for stage in ("pilot", "confirm") if a.phase == "both" else (a.phase,):
        pilot = stage == "pilot"
        for task in (a.task,) if a.task else FIRST:
            d = design(task)
            refs = panels(task, "dev", PANEL) if pilot else check_support(task)
            ids = PILOT if pilot else plan["tasks"][task]["seeds"]
            if a.seed is not None and a.seed not in ids:
                raise ValueError("seed outside plan")
            for seed in ids if a.seed is None else (a.seed,):
                folder = a.root / stage / task / str(seed)
                data = load_checked(folder, task, seed, pilot)
                expected = Counter(
                    {
                        "prefix": 1 + d.prefix,
                        "clean": AGE + HORIZON,
                        "shortcut": AGE + HORIZON,
                    }
                )
                expected.update({"shortcut.8." + z: HORIZON for z in ARMS})
                if Counter(r["path"] for r in data["rows"]) != expected:
                    raise ValueError("branch pattern")
                out = inspect_evidence(folder, data, d, refs, (AGE,), audit=False)
                total.update(out)
                total["units"] += 1
                print(stage, task, seed, "verified", flush=True)
    print(json.dumps(total, sort_keys=True))


if __name__ == "__main__":
    main()
