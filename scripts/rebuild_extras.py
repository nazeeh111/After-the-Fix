"""Regenerate auxiliary summaries away from the versioned data and compare bytes."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SERIES = {
    "replication": ("aft.replicate", ("branches", "paired", "contrasts")),
    "matched": ("aft.matched", ("seeds", "summary")),
    "qwen": ("extension.study", ("seeds", "summary")),
    "streams": ("aft.streams", ("seeds", "summary")),
}


def reproduce(name, out):
    module, tables = SERIES[name]
    original = RESULTS / name
    restored = out / name
    targets = [restored / (key + ".csv") for key in tables]
    if name == "qwen":
        targets.extend(restored / task / "gate.json" for task in ("add", "route"))
    if any(path.resolve().is_relative_to(RESULTS) for path in targets):
        raise ValueError("use an output directory outside results/")
    restored.mkdir(parents=True, exist_ok=True)
    if name == "qwen":
        for task in ("add", "route"):
            target = restored / task
            target.mkdir(exist_ok=True)
            shutil.copyfile(original / task / "gate.json", target / "gate.json")
    subprocess.run(
        [
            sys.executable,
            "-m",
            module,
            "report",
            "--root",
            str(original),
            "--out",
            str(restored),
        ],
        cwd=ROOT,
        check=True,
    )
    for key in tables:
        filename = key + ".csv"
        if (restored / filename).read_bytes() != (original / filename).read_bytes():
            raise ValueError(f"regenerated {name}/{filename} differs")
    print(name, "verified", *tables, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("work/reproduction"))
    p.add_argument("--series", choices=tuple(SERIES), action="append")
    args = p.parse_args()
    for name in args.series or SERIES:
        reproduce(name, args.out.resolve())


if __name__ == "__main__":
    main()
