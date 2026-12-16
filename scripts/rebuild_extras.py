"""Regenerate auxiliary summaries away from the versioned data and compare bytes."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SERIES = {
    "replication": (
        "aft.replicate",
        ("pilot", "confirm"),
        ("branches", "paired", "contrasts"),
    ),
    "matched": ("aft.matched", ("add", "route"), ("seeds", "summary")),
    "qwen": ("extension.study", ("add", "route"), ("seeds", "summary")),
    "streams": ("aft.streams", ("add", "route"), ("seeds", "summary")),
}


def reproduce(name, out):
    module, inputs, tables = SERIES[name]
    original = RESULTS / name
    restored = out / name
    if restored.resolve().is_relative_to(RESULTS):
        raise ValueError("use an output directory outside results/")
    restored.mkdir(parents=True, exist_ok=True)
    if name == "qwen":
        for folder in inputs:
            target = restored / folder
            target.mkdir(exist_ok=True)
            shutil.copyfile(original / folder / "gate.json", target / "gate.json")
    # Only the top level of the report root is writable output. The inputs
    # below its subdirectories are immutable and can be several hundred MB.
    with TemporaryDirectory(prefix="read-", dir=restored) as tmp:
        temp_root = Path(tmp).resolve()
        for folder in inputs:
            origin = original / folder
            link = temp_root / folder
            try:
                link.symlink_to(origin, target_is_directory=True)
            except OSError:
                shutil.copytree(origin, link)
        if name == "replication":
            shutil.copyfile(original / "lock.json", temp_root / "lock.json")
        subprocess.run(
            [sys.executable, "-m", module, "report", "--root", str(temp_root)],
            cwd=ROOT,
            check=True,
        )
        for key in tables:
            filename = key + ".csv"
            if (temp_root / filename).read_bytes() != (
                original / filename
            ).read_bytes():
                raise ValueError(f"regenerated {name}/{filename} differs")
            shutil.copyfile(temp_root / filename, restored / filename)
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
