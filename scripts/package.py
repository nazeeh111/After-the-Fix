"""Build, unpack and test the lightweight public outcomes archive from a Git commit."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "verifier-repair-outcomes"
README = """# Verifier repair outcomes

From this directory, run Python 3.10 or newer.

    python3 scripts/compare.py --out comparison.csv

This standard-library program checks the original pilot and confirmation
outcome hashes, selects the fixed policies, applies the budget rules and
checks 40 rows of results/tables/repairs.csv. Each comparison uses whole
training pairs. See [the protocol](docs/protocol.md) and [the data guide](docs/records.md).

All series include round outcomes, their original completion receipts, the
analysis CSV files and study plans. This small archive omits neural weights
and array files. Their hashes remain in the receipts. The two commands below
rebuild the manuscript tables from the supplied numerical exhibits.

    python3 scripts/exhibits.py --out numbers.tex
    python3 scripts/supplement.py --out supplement.tex

To render the figures with the pinned Matplotlib and NumPy versions, run
`python3 aft/figures.py --out figures`. For full training, prediction arrays,
checkpoint replay and independent scoring use the [repository](https://github.com/nazeeh111/After-the-Fix)
at the commit in REVISION.
"""


def source(revision, name):
    return subprocess.check_output(["git", "show", revision + ":" + name], cwd=ROOT)


def include(name):
    if name in {
        "LICENSE",
        "CITATION.cff",
        "requirements.txt",
        "aft/figures.py",
        "scripts/compare.py",
        "scripts/exhibits.py",
        "scripts/supplement.py",
        "paper/numbers.tex",
        "paper/supplement.tex",
        "results/inventory.csv",
        "results/lock.json",
        "results/replication/lock.json",
        "docs/protocol.md",
        "docs/records.md",
        "docs/diagnostics.md",
        "docs/streams.md",
        "docs/replication.md",
        "docs/equal-counts.md",
        "extension/protocol.md",
    }:
        return True
    parts = Path(name).parts
    if len(parts) < 3 or parts[0] != "results":
        return False
    if len(parts) == 3 and parts[1] in (
        "tables",
        "matched",
        "qwen",
        "replication",
        "streams",
    ):
        return name.endswith(".csv")
    if len(parts) == 3 and parts[1] == "calibration":
        return parts[2] in ("add.json", "route.json")
    if len(parts) == 4 and parts[1] == "qwen" and parts[2] in ("add", "route"):
        return parts[3] in ("gate.json", "warm-0.json")
    return (
        "/".join(parts[1:-3])
        in (
            "pilot",
            "confirm",
            "matched",
            "qwen",
            "replication/pilot",
            "replication/confirm",
            "streams",
        )
        and parts[-3] in ("add", "route")
        and parts[-2].isdigit()
        and parts[-1] in ("complete.json", "outcomes.json.gz")
    )


def verify(extracted):
    with (extracted / "results/inventory.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 289:
        raise ValueError("unexpected release inventory")
    seen = set()
    for r in rows:
        path = extracted / "results" / r["series"] / r["task"] / r["seed"]
        if path in seen or not path.resolve().is_relative_to(extracted.resolve()):
            raise ValueError("duplicate or nonlocal unit")
        seen.add(path)
        receipt = (path / "complete.json").read_bytes()
        if hashlib.sha256(receipt).hexdigest() != r["receipt_sha256"]:
            raise ValueError(f"bad receipt: {path}")
        outcome = hashlib.sha256((path / "outcomes.json.gz").read_bytes()).hexdigest()
        if (
            outcome != r["outcome_sha256"]
            or outcome != json.loads(receipt)["outcomes.json.gz"]
        ):
            raise ValueError(f"bad outcome: {path}")
    subprocess.run(
        [sys.executable, "-I", "-S", "scripts/compare.py"], cwd=extracted, check=True
    )
    for script, expected in (
        ("exhibits", "numbers.tex"),
        ("supplement", "supplement.tex"),
    ):
        subprocess.run(
            [
                sys.executable,
                "-E",
                "-s",
                "-S",
                "scripts/" + script + ".py",
                "--out",
                expected,
            ],
            cwd=extracted,
            check=True,
        )
        if (extracted / expected).read_bytes() != (
            extracted / "paper" / expected
        ).read_bytes():
            raise ValueError("table macros differ: " + expected)
    print("Verified", len(rows), "outcomes and both sets of manuscript tables")


def archive(revision, folder):
    names = (
        subprocess.check_output(
            ["git", "ls-tree", "-rz", "--name-only", revision], cwd=ROOT
        )
        .decode()
        .split("\0")
    )
    selected = sorted(n for n in names if include(n))
    raw = subprocess.check_output(
        ["git", "archive", "--format=tar", revision, "--", *selected], cwd=ROOT
    )
    members = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as stream:
        for item in stream:
            if item.isdir():
                continue
            if not item.isfile() or item.name not in selected:
                raise ValueError("unexpected archive member")
            members[item.name] = stream.extractfile(item).read()
    if sorted(members) != selected or "results/tables/repairs.csv" not in members:
        raise ValueError("missing committed outcomes")
    members["README.md"] = README.encode()
    members["REVISION"] = (revision + "\n").encode()
    filename = folder / (PREFIX + ".tar.gz")
    with (
        filename.open("wb") as out,
        gzip.GzipFile(fileobj=out, mode="wb", filename="", mtime=0) as zipped,
        tarfile.open(fileobj=zipped, mode="w|", format=tarfile.USTAR_FORMAT) as tar,
    ):
        for name, payload in sorted(members.items()):
            info = tarfile.TarInfo(PREFIX + "/" + name)
            info.size = len(payload)
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(payload))
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(filename, "r:gz") as tar:
            tar.extractall(tmp, filter="data")
        verify(Path(tmp) / PREFIX)
    return filename


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "work" / "release")
    args = p.parse_args()
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    folder = args.out.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    files = [archive(revision, folder)]
    for name in ("verifier-repair.pdf", "verifier-repair-source.tar.gz"):
        f = folder / name
        f.write_bytes(source(revision, "output/pdf/" + name))
        files.append(f)
    with (folder / "SHA256SUMS").open("w") as f:
        for path in sorted(files):
            f.write(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
    print(revision, len(files), "assets plus SHA256SUMS")


if __name__ == "__main__":
    main()
