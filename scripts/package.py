"""Build, unpack and test the lightweight public outcomes archive."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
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

The standard-library program reads the raw pilot and confirmation outcomes.
It verifies per-unit checksums, recalculates all four priced and matched
comparisons and checks 40 table rows. The pilot and fixed evaluation decisions
are in results/lock.json. See docs/protocol.md and docs/records.md for units
and definitions. This download intentionally omits weight and prediction arrays.
Use the full repository at the revision in REVISION for training, checkpoint
replay, independent scoring, the supplementary experiment and figure sources.

https://github.com/nazeeh111/After-the-Fix
"""


def source(revision, name):
    return subprocess.check_output(["git", "show", revision + ":" + name], cwd=ROOT)


def archive(revision, folder):
    names = (
        subprocess.check_output(
            ["git", "ls-tree", "-rz", "--name-only", revision], cwd=ROOT
        )
        .decode()
        .split("\0")
    )
    members = {"README.md": README.encode(), "REVISION": (revision + "\n").encode()}
    for name in names:
        parts = name.split("/")
        if (
            name
            in (
                "LICENSE",
                "scripts/compare.py",
                "results/lock.json",
                "docs/protocol.md",
                "docs/records.md",
                "docs/diagnostics.md",
                "CITATION.cff",
            )
            or (
                len(parts) == 3
                and parts[:2] == ["results", "tables"]
                and name.endswith(".csv")
            )
            or (
                len(parts) == 5
                and parts[0] == "results"
                and parts[1] in ("pilot", "confirm")
                and parts[2] in ("add", "route")
                and parts[3].isdigit()
                and parts[4] in ("complete.json", "outcomes.json.gz")
            )
        ):
            members[name] = source(revision, name)
    if "results/tables/repairs.csv" not in members:
        raise ValueError("missing committed outcomes")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name, payload in sorted(members.items()):
            info = tarfile.TarInfo(PREFIX + "/" + name)
            info.size = len(payload)
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(payload))
    filename = folder / (PREFIX + ".tar.gz")
    filename.write_bytes(gzip.compress(buf.getvalue(), mtime=0))
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(filename, "r:gz") as tar:
            tar.extractall(tmp, filter="data")
        subprocess.run(
            [sys.executable, "-I", "-S", "scripts/compare.py"],
            cwd=Path(tmp) / PREFIX,
            check=True,
        )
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
    payload = archive(revision, folder)
    files = [payload]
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
