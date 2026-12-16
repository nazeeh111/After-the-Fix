"""Audit the complete release inventory and input identities with standard Python."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Release inventory. Additional series reuse seeds only when explicitly indicated.
# Each record is (phase, start per task, number per task, observations, endpoint fingerprints).
UNITS = {
    "pilot": ("pilot", (301, 301), (12, 12), 256, 27),
    "confirm": ("confirm", (1001, 2001), (24, 24), 496, 47),
    "replication/pilot": ("replication_pilot", (301, 301), (12, 12), 128, 13),
    "replication/confirm": ("replication", (5001, 6001), (33, 40), 128, 13),
    "matched": ("joint", (7001, 8001), (24, 24), 64, 7),
    "qwen": ("extension", (3001, 4001), (12, 12), 280, 26),
    "streams": (None, (1001, 2001), (24, 24), 384, 32),
}
MEMBERS = {"states.npz", "predictions.npz", "outcomes.json.gz"}


def checksum(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected a regular file at {path}")
    with path.open("rb") as file:
        h = hashlib.sha256()
        while chunk := file.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def compare(value, expected, label):
    if value != expected:
        raise ValueError("release record differs: " + str(label))


def payload(folder):
    marker = folder / "complete.json"
    receipt = json.loads(marker.read_text())
    compare(set(receipt), MEMBERS, marker)
    for name, value in receipt.items():
        compare(checksum(folder / name), value, folder / name)
    with gzip.open(folder / "outcomes.json.gz", "rt") as f:
        return json.load(f), receipt["outcomes.json.gz"]


def inventory(root):
    results = root / "results"
    primary = json.loads((results / "lock.json").read_text())
    replicate = json.loads((results / "replication/lock.json").read_text())
    features = checksum(root / "extension/features.npz")
    compare(
        primary["protocol"], checksum(root / "docs/protocol.md"), "primary protocol"
    )
    compare(
        replicate["protocol"],
        checksum(root / "docs/replication.md"),
        "replication protocol",
    )
    plans = {
        "matched": checksum(root / "docs/equal-counts.md"),
        "streams": checksum(root / "docs/streams.md"),
    }
    seen = set()
    for name, (phase, starts, sizes, observations, states) in UNITS.items():
        for task, start, n in zip(("add", "route"), starts, sizes, strict=True):
            ids = range(start, start + n)
            selected = primary["tasks"][task]
            later = replicate["tasks"][task]
            if name == "confirm":
                compare(selected["seeds"], list(ids), task + " main")
                compare(
                    primary["calibration"][task],
                    checksum(results / "calibration" / (task + ".json")),
                    task + " calibration",
                )
            if name == "replication/confirm":
                compare(later["seeds"], list(ids), task + " replication")
            if name == "qwen":
                gate = json.loads((results / name / task / "gate.json").read_text())
                compare(gate["features"], features, task + " feature table")
                compare(
                    gate["protocol"],
                    checksum(root / "extension/protocol.md"),
                    task + " frozen protocol",
                )
            for seed in ids:
                folder = results / name / task / str(seed)
                data, digest = payload(folder)
                seen.add(folder / "complete.json")
                compare(
                    (data["task"], data["seed"], data.get("phase")),
                    (task, seed, phase),
                    folder,
                )
                compare(len(data["rows"]), observations, folder)
                compare(
                    len(data.get("checkpoints", data.get("checkpoint", {}))),
                    states,
                    folder,
                )
                if name in ("pilot", "confirm"):
                    compare(
                        data["calibration_sha256"], primary["calibration"][task], folder
                    )
                if name == "pilot":
                    compare(digest, selected["outcomes"][str(seed)], folder)
                if name.startswith("replication/"):
                    compare(data["protocol"], replicate["protocol"], folder)
                if name == "replication/pilot":
                    compare(data["original"], selected["outcomes"][str(seed)], folder)
                    compare(digest, later["sources"][str(seed)], folder)
                if name == "qwen":
                    compare(data["features"], features, folder)
                if name in plans:
                    compare(data["protocol"], plans[name], folder)
                if name == "streams":
                    compare(
                        data["source"],
                        checksum(
                            results / "confirm" / task / str(seed) / "complete.json"
                        ),
                        folder,
                    )
                yield {
                    "series": name,
                    "task": task,
                    "seed": seed,
                    "observations": observations,
                    "checkpoint_fingerprints": states,
                    "receipt_sha256": checksum(folder / "complete.json"),
                    "outcome_sha256": digest,
                    "prediction_digest": data["prediction_digest"],
                }
    compare(set(results.rglob("complete.json")), seen, "unexpected or absent units")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, help="write the verified inventory as CSV")
    args = p.parse_args()
    listed = list(inventory(ROOT))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=listed[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(listed)
    for name in UNITS:
        group = [u for u in listed if u["series"] == name]
        print(
            name,
            len(group),
            "records,",
            sum(u["observations"] for u in group),
            "observations",
        )
    print(
        "All",
        len(listed),
        "receipts match. The replication pilots and stream diagnostics reuse earlier runs.",
    )


if __name__ == "__main__":
    main()
