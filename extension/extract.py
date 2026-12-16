"""Materialize sufficient forward outputs for the finite local Qwen prompts."""

import argparse
import hashlib
import subprocess
from pathlib import Path

import numpy as np

from aft.tasks import TABLE

MODEL_DIGEST = "7f4030143c1c477224c5434f8272c662a8b042079a0a584f0a27a1684fe2e1fa"
REVISION = "aa16847d7c49c1094d076dc8e1cdd2413b485a98"


def questions(task):
    for first in ("Later step", "First step"):
        for op in range(24 if task == "route" else 16):
            a, b = divmod(op, 4)
            if task == "route":
                arrows = ", ".join(f"{j}->{k}" for j, k in enumerate(TABLE[op]))
            for last in range(2 if task == "add" else 4):
                if task == "add":
                    yield f"{first}. Add the three digits and write one digit. {a}+{b}+{last}="
                elif task == "route":
                    yield f"{first}. Map: {arrows}. Follow one arrow. {last}->"
                else:
                    yield f"{first}. Write the largest of three digits. max({a},{b},{last})="


def extract(args):
    with args.model.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != MODEL_DIGEST:
            raise ValueError("wrong public Qwen3-0.6B Q4_K_M blob")
    if args.out.exists():
        raise FileExistsError(args.out)
    lines = [q for task in ("add", "route", "peak") for q in questions(task)]
    data = []
    with subprocess.Popen(
        [args.probe, args.model, args.lib],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        for i, q in enumerate(lines + [lines[0]]):
            proc.stdin.write(q + "\n")
            proc.stdin.flush()
            row = np.fromstring(proc.stdout.readline(), dtype=np.float32, sep=" ")
            if len(row) != 1035 or not np.isfinite(row).all():
                raise ValueError(f"invalid probe output at row {i}")
            data.append(row)
            if i % 16 == 0:
                print(i, q, row[:11], flush=True)
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("probe stopped")
    np.testing.assert_allclose(data[0], data[-1], rtol=1e-5, atol=1e-5)
    a = np.stack(data[:-1])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        questions=np.array(lines),
        counts=a[:, 0].astype(int),
        digits=a[:, 1:11],
        hidden=a[:, 11:],
    )
    print(
        "contexts",
        len(lines),
        "tokens",
        int(a[:, 0].sum()),
        "sha256",
        hashlib.sha256(args.out.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "lib", "probe", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    extract(parser.parse_args())
