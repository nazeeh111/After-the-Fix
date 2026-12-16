"""Portable data-only checkpoints and per-unit artifacts. No pickle loader."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import torch

from .loop import State
from .model import Learner

PREDICTIONS = ("target", "greedy", "unaffected", "compose", "independent")
WIDTHS = (5, 5, 5, 10, 5)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(data):
    return (
        json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()


def atomic(path, binary):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.writing-{os.getpid()}")
    with tmp.open("wb") as f:
        f.write(binary)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def save_arrays(path, arrays):
    buff = io.BytesIO()
    np.savez_compressed(buff, **arrays)
    atomic(path, buff.getvalue())


def snapshot(state):
    """Archive and Adam tensors, with parameters in named (not positional) order."""
    out = {"archive": state.archive.astype("<i2")}
    for name, param in state.learner.model.named_parameters():
        out["model." + name] = param.detach().numpy().copy()
        for k, v in state.learner.opt.state.get(param, {}).items():
            out[k + "." + name] = v.detach().numpy().copy()
    return out


def fingerprint(arrays):
    h = hashlib.sha256()
    for key, arr in sorted(arrays.items()):
        h.update(canonical([key, arr.dtype.str, arr.shape]))
        h.update(arr.tobytes())
    return h.hexdigest()


def restore(path, label, d):
    """Load named weights, all nonempty Adam slots, and the original admission rows."""
    learner = Learner(0, d.kind, d.rate)
    prefix = label + "/"
    with np.load(path, allow_pickle=False) as bundle:
        source = {
            k[len(prefix) :]: bundle[k] for k in bundle.files if k.startswith(prefix)
        }
    learner.model.load_state_dict(
        {
            k[6:]: torch.from_numpy(v)
            for k, v in source.items()
            if k.startswith("model.")
        },
        strict=True,
    )
    for name, param in learner.model.named_parameters():
        if "step." + name in source:
            learner.opt.state[param] = {
                k: torch.from_numpy(source[k + "." + name])
                for k in ("step", "exp_avg", "exp_avg_sq")
            }
    return State(learner, source["archive"].astype(np.int64))


class Recorder:
    """Keep the full proposal history and exact panel predictions in row order."""

    def __init__(self, d, size):
        self.d = d
        self.size = size
        self.weights = {}
        self.hashes = {}
        self.frames = []
        self.records = []
        self.last = None

    def checkpoint(self, name, state):
        data = snapshot(state)
        if name in self.hashes:
            raise ValueError("checkpoint already recorded")
        self.hashes[name] = fingerprint(data)
        self.weights.update({name + "/" + k: v for k, v in data.items()})

    def append(self, pred, evidence):
        array = np.concatenate([pred[k] for k in PREDICTIONS], axis=1)
        if array.shape != (self.size, sum(WIDTHS)):
            raise ValueError("missing predictions")
        self.frames.append(array.copy() if self.last is None else array ^ self.last)
        self.last = array
        if evidence is None:
            return
        chosen = np.full(self.d.fresh, -1, dtype="<i2")
        chosen[: len(evidence["chosen"])] = evidence["chosen"]
        replay = np.full((self.d.replay, 2), -1, dtype="<i2")
        replay[: len(evidence["replay"])] = evidence["replay"]
        status = evidence["accepted"].astype("u1") + 2 * evidence["valid"].astype("u1")
        self.records.append([evidence["traces"], status, chosen, replay])

    def finish(self, path, result):
        path.mkdir(parents=True, exist_ok=True)
        save_arrays(path / "states.npz", self.weights)
        arrays = {"panel_xor": np.stack(self.frames)}
        for key, a in zip(
            ("proposal", "status", "chosen", "replay"), zip(*self.records)
        ):
            arrays[key] = np.stack(a)
        save_arrays(path / "predictions.npz", arrays)
        result["checkpoints"] = self.hashes
        result["prediction_digest"] = fingerprint(arrays)
        atomic(
            path / "outcomes.json.gz",
            gzip.compress(canonical(result), compresslevel=7, mtime=0),
        )
        receipt = {
            file: sha(path / file)
            for file in ("states.npz", "predictions.npz", "outcomes.json.gz")
        }
        atomic(path / "complete.json", canonical(receipt))


def load_unit(path, verify=True):
    path = Path(path)
    if verify:
        receipt = json.loads((path / "complete.json").read_text())
        if set(receipt) != {"states.npz", "predictions.npz", "outcomes.json.gz"}:
            raise ValueError(f"incomplete receipt {path}")
        for name, expected in receipt.items():
            if sha(path / name) != expected:
                raise ValueError(f"corrupt {path / name}")
    with gzip.open(path / "outcomes.json.gz", "rt") as f:
        return json.load(f)


def unpack_panels(bundle):
    pred = np.bitwise_xor.accumulate(bundle["panel_xor"], axis=0)
    return dict(zip(PREDICTIONS, np.split(pred, np.cumsum(WIDTHS)[:-1], axis=-1)))
