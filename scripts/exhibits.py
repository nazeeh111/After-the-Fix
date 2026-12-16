"""Typeset the study's tables directly from the public numerical exhibits."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

TASKS = {"add": "Addition", "route": "Routing"}
ARMS = {
    "patch": "Patch",
    "revalidate": "Revalidate",
    "quarantine": "Quarantine",
    "rollback": "Rollback",
    "adaptive": "Audit rule",
}
FAULTS = {"shortcut": "Structured", "random": "Random"}


def num(x, digits=1, factor=1):
    a = round(float(x) * factor, digits)
    s = f"{abs(a):.{digits}f}"
    return ("$-$" if a < 0 else "") + s


def pp(x, digits=1):
    return num(x, digits, 100)


def ci(row, scale=100, digits=1, prefix=""):
    return (
        "["
        + num(row[prefix + "lo"], digits, scale)
        + ", "
        + num(row[prefix + "hi"], digits, scale)
        + "]"
    )


def index(root, table, *fields):
    result = {}
    with (root / (table + ".csv")).open(newline="") as f:
        for r in csv.DictReader(f):
            key = tuple(r[k] for k in fields)
            if key in result:
                raise ValueError(f"duplicate row {key}")
            result[key] = r
    return result


def compose(root, results):
    branches = index(root, "branches", "task", "fault", "delay", "arm")
    exposure = index(root, "exposure", "task", "fault", "delay", "metric")
    clean = index(root, "clean", "task", "panel", "stage")
    effects = index(root, "contrasts", "task", "contrast")
    intervals = index(
        root, "branch_intervals", "task", "fault", "delay", "arm", "metric"
    )
    repairs = index(root, "repairs", "task", "budget", "arm")
    choices = index(root, "actions", "task", "fault", "delay")
    plan = json.loads((results / "lock.json").read_text())
    rows = {}

    def add(label, *values):
        rows.setdefault(label, []).append(" & ".join(map(str, values)) + r" \\")

    def sep(label):
        rows.setdefault(label, []).append(r"\midrule")

    for task, name in TASKS.items():
        f = plan["tasks"][task]["requirements"][plan["primary"]]

        def target(k, task=task):
            return clean[task, "target", k]

        gain = target("age8_gain")
        add(
            "CleanRows",
            name,
            pp(target("initial")["mean"]),
            pp(target("fork")["mean"]),
            pp(target("age8")["mean"]),
            pp(gain["mean"]) + " " + ci(gain),
            pp(f["sd"], 2),
            pp(f["upper_sd"], 2),
            f["required"],
        )
        calibration = json.loads(
            (results / "calibration" / (task + ".json")).read_text()
        )
        for delay in ("2", "8"):

            def exp(fault, k, task=task, delay=delay):
                return exposure[task, fault, delay, k]["mean"]

            sc = branches[task, "shortcut", delay, "patch"]
            ra = branches[task, "random", delay, "patch"]
            s = calibration["schedule"][int(delay) - 1]
            contrast = effects[task, "structured_minus_random.d" + delay]
            add(
                "ExposureRows",
                name,
                delay,
                pp(s["shortcut"]),
                pp(s["random"]),
                pp(exp("shortcut", "contamination")),
                pp(exp("random", "contamination")),
                pp(exp("shortcut", "shortcut")),
                pp(exp("random", "shortcut")),
                pp(exp("shortcut", "clean_shortcut")),
            )
            add(
                "PrimaryRows",
                name,
                delay,
                pp(sc["gap"], 2),
                pp(ra["gap"], 2),
                pp(contrast["mean"], 2),
                ci(contrast, digits=2),
                ci(contrast, digits=2, prefix="boot_"),
            )
            for fault, kind in FAULTS.items():
                x = branches[task, fault, delay, "patch"]
                add(
                    "ErrorRows",
                    name,
                    kind,
                    delay,
                    num(x["restricted"]),
                    num(x["excess_errors"], 0),
                    num(x["work_to_stop"], 1, 0.001),
                    num(x["work_total"], 1, 0.001),
                    num(x["bad_replayed"], 0),
                    pp(x["valid_yield"]),
                    num(x["shortfall"], 0),
                )
        for fault, kind in FAULTS.items():

            def branch(action, task=task, fault=fault):
                return branches[task, fault, "8", action]

            def effect(key, task=task, fault=fault):
                return effects[task, fault + ".d8." + key]

            tr = [branch("feed_" + key) for key in ("clean", "exposed", "frozen")]
            add(
                "DonorRows",
                name,
                kind,
                *[pp(z["valid_yield"]) for z in tr],
                *[pp(z["matched"]) for z in tr],
                ci(effect("feed_clean_minus_exposed.matched")),
            )
            add(
                "ExchangeRows",
                name,
                kind,
                *[
                    pp(branch(a)["matched"])
                    for a in ("patch", "exposed_clean", "clean_exposed", "clean")
                ],
                pp(effect("interaction")["mean"]) + " " + ci(effect("interaction")),
            )
        for action in ("clean", *ARMS):
            h = branches[task, "shortcut", "8", action]
            add(
                "RetentionRows",
                name,
                ARMS.get(action, "Clean"),
                pp(h["target"]),
                pp(h["greedy"]),
                pp(h["unaffected"]),
                pp(h["compose"]),
                pp(h["independent"]),
                pp(h["independent_vs_fork"]),
            )
        for field, label in (
            ("unaffected_delta", "Unaffected"),
            ("compose_delta", "Compositions"),
            ("independent_delta", "Running maximum"),
        ):
            cells = []
            for fault in FAULTS:
                v = intervals[task, fault, "8", "patch", field]
                cells.append(pp(v["mean"]) + " " + ci(v))
            add("RetentionDeltaRows", name, label, *cells)
        for budget, label in (
            ("matched", "12 updates"),
            ("cost1", "Total budget"),
            ("cost0", "Free checks"),
            ("cost5", "Costly checks"),
        ):
            outcome = repairs[task, budget, "adaptive"]
            vs = effects[task, "adaptive_minus_best." + budget]
            add(
                "PolicyRows",
                name,
                label,
                ARMS[outcome["pilot_best"]],
                ARMS[outcome["test_best"]],
                pp(float(outcome["mean"]) - float(outcome["delta"]), 2),
                pp(outcome["mean"], 2),
                pp(vs["mean"], 2) + " " + ci(vs, digits=2),
            )
        for act, arm_label in ARMS.items():

            def score(b, t=task, a=act):
                return pp(repairs[t, b, a]["mean"], 2)

            vals = [branches[task, f, d, act] for f in FAULTS for d in ("2", "8")]

            def avg(field, vs=vals):
                return sum(float(item[field]) for item in vs) / len(vs)

            add(
                "CostsRows",
                name,
                arm_label,
                score("matched"),
                score("cost1"),
                num(avg("charges"), 0),
                num(avg("work_recovery"), 1, 0.001),
                num(avg("work_total"), 1, 0.001),
                num(avg("k1"), 2),
                num(avg("slack1"), 1, 0.001),
            )
        for fault, kind in FAULTS.items():
            z = [choices[task, fault, d] for d in ("2", "8")]
            item = [branches[task, fault, d, "adaptive"] for d in ("2", "8")]
            add(
                "ChoiceRows",
                name,
                kind,
                *[sum(int(x[a]) for x in z) for a in list(ARMS)[:4]],
                *[sum(int(x[k]) for x in item) for k in ("lost1_cases", "lost5_cases")],
            )
        if task == "add":
            for tag in ("RetentionRows", "CostsRows", "ErrorRows"):
                sep(tag)

    if (root / "deletion.csv").exists():
        delete = index(root, "deletion", "task", "fault", "delay", "metric")
        for task, name in TASKS.items():
            for fault, kind in FAULTS.items():
                u = delete[task, fault, "8", "vs_random"]
                v = delete[task, fault, "8", "vs_intact"]
                add(
                    "DeletionRows",
                    name,
                    kind,
                    num(delete[task, fault, "8", "removed"]["mean"]),
                    pp(u["mean"], 2) + " " + ci(u, digits=2),
                    pp(v["mean"], 2) + " " + ci(v, digits=2),
                )
    if (root / "terminal_sensitivity.csv").exists():
        exact = index(root, "terminal_sensitivity", "task", "a", "b", "method")
        for task, name in TASKS.items():
            for action, label in (
                ("random.8.patch", "Random patch"),
                ("clean_end", "Always clean"),
                ("shortcut.8.revalidate", "Revalidation"),
            ):
                k = (task, action, "shortcut.8.patch")
                v = exact[(*k, "error")]
                add(
                    "SensitivityRows",
                    name,
                    label,
                    pp(exact[(*k, "draw")]["mean"], 2),
                    pp(exact[(*k, "exact")]["mean"], 2),
                    pp(v["mean"], 2) + " " + ci(v, digits=2),
                )
    lines = [
        "% Generated by scripts/exhibits.py from the public tables.",
        r"\newcommand{\PairCount}{" + str(plan["n"]) + "}",
    ]
    for key, values in rows.items():
        lines += [r"\newcommand{\Study" + key + r"}{%", *values, "}"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path, default=Path("results/tables"))
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("paper/numbers.tex"))
    args = p.parse_args()
    args.out.write_text(compose(args.tables, args.results))
