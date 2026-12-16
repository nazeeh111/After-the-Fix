"""Generate additional table bodies without pooling the independent series."""

import argparse
import csv
import json
from pathlib import Path

from exhibits import ARMS, FAULTS, TASKS, ci, index, num, pp


def make(results):
    extra = index(results / "replication", "contrasts", "task", "contrast")
    caps = index(results / "tables", "separate_caps", "task", "spare", "action")
    labels = {
        "archive": "Clean archive",
        "generator": "Clean donor",
        "rollback": "Rollback",
    }
    out = ["% Generated from the additional, separately analyzed series."]

    def body(key, rows):
        out.append(r"\newcommand{\Study" + key + r"}{%")
        out.extend(" & ".join(map(str, row)) + r" \\" for row in rows)
        out.append("}")

    tests = []
    for task, name in TASKS.items():
        for effect, label in labels.items():
            x = extra[task, effect]
            tests.append(
                (
                    name,
                    label,
                    x["required"],
                    x["n"],
                    pp(x["mean"], 2),
                    ci(x, digits=2),
                    ci(x, digits=2, prefix="boot_"),
                )
            )
    body("ReplicationRows", tests)
    slot = []
    for task, name in TASKS.items():
        for spare in ("0", "256", "511"):
            x = caps[task, spare, "adaptive"]
            b = caps[task, spare, x["pilot_best"]]
            slot.append(
                (
                    name,
                    spare,
                    ARMS[x["pilot_best"]],
                    num(b["updates"], 2),
                    num(x["updates"], 2),
                    pp(b["score"], 2),
                    pp(x["score"], 2),
                    pp(x["mean"], 2) + " " + ci(x, digits=2),
                )
            )
    body("CapsRows", slot)
    qdir = results / "qwen"
    qrows = []
    for task, name in TASKS.items():
        q = json.loads((qdir / task / "gate.json").read_text())
        if "design" not in q:
            continue
        metrics = index(qdir, "summary", "task", "metric")
        primary = metrics[task, "primary"]
        qrows.append(
            (
                name,
                q["design"]["warm_steps"],
                pp(metrics[task, "clean_gain"]["mean"]),
                pp(metrics[task, "shortcut.dose"]["mean"]),
                pp(metrics[task, "random.dose"]["mean"]),
                pp(metrics[task, "shortcut.patch.gap"]["mean"]),
                pp(metrics[task, "random.patch.gap"]["mean"]),
                pp(primary["mean"], 2) + " " + ci(primary, digits=2),
            )
        )
    body("BackboneRows", qrows)
    paired = []
    for task, name in TASKS.items():
        m = index(results / "matched", "summary", "task", "metric")
        effect = m[task, "difference"]
        paired.append(
            (
                name,
                pp(m[task, "dose"]["mean"]),
                pp(m[task, "distinct_errors"]["mean"]),
                pp(m[task, "random_bypass"]["mean"]),
                num(m[task, "shortfall"]["mean"], 0),
                pp(m[task, "structured_gap"]["mean"]),
                pp(m[task, "randomized_gap"]["mean"]),
                pp(effect["mean"], 2) + " " + ci(effect, digits=2),
            )
        )
    body("MatchedRows", paired)
    control = index(results / "streams", "summary", "task", "fault", "metric")
    omissions, donors = [], []
    for task, name in TASKS.items():
        for fault, desc in FAULTS.items():

            def point(k, task=task, fault=fault):
                row = control[task, fault, k]
                return pp(row["mean"], 2) + " " + ci(row, digits=2)

            def count(k, task=task, fault=fault):
                return num(control[task, fault, k]["mean"], 0)

            omissions.append(
                (
                    name,
                    desc,
                    count("omitted"),
                    count("invalid_after_control"),
                    point("screen_minus_intact"),
                    point("screen_minus_random"),
                )
            )
            donors.append(
                (
                    name,
                    desc,
                    count("clean_count"),
                    count("exposed_count"),
                    count("matched_count"),
                    point("full"),
                    point("matched"),
                )
            )
    body("ScreenRows", omissions)
    body("ThinnedRows", donors)
    with (results / "replication" / "branches.csv").open() as f:
        data = list(csv.DictReader(f))
    components = []
    for task, name in TASKS.items():
        for arm, label in (
            ("patch", "Patch"),
            ("exposed_clean", "Clean archive"),
            ("feed_clean", "Clean donor"),
            ("feed_exposed", "Exposed donor"),
            ("feed_frozen", "Pre-fault donor"),
            ("rollback", "Rollback"),
        ):
            items = [r for r in data if r["task"] == task and r["arm"] == arm]

            def avg(k, items=items):
                return sum(float(i[k]) for i in items) / len(items)

            components.append(
                (
                    name,
                    label,
                    pp(avg("score")),
                    pp(avg("valid_yield")),
                    num(avg("bad_replayed"), 0),
                    num(avg("shortfall"), 0),
                    sum(int(i["nonrecovery"]) for i in items),
                    sum(int(i["terminal"]) for i in items),
                )
            )
    body("ReplicationDetails", components)
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("paper/supplement.tex"))
    a = p.parse_args()
    a.out.write_text(make(a.results))
