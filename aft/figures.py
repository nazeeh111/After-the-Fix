"""Publication figures from the numerical exhibits only."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".cache" / "mpl"))
os.environ.setdefault("MPL_IGNORE_SYSTEM_FONTS", "1")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.1,
        "axes.titlesize": 9,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 8.1,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#839099",
        "axes.linewidth": 0.55,
        "xtick.major.size": 2,
        "ytick.major.size": 0,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.3,
        "text.color": "#182b38",
        "axes.labelcolor": "#182b38",
        "xtick.color": "#344957",
        "ytick.color": "#344957",
        "legend.frameon": False,
        "legend.fontsize": 7.6,
    }
)
TASKS = {"add": "Addition", "route": "Routing"}
TEAL = "#007667"
INDIGO = "#334DA5"
RUST = "#B03D06"
INK = "#152C3B"
ORCHID = "#884071"
GRID = "#DFE6E8"


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def finish(fig, out, name):
    out.mkdir(exist_ok=True, parents=True)
    fig.savefig(
        out / (name + ".pdf"),
        metadata={"CreationDate": None, "ModDate": None, "Creator": "Matplotlib"},
    )
    fig.savefig(out / (name + ".png"), dpi=180)
    plt.close(fig)


def trajectories(root, out):
    rows = read(root / "curves.csv")
    fig, axs = plt.subplots(2, 2, figsize=(6.47, 4.18), sharex="col", sharey=True)
    fig.subplots_adjust(
        left=0.09, bottom=0.125, right=0.976, top=0.842, hspace=0.39, wspace=0.12
    )
    ymax = max(float(r["hi"]) for r in rows if r["metric"] == "target")
    for i, (task, title) in enumerate(TASKS.items()):
        for j, d in enumerate((2, 8)):
            ax = axs[i, j]
            ax.set_title(f"{title}   /   {d} faulty rounds", pad=5)
            ax.axvspan(-d, 0, color="#F0EEE9", lw=0, zorder=-4)
            ax.axvline(0, color="#82878A", lw=0.75, zorder=0)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=GRID, linewidth=0.5)
            for fault, arm, label, color, style in [
                ("shortcut", "clean", "Always clean", INK, "-"),
                ("random", "patch", "Random, patched", INDIGO, "--"),
                ("shortcut", "patch", "Shortcut, patched", TEAL, "-"),
                ("shortcut", "persistent", "Shortcut persists", RUST, ":"),
            ]:
                data = sorted(
                    [
                        r
                        for r in rows
                        if (
                            r["task"],
                            r["fault"],
                            int(r["delay"]),
                            r["arm"],
                            r["metric"],
                        )
                        == (task, fault, d, arm, "target")
                    ],
                    key=lambda r: int(r["k"]),
                )
                if [int(r["k"]) for r in data] != list(range(-d, 13)):
                    raise ValueError("missing curve")
                x, mid, lo, hi = np.array(
                    [[float(r[k]) for r in data] for k in ("k", "mean", "lo", "hi")]
                )
                if arm == "patch" and fault == "shortcut":
                    ax.fill_between(
                        x, 100 * lo, 100 * hi, color=color, alpha=0.13, lw=0
                    )
                ax.plot(
                    x,
                    100 * mid,
                    color=color,
                    ls=style,
                    lw=1.6 if arm == "patch" else 1.35,
                    label=label,
                )
            ax.set_xticks([-d, 0, 3, 6, 9, 12] if d == 2 else [-8, -4, 0, 3, 6, 9, 12])
            ax.set_xlim(-d, 12)
            ax.set_ylim(0, min(100, max(60, 10 * np.ceil(10 * ymax))))
            ax.yaxis.set_major_locator(ticker.MultipleLocator(20))
            if not j:
                ax.set_ylabel("Exact traces (%)")
    fig.text(0.533, 0.023, "Update relative to discovery", ha="center")
    fig.legend(
        *axs[0, 0].get_legend_handles_labels(),
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.995),
        columnspacing=1.16,
        handlelength=2.2,
        handletextpad=0.55,
    )
    finish(fig, out, "trajectories")


def mechanisms(root, out):
    entries = [
        ("archive_at_exposed", "Clean archive, exposed learner"),
        ("archive_at_clean", "Clean archive, clean learner"),
        ("learner_at_exposed", "Clean learner, exposed archive"),
        ("learner_at_clean", "Clean learner, clean archive"),
        ("interaction", "Archive by learner interaction"),
        ("feed_clean_minus_exposed.valid_yield", "Clean donor, valid yield"),
        ("feed_clean_minus_exposed.matched", "Clean donor, recipient score"),
        ("feed_clean_minus_frozen.matched", "Clean vs. pre-fault, recipient"),
    ]
    lookup = {(r["task"], r["contrast"]): r for r in read(root / "contrasts.csv")}
    fig, axs = plt.subplots(1, 2, figsize=(6.47, 3.63), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.344, right=0.978, top=0.835, bottom=0.147, wspace=0.14)
    limits = [-2, 2]
    y = [8, 7, 6, 5, 4, 2.6, 1.6, 0.6]
    for i, (task, title) in enumerate(TASKS.items()):
        ax = axs[i]
        ax.set_title(title, pad=6)
        ax.axhspan(0.05, 3.2, color="#F3F5F8", lw=0)
        ax.axvline(0, color=INK, lw=0.75)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, linewidth=0.5)
        for fault, offset, color, label, marker in [
            ("shortcut", 0.15, TEAL, "Shortcut fault", "o"),
            ("random", -0.15, INDIGO, "Random fault", "s"),
        ]:
            for k, (key, _) in enumerate(entries):
                r = lookup[task, f"{fault}.d8." + key]
                lo, m, hi = (100 * float(r[col]) for col in ("lo", "mean", "hi"))
                limits += [lo, hi]
                ax.plot([lo, hi], [y[k] + offset] * 2, color=color, lw=1.15)
                ax.plot(
                    m,
                    y[k] + offset,
                    color=color,
                    marker=marker,
                    ms=3.6,
                    lw=0,
                    label=label if k == 0 else None,
                )
        ax.set_yticks(y, [label for _, label in entries])
        ax.set_ylim(0.04, 8.56)
        ax.tick_params(axis="y", labelsize=7.3, pad=6)
    left, right = min(limits), max(limits)
    axs[0].set_xlim(left - 0.05 * (right - left), right + 0.05 * (right - left))
    axs[0].xaxis.set_major_locator(ticker.MaxNLocator(nbins=5, integer=True))
    fig.legend(
        *axs[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.66, 1),
    )
    fig.text(0.658, 0.027, "Paired change (percentage points)", ha="center")
    finish(fig, out, "mechanisms")


def recovery(root, out):
    rows = read(root / "recovery.csv")
    fig, axs = plt.subplots(1, 2, figsize=(6.47, 2.56), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.092, bottom=0.217, right=0.974, top=0.746, wspace=0.105)
    for i, (task, title) in enumerate(TASKS.items()):
        ax = axs[i]
        ax.set_title(title, pad=6)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for arm, label, color, style, marker in [
            ("patch", "Patch", INK, "-", "o"),
            ("revalidate", "Revalidate", TEAL, "--", "^"),
            ("quarantine", "Quarantine", INDIGO, "-.", "s"),
            ("rollback", "Rollback", RUST, ":", "D"),
        ]:
            y = [
                r
                for r in rows
                if (r["task"], r["arm"], r["delay"], r["fault"])
                == (task, arm, "8", "shortcut")
            ]
            if len(y) != 10:
                raise ValueError("missing time bins")
            ax.step(
                [2] + [int(r["k"]) for r in y],
                [0] + [100 * int(r["confirmed_by"]) / int(r["n"]) for r in y],
                where="post",
                color=color,
                ls=style,
                lw=1.35,
                label=label,
                marker=marker,
                ms=2.8,
                mfc="white",
                mew=0.8,
            )
        ax.set_xlim(2, 12.22)
        ax.set_ylim(-3, 103)
        ax.set_xticks([3, 6, 9, 12])
        ax.set_yticks([0, 25, 50, 75, 100])
    axs[0].set_ylabel("Seeds confirmed (%)")
    fig.legend(
        *axs[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.52, 1.01),
    )
    fig.text(0.534, 0.045, "Updates since discovery", ha="center")
    finish(fig, out, "recovery")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path, default=Path("results/tables"))
    p.add_argument("--out", type=Path, default=Path("paper/figures"))
    a = p.parse_args()
    for render in (trajectories, mechanisms, recovery):
        render(a.tables, a.out)


if __name__ == "__main__":
    main()
