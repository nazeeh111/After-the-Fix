# After the Fix

**When does correcting a verifier restore recursive self-training?** We train two open-weight neural models on multi-step addition and graph routing, introduce faulty acceptance, then correct only the checks of new answers. Every earlier acceptance remains eligible for replay unless a repair explicitly changes the archive.

[Read the paper](output/pdf/verifier-repair.pdf) · [LaTeX source](output/pdf/verifier-repair-source.tar.gz) · [Outcomes](output/data/verifier-repair-outcomes.tar.gz) · [Checksums](output/SHA256SUMS) · [Reproduce the study](docs/reproduce.md) · [Read the data](docs/records.md)

## A short fault can have a delayed cost

On addition, all 24 runs stayed within five points of clean training after a two-round shortcut fault. On routing, 23 of 24 qualified at the first opportunity. **Only one qualified in the final window.** Rechecking old admissions left 23 in the final window.

![Affected exact accuracy against time from discovery. Correcting a shortcut fault improves on leaving it in place, while delayed detection leaves a marked gap to clean learning, particularly on routing.](paper/figures/trajectories.png)

After eight faulty rounds, patching alone met the three-update criterion at least once in 3 of 24 addition runs and 0 of 24 routing runs. A learnable bypass left larger deficits than random false acceptance on both tasks.

| Eight-round exposure | Addition | Routing |
| --- | ---: | ---: |
| Mean deficit after shortcut | 8.95 pp | 18.32 pp |
| Mean deficit after random errors | 4.07 pp | 10.96 pp |
| Paired difference, 97.5% interval | 4.88 [3.58, 6.18] | 7.36 [5.83, 8.89] |

Deficits are clean accuracy minus patched accuracy over 12 matched updates. A pair is a complete training seed. Intervals condition on the evaluation questions. The faults had similar development contamination. Held-out routing runs stored 62.9% invalid admissions under the shortcut and 59.8% under random errors. A [separate exploratory check](docs/equal-counts.md) fixed invalid counts and questions during exposure. The paired differences were 3.92 points on addition and 4.17 on routing.

## What kept the gap open?

In a [separate replication](results/replication/contrasts.csv) with new questions and 33 addition and 40 routing pairs, replacing the exposed archive with a same-age clean archive gained 1.85 and 4.71 points. Changing the source of proposals from exposed to clean for identical recipients gained 0.26 and 1.49 points. The recipients differ across these experiments, so the two effects cannot be added. Rolling back and regenerating cost 14.21 and 3.25 points versus patching over the same horizon.

Two [exploratory controls](results/streams/summary.csv) used the proposal streams recorded after the eight-round shortcut fault. Removing invalid replay improved expected accuracy by 1.33 points on addition and 2.36 on routing compared with removing the same number of rows from the same ages at random. Clean donors still helped by 0.28 and 1.46 points after matching the number of valid training examples per update.

The frozen audit-and-yield rule trailed the strongest pilot-selected fixed action at equal recovery opportunities and under a cumulative budget charging audits. [All repair comparisons](results/tables/repairs.csv) include nonrecoveries and shortfalls. Compute is a priced count of generation, fitting and checks.

## Check a result

With Python 3.10 or newer, run this from the repository root or from the unpacked [lightweight outcomes archive](output/data/verifier-repair-outcomes.tar.gz).

```sh
python3 scripts/compare.py --out work/comparison.csv
```

This uses only the standard library. It recomputes the fixed choices from the pilot, applies the audit rule and checks all 40 repair rows against the released table.

For model replay use Python 3.12, the [pinned dependencies](requirements.txt) and a full checkout.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
make test
make replay
make analyze
```

`make replay` retrains one matched set per task and compares the states and predictions. `make analyze` regenerates numerical results from saved outcomes. [Full commands](docs/reproduce.md) cover every seed, audit checks, figures and the paper. To see a few predictions directly, run `python -m aft.predict results/confirm/add/1001 --sample`.

## Evidence and limits

| Resource | What to inspect |
| --- | --- |
| [Protocol](docs/protocol.md) and [sizing record](results/lock.json) | Margin, window, deadline, paired variance and fixed comparators |
| [Generators and scoring](aft/tasks.py), [learners](aft/model.py) and [training](aft/loop.py) | Procedural questions, local verification, independent reference algorithms and retained replay |
| [Main runs](results/confirm) and [record format](docs/records.md) | All attempts, admissions, replay origins, optimizer checkpoints and predictions |
| [Recovery counts](paper/figures/recovery.png) and [retention outcomes](results/tables/branch_intervals.csv) | Discovery status, confirmation, terminal window and other task panels |
| [Controlled streams](docs/streams.md) and [frozen Qwen3 readout](extension/README.md) | Exploratory checks on replay, donor selection and model scope |
| [Reproducibility and sources](docs/sources.md) | Study history, literature, software and model provenance |

The main learners have 2,924 parameters and use supplied local state. The separate Qwen3 check trains only a digit readout on frozen features. Power remains unresolved for exploratory and insufficiently sized comparisons. The study makes no claim about unrestricted language generation or irreversible damage.

The design builds on [ReST-EM](https://arxiv.org/abs/2312.06585) and the [population-serving verifier switch](https://akshat57.github.io/blog/population-serving/). [License and third-party scope](docs/sources.md#materials-and-reuse).
