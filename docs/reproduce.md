# Reproduce the study

The shortest check needs only Python 3.10 or newer. From a full checkout or an unpacked lightweight outcomes archive run `python3 scripts/compare.py`. It independently recomputes the fixed-action choices, reprices audits and revalidation, and checks 40 rows of the repair table. Pass `--out work/independent.csv` to save the values.

For neural training, full rescore and figures use Python 3.12 and an isolated environment. The CPU reference runs use the versions in [requirements.txt](../requirements.txt). The project does not need a hosted model service. The analysis and training paths need no network after dependency installation.

```sh
git clone https://github.com/nazeeh111/After-the-Fix.git
cd After-the-Fix
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
make test
```

## One command for a clean checkout

Run `make reproduce` from the repository root on the reference environment. It checks the receipt inventory and sizing, runs the tests, replays a full matched set for each task, checks all numerical tables, rebuilds the manuscript macros and compares the figures byte for byte. All regenerated files go under `work/reproduction`. This can take appreciably longer than the standard-library policy check. A different rendering library can change binary figure files without changing the numerical tables. The paper build is separate.

`make data` uses the standard library to check all 289 record folders against their declared study, input hashes, seed membership, row counts and checksums. It recreates the [inventory](../results/inventory.csv). The 24 replication pilot folders and 48 controlled-stream folders reuse earlier runs. There are 193 fresh test training draws across the four distinct test series. No pooled sample of 289 is used for inference.

## Rebuild the comparisons

```sh
make sizing
make analyze
make figures
make diagnostics
make extra-tables
make exhibits
```

The default output directory is `work/reproduction`. Use `make analyze OUT=work/again` for a second copy. None of these commands retrains the main study. The comparison command checks the pilot selection and exposure probabilities, loads one saved trajectory set per seed, reconstructs every policy at the same recovery and cumulative budgets, then compares the resulting repair and contrast tables with the release. The extra diagnostics compute expected held-out probabilities from weights and separately fork **one** corrected update to test matched replay deletion. Full verification includes a recursive comparison of the numerical tables.

For the stand-alone figure command use

```sh
python -m aft.figures --tables results/tables --out work/figures
```

The script writes vector PDF and PNG copies. Rebuild the manuscript table macros from the published results with `python scripts/exhibits.py` and `python scripts/supplement.py`. The table generators read saved numerical results. `make exhibits` regenerates both macro files in the output tree and checks them against the manuscript. `make extra-tables` gives the four additional reporting commands separate output folders and compares every output CSV. No linked input trees or disposable workspace directories are needed. Figures do not require a TeX installation.

## Verify the actual runs

```sh
python -m aft.predict results/confirm/add/1001 --state shortcut.8.patch --sample
python -m aft.predict results/confirm/route/2001 --state random.2.revalidate
make replay
make verify
```

The default replay uses addition seed 1001 and routing seed 2001. Starting from the published initialization, it reruns the common prefix, checks the stored fork and resumes from it, reproduces clean and persistent trajectories, then reloads each discovery checkpoint for the interventions. It checks all proposal tokens, sampled and greedy evaluation traces, metrics, ordered replay identities, archive contents, parameters and optimizer fingerprints. To replay every confirmation unit, run `make replay-all`. For a single other unit, for example,

```sh
python -m aft.replay results/confirm/route/2002
```

The independent record check `make verify` rebuilds the actual prompts, admission and replay decisions, re-scores predictions, and checks audits, data-only snapshots and hashes across pilot and test. It does not train. The [record guide](records.md) explains every identifier. To run only the checks for one unit use

```sh
python -m aft.verify confirm --task route --seed 2001
```

## Repeat training

These commands target a fresh output root. A second invocation of a training command verifies and skips completed units and restarts any incomplete unit. The calibration command expects an empty output directory. The confirmation runner consumes the versioned plan. Check the recomputed pilot lock against that plan before reusing it.

```sh
python -m aft.calibrate --out work/rerun/calibration
diff -r results/calibration work/rerun/calibration
python -m aft.run pilot --out work/rerun/pilot
python -m aft.sizing --pilot work/rerun/pilot --out work/rerun/lock.json
cmp results/lock.json work/rerun/lock.json
python -m aft.run confirm --out work/rerun/confirm
python -m aft.analyze --results work/rerun --out work/rerun/tables
cmp results/tables/repairs.csv work/rerun/tables/repairs.csv
```

For one new run use `python -m aft.run confirm --out work/single --task add --seed 1001`. The newly trained model and the saved fork can be compared by loading both units and comparing their `checkpoints` and `prediction_digest` fields. The fixed model design, CPU thread count and random streams reduce numerical variation. Different kernels, architectures or library builds can perturb a sampled digit at a probability boundary. Treat a divergent fingerprint as a replay discrepancy. The stored predictions and outcomes still allow a direct audit. Byte-identical compressed archives additionally depend on the Python and compression libraries.

Use `make verify-extras` for the follow-up, coupled selection, frozen readout and controlled-stream checks. Use `make replay-extras` for representative refits of each. The [Qwen3 sensitivity study](../extension/README.md) has its own plan, extraction and verification commands. It remains separate from these confirmatory runs.

## Build the paper

```sh
make paper
python scripts/build.py --render
```

The build creates a deterministic source tarball from the transitive LaTeX inputs, then compiles a fresh unpacking. It selects XeLaTeX, Tectonic or pdfLaTeX in that order. The release used Tectonic with offline XeTeX resources. The bundled [arXiv compiler declaration](https://info.arxiv.org/help/00README.html) designates XeLaTeX and `main.tex`. With offline Tectonic resources, pass `make paper BUNDLE=/path/to/tex-resources`. The optional rendering command needs Poppler's `pdftoppm`. Set `--engine tectonic --bundle /path/to/resources` on that command for offline use. It reports the directory containing the page images and logs. The paper source includes vector figures and an inlined bibliography. It needs neither the training data nor Python for a manual LaTeX build.

```sh
mkdir -p work/paper
tar -xzf output/pdf/verifier-repair-source.tar.gz -C work/paper
cd work/paper
xelatex -halt-on-error main.tex
xelatex -halt-on-error main.tex
xelatex -halt-on-error main.tex
```

The top-level input is `main.tex`. A source build does not upload anything to a preprint service.

## Additional mechanism cohort

The [prospective follow-up](replication.md) uses the original pilot checkpoints for variance and a fresh series with new seeds and disjoint evaluation questions. Start from the release with the original pilot folders present. To repeat sizing and training in a separate directory, run

```sh
python -m aft.replicate pilot --root work/replication
python -m aft.replicate size --root work/replication
cmp results/replication/lock.json work/replication/lock.json
python -m aft.replicate confirm --root work/replication
python -m aft.replicate report --root work/replication
cmp results/replication/contrasts.csv work/replication/contrasts.csv
```

To check the published study without refitting the supervised models, use

```sh
python -m aft.verify_replication
python -m aft.replicate replay --task add --seed 5001
python -m aft.replicate replay --task route --seed 6001
```

The verification command checks all stored traces including rejections and enforces nonoverlap of the original and new held-out panels. Omit task and seed filters on the replay command to repeat the full set of paired branches from the saved checkpoints.


## Additional stream experiments

The [equal-count check](equal-counts.md) controls question, age and validity during faulty exposure. Read its two separate tables under `results/matched`. The replay stage checks all records and refits the first pair for each task. To run the complete experiment again use a new root.

```sh
python -m aft.matched replay
python -m aft.matched run --root work/joint
python -m aft.matched report --root work/joint
cmp results/matched/summary.csv work/joint/summary.csv
```

The [post-discovery stream diagnostics](streams.md) use the original discovery states, admission streams and pre-fault recipients. In this experiment an omitted replay row stays eligible at the next draw. The controls match removals within each admission round. Separately, the clean and exposed donors supply equal valid counts on every update after thinning. Run the following commands to check the saved states, refit a pair or regenerate the complete experiment.

```sh
python -m aft.streams verify
python -m aft.streams replay --task route --seed 2001
python -m aft.streams run --root work/controlled
python -m aft.streams report --root work/controlled
cmp results/streams/seeds.csv work/controlled/seeds.csv
```

A second invocation of either `run` checks existing complete files and resumes from the first incomplete unit. Use `python scripts/rebuild_extras.py --series streams` to recheck a single auxiliary table family. Replace `streams` by `matched`, `replication` or `qwen` for the others.

## Build the small outcomes archive

The [versioned archive](../output/data/verifier-repair-outcomes.tar.gz) contains the revision of its inputs in `REVISION`. The [input commit](https://github.com/nazeeh111/After-the-Fix/commit/e2991cbfebdf1862726ed782ea4d61a2e878f23b) fixes the complete experiment, paper and packaging code. A subsequent commit includes the resulting file and its checksum. From the repository root, `shasum -a 256 -c output/SHA256SUMS` checks the compact outcomes, paper and source. To reproduce the compact archive byte for byte, run the packager at the input commit. Packaging a later revision records its new commit ID.

Run `python scripts/package.py` from a Git checkout with Python 3.12 or newer. It reads the committed revision, builds the small archive under `work/release`, unpacks it and checks all 289 outcome digests, the 40 repair rows and both sets of paper table macros. The same directory receives the committed paper and source bundle plus `SHA256SUMS`. The archive includes round records for all series. Full predictions and checkpoints stay in the Git checkout.

To repeat all exploratory fits from a clean checkout, use the full `aft.matched run` and `aft.streams run` commands above and the gate, run and report commands in the [frozen readout instructions](../extension/README.md). With identical CPU libraries, the newly produced Qwen and joint-admission directories can be checked against their respective published counterparts with `diff -rq`. A full refit of the readout reuses the shipped feature table. Recreating that table requires the public underlying model.
