# Reading a matched training run

A unit is a task and an independent training seed. Every comparison stays inside that unit. Outcomes use zero to one for fractions. Print or plot a difference multiplied by 100 for percentage points.

## Files

Each completed unit lives under `results/PHASE/TASK/SEED`. The confirmation phase is `confirm`. A missing `complete.json` means the unit was interrupted. The runner skips a completed unit only after validating its file hashes and branch structure. It recreates incomplete units deterministically from their seeds.

| File | Content |
| --- | --- |
| `outcomes.json.gz` | Design, schedule, audit samples, chosen repairs, round metrics, parameter and prediction hashes |
| `predictions.npz` | Sampled and greedy panel traces, every proposed trace, pass and validity bits, admission indices and replay origins |
| `states.npz` | Open weights, Adam moments and steps, admission rows at initialization, fork, discoveries and branch endpoints |
| `complete.json` | SHA-256 of the three files, written last |

Use `numpy.load(path, allow_pickle=False)`. The model has a fixed pattern of local contexts. No private prompts, service calls, model downloads or external training corpora enter the paired study.

## Chronology

Round zero is the supervised initialization with a fresh optimizer. Rounds 1 to 3 form the shared prefix. The paths `clean`, `shortcut` and `random` each continue for 20 rounds from this state. The latter two also serve as persistent controls. Both delays share those initial trajectories. A repair starts after absolute round 5 or 11 and receives exactly 12 subsequent opportunities. Absolute round controls the prompt tape even for a restored optimizer. Recovery round one is the first completed update under the new action.

The form `shortcut.8.patch` identifies a fault, delay and branch. The same-age two-by-two design uses the following cells.

| Learner and optimizer | Archive | Path |
| --- | --- | --- |
| Exposed | Exposed | `patch` |
| Exposed | Clean | `exposed_clean` |
| Clean | Exposed | `clean_exposed` |
| Clean | Clean | The matching segment of `clean` |

The generator paths `feed_clean`, `feed_exposed` and `feed_frozen` all start from the same pre-fault recipient, optimizer and archive. Their donors stay frozen at clean discovery, exposed discovery and pre-fault respectively. Recipient updates never influence later proposals. A changed donor can alter both the number and the prompt mix of accepted traces.

The `adaptive` row in the analysis reuses the exact fixed-action trajectory selected by the read-only audit. Its cost adds both diagnostic samples, even when a sampled trace is checked again. The diagnostic never consults stored validity bits. The checker evaluates sampled old answers again. The detection time is supplied by the experiment.

## Reconstruct prompts and scores

The task key is `add` for addition and `route` for routing. A prompt row contains the initial state followed by five instructions. Compositional tests have ten instructions. For addition, an instruction is four times the left digit plus the right digit, with the low column first. Each emitted symbol encodes the local total, so integer division by four gives the carry into the next column. For routing, each instruction indexes a lexicographically ordered permutation of four vertices. The emitted node becomes the next input. The independent task `peak` asks for the running maximum digit seen across both entries of each base-four pair.

```python
from pathlib import Path
import numpy as np
from aft.loop import design, tape
from aft.storage import load_unit, unpack_panels
from aft.tasks import panels

unit = Path("results/confirm/add/1001")
run = load_unit(unit)
d = design(run["task"])
i = next(i for i, r in enumerate(run["rows"]) if r["path"] == "shortcut.8.patch")
row = run["rows"][i]
x, uniforms, coins, priority = tape(d, run["seed"], row["t"])
with np.load(unit / "predictions.npz", allow_pickle=False) as z:
    generated = z["proposal"][i-1]
    bits = z["status"][i-1]
    print(x[0], generated[0], bool(bits[0] & 1), bool(bits[0] & 2))
    trace = unpack_panels(z)["target"][i]
_, held_out, reference = panels(d.task, run["split"], run["size"])["target"]
assert np.all(trace == reference, axis=1).mean() == row["target"]
```

Each `rows` index includes the initial observation. Only `panel_xor` includes that observation in the binary bundle. Every other array starts at the first proposal round. Panel traces are losslessly XOR-differenced between successive stored rows for compression. The columns hold target, greedy, unaffected, composition and independent predictions in groups of 5, 5, 5, 10 and 5 tokens. The training arrays have these meanings.

| Array | Identity |
| --- | --- |
| `proposal` | All 512 sampled answers in generation order, each with five tokens |
| `status` | Bit 0 is checker acceptance. Bit 1 is independent validity |
| `chosen` | Up to 128 admitted attempt indices in priority order. Minus one marks unused slots |
| `replay` | Up to 192 pairs of original round and attempt index. Minus one marks unused slots |

An origin is unique within the branch's archive lineage. For a swapped archive, follow the archive donor through discovery, then the recipient path. Quarantine and rollback restart from the prefix archive. Revalidation keeps valid suspect examples in their original order. The `archive` checkpoint arrays store six input entries, five output entries, round and zero-based attempt index. Labels and scores are absent from replay.

## Training, testing and compute

All random streams use NumPy's default generator seeded from SHA-256 of a domain and its coordinates. `aft.tasks.partition` uses a deterministic split on the complete prompt encoding at fixed task and length. Repeated local transitions and repeated training prompts across rounds are allowed. `aft.tasks.panels` generates each fixed test panel, while `aft.model.eval_draws` keys sampling uniforms by panel and training seed. The model scores and updates index a finite table of logits computed by a neural network. Teacher forcing groups identical local contexts and targets by count. The tests compare this loss with explicit per-token cross entropy.

`stored` counts the admitted subset of passing answers. `shortfall` counts vacant fresh slots. `replay_shortfall` counts vacant history slots. `bad_stored` and `bad_replayed` are retrospective counts of invalid traces. `bypass` counts the fault-specific pattern in the proposals even under correct verification. `shortcut` is its rate on the vulnerable held-out panel. `valid` counts all independently correct proposals, including those beyond the cap.

The work ledger represents logical model tokens and checker calls. Each proposal costs five generated tokens plus one check. Each fitted trace costs fifteen token equivalents. Each extra check is charged at the specified checker price. Warm-up has no verifier calls. The score panel, the computation of diagnostic counterfactuals and the analyst's independent validity checks are measurement overhead. They never enter an operational repair budget. This proxy does not estimate runtime on a particular device. Caching logits makes the actual hardware cost different from a token count.

## Analysis tables

| File in `results/tables` | Unit of a row |
| --- | --- |
| `clean.csv` | Clean score or paired gain, by task and panel |
| `exposure_seeds.csv`, `exposure.csv`, `dose.csv` | Discovery record, summary or paired structured minus random contrast |
| `seed_outcomes.csv`, `branches.csv` | One trajectory or its across-seed summary, including retention, shortfalls, recovery and cumulative budgets |
| `branch_intervals.csv` | Across-seed uncertainty for a named branch metric |
| `windows.csv`, `recovery.csv` | Discovery status crossed with first and final confirmation, or cumulative confirmations by update |
| `curves.csv` | Pointwise seed intervals for each chronological measurement |
| `paired_seeds.csv`, `contrasts.csv` | Signed differences per seed or paired intervals with prospective sensitivity |
| `repairs.csv`, `actions.csv` | Fixed and adaptive comparison at each budget, or selected actions by cell |
| `checkpoint_scores.csv`, `terminal_sensitivity.csv` | Analytic success probability on the same held-out prompts and sensitivity of endpoint contrasts |

`gap` is the mean signed clean-minus-arm accuracy over twelve opportunities. `target` in the outcome tables is the endpoint. `matched` is the mean accuracy across the twelve updates. `first` is blank for nonrecoveries. `restricted` includes the full twelve updates for a nonrecovery. `work_to_stop` charges through confirmation or censoring, including audits. `work_censored` includes all prior work. `excess_errors` sums the positive parts of the differences in error count each round. `signed_excess` preserves improvements. A `_delta` column subtracts same-age clean, and `_vs_fork` subtracts pre-fault performance.

The number after `cost`, `used`, `slack`, `k` or `lost` is the price of one checker call. They denote accuracy, cumulative spend, unused allowance, affordable updates, and updates lost to diagnostic charges alone. Branch summaries sum event counts and average continuous quantities. Policy differences average four paired conditions inside each seed before forming intervals. The fixed pilot choice is separate from the best observed test action. Only the two long-delay structured-minus-random contrasts are confirmatory.

The [supplementary diagnostics](diagnostics.md) produce `deletion.csv` and `deletion_seeds.csv` for first-update replay tests, `discordance.csv` for paired binary outcomes, and `separate_caps.csv` and `separate_cap_seeds.csv` for nonexchangeable resource limits. The [additional cohort](replication.md) has its own pilot, lock, confirmation units and summary tables under `results/replication`. Its observations use the same storage schema but only the eight-round structured fault. It retains both archive sources, all three donors, the clean and persistent controls, patching and rollback.

For swaps and transfers, `incident_gap` describes the exposed training history and `start_gap` describes the actual recipient before its first new update. The clean learner has zero start gap. Pre-fault recipients and rollback start at the fork's accuracy. Discovery status uses the historical gap for deployable actions and the recipient's initial gap for diagnostic arms. `maintained_from_start` uses the post-intervention state throughout. All twelve post-update contrasts are unaffected by this distinction.

## Inventory and additional records

The [receipt index](../results/inventory.csv) lists each data folder and its identity, observation count, endpoint fingerprint count and hashes. The checksum of a receipt binds the outcome file and both array bundles. Recalculate the index with `make data`. Folder counts include reused training pairs. Each planned comparison is computed within a single series.

| Series | Training seeds | Distinct role |
| --- | --- | --- |
| `pilot` | 301–312 per task | Original variance pilot and fixed-action comparison |
| `confirm` | 1001–1024, 2001–2024 | Main paired training trials |
| `replication/pilot` | 301–312 per task | Reuse of the original pilot forks |
| `replication/confirm` | 5001–5033, 6001–6040 | New pairs and disjoint evaluation panels |
| `qwen` | 3001–3012, 4001–4012 | New training draws sharing a single frozen pretrained checkpoint |
| `matched` | 7001–7024, 8001–8024 | New training pairs under jointly selected admissions |
| `streams` | 1001–1024, 2001–2024 | Post-discovery interventions on the recorded main runs |

The two ranges in a row give addition then routing. The development and calibration records are separate. The top-level files under `results/tables` describe only the main series. In the equal-count units, the recorded acceptance flag denotes eligibility for the joint selection pool. Only `chosen` rows actually entered the archive. The random side draws from incorrect attempts on the corresponding affected prompt. It can supply a bypass by chance.

For `streams`, `predictions.npz` stores `coordinates` as context and correct-token pairs and `ptrue` as conditional probabilities in that order for each outcome row. The function `aft.streams.scoring` maps them to the affected panel. For a row with probability vector `q`, `q[inverse].prod(axis=1)` recovers all 1,024 trial probabilities. The score is their arithmetic mean. Each row in `fresh` and `history` uses the encoded origin `512 * absolute_round + attempt`, with -1 as padding. These IDs refer to the corresponding original patch or donor stream. Each terminal fingerprint includes weights, optimizer and retained admissions. Unmodified controls reuse the original state files. New treatment states are under names such as `shortcut.8.screen`, `random.8.placebo_0` or `shortcut.8.clean_thin_0`. Four subset draws are averaged per training pair.

The underpowered and exploratory status of these additional checks applies even when the descriptive interval does not contain zero. The original study's primary family and the separately sized replication family use different corrections and are never pooled.
