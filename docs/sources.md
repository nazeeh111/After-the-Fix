# Sources and provenance

The corpus consists of procedural prompts and sampled integer traces. The primary models start from random weights. Both model definitions and all evaluation procedures are in this repository. The unit archives include every generated answer, including rejections and false positives. The reads that determine a training update are the model, the stored rows and the checker outputs on current submissions. Correctness auditing of past submissions is available only to interventions that pay for it. Analysis-time scoring is separate.

## Research lineage

| Reference | Relevance |
| --- | --- |
| [Zelikman et al., STaR](https://arxiv.org/abs/2203.14465) and [Gulcehre et al., ReST](https://arxiv.org/abs/2308.08998) | Iterative improvement using model-generated training material |
| [Singh et al., ReST-EM, version 4](https://arxiv.org/html/2312.06585v4) | Generate, filter, fit. The ablation comparing ReST with ReST-EM explains the base-model reset. Our archive and continued Adam training change this detail |
| [Gupta, Ellis, Anumanchipalli and Choshen, Learning Continually from Inference Compute](https://akshat57.github.io/blog/population-serving/) | Section 3 and Figure 6 switch to a correct verifier at iteration 150 in evolution strategies. Here a verifier controls admission to persistent gradient-training data |
| [Cai et al.](https://arxiv.org/abs/2510.00915) | Asymmetric noisy verifiers for rewards |
| [Zhang](https://arxiv.org/abs/2607.11022) | Persistent natural false positives and held-out capability on coding tasks |
| [Zhou et al.](https://arxiv.org/abs/2612.10167) | Re-exposure to a biased verifier after a model appears to have regained performance. Our horizon remains under a corrected checker |
| [Kim et al.](https://arxiv.org/abs/2110.07735) | Replay under label noise in continual learning |
| [Fu et al.](https://papers.neurips.cc/paper_files/paper/2025/file/3380e8116452e0efbf36f35d95e88c94-Paper-Conference.pdf) | Theory of self-verification in recursive synthetic training |
| [Li et al.](https://arxiv.org/abs/2612.00739) | Why retaining only filtered rollouts can bias a reconstruction of the proposal distribution |
| [Kingma and Ba](https://arxiv.org/abs/1412.6980) | Adam optimizer |
| [Yang et al.](https://arxiv.org/abs/2505.09388) | Qwen3 architecture and training report for the supplementary readout check |

## Frozen inputs

The [first working switch](https://github.com/nazeeh111/After-the-Fix/commit/de879bcd5c53dc5a763383685e6e5ef1f367cdf3) preceded [the recovery and calibration protocol](https://github.com/nazeeh111/After-the-Fix/commit/d9acd6a60a4a70e442e413478e6219adbde59b05). The protocol preceded the [pilot records](https://github.com/nazeeh111/After-the-Fix/commit/11e8e92107f3485651a1d6d4b2951293440b7ce3) and [seed and comparator lock](https://github.com/nazeeh111/After-the-Fix/commit/b2749a123b32734829507001c579237a18be8f1a). The latter is the execution revision for both primary confirmation jobs. The [supplementary protocol](https://github.com/nazeeh111/After-the-Fix/commit/638b8b4173e8557d85e5cd3dcd67f7b8a917469a) is a separate exploratory analysis.

The original noncentral-t implementation encountered an undefined numerical tail during planning. The sizing code evaluates the same normal and chi-square integral if the library returns a nonfinite or out-of-range result. The independent check derives the two required sample sizes from raw target scores using quadrature. No pilot or confirmation pair is dropped to resolve a numerical issue.

The reference training host used Apple silicon, macOS, Python 3.12.13, PyTorch CPU with a single intra-op thread and deterministic algorithms, and NumPy's seeded default generator. Versions are pinned in [requirements.txt](../requirements.txt). No wall-clock speed or energy claim follows from the work proxy. The [data guide](records.md) describes item identities and per-unit digest checks. [Reproduction](reproduce.md) covers a clean checkout.

## Materials and reuse

Original programs, generated primary data and original model arrays are covered by [LICENSE](../LICENSE). The supplemental extraction uses Qwen3-0.6B under [Apache-2.0](https://huggingface.co/Qwen/Qwen3-0.6B) and a pinned build of [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/aa16847d7c49c1094d076dc8e1cdd2413b485a98). Only the numeric responses to the public procedural inputs and the residual head training artifacts are recorded. The external model file and runtime binaries are excluded. The [extraction instructions](../extension/README.md) give the public weight identifier and build commands. Third-party publications and dependencies retain their own terms.

The [additional mechanism protocol](https://github.com/nazeeh111/After-the-Fix/commit/260a6da45ecb6a5ec7835e810158d0b80f851293) preceded extending the original pilot forks and fitting any new replication seeds. The original series and mechanism replication use distinct seed ranges and nonoverlapping test panels. Their sampling plans and multiplicity corrections are separate. The [extra diagnostics](diagnostics.md) were added during confirmation. No result of those checks determines sample size, the adaptive action or the original test contrasts.

The [replication sizing record](https://github.com/nazeeh111/After-the-Fix/commit/81c06aaa011d4d577bd0bf4bc35c6841c93f9616) fixes 33 addition and 40 routing training pairs. The [equal-count plan](https://github.com/nazeeh111/After-the-Fix/commit/21183888078359e488ec6d09c4dafe278e3761d0) follows the initial contamination analysis. The [controlled streams](https://github.com/nazeeh111/After-the-Fix/commit/05601e858a07428a2b0be29c8c738cb4c14b9ed4) reuse the original confirmation archives and questions, with the proposal stream held fixed. These two checks were motivated by the results. Both are exploratory. The controls measure path probabilities over correct tokens and use no independently supplied training solutions.

## Verifiable files

The [inventory](../results/inventory.csv) identifies the exact outcome and prediction records. Recompute each receipt from the raw files using `python3 scripts/check_data.py --out work/inventory.csv`. The [source branch at the primary deposit](https://github.com/nazeeh111/After-the-Fix/commit/26a8553d220286a3337bef7277eb28aea9b032cf) contains all 48 primary confirmation units. [Subsequent deposits](https://github.com/nazeeh111/After-the-Fix/commit/76e6b7d476de23bc4e57b297d4295dfe6480ff30) include the independent mechanism tests, equally sized admissions and the frozen-language-model extension. A public commit establishes the artifact version. The timing of an exploratory diagnostic does not turn it into a confirmatory test.

The frozen response file is [extension/features.npz](../extension/features.npz). SHA-256 is `26c6cae755acd6dbdf8176aeb4384edbad4a4413d4d536319f0e838771c59d93`. A probe is run for each of 384 local text contexts and the first context is repeated to check initialization. The table stores hidden states and logits before the first learned correction. Both [addition](../results/qwen/add/gate.json) and [routing](../results/qwen/route/gate.json) gate records bind the response hash, original model hash, runtime revision and calibration schedule.
