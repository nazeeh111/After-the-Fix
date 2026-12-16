# Additional mechanism replication

This follow-up is separate from the [original protocol](protocol.md). That pilot included fixed repairs, so the original learner and donor swaps lack prospective variance estimates. The pilot also called for 26 pairs for the secondary late routing rollback comparison at its nominal 5% level, above the fixed 24. Those analyses retain their original status. This plan was written during the original confirmation runs, after reading development results and before computing the new pilot contrasts or starting the additional test series. The new experiments use fresh seeds and disjoint evaluation prompts. Do not pool either test series, resize the first series or select an outcome from its results.

## Estimands

Focus on the structured fault after eight exposure rounds. Keep the original task models, exact verifier, warm starts, training rates, exposure timing, common proposal streams, archive and twelve-update deadline. All learners on a new seed start from the same full fork. Use the original 5-point, 3-evaluation window. Record every trajectory, including nonrecoveries. For a score, average sampled exact affected-panel accuracy over all twelve updates. Estimate these three paired differences separately on each task.

1. Replace the exposed archive with the same-age clean archive while keeping the exposed learner and Adam state. Subtract patch-only accuracy. This measures the total effect of replacing the archive, including changes in its size, coverage and contamination.
2. Feed a cloned pre-fault recipient the clean discovery donor's proposals instead of the exposed discovery donor's proposals. Subtract the exposed-donor recipient score. Freeze both donors. Match prompts, draws and slots, keeping shortfalls. This measures the total proposal-stream effect, including yield and prompt selection.
3. Restore the pre-fault learner, optimizer and archive and regenerate on the common future stream. Subtract the patch-only score. No free restoration of lost updates. This tests whether the cost of lost progress exceeds the damage avoided.

Also run the clean learner with both archives, persistent fault and pre-fault donor as descriptive controls. The additional series does not reselect the adaptive policy or repeat the original random-fault test.

## Sizing and independent evaluation

Restore the 12 original pilot forks and same-age discovery checkpoints per task, seeds 301 to 312. Train the missing exchanges and transfers on their original prompt streams and reproduce the patch and rollback trajectories before using them for variance. Use the development panel for these runs. The unit of inference remains the entire paired training seed.

Plan for 80% power per contrast to detect a four-point difference, two sided, with Bonferroni alpha 0.05/6 across the six follow-up contrasts. For each contrast use the 80% upper SD bound and noncentral t procedure in the original plan. For each task take the maximum of its three requirements and a minimum of 24, capped at 80 pairs. Freeze the plan and complete seed lists before any follow-up test fit. If a requirement exceeds its cap, mark that contrast unresolved. Report estimates and unrounded simultaneous interval endpoints in the artifact. Give paired percentile bootstrap sensitivity using 20,000 whole-seed resamples. A confidence interval spanning zero leaves the sign unresolved.

Use consecutive independent training seeds starting at 5001 for addition and 6001 for routing. All evaluation strata use distinct 1,024-prompt panels made with a fresh stream, restricted to the original test partition after excluding every original test-panel prompt of the corresponding task, length and stratum. Use fixed within-seed draws across arms and time. The target prompt distribution and local transition alphabet are shared with the first series. This is a second run under the same structural assumptions. It cannot establish generality outside these models. Keep the two multiplicity families distinct and make no omnibus significance claim.
