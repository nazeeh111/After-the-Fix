# Additional diagnostics

These are exploratory checks. They do not change the prospective endpoint, policy, comparator, sample size or branch history. They were specified after the pilot while confirmation was running. There is no separate power calculation for them.

## First corrected update

Archive replacement changes both the contents and number of eligible examples. To ask a narrower question, restore each exposed learner and Adam state at discovery. Reconstruct the first patch batch from its actual admission and replay indices. Reproduce the unmodified sampled scores before comparing changes.

Score the batch in three ways. Keep replay intact, remove every invalid replay item according to the repaired checker, or remove the same number of replay items uniformly without replacement regardless of correctness. Repeat the random deletion eight times with independent keyed draws and average within the seed. Retain every selected fresh trace, leave the unused slots empty and use the ordinary mean loss over the remaining examples. A completely empty update does nothing. If there were no invalid replay items, all three effects are exactly equal. The extra audit checks every drawn historical trace once for this diagnosis. It has no role in the operational budgets or in the frozen rule.

Evaluate expected affected-panel accuracy by multiplying the probabilities of the unique correct next tokens along the correct trace and averaging across the same held-out prompts. No reference label enters an optimizer step. Summarize targeted deletion minus random deletion at matched count and targeted deletion minus intact replay, paired across training seeds. This estimates the immediate effect of which examples enter a single update. Long-run trajectory effects also depend on how the learner and archive subsequently change.

## Separate checks on the main records

Also compare exact and sampled endpoint probabilities from the saved states. This measures variation due to the one sampled completion per prompt. For the learner by archive exchange, report the differences between both archive substitutions and the complementary learner substitutions. The mean of the two archive effects plus the mean of the two learner effects must equal the observed deficit. This is an algebraic consistency check. It does not assume the two interventions work independently.

For the binary window outcomes, report discordant paired counts with the empirical difference in proportions. Resample complete seeds for descriptive percentile intervals. If no seed differs, report the counts and mark the precision unresolved. Use the same twelve-round opportunity window and never count a censored seed as recovered.

## Separate resource caps

A token-equivalent price permits exchanging a missed training slot for more checking. As an exploratory stress test, impose four separate cumulative ceilings in addition to the twelve-round recovery deadline. After identical warm-up, allow at most 17 rounds of generated traces (8,704), 5,440 fitted traces, 17 optimizer updates and 8,704 checker calls including the audit and revalidation. Count all faulty rounds even after rollback. To expose whole-round rounding effects, also add half a verifier batch or just under one batch (256 or 511 calls) to the last limit only. A branch gets credit for the last complete affordable update. Re-select the strongest fixed action using pilot outcomes at each of these exploratory budgets. This analysis was added while confirmation was running. It does not supersede the original price sensitivities.
