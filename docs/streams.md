# Controlled replay and donor streams

These diagnostics were designed after the primary, replication and sensitivity results were known. They ask about two specific biases in interpreting whole-archive and whole-generator swaps. Use all 24 original test pairs per task, both faults and the late discovery. Retain the original assignments and all results. Power is unresolved. The experiments use only the initial states, attempted answers and admission records already in the release. They are separate from deployable actions and from the original confirmatory tests.

## Replay at the same count and age

Restore the complete exposed learner and Adam state at discovery. Each of twelve steps takes the exact fresh admissions and historical replay sample of the observed patch-only run, even if the experimental learner has changed. First reproduce the unmodified patch trajectory. In a second copy, check the historical draw and exclude every invalid row from this update. In each of four controls, within each original admission round of the same draw, omit the same number of rows uniformly without replacement. Keep the same new examples and fit with the usual mean loss. A historical row is screened at each use. No omitted slot is replaced.

This controlled comparison fixes the number, age and frequency of opportunities to draw from the original history, the future proposal stream and the new acceptances. It changes which rows reach the optimizer. The random deletion may itself hit invalid rows. The test isolates a training contrast along the observed proposal stream. It is not an estimate of a closed loop under a new deployed policy.

## Donors at the same admitted count

Use the two frozen discovery donors' original streams and the common pre-fault recipient and archive. Reproduce both full trajectories. In each round keep the minimum of their observed fresh admission counts (after the 128-row cap). Thin excess admissions uniformly without replacement using a random priority for attempt IDs, keeping the survivors in their original relative order. Repeat four times. Draw replay in the usual way, using the same row positions in the two equally sized recipient archives. No failed attempt enters training and no attempt is retried. If one donor admits nothing, neither recipient gets fresh rows in that round.

Compare mean accuracy with the two equally sized streams. Also subtract this paired contrast from the full clean-minus-exposed difference. This remainder measures the change under a specific thinning procedure. It can include interactions between the number of rows, coverage, replay and optimizer state. A residual after thinning can reflect how often valid examples of different questions or transitions were available. Neither comparison identifies an intrinsic value of an extra trace.

## Scoring and records

Use the same affected panel of 1,024 test prompts. Measure exact trace probability by multiplying the probabilities along the uniquely correct path and averaging across prompts and the twelve updates. This integrates evaluation draws only. Average the four control repeats within a training seed before constructing paired estimates, descriptive 95% t intervals and 20,000 paired bootstrap intervals. Count omissions and checks separately. None of these extra computations are available to an action, the pilot selector or the frozen rule.

Per task and seed save the local conditional probabilities along the correct paths, optimizer and model checkpoints at the endpoint, a hash of each complete state, admission and replay identifiers, the original unit checksum, round scores and resource counts. Verify that all unmodified runs recover their original sampled scores and endpoint states. Score the stored path probabilities independently when rebuilding the tables. The target label determines only how to score the trained model. The training inputs are subsets of the original admissions.
