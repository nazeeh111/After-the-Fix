# Frozen language-model sensitivity analysis

This is an exploratory extension outside the two confirmatory comparisons. It asks whether the same kind of verifier switch can be observed with a pretrained language model performing each local computation. It gives no estimate for unrestricted generation or full fine-tuning. All comparisons are power-unresolved. No results from this extension change the original sample size, cutoff, policy or primary analysis.

## Backbone and head

Use the public Qwen3-0.6B Q4_K_M weights, fixed throughout. The model receives a text question for each local context. It proposes one of eight digits for addition or one of four for routing and running maxima. Only the transition context is visible, with the carried state obtained from the model's previous prediction. Enumerate 64 addition contexts, 192 routing contexts and 128 maximum contexts. Include unreachable contexts in the table, including nonzero carry at the first column. They are never sampled on valid prompts. Cache the final hidden vector and the ten digit logits, and require a repeated first prompt to match. No labeled solutions enter feature extraction.

Center hidden vectors by the exact uniform mean over local contexts of each task and normalize each to unit length. Add a shared 1,024 by 8 trainable residual projection to the model's frozen digit logits, selecting the allowed columns for each task. Initialize this matrix to zero. The initial distribution reproduces the frozen model's digit-restricted distribution. Use Adam with learning rate 0.025. The transformer parameters never change. Each run has independent proposal and training draws. The pretrained checkpoint is shared.

## Clean gate and selection

Use only development seeds 401–408. Try zero supervised steps, then 4, 12, 24 and 48 in order, stopping for each task at the first schedule with an average increase of at least ten points in sampled full-trace accuracy after eleven clean self-training updates, with a positive gain in at least six of eight seeds. Use the main study's supervised batch and weighting, reset Adam, and use its self-training and evaluation procedure. If no schedule passes, report all attempts and omit the affected downstream tests. Retain zero-gain seeds. Match the random verifier separately on the passing schedule using the same development calibration grid. A difference greater than three points at age eight makes that dose comparison unmatched.

## Exploration

Use 12 new training draws per eligible task, seeds 3001–3012 for addition and 4001–4012 for routing. Keep the same fresh test panel as in the main experiment. Focus on the eight-round exposure. Run clean, persistent, patch-only, revalidated, quarantined and rollback branches under each fault. Also complete the same-age learner and archive exchanges and frozen donor experiments. Keep the exact original archive and training slots. Report the paired primary estimand with a descriptive 95% interval, achieved exposure, clean gains, endpoint gaps and nonrecoveries. No significance, equivalence or policy ranking claim follows. No policy or resource comparison mixes the backbone and the small models.
