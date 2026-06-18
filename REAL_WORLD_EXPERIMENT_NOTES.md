# Real-World Bandit Experiment Notes

## Core Evaluation Metric

For real-world recommendation data such as MIND, report performance using:

- CTR
- cumulative reward
- cumulative reward curve over time

Do not report the current observed-label oracle gap as "regret" unless a valid mean-reward oracle or evaluation oracle is explicitly defined. In CTR datasets, the standard performance quantity is usually CTR or cumulative clicks/rewards.

## Fair Baseline Tuning

Baselines with hyperparameters must be tuned, not fixed to arbitrary values.

This applies especially to:

- SW-TS: window length `W`
- DS-TS: discount factor `gamma`
- vanilla/contextual TS: prior precision, reward noise, sampling scale if exposed
- neural baselines: learning rate, regularization, hidden size, ensemble size if applicable

The comparison is not fair if gen-TS is tuned but baselines use hand-picked default values. That can be criticized as baseline weakening or experiment hacking.

## Required Protocol

Use a validation split or validation time block to choose hyperparameters.

For each method:

- Define the hyperparameter search space before looking at test results.
- Tune only on validation data.
- Run the final selected configuration once on the test/evaluation block.
- Report the selected hyperparameters together with CTR/cumulative reward.
- Use the same evaluation rounds, user sample, candidate sets, random seeds, and compute budget where possible.

## Reporting

For each real-world experiment table, include:

- dataset and split construction
- number of train/validation/test rounds
- candidate set policy, for example raw MIND candidates or capped candidates
- metric: CTR and cumulative reward
- selected hyperparameters for every method
- number of evaluation repetitions and random seeds

For SW-TS and DS-TS, always report the selected values:

- `W` for SW-TS
- `gamma` for DS-TS

## Practical Reminder

If a baseline performs poorly, first check whether its hyperparameters were optimized under the same validation protocol. Do not interpret weak baseline performance until this is done.
