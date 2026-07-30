# Package Architecture

The package is organized by mathematical responsibility rather than by the
chronology of individual experiments.

## Core source areas

1. `data/`

   Dataset parsing and generation. Synthetic generators define a
   data-generating process but do not grant its parameters to an inference
   model.

2. `models/`

   Generative distributions and posterior implementations. A trajectory model
   exposes samples from

   `p(y_0:T, z_0:T | y_M)`.

   `BanditPosteriorModel` additionally exposes target-time latent samples for
   online policies. This is a stronger capability than ordinary sequence
   reconstruction. LS4 currently supports prefix posterior inference only and
   therefore requires a separate filtering adapter before bandit use.

3. `training/`

   Reusable pretraining protocols, optimizers, logging, and checkpoint
   reconstruction. Variational training minimizes objectives of the form

   `NLL + beta * KL + regularization`.

   A training loop owns optimization. A model owns probability distributions
   and loss components.

4. `bandit/`

   Bandit task contracts and online execution. Thompson sampling consumes a
   model's filtering posterior but does not define or train that model.

5. `experiments/`

   Runnable synthetic, real-world, baseline, and diagnostic studies.
   Experiments compose the layers above and own experiment-specific outputs.

## Supporting source areas

- `baselines/`: independent comparison algorithms, one implementation per
  baseline family.
- `entropy_regularization/`: reusable entropy objectives, information metrics,
  regret decomposition, and plotting primitives.
- `config/`: checked-in experiment and model configuration.
- `tests/`: package-level behavioral and mathematical contract tests.

## Non-source areas

- `artifacts/logs/`: runtime logs.
- `artifacts/plots/`: generated figures and reports.
- `artifacts/saves/`: checkpoints, generated datasets, and cached real-world
  data.
- `external/repos/`: untracked upstream research implementations. Only
  `external/repositories.py` may adapt their non-standard import layouts.

## Dependency direction

`data -> models -> training`

`data + models -> bandit`

`data + models + training + bandit + baselines -> experiments`

Core modules must not import experiment scripts. Experiment scripts should be
run as modules, for example:

```bash
python -m generative_ts.experiments.synthetic.ours.gpp_vae_spectral.run_synthetic
```

## Fair-comparison boundary

Data-generation parameters are not inference inputs. Learned methods must
obtain kernels, dynamics, reward mappings, and noise parameters through an
explicit train/validation protocol. A model-matched run using true simulator
parameters is an oracle diagnostic and must not be reported as a fair baseline
comparison.
