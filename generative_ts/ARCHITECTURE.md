# Package Architecture

The package is organized by mathematical responsibility rather than by the
chronology of individual experiments.

## Five top-level areas

1. `modeling/`

   `modeling/processes/` owns synthetic data-generating distributions such as
   GP, Matérn, rational-quadratic GP, and AR(1). A process defines the
   ground-truth distribution used to create a dataset, but its parameters are
   not inference inputs.

   `modeling/models/` owns generative distributions and posterior
   implementations. A trajectory model exposes samples from

   `p(y_0:T, z_0:T | y_M)`.

   `BanditPosteriorModel` additionally exposes target-time latent samples for
   online policies. This is a stronger capability than ordinary sequence
   reconstruction. LS4 currently supports prefix posterior inference only and
   therefore requires a separate filtering adapter before bandit use.

2. `pipeline/`

   `pipeline/data/` owns dataset resolution and real-world ingestion. It does
   not define a probability model.

   `pipeline/training/` owns reusable pretraining protocols, optimizers,
   objectives, logging, and checkpoint reconstruction. Entropy
   regularization is a training objective here rather than a standalone
   method family. Variational training minimizes objectives of the form

   `NLL + beta * KL + regularization`.

   A training loop owns optimization. A model owns probability distributions
   and loss components.

   `pipeline/bandit/` owns bandit task contracts and online execution.
   Thompson sampling consumes a model's filtering posterior but does not
   define or train that model. Comparison agents live in
   `pipeline/bandit/baselines/` because they map bandit histories to actions.

3. `analysis/`

   Information-theoretic quantities, regret decomposition, and reusable
   visualization functions live here. Analysis may consume model and pipeline
   outputs but does not train a model or choose an online action.

4. `experiments/`

   Runnable synthetic, real-world, baseline, and diagnostic studies.
   Experiments compose the layers above and own experiment-specific outputs.

5. `infrastructure/`

   - `config/`: checked-in experiment and model configuration.
   - `tests/`: package-level behavioral and mathematical contract tests.
   - `artifacts/logs/`: runtime logs.
   - `artifacts/plots/`: generated figures and reports.
   - `artifacts/saves/`: checkpoints, generated datasets, and cached
     real-world data.
   - `external/repos/`: untracked upstream research implementations. Only
     `external/repositories.py` may adapt their non-standard import layouts.

## Dependency direction

`modeling -> pipeline`

`analysis/information_theoretic -> pipeline/bandit` for optional online
diagnostics.

`modeling + pipeline -> analysis/regret + analysis/plotting`

`modeling + pipeline + analysis -> experiments`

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
