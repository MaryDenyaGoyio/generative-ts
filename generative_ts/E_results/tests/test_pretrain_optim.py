import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from generative_ts.B_pipeline.training.pretrain.optim import (
    apply_beta_to_kl_loss,
    build_optimizer,
    run_epoch,
)


class _QuadraticVRNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(2.0))

    def forward(self, data):
        del data
        return {
            "nll_loss": self.weight.square(),
            "kld_loss": self.weight.square(),
            "ent_loss": 0.5 * self.weight.square(),
        }


class _QuadraticLS4(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(2.0))

    def forward(self, data, timepoints, masks, plot, sum):
        del data, timepoints, masks, plot, sum
        nll = self.weight.square()
        kl = self.weight.square()
        return nll + kl, {"nll_loss": nll, "kld_loss": kl}


def test_apply_beta_only_reweights_kl_terms():
    losses = {
        "nll_loss": torch.tensor(2.0),
        "kld_loss": torch.tensor(3.0),
        "ent_loss": torch.tensor(5.0),
    }

    weighted = apply_beta_to_kl_loss(losses, beta=4.0)

    assert weighted["nll_loss"].item() == 2.0
    assert weighted["kld_loss"].item() == 12.0
    assert weighted["ent_loss"].item() == 5.0


def test_vrnn_epoch_backpropagates_beta_weighted_objective():
    model = _QuadraticVRNN()
    loader = DataLoader(TensorDataset(torch.ones(1, 3, 1)), batch_size=1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    losses, num_batches, payload = run_epoch(
        model=model,
        base_model_name="VRNN",
        loader=loader,
        optimizer=optimizer,
        train_config={"grad_clip": 100.0},
        timepoints=None,
        beta=3.0,
        gpp_context=None,
        epoch=0,
    )

    assert num_batches == 1
    assert payload is None
    assert losses[0]["kld_loss"].item() == 12.0
    # d/dw [(1 + 3 + 0.5) w^2] at w=2 is 18, so SGD gives 2 - 0.1*18.
    assert torch.isclose(model.weight.detach(), torch.tensor(0.2), atol=1e-6)


def test_models_with_internal_optimizers_do_not_get_generic_adam():
    model = _QuadraticVRNN()
    config = {"learning_rate": 1e-3}

    assert build_optimizer(model, "GPPVAE", config) is None
    assert build_optimizer(model, "GPP_VAE", config) is None
    assert build_optimizer(model, "GPVAE", config) is None
    assert isinstance(build_optimizer(model, "VRNN", config), torch.optim.Adam)


def test_ls4_epoch_applies_beta_to_backward_scalar():
    model = _QuadraticLS4()
    loader = DataLoader(TensorDataset(torch.ones(1, 3, 1)), batch_size=1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    run_epoch(
        model=model,
        base_model_name="LS4",
        loader=loader,
        optimizer=optimizer,
        train_config={"grad_clip": 100.0},
        timepoints=torch.arange(3),
        beta=3.0,
        gpp_context=None,
        epoch=0,
    )

    # d/dw [w^2 + 3w^2] at w=2 is 16, so SGD gives 2 - 0.1*16.
    assert torch.isclose(model.weight.detach(), torch.tensor(0.4), atol=1e-6)
