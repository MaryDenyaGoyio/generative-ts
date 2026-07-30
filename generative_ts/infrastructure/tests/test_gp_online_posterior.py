import numpy as np

from generative_ts.modeling.models.gp import (
    GP_add_ts,
    GP_matern_ts,
    GP_rq_ts,
    GP_ts,
)


def _model() -> GP_ts:
    return GP_ts(
        config_dict={
            "data": {
                "T": 4,
                "tau": 1.0,
                "v": 0.2,
                "sigma2_Y": 0.01,
                "sigma_f": 1.0,
            }
        }
    )


def test_static_kernel_contains_gp_and_fixed_effect_covariance() -> None:
    model = _model()
    times = np.arange(4)
    expected = model._kernel(times) + model.v**2 * np.ones((4, 4))

    cached = model._get_static_kernel(4)

    np.testing.assert_allclose(cached["K"], expected)
    np.testing.assert_allclose(cached["C"], expected + model.sigma2_Y * np.eye(4))
    assert model._get_static_kernel(4) is cached


def test_incremental_local_target_posterior_matches_static_conditioning() -> None:
    local = _model()
    local.posterior(
        np.array([0.1]),
        T=4,
        N=0,
        mask=np.array([0]),
        mode="local",
        cache_key="arm-0",
        target_t=3,
    )
    local_target = local.posterior(
        np.array([0.1, -0.2]),
        T=4,
        N=0,
        mask=np.array([0, 2]),
        mode="local",
        cache_key="arm-0",
        target_t=3,
    )

    static_target = _model().posterior(
        np.array([0.1, -0.2]),
        T=4,
        N=0,
        mask=np.array([0, 2]),
        mode="static",
        target_t=3,
    )

    np.testing.assert_allclose(
        local_target["z_mean_t"],
        static_target["z_mean_t"],
        rtol=1e-7,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        local_target["z_var_t"],
        static_target["z_var_t"],
        rtol=1e-7,
        atol=1e-9,
    )


def test_sparse_posterior_matches_closed_form_gp_conditioning() -> None:
    model = _model()
    observed = np.array([0, 2])
    y = np.array([0.1, -0.2])
    out = model.posterior(y, T=4, N=0, mask=observed)

    prior = model._get_static_kernel(4)["K"]
    cross = prior[:, observed]
    observed_cov = prior[np.ix_(observed, observed)]
    noisy_observed_cov = observed_cov + model.sigma2_Y * np.eye(observed.size)
    expected_mean = cross @ np.linalg.solve(noisy_observed_cov, y)
    expected_cov = prior - cross @ np.linalg.solve(noisy_observed_cov, cross.T)

    np.testing.assert_allclose(out["z_mean"], expected_mean, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(out["z_cov"], expected_cov, rtol=1e-7, atol=2e-8)


def test_online_sample_exposes_draw_and_posterior_moments() -> None:
    out = _model().sample_z_t(
        np.array([0.1, -0.2]),
        t_now=3,
        mask=np.array([0, 2]),
        n_samples=3,
        mode="local",
        cache_key="arm-0",
    )

    assert out["z"].shape == (3, 1)
    assert out["mu"].shape == (3, 1)
    assert out["sigma"].shape == (3, 1)
    assert np.all(out["sigma"] > 0)


def test_gp_family_inherits_online_kernel_contract() -> None:
    configs = [
        (
            GP_add_ts,
            {
                "T": 4,
                "tau1": 1.0,
                "tau2": 2.0,
                "v": 0.2,
                "sigma2_Y": 0.01,
                "sigma_f": 1.0,
            },
        ),
        (
            GP_rq_ts,
            {
                "T": 4,
                "tau": 1.0,
                "alpha": 1.5,
                "v": 0.2,
                "sigma2_Y": 0.01,
                "sigma_f": 1.0,
            },
        ),
        (
            GP_matern_ts,
            {
                "T": 4,
                "tau": 1.0,
                "beta": 1.5,
                "v": 0.2,
                "sigma2_Y": 0.01,
                "sigma_f": 1.0,
            },
        ),
    ]

    for model_type, data_config in configs:
        model = model_type(config_dict={"data": data_config})
        assert model._get_static_kernel(4)["K"].shape == (4, 4)
        out = model.sample_z_t(
            np.array([0.1]),
            t_now=2,
            mask=np.array([0]),
            n_samples=2,
            mode="local",
            cache_key="arm-0",
        )
        assert out["z"].shape == (2, 1)
