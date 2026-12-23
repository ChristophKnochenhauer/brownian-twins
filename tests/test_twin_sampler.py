"""Tests of the twin sampler against the official GFDM implementation.

The score network is replaced by the exact noise prediction for Gaussian data, so that the tests
need no checkpoint and run on the CPU. They are skipped if the GFDM repository is not available.
"""

import pytest
import torch

from twins.gfdm import TIME_WEIGHT, ensure_importable, load_diffusion
from twins.sampler import TwinEulerMaruyama
from twins.schedule import TwinSchedule

try:
    ensure_importable()
except FileNotFoundError:
    pytest.skip("GFDM repository not available", allow_module_level=True)

from diffusion.sampler import AugmentedEulerMaruyama  # noqa: E402

MEAN, STD = 0.3, 0.5
CHANNELS, SIZE = 1, 2


class GaussianNoisePrediction:
    """Exact noise prediction of the twin for data with law N(MEAN, STD**2) in each pixel."""

    def __init__(self, dif) -> None:
        self.schedule = TwinSchedule(dif)

    def __call__(self, u, t_scaled, *args):
        t = t_scaled[:, 0] / TIME_WEIGHT
        zeta = self.schedule.coefficients(t).zeta[:, None, None, None]
        c = self.schedule.mean_scale(t)[:, None, None, None]
        return zeta * (u - c * MEAN) / ((c * STD) ** 2 + zeta**2)


def samplers(hurst, num_aug):
    dif = load_diffusion(hurst, num_aug)
    net = GaussianNoisePrediction(dif)
    augmented = AugmentedEulerMaruyama(
        net, dif, channels=CHANNELS, size=SIZE, time_weight=TIME_WEIGHT
    )
    return augmented, TwinEulerMaruyama(net, dif, channels=CHANNELS, size=SIZE)


def augmented_sample(sampler, bs, steps, mode):
    z = sampler.sample(bs, steps=steps, mode=mode, device="cpu", enable_progress_bar=False)
    return z[..., 0] if z.dim() == 5 else z


@pytest.mark.parametrize("hurst", [0.9, 0.7])
def test_effective_variance_is_smaller_than_marginal_variance(hurst):
    schedule = TwinSchedule(load_diffusion(hurst, 2))
    t = torch.tensor([0.1, 0.25, 0.5, 0.75, 1.0])
    effective, marginal = schedule.effective_variance(t), schedule.marginal_variance(t)
    assert torch.all(effective > 0)
    assert torch.all(effective < marginal)
    assert torch.all(effective[1:] > effective[:-1])


@pytest.mark.parametrize("hurst", [0.9, 0.7])
def test_diffusion_coefficient_matches_schedule(hurst):
    # Proposition 5.4 of the paper: the derivative of the schedule is the square of lam / c.
    schedule = TwinSchedule(load_diffusion(hurst, 2))
    t = torch.tensor([0.25, 0.5, 0.75, 0.9])
    lam2 = schedule.coefficients(t).lam ** 2
    assert torch.allclose(schedule.lam_squared_from_schedule(t), lam2, rtol=0.05)


@pytest.mark.parametrize("mode", ["sde", "ode"])
def test_twin_sampler_recovers_gaussian_data(mode):
    _, twin = samplers(0.9, 2)
    torch.manual_seed(0)
    x = twin.sample(4096, steps=400, mode=mode)
    assert x.shape == (4096, CHANNELS, SIZE, SIZE)
    assert abs(x.mean().item() - MEAN) < 0.02
    assert abs(x.std().item() - STD) < 0.02


def test_twin_sampler_with_denoising_recovers_gaussian_data():
    _, twin = samplers(0.9, 2)
    torch.manual_seed(0)
    x = twin.sample(4096, steps=400, mode="sde", denoise=True)
    assert abs(x.mean().item() - MEAN) < 0.02
    assert abs(x.std().item() - STD) < 0.02


@pytest.mark.parametrize("mode", ["sde", "ode"])
def test_denoising_replaces_last_step_by_conditional_mean(mode):
    # For a network which predicts the noise 1 in every pixel, both variants of the last step
    # are explicit functions of the state before it, which can be eliminated.
    dif = load_diffusion(0.5, 0)
    twin = TwinEulerMaruyama(lambda u, *args: torch.ones_like(u), dif, CHANNELS, SIZE)
    steps, eps = 20, 1e-3
    torch.manual_seed(0)
    plain = twin.sample(64, steps=steps, mode=mode, eps=eps)
    torch.manual_seed(0)
    denoised = twin.sample(64, steps=steps, mode=mode, eps=eps, denoise=True)

    t = torch.tensor([eps])
    coef, c = twin.schedule.coefficients(t), twin.schedule.mean_scale(t)
    dt = (1.0 - eps) / (steps - 1)
    factor = 0.5 if mode == "ode" else 1.0
    before = (plain + factor * coef.lam**2 * dt / coef.zeta) / (1 - coef.mu * dt)
    assert torch.allclose(denoised, (before - coef.zeta) / c, atol=1e-4)


@pytest.mark.parametrize("mode", ["sde", "ode"])
def test_twin_sampler_reduces_to_gfdm_sampler_without_augmentation(mode):
    augmented, twin = samplers(0.5, 0)
    torch.manual_seed(0)
    reference = augmented_sample(augmented, 256, 50, mode)
    torch.manual_seed(0)
    x = twin.sample(256, steps=50, mode=mode, coupled=True)
    assert torch.allclose(x, reference, atol=1e-5)


def test_twin_sampler_follows_augmented_sampler_pathwise():
    # Driven by the same Brownian increments, the statistic of the augmented sampler and the
    # twin sampler differ only by the discretization error, which vanishes with the step size.
    augmented, twin = samplers(0.9, 2)
    errors = []
    for steps in (200, 800):
        torch.manual_seed(0)
        reference = augmented_sample(augmented, 2048, steps, "sde")
        torch.manual_seed(0)
        x = twin.sample(2048, steps=steps, mode="sde", coupled=True)
        errors.append((x - reference).pow(2).mean().sqrt().item())
    assert errors[1] < 0.01
    assert errors[1] < errors[0] / 2
