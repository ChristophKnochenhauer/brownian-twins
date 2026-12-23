"""Print the properties of the schedules which are quoted in the paper.

For the Brownian baseline and the twins of the two fractional models, the script prints

- the noise level ``sqrt(v_B(t)) = zeta_t / c(t)`` at ``t_min``, at two intermediate times, and at
  ``T``, the ratio of the noise level of the baseline to it, and the marginal noise level at
  ``T``,
- the standard deviation of the noise which is left in the state at ``t_min``, in grey levels,
  for the statistic of the twin and for the first component ``X`` of the augmented state,
- for every number of steps ``N``: the step size, the smallest value of ``zeta_t**2`` on the
  grid, which has to be positive, the number of grid points with a noise level below 0.1, and
  the factor ``r_N`` by which the last Euler step multiplies the noise in the state.

The last Euler step starts at ``t_min`` and adds no noise. If the network returns the noise
``xi`` of the state ``c x_0 + zeta xi``, the step maps this state to
``(1 - mu dt) c x_0 + r_N zeta xi`` with ``r_N = 1 - mu dt - kappa lam**2 dt / zeta**2``, where
``kappa`` is 1 for the stochastic sampler and 1/2 for the probability flow. The noise is removed
only if ``r_N = 0``; see :meth:`twins.sampler.TwinEulerMaruyama.sample`.

The script needs the GFDM code, but neither a checkpoint nor a GPU.

Example:
    uv run python scripts/schedule_numbers.py
"""

from __future__ import annotations

import argparse

import torch

from twins.gfdm import load_diffusion
from twins.schedule import TwinSchedule

T, T_MIN = 1.0, 1e-3
# One grey level is 1/255 of the range [-1, 1] of a pixel.
GREY_LEVELS = 127.5
# Hurst index and number of augmenting processes of the three models.
MODELS = {"H=0.9": (0.9, 2), "H=0.7": (0.7, 2), "baseline": (0.5, 0)}
TIMES = [T_MIN, 0.1, 0.5, T]
STEPS = [100, 250, 500, 1000, 2000]


def noise_level(schedule: TwinSchedule, t: torch.Tensor) -> torch.Tensor:
    """Return the noise level of the twin in units of the data."""
    return schedule.coefficients(t).zeta / schedule.mean_scale(t).reshape(-1)


def last_step_factor(schedule: TwinSchedule, steps: int, kappa: float) -> float:
    """Return the factor by which the last Euler step multiplies the noise in the state."""
    grid = torch.linspace(T, T_MIN, steps)
    dt = float(grid[0] - grid[1])
    coef = schedule.coefficients(grid[-1:])
    mu, lam, zeta = float(coef.mu[0]), float(coef.lam[0]), float(coef.zeta[0])
    return 1.0 - mu * dt - kappa * lam**2 * dt / zeta**2


def main(argv=None) -> None:
    argparse.ArgumentParser(description=__doc__.split("\n\n")[0]).parse_args(argv)
    schedules = {name: TwinSchedule(load_diffusion(*model)) for name, model in MODELS.items()}
    times = torch.tensor(TIMES, dtype=torch.float32)
    baseline = noise_level(schedules["baseline"], times)

    for name, schedule in schedules.items():
        print(f"== {name}")
        levels = noise_level(schedule, times)
        for t, level, reference in zip(TIMES, levels.tolist(), baseline.tolist(), strict=True):
            ratio = reference / level
            print(f"  t = {t:5.3f}: noise level {level:9.5f}, baseline / twin {ratio:5.2f}")
        marginal = schedule.marginal_variance(times).sqrt()
        c = schedule.mean_scale(times).reshape(-1)
        print(f"  marginal noise level at T: {float(marginal[-1] / c[-1]):.1f}")
        zeta = float(schedule.coefficients(times[:1]).zeta[0])
        print(
            f"  noise left at t_min in grey levels: {GREY_LEVELS * zeta:.3f} in the statistic, "
            f"{GREY_LEVELS * float(marginal[0]):.3f} in X"
        )
        for steps in STEPS:
            grid = torch.linspace(T, T_MIN, steps)
            variance = schedule.effective_variance(grid)
            below = int((noise_level(schedule, grid) < 0.1).sum())
            r_sde = last_step_factor(schedule, steps, kappa=1.0)
            r_ode = last_step_factor(schedule, steps, kappa=0.5)
            print(
                f"  N = {steps:4d}: step size {float(grid[0] - grid[1]):.6f}, "
                f"min zeta^2 {float(variance.min()):.2e}, "
                f"{below:3d} grid points with noise level < 0.1, "
                f"r_N = {r_sde:7.3f} (SDE), {r_ode:6.3f} (PF)"
            )


if __name__ == "__main__":
    main()
