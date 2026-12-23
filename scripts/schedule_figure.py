"""Print the curves of Figure 3: the noise levels of the three models as functions of time.

In units of the data, the Brownian twin of a fractional model has the noise level
``sqrt(v_B(t)) = zeta_t / c(t)``, see :mod:`twins.schedule`. The script evaluates it for the two
fractional models, together with the noise level ``sqrt(1 / c(t)**2 - 1)`` of the Brownian
baseline and the marginal noise level of ``X_t / c(t)`` in the fractional model with ``H = 0.9``.
Every curve is printed as a list of coordinates in the syntax of pgfplots.

The script needs the GFDM code, but neither a checkpoint nor a GPU.

Example:
    uv run python scripts/schedule_figure.py
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from twins.gfdm import load_diffusion
from twins.schedule import TwinSchedule

T, T_MIN = 1.0, 1e-3
# Hurst index and number of augmenting processes of the three models.
MODELS = {"H=0.9": (0.9, 2), "H=0.7": (0.7, 2), "baseline": (0.5, 0)}


def time_grid() -> np.ndarray:
    """Return the time points of the figure, which are denser near ``T_MIN``."""
    return np.concatenate([np.geomspace(T_MIN, 0.05, 12), [0.075], np.linspace(0.1, T, 19)])


def noise_levels(hurst: float, num_aug: int, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the effective and the marginal noise level of a model at the given times."""
    schedule = TwinSchedule(load_diffusion(hurst, num_aug))
    t = torch.tensor(times, dtype=torch.float32)
    c = schedule.mean_scale(t).reshape(-1).double().numpy()
    effective = np.sqrt(schedule.effective_variance(t).double().numpy()) / c
    marginal = np.sqrt(schedule.marginal_variance(t).double().numpy()) / c
    return effective, marginal


def coordinates(times: np.ndarray, values: np.ndarray) -> str:
    """Format a curve as coordinates of pgfplots with four significant digits."""
    return " ".join(f"({t:.4g},{v:.4g})" for t, v in zip(times, values, strict=True))


def main(argv=None) -> None:
    argparse.ArgumentParser(description=__doc__.split("\n\n")[0]).parse_args(argv)
    times = time_grid()
    levels = {name: noise_levels(*model, times) for name, model in MODELS.items()}
    curves = {
        "marginal, H=0.9": levels["H=0.9"][1],
        "baseline": levels["baseline"][0],
        "twin, H=0.9": levels["H=0.9"][0],
        "twin, H=0.7": levels["H=0.7"][0],
    }
    for name, values in curves.items():
        print(f"% {name}")
        print(coordinates(times, values))


if __name__ == "__main__":
    main()
