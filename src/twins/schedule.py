"""Schedule of the Brownian twin of a GFDM model.

For a GFDM forward process with augmenting processes ``Y``, the statistic ``U = X - alpha . Y``
satisfies ``U_t = c(t) X_0 + zeta_t * noise``. Its Brownian twin is the diffusion model

    dU_t = mu(t) U_t dt + lam(t) dW_t,        lam(t) = g(t) * sum(omega) - sum(alpha(t)),

whose conditional variance given ``X_0`` is ``zeta_t**2``. All quantities are taken from the GFDM
implementation, including its regularization of the covariance of ``Y``, so that the twin uses
exactly the noise levels on which the score network has been trained.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class TwinCoefficients:
    """Coefficients of the twin at a batch of times, each of shape ``(batch,)``."""

    mu: Tensor
    """Drift coefficient of the forward process."""
    zeta: Tensor
    """Conditional standard deviation of ``X_t`` given ``X_0`` and the augmenting processes."""
    lam: Tensor
    """Diffusion coefficient of the twin, with the sign it has as a coefficient of ``dW``."""
    alpha: Tensor | None
    """Regression coefficients of ``X_t`` on the augmenting processes, of shape ``(batch, K)``."""


class TwinSchedule:
    """Coefficients of the Brownian twin of a GFDM forward process ``dif``."""

    def __init__(self, dif) -> None:
        self.dif = dif
        self.num_aug = int(dif.K)

    def coefficients(self, t: Tensor) -> TwinCoefficients:
        """Return the coefficients of the twin at the times ``t`` of shape ``(batch,)``."""
        dif = self.dif
        mu, g = dif.mu(t), dif.g(t)
        if self.num_aug == 0:
            return TwinCoefficients(mu=mu, zeta=torch.sqrt(dif.brown_var(t)), lam=g, alpha=None)

        _, _, _, _, alpha, var_x, var_c = dif.marginal_stats(t)
        alpha = alpha.reshape(t.shape[0], self.num_aug)
        zeta2 = (var_x - var_c).reshape(t.shape[0])
        if not torch.all(zeta2 > 0):
            raise ValueError("The conditional variance of the GFDM model is not positive.")
        lam = dif.sum_omega * g - alpha.sum(dim=-1)
        return TwinCoefficients(mu=mu, zeta=torch.sqrt(zeta2), lam=lam, alpha=alpha)

    def mean_scale(self, t: Tensor) -> Tensor:
        """Return the factor ``c(t)`` in front of the data."""
        return self.dif.mean_scale(t)

    def effective_variance(self, t: Tensor) -> Tensor:
        """Return ``zeta_t**2``, the noise variance of the twin in units of the state."""
        return self.coefficients(t).zeta ** 2

    def marginal_variance(self, t: Tensor) -> Tensor:
        """Return the variance of ``X_t`` given ``X_0``, ignoring the augmenting processes."""
        if self.num_aug == 0:
            return self.dif.brown_var(t)
        return self.dif.marginal_stats(t)[5].reshape(t.shape[0])

    def lam_squared_from_schedule(self, t: Tensor, h: float = 1e-4) -> Tensor:
        """Return the squared diffusion coefficient implied by the schedule alone.

        A Brownian model with conditional variance ``zeta_t**2`` has the squared diffusion
        coefficient ``d/dt zeta_t**2 - 2 mu(t) zeta_t**2``. It agrees with ``lam**2`` from
        :meth:`coefficients` up to the numerical error of the GFDM covariances and is provided
        as a diagnostic. The derivative is a central difference with step ``h``.
        """
        derivative = (self.effective_variance(t + h) - self.effective_variance(t - h)) / (2 * h)
        return derivative - 2 * self.dif.mu(t) * self.effective_variance(t)
