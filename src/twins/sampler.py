"""Euler-Maruyama sampler for the Brownian twin of a GFDM model.

The sampler mirrors ``AugmentedEulerMaruyama`` of the GFDM code: the same time grid, the same
treatment of the last step, and the same score network. It differs only in the dynamics. Instead
of the augmented state ``(X, Y)`` it simulates the statistic ``U = X - alpha . Y`` alone, which
in reverse time solves

    dU = (-mu(t) U + lam(t)**2 * score(U, t)) ds + lam(t) dW,        t = T - s,

with ``score(u, t) = -eps_theta(u, t) / zeta_t``; see :mod:`twins.schedule` for the coefficients.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from torch import Tensor

from twins.gfdm import TIME_WEIGHT, ensure_importable
from twins.schedule import TwinCoefficients, TwinSchedule


class TwinEulerMaruyama:
    """Euler-Maruyama sampler for the reverse-time dynamics of the Brownian twin.

    Args:
        score_fn: noise-prediction network, called as ``score_fn(u, time_weight * t[:, None],
            *args)``, exactly as in the GFDM code.
        dif: GFDM forward dynamics, see :func:`twins.gfdm.load_diffusion`.
        channels: number of image channels.
        size: height and width of the images.
        time_weight: multiplier of the time argument of the network.
    """

    def __init__(
        self,
        score_fn: Callable[..., Tensor],
        dif,
        channels: int = 3,
        size: int = 32,
        time_weight: float = TIME_WEIGHT,
    ) -> None:
        self.score_fn = score_fn
        self.dif = dif
        self.schedule = TwinSchedule(dif)
        self.channels = channels
        self.size = size
        self.time_weight = time_weight

    def score(self, u: Tensor, t: Tensor, coef: TwinCoefficients, *args) -> Tensor:
        """Return the score of the twin at the state ``u`` and the times ``t``."""
        prediction = self.score_fn(u, self.time_weight * t[:, None], *args)
        return -prediction / coef.zeta[:, None, None, None]

    def initial_state(self, bs: int, T: float, device, coupled: bool = False) -> Tensor:
        """Draw the state of the twin at the final time ``T``.

        By default this is a centered Gaussian with standard deviation ``zeta_T``. If ``coupled``
        is set, the augmented state is drawn exactly as in the GFDM sampler and projected, so that
        the two samplers start from the same point when they use the same random seed.
        """
        shape = (bs, self.channels, self.size, self.size)
        t = torch.full((bs,), T, device=device)
        if not coupled or self.schedule.num_aug == 0:
            return self.schedule.coefficients(t).zeta[:, None, None, None] * torch.randn(
                shape, device=device
            )

        ensure_importable()
        from utils.operation import sample_from_batch_multivariate_normal

        cov, _, _, _, alpha, _, _ = self.dif.marginal_stats(t)
        aug_dim = self.schedule.num_aug + 1
        z = sample_from_batch_multivariate_normal(
            torch.squeeze(cov).clone(),
            c=self.channels,
            h=self.size,
            w=self.size,
            batch_size=bs,
            aug_dim=aug_dim,
            device=device,
        )
        return z[..., 0] - torch.sum(alpha * z[..., 1:], dim=-1)

    @torch.no_grad()
    def sample(
        self,
        bs: int = 1,
        steps: int = 1000,
        mode: str = "sde",
        eps: float = 1e-3,
        T: float = 1.0,
        device: str | torch.device = "cpu",
        args: Sequence = (),
        coupled: bool = False,
        denoise: bool = False,
    ) -> Tensor:
        """Generate ``bs`` samples with ``steps`` evaluations of the score network.

        Args:
            bs: number of samples.
            steps: number of Euler steps on the grid ``linspace(T, eps, steps)``.
            mode: ``"sde"`` for the reverse-time equation, ``"ode"`` for the probability flow.
            eps: smallest time of the grid.
            T: final time of the forward process.
            device: device on which to sample.
            args: further arguments of the network, for instance the class labels.
            coupled: consume random numbers in the same order as the GFDM sampler, so that both
                samplers are driven by the same Brownian increments under the same seed. This
                allocates the noise of all steps at once and needs ``bs * steps`` images of
                memory. In mode ``"ode"`` it couples the initial states only.
            denoise: replace the last Euler step by the conditional mean of the image given the
                state at time ``eps`` (Tweedie's formula). The last Euler step starts at ``eps``
                and adds no noise. It multiplies the noise of size ``zeta_eps`` in the state by
                ``1 - lam**2 * dt / zeta**2`` (with ``lam**2 / 2`` in mode ``"ode"``), which
                depends on the number of steps and vanishes only for one step size. With
                ``denoise`` the result has no such dependence, at the same number of evaluations.

        Returns:
            The samples, of shape ``(bs, channels, size, size)``.
        """
        if mode not in ("sde", "ode"):
            raise ValueError(f"Unknown mode {mode!r}.")
        if steps < 2:
            raise ValueError("At least two steps are required.")
        if coupled and bs < 2:
            raise ValueError("The GFDM sampler, and hence the coupling, needs a batch of size two.")

        shape = (bs, self.channels, self.size, self.size)
        # The GFDM sampler draws the noise of all steps before the initial state.
        noise = torch.randn(bs, steps + 1, *shape[1:], device=device) if coupled else None
        u = self.initial_state(bs, T, device, coupled=coupled)

        grid = torch.linspace(T, eps, steps, device=device)
        dt = grid[0] - grid[1]
        factor = 0.5 if mode == "ode" else 1.0

        for n in range(steps):
            t = grid[n].expand(bs)
            coef = self.schedule.coefficients(t)
            mu = coef.mu[:, None, None, None]
            lam = coef.lam[:, None, None, None]

            score = self.score(u, t, coef, *args)
            if denoise and n == steps - 1:
                # Tweedie's formula for U_t = c(t) X_0 + zeta_t * noise.
                c = self.schedule.mean_scale(t)[:, None, None, None]
                return (u + coef.zeta[:, None, None, None] ** 2 * score) / c

            drift = mu * u - factor * lam**2 * score
            u = u - drift * dt
            if mode == "sde" and n < steps - 1:
                xi = noise[:, n + 1] if noise is not None else torch.randn(shape, device=device)
                u = u + lam * torch.sqrt(dt) * xi

        return u
