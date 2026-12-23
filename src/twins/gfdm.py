"""Access to the official GFDM implementation and its pretrained models.

The GFDM repository (https://github.com/GabrielNobis/gfdm) is not a Python package. It is expected
under ``external/gfdm`` in this project, or at the location given by the environment variable
``GFDM_DIR``, and is made importable by putting that directory on ``sys.path``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import torch

DEFAULT_GFDM_DIR = Path(__file__).resolve().parents[2] / "external" / "gfdm"

# Architecture of the CIFAR-10 models, taken from the training command in the GFDM README.
CIFAR10_UNET: dict[str, Any] = {
    "model_name": "unet",
    "conditioning": True,
    "image_size": 32,
    "channels": 3,
    "model_channels": 128,
    "num_res_blocks": 4,
    "attn_resolutions": [8],
    "num_classes": 10,
    "channel_mult": [1, 2, 2, 2],
    "dropout": 0.1,
}

# Multiplier of the time argument of the score network, as in the GFDM code.
TIME_WEIGHT = 999


def gfdm_dir() -> Path:
    """Return the directory of the GFDM repository."""
    path = Path(os.environ.get("GFDM_DIR", DEFAULT_GFDM_DIR))
    if not (path / "diffusion" / "diffusion_lib.py").is_file():
        raise FileNotFoundError(
            f"GFDM repository not found at {path}. Clone https://github.com/GabrielNobis/gfdm "
            "there or set the environment variable GFDM_DIR."
        )
    return path


def ensure_importable() -> Path:
    """Put the GFDM repository on ``sys.path`` and return its directory."""
    path = gfdm_dir()
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    return path


def load_diffusion(
    hurst: float,
    num_aug: int,
    dynamics: str = "fvp",
    gamma_max: float = 20.0,
    norm: bool = True,
    device: str | torch.device = "cpu",
):
    """Construct the GFDM forward dynamics with ``num_aug`` augmenting processes."""
    ensure_importable()
    from diffusion.diffusion_lib import get_diffusion

    dif = get_diffusion(
        hurst, dynamics=dynamics, gamma_max=gamma_max, K=num_aug, norm=norm, device=device
    )
    return dif.to(device)


def run_dir(
    run_id: int | str,
    hurst: float,
    num_aug: int,
    data_name: str = "cifar10",
    root: str | Path | None = None,
) -> Path:
    """Return the directory of a training run in the layout of the GFDM repository."""
    root = Path(root) if root is not None else gfdm_dir() / "runs"
    return root / f"{run_id}_{data_name}_H{hurst}_K{num_aug}"


def _read_state_dict(path: Path) -> dict[str, torch.Tensor]:
    state = torch.load(path, map_location="cpu", weights_only=True)
    # Same key transformation as GFDMLit.load_model in the GFDM code.
    return {"".join(key.split("module.")): value for key, value in state.items()}


def load_score_model(
    run_directory: str | Path,
    version: str,
    use_ema: bool = True,
    ema_decay: float = 0.9999,
    device: str | torch.device = "cpu",
    **architecture: Any,
) -> torch.nn.Module:
    """Load a pretrained noise-prediction network from a GFDM run directory.

    Returns the exponential moving average of the weights if ``use_ema`` is set, and the raw
    network otherwise. The result is called as ``model(x, TIME_WEIGHT * t[:, None], labels)``.
    """
    ensure_importable()
    from model_zoo.utils import get_model

    model_dir = Path(run_directory) / "model"
    model = get_model(**{**CIFAR10_UNET, **architecture})
    model.load_state_dict(_read_state_dict(model_dir / f"model-{version}.pth"))
    if not use_ema:
        return model.to(device).eval()

    from ema_pytorch import EMA

    ema = EMA(model, beta=ema_decay, update_every=10)
    ema.load_state_dict(_read_state_dict(model_dir / f"ema_model-{version}.pth"))
    return ema.to(device).eval()
