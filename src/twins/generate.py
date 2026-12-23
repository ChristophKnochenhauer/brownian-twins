"""Generate samples from a pretrained GFDM model with the augmented or the twin sampler.

Both samplers use the same network. The samples are written in shards of one batch each, so that
an interrupted run can be resumed, and every batch has its own random seed. With ``--coupled``,
the twin sampler consumes random numbers in the same order as the GFDM sampler, so that two runs
with the same seed are driven by the same Brownian increments and the same class labels.

Example:
    uv run twins-generate --run-id 1299582 --hurst 0.9 --num-aug 2 --version v5 --sampler twin

With ``--num-aug 0`` the twin sampler is the Euler sampler of the Brownian baseline. The option
``--denoise`` replaces its last step by the conditional mean of the image, see
:meth:`twins.sampler.TwinEulerMaruyama.sample`.

With ``--fid legacy_tensorflow clean`` the FID of the samples is computed at the end and stored
next to them, see :mod:`twins.fid`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from twins.gfdm import TIME_WEIGHT, ensure_importable, load_diffusion, load_score_model, run_dir
from twins.sampler import TwinEulerMaruyama

NUM_CLASSES = 10


def to_uint8(x: Tensor) -> np.ndarray:
    """Convert images with values in [-1, 1] to ``uint8`` arrays of shape ``(N, H, W, C)``."""
    x = ((x.clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
    return x.permute(0, 2, 3, 1).cpu().numpy()


def batch_seed(seed: int, batch: int) -> int:
    """Return the random seed of a batch."""
    return seed * 1_000_000 + batch


def draw_labels(seed: int, batch: int, bs: int) -> Tensor:
    """Draw uniformly distributed class labels, independently of the global random state."""
    generator = torch.Generator().manual_seed(batch_seed(seed, batch))
    return torch.randint(NUM_CLASSES, (bs,), generator=generator)


def build_sampler(name: str, score_fn, dif, channels: int = 3, size: int = 32):
    """Return the sampler ``name``, either ``"augmented"`` (GFDM) or ``"twin"``."""
    if name == "twin":
        return TwinEulerMaruyama(score_fn, dif, channels=channels, size=size)
    if name == "augmented":
        ensure_importable()
        from diffusion.sampler import AugmentedEulerMaruyama

        return AugmentedEulerMaruyama(
            score_fn, dif, channels=channels, size=size, conditioning=True, time_weight=TIME_WEIGHT
        )
    raise ValueError(f"Unknown sampler {name!r}.")


@torch.no_grad()
def sample_batch(
    sampler,
    bs: int,
    labels: Tensor,
    steps: int,
    mode: str,
    eps: float,
    device,
    coupled: bool = False,
    denoise: bool = False,
) -> Tensor:
    """Draw one batch of images with values in [-1, 1] from either sampler."""
    labels = labels.to(device)
    if isinstance(sampler, TwinEulerMaruyama):
        return sampler.sample(
            bs,
            steps=steps,
            mode=mode,
            eps=eps,
            device=device,
            args=[labels],
            coupled=coupled,
            denoise=denoise,
        )
    if denoise:
        raise ValueError("Only the twin sampler can replace the last step by a denoising step.")
    z = sampler.sample(
        bs, steps=steps, mode=mode, eps=eps, device=device, args=[labels], enable_progress_bar=False
    )
    # The GFDM sampler returns the augmented state unless there are no augmenting processes.
    return z[..., 0] if z.dim() == 5 else z


def load_samples(directory: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load all shards of a run and return the images and their labels."""
    shards = sorted(Path(directory).glob("shard_*.npz"))
    if not shards:
        raise FileNotFoundError(f"No samples found in {directory}.")
    data = [np.load(shard) for shard in shards]
    images = np.concatenate([d["images"] for d in data])
    labels = np.concatenate([d["labels"] for d in data])
    return images, labels


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-id", required=True, help="identifier of the training run")
    parser.add_argument("--hurst", type=float, required=True, help="Hurst index of the model")
    parser.add_argument("--num-aug", type=int, required=True, help="number of augmenting processes")
    parser.add_argument("--version", required=True, help="checkpoint version, for instance v5")
    parser.add_argument("--sampler", choices=["augmented", "twin"], required=True)
    parser.add_argument("--mode", choices=["sde", "ode"], default="sde")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--eps", type=float, default=1e-3, help="smallest time of the grid")
    parser.add_argument("--n-samples", type=int, default=50_000)
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--coupled", action="store_true", help="twin: same noise as GFDM sampler")
    parser.add_argument(
        "--denoise", action="store_true", help="twin: last step is the conditional mean"
    )
    parser.add_argument("--dynamics", choices=["fvp", "fve"], default="fvp")
    parser.add_argument("--no-ema", action="store_true", help="use the raw instead of EMA weights")
    parser.add_argument("--runs-root", default=None, help="directory of the training runs")
    parser.add_argument("--out", default=None, help="output directory")
    parser.add_argument(
        "--fid", nargs="*", default=[], metavar="MODE", help="compute the FID afterwards"
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    if args.denoise and args.sampler != "twin":
        parser.error("--denoise needs --sampler twin (with --num-aug 0 for the baseline)")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    device = torch.device(args.device)
    run = run_dir(args.run_id, args.hurst, args.num_aug, root=args.runs_root)
    name = f"{args.sampler}{'_coupled' if args.coupled else ''}_{args.mode}{args.steps}"
    name += "_denoise" if args.denoise else ""
    out = Path(args.out) if args.out else Path("results") / run.name / f"{name}_seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))

    dif = load_diffusion(args.hurst, args.num_aug, dynamics=args.dynamics, device=device)
    score_fn = load_score_model(run, args.version, use_ema=not args.no_ema, device=device)
    sampler = build_sampler(args.sampler, score_fn, dif)

    num_batches = -(-args.n_samples // args.batch_size)
    for batch in range(num_batches):
        shard = out / f"shard_{batch:05d}.npz"
        if shard.exists():
            continue
        bs = min(args.batch_size, args.n_samples - batch * args.batch_size)
        labels = draw_labels(args.seed, batch, bs)
        torch.manual_seed(batch_seed(args.seed, batch))
        start = time.time()
        x = sample_batch(
            sampler,
            bs,
            labels,
            args.steps,
            args.mode,
            args.eps,
            device,
            coupled=args.coupled,
            denoise=args.denoise,
        )
        if not torch.isfinite(x).all():
            raise RuntimeError(f"Batch {batch} contains non-finite values.")
        # Write to a temporary file first, so that an interrupted run leaves no partial shard.
        partial = out / f"partial_{batch:05d}.npz"
        np.savez(partial, images=to_uint8(x), labels=labels.numpy())
        partial.rename(shard)
        elapsed = time.time() - start
        print(f"batch {batch + 1}/{num_batches}: {bs} samples in {elapsed:.1f}s", flush=True)
    print(f"samples written to {out}", flush=True)

    if args.fid:
        from twins.fid import evaluate_directory

        del sampler, score_fn
        torch.cuda.empty_cache()
        evaluate_directory(out, modes=args.fid, save=True)


if __name__ == "__main__":
    main()
