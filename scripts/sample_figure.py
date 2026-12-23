"""Write rows of paired sample images of the GFDM sampler and the twin sampler.

For every number of steps, the script writes one image file per sampler. A file shows the first
image of each class in the first batch of the run, in the order of the classes. Runs of the two
samplers with the same seed have the same class labels and the same noise, see
:mod:`twins.generate`, so that the two files of a number of steps show the same images up to the
difference of the samplers. The images are enlarged without interpolation.

Example:
    uv run python scripts/sample_figure.py --steps 1000 100 --out figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

SAMPLERS = {"augmented": "augmented", "twin": "twin_coupled"}
NUM_CLASSES = 10


def first_batch(directory: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return the images and the labels of the first batch of a run."""
    with np.load(directory / "shard_00000.npz") as data:
        return data["images"], data["labels"]


def first_of_each_class(labels: np.ndarray) -> list[int]:
    """Return the index of the first image of each class, in the order of the classes."""
    indices = [int(np.argmax(labels == c)) for c in range(NUM_CLASSES)]
    if not all(labels[i] == c for c, i in enumerate(indices)):
        raise ValueError("The first batch does not contain every class.")
    return indices


def row(images: np.ndarray, gap: int, scale: int) -> np.ndarray:
    """Arrange images of shape ``(N, H, W, C)`` in one row with white gaps and enlarge them."""
    n, height, width, channels = images.shape
    canvas = np.full((height, n * width + (n - 1) * gap, channels), 255, np.uint8)
    for i, image in enumerate(images):
        canvas[:, i * (width + gap) : i * (width + gap) + width] = image
    return canvas.repeat(scale, axis=0).repeat(scale, axis=1)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default="results/1299582_cifar10_H0.9_K2", help="run directory")
    parser.add_argument("--tag", default="h09", help="name of the model in the file names")
    parser.add_argument("--mode", choices=["sde", "ode"], default="sde")
    parser.add_argument("--steps", type=int, nargs="+", default=[1000, 100])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gap", type=int, default=2, help="gap between images in pixels")
    parser.add_argument("--scale", type=int, default=8, help="factor by which images are enlarged")
    parser.add_argument("--out", default="figures", help="output directory")
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for steps in args.steps:
        batches = {
            name: first_batch(Path(args.model) / f"{prefix}_{args.mode}{steps}_seed{args.seed}")
            for name, prefix in SAMPLERS.items()
        }
        labels = batches["augmented"][1]
        if not np.array_equal(labels, batches["twin"][1]):
            raise ValueError(f"The runs with {steps} steps have different class labels.")
        indices = first_of_each_class(labels)
        difference = batches["augmented"][0][indices].astype(np.float64) - batches["twin"][0][
            indices
        ].astype(np.float64)
        rms = np.sqrt((difference**2).mean(axis=(1, 2, 3)))
        print(f"{steps} steps, images {indices}")
        print("  difference of the pairs in grey levels: " + " ".join(f"{r:.2f}" for r in rms))
        for name, (images, _) in batches.items():
            path = out / f"samples_{args.tag}_{args.mode}{steps}_{name}.png"
            Image.fromarray(row(images[indices], args.gap, args.scale)).save(path, optimize=True)
            print(f"  written to {path}")


if __name__ == "__main__":
    main()
