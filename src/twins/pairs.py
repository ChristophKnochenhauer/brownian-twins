"""Statistics of the difference between the images of runs which share their noise.

Runs of ``twins-generate`` with the same model, mode, number of steps, and seed have the same
class labels. With ``--coupled``, a run of the twin sampler is moreover driven by the noise of the
run of the GFDM sampler, so that the images of the two runs can be compared one by one; in mode
``ode`` they share their initial states only. For every two such runs below a results directory,
this module reports

- the root mean squared difference over all pixels of all images,
- the median, the 99% quantile, and the maximum of the root mean squared difference of a pair of
  images, and the number of pairs of images in which it exceeds a threshold,
- the correlation of the difference between horizontally and between vertically adjacent pixels,
  and the correlation of the difference with the image of the second run.

Differences are those of the first run minus the second one, in grey levels, that is, in units of
1/255 of the range of a pixel.

Example:
    uv run twins-pairs results
"""

from __future__ import annotations

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from twins.generate import load_samples

STATISTICS = ["rms", "median", "q99", "max", "above", "corr_h", "corr_v", "corr_image"]
COLUMNS = ["model", "first", "second", "samples", *STATISTICS]


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Return the correlation coefficient of the entries of two arrays of the same shape.

    The result is ``nan`` if one of the arrays is constant. The entries are expected to be
    integers of absolute value at most 255, for which the computation is exact up to the
    accumulation of the sums in double precision.
    """
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    mean_a, mean_b = a.mean(dtype=np.float64), b.mean(dtype=np.float64)
    covariance = np.multiply(a, b).mean(dtype=np.float64) - mean_a * mean_b
    var_a = np.square(a).mean(dtype=np.float64) - mean_a**2
    var_b = np.square(b).mean(dtype=np.float64) - mean_b**2
    if var_a <= 0 or var_b <= 0:
        return float("nan")
    return float(covariance / np.sqrt(var_a * var_b))


def pair_statistics(first: np.ndarray, second: np.ndarray, threshold: float = 5.0) -> dict:
    """Return the statistics of the difference of two sets of ``uint8`` images.

    Args:
        first: images of shape ``(N, H, W, C)``.
        second: images of the same shape, where image ``n`` is the counterpart of ``first[n]``.
        threshold: the entry ``above`` counts the pairs of images whose root mean squared
            difference exceeds this number of grey levels.
    """
    if first.shape != second.shape or first.ndim != 4:
        raise ValueError("Expected two sets of images of the same shape (N, H, W, C).")
    difference = first.astype(np.int16) - second.astype(np.int16)
    squares = np.square(difference, dtype=np.float32)
    per_image = np.sqrt(squares.mean(axis=(1, 2, 3), dtype=np.float64))
    return {
        "rms": float(np.sqrt(squares.mean(dtype=np.float64))),
        "median": float(np.median(per_image)),
        "q99": float(np.quantile(per_image, 0.99)),
        "max": float(per_image.max()),
        "above": int((per_image > threshold).sum()),
        "corr_h": correlation(difference[:, :, 1:], difference[:, :, :-1]),
        "corr_v": correlation(difference[:, 1:], difference[:, :-1]),
        "corr_image": correlation(difference, second),
    }


def find_pairs(root: str | Path) -> list[tuple[Path, Path]]:
    """Return all pairs of run directories below ``root`` whose images can be compared one by one.

    These are the runs of the GFDM sampler and the runs of the twin sampler with coupled noise
    which agree in the model, the mode, the number of steps, and the seed. Within a pair, the
    GFDM sampler comes first, and the twin sampler with a denoising step comes last.
    """
    groups: dict[tuple, list[tuple[int, Path]]] = {}
    for config_path in sorted(Path(root).glob("*/*/config.json")):
        config = json.loads(config_path.read_text())
        if config["sampler"] == "twin" and not config.get("coupled"):
            continue
        rank = 0 if config["sampler"] == "augmented" else 2 if config.get("denoise") else 1
        key = (config_path.parent.parent.name, config["mode"], config["steps"], config["seed"])
        groups.setdefault(key, []).append((rank, config_path.parent))
    pairs = []
    for key in sorted(groups):
        runs = [directory for _, directory in sorted(groups[key])]
        pairs.extend(combinations(runs, 2))
    return pairs


def collect(root: str | Path, threshold: float = 5.0) -> list[dict]:
    """Return one row of statistics for every pair of complete runs below ``root``."""
    rows = []
    for first, second in find_pairs(root):
        try:
            images_a, labels_a = load_samples(first)
            images_b, labels_b = load_samples(second)
        except FileNotFoundError:
            continue
        if images_a.shape != images_b.shape:
            continue
        if not np.array_equal(labels_a, labels_b):
            raise ValueError(f"The runs {first} and {second} have different class labels.")
        row = {
            "model": first.parent.name,
            "first": first.name,
            "second": second.name,
            "samples": len(images_a),
        }
        row.update(pair_statistics(images_a, images_b, threshold=threshold))
        rows.append(row)
    return rows


def format_table(rows: list[dict]) -> str:
    """Format the rows as a plain text table."""

    def cell(row, column):
        value = row[column]
        return f"{value:.3f}" if isinstance(value, float) else str(value)

    table = [COLUMNS] + [[cell(row, column) for column in COLUMNS] for row in rows]
    widths = [max(len(line[i]) for line in table) for i in range(len(COLUMNS))]
    return "\n".join(
        "  ".join(c.ljust(w) for c, w in zip(line, widths, strict=True)) for line in table
    )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("root", nargs="?", default="results", help="results directory")
    parser.add_argument("--csv", default=None, help="also write the table to this CSV file")
    parser.add_argument(
        "--threshold", type=float, default=5.0, help="threshold of the column 'above'"
    )
    args = parser.parse_args(argv)

    rows = collect(args.root, threshold=args.threshold)
    print(format_table(rows))
    if args.csv:
        with open(args.csv, "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nwritten to {args.csv}")


if __name__ == "__main__":
    main()
