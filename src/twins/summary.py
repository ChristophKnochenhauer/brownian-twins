"""Summarize the runs below a results directory as a table and a CSV file.

For every run the table shows its progress and the FID values stored by ``twins-fid --save`` or
``twins-generate --fid``. If a twin run with coupled noise has a GFDM counterpart with the same
model, mode, number of steps, and seed, the table also shows the root mean squared difference of
the two sets of images, on the scale [-1, 1] of the pixels. Runs with ``--denoise`` are compared
with the same counterpart and carry the suffix ``_denoise`` in the column of the sampler.

Example:
    uv run twins-summary results
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from twins.fid import MODES, RESULT_FILE

COLUMNS = ["model", "sampler", "mode", "steps", "seed", "samples", "target", *MODES, "rmse"]


def count_samples(directory: Path) -> int:
    """Return the number of samples in the finished shards of a run."""
    total = 0
    for shard in directory.glob("shard_*.npz"):
        with np.load(shard) as data:
            total += len(data["labels"])
    return total


def pair_rmse(directory: Path, counterpart: Path) -> float | None:
    """Return the root mean squared pixel difference of two runs with the same seeds."""
    from twins.generate import load_samples

    a, _ = load_samples(directory)
    b, _ = load_samples(counterpart)
    if a.shape != b.shape:
        return None
    difference = (a.astype(np.float32) - b.astype(np.float32)) / 127.5
    return float(np.sqrt(np.mean(difference**2)))


def collect(root: str | Path, pairs: bool = True) -> list[dict]:
    """Collect one row for every run directory below ``root``."""
    rows = []
    for config_path in sorted(Path(root).glob("*/*/config.json")):
        directory = config_path.parent
        config = json.loads(config_path.read_text())
        samples = count_samples(directory)
        sampler = config["sampler"] + ("_coupled" if config.get("coupled") else "")
        row = {
            "model": directory.parent.name,
            "sampler": sampler + ("_denoise" if config.get("denoise") else ""),
            "mode": config["mode"],
            "steps": config["steps"],
            "seed": config["seed"],
            "samples": samples,
            "target": config["n_samples"],
        }
        fid_path = directory / RESULT_FILE
        if fid_path.exists():
            stored = json.loads(fid_path.read_text())
            if stored.get("num_samples") == samples:
                row.update(stored["fid"])
        counterpart = directory.parent / (
            f"augmented_{config['mode']}{config['steps']}_seed{config['seed']}"
        )
        complete = samples == config["n_samples"]
        if pairs and sampler == "twin_coupled" and complete and counterpart.is_dir():
            if count_samples(counterpart) == samples:
                row["rmse"] = pair_rmse(directory, counterpart)
        rows.append(row)
    return rows


def format_table(rows: list[dict]) -> str:
    """Format the rows as a plain text table."""

    def cell(row, column):
        value = row.get(column, "")
        return f"{value:.4f}" if isinstance(value, float) else str(value)

    table = [COLUMNS] + [[cell(row, column) for column in COLUMNS] for row in rows]
    widths = [max(len(line[i]) for line in table) for i in range(len(COLUMNS))]
    return "\n".join(
        "  ".join(c.ljust(w) for c, w in zip(line, widths, strict=True)) for line in table
    )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("root", nargs="?", default="results", help="results directory")
    parser.add_argument("--csv", default=None, help="CSV file, by default <root>/summary.csv")
    parser.add_argument("--no-pairs", action="store_true", help="skip the pairwise comparison")
    args = parser.parse_args(argv)

    rows = collect(args.root, pairs=not args.no_pairs)
    print(format_table(rows))
    csv_path = Path(args.csv) if args.csv else Path(args.root) / "summary.csv"
    with open(csv_path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwritten to {csv_path}")


if __name__ == "__main__":
    main()
