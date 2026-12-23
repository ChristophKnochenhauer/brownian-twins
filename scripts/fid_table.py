"""Print the FID values of Table 1 and Figure 1 and the differences of paired runs.

The values are read from a table written by ``twins-summary``, by default from the table of the
runs of the paper in ``reference/summary.csv``. The first table of the output shows the FID of
every finished run, with one row per model and sampler and one column per mode and number of
steps. The second one shows the root mean squared difference between the images of a run of the
twin sampler and those of the run of the GFDM sampler with the same noise, in grey levels.

Examples:
    uv run python scripts/fid_table.py
    uv run python scripts/fid_table.py results/summary.csv --fid clean
"""

from __future__ import annotations

import argparse
import csv
import re

MODES = {"sde": "SDE", "ode": "PF"}
SAMPLERS = ["augmented", "twin_coupled", "twin_coupled_denoise", "twin", "twin_denoise"]
# The summary stores differences on the scale [-1, 1] of the pixels; one grey level is 1 / 127.5.
GREY_LEVELS = 127.5


def model_parameters(model: str) -> tuple[float, int]:
    """Return the Hurst index and the number of augmenting processes of a model directory."""
    match = re.search(r"_H([\d.]+)_K(\d+)$", model)
    if match is None:
        raise ValueError(f"Unexpected name of a model directory: {model!r}.")
    return float(match.group(1)), int(match.group(2))


def row_label(model: str, sampler: str) -> str:
    """Return the name of a model and a sampler as in Table 1 of the paper."""
    hurst, num_aug = model_parameters(model)
    if num_aug == 0:
        # Without augmenting processes both samplers are the Euler scheme of the Brownian model.
        name = "Euler, Tweedie" if sampler.endswith("denoise") else "Euler"
        return f"Brownian, K=0  {name}"
    name = sampler.replace("_coupled", "").replace("_denoise", ", Tweedie")
    return f"H={hurst}, K={num_aug}  {name}"


def pivot(rows: list[dict], column: str, scale: float, digits: int) -> str:
    """Format one column of the summary as a table with one row per model and sampler."""
    values = {
        (row["model"], row["sampler"], row["mode"], int(row["steps"])): scale * float(row[column])
        for row in rows
        if row[column] and row["samples"] == row["target"]
    }
    if not values:
        return "(no values)"
    columns = sorted({key[2:] for key in values}, key=lambda c: (list(MODES).index(c[0]), c[1]))
    # As in the paper: the fractional models in the order of decreasing Hurst index, then the
    # Brownian baseline.
    lines = sorted(
        {key[:2] for key in values},
        key=lambda r: (-model_parameters(r[0])[0], SAMPLERS.index(r[1])),
    )
    table = [[""] + [f"{MODES[mode]} {steps}" for mode, steps in columns]]
    for line in lines:
        cells = [values.get((*line, *c)) for c in columns]
        table.append([row_label(*line)] + ["--" if v is None else f"{v:.{digits}f}" for v in cells])
    widths = [max(len(line[i]) for line in table) for i in range(len(table[0]))]
    return "\n".join(
        "  ".join(
            [line[0].ljust(widths[0])]
            + [c.rjust(w) for c, w in zip(line[1:], widths[1:], strict=True)]
        )
        for line in table
    )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("summary", nargs="?", default="reference/summary.csv", help="CSV file")
    parser.add_argument(
        "--fid",
        choices=["legacy_tensorflow", "clean"],
        default="legacy_tensorflow",
        help="variant of the FID, see twins.fid",
    )
    args = parser.parse_args(argv)

    with open(args.summary, newline="") as file:
        rows = list(csv.DictReader(file))
    print(f"FID ({args.fid}) for N steps of the stochastic sampler (SDE)", end=" ")
    print("and of the probability flow (PF)")
    print(pivot(rows, args.fid, scale=1.0, digits=2))
    print("\nRoot mean squared difference from the images of the GFDM sampler, in grey levels")
    print(pivot(rows, "rmse", scale=GREY_LEVELS, digits=1))


if __name__ == "__main__":
    main()
