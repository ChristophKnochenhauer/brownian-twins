"""Print the GPU time of the sampling runs from the log files of ``scripts/run_plan.sh``.

The logs contain one line for every batch of a run with the time it took. The script adds these
times up for every run, every plan, and all plans together. The time for computing the FID is not
part of the logs. By default the logs of the runs of the paper in ``reference/logs`` are read.

Example:
    uv run python scripts/gpu_hours.py
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

JOB = re.compile(r"=== \S+ \S+ GPU \d+, job \d+/\d+: (.*)")
BATCH = re.compile(r"batch \d+/\d+: \d+ samples in ([\d.]+)s")


def read_logs(directory: str | Path) -> dict[tuple[str, str], list[float]]:
    """Return the times of the batches in seconds for every run, keyed by plan and arguments."""
    seconds: dict[tuple[str, str], list[float]] = defaultdict(list)
    for log in sorted(Path(directory).glob("*.log")):
        plan = re.sub(r"_gpu\d+$", "", log.stem)
        job = None
        for line in log.read_text().splitlines():
            if match := JOB.match(line):
                job = (plan, match.group(1))
            elif (match := BATCH.match(line)) and job is not None:
                seconds[job].append(float(match.group(1)))
    return seconds


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("logs", nargs="?", default="reference/logs", help="directory of the logs")
    args = parser.parse_args(argv)

    seconds = read_logs(args.logs)
    per_plan: dict[str, list[float]] = defaultdict(list)
    per_steps: dict[int, list[float]] = defaultdict(list)
    for (plan, arguments), batches in seconds.items():
        hours = sum(batches) / 3600
        per_plan[plan].append(hours)
        per_steps[int(re.search(r"--steps (\d+)", arguments).group(1))].append(hours)
        print(f"{hours:6.2f} h  {len(batches):3d} batches  {plan:12s} {arguments}")

    print()
    for plan, hours in per_plan.items():
        print(f"{plan:12s} {len(hours):2d} runs, {sum(hours):6.1f} GPU hours")
    total = sum(sum(hours) for hours in per_plan.values())
    print(f"{'all plans':12s} {len(seconds):2d} runs, {total:6.1f} GPU hours")
    print()
    for steps, hours in sorted(per_steps.items()):
        print(f"N = {steps:4d}: {min(hours):5.2f} to {max(hours):5.2f} GPU hours per run")


if __name__ == "__main__":
    main()
