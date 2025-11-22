#!/usr/bin/env python3
import argparse
import csv
import statistics
from pathlib import Path


def analyze(csv_path: Path) -> None:
    times = []
    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("elapsed_seconds"):
                times.append(float(row["elapsed_seconds"]))

    if not times:
        print(f"No valid elapsed_seconds entries found in {csv_path}")
        return

    avg = statistics.mean(times)
    std = statistics.pstdev(times) if len(times) > 1 else 0.0
    print(f"File: {csv_path}")
    print(f"Runs: {len(times)}")
    print(f"Average time (s): {avg:.4f}")
    print(f"Std dev (s):     {std:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze benchmark CSV results for object detection."
    )
    parser.add_argument("csv", type=str, help="Path to CSV results file")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    csv_path = Path(args.csv)
    analyze(csv_path)


if __name__ == "__main__":
    main()
