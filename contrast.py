import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from vision import write_csv


def read_rows(path):
    with path.open() as source:
        return list(csv.DictReader(source))


def median_range(images, indices):
    values = [d for i in indices for d in images[i]]
    return np.median(values) if values else np.nan


def summarize(directory):
    groups = defaultdict(list)
    distances = defaultdict(list)
    for row in read_rows(directory / "images.csv"):
        groups[row["weather"], row["light"]].append(row["name"])
    for row in read_rows(directory / "detections.csv"):
        if row["result"] == "tp":
            distances[row["name"]].append(float(row["distance_m"]))
    rows = []
    rng = np.random.default_rng(42)
    for weather in sorted({key[0] for key in groups}):
        cells = [
            [distances[n] for n in groups[weather, light]]
            for light in ("daytime", "night")
        ]
        if not all(cells):
            continue
        estimates = [median_range(cell, range(len(cell))) for cell in cells]
        draws = []
        for _ in range(1000):
            day, night = [
                median_range(cell, rng.integers(len(cell), size=len(cell)))
                for cell in cells
            ]
            if np.isfinite(day) and np.isfinite(night) and night > 0:
                draws.append(day / night)
        day, night = estimates
        low, high = np.percentile(draws, [2.5, 97.5]) if draws else (None, None)
        rows.append(
            dict(
                weather=weather,
                day_over_night=day / night
                if np.isfinite(day + night) and night
                else None,
                lower_95=low,
                upper_95=high,
                valid_draws=len(draws),
            )
        )
    write_csv(
        directory / "range_ratios.csv",
        ["weather", "day_over_night", "lower_95", "upper_95", "valid_draws"],
        rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    summarize(parser.parse_args().directory)
