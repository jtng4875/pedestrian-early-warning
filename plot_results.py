import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def draw(source, destination):
    with source.open() as handle:
        rows = {(r["weather"], r["light"]): r for r in csv.DictReader(handle)}
    weather = ["clear", "rainy", "snowy"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    for mode, color, shift in [
        ("daytime", "#24725b", -0.17),
        ("night", "#67499a", 0.17),
    ]:
        coords = [i + shift for i in range(len(weather))]
        recall = [
            100 * float(rows[w, mode]["recall"])
            if rows[w, mode]["recall"]
            else float("nan")
            for w in weather
        ]
        distances = [
            float(rows[w, mode]["median_distance_m"]) / 0.3048
            if rows[w, mode]["median_distance_m"]
            else float("nan")
            for w in weather
        ]
        for ax, values in zip(axes, [recall, distances]):
            bars = ax.bar(coords, values, width=0.3, label=mode.title(), color=color)
            ax.bar_label(bars, fmt="%.1f", fontsize=9, padding=3)
    for ax in axes:
        ax.set_xticks(range(3), [w.title() for w in weather])
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.18)
        ax.margins(y=0.18)
    axes[0].set(
        title="Labeled pedestrians detected", ylabel="Recall (%)", ylim=(0, 100)
    )
    axes[1].set(
        title="Estimated range of matched detections", ylabel="Median distance (ft)"
    )
    axes[0].legend(frameon=False)
    fig.suptitle("Pedestrian detection on BDD100K validation images", fontsize=15)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("conditions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    draw(args.conditions, args.output)
