import argparse
import csv
import json
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import cv2

from vision import detect, load_detector, match, range_metres, write_csv


def ratio(a, b):
    return round(a / b, 4) if b else None


def evaluate(args):
    model = load_detector(args.weights)
    records = json.loads(args.manifest.read_text())
    if args.exclude_images:
        with args.exclude_images.open() as source:
            excluded = {row["name"] for row in csv.DictReader(source)}
        records = [row for row in records if row["name"] not in excluded]
    if not records:
        raise ValueError("Manifest has no images")
    counts = defaultdict(lambda: dict(images=0, tp=0, fp=0, fn=0, distances=[]))
    range_counts = defaultdict(Counter)
    details = []
    for row in records:
        image = cv2.imread(str(args.manifest.parent / "images" / row["name"]))
        if image is None:
            raise ValueError(f"Missing image {row['name']}")
        detections = detect(model, image, args.conf, args.size)
        pairs, missed = match(detections, row["boxes"])
        missed_set = set(missed)
        for i, truth in enumerate(row["boxes"]):
            band = bisect_right([10, 20, 40], range_metres(truth, image.shape[1]))
            tally = range_counts[row["weather"], row["light"], band]
            tally["labeled"] += 1
            tally["matched"] += i not in missed_set
        cell = counts[row["weather"], row["light"]]
        cell["images"] += 1
        cell["fn"] += len(missed)
        common = {key: row[key] for key in ("name", "weather", "light")}
        for score, box, index in pairs:
            status = "fp" if index is None else "tp"
            cell[status] += 1
            distance = range_metres(box, image.shape[1])
            if index is not None:
                cell["distances"].append(distance)
            details.append(
                dict(
                    **common,
                    result=status,
                    confidence=round(score, 5),
                    distance_m=round(distance, 3),
                    box=box,
                )
            )
        for index in missed:
            details.append(
                dict(
                    **common,
                    result="fn",
                    confidence=None,
                    distance_m=None,
                    box=row["boxes"][index],
                )
            )
    groups = []
    for (weather, light), cell in sorted(counts.items()):
        distances = cell.pop("distances")
        tp, fp, fn = cell["tp"], cell["fp"], cell["fn"]
        middle = median(distances) if distances else None
        groups.append(
            dict(
                weather=weather,
                light=light,
                **cell,
                precision=ratio(tp, tp + fp),
                recall=ratio(tp, tp + fn),
                median_distance_m=middle,
                median_warning_s=ratio(middle, 13.4112) if middle is not None else None,
            )
        )
    range_rows = []
    for weather, light in sorted(counts):
        for band, name in enumerate(["0-10", "10-20", "20-40", "40+"]):
            tally = range_counts[weather, light, band]
            range_rows.append(
                dict(
                    weather=weather,
                    light=light,
                    range_m=name,
                    labeled=tally["labeled"],
                    matched=tally["matched"],
                    recall=ratio(tally["matched"], tally["labeled"]),
                )
            )
    write_csv(args.output / "recall_by_range.csv", range_rows[0].keys(), range_rows)
    write_csv(args.output / "conditions.csv", groups[0].keys(), groups)
    write_csv(
        args.output / "detections.csv",
        ["name", "weather", "light", "result", "confidence", "distance_m", "box"],
        details,
    )
    write_csv(
        args.output / "images.csv",
        ["name", "weather", "light"],
        ({k: r[k] for k in ("name", "weather", "light")} for r in records),
    )
    print(f"Evaluated {len(records)} images. Results in {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("data/val/manifest.json"))
    parser.add_argument("--exclude-images", type=Path)
    parser.add_argument("--weights", default="weights/yolov8n.pt")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--output", type=Path, default=Path("artifacts/baseline"))
    evaluate(parser.parse_args())
