import argparse
import hashlib
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from vision import load_detector, write_csv


def add_rain(image, seed):
    generator = np.random.default_rng(seed)
    streaks = np.zeros(image.shape[:2], dtype=np.float32)
    drops = generator.random(streaks.shape) < 0.003
    streaks[drops] = 180
    kernel = np.eye(11, dtype=np.float32)
    overlay = cv2.filter2D(streaks, -1, kernel)
    return np.clip(
        image.astype(np.float32) * 0.76 + overlay[:, :, None] * 0.35, 0, 255
    ).astype(np.uint8)


def prepare_training(manifest, output, names, rain):
    groups = defaultdict(list)
    for row in json.loads(manifest.read_text()):
        groups[row["weather"], row["light"]].append(row)
    train_count = dev_count = 0
    assignments = []
    for rows in groups.values():
        rows.sort(key=lambda row: hashlib.sha256(row["name"].encode()).digest())
        for index, row in enumerate(rows):
            partition = "dev" if index % 5 == 0 else "fit"
            assignments.append(
                dict(
                    name=row["name"],
                    split=partition,
                    weather=row["weather"],
                    light=row["light"],
                    pedestrians=len(row["boxes"]),
                )
            )
            images = output / "images" / partition
            labels = output / "labels" / partition
            images.mkdir(parents=True, exist_ok=True)
            labels.mkdir(parents=True, exist_ok=True)
            source = manifest.parent / "images" / row["name"]
            image = cv2.imread(str(source))
            if image is None:
                raise ValueError(f"Cannot read {source}")
            h, w = image.shape[:2]
            if rain and partition == "fit" and index % 4 == 1:
                seed = int(hashlib.sha256(row["name"].encode()).hexdigest()[:8], 16)
                if not cv2.imwrite(str(images / row["name"]), add_rain(image, seed)):
                    raise OSError(f"Failed to write augmented image {source}")
            else:
                shutil.copyfile(source, images / row["name"])
            lines = []
            for class_id, (x1, y1, x2, y2) in row["training_labels"]:
                x1, x2 = max(0, x1), min(w, x2)
                y1, y2 = max(0, y1), min(h, y2)
                if x2 > x1 and y2 > y1:
                    lines.append(
                        f"{class_id} {(x1 + x2) / (2 * w):.8f} {(y1 + y2) / (2 * h):.8f} {(x2 - x1) / w:.8f} {(y2 - y1) / h:.8f}"
                    )
            (labels / Path(row["name"]).with_suffix(".txt")).write_text(
                "\n".join(lines)
            )
            dev_count += partition == "dev"
            train_count += partition == "fit"
    config = dict(
        path=str(output.resolve()), train="images/fit", val="images/dev", names=names
    )
    write_csv(
        output / "assignments.csv",
        ["name", "split", "weather", "light", "pedestrians"],
        sorted(assignments, key=lambda row: row["name"]),
    )
    path = output / "dataset.yaml"
    path.write_text(yaml.safe_dump(config))
    return path, train_count, dev_count


def train(args):
    args.output.mkdir(parents=True, exist_ok=False)
    model = load_detector(args.weights)
    config, fit, dev = prepare_training(
        args.manifest, args.output / "dataset", model.names, args.rain_augment
    )
    elapsed = []
    phases = [("head", 22, 1), ("unfreeze", 10, args.unfreeze_epochs)]
    for name, frozen, epochs in phases:
        if not epochs:
            continue
        start = time.monotonic()
        model.train(
            data=str(config.resolve()),
            epochs=epochs,
            freeze=frozen,
            imgsz=512,
            batch=2,
            device="cpu",
            workers=0,
            seed=42,
            deterministic=True,
            amp=False,
            optimizer="AdamW",
            lr0=0.001,
            project=str(args.output.resolve()),
            name=name,
            exist_ok=False,
            plots=False,
            mosaic=0,
            verbose=False,
        )
        elapsed.append(
            dict(
                phase=name,
                epochs=epochs,
                frozen=frozen,
                seconds=round(time.monotonic() - start, 2),
            )
        )
        checkpoint = model.trainer.best
        model = load_detector(checkpoint)
        log = dict(
            fit_images=fit,
            development_images=dev,
            rain_augmentation=args.rain_augment,
            phases=elapsed,
            checkpoint=str(checkpoint.relative_to(args.output.resolve())),
        )
        (args.output / "timing.json").write_text(json.dumps(log, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/train/manifest.json")
    )
    parser.add_argument("--weights", default="weights/yolov8n.pt")
    parser.add_argument("--output", type=Path, default=Path("artifacts/training"))
    parser.add_argument("--rain-augment", action="store_true")
    parser.add_argument("--unfreeze-epochs", type=int, default=1)
    args = parser.parse_args()
    if args.unfreeze_epochs < 0:
        parser.error("Epochs must be nonnegative")
    train(args)
