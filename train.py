import argparse
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import cv2
import yaml

from vision import load_detector


def prepare_training(manifest, output):
    groups = defaultdict(list)
    for row in json.loads(manifest.read_text()):
        groups[row["weather"], row["light"]].append(row)
    train_count = dev_count = 0
    for rows in groups.values():
        rows.sort(key=lambda row: hashlib.sha256(row["name"].encode()).digest())
        for index, row in enumerate(rows):
            partition = "dev" if index % 5 == 0 else "fit"
            images = output / "images" / partition
            labels = output / "labels" / partition
            images.mkdir(parents=True, exist_ok=True)
            labels.mkdir(parents=True, exist_ok=True)
            source = manifest.parent / "images" / row["name"]
            image = cv2.imread(str(source))
            if image is None:
                raise ValueError(f"Cannot read {source}")
            h, w = image.shape[:2]
            os.link(source, images / row["name"])
            lines = []
            for x1, y1, x2, y2 in row["boxes"]:
                x1, x2 = max(0, x1), min(w, x2)
                y1, y2 = max(0, y1), min(h, y2)
                if x2 > x1 and y2 > y1:
                    lines.append(f"0 {(x1+x2)/(2*w):.8f} {(y1+y2)/(2*h):.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}")
            (labels / Path(row["name"]).with_suffix(".txt")).write_text("\n".join(lines))
            dev_count += partition == "dev"
            train_count += partition == "fit"
    config = dict(path=str(output.resolve()), train="images/fit", val="images/dev", names={0:"pedestrian"})
    path = output / "dataset.yaml"
    path.write_text(yaml.safe_dump(config))
    return path, train_count, dev_count


def train(args):
    args.output.mkdir(parents=True, exist_ok=False)
    config, fit, dev = prepare_training(args.manifest, args.output / "dataset")
    model = load_detector(args.weights)
    elapsed = []
    phases = [("head", 22, 1), ("unfreeze", 10, args.unfreeze_epochs)]
    for name, frozen, epochs in phases:
        if not epochs:
            continue
        start = time.monotonic()
        model.train(data=str(config.resolve()), epochs=epochs, freeze=frozen, imgsz=512, batch=2,
                    device="cpu", workers=0, seed=42, deterministic=True, amp=False, optimizer="AdamW",
                    lr0=0.001, project=str(args.output.resolve()), name=name, exist_ok=False,
                    plots=False, mosaic=0, verbose=False)
        elapsed.append(dict(phase=name, epochs=epochs, frozen=frozen, seconds=round(time.monotonic()-start, 2)))
        checkpoint = model.trainer.best
        model = load_detector(checkpoint)
        log = dict(fit_images=fit, development_images=dev, phases=elapsed, checkpoint=str(checkpoint.relative_to(args.output.resolve())))
        (args.output / "timing.json").write_text(json.dumps(log, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("data/train/manifest.json"))
    parser.add_argument("--weights", default="weights/yolov8n.pt")
    parser.add_argument("--output", type=Path, default=Path("artifacts/training"))
    parser.add_argument("--unfreeze-epochs", type=int, default=1)
    args = parser.parse_args()
    if args.unfreeze_epochs < 0:
        parser.error("Epochs must be nonnegative")
    train(args)
