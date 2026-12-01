import argparse
import hashlib
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

REVISION = "8815413186fa94069e0ea8a384453476d576dda8"
BASE = f"https://huggingface.co/datasets/dronefreak/BDD100K/resolve/{REVISION}/data/images_100k/100k"
WEATHER = ("clear", "rainy", "snowy")
LIGHT = ("daytime", "night")
COCO_IDS = {
    "person": 0,
    "bike": 1,
    "car": 2,
    "motor": 3,
    "bus": 5,
    "train": 6,
    "truck": 7,
    "traffic light": 9,
}


def download(url, target):
    if target.is_file():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    for attempt in range(4):
        try:
            with urlopen(url, timeout=45) as response, partial.open("wb") as output:
                while block := response.read(262144):
                    output.write(block)
            partial.replace(target)
            return
        except (OSError, URLError):
            partial.unlink(missing_ok=True)
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def build(split, per_cell, seed):
    root = Path("data") / split
    groups = defaultdict(list)
    shard_count = {"train": 9, "val": 2}[split]
    for index in range(shard_count):
        shard = f"shard_{index:03d}"
        metadata = root / f"{shard}.jsonl"
        download(f"{BASE}/{split}/{shard}/metadata.jsonl", metadata)
        with metadata.open() as source:
            for line in source:
                row = json.loads(line)
                group = row["weather"], row["timeofday"]
                if group[0] not in WEATHER or group[1] not in LIGHT:
                    continue
                name = row["file_name"]
                rank = hashlib.sha256(f"{seed}/{name}".encode()).hexdigest()
                groups[group].append((rank, shard, name))
    chosen = {}
    for group, candidates in sorted(groups.items()):
        for _, shard, name in sorted(candidates)[:per_cell]:
            chosen[name] = shard
        print(*group, min(len(candidates), per_cell), "of", len(candidates), flush=True)
    samples = []
    for shard in sorted(set(chosen.values())):
        with (root / f"{shard}.jsonl").open() as source:
            for line in source:
                row = json.loads(line)
                name = row["file_name"]
                if name not in chosen:
                    continue
                objects = row["objects"]
                boxes = []
                training_labels = []
                for category, (x, y, w, h) in zip(
                    objects["category"], objects["bbox"], strict=True
                ):
                    if category not in COCO_IDS or w <= 0 or h <= 0:
                        continue
                    box = [x, y, x + w, y + h]
                    if category == "person":
                        boxes.append(box)
                    if split == "train":
                        training_labels.append([COCO_IDS[category], box])
                sample = dict(
                    name=name,
                    weather=row["weather"],
                    light=row["timeofday"],
                    boxes=boxes,
                )
                if split == "train":
                    sample["training_labels"] = training_labels
                samples.append(sample)
    samples.sort(key=lambda row: row["name"])

    def fetch(row):
        name = row["name"]
        download(f"{BASE}/{split}/{chosen[name]}/{name}", root / "images" / name)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fetch, samples))
    manifest = root / "manifest.json"
    partial = manifest.with_suffix(".tmp")
    partial.write_text(json.dumps(samples, indent=2) + "\n")
    partial.replace(manifest)
    print(f"{len(samples)} images in {manifest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["train", "val"])
    parser.add_argument("--per-cell", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.per_cell < 1:
        parser.error("--per-cell must be positive")
    build(args.split, args.per_cell, args.seed)
