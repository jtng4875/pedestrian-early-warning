import csv
import math
from pathlib import Path

from ultralytics import YOLO


def load_detector(weights):
    model = YOLO(str(weights))
    if model.names.get(0) not in {"person", "pedestrian"}:
        raise ValueError("Expected class 0 to represent pedestrians")
    return model


def detect(model, image, confidence=0.25, size=512):
    result = model.predict(
        image, device="cpu", imgsz=size, conf=confidence, classes=[0], verbose=False
    )[0]
    return [(float(box.conf.item()), box.xyxy[0].tolist()) for box in result.boxes]


def iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    common = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - common
    return common / union if union > 0 else 0.0


def match(detections, boxes, threshold=0.5):
    remaining = set(range(len(boxes)))
    pairs = []
    for score, predicted in sorted(detections, key=lambda item: -item[0]):
        index = max(
            sorted(remaining), key=lambda i: iou(predicted, boxes[i]), default=None
        )
        if index is not None and iou(predicted, boxes[index]) >= threshold:
            remaining.remove(index)
            pairs.append((score, predicted, index))
        else:
            pairs.append((score, predicted, None))
    return pairs, sorted(remaining)


def range_metres(box, image_width, horizontal_fov=90, person_height=1.70):
    focal_px = image_width / (2 * math.tan(math.radians(horizontal_fov) / 2))
    return person_height * focal_px / (box[3] - box[1])


def write_csv(path, fields, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
