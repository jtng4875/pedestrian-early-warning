import argparse
from pathlib import Path

import cv2

from vision import load_detector, write_csv

ROAD_CLASSES = {
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "traffic light",
    "stop sign",
}


def annotate(args):
    model = load_detector(args.weights)
    classes = [key for key, name in model.names.items() if name in ROAD_CLASSES]
    result = model.predict(
        str(args.image),
        device="cpu",
        imgsz=640,
        classes=classes,
        conf=args.conf,
        verbose=False,
    )[0]
    args.output.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output / "frame.jpg"), result.plot()):
        raise OSError("Failed to write the annotated frame")
    rows = []
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        rows.append(
            dict(
                label=model.names[int(box.cls.item())],
                confidence=round(box.conf.item(), 5),
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                width=x2 - x1,
                height=y2 - y1,
            )
        )
    write_csv(
        args.output / "boxes.csv",
        ["label", "confidence", "x1", "y1", "x2", "y2", "width", "height"],
        rows,
    )
    print(f"{len(rows)} detections at confidence {args.conf}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--weights", default="weights/yolov8n.pt")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--output", type=Path, default=Path("artifacts/frame"))
    annotate(parser.parse_args())
