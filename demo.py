import argparse
import subprocess
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from statistics import median

import cv2
import imageio_ffmpeg
import numpy as np

from vision import detect, load_detector, match, range_metres, write_csv


def visible_tracks(xml):
    frames = defaultdict(list)
    if xml is None:
        return frames
    for track in ET.parse(xml).findall("track"):
        if track.get("label") not in {"ped", "pedestrian"}:
            continue
        for box in track.findall("box"):
            if (
                box.get("outside") == "1"
                or box.findtext("attribute[@name='occlusion']") == "full"
            ):
                continue
            coords = [float(box.attrib[k]) for k in ("xtl", "ytl", "xbr", "ybr")]
            identity = box.findtext("attribute[@name='id']")
            if not identity:
                raise ValueError("JAAD pedestrian box has no identity")
            frames[int(box.attrib["frame"])].append((identity, coords))
    return frames


class TrackHistory:
    def __init__(self, window):
        self.window = window
        self.last = {}
        self.next_id = 1

    def update(self, detections):
        ids = sorted(self.last)
        previous = [self.last[i][-1] for i in ids]
        pairs, _ = match(detections, previous, threshold=0.3)
        active = {}
        tracked = []
        for score, box, index in pairs:
            if index is None:
                key = self.next_id
                self.next_id += 1
            else:
                key = ids[index]
            history = (self.last.get(key, []) + [box])[-self.window :]
            active[key] = history
            smooth = (
                [median(axis) for axis in zip(*history)]
                if len(history) == self.window
                else None
            )
            tracked.append((key, score, box, smooth))
        self.last = active
        return tracked


def paint(view, box, label, color):
    x, y, right, bottom = (round(v) for v in box)
    scale = view.shape[1] / 640
    font = cv2.FONT_HERSHEY_SIMPLEX
    stroke = max(1, round(1.25 * scale))
    padding = max(2, round(3 * scale))
    (width, height), baseline = cv2.getTextSize(label, font, 0.48 * scale, stroke)
    left = max(0, min(x, view.shape[1] - width - 2 * padding))
    top = max(round(38 * scale), y - height - baseline - 2 * padding)
    cv2.rectangle(view, (x, y), (right, bottom), color, stroke)
    cv2.rectangle(
        view,
        (left, top),
        (left + width + 2 * padding, top + height + baseline + 2 * padding),
        (25, 25, 25),
        -1,
    )
    cv2.putText(
        view,
        label,
        (left + padding, top + padding + height),
        font,
        0.48 * scale,
        color,
        stroke,
        cv2.LINE_AA,
    )


def panel(image, title):
    h, w = image.shape[:2]
    view = cv2.resize(image, (640, 2 * round(320 * h / w)))
    cv2.rectangle(view, (0, 0), (640, 36), (30, 30, 30), -1)
    cv2.putText(
        view,
        title,
        (12, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return view


def render(video, annotations, weights, window, output):
    model = load_detector(weights)
    tracks = TrackHistory(window)
    truth = visible_tracks(annotations)
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not capture.isOpened() or fps <= 0:
        raise ValueError(f"Cannot read video or frame rate from {video}")
    output.mkdir(parents=True, exist_ok=True)
    writer = None
    starts = {}
    events = []
    frame_index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            width = frame.shape[1]
            tracked = tracks.update(detect(model, frame))
            frame_labels = truth[frame_index]
            for identity, _ in frame_labels:
                starts.setdefault(
                    identity,
                    dict(
                        track=identity,
                        first_visible=frame_index,
                        raw_frame=None,
                        confirmed_frame=None,
                        raw_distance_m=None,
                        confirmed_distance_m=None,
                    ),
                )
            raw_view = frame.copy()
            smooth_view = frame.copy()
            for mode, view, color in [
                ("raw", raw_view, (90, 220, 250)),
                ("confirmed", smooth_view, (120, 240, 120)),
            ]:
                detections = []
                for key, score, box, smooth in tracked:
                    coords = box if mode == "raw" else smooth
                    if coords is None:
                        continue
                    distance = range_metres(coords, width)
                    paint(
                        view,
                        coords,
                        f"{key}  {score:.2f}  {distance / 0.3048:.0f} ft  {distance / 13.4112:.1f}s",
                        color,
                    )
                    detections.append((score, coords))
                    events.append(
                        dict(
                            frame=frame_index,
                            seconds=round(frame_index / fps, 4),
                            mode=mode,
                            track=key,
                            score=round(score, 4),
                            range_m=round(distance, 3),
                        )
                    )
                pairs, _ = match(detections, [box for _, box in frame_labels])
                for _, coords, matched in pairs:
                    if matched is None:
                        continue
                    record = starts[frame_labels[matched][0]]
                    if record[mode + "_frame"] is None:
                        record[mode + "_frame"] = frame_index
                        record[mode + "_distance_m"] = round(
                            range_metres(coords, width), 3
                        )
            composed = np.hstack(
                [
                    panel(raw_view, "YOLOv8n | raw detections"),
                    panel(
                        smooth_view,
                        f"{window}-frame confirmation | estimated range at 30 mph",
                    ),
                ]
            )
            if writer is None:
                h, w = composed.shape[:2]
                writer = cv2.VideoWriter(
                    str(output / "render.tmp.mp4"),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (w, h),
                )
                if not writer.isOpened():
                    raise RuntimeError("Could not open the MP4 writer")
            writer.write(composed)
            frame_index += 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    if frame_index == 0:
        raise ValueError("Video contained no readable frames")
    if annotations and max(truth, default=-1) >= frame_index:
        raise ValueError("Annotations extend past the end of the decoded video")
    converted = output / "comparison.tmp.mp4"
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(output / "render.tmp.mp4"),
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "23",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(converted),
        ],
        check=True,
    )
    converted.replace(output / "comparison.mp4")
    (output / "render.tmp.mp4").unlink()
    for record in starts.values():
        for mode in ("raw", "confirmed"):
            first = record[mode + "_frame"]
            record[mode + "_latency_s"] = (
                round((first - record["first_visible"]) / fps, 4)
                if first is not None
                else None
            )
    write_csv(
        output / "timeline.csv",
        ["frame", "seconds", "mode", "track", "score", "range_m"],
        events,
    )
    if annotations:
        fields = [
            "track",
            "first_visible",
            "raw_frame",
            "confirmed_frame",
            "raw_distance_m",
            "confirmed_distance_m",
            "raw_latency_s",
            "confirmed_latency_s",
        ]
        write_csv(output / "first_alerts.csv", fields, starts.values())
    print(f"{frame_index} frames at {fps:.3f} FPS; {len(starts)} labeled tracks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--weights", default="weights/yolov8n.pt")
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("artifacts/demo"))
    args = parser.parse_args()
    if args.window < 1:
        parser.error("The confirmation window must be positive")
    render(**vars(args))
