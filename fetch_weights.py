import hashlib
from pathlib import Path

from prepare import download

URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt"
DIGEST = "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36"


def fetch():
    target = Path("weights/yolov8n.pt")
    download(URL, target)
    if hashlib.sha256(target.read_bytes()).hexdigest() != DIGEST:
        raise ValueError(
            f"Unexpected YOLOv8n file at {target}. Check the file before running inference."
        )
    print(f"Verified {target}")


if __name__ == "__main__":
    fetch()
