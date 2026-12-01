import argparse
import shutil
from pathlib import Path

from remotezip import RemoteZip

from prepare import download

ARCHIVE = "https://data.nvision2.eecs.yorku.ca/JAAD_dataset/data/JAAD_clips.zip"
ANNOTATIONS = "https://raw.githubusercontent.com/ykotseruba/JAAD/d2feeac998366e47ecc54e5533c8a3fa61141dda/annotations"


def fetch(number):
    stem = f"video_{number:04d}"
    root = Path("data/jaad")
    root.mkdir(parents=True, exist_ok=True)
    download(f"{ANNOTATIONS}/{stem}.xml", root / f"{stem}.xml")
    target = root / f"{stem}.mp4"
    if not target.exists():
        partial = target.with_suffix(".part")
        with (
            RemoteZip(ARCHIVE) as archive,
            archive.open(f"JAAD_clips/{stem}.mp4") as source,
            partial.open("wb") as output,
        ):
            shutil.copyfileobj(source, output)
        partial.replace(target)
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "number",
        nargs="?",
        type=int,
        default=1,
        choices=range(1, 347),
        metavar="1..346",
    )
    fetch(parser.parse_args().number)
