import csv
import tempfile
from pathlib import Path

import streamlit as st

from demo import render

st.set_page_config(page_title="Pedestrian warning demo", layout="wide")
st.title("Pedestrian warning demo")
upload = st.file_uploader("Dashcam clip", type=["mp4", "avi", "mov"])
window = st.slider("Consecutive detections required for a confirmed alert", 1, 5, 3)
st.caption(
    "Distances assume a 1.70 m person and a 90° horizontal field of view. Warning time assumes 30 mph."
)
example = Path("data/jaad/video_0001.mp4")
if upload is None and example.exists():
    st.write("Using JAAD daytime clip 0001.")
if upload is None and not example.exists():
    st.info("Upload a clip or run python jaad.py 1 to load the example.")
if st.button("Run detector", disabled=upload is None and not example.exists()):
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        source = example
        labels = example.with_suffix(".xml") if upload is None else None
        if upload is not None:
            source = root / ("input" + Path(upload.name).suffix.lower())
            source.write_bytes(upload.getbuffer())
        with st.spinner("Processing frames on CPU"):
            render(source, labels, "weights/yolov8n.pt", window, root)
        st.video((root / "comparison.mp4").read_bytes())
        st.download_button(
            "Download annotated clip",
            (root / "comparison.mp4").read_bytes(),
            "pedestrian-warning.mp4",
            "video/mp4",
            on_click="ignore",
        )
        if labels:
            with (root / "first_alerts.csv").open() as table:
                st.dataframe(list(csv.DictReader(table)), hide_index=True)
