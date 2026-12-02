# Pedestrian Early Warning

How much pedestrian warning does a dashcam detector provide in daylight and at night? This CPU experiment compares YOLOv8n against labeled BDD100K images and measures first-alert timing on two JAAD clips. Under clear skies, the pretrained detector found **35 of 124** pedestrians in daylight and **18 of 125** at night on the reserved validation sample. The estimated median range for those matched detections was about 37 ft in both groups. Counting misses changes the interpretation.

On all 768 reserved images, fine-tuning matched two additional pedestrians (187 versus 185) and produced 25 additional false positives (79 versus 54). The demo uses the pretrained model.

![Day and night pedestrian recall and median matched range across clear, rainy and snowy conditions](results/validation/day-night.png)

[Experiment results](results/README.md) · [Daytime demo video](results/jaad/daytime-demo.mp4) · [Dataset notices](DATA-NOTICES.md)

## Run the demonstration

The recorded clip compares immediate detections with a three-frame confirmation rule. Each label shows a predicted track ID, confidence, estimated feet, and estimated seconds at 30 mph. The interactive version accepts a video upload.

~~~sh
docker build -t pedestrian-warning .
docker run --rm -p 127.0.0.1:8501:8501 pedestrian-warning sh -c 'python jaad.py 1 && exec streamlit run app.py --server.address=0.0.0.0 --server.headless=true --browser.gatherUsageStats=false'
~~~

Open [the local demo](http://127.0.0.1:8501) and select **Run detector**. The first command builds the CPU environment and verifies the pretrained weights. The second downloads the example clip and starts the interface. To use only your own files, run the image with its default command.

## Reproduce the experiments

Use Python 3.11 on Linux. The checked environment was ARM64 Ubuntu on Docker Desktop. Downloaded images, model weights and generated videos stay in local working directories.

~~~sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python fetch_weights.py
python -m unittest -v
python prepare.py val --per-cell 168
python evaluate.py --exclude-images results/baseline/images.csv --output artifacts/validation
python plot_results.py artifacts/validation/conditions.csv artifacts/validation/day-night.png
~~~

The validation command evaluates 768 images after excluding the original 240-image pilot. The CSV files identify every evaluated image, group totals, and individual matches and misses. To reproduce the pilot, prepare validation with `--per-cell 40` and run the evaluator without an exclusion file.

| Entry point | Run or output |
| --- | --- |
| `prepare.py` | Fetch fixed BDD100K train or validation subsets balanced over six weather and lighting combinations. |
| `annotate.py` | Run the 640 px road-class prototype, for example `python annotate.py data/val/images/b29c2372-b53a797c.jpg --conf 0.25`. Writes an image and box CSV. |
| `train.py` | Train the detection head for one epoch and partially unfreeze for a second. For the full run, use `python prepare.py train --per-cell 500`, then `python train.py --output artifacts/study-fit`. Each training run needs a fresh output directory. |
| `evaluate.py` | Score pedestrians at 512 px on CPU. For a trained model add `--weights artifacts/study-fit/unfreeze/weights/best.pt` to the validation command. |
| `demo.py` | Run `python jaad.py 1`, then `python demo.py data/jaad/video_0001.mp4 --annotations data/jaad/video_0001.xml`. Outputs an H.264 video, per-frame predictions, and first-alert times for labeled tracks. Use clip 127 with its matching XML to reproduce the nighttime example. |
| `app.py` | Run `streamlit run app.py` for the upload interface. |
| `vision.py` | Shared detector, box matching, and range calculations. |

## Project dates

| Date in 2026 | Milestone |
| --- | --- |
| November 1 | Proposal sent. |
| November 13 | Progress report documented a working prototype and a 640 px street-photo example. |
| December 1 | Planned code-completion target. |
| December 4 | Sandbox implementation, experiments, and final project due date. |

The current implementation was rebuilt from the report. Its dashcam runs have their own inputs and measurements.
