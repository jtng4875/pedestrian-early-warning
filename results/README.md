# Experiment record

The question is how readily YOLOv8n sees a labeled pedestrian in different conditions, and how much estimated travel time is left at the first alert in a clip. Stills measure recall and apparent range at the sampled instant. Video tracks supply a first-visible frame and the elapsed time to detection.

## BDD100K sampling and scoring

The study selected 4,008 BDD100K images from the official train and validation splits. Within each weather and lighting combination, SHA-256 of the seed (42) and filename establishes a stable order before sampling. Images without pedestrians remain in the sample so false positives count.

| Use | Images | Selection |
| --- | ---: | --- |
| Training and development | 3,000 | 500 per condition from the train split. A deterministic one-in-five split within each condition gives 2,400 for training and 600 for development. |
| Pilot evaluation | 240 | First 40 per condition from validation. |
| Reserved evaluation | 768 | Next 128 per condition from validation. The recorded pilot IDs are excluded. |

For evaluation the detector takes a 512 px input on CPU. Pedestrian predictions with confidence at least 0.25 are matched in descending confidence order to unmatched person boxes with intersection over union of at least 0.50. Each labeled person can match once. Riders are a separate BDD label. Counts include partially occluded people, small distant boxes, images with no people, and unmatched detections. The three weather groups are sampled equally, so pooled counts describe this study sample.

| Weather | Day recall | Night recall | Day / night median matched-range ratio | Image-bootstrap 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Clear | 35/124 (28.2%) | 18/125 (14.4%) | 1.00 | 0.87–2.66 |
| Rainy | 42/158 (26.6%) | 13/115 (11.3%) | 1.81 | 0.78–2.82 |
| Snowy | 58/199 (29.1%) | 19/119 (16.0%) | 1.14 | 0.79–1.80 |

Night recall was lower in all three weather groups. The range comparison includes matched detections only and its intervals are wide. For clear conditions the estimated matched ranges were 37.3 ft and 37.2 ft even though the detector missed 107 of 125 nighttime pedestrians. The intervals resample whole images independently within each condition, 1,000 times with seed 42. Run `python contrast.py artifacts/validation` to reproduce the intervals. The evaluator also writes recall by nominal ground-truth range band (0–10, 10–20, 20–40, and 40+ metres).

[Reserved image IDs](validation/images.csv) · [Per-condition counts](validation/conditions.csv) · [Distance ratios](validation/range_ratios.csv) · [Recall by distance band](validation/recall_by_range.csv)

## CPU training attempts

The pilot training sample contained 144 official train images, with 114 for fitting and 30 for development. Each experiment used one 512 px epoch with the detection head trainable, then one epoch with layers from index 10 onward unfrozen. Batch size was two. The transfer runs preserved the COCO label indices for eight compatible road classes. Generic BDD traffic signs have no matching generic COCO class. The BDD pedestrian evaluation always uses class 0.

| Model on the 240 pilot images | True positives | False positives | Missed pedestrians |
| --- | ---: | ---: | ---: |
| Pretrained COCO YOLOv8n | 52 | 19 | 179 |
| Initial single-class fine-tune | 0 | 5,470 | 231 |
| COCO-label transfer | 20 | 1 | 211 |
| Same transfer with synthetic rain on part of the fitting set | 18 | 1 | 213 |

The first attempt changed the 80-class model to a one-class head and performed poorly. The next two runs kept the original label layout. Synthetic rain darkened the scene and added seeded streaks to a fixed subset of fitting images. These comparisons use identical pilot validation images and a fixed confidence threshold. Reproduce the initial attempt with commit `8b3e05f`. For the later pilots use `python prepare.py train --per-cell 24`, then `python train.py --output artifacts/transfer` or add `--rain-augment` with a different output directory.

The independent 640 px annotation command was also exercised on BDD image `b29c2372-b53a797c.jpg`. Across the eight road classes it returned 8 boxes at confidence 0.25 and 6 at 0.50. The November progress report used a different street photo. [Annotated BDD frame](annotation/b29c2372-b53a797c.jpg) · [0.25 threshold boxes](annotation/confidence-025.csv) · [0.50 threshold boxes](annotation/confidence-050.csv)

[Pretrained pilot](baseline/conditions.csv) · [Initial attempt](initial-tune/conditions.csv) · [COCO-label transfer](transfer/conditions.csv) · [Rain augmentation](rain/conditions.csv)

## Larger training run

The full run used 2,400 fitting and 600 development images, the COCO-label transfer setup, and ordinary training transforms. It took 410 s for head, 486 s for unfreeze on the sandbox CPU. Both checkpoints in the table were scored with identical settings on the same 768 reserved images.

| Model | True positives | False positives | Missed pedestrians | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pretrained COCO YOLOv8n | 185 | 54 | 655 | 77.4% | 22.0% |
| Fine-tuned YOLOv8n | 187 | 79 | 653 | 70.3% | 22.3% |

[Image assignments](full-training/assignments.csv) · [Fine-tuned condition scores](full-training/conditions.csv) · [Training times](full-training/timing.json) · [Checkpoint digest](full-training/checkpoint.sha256)

## Warning distance and alert timing

With square pixels, an assumed 90° horizontal field of view, and nominal person height 1.70 m, focal length is half the original image width in pixels. Estimated distance in metres is focal length times assumed person height divided by detected box height in pixels. Divide by 13.4112 m/s for estimated travel time at 30 mph (48.3 km/h). A 20% field-of-view change to 72° or 108° changes the distance estimate by approximately +38% or −27%. Occlusion, partial boxes, body height and unknown camera calibration also affect range. This experiment does not measure braking or actual vehicle speed.

In the video demo, a raw alert starts with the first detection. Confirmation requires three consecutive associated detections, with an overlap threshold of 0.30 between frames. The component-wise median box supplies the confirmed range. A gap resets the track. JAAD labels are used only when scoring output against visible, non-fully-occluded ground truth. Matched alerts require overlap of at least 0.50. The timer starts on the first labeled visible frame; an earlier entry into the scene may precede the start of the clip. Missed tracks have empty latency fields.

| JAAD held-out clip | Labeled tracks | First raw alert | First confirmed alert |
| --- | ---: | --- | --- |
| 0001, cloudy daytime, 600 frames | 4 | 3 tracks matched | 2 tracks matched |
| 0127, cloudy nighttime, 360 frames | 1 | 2.90 s after first labeled visibility | 3.03 s after first labeled visibility |

On daytime track `0_1_3b`, confirmation moved the first matched alert from frame 38 to frame 57 (1.27 s to 1.90 s). One other daytime track only received a raw alert. These clips demonstrate temporal behavior. Five labeled tracks are too few to estimate a stable population day/night latency ratio.

[Daytime track measurements](jaad/video_0001.csv) · [Nighttime track measurements](jaad/video_0127.csv) · [Watch the daytime comparison](jaad/daytime-demo.mp4)

## Sources

BDD100K was introduced by Yu et al. and JAAD by Rasouli, Kotseruba, and Tsotsos. The data scripts pin the BDD100K mirror revision and JAAD annotation revision. The model fetcher pins the official YOLOv8n checkpoint and checks its SHA-256 digest. [BDD100K project](https://www.vis.xyz/bdd100k/) · [BDD100K data mirror](https://huggingface.co/datasets/dronefreak/BDD100K/tree/8815413186fa94069e0ea8a384453476d576dda8) · [JAAD](https://data.nvision2.eecs.yorku.ca/JAAD_dataset/) · [Ultralytics model release](https://github.com/ultralytics/assets/releases/tag/v8.3.0)
