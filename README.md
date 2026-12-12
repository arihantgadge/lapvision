# LapVision

Measurement and safety alerts for laparoscopic surgery video, using computer vision and a vision-language model.

This project is in progress. The README describes what I am building, and I will update it with code and results as each part is finished.

![LapVision in six steps](assets/pipeline.png)

## Why

In laparoscopic surgery the surgeon operates through small incisions and watches a camera feed on a flat monitor. That image gives no reliable sense of size or depth, so questions like how large a defect is, or how close an instrument is to a blood vessel, are answered by eye.

LapVision tries to answer those questions from the video itself. It finds the instruments in each frame, estimates which parts of the scene are near or far, converts pixels to millimetres, warns when an instrument gets too close to a marked structure, and uses a vision-language model to describe which phase of the operation is happening.

## How it works

1. **Tool segmentation.** A YOLOv8 segmentation model, fine-tuned on CholecSeg8k, marks every pixel that belongs to an instrument. I may compare it with SAM 2.
2. **Depth.** Depth Anything V2 produces a relative depth map for each frame. It shows what is closer to the camera, not actual distances.
3. **Measurement.** Instrument shafts have a known width, typically 5 or 10 mm. Measuring the shaft in pixels gives a scale, which is then used to estimate other distances in the same frame.
4. **Proximity alert.** For a structure marked in the frame, the distance from the instrument tip is computed every frame, and an alert is shown when it falls below a set threshold.
5. **Phase recognition.** Sampled frames are sent to Gemini, which returns the surgical phase, the visible instruments and a short summary as JSON. The output is validated against a schema, the instruments are checked against the CholecSeg8k masks, and the phase can be scored against the Cholec80 phase labels when those are available.
6. **Evaluation.** I report segmentation IoU and Dice, phase accuracy, frames per second and latency per frame.

## Status

All six steps are implemented and measured on held-out surgeries. Phase accuracy is not scored yet, because the Cholec80 phase labels have to be requested from the dataset owners. Only measured results go here.

![The pipeline running on consecutive frames of a test clip](assets/demo.gif)

*The pipeline on a test clip (every third frame), values computed per frame with no smoothing. Top: instruments, the marked hepatic vein and the tip distance. Bottom: relative depth. The phase is Gemini's answer for the whole clip.*

![Hook tip 12.8 mm from the hepatic vein, with the depth map](assets/example_analysis.jpg)

*A test frame the model never saw. Orange: instruments found by the model. Purple: the hepatic vein. The hook tip is estimated at 12.8 mm from it, using the hook's 5 mm shaft (47 px wide here) as the scale. Right: relative depth, brighter is nearer. Frame from CholecSeg8k (CC BY-NC-SA 4.0).*

## Results

**Tool segmentation.** YOLOv8n-seg fine-tuned on 11 surgeries, tested on 3 different surgeries (1,200 frames). Scored pixel by pixel against the original CholecSeg8k masks.

| Instrument | IoU | Dice |
|---|---|---|
| Any instrument | 0.813 | 0.897 |
| L-hook | 0.681 | 0.810 |
| Grasper | 0.605 | 0.754 |

Finding instruments is reliable; telling the grasper from the hook is the weaker part, which is why the per-class scores are lower than the combined one. The model was trained for 37 epochs on a 4 GB laptop GPU and the checkpoint with the best validation score (epoch 33) is used.

**Depth, scale and proximity** on 300 test frames, using the model's own instrument masks:

| Check | Result |
|---|---|
| Instrument estimated nearer than the tissue around it | 70% of 267 frames |
| Frames where a usable instrument scale was found | 230 of 300 |
| Grasper and hook scale estimates when both tips are at a similar depth | median 1.94x apart (26 frames) |
| Same check using the true instrument masks | median 1.37x apart (40 frames) |
| Frames with a marked vital structure and a measured tip distance | 51 |

There is no millimetre ground truth in CholecSeg8k, so measurement accuracy cannot be scored directly. The scale check is the closest available test: both instruments have 5 mm shafts, so at a similar depth their scales should agree. With perfect masks they are typically within about 30 percent of each other; with the model's masks the gap is larger, because small errors at the instrument edges change the measured width. These distances should be read as rough estimates, not measurements.

**Phase recognition.** Gemini 3.5 Flash-Lite was asked about all 101 CholecSeg8k clips, three frames each.

| Check | Result |
|---|---|
| Answers that were valid JSON with an allowed phase and instruments | 101 of 101 |
| Grasper reported, checked against the masks: precision / recall | 1.00 / 0.88 |
| Hook reported, checked against the masks: precision / recall | 0.71 / 0.97 |
| Median time per call | 3.6 s |

The instrument answers are mostly right, though the model often reports a hook that is not there. The phase answers are not scored, because the Cholec80 phase labels have not been obtained yet, and they look doubtful: 61 of 101 clips were called Preparation, which is unlikely for clips taken from across whole operations. Phase should be treated as unverified until it is scored.

**Speed** on an RTX 3050 Laptop GPU (4 GB), 200 test frames at 854x480, median per frame:

| Step | Time |
|---|---|
| Tool segmentation (YOLOv8n-seg) | 22 ms |
| Depth (Depth Anything V2 Small, half precision) | 72 ms |
| Measurement and proximity | 26 ms |
| Total | 120 ms, about 8 frames per second |

The first version ran at 3.8 frames per second. Running the depth model in half precision (depth maps changed by 0.05 percent on average) and computing the outline of the scope view from its contour instead of from every pixel brought it to 8.3. Depth is still the slowest step. Phase recognition is not included: it runs once per clip through an API, and takes about 6 seconds per call.

## Data

Cholec80 contains 80 recordings of laparoscopic gallbladder removal, labelled with seven surgical phases and seven instrument types. It is available from the CAMMA research group on request.

CholecSeg8k is a set of about 8,000 frames taken from Cholec80 with pixel-level masks, which I use for training and testing the segmentation step.

Neither dataset is included in this repository. Please get them from their original sources and follow their licences.

## Running it

Set up the environment (Python 3.10 or newer, NVIDIA GPU recommended):

```
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Download CholecSeg8k (from Kaggle, or the copy on Hugging Face at `minwoosun/CholecSeg8k`) and unzip it into `data/raw`, so that `data/raw/CholecSeg8k` contains `video01`, `video09` and so on. Then:

```
python scripts/prepare_cholecseg8k.py --src data/raw/CholecSeg8k --out data/cholecseg8k_yolo
python scripts/train_seg.py --data data/cholecseg8k_yolo/data.yaml
python scripts/eval_seg.py --weights runs/seg/yolov8n_seg/weights/best.pt --data-dir data/cholecseg8k_yolo
python scripts/analyze_frames.py --data-dir data/cholecseg8k_yolo --weights runs/seg/yolov8n_seg/weights/best.pt
```

The last command runs steps 2 to 4 on test frames and saves annotated images (instrument, marked structure, tip distance in mm, depth map) to `results/analysis`. Leave out `--weights` to use the true instrument masks instead of the model.

Phase recognition needs a Gemini API key from Google AI Studio. Put it in a file called `.env` in the repository root as `GEMINI_API_KEY=...`; the file is in `.gitignore`. Answers are cached in `results/phase`, so a second run only calls the API for clips not done yet.

```
python scripts/eval_phase.py --seg-root data/raw/CholecSeg8k --model gemini-3.5-flash-lite
python scripts/benchmark.py --data-dir data/cholecseg8k_yolo --weights runs/seg/yolov8n_seg/weights/best.pt
python scripts/make_demo.py --clip data/raw/CholecSeg8k/video12/video12_15750 --weights runs/seg/yolov8n_seg/weights/best.pt
```

With the Cholec80 phase labels, add `--phase-dir path/to/phase_annotations` to the first command to score phase accuracy.

The data is split by video, not by frame. CholecSeg8k frames come from 17 surgeries and frames from the same surgery look almost identical, so a random frame split would leak test images into training and inflate the score. Three videos are held out for validation and three for testing.

The evaluation compares predictions with the original pixel masks, not with the polygon labels used for training, and reports IoU and Dice per instrument class and for all instruments together.

How the measurement works:

* The scope image is round with a black surround. That surround is ignored when the depth map is scaled, otherwise it would count as the nearest thing in the frame.
* The shaft width is measured across the instrument at many points along it. The shaft looks wider where it is closer to the camera, so a straight line is fitted to width along the shaft and read off where the jaws begin, which is roughly the depth of the tissue at the tip.
* Instruments enter through the edge of the round view. The end farther from that edge is taken as the tip.
* An instrument lying along the edge of the view is not used as a ruler, because only part of its width is visible.
* The marked structure is the hepatic vein or cystic duct, taken from the dataset labels to stand in for a structure the surgeon would mark. The alert fires when a tip is within 5 mm.

Run the tests with `python -m pytest tests`.

## Limitations

The measurements are estimates. A single camera has no true scale, and the instrument-width reference becomes less accurate when the instrument is tilted or sits at a different depth from the object being measured. The CholecSeg8k labels are not perfect: in some frames part of an instrument is left unlabelled, so a correct prediction there counts against the model. The depth model only gives relative depth. The language model's output is checked against labels rather than taken at face value.

This is a learning project. It is not a medical device and must not be used for clinical decisions.

## Built with

Python, PyTorch, Ultralytics YOLOv8, Depth Anything V2, Google Gemini and OpenCV.

## References

Twinanda et al. EndoNet: A Deep Architecture for Recognition Tasks on Laparoscopic Videos. IEEE Transactions on Medical Imaging, 2016.

Hong et al. CholecSeg8k: A Semantic Segmentation Dataset for Laparoscopic Cholecystectomy Based on Cholec80. 2020.

Yang et al. Depth Anything V2. 2024.

Ravi et al. SAM 2: Segment Anything in Images and Videos. 2024.
