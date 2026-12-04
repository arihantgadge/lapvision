# LapVision

**AI measurement and safety alerts for laparoscopic surgery video**

> 🚧 **Work in progress.** This README describes the planned pipeline. Code and results are added step by step; the checklist below shows what is done.

![LapVision pipeline in 6 steps](assets/pipeline.png)

## The problem

In laparoscopic (keyhole) surgery the surgeon works through small incisions with a thin camera and long instruments, and watches everything on a **flat 2D monitor**. A flat image has no reliable sense of **size** or **distance**:

- How big is that defect: 2 cm or 4 cm?
- How close is the instrument tip to a blood vessel?

Surgeons have to estimate by eye. LapVision is a student project that explores how computer vision and a vision-language model can turn the live video into **measurements, safety alerts and a plain-language description** of the surgery.

## Pipeline

```mermaid
flowchart LR
    V[Surgery video frame] --> S[1. Tool segmentation<br/>YOLOv8-seg / SAM 2]
    V --> D[2. Relative depth<br/>Depth Anything V2]
    S --> M[3. Pixel to mm<br/>tool width as ruler]
    D --> M
    M --> P[4. Proximity alert<br/>tool tip vs vital structure]
    V --> G[5. VLM: phase, tools, summary<br/>Gemini → JSON]
    S & P & G --> E[6. Evaluation<br/>IoU/Dice · phase acc · FPS · latency]
```

| Step | What it does | How |
|---|---|---|
| 1. Find the tools | Colours every pixel that belongs to a surgical instrument | YOLOv8-seg (or SAM 2) fine-tuned on CholecSeg8k |
| 2. Near vs far | Estimates which parts of the scene are closer to the camera | Depth Anything V2 (relative depth, not metric) |
| 3. Measure in mm | Converts pixels to millimetres | Known instrument shaft width (e.g. 10 mm) as an in-frame scale reference |
| 4. Too-close alert | Warns when the tool tip gets within a threshold (e.g. 5 mm) of a marked structure | Distance from segmented tool tip to the structure, every frame |
| 5. Explain the surgery | Names the surgical phase and visible tools and writes a short summary | Vision-language model (Gemini) with structured JSON output, validated against a schema |
| 6. Prove it works | Reports accuracy and speed | IoU / Dice, phase accuracy vs Cholec80 labels, FPS, ms per frame |

## Progress

- [ ] Data: frame extraction and loaders for Cholec80 and CholecSeg8k
- [ ] Step 1: tool segmentation + IoU / Dice evaluation
- [ ] Step 2: relative depth maps
- [ ] Step 3: pixel-to-mm measurement
- [ ] Step 4: proximity alert overlay
- [ ] Step 5: VLM phase / tool / summary as JSON + phase accuracy
- [ ] Step 6: speed benchmark (FPS, latency) and results table
- [ ] Demo GIF and Gradio demo

## Results

*To be filled in as each step is completed. Only measured numbers will be reported here.*

| Metric | Value |
|---|---|
| Tool segmentation IoU / Dice (CholecSeg8k) | TBD |
| Surgical phase accuracy (Cholec80) | TBD |
| Throughput (FPS) | TBD |
| Latency (ms per frame) | TBD |

## Data

- **Cholec80**: 80 videos of laparoscopic cholecystectomy (gallbladder removal) with labels for 7 surgical phases and 7 instruments. Available from the CAMMA research group on request.
- **CholecSeg8k**: about 8,000 frames from Cholec80 with pixel-level segmentation masks, used to train and evaluate tool segmentation.

Datasets are not redistributed in this repository; see their original licences.

**Cholec80 phases:** Preparation · Calot triangle dissection · Clipping and cutting · Gallbladder dissection · Gallbladder packaging · Cleaning and coagulation · Gallbladder retraction

**Cholec80 instruments:** Grasper · Bipolar · Hook · Scissors · Clipper · Irrigator · Specimen bag

## Tech stack

Python · PyTorch · Ultralytics YOLOv8-seg · Depth Anything V2 · Google Gemini (VLM) · OpenCV · Gradio

## Known limits (by design)

- **Measurements are estimates.** A single 2D camera has no true scale; the instrument-width trick breaks down when the tool is tilted or at a different depth from the measured object.
- **Depth is relative.** Depth Anything V2 tells what is nearer or farther, not the distance in millimetres.
- **The VLM is checked, not trusted.** Its JSON output is validated against a schema and its phase predictions are scored against ground-truth labels.
- **Research and learning project only. Not a medical device and not for clinical use.**

## References

- Twinanda et al., *EndoNet: A Deep Architecture for Recognition Tasks on Laparoscopic Videos*, IEEE TMI 2016 (Cholec80)
- Hong et al., *CholecSeg8k: A Semantic Segmentation Dataset for Laparoscopic Cholecystectomy Based on Cholec80*, 2020
- Yang et al., *Depth Anything V2*, 2024
- Ultralytics YOLOv8; Meta *Segment Anything 2*, 2024
