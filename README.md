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
5. **Phase recognition.** Sampled frames are sent to Gemini, which returns the surgical phase, the visible instruments and a short summary as JSON. The output is validated against a schema and compared with the Cholec80 phase labels.
6. **Evaluation.** I report segmentation IoU and Dice, phase accuracy, frames per second and latency per frame.

## Status

Nothing is implemented yet. I am starting with data loading and the segmentation model. Results will be added to the table below only once they have been measured.

| Metric | Result |
|---|---|
| Tool segmentation IoU / Dice on CholecSeg8k | not measured yet |
| Phase accuracy on Cholec80 | not measured yet |
| Frames per second | not measured yet |
| Latency per frame | not measured yet |

## Data

Cholec80 contains 80 recordings of laparoscopic gallbladder removal, labelled with seven surgical phases and seven instrument types. It is available from the CAMMA research group on request.

CholecSeg8k is a set of about 8,000 frames taken from Cholec80 with pixel-level masks, which I use for training and testing the segmentation step.

Neither dataset is included in this repository. Please get them from their original sources and follow their licences.

## Limitations

The measurements are estimates. A single camera has no true scale, and the instrument-width reference becomes less accurate when the instrument is tilted or sits at a different depth from the object being measured. The depth model only gives relative depth. The language model's output is checked against labels rather than taken at face value.

This is a learning project. It is not a medical device and must not be used for clinical decisions.

## Built with

Python, PyTorch, Ultralytics YOLOv8, Depth Anything V2, Google Gemini, OpenCV and Gradio.

## References

Twinanda et al. EndoNet: A Deep Architecture for Recognition Tasks on Laparoscopic Videos. IEEE Transactions on Medical Imaging, 2016.

Hong et al. CholecSeg8k: A Semantic Segmentation Dataset for Laparoscopic Cholecystectomy Based on Cholec80. 2020.

Yang et al. Depth Anything V2. 2024.

Ravi et al. SAM 2: Segment Anything in Images and Videos. 2024.
