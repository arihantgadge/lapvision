"""Fine-tune a YOLOv8 segmentation model on the converted CholecSeg8k dataset.

    python scripts/train_seg.py --data data/cholecseg8k_yolo/data.yaml

Defaults fit a 4 GB GPU (RTX 3050 laptop). Lower --batch if you run out of memory.
"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--model", default="yolov8n-seg.pt", help="pretrained starting weights")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="0", help="'0' for the first GPU, 'cpu' for CPU")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--name", default="yolov8n_seg")
    ap.add_argument("--project", type=Path, default=Path("runs/seg"), help="where training runs are saved")
    ap.add_argument("--resume", type=Path, help="continue an interrupted run from its weights/last.pt")
    a = ap.parse_args()

    if a.resume:
        model = YOLO(str(a.resume))
        model.train(resume=True)
        print("best weights:", model.trainer.best)
        return

    model = YOLO(a.model)
    # an absolute path stops Ultralytics from nesting the run inside its own runs_dir setting
    model.train(data=str(a.data.resolve()), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
                workers=a.workers, project=str(a.project.resolve()), name=a.name, seed=0, patience=15,
                exist_ok=True)
    print("best weights:", model.trainer.best)


if __name__ == "__main__":
    main()
