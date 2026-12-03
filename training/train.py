"""Fine-tune YOLOv8 on the room dataset.

    python training/train.py --model yolov8n.pt --epochs 80
    python training/train.py --model yolov8s.pt --epochs 80

On Colab, point --project at Google Drive so checkpoints survive a timeout,
and resume with --resume path/to/last.pt.
"""

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

from common import DATA_YAML, ROOT, resolved_data_yaml


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="yolov8n.pt", help="yolov8n.pt (fast) or yolov8s.pt (accurate)")
    ap.add_argument("--data", default=str(DATA_YAML))
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patience", type=int, default=20, help="early-stop after N epochs without improvement")
    ap.add_argument("--project", default=str(ROOT / "runs" / "train"))
    ap.add_argument("--name", default=None)
    ap.add_argument("--device", default=None, help="0 for GPU, cpu for CPU")
    ap.add_argument("--resume", default=None, help="path to last.pt to resume an interrupted run")
    ap.add_argument("--export-best", action="store_true", help="copy best.pt to models/best.pt when done")
    args = ap.parse_args()

    if args.resume:
        results = YOLO(args.resume).train(resume=True)
    else:
        name = args.name or f"{Path(args.model).stem}_e{args.epochs}"
        results = YOLO(args.model).train(
            data=resolved_data_yaml(args.data),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            patience=args.patience,
            project=args.project,
            name=name,
            device=args.device,
            # Augmentation helps the rarer classes (PRD risk: too little data).
            hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, fliplr=0.5, mosaic=1.0, mixup=0.1,
            save_period=5,  # extra checkpoints -> safer on Colab
        )

    best = Path(results.save_dir) / "weights" / "best.pt"
    print(f"\nBest weights: {best}")
    print(f"Evaluate with: python training/evaluate.py --weights {best} --record")
    if args.export_best:
        dest = ROOT / "models" / "best.pt"
        shutil.copy2(best, dest)
        print(f"Copied to {dest} (the API will use it on next start)")


if __name__ == "__main__":
    main()
