# Results

Every training run is recorded here (PRD requirement). Append entries with:

```bash
python training/evaluate.py --baseline yolov8n.pt --record
python training/evaluate.py --weights runs/train/<run>/weights/best.pt --epochs 80 --record
```

## Summary

| Model | Epochs | Classes | mAP@0.5 (test) | mAP@0.5:0.95 | mAP@0.5 on COCO-overlap | CPU ms / image |
|---|---:|---:|---:|---:|---:|---:|
| Baseline: COCO YOLOv8n | — | 6 | _tbd_ | _tbd_ | _tbd_ | _tbd_ |
| Fine-tuned YOLOv8n | _tbd_ | 9 | _tbd_ | _tbd_ | _tbd_ | _tbd_ |
| Fine-tuned YOLOv8s | _tbd_ | 9 | _tbd_ | _tbd_ | _tbd_ | _tbd_ |

**Chosen model:** _tbd_ — reason: _tbd_

**Count accuracy** (20 hand-counted test photos, `training/count_accuracy.py`): _tbd_ (target ≥ 80%)

Targets: mAP@0.5 ≥ 0.70 on the test set; a clearly documented improvement over the baseline.

## Runs
