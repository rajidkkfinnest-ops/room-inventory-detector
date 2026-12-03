"""Generates training/kaggle_train.ipynb (edit here, then re-run this script)."""
import json
from pathlib import Path

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})
def code(s): cells.append({"cell_type": "code", "metadata": {"trusted": True}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)})

md("""
# Room Inventory Detector — one-click training on Kaggle (free GPU)

**Settings (right panel):** Accelerator → **GPU T4 x2**, Internet → **On**.
Then **Save Version → Save & Run All (Commit)**. It runs in the background (~4–6 h);
you can close the browser.

When it finishes, open the version's **Output** tab and download:
`best.pt`, `RESULTS.md`, `count_accuracy.txt`, `demo.gif`.

What it does: builds ~8k real photos from Open Images V7 (all 9 classes) → trains
YOLOv8n and YOLOv8s → evaluates both and the COCO baseline on the test split → picks
the winner → checks counting on 20 test photos → makes the demo GIF.
""")
md("## 1. Setup")
code("""
import os, subprocess, torch
REPO = '/tmp/repo'                 # code + dataset (not saved as output)
OUT = '/kaggle/working'            # saved as the notebook's output
MAX_PER_CLASS = 1500               # ~8k images; lower for a quicker run
EPOCHS = 100                       # early stopping usually ends sooner

n_gpu = torch.cuda.device_count()
DEVICE = ','.join(str(i) for i in range(n_gpu)) if n_gpu else 'cpu'
print('GPUs:', n_gpu, DEVICE)
assert n_gpu, 'Turn on a GPU accelerator in Settings'

!git clone -q https://github.com/rajidkkfinnest-ops/room-inventory-detector.git {REPO} 2>/dev/null || git -C {REPO} pull -q
%cd {REPO}
!pip install -q ultralytics "django>=5.1,<6" djangorestframework python-dotenv
""")
md("## 2. Dataset (Open Images V7)")
code("""
!python training/download_openimages.py --max-per-class {MAX_PER_CLASS} --workers 64
!python training/split_dataset.py datasets/raw/*
""")
md("## 3. Train both candidates")
code("""
for model in ['yolov8n', 'yolov8s']:
    !python training/train.py --model {model}.pt --epochs {EPOCHS} --batch 32 --device {DEVICE} --project {OUT}/runs --name {model}
""")
md("## 4. Evaluate on the test split (+ COCO baseline) → RESULTS.md")
code("""
!python training/evaluate.py --baseline yolov8n.pt --record
for model in ['yolov8n', 'yolov8s']:
    !python training/evaluate.py --weights {OUT}/runs/{model}/weights/best.pt --epochs {EPOCHS} --record
""")
code("""
# Pick the winner: YOLOv8s only if clearly more accurate and still fast on CPU.
import time, glob, sys
sys.path.insert(0, 'training')
from ultralytics import YOLO
from common import resolved_data_yaml

data = resolved_data_yaml('training/data.yaml')
imgs = sorted(glob.glob('datasets/room/images/test/*'))[:30]
stats = {}
for model in ['yolov8n', 'yolov8s']:
    w = f'{OUT}/runs/{model}/weights/best.pt'
    m = YOLO(w).val(data=data, split='test', plots=False, verbose=False)
    cpu = YOLO(w)
    cpu.predict(imgs[0], device='cpu', verbose=False)
    t = time.perf_counter()
    for p in imgs:
        cpu.predict(p, device='cpu', verbose=False)
    stats[model] = {'map50': m.box.map50, 'map50_95': m.box.map, 'cpu_ms': (time.perf_counter() - t) / len(imgs) * 1000}
    print(model, {k: round(v, 3) for k, v in stats[model].items()})

n, s = stats['yolov8n'], stats['yolov8s']
WINNER = 'yolov8s' if s['map50'] - n['map50'] >= 0.03 and s['cpu_ms'] < 400 else 'yolov8n'
reason = (f"YOLOv8s mAP@0.5 {s['map50']:.3f} vs YOLOv8n {n['map50']:.3f}; "
          f"CPU {s['cpu_ms']:.0f} ms vs {n['cpu_ms']:.0f} ms (Kaggle CPU)")
print('Winner:', WINNER, '-', reason)
!cp {OUT}/runs/{WINNER}/weights/best.pt {OUT}/best.pt

with open('RESULTS.md', 'a') as fh:
    fh.write(f"\\n### Model choice\\n\\n- **Winner: {WINNER}** — {reason}\\n")
    for k, v in stats.items():
        fh.write(f"- {k}: mAP@0.5 {v['map50']:.3f}, mAP@0.5:0.95 {v['map50_95']:.3f}, {v['cpu_ms']:.0f} ms/image CPU\\n")
""")
md("## 5. Counting accuracy on 20 test photos (target ≥ 80%)")
code("""
os.environ['MODEL_WEIGHTS'] = f'{OUT}/best.pt'
os.environ['DETECTOR_PRELOAD'] = '0'
!python training/labels_to_counts.py datasets/room/images/test -n 20 -o {OUT}/count_test.csv
!python training/count_accuracy.py --images datasets/room/images/test --csv {OUT}/count_test.csv | tee {OUT}/count_accuracy.txt
!cp RESULTS.md {OUT}/RESULTS.md
""")
md("## 6. Demo GIF")
code("""
import csv
rows = list(csv.DictReader(open(f'{OUT}/count_test.csv')))
rows.sort(key=lambda r: -sum(int(v) for k, v in r.items() if k != 'image'))
picks = ' '.join(f'datasets/room/images/test/{r["image"]}' for r in rows[:4])
!python deploy/make_demo_gif.py {picks} -o {OUT}/demo.gif
!ls -lh {OUT}
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}},
      "nbformat": 4, "nbformat_minor": 4}
out = Path(__file__).with_name("kaggle_train.ipynb")
out.write_text(json.dumps(nb, indent=1))
print("wrote", out, len(cells), "cells")
