# Room Inventory Detector

Upload a photo (or a short video) of a room and get back a furniture inventory —
`chair: 4, sofa: 1, tv: 1` — plus the image with every detection boxed and labelled.

Built with a fine-tuned **YOLOv8** model, a **Django REST** API and a small web demo.
It is a computer-vision portfolio project covering the whole loop: data labeling,
training, evaluation against a baseline, and serving.

**Detected classes (9):** chair, sofa, bed, table, tv, wardrobe, refrigerator, washing_machine, fan

> Until fine-tuned weights are placed at `models/best.pt`, the app runs on the
> COCO-pretrained `yolov8n.pt` and maps its labels onto ours (chair, couch→sofa,
> bed, dining table→table, tv, refrigerator). Wardrobe, washing machine and fan
> need the fine-tuned model.

## Quick start (≈ 10 minutes)

Requires Python 3.11+.

```bash
git clone https://github.com/rajidkkfinnest-ops/room-inventory-detector.git && cd room-inventory-detector
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # CPU PyTorch; ~1 GB download
cp .env.example .env
python manage.py migrate
python manage.py runserver
```

Open http://127.0.0.1:8000, drop in a room photo. The first start downloads
`yolov8n.pt` (6 MB) if no fine-tuned model is present.

Run the tests:

```bash
python manage.py test detector
```

### Docker

```bash
docker build -t room-inventory .
docker run -p 8000:8000 -v "$PWD/models:/app/models" room-inventory
```

## API

| Method | Endpoint | Input | Returns |
|---|---|---|---|
| POST | `/api/detect/` | `image` (multipart, JPG/PNG ≤ 10 MB) | detection result |
| POST | `/api/detect-video/` | `video` (multipart, ≤ 30 s) | per-class **max** count in any one frame |
| GET | `/api/history/` | `?limit=&offset=` | past inspections |
| GET | `/api/history/<id>/` | — | one inspection in full |
| GET | `/api/health/` | — | which model is loaded |

```bash
curl -F image=@living_room.jpg http://127.0.0.1:8000/api/detect/
```

```json
{
  "id": 12,
  "image_url": "https://<bucket>.s3.amazonaws.com/uploads/3f2a….jpg",
  "annotated_url": "https://<bucket>.s3.amazonaws.com/results/9c1e….jpg",
  "counts": {"chair": 4, "sofa": 1, "table": 1, "tv": 1},
  "detections": [{"class": "chair", "confidence": 0.91, "box": [120, 340, 260, 520]}],
  "inference_ms": 85,
  "model": "best.pt"
}
```

`box` is `[x1, y1, x2, y2]` in pixels. Only detections with confidence ≥ 0.4 are returned.
If nothing is found, `counts` is `{}` and a `message` field explains why.
Errors return HTTP 400 with `{"error": "..."}` (not an image, over 10 MB, video too long, …).

Video: one frame per second is analysed; `counts` is the highest number of each item
seen in a single frame (no cross-frame tracking), and the annotated image is the frame
with the most detections.

## Storage

By default uploads and annotated images go to `./media` and results to SQLite.
Set `AWS_STORAGE_BUCKET_NAME`, `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` in `.env`
to store images on S3 instead. Keys live only in `.env`, which is git-ignored.

## Training your own model

**Easiest — Kaggle (free 2× T4 GPU, runs in the background):**

1. Sign in at [kaggle.com](https://www.kaggle.com) and verify your phone number (needed for GPU + internet).
2. **Create → New Notebook → File → Import Notebook →** paste
   `https://github.com/rajidkkfinnest-ops/room-inventory-detector/blob/main/training/kaggle_train.ipynb`
3. Right panel: **Accelerator → GPU T4 x2**, **Internet → On**.
4. **Save Version → Save & Run All (Commit)**. Close the browser; it takes about 4–6 h.
5. Open the finished version → **Output** → download `best.pt`, `RESULTS.md`,
   `count_accuracy.txt`, `demo.gif`. Put `best.pt` in `models/`, replace `RESULTS.md`,
   and save `demo.gif` as `docs/demo.gif`.

The Kaggle notebook builds ~8k Open Images photos, trains YOLOv8n and YOLOv8s, evaluates
both against the COCO baseline, picks the winner, checks count accuracy on 20 test photos
and makes the demo GIF — all in one run.

**Alternative — Google Colab:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rajidkkfinnest-ops/room-inventory-detector/blob/main/training/colab_train.ipynb)
open [training/colab_train.ipynb](training/colab_train.ipynb) (T4 GPU) and **Run all**. It builds the dataset, trains YOLOv8n and YOLOv8s, evaluates them and saves everything to
Google Drive, resuming automatically after a disconnect. A GPU is needed; CPU training
on thousands of images takes days.

**Data sources** (merged and re-split 70/20/10 by `split_dataset.py`):

| Source | What | Script |
|---|---|---|
| [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) (CC BY 4.0) | ~8k real photos with human-drawn boxes for **all 9 classes** | `download_openimages.py` |
| Your own photos | 150–200 labelled Kerala-home photos — fixes the Western-home bias | label per [docs/LABELING_GUIDE.md](docs/LABELING_GUIDE.md) |
| Roboflow Universe (optional) | extra furniture datasets | `download_roboflow.py` |

Locally (`pip install -r requirements-train.txt`):

1. Download Open Images (≈ 2.3 GB of annotations + ≈ 1.5 GB of images at 1500 per class):
   ```bash
   python training/download_openimages.py --max-per-class 1500
   ```
2. Add your own labelled photos at `datasets/raw/kerala_homes/` (YOLOv8 export), and optionally Roboflow data:
   ```bash
   python training/download_roboflow.py <workspace>/<project>/<version>
   ```
3. Merge sources, remap class names onto ours, split 70/20/10 and check label counts per class:
   ```bash
   python training/split_dataset.py datasets/raw/*
   ```
4. Train both candidates (on Colab: `--device 0 --project /content/drive/MyDrive/runs`):
   ```bash
   python training/train.py --model yolov8n.pt --epochs 80
   python training/train.py --model yolov8s.pt --epochs 80
   ```
   Interrupted? `python training/train.py --resume <run>/weights/last.pt`
5. Evaluate on the test split and record everything in [RESULTS.md](RESULTS.md):
   ```bash
   python training/evaluate.py --baseline yolov8n.pt --record
   python training/evaluate.py --weights runs/train/yolov8n_e80/weights/best.pt --epochs 80 --record
   ```
6. Check counting accuracy against 20 hand-counted photos (CSV format:
   [training/counts_template.csv](training/counts_template.csv)):
   ```bash
   python training/count_accuracy.py --images datasets/count_test --csv datasets/count_test/counts.csv
   ```
7. Copy the winner to `models/best.pt` and restart the server.

## Live demo (Hugging Face Spaces)

Free CPU Space, built from the Dockerfile:

```bash
pip install -r requirements-train.txt
huggingface-cli login                       # token with write access
python deploy/push_space.py <hf-user>/room-inventory-detector --github https://github.com/rajidkkfinnest-ops/room-inventory-detector
```

It deploys the last git commit plus `models/best.pt` (if present). Free Spaces have a
temporary disk, so history resets on restart unless you add the `AWS_*` secrets.

## Demo GIF

```bash
python deploy/make_demo_gif.py photos/living.jpg photos/bedroom.jpg -o docs/demo.gif
```

Then add `![demo](docs/demo.gif)` near the top of this README.

## Project layout

```
config/                 Django settings & URLs
detector/
  api.py                REST endpoints
  classes.py            the 9 classes + label mapping (COCO, dataset aliases)
  services/inference.py YOLO wrapper, loaded once per process
  services/drawing.py   boxes + labels on the image
  services/video.py     1 fps sampling, per-class max count
  validators.py         file type / size / content checks
  models.py             Inspection (history)
  templates/, static/   demo pages
  tests.py              API tests (fake model, no weights needed)
training/               Open Images + Roboflow download, dataset split, train, evaluate,
                        count accuracy, Kaggle + Colab notebooks
deploy/                 Hugging Face Spaces deploy, demo GIF maker
docs/LABELING_GUIDE.md
RESULTS.md              every training run
```

## Configuration (`.env`)

| Variable | Default | |
|---|---|---|
| `MODEL_WEIGHTS` | `models/best.pt` | fine-tuned weights; falls back to the baseline if missing |
| `CONFIDENCE_THRESHOLD` | `0.4` | minimum detection confidence |
| `AWS_STORAGE_BUCKET_NAME` | — | enables S3 storage |
| `DJANGO_DEBUG` | `1` | set `0` in production |
| `MAX_VIDEO_MB` | `100` | video upload limit |

## Out of scope (v1)

Room volume / real object size, AR/LiDAR/3D, user accounts, mobile app,
and de-duplicating the same item across video frames.
