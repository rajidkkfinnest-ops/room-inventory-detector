"""Helpers shared by the training scripts."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from detector.classes import COCO_TO_ROOM, ROOM_CLASSES, normalize_label  # noqa: E402,F401

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DATA_YAML = ROOT / "training" / "data.yaml"
DATASET_DIR = ROOT / "datasets" / "room"
RESULTS_MD = ROOT / "RESULTS.md"


def images_in(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
