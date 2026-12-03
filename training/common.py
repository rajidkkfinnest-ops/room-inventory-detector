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


def resolved_data_yaml(data_yaml: str | Path) -> str:
    """Return a copy of data.yaml whose `path` is absolute.

    Ultralytics resolves a relative `path` against its own `datasets_dir` setting,
    not the yaml's folder, so a relative path breaks on other machines (e.g. Colab).
    """
    import yaml

    src = Path(data_yaml).resolve()
    cfg = yaml.safe_load(src.read_text())
    base = Path(cfg.get("path", "."))
    cfg["path"] = str(base if base.is_absolute() else (src.parent / base).resolve())
    out = ROOT / "runs" / "data_resolved.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return str(out)
