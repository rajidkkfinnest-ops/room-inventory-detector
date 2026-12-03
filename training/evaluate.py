"""Evaluate a model on the test split and (optionally) append the run to RESULTS.md.

Fine-tuned model, all 9 classes:
    python training/evaluate.py --weights runs/train/yolov8n_e80/weights/best.pt --epochs 80 --record

COCO-pretrained baseline, only on the 6 classes COCO knows:
    python training/evaluate.py --baseline yolov8n.pt --record

To compare fairly, the fine-tuned model is also scored on those same 6 classes
("overlap" row) so the improvement over the baseline can be stated directly.
"""

import argparse
import datetime as dt
import shutil
import tempfile
from pathlib import Path

import yaml
from ultralytics import YOLO

from common import COCO_TO_ROOM, DATA_YAML, RESULTS_MD, ROOM_CLASSES, resolved_data_yaml

OVERLAP = [c for c in ROOM_CLASSES if c in COCO_TO_ROOM.values()]


def load_data_cfg(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text())
    base = (path.parent / cfg["path"]).resolve() if not Path(cfg["path"]).is_absolute() else Path(cfg["path"])
    cfg["path"] = str(base)
    return cfg


def coco_view_of_dataset(cfg: dict, split: str, coco_names: dict[int, str], tmp: Path) -> Path:
    """Copy the split with labels re-numbered to COCO ids so a COCO model can be scored on it."""
    room_to_coco = {ROOM_CLASSES.index(r): next(i for i, n in coco_names.items() if n == c)
                    for c, r in COCO_TO_ROOM.items()}
    src_imgs = Path(cfg["path"]) / cfg[split]
    src_lbls = Path(cfg["path"]) / cfg[split].replace("images", "labels", 1)
    out_imgs, out_lbls = tmp / "images" / split, tmp / "labels" / split
    out_imgs.mkdir(parents=True)
    out_lbls.mkdir(parents=True)
    for img in src_imgs.iterdir():
        (out_imgs / img.name).symlink_to(img.resolve())
        lbl = src_lbls / f"{img.stem}.txt"
        rows = []
        if lbl.is_file():
            for row in lbl.read_text().splitlines():
                p = row.split()
                if p and int(p[0]) in room_to_coco:
                    rows.append(" ".join([str(room_to_coco[int(p[0])]), *p[1:]]))
        (out_lbls / f"{img.stem}.txt").write_text("\n".join(rows))
    data = tmp / "data.yaml"
    data.write_text(yaml.safe_dump({"path": str(tmp), "train": f"images/{split}", "val": f"images/{split}",
                                    split: f"images/{split}",
                                    "names": coco_names}))
    return data


def summarize(metrics, names: dict[int, str], class_ids: list[int]) -> dict:
    box = metrics.box
    per_class = {}
    for k, cid in enumerate(box.ap_class_index):
        if int(cid) in class_ids:
            p, r, ap50, ap = box.class_result(k)
            per_class[names[int(cid)]] = {"precision": p, "recall": r, "map50": ap50, "map50_95": ap}
    mean = lambda key: sum(v[key] for v in per_class.values()) / len(per_class) if per_class else 0.0  # noqa: E731
    return {"map50": mean("map50"), "map50_95": mean("map50_95"), "per_class": per_class}


def to_room_name(name: str) -> str:
    return COCO_TO_ROOM.get(name, name)


def record(label: str, weights: str, epochs: str, split: str, overall: dict, overlap: dict | None):
    lines = [
        f"\n### {label} — {dt.date.today().isoformat()}\n",
        f"- Weights: `{weights}`  \n- Epochs: {epochs}  \n- Split: {split}\n",
        f"- **mAP@0.5: {overall['map50']:.3f}**  \n- **mAP@0.5:0.95: {overall['map50_95']:.3f}**\n",
    ]
    if overlap:
        lines.append(f"- On the 6 COCO-overlap classes: mAP@0.5 {overlap['map50']:.3f}, "
                     f"mAP@0.5:0.95 {overlap['map50_95']:.3f}\n")
    lines.append("\n| Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |\n|---|---:|---:|---:|---:|\n")
    for cls, m in sorted(overall["per_class"].items(), key=lambda kv: ROOM_CLASSES.index(to_room_name(kv[0]))):
        lines.append(f"| {to_room_name(cls)} | {m['precision']:.3f} | {m['recall']:.3f} | "
                     f"{m['map50']:.3f} | {m['map50_95']:.3f} |\n")
    with RESULTS_MD.open("a") as fh:
        fh.writelines(lines)
    print(f"Appended to {RESULTS_MD}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--weights", help="fine-tuned weights (best.pt)")
    g.add_argument("--baseline", help="COCO-pretrained weights, e.g. yolov8n.pt")
    ap.add_argument("--data", type=Path, default=DATA_YAML)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--epochs", default="—", help="for the RESULTS.md entry")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--record", action="store_true", help="append results to RESULTS.md")
    args = ap.parse_args()
    cfg = load_data_cfg(args.data)

    if args.baseline:
        model = YOLO(args.baseline)
        coco_ids = [i for i, n in model.names.items() if n in COCO_TO_ROOM]
        tmp = Path(tempfile.mkdtemp())
        try:
            data = coco_view_of_dataset(cfg, args.split, model.names, tmp)
            m = model.val(data=str(data), split=args.split, imgsz=args.imgsz, classes=coco_ids, plots=False)
            overall = summarize(m, model.names, coco_ids)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        overlap, label, weights = None, f"Baseline (COCO {Path(args.baseline).stem}, 6 classes)", args.baseline
    else:
        model = YOLO(args.weights)
        m = model.val(data=resolved_data_yaml(args.data), split=args.split, imgsz=args.imgsz, plots=False)
        overall = summarize(m, model.names, list(model.names))
        overlap_ids = [i for i, n in model.names.items() if n in OVERLAP]
        overlap = summarize(m, model.names, overlap_ids)
        label, weights = f"Fine-tuned {Path(args.weights).parent.parent.name}", args.weights

    print(f"\nmAP@0.5 {overall['map50']:.3f} | mAP@0.5:0.95 {overall['map50_95']:.3f}")
    if overlap:
        print(f"COCO-overlap classes: mAP@0.5 {overlap['map50']:.3f}")
    if args.record:
        record(label, weights, args.epochs, args.split, overall, overlap)


if __name__ == "__main__":
    main()
