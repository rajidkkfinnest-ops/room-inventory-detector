"""Merge one or more YOLO-format exports (Roboflow Universe + your own labels)
into datasets/room with a 70/20/10 train/val/test split.

Each source folder must contain images and YOLO .txt labels (any layout that
Roboflow/CVAT/Label Studio exports: images/ + labels/, or train/images, ...)
plus a data.yaml (or classes.txt) naming its classes. Labels are remapped to
our 9 classes; boxes of classes we don't track are dropped.

    python training/split_dataset.py datasets/raw/roboflow datasets/raw/kerala_homes
"""

import argparse
import random
import shutil
from collections import Counter
from pathlib import Path

import yaml

from common import DATASET_DIR, ROOM_CLASSES, images_in, normalize_label


def source_class_names(src: Path) -> list[str]:
    for yml in [src / "data.yaml", *src.glob("*.yaml")]:
        if yml.is_file():
            names = yaml.safe_load(yml.read_text()).get("names")
            if isinstance(names, dict):
                return [names[k] for k in sorted(names)]
            if names:
                return list(names)
    classes_txt = src / "classes.txt"
    if classes_txt.is_file():
        return [line.strip() for line in classes_txt.read_text().splitlines() if line.strip()]
    raise SystemExit(f"{src}: no data.yaml or classes.txt with class names")


def label_for(image: Path) -> Path:
    parts = list(image.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts).with_suffix(".txt")
    return image.with_suffix(".txt")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=DATASET_DIR)
    ap.add_argument("--split", type=float, nargs=3, default=(0.7, 0.2, 0.1), metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    items: list[tuple[Path, list[str]]] = []
    dropped = Counter()
    for src in args.sources:
        names = source_class_names(src)
        remap = {i: normalize_label(n) for i, n in enumerate(names)}
        print(f"{src}: {len(names)} classes -> " + ", ".join(f"{n}->{remap[i] or 'DROP'}" for i, n in enumerate(names)))
        for img in images_in(src):
            lbl = label_for(img)
            lines = []
            if lbl.is_file():
                for row in lbl.read_text().splitlines():
                    parts = row.split()
                    if len(parts) < 5:
                        continue
                    target = remap.get(int(parts[0]))
                    if target is None:
                        dropped[names[int(parts[0])]] += 1
                        continue
                    lines.append(" ".join([str(ROOM_CLASSES.index(target)), *parts[1:5]]))
            items.append((img, lines))

    random.Random(args.seed).shuffle(items)
    n = len(items)
    n_train, n_val = int(n * args.split[0]), int(n * args.split[1])
    splits = {"train": items[:n_train], "val": items[n_train:n_train + n_val], "test": items[n_train + n_val:]}

    if args.out.exists():
        shutil.rmtree(args.out)
    per_class = {s: Counter() for s in splits}
    for split, rows in splits.items():
        (args.out / "images" / split).mkdir(parents=True)
        (args.out / "labels" / split).mkdir(parents=True)
        for idx, (img, lines) in enumerate(rows):
            stem = f"{split}_{idx:05d}"
            shutil.copy2(img, args.out / "images" / split / f"{stem}{img.suffix.lower()}")
            (args.out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            per_class[split].update(ROOM_CLASSES[int(line.split()[0])] for line in lines)

    print(f"\n{n} images -> train {len(splits['train'])} / val {len(splits['val'])} / test {len(splits['test'])}")
    print(f"{'class':<16}{'train':>8}{'val':>8}{'test':>8}{'total':>8}")
    for c in ROOM_CLASSES:
        t = sum(per_class[s][c] for s in splits)
        flag = "  <-- below 100 labels" if t < 100 else ""
        print(f"{c:<16}{per_class['train'][c]:>8}{per_class['val'][c]:>8}{per_class['test'][c]:>8}{t:>8}{flag}")
    if dropped:
        print("Dropped labels:", dict(dropped))


if __name__ == "__main__":
    main()
