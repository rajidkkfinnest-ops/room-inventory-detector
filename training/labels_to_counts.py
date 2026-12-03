"""Make a counts CSV (for count_accuracy.py) from human-drawn YOLO labels.

Each box in a label file was drawn by a person, so counting boxes per class gives a
hand count. Useful to check counting on the test split before you have hand-counted
your own photos:

    python training/labels_to_counts.py datasets/room/images/test -n 20 -o datasets/count_test.csv
    python training/count_accuracy.py --images datasets/room/images/test --csv datasets/count_test.csv
"""

import argparse
import csv
import random
from collections import Counter
from pathlib import Path

from common import ROOM_CLASSES, images_in


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", type=Path, help="e.g. datasets/room/images/test")
    ap.add_argument("-n", type=int, default=20, help="how many photos to sample")
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--min-items", type=int, default=2, help="prefer photos with at least this many boxes")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    labels_dir = Path(str(args.images).replace("images", "labels", 1))
    rows = []
    for img in images_in(args.images):
        lbl = labels_dir / f"{img.stem}.txt"
        lines = [line for line in lbl.read_text().splitlines() if line.strip()] if lbl.is_file() else []
        counts = Counter(ROOM_CLASSES[int(line.split()[0])] for line in lines)
        rows.append((img.name, counts))

    rng = random.Random(args.seed)
    rng.shuffle(rows)
    rows.sort(key=lambda r: sum(r[1].values()) < args.min_items)  # room-like photos first, order kept
    picked = sorted(rows[: args.n])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", *ROOM_CLASSES])
        for name, counts in picked:
            w.writerow([name, *(counts.get(c, 0) for c in ROOM_CLASSES)])
    print(f"Wrote {len(picked)} rows to {args.out}")


if __name__ == "__main__":
    main()
