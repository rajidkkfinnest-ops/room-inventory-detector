"""Counting accuracy against hand counts (success metric: >= 80% on 20 test photos).

Make a CSV with one row per photo and one column per class you counted:

    image,chair,sofa,bed,table,tv,wardrobe,refrigerator,washing_machine,fan
    room01.jpg,4,1,0,1,1,0,0,0,1

Then:
    python training/count_accuracy.py --images datasets/count_test --csv datasets/count_test/counts.csv
"""

import argparse
import csv
import os
import sys
from pathlib import Path

from common import ROOT, ROOM_CLASSES

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--weights", help="override MODEL_WEIGHTS")
    args = ap.parse_args()
    if args.weights:
        os.environ["MODEL_WEIGHTS"] = args.weights

    import django

    django.setup()
    import cv2

    from detector.services.inference import get_detector

    detector = get_detector()
    rows = list(csv.DictReader(args.csv.open()))
    exact_images = cells_ok = cells = 0
    abs_err = 0
    print(f"{'image':<24}{'expected':<40}{'predicted'}")
    for row in rows:
        img = cv2.imread(str(args.images / row["image"]))
        if img is None:
            print(f"skip {row['image']}: cannot read")
            continue
        predicted = detector.detect(img).counts
        # Classes missing from the CSV count as 0, so false positives are penalised.
        expected = {c: int(row.get(c) or 0) for c in ROOM_CLASSES}
        ok = all(predicted.get(c, 0) == n for c, n in expected.items())
        exact_images += ok
        for c, n in expected.items():
            cells += 1
            cells_ok += predicted.get(c, 0) == n
            abs_err += abs(predicted.get(c, 0) - n)
        exp_s = ", ".join(f"{c}:{n}" for c, n in expected.items() if n)
        pred_s = ", ".join(f"{c}:{n}" for c, n in predicted.items())
        print(f"{row['image']:<24}{exp_s:<40}{pred_s}  {'OK' if ok else 'X'}")

    n = len(rows)
    print(f"\nModel: {detector.model_name} ({detector.mode})")
    print(f"Per-class count accuracy: {cells_ok}/{cells} = {cells_ok / max(cells, 1):.1%}   (target >= 80%)")
    print(f"Photos fully correct:     {exact_images}/{n} = {exact_images / max(n, 1):.1%}")
    print(f"Mean absolute error per class per photo: {abs_err / max(cells, 1):.2f}")


if __name__ == "__main__":
    main()
