"""Build a large, real furniture dataset from Google's Open Images V7 (CC BY 4.0).

Open Images has human-drawn boxes for all 9 of our classes, including the ones
COCO lacks (wardrobe, washing machine, ceiling fan). This script picks images
that contain our classes, preferring indoor scenes with several classes at once,
downloads them (resized to <= 1024 px) and writes YOLO labels to
datasets/raw/openimages/, ready for split_dataset.py.

    # Quick test (25 MB of annotations, a few hundred images):
    python training/download_openimages.py --splits validation --max-per-class 50

    # Full dataset for training (~2.3 GB of annotations, ~8k images, ~1.5 GB):
    python training/download_openimages.py --max-per-class 1500

Images with "group of" boxes (one box around many chairs) or drawings/depictions
of our classes are skipped, because they would teach the model wrong counts.
"""

import argparse
import csv
import io
import random
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from common import ROOM_CLASSES, ROOT

ANNOTATION_URLS = {
    "train": "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv",
    "validation": "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv",
    "test": "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv",
}
IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg"

# Open Images label id -> our class. Kitchen "Cupboard"/"Cabinetry" are left out on
# purpose (see docs/LABELING_GUIDE.md: wardrobes only, not kitchen cabinets).
OI_TO_ROOM = {
    "/m/01mzpv": "chair",            # Chair
    "/m/02crq1": "sofa",             # Couch
    "/m/03m3pdh": "sofa",            # Sofa bed
    "/m/026qbn5": "sofa",            # Studio couch
    "/m/03ssj5": "bed",              # Bed
    "/m/04bcr3": "table",            # Table
    "/m/078n6m": "table",            # Coffee table
    "/m/0h8n5zk": "table",           # Kitchen & dining room table
    "/m/01y9k5": "table",            # Desk
    "/m/07c52": "tv",                # Television
    "/m/02vkqh8": "wardrobe",        # Wardrobe
    "/m/0d4w1": "wardrobe",          # Closet
    "/m/040b_t": "refrigerator",     # Refrigerator
    "/m/0174k2": "washing_machine",  # Washing machine
    "/m/03ldnb": "fan",              # Ceiling fan
    "/m/02x984l": "fan",             # Mechanical fan
}

CACHE = ROOT / "datasets" / "openimages_cache"
OUT = ROOT / "datasets" / "raw" / "openimages"


def fetch(url: str, dest: Path, retries: int = 3) -> Path:
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, tmp.open("wb") as fh:
                total = int(r.headers.get("Content-Length") or 0)
                done, last = 0, 0.0
                while chunk := r.read(1 << 20):
                    fh.write(chunk)
                    done += len(chunk)
                    if total > 50e6 and time.time() - last > 2:
                        print(f"\r  {dest.name}: {done / 1e6:,.0f} / {total / 1e6:,.0f} MB", end="", flush=True)
                        last = time.time()
            tmp.rename(dest)
            if total > 50e6:
                print()
            return dest
        except OSError as exc:
            if attempt == retries - 1:
                raise
            print(f"  retry {url}: {exc}")
            time.sleep(2 * (attempt + 1))
    return dest


def read_boxes(csv_path: Path, split: str, images: dict):
    """images[(split, id)] = {"boxes": [(cls, cx, cy, w, h)], "bad": bool}"""
    with csv_path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            cls = OI_TO_ROOM.get(row["LabelName"])
            if cls is None:
                continue
            key = (split, row["ImageID"])
            img = images.setdefault(key, {"boxes": [], "bad": False})
            if row["IsGroupOf"] == "1" or row["IsDepiction"] == "1":
                img["bad"] = True
                continue
            x1, x2, y1, y2 = (float(row[k]) for k in ("XMin", "XMax", "YMin", "YMax"))
            img["boxes"].append((cls, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))


def select(images: dict, max_per_class: int, seed: int) -> list:
    """Greedy pick, rarest class first, preferring images with many distinct classes."""
    rng = random.Random(seed)
    usable = {k: v for k, v in images.items() if not v["bad"] and v["boxes"]}
    by_class = defaultdict(list)
    for key, img in usable.items():
        img["classes"] = {b[0] for b in img["boxes"]}
        for c in img["classes"]:
            by_class[c].append(key)

    chosen, per_class = set(), Counter()
    for cls in sorted(ROOM_CLASSES, key=lambda c: len(by_class[c])):
        candidates = by_class[cls]
        rng.shuffle(candidates)
        candidates.sort(key=lambda k: len(usable[k]["classes"]), reverse=True)
        for key in candidates:
            if per_class[cls] >= max_per_class:
                break
            if key in chosen:
                continue
            chosen.add(key)
            per_class.update(usable[key]["classes"])
    return sorted(chosen)


def download_image(split: str, image_id: str, max_side: int) -> bool:
    from PIL import Image, ImageOps

    dest = OUT / "images" / f"{image_id}.jpg"
    if dest.is_file():
        return True
    for attempt in range(3):
        try:
            with urllib.request.urlopen(IMAGE_URL.format(split=split, image_id=image_id), timeout=30) as r:
                data = r.read()
            with Image.open(io.BytesIO(data)) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((max_side, max_side))
                im.save(dest, "JPEG", quality=90)
            return True
        except Exception:  # noqa: BLE001 - network or decode error, retry then give up
            time.sleep(1 + attempt)
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=["train", "validation", "test"], choices=list(ANNOTATION_URLS))
    ap.add_argument("--max-per-class", type=int, default=1500, help="stop adding images for a class after this many")
    ap.add_argument("--max-side", type=int, default=1024, help="resize longest side (px)")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    images: dict = {}
    for split in args.splits:
        url = ANNOTATION_URLS[split]
        print(f"Annotations ({split}): {url}")
        path = fetch(url, CACHE / Path(url).name)
        read_boxes(path, split, images)

    available = Counter(b[0] for v in images.values() if not v["bad"] for b in v["boxes"])
    chosen = select(images, args.max_per_class, args.seed)
    if not chosen:
        sys.exit("No images selected")

    (OUT / "images").mkdir(parents=True, exist_ok=True)
    (OUT / "labels").mkdir(parents=True, exist_ok=True)
    print(f"\nDownloading {len(chosen)} images to {OUT} ...")
    ok_ids, failed = [], 0
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(download_image, s, i, args.max_side): (s, i) for s, i in chosen}
        for n, fut in enumerate(as_completed(futures), 1):
            if fut.result():
                ok_ids.append(futures[fut])
            else:
                failed += 1
            if n % 200 == 0 or n == len(futures):
                print(f"\r  {n}/{len(futures)} (failed {failed})", end="", flush=True)
    print()

    boxes_out, images_out = Counter(), Counter()
    for split, image_id in ok_ids:
        img = images[(split, image_id)]
        lines = [f"{ROOM_CLASSES.index(c)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for c, cx, cy, w, h in img["boxes"]]
        (OUT / "labels" / f"{image_id}.txt").write_text("\n".join(lines) + "\n")
        boxes_out.update(b[0] for b in img["boxes"])
        images_out.update(img["classes"])

    (OUT / "data.yaml").write_text("names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(ROOM_CLASSES)))
    (OUT / "LICENSE.txt").write_text(
        "Images and annotations: Open Images V7 (https://storage.googleapis.com/openimages/web/index.html).\n"
        "Annotations CC BY 4.0 by Google LLC. Images are listed as CC BY 2.0; check each image's licence.\n"
    )

    print(f"\n{'class':<16}{'available boxes':>16}{'images':>9}{'boxes':>9}")
    for c in ROOM_CLASSES:
        warn = "  <-- few; add your own photos" if boxes_out[c] < 300 else ""
        print(f"{c:<16}{available[c]:>16,}{images_out[c]:>9,}{boxes_out[c]:>9,}{warn}")
    print(f"\n{len(ok_ids)} images written ({failed} failed). Next:\n"
          f"  python training/split_dataset.py datasets/raw/*")


if __name__ == "__main__":
    main()
