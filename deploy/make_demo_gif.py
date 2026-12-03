"""Make the README demo GIF: each photo is shown plain, then with boxes and the inventory list.

    python deploy/make_demo_gif.py photos/living.jpg photos/bedroom.jpg -o docs/demo.gif
"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
os.environ.setdefault("DETECTOR_PRELOAD", "0")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=ROOT / "docs" / "demo.gif")
    ap.add_argument("--width", type=int, default=720, help="width of the photo part")
    args = ap.parse_args()

    import django

    django.setup()
    import cv2
    from PIL import Image, ImageDraw, ImageFont

    from detector.services.drawing import draw_detections
    from detector.services.inference import get_detector

    detector = get_detector()
    panel_w = 240
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 20)
        bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 22)
    except OSError:
        font = bold = ImageFont.load_default()

    def frame(bgr, counts, show_counts):
        h = int(bgr.shape[0] * args.width / bgr.shape[1])
        photo = Image.fromarray(cv2.cvtColor(cv2.resize(bgr, (args.width, h)), cv2.COLOR_BGR2RGB))
        canvas = Image.new("RGB", (args.width + panel_w, h), (24, 27, 33))
        canvas.paste(photo, (0, 0))
        d = ImageDraw.Draw(canvas)
        x = args.width + 20
        d.text((x, 20), "Inventory", font=bold, fill=(255, 255, 255))
        if not show_counts:
            d.text((x, 60), "detecting…", font=font, fill=(150, 160, 175))
        else:
            y = 60
            for cls, n in counts.items():
                d.text((x, y), cls.replace("_", " "), font=font, fill=(220, 225, 232))
                d.text((args.width + panel_w - 40, y), str(n), font=font, fill=(255, 255, 255))
                y += 32
            if not counts:
                d.text((x, y), "nothing found", font=font, fill=(150, 160, 175))
        return canvas

    frames, durations = [], []
    for path in args.images:
        bgr = cv2.imread(str(path))
        if bgr is None:
            sys.exit(f"Cannot read {path}")
        res = detector.detect(bgr)
        frames += [frame(bgr, {}, False), frame(draw_detections(bgr, res.detections), res.counts, True)]
        durations += [1200, 3000]
        print(f"{path.name}: {res.counts}")

    # GIFs need one size; pad every frame to the tallest.
    H = max(f.height for f in frames)
    frames = [f if f.height == H else _pad(f, H) for f in frames]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    print(f"Saved {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


def _pad(img, height):
    from PIL import Image

    out = Image.new("RGB", (img.width, height), (24, 27, 33))
    out.paste(img, (0, (height - img.height) // 2))
    return out


if __name__ == "__main__":
    main()
