"""Download one or more Roboflow Universe datasets in YOLOv8 format into datasets/raw/.

Find datasets at https://universe.roboflow.com (search "furniture", "indoor objects",
"ceiling fan", "washing machine", "wardrobe"). On a dataset page, the URL looks like
    https://universe.roboflow.com/<workspace>/<project>/dataset/<version>
Pass that as workspace/project/version:

    export ROBOFLOW_API_KEY=...        # or put it in .env
    python training/download_roboflow.py some-ws/furniture-detection/3 other-ws/ceiling-fans/1

Then merge everything (plus your own labelled photos) with split_dataset.py.
Check each dataset's licence before using it.
"""

import argparse
import os
import sys

from dotenv import load_dotenv

from common import ROOT

RAW_DIR = ROOT / "datasets" / "raw"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+", help="workspace/project/version")
    ap.add_argument("--format", default="yolov8")
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    key = os.getenv("ROBOFLOW_API_KEY")
    if not key:
        sys.exit("Set ROBOFLOW_API_KEY in .env or the environment (https://app.roboflow.com/settings/api).")

    from roboflow import Roboflow

    rf = Roboflow(api_key=key)
    for spec in args.datasets:
        try:
            ws, project, version = spec.strip("/").split("/")
        except ValueError:
            sys.exit(f"Bad dataset spec {spec!r}; expected workspace/project/version")
        dest = RAW_DIR / f"{ws}__{project}__v{version}"
        print(f"Downloading {spec} -> {dest}")
        rf.workspace(ws).project(project).version(int(version)).download(args.format, location=str(dest))

    print("\nNext: python training/split_dataset.py " + " ".join(
        str((RAW_DIR / "__".join([*s.strip("/").split("/")[:2], "v" + s.strip("/").split("/")[2]])).relative_to(ROOT))
        for s in args.datasets
    ) + " datasets/raw/kerala_homes")


if __name__ == "__main__":
    main()
