"""Deploy the app to a Hugging Face Docker Space (F12, free CPU tier).

    huggingface-cli login            # or: export HF_TOKEN=hf_...  (a token with write access)
    python deploy/push_space.py <hf-username>/room-inventory-detector

Uploads the last git commit (so uncommitted changes and git-ignored files are never
published) plus models/best.pt if it exists, and a Space README with the required
front-matter. Re-run it to redeploy.

Note: on the free tier the Space's disk is temporary — history and uploads are wiped
when the Space restarts. Set the AWS_* secrets on the Space to keep them on S3.
"""

import argparse
import io
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent

SPACE_README = """---
title: Room Inventory Detector
emoji: 🛋️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
short_description: Count the furniture in a room photo with YOLOv8
---

Upload a room photo or a short video and get a furniture inventory
(`chair: 4, sofa: 1, …`) with every detection boxed.

API: `curl -F image=@room.jpg https://{subdomain}.hf.space/api/detect/`

Source code and training results: {github}
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("space", help="<user>/<space-name>")
    ap.add_argument("--github", default="", help="link to the GitHub repo, shown on the Space page")
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()

    if subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip():
        print("Warning: you have uncommitted changes; only the last commit is deployed.\n")

    api = HfApi()
    api.create_repo(args.space, repo_type="space", space_sdk="docker", private=args.private, exist_ok=True)
    for key, value in {"PORT": "7860", "DJANGO_ALLOW_IFRAME": "1", "DJANGO_DEBUG": "0"}.items():
        api.add_space_variable(args.space, key, value)

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        archive = subprocess.run(["git", "archive", "--format=tar", "HEAD"], cwd=ROOT, capture_output=True, check=True)
        with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
            tar.extractall(out, filter="data")

        best = ROOT / "models" / "best.pt"
        if best.is_file():
            shutil.copy2(best, out / "models" / "best.pt")
            print(f"Including fine-tuned weights ({best.stat().st_size / 1e6:.1f} MB)")
        else:
            print("No models/best.pt - the Space will run the COCO baseline")

        subdomain = args.space.lower().replace("/", "-").replace("_", "-")
        (out / "README.md").write_text(SPACE_README.format(subdomain=subdomain, github=args.github or "(add link)"))
        # Keep the GitHub README available in the Space too.
        shutil.copy2(ROOT / "README.md", out / "PROJECT_README.md")

        api.upload_folder(repo_id=args.space, repo_type="space", folder_path=out,
                          commit_message="Deploy from git " + subprocess.run(
                              ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
                          ).stdout.strip())

    print(f"\nDeployed: https://huggingface.co/spaces/{args.space}")
    print(f"App URL:  https://{subdomain}.hf.space  (first build takes ~5-10 min)")


if __name__ == "__main__":
    main()
