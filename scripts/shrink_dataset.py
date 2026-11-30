"""
shrink_dataset.py
-----------------
Make a lightweight copy of merged_dataset with all images resized so the longest
side is at most 640 px. YOLO trains at 640 anyway, and labels are normalized so
they remain valid. Produces merged_dataset_small/ which zips to a fraction of the
original size — fast to upload to Google Drive.

Run:  python scripts/shrink_dataset.py
Requires: pip install pillow   (you already have numpy/opencv, pillow is light)
"""

import os
from pathlib import Path
from PIL import Image
import shutil

# Dataset folder: set the PAINT_DATA_DIR environment variable, or put the data in ./dataset
BASE = Path(os.environ.get("PAINT_DATA_DIR", Path(__file__).resolve().parents[1] / "dataset"))
SRC  = BASE / "merged_dataset"
OUT  = BASE / "merged_dataset_small"
MAXSIDE = 640
IMG_EXT = {".jpg", ".jpeg", ".png"}

count = 0
for split in ["train", "valid", "test"]:
    (OUT / split / "images").mkdir(parents=True, exist_ok=True)
    (OUT / split / "labels").mkdir(parents=True, exist_ok=True)
    # copy labels unchanged
    src_lbl = SRC / split / "labels"
    if src_lbl.exists():
        for lbl in src_lbl.glob("*.txt"):
            shutil.copy(lbl, OUT / split / "labels" / lbl.name)
    # resize images
    src_img = SRC / split / "images"
    if src_img.exists():
        for img_path in src_img.iterdir():
            if img_path.suffix.lower() not in IMG_EXT:
                continue
            try:
                im = Image.open(img_path).convert("RGB")
                w, h = im.size
                scale = MAXSIDE / max(w, h)
                if scale < 1:
                    im = im.resize((int(w*scale), int(h*scale)), Image.LANCZOS)
                # always save as jpg quality 85 to shrink further
                out_name = img_path.stem + ".jpg"
                im.save(OUT / split / "images" / out_name, "JPEG", quality=85)
                count += 1
            except Exception as e:
                print("skip", img_path.name, e)

# copy data.yaml
if (SRC / "data.yaml").exists():
    shutil.copy(SRC / "data.yaml", OUT / "data.yaml")

print(f"Resized {count} images -> {OUT}")
print("Now zip merged_dataset_small (NOT merged_dataset) and upload that.")
