"""
verify_boxes.py
-----------------------------------
Draw the YOLO boxes from mask_to_yolo.py back onto the raw images so you can
visually confirm boxes land on corrosion, not painted text / fittings.

Run after mask_to_yolo.py:  python scripts/verify_boxes.py
Output: converted_drydock/preview/   (open the images and check)
Requires: pip install opencv-python
"""

import cv2
import os
from pathlib import Path

# Dataset folder: set the PAINT_DATA_DIR environment variable, or put the data in ./dataset
BASE = Path(os.environ.get("PAINT_DATA_DIR", Path(__file__).resolve().parents[1] / "dataset"))
OUT  = BASE / "converted_drydock"
IMG_DIR, LBL_DIR = OUT / "images", OUT / "labels"
PREV = OUT / "preview"
N_PREVIEW = 25

PREV.mkdir(parents=True, exist_ok=True)
imgs = sorted(IMG_DIR.glob("*"))[:N_PREVIEW]
for img_path in imgs:
    img = cv2.imread(str(img_path))
    if img is None:
        continue
    h, w = img.shape[:2]
    lbl = LBL_DIR / f"{img_path.stem}.txt"
    if lbl.exists():
        for line in lbl.read_text().splitlines():
            if not line.strip():
                continue
            _, xc, yc, bw, bh = map(float, line.split())
            x1, y1 = int((xc-bw/2)*w), int((yc-bh/2)*h)
            x2, y2 = int((xc+bw/2)*w), int((yc+bh/2)*h)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 3)
    cv2.imwrite(str(PREV / img_path.name), img)

print(f"Wrote {len(imgs)} previews to {PREV}")
print("Check boxes are on rust/corrosion. If on painted text/numbers,")
print("raise MIN_BLOB_AREA_FRAC in mask_to_yolo.py and rerun.")
