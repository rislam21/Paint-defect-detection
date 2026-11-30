"""
mask_to_yolo.py  (processes both HiRes and LoRes)
-------------------------------------------------------------------
Convert the MaVeCoDD segmentation masks (raw image + *_label image where defect
pixels are colored and background is black) into YOLO detection labels.

Processes mavecodd/HiRes/(raw,labeled) AND mavecodd/LoRes/(raw,labeled).
All corrosion -> class 0. Writes converted_drydock/ (images/ + labels/).

Run:  python scripts/mask_to_yolo.py
Requires: pip install opencv-python numpy
"""

import cv2
import numpy as np
import os
from pathlib import Path
import shutil

# Dataset folder: set the PAINT_DATA_DIR environment variable, or put the data in ./dataset
BASE = Path(os.environ.get("PAINT_DATA_DIR", Path(__file__).resolve().parents[1] / "dataset"))
MAVE = BASE / "mavecodd"
OUT  = BASE / "converted_drydock"

# (raw_folder, label_folder) pairs to process
SUBSETS = [
    (MAVE / "HiRes" / "raw", MAVE / "HiRes" / "labeled"),
    (MAVE / "LoRes" / "raw", MAVE / "LoRes" / "labeled"),
]

CLASS_ID           = 0       # corrosion
MASK_SUFFIX        = "_label"
MIN_BLOB_AREA_FRAC = 0.0005  # ignore blobs < 0.05% of image area (kills noise / small text)
BLACK_THRESH       = 25      # pixel is "background" if brightest channel <= this
IMG_EXT = {".jpg", ".jpeg", ".png"}


def mask_to_boxes(mask_path):
    mask = cv2.imread(str(mask_path))
    if mask is None:
        return None, None
    h, w = mask.shape[:2]
    fg = (mask.max(axis=2) > BLACK_THRESH).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel, iterations=2)
    n, _, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    boxes = []
    min_area = MIN_BLOB_AREA_FRAC * w * h
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area >= min_area:
            boxes.append((x, y, bw, bh))
    return boxes, (w, h)


def to_yolo(box, img_w, img_h):
    x, y, bw, bh = box
    return (f"{CLASS_ID} {(x+bw/2)/img_w:.6f} {(y+bh/2)/img_h:.6f} "
            f"{bw/img_w:.6f} {bh/img_h:.6f}")


def main():
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    (OUT / "labels").mkdir(parents=True, exist_ok=True)
    converted, skipped = 0, 0

    for raw_dir, lab_dir in SUBSETS:
        if not raw_dir.exists():
            print(f"  (skip: {raw_dir} not found)")
            continue
        tag = raw_dir.parent.name  # HiRes / LoRes -> avoids filename clashes
        for raw in sorted(raw_dir.iterdir()):
            if raw.suffix.lower() not in IMG_EXT or MASK_SUFFIX in raw.stem:
                continue
            mask = lab_dir / f"{raw.stem}{MASK_SUFFIX}{raw.suffix}"
            if not mask.exists():
                # some sets name the mask exactly like the raw, in labeled/
                mask = lab_dir / raw.name
            if not mask.exists():
                skipped += 1
                continue
            boxes, dims = mask_to_boxes(mask)
            if boxes is None:
                skipped += 1
                continue
            img_w, img_h = dims
            lines = [to_yolo(b, img_w, img_h) for b in boxes]
            stem = f"{tag}_{raw.stem}"
            (OUT / "labels" / f"{stem}.txt").write_text("\n".join(lines))
            shutil.copy(raw, OUT / "images" / f"{stem}{raw.suffix.lower()}")
            converted += 1

    print(f"Converted: {converted}  Skipped (no mask): {skipped}")
    print(f"Written to: {OUT}")
    print("Tip: run verify_boxes.py to confirm boxes sit on rust, not painted text.")


if __name__ == "__main__":
    main()
