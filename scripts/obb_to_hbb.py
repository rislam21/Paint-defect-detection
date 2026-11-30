"""
obb_to_hbb.py
--------------------------------------------------
Convert the Roboflow YOLOv8 OBB dataset (rotated boxes) into a standard YOLO
detection dataset (horizontal boxes). Reads roboflow_obb/, writes roboflow_hbb/.

Run:  python scripts/obb_to_hbb.py
"""

import os
from pathlib import Path
import shutil

# Dataset folder: set the PAINT_DATA_DIR environment variable, or put the data in ./dataset
BASE = Path(os.environ.get("PAINT_DATA_DIR", Path(__file__).resolve().parents[1] / "dataset"))
SRC  = BASE / "roboflow_obb"
OUT  = BASE / "roboflow_hbb"
SPLITS = ["train", "valid", "test"]
IMG_EXT = {".jpg", ".jpeg", ".png"}


def convert_label(line):
    parts = line.split()
    if len(parts) < 9:
        return None
    cls = parts[0]
    coords = list(map(float, parts[1:9]))
    xs, ys = coords[0::2], coords[1::2]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    xc = min(max((x_min + x_max) / 2, 0), 1)
    yc = min(max((y_min + y_max) / 2, 0), 1)
    w = min(max(x_max - x_min, 0), 1)
    h = min(max(y_max - y_min, 0), 1)
    return f"{cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"


def main():
    total_imgs, total_objs = 0, 0
    for split in SPLITS:
        src_img = SRC / split / "images"
        src_lbl = SRC / split / "labels"
        if not src_img.exists():
            print(f"  (skip {split}: no images folder)")
            continue
        out_img = OUT / split / "images"
        out_lbl = OUT / split / "labels"
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)
        for img in src_img.iterdir():
            if img.suffix.lower() not in IMG_EXT:
                continue
            shutil.copy(img, out_img / img.name)
            total_imgs += 1
            lbl = src_lbl / f"{img.stem}.txt"
            new_lines = []
            if lbl.exists():
                for line in lbl.read_text().splitlines():
                    if line.strip():
                        c = convert_label(line)
                        if c:
                            new_lines.append(c)
                            total_objs += 1
            (out_lbl / f"{img.stem}.txt").write_text("\n".join(new_lines))

    (OUT / "data.yaml").write_text(
        "train: train/images\nval: valid/images\ntest: test/images\n\n"
        "names:\n  0: Biofouling\n  1: Corrosion\n  2: Paint-Damage\n  3: Structural-Damage\n"
    )
    print(f"Done. Images: {total_imgs}, objects: {total_objs}")
    print(f"Written to: {OUT}")


if __name__ == "__main__":
    main()
