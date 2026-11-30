"""
merge_datasets.py
-------------------------------------
Merge the three datasets into ONE unified YOLO detection dataset (7 honest
classes), remapping each source's class IDs, splitting train/valid/test,
writing data.yaml, and printing per-class counts for Table 1.

UNIFIED CLASSES:
  0 corrosion   1 paint_damage   2 structural_damage   3 biofouling
  4 inclusion   5 pinhole        6 scratch

Run LAST (after obb_to_hbb.py and mask_to_yolo.py):
  python scripts/merge_datasets.py
"""

import os
from pathlib import Path
import shutil, random

random.seed(42)

# Dataset folder: set the PAINT_DATA_DIR environment variable, or put the data in ./dataset
BASE = Path(os.environ.get("PAINT_DATA_DIR", Path(__file__).resolve().parents[1] / "dataset"))
ROBOFLOW = BASE / "roboflow_hbb"          # from obb_to_hbb.py
MAVECODD = BASE / "converted_drydock"     # from mask_to_yolo.py
COATING  = BASE / "coating"               # already YOLO
OUT      = BASE / "merged_dataset"

SPLIT = (0.7, 0.2, 0.1)
IMG_EXT = {".jpg", ".jpeg", ".png"}

UNIFIED = ["corrosion", "paint_damage", "structural_damage",
           "biofouling", "inclusion", "pinhole", "scratch"]

REMAP = {
    "roboflow": {0: 3, 1: 0, 2: 1, 3: 2},   # Biofouling,Corrosion,Paint-Damage,Structural-Damage
    "mavecodd": {0: 0},                       # corrosion
    "coating":  {0: 4, 1: 5, 2: 6},           # inclusion,pinhole,scratch
}


def collect(src, mapping, name):
    pairs = []

    def handle(img_dir, lbl_dir):
        if not img_dir.exists():
            return
        for img in img_dir.iterdir():
            if img.suffix.lower() not in IMG_EXT:
                continue
            lbl = lbl_dir / f"{img.stem}.txt"
            lines = []
            if lbl.exists():
                for ln in lbl.read_text().splitlines():
                    if not ln.strip():
                        continue
                    parts = ln.split()
                    old = int(float(parts[0]))
                    if old not in mapping:
                        continue
                    parts[0] = str(mapping[old])
                    lines.append(" ".join(parts))
            pairs.append((img, lines))

    found = False
    for split in ["train", "valid", "val", "test"]:
        if (src / split / "images").exists():
            found = True
            handle(src / split / "images", src / split / "labels")
    if not found:
        handle(src / "images", src / "labels")
    print(f"  {name}: {len(pairs)} images")
    return pairs


def main():
    pairs = []
    pairs += collect(ROBOFLOW, REMAP["roboflow"], "roboflow")
    pairs += collect(MAVECODD, REMAP["mavecodd"], "mavecodd")
    pairs += collect(COATING,  REMAP["coating"],  "coating")

    random.shuffle(pairs)
    n = len(pairs)
    n_tr = int(SPLIT[0]*n); n_va = int(SPLIT[1]*n)
    buckets = {"train": pairs[:n_tr], "valid": pairs[n_tr:n_tr+n_va], "test": pairs[n_tr+n_va:]}

    img_count = {c: 0 for c in range(len(UNIFIED))}
    inst_count = {c: 0 for c in range(len(UNIFIED))}

    for split, items in buckets.items():
        idir = OUT / split / "images"; ldir = OUT / split / "labels"
        idir.mkdir(parents=True, exist_ok=True); ldir.mkdir(parents=True, exist_ok=True)
        for i, (img, lines) in enumerate(items):
            stem = f"{split}_{i:06d}"
            shutil.copy(img, idir / f"{stem}{img.suffix.lower()}")
            (ldir / f"{stem}.txt").write_text("\n".join(lines))
            seen = set()
            for ln in lines:
                c = int(ln.split()[0]); inst_count[c] += 1; seen.add(c)
            for c in seen:
                img_count[c] += 1

    names_block = "\n".join(f"  {i}: {nm}" for i, nm in enumerate(UNIFIED))
    (OUT / "data.yaml").write_text(
        "train: train/images\nval: valid/images\ntest: test/images\n\n"
        f"nc: {len(UNIFIED)}\nnames:\n{names_block}\n"
    )

    print(f"\nMerged -> {OUT}")
    print(f"Total images: {n}  (train {len(buckets['train'])}, "
          f"valid {len(buckets['valid'])}, test {len(buckets['test'])})")
    print("\n=== TABLE 1 NUMBERS ===")
    print(f"{'Class':<20}{'Images':<10}{'Instances':<10}")
    for c, nm in enumerate(UNIFIED):
        print(f"{nm:<20}{img_count[c]:<10}{inst_count[c]:<10}")


if __name__ == "__main__":
    main()
