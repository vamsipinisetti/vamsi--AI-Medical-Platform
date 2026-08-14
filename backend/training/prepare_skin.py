"""Prepare HAM10000 as a 7-class skin lesion dataset."""

import csv
import shutil
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from app.config import DATASETS_DIR

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

RAW_DIR = DATASETS_DIR / "ham10000"
OUT_DIR = DATASETS_DIR / "skin"


def find_image(image_id: str):
    for folder in RAW_DIR.glob("HAM10000_images_part_*"):
        candidate = folder / f"{image_id}.jpg"
        if candidate.exists():
            return candidate
    return None


def main():
    metadata = RAW_DIR / "HAM10000_metadata.csv"

    if not metadata.exists():
        raise SystemExit(f"Missing {metadata}")

    for label in CLASSES:
        class_dir = OUT_DIR / label
        class_dir.mkdir(parents=True, exist_ok=True)

    copied = {label: 0 for label in CLASSES}
    skipped = 0

    with metadata.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            dx = row["dx"].strip().lower()

            if dx not in CLASSES:
                skipped += 1
                continue

            source = find_image(row["image_id"])

            if source is None:
                skipped += 1
                continue

            shutil.copy2(source, OUT_DIR / dx / source.name)
            copied[dx] += 1

    print("Copied images:")
    for label in CLASSES:
        print(f"{label}: {copied[label]}")

    print(f"Skipped: {skipped}")


if __name__ == "__main__":
    main()