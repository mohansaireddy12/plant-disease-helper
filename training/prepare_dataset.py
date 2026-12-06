"""Validate a labeled image folder, remove exact duplicates, and create split CSVs.

Expected input: dataset/images/<class_id>/<image file>
The class_id must match an entry in data/classes.json.
"""
import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0.1 <= args.validation_fraction <= 0.4:
        parser.error("--validation-fraction must be between 0.1 and 0.4")
    known = {entry["class_id"] for entry in json.loads((ROOT / "data/classes.json").read_text(encoding="utf-8"))}
    image_root = ROOT / "dataset/images"
    groups = defaultdict(list)
    hashes = set()
    skipped = 0
    for folder in sorted(p for p in image_root.iterdir() if p.is_dir()):
        if folder.name not in known:
            print(f"Ignoring unknown class folder: {folder.name}")
            continue
        for path in sorted(folder.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
                continue
            try:
                with Image.open(path) as image:
                    image.verify()
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if digest in hashes:
                    skipped += 1
                    continue
                hashes.add(digest)
                groups[folder.name].append(path.relative_to(ROOT / "dataset").as_posix())
            except (UnidentifiedImageError, OSError):
                skipped += 1
    randomizer = random.Random(args.seed)
    train_rows, val_rows = [], []
    issues = []
    for label, paths in sorted(groups.items()):
        randomizer.shuffle(paths)
        if len(paths) < 3:
            issues.append(f"{label}: {len(paths)} usable images; at least 3 are needed for a train/validation split")
            continue
        val_count = max(1, round(len(paths) * args.validation_fraction))
        val_rows.extend((p, label) for p in paths[:val_count])
        train_rows.extend((p, label) for p in paths[val_count:])
    if not train_rows or not val_rows or issues:
        print("Dataset preparation needs attention:")
        for issue in issues:
            print(f"- {issue}")
        if not groups:
            print(f"- No usable labeled images found under {image_root}")
        raise SystemExit(1)
    out = ROOT / "dataset/index"
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train.csv", train_rows), ("validation.csv", val_rows)):
        with (out / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["path", "class_id"])
            writer.writerows(rows)
    print(f"Prepared {len(train_rows)} training and {len(val_rows)} validation images; skipped {skipped} invalid or duplicate files.")
    print(f"Classes represented: {len(groups)}. CSV files: {out}")


if __name__ == "__main__":
    main()
