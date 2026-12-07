"""Curate four labelled folders into reproducible, group-disjoint splits.

python -m ml.prepare_data --input curated --output data --groups groups.csv
groups.csv has relative_path,group_id; use a shared source/plant/field-visit ID.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageOps
from sklearn.model_selection import GroupShuffleSplit

from backend.domain import CLASS_IDS, prepare_image


def choose_split(rows, fraction, seed):
    """Choose a balanced group split without ever splitting a related-image group."""
    labels = np.array([r["label"] for r in rows])
    groups = np.array([r["group_id"] for r in rows])
    counts = np.bincount(labels, minlength=4)
    best, best_loss = None, float("inf")
    splitter = GroupShuffleSplit(n_splits=200, test_size=fraction, random_state=seed)
    for keep, hold in splitter.split(np.zeros(len(rows)), labels, groups):
        held = np.bincount(labels[hold], minlength=4)
        kept = np.bincount(labels[keep], minlength=4)
        if np.any(held == 0) or np.any(kept == 0):
            continue
        loss = float(np.mean(np.abs(held / counts - fraction)))
        if loss < best_loss:
            best, best_loss = (keep, hold), loss
    if best is None:
        raise ValueError("Could not create a split containing every class. Add more independent groups per class.")
    return best


def prepare(input_dir: Path, output_dir: Path, groups_file: Path | None = None, seed=42):
    input_dir, output_dir = input_dir.resolve(), output_dir.resolve()
    if output_dir.exists():
        raise ValueError("Output directory already exists; choose a fresh path to avoid changing a held-out split.")
    if input_dir == output_dir or input_dir in output_dir.parents:
        raise ValueError("Keep output outside the source image directory.")
    mapping = {}
    if groups_file:
        with groups_file.open(newline="") as handle:
            reader = csv.DictReader(handle)
            if not {"relative_path", "group_id"}.issubset(reader.fieldnames or []):
                raise ValueError("groups.csv requires relative_path and group_id columns.")
            for row in reader:
                key, group = row["relative_path"].strip(), row["group_id"].strip()
                if not key or not group or key in mapping:
                    raise ValueError("Group mappings must have unique paths and non-empty group IDs.")
                mapping[key] = group
    rows, fingerprints, duplicates = [], {}, 0
    for label, class_id in enumerate(CLASS_IDS):
        folder = input_dir / class_id
        if not folder.is_dir():
            raise ValueError(f"Missing class folder: {folder}")
        files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
        for path in files:
            relative = path.relative_to(input_dir).as_posix()
            if groups_file and relative not in mapping:
                raise ValueError(f"Missing group mapping for {relative}")
            checked = prepare_image(path.read_bytes())
            if not checked.quality_ok:
                raise ValueError(f"Image needs manual review: {relative}: {checked.quality_reason}")
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
            if digest in fingerprints:
                if fingerprints[digest] != class_id:
                    raise ValueError(f"An identical image has conflicting labels: {relative}")
                duplicates += 1
                continue
            fingerprints[digest] = class_id
            rows.append({"source": str(path), "relative_source": relative, "label": label,
                         "class_id": class_id, "sha256_pixels": digest,
                         "group_id": mapping.get(relative, digest)})
        count = sum(r["label"] == label for r in rows)
        if count < 10:
            raise ValueError(f"{class_id} has only {count} unique usable images; provide at least 10 for a technical smoke run, and substantially more for meaningful evaluation.")
    trainval, test = choose_split(rows, .15, seed)
    remaining = [rows[i] for i in trainval]
    train, val = choose_split(remaining, .15 / .85, seed + 1)
    split_rows = {"train": [remaining[i] for i in train], "val": [remaining[i] for i in val], "test": [rows[i] for i in test]}
    group_sets = {k: {r["group_id"] for r in v} for k, v in split_rows.items()}
    assert not (group_sets["train"] & group_sets["val"] or group_sets["train"] & group_sets["test"] or group_sets["val"] & group_sets["test"])
    output_dir.mkdir(parents=True)
    fields = ["path", "label", "class_id", "group_id", "sha256_pixels", "relative_source"]
    for split, records in split_rows.items():
        with (output_dir / f"{split}.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for record in records:
                source = Path(record["source"])
                dest = Path("images") / record["class_id"] / (record["sha256_pixels"] + source.suffix.lower())
                (output_dir / dest).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, output_dir / dest)
                writer.writerow({**{k: record[k] for k in fields if k != "path"}, "path": dest.as_posix()})
    report = {"seed": seed, "classes": CLASS_IDS, "exact_pixel_duplicates_removed": duplicates,
              "explicit_source_groups_supplied": groups_file is not None,
              "counts": {k: {c: sum(r["class_id"] == c for r in records) for c in CLASS_IDS} for k, records in split_rows.items()},
              "limitation": "Pixel hashes remove exact duplicates only. Review near-duplicates manually and supply shared plant/source/visit group IDs to prevent leakage."}
    (output_dir / "data_report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--groups", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(prepare(args.input, args.output, args.groups, args.seed), indent=2))
