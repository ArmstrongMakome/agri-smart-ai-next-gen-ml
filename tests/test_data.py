import csv
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
from ml.prepare_data import prepare
from ml.evaluate import compute_metrics
from backend.domain import CLASS_IDS


class DataTests(unittest.TestCase):
    def test_preparation_has_no_group_or_exact_image_leakage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "curated"
            entries = []
            for label, class_id in enumerate(CLASS_IDS):
                (source / class_id).mkdir(parents=True)
                for group in range(12):
                    for photo in range(2):
                        relative = f"{class_id}/{group}-{photo}.png"
                        Image.new("RGB", (224, 224), (60+label*30, 90+group*5, 60+photo*20)).save(source/relative)
                        entries.append({"relative_path": relative, "group_id": f"field-{group}"})
            groups = root / "groups.csv"
            with groups.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["relative_path", "group_id"])
                writer.writeheader();writer.writerows(entries)
            report = prepare(source, root / "data", groups)
            self.assertTrue(report["explicit_source_groups_supplied"])
            sets = {}
            for split in ["train", "val", "test"]:
                with (root / "data" / f"{split}.csv").open() as handle:
                    records = list(csv.DictReader(handle))
                sets[split] = {r["group_id"] for r in records}
                self.assertEqual({r["class_id"] for r in records}, set(CLASS_IDS))
                self.assertTrue(all((root / "data" / r["path"]).exists() for r in records))
            self.assertFalse(sets["train"] & sets["test"])
            self.assertFalse(sets["train"] & sets["val"])
            self.assertFalse(sets["val"] & sets["test"])
            with self.assertRaisesRegex(ValueError, "already exists"):
                prepare(source, root / "data", groups)

    def test_perfect_metrics_and_no_abstentions(self):
        metrics = compute_metrics([0,1,2,3], np.eye(4))
        self.assertEqual(metrics["macro_f1"], 1)
        self.assertEqual(metrics["confusion_matrix"], np.eye(4, dtype=int).tolist())
        self.assertEqual(metrics["abstention"]["coverage"], 1)

    def test_accuracy_does_not_hide_uncertain_predictions(self):
        metrics = compute_metrics([0,1,2,3], [[.4,.2,.2,.2],[.2,.4,.2,.2],[.2,.2,.4,.2],[.2,.2,.2,.4]])
        self.assertEqual(metrics["accuracy"], 1)
        self.assertEqual(metrics["abstention"]["coverage"], 0)
        self.assertIsNone(metrics["abstention"]["accepted_accuracy"])

    def test_bad_probabilities_rejected(self):
        with self.assertRaises(ValueError):
            compute_metrics([0], [[2,-1,0,0]])


if __name__ == "__main__":
    unittest.main()
