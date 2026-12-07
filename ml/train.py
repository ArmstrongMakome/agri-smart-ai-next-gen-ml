"""Train MobileNetV2, select on validation loss, evaluate the test split once.

python -m ml.train --data data --output models --epochs 8 --fine-tune-epochs 5
Requires requirements-ml.txt. Downloads ImageNet weights on first use.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from backend.domain import CLASS_IDS, PREPROCESSING, prepare_image
from ml.evaluate import compute_metrics


def read_manifest(data: Path, split: str):
    with (data / f"{split}.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or {r["class_id"] for r in rows} != set(CLASS_IDS):
        raise ValueError(f"{split} must contain all four supported classes.")
    for row in rows:
        if CLASS_IDS[int(row["label"])] != row["class_id"]:
            raise ValueError("Manifest class order is inconsistent.")
        path = (data / row["path"]).resolve()
        if data.resolve() not in path.parents or not path.is_file():
            raise ValueError("Manifest paths must reference files inside the prepared data directory.")
    return rows


def build_dataset(data, rows, training, batch_size, seed):
    paths = [str((data / r["path"]).resolve()) for r in rows]
    labels = [int(r["label"]) for r in rows]
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        dataset = dataset.shuffle(len(rows), seed=seed, reshuffle_each_iteration=True)

    def read(path, label):
        def decode(value):
            raw_path = value.item() if hasattr(value, "item") else value
            return prepare_image(Path(raw_path.decode()).read_bytes()).pixels
        image = tf.numpy_function(decode, [path], tf.float32)
        image.set_shape((224, 224, 3))
        return image, label
    return dataset.map(read, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE)


def train(args):
    if args.epochs < 1 or args.fine_tune_epochs < 0 or args.batch_size < 1:
        raise ValueError("Use positive epochs/batch size and non-negative fine-tune epochs.")
    if args.output.exists():
        raise ValueError("Choose a fresh output directory so existing model/evaluation artifacts are preserved.")
    tf.keras.utils.set_random_seed(args.seed)
    tf.config.experimental.enable_op_determinism()
    splits = {key: read_manifest(args.data, key) for key in ["train", "val", "test"]}
    for left, right in [("train", "val"), ("train", "test"), ("val", "test")]:
        for key in ["group_id", "sha256_pixels"]:
            if {r[key] for r in splits[left]} & {r[key] for r in splits[right]}:
                raise ValueError(f"{key} leakage between {left} and {right}.")
    datasets = {key: build_dataset(args.data, rows, key == "train", args.batch_size, args.seed) for key, rows in splits.items()}
    base = tf.keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights="imagenet")
    base.trainable = False
    inputs = tf.keras.Input(shape=(224, 224, 3), name="rgb_pixels_0_255")
    augmentation = tf.keras.Sequential([tf.keras.layers.RandomFlip("horizontal", seed=args.seed),
                                      tf.keras.layers.RandomRotation(.06, seed=args.seed+1),
                                      tf.keras.layers.RandomZoom(.1, seed=args.seed+2)], name="training_augmentation")
    x = augmentation(inputs)
    x = tf.keras.layers.Rescaling(1/127.5, offset=-1, name="mobilenet_preprocessing")(x)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(.25, seed=args.seed)(x)
    outputs = tf.keras.layers.Dense(4, activation="softmax", name="four_maize_classes")(x)
    model = tf.keras.Model(inputs, outputs, name="agri_smart_mobilenet_v2")
    counts = np.bincount([int(r["label"]) for r in splits["train"]], minlength=4)
    weights = {i: len(splits["train"]) / (4 * int(n)) for i, n in enumerate(counts)}
    def fit(epochs, learning_rate):
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        history = model.fit(datasets["train"], validation_data=datasets["val"], epochs=epochs,
                            class_weight=weights, callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)])
        return {k: [float(v) for v in values] for k, values in history.history.items()}
    args.output.mkdir(parents=True)
    head_history = fit(args.epochs, 1e-3)
    best_loss = float(model.evaluate(datasets["val"], verbose=0)[0])
    model.save(args.output / "maize.keras")
    fine_history, chosen_stage = {}, "frozen_base"
    if args.fine_tune_epochs:
        base.trainable = True
        for layer in base.layers[:-30]:
            layer.trainable = False
        for layer in base.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
        fine_history = fit(args.fine_tune_epochs, 1e-5)
        fine_loss = float(model.evaluate(datasets["val"], verbose=0)[0])
        if fine_loss < best_loss:
            model.save(args.output / "maize.keras")
            best_loss, chosen_stage = fine_loss, "fine_tuned"
    best = tf.keras.models.load_model(args.output / "maize.keras", compile=False, safe_mode=True)
    # Test images are never passed to fit or to checkpoint/threshold selection.
    probs = best.predict(datasets["test"], verbose=0)
    labels = [int(r["label"]) for r in splits["test"]]
    metrics = compute_metrics(labels, probs)
    checksum = hashlib.sha256((args.output / "maize.keras").read_bytes()).hexdigest()
    metadata = {"model_version": f"mobilenetv2-{checksum[:12]}", "classes": CLASS_IDS, "preprocessing": PREPROCESSING,
                "created_at": datetime.now(timezone.utc).isoformat(), "seed": args.seed, "selected_stage": chosen_stage,
                "validation_loss": best_loss, "artifact_sha256": checksum, "input_size": [224, 224, 3],
                "split_manifest_sha256": {k: hashlib.sha256((args.data / f"{k}.csv").read_bytes()).hexdigest() for k in splits},
                "evaluation_file": "metrics.json", "field_validated": False}
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (args.output / "history.json").write_text(json.dumps({"head": head_history, "fine_tune": fine_history}, indent=2))
    with (args.output / "test_predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "true_class", "predicted_class", *CLASS_IDS])
        for row, score in zip(splits["test"], probs):
            writer.writerow([row["path"], row["class_id"], CLASS_IDS[int(score.argmax())], *map(float, score)])
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("models"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--fine-tune-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    train(parser.parse_args())
