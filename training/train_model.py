"""Train a MobileNetV2 transfer-learning classifier from prepared CSV splits."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
IMAGE_SIZE = 224
BATCH_SIZE = 32


def read_split(path: Path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise SystemExit(f"No images listed in {path}. Run prepare_dataset.py first.")
    return rows


def make_dataset(rows, class_to_index, training):
    paths = [str(ROOT / "dataset" / row["path"]) for row in rows]
    labels = [class_to_index[row["class_id"]] for row in rows]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    def load_image(path, label):
        raw = tf.io.read_file(path)
        image = tf.io.decode_image(raw, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
        image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
        return image, tf.one_hot(label, len(class_to_index))

    ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.shuffle(min(len(rows), 2048), seed=42, reshuffle_each_iteration=True)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--weights", choices=("imagenet", "none"), default="imagenet", help="Use ImageNet initialization (may download weights on first run) or train from scratch.")
    args = parser.parse_args()
    train_rows = read_split(ROOT / "dataset/index/train.csv")
    val_rows = read_split(ROOT / "dataset/index/validation.csv")
    class_names = sorted({row["class_id"] for row in train_rows})
    missing = sorted({row["class_id"] for row in val_rows} - set(class_names))
    if missing:
        raise SystemExit(f"Validation labels are absent from training data: {missing}")
    if len(class_names) < 2:
        raise SystemExit("At least two disease/health categories are needed to train a classifier.")
    class_to_index = {name: index for index, name in enumerate(class_names)}
    counts = Counter(row["class_id"] for row in train_rows)
    print("Training images per class:", dict(counts))

    train_ds = make_dataset(train_rows, class_to_index, training=True)
    val_ds = make_dataset(val_rows, class_to_index, training=False)
    inputs = tf.keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3), name="leaf_image")
    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomZoom(0.12),
    ], name="augmentation")
    x = augmentation(inputs)
    feature_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3), include_top=False,
        weights=None if args.weights == "none" else "imagenet",
    )
    # Give the nested feature extractor a stable name for the Grad-CAM route.
    backbone = tf.keras.Model(feature_model.input, feature_model.output, name="mobilenetv2_backbone")
    backbone.trainable = False
    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(len(class_names), activation="softmax", name="class_probabilities")(x)
    model = tf.keras.Model(inputs, outputs, name="plant_disease_helper")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss="categorical_crossentropy", metrics=["accuracy"])
    model_dir = ROOT / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    def make_callbacks():
        return [
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2, factor=0.3, min_lr=1e-6),
            tf.keras.callbacks.ModelCheckpoint(model_dir / "plant_disease.keras", monitor="val_loss", save_best_only=True),
        ]

    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=make_callbacks())

    # Fine-tune the last backbone layers at a low learning rate.
    backbone.trainable = True
    for layer in backbone.layers[:-30]:
        layer.trainable = False
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5), loss="categorical_crossentropy", metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=max(1, min(5, args.epochs // 3)), callbacks=make_callbacks())
    model.save(model_dir / "plant_disease.keras")
    (model_dir / "class_names.json").write_text(json.dumps(class_names, indent=2), encoding="utf-8")
    print(f"Saved model and labels in {model_dir}")


if __name__ == "__main__":
    main()
