#!/usr/bin/env python3
"""Train a country flag classifier with MobileNetV2 warm-up + light fine-tuning.

Stage 1: Extract frozen MobileNetV2 GAP embeddings once with @tf.function and
         train a label-smoothed classification head with class weights.
Stage 2: Unfreeze the top N non-BatchNorm layers of MobileNetV2 and lightly
         fine-tune end-to-end at a low learning rate (default 1e-4) to sharpen
         fine shade/emblem distinctions (e.g. Chad/Romania, Netherlands/Luxembourg,
         Mali/Senegal).
Outputs: flag_model.keras, labels.json, ood_prototypes.npz, training_history.png
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Hard/confused classes that receive higher loss weight during training.
DEFAULT_HARD_CLASSES = {
    "Northern_Ireland",
    "Scotland",
    "England",
    "Wales",
    "Netherlands",
    "Luxembourg",
    "Caribbean_Netherlands",  # Bonaire
    "Macau",                  # Macao
    "French_Southern_and_Antarctic_Lands",
    "Pitcairn_Islands",
    "Georgia",
    "Gabon",
    "Gambia",
    "Ghana",
    "Guam",
    "Honduras",
    "Nicaragua",
    "Hungary",
    "Tajikistan",
    "Mali",
    "Senegal",
    "Nauru",
    "Syria",
    "Chad",
    "Romania",
    "Norway",                 # Bouvet Island & Svalbard and Jan Mayen
    "France",                 # Saint Martin
}

# Extra class weight specifically for reported misclassifications.
PRIORITY_HARD_CLASSES = {
    "Georgia",
    "Syria",
    "French_Southern_and_Antarctic_Lands",
}

TARGET_EVAL_CLASSES = [
    "Georgia",
    "Gabon",
    "Syria",
    "Ghana",
    "French_Southern_and_Antarctic_Lands",
    "Pitcairn_Islands",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train MobileNetV2 flag classifier with light fine-tuning + class weights."
    )
    parser.add_argument("--train-dir", type=Path, default=Path("dataset/train"))
    parser.add_argument("--val-dir", type=Path, default=Path("dataset/val"))
    parser.add_argument("--model-path", type=Path, default=Path("flag_model.keras"))
    parser.add_argument("--labels-path", type=Path, default=Path("labels.json"))
    parser.add_argument("--prototypes-path", type=Path, default=Path("ood_prototypes.npz"))
    parser.add_argument("--plot-path", type=Path, default=Path("training_history.png"))
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=35, help="Stage 1 head warm-up epochs.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Stage 1 Adam learning rate.")
    parser.add_argument(
        "--fine-tune-layers",
        type=int,
        default=20,
        help="Number of top MobileNetV2 layers to unfreeze (BatchNorm stays frozen).",
    )
    parser.add_argument(
        "--fine-tune-epochs",
        type=int,
        default=5,
        help="Stage 2 light fine-tuning epochs (default: 5).",
    )
    parser.add_argument(
        "--fine-tune-lr",
        type=float,
        default=5e-5,
        help="Stage 2 low Adam learning rate (default: 5e-5).",
    )
    parser.add_argument(
        "--hard-class-weight",
        type=float,
        default=2.0,
        help="Loss weight multiplier for confused/look-alike classes (default: 2.0).",
    )
    parser.add_argument(
        "--priority-class-weight",
        type=float,
        default=3.5,
        help="Extra loss weight multiplier for Georgia and Syria (default: 3.5).",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("raw_flags"),
        help="Path to clean raw_flags directory for 6x4 color templates (default: raw_flags).",
    )
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--dense-units", type=int, default=256)
    parser.add_argument("--label-smoothing", type=float, default=0.08)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def validate_paths(train_dir: Path, val_dir: Path) -> None:
    if not train_dir.exists() or not train_dir.is_dir():
        raise FileNotFoundError(f"Training directory '{train_dir}' not found.")
    if not val_dir.exists() or not val_dir.is_dir():
        raise FileNotFoundError(f"Validation directory '{val_dir}' not found.")


def load_datasets(
    train_dir: Path,
    val_dir: Path,
    img_size: int,
    batch_size: int,
    num_classes_expected: int | None = None,
) -> tuple[tf.data.Dataset, tf.data.Dataset, list[str]]:
    image_size = (img_size, img_size)
    train_ds = keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=image_size,
        batch_size=batch_size,
        label_mode="int",
        shuffle=False,
    )
    val_ds = keras.utils.image_dataset_from_directory(
        val_dir,
        image_size=image_size,
        batch_size=batch_size,
        label_mode="int",
        shuffle=False,
    )
    train_classes = list(train_ds.class_names)
    val_classes = list(val_ds.class_names)
    if not train_classes or train_classes != val_classes:
        raise ValueError(
            f"Class mismatch between train ({len(train_classes)}) and val ({len(val_classes)})."
        )
    if num_classes_expected is not None and len(train_classes) != num_classes_expected:
        raise ValueError("Unexpected number of classes.")

    autotune = tf.data.AUTOTUNE
    return train_ds.prefetch(autotune), val_ds.prefetch(autotune), train_classes


def build_feature_extractor(
    img_size: int,
) -> tuple[keras.Input, keras.Model, keras.Tensor, keras.Model]:
    inputs = keras.Input(shape=(img_size, img_size, 3), name="input_image")
    x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="mobilenetv2_rescale")(inputs)

    base_model = keras.applications.MobileNetV2(
        input_shape=(img_size, img_size, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    x = base_model(x, training=False)
    gap_out = layers.GlobalAveragePooling2D(name="gap")(x)
    extractor = keras.Model(inputs=inputs, outputs=gap_out, name="flag_feature_extractor")
    return inputs, base_model, gap_out, extractor


def extract_features(
    extractor: keras.Model,
    dataset: tf.data.Dataset,
    split_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    feats: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    total_batches = int(tf.data.experimental.cardinality(dataset).numpy())

    @tf.function(reduce_retracing=True)
    def forward_step(x: tf.Tensor) -> tf.Tensor:
        return extractor(x, training=False)

    start = time.perf_counter()
    for batch_idx, (batch_x, batch_y) in enumerate(dataset, start=1):
        emb = forward_step(batch_x).numpy()
        feats.append(emb)
        labels.append(batch_y.numpy())
        if batch_idx % 15 == 0 or batch_idx == total_batches or batch_idx == 1:
            elapsed = time.perf_counter() - start
            print(
                f"  [{split_name}] batch {batch_idx}/{total_batches} "
                f"({sum(len(a) for a in labels)} images, {elapsed:.1f}s)"
            )

    return np.concatenate(feats, axis=0).astype(np.float32), np.concatenate(labels, axis=0)


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, eps)


def build_color_templates(raw_dir: Path, class_names: list[str], img_size: int = 224) -> np.ndarray | None:
    """Build compact 6x4 normalized RGB grids from white-letterboxed clean raw_flags/."""
    if not raw_dir.exists():
        return None
    from PIL import Image, ImageOps

    grids: list[np.ndarray] = []
    for cls in class_names:
        img_path = raw_dir / f"{cls}.png"
        if not img_path.exists():
            return None
        with Image.open(img_path) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode in ("RGBA", "LA", "PA", "P"):
                rgba = im.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                rgb = Image.alpha_composite(bg, rgba).convert("RGB")
            else:
                rgb = im.convert("RGB")
            padded = ImageOps.pad(
                rgb,
                (img_size, img_size),
                method=Image.Resampling.BILINEAR,
                color=(255, 255, 255),
                centering=(0.5, 0.5),
            )
            arr = np.asarray(padded.resize((6, 4), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
            grids.append(arr.reshape(-1))
    return np.stack(grids, axis=0).astype(np.float32)


def compute_and_save_ood_prototypes(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    class_names: list[str],
    img_size: int,
    prototypes_path: Path,
    raw_dir: Path | None = None,
) -> dict[str, float]:
    num_classes = len(class_names)
    x_train_norm = l2_normalize(x_train)
    x_val_norm = l2_normalize(x_val)

    centroids = np.zeros((num_classes, x_train.shape[1]), dtype=np.float32)
    for cls_idx in range(num_classes):
        cls_vecs = x_train_norm[y_train == cls_idx]
        mean_vec = cls_vecs.mean(axis=0)
        centroids[cls_idx] = mean_vec / max(float(np.linalg.norm(mean_vec)), 1e-12)

    val_sims = x_val_norm @ centroids.T
    val_max_sim = val_sims.max(axis=1)
    centroid_acc = float((val_sims.argmax(axis=1) == y_val).mean())

    stats = {
        "val_max_min": float(val_max_sim.min()),
        "val_max_p01": float(np.percentile(val_max_sim, 1)),
        "val_max_p05": float(np.percentile(val_max_sim, 5)),
        "val_max_median": float(np.median(val_max_sim)),
        "centroid_val_acc": centroid_acc,
    }
    # Cap default at 0.60 so real clean flags like Gambia/Netherlands stay accepted
    # while OOD non-flags (racing flag ~0.49) remain clearly rejected.
    default_threshold = float(min(0.60, max(0.50, stats["val_max_p01"] - 0.08)))

    payload: dict[str, np.ndarray] = {
        "centroids": centroids,
        "class_names": np.array(class_names, dtype=object),
        "threshold": np.float32(default_threshold),
        "img_size": np.int32(img_size),
        "val_max_min": np.float32(stats["val_max_min"]),
        "val_max_p01": np.float32(stats["val_max_p01"]),
        "val_max_p05": np.float32(stats["val_max_p05"]),
        "val_max_median": np.float32(stats["val_max_median"]),
    }
    if raw_dir is not None:
        templates = build_color_templates(raw_dir, class_names, img_size=img_size)
        if templates is not None:
            payload["color_templates"] = templates

    prototypes_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(prototypes_path, **payload)
    stats["default_threshold"] = default_threshold
    return stats


def save_training_plots(
    acc: list[float],
    val_acc: list[float],
    loss: list[float],
    val_loss: list[float],
    ft_start_epoch: int | None,
    plot_path: Path,
) -> None:
    epochs = list(range(1, len(acc) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    axes[0].plot(epochs, acc, marker="o", markersize=3, label="Train Accuracy")
    axes[0].plot(epochs, val_acc, marker="o", markersize=3, label="Val Accuracy")
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, loss, marker="o", markersize=3, label="Train Loss")
    axes[1].plot(epochs, val_loss, marker="o", markersize=3, label="Val Loss")
    axes[1].set_title("Model Loss (Label Smoothing)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, alpha=0.3)

    if ft_start_epoch is not None:
        for ax in axes:
            ax.axvline(
                ft_start_epoch - 0.5,
                color="tab:purple",
                linestyle="--",
                linewidth=1.1,
                label="Fine-tuning starts",
            )

    axes[0].legend(loc="lower right")
    axes[1].legend(loc="upper right")

    fig.suptitle("MobileNetV2 Flag Classifier (Warm-up + Light Fine-Tuning)", fontsize=13)
    fig.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def make_onehot_dataset(
    raw_ds: tf.data.Dataset,
    num_classes: int,
    shuffle: bool,
    seed: int,
    class_weights: np.ndarray | None = None,
) -> tf.data.Dataset:
    weights_tf = (
        tf.constant(class_weights, dtype=tf.float32) if class_weights is not None else None
    )

    def map_fn(x: tf.Tensor, y: tf.Tensor):
        y_oh = tf.one_hot(y, depth=num_classes, dtype=tf.float32)
        if weights_tf is not None:
            sw = tf.gather(weights_tf, y)
            return x, y_oh, sw
        return x, y_oh

    ds = raw_ds.map(map_fn, num_parallel_calls=tf.data.AUTOTUNE)
    if shuffle:
        ds = ds.unbatch().shuffle(buffer_size=2048, seed=seed).batch(64)
    return ds.prefetch(tf.data.AUTOTUNE)


def print_targeted_evaluation(
    model: keras.Model,
    class_names: list[str],
    raw_dir: Path,
    img_size: int,
    val_dir: Path,
) -> None:
    """Print targeted accuracy, predicted label, and confidence for the 6 focus flags."""
    from PIL import Image, ImageOps

    def load_arr(path: Path) -> np.ndarray:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode in ("RGBA", "LA", "PA", "P"):
                rgba = im.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                rgb = Image.alpha_composite(bg, rgba).convert("RGB")
            else:
                rgb = im.convert("RGB")
            padded = ImageOps.pad(
                rgb,
                (img_size, img_size),
                method=Image.Resampling.BICUBIC,
                color=(255, 255, 255),
                centering=(0.5, 0.5),
            )
            return np.asarray(padded, dtype=np.float32)

    iso_map = {
        "Georgia": "ge",
        "Gabon": "ga",
        "French_Southern_and_Antarctic_Lands": "tf",
        "Pitcairn_Islands": "pn",
        "Syria": "sy",
        "Ghana": "gh",
    }
    print("\n=== Targeted Evaluation (Top-3 Probabilities for ge, ga, tf, pn, sy, gh) ===")
    for cls in TARGET_EVAL_CLASSES:
        if cls not in class_names:
            continue
        iso = iso_map.get(cls, "?")
        raw_path = raw_dir / f"{cls}.png"
        val_paths = sorted((val_dir / cls).glob("*"))
        batch_arrs = []
        if raw_path.exists():
            batch_arrs.append(load_arr(raw_path))
        has_raw = raw_path.exists()
        for vp in val_paths:
            batch_arrs.append(load_arr(vp))
        if not batch_arrs:
            continue
        probs = model.predict(np.stack(batch_arrs, axis=0), batch_size=32, verbose=0)
        offset = 1 if has_raw else 0
        raw_info = "N/A"
        if has_raw:
            top3 = np.argsort(probs[0])[::-1][:3]
            raw_info = ", ".join(f"{class_names[int(i)]} {float(probs[0, int(i)]) * 100:.2f}%" for i in top3)
        val_probs = probs[offset:]
        val_preds = [class_names[int(p.argmax())] for p in val_probs]
        val_ok = sum(1 for p in val_preds if p == cls)
        print(f"  - [{iso}] {cls:<36} | val: {val_ok:2d}/{len(val_probs):2d} | raw top-3: {raw_info}")


def main() -> int:
    args = parse_args()
    try:
        validate_paths(args.train_dir, args.val_dir)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    keras.utils.set_random_seed(args.seed)
    total_start = time.perf_counter()

    print("Loading datasets...")
    train_ds, val_ds, class_names = load_datasets(
        args.train_dir, args.val_dir, args.img_size, args.batch_size
    )
    num_classes = len(class_names)
    print(f"Detected {num_classes} classes.")

    # Build class weights (higher loss weight for hard/look-alike classes, extra for Georgia & Syria).
    class_weights_arr = np.ones(num_classes, dtype=np.float32)
    weighted_names = []
    priority_names = []
    for idx, name in enumerate(class_names):
        if name in PRIORITY_HARD_CLASSES:
            class_weights_arr[idx] = args.priority_class_weight
            priority_names.append(name)
        elif name in DEFAULT_HARD_CLASSES:
            class_weights_arr[idx] = args.hard_class_weight
            weighted_names.append(name)
    class_weight_dict = {i: float(w) for i, w in enumerate(class_weights_arr)}
    print(
        f"Applied class weight {args.priority_class_weight}x to {priority_names} "
        f"and {args.hard_class_weight}x to {len(weighted_names)} other hard classes."
    )

    # Stage 1: Frozen MobileNetV2 embedding extraction + head warm-up.
    print("\n[Stage 1] Building frozen MobileNetV2 feature extractor...")
    inputs, base_model, gap_out, extractor = build_feature_extractor(args.img_size)

    print("[Stage 1] Extracting MobileNetV2 features for train/ and val/...")
    x_train, y_train = extract_features(extractor, train_ds, "train")
    x_val, y_val = extract_features(extractor, val_ds, "val")
    feat_dim = x_train.shape[1]

    head_in = keras.Input(shape=(feat_dim,), name="gap_features")
    head_drop_1 = layers.Dropout(args.dropout, name="head_dropout_1")
    head_dense = layers.Dense(args.dense_units, activation="relu", name="head_dense")
    head_drop_2 = layers.Dropout(args.dropout * 0.5, name="head_dropout_2")
    head_out_layer = layers.Dense(num_classes, activation="softmax", name="predictions")

    head_out = head_out_layer(head_drop_2(head_dense(head_drop_1(head_in))))
    head_model = keras.Model(inputs=head_in, outputs=head_out, name="flag_head")
    head_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=args.lr),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=args.label_smoothing),
        metrics=["accuracy"],
    )

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(x_train))
    y_train_oh = keras.utils.to_categorical(y_train[perm], num_classes=num_classes)
    y_val_oh = keras.utils.to_categorical(y_val, num_classes=num_classes)

    print(f"\n[Stage 1] Training classification head ({args.epochs} epochs, lr={args.lr})...")
    h1 = head_model.fit(
        x_train[perm],
        y_train_oh,
        validation_data=(x_val, y_val_oh),
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weight_dict,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=args.patience,
                restore_best_weights=True,
                verbose=1,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=max(2, args.patience // 2),
                min_lr=1e-6,
                verbose=1,
            ),
        ],
        verbose=2,
    )

    all_acc = list(h1.history.get("accuracy", []))
    all_val_acc = list(h1.history.get("val_accuracy", []))
    all_loss = list(h1.history.get("loss", []))
    all_val_loss = list(h1.history.get("val_loss", []))
    ft_start_epoch: int | None = None

    # Assemble unified end-to-end model reusing the exact trained head layers.
    full_outputs = head_out_layer(head_drop_2(head_dense(head_drop_1(gap_out))))
    full_model = keras.Model(inputs=inputs, outputs=full_outputs, name="flag_mobilenetv2")

    # Stage 2: Light fine-tuning of top MobileNetV2 layers (keep BatchNorm frozen).
    if args.fine_tune_layers > 0 and args.fine_tune_epochs > 0:
        ft_start_epoch = len(all_acc) + 1
        base_model.trainable = True
        unfrozen_count = 0
        for layer in base_model.layers[: -args.fine_tune_layers]:
            layer.trainable = False
        for layer in base_model.layers[-args.fine_tune_layers :]:
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False
            else:
                layer.trainable = True
                unfrozen_count += 1

        print(
            f"\n[Stage 2] Light fine-tuning: unfroze top {unfrozen_count} non-BatchNorm "
            f"MobileNetV2 layers (last {args.fine_tune_layers} layers), "
            f"epochs={args.fine_tune_epochs}, lr={args.fine_tune_lr}"
        )

        full_model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=args.fine_tune_lr),
            loss=keras.losses.CategoricalCrossentropy(label_smoothing=args.label_smoothing),
            metrics=["accuracy"],
        )

        ft_train_ds = make_onehot_dataset(
            train_ds, num_classes=num_classes, shuffle=True, seed=args.seed,
            class_weights=class_weights_arr,
        )
        ft_val_ds = make_onehot_dataset(
            val_ds, num_classes=num_classes, shuffle=False, seed=args.seed,
            class_weights=None,
        )

        h2 = full_model.fit(
            ft_train_ds,
            validation_data=ft_val_ds,
            epochs=args.fine_tune_epochs,
            callbacks=[
                keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=2,
                    restore_best_weights=True,
                    verbose=1,
                )
            ],
            verbose=1,
        )

        all_acc.extend(h2.history.get("accuracy", []))
        all_val_acc.extend(h2.history.get("val_accuracy", []))
        all_loss.extend(h2.history.get("loss", []))
        all_val_loss.extend(h2.history.get("val_loss", []))

        # Re-extract final embeddings so OOD prototypes match the fine-tuned model!
        print("\nRe-extracting fine-tuned MobileNetV2 embeddings for OOD prototypes...")
        ft_extractor = keras.Model(
            inputs=full_model.input,
            outputs=full_model.get_layer("gap").output,
            name="flag_ft_extractor",
        )
        x_train, y_train = extract_features(ft_extractor, train_ds, "train-ft")
        x_val, y_val = extract_features(ft_extractor, val_ds, "val-ft")
    else:
        full_model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=args.fine_tune_lr),
            loss=keras.losses.CategoricalCrossentropy(label_smoothing=args.label_smoothing),
            metrics=["accuracy"],
        )

    # Evaluate final model cleanly on val_ds.
    eval_val_ds = make_onehot_dataset(val_ds, num_classes=num_classes, shuffle=False, seed=args.seed)
    val_loss, val_acc = full_model.evaluate(eval_val_ds, verbose=0)

    # Save artifacts.
    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    full_model.save(args.model_path)

    args.labels_path.parent.mkdir(parents=True, exist_ok=True)
    args.labels_path.write_text(json.dumps(class_names, indent=2) + "\n", encoding="utf-8")

    ood_stats = compute_and_save_ood_prototypes(
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        class_names=class_names,
        img_size=args.img_size,
        prototypes_path=args.prototypes_path,
        raw_dir=args.raw_dir,
    )
    save_training_plots(all_acc, all_val_acc, all_loss, all_val_loss, ft_start_epoch, args.plot_path)

    elapsed = time.perf_counter() - total_start
    print(f"\n=== Training Complete in {elapsed:.1f}s ===")
    print(f"Classes:                   {num_classes}")
    print(f"Final validation loss:     {val_loss:.4f}")
    print(f"Final validation accuracy: {val_acc * 100:.2f}%")
    print(f"Centroid val accuracy:     {ood_stats['centroid_val_acc'] * 100:.2f}%")
    print(
        f"Val max cosine similarity: min={ood_stats['val_max_min']:.3f}, "
        f"p1={ood_stats['val_max_p01']:.3f}, p5={ood_stats['val_max_p05']:.3f}, "
        f"median={ood_stats['val_max_median']:.3f}"
    )
    print(f"Initial OOD threshold:     {ood_stats['default_threshold']:.3f}")
    print(f"Saved model:               {args.model_path}")
    print(f"Saved labels:              {args.labels_path}")
    print(f"Saved OOD prototypes:      {args.prototypes_path}")
    print(f"Saved plots:               {args.plot_path}")
    print_targeted_evaluation(full_model, class_names, args.raw_dir, args.img_size, args.val_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
