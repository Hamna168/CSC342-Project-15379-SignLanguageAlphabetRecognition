"""Dataset discovery, stratified 70/15/15 splitting, and tf.data pipelines.

Ensures zero data leakage:
  - Test set (15%) is strictly isolated before training and never used for
    augmentation, hyperparameter tuning, or model checkpointing.
  - Stratified splitting preserves balanced representation across all 29 classes.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

from src.config import (
    BATCH_SIZE,
    CLASS_NAMES,
    IMG_SIZE,
    SEED,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def download_dataset_kagglehub(dataset_handle: str = "grassknoted/asl-alphabet") -> Path:
    """Download and cache the ASL Alphabet dataset using kagglehub.

    Automatically resolves nested `asl_alphabet_train/` folders and returns
    the directory containing the 29 class subfolders (`A`..`Z`, `del`, `nothing`, `space`).
    """
    import kagglehub

    path = kagglehub.dataset_download(dataset_handle)
    print("Path to dataset files:", path)
    root = Path(path)

    for candidate in (
        root / "asl_alphabet_train" / "asl_alphabet_train",
        root / "asl_alphabet_train",
        root,
    ):
        if candidate.exists() and (candidate / "A").is_dir():
            return candidate

    raise FileNotFoundError(
        f"Downloaded dataset at {root}, but could not find class folders (A, B, ...)."
    )


def discover_image_paths(
    data_dir: Path,
    max_per_class: Optional[int] = None,
    seed: int = SEED,
) -> Tuple[List[str], List[int], List[str]]:
    """Collect image file paths and integer class labels from class subfolders.

    Expects directory layout:
        data_dir/
            A/ img1.jpg ...
            B/ img1.jpg ...
            ...
            space/ img1.jpg ...
    """
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {data_dir}\n"
            "Download ASL Alphabet from https://www.kaggle.com/datasets/grassknoted/asl-alphabet "
            "and extract asl_alphabet_train/ into dataset/."
        )

    rng = np.random.default_rng(seed)

    # Prefer canonical CLASS_NAMES order if all exist; otherwise use sorted folder names
    subdirs = sorted([p for p in data_dir.iterdir() if p.is_dir()])
    discovered_names = [p.name for p in subdirs]
    if set(CLASS_NAMES).issubset(set(discovered_names)):
        class_names = list(CLASS_NAMES)
    else:
        class_names = discovered_names

    if not class_names:
        raise ValueError(f"No class subdirectories found inside {data_dir}")

    filepaths: List[str] = []
    labels: List[int] = []

    for idx, cls_name in enumerate(class_names):
        cls_dir = data_dir / cls_name
        imgs = sorted(
            [str(p) for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS]
        )
        if not imgs:
            raise ValueError(f"Class directory '{cls_dir}' contains no valid image files.")
        if max_per_class is not None and len(imgs) > max_per_class:
            chosen = rng.choice(len(imgs), size=max_per_class, replace=False)
            imgs = [imgs[i] for i in sorted(chosen)]
        filepaths.extend(imgs)
        labels.extend([idx] * len(imgs))

    return filepaths, labels, class_names


def stratified_split(
    filepaths: List[str],
    labels: List[int],
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    seed: int = SEED,
) -> Dict[str, Tuple[List[str], List[int]]]:
    """Split paths and labels into stratified 70% train / 15% val / 15% test."""
    total = train_ratio + val_ratio + test_ratio
    if not np.isclose(total, 1.0):
        raise ValueError(f"Split ratios must sum to 1.0, got {total:.4f}")

    X_train, X_temp, y_train, y_temp = train_test_split(
        filepaths,
        labels,
        test_size=(val_ratio + test_ratio),
        stratify=labels,
        random_state=seed,
    )

    val_fraction_of_temp = val_ratio / (val_ratio + test_ratio)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=(1.0 - val_fraction_of_temp),
        stratify=y_temp,
        random_state=seed,
    )

    return {
        "train": (X_train, y_train),
        "val": (X_val, y_val),
        "test": (X_test, y_test),
    }


def _load_image(path: tf.Tensor, label: tf.Tensor, num_classes: int):
    img_bytes = tf.io.read_file(path)
    img = tf.io.decode_image(img_bytes, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, IMG_SIZE, method=tf.image.ResizeMethod.BILINEAR)
    img = tf.cast(img, tf.float32)  # Range [0.0, 255.0]
    one_hot = tf.one_hot(label, depth=num_classes)
    return img, one_hot


def build_augmentation_layer(seed: int = SEED) -> tf.keras.Sequential:
    """Data augmentation applied ONLY to the training split.

    Note: Horizontal flip is intentionally disabled or used carefully because
    mirroring can change handedness for certain ASL letters; mild rotation,
    zoom, translation, and brightness/contrast jitter preserve letter semantics.
    """
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomRotation(factor=0.08, seed=seed),
            tf.keras.layers.RandomZoom(height_factor=(-0.10, 0.10), seed=seed),
            tf.keras.layers.RandomTranslation(height_factor=0.08, width_factor=0.08, seed=seed),
            tf.keras.layers.RandomContrast(factor=0.15, seed=seed),
        ],
        name="data_augmentation",
    )


def make_tf_dataset(
    filepaths: List[str],
    labels: List[int],
    num_classes: int,
    preprocess_mode: str = "rescale",
    batch_size: int = BATCH_SIZE,
    training: bool = False,
    augment: bool = False,
    seed: int = SEED,
) -> tf.data.Dataset:
    """Create an optimized tf.data.Dataset pipeline.

    Args:
        preprocess_mode:
            - "rescale": scales pixel values to [0.0, 1.0] (for Custom CNN).
            - "vgg16": applies ImageNet BGR mean subtraction (for VGG16).
    """
    AUTOTUNE = tf.data.AUTOTUNE
    ds = tf.data.Dataset.from_tensor_slices((filepaths, labels))

    if training:
        ds = ds.shuffle(buffer_size=min(len(filepaths), 10000), seed=seed, reshuffle_each_iteration=True)

    ds = ds.map(
        lambda p, y: _load_image(p, y, num_classes),
        num_parallel_calls=AUTOTUNE,
    )

    ds = ds.batch(batch_size)

    if training and augment:
        aug_layer = build_augmentation_layer(seed=seed)
        ds = ds.map(
            lambda x, y: (tf.clip_by_value(aug_layer(x, training=True), 0.0, 255.0), y),
            num_parallel_calls=AUTOTUNE,
        )

    if preprocess_mode == "rescale":
        ds = ds.map(lambda x, y: (x / 255.0, y), num_parallel_calls=AUTOTUNE)
    elif preprocess_mode == "vgg16":
        ds = ds.map(
            lambda x, y: (tf.keras.applications.vgg16.preprocess_input(x), y),
            num_parallel_calls=AUTOTUNE,
        )
    else:
        raise ValueError(f"Unknown preprocess_mode: {preprocess_mode}. Use 'rescale' or 'vgg16'.")

    ds = ds.prefetch(AUTOTUNE)
    return ds
