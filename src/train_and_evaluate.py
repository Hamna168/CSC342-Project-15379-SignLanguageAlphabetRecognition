"""End-to-end training, evaluation, plotting, and three-way comparison script.

Trains all three models on the ASL Alphabet dataset using a strict 70/15/15 split:
  1. Custom CNN
  2. VGG16 Feature Extraction (frozen base)
  3. VGG16 Fine-Tuning (top conv block unfrozen, low learning rate)

Usage:
    python -m src.train_and_evaluate --data-dir dataset/asl_alphabet_train
    python -m src.train_and_evaluate --data-dir dataset/asl_alphabet_train --max-per-class 1000
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.config import (
    BATCH_SIZE,
    CLASS_NAMES_PATH,
    COMPARISON_CSV_PATH,
    CUSTOM_CNN_EPOCHS,
    CUSTOM_CNN_LR,
    CUSTOM_CNN_PATH,
    DATASET_DIR,
    INPUT_SHAPE,
    METRICS_JSON_PATH,
    MODELS_DIR,
    RESULTS_DIR,
    SEED,
    VGG16_FE_EPOCHS,
    VGG16_FE_LR,
    VGG16_FE_PATH,
    VGG16_FT_EPOCHS,
    VGG16_FT_LR,
    VGG16_FT_PATH,
    VGG16_UNFREEZE_LAYERS,
)
from src.data_loader import (
    discover_image_paths,
    download_dataset_kagglehub,
    make_tf_dataset,
    stratified_split,
)
from src.models import (
    build_custom_cnn,
    build_vgg16_feature_extractor,
    prepare_vgg16_fine_tuning,
)


def set_global_seeds(seed: int = SEED) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def get_callbacks(checkpoint_path: Path, patience_stop: int = 5, patience_lr: int = 2) -> list:
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience_stop,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=patience_lr,
            min_lr=1e-7,
            verbose=1,
        ),
    ]


def plot_training_history(history: Dict[str, List[float]], model_label: str, save_prefix: Path) -> None:
    epochs = range(1, len(history["accuracy"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(epochs, history["accuracy"], marker="o", label="Train Accuracy")
    axes[0].plot(epochs, history["val_accuracy"], marker="s", label="Validation Accuracy")
    axes[0].set_title(f"{model_label} - Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["loss"], marker="o", label="Train Loss")
    axes[1].plot(epochs, history["val_loss"], marker="s", label="Validation Loss")
    axes[1].set_title(f"{model_label} - Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss (Categorical Crossentropy)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{save_prefix}_history.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def evaluate_model(
    model: tf.keras.Model,
    test_ds: tf.data.Dataset,
    class_names: List[str],
    model_key: str,
    model_label: str,
    train_time_sec: float,
    epochs_ran: int,
    results_dir: Path,
) -> Dict:
    """Evaluate a trained model on the strictly held-out test set."""
    test_loss, test_keras_acc = model.evaluate(test_ds, verbose=0)

    y_true_batches = []
    y_pred_batches = []
    for x_batch, y_batch in test_ds:
        preds = model.predict(x_batch, verbose=0)
        y_true_batches.append(np.argmax(y_batch.numpy(), axis=1))
        y_pred_batches.append(np.argmax(preds, axis=1))

    y_true = np.concatenate(y_true_batches)
    y_pred = np.concatenate(y_pred_batches)

    acc = float(accuracy_score(y_true, y_pred))
    precision_w, recall_w, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    precision_m, recall_m, f1_m, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        cm,
        annot=False,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_title(f"{model_label} - Confusion Matrix (Test Set, Acc={acc:.4f})")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    plt.savefig(results_dir / f"{model_key}_confusion_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    report = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )

    trainable_params = int(
        np.sum([np.prod(v.shape) for v in model.trainable_weights])
    )
    total_params = int(model.count_params())

    return {
        "model_key": model_key,
        "model_name": model_label,
        "test_loss": round(float(test_loss), 5),
        "test_accuracy": round(acc, 5),
        "keras_accuracy": round(float(test_keras_acc), 5),
        "precision_weighted": round(float(precision_w), 5),
        "recall_weighted": round(float(recall_w), 5),
        "f1_weighted": round(float(f1_w), 5),
        "precision_macro": round(float(precision_m), 5),
        "recall_macro": round(float(recall_m), 5),
        "f1_macro": round(float(f1_m), 5),
        "training_time_sec": round(float(train_time_sec), 2),
        "epochs_ran": int(epochs_ran),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "per_class_report": report,
    }


def plot_three_way_comparison(comparison_df: pd.DataFrame, results_dir: Path) -> None:
    """Create side-by-side comparison bar charts across all three models."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    models_labels = comparison_df["Model"].tolist()
    x = np.arange(len(models_labels))
    width = 0.2

    # Panel 1: Accuracy, Precision, Recall, F1-Score (Weighted)
    metrics_cols = ["Accuracy", "Precision", "Recall", "F1-Score"]
    colors = ["#1f4e78", "#2e75b6", "#5b9bd5", "#00b0f0"]
    for idx, (col, color) in enumerate(zip(metrics_cols, colors)):
        axes[0].bar(x + (idx - 1.5) * width, comparison_df[col], width, label=col, color=color)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models_labels, rotation=15, ha="right")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Classification Metrics (Test Set)")
    axes[0].set_ylabel("Score")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    # Panel 2: Test Loss
    bars_loss = axes[1].bar(models_labels, comparison_df["Test Loss"], color=["#c0504d", "#ed7d31", "#70ad47"])
    axes[1].set_title("Test Loss (Lower is Better)")
    axes[1].set_ylabel("Categorical Crossentropy Loss")
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].grid(axis="y", alpha=0.3)
    for bar in bars_loss:
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{bar.get_height():.3f}",
                     ha="center", va="bottom", fontsize=9)

    # Panel 3: Training Time
    bars_time = axes[2].bar(models_labels, comparison_df["Training Time (s)"], color=["#7f6000", "#548235", "#2f5597"])
    axes[2].set_title("Training Time (Seconds)")
    axes[2].set_ylabel("Seconds")
    axes[2].tick_params(axis="x", rotation=15)
    axes[2].grid(axis="y", alpha=0.3)
    for bar in bars_time:
        axes[2].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{bar.get_height():.1f}s",
                     ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(results_dir / "model_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_sample_grid(
    filepaths: List[str], labels: List[int], class_names: List[str], save_path: Path, max_samples: int = 16
) -> None:
    """Save a grid of sample images from the dataset (for report and README)."""
    rng = np.random.default_rng(SEED)
    indices = rng.choice(len(filepaths), size=min(max_samples, len(filepaths)), replace=False)
    cols = 4
    rows = int(np.ceil(len(indices) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(10, 2.5 * rows))
    axes = np.array(axes).reshape(-1)
    for ax, idx in zip(axes, indices):
        img = tf.keras.utils.load_img(filepaths[idx], target_size=(INPUT_SHAPE[0], INPUT_SHAPE[1]))
        ax.imshow(img)
        ax.set_title(f"Class: {class_names[labels[idx]]}", fontsize=10)
        ax.axis("off")
    for ax in axes[len(indices):]:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train and compare 3 ASL Alphabet Recognition models.")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Path to directory containing the 29 ASL class subfolders. "
             "If omitted, downloads automatically via kagglehub.",
    )
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--max-per-class", type=int, default=None, help="Optional cap per class for faster runs.")
    parser.add_argument("--cnn-epochs", type=int, default=CUSTOM_CNN_EPOCHS)
    parser.add_argument("--fe-epochs", type=int, default=VGG16_FE_EPOCHS)
    parser.add_argument("--ft-epochs", type=int, default=VGG16_FT_EPOCHS)
    parser.add_argument("--unfreeze-layers", type=int, default=VGG16_UNFREEZE_LAYERS)
    args = parser.parse_args()

    set_global_seeds(SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Discovering dataset...")
    if args.data_dir is None:
        default_local = DATASET_DIR / "asl_alphabet_train"
        if default_local.exists() and (default_local / "A").is_dir():
            data_dir = default_local
        else:
            print("Local dataset not found; downloading via kagglehub...")
            data_dir = download_dataset_kagglehub("grassknoted/asl-alphabet")
    else:
        data_dir = Path(args.data_dir)

    filepaths, labels, class_names = discover_image_paths(
        data_dir, max_per_class=args.max_per_class, seed=SEED
    )
    num_classes = len(class_names)
    print(f"Found {len(filepaths):,} images across {num_classes} classes.")

    with open(CLASS_NAMES_PATH, "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)

    splits = stratified_split(filepaths, labels, seed=SEED)
    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]
    X_test, y_test = splits["test"]
    print(f"Split sizes -> Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}")

    plot_sample_grid(X_train, y_train, class_names, RESULTS_DIR / "sample_images.png")

    # Build tf.data pipelines for Custom CNN ([0,1] rescaling)
    train_ds_cnn = make_tf_dataset(X_train, y_train, num_classes, "rescale", args.batch_size, training=True, augment=True)
    val_ds_cnn = make_tf_dataset(X_val, y_val, num_classes, "rescale", args.batch_size, training=False)
    test_ds_cnn = make_tf_dataset(X_test, y_test, num_classes, "rescale", args.batch_size, training=False)

    # Build tf.data pipelines for VGG16 (ImageNet BGR mean subtraction)
    train_ds_vgg = make_tf_dataset(X_train, y_train, num_classes, "vgg16", args.batch_size, training=True, augment=True)
    val_ds_vgg = make_tf_dataset(X_val, y_val, num_classes, "vgg16", args.batch_size, training=False)
    test_ds_vgg = make_tf_dataset(X_test, y_test, num_classes, "vgg16", args.batch_size, training=False)

    all_metrics = []
    all_histories = {}

    # 1. Custom CNN
    print("\n" + "=" * 60)
    print("1/3 Training Custom CNN (from scratch)")
    print("=" * 60)
    cnn_model = build_custom_cnn(INPUT_SHAPE, num_classes, CUSTOM_CNN_LR)
    t0 = time.perf_counter()
    cnn_hist = cnn_model.fit(
        train_ds_cnn,
        validation_data=val_ds_cnn,
        epochs=args.cnn_epochs,
        callbacks=get_callbacks(CUSTOM_CNN_PATH),
    )
    cnn_time = time.perf_counter() - t0
    best_cnn = tf.keras.models.load_model(CUSTOM_CNN_PATH)
    plot_training_history(cnn_hist.history, "Custom CNN", RESULTS_DIR / "custom_cnn")
    all_histories["custom_cnn"] = {k: [float(v) for v in vals] for k, vals in cnn_hist.history.items()}
    all_metrics.append(
        evaluate_model(best_cnn, test_ds_cnn, class_names, "custom_cnn", "Custom CNN",
                       cnn_time, len(cnn_hist.history["loss"]), RESULTS_DIR)
    )

    # 2. VGG16 Feature Extraction (frozen base)
    print("\n" + "=" * 60)
    print("2/3 Training VGG16 Feature Extraction (Frozen Base)")
    print("=" * 60)
    vgg_fe_model, vgg_base = build_vgg16_feature_extractor(INPUT_SHAPE, num_classes, VGG16_FE_LR)
    t0 = time.perf_counter()
    fe_hist = vgg_fe_model.fit(
        train_ds_vgg,
        validation_data=val_ds_vgg,
        epochs=args.fe_epochs,
        callbacks=get_callbacks(VGG16_FE_PATH),
    )
    fe_time = time.perf_counter() - t0
    best_fe = tf.keras.models.load_model(VGG16_FE_PATH)
    plot_training_history(fe_hist.history, "VGG16 Feature Extraction", RESULTS_DIR / "vgg16_fe")
    all_histories["vgg16_fe"] = {k: [float(v) for v in vals] for k, vals in fe_hist.history.items()}
    all_metrics.append(
        evaluate_model(best_fe, test_ds_vgg, class_names, "vgg16_fe", "VGG16 Feature Extraction",
                       fe_time, len(fe_hist.history["loss"]), RESULTS_DIR)
    )

    # 3. VGG16 Fine-Tuning (unfreeze top conv block, low LR)
    print("\n" + "=" * 60)
    print(f"3/3 Training VGG16 Fine-Tuning (Unfreeze last {args.unfreeze_layers} layers, LR={VGG16_FT_LR})")
    print("=" * 60)
    # Continue from the best feature-extraction weights
    vgg_ft_model = prepare_vgg16_fine_tuning(
        vgg_fe_model, vgg_base, unfreeze_last_n=args.unfreeze_layers, learning_rate=VGG16_FT_LR
    )
    t0 = time.perf_counter()
    ft_hist = vgg_ft_model.fit(
        train_ds_vgg,
        validation_data=val_ds_vgg,
        epochs=args.ft_epochs,
        callbacks=get_callbacks(VGG16_FT_PATH),
    )
    ft_time = time.perf_counter() - t0
    best_ft = tf.keras.models.load_model(VGG16_FT_PATH)
    plot_training_history(ft_hist.history, "VGG16 Fine-Tuned", RESULTS_DIR / "vgg16_ft")
    all_histories["vgg16_ft"] = {k: [float(v) for v in vals] for k, vals in ft_hist.history.items()}
    all_metrics.append(
        evaluate_model(best_ft, test_ds_vgg, class_names, "vgg16_ft", "VGG16 Fine-Tuned",
                       ft_time, len(ft_hist.history["loss"]), RESULTS_DIR)
    )

    # Save three-way comparison table & chart
    comparison_rows = [
        {
            "Model": m["model_name"],
            "Test Loss": m["test_loss"],
            "Accuracy": m["test_accuracy"],
            "Precision": m["precision_weighted"],
            "Recall": m["recall_weighted"],
            "F1-Score": m["f1_weighted"],
            "Training Time (s)": m["training_time_sec"],
            "Epochs": m["epochs_ran"],
            "Trainable Params": m["trainable_params"],
            "Total Params": m["total_params"],
        }
        for m in all_metrics
    ]
    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(COMPARISON_CSV_PATH, index=False)
    plot_three_way_comparison(comparison_df, RESULTS_DIR)

    # Save combined JSON summary
    summary = {
        "project": "TL-06 - Sign Language Alphabet Recognition",
        "student": "Hamna Qayum (15379)",
        "dataset": {
            "total_images": len(filepaths),
            "num_classes": num_classes,
            "train_size": len(X_train),
            "val_size": len(X_val),
            "test_size": len(X_test),
            "image_size": list(INPUT_SHAPE[:2]),
            "max_per_class": args.max_per_class,
        },
        "models": all_metrics,
        "histories": all_histories,
    }
    with open(METRICS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("THREE-WAY COMPARISON SUMMARY (STRICTLY HELD-OUT TEST SET)")
    print("=" * 60)
    print(comparison_df.to_string(index=False))
    print(f"\nSaved metrics to: {METRICS_JSON_PATH}")
    print(f"Saved comparison table to: {COMPARISON_CSV_PATH}")


if __name__ == "__main__":
    main()
