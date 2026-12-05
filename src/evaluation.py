# Reusable evaluation utilities for CNN classification scenarios.

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)


def evaluate_multiclass(
    y_true,
    probabilities,
    class_names,
    output_dir,
    scenario_name="scenario",
    testing_seconds=None,
):
    # Menyiapkan folder penyimpanan hasil evaluasi.
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)

    class_names = list(class_names)

    if probabilities.ndim != 2:
        raise ValueError("Probabilities harus berbentuk dua dimensi.")

    if probabilities.shape[1] != len(class_names):
        raise ValueError("Jumlah kolom probabilitas tidak sesuai jumlah kelas.")

    if len(y_true) != len(probabilities):
        raise ValueError("Jumlah label dan hasil prediksi tidak sama.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Probabilitas mengandung NaN atau infinity.")

    # Mengambil kelas dengan probabilitas tertinggi.
    y_pred = probabilities.argmax(axis=1)

    # Menghitung metrik evaluasi klasifikasi.
    metrics = {
        "scenario": scenario_name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "testing_seconds": (
            float(testing_seconds) if testing_seconds is not None else None
        ),
    }

    # Menghitung AUC dengan pendekatan One-vs-Rest.
    try:
        metrics["auc_roc_macro_ovr"] = float(
            roc_auc_score(
                y_true,
                probabilities,
                multi_class="ovr",
                average="macro",
                labels=np.arange(len(class_names)),
            )
        )
    except ValueError:
        metrics["auc_roc_macro_ovr"] = None

    # Membuat classification report.
    report = classification_report(
        y_true,
        y_pred,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(report).transpose().to_csv(
        out / f"{scenario_name}_classification_report.csv"
    )

    # Membuat confusion matrix.
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(class_names)))

    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(
        out / f"{scenario_name}_confusion_matrix.csv"
    )

    # Menyimpan grafik confusion matrix.
    fig, ax = plt.subplots(figsize=(7, 6))

    im = ax.imshow(cm, interpolation="nearest")

    ax.set_title(f"Confusion Matrix - {scenario_name}")
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")

    ax.set_xticks(range(len(class_names)), class_names, rotation=35, ha="right")

    ax.set_yticks(range(len(class_names)), class_names)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")

    fig.colorbar(im, ax=ax)
    fig.tight_layout()

    fig.savefig(out / f"{scenario_name}_confusion_matrix.png", dpi=160)

    plt.close(fig)

    # Menyimpan hasil metrik evaluasi.
    with open(out / f"{scenario_name}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    return metrics


def save_training_curves(history, output_dir, scenario_name):
    # Menyiapkan folder penyimpanan grafik training.
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    hist = history.history if hasattr(history, "history") else history

    # Membuat dua grafik utama: accuracy dan loss.
    for metric, title in [("accuracy", "Accuracy"), ("loss", "Loss")]:

        fig, ax = plt.subplots(figsize=(8, 5))

        if metric in hist:
            ax.plot(hist[metric], label=f"Training {metric}")

        val_key = f"val_{metric}"

        if val_key in hist:
            ax.plot(hist[val_key], label=f"Validation {metric}")

        ax.set_title(f"{title} - {scenario_name}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(title)
        ax.legend()

        fig.tight_layout()

        fig.savefig(out / f"{scenario_name}_{metric}.png", dpi=160)

        plt.close(fig)
