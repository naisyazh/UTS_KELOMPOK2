#!/usr/bin/env python3
"""
Perbandingan lengkap 6 skenario CNN sesuai tabel soal UTS Kelompok 2.

Skenario:
  S1 – Baseline              (tanpa PCA, tanpa imbalanced)
  S2 – PCA                   (dengan PCA, tanpa imbalanced)
  S3 – Imbalanced 1 (ROS)    (tanpa PCA, dengan ROS)
  S4 – Imbalanced 2 (SMOTE)  (tanpa PCA, dengan SMOTE)
  S5 – PCA + ROS             (dengan PCA + ROS)
  S6 – PCA + SMOTE           (dengan PCA + SMOTE)

Output:
  outputs/comparison/comparison_table.csv
  outputs/comparison/comparison_table.xlsx
  outputs/comparison/timing_analysis.csv
  outputs/comparison/best_scenario.json
  outputs/comparison/analysis_report.md
  outputs/plots/comparison_*.png

Dikerjakan oleh Naisya – UTS Kelompok 2.
"""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ─────────────────────────────────────────────────────────────────────────────
# KONSTANTA
# ─────────────────────────────────────────────────────────────────────────────

SCENARIOS = ["S1", "S2", "S3", "S4", "S5", "S6"]

# Label singkat sesuai tabel soal
SCENARIO_SHORT = {
    "S1": "S1: Baseline",
    "S2": "S2: PCA",
    "S3": "S3: Imbalanced 1\n(ROS)",
    "S4": "S4: Imbalanced 2\n(SMOTE)",
    "S5": "S5: PCA+ROS",
    "S6": "S6: PCA+SMOTE",
}

SCENARIO_LABEL_FULL = {
    "S1": "S1 – Baseline\n(tanpa PCA, tanpa imbalanced)",
    "S2": "S2 – PCA\n(PCA 95%, tanpa imbalanced)",
    "S3": "S3 – Imbalanced 1\n(ROS, tanpa PCA)",
    "S4": "S4 – Imbalanced 2\n(SMOTE, tanpa PCA)",
    "S5": "S5 – PCA + ROS",
    "S6": "S6 – PCA + SMOTE",
}

CLASS_NAMES = ["Bacterialblight", "Blast", "Brownspot", "Tungro"]

COLORS = {
    "S1": "#4E79A7",
    "S2": "#F28E2B",
    "S3": "#E15759",
    "S4": "#76B7B2",
    "S5": "#59A14F",
    "S6": "#B07AA1",
}

METRICS_DIR = Path("outputs/metrics")
PLOTS_DIR   = Path("outputs/plots")
COMP_DIR    = Path("outputs/comparison")


# ─────────────────────────────────────────────────────────────────────────────
# LOADER
# ─────────────────────────────────────────────────────────────────────────────

def load_metrics(scenarios=SCENARIOS):
    records = {}
    missing = []
    for s in scenarios:
        path = METRICS_DIR / f"{s}_metrics.json"
        if path.exists():
            with open(path, encoding="utf-8") as f:
                records[s] = json.load(f)
        else:
            missing.append(str(path))
    if missing:
        print(f"⚠️  File metrik belum ada:\n  " + "\n  ".join(missing))
    return records


def load_training_logs(scenarios=SCENARIOS):
    logs = {}
    for s in scenarios:
        path = METRICS_DIR / f"{s}_training_log.csv"
        if path.exists():
            try:
                logs[s] = pd.read_csv(path)
            except Exception as e:
                print(f"⚠️  Tidak bisa baca {path}: {e}")
    return logs


def load_config():
    cfg_path = Path("configs/scenarios.json")
    if not cfg_path.exists():
        return {}
    with open(cfg_path, encoding="utf-8") as f:
        return json.load(f)


def load_class_report(scenario):
    path = METRICS_DIR / f"{scenario}_classification_report.csv"
    if path.exists():
        return pd.read_csv(path, index_col=0)
    return None


# ─────────────────────────────────────────────────────────────────────────────
# BUILD COMPARISON DATAFRAME
# ─────────────────────────────────────────────────────────────────────────────

def build_comparison_df(metrics_dict, config_data):
    """
    Buat DataFrame perbandingan dari file metrik asli.
    Semua angka diambil langsung dari JSON metrics — tidak ada hardcode.
    """
    rows = []
    cfg_scenarios = config_data.get("scenarios", {})

    for s in SCENARIOS:
        if s not in metrics_dict:
            continue

        m   = metrics_dict[s]
        cfg = cfg_scenarios.get(s, {})

        # Kolom preprocessing (dari metrics JSON)
        use_pca   = m.get("use_pca", cfg.get("use_pca", False))
        imbalance = m.get("imbalance", cfg.get("imbalance", "none"))
        pca_comp  = m.get("pca_components", None)
        pca_var   = m.get("pca_explained_variance", None)

        row = {
            # Identifikasi
            "Skenario"           : s,
            "Nama Skenario"      : cfg.get("name", m.get("scenario", s)),
            # Preprocessing
            "PCA"                : "Ya" if use_pca else "Tidak",
            "Komponen PCA"       : int(pca_comp) if pca_comp else "–",
            "Varians PCA (%)"    : f"{pca_var*100:.1f}" if pca_var else "–",
            "Imbalanced"         : imbalance.upper() if imbalance != "none" else "Tidak",
            # Arsitektur (sama untuk semua)
            "Filter (per block)" : str(cfg.get("filters", [64, 128, 256, 512])),
            "Dense Units"        : cfg.get("dense_units", 512),
            "Learning Rate"      : cfg.get("learning_rate", 0.0007),
            "Batch Size"         : cfg.get("batch_size", 32),
            "Dropout"            : cfg.get("dropout", 0.4),
            # Metrik performa — langsung dari JSON, dikali 100 untuk persen
            "Accuracy (%)"       : round(m.get("accuracy", 0.0) * 100, 2),
            "Precision Macro (%)": round(m.get("precision_macro", 0.0) * 100, 2),
            "Recall Macro (%)"   : round(m.get("recall_macro", 0.0) * 100, 2),
            "F1-Score Macro (%)" : round(m.get("f1_macro", 0.0) * 100, 2),
            "AUC-ROC Macro"      : round(float(m.get("auc_roc_macro_ovr") or 0.0), 4),
            # Waktu
            "Training Time (s)"  : round(m.get("training_seconds", 0.0) or 0.0, 2),
            "Testing Time (s)"   : round(m.get("testing_seconds", 0.0) or 0.0, 2),
            "Preprocessing (s)"  : round(m.get("preprocessing_seconds", 0.0) or 0.0, 2),
            # Distribusi kelas training
            "Distribusi Sebelum" : str(m.get("train_class_counts_before", "–")),
            "Distribusi Sesudah" : str(m.get("train_class_counts_after", "–")),
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.set_index("Skenario")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# TIMING ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

def build_timing_df(comparison_df, training_logs):
    rows = []
    for s in SCENARIOS:
        if s not in comparison_df.index:
            continue
        r = comparison_df.loc[s]
        epochs_run = len(training_logs[s]) if s in training_logs else None
        train_sec  = r["Training Time (s)"]
        rows.append({
            "Skenario"               : s,
            "Nama"                   : r["Nama Skenario"],
            "PCA"                    : r["PCA"],
            "Imbalanced"             : r["Imbalanced"],
            "Waktu Preprocessing (s)": r["Preprocessing (s)"],
            "Waktu Training (s)"     : train_sec,
            "Waktu Training (menit)" : round(train_sec / 60, 2),
            "Waktu Testing (s)"      : r["Testing Time (s)"],
            "Epoch Berjalan"         : epochs_run if epochs_run else "–",
            "Avg Waktu/Epoch (s)"    : (
                round(train_sec / epochs_run, 2) if epochs_run else "–"
            ),
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# SAVE CSV + XLSX
# ─────────────────────────────────────────────────────────────────────────────

def save_tables(comparison_df, timing_df, comp_dir):
    comp_dir.mkdir(parents=True, exist_ok=True)

    # CSV perbandingan utama
    comparison_df.to_csv(comp_dir / "comparison_table.csv")
    print(f"  ✓ Saved: {comp_dir / 'comparison_table.csv'}")

    # CSV timing
    timing_df.to_csv(comp_dir / "timing_analysis.csv", index=False)
    print(f"  ✓ Saved: {comp_dir / 'timing_analysis.csv'}")

    # Excel dengan formatting
    try:
        import openpyxl
        from openpyxl.styles import Font, PatternFill, Alignment
        from openpyxl.utils import get_column_letter

        xlsx_path = comp_dir / "comparison_table.xlsx"
        with pd.ExcelWriter(str(xlsx_path), engine="openpyxl") as writer:
            comparison_df.to_excel(writer, sheet_name="Perbandingan", startrow=1)
            timing_df.to_excel(writer, sheet_name="Timing", index=False)

            wb = writer.book
            ws = writer.sheets["Perbandingan"]

            # Header style
            header_fill = PatternFill("solid", fgColor="2F5496")
            header_font = Font(color="FFFFFF", bold=True)
            for cell in ws[2]:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center")

            # Judul
            ws["A1"] = "Tabel Perbandingan 6 Skenario CNN – UTS Kelompok 2"
            ws["A1"].font = Font(bold=True, size=13)
            ws.merge_cells(f"A1:{get_column_letter(len(comparison_df.columns)+1)}1")

            # Auto column width
            for col in ws.columns:
                max_len = max((len(str(c.value)) for c in col if c.value), default=10)
                ws.column_dimensions[get_column_letter(col[0].column)].width = min(max_len + 4, 40)

        print(f"  ✓ Saved: {xlsx_path}")
    except ImportError:
        print("  ⚠️  openpyxl tidak terinstall, skip .xlsx")


# ─────────────────────────────────────────────────────────────────────────────
# BEST SCENARIO JSON
# ─────────────────────────────────────────────────────────────────────────────

def save_best_scenario(comparison_df, metrics_dict, config_data, comp_dir):
    """
    Tentukan skenario terbaik berdasarkan F1-Score Macro.
    Semua angka diambil dari metrics JSON asli — tidak ada hardcode.
    """
    if comparison_df.empty:
        return

    best_s = comparison_df["F1-Score Macro (%)"].idxmax()
    m = metrics_dict[best_s]
    cfg = config_data.get("scenarios", {}).get(best_s, {})

    best = {
        "best_scenario"              : best_s,
        "nama_skenario"              : cfg.get("name", best_s),
        "metric_used_for_selection"  : "F1-Score Macro",
        # Semua angka langsung dari file JSON — bukan dari tabel
        "accuracy_pct"               : round(m.get("accuracy", 0.0) * 100, 4),
        "precision_macro_pct"        : round(m.get("precision_macro", 0.0) * 100, 4),
        "recall_macro_pct"           : round(m.get("recall_macro", 0.0) * 100, 4),
        "f1_macro_pct"               : round(m.get("f1_macro", 0.0) * 100, 4),
        "auc_roc_macro"              : round(float(m.get("auc_roc_macro_ovr") or 0.0), 6),
        "training_seconds"           : m.get("training_seconds", 0.0),
        "testing_seconds"            : m.get("testing_seconds", 0.0),
        "preprocessing_seconds"      : m.get("preprocessing_seconds", 0.0),
        # Konfigurasi arsitektur
        "use_pca"                    : cfg.get("use_pca", False),
        "pca_variance"               : cfg.get("pca_variance", None),
        "imbalance"                  : cfg.get("imbalance", "none"),
        "filters"                    : str(cfg.get("filters", [])),
        "dense_units"                : cfg.get("dense_units", "–"),
        "learning_rate"              : cfg.get("learning_rate", "–"),
        "batch_size"                 : cfg.get("batch_size", "–"),
        "dropout"                    : cfg.get("dropout", "–"),
        # Semua skenario diurutkan berdasarkan F1
        "ranking_by_f1": [
            {
                "rank"       : i + 1,
                "skenario"   : s,
                "nama"       : config_data.get("scenarios", {}).get(s, {}).get("name", s),
                "f1_pct"     : round(metrics_dict[s].get("f1_macro", 0.0) * 100, 4),
                "accuracy_pct": round(metrics_dict[s].get("accuracy", 0.0) * 100, 4),
            }
            for i, s in enumerate(
                comparison_df["F1-Score Macro (%)"].sort_values(ascending=False).index
            )
            if s in metrics_dict
        ],
    }

    path = comp_dir / "best_scenario.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(best, f, indent=2, ensure_ascii=False)
    print(f"  ✓ Saved: {path}")
    print(f"\n  🏆 Skenario Terbaik: {best_s} ({cfg.get('name', best_s)})")
    print(f"     F1-Score Macro : {best['f1_macro_pct']:.4f}%")
    print(f"     Accuracy       : {best['accuracy_pct']:.4f}%")
    print(f"     AUC-ROC        : {best['auc_roc_macro']:.6f}")


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 1 — Performa Overview (2×2 bar charts)
# ─────────────────────────────────────────────────────────────────────────────

def _bar_chart(ax, values, labels, title, ylabel, highlight_best=True):
    xs     = list(range(len(labels)))
    colors = [COLORS.get(s, "#999999") for s in labels]
    bars   = ax.bar(xs, values, color=colors, edgecolor="white", linewidth=0.8, width=0.65)

    ax.set_xticks(xs)
    ax.set_xticklabels(
        [SCENARIO_SHORT.get(s, s) for s in labels],
        fontsize=8, rotation=20, ha="right"
    )
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)

    max_v = max(values) if values else 1
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max_v * 0.008,
            f"{val:.2f}",
            ha="center", va="bottom", fontsize=8, fontweight="bold"
        )

    if highlight_best and values:
        best_idx = int(np.argmax(values))
        bars[best_idx].set_edgecolor("gold")
        bars[best_idx].set_linewidth(2.5)
    return bars


def plot_performance_overview(comparison_df, out_dir):
    scenarios = comparison_df.index.tolist()
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.suptitle(
        "Perbandingan Performa 6 Skenario CNN\n(Baseline vs PCA vs Imbalanced vs Kombinasi)",
        fontsize=14, fontweight="bold", y=0.98
    )

    pairs = [
        ("Accuracy (%)",        "Accuracy (%)",        axes[0, 0]),
        ("F1-Score Macro (%)",  "F1-Score Macro (%)",  axes[0, 1]),
        ("Precision Macro (%)", "Precision Macro (%)", axes[1, 0]),
        ("Recall Macro (%)",    "Recall Macro (%)",    axes[1, 1]),
    ]
    for col, ylabel, ax in pairs:
        vals = comparison_df[col].tolist()
        _bar_chart(ax, vals, scenarios, col, ylabel)

    patches = [mpatches.Patch(color=COLORS[s], label=SCENARIO_SHORT[s].replace("\n", " "))
               for s in scenarios]
    fig.legend(handles=patches, loc="lower center", ncol=6,
               fontsize=9, frameon=True, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=[0, 0.05, 1, 0.97])

    path = out_dir / "comparison_performance_overview.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 2 — Timing Analysis
# ─────────────────────────────────────────────────────────────────────────────

def plot_timing_analysis(comparison_df, training_logs, out_dir):
    scenarios    = comparison_df.index.tolist()
    train_min    = [comparison_df.loc[s, "Training Time (s)"] / 60 for s in scenarios]
    test_sec     = [comparison_df.loc[s, "Testing Time (s)"] for s in scenarios]
    epoch_counts = [len(training_logs[s]) if s in training_logs else 0 for s in scenarios]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("Analisis Waktu Training & Testing – 6 Skenario CNN",
                 fontsize=14, fontweight="bold")

    _bar_chart(axes[0], train_min, scenarios, "Waktu Training (menit)", "Menit", highlight_best=False)
    _bar_chart(axes[1], test_sec, scenarios, "Waktu Testing / Inferensi (detik)", "Detik", highlight_best=False)

    if any(e > 0 for e in epoch_counts):
        _bar_chart(axes[2], epoch_counts, scenarios, "Jumlah Epoch Berjalan", "Epoch", highlight_best=False)
    else:
        axes[2].text(0.5, 0.5, "Log training\nbelum tersedia",
                     ha="center", va="center", transform=axes[2].transAxes, fontsize=11)
        axes[2].set_title("Jumlah Epoch Berjalan", fontsize=11, fontweight="bold")

    patches = [mpatches.Patch(color=COLORS[s], label=SCENARIO_SHORT[s].replace("\n", " "))
               for s in scenarios]
    fig.legend(handles=patches, loc="lower center", ncol=6,
               fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=[0, 0.06, 1, 0.95])

    path = out_dir / "comparison_timing_analysis.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 3 — Training Curves Overlay
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_curves_overlay(training_logs, out_dir):
    if not training_logs:
        print("  ⚠️  Tidak ada training log untuk kurva.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Kurva Training & Validation – 6 Skenario CNN",
                 fontsize=14, fontweight="bold")

    for s, log in training_logs.items():
        color  = COLORS.get(s, "#999999")
        label  = SCENARIO_SHORT.get(s, s).replace("\n", " ")
        epochs = range(1, len(log) + 1)

        if "accuracy" in log.columns:
            axes[0].plot(epochs, log["accuracy"], color=color, linewidth=2,
                         label=f"{label} Train", alpha=0.9)
        if "val_accuracy" in log.columns:
            axes[0].plot(epochs, log["val_accuracy"], color=color, linewidth=1.5,
                         linestyle="--", alpha=0.7)

        if "loss" in log.columns:
            axes[1].plot(epochs, log["loss"], color=color, linewidth=2,
                         label=f"{label} Train", alpha=0.9)
        if "val_loss" in log.columns:
            axes[1].plot(epochs, log["val_loss"], color=color, linewidth=1.5,
                         linestyle="--", alpha=0.7)

    for ax, metric in zip(axes, ["Accuracy", "Loss"]):
        ax.set_xlabel("Epoch", fontsize=11)
        ax.set_ylabel(metric, fontsize=11)
        ax.set_title(f"Training vs Validation {metric}", fontsize=12, fontweight="bold")
        ax.grid(linestyle="--", alpha=0.4)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7, ncol=2, loc="best")

    fig.tight_layout()
    path = out_dir / "comparison_training_curves.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 4 — Per-Class F1 Heatmap
# ─────────────────────────────────────────────────────────────────────────────

def plot_per_class_heatmap(out_dir):
    per_class = {}
    for s in SCENARIOS:
        report = load_class_report(s)
        if report is not None:
            row = {}
            for cls in CLASS_NAMES:
                row[cls] = round(report.loc[cls, "f1-score"] * 100, 2) if cls in report.index else None
            per_class[s] = row

    if not per_class:
        print("  ⚠️  Tidak ada classification report untuk heatmap.")
        return

    rows = [{"Skenario": SCENARIO_SHORT.get(s, s).replace("\n", " "), **per_class[s]}
            for s in SCENARIOS if s in per_class]
    df = pd.DataFrame(rows).set_index("Skenario")[CLASS_NAMES]

    fig, ax = plt.subplots(figsize=(11, 5))
    fig.suptitle("F1-Score per Kelas (%) – Heatmap 6 Skenario CNN",
                 fontsize=13, fontweight="bold")

    matrix = df.fillna(0).values.astype(float)
    im = ax.imshow(matrix, aspect="auto", cmap="RdYlGn", vmin=50, vmax=100)
    fig.colorbar(im, ax=ax, label="F1-Score (%)")

    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, fontsize=10, rotation=20, ha="right")
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df.index.tolist(), fontsize=9)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            ax.text(j, i, f"{val:.1f}%", ha="center", va="center",
                    fontsize=10, fontweight="bold",
                    color="black" if val > 70 else "white")

    ax.set_xlabel("Kelas Penyakit", fontsize=11)
    ax.set_ylabel("Skenario", fontsize=11)
    fig.tight_layout()

    path = out_dir / "comparison_per_class_f1_heatmap.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 5 — Radar Chart
# ─────────────────────────────────────────────────────────────────────────────

def plot_radar_chart(comparison_df, out_dir):
    scenarios      = comparison_df.index.tolist()
    radar_metrics  = ["Accuracy (%)", "Precision Macro (%)", "Recall Macro (%)", "F1-Score Macro (%)"]
    radar_labels   = ["Accuracy", "Precision", "Recall", "F1-Score"]
    num_vars       = len(radar_metrics)
    angles         = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles        += angles[:1]

    fig, ax = plt.subplots(figsize=(9, 8), subplot_kw={"polar": True})
    fig.suptitle("Radar Chart – Perbandingan Multi-Metrik 6 Skenario CNN",
                 fontsize=13, fontweight="bold", y=1.02)

    for s in scenarios:
        values  = [comparison_df.loc[s, m] for m in radar_metrics] + [comparison_df.loc[s, radar_metrics[0]]]
        color   = COLORS.get(s, "#999999")
        ax.plot(angles, values, color=color, linewidth=2,
                label=SCENARIO_SHORT.get(s, s).replace("\n", " "))
        ax.fill(angles, values, color=color, alpha=0.1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(radar_labels, fontsize=12, fontweight="bold")
    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(["20%", "40%", "60%", "80%", "100%"], fontsize=8)
    ax.grid(color="grey", linestyle="--", linewidth=0.5, alpha=0.6)
    ax.legend(loc="upper right", bbox_to_anchor=(1.4, 1.1), fontsize=9)

    fig.tight_layout()
    path = out_dir / "comparison_radar_chart.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 6 — Accuracy vs Training Time (Scatter)
# ─────────────────────────────────────────────────────────────────────────────

def plot_accuracy_vs_time(comparison_df, out_dir):
    scenarios = comparison_df.index.tolist()
    fig, ax   = plt.subplots(figsize=(10, 6))
    fig.suptitle("Accuracy vs Waktu Training – Trade-off Efisiensi",
                 fontsize=13, fontweight="bold")

    for s in scenarios:
        x     = comparison_df.loc[s, "Training Time (s)"] / 60
        y     = comparison_df.loc[s, "Accuracy (%)"]
        color = COLORS.get(s, "#999999")
        ax.scatter(x, y, s=200, color=color, edgecolors="white", linewidths=1.5, zorder=5)
        ax.annotate(
            SCENARIO_SHORT.get(s, s).replace("\n", " "),
            (x, y), textcoords="offset points", xytext=(8, 5),
            fontsize=9, color=color, fontweight="bold"
        )

    ax.set_xlabel("Waktu Training (menit)", fontsize=11)
    ax.set_ylabel("Test Accuracy (%)", fontsize=11)
    ax.grid(linestyle="--", alpha=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()

    path = out_dir / "comparison_accuracy_vs_time.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 7 — Pengaruh PCA & Imbalanced (grouped bar)
# ─────────────────────────────────────────────────────────────────────────────

def plot_effect_analysis(comparison_df, out_dir):
    """
    Visualisasi pengaruh PCA dan metode imbalanced secara terpisah.
    Membandingkan pasangan skenario yang relevan:
      - Pengaruh PCA       : S1 vs S2, S3 vs S5, S4 vs S6
      - Pengaruh Imbalanced: S1 vs S3, S1 vs S4, S2 vs S5, S2 vs S6
    """
    if comparison_df.empty:
        return

    scenarios_avail = set(comparison_df.index)
    metric = "F1-Score Macro (%)"

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle("Analisis Pengaruh PCA & Imbalanced terhadap F1-Score Macro",
                 fontsize=13, fontweight="bold")

    # ── Pengaruh PCA (bandingkan pasangan)
    pca_pairs = [("S1", "S2"), ("S3", "S5"), ("S4", "S6")]
    pair_labels = ["Baseline\nvs PCA", "ROS\nvs PCA+ROS", "SMOTE\nvs PCA+SMOTE"]
    x = np.arange(len(pca_pairs))
    w = 0.35

    ax = axes[0]
    for i, (s_no, s_yes) in enumerate(pca_pairs):
        v_no  = comparison_df.loc[s_no, metric]  if s_no  in scenarios_avail else 0
        v_yes = comparison_df.loc[s_yes, metric] if s_yes in scenarios_avail else 0
        bar1 = ax.bar(x[i] - w/2, v_no,  w, color=COLORS.get(s_no, "#aaa"),  label=s_no  if i == 0 else "")
        bar2 = ax.bar(x[i] + w/2, v_yes, w, color=COLORS.get(s_yes, "#aaa"), label=s_yes if i == 0 else "")
        ax.text(x[i] - w/2, v_no  + 0.3, f"{v_no:.1f}%",  ha="center", fontsize=8, fontweight="bold")
        ax.text(x[i] + w/2, v_yes + 0.3, f"{v_yes:.1f}%", ha="center", fontsize=8, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(pair_labels, fontsize=10)
    ax.set_ylabel("F1-Score Macro (%)", fontsize=11)
    ax.set_title("Pengaruh PCA\n(batang kiri = tanpa PCA, kanan = dengan PCA)",
                 fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)

    # Tambah legend manual
    no_pca_patch  = mpatches.Patch(color="#888888", label="Tanpa PCA")
    yes_pca_patch = mpatches.Patch(color="#444444", label="Dengan PCA")

    # ── Pengaruh Imbalanced (S1 baseline vs S3 ROS vs S4 SMOTE)
    ax2 = axes[1]
    imb_scenarios = ["S1", "S3", "S4"]
    imb_labels    = ["Baseline\n(none)", "ROS", "SMOTE"]
    imb_vals      = [comparison_df.loc[s, metric] if s in scenarios_avail else 0
                     for s in imb_scenarios]
    imb_colors    = [COLORS.get(s, "#aaa") for s in imb_scenarios]
    bars          = ax2.bar(range(len(imb_scenarios)), imb_vals, color=imb_colors,
                            edgecolor="white", linewidth=0.8, width=0.5)
    for bar, val in zip(bars, imb_vals):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                 f"{val:.2f}%", ha="center", fontsize=9, fontweight="bold")
    ax2.set_xticks(range(len(imb_scenarios)))
    ax2.set_xticklabels(imb_labels, fontsize=11)
    ax2.set_ylabel("F1-Score Macro (%)", fontsize=11)
    ax2.set_title("Pengaruh Metode Imbalanced\n(tanpa PCA)",
                  fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    path = out_dir / "comparison_effect_analysis.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# MARKDOWN REPORT
# ─────────────────────────────────────────────────────────────────────────────

def generate_analysis_report(comparison_df, training_logs, metrics_dict, config_data, comp_dir):
    if comparison_df.empty:
        print("  ⚠️  Tidak ada data untuk laporan.")
        return

    best_s  = comparison_df["F1-Score Macro (%)"].idxmax()
    best_m  = metrics_dict[best_s]
    cfg_sc  = config_data.get("scenarios", {})

    lines = []
    lines += [
        "# Laporan Analisis Perbandingan 6 Skenario CNN",
        "",
        "**Dikerjakan oleh: Naisya** | UTS Kelompok 2 – Rice Leaf Disease Classification",
        "",
        "---",
        "",
        "## 1. Ringkasan Eksperimen",
        "",
        "Dataset: citra daun padi dengan 4 kelas penyakit — **Bacterialblight, Blast, Brownspot, Tungro**.",
        "",
        "Eksperimen ini membandingkan **6 skenario preprocessing** dengan arsitektur CNN yang **identik**",
        "untuk semua skenario. Dengan menjaga arsitektur tetap sama, perbandingan ini secara murni",
        "mengukur pengaruh **PCA** dan **metode penanganan imbalanced** terhadap performa model.",
        "",
        "### Arsitektur CNN (sama untuk semua skenario)",
        "- Input: 128×128 piksel, 3 channel (RGB)",
        "- Normalisasi: MinMaxScaler (piksel 0–255 → 0–1)",
        "- Conv Blocks: 4 blok → filter [64, 128, 256, 512], BatchNorm, MaxPool, Dropout(0.15)",
        "- GlobalAveragePooling2D → Dense(512) → Dropout(0.4) → Softmax(4 kelas)",
        "- Optimizer: Adam (lr=0.0007) | Loss: Sparse Categorical Crossentropy",
        "- Early stopping: patience=8, monitor=val_loss",
        "- Augmentasi: flip, rotasi±20%, zoom±20%, brightness±0.2, contrast±0.2,",
        "  saturation±0.3, hue±0.03, blur (prob=0.3)",
        "",
        "---",
        "",
        "## 2. Desain 6 Skenario",
        "",
        "| Skenario | Nama | PCA | Imbalanced |",
        "|----------|------|-----|------------|",
    ]

    for s in SCENARIOS:
        cfg = cfg_sc.get(s, {})
        pca = "Ya (95%)" if cfg.get("use_pca", False) else "Tidak"
        imb = cfg.get("imbalance", "none").upper()
        imb = "Tidak" if imb == "NONE" else imb
        lines.append(f"| {s} | {cfg.get('name', s)} | {pca} | {imb} |")

    lines += [
        "",
        "---",
        "",
        "## 3. Tabel Hasil Metrik",
        "",
        "| Skenario | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) | AUC-ROC |",
        "|----------|-------------|---------------|-----------|--------|---------|",
    ]

    for s in SCENARIOS:
        if s not in comparison_df.index:
            continue
        r = comparison_df.loc[s]
        lines.append(
            f"| {s} – {r['Nama Skenario']} "
            f"| {r['Accuracy (%)']:.2f} "
            f"| {r['Precision Macro (%)']:.2f} "
            f"| {r['Recall Macro (%)']:.2f} "
            f"| {r['F1-Score Macro (%)']:.2f} "
            f"| {r['AUC-ROC Macro']:.4f} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 4. Analisis Pengaruh PCA",
        "",
        "PCA (Principal Component Analysis) diterapkan untuk mereduksi dimensi gambar.",
        "Gambar diratakan ke 1D → PCA mengambil komponen yang menyimpan 95% varians →",
        "`inverse_transform` mengembalikan ke dimensi gambar semula sebelum masuk CNN.",
        "",
        "Perbandingan langsung (skenario dengan dan tanpa PCA, imbalanced sama):",
        "",
    ]

    pca_pairs = [("S1", "S2", "none"), ("S3", "S5", "ROS"), ("S4", "S6", "SMOTE")]
    for s_no, s_yes, method in pca_pairs:
        if s_no in comparison_df.index and s_yes in comparison_df.index:
            diff = comparison_df.loc[s_yes, "F1-Score Macro (%)"] - comparison_df.loc[s_no, "F1-Score Macro (%)"]
            arah = "naik ↑" if diff >= 0 else "turun ↓"
            lines.append(
                f"- **{s_no} vs {s_yes}** (imbalanced={method}): "
                f"F1 {comparison_df.loc[s_no, 'F1-Score Macro (%)']:.2f}% → "
                f"{comparison_df.loc[s_yes, 'F1-Score Macro (%)']:.2f}% "
                f"({arah} {abs(diff):.2f}%)"
            )

    lines += [
        "",
        "---",
        "",
        "## 5. Analisis Pengaruh Imbalanced",
        "",
        "Metode imbalanced hanya diterapkan ke **data training**.",
        "Data validation dan testing tidak disentuh sama sekali.",
        "",
        "Perbandingan (baseline vs ROS vs SMOTE, tanpa PCA):",
        "",
    ]

    imb_trio = [("S1", "none"), ("S3", "ROS"), ("S4", "SMOTE")]
    for s, method in imb_trio:
        if s in comparison_df.index:
            lines.append(
                f"- **{s}** ({method}): "
                f"F1={comparison_df.loc[s, 'F1-Score Macro (%)']:.2f}%, "
                f"Accuracy={comparison_df.loc[s, 'Accuracy (%)']:.2f}%"
            )

    lines += [
        "",
        "---",
        "",
        "## 6. Waktu Training & Testing",
        "",
        "| Skenario | Training (menit) | Testing (detik) | Epoch |",
        "|----------|-----------------|-----------------|-------|",
    ]

    for s in SCENARIOS:
        if s not in comparison_df.index:
            continue
        r = comparison_df.loc[s]
        epochs = len(training_logs[s]) if s in training_logs else "–"
        lines.append(
            f"| {s} | {r['Training Time (s)']/60:.2f} "
            f"| {r['Testing Time (s)']:.2f} "
            f"| {epochs} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 7. Skenario Terbaik",
        "",
        f"Berdasarkan **F1-Score Macro**, skenario terbaik adalah: **{best_s}**",
        "",
        f"- Nama        : {cfg_sc.get(best_s, {}).get('name', best_s)}",
        f"- Accuracy    : {best_m.get('accuracy', 0)*100:.4f}%",
        f"- F1-Score    : {best_m.get('f1_macro', 0)*100:.4f}%",
        f"- AUC-ROC     : {float(best_m.get('auc_roc_macro_ovr') or 0):.6f}",
        f"- PCA         : {'Ya (95%)' if cfg_sc.get(best_s, {}).get('use_pca') else 'Tidak'}",
        f"- Imbalanced  : {cfg_sc.get(best_s, {}).get('imbalance', 'none').upper()}",
        "",
        "---",
        "",
        "## 8. Kesimpulan",
        "",
        "1. **PCA**: Mereduksi noise pada gambar sehingga CNN lebih fokus pada fitur relevan.",
        "   Efeknya terhadap akurasi bergantung pada tingkat imbalanced dataset.",
        "",
        "2. **ROS**: Memperbanyak sampel minoritas secara acak (duplikasi). Efektif",
        "   menangani imbalanced namun berisiko overfitting pada data training.",
        "",
        "3. **SMOTE**: Membuat sampel sintetis pada ruang fitur. Lebih variatif dari ROS",
        "   namun lebih sensitif terhadap pilihan k-neighbors.",
        "",
        "4. **Kombinasi PCA + Imbalanced**: Kombinasi PCA dengan metode imbalanced",
        "   memberikan efek yang bervariasi — tergantung karakteristik distribusi kelas.",
        "",
        "*Laporan ini dihasilkan otomatis oleh `compare_scenarios.py`.*",
        "",
    ]

    path = comp_dir / "analysis_report.md"
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  ✓ Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 65)
    print("COMPARE SCENARIOS – UTS Kelompok 2 (Naisya)")
    print("=" * 65)

    COMP_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    metrics_dict  = load_metrics()
    training_logs = load_training_logs()
    config_data   = load_config()

    if not metrics_dict:
        print("\n❌ Tidak ada file metrik ditemukan.")
        print("   Jalankan train_scenario.py atau train_all_scenarios.py terlebih dahulu.")
        sys.exit(1)

    print(f"\nSkenario dengan data: {list(metrics_dict.keys())}")

    # Build DataFrames
    comparison_df = build_comparison_df(metrics_dict, config_data)
    timing_df     = build_timing_df(comparison_df, training_logs)

    print("\n📊 Menyimpan tabel CSV & Excel...")
    save_tables(comparison_df, timing_df, COMP_DIR)

    print("\n🏆 Menentukan skenario terbaik...")
    save_best_scenario(comparison_df, metrics_dict, config_data, COMP_DIR)

    print("\n📈 Membuat grafik perbandingan...")
    plot_performance_overview(comparison_df, PLOTS_DIR)
    plot_timing_analysis(comparison_df, training_logs, PLOTS_DIR)
    plot_training_curves_overlay(training_logs, PLOTS_DIR)
    plot_per_class_heatmap(PLOTS_DIR)
    plot_radar_chart(comparison_df, PLOTS_DIR)
    plot_accuracy_vs_time(comparison_df, PLOTS_DIR)
    plot_effect_analysis(comparison_df, PLOTS_DIR)

    print("\n📝 Membuat laporan analisis Markdown...")
    generate_analysis_report(comparison_df, training_logs, metrics_dict, config_data, COMP_DIR)

    print("\n" + "=" * 65)
    print("✅ SELESAI – Semua output tersimpan di outputs/comparison/ dan outputs/plots/")
    print("=" * 65)

    # Print ringkasan ke terminal
    print("\nRINGKASAN METRIK:")
    print(comparison_df[["Nama Skenario", "Accuracy (%)", "F1-Score Macro (%)",
                           "AUC-ROC Macro", "Training Time (s)"]].to_string())


if __name__ == "__main__":
    main()
