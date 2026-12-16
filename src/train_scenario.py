# train_scenario.py
#
# Melatih dan mengevaluasi satu skenario CNN (S1–S6).
#
# Alur:
#   1. Baca gambar dari manifest
#   2. MinMaxScaler (piksel 0–255 → 0–1)              [Isna]
#   3. (opsional) PCA → inverse_transform → gambar    [Isna]
#   4. (opsional) ROS atau SMOTE pada data training   [Isna]
#   5. Augmentasi (flip, rotasi, zoom, warna, blur)   [Isna]
#   6. Bangun CNN, training, evaluasi test set        [Naisya]
#   7. Simpan model, metrik, preprocessing artifacts  [Naisya]
#
# Skenario sesuai tabel soal UTS Kelompok 2:
#   S1 – Baseline           (tanpa PCA, tanpa imbalanced)
#   S2 – PCA                (dengan PCA, tanpa imbalanced)
#   S3 – Imbalanced 1 ROS   (tanpa PCA, dengan ROS)
#   S4 – Imbalanced 2 SMOTE (tanpa PCA, dengan SMOTE)
#   S5 – PCA + ROS
#   S6 – PCA + SMOTE

from pathlib import Path
import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import train_test_split

from evaluation import evaluate_multiclass, save_training_curves
from preprocess import (
    apply_pca,
    balance_training_data,
    color_augment,
    fit_pca,
    load_images,
    make_scaler,
    scale_images,
)


# ─────────────────────────────────────────────────────────────────────────────
# BUILD MODEL
# ─────────────────────────────────────────────────────────────────────────────

def build_model(config, num_classes, image_size):
    """
    Membangun Custom CNN sesuai konfigurasi skenario.

    Augmentasi geometri (rotasi, zoom) ada di dalam model dan
    hanya aktif saat training=True.
    Augmentasi warna/kecerahan/blur ada di pipeline tf.data (color_augment).
    Input sudah berskala 0–1 (MinMaxScaler), tidak ada layer Rescaling.
    """
    # Layer augmentasi geometri (hanya aktif saat training)
    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal_and_vertical"),
            tf.keras.layers.RandomRotation(
                config.get("rotation_factor", 0.2), fill_mode="reflect"
            ),
            tf.keras.layers.RandomZoom(
                config.get("zoom_factor", 0.2), fill_mode="reflect"
            ),
        ],
        name="geometric_augmentation",
    )

    inputs = tf.keras.Input(shape=(image_size, image_size, 3), name="input_image")
    x = inputs

    # Augmentasi geometri hanya saat training
    if config.get("use_augmentation", True):
        x = augmentation(x)

    # Conv blocks: jumlah dan ukuran filter ditentukan oleh konfigurasi skenario
    for i, filters in enumerate(config["filters"]):
        x = tf.keras.layers.Conv2D(
            filters, 3, padding="same", activation="relu",
            name=f"conv{i+1}"
        )(x)
        x = tf.keras.layers.BatchNormalization(name=f"bn{i+1}")(x)
        x = tf.keras.layers.MaxPooling2D(name=f"pool{i+1}")(x)
        if config.get("conv_dropout", 0) > 0:
            x = tf.keras.layers.Dropout(config["conv_dropout"], name=f"conv_drop{i+1}")(x)

    # Classifier head
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dense(
        config.get("dense_units", 512), activation="relu", name="dense"
    )(x)
    x = tf.keras.layers.Dropout(config.get("dropout", 0.4), name="dropout")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="output")(x)

    model = tf.keras.Model(inputs, outputs, name="Custom_CNN")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=config.get("learning_rate", 0.0007)
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ─────────────────────────────────────────────────────────────────────────────
# BUILD tf.data DATASET
# ─────────────────────────────────────────────────────────────────────────────

def make_dataset(images, labels, batch_size, training, seed, cfg=None):
    """
    Buat tf.data.Dataset.

    Augmentasi warna/kecerahan/kontras/blur (color_augment) hanya
    diterapkan ke data training, bukan validation/testing.
    """
    dataset = tf.data.Dataset.from_tensor_slices((images, labels))

    if training:
        dataset = dataset.shuffle(
            len(images), seed=seed, reshuffle_each_iteration=True
        )
        # Augmentasi warna hanya saat training
        if cfg is not None and cfg.get("use_augmentation", True):
            dataset = dataset.map(
                color_augment(cfg), num_parallel_calls=tf.data.AUTOTUNE
            )

    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Training satu skenario CNN (S1–S6)."
    )
    parser.add_argument("--config",   default="configs/scenarios.json")
    parser.add_argument(
        "--scenario",
        choices=["S1", "S2", "S3", "S4", "S5", "S6"],
        required=True,
    )
    parser.add_argument("--manifest", default="metadata/split_manifest.csv")
    parser.add_argument("--data-dir", default="data/dataset")
    parser.add_argument("--output",   default="outputs")
    args = parser.parse_args()

    # ── Baca konfigurasi skenario
    with open(args.config, encoding="utf-8") as f:
        all_config = json.load(f)

    cfg  = all_config["scenarios"][args.scenario]
    seed = int(all_config.get("seed", 42))
    tf.keras.utils.set_random_seed(seed)

    print("=" * 65)
    print(f"TRAINING {args.scenario}: {cfg['name']}")
    print(f"  PCA         : {cfg.get('use_pca', False)}")
    print(f"  Imbalanced  : {cfg.get('imbalance', 'none')}")
    print(f"  Filters     : {cfg['filters']}")
    print(f"  LR / Batch  : {cfg['learning_rate']} / {cfg['batch_size']}")
    print("=" * 65)

    # ── Baca manifest
    df = pd.read_csv(args.manifest)
    train_full_df = df[df["split"] == "train"].copy()
    test_df       = df[df["split"] == "test"].copy()

    if train_full_df.empty or test_df.empty:
        raise SystemExit(
            "Data training atau testing kosong. "
            "Jalankan 01_audit_and_split.py terlebih dahulu."
        )

    # Validation diambil dari training (testing tidak tersentuh)
    train_df, val_df = train_test_split(
        train_full_df,
        test_size=float(cfg.get("validation_size", 0.15)),
        random_state=seed,
        stratify=train_full_df["label"],
    )

    class_names = sorted(df["label"].unique().tolist())
    class_to_id = {name: idx for idx, name in enumerate(class_names)}
    image_size  = int(cfg.get("image_size", 128))
    batch_size  = int(cfg.get("batch_size", 32))
    use_pca     = bool(cfg.get("use_pca", False))
    imbalance   = str(cfg.get("imbalance", "none")).lower()
    pca_variance= float(cfg.get("pca_variance", 0.95))

    # ── Buat folder output
    output_dir  = Path(args.output)
    model_dir   = output_dir / "models"
    metric_dir  = output_dir / "metrics"
    plot_dir    = output_dir / "plots"
    prep_dir    = output_dir / "preprocessing"

    for folder in [model_dir, metric_dir, plot_dir, prep_dir]:
        folder.mkdir(parents=True, exist_ok=True)

    # ── Preprocessing: baca gambar + MinMaxScaler [Isna]
    print("\n[1/4] Membaca & menskalakan gambar (MinMaxScaler)...")
    prep_start = time.perf_counter()

    scaler = make_scaler()
    x_train = scale_images(load_images(train_df, args.data_dir, image_size), scaler)
    x_val   = scale_images(load_images(val_df,   args.data_dir, image_size), scaler)
    x_test  = scale_images(load_images(test_df,  args.data_dir, image_size), scaler)

    y_train = train_df["label"].map(class_to_id).astype("int32").values
    y_val   = val_df["label"].map(class_to_id).astype("int32").values
    y_test  = test_df["label"].map(class_to_id).astype("int32").values

    # Simpan scaler (dipakai semua skenario, 1 file saja)
    joblib.dump(scaler, prep_dir / "scaler.joblib")

    # ── PCA [Isna] — fit hanya dari training, transform semua split
    pca_info = {}
    if use_pca:
        print(f"\n[2/4] Fit PCA (varians={pca_variance:.0%})...")
        pca = fit_pca(x_train, pca_variance, seed)
        x_train = apply_pca(x_train, pca)
        x_val   = apply_pca(x_val, pca)
        x_test  = apply_pca(x_test, pca)

        # Wajib disimpan — dibutuhkan oleh aplikasi inferensi
        pca_path = prep_dir / f"{args.scenario}_pca.joblib"
        joblib.dump(pca, pca_path)

        pca_info = {
            "pca_components"         : int(pca.n_components_),
            "pca_explained_variance" : float(pca.explained_variance_ratio_.sum()),
        }
        print(f"  → {pca_info['pca_components']} komponen, "
              f"varians={pca_info['pca_explained_variance']*100:.2f}%")
    else:
        print("\n[2/4] PCA: dilewati (use_pca=False)")

    # ── Imbalanced [Isna] — HANYA data training
    counts_before = np.bincount(y_train, minlength=len(class_names)).tolist()

    if imbalance != "none":
        print(f"\n[3/4] Menerapkan {imbalance.upper()} pada data training...")
    else:
        print("\n[3/4] Imbalanced: dilewati (imbalance=none)")

    x_train, y_train = balance_training_data(x_train, y_train, imbalance, seed)
    counts_after = np.bincount(y_train, minlength=len(class_names)).tolist()

    print(f"  Distribusi training sebelum: {dict(zip(class_names, counts_before))}")
    print(f"  Distribusi training sesudah: {dict(zip(class_names, counts_after))}")

    preprocessing_seconds = time.perf_counter() - prep_start
    print(f"  Preprocessing selesai: {preprocessing_seconds:.2f} detik")

    # ── Buat tf.data dataset
    train_ds = make_dataset(x_train, y_train, batch_size, True,  seed, cfg)
    val_ds   = make_dataset(x_val,   y_val,   batch_size, False, seed)
    test_ds  = make_dataset(x_test,  y_test,  batch_size, False, seed)

    # Class weight (opsional, hanya bila use_class_weight=True dan tidak pakai ROS/SMOTE)
    class_weights = None
    if cfg.get("use_class_weight", False) and imbalance == "none":
        weights = compute_class_weight(
            class_weight="balanced",
            classes=np.arange(len(class_names)),
            y=y_train,
        )
        class_weights = {i: float(w) for i, w in enumerate(weights)}
        print(f"  Class weights: {class_weights}")

    # ── Simpan info preprocessing untuk aplikasi inferensi
    with open(prep_dir / f"{args.scenario}_preprocess.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "scenario"      : args.scenario,
                "nama_skenario" : cfg.get("name", args.scenario),
                "class_names"   : class_names,
                "image_size"    : image_size,
                "minmax_scaler" : "scaler.joblib",
                "use_pca"       : use_pca,
                "pca_file"      : f"{args.scenario}_pca.joblib" if use_pca else None,
                "imbalance"     : imbalance,
                **pca_info,
            },
            f,
            indent=2,
        )

    # ── Bangun model [Naisya]
    print(f"\n[4/4] Membangun & melatih model CNN...")
    model = build_model(cfg, len(class_names), image_size)
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=cfg.get("patience", 8),
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            str(model_dir / f"{args.scenario}_best.keras"),
            monitor="val_loss",
            save_best_only=True,
        ),
        tf.keras.callbacks.CSVLogger(
            str(metric_dir / f"{args.scenario}_training_log.csv")
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=1
        ),
    ]

    # ── Training
    print(f"\nMemulai training {args.scenario}...")
    start_training = time.perf_counter()

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=int(cfg.get("epochs", 50)),
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    training_seconds = time.perf_counter() - start_training
    print(f"\nWaktu training: {training_seconds:.2f} detik ({training_seconds/60:.2f} menit)")

    # Simpan grafik training curves
    save_training_curves(history, plot_dir, args.scenario)

    # ── Evaluasi test set [Naisya]
    # Warm-up: 1 prediksi kecil agar JIT compile tidak dihitung dalam timing
    warmup_batch = next(iter(test_ds))[0][:1]
    model.predict(warmup_batch, verbose=0)

    start_testing = time.perf_counter()
    probabilities = model.predict(test_ds, verbose=0)
    testing_seconds = time.perf_counter() - start_testing
    print(f"Waktu testing : {testing_seconds:.2f} detik")

    # Hitung semua metrik (accuracy, precision, recall, F1, AUC-ROC, confusion matrix)
    metrics = evaluate_multiclass(
        y_test,
        probabilities,
        class_names,
        metric_dir,
        scenario_name=args.scenario,
        testing_seconds=testing_seconds,
    )

    # Tambahkan info tambahan ke metrics JSON [Naisya]
    metrics.update({
        "training_seconds"           : float(training_seconds),
        "preprocessing_seconds"      : float(preprocessing_seconds),
        "use_pca"                    : use_pca,
        "imbalance"                  : imbalance,
        "class_weights"              : class_weights,
        "train_class_counts_before"  : dict(zip(class_names, counts_before)),
        "train_class_counts_after"   : dict(zip(class_names, counts_after)),
        **pca_info,
    })

    # Simpan metrics JSON
    with open(metric_dir / f"{args.scenario}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    # Simpan model final [Naisya]
    model.save(model_dir / f"{args.scenario}_final.keras")

    print(f"\n{'='*65}")
    print(f"TRAINING {args.scenario} SELESAI ✅")
    print(f"{'='*65}")
    print(json.dumps(
        {
            "scenario"      : args.scenario,
            "accuracy_pct"  : round(metrics["accuracy"] * 100, 4),
            "f1_macro_pct"  : round(metrics["f1_macro"] * 100, 4),
            "auc_roc"       : round(float(metrics.get("auc_roc_macro_ovr") or 0), 6),
            "training_min"  : round(training_seconds / 60, 2),
            "testing_sec"   : round(testing_seconds, 2),
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
