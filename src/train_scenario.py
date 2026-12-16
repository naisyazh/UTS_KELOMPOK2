# Train and evaluate one CNN scenario (S1-S6).
#
# Alur: baca gambar -> MinMaxScaler -> (opsional) PCA -> (opsional) ROS/SMOTE
# hanya pada data training -> augmentasi training -> CNN -> evaluasi test set.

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


def build_model(config, num_classes, image_size):
    # Rotasi dan zoom aktif hanya saat training (layer Keras otomatis nonaktif saat predict).
    # Augmentasi warna/kecerahan/blur ada di pipeline data (preprocess.color_augment).
    # Input model sudah berskala 0-1 (MinMaxScaler), jadi tidak ada layer Rescaling.
    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomRotation(
                config.get("rotation_factor", 0.1), fill_mode="reflect"
            ),
            tf.keras.layers.RandomZoom(
                config.get("zoom_factor", 0.1), fill_mode="reflect"
            ),
        ],
        name="training_augmentation",
    )

    inputs = tf.keras.Input(shape=(image_size, image_size, 3))

    x = inputs

    if config.get("use_augmentation", True):
        x = augmentation(x)

    # Membentuk convolutional blocks sesuai konfigurasi skenario.
    for filters in config["filters"]:
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)

        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.MaxPooling2D()(x)

        if config.get("conv_dropout", 0) > 0:
            x = tf.keras.layers.Dropout(config["conv_dropout"])(x)

    # Bagian classifier.
    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    x = tf.keras.layers.Dense(config.get("dense_units", 128), activation="relu")(x)

    x = tf.keras.layers.Dropout(config.get("dropout", 0.35))(x)

    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="Custom_CNN")

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=config.get("learning_rate", 0.001)
    )

    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def make_dataset(images, labels, batch_size, training, seed, cfg=None):
    dataset = tf.data.Dataset.from_tensor_slices((images, labels))

    if training:
        dataset = dataset.shuffle(len(images), seed=seed, reshuffle_each_iteration=True)

        # Augmentasi warna/kecerahan/kontras/blur hanya untuk data training.
        if cfg is not None and cfg.get("use_augmentation", True):
            dataset = dataset.map(
                color_augment(cfg), num_parallel_calls=tf.data.AUTOTUNE
            )

    dataset = dataset.batch(batch_size)

    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--config", default="configs/scenarios.json")

    parser.add_argument(
        "--scenario", choices=["S1", "S2", "S3", "S4", "S5", "S6"], required=True
    )

    parser.add_argument("--manifest", default="metadata/split_manifest.csv")

    parser.add_argument("--data-dir", default="data/dataset")

    parser.add_argument("--output", default="outputs")

    args = parser.parse_args()

    # Membaca konfigurasi skenario.
    with open(args.config, encoding="utf-8") as f:
        all_config = json.load(f)

    cfg = all_config["scenarios"][args.scenario]

    seed = int(all_config.get("seed", 42))

    tf.keras.utils.set_random_seed(seed)

    # Membaca manifest hasil pembagian dataset.
    df = pd.read_csv(args.manifest)

    train_full_df = df[df["split"] == "train"].copy()

    test_df = df[df["split"] == "test"].copy()

    if train_full_df.empty or test_df.empty:
        raise SystemExit(
            "Data training atau testing kosong. "
            "Jalankan audit dan split terlebih dahulu."
        )

    # Validation diambil dari data training.
    # Data testing tetap tidak digunakan saat training.
    train_df, val_df = train_test_split(
        train_full_df,
        test_size=float(cfg.get("validation_size", 0.15)),
        random_state=seed,
        stratify=train_full_df["label"],
    )

    # Membuat pemetaan nama kelas menjadi angka.
    class_names = sorted(df["label"].unique().tolist())

    class_to_id = {name: idx for idx, name in enumerate(class_names)}

    image_size = int(cfg.get("image_size", 128))

    batch_size = int(cfg.get("batch_size", 32))

    use_pca = bool(cfg.get("use_pca", False))
    imbalance = str(cfg.get("imbalance", "none")).lower()
    pca_variance = float(cfg.get("pca_variance", 0.95))

    output_dir = Path(args.output)

    model_dir = output_dir / "models"
    metric_dir = output_dir / "metrics"
    plot_dir = output_dir / "plots"
    prep_dir = output_dir / "preprocessing"

    for folder in [model_dir, metric_dir, plot_dir, prep_dir]:
        folder.mkdir(parents=True, exist_ok=True)

    # Membaca gambar, lalu MinMaxScaler (piksel 0-255 -> 0-1).
    print("Membaca gambar...")
    prep_start = time.perf_counter()

    scaler = make_scaler()

    x_train = scale_images(load_images(train_df, args.data_dir, image_size), scaler)
    x_val = scale_images(load_images(val_df, args.data_dir, image_size), scaler)
    x_test = scale_images(load_images(test_df, args.data_dir, image_size), scaler)

    y_train = train_df["label"].map(class_to_id).astype("int32").values
    y_val = val_df["label"].map(class_to_id).astype("int32").values
    y_test = test_df["label"].map(class_to_id).astype("int32").values

    joblib.dump(scaler, prep_dir / "scaler.joblib")

    # PCA: fit hanya dari data training, lalu gambar direkonstruksi (inverse_transform).
    pca_info = {}

    if use_pca:
        print(f"Fit PCA (varians {pca_variance:.0%})...")
        pca = fit_pca(x_train, pca_variance, seed)
        x_train = apply_pca(x_train, pca)
        x_val = apply_pca(x_val, pca)
        x_test = apply_pca(x_test, pca)
        joblib.dump(pca, prep_dir / f"{args.scenario}_pca.joblib")
        pca_info = {
            "pca_components": int(pca.n_components_),
            "pca_explained_variance": float(pca.explained_variance_ratio_.sum()),
        }
        print(f"PCA: {pca_info['pca_components']} komponen")

    # Imbalance: hanya data training. Validation dan testing tidak diubah.
    counts_before = np.bincount(y_train, minlength=len(class_names)).tolist()

    x_train, y_train = balance_training_data(x_train, y_train, imbalance, seed)

    counts_after = np.bincount(y_train, minlength=len(class_names)).tolist()

    print(
        f"Distribusi train sebelum {imbalance}: {dict(zip(class_names, counts_before))}"
    )
    print(
        f"Distribusi train sesudah {imbalance}: {dict(zip(class_names, counts_after))}"
    )

    preprocessing_seconds = time.perf_counter() - prep_start

    # Membentuk dataset training, validation, dan testing.
    train_ds = make_dataset(x_train, y_train, batch_size, True, seed, cfg)

    val_ds = make_dataset(x_val, y_val, batch_size, False, seed)

    test_ds = make_dataset(x_test, y_test, batch_size, False, seed)

    # Class weight hanya bila diminta; saat memakai ROS/SMOTE tidak dipakai agar tidak dihitung dua kali.
    class_weights = None

    if cfg.get("use_class_weight", False) and imbalance == "none":
        weights = compute_class_weight(
            class_weight="balanced", classes=np.arange(len(class_names)), y=y_train
        )
        class_weights = {i: float(weight) for i, weight in enumerate(weights)}

    # Info preprocessing untuk aplikasi.
    with open(
        prep_dir / f"{args.scenario}_preprocess.json", "w", encoding="utf-8"
    ) as f:
        json.dump(
            {
                "scenario": args.scenario,
                "class_names": class_names,
                "image_size": image_size,
                "minmax_scaler": "scaler.joblib",
                "use_pca": use_pca,
                "pca_file": f"{args.scenario}_pca.joblib" if use_pca else None,
                "imbalance": imbalance,
                **pca_info,
            },
            f,
            indent=2,
        )

    # Membangun model berdasarkan konfigurasi skenario.
    model = build_model(cfg, len(class_names), image_size)

    model.summary()

    # Callback untuk menghentikan training dan menyimpan model terbaik.
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=cfg.get("patience", 6),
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
    ]

    # Menjalankan proses training.
    print(f"\nMemulai training {args.scenario}...")

    start_training = time.perf_counter()

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=int(cfg.get("epochs", 30)),
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    training_seconds = time.perf_counter() - start_training

    print(f"\nWaktu training: {training_seconds:.2f} detik")

    # Menyimpan grafik accuracy dan loss.
    save_training_curves(history, plot_dir, args.scenario)

    # Warm-up prediksi tidak dihitung dalam waktu testing.
    first_test_batch = next(iter(test_ds))[0][:1]

    model.predict(first_test_batch, verbose=0)

    # Mengukur waktu pengujian model.
    start_testing = time.perf_counter()

    probabilities = model.predict(test_ds, verbose=0)

    testing_seconds = time.perf_counter() - start_testing

    print(f"Waktu testing: {testing_seconds:.2f} detik")

    # Menghitung seluruh metrik evaluasi.
    metrics = evaluate_multiclass(
        y_test,
        probabilities,
        class_names,
        metric_dir,
        scenario_name=args.scenario,
        testing_seconds=testing_seconds,
    )

    metrics["training_seconds"] = float(training_seconds)

    metrics["class_weights"] = class_weights
    metrics["use_pca"] = use_pca
    metrics["imbalance"] = imbalance
    metrics["preprocessing_seconds"] = float(preprocessing_seconds)
    metrics["train_class_counts_before"] = dict(zip(class_names, counts_before))
    metrics["train_class_counts_after"] = dict(zip(class_names, counts_after))
    metrics.update(pca_info)

    # Menyimpan hasil evaluasi akhir.
    with open(metric_dir / f"{args.scenario}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    # Menyimpan model akhir.
    model.save(model_dir / f"{args.scenario}_final.keras")

    print(f"\nTRAINING {args.scenario} SELESAI")

    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
