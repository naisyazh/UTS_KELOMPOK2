# Preprocessing bersama: MinMaxScaler, PCA, penanganan imbalance, dan augmentasi.
#
# Fungsi di file ini juga dipakai aplikasi (lihat preprocess_image) supaya
# preprocessing saat inferensi sama persis dengan saat training.

from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler


# ---------------------------------------------------------------------------
# Membaca gambar
# ---------------------------------------------------------------------------

def resolve_path(path, label, data_dir):
    """Manifest menyimpan path absolut dari komputer pembuat split.
    Di sini path dicari ulang sebagai <data_dir>/<kelas>/<nama_file>."""
    candidate = Path(data_dir) / label / Path(str(path).replace("\\", "/")).name
    if candidate.exists():
        return candidate
    if Path(path).exists():
        return Path(path)
    raise FileNotFoundError(
        f"Gambar tidak ditemukan: {candidate}. Periksa argumen --data-dir."
    )


def load_image(path, image_size):
    """Baca satu gambar -> array float32 (H, W, 3) berskala 0-255."""
    with Image.open(path) as img:
        img = img.convert("RGB").resize((image_size, image_size), Image.BILINEAR)
        return np.asarray(img, dtype=np.float32)


def load_images(frame, data_dir, image_size):
    """Baca semua gambar di manifest -> array (N, H, W, 3) berskala 0-255."""
    images = np.empty((len(frame), image_size, image_size, 3), dtype=np.float32)
    for i, (path, label) in enumerate(zip(frame["path"], frame["label"])):
        images[i] = load_image(resolve_path(path, label, data_dir), image_size)
    return images


# ---------------------------------------------------------------------------
# MinMaxScaler (piksel 0-255 -> 0-1)
# ---------------------------------------------------------------------------

def make_scaler():
    """MinMaxScaler global untuk piksel.

    Scaler di-fit pada batas tetap piksel (0 dan 255), bukan per-posisi piksel
    dari data training. Hasilnya x/255 sehingga foto dari luar dataset tidak
    terpotong oleh min/max training. Objek ini bisa disimpan dengan joblib.
    """
    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    scaler.fit(np.array([[0.0], [255.0]]))
    return scaler


def scale_images(images, scaler):
    shape = images.shape
    scaled = scaler.transform(images.reshape(-1, 1)).reshape(shape)
    return np.clip(scaled, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# PCA pada gambar
# ---------------------------------------------------------------------------

def fit_pca(train_images, variance=0.95, seed=42):
    """Fit PCA pada data training saja.

    Gambar diratakan jadi satu baris angka (H*W*3), lalu PCA mengambil
    komponen yang cukup untuk menyimpan `variance` (mis. 0.95) informasi.
    """
    flat = train_images.reshape(len(train_images), -1)
    pca = PCA(n_components=variance, svd_solver="full", random_state=seed)
    pca.fit(flat)
    return pca


def apply_pca(images, pca):
    """Gambar -> baris angka -> PCA -> inverse_transform -> gambar lagi."""
    shape = images.shape
    flat = images.reshape(len(images), -1)
    restored = pca.inverse_transform(pca.transform(flat))
    return np.clip(restored, 0.0, 1.0).reshape(shape).astype(np.float32)


# ---------------------------------------------------------------------------
# Penanganan imbalance (hanya untuk data training)
# ---------------------------------------------------------------------------

def balance_training_data(images, labels, method, seed=42):
    """Terapkan ROS atau SMOTE. Panggil hanya dengan data training.

    method: "none" | "ros" | "smote"
    Semua kelas dinaikkan ke jumlah kelas mayoritas.
    """
    method = (method or "none").lower()
    if method == "none":
        return images, labels

    from imblearn.over_sampling import RandomOverSampler, SMOTE

    if method == "ros":
        sampler = RandomOverSampler(random_state=seed)
    elif method == "smote":
        sampler = SMOTE(random_state=seed, k_neighbors=5)
    else:
        raise ValueError(f"Metode imbalance tidak dikenal: {method}")

    shape = images.shape[1:]
    flat = images.reshape(len(images), -1)
    flat_res, labels_res = sampler.fit_resample(flat, labels)
    images_res = np.clip(flat_res, 0.0, 1.0).reshape((-1,) + shape).astype(np.float32)
    return images_res, labels_res.astype(labels.dtype)


# ---------------------------------------------------------------------------
# Augmentasi (hanya pipeline training)
# ---------------------------------------------------------------------------

def _gaussian_blur(image, sigma):
    kernel_size = 5
    ax = tf.range(-(kernel_size // 2), kernel_size // 2 + 1, dtype=tf.float32)
    kernel_1d = tf.exp(-(ax ** 2) / (2.0 * sigma ** 2))
    kernel_1d = kernel_1d / tf.reduce_sum(kernel_1d)
    kernel_2d = kernel_1d[:, None] * kernel_1d[None, :]
    kernel = tf.tile(kernel_2d[:, :, None, None], [1, 1, 3, 1])
    blurred = tf.nn.depthwise_conv2d(
        image[None], kernel, strides=[1, 1, 1, 1], padding="SAME"
    )
    return blurred[0]


def color_augment(cfg):
    """Augmentasi warna/kecerahan/kontras/blur per gambar (input 0-1)."""
    brightness = float(cfg.get("brightness", 0.2))
    contrast = float(cfg.get("contrast", 0.2))
    saturation = float(cfg.get("saturation", 0.3))
    hue = float(cfg.get("hue", 0.03))
    blur_prob = float(cfg.get("blur_prob", 0.3))

    def fn(image, label):
        image = tf.image.random_flip_left_right(image)
        image = tf.image.random_flip_up_down(image)
        if brightness > 0:
            image = tf.image.random_brightness(image, brightness)
        if contrast > 0:
            image = tf.image.random_contrast(image, 1 - contrast, 1 + contrast)
        if saturation > 0:
            image = tf.image.random_saturation(image, 1 - saturation, 1 + saturation)
        if hue > 0:
            image = tf.image.random_hue(image, hue)
        if blur_prob > 0:
            apply_blur = tf.random.uniform([]) < blur_prob
            sigma = tf.random.uniform([], 0.5, 1.5)
            image = tf.cond(apply_blur, lambda: _gaussian_blur(image, sigma), lambda: image)
        image = tf.clip_by_value(image, 0.0, 1.0)
        return image, label

    return fn


# ---------------------------------------------------------------------------
# Untuk aplikasi: preprocessing satu foto saat inferensi
# ---------------------------------------------------------------------------

def preprocess_image(path, image_size, scaler, pca=None):
    """Foto -> input model (1, H, W, 3), identik dengan saat training.

    Contoh:
        scaler = joblib.load("outputs/preprocessing/scaler.joblib")
        pca = joblib.load("outputs/preprocessing/S2_pca.joblib")  # None bila tanpa PCA
        x = preprocess_image("foto.jpg", 128, scaler, pca)
        probs = model.predict(x)
    """
    image = load_image(path, image_size)[None]
    image = scale_images(image, scaler)
    if pca is not None:
        image = apply_pca(image, pca)
    return image
