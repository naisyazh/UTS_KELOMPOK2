# ============================================================
# Uji model terbaik pada beberapa gambar data test
# Bagian Ocha: memastikan model yang dipakai Streamlit bekerja benar
# Jalankan dari folder proyek:  python src/test_best_model.py
# ============================================================
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data/dataset"          # folder berisi 4 folder kelas
OUT_DIR = ROOT / "outputs/app_test"
OUT_DIR.mkdir(parents=True, exist_ok=True)
IMAGE_SIZE = 128
CLASS_NAMES = ["Bacterialblight", "Blast", "Brownspot", "Tungro"]
JUMLAH_PER_KELAS = 3

# 1. Ambil model terbaik dan cara preprocessing-nya
best = json.loads((ROOT / "outputs/comparison/best_scenario.json").read_text())
scenario = best["best_scenario"]
model = tf.keras.models.load_model(ROOT / f"outputs/models/{scenario}_best.keras")
prep = json.loads((ROOT / f"outputs/preprocessing/{scenario}_preprocess.json").read_text())
pca = joblib.load(ROOT / "outputs/preprocessing" / prep["pca_file"]) if prep.get("use_pca") else None
print("Model terbaik:", scenario, "| PCA:", prep.get("use_pca"), "| Imbalanced:", prep.get("imbalance"))

# 2. Ambil 3 gambar data test per kelas (12 gambar)
df = pd.read_csv(ROOT / "metadata/split_manifest.csv")
test = (df[df["split"] == "test"].groupby("label").head(JUMLAH_PER_KELAS)
        .sort_values("label", kind="stable").reset_index(drop=True))
nama_file = test["path"].str.replace("\\", "/", regex=False).str.split("/").str[-1]
test["file"] = str(DATA_DIR) + "/" + test["label"] + "/" + nama_file


def baca(path):
    # Sama seperti src/preprocess.py: RGB, resize 128x128 bilinear, MinMaxScaler 0-255 -> 0-1
    gambar = Image.open(path).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    return np.asarray(gambar, dtype="float32") / 255.0


# 3. Prediksi semua gambar sekaligus
batch = np.stack(test["file"].map(baca).tolist())
masukan = batch
if pca is not None:
    rata = pca.inverse_transform(pca.transform(batch.reshape(len(batch), -1)))
    masukan = np.clip(rata, 0.0, 1.0).reshape(batch.shape).astype("float32")
peluang = model.predict(masukan, verbose=0)
test["prediksi"] = np.array(CLASS_NAMES)[np.argmax(peluang, axis=1)]
test["keyakinan (%)"] = (np.max(peluang, axis=1) * 100).round(2)
test["benar"] = test["label"] == test["prediksi"]

hasil = test[["label", "prediksi", "keyakinan (%)", "benar"]]
print(hasil.to_string(index=False))
print(f"\nBenar {hasil['benar'].sum()} dari {len(hasil)} gambar")
hasil.to_csv(OUT_DIR / "hasil_uji_model_terbaik.csv", index=False)

# 4. Simpan gambar hasil uji (4 baris x 3 kolom, satu baris per kelas)
grid = np.vstack([np.hstack(batch[0:3]), np.hstack(batch[3:6]),
                  np.hstack(batch[6:9]), np.hstack(batch[9:12])])
plt.figure(figsize=(7, 9))
plt.imshow(grid)
plt.axis("off")
plt.title(f"Uji model {scenario}: benar {hasil['benar'].sum()}/{len(hasil)}")
plt.tight_layout()
plt.savefig(OUT_DIR / "hasil_uji_model_terbaik.png")
print("Hasil disimpan di outputs/app_test/")