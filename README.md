# Proyek UAS CNN – Rice Leaf Disease (Bagian Isna)

Paket ini menyiapkan pipeline audit/preprocessing, split data 80:20, penanganan imbalance, kode evaluasi multiclass, dan training skenario S1–S2.

## 1. Isi dataset yang diperiksa

Arsip yang dikirim berisi 5.932 file gambar dalam empat folder kelas:
- Bacterialblight: 1.584
- Brownspot: 1.600
- Blast: 1.440
- Tungro: 1.308

Pemeriksaan byte-identical menemukan 1.138 file duplikat dan 0 gambar rusak. Setelah deduplikasi, jumlah unik yang terhitung:
- Bacterialblight: 1.326
- Brownspot: 1.200
- Blast: 960
- Tungro: 1.308
- Total unik: 4.794

Angka ini adalah hasil pemeriksaan arsip yang kamu kirim. Script akan menghitung ulang ketika dijalankan.

## 2. Persiapan folder

Arsip dataset asli disertakan di `data/raw/dataset.zip`. Ekstrak arsip tersebut ke folder `data/raw/` (bukan ke `data/raw/dataset/`), sehingga terbentuk `data/raw/dataset/`.

Pastikan bentuk folder seperti:
```
data/raw/dataset/
  Bacterialblight/
  Blast/
  Brownspot/
  Tungro/
```
Jika hasil ekstrak menghasilkan folder bertingkat `dataset/dataset/<kelas>`, pindahkan empat folder kelas ke `data/raw/dataset/` atau sesuaikan argumen `--data-dir`.

## 3. Instalasi (Windows)

Disarankan Python 3.11 atau 3.12 untuk kompatibilitas TensorFlow yang lebih luas. Buka terminal pada folder proyek:
```
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
Jika perintah `py -3.11` tidak tersedia, pasang Python 3.11 terlebih dahulu. Untuk training yang lebih ringan, Google Colab dapat digunakan.

## 4. Jalankan audit, deduplikasi, dan split

```
python src/01_audit_and_split.py --data-dir data/raw/dataset --out-dir metadata --test-size 0.20 --seed 42
```

Script:
- memeriksa file gambar yang bisa dibaca;
- menghapus duplikat identik dari manifest (file asli tidak dihapus);
- menghentikan proses jika duplikat identik ditemukan lintas kelas;
- membagi gambar unik secara stratified 80% training dan 20% testing;
- menghasilkan CSV manifest dan grafik distribusi.

File hasil:
- `metadata/audit_all_images.csv`
- `metadata/invalid_images.csv`
- `metadata/cross_class_duplicate_conflicts.csv`
- `metadata/clean_manifest.csv`
- `metadata/split_manifest.csv`
- `metadata/class_distribution.csv`
- `outputs/plots/class_distribution_split.png`

## 5. Preprocessing, PCA, dan imbalance (versi revisi)

Alur per skenario (`src/preprocess.py`, dipanggil `src/train_scenario.py`):

1. Baca gambar dari manifest, RGB, resize 128×128 (path di manifest dicari ulang sebagai `--data-dir/<kelas>/<file>`).
2. **MinMaxScaler**: piksel 0–255 menjadi 0–1. Disimpan di `outputs/preprocessing/scaler.joblib`.
3. **PCA** (bila `use_pca: true`): gambar diratakan menjadi satu baris angka, PCA dengan 95% varians (di-fit hanya dari data training), lalu `inverse_transform` kembali menjadi gambar sebelum masuk CNN. Objek disimpan di `outputs/preprocessing/<S>_pca.joblib`.
4. **Imbalance** (`imbalance: none | ros | smote`): hanya diterapkan pada data training, kelas dinaikkan ke jumlah kelas mayoritas (Blast adalah kelas paling sedikit: 768 dari 3.835 data training). Validation dan testing tidak diubah. Bila ROS/SMOTE dipakai, `class_weight` tidak dipakai.
5. **Augmentasi** (hanya training): flip horizontal/vertikal, rotasi, zoom, kecerahan, kontras, saturasi, hue, dan blur acak, agar model tidak terlalu terikat gaya foto dataset.

File `outputs/preprocessing/<S>_preprocess.json` mencatat urutan kelas, ukuran gambar, dan pengaturan PCA untuk aplikasi.

### Memakai model di aplikasi

```python
import joblib, tensorflow as tf
from preprocess import preprocess_image

scaler = joblib.load("outputs/preprocessing/scaler.joblib")
pca = joblib.load("outputs/preprocessing/S2_pca.joblib")   # None bila skenario tanpa PCA
model = tf.keras.models.load_model("outputs/models/S2_best.keras")
probs = model.predict(preprocess_image("foto.jpg", 128, scaler, pca))
```

Input model sudah berskala 0–1 (tidak ada layer Rescaling), jadi wajib lewat `preprocess_image`.

## 6. Skenario Isna (S1 dan S2)

Konfigurasi awal ada di `configs/scenarios.json`. S1 = baseline, S2 = PCA, keduanya memakai arsitektur S6 lama agar yang dibandingkan hanya pengaruh PCA/imbalance. **Naisya bertanggung jawab merancang enam skenario kelompok**, jadi sebelum eksperimen resmi, samakan konfigurasi S1/S2 dengan rancangan final Naisya. Jangan mengklaim konfigurasi sementara ini sebagai rancangan final kelompok tanpa persetujuan.

Jalankan:
```
python src/train_scenario.py --scenario S1 --data-dir data/raw/dataset
python src/train_scenario.py --scenario S2 --data-dir data/raw/dataset
# atau sekaligus:
python src/train_all_scenarios.py --scenarios S1 S2
```
Training menggunakan Custom CNN empat blok konvolusi, Batch Normalization, MaxPooling, Global Average Pooling, Dense, Dropout, dan Softmax. Model terbaik dan model final disimpan dalam format `.keras`.

## 7. Metrik evaluasi bersama

`src/evaluation.py` menyediakan fungsi `evaluate_multiclass()` untuk:
- Accuracy
- Precision macro
- Recall macro
- F1-score macro (tambahan)
- AUC-ROC macro One-vs-Rest
- classification report per kelas
- confusion matrix
- ROC curve per kelas

Fungsi `save_training_curves()` membuat grafik accuracy dan loss. Script training juga mencatat waktu training dan waktu inferensi pada keseluruhan testing set.

Anggota lain dapat menyalin `src/evaluation.py` ke proyeknya dan memanggil fungsi evaluasi dengan label aktual serta probabilitas softmax model masing-masing. Urutan `class_names` harus sama dengan urutan neuron output model.

## 8. Hasil yang dikumpulkan Isna

Setelah script dijalankan:
- pipeline preprocessing dan file manifest;
- grafik distribusi kelas;
- `evaluation.py`;
- model S1 dan S2;
- training log;
- grafik accuracy/loss S1 dan S2;
- metrik JSON, classification report, confusion matrix, dan ROC curve;
- catatan waktu training dan testing.

## 9. Catatan validitas eksperimen

- Split dilakukan setelah deduplikasi untuk mencegah gambar identik tersebar pada train dan test.
- Augmentasi hanya diterapkan pada training.
- Testing set tidak digunakan sebagai validation set untuk pemilihan model dalam eksperimen final. Untuk penelitian yang lebih ketat, sisihkan validation set dari training (misalnya 10–15% dari training) dan pertahankan test set hanya untuk evaluasi akhir. Pada script awal ini `test_ds` dipakai sebagai `validation_data` selama training; untuk hasil laporan final yang tidak bias, ubah menjadi validation split terpisah sebelum pengambilan nilai final pada test set. Jangan melaporkan skor test yang sudah dipakai berulang kali untuk pemilihan epoch sebagai estimasi independen.
- Pastikan semua anggota memakai manifest/split yang sama dan preprocessing identik.
