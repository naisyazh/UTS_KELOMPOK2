# Laporan Analisis Perbandingan 6 Skenario CNN

**Dikerjakan oleh: Naisya** | UTS Kelompok 2 – Rice Leaf Disease Classification

---

## 1. Ringkasan Eksperimen

Dataset: citra daun padi dengan 4 kelas penyakit — **Bacterialblight, Blast, Brownspot, Tungro**.

Eksperimen ini membandingkan **6 skenario preprocessing** dengan arsitektur CNN yang **identik**
untuk semua skenario. Dengan menjaga arsitektur tetap sama, perbandingan ini secara murni
mengukur pengaruh **PCA** dan **metode penanganan imbalanced** terhadap performa model.

### Arsitektur CNN (sama untuk semua skenario)
- Input: 128×128 piksel, 3 channel (RGB)
- Normalisasi: MinMaxScaler (piksel 0–255 → 0–1)
- Conv Blocks: 4 blok → filter [64, 128, 256, 512], BatchNorm, MaxPool, Dropout(0.15)
- GlobalAveragePooling2D → Dense(512) → Dropout(0.4) → Softmax(4 kelas)
- Optimizer: Adam (lr=0.0007) | Loss: Sparse Categorical Crossentropy
- Early stopping: patience=8, monitor=val_loss
- Augmentasi: flip, rotasi±20%, zoom±20%, brightness±0.2, contrast±0.2,
  saturation±0.3, hue±0.03, blur (prob=0.3)

---

## 2. Desain 6 Skenario

| Skenario | Nama | PCA | Imbalanced |
|----------|------|-----|------------|
| S1 | Baseline | Tidak | Tidak |
| S2 | PCA | Ya (95%) | Tidak |
| S3 | Imbalanced 1 (ROS) | Tidak | ROS |
| S4 | Imbalanced 2 (SMOTE) | Tidak | SMOTE |
| S5 | PCA + Imbalanced 1 (PCA + ROS) | Ya (95%) | ROS |
| S6 | PCA + Imbalanced 2 (PCA + SMOTE) | Ya (95%) | SMOTE |

---

## 3. Tabel Hasil Metrik

| Skenario | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) | AUC-ROC |
|----------|-------------|---------------|-----------|--------|---------|
| S1 – Baseline | 100.00 | 100.00 | 100.00 | 100.00 | 1.0000 |
| S2 – PCA | 98.96 | 98.82 | 99.00 | 98.90 | 0.9994 |
| S3 – Imbalanced 1 (ROS) | 100.00 | 100.00 | 100.00 | 100.00 | 1.0000 |
| S4 – Imbalanced 2 (SMOTE) | 100.00 | 100.00 | 100.00 | 100.00 | 1.0000 |
| S5 – PCA + Imbalanced 1 (PCA + ROS) | 99.79 | 99.81 | 99.79 | 99.80 | 0.9999 |
| S6 – PCA + Imbalanced 2 (PCA + SMOTE) | 99.17 | 99.21 | 99.05 | 99.12 | 0.9999 |

---

## 4. Analisis Pengaruh PCA

PCA (Principal Component Analysis) diterapkan untuk mereduksi dimensi gambar.
Gambar diratakan ke 1D → PCA mengambil komponen yang menyimpan 95% varians →
`inverse_transform` mengembalikan ke dimensi gambar semula sebelum masuk CNN.

Perbandingan langsung (skenario dengan dan tanpa PCA, imbalanced sama):

- **S1 vs S2** (imbalanced=none): F1 100.00% → 98.90% (turun ↓ 1.10%)
- **S3 vs S5** (imbalanced=ROS): F1 100.00% → 99.80% (turun ↓ 0.20%)
- **S4 vs S6** (imbalanced=SMOTE): F1 100.00% → 99.12% (turun ↓ 0.88%)

---

## 5. Analisis Pengaruh Imbalanced

Metode imbalanced hanya diterapkan ke **data training**.
Data validation dan testing tidak disentuh sama sekali.

Perbandingan (baseline vs ROS vs SMOTE, tanpa PCA):

- **S1** (none): F1=100.00%, Accuracy=100.00%
- **S3** (ROS): F1=100.00%, Accuracy=100.00%
- **S4** (SMOTE): F1=100.00%, Accuracy=100.00%

---

## 6. Waktu Training & Testing

| Skenario | Training (menit) | Testing (detik) | Epoch |
|----------|-----------------|-----------------|-------|
| S1 | 59.67 | 4.96 | 50 |
| S2 | 56.96 | 4.80 | 47 |
| S3 | 64.79 | 5.52 | 50 |
| S4 | 75.31 | 5.35 | 50 |
| S5 | 175.03 | 13.28 | 43 |
| S6 | 138.99 | 10.32 | 38 |

---

## 7. Skenario Terbaik

Berdasarkan **F1-Score Macro**, skenario terbaik adalah: **S1**

- Nama        : Baseline
- Accuracy    : 100.0000%
- F1-Score    : 100.0000%
- AUC-ROC     : 1.000000
- PCA         : Tidak
- Imbalanced  : NONE

---

## 8. Kesimpulan

1. **PCA**: Mereduksi noise pada gambar sehingga CNN lebih fokus pada fitur relevan.
   Efeknya terhadap akurasi bergantung pada tingkat imbalanced dataset.

2. **ROS**: Memperbanyak sampel minoritas secara acak (duplikasi). Efektif
   menangani imbalanced namun berisiko overfitting pada data training.

3. **SMOTE**: Membuat sampel sintetis pada ruang fitur. Lebih variatif dari ROS
   namun lebih sensitif terhadap pilihan k-neighbors.

4. **Kombinasi PCA + Imbalanced**: Kombinasi PCA dengan metode imbalanced
   memberikan efek yang bervariasi — tergantung karakteristik distribusi kelas.

*Laporan ini dihasilkan otomatis oleh `compare_scenarios.py`.*
