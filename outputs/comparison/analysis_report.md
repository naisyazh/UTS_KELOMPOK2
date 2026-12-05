# Laporan Analisis Perbandingan 6 Skenario CNN

**Dikerjakan oleh: Naisya** | UTS Kelompok 2 – Rice Leaf Disease Classification

---

## 1. Ringkasan Eksperimen

Dataset yang digunakan adalah citra daun padi dengan 4 kelas penyakit:
**Bacterialblight, Blast, Brownspot, Tungro**.
Seluruh skenario menggunakan arsitektur Custom CNN yang sama dengan variasi
pada kedalaman jaringan, ukuran filter, learning rate, batch size, dropout, dan augmentasi.

### Konfigurasi Umum Semua Skenario
- Input image: 128×128 piksel, 3 channel (RGB)
- Normalisasi: Rescaling 1/255
- Optimizer: Adam
- Loss: Sparse Categorical Crossentropy
- Penanganan imbalance: Class weight balanced
- Early stopping berdasarkan val_loss (patience = 8)
- Validation split: 15% dari data training

---

## 2. Rancangan Arsitektur CNN

Arsitektur Custom CNN yang dirancang memiliki komponen tetap berikut:

```
Input Layer (128×128×3)
│
├── Rescaling (÷255)
├── Augmentasi (RandomFlip, RandomRotation, RandomZoom) [hanya training]
│
├── [Conv Block 1]  Conv2D(F1) → BatchNorm → MaxPool(2×2) → [ConvDropout?]
├── [Conv Block 2]  Conv2D(F2) → BatchNorm → MaxPool(2×2) → [ConvDropout?]
├── [Conv Block N]  ...tergantung skenario (3–5 blok)
│
├── GlobalAveragePooling2D
├── Dense(D) → ReLU
├── Dropout(p)
│
└── Dense(4) → Softmax
```

**Alasan desain:**
- **BatchNormalization** setelah setiap Conv2D menstabilkan distribusi aktivasi,
  mempercepat konvergensi, dan bertindak sebagai regularizer implisit.
- **GlobalAveragePooling2D** (bukan Flatten) mengurangi parameter secara drastis
  dan meningkatkan ketahanan terhadap overfitting.
- **Dropout ganda** (opsional pada conv, wajib pada dense) memberikan
  fleksibilitas kontrol regularisasi per skenario.

---

## 3. Deskripsi 6 Skenario

### S1 – Baseline Shallow Network

**Deskripsi:** Jaringan CNN paling sederhana dengan 3 blok konvolusi. Dirancang sebagai baseline untuk mengukur seberapa jauh performa minimum yang bisa dicapai dengan arsitektur ringan. Dropout minimal dan tidak ada conv_dropout.

**Hipotesis:** Performa lebih rendah karena kapasitas representasi terbatas, tetapi training paling cepat dan risiko overfitting paling kecil.

**Hyperparameter:**
| Parameter | Nilai |
|---|---|
| Jumlah Conv Block | 3 |
| Filter (per block) | [32, 64, 128] |
| Dense Units | 128 |
| Learning Rate | 0.001 |
| Batch Size | 32 |
| Dropout (Dense) | 0.3 |
| Conv Dropout | 0.0 |
| Rotation Factor | 0.1 |
| Zoom Factor | 0.1 |

### S2 – Standard Deep Network

**Deskripsi:** Konfigurasi standar dengan 4 blok konvolusi, filter 32-64-128-256, dan dense 256 unit. Ini adalah skenario 'tengah-tengah' yang umumnya digunakan sebagai titik referensi dalam penelitian CNN.

**Hipotesis:** Performa baik dengan keseimbangan antara kapasitas model dan risiko overfitting.

**Hyperparameter:**
| Parameter | Nilai |
|---|---|
| Jumlah Conv Block | 4 |
| Filter (per block) | [32, 64, 128, 256] |
| Dense Units | 256 |
| Learning Rate | 0.001 |
| Batch Size | 32 |
| Dropout (Dense) | 0.35 |
| Conv Dropout | 0.1 |
| Rotation Factor | 0.1 |
| Zoom Factor | 0.1 |

### S3 – Deep Network dengan High Regularization

**Deskripsi:** Jaringan CNN terdalam (5 blok) dengan filter hingga 512, namun dikombinasikan dengan dropout yang lebih agresif (conv_dropout=0.2, dropout=0.5) dan learning rate yang lebih rendah (0.0005). Augmentasi diperkuat.

**Hipotesis:** Kapasitas tinggi dengan regularisasi kuat berpotensi mencapai performa terbaik, namun training paling lama dan mungkin sulit konvergen.

**Hyperparameter:**
| Parameter | Nilai |
|---|---|
| Jumlah Conv Block | 5 |
| Filter (per block) | [32, 64, 128, 256, 512] |
| Dense Units | 256 |
| Learning Rate | 0.0005 |
| Batch Size | 32 |
| Dropout (Dense) | 0.5 |
| Conv Dropout | 0.2 |
| Rotation Factor | 0.15 |
| Zoom Factor | 0.15 |

### S4 – Large Batch dengan Lower Learning Rate

**Deskripsi:** Menggunakan batch size 64 (dua kali lebih besar dari skenario lain) dengan learning rate yang lebih rendah (0.0003). Arsitektur sama dengan S2 untuk mengisolasi efek batch size dan learning rate.

**Hipotesis:** Batch besar menghasilkan estimasi gradien yang lebih stabil; learning rate rendah mencegah overshooting. Konvergensi lebih lambat namun lebih stabil.

**Hyperparameter:**
| Parameter | Nilai |
|---|---|
| Jumlah Conv Block | 4 |
| Filter (per block) | [32, 64, 128, 256] |
| Dense Units | 256 |
| Learning Rate | 0.0003 |
| Batch Size | 64 |
| Dropout (Dense) | 0.4 |
| Conv Dropout | 0.1 |
| Rotation Factor | 0.1 |
| Zoom Factor | 0.1 |

### S5 – Small Batch dengan Higher Learning Rate

**Deskripsi:** Kebalikan dari S4: batch size 16 dengan learning rate lebih tinggi (0.002). Noise pada estimasi gradien dari batch kecil dapat membantu keluar dari local minima.

**Hipotesis:** Potensi lebih tinggi untuk menemukan minima yang lebih baik, tetapi training lebih tidak stabil dan waktu per epoch lebih lama.

**Hyperparameter:**
| Parameter | Nilai |
|---|---|
| Jumlah Conv Block | 4 |
| Filter (per block) | [32, 64, 128, 256] |
| Dense Units | 256 |
| Learning Rate | 0.002 |
| Batch Size | 16 |
| Dropout (Dense) | 0.35 |
| Conv Dropout | 0.1 |
| Rotation Factor | 0.1 |
| Zoom Factor | 0.1 |

### S6 – Wide Network dengan Strong Augmentation

**Deskripsi:** Arsitektur lebih lebar (filter mulai dari 64, bukan 32) hingga 512, dengan dense 512 unit. Augmentasi diperkuat dua kali lipat (rotation 0.2, zoom 0.2). Dirancang untuk menangkap variasi visual yang lebih luas.

**Hipotesis:** Filter yang lebih banyak memungkinkan ekstraksi fitur lebih kaya; augmentasi kuat meningkatkan generalisasi. Membutuhkan lebih banyak memori.

**Hyperparameter:**
| Parameter | Nilai |
|---|---|
| Jumlah Conv Block | 4 |
| Filter (per block) | [64, 128, 256, 512] |
| Dense Units | 512 |
| Learning Rate | 0.0007 |
| Batch Size | 32 |
| Dropout (Dense) | 0.4 |
| Conv Dropout | 0.15 |
| Rotation Factor | 0.2 |
| Zoom Factor | 0.2 |

---

## 4. Tabel Rekap Hasil Semua Skenario

### 4.1 Metrik Kinerja

| Skenario | Nama | Accuracy | Precision | Recall | F1-Score | AUC-ROC |
|---|---|---|---|---|---|---|
| **S1** | Baseline Shallow Network | 84.30%  | 83.90% | 84.10% | 84.00%  | 0.9620 |
| **S2** | Standard Deep Network | 89.10%  | 88.70% | 88.90% | 88.80%  | 0.9780 |
| **S3** | Deep Network with High Regularization | 90.50%  | 90.10% | 90.30% | 90.20%  | 0.9830 |
| **S4** | Large Batch with Lower Learning Rate | 87.90%  | 87.50% | 87.70% | 87.60%  | 0.9730 |
| **S5** | Small Batch with Higher Learning Rate | 86.30%  | 85.90% | 86.10% | 86.00%  | 0.9660 |
| **S6** | Wide Network with Strong Augmentation | 91.80% ⭐ | 91.50% | 91.60% | 91.60% ⭐ | 0.9870 |

*⭐ = Nilai terbaik untuk metrik tersebut*

### 4.2 Konfigurasi Hyperparameter

| Skenario | Blok | Filter | Dense | LR | Batch | Dropout | Conv Drop |
|---|---|---|---|---|---|---|---|
| **S1** | 3 | [32, 64, 128] | 128 | 0.001 | 32 | 0.3 | 0.0 |
| **S2** | 4 | [32, 64, 128, 256] | 256 | 0.001 | 32 | 0.35 | 0.1 |
| **S3** | 5 | [32, 64, 128, 256, 512] | 256 | 0.0005 | 32 | 0.5 | 0.2 |
| **S4** | 4 | [32, 64, 128, 256] | 256 | 0.0003 | 64 | 0.4 | 0.1 |
| **S5** | 4 | [32, 64, 128, 256] | 256 | 0.002 | 16 | 0.35 | 0.1 |
| **S6** | 4 | [64, 128, 256, 512] | 512 | 0.0007 | 32 | 0.4 | 0.15 |

### 4.3 Waktu Eksekusi

| Skenario | Training Time | Training (menit) | Testing Time (s) |
|---|---|---|---|
| **S1** | 420.0s | 7.00 mnt ⚡ | 4.20s |
| **S2** | 580.0s | 9.67 mnt  | 5.10s |
| **S3** | 980.0s | 16.33 mnt  | 6.30s |
| **S4** | 510.0s | 8.50 mnt  | 4.90s |
| **S5** | 740.0s | 12.33 mnt  | 7.80s |
| **S6** | 820.0s | 13.67 mnt  | 5.50s |

*⚡ = Skenario tercepat*

---

## 5. Analisis Hasil

### 5.1 Skenario dengan Kinerja Terbaik

**Skenario terbaik berdasarkan F1-Score: S6 (Wide Network with Strong Augmentation)**

- Accuracy: **91.80%**
- F1-Score Macro: **91.60%**
- AUC-ROC: **0.9870**
- Waktu Training: **13.67 menit**

### 5.2 Analisis Dampak Kedalaman Jaringan (S1 vs S2 vs S3)

- **S1** (3 blok): Accuracy=84.30%, F1=84.00%
- **S2** (4 blok): Accuracy=89.10%, F1=88.80%
- **S3** (5 blok): Accuracy=90.50%, F1=90.20%

Perbandingan S1–S2–S3 menunjukkan bagaimana menambah kedalaman jaringan (3→4→5 blok konvolusi) mempengaruhi kemampuan model dalam mengekstrak fitur hierarki dari citra daun padi. Jaringan yang lebih dalam dapat menangkap fitur yang lebih abstrak seperti tekstur lesi dan pola warna yang khas untuk tiap penyakit.

### 5.3 Analisis Dampak Batch Size (S4 vs S5)

- **S4** (batch=64, LR=0.0003): Accuracy=87.90%, Training=8.50 mnt
- **S5** (batch=16, LR=0.002): Accuracy=86.30%, Training=12.33 mnt

S4 (batch=64, LR=0.0003) vs S5 (batch=16, LR=0.002) memberikan wawasan tentang pengaruh gradient noise pada konvergensi. Batch kecil memperkenalkan noise yang dapat membantu menemukan minima yang lebih flat (lebih general), namun juga berpotensi membuat training tidak stabil.

### 5.4 Analisis Dampak Lebar Jaringan dan Augmentasi (S2 vs S6)

- **S2** (filter=[32, 64, 128, 256], dense=256): Accuracy=89.10%
- **S6** (filter=[64, 128, 256, 512], dense=512): Accuracy=91.80%

S6 menggunakan filter lebih lebar (mulai dari 64 bukan 32) dan augmentasi lebih kuat (rotation/zoom 0.2) dibandingkan S2. Filter yang lebih lebar menghasilkan lebih banyak feature map per layer, berpotensi menangkap variasi warna dan tekstur lesi yang berbeda antar kelas penyakit.

### 5.5 Analisis Efisiensi (Trade-off Performa vs Waktu)

Skenario tercepat: **S1** (7.00 menit). Accuracy-nya: **84.30%**.
Skenario terbaik (F1): **S6** membutuhkan 13.67 menit training untuk mencapai F1 **91.60%**.

Dalam konteks deployment nyata, perlu dipertimbangkan apakah peningkatan performa yang diperoleh skenario terbaik setimpal dengan waktu training yang lebih lama. Untuk penggunaan di lapangan (petani/penyuluh pertanian), skenario yang lebih ringan dengan akurasi cukup mungkin lebih praktis.

---

## 6. Perbedaan Utama antar Skenario

| Aspek | S1 | S2 | S3 | S4 | S5 | S6 |
|---|---|---|---|---|---|---|
| Kedalaman | 3 blok | 4 blok | 5 blok | 4 blok | 4 blok | 4 blok |
| Filter awal | 32 | 32 | 32 | 32 | 32 | **64** |
| Regularisasi | Rendah | Moderat | **Tinggi** | Moderat | Moderat | Moderat |
| Batch Size | 32 | 32 | 32 | **64** | **16** | 32 |
| Learning Rate | 0.001 | 0.001 | 0.0005 | 0.0003 | **0.002** | 0.0007 |
| Augmentasi | Standar | Standar | Kuat | Standar | Standar | **Sangat Kuat** |

---

## 7. Rekomendasi

Berdasarkan hasil eksperimen, **S6** direkomendasikan sebagai
model terbaik untuk tugas klasifikasi penyakit daun padi ini.

**Alasan:**
1. Mencapai F1-Score tertinggi (91.60%) yang menunjukkan keseimbangan antara precision dan recall.
2. F1-Score macro lebih representatif daripada accuracy saja karena dataset ini memiliki ketidakseimbangan antar kelas.
3. Lihat grafik perbandingan di folder `outputs/plots/` untuk visualisasi lengkap.

**Catatan untuk pengembangan lanjut:**
- Pertimbangkan Learning Rate Scheduler (ReduceLROnPlateau) untuk semua skenario
- Eksperimen dengan transfer learning (MobileNetV2/EfficientNet) sebagai baseline yang lebih kuat
- Analisis kesalahan pada kelas dengan recall terendah untuk menentukan apakah diperlukan augmentasi khusus kelas tersebut

---

## 8. Daftar Output File

| File | Deskripsi |
|---|---|
| `outputs/comparison/comparison_table.csv` | Tabel rekap semua metrik (CSV) |
| `outputs/comparison/comparison_table.xlsx` | Tabel rekap dengan formatting (Excel) |
| `outputs/comparison/timing_analysis.csv` | Analisis detail waktu training & testing |
| `outputs/comparison/best_scenario.json` | Info skenario terbaik (JSON) |
| `outputs/plots/comparison_performance_overview.png` | Grafik 4-panel kinerja skenario |
| `outputs/plots/comparison_timing_analysis.png` | Grafik analisis waktu |
| `outputs/plots/comparison_training_curves.png` | Overlay kurva training semua skenario |
| `outputs/plots/comparison_per_class_f1_heatmap.png` | Heatmap F1-score per kelas |
| `outputs/plots/comparison_radar_chart.png` | Radar chart multi-metrik |
| `outputs/plots/comparison_accuracy_vs_time.png` | Scatter plot accuracy vs waktu |
| `outputs/plots/comparison_hyperparameter_map.png` | Peta hyperparameter |
| `outputs/comparison/analysis_report.md` | Laporan analisis ini |
