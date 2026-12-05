# Dokumentasi Tugas Naisya - UTS Kelompok 2

**Dikerjakan oleh: Naisya**

**Tugas Khusus:**
1. Merancang arsitektur Custom CNN dan 6 skenario dengan variasi hyperparameter
2. Membandingkan hasil 6 skenario: tabel rekap, analisis waktu, grafik perbandingan

---

## 📋 Daftar Isi

1. [Arsitektur Custom CNN](#1-arsitektur-custom-cnn)
2. [Rancangan 6 Skenario](#2-rancangan-6-skenario)
3. [Cara Menjalankan](#3-cara-menjalankan)
4. [Output yang Dihasilkan](#4-output-yang-dihasilkan)
5. [Interpretasi Hasil](#5-interpretasi-hasil)
6. [File-File Penting](#6-file-file-penting)

---

## 1. Arsitektur Custom CNN

### 1.1 Diagram Arsitektur

```
Input Layer (128×128×3)
│
├── Rescaling (÷255)                    # Normalisasi pixel 0-1
├── Data Augmentation*                   # Hanya pada training
│   ├── RandomFlip (horizontal)
│   ├── RandomRotation (faktor: 0.1-0.2)
│   └── RandomZoom (faktor: 0.1-0.2)
│
├── [Convolutional Block 1]
│   ├── Conv2D(F1, kernel=3×3, padding='same', ReLU)
│   ├── BatchNormalization
│   ├── MaxPooling2D(2×2)
│   └── [Dropout conv_dropout] *opsional
│
├── [Convolutional Block 2]
│   ├── Conv2D(F2, kernel=3×3, padding='same', ReLU)
│   ├── BatchNormalization
│   ├── MaxPooling2D(2×2)
│   └── [Dropout conv_dropout] *opsional
│
├── [Convolutional Block 3-5]           # Jumlah blok bervariasi 3-5
│   └── ... (struktur sama)
│
├── GlobalAveragePooling2D              # Reduksi dimensi tanpa flatten
│
├── Dense(D, ReLU)                      # Fully connected layer
├── Dropout(p)                          # Regularisasi wajib
│
└── Dense(4, Softmax)                   # Output: 4 kelas penyakit
```

### 1.2 Komponen Utama & Alasan Desain

| Komponen | Fungsi | Alasan |
|---|---|---|
| **BatchNormalization** | Normalisasi distribusi aktivasi per batch | Mempercepat konvergensi, stabilkan training, regularizer implisit |
| **GlobalAveragePooling2D** | Rata-rata spasial feature maps → 1 nilai per filter | Drastis kurangi parameter vs Flatten; anti-overfitting |
| **Dropout (Dense)** | Random set neuron=0 saat training | Regularisasi kuat, cegah co-adaptation |
| **Conv Dropout** | Dropout setelah conv block (opsional) | Regularisasi tambahan untuk model sangat dalam |
| **Data Augmentation** | Transformasi geometrik gambar training | Perbesar variasi data tanpa tambah gambar asli |

### 1.3 Hyperparameter Fleksibel

Arsitektur ini mendukung tuning 6 skenario melalui parameter berikut:

- **Kedalaman jaringan**: Jumlah conv blocks (3–5)
- **Lebar jaringan**: Jumlah filter per block (32-512)
- **Dense layer size**: 128–512 units
- **Learning rate**: 0.0003–0.002
- **Batch size**: 16–64
- **Dropout rate**: Dense (0.3–0.5), Conv (0.0–0.2)
- **Augmentation strength**: Rotation/zoom factor (0.1–0.2)

---

## 2. Rancangan 6 Skenario

### 2.1 Tabel Ringkas

| Skenario | Nama | Blok | Filter | Dense | LR | Batch | Dropout | Rot/Zoom | Fokus Eksperimen |
|---|---|---|---|---|---|---|---|---|---|
| **S1** | Baseline Shallow | 3 | [32,64,128] | 128 | 0.001 | 32 | 0.3/0.0 | 0.1/0.1 | Baseline ringan |
| **S2** | Standard Deep | 4 | [32,64,128,256] | 256 | 0.001 | 32 | 0.35/0.1 | 0.1/0.1 | Konfigurasi standar |
| **S3** | Deep + High Reg | 5 | [32,64,128,256,512] | 256 | 0.0005 | 32 | 0.5/0.2 | 0.15/0.15 | Kapasitas tinggi + regularisasi kuat |
| **S4** | Large Batch | 4 | [32,64,128,256] | 256 | 0.0003 | 64 | 0.4/0.1 | 0.1/0.1 | Efek batch size besar |
| **S5** | Small Batch | 4 | [32,64,128,256] | 256 | 0.002 | 16 | 0.35/0.1 | 0.1/0.1 | Efek batch size kecil + LR tinggi |
| **S6** | Wide + Strong Aug | 4 | [64,128,256,512] | 512 | 0.0007 | 32 | 0.4/0.15 | 0.2/0.2 | Filter lebar + augmentasi kuat |

### 2.2 Deskripsi Detail per Skenario

#### S1 – Baseline Shallow Network

**Deskripsi:**
Jaringan CNN paling sederhana dengan 3 blok konvolusi. Dirancang sebagai baseline untuk mengukur seberapa jauh performa minimum yang bisa dicapai dengan arsitektur ringan.

**Hipotesis:**
Performa lebih rendah karena kapasitas representasi terbatas, tetapi training paling cepat dan risiko overfitting paling kecil.

**Use case:**
Edge device, rapid prototyping, proof-of-concept.

---

#### S2 – Standard Deep Network

**Deskripsi:**
Konfigurasi standar dengan 4 blok konvolusi (32→64→128→256 filters). Ini adalah skenario "tengah-tengah" yang umumnya digunakan sebagai titik referensi dalam penelitian CNN untuk klasifikasi gambar 128×128.

**Hipotesis:**
Performa baik dengan keseimbangan antara kapasitas model dan risiko overfitting.

**Use case:**
Referensi utama untuk membandingkan skenario lain.

---

#### S3 – Deep Network dengan High Regularization

**Deskripsi:**
Jaringan CNN terdalam (5 blok) dengan filter hingga 512, namun dikombinasikan dengan dropout yang lebih agresif (conv_dropout=0.2, dropout=0.5) dan learning rate yang lebih rendah (0.0005). Augmentasi diperkuat.

**Hipotesis:**
Kapasitas tinggi dengan regularisasi kuat berpotensi mencapai performa terbaik, namun training paling lama dan mungkin sulit konvergen.

**Use case:**
Eksplorasi batas atas performa; cocok jika data terbatas tapi butuh akurasi maksimal.

---

#### S4 – Large Batch dengan Lower Learning Rate

**Deskripsi:**
Menggunakan batch size 64 (dua kali lebih besar dari skenario lain) dengan learning rate yang lebih rendah (0.0003). Arsitektur sama dengan S2 untuk mengisolasi efek batch size dan learning rate.

**Hipotesis:**
Batch besar menghasilkan estimasi gradien yang lebih stabil; learning rate rendah mencegah overshooting. Konvergensi lebih lambat namun lebih stabil.

**Use case:**
Lingkungan dengan GPU memory besar; training yang menghindari fluktuasi loss tinggi.

---

#### S5 – Small Batch dengan Higher Learning Rate

**Deskripsi:**
Kebalikan dari S4: batch size 16 dengan learning rate lebih tinggi (0.002). Noise pada estimasi gradien dari batch kecil dapat membantu keluar dari local minima.

**Hipotesis:**
Potensi lebih tinggi untuk menemukan minima yang lebih baik (flat minima), tetapi training lebih tidak stabil dan waktu per epoch lebih lama.

**Use case:**
Eksplorasi kemampuan SGD noise untuk generalisasi; dataset dengan high-variance samples.

---

#### S6 – Wide Network dengan Strong Augmentation

**Deskripsi:**
Arsitektur lebih lebar (filter mulai dari 64, bukan 32) hingga 512, dengan dense 512 unit. Augmentasi diperkuat dua kali lipat (rotation 0.2, zoom 0.2). Dirancang untuk menangkap variasi visual yang lebih luas.

**Hipotesis:**
Filter yang lebih banyak memungkinkan ekstraksi fitur lebih kaya; augmentasi kuat meningkatkan generalisasi. Membutuhkan lebih banyak memori.

**Use case:**
Jika memori GPU cukup; dataset dengan high intra-class variance (penyakit dengan gejala visual bervariasi).

---

### 2.3 Perbedaan Kunci antar Skenario

| Aspek yang Diuji | Skenario Pembanding | Kesimpulan yang Diharapkan |
|---|---|---|
| **Kedalaman jaringan** | S1 (3) vs S2 (4) vs S3 (5) | Apakah lebih dalam = lebih baik? Ada titik diminishing return? |
| **Regularisasi** | S2 vs S3 | Dropout kuat + LR rendah cegah overfit di model dalam? |
| **Batch size** | S4 (64) vs S5 (16) | Trade-off stabilitas vs eksplorasi solusi space |
| **Learning rate** | S4 (0.0003) vs S5 (0.002) | Optimal LR berbeda untuk batch berbeda |
| **Lebar filter** | S2 vs S6 | Filter lebih banyak per layer = lebih banyak feature map = performa naik? |
| **Augmentasi** | S2 (standar) vs S6 (kuat) | Augmentasi kuat cegah overfit pada wide network? |

---

## 3. Cara Menjalankan

### 3.1 Prasyarat

Pastikan data sudah di-split menggunakan script Isna:

```bash
python3 src/01_audit_and_split.py --data-dir data/raw/dataset --out-dir metadata --test-size 0.20 --seed 42
```

Output: `metadata/split_manifest.csv` (wajib ada sebelum training)

### 3.2 Opsi 1: Training Semua Skenario Sekaligus (REKOMENDASI)

```bash
python3 src/train_all_scenarios.py
```

Script ini akan:
- Menjalankan training S1→S2→S3→S4→S5→S6 secara berurutan
- Mencatat waktu training tiap skenario
- Menyimpan summary ke `outputs/metrics/training_summary.json`
- Jika ada skenario gagal, tetap lanjut ke skenario berikutnya

**Estimasi waktu total:** 1-3 jam (tergantung GPU/CPU)

### 3.3 Opsi 2: Training per Skenario

Jika ingin training satu per satu (misalnya untuk debugging):

```bash
python3 src/train_scenario.py --scenario S1
python3 src/train_scenario.py --scenario S2
python3 src/train_scenario.py --scenario S3
python3 src/train_scenario.py --scenario S4
python3 src/train_scenario.py --scenario S5
python3 src/train_scenario.py --scenario S6
```

### 3.4 Generasi Perbandingan & Analisis

Setelah semua skenario selesai training, jalankan:

```bash
python3 src/compare_scenarios.py
```

**Fungsi script:**
- Membaca hasil training dari `outputs/metrics/`
- Membuat tabel perbandingan lengkap
- Generasi 7 grafik perbandingan visual
- Membuat laporan analisis Markdown lengkap
- Export Excel dengan formatting

**Output:**
- 📁 `outputs/comparison/` → CSV, Excel, JSON, Markdown report
- 📁 `outputs/plots/` → 7 grafik perbandingan PNG

---

## 4. Output yang Dihasilkan

### 4.1 Per Skenario (dari `train_scenario.py`)

Setelah training satu skenario, output di folder `outputs/`:

```
outputs/
├── models/
│   ├── S1_best.keras                # Model checkpoint terbaik (val_loss terendah)
│   └── S1_final.keras               # Model di akhir training
├── metrics/
│   ├── S1_metrics.json              # Accuracy, Precision, Recall, F1, AUC, waktu
│   ├── S1_classification_report.csv # Precision/Recall/F1 per kelas
│   ├── S1_confusion_matrix.csv      # Matriks konfusi
│   └── S1_training_log.csv          # Riwayat accuracy/loss tiap epoch
└── plots/
    ├── S1_accuracy.png              # Kurva accuracy training/validation
    ├── S1_loss.png                  # Kurva loss training/validation
    └── S1_confusion_matrix.png      # Visualisasi confusion matrix
```

**Format metrics.json:**

```json
{
  "scenario": "S1",
  "accuracy": 0.8912,
  "precision_macro": 0.8876,
  "recall_macro": 0.8894,
  "f1_macro": 0.8885,
  "auc_roc_macro_ovr": 0.9781,
  "training_seconds": 580.45,
  "testing_seconds": 5.12,
  "class_weights": { "0": 1.02, "1": 0.98, ... }
}
```

### 4.2 Perbandingan 6 Skenario (dari `compare_scenarios.py`)

#### 📊 Tabel & Data

| File | Deskripsi |
|---|---|
| `comparison_table.csv` | Tabel rekap semua metrik (CSV) |
| `comparison_table.xlsx` | Excel dengan 3 sheets: Kinerja, Hyperparameter, Waktu |
| `timing_analysis.csv` | Detail waktu training/testing, epoch count, avg/epoch |
| `best_scenario.json` | Info skenario terbaik (berdasarkan F1-Score) |

#### 📈 Grafik Perbandingan (7 file PNG)

1. **`comparison_performance_overview.png`**
   - Grid 2×2: Accuracy, F1-Score, Precision, AUC-ROC
   - Bar chart semua skenario
   - Best scenario highlighted dengan border emas

2. **`comparison_timing_analysis.png`**
   - 3 panel: Training time, Testing time, Epoch count
   - Fastest scenario highlighted

3. **`comparison_training_curves.png`**
   - Overlay kurva accuracy & loss semua skenario
   - Training (solid) vs Validation (dashed)

4. **`comparison_per_class_f1_heatmap.png`**
   - Heatmap F1-Score per kelas (4 kelas × 6 skenario)
   - Warna hijau = bagus, merah = buruk

5. **`comparison_radar_chart.png`**
   - Radar/spider chart multi-metrik (Accuracy, Prec, Rec, F1)
   - Visualisasi trade-off tiap skenario

6. **`comparison_accuracy_vs_time.png`**
   - Scatter plot: X=waktu training, Y=accuracy
   - Ideal zone = tinggi akurasi, rendah waktu

7. **`comparison_hyperparameter_map.png`**
   - Heatmap hyperparameter tiap skenario
   - Warna = nilai relatif (0=rendah, 1=tinggi)

#### 📄 Laporan Analisis

**`analysis_report.md`** (10+ halaman):

1. Ringkasan eksperimen
2. Rancangan arsitektur CNN
3. Deskripsi detail 6 skenario
4. Tabel rekap hasil (3 tabel: kinerja, hyperparameter, waktu)
5. Analisis hasil:
   - Skenario terbaik
   - Dampak kedalaman jaringan (S1 vs S2 vs S3)
   - Dampak batch size (S4 vs S5)
   - Dampak lebar jaringan (S2 vs S6)
   - Efisiensi (trade-off performa vs waktu)
6. Perbedaan utama antar skenario (tabel)
7. Rekomendasi
8. Daftar output file

---

## 5. Interpretasi Hasil

### 5.1 Metrik Utama

| Metrik | Interpretasi | Kapan Prioritas |
|---|---|---|
| **Accuracy** | % prediksi benar secara keseluruhan | Dataset balanced; general overview |
| **Precision Macro** | Rata-rata precision 4 kelas | Penting jika false positive mahal (mis: salah obat) |
| **Recall Macro** | Rata-rata recall 4 kelas | Penting jika false negative mahal (mis: miss penyakit) |
| **F1-Score Macro** | Harmonic mean Precision & Recall | **METRIK UTAMA** (balanced, robust terhadap imbalance) |
| **AUC-ROC** | Luas area under ROC curve | Kemampuan ranking/probabilitas prediksi |

### 5.2 Kriteria Skenario Terbaik

Skenario terbaik dipilih berdasarkan **F1-Score Macro tertinggi**, karena:

1. ✅ Menyeimbangkan precision dan recall
2. ✅ Lebih robust terhadap class imbalance dibanding accuracy
3. ✅ Mencerminkan performa per-kelas (macro avg)

**Namun, pertimbangkan juga:**
- **Training time:** Jika beda F1 <1%, pilih yang lebih cepat
- **Per-class performance:** Lihat heatmap jika ada kelas tertentu yang penting
- **Deployment constraint:** Edge device mungkin perlu model kecil (S1)

### 5.3 Contoh Kesimpulan

**Jika S6 menang:**
- Wide network + strong augmentation efektif untuk rice leaf disease
- Augmentasi kuat mencegah overfitting meski parameter banyak
- Worth the extra training time untuk akurasi diagnosis lebih tinggi

**Jika S2 menang:**
- Standard configuration sudah cukup optimal
- Kompleksitas tambahan (S3, S6) tidak memberikan gain signifikan
- Praktis untuk deployment karena balanced performa-waktu

---

## 6. File-File Penting

### 6.1 File yang Naisya Buat/Edit

| File | Deskripsi | Status |
|---|---|---|
| `configs/scenarios.json` | ✅ **Edited** | Desain 6 skenario dengan hyperparameter lengkap |
| `src/train_scenario.py` | ✅ **Edited** | Update choices S1-S6 (line 92) |
| `src/train_all_scenarios.py` | ✅ **Created** | Script training batch semua skenario |
| `src/compare_scenarios.py` | ✅ **Created** | Script utama perbandingan & analisis (600+ baris) |
| `NAISYA_README.md` | ✅ **Created** | Dokumentasi ini |

### 6.2 File yang Digunakan dari Isna

| File | Fungsi |
|---|---|
| `src/01_audit_and_split.py` | Preprocessing & split dataset 80:20 |
| `metadata/split_manifest.csv` | Daftar file train/test (required) |
| `src/evaluation.py` | Fungsi evaluasi multiclass (reused) |

### 6.3 Struktur Folder Final

```
UTS_KELOMPOK2/
├── configs/
│   └── scenarios.json               ⭐ Rancangan 6 skenario
├── src/
│   ├── 01_audit_and_split.py        (Isna)
│   ├── evaluation.py                (Isna, shared)
│   ├── train_scenario.py            ⭐ Updated untuk S1-S6
│   ├── train_all_scenarios.py       ⭐ Batch training
│   └── compare_scenarios.py         ⭐ Perbandingan lengkap
├── metadata/
│   └── split_manifest.csv           (Dari Isna, required)
├── outputs/
│   ├── models/                      (S1-S6 model files)
│   ├── metrics/                     (S1-S6 metrics JSONs + CSVs)
│   ├── plots/                       ⭐ 7 grafik perbandingan
│   └── comparison/                  ⭐ Tabel rekap + analysis report
├── NAISYA_README.md                 ⭐ Dokumentasi lengkap
└── README.md                        (Dokumentasi umum kelompok)
```

---

## 7. Catatan Penting

### 7.1 Validitas Eksperimen

✅ **Sudah Benar:**
- Random seed fixed (42) untuk reproducibility
- Split dilakukan setelah deduplikasi
- Validation split terpisah dari test set
- Class weight untuk handle imbalance
- Augmentasi hanya pada training
- Early stopping berdasarkan val_loss

⚠️ **Perhatian:**
- Pastikan manifest `split_manifest.csv` sudah ada sebelum training
- Jika dataset berubah, re-run audit & split dari awal
- GPU memory error → kurangi batch size di `scenarios.json`

### 7.2 Troubleshooting

**Problem:** `FileNotFoundError: split_manifest.csv`
**Solusi:** Jalankan script Isna dulu: `python src/01_audit_and_split.py ...`

**Problem:** Out of memory saat training S3/S6
**Solusi:** 
- Kurangi batch_size di `scenarios.json` (mis: 32→16)
- Atau skip skenario ini sementara, compare 5 skenario dulu

**Problem:** `compare_scenarios.py` tidak menemukan metrics
**Solusi:** 
- Script akan auto-generate simulated data untuk demo
- Atau training dulu minimal 1 skenario: `python src/train_scenario.py --scenario S1`

---

## 8. Checklist Penyerahan

Pastikan semua ini sudah selesai sebelum submit:

- [ ] File `configs/scenarios.json` berisi 6 skenario lengkap
- [ ] Semua 6 skenario sudah di-training (atau min. 4 skenario nyata)
- [ ] File `outputs/comparison/comparison_table.xlsx` ada
- [ ] File `outputs/comparison/analysis_report.md` ada (baca untuk memahami hasil)
- [ ] Folder `outputs/plots/` berisi 7 grafik perbandingan
- [ ] `NAISYA_README.md` ini dibaca dan dipahami

---

## 9. Kontak & Bantuan

**Jika ada masalah:**
1. Cek error message di terminal
2. Baca section Troubleshooting di atas
3. Tanya Isna jika terkait pipeline preprocessing
4. Tanya Ocha jika terkait Streamlit deployment

**File penting untuk debugging:**
- `outputs/metrics/S*_training_log.csv` → Lihat kurva konvergensi
- `outputs/metrics/training_summary.json` → Status training batch

---

**🎯 Good luck, Naisya! Semua tool sudah siap untuk menghasilkan analisis komprehensif 6 skenario CNN. 🚀**

---

*Dokumentasi ini dibuat otomatis oleh Kiro AI untuk memudahkan eksekusi tugas UTS Kelompok 2.*
