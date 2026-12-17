# ============================================================
# Aplikasi Streamlit - Deteksi Penyakit Daun Padi (PadiCare)
# Bagian Ocha: memakai model terbaik dari hasil perbandingan
# Jalankan dari folder proyek:  streamlit run app/app.py
# ============================================================
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
IMAGE_SIZE = 128
CLASS_NAMES = ["Bacterialblight", "Blast", "Brownspot", "Tungro"]  # urut abjad, sama seperti saat training

# Info singkat tiap penyakit + foto contoh
INFO = {
    "Bacterialblight": {
        "nama": "Hawar Daun Bakteri", "warna": "#D99A00",
        "foto": "https://res.cloudinary.com/kyfyfkw0/image/upload/v1797332049/Hawar_Daun_Bakteri_Bacterialblight.jpg",
        "penyebab": "Bakteri Xanthomonas oryzae pv. oryzae",
        "gejala": "Garis kuning keputihan dari ujung atau tepi daun, lama-lama daun mengering.",
        "saran": "Gunakan varietas tahan, hindari pupuk nitrogen berlebih, jaga kebersihan sawah dan saluran air.",
        "corak": "Garis basah kekuningan yang muncul dari ujung atau tepi daun, memanjang mengikuti tulang daun, lalu berubah putih keabu-abuan dan mengering.",
    },
    "Blast": {
        "nama": "Blas", "warna": "#C9533F",
        "foto": "https://res.cloudinary.com/kyfyfkw0/image/upload/v1797332054/Blas_Blast.jpg",
        "penyebab": "Jamur Pyricularia oryzae",
        "gejala": "Bercak belah ketupat, bagian tengah abu-abu dengan tepi cokelat.",
        "saran": "Gunakan varietas tahan, pupuk berimbang, dan fungisida sesuai anjuran petugas pertanian.",
        "corak": "Bercak berbentuk belah ketupat seperti mata, bagian tengahnya abu-abu keputihan dengan pinggiran cokelat kemerahan. Bercak bisa menyatu sehingga daun mengering.",
    },
    "Brownspot": {
        "nama": "Bercak Cokelat", "warna": "#9A6A3E",
        "foto": "https://res.cloudinary.com/kyfyfkw0/image/upload/v1797332055/Bercak_Cokelat_Brownspot.jpg",
        "penyebab": "Jamur Bipolaris oryzae",
        "gejala": "Bintik cokelat kecil berbentuk oval tersebar di permukaan daun.",
        "saran": "Perbaiki kesuburan tanah dengan pupuk berimbang (terutama kalium) dan gunakan benih sehat.",
        "corak": "Bintik oval atau bulat berwarna cokelat, kira-kira seukuran biji wijen, sering dengan titik tengah abu-abu, tersebar merata di permukaan daun.",
    },
    "Tungro": {
        "nama": "Tungro", "warna": "#E07A2F",
        "foto": "https://res.cloudinary.com/kyfyfkw0/image/upload/v1797332061/Tungro_Tungro.jpg",
        "penyebab": "Virus yang ditularkan oleh wereng hijau",
        "gejala": "Daun menguning sampai oranye dan tanaman tumbuh kerdil.",
        "saran": "Kendalikan wereng hijau, cabut tanaman yang terserang, dan tanam secara serempak.",
        "corak": "Perubahan warna daun menjadi kuning sampai oranye yang dimulai dari ujung daun. Daun muda bisa menggulung dan tanaman tumbuh kerdil.",
    },
}

# Baca skenario terbaik dari hasil perbandingan Naisya
best = json.loads((ROOT / "outputs/comparison/best_scenario.json").read_text())
SCENARIO = best["best_scenario"]
MODEL_PATH = ROOT / f"outputs/models/{SCENARIO}_best.keras"

# Cara preprocessing skenario terbaik (PCA atau tidak), dari outputs/preprocessing/<S>_preprocess.json
FILE_PREP = ROOT / f"outputs/preprocessing/{SCENARIO}_preprocess.json"
PREP = json.loads(FILE_PREP.read_text()) if FILE_PREP.exists() else {"use_pca": False}

# Angka metrik diambil dari hasil evaluasi asli model (outputs/metrics/<S>_metrics.json) kalau ada
FILE_METRIK = ROOT / f"outputs/metrics/{SCENARIO}_metrics.json"
if FILE_METRIK.exists():
    asli = json.loads(FILE_METRIK.read_text())
    best["accuracy"] = round(asli["accuracy"] * 100, 1)
    best["precision_macro"] = round(asli["precision_macro"] * 100, 1)
    best["recall_macro"] = round(asli["recall_macro"] * 100, 1)
    best["auc_roc"] = round(asli["auc_roc_macro_ovr"], 3)


@st.cache_resource
def load_model(skenario=None):
    import tensorflow as tf
    return tf.keras.models.load_model(ROOT / f"outputs/models/{skenario or SCENARIO}_best.keras")


def daftar_ensemble():
    # Gabungan model: semua skenario tanpa PCA yang F1-nya sama dengan skenario terbaik (maks. 3 model).
    # Kalau skenario terbaik memakai PCA, cukup pakai model terbaik saja.
    if PREP.get("use_pca"):
        return [SCENARIO]
    ranking = best.get("ranking_by_f1", [])
    f1_terbaik = ranking[0]["f1_pct"] if ranking else None
    calon = [r["skenario"] for r in ranking if r["f1_pct"] == f1_terbaik]
    tanpa_pca = [k for k in calon if not json.loads(
        (ROOT / f"outputs/preprocessing/{k}_preprocess.json").read_text()).get("use_pca", False)
        and (ROOT / f"outputs/models/{k}_best.keras").exists()]
    return (tanpa_pca or [SCENARIO])[:3]


@st.cache_resource
def load_pca():
    # PCA hanya dipakai kalau skenario terbaik memakai PCA (S2, S5, atau S6)
    if not PREP.get("use_pca"):
        return None
    import joblib
    return joblib.load(ROOT / "outputs/preprocessing" / PREP["pca_file"])


def siapkan(image):
    # Disamakan PERSIS dengan src/preprocess.py (load_image -> scale_images -> apply_pca):
    # RGB, resize 128x128 bilinear, MinMaxScaler 0-255 -> 0-1, lalu PCA kalau skenarionya memakai PCA
    foto = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    x = np.clip(np.asarray(foto, dtype="float32") / 255.0, 0.0, 1.0)
    pca = load_pca()
    if pca is not None:
        x = np.clip(pca.inverse_transform(pca.transform(x.reshape(1, -1))), 0.0, 1.0).reshape(x.shape)
    return x.astype("float32")


def potongan(image):
    # Foto dataset berupa close-up daun. Supaya skalanya mirip, foto juga dilihat dari
    # 5 potongan yang diperbesar (tengah + 4 sudut, masing-masing 70% ukuran foto) + foto utuh.
    foto = image.convert("RGB")
    w, h = foto.size
    pw, ph = int(w * 0.7), int(h * 0.7)
    return [foto,
            foto.crop(((w - pw) // 2, (h - ph) // 2, (w + pw) // 2, (h + ph) // 2)),
            foto.crop((0, 0, pw, ph)), foto.crop((w - pw, 0, w, ph)),
            foto.crop((0, h - ph, pw, h)), foto.crop((w - pw, h - ph, w, h))]


def predict(image):
    # 6 potongan x 2 (asli + dibalik kiri-kanan) = 12 versi foto,
    # ditebak oleh gabungan model terbaik, lalu semua peluangnya dirata-rata
    arrays = np.stack([siapkan(bagian) for bagian in potongan(image)])
    batch = np.concatenate([arrays, arrays[:, :, ::-1]])
    hasil = [load_model(k).predict(batch, verbose=0).mean(axis=0) for k in daftar_ensemble()]
    return np.mean(hasil, axis=0)


@st.cache_resource
def load_model_fokus():
    # Model kedua untuk Grad-CAM: mengeluarkan hasil Conv2D terakhir dan prediksi
    import tensorflow as tf
    model = load_model()
    conv_terakhir = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.Conv2D)][-1]
    keluaran = model.outputs[0] if isinstance(model.outputs, (list, tuple)) else model.output
    return tf.keras.Model(model.inputs, [conv_terakhir.output, keluaran])


def peta_fokus(image):
    # Grad-CAM: bagian gambar yang paling memengaruhi tebakan model (nilai 0-1)
    import tensorflow as tf
    array = np.expand_dims(siapkan(image), axis=0)
    with tf.GradientTape() as tape:
        fitur, hasil = load_model_fokus()(array, training=False)
        # Di Keras 3 hasil kadang dibungkus list, jadi diambil isinya
        fitur = fitur[0] if isinstance(fitur, (list, tuple)) else fitur
        hasil = hasil[0] if isinstance(hasil, (list, tuple)) else hasil
        skor = tf.math.log(hasil[:, tf.argmax(hasil[0])] + 1e-9)
    gradien = tape.gradient(skor, fitur)
    bobot = tf.reduce_mean(gradien, axis=(0, 1, 2))
    peta = tf.nn.relu(tf.reduce_sum(fitur[0] * bobot, axis=-1)).numpy()
    return peta / (peta.max() + 1e-8)


def beri_panah(image, peta, warna):
    # Gambar daun + sorotan halus + panah bernomor ke 3 titik yang paling diperhatikan model
    from PIL import ImageDraw, ImageFont
    from scipy.ndimage import maximum_filter

    foto = image.convert("RGB")
    foto = foto.resize((640, int(640 * foto.height / foto.width)))
    foto_asli = foto.copy()
    w, h = foto.size
    fokus = np.array(Image.fromarray(np.uint8(peta * 255)).resize((w, h), Image.BILINEAR), dtype="float32") / 255

    # Sorotan warna penyakit di bagian yang diperhatikan
    rgb = tuple(int(warna[k:k + 2], 16) for k in (1, 3, 5))
    lapisan = Image.new("RGB", (w, h), rgb)
    alpha = Image.fromarray(np.uint8(np.clip(fokus - 0.35, 0, 1) * 150))
    foto = Image.composite(lapisan, foto, alpha)

    # 3 puncak tertinggi pada peta Grad-CAM, lalu diubah ke posisi piksel foto
    puncak = (peta == maximum_filter(peta, size=3)) & (peta > 0.5)
    sel = np.argwhere(puncak)[np.argsort(-peta[puncak])][:3]
    tinggi_sel, lebar_sel = peta.shape
    titik = np.stack([(sel[:, 0] + 0.5) * h / tinggi_sel, (sel[:, 1] + 0.5) * w / lebar_sel], axis=1).astype(int)

    # Geser tiap titik ke corak terdekat: piksel kuning/oranye/cokelat yang cukup pekat.
    # Air, tanah, dan langit (abu-abu/pucat) serta daun sehat (hijau) tidak ikut dihitung.
    from PIL import ImageFilter
    hsv = np.array(foto_asli.filter(ImageFilter.BoxBlur(4)).convert("HSV"), dtype="float32")
    hue, sat, val = hsv[..., 0] * 360 / 255, hsv[..., 1] / 255, hsv[..., 2] / 255
    corak = ((hue >= 12) & (hue <= 62) & (sat > 0.3) & (val > 0.25)) * sat
    jangkau = int(0.8 * w / lebar_sel)
    for k, (y, x) in enumerate(titik):
        y0, y1 = max(y - jangkau, 0), min(y + jangkau, h)
        x0, x1 = max(x - jangkau, 0), min(x + jangkau, w)
        jendela = corak[y0:y1, x0:x1]
        if jendela.max() > 0:
            dy, dx = np.unravel_index(np.argmax(jendela), jendela.shape)
            titik[k] = (y0 + dy, x0 + dx)
    titik[:, 0] = np.clip(titik[:, 0], 16, h - 16)
    titik[:, 1] = np.clip(titik[:, 1], 16, w - 16)

    gambar = ImageDraw.Draw(foto)
    huruf = ImageFont.load_default(size=22)
    for nomor, (y, x) in enumerate(titik, start=1):
        # Lingkaran nomor diletakkan ke arah tengah foto supaya tidak terpotong di pinggir
        arah_x, arah_y = [(-1, -1), (1, 1), (1, -1)][nomor - 1]
        arah_x = -1 if x > w * 0.65 else (1 if x < w * 0.35 else arah_x)
        arah_y = -1 if y > h * 0.65 else (1 if y < h * 0.35 else arah_y)
        awal = (float(np.clip(x + arah_x * 95, 34, w - 34)), float(np.clip(y + arah_y * 75, 34, h - 34)))
        sudut = np.arctan2(y - awal[1], x - awal[0])
        ujung = (x - 14 * np.cos(sudut), y - 14 * np.sin(sudut))
        gambar.line([awal, ujung], fill="white", width=6)
        gambar.line([awal, ujung], fill=warna, width=3)
        kiri_panah = (ujung[0] - 16 * np.cos(sudut - 0.45), ujung[1] - 16 * np.sin(sudut - 0.45))
        kanan_panah = (ujung[0] - 16 * np.cos(sudut + 0.45), ujung[1] - 16 * np.sin(sudut + 0.45))
        gambar.polygon([ujung, kiri_panah, kanan_panah], fill=warna, outline="white")
        gambar.ellipse([x - 12, y - 12, x + 12, y + 12], outline="white", width=3)
        gambar.ellipse([awal[0] - 19, awal[1] - 19, awal[0] + 19, awal[1] + 19], fill=warna, outline="white", width=3)
        gambar.text(awal, str(nomor), fill="white", font=huruf, anchor="mm")
    return foto, len(titik)


def persen_hijau(image):
    # Cek sederhana: berapa persen piksel yang berwarna hijau/kuning seperti daun
    hsv = np.array(image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE)).convert("HSV"), dtype="float32")
    hue = hsv[..., 0] * 360 / 255
    sat = hsv[..., 1] / 255
    val = hsv[..., 2] / 255
    seperti_daun = (hue >= 25) & (hue <= 170) & (sat > 0.15) & (val > 0.15)
    return float(seperti_daun.mean()) * 100


# ---------------- Fungsi bantu tampilan ----------------
def html(teks):
    # Hapus spasi di awal baris supaya HTML tidak dianggap blok kode
    st.markdown(re.sub(r"\n\s+", "\n", teks).strip(), unsafe_allow_html=True)


def angka(nilai):
    # 91.8 -> "91,8" (format Indonesia)
    return str(nilai).replace(".", ",")


IKON = {
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "cek": '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/>',
    "cari": '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
    "grafik": '<polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/><polyline points="16 7 22 7 22 13"/>',
    "tabung": '<path d="M10 2v7.527a2 2 0 0 1-.211.896L4.72 20.55a1 1 0 0 0 .9 1.45h12.76a1 1 0 0 0 .9-1.45l-5.069-10.127A2 2 0 0 1 14 9.527V2"/><path d="M8.5 2h7"/><path d="M7 16h10"/>',
    "lampu": '<path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/>',
    "jam": '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
}


def svg(nama, ukuran=18):
    return (f'<svg width="{ukuran}" height="{ukuran}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{IKON[nama]}</svg>')


def level(yakin):
    # Label tingkat keyakinan: (teks, warna latar, warna teks)
    if yakin >= 90:
        return "Sangat yakin", "#E3F1D6", "#2F6B2A"
    if yakin >= 70:
        return "Cukup yakin", "#FFF1D2", "#8A5A00"
    return "Masih ragu", "#FBE1DC", "#A23B2A"


def stat(ikon, label, nilai, satuan, keterangan, utama=False):
    svg = (f'<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" '
           f'stroke-linecap="round" stroke-linejoin="round">{IKON[ikon]}</svg>')
    return f"""<div class="stat {'utama' if utama else ''}"><div class="ikon">{svg}</div>
    <div class="sv">{nilai}<small>{satuan}</small></div><div class="sl">{label}</div><div class="sc">{keterangan}</div></div>"""


def ragu(peluang):
    # Kalau keyakinan di bawah 70%, tampilkan dua kelas teratas supaya pengguna tahu model ragu
    urut = np.argsort(peluang)[::-1]
    pertama, kedua = CLASS_NAMES[urut[0]], CLASS_NAMES[urut[1]]
    if peluang[urut[0]] >= 0.7:
        return ""
    return f"""<div class="ragu"><b>Model masih ragu</b>Kemungkinan {INFO[pertama]['nama']} ({peluang[urut[0]] * 100:.0f}%)
    atau {INFO[kedua]['nama']} ({peluang[urut[1]] * 100:.0f}%). Coba unggah foto yang lebih dekat ke daun yang sakit,
    dengan cahaya terang dan tidak buram.</div>"""


def batang(kelas, persen, teratas=False):
    i = INFO[kelas]
    return f"""<div class="baris {'teratas' if teratas else ''}"><div class="bb"><span>{i['nama']}</span><b>{persen:.1f}%</b></div>
    <div class="bar"><div style="width:{persen}%;background:{i['warna']}"></div></div></div>"""


def kartu_foto(kelas):
    i = INFO[kelas]
    return f"""<div class="foto" style="background-image:url('{i['foto']}')">
    <span class="tag"><i style="background:{i['warna']}"></i>{kelas}</span>
    <span class="bulat">{PANAH.replace('currentColor', '#FFFFFF')}</span>
    <div class="fb"><div class="fn">{i['nama']}</div><div class="ft">{i['gejala']}</div></div></div>"""


PANAH = ('<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
         'stroke-linecap="round" stroke-linejoin="round"><path d="M7 7h10v10"/><path d="M7 17 17 7"/></svg>')

# Ilustrasi header: sawah, rumah, pagar, sungai, layang-layang, orang-orangan sawah, petani menyiram
PEMANDANGAN = """<svg class="scene" viewBox="0 0 1200 420" preserveAspectRatio="xMidYMax slice">
<defs>
<radialGradient id="gM">
<stop offset="0" stop-color="#FFE69A"/>
<stop offset=".42" stop-color="#FFE69A" stop-opacity=".75"/>
<stop offset="1" stop-color="#FFE69A" stop-opacity="0"/>
</radialGradient>
<linearGradient id="h1" x1="0" y1="0" x2="0" y2="1">
<stop offset="0" stop-color="#D4EAC8"/>
<stop offset="1" stop-color="#D4EAC8" stop-opacity=".2"/>
</linearGradient>
<linearGradient id="h2" x1="0" y1="0" x2="0" y2="1">
<stop offset="0" stop-color="#B4DA97"/>
<stop offset="1" stop-color="#B4DA97" stop-opacity=".25"/>
</linearGradient>
<linearGradient id="h3" x1="0" y1="0" x2="0" y2="1">
<stop offset="0" stop-color="#8CC66E"/>
<stop offset="1" stop-color="#8CC66E" stop-opacity=".3"/>
</linearGradient>
<linearGradient id="h4" x1="0" y1="0" x2="0" y2="1">
<stop offset="0" stop-color="#63A84E"/>
<stop offset=".7" stop-color="#63A84E" stop-opacity=".55"/>
<stop offset="1" stop-color="#63A84E" stop-opacity="0"/>
</linearGradient>
<linearGradient id="gBaju" x1="0" y1="0" x2="0" y2="1">
<stop offset="0" stop-color="#D9775A"/>
<stop offset="1" stop-color="#B9553E"/>
</linearGradient>
<linearGradient id="gCelana" x1="0" y1="0" x2="0" y2="1">
<stop offset="0" stop-color="#5A86A2"/>
<stop offset="1" stop-color="#3C6681"/>
</linearGradient>
<linearGradient id="gKaleng" x1="0" y1="0" x2="1" y2="1">
<stop offset="0" stop-color="#9CC9DB"/>
<stop offset="1" stop-color="#5E93AB"/>
</linearGradient>
<linearGradient id="gTopi" x1="0" y1="0" x2="0" y2="1">
<stop offset="0" stop-color="#EBD39A"/>
<stop offset="1" stop-color="#C9A866"/>
</linearGradient>
<filter id="lembut">
<feGaussianBlur stdDeviation="2.2"/>
</filter>
<filter id="kabut">
<feGaussianBlur stdDeviation="16"/>
</filter>
<filter id="grain">
<feTurbulence type="fractalNoise" baseFrequency=".9" numOctaves="2" stitchTiles="stitch"/>
<feColorMatrix values="0 0 0 0 0  0 0 0 0 0  0 0 0 0 0  0 0 0 .55 0"/>
</filter>
</defs>
<circle cx="1010" cy="96" r="150" fill="url(#gM)"/>
<circle class="mth" cx="1010" cy="96" r="42" fill="#FFE69A"/>
<g fill="#FFFFFF" filter="url(#lembut)">
<g class="awan w1" opacity=".9">
<ellipse cx="640" cy="82" rx="74" ry="22"/>
<ellipse cx="680" cy="64" rx="48" ry="28"/>
<ellipse cx="606" cy="72" rx="36" ry="20"/>
</g>
<g class="awan w2" opacity=".75">
<ellipse cx="840" cy="150" rx="54" ry="15"/>
<ellipse cx="868" cy="138" rx="34" ry="19"/>
</g>
<g class="awan w3" opacity=".6">
<ellipse cx="360" cy="48" rx="44" ry="13"/>
<ellipse cx="382" cy="39" rx="28" ry="16"/>
</g>
</g>
<g class="burung" fill="none" stroke="#4F6F5A" stroke-width="2" stroke-linecap="round" opacity=".7">
<path d="M720 120 q6 -6 12 0 q6 -6 12 0"/>
<path d="M752 134 q5 -5 10 0 q5 -5 10 0"/>
</g>
<g class="layangan" style="transform-origin:690px 100px">
<path d="M690 98 Q560 240 420 420" stroke="#5B5B5B" stroke-width=".8" fill="none" opacity=".5"/>
<path d="M690 70 L712 98 L690 130 L668 98z" fill="#D9573F"/>
<path d="M690 70 L690 130 M668 98 L712 98" stroke="#FFF3E0" stroke-width="1.2"/>
<path d="M690 130 q-8 14 2 24 q10 10 0 24" stroke="#E9B44C" stroke-width="2" fill="none"/>
</g>
<path d="M0 222 C160 190 300 205 430 196 C600 182 760 166 920 178 C1040 186 1120 170 1200 174 L1200 420 L0 420z" fill="url(#h1)"/>
<g class="kabut" filter="url(#kabut)" fill="#FFFFFF" opacity=".5">
<ellipse cx="420" cy="214" rx="300" ry="16"/>
<ellipse cx="1000" cy="200" rx="240" ry="14"/>
</g>
<path d="M0 262 C180 222 320 250 470 238 C640 222 760 196 900 212 C1020 226 1110 204 1200 208 L1200 420 L0 420z" fill="url(#h2)"/>
<g transform="translate(1050 212) scale(0.9)">
<rect x="-4" y="-10" width="8" height="34" rx="3" fill="#7A5A3C"/>
<circle cx="0" cy="-30" r="26" fill="#5E9B4D"/>
<circle cx="-18" cy="-16" r="18" fill="#5E9B4D"/>
<circle cx="18" cy="-14" r="19" fill="#5E9B4D"/>
<circle cx="-6" cy="-38" r="16" fill="#8DC46A" opacity=".8"/>
<circle cx="10" cy="-24" r="11" fill="#8DC46A" opacity=".55"/>
</g>
<g transform="translate(1110 216) scale(0.7)">
<rect x="-4" y="-10" width="8" height="34" rx="3" fill="#7A5A3C"/>
<circle cx="0" cy="-30" r="26" fill="#5E9B4D"/>
<circle cx="-18" cy="-16" r="18" fill="#5E9B4D"/>
<circle cx="18" cy="-14" r="19" fill="#5E9B4D"/>
<circle cx="-6" cy="-38" r="16" fill="#8DC46A" opacity=".8"/>
<circle cx="10" cy="-24" r="11" fill="#8DC46A" opacity=".55"/>
</g>
<g transform="translate(1150 214) scale(0.55)">
<rect x="-4" y="-10" width="8" height="34" rx="3" fill="#7A5A3C"/>
<circle cx="0" cy="-30" r="26" fill="#5E9B4D"/>
<circle cx="-18" cy="-16" r="18" fill="#5E9B4D"/>
<circle cx="18" cy="-14" r="19" fill="#5E9B4D"/>
<circle cx="-6" cy="-38" r="16" fill="#8DC46A" opacity=".8"/>
<circle cx="10" cy="-24" r="11" fill="#8DC46A" opacity=".55"/>
</g>
<g transform="translate(920 216) scale(0.55)">
<rect x="-4" y="-10" width="8" height="34" rx="3" fill="#7A5A3C"/>
<circle cx="0" cy="-30" r="26" fill="#5E9B4D"/>
<circle cx="-18" cy="-16" r="18" fill="#5E9B4D"/>
<circle cx="18" cy="-14" r="19" fill="#5E9B4D"/>
<circle cx="-6" cy="-38" r="16" fill="#8DC46A" opacity=".8"/>
<circle cx="10" cy="-24" r="11" fill="#8DC46A" opacity=".55"/>
</g>
<g fill="#FFFFFF" opacity=".7">
<circle class="asap s1" cx="1033" cy="182" r="5"/>
<circle class="asap s2" cx="1033" cy="182" r="5"/>
<circle class="asap s3" cx="1033" cy="182" r="5"/>
</g>
<rect x="1028" y="186" width="9" height="16" fill="#9A5A45"/>
<g transform="translate(985 206)">
<rect x="0" y="0" width="58" height="38" rx="3" fill="#E9DCC2"/>
<path d="M-8 4 L29 -24 L66 4z" fill="#B8664F"/>
<rect x="22" y="16" width="14" height="22" fill="#8A6A4A"/>
<rect x="6" y="10" width="11" height="10" fill="#A9C8D8"/>
</g>
<rect x="880" y="266.0" width="4" height="22" rx="1.5" fill="#A88760"/>
<rect x="914" y="264.4" width="4" height="22" rx="1.5" fill="#A88760"/>
<rect x="948" y="262.8" width="4" height="22" rx="1.5" fill="#A88760"/>
<rect x="982" y="261.2" width="4" height="22" rx="1.5" fill="#A88760"/>
<rect x="1016" y="259.6" width="4" height="22" rx="1.5" fill="#A88760"/>
<rect x="1050" y="258.0" width="4" height="22" rx="1.5" fill="#A88760"/>
<rect x="1084" y="256.4" width="4" height="22" rx="1.5" fill="#A88760"/>
<rect x="1118" y="254.8" width="4" height="22" rx="1.5" fill="#A88760"/>
<rect x="1152" y="253.2" width="4" height="22" rx="1.5" fill="#A88760"/>
<path d="M878 274 L1188 260 M878 283 L1188 269" stroke="#A88760" stroke-width="2.5"/>
<g transform="translate(1050 286) scale(.6)">
<rect x="-3" y="-10" width="6" height="80" fill="#8A6A44"/>
<g class="orang-lengan" style="transform-origin:0 8px">
<rect x="-46" y="6" width="92" height="5" rx="2" fill="#8A6A44"/>
</g>
<path d="M-24 4 L24 4 L18 44 L-18 44z" fill="#6E8FA8"/>
<path d="M-30 6 L-44 14 M30 6 L44 14" stroke="#D9C27A" stroke-width="4" stroke-linecap="round"/>
<circle cx="0" cy="-16" r="10" fill="#E3CF96"/>
<path d="M-22 -18 L0 -36 L22 -18 Q0 -12 -22 -18z" fill="#CDAE6A"/>
</g>
<path d="M0 305 C160 282 300 300 440 292 C600 280 700 264 860 282 C1000 298 1100 272 1200 276 L1200 420 L0 420z" fill="url(#h3)"/>

<defs>
<linearGradient id="gSungai" x1="0" x2="0" y1="0" y2="1">
<stop offset="0" stop-color="#BFE3F0"/>
<stop offset="1" stop-color="#8CC6DE" stop-opacity=".5"/>
</linearGradient>
</defs>
<path d="M1200 300 C1100 312 1000 316 960 340 C920 364 900 392 890 420 L960 420 C966 396 984 372 1020 356 C1080 334 1150 326 1200 322z" fill="url(#gSungai)"/>
<g class="riak" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" opacity=".7">
<path d="M1120 318 h22"/>
<path d="M1010 344 h18"/>
<path d="M950 378 h14"/>
</g>
<path d="M0 352 C200 334 420 346 620 336 C820 326 1000 342 1200 328 L1200 420 L0 420z" fill="url(#h4)"/>
<g transform="translate(740 196) scale(1.0)">
<ellipse cx="34" cy="134" rx="40" ry="7" fill="#2E5E33" opacity=".15"/>
<rect x="16" y="80" width="13" height="48" rx="6" fill="url(#gCelana)"/>
<rect x="34" y="80" width="13" height="48" rx="6" fill="url(#gCelana)"/>
<rect x="13" y="118" width="18" height="15" rx="5" fill="#C99A45"/>
<rect x="33" y="118" width="18" height="15" rx="5" fill="#C99A45"/>
<rect x="11" y="36" width="42" height="54" rx="16" fill="url(#gBaju)"/>
<rect x="18" y="54" width="28" height="36" rx="8" fill="url(#gCelana)"/>
<path d="M14 44 L6 76" stroke="#B9553E" stroke-width="11" stroke-linecap="round"/>
<circle cx="6" cy="78" r="5.5" fill="#C98E5E"/>
<rect x="27" y="26" width="10" height="12" rx="3" fill="#B97F52"/>
<circle cx="32" cy="20" r="13" fill="#D29A68"/>
<path d="M2 13 L32 -8 L62 13 Q32 19 2 13z" fill="url(#gTopi)"/>
<path d="M32 -8 L32 13" stroke="#B89458" stroke-width="1" opacity=".6"/>
<g class="lengan">
<path d="M48 44 L74 62" stroke="#C9603F" stroke-width="11" stroke-linecap="round"/>
<circle cx="75" cy="63" r="5.5" fill="#D29A68"/>
<path d="M72 56 q10 -13 20 0" stroke="#4E7F96" stroke-width="3" fill="none"/>
<rect x="68" y="56" width="28" height="22" rx="6" fill="url(#gKaleng)"/>
<path d="M94 62 L118 50 L121 55 L96 70z" fill="#6FA2B8"/>
<circle cx="121" cy="52" r="4" fill="#4E7F96"/>
<g fill="#8FD3F4">
<ellipse class="tetes t1" cx="124" cy="58" rx="2" ry="3.2"/>
<ellipse class="tetes t2" cx="127" cy="58" rx="1.7" ry="2.8"/>
<ellipse class="tetes t3" cx="121" cy="58" rx="1.7" ry="2.8"/>
</g>
</g>
<g transform="translate(112 112)">
<path d="M10 22 V8" stroke="#4E8F45" stroke-width="2.5" stroke-linecap="round"/>
<path d="M10 12 C2 10 0 4 2 0 C8 2 11 6 10 12z" fill="#7DC06F"/>
<path d="M10 10 C16 6 22 6 24 9 C20 14 14 14 10 10z" fill="#9ED184"/>
</g>
</g>
<g class="padi " style="transform-origin:600px 420px" stroke="#4E8F45" stroke-width="3" fill="none" stroke-linecap="round">
<path d="M600 420 C596 376 604 340 620 312"/>
<path d="M612 420 C618 386 634 360 654 344"/>
<path d="M592 420 C584 390 572 370 556 356"/>
<g fill="#E2B54C" stroke="none">
<ellipse cx="622" cy="308" rx="4" ry="8" transform="rotate(25 622 308)"/>
<ellipse cx="631" cy="318" rx="4" ry="8" transform="rotate(40 631 318)"/>
<ellipse cx="656" cy="340" rx="4" ry="8" transform="rotate(60 656 340)"/>
<ellipse cx="554" cy="353" rx="4" ry="8" transform="rotate(-50 554 353)"/>
</g>
</g>
<g class="padi lambat" style="transform-origin:1010px 420px" stroke="#4E8F45" stroke-width="3" fill="none" stroke-linecap="round">
<path d="M1010 420 C1006 376 1014 340 1030 312"/>
<path d="M1022 420 C1028 386 1044 360 1064 344"/>
<path d="M1002 420 C994 390 982 370 966 356"/>
<g fill="#E2B54C" stroke="none">
<ellipse cx="1032" cy="308" rx="4" ry="8" transform="rotate(25 1032 308)"/>
<ellipse cx="1041" cy="318" rx="4" ry="8" transform="rotate(40 1041 318)"/>
<ellipse cx="1066" cy="340" rx="4" ry="8" transform="rotate(60 1066 340)"/>
<ellipse cx="964" cy="353" rx="4" ry="8" transform="rotate(-50 964 353)"/>
</g>
</g>
<g fill="#FFFFFF">
<circle cx="690" cy="372" r="2.6"/>
<circle cx="699" cy="376" r="2.2"/>
<circle cx="683" cy="377" r="2"/>
<circle cx="693" cy="381" r="1.8"/>
</g>
<g fill="#F6D36B">
<circle cx="980" cy="364" r="2.6"/>
<circle cx="989" cy="368" r="2.2"/>
<circle cx="973" cy="369" r="2"/>
<circle cx="983" cy="373" r="1.8"/>
</g>
<g fill="#F2A7A0">
<circle cx="1040" cy="380" r="2.6"/>
<circle cx="1049" cy="384" r="2.2"/>
<circle cx="1033" cy="385" r="2"/>
<circle cx="1043" cy="389" r="1.8"/>
</g>
<g fill="#FFFFFF">
<circle cx="870" cy="386" r="2.6"/>
<circle cx="879" cy="390" r="2.2"/>
<circle cx="863" cy="391" r="2"/>
<circle cx="873" cy="395" r="1.8"/>
</g>
<g fill="#F6D36B">
<circle cx="520" cy="380" r="2.6"/>
<circle cx="529" cy="384" r="2.2"/>
<circle cx="513" cy="385" r="2"/>
<circle cx="523" cy="389" r="1.8"/>
</g>
<rect class="tint" width="1200" height="420" fill="#F08A4B" style="mix-blend-mode:multiply"/>
<rect width="1200" height="420" filter="url(#grain)" opacity=".14"/>
</svg>"""

# ---------------- Gaya (CSS) ----------------
st.set_page_config(page_title="PadiCare · Deteksi Penyakit Daun Padi", page_icon="🌾", layout="wide")

html("""<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:opsz,wght@9..40,400;9..40,500;9..40,600&family=Instrument+Serif:ital@0;1&display=swap');
html, body, .stApp {background: #F5F3EA;}
.stApp {overflow-x: hidden;}
.stApp h1, .stApp h2, .stApp p, .stApp label, .stMarkdown, .stMarkdown * {font-family: 'DM Sans', sans-serif; color: #22362A;}
header[data-testid="stHeader"] {background: transparent;}
#MainMenu, footer {visibility: hidden;}
.block-container {max-width: 1440px; padding-top: 0; padding-left: 3rem; padding-right: 3rem;}

/* Header full lebar */
.hero {position: relative; width: 100vw; margin-left: calc(50% - 50vw); height: 560px; overflow: hidden;
       background: linear-gradient(180deg, #93D2EE 0%, #C6E8F4 50%, #E8F2DC 75%);}
.hero .peach, .hero .senja {position: absolute; inset: 0; opacity: 0;}
.hero .peach {background: linear-gradient(180deg, #F2BBA9 0%, #F8D7C3 45%, #F1E6D2 75%); animation: peach 24s ease-in-out infinite alternate;}
.hero .senja {background: linear-gradient(180deg, #E98E5F 0%, #F4B98C 45%, #F3DDBE 75%); animation: senja 24s ease-in-out infinite alternate;}
.hero .scene {position: absolute; inset: 0; width: 100%; height: 100%;}
.hero::before {content: ""; position: absolute; inset: 0; z-index: 1;
       background: linear-gradient(90deg, #F5F3EAE6 0%, #F5F3EA99 30%, #F5F3EA00 55%);}
.hero::after {content: ""; position: absolute; left: 0; right: 0; bottom: 0; height: 150px; z-index: 1;
       background: linear-gradient(180deg, #F5F3EA00, #F5F3EA 92%);}
.hero-isi {position: relative; z-index: 2; max-width: 1440px; margin: 0 auto; padding: 90px 3rem 0;}
.kecil {font-size: 14px; color: #3D5A44;}
.hero h1 {font-weight: 600; font-size: 46px; line-height: 1.1; letter-spacing: -0.03em; margin: 12px 0 14px;
          max-width: 620px; color: #1D3324; padding: 0;}
.hero p {font-size: 17px; line-height: 1.6; max-width: 500px; margin: 0 0 22px; color: #2F4A36;}
.tombol {display: inline-flex; align-items: center; gap: .5rem; padding: .8rem 1.5rem; border-radius: 999px;
         background: linear-gradient(180deg, #ECFAB5 0%, #BFE45E 100%); color: #1E3D25 !important; font-weight: 600;
         text-decoration: none !important; border: 1px solid rgba(255,255,255,.9);
         box-shadow: 0 12px 28px -8px rgba(150,200,40,.7), inset 0 2px 6px rgba(255,255,255,.9);}

/* Animasi */
@keyframes peach {0%, 10% {opacity: 0;} 50%, 100% {opacity: 1;}}
@keyframes senja {0%, 45% {opacity: 0;} 90%, 100% {opacity: 1;}}
.tint {opacity: 0; animation: tint 24s ease-in-out infinite alternate;}
@keyframes tint {0%, 15% {opacity: 0;} 85%, 100% {opacity: .22;}}
.mth {animation: mth 24s ease-in-out infinite alternate;}
@keyframes mth {0%, 15% {transform: translateY(0); fill: #FFE69A;} 85%, 100% {transform: translateY(70px); fill: #FFB86B;}}
.awan {animation: melayang 16s ease-in-out infinite alternate;} .w2 {animation-duration: 21s;} .w3 {animation-duration: 26s;}
@keyframes melayang {from {transform: translateX(-60px);} to {transform: translateX(70px);}}
.burung {animation: burung 14s ease-in-out infinite alternate;}
@keyframes burung {from {transform: translate(0, 0);} to {transform: translate(160px, -30px);}}
.kabut {animation: kabut 20s ease-in-out infinite alternate;}
@keyframes kabut {from {transform: translateX(-40px);} to {transform: translateX(40px);}}
.layangan {animation: layangan 3.2s ease-in-out infinite alternate;}
@keyframes layangan {0% {transform: translate(0, 0) rotate(-6deg);} 50% {transform: translate(12px, -10px) rotate(4deg);}
                     100% {transform: translate(-6px, 6px) rotate(8deg);}}
.asap {transform-box: fill-box; transform-origin: center; animation: asap 3.6s ease-out infinite; opacity: 0;}
.s2 {animation-delay: 1.2s;} .s3 {animation-delay: 2.4s;}
@keyframes asap {0% {transform: translate(0, 0) scale(.6); opacity: 0;} 20% {opacity: .9;}
                 100% {transform: translate(14px, -46px) scale(2.2); opacity: 0;}}
.padi {animation: goyang 3.5s ease-in-out infinite alternate;} .padi.lambat {animation-duration: 4.6s;}
@keyframes goyang {from {transform: rotate(-2.5deg);} to {transform: rotate(2.5deg);}}
.lengan {transform-origin: 48px 44px; animation: siram 2.4s ease-in-out infinite;}
@keyframes siram {0%, 100% {transform: rotate(-8deg);} 50% {transform: rotate(10deg);}}
.tetes {animation: jatuh 1.1s ease-in infinite;} .t2 {animation-delay: .35s;} .t3 {animation-delay: .7s;}
@keyframes jatuh {0% {transform: translateY(0); opacity: 0;} 20% {opacity: 1;} 100% {transform: translateY(58px); opacity: 0;}}
.riak {animation: riak 2.8s ease-in-out infinite alternate;}
@keyframes riak {from {transform: translateX(-8px); opacity: .3;} to {transform: translateX(8px); opacity: .8;}}

/* Kartu */
.kaca {background: rgba(255,255,255,.6); backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px);
       border: 1px solid rgba(255,255,255,.85); border-radius: 20px; box-shadow: 0 18px 40px -26px rgba(30,60,35,.45);}
.stats {display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin: 8px 0 56px; position: relative; z-index: 3;}
.stat {position: relative; padding: 20px 22px 18px; background: #E9F0DD; border-radius: 22px;
       clip-path: polygon(0 0, calc(100% - 36px) 0, 100% 36px, 100% 100%, 36px 100%, 0 calc(100% - 36px));}
.stat.utama {background: radial-gradient(circle at 85% 15%, #D6F08F 0%, #8CC255 45%, #4E8A3A 100%);}
.stat .ikon {width: 40px; height: 40px; border-radius: 12px; display: grid; place-items: center;
             background: rgba(255,255,255,.65); color: #3E7A2E;}
.stat .ikon svg {stroke: #3E7A2E !important;}
.stat.utama .ikon {background: rgba(255,255,255,.3);}
.stat.utama .ikon svg {stroke: #FFFFFF !important;}
.sv {font-size: 64px; font-weight: 600; letter-spacing: -0.06em; line-height: 1; margin-top: 18px; color: #2F6B2A !important;}
.sv small {font-size: 28px; letter-spacing: -0.02em; margin-left: 2px;}
.sl {font-size: 19px; font-weight: 500; color: #3E7A2E !important; margin-top: 6px;}
.sc {font-size: 12.5px; line-height: 1.35; text-align: right; color: #5E7363 !important; margin: 22px 0 0 auto; max-width: 150px;}
.stat.utama .sv, .stat.utama .sl, .stat.utama .sc {color: #FFFFFF !important;}
.judul {font-weight: 600; font-size: 30px; letter-spacing: -0.03em; margin: 0 0 18px; color: #1D3324;}
.judul span {color: #9DB58A !important; margin-right: 10px; font-weight: 400;}

/* Kartu upload dan hasil dibuat sama tinggi */
[data-testid="stHorizontalBlock"]:has(.st-key-kartu_upload) {align-items: stretch;}
[data-testid="stColumn"]:has(.st-key-kartu_upload), [data-testid="stColumn"]:has(.st-key-kartu_hasil) {display: flex; flex-direction: column;}
[data-testid="stColumn"]:has(.st-key-kartu_upload) div:has(.st-key-kartu_upload),
[data-testid="stColumn"]:has(.st-key-kartu_hasil) div:has(.st-key-kartu_hasil) {flex: 1; display: flex; flex-direction: column;}
.st-key-kartu_upload, .st-key-kartu_hasil {flex: 1; background: rgba(255,255,255,.6); border-radius: 20px; padding: 22px;
       backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px); border: 1px solid rgba(255,255,255,.85);
       box-shadow: 0 18px 40px -26px rgba(30,60,35,.45);}
[data-testid="stFileUploaderDropzone"] {background: rgba(240,247,228,.6); border: 1.5px dashed #A9C98A; border-radius: 14px;}
[data-testid="stImage"] img {border-radius: 14px;}
.st-key-kartu_upload [data-testid="stImage"] img {max-height: 340px; width: 100%; object-fit: cover;}
.corak {margin-top: 14px; background: rgba(255,255,255,.7); border-radius: 14px; padding: 14px 16px; font-size: 13.5px; line-height: 1.5;}
.corak b {display: block; margin-bottom: 4px;}
.corak small {display: block; margin-top: 8px; color: #7D8C80 !important; font-size: 12px;}
.ragu {margin-top: 14px; background: #FFF6DD; border: 1px solid #F3DFA2; border-radius: 14px; padding: 12px 14px;
       font-size: 13.5px; line-height: 1.5; color: #7A5A12 !important;}
.ragu b {display: block; margin-bottom: 2px;}
.level {display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; margin-left: 8px;}
.meta {display: flex; align-items: center; gap: 6px; font-size: 12.5px; color: #6B7F6E !important; margin-top: 10px;}
.meta svg {stroke: #8AA27C !important;}
.subjudul {font-size: 13px; font-weight: 600; color: #3D5A44 !important; margin: 20px 0 4px; letter-spacing: .01em;}
.baris {padding: 6px 10px; border-radius: 12px; opacity: .65;}
.baris.teratas {background: rgba(255,255,255,.75); opacity: 1; box-shadow: 0 6px 18px -12px rgba(30,60,35,.5);}
.baris .bb {margin-top: 4px;} .baris.teratas b {font-size: 15px;}
.contoh {display: flex; gap: 14px; align-items: flex-start; background: rgba(255,255,255,.65); border-radius: 16px; padding: 12px;}
.contoh .foto-kecil {width: 110px; height: 110px; flex-shrink: 0; border-radius: 12px; background-size: cover;
       background-position: center; background-color: #A9C98F;}
.contoh div {font-size: 13.5px; line-height: 1.5;}
.contoh small {display: block; color: #7D8C80 !important; font-size: 12px; margin-top: 6px;}
.info b svg {stroke: #3E7A2E !important; vertical-align: -3px; margin-right: 4px;}
.legenda {display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-top: 12px; font-size: 12.5px; color: #5E7363 !important;}
.legenda span.no {width: 22px; height: 22px; border-radius: 50%; display: inline-grid; place-items: center;
       color: #FFFFFF !important; font-size: 12px; font-weight: 600; border: 2px solid #FFFFFF;}
.peringatan {background: #FFF6DD; border: 1px solid #F3DFA2; border-radius: 16px; padding: 18px; color: #7A5A12 !important;}
.kosong {text-align: center; padding: 3rem 1rem; color: #6B7F6E;}
.atas {display: flex; justify-content: space-between; align-items: center;}
.lbl {font-size: 13px; color: #6B7F6E !important;}
.nama {font-weight: 600; font-size: 36px; letter-spacing: -0.03em; margin: 4px 0;}
.ring {width: 112px; height: 112px; border-radius: 50%; display: grid; place-items: center; flex-shrink: 0;}
.ring div {width: 88px; height: 88px; border-radius: 50%; background: #FBFAF5; display: grid; place-items: center;
           font-weight: 600; font-size: 20px;}
.bb {display: flex; justify-content: space-between; font-size: 14px; margin-top: 12px;}
.bar {height: 8px; border-radius: 9px; background: rgba(30,61,37,.07); margin-top: 5px; overflow: hidden;}
.bar div {height: 100%; border-radius: 9px;}
.info {display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 18px;}
.info > div {background: rgba(255,255,255,.65); border-radius: 14px; padding: 12px; font-size: 13px; line-height: 1.45;}
.info b {display: block; margin-bottom: 4px;}

/* Galeri penyakit */
.galeri {display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-bottom: 40px;}
.foto {position: relative; height: 340px; border-radius: 30px; overflow: hidden; background-color: #A9C98F;
       background-size: cover; background-position: center; border: 4px solid rgba(255,255,255,.7);
       box-shadow: 0 24px 50px -24px rgba(46,94,51,.5); transition: transform .35s ease;}
.foto:hover {transform: translateY(-6px);}
.foto::after {content: ""; position: absolute; inset: 0; background: linear-gradient(180deg, transparent 40%, rgba(20,45,22,.65));}
.tag {position: absolute; top: 14px; left: 14px; z-index: 2; display: inline-flex; align-items: center; gap: .45rem;
      padding: .35rem .85rem; border-radius: 999px; font-size: .8rem; font-weight: 500; background: rgba(255,255,255,.6);
      backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px); border: 1px solid rgba(255,255,255,.85);}
.tag i {width: 8px; height: 8px; border-radius: 50%; display: inline-block;}
.bulat {position: absolute; top: 12px; right: 12px; z-index: 2; width: 38px; height: 38px; border-radius: 50%;
        display: grid; place-items: center; background: rgba(255,255,255,.25); backdrop-filter: blur(8px);
        -webkit-backdrop-filter: blur(8px); border: 1px solid rgba(255,255,255,.6);}
.fb {position: absolute; left: 10px; right: 10px; bottom: 10px; z-index: 2; padding: .85rem 1rem; border-radius: 22px;
     background: rgba(255,255,255,.18); backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
     border: 1px solid rgba(255,255,255,.45);}
.fn {font-family: 'Instrument Serif', serif !important; font-style: italic; font-size: 1.7rem; line-height: 1.05; color: #FFFFFF !important;}
.ft {font-size: .78rem; color: #FFFFFFEB !important; margin-top: .3rem;}
[data-testid="stExpander"] {background: rgba(255,255,255,.6); border-radius: 20px; border: 1px solid rgba(255,255,255,.85);}
.kaki {text-align: center; font-size: 13px; color: #7D8C80 !important; padding: 30px 0 40px;}
/* Tablet */
@media (max-width: 900px) {
  .block-container {padding-left: 1.5rem; padding-right: 1.5rem;}
  .hero-isi {padding: 70px 1.5rem 0;}
  .hero h1 {font-size: 36px;}
  .hero::before {background: linear-gradient(180deg, #F5F3EAD9 0%, #F5F3EA99 55%, #F5F3EA00 80%);}
  .stats, .galeri {grid-template-columns: repeat(2, 1fr);}
  .info {grid-template-columns: 1fr;}
  .sv {font-size: 52px;}
}
/* HP */
@media (max-width: 640px) {
  .block-container {padding-left: 1rem; padding-right: 1rem;}
  .hero {height: 520px;}
  .hero .scene {top: auto; height: 260px;}
  .hero-isi {padding: 48px 1rem 0;}
  .kecil {font-size: 12px;}
  .hero h1 {font-size: 28px; line-height: 1.15;}
  .hero p {font-size: 15px;}
  .tombol {padding: .7rem 1.2rem; font-size: 14px;}
  .stats {gap: 10px; margin-bottom: 36px;}
  .stat {padding: 14px 14px 12px; clip-path: polygon(0 0, calc(100% - 22px) 0, 100% 22px, 100% 100%, 22px 100%, 0 calc(100% - 22px));}
  .stat .ikon {width: 32px; height: 32px; border-radius: 10px;}
  .sv {font-size: 36px; margin-top: 10px;} .sv small {font-size: 18px;}
  .sl {font-size: 15px;}
  .sc {font-size: 11px; margin-top: 10px; text-align: left; max-width: none;}
  .judul {font-size: 22px; margin-bottom: 14px;}
  .st-key-kartu_upload, .st-key-kartu_hasil {padding: 16px; border-radius: 18px;}
  .atas {flex-direction: row; align-items: flex-start; gap: 12px;}
  .nama {font-size: 26px;}
  .ring {width: 84px; height: 84px;} .ring div {width: 64px; height: 64px; font-size: 16px;}
  .level {display: inline-block; margin: 6px 0 0; }
  .meta {font-size: 11.5px; align-items: flex-start;}
  .contoh {flex-direction: column;} .contoh .foto-kecil {width: 100%; height: 160px;}
  .galeri {grid-template-columns: 1fr; gap: 12px;}
  .foto {height: 240px; border-radius: 22px;}
  .fn {font-size: 1.4rem;}
}
</style>""")

# ---------------- Header ----------------
html(f"""<div class="hero"><div class="peach"></div><div class="senja"></div>{PEMANDANGAN}
<div class="hero-isi"><div class="kecil">Pembelajaran Mesin · UTS Kelompok 2</div>
<h1>Kenali penyakit daun padi cukup dari satu foto</h1>
<p>Unggah foto daun, lalu model CNN kami menebak apakah daun terkena hawar daun bakteri, blas, bercak cokelat, atau tungro.</p>
<a class="tombol" href="#unggah">Coba sekarang {PANAH}</a></div></div>""")

html('<div class="stats">'
     + stat("target", "Akurasi", angka(best["accuracy"]), "%", "foto data uji yang ditebak benar", utama=True)
     + stat("cek", "Presisi", angka(best["precision_macro"]), "%", "tebakan penyakit yang tepat sasaran")
     + stat("cari", "Recall", angka(best["recall_macro"]), "%", "daun sakit yang berhasil dikenali")
     + stat("grafik", "AUC", angka(best["auc_roc"]), "", f"daya pembeda 4 kelas, model {SCENARIO}")
     + '</div>')

# ---------------- 01 Unggah foto ----------------
html('<div id="unggah" class="judul"><span>01</span>Unggah foto daun</div>')
pca_ada = (not PREP.get("use_pca")) or (ROOT / "outputs/preprocessing" / str(PREP.get("pca_file"))).exists()
model_ada = MODEL_PATH.exists() and pca_ada
if not MODEL_PATH.exists():
    st.warning(f"File model belum ada di `outputs/models/{SCENARIO}_best.keras`. "
               "Tampilan tetap bisa dilihat, prediksi aktif setelah file model dimasukkan.", icon=":material/info:")
elif not pca_ada:
    st.warning(f"Skenario {SCENARIO} memakai PCA, tapi file `outputs/preprocessing/{PREP.get('pca_file')}` belum ada. "
               "Minta file .joblib itu ke anggota yang menjalankan skenario ini.", icon=":material/info:")

kiri, kanan = st.columns([1, 1.25], gap="large")

with kiri:
    with st.container(key="kartu_upload"):
        upload = st.file_uploader("Pilih foto daun padi (JPG/PNG)", type=["jpg", "jpeg", "png"])
        tempat_foto = st.empty()
        tempat_corak = st.empty()

# Prediksi dihitung dulu, supaya foto di kiri bisa diberi panah
image, kelas = None, None
if upload is not None:
    image = Image.open(upload)
    hijau = persen_hijau(image)
    if model_ada and hijau >= 20:
        import time
        mulai = time.perf_counter()
        with st.spinner("Model sedang menganalisis daun..."):
            peluang = predict(image)
        lama = time.perf_counter() - mulai
        kelas = CLASS_NAMES[int(np.argmax(peluang))]
        try:
            foto_panah, jumlah_titik = beri_panah(image, peta_fokus(image), INFO[kelas]["warna"])
            tempat_foto.image(foto_panah, width="stretch")
            warna = INFO[kelas]["warna"]
            nomor = "".join(f'<span class="no" style="background:{warna}">{k}</span>' for k in range(1, jumlah_titik + 1))
            with tempat_corak.container():
                html(f"""<div class="legenda">{nomor}<span>Bagian daun yang paling diperhatikan model saat menebak (Grad-CAM)</span></div>""")
        except Exception as galat:
            tempat_foto.image(image, width="stretch")
            tempat_corak.caption(f"Panah corak tidak bisa dibuat: {type(galat).__name__}: {galat}")
    else:
        tempat_foto.image(image, width="stretch")

with kanan:
    with st.container(key="kartu_hasil"):
        if upload is None:
            html('<div class="kosong"><b>Belum ada foto</b><br>Hasil prediksi akan muncul di sini setelah foto diunggah.</div>')
        elif not model_ada:
            html('<div class="kosong"><b>Model belum tersedia</b><br>Masukkan file model terlebih dahulu.</div>')
        elif hijau < 20:
            html(f"""<div class="peringatan"><b>Foto ini sepertinya bukan daun padi</b><br>
            Hanya sekitar {hijau:.0f}% bagian foto yang berwarna seperti daun. Model ini hanya mengenal
            4 penyakit daun padi, jadi foto lain akan tetap dipaksa masuk ke salah satu kelas dan hasilnya tidak bermakna.
            Coba unggah foto daun padi yang lebih dekat dan jelas.</div>""")
        else:
            yakin = float(np.max(peluang)) * 100
            i = INFO[kelas]
            persen = peluang * 100

            teks_level, latar_level, warna_level = level(yakin)
            model_dipakai = daftar_ensemble()
            atas = int(np.argmax(peluang))

            html(f"""<div class="atas"><div>
            <div class="lbl">Hasil prediksi<span class="level" style="background:{latar_level};color:{warna_level}">{teks_level}</span></div>
            <div class="nama" style="color:{i['warna']}">{i['nama']}</div><div class="lbl">{kelas}</div>
            <div class="meta">{svg("jam", 14)}Dianalisis {len(model_dipakai)} model ({", ".join(model_dipakai)}) dari 12 versi foto
            dalam {lama:.1f} detik</div></div>
            <div class="ring" style="background:conic-gradient({i['warna']} {yakin}%, rgba(30,61,37,.08) 0)">
            <div>{yakin:.0f}%</div></div></div>"""
                 + ragu(peluang)
                 + '<div class="subjudul">Peluang tiap penyakit</div>'
                 + batang("Bacterialblight", persen[0], atas == 0) + batang("Blast", persen[1], atas == 1)
                 + batang("Brownspot", persen[2], atas == 2) + batang("Tungro", persen[3], atas == 3)
                 + f"""<div class="subjudul">Bandingkan dengan contoh {i['nama'].lower()}</div>
            <div class="contoh"><span class="foto-kecil" style="background-image:url('{i['foto']}')"></span>
            <div><b>Corak yang dicari</b><br>{i['corak']}
            <small>Cocokkan dengan bagian daun yang ditunjuk panah di foto kamu.</small></div></div>
            <div class="info"><div><b>{svg("tabung", 16)}Penyebab</b>{i['penyebab']}</div>
            <div><b>{svg("cari", 16)}Gejala</b>{i['gejala']}</div><div><b>{svg("lampu", 16)}Saran</b>{i['saran']}</div></div>""")

# ---------------- 02 Penyakit yang dikenali ----------------
html('<div class="judul" style="margin-top:56px"><span>02</span>Empat penyakit yang dikenali</div>')
html('<div class="galeri">' + kartu_foto("Bacterialblight") + kartu_foto("Blast")
     + kartu_foto("Brownspot") + kartu_foto("Tungro") + '</div>')

# ---------------- Performa model ----------------
with st.expander(f"Performa model {SCENARIO} dan perbandingan 6 skenario", icon=":material/insights:"):
    c1, c2 = st.columns(2)
    if (ROOT / f"outputs/plots/{SCENARIO}_accuracy.png").exists():
        c1.image(str(ROOT / f"outputs/plots/{SCENARIO}_accuracy.png"), caption="Grafik akurasi")
    if (ROOT / f"outputs/plots/{SCENARIO}_loss.png").exists():
        c2.image(str(ROOT / f"outputs/plots/{SCENARIO}_loss.png"), caption="Grafik loss")
    if (ROOT / f"outputs/metrics/{SCENARIO}_confusion_matrix.png").exists():
        st.image(str(ROOT / f"outputs/metrics/{SCENARIO}_confusion_matrix.png"), caption="Confusion matrix")
    if (ROOT / "outputs/comparison/comparison_table.csv").exists():
        st.dataframe(pd.read_csv(ROOT / "outputs/comparison/comparison_table.csv"), hide_index=True)
    if (ROOT / "outputs/plots/comparison_performance_overview.png").exists():
        st.image(str(ROOT / "outputs/plots/comparison_performance_overview.png"),
                 caption="Ringkasan performa 6 skenario")

html('<div class="kaki">PadiCare · UTS Kelompok 2 · Klasifikasi penyakit daun padi dengan Custom CNN</div>')