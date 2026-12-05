"""
Fix split_manifest.csv: ganti Windows path ke path lokal macOS,
lalu verifikasi semua file benar-benar ada.
Kalau banyak file tidak ketemu, regenerate manifest dari scratch.
"""

from pathlib import Path
import pandas as pd
import re

WORKSPACE = Path(__file__).resolve().parent.parent
MANIFEST_PATH = WORKSPACE / "metadata" / "split_manifest.csv"
DATA_DIR = WORKSPACE / "data" / "dataset"


def extract_relative(win_path: str) -> str:
    """
    Ambil bagian mulai dari data/dataset dari path Windows.
    """
    # Normalize backslash -> forward slash
    p = win_path.replace("\\", "/")
    # Cari 'data/dataset/' di path
    match = re.search(r"data/dataset/(.+)", p, re.IGNORECASE)
    if match:
        return "data/dataset/" + match.group(1)
    # Fallback: ambil 3 bagian terakhir (kelas/filename)
    parts = [x for x in p.split("/") if x]
    if len(parts) >= 2:
        return "data/dataset/" + "/".join(parts[-2:])
    return p


def regenerate_manifest():
    """
    Build manifest langsung dari file yang ada di data/dataset/.
    Gunakan split_manifest lama untuk mempertahankan train/test split
    berdasarkan nama file.
    """
    print("⚙️  Regenerating manifest dari file lokal...")

    # Baca manifest lama untuk tahu label & split tiap filename
    df_old = pd.read_csv(MANIFEST_PATH)
    # Buat lookup: filename_lower -> (label, split)
    lookup = {}
    for _, row in df_old.iterrows():
        fname = Path(row["path"].replace("\\", "/")).name.lower()
        lookup[fname] = (row["label"], row["split"])

    # Scan semua file di data/dataset/
    rows = []
    missing_in_old = []
    classes = ["Bacterialblight", "Blast", "Brownspot", "Tungro"]

    for cls in classes:
        cls_dir = DATA_DIR / cls
        if not cls_dir.exists():
            print(f"  ⚠️  Folder tidak ada: {cls_dir}")
            continue
        for img_path in sorted(cls_dir.iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            fname_lower = img_path.name.lower()
            if fname_lower in lookup:
                label, split = lookup[fname_lower]
            else:
                missing_in_old.append(img_path.name)
                continue  # skip file yang tidak ada di manifest asli
            rows.append({
                "path": str(img_path),
                "label": cls,
                "split": split,
            })

    df_new = pd.DataFrame(rows)
    df_new.to_csv(MANIFEST_PATH, index=False)

    print(f"  ✅ Manifest diperbarui: {len(df_new)} baris")
    print(f"  Train: {(df_new['split']=='train').sum()}")
    print(f"  Test : {(df_new['split']=='test').sum()}")
    if missing_in_old:
        print(f"  ⚠️  {len(missing_in_old)} file tidak ada di manifest lama (diskip)")
    return df_new


def main():
    print(f"Workspace: {WORKSPACE}")
    print(f"Manifest : {MANIFEST_PATH}")
    print(f"Data dir : {DATA_DIR}\n")

    df = pd.read_csv(MANIFEST_PATH)
    total = len(df)

    print(f"Total baris di manifest: {total}")
    print(f"Contoh path lama: {df['path'].iloc[0]}\n")

    # Cek apakah path sudah lokal
    sample_path = df["path"].iloc[0]
    if Path(sample_path).exists():
        print("✅ Path sudah benar dan file ditemukan. Tidak perlu diperbaiki.")
        return

    print("🔧 Path masih Windows-style, sedang diperbaiki...\n")

    # Coba fix path dengan mengganti root
    df["path"] = df["path"].apply(
        lambda p: str(WORKSPACE / extract_relative(p))
    )

    # Verifikasi berapa yang ketemu
    found = df["path"].apply(lambda p: Path(p).exists()).sum()
    print(f"File ditemukan setelah fix path: {found}/{total}")

    if found / total < 0.9:
        print(f"\n⚠️  Terlalu banyak file tidak ditemukan ({total - found} missing).")
        print("   Kemungkinan nama file berbeda antara manifest Windows vs dataset lokal.")
        df = regenerate_manifest()
    else:
        df.to_csv(MANIFEST_PATH, index=False)
        print(f"\n✅ Manifest diperbaiki dan disimpan: {MANIFEST_PATH}")
        print(f"   Train: {(df['split']=='train').sum()}")
        print(f"   Test : {(df['split']=='test').sum()}")

    # Verifikasi akhir
    df_check = pd.read_csv(MANIFEST_PATH)
    missing = df_check["path"].apply(lambda p: not Path(p).exists()).sum()
    if missing > 0:
        print(f"\n⚠️  Masih ada {missing} file tidak ditemukan di path lokal.")
        print("   Pastikan folder data/dataset/ berisi gambar yang sesuai.")
    else:
        print(f"\n✅ Semua {len(df_check)} file ditemukan. Manifest siap digunakan!")


if __name__ == "__main__":
    main()
