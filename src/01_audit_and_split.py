# Audit dataset, check missing values, remove exact duplicates,
# and create stratified 80:20 train-test manifests.

from pathlib import Path
import argparse
import hashlib

import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from sklearn.model_selection import train_test_split

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def sha256_file(path):
    # Menghitung hash untuk mendeteksi gambar yang identik.
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data-dir", default="data/dataset")
    parser.add_argument("--out-dir", default="metadata")
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    root = Path(args.data_dir)
    out = Path(args.out_dir)
    plot_dir = Path("outputs/plots")

    out.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    if not root.exists():
        raise SystemExit(f"Folder dataset tidak ditemukan: {root.resolve()}")

    # Mengambil seluruh file gambar dari folder dataset.
    image_paths = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )

    if not image_paths:
        raise SystemExit("Tidak ada gambar ditemukan. Periksa folder dataset.")

    records = []
    bad = []
    seen = {}

    # Audit gambar: validitas, ukuran, format, dan duplikasi.
    for path in image_paths:
        label = path.parent.name

        try:
            with Image.open(path) as im:
                im.verify()

            with Image.open(path) as im:
                width = im.width
                height = im.height
                fmt = im.format

            digest = sha256_file(path)
            duplicate_of = seen.get(digest)

            if duplicate_of is None:
                seen[digest] = str(path.resolve())
                duplicate_status = False
                duplicate_path = "Tidak ada"
            else:
                duplicate_status = True
                duplicate_path = duplicate_of

            records.append(
                {
                    "path": str(path.resolve()),
                    "label": label,
                    "sha256": digest,
                    "width": width,
                    "height": height,
                    "format": fmt,
                    "is_valid": True,
                    "is_duplicate": duplicate_status,
                    "duplicate_of": duplicate_path,
                }
            )

        except Exception as exc:
            bad.append({"path": str(path.resolve()), "error": str(exc)})

    if not records:
        raise SystemExit("Tidak ada gambar valid yang ditemukan.")

    audit = pd.DataFrame(records)

    # Menyimpan hasil pemeriksaan seluruh gambar valid.
    audit.to_csv(out / "audit_all_images.csv", index=False)

    # Menyimpan daftar gambar rusak atau tidak dapat dibaca.
    invalid_df = pd.DataFrame(bad, columns=["path", "error"])

    invalid_df.to_csv(out / "invalid_images.csv", index=False)

    # Pemeriksaan missing value pada metadata hasil audit.
    missing_report = pd.DataFrame(
        {
            "column": audit.columns,
            "missing_count": [
                int(audit[column].isna().sum()) for column in audit.columns
            ],
        }
    )

    missing_report["status"] = missing_report["missing_count"].apply(
        lambda x: "Tidak ada missing value" if x == 0 else "Terdapat missing value"
    )

    missing_report.to_csv(out / "missing_value_report.csv", index=False)

    # Menghapus gambar yang memiliki isi file identik.
    clean = audit.loc[~audit["is_duplicate"]].copy()

    duplicate_rows = audit.loc[audit["is_duplicate"]]

    # Memeriksa gambar identik yang memiliki label berbeda.
    conflicts = []

    for digest, group in audit.groupby("sha256"):
        if group["label"].nunique() > 1:
            conflicts.append(
                {
                    "sha256": digest,
                    "labels": ";".join(sorted(group["label"].unique())),
                    "paths": " || ".join(group["path"].tolist()),
                }
            )

    conflict_df = pd.DataFrame(conflicts, columns=["sha256", "labels", "paths"])

    conflict_df.to_csv(out / "cross_class_duplicate_conflicts.csv", index=False)

    if conflicts:
        raise SystemExit(
            "Ditemukan gambar identik dengan label berbeda. "
            "Periksa cross_class_duplicate_conflicts.csv."
        )

    # Memastikan dataset memiliki minimal dua kelas.
    if clean["label"].nunique() < 2:
        raise SystemExit("Klasifikasi membutuhkan minimal dua kelas.")

    counts = clean["label"].value_counts().sort_index()

    if counts.min() < 2:
        raise SystemExit("Ada kelas dengan kurang dari dua gambar unik.")

    # Membandingkan distribusi kelas sebelum dan sesudah deduplikasi.
    before_counts = audit["label"].value_counts().sort_index()

    after_counts = clean["label"].value_counts().sort_index()

    distribution_before_after = (
        pd.DataFrame(
            {"before_deduplication": before_counts, "after_deduplication": after_counts}
        )
        .fillna(0)
        .astype(int)
    )

    distribution_before_after.to_csv(out / "class_distribution_before_after.csv")

    # Grafik distribusi kelas sebelum dan sesudah deduplikasi.
    ax = distribution_before_after.plot(kind="bar", figsize=(9, 5), rot=0)

    ax.set_title("Distribusi Kelas Sebelum dan Sesudah Deduplikasi")
    ax.set_xlabel("Kelas")
    ax.set_ylabel("Jumlah Gambar")
    ax.legend(["Sebelum deduplikasi", "Sesudah deduplikasi"])

    plt.tight_layout()
    plt.savefig(plot_dir / "class_distribution_before_after.png", dpi=160)
    plt.close()

    # Membagi dataset secara stratified dengan rasio 80:20.
    train_df, test_df = train_test_split(
        clean[["path", "label"]],
        test_size=args.test_size,
        random_state=args.seed,
        stratify=clean["label"],
    )

    train_df = train_df.copy()
    test_df = test_df.copy()

    train_df["split"] = "train"
    test_df["split"] = "test"

    split = pd.concat([train_df, test_df], ignore_index=True)

    split = split.sample(frac=1, random_state=args.seed).reset_index(drop=True)

    split.to_csv(out / "split_manifest.csv", index=False)

    clean[["path", "label", "sha256", "width", "height", "format"]].to_csv(
        out / "clean_manifest.csv", index=False
    )

    # Menghitung distribusi kelas pada data training dan testing.
    distribution = (
        split.groupby(["split", "label"]).size().rename("count").reset_index()
    )

    distribution.to_csv(out / "class_distribution.csv", index=False)

    # Grafik pembagian data training dan testing.
    pivot_distribution = distribution.pivot(
        index="label", columns="split", values="count"
    )

    ax = pivot_distribution.plot(kind="bar", figsize=(9, 5), rot=0)

    ax.set_title("Distribusi Data Training dan Testing")
    ax.set_xlabel("Kelas")
    ax.set_ylabel("Jumlah Gambar")
    ax.legend(title="Pembagian Data")

    plt.tight_layout()
    plt.savefig(plot_dir / "class_distribution_split.png", dpi=160)
    plt.close()

    # Menampilkan ringkasan hasil audit.
    print("\nAUDIT DAN PREPROCESSING SELESAI")
    print("--------------------------------")
    print(f"Total gambar ditemukan : {len(image_paths)}")
    print(f"Gambar valid           : {len(audit)}")
    print(f"Gambar tidak valid     : {len(bad)}")
    print(f"Duplikat identik       : {len(duplicate_rows)}")
    print(f"Gambar unik            : {len(clean)}")
    print(f"Data training          : {len(train_df)}")
    print(f"Data testing           : {len(test_df)}")

    print("\nPEMERIKSAAN MISSING VALUE")
    print(missing_report.to_string(index=False))

    print("\nTotal missing value:", int(missing_report["missing_count"].sum()))

    print("\nDISTRIBUSI DATA")
    print(distribution.to_string(index=False))

    print("\nMetadata tersimpan di:")
    print(out.resolve())

    print("\nGrafik tersimpan di:")
    print(plot_dir.resolve())


if __name__ == "__main__":
    main()
