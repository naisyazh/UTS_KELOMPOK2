#!/usr/bin/env python3
"""
Melatih semua atau sebagian skenario secara berurutan.

Pembagian skenario sesuai tabel soal UTS Kelompok 2:
  Isna  → S1 (Baseline), S2 (PCA)
  Naisya → S3 (Imbalanced 1 / ROS), S4 (Imbalanced 2 / SMOTE)
  Ocha  → S5 (PCA + ROS), S6 (PCA + SMOTE)

Contoh penggunaan:
  python src/train_all_scenarios.py                          # semua skenario
  python src/train_all_scenarios.py --scenarios S3 S4        # hanya Naisya
  python src/train_all_scenarios.py --who naisya             # pakai nama
  python src/train_all_scenarios.py --data-dir data/dataset
"""

import subprocess
import sys
import time
import json
import argparse
from pathlib import Path


# Pembagian skenario per orang
PEMBAGIAN = {
    "isna"  : ["S1", "S2"],
    "naisya": ["S3", "S4"],
    "ocha"  : ["S5", "S6"],
}

ALL_SCENARIOS = ["S1", "S2", "S3", "S4", "S5", "S6"]

NAMA_SKENARIO = {
    "S1": "Baseline",
    "S2": "PCA",
    "S3": "Imbalanced 1 (ROS)",
    "S4": "Imbalanced 2 (SMOTE)",
    "S5": "PCA + ROS",
    "S6": "PCA + SMOTE",
}


def main():
    parser = argparse.ArgumentParser(
        description="Training semua atau sebagian skenario CNN."
    )
    parser.add_argument(
        "--scenarios", nargs="+",
        choices=ALL_SCENARIOS,
        help="Skenario yang akan dilatih, contoh: --scenarios S3 S4",
    )
    parser.add_argument(
        "--who",
        choices=["isna", "naisya", "ocha", "all"],
        default=None,
        help="Pilih berdasarkan nama anggota kelompok",
    )
    parser.add_argument(
        "--data-dir", default="data/dataset",
        help="Folder dataset, default: data/dataset",
    )
    parser.add_argument(
        "--config", default="configs/scenarios.json",
        help="File konfigurasi skenario",
    )
    args = parser.parse_args()

    # Tentukan skenario yang akan dilatih
    if args.scenarios:
        scenarios = args.scenarios
    elif args.who and args.who != "all":
        scenarios = PEMBAGIAN[args.who]
    else:
        scenarios = ALL_SCENARIOS

    print("=" * 65)
    print("TRAINING SKENARIO CNN – UTS Kelompok 2")
    print("=" * 65)
    print(f"Skenario yang akan dilatih: {scenarios}")
    for s in scenarios:
        print(f"  {s}: {NAMA_SKENARIO.get(s, '?')}")
    print()

    results = {}
    overall_start = time.time()

    for scenario in scenarios:
        print(f"\n{'='*65}")
        print(f"▶ Memulai {scenario}: {NAMA_SKENARIO.get(scenario, '')}")
        print(f"{'='*65}\n")

        t_start = time.time()
        try:
            subprocess.run(
                [
                    sys.executable,
                    "src/train_scenario.py",
                    "--scenario", scenario,
                    "--data-dir", args.data_dir,
                    "--config",   args.config,
                ],
                check=True,
                text=True,
            )
            duration = time.time() - t_start
            results[scenario] = {
                "status"           : "SUCCESS",
                "duration_minutes" : round(duration / 60, 2),
            }
            print(f"\n✅ {scenario} selesai dalam {duration/60:.2f} menit")

        except subprocess.CalledProcessError as e:
            duration = time.time() - t_start
            results[scenario] = {
                "status"           : "FAILED",
                "duration_minutes" : round(duration / 60, 2),
                "error"            : str(e),
            }
            print(f"\n❌ {scenario} gagal setelah {duration/60:.2f} menit")
            print(f"   Error: {e}")

    total_duration = time.time() - overall_start

    # Simpan ringkasan training
    summary = {
        "total_scenarios"       : len(scenarios),
        "successful"            : sum(1 for r in results.values() if r["status"] == "SUCCESS"),
        "failed"                : sum(1 for r in results.values() if r["status"] == "FAILED"),
        "total_duration_minutes": round(total_duration / 60, 2),
        "scenarios"             : results,
    }

    output_dir  = Path("outputs/metrics")
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_name = (
        "training_summary.json"
        if set(scenarios) == set(ALL_SCENARIOS)
        else "training_summary_" + "_".join(scenarios) + ".json"
    )
    with open(output_dir / summary_name, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Print ringkasan akhir
    print(f"\n{'='*65}")
    print("RINGKASAN TRAINING")
    print(f"{'='*65}")
    print(f"Total skenario   : {summary['total_scenarios']}")
    print(f"Berhasil         : {summary['successful']}")
    print(f"Gagal            : {summary['failed']}")
    print(f"Total waktu      : {summary['total_duration_minutes']:.2f} menit")
    print()
    for s, data in results.items():
        icon = "✅" if data["status"] == "SUCCESS" else "❌"
        print(f"  {icon} {s} ({NAMA_SKENARIO.get(s,'?')}): "
              f"{data['status']} – {data['duration_minutes']:.2f} menit")

    print(f"\nRingkasan disimpan di: outputs/metrics/{summary_name}")

    if summary["failed"] > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
