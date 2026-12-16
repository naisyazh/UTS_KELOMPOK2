#!/usr/bin/env python3
"""
Train all 6 scenarios sequentially and collect results.
Created by Naisya for comprehensive CNN scenario comparison.
"""

import subprocess
import sys
import time
from pathlib import Path
import json
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=["S1", "S2", "S3", "S4", "S5", "S6"],
        help="Contoh: --scenarios S1 S2",
    )
    parser.add_argument("--data-dir", default="data/dataset")
    args = parser.parse_args()
    scenarios = args.scenarios

    print("=" * 70)
    print("TRAINING ALL 6 SCENARIOS - Naisya's Comprehensive Comparison")
    print("=" * 70)

    results = {}
    overall_start = time.time()

    for scenario in scenarios:
        print(f"\n{'=' * 70}")
        print(f"Starting {scenario}...")
        print(f"{'=' * 70}\n")

        scenario_start = time.time()

        try:
            # Run training script for this scenario
            result = subprocess.run(
                [
                    sys.executable,
                    "src/train_scenario.py",
                    "--scenario",
                    scenario,
                    "--data-dir",
                    args.data_dir,
                ],
                check=True,
                text=True,
            )

            scenario_duration = time.time() - scenario_start
            results[scenario] = {
                "status": "SUCCESS",
                "duration_minutes": scenario_duration / 60,
            }

            print(f"\n✅ {scenario} completed in {scenario_duration/60:.2f} minutes")

        except subprocess.CalledProcessError as e:
            scenario_duration = time.time() - scenario_start
            results[scenario] = {
                "status": "FAILED",
                "duration_minutes": scenario_duration / 60,
                "error": str(e),
            }
            print(f"\n❌ {scenario} failed after {scenario_duration/60:.2f} minutes")
            print(f"Error: {e}")

    overall_duration = time.time() - overall_start

    # Save training summary
    summary = {
        "total_scenarios": len(scenarios),
        "successful": sum(1 for r in results.values() if r["status"] == "SUCCESS"),
        "failed": sum(1 for r in results.values() if r["status"] == "FAILED"),
        "total_duration_minutes": overall_duration / 60,
        "scenarios": results,
    }

    output_dir = Path("outputs/metrics")
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_name = (
        "training_summary.json"
        if len(scenarios) == 6
        else "training_summary_" + "_".join(scenarios) + ".json"
    )
    with open(output_dir / summary_name, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Print final summary
    print("\n" + "=" * 70)
    print("TRAINING SUMMARY")
    print("=" * 70)
    print(f"Total scenarios: {summary['total_scenarios']}")
    print(f"Successful: {summary['successful']}")
    print(f"Failed: {summary['failed']}")
    print(f"Total time: {summary['total_duration_minutes']:.2f} minutes")
    print("=" * 70)

    for scenario, data in results.items():
        status_icon = "✅" if data["status"] == "SUCCESS" else "❌"
        print(
            f"{status_icon} {scenario}: {data['status']} ({data['duration_minutes']:.2f} min)"
        )

    print("\nResults saved to: outputs/metrics/training_summary.json")

    if summary["failed"] > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
