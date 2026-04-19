"""
main.py
-------
Master runner — executes the full Employee Performance Predictor pipeline
in one command: python main.py
"""

import os
import sys
import time

# ── Ensure we run from project root ───────────────────────────────────────────
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

BANNER = """
╔══════════════════════════════════════════════════════════╗
║     EMPLOYEE PERFORMANCE PREDICTOR — Full Pipeline       ║
║     Built with Python + Scikit-learn + XGBoost           ║
╚══════════════════════════════════════════════════════════╝
"""

def section(title):
    print(f"\n{'─'*58}")
    print(f"  {title}")
    print(f"{'─'*58}")


def main():
    print(BANNER)
    start = time.time()

    # ── Phase 1: Generate dataset ──────────────────────────────────────────────
    section("PHASE 1 │ Generating Synthetic HR Dataset")
    from src.data_generator import *  # noqa: runs module-level code
    import importlib, src.data_generator as dg
    importlib.reload(dg)  # ensure fresh run

    # Run each module as subprocess so imports are clean
    import subprocess

    phases = [
        ("Phase 1 — Data Generation",   "src/data_generator.py"),
        ("Phase 2 — Preprocessing",      "src/preprocessing.py"),
        ("Phase 3 — EDA",                "src/eda.py"),
        ("Phase 4 — Model Training",     "src/model.py"),
        ("Phase 5 — Insights Dashboard", "src/insights.py"),
        ("Phase 6 — Prediction Demo",    "src/predict.py"),
    ]

    for name, script in phases:
        section(name)
        result = subprocess.run(
            [sys.executable, script],
            capture_output=False,
            text=True
        )
        if result.returncode != 0:
            print(f"\n❌  Error in {script}. Check output above.")
            sys.exit(1)

    elapsed = time.time() - start
    print(f"""
╔══════════════════════════════════════════════════════════╗
║  ✅  PIPELINE COMPLETE  ({elapsed:.1f}s)
║                                                          ║
║  📁 data/         →  employee_data.csv, processed_data  ║
║  📊 images/       →  14 charts saved                    ║
║  🤖 models/       →  best_model.pkl, scaler.pkl         ║
║  📋 outputs/      →  model_results.csv, predictions.csv ║
╚══════════════════════════════════════════════════════════╝
""")


if __name__ == '__main__':
    main()
