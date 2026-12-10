"""Run every experiment end-to-end and regenerate results/ (CPU, ~25 min on 2 cores).

    python scripts/benchmark.py            # all
    python scripts/benchmark.py --only fusion mapping deployment report
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEPS = {
    "fusion": "experiments/feature_alignment/run_fusion.py",
    "mapping": "experiments/mapping/run_mapping.py",
    "deployment": "experiments/deployment/run_benchmark.py",
    "report": "experiments/make_report.py",
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(STEPS))
    for s in ap.parse_args().only:
        print(f"=== {s} ===", flush=True)
        subprocess.check_call([sys.executable, os.path.join(ROOT, STEPS[s])], cwd=ROOT)
