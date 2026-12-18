"""Run the independent rank and grouped uncertainty checks against the release."""

import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent

if __name__ == "__main__":
    for script in (
        "rank_metrics",
        "depthsummary40",
        "exposuresummary40",
        "samplingsummary41",
        "crosssummary42",
        "geometrysummary45",
        "pathsummary45",
        "lossSummary46",
        "sourceSummary47",
        "sourceSummary48",
        "timingSummary46",
    ):
        result = subprocess.run(
            [sys.executable, str(BASE / (script + ".py")), str(BASE.parent / "data")],
            capture_output=True,
            text=True,
        )
        if result.returncode:
            print(result.stdout)
            print(result.stderr, file=sys.stderr)
            raise SystemExit(result.returncode)
        print(script, result.stdout.strip().splitlines()[-1], flush=True)
