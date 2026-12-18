"""Render manuscript plots from the derived measurements in this repository."""

from pathlib import Path
import os
import runpy
import sys

ROOT = Path(__file__).resolve().parent


def render():
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    Path("figures").mkdir(exist_ok=True)
    for name in ["architecture", "contrast", "comparisons", "structural", "ranks", "exposure"]:
        print("Rendering", name, flush=True)
        runpy.run_path(str(ROOT / "plots" / (name + ".py")))
    for fig in ["1", "2", "3", "4", "S1", "S2", "TOC"]:
        for suffix in ("png", "svg"):
            out = Path("figures") / f"Fig{fig}.{suffix}"
            if not out.is_file() or not out.stat().st_size:
                raise RuntimeError(f"Missing {out}")


if __name__ == "__main__":
    render()
