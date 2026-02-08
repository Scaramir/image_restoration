import sys
import subprocess
from pathlib import Path
import cv2
import numpy as np


def test_smoke_bicubic_sr(tmp_path):
    """Smoke test: run `restore.py` with bicubic SR on a tiny image and assert outputs exist.

    This test intentionally uses the lightweight bicubic backend to avoid
    external model downloads or heavy dependencies in CI.
    """
    # Prepare input
    inp = tmp_path / "inputs"
    inp.mkdir()
    img_path = inp / "sample.jpg"
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    img[8:24, 8:24] = [120, 100, 80]
    cv2.imwrite(str(img_path), img)

    # Run the CLI using the same Python executable for reliability
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "restore.py"
    cmd = [sys.executable, str(script),
           "--input", str(inp),
           "--sr", "--sr-method", "bicubic",
           "--sr-tile-size", "64", "--sr-overlap", "8",
           "--method", "all_methods"]

    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    print(res.stdout)
    print(res.stderr)
    assert res.returncode == 0, f"restore.py failed: {res.stderr}"

    out_dir = inp / "processed"
    assert (out_dir / "lab_shift" / "sample.jpg").exists()
    assert (out_dir / "clahe_adaptive" / "sample.jpg").exists()
