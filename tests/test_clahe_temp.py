import sys
import subprocess
from pathlib import Path
import cv2
import numpy as np

def read_img(path: Path):
    return cv2.imread(str(path))


def mean_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a.astype(np.int16) - b.astype(np.int16))))


def test_clahe_applies_temp_by_default(tmp_path):
    inp = tmp_path / "inputs"
    inp.mkdir()
    img_path = inp / "sample.jpg"
    # create an image with slight yellow cast
    img = np.full((64,64,3), (200, 200, 170), dtype=np.uint8)  # BGR slight yellow
    cv2.imwrite(str(img_path), img)

    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "restore.py"

    # Run with default (should apply temperature after CLAHE)
    cmd1 = [sys.executable, str(script), "--input", str(inp), "--method", "clahe_adaptive", "--temp_shift", "-20"]
    res1 = subprocess.run(cmd1, capture_output=True, text=True, timeout=30)
    assert res1.returncode == 0, res1.stderr
    out1 = read_img(inp / "processed" / "clahe_adaptive" / "sample.jpg")

    # Run with explicit disable of temp: --no-apply-temp-to-clahe
    inp2 = tmp_path / "inputs2"
    inp2.mkdir()
    img_path2 = inp2 / "sample.jpg"
    cv2.imwrite(str(img_path2), img)
    cmd2 = [sys.executable, str(script), "--input", str(inp2), "--method", "clahe_adaptive", "--temp_shift", "-20", "--no-apply-temp-to-clahe"]
    res2 = subprocess.run(cmd2, capture_output=True, text=True, timeout=30)
    assert res2.returncode == 0, res2.stderr
    out2 = read_img(inp2 / "processed" / "clahe_adaptive" / "sample.jpg")

    diff = mean_abs_diff(out1, out2)
    assert diff > 0.5, f"Expected a visible difference, got mean diff {diff}"