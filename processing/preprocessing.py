"""
processing/preprocessing.py — Image loading, background subtraction, thresholding.

Pipeline position:
    raw frame (laser ON)  ─┐
                           ├─> subtract background ─> threshold ─> centroiding
    background (laser OFF)─┘

Why each step matters:
  - Background subtraction removes the sensor's dark offset, fixed-pattern
    noise and stray light, so only laser light remains.
  - Thresholding zeroes the remaining low-level noise. Without it, the
    noise spread across a subaperture pulls every centroid toward the
    centre of its box (a systematic bias, not just random error).

All functions work on float64 arrays so negative values after subtraction
are preserved until thresholding decides what to keep.

Run the self-test from the project root (D:\\shwfs) with:
    python -m processing.preprocessing
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

IMAGE_EXTS = {".png", ".tif", ".tiff", ".bmp"}
TEXT_EXTS = {".txt", ".csv", ".dat"}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_image(path: str | Path) -> np.ndarray:
    """
    Load a single-channel image as a float64 array.

    Supports 8/16-bit PNG/TIFF/BMP (from the camera or OpticStudio),
    .npy arrays, and plain-text matrices (.txt/.csv/.dat, e.g. OpticStudio
    text exports, which may be UTF-16 and contain header lines).
    """
    path = Path(path)
    ext = path.suffix.lower()

    if ext in IMAGE_EXTS:
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)  # keeps 16-bit data
        if img is None:
            raise IOError(f"Could not read image: {path}")
        if img.ndim == 3:  # colour file -> convert to grayscale
            img = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)
    elif ext == ".npy":
        img = np.load(path)
    elif ext in TEXT_EXTS:
        img = _load_text_matrix(path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    img = np.asarray(img, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError(f"Expected a 2-D image, got shape {img.shape} from {path}")
    return img


def _load_text_matrix(path: Path) -> np.ndarray:
    """
    Read a numeric matrix from a text file, skipping any header/comment lines.
    Lines that are not entirely numbers are ignored; of the numeric lines,
    only those with the most common length are kept (drops stray header numbers).
    """
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = raw.decode("utf-16")
    else:
        text = raw.decode("utf-8", errors="ignore")

    rows = []
    for line in text.splitlines():
        tokens = line.replace(",", " ").split()
        if not tokens:
            continue
        try:
            rows.append([float(t) for t in tokens])
        except ValueError:
            continue  # header or comment line

    if not rows:
        raise ValueError(f"No numeric data found in {path}")
    width = Counter(len(r) for r in rows).most_common(1)[0][0]
    return np.array([r for r in rows if len(r) == width], dtype=np.float64)


def average_frames(frames: Iterable[np.ndarray]) -> np.ndarray:
    """Average several frames (e.g. multiple laser-off shots) to reduce noise."""
    stack = np.stack([np.asarray(f, dtype=np.float64) for f in frames])
    return stack.mean(axis=0)


def load_and_average(paths: Iterable[str | Path]) -> np.ndarray:
    """Load several image files and return their average."""
    return average_frames(load_image(p) for p in paths)


# ---------------------------------------------------------------------------
# Background subtraction
# ---------------------------------------------------------------------------
def subtract_background(sample: np.ndarray, background: np.ndarray) -> np.ndarray:
    """
    I_corrected = I_sample - I_background.
    Result can contain small negative values (noise); thresholding handles them.
    """
    sample = np.asarray(sample, dtype=np.float64)
    background = np.asarray(background, dtype=np.float64)
    if sample.shape != background.shape:
        raise ValueError(f"Shape mismatch: sample {sample.shape} vs background {background.shape}")
    return sample - background


# ---------------------------------------------------------------------------
# Thresholding
# ---------------------------------------------------------------------------
def estimate_noise(image: np.ndarray) -> float:
    """
    Robust estimate of the noise standard deviation using the median absolute
    deviation (MAD). Works even though the image contains bright spots,
    because most pixels are background.
    """
    image = np.asarray(image, dtype=np.float64)
    med = np.median(image)
    return float(1.4826 * np.median(np.abs(image - med)))


def auto_threshold_level(image: np.ndarray, k_sigma: float = 5.0) -> float:
    """Threshold = background median + k_sigma * noise."""
    return float(np.median(image) + k_sigma * estimate_noise(image))


def apply_threshold(image: np.ndarray, level: float, subtract: bool = True) -> np.ndarray:
    """
    Zero every pixel below `level`.

    subtract=True  -> out = max(I - level, 0)   (recommended: also removes the
                      pedestal under the spot, giving less centroid bias)
    subtract=False -> out = I if I >= level else 0
    """
    image = np.asarray(image, dtype=np.float64)
    if subtract:
        return np.clip(image - level, 0.0, None)
    return np.where(image >= level, image, 0.0)


# ---------------------------------------------------------------------------
# Full preprocessing step
# ---------------------------------------------------------------------------
def preprocess(sample: np.ndarray,
               background: np.ndarray | None = None,
               threshold_level: float | None = None,
               k_sigma: float = 5.0,
               subtract_threshold: bool = True) -> tuple[np.ndarray, float]:
    """
    Background-subtract and threshold one frame.

    Returns (processed_image, threshold_level_used).
    If threshold_level is None it is chosen automatically from the noise.
    """
    img = np.asarray(sample, dtype=np.float64)
    if background is not None:
        img = subtract_background(img, background)
    if threshold_level is None:
        threshold_level = auto_threshold_level(img, k_sigma)
    return apply_threshold(img, threshold_level, subtract_threshold), threshold_level


# ---------------------------------------------------------------------------
# Self-test (no external images needed)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import tempfile

    def centre_of_gravity(img):
        yy, xx = np.indices(img.shape)
        total = img.sum()
        return (xx * img).sum() / total, (yy * img).sum() / total

    rng = np.random.default_rng(0)
    H, W = 101, 101
    yy, xx = np.indices((H, W))

    # One spot, deliberately off-centre, sized like our real spots (sigma ≈ 2.78 px)
    x0, y0, sigma = 35.3, 62.8, 2.78
    spot = 3000 * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sigma ** 2))

    bg_level, read_noise = 100.0, 5.0
    backgrounds = [bg_level + rng.normal(0, read_noise, (H, W)) for _ in range(10)]
    sample = rng.poisson(spot) + bg_level + rng.normal(0, read_noise, (H, W))

    background = average_frames(backgrounds)
    processed, level = preprocess(sample, background)

    raw_cx, raw_cy = centre_of_gravity(sample)
    cx, cy = centre_of_gravity(processed)
    raw_err = np.hypot(raw_cx - x0, raw_cy - y0)
    err = np.hypot(cx - x0, cy - y0)

    noise = estimate_noise(subtract_background(sample, background))
    expected_noise = read_noise * np.sqrt(1 + 1 / len(backgrounds))

    print("Preprocessing self-test")
    print("-----------------------")
    print(f"Estimated noise:          {noise:.2f} counts (expected ≈ {expected_noise:.2f})")
    print(f"Auto threshold level:     {level:.1f} counts")
    print(f"True spot centre:         ({x0:.2f}, {y0:.2f})")
    print(f"Centroid WITHOUT preproc: ({raw_cx:.2f}, {raw_cy:.2f})  error {raw_err:.2f} px")
    print(f"Centroid WITH preproc:    ({cx:.2f}, {cy:.2f})  error {err:.3f} px")

    # Text-file loader test (UTF-16 with a header, like OpticStudio exports)
    test = rng.integers(0, 4096, (5, 7)).astype(float)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "test.txt"
        lines = ["Listing of detector data", "Units: counts", ""]
        lines += ["\t".join(f"{v:.1f}" for v in row) for row in test]
        p.write_text("\n".join(lines), encoding="utf-16")
        loaded = load_image(p)
    text_ok = loaded.shape == test.shape and np.allclose(loaded, test)

    checks = {
        "noise estimate within 15%": abs(noise - expected_noise) / expected_noise < 0.15,
        "centroid error < 0.05 px after preprocessing": err < 0.05,
        "preprocessing reduces centroid error": err < raw_err,
        "text-file loader (UTF-16 + header)": text_ok,
    }
    print()
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")