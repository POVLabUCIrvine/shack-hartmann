"""
processing/centroid.py — Spot centroiding.

Two methods:

1. centroid_in_boxes()  [main method, used every frame]
   One box ("subaperture") per lenslet, centred on a known position
   (normally the calibrated reference spot position). Inside each box we
   compute the centre of gravity (CoG):
        x_c = sum(I * x) / sum(I),   y_c = sum(I * y) / sum(I)
   Boxes with too little light are marked invalid (NaN), so a missing or
   blocked spot never produces a fake slope.
   Optional refinement: re-centre a smaller window on the spot and repeat,
   which ignores more of the noisy box and reduces centroid noise.

2. detect_spots()  [used for setup / calibration]
   Finds every bright blob in a thresholded image without needing a grid,
   using connected components, and returns each blob's CoG.

Input images should already be preprocessed (background-subtracted and
thresholded) by processing/preprocessing.py.

Pixel convention: x = column, y = row, integer coordinates = pixel centres.

Run the self-test from the project root (D:\\shwfs) with:
    python -m processing.centroid
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

import config


@dataclass
class CentroidResult:
    xy: np.ndarray     # (N, 2) centroid (x, y) in pixels; NaN where invalid
    flux: np.ndarray   # (N,) total counts in the box
    valid: np.ndarray  # (N,) bool, True where a usable spot was found

    @property
    def n_valid(self) -> int:
        return int(self.valid.sum())


# ---------------------------------------------------------------------------
# Box (subaperture) centroiding
# ---------------------------------------------------------------------------
def _cog_window(image: np.ndarray, cx: float, cy: float, half: float):
    """
    Centre of gravity of all pixels whose CENTRES lie within a square of
    half-width `half` around (cx, cy). Works with non-integer box sizes.
    Returns (x, y, flux) or None if the window is empty / off the image.
    """
    h, w = image.shape
    c_lo = max(int(np.ceil(cx - half)), 0)
    c_hi = min(int(np.floor(cx + half)), w - 1)
    r_lo = max(int(np.ceil(cy - half)), 0)
    r_hi = min(int(np.floor(cy + half)), h - 1)
    if c_lo > c_hi or r_lo > r_hi:
        return None

    win = image[r_lo:r_hi + 1, c_lo:c_hi + 1]
    flux = win.sum()
    if flux <= 0:
        return None
    cols = np.arange(c_lo, c_hi + 1)
    rows = np.arange(r_lo, r_hi + 1)
    x = (win.sum(axis=0) * cols).sum() / flux
    y = (win.sum(axis=1) * rows).sum() / flux
    return x, y, flux


def centroid_in_boxes(image: np.ndarray,
                      centers_xy: np.ndarray,
                      box_px: float = config.PITCH_PX,
                      min_flux: float = 0.0,
                      refine_px: float | None = None,
                      refine_iters: int = 2) -> CentroidResult:
    """
    Centre-of-gravity centroid inside one box per lenslet.

    image      : preprocessed (background-subtracted, thresholded) frame
    centers_xy : (N, 2) box centres in pixels, usually the reference spot positions
    box_px     : box width in pixels (default = lenslet pitch, 31.25 px)
    min_flux   : boxes with total counts <= this are marked invalid
    refine_px  : if given, re-centre a window of this width on the spot and
                 recompute `refine_iters` times ((must be wider than the whole spot, e.g. 8 * spot sigma ≈ 22 px))
    """
    image = np.asarray(image, dtype=np.float64)
    centers_xy = np.asarray(centers_xy, dtype=np.float64)
    n = len(centers_xy)
    xy = np.full((n, 2), np.nan)
    flux = np.zeros(n)
    half = box_px / 2

    for k, (cx, cy) in enumerate(centers_xy):
        res = _cog_window(image, cx, cy, half)
        if res is None or res[2] <= min_flux:
            continue
        x, y, f = res

        if refine_px:
            for _ in range(refine_iters):
                r = _cog_window(image, x, y, refine_px / 2)
                if r is None:
                    break
                x, y, _ = r

        xy[k] = (x, y)
        flux[k] = f

    valid = ~np.isnan(xy[:, 0])
    return CentroidResult(xy, flux, valid)


# ---------------------------------------------------------------------------
# Grid-free spot detection
# ---------------------------------------------------------------------------
def detect_spots(image: np.ndarray, min_flux: float = 0.0, min_area_px: int = 4) -> CentroidResult:
    """
    Find every connected bright blob in a thresholded image and return its
    brightness-weighted centroid. No grid needed — used to locate spots
    during calibration. Blobs smaller than min_area_px pixels or with
    flux <= min_flux are discarded (hot pixels, noise).
    """
    image = np.asarray(image, dtype=np.float64)
    mask = (image > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    lab = labels.ravel()
    vals = image.ravel()
    yy, xx = np.indices(image.shape)
    flux = np.bincount(lab, weights=vals, minlength=n)
    sx = np.bincount(lab, weights=vals * xx.ravel(), minlength=n)
    sy = np.bincount(lab, weights=vals * yy.ravel(), minlength=n)

    keep = np.arange(n) != 0  # label 0 is the background
    keep &= stats[:, cv2.CC_STAT_AREA] >= min_area_px
    keep &= flux > min_flux

    f = flux[keep]
    xy = np.column_stack([sx[keep] / f, sy[keep] / f])
    return CentroidResult(xy, f, np.ones(len(f), dtype=bool))


# ---------------------------------------------------------------------------
# Self-test (no external images needed)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from processing.preprocessing import average_frames, preprocess

    rng = np.random.default_rng(1)
    pitch = config.PITCH_PX
    sigma = config.SPOT_SIGMA_PX
    n_side = 8
    margin = 20.0
    size = int(np.ceil(2 * margin + n_side * pitch))

    # Reference grid (box centres) and true spot positions shifted by up to ±5 px
    i, j = np.meshgrid(np.arange(n_side), np.arange(n_side))
    ref = np.column_stack([(margin + (i.ravel() + 0.5) * pitch),
                           (margin + (j.ravel() + 0.5) * pitch)])
    true = ref + rng.uniform(-5, 5, ref.shape)
    missing = 10                       # this lenslet gets no light

    # Render spots
    yy, xx = np.indices((size, size))
    signal = np.zeros((size, size))
    for k, (x0, y0) in enumerate(true):
        if k == missing:
            continue
        signal += 3000 * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sigma ** 2))

    bg, rn = 100.0, 5.0
    background = average_frames(bg + rng.normal(0, rn, (size, size)) for _ in range(10))
    sample = rng.poisson(signal) + bg + rng.normal(0, rn, (size, size))
    processed, level = preprocess(sample, background)

    # Method 1: boxes centred on the reference grid
    res = centroid_in_boxes(processed, ref, min_flux=1000)
    err = np.hypot(*(res.xy[res.valid] - true[res.valid]).T)

    res_r = centroid_in_boxes(processed, ref, min_flux=1000, refine_px=8 * sigma)
    err_r = np.hypot(*(res_r.xy[res_r.valid] - true[res_r.valid]).T)

    # Method 2: grid-free detection
    det = detect_spots(processed, min_flux=1000)
    # match each detected spot to its nearest true spot
    d = np.hypot(det.xy[:, None, 0] - true[None, :, 0], det.xy[:, None, 1] - true[None, :, 1])
    det_err = d.min(axis=1)

    print("Centroid self-test")
    print("------------------")
    print(f"Spots: {n_side}x{n_side} grid, pitch {pitch:.2f} px, sigma {sigma:.2f} px, "
          f"shifts up to ±5 px, 1 spot missing")
    print(f"Box method:        {res.n_valid} valid, RMS error {np.sqrt(np.mean(err**2)):.4f} px, "
          f"max {err.max():.4f} px")
    print(f"Box + refinement:  {res_r.n_valid} valid, RMS error {np.sqrt(np.mean(err_r**2)):.4f} px, "
          f"max {err_r.max():.4f} px")
    print(f"Spot detection:    {len(det.xy)} found, RMS error {np.sqrt(np.mean(det_err**2)):.4f} px")

    checks = {
        "box method finds 63 valid spots": res.n_valid == n_side**2 - 1,
        "missing spot flagged invalid": not res.valid[missing],
        "box method RMS error < 0.05 px": np.sqrt(np.mean(err**2)) < 0.05,
        "refinement RMS error < 0.05 px": np.sqrt(np.mean(err_r**2)) < 0.05,
        "detection finds 63 spots": len(det.xy) == n_side**2 - 1,
        "detection RMS error < 0.05 px": np.sqrt(np.mean(det_err**2)) < 0.05,
    }
    print()
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")