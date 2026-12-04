"""
processing/slopes.py — Spot displacements -> local wavefront slopes.

For every lenslet:
    displacement = measured centroid - reference centroid        (pixels)
    slope        = displacement * pixel_size / focal_length      (radians)

Slopes are returned in the LENSLET GRID frame (along the MLA's columns i
and rows j), not the camera's pixel axes. The MLA is slightly rotated
relative to the camera (measured during reference calibration), and the
reconstructors work on the lenslet grid, so we rotate here once.

Slopes are dW/dx and dW/dy where W is the wavefront (optical path
difference). Invalid spots (missing / too dim) stay NaN.

Run the self-test from the project root (D:\\shwfs) with:
    python -m processing.slopes
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

import config
from calibration.reference import Reference
from processing.centroid import CentroidResult, centroid_in_boxes


@dataclass
class SlopeResult:
    slopes: np.ndarray           # (N, 2) dW/dx, dW/dy in grid frame (rad); NaN if invalid
    displacement_px: np.ndarray  # (N, 2) measured - reference, camera frame (px)
    valid: np.ndarray            # (N,) bool
    ij: np.ndarray               # (N, 2) lenslet (column, row) index
    pitch_m: float               # physical lenslet pitch (for reconstruction)

    @property
    def n_valid(self) -> int:
        return int(self.valid.sum())

    def as_maps(self):
        """
        Arrange slopes on the 2-D lenslet grid.
        Returns (sx_map, sy_map, valid_map), each shaped (n_rows, n_cols);
        lenslets with no spot are NaN / False.
        """
        nx = int(self.ij[:, 0].max()) + 1
        ny = int(self.ij[:, 1].max()) + 1
        sx = np.full((ny, nx), np.nan)
        sy = np.full((ny, nx), np.nan)
        valid = np.zeros((ny, nx), dtype=bool)
        i, j = self.ij[:, 0], self.ij[:, 1]
        sx[j, i] = self.slopes[:, 0]
        sy[j, i] = self.slopes[:, 1]
        valid[j, i] = self.valid
        return sx, sy, valid


def compute_slopes(centroids: CentroidResult,
                   reference: Reference,
                   focal_m: float | None = None,
                   pixel_m: float | None = None,
                   remove_tilt: bool = False) -> SlopeResult:
    """
    Convert centroids (measured in boxes centred on the reference spots,
    so same order as reference.xy_px) into wavefront slopes.

    remove_tilt=True subtracts the mean slope (global tip/tilt), which is
    often dominated by beam pointing rather than the optic under test.
    """
    focal_m = focal_m or config.LENSLET_FOCAL_M
    pixel_m = pixel_m or config.PIXEL_SIZE_M
    if len(centroids.xy) != reference.n_spots:
        raise ValueError("Centroids and reference have different numbers of spots.")

    disp = centroids.xy - reference.xy_px
    disp[~centroids.valid] = np.nan

    # Camera frame -> lenslet grid frame (undo the MLA rotation)
    c, s = np.cos(reference.rotation_rad), np.sin(reference.rotation_rad)
    d_i = c * disp[:, 0] + s * disp[:, 1]
    d_j = -s * disp[:, 0] + c * disp[:, 1]
    slopes = np.column_stack([d_i, d_j]) * pixel_m / focal_m

    if remove_tilt:
        slopes = slopes - np.nanmean(slopes, axis=0)

    max_disp = np.nanmax(np.abs(disp)) if centroids.valid.any() else 0.0
    if max_disp > reference.pitch_px / 2:
        warnings.warn(f"Max spot displacement {max_disp:.1f} px exceeds half a pitch "
                      f"({reference.pitch_px / 2:.1f} px): spots may have crossed into "
                      f"neighbouring subapertures, so slopes there are unreliable.")

    return SlopeResult(slopes, disp, centroids.valid.copy(), reference.ij.copy(),
                       config.LENSLET_PITCH_M)


def measure_slopes(processed: np.ndarray, reference: Reference,
                   min_flux: float = 0.0, refine_px: float | None = None,
                   **kwargs) -> SlopeResult:
    """One-call measurement: box centroids around the reference spots, then slopes."""
    cen = centroid_in_boxes(processed, reference.xy_px, box_px=reference.pitch_px,
                            min_flux=min_flux, refine_px=refine_px)
    return compute_slopes(cen, reference, **kwargs)


# ---------------------------------------------------------------------------
# Self-test (no external images needed)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from scipy.spatial import cKDTree
    from calibration.reference import build_reference
    from processing.preprocessing import average_frames, preprocess

    rng = np.random.default_rng(3)
    sigma = config.SPOT_SIGMA_PX
    pitch_px = config.PITCH_PX
    f, pix = config.LENSLET_FOCAL_M, config.PIXEL_SIZE_M
    rot = np.deg2rad(0.5)
    n, size = 20, 720
    origin = np.array([45.3, 52.7])

    ii, jj = np.meshgrid(np.arange(n), np.arange(n))
    ii, jj = ii.ravel(), jj.ravel()
    keep = np.hypot(ii - (n - 1) / 2, jj - (n - 1) / 2) <= 9.5
    ii, jj = ii[keep], jj[keep]
    c, s = np.cos(rot), np.sin(rot)
    a, b = pitch_px * c, pitch_px * s
    ref_true = origin + np.column_stack([a * ii - b * jj, b * ii + a * jj])
    ref_true += rng.normal(0, 0.02, ref_true.shape)   # lenslet manufacturing jitter

    # Known wavefront in grid coordinates: tilt + defocus
    u = (ii - (n - 1) / 2) * config.LENSLET_PITCH_M
    v = (jj - (n - 1) / 2) * config.LENSLET_PITCH_M
    R = 10 * config.LENSLET_PITCH_M
    amp, tilt_x, tilt_y = 1.6e-6, 0.5e-3, -0.3e-3
    true_slopes = np.column_stack([tilt_x + 4 * amp * u / R**2,
                                   tilt_y + 4 * amp * v / R**2])

    # Grid-frame displacement -> camera frame
    dg = true_slopes * f / pix
    d_cam = np.column_stack([dg[:, 0] * c - dg[:, 1] * s, dg[:, 0] * s + dg[:, 1] * c])
    meas_true = ref_true + d_cam
    blocked = 100                                      # lenslet dark in the measurement

    def render(xy, skip=()):
        img = np.zeros((size, size))
        hw = int(np.ceil(5 * sigma))
        for k, (x0, y0) in enumerate(xy):
            if k in skip:
                continue
            c0, r0 = int(round(x0)), int(round(y0))
            yy, xx = np.mgrid[r0 - hw:r0 + hw + 1, c0 - hw:c0 + hw + 1]
            img[yy, xx] += 3000 * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sigma**2))
        return img

    bg, rn = 100.0, 5.0
    background = average_frames(bg + rng.normal(0, rn, (size, size)) for _ in range(10))
    flat = rng.poisson(render(ref_true)) + bg + rng.normal(0, rn, (size, size))
    meas = rng.poisson(render(meas_true, skip={blocked})) + bg + rng.normal(0, rn, (size, size))

    ref = build_reference(preprocess(flat, background)[0], min_flux=1000)
    res = measure_slopes(preprocess(meas, background)[0], ref, min_flux=1000)

    # Match reference spots to the true lenslets
    _, match = cKDTree(ref_true).query(ref.xy_px)
    truth = true_slopes[match]
    blocked_idx = int(np.flatnonzero(match == blocked)[0])
    err = res.slopes[res.valid] - truth[res.valid]
    rms_err = np.sqrt(np.mean(err**2))
    rms_true = np.sqrt(np.mean(truth**2))

    res_nt = measure_slopes(preprocess(meas, background)[0], ref, min_flux=1000, remove_tilt=True)
    sx, sy, vmap = res.as_maps()

    print("Slopes self-test")
    print("----------------")
    print(f"Lenslets:            {ref.n_spots} ({res.n_valid} valid)")
    print(f"Max displacement:    {np.nanmax(np.abs(res.displacement_px)):.2f} px")
    print(f"True slope RMS:      {rms_true*1e6:.1f} µrad")
    print(f"Slope error RMS:     {rms_err*1e6:.2f} µrad ({100*rms_err/rms_true:.2f}% of signal)")
    print(f"Mean slope (tilt):   measured ({np.nanmean(res.slopes[:,0])*1e3:.4f}, "
          f"{np.nanmean(res.slopes[:,1])*1e3:.4f}) mrad, "
          f"true ({truth[:,0].mean()*1e3:.4f}, {truth[:,1].mean()*1e3:.4f}) mrad")
    print(f"Slope maps:          {sx.shape[0]} x {sx.shape[1]} grid")

    checks = {
        "blocked lenslet is NaN": (not res.valid[blocked_idx]) and np.isnan(res.slopes[blocked_idx]).all(),
        f"{ref.n_spots - 1} valid slopes": res.n_valid == ref.n_spots - 1,
        "slope RMS error < 25 µrad": rms_err < 25e-6,
        "tilt removal gives zero mean": np.allclose(np.nanmean(res_nt.slopes, axis=0), 0, atol=1e-9),
        "maps hold every valid slope": int(vmap.sum()) == res.n_valid,
    }
    print()
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")