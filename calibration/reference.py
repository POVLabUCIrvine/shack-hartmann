"""
calibration/reference.py — Reference spot positions and lenslet grid calibration.

The reference is "where every spot lands for a flat (or known) wavefront".
All later measurements are displacements relative to it.

build_reference() takes a preprocessed reference frame and:
  1. Detects every spot (grid-free, via processing.centroid.detect_spots).
  2. Estimates the grid pitch and ROTATION of the MLA relative to the camera
     from nearest-neighbour vectors (alignment is never perfect).
  3. Assigns each spot an integer lenslet index (column i, row j) — needed by
     the reconstructors to know which spots are neighbours.
  4. Least-squares fits an ideal grid:
         x = x0 + a*i - b*j,   y = y0 + b*i + a*j
     with pitch = sqrt(a^2 + b^2), rotation = atan2(b, a).
  5. Re-centroids every spot with the box method (same method used on
     measurement frames, so reference and measurement are consistent).

The fitted pitch is also a hardware check: if it differs from
config.PITCH_PX, something in the optics is magnifying the spot pattern.

Run the self-test from the project root (D:\\shwfs) with:
    python -m calibration.reference
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import config
from processing.centroid import centroid_in_boxes, detect_spots


@dataclass
class Reference:
    xy_px: np.ndarray        # (N, 2) measured reference spot positions (pixels)
    ij: np.ndarray           # (N, 2) integer lenslet index (column i, row j)
    grid_xy_px: np.ndarray   # (N, 2) ideal fitted grid positions (pixels)
    pitch_px: float          # fitted spot spacing (pixels)
    rotation_rad: float      # fitted MLA rotation relative to camera
    origin_px: np.ndarray    # (2,) ideal-grid position of lenslet (0, 0)

    @property
    def n_spots(self) -> int:
        return len(self.xy_px)

    @property
    def residual_px(self) -> np.ndarray:
        """Measured minus ideal grid: alignment/manufacturing deviations."""
        return self.xy_px - self.grid_xy_px

    def save(self, path: str | Path) -> None:
        np.savez(path, xy_px=self.xy_px, ij=self.ij, grid_xy_px=self.grid_xy_px,
                 pitch_px=self.pitch_px, rotation_rad=self.rotation_rad,
                 origin_px=self.origin_px)

    @classmethod
    def load(cls, path: str | Path) -> "Reference":
        d = np.load(path)
        return cls(d["xy_px"], d["ij"], d["grid_xy_px"], float(d["pitch_px"]),
                   float(d["rotation_rad"]), d["origin_px"])

    def summary(self) -> str:
        res = np.hypot(*self.residual_px.T)
        return "\n".join([
            f"Spots:          {self.n_spots}",
            f"Grid size:      {self.ij[:, 0].max() + 1} x {self.ij[:, 1].max() + 1} lenslets",
            f"Pitch:          {self.pitch_px:.4f} px (expected {config.PITCH_PX:.4f} px)",
            f"Rotation:       {np.rad2deg(self.rotation_rad):.4f} deg",
            f"Grid origin:    ({self.origin_px[0]:.2f}, {self.origin_px[1]:.2f}) px",
            f"Grid residual:  RMS {np.sqrt(np.mean(res**2)):.4f} px, max {res.max():.4f} px",
        ])


# ---------------------------------------------------------------------------
# Grid geometry
# ---------------------------------------------------------------------------
def estimate_grid_orientation(xy: np.ndarray) -> tuple[float, float]:
    """
    Rough pitch and rotation from nearest-neighbour vectors.
    Rotation uses the 4-fold symmetry of a square grid: neighbour angles are
    multiplied by 4 so all four directions agree, averaged, then divided by 4.
    Returns (pitch_px, rotation_rad), rotation in (-45°, 45°].
    """
    tree = cKDTree(xy)
    dist, idx = tree.query(xy, k=5)        # self + 4 nearest neighbours
    dist, idx = dist[:, 1:], idx[:, 1:]
    pitch0 = np.median(dist[:, 0])
    ok = dist < 1.3 * pitch0               # direct neighbours only (diagonals are 1.41x)
    vec = xy[idx] - xy[:, None, :]
    v = vec[ok]
    theta = np.arctan2(v[:, 1], v[:, 0])
    rotation = np.angle(np.mean(np.exp(4j * theta))) / 4
    pitch = float(np.median(np.hypot(v[:, 0], v[:, 1])))
    return pitch, float(rotation)


def assign_indices(xy: np.ndarray, pitch: float, rotation: float) -> np.ndarray:
    """Give every spot an integer (column, row) lenslet index, starting at (0, 0)."""
    c, s = np.cos(rotation), np.sin(rotation)
    p = xy - xy.mean(axis=0)
    u = c * p[:, 0] + s * p[:, 1]           # rotate into grid-aligned axes
    v = -s * p[:, 0] + c * p[:, 1]
    k0 = np.argmin(np.hypot(u, v))         # anchor at the spot nearest the middle
    i = np.round((u - u[k0]) / pitch).astype(int)
    j = np.round((v - v[k0]) / pitch).astype(int)
    ij = np.column_stack([i - i.min(), j - j.min()])
    if len(np.unique(ij, axis=0)) != len(ij):
        raise ValueError("Two spots were assigned the same lenslet index — "
                         "check thresholding / spot detection.")
    return ij


def fit_grid(xy: np.ndarray, ij: np.ndarray):
    """
    Least-squares fit of an ideal rotated square grid to the spot positions.
    Returns (pitch_px, rotation_rad, origin_px, grid_xy_px).
    """
    i, j = ij[:, 0].astype(float), ij[:, 1].astype(float)
    n = len(xy)
    A = np.zeros((2 * n, 4))
    A[:n] = np.column_stack([i, -j, np.ones(n), np.zeros(n)])   # x equations
    A[n:] = np.column_stack([j, i, np.zeros(n), np.ones(n)])    # y equations
    rhs = np.concatenate([xy[:, 0], xy[:, 1]])
    (a, b, x0, y0), *_ = np.linalg.lstsq(A, rhs, rcond=None)
    grid = np.column_stack([x0 + a * i - b * j, y0 + b * i + a * j])
    return float(np.hypot(a, b)), float(np.arctan2(b, a)), np.array([x0, y0]), grid


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def build_reference(image: np.ndarray, min_flux: float = 0.0,
                    min_area_px: int = 4, pitch_tolerance: float = 0.02) -> Reference:
    """
    Build a Reference from a PREPROCESSED reference frame
    (background-subtracted and thresholded).
    """
    det = detect_spots(image, min_flux=min_flux, min_area_px=min_area_px)
    if len(det.xy) < 4:
        raise ValueError(f"Only {len(det.xy)} spots detected — need at least 4.")

    pitch0, rot0 = estimate_grid_orientation(det.xy)
    ij = assign_indices(det.xy, pitch0, rot0)
    pitch, rot, origin, grid = fit_grid(det.xy, ij)

    # Re-centroid with the box method, boxes centred on the ideal grid
    res = centroid_in_boxes(image, grid, box_px=pitch, min_flux=min_flux)
    xy = np.where(res.valid[:, None], res.xy, det.xy)

    # Sort row by row for readability
    order = np.lexsort((ij[:, 0], ij[:, 1]))
    xy, ij, grid = xy[order], ij[order], grid[order]

    if abs(pitch - config.PITCH_PX) / config.PITCH_PX > pitch_tolerance:
        warnings.warn(f"Measured pitch {pitch:.3f} px differs from expected "
                      f"{config.PITCH_PX:.3f} px by more than {pitch_tolerance:.0%}. "
                      f"Check for magnification in the optics or wrong pixel size.")

    return Reference(xy, ij, grid, pitch, rot, origin)


# ---------------------------------------------------------------------------
# Self-test (no external images needed)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import tempfile
    from processing.preprocessing import average_frames, preprocess

    rng = np.random.default_rng(2)
    sigma = config.SPOT_SIGMA_PX
    pitch_true = config.PITCH_PX
    rot_true = np.deg2rad(0.5)           # MLA rotated half a degree
    origin_true = np.array([45.3, 52.7])
    n, size = 20, 720

    ii, jj = np.meshgrid(np.arange(n), np.arange(n))
    ii, jj = ii.ravel(), jj.ravel()
    a, b = pitch_true * np.cos(rot_true), pitch_true * np.sin(rot_true)
    ideal = origin_true + np.column_stack([a * ii - b * jj, b * ii + a * jj])

    # Circular beam + two blocked lenslets inside it
    keep = np.hypot(ii - (n - 1) / 2, jj - (n - 1) / 2) <= 9.5
    keep[np.flatnonzero(keep)[[40, 120]]] = False
    ideal, true_ij = ideal[keep], np.column_stack([ii[keep], jj[keep]])
    true_xy = ideal + rng.normal(0, 0.02, ideal.shape)   # small manufacturing jitter

    # Render spots
    signal = np.zeros((size, size))
    hw = int(np.ceil(5 * sigma))
    for x0, y0 in true_xy:
        c0, r0 = int(round(x0)), int(round(y0))
        yy, xx = np.mgrid[r0 - hw:r0 + hw + 1, c0 - hw:c0 + hw + 1]
        signal[yy, xx] += 3000 * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sigma ** 2))

    bg, rn = 100.0, 5.0
    background = average_frames(bg + rng.normal(0, rn, (size, size)) for _ in range(10))
    sample = rng.poisson(signal) + bg + rng.normal(0, rn, (size, size))
    processed, _ = preprocess(sample, background)

    ref = build_reference(processed, min_flux=1000)

    # Match each reference spot to its true spot
    _, match = cKDTree(true_xy).query(ref.xy_px)
    pos_err = np.hypot(*(ref.xy_px - true_xy[match]).T)
    ij_offset = ref.ij - true_ij[match]
    ij_consistent = bool(np.all(ij_offset == ij_offset[0]))

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "reference.npz"
        ref.save(p)
        loaded = Reference.load(p)
    roundtrip = (np.allclose(loaded.xy_px, ref.xy_px) and np.array_equal(loaded.ij, ref.ij)
                 and np.isclose(loaded.rotation_rad, ref.rotation_rad))

    print("Reference calibration self-test")
    print("-------------------------------")
    print(ref.summary())
    print(f"True rotation:  {np.rad2deg(rot_true):.4f} deg, true pitch {pitch_true:.4f} px")
    print(f"Position error vs truth: RMS {np.sqrt(np.mean(pos_err**2)):.4f} px")

    checks = {
        f"found all {len(true_xy)} spots": ref.n_spots == len(true_xy),
        "pitch within 0.01 px": abs(ref.pitch_px - pitch_true) < 0.01,
        "rotation within 0.01 deg": abs(np.rad2deg(ref.rotation_rad - rot_true)) < 0.01,
        "lenslet indices consistent": ij_consistent,
        "position RMS error < 0.05 px": np.sqrt(np.mean(pos_err**2)) < 0.05,
        "save/load round trip": roundtrip,
    }
    print()
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")