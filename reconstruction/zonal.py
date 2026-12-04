"""
reconstruction/zonal.py — Zonal wavefront reconstruction (Southwell geometry).

Southwell geometry: wavefront values W and slopes (sx, sy) are both
located at the lenslet centres. For every pair of neighbouring valid
lenslets we write one equation:

    x-neighbours:  W[j, i+1] - W[j, i] = h * (sx[j, i] + sx[j, i+1]) / 2
    y-neighbours:  W[j+1, i] - W[j, i] = h * (sy[j, i] + sy[j+1, i]) / 2

(h = lenslet pitch in metres). There are roughly twice as many equations
as unknowns, so we solve them by least squares, which averages out noise.

Notes:
  - Piston (the constant offset of W) cannot be measured from slopes;
    the output is given zero mean.
  - Lenslets not connected to the main valid region (islands) cannot be
    tied to it, so only the largest connected region is reconstructed.
  - The sparse matrix is factorised once per valid-lenslet pattern, so each
    new frame is just a fast solve (important for live operation).

Input:  slope maps from processing.slopes.SlopeResult.as_maps()
Output: wavefront map W (metres of OPD), NaN where not reconstructed.

Run the self-test from the project root (D:\\shwfs) with:
    python -m reconstruction.zonal
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import factorized


def largest_connected_region(valid: np.ndarray) -> np.ndarray:
    """Keep only the largest 4-connected group of valid lenslets."""
    labels, n = ndimage.label(valid)
    if n <= 1:
        return valid.copy()
    sizes = ndimage.sum(valid, labels, index=np.arange(1, n + 1))
    return labels == (np.argmax(sizes) + 1)


class ZonalReconstructor:
    """
    Southwell least-squares reconstructor for a fixed valid-lenslet pattern.
    Build once, then call reconstruct() for every frame.
    """

    def __init__(self, valid_map: np.ndarray, pitch_m: float):
        self.pitch_m = pitch_m
        self.valid = largest_connected_region(np.asarray(valid_map, dtype=bool))
        self.n_dropped = int(np.asarray(valid_map).sum() - self.valid.sum())

        n = int(self.valid.sum())
        if n < 2:
            raise ValueError("Need at least 2 connected valid lenslets.")
        index = np.full(self.valid.shape, -1)
        index[self.valid] = np.arange(n)

        # Neighbour pairs (p -> q) along x and y
        px = self.valid[:, :-1] & self.valid[:, 1:]
        py = self.valid[:-1, :] & self.valid[1:, :]
        jx, ix = np.nonzero(px)
        jy, iy = np.nonzero(py)
        self._x_pairs = (jx, ix, jx, ix + 1)
        self._y_pairs = (jy, iy, jy + 1, iy)

        p = np.concatenate([index[jx, ix], index[jy, iy]])
        q = np.concatenate([index[jx, ix + 1], index[jy + 1, iy]])
        m = len(p)
        rows = np.concatenate([np.arange(m), np.arange(m)])
        cols = np.concatenate([p, q])
        vals = np.concatenate([-np.ones(m), np.ones(m)])
        A = sparse.csr_matrix((vals, (rows, cols)), shape=(m, n))

        # Fix W at the first point to remove the piston ambiguity, then
        # factorise the normal equations once.
        self._A = A[:, 1:]
        self._solve = factorized((self._A.T @ self._A).tocsc())
        self.n_points = n
        self.n_equations = m

    def reconstruct(self, sx_map: np.ndarray, sy_map: np.ndarray) -> np.ndarray:
        """Return the wavefront map (metres, zero mean, NaN outside the region)."""
        h = self.pitch_m
        jx, ix, jx2, ix2 = self._x_pairs
        jy, iy, jy2, iy2 = self._y_pairs
        b = np.concatenate([h * (sx_map[jx, ix] + sx_map[jx2, ix2]) / 2,
                            h * (sy_map[jy, iy] + sy_map[jy2, iy2]) / 2])
        if np.isnan(b).any():
            raise ValueError("NaN slope inside the valid region — "
                             "valid_map does not match the slope maps.")

        w = np.concatenate([[0.0], self._solve(self._A.T @ b)])
        w -= w.mean()
        out = np.full(self.valid.shape, np.nan)
        out[self.valid] = w
        return out


def reconstruct_zonal(sx_map: np.ndarray, sy_map: np.ndarray,
                      valid_map: np.ndarray, pitch_m: float) -> np.ndarray:
    """One-off convenience wrapper (builds a new reconstructor each call)."""
    return ZonalReconstructor(valid_map, pitch_m).reconstruct(sx_map, sy_map)


# ---------------------------------------------------------------------------
# Self-test (no external images needed)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import time
    import config

    rng = np.random.default_rng(4)
    pitch = config.LENSLET_PITCH_M
    n = 40
    jj, ii = np.mgrid[0:n, 0:n]
    x = (ii - (n - 1) / 2) * pitch
    y = (jj - (n - 1) / 2) * pitch
    R = 19.5 * pitch
    rho2 = (x**2 + y**2) / R**2
    circle = rho2 <= 1.0

    def grad(W, h=1e-7):
        return ((W(x + h, y) - W(x - h, y)) / (2 * h),
                (W(x, y + h) - W(x, y - h)) / (2 * h))

    def rms(a, mask):
        v = a[mask] - a[mask].mean()
        return np.sqrt(np.mean(v**2))

    def error(W_true_map, W_rec, mask):
        t = W_true_map[mask] - W_true_map[mask].mean()
        return np.sqrt(np.mean((W_rec[mask] - t) ** 2))

    # A: quadratic wavefront (defocus + astigmatism) — Southwell is exact here
    def W_quad(x, y):
        r2 = (x**2 + y**2) / R**2
        return 1e-6 * (2 * r2 - 1) + 0.5e-6 * (x**2 - y**2) / R**2
    sx, sy = grad(W_quad)
    rec = ZonalReconstructor(circle, pitch)
    W_a = rec.reconstruct(sx, sy)
    err_a = error(W_quad(x, y), W_a, rec.valid)
    rms_a = rms(W_quad(x, y), rec.valid)

    # B: higher order (coma + spherical) — small discretisation error expected
    def W_high(x, y):
        r2 = (x**2 + y**2) / R**2
        return 0.8e-6 * (3 * r2 - 2) * (x / R) + 0.5e-6 * (6 * r2**2 - 6 * r2 + 1)
    sx_b, sy_b = grad(W_high)
    W_b = rec.reconstruct(sx_b, sy_b)
    err_b = error(W_high(x, y), W_b, rec.valid)
    rms_b = rms(W_high(x, y), rec.valid)

    # C: quadratic + 10 µrad slope noise (realistic centroid noise)
    noise = 10e-6
    W_c = rec.reconstruct(sx + rng.normal(0, noise, sx.shape), sy + rng.normal(0, noise, sy.shape))
    err_c = error(W_quad(x, y), W_c, rec.valid)

    # D: blocked lenslets inside + an isolated island outside the beam
    valid_d = circle.copy()
    valid_d[18:21, 10:12] = False
    valid_d[0, 0] = True
    rec_d = ZonalReconstructor(valid_d, pitch)
    W_d = rec_d.reconstruct(sx, sy)
    err_d = error(W_quad(x, y), W_d, rec_d.valid)

    # Speed: per-frame solve time
    t0 = time.perf_counter()
    for _ in range(50):
        rec.reconstruct(sx, sy)
    t_ms = (time.perf_counter() - t0) / 50 * 1e3

    lam = config.WAVELENGTH_M
    print("Zonal reconstruction self-test")
    print("------------------------------")
    print(f"Grid: {n}x{n}, {rec.n_points} valid lenslets, {rec.n_equations} equations")
    print(f"A quadratic:      RMS {rms_a*1e9:8.1f} nm, error {err_a*1e9:.2e} nm")
    print(f"B coma+spherical: RMS {rms_b*1e9:8.1f} nm, error {err_b*1e9:.2f} nm "
          f"({100*err_b/rms_b:.2f}%)")
    print(f"C 10 µrad noise:  error {err_c*1e9:.2f} nm  (= λ/{lam/err_c:.0f} at {lam*1e9:.0f} nm)")
    print(f"D holes+island:   dropped {rec_d.n_dropped} island lenslet(s), error {err_d*1e9:.2e} nm")
    print(f"Solve time:       {t_ms:.2f} ms per frame")

    checks = {
        "quadratic reconstructed exactly (error < 1e-3 nm)": err_a < 1e-12,
        "higher-order error < 1%": err_b / rms_b < 0.01,
        "noise error < 5 nm": err_c < 5e-9,
        "isolated island dropped": rec_d.n_dropped == 1,
        "holes handled (error < 1e-3 nm)": err_d < 1e-12,
        "fast enough for 72 fps (< 14 ms)": t_ms < 14,
    }
    print()
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")