"""
reconstruction/modal.py — Modal wavefront reconstruction with Zernike polynomials.

The wavefront is written as a sum of Zernike modes over a circular pupil:
    W(x, y) = sum_k  c_k * Z_k(x/R, y/R)
Each mode's slope pattern dZ_k/dx, dZ_k/dy is known, so the coefficients
c_k are found by least squares from the measured slopes:
    s = G c   ->   c = pinv(G) s
pinv(G) is computed once per valid-lenslet pattern; each frame is then a
single matrix-vector product.

Conventions:
  - Normalisation: Noll/ANSI orthonormal (RMS of each mode over the unit
    disk = 1), so a coefficient IS that mode's RMS contribution, in metres.
  - Indexing: "noll" (j starts at 1 = piston) or "ansi" (j starts at 0 = piston).
    Same polynomials, different numbering. Piston is never fitted
    (slopes cannot measure it).
  - Pupil coordinates: x to the right, y UP (standard optics convention).
    Image rows increase downward, so the y slope is flipped internally.
    This makes astigmatism/coma signs match textbooks and other software.
  - max radial order n_order (like ACE's nOrder): all modes with 1 <= n <= n_order.

Input:  slope maps from processing.slopes.SlopeResult.as_maps()
Output: ModalResult with coefficients and the wavefront at each lenslet.

Run the self-test from the project root (D:\\shwfs) with:
    python -m reconstruction.modal
"""

from __future__ import annotations

from dataclasses import dataclass
from math import factorial

import numpy as np

MODE_NAMES = {
    (1, 1): "Tilt X", (1, -1): "Tilt Y",
    (2, 0): "Defocus", (2, 2): "Astig 0/90", (2, -2): "Astig 45",
    (3, 1): "Coma X", (3, -1): "Coma Y", (3, 3): "Trefoil X", (3, -3): "Trefoil Y",
    (4, 0): "Spherical", (4, 2): "2nd Astig 0/90", (4, -2): "2nd Astig 45",
    (4, 4): "Tetrafoil X", (4, -4): "Tetrafoil Y",
}


# ---------------------------------------------------------------------------
# Index conventions
# ---------------------------------------------------------------------------
def noll_to_nm(j: int) -> tuple[int, int]:
    """Noll index (1 = piston) -> (n, m)."""
    if j < 1:
        raise ValueError("Noll index starts at 1")
    n, j1 = 0, j - 1
    while j1 > n:
        n += 1
        j1 -= n
    m = (-1) ** j * ((n % 2) + 2 * int((j1 + ((n + 1) % 2)) / 2))
    return n, m


def nm_to_noll(n: int, m: int) -> int:
    for j in range(n * (n + 1) // 2 + 1, (n + 1) * (n + 2) // 2 + 1):
        if noll_to_nm(j) == (n, m):
            return j
    raise ValueError(f"Invalid (n, m) = ({n}, {m})")


def ansi_to_nm(j: int) -> tuple[int, int]:
    """ANSI/OSA index (0 = piston) -> (n, m)."""
    n = int(np.ceil((-3 + np.sqrt(9 + 8 * j)) / 2))
    return n, 2 * j - n * (n + 2)


def nm_to_ansi(n: int, m: int) -> int:
    return (n * (n + 2) + m) // 2


def list_modes(n_order: int, convention: str = "noll") -> list[tuple[int, int, int]]:
    """All modes with 1 <= n <= n_order as (index, n, m), sorted by index."""
    if convention not in ("noll", "ansi"):
        raise ValueError("convention must be 'noll' or 'ansi'")
    to_idx = nm_to_noll if convention == "noll" else nm_to_ansi
    modes = [(to_idx(n, m), n, m) for n in range(1, n_order + 1) for m in range(-n, n + 1, 2)]
    return sorted(modes)


# ---------------------------------------------------------------------------
# Zernike polynomials
# ---------------------------------------------------------------------------
def zernike_radial(n: int, m: int, rho: np.ndarray) -> np.ndarray:
    m = abs(m)
    out = np.zeros_like(rho, dtype=np.float64)
    for k in range((n - m) // 2 + 1):
        c = ((-1) ** k * factorial(n - k)
             / (factorial(k) * factorial((n + m) // 2 - k) * factorial((n - m) // 2 - k)))
        out += c * rho ** (n - 2 * k)
    return out


def zernike(n: int, m: int, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Orthonormal Zernike Z_n^m at normalised pupil coordinates (u, v), y up."""
    rho = np.hypot(u, v)
    theta = np.arctan2(v, u)
    norm = np.sqrt(n + 1) if m == 0 else np.sqrt(2 * (n + 1))
    ang = np.cos(m * theta) if m >= 0 else np.sin(-m * theta)
    return norm * zernike_radial(n, m, rho) * ang


def zernike_gradient(n: int, m: int, u: np.ndarray, v: np.ndarray, h: float = 1e-6):
    """dZ/du, dZ/dv by central difference (accurate to ~1e-10 relative)."""
    du = (zernike(n, m, u + h, v) - zernike(n, m, u - h, v)) / (2 * h)
    dv = (zernike(n, m, u, v + h) - zernike(n, m, u, v - h)) / (2 * h)
    return du, dv


# ---------------------------------------------------------------------------
# Reconstructor
# ---------------------------------------------------------------------------
@dataclass
class ModalResult:
    coefficients: np.ndarray   # (K,) metres RMS per mode
    modes: list                # [(index, n, m), ...]
    convention: str
    wavefront: np.ndarray      # (rows, cols) map at lenslet centres, NaN outside
    radius_m: float
    center_ij: tuple           # pupil centre in lenslet-index units (i, j)
    pitch_m: float

    def coefficient(self, n: int, m: int) -> float:
        for (_, nn, mm), c in zip(self.modes, self.coefficients):
            if (nn, mm) == (n, m):
                return float(c)
        raise KeyError(f"Mode ({n}, {m}) was not fitted")

    def evaluate(self, x_m: np.ndarray, y_m: np.ndarray) -> np.ndarray:
        """Wavefront at arbitrary pupil points (metres, centred, y up). NaN outside pupil."""
        u, v = x_m / self.radius_m, y_m / self.radius_m
        w = sum(c * zernike(n, m, u, v) for (_, n, m), c in zip(self.modes, self.coefficients))
        return np.where(np.hypot(u, v) <= 1.0, w, np.nan)

    def smooth_map(self, npts: int = 256) -> np.ndarray:
        """Wavefront on a fine square grid over the pupil (for display). Row 0 = top."""
        t = np.linspace(-self.radius_m, self.radius_m, npts)
        x, y = np.meshgrid(t, -t)
        return self.evaluate(x, y)

    def table(self, wavelength_m: float | None = None) -> str:
        label = "Noll j" if self.convention == "noll" else "ANSI j"
        lines = [f"{label:>6}  {'n':>2} {'m':>3}  {'mode':<15} {'coeff (nm)':>11}"
                 + (f" {'waves':>8}" if wavelength_m else "")]
        for (j, n, m), c in zip(self.modes, self.coefficients):
            line = f"{j:>6}  {n:>2} {m:>3}  {MODE_NAMES.get((n, m), ''):<15} {c * 1e9:>11.2f}"
            if wavelength_m:
                line += f" {c / wavelength_m:>8.4f}"
            lines.append(line)
        return "\n".join(lines)


class ModalReconstructor:
    """
    Zernike least-squares reconstructor for a fixed valid-lenslet pattern.
    Build once, then call reconstruct() for every frame.
    """

    def __init__(self, valid_map: np.ndarray, pitch_m: float, n_order: int = 4,
                 convention: str = "noll", center_ij: tuple | None = None,
                 radius_m: float | None = None):
        self.valid = np.asarray(valid_map, dtype=bool)
        self.pitch_m = pitch_m
        self.convention = convention
        self.modes = list_modes(n_order, convention)

        jj, ii = np.nonzero(self.valid)
        if center_ij is None:
            center_ij = (ii.mean(), jj.mean())
        self.center_ij = center_ij
        x = (ii - center_ij[0]) * pitch_m
        y = -(jj - center_ij[1]) * pitch_m          # rows go down -> flip to y up
        self.radius_m = radius_m or float(np.hypot(x, y).max() + pitch_m / 2)

        if len(self.modes) * 3 > len(x):
            raise ValueError(f"Too many modes ({len(self.modes)}) for {len(x)} lenslets.")

        u, v = x / self.radius_m, y / self.radius_m
        gx, gy, zv = [], [], []
        for _, n, m in self.modes:
            du, dv = zernike_gradient(n, m, u, v)
            gx.append(du / self.radius_m)
            gy.append(dv / self.radius_m)
            zv.append(zernike(n, m, u, v))
        self.G = np.vstack([np.column_stack(gx), np.column_stack(gy)])   # (2N, K)
        self._pinv = np.linalg.pinv(self.G)
        self._Z = np.column_stack(zv)                                     # (N, K)
        self.condition_number = float(np.linalg.cond(self.G))

    def reconstruct(self, sx_map: np.ndarray, sy_map: np.ndarray) -> ModalResult:
        s = np.concatenate([sx_map[self.valid], -sy_map[self.valid]])   # flip y to "up"
        if np.isnan(s).any():
            raise ValueError("NaN slope inside the valid region — "
                             "valid_map does not match the slope maps.")
        c = self._pinv @ s
        w = np.full(self.valid.shape, np.nan)
        w[self.valid] = self._Z @ c
        return ModalResult(c, self.modes, self.convention, w, self.radius_m,
                           self.center_ij, self.pitch_m)


# ---------------------------------------------------------------------------
# Self-test (no external images needed)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import time
    import config
    from reconstruction.zonal import ZonalReconstructor

    rng = np.random.default_rng(5)
    pitch = config.LENSLET_PITCH_M
    lam = config.WAVELENGTH_M
    n = 40
    jj, ii = np.mgrid[0:n, 0:n]
    circle = np.hypot(ii - (n - 1) / 2, jj - (n - 1) / 2) <= 19.5

    rec = ModalReconstructor(circle, pitch, n_order=4, convention="noll")
    R, (ic, jc) = rec.radius_m, rec.center_ij
    x = (ii - ic) * pitch
    y = -(jj - jc) * pitch                       # y up

    # Known wavefront: random coefficients for every mode up to n = 4
    true_c = rng.normal(0, 100e-9, len(rec.modes))
    true_c[[k for k, (_, nn, mm) in enumerate(rec.modes) if (nn, mm) == (2, 0)][0]] = 300e-9

    def W(x, y):
        return sum(c * zernike(nn, mm, x / R, y / R) for (_, nn, mm), c in zip(rec.modes, true_c))

    h = 1e-9
    sx = (W(x + h, y) - W(x - h, y)) / (2 * h)
    sy_up = (W(x, y + h) - W(x, y - h)) / (2 * h)
    sy = -sy_up                                  # slope maps use image rows (down)

    # 1: noise-free recovery
    res = rec.reconstruct(sx, sy)
    err_clean = np.abs(res.coefficients - true_c).max()

    # 2: with 10 µrad slope noise
    noise = 10e-6
    res_n = rec.reconstruct(sx + rng.normal(0, noise, sx.shape), sy + rng.normal(0, noise, sy.shape))
    err_noise = np.sqrt(np.mean((res_n.coefficients - true_c) ** 2))

    # 3: ANSI numbering gives the same coefficient for every (n, m)
    res_a = ModalReconstructor(circle, pitch, 4, "ansi").reconstruct(sx, sy)
    ansi_ok = all(np.isclose(res_a.coefficient(nn, mm), res.coefficient(nn, mm), atol=1e-15)
                  for _, nn, mm in rec.modes)

    # 4: modal vs zonal agree on the same slopes
    W_zonal = ZonalReconstructor(circle, pitch).reconstruct(sx, sy)
    a = res.wavefront[circle] - res.wavefront[circle].mean()
    b = W_zonal[circle] - W_zonal[circle].mean()
    agree = np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(a ** 2))

    # 5: orthonormality on a dense continuous grid
    t = np.linspace(-1, 1, 801)
    U, V = np.meshgrid(t, t)
    disk = np.hypot(U, V) <= 1
    Zs = np.column_stack([zernike(nn, mm, U[disk], V[disk]) for _, nn, mm in rec.modes])
    gram = Zs.T @ Zs / disk.sum()
    ortho = np.abs(gram - np.eye(len(rec.modes))).max()

    # 6: index conversions round-trip
    idx_ok = all(nm_to_noll(*noll_to_nm(j)) == j for j in range(1, 67)) and \
             all(nm_to_ansi(*ansi_to_nm(j)) == j for j in range(0, 66))

    t0 = time.perf_counter()
    for _ in range(200):
        rec.reconstruct(sx, sy)
    t_ms = (time.perf_counter() - t0) / 200 * 1e3

    print("Modal reconstruction self-test")
    print("------------------------------")
    print(f"Lenslets: {rec.valid.sum()}, modes: {len(rec.modes)} (n <= 4), "
          f"pupil radius {R*1e3:.3f} mm, condition number {rec.condition_number:.1f}")
    print()
    print("Fit with 10 µrad slope noise (true value in brackets):")
    print(res_n.table(lam).splitlines()[0] + f" {'true (nm)':>11}")
    for line, c in zip(res_n.table(lam).splitlines()[1:], true_c):
        print(line + f" {c*1e9:>11.2f}")
    print()
    print(f"Noise-free max coefficient error: {err_clean*1e9:.2e} nm")
    print(f"Noisy coefficient error (RMS):    {err_noise*1e9:.2f} nm")
    print(f"Modal vs zonal difference:        {100*agree:.2f}% of wavefront RMS")
    print(f"Max orthonormality deviation:     {ortho:.4f}")
    print(f"Solve time:                       {t_ms:.3f} ms per frame")

    checks = {
        "noise-free coefficients exact (< 1e-3 nm)": err_clean < 1e-12,
        "noisy coefficient RMS error < 3 nm": err_noise < 3e-9,
        "ANSI and Noll give identical coefficients": ansi_ok,
        "modal and zonal agree within 2%": agree < 0.02,
        "Zernikes orthonormal (deviation < 0.02)": ortho < 0.02,
        "index conversions round-trip": idx_ok,
        "fast enough for 72 fps (< 14 ms)": t_ms < 14,
    }
    print()
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")