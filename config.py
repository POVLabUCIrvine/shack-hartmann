"""
config.py — Hardware and optical parameters for the SHWFS.

All physical quantities are in SI units (metres, seconds) unless the name
says otherwise (e.g. _PX = pixels). Every other module imports from here,
so if a value changes (e.g. after calibrating the lenslet-to-sensor
distance), change it ONLY in this file.

Sources:
  Camera: VA Imaging / Daheng ME2P-530-72U3M-NIR datasheet
  MLA:    Thorlabs MLA150-7AR-M product page
"""

import math

# ---------------------------------------------------------------------------
# Camera: VA Imaging ME2P-530-72U3M-NIR (Onsemi PYTHON5000, global shutter)
# ---------------------------------------------------------------------------
SENSOR_WIDTH_PX = 2592          # horizontal pixels
SENSOR_HEIGHT_PX = 2048         # vertical pixels
PIXEL_SIZE_M = 4.8e-6           # square pixels, 4.8 µm
BIT_DEPTH = 12                  # ADC bit depth
MAX_COUNTS = 2**BIT_DEPTH - 1   # 4095 = brightest possible pixel value

# ---------------------------------------------------------------------------
# Microlens array: Thorlabs MLA150-7AR-M
# ---------------------------------------------------------------------------
LENSLET_PITCH_M = 150e-6        # centre-to-centre spacing of lenslets
MLA_SIZE_M = 10e-3              # array is 10 mm x 10 mm
LENSLET_SHAPE = "round"         # 150 µm-pitch Thorlabs arrays have round lenslets

# Thorlabs lists f = 5.6 mm nominal; their own WFS uses an "effective" 5.2 mm.
# What actually matters is the lenslet-to-sensor distance in OUR housing.
# 5.6 mm is a placeholder until we calibrate it on the real setup.
LENSLET_FOCAL_M = 5.6e-3

# ---------------------------------------------------------------------------
# Illumination
# ---------------------------------------------------------------------------
WAVELENGTH_M = 850e-9           # IR laser (840–850 nm); update if confirmed

# ---------------------------------------------------------------------------
# Derived quantities (computed — do not edit by hand)
# ---------------------------------------------------------------------------
SENSOR_WIDTH_M = SENSOR_WIDTH_PX * PIXEL_SIZE_M     # ≈ 12.44 mm
SENSOR_HEIGHT_M = SENSOR_HEIGHT_PX * PIXEL_SIZE_M   # ≈ 9.83 mm

# Lenslet pitch measured in pixels. NOT an integer (31.25), which is why we
# can't just chop the image into fixed 31x31 boxes.
PITCH_PX = LENSLET_PITCH_M / PIXEL_SIZE_M

# How many full lenslets fit on the sensor (limited by whichever is smaller:
# the 10 mm array or the sensor). The beam diameter may limit this further.
N_LENSLETS_X = math.floor(min(MLA_SIZE_M, SENSOR_WIDTH_M) / LENSLET_PITCH_M)
N_LENSLETS_Y = math.floor(min(MLA_SIZE_M, SENSOR_HEIGHT_M) / LENSLET_PITCH_M)

# Diffraction-limited spot from one round lenslet of diameter ≈ pitch.
# Airy first-zero radius = 1.22 * λ * f / D
SPOT_AIRY_RADIUS_M = 1.22 * WAVELENGTH_M * LENSLET_FOCAL_M / LENSLET_PITCH_M
SPOT_AIRY_RADIUS_PX = SPOT_AIRY_RADIUS_M / PIXEL_SIZE_M
# Gaussian approximation of the Airy core: sigma ≈ 0.42 * λ * f / D
SPOT_SIGMA_PX = 0.42 * WAVELENGTH_M * LENSLET_FOCAL_M / LENSLET_PITCH_M / PIXEL_SIZE_M

# Largest local wavefront tilt before a spot leaves its own subaperture
# (spot moves half a pitch). Slope = displacement / focal length.
MAX_SLOPE_RAD = (LENSLET_PITCH_M / 2) / LENSLET_FOCAL_M


def summary() -> str:
    """Return a human-readable summary of the configuration."""
    return "\n".join([
        "SHWFS configuration",
        "-------------------",
        f"Sensor:            {SENSOR_WIDTH_PX} x {SENSOR_HEIGHT_PX} px "
        f"({SENSOR_WIDTH_M*1e3:.2f} x {SENSOR_HEIGHT_M*1e3:.2f} mm), "
        f"{PIXEL_SIZE_M*1e6:.1f} µm pixels, {BIT_DEPTH}-bit",
        f"Lenslet pitch:     {LENSLET_PITCH_M*1e6:.0f} µm = {PITCH_PX:.2f} px",
        f"Lenslet focal len: {LENSLET_FOCAL_M*1e3:.2f} mm (placeholder until calibrated)",
        f"Wavelength:        {WAVELENGTH_M*1e9:.0f} nm",
        f"Lenslets on chip:  {N_LENSLETS_X} x {N_LENSLETS_Y}",
        f"Spot Airy radius:  {SPOT_AIRY_RADIUS_PX:.2f} px "
        f"(Gaussian sigma ≈ {SPOT_SIGMA_PX:.2f} px)",
        f"Max local slope:   ±{MAX_SLOPE_RAD*1e3:.2f} mrad",
    ])


if __name__ == "__main__":
    print(summary())