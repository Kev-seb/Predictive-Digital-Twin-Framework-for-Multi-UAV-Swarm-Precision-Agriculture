"""
dji_radiometry.py - reflectance from DJI multispectral images without a panel (Mavic 3M, Phantom 4 MS).

Every DJI multispectral image carries what is needed in its XMP:

    BlackLevel              sensor dark offset (DN)
    VignettingData          k0..k5 of the radial fall-off polynomial
    CalibratedOpticalCenterX/Y   centre of that polynomial (px)
    SensorGain, ExposureTime (us)
    SensorGainAdjustment    per-band factor that puts the bands on a common scale (pCam)
    Irradiance              the sunlight sensor's reading for this band at capture time

    signal  = (DN - BlackLevel) * (1 + k0 r + k1 r^2 + ... + k5 r^6) / (SensorGain * ExposureTime / 1e6)
    rho     ~ signal * SensorGainAdjustment / Irradiance

The result is proportional to reflectance with a constant shared by all bands, so band ratios and
indices (NDVI, NDRE) are right; absolute reflectance still needs a panel (or the empirical line in
radiometric.py). Correcting for sunlight is what matters most: raw DN NDVI changes with the sun and
camera settings between flights, so flights a month apart are not comparable without it.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Optional

import numpy as np

_TAGS = ("BlackLevel", "VignettingData", "CalibratedOpticalCenterX", "CalibratedOpticalCenterY", "SensorGain",
         "ExposureTime", "SensorGainAdjustment", "Irradiance")


def read_meta(path) -> Optional[Dict[str, object]]:
    """The DJI radiometric tags of one image, or None when any is missing."""
    raw = Path(path).read_bytes()
    start = raw.find(b"<x:xmpmeta")
    end = raw.find(b"</x:xmpmeta>", start)
    xmp = raw[start:end] if start >= 0 and end > start else raw
    out: Dict[str, object] = {}
    for tag in _TAGS:
        m = re.search(rb'drone-dji:' + tag.encode() + rb'(?:="([^"]*)"|>([^<]*)<)', xmp)
        if not m:
            return None
        val = (m.group(1) if m.group(1) is not None else m.group(2)).decode("ascii", "replace").strip()
        if tag == "VignettingData":
            out[tag] = [float(v) for v in val.replace(" ", "").split(",") if v]
        else:
            out[tag] = float(val)
    return out


def vignetting(shape, meta) -> np.ndarray:
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(xx - meta["CalibratedOpticalCenterX"], yy - meta["CalibratedOpticalCenterY"])
    corr = np.ones(shape, dtype=np.float64)
    for i, k in enumerate(meta["VignettingData"]):
        corr += k * r ** (i + 1)
    return corr


def relative_reflectance(dn: np.ndarray, meta, vignette: Optional[np.ndarray] = None) -> np.ndarray:
    """DN -> a value proportional to reflectance (same constant for every band of the camera)."""
    v = vignette if vignette is not None else vignetting(dn.shape, meta)
    signal = np.clip(dn.astype(np.float64) - meta["BlackLevel"], 0.0, None) * v
    signal /= meta["SensorGain"] * meta["ExposureTime"] / 1e6
    return (signal * meta["SensorGainAdjustment"] / meta["Irradiance"]).astype(np.float32)
