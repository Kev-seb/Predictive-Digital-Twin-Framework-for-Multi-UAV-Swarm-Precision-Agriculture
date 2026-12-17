"""
As-applied spray maps: what the drone actually sprayed, back into the twin.

A prescription says where to spray; the log says where the spray landed. The
twin should learn from the second. Two inputs:

* CSV from any sprayer or drone app: ``lat, lon`` plus ``rate_l_ha`` (or
  ``pump`` / ``spraying`` 0-1). One row per log fix.
* ArduPilot DataFlash log (.bin): GPS fixes plus the pump output from RCOU
  (servo channel, PWM) or the relay; the pump counts as on above ``pwm_on``.

Each "on" fix sprays a swath around itself (``swath_m`` wide); cells it
covers get the dose. The result per twin cell is the applied fraction of the
label dose (0-1, capped), which the paddy model uses as a spray "coverage"
intervention, and a comparison with the prescription: how much of the target
zones was covered and how much spray fell outside them.
"""

from __future__ import annotations

import csv
import io
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

Fix = Tuple[float, float, float]        # lat, lon, applied fraction of the label dose (0 = pump off)


def read_csv(text: str, label_rate_l_ha: float = 25.0) -> List[Fix]:
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows:
        raise ValueError("The log is empty")
    keys = {k.lower().strip(): k for k in rows[0]}
    lat_k = keys.get("lat") or keys.get("latitude")
    lon_k = keys.get("lon") or keys.get("lng") or keys.get("longitude")
    if not lat_k or not lon_k:
        raise ValueError("The log needs lat and lon columns")
    rate_k = keys.get("rate_l_ha")
    on_k = keys.get("pump") or keys.get("spraying") or keys.get("pump_on")
    out = []
    for r in rows:
        try:
            lat, lon = float(r[lat_k]), float(r[lon_k])
        except (TypeError, ValueError):
            continue
        if rate_k:
            frac = float(r[rate_k] or 0) / label_rate_l_ha
        elif on_k:
            frac = 1.0 if str(r[on_k]).strip().lower() in ("1", "true", "on", "yes") else 0.0
        else:
            frac = 1.0
        out.append((lat, lon, max(0.0, frac)))
    return out


def read_dataflash(path: str, pump_channel: int = 9, pwm_on: int = 1300) -> List[Fix]:
    """GPS fixes from an ArduPilot .bin log, with the pump state from RCOU C<pump_channel> at each fix."""
    from pymavlink import mavutil
    log = mavutil.mavlink_connection(path, dialect="ardupilotmega")
    pump, out = 0.0, []
    while True:
        m = log.recv_match(type=["GPS", "RCOU"], blocking=False)
        if m is None:
            break
        t = m.get_type()
        if t == "RCOU":
            pwm = getattr(m, f"C{pump_channel}", 0) or 0
            pump = 1.0 if pwm >= pwm_on else 0.0
        elif t == "GPS" and getattr(m, "Status", 3) >= 3:
            out.append((float(m.Lat), float(m.Lng), pump))
    if not out:
        raise ValueError("No GPS fixes with a 3D fix in the log")
    return out


def coverage_map(fixes: Sequence[Fix], grid, swath_m: float = 5.0) -> np.ndarray:
    """Applied fraction of the label dose per twin cell (0-1)."""
    cov = np.zeros(grid.shape, dtype=np.float64)
    hits = np.zeros(grid.shape, dtype=np.float64)
    half = swath_m / 2.0
    on = [(la, lo, f) for la, lo, f in fixes if f > 0]
    for la, lo, f in on:
        d = grid.cell_distances_m(la, lo)
        m = d <= max(half, grid.cell_size_m / 2.0)
        cov[m] += f
        hits[m] += 1
    # Several fixes over one cell are one pass at the logged rate (the drone flies over it once);
    # average the rate over the fixes that covered the cell.
    out = np.where(hits > 0, cov / np.maximum(hits, 1), 0.0)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def compare(cov: np.ndarray, zone_labels: np.ndarray, target_zones: Iterable[int]) -> Dict[str, Any]:
    target = np.isin(zone_labels, list(target_zones))
    sprayed = cov > 0.05
    t = int(target.sum())
    return {"sprayed_cells": int(sprayed.sum()),
            "target_cells": t,
            "target_covered_pct": round(float((sprayed & target).sum() / t * 100), 1) if t else None,
            "off_target_pct": round(float((sprayed & ~target).sum() / max(sprayed.sum(), 1) * 100), 1),
            "mean_dose_on_target": round(float(cov[target & sprayed].mean()), 3) if (target & sprayed).any() else 0.0,
            "missed_cells": int((target & ~sprayed).sum())}


def intervention(cov: np.ndarray, day: int = 1) -> Dict[str, Any]:
    return {"day": day, "type": "Fungicide Spray", "coverage": cov}
