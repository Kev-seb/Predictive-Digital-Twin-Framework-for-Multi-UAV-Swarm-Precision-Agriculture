"""
region.py - many fields: a village / block view with cross-farm disease-spread warnings.

Rice blast, brown spot and sheath-blight spores travel on the wind, so a field is at risk not only
from its own weather but from infected fields upwind. Each field in the region has a location, an
area and (when known) a disease severity: from its own twin, a scouting report or a neighbour's app.

Spore pressure on field j from infected field i:

    S_i * k(d_ij) * w(theta_ij)

* S_i = severity (0-1, fraction of the crop with sporulating lesions) * area (ha): the spore source;
* k(d) = (1 + d / D0) ** -B: a power-law dispersal gradient, the shape repeatedly found for airborne
  fungal spores (most land within tens to hundreds of metres, a fat tail travels kilometres);
* w(theta) = exp(kappa * (cos(theta) - 1)): von Mises weighting by the angle between the downwind
  direction and the bearing i -> j; kappa grows with wind speed (calm air spreads spores evenly).

The total is expressed relative to a reference neighbour (a 1 ha field at 10 % severity, 500 m directly
upwind), so 1.0 means "as much spore load as that". A warning needs both spore pressure and weather
that favours infection at the receiving field: spores without leaf wetness do not infect.

Honest limits: D0, B and kappa are literature-shaped defaults, not calibrated on Tamil Nadu spore-trap
data; severity is only as good as the reports; the wind is the forecast's daily dominant direction
at one point for the whole region (fine for a village, not for a district with hills).
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

D0_M = 50.0             # distance scale of the dispersal kernel
B = 2.5                 # power-law exponent (steeper = spores fall closer to the source)
REF_SOURCE = 0.1        # reference neighbour: 1 ha at 10 % severity ...
REF_DIST_M = 500.0      # ... 500 m directly upwind
HIGH, MODERATE = 1.0, 0.2
MAX_RANGE_M = 10_000.0  # beyond this the contribution is negligible and the flat-earth maths drifts


@dataclass
class RegionField:
    id: str
    name: str
    lat: float
    lon: float
    area_ha: float = 1.0
    severity: Optional[float] = None       # 0-1; None = unknown (not a spore source)
    disease: str = "blast"
    source: str = "report"                 # 'live twin', 'saved field', 'report'
    reported_at: float = field(default_factory=time.time)
    weather_risk: Optional[str] = None     # filled in for the receiving field: low / moderate / high


def distance_bearing(lat1, lon1, lat2, lon2):
    """Metres and bearing (deg clockwise from north) from point 1 to point 2 (equirectangular, < ~20 km)."""
    k = math.cos(math.radians((lat1 + lat2) / 2.0))
    dx = (lon2 - lon1) * 111_320.0 * k
    dy = (lat2 - lat1) * 110_540.0
    return math.hypot(dx, dy), (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0


def kernel(d_m: float) -> float:
    return (1.0 + d_m / D0_M) ** -B


def wind_weight(bearing_deg: float, wind_from_deg: Optional[float], wind_kmh: float) -> float:
    if wind_from_deg is None or wind_kmh < 1.0:
        return 1.0
    downwind = (wind_from_deg + 180.0) % 360.0
    kappa = min(4.0, 0.15 * wind_kmh)
    theta = math.radians(bearing_deg - downwind)
    # normalised so the mean over all directions stays ~1: wind moves spores, it does not make more of them
    norm = math.exp(-kappa) * _i0(kappa)
    return math.exp(kappa * (math.cos(theta) - 1.0)) / norm


def _i0(x: float) -> float:
    """Modified Bessel function I0 (series; x <= 4 here)."""
    s, t, k = 1.0, 1.0, 1
    while t > 1e-10 * s:
        t *= (x / (2.0 * k)) ** 2
        s += t
        k += 1
    return s


REF_PRESSURE = REF_SOURCE * 1.0 * kernel(REF_DIST_M)


def pressure(target: RegionField, sources: Iterable[RegionField], wind: Sequence[dict]) -> dict:
    """Spore pressure index on ``target`` (averaged over the forecast days' winds) and its contributors."""
    days = list(wind) or [{"wind_direction": None, "wind_speed": 0.0}]
    contrib = []
    for s in sources:
        if s.id == target.id or not s.severity or s.severity <= 0:
            continue
        d, brg = distance_bearing(s.lat, s.lon, target.lat, target.lon)
        if d > MAX_RANGE_M:
            continue
        strength = s.severity * max(s.area_ha, 0.01) * kernel(d)
        w = sum(wind_weight(brg, day.get("wind_direction"), float(day.get("wind_speed") or 0.0)) for day in days)
        p = strength * w / len(days) / REF_PRESSURE
        contrib.append({"from": s.name, "from_id": s.id, "disease": s.disease, "severity": s.severity,
                        "distance_m": round(d), "direction_from": _compass((brg + 180.0) % 360.0),
                        "index": round(p, 3)})
    contrib.sort(key=lambda c: -c["index"])
    total = sum(c["index"] for c in contrib)
    return {"index": round(total, 3), "level": level(total), "contributors": contrib[:5]}


def level(index: float) -> str:
    return "high" if index >= HIGH else "moderate" if index >= MODERATE else "low"


def _compass(deg: float) -> str:
    return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int(((deg + 22.5) % 360) // 45)]


def warnings(fields: List[RegionField], wind: Sequence[dict]) -> List[dict]:
    """One row per field: spore pressure, the weather risk there, and a warning when both line up."""
    out = []
    for f in fields:
        p = pressure(f, fields, wind)
        wr = f.weather_risk or "unknown"
        alert = p["level"] != "low" and wr in ("moderate", "high")
        msg = None
        if alert and p["contributors"]:
            top = p["contributors"][0]
            msg = (f"{top['disease'].replace('_', ' ').title()} on {top['from']} {top['distance_m']} m to the "
                   f"{top['direction_from']}: spores are likely to reach {f.name}, and the weather there favours "
                   f"infection. Scout the {top['direction_from']} edge of the field first; consider a preventive "
                   "spray if lesions are found.")
        elif p["level"] != "low":
            msg = (f"Spores likely arrive from upwind, but the weather at {f.name} does not favour infection "
                   "now. Keep watching.")
        out.append({"id": f.id, "name": f.name, "lat": f.lat, "lon": f.lon, "source": f.source,
                    "severity": f.severity, "weather_risk": wr, "spore_pressure": p["index"],
                    "spore_level": p["level"], "warning": alert, "message": msg,
                    "contributors": p["contributors"]})
    out.sort(key=lambda r: (not r["warning"], -r["spore_pressure"]))
    return out


class RegionStore:
    """Neighbour fields and disease reports, kept in a small JSON file."""

    def __init__(self, path: Optional[Path]):
        self.path = Path(path) if path else None
        self.fields: Dict[str, RegionField] = {}
        if self.path and self.path.exists():
            try:
                for d in json.loads(self.path.read_text(encoding="utf-8")):
                    self.fields[d["id"]] = RegionField(**d)
            except Exception:
                self.fields = {}

    def save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps([asdict(f) for f in self.fields.values()], indent=1), encoding="utf-8")

    def upsert(self, name: str, lat: float, lon: float, area_ha: float = 1.0, severity: Optional[float] = None,
               disease: str = "blast") -> RegionField:
        fid = next((k for k, f in self.fields.items() if f.name.lower() == name.lower()), None) or \
            f"r{len(self.fields) + 1}_{int(time.time())}"
        if severity is not None and not 0.0 <= severity <= 1.0:
            raise ValueError("severity is a fraction between 0 and 1")
        self.fields[fid] = RegionField(id=fid, name=name, lat=lat, lon=lon, area_ha=area_ha,
                                       severity=severity, disease=disease)
        self.save()
        return self.fields[fid]

    def remove(self, fid: str) -> bool:
        ok = self.fields.pop(fid, None) is not None
        self.save()
        return ok
