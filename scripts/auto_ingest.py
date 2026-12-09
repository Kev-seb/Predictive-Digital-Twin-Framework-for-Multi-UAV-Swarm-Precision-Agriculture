"""
auto_ingest.py - watch a folder for new drone GeoTIFFs and feed each one to the live twin.

Point the drone's SD-card offload / ground-station export at a folder and run:

    python scripts/auto_ingest.py --watch D:/flights --field-name "North paddy"

Each new 4-band (Green/Red/Red-edge/NIR) GeoTIFF is read, optionally calibrated to reflectance with a
panel in the image, and sent to the twin API as a new flight of the field (POST /field/from-image,
mode "update"), so no one has to upload it by hand. The first file starts the field if the twin has none.

* A file is only read once its size has stopped changing (the copy has finished).
* Processed files are remembered in <watch>/.ingested.json, so a restart does not re-send them.
* --once processes what is there and exits (for Task Scheduler / cron); otherwise it polls.

Calibration (optional): --panel-box r0,c0,r1,c1 is the panel's pixel box in every image (a fixed
panel in view, e.g. at the field edge) and --panel-reflectance its known reflectance (default 0.49).
Without it the images are used as delivered (fine for already-calibrated reflectance products).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PATTERNS = ("*.tif", "*.tiff", "*.TIF", "*.TIFF")
STATE_FILE = ".ingested.json"


def _load_state(folder: Path) -> Dict[str, dict]:
    p = folder / STATE_FILE
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_state(folder: Path, state: Dict[str, dict]) -> None:
    (folder / STATE_FILE).write_text(json.dumps(state, indent=1), encoding="utf-8")


def _key(path: Path) -> str:
    st = path.stat()
    return f"{path.name}|{st.st_size}|{int(st.st_mtime)}"


def candidates(folder: Path, state: Dict[str, dict]) -> List[Path]:
    """New GeoTIFFs in the folder, oldest first."""
    seen = {v.get("key") for v in state.values()}
    files = {p for pat in PATTERNS for p in folder.glob(pat) if p.is_file()}
    return sorted((p for p in files if _key(p) not in seen), key=lambda p: (p.stat().st_mtime, p.name))


def is_stable(path: Path, wait_s: float = 2.0) -> bool:
    """True once the file size stops changing (the copy onto disk has finished)."""
    try:
        a = path.stat().st_size
        time.sleep(wait_s)
        return a > 0 and path.stat().st_size == a
    except OSError:
        return False


def calibrate(img, box: Optional[Tuple[int, int, int, int]], reflectance: float) -> Optional[dict]:
    if box is None:
        return None
    from src.core import radiometric as rad
    values = rad.target_from_region(img.bands, box)
    target = rad.Target(values=values, reflectance={b: reflectance for b in rad.BANDS})
    return rad.calibrate_image(img, [target])


def ingest(path: Path, field_name: str, growth_stage: Optional[str] = None,
           panel_box: Optional[Tuple[int, int, int, int]] = None, panel_reflectance: float = 0.49,
           push: Optional[Callable] = None) -> dict:
    """Read, (calibrate), and send one GeoTIFF. Returns a record for the state file."""
    from src.core.field_image import load_field_image
    from src.dashboard import twin_link
    push = push or twin_link.push_field
    img, report = load_field_image(path)
    cal = calibrate(img, panel_box, panel_reflectance)
    ok, msg = push(img, field_name, twin_link.geo_center(img), growth_stage, mode="update")
    return {"key": _key(path), "ok": bool(ok), "message": msg, "units": report.get("units"),
            "warnings": report.get("warnings", []), "calibration": cal,
            "ingested_at": time.strftime("%Y-%m-%dT%H:%M:%S")}


def run_once(folder: Path, field_name: str, stable_wait_s: float = 2.0, **kw) -> List[dict]:
    state = _load_state(folder)
    done = []
    for path in candidates(folder, state):
        if not is_stable(path, stable_wait_s):
            continue                                   # still copying: next round
        try:
            rec = ingest(path, field_name, **kw)
        except Exception as e:                         # a bad file must not stop the watcher
            rec = {"key": _key(path), "ok": False, "message": f"{type(e).__name__}: {e}",
                   "ingested_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        if not rec["ok"] and "not running" in rec.get("message", ""):
            print(f"[skip] {path.name}: twin API not reachable, will retry")
            continue                                   # not recorded: retried when the API is back
        state[path.name] = rec
        _save_state(folder, state)
        print(f"[{'ok' if rec['ok'] else 'fail'}] {path.name}: {rec['message']}")
        done.append(rec)
    return done


def _box(s: Optional[str]):
    if not s:
        return None
    parts = [int(v) for v in s.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("--panel-box needs r0,c0,r1,c1")
    return tuple(parts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--watch", required=True, type=Path, help="folder the drone images arrive in")
    ap.add_argument("--field-name", default="Uploaded field")
    ap.add_argument("--growth-stage", default=None)
    ap.add_argument("--panel-box", type=_box, default=None, help="r0,c0,r1,c1 pixel box of a reflectance panel")
    ap.add_argument("--panel-reflectance", type=float, default=0.49)
    ap.add_argument("--interval", type=float, default=30.0, help="seconds between folder checks")
    ap.add_argument("--once", action="store_true", help="process the folder once and exit")
    a = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):        # Windows consoles (cp1252) cannot print the API's arrows
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass
    if not a.watch.is_dir():
        ap.error(f"{a.watch} is not a folder")
    kw = dict(growth_stage=a.growth_stage, panel_box=a.panel_box, panel_reflectance=a.panel_reflectance)
    print(f"Watching {a.watch} for GeoTIFFs (field '{a.field_name}')")
    while True:
        run_once(a.watch, a.field_name, **kw)
        if a.once:
            return 0
        time.sleep(a.interval)


if __name__ == "__main__":
    raise SystemExit(main())
