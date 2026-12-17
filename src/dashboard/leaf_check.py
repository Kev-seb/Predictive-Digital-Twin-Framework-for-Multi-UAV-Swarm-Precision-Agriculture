"""
leaf_check.py - "Leaf disease check" page: a close-up leaf photo -> likely disease, and (optionally) the
finding sent to the live twin as a geotagged observation, like a drone frame.

Every checked photo and its result are kept in outputs/leaf_checks/, so the page shows the latest check
(and a history) after a refresh.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import time
from pathlib import Path

import streamlit as st

from src.dashboard.ui_shell import C

HISTORY_DIR = Path("outputs/leaf_checks")
INDEX = HISTORY_DIR / "index.json"
KEEP = 60


def load_history() -> list[dict]:
    try:
        items = json.loads(INDEX.read_text(encoding="utf-8"))
    except Exception:
        return []
    return [h for h in items if (HISTORY_DIR / h["file"]).exists()]


def save_check(image_bytes: bytes, name: str, results: list[dict], fungal: float) -> dict:
    """Store a checked photo and its result; the same photo is stored once (by content hash)."""
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    cid = hashlib.sha1(image_bytes).hexdigest()[:16]
    items = [h for h in load_history() if h["id"] != cid]
    fname = f"{cid}.jpg"
    from PIL import Image
    im = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    im.thumbnail((1024, 1024))
    im.save(HISTORY_DIR / fname, quality=90)
    entry = {"id": cid, "file": fname, "name": name, "at": time.time(), "fungal": round(float(fungal), 4),
             "results": [{k: r.get(k) for k in ("disease", "probability", "kind", "note")} for r in results],
             "sent": None}
    items.append(entry)
    for old in items[:-KEEP]:
        (HISTORY_DIR / old["file"]).unlink(missing_ok=True)
    items = items[-KEEP:]
    INDEX.write_text(json.dumps(items, indent=1), encoding="utf-8")
    return entry


def _mark_sent(cid: str, row: int, col: int) -> None:
    items = load_history()
    for h in items:
        if h["id"] == cid:
            h["sent"] = {"row": row, "col": col, "at": time.time()}
    INDEX.write_text(json.dumps(items, indent=1), encoding="utf-8")


def _send_to_twin(row: int, col: int, fungal: float, label: str) -> tuple[bool, str]:
    """Assimilate the photo's fungal probability at a cell of the 20 x 20 field map."""
    from src.dashboard import twin_link
    try:
        g = twin_link._request("GET", "/twin/state", timeout=5.0)["grid"]
    except Exception:
        return False, "The live twin is not running (start_demo.bat), so the finding was not sent."
    cell = g["cell_size_m"] * g["rows"] / 20.0                       # the map shows 20 x 20 cells
    south, east = (row + 0.5) * cell, (col + 0.5) * cell
    lat = g["origin_lat"] - south / 110_540.0
    lon = g["origin_lon"] + east / (111_320.0 * math.cos(math.radians(g["origin_lat"])))
    try:
        twin_link._request("POST", "/twin/observe/point", {
            "lat": lat, "lon": lon, "values": {"fungus": round(fungal, 4)}, "source": "leaf_photo",
            "footprint_m": max(1.0, cell / 2), "influence_radius_m": max(4.0, cell * 1.5)})
    except Exception as e:
        return False, f"The twin did not accept the observation: {e}"
    return True, (f"Sent to the live twin: {label} at row {row}, column {col} (fungal probability "
                  f"{fungal * 100:.0f}%). The twin's fungus map is updated around that spot.")


def render() -> None:
    from src.ai_engine import leaf_disease as ld
    from src.dashboard.i18n import t
    st.markdown('<div class="pt-crumb">Live operations &nbsp;›&nbsp; <b>Leaf disease check</b></div>',
                unsafe_allow_html=True)
    st.header(t("leaf_title"))
    st.markdown(t("leaf_intro"))
    if not ld.available():
        st.warning("The disease model has not been trained yet: run `python research/10_train_disease_model.py`.")
        return
    card = ld.card() or {}
    ev = card.get("evaluation", {})
    history = load_history()

    left, right = st.columns([1, 1.2], gap="large")
    with left:
        src = st.segmented_control("Photo", ["Upload", "Camera"], default="Upload", key="leaf_src",
                                   label_visibility="collapsed") or "Upload"
        photo = (st.file_uploader("Leaf photo", type=["jpg", "jpeg", "png"], key="leaf_upload")
                 if src == "Upload" else st.camera_input("Leaf photo", key="leaf_cam"))
    from PIL import Image

    entry = None
    if photo is not None:
        data = photo.getvalue()
        with st.spinner("Analysing the leaf..."):
            results = ld.predict(Image.open(io.BytesIO(data)), top=len(card.get("classes", [])) or 7)
        fungal = ld.fungal_probability(results)
        cid = hashlib.sha1(data).hexdigest()[:16]
        entry = next((h for h in history if h["id"] == cid), None) or \
            save_check(data, getattr(photo, "name", "camera.jpg"), results, fungal)
        st.session_state["leaf_view"] = entry["id"]
        history = load_history()
    elif history:
        want = st.session_state.get("leaf_view")
        entry = next((h for h in history if h["id"] == want), history[-1])

    if entry is None:
        with right:
            st.info("Tips: fill the frame with one leaf, in daylight, in focus, lesions visible.",
                    icon=":material/photo_camera:")
            st.caption("No checks yet. Run `python scripts/seed_live_ops.py` to add simulated example checks.")
            _credits(card)
        return

    img_path = HISTORY_DIR / entry["file"]
    results = entry["results"]
    fungal = entry["fungal"]
    with left:
        if photo is None:
            st.caption(f"Showing a saved check: {entry['name']} · "
                       f"{time.strftime('%d %b %Y %H:%M', time.localtime(entry['at']))}")
        show_why = st.toggle("Show where the AI looked", value=False, key="leaf_why",
                             help="Grad-CAM heatmap: red areas drove the answer most")
        if show_why:
            with st.spinner("Computing the heatmap..."):
                st.image(ld.explain(Image.open(img_path)), use_container_width=True,
                         caption="Red = the parts of the leaf that drove the answer")
        else:
            st.image(str(img_path), use_container_width=True)
    with right:
        top = results[0]
        conf = top["probability"]
        colour = C["accent"] if top["disease"] == "Healthy" else (C["red"] if conf >= 0.6 else C["amber"])
        st.markdown(f"<div class='pt-kpi'><div class='pt-kpi-label'>{t('leaf_most_likely')}</div>"
                    f"<div class='pt-kpi-value' style='color:{colour}'>{t(top['disease'])}</div>"
                    f"<div class='pt-kpi-foot'>{conf * 100:.0f}% confidence · {top.get('kind') or ''}</div></div>",
                    unsafe_allow_html=True)
        if conf < 0.5:
            st.warning(t("leaf_unsure"), icon=":material/help:")
        st.markdown(f"**What it means:** {top.get('note') or ''}")
        st.markdown("**Other possibilities**")
        for r in results[1:3]:
            st.progress(min(1.0, r["probability"]), text=f"{t(r['disease'])} · {r['probability'] * 100:.0f}%")

        with st.container(border=True):
            st.markdown("**Add this finding to the live twin**")
            if entry.get("sent"):
                st.caption(f"Already sent at row {entry['sent']['row']}, column {entry['sent']['col']}.")
            st.caption("Where in the field was the leaf? Row 0 is the north edge, column 0 the west edge "
                       "(the same 20 × 20 map as on Live twin & drones).")
            a, b = st.columns(2)
            row = a.number_input("Row", 0, 19, (entry.get("sent") or {}).get("row", 10), key="leaf_row")
            col = b.number_input("Column", 0, 19, (entry.get("sent") or {}).get("col", 10), key="leaf_col")
            if st.button("Send to twin", icon=":material/hub:", type="primary", key="leaf_send"):
                ok, msg = _send_to_twin(int(row), int(col), fungal, top["disease"])
                if ok:
                    _mark_sent(entry["id"], int(row), int(col))
                (st.success if ok else st.warning)(msg)
        st.caption(f"Model tested on leaves it never saw: {ev.get('test_accuracy', 0) * 100:.0f}% overall, "
                   f"{(ev.get('field_photos_accuracy') or 0) * 100:.0f}% on real field photos. " + t("leaf_not_diagnosis"))
        _credits(card)

    _history_gallery(history, entry["id"])


def _history_gallery(history: list[dict], current: str) -> None:
    if not history:
        return
    st.markdown("#### Recent checks")
    recent = history[::-1][:12]
    cols = st.columns(6)
    for i, h in enumerate(recent):
        top = h["results"][0]
        with cols[i % 6]:
            st.image(str(HISTORY_DIR / h["file"]), use_container_width=True)
            label = f"{top['disease']} · {top['probability'] * 100:.0f}%"
            if st.button(label, key=f"leaf_hist_{h['id']}", use_container_width=True,
                         type="primary" if h["id"] == current else "secondary"):
                st.session_state["leaf_view"] = h["id"]
                st.rerun()


def _credits(card: dict) -> None:
    if card.get("credits"):
        st.caption(f"Training data: {card['credits']}")
