"""Village & region page: neighbouring fields, disease reports and cross-farm spread warnings."""

from __future__ import annotations

import json
import urllib.request

import pandas as pd
import streamlit as st

from src.dashboard.overview import API, _get, _post

LEVEL_RGB = {"high": [229, 72, 77], "moderate": [245, 166, 35], "low": [70, 167, 88]}


def _delete(path: str) -> None:
    req = urllib.request.Request(f"{API}{path}", method="DELETE")
    with urllib.request.urlopen(req, timeout=5) as r:
        json.loads(r.read().decode("utf-8"))


def _map(fields, wind):
    import pydeck as pdk
    rows = []
    for f in fields:
        sev = f["severity"]
        rows.append({"name": f["name"], "lat": f["lat"], "lon": f["lon"],
                     "color": LEVEL_RGB["high"] if f["warning"] else LEVEL_RGB.get(f["spore_level"], [120] * 3),
                     "radius": 40 + 160 * (sev or 0.0),
                     "label": f"{f['name']}: severity {'unknown' if sev is None else f'{sev:.0%}'}, "
                              f"spore pressure {f['spore_pressure']:.2f} ({f['spore_level']})"})
    df = pd.DataFrame(rows)
    layer = pdk.Layer("ScatterplotLayer", df, get_position="[lon, lat]", get_fill_color="color",
                      get_radius="radius", radius_min_pixels=6, pickable=True, opacity=0.8)
    text = pdk.Layer("TextLayer", df, get_position="[lon, lat]", get_text="name", get_size=13,
                     get_color=[230, 230, 230], get_pixel_offset=[0, -18])
    view = pdk.ViewState(latitude=float(df["lat"].mean()), longitude=float(df["lon"].mean()), zoom=14)
    st.pydeck_chart(pdk.Deck(layers=[layer, text], initial_view_state=view, map_provider="carto",
                             map_style="dark", tooltip={"text": "{label}"}))


def render() -> None:
    st.header("Village & region")
    st.caption("Blast, brown spot and sheath blight spread on the wind. A field is warned when an infected "
               "field lies upwind *and* the weather there favours infection. Add neighbours' fields and what "
               "they see; your own field comes from the live twin.")
    c = st.columns([1, 1, 2])
    days = c[0].selectbox("Wind over the next", [1, 3, 5, 7], index=1, format_func=lambda d: f"{d} day(s)")
    include_saved = c[1].toggle("Include my saved fields", value=True)
    try:
        v = _get(f"/region?days={days}&include_saved={str(include_saved).lower()}", timeout=60)
    except Exception as e:
        st.error(f"The twin API is not reachable: {e}")
        return
    fields = v["fields"]
    winds = [w for w in v["wind"] if w.get("from_deg") is not None]
    wind_txt = ", ".join(f"from {w['from_deg']:.0f}° at {w['speed_kmh']:.0f} km/h" for w in winds) or "unknown"
    k = st.columns(4)
    k[0].metric("Fields", len(fields))
    k[1].metric("Warnings", v["warnings"])
    k[2].metric("Infection weather", (v.get("weather_risk") or "unknown").title(),
                help=f"Worst disease in the forecast: {v.get('weather_risk_disease')}")
    k[3].metric("Weather", v["weather_source"])
    st.caption(f"Wind (daily dominant): {wind_txt}.")

    for f in fields:
        if f["warning"]:
            st.error(f["message"], icon=":material/coronavirus:")
        elif f["message"] and f["source"] == "live twin":
            st.info(f["message"], icon=":material/air:")

    left, right = st.columns([1.4, 1], gap="large")
    with left:
        try:
            _map(fields, winds)
        except Exception as e:
            st.caption(f"Map unavailable: {e}")
        st.dataframe(pd.DataFrame([{
            "Field": f["name"], "Source": f["source"],
            "Severity": None if f["severity"] is None else round(f["severity"] * 100, 1),
            "Spore pressure": f["spore_pressure"], "Level": f["spore_level"], "Warning": f["warning"],
            "Main source": (f"{f['contributors'][0]['from']} ({f['contributors'][0]['distance_m']} m "
                            f"{f['contributors'][0]['direction_from']})") if f["contributors"] else "",
        } for f in fields]), hide_index=True, use_container_width=True,
            column_config={"Severity": st.column_config.NumberColumn("Severity %", format="%.1f")})
    with right:
        with st.container(border=True):
            st.subheader("Add a field or a disease report")
            with st.form("region_add", clear_on_submit=True):
                name = st.text_input("Field / farmer name")
                a, b = st.columns(2)
                lat = a.number_input("Latitude", -90.0, 90.0, float(fields[0]["lat"]), format="%.6f")
                lon = b.number_input("Longitude", -180.0, 180.0, float(fields[0]["lon"]), format="%.6f")
                area = a.number_input("Area (ha)", 0.05, 1000.0, 1.0, step=0.25)
                disease = b.selectbox("Disease", ["blast", "brown_spot", "sheath_blight"],
                                      format_func=lambda s: s.replace("_", " ").title())
                known = st.checkbox("Disease severity is known", value=True)
                sev = st.slider("Crop with lesions (%)", 0, 100, 10, disabled=not known)
                if st.form_submit_button("Save", icon=":material/add_location_alt:"):
                    if not name.strip():
                        st.warning("Give the field a name")
                    else:
                        _post("/region/fields", {"name": name.strip(), "lat": lat, "lon": lon, "area_ha": area,
                                                 "disease": disease, "severity": sev / 100 if known else None})
                        st.rerun()
            reports = [f for f in fields if f["source"] == "report"]
            if reports:
                pick = st.selectbox("Remove", [f["id"] for f in reports],
                                    format_func=lambda i: next(f["name"] for f in reports if f["id"] == i))
                if st.button("Remove field", icon=":material/delete:"):
                    _delete(f"/region/fields/{pick}")
                    st.rerun()
        with st.expander("How the spread model works, and its limits", icon=":material/info:"):
            m = v["model"]
            st.markdown(
                f"- Spores leaving a field ∝ severity × area; landing falls off as **{m['kernel']}** "
                "(a power-law gradient, the shape found for airborne fungal spores).\n"
                "- Wind turns this into a plume: more downwind, little upwind; calm air spreads it evenly.\n"
                f"- Spore pressure **{m['reference']}**. Moderate ≥ 0.2, high ≥ 1.\n"
                "- **Not calibrated** on local spore-trap data; reports are only as good as the scouting; one "
                "wind for the whole area (fine for a village, not a hilly district).")
