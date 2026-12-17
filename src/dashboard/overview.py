"""
overview.py - the dashboard's home page: live mission control for the predictive twin.

Reads the same /ue5/frame the UE5 PaddyTwin level uses, so the numbers match the Unreal panel:
KPIs (harvest now / in 7 days, worst disease, fungicide saved, twin error, missions),
TWIN / REALITY / FORECAST +7 DAYS field maps, the narration, and the actions.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

import numpy as np
import pandas as pd
import streamlit as st

from src.dashboard.ui_shell import C

API = f"http://{os.getenv('UAV_TWIN_API_HOST', '127.0.0.1')}:{os.getenv('UAV_TWIN_API_PORT', '8008')}"
GRID = 20

RISK_SCALE = [[0.0, "#1F7A3A"], [0.3, "#8DBE3A"], [0.55, "#E0B83C"], [0.78, "#A2592A"], [1.0, "#5E1A12"]]
LAYERS = {
    "Crop health": ("health", RISK_SCALE, 0.0, 1.0),
    "NDVI": ("ndvi", "Greens", 0.2, 0.9),
    "Stress": ("stress", "YlOrBr", 0.0, 0.4),
    "Fungus": ("fungus", "OrRd", 0.0, 0.6),
    "Uncertainty": ("std", "Greys", 0.0, 0.12),
}


# ----------------------------------------------------------------- API
def _get(path: str, timeout: float = 3.0):
    with urllib.request.urlopen(f"{API}{path}", timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _post(path: str, body: dict, timeout: float = 8.0):
    req = urllib.request.Request(f"{API}{path}", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _act(label: str, path: str, body: dict) -> None:
    try:
        _post(path, body)
        st.toast(f"{label}: started", icon=":material/check_circle:")
    except urllib.error.HTTPError as e:
        st.toast("Busy: wait for the current step, or press Stop" if e.code == 409 else f"{label}: HTTP {e.code}",
                 icon=":material/hourglass_top:")
    except Exception:
        st.toast(f"Cannot reach the twin API at {API}", icon=":material/cloud_off:")


# ----------------------------------------------------------------- helpers
def _grid(field: dict, prefix: str, kind: str) -> np.ndarray | None:
    def arr(name):
        v = field.get(name)
        return None if not v else np.asarray(v, dtype=float).reshape(GRID, GRID)
    s, f = arr(f"{prefix}stress"), arr(f"{prefix}fungus")
    if kind == "health":
        if s is None or f is None:
            return None
        return np.clip(np.maximum(np.clip(s * 2.5, 0, 1) * 0.6, np.clip(f * 1.6, 0, 1)), 0, 1)
    if kind == "std":
        return arr("forecast_std" if prefix == "forecast_" else ("stress_std" if prefix == "" else "__none__"))
    return arr(f"{prefix}{kind}")


def _heatmap(z: np.ndarray, scale, zmin: float, zmax: float, title_color: str):
    import plotly.graph_objects as go
    fig = go.Figure(go.Heatmap(z=z, colorscale=scale, zmin=zmin, zmax=zmax, showscale=False,
                               xgap=1, ygap=1, hovertemplate="row %{y}, col %{x}<br>%{z:.3f}<extra></extra>"))
    fig.update_layout(height=290, margin=dict(l=0, r=0, t=0, b=0),
                      xaxis=dict(visible=False, constrain="domain"),
                      yaxis=dict(visible=False, autorange="reversed", scaleanchor="x"))
    return fig


def _kpi(label: str, value: str, unit: str = "", foot: str = "") -> str:
    u = f"<small>{unit}</small>" if unit else ""
    return (f'<div class="pt-kpi"><div class="pt-kpi-label">{label}</div>'
            f'<div class="pt-kpi-value">{value}{u}</div><div class="pt-kpi-foot">{foot}</div></div>')


def _offline() -> None:
    with st.container(border=True):
        st.markdown(f"#### :material/cloud_off: The twin API is not running")
        st.markdown(f"The live overview reads the twin at `{API}`. Start it, then this page connects by itself.")
        st.code("start_demo.bat          # Windows, from the repository folder\n"
                "python digital_twin_api.py   # or directly", language="bash")
        st.caption("Every other page in the sidebar works without the API.")


def _send_field() -> None:
    from src.dashboard import twin_link
    ss = st.session_state
    ss["twin_link"] = twin_link.push_field(ss["ms_image"], ss.get("field_name", "Uploaded field"),
                                          ss.get("field_geo"), ss.get("crop_stage"))
    ss["ue_open_msg"] = ss["twin_link"]


def _open_unreal() -> None:
    try:
        from src.ue5_integration.ue_launcher import open_paddy_twin
        with st.spinner("Contacting Unreal Engine..."):
            st.session_state["ue_open_msg"] = open_paddy_twin()
    except Exception as e:
        st.session_state["ue_open_msg"] = (False, f"Could not open Unreal Engine: {e}")


# ----------------------------------------------------------------- page
def render() -> None:
    st.markdown('<div class="pt-crumb">Live operations &nbsp;›&nbsp; <b>Live twin &amp; drones</b></div>', unsafe_allow_html=True)
    from src.dashboard import twin_link
    src = twin_link.twin_source() or {}
    uploaded = src.get("source") == "upload"
    title = src.get("name", "Field Alpha") if uploaded else "Field Alpha (simulated)"
    head_l, head_r = st.columns([3, 2], vertical_alignment="bottom")
    with head_l:
        st.markdown(f'<div class="pt-title">{title} &nbsp;·&nbsp; Paddy rice</div>'
                    '<div class="pt-sub">The twin estimates the field from drone scouting, forecasts the next 7 days, '
                    'and sends the drones to spray only where it matters.</div>', unsafe_allow_html=True)
    with head_r:
        t_col, b_col = st.columns([1, 1.4], vertical_alignment="center")
        live = t_col.toggle("Live updates", value=st.query_params.get("live", "1") != "0",
                            help="Refresh every 2 seconds (open with ?live=0 to start paused)")
        b_col.button("Open in Unreal Engine", icon=":material/sports_esports:", type="primary",
                     use_container_width=True, on_click=_open_unreal,
                     help="Opens the 3D PaddyTwin level in Unreal Engine on this PC (or brings it to the front) "
                          "and starts the paddy twin there. Actions on this page then move the drones in Unreal too.")
    if src and not uploaded and "ms_image" in st.session_state:
        c1, c2 = st.columns([4, 1.3], vertical_alignment="center")
        c1.info(f"The live twin is showing the simulated field, not **{st.session_state.get('field_name', 'your field')}**.",
                icon=":material/info:")
        c2.button("Send to live twin", icon=":material/upload:", use_container_width=True, on_click=_send_field)
    elif not src and "ms_image" in st.session_state:
        pass                                      # API offline: the panel below explains how to start it
    msg = st.session_state.pop("ue_open_msg", None)
    if msg:
        (st.success if msg[0] else st.error)(msg[1], icon=":material/sports_esports:")
    _live_panel(live)
    _disease_outlook()
    _spray_decision()
    _irrigation_plan()
    _season_plan()
    _missions()
    st.markdown("<div style='height:.6rem'></div>", unsafe_allow_html=True)
    st.markdown("##### How the twin works")
    steps = [("01", "Sense", "Drones fly multispectral scouting passes over the paddy."),
             ("02", "Assimilate", "Every frame updates the twin's estimate of stress, disease and moisture."),
             ("03", "Predict", "The twin simulates the next 7 days with and without spraying."),
             ("04", "Act", "Only zones above the action threshold are sprayed, by the swarm."),
             ("05", "Verify", "Later passes confirm recovery; twin-vs-reality error keeps falling.")]
    st.markdown('<div class="pt-flow">' + "".join(
        f'<div class="pt-step"><div class="pt-step-n">{n}</div><div class="pt-step-t">{t}</div>'
        f'<div class="pt-step-d">{d}</div></div>' for n, t, d in steps) + "</div>", unsafe_allow_html=True)


def _live_panel(live: bool) -> None:
    @st.fragment(run_every=2.0 if live else None)
    def panel():
        try:
            frame = _get("/ue5/frame?since=-1")
        except Exception:
            _offline()
            return
        field, m, status = frame.get("field") or {}, frame.get("metrics") or {}, frame.get("status") or {}
        _status_row(frame, field, m, status)
        _kpis(m, field)
        left, right = st.columns([2.35, 1], gap="medium")
        with left:
            _maps(field)
        with right:
            _controls(frame)
            _error_chart(m)
    panel()


def _status_row(frame, field, m, status) -> None:
    running = frame.get("demo_running")
    drones = (frame.get("drones") or {}).get("drones") or {}
    flying = sum(1 for p in drones.values() if p and p[2] > 1.5)
    spraying = sum(1 for p in drones.values() if p and p[3])
    rain = (frame.get("weather") or {}).get("precipitation_mm", 0.0)
    fs = frame.get("field_source") or {}
    pills = [
        (C["accent"], "Twin API connected"),
        (C["accent"] if fs.get("source") == "upload" else C["muted"],
         "Your uploaded field" if fs.get("source") == "upload" else "Simulated field"),
        (C["amber"] if running else C["muted"], "Demo running" if running else "Demo idle"),
        (C["blue"], f"Day {m.get('sim_day', field.get('sim_day', '-'))} · {m.get('growth_stage', field.get('growth_stage', ''))}"),
        (C["violet"] if flying else C["muted"], f"{flying}/{len(drones) or 3} drones airborne" + (f" · {spraying} spraying" if spraying else "")),
        (C["blue"] if rain > 1 else C["muted"], f"Rain {rain:.1f} mm"),
    ]
    st.markdown("".join(f'<span class="pt-pill"><span class="pt-dot" style="background:{c}"></span>{t}</span>'
                        for c, t in pills), unsafe_allow_html=True)
    text = status.get("text") or "Waiting for the first step. Press Start demo or Next day."
    st.markdown(f'<div class="pt-status" style="margin:.6rem 0 .9rem 0">{text}</div>', unsafe_allow_html=True)


def _kpis(m, field) -> None:
    if not m:
        return
    h, f, ms, e = m["harvest_t_ha"], m["fungicide"], m["missions"], m["twin_error"]
    wi = field.get("what_if") or {}
    d_no = h["in_7d_no_spray"] - h["now"]
    d_sp = h["in_7d_if_sprayed"] - h["in_7d_no_spray"]
    cards = [
        _kpi("Expected harvest", f"{h['now']:.2f}", "t/ha",
             f"7 days, no spray <span class='{'pt-down' if d_no < 0 else 'pt-up'}'>{d_no:+.2f}</span>"),
        _kpi("If sprayed (7 days)", f"{h['in_7d_if_sprayed']:.2f}", "t/ha",
             f"<span class='pt-up'>{d_sp:+.2f}</span> vs no spray" + (
                 f" · zones {', '.join(str(z) for z in h.get('spray_zones') or [])}" if h.get("spray_zones") else "")),
        _kpi("Peak disease, 7 days",
             f"{wi['no_spray']['fungus_peak'] * 100:.0f}%" if wi else "–", "",
             f"<span class='pt-up'>{wi['if_sprayed']['fungus_peak'] * 100:.0f}%</span> if sprayed" if wi else ""),
        _kpi("Fungicide saved", f"{f['saved_pct']:.0f}%" if f.get("blanket_kg") else "–", "",
             f"{f['used_kg']:.1f} kg vs {f['blanket_kg']:.0f} kg whole-field" if f.get("blanket_kg") else "none used yet"),
        _kpi("Twin vs reality error", f"{e['now']:.3f}" if e.get("now") is not None else "–", "",
             f"from {e['first']:.3f} at start" if e.get("first") is not None else ""),
        _kpi("Missions", f"{ms['scout'] + ms['spray']}", "",
             f"{ms['scout']} scout · {ms['spray']} spray · {ms['flight_min']:.0f} min"),
    ]
    cols = st.columns(len(cards), gap="small")
    for c, html in zip(cols, cards):
        c.markdown(html, unsafe_allow_html=True)
    st.markdown("<div style='height:.8rem'></div>", unsafe_allow_html=True)


def _maps(field) -> None:
    with st.container(border=True):
        top_l, top_r = st.columns([1, 2.2], vertical_alignment="center")
        top_l.markdown("**Field maps** &nbsp;<span style='color:#8D9CB6;font-size:.85rem'>20 × 20 cells of 5 m</span>",
                       unsafe_allow_html=True)
        layer = top_r.segmented_control("Layer", list(LAYERS), default="Crop health", key="ov_layer",
                                        label_visibility="collapsed") or "Crop health"
        kind, scale, zmin, zmax = LAYERS[layer]
        cols = st.columns(3, gap="small")
        views = [("", "TWIN", "what the twin believes now", C["blue"]),
                 ("truth_", "REALITY", "hidden ground truth", C["amber"]),
                 ("forecast_", "FORECAST +7 DAYS", "if nothing is done", C["violet"])]
        for col, (prefix, name, sub, colr) in zip(cols, views):
            with col:
                st.markdown(f'<div class="pt-fieldlabel" style="color:{colr}">{name}</div>'
                            f'<div class="pt-fieldsub">{sub}</div>', unsafe_allow_html=True)
                z = _grid(field, prefix, kind)
                if z is None:
                    st.caption("Not available for this field" if kind == "std" and prefix == "truth_" else "No data yet")
                else:
                    st.plotly_chart(_heatmap(z, scale, zmin, zmax, colr), use_container_width=True,
                                    config={"displayModeBar": False}, key=f"ov_map_{prefix}{kind}")
        if layer == "Crop health":
            st.markdown('<div class="pt-legend">' + "".join(
                f'<span><i style="background:{c}"></i>{t}</span>' for c, t in
                [("#1F7A3A", "Healthy"), ("#8DBE3A", "Mild stress"), ("#E0B83C", "Stressed"),
                 ("#A2592A", "Severe"), ("#5E1A12", "Fungal disease")]) + "</div>", unsafe_allow_html=True)


def _controls(frame) -> None:
    running = frame.get("demo_running")
    with st.container(border=True):
        st.markdown("**Mission control**")
        if running:
            st.button("Stop demo", icon=":material/stop_circle:", type="primary", use_container_width=True,
                      on_click=_act, args=("Stop", "/demo/stop", {}))
        else:
            st.button("Start demo", icon=":material/play_circle:", type="primary", use_container_width=True,
                      on_click=_act, args=("Demo", "/demo/start", {}))
        a, b = st.columns(2)
        a.button("Next day", icon=":material/today:", use_container_width=True, disabled=running,
                 on_click=_act, args=("Next day", "/live/action", {"action": "next_day"}))
        b.button("Scout", icon=":material/travel_explore:", use_container_width=True, disabled=running,
                 on_click=_act, args=("Scout", "/live/action", {"action": "scout"}))
        a.button("Spray", icon=":material/water_drop:", use_container_width=True, disabled=running,
                 on_click=_act, args=("Spray", "/live/action", {"action": "spray"}))
        b.button("Reset", icon=":material/restart_alt:", use_container_width=True, disabled=running,
                 on_click=_act, args=("Reset", "/live/action", {"action": "reset"}))
        st.button("Scout + spray", icon=":material/bolt:", use_container_width=True, disabled=running,
                  on_click=_act, args=("Scout + spray", "/live/action", {"action": "auto"}))
        with st.popover("What-if: inject outbreak", icon=":material/coronavirus:", use_container_width=True,
                        disabled=running):
            st.caption("Plants a disease patch in the hidden REALITY field. The twin isn't told; scouting finds it.")
            r = st.slider("Row (north → south)", 0, 19, 14, key="ov_ob_row")
            c = st.slider("Column (west → east)", 0, 19, 5, key="ov_ob_col")
            st.button("Inject", type="primary", use_container_width=True, on_click=_act,
                      args=("Outbreak", "/live/action", {"action": "outbreak", "row": r + 0.5, "col": c + 0.5}))



MANUAL_CHECKS = [
    "Batteries charged and spares ready",
    "Propellers, arms and spray nozzles inspected",
    "Tank filled with the right product and dose",
    "Flight area checked for no-fly zones (Digital Sky / local rules) and people",
    "Buffer kept from houses, water bodies and other crops",
    "Operator and helper wearing protective equipment (PPE)",
]


def _disease_outlook() -> None:
    """7-day blast / brown spot / sheath blight risk from forecast leaf wetness."""
    with st.expander("Disease risk, next 7 days", icon=":material/coronavirus:"):
        try:
            r = _get("/twin/disease-risk?days=7", timeout=20)
        except Exception as e:
            st.caption(f"Disease outlook unavailable: {e}")
            return
        colour = {"high": C["red"], "moderate": C["amber"], "low": C["accent"]}
        cols = st.columns(len(r["diseases"]))
        for col, d in zip(cols, r["diseases"]):
            with col:
                st.markdown(f"**{d['disease']}** <span style='color:{colour[d['level']]};font-weight:700'>"
                            f"{d['level'].upper()}</span><br><span style='color:{C['muted']};font-size:.8rem'>"
                            f"<i>{d['pathogen']}</i></span>", unsafe_allow_html=True)
                st.bar_chart(pd.DataFrame({"risk": d["daily"]}, index=[f"D{i + 1}" for i in range(len(d["daily"]))]),
                             height=110, color=colour[d["level"]])
                if d["first_high_day"]:
                    st.caption(f"High from day {d['first_high_day']}. {d['advice']}")
        st.caption(f"Infection index from leaf-wetness hours and their temperature (generic infection model, "
                   f"Magarey et al. 2005); wetness {r['wetness_source']}; weather: {r['weather_source']}. "
                   f"Starting parameters: fit them to local disease records.")


def _spray_decision() -> None:
    """Spray now, later or not at all: the twin runs each option forward under the forecast."""
    with st.expander("Should we spray? (twin decision)", icon=":material/balance:"):
        st.caption("The twin runs the field forward three weeks under the weather forecast, for several "
                   "plausible versions of the disease map (from its uncertainty), with and without spraying. "
                   "Gains are harvest value minus fungicide and drone hire, in ₹.")
        c1, c2 = st.columns([1, 3])
        cautious = c2.toggle("Cautious (judge by the worst 20% of outcomes)", key="ov_spray_risk",
                             help="Off: the option with the best expected gain. On: the best average over the "
                                  "worst 20% of plausible outcomes (CVaR-20).")
        if c1.button("Compare spray options", icon=":material/compare_arrows:", key="ov_spray_dec", type="primary"):
            with st.spinner("Running the options on the twin..."):
                try:
                    st.session_state["ov_spray_decision"] = _post(
                        "/twin/spray-decision", {"risk": "averse" if cautious else "neutral"}, timeout=240)
                except Exception as e:
                    st.session_state["ov_spray_decision"] = {"error": str(e)}
        res = st.session_state.get("ov_spray_decision")
        if not res:
            return
        if "error" in res:
            st.error(f"Could not compare the options: {res['error']}")
            return
        rec = res["recommendation"]
        (st.warning if res.get("scout_first") else st.success)(rec["text"], icon=":material/lightbulb:")
        if res["options"]:
            rows = [{"Option": o["option"].capitalize(),
                     "Gain vs no spray (₹)": f"{o['gain_rs']:,.0f}",
                     "Likely range (₹)": f"{o['gain_rs_p10']:,.0f} to {o['gain_rs_p90']:,.0f}" if "gain_rs_p10" in o else "–",
                     "Chance it pays": f"{o['p_better_than_none'] * 100:.0f}%" if "p_better_than_none" in o else "–",
                     "Worst 20% (₹)": f"{o['gain_rs_cvar20']:,.0f}" if "gain_rs_cvar20" in o else "–",
                     "Harvest (t/ha)": f"{o['harvest_t_ha']:.2f}",
                     "Weather that day": (f"{o['rain_mm']:.0f} mm, wind {o['wind_m_s']:.1f} m/s" if "rain_mm" in o else "–")
                                         + (f" ⚠️ {o['notes']}" if o.get("notes") else "")}
                    for o in res["options"]]
            st.dataframe(rows, hide_index=True, use_container_width=True)
            names = {r["zone_id"]: r["zone"] for r in res["zone_risk"]}
            st.caption(f"Zones: {', '.join(names.get(z, str(z)) for z in res['zones'])} · "
                       f"{res['spray_area_ha']:.2f} ha · spray cost ₹{res['spray_cost_rs']:,.0f} · "
                       f"weather: {res.get('weather_source', '')}")
        if res.get("scout_first"):
            st.info("Plan a scouting flight with **Only where the twin is unsure** below, then compare again.",
                    icon=":material/travel_explore:")


def _irrigation_plan() -> None:
    """Continuous flooding vs alternate wetting and drying, run on the twin."""
    with st.expander("Irrigation: save water with AWD", icon=":material/water_drop:"):
        st.caption("Alternate wetting and drying: let the water drop to 15 cm below the soil (field water tube), "
                   "then re-flood; keep it flooded around flowering. Both ways are run on the twin.")
        c1, c2 = st.columns(2)
        thr = c1.slider("Re-flood when the water is this far below the soil (cm)", 5, 30, 15, key="ov_awd_thr")
        pump = c2.number_input("Pumping cost (₹ per ha per mm)", 0.0, 200.0, 20.0, key="ov_awd_pump",
                               help="1 mm on 1 ha is 10 m³. Free farm power: set 0.")
        if st.button("Compare irrigation", icon=":material/water:", key="ov_awd_go"):
            try:
                st.session_state["ov_awd"] = _post("/twin/irrigation-plan",
                                                   {"threshold_cm": -float(thr), "pump_rs_per_ha_mm": pump}, timeout=120)
            except Exception as e:
                st.session_state["ov_awd"] = {"error": str(e)}
        r = st.session_state.get("ov_awd")
        if not r:
            return
        if "error" in r:
            st.error(r["error"])
            return
        m = st.columns(4)
        m[0].metric("Water saved", f"{r['water_saved_pct']:.0f}%", f"{r['water_saved_m3']:,.0f} m³")
        m[1].metric("Harvest, AWD", f"{r['awd']['harvest_t_ha']:.2f} t/ha",
                    f"{r['awd']['harvest_t_ha'] - r['continuous']['harvest_t_ha']:+.2f}")
        m[2].metric("Pumping saved", f"₹{r['pumping_saved_rs']:,.0f}")
        m[3].metric("Net", f"₹{r['net_rs']:,.0f}")
        st.info(r["recommendation"], icon=":material/lightbulb:")
        due = [z for z in r["zones"] if z["next_irrigation_day"]]
        if due:
            st.dataframe([{"Zone": z["zone"], "Water level now (cm)": z["water_level_cm"],
                           "Irrigate on day": z["next_irrigation_day"]} for z in sorted(due, key=lambda z: z["next_irrigation_day"])],
                         hide_index=True, use_container_width=True)


def _season_plan() -> None:
    """Week-by-week nitrogen and fungicide plan to harvest."""
    with st.expander("Season plan to harvest", icon=":material/event_note:"):
        st.caption("Each week the twin tries doing nothing, nitrogen, fungicide or both, runs each to harvest "
                   "under several weather futures, and keeps the most profitable; then it moves a week on and "
                   "decides again. At most 3 sprays, 10+ days apart; at most 2 nitrogen splits.")
        if st.button("Plan the season", icon=":material/calendar_month:", key="ov_season_go"):
            with st.spinner("Planning on the twin (up to a minute)..."):
                try:
                    st.session_state["ov_season"] = _post("/twin/season-plan", {}, timeout=300)
                except Exception as e:
                    st.session_state["ov_season"] = {"error": str(e)}
        r = st.session_state.get("ov_season")
        if not r:
            return
        if "error" in r:
            st.error(r["error"])
            return
        if not r.get("weeks"):
            st.info(r.get("note", "Nothing to plan."))
            return
        st.success(r["summary"] + f" Planned inputs ₹{r['planned_cost_rs']:,.0f}.", icon=":material/check_circle:")
        for w in r.get("warnings", []):
            st.warning(w, icon=":material/science:")
        label = {"none": "–", "nitrogen": "Nitrogen top-dress", "spray": "Fungicide", "nitrogen+spray": "Nitrogen + fungicide"}
        st.dataframe([{"Week": w["week"], "Stage": w["stage"], "Action": label[w["action"]],
                       "Gain (₹)": f"{w['expected_gain_rs']:,.0f}" if w["action"] != "none" else "",
                       "Chance it pays": f"{w['chance_it_pays'] * 100:.0f}%" if w["action"] != "none" else "",
                       "Zones flagged": ", ".join(map(str, w["flagged_zones"])) or "–"} for w in r["weeks"]],
                     hide_index=True, use_container_width=True)


def _missions() -> None:
    """Drone mission files for real flights, and a pre-flight checklist."""
    with st.expander("Drone missions for real flights", icon=":material/flight_takeoff:"):
        st.caption("The twin plans each drone's route. Download it as QGroundControl waypoint files "
                   "(.waypoints, one per drone) for Mission Planner / QGroundControl and ArduPilot drones.")
        left, right = st.columns([1, 1.3], gap="large")
        with left:
            kind = st.segmented_control("Mission", ["scout", "spray"], default="scout", key="ov_mission_kind",
                                        format_func=lambda k: {"scout": "Scout the field", "spray": "Spray flagged zones"}[k])
            body = {"kind": kind or "scout"}
            if (kind or "scout") == "scout":
                body["adaptive"] = st.toggle("Only where the twin is unsure", key="ov_adaptive",
                                             help="Fly only the zones where a closer look could change the "
                                                  "spray decision (uncertain and near the threshold).")
            body["refills"] = st.toggle("Allow refills and battery swaps", value=True, key="ov_refills",
                                        help="Big jobs are split into sorties: one mission file per sortie.")
            if st.button("Plan mission files", icon=":material/route:", key="ov_plan_mission"):
                try:
                    st.session_state["ov_missions"] = _post("/swarm/mission-files", body, timeout=60)
                except Exception as e:
                    st.session_state["ov_missions"] = {"error": str(e)}
            res = st.session_state.get("ov_missions")
            if res and "error" in res:
                st.error(f"Could not plan the mission: {res['error']}")
            elif res:
                ms = res.get("missions", {})
                if res.get("blocked"):
                    st.error(f"{res['blocked']}. Wait for calmer weather.", icon=":material/air:")
                elif not ms:
                    st.info("Nothing to fly: no zone needs this mission right now.")
                else:
                    import io
                    import zipfile
                    buf = io.BytesIO()
                    with zipfile.ZipFile(buf, "w") as z:
                        for d_id, m in ms.items():
                            z.writestr(f"{res['kind']}_{d_id}.waypoints", m["waypoints"])
                    st.download_button(f"Download {len(ms)} mission file(s) (.zip)", buf.getvalue(),
                                       f"paddytwin_{res['kind']}_missions.zip", "application/zip",
                                       type="primary", use_container_width=True)
                    st.caption(" · ".join(f"{d}: {m['items']} waypoints" for d, m in ms.items())
                               + (f" · about {res['est_time_s'] / 60:.0f} min with wind {res['wind_m_s']:.1f} m/s"
                                  if res.get("est_time_s") else "")
                               + (f" · {len(res['unassigned'])} task(s) unassigned" if res.get("unassigned") else ""))
        with right:
            st.markdown("**Pre-flight checklist**")
            try:
                w = _get("/ue5/frame?since=0").get("weather") or {}
            except Exception:
                w = {}
            wind, rain, temp = w.get("wind_speed_m_s"), w.get("precipitation_mm"), w.get("temperature_c")
            spray = (st.session_state.get("ov_mission_kind") or "scout") == "spray"
            auto = [("Wind", wind is not None and wind <= (5.0 if spray else 10.0),
                     f"{wind:.1f} m/s" if wind is not None else "unknown",
                     "spraying drifts above ~5 m/s" if spray else "above ~10 m/s is unsafe to fly"),
                    ("Rain", rain is not None and rain <= 1.0, f"{rain:.1f} mm today" if rain is not None else "unknown",
                     "rain washes the spray off and grounds most drones"),
                    ("Heat", temp is not None and temp <= 35.0, f"{temp:.0f} °C" if temp is not None else "unknown",
                     "spray evaporates in strong heat: fly early morning or evening")]
            for name, ok, val, why in auto:
                icon = "✅" if ok else "⚠️"
                st.markdown(f"{icon} **{name}:** {val}" + ("" if ok else f" <span style='color:{C['amber']}'>({why})</span>"),
                            unsafe_allow_html=True)
            done = sum(st.checkbox(t, key=f"ov_chk_{i}") for i, t in enumerate(MANUAL_CHECKS))
            if done == len(MANUAL_CHECKS) and all(ok for _, ok, _, _ in auto):
                st.success("All checks passed. Ready to fly.", icon=":material/check_circle:")
            else:
                st.caption(f"{done}/{len(MANUAL_CHECKS)} manual checks done.")


def _error_chart(m) -> None:
    hist = ((m or {}).get("twin_error") or {}).get("history") or []
    if len(hist) < 2:
        return
    import plotly.graph_objects as go
    days = [h[0] for h in hist]
    errs = [h[1] for h in hist]
    fig = go.Figure(go.Scatter(x=list(range(len(errs))), y=errs, mode="lines", line=dict(color=C["accent"], width=2.5),
                               fill="tozeroy", fillcolor="rgba(43,214,123,0.10)",
                               customdata=days, hovertemplate="day %{customdata}: %{y:.3f}<extra></extra>"))
    fig.update_layout(height=170, margin=dict(l=0, r=0, t=6, b=0), xaxis=dict(visible=False),
                      yaxis=dict(title=None, tickformat=".2f"))
    with st.container(border=True):
        st.markdown("**Twin vs reality error** <span style='color:#8D9CB6;font-size:.8rem'>(lower is better)</span>",
                    unsafe_allow_html=True)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False}, key="ov_err")
