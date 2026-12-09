"""
validation.py - "how accurate is the twin?" from replays of the real drone flights.

scripts/replay_flights.py runs the twin through each field's real flights, oldest first: before every
flight it predicts the flight's NDVI, then assimilates what the drone measured. This panel reads the
reports (outputs/replay/<field>/report.json) and shows prediction error, twin vs the crop model alone.
"""
from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from src.dashboard.ui_shell import C

ROOT = Path(__file__).resolve().parents[2]
REPLAY_DIR = ROOT / "outputs" / "replay"


def load_reports() -> list[dict]:
    reports = []
    for p in sorted(REPLAY_DIR.glob("*/report.json")):
        try:
            reports.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    return reports


def summary(rep: dict) -> dict | None:
    scored = [r for r in rep.get("flights", [])[1:] if "twin_rmse" in r]   # flight 1 has nothing to learn from
    if not scored:
        return None
    tw = sum(r["twin_rmse"] for r in scored) / len(scored)
    mo = sum(r["model_only_rmse"] for r in scored) / len(scored)
    return {"flights": len(rep.get("flights", [])), "scored": len(scored), "twin_rmse": tw, "model_rmse": mo,
            "better_pct": (1 - tw / mo) * 100 if mo > 0 else 0.0}


def render(expanded: bool = False) -> None:
    reports = load_reports()
    with st.expander("Validated on real drone flights", icon=":material/verified:", expanded=expanded):
        if not reports:
            st.caption("No validation yet. Run `python scripts/calibrate_paddy.py` once, then "
                       "`python scripts/replay_flights.py --field F1` (and F2) where the raw flight dataset is.")
            return
        st.caption("Before each real flight the twin predicted the field's NDVI, then learned from what the drone "
                   "measured. Lower error is better; the crop model alone shows what the twin adds.")
        setup = reports[0]
        if setup.get("radiometry") == "dji":
            st.caption("Drone NDVI from each image's sunlight-sensor calibration (checked against Sentinel-2 below); "
                       + ("the farmer's usual nitrogen splits assumed (no management records); " if setup.get(
                           "routine_n") else "") + "crop curve fitted on the other field, so each field is unseen.")
        cols = st.columns(len(reports))
        for col, rep in zip(cols, reports):
            s = summary(rep)
            with col:
                st.markdown(f"**Field {rep.get('field')}** · {len(rep.get('flights', []))} flights · "
                            f"<span style='color:{C['muted']}'>{rep.get('weather', '')}</span>",
                            unsafe_allow_html=True)
                if s is None:
                    st.caption("Not enough usable flights to score.")
                    continue
                a, b = st.columns(2)
                a.metric("Twin error (NDVI RMSE)", f"{s['twin_rmse']:.3f}")
                b.metric("Model alone", f"{s['model_rmse']:.3f}",
                         delta=f"{s['better_pct']:.0f}% better with the twin" if s["better_pct"] > 0 else
                         f"{-s['better_pct']:.0f}% worse with the twin", delta_color="normal" if s["better_pct"] > 0
                         else "inverse")
                _chart(rep)


def _chart(rep: dict) -> None:
    import plotly.graph_objects as go
    rows = [r for r in rep.get("flights", []) if "observed_ndvi" in r]
    if len(rows) < 2:
        return
    x = [r["date"] for r in rows]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=[r["observed_ndvi"] for r in rows], name="Drone measured",
                             mode="lines+markers", line=dict(color=C["text"], width=2)))
    fig.add_trace(go.Scatter(x=x, y=[r["twin_predicted_ndvi"] for r in rows], name="Twin predicted",
                             mode="lines+markers", line=dict(color=C["accent"], width=2)))
    fig.add_trace(go.Scatter(x=x, y=[r["model_only_ndvi"] for r in rows], name="Model alone",
                             mode="lines", line=dict(color=C["amber"], width=1.5, dash="dot")))
    fig.update_layout(height=260, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="Mean NDVI",
                      legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False},
                    key=f"val_{rep.get('field')}")


UNC_FILE = ROOT / "outputs" / "validation" / "uncertainty_skill.json"
HYBRID_CARD = ROOT / "models" / "hybrid" / "ndvi_residual_card.json"
S2_FILE = ROOT / "outputs" / "validation" / "dji_vs_sentinel2.json"


def _s2_check(r: dict) -> None:
    """Drone NDVI (raw vs calibrated) against Sentinel-2 on the same days: research/14."""
    import pandas as pd
    raw, cal = r.get("raw_vs_s2"), r.get("dji_vs_s2")
    if not raw or not cal:
        return
    st.markdown(f"**Is the drone NDVI right?** Checked against Sentinel-2 ({cal['n']} flights with a clear scene "
                f"within {r['window_days']} days; the satellite is independent of the drone calibration).")
    st.dataframe(pd.DataFrame([
        {"Drone NDVI": "Raw sensor numbers", "Bias vs satellite": raw["bias"], "RMSE": raw["rmse"],
         "Season correlation": raw["r"], "Season range": raw["drone_range"]},
        {"Drone NDVI": "Sunlight-sensor calibrated", "Bias vs satellite": cal["bias"], "RMSE": cal["rmse"],
         "Season correlation": cal["r"], "Season range": cal["drone_range"]},
    ]), hide_index=True, use_container_width=True)


def render_page() -> None:
    """Validation & trials page: real-flight replay, forecast skill, honest uncertainty, on-farm trials."""
    import io

    import pandas as pd

    from src.evaluation import trial

    st.header("Validation & trials")
    st.caption("How good is the twin, how honest is its uncertainty, and does it change yield and cost on real farms?")
    render(expanded=True)

    with st.expander("Forecast skill and honest uncertainty", icon=":material/insights:", expanded=True):
        if not UNC_FILE.exists():
            st.caption("Run `python research/13_uncertainty_and_skill.py` to fill this in.")
        else:
            r = json.loads(UNC_FILE.read_text(encoding="utf-8"))
            st.caption("Simulated field with a hidden truth (3 seeds, 30 days): the twin forecasts 0-14 days ahead; "
                       "'coverage' is how often the truth fell inside its 90% range (calibrated = 0.90).")
            rows = [{"Layer": layer, "Days ahead": x["horizon_days"], "Twin RMSE": x["rmse"],
                     "No-change RMSE": x["persistence_rmse"], "CRPS": x["crps"],
                     "90% range holds truth": x["coverage"]["90%"]}
                    for layer, xs in r["osse"].items() for x in xs]
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            if r.get("real_flights"):
                rf = r["real_flights"]
                st.markdown(f"**Real flights** ({rf['samples']:,} cells): NDVI forecast RMSE {rf['rmse']:.3f}, "
                            f"bias {rf['bias']:+.3f}; the 90% range held the measurement "
                            f"{rf['coverage']['90%'] * 100:.0f}% of the time.")
            if r.get("real_flights_raw_dn") and r.get("real_flights"):
                a, b = r["real_flights_raw_dn"], r["real_flights"]
                st.caption(f"Before the drone calibration (raw sensor numbers): RMSE {a['rmse']:.3f}, bias "
                           f"{a['bias']:+.3f}, 90% range held {a['coverage']['90%'] * 100:.0f}%. The over-confidence "
                           "came from the data, not the twin.")
        if S2_FILE.exists():
            _s2_check(json.loads(S2_FILE.read_text(encoding="utf-8")))
        if HYBRID_CARD.exists():
            card = json.loads(HYBRID_CARD.read_text(encoding="utf-8"))
            d = card.get("decision", {})
            st.markdown(f"**Hybrid physics + ML correction:** {'adopted' if d.get('adopted') else 'not adopted'} "
                        f"({d.get('best_model')}, {d.get('test', '').replace('_', ' ')}): {d.get('reason')}.")

    with st.expander("On-farm trial: twin vs farmer practice", icon=":material/agriculture:", expanded=True):
        st.caption("Randomised complete block design: each farm is a block with one twin-managed plot and one "
                   "farmer-practice plot, assigned at random. Enter the season's results and analyse.")
        c1, c2 = st.columns([1, 2])
        n = c1.number_input("Farms (blocks)", 2, 40, 6, key="trial_n")
        c1.download_button("Download a randomised plot plan", trial.template_csv([f"Farm{i + 1}" for i in range(int(n))],
                                                                                 seed=int(n)),
                           "trial_plan.csv", "text/csv", icon=":material/download:")
        up = c2.file_uploader("Trial results CSV (from the plan, with outcomes filled in)", type=["csv"], key="trial_up")
        if up is None and c2.button("Try with simulated results", key="trial_demo"):
            st.session_state["trial_df"] = trial.simulate_trial(blocks=int(n), effect_t_ha=0.3, seed=1)
        if up is not None:
            st.session_state["trial_df"] = pd.read_csv(io.BytesIO(up.getvalue()))
        df = st.session_state.get("trial_df")
        if df is not None:
            res = trial.analyse(df)
            rows = [{"Outcome": o["label"], "Twin": o.get("twin_mean"), "Farmer": o.get("farmer_mean"),
                     "Difference": o.get("difference"), "95% CI": o.get("ci95"),
                     "p (paired t)": o.get("p_paired_t"), "Significant": o.get("significant"),
                     "Twin better": o.get("twin_better"), "Farms for 80% power": o.get("blocks_for_80pct_power")}
                    for o in res["outcomes"].values()]
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            st.caption(f"{res['blocks']} farms. A difference is shown as significant at p < 0.05; the permutation "
                       "test gives the same answer without assuming normal errors.")
