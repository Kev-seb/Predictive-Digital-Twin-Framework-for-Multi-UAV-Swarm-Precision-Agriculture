"""Field data: radiometric calibration (Upload page) and the Field measurements page (ground truth, IoT sensors)."""

from __future__ import annotations

import copy
import io

import numpy as np
import pandas as pd
import streamlit as st

from src.dashboard.overview import _get, _post


def calibration_panel(set_field) -> None:
    """Reflectance-panel calibration of the loaded image; ``set_field`` reloads the field with the result."""
    img = st.session_state.get("ms_image")
    if img is None:
        return
    from src.core import radiometric as rc
    with st.expander("Radiometric calibration (reflectance panel)", icon=":material/tune:",
                     expanded=bool((st.session_state.get("load_report") or {}).get("warnings"))):
        st.caption("Make the values true surface reflectance, so NDVI and every later step are right. Use the "
                   "calibration panel photographed before the flight (empirical line method). Take the panel's "
                   "reflectance from its certificate.")
        how = st.radio("Panel values from", ["A box in this image", "A separate panel image", "Typed in"],
                       horizontal=True, key="cal_how")
        h, w = np.asarray(img.bands["nir"]).shape
        panel = None
        if how == "A box in this image":
            c = st.columns(4)
            r0 = c[0].number_input("Top row", 0, h - 1, 0, key="cal_r0")
            c0 = c[1].number_input("Left column", 0, w - 1, 0, key="cal_c0")
            r1 = c[2].number_input("Bottom row", 1, h, min(h, 20), key="cal_r1")
            c1 = c[3].number_input("Right column", 1, w, min(w, 20), key="cal_c1")
            try:
                panel = rc.target_from_region(img.bands, (int(r0), int(c0), int(r1), int(c1)))
            except ValueError as e:
                st.warning(str(e))
        elif how == "A separate panel image":
            up = st.file_uploader("Panel image (GeoTIFF, same camera and settings)", type=["tif", "tiff"], key="cal_up")
            if up is not None:
                import tempfile
                from pathlib import Path
                from src.core.field_image import load_field_image
                tmp = Path(tempfile.gettempdir()) / f"panel_{up.file_id}.tif"
                tmp.write_bytes(up.getvalue())
                pimg, _ = load_field_image(tmp)
                ph, pw = np.asarray(pimg.bands["nir"]).shape
                panel = rc.target_from_region(pimg.bands, (0, 0, ph, pw))
        else:
            c = st.columns(4)
            panel = {b: c[i].number_input(f"{b.replace('_', ' ')} value", 0.0, 100000.0, 0.5, format="%.4f",
                                          key=f"cal_v_{b}") for i, b in enumerate(rc.BANDS)}
        st.markdown("**Panel reflectance** (from its certificate)")
        c = st.columns(5)
        refl = {b: c[i].number_input(b.replace("_", " "), 0.01, 0.99, rc.DEFAULT_PANEL[b], step=0.01,
                                     key=f"cal_r_{b}") for i, b in enumerate(rc.BANDS)}
        ratio = c[4].number_input("Irradiance ratio", 0.2, 5.0, 1.0, step=0.05, key="cal_ratio",
                                  help="Sunlight at panel time ÷ sunlight during the flight (from a downwelling "
                                       "light sensor). 1 if it did not change.")
        if panel:
            st.caption("Panel values: " + ", ".join(f"{b} {v:.4g}" for b, v in panel.items()))
        if st.button("Calibrate this image", icon=":material/auto_fix_high:", disabled=not panel, key="cal_go"):
            new = copy.deepcopy(img)
            rep = rc.calibrate_image(new, [rc.Target(panel, refl)], irradiance_ratio=float(ratio))
            old = dict(st.session_state.get("load_report") or {})
            if "used_px" in old:      # a file-loaded image: keep its load report, now calibrated
                old.update({"units": f"reflectance ({rep['method']})", "warnings": [], "calibration": rep})
            else:
                old = None
            fid = st.session_state.get("field_id")
            set_field(new, st.session_state.get("field_name", "field"), "demo" if fid is None else "calibrated",
                      report=old, saved_field_id=fid)
            st.session_state["cal_result"] = rep
            st.rerun()
        rep = st.session_state.get("cal_result")
        if rep:
            st.success(f"Calibrated ({rep['method']}). Median NDVI {rep['ndvi_median_before']:.2f} → "
                       f"{rep['ndvi_median_after']:.2f}.", icon=":material/check_circle:")


def render() -> None:
    st.header("Field measurements")
    st.caption("Measurements from the field correct the twin where they were taken, and harvested yield checks "
               "its forecast. Each value is converted to the twin's scale with standard agronomic anchors "
               "(see src/twin_core/ground_truth.py): re-fit them to your own data.")
    try:
        meta = _get("/twin/ground-truth", timeout=5)
    except Exception as e:
        st.error(f"The twin API is not reachable: {e}")
        return
    kinds = meta["kinds"]
    left, right = st.columns([1.25, 1], gap="large")
    with left:
        with st.container(border=True):
            st.subheader("Add measurements")
            from src.twin_core.ground_truth import template_csv
            st.download_button("Download the CSV template", template_csv(), "field_measurements_template.csv",
                               "text/csv", icon=":material/download:")
            up = st.file_uploader("Measurements CSV (kind, value, lat, lon or zone_id, date, note)", type=["csv"],
                                  key="gt_csv")
            if up is not None:
                df = pd.read_csv(io.BytesIO(up.getvalue()))
            else:
                df = st.session_state.get("gt_df", pd.read_csv(io.StringIO(template_csv())).head(0))
            df = st.data_editor(df, num_rows="dynamic", use_container_width=True, key="gt_editor",
                                column_config={"kind": st.column_config.SelectboxColumn("kind", options=list(kinds),
                                                                                         required=True)})
            st.session_state["gt_df"] = df
            st.caption(" · ".join(f"`{k}`: {v}" for k, v in kinds.items()))
            if st.button("Send to the twin", type="primary", icon=":material/hub:", disabled=df.empty, key="gt_send"):
                rows = [{k: (None if pd.isna(v) else v) for k, v in r.items()}
                        for r in df.to_dict("records") if not pd.isna(r.get("kind")) and not pd.isna(r.get("value"))]
                try:
                    st.session_state["gt_result"] = _post("/twin/ground-truth", {"rows": rows}, timeout=30)
                except Exception as e:
                    st.session_state["gt_result"] = {"error": str(e)}
            res = st.session_state.get("gt_result")
            if res and "error" in res:
                st.error(res["error"])
            elif res:
                if res["assimilated"]:
                    st.success(f"{len(res['assimilated'])} measurement(s) assimilated.", icon=":material/check_circle:")
                    st.dataframe(pd.DataFrame(res["assimilated"])[["kind", "value", "layer", "as_twin_value",
                                                                   "twin_before", "twin_after"]],
                                 hide_index=True, use_container_width=True)
                for s in res["skipped"]:
                    st.warning(f"Row {s['row'] + 1}: {s['error']}")
        history_panel(meta.get("rows") or [], kinds)
    with right:
        with st.container(border=True):
            st.subheader("Yield check")
            yc = (st.session_state.get("gt_result") or {}).get("yield_check") or meta.get("yield_check")
            if not yc or not yc.get("n"):
                st.caption("Add `yield_t_ha` rows (crop cuts at harvest) to compare with the twin's forecast.")
            else:
                m = st.columns(3)
                m[0].metric("Samples", yc["n"])
                m[1].metric("RMSE", f"{yc['rmse_t_ha']:.2f} t/ha")
                m[2].metric("Bias", f"{yc['bias_t_ha']:+.2f} t/ha")
                st.dataframe(pd.DataFrame(yc["samples"])[["observed_t_ha", "predicted_t_ha"]],
                             hide_index=True, use_container_width=True)
        with st.container(border=True):
            st.subheader("Satellite (Sentinel-2)")
            st.caption("Free 10 m imagery every ~5 days fills the gaps between drone flights. Clouds are masked; "
                       "the satellite-drone NDVI bias is tracked and removed.")
            if st.button("Fetch the newest clear scene", icon=":material/satellite_alt:", key="s2_go"):
                with st.spinner("Searching and reading Sentinel-2 (about a minute)..."):
                    try:
                        st.session_state["s2_result"] = _post("/twin/sentinel2", {}, timeout=300)
                    except Exception as e:
                        st.session_state["s2_result"] = {"assimilated": False, "reason": str(e)}
            r = st.session_state.get("s2_result")
            if not r:
                try:
                    scenes = _get("/twin/sentinel2", timeout=5).get("scenes") or []
                except Exception:
                    scenes = []
                if scenes:
                    r = {"assimilated": True, **scenes[-1]}
            if r:
                if r.get("assimilated") and r.get("twin_sd_before") is None:
                    st.success(f"Last scene {r['date']}: {r['clear_fraction'] * 100:.0f}% of the field clear, "
                               f"scene NDVI {r['ndvi_mean_scene']:.2f}, bias removed {r['bias_removed']:+.3f}.",
                               icon=":material/check_circle:")
                elif r.get("assimilated"):
                    st.success(f"{r['date']}: {r['clear_fraction'] * 100:.0f}% of the field clear, scene NDVI "
                               f"{r['ndvi_mean_scene']:.2f}, bias removed {r['bias_removed']:+.3f}. Twin NDVI "
                               f"uncertainty {r['twin_sd_before']:.3f} → {r['twin_sd_after']:.3f}.",
                               icon=":material/check_circle:")
                else:
                    st.warning(r.get("reason", "Not assimilated"))
        with st.container(border=True):
            canopy_panel()
        with st.container(border=True):
            st.subheader("Field sensors")
            try:
                sensors = _get("/sensors", timeout=5)["sensors"]
            except Exception:
                sensors = []
            if not sensors:
                st.caption("No sensors yet. A sensor needs two HTTP calls: `POST /sensors/register` and "
                           "`POST /sensors/reading`. For a demo: `python scripts/sensor_simulator.py`.")
            else:
                st.dataframe(pd.DataFrame([{"Sensor": s["sensor_id"], "Kind": s["kind"],
                                            "Last value": s["last"][1] if s["last"] else None,
                                            "Readings": len(s["readings"])} for s in sensors]),
                             hide_index=True, use_container_width=True)
                long = [{"t": pd.Timestamp(t, unit="s"), "value": v, "sensor": s["sensor_id"]}
                        for s in sensors for t, v in s["readings"]]
                if long:
                    st.line_chart(pd.DataFrame(long), x="t", y="value", color="sensor", height=200)
            if st.button("Refresh", icon=":material/refresh:", key="gt_refresh"):
                st.rerun()


def history_panel(rows: list, kinds: dict) -> None:
    """Every measurement the twin has received (kept by the API across refreshes and restarts)."""
    with st.container(border=True):
        st.subheader("Measurements in the twin")
        if not rows:
            st.caption("None yet. Upload a CSV above, or run `python scripts/seed_live_ops.py` for simulated data.")
            return
        df = pd.DataFrame([{
            "Date": r.get("date") or (pd.Timestamp(r["sent_at"], unit="s").strftime("%Y-%m-%d")
                                     if r.get("sent_at") else ""),
            "Kind": r.get("kind"), "Value": r.get("value"),
            "Where": r.get("zone_id") or (f"{r['lat']:.5f}, {r['lon']:.5f}" if r.get("lat") is not None else ""),
            "Twin layer": (r.get("result") or {}).get("layer", ""),
            "Twin before": (r.get("result") or {}).get("twin_before"),
            "Twin after": (r.get("result") or {}).get("twin_after"),
            "Note": r.get("note") or "",
        } for r in rows])
        m = st.columns(3)
        m[0].metric("Measurements", len(df))
        m[1].metric("Kinds", df["Kind"].nunique())
        m[2].metric("Last sent", df["Date"].iloc[-1] or "-")
        st.dataframe(df.iloc[::-1], hide_index=True, use_container_width=True, height=260)
        num = df.dropna(subset=["Twin before", "Twin after"])
        if not num.empty:
            import plotly.graph_objects as go
            fig = go.Figure()
            fig.add_bar(x=num["Kind"] + " #" + num.index.astype(str), y=num["Twin before"], name="Twin before")
            fig.add_bar(x=num["Kind"] + " #" + num.index.astype(str), y=num["Twin after"], name="Twin after")
            fig.update_layout(barmode="group", height=240, margin=dict(l=0, r=0, t=24, b=0),
                              title="How each measurement corrected the twin (layer value)",
                              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                              legend=dict(orientation="h", y=-0.3))
            st.plotly_chart(fig, use_container_width=True)


def canopy_panel() -> None:
    """Measured crop height from a photogrammetry DSM: drives the 3D scene and flags lodging."""
    st.subheader("Crop height (3D)")
    st.caption("Upload the DSM that OpenDroneMap / Pix4D / Metashape made from an RGB flight. Crop height = DSM "
               "minus ground: best with a DTM from a bare-field flight before transplanting, otherwise a level "
               "ground plane is fitted through bunds and gaps. The Unreal scene then grows each cell to its "
               "measured height; after flowering, cells far below the field's height are flagged as lodged.")
    dsm = st.file_uploader("DSM (GeoTIFF, metres)", type=["tif", "tiff"], key="chm_dsm")
    dtm = st.file_uploader("DTM / bare-field DSM (optional)", type=["tif", "tiff"], key="chm_dtm")
    if dsm is not None and st.button("Measure crop height", icon=":material/height:", key="chm_go"):
        import requests
        from src.dashboard.overview import API
        files = {"dsm": (dsm.name, dsm.getvalue(), "image/tiff")}
        if dtm is not None:
            files["dtm"] = (dtm.name, dtm.getvalue(), "image/tiff")
        with st.spinner("Reading the elevation model..."):
            try:
                r = requests.post(f"{API}/twin/canopy-height", files=files, timeout=300)
                st.session_state["chm_result"] = r.json() if r.ok else {"error": r.text[:300]}
            except Exception as e:
                st.session_state["chm_result"] = {"error": str(e)}
    r = st.session_state.get("chm_result")
    if not r:
        try:
            r = _get("/twin/canopy-height", timeout=5)
            r = r if r.get("available") else None
        except Exception:
            r = None
    if not r:
        return
    if r.get("error"):
        st.warning(r["error"])
        return
    c = st.columns(3)
    c[0].metric("Median height", f"{r['median_m']:.2f} m",
                help=f"Expected for the stage: {r['expected_m']} m" if r.get("expected_m") else None)
    c[1].metric("Uniformity (CV)", f"{r['cv_pct']:.0f}%")
    c[2].metric("Likely lodged", f"{r['lodging_pct']:.0f}%")
    if r.get("vs_expected") and r["vs_expected"] != "as expected":
        st.info(f"The crop is {r['vs_expected']} for its growth stage (expected {r['expected_m'][0]:.2f}-"
                f"{r['expected_m'][1]:.2f} m).")
    if r.get("warning"):
        st.warning(r["warning"])
    import plotly.express as px
    fig = px.imshow(np.asarray(r["height_m"]), color_continuous_scale="YlGn", origin="upper",
                    labels={"color": "m"}, aspect="equal")
    fig.update_layout(height=260, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      xaxis_visible=False, yaxis_visible=False)
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"Ground: {r.get('method')}" + (f", ground fit RMSE {r['ground_rmse_m']:.2f} m"
                                               if r.get("ground_rmse_m") is not None else ""))
