"""Milestone M3+ Referee-Grade Robustness Extensions (Peer-Review Revision).

Implements two complementary technical extensions requested for journal-grade rigor:
  1. London 3-Wave ULEZ + March 2021 LEZ Physical Traffic Triangulation (2018-2025 UK DfT AADF, OGL v3.0):
     - Uses the exact unified `prepare_london_dft_panel` coordinate deduplication from `src/traffic_counts.py`
       (eliminating the -6.37% vs -5.88% discrepancy across modules).
     - Disaggregates strictly by `estimation_method_detailed` (`automatic_counter_both_years` primary,
       `manual_count_both_years`, `directly_counted_both_years` excluding `"Dependent on a neighbouring link"`,
       and `all_balanced`).
     - Separates ULEZ-targeted classes (`cars_and_taxis`, `lgv_vans` <= 3.5 t) from `hgv_3plus_axle`
       (non-ULEZ, regulated by March 2021 Euro VI LEZ) and `hgv_2_rigid_axle` (2023->2024 manual-count
       reclassification diagnostic).
     - Adds explicit **March 2021 London-wide LEZ (Euro VI HGV)** checks (2021 vs 2019 pre-COVID and
       2021 vs 2020) to separate LEZ (HGVs) from ULEZ (cars/vans).
     - Replaces `v_pre`-weighted log-diff OLS with exact 2-period **FE-PPML clustered at H3 res-6**.
  2. Optional Weather-Backend Invariance Cross-Check (Direct Copernicus CDS ERA5 vs. NASA POWER MERRA-2):
     - Gated strictly behind `--cds-era5` (requires explicit Copernicus CDS credentials & fresh C3S pull).
     - Compares Stage 1 30-day temporal-block DML (+/-5d embargo) and **DAILY** inside-vs-4-15 km
       Donut TWFE DiD on the audited N=95 three-city panel against the primary US Gov Public Domain
       NASA POWER MERRA-2 baseline (prevents vacuous MERRA-2 vs. MERRA-2 comparison).

Outputs:
  - outputs/tables/london_multiwave_traffic_dft.csv (only with --include-legacy-dft)
  - Optional CDS ERA5 vs. MERRA-2 check (only with --cds-era5)

Usage:
    .venv/bin/python -m src.robustness_extensions --cds-era5
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from src.donut_did import (
    _match_controls_to_treated,
    filter_identifying_cities,
    twfe_clustered_did,
)
from src.stage1_dml import (
    AMSTERDAM_MAX_DATE,
    AUDIT_EXCLUDED_STATIONS,
    DEFAULT_WEATHER_COLS,
    apply_audit_cleaning,
    estimate_station_dml,
    truncate_amsterdam_panel,
    validate_stage1_daily_schema,
)
from src.traffic_counts import (
    DFT_VEHICLE_CLASSES,
    _clustered_mean_and_did,
    _fetch_london_dft_aadf,
    filter_dft_estimation_slice,
    log_pts_to_exact_pct,
    ppml_fe_clustered_did,
    prepare_london_dft_panel,
)
from src.weather_power import fetch_nasa_power_daily

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_PROCESSED_DIR = REPO_ROOT / "data" / "processed"
OUTPUT_TABLES_DIR = REPO_ROOT / "outputs" / "tables"

CITY_COORDS = {
    "london": (51.5074, -0.1278),
    "paris": (48.8566, 2.3522),
    "amsterdam": (52.3676, 4.9041),
}


def run_london_3wave_dft_traffic() -> pd.DataFrame:
    """Evaluate UK DfT AADF traffic flows (2018-2025) across all 3 ULEZ waves + Mar 2021 Euro VI LEZ."""
    df_raw, src_tag = _fetch_london_dft_aadf()
    if df_raw.empty:
        raise RuntimeError("UK DfT AADF data unavailable locally.")

    # Unified coordinate deduplication & polygon/H3 assignment shared with src/traffic_counts.py
    sub = prepare_london_dft_panel(df_raw, max_dist_km=15.0)
    if sub.empty:
        raise RuntimeError("Prepared UK DfT AADF panel is empty.")

    wave_specs = [
        # (wave_id, policy_event, pre_yr, post_yr, target_rings, ctrl_ring)
        (
            "wave1_central_2019_vs_2018",
            "ulez_wave1_central_apr2019",
            2018,
            2019,
            ["central_2019", "inner_2021", "outer_2023", "all_inside_ulez"],
            "outer_5_15km",
        ),
        (
            "lez_mar2021_hgv_2021_vs_2019",
            "lez_euro6_hgv_mar2021",
            2019,
            2021,
            ["all_inside_ulez", "outer_2023", "inner_2021", "central_2019"],
            "outer_5_15km",
        ),
        (
            "lez_mar2021_hgv_2021_vs_2020",
            "lez_euro6_hgv_mar2021",
            2020,
            2021,
            ["all_inside_ulez", "outer_2023", "inner_2021", "central_2019"],
            "outer_5_15km",
        ),
        (
            "wave2_inner_2022_vs_2019",
            "ulez_wave2_inner_oct2021_plus_lez2021",
            2019,
            2022,
            ["central_2019", "inner_2021", "outer_2023", "all_inside_ulez"],
            "outer_5_15km",
        ),
        (
            "wave2_inner_2022_vs_2021",
            "ulez_wave2_inner_oct2021",
            2021,
            2022,
            ["central_2019", "inner_2021", "outer_2023", "all_inside_ulez"],
            "outer_5_15km",
        ),
        (
            "wave3_outer_2024_vs_2022",
            "ulez_wave3_outer_aug2023",
            2022,
            2024,
            ["outer_2023", "all_inside_ulez", "edge_0_2km"],
            "outer_5_15km",
        ),
        (
            "wave3_outer_2025_vs_2022",
            "ulez_wave3_outer_aug2023",
            2022,
            2025,
            ["outer_2023", "all_inside_ulez", "edge_0_2km"],
            "outer_5_15km",
        ),
    ]
    slices = [
        "automatic_counter_both_years",
        "manual_count_both_years",
        "directly_counted_both_years",
        "all_balanced",
    ]

    rows: list[dict[str, Any]] = []
    for wave_id, policy_event, y0, y1, targets, ctrl_ring in wave_specs:
        pre = sub[sub["year"] == y0].copy()
        post = sub[sub["year"] == y1].copy()
        if pre.empty or post.empty:
            continue
        bal = pre.merge(
            post,
            on=["count_point_id", "wave_ring", "ring_group", "signed_dist_km", "signed_dist_outer_km", "h3_cluster_r6"],
            suffixes=("_pre", "_post"),
        )
        if bal.empty:
            continue

        for slice_name in slices:
            s_bal = filter_dft_estimation_slice(bal, slice_name)
            if len(s_bal) < 10:
                continue

            for col_raw, veh_lbl, policy_role in DFT_VEHICLE_CLASSES:
                c0, c1 = f"{col_raw}_pre", f"{col_raw}_post"
                if c0 not in s_bal.columns or c1 not in s_bal.columns:
                    continue
                v0 = pd.to_numeric(s_bal[c0], errors="coerce")
                v1 = pd.to_numeric(s_bal[c1], errors="coerce")
                valid = v0.notna() & v1.notna() & (v0 >= 0.0) & (v1 >= 0.0) & ((v0 + v1) > 0.0)
                vdf = s_bal[valid].copy()
                vdf["v_pre"] = v0[valid].to_numpy(dtype=float)
                vdf["v_post"] = v1[valid].to_numpy(dtype=float)

                ctrl_df = vdf[vdf["wave_ring"] == ctrl_ring]
                if len(ctrl_df) < 3:
                    continue

                for tgt in targets:
                    if tgt == "all_inside_ulez":
                        g_df = vdf[vdf["wave_ring"].isin(["central_2019", "inner_2021", "outer_2023"])]
                    else:
                        g_df = vdf[vdf["wave_ring"] == tgt]
                    if len(g_df) < 3:
                        continue

                    est = ppml_fe_clustered_did(
                        grp_pre=g_df["v_pre"].to_numpy(dtype=float),
                        grp_post=g_df["v_post"].to_numpy(dtype=float),
                        grp_clusters=g_df["h3_cluster_r6"].to_numpy(),
                        ctrl_pre=ctrl_df["v_pre"].to_numpy(dtype=float),
                        ctrl_post=ctrl_df["v_post"].to_numpy(dtype=float),
                        ctrl_clusters=ctrl_df["h3_cluster_r6"].to_numpy(),
                    )
                    if not np.isfinite(est["did_log_pts"]):
                        continue

                    # Unweighted log-diff OLS secondary check (strictly positive links; never v_pre weighted)
                    g_pos = g_df[(g_df["v_pre"] > 0.0) & (g_df["v_post"] > 0.0)]
                    c_pos = ctrl_df[(ctrl_df["v_pre"] > 0.0) & (ctrl_df["v_post"] > 0.0)]
                    ols_did_pct = float("nan")
                    ols_p = float("nan")
                    if len(g_pos) >= 3 and len(c_pos) >= 3:
                        g_ld = 100.0 * (np.log(g_pos["v_post"].to_numpy()) - np.log(g_pos["v_pre"].to_numpy()))
                        c_ld = 100.0 * (np.log(c_pos["v_post"].to_numpy()) - np.log(c_pos["v_pre"].to_numpy()))
                        ols_est = _clustered_mean_and_did(
                            g_ld, g_pos["h3_cluster_r6"].to_numpy(), c_ld, c_pos["h3_cluster_r6"].to_numpy()
                        )
                        ols_did_pct = log_pts_to_exact_pct(ols_est["did_log_pts"])
                        ols_p = float(ols_est["p_did"])

                    dep_share = float((g_df["est_method_clean_pre"] == "dependent_neighbouring_link").mean() * 100.0)
                    rows.append(
                        {
                            "wave_comparison": wave_id,
                            "policy_event": policy_event,
                            "pre_year": y0,
                            "post_year": y1,
                            "slice": slice_name,
                            "estimator": "fe_ppml_h3_res6",
                            "vehicle_class": veh_lbl,
                            "policy_role": policy_role,
                            "target_ring": tgt,
                            "control_ring": ctrl_ring,
                            "n_links_target": int(est["n_links_target"]),
                            "n_links_control": int(est["n_links_control"]),
                            "n_h3_clusters": int(est["n_clusters"]),
                            "dependent_neighbouring_share_pre_pct": round(dep_share, 2),
                            "mean_pre_aadf": float(g_df["v_pre"].mean()),
                            "mean_post_aadf": float(g_df["v_post"].mean()),
                            "target_exact_pct_change": float(est["mean_exact_pct"]),
                            "did_log_pts": float(est["did_log_pts"]),
                            "did_exact_pct": float(est["did_exact_pct"]),
                            "se_did_log_pts": float(est["se_did_log_pts"]),
                            "p_did": float(est["p_did"]),
                            "ols_unweighted_did_exact_pct": ols_did_pct,
                            "ols_unweighted_p_did": ols_p,
                            "dft_source": src_tag,
                        }
                    )

    out_df = pd.DataFrame(rows)
    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUTPUT_TABLES_DIR / "london_multiwave_traffic_dft.csv", index=False)
    print(
        f"[robustness/dft] Saved {len(out_df)} 3-wave ULEZ + Mar 2021 LEZ London UK DfT FE-PPML rows (2018-2025).",
        flush=True,
    )
    return out_df


def run_weather_backend_invariance(use_cds_era5: bool = False) -> pd.DataFrame:
    """Compare primary NASA POWER MERRA-2 Stage 1 & Daily Donut TWFE against direct Copernicus CDS ERA5.

    Gated explicitly behind `use_cds_era5=True` (`--cds-era5`) so the default MERRA-2 pipeline
    never runs a vacuous MERRA-2 vs. MERRA-2 comparison or writes non-commercial weather tables.
    """
    if not use_cds_era5:
        raise RuntimeError(
            "Primary 3-city panels already run on 100% Public Domain NASA POWER MERRA-2. "
            "Pass --cds-era5 (with configured ~/.cdsapirc or CDSAPI_KEY) to run an optional "
            "direct Copernicus C3S ERA5 vs. MERRA-2 invariance benchmark."
        )
    from src.ingest_aq_weather import fetch_city_weather

    cfg = yaml.safe_load((REPO_ROOT / "config" / "cities.yaml").read_text())["cities"]
    panel = apply_audit_cleaning(pd.read_parquet(DATA_PROCESSED_DIR / "aq_weather_panel.parquet"))
    inv = pd.read_csv(OUTPUT_TABLES_DIR / "station_inventory.csv")
    elig = set(inv.loc[inv["balanced_panel_eligible"].astype(bool), "station_id"]) - set(AUDIT_EXCLUDED_STATIONS)
    panel = panel[panel["station_id"].isin(elig)].copy()

    # Validate Stage 1 daily parquet schema (reject legacy pooled-DML & Amsterdam > 2024-12-31)
    s1_daily_p = DATA_PROCESSED_DIR / "stage1_weather_normalized_daily.parquet"
    if s1_daily_p.exists():
        validate_stage1_daily_schema(
            pd.read_parquet(s1_daily_p),
            max_amsterdam_date=AMSTERDAM_MAX_DATE,
            source=str(s1_daily_p),
        )

    # Load primary MERRA-2 Stage 1 station effects and daily Donut sweep for exact 1-to-1 comparison
    base_st = pd.read_csv(OUTPUT_TABLES_DIR / "stage1_station_effects.csv")
    ams_st_post_max = int(base_st.loc[base_st["city"] == "amsterdam", "n_post_days"].max())
    if ams_st_post_max > 1096:
        raise ValueError(
            f"stage1_station_effects.csv has Amsterdam n_post_days={ams_st_post_max} > 1096; "
            "regenerate via src/stage1_dml.py with <= 2024-12-31 truncation."
        )
    base_donut = pd.read_csv(OUTPUT_TABLES_DIR / "donut_sweep.csv")

    cds_frames: list[pd.DataFrame] = []
    for city in CITY_COORDS:
        c_sub = panel[panel["city"] == city]
        d0 = str(c_sub["date"].min().date())
        d1 = str(c_sub["date"].max().date())
        cw = fetch_city_weather(city, start_date=d0, end_date=d1, weather_backend="cds-era5")
        cw["city"] = city
        cds_frames.append(cw)
    cds_w = pd.concat(cds_frames, ignore_index=True)

    panel, _ = truncate_amsterdam_panel(panel, max_date=AMSTERDAM_MAX_DATE)
    cds_w, _ = truncate_amsterdam_panel(cds_w, max_date=AMSTERDAM_MAX_DATE)

    # Swap only the 8 meteorological covariates; keep exact same AQ rows & calendar features
    met_cols = [
        "temp_c",
        "wind_speed_ms",
        "wind_dir_sin",
        "wind_dir_cos",
        "precip_mm",
        "rel_humidity_pct",
        "pressure_hpa",
        "solar_rad_mj",
    ]
    panel_alt = panel.drop(columns=[c for c in met_cols if c in panel.columns], errors="ignore").merge(
        cds_w[["city", "date", *met_cols]], on=["city", "date"], how="inner"
    )

    alt_st_rows: list[dict[str, Any]] = []
    alt_daily_frames: list[pd.DataFrame] = []

    for city in ("london", "paris", "amsterdam"):
        cinfo = cfg[city]
        enf_date = pd.Timestamp(cinfo["lez_effective_date"])
        ann_date = pd.Timestamp(cinfo.get("lez_announcement_date", cinfo["lez_effective_date"]))
        c_df = panel_alt[panel_alt["city"] == city].copy()
        c_df["is_anticipation"] = ((c_df["date"] >= ann_date) & (c_df["date"] < enf_date)).astype(float)
        c_df["is_post"] = (c_df["date"] >= enf_date).astype(float)
        treat_cols = ["is_anticipation", "is_post"] if (enf_date - ann_date).days >= 45 else ["is_post"]

        for sid, s_df in c_df.groupby("station_id"):
            s_valid = s_df.dropna(subset=["no2_ug_m3"]).copy()
            if int((s_valid["date"] < ann_date).sum()) < 180 or int((s_valid["date"] >= enf_date).sum()) < 120:
                continue
            res = estimate_station_dml(
                s_valid,
                y_col="no2_ug_m3",
                treatment_cols=treat_cols,
                weather_cols=DEFAULT_WEATHER_COLS,
                block_days=30,
                n_folds=5,
                embargo_days=5,
            )
            alt_st_rows.append(
                {
                    "city": city,
                    "station_id": sid,
                    "signed_dist_km": float(s_valid["signed_dist_km"].iloc[0]),
                    "baseline_pre_mean": float(s_valid.loc[s_valid["date"] < ann_date, "no2_ug_m3"].mean()),
                    "tau_post_cds_era5": float(res.params["is_post"]),
                    "r2_y_cds_era5": float(res.r2_outcome_oof),
                }
            )
            d = res.daily_series[["date", "y_weather_norm"]].copy()
            d["city"] = city
            d["station_id"] = sid
            d["signed_dist_km"] = float(s_valid["signed_dist_km"].iloc[0])
            d["is_post"] = (d["date"] >= enf_date).astype(float)
            d["is_anticipation"] = ((d["date"] >= ann_date) & (d["date"] < enf_date)).astype(float)
            d["ym_city"] = city + "_" + d["date"].dt.to_period("M").astype(str)
            alt_daily_frames.append(d)

    alt_st = pd.DataFrame(alt_st_rows)
    alt_daily = pd.concat(alt_daily_frames, ignore_index=True)

    inv_meta = inv[["station_id", "station_type"]].drop_duplicates("station_id")
    st_meta = alt_st[["city", "station_id", "baseline_pre_mean"]].merge(inv_meta, on="station_id", how="left")
    st_meta["is_traffic_num"] = (st_meta["station_type"].astype(str).str.lower() == "traffic").astype(float)

    merged_st = base_st[["city", "station_id", "tau_post_dml", "r2_weather_oof"]].merge(
        alt_st, on=["city", "station_id"], how="inner"
    )

    out_rows: list[dict[str, Any]] = []
    for scope in ("london", "paris", "amsterdam", "pooled"):
        st_sub = merged_st if scope == "pooled" else merged_st[merged_st["city"] == scope]
        r_p = float(stats.pearsonr(st_sub["tau_post_dml"], st_sub["tau_post_cds_era5"])[0])
        rho_s = float(stats.spearmanr(st_sub["tau_post_dml"], st_sub["tau_post_cds_era5"])[0])
        diff = st_sub["tau_post_cds_era5"] - st_sub["tau_post_dml"]

        d_sub = alt_daily if scope == "pooled" else alt_daily[alt_daily["city"] == scope]
        d_clean = d_sub[d_sub["is_anticipation"] == 0.0].copy()
        tr_raw = d_clean[d_clean["signed_dist_km"] < 0.0].copy()
        ct_raw = d_clean[(d_clean["signed_dist_km"] >= 4.0) & (d_clean["signed_dist_km"] <= 15.0)].copy()
        tr_df, ct_df, _ = filter_identifying_cities(tr_raw, ct_raw)

        pair_raw = pd.concat([tr_df, ct_df], ignore_index=True)
        id_tr_ids = set(tr_df["station_id"].unique())
        id_ct_ids = set(ct_df["station_id"].unique())
        pair_raw["treat_x_post"] = pair_raw["station_id"].isin(id_tr_ids).astype(float) * pair_raw["is_post"]
        fit_alt_raw = twfe_clustered_did(
            pair_raw, y_col="y_weather_norm", x_cols=["treat_x_post"], unit_col="station_id", time_col="ym_city"
        )

        w_map: dict[str, float] = {}
        id_meta = st_meta[st_meta["station_id"].isin(id_tr_ids | id_ct_ids)]
        for _, c_meta in id_meta.groupby("city"):
            c_tr = set(c_meta.loc[c_meta["station_id"].isin(id_tr_ids), "station_id"])
            c_ct = set(c_meta.loc[c_meta["station_id"].isin(id_ct_ids), "station_id"])
            w_map.update(_match_controls_to_treated(c_meta, c_tr, c_ct, k_neighbors=3))

        m_all = pair_raw[pair_raw["station_id"].isin(w_map.keys())].copy()
        m_all["w"] = m_all["station_id"].map(w_map)
        fit_alt = twfe_clustered_did(
            m_all,
            y_col="y_weather_norm",
            x_cols=["treat_x_post"],
            unit_col="station_id",
            time_col="ym_city",
            weights_col="w",
        )

        b_row = base_donut[
            (base_donut["scope"] == scope)
            & (base_donut["analysis_type"] == "donut_buffer_bias_audit")
            & (base_donut["ring_or_buffer"] == "exclude_0_4km")
            & (base_donut["spec"] == "matched_twfe")
        ].iloc[0]
        b_row_raw = base_donut[
            (base_donut["scope"] == scope)
            & (base_donut["analysis_type"] == "donut_buffer_bias_audit")
            & (base_donut["ring_or_buffer"] == "exclude_0_4km")
            & (base_donut["spec"] == "raw_twfe")
        ].iloc[0]

        out_rows.append(
            {
                "scope": scope,
                "twfe_frequency": "daily",
                "n_stations_matched": int(len(st_sub)),
                "n_obs_matched_merra2": int(b_row["n_obs"]),
                "n_obs_matched_cds_era5": int(fit_alt["n_obs"]),
                "station_tau_pearson_r": r_p,
                "station_tau_spearman_rho": rho_s,
                "station_tau_mae_ug_m3": float(diff.abs().mean()),
                "station_tau_bias_ug_m3": float(diff.mean()),
                "mean_r2_y_merra2": float(st_sub["r2_weather_oof"].mean()),
                "mean_r2_y_cds_era5": float(st_sub["r2_y_cds_era5"].mean()),
                "donut_4_15km_did_merra2": float(b_row["did_est"]),
                "donut_4_15km_p_merra2": float(b_row["p_value"]),
                "donut_4_15km_did_cds_era5": float(fit_alt["params"]["treat_x_post"]),
                "donut_4_15km_p_cds_era5": float(fit_alt["pvalues"]["treat_x_post"]),
                "donut_abs_diff_ug_m3": float(abs(fit_alt["params"]["treat_x_post"] - float(b_row["did_est"]))),
                "raw_donut_4_15km_did_merra2": float(b_row_raw["did_est"]),
                "raw_donut_4_15km_p_merra2": float(b_row_raw["p_value"]),
                "raw_donut_4_15km_did_cds_era5": float(fit_alt_raw["params"]["treat_x_post"]),
                "raw_donut_4_15km_p_cds_era5": float(fit_alt_raw["pvalues"]["treat_x_post"]),
                "raw_donut_abs_diff_ug_m3": float(
                    abs(fit_alt_raw["params"]["treat_x_post"] - float(b_row_raw["did_est"]))
                ),
            }
        )

    out_df = pd.DataFrame(out_rows)
    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUTPUT_TABLES_DIR / "cds_era5_vs_merra2_invariance.csv", index=False)
    print(f"[robustness/weather] Saved optional direct CDS ERA5 vs. MERRA-2 invariance ({len(out_df)} rows).", flush=True)
    return out_df


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Optional legacy DfT check and direct Copernicus CDS ERA5 vs. MERRA-2 invariance."
    )
    parser.add_argument(
        "--include-legacy-dft",
        action="store_true",
        help="Also run legacy 3-wave DfT function (superseded by src.traffic_counts).",
    )
    parser.add_argument(
        "--cds-era5",
        action="store_true",
        help="Run optional direct Copernicus CDS ERA5 vs. primary MERRA-2 weather-backend invariance.",
    )
    args = parser.parse_args()

    if args.include_legacy_dft:
        dft_df = run_london_3wave_dft_traffic()
        print("\n=== LONDON 3-WAVE ULEZ + MAR 2021 LEZ DfT TRAFFIC SUMMARY (AUTOMATIC COUNTERS, FE-PPML) ===")
        sub = dft_df[
            (dft_df["slice"] == "automatic_counter_both_years")
            & (dft_df["vehicle_class"].isin(["cars_and_taxis", "lgv_vans", "hgv_3plus_axle", "hgv_2_rigid_axle"]))
        ]
        print(
            sub[
                [
                    "wave_comparison",
                    "target_ring",
                    "vehicle_class",
                    "n_links_target",
                    "n_links_control",
                    "did_exact_pct",
                    "p_did",
                ]
            ].to_string(index=False)
        )

    if args.cds_era5:
        w_df = run_weather_backend_invariance(use_cds_era5=True)
        print("\n=== DAILY WEATHER BACKEND INVARIANCE (DIRECT CDS ERA5 vs NASA POWER MERRA-2) ===")
        print(w_df.to_string(index=False))
    elif not args.include_legacy_dft:
        print(
            "[robustness] Primary 3-city panels already run on 100% Public Domain NASA POWER MERRA-2. "
            "Pass --cds-era5 (with CDS credentials) to run optional CDS ERA5 invariance."
        )


if __name__ == "__main__":
    main()
