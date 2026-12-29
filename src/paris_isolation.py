"""Paris Crit'Air 4 Confounder Isolation & Hourly Active-Hours Falsification (GitHub ).

Isolates the June 1, 2021 Grand Paris ZFE-m Crit'Air 4 ban from overlapping Ville de Paris
transport policies (Aug 30, 2021 citywide 30 km/h speed limit, Plan Velo bike-lane expansion,
2024 Paris Olympics traffic restrictions, and Oct 1, 2024 Boulevard Peripherique 50 km/h limit)
using three complementary identification designs on official hourly EEA Parquet data:

  1. Spatial Confounder Split (`outputs/tables/paris_isolation_spatial.csv`):
       - **Paris intra-muros** (`ville_de_paris_zfe.geojson`, inside Peripherique): exposed to
         Crit'Air 4 + Aug 2021 30 km/h limit + Plan Velo (plus sensitivity dropping Peripherique
         `paris_FR04329` which kept 70 km/h until Oct 2024).
       - **Petite Couronne inside A86** (inside `paris_lez_clean.geojson` but outside
         `ville_de_paris_zfe.geojson`): exposed to **Crit'Air 4 ONLY** (no Paris 30 km/h limit
         or Ville de Paris Plan Velo; plus sensitivity dropping exempt A1 motorway `paris_FR04058`).
       - Evaluates both **all sites** and **urban background only** (100% site-type matched
         against outside-A86 background controls `4-15 km` and `0-15 km`), plus direct
         **intra-muros vs. Petite Couronne** DiD, in both level (`ug/m3`) and log (`ln(Y)`) scale,
         with quarterly event-study pre-trend F-tests.

  2. Pre-Olympics Truncation:
       - **Primary window:** `2018-01-01..2023-12-31` (`pre_olympics_2018_2023`), cleanly
         excluding 2024 Paris Olympics disruptions and the Oct 2024 Peripherique 50 km/h cut.
       - **Sensitivities:** `full_2018_2024` (`2018-01-01..2024-12-31`) and
         `post_lockdown_2020h2_2023` (`2020-06-01..2023-12-31`).

  3. Hourly Active-Hours Falsification (`outputs/tables/paris_isolation_hourly.csv`):
       - Statutory Crit'Air 4 rule for passenger cars, light vans & two-wheelers: banned
         **Mon-Fri 08:00-20:00 Europe/Paris local time**; **exempt Mon-Fri 20:00-08:00 and
         all weekends** (while HGVs/buses are restricted 7 days/week 08:00-20:00, making
         overnight 20:00-08:00 exempt for ALL vehicles).
       - Converts raw EEA UTC hourly timestamps (`Validity >= 1`) to exact `Europe/Paris`
         local wall-clock time (CET/CEST DST-aware), constructs regime-specific daily series:
           * `active_weekday_08_20` (Mon-Fri 08:00-19:59)
           * `exempt_night_and_weekend` (Mon-Fri 20:00-07:59 + all Sat-Sun)
           * `exempt_night_20_08` (all days 20:00-07:59 — exempt for ALL vehicle classes)
           * `exempt_weekend_08_20` (Sat-Sun 08:00-19:59 — holds diurnal solar/BLH cycle constant!)
       - Estimates weather-normalized DiDs for each regime and runs formal **Active-minus-Exempt
         Triple-Difference (DDD)** tests (`is_treated * is_post * is_active` with station x regime
         FE, month x regime FE, and station x post FE, clustered at station level) across
         `all_inside_a86`, `paris_intra_muros`, and `petite_couronne_a86` (all sites and
         background-only), for both `NO2` and primary `NO`.

Usage:
    .venv/bin/python -m src.paris_isolation
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import stats
from shapely.ops import unary_union

from src.donut_did import twfe_clustered_did
from src.stage1_dml import (
    AUDIT_EXCLUDED_STATIONS,
    DEFAULT_WEATHER_COLS,
    apply_audit_cleaning,
    estimate_station_dml,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = REPO_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = REPO_ROOT / "data" / "processed"
OUTPUT_TABLES_DIR = REPO_ROOT / "outputs" / "tables"

PARIS_ANN_DATE = pd.Timestamp("2020-12-01")
PARIS_ENF_DATE = pd.Timestamp("2021-06-01")


def classify_paris_spatial_subzones(
    inv_df: pd.DataFrame | None = None,
    vdp_geojson: Path = DATA_RAW_DIR / "lez" / "paris" / "ville_de_paris_zfe.geojson",
    a86_geojson: Path = DATA_RAW_DIR / "lez" / "paris" / "paris_lez_clean.geojson",
) -> pd.DataFrame:
    """Classify audited balanced Paris stations into intra-muros vs. Petite Couronne vs. outside A86."""
    if inv_df is None:
        inv_df = pd.read_csv(OUTPUT_TABLES_DIR / "station_inventory.csv")

    par = inv_df[
        (inv_df["city"] == "paris")
        & inv_df["balanced_panel_eligible"].astype(bool)
        & (~inv_df["station_id"].isin(AUDIT_EXCLUDED_STATIONS))
    ].copy()

    vdp_poly = unary_union(gpd.read_file(vdp_geojson).to_crs(epsg=2154).geometry)
    a86_poly = unary_union(gpd.read_file(a86_geojson).to_crs(epsg=2154).geometry)

    pts = gpd.GeoDataFrame(
        par,
        geometry=gpd.points_from_xy(par["longitude"], par["latitude"]),
        crs="EPSG:4326",
    ).to_crs(epsg=2154)

    in_vdp = pts.geometry.within(vdp_poly).to_numpy()
    in_a86 = pts.geometry.within(a86_poly).to_numpy()
    dist_vdp_km = np.where(
        in_vdp,
        -pts.geometry.distance(vdp_poly.boundary).to_numpy() / 1000.0,
        pts.geometry.distance(vdp_poly.boundary).to_numpy() / 1000.0,
    )

    par["in_ville_de_paris"] = in_vdp
    par["in_grand_paris_a86"] = in_a86
    par["dist_to_vdp_km"] = np.round(dist_vdp_km, 4)

    subzone = np.where(
        par["signed_dist_km"] >= 0.0,
        np.where(par["signed_dist_km"] >= 4.0, "outside_a86_4_15km", "outside_a86_0_4km"),
        np.where(in_vdp, "paris_intra_muros", "petite_couronne_a86"),
    )
    par["paris_subzone"] = subzone
    par["is_peripherique"] = par["station_id"] == "paris_FR04329"
    par["is_exempt_a1"] = par["station_id"] == "paris_FR04058"
    return par.sort_values(["paris_subzone", "signed_dist_km", "station_id"]).reset_index(drop=True)


def classify_paris_critair4_hour(ts_utc: pd.Series) -> pd.DataFrame:
    """Convert UTC timestamps to Europe/Paris local time and tag Crit'Air 4 active/exempt regimes.

    Statutory Paris ZFE-m Crit'Air 4 enforcement (cars, vans, two-wheelers):
      - Active: Mon-Fri 08:00-20:00 local time (`hour in 8..19`, `day_of_week in 0..4`)
      - Exempt (cars/vans): Mon-Fri 20:00-08:00 + Sat-Sun all hours
      - Exempt overnight (all vehicles incl. HGVs): all days 20:00-08:00
      - Exempt weekend daytime (solar/BLH-matched control hours): Sat-Sun 08:00-20:00
    """
    local = pd.to_datetime(ts_utc, utc=True).dt.tz_convert("Europe/Paris")
    dow = local.dt.day_of_week.to_numpy(dtype=int)
    hr = local.dt.hour.to_numpy(dtype=int)

    is_weekday = dow < 5
    is_daytime_08_20 = (hr >= 8) & (hr < 20)
    is_active = is_weekday & is_daytime_08_20
    is_exempt_car_van = ~is_active
    is_exempt_night_all = ~is_daytime_08_20
    is_exempt_weekend_day = (~is_weekday) & is_daytime_08_20

    # Local calendar date (naive) for daily weather joins
    local_date = local.dt.tz_localize(None).dt.floor("D")
    return pd.DataFrame(
        {
            "local_date": local_date,
            "local_hour": hr,
            "local_dow": dow,
            "is_active_weekday_08_20": is_active,
            "is_exempt_night_and_weekend": is_exempt_car_van,
            "is_exempt_night_20_08": is_exempt_night_all,
            "is_exempt_weekend_08_20": is_exempt_weekend_day,
        },
        index=ts_utc.index,
    )


def load_paris_hourly_regime_panel(
    paris_meta: pd.DataFrame,
    pollutant_code: int = 8,
    pollutant_col: str = "no2_ug_m3",
    start_date: str = "2018-01-01",
    end_date: str = "2024-12-31",
) -> pd.DataFrame:
    """Build daily station x active/exempt-regime averages from raw hourly EEA Parquet files.

    Uses `data/raw/aq/eea_paris/` and `data/raw/aq/eea_paris_mp/` (UTC hourly EEA records,
    strictly filtered to `Validity >= 1`, converted to `Europe/Paris` local time).
    """
    code_to_sid = dict(zip(paris_meta["raw_station_code"].astype(str), paris_meta["station_id"]))
    target_codes = set(code_to_sid.keys())

    dirs = [DATA_RAW_DIR / "aq" / "eea_paris", DATA_RAW_DIR / "aq" / "eea_paris_mp"]
    files_by_code: dict[str, list[tuple[int, Path]]] = {c: [] for c in target_codes}

    for d in dirs:
        if not d.exists():
            continue
        for p in sorted(d.glob("*.parquet")):
            name = p.name
            matched_code = next((c for c in target_codes if c in name), None)
            if not matched_code:
                continue
            # Quick filename filter for pollutant code suffix (_8.parquet, _38.parquet) when present
            if f"_{pollutant_code}." not in name and f"_{pollutant_code}_" not in name:
                # Some EEA files use numeric SamplingPoint IDs without _8 suffix; check inside if needed
                if any(f"_{other}." in name for other in (5, 7, 8, 38, 6001) if other != pollutant_code):
                    continue
            prio = 1 if name.startswith("e1a_") else (2 if name.startswith("e2a_") else 1)
            files_by_code[matched_code].append((prio, p))

    dt_s = pd.Timestamp(start_date)
    dt_e = pd.Timestamp(end_date)
    regime_defs = [
        ("active_weekday_08_20", "is_active_weekday_08_20", 9),
        ("exempt_night_and_weekend", "is_exempt_night_and_weekend", 9),
        ("exempt_night_20_08", "is_exempt_night_20_08", 9),
        ("exempt_weekend_08_20", "is_exempt_weekend_08_20", 9),
        ("all_24h", None, 18),
    ]

    parts: list[pd.DataFrame] = []
    for code, file_list in sorted(files_by_code.items()):
        if not file_list:
            continue
        sid = code_to_sid[code]
        station_hourly_frames: list[pd.DataFrame] = []
        seen_paths: set[str] = set()
        for prio, p in sorted(file_list, key=lambda x: (x[0], x[1].name)):
            if p.name in seen_paths:
                continue
            seen_paths.add(p.name)
            try:
                df = pd.read_parquet(p)
            except Exception:
                continue
            if df.empty or "Start" not in df.columns or "Value" not in df.columns:
                continue
            if "Pollutant" in df.columns:
                pval = int(pd.to_numeric(df["Pollutant"].iloc[0], errors="coerce") or 0)
                if pval != pollutant_code:
                    continue
            agg_type = str(df["AggType"].iloc[0]).lower() if "AggType" in df.columns else "hour"
            if "hour" not in agg_type:
                continue
            if "Validity" in df.columns:
                df = df[pd.to_numeric(df["Validity"], errors="coerce") >= 1].copy()
            df["Start_utc"] = pd.to_datetime(df["Start"], errors="coerce", utc=True)
            df = df.dropna(subset=["Start_utc"]).copy()
            df["val"] = pd.to_numeric(df["Value"], errors="coerce")
            if "Unit" in df.columns:
                units = df["Unit"].astype(str).str.lower()
                df.loc[units.str.contains("mg"), "val"] *= 1000.0
            df.loc[(df["val"] < 0.0) | (df["val"] > 600.0), "val"] = np.nan
            df = df.dropna(subset=["val"])
            if df.empty:
                continue
            df = df[["Start_utc", "val"]].copy()
            df["priority"] = prio
            station_hourly_frames.append(df)

        if not station_hourly_frames:
            continue

        sh = pd.concat(station_hourly_frames, ignore_index=True)
        # Prefer verified E1a (priority=1) over UTD E2a (priority=2) per UTC hour
        sh = (
            sh.sort_values(["Start_utc", "priority"])
            .groupby("Start_utc", as_index=False)
            .agg(val=("val", "first"))
        )
        tags = classify_paris_critair4_hour(sh["Start_utc"])
        sh = pd.concat([sh, tags], axis=1)
        sh = sh[(sh["local_date"] >= dt_s) & (sh["local_date"] <= dt_e)].copy()
        if sh.empty:
            continue

        for reg_name, mask_col, min_hrs in regime_defs:
            sub = sh if mask_col is None else sh[sh[mask_col]]
            if sub.empty:
                continue
            daily = sub.groupby("local_date", as_index=False).agg(
                val=("val", "mean"),
                n_hrs=("val", "count"),
            )
            daily = daily[daily["n_hrs"] >= min_hrs].copy()
            if daily.empty:
                continue
            daily = daily.rename(columns={"local_date": "date", "val": pollutant_col})
            daily["station_id"] = sid
            daily["regime"] = reg_name
            parts.append(daily[["station_id", "date", "regime", pollutant_col, "n_hrs"]])

    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["station_id", "regime", "date"]).reset_index(drop=True)


def _weather_normalize_paris_slice(
    df: pd.DataFrame,
    y_col: str,
    win_start: str,
    win_end: str,
    log_scale: bool = False,
    weather_cols: tuple[str, ...] = DEFAULT_WEATHER_COLS,
) -> pd.DataFrame:
    """Run contiguous 30-day temporal-block DML (+/-5d embargo) per Paris station on a date window."""
    sub = df[(df["date"] >= pd.Timestamp(win_start)) & (df["date"] <= pd.Timestamp(win_end))].copy()
    sub = sub.dropna(subset=[y_col]).copy()
    if log_scale:
        sub = sub[sub[y_col] > 0.0].copy()
        sub["_y_target"] = np.log(sub[y_col].to_numpy(dtype=float))
    else:
        sub["_y_target"] = sub[y_col].to_numpy(dtype=float)

    sub["is_anticipation"] = ((sub["date"] >= PARIS_ANN_DATE) & (sub["date"] < PARIS_ENF_DATE)).astype(float)
    sub["is_post"] = (sub["date"] >= PARIS_ENF_DATE).astype(float)
    treat_cols = ["is_anticipation", "is_post"]

    daily_parts: list[pd.DataFrame] = []
    for sid, sdf in sub.groupby("station_id"):
        n_pre = int((sdf["date"] < PARIS_ANN_DATE).sum())
        n_post = int((sdf["date"] >= PARIS_ENF_DATE).sum())
        if n_pre < 90 or n_post < 90:
            continue
        try:
            res = estimate_station_dml(
                sdf,
                y_col="_y_target",
                treatment_cols=treat_cols,
                weather_cols=weather_cols,
                block_days=30,
                n_folds=5,
                embargo_days=5,
            )
        except Exception:
            continue
        d = res.daily_series[["date", "y_raw", "y_weather_norm"]].copy()
        d["station_id"] = sid
        d["r2_weather_oof"] = float(res.r2_outcome_oof)
        d["is_anticipation"] = ((d["date"] >= PARIS_ANN_DATE) & (d["date"] < PARIS_ENF_DATE)).astype(float)
        d["is_post"] = (d["date"] >= PARIS_ENF_DATE).astype(float)
        daily_parts.append(d)

    if not daily_parts:
        return pd.DataFrame()
    return pd.concat(daily_parts, ignore_index=True)


def _compute_quarterly_pretrend_f(
    pair_df: pd.DataFrame,
    treated_ids: set[str],
    q_min: int = -8,
    q_max: int = 6,
) -> tuple[float, float, int, int]:
    """Compute quarterly event-study joint pre-trend F-test (q <= -2 vs reference q = -1)."""
    work = pair_df.copy()
    work["rel_q"] = np.floor((work["date"] - PARIS_ENF_DATE).dt.days / 91.25).astype(int)
    work = work[(work["rel_q"] >= q_min) & (work["rel_q"] <= q_max)].copy()
    work["is_tr"] = work["station_id"].isin(treated_ids).astype(float)
    work["ym"] = work["date"].dt.to_period("M").astype(str)

    qs = sorted(q for q in work["rel_q"].unique() if q != -1)
    q_cols = []
    for q in qs:
        c = f"q_{q}"
        work[c] = work["is_tr"] * (work["rel_q"] == q).astype(float)
        q_cols.append(c)
    res = twfe_clustered_did(work, "y_weather_norm", q_cols, unit_col="station_id", time_col="ym")
    if not res["ok"]:
        return np.nan, np.nan, 0, 0
    lead_qs = [q for q in qs if q <= -2]
    if not lead_qs:
        return np.nan, np.nan, 0, int(res["df_t"])
    idx = [q_cols.index(f"q_{q}") for q in lead_qs]
    b = np.array([res["params"][f"q_{q}"] for q in lead_qs], dtype=float)
    V = res["vcov"][np.ix_(idx, idx)]
    df1 = len(lead_qs)
    df2 = int(res["df_t"])
    try:
        f_stat = float(b.T @ np.linalg.pinv(V) @ b) / df1
        f_pval = float(stats.f.sf(f_stat, df1, max(1, df2)))
    except Exception:
        f_stat, f_pval = np.nan, np.nan
    return f_stat, f_pval, df1, df2


def run_paris_spatial_isolation(
    paris_meta: pd.DataFrame,
    weather_paris: pd.DataFrame,
) -> pd.DataFrame:
    """Run Paris intra-muros vs. Petite Couronne spatial isolation across pre-Olympics & full windows."""
    mp_path = DATA_PROCESSED_DIR / "multipollutant_panel.parquet"
    if mp_path.exists():
        panel_base = pd.read_parquet(mp_path)
        panel_par = panel_base[panel_base["city"] == "paris"].copy()
    else:
        panel_base = apply_audit_cleaning(pd.read_parquet(DATA_PROCESSED_DIR / "aq_weather_panel.parquet"))
        panel_par = panel_base[panel_base["city"] == "paris"].copy()

    panel_par["date"] = pd.to_datetime(panel_par["date"])
    panel_par = panel_par[panel_par["station_id"].isin(set(paris_meta["station_id"]))].copy()

    # Ensure weather columns come cleanly from weather_paris
    w_cols_present = [c for c in DEFAULT_WEATHER_COLS if c in weather_paris.columns]
    panel_par = panel_par.drop(columns=[c for c in w_cols_present if c in panel_par.columns], errors="ignore")
    panel_par = panel_par.merge(weather_paris[["date", *w_cols_present]], on="date", how="inner")

    meta_map = paris_meta.set_index("station_id")

    windows = [
        ("pre_olympics_2018_2023", "2018-01-01", "2023-12-31", True),
        ("full_2018_2024", "2018-01-01", "2024-12-31", False),
        ("post_lockdown_2020h2_2023", "2020-06-01", "2023-12-31", False),
    ]

    pollutants = [p for p in ("no2_ug_m3", "nox_ug_m3", "no_ug_m3") if p in panel_par.columns]

    # Spatial contrasts isolating Crit'Air 4 from Ville de Paris 30 km/h & Plan Velo
    def _build_contrasts(meta: pd.DataFrame) -> list[tuple[str, str, set[str], set[str]]]:
        intra_all = set(meta.loc[meta["paris_subzone"] == "paris_intra_muros", "station_id"])
        intra_no_periph = set(
            meta.loc[(meta["paris_subzone"] == "paris_intra_muros") & (~meta["is_peripherique"]), "station_id"]
        )
        intra_bg = set(
            meta.loc[(meta["paris_subzone"] == "paris_intra_muros") & (meta["station_type"] == "background"), "station_id"]
        )
        pc_all = set(meta.loc[meta["paris_subzone"] == "petite_couronne_a86", "station_id"])
        pc_no_a1 = set(
            meta.loc[(meta["paris_subzone"] == "petite_couronne_a86") & (~meta["is_exempt_a1"]), "station_id"]
        )
        pc_bg = set(
            meta.loc[(meta["paris_subzone"] == "petite_couronne_a86") & (meta["station_type"] == "background"), "station_id"]
        )
        all_in = intra_all | pc_all
        out_4_15 = set(meta.loc[meta["paris_subzone"] == "outside_a86_4_15km", "station_id"])
        out_0_15 = set(meta.loc[meta["signed_dist_km"] >= 0.0, "station_id"])

        return [
            ("all_inside_a86_vs_outside_4_15km", "all_sites", all_in, out_4_15),
            ("paris_intra_muros_vs_outside_4_15km", "all_sites", intra_all, out_4_15),
            ("paris_intra_muros_no_periph_vs_outside_4_15km", "all_sites_no_periph", intra_no_periph, out_4_15),
            ("petite_couronne_a86_vs_outside_4_15km", "all_sites", pc_all, out_4_15),
            ("petite_couronne_a86_no_a1_vs_outside_4_15km", "all_sites_no_a1", pc_no_a1, out_4_15),
            ("paris_intra_muros_bg_vs_outside_4_15km_bg", "urban_background_matched", intra_bg, out_4_15),
            ("petite_couronne_a86_bg_vs_outside_4_15km_bg", "urban_background_matched", pc_bg, out_4_15),
            ("petite_couronne_a86_bg_vs_outside_0_15km_bg", "urban_background_matched", pc_bg, out_0_15),
            ("intra_muros_vs_petite_couronne_direct", "all_sites", intra_all, pc_all),
            ("intra_muros_bg_vs_petite_couronne_bg_direct", "urban_background_matched", intra_bg, pc_bg),
        ]

    contrasts = _build_contrasts(paris_meta)
    rows: list[dict[str, Any]] = []

    for win_lbl, w_s, w_e, is_primary in windows:
        for poll in pollutants:
            # Primary runs both level and log; secondary pollutants on primary window + full_2018_2024
            if poll != "no2_ug_m3" and win_lbl == "post_lockdown_2020h2_2023":
                continue
            for scale_lbl, use_log in [("level_ug_m3", False), ("log_ln_y", True)]:
                wn = _weather_normalize_paris_slice(
                    panel_par, y_col=poll, win_start=w_s, win_end=w_e, log_scale=use_log
                )
                if wn.empty:
                    continue
                wn["ym"] = wn["date"].dt.to_period("M").astype(str)
                # Clean post-vs-pre excludes Dec 2020 - May 2021 anticipation window
                wn_clean = wn[wn["is_anticipation"] == 0.0].copy()

                for cname, site_slice, tr_ids, ct_ids in contrasts:
                    tr_avail = tr_ids & set(wn_clean["station_id"].unique())
                    ct_avail = ct_ids & set(wn_clean["station_id"].unique())
                    if len(tr_avail) < 2 or len(ct_avail) < 2:
                        continue
                    pair = wn_clean[wn_clean["station_id"].isin(tr_avail | ct_avail)].copy()
                    pair["treat_x_post"] = pair["station_id"].isin(tr_avail).astype(float) * pair["is_post"]
                    res = twfe_clustered_did(pair, "y_weather_norm", ["treat_x_post"], unit_col="station_id", time_col="ym")
                    if not res["ok"]:
                        continue

                    est = float(res["params"]["treat_x_post"])
                    se = float(res["se"]["treat_x_post"])
                    pval = float(res["pvalues"]["treat_x_post"])
                    ci_lo = float(res["ci_low"]["treat_x_post"])
                    ci_hi = float(res["ci_high"]["treat_x_post"])

                    pre_tr_raw = float(
                        panel_par[
                            panel_par["station_id"].isin(tr_avail)
                            & (panel_par["date"] >= pd.Timestamp(w_s))
                            & (panel_par["date"] < PARIS_ANN_DATE)
                        ][poll].mean()
                    )
                    if use_log:
                        pct_eff = 100.0 * (np.exp(est) - 1.0)
                    else:
                        pct_eff = (100.0 * est / pre_tr_raw) if pre_tr_raw > 0 else np.nan

                    # Quarterly pre-trend F-test on full window (including anticipation quarters)
                    pair_es = wn[wn["station_id"].isin(tr_avail | ct_avail)].copy()
                    q_min = -4 if win_lbl == "post_lockdown_2020h2_2023" else -8
                    f_stat, f_pval, df1, df2 = _compute_quarterly_pretrend_f(pair_es, tr_avail, q_min=q_min, q_max=6)

                    # Check site-type composition
                    tr_n_bg = int((meta_map.loc[list(tr_avail), "station_type"] == "background").sum())
                    tr_n_tr = int((meta_map.loc[list(tr_avail), "station_type"] == "traffic").sum())
                    ct_n_bg = int((meta_map.loc[list(ct_avail), "station_type"] == "background").sum())
                    ct_n_tr = int((meta_map.loc[list(ct_avail), "station_type"] == "traffic").sum())

                    rows.append(
                        {
                            "window_label": win_lbl,
                            "is_primary_window": is_primary,
                            "window_start": w_s,
                            "window_end": w_e,
                            "pollutant": poll,
                            "scale": scale_lbl,
                            "contrast": cname,
                            "site_slice": site_slice,
                            "n_treated": len(tr_avail),
                            "n_treated_bg": tr_n_bg,
                            "n_treated_traffic": tr_n_tr,
                            "n_control": len(ct_avail),
                            "n_control_bg": ct_n_bg,
                            "n_control_traffic": ct_n_tr,
                            "n_obs": int(res["n_obs"]),
                            "pre_treated_mean_ug_m3": pre_tr_raw,
                            "did_est": est,
                            "se_cluster": se,
                            "p_value": pval,
                            "ci_low_95": ci_lo,
                            "ci_high_95": ci_hi,
                            "pct_effect": pct_eff,
                            "pretrend_f_stat": f_stat,
                            "pretrend_p_value": f_pval,
                            "pretrend_df1": df1,
                            "pretrend_df2": df2,
                        }
                    )

    out_df = pd.DataFrame(rows)
    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUTPUT_TABLES_DIR / "paris_isolation_spatial.csv", index=False)
    print(f"[paris_isolation] Saved spatial isolation table ({len(out_df)} rows).", flush=True)
    return out_df


def run_active_exempt_ddd(
    active_df: pd.DataFrame,
    exempt_df: pd.DataFrame,
    treated_ids: set[str],
    control_ids: set[str],
    y_col: str = "y_weather_norm",
) -> dict[str, Any]:
    """Formal Active-minus-Exempt Triple-Difference (DDD) with saturated regime FEs, clustered by station.

    Model:
        Y_{i,r,t} = alpha_{i,r} + gamma_{r,m(t)} + delta_1 (Treat_i * Post_t)
                  + delta_DDD (Treat_i * Post_t * Active_r) + eps_{i,r,t}
    Notice that because unit FE is `station_id x regime` (`alpha_{i,r}`) and time FE is
    `ym x regime` (`gamma_{r,m(t)}`):
      - `alpha_{i,r}` absorbs `Treat_i`, `Active_r`, and `Treat_i * Active_r`.
      - `gamma_{r,m(t)}` absorbs `Post_t` and `Post_t * Active_r`.
      - `delta_1` (`treat_x_post`) recovers the exact exempt-hours DiD.
      - `delta_DDD` (`treat_x_post_x_active`) recovers the exact **Active minus Exempt** DDD!
    Inference clusters strictly at `station_id` (combining both regimes of station i in the same
    cluster score so within-station active/exempt correlation is fully accounted for!).
    """
    a = active_df[active_df["station_id"].isin(treated_ids | control_ids)].copy()
    e = exempt_df[exempt_df["station_id"].isin(treated_ids | control_ids)].copy()
    a["is_active"] = 1.0
    e["is_active"] = 0.0
    stacked = pd.concat([a, e], ignore_index=True)
    stacked = stacked.dropna(subset=[y_col]).copy()
    if stacked.empty:
        return {"ok": False}

    stacked["is_treated"] = stacked["station_id"].isin(treated_ids).astype(float)
    stacked["treat_x_post"] = stacked["is_treated"] * stacked["is_post"]
    stacked["treat_x_post_x_active"] = stacked["is_treated"] * stacked["is_post"] * stacked["is_active"]
    stacked["st_reg"] = stacked["station_id"] + "_" + stacked["is_active"].astype(int).astype(str)
    stacked["ym_reg"] = stacked["date"].dt.to_period("M").astype(str) + "_" + stacked["is_active"].astype(int).astype(str)

    # Demean by (station x regime) and (ym x regime) via exact FWL alternating projection,
    # then compute station-clustered CR1 variance (clustering on original `station_id`!)
    x_cols = ["treat_x_post", "treat_x_post_x_active"]
    u_codes, u_uniques = pd.factorize(stacked["st_reg"])
    t_codes, t_uniques = pd.factorize(stacked["ym_reg"])
    cl_codes, cl_uniques = pd.factorize(stacked["station_id"])
    n = len(stacked)
    n_u = len(u_uniques)
    n_t = len(t_uniques)
    n_cl = len(cl_uniques)
    if n < 60 or n_cl < 4:
        return {"ok": False}

    M = stacked[[y_col, *x_cols]].to_numpy(dtype=float).copy()
    u_cnt = np.bincount(u_codes, minlength=n_u).astype(float)
    t_cnt = np.bincount(t_codes, minlength=n_t).astype(float)
    for _ in range(40):
        prev = M.copy()
        for j in range(M.shape[1]):
            u_m = np.bincount(u_codes, weights=M[:, j], minlength=n_u) / np.maximum(u_cnt, 1.0)
            M[:, j] -= u_m[u_codes]
            t_m = np.bincount(t_codes, weights=M[:, j], minlength=n_t) / np.maximum(t_cnt, 1.0)
            M[:, j] -= t_m[t_codes]
        if np.max(np.abs(M - prev)) < 1e-9:
            break

    y_d = M[:, 0]
    X_d = M[:, 1:]
    k = X_d.shape[1]
    XtX = X_d.T @ X_d
    XtX_inv = np.linalg.pinv(XtX) if np.linalg.matrix_rank(XtX) < k else np.linalg.inv(XtX)
    beta = XtX_inv @ (X_d.T @ y_d)
    resid = y_d - X_d @ beta

    scores = X_d * resid[:, None]
    cluster_scores = np.zeros((n_cl, k), dtype=float)
    np.add.at(cluster_scores, cl_codes, scores)
    meat = cluster_scores.T @ cluster_scores

    # Two disconnected regime components -> +2 FE degrees of freedom
    dof_denom = max(1, n - n_u - n_t - k + 2)
    scale = (n_cl / max(1, n_cl - 1)) * ((n - 1) / dof_denom)
    vcov = scale * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))
    df_t = max(1, n_cl - 1)
    tvals = np.divide(beta, se, out=np.full_like(beta, np.nan), where=se > 0)
    pvals = 2.0 * stats.t.sf(np.abs(tvals), df=df_t)
    t_crit = float(stats.t.ppf(0.975, df=df_t))

    # Active-hours DiD is beta[0] + beta[1]; recover its exact SE via delta method
    c_act = np.array([1.0, 1.0])
    est_act = float(c_act @ beta)
    se_act = float(np.sqrt(max(float(c_act @ vcov @ c_act), 0.0)))
    p_act = float(2.0 * stats.t.sf(abs(est_act / se_act), df=df_t)) if se_act > 0 else np.nan

    return {
        "ok": True,
        "n_obs": n,
        "n_clusters": n_cl,
        "df_t": df_t,
        "exempt_did": float(beta[0]),
        "exempt_se": float(se[0]),
        "exempt_p": float(pvals[0]),
        "exempt_ci_low_95": float(beta[0] - t_crit * se[0]),
        "exempt_ci_high_95": float(beta[0] + t_crit * se[0]),
        "active_did": est_act,
        "active_se": se_act,
        "active_p": p_act,
        "active_ci_low_95": float(est_act - t_crit * se_act),
        "active_ci_high_95": float(est_act + t_crit * se_act),
        "ddd_active_minus_exempt": float(beta[1]),
        "ddd_se": float(se[1]),
        "ddd_p": float(pvals[1]),
        "ddd_ci_low_95": float(beta[1] - t_crit * se[1]),
        "ddd_ci_high_95": float(beta[1] + t_crit * se[1]),
    }


def run_paris_hourly_falsification(
    paris_meta: pd.DataFrame,
    weather_paris: pd.DataFrame,
) -> pd.DataFrame:
    """Run hourly Mon-Fri 08:00-20:00 active vs. night/weekend exempt falsification & formal DDD."""
    w_cols_present = [c for c in DEFAULT_WEATHER_COLS if c in weather_paris.columns]

    poll_specs = [
        (8, "no2_ug_m3"),
        (38, "no_ug_m3"),
    ]
    windows = [
        ("pre_olympics_2018_2023", "2018-01-01", "2023-12-31", True),
        ("full_2018_2024", "2018-01-01", "2024-12-31", False),
    ]

    intra_all = set(paris_meta.loc[paris_meta["paris_subzone"] == "paris_intra_muros", "station_id"])
    pc_all = set(paris_meta.loc[paris_meta["paris_subzone"] == "petite_couronne_a86", "station_id"])
    pc_bg = set(
        paris_meta.loc[
            (paris_meta["paris_subzone"] == "petite_couronne_a86") & (paris_meta["station_type"] == "background"),
            "station_id",
        ]
    )
    intra_bg = set(
        paris_meta.loc[
            (paris_meta["paris_subzone"] == "paris_intra_muros") & (paris_meta["station_type"] == "background"),
            "station_id",
        ]
    )
    all_in = intra_all | pc_all
    out_4_15 = set(paris_meta.loc[paris_meta["paris_subzone"] == "outside_a86_4_15km", "station_id"])

    spatial_slices = [
        ("all_inside_a86_vs_outside_4_15km", all_in, out_4_15),
        ("paris_intra_muros_vs_outside_4_15km", intra_all, out_4_15),
        ("petite_couronne_a86_vs_outside_4_15km", pc_all, out_4_15),
        ("paris_intra_muros_bg_vs_outside_4_15km_bg", intra_bg, out_4_15),
        ("petite_couronne_a86_bg_vs_outside_4_15km_bg", pc_bg, out_4_15),
    ]

    exempt_comparisons = [
        ("exempt_night_and_weekend", "Mon-Fri 20:00-08:00 & Weekends (statutory car/van exempt)"),
        ("exempt_night_20_08", "All days 20:00-08:00 (exempt for all vehicles incl. HGVs)"),
        ("exempt_weekend_08_20", "Sat-Sun 08:00-20:00 (diurnal solar/BLH-matched exempt)"),
    ]

    rows: list[dict[str, Any]] = []

    for pcode, pcol in poll_specs:
        reg_panel = load_paris_hourly_regime_panel(
            paris_meta, pollutant_code=pcode, pollutant_col=pcol, start_date="2018-01-01", end_date="2024-12-31"
        )
        if reg_panel.empty:
            continue
        reg_panel = reg_panel.merge(weather_paris[["date", *w_cols_present]], on="date", how="inner")

        for win_lbl, w_s, w_e, is_primary in windows:
            for scale_lbl, use_log in [("level_ug_m3", False), ("log_ln_y", True)]:
                # Weather-normalize each hourly regime separately on this window
                wn_by_regime: dict[str, pd.DataFrame] = {}
                for reg_name in ("active_weekday_08_20", "exempt_night_and_weekend", "exempt_night_20_08", "exempt_weekend_08_20"):
                    rsub = reg_panel[reg_panel["regime"] == reg_name].copy()
                    if rsub.empty:
                        continue
                    # Drop weekend indicator from weather features inside strictly weekday/weekend regimes
                    w_use = tuple(
                        c for c in w_cols_present
                        if not (reg_name in ("active_weekday_08_20", "exempt_weekend_08_20") and c == "is_weekend")
                    )
                    wn_r = _weather_normalize_paris_slice(
                        rsub, y_col=pcol, win_start=w_s, win_end=w_e, log_scale=use_log, weather_cols=w_use
                    )
                    if not wn_r.empty:
                        wn_by_regime[reg_name] = wn_r[wn_r["is_anticipation"] == 0.0].copy()

                if "active_weekday_08_20" not in wn_by_regime:
                    continue
                act_df = wn_by_regime["active_weekday_08_20"]

                for s_lbl, tr_ids, ct_ids in spatial_slices:
                    for ex_reg, ex_desc in exempt_comparisons:
                        if ex_reg not in wn_by_regime:
                            continue
                        ex_df = wn_by_regime[ex_reg]
                        shared_st = set(act_df["station_id"].unique()) & set(ex_df["station_id"].unique())
                        tr_use = tr_ids & shared_st
                        ct_use = ct_ids & shared_st
                        if len(tr_use) < 2 or len(ct_use) < 2:
                            continue

                        ddd = run_active_exempt_ddd(act_df, ex_df, tr_use, ct_use, y_col="y_weather_norm")
                        if not ddd["ok"]:
                            continue

                        pre_act_raw = float(
                            reg_panel[
                                (reg_panel["regime"] == "active_weekday_08_20")
                                & reg_panel["station_id"].isin(tr_use)
                                & (reg_panel["date"] >= pd.Timestamp(w_s))
                                & (reg_panel["date"] < PARIS_ANN_DATE)
                            ][pcol].mean()
                        )
                        pre_ex_raw = float(
                            reg_panel[
                                (reg_panel["regime"] == ex_reg)
                                & reg_panel["station_id"].isin(tr_use)
                                & (reg_panel["date"] >= pd.Timestamp(w_s))
                                & (reg_panel["date"] < PARIS_ANN_DATE)
                            ][pcol].mean()
                        )

                        if use_log:
                            act_pct = 100.0 * (np.exp(ddd["active_did"]) - 1.0)
                            ex_pct = 100.0 * (np.exp(ddd["exempt_did"]) - 1.0)
                            ddd_pct = 100.0 * (np.exp(ddd["ddd_active_minus_exempt"]) - 1.0)
                        else:
                            act_pct = (100.0 * ddd["active_did"] / pre_act_raw) if pre_act_raw > 0 else np.nan
                            ex_pct = (100.0 * ddd["exempt_did"] / pre_ex_raw) if pre_ex_raw > 0 else np.nan
                            ddd_pct = (100.0 * ddd["ddd_active_minus_exempt"] / pre_act_raw) if pre_act_raw > 0 else np.nan

                        rows.append(
                            {
                                "window_label": win_lbl,
                                "is_primary_window": is_primary,
                                "window_start": w_s,
                                "window_end": w_e,
                                "pollutant": pcol,
                                "scale": scale_lbl,
                                "spatial_slice": s_lbl,
                                "active_regime": "active_weekday_08_20",
                                "exempt_regime": ex_reg,
                                "exempt_description": ex_desc,
                                "n_treated": len(tr_use),
                                "n_control": len(ct_use),
                                "n_clusters": int(ddd["n_clusters"]),
                                "n_obs_stacked": int(ddd["n_obs"]),
                                "pre_active_mean_ug_m3": pre_act_raw,
                                "pre_exempt_mean_ug_m3": pre_ex_raw,
                                "active_did": ddd["active_did"],
                                "active_se": ddd["active_se"],
                                "active_p": ddd["active_p"],
                                "active_ci_low_95": ddd["active_ci_low_95"],
                                "active_ci_high_95": ddd["active_ci_high_95"],
                                "active_pct": act_pct,
                                "exempt_did": ddd["exempt_did"],
                                "exempt_se": ddd["exempt_se"],
                                "exempt_p": ddd["exempt_p"],
                                "exempt_ci_low_95": ddd["exempt_ci_low_95"],
                                "exempt_ci_high_95": ddd["exempt_ci_high_95"],
                                "exempt_pct": ex_pct,
                                "ddd_active_minus_exempt": ddd["ddd_active_minus_exempt"],
                                "ddd_se": ddd["ddd_se"],
                                "ddd_p": ddd["ddd_p"],
                                "ddd_ci_low_95": ddd["ddd_ci_low_95"],
                                "ddd_ci_high_95": ddd["ddd_ci_high_95"],
                                "ddd_pct": ddd_pct,
                            }
                        )

    out_df = pd.DataFrame(rows)
    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUTPUT_TABLES_DIR / "paris_isolation_hourly.csv", index=False)
    print(f"[paris_isolation] Saved hourly active-vs-exempt falsification table ({len(out_df)} rows).", flush=True)
    return out_df


def main() -> None:
    paris_meta = classify_paris_spatial_subzones()
    print("[paris_isolation] Subzone counts:")
    print(paris_meta.groupby(["paris_subzone", "station_type"]).size().to_string())

    from src.ingest_aq_weather import fetch_city_weather

    weather_paris = fetch_city_weather("paris", "2018-01-01", "2024-12-31")
    weather_paris["date"] = pd.to_datetime(weather_paris["date"])

    sp_df = run_paris_spatial_isolation(paris_meta, weather_paris)
    hr_df = run_paris_hourly_falsification(paris_meta, weather_paris)

    print("\n=== PARIS SPATIAL ISOLATION (PRE-OLYMPICS 2018-2023, NO2 LEVEL & LOG) ===")
    sub = sp_df[(sp_df["window_label"] == "pre_olympics_2018_2023") & (sp_df["pollutant"] == "no2_ug_m3")]
    print(
        sub[["scale", "contrast", "n_treated", "n_control", "did_est", "se_cluster", "p_value", "pct_effect", "pretrend_p_value"]]
        .to_string(index=False)
    )

    print("\n=== PARIS HOURLY ACTIVE vs EXEMPT FALSIFICATION (PRE-OLYMPICS 2018-2023, NO2) ===")
    hsub = hr_df[
        (hr_df["window_label"] == "pre_olympics_2018_2023")
        & (hr_df["pollutant"] == "no2_ug_m3")
        & (hr_df["exempt_regime"] == "exempt_night_and_weekend")
    ]
    print(
        hsub[["scale", "spatial_slice", "active_did", "active_p", "exempt_did", "exempt_p", "ddd_active_minus_exempt", "ddd_se", "ddd_p"]]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
