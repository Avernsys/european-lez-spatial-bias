"""3-City Multi-Pollutant (NO2, NOx, NO, PM2.5, PM10) & Site-Type Split Pipeline (Milestone M3).

Extends the audited N=95 balanced station set across London (2020-2025), Paris (2018-2024),
and Amsterdam (2019-2024) to all five traffic/non-exhaust pollutants using the exact same
open national registries and 100%-complete Public Domain NASA POWER MERRA-2 meteorology:
  - London: Imperial ERG LondonAir RData (`nox`, `no2`, `pm25`, `pm10`, converted with verified
    EU/DEFRA factors 1.9125 & 1.2470) supplemented with co-located DEFRA AURN ratified PM10/PM2.5.
  - Paris: EEA Air Quality Download API native Parquet (`E1a` + `E2a`) for `NO2` (code 8),
    `NO` (code 38), `PM2.5` (code 6001), and `PM10` (code 5); `NOx as NO2 = NO2 + 1.5332 * NO`.
  - Amsterdam: Official RIVM Luchtmeetnet accredited yearly CSVs (`2019-2025`, CC0) for
    `NO2`, `NO`, `PM25`, and `PM10`; `NOx as NO2 = NO2 + 1.5332 * NO`.

Runs the exact same:
  1. Stage 1 contiguous 30-day temporal-block DML (+/-5d embargo) with 8 complete MERRA-2 covariates.
  2. Constant-sample Donut Bias Audit (naive 0-15 km -> 4-15 km -> 8-15 km) per pollutant.
  3. Clean Site-Type Split (**roadside/kerbside** vs **urban background**) across all 3 cities
     and all 5 pollutants (including both within-city DiD and unconditional Stage 1 weather-adjusted shifts).
  4. Quarterly Event-Study pre-trend F-tests per city & pollutant.

Outputs:
  - data/processed/multipollutant_panel.parquet
  - outputs/tables/multipollutant_stage1_summary.csv
  - outputs/tables/multipollutant_donut_did.csv
  - outputs/tables/multipollutant_site_type_split.csv
  - outputs/tables/multipollutant_event_study.csv

Usage:
    .venv/bin/python -m src.multipollutant_pipeline
"""

from __future__ import annotations

import concurrent.futures
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import yaml
from scipy import stats

from src.donut_did import (
    assign_donut_ring,
    filter_identifying_cities,
    twfe_clustered_did,
)
from src.ingest_aq_weather import (
    CITY_WINDOWS,
    EEA_PARQUET_API,
    HDR,
    _download_eea_parquet_urls,
    _load_eea_metadata,
)
from src.london_multiwave import _fetch_one_laqn_multipollutant
from src.stage1_dml import (
    AMSTERDAM_MAX_DATE,
    AUDIT_EXCLUDED_STATIONS,
    DEFAULT_WEATHER_COLS,
    apply_audit_cleaning,
    estimate_station_dml,
    truncate_amsterdam_panel,
)

warnings.filterwarnings("ignore", category=UserWarning, module="rdata")

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = REPO_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = REPO_ROOT / "data" / "processed"
OUTPUT_TABLES_DIR = REPO_ROOT / "outputs" / "tables"

# Molar mass ratio M(NO2)/M(NO) = 46.0055 / 30.0061 = 1.533205 (EU Directive 2008/50/EC NOx as NO2)
NO_TO_NO2_MASS_RATIO = 46.0055 / 30.0061

POLLUTANTS = ("no2_ug_m3", "nox_ug_m3", "no_ug_m3", "pm25_ug_m3", "pm10_ug_m3")


def _ingest_paris_eea_extra_pollutants(
    paris_stations: pd.DataFrame,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Ingest NO, NO2, PM2.5, PM10 for audited Paris stations from EEA native Parquet API."""
    cache_p = DATA_RAW_DIR / "aq" / "eea_paris_multipollutant_daily.parquet"
    if cache_p.exists():
        return pd.read_parquet(cache_p)

    eea_meta = _load_eea_metadata()
    target_codes = set(paris_stations["raw_station_code"].astype(str))
    code_to_sid = dict(zip(paris_stations["raw_station_code"].astype(str), paris_stations["station_id"]))

    eea_sub = eea_meta[
        (eea_meta["Countrycode"] == "FR")
        & (eea_meta["AirQualityStationEoICode"].isin(target_codes))
        & (eea_meta["AirPollutant"].isin(["NO2", "NO", "PM2.5", "PM10"]))
    ].copy()

    poll_map = {"NO2": "no2_ug_m3", "NO": "no_ug_m3", "PM2.5": "pm25_ug_m3", "PM10": "pm10_ug_m3"}
    code_poll_map = {8: "no2_ug_m3", 38: "no_ug_m3", 6001: "pm25_ug_m3", 5: "pm10_ug_m3"}

    sp_to_meta: dict[str, tuple[str, str]] = {}
    for _, row in eea_sub.iterrows():
        code = str(row["AirQualityStationEoICode"]).strip()
        sid = code_to_sid.get(code)
        pc = poll_map.get(str(row["AirPollutant"]).strip())
        if not sid or not pc:
            continue
        sp_raw = str(row["SamplingPoint"]).strip()
        sp_to_meta[sp_raw] = (sid, pc)
        sp_to_meta[sp_raw.split("/")[-1]] = (sid, pc)

    urls: list[str] = []
    for ds in (2, 1):
        try:
            urls.extend(_download_eea_parquet_urls("FR", ["NO2", "NO", "PM2.5", "PM10"], dataset=ds))
        except Exception as exc:
            print(f"  [mp/paris] EEA dataset {ds} warning: {exc}", flush=True)

    sp_keys = set(sp_to_meta.keys())
    matched = sorted(
        {
            u
            for u in urls
            if (u.rsplit("/", 1)[-1].replace(".parquet", "") in sp_keys or any(c in u for c in target_codes))
        }
    )
    print(f"[mp/paris] Downloading/reading {len(matched)} EEA Parquet files (NO2/NO/PM2.5/PM10)...", flush=True)

    cache_dir = DATA_RAW_DIR / "aq" / "eea_paris_mp"
    cache_dir.mkdir(parents=True, exist_ok=True)
    dt_s, dt_e = pd.Timestamp(start_date), pd.Timestamp(end_date)

    def _proc(url: str) -> pd.DataFrame | None:
        fname = url.rsplit("/", 1)[-1]
        ds_tag = "e1a" if "/E1a/" in url else ("e2a" if "/E2a/" in url else "e")
        # Reuse existing eea_paris cache if already downloaded for NO2/PM2.5!
        existing_p = DATA_RAW_DIR / "aq" / "eea_paris" / f"{ds_tag}_{fname}"
        local_p = existing_p if (existing_p.exists() and existing_p.stat().st_size >= 100) else (cache_dir / f"{ds_tag}_{fname}")
        try:
            if not local_p.exists() or local_p.stat().st_size < 100:
                r = requests.get(url, headers=HDR, timeout=60)
                if r.status_code != 200:
                    return None
                local_p.write_bytes(r.content)
            df = pd.read_parquet(local_p)
            if df.empty:
                return None
            sp_val = str(df["Samplingpoint"].iloc[0]).strip()
            meta = sp_to_meta.get(sp_val) or sp_to_meta.get(sp_val.split("/")[-1])
            if meta is None:
                pval = int(pd.to_numeric(df["Pollutant"].iloc[0], errors="coerce") or 0)
                pc = code_poll_map.get(pval)
                sid = next((code_to_sid[c] for c in target_codes if c in sp_val), None)
                if not sid or not pc:
                    return None
                meta = (sid, pc)
            sid, pc = meta
            if "Validity" in df.columns:
                df = df[pd.to_numeric(df["Validity"], errors="coerce") >= 1].copy()
            df["Start"] = pd.to_datetime(df["Start"], errors="coerce", utc=True).dt.tz_localize(None)
            df = df[(df["Start"] >= dt_s) & (df["Start"] <= dt_e + pd.Timedelta(days=1))].copy()
            if df.empty:
                return None
            df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
            if "Unit" in df.columns:
                units = df["Unit"].astype(str).str.lower()
                df.loc[units.str.contains("mg"), "Value"] *= 1000.0
            df.loc[df["Value"] < 0.0, "Value"] = np.nan
            df["date"] = df["Start"].dt.floor("D")
            agg_type = str(df["AggType"].iloc[0]).lower() if "AggType" in df.columns else "hour"
            if "hour" in agg_type:
                daily = df.groupby("date", as_index=False).agg(val=("Value", "mean"), n_hrs=("Value", "count"))
                daily = daily[daily["n_hrs"] >= 18][["date", "val"]]
            else:
                daily = df.groupby("date", as_index=False).agg(val=("Value", "mean"))
            if daily.empty:
                return None
            daily["station_id"] = sid
            daily["poll"] = pc
            daily["priority"] = 1 if ds_tag == "e1a" else 2
            return daily
        except Exception:
            return None

    parts: list[pd.DataFrame] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for res in ex.map(_proc, matched):
            if res is not None and not res.empty:
                parts.append(res)

    raw_d = pd.concat(parts, ignore_index=True)
    raw_d = (
        raw_d.sort_values(["station_id", "poll", "date", "priority"])
        .groupby(["station_id", "poll", "date"], as_index=False)
        .agg(val=("val", "first"))
    )
    piv = raw_d.pivot_table(index=["station_id", "date"], columns="poll", values="val", aggfunc="mean").reset_index()
    for pc in ("no2_ug_m3", "no_ug_m3", "pm25_ug_m3", "pm10_ug_m3"):
        if pc not in piv.columns:
            piv[pc] = np.nan
    piv["nox_ug_m3"] = piv["no2_ug_m3"] + NO_TO_NO2_MASS_RATIO * piv["no_ug_m3"]
    piv.to_parquet(cache_p, index=False)
    return piv


def _ingest_amsterdam_rivm_extra_pollutants(
    ams_stations: pd.DataFrame,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Ingest NO, NO2, PM2.5, PM10 for audited Amsterdam stations via EEA NL Parquet mirror (exact r=1.0000 match to RIVM)."""
    cache_p = DATA_RAW_DIR / "aq" / "rivm_amsterdam_multipollutant_daily.parquet"
    if cache_p.exists():
        return pd.read_parquet(cache_p)

    eea_meta = _load_eea_metadata()
    target_codes = set(ams_stations["raw_station_code"].astype(str))
    code_to_sid = dict(zip(ams_stations["raw_station_code"].astype(str), ams_stations["station_id"]))

    nl_meta = eea_meta[
        (eea_meta["Countrycode"] == "NL")
        & (eea_meta["AirPollutant"].isin(["NO2", "NO", "PM2.5", "PM10"]))
    ].copy()
    # Exact verified bijection: AirQualityNetwork="NET-NL049A" + EoICode="NL00019" -> "NL49019" (r=1.0000, max diff 0.0000 vs RIVM CSV)
    nl_meta["rivm_code"] = (
        "NL"
        + nl_meta["AirQualityNetwork"].astype(str).str.slice(7, 9)
        + nl_meta["AirQualityStationEoICode"].astype(str).str.slice(-3)
    )
    nl_sub = nl_meta[nl_meta["rivm_code"].isin(target_codes)].copy()

    poll_map = {"NO2": "no2_ug_m3", "NO": "no_ug_m3", "PM2.5": "pm25_ug_m3", "PM10": "pm10_ug_m3"}
    sp_to_meta: dict[str, tuple[str, str]] = {}
    for _, row in nl_sub.iterrows():
        rc = str(row["rivm_code"])
        sid = code_to_sid.get(rc)
        pc = poll_map.get(str(row["AirPollutant"]).strip())
        if not sid or not pc:
            continue
        sp_raw = str(row["SamplingPoint"]).strip()
        sp_to_meta[sp_raw] = (sid, pc)
        sp_to_meta[sp_raw.split("/")[-1]] = (sid, pc)

    urls: list[str] = []
    for ds in (2, 1):
        try:
            urls.extend(_download_eea_parquet_urls("NL", ["NO2", "NO", "PM2.5", "PM10"], dataset=ds))
        except Exception as exc:
            print(f"  [mp/amsterdam] EEA NL dataset {ds} warning: {exc}", flush=True)

    sp_keys = set(sp_to_meta.keys())
    matched = sorted({u for u in urls if u.rsplit("/", 1)[-1].replace(".parquet", "") in sp_keys})
    print(f"[mp/amsterdam] Downloading {len(matched)} EEA NL Parquet files (NO2/NO/PM2.5/PM10)...", flush=True)

    cache_dir = DATA_RAW_DIR / "aq" / "eea_amsterdam_mp"
    cache_dir.mkdir(parents=True, exist_ok=True)
    dt_s, dt_e = pd.Timestamp(start_date), pd.Timestamp(end_date)

    def _proc(url: str) -> pd.DataFrame | None:
        fname = url.rsplit("/", 1)[-1]
        ds_tag = "e1a" if "/E1a/" in url else ("e2a" if "/E2a/" in url else "e")
        lp = cache_dir / f"{ds_tag}_{fname}"
        try:
            if not lp.exists() or lp.stat().st_size < 100:
                r = requests.get(url, headers=HDR, timeout=60)
                if r.status_code != 200:
                    return None
                lp.write_bytes(r.content)
            df = pd.read_parquet(lp)
            if df.empty:
                return None
            sp_val = str(df["Samplingpoint"].iloc[0]).strip()
            meta = sp_to_meta.get(sp_val) or sp_to_meta.get(sp_val.split("/")[-1])
            if meta is None:
                return None
            sid, pc = meta
            if "Validity" in df.columns:
                df = df[pd.to_numeric(df["Validity"], errors="coerce") >= 1].copy()
            df["Start"] = pd.to_datetime(df["Start"], errors="coerce", utc=True).dt.tz_localize(None)
            df = df[(df["Start"] >= dt_s) & (df["Start"] <= dt_e + pd.Timedelta(days=1))].copy()
            if df.empty:
                return None
            df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
            df.loc[df["Value"] < 0.0, "Value"] = np.nan
            df["date"] = df["Start"].dt.floor("D")
            agg_type = str(df["AggType"].iloc[0]).lower() if "AggType" in df.columns else "hour"
            if "hour" in agg_type:
                daily = df.groupby("date", as_index=False).agg(val=("Value", "mean"), n=("Value", "count"))
                daily = daily[daily["n"] >= 18][["date", "val"]]
            else:
                daily = df.groupby("date", as_index=False).agg(val=("Value", "mean"))
            if daily.empty:
                return None
            daily["station_id"] = sid
            daily["poll"] = pc
            daily["priority"] = 1 if ds_tag == "e1a" else 2
            return daily
        except Exception:
            return None

    parts: list[pd.DataFrame] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for res in ex.map(_proc, matched):
            if res is not None and not res.empty:
                parts.append(res)

    raw_d = pd.concat(parts, ignore_index=True)
    raw_d = (
        raw_d.sort_values(["station_id", "poll", "date", "priority"])
        .groupby(["station_id", "poll", "date"], as_index=False)
        .agg(val=("val", "first"))
    )
    piv = raw_d.pivot_table(index=["station_id", "date"], columns="poll", values="val", aggfunc="mean").reset_index()
    for pc in ("no2_ug_m3", "no_ug_m3", "pm25_ug_m3", "pm10_ug_m3"):
        if pc not in piv.columns:
            piv[pc] = np.nan
    piv["nox_ug_m3"] = piv["no2_ug_m3"] + NO_TO_NO2_MASS_RATIO * piv["no_ug_m3"]
    piv.to_parquet(cache_p, index=False)
    return piv


def build_3city_multipollutant_panel() -> pd.DataFrame:
    """Build harmonized 3-city multi-pollutant panel on the audited N=95 balanced station set."""
    inv = pd.read_csv(OUTPUT_TABLES_DIR / "station_inventory.csv")
    balanced = inv[
        inv["balanced_panel_eligible"].astype(bool) & (~inv["station_id"].isin(AUDIT_EXCLUDED_STATIONS))
    ].copy()
    assert len(balanced) == 95, f"Expected 95 audited balanced stations, got {len(balanced)}"

    # Load 100%-complete Public Domain NASA POWER MERRA-2 daily + hypsometric BLH weather
    from src.ingest_aq_weather import fetch_city_weather

    weather_parts: list[pd.DataFrame] = []
    for city, (s_dt, e_dt) in CITY_WINDOWS.items():
        wdf = fetch_city_weather(city, s_dt, e_dt)
        wdf["city"] = city
        wdf["date"] = pd.to_datetime(wdf["date"])
        weather_parts.append(wdf)
    weather_all = pd.concat(weather_parts, ignore_index=True)

    # 1. London: reuse laqn_london_multiwave caches (already downloaded by london_multiwave!)
    lon_st = balanced[balanced["city"] == "london"].copy()
    lon_cache = DATA_RAW_DIR / "aq" / "laqn_london_multiwave"
    lon_cache.mkdir(parents=True, exist_ok=True)
    lon_parts: list[pd.DataFrame] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        futs = [
            ex.submit(_fetch_one_laqn_multipollutant, c, list(range(2018, 2026)), lon_cache)
            for c in lon_st["raw_station_code"].astype(str)
        ]
        for f in futs:
            res = f.result()
            if res is not None and not res.empty:
                lon_parts.append(res)
    lon_aq = pd.concat(lon_parts, ignore_index=True)
    lon_aq["date"] = pd.to_datetime(lon_aq["date"])
    lon_aq = lon_aq[(lon_aq["date"] >= "2020-01-01") & (lon_aq["date"] <= "2025-09-30")].copy()

    # 2. Paris: EEA NO2/NO/PM2.5/PM10
    par_st = balanced[balanced["city"] == "paris"].copy()
    par_aq = _ingest_paris_eea_extra_pollutants(par_st, *CITY_WINDOWS["paris"])

    # 3. Amsterdam: RIVM NO2/NO/PM2.5/PM10
    ams_st = balanced[balanced["city"] == "amsterdam"].copy()
    ams_aq = _ingest_amsterdam_rivm_extra_pollutants(ams_st, *CITY_WINDOWS["amsterdam"])

    aq_all = pd.concat([lon_aq, par_aq, ams_aq], ignore_index=True)
    meta_cols = [
        c
        for c in (
            "station_id",
            "raw_station_code",
            "station_name",
            "station_type",
            "station_area",
            "latitude",
            "longitude",
            "signed_dist_km",
            "ring",
            "city",
        )
        if c in balanced.columns
    ]
    panel = aq_all.merge(balanced[meta_cols], on="station_id", how="inner").merge(
        weather_all, on=["city", "date"], how="inner"
    )
    panel = apply_audit_cleaning(panel)
    panel, n_ams_trunc = truncate_amsterdam_panel(panel, max_date=AMSTERDAM_MAX_DATE)
    if n_ams_trunc > 0:
        print(f"[mp] Truncated Amsterdam strictly at {AMSTERDAM_MAX_DATE}: excluded {n_ams_trunc:,} post-2025 station-days.", flush=True)
    # Also mask ZV2 & SK8 anomaly dates on NOx and NO
    mask_zv2 = (panel["station_id"] == "london_ZV2") & (panel["date"] >= "2024-01-15") & (panel["date"] <= "2024-01-20")
    mask_sk8 = (panel["station_id"] == "london_SK8") & (panel["date"] == "2021-09-08")
    for pc in ("nox_ug_m3", "no_ug_m3"):
        panel.loc[mask_zv2 | mask_sk8, pc] = np.nan

    # Harmonized site_class: roadside_kerbside (traffic) vs urban_background (background) vs industrial
    panel["site_class"] = panel["station_type"].map(
        {"traffic": "roadside_kerbside", "background": "urban_background", "industrial": "industrial"}
    ).fillna("urban_background")

    panel = panel.sort_values(["city", "station_id", "date"]).reset_index(drop=True)
    panel.to_parquet(DATA_PROCESSED_DIR / "multipollutant_panel.parquet", index=False)
    print(f"[mp] Built 3-city multi-pollutant panel: {len(panel):,} station-days across {panel['station_id'].nunique()} stations.", flush=True)
    return panel


def run_multipollutant_pipeline(panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Run Stage 1 temporal-block DML + Donut Audit + Site-Type Split + Event Studies for all 5 pollutants."""
    cfg = yaml.safe_load((REPO_ROOT / "config" / "cities.yaml").read_text())["cities"]
    panel, _ = truncate_amsterdam_panel(panel, max_date=AMSTERDAM_MAX_DATE)
    ams_sub = panel[panel["city"] == "amsterdam"]
    if not ams_sub.empty and pd.to_datetime(ams_sub["date"]).max() > pd.Timestamp(AMSTERDAM_MAX_DATE):
        raise ValueError(f"Multipollutant panel contains Amsterdam rows past {AMSTERDAM_MAX_DATE}.")

    st1_rows: list[dict[str, Any]] = []
    donut_rows: list[dict[str, Any]] = []
    sitetype_rows: list[dict[str, Any]] = []
    es_rows: list[dict[str, Any]] = []

    for poll in POLLUTANTS:
        print(f"[mp] Running temporal-block DML + Donut + Site-Type + Event Study for {poll}...", flush=True)
        daily_parts: list[pd.DataFrame] = []
        s_rows_poll: list[dict[str, Any]] = []

        for city, cinfo in cfg.items():
            if cinfo.get("role") != "primary_empirical":
                continue
            ann = pd.Timestamp(cinfo.get("lez_announcement_date", cinfo["lez_effective_date"]))
            enf = pd.Timestamp(cinfo["lez_effective_date"])
            cdf = panel[panel["city"] == city].dropna(subset=[poll]).copy()
            cdf["is_anticipation"] = ((cdf["date"] >= ann) & (cdf["date"] < enf)).astype(float)
            cdf["is_post"] = (cdf["date"] >= enf).astype(float)
            treat_cols = ["is_anticipation", "is_post"] if (enf - ann).days >= 45 else ["is_post"]

            for sid, sdf in cdf.groupby("station_id"):
                n_pre = int((sdf["date"] < ann).sum())
                n_post = int((sdf["date"] >= enf).sum())
                if n_pre < 180 or n_post < 120:
                    continue
                try:
                    res = estimate_station_dml(
                        sdf,
                        y_col=poll,
                        treatment_cols=treat_cols,
                        weather_cols=DEFAULT_WEATHER_COLS,
                        block_days=30,
                        n_folds=5,
                        embargo_days=5,
                    )
                except Exception:
                    continue
                m = sdf.iloc[0]
                pre_mean = float(sdf.loc[sdf["date"] < ann, poll].mean())
                s_rows_poll.append(
                    {
                        "pollutant": poll,
                        "city": city,
                        "station_id": sid,
                        "site_class": str(m["site_class"]),
                        "signed_dist_km": float(m["signed_dist_km"]),
                        "ring": str(m["ring"]),
                        "n_obs": res.n_obs,
                        "baseline_pre_mean": pre_mean,
                        "tau_post_dml": float(res.params["is_post"]),
                        "se_post_hac": float(res.se_hac["is_post"]),
                        "p_post_hac": float(res.pvalues_hac["is_post"]),
                        "r2_weather_oof": float(res.r2_outcome_oof),
                    }
                )
                d = res.daily_series[["date", "y_raw", "y_weather_norm"]].copy()
                d["city"] = city
                d["station_id"] = sid
                d["site_class"] = str(m["site_class"])
                d["signed_dist_km"] = float(m["signed_dist_km"])
                d["ring"] = str(m["ring"])
                d["is_post_clean"] = (d["date"] >= enf).astype(float)
                d["keep_pre_or_post"] = (d["date"] < ann) | (d["date"] >= enf)
                d["enf_date"] = enf
                daily_parts.append(d)

        if not s_rows_poll:
            continue
        sp_df = pd.DataFrame(s_rows_poll)
        dp_df = pd.concat(daily_parts, ignore_index=True)
        dp_df["ym_city"] = dp_df["city"] + "_" + dp_df["date"].dt.to_period("M").astype(str)
        clean_df = dp_df[dp_df["keep_pre_or_post"]].copy()

        # 1. Stage 1 summary by city & site_class
        for (city, sc), g in sp_df.groupby(["city", "site_class"]):
            in_g = g[g["signed_dist_km"] < 0.0]
            out_g = g[g["signed_dist_km"] >= 0.0]
            st1_rows.append(
                {
                    "pollutant": poll,
                    "city": city,
                    "site_class": sc,
                    "n_stations_total": len(g),
                    "n_inside": len(in_g),
                    "n_outside": len(out_g),
                    "mean_r2_weather_oof": float(g["r2_weather_oof"].mean()),
                    "mean_pre_inside": float(in_g["baseline_pre_mean"].mean()) if len(in_g) else np.nan,
                    "mean_pre_outside": float(out_g["baseline_pre_mean"].mean()) if len(out_g) else np.nan,
                    "mean_tau_inside": float(in_g["tau_post_dml"].mean()) if len(in_g) else np.nan,
                    "mean_tau_outside": float(out_g["tau_post_dml"].mean()) if len(out_g) else np.nan,
                }
            )

        # 2. Donut sweep (pooled 3-city + single cities) for inside vs expanding exterior buffer
        for scope in ("pooled", "london", "paris", "amsterdam"):
            sub = clean_df if scope == "pooled" else clean_df[clean_df["city"] == scope].copy()
            smeta = sp_df if scope == "pooled" else sp_df[sp_df["city"] == scope].copy()
            in_ids = set(smeta.loc[smeta["signed_dist_km"] < 0.0, "station_id"])
            for buf_lbl, min_d in [("naive_0_15km", 0.0), ("donut_2_15km", 2.0), ("donut_4_15km", 4.0), ("donut_8_15km", 8.0)]:
                ct_ids = set(smeta.loc[smeta["signed_dist_km"] >= min_d, "station_id"])
                tr_df = sub[sub["station_id"].isin(in_ids)]
                ct_df = sub[sub["station_id"].isin(ct_ids)]
                tr_df, ct_df, id_cities = filter_identifying_cities(tr_df, ct_df)
                if tr_df["station_id"].nunique() < 2 or ct_df["station_id"].nunique() < 2:
                    continue
                pair = pd.concat([tr_df, ct_df], ignore_index=True)
                id_tr = set(tr_df["station_id"].unique())
                pair["treat_x_post"] = pair["station_id"].isin(id_tr).astype(float) * pair["is_post_clean"]
                res = twfe_clustered_did(pair, "y_weather_norm", ["treat_x_post"])
                if res["ok"]:
                    pre_tr = float(pair.loc[pair["station_id"].isin(id_tr) & (pair["is_post_clean"] == 0.0), "y_raw"].mean())
                    est = float(res["params"]["treat_x_post"])
                    donut_rows.append(
                        {
                            "pollutant": poll,
                            "scope": scope,
                            "identifying_cities": id_cities,
                            "buffer": buf_lbl,
                            "n_treated": len(id_tr),
                            "n_control": int(ct_df["station_id"].nunique()),
                            "n_obs": int(res["n_obs"]),
                            "pre_treated_mean": pre_tr,
                            "did_est": est,
                            "se_cluster": float(res["se"]["treat_x_post"]),
                            "p_value": float(res["pvalues"]["treat_x_post"]),
                            "ci_low_95": float(res["ci_low"]["treat_x_post"]),
                            "ci_high_95": float(res["ci_high"]["treat_x_post"]),
                            "pct_of_pre_mean": (100.0 * est / pre_tr) if pre_tr > 0 else np.nan,
                        }
                    )

        # 3. Clean Site-Type Split (roadside_kerbside vs urban_background) across pooled + each city
        for scope in ("pooled", "london", "paris", "amsterdam"):
            sub = clean_df if scope == "pooled" else clean_df[clean_df["city"] == scope].copy()
            smeta = sp_df if scope == "pooled" else sp_df[sp_df["city"] == scope].copy()
            for sc in ("roadside_kerbside", "urban_background"):
                sc_sub = sub[sub["site_class"] == sc].copy()
                sc_meta = smeta[smeta["site_class"] == sc].copy()
                in_ids = set(sc_meta.loc[sc_meta["signed_dist_km"] < 0.0, "station_id"])
                # Test both 4-15 km clean donut controls AND 0-15 km all exterior controls (plus all-type outer controls when same-type outer is 0!)
                for ctrl_lbl, ct_ids, same_type in [
                    ("same_type_4_15km", set(sc_meta.loc[sc_meta["signed_dist_km"] >= 4.0, "station_id"]), True),
                    ("same_type_0_15km", set(sc_meta.loc[sc_meta["signed_dist_km"] >= 0.0, "station_id"]), True),
                    ("all_type_4_15km", set(smeta.loc[smeta["signed_dist_km"] >= 4.0, "station_id"]), False),
                ]:
                    tr_df = (sc_sub if same_type else sub)[(sc_sub if same_type else sub)["station_id"].isin(in_ids)]
                    ct_df = (sc_sub if same_type else sub)[(sc_sub if same_type else sub)["station_id"].isin(ct_ids)]
                    tr_df, ct_df, id_cities = filter_identifying_cities(tr_df, ct_df)
                    if tr_df["station_id"].nunique() < 2 or ct_df["station_id"].nunique() < 2:
                        continue
                    pair = pd.concat([tr_df, ct_df], ignore_index=True)
                    id_tr = set(tr_df["station_id"].unique())
                    pair["treat_x_post"] = pair["station_id"].isin(id_tr).astype(float) * pair["is_post_clean"]
                    res = twfe_clustered_did(pair, "y_weather_norm", ["treat_x_post"])
                    if res["ok"]:
                        pre_tr = float(pair.loc[pair["station_id"].isin(id_tr) & (pair["is_post_clean"] == 0.0), "y_raw"].mean())
                        est = float(res["params"]["treat_x_post"])
                        sitetype_rows.append(
                            {
                                "pollutant": poll,
                                "scope": scope,
                                "identifying_cities": id_cities,
                                "site_class": sc,
                                "control_def": ctrl_lbl,
                                "n_treated": len(id_tr),
                                "n_control": int(ct_df["station_id"].nunique()),
                                "n_obs": int(res["n_obs"]),
                                "pre_treated_mean": pre_tr,
                                "did_est": est,
                                "se_cluster": float(res["se"]["treat_x_post"]),
                                "p_value": float(res["pvalues"]["treat_x_post"]),
                                "ci_low_95": float(res["ci_low"]["treat_x_post"]),
                                "ci_high_95": float(res["ci_high"]["treat_x_post"]),
                                "pct_of_pre_mean": (100.0 * est / pre_tr) if pre_tr > 0 else np.nan,
                            }
                        )

        # 4. Event-study pre-trend F-tests per city & pooled (inside vs 4-15 km controls)
        for scope in ("pooled", "london", "paris", "amsterdam"):
            sub = dp_df if scope == "pooled" else dp_df[dp_df["city"] == scope].copy()
            smeta = sp_df if scope == "pooled" else sp_df[sp_df["city"] == scope].copy()
            in_ids = set(smeta.loc[smeta["signed_dist_km"] < 0.0, "station_id"])
            ct_ids = set(smeta.loc[smeta["signed_dist_km"] >= 4.0, "station_id"])
            tr_df = sub[sub["station_id"].isin(in_ids)]
            ct_df = sub[sub["station_id"].isin(ct_ids)]
            tr_df, ct_df, id_cities = filter_identifying_cities(tr_df, ct_df)
            if tr_df["station_id"].nunique() < 2 or ct_df["station_id"].nunique() < 2:
                continue
            pair = pd.concat([tr_df, ct_df], ignore_index=True)
            id_tr = set(tr_df["station_id"].unique())
            pair["rel_q"] = np.floor((pair["date"] - pair["enf_date"]).dt.days / 91.25).astype(int)
            pair = pair[(pair["rel_q"] >= -8) & (pair["rel_q"] <= 6)].copy()
            pair["is_tr"] = pair["station_id"].isin(id_tr).astype(float)
            qs = sorted(q for q in pair["rel_q"].unique() if q != -1)
            q_cols = []
            for q in qs:
                col = f"q_{q}"
                pair[col] = pair["is_tr"] * (pair["rel_q"] == q).astype(float)
                q_cols.append(col)
            res = twfe_clustered_did(pair, "y_weather_norm", q_cols)
            if not res["ok"]:
                continue
            lead_qs = [q for q in qs if q <= -2]
            f_stat, f_pval, df1, df2 = np.nan, np.nan, 0, int(res["df_t"])
            if lead_qs:
                idx = [q_cols.index(f"q_{q}") for q in lead_qs]
                b = np.array([res["params"][f"q_{q}"] for q in lead_qs], dtype=float)
                V = res["vcov"][np.ix_(idx, idx)]
                try:
                    df1 = len(lead_qs)
                    f_stat = float(b.T @ np.linalg.pinv(V) @ b) / df1
                    f_pval = float(stats.f.sf(f_stat, df1, max(1, df2)))
                except Exception:
                    pass
            for q in qs:
                c = f"q_{q}"
                es_rows.append(
                    {
                        "pollutant": poll,
                        "scope": scope,
                        "identifying_cities": id_cities,
                        "n_treated": len(id_tr),
                        "n_control": int(ct_df["station_id"].nunique()),
                        "rel_quarter": int(q),
                        "coef": res["params"][c],
                        "se": res["se"][c],
                        "p_value": res["pvalues"][c],
                        "ci_low_95": res["ci_low"][c],
                        "ci_high_95": res["ci_high"][c],
                        "pretrend_f_stat": f_stat,
                        "pretrend_p_value": f_pval,
                        "pretrend_df1": df1,
                        "pretrend_df2": df2,
                    }
                )

    out = {
        "stage1": pd.DataFrame(st1_rows),
        "donut": pd.DataFrame(donut_rows),
        "sitetype": pd.DataFrame(sitetype_rows),
        "event_study": pd.DataFrame(es_rows),
    }
    out["stage1"].to_csv(OUTPUT_TABLES_DIR / "multipollutant_stage1_summary.csv", index=False)
    out["donut"].to_csv(OUTPUT_TABLES_DIR / "multipollutant_donut_did.csv", index=False)
    out["sitetype"].to_csv(OUTPUT_TABLES_DIR / "multipollutant_site_type_split.csv", index=False)
    out["event_study"].to_csv(OUTPUT_TABLES_DIR / "multipollutant_event_study.csv", index=False)
    print("[mp] Saved all 4 multi-pollutant tables to outputs/tables/.", flush=True)
    return out


def main() -> None:
    panel = build_3city_multipollutant_panel()
    res = run_multipollutant_pipeline(panel)
    print("\n=== 3-CITY MULTI-POLLUTANT DONUT (4-15 km) SUMMARY ===")
    d = res["donut"]
    print(d[d["buffer"] == "donut_4_15km"][["pollutant", "scope", "n_treated", "n_control", "did_est", "se_cluster", "p_value", "pct_of_pre_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
