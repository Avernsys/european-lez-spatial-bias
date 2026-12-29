"""Temporal Panel Extension (2016-2017 Backfill & 2025-2026 Forward Extension).

Extends the Avernsys/lez-circuity-spillovers panels backward to 2016-01-01 and forward
through 2025-12-31 (100% ratified full calendar year across LAQN/AURN/RIVM/EEA E1a) and
2026-11-30 (provisional/UTD extension via LAQN/AURN 2026, RIVM Actueel-jaar, EEA E2a,
and NASA POWER MERRA-2 daily meteorology).

Deliverables:
  1. Backfilled & forward-extended daily panels (2016-01-01..2026-11-30) with explicit
     `data_status` (`ratified` vs `provisional`) and `is_ratified` flags:
       - `outputs/tables/temporal_extension_coverage_2016_2026.csv`
  2. London Wave 1 Announcement (`2017-02` T-Charge / `2017-11` ULEZ confirmation) +
     Launch (`2019-04-08`) phased DiD, pre-announcement pre-trend audit (`2016-01..2017-01`),
     and cross-city SDID capturing the full 2016-2020 compliance trajectory (`39% -> 61% -> 77%`):
       - `outputs/tables/wave1_anticipation_2016_2020.csv`
       - `outputs/tables/wave1_anticipation_event_study_2016_2020.csv`
  3. Amsterdam January 1, 2025 Zero-Emission Zone (ZES) within-city DiD & pan-EU SDID
     (`NO2`, `NO`, `NOx`, `PM10`, `O3`, `Ox`) contrasted directly against the 2022 Euro 6+ HGV null,
     strictly excluding 2025 Dutch ZES municipalities from donors and separating ratified (2025)
     vs provisional (2025-2026) windows:
       - `outputs/tables/amsterdam_zes_2025_2026.csv`
  4. London Wave 3 2025-2026 dynamic post-launch AQ effects (Year 1 / Year 2 / Year 3,
     Calendar 2024 / 2025 ratified / 2026 provisional) reconciled quantitatively against
     2025 DfT automatic-counter traffic declines (`cars -5.74%`, `LGVs -7.55%`, `3+ axle -9.51%`):
       - `outputs/tables/london_w3_lag_2025_2026.csv`
  5. Paris 2025-2026 extension & Crit'Air 3 zero-fine weak-enforcement contrast:
       - `outputs/tables/paris_2025_2026_extension.csv`

Usage:
    OMP_NUM_THREADS=4 nice -n 10 .venv/bin/python -m src.panel_temporal_extension
"""

from __future__ import annotations

import argparse
import concurrent.futures
import warnings
from pathlib import Path
from typing import Any, Sequence

import geopandas as gpd
import numpy as np
import pandas as pd
import rdata
import requests
from shapely.geometry import Point

from src.donut_did import (
    compute_two_sided_mde,
    run_dynamic_horizon_did,
    run_phased_announcement_did,
    twfe_clustered_did,
)
from src.donor_cities_sdid import (
    AURN_RDATA_URL,
    FR_DONOR_CITIES,
    NL_DONOR_CITIES,
    NL_URBAN_EXCLUDED_CITIES,
    PRIMARY_INFERENCE_METHOD,
    UK_DONOR_CITIES,
    _aggregate_site_type_matched_city_monthly,
    _apply_nl_true_eea_classification,
    _attach_no2_nox_ratio,
    _build_balanced_matrix,
    _expected_months,
    _resolve_primary_fp_ci,
    _weather_normalize_station_monthly,
)
from src.donor_pool_eu import (
    EU_NON_LEZ_DONOR_CITIES,
    NL_ROTTERDAM_RING_CITIES,
    NL_ZES_2025_PREP_CITIES,
    UK_DEFRA_CAP_FLAGGED_CITIES,
    WESTERN_NORTHERN_EU_COUNTRIES,
    _fetch_eea_city_urls,
    classify_eea_site_class,
)
from src.ingest_aq_weather import (
    HDR,
    PROVISIONAL_CUTOFF_DATE,
    RATIFIED_CUTOFF_DATE,
    _download_eea_parquet_urls,
    _load_eea_metadata,
    _load_nl_station_coords,
    classify_eea_verification,
    ingest_amsterdam_rivm_extended,
)
from src.london_multiwave import (
    NO2_PPB_TO_UG_M3,
    NO_PPB_TO_UG_M3,
    O3_PPB_TO_UG_M3,
    conley_taber_small_control_did,
    ingest_london_extended_2016_2026,
    webb_wild_cluster_bootstrap_did,
)
from src.sdid_inference import (
    compute_stage12_block_bootstrap,
    estimate_sdid_point,
    run_sdid_inference,
)
from src.stage1_dml import (
    AUDIT_EXCLUDED_STATIONS,
    DEFAULT_WEATHER_COLS,
    apply_audit_cleaning,
    estimate_station_dml,
)
from src.weather_power import fetch_nasa_power_daily

warnings.filterwarnings("ignore", category=UserWarning, module="rdata")

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = REPO_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = REPO_ROOT / "data" / "processed"
OUTPUT_TABLES_DIR = REPO_ROOT / "outputs" / "tables"

NO_TO_NO2_MASS_RATIO = 46.0055 / 30.0061

BACKFILL_START = "2016-01-01"
EXTENDED_END = PROVISIONAL_CUTOFF_DATE  # 2026-11-30 (11 complete months of 2026 + complete NASA POWER)

# Dutch cities launching/enacting Zero-Emission Zones (ZES) in 2025-2026 — strictly excluded from
# 2025-2026 Amsterdam ZES control pools to guarantee zero policy contamination!
NL_ZES_2025_EXCLUDED_CITIES: frozenset[str] = (
    NL_ZES_2025_PREP_CITIES | frozenset({"nl_enschede", "nl_dordrecht"})
)

# London LAEI / DEFRA NAEI urban road-transport NOx emission shares (approximate 2022 Outer/Greater London road mix)
# Used ONLY for transparent back-of-the-envelope reconciliation of 2025 DfT traffic declines against AQ SDID.
LONDON_ROAD_NOX_SHARES: dict[str, float] = {
    "cars_and_taxis": 0.42,   # Passenger cars & taxis (~42% of London road NOx)
    "lgv_vans": 0.28,         # Light Goods Vehicles (diesel-heavy ~28% of road NOx)
    "hgv_3plus_axle": 0.14,   # Articulated / 3+ axle HGVs (~14% of road NOx; rigid 2-axle ~6%, buses ~10%)
}
URBAN_NOX_TO_NO2_ELASTICITY_ROADSIDE = 0.72
URBAN_NOX_TO_NO2_ELASTICITY_ALLSITES = 0.60


def attach_molar_ox_and_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Attach exact molar photochemistry (`ox_ppb = NO2_ppb + O3_ppb`) and `no2_nox_ratio`."""
    out = df.copy()
    if "no2_ug_m3" in out.columns:
        out["no2_ppb"] = pd.to_numeric(out["no2_ug_m3"], errors="coerce") / NO2_PPB_TO_UG_M3
    if "no_ug_m3" in out.columns:
        out["no_ppb"] = pd.to_numeric(out["no_ug_m3"], errors="coerce") / NO_PPB_TO_UG_M3
    if "o3_ug_m3" in out.columns:
        out["o3_ppb"] = pd.to_numeric(out["o3_ug_m3"], errors="coerce") / O3_PPB_TO_UG_M3
    if "no2_ppb" in out.columns and "o3_ppb" in out.columns:
        out["ox_ppb"] = out["no2_ppb"] + out["o3_ppb"]
    else:
        out["ox_ppb"] = np.nan
    if "nox_ug_m3" not in out.columns and "no2_ug_m3" in out.columns and "no_ug_m3" in out.columns:
        out["nox_ug_m3"] = out["no2_ug_m3"] + NO_TO_NO2_MASS_RATIO * out["no_ug_m3"]
    return _attach_no2_nox_ratio(out)


# ---------------------------------------------------------------------------
# Part 1: Extended 2016-2026 Data Ingestion (Ratified vs Provisional)
# ---------------------------------------------------------------------------


def _aggregate_eea_parquet_with_status(
    lp: Path,
    dt_start: pd.Timestamp,
    dt_end: pd.Timestamp,
    url_is_e1a: bool,
    upper_bound: float = 1500.0,
) -> pd.DataFrame | None:
    """Read an EEA Parquet file, apply Validity>=1 & >=18h/day capture, and preserve Verification status."""
    try:
        df = pd.read_parquet(lp)
        if df.empty or "Start" not in df.columns or "Value" not in df.columns:
            return None
        if "Validity" in df.columns:
            df = df[pd.to_numeric(df["Validity"], errors="coerce") >= 1].copy()
        if df.empty:
            return None
        df["Start"] = pd.to_datetime(df["Start"], errors="coerce", utc=True).dt.tz_localize(None)
        df = df[(df["Start"] >= dt_start) & (df["Start"] <= dt_end + pd.Timedelta(days=1))].copy()
        if df.empty:
            return None
        df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
        if "Unit" in df.columns:
            units = df["Unit"].astype(str).str.lower()
            df.loc[units.str.contains("mg"), "Value"] *= 1000.0
        df.loc[(df["Value"] < 0.0) | (df["Value"] > upper_bound), "Value"] = np.nan
        df = df.dropna(subset=["Value"])
        if df.empty:
            return None

        default_status = "ratified" if url_is_e1a else "provisional"
        if "Verification" in df.columns:
            df["data_status"] = classify_eea_verification(df["Verification"], default_status=default_status)
        else:
            df["data_status"] = default_status
        df["prio"] = np.where(df["data_status"] == "ratified", 1, 2)
        df["date"] = df["Start"].dt.floor("D")

        agg_type = str(df["AggType"].iloc[0]).lower() if "AggType" in df.columns else "hour"
        if "hour" in agg_type:
            daily = df.groupby("date", as_index=False).agg(
                val=("Value", "mean"),
                n=("Value", "count"),
                prio=("prio", "min"),
            )
            daily = daily[daily["n"] >= 18][["date", "val", "prio"]]
        else:
            daily = df.groupby("date", as_index=False).agg(
                val=("Value", "mean"),
                prio=("prio", "min"),
            )
        if daily.empty:
            return None
        daily["data_status"] = np.where(daily["prio"] == 1, "ratified", "provisional")
        daily["Samplingpoint"] = str(df["Samplingpoint"].iloc[0]).strip() if "Samplingpoint" in df.columns else ""
        pval_raw = pd.to_numeric(df["Pollutant"].iloc[0], errors="coerce") if "Pollutant" in df.columns else np.nan
        daily["Pollutant_code"] = int(pval_raw) if pd.notna(pval_raw) else -1
        return daily
    except Exception:
        return None


def ingest_uk_donors_extended(
    start_date: str = BACKFILL_START,
    end_date: str = EXTENDED_END,
    ratified_cutoff: str = RATIFIED_CUTOFF_DATE,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Ingest extended 2016-2026 UK DEFRA AURN donors (NO2, NOx, NO, O3, Ox, PM2.5, PM10 + NASA POWER)."""
    cache_p = DATA_RAW_DIR / "aq" / "donors_uk_ext_2016_2026.parquet"
    if cache_p.exists() and not force_refresh:
        return attach_molar_ox_and_ratios(pd.read_parquet(cache_p))

    meta_r = requests.get("https://uk-air.defra.gov.uk/openair/R_data/AURN_metadata.RData", headers=HDR, timeout=30)
    meta_df = next(iter(rdata.conversion.convert(rdata.parser.parse_data(meta_r.content)).values()))
    code_type = (
        meta_df.drop_duplicates("site_id").set_index("site_id")["location_type"].astype(str).to_dict()
    )

    years = list(range(pd.Timestamp(start_date).year, pd.Timestamp(end_date).year + 1))
    site_cache = DATA_RAW_DIR / "aq" / "donors_uk_aurn_ext_2016_2026"
    site_cache.mkdir(parents=True, exist_ok=True)
    all_codes = sorted({c for info in UK_DONOR_CITIES.values() for c in info["codes"]})

    def _fetch_site(code: str) -> pd.DataFrame | None:
        cp = site_cache / f"aurn_ext_{code}_{years[0]}_{years[-1]}.parquet"
        if cp.exists():
            return pd.read_parquet(cp)
        frames: list[pd.DataFrame] = []
        poll_defs = [
            ("NO2", "no2_ug_m3", 300.0),
            ("NOXasNO2", "nox_ug_m3", 1500.0),
            ("NO", "no_ug_m3", 1000.0),
            ("O3", "o3_ug_m3", 400.0),
            ("PM2.5", "pm25_ug_m3", 300.0),
            ("PM10", "pm10_ug_m3", 400.0),
        ]
        for yr in years:
            try:
                r = requests.get(AURN_RDATA_URL.format(code=code, year=yr), headers=HDR, timeout=25)
                if r.status_code != 200 or len(r.content) < 200:
                    continue
                conv = rdata.conversion.convert(rdata.parser.parse_data(r.content))
                if not conv:
                    continue
                df_h = next(iter(conv.values()))
                if not isinstance(df_h, pd.DataFrame) or "date" not in df_h.columns:
                    continue
                dt = pd.to_datetime(
                    pd.to_numeric(df_h["date"], errors="coerce"), unit="s", utc=True
                ).dt.tz_localize(None)
                tmp = pd.DataFrame({"date": dt.dt.floor("D")})
                for src, dst, hi in poll_defs:
                    if src in df_h.columns:
                        v = pd.to_numeric(df_h[src], errors="coerce")
                        tmp[dst] = v.where((v >= 0.0) & (v <= hi), np.nan)
                    else:
                        tmp[dst] = np.nan
                d_parts: list[pd.DataFrame] = []
                for _, dst, _ in poll_defs:
                    agg = tmp.groupby("date", as_index=False).agg(v=(dst, "mean"), n=(dst, "count"))
                    agg = agg[agg["n"] >= 18][["date", "v"]].rename(columns={"v": dst})
                    if not agg.empty:
                        d_parts.append(agg)
                if d_parts:
                    dy = d_parts[0]
                    for dp in d_parts[1:]:
                        dy = dy.merge(dp, on="date", how="outer")
                    frames.append(dy)
            except Exception:
                continue
        if not frames:
            return None
        out = pd.concat(frames, ignore_index=True).groupby("date", as_index=False).mean()
        out["raw_station_code"] = code
        out.to_parquet(cp, index=False)
        return out

    print(f"[ext/uk_donors] Fetching {years[0]}-{years[-1]} AURN RData for {len(all_codes)} UK donor sites...", flush=True)
    code_frames: dict[str, pd.DataFrame] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(_fetch_site, c): c for c in all_codes}
        for f, c in futs.items():
            res = f.result()
            if res is not None and not res.empty:
                code_frames[c] = res

    dt_rat = pd.Timestamp(ratified_cutoff)
    rows_parts: list[pd.DataFrame] = []
    for city_id, info in UK_DONOR_CITIES.items():
        wdf = fetch_nasa_power_daily(city_id, info["lat"], info["lon"], start_date, end_date)
        for c in info["codes"]:
            if c not in code_frames:
                continue
            df = code_frames[c].copy()
            df["date"] = pd.to_datetime(df["date"])
            df = df[(df["date"] >= start_date) & (df["date"] <= end_date)].copy()
            df["city"] = city_id
            df["city_label"] = info["label"]
            df["country"] = "GB"
            df["station_id"] = f"{city_id}_{c}"
            rt = code_type.get(c, "Urban Background").lower()
            if "industr" in rt:
                df["site_class"] = "industrial"
            elif "rural" in rt:
                df["site_class"] = "rural_background"
            elif "traffic" in rt:
                df["site_class"] = "roadside_kerbside"
            else:
                df["site_class"] = "urban_background"
            df["is_ratified"] = df["date"] <= dt_rat
            df["data_status"] = np.where(df["is_ratified"], "ratified", "provisional")
            df["data_source"] = "defra_aurn_rdata_ogl3"
            df = df.merge(wdf, on="date", how="inner")
            rows_parts.append(df)

    out = attach_molar_ox_and_ratios(pd.concat(rows_parts, ignore_index=True))
    out.to_parquet(cache_p, index=False)
    print(f"[ext/uk_donors] Cached {len(out):,} rows across {out['city'].nunique()} UK donor cities.", flush=True)
    return out


def ingest_fr_donors_extended(
    start_date: str = BACKFILL_START,
    end_date: str = EXTENDED_END,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Ingest extended 2016-2026 FR EEA donors (E1a ratified + E2a provisional; NO2, NO, NOx, O3, Ox, PM2.5, PM10)."""
    cache_p = DATA_RAW_DIR / "aq" / "donors_fr_ext_2016_2026.parquet"
    if cache_p.exists() and not force_refresh:
        return attach_molar_ox_and_ratios(pd.read_parquet(cache_p))

    eea_meta = _load_eea_metadata()
    code_to_city = {c: cid for cid, info in FR_DONOR_CITIES.items() for c in info["codes"]}
    target_codes = set(code_to_city.keys())

    poll_map = {"NO2": "no2_ug_m3", "NO": "no_ug_m3", "PM2.5": "pm25_ug_m3", "PM10": "pm10_ug_m3", "O3": "o3_ug_m3"}
    code_poll_map = {8: "no2_ug_m3", 38: "no_ug_m3", 6001: "pm25_ug_m3", 5: "pm10_ug_m3", 7: "o3_ug_m3"}

    eea_sub = eea_meta[
        (eea_meta["Countrycode"] == "FR")
        & (eea_meta["AirQualityStationEoICode"].isin(target_codes))
        & (eea_meta["AirPollutant"].isin(list(poll_map.keys())))
    ].copy()

    code_type: dict[str, str] = {}
    sp_to_meta: dict[str, tuple[str, str]] = {}
    for _, row in eea_sub.iterrows():
        c = str(row["AirQualityStationEoICode"]).strip()
        code_type[c] = classify_eea_site_class(row.get("AirQualityStationType"), row.get("AirQualityStationArea"))
        pc = poll_map.get(str(row["AirPollutant"]).strip())
        if not pc:
            continue
        sp = str(row["SamplingPoint"]).strip()
        sp_to_meta[sp] = (c, pc)
        sp_to_meta[sp.split("/")[-1]] = (c, pc)

    urls: list[str] = []
    for ds in (2, 1):
        try:
            urls.extend(_download_eea_parquet_urls("FR", list(poll_map.keys()), dataset=ds))
        except Exception as exc:
            print(f"  [ext/fr_donors] EEA ds={ds} warning: {exc}", flush=True)

    sp_keys = set(sp_to_meta.keys())
    matched = sorted(
        {
            u
            for u in urls
            if (u.rsplit("/", 1)[-1].replace(".parquet", "") in sp_keys or any(c in u for c in target_codes))
        }
    )
    pq_dir = DATA_RAW_DIR / "aq" / "donors_fr_eea_ext2026"
    pq_dir.mkdir(parents=True, exist_ok=True)
    dt_s, dt_e = pd.Timestamp(start_date), pd.Timestamp(end_date)
    print(f"[ext/fr_donors] Processing {len(matched)} EEA FR Parquet files (E1a+E2a, incl. O3)...", flush=True)

    def _proc(url: str) -> pd.DataFrame | None:
        fname = url.rsplit("/", 1)[-1]
        is_e1a = "e1a" in url.lower()
        ds_tag = "e1a" if is_e1a else "e2a"
        lp = pq_dir / f"{ds_tag}_{fname}"
        try:
            if not lp.exists() or lp.stat().st_size < 100:
                r = requests.get(url, headers=HDR, timeout=60)
                if r.status_code != 200 or len(r.content) < 100:
                    return None
                lp.write_bytes(r.content)
            daily = _aggregate_eea_parquet_with_status(lp, dt_s, dt_e, url_is_e1a=is_e1a)
            if daily is None:
                return None
            sp_val = str(daily["Samplingpoint"].iloc[0]).strip()
            meta = sp_to_meta.get(sp_val) or sp_to_meta.get(sp_val.split("/")[-1])
            if meta is None:
                pc = code_poll_map.get(int(daily["Pollutant_code"].iloc[0]))
                c = next((tc for tc in target_codes if tc in sp_val), None)
                if not c or not pc:
                    return None
                meta = (c, pc)
            c, pc = meta
            daily["raw_station_code"] = c
            daily["poll"] = pc
            return daily[["raw_station_code", "date", "poll", "val", "prio", "data_status"]]
        except Exception:
            return None

    parts: list[pd.DataFrame] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for res in ex.map(_proc, matched):
            if res is not None and not res.empty:
                parts.append(res)

    raw_d = pd.concat(parts, ignore_index=True)
    raw_d = (
        raw_d.sort_values(["raw_station_code", "poll", "date", "prio"])
        .groupby(["raw_station_code", "poll", "date"], as_index=False)
        .agg(val=("val", "first"), data_status=("data_status", "first"))
    )
    piv = raw_d.pivot_table(index=["raw_station_code", "date"], columns="poll", values="val", aggfunc="mean").reset_index()
    st_day = (
        raw_d.groupby(["raw_station_code", "date"], as_index=False)["data_status"]
        .agg(lambda s: "ratified" if (s == "ratified").all() else "provisional")
    )
    piv = piv.merge(st_day, on=["raw_station_code", "date"], how="left")
    for pc in ("no2_ug_m3", "no_ug_m3", "pm25_ug_m3", "pm10_ug_m3", "o3_ug_m3"):
        if pc not in piv.columns:
            piv[pc] = np.nan
    piv["nox_ug_m3"] = piv["no2_ug_m3"] + NO_TO_NO2_MASS_RATIO * piv["no_ug_m3"]
    piv["is_ratified"] = piv["data_status"] == "ratified"

    rows_parts: list[pd.DataFrame] = []
    for city_id, info in FR_DONOR_CITIES.items():
        wdf = fetch_nasa_power_daily(city_id, info["lat"], info["lon"], start_date, end_date)
        sub = piv[piv["raw_station_code"].isin(info["codes"])].copy()
        if sub.empty:
            continue
        sub["city"] = city_id
        sub["city_label"] = info["label"]
        sub["country"] = "FR"
        sub["station_id"] = city_id + "_" + sub["raw_station_code"].astype(str)
        sub["site_class"] = sub["raw_station_code"].map(code_type).fillna("urban_background")
        sub["data_source"] = "eea_parquet_e1a_e2a"
        sub = sub.merge(wdf, on="date", how="inner")
        rows_parts.append(sub)

    out = attach_molar_ox_and_ratios(pd.concat(rows_parts, ignore_index=True))
    out.to_parquet(cache_p, index=False)
    print(f"[ext/fr_donors] Cached {len(out):,} rows across {out['city'].nunique()} FR donor cities.", flush=True)
    return out


def ingest_nl_donors_extended(
    start_date: str = BACKFILL_START,
    end_date: str = EXTENDED_END,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Ingest extended 2016-2026 NL EEA/RIVM donors (E1a ratified + E2a provisional; NO2, NO, NOx, O3, Ox, PM)."""
    cache_p = DATA_RAW_DIR / "aq" / "donors_nl_ext_2016_2026.parquet"
    if cache_p.exists() and not force_refresh:
        df = pd.read_parquet(cache_p)
        df = _apply_nl_true_eea_classification(df)
        return attach_molar_ox_and_ratios(df)

    code_to_city = {c: cid for cid, info in NL_DONOR_CITIES.items() for c in info["codes"]}
    target_codes = set(code_to_city.keys())
    poll_map = {"NO2": "no2_ug_m3", "NO": "no_ug_m3", "PM2.5": "pm25_ug_m3", "PM10": "pm10_ug_m3", "O3": "o3_ug_m3"}

    eea_meta = _load_eea_metadata()
    nl_eea = eea_meta[
        (eea_meta["Countrycode"] == "NL")
        & (eea_meta["AirPollutant"].isin(list(poll_map.keys())))
    ].copy()
    nl_eea["rivm_code"] = (
        "NL"
        + nl_eea["AirQualityNetwork"].astype(str).str.slice(7, 9)
        + nl_eea["AirQualityStationEoICode"].astype(str).str.slice(-3)
    )
    nl_sub = nl_eea[nl_eea["rivm_code"].isin(target_codes)].copy()

    sp_to_meta: dict[str, tuple[str, str]] = {}
    for _, row in nl_sub.iterrows():
        rc = str(row["rivm_code"])
        pc = poll_map.get(str(row["AirPollutant"]).strip())
        if not pc:
            continue
        sp_raw = str(row["SamplingPoint"]).strip()
        sp_to_meta[sp_raw] = (rc, pc)
        sp_to_meta[sp_raw.split("/")[-1]] = (rc, pc)

    urls: list[str] = []
    for ds in (2, 1):
        try:
            urls.extend(_download_eea_parquet_urls("NL", list(poll_map.keys()), dataset=ds))
        except Exception as exc:
            print(f"  [ext/nl_donors] EEA ds={ds} warning: {exc}", flush=True)

    sp_keys = set(sp_to_meta.keys())
    matched = sorted({u for u in urls if u.rsplit("/", 1)[-1].replace(".parquet", "") in sp_keys})
    pq_dir = DATA_RAW_DIR / "aq" / "donors_nl_eea_ext2026"
    pq_dir.mkdir(parents=True, exist_ok=True)
    dt_s, dt_e = pd.Timestamp(start_date), pd.Timestamp(end_date)
    print(f"[ext/nl_donors] Processing {len(matched)} EEA NL Parquet files (E1a+E2a, incl. O3)...", flush=True)

    def _proc(url: str) -> pd.DataFrame | None:
        fname = url.rsplit("/", 1)[-1]
        is_e1a = "e1a" in url.lower()
        ds_tag = "e1a" if is_e1a else "e2a"
        lp = pq_dir / f"{ds_tag}_{fname}"
        try:
            if not lp.exists() or lp.stat().st_size < 100:
                r = requests.get(url, headers=HDR, timeout=60)
                if r.status_code != 200 or len(r.content) < 100:
                    return None
                lp.write_bytes(r.content)
            daily = _aggregate_eea_parquet_with_status(lp, dt_s, dt_e, url_is_e1a=is_e1a)
            if daily is None:
                return None
            sp_val = str(daily["Samplingpoint"].iloc[0]).strip()
            meta = sp_to_meta.get(sp_val) or sp_to_meta.get(sp_val.split("/")[-1])
            if meta is None:
                return None
            rc, pc = meta
            daily["raw_station_code"] = rc
            daily["poll"] = pc
            return daily[["raw_station_code", "date", "poll", "val", "prio", "data_status"]]
        except Exception:
            return None

    parts: list[pd.DataFrame] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for res in ex.map(_proc, matched):
            if res is not None and not res.empty:
                parts.append(res)

    raw_d = pd.concat(parts, ignore_index=True)
    raw_d = (
        raw_d.sort_values(["raw_station_code", "poll", "date", "prio"])
        .groupby(["raw_station_code", "poll", "date"], as_index=False)
        .agg(val=("val", "first"), data_status=("data_status", "first"))
    )
    piv = raw_d.pivot_table(index=["raw_station_code", "date"], columns="poll", values="val", aggfunc="mean").reset_index()
    st_day = (
        raw_d.groupby(["raw_station_code", "date"], as_index=False)["data_status"]
        .agg(lambda s: "ratified" if (s == "ratified").all() else "provisional")
    )
    piv = piv.merge(st_day, on=["raw_station_code", "date"], how="left")
    for pc in ("no2_ug_m3", "no_ug_m3", "pm25_ug_m3", "pm10_ug_m3", "o3_ug_m3"):
        if pc not in piv.columns:
            piv[pc] = np.nan
    piv["nox_ug_m3"] = piv["no2_ug_m3"] + NO_TO_NO2_MASS_RATIO * piv["no_ug_m3"]
    piv["is_ratified"] = piv["data_status"] == "ratified"

    rows_parts: list[pd.DataFrame] = []
    for city_id, info in NL_DONOR_CITIES.items():
        wdf = fetch_nasa_power_daily(city_id, info["lat"], info["lon"], start_date, end_date)
        sub = piv[piv["raw_station_code"].isin(info["codes"])].copy()
        if sub.empty:
            continue
        sub["city"] = city_id
        sub["city_label"] = info["label"]
        sub["country"] = "NL"
        sub["station_id"] = city_id + "_" + sub["raw_station_code"].astype(str)
        sub["data_source"] = "rivm_via_eea_parquet_e1a_e2a"
        sub = sub.merge(wdf, on="date", how="inner")
        rows_parts.append(sub)

    out = _apply_nl_true_eea_classification(pd.concat(rows_parts, ignore_index=True))
    out = attach_molar_ox_and_ratios(out)
    out.to_parquet(cache_p, index=False)
    print(f"[ext/nl_donors] Cached {len(out):,} rows across {out['city'].nunique()} NL donor cities.", flush=True)
    return out


def ingest_eu_donors_extended(
    start_date: str = BACKFILL_START,
    end_date: str = EXTENDED_END,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Ingest extended 2016-2026 pan-European EEA urban non-LEZ donors (NO2, NO, NOx, PM2.5, PM10, O3, Ox).

    Reuses the 939 already-cached `donors_eu_eea` E1a+E2a Parquet files (which span 2013..2026)
    and downloads O3 E1a+E2a Parquet files for all 38 EU donor cities so Amsterdam ZES O3/Ox
    pan-EU SDID uses the exact same 69-city EU donor architecture!
    """
    cache_p = DATA_RAW_DIR / "aq" / "donors_eu_ext_2016_2026.parquet"
    if cache_p.exists() and not force_refresh:
        return attach_molar_ox_and_ratios(pd.read_parquet(cache_p))

    eea_meta = _load_eea_metadata()
    target_countries = sorted({info["country"] for info in EU_NON_LEZ_DONOR_CITIES.values()})
    poll_map = {"NO2": "no2_ug_m3", "NO": "no_ug_m3", "PM2.5": "pm25_ug_m3", "PM10": "pm10_ug_m3", "O3": "o3_ug_m3"}
    code_poll_map = {8: "no2_ug_m3", 38: "no_ug_m3", 6001: "pm25_ug_m3", 5: "pm10_ug_m3", 7: "o3_ug_m3"}

    eea_sub = eea_meta[
        eea_meta["Countrycode"].isin(target_countries)
        & eea_meta["AirPollutant"].isin(list(poll_map.keys()))
    ].copy()

    sp_to_meta: dict[str, tuple[str, str, str, str, str]] = {}
    eoi_to_meta: dict[str, tuple[str, str, str, str]] = {}
    nat_to_meta: dict[tuple[str, str], tuple[str, str, str, str]] = {}

    for _, row in eea_sub.iterrows():
        cc = str(row.get("Countrycode", "")).strip()
        eoi = str(row.get("AirQualityStationEoICode", "")).strip()
        if not eoi or eoi == "nan":
            eoi = str(row.get("AirQualityStation", "")).strip()
        pc = poll_map.get(str(row["AirPollutant"]).strip())
        if not pc or not eoi:
            continue
        raw_t = str(row.get("AirQualityStationType", "")).strip().lower()
        raw_a = str(row.get("AirQualityStationArea", "")).strip().lower()
        sc = classify_eea_site_class(raw_t, raw_a)
        sp_raw = str(row["SamplingPoint"]).strip()
        meta_tup = (eoi, pc, sc, raw_t, raw_a)
        sp_to_meta[sp_raw] = meta_tup
        sp_to_meta[sp_raw.split("/")[-1]] = meta_tup
        st_tup = (eoi, sc, raw_t, raw_a)
        if eoi not in eoi_to_meta or sc in ("roadside_kerbside", "urban_background"):
            eoi_to_meta[eoi] = st_tup
            if cc == "IE" and eoi.startswith("IE0") and len(eoi) == 7:
                eoi_to_meta.setdefault("IE" + eoi[3:], st_tup)
            if cc == "CZ" and eoi.startswith("CZ0") and len(eoi) >= 6:
                eoi_to_meta.setdefault("CZ_" + eoi[3:], st_tup)
        nat = str(row.get("AirQualityStationNatCode", "")).strip()
        if nat and nat != "nan" and len(nat) >= 4:
            if (cc, nat) not in nat_to_meta or sc in ("roadside_kerbside", "urban_background"):
                nat_to_meta[(cc, nat)] = st_tup

    cc_eoi_keys: dict[str, list[str]] = {}
    for eoi_k in eoi_to_meta:
        cc_eoi_keys.setdefault(eoi_k[:2], []).append(eoi_k)
    cc_nat_keys: dict[str, list[str]] = {}
    for cc_k, nat_k in nat_to_meta:
        cc_nat_keys.setdefault(cc_k, []).append(nat_k)

    def _resolve_meta(sp_str: str, cc: str, poll_code_int: int | None) -> tuple[str, str, str, str, str] | None:
        m = sp_to_meta.get(sp_str) or sp_to_meta.get(sp_str.split("/")[-1])
        if m is not None:
            return m
        pc = code_poll_map.get(int(poll_code_int)) if (poll_code_int is not None and poll_code_int >= 0) else None
        if pc is None:
            sp_u = sp_str.upper()
            if "_NO2_" in sp_u or sp_u.endswith("_8") or "_00008_" in sp_u:
                pc = "no2_ug_m3"
            elif "_NO_" in sp_u or sp_u.endswith("_38") or "_00038_" in sp_u:
                pc = "no_ug_m3"
            elif "_PM10_" in sp_u or sp_u.endswith("_5") or "_00005_" in sp_u:
                pc = "pm10_ug_m3"
            elif "_PM25_" in sp_u or sp_u.endswith("_6001") or "_06001_" in sp_u:
                pc = "pm25_ug_m3"
            elif "_O3_" in sp_u or sp_u.endswith("_7") or "_00007_" in sp_u:
                pc = "o3_ug_m3"
        if pc is None:
            return None
        for ek in cc_eoi_keys.get(cc, ()):
            if ek in sp_str:
                eoi, sc, rt, ra = eoi_to_meta[ek]
                return (eoi, pc, sc, rt, ra)
        for nk in cc_nat_keys.get(cc, ()):
            if nk in sp_str:
                eoi, sc, rt, ra = nat_to_meta[(cc, nk)]
                return (eoi, pc, sc, rt, ra)
        return None

    # 1. Reuse all cached NO2/NO/PM10/PM2.5 files in `data/raw/aq/donors_eu_eea/`
    pq_dir_main = DATA_RAW_DIR / "aq" / "donors_eu_eea"
    cached_files = sorted(pq_dir_main.glob("*.parquet")) if pq_dir_main.exists() else []
    print(f"[ext/eu_donors] Re-aggregating {len(cached_files)} cached EU EEA files ({start_date}..{end_date})...", flush=True)

    # 2. Fetch O3 E1a+E2a URLs for all 38 EU cities into `data/raw/aq/donors_eu_o3/`
    pq_dir_o3 = DATA_RAW_DIR / "aq" / "donors_eu_o3"
    pq_dir_o3.mkdir(parents=True, exist_ok=True)
    o3_jobs: list[tuple[str, str]] = []
    if not list(pq_dir_o3.glob("*.parquet")):
        def _query_o3(item: tuple[str, dict[str, Any]]) -> tuple[str, list[str]]:
            cid, info = item
            urls: list[str] = []
            for ds in (2, 1):
                urls.extend(_fetch_eea_city_urls(info["country"], info["eea_city"], ["O3"], dataset=ds))
            return cid, sorted(set(urls))

        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            for cid, urls in ex.map(_query_o3, EU_NON_LEZ_DONOR_CITIES.items()):
                for u in urls:
                    stem = u.rsplit("/", 1)[-1].replace(".parquet", "")
                    m = sp_to_meta.get(stem)
                    if m is not None and m[2] not in ("roadside_kerbside", "urban_background"):
                        continue
                    o3_jobs.append((cid, u))
        print(f"[ext/eu_donors] Downloading {len(o3_jobs)} EU EEA O3 Parquet files (E1a+E2a)...", flush=True)

        def _dl_o3(job: tuple[str, str]) -> Path | None:
            cid, url = job
            fname = url.rsplit("/", 1)[-1]
            ds_tag = "e1a" if "e1a" in url.lower() else "e2a"
            lp = pq_dir_o3 / f"{cid}_{ds_tag}_{fname}"
            if lp.exists() and lp.stat().st_size >= 100:
                return lp
            try:
                r = requests.get(url, headers=HDR, timeout=60)
                if r.status_code == 200 and len(r.content) >= 100:
                    lp.write_bytes(r.content)
                    return lp
            except Exception:
                pass
            return None

        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            list(ex.map(_dl_o3, o3_jobs))

    all_local_files = cached_files + sorted(pq_dir_o3.glob("*.parquet"))
    dt_s, dt_e = pd.Timestamp(start_date), pd.Timestamp(end_date)

    # Identify city prefix from filename (`eu_<city>_<ds>_<fname>`)
    city_keys_sorted = sorted(EU_NON_LEZ_DONOR_CITIES.keys(), key=len, reverse=True)

    def _proc_local(lp: Path) -> pd.DataFrame | None:
        name = lp.name
        cid = next((k for k in city_keys_sorted if name.startswith(k + "_")), None)
        if cid is None:
            return None
        rest = name[len(cid) + 1 :]
        is_e1a = rest.startswith("e1a_")
        daily = _aggregate_eea_parquet_with_status(lp, dt_s, dt_e, url_is_e1a=is_e1a)
        if daily is None:
            return None
        sp_val = str(daily["Samplingpoint"].iloc[0]).strip()
        cc_city = EU_NON_LEZ_DONOR_CITIES[cid]["country"]
        pval_int = int(daily["Pollutant_code"].iloc[0])
        meta = _resolve_meta(sp_val, cc_city, pval_int)
        if meta is None:
            stem = rest.split("_", 1)[-1].replace(".parquet", "")
            meta = _resolve_meta(stem, cc_city, pval_int)
        if meta is None:
            return None
        eoi, pc, sc, raw_t, raw_a = meta
        if sc not in ("roadside_kerbside", "urban_background"):
            return None
        daily["city"] = cid
        daily["raw_station_code"] = eoi
        daily["poll"] = pc
        daily["site_class"] = sc
        daily["eea_station_type"] = raw_t
        daily["eea_station_area"] = raw_a
        return daily[["city", "raw_station_code", "date", "poll", "val", "prio", "data_status", "site_class", "eea_station_type", "eea_station_area"]]

    parts: list[pd.DataFrame] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for res in ex.map(_proc_local, all_local_files):
            if res is not None and not res.empty:
                parts.append(res)

    raw_d = pd.concat(parts, ignore_index=True)
    raw_d = (
        raw_d.sort_values(["city", "raw_station_code", "poll", "date", "prio"])
        .groupby(["city", "raw_station_code", "poll", "date"], as_index=False)
        .agg(
            val=("val", "first"),
            data_status=("data_status", "first"),
            site_class=("site_class", "first"),
            eea_station_type=("eea_station_type", "first"),
            eea_station_area=("eea_station_area", "first"),
        )
    )
    st_meta = (
        raw_d.groupby(["city", "raw_station_code"], as_index=False)
        .agg(
            site_class=("site_class", "first"),
            eea_station_type=("eea_station_type", "first"),
            eea_station_area=("eea_station_area", "first"),
        )
    )
    piv = raw_d.pivot_table(
        index=["city", "raw_station_code", "date"], columns="poll", values="val", aggfunc="mean"
    ).reset_index()
    st_day = (
        raw_d.groupby(["city", "raw_station_code", "date"], as_index=False)["data_status"]
        .agg(lambda s: "ratified" if (s == "ratified").all() else "provisional")
    )
    piv = piv.merge(st_day, on=["city", "raw_station_code", "date"], how="left")
    piv = piv.merge(st_meta, on=["city", "raw_station_code"], how="left")
    for pc in ("no2_ug_m3", "no_ug_m3", "pm25_ug_m3", "pm10_ug_m3", "o3_ug_m3"):
        if pc not in piv.columns:
            piv[pc] = np.nan
    piv["nox_ug_m3"] = piv["no2_ug_m3"] + NO_TO_NO2_MASS_RATIO * piv["no_ug_m3"]
    piv["is_ratified"] = piv["data_status"] == "ratified"

    # Fetch NASA POWER MERRA-2 2016-2026 daily weather per EU city in parallel
    active_cids = sorted(piv["city"].unique())
    print(f"[ext/eu_donors] Fetching NASA POWER MERRA-2 ({start_date}..{end_date}) for {len(active_cids)} EU cities...", flush=True)

    def _fetch_w(cid: str) -> tuple[str, pd.DataFrame]:
        info = EU_NON_LEZ_DONOR_CITIES[cid]
        return cid, fetch_nasa_power_daily(cid, info["lat"], info["lon"], start_date, end_date)

    w_map: dict[str, pd.DataFrame] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for cid, wdf in ex.map(_fetch_w, active_cids):
            w_map[cid] = wdf

    city_frames: list[pd.DataFrame] = []
    for cid in active_cids:
        info = EU_NON_LEZ_DONOR_CITIES[cid]
        sub = piv[piv["city"] == cid].copy()
        sub["city_label"] = info["label"]
        sub["country"] = info["country"]
        sub["station_id"] = cid + "_" + sub["raw_station_code"].astype(str)
        sub["data_source"] = "eea_parquet_e1a_e2a_urban"
        sub = sub.merge(w_map[cid], on="date", how="inner")
        city_frames.append(sub)

    out = attach_molar_ox_and_ratios(pd.concat(city_frames, ignore_index=True))
    out.to_parquet(cache_p, index=False)
    print(
        f"[ext/eu_donors] Cached {len(out):,} rows across {out['city'].nunique()} EU cities "
        f"(ratified={int(out['is_ratified'].sum()):,}, provisional={int((~out['is_ratified']).sum()):,}).",
        flush=True,
    )
    return out


def ingest_paris_extended(
    start_date: str = BACKFILL_START,
    end_date: str = EXTENDED_END,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Extend audited Paris monitors (<=15 km) across 2016-2026 (E1a ratified + E2a provisional + NASA POWER)."""
    cache_p = DATA_PROCESSED_DIR / "paris_extended_2016_2026_panel.parquet"
    if cache_p.exists() and not force_refresh:
        return attach_molar_ox_and_ratios(pd.read_parquet(cache_p))

    inv = pd.read_csv(OUTPUT_TABLES_DIR / "station_inventory.csv")
    par_st = inv[(inv["city"] == "paris") & (~inv["station_id"].isin(AUDIT_EXCLUDED_STATIONS))].copy()
    par_st["site_class"] = par_st["station_type"].apply(
        lambda t: "roadside_kerbside" if str(t).lower() == "traffic" else ("industrial" if "industr" in str(t).lower() else "urban_background")
    )
    target_codes = set(par_st["raw_station_code"].astype(str))
    code_to_sid = dict(zip(par_st["raw_station_code"].astype(str), par_st["station_id"]))

    eea_meta = _load_eea_metadata()
    poll_map = {"NO2": "no2_ug_m3", "NO": "no_ug_m3", "PM2.5": "pm25_ug_m3", "PM10": "pm10_ug_m3", "O3": "o3_ug_m3"}
    code_poll_map = {8: "no2_ug_m3", 38: "no_ug_m3", 6001: "pm25_ug_m3", 5: "pm10_ug_m3", 7: "o3_ug_m3"}
    eea_sub = eea_meta[
        (eea_meta["Countrycode"] == "FR")
        & (eea_meta["AirQualityStationEoICode"].isin(target_codes))
        & (eea_meta["AirPollutant"].isin(list(poll_map.keys())))
    ].copy()

    sp_to_meta: dict[str, tuple[str, str]] = {}
    for _, row in eea_sub.iterrows():
        c = str(row["AirQualityStationEoICode"]).strip()
        sid = code_to_sid.get(c)
        pc = poll_map.get(str(row["AirPollutant"]).strip())
        if not sid or not pc:
            continue
        sp = str(row["SamplingPoint"]).strip()
        sp_to_meta[sp] = (sid, pc)
        sp_to_meta[sp.split("/")[-1]] = (sid, pc)

    urls: list[str] = []
    for ds in (2, 1):
        try:
            urls.extend(_download_eea_parquet_urls("FR", list(poll_map.keys()), dataset=ds))
        except Exception as exc:
            print(f"  [ext/paris] EEA ds={ds} warning: {exc}", flush=True)

    sp_keys = set(sp_to_meta.keys())
    matched = sorted(
        {
            u
            for u in urls
            if (u.rsplit("/", 1)[-1].replace(".parquet", "") in sp_keys or any(c in u for c in target_codes))
        }
    )
    pq_dir = DATA_RAW_DIR / "aq" / "eea_paris_ext2026"
    pq_dir.mkdir(parents=True, exist_ok=True)
    dt_s, dt_e = pd.Timestamp(start_date), pd.Timestamp(end_date)
    print(f"[ext/paris] Processing {len(matched)} EEA Paris Parquet files (E1a+E2a, 2016-2026)...", flush=True)

    def _proc(url: str) -> pd.DataFrame | None:
        fname = url.rsplit("/", 1)[-1]
        is_e1a = "e1a" in url.lower()
        ds_tag = "e1a" if is_e1a else "e2a"
        lp = pq_dir / f"{ds_tag}_{fname}"
        try:
            if not lp.exists() or lp.stat().st_size < 100:
                r = requests.get(url, headers=HDR, timeout=60)
                if r.status_code != 200 or len(r.content) < 100:
                    return None
                lp.write_bytes(r.content)
            daily = _aggregate_eea_parquet_with_status(lp, dt_s, dt_e, url_is_e1a=is_e1a)
            if daily is None:
                return None
            sp_val = str(daily["Samplingpoint"].iloc[0]).strip()
            meta = sp_to_meta.get(sp_val) or sp_to_meta.get(sp_val.split("/")[-1])
            if meta is None:
                pc = code_poll_map.get(int(daily["Pollutant_code"].iloc[0]))
                sid = next((code_to_sid[c] for c in target_codes if c in sp_val), None)
                if not sid or not pc:
                    return None
                meta = (sid, pc)
            sid, pc = meta
            daily["station_id"] = sid
            daily["poll"] = pc
            return daily[["station_id", "date", "poll", "val", "prio", "data_status"]]
        except Exception:
            return None

    parts: list[pd.DataFrame] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for res in ex.map(_proc, matched):
            if res is not None and not res.empty:
                parts.append(res)

    raw_d = pd.concat(parts, ignore_index=True)
    raw_d = (
        raw_d.sort_values(["station_id", "poll", "date", "prio"])
        .groupby(["station_id", "poll", "date"], as_index=False)
        .agg(val=("val", "first"), data_status=("data_status", "first"))
    )
    piv = raw_d.pivot_table(index=["station_id", "date"], columns="poll", values="val", aggfunc="mean").reset_index()
    st_day = (
        raw_d.groupby(["station_id", "date"], as_index=False)["data_status"]
        .agg(lambda s: "ratified" if (s == "ratified").all() else "provisional")
    )
    piv = piv.merge(st_day, on=["station_id", "date"], how="left")
    for pc in ("no2_ug_m3", "no_ug_m3", "pm25_ug_m3", "pm10_ug_m3", "o3_ug_m3"):
        if pc not in piv.columns:
            piv[pc] = np.nan
    piv["nox_ug_m3"] = piv["no2_ug_m3"] + NO_TO_NO2_MASS_RATIO * piv["no_ug_m3"]
    piv["is_ratified"] = piv["data_status"] == "ratified"

    wdf = fetch_nasa_power_daily("paris_treated", lat=48.8566, lon=2.3522, start_date=start_date, end_date=end_date)
    meta_cols = [
        "station_id", "raw_station_code", "station_name", "station_type", "site_class",
        "latitude", "longitude", "signed_dist_km", "ring", "city",
    ]
    out = piv.merge(par_st[meta_cols], on="station_id", how="inner").merge(wdf, on="date", how="inner")
    out["data_source"] = "eea_parquet_e1a_e2a"
    out = attach_molar_ox_and_ratios(out).sort_values(["station_id", "date"]).reset_index(drop=True)
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cache_p, index=False)
    print(
        f"[ext/paris] Cached {len(out):,} rows ({out['station_id'].nunique()} sites; "
        f"ratified={int(out['is_ratified'].sum()):,}, provisional={int((~out['is_ratified']).sum()):,}).",
        flush=True,
    )
    return out


def ingest_amsterdam_extended(
    start_date: str = "2019-01-01",
    end_date: str = EXTENDED_END,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Ingest extended 2019-2026 Amsterdam panel (RIVM Vastgesteld ratified + EEA NL E2a 2026 provisional + NASA POWER).

    Note: RIVM `Actueel-jaar` 2026 monthly CSVs carry only national LML stations (`NL10xxx`) and omit
    GGD Amsterdam municipal monitors (`NL49xxx`), whereas EEA NL `E2a` (`dataset=1`, CC-BY 4.0) carries
    all 18 Amsterdam GGD stations through 2026-11-30 with exact `Verification=3` provisional tags.
    Combining RIVM `Vastgesteld-jaar` (2019-2025 ratified) + EEA NL `E2a` (2026 provisional) yields
    100% continuous station coverage across 2019-2026 with strict ratified/provisional separation.
    """
    cache_p = DATA_PROCESSED_DIR / "amsterdam_extended_2019_2026_panel.parquet"
    if cache_p.exists() and not force_refresh:
        cached = pd.read_parquet(cache_p)
        # Ensure 2026 GGD municipal coverage is present (>1000 provisional rows); otherwise rebuild
        if "is_ratified" in cached.columns and int((~cached["is_ratified"]).sum()) > 1000:
            return attach_molar_ox_and_ratios(cached)

    nl_coords = _load_nl_station_coords()
    ams_aq, st_meta = ingest_amsterdam_rivm_extended(
        start_date=start_date, end_date=RATIFIED_CUTOFF_DATE, nl_coords=nl_coords
    )

    # Supplement 2026 provisional via EEA NL E2a (dataset=1) for all <=15 km Amsterdam stations
    dt_end = pd.Timestamp(end_date)
    dt_rat = pd.Timestamp(RATIFIED_CUTOFF_DATE)
    if dt_end > dt_rat and not st_meta.empty:
        eea_meta = _load_eea_metadata()
        target_codes = set(st_meta["raw_station_code"].astype(str))
        poll_map = {"NO2": "no2_ug_m3", "NO": "no_ug_m3", "PM2.5": "pm25_ug_m3", "PM10": "pm10_ug_m3", "O3": "o3_ug_m3"}
        nl_meta = eea_meta[
            (eea_meta["Countrycode"] == "NL")
            & (eea_meta["AirPollutant"].isin(list(poll_map.keys())))
        ].copy()
        nl_meta["rivm_code"] = (
            "NL"
            + nl_meta["AirQualityNetwork"].astype(str).str.slice(7, 9)
            + nl_meta["AirQualityStationEoICode"].astype(str).str.slice(-3)
        )
        nl_sub = nl_meta[nl_meta["rivm_code"].isin(target_codes)].copy()
        sp_to_meta: dict[str, tuple[str, str]] = {}
        for _, row in nl_sub.iterrows():
            rc = str(row["rivm_code"])
            pc = poll_map.get(str(row["AirPollutant"]).strip())
            if not pc:
                continue
            sp = str(row["SamplingPoint"]).strip()
            sp_to_meta[sp] = (rc, pc)
            sp_to_meta[sp.split("/")[-1]] = (rc, pc)

        try:
            e2a_urls = _download_eea_parquet_urls("NL", list(poll_map.keys()), dataset=1)
        except Exception as exc:
            print(f"  [ext/amsterdam] EEA NL E2a query warning: {exc}", flush=True)
            e2a_urls = []
        sp_keys = set(sp_to_meta.keys())
        matched = sorted({u for u in e2a_urls if u.rsplit("/", 1)[-1].replace(".parquet", "") in sp_keys})
        pq_dir = DATA_RAW_DIR / "aq" / "eea_amsterdam_e2a_2026"
        pq_dir.mkdir(parents=True, exist_ok=True)
        print(f"[ext/amsterdam] Fetching {len(matched)} EEA NL E2a 2026 provisional Parquet files...", flush=True)

        dt_p_start = dt_rat + pd.Timedelta(days=1)

        def _proc_ams_e2a(url: str) -> pd.DataFrame | None:
            fname = url.rsplit("/", 1)[-1]
            lp = pq_dir / f"e2a_{fname}"
            try:
                if not lp.exists() or lp.stat().st_size < 100:
                    r = requests.get(url, headers=HDR, timeout=60)
                    if r.status_code != 200 or len(r.content) < 100:
                        return None
                    lp.write_bytes(r.content)
                daily = _aggregate_eea_parquet_with_status(lp, dt_p_start, dt_end, url_is_e1a=False)
                if daily is None:
                    return None
                sp_val = str(daily["Samplingpoint"].iloc[0]).strip()
                meta = sp_to_meta.get(sp_val) or sp_to_meta.get(sp_val.split("/")[-1])
                if meta is None:
                    return None
                rc, pc = meta
                daily["raw_station_code"] = rc
                daily["poll"] = pc
                daily["data_status"] = "provisional"
                return daily[["raw_station_code", "date", "poll", "val", "data_status"]]
            except Exception:
                return None

        e2a_parts: list[pd.DataFrame] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
            for res in ex.map(_proc_ams_e2a, matched):
                if res is not None and not res.empty:
                    e2a_parts.append(res)

        if e2a_parts:
            raw_p = pd.concat(e2a_parts, ignore_index=True)
            piv_p = raw_p.pivot_table(
                index=["raw_station_code", "date"], columns="poll", values="val", aggfunc="mean"
            ).reset_index()
            for pc in ("no2_ug_m3", "no_ug_m3", "pm25_ug_m3", "pm10_ug_m3", "o3_ug_m3"):
                if pc not in piv_p.columns:
                    piv_p[pc] = np.nan
            piv_p["nox_ug_m3"] = piv_p["no2_ug_m3"] + NO_TO_NO2_MASS_RATIO * piv_p["no_ug_m3"]
            piv_p["data_status"] = "provisional"
            piv_p["is_ratified"] = False
            prov_merged = piv_p.merge(st_meta, on="raw_station_code", how="inner")
            prov_merged["data_source"] = "eea_nl_e2a_provisional_2026"
            ams_aq = pd.concat([ams_aq, prov_merged], ignore_index=True)

    wdf = fetch_nasa_power_daily("amsterdam_treated", lat=52.3676, lon=4.9041, start_date=start_date, end_date=end_date)
    out = ams_aq.merge(wdf, on="date", how="inner")
    out = attach_molar_ox_and_ratios(out).sort_values(["station_id", "date"]).reset_index(drop=True)
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cache_p, index=False)
    print(
        f"[ext/amsterdam] Cached {len(out):,} rows ({out['station_id'].nunique()} sites; "
        f"ratified={int(out['is_ratified'].sum()):,}, provisional={int((~out['is_ratified']).sum()):,}).",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# Shared SDID & Within-City DML Helpers
# ---------------------------------------------------------------------------


def _align_donor_pool(frames: list[pd.DataFrame]) -> pd.DataFrame:
    common_cols = [
        "date", "city", "city_label", "country", "station_id", "site_class",
        "no2_ug_m3", "nox_ug_m3", "no_ug_m3", "no2_nox_ratio", "o3_ug_m3", "ox_ppb",
        "pm25_ug_m3", "pm10_ug_m3", "data_status", "is_ratified",
        *DEFAULT_WEATHER_COLS,
    ]
    aligned: list[pd.DataFrame] = []
    for df in frames:
        if df is None or df.empty:
            continue
        tmp = df.copy()
        tmp["date"] = pd.to_datetime(tmp["date"])
        for c in common_cols:
            if c not in tmp.columns:
                tmp[c] = np.nan
        aligned.append(tmp[common_cols])
    return pd.concat(aligned, ignore_index=True) if aligned else pd.DataFrame(columns=common_cols)


def _run_sdid_spec(
    exp_id: str,
    pool_tag: str,
    data_status_scope: str,
    tr_key: str,
    tr_df: pd.DataFrame,
    don_df: pd.DataFrame,
    poll: str,
    sc_lbl: str,
    sc_filt: str | None,
    enf_date: str,
    pre_cutoff: str,
    w_start: str,
    w_end: str,
    exclude_months: Sequence[str] = (),
    ratified_only: bool = False,
    n_boot_stage12: int = 120,
    return_monthly_gaps: bool = False,
    precomputed_dn_st_log: pd.DataFrame | None = None,
    precomputed_dn_st_lvl: pd.DataFrame | None = None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Run a single leakage-free Stage 1 DML -> Cross-City SDID specification with full inference."""
    tr_use = tr_df[tr_df["is_ratified"] & (pd.to_datetime(tr_df["date"]) <= pd.Timestamp(RATIFIED_CUTOFF_DATE))].copy() if (ratified_only and "is_ratified" in tr_df.columns) else tr_df.copy()
    dn_use = don_df[don_df["is_ratified"] & (pd.to_datetime(don_df["date"]) <= pd.Timestamp(RATIFIED_CUTOFF_DATE))].copy() if (ratified_only and "is_ratified" in don_df.columns) else don_df.copy()

    req_months = tuple(_expected_months(w_start, w_end, enf_date, exclude_months=exclude_months))
    if len(req_months) < 8:
        return None, []

    is_ratio = poll == "no2_nox_ratio"
    tr_st_log = _weather_normalize_station_monthly(
        df=tr_use, pollutant=poll, pre_cutoff_date=pre_cutoff, win_start=w_start, win_end=w_end,
        required_months=req_months, log_scale=(not is_ratio), site_class_filter=sc_filt,
        strict_100pct_balance=True, max_workers=6,
    )
    dn_st_log = (
        precomputed_dn_st_log.copy()
        if precomputed_dn_st_log is not None
        else _weather_normalize_station_monthly(
            df=dn_use, pollutant=poll, pre_cutoff_date=pre_cutoff, win_start=w_start, win_end=w_end,
            required_months=req_months, log_scale=(not is_ratio), site_class_filter=sc_filt,
            strict_100pct_balance=True, max_workers=6,
        )
    )
    if tr_st_log.empty or dn_st_log.empty:
        return None, []

    tr_rd_share: float | None = None
    if sc_lbl == "all_sites":
        st_types = tr_st_log.drop_duplicates("station_id")["site_class"]
        tr_rd_share = float((st_types == "roadside_kerbside").mean())

    tr_m_log = _aggregate_site_type_matched_city_monthly(tr_st_log, target_roadside_share=None)
    dn_m_log = _aggregate_site_type_matched_city_monthly(dn_st_log, target_roadside_share=tr_rd_share)
    built_log = _build_balanced_matrix(
        tr_m_log, tr_key, dn_m_log, enf_date, exclude_months=exclude_months, require_full_balance=True
    )
    if built_log is None:
        return None, []
    Y_co_log, y_tr_log, donor_names, months, t_pre = built_log

    tr_n_st = float(tr_st_log["station_id"].nunique())
    dn_n_st_map = dn_st_log.groupby("city")["station_id"].nunique().to_dict()
    co_n_st = np.array([float(dn_n_st_map.get(d, 1)) for d in donor_names], dtype=float)

    try:
        sd_log = run_sdid_inference(
            Y_co_log, y_tr_log, t_pre=t_pre, k_match=min(5, len(donor_names)),
            n_stations_tr=tr_n_st, n_stations_co=co_n_st,
        )
    except Exception:
        return None, []

    # Companion level scale
    if is_ratio:
        sd_lvl = sd_log
        y_tr_lvl = y_tr_log
    else:
        tr_st_lvl = _weather_normalize_station_monthly(
            df=tr_use, pollutant=poll, pre_cutoff_date=pre_cutoff, win_start=w_start, win_end=w_end,
            required_months=req_months, log_scale=False, site_class_filter=sc_filt,
            strict_100pct_balance=True, max_workers=6,
        )
        dn_st_lvl = (
            precomputed_dn_st_lvl.copy()
            if precomputed_dn_st_lvl is not None
            else _weather_normalize_station_monthly(
                df=dn_use, pollutant=poll, pre_cutoff_date=pre_cutoff, win_start=w_start, win_end=w_end,
                required_months=req_months, log_scale=False, site_class_filter=sc_filt,
                strict_100pct_balance=True, max_workers=6,
            )
        )
        tr_m_lvl = _aggregate_site_type_matched_city_monthly(tr_st_lvl, target_roadside_share=None)
        dn_m_lvl = _aggregate_site_type_matched_city_monthly(dn_st_lvl, target_roadside_share=tr_rd_share)
        built_lvl = _build_balanced_matrix(
            tr_m_lvl, tr_key, dn_m_lvl, enf_date, exclude_months=exclude_months, require_full_balance=True
        )
        if built_lvl is None:
            return None, []
        Y_co_lvl, y_tr_lvl, lvl_donors, _, t_pre_lvl = built_lvl
        if lvl_donors != donor_names:
            idx_map = {d: i for i, d in enumerate(lvl_donors)}
            common_d = [d for d in donor_names if d in idx_map]
            if len(common_d) < 3:
                return None, []
            Y_co_lvl = Y_co_lvl[[idx_map[d] for d in common_d]]
        try:
            sd_lvl = run_sdid_inference(
                Y_co_lvl, y_tr_lvl, t_pre=t_pre_lvl, k_match=min(5, Y_co_lvl.shape[0]),
                n_stations_tr=tr_n_st, n_stations_co=co_n_st[: Y_co_lvl.shape[0]],
            )
        except Exception:
            return None, []

    # Stage 1 -> Stage 2 moving-block GCV Ridge + two-way city/station bootstrap SE
    se_s12_log = p_s12_log = ci_lo_s12_log = ci_hi_s12_log = float("nan")
    boot_mode_log = "none"
    n_boot_ok_log = 0
    if n_boot_stage12 > 0:
        tr_bal = tr_use[tr_use["station_id"].isin(set(tr_st_log["station_id"].unique()))].copy()
        dn_bal = dn_use[dn_use["station_id"].isin(set(dn_st_log["station_id"].unique()))].copy()
        for _df_imp in (tr_bal, dn_bal):
            for _wc in DEFAULT_WEATHER_COLS:
                if _wc in _df_imp.columns and _df_imp[_wc].isna().any():
                    _med = _df_imp.groupby("station_id")[_wc].transform("median")
                    _df_imp[_wc] = _df_imp[_wc].fillna(_med).fillna(0.0)
        b_log = compute_stage12_block_bootstrap(
            tr_daily=tr_bal, don_daily=dn_bal, treated_key=tr_key, donor_keys=donor_names,
            pollutant=poll, enf_date=enf_date, pre_cutoff_date=pre_cutoff, keep_months=months,
            log_scale=(not is_ratio), n_boot=n_boot_stage12, max_workers=6, tau_obs=sd_log.tau_sdid,
            resample_cities=True, resample_treated_stations=True, target_roadside_share=tr_rd_share,
        )
        se_s12_log = b_log.se_boot
        p_s12_log = b_log.p_boot_empirical
        ci_lo_s12_log = b_log.ci_low_95
        ci_hi_s12_log = b_log.ci_high_95
        boot_mode_log = b_log.resample_mode
        n_boot_ok_log = int(b_log.n_boot_ok)

    pre_tr_mean = float(np.mean(y_tr_lvl[:t_pre]))
    pct_log = float(100.0 * (np.exp(sd_log.tau_sdid) - 1.0)) if not is_ratio else float("nan")
    pct_lvl = float(100.0 * sd_lvl.tau_sdid / pre_tr_mean) if pre_tr_mean > 0 else float("nan")
    ci_lo_prim, ci_hi_prim, ci_lo_pct_prim, ci_hi_pct_prim, ci_method_prim = _resolve_primary_fp_ci(
        sd_log, is_ratio=is_ratio, pre_tr_mean=pre_tr_mean
    )

    row = {
        "experiment": exp_id,
        "estimator": "cross_city_sdid",
        "donor_pool": pool_tag,
        "data_status_scope": data_status_scope,
        "treated_city": tr_key,
        "pollutant": poll,
        "site_class": sc_lbl,
        "enforcement_date": enf_date,
        "pre_cutoff_date": pre_cutoff,
        "window": f"{w_start}..{w_end}",
        "primary_inference_method": PRIMARY_INFERENCE_METHOD,
        "primary_p_value": float(sd_log.p_fp_perm) if not is_ratio else float(sd_lvl.p_fp_perm),
        "ci_method": ci_method_prim,
        "perm_ci_95_achievable": bool(sd_log.perm_ci_95_achievable),
        "n_donors": int(sd_log.n_donors),
        "n_treated_stations": int(tr_n_st),
        "t_pre_months": int(sd_log.t_pre),
        "t_post_months": int(sd_log.t_post),
        "pre_treated_mean": pre_tr_mean,
        "tau_sdid_log": float(sd_log.tau_sdid) if not is_ratio else float("nan"),
        "pct_sdid_log": pct_log,
        "se_fp_log": float(sd_log.se_fp) if not is_ratio else float("nan"),
        "p_fp_t_log": float(sd_log.p_fp_t) if not is_ratio else float("nan"),
        "p_fp_perm_log": float(sd_log.p_fp_perm) if not is_ratio else float("nan"),
        "p_fp_size_perm_log": float(sd_log.p_fp_size_perm) if not is_ratio else float("nan"),
        "ci_low": float(ci_lo_prim),
        "ci_high": float(ci_hi_prim),
        "ci_low_fp_log": float(sd_log.ci_low_fp) if not is_ratio else float("nan"),
        "ci_high_fp_log": float(sd_log.ci_high_fp) if not is_ratio else float("nan"),
        "ci_low_fp_perm_log": float(sd_log.ci_low_fp_perm) if not is_ratio else float("nan"),
        "ci_high_fp_perm_log": float(sd_log.ci_high_fp_perm) if not is_ratio else float("nan"),
        "ci_low_pct": float(ci_lo_pct_prim),
        "ci_high_pct": float(ci_hi_pct_prim),
        "se_stage12_boot_log": float(se_s12_log) if not is_ratio else float("nan"),
        "p_stage12_boot_log": float(p_s12_log) if not is_ratio else float("nan"),
        "boot_resample_mode": boot_mode_log,
        "n_boot_draws": n_boot_ok_log,
        "ci_low_stage12_boot_log": float(ci_lo_s12_log) if not is_ratio else float("nan"),
        "ci_high_stage12_boot_log": float(ci_hi_s12_log) if not is_ratio else float("nan"),
        "p_conformal_cwz_log": float(sd_log.p_conformal_cwz) if not is_ratio else float("nan"),
        "cwz_adf_p_log": float(sd_log.cwz_adf_p) if not is_ratio else float("nan"),
        "cwz_ar1_rho_log": float(sd_log.cwz_ar1_rho) if not is_ratio else float("nan"),
        "cwz_stationary_ok_log": bool(sd_log.cwz_stationary_ok) if not is_ratio else False,
        "pre_rmspe_sdid_log": float(sd_log.pre_rmspe_sdid) if not is_ratio else float("nan"),
        "honestdid_mbar_breakdown_log": float(sd_log.honestdid_mbar_breakdown) if not is_ratio else float("nan"),
        "tau_sdid_lvl": float(sd_lvl.tau_sdid),
        "pct_sdid_lvl": pct_lvl,
        "se_fp_lvl": float(sd_lvl.se_fp),
        "p_fp_t_lvl": float(sd_lvl.p_fp_t),
        "p_fp_perm_lvl": float(sd_lvl.p_fp_perm),
        "tau_did_lvl": float(sd_lvl.tau_did),
        "max_lambda_weight_log": float(sd_log.max_lambda_weight) if not is_ratio else float("nan"),
        "eff_t_pre_log": float(sd_log.eff_t_pre) if not is_ratio else float("nan"),
        "jackknife_min_log": float(sd_log.jackknife_min) if not is_ratio else float("nan"),
        "jackknife_max_log": float(sd_log.jackknife_max) if not is_ratio else float("nan"),
    }

    es_rows: list[dict[str, Any]] = []
    if return_monthly_gaps:
        synth_log = sd_log.omega_intercept + (sd_log.omega @ Y_co_log)
        gap_log = y_tr_log - synth_log
        lam_full = np.zeros(len(months), dtype=float)
        lam_full[:t_pre] = sd_log.lam
        for i, ym in enumerate(months):
            es_rows.append(
                {
                    "experiment": exp_id,
                    "donor_pool": pool_tag,
                    "pollutant": poll,
                    "site_class": sc_lbl,
                    "ym": ym,
                    "is_post": int(i >= t_pre),
                    "y_tr_log": float(y_tr_log[i]),
                    "y_synth_log": float(synth_log[i]),
                    "gap_log": float(gap_log[i]),
                    "gap_pct": float(100.0 * (np.exp(gap_log[i]) - 1.0)) if not is_ratio else float("nan"),
                    "lambda_t": float(lam_full[i]),
                }
            )
    return row, es_rows


def _dml_weather_normalize_panel(
    panel: pd.DataFrame,
    pollutant: str,
    win_start: str,
    win_end: str,
    phase_indicators: list[tuple[str, str, str]],
    min_pre_days: int = 180,
    min_post_days: int = 120,
    pre_cutoff: str | None = None,
    post_start: str | None = None,
) -> pd.DataFrame:
    """Run contiguous 30-day temporal-block DML (+/-5d embargo) per station with multi-phase indicators."""
    dt_s, dt_e = pd.Timestamp(win_start), pd.Timestamp(win_end)
    sub = panel[(panel["date"] >= dt_s) & (panel["date"] <= dt_e)].dropna(subset=[pollutant]).copy()
    if sub.empty:
        return pd.DataFrame()

    t_cols: list[str] = []
    for name, p_s, p_e in phase_indicators:
        sub[name] = ((sub["date"] >= pd.Timestamp(p_s)) & (sub["date"] <= pd.Timestamp(p_e))).astype(float)
        if sub[name].sum() >= 30:
            t_cols.append(name)
    if not t_cols:
        return pd.DataFrame()

    dt_pre_cut = pd.Timestamp(pre_cutoff) if pre_cutoff else pd.Timestamp(phase_indicators[0][1])
    dt_post_st = pd.Timestamp(post_start) if post_start else pd.Timestamp(phase_indicators[-1][1])

    frames: list[pd.DataFrame] = []
    for sid, sdf in sub.groupby("station_id"):
        if int((sdf["date"] < dt_pre_cut).sum()) < min_pre_days or int((sdf["date"] >= dt_post_st).sum()) < min_post_days:
            continue
        st_t_cols = [c for c in t_cols if 0 < int(sdf[c].sum()) < len(sdf)]
        if not st_t_cols:
            continue
        try:
            res = estimate_station_dml(
                sdf, y_col=pollutant, treatment_cols=st_t_cols, weather_cols=DEFAULT_WEATHER_COLS,
                block_days=30, n_folds=5, embargo_days=5,
            )
        except Exception:
            continue
        d = res.daily_series[["date", "y_raw", "y_weather_norm"]].copy()
        m0 = sdf.iloc[0]
        d["station_id"] = sid
        d["city"] = str(m0.get("city", ""))
        d["site_class"] = str(m0.get("site_class", "urban_background"))
        if "wave_zone" in sdf.columns:
            d["wave_zone"] = str(m0["wave_zone"])
        if "signed_dist_km" in sdf.columns:
            d["signed_dist_km"] = float(m0["signed_dist_km"])
        if "signed_dist_2023_km" in sdf.columns:
            d["signed_dist_2023_km"] = float(m0["signed_dist_2023_km"])
        d["r2_weather_oof"] = float(res.r2_outcome_oof)
        frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ---------------------------------------------------------------------------
# Part 2: London Wave 1 Announcement (2017-02 / 2017-11) + Launch (2019-04)
# ---------------------------------------------------------------------------


def run_wave1_anticipation_2016_2020(
    lon_ext: pd.DataFrame,
    uk_donors: pd.DataFrame,
    uk_donors_pure: pd.DataFrame,
    eu_pool_uk: pd.DataFrame,
    n_boot_stage12: int = 120,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate Wave 1 Announcement + Launch dynamic event study & cross-city SDID (2016-2020)."""
    print("\n[Task 2] Running London Wave 1 Announcement (2017-02/11) + Launch (2019-04) analysis (2016-2020)...", flush=True)
    results_rows: list[dict[str, Any]] = []
    es_rows_all: list[dict[str, Any]] = []

    # --- A. Within-city phased DiD & pre-announcement event study (Central vs Outer+Outside, 2016-01..2020-03-15) ---
    w1_polls_within = ("no2_ug_m3", "nox_ug_m3", "no_ug_m3", "o3_ug_m3", "ox_ppb", "pm10_ug_m3")
    phase_defs_3 = [
        ("phase1_tcharge_ann", "2017-02-01", "2017-10-31"),
        ("phase2_ulez_confirmed", "2017-11-01", "2019-04-07"),
        ("phase3_post_launch", "2019-04-08", "2020-03-15"),
    ]
    phase_defs_2 = [
        ("anticipation_2017_02_2019_04", "2017-02-01", "2019-04-07"),
        ("post_launch_2019_04_2020_03", "2019-04-08", "2020-03-15"),
    ]

    for poll in w1_polls_within:
        wn = _dml_weather_normalize_panel(
            lon_ext, pollutant=poll, win_start="2016-01-01", win_end="2020-03-15",
            phase_indicators=phase_defs_3, min_pre_days=180, min_post_days=150,
            pre_cutoff="2017-02-01", post_start="2019-04-08",
        )
        if wn.empty:
            continue
        for sc_lbl, sc_filt in [
            ("all_sites", None),
            ("roadside_kerbside", "roadside_kerbside"),
            ("urban_background", "urban_background"),
        ]:
            sub = wn if sc_filt is None else wn[wn["site_class"] == sc_filt].copy()
            tr_ids = set(sub.loc[sub["wave_zone"] == "central_2019", "station_id"])
            ctrl_ids = set(sub.loc[sub["wave_zone"].isin(["outer_2023", "outside_0_15km"]), "station_id"])
            if len(tr_ids) < 2 or len(ctrl_ids) < 2:
                continue

            # 3-phase spec anchored at 2017-02-01 (T-Charge / ULEZ announcement)
            p_rows_3, es_3, pt_3 = run_phased_announcement_did(
                sub, tr_ids, ctrl_ids, phase_windows=phase_defs_3, pre_anchor_date="2017-02-01",
                city_label="london", q_min=-4, q_max=12, n_boot_webb=1999,
            )
            for pr in p_rows_3:
                results_rows.append(
                    {
                        "experiment": f"within_city_w1_3phase_{pr['phase']}",
                        "estimator": "within_city_twfe_did",
                        "donor_pool": "london_outer_and_outside_not_yet_treated",
                        "data_status_scope": "ratified_2016_2020q1",
                        "treated_city": "london_central_2019",
                        "pollutant": poll,
                        "site_class": sc_lbl,
                        "enforcement_date": "2019-04-08",
                        "pre_cutoff_date": "2017-02-01",
                        "window": pr["phase_window"],
                        "n_donors": int(pr["n_control"]),
                        "n_treated_stations": int(pr["n_treated"]),
                        "pre_treated_mean": float(pr["pre_treated_mean"]),
                        "tau_sdid_lvl": float(pr["did_est"]),
                        "pct_sdid_lvl": float(pr["pct_of_pre_mean"]),
                        "se_fp_lvl": float(pr["se_cluster"]),
                        "p_fp_t_lvl": float(pr["p_value_cr1"]),
                        "p_webb_wcr": float(pr["p_value_webb_wcr"]),
                        "p_conley_taber": float(pr["p_value_conley_taber"]),
                        "ci_low_95_lvl": float(pr["ci_low_95"]),
                        "ci_high_95_lvl": float(pr["ci_high_95"]),
                        "pretrend_anchor": "2017-02-01_pre_announcement",
                        "pretrend_f_stat": float(pt_3["pretrend_f_stat"]),
                        "pretrend_p_value": float(pt_3["pretrend_p_value"]),
                        "pretrend_df1": int(pt_3["pretrend_df1"]),
                        "pretrend_df2": int(pt_3["pretrend_df2"]),
                    }
                )
            if sc_lbl in ("all_sites", "roadside_kerbside") and poll in ("no2_ug_m3", "nox_ug_m3", "no_ug_m3", "o3_ug_m3", "ox_ppb"):
                for er in es_3:
                    es_rows_all.append(
                        {
                            "experiment": "within_city_w1_quarterly_es_anchor_2017_02",
                            "donor_pool": "london_outer_and_outside",
                            "pollutant": poll,
                            "site_class": sc_lbl,
                            "anchor_date": "2017-02-01",
                            "rel_quarter": int(er["rel_quarter"]),
                            "coef": float(er["coef"]),
                            "se": float(er["se"]),
                            "p_value": float(er["p_value"]) if pd.notna(er["p_value"]) else np.nan,
                            "ci_low_95": float(er["ci_low_95"]),
                            "ci_high_95": float(er["ci_high_95"]),
                            "pretrend_f_stat": float(pt_3["pretrend_f_stat"]),
                            "pretrend_p_value": float(pt_3["pretrend_p_value"]),
                        }
                    )

            # 2-phase spec (combined anticipation 39%->61% vs post-launch 61%->77%)
            p_rows_2, _, pt_2 = run_phased_announcement_did(
                sub, tr_ids, ctrl_ids, phase_windows=phase_defs_2, pre_anchor_date="2017-02-01",
                city_label="london", q_min=-4, q_max=12, n_boot_webb=1999,
            )
            for pr in p_rows_2:
                results_rows.append(
                    {
                        "experiment": f"within_city_w1_2phase_{pr['phase']}",
                        "estimator": "within_city_twfe_did",
                        "donor_pool": "london_outer_and_outside_not_yet_treated",
                        "data_status_scope": "ratified_2016_2020q1",
                        "treated_city": "london_central_2019",
                        "pollutant": poll,
                        "site_class": sc_lbl,
                        "enforcement_date": "2019-04-08",
                        "pre_cutoff_date": "2017-02-01",
                        "window": pr["phase_window"],
                        "n_donors": int(pr["n_control"]),
                        "n_treated_stations": int(pr["n_treated"]),
                        "pre_treated_mean": float(pr["pre_treated_mean"]),
                        "tau_sdid_lvl": float(pr["did_est"]),
                        "pct_sdid_lvl": float(pr["pct_of_pre_mean"]),
                        "se_fp_lvl": float(pr["se_cluster"]),
                        "p_fp_t_lvl": float(pr["p_value_cr1"]),
                        "p_webb_wcr": float(pr["p_value_webb_wcr"]),
                        "p_conley_taber": float(pr["p_value_conley_taber"]),
                        "ci_low_95_lvl": float(pr["ci_low_95"]),
                        "ci_high_95_lvl": float(pr["ci_high_95"]),
                        "pretrend_anchor": "2017-02-01_pre_announcement",
                        "pretrend_f_stat": float(pt_2["pretrend_f_stat"]),
                        "pretrend_p_value": float(pt_2["pretrend_p_value"]),
                        "pretrend_df1": int(pt_2["pretrend_df1"]),
                        "pretrend_df2": int(pt_2["pretrend_df2"]),
                    }
                )

    # --- B. Cross-City SDID (2016-01..2020-02, UK non-charging-CAZ, UK pure, Pan-European urban non-LEZ) ---
    lon_central = lon_ext[lon_ext["wave_zone"] == "central_2019"].copy()
    lon_central["city"] = "london_central_2019"

    ant_all_months = tuple(
        str(p) for p in pd.period_range("2017-02", "2019-04", freq="M")
    )
    phase1_months = tuple(str(p) for p in pd.period_range("2017-02", "2017-10", freq="M"))

    sdid_specs = [
        # 1. FULL CUMULATIVE EFFECT from clean 2016 pre-announcement baseline (39% -> 77%, +38 pp!)
        ("w1_cumulative_2016_vs_postlaunch", "2019-04-08", "2017-02-01", "2016-01-01", "2020-02-29", ant_all_months),
        # 2. ANTICIPATION EFFECT ONLY (2017-02..2019-03 vs 2016-01..2017-01: 39% -> 61%, +22 pp!)
        ("w1_anticipation_2017_2019_vs_2016", "2017-02-01", "2017-02-01", "2016-01-01", "2019-03-31", ()),
        # 3. PHASE 1 (T-Charge announcement 2017-02..2017-10 vs 2016-01..2017-01)
        ("w1_phase1_tcharge_ann_2017_vs_2016", "2017-02-01", "2017-02-01", "2016-01-01", "2017-10-31", ()),
        # 4. PHASE 2 (ULEZ confirmed + T-Charge live 2017-11..2019-03 vs 2016-01..2017-01)
        ("w1_phase2_ulez_conf_2017_2019_vs_2016", "2017-11-01", "2017-02-01", "2016-01-01", "2019-03-31", phase1_months),
        # 5. FULL CONTINUOUS TRAJECTORY (2017-02..2020-02 vs 2016-01..2017-01 — yields full 50-month event study!)
        ("w1_continuous_post_ann_2017_2020", "2017-02-01", "2017-02-01", "2016-01-01", "2020-02-29", ()),
        # 6. BENCHMARK LAUNCH-ONLY INCREMENTAL (2018-01..2019-03 pre vs 2019-05..2020-02 post: 61% -> 77%)
        ("w1_launch_incremental_2018_baseline", "2019-04-08", "2019-04-01", "2018-01-01", "2020-02-29", ()),
    ]

    pools = [
        ("uk_non_charging_caz", uk_donors),
        ("uk_pure_no_defra_cap", uk_donors_pure),
        ("pan_european_urban_non_lez", eu_pool_uk),
    ]

    for pool_tag, don_df in pools:
        for exp_id, enf_d, pre_c, w_s, w_e, excl_m in sdid_specs:
            polls = ["no2_ug_m3", "nox_ug_m3", "no_ug_m3", "o3_ug_m3", "ox_ppb", "pm10_ug_m3"]
            if pool_tag == "uk_pure_no_defra_cap":
                polls = ["no2_ug_m3", "nox_ug_m3", "no_ug_m3"]
            for poll in polls:
                sc_list = (
                    [("all_sites", None), ("roadside_kerbside", "roadside_kerbside"), ("urban_background", "urban_background")]
                    if poll in ("no2_ug_m3", "no_ug_m3") and exp_id in ("w1_cumulative_2016_vs_postlaunch", "w1_anticipation_2017_2019_vs_2016", "w1_continuous_post_ann_2017_2020", "w1_launch_incremental_2018_baseline")
                    else [("all_sites", None)]
                )
                for sc_lbl, sc_filt in sc_list:
                    want_es = (exp_id == "w1_continuous_post_ann_2017_2020") and (poll in ("no2_ug_m3", "nox_ug_m3", "no_ug_m3")) and (sc_lbl in ("all_sites", "roadside_kerbside"))
                    r, es = _run_sdid_spec(
                        exp_id=exp_id, pool_tag=pool_tag, data_status_scope="ratified_2016_2020",
                        tr_key="london_central_2019", tr_df=lon_central, don_df=don_df,
                        poll=poll, sc_lbl=sc_lbl, sc_filt=sc_filt,
                        enf_date=enf_d, pre_cutoff=pre_c, w_start=w_s, w_end=w_e,
                        exclude_months=excl_m, ratified_only=True, n_boot_stage12=n_boot_stage12,
                        return_monthly_gaps=want_es,
                    )
                    if r is not None:
                        results_rows.append(r)
                    if es:
                        es_rows_all.extend(es)

    res_df = pd.DataFrame(results_rows)
    es_df = pd.DataFrame(es_rows_all)
    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(OUTPUT_TABLES_DIR / "wave1_anticipation_2016_2020.csv", index=False)
    es_df.to_csv(OUTPUT_TABLES_DIR / "wave1_anticipation_event_study_2016_2020.csv", index=False)
    print(f"[Task 2] Saved wave1_anticipation_2016_2020.csv ({len(res_df)} rows) & event study ({len(es_df)} rows).", flush=True)
    return res_df, es_df


# ---------------------------------------------------------------------------
# Part 3: Amsterdam 2025 ZES vs. 2022 Euro 6+ HGV Null
# ---------------------------------------------------------------------------


def run_amsterdam_zes_2025_2026(
    ams_ext: pd.DataFrame,
    nl_donors: pd.DataFrame,
    uk_donors_pure: pd.DataFrame,
    fr_donors: pd.DataFrame,
    eu_donors: pd.DataFrame,
    n_boot_stage12: int = 120,
) -> pd.DataFrame:
    """Estimate Amsterdam Jan 1, 2025 ZES within-city DiD & pan-EU SDID vs 2022 Euro 6+ HGV null."""
    print("\n[Task 4] Running Amsterdam 2025 ZES (ratified 2025 & provisional 2025-2026) vs 2022 Euro 6+ HGV null...", flush=True)
    rows: list[dict[str, Any]] = []
    polls = ("no2_ug_m3", "no_ug_m3", "nox_ug_m3", "pm10_ug_m3", "o3_ug_m3", "ox_ppb")

    # Strict 2025-pure Dutch urban donors: drops rural/industrial/Eindhoven suburb + Rotterdam ring + 2025 Dutch ZES cities!
    nl_urban_2022 = nl_donors[
        (~nl_donors["city"].isin(NL_URBAN_EXCLUDED_CITIES | NL_ROTTERDAM_RING_CITIES))
        & (nl_donors["site_class"].isin(["roadside_kerbside", "urban_background"]))
    ].copy()
    nl_urban_2025_pure = nl_urban_2022[~nl_urban_2022["city"].isin(NL_ZES_2025_EXCLUDED_CITIES)].copy()

    # Pan-European urban non-LEZ donor pools (2022 vs 2025-ZES-pure)
    eu_pool_ams_2022 = _align_donor_pool([nl_urban_2022, uk_donors_pure, fr_donors, eu_donors])
    eu_pool_ams_2025 = _align_donor_pool([nl_urban_2025_pure, uk_donors_pure, fr_donors, eu_donors])
    # Also non-NL pure European pool (0 Dutch cities at all, immune to any national Dutch EV/ZES policy!)
    eu_pool_non_nl = _align_donor_pool([uk_donors_pure, fr_donors, eu_donors])

    # --- A. Within-City Donut DiD (Inside A10 vs outer 4-15 km & all exterior 0-15 km) ---
    within_specs = [
        ("ams_2022_hgv_euro6_benchmark", "ratified_2019_2024", "2019-01-01", "2024-12-31", "2019-10-01", "2022-01-01", True),
        ("ams_2025_zes_ratified_2025", "ratified_2022_2025", "2022-01-01", "2025-12-31", None, "2025-01-01", True),
        ("ams_2025_zes_ratified_excl_ant", "ratified_2022_2025", "2022-01-01", "2025-12-31", "2023-07-01", "2025-01-01", True),
        ("ams_2025_zes_provisional_2025_2026", "ratified_plus_provisional_2022_2026", "2022-01-01", EXTENDED_END, None, "2025-01-01", False),
    ]

    for exp_id, status_scope, w_s, w_e, ann_s, enf_s, rat_only in within_specs:
        ams_use = ams_ext[ams_ext["is_ratified"]].copy() if rat_only else ams_ext.copy()
        for poll in polls:
            phases = (
                [("is_ant", ann_s, str((pd.Timestamp(enf_s) - pd.Timedelta(days=1)).date())), ("is_post", enf_s, w_e)]
                if ann_s
                else [("is_post", enf_s, w_e)]
            )
            wn = _dml_weather_normalize_panel(
                ams_use, pollutant=poll, win_start=w_s, win_end=w_e, phase_indicators=phases,
                min_pre_days=150, min_post_days=120, pre_cutoff=(ann_s or enf_s), post_start=enf_s,
            )
            if wn.empty:
                continue
            wn["ym_city"] = "amsterdam_" + wn["date"].dt.to_period("M").astype(str)
            dt_enf = pd.Timestamp(enf_s)
            dt_pre = pd.Timestamp(ann_s) if ann_s else dt_enf
            wn_clean = wn[(wn["date"] < dt_pre) | (wn["date"] >= dt_enf)].copy()
            wn_clean["is_post"] = (wn_clean["date"] >= dt_enf).astype(float)

            st_meta = wn_clean.groupby("station_id", as_index=False).first()
            in_ids = set(st_meta.loc[st_meta["signed_dist_km"] < 0.0, "station_id"])
            for ctrl_lbl, min_d in [("outer_4_15km_donut", 4.0), ("all_exterior_0_15km", 0.0)]:
                ct_ids = set(st_meta.loc[st_meta["signed_dist_km"] >= min_d, "station_id"])
                if len(in_ids) < 2 or len(ct_ids) < 1:
                    continue
                pair = wn_clean[wn_clean["station_id"].isin(in_ids | ct_ids)].copy()
                pair["treat_x_post"] = pair["station_id"].isin(in_ids).astype(float) * pair["is_post"]
                res = twfe_clustered_did(pair, "y_weather_norm", ["treat_x_post"])
                if not res["ok"]:
                    continue
                pre_tr = float(pair.loc[pair["station_id"].isin(in_ids) & (pair["is_post"] == 0.0), "y_raw"].mean())
                est = float(res["params"]["treat_x_post"])
                webb = webb_wild_cluster_bootstrap_did(pair, y_col="y_weather_norm", treat_col="treat_x_post", n_boot=1999, seed=42)
                p_ct = float(conley_taber_small_control_did(pair, in_ids, ct_ids)) if len(ct_ids) >= 2 else float("nan")
                # Pre-trend check on full window
                _, _, pt = run_phased_announcement_did(
                    wn, in_ids, ct_ids, phase_windows=[("post", enf_s, w_e)], pre_anchor_date=enf_s,
                    city_label="amsterdam", q_min=-6, q_max=6, n_boot_webb=199,
                ) if len(ct_ids) >= 2 else ([], [], {"pretrend_f_stat": np.nan, "pretrend_p_value": np.nan})

                rows.append(
                    {
                        "experiment": exp_id,
                        "estimator": "within_city_donut_did",
                        "donor_pool": ctrl_lbl,
                        "data_status_scope": status_scope,
                        "treated_city": "amsterdam_inside",
                        "pollutant": poll,
                        "site_class": "all_sites",
                        "enforcement_date": enf_s,
                        "pre_cutoff_date": ann_s or enf_s,
                        "window": f"{w_s}..{w_e}",
                        "n_donors": len(ct_ids),
                        "n_treated_stations": len(in_ids),
                        "pre_treated_mean": pre_tr,
                        "tau_sdid_lvl": est,
                        "pct_sdid_lvl": (100.0 * est / pre_tr) if pre_tr > 0 else np.nan,
                        "se_fp_lvl": float(res["se"]["treat_x_post"]),
                        "p_fp_t_lvl": float(res["pvalues"]["treat_x_post"]),
                        "p_webb_wcr": float(webb["p_webb_wcr"]),
                        "p_conley_taber": p_ct,
                        "ci_low_95_lvl": float(res["ci_low"]["treat_x_post"]),
                        "ci_high_95_lvl": float(res["ci_high"]["treat_x_post"]),
                        "pretrend_f_stat": float(pt.get("pretrend_f_stat", np.nan)),
                        "pretrend_p_value": float(pt.get("pretrend_p_value", np.nan)),
                    }
                )

    # --- B. Cross-City Pan-European SDID (2022 Euro 6+ HGV Null vs 2025 ZES Ratified & Provisional) ---
    ams_in = ams_ext[ams_ext["signed_dist_km"] < 0.0].copy()
    ams_in["city"] = "amsterdam_inside"

    zes_ant_months = tuple(str(p) for p in pd.period_range("2023-07", "2024-12", freq="M"))
    year2025_months = tuple(str(p) for p in pd.period_range("2025-01", "2025-12", freq="M"))

    sdid_ams_specs = [
        # 1. Direct 2022 Euro 6+ HGV Null benchmark (ratified 2019-2024)
        ("ams_2022_hgv_euro6_benchmark", "pan_european_urban_non_lez", "ratified_2019_2024", eu_pool_ams_2022, "2022-01-01", "2022-01-01", "2019-01-01", "2024-12-31", (), True),
        # 2. 2025 ZES Ratified-only (2022-01..2024-12 pre vs 2025-01..2025-12 post — 100% ratified E1a/RIVM Vastgesteld!)
        ("ams_2025_zes_ratified_2025", "pan_european_urban_non_zes2025", "ratified_2022_2025", eu_pool_ams_2025, "2025-01-01", "2025-01-01", "2022-01-01", "2025-12-31", (), True),
        # 3. 2025 ZES Ratified-only, non-NL EU pool (zero Dutch cities)
        ("ams_2025_zes_ratified_non_nl", "pan_european_non_nl_only", "ratified_2022_2025", eu_pool_non_nl, "2025-01-01", "2025-01-01", "2022-01-01", "2025-12-31", (), True),
        # 4. 2025 ZES Ratified-only, excluding Jul 2023 - Dec 2024 ZES announcement anticipation
        ("ams_2025_zes_ratified_excl_ant", "pan_european_urban_non_zes2025", "ratified_2022_2025", eu_pool_ams_2025, "2025-01-01", "2023-07-01", "2022-01-01", "2025-12-31", zes_ant_months, True),
        # 5. 2025 ZES Extended Ratified + Provisional (2025-01..2026-11, 23 months post!)
        ("ams_2025_zes_provisional_2025_2026", "pan_european_urban_non_zes2025", "ratified_plus_provisional_2022_2026", eu_pool_ams_2025, "2025-01-01", "2025-01-01", "2022-01-01", EXTENDED_END, (), False),
        # 6. 2025 ZES Year 2 only (2026-01..2026-11 provisional vs 2022-01..2024-12 pre)
        ("ams_2025_zes_year2_2026_prov", "pan_european_urban_non_zes2025", "provisional_year2_2026", eu_pool_ams_2025, "2026-01-01", "2025-01-01", "2022-01-01", EXTENDED_END, year2025_months, False),
    ]

    for exp_id, pool_tag, status_scope, don_df, enf_d, pre_c, w_s, w_e, excl_m, rat_only in sdid_ams_specs:
        for poll in polls:
            sc_list = (
                [("all_sites", None), ("roadside_kerbside", "roadside_kerbside"), ("urban_background", "urban_background")]
                if poll in ("no2_ug_m3", "no_ug_m3") and exp_id in ("ams_2022_hgv_euro6_benchmark", "ams_2025_zes_ratified_2025", "ams_2025_zes_provisional_2025_2026")
                else [("all_sites", None)]
            )
            for sc_lbl, sc_filt in sc_list:
                r, _ = _run_sdid_spec(
                    exp_id=exp_id, pool_tag=pool_tag, data_status_scope=status_scope,
                    tr_key="amsterdam_inside", tr_df=ams_in, don_df=don_df,
                    poll=poll, sc_lbl=sc_lbl, sc_filt=sc_filt,
                    enf_date=enf_d, pre_cutoff=pre_c, w_start=w_s, w_end=w_e,
                    exclude_months=excl_m, ratified_only=rat_only, n_boot_stage12=n_boot_stage12,
                )
                if r is not None:
                    rows.append(r)

    enriched_rows = [
        _attach_amsterdam_2025_metadata_and_mde(
            row=r,
            zone_footprint="full_a10_combined",
            zone_area_km2=66.985,
        )
        for r in rows
    ]
    out_df = pd.DataFrame(enriched_rows)
    out_df.to_csv(OUTPUT_TABLES_DIR / "amsterdam_zes_2025_2026.csv", index=False)
    print(f"[Task 4] Saved amsterdam_zes_2025_2026.csv ({len(out_df)} rows).", flush=True)
    return out_df


# ---------------------------------------------------------------------------
# Amsterdam 2025 Dual Policy Package & S100 vs Outer-A10 Station Split
# ---------------------------------------------------------------------------

AMSTERDAM_A10_GEOJSON = DATA_RAW_DIR / "lez" / "amsterdam" / "amsterdam_lez_clean.geojson"
AMSTERDAM_S100_GEOJSON = DATA_RAW_DIR / "lez" / "amsterdam" / "amsterdam_s100_zezf.geojson"
AMSTERDAM_METRIC_EPSG = 28992

AMSTERDAM_2025_FOOTPRINT_MEASURES: dict[str, str] = {
    "s100_zezf": "S100 freight ZEZ (7.8 km2) + A10 Euro 5+ diesel-car Milieuzone (dual shock)",
    "outer_a10_excl_s100": "A10 Euro 5+ diesel-car Milieuzone only (outside S100 freight ZEZ)",
    "full_a10_combined": "Bundled Amsterdam 2025 policy package (S100 freight ZEZ + A10 Euro 5+ diesel-car rule)",
    "s100_plus_border_50m": "S100 freight ZEZ + immediate border <=50 m (NL49017 Stadhouderskade) + A10 diesel-car rule",
    "outer_a10_gt_50m": "Outer A10 strictly >50 m outside S100 (A10 Euro 5+ diesel-car rule only)",
    "s100_vs_outer_a10_diff": "Incremental S100 freight ZEZ contrast vs Outer-A10 Euro 5+ diesel-car stations",
    "s100_border50_vs_outer_gt50_diff": "Incremental S100+50m border contrast vs Outer-A10 >50 m stations",
}


def _attach_amsterdam_2025_metadata_and_mde(
    row: dict[str, Any],
    zone_footprint: str,
    zone_area_km2: float,
) -> dict[str, Any]:
    """Attach policy-package disclosure, provisional-2026 flags, 95% CIs, and 80% MDEs."""
    out = dict(row)
    exp_id = str(out.get("experiment", ""))
    scope = str(out.get("data_status_scope", ""))
    window_str = str(out.get("window", ""))
    estimator = str(out.get("estimator", ""))
    n_don = int(out["n_donors"]) if pd.notna(out.get("n_donors")) else 0
    n_tr = int(out["n_treated_stations"]) if pd.notna(out.get("n_treated_stations")) else 0

    is_2022 = exp_id.startswith("ams_2022_")
    is_prov_2026 = ("2026" in window_str) or ("prov" in scope.lower()) or ("2026" in scope)

    out["policy_package_name"] = (
        "Amsterdam 2022 Euro 6+ HGV Milieuzone"
        if is_2022
        else "Amsterdam 2025 policy package"
    )
    out["policy_measures"] = (
        "A10 Euro 6+ diesel HGVs/buses >3.5t"
        if is_2022
        else AMSTERDAM_2025_FOOTPRINT_MEASURES.get(zone_footprint, "Amsterdam 2025 policy package")
    )
    out["zone_footprint"] = zone_footprint
    out["zone_area_km2"] = float(zone_area_km2)
    out["analysis_tier"] = "benchmark" if is_2022 else "exploratory"
    out["is_provisional_2026"] = bool(is_prov_2026)
    out["data_status_tag"] = "provisional" if is_prov_2026 else "ratified"
    out["underpowered_s100_flag"] = bool((zone_footprint in ("s100_zezf", "s100_vs_outer_a10_diff")) or (n_tr <= 2))

    # Percentage 95% CIs on log scale (where available)
    ci_lo_log = out.get("ci_low_fp_log", float("nan"))
    ci_hi_log = out.get("ci_high_fp_log", float("nan"))
    if pd.notna(ci_lo_log) and pd.notna(ci_hi_log):
        out["ci_low_fp_pct"] = float(100.0 * (np.exp(float(ci_lo_log)) - 1.0))
        out["ci_high_fp_pct"] = float(100.0 * (np.exp(float(ci_hi_log)) - 1.0))
    else:
        out["ci_low_fp_pct"] = float("nan")
        out["ci_high_fp_pct"] = float("nan")

    # Exact noncentral-t two-sided 80%-power MDE (matching src/donut_did.py & src/sdid_inference.py df)
    if estimator == "cross_city_sdid":
        df_mde = max(1, n_don - 1)
    else:
        df_mde = max(1, n_tr + n_don - 1)
    out["mde_80_df"] = int(df_mde)

    se_log = out.get("se_fp_log", float("nan"))
    if pd.notna(se_log) and float(se_log) > 0.0:
        mde_log = float(compute_two_sided_mde(float(se_log), df=df_mde, alpha=0.05, power=0.80))
        out["mde_80_log"] = mde_log
        out["mde_80_pct_decline"] = float(100.0 * (1.0 - np.exp(-mde_log))) if np.isfinite(mde_log) else float("nan")
        out["mde_80_pct_increase"] = float(100.0 * (np.exp(mde_log) - 1.0)) if np.isfinite(mde_log) else float("nan")
    else:
        out["mde_80_log"] = float("nan")
        out["mde_80_pct_decline"] = float("nan")
        out["mde_80_pct_increase"] = float("nan")

    se_lvl = out.get("se_fp_lvl", float("nan"))
    pre_mean = out.get("pre_treated_mean", float("nan"))
    if pd.notna(se_lvl) and float(se_lvl) > 0.0:
        mde_lvl = float(compute_two_sided_mde(float(se_lvl), df=df_mde, alpha=0.05, power=0.80))
        out["mde_80_lvl_ug_m3"] = mde_lvl
        out["mde_80_lvl_pct"] = (
            float(100.0 * mde_lvl / float(pre_mean))
            if (np.isfinite(mde_lvl) and pd.notna(pre_mean) and float(pre_mean) > 0.0)
            else float("nan")
        )
    else:
        out["mde_80_lvl_ug_m3"] = float("nan")
        out["mde_80_lvl_pct"] = float("nan")

    return out


def classify_amsterdam_2025_stations(
    ams_ext: pd.DataFrame,
    a10_geojson: Path = AMSTERDAM_A10_GEOJSON,
    s100_geojson: Path = AMSTERDAM_S100_GEOJSON,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Rigorously classify Amsterdam monitors into S100 ZEZ-F vs outer A10 vs outside A10 using EPSG:28992 polygons."""
    a10_geom = gpd.read_file(a10_geojson).to_crs(AMSTERDAM_METRIC_EPSG).geometry.union_all()
    s100_geom = gpd.read_file(s100_geojson).to_crs(AMSTERDAM_METRIC_EPSG).geometry.union_all()
    outer_a10_geom = a10_geom.difference(s100_geom)

    a10_area_km2 = float(a10_geom.area / 1e6)
    s100_area_km2 = float(s100_geom.area / 1e6)
    outer_a10_area_km2 = float(outer_a10_geom.area / 1e6)

    st_meta = ams_ext.groupby("station_id", as_index=False).first()
    pts = gpd.GeoDataFrame(
        st_meta,
        geometry=[Point(float(lon), float(lat)) for lon, lat in zip(st_meta["longitude"], st_meta["latitude"])],
        crs=4326,
    ).to_crs(AMSTERDAM_METRIC_EPSG)

    dts = pd.to_datetime(ams_ext["date"])
    ym_series = dts.dt.to_period("M")

    records: list[dict[str, Any]] = []
    for _, r in pts.iterrows():
        sid = str(r["station_id"])
        g = r.geometry
        in_a10 = bool(a10_geom.contains(g))
        in_s100 = bool(s100_geom.contains(g))
        in_outer_a10 = bool(in_a10 and not in_s100)
        d_s100_m = float(-g.distance(s100_geom.boundary) if in_s100 else g.distance(s100_geom.boundary))
        d_a10_m = float(-g.distance(a10_geom.boundary) if in_a10 else g.distance(a10_geom.boundary))
        within_50m_s100 = bool(in_a10 and (d_s100_m <= 50.0))

        if in_s100:
            zfp = "s100_zezf"
            exp_lbl = "S100 freight ZEZ + A10 Euro 5+ diesel-car rule"
        elif in_outer_a10:
            zfp = "outer_a10_excl_s100"
            exp_lbl = "A10 Euro 5+ diesel-car rule only (outside S100 ZEZ-F)"
        else:
            zfp = "outside_a10"
            exp_lbl = "Outside A10 (untreated exterior)"

        sub = ams_ext[ams_ext["station_id"] == sid]
        sub_dt = pd.to_datetime(sub["date"])
        sub_ym = sub_dt.dt.to_period("M")
        n_no2_2025 = int(sub.loc[sub_dt.dt.year == 2025, "no2_ug_m3"].notna().sum())
        n_no2_2026 = int(sub.loc[sub_dt.dt.year == 2026, "no2_ug_m3"].notna().sum())
        mc_22_25 = sub.loc[(sub_dt >= "2022-01-01") & (sub_dt <= "2025-12-31")].groupby(sub_ym)["no2_ug_m3"].count()
        mc_22_26 = sub.loc[(sub_dt >= "2022-01-01") & (sub_dt <= EXTENDED_END)].groupby(sub_ym)["no2_ug_m3"].count()
        bal_22_25 = bool(int((mc_22_25 >= 15).sum()) == 48)
        bal_22_26 = bool(int((mc_22_26 >= 15).sum()) == 59)

        records.append(
            {
                "station_id": sid,
                "station_name": str(r.get("station_name", "")),
                "station_type": str(r.get("station_type", "")),
                "site_class": str(r.get("site_class", "")),
                "latitude": float(r["latitude"]),
                "longitude": float(r["longitude"]),
                "in_a10": in_a10,
                "in_s100": in_s100,
                "in_outer_a10": in_outer_a10,
                "within_50m_s100": within_50m_s100,
                "zone_footprint_2025": zfp,
                "policy_exposure_2025": exp_lbl,
                "signed_dist_s100_m": round(d_s100_m, 2),
                "signed_dist_a10_m": round(d_a10_m, 2),
                "n_days_no2_2025": n_no2_2025,
                "n_days_no2_2026_prov": n_no2_2026,
                "balanced_no2_2022_2025": bal_22_25,
                "balanced_no2_2022_2026": bal_22_26,
                "a10_area_km2": round(a10_area_km2, 3),
                "s100_area_km2": round(s100_area_km2, 3),
                "outer_a10_area_km2": round(outer_a10_area_km2, 3),
            }
        )

    cls_df = pd.DataFrame(records).sort_values(["in_s100", "in_a10", "signed_dist_s100_m"], ascending=[False, False, True]).reset_index(drop=True)
    meta = {
        "a10_area_km2": a10_area_km2,
        "s100_area_km2": s100_area_km2,
        "outer_a10_area_km2": outer_a10_area_km2,
        "s100_no2_ids": sorted(cls_df.loc[cls_df["in_s100"] & cls_df["balanced_no2_2022_2025"], "station_id"].tolist()),
        "outer_a10_no2_ids": sorted(cls_df.loc[cls_df["in_outer_a10"] & cls_df["balanced_no2_2022_2025"], "station_id"].tolist()),
        "full_a10_no2_ids": sorted(cls_df.loc[cls_df["in_a10"] & cls_df["balanced_no2_2022_2025"], "station_id"].tolist()),
        "s100_border50_no2_ids": sorted(cls_df.loc[cls_df["within_50m_s100"] & cls_df["balanced_no2_2022_2025"], "station_id"].tolist()),
        "outer_a10_gt50_no2_ids": sorted(cls_df.loc[cls_df["in_a10"] & (~cls_df["within_50m_s100"]) & cls_df["balanced_no2_2022_2025"], "station_id"].tolist()),
    }
    return cls_df, meta


def run_amsterdam_2025_s100_a10_split(
    ams_ext: pd.DataFrame,
    nl_donors: pd.DataFrame,
    uk_donors_pure: pd.DataFrame,
    fr_donors: pd.DataFrame,
    eu_donors: pd.DataFrame,
    n_boot_stage12: int = 120,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate S100 ZEZ-F vs outer-A10 vs full-A10 estimates with 95% CIs, MDEs, and provisional flags."""
    print("\n[] Running Amsterdam 2025 policy package S100 vs outer-A10 vs full-A10 split with MDEs...", flush=True)
    cls_df, meta = classify_amsterdam_2025_stations(ams_ext)
    cls_df.to_csv(OUTPUT_TABLES_DIR / "amsterdam_2025_station_classification.csv", index=False)
    print(
        f"  [] Station geometry verified: S100 ({meta['s100_area_km2']:.3f} km2)={meta['s100_no2_ids']} (N={len(meta['s100_no2_ids'])}); "
        f"Outer-A10 ({meta['outer_a10_area_km2']:.3f} km2)={meta['outer_a10_no2_ids']} (N={len(meta['outer_a10_no2_ids'])}); "
        f"Full-A10 ({meta['a10_area_km2']:.3f} km2) N={len(meta['full_a10_no2_ids'])}.",
        flush=True,
    )

    nl_urban_2022 = nl_donors[
        (~nl_donors["city"].isin(NL_URBAN_EXCLUDED_CITIES | NL_ROTTERDAM_RING_CITIES))
        & (nl_donors["site_class"].isin(["roadside_kerbside", "urban_background"]))
    ].copy()
    nl_urban_2025_pure = nl_urban_2022[~nl_urban_2022["city"].isin(NL_ZES_2025_EXCLUDED_CITIES)].copy()

    eu_pool_2022 = _align_donor_pool([nl_urban_2022, uk_donors_pure, fr_donors, eu_donors])
    eu_pool_2025 = _align_donor_pool([nl_urban_2025_pure, uk_donors_pure, fr_donors, eu_donors])
    eu_pool_non_nl = _align_donor_pool([uk_donors_pure, fr_donors, eu_donors])
    wn_pool_2025 = eu_pool_2025[eu_pool_2025["country"].isin(WESTERN_NORTHERN_EU_COUNTRIES)].copy()

    zones = [
        ("s100_zezf", set(meta["s100_no2_ids"]), round(meta["s100_area_km2"], 3)),
        ("outer_a10_excl_s100", set(meta["outer_a10_no2_ids"]), round(meta["outer_a10_area_km2"], 3)),
        ("full_a10_combined", set(meta["full_a10_no2_ids"]), round(meta["a10_area_km2"], 3)),
        ("s100_plus_border_50m", set(meta["s100_border50_no2_ids"]), round(meta["s100_area_km2"], 3)),
        ("outer_a10_gt_50m", set(meta["outer_a10_gt50_no2_ids"]), round(meta["outer_a10_area_km2"], 3)),
    ]

    zes_ant_months = tuple(str(p) for p in pd.period_range("2023-07", "2024-12", freq="M"))
    year2025_months = tuple(str(p) for p in pd.period_range("2025-01", "2025-12", freq="M"))

    sdid_specs = [
        ("ams_2022_hgv_euro6_benchmark", "pan_european_urban_non_lez", "ratified_2019_2024", eu_pool_2022, "2022-01-01", "2022-01-01", "2019-01-01", "2024-12-31", (), True),
        ("ams_2025_pkg_ratified_2025", "pan_european_urban_non_zes2025", "ratified_2022_2025", eu_pool_2025, "2025-01-01", "2025-01-01", "2022-01-01", "2025-12-31", (), True),
        ("ams_2025_pkg_ratified_non_nl", "pan_european_non_nl_only", "ratified_2022_2025", eu_pool_non_nl, "2025-01-01", "2025-01-01", "2022-01-01", "2025-12-31", (), True),
        ("ams_2025_pkg_ratified_wn_eu", "western_northern_eu_non_zes2025", "ratified_2022_2025", wn_pool_2025, "2025-01-01", "2025-01-01", "2022-01-01", "2025-12-31", (), True),
        ("ams_2025_pkg_ratified_excl_ant", "pan_european_urban_non_zes2025", "ratified_2022_2025", eu_pool_2025, "2025-01-01", "2023-07-01", "2022-01-01", "2025-12-31", zes_ant_months, True),
        ("ams_2025_pkg_provisional_2025_2026", "pan_european_urban_non_zes2025", "ratified_plus_provisional_2022_2026", eu_pool_2025, "2025-01-01", "2025-01-01", "2022-01-01", EXTENDED_END, (), False),
        ("ams_2025_pkg_provisional_non_nl", "pan_european_non_nl_only", "ratified_plus_provisional_2022_2026", eu_pool_non_nl, "2025-01-01", "2025-01-01", "2022-01-01", EXTENDED_END, (), False),
        ("ams_2025_pkg_provisional_wn_eu", "western_northern_eu_non_zes2025", "ratified_plus_provisional_2022_2026", wn_pool_2025, "2025-01-01", "2025-01-01", "2022-01-01", EXTENDED_END, (), False),
        ("ams_2025_pkg_year2_2026_prov", "pan_european_urban_non_zes2025", "provisional_year2_2026", eu_pool_2025, "2026-01-01", "2025-01-01", "2022-01-01", EXTENDED_END, year2025_months, False),
    ]

    split_rows: list[dict[str, Any]] = []
    for exp_id, pool_tag, scope, don_df, enf_d, pre_c, w_s, w_e, excl_m, rat_only in sdid_specs:
        dn_use = (
            don_df[don_df["is_ratified"] & (pd.to_datetime(don_df["date"]) <= pd.Timestamp(RATIFIED_CUTOFF_DATE))].copy()
            if (rat_only and "is_ratified" in don_df.columns)
            else don_df.copy()
        )
        req_months = tuple(_expected_months(w_s, w_e, enf_d, exclude_months=excl_m))
        dn_st_log = _weather_normalize_station_monthly(
            df=dn_use, pollutant="no2_ug_m3", pre_cutoff_date=pre_c, win_start=w_s, win_end=w_e,
            required_months=req_months, log_scale=True, site_class_filter=None, strict_100pct_balance=True, max_workers=6,
        )
        dn_st_lvl = _weather_normalize_station_monthly(
            df=dn_use, pollutant="no2_ug_m3", pre_cutoff_date=pre_c, win_start=w_s, win_end=w_e,
            required_months=req_months, log_scale=False, site_class_filter=None, strict_100pct_balance=True, max_workers=6,
        )
        for zname, zids, zarea in zones:
            tr_sub = ams_ext[ams_ext["station_id"].isin(zids)].copy()
            tr_key = f"amsterdam_{zname}"
            tr_sub["city"] = tr_key
            r, _ = _run_sdid_spec(
                exp_id=exp_id, pool_tag=pool_tag, data_status_scope=scope,
                tr_key=tr_key, tr_df=tr_sub, don_df=don_df,
                poll="no2_ug_m3", sc_lbl="all_sites", sc_filt=None,
                enf_date=enf_d, pre_cutoff=pre_c, w_start=w_s, w_end=w_e,
                exclude_months=excl_m, ratified_only=rat_only, n_boot_stage12=n_boot_stage12,
                precomputed_dn_st_log=dn_st_log, precomputed_dn_st_lvl=dn_st_lvl,
            )
            if r is not None:
                r["treated_station_ids"] = ",".join(sorted(zids))
                split_rows.append(_attach_amsterdam_2025_metadata_and_mde(r, zone_footprint=zname, zone_area_km2=zarea))

    # Direct within-A10 differential: S100 (dual shock) minus Outer-A10 (Euro 5+ diesel-car only)
    full_a10_ids = set(meta["full_a10_no2_ids"])
    within_contrasts = [
        ("s100_vs_outer_a10_diff", set(meta["s100_no2_ids"]), set(meta["outer_a10_no2_ids"]), round(meta["s100_area_km2"], 3)),
        ("s100_border50_vs_outer_gt50_diff", set(meta["s100_border50_no2_ids"]), set(meta["outer_a10_gt50_no2_ids"]), round(meta["s100_area_km2"], 3)),
    ]
    for exp_id, scope, w_s, w_e, rat_only in [
        ("ams_2025_pkg_ratified_2025", "ratified_2022_2025", "2022-01-01", "2025-12-31", True),
        ("ams_2025_pkg_provisional_2025_2026", "ratified_plus_provisional_2022_2026", "2022-01-01", EXTENDED_END, False),
    ]:
        ams_use = (
            ams_ext[ams_ext["is_ratified"] & (pd.to_datetime(ams_ext["date"]) <= pd.Timestamp(RATIFIED_CUTOFF_DATE))].copy()
            if rat_only
            else ams_ext.copy()
        )
        ams_use = ams_use[ams_use["station_id"].isin(full_a10_ids) & (ams_use["no2_ug_m3"] > 0)].copy()
        ams_use["no2_log_tmp"] = np.log(ams_use["no2_ug_m3"])

        wn_lvl = _dml_weather_normalize_panel(
            ams_use, pollutant="no2_ug_m3", win_start=w_s, win_end=w_e,
            phase_indicators=[("is_post", "2025-01-01", w_e)],
            min_pre_days=150, min_post_days=120, pre_cutoff="2025-01-01", post_start="2025-01-01",
        )
        wn_log = _dml_weather_normalize_panel(
            ams_use, pollutant="no2_log_tmp", win_start=w_s, win_end=w_e,
            phase_indicators=[("is_post", "2025-01-01", w_e)],
            min_pre_days=150, min_post_days=120, pre_cutoff="2025-01-01", post_start="2025-01-01",
        )
        for z_lbl, tr_ids, ct_ids, zarea in within_contrasts:
            pair_lvl = wn_lvl[wn_lvl["station_id"].isin(tr_ids | ct_ids)].copy()
            pair_lvl["ym_city"] = "amsterdam_" + pair_lvl["date"].dt.to_period("M").astype(str)
            pair_lvl["is_post"] = (pair_lvl["date"] >= pd.Timestamp("2025-01-01")).astype(float)
            pair_lvl["treat_x_post"] = pair_lvl["station_id"].isin(tr_ids).astype(float) * pair_lvl["is_post"]
            res_lvl = twfe_clustered_did(pair_lvl, "y_weather_norm", ["treat_x_post"])
            webb_lvl = webb_wild_cluster_bootstrap_did(pair_lvl, y_col="y_weather_norm", treat_col="treat_x_post", n_boot=1999, seed=42)
            p_ct_lvl = float(conley_taber_small_control_did(pair_lvl, tr_ids, ct_ids))

            pair_log = wn_log[wn_log["station_id"].isin(tr_ids | ct_ids)].copy()
            pair_log["ym_city"] = "amsterdam_" + pair_log["date"].dt.to_period("M").astype(str)
            pair_log["is_post"] = (pair_log["date"] >= pd.Timestamp("2025-01-01")).astype(float)
            pair_log["treat_x_post"] = pair_log["station_id"].isin(tr_ids).astype(float) * pair_log["is_post"]
            res_log = twfe_clustered_did(pair_log, "y_weather_norm", ["treat_x_post"])
            webb_log = webb_wild_cluster_bootstrap_did(pair_log, y_col="y_weather_norm", treat_col="treat_x_post", n_boot=1999, seed=42)
            p_ct_log = float(conley_taber_small_control_did(pair_log, tr_ids, ct_ids))

            pre_tr = float(pair_lvl.loc[pair_lvl["station_id"].isin(tr_ids) & (pair_lvl["is_post"] == 0.0), "y_raw"].mean())
            est_lvl = float(res_lvl["params"]["treat_x_post"])
            est_log = float(res_log["params"]["treat_x_post"])

            row_diff = {
                "experiment": exp_id,
                "estimator": "within_a10_s100_vs_outer_did",
                "donor_pool": "outer_a10_stations_inside_a10",
                "data_status_scope": scope,
                "treated_city": f"amsterdam_{z_lbl}",
                "treated_station_ids": ",".join(sorted(tr_ids)),
                "pollutant": "no2_ug_m3",
                "site_class": "all_sites",
                "enforcement_date": "2025-01-01",
                "pre_cutoff_date": "2025-01-01",
                "window": f"{w_s}..{w_e}",
                "n_donors": len(ct_ids),
                "n_treated_stations": len(tr_ids),
                "pre_treated_mean": pre_tr,
                "tau_sdid_log": est_log,
                "pct_sdid_log": float(100.0 * (np.exp(est_log) - 1.0)),
                "se_fp_log": float(res_log["se"]["treat_x_post"]),
                "p_fp_t_log": float(res_log["pvalues"]["treat_x_post"]),
                "p_fp_perm_log": float(p_ct_log),
                "ci_low_fp_log": float(res_log["ci_low"]["treat_x_post"]),
                "ci_high_fp_log": float(res_log["ci_high"]["treat_x_post"]),
                "p_webb_wcr": float(webb_log["p_webb_wcr"]),
                "p_conley_taber": float(p_ct_log),
                "tau_sdid_lvl": est_lvl,
                "pct_sdid_lvl": (100.0 * est_lvl / pre_tr) if pre_tr > 0 else float("nan"),
                "se_fp_lvl": float(res_lvl["se"]["treat_x_post"]),
                "p_fp_t_lvl": float(res_lvl["pvalues"]["treat_x_post"]),
                "p_webb_wcr_lvl": float(webb_lvl["p_webb_wcr"]),
                "p_conley_taber_lvl": float(p_ct_lvl),
                "ci_low_95_lvl": float(res_lvl["ci_low"]["treat_x_post"]),
                "ci_high_95_lvl": float(res_lvl["ci_high"]["treat_x_post"]),
            }
            split_rows.append(_attach_amsterdam_2025_metadata_and_mde(row_diff, zone_footprint=z_lbl, zone_area_km2=zarea))

    split_df = pd.DataFrame(split_rows)
    split_df.to_csv(OUTPUT_TABLES_DIR / "amsterdam_2025_s100_a10_split.csv", index=False)
    print(f"[] Saved amsterdam_2025_s100_a10_split.csv ({len(split_df)} rows).", flush=True)
    return cls_df, split_df


# ---------------------------------------------------------------------------
# Part 4: London Wave 3 2025-2026 Dynamic AQ & 2025 DfT Traffic Reconciliation
# ---------------------------------------------------------------------------


def _compute_dft_traffic_reconciliation_table() -> pd.DataFrame:
    """Extract 2024 vs 2022 and 2025 vs 2022 DfT traffic DiD and implied NOx/NO2 predictions."""
    dft_path = OUTPUT_TABLES_DIR / "london_multiwave_traffic_dft.csv"
    if not dft_path.exists():
        return pd.DataFrame()
    dft = pd.read_csv(dft_path)
    sub = dft[
        dft["wave_comparison"].isin(["wave3_outer_2024_vs_2022", "wave3_outer_2025_vs_2022"])
        & dft["target_ring"].isin(["outer_2023", "all_inside_ulez"])
        & dft["slice"].isin(["automatic_counter_both_years", "manual_count_both_years", "all_balanced"])
        & dft["vehicle_class"].isin(["cars_and_taxis", "lgv_vans", "hgv_3plus_axle", "all_motor_vehicles"])
    ].copy()

    rec_rows: list[dict[str, Any]] = []
    for (w_comp, sl, ring), grp in sub.groupby(["wave_comparison", "slice", "target_ring"]):
        by_vc = grp.set_index("vehicle_class")
        car_pct = float(by_vc.loc["cars_and_taxis", "did_exact_pct"]) if "cars_and_taxis" in by_vc.index else np.nan
        lgv_pct = float(by_vc.loc["lgv_vans", "did_exact_pct"]) if "lgv_vans" in by_vc.index else np.nan
        hgv3_pct = float(by_vc.loc["hgv_3plus_axle", "did_exact_pct"]) if "hgv_3plus_axle" in by_vc.index else np.nan
        all_pct = float(by_vc.loc["all_motor_vehicles", "did_exact_pct"]) if "all_motor_vehicles" in by_vc.index else np.nan
        car_raw = float(by_vc.loc["cars_and_taxis", "target_exact_pct_change"]) if "cars_and_taxis" in by_vc.index else np.nan
        lgv_raw = float(by_vc.loc["lgv_vans", "target_exact_pct_change"]) if "lgv_vans" in by_vc.index else np.nan
        hgv3_raw = float(by_vc.loc["hgv_3plus_axle", "target_exact_pct_change"]) if "hgv_3plus_axle" in by_vc.index else np.nan
        n_tr = int(by_vc.loc["cars_and_taxis", "n_links_target"]) if "cars_and_taxis" in by_vc.index else 0
        n_ct = int(by_vc.loc["cars_and_taxis", "n_links_control"]) if "cars_and_taxis" in by_vc.index else 0

        # Fleet-NOx-share-weighted predicted traffic-volume NOx change (pure volume channel, holding fleet emission factor fixed)
        pred_nox_did_pct = (
            LONDON_ROAD_NOX_SHARES["cars_and_taxis"] * (car_pct if np.isfinite(car_pct) else 0.0)
            + LONDON_ROAD_NOX_SHARES["lgv_vans"] * (lgv_pct if np.isfinite(lgv_pct) else 0.0)
            + LONDON_ROAD_NOX_SHARES["hgv_3plus_axle"] * (hgv3_pct if np.isfinite(hgv3_pct) else 0.0)
        )
        pred_nox_raw_pct = (
            LONDON_ROAD_NOX_SHARES["cars_and_taxis"] * (car_raw if np.isfinite(car_raw) else 0.0)
            + LONDON_ROAD_NOX_SHARES["lgv_vans"] * (lgv_raw if np.isfinite(lgv_raw) else 0.0)
            + LONDON_ROAD_NOX_SHARES["hgv_3plus_axle"] * (hgv3_raw if np.isfinite(hgv3_raw) else 0.0)
        )
        rec_rows.append(
            {
                "experiment": f"dft_traffic_reconciliation_{w_comp}_{sl}_{ring}",
                "estimator": "dft_traffic_benchmark",
                "donor_pool": f"dft_{sl}_outer_5_15km",
                "data_status_scope": "ratified_dft_aadf",
                "treated_city": f"london_{ring}",
                "pollutant": "traffic_implied_nox_no2",
                "site_class": sl,
                "window": w_comp,
                "n_donors": n_ct,
                "n_treated_stations": n_tr,
                "dft_cars_did_pct": car_pct,
                "dft_lgv_did_pct": lgv_pct,
                "dft_hgv3_did_pct": hgv3_pct,
                "dft_all_veh_did_pct": all_pct,
                "dft_cars_raw_pct": car_raw,
                "dft_lgv_raw_pct": lgv_raw,
                "dft_hgv3_raw_pct": hgv3_raw,
                "predicted_road_nox_from_did_pct": pred_nox_did_pct,
                "predicted_road_nox_from_raw_pct": pred_nox_raw_pct,
                "predicted_roadside_no2_from_did_pct": pred_nox_did_pct * URBAN_NOX_TO_NO2_ELASTICITY_ROADSIDE,
                "predicted_allsites_no2_from_did_pct": pred_nox_did_pct * URBAN_NOX_TO_NO2_ELASTICITY_ALLSITES,
                "small_control_flag": bool(n_ct <= 5),
            }
        )
    return pd.DataFrame(rec_rows)


def run_london_w3_lag_2025_2026(
    lon_ext: pd.DataFrame,
    uk_donors: pd.DataFrame,
    uk_donors_pure: pd.DataFrame,
    eu_pool_uk: pd.DataFrame,
    n_boot_stage12: int = 120,
) -> pd.DataFrame:
    """Evaluate London Wave 3 2025-2026 dynamic AQ effects and reconcile with 2025 DfT traffic."""
    print("\n[Task 5] Running London Wave 3 2025-2026 dynamic AQ & DfT reconciliation...", flush=True)
    rows: list[dict[str, Any]] = []

    WAVE3_ANT = tuple(str(p) for p in pd.period_range("2022-11", "2023-08", freq="M"))
    all_post_months = [str(p) for p in pd.period_range("2023-09", "2026-11", freq="M")]

    def _excl_except(keep_post_start: str, keep_post_end: str) -> tuple[str, ...]:
        keep = set(str(p) for p in pd.period_range(keep_post_start, keep_post_end, freq="M"))
        return tuple(sorted(set(WAVE3_ANT) | (set(all_post_months) - keep)))

    # --- A. Within-city London Wave 3 Dynamic Horizons (2021-11..2022-10 clean pre vs post horizons) ---
    horizon_defs = [
        ("pooled_ratified_2023_2025", "2023-08-29", "2025-12-31", "ratified"),
        ("pooled_provisional_2023_2026", "2023-08-29", EXTENDED_END, "ratified_plus_provisional"),
        ("year1_2023_09_2024_08", "2023-09-01", "2024-08-31", "ratified"),
        ("year2_2024_09_2025_08", "2024-09-01", "2025-08-31", "ratified"),
        ("year3_2025_09_2026_11", "2025-09-01", EXTENDED_END, "provisional"),
        ("cal_2024_ratified", "2024-01-01", "2024-12-31", "ratified"),
        ("cal_2025_ratified", "2025-01-01", "2025-12-31", "ratified"),
        ("cal_2026_provisional", "2026-01-01", EXTENDED_END, "provisional"),
    ]

    for poll in ("no2_ug_m3", "nox_ug_m3", "no_ug_m3", "o3_ug_m3", "ox_ppb", "pm25_ug_m3", "pm10_ug_m3"):
        wn = _dml_weather_normalize_panel(
            lon_ext, pollutant=poll, win_start="2021-11-01", win_end=EXTENDED_END,
            phase_indicators=[
                ("is_ant", "2022-11-25", "2023-08-28"),
                ("is_post_y1", "2023-08-29", "2024-08-31"),
                ("is_post_y2", "2024-09-01", "2025-12-31"),
                ("is_post_y3", "2026-01-01", EXTENDED_END),
            ],
            min_pre_days=180, min_post_days=240, pre_cutoff="2022-11-01", post_start="2023-08-29",
        )
        if wn.empty:
            continue
        for zone_lbl, tr_zones in [
            ("london_outer_2023", ["outer_2023"]),
            ("london_all_inside_2023", ["central_2019", "inner_2021", "outer_2023"]),
        ]:
            for sc_lbl, sc_filt in [("all_sites", None), ("roadside_kerbside", "roadside_kerbside")]:
                if poll in ("o3_ug_m3", "ox_ppb", "pm25_ug_m3", "pm10_ug_m3") and sc_filt is not None:
                    continue
                sub = wn if sc_filt is None else wn[wn["site_class"] == sc_filt].copy()
                tr_ids = set(sub.loc[sub["wave_zone"].isin(tr_zones), "station_id"])
                ctrl_4_15 = set(
                    sub.loc[(sub["wave_zone"] == "outside_0_15km") & (sub["signed_dist_2023_km"] >= 4.0), "station_id"]
                )
                if len(tr_ids) < 2 or len(ctrl_4_15) < 2:
                    continue
                h_res = run_dynamic_horizon_did(
                    sub, tr_ids, ctrl_4_15,
                    pre_start_date="2021-11-01", pre_end_date="2022-10-31",
                    horizon_windows=horizon_defs, city_label="london", n_boot_webb=1999,
                )
                for hr in h_res:
                    rows.append(
                        {
                            "experiment": f"within_city_w3_{hr['horizon']}",
                            "estimator": "within_city_donut_did",
                            "donor_pool": "outer_4_15km_donut",
                            "data_status_scope": hr["data_status"],
                            "treated_city": zone_lbl,
                            "pollutant": poll,
                            "site_class": sc_lbl,
                            "enforcement_date": "2023-08-29",
                            "pre_cutoff_date": "2022-11-01",
                            "window": hr["horizon_window"],
                            "n_donors": int(hr["n_control"]),
                            "n_treated_stations": int(hr["n_treated"]),
                            "pre_treated_mean": float(hr["pre_treated_mean"]),
                            "tau_sdid_lvl": float(hr["did_est"]),
                            "pct_sdid_lvl": float(hr["pct_of_pre_mean"]),
                            "se_fp_lvl": float(hr["se_cluster"]),
                            "p_fp_t_lvl": float(hr["p_value"]),
                            "p_webb_wcr": float(hr["p_value_webb_wcr"]),
                            "p_conley_taber": float(hr["p_value_conley_taber"]),
                            "ci_low_95_lvl": float(hr["ci_low_95"]),
                            "ci_high_95_lvl": float(hr["ci_high_95"]),
                            "small_control_flag": bool(hr["small_control_flag"]),
                        }
                    )

    # --- B. Cross-City SDID Dynamic Horizons (UK non-charging-CAZ & Pan-European urban non-LEZ) ---
    lon_outer = lon_ext[lon_ext["wave_zone"] == "outer_2023"].copy()
    lon_outer["city"] = "london_outer_2023"
    lon_all_in = lon_ext[lon_ext["wave_zone"].isin(["central_2019", "inner_2021", "outer_2023"])].copy()
    lon_all_in["city"] = "london_all_inside_2023"

    sdid_horizons = [
        ("w3_pooled_ratified_2023_2025", "ratified_2021_2025", "2025-12-31", WAVE3_ANT, True),
        ("w3_pooled_provisional_2023_2026", "ratified_plus_provisional_2021_2026", EXTENDED_END, WAVE3_ANT, False),
        ("w3_year1_2023_09_2024_08", "ratified_year1", "2024-08-31", _excl_except("2023-09", "2024-08"), True),
        ("w3_year2_2024_09_2025_08", "ratified_year2", "2025-08-31", _excl_except("2024-09", "2025-08"), True),
        ("w3_year3_2025_09_2026_11", "provisional_year3", EXTENDED_END, _excl_except("2025-09", "2026-11"), False),
        ("w3_cal_2024_ratified", "ratified_cal_2024", "2024-12-31", _excl_except("2024-01", "2024-12"), True),
        ("w3_cal_2025_ratified", "ratified_cal_2025", "2025-12-31", _excl_except("2025-01", "2025-12"), True),
        ("w3_cal_2026_provisional", "provisional_cal_2026", EXTENDED_END, _excl_except("2026-01", "2026-11"), False),
    ]

    for pool_tag, don_df in [
        ("uk_non_charging_caz", uk_donors),
        ("pan_european_urban_non_lez", eu_pool_uk),
    ]:
        for tr_key, tr_df in [("london_outer_2023", lon_outer), ("london_all_inside_2023", lon_all_in)]:
            for h_id, status_scope, w_end, excl_m, rat_only in sdid_horizons:
                polls = (
                    ["no2_ug_m3", "nox_ug_m3", "no_ug_m3", "o3_ug_m3", "ox_ppb", "pm25_ug_m3", "pm10_ug_m3"]
                    if h_id in ("w3_pooled_ratified_2023_2025", "w3_pooled_provisional_2023_2026", "w3_cal_2024_ratified", "w3_cal_2025_ratified")
                    else ["no2_ug_m3", "nox_ug_m3", "no_ug_m3"]
                )
                for poll in polls:
                    sc_list = (
                        [("all_sites", None), ("roadside_kerbside", "roadside_kerbside"), ("urban_background", "urban_background")]
                        if poll in ("no2_ug_m3", "no_ug_m3") and h_id in ("w3_pooled_ratified_2023_2025", "w3_pooled_provisional_2023_2026", "w3_cal_2024_ratified", "w3_cal_2025_ratified", "w3_cal_2026_provisional")
                        else [("all_sites", None)]
                    )
                    for sc_lbl, sc_filt in sc_list:
                        r, _ = _run_sdid_spec(
                            exp_id=h_id, pool_tag=pool_tag, data_status_scope=status_scope,
                            tr_key=tr_key, tr_df=tr_df, don_df=don_df,
                            poll=poll, sc_lbl=sc_lbl, sc_filt=sc_filt,
                            enf_date="2023-08-29", pre_cutoff="2022-11-01",
                            w_start="2021-11-01", w_end=w_end, exclude_months=excl_m,
                            ratified_only=rat_only, n_boot_stage12=n_boot_stage12,
                        )
                        if r is not None:
                            rows.append(r)

    # Also add UK pure donor sensitivity for pooled ratified & Calendar 2025
    for tr_key, tr_df in [("london_outer_2023", lon_outer), ("london_all_inside_2023", lon_all_in)]:
        for h_id, status_scope, w_end, excl_m, rat_only in [
            ("w3_pooled_ratified_2023_2025", "ratified_2021_2025", "2025-12-31", WAVE3_ANT, True),
            ("w3_cal_2025_ratified", "ratified_cal_2025", "2025-12-31", _excl_except("2025-01", "2025-12"), True),
            ("w3_pooled_provisional_2023_2026", "ratified_plus_provisional_2021_2026", EXTENDED_END, WAVE3_ANT, False),
        ]:
            for poll in ("no2_ug_m3", "no_ug_m3"):
                r, _ = _run_sdid_spec(
                    exp_id=h_id, pool_tag="uk_pure_no_defra_cap", data_status_scope=status_scope,
                    tr_key=tr_key, tr_df=tr_df, don_df=uk_donors_pure,
                    poll=poll, sc_lbl="all_sites", sc_filt=None,
                    enf_date="2023-08-29", pre_cutoff="2022-11-01",
                    w_start="2021-11-01", w_end=w_end, exclude_months=excl_m,
                    ratified_only=rat_only, n_boot_stage12=n_boot_stage12,
                )
                if r is not None:
                    rows.append(r)

    aq_df = pd.DataFrame(rows)
    dft_rec = _compute_dft_traffic_reconciliation_table()
    combined = pd.concat([aq_df, dft_rec], ignore_index=True)
    combined.to_csv(OUTPUT_TABLES_DIR / "london_w3_lag_2025_2026.csv", index=False)
    print(f"[Task 5] Saved london_w3_lag_2025_2026.csv ({len(combined)} rows: {len(aq_df)} AQ + {len(dft_rec)} DfT rec).", flush=True)
    return combined


# ---------------------------------------------------------------------------
# Part 5: Paris 2025-2026 Extension (Crit'Air 4 Extended + Crit'Air 3 Zero-Fine)
# ---------------------------------------------------------------------------


def run_paris_2025_2026_extension(
    par_ext: pd.DataFrame,
    fr_donors: pd.DataFrame,
    uk_donors_pure: pd.DataFrame,
    eu_donors: pd.DataFrame,
    n_boot_stage12: int = 120,
) -> pd.DataFrame:
    """Extend Paris Crit'Air 4 through 2025-2026 and test Jan 1, 2025 Crit'Air 3 zero-fine contrast."""
    print("\n[Task 3/Paris] Running Paris 2025-2026 ratified vs provisional extension & Crit'Air 3 contrast...", flush=True)
    par_in = par_ext[par_ext["signed_dist_km"] < 0.0].copy()
    par_in["city"] = "paris_inside"
    eu_pool_fr = _align_donor_pool([fr_donors, uk_donors_pure, eu_donors])

    specs = [
        ("paris_critair4_ext_ratified_2018_2025", "pan_european_urban_non_lez", "ratified_2018_2025", "2021-06-01", "2021-06-01", "2018-01-01", "2025-12-31", (), True),
        ("paris_critair4_ext_provisional_2018_2026", "pan_european_urban_non_lez", "ratified_plus_provisional_2018_2026", "2021-06-01", "2021-06-01", "2018-01-01", EXTENDED_END, (), False),
        ("paris_critair3_zerofine_ratified_2025", "pan_european_urban_non_lez", "ratified_2022_2025", "2025-01-01", "2025-01-01", "2022-01-01", "2025-12-31", (), True),
        ("paris_critair3_zerofine_prov_2025_2026", "pan_european_urban_non_lez", "ratified_plus_provisional_2022_2026", "2025-01-01", "2025-01-01", "2022-01-01", EXTENDED_END, (), False),
    ]
    rows: list[dict[str, Any]] = []
    for exp_id, pool_tag, status_scope, enf_d, pre_c, w_s, w_e, excl_m, rat_only in specs:
        for poll in ("no2_ug_m3", "no_ug_m3", "nox_ug_m3", "o3_ug_m3", "ox_ppb", "pm10_ug_m3"):
            r, _ = _run_sdid_spec(
                exp_id=exp_id, pool_tag=pool_tag, data_status_scope=status_scope,
                tr_key="paris_inside", tr_df=par_in, don_df=eu_pool_fr,
                poll=poll, sc_lbl="all_sites", sc_filt=None,
                enf_date=enf_d, pre_cutoff=pre_c, w_start=w_s, w_end=w_e,
                exclude_months=excl_m, ratified_only=rat_only, n_boot_stage12=n_boot_stage12,
            )
            if r is not None:
                rows.append(r)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUTPUT_TABLES_DIR / "paris_2025_2026_extension.csv", index=False)
    print(f"[Task 3/Paris] Saved paris_2025_2026_extension.csv ({len(out_df)} rows).", flush=True)
    return out_df


def run_ratified_temporal_checks_2025(
    lon_ext: pd.DataFrame,
    par_ext: pd.DataFrame,
    uk_donors: pd.DataFrame,
    uk_donors_pure: pd.DataFrame,
    fr_donors: pd.DataFrame,
    eu_donors: pd.DataFrame,
    n_boot_stage12: int = 500,
) -> pd.DataFrame:
    """Deterministically build Active Part A `outputs/tables/ratified_temporal_checks_2025.csv`.

    Strictly ratified <= 2025-12-31 rows only (zero provisional 2026 NRT rows per Waiver W-1):
      1. London Wave 3 Outer pooled ratified 2023-2025 (UK non-charging-CAZ, NO2 all_sites)
      2. London Wave 3 Outer pooled ratified 2023-2025 (Pan-European urban non-LEZ, NO2 all_sites)
      3. Paris Crit'Air 3 zero-fine ratified 2025 (Pan-European urban non-LEZ, NO2 all_sites)
    """
    print("\n[Ratified 2025] Generating strictly ratified <=2025-12-31 temporal checks (Table S6c Panel B)...", flush=True)
    wave3_ant = tuple(str(p) for p in pd.period_range("2022-11", "2023-08", freq="M"))
    lon_outer = lon_ext[lon_ext["wave_zone"] == "outer_2023"].copy()
    lon_outer["city"] = "london_outer_2023"
    par_in = par_ext[par_ext["signed_dist_km"] < 0.0].copy()
    par_in["city"] = "paris_inside"

    eu_pool_uk = _align_donor_pool([uk_donors_pure, eu_donors])
    eu_pool_fr = _align_donor_pool([fr_donors, uk_donors_pure, eu_donors])

    specs = [
        (
            "w3_pooled_ratified_2023_2025",
            "uk_non_charging_caz",
            "ratified_2021_2025",
            "london_outer_2023",
            lon_outer,
            uk_donors,
            "2023-08-29",
            "2022-11-01",
            "2021-11-01",
            RATIFIED_CUTOFF_DATE,
            wave3_ant,
            "london_w3_lag_2025_2026.csv",
        ),
        (
            "w3_pooled_ratified_2023_2025",
            "pan_european_urban_non_lez",
            "ratified_2021_2025",
            "london_outer_2023",
            lon_outer,
            eu_pool_uk,
            "2023-08-29",
            "2022-11-01",
            "2021-11-01",
            RATIFIED_CUTOFF_DATE,
            wave3_ant,
            "london_w3_lag_2025_2026.csv",
        ),
        (
            "paris_critair3_zerofine_ratified_2025",
            "pan_european_urban_non_lez",
            "ratified_2022_2025",
            "paris_inside",
            par_in,
            eu_pool_fr,
            "2025-01-01",
            "2025-01-01",
            "2022-01-01",
            RATIFIED_CUTOFF_DATE,
            (),
            "paris_2025_2026_extension.csv",
        ),
    ]

    rows: list[dict[str, Any]] = []
    for (
        exp_id,
        pool_tag,
        status_scope,
        tr_key,
        tr_df,
        don_df,
        enf_d,
        pre_c,
        w_s,
        w_e,
        excl_m,
        src_tbl,
    ) in specs:
        r, _ = _run_sdid_spec(
            exp_id=exp_id,
            pool_tag=pool_tag,
            data_status_scope=status_scope,
            tr_key=tr_key,
            tr_df=tr_df,
            don_df=don_df,
            poll="no2_ug_m3",
            sc_lbl="all_sites",
            sc_filt=None,
            enf_date=enf_d,
            pre_cutoff=pre_c,
            w_start=w_s,
            w_end=w_e,
            exclude_months=excl_m,
            ratified_only=True,
            n_boot_stage12=n_boot_stage12,
        )
        if r is not None:
            r["source_table"] = src_tbl
            r["ratified_cutoff_date"] = RATIFIED_CUTOFF_DATE
            r["contains_provisional_2026"] = False
            rows.append(r)

    out_df = pd.DataFrame(rows)
    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUTPUT_TABLES_DIR / "ratified_temporal_checks_2025.csv", index=False)
    print(f"[Ratified 2025] Saved ratified_temporal_checks_2025.csv ({len(out_df)} strictly ratified rows).", flush=True)
    return out_df


# ---------------------------------------------------------------------------
# Coverage Summary & Main Entrypoint
# ---------------------------------------------------------------------------


def build_temporal_coverage_summary(panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Export ratified vs provisional temporal coverage table across all panels (2016-2026)."""
    rows: list[dict[str, Any]] = []
    for name, df in panels.items():
        if df is None or df.empty:
            continue
        d = pd.to_datetime(df["date"])
        is_rat = df["is_ratified"].astype(bool) if "is_ratified" in df.columns else (d <= pd.Timestamp(RATIFIED_CUTOFF_DATE))
        d_rat = d[is_rat]
        d_prov = d[~is_rat]
        rows.append(
            {
                "panel_name": name,
                "n_cities": int(df["city"].nunique()) if "city" in df.columns else 1,
                "n_stations": int(df["station_id"].nunique()),
                "total_station_days": int(len(df)),
                "first_date": str(d.min().date()),
                "last_date": str(d.max().date()),
                "ratified_station_days": int(is_rat.sum()),
                "ratified_first_date": str(d_rat.min().date()) if not d_rat.empty else "",
                "ratified_last_date": str(d_rat.max().date()) if not d_rat.empty else "",
                "provisional_station_days": int((~is_rat).sum()),
                "provisional_first_date": str(d_prov.min().date()) if not d_prov.empty else "",
                "provisional_last_date": str(d_prov.max().date()) if not d_prov.empty else "",
                "n_days_no2": int(df["no2_ug_m3"].notna().sum()) if "no2_ug_m3" in df.columns else 0,
                "n_days_no": int(df["no_ug_m3"].notna().sum()) if "no_ug_m3" in df.columns else 0,
                "n_days_o3": int(df["o3_ug_m3"].notna().sum()) if "o3_ug_m3" in df.columns else 0,
                "n_days_ox": int(df["ox_ppb"].notna().sum()) if "ox_ppb" in df.columns else 0,
                "n_days_pm10": int(df["pm10_ug_m3"].notna().sum()) if "pm10_ug_m3" in df.columns else 0,
                "has_2016_2017_backfill": bool((d.dt.year <= 2017).any()),
                "has_2025_ratified": bool(((d.dt.year == 2025) & is_rat).any()),
                "has_2026_provisional": bool(((d.dt.year == 2026) & (~is_rat)).any()),
            }
        )
    cov_df = pd.DataFrame(rows)
    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    cov_df.to_csv(OUTPUT_TABLES_DIR / "temporal_extension_coverage_2016_2026.csv", index=False)
    return cov_df


def run_all_temporal_extensions(
    n_boot_stage12: int = 120,
    force_refresh: bool = False,
    only: str = "all",
) -> dict[str, pd.DataFrame]:
    """Run complete ingestion and econometric pipeline (Tasks 1-5)."""
    # Task 1 & 3: Backfill to 2016-01-01 & extend through 2026-11-30 with ratified/provisional flags
    lon_ext = ingest_london_extended_2016_2026(start_date=BACKFILL_START, end_date=EXTENDED_END, force_refresh=force_refresh)
    par_ext = ingest_paris_extended(start_date=BACKFILL_START, end_date=EXTENDED_END, force_refresh=force_refresh)
    ams_ext = ingest_amsterdam_extended(start_date="2019-01-01", end_date=EXTENDED_END, force_refresh=force_refresh)
    uk_donors = ingest_uk_donors_extended(start_date=BACKFILL_START, end_date=EXTENDED_END, force_refresh=force_refresh)
    fr_donors = ingest_fr_donors_extended(start_date=BACKFILL_START, end_date=EXTENDED_END, force_refresh=force_refresh)
    nl_donors = ingest_nl_donors_extended(start_date=BACKFILL_START, end_date=EXTENDED_END, force_refresh=force_refresh)
    eu_donors = ingest_eu_donors_extended(start_date=BACKFILL_START, end_date=EXTENDED_END, force_refresh=force_refresh)

    uk_donors = uk_donors[uk_donors["city"].isin(UK_DONOR_CITIES.keys())].copy()
    uk_donors_pure = uk_donors[~uk_donors["city"].isin(UK_DEFRA_CAP_FLAGGED_CITIES)].copy()
    eu_pool_uk = _align_donor_pool([uk_donors_pure, eu_donors])

    cov_df = build_temporal_coverage_summary(
        {
            "london_treated_2016_2026": lon_ext,
            "paris_treated_2016_2026": par_ext,
            "amsterdam_treated_2019_2026": ams_ext,
            "donors_uk_2016_2026": uk_donors,
            "donors_fr_2016_2026": fr_donors,
            "donors_nl_2016_2026": nl_donors,
            "donors_eu_38city_2016_2026": eu_donors,
        }
    )
    print("\n=== TEMPORAL EXTENSION COVERAGE SUMMARY (2016-2026) ===", flush=True)
    print(cov_df[["panel_name", "n_cities", "n_stations", "first_date", "last_date", "ratified_last_date", "provisional_last_date", "n_days_no2", "n_days_o3"]].to_string(index=False), flush=True)

    out: dict[str, pd.DataFrame] = {"coverage": cov_df}
    selected = {s.strip() for s in str(only).split(",") if s.strip()}

    # Task 2: London Wave 1 Announcement + Launch (2016-2020)
    if "all" in selected or "wave1" in selected:
        w1_df, w1_es_df = run_wave1_anticipation_2016_2020(
            lon_ext=lon_ext, uk_donors=uk_donors, uk_donors_pure=uk_donors_pure,
            eu_pool_uk=eu_pool_uk, n_boot_stage12=n_boot_stage12,
        )
        out["wave1"] = w1_df
        out["wave1_es"] = w1_es_df

    # Task 4: Amsterdam 2025 policy package vs 2022 Euro 6+ HGV Null + S100 vs outer-A10 split
    if "all" in selected or "amsterdam" in selected:
        ams_df = run_amsterdam_zes_2025_2026(
            ams_ext=ams_ext, nl_donors=nl_donors, uk_donors_pure=uk_donors_pure,
            fr_donors=fr_donors, eu_donors=eu_donors, n_boot_stage12=n_boot_stage12,
        )
        out["amsterdam_zes"] = ams_df
    if "all" in selected or "amsterdam" in selected or "amsterdam_split" in selected:
        ams_cls, ams_split = run_amsterdam_2025_s100_a10_split(
            ams_ext=ams_ext, nl_donors=nl_donors, uk_donors_pure=uk_donors_pure,
            fr_donors=fr_donors, eu_donors=eu_donors, n_boot_stage12=n_boot_stage12,
        )
        out["amsterdam_station_classification"] = ams_cls
        out["amsterdam_s100_a10_split"] = ams_split

    # Task 5: London Wave 3 2025-2026 Dynamic AQ & DfT Traffic Reconciliation
    if "all" in selected or "london_w3" in selected:
        w3_df = run_london_w3_lag_2025_2026(
            lon_ext=lon_ext, uk_donors=uk_donors, uk_donors_pure=uk_donors_pure,
            eu_pool_uk=eu_pool_uk, n_boot_stage12=n_boot_stage12,
        )
        out["london_w3"] = w3_df

    # Task 3 Bonus: Paris 2025-2026 Extension & Crit'Air 3 Zero-Fine Contrast
    if "all" in selected or "paris" in selected:
        par_df = run_paris_2025_2026_extension(
            par_ext=par_ext, fr_donors=fr_donors, uk_donors_pure=uk_donors_pure,
            eu_donors=eu_donors, n_boot_stage12=n_boot_stage12,
        )
        out["paris_ext"] = par_df

    # Active Part A strictly ratified <= 2025-12-31 temporal checks (zero provisional 2026 rows)
    if "all" in selected or "ratified_2025" in selected or "london_w3" in selected or "paris" in selected:
        rat_df = run_ratified_temporal_checks_2025(
            lon_ext=lon_ext,
            par_ext=par_ext,
            uk_donors=uk_donors,
            uk_donors_pure=uk_donors_pure,
            fr_donors=fr_donors,
            eu_donors=eu_donors,
            n_boot_stage12=n_boot_stage12,
        )
        out["ratified_2025"] = rat_df

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Temporal Panel Extension (2016-2026).")
    parser.add_argument("--n-boot", type=int, default=500, help="Stage 1->2 block bootstrap replications.")
    parser.add_argument("--force-refresh", action="store_true", help="Ignore processed panel caches.")
    parser.add_argument("--only", default="all", help="Comma-separated stages: all,wave1,ratified_2025,amsterdam,amsterdam_split,london_w3,paris")
    args = parser.parse_args()
    run_all_temporal_extensions(n_boot_stage12=args.n_boot, force_refresh=args.force_refresh, only=args.only)


if __name__ == "__main__":
    main()
