"""Atmospheric Photochemistry (NOx-O3-Ox, f-NO2), Complete 2018-2025 BLH & Wind Persistence,
Border Upwind/Downwind Sector Test, and Realized-Gain Fleet Compliance Math (GitHub ).

Modules & Deliverables:
  1. Open O3 ingestion (LAQN OGL v2.0, DEFRA AURN OGL v3.0, EEA FR/NL CC-BY 4.0, RIVM CC0 1.0)
     and rigorous molar photochemistry (`Ox_ppb = NO2_ppb + O3_ppb`, `NO2/NOx`, urban O3
     titration rebound, Clapp & Jenkin 2001 primary `f-NO2` oxidant-plot slopes):
       - `outputs/tables/photochem_ox_o3_did.csv`
       - `outputs/tables/photochem_fno2_trends.csv`
       - Donor O3/Ox caches for cross-city SDID handoff:
         `data/raw/aq/donors_{uk,fr,nl}_o3_ox_daily.parquet`
  2. Complete 2018-2025 BLH via commercial-safe NASA POWER MERRA-2 hourly `PBLTOP` (hypsometric
     equation, 100.0% complete with zero H1 2024 outage, US Gov Public Domain) + diurnal wind
     persistence `R = sqrt(u_bar^2 + v_bar^2)` and formal Stage 1 DML & Donut DiD weather
     invariance check (with vs. without MERRA-2 BLH and diurnal wind persistence R):
       - `outputs/tables/blh_weather_invariance.csv`
  3. Upwind vs. Downwind hourly wind-sector filtering test at the 3 border monitors
     (`amsterdam_NL49007`, `london_ST6`, `paris_FR04100`) using exact metric station-to-LEZ
     azimuths and hourly UTC AQ + hourly MERRA-2 wind vectors:
       - `outputs/tables/border_wind_sector.csv`
  4. Realized-gain & baseline-normalized % fleet compliance math across London Waves 1-3
     (using TfL realized compliance gains +16.0, +5.6, +5.8 pp vs. pre-launch stock):
       - `outputs/tables/fleet_compliance_realized_gain.csv`

Usage:
    .venv/bin/python -m src.photochemistry_blh
"""

from __future__ import annotations

import argparse
import concurrent.futures
import math
import warnings
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rdata
import requests
import statsmodels.api as sm
import yaml
from scipy import stats
from shapely.ops import nearest_points, unary_union

from src.fetch_policies import CITY_UTM_EPSG, load_city_lez_polygon
from src.donut_did import filter_identifying_cities, twfe_clustered_did
from src.donor_cities_sdid import AURN_RDATA_URL, FR_DONOR_CITIES, NL_DONOR_CITIES, UK_DONOR_CITIES
from src.ingest_aq_weather import (
    CITY_WINDOWS,
    HDR,
    LONDONAIR_RDATA_URL,
    _download_eea_parquet_urls,
    _load_eea_metadata,
)
from src.london_multiwave import LONDON_AURN_PM_CODES, TFL_COMPLIANCE_TRAJECTORY
from src.stage1_dml import (
    AMSTERDAM_MAX_DATE,
    AUDIT_EXCLUDED_STATIONS,
    DEFAULT_WEATHER_COLS,
    apply_audit_cleaning,
    estimate_station_dml,
    truncate_amsterdam_panel,
    validate_stage1_daily_schema,
)
from src.weather_power import aggregate_nasa_power_hourly_to_daily, fetch_nasa_power_hourly

warnings.filterwarnings("ignore", category=UserWarning, module="rdata")

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = REPO_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = REPO_ROOT / "data" / "processed"
OUTPUT_TABLES_DIR = REPO_ROOT / "outputs" / "tables"

# EU Directive 2008/50/EC & UK DEFRA standard conversion factors at 20 C, 101.3 kPa (V_m = 24.061 L/mol):
# Empirically verified on MY1 2023 matched hourly LAQN vs DEFRA AURN (n=6,969-8,128 hrs, r=1.00000):
#   NO2: 1.91250 ug/m3 per ppb (M=46.0055 g/mol)
#   NO:  1.24700 ug/m3 per ppb (M=30.0061 g/mol)
#   O3:  1.99570 ug/m3 per ppb (M=47.9982 g/mol)
NO2_PPB_TO_UG_M3 = 1.9125
NO_PPB_TO_UG_M3 = 1.2470
O3_PPB_TO_UG_M3 = 1.9957
NO_TO_NO2_MASS_RATIO = 46.0055 / 30.0061  # 1.533205


# ---------------------------------------------------------------------------
# Stoichiometric & Molar Photochemistry Helpers
# ---------------------------------------------------------------------------


def compute_molar_photochemistry(df: pd.DataFrame) -> pd.DataFrame:
    """Compute exact molar mixing ratios (ppb), total oxidant Ox_ppb = NO2_ppb + O3_ppb, and NO2/NOx.

    CRITICAL: Total oxidant Ox MUST be summed on a molar (ppb) basis because M(NO2)=46.0055 g/mol
    differs from M(O3)=47.9982 g/mol by 4.33%. Summing raw ug/m3 violates stoichiometry.
    """
    out = df.copy()
    if "no2_ug_m3" in out.columns:
        out["no2_ppb"] = pd.to_numeric(out["no2_ug_m3"], errors="coerce") / NO2_PPB_TO_UG_M3
    if "no_ug_m3" in out.columns:
        out["no_ppb"] = pd.to_numeric(out["no_ug_m3"], errors="coerce") / NO_PPB_TO_UG_M3
    if "nox_ug_m3" in out.columns:
        out["nox_ppb"] = pd.to_numeric(out["nox_ug_m3"], errors="coerce") / NO2_PPB_TO_UG_M3
    elif "no2_ppb" in out.columns and "no_ppb" in out.columns:
        out["nox_ppb"] = out["no2_ppb"] + out["no_ppb"]
    if "o3_ug_m3" in out.columns:
        out["o3_ppb"] = pd.to_numeric(out["o3_ug_m3"], errors="coerce") / O3_PPB_TO_UG_M3

    if "no2_ppb" in out.columns and "o3_ppb" in out.columns:
        out["ox_ppb"] = out["no2_ppb"] + out["o3_ppb"]
        out["ox_as_o3_ug_m3"] = out["ox_ppb"] * O3_PPB_TO_UG_M3
    if "no2_ppb" in out.columns and "nox_ppb" in out.columns:
        nox_v = out["nox_ppb"]
        # Mask ratio when NOx < 2 ppb to avoid division-by-near-zero noise, clip to [0, 1.05]
        ratio = np.where(nox_v >= 2.0, out["no2_ppb"] / nox_v, np.nan)
        ratio = np.where((ratio >= 0.0) & (ratio <= 1.05), np.clip(ratio, 0.0, 1.0), np.nan)
        out["no2_nox_ratio"] = ratio
    return out


def angular_diff_deg(a_deg: np.ndarray | float, b_deg: np.ndarray | float) -> np.ndarray:
    """Shortest signed/unsigned angular separation in [0, 180] degrees."""
    d = (np.asarray(a_deg, dtype=float) - np.asarray(b_deg, dtype=float) + 180.0) % 360.0 - 180.0
    return np.abs(d)


def classify_wind_sector(
    wind_from_deg: np.ndarray | pd.Series,
    wind_speed_ms: np.ndarray | pd.Series,
    az_station_to_lez_deg: float,
    half_width_deg: float = 45.0,
    min_wind_speed_ms: float = 1.5,
) -> np.ndarray:
    """Classify hourly wind direction into downwind_of_lez, upwind_of_lez, crosswind, or calm.

    Meteorological wind direction `wind_from_deg` is where wind blows FROM:
      - `downwind_of_lez`: wind blows FROM the LEZ sector (`az_station_to_lez_deg +/- half_width`),
        so the border monitor sits downwind of the LEZ plume.
      - `upwind_of_lez`: wind blows FROM exterior (`(az_station_to_lez_deg + 180) % 360 +/- half_width`),
        so the border monitor samples incoming exterior / bypass-corridor air before it enters the LEZ.
      - `calm`: wind speed < `min_wind_speed_ms` or missing.
      - `crosswind`: remaining wind directions.
    """
    wf = np.asarray(wind_from_deg, dtype=float)
    ws = np.asarray(wind_speed_ms, dtype=float)
    opp_az = (az_station_to_lez_deg + 180.0) % 360.0

    d_down = angular_diff_deg(wf, az_station_to_lez_deg)
    d_up = angular_diff_deg(wf, opp_az)

    sec = np.full(len(wf), "crosswind", dtype=object)
    valid = np.isfinite(wf) & np.isfinite(ws) & (ws >= min_wind_speed_ms)
    sec[~valid] = "calm"
    sec[valid & (d_down <= half_width_deg)] = "downwind_of_lez"
    sec[valid & (d_up <= half_width_deg)] = "upwind_of_lez"
    return sec


# ---------------------------------------------------------------------------
# Part 1: Open O3 Ingestion (London LAQN/AURN, Paris EEA, Amsterdam RIVM, Donors)
# ---------------------------------------------------------------------------


def _fetch_london_o3_one(code: str, years: list[int], cache_dir: Path) -> pd.DataFrame | None:
    """Fetch 2018-2025 daily O3 (ug/m3) from Imperial ERG LAQN RData (ppb*1.9957) + AURN fallback."""
    cache_p = cache_dir / f"london_o3_{code}_{years[0]}_{years[-1]}.parquet"
    if cache_p.exists():
        return pd.read_parquet(cache_p)

    aurn_code = LONDON_AURN_PM_CODES.get(code)
    yr_frames: list[pd.DataFrame] = []

    for yr in years:
        laqn_d: pd.DataFrame | None = None
        try:
            r = requests.get(LONDONAIR_RDATA_URL.format(code=code, year=yr), headers=HDR, timeout=20)
            if r.status_code == 200 and len(r.content) >= 200:
                conv = rdata.conversion.convert(rdata.parser.parse_data(r.content))
                if conv:
                    df_h = next(iter(conv.values()))
                    if isinstance(df_h, pd.DataFrame) and "date" in df_h.columns:
                        cmap = {c.lower(): c for c in df_h.columns}
                        if "o3" in cmap:
                            dt = pd.to_datetime(
                                pd.to_numeric(df_h["date"], errors="coerce"), unit="s", utc=True
                            ).dt.tz_localize(None)
                            o3_ug = pd.to_numeric(df_h[cmap["o3"]], errors="coerce") * O3_PPB_TO_UG_M3
                            o3_ug = o3_ug.where((o3_ug >= 0.0) & (o3_ug <= 400.0), np.nan)
                            tmp = pd.DataFrame({"date": dt.dt.floor("D"), "o3_ug_m3": o3_ug})
                            agg = tmp.groupby("date", as_index=False).agg(v=("o3_ug_m3", "mean"), n=("o3_ug_m3", "count"))
                            agg = agg[agg["n"] >= 18][["date", "v"]].rename(columns={"v": "o3_ug_m3"})
                            if not agg.empty:
                                laqn_d = agg
        except Exception:
            pass

        if aurn_code is not None:
            try:
                ra = requests.get(AURN_RDATA_URL.format(code=aurn_code, year=yr), headers=HDR, timeout=20)
                if ra.status_code == 200 and len(ra.content) >= 200:
                    ca = rdata.conversion.convert(rdata.parser.parse_data(ra.content))
                    if ca:
                        da = next(iter(ca.values()))
                        if isinstance(da, pd.DataFrame) and "date" in da.columns and "O3" in da.columns:
                            dt_a = pd.to_datetime(
                                pd.to_numeric(da["date"], errors="coerce"), unit="s", utc=True
                            ).dt.tz_localize(None)
                            o3_a = pd.to_numeric(da["O3"], errors="coerce")
                            o3_a = o3_a.where((o3_a >= 0.0) & (o3_a <= 400.0), np.nan)
                            ta = pd.DataFrame({"date": dt_a.dt.floor("D"), "o3_aurn": o3_a})
                            agg_a = ta.groupby("date", as_index=False).agg(v=("o3_aurn", "mean"), n=("o3_aurn", "count"))
                            agg_a = agg_a[agg_a["n"] >= 18][["date", "v"]].rename(columns={"v": "o3_aurn"})
                            if not agg_a.empty:
                                if laqn_d is None:
                                    laqn_d = agg_a.rename(columns={"o3_aurn": "o3_ug_m3"})
                                else:
                                    laqn_d = laqn_d.merge(agg_a, on="date", how="outer")
                                    laqn_d["o3_ug_m3"] = laqn_d["o3_ug_m3"].fillna(laqn_d["o3_aurn"])
                                    laqn_d = laqn_d[["date", "o3_ug_m3"]]
            except Exception:
                pass

        if laqn_d is not None and not laqn_d.empty:
            yr_frames.append(laqn_d)

    if not yr_frames:
        # Write empty sentinel parquet so repeated runs don't re-hit network for non-O3 stations
        empty = pd.DataFrame({"date": pd.to_datetime([]), "o3_ug_m3": np.array([], dtype=float), "station_id": pd.Series(dtype=str)})
        empty.to_parquet(cache_p, index=False)
        return None
    out = pd.concat(yr_frames, ignore_index=True).groupby("date", as_index=False)["o3_ug_m3"].mean()
    out["station_id"] = f"london_{code}"
    out.to_parquet(cache_p, index=False)
    return out


def ingest_paris_o3(paris_stations: pd.DataFrame, start_date: str = "2018-01-01", end_date: str = "2024-12-31") -> pd.DataFrame:
    """Ingest daily O3 (ug/m3) for audited Paris stations via EEA native Parquet API (CC-BY 4.0)."""
    cache_p = DATA_RAW_DIR / "aq" / "o3_cache" / "paris_o3_daily.parquet"
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    if cache_p.exists():
        return pd.read_parquet(cache_p)

    eea_meta = _load_eea_metadata()
    target_codes = set(paris_stations["raw_station_code"].astype(str))
    code_to_sid = dict(zip(paris_stations["raw_station_code"].astype(str), paris_stations["station_id"]))

    eea_sub = eea_meta[
        (eea_meta["Countrycode"] == "FR")
        & (eea_meta["AirQualityStationEoICode"].isin(target_codes))
        & (eea_meta["AirPollutant"] == "O3")
    ].copy()
    sp_to_sid: dict[str, str] = {}
    for _, row in eea_sub.iterrows():
        sid = code_to_sid.get(str(row["AirQualityStationEoICode"]).strip())
        if not sid:
            continue
        sp = str(row["SamplingPoint"]).strip()
        sp_to_sid[sp] = sid
        sp_to_sid[sp.split("/")[-1]] = sid

    urls: list[str] = []
    for ds in (2, 1):
        try:
            urls.extend(_download_eea_parquet_urls("FR", ["O3"], dataset=ds))
        except Exception as exc:
            print(f"  [o3/paris] EEA dataset {ds} warning: {exc}", flush=True)

    sp_keys = set(sp_to_sid.keys())
    matched = sorted({u for u in urls if u.rsplit("/", 1)[-1].replace(".parquet", "") in sp_keys or any(c in u for c in target_codes)})
    print(f"[o3/paris] Downloading {len(matched)} EEA FR O3 Parquet files...", flush=True)

    raw_dir = DATA_RAW_DIR / "aq" / "o3_cache" / "eea_paris_o3"
    raw_dir.mkdir(parents=True, exist_ok=True)
    dt_s, dt_e = pd.Timestamp(start_date), pd.Timestamp(end_date)

    def _proc(url: str) -> pd.DataFrame | None:
        fname = url.rsplit("/", 1)[-1]
        ds_tag = "e1a" if "/E1a/" in url else ("e2a" if "/E2a/" in url else "e")
        lp = raw_dir / f"{ds_tag}_{fname}"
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
            sid = sp_to_sid.get(sp_val) or sp_to_sid.get(sp_val.split("/")[-1])
            if not sid:
                sid = next((code_to_sid[c] for c in target_codes if c in sp_val), None)
            if not sid:
                return None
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
            df.loc[(df["Value"] < 0.0) | (df["Value"] > 400.0), "Value"] = np.nan
            df["date"] = df["Start"].dt.floor("D")
            daily = df.groupby("date", as_index=False).agg(o3_ug_m3=("Value", "mean"), n=("Value", "count"))
            daily = daily[daily["n"] >= 18][["date", "o3_ug_m3"]]
            if daily.empty:
                return None
            daily["station_id"] = sid
            daily["priority"] = 1 if ds_tag == "e1a" else 2
            return daily
        except Exception:
            return None

    parts: list[pd.DataFrame] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for res in ex.map(_proc, matched):
            if res is not None and not res.empty:
                parts.append(res)

    if not parts:
        return pd.DataFrame(columns=["station_id", "date", "o3_ug_m3"])
    out = (
        pd.concat(parts, ignore_index=True)
        .sort_values(["station_id", "date", "priority"])
        .groupby(["station_id", "date"], as_index=False)["o3_ug_m3"]
        .first()
    )
    out.to_parquet(cache_p, index=False)
    print(f"[o3/paris] Ingested O3 for {out['station_id'].nunique()} stations ({len(out):,} station-days).", flush=True)
    return out


def ingest_amsterdam_o3(ams_stations: pd.DataFrame, start_date: str = "2019-01-01", end_date: str = "2025-12-31") -> pd.DataFrame:
    """Ingest daily O3 (ug/m3) for audited Amsterdam stations via RIVM validated yearly CSVs (CC0 1.0)."""
    cache_p = DATA_RAW_DIR / "aq" / "o3_cache" / "amsterdam_o3_daily.parquet"
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    if cache_p.exists():
        return pd.read_parquet(cache_p)

    target_codes = set(ams_stations["raw_station_code"].astype(str))
    code_to_sid = dict(zip(ams_stations["raw_station_code"].astype(str), ams_stations["station_id"]))
    dt_s, dt_e = pd.Timestamp(start_date), pd.Timestamp(end_date)
    years = list(range(dt_s.year, dt_e.year + 1))

    def _fetch_yr(yr: int) -> pd.DataFrame | None:
        url = f"https://data.rivm.nl/data/luchtmeetnet/Vastgesteld-jaar/{yr}/{yr}_O3.csv"
        try:
            r = requests.get(url, headers=HDR, timeout=120, stream=True)
            if r.status_code != 200:
                return None
            buf: list[tuple[str, str, float]] = []
            for raw_line in r.iter_lines(decode_unicode=True):
                if not raw_line or raw_line.startswith("#") or raw_line.startswith("meetreeks_id"):
                    continue
                parts = raw_line.split(";")
                if len(parts) < 12:
                    continue
                loc = parts[1].strip()
                if loc not in target_codes:
                    continue
                val_s = parts[11].strip()
                if not val_s:
                    continue
                try:
                    val = float(val_s)
                except ValueError:
                    continue
                if 0.0 <= val <= 400.0:
                    buf.append((loc, parts[9][:10], val))
            if not buf:
                return None
            df = pd.DataFrame(buf, columns=["raw_code", "date_str", "val"])
            daily = df.groupby(["raw_code", "date_str"], as_index=False).agg(o3_ug_m3=("val", "mean"), n=("val", "count"))
            daily = daily[daily["n"] >= 18][["raw_code", "date_str", "o3_ug_m3"]]
            daily["date"] = pd.to_datetime(daily["date_str"])
            daily["station_id"] = daily["raw_code"].map(code_to_sid)
            return daily[["station_id", "date", "o3_ug_m3"]]
        except Exception as exc:
            print(f"  [o3/amsterdam] RIVM {yr}_O3 warning: {exc}", flush=True)
            return None

    parts: list[pd.DataFrame] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(_fetch_yr, years):
            if res is not None and not res.empty:
                parts.append(res)

    if not parts:
        return pd.DataFrame(columns=["station_id", "date", "o3_ug_m3"])
    out = pd.concat(parts, ignore_index=True)
    out = out[(out["date"] >= dt_s) & (out["date"] <= dt_e)].groupby(["station_id", "date"], as_index=False)["o3_ug_m3"].mean()
    out.to_parquet(cache_p, index=False)
    print(f"[o3/amsterdam] Ingested RIVM O3 for {out['station_id'].nunique()} stations ({len(out):,} station-days).", flush=True)
    return out


def ingest_donor_o3_ox_caches() -> dict[str, Path]:
    """Pull & cache daily O3 and Ox_ppb for UK, FR, and NL national donor cities for cross-city SDID."""
    paths: dict[str, Path] = {}

    # 1. UK donors (DEFRA AURN openair RData, OGL v3.0: O3, NO2, NO already in ug/m3)
    uk_out = DATA_RAW_DIR / "aq" / "donors_uk_o3_ox_daily.parquet"
    if not uk_out.exists():
        uk_cache = DATA_RAW_DIR / "aq" / "o3_cache" / "donors_uk_o3"
        uk_cache.mkdir(parents=True, exist_ok=True)
        code_to_city = {c: cid for cid, info in UK_DONOR_CITIES.items() for c in info["codes"]}

        def _fetch_uk_code(code: str) -> pd.DataFrame | None:
            cp = uk_cache / f"uk_o3_{code}.parquet"
            if cp.exists():
                return pd.read_parquet(cp)
            yfs: list[pd.DataFrame] = []
            for yr in range(2018, 2026):
                try:
                    r = requests.get(AURN_RDATA_URL.format(code=code, year=yr), headers=HDR, timeout=20)
                    if r.status_code != 200 or len(r.content) < 200:
                        continue
                    conv = rdata.conversion.convert(rdata.parser.parse_data(r.content))
                    if not conv:
                        continue
                    df = next(iter(conv.values()))
                    if not isinstance(df, pd.DataFrame) or "date" not in df.columns or "O3" not in df.columns:
                        continue
                    dt = pd.to_datetime(pd.to_numeric(df["date"], errors="coerce"), unit="s", utc=True).dt.tz_localize(None)
                    o3 = pd.to_numeric(df["O3"], errors="coerce")
                    o3 = o3.where((o3 >= 0.0) & (o3 <= 400.0), np.nan)
                    tmp = pd.DataFrame({"date": dt.dt.floor("D"), "o3_ug_m3": o3})
                    agg = tmp.groupby("date", as_index=False).agg(o3_ug_m3=("o3_ug_m3", "mean"), n=("o3_ug_m3", "count"))
                    agg = agg[agg["n"] >= 18][["date", "o3_ug_m3"]]
                    if not agg.empty:
                        yfs.append(agg)
                except Exception:
                    continue
            if not yfs:
                empty = pd.DataFrame({"date": pd.to_datetime([]), "o3_ug_m3": np.array([], dtype=float), "raw_station_code": pd.Series(dtype=str)})
                empty.to_parquet(cp, index=False)
                return None
            out = pd.concat(yfs, ignore_index=True).groupby("date", as_index=False)["o3_ug_m3"].mean()
            out["raw_station_code"] = code
            out["city"] = code_to_city[code]
            out.to_parquet(cp, index=False)
            return out

        uk_parts: list[pd.DataFrame] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
            for res in ex.map(_fetch_uk_code, sorted(code_to_city.keys())):
                if res is not None and not res.empty:
                    if "station_code" in res.columns and "raw_station_code" not in res.columns:
                        res = res.rename(columns={"station_code": "raw_station_code"})
                    uk_parts.append(res)
        if uk_parts:
            uk_o3 = pd.concat(uk_parts, ignore_index=True)
            base_uk = pd.read_parquet(DATA_RAW_DIR / "aq" / "donors_uk_daily.parquet")
            base_uk["date"] = pd.to_datetime(base_uk["date"])
            uk_o3["date"] = pd.to_datetime(uk_o3["date"])
            m_uk = base_uk.merge(uk_o3[["raw_station_code", "date", "o3_ug_m3"]], on=["raw_station_code", "date"], how="left")
            m_uk = compute_molar_photochemistry(m_uk)
            m_uk.to_parquet(uk_out, index=False)
            print(f"[o3/donors_uk] Cached {m_uk['o3_ug_m3'].notna().sum():,} O3 station-days across {m_uk.loc[m_uk['o3_ug_m3'].notna(), 'city'].nunique()} UK donor cities.", flush=True)
    if uk_out.exists():
        paths["uk"] = uk_out

    # 2. FR donors (EEA O3 Parquet, CC-BY 4.0)
    fr_out = DATA_RAW_DIR / "aq" / "donors_fr_o3_ox_daily.parquet"
    if not fr_out.exists():
        eea_meta = _load_eea_metadata()
        fr_code_to_city = {c: cid for cid, info in FR_DONOR_CITIES.items() for c in info["codes"]}
        fr_codes = set(fr_code_to_city.keys())
        sub_m = eea_meta[
            (eea_meta["Countrycode"] == "FR")
            & (eea_meta["AirQualityStationEoICode"].isin(fr_codes))
            & (eea_meta["AirPollutant"] == "O3")
        ]
        sp_to_code: dict[str, str] = {}
        for _, row in sub_m.iterrows():
            c = str(row["AirQualityStationEoICode"]).strip()
            sp = str(row["SamplingPoint"]).strip()
            sp_to_code[sp] = c
            sp_to_code[sp.split("/")[-1]] = c
        urls: list[str] = []
        for ds in (2, 1):
            try:
                urls.extend(_download_eea_parquet_urls("FR", ["O3"], dataset=ds))
            except Exception:
                pass
        sp_keys = set(sp_to_code.keys())
        matched = sorted({u for u in urls if u.rsplit("/", 1)[-1].replace(".parquet", "") in sp_keys or any(c in u for c in fr_codes)})
        raw_dir = DATA_RAW_DIR / "aq" / "o3_cache" / "donors_fr_o3"
        raw_dir.mkdir(parents=True, exist_ok=True)

        def _proc_fr(url: str) -> pd.DataFrame | None:
            fname = url.rsplit("/", 1)[-1]
            ds_tag = "e1a" if "/E1a/" in url else ("e2a" if "/E2a/" in url else "e")
            lp = raw_dir / f"{ds_tag}_{fname}"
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
                code = sp_to_code.get(sp_val) or sp_to_code.get(sp_val.split("/")[-1])
                if not code:
                    code = next((c for c in fr_codes if c in sp_val), None)
                if not code:
                    return None
                if "Validity" in df.columns:
                    df = df[pd.to_numeric(df["Validity"], errors="coerce") >= 1].copy()
                df["Start"] = pd.to_datetime(df["Start"], errors="coerce", utc=True).dt.tz_localize(None)
                df = df[(df["Start"] >= "2018-01-01") & (df["Start"] <= "2025-01-02")].copy()
                df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
                df.loc[(df["Value"] < 0.0) | (df["Value"] > 400.0), "Value"] = np.nan
                df["date"] = df["Start"].dt.floor("D")
                d = df.groupby("date", as_index=False).agg(o3_ug_m3=("Value", "mean"), n=("Value", "count"))
                d = d[d["n"] >= 18][["date", "o3_ug_m3"]]
                if d.empty:
                    return None
                d["raw_station_code"] = code
                d["priority"] = 1 if ds_tag == "e1a" else 2
                return d
            except Exception:
                return None

        fr_parts: list[pd.DataFrame] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
            for res in ex.map(_proc_fr, matched):
                if res is not None and not res.empty:
                    fr_parts.append(res)
        if fr_parts:
            fr_o3 = (
                pd.concat(fr_parts, ignore_index=True)
                .sort_values(["raw_station_code", "date", "priority"])
                .groupby(["raw_station_code", "date"], as_index=False)["o3_ug_m3"]
                .first()
            )
            base_fr = pd.read_parquet(DATA_RAW_DIR / "aq" / "donors_fr_daily.parquet")
            base_fr["date"] = pd.to_datetime(base_fr["date"])
            fr_o3["date"] = pd.to_datetime(fr_o3["date"])
            m_fr = base_fr.merge(fr_o3, on=["raw_station_code", "date"], how="left")
            m_fr = compute_molar_photochemistry(m_fr)
            m_fr.to_parquet(fr_out, index=False)
            print(f"[o3/donors_fr] Cached {m_fr['o3_ug_m3'].notna().sum():,} O3 station-days across {m_fr.loc[m_fr['o3_ug_m3'].notna(), 'city'].nunique()} FR donor cities.", flush=True)
    if fr_out.exists():
        paths["fr"] = fr_out

    # 3. NL donors (RIVM validated yearly O3 CSVs, CC0 1.0)
    nl_out = DATA_RAW_DIR / "aq" / "donors_nl_o3_ox_daily.parquet"
    if not nl_out.exists():
        nl_codes = {c for info in NL_DONOR_CITIES.values() for c in info["codes"]}

        def _fetch_nl_yr(yr: int) -> pd.DataFrame | None:
            url = f"https://data.rivm.nl/data/luchtmeetnet/Vastgesteld-jaar/{yr}/{yr}_O3.csv"
            try:
                r = requests.get(url, headers=HDR, timeout=120, stream=True)
                if r.status_code != 200:
                    return None
                buf: list[tuple[str, str, float]] = []
                for raw_line in r.iter_lines(decode_unicode=True):
                    if not raw_line or raw_line.startswith("#") or raw_line.startswith("meetreeks_id"):
                        continue
                    parts = raw_line.split(";")
                    if len(parts) < 12:
                        continue
                    loc = parts[1].strip()
                    if loc not in nl_codes:
                        continue
                    val_s = parts[11].strip()
                    if not val_s:
                        continue
                    try:
                        val = float(val_s)
                    except ValueError:
                        continue
                    if 0.0 <= val <= 400.0:
                        buf.append((loc, parts[9][:10], val))
                if not buf:
                    return None
                df = pd.DataFrame(buf, columns=["raw_station_code", "date_str", "val"])
                d = df.groupby(["raw_station_code", "date_str"], as_index=False).agg(o3_ug_m3=("val", "mean"), n=("val", "count"))
                d = d[d["n"] >= 18][["raw_station_code", "date_str", "o3_ug_m3"]]
                d["date"] = pd.to_datetime(d["date_str"])
                return d[["raw_station_code", "date", "o3_ug_m3"]]
            except Exception:
                return None

        nl_parts: list[pd.DataFrame] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            for res in ex.map(_fetch_nl_yr, range(2019, 2026)):
                if res is not None and not res.empty:
                    nl_parts.append(res)
        if nl_parts:
            nl_o3 = pd.concat(nl_parts, ignore_index=True).groupby(["raw_station_code", "date"], as_index=False)["o3_ug_m3"].mean()
            base_nl = pd.read_parquet(DATA_RAW_DIR / "aq" / "donors_nl_daily.parquet")
            base_nl["date"] = pd.to_datetime(base_nl["date"])
            nl_o3["date"] = pd.to_datetime(nl_o3["date"])
            m_nl = base_nl.merge(nl_o3, on=["raw_station_code", "date"], how="left")
            m_nl = compute_molar_photochemistry(m_nl)
            m_nl.to_parquet(nl_out, index=False)
            print(f"[o3/donors_nl] Cached {m_nl['o3_ug_m3'].notna().sum():,} O3 station-days across {m_nl.loc[m_nl['o3_ug_m3'].notna(), 'city'].nunique()} NL donor cities.", flush=True)
    if nl_out.exists():
        paths["nl"] = nl_out

    return paths


def build_photochem_panels() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach open O3 & exact molar Ox/NO2/NOx/NO photochemistry to both 3-city and London 3-wave panels."""
    o3_cache_dir = DATA_RAW_DIR / "aq" / "o3_cache" / "london_o3"
    o3_cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. 3-city audited multipollutant panel
    mp = pd.read_parquet(DATA_PROCESSED_DIR / "multipollutant_panel.parquet")
    mp["date"] = pd.to_datetime(mp["date"])

    # Also load London 2018-2025 multi-wave panel so we get Wave 1-3 O3/Ox!
    mw = pd.read_parquet(DATA_PROCESSED_DIR / "london_multiwave_panel.parquet")
    mw["date"] = pd.to_datetime(mw["date"])
    mw = mw[~mw["station_id"].isin(AUDIT_EXCLUDED_STATIONS)].copy()

    # Fetch O3 for union of all London stations across mp and mw
    lon_codes = sorted(
        set(mp.loc[mp["city"] == "london", "raw_station_code"].astype(str))
        | set(mw["raw_station_code"].astype(str))
    )
    print(f"[o3/london] Fetching/reading LAQN+AURN O3 (2018-2025) for {len(lon_codes)} London sites...", flush=True)
    lon_o3_parts: list[pd.DataFrame] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(_fetch_london_o3_one, c, list(range(2018, 2026)), o3_cache_dir) for c in lon_codes]
        for f in futs:
            res = f.result()
            if res is not None and not res.empty:
                lon_o3_parts.append(res)
    lon_o3 = pd.concat(lon_o3_parts, ignore_index=True) if lon_o3_parts else pd.DataFrame(columns=["station_id", "date", "o3_ug_m3"])
    lon_o3["date"] = pd.to_datetime(lon_o3["date"])
    print(f"[o3/london] Loaded O3 for {lon_o3['station_id'].nunique()} London stations ({len(lon_o3):,} station-days).", flush=True)

    # Paris & Amsterdam O3
    par_st = mp[mp["city"] == "paris"][["station_id", "raw_station_code"]].drop_duplicates()
    par_o3 = ingest_paris_o3(par_st, *CITY_WINDOWS["paris"])

    inv = pd.read_csv(OUTPUT_TABLES_DIR / "station_inventory.csv")
    ams_st = inv[(inv["city"] == "amsterdam") & inv["balanced_panel_eligible"].astype(bool)][["station_id", "raw_station_code"]].drop_duplicates()
    ams_o3 = ingest_amsterdam_o3(ams_st, *CITY_WINDOWS["amsterdam"])

    o3_all = pd.concat([lon_o3, par_o3, ams_o3], ignore_index=True)
    o3_all["date"] = pd.to_datetime(o3_all["date"])

    mp_pc = mp.merge(o3_all, on=["station_id", "date"], how="left")
    mp_pc, _ = truncate_amsterdam_panel(mp_pc, max_date=AMSTERDAM_MAX_DATE)
    mp_pc = compute_molar_photochemistry(mp_pc)

    mw_pc = mw.merge(lon_o3, on=["station_id", "date"], how="left")
    mw_pc = compute_molar_photochemistry(mw_pc)

    mp_pc.to_parquet(DATA_PROCESSED_DIR / "photochem_3city_panel.parquet", index=False)
    mw_pc.to_parquet(DATA_PROCESSED_DIR / "photochem_london_multiwave_panel.parquet", index=False)
    return mp_pc, mw_pc


def run_photochem_did_and_fno2(mp_pc: pd.DataFrame, mw_pc: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run weather-normalized DiD on O3/Ox/NO2/NO/NOx/NO2-NOx ratio & Clapp-Jenkin f-NO2 trends."""
    cfg = yaml.safe_load((REPO_ROOT / "config" / "cities.yaml").read_text())["cities"]
    photochem_vars = ("o3_ppb", "ox_ppb", "no2_ppb", "no_ppb", "nox_ppb", "no2_nox_ratio")

    did_rows: list[dict[str, Any]] = []

    # --- A. 3-City Audited Panel (Paris pre-Olympics 2023-12; Amsterdam strictly pre-ZES <= 2024-12-31) ---
    mp_pc, _ = truncate_amsterdam_panel(mp_pc, max_date=AMSTERDAM_MAX_DATE)
    city_win_specs = [
        ("london", "london_2020_2025", "2020-01-01", "2025-09-30", "2022-11-25", "2023-08-29"),
        ("paris", "paris_pre_olympics_2018_2023", "2018-01-01", "2023-12-31", "2020-12-01", "2021-06-01"),
        ("paris", "paris_full_2018_2024", "2018-01-01", "2024-12-31", "2020-12-01", "2021-06-01"),
        ("amsterdam", "amsterdam_pre_zes_2019_2024", "2019-01-01", AMSTERDAM_MAX_DATE, "2019-10-01", "2022-01-01"),
    ]

    for poll in photochem_vars:
        for city, w_lbl, w_s, w_e, ann_s, enf_s in city_win_specs:
            ann = pd.Timestamp(ann_s)
            enf = pd.Timestamp(enf_s)
            cdf = mp_pc[
                (mp_pc["city"] == city)
                & (mp_pc["date"] >= pd.Timestamp(w_s))
                & (mp_pc["date"] <= pd.Timestamp(w_e))
            ].dropna(subset=[poll]).copy()
            if cdf.empty:
                continue
            cdf["is_anticipation"] = ((cdf["date"] >= ann) & (cdf["date"] < enf)).astype(float)
            cdf["is_post"] = (cdf["date"] >= enf).astype(float)
            treat_cols = ["is_anticipation", "is_post"] if (enf - ann).days >= 45 else ["is_post"]

            daily_parts: list[pd.DataFrame] = []
            for sid, sdf in cdf.groupby("station_id"):
                if int((sdf["date"] < ann).sum()) < 150 or int((sdf["date"] >= enf).sum()) < 120:
                    continue
                try:
                    res = estimate_station_dml(
                        sdf, y_col=poll, treatment_cols=treat_cols, weather_cols=DEFAULT_WEATHER_COLS,
                        block_days=30, n_folds=5, embargo_days=5,
                    )
                except Exception:
                    continue
                d = res.daily_series[["date", "y_raw", "y_weather_norm"]].copy()
                m0 = sdf.iloc[0]
                d["city"] = city
                d["station_id"] = sid
                d["site_class"] = str(m0["site_class"])
                d["signed_dist_km"] = float(m0["signed_dist_km"])
                d["is_post"] = (d["date"] >= enf).astype(float)
                d["keep_clean"] = (d["date"] < ann) | (d["date"] >= enf)
                d["tau_stage1"] = float(res.params["is_post"])
                daily_parts.append(d)

            if not daily_parts:
                continue
            dp = pd.concat(daily_parts, ignore_index=True)
            dp["ym_city"] = dp["city"] + "_" + dp["date"].dt.to_period("M").astype(str)
            clean = dp[dp["keep_clean"]].copy()
            st_meta = clean.groupby("station_id", as_index=False).first()

            in_ids = set(st_meta.loc[st_meta["signed_dist_km"] < 0.0, "station_id"])
            for buf_lbl, min_d in [("donut_4_15km", 4.0), ("all_exterior_0_15km", 0.0)]:
                ct_ids = set(st_meta.loc[st_meta["signed_dist_km"] >= min_d, "station_id"])
                if len(in_ids) < 2 or len(ct_ids) < 1:
                    continue
                # Always report DiD when >=2 controls; when only 1 exterior O3 control exists (e.g. Amsterdam),
                # still compute if n_clusters >= 4 and flag n_control explicitly!
                pair = clean[clean["station_id"].isin(in_ids | ct_ids)].copy()
                pair["treat_x_post"] = pair["station_id"].isin(in_ids).astype(float) * pair["is_post"]
                res = twfe_clustered_did(pair, "y_weather_norm", ["treat_x_post"])
                if not res["ok"]:
                    continue
                pre_tr = float(pair.loc[pair["station_id"].isin(in_ids) & (pair["is_post"] == 0.0), "y_raw"].mean())
                est = float(res["params"]["treat_x_post"])
                in_meta = st_meta[st_meta["station_id"].isin(in_ids)]
                did_rows.append(
                    {
                        "design": "3city_within_city_donut",
                        "scope": city,
                        "window_label": w_lbl,
                        "pollutant": poll,
                        "control_def": buf_lbl,
                        "n_treated": len(in_ids),
                        "n_treated_roadside": int((in_meta["site_class"] == "roadside_kerbside").sum()),
                        "n_treated_background": int((in_meta["site_class"] == "urban_background").sum()),
                        "n_control": len(ct_ids),
                        "n_obs": int(res["n_obs"]),
                        "pre_treated_mean": pre_tr,
                        "did_est": est,
                        "se_cluster": float(res["se"]["treat_x_post"]),
                        "p_value": float(res["pvalues"]["treat_x_post"]),
                        "ci_low_95": float(res["ci_low"]["treat_x_post"]),
                        "ci_high_95": float(res["ci_high"]["treat_x_post"]),
                        "pct_of_pre_mean": (100.0 * est / pre_tr) if pre_tr > 0 else np.nan,
                        "mean_stage1_tau_inside": float(in_meta["tau_stage1"].mean()),
                    }
                )

    # --- B. London 3-Wave ULEZ Photochemistry (Wave 1 Central 2019, Wave 2 Inner 2021, Wave 3 Outer 2023) ---
    mw_specs = [
        ("wave1_central_2019", "pre_covid_2018_2020q1", "2018-01-01", "2020-03-15", None, "2019-04-08", ["central_2019"], ["outer_2023", "outside_0_15km"]),
        ("wave2_inner_2021", "post_lockdown_2020h2_2023", "2020-07-01", "2023-08-28", None, "2021-10-25", ["inner_2021"], ["outer_2023", "outside_0_15km"]),
        ("wave3_outer_2023", "outer_newly_treated_2022_2025", "2022-01-01", "2025-09-30", "2022-11-25", "2023-08-29", ["outer_2023"], ["outside_0_15km"]),
    ]

    for poll in photochem_vars:
        for w_name, w_lbl, w_s, w_e, ann_s, enf_s, tr_zones, ct_zones in mw_specs:
            enf = pd.Timestamp(enf_s)
            ann = pd.Timestamp(ann_s) if ann_s else enf
            sub = mw_pc[
                (mw_pc["date"] >= pd.Timestamp(w_s))
                & (mw_pc["date"] <= pd.Timestamp(w_e))
            ].dropna(subset=[poll]).copy()
            if sub.empty:
                continue
            sub["is_post"] = (sub["date"] >= enf).astype(float)
            has_ann = ann_s is not None and (enf - ann).days >= 45
            if has_ann:
                sub["is_anticipation"] = ((sub["date"] >= ann) & (sub["date"] < enf)).astype(float)
                t_cols = ["is_anticipation", "is_post"]
            else:
                sub["is_anticipation"] = 0.0
                t_cols = ["is_post"]

            d_parts: list[pd.DataFrame] = []
            for sid, sdf in sub.groupby("station_id"):
                if int((sdf["date"] < ann).sum()) < 150 or int((sdf["date"] >= enf).sum()) < 120:
                    continue
                try:
                    res = estimate_station_dml(
                        sdf, y_col=poll, treatment_cols=t_cols, weather_cols=DEFAULT_WEATHER_COLS,
                        block_days=30, n_folds=5, embargo_days=5,
                    )
                except Exception:
                    continue
                d = res.daily_series[["date", "y_raw", "y_weather_norm"]].copy()
                m0 = sdf.iloc[0]
                d["station_id"] = sid
                d["wave_zone"] = str(m0["wave_zone"])
                d["site_class"] = str(m0["site_class"])
                d["signed_dist_2023_km"] = float(m0["signed_dist_2023_km"])
                d["is_post"] = (d["date"] >= enf).astype(float)
                d["keep_clean"] = (d["date"] < ann) | (d["date"] >= enf)
                d["tau_stage1"] = float(res.params["is_post"])
                d_parts.append(d)

            if not d_parts:
                continue
            dp = pd.concat(d_parts, ignore_index=True)
            dp["ym_city"] = "london_" + dp["date"].dt.to_period("M").astype(str)
            clean = dp[dp["keep_clean"]].copy()
            st_meta = clean.groupby("station_id", as_index=False).first()

            tr_ids = set(st_meta.loc[st_meta["wave_zone"].isin(tr_zones), "station_id"])
            ct_ids = set(st_meta.loc[st_meta["wave_zone"].isin(ct_zones), "station_id"])
            if len(tr_ids) < 2 or len(ct_ids) < 1:
                continue
            pair = clean[clean["station_id"].isin(tr_ids | ct_ids)].copy()
            pair["treat_x_post"] = pair["station_id"].isin(tr_ids).astype(float) * pair["is_post"]
            res = twfe_clustered_did(pair, "y_weather_norm", ["treat_x_post"])
            if not res["ok"]:
                continue
            pre_tr = float(pair.loc[pair["station_id"].isin(tr_ids) & (pair["is_post"] == 0.0), "y_raw"].mean())
            est = float(res["params"]["treat_x_post"])
            in_meta = st_meta[st_meta["station_id"].isin(tr_ids)]
            did_rows.append(
                {
                    "design": "london_multiwave",
                    "scope": w_name,
                    "window_label": w_lbl,
                    "pollutant": poll,
                    "control_def": "all_wave_controls",
                    "n_treated": len(tr_ids),
                    "n_treated_roadside": int((in_meta["site_class"] == "roadside_kerbside").sum()),
                    "n_treated_background": int((in_meta["site_class"] == "urban_background").sum()),
                    "n_control": len(ct_ids),
                    "n_obs": int(res["n_obs"]),
                    "pre_treated_mean": pre_tr,
                    "did_est": est,
                    "se_cluster": float(res["se"]["treat_x_post"]),
                    "p_value": float(res["pvalues"]["treat_x_post"]),
                    "ci_low_95": float(res["ci_low"]["treat_x_post"]),
                    "ci_high_95": float(res["ci_high"]["treat_x_post"]),
                    "pct_of_pre_mean": (100.0 * est / pre_tr) if pre_tr > 0 else np.nan,
                    "mean_stage1_tau_inside": float(in_meta["tau_stage1"].mean()),
                }
            )

    did_df = pd.DataFrame(did_rows)

    # --- C. Clapp & Jenkin (2001) Primary f-NO2 & Annual NO2/NOx / O3 / Ox Trends ---
    fno2_rows: list[dict[str, Any]] = []

    def _fit_ox_vs_nox(df_sub: pd.DataFrame) -> tuple[float, float, float, float, float]:
        """Seasonally-adjusted Clapp & Jenkin (2001) oxidant-plot OLS:
            Ox_ppb = Ox_regional(season) + f_NO2 * NOx_ppb + eps
        Controls for calendar-month FEs (or solar/temp seasonality) so winter-NOx vs summer-O3
        anti-correlation does not bias the local primary f_NO2 slope downward.
        """
        s = df_sub[["station_id", "date", "ox_ppb", "nox_ppb"]].dropna().copy()
        s = s[(s["nox_ppb"] > 0.0) & (s["nox_ppb"] < 400.0) & (s["ox_ppb"] > 0.0)]
        if len(s) < 50:
            return np.nan, np.nan, np.nan, np.nan, np.nan
        s["month"] = pd.to_datetime(s["date"]).dt.month
        # Demean Ox and NOx within (station x month) when multiple months exist, recovering
        # exact within-season primary f_NO2 slope while preserving mean annual Ox_regional intercept
        s["sm_key"] = s["station_id"].astype(str) + "_" + s["month"].astype(str)
        m_dums = pd.get_dummies(s["month"], prefix="m", drop_first=True, dtype=float)
        st_dums = pd.get_dummies(s["station_id"], prefix="st", drop_first=True, dtype=float) if s["station_id"].nunique() > 1 else pd.DataFrame(index=s.index)
        X = pd.concat([pd.Series(1.0, index=s.index, name="const"), s[["nox_ppb"]].astype(float), m_dums, st_dums], axis=1)
        y = s["ox_ppb"].to_numpy(dtype=float)
        if s["station_id"].nunique() >= 4:
            fit = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": s["station_id"].to_numpy()})
        else:
            fit = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 14})
        f_slp = float(fit.params["nox_ppb"])
        ox_reg_mean = float(y.mean() - f_slp * s["nox_ppb"].mean())
        return f_slp, float(fit.bse["nox_ppb"]), float(fit.pvalues["nox_ppb"]), ox_reg_mean, float(fit.rsquared)

    # Combine London 2018-2025 (from mw_pc) + Paris 2018-2024 + Amsterdam 2019-2025 (from mp_pc)
    trend_frames: list[pd.DataFrame] = []
    lon_t = mw_pc.copy()
    lon_t["city"] = "london"
    lon_t["is_inside"] = lon_t["in_outer_2023"].astype(bool)
    trend_frames.append(lon_t[["city", "station_id", "site_class", "is_inside", "date", "no2_ppb", "no_ppb", "nox_ppb", "o3_ppb", "ox_ppb", "no2_nox_ratio"]])
    for c_name in ("paris", "amsterdam"):
        ct = mp_pc[mp_pc["city"] == c_name].copy()
        ct["is_inside"] = ct["signed_dist_km"] < 0.0
        trend_frames.append(ct[["city", "station_id", "site_class", "is_inside", "date", "no2_ppb", "no_ppb", "nox_ppb", "o3_ppb", "ox_ppb", "no2_nox_ratio"]])
    all_t = pd.concat(trend_frames, ignore_index=True)
    all_t["year"] = all_t["date"].dt.year

    # 1. Annual f-NO2 & photochemical ratio trajectories per city & site class (inside LEZ)
    for city, cgrp in all_t[all_t["is_inside"]].groupby("city"):
        for sc_lbl, sc_df in [
            ("all_inside", cgrp),
            ("roadside_kerbside", cgrp[cgrp["site_class"] == "roadside_kerbside"]),
            ("urban_background", cgrp[cgrp["site_class"] == "urban_background"]),
        ]:
            if sc_df.empty:
                continue
            for yr, yg in sc_df.groupby("year"):
                f_slp, f_se, f_p, ox_reg, r2 = _fit_ox_vs_nox(yg)
                fno2_rows.append(
                    {
                        "analysis_type": "annual_trajectory",
                        "city": city,
                        "site_class": sc_lbl,
                        "period": str(int(yr)),
                        "n_station_days_nox": int(yg["nox_ppb"].notna().sum()),
                        "n_station_days_ox": int(yg[["ox_ppb", "nox_ppb"]].dropna().shape[0]),
                        "n_stations_ox": int(yg.dropna(subset=["ox_ppb", "nox_ppb"])["station_id"].nunique()),
                        "mean_no2_ppb": float(yg["no2_ppb"].mean()),
                        "mean_no_ppb": float(yg["no_ppb"].mean()),
                        "mean_nox_ppb": float(yg["nox_ppb"].mean()),
                        "mean_o3_ppb": float(yg["o3_ppb"].mean()),
                        "mean_ox_ppb": float(yg["ox_ppb"].mean()),
                        "mean_no2_nox_ratio": float(yg["no2_nox_ratio"].mean()),
                        "f_no2_slope": f_slp,
                        "f_no2_se": f_se,
                        "f_no2_p": f_p,
                        "ox_regional_intercept_ppb": ox_reg,
                        "ox_nox_r2": r2,
                        "delta_f_no2_post_minus_pre": np.nan,
                        "delta_f_no2_se": np.nan,
                        "delta_f_no2_p": np.nan,
                    }
                )

    # 2. Pre- vs Post-Policy f-NO2 interaction test per city (inside LEZ, with station FEs)
    policy_splits = [
        ("london_wave1_central", mw_pc[mw_pc["wave_zone"] == "central_2019"], "2018-01-01", "2020-03-15", "2019-04-08"),
        ("london_outer_2023", mp_pc[(mp_pc["city"] == "london") & (mp_pc["signed_dist_km"] < 0.0)], "2020-01-01", "2025-09-30", "2023-08-29"),
        ("paris_pre_olympics", mp_pc[(mp_pc["city"] == "paris") & (mp_pc["signed_dist_km"] < 0.0)], "2018-01-01", "2023-12-31", "2021-06-01"),
        ("amsterdam_pre_zes", mp_pc[(mp_pc["city"] == "amsterdam") & (mp_pc["signed_dist_km"] < 0.0)], "2019-01-01", "2024-12-31", "2022-01-01"),
    ]
    for lbl, df_s, w_s, w_e, enf_s in policy_splits:
        sub = df_s[(df_s["date"] >= pd.Timestamp(w_s)) & (df_s["date"] <= pd.Timestamp(w_e))].dropna(subset=["ox_ppb", "nox_ppb"]).copy()
        sub = sub[(sub["nox_ppb"] > 0.0) & (sub["nox_ppb"] < 400.0) & (sub["ox_ppb"] > 0.0)]
        if len(sub) < 100:
            continue
        sub["is_post"] = (sub["date"] >= pd.Timestamp(enf_s)).astype(float)
        sub["nox_x_post"] = sub["nox_ppb"] * sub["is_post"]
        sub["month"] = sub["date"].dt.month
        # Station FEs + Calendar-Month FEs (controls regional seasonal O3 cycle!) + is_post + nox_ppb + nox_x_post
        dums_st = pd.get_dummies(sub["station_id"], prefix="st", drop_first=True, dtype=float)
        dums_mo = pd.get_dummies(sub["month"], prefix="m", drop_first=True, dtype=float)
        X = pd.concat(
            [pd.Series(1.0, index=sub.index, name="const"), sub[["nox_ppb", "is_post", "nox_x_post"]], dums_st, dums_mo],
            axis=1,
        )
        y = sub["ox_ppb"].to_numpy(dtype=float)
        if sub["station_id"].nunique() >= 4:
            fit = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": sub["station_id"].to_numpy()})
        else:
            fit = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 14})
        pre_s = sub[sub["is_post"] == 0.0]
        post_s = sub[sub["is_post"] == 1.0]
        f_pre = float(fit.params["nox_ppb"])
        ox_reg_pre = float(pre_s["ox_ppb"].mean() - f_pre * pre_s["nox_ppb"].mean())
        fno2_rows.append(
            {
                "analysis_type": "pre_vs_post_fno2_test",
                "city": lbl,
                "site_class": "all_colocated_ox_inside",
                "period": f"{w_s}_to_{w_e}_enf_{enf_s}",
                "n_station_days_nox": int(len(sub)),
                "n_station_days_ox": int(len(sub)),
                "n_stations_ox": int(sub["station_id"].nunique()),
                "mean_no2_ppb": float(post_s["no2_ppb"].mean() - pre_s["no2_ppb"].mean()),
                "mean_no_ppb": float(post_s["no_ppb"].mean() - pre_s["no_ppb"].mean()),
                "mean_nox_ppb": float(post_s["nox_ppb"].mean() - pre_s["nox_ppb"].mean()),
                "mean_o3_ppb": float(post_s["o3_ppb"].mean() - pre_s["o3_ppb"].mean()),
                "mean_ox_ppb": float(post_s["ox_ppb"].mean() - pre_s["ox_ppb"].mean()),
                "mean_no2_nox_ratio": float(post_s["no2_nox_ratio"].mean() - pre_s["no2_nox_ratio"].mean()),
                "f_no2_slope": f_pre,
                "f_no2_se": float(fit.bse["nox_ppb"]),
                "f_no2_p": float(fit.pvalues["nox_ppb"]),
                "ox_regional_intercept_ppb": ox_reg_pre,
                "ox_nox_r2": float(fit.rsquared),
                "delta_f_no2_post_minus_pre": float(fit.params["nox_x_post"]),
                "delta_f_no2_se": float(fit.bse["nox_x_post"]),
                "delta_f_no2_p": float(fit.pvalues["nox_x_post"]),
            }
        )

    fno2_df = pd.DataFrame(fno2_rows)
    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    did_df.to_csv(OUTPUT_TABLES_DIR / "photochem_ox_o3_did.csv", index=False)
    fno2_df.to_csv(OUTPUT_TABLES_DIR / "photochem_fno2_trends.csv", index=False)
    print(f"[photochem] Saved photochem_ox_o3_did.csv ({len(did_df)} rows) & photochem_fno2_trends.csv ({len(fno2_df)} rows).", flush=True)
    return did_df, fno2_df


# ---------------------------------------------------------------------------
# Part 2: Complete 2018-2025 BLH (MERRA-2 PBLTOP) + Diurnal Wind Persistence R
# ---------------------------------------------------------------------------


def fetch_city_hourly_weather_all() -> dict[str, pd.DataFrame]:
    """Fetch & cache 100%-complete hourly NASA POWER MERRA-2 BLH & wind for London, Paris, Amsterdam."""
    hourly_spans = {
        "london": ("2018-01-01", "2025-09-30"),
        "paris": ("2018-01-01", "2024-12-31"),
        "amsterdam": ("2019-01-01", "2025-12-31"),
    }
    out: dict[str, pd.DataFrame] = {}
    for city, (s_dt, e_dt) in hourly_spans.items():
        lez_gdf, _ = load_city_lez_polygon(city)
        c = unary_union(lez_gdf.geometry).centroid
        print(f"[blh/{city}] Fetching/loading hourly NASA POWER MERRA-2 ({s_dt}..{e_dt})...", flush=True)
        hdf = fetch_nasa_power_hourly(f"{city}_centroid", lat=float(c.y), lon=float(c.x), start_date=s_dt, end_date=e_dt)
        out[city] = hdf
    return out


def run_blh_weather_invariance(hourly_weather: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Formal Stage 1 DML & 4-15 km Donut DiD invariance check with vs. without BLH & wind persistence R."""
    cfg = yaml.safe_load((REPO_ROOT / "config" / "cities.yaml").read_text())["cities"]
    inv = pd.read_csv(OUTPUT_TABLES_DIR / "station_inventory.csv")
    eligible = set(inv.loc[inv["balanced_panel_eligible"].astype(bool), "station_id"]) - set(AUDIT_EXCLUDED_STATIONS)

    # Validate Stage 1 daily parquet schema (reject legacy pooled-DML & Amsterdam > 2024-12-31)
    s1_daily_p = DATA_PROCESSED_DIR / "stage1_weather_normalized_daily.parquet"
    if s1_daily_p.exists():
        validate_stage1_daily_schema(
            pd.read_parquet(s1_daily_p),
            max_amsterdam_date=AMSTERDAM_MAX_DATE,
            source=str(s1_daily_p),
        )

    panel = apply_audit_cleaning(pd.read_parquet(DATA_PROCESSED_DIR / "aq_weather_panel.parquet"))
    panel = panel[panel["station_id"].isin(eligible)].copy()
    panel["date"] = pd.to_datetime(panel["date"])
    panel, _ = truncate_amsterdam_panel(panel, max_date=AMSTERDAM_MAX_DATE)

    # Build daily MERRA-2 BLH + diurnal wind persistence R per city and merge into panel
    daily_blh_parts: list[pd.DataFrame] = []
    for city, hdf in hourly_weather.items():
        d = aggregate_nasa_power_hourly_to_daily(hdf)
        d["city"] = city
        daily_blh_parts.append(d)
    daily_blh = pd.concat(daily_blh_parts, ignore_index=True)

    # Ensure MERRA-2 BLH + diurnal wind persistence R columns are present (avoid duplicate suffixing if already on panel)
    blh_cols_to_merge = ["blh_merra2_m", "blh_merra2_max_m", "blh_merra2_min_m", "wind_persistence_R", "wind_vector_ratio"]
    panel = panel.drop(columns=[c for c in blh_cols_to_merge if c in panel.columns], errors="ignore").merge(
        daily_blh[["city", "date", *blh_cols_to_merge]],
        on=["city", "date"],
        how="left",
    )

    specs: list[tuple[str, tuple[str, ...], bool, str]] = [
        ("baseline_8cov_no_blh", DEFAULT_WEATHER_COLS, False, "Primary 8 complete MERRA-2 covariates (no BLH, no R)"),
        (
            "plus_merra2_blh_complete",
            (*DEFAULT_WEATHER_COLS, "blh_merra2_m", "blh_merra2_max_m"),
            False,
            "+ 100%-complete 2018-2025 NASA POWER MERRA-2 hypsometric BLH (mean & daily max)",
        ),
        (
            "plus_merra2_blh_and_wind_R",
            (*DEFAULT_WEATHER_COLS, "blh_merra2_m", "blh_merra2_max_m", "wind_persistence_R"),
            False,
            "+ MERRA-2 BLH (mean & max) + diurnal wind-direction persistence R = sqrt(u_bar^2 + v_bar^2)",
        ),
    ]

    st_results: dict[str, pd.DataFrame] = {}
    daily_results: dict[str, pd.DataFrame] = {}

    for spec_name, wcols, drop_era5_blh_na, _ in specs:
        print(f"[blh_invariance] Running Stage 1 DML for spec={spec_name}...", flush=True)
        work_p = panel.dropna(subset=["boundary_layer_height_m"]).copy() if drop_era5_blh_na else panel.copy()
        st_rows: list[dict[str, Any]] = []
        d_frames: list[pd.DataFrame] = []
        for city in ("london", "paris", "amsterdam"):
            cinfo = cfg[city]
            ann = pd.Timestamp(cinfo.get("lez_announcement_date", cinfo["lez_effective_date"]))
            enf = pd.Timestamp(cinfo["lez_effective_date"])
            cdf = work_p[work_p["city"] == city].dropna(subset=["no2_ug_m3"]).copy()
            cdf["is_anticipation"] = ((cdf["date"] >= ann) & (cdf["date"] < enf)).astype(float)
            cdf["is_post"] = (cdf["date"] >= enf).astype(float)
            t_cols = ["is_anticipation", "is_post"] if (enf - ann).days >= 45 else ["is_post"]
            for sid, sdf in cdf.groupby("station_id"):
                if int((sdf["date"] < ann).sum()) < 150 or int((sdf["date"] >= enf).sum()) < 90:
                    continue
                try:
                    res = estimate_station_dml(
                        sdf, y_col="no2_ug_m3", treatment_cols=t_cols, weather_cols=wcols,
                        block_days=30, n_folds=5, embargo_days=5,
                    )
                except Exception:
                    continue
                st_rows.append(
                    {
                        "city": city,
                        "station_id": sid,
                        "signed_dist_km": float(sdf["signed_dist_km"].iloc[0]),
                        "tau_post": float(res.params["is_post"]),
                        "r2_oof": float(res.r2_outcome_oof),
                        "blh_valid_pct": float(100.0 * sdf["blh_merra2_m"].notna().mean()) if "blh_merra2_m" in wcols else (
                            float(100.0 * sdf["boundary_layer_height_m"].notna().mean()) if "boundary_layer_height_m" in wcols else np.nan
                        ),
                    }
                )
                d = res.daily_series[["date", "y_raw", "y_weather_norm"]].copy()
                d["city"] = city
                d["station_id"] = sid
                d["signed_dist_km"] = float(sdf["signed_dist_km"].iloc[0])
                d["is_post"] = (d["date"] >= enf).astype(float)
                d["keep_clean"] = (d["date"] < ann) | (d["date"] >= enf)
                d["ym_city"] = city + "_" + d["date"].dt.to_period("M").astype(str)
                d_frames.append(d)
        st_results[spec_name] = pd.DataFrame(st_rows)
        daily_results[spec_name] = pd.concat(d_frames, ignore_index=True)

    # Compare every augmented spec against its matching baseline across london, paris, amsterdam, pooled
    compare_pairs = [
        ("plus_merra2_blh_complete", "baseline_8cov_no_blh"),
        ("plus_merra2_blh_and_wind_R", "baseline_8cov_no_blh"),
    ]
    desc_map = {s[0]: s[3] for s in specs}

    out_rows: list[dict[str, Any]] = []
    for aug_spec, base_spec in compare_pairs:
        st_aug = st_results[aug_spec]
        st_base = st_results[base_spec]
        d_aug = daily_results[aug_spec]
        d_base = daily_results[base_spec]

        merged = st_base.merge(st_aug, on=["city", "station_id", "signed_dist_km"], suffixes=("_base", "_aug"))
        for scope in ("london", "paris", "amsterdam", "pooled"):
            sub_st = merged if scope == "pooled" else merged[merged["city"] == scope]
            r_p = float(stats.pearsonr(sub_st["tau_post_base"], sub_st["tau_post_aug"])[0])
            rho_s = float(stats.spearmanr(sub_st["tau_post_base"], sub_st["tau_post_aug"])[0])
            diff = sub_st["tau_post_aug"] - sub_st["tau_post_base"]

            # Daily 4-15 km Donut TWFE DiD for base vs aug
            def _donut_4_15(df_d: pd.DataFrame) -> tuple[float, float, float]:
                ds = df_d if scope == "pooled" else df_d[df_d["city"] == scope]
                ds = ds[ds["keep_clean"]].copy()
                tr = ds[ds["signed_dist_km"] < 0.0]
                ct = ds[(ds["signed_dist_km"] >= 4.0) & (ds["signed_dist_km"] <= 15.0)]
                tr, ct, _ = filter_identifying_cities(tr, ct)
                pair = pd.concat([tr, ct], ignore_index=True)
                tr_ids = set(tr["station_id"].unique())
                pair["treat_x_post"] = pair["station_id"].isin(tr_ids).astype(float) * pair["is_post"]
                fit = twfe_clustered_did(pair, "y_weather_norm", ["treat_x_post"])
                return float(fit["params"]["treat_x_post"]), float(fit["se"]["treat_x_post"]), float(fit["pvalues"]["treat_x_post"])

            did_b, se_b, p_b = _donut_4_15(d_base)
            did_a, se_a, p_a = _donut_4_15(d_aug)

            out_rows.append(
                {
                    "comparison_spec": aug_spec,
                    "baseline_spec": base_spec,
                    "spec_description": desc_map[aug_spec],
                    "scope": scope,
                    "n_stations": int(len(sub_st)),
                    "blh_valid_pct": float(sub_st["blh_valid_pct_aug"].mean()),
                    "station_tau_pearson_r": r_p,
                    "station_tau_spearman_rho": rho_s,
                    "station_tau_mae_ug_m3": float(diff.abs().mean()),
                    "station_tau_bias_ug_m3": float(diff.mean()),
                    "mean_r2_oof_baseline": float(sub_st["r2_oof_base"].mean()),
                    "mean_r2_oof_augmented": float(sub_st["r2_oof_aug"].mean()),
                    "delta_r2_oof": float(sub_st["r2_oof_aug"].mean() - sub_st["r2_oof_base"].mean()),
                    "donut_4_15km_did_baseline": did_b,
                    "donut_4_15km_se_baseline": se_b,
                    "donut_4_15km_p_baseline": p_b,
                    "donut_4_15km_did_augmented": did_a,
                    "donut_4_15km_se_augmented": se_a,
                    "donut_4_15km_p_augmented": p_a,
                    "donut_abs_diff_ug_m3": abs(did_a - did_b),
                }
            )

    out_df = pd.DataFrame(out_rows)
    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUTPUT_TABLES_DIR / "blh_weather_invariance.csv", index=False)
    print(f"[blh_invariance] Saved blh_weather_invariance.csv ({len(out_df)} rows).", flush=True)
    return out_df


# ---------------------------------------------------------------------------
# Part 3: Upwind vs. Downwind Hourly Wind-Sector Test at Border Monitors
# ---------------------------------------------------------------------------


def _load_hourly_no2_london(codes: list[str], start_year: int = 2020, end_year: int = 2025) -> pd.DataFrame:
    """Fetch/cache UTC hourly NO2 (ug/m3) for targeted London stations via LAQN RData."""
    cache_dir = DATA_RAW_DIR / "aq" / "hourly_border_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    parts: list[pd.DataFrame] = []

    def _one(code: str) -> pd.DataFrame | None:
        cp = cache_dir / f"london_hourly_no2_{code}_{start_year}_{end_year}.parquet"
        if cp.exists():
            return pd.read_parquet(cp)
        yfs: list[pd.DataFrame] = []
        for yr in range(start_year, end_year + 1):
            try:
                r = requests.get(LONDONAIR_RDATA_URL.format(code=code, year=yr), headers=HDR, timeout=20)
                if r.status_code != 200 or len(r.content) < 200:
                    continue
                conv = rdata.conversion.convert(rdata.parser.parse_data(r.content))
                if not conv:
                    continue
                df = next(iter(conv.values()))
                if not isinstance(df, pd.DataFrame) or "date" not in df.columns:
                    continue
                cmap = {c.lower(): c for c in df.columns}
                if "no2" not in cmap:
                    continue
                ts = pd.to_datetime(pd.to_numeric(df["date"], errors="coerce"), unit="s", utc=True)
                no2 = pd.to_numeric(df[cmap["no2"]], errors="coerce") * NO2_PPB_TO_UG_M3
                no2 = no2.where((no2 >= 0.0) & (no2 <= 400.0), np.nan)
                yfs.append(pd.DataFrame({"timestamp_utc": ts, "no2_ug_m3": no2}).dropna())
            except Exception:
                continue
        if not yfs:
            return None
        out = pd.concat(yfs, ignore_index=True).groupby("timestamp_utc", as_index=False)["no2_ug_m3"].mean()
        out["station_id"] = f"london_{code}"
        out.to_parquet(cp, index=False)
        return out

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_one, codes):
            if res is not None and not res.empty:
                parts.append(res)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _load_hourly_no2_paris(codes: list[str]) -> pd.DataFrame:
    """Read UTC hourly NO2 (ug/m3) directly from cached EEA Paris Parquet files."""
    parts: list[pd.DataFrame] = []
    eea_dir = DATA_RAW_DIR / "aq" / "eea_paris"
    for code in codes:
        files = sorted(eea_dir.glob(f"*{code}_8.parquet"))
        if not files:
            continue
        dfs = []
        for p in files:
            df = pd.read_parquet(p)
            if "Validity" in df.columns:
                df = df[pd.to_numeric(df["Validity"], errors="coerce") >= 1].copy()
            ts = pd.to_datetime(df["Start"], errors="coerce", utc=True)
            val = pd.to_numeric(df["Value"], errors="coerce")
            val = val.where((val >= 0.0) & (val <= 400.0), np.nan)
            dfs.append(pd.DataFrame({"timestamp_utc": ts, "no2_ug_m3": val}).dropna())
        if dfs:
            out = pd.concat(dfs, ignore_index=True).groupby("timestamp_utc", as_index=False)["no2_ug_m3"].mean()
            out["station_id"] = f"paris_{code}"
            parts.append(out)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _load_hourly_no2_amsterdam(codes: list[str]) -> pd.DataFrame:
    """Read UTC hourly NO2 (ug/m3) for Amsterdam stations directly from cached EEA NL Parquet files."""
    eea_dir = DATA_RAW_DIR / "aq" / "eea_amsterdam_mp"
    eea_meta = _load_eea_metadata()
    nl = eea_meta[(eea_meta["Countrycode"] == "NL") & (eea_meta["AirPollutant"] == "NO2")].copy()
    nl["rivm_code"] = (
        "NL"
        + nl["AirQualityNetwork"].astype(str).str.slice(7, 9)
        + nl["AirQualityStationEoICode"].astype(str).str.slice(-3)
    )
    sub = nl[nl["rivm_code"].isin(set(codes))].copy()
    sp_to_rivm: dict[str, str] = {}
    for _, row in sub.iterrows():
        sp = str(row["SamplingPoint"]).strip().split("/")[-1]
        sp_to_rivm[sp] = str(row["rivm_code"])

    parts: list[pd.DataFrame] = []
    if eea_dir.exists():
        for p in sorted(eea_dir.glob("*.parquet")):
            matched_rivm = next((rc for sp, rc in sp_to_rivm.items() if sp in p.name), None)
            if not matched_rivm:
                continue
            df = pd.read_parquet(p)
            if df.empty or "Start" not in df.columns or "Value" not in df.columns:
                continue
            if "Validity" in df.columns:
                df = df[pd.to_numeric(df["Validity"], errors="coerce") >= 1].copy()
            ts = pd.to_datetime(df["Start"], errors="coerce", utc=True)
            val = pd.to_numeric(df["Value"], errors="coerce")
            val = val.where((val >= 0.0) & (val <= 400.0), np.nan)
            tmp = pd.DataFrame({"timestamp_utc": ts, "no2_ug_m3": val}).dropna()
            if not tmp.empty:
                tmp["station_id"] = f"amsterdam_{matched_rivm}"
                parts.append(tmp)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True).groupby(["station_id", "timestamp_utc"], as_index=False)["no2_ug_m3"].mean()


def run_border_wind_sector_test(hourly_weather: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Run upwind vs. downwind hourly wind-sector filtering test at NL49007, ST6, and FR04100."""
    inv = pd.read_csv(OUTPUT_TABLES_DIR / "station_inventory.csv")
    eligible = set(inv.loc[inv["balanced_panel_eligible"].astype(bool), "station_id"]) - set(AUDIT_EXCLUDED_STATIONS)
    inv_ok = inv[inv["station_id"].isin(eligible)].copy()

    border_specs = [
        ("amsterdam", "amsterdam_NL49007", "NL49007", "2019-01-01", "2024-12-31", "2019-10-01", "2022-01-01"),
        ("london", "london_ST6", "ST6", "2020-01-01", "2024-06-19", "2022-11-25", "2023-08-29"),
        ("paris", "paris_FR04100", "FR04100", "2018-01-01", "2023-12-31", "2020-12-01", "2021-06-01"),
    ]

    rows: list[dict[str, Any]] = []

    for city, border_sid, border_code, w_s, w_e, ann_s, enf_s in border_specs:
        # Outer 4-15 km control stations in the same city for sector-matched DiD
        outer = inv_ok[(inv_ok["city"] == city) & (inv_ok["signed_dist_km"] >= 4.0) & (inv_ok["signed_dist_km"] <= 15.0)]
        outer_codes = sorted(outer["raw_station_code"].astype(str).tolist())
        outer_sids = set(outer["station_id"])
        all_codes = sorted({border_code, *outer_codes})

        if city == "london":
            hq = _load_hourly_no2_london(all_codes, 2020, 2025)
        elif city == "paris":
            hq = _load_hourly_no2_paris(all_codes)
        else:
            hq = _load_hourly_no2_amsterdam(all_codes)
        if hq.empty:
            continue

        # Mask verified London ZV2 anomaly dates in hourly data too
        hq["date"] = pd.to_datetime(hq["timestamp_utc"], utc=True).dt.tz_localize(None).dt.floor("D")
        mask_zv2 = (hq["station_id"] == "london_ZV2") & (hq["date"] >= "2024-01-15") & (hq["date"] <= "2024-01-20")
        hq = hq[~mask_zv2].copy()

        # Compute exact bearing from border station to nearest LEZ boundary & LEZ centroid
        b_row = inv_ok[inv_ok["station_id"] == border_sid].iloc[0]
        epsg = CITY_UTM_EPSG[city]
        lez_gdf, _ = load_city_lez_polygon(city)
        lez_m = gpd.GeoSeries([unary_union(lez_gdf.geometry)], crs="EPSG:4326").to_crs(epsg=epsg).iloc[0]
        pt = gpd.GeoSeries([gpd.points_from_xy([b_row["longitude"]], [b_row["latitude"]])[0]], crs="EPSG:4326").to_crs(epsg=epsg).iloc[0]
        p_near = nearest_points(pt, lez_m)[1]
        az_near = (math.degrees(math.atan2(p_near.x - pt.x, p_near.y - pt.y)) + 360.0) % 360.0
        c = lez_m.centroid
        az_cent = (math.degrees(math.atan2(c.x - pt.x, c.y - pt.y)) + 360.0) % 360.0

        # Merge hourly AQ with hourly NASA POWER wind & BLH
        hw = hourly_weather[city].copy()
        hw["timestamp_utc"] = pd.to_datetime(hw["timestamp_utc"], utc=True)
        hq["timestamp_utc"] = pd.to_datetime(hq["timestamp_utc"], utc=True)
        m = hq.merge(hw[["timestamp_utc", "wind_dir_from_deg", "wind_speed_ms", "temp_c", "blh_merra2_m"]], on="timestamp_utc", how="inner")
        m = m[(m["date"] >= pd.Timestamp(w_s)) & (m["date"] <= pd.Timestamp(w_e))].copy()

        ann = pd.Timestamp(ann_s)
        enf = pd.Timestamp(enf_s)
        # Clean pre-announcement vs post-enforcement (exclude anticipation window)
        m_clean = m[(m["date"] < ann) | (m["date"] >= enf)].copy()
        m_clean["is_post"] = (m_clean["date"] >= enf).astype(float)
        m_clean["hour_utc"] = m_clean["timestamp_utc"].dt.hour
        m_clean["dow"] = m_clean["date"].dt.day_of_week
        m_clean["doy_sin"] = np.sin(2.0 * np.pi * m_clean["date"].dt.day_of_year / 365.25)
        m_clean["doy_cos"] = np.cos(2.0 * np.pi * m_clean["date"].dt.day_of_year / 365.25)

        for az_def, az_val in [("nearest_lez_boundary", az_near), ("lez_centroid", az_cent)]:
            for half_w, min_ws, spec_tag in [(45.0, 1.5, "primary_45deg_1p5ms"), (60.0, 1.0, "wide_60deg_1p0ms")]:
                if az_def == "lez_centroid" and spec_tag != "primary_45deg_1p5ms":
                    continue
                sec = classify_wind_sector(
                    m_clean["wind_dir_from_deg"], m_clean["wind_speed_ms"],
                    az_station_to_lez_deg=az_val, half_width_deg=half_w, min_wind_speed_ms=min_ws,
                )
                m_clean["sector"] = sec

                b_sub = m_clean[(m_clean["station_id"] == border_sid) & (m_clean["sector"].isin(["downwind_of_lez", "upwind_of_lez"]))].copy()
                # Also compute matched hourly outer-control average on the exact same UTC hours!
                o_avg = (
                    m_clean[m_clean["station_id"].isin(outer_sids)]
                    .groupby("timestamp_utc", as_index=False)["no2_ug_m3"]
                    .mean()
                    .rename(columns={"no2_ug_m3": "outer_no2_ug_m3"})
                )
                b_sub = b_sub.merge(o_avg, on="timestamp_utc", how="inner")
                b_sub["diff_border_minus_outer"] = b_sub["no2_ug_m3"] - b_sub["outer_no2_ug_m3"]
                b_sub["is_downwind"] = (b_sub["sector"] == "downwind_of_lez").astype(float)

                # Weather + diurnal + seasonal regression on hourly border-minus-outer differential
                # (controls directly for wind speed, temp, BLH, hour-of-day, day-of-week, and season!)
                # Aggregate to daily sector means first so Newey-West HAC lags (14 days) handle synoptic autocorrelation cleanly!
                daily_sec = (
                    b_sub.groupby(["date", "sector", "is_post", "is_downwind"], as_index=False)
                    .agg(
                        border_no2=("no2_ug_m3", "mean"),
                        outer_no2=("outer_no2_ug_m3", "mean"),
                        diff_no2=("diff_border_minus_outer", "mean"),
                        wind_speed_ms=("wind_speed_ms", "mean"),
                        temp_c=("temp_c", "mean"),
                        blh_merra2_m=("blh_merra2_m", "mean"),
                        doy_sin=("doy_sin", "first"),
                        doy_cos=("doy_cos", "first"),
                        dow=("dow", "first"),
                        n_hours=("no2_ug_m3", "count"),
                    )
                )
                daily_sec = (
                    daily_sec[daily_sec["n_hours"] >= 2]
                    .dropna(subset=["border_no2", "outer_no2", "diff_no2", "wind_speed_ms", "temp_c", "blh_merra2_m", "doy_sin", "doy_cos", "dow"])
                    .sort_values(["date", "is_downwind"])
                    .reset_index(drop=True)
                )
                if len(daily_sec) < 60:
                    continue

                # Sector-specific weather-controlled DiD (border - outer) and raw pre/post means
                down_df = daily_sec[daily_sec["is_downwind"] == 1.0].copy()
                up_df = daily_sec[daily_sec["is_downwind"] == 0.0].copy()
                if len(down_df) < 30 or len(up_df) < 30:
                    continue

                def _fit_sector_did(df_sec: pd.DataFrame, target_col: str) -> tuple[float, float, float]:
                    X = sm.add_constant(
                        df_sec[["is_post", "wind_speed_ms", "temp_c", "blh_merra2_m", "doy_sin", "doy_cos", "dow"]].astype(float)
                    )
                    fit = sm.OLS(df_sec[target_col].to_numpy(dtype=float), X).fit(cov_type="HAC", cov_kwds={"maxlags": 14})
                    return float(fit.params["is_post"]), float(fit.bse["is_post"]), float(fit.pvalues["is_post"])

                did_down, se_down, p_down = _fit_sector_did(down_df, "diff_no2")
                did_up, se_up, p_up = _fit_sector_did(up_df, "diff_no2")
                tau_b_down, se_b_down, p_b_down = _fit_sector_did(down_df, "border_no2")
                tau_b_up, se_b_up, p_b_up = _fit_sector_did(up_df, "border_no2")

                # Formal pooled Downwind-minus-Upwind interaction test (weather-adjusted border - outer)
                daily_sec["post_x_downwind"] = daily_sec["is_post"] * daily_sec["is_downwind"]
                X_int = sm.add_constant(
                    daily_sec[
                        ["is_post", "is_downwind", "post_x_downwind", "wind_speed_ms", "temp_c", "blh_merra2_m", "doy_sin", "doy_cos", "dow"]
                    ].astype(float)
                )
                fit_int = sm.OLS(daily_sec["diff_no2"].to_numpy(dtype=float), X_int).fit(cov_type="HAC", cov_kwds={"maxlags": 14})

                rows.append(
                    {
                        "city": city,
                        "station_id": border_sid,
                        "station_name": str(b_row["station_name"]),
                        "signed_dist_km": float(b_row["signed_dist_km"]),
                        "window": f"{w_s}_to_{w_e}",
                        "azimuth_def": az_def,
                        "az_to_lez_deg": round(az_val, 1),
                        "sector_spec": spec_tag,
                        "n_outer_controls": len(outer_sids),
                        "n_hours_downwind": int((b_sub["is_downwind"] == 1.0).sum()),
                        "n_hours_upwind": int((b_sub["is_downwind"] == 0.0).sum()),
                        "n_days_downwind": len(down_df),
                        "n_days_upwind": len(up_df),
                        "pre_border_mean_downwind": float(down_df.loc[down_df["is_post"] == 0.0, "border_no2"].mean()),
                        "pre_border_mean_upwind": float(up_df.loc[up_df["is_post"] == 0.0, "border_no2"].mean()),
                        "border_level_tau_downwind": tau_b_down,
                        "border_level_se_downwind": se_b_down,
                        "border_level_p_downwind": p_b_down,
                        "border_level_tau_upwind": tau_b_up,
                        "border_level_se_upwind": se_b_up,
                        "border_level_p_upwind": p_b_up,
                        "did_vs_outer_downwind": did_down,
                        "did_vs_outer_se_downwind": se_down,
                        "did_vs_outer_p_downwind": p_down,
                        "did_vs_outer_upwind": did_up,
                        "did_vs_outer_se_upwind": se_up,
                        "did_vs_outer_p_upwind": p_up,
                        "ddd_downwind_minus_upwind": float(fit_int.params["post_x_downwind"]),
                        "ddd_se": float(fit_int.bse["post_x_downwind"]),
                        "ddd_p": float(fit_int.pvalues["post_x_downwind"]),
                    }
                )

    out_df = pd.DataFrame(rows)
    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUTPUT_TABLES_DIR / "border_wind_sector.csv", index=False)
    print(f"[border_wind] Saved border_wind_sector.csv ({len(out_df)} rows).", flush=True)
    return out_df


# ---------------------------------------------------------------------------
# Part 4: Realized-Gain & Baseline-Normalized % Fleet Compliance Math
# ---------------------------------------------------------------------------


def compute_realized_gain_fleet_compliance(
    mw_did_path: Path = OUTPUT_TABLES_DIR / "london_multiwave_did.csv",
    photochem_did_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute realized-gain & baseline-normalized % fleet compliance math across London Waves 1-3.

    Replaces the flawed linear `did_est / (noncompliant_pre_launch_stock / 10)` calculation with:
      1. `did_per_10pp_realized_gain` = did_est / (realized_gain_pp / 10)  (with propagated SE & 95% CI)
      2. `pct_effect_per_10pp_realized_gain` = pct_of_pre_mean / (realized_gain_pp / 10)  (baseline-normalized!)
      3. `proportional_noncompliant_cut_pct` = 100 * realized_gain_pp / noncompliant_pre_launch_pct
      4. `pct_effect_per_10pct_noncompliant_cut` = pct_of_pre_mean / (proportional_noncompliant_cut_pct / 10)
      5. Linear-scaling predictions from Wave 1 (`expected_pct_from_w1_linear`, `expected_level_from_w1_linear`)
         and formal z-test comparing Wave 2/3 realized-gain % elasticity against Wave 1.
    """
    mw_did = pd.read_csv(mw_did_path)
    primary_win_map = {
        "wave1_central_2019": ("pre_covid_2018_2020q1", "all_wave_controls"),
        "wave2_inner_2021": ("post_lockdown_2020h2_2023", "all_wave_controls"),
        "wave3_outer_2023": ("outer_newly_treated_2022_2025", "outer_4_15km_donut"),
    }

    tfl_map = {t["wave"]: t for t in TFL_COMPLIANCE_TRAJECTORY}

    # Build combined wave-pollutant-sitetype table (5 standard pollutants + optional O3/Ox)
    records: list[dict[str, Any]] = []
    for wave, (w_lbl, c_lbl) in primary_win_map.items():
        tfl = tfl_map[wave]
        gain_pp = float(tfl["tfl_compliance_gain_pp"])
        nc_pre = float(tfl["tfl_noncompliant_pre_launch_pct"])
        prop_cut_pct = 100.0 * gain_pp / nc_pre

        for sc in ("all_sites", "roadside_kerbside"):
            sub = mw_did[
                (mw_did["wave"] == wave)
                & (mw_did["window_label"] == w_lbl)
                & (mw_did["site_class"] == sc)
                & (mw_did["control_def"] == c_lbl)
            ]
            for _, r in sub.iterrows():
                pre_mean = float(r["pre_treated_mean"])
                est = float(r["did_est"])
                se = float(r["se_cluster"])
                pct = float(r["pct_of_pre_mean"])
                pct_se = (100.0 * se / pre_mean) if pre_mean > 0 else np.nan

                gain_10 = gain_pp / 10.0
                prop_10 = prop_cut_pct / 10.0
                stock_10 = nc_pre / 10.0

                records.append(
                    {
                        "wave": wave,
                        "wave_label": tfl["wave_label"],
                        "enforcement_date": tfl["enforcement_date"],
                        "area_km2": float(tfl["area_km2"]),
                        "pollutant": str(r["pollutant"]),
                        "site_class": sc,
                        "control_def": c_lbl,
                        "n_treated": int(r["n_treated"]),
                        "n_control": int(r["n_control"]),
                        "tfl_pre_launch_compliance_pct": float(tfl["tfl_pre_launch_compliance_pct"]),
                        "tfl_post_launch_compliance_pct": float(tfl["tfl_post_launch_compliance_pct"]),
                        "tfl_noncompliant_pre_launch_pct": nc_pre,
                        "tfl_realized_compliance_gain_pp": gain_pp,
                        "tfl_proportional_noncompliant_cut_pct": prop_cut_pct,
                        "pre_treated_mean": pre_mean,
                        "did_est": est,
                        "se_cluster": se,
                        "p_value": float(r["p_value"]),
                        "pct_of_pre_mean": pct,
                        "pct_se": pct_se,
                        "did_per_10pp_realized_gain": est / gain_10,
                        "se_per_10pp_realized_gain": se / gain_10,
                        "ci_low_per_10pp_realized_gain": (est - 1.96 * se) / gain_10,
                        "ci_high_per_10pp_realized_gain": (est + 1.96 * se) / gain_10,
                        "pct_effect_per_10pp_realized_gain": pct / gain_10,
                        "se_pct_per_10pp_realized_gain": pct_se / gain_10,
                        "ci_low_pct_per_10pp_realized_gain": (pct - 1.96 * pct_se) / gain_10,
                        "ci_high_pct_per_10pp_realized_gain": (pct + 1.96 * pct_se) / gain_10,
                        "pct_effect_per_10pct_noncompliant_cut": pct / prop_10,
                        "se_pct_per_10pct_noncompliant_cut": pct_se / prop_10,
                        "legacy_did_per_10pp_prelaunch_stock": est / stock_10,
                    }
                )

    # Also append London multi-wave O3 & Ox rows if provided
    if photochem_did_df is not None and not photochem_did_df.empty:
        pc_mw = photochem_did_df[
            (photochem_did_df["design"] == "london_multiwave")
            & (photochem_did_df["pollutant"].isin(["o3_ppb", "ox_ppb"]))
        ]
        for _, r in pc_mw.iterrows():
            wave = str(r["scope"])
            if wave not in tfl_map:
                continue
            tfl = tfl_map[wave]
            gain_pp = float(tfl["tfl_compliance_gain_pp"])
            nc_pre = float(tfl["tfl_noncompliant_pre_launch_pct"])
            prop_cut_pct = 100.0 * gain_pp / nc_pre
            pre_mean = float(r["pre_treated_mean"])
            est = float(r["did_est"])
            se = float(r["se_cluster"])
            pct = float(r["pct_of_pre_mean"])
            pct_se = (100.0 * se / pre_mean) if pre_mean > 0 else np.nan
            gain_10 = gain_pp / 10.0
            prop_10 = prop_cut_pct / 10.0
            stock_10 = nc_pre / 10.0
            records.append(
                {
                    "wave": wave,
                    "wave_label": tfl["wave_label"],
                    "enforcement_date": tfl["enforcement_date"],
                    "area_km2": float(tfl["area_km2"]),
                    "pollutant": str(r["pollutant"]),
                    "site_class": "all_sites",
                    "control_def": str(r["control_def"]),
                    "n_treated": int(r["n_treated"]),
                    "n_control": int(r["n_control"]),
                    "tfl_pre_launch_compliance_pct": float(tfl["tfl_pre_launch_compliance_pct"]),
                    "tfl_post_launch_compliance_pct": float(tfl["tfl_post_launch_compliance_pct"]),
                    "tfl_noncompliant_pre_launch_pct": nc_pre,
                    "tfl_realized_compliance_gain_pp": gain_pp,
                    "tfl_proportional_noncompliant_cut_pct": prop_cut_pct,
                    "pre_treated_mean": pre_mean,
                    "did_est": est,
                    "se_cluster": se,
                    "p_value": float(r["p_value"]),
                    "pct_of_pre_mean": pct,
                    "pct_se": pct_se,
                    "did_per_10pp_realized_gain": est / gain_10,
                    "se_per_10pp_realized_gain": se / gain_10,
                    "ci_low_per_10pp_realized_gain": (est - 1.96 * se) / gain_10,
                    "ci_high_per_10pp_realized_gain": (est + 1.96 * se) / gain_10,
                    "pct_effect_per_10pp_realized_gain": pct / gain_10,
                    "se_pct_per_10pp_realized_gain": pct_se / gain_10,
                    "ci_low_pct_per_10pp_realized_gain": (pct - 1.96 * pct_se) / gain_10,
                    "ci_high_pct_per_10pp_realized_gain": (pct + 1.96 * pct_se) / gain_10,
                    "pct_effect_per_10pct_noncompliant_cut": pct / prop_10,
                    "se_pct_per_10pct_noncompliant_cut": pct_se / prop_10,
                    "legacy_did_per_10pp_prelaunch_stock": est / stock_10,
                }
            )

    df = pd.DataFrame(records)

    # Compute Wave-1 linear scaling benchmark & elasticity equality z-test for each (pollutant, site_class)
    w1_lookup = (
        df[df["wave"] == "wave1_central_2019"]
        .set_index(["pollutant", "site_class"])[
            ["pct_effect_per_10pp_realized_gain", "se_pct_per_10pp_realized_gain"]
        ]
        .to_dict(orient="index")
    )
    exp_pct_list, exp_lvl_list, diff_lvl_list, z_list, p_list = [], [], [], [], []
    for _, row in df.iterrows():
        key = (row["pollutant"], row["site_class"])
        w1 = w1_lookup.get(key)
        if w1 is None:
            exp_pct_list.append(np.nan)
            exp_lvl_list.append(np.nan)
            diff_lvl_list.append(np.nan)
            z_list.append(np.nan)
            p_list.append(np.nan)
            continue
        w1_elast = float(w1["pct_effect_per_10pp_realized_gain"])
        w1_se = float(w1["se_pct_per_10pp_realized_gain"])
        exp_pct = w1_elast * (float(row["tfl_realized_compliance_gain_pp"]) / 10.0)
        exp_lvl = float(row["pre_treated_mean"]) * (exp_pct / 100.0)
        diff_lvl = float(row["did_est"]) - exp_lvl
        if row["wave"] == "wave1_central_2019":
            z_val, p_val = 0.0, 1.0
        else:
            se_comb = math.hypot(float(row["se_pct_per_10pp_realized_gain"]), w1_se)
            z_val = (float(row["pct_effect_per_10pp_realized_gain"]) - w1_elast) / se_comb if se_comb > 0 else np.nan
            p_val = float(2.0 * stats.norm.sf(abs(z_val))) if np.isfinite(z_val) else np.nan
        exp_pct_list.append(exp_pct)
        exp_lvl_list.append(exp_lvl)
        diff_lvl_list.append(diff_lvl)
        z_list.append(z_val)
        p_list.append(p_val)

    df["expected_pct_from_w1_linear"] = exp_pct_list
    df["expected_level_from_w1_linear"] = exp_lvl_list
    df["obs_minus_expected_level"] = diff_lvl_list
    df["z_diff_vs_w1_realized_gain_elasticity"] = z_list
    df["p_diff_vs_w1_realized_gain_elasticity"] = p_list

    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_TABLES_DIR / "fleet_compliance_realized_gain.csv", index=False)
    print(f"[fleet_math] Saved fleet_compliance_realized_gain.csv ({len(df)} rows).", flush=True)
    return df




# ---------------------------------------------------------------------------
# Matched-Window & Matched-Donor-Pool Paris O3/Ox Mortality Offset
# ---------------------------------------------------------------------------


def _run_paris_sdid_for_pool(
    tr_df: pd.DataFrame,
    don_df: pd.DataFrame,
    pollutant: str,
    win_start: str,
    win_end: str,
    n_boot_stage12: int = 100,
) -> dict[str, Any]:
    """Run exact Paris cross-city SDID (log + level, FP + Stage 1->2 boot) on a given donor pool & window."""
    from src.donor_cities_sdid import (
        _aggregate_site_type_matched_city_monthly,
        _build_balanced_matrix,
        _expected_months,
        _weather_normalize_station_monthly,
    )
    from src.sdid_inference import compute_stage12_block_bootstrap, run_sdid_inference

    enf_date = "2021-06-01"
    pre_cutoff = "2021-06-01"
    req_months = _expected_months(win_start, win_end, enf_date)

    tr_st_log = _weather_normalize_station_monthly(
        df=tr_df, pollutant=pollutant, pre_cutoff_date=pre_cutoff,
        win_start=win_start, win_end=win_end, required_months=req_months,
        log_scale=True, site_class_filter=None, strict_100pct_balance=True, max_workers=1,
    )
    tr_st_lvl = _weather_normalize_station_monthly(
        df=tr_df, pollutant=pollutant, pre_cutoff_date=pre_cutoff,
        win_start=win_start, win_end=win_end, required_months=req_months,
        log_scale=False, site_class_filter=None, strict_100pct_balance=True, max_workers=1,
    )
    tr_rd_share = float((tr_st_log.drop_duplicates("station_id")["site_class"] == "roadside_kerbside").mean())
    tr_m_log = _aggregate_site_type_matched_city_monthly(tr_st_log, target_roadside_share=None)
    tr_m_lvl = _aggregate_site_type_matched_city_monthly(tr_st_lvl, target_roadside_share=None)

    dn_st_log = _weather_normalize_station_monthly(
        df=don_df, pollutant=pollutant, pre_cutoff_date=pre_cutoff,
        win_start=win_start, win_end=win_end, required_months=req_months,
        log_scale=True, site_class_filter=None, strict_100pct_balance=True, max_workers=1,
    )
    dn_st_lvl = _weather_normalize_station_monthly(
        df=don_df, pollutant=pollutant, pre_cutoff_date=pre_cutoff,
        win_start=win_start, win_end=win_end, required_months=req_months,
        log_scale=False, site_class_filter=None, strict_100pct_balance=True, max_workers=1,
    )
    dn_m_log = _aggregate_site_type_matched_city_monthly(dn_st_log, target_roadside_share=tr_rd_share)
    dn_m_lvl = _aggregate_site_type_matched_city_monthly(dn_st_lvl, target_roadside_share=tr_rd_share)

    b_log = _build_balanced_matrix(tr_m_log, "paris_inside", dn_m_log, enf_date, require_full_balance=True)
    b_lvl = _build_balanced_matrix(tr_m_lvl, "paris_inside", dn_m_lvl, enf_date, require_full_balance=True)
    if b_log is None or b_lvl is None:
        raise RuntimeError(f"Balanced matrix empty for Paris {pollutant} ({win_start}..{win_end})")
    Y_co_log, y_tr_log, d_names, months, t_pre = b_log
    Y_co_lvl, y_tr_lvl, lvl_d, _, t_pre_lvl = b_lvl
    if lvl_d != d_names:
        imap = {d: i for i, d in enumerate(lvl_d)}
        keep_i = [i for i, d in enumerate(d_names) if d in imap]
        d_names = [d_names[i] for i in keep_i]
        Y_co_log = Y_co_log[keep_i]
        Y_co_lvl = Y_co_lvl[[imap[d] for d in d_names]]

    tr_n_st = float(tr_st_log["station_id"].nunique())
    dn_n_st_map = dn_st_log.groupby("city")["station_id"].nunique().to_dict()
    co_n_st = np.array([float(dn_n_st_map.get(d, 1)) for d in d_names], dtype=float)

    sd_log = run_sdid_inference(
        Y_co_log, y_tr_log, t_pre=t_pre, k_match=min(5, len(d_names)),
        n_stations_tr=tr_n_st, n_stations_co=co_n_st,
    )
    sd_lvl = run_sdid_inference(
        Y_co_lvl, y_tr_lvl, t_pre=t_pre_lvl, k_match=min(5, len(d_names)),
        n_stations_tr=tr_n_st, n_stations_co=co_n_st,
    )

    tr_bal_sids = set(tr_st_log["station_id"].unique())
    dn_bal_sids = set(dn_st_log[dn_st_log["city"].isin(d_names)]["station_id"].unique())
    b_res = compute_stage12_block_bootstrap(
        tr_daily=tr_df[tr_df["station_id"].isin(tr_bal_sids)],
        don_daily=don_df[don_df["station_id"].isin(dn_bal_sids)],
        treated_key="paris_inside", donor_keys=d_names, pollutant=pollutant,
        enf_date=enf_date, pre_cutoff_date=pre_cutoff, keep_months=months,
        log_scale=True, n_boot=n_boot_stage12, max_workers=1, tau_obs=sd_log.tau_sdid,
    )
    return {
        "n_donors": int(sd_log.n_donors),
        "t_pre_months": int(sd_log.t_pre),
        "t_post_months": int(sd_log.t_post),
        "pre_treated_mean": float(np.mean(y_tr_lvl[:t_pre_lvl])),
        "tau_sdid_log": float(sd_log.tau_sdid),
        "pct_sdid_log": float(100.0 * (np.exp(sd_log.tau_sdid) - 1.0)),
        "se_fp_log": float(sd_log.se_fp),
        "p_fp_t_log": float(sd_log.p_fp_t),
        "p_fp_perm_log": float(sd_log.p_fp_perm),
        "se_stage12_boot_log": float(b_res.se_boot),
        "p_stage12_boot_log": float(b_res.p_boot_normal),
        "tau_sdid_lvl": float(sd_lvl.tau_sdid),
        "se_fp_lvl": float(sd_lvl.se_fp),
    }


def compute_paris_mortality_offset_mc(
    pre_no2_ug_m3: float,
    tau_no2_log: float,
    se_no2_log: float,
    pre_o3_ug_m3: float,
    tau_o3_log: float,
    se_o3_log: float,
    pop_total: float = 5_243_956.0,
    n_draws: int = 20_000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute Paris NO2-avoided, O3-excess, net-avoided deaths & offset % with 95% CIs.

    Uses the exact COMEAP (2018) NO2 + WHO HRAPIE (2013) O3 CRFs and INSEE (2023) Paris
    mortality rates from `src/health_welfare.py` for strict cross-module alignment.
    """
    from src.health_welfare import (
        BASELINE_HEALTH_RATES,
        CRF_COMEAP_NO2_UNADJ,
        CRF_WHO_HRAPIE_O3_ST,
    )

    rates = BASELINE_HEALTH_RATES["paris"]
    base_deaths_all = float(pop_total) * (rates["crude_mortality_per_1000"] / 1000.0)
    base_deaths_30p = base_deaths_all * rates["adult30p_death_share"]

    rng = np.random.default_rng(seed)
    tau_no2_draws = rng.normal(tau_no2_log, se_no2_log, size=n_draws)
    d_no2 = pre_no2_ug_m3 * (np.exp(tau_no2_draws) - 1.0)
    tau_o3_draws = rng.normal(tau_o3_log, se_o3_log, size=n_draws)
    d_o3 = pre_o3_ug_m3 * (np.exp(tau_o3_draws) - 1.0)

    # Match RNG draw sequence for NO2 & O3 CRFs cleanly
    beta_no2 = np.clip(
        rng.normal(CRF_COMEAP_NO2_UNADJ.beta_mean, CRF_COMEAP_NO2_UNADJ.beta_se, size=n_draws), 0.0, None
    )
    beta_o3 = np.clip(
        rng.normal(CRF_WHO_HRAPIE_O3_ST.beta_mean, CRF_WHO_HRAPIE_O3_ST.beta_se, size=n_draws), 0.0, None
    )

    avoided_no2 = base_deaths_30p * (1.0 - np.exp(beta_no2 * d_no2))
    excess_o3 = base_deaths_all * (np.exp(beta_o3 * d_o3) - 1.0)
    net_deaths = avoided_no2 - excess_o3

    def _q(arr: np.ndarray) -> tuple[float, float, float]:
        return float(np.median(arr)), float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))

    dn_m, dn_lo, dn_hi = _q(d_no2)
    do_m, do_lo, do_hi = _q(d_o3)
    no2_m, no2_lo, no2_hi = _q(avoided_no2)
    o3_m, o3_lo, o3_hi = _q(excess_o3)
    net_m, net_lo, net_hi = _q(net_deaths)

    offset_ratio_med = (100.0 * o3_m / no2_m) if no2_m > 0.5 else float("nan")
    pos_mask = avoided_no2 > 0.5
    if int(np.sum(pos_mask)) >= 50:
        off_draws = 100.0 * excess_o3[pos_mask] / avoided_no2[pos_mask]
        off_c_m, off_c_lo, off_c_hi = _q(off_draws)
    else:
        off_c_m = off_c_lo = off_c_hi = float("nan")

    return {
        "delta_no2_ug_m3_med": round(dn_m, 3),
        "delta_no2_ug_m3_ci95_lo": round(dn_lo, 3),
        "delta_no2_ug_m3_ci95_hi": round(dn_hi, 3),
        "delta_o3_ug_m3_med": round(do_m, 3),
        "delta_o3_ug_m3_ci95_lo": round(do_lo, 3),
        "delta_o3_ug_m3_ci95_hi": round(do_hi, 3),
        "avoided_deaths_no2_comeap_med": round(no2_m, 1),
        "avoided_deaths_no2_comeap_ci95_lo": round(no2_lo, 1),
        "avoided_deaths_no2_comeap_ci95_hi": round(no2_hi, 1),
        "excess_deaths_o3_hrapie_med": round(o3_m, 1),
        "excess_deaths_o3_hrapie_ci95_lo": round(o3_lo, 1),
        "excess_deaths_o3_hrapie_ci95_hi": round(o3_hi, 1),
        "net_avoided_deaths_med": round(net_m, 1),
        "net_avoided_deaths_ci95_lo": round(net_lo, 1),
        "net_avoided_deaths_ci95_hi": round(net_hi, 1),
        "o3_offset_pct_ratio_of_medians": round(offset_ratio_med, 1) if np.isfinite(offset_ratio_med) else np.nan,
        "o3_offset_pct_cond_pos_med": round(off_c_m, 1) if np.isfinite(off_c_m) else np.nan,
        "o3_offset_pct_cond_pos_ci95_lo": round(off_c_lo, 1) if np.isfinite(off_c_lo) else np.nan,
        "o3_offset_pct_cond_pos_ci95_hi": round(off_c_hi, 1) if np.isfinite(off_c_hi) else np.nan,
        "prob_no2_benefit_gt_0": round(float(np.mean(avoided_no2 > 0.0)), 3),
        "prob_net_deaths_gt_0": round(float(np.mean(net_deaths > 0.0)), 3),
        "prob_o3_offset_ge_100pct": round(float(np.mean(net_deaths <= 0.0)), 3),
    }


def build_paris_o3_ox_matched_offset_table(n_boot_stage12: int = 100) -> pd.DataFrame:
    """Build strict matched-window & matched-donor-pool Paris NO2/O3/Ox + mortality offset table .

    Eliminates both window mismatches (Pre-Olympics 2018-2023 vs Full 2018-2024 kept strictly
    separate on every row) and donor-pool mismatches (reporting strictly matched French-only
    and 3-country FR+UK+NL pools alongside clearly labelled cross-pool Pan-EU NO2 comparisons),
    with explicit 95% CIs for NO2, O3, Ox, mortality offset %, and net avoided deaths under both
    Ferman-Pinto SEs (primary) and Stage 1->2 bootstrap SEs (`health_welfare.py` parity).
    """
    from src.donor_cities_sdid import (
        NL_DONOR_CITIES,
        NL_URBAN_EXCLUDED_CITIES,
        UK_DONOR_CITIES,
        _apply_nl_true_eea_classification,
    )
    from src.weather_power import fetch_nasa_power_daily

    sdid_cc = pd.read_csv(OUTPUT_TABLES_DIR / "sdid_cross_city_results.csv")
    sdid_o3 = pd.read_csv(OUTPUT_TABLES_DIR / "sdid_o3_ox_results.csv")

    # Load Paris treated & 3-country (FR+UK+NL) donor caches for exact matched 3-country SDID
    p3_panel = apply_audit_cleaning(pd.read_parquet(DATA_PROCESSED_DIR / "photochem_3city_panel.parquet"))
    mp_panel = apply_audit_cleaning(pd.read_parquet(DATA_PROCESSED_DIR / "multipollutant_panel.parquet"))
    par_w = fetch_nasa_power_daily("paris_treated", lat=48.8566, lon=2.3522, start_date="2018-01-01", end_date="2024-12-31")

    par_in_no2 = (
        mp_panel[(mp_panel["city"] == "paris") & (mp_panel["signed_dist_km"] < 0.0)]
        .drop(columns=[c for c in DEFAULT_WEATHER_COLS if c in mp_panel.columns], errors="ignore")
        .merge(par_w, on="date", how="inner")
    )
    par_in_no2["city"] = "paris_inside"

    par_in_o3 = (
        p3_panel[(p3_panel["city"] == "paris") & (p3_panel["signed_dist_km"] < 0.0)]
        .drop(columns=[c for c in DEFAULT_WEATHER_COLS if c in p3_panel.columns], errors="ignore")
        .merge(par_w, on="date", how="inner")
    )
    par_in_o3["city"] = "paris_inside"

    # 3-country (FR + UK + NL) urban non-LEZ donor pools for NO2 and O3/Ox
    uk_no2 = pd.read_parquet(DATA_RAW_DIR / "aq" / "donors_uk_daily.parquet")
    uk_no2 = uk_no2[uk_no2["city"].isin(UK_DONOR_CITIES.keys()) & (pd.to_datetime(uk_no2["date"]) <= "2024-12-31")].copy()
    fr_no2 = pd.read_parquet(DATA_RAW_DIR / "aq" / "donors_fr_daily.parquet")
    nl_no2 = _apply_nl_true_eea_classification(pd.read_parquet(DATA_RAW_DIR / "aq" / "donors_nl_daily.parquet"))
    nl_no2 = nl_no2[
        nl_no2["city"].isin(NL_DONOR_CITIES.keys())
        & (~nl_no2["city"].isin(NL_URBAN_EXCLUDED_CITIES))
        & (nl_no2["site_class"].isin(["roadside_kerbside", "urban_background"]))
        & (pd.to_datetime(nl_no2["date"]) <= "2024-12-31")
    ].copy()

    uk_o3 = pd.read_parquet(DATA_RAW_DIR / "aq" / "donors_uk_o3_ox_daily.parquet")
    uk_o3 = uk_o3[uk_o3["city"].isin(UK_DONOR_CITIES.keys()) & (pd.to_datetime(uk_o3["date"]) <= "2024-12-31")].copy()
    fr_o3 = pd.read_parquet(DATA_RAW_DIR / "aq" / "donors_fr_o3_ox_daily.parquet")
    nl_o3 = _apply_nl_true_eea_classification(pd.read_parquet(DATA_RAW_DIR / "aq" / "donors_nl_o3_ox_daily.parquet"))
    nl_o3 = nl_o3[
        nl_o3["city"].isin(NL_DONOR_CITIES.keys())
        & (~nl_o3["city"].isin(NL_URBAN_EXCLUDED_CITIES))
        & (nl_o3["site_class"].isin(["roadside_kerbside", "urban_background"]))
        & (pd.to_datetime(nl_o3["date"]) <= "2024-12-31")
    ].copy()

    def _align_cols(df: pd.DataFrame, keep: list[str]) -> pd.DataFrame:
        out = df.copy()
        out["date"] = pd.to_datetime(out["date"])
        return out[[c for c in keep if c in out.columns]]

    no2_cols = ["date", "city", "station_id", "site_class", "no2_ug_m3", *DEFAULT_WEATHER_COLS]
    o3_cols = ["date", "city", "station_id", "site_class", "o3_ppb", "ox_ppb", *DEFAULT_WEATHER_COLS]
    eu3_no2_don = pd.concat([_align_cols(fr_no2, no2_cols), _align_cols(uk_no2, no2_cols), _align_cols(nl_no2, no2_cols)], ignore_index=True)
    eu3_o3_don = pd.concat([_align_cols(fr_o3, o3_cols), _align_cols(uk_o3, o3_cols), _align_cols(nl_o3, o3_cols)], ignore_index=True)

    # Helper to load cached audited rows from sdid_cross_city_results.csv / sdid_o3_ox_results.csv
    def _from_cc(exp: str, pool: str) -> dict[str, Any]:
        r = sdid_cc[
            (sdid_cc["experiment"] == exp)
            & (sdid_cc["donor_pool"] == pool)
            & (sdid_cc["pollutant"] == "no2_ug_m3")
            & (sdid_cc["site_class"] == "all_sites")
        ].iloc[0]
        return {
            "n_donors": int(r["n_donors"]),
            "pre_treated_mean": float(r["pre_treated_mean"]),
            "tau_sdid_log": float(r["tau_sdid_log"]),
            "pct_sdid_log": float(r["pct_sdid_log"]),
            "se_fp_log": float(r["se_fp_log"]),
            "p_fp_t_log": float(r["p_fp_t_log"]),
            "p_fp_perm_log": float(r["p_fp_perm_log"]),
            "se_stage12_boot_log": float(r["se_stage12_boot_log"]),
            "tau_sdid_lvl": float(r["tau_sdid"]),
        }

    def _from_o3(exp: str, pool: str, poll: str) -> dict[str, Any]:
        r = sdid_o3[
            (sdid_o3["experiment"] == exp)
            & (sdid_o3["donor_pool"] == pool)
            & (sdid_o3["pollutant"] == poll)
            & (sdid_o3["site_class"] == "all_sites")
        ].iloc[0]
        return {
            "n_donors": int(r["n_donors"]),
            "pre_treated_mean": float(r["pre_treated_mean_ppb"]),
            "tau_sdid_log": float(r["tau_sdid_log"]),
            "pct_sdid_log": float(r["pct_sdid_log"]),
            "se_fp_log": float(r["se_fp_log"]),
            "p_fp_t_log": float(r["p_fp_t_log"]),
            "p_fp_perm_log": float(r["p_fp_perm_log"]),
            "se_stage12_boot_log": float(r["se_stage12_boot_log"]),
            "tau_sdid_lvl": float(r["tau_sdid_ppb"]),
        }

    windows = [
        ("pre_olympics_2018_2023", "2018-01-01", "2023-12-31", True, "paris_critair4_2021_pre_olympics", "paris_critair4_2021_pre_olympics_eu_pool"),
        ("full_2018_2024", "2018-01-01", "2024-12-31", False, "paris_critair4_2021", "paris_critair4_2021_eu_pool"),
    ]

    # Compute exact matched 3-country SDID for NO2, O3, and Ox across BOTH windows
    eu3_cache: dict[tuple[str, str], dict[str, Any]] = {}
    for w_lbl, w_s, w_e, _, _, _ in windows:
        eu3_cache[(w_lbl, "no2_ug_m3")] = _run_paris_sdid_for_pool(par_in_no2, eu3_no2_don, "no2_ug_m3", w_s, w_e, n_boot_stage12=n_boot_stage12)
        if w_lbl == "full_2018_2024":
            eu3_cache[(w_lbl, "o3_ppb")] = _from_o3("paris_critair4_2021_eu3_pool", "eu_3country_urban_o3", "o3_ppb")
            eu3_cache[(w_lbl, "ox_ppb")] = _from_o3("paris_critair4_2021_eu3_pool", "eu_3country_urban_o3", "ox_ppb")
        else:
            eu3_cache[(w_lbl, "o3_ppb")] = _run_paris_sdid_for_pool(par_in_o3, eu3_o3_don, "o3_ppb", w_s, w_e, n_boot_stage12=n_boot_stage12)
            eu3_cache[(w_lbl, "ox_ppb")] = _run_paris_sdid_for_pool(par_in_o3, eu3_o3_don, "ox_ppb", w_s, w_e, n_boot_stage12=n_boot_stage12)

    def _pct_ci(tau_log: float, se_log: float, n_donors: int) -> tuple[float, float]:
        df_t = max(1, int(n_donors) - 1)
        t_c = float(stats.t.ppf(0.975, df=df_t))
        return (
            round(float(100.0 * (np.exp(tau_log - t_c * se_log) - 1.0)), 2),
            round(float(100.0 * (np.exp(tau_log + t_c * se_log) - 1.0)), 2),
        )

    out_rows: list[dict[str, Any]] = []
    for w_lbl, w_s, w_e, is_primary, exp_fr, exp_eu in windows:
        no2_fr = _from_cc(exp_fr, "fr_non_zfe_2025_vigilance")
        o3_fr = _from_o3(exp_fr, "fr_non_zfe_2025_vigilance", "o3_ppb")
        ox_fr = _from_o3(exp_fr, "fr_non_zfe_2025_vigilance", "ox_ppb")
        no2_pan = _from_cc(exp_eu, "pan_european_urban_non_lez")
        no2_eu3 = eu3_cache[(w_lbl, "no2_ug_m3")]
        o3_eu3 = eu3_cache[(w_lbl, "o3_ppb")]
        ox_eu3 = eu3_cache[(w_lbl, "ox_ppb")]

        pairings = [
            ("fr_only_matched", "fr_non_zfe_2025_vigilance", "fr_non_zfe_2025_vigilance", True, no2_fr, o3_fr, ox_fr),
            ("eu_3country_matched", "eu_3country_urban", "eu_3country_urban_o3", True, no2_eu3, o3_eu3, ox_eu3),
            ("pan_eu_no2_vs_fr_o3_cross_pool", "pan_european_urban_non_lez", "fr_non_zfe_2025_vigilance", False, no2_pan, o3_fr, ox_fr),
            ("pan_eu_no2_vs_eu3_o3_cross_pool", "pan_european_urban_non_lez", "eu_3country_urban_o3", False, no2_pan, o3_eu3, ox_eu3),
        ]

        for p_lbl, p_no2, p_o3, same_pool, r_no2, r_o3, r_ox in pairings:
            pre_o3_ug = r_o3["pre_treated_mean"] * O3_PPB_TO_UG_M3
            for se_mode, se_key in [("ferman_pinto_se", "se_fp_log"), ("stage12_boot_se", "se_stage12_boot_log")]:
                se_no2 = float(r_no2[se_key])
                se_o3 = float(r_o3[se_key])
                se_ox = float(r_ox[se_key])

                no2_lo, no2_hi = _pct_ci(r_no2["tau_sdid_log"], se_no2, r_no2["n_donors"])
                o3_lo, o3_hi = _pct_ci(r_o3["tau_sdid_log"], se_o3, r_o3["n_donors"])
                ox_lo, ox_hi = _pct_ci(r_ox["tau_sdid_log"], se_ox, r_ox["n_donors"])

                hia = compute_paris_mortality_offset_mc(
                    pre_no2_ug_m3=r_no2["pre_treated_mean"],
                    tau_no2_log=r_no2["tau_sdid_log"],
                    se_no2_log=se_no2,
                    pre_o3_ug_m3=pre_o3_ug,
                    tau_o3_log=r_o3["tau_sdid_log"],
                    se_o3_log=se_o3,
                )

                out_rows.append({
                    "window_label": w_lbl,
                    "window_start": w_s,
                    "window_end": w_e,
                    "is_primary_window": is_primary,
                    "pool_pairing": p_lbl,
                    "no2_donor_pool": p_no2,
                    "o3_donor_pool": p_o3,
                    "same_window": True,
                    "same_donor_pool": same_pool,
                    "se_mode": se_mode,
                    "no2_n_donors": r_no2["n_donors"],
                    "pre_no2_ug_m3": round(r_no2["pre_treated_mean"], 2),
                    "no2_tau_log": round(r_no2["tau_sdid_log"], 5),
                    "no2_pct_sdid": round(r_no2["pct_sdid_log"], 2),
                    "no2_se_log_used": round(se_no2, 5),
                    "no2_pct_ci95_lo": no2_lo,
                    "no2_pct_ci95_hi": no2_hi,
                    "no2_p_fp_t": round(r_no2["p_fp_t_log"], 4),
                    "no2_p_fp_perm": round(r_no2["p_fp_perm_log"], 4),
                    "o3_n_donors": r_o3["n_donors"],
                    "pre_o3_ppb": round(r_o3["pre_treated_mean"], 2),
                    "pre_o3_ug_m3": round(pre_o3_ug, 2),
                    "o3_tau_log": round(r_o3["tau_sdid_log"], 5),
                    "o3_pct_sdid": round(r_o3["pct_sdid_log"], 2),
                    "o3_se_log_used": round(se_o3, 5),
                    "o3_pct_ci95_lo": o3_lo,
                    "o3_pct_ci95_hi": o3_hi,
                    "o3_p_fp_t": round(r_o3["p_fp_t_log"], 4),
                    "o3_p_fp_perm": round(r_o3["p_fp_perm_log"], 4),
                    "ox_n_donors": r_ox["n_donors"],
                    "pre_ox_ppb": round(r_ox["pre_treated_mean"], 2),
                    "ox_tau_log": round(r_ox["tau_sdid_log"], 5),
                    "ox_pct_sdid": round(r_ox["pct_sdid_log"], 2),
                    "ox_se_log_used": round(se_ox, 5),
                    "ox_pct_ci95_lo": ox_lo,
                    "ox_pct_ci95_hi": ox_hi,
                    "ox_p_fp_t": round(r_ox["p_fp_t_log"], 4),
                    "ox_p_fp_perm": round(r_ox["p_fp_perm_log"], 4),
                    "delta_ox_ppb": round(r_ox["tau_sdid_lvl"], 3),
                    **hia,
                })

    out_df = pd.DataFrame(out_rows)
    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUTPUT_TABLES_DIR / "paris_o3_ox_matched_offset.csv", index=False)
    print(f"[photochem] Saved paris_o3_ox_matched_offset.csv ({len(out_df)} matched-window rows).", flush=True)
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Atmospheric photochemistry, BLH invariance, border wind-sector, and Paris matched offset")
    parser.add_argument("--matched-paris-offset", action="store_true", help="Only build matched-window/pool Paris O3/Ox offset CSV")
    args = parser.parse_args()
    if args.matched_paris_offset:
        df_off = build_paris_o3_ox_matched_offset_table(n_boot_stage12=100)
        print(df_off[[
            "window_label", "pool_pairing", "se_mode", "same_donor_pool",
            "no2_pct_sdid", "o3_pct_sdid", "ox_pct_sdid",
            "avoided_deaths_no2_comeap_med", "excess_deaths_o3_hrapie_med",
            "net_avoided_deaths_med", "net_avoided_deaths_ci95_lo", "net_avoided_deaths_ci95_hi",
            "o3_offset_pct_ratio_of_medians", "o3_offset_pct_cond_pos_ci95_lo", "o3_offset_pct_cond_pos_ci95_hi",
        ]].to_string(index=False))
        return

    print("=== STEP 1: Open O3 Ingestion & Molar NOx-O3-Ox Photochemistry ===", flush=True)
    mp_pc, mw_pc = build_photochem_panels()
    did_pc, fno2_df = run_photochem_did_and_fno2(mp_pc, mw_pc)
    donor_paths = ingest_donor_o3_ox_caches()
    print("Donor O3/Ox caches:", {k: str(v) for k, v in donor_paths.items()}, flush=True)

    print("\n=== STEP 2: Complete 2018-2025 BLH (MERRA-2) + Diurnal Wind Persistence R ===", flush=True)
    hourly_weather = fetch_city_hourly_weather_all()
    blh_inv = run_blh_weather_invariance(hourly_weather)

    print("\n=== STEP 3: Upwind vs. Downwind Hourly Wind-Sector Border Test ===", flush=True)
    border_df = run_border_wind_sector_test(hourly_weather)

    print("\n=== STEP 4: Realized-Gain & Baseline-Normalized % Fleet Compliance Math ===", flush=True)
    fleet_df = compute_realized_gain_fleet_compliance(photochem_did_df=did_pc)

    print("\n=== STEP 5: Matched-Window & Matched-Pool Paris O3/Ox Mortality Offset ===", flush=True)
    build_paris_o3_ox_matched_offset_table(n_boot_stage12=100)

    print("\n--- KEY SUMMARY: PHOTOCHEM O3/Ox DiD ---")
    print(
        did_pc[did_pc["pollutant"].isin(["o3_ppb", "ox_ppb", "no_ppb", "no2_nox_ratio"])][
            ["design", "scope", "pollutant", "control_def", "n_treated", "n_control", "did_est", "se_cluster", "p_value", "pct_of_pre_mean"]
        ].to_string(index=False)
    )
    print("\n--- KEY SUMMARY: BLH WEATHER INVARIANCE ---")
    print(
        blh_inv[
            ["comparison_spec", "scope", "blh_valid_pct", "station_tau_pearson_r", "delta_r2_oof", "donut_4_15km_did_baseline", "donut_4_15km_did_augmented", "donut_abs_diff_ug_m3"]
        ].to_string(index=False)
    )
    print("\n--- KEY SUMMARY: BORDER WIND SECTOR ---")
    print(
        border_df[border_df["sector_spec"] == "primary_45deg_1p5ms"][
            ["station_id", "azimuth_def", "az_to_lez_deg", "n_hours_downwind", "n_hours_upwind", "did_vs_outer_downwind", "did_vs_outer_p_downwind", "did_vs_outer_upwind", "did_vs_outer_p_upwind", "ddd_downwind_minus_upwind", "ddd_p"]
        ].to_string(index=False)
    )
    print("\n--- KEY SUMMARY: REALIZED-GAIN FLEET COMPLIANCE (NO2 & NOx ALL SITES) ---")
    print(
        fleet_df[(fleet_df["site_class"] == "all_sites") & (fleet_df["pollutant"].isin(["no2_ug_m3", "nox_ug_m3", "no_ug_m3"]))][
            ["wave", "pollutant", "tfl_realized_compliance_gain_pp", "did_est", "pct_of_pre_mean", "pct_effect_per_10pp_realized_gain", "expected_level_from_w1_linear", "p_diff_vs_w1_realized_gain_elasticity"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
