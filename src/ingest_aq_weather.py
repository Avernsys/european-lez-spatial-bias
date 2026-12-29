"""Real Air Quality & NASA POWER MERRA-2 Weather Ingestion Pipeline (Milestone M3).

IMPORTANT: Run ONLY AFTER Milestone M2 (Ex-Ante Bypass Detour Index) is frozen and
verified in `outputs/bypass_index_frozen_manifest.json` (zero outcome snooping).

Sources (zero auth, verified HTTP 200 in docs/LITERATURE_NOTES.md):
  - London: Imperial ERG LondonAir pre-compiled hourly RData archive
    (`https://londonair.org.uk/r_data/{CODE}_{YEAR}.RData`, OGL v2.0) + LAQN site
    metadata (`GroupName=All`, spatially clipped to <=15 km outside 2023 ULEZ boundary).
  - Paris: Official French Ministry / LCSQA-INERIS Dataset D XML (`data.gouv.fr`,
    Licence Ouverte 2.0) for exact WGS84 coordinates + EEA metadata TSV for station types +
    EEA Air Quality Download API native Parquet (`E1a` verified + `E2a` UTD).
  - Amsterdam: Official Dutch RIVM Luchtmeetnet REST API (`api.luchtmeetnet.nl/open_api/stations`,
    CC0) for exact WGS84 coordinates & types + accredited RIVM yearly CSVs (`2019–2025`, CC0).
  - Istanbul: IBB Open Data API descriptive station inventory check ONLY (zero causal claim).
  - Meteorology (Primary): NASA Langley Research Center POWER MERRA-2 daily + hourly
    hypsometric PBL height & wind persistence `R` (US Gov Public Domain, 100.0% complete
    with 0 daily BLH NaNs). Optional commercial-safe Copernicus CDS ERA5
    (`reanalysis-era5-single-levels`, C3S License) is gated strictly behind
    `--weather-backend cds-era5` and requires `~/.cdsapirc` or `CDSAPI_KEY`.

Outputs:
  - data/processed/aq_weather_panel.parquet      (gitignored daily panel)
  - outputs/tables/station_inventory.csv         (station metadata, distances, QA flags)
  - outputs/tables/data_coverage_summary.csv     (city & ring coverage / missingness summary)

Usage:
    .venv/bin/python -m src.ingest_aq_weather
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import math
import os
import tempfile
import time
import warnings
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rdata
import requests
import yaml
from shapely.ops import unary_union

from src.fetch_policies import CITY_UTM_EPSG, load_city_lez_polygon
from src.donut_did import assign_donut_ring
from src.weather_power import fetch_city_merra2_with_blh

warnings.filterwarnings("ignore", category=UserWarning, module="rdata")

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = REPO_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = REPO_ROOT / "data" / "processed"
OUTPUT_TABLES_DIR = REPO_ROOT / "outputs" / "tables"

HDR = {"User-Agent": "AvernsysLabsResearch/0.1 (academic-lez-study)"}

EEA_META_URL = "https://ereporting.blob.core.windows.net/downloadservice/metadata.csv"
EEA_PARQUET_API = "https://eeadmz1-downloads-api-appservice.azurewebsites.net/ParquetFile/urls"
FR_LCSQA_XML_URL = (
    "https://static.data.gouv.fr/resources/"
    "donnees-temps-reel-de-mesure-des-concentrations-de-polluants-atmospheriques-reglementes-1/"
    "20260825-130000/fr-2026-d-07082026-1.xml"
)
NL_LUCHTMEETNET_STATIONS_URL = "https://api.luchtmeetnet.nl/open_api/stations"
LAQN_SITES_ALL_URL = "https://api.erg.ic.ac.uk/AirQuality/Information/MonitoringSites/GroupName=All/Json"
LONDONAIR_RDATA_URL = "https://londonair.org.uk/r_data/{code}_{year}.RData"
CDS_ERA5_DATASET = "reanalysis-era5-single-levels"
CDS_DEFAULT_URL = "https://cds.climate.copernicus.eu/api"
IBB_STATIONS_URL = "https://api.ibb.gov.tr/havakalitesi/OpenDataPortalHandler/GetAQIStations"

CITY_WINDOWS: dict[str, tuple[str, str]] = {
    "london": ("2020-01-01", "2025-09-30"),
    "paris": ("2018-01-01", "2024-12-31"),
    "amsterdam": ("2019-01-01", "2024-12-31"),
}

# extended temporal windows:
# - Backfill to 2016-01-01 (London & Paris) for Wave 1 announcement/anticipation pre-trends
# - Forward extension through 2025-12-31 (100% ratified full calendar year across all registries)
#   and 2026-11-30 (provisional/UTD extension matching NASA POWER MERRA-2 completeness).
RATIFIED_CUTOFF_DATE = "2025-12-31"
PROVISIONAL_CUTOFF_DATE = "2026-11-30"
EXTENDED_CITY_WINDOWS: dict[str, tuple[str, str]] = {
    "london": ("2016-01-01", PROVISIONAL_CUTOFF_DATE),
    "paris": ("2016-01-01", PROVISIONAL_CUTOFF_DATE),
    "amsterdam": ("2019-01-01", PROVISIONAL_CUTOFF_DATE),
}
RIVM_ACTUEEL_BASE_URL = "https://data.rivm.nl/data/luchtmeetnet/Actueel-jaar"
NO_TO_NO2_MASS_RATIO_INGEST = 46.0055 / 30.0061


def classify_eea_verification(
    verif_values: pd.Series | np.ndarray,
    default_status: str = "ratified",
) -> np.ndarray:
    """Classify official EEA `Verification` flag into `ratified` (1) vs `provisional` (2, 3).

    EEA AQ e-Reporting specification:
      - Verification == 1: Verified / ratified (E1a official annual submission)
      - Verification == 2: Preliminary verified (E2a UTD)
      - Verification == 3: Not verified / provisional (E2a UTD)
    """
    arr = pd.to_numeric(pd.Series(verif_values), errors="coerce").to_numpy(dtype=float)
    out = np.full(len(arr), default_status, dtype=object)
    out[arr == 1.0] = "ratified"
    out[np.isin(arr, [2.0, 3.0])] = "provisional"
    return out


def parse_rivm_timestamp_utc_date(ts_series: pd.Series) -> pd.Series:
    """Convert RIVM ISO8601 timestamps (fixed CET +01:00) to naive UTC calendar dates.

    Ensures Amsterdam daily aggregation aligns on 00:00-23:00 UTC boundaries matching
    London (LAQN/AURN), Paris (EEA), and ERA5/NASA POWER meteorology rather than
    truncating the local +01:00 string prefix (`parts[9][:10]`).
    """
    return pd.to_datetime(ts_series, utc=True, errors="coerce").dt.tz_localize(None).dt.floor("D")


def _stream_rivm_csv_daily(
    url: str,
    target_codes: set[str],
    poll_col: str,
    data_status: str,
    upper_bound: float,
) -> pd.DataFrame | None:
    """Stream a semicolon-delimited RIVM Luchtmeetnet CSV (Vastgesteld or Actueel) into UTC daily means."""
    try:
        r = requests.get(url, headers=HDR, timeout=120, stream=True)
        if r.status_code != 200:
            return None
        rows_buf: list[tuple[str, str, float]] = []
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
            if 0.0 <= val <= upper_bound:
                rows_buf.append((loc, parts[9].strip(), val))
        if not rows_buf:
            return None
        df = pd.DataFrame(rows_buf, columns=["raw_station_code", "ts_str", "val"])
        df["date"] = parse_rivm_timestamp_utc_date(df["ts_str"])
        df = df.dropna(subset=["date"])
        if df.empty:
            return None
        daily = df.groupby(["raw_station_code", "date"], as_index=False).agg(
            val=("val", "mean"), n_hrs=("val", "count")
        )
        daily = daily[daily["n_hrs"] >= 18].drop(columns=["n_hrs"])
        if daily.empty:
            return None
        daily["poll_col"] = poll_col
        daily["data_status"] = data_status
        return daily[["raw_station_code", "date", "poll_col", "val", "data_status"]]
    except Exception:
        return None


def ingest_amsterdam_rivm_extended(
    start_date: str = "2019-01-01",
    end_date: str = PROVISIONAL_CUTOFF_DATE,
    nl_coords: pd.DataFrame | None = None,
    ratified_cutoff: str = RATIFIED_CUTOFF_DATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ingest extended Amsterdam RIVM panel (NO2, NO, NOx, PM2.5, PM10, O3) with ratification tags.

    Combines:
      - Ratified full-year CSVs from `Vastgesteld-jaar/{yr}/{yr}_{poll}.csv` (2019-2025, `ratified`)
      - Provisional monthly CSVs from `Actueel-jaar/{yr}_{mm:02d}_{poll}.csv` (2026-01..2026-11, `provisional`)
    """
    if nl_coords is None:
        nl_coords = _load_nl_station_coords()
    geo_st = compute_signed_distances(nl_coords, city="amsterdam")
    geo_st = geo_st[geo_st["signed_dist_km"] <= 15.0].copy()
    geo_st["station_type"] = geo_st["station_type_nl"].apply(
        lambda t: "background" if str(t) == "unknown" else str(t)
    )
    geo_st["site_class"] = geo_st["station_type"].apply(
        lambda t: "roadside_kerbside" if t == "traffic" else ("industrial" if t == "industrial" else "urban_background")
    )
    geo_st["station_id"] = "amsterdam_" + geo_st["raw_station_code"].astype(str)
    geo_st["station_area"] = geo_st["station_type"]
    geo_st["city"] = "amsterdam"
    geo_st["data_source"] = "rivm_luchtmeetnet_vastgesteld_actueel"

    target_codes = set(geo_st["raw_station_code"].astype(str))
    dt_start = pd.Timestamp(start_date)
    dt_end = pd.Timestamp(end_date)
    dt_rat = pd.Timestamp(ratified_cutoff)

    poll_specs = [
        ("NO2", "no2_ug_m3", 300.0),
        ("NO", "no_ug_m3", 1000.0),
        ("PM25", "pm25_ug_m3", 300.0),
        ("PM10", "pm10_ug_m3", 400.0),
        ("O3", "o3_ug_m3", 400.0),
    ]
    cache_dir = DATA_RAW_DIR / "aq" / "rivm_amsterdam_ext2026"
    cache_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[str, Path, str, str, float]] = []
    for yr in range(dt_start.year, min(dt_end.year, dt_rat.year) + 1):
        for r_poll, p_col, hi in poll_specs:
            url = f"https://data.rivm.nl/data/luchtmeetnet/Vastgesteld-jaar/{yr}/{yr}_{r_poll}.csv"
            cp = cache_dir / f"ams_rat_{yr}_{r_poll}.parquet"
            jobs.append((url, cp, p_col, "ratified", hi))
    if dt_end > dt_rat:
        for yr in range(dt_rat.year + 1, dt_end.year + 1):
            m_end = dt_end.month if yr == dt_end.year else 12
            for mm in range(1, m_end + 1):
                for r_poll, p_col, hi in poll_specs:
                    url = f"{RIVM_ACTUEEL_BASE_URL}/{yr}_{mm:02d}_{r_poll}.csv"
                    cp = cache_dir / f"ams_prov_{yr}_{mm:02d}_{r_poll}.parquet"
                    jobs.append((url, cp, p_col, "provisional", hi))

    def _run_job(job: tuple[str, Path, str, str, float]) -> pd.DataFrame | None:
        url, cp, p_col, status, hi = job
        if cp.exists():
            return pd.read_parquet(cp)
        res = _stream_rivm_csv_daily(url, target_codes, p_col, status, hi)
        if res is not None and not res.empty:
            res.to_parquet(cp, index=False)
        return res

    parts: list[pd.DataFrame] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_run_job, jobs):
            if res is not None and not res.empty:
                parts.append(res)

    if not parts:
        return pd.DataFrame(), pd.DataFrame()

    all_d = pd.concat(parts, ignore_index=True)
    all_d["date"] = pd.to_datetime(all_d["date"])
    all_d = all_d[(all_d["date"] >= dt_start) & (all_d["date"] <= dt_end)].copy()
    all_d["prio"] = np.where(all_d["data_status"] == "ratified", 1, 2)
    all_d = (
        all_d.sort_values(["raw_station_code", "date", "poll_col", "prio"])
        .groupby(["raw_station_code", "date", "poll_col"], as_index=False)
        .agg(val=("val", "first"), data_status=("data_status", "first"))
    )

    piv = all_d.pivot_table(
        index=["raw_station_code", "date"], columns="poll_col", values="val", aggfunc="mean"
    ).reset_index()
    status_day = (
        all_d.groupby(["raw_station_code", "date"], as_index=False)["data_status"]
        .agg(lambda s: "ratified" if (s == "ratified").all() else "provisional")
    )
    piv = piv.merge(status_day, on=["raw_station_code", "date"], how="left")
    for pc in ("no2_ug_m3", "no_ug_m3", "pm25_ug_m3", "pm10_ug_m3", "o3_ug_m3"):
        if pc not in piv.columns:
            piv[pc] = np.nan
    piv["nox_ug_m3"] = piv["no2_ug_m3"] + NO_TO_NO2_MASS_RATIO_INGEST * piv["no_ug_m3"]
    piv["is_ratified"] = piv["data_status"] == "ratified"

    meta_cols = [
        "station_id", "raw_station_code", "station_name", "station_type", "site_class",
        "station_area", "latitude", "longitude", "signed_dist_km", "ring", "city", "data_source",
    ]
    st_meta = geo_st[meta_cols].copy()
    merged = piv.merge(st_meta, on="raw_station_code", how="inner")
    return merged, st_meta



def compute_signed_distances(
    stations_df: pd.DataFrame,
    city: str,
    lat_col: str = "latitude",
    lon_col: str = "longitude",
) -> pd.DataFrame:
    """Compute exact metric signed distance (km) to official LEZ polygon (<0 inside, >0 outside)."""
    epsg = CITY_UTM_EPSG[city]
    lez_gdf, _ = load_city_lez_polygon(city)
    lez_metric = gpd.GeoSeries([unary_union(lez_gdf.geometry)], crs="EPSG:4326").to_crs(epsg=epsg).iloc[0]
    boundary = lez_metric.boundary

    pts = gpd.GeoDataFrame(
        stations_df[[lat_col, lon_col]].copy(),
        geometry=gpd.points_from_xy(stations_df[lon_col], stations_df[lat_col]),
        crs="EPSG:4326",
    ).to_crs(epsg=epsg)

    dist_km = pts.geometry.distance(boundary).to_numpy() / 1000.0
    inside = pts.geometry.within(lez_metric).to_numpy()
    out = stations_df.copy()
    out["signed_dist_km"] = np.where(inside, -dist_km, dist_km)
    out["ring"] = out["signed_dist_km"].apply(assign_donut_ring)
    return out


def _normalize_station_type(raw_type: Any) -> str:
    s = str(raw_type or "").strip().lower()
    if any(k in s for k in ("traffic", "kerb", "road", "verkeer")):
        return "traffic"
    if "industr" in s:
        return "industrial"
    if any(k in s for k in ("background", "suburban", "rural", "urban", "regional", "stad", "overig")):
        return "background"
    return "unknown"


def _has_cds_credentials(rc_path: Path | None = None) -> tuple[bool, str | None, str | None]:
    """Check for Copernicus CDS API credentials via `CDSAPI_KEY` env var or `~/.cdsapirc`."""
    env_key = os.environ.get("CDSAPI_KEY", "").strip()
    env_url = os.environ.get("CDSAPI_URL", CDS_DEFAULT_URL).strip() or CDS_DEFAULT_URL
    if env_key:
        return True, env_url, env_key
    cfg_path = rc_path if rc_path is not None else Path.home() / ".cdsapirc"
    if cfg_path.exists():
        text = cfg_path.read_text(encoding="utf-8", errors="ignore")
        if "key:" in text:
            return True, None, None
    return False, None, None


def _aggregate_era5_hourly_to_daily(hdf: pd.DataFrame) -> pd.DataFrame:
    """Convert hourly ERA5 single-level variables (SI units) into standardized daily covariates.

    Expected columns in `hdf`:
      - `time`: timestamp (UTC)
      - `t2m`: 2m temperature (K)
      - `d2m`: 2m dewpoint temperature (K)
      - `tp`: total precipitation (m per hour)
      - `sp`: surface pressure (Pa)
      - `u10`, `v10`: 10m wind components (m/s)
      - `ssrd`: surface solar radiation downwards (J/m^2 per hour)
      - `blh` (optional): boundary layer height (m)
    """
    df = hdf.copy()
    df["date"] = pd.to_datetime(df["time"], utc=True).dt.tz_localize(None).dt.floor("D")
    t_c = pd.to_numeric(df["t2m"], errors="coerce") - 273.15
    td_c = pd.to_numeric(df["d2m"], errors="coerce") - 273.15
    # Magnus-Tetens saturation vapor pressure formula for relative humidity (%)
    es_t = np.exp((17.625 * t_c) / (243.04 + t_c))
    es_td = np.exp((17.625 * td_c) / (243.04 + td_c))
    rh = np.clip(100.0 * (es_td / np.maximum(es_t, 1e-12)), 0.0, 100.0)

    u10 = pd.to_numeric(df["u10"], errors="coerce")
    v10 = pd.to_numeric(df["v10"], errors="coerce")
    wspd = np.hypot(u10, v10)
    # Meteorological wind direction (where wind blows FROM: atan2(-u, -v))
    wdir_rad = np.arctan2(-u10, -v10)

    df["temp_c"] = t_c
    df["rel_humidity_pct"] = rh
    df["precip_mm"] = pd.to_numeric(df["tp"], errors="coerce") * 1000.0
    df["pressure_hpa"] = pd.to_numeric(df["sp"], errors="coerce") / 100.0
    df["wind_speed_ms"] = wspd
    df["u_dir"] = np.sin(wdir_rad)
    df["v_dir"] = np.cos(wdir_rad)
    df["solar_rad_mj"] = pd.to_numeric(df["ssrd"], errors="coerce") / 1e6
    df["boundary_layer_height_m"] = (
        pd.to_numeric(df["blh"], errors="coerce") if "blh" in df.columns else np.nan
    )

    daily = (
        df.groupby("date", as_index=False)
        .agg(
            temp_c=("temp_c", "mean"),
            rel_humidity_pct=("rel_humidity_pct", "mean"),
            precip_mm=("precip_mm", "sum"),
            pressure_hpa=("pressure_hpa", "mean"),
            wind_speed_ms=("wind_speed_ms", "mean"),
            u_dir=("u_dir", "mean"),
            v_dir=("v_dir", "mean"),
            solar_rad_mj=("solar_rad_mj", "sum"),
            boundary_layer_height_m=("boundary_layer_height_m", "mean"),
        )
    )
    persistence_r = np.hypot(daily["u_dir"], daily["v_dir"])
    daily["wind_persistence_R"] = np.clip(persistence_r, 0.0, 1.0)
    norm = persistence_r.replace(0.0, 1.0)
    daily["wind_dir_sin"] = daily["u_dir"] / norm
    daily["wind_dir_cos"] = daily["v_dir"] / norm
    daily = daily.drop(columns=["u_dir", "v_dir"])

    daily["day_of_week"] = daily["date"].dt.day_of_week.astype(float)
    doy = daily["date"].dt.day_of_year.to_numpy(dtype=float)
    daily["day_of_year_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    daily["day_of_year_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
    daily["is_weekend"] = (daily["day_of_week"] >= 5).astype(float)
    return daily


def _read_cds_netcdf_to_hourly_df(nc_or_zip_path: Path, lat: float, lon: float) -> pd.DataFrame:
    """Open a downloaded Copernicus CDS NetCDF (or ZIP-wrapped NetCDF) and extract point series."""
    import xarray as xr

    nc_paths: list[Path] = []
    tmp_dir_ctx = None
    if zipfile.is_zipfile(nc_or_zip_path):
        tmp_dir_ctx = tempfile.TemporaryDirectory()
        with zipfile.ZipFile(nc_or_zip_path, "r") as zf:
            zf.extractall(tmp_dir_ctx.name)
            nc_paths = sorted(Path(tmp_dir_ctx.name).rglob("*.nc"))
    else:
        nc_paths = [nc_or_zip_path]

    if not nc_paths:
        if tmp_dir_ctx is not None:
            tmp_dir_ctx.cleanup()
        raise RuntimeError(f"No .nc files found inside CDS download: {nc_or_zip_path}")

    datasets = []
    try:
        for p in nc_paths:
            ds = None
            last_exc: Exception | None = None
            for eng in (None, "netcdf4", "h5netcdf", "scipy"):
                try:
                    ds = xr.open_dataset(p, engine=eng) if eng else xr.open_dataset(p)
                    break
                except Exception as exc:
                    last_exc = exc
            if ds is None:
                raise RuntimeError(
                    f"Unable to open CDS NetCDF file {p} with xarray (install netCDF4 or h5netcdf): {last_exc}"
                )
            lat_dim = "latitude" if "latitude" in ds.dims or "latitude" in ds.coords else "lat"
            lon_dim = "longitude" if "longitude" in ds.dims or "longitude" in ds.coords else "lon"
            pt = ds.sel({lat_dim: lat, lon_dim: lon}, method="nearest")
            datasets.append(pt.load())
            ds.close()

        merged = xr.merge(datasets, compat="override")
        hdf = merged.to_dataframe().reset_index()
        if "valid_time" in hdf.columns and "time" not in hdf.columns:
            hdf = hdf.rename(columns={"valid_time": "time"})
        return hdf
    finally:
        if tmp_dir_ctx is not None:
            tmp_dir_ctx.cleanup()


def _fetch_cds_era5_point(
    lat: float,
    lon: float,
    start_date: str,
    end_date: str,
    cache_path: Path,
    rc_path: Path | None = None,
) -> pd.DataFrame:
    """Download and daily-aggregate ERA5 hourly covariates via Copernicus Climate Data Store (C3S).

    Preserves existing local `data/raw/weather/era5_*.parquet` caches for deterministic offline
    re-runs. If a cache is absent and CDS credentials (`~/.cdsapirc` or `CDSAPI_KEY`) are not
    configured, raises a RuntimeError with clear setup instructions.
    """
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        return pd.read_parquet(cache_path)

    has_creds, env_url, env_key = _has_cds_credentials(rc_path=rc_path)
    if not has_creds:
        raise RuntimeError(
            "Copernicus Climate Data Store (CDS) credentials are required to download fresh ERA5 "
            "meteorology under the commercial-friendly C3S license (local cache not found at "
            f"{cache_path}).\n"
            "Setup instructions:\n"
            "  1. Register a free account at https://cds.climate.copernicus.eu/ and accept the "
            "ERA5 single-levels C3S License Terms.\n"
            "  2. Create ~/.cdsapirc containing:\n"
            f"       url: {CDS_DEFAULT_URL}\n"
            "       key: <YOUR_PERSONAL_ACCESS_TOKEN>\n"
            "     OR export CDSAPI_KEY=<YOUR_PERSONAL_ACCESS_TOKEN> in your shell environment.\n"
            "  3. Re-run `python -m src.ingest_aq_weather`."
        )

    import cdsapi

    client = (
        cdsapi.Client(url=env_url, key=env_key, quiet=True)
        if env_key
        else cdsapi.Client(quiet=True)
    )

    dt_start = pd.Timestamp(start_date)
    dt_end = pd.Timestamp(end_date)
    # Small 0.5-deg bounding box around city centroid [North, West, South, East]
    area = [round(lat + 0.25, 3), round(lon - 0.25, 3), round(lat - 0.25, 3), round(lon + 0.25, 3)]
    cds_vars = [
        "2m_temperature",
        "2m_dewpoint_temperature",
        "total_precipitation",
        "surface_pressure",
        "10m_u_component_of_wind",
        "10m_v_component_of_wind",
        "surface_solar_radiation_downwards",
        "boundary_layer_height",
    ]
    hours = [f"{h:02d}:00" for h in range(24)]
    days = [f"{d:02d}" for d in range(1, 32)]

    daily_parts: list[pd.DataFrame] = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        for yr in range(dt_start.year, dt_end.year + 1):
            m_start = dt_start.month if yr == dt_start.year else 1
            m_end = dt_end.month if yr == dt_end.year else 12
            months = [f"{m:02d}" for m in range(m_start, m_end + 1)]
            target_nc = Path(tmp_dir) / f"era5_{yr}.nc"
            req = {
                "product_type": ["reanalysis"],
                "variable": cds_vars,
                "year": [str(yr)],
                "month": months,
                "day": days,
                "time": hours,
                "data_format": "netcdf",
                "download_format": "unarchived",
                "area": area,
            }
            client.retrieve(CDS_ERA5_DATASET, req, str(target_nc))
            hdf = _read_cds_netcdf_to_hourly_df(target_nc, lat=lat, lon=lon)
            daily_parts.append(_aggregate_era5_hourly_to_daily(hdf))

    daily = pd.concat(daily_parts, ignore_index=True)
    daily = daily[(daily["date"] >= dt_start) & (daily["date"] <= dt_end)].sort_values("date").reset_index(drop=True)
    daily.to_parquet(cache_path, index=False)
    return daily


def fetch_city_weather(
    city: str,
    start_date: str,
    end_date: str,
    weather_backend: str = "merra2",
) -> pd.DataFrame:
    """Fetch commercial-safe daily meteorology at city LEZ centroid.

    Primary backend (`merra2`): 100%-complete US Gov Public Domain NASA POWER MERRA-2
    daily covariates joined with daily-aggregated hourly hypsometric BLH & wind persistence R.
    Optional backend (`cds-era5`): direct Copernicus Climate Data Store ERA5 single-levels
    reanalysis (requires explicit opt-in via `--weather-backend cds-era5` and CDS credentials;
    never silently reads legacy non-commercial ERA5 cache files).
    """
    backend = str(weather_backend).lower().strip()
    if backend == "merra2":
        lez_gdf, _ = load_city_lez_polygon(city)
        c = unary_union(lez_gdf.geometry).centroid
        print(
            f"[weather/{city}] Loading NASA POWER MERRA-2 + hypsometric BLH ({c.y:.4f}, {c.x:.4f}) {start_date}..{end_date}...",
            flush=True,
        )
        return fetch_city_merra2_with_blh(
            city=city,
            start_date=start_date,
            end_date=end_date,
            lat=float(c.y),
            lon=float(c.x),
            cache_dir=DATA_RAW_DIR / "weather",
        )

    if backend == "cds-era5":
        w_dir = DATA_RAW_DIR / "weather"
        cache_path = w_dir / f"cds_era5_{city}_{start_date}_{end_date}.parquet"
        lez_gdf, _ = load_city_lez_polygon(city)
        c = unary_union(lez_gdf.geometry).centroid
        print(
            f"[weather/{city}] Loading direct Copernicus CDS ERA5 ({c.y:.4f}, {c.x:.4f}) {start_date}..{end_date}...",
            flush=True,
        )
        wdf = _fetch_cds_era5_point(c.y, c.x, start_date, end_date, cache_path)
        wdf["city"] = city
        return wdf

    raise ValueError(f"Unsupported weather_backend={weather_backend!r}; expected 'merra2' or 'cds-era5'.")


def _load_eea_metadata() -> pd.DataFrame:
    """Download and cache official EEA station metadata TSV."""
    meta_path = DATA_RAW_DIR / "aq" / "eea_metadata.csv"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    if not meta_path.exists():
        print(f"[eea] Downloading official station metadata ({EEA_META_URL})...", flush=True)
        r = requests.get(EEA_META_URL, headers=HDR, timeout=120)
        r.raise_for_status()
        meta_path.write_bytes(r.content)
    return pd.read_csv(meta_path, sep="\t", low_memory=False)


def _load_fr_station_coords() -> pd.DataFrame:
    """Parse official French Ministry / LCSQA-INERIS Dataset D XML for exact station WGS84 coords."""
    xml_path = DATA_RAW_DIR / "aq" / "fr_lcsqa_dataset_d.xml"
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    if not xml_path.exists():
        print("[eea/paris] Downloading French LCSQA Dataset D station metadata XML...", flush=True)
        r = requests.get(FR_LCSQA_XML_URL, headers=HDR, timeout=90)
        r.raise_for_status()
        xml_path.write_bytes(r.content)

    root = ET.fromstring(xml_path.read_bytes())
    rows: list[dict[str, Any]] = []
    for el in root.iter():
        if el.tag.endswith("AQD_Station"):
            eoi, name, pos = None, None, None
            for ch in el.iter():
                t = ch.tag.split("}")[-1]
                if t == "EUStationCode" and ch.text:
                    eoi = ch.text.strip()
                elif t == "name" and ch.text and name is None:
                    name = ch.text.strip()
                elif t == "pos" and ch.text:
                    pos = ch.text.strip()
            if eoi and pos:
                parts = pos.split()
                if len(parts) >= 2:
                    rows.append(
                        {
                            "raw_station_code": eoi,
                            "station_name": name or eoi,
                            "latitude": float(parts[0]),
                            "longitude": float(parts[1]),
                        }
                    )
    return pd.DataFrame(rows).drop_duplicates(subset=["raw_station_code"]).reset_index(drop=True)


def _load_nl_station_coords() -> pd.DataFrame:
    """Fetch official Dutch RIVM Luchtmeetnet station WGS84 coordinates, names & types."""
    cache_p = DATA_RAW_DIR / "aq" / "nl_luchtmeetnet_stations.json"
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    if cache_p.exists():
        return pd.DataFrame(json.loads(cache_p.read_text(encoding="utf-8")))

    print("[eea/amsterdam] Fetching Dutch RIVM Luchtmeetnet station coordinates...", flush=True)
    numbers: list[str] = []
    page = 1
    while True:
        r = requests.get(NL_LUCHTMEETNET_STATIONS_URL, params={"page": page}, headers=HDR, timeout=30)
        r.raise_for_status()
        js = r.json()
        for item in js.get("data", []):
            if item.get("number"):
                numbers.append(str(item["number"]))
        last_page = int(js.get("pagination", {}).get("last_page", page))
        if page >= last_page:
            break
        page += 1

    def _get_detail(num: str) -> dict[str, Any] | None:
        try:
            rd = requests.get(f"{NL_LUCHTMEETNET_STATIONS_URL}/{num}", headers=HDR, timeout=20)
            if rd.status_code != 200:
                return None
            d = rd.json().get("data", {})
            coords = d.get("geometry", {}).get("coordinates", [])
            if len(coords) < 2:
                return None
            return {
                "raw_station_code": num,
                "station_name": str(d.get("location", num)),
                "station_type_nl": _normalize_station_type(d.get("type", "")),
                "longitude": float(coords[0]),
                "latitude": float(coords[1]),
            }
        except Exception:
            return None

    rows: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for res in ex.map(_get_detail, sorted(set(numbers))):
            if res is not None:
                rows.append(res)

    cache_p.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return pd.DataFrame(rows)


def _download_eea_parquet_urls(country: str, pollutants: list[str], dataset: int) -> list[str]:
    payload = {"countries": [country], "cities": [], "pollutants": pollutants, "dataset": dataset}
    r = requests.post(EEA_PARQUET_API, json=payload, headers=HDR, timeout=90)
    r.raise_for_status()
    return [ln.strip() for ln in r.text.splitlines() if ln.strip().startswith("http")]


def ingest_amsterdam_rivm(
    start_date: str,
    end_date: str,
    nl_coords: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ingest official accredited Dutch RIVM Luchtmeetnet yearly CSVs (2019–2025, CC0)."""
    geo_st = compute_signed_distances(nl_coords, city="amsterdam")
    geo_st = geo_st[geo_st["signed_dist_km"] <= 15.0].copy()
    # RIVM classifies non-traffic/non-industrial municipal background monitors as "Other" -> background
    geo_st["station_type"] = geo_st["station_type_nl"].apply(
        lambda t: "background" if str(t) == "unknown" else str(t)
    )
    geo_st["station_id"] = "amsterdam_" + geo_st["raw_station_code"].astype(str)
    geo_st["station_area"] = geo_st["station_type"]
    geo_st["city"] = "amsterdam"
    geo_st["data_source"] = "rivm_luchtmeetnet_validated_csv"

    target_codes = set(geo_st["raw_station_code"])
    dt_start = pd.Timestamp(start_date)
    dt_end = pd.Timestamp(end_date)
    years = list(range(dt_start.year, dt_end.year + 1))

    cache_dir = DATA_RAW_DIR / "aq" / "rivm_amsterdam"
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[rivm/amsterdam] Ingesting RIVM validated yearly CSVs ({years[0]}–{years[-1]}) "
        f"for {len(target_codes)} stations <=15 km...",
        flush=True,
    )

    def _fetch_year_poll(yr_poll: tuple[int, str]) -> pd.DataFrame | None:
        yr, poll = yr_poll
        cache_p = cache_dir / f"ams_{yr}_{poll}.parquet"
        if cache_p.exists():
            return pd.read_parquet(cache_p)
        url = f"https://data.rivm.nl/data/luchtmeetnet/Vastgesteld-jaar/{yr}/{yr}_{poll}.csv"
        try:
            r = requests.get(url, headers=HDR, timeout=120, stream=True)
            if r.status_code != 200:
                return None
            # Stream line-by-line keeping only our <=15 km Amsterdam station codes (tiny RAM!)
            rows_buf: list[tuple[str, str, float]] = []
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
                # begindatumtijd is ISO8601 fixed CET (+01:00) e.g. 2022-01-01T00:00:00+01:00 -> convert to UTC date
                rows_buf.append((loc, parts[9].strip(), val))
            if not rows_buf:
                return None
            df = pd.DataFrame(rows_buf, columns=["raw_station_code", "ts_str", "val"])
            df["date"] = parse_rivm_timestamp_utc_date(df["ts_str"])
            df = df.dropna(subset=["date"])
            if df.empty:
                return None
            daily = df.groupby(["raw_station_code", "date"], as_index=False).agg(
                val=("val", "mean"), n_hrs=("val", "count")
            )
            daily = daily[daily["n_hrs"] >= 18].drop(columns=["n_hrs"])
            daily["poll_clean"] = "NO2" if poll == "NO2" else "PM25"
            daily.to_parquet(cache_p, index=False)
            return daily
        except Exception as exc:
            print(f"  [rivm/amsterdam] {yr} {poll} warning: {exc}", flush=True)
            return None

    jobs = [(yr, poll) for yr in years for poll in ("NO2", "PM25")]
    parts: list[pd.DataFrame] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(_fetch_year_poll, jobs):
            if res is not None and not res.empty:
                parts.append(res)

    if not parts:
        return pd.DataFrame(), pd.DataFrame()

    all_d = pd.concat(parts, ignore_index=True)
    all_d = all_d[(all_d["date"] >= dt_start) & (all_d["date"] <= dt_end)].copy()
    piv = all_d.pivot_table(
        index=["raw_station_code", "date"], columns="poll_clean", values="val", aggfunc="mean"
    ).reset_index()
    piv = piv.rename(columns={"NO2": "no2_ug_m3", "PM25": "pm25_ug_m3"})
    if "no2_ug_m3" not in piv.columns:
        piv["no2_ug_m3"] = np.nan
    if "pm25_ug_m3" not in piv.columns:
        piv["pm25_ug_m3"] = np.nan

    meta_cols = [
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
        "data_source",
    ]
    st_meta = geo_st[meta_cols].copy()
    merged = piv.merge(st_meta, on="raw_station_code", how="inner")
    print(f"[rivm/amsterdam] Ingested {merged['station_id'].nunique()} stations ({len(merged):,} station-days).", flush=True)
    return merged, st_meta


def ingest_eea_city(
    city: str,
    country: str,
    start_date: str,
    end_date: str,
    eea_meta: pd.DataFrame,
    coords_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ingest EEA native Parquet NO2 & PM2.5 for all monitors inside + <=15 km outside LEZ."""
    # Spatial filter on exact national station coordinates first
    geo_st = compute_signed_distances(coords_df, city=city)
    geo_st = geo_st[geo_st["signed_dist_km"] <= 15.0].copy()
    target_codes = set(geo_st["raw_station_code"])

    # Join with EEA metadata TSV to obtain SamplingPoint IDs and official EEA station types
    eea_sub = eea_meta[
        (eea_meta["Countrycode"] == country)
        & (eea_meta["AirQualityStationEoICode"].isin(target_codes))
        & (eea_meta["AirPollutant"].isin(["NO2", "PM2.5"]))
    ].copy()

    # Build lookup from SamplingPoint -> station metadata
    geo_map = geo_st.set_index("raw_station_code").to_dict(orient="index")
    sp_to_meta: dict[str, dict[str, Any]] = {}
    code_to_meta: dict[str, dict[str, Any]] = {}

    for _, row in eea_sub.iterrows():
        code = str(row["AirQualityStationEoICode"]).strip()
        g = geo_map.get(code)
        if g is None:
            continue
        st_type = _normalize_station_type(row.get("AirQualityStationType"))
        if st_type == "unknown" and "station_type_nl" in g:
            st_type = str(g["station_type_nl"])
        poll_clean = "NO2" if str(row["AirPollutant"]).upper() == "NO2" else "PM25"
        sp_raw = str(row["SamplingPoint"]).strip()
        sp_short = sp_raw.split("/")[-1]
        info = {
            "station_id": f"{city}_{code}",
            "raw_station_code": code,
            "station_name": str(g["station_name"]),
            "station_type": st_type,
            "station_area": str(row.get("AirQualityStationArea", "")),
            "latitude": float(g["latitude"]),
            "longitude": float(g["longitude"]),
            "signed_dist_km": float(g["signed_dist_km"]),
            "ring": str(g["ring"]),
            "poll_clean": poll_clean,
        }
        sp_to_meta[sp_raw] = info
        sp_to_meta[sp_short] = info
        code_to_meta[code] = info

    print(
        f"[eea/{city}] Spatial filter <=15 km matched {len(code_to_meta)} unique EEA stations "
        f"({len(eea_sub)} NO2/PM2.5 sampling points).",
        flush=True,
    )

    # Fetch Parquet URLs from E1a (verified 2013-2024) and E2a (UTD 2024-2026)
    urls: list[str] = []
    for ds in (2, 1):
        try:
            urls.extend(_download_eea_parquet_urls(country=country, pollutants=["NO2", "PM2.5"], dataset=ds))
        except Exception as exc:
            print(f"  [eea/{city}] Dataset {ds} URL query warning: {exc}", flush=True)

    # Match URLs to our <=15 km station codes or sampling point IDs BEFORE downloading!
    sp_keys = set(sp_to_meta.keys())
    matched_urls = sorted(
        {
            u
            for u in urls
            if (
                u.rsplit("/", 1)[-1].replace(".parquet", "") in sp_keys
                or any(code in u for code in target_codes)
            )
        }
    )
    print(f"[eea/{city}] Matched {len(matched_urls)} / {len(urls)} EEA Parquet files to <=15 km stations.", flush=True)

    cache_dir = DATA_RAW_DIR / "aq" / f"eea_{city}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    dt_start = pd.Timestamp(start_date)
    dt_end = pd.Timestamp(end_date)

    def _process_one_parquet(url: str) -> pd.DataFrame | None:
        fname = url.rsplit("/", 1)[-1]
        ds_tag = "e1a" if "/E1a/" in url else ("e2a" if "/E2a/" in url else "e")
        local_p = cache_dir / f"{ds_tag}_{fname}"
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
                # Fallback match by EoI code embedded in Samplingpoint string
                for code, m in code_to_meta.items():
                    if code in sp_val:
                        meta = m.copy()
                        # Check Pollutant column (8=NO2, 6001=PM2.5)
                        pval = int(pd.to_numeric(df["Pollutant"].iloc[0], errors="coerce") or 0)
                        meta["poll_clean"] = "NO2" if pval == 8 else ("PM25" if pval == 6001 else "")
                        break
            if meta is None or meta["poll_clean"] not in ("NO2", "PM25"):
                return None

            if "Validity" in df.columns:
                df = df[pd.to_numeric(df["Validity"], errors="coerce") >= 1].copy()
            df["Start"] = pd.to_datetime(df["Start"], errors="coerce", utc=True).dt.tz_localize(None)
            df = df[(df["Start"] >= dt_start) & (df["Start"] <= dt_end + pd.Timedelta(days=1))].copy()
            if df.empty:
                return None

            df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
            if "Unit" in df.columns:
                units = df["Unit"].astype(str).str.lower()
                df.loc[units.str.contains("mg"), "Value"] *= 1000.0
            df["date"] = df["Start"].dt.floor("D")

            agg_type = str(df["AggType"].iloc[0]).lower() if "AggType" in df.columns else "hour"
            if "hour" in agg_type:
                daily = df.groupby("date", as_index=False).agg(val=("Value", "mean"), n_hrs=("Value", "count"))
                daily = daily[daily["n_hrs"] >= 18].drop(columns=["n_hrs"])
            else:
                daily = df.groupby("date", as_index=False).agg(val=("Value", "mean"))

            if daily.empty:
                return None
            daily["station_id"] = meta["station_id"]
            daily["poll_clean"] = meta["poll_clean"]
            daily["priority"] = 1 if ds_tag == "e1a" else 2
            return daily
        except Exception:
            return None

    daily_parts: list[pd.DataFrame] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for res in ex.map(_process_one_parquet, matched_urls):
            if res is not None and not res.empty:
                daily_parts.append(res)

    if not daily_parts:
        return pd.DataFrame(), pd.DataFrame()

    raw_daily = pd.concat(daily_parts, ignore_index=True)
    # Prefer verified E1a (priority=1) over UTD E2a (priority=2) on overlapping dates
    raw_daily = (
        raw_daily.sort_values(["station_id", "poll_clean", "date", "priority"])
        .groupby(["station_id", "poll_clean", "date"], as_index=False)
        .agg(val=("val", "first"))
    )

    piv = raw_daily.pivot_table(index=["station_id", "date"], columns="poll_clean", values="val", aggfunc="mean").reset_index()
    piv = piv.rename(columns={"NO2": "no2_ug_m3", "PM25": "pm25_ug_m3"})
    if "no2_ug_m3" not in piv.columns:
        piv["no2_ug_m3"] = np.nan
    if "pm25_ug_m3" not in piv.columns:
        piv["pm25_ug_m3"] = np.nan

    st_meta_df = pd.DataFrame(list({m["station_id"]: m for m in code_to_meta.values()}.values()))
    st_meta_df["city"] = city
    st_meta_df["data_source"] = "eea_parquet_e1a_e2a"
    st_meta_df = st_meta_df.drop(columns=["poll_clean"], errors="ignore")
    piv = piv.merge(st_meta_df, on="station_id", how="inner")
    return piv, st_meta_df


# EU Directive 2008/50/EC & UK DEFRA standard conversion factor for NO2 at 20 C, 101.3 kPa
# Empirically verified against api.erg.ic.ac.uk JSON API (MY1 2023-01-01..05 ratio = 1.9123).
NO2_PPB_TO_UG_M3 = 1.9125


def ingest_london_laqn_rdata(start_date: str, end_date: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ingest London + Home Counties (<=15 km outside 2023 ULEZ) via Imperial ERG LondonAir RData."""
    cache_dir = DATA_RAW_DIR / "aq" / "laqn_london"
    cache_dir.mkdir(parents=True, exist_ok=True)
    sites_json_path = cache_dir / "laqn_sites_all.json"

    if not sites_json_path.exists():
        print("[laqn/london] Downloading Imperial ERG LAQN MonitoringSites (GroupName=All)...", flush=True)
        r = requests.get(LAQN_SITES_ALL_URL, headers=HDR, timeout=90)
        r.raise_for_status()
        sites_json_path.write_bytes(r.content)

    data = json.loads(sites_json_path.read_text(encoding="utf-8"))
    sites_list = data.get("Sites", {}).get("Site", [])
    if isinstance(sites_list, dict):
        sites_list = [sites_list]

    rows: list[dict[str, Any]] = []
    for s in sites_list:
        try:
            lat = float(s.get("@Latitude", ""))
            lon = float(s.get("@Longitude", ""))
        except (ValueError, TypeError):
            continue
        if not (-5.0 <= lon <= 3.0 and 49.5 <= lat <= 56.0):
            continue
        opened = pd.to_datetime(s.get("@DateOpened", ""), errors="coerce")
        closed = pd.to_datetime(s.get("@DateClosed", ""), errors="coerce")
        if pd.notna(opened) and opened > pd.Timestamp("2021-06-01"):
            continue
        if pd.notna(closed) and closed < pd.Timestamp("2024-02-01"):
            continue
        code = str(s.get("@SiteCode", "")).strip()
        rows.append(
            {
                "raw_station_code": code,
                "station_id": f"london_{code}",
                "station_name": str(s.get("@SiteName", "")).strip(),
                "station_type": _normalize_station_type(s.get("@SiteType", "")),
                "station_area": str(s.get("@SiteType", "")).strip(),
                "latitude": lat,
                "longitude": lon,
            }
        )

    st_df = pd.DataFrame(rows).drop_duplicates(subset=["raw_station_code"]).reset_index(drop=True)
    st_df = compute_signed_distances(st_df, city="london")
    st_df = st_df[st_df["signed_dist_km"] <= 15.0].copy()

    # Keep ALL exterior sites (0-15 km) and up to 55 stratified interior sites
    ext_st = st_df[st_df["signed_dist_km"] >= 0.0].copy()
    in_st = st_df[st_df["signed_dist_km"] < 0.0].sort_values("signed_dist_km", ascending=False).copy()
    if len(in_st) > 55:
        idx_take = np.linspace(0, len(in_st) - 1, 55, dtype=int)
        in_st = in_st.iloc[idx_take].copy()
    selected = pd.concat([in_st, ext_st], ignore_index=True).drop_duplicates(subset=["raw_station_code"])
    print(
        f"[laqn/london] Fetching LondonAir RData for {len(selected)} active sites <=15 km "
        f"(inside={len(in_st)}, outside={len(ext_st)})...",
        flush=True,
    )

    dt_start = pd.Timestamp(start_date)
    dt_end = pd.Timestamp(end_date)
    years = list(range(dt_start.year, dt_end.year + 1))

    def _fetch_site_rdata(code: str) -> pd.DataFrame | None:
        site_cache = cache_dir / f"rdata_ugm3_daily_{code}_{start_date}_{end_date}.parquet"
        if site_cache.exists():
            return pd.read_parquet(site_cache)

        yr_frames: list[pd.DataFrame] = []
        for yr in years:
            url = LONDONAIR_RDATA_URL.format(code=code, year=yr)
            try:
                r = requests.get(url, headers=HDR, timeout=20)
                if r.status_code != 200 or len(r.content) < 200:
                    continue
                parsed = rdata.parser.parse_data(r.content)
                converted = rdata.conversion.convert(parsed)
                if not converted:
                    continue
                df_h = next(iter(converted.values()))
                if not isinstance(df_h, pd.DataFrame) or "date" not in df_h.columns:
                    continue
                cols_map = {c.lower(): c for c in df_h.columns}
                if "no2" not in cols_map:
                    continue
                dt_ser = pd.to_datetime(pd.to_numeric(df_h["date"], errors="coerce"), unit="s", utc=True).dt.tz_localize(None)
                # LondonAir RData stores NO2 in ppb; convert to ug/m3 (DEFRA/EU factor 1.9125)
                no2_ser = pd.to_numeric(df_h[cols_map["no2"]], errors="coerce") * NO2_PPB_TO_UG_M3
                pm25_col = cols_map.get("pm25")
                pm25_ser = pd.to_numeric(df_h[pm25_col], errors="coerce") if pm25_col else pd.Series(np.nan, index=df_h.index)
                tmp = pd.DataFrame({"date": dt_ser.dt.floor("D"), "no2": no2_ser, "pm25": pm25_ser})
                tmp = tmp[(tmp["date"] >= dt_start) & (tmp["date"] <= dt_end)]
                if tmp.empty:
                    continue
                # Require >=18 valid hours/day for NO2 (WHO/EEA 75% daily capture standard)
                d_no2 = tmp.groupby("date", as_index=False).agg(no2_ug_m3=("no2", "mean"), n_hrs=("no2", "count"))
                d_no2 = d_no2[d_no2["n_hrs"] >= 18].drop(columns=["n_hrs"])
                d_pm = tmp.groupby("date", as_index=False).agg(pm25_ug_m3=("pm25", "mean"), n_pm=("pm25", "count"))
                d_pm = d_pm[d_pm["n_pm"] >= 18].drop(columns=["n_pm"])
                d_yr = d_no2.merge(d_pm, on="date", how="outer")
                if not d_yr.empty:
                    yr_frames.append(d_yr)
            except Exception:
                continue

        if not yr_frames:
            return None
        out = pd.concat(yr_frames, ignore_index=True).groupby("date", as_index=False).mean()
        out["station_id"] = f"london_{code}"
        out.to_parquet(site_cache, index=False)
        return out

    parts: list[pd.DataFrame] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for res in ex.map(_fetch_site_rdata, selected["raw_station_code"].tolist()):
            if res is not None and not res.empty:
                parts.append(res)

    if not parts:
        return pd.DataFrame(), pd.DataFrame()

    daily_all = pd.concat(parts, ignore_index=True)
    selected["city"] = "london"
    selected["data_source"] = "imperial_erg_londonair_rdata"
    merged = daily_all.merge(
        selected[
            [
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
                "data_source",
            ]
        ],
        on="station_id",
        how="inner",
    )
    print(f"[laqn/london] Ingested {merged['station_id'].nunique()} stations ({len(merged):,} station-days).", flush=True)
    return merged, selected


def check_istanbul_ibb_descriptive() -> dict[str, Any]:
    """Descriptive metadata check ONLY for Istanbul IBB monitors (zero causal claim)."""
    try:
        r = requests.get(IBB_STATIONS_URL, headers=HDR, timeout=20)
        if r.status_code == 200:
            data = r.json()
            if isinstance(data, list) and len(data) > 0:
                out_p = DATA_RAW_DIR / "aq" / "istanbul_ibb_stations.json"
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_bytes(r.content)
                return {"status": "ACCESSIBLE_DESCRIPTIVE_ONLY", "n_stations": len(data)}
        return {"status": f"HTTP_{r.status_code}", "n_stations": 0}
    except Exception as exc:
        return {"status": f"BLOCKED_OR_TIMEOUT: {exc}", "n_stations": 0}


def build_station_qa_inventory(panel_df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Compute per-station coverage, missingness %, max gap, jump/outlier flags for data-auditor."""
    from src.stage1_dml import AUDIT_EXCLUDED_STATIONS

    rows: list[dict[str, Any]] = []
    for (city, sid), grp in panel_df.groupby(["city", "station_id"]):
        grp = grp.sort_values("date")
        start_d, end_d = CITY_WINDOWS[city]
        grp = grp[(pd.to_datetime(grp["date"]) >= pd.Timestamp(start_d)) & (pd.to_datetime(grp["date"]) <= pd.Timestamp(end_d))].copy()
        full_days = (pd.Timestamp(end_d) - pd.Timestamp(start_d)).days + 1
        enf_date = pd.Timestamp(cfg[city]["lez_effective_date"])
        ann_date = pd.Timestamp(cfg[city].get("lez_announcement_date", cfg[city]["lez_effective_date"]))

        s = grp.dropna(subset=["no2_ug_m3"]).copy()
        n_valid = len(s)
        missing_pct = max(0.0, 100.0 * (1.0 - n_valid / full_days))

        if n_valid >= 2:
            diffs = s["date"].diff().dt.days.dropna()
            max_gap = int(max(0, diffs.max() - 1))
            n_gaps_gt_7d = int((diffs > 8).sum())
        else:
            max_gap = full_days
            n_gaps_gt_7d = 1

        n_pre_ann = int((s["date"] < ann_date).sum())
        n_post_enf = int((s["date"] >= enf_date).sum())

        vals = s["no2_ug_m3"].to_numpy(dtype=float)
        n_neg = int(np.sum(vals < 0.0))
        n_gt_300 = int(np.sum(vals > 300.0))
        n_gt_400 = int(np.sum(vals > 400.0))

        max_flat = 1
        cur_flat = 1
        for a, b in zip(vals[:-1], vals[1:]):
            if np.isfinite(a) and np.isfinite(b) and abs(a - b) < 1e-6:
                cur_flat += 1
                max_flat = max(max_flat, cur_flat)
            else:
                cur_flat = 1

        pre_s = s[s["date"] < ann_date]
        pre_jump_z = np.nan
        if len(pre_s) >= 120:
            mid = len(pre_s) // 2
            h1 = pre_s["no2_ug_m3"].iloc[:mid]
            h2 = pre_s["no2_ug_m3"].iloc[mid:]
            se_diff = math.sqrt(float(h1.var()) / len(h1) + float(h2.var()) / len(h2) + 1e-9)
            pre_jump_z = float((h2.mean() - h1.mean()) / se_diff)

        win_n = int(s["date"].dt.month.isin([11, 12, 1, 2]).sum())
        sum_n = int(s["date"].dt.month.isin([5, 6, 7, 8]).sum())
        winter_summer_ratio = float(win_n / max(1, sum_n))

        balanced_pass = bool(n_pre_ann >= 180 and n_post_enf >= 120 and missing_pct <= 45.0)
        qa_flags: list[str] = []
        if n_neg > 0:
            qa_flags.append(f"NEG_VALUES({n_neg})")
        if n_gt_400 > 0:
            qa_flags.append(f"EXTREME_GT400({n_gt_400})")
        if max_flat >= 5:
            qa_flags.append(f"FLATLINE({max_flat}d)")
        if max_gap >= 90:
            qa_flags.append(f"LONG_GAP({max_gap}d)")
        if np.isfinite(pre_jump_z) and abs(pre_jump_z) > 10.0:
            qa_flags.append(f"PRE_JUMP_Z({pre_jump_z:.1f})")
        if not balanced_pass:
            qa_flags.append("UNBALANCED")

        audit_excl = bool(sid in AUDIT_EXCLUDED_STATIONS)
        in_primary_n95 = bool(balanced_pass and (not audit_excl))
        if audit_excl:
            qa_flags.append("AUDIT_EXCLUDED")

        meta = grp.iloc[0]
        rows.append(
            {
                "city": city,
                "station_id": sid,
                "raw_station_code": meta["raw_station_code"],
                "station_name": meta["station_name"],
                "station_type": meta["station_type"],
                "data_source": meta["data_source"],
                "latitude": round(float(meta["latitude"]), 6),
                "longitude": round(float(meta["longitude"]), 6),
                "signed_dist_km": round(float(meta["signed_dist_km"]), 4),
                "ring": str(meta["ring"]),
                "first_valid_date": s["date"].min().strftime("%Y-%m-%d") if n_valid else "",
                "last_valid_date": s["date"].max().strftime("%Y-%m-%d") if n_valid else "",
                "n_valid_no2_days": n_valid,
                "n_valid_pm25_days": int((pd.to_numeric(grp["pm25_ug_m3"], errors="coerce") >= 0.0).sum()),
                "n_pre_ann_days": n_pre_ann,
                "n_post_enf_days": n_post_enf,
                "missingness_pct": round(missing_pct, 2),
                "max_gap_days": max_gap,
                "n_gaps_gt_7d": n_gaps_gt_7d,
                "winter_summer_obs_ratio": round(winter_summer_ratio, 3),
                "no2_min": round(float(np.nanmin(vals)), 3) if n_valid else np.nan,
                "no2_mean": round(float(np.nanmean(vals)), 3) if n_valid else np.nan,
                "no2_p95": round(float(np.nanpercentile(vals, 95)), 3) if n_valid else np.nan,
                "no2_max": round(float(np.nanmax(vals)), 3) if n_valid else np.nan,
                "n_neg": n_neg,
                "n_gt_300": n_gt_300,
                "n_gt_400": n_gt_400,
                "max_flatline_days": max_flat,
                "pre_split_jump_z": round(pre_jump_z, 2) if np.isfinite(pre_jump_z) else np.nan,
                "balanced_panel_eligible": balanced_pass,
                "audit_excluded": audit_excl,
                "in_primary_panel_N95": in_primary_n95,
                "qa_flags": ";".join(qa_flags) if qa_flags else "CLEAN",
            }
        )
    return pd.DataFrame(rows).sort_values(["city", "signed_dist_km", "station_id"]).reset_index(drop=True)


def _export_coverage_summary(inv_df: pd.DataFrame, weather_all: pd.DataFrame) -> pd.DataFrame:
    cov = (
        inv_df.groupby(["city", "ring"], as_index=False)
        .agg(
            n_stations_total=("station_id", "count"),
            n_stations_balanced=("balanced_panel_eligible", "sum"),
            n_stations_primary_N95=("in_primary_panel_N95", "sum"),
            n_traffic=("station_type", lambda x: int((x == "traffic").sum())),
            n_background=("station_type", lambda x: int((x == "background").sum())),
            mean_missingness_pct=("missingness_pct", "mean"),
            median_max_gap_days=("max_gap_days", "median"),
            mean_no2_ug_m3=("no2_mean", "mean"),
            n_with_qa_flags=("qa_flags", lambda x: int((x != "CLEAN").sum())),
        )
    )
    w_cov = (
        weather_all.groupby("city", as_index=False)
        .agg(
            weather_days=("date", "count"),
            weather_blh_valid_pct=("boundary_layer_height_m", lambda s: round(100.0 * s.notna().mean(), 2)),
            weather_wind_valid_pct=("wind_speed_ms", lambda s: round(100.0 * s.notna().mean(), 2)),
        )
    )
    cov = cov.merge(w_cov, on="city", how="left")
    cov.to_csv(OUTPUT_TABLES_DIR / "data_coverage_summary.csv", index=False)
    return cov


def rebuild_clean_inventory_from_panel(
    weather_backend: str = "merra2",
    refresh_weather: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Deterministically enforce Amsterdam <=2024-12-31, pm25 >= 0, and MERRA-2 meteorology offline."""
    cfg = yaml.safe_load((REPO_ROOT / "config" / "cities.yaml").read_text())["cities"]
    panel_path = DATA_PROCESSED_DIR / "aq_weather_panel.parquet"
    panel = pd.read_parquet(panel_path)
    panel["date"] = pd.to_datetime(panel["date"])

    # Enforce strict per-city window truncation (Waiver W-2: Amsterdam <= 2024-12-31)
    keep_mask = pd.Series(False, index=panel.index)
    for city, (ws, we) in CITY_WINDOWS.items():
        keep_mask |= (
            (panel["city"] == city)
            & (panel["date"] >= pd.Timestamp(ws))
            & (panel["date"] <= pd.Timestamp(we))
        )
    n_dropped = int((~keep_mask).sum())
    panel = panel[keep_mask].copy().reset_index(drop=True)

    # Mask negative PM2.5 sensor drift to NaN (preserve all NO2 values unchanged)
    n_neg_pm25 = int((pd.to_numeric(panel["pm25_ug_m3"], errors="coerce") < 0.0).sum())
    panel.loc[pd.to_numeric(panel["pm25_ug_m3"], errors="coerce") < 0.0, "pm25_ug_m3"] = np.nan

    weather_frames = [
        fetch_city_weather(city, ws, we, weather_backend=weather_backend)
        for city, (ws, we) in CITY_WINDOWS.items()
    ]
    weather_all = pd.concat(weather_frames, ignore_index=True)
    weather_all["date"] = pd.to_datetime(weather_all["date"])

    if refresh_weather:
        weather_cols = [c for c in weather_all.columns if c not in ("city", "date")]
        panel = panel.drop(columns=[c for c in weather_cols if c in panel.columns], errors="ignore")
        panel = panel.merge(weather_all, on=["city", "date"], how="left")

    # Rebuild inventory using raw unmasked no2_raw_ug_m3 if available so QA flags stay faithful
    qa_input = panel.copy()
    if "no2_raw_ug_m3" in qa_input.columns:
        qa_input["no2_ug_m3"] = qa_input["no2_raw_ug_m3"]
    inv_df = build_station_qa_inventory(qa_input, cfg)

    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(panel_path, index=False)
    inv_df.to_csv(OUTPUT_TABLES_DIR / "station_inventory.csv", index=False)
    cov_df = _export_coverage_summary(inv_df, weather_all)
    print(
        f"[M3/offline-clean] Truncated {n_dropped:,} post-window rows, masked {n_neg_pm25} negative pm25 rows, "
        f"weather_backend={weather_backend} (BLH NaNs={int(panel['boundary_layer_height_m'].isna().sum())}); "
        f"saved aq_weather_panel.parquet ({len(panel):,} rows), station_inventory.csv ({len(inv_df)} stations, "
        f"primary N95={int(inv_df['in_primary_panel_N95'].sum())}), and data_coverage_summary.csv.",
        flush=True,
    )
    return panel, inv_df, cov_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest real Air Quality + NASA POWER MERRA-2 Weather (M3).")
    parser.add_argument("--skip-freeze-check", action="store_true")
    parser.add_argument(
        "--offline-from-panel",
        action="store_true",
        help="Clean cached panel, refresh MERRA-2 weather columns, and regenerate inventories with zero AQ network calls.",
    )
    parser.add_argument(
        "--weather-backend",
        choices=("merra2", "cds-era5"),
        default="merra2",
        help="Meteorology backend (default: Public Domain NASA POWER MERRA-2; optional direct Copernicus CDS ERA5).",
    )
    args = parser.parse_args()

    if args.offline_from_panel:
        rebuild_clean_inventory_from_panel(weather_backend=args.weather_backend, refresh_weather=True)
        return


    cfg = yaml.safe_load((REPO_ROOT / "config" / "cities.yaml").read_text())["cities"]
    eea_meta = _load_eea_metadata()

    aq_frames: list[pd.DataFrame] = []
    weather_frames: list[pd.DataFrame] = []

    # 1. London (Imperial ERG LondonAir RData <=15 km)
    lon_aq, _ = ingest_london_laqn_rdata(*CITY_WINDOWS["london"])
    if not lon_aq.empty:
        aq_frames.append(lon_aq)
    weather_frames.append(fetch_city_weather("london", *CITY_WINDOWS["london"], weather_backend=args.weather_backend))
    gc.collect()

    # 2. Paris (LCSQA Dataset D XML coords + EEA native Parquet <=15 km)
    fr_coords = _load_fr_station_coords()
    par_aq, _ = ingest_eea_city("paris", "FR", *CITY_WINDOWS["paris"], eea_meta=eea_meta, coords_df=fr_coords)
    if not par_aq.empty:
        aq_frames.append(par_aq)
    weather_frames.append(fetch_city_weather("paris", *CITY_WINDOWS["paris"], weather_backend=args.weather_backend))
    gc.collect()

    # 3. Amsterdam (RIVM Luchtmeetnet coords + official RIVM validated yearly CSVs <=15 km, strictly <=2024-12-31)
    nl_coords = _load_nl_station_coords()
    ams_aq, _ = ingest_amsterdam_rivm(*CITY_WINDOWS["amsterdam"], nl_coords=nl_coords)
    if not ams_aq.empty:
        aq_frames.append(ams_aq)
    weather_frames.append(fetch_city_weather("amsterdam", *CITY_WINDOWS["amsterdam"], weather_backend=args.weather_backend))
    gc.collect()

    # 4. Istanbul descriptive check only (zero causal claim)
    ist_status = check_istanbul_ibb_descriptive()
    print(f"[M3/istanbul] Descriptive IBB API check (no causal analysis): {ist_status}", flush=True)

    aq_all = pd.concat(aq_frames, ignore_index=True)
    aq_all["date"] = pd.to_datetime(aq_all["date"])
    weather_all = pd.concat(weather_frames, ignore_index=True)
    weather_all["date"] = pd.to_datetime(weather_all["date"])

    panel = aq_all.merge(weather_all, on=["city", "date"], how="left")
    panel["no2_raw_ug_m3"] = panel["no2_ug_m3"]
    panel.loc[(panel["no2_ug_m3"] < 0.0) | (panel["no2_ug_m3"] > 400.0), "no2_ug_m3"] = np.nan
    panel.loc[pd.to_numeric(panel["pm25_ug_m3"], errors="coerce") < 0.0, "pm25_ug_m3"] = np.nan

    inv_df = build_station_qa_inventory(aq_all, cfg)

    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)

    panel_path = DATA_PROCESSED_DIR / "aq_weather_panel.parquet"
    panel.to_parquet(panel_path, index=False)
    inv_df.to_csv(OUTPUT_TABLES_DIR / "station_inventory.csv", index=False)
    cov = _export_coverage_summary(inv_df, weather_all)

    print("\n=== M3 Data Coverage Summary ===", flush=True)
    print(cov.to_string(index=False), flush=True)
    print(
        f"\nSaved panel ({len(panel):,} rows, {inv_df['station_id'].nunique()} total stations, "
        f"{int(inv_df['balanced_panel_eligible'].sum())} balanced, "
        f"{int(inv_df['in_primary_panel_N95'].sum())} primary N95) to {panel_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
