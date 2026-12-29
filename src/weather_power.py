"""Commercial-Safe Daily Meteorology Loader via NASA POWER MERRA-2 (US Gov Public Domain).

Provides daily meteorological covariates matching `src.stage1_dml.DEFAULT_WEATHER_COLS`
plus 100%-complete daily hypsometric planetary boundary layer height (BLH) and diurnal
wind-direction persistence `R` derived from hourly NASA POWER MERRA-2 reanalysis.

Data source & license:
  - NASA Langley Research Center (LaRC) POWER Project (MERRA-2 / CERES reanalysis)
  - Endpoints: https://power.larc.nasa.gov/api/temporal/{daily,hourly}/point (zero auth)
  - License: US Government Public Domain (17 U.S.C. § 105; commercial & non-commercial reuse permitted)

Used for:
  1. Core 3-city within-city panels (London, Paris, Amsterdam; 100% BLH completeness).
  2. London 2018-2025 multi-wave panel (eliminates cross-source weather seams).
  3. Pan-European, UK, French, and Dutch donor & treated cities for cross-city SDID.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
WEATHER_CACHE_DIR = REPO_ROOT / "data" / "raw" / "weather"
HDR = {"User-Agent": "AvernsysLabsResearch/0.3 (academic-lez-study)"}

NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
NASA_POWER_HOURLY_URL = "https://power.larc.nasa.gov/api/temporal/hourly/point"
NASA_POWER_PARAMS = "T2M,RH2M,PRECTOTCORR,PS,WS10M,WD10M,ALLSKY_SFC_SW_DWN"
NASA_POWER_HOURLY_PARAMS = "PBLTOP,PS,T2M,U10M,V10M,WS10M,WD10M"

# Dry-air gas constant R_d = 287.058 J/(kg*K) divided by standard gravity g = 9.80665 m/s^2
HYPSOMETRIC_RD_OVER_G = 287.058 / 9.80665  # 29.271769 m/K


def compute_hypsometric_blh_m(
    ps_kpa: pd.Series | np.ndarray,
    pbltop_kpa: pd.Series | np.ndarray,
    temp_c: pd.Series | np.ndarray,
) -> np.ndarray:
    """Convert MERRA-2 surface pressure (PS, kPa) & PBL top pressure (PBLTOP, kPa) to BLH (m).

    Uses the standard hydrostatic hypsometric equation:
        z_PBL = (R_d * T_K / g) * ln(PS / PBLTOP)
    Invalid/inverted pressure ratios (PS <= PBLTOP or non-positive pressures) return NaN.
    """
    ps = np.asarray(ps_kpa, dtype=float)
    ptop = np.asarray(pbltop_kpa, dtype=float)
    tk = np.asarray(temp_c, dtype=float) + 273.15
    valid = np.isfinite(ps) & np.isfinite(ptop) & np.isfinite(tk) & (ps > 0.0) & (ptop > 0.0) & (ps >= ptop)
    out = np.full_like(ps, np.nan, dtype=float)
    out[valid] = HYPSOMETRIC_RD_OVER_G * tk[valid] * np.log(ps[valid] / ptop[valid])
    return out


def parse_nasa_power_json(payload: dict, start_date: str, end_date: str) -> pd.DataFrame:
    """Convert a NASA POWER daily JSON payload into standardized Stage 1 weather covariates."""
    params = payload.get("properties", {}).get("parameter", {})
    if not params or "T2M" not in params:
        raise ValueError("Invalid NASA POWER JSON payload: missing properties.parameter.T2M")

    dates = sorted(params["T2M"].keys())
    raw = pd.DataFrame({k: [params[k].get(d, np.nan) for d in dates] for k in params})
    raw["date"] = pd.to_datetime(dates, format="%Y%m%d")

    # Replace NASA POWER missing sentinel (-999.0) with NaN
    for col in list(params.keys()):
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
        raw.loc[raw[col] <= -900.0, col] = np.nan

    wd_rad = np.deg2rad(raw["WD10M"].to_numpy(dtype=float))
    out = pd.DataFrame(
        {
            "date": raw["date"],
            "temp_c": raw["T2M"],
            "rel_humidity_pct": np.clip(raw["RH2M"], 0.0, 100.0),
            "precip_mm": np.maximum(raw["PRECTOTCORR"], 0.0),
            "pressure_hpa": raw["PS"] * 10.0,  # kPa -> hPa
            "wind_speed_ms": np.maximum(raw["WS10M"], 0.0),
            "wind_dir_sin": np.sin(wd_rad),
            "wind_dir_cos": np.cos(wd_rad),
            "solar_rad_mj": np.maximum(raw["ALLSKY_SFC_SW_DWN"], 0.0),
        }
    )

    dt_start = pd.Timestamp(start_date)
    dt_end = pd.Timestamp(end_date)
    out = out[(out["date"] >= dt_start) & (out["date"] <= dt_end)].sort_values("date").reset_index(drop=True)

    out["day_of_week"] = out["date"].dt.day_of_week.astype(float)
    doy = out["date"].dt.day_of_year.to_numpy(dtype=float)
    out["day_of_year_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    out["day_of_year_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(float)
    return out


def fetch_nasa_power_daily(
    tag: str,
    lat: float,
    lon: float,
    start_date: str,
    end_date: str,
    cache_dir: Path = WEATHER_CACHE_DIR,
    max_retries: int = 3,
) -> pd.DataFrame:
    """Fetch and locally cache daily meteorology from NASA POWER MERRA-2 (US Gov Public Domain)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_tag = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in tag.lower())
    cache_path = cache_dir / f"nasa_power_{safe_tag}_{start_date}_{end_date}.parquet"
    if cache_path.exists():
        return pd.read_parquet(cache_path)

    s_fmt = pd.Timestamp(start_date).strftime("%Y%m%d")
    e_fmt = pd.Timestamp(end_date).strftime("%Y%m%d")
    query = {
        "parameters": NASA_POWER_PARAMS,
        "community": "RE",
        "longitude": f"{lon:.4f}",
        "latitude": f"{lat:.4f}",
        "start": s_fmt,
        "end": e_fmt,
        "format": "JSON",
    }

    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            r = requests.get(NASA_POWER_URL, params=query, headers=HDR, timeout=45)
            r.raise_for_status()
            df = parse_nasa_power_json(r.json(), start_date=start_date, end_date=end_date)
            df.to_parquet(cache_path, index=False)
            return df
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(2.0 * attempt)
    raise RuntimeError(f"NASA POWER fetch failed for {tag} ({lat:.3f}, {lon:.3f}): {last_exc}")


def parse_nasa_power_hourly_json(payload: dict) -> pd.DataFrame:
    """Parse a NASA POWER hourly JSON payload (UTC timestamps) into hourly BLH & wind vectors."""
    params = payload.get("properties", {}).get("parameter", {})
    if not params or "U10M" not in params:
        raise ValueError("Invalid NASA POWER hourly JSON payload: missing U10M")

    hours = sorted(params["U10M"].keys())
    raw = pd.DataFrame({k: [params[k].get(h, np.nan) for h in hours] for k in params})
    raw["timestamp_utc"] = pd.to_datetime(hours, format="%Y%m%d%H", utc=True)

    for col in list(params.keys()):
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
        raw.loc[raw[col] <= -900.0, col] = np.nan

    u10 = raw["U10M"].to_numpy(dtype=float)
    v10 = raw["V10M"].to_numpy(dtype=float)
    ws_vec = np.hypot(u10, v10)
    # Meteorological wind direction (degrees clockwise from North, where wind blows FROM)
    wdir_from_deg = (np.degrees(np.arctan2(-u10, -v10)) + 360.0) % 360.0

    out = pd.DataFrame(
        {
            "timestamp_utc": raw["timestamp_utc"],
            "temp_c": raw["T2M"] if "T2M" in raw.columns else np.nan,
            "ps_kpa": raw["PS"] if "PS" in raw.columns else np.nan,
            "pbltop_kpa": raw["PBLTOP"] if "PBLTOP" in raw.columns else np.nan,
            "u10_ms": u10,
            "v10_ms": v10,
            "wind_speed_ms": raw["WS10M"].clip(lower=0.0) if "WS10M" in raw.columns else ws_vec,
            "wind_dir_from_deg": wdir_from_deg,
        }
    )
    if "PS" in raw.columns and "PBLTOP" in raw.columns and "T2M" in raw.columns:
        out["blh_merra2_m"] = compute_hypsometric_blh_m(out["ps_kpa"], out["pbltop_kpa"], out["temp_c"])
    else:
        out["blh_merra2_m"] = np.nan
    return out.sort_values("timestamp_utc").reset_index(drop=True)


def aggregate_nasa_power_hourly_to_daily(hdf: pd.DataFrame) -> pd.DataFrame:
    """Aggregate hourly NASA POWER BLH & 10m wind vectors to daily BLH + diurnal wind-persistence R.

    Computes:
      - `blh_merra2_m`: daily mean hypsometric MERRA-2 PBL height (m)
      - `blh_merra2_max_m`: daily afternoon convective maximum PBL height (m)
      - `blh_merra2_min_m`: daily nocturnal inversion minimum PBL height (m)
      - `wind_persistence_R`: circular resultant length R = sqrt(u_bar^2 + v_bar^2) in [0, 1]
        computed from hourly unit wind-direction vectors (1 = steady unidirectional wind,
        0 = complete diurnal recirculation/stagnation)
      - `wind_vector_ratio`: |mean(U, V)| / mean(speed) in [0, 1] (speed-weighted persistence)
    """
    df = hdf.copy()
    ts = pd.to_datetime(df["timestamp_utc"], utc=True)
    df["date"] = ts.dt.tz_localize(None).dt.floor("D")

    u10 = pd.to_numeric(df["u10_ms"], errors="coerce")
    v10 = pd.to_numeric(df["v10_ms"], errors="coerce")
    wspd = np.hypot(u10, v10)
    # Unit wind-direction components (where wind blows FROM: -u/|v|, -v/|v|)
    u_unit = np.where(wspd > 1e-6, -u10 / wspd, np.nan)
    v_unit = np.where(wspd > 1e-6, -v10 / wspd, np.nan)

    df["u_unit"] = u_unit
    df["v_unit"] = v_unit
    df["ws_vec"] = wspd

    daily = (
        df.groupby("date", as_index=False)
        .agg(
            blh_merra2_m=("blh_merra2_m", "mean"),
            blh_merra2_max_m=("blh_merra2_m", "max"),
            blh_merra2_min_m=("blh_merra2_m", "min"),
            u_unit_bar=("u_unit", "mean"),
            v_unit_bar=("v_unit", "mean"),
            u10_bar=("u10_ms", "mean"),
            v10_bar=("v10_ms", "mean"),
            ws_vec_bar=("ws_vec", "mean"),
            n_hours=("u10_ms", "count"),
        )
    )
    persistence_r = np.hypot(daily["u_unit_bar"], daily["v_unit_bar"])
    daily["wind_persistence_R"] = np.clip(persistence_r, 0.0, 1.0)
    vec_ratio = np.hypot(daily["u10_bar"], daily["v10_bar"]) / np.maximum(daily["ws_vec_bar"], 1e-6)
    daily["wind_vector_ratio"] = np.clip(vec_ratio, 0.0, 1.0)
    norm = persistence_r.replace(0.0, 1.0)
    daily["hourly_wind_dir_sin"] = daily["u_unit_bar"] / norm
    daily["hourly_wind_dir_cos"] = daily["v_unit_bar"] / norm
    return daily[
        [
            "date",
            "blh_merra2_m",
            "blh_merra2_max_m",
            "blh_merra2_min_m",
            "wind_persistence_R",
            "wind_vector_ratio",
            "hourly_wind_dir_sin",
            "hourly_wind_dir_cos",
            "n_hours",
        ]
    ].sort_values("date").reset_index(drop=True)


def fetch_nasa_power_hourly(
    tag: str,
    lat: float,
    lon: float,
    start_date: str,
    end_date: str,
    cache_dir: Path = WEATHER_CACHE_DIR,
    max_retries: int = 3,
) -> pd.DataFrame:
    """Fetch & cache complete hourly NASA POWER MERRA-2 BLH & 10m wind (US Gov Public Domain).

    Downloads year-by-year to respect NASA POWER hourly response size limits and merges cleanly
    into a single UTC-indexed hourly parquet cache.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_tag = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in tag.lower())
    cache_path = cache_dir / f"nasa_power_hourly_{safe_tag}_{start_date}_{end_date}.parquet"
    if cache_path.exists():
        return pd.read_parquet(cache_path)

    dt_start = pd.Timestamp(start_date)
    dt_end = pd.Timestamp(end_date)
    yr_frames: list[pd.DataFrame] = []

    for yr in range(dt_start.year, dt_end.year + 1):
        y_s = max(dt_start, pd.Timestamp(f"{yr}-01-01"))
        y_e = min(dt_end, pd.Timestamp(f"{yr}-12-31"))
        query = {
            "parameters": NASA_POWER_HOURLY_PARAMS,
            "community": "RE",
            "longitude": f"{lon:.4f}",
            "latitude": f"{lat:.4f}",
            "start": y_s.strftime("%Y%m%d"),
            "end": y_e.strftime("%Y%m%d"),
            "format": "JSON",
            "time-standard": "UTC",
        }
        last_exc: Exception | None = None
        for attempt in range(1, max_retries + 1):
            try:
                r = requests.get(NASA_POWER_HOURLY_URL, params=query, headers=HDR, timeout=60)
                r.raise_for_status()
                yr_frames.append(parse_nasa_power_hourly_json(r.json()))
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                if attempt < max_retries:
                    time.sleep(2.0 * attempt)
        if last_exc is not None:
            raise RuntimeError(
                f"NASA POWER hourly fetch failed for {tag} {yr} ({lat:.3f}, {lon:.3f}): {last_exc}"
            )

    out = (
        pd.concat(yr_frames, ignore_index=True)
        .drop_duplicates(subset=["timestamp_utc"])
        .sort_values("timestamp_utc")
        .reset_index(drop=True)
    )
    out.to_parquet(cache_path, index=False)
    return out


DEFAULT_CORE_CITY_CENTROIDS: dict[str, tuple[float, float]] = {
    "london": (51.5074, -0.1278),
    "paris": (48.8566, 2.3522),
    "amsterdam": (52.3676, 4.9041),
}


def _load_covering_daily_merra2(
    city: str,
    start_date: str,
    end_date: str,
    lat: float,
    lon: float,
    cache_dir: Path = WEATHER_CACHE_DIR,
) -> pd.DataFrame:
    """Load cached NASA POWER MERRA-2 daily meteorology covering [start_date, end_date], fetching if absent."""
    dt_s = pd.Timestamp(start_date)
    dt_e = pd.Timestamp(end_date)
    safe_city = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in city.lower())
    candidate_tags = [safe_city, f"{safe_city}_treated", f"invariance_{safe_city}"]

    # Prefer exact span match first, then shortest covering local cache (0 live API calls)
    best_df: pd.DataFrame | None = None
    best_span: int | None = None
    if cache_dir.exists():
        for tag in candidate_tags:
            exact = cache_dir / f"nasa_power_{tag}_{start_date}_{end_date}.parquet"
            if exact.exists():
                df = pd.read_parquet(exact)
                df["date"] = pd.to_datetime(df["date"])
                return df[(df["date"] >= dt_s) & (df["date"] <= dt_e)].sort_values("date").reset_index(drop=True)
            for cand in sorted(cache_dir.glob(f"nasa_power_{tag}_*.parquet")):
                if cand.name.startswith("nasa_power_hourly_"):
                    continue
                tmp = pd.read_parquet(cand)
                tmp["date"] = pd.to_datetime(tmp["date"])
                if not tmp.empty and tmp["date"].min() <= dt_s and tmp["date"].max() >= dt_e:
                    span = int((tmp["date"].max() - tmp["date"].min()).days)
                    if best_span is None or span < best_span:
                        best_span = span
                        best_df = tmp

    if best_df is not None:
        return best_df[(best_df["date"] >= dt_s) & (best_df["date"] <= dt_e)].sort_values("date").reset_index(drop=True)

    return fetch_nasa_power_daily(safe_city, lat=lat, lon=lon, start_date=start_date, end_date=end_date, cache_dir=cache_dir)


def _load_covering_hourly_merra2(
    city: str,
    start_date: str,
    end_date: str,
    lat: float,
    lon: float,
    cache_dir: Path = WEATHER_CACHE_DIR,
) -> pd.DataFrame:
    """Load cached hourly NASA POWER MERRA-2 covering [start_date, end_date], fetching if absent."""
    dt_s = pd.Timestamp(start_date)
    dt_e = pd.Timestamp(end_date)
    safe_city = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in city.lower())
    candidate_tags = [f"{safe_city}_centroid", safe_city]

    best_df: pd.DataFrame | None = None
    best_span: int | None = None
    if cache_dir.exists():
        for tag in candidate_tags:
            exact = cache_dir / f"nasa_power_hourly_{tag}_{start_date}_{end_date}.parquet"
            if exact.exists():
                return pd.read_parquet(exact)
            for cand in sorted(cache_dir.glob(f"nasa_power_hourly_{tag}_*.parquet")):
                tmp = pd.read_parquet(cand)
                if tmp.empty or "timestamp_utc" not in tmp.columns:
                    continue
                ts = pd.to_datetime(tmp["timestamp_utc"], utc=True).dt.tz_localize(None)
                if ts.min().floor("D") <= dt_s and ts.max().floor("D") >= dt_e:
                    span = int((ts.max() - ts.min()).days)
                    if best_span is None or span < best_span:
                        best_span = span
                        best_df = tmp

    if best_df is not None:
        return best_df

    return fetch_nasa_power_hourly(
        f"{safe_city}_centroid", lat=lat, lon=lon, start_date=start_date, end_date=end_date, cache_dir=cache_dir
    )


def fetch_city_merra2_with_blh(
    city: str,
    start_date: str,
    end_date: str,
    lat: float | None = None,
    lon: float | None = None,
    cache_dir: Path = WEATHER_CACHE_DIR,
) -> pd.DataFrame:
    """Load 100%-complete daily NASA POWER MERRA-2 meteorology joined with hourly hypsometric BLH & wind R.

    Reuses cached daily (`nasa_power_{city}[_treated]_*.parquet`) and hourly
    (`nasa_power_hourly_{city}_centroid_*.parquet`) caches offline whenever they cover
    `[start_date, end_date]`. Provides both `boundary_layer_height_m` (aliased to
    `blh_merra2_m` for unified downstream schema) and `wind_persistence_R` with zero BLH NaNs.
    """
    city_key = city.lower().strip()
    if lat is None or lon is None:
        if city_key in DEFAULT_CORE_CITY_CENTROIDS:
            lat, lon = DEFAULT_CORE_CITY_CENTROIDS[city_key]
        else:
            raise ValueError(f"lat/lon must be provided for non-core city {city!r}")

    daily = _load_covering_daily_merra2(city_key, start_date, end_date, lat=lat, lon=lon, cache_dir=cache_dir)
    hourly = _load_covering_hourly_merra2(city_key, start_date, end_date, lat=lat, lon=lon, cache_dir=cache_dir)
    blh_daily = aggregate_nasa_power_hourly_to_daily(hourly)

    dt_s = pd.Timestamp(start_date)
    dt_e = pd.Timestamp(end_date)
    blh_daily["date"] = pd.to_datetime(blh_daily["date"])
    blh_daily = blh_daily[(blh_daily["date"] >= dt_s) & (blh_daily["date"] <= dt_e)].copy()

    merged = daily.merge(
        blh_daily[
            [
                "date",
                "blh_merra2_m",
                "blh_merra2_max_m",
                "blh_merra2_min_m",
                "wind_persistence_R",
                "wind_vector_ratio",
            ]
        ],
        on="date",
        how="left",
    )
    merged["boundary_layer_height_m"] = merged["blh_merra2_m"]
    merged["city"] = city_key
    n_blh_nan = int(merged["boundary_layer_height_m"].isna().sum())
    if n_blh_nan > 0:
        raise ValueError(
            f"MERRA-2 daily BLH has {n_blh_nan} NaNs for {city_key} ({start_date}..{end_date}); expected 0."
        )
    return merged.sort_values("date").reset_index(drop=True)
