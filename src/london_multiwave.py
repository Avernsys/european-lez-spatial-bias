"""London 3-Wave ULEZ Multi-Pollutant & Compliance-Saturation Analysis (Milestone M3).

Resolves the core London paradox (why DfT inside-ULEZ HGV counts dropped -16.66% volume-weighted
/ -31.33% unweighted while inside-ULEZ NO2 DiD remained null in 2023) by:
  1. Extending London LAQN + co-located DEFRA AURN ingestion back to 2018-01-01..2025-09-30.
  2. Evaluating ALL THREE London ULEZ waves using official GLA/TfL polygons (OGL v2.0):
       - Wave 1: Central London ULEZ (2019-04-08; 21.38 km^2) — evaluated pre-COVID through 2020-03-15
                 (and full pre-Wave-2 through 2021-10-24) against not-yet-treated Outer+Exterior sites.
       - Wave 2: Inner London ULEZ Expansion (2021-10-25; 381.37 km^2, North/South Circular) —
                 newly treated inner ring vs not-yet-treated Outer+Exterior sites through 2023-08-28.
       - Wave 3: London-wide Outer ULEZ Expansion (2023-08-29; 1,528.36 km^2) — newly treated outer
                 ring (and all-inside-2023) vs Exterior 0-15 km / 4-15 km sites through 2025-09-30.
  3. Testing the **fleet compliance saturation hypothesis** against published TfL pre-policy ULEZ
     compliance trajectories (~39% in Feb 2017 -> ~61% pre-Apr 2019 -> ~87% pre-Oct 2021 ->
     ~90.9% pre-Aug 2023 -> 96.7% Sep 2024): marginal abatable non-compliant fleet share shrunk
     ~4.3x from Wave 1 (39% non-compliant) to Wave 3 (9.1% non-compliant).
  4. Splitting monitors cleanly into **roadside/kerbside** vs **urban background** and running the
     exact same 30-day temporal-block DML (+/-5d embargo) + TWFE DiD + event-study pre-trend F-tests
     across **NO2**, **NOx (as NO2)**, **NO** (primary tailpipe marker avoiding O3 titration),
     **PM2.5**, and **PM10** (non-exhaust brake/tire wear).

Weather covariates use 100% consistent commercial-safe NASA POWER MERRA-2 (US Gov Public Domain)
across the full 2018-2025 span so there is zero cross-source weather seam at 2020-01-01.

Outputs:
  - data/processed/london_multiwave_panel.parquet
  - outputs/tables/london_multiwave_stations.csv
  - outputs/tables/london_multiwave_did.csv
  - outputs/tables/london_multiwave_event_study.csv
  - outputs/tables/london_multiwave_compliance.csv

Usage:
    .venv/bin/python -m src.london_multiwave
"""

from __future__ import annotations

import concurrent.futures
import itertools
import json
import math
import warnings
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rdata
import requests
from scipy import stats
from shapely.ops import unary_union
from shapely.validation import make_valid

from src.donut_did import filter_identifying_cities, twfe_clustered_did
from src.stage1_dml import AUDIT_EXCLUDED_STATIONS, DEFAULT_WEATHER_COLS, estimate_station_dml
from src.weather_power import fetch_nasa_power_daily

warnings.filterwarnings("ignore", category=UserWarning, module="rdata")

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = REPO_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = REPO_ROOT / "data" / "processed"
OUTPUT_TABLES_DIR = REPO_ROOT / "outputs" / "tables"

HDR = {"User-Agent": "AvernsysLabsResearch/0.3 (academic-lez-study)"}

# Official GLA / London Datastore ULEZ wave boundary URLs (OGL v2.0)
ULEZ_WAVE_URLS: dict[str, str] = {
    "central_2019": (
        "https://data.london.gov.uk/download/v8onw/"
        "936d71d8-c5fc-40ad-a392-6bec86413b48/CentralUltraLowEmissionZone.geojson"
    ),
    "inner_2021": (
        "https://data.london.gov.uk/download/vdjx4/"
        "91a28302-0606-4d61-b4c0-bbe5d93a0e4e/InnerUltraLowEmissionZone.geojson"
    ),
}

LONDONAIR_RDATA_URL = "https://londonair.org.uk/r_data/{code}_{year}.RData"
AURN_RDATA_URL = "https://uk-air.defra.gov.uk/openair/R_data/{code}_{year}.RData"

# EU Directive 2008/50/EC & UK DEFRA conversion factors at 20 C, 101.3 kPa:
# Empirically cross-checked on MY1 2023 LAQN vs DEFRA AURN:
#   NO2: 41.623 / 21.763 = 1.91256 (exact 1.9125)
#   NOx (as NO2): 85.384 / 44.645 = 1.91251 (exact 1.9125)
#   NO: (44.645 - 21.763) * 1.247 = 28.534 vs AURN 28.541 (0.02% diff)
NO2_PPB_TO_UG_M3 = 1.9125
NO_PPB_TO_UG_M3 = 1.2470
O3_PPB_TO_UG_M3 = 1.9957
EXTENDED_POLLUTANTS = ("no2_ug_m3", "nox_ug_m3", "no_ug_m3", "o3_ug_m3", "pm25_ug_m3", "pm10_ug_m3")

# Strictly verified (<25 m exact coordinate match against DEFRA AURN_metadata.RData)
# co-located London DEFRA AURN sites used ONLY for ratified PM2.5 / PM10 supplementation
# (NEVER mixed into NO2 / NOx / NO triples so stoichiometry stays 100% exact).
LONDON_AURN_PM_CODES: dict[str, str] = {
    "MY1": "MY1",   # 1.8 m  London Marylebone Road
    "KC1": "KC1",   # 5.1 m  London N. Kensington
    "BL0": "CLL2",  # 2.9 m  London Bloomsbury
    "WM0": "HORS",  # 1.3 m  London Westminster (Horseferry Rd)
    "HP1": "HP1",   # 0.2 m  London Honor Oak Park
    "HR1": "HR3",   # 0.7 m  London Harrow Stanmore
    "LH0": "HRL",   # 1.4 m  London Harlington
    "TH2": "TH2",   # 5.4 m  Tower Hamlets Roadside
    "TD5": "TED2",  # 3.3 m  London Teddington Bushy Park
    "BX1": "BEX",   # 7.2 m  London Bexley
    "GR4": "LON6",  # 0.0 m  London Eltham
    "HG4": "HG4",   # 19.6 m London Haringey Priory Park South
    "TK1": "THUR",  # 2.3 m  Thurrock
    "TK3": "HOPE",  # 0.6 m  Stanford-le-Hope Roadside
    "HI0": "HIL",   # 3.4 m  London Hillingdon
    "CR8": "LONM",  # 4.0 m  London Norbury Manor School
    "EA8": "EA8",   # 0.2 m  Ealing Horn Lane
    "HG1": "HG1",   # 0.2 m  Haringey Roadside
    "SK5": "SK5",   # 0.2 m  Southwark A2 Old Kent Road
    "WA2": "WA2",   # 6.2 m  London Wandsworth
}

# Published TfL / Greater London Authority ULEZ fleet-compliance trajectory (official reports):
#   - Feb 2017 baseline (announcement): ~39% compliant across Greater London (GLA/TfL 2019 & 2025 reports)
#   - Mar 2019 (just pre-Central ULEZ launch): ~61% compliant in Central London (TfL 6-Month Report, Oct 2019)
#   - Sep 2019 (6 months post-Central ULEZ): ~77% compliant in Central London (TfL 6-Month Report, Oct 2019)
#   - Pre-Oct 2021 (just pre-Inner ULEZ expansion): ~87% compliant in Inner London (TfL 1-Year Inner Report, 2023)
#   - Dec 2021 (post-Inner ULEZ): ~92.6% compliant in Inner London (TfL 2022/2023 reports)
#   - Jun 2023 (just pre-Outer ULEZ expansion): ~90.9% compliant in Outer London (TfL 1-Year London-wide Report, Mar 2025)
#   - Sep 2024 (1 year post-Outer ULEZ): ~96.7% compliant London-wide (TfL 1-Year London-wide Report, Mar 2025)
TFL_COMPLIANCE_TRAJECTORY: list[dict[str, Any]] = [
    {
        "wave": "wave1_central_2019",
        "wave_label": "Wave 1: Central ULEZ (Apr 2019)",
        "enforcement_date": "2019-04-08",
        "announcement_date": "2017-04-04",
        "area_km2": 21.376,
        "tfl_baseline_2017_compliance_pct": 39.0,
        "tfl_pre_launch_compliance_pct": 61.0,
        "tfl_post_launch_compliance_pct": 77.0,
        "tfl_noncompliant_pre_launch_pct": 39.0,
        "tfl_compliance_gain_pp": 16.0,
        "tfl_source": "GLA/TfL Central London ULEZ Six-Month Report (Oct 2019); GLA ULEZ One-Year Report (Mar 2025)",
    },
    {
        "wave": "wave2_inner_2021",
        "wave_label": "Wave 2: Inner ULEZ Expansion (Oct 2021)",
        "enforcement_date": "2021-10-25",
        "announcement_date": "2018-06-08",
        "area_km2": 381.372,
        "tfl_baseline_2017_compliance_pct": 39.0,
        "tfl_pre_launch_compliance_pct": 87.0,
        "tfl_post_launch_compliance_pct": 92.6,
        "tfl_noncompliant_pre_launch_pct": 13.0,
        "tfl_compliance_gain_pp": 5.6,
        "tfl_source": "GLA/TfL Expanded Inner London ULEZ One-Year Report (Feb 2023)",
    },
    {
        "wave": "wave3_outer_2023",
        "wave_label": "Wave 3: London-Wide Outer ULEZ (Aug 2023)",
        "enforcement_date": "2023-08-29",
        "announcement_date": "2022-11-25",
        "area_km2": 1528.357,
        "tfl_baseline_2017_compliance_pct": 39.0,
        "tfl_pre_launch_compliance_pct": 90.9,
        "tfl_post_launch_compliance_pct": 96.7,
        "tfl_noncompliant_pre_launch_pct": 9.1,
        "tfl_compliance_gain_pp": 5.8,
        "tfl_source": "GLA/TfL London-Wide ULEZ One-Year Report (Mar 2025)",
    },
]

POLLUTANTS = ("no2_ug_m3", "nox_ug_m3", "no_ug_m3", "pm25_ug_m3", "pm10_ug_m3")


def ensure_london_wave_polygons() -> dict[str, Any]:
    """Ensure clean EPSG:27700 polygons exist for Central 2019, Inner 2021, and Outer 2023 ULEZ."""
    lez_dir = DATA_RAW_DIR / "lez" / "london"
    lez_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "central_2019": lez_dir / "london_ulez_2019_central_clean.geojson",
        "inner_2021": lez_dir / "london_ulez_2021_inner_clean.geojson",
        "outer_2023": lez_dir / "london_lez_clean.geojson",
    }
    for key, url in ULEZ_WAVE_URLS.items():
        clean_p = paths[key]
        if not clean_p.exists():
            raw_p = lez_dir / clean_p.name.replace("_clean", "")
            r = requests.get(url, headers=HDR, timeout=30)
            r.raise_for_status()
            raw_p.write_bytes(r.content)
            gdf = gpd.read_file(raw_p)
            if gdf.crs is None:
                gdf = gdf.set_crs(epsg=27700)
            geom = make_valid(unary_union(gdf.to_crs(epsg=27700).geometry))
            gpd.GeoDataFrame(geometry=[geom], crs="EPSG:27700").to_crs(epsg=4326).to_file(clean_p, driver="GeoJSON")

    polys: dict[str, Any] = {}
    for key, p in paths.items():
        gdf = gpd.read_file(p).to_crs(epsg=27700)
        polys[key] = make_valid(unary_union(gdf.geometry))
    return polys


def classify_site_class(raw_site_type: str) -> str:
    """Cleanly classify monitoring stations into roadside_kerbside vs urban_background vs industrial."""
    s = str(raw_site_type or "").strip().lower()
    if any(k in s for k in ("road", "kerb", "traffic")):
        return "roadside_kerbside"
    if "industr" in s:
        return "industrial"
    return "urban_background"


def load_london_multiwave_stations(polys: dict[str, Any]) -> pd.DataFrame:
    """Classify all London LAQN sites active across 2018-2025 into mutually exclusive ULEZ wave rings."""
    sites_path = DATA_RAW_DIR / "aq" / "laqn_london" / "laqn_sites_all.json"
    data = json.loads(sites_path.read_text(encoding="utf-8"))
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
        if not (-2.0 <= lon <= 2.0 and 50.5 <= lat <= 52.5):
            continue
        opened = pd.to_datetime(s.get("@DateOpened", ""), errors="coerce")
        closed = pd.to_datetime(s.get("@DateClosed", ""), errors="coerce")
        # Include any site open before 2021-06-01 that remained active at least through 2020-03-01
        if pd.notna(opened) and opened > pd.Timestamp("2021-06-01"):
            continue
        if pd.notna(closed) and closed < pd.Timestamp("2020-03-01"):
            continue
        code = str(s.get("@SiteCode", "")).strip()
        raw_type = str(s.get("@SiteType", "")).strip()
        rows.append(
            {
                "raw_station_code": code,
                "station_id": f"london_{code}",
                "station_name": str(s.get("@SiteName", "")).strip(),
                "raw_site_type": raw_type,
                "site_class": classify_site_class(raw_type),
                "latitude": lat,
                "longitude": lon,
                "date_opened": str(opened.date()) if pd.notna(opened) else "",
                "date_closed": str(closed.date()) if pd.notna(closed) else "open",
            }
        )

    df = pd.DataFrame(rows).drop_duplicates(subset=["raw_station_code"]).reset_index(drop=True)
    pts = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["longitude"], df["latitude"]),
        crs="EPSG:4326",
    ).to_crs(epsg=27700)

    in19 = pts.geometry.within(polys["central_2019"]).to_numpy()
    in21 = pts.geometry.within(polys["inner_2021"]).to_numpy()
    in23 = pts.geometry.within(polys["outer_2023"]).to_numpy()

    d19 = pts.geometry.distance(polys["central_2019"].boundary).to_numpy() / 1000.0
    d21 = pts.geometry.distance(polys["inner_2021"].boundary).to_numpy() / 1000.0
    d23 = pts.geometry.distance(polys["outer_2023"].boundary).to_numpy() / 1000.0

    df["in_central_2019"] = in19
    df["in_inner_2021"] = in21
    df["in_outer_2023"] = in23
    df["signed_dist_2019_km"] = np.where(in19, -d19, d19)
    df["signed_dist_2021_km"] = np.where(in21, -d21, d21)
    df["signed_dist_2023_km"] = np.where(in23, -d23, d23)

    wave_zone = np.full(len(df), "far_gt_15km", dtype=object)
    wave_zone[(~in23) & (d23 <= 15.0)] = "outside_0_15km"
    wave_zone[in23 & (~in21)] = "outer_2023"
    wave_zone[in21 & (~in19)] = "inner_2021"
    wave_zone[in19] = "central_2019"
    df["wave_zone"] = wave_zone

    # Keep all sites inside London-wide ULEZ or within 15 km outside
    df = df[df["wave_zone"] != "far_gt_15km"].copy().reset_index(drop=True)
    return df


def _fetch_one_laqn_multipollutant(
    code: str,
    years: list[int],
    cache_dir: Path,
) -> pd.DataFrame | None:
    """Fetch 2018-2025 daily NO2, NOx (as NO2), NO, PM2.5, PM10 from LondonAir RData + AURN PM fallback."""
    cache_p = cache_dir / f"laqn_mp_daily_{code}_{years[0]}_{years[-1]}.parquet"
    if cache_p.exists():
        return pd.read_parquet(cache_p)

    yr_frames: list[pd.DataFrame] = []
    aurn_code = LONDON_AURN_PM_CODES.get(code)

    for yr in years:
        url = LONDONAIR_RDATA_URL.format(code=code, year=yr)
        laqn_yr: pd.DataFrame | None = None
        try:
            r = requests.get(url, headers=HDR, timeout=20)
            if r.status_code == 200 and len(r.content) >= 200:
                conv = rdata.conversion.convert(rdata.parser.parse_data(r.content))
                if conv:
                    df_h = next(iter(conv.values()))
                    if isinstance(df_h, pd.DataFrame) and "date" in df_h.columns:
                        cmap = {c.lower(): c for c in df_h.columns}
                        dt = pd.to_datetime(pd.to_numeric(df_h["date"], errors="coerce"), unit="s", utc=True).dt.tz_localize(None)
                        tmp = pd.DataFrame({"date": dt.dt.floor("D")})
                        if "no2" in cmap:
                            no2_ppb = pd.to_numeric(df_h[cmap["no2"]], errors="coerce")
                            tmp["no2_ug_m3"] = no2_ppb * NO2_PPB_TO_UG_M3
                        else:
                            no2_ppb = pd.Series(np.nan, index=df_h.index)
                            tmp["no2_ug_m3"] = np.nan

                        if "nox" in cmap:
                            nox_ppb = pd.to_numeric(df_h[cmap["nox"]], errors="coerce")
                            tmp["nox_ug_m3"] = nox_ppb * NO2_PPB_TO_UG_M3
                            no_ppb = nox_ppb - no2_ppb
                            # Mask physically impossible negative NO (<-5 ppb) to NaN; clip minor zero drift [-5, 0) to 0
                            no_ppb = no_ppb.where(no_ppb >= -5.0, np.nan).clip(lower=0.0)
                            tmp["no_ug_m3"] = no_ppb * NO_PPB_TO_UG_M3
                        else:
                            tmp["nox_ug_m3"] = np.nan
                            tmp["no_ug_m3"] = np.nan

                        # PM2.5 and PM10 in LondonAir RData are already in ug/m3
                        pm25_col = cmap.get("pm25") or cmap.get("fine")
                        pm10_col = cmap.get("pm10")
                        tmp["pm25_ug_m3"] = pd.to_numeric(df_h[pm25_col], errors="coerce") if pm25_col else np.nan
                        tmp["pm10_ug_m3"] = pd.to_numeric(df_h[pm10_col], errors="coerce") if pm10_col else np.nan

                        # Mask negative readings and extreme implausible sensor spikes
                        for pc, hi in [
                            ("no2_ug_m3", 300.0),
                            ("nox_ug_m3", 1500.0),
                            ("no_ug_m3", 1000.0),
                            ("pm25_ug_m3", 300.0),
                            ("pm10_ug_m3", 400.0),
                        ]:
                            tmp.loc[(tmp[pc] < 0.0) | (tmp[pc] > hi), pc] = np.nan

                        # WHO/EEA >=18 valid hours/day capture rule per pollutant
                        d_parts: list[pd.DataFrame] = []
                        for pc in POLLUTANTS:
                            agg = tmp.groupby("date", as_index=False).agg(v=(pc, "mean"), n=(pc, "count"))
                            agg = agg[agg["n"] >= 18][["date", "v"]].rename(columns={"v": pc})
                            if not agg.empty:
                                d_parts.append(agg)
                        if d_parts:
                            laqn_yr = d_parts[0]
                            for dp in d_parts[1:]:
                                laqn_yr = laqn_yr.merge(dp, on="date", how="outer")
        except Exception:
            pass

        # Supplement ONLY ratified PM2.5 / PM10 from <25m co-located DEFRA AURN RData
        # (NEVER mix AURN NO2/NOx/NO with LAQN NO2/NOx/NO to preserve exact stoichiometry).
        if aurn_code is not None:
            try:
                ra = requests.get(AURN_RDATA_URL.format(code=aurn_code, year=yr), headers=HDR, timeout=20)
                if ra.status_code == 200 and len(ra.content) >= 200:
                    ca = rdata.conversion.convert(rdata.parser.parse_data(ra.content))
                    if ca:
                        da = next(iter(ca.values()))
                        if isinstance(da, pd.DataFrame) and "date" in da.columns:
                            dt_a = pd.to_datetime(pd.to_numeric(da["date"], errors="coerce"), unit="s", utc=True).dt.tz_localize(None)
                            ta = pd.DataFrame({"date": dt_a.dt.floor("D")})
                            for src_c, dst_c in [
                                ("PM2.5", "pm25_ug_m3"),
                                ("PM10", "pm10_ug_m3"),
                            ]:
                                if src_c in da.columns:
                                    v = pd.to_numeric(da[src_c], errors="coerce")
                                    v = v.where(v >= 0.0, np.nan)
                                    ta[dst_c] = v
                            a_parts: list[pd.DataFrame] = []
                            for pc in ("pm25_ug_m3", "pm10_ug_m3"):
                                if pc in ta.columns:
                                    agg = ta.groupby("date", as_index=False).agg(v=(pc, "mean"), n=(pc, "count"))
                                    agg = agg[agg["n"] >= 18][["date", "v"]].rename(columns={"v": f"{pc}_aurn"})
                                    if not agg.empty:
                                        a_parts.append(agg)
                            if a_parts:
                                aurn_yr = a_parts[0]
                                for ap in a_parts[1:]:
                                    aurn_yr = aurn_yr.merge(ap, on="date", how="outer")
                                if laqn_yr is None:
                                    laqn_yr = aurn_yr.rename(columns={f"{pc}_aurn": pc for pc in ("pm25_ug_m3", "pm10_ug_m3")})
                                else:
                                    laqn_yr = laqn_yr.merge(aurn_yr, on="date", how="outer")
                                    for pc in ("pm25_ug_m3", "pm10_ug_m3"):
                                        ac = f"{pc}_aurn"
                                        if ac in laqn_yr.columns:
                                            if pc not in laqn_yr.columns:
                                                laqn_yr[pc] = laqn_yr[ac]
                                            else:
                                                laqn_yr[pc] = laqn_yr[pc].fillna(laqn_yr[ac])
                                            laqn_yr = laqn_yr.drop(columns=[ac])
            except Exception:
                pass

        if laqn_yr is not None and not laqn_yr.empty:
            for pc in POLLUTANTS:
                if pc not in laqn_yr.columns:
                    laqn_yr[pc] = np.nan
            yr_frames.append(laqn_yr[["date", *POLLUTANTS]])

    if not yr_frames:
        return None
    out = pd.concat(yr_frames, ignore_index=True).groupby("date", as_index=False).mean()
    out["station_id"] = f"london_{code}"
    out.to_parquet(cache_p, index=False)
    return out


def ingest_london_2018_2025(
    start_date: str = "2018-01-01",
    end_date: str = "2025-09-30",
    apply_audit_exclusions: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ingest extended 2018-2025 London multi-pollutant panel with NASA POWER meteorology.

    Applies `AUDIT_EXCLUDED_STATIONS` (`london_WA9`, `london_CD1`, `london_CR7`) consistently
    when `apply_audit_exclusions=True` (fixing ); set `apply_audit_exclusions=False`
    only for the dedicated Wave 1 pre-dropout sensitivity comparison.
    """
    polys = ensure_london_wave_polygons()
    st_df = load_london_multiwave_stations(polys)

    # Strictly apply verified audit-excluded stations 
    if apply_audit_exclusions:
        n_before = len(st_df)
        st_df = st_df[~st_df["station_id"].isin(AUDIT_EXCLUDED_STATIONS)].copy().reset_index(drop=True)
        n_dropped = n_before - len(st_df)
        print(
            f"[london_multiwave] Applied AUDIT_EXCLUDED_STATIONS: excluded {n_dropped} London sites "
            f"({sorted(s for s in AUDIT_EXCLUDED_STATIONS if s.startswith('london_'))}).",
            flush=True,
        )
    cache_dir = DATA_RAW_DIR / "aq" / "laqn_london_multiwave"
    cache_dir.mkdir(parents=True, exist_ok=True)
    years = list(range(pd.Timestamp(start_date).year, pd.Timestamp(end_date).year + 1))

    print(
        f"[london_multiwave] Fetching 2018-2025 multi-pollutant RData for {len(st_df)} London sites "
        f"(central={sum(st_df['wave_zone']=='central_2019')}, inner={sum(st_df['wave_zone']=='inner_2021')}, "
        f"outer={sum(st_df['wave_zone']=='outer_2023')}, outside={sum(st_df['wave_zone']=='outside_0_15km')})...",
        flush=True,
    )

    parts: list[pd.DataFrame] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(_fetch_one_laqn_multipollutant, c, years, cache_dir) for c in st_df["raw_station_code"]]
        for f in futs:
            res = f.result()
            if res is not None and not res.empty:
                parts.append(res)

    aq = pd.concat(parts, ignore_index=True)
    aq["date"] = pd.to_datetime(aq["date"])
    aq = aq[(aq["date"] >= pd.Timestamp(start_date)) & (aq["date"] <= pd.Timestamp(end_date))].copy()

    # Mask verified M1/M2 sensor anomaly dates (ZV2 Jan 2024 pre-shutdown drift, SK8 2021-09-08 spike)
    mask_zv2 = (aq["station_id"] == "london_ZV2") & (aq["date"] >= "2024-01-15") & (aq["date"] <= "2024-01-20")
    mask_sk8 = (aq["station_id"] == "london_SK8") & (aq["date"] == "2021-09-08")
    for pc in ("no2_ug_m3", "nox_ug_m3", "no_ug_m3"):
        aq.loc[mask_zv2 | mask_sk8, pc] = np.nan

    # Fetch 100% consistent NASA POWER MERRA-2 daily weather across 2018-2025 (US Gov Public Domain)
    # Use London ULEZ centroid (51.5005, -0.1112)
    wdf = fetch_nasa_power_daily("london", lat=51.5005, lon=-0.1112, start_date=start_date, end_date=end_date)

    panel = aq.merge(st_df, on="station_id", how="inner").merge(wdf, on="date", how="inner")
    panel["city"] = "london"
    panel = panel.sort_values(["station_id", "date"]).reset_index(drop=True)

    if apply_audit_exclusions:
        DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
        pq_path = DATA_PROCESSED_DIR / "london_multiwave_panel.parquet"
        if not pq_path.exists():
            panel.to_parquet(pq_path, index=False)

    # Station summary table
    st_summary = (
        panel.groupby(["station_id", "raw_station_code", "station_name", "raw_site_type", "site_class", "wave_zone", "signed_dist_2019_km", "signed_dist_2021_km", "signed_dist_2023_km"], as_index=False)
        .agg(
            first_date=("date", "min"),
            last_date=("date", "max"),
            n_days_no2=("no2_ug_m3", lambda s: int(s.notna().sum())),
            n_days_nox=("nox_ug_m3", lambda s: int(s.notna().sum())),
            n_days_no=("no_ug_m3", lambda s: int(s.notna().sum())),
            n_days_pm25=("pm25_ug_m3", lambda s: int(s.notna().sum())),
            n_days_pm10=("pm10_ug_m3", lambda s: int(s.notna().sum())),
            mean_no2=("no2_ug_m3", "mean"),
            mean_nox=("nox_ug_m3", "mean"),
            mean_pm25=("pm25_ug_m3", "mean"),
            mean_pm10=("pm10_ug_m3", "mean"),
        )
    )
    if apply_audit_exclusions:
        st_summary.to_csv(OUTPUT_TABLES_DIR / "london_multiwave_stations.csv", index=False)
    print(f"[london_multiwave] Built panel: {len(panel):,} station-days across {panel['station_id'].nunique()} sites.", flush=True)
    return panel, st_summary


def _weather_normalize_wave_window(
    panel: pd.DataFrame,
    pollutant: str,
    win_start: str,
    win_end: str,
    enf_date: str,
    ann_date: str | None = None,
    min_pre_days: int = 180,
    min_post_days: int = 120,
) -> pd.DataFrame:
    """Run contiguous 30-day temporal-block weather normalization (+/-5d embargo) per station within a wave window.

    When `ann_date` falls strictly inside `(win_start, enf_date)` with >=45 days gap (Wave 3),
    jointly includes `["is_anticipation", "is_post"]` matching `src.stage1_dml`.
    """
    dt_s = pd.Timestamp(win_start)
    dt_e = pd.Timestamp(win_end)
    dt_enf = pd.Timestamp(enf_date)
    dt_ann = pd.Timestamp(ann_date) if ann_date else None
    use_ant = (
        dt_ann is not None
        and (dt_ann - dt_s).days >= 120
        and (dt_enf - dt_ann).days >= 45
    )

    sub = panel[(panel["date"] >= dt_s) & (panel["date"] <= dt_e)].dropna(subset=[pollutant]).copy()
    sub["is_post"] = (sub["date"] >= dt_enf).astype(float)
    if use_ant and dt_ann is not None:
        sub["is_anticipation"] = ((sub["date"] >= dt_ann) & (sub["date"] < dt_enf)).astype(float)
        treat_cols = ["is_anticipation", "is_post"]
        pre_cutoff = dt_ann
    else:
        treat_cols = ["is_post"]
        pre_cutoff = dt_enf

    frames: list[pd.DataFrame] = []
    for sid, sdf in sub.groupby("station_id"):
        n_pre = int((sdf["date"] < pre_cutoff).sum())
        n_post = int((sdf["date"] >= dt_enf).sum())
        if n_pre < min_pre_days or n_post < min_post_days:
            continue
        try:
            res = estimate_station_dml(
                sdf,
                y_col=pollutant,
                treatment_cols=treat_cols,
                weather_cols=DEFAULT_WEATHER_COLS,
                block_days=30,
                n_folds=5,
                embargo_days=5,
            )
        except Exception:
            continue
        d = res.daily_series[["date", "y_raw", "y_weather_norm"]].copy()
        d["station_id"] = sid
        d["city"] = "london"
        d["wave_zone"] = str(sdf["wave_zone"].iloc[0])
        d["site_class"] = str(sdf["site_class"].iloc[0])
        d["signed_dist_2023_km"] = float(sdf["signed_dist_2023_km"].iloc[0])
        d["r2_weather_oof"] = float(res.r2_outcome_oof)
        d["baseline_pre_mean"] = float(sdf.loc[sdf["date"] < pre_cutoff, pollutant].mean())
        d["in_anticipation"] = ((d["date"] >= dt_ann) & (d["date"] < dt_enf)) if (use_ant and dt_ann is not None) else False
        frames.append(d)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _wave_event_study_and_pretrend(
    wn_df: pd.DataFrame,
    tr_ids: set[str],
    ctrl_ids: set[str],
    enf_date: str,
    q_min: int = -4,
    q_max: int = 4,
) -> tuple[list[dict[str, Any]], float, float, int, int]:
    """Run quarterly event study and joint Wald pre-trend F-test on weather-normalized wave panel."""
    pair = wn_df[wn_df["station_id"].isin(tr_ids | ctrl_ids)].copy()
    if pair.empty:
        return [], np.nan, np.nan, 0, 0
    dt_enf = pd.Timestamp(enf_date)
    pair["ym_city"] = "london_" + pair["date"].dt.to_period("M").astype(str)
    pair["rel_q"] = np.floor((pair["date"] - dt_enf).dt.days / 91.25).astype(int)
    pair = pair[(pair["rel_q"] >= q_min) & (pair["rel_q"] <= q_max)].copy()
    pair["is_tr"] = pair["station_id"].isin(tr_ids).astype(float)

    qs = sorted(q for q in pair["rel_q"].unique() if q != -1)
    q_cols: list[str] = []
    for q in qs:
        col = f"q_{q}"
        pair[col] = (pair["is_tr"] * (pair["rel_q"] == q).astype(float))
        q_cols.append(col)

    res = twfe_clustered_did(pair, "y_weather_norm", q_cols)
    if not res["ok"]:
        return [], np.nan, np.nan, 0, 0

    lead_qs = [q for q in qs if q <= -2]
    f_stat, f_pval, df1, df2 = np.nan, np.nan, 0, int(res["df_t"])
    if lead_qs:
        idx = [q_cols.index(f"q_{q}") for q in lead_qs]
        b = np.array([res["params"][f"q_{q}"] for q in lead_qs], dtype=float)
        V = res["vcov"][np.ix_(idx, idx)]
        try:
            chi2 = float(b.T @ np.linalg.pinv(V) @ b)
            df1 = len(lead_qs)
            f_stat = chi2 / df1
            f_pval = float(stats.f.sf(f_stat, df1, max(1, df2)))
        except Exception:
            pass

    es_rows: list[dict[str, Any]] = [
        {"rel_quarter": -1, "coef": 0.0, "se": 0.0, "p_value": np.nan, "ci_low_95": 0.0, "ci_high_95": 0.0}
    ]
    for q in qs:
        c = f"q_{q}"
        es_rows.append(
            {
                "rel_quarter": int(q),
                "coef": res["params"][c],
                "se": res["se"][c],
                "p_value": res["pvalues"][c],
                "ci_low_95": res["ci_low"][c],
                "ci_high_95": res["ci_high"][c],
            }
        )
    return es_rows, f_stat, f_pval, df1, df2


WEBB_6PT_WEIGHTS = np.array(
    [-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)],
    dtype=float,
)


def webb_wild_cluster_bootstrap_did(
    pair_df: pd.DataFrame,
    y_col: str = "y_weather_norm",
    treat_col: str = "treat_x_post",
    unit_col: str = "station_id",
    time_col: str = "ym_city",
    n_boot: int = 1999,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Webb (2023) 6-point Wild Cluster Restricted (WCR) studentized bootstrap with test-inverted 95% CIs.

    Collapses daily rows to exact weighted `(unit, time, treat_x_post)` sufficient cells
    (algebraically identical to daily TWFE point estimates and station cluster scores) and
    exploits exact linearity of the WCR restricted residual `u(beta_0) = y_tilde - beta_0 * x_tilde`
    (Roodman, Nielsen, MacKinnon & Webb 2019; MacKinnon, Nielsen & Webb 2023) to invert the
    studentized WCR test `p_Webb(beta_0) = alpha` for exact asymmetric 95% confidence intervals
    rather than symmetric `beta_obs +/- q_crit(0) * se_obs`.
    """
    sub = pair_df[[y_col, treat_col, unit_col, time_col]].dropna().copy()
    if len(sub) < 30 or sub[unit_col].nunique() < 4:
        return {"p_webb_wcr": float("nan"), "ci_low_webb": float("nan"), "ci_high_webb": float("nan")}

    cells = (
        sub.groupby([unit_col, time_col, treat_col], as_index=False)
        .agg(y_bar=(y_col, "mean"), w=(y_col, "size"))
    )
    u_codes, u_uniques = pd.factorize(cells[unit_col])
    t_codes, t_uniques = pd.factorize(cells[time_col])
    n_u = len(u_uniques)
    n_t = len(t_uniques)
    n_c = len(cells)

    w = cells["w"].to_numpy(dtype=float)
    sw = np.sqrt(w)
    u_wsum = np.bincount(u_codes, weights=w, minlength=n_u)
    t_wsum = np.bincount(t_codes, weights=w, minlength=n_t)

    # Indicator matrices for fast BLAS weighted FWL projection
    U_w = np.zeros((n_u, n_c), dtype=float)
    U_w[u_codes, np.arange(n_c)] = w
    T_w = np.zeros((n_t, n_c), dtype=float)
    T_w[t_codes, np.arange(n_c)] = w
    U_ind = np.zeros((n_u, n_c), dtype=float)
    U_ind[u_codes, np.arange(n_c)] = 1.0
    u_inv = 1.0 / np.maximum(u_wsum, 1e-12)
    t_inv = 1.0 / np.maximum(t_wsum, 1e-12)

    def _demean_1d(vec: np.ndarray) -> np.ndarray:
        v = vec.copy()
        for _ in range(30):
            prev = v.copy()
            v -= ((U_w @ v) * u_inv)[u_codes]
            v -= ((T_w @ v) * t_inv)[t_codes]
            if np.max(np.abs(v - prev)) < 1e-9:
                break
        return v

    def _demean_mat(mat: np.ndarray) -> np.ndarray:
        M = mat.copy()
        for _ in range(25):
            prev = M.copy()
            M -= ((U_w @ M) * u_inv[:, None])[u_codes, :]
            M -= ((T_w @ M) * t_inv[:, None])[t_codes, :]
            if float(np.max(np.abs(M - prev))) < 1e-7:
                break
        return M

    # TWFE-demeaned outcome & treatment: restricted residual under H_0: beta = beta_0 is u0 - beta_0 * x_d
    u0 = _demean_1d(cells["y_bar"].to_numpy(dtype=float))
    x_d = _demean_1d(cells[treat_col].to_numpy(dtype=float))

    Xw = x_d * sw
    yw = u0 * sw
    denom = float(Xw @ Xw)
    if denom <= 1e-12:
        return {"p_webb_wcr": float("nan"), "ci_low_webb": float("nan"), "ci_high_webb": float("nan")}

    beta_obs = float((Xw @ yw) / denom)
    resid_obs = yw - Xw * beta_obs
    sc_obs = U_ind @ (Xw * resid_obs)
    se_cr_scale = np.sqrt(n_u / max(1.0, n_u - 1.0))
    se_obs = float(se_cr_scale * np.sqrt(float(sc_obs @ sc_obs)) / denom)
    if not np.isfinite(se_obs) or se_obs <= 1e-12:
        return {"p_webb_wcr": float("nan"), "ci_low_webb": float("nan"), "ci_high_webb": float("nan")}

    # Precompute exact linear-in-beta_0 bootstrap numerator & quadratic-in-beta_0 SE^2 across batches
    rng = np.random.default_rng(seed)
    dA_parts: list[np.ndarray] = []
    dB_parts: list[np.ndarray] = []
    qAA_parts: list[np.ndarray] = []
    qAB_parts: list[np.ndarray] = []
    qBB_parts: list[np.ndarray] = []

    batch_size = 500
    remaining = int(n_boot)
    while remaining > 0:
        b_cur = min(batch_size, remaining)
        remaining -= b_cur
        V = rng.choice(WEBB_6PT_WEIGHTS, size=(n_u, b_cur))
        V_c = V[u_codes, :]
        Aw = _demean_mat(u0[:, None] * V_c) * sw[:, None]
        Bw = _demean_mat(x_d[:, None] * V_c) * sw[:, None]

        dA = (Xw @ Aw) / denom
        dB = (Xw @ Bw) / denom
        EA = Aw - Xw[:, None] * dA[None, :]
        EB = Bw - Xw[:, None] * dB[None, :]
        SA = U_ind @ (Xw[:, None] * EA)
        SB = U_ind @ (Xw[:, None] * EB)

        dA_parts.append(dA)
        dB_parts.append(dB)
        qAA_parts.append(np.sum(SA * SA, axis=0))
        qAB_parts.append(np.sum(SA * SB, axis=0))
        qBB_parts.append(np.sum(SB * SB, axis=0))

    dA_all = np.concatenate(dA_parts)
    dB_all = np.concatenate(dB_parts)
    qAA_all = np.concatenate(qAA_parts)
    qAB_all = np.concatenate(qAB_parts)
    qBB_all = np.concatenate(qBB_parts)
    c2 = (se_cr_scale / denom) ** 2

    def _p_wcr(beta0: float) -> float:
        t_o = abs((beta_obs - beta0) / se_obs)
        num = np.abs(dA_all - beta0 * dB_all)
        var_b = np.maximum(c2 * (qAA_all - 2.0 * beta0 * qAB_all + (beta0 * beta0) * qBB_all), 0.0)
        se_b = np.sqrt(var_b)
        valid = se_b > 1e-12
        n_val = int(np.sum(valid))
        if n_val < 50:
            return float("nan")
        t_b = num[valid] / se_b[valid]
        return float((1.0 + np.sum(t_b >= t_o)) / (1.0 + n_val))

    p_webb = _p_wcr(0.0)
    if not np.isfinite(p_webb):
        return {"p_webb_wcr": float("nan"), "ci_low_webb": float("nan"), "ci_high_webb": float("nan")}

    # Exact test-inverted (1 - alpha) WCR CI via exponential bracketing + bisection on p_WCR(beta_0) = alpha
    def _invert_side(direction: float) -> float:
        # Walk outward from beta_obs (where p_WCR == 1.0 >= alpha) until p_WCR < alpha
        step = max(se_obs, 1e-4)
        inner = beta_obs
        outer = beta_obs + direction * step
        p_out = _p_wcr(outer)
        found = np.isfinite(p_out) and (p_out < alpha)
        for _ in range(28):
            if found:
                break
            inner = outer
            step *= 2.0
            outer = beta_obs + direction * step
            p_out = _p_wcr(outer)
            if np.isfinite(p_out) and (p_out < alpha):
                found = True
                break
        if not found:
            return float(direction * np.inf)
        # Bisect between inner (p >= alpha) and outer (p < alpha) to tight precision
        lo_b, hi_b = inner, outer
        for _ in range(44):
            mid = 0.5 * (lo_b + hi_b)
            pm = _p_wcr(mid)
            if not np.isfinite(pm) or pm >= alpha:
                lo_b = mid
            else:
                hi_b = mid
            if abs(hi_b - lo_b) <= 1e-6 * max(se_obs, 1e-4):
                break
        return float(0.5 * (lo_b + hi_b))

    ci_lo = _invert_side(-1.0)
    ci_hi = _invert_side(+1.0)
    return {
        "p_webb_wcr": p_webb,
        "ci_low_webb": ci_lo,
        "ci_high_webb": ci_hi,
    }


def conley_taber_small_control_did(
    pair_df: pd.DataFrame,
    tr_ids: set[str],
    ctrl_ids: set[str],
    y_col: str = "y_weather_norm",
    post_col: str = "is_post",
    max_draws: int = 4000,
    seed: int = 42,
    min_controls: int = 4,
) -> float:
    """Strictly control-based Conley-Taber (2011) inference for DiD.

    Computes each station's post-minus-pre change Delta_i = mean(y_post) - mean(y_pre) and builds
    the empirical null distribution STRICTLY from demeaned control-unit shocks `d_ct - mean(d_ct)`
    (with finite-sample Bessel scaling `sqrt(N_ct / (N_ct - 1))`), accounting for both treated-mean
    and control-mean sampling error. NEVER switches to permuting demeaned treated units (which
    conflates treatment effect heterogeneity with untreated shock variance!).

    Returns `NaN` whenever `N_ct < min_controls` (default 4; e.g., Wave 3 N_co = 2 or 3) because
    an empirical shock distribution cannot be estimated reliably from fewer than 4 control units.
    """
    st_pre = pair_df[pair_df[post_col] == 0.0].groupby("station_id")[y_col].mean()
    st_post = pair_df[pair_df[post_col] == 1.0].groupby("station_id")[y_col].mean()
    deltas = (st_post - st_pre).dropna()

    d_tr = deltas.reindex(sorted(tr_ids)).dropna().to_numpy(dtype=float)
    d_ct = deltas.reindex(sorted(ctrl_ids)).dropna().to_numpy(dtype=float)
    n_tr, n_ct = len(d_tr), len(d_ct)
    if n_tr < 2 or n_ct < int(min_controls):
        return float("nan")

    alpha_obs = float(np.mean(d_tr) - np.mean(d_ct))

    # Strictly control-only empirical untreated shock pool (NEVER touches d_tr!)
    pool_ct = (d_ct - float(np.mean(d_ct))) * np.sqrt(n_ct / (n_ct - 1.0))
    if float(np.max(np.abs(pool_ct))) <= 1e-12:
        return float("nan")

    rng = np.random.default_rng(seed)
    # Vectorized draws from empirical control residual distribution for both treated & control averages
    idx_tr = rng.integers(0, n_ct, size=(max_draws, n_tr))
    idx_ct = rng.integers(0, n_ct, size=(max_draws, n_ct))
    placebo_vals = pool_ct[idx_tr].mean(axis=1) - pool_ct[idx_ct].mean(axis=1)

    return float((1.0 + np.sum(np.abs(placebo_vals) >= abs(alpha_obs))) / (1.0 + len(placebo_vals)))


def run_london_multiwave_analysis(
    panel: pd.DataFrame,
    apply_audit_exclusions: bool = True,
    write_outputs: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run all 3 London ULEZ waves across NO2/NOx/NO/PM2.5/PM10 and roadside vs urban background.

    Enforces `AUDIT_EXCLUDED_STATIONS` (`london_WA9`, `london_CD1`, `london_CR7`) consistently
    when `apply_audit_exclusions=True`  and replaces invalid `N_control < 5` CR1
    t-tests with Webb (2023) 6-point WCR bootstrap & Conley-Taber (2011) inference .
    """
    if apply_audit_exclusions:
        panel = panel[~panel["station_id"].isin(AUDIT_EXCLUDED_STATIONS)].copy()
    # Define wave designs (clean non-overlapping pre/post windows avoiding cross-wave contamination):
    wave_specs = [
        {
            "wave": "wave1_central_2019",
            "window_label": "pre_covid_2018_2020q1",
            "win_start": "2018-01-01",
            "win_end": "2020-03-15",  # Stops cleanly before UK COVID-19 lockdown (2020-03-23)
            "enf_date": "2019-04-08",
            "treated_zones": ["central_2019"],
            "control_zones": ["outer_2023", "outside_0_15km"],  # Strictly not-yet-treated through 2023!
            "min_pre": 180,
            "min_post": 150,
            "q_min": -4,
            "q_max": 3,
        },
        {
            "wave": "wave1_central_2019",
            "window_label": "full_pre_wave2_2018_2021",
            "win_start": "2018-01-01",
            "win_end": "2021-10-24",
            "enf_date": "2019-04-08",
            "treated_zones": ["central_2019"],
            "control_zones": ["outer_2023", "outside_0_15km"],
            "min_pre": 180,
            "min_post": 240,
            "q_min": -4,
            "q_max": 6,
        },
        {
            "wave": "wave2_inner_2021",
            "window_label": "post_lockdown_2020h2_2023",
            "win_start": "2020-07-01",
            "win_end": "2023-08-28",  # Stops cleanly before Outer ULEZ launch (2023-08-29)
            "enf_date": "2021-10-25",
            "treated_zones": ["inner_2021"],  # Newly treated Inner ring ONLY (excludes already-treated Central!)
            "control_zones": ["outer_2023", "outside_0_15km"],  # Not-yet-treated Outer + Exterior
            "min_pre": 180,
            "min_post": 240,
            "q_min": -5,
            "q_max": 6,
        },
        {
            "wave": "wave2_inner_2021",
            "window_label": "full_2018_2023",
            "win_start": "2018-01-01",
            "win_end": "2023-08-28",
            "enf_date": "2021-10-25",
            "treated_zones": ["inner_2021"],
            "control_zones": ["outer_2023", "outside_0_15km"],
            "min_pre": 365,
            "min_post": 240,
            "q_min": -8,
            "q_max": 6,
        },
        {
            "wave": "wave3_outer_2023",
            "window_label": "outer_newly_treated_2022_2025",
            "win_start": "2022-01-01",
            "win_end": "2025-09-30",
            "ann_date": "2022-11-25",
            "enf_date": "2023-08-29",
            "treated_zones": ["outer_2023"],  # Newly treated Outer ring ONLY!
            "control_zones": ["outside_0_15km"],
            "min_pre": 180,
            "min_post": 150,
            "q_min": -6,
            "q_max": 6,
        },
        {
            "wave": "wave3_outer_2023",
            "window_label": "all_inside_post_w2_2022_2025",
            "win_start": "2022-01-01",  # Strictly post-Wave-2 (2021-10-25) to avoid staggered pre-contamination!
            "win_end": "2025-09-30",
            "ann_date": "2022-11-25",
            "enf_date": "2023-08-29",
            "treated_zones": ["central_2019", "inner_2021", "outer_2023"],
            "control_zones": ["outside_0_15km"],
            "min_pre": 180,
            "min_post": 150,
            "q_min": -6,
            "q_max": 6,
        },
    ]

    did_rows: list[dict[str, Any]] = []
    es_rows_all: list[dict[str, Any]] = []

    for ws in wave_specs:
        for poll in POLLUTANTS:
            wn = _weather_normalize_wave_window(
                panel,
                pollutant=poll,
                win_start=ws["win_start"],
                win_end=ws["win_end"],
                enf_date=ws["enf_date"],
                ann_date=ws.get("ann_date"),
                min_pre_days=ws["min_pre"],
                min_post_days=ws["min_post"],
            )
            if wn.empty:
                continue
            wn["ym_city"] = "london_" + wn["date"].dt.to_period("M").astype(str)
            wn["is_post"] = (wn["date"] >= pd.Timestamp(ws["enf_date"])).astype(float)
            # For Wave 3 clean post-vs-pre DiD, exclude the anticipation window (matching src/donut_did.py)
            wn_clean = wn[~wn["in_anticipation"]].copy()

            # Evaluate all_sites, roadside_kerbside, and urban_background cleanly
            for sc_label, sc_filter in [
                ("all_sites", None),
                ("roadside_kerbside", "roadside_kerbside"),
                ("urban_background", "urban_background"),
            ]:
                sub_es = wn if sc_filter is None else wn[wn["site_class"] == sc_filter].copy()
                sub = wn_clean if sc_filter is None else wn_clean[wn_clean["site_class"] == sc_filter].copy()
                tr_ids = set(sub.loc[sub["wave_zone"].isin(ws["treated_zones"]), "station_id"])
                ctrl_ids = set(sub.loc[sub["wave_zone"].isin(ws["control_zones"]), "station_id"])
                # For Wave 3, also evaluate clean 4-15 km exterior control buffer (excludes border ST6/TK8)
                ctrl_sets = [("all_wave_controls", ctrl_ids)]
                if ws["wave"] == "wave3_outer_2023":
                    ctrl_4_15 = set(
                        sub.loc[
                            sub["wave_zone"].isin(ws["control_zones"]) & (sub["signed_dist_2023_km"] >= 4.0),
                            "station_id",
                        ]
                    )
                    ctrl_sets.append(("outer_4_15km_donut", ctrl_4_15))

                for ctrl_lbl, cids in ctrl_sets:
                    if len(tr_ids) < 2 or len(cids) < 2:
                        continue
                    pair = sub[sub["station_id"].isin(tr_ids | cids)].copy()
                    pair["treat_x_post"] = pair["station_id"].isin(tr_ids).astype(float) * pair["is_post"]
                    res = twfe_clustered_did(pair, "y_weather_norm", ["treat_x_post"])
                    if not res["ok"]:
                        continue
                    # Same regression without any weather adjustment, reported beside the adjusted one.
                    raw = twfe_clustered_did(pair, "y_raw", ["treat_x_post"])

                    # Pre-treatment mean of treated sites (for exact % change)
                    pre_tr_mean = float(
                        pair.loc[pair["station_id"].isin(tr_ids) & (pair["is_post"] == 0.0), "y_raw"].mean()
                    )
                    did_est = float(res["params"]["treat_x_post"])
                    se_cr1 = float(res["se"]["treat_x_post"])
                    p_cr1 = float(res["pvalues"]["treat_x_post"])
                    ci_lo_cr1 = float(res["ci_low"]["treat_x_post"])
                    ci_hi_cr1 = float(res["ci_high"]["treat_x_post"])
                    pct_vs_pre = (100.0 * did_est / pre_tr_mean) if pre_tr_mean > 0 else np.nan

                    # Small-cluster-valid inference :
                    # Test-inverted Webb 6-point WCR bootstrap + strictly control-only Conley-Taber (NaN if N_co < 4)
                    webb = webb_wild_cluster_bootstrap_did(
                        pair,
                        y_col="y_weather_norm",
                        treat_col="treat_x_post",
                        unit_col="station_id",
                        time_col="ym_city",
                        n_boot=1999,
                        seed=42,
                    )
                    p_webb = float(webb["p_webb_wcr"])
                    ci_lo_webb = float(webb["ci_low_webb"])
                    ci_hi_webb = float(webb["ci_high_webb"])
                    p_ct = float(conley_taber_small_control_did(pair, tr_ids, cids))

                    small_ctrl = bool(len(cids) < 5)
                    ct_unreliable = bool(len(cids) < 5)
                    ct_status = (
                        "N/A (N_co < 4)"
                        if len(cids) < 4
                        else ("UNRELIABLE (N_co = 4)" if len(cids) < 5 else "CONTROL_ONLY_OK")
                    )
                    if small_ctrl:
                        valid_small_ps = [p for p in (p_webb, p_ct) if np.isfinite(p)]
                        p_primary = float(max(valid_small_ps)) if valid_small_ps else p_cr1
                        ci_lo_primary = ci_lo_webb if np.isfinite(ci_lo_webb) else ci_lo_cr1
                        ci_hi_primary = ci_hi_webb if np.isfinite(ci_hi_webb) else ci_hi_cr1
                        if len(cids) < 4:
                            inf_method = "webb_wcr_test_inverted_small_control_ct_na"
                            inf_warn = f"SMALL_CONTROL_N={len(cids)}_CR1_INVALID_CT_NA_RELY_ON_WEBB_OR_SDID"
                        else:
                            inf_method = "webb_wcr_test_inverted_and_conley_taber_small_control"
                            inf_warn = f"SMALL_CONTROL_N={len(cids)}_CR1_INVALID_CT_UNRELIABLE_RELY_ON_WEBB_OR_SDID"
                    else:
                        p_primary = p_cr1
                        ci_lo_primary = ci_lo_cr1
                        ci_hi_primary = ci_hi_cr1
                        inf_method = "cr1_cluster_t_with_webb_wcr_inverted_and_ct_check"
                        inf_warn = ""

                    # Pre-trend F-test & event study on full window (including anticipation quarters)
                    es_list, f_stat, f_pval, df1, df2 = _wave_event_study_and_pretrend(
                        sub_es, tr_ids, cids, ws["enf_date"], q_min=ws["q_min"], q_max=ws["q_max"]
                    )
                    did_rows.append(
                        {
                            "wave": ws["wave"],
                            "window_label": ws["window_label"],
                            "enforcement_date": ws["enf_date"],
                            "pollutant": poll,
                            "site_class": sc_label,
                            "control_def": ctrl_lbl,
                            "n_treated": len(tr_ids),
                            "n_control": len(cids),
                            "n_obs": int(res["n_obs"]),
                            "mean_r2_weather_oof": float(pair.groupby("station_id")["r2_weather_oof"].first().mean()),
                            "pre_treated_mean": pre_tr_mean,
                            "did_est": did_est,
                            "se_cluster": se_cr1,
                            "p_value": p_primary,
                            "p_value_cr1": p_cr1,
                            "p_value_webb_wcr": p_webb,
                            "p_value_conley_taber": p_ct,
                            "ct_small_control_unreliable": ct_unreliable,
                            "ct_status": ct_status,
                            "small_control_flag": small_ctrl,
                            "inference_method": inf_method,
                            "inference_warning": inf_warn,
                            "ci_low": ci_lo_primary,
                            "ci_high": ci_hi_primary,
                            "ci_low_pct": (100.0 * ci_lo_primary / pre_tr_mean) if pre_tr_mean > 0 else np.nan,
                            "ci_high_pct": (100.0 * ci_hi_primary / pre_tr_mean) if pre_tr_mean > 0 else np.nan,
                            "ci_low_95": ci_lo_primary,
                            "ci_high_95": ci_hi_primary,
                            "ci_low_95_pct": (100.0 * ci_lo_primary / pre_tr_mean) if pre_tr_mean > 0 else np.nan,
                            "ci_high_95_pct": (100.0 * ci_hi_primary / pre_tr_mean) if pre_tr_mean > 0 else np.nan,
                            "ci_low_95_webb_inverted": ci_lo_webb,
                            "ci_high_95_webb_inverted": ci_hi_webb,
                            "ci_low_95_cr1": ci_lo_cr1,
                            "ci_high_95_cr1": ci_hi_cr1,
                            "pct_of_pre_mean": pct_vs_pre,
                            "did_unadjusted": float(raw["params"]["treat_x_post"]),
                            "se_unadjusted": float(raw["se"]["treat_x_post"]),
                            "p_value_unadjusted": float(raw["pvalues"]["treat_x_post"]),
                            "pretrend_f_stat": f_stat,
                            "pretrend_p_value": f_pval,
                            "pretrend_df1": df1,
                            "pretrend_df2": df2,
                        }
                    )

                    if sc_label == "all_sites" and ctrl_lbl == "all_wave_controls":
                        for er in es_list:
                            es_rows_all.append(
                                {
                                    "wave": ws["wave"],
                                    "window_label": ws["window_label"],
                                    "pollutant": poll,
                                    "n_treated": len(tr_ids),
                                    "n_control": len(cids),
                                    "pretrend_f_stat": f_stat,
                                    "pretrend_p_value": f_pval,
                                    **er,
                                }
                            )

    did_df = pd.DataFrame(did_rows)
    es_df = pd.DataFrame(es_rows_all)

    # Build compliance-saturation summary joining TfL pre-launch compliance rates with primary wave estimates
    comp_rows: list[dict[str, Any]] = []
    primary_win_map = {
        "wave1_central_2019": ("pre_covid_2018_2020q1", "all_wave_controls"),
        "wave2_inner_2021": ("post_lockdown_2020h2_2023", "all_wave_controls"),
        "wave3_outer_2023": ("outer_newly_treated_2022_2025", "outer_4_15km_donut"),
    }
    for tfl in TFL_COMPLIANCE_TRAJECTORY:
        w = tfl["wave"]
        w_lbl, c_lbl = primary_win_map[w]
        row = dict(tfl)
        for poll, tag in [
            ("no2_ug_m3", "no2"),
            ("nox_ug_m3", "nox"),
            ("no_ug_m3", "no"),
            ("pm25_ug_m3", "pm25"),
            ("pm10_ug_m3", "pm10"),
        ]:
            m_all = did_df[
                (did_df["wave"] == w)
                & (did_df["window_label"] == w_lbl)
                & (did_df["pollutant"] == poll)
                & (did_df["site_class"] == "all_sites")
                & (did_df["control_def"] == c_lbl)
            ]
            if not m_all.empty:
                r0 = m_all.iloc[0]
                row[f"{tag}_all_did"] = float(r0["did_est"])
                row[f"{tag}_all_se"] = float(r0["se_cluster"])
                row[f"{tag}_all_p"] = float(r0["p_value"])
                row[f"{tag}_all_ci_low"] = float(r0["ci_low"])
                row[f"{tag}_all_ci_high"] = float(r0["ci_high"])
                row[f"{tag}_all_pct"] = float(r0["pct_of_pre_mean"])
                row[f"{tag}_all_ci_low_pct"] = float(r0["ci_low_pct"])
                row[f"{tag}_all_ci_high_pct"] = float(r0["ci_high_pct"])
                row[f"{tag}_all_ntr"] = int(r0["n_treated"])
                row[f"{tag}_all_nct"] = int(r0["n_control"])
                # Implied effect per 10 pp pre-launch stock AND per 10 pp realized compliance gain
                nc_share = float(tfl["tfl_noncompliant_pre_launch_pct"])
                gain_pp = float(tfl["tfl_compliance_gain_pp"])
                row[f"{tag}_did_per_10pp_noncompliant"] = float(r0["did_est"]) / (nc_share / 10.0)
                row[f"{tag}_did_per_10pp_realized_gain"] = float(r0["did_est"]) / (gain_pp / 10.0)
                row[f"{tag}_pct_per_10pp_realized_gain"] = float(r0["pct_of_pre_mean"]) / (gain_pp / 10.0)
            m_rd = did_df[
                (did_df["wave"] == w)
                & (did_df["window_label"] == w_lbl)
                & (did_df["pollutant"] == poll)
                & (did_df["site_class"] == "roadside_kerbside")
                & (did_df["control_def"] == c_lbl)
            ]
            if not m_rd.empty:
                r1 = m_rd.iloc[0]
                row[f"{tag}_roadside_did"] = float(r1["did_est"])
                row[f"{tag}_roadside_se"] = float(r1["se_cluster"])
                row[f"{tag}_roadside_p"] = float(r1["p_value"])
                row[f"{tag}_roadside_ci_low"] = float(r1["ci_low"])
                row[f"{tag}_roadside_ci_high"] = float(r1["ci_high"])
                row[f"{tag}_roadside_pct"] = float(r1["pct_of_pre_mean"])
                row[f"{tag}_roadside_ci_low_pct"] = float(r1["ci_low_pct"])
                row[f"{tag}_roadside_ci_high_pct"] = float(r1["ci_high_pct"])
        comp_rows.append(row)

    comp_df = pd.DataFrame(comp_rows)

    if write_outputs:
        did_df.to_csv(OUTPUT_TABLES_DIR / "london_multiwave_did.csv", index=False)
        es_df.to_csv(OUTPUT_TABLES_DIR / "london_multiwave_event_study.csv", index=False)
        comp_df.to_csv(OUTPUT_TABLES_DIR / "london_multiwave_compliance.csv", index=False)
        print(f"[london_multiwave] Saved {len(did_df)} wave-pollutant-sitetype DiD rows & {len(es_df)} event-study rows.", flush=True)
    return did_df, es_df, comp_df


def run_audit_exclusion_sensitivity(
    primary_did_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compare primary London multi-wave DiD (strictly excluding WA9/CD1/CR7) vs Wave 1/2/3 retaining them."""
    full_panel, _ = ingest_london_2018_2025(apply_audit_exclusions=False)
    sens_did, _, _ = run_london_multiwave_analysis(
        full_panel, apply_audit_exclusions=False, write_outputs=False
    )
    key_cols = ["wave", "window_label", "pollutant", "site_class", "control_def"]
    keep_primary = primary_did_df[
        primary_did_df["site_class"] == "all_sites"
    ][[*key_cols, "n_treated", "n_control", "did_est", "se_cluster", "p_value", "p_value_webb_wcr", "p_value_conley_taber"]]
    keep_sens = sens_did[
        sens_did["site_class"] == "all_sites"
    ][[*key_cols, "n_treated", "n_control", "did_est", "se_cluster", "p_value"]]

    merged = keep_primary.merge(
        keep_sens, on=key_cols, suffixes=("_audit_excluded_primary", "_with_wa9_cd1_cr7_sensitivity")
    )
    merged["abs_diff_did_ug_m3"] = (
        merged["did_est_audit_excluded_primary"] - merged["did_est_with_wa9_cd1_cr7_sensitivity"]
    ).abs()
    merged.to_csv(OUTPUT_TABLES_DIR / "london_multiwave_audit_exclusion_sensitivity.csv", index=False)
    print(
        f"[london_multiwave] Saved audit-exclusion sensitivity comparison ({len(merged)} rows).",
        flush=True,
    )
    return merged



def _fetch_one_laqn_extended(
    code: str,
    years: list[int],
    cache_dir: Path,
) -> pd.DataFrame | None:
    """Fetch 2016-2026 daily NO2, NOx, NO, O3, PM2.5, PM10 from LondonAir RData + AURN PM/O3 fallback."""
    cache_p = cache_dir / f"laqn_ext_daily_{code}_{years[0]}_{years[-1]}.parquet"
    if cache_p.exists():
        return pd.read_parquet(cache_p)

    yr_frames: list[pd.DataFrame] = []
    aurn_code = LONDON_AURN_PM_CODES.get(code)

    for yr in years:
        url = LONDONAIR_RDATA_URL.format(code=code, year=yr)
        laqn_yr: pd.DataFrame | None = None
        try:
            r = requests.get(url, headers=HDR, timeout=25)
            if r.status_code == 200 and len(r.content) >= 200:
                conv = rdata.conversion.convert(rdata.parser.parse_data(r.content))
                if conv:
                    df_h = next(iter(conv.values()))
                    if isinstance(df_h, pd.DataFrame) and "date" in df_h.columns:
                        cmap = {c.lower(): c for c in df_h.columns}
                        dt = pd.to_datetime(
                            pd.to_numeric(df_h["date"], errors="coerce"), unit="s", utc=True
                        ).dt.tz_localize(None)
                        tmp = pd.DataFrame({"date": dt.dt.floor("D")})
                        if "no2" in cmap:
                            no2_ppb = pd.to_numeric(df_h[cmap["no2"]], errors="coerce")
                            tmp["no2_ug_m3"] = no2_ppb * NO2_PPB_TO_UG_M3
                        else:
                            no2_ppb = pd.Series(np.nan, index=df_h.index)
                            tmp["no2_ug_m3"] = np.nan

                        if "nox" in cmap:
                            nox_ppb = pd.to_numeric(df_h[cmap["nox"]], errors="coerce")
                            tmp["nox_ug_m3"] = nox_ppb * NO2_PPB_TO_UG_M3
                            no_ppb = (nox_ppb - no2_ppb).where((nox_ppb - no2_ppb) >= -5.0, np.nan).clip(lower=0.0)
                            tmp["no_ug_m3"] = no_ppb * NO_PPB_TO_UG_M3
                        else:
                            tmp["nox_ug_m3"] = np.nan
                            tmp["no_ug_m3"] = np.nan

                        if "o3" in cmap:
                            tmp["o3_ug_m3"] = pd.to_numeric(df_h[cmap["o3"]], errors="coerce") * O3_PPB_TO_UG_M3
                        else:
                            tmp["o3_ug_m3"] = np.nan

                        pm25_col = cmap.get("pm25") or cmap.get("fine")
                        pm10_col = cmap.get("pm10")
                        tmp["pm25_ug_m3"] = pd.to_numeric(df_h[pm25_col], errors="coerce") if pm25_col else np.nan
                        tmp["pm10_ug_m3"] = pd.to_numeric(df_h[pm10_col], errors="coerce") if pm10_col else np.nan

                        for pc, hi in [
                            ("no2_ug_m3", 300.0),
                            ("nox_ug_m3", 1500.0),
                            ("no_ug_m3", 1000.0),
                            ("o3_ug_m3", 400.0),
                            ("pm25_ug_m3", 300.0),
                            ("pm10_ug_m3", 400.0),
                        ]:
                            tmp.loc[(tmp[pc] < 0.0) | (tmp[pc] > hi), pc] = np.nan

                        d_parts: list[pd.DataFrame] = []
                        for pc in EXTENDED_POLLUTANTS:
                            agg = tmp.groupby("date", as_index=False).agg(v=(pc, "mean"), n=(pc, "count"))
                            agg = agg[agg["n"] >= 18][["date", "v"]].rename(columns={"v": pc})
                            if not agg.empty:
                                d_parts.append(agg)
                        if d_parts:
                            laqn_yr = d_parts[0]
                            for dp in d_parts[1:]:
                                laqn_yr = laqn_yr.merge(dp, on="date", how="outer")
        except Exception:
            pass

        # Co-located DEFRA AURN supplementation ONLY for PM2.5, PM10, O3 (never NO2/NOx/NO)
        if aurn_code is not None:
            try:
                ra = requests.get(AURN_RDATA_URL.format(code=aurn_code, year=yr), headers=HDR, timeout=25)
                if ra.status_code == 200 and len(ra.content) >= 200:
                    ca = rdata.conversion.convert(rdata.parser.parse_data(ra.content))
                    if ca:
                        da = next(iter(ca.values()))
                        if isinstance(da, pd.DataFrame) and "date" in da.columns:
                            dt_a = pd.to_datetime(
                                pd.to_numeric(da["date"], errors="coerce"), unit="s", utc=True
                            ).dt.tz_localize(None)
                            ta = pd.DataFrame({"date": dt_a.dt.floor("D")})
                            for src_c, dst_c, hi in [
                                ("PM2.5", "pm25_ug_m3", 300.0),
                                ("PM10", "pm10_ug_m3", 400.0),
                                ("O3", "o3_ug_m3", 400.0),
                            ]:
                                if src_c in da.columns:
                                    v = pd.to_numeric(da[src_c], errors="coerce")
                                    ta[dst_c] = v.where((v >= 0.0) & (v <= hi), np.nan)
                            a_parts: list[pd.DataFrame] = []
                            for pc in ("pm25_ug_m3", "pm10_ug_m3", "o3_ug_m3"):
                                if pc in ta.columns:
                                    agg = ta.groupby("date", as_index=False).agg(v=(pc, "mean"), n=(pc, "count"))
                                    agg = agg[agg["n"] >= 18][["date", "v"]].rename(columns={"v": f"{pc}_aurn"})
                                    if not agg.empty:
                                        a_parts.append(agg)
                            if a_parts:
                                aurn_yr = a_parts[0]
                                for ap in a_parts[1:]:
                                    aurn_yr = aurn_yr.merge(ap, on="date", how="outer")
                                if laqn_yr is None:
                                    laqn_yr = aurn_yr.rename(
                                        columns={f"{pc}_aurn": pc for pc in ("pm25_ug_m3", "pm10_ug_m3", "o3_ug_m3")}
                                    )
                                else:
                                    laqn_yr = laqn_yr.merge(aurn_yr, on="date", how="outer")
                                    for pc in ("pm25_ug_m3", "pm10_ug_m3", "o3_ug_m3"):
                                        ac = f"{pc}_aurn"
                                        if ac in laqn_yr.columns:
                                            if pc not in laqn_yr.columns:
                                                laqn_yr[pc] = laqn_yr[ac]
                                            else:
                                                laqn_yr[pc] = laqn_yr[pc].fillna(laqn_yr[ac])
                                            laqn_yr = laqn_yr.drop(columns=[ac])
            except Exception:
                pass

        if laqn_yr is not None and not laqn_yr.empty:
            for pc in EXTENDED_POLLUTANTS:
                if pc not in laqn_yr.columns:
                    laqn_yr[pc] = np.nan
            yr_frames.append(laqn_yr[["date", *EXTENDED_POLLUTANTS]])

    if not yr_frames:
        return None
    out = pd.concat(yr_frames, ignore_index=True).groupby("date", as_index=False).mean()
    out["station_id"] = f"london_{code}"
    out.to_parquet(cache_p, index=False)
    return out


def ingest_london_extended_2016_2026(
    start_date: str = "2016-01-01",
    end_date: str = "2026-11-30",
    ratified_cutoff: str = "2025-12-31",
    apply_audit_exclusions: bool = True,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Ingest extended 2016-2026 London multi-pollutant + O3/Ox panel with NASA POWER MERRA-2.

    Tags `data_status = "ratified"` for `date <= ratified_cutoff` (full calendar years <= 2025)
    and `"provisional"` for `date > ratified_cutoff` (2026 UTD), enabling strict ratified-only
    vs provisional sensitivity analysis .
    """
    out_path = DATA_PROCESSED_DIR / "london_extended_2016_2026_panel.parquet"
    if out_path.exists() and not force_refresh and apply_audit_exclusions:
        return pd.read_parquet(out_path)

    polys = ensure_london_wave_polygons()
    st_df = load_london_multiwave_stations(polys)
    if apply_audit_exclusions:
        st_df = st_df[~st_df["station_id"].isin(AUDIT_EXCLUDED_STATIONS)].copy().reset_index(drop=True)

    cache_dir = DATA_RAW_DIR / "aq" / "laqn_london_ext_2016_2026"
    cache_dir.mkdir(parents=True, exist_ok=True)
    years = list(range(pd.Timestamp(start_date).year, pd.Timestamp(end_date).year + 1))

    print(
        f"[london_ext] Fetching {years[0]}-{years[-1]} multi-pollutant + O3 RData for {len(st_df)} London sites...",
        flush=True,
    )
    parts: list[pd.DataFrame] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(_fetch_one_laqn_extended, c, years, cache_dir) for c in st_df["raw_station_code"]]
        for f in futs:
            res = f.result()
            if res is not None and not res.empty:
                parts.append(res)

    aq = pd.concat(parts, ignore_index=True)
    aq["date"] = pd.to_datetime(aq["date"])
    aq = aq[(aq["date"] >= pd.Timestamp(start_date)) & (aq["date"] <= pd.Timestamp(end_date))].copy()

    mask_zv2 = (aq["station_id"] == "london_ZV2") & (aq["date"] >= "2024-01-15") & (aq["date"] <= "2024-01-20")
    mask_sk8 = (aq["station_id"] == "london_SK8") & (aq["date"] == "2021-09-08")
    for pc in ("no2_ug_m3", "nox_ug_m3", "no_ug_m3"):
        aq.loc[mask_zv2 | mask_sk8, pc] = np.nan

    aq["no2_ppb"] = aq["no2_ug_m3"] / NO2_PPB_TO_UG_M3
    aq["no_ppb"] = aq["no_ug_m3"] / NO_PPB_TO_UG_M3
    aq["o3_ppb"] = aq["o3_ug_m3"] / O3_PPB_TO_UG_M3
    aq["ox_ppb"] = aq["no2_ppb"] + aq["o3_ppb"]
    nox_v = aq["nox_ug_m3"]
    ratio = np.where((nox_v >= 1.0) & (aq["no2_ug_m3"] >= 0.0), aq["no2_ug_m3"] / nox_v, np.nan)
    aq["no2_nox_ratio"] = np.where((ratio > 0.0) & (ratio <= 1.05), np.clip(ratio, 0.01, 1.0), np.nan)

    aq["is_ratified"] = aq["date"] <= pd.Timestamp(ratified_cutoff)
    aq["data_status"] = np.where(aq["is_ratified"], "ratified", "provisional")

    wdf = fetch_nasa_power_daily("london", lat=51.5005, lon=-0.1112, start_date=start_date, end_date=end_date)
    panel = aq.merge(st_df, on="station_id", how="inner").merge(wdf, on="date", how="inner")
    panel["city"] = "london"
    panel = panel.sort_values(["station_id", "date"]).reset_index(drop=True)

    if apply_audit_exclusions:
        DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        panel.to_parquet(out_path, index=False)
    print(
        f"[london_ext] Built {start_date}..{end_date} panel: {len(panel):,} station-days "
        f"({panel['station_id'].nunique()} sites; ratified={int(panel['is_ratified'].sum()):,}, "
        f"provisional={int((~panel['is_ratified']).sum()):,}).",
        flush=True,
    )
    return panel


def main() -> None:
    pq_path = DATA_PROCESSED_DIR / "london_multiwave_panel.parquet"
    if pq_path.exists():
        panel = pd.read_parquet(pq_path)
        panel["date"] = pd.to_datetime(panel["date"])
        print(f"[london_multiwave] Loaded cached audited panel: {len(panel):,} rows ({panel['station_id'].nunique()} sites).", flush=True)
    else:
        panel, _ = ingest_london_2018_2025(apply_audit_exclusions=True)
    did_df, _, comp_df = run_london_multiwave_analysis(panel, apply_audit_exclusions=True, write_outputs=True)
    run_audit_exclusion_sensitivity(did_df)
    print("\n=== LONDON 3-WAVE COMPLIANCE SATURATION SUMMARY ===")
    cols = [
        "wave",
        "tfl_pre_launch_compliance_pct",
        "tfl_noncompliant_pre_launch_pct",
        "no2_all_did",
        "no2_all_p",
        "no2_all_pct",
        "nox_all_did",
        "nox_all_p",
        "no_all_did",
        "no_all_p",
        "pm25_all_did",
        "pm10_all_did",
    ]
    avail = [c for c in cols if c in comp_df.columns]
    print(comp_df[avail].to_string(index=False))


if __name__ == "__main__":
    main()
