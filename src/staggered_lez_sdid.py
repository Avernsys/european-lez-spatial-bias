"""Multi-Treated Staggered European LEZ / CAZ Expansion & Matrix Completion Pipeline .

Expands the cross-city causal analysis from 3 cities to N_tr >= 14 audited European LEZ / Clean Air Zone
episodes across 5 countries (UK, France, Netherlands, Belgium, Spain):
  - Core 5 benchmark episodes: London W1 (2019-04), London W2 (2021-10), London W3 (2023-08),
    Paris Crit'Air 4 (2021-06), Amsterdam Euro 6+ HGV (2022-01).
  - 8 UK Charging CAZ & Scottish LEZ episodes (DEFRA AURN OGL v3.0 + NASA POWER MERRA-2):
    Bath Class C (2021-03), Birmingham Class D (2021-06), Portsmouth Class B (2021-11),
    Bradford Class C+ (2022-09), Bristol Class D (2022-11), Tyneside Class C (2023-01),
    Sheffield Class C (2023-02), Glasgow All-Vehicle LEZ (2023-06).
  - 6 Continental European LEZ episodes (EEA Parquet CC-BY 4.0 + NASA POWER MERRA-2):
    Madrid Central (2018-11), Antwerp Phase 2 (2020-01), Ghent Launch (2020-01),
    Brussels Euro 4 Diesel (2022-01), Madrid ZBE M-30 (2022-01), Lyon ZFE-m (2022-09).

Estimates:
  1. City-specific regularized log/level SDID (against both pan-European and Western/Northern-EU
     never-treated urban donor pools, plus national UK non-CAZ pool for UK CAZs) with full
     Ferman-Pinto `p_fp_t`/`p_fp_perm`, Stage 1->2 30-day block-bootstrap `p_boot`, fixed CWZ
     conformal `p_cwz`, and Rambachan-Roth HonestDiD breakdown `M_bar*`.
  2. Pooled Staggered Cohort-Aggregated SDID (strictly never-treated donors — zero forbidden
     already-treated comparisons) with multi-treated donor-cohort randomization inference,
     Ferman-Pinto heteroskedasticity rescaling, dynamic event-time ATTs (e = -12..+18 months),
     subgroup heterogeneity (car-banning vs. commercial/HGV-only; ANPR camera vs. manual), and
     pooled HonestDiD `M_bar*`.
  3. Matrix Completion with Nuclear-Norm Regularization (MC-NNM, Athey et al. 2021, JASA) with
     5-fold block cross-validation of `lambda_nuc`, exact donor-cohort placebo inference, and
     pooled HonestDiD `M_bar*`.

Outputs:
  - outputs/tables/staggered_lez_zone_inventory.csv
  - outputs/tables/staggered_lez_zone_estimates.csv    (cross-worker handoff to @fleet-welfare!)
  - outputs/tables/staggered_lez_pooled_results.csv
  - outputs/tables/staggered_lez_event_study.csv
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import rdata
import requests
from scipy import stats

from src.donor_cities_sdid import (
    AURN_RDATA_URL,
    NL_DONOR_CITIES,
    NL_ROTTERDAM_RING_CITIES,
    NL_URBAN_EXCLUDED_CITIES,
    UK_DEFRA_CAP_FLAGGED_CITIES,
    UK_DONOR_CITIES,
    _aggregate_site_type_matched_city_monthly,
    _attach_no2_nox_ratio,
    _build_balanced_matrix,
    _expected_months,
    _weather_normalize_station_monthly,
    ingest_fr_donors,
    ingest_nl_donors,
    ingest_uk_donors,
)
from src.donor_pool_eu import (
    WESTERN_NORTHERN_EU_COUNTRIES,
    _fetch_eea_city_urls,
    classify_eea_site_class,
    ingest_eu_donors,
    ingest_western_northern_eu_extra_donors,
)
from src.fetch_policies import load_zone_polygon
from src.ingest_aq_weather import EEA_PARQUET_API, HDR, _load_eea_metadata
from src.sdid_inference import (
    compute_ferman_pinto_inference,
    compute_honestdid_rm_bounds,
    compute_stage12_block_bootstrap,
    estimate_sdid_point,
    run_sdid_inference,
)
from src.stage1_dml import DEFAULT_WEATHER_COLS, apply_audit_cleaning
from src.station_coords import (
    AQE_META_URL,
    EXTRA_EU_STATIONS_BY_ZONE,
    EXTRA_UK_EXTERIOR_BY_ZONE,
    LMAM_META_URL,
    load_all_station_polygon_tags,
)
from src.weather_power import fetch_nasa_power_daily

warnings.filterwarnings("ignore", category=UserWarning, module="rdata")

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = REPO_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = REPO_ROOT / "data" / "processed"
OUTPUT_TABLES_DIR = REPO_ROOT / "outputs" / "tables"

NO_TO_NO2_MASS_RATIO = 46.0055 / 30.0061
MADRID_M30_CUTOFF = "2023-12-31"
SPATIAL_SCOPES: tuple[str, ...] = ("inside_polygon", "inside_plus_50m_border", "citywide_unclipped")
SENSOR_EXCLUDE_RE = r"(?:sensor|mesh|zephyr|aqmesh|clarity|diffusion|pod|node|indicative)"


# ---------------------------------------------------------------------------
# Audited Expanded European Treated LEZ / CAZ Registry
# ---------------------------------------------------------------------------

UK_CAZ_TREATED_CITIES: dict[str, dict[str, Any]] = {
    "caz_bath": {
        "label": "Bath CAZ (Class C)",
        "country": "GB",
        "codes": ["BHA4"],
        "lat": 51.3811,
        "lon": -2.3590,
        "enforcement_date": "2021-03-15",
        "pre_cutoff": "2021-03-01",
        "win_start": "2019-11-01",
        "win_end": "2023-07-31",
        "target_fleet_scope": "commercial_hgv_lgv_class_C",
        "includes_private_cars": False,
        "enforcement_type": "anpr_camera",
    },
    "caz_birmingham": {
        "label": "Birmingham CAZ (Class D)",
        "country": "GB",
        "codes": ["BIRR", "BMLD", "AGRN"],
        "lat": 52.4862,
        "lon": -1.8904,
        "enforcement_date": "2021-06-01",
        "pre_cutoff": "2021-06-01",
        "win_start": "2020-05-01",
        "win_end": "2024-12-31",
        "target_fleet_scope": "cars_and_vans_class_D",
        "includes_private_cars": True,
        "enforcement_type": "anpr_camera",
    },
    "caz_portsmouth": {
        "label": "Portsmouth CAZ (Class B)",
        "country": "GB",
        "codes": ["POAR", "PMTH"],
        "lat": 50.8198,
        "lon": -1.0880,
        "enforcement_date": "2021-11-29",
        "pre_cutoff": "2021-11-01",
        "win_start": "2019-01-01",
        "win_end": "2024-12-31",
        "target_fleet_scope": "commercial_hgv_bus_class_B",
        "includes_private_cars": False,
        "enforcement_type": "anpr_camera",
    },
    "caz_bradford": {
        "label": "Bradford CAZ (Class C+)",
        "country": "GB",
        "codes": ["BDMA"],
        "lat": 53.7960,
        "lon": -1.7594,
        "enforcement_date": "2022-09-26",
        "pre_cutoff": "2022-09-01",
        "win_start": "2020-07-01",
        "win_end": "2025-09-30",
        "exclude_months": ("2022-03",),
        "target_fleet_scope": "commercial_hgv_lgv_class_C",
        "includes_private_cars": False,
        "enforcement_type": "anpr_camera",
    },
    "caz_bristol": {
        "label": "Bristol CAZ (Class D)",
        "country": "GB",
        "codes": ["BR11", "BRS8"],
        "lat": 51.4545,
        "lon": -2.5879,
        "enforcement_date": "2022-11-28",
        "pre_cutoff": "2022-11-01",
        "win_start": "2020-07-01",
        "win_end": "2025-09-30",
        "target_fleet_scope": "cars_and_vans_class_D",
        "includes_private_cars": True,
        "enforcement_type": "anpr_camera",
    },
    "caz_tyneside": {
        "label": "Tyneside/Newcastle CAZ (Class C)",
        "country": "GB",
        "codes": ["NEWC", "NCA3"],
        "lat": 54.9783,
        "lon": -1.6178,
        "enforcement_date": "2023-01-30",
        "pre_cutoff": "2023-01-01",
        "win_start": "2020-07-01",
        "win_end": "2025-09-30",
        "target_fleet_scope": "commercial_hgv_lgv_class_C",
        "includes_private_cars": False,
        "enforcement_type": "anpr_camera",
    },
    "caz_sheffield": {
        "label": "Sheffield CAZ (Class C)",
        "country": "GB",
        "codes": ["SHDG", "SHBR"],
        "lat": 53.3811,
        "lon": -1.4701,
        "enforcement_date": "2023-02-27",
        "pre_cutoff": "2023-02-01",
        "win_start": "2021-08-01",
        "win_end": "2025-09-30",
        "target_fleet_scope": "commercial_hgv_lgv_class_C",
        "includes_private_cars": False,
        "enforcement_type": "anpr_camera",
    },
    "lez_glasgow": {
        "label": "Glasgow LEZ (Scottish PCN Ban)",
        "country": "GB",
        "codes": ["GHSR", "GLA4", "GLKP"],
        "lat": 55.8642,
        "lon": -4.2518,
        "enforcement_date": "2023-06-01",
        "pre_cutoff": "2023-06-01",
        "win_start": "2020-07-01",
        "win_end": "2025-09-30",
        "target_fleet_scope": "scottish_lez_pcn_ban_all_vehicles",
        "includes_private_cars": True,
        "enforcement_type": "anpr_camera",
    },
}

EU_TREATED_LEZ_CITIES: dict[str, dict[str, Any]] = {
    "lez_brussels": {
        "label": "Brussels LEZ (Euro 4 Diesel 2022)",
        "country": "BE",
        "eea_city": "Bruxelles / Brussel",
        "nat_prefix": None,
        "lat": 50.8503,
        "lon": 4.3517,
        "enforcement_date": "2022-01-01",
        "pre_cutoff": "2022-01-01",
        "win_start": "2019-01-01",
        "win_end": "2024-12-31",
        "target_fleet_scope": "cars_and_vans_lez",
        "includes_private_cars": True,
        "enforcement_type": "anpr_camera",
    },
    "lez_antwerp": {
        "label": "Antwerp LEZ (Phase 2 Euro 4 Diesel 2020)",
        "country": "BE",
        "eea_city": "Antwerpen",
        "nat_prefix": None,
        "lat": 51.2194,
        "lon": 4.4025,
        "enforcement_date": "2020-01-01",
        "pre_cutoff": "2020-01-01",
        "win_start": "2018-01-01",
        "win_end": "2022-12-31",
        "target_fleet_scope": "cars_and_vans_lez",
        "includes_private_cars": True,
        "enforcement_type": "anpr_camera",
    },
    "lez_ghent": {
        "label": "Ghent LEZ (Launch Euro 4 Diesel 2020)",
        "country": "BE",
        "eea_city": "Gent",
        "nat_prefix": None,
        "lat": 51.0543,
        "lon": 3.7174,
        "enforcement_date": "2020-01-01",
        "pre_cutoff": "2020-01-01",
        "win_start": "2018-01-01",
        "win_end": "2022-12-31",
        "target_fleet_scope": "cars_and_vans_lez",
        "includes_private_cars": True,
        "enforcement_type": "anpr_camera",
    },
    "lez_lyon": {
        "label": "Lyon ZFE-m (Crit'Air 5/NC Cars 2022)",
        "country": "FR",
        "eea_city": "Lyon",
        "nat_prefix": None,
        "lat": 45.7640,
        "lon": 4.8357,
        "enforcement_date": "2022-09-01",
        "pre_cutoff": "2022-09-01",
        "win_start": "2020-07-01",
        "win_end": "2024-12-31",
        "target_fleet_scope": "cars_and_vans_zfe",
        "includes_private_cars": True,
        "enforcement_type": "manual_sticker",
    },
    "lez_madrid": {
        "label": "Madrid ZBE (M-30 A-Label Ban 2022–2023)",
        "country": "ES",
        "eea_city": "Madrid",
        "nat_prefix": "28079",  # Strictly Madrid municipality monitors
        "lat": 40.4168,
        "lon": -3.7038,
        "enforcement_date": "2022-01-01",
        "pre_cutoff": "2022-01-01",
        "win_start": "2019-01-01",
        "win_end": MADRID_M30_CUTOFF,  # truncate strictly <= 2023-12-31 (pre-Jan 2024 citywide ZBE)
        "target_fleet_scope": "cars_and_vans_lez",
        "includes_private_cars": True,
        "enforcement_type": "anpr_camera",
    },
}


# ---------------------------------------------------------------------------
# Ingestion: UK CAZ/LEZ (DEFRA AURN OGL v3.0) & EU LEZ (EEA CC-BY 4.0)
# ---------------------------------------------------------------------------


def _fetch_aurn_site_with_o3(code: str, years: list[int], cache_dir: Path) -> pd.DataFrame | None:
    cache_p = cache_dir / f"aurn_caz_daily_{code}_{years[0]}_{years[-1]}.parquet"
    if cache_p.exists():
        return pd.read_parquet(cache_p)

    frames: list[pd.DataFrame] = []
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
            dt = pd.to_datetime(pd.to_numeric(df_h["date"], errors="coerce"), unit="s", utc=True).dt.tz_localize(None)
            tmp = pd.DataFrame({"date": dt.dt.floor("D")})
            for src, dst in [
                ("NO2", "no2_ug_m3"),
                ("NOXasNO2", "nox_ug_m3"),
                ("NO", "no_ug_m3"),
                ("O3", "o3_ug_m3"),
                ("PM2.5", "pm25_ug_m3"),
                ("PM10", "pm10_ug_m3"),
            ]:
                if src in df_h.columns:
                    v = pd.to_numeric(df_h[src], errors="coerce")
                    tmp[dst] = v.where(v >= 0.0, np.nan)
                else:
                    tmp[dst] = np.nan
            d_parts: list[pd.DataFrame] = []
            for pc in ("no2_ug_m3", "nox_ug_m3", "no_ug_m3", "o3_ug_m3", "pm25_ug_m3", "pm10_ug_m3"):
                agg = tmp.groupby("date", as_index=False).agg(v=(pc, "mean"), n=(pc, "count"))
                agg = agg[agg["n"] >= 18][["date", "v"]].rename(columns={"v": pc})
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
    out.to_parquet(cache_p, index=False)
    return out


def ingest_uk_caz_treated(
    start_date: str = "2018-01-01",
    end_date: str = "2025-09-30",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Ingest daily NO2/NOx/NO/O3/PM2.5/PM10 + NASA POWER MERRA-2 for 8 UK CAZ / LEZ cities."""
    cache_p = DATA_RAW_DIR / "aq" / "treated_uk_caz_daily.parquet"
    if cache_p.exists() and not force_refresh:
        return _attach_no2_nox_ratio(pd.read_parquet(cache_p))

    meta_r = requests.get("https://uk-air.defra.gov.uk/openair/R_data/AURN_metadata.RData", headers=HDR, timeout=30)
    meta_df = next(iter(rdata.conversion.convert(rdata.parser.parse_data(meta_r.content)).values()))
    code_type = (
        meta_df.drop_duplicates("site_id")
        .set_index("site_id")["location_type"]
        .astype(str)
        .to_dict()
    )

    years = list(range(pd.Timestamp(start_date).year, pd.Timestamp(end_date).year + 1))
    site_cache = DATA_RAW_DIR / "aq" / "treated_uk_caz_aurn"
    site_cache.mkdir(parents=True, exist_ok=True)
    all_codes = sorted({c for info in UK_CAZ_TREATED_CITIES.values() for c in info["codes"]})

    print(f"[staggered/uk_caz] Fetching DEFRA AURN OGL v3.0 data for {len(all_codes)} sites across {len(UK_CAZ_TREATED_CITIES)} UK CAZ/LEZ cities...", flush=True)
    code_frames: dict[str, pd.DataFrame] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(_fetch_aurn_site_with_o3, c, years, site_cache): c for c in all_codes}
        for f, c in futs.items():
            res = f.result()
            if res is not None and not res.empty:
                code_frames[c] = res

    rows_parts: list[pd.DataFrame] = []
    for city_id, info in UK_CAZ_TREATED_CITIES.items():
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
            df["data_source"] = "defra_aurn_rdata_ogl3_caz"
            df = df.merge(wdf, on="date", how="inner")
            rows_parts.append(df)

    out = _attach_no2_nox_ratio(pd.concat(rows_parts, ignore_index=True))
    out.to_parquet(cache_p, index=False)
    print(
        f"[staggered/uk_caz] Built UK CAZ/LEZ panel: {len(out):,} station-days across "
        f"{out['city'].nunique()} cities ({out['station_id'].nunique()} urban stations).",
        flush=True,
    )
    return out


def ingest_eu_treated_lez(
    start_date: str = "2018-01-01",
    end_date: str = "2024-12-31",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Ingest daily NO2/NO/NOx/O3/PM10/PM2.5 + NASA POWER MERRA-2 for Brussels, Antwerp, Ghent, Lyon, Madrid."""
    cache_p = DATA_RAW_DIR / "aq" / "treated_eu_lez_daily.parquet"
    if cache_p.exists() and not force_refresh:
        return _attach_no2_nox_ratio(pd.read_parquet(cache_p))

    eea_meta = _load_eea_metadata()
    target_countries = sorted({info["country"] for info in EU_TREATED_LEZ_CITIES.values()})
    poll_map = {"NO2": "no2_ug_m3", "NO": "no_ug_m3", "O3": "o3_ug_m3", "PM2.5": "pm25_ug_m3", "PM10": "pm10_ug_m3"}
    code_poll_map = {8: "no2_ug_m3", 38: "no_ug_m3", 7: "o3_ug_m3", 6001: "pm25_ug_m3", 5: "pm10_ug_m3"}

    eea_sub = eea_meta[
        eea_meta["Countrycode"].isin(target_countries)
        & eea_meta["AirPollutant"].isin(list(poll_map.keys()))
    ].copy()

    sp_to_meta: dict[str, tuple[str, str, str, str, str, str]] = {}
    eoi_to_meta: dict[str, tuple[str, str, str, str, str]] = {}
    nat_to_meta: dict[tuple[str, str], tuple[str, str, str, str, str]] = {}

    for _, row in eea_sub.iterrows():
        cc = str(row.get("Countrycode", "")).strip()
        eoi = str(row.get("AirQualityStationEoICode", "")).strip()
        if not eoi or eoi == "nan":
            eoi = str(row.get("AirQualityStation", "")).strip()
        nat = str(row.get("AirQualityStationNatCode", "")).strip()
        pc = poll_map.get(str(row["AirPollutant"]).strip())
        if not pc or not eoi:
            continue
        raw_t = str(row.get("AirQualityStationType", "")).strip().lower()
        raw_a = str(row.get("AirQualityStationArea", "")).strip().lower()
        sc = classify_eea_site_class(raw_t, raw_a)
        sp_raw = str(row["SamplingPoint"]).strip()
        meta_tup = (eoi, nat, pc, sc, raw_t, raw_a)
        sp_to_meta[sp_raw] = meta_tup
        sp_to_meta[sp_raw.split("/")[-1]] = meta_tup

        st_tup = (eoi, nat, sc, raw_t, raw_a)
        if eoi not in eoi_to_meta or sc in ("roadside_kerbside", "urban_background"):
            eoi_to_meta[eoi] = st_tup
        if nat and nat != "nan" and len(nat) >= 4:
            if (cc, nat) not in nat_to_meta or sc in ("roadside_kerbside", "urban_background"):
                nat_to_meta[(cc, nat)] = st_tup

    cc_eoi_keys: dict[str, list[str]] = {}
    for eoi_k in eoi_to_meta:
        cc_eoi_keys.setdefault(eoi_k[:2], []).append(eoi_k)
    cc_nat_keys: dict[str, list[str]] = {}
    for cc_k, nat_k in nat_to_meta:
        cc_nat_keys.setdefault(cc_k, []).append(nat_k)

    def _resolve(sp_str: str, cc: str, pcode: int | None) -> tuple[str, str, str, str, str, str] | None:
        m = sp_to_meta.get(sp_str) or sp_to_meta.get(sp_str.split("/")[-1])
        if m is not None:
            return m
        pc = code_poll_map.get(int(pcode)) if pcode is not None else None
        if pc is None:
            return None
        for ek in cc_eoi_keys.get(cc, ()):
            if ek in sp_str:
                eoi, nat, sc, rt, ra = eoi_to_meta[ek]
                return (eoi, nat, pc, sc, rt, ra)
        for nk in cc_nat_keys.get(cc, ()):
            if nk in sp_str:
                eoi, nat, sc, rt, ra = nat_to_meta[(cc, nk)]
                return (eoi, nat, pc, sc, rt, ra)
        return None

    polls_api = ["NO2", "NO", "O3", "PM10", "PM2.5"]
    city_urls: dict[str, list[str]] = {}
    for cid, info in EU_TREATED_LEZ_CITIES.items():
        urls: list[str] = []
        for ds in (2, 1):
            urls.extend(_fetch_eea_city_urls(info["country"], info["eea_city"], polls_api, dataset=ds))
        if info.get("nat_prefix"):
            pref = str(info["nat_prefix"])
            urls = [u for u in urls if pref in u]
        city_urls[cid] = sorted(set(urls))

    jobs = [(cid, u) for cid, urls in city_urls.items() for u in urls]
    print(f"[staggered/eu_lez] Downloading & aggregating {len(jobs)} EEA Parquet files across {len(city_urls)} continental LEZ cities...", flush=True)

    pq_dir = DATA_RAW_DIR / "aq" / "treated_eu_lez_eea"
    pq_dir.mkdir(parents=True, exist_ok=True)
    dt_s, dt_e = pd.Timestamp(start_date), pd.Timestamp(end_date)

    def _proc(job: tuple[str, str]) -> pd.DataFrame | None:
        cid, url = job
        fname = url.rsplit("/", 1)[-1]
        url_l = url.lower()
        ds_tag = "e1a" if "e1a" in url_l else ("e2a" if "e2a" in url_l else "e")
        lp = pq_dir / f"{cid}_{ds_tag}_{fname}"
        try:
            if not lp.exists() or lp.stat().st_size < 100:
                r = requests.get(url, headers=HDR, timeout=60)
                if r.status_code != 200 or len(r.content) < 100:
                    return None
                lp.write_bytes(r.content)
            df = pd.read_parquet(lp)
            if df.empty:
                return None
            sp_val = str(df["Samplingpoint"].iloc[0]).strip()
            info = EU_TREATED_LEZ_CITIES[cid]
            cc_city = info["country"]
            pval_raw = pd.to_numeric(df["Pollutant"].iloc[0], errors="coerce") if "Pollutant" in df.columns else np.nan
            pval_int = int(pval_raw) if pd.notna(pval_raw) else None
            meta = _resolve(sp_val, cc_city, pval_int) or _resolve(fname.replace(".parquet", ""), cc_city, pval_int)
            if meta is None:
                return None
            eoi, nat, pc, sc, raw_t, raw_a = meta
            if sc not in ("roadside_kerbside", "urban_background"):
                return None
            if info.get("nat_prefix") and not str(nat).startswith(str(info["nat_prefix"])):
                return None
            if "Validity" in df.columns:
                df = df[pd.to_numeric(df["Validity"], errors="coerce") >= 1].copy()
            if df.empty:
                return None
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
                daily = df.groupby("date", as_index=False).agg(val=("Value", "mean"), n=("Value", "count"))
                daily = daily[daily["n"] >= 18][["date", "val"]]
            else:
                daily = df.groupby("date", as_index=False).agg(val=("Value", "mean"))
            if daily.empty:
                return None
            daily["city"] = cid
            daily["raw_station_code"] = eoi
            daily["poll"] = pc
            daily["site_class"] = sc
            daily["priority"] = 1 if ds_tag == "e1a" else 2
            return daily
        except Exception:
            return None

    parts: list[pd.DataFrame] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for res in ex.map(_proc, jobs):
            if res is not None and not res.empty:
                parts.append(res)

    if not parts:
        raise RuntimeError("No continental EU treated LEZ EEA Parquet files were ingested.")

    raw_d = pd.concat(parts, ignore_index=True)
    raw_d = (
        raw_d.sort_values(["city", "raw_station_code", "poll", "date", "priority"])
        .groupby(["city", "raw_station_code", "poll", "date"], as_index=False)
        .agg(val=("val", "first"), site_class=("site_class", "first"))
    )
    st_meta = raw_d[["city", "raw_station_code", "site_class"]].drop_duplicates(["city", "raw_station_code"])
    piv = raw_d.pivot_table(index=["city", "raw_station_code", "date"], columns="poll", values="val", aggfunc="mean").reset_index()
    for pc in ("no2_ug_m3", "no_ug_m3", "o3_ug_m3", "pm25_ug_m3", "pm10_ug_m3"):
        if pc not in piv.columns:
            piv[pc] = np.nan
    piv["nox_ug_m3"] = piv["no2_ug_m3"] + NO_TO_NO2_MASS_RATIO * piv["no_ug_m3"]
    piv = piv.merge(st_meta, on=["city", "raw_station_code"], how="left")

    rows_parts: list[pd.DataFrame] = []
    for cid in sorted(piv["city"].unique()):
        info = EU_TREATED_LEZ_CITIES[cid]
        wdf = fetch_nasa_power_daily(cid, info["lat"], info["lon"], start_date, end_date)
        sub = piv[piv["city"] == cid].copy()
        sub["city_label"] = info["label"]
        sub["country"] = info["country"]
        sub["station_id"] = cid + "_" + sub["raw_station_code"].astype(str)
        sub["data_source"] = "eea_parquet_e1a_e2a_treated_lez"
        sub = sub.merge(wdf, on="date", how="inner")
        rows_parts.append(sub)

    out = _attach_no2_nox_ratio(pd.concat(rows_parts, ignore_index=True))
    out.to_parquet(cache_p, index=False)
    print(
        f"[staggered/eu_lez] Built continental EU LEZ panel: {len(out):,} station-days across "
        f"{out['city'].nunique()} cities ({out['station_id'].nunique()} urban stations).",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# Wave 1B : Extra Inside/Ring Station Ingestion & UK Non-AURN Audit
# ---------------------------------------------------------------------------


def _fetch_eea_urls_for_eois(
    country: str,
    target_eois: Sequence[str],
    eea_meta: pd.DataFrame,
    polls_api: Sequence[str] = ("NO2", "NO"),
) -> list[str]:
    """Fetch EEA E1a/E2a Parquet URLs matching specific EOI station codes without broad city scrapes."""
    sub = eea_meta[
        (eea_meta["Countrycode"] == country)
        & (eea_meta["AirQualityStationEoICode"].isin(set(target_eois)))
        & (eea_meta["AirPollutant"].isin(set(polls_api)))
    ]
    sp_ids = {str(s).strip().split("/")[-1] for s in sub["SamplingPoint"].dropna().unique()}
    eoi_set = {str(e).strip() for e in target_eois if str(e).strip()}
    if not sp_ids and not eoi_set:
        return []

    matched_urls: list[str] = []
    for ds in (2, 1):
        payload = {
            "countries": [country],
            "cities": [],
            "pollutants": list(polls_api),
            "dataset": ds,
            "dateTimeStart": "2018-01-01T00:00:00Z",
            "dateTimeEnd": "2025-12-31T23:59:59Z",
            "aggregationType": "hour",
        }
        try:
            r = requests.post(EEA_PARQUET_API, json=payload, headers=HDR, timeout=90)
            if r.status_code != 200:
                continue
            lines = [ln.strip() for ln in r.text.splitlines() if ln.strip().startswith("http")]
            for u in lines:
                stem = u.rsplit("/", 1)[-1].replace(".parquet", "")
                if (
                    stem in sp_ids
                    or any(sp in u for sp in sp_ids)
                    or any(eoi in u for eoi in eoi_set)
                ):
                    matched_urls.append(u)
        except Exception:
            continue
    return sorted(set(matched_urls))


def ingest_extra_treated_and_ring_v2(
    start_date: str = "2018-01-01",
    end_date_eu: str = "2024-12-31",
    end_date_uk: str = "2025-09-30",
    force_refresh: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Ingest Wave 1B added Lyon inside sites + UK/FR/BE 2-15 km local ring controls into private v2 parquets.

    Never modifies legacy hardlinked raw parquets (`treated_uk_caz_daily.parquet`, `treated_eu_lez_daily.parquet`).
    Returns `(lyon_extra_inside_df, eu_ring_df, uk_ring_df)`.
    """
    lyon_p = DATA_RAW_DIR / "aq" / "treated_lyon_extra_inside_v2.parquet"
    eu_ring_p = DATA_RAW_DIR / "aq" / "local_ring_controls_eu_v2.parquet"
    uk_ring_p = DATA_RAW_DIR / "aq" / "local_ring_controls_uk_v2.parquet"

    # 1. UK exterior 2-15 km AURN sites (WBKP, BOLD, GGWR, SUNR; SHBR already in treated_uk_caz_daily)
    if uk_ring_p.exists() and not force_refresh:
        uk_ring_df = _attach_no2_nox_ratio(pd.read_parquet(uk_ring_p))
    else:
        aurn_local = DATA_RAW_DIR / "aq" / "aurn_metadata.RData"
        if aurn_local.exists():
            meta_df = next(iter(rdata.conversion.convert(rdata.parser.parse_data(aurn_local.read_bytes())).values()))
        else:
            meta_r = requests.get("https://uk-air.defra.gov.uk/openair/R_data/AURN_metadata.RData", headers=HDR, timeout=30)
            meta_df = next(iter(rdata.conversion.convert(rdata.parser.parse_data(meta_r.content)).values()))
        code_type = meta_df.drop_duplicates("site_id").set_index("site_id")["location_type"].astype(str).to_dict()
        years = list(range(pd.Timestamp(start_date).year, pd.Timestamp(end_date_uk).year + 1))
        site_cache = DATA_RAW_DIR / "aq" / "local_ring_uk_aurn_v2"
        site_cache.mkdir(parents=True, exist_ok=True)
        uk_extra_map = {
            "caz_birmingham": ["WBKP", "BOLD"],
            "lez_glasgow": ["GGWR"],
            "caz_tyneside": ["SUNR"],
        }
        all_codes = sorted({c for cs in uk_extra_map.values() for c in cs})
        code_frames: dict[str, pd.DataFrame] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            futs = {ex.submit(_fetch_aurn_site_with_o3, c, years, site_cache): c for c in all_codes}
            for f, c in futs.items():
                res = f.result()
                if res is not None and not res.empty:
                    code_frames[c] = res
        parts_uk: list[pd.DataFrame] = []
        for zid, codes in uk_extra_map.items():
            info = UK_CAZ_TREATED_CITIES[zid]
            wdf = fetch_nasa_power_daily(zid, info["lat"], info["lon"], start_date, end_date_uk)
            for c in codes:
                if c not in code_frames:
                    continue
                df = code_frames[c].copy()
                df["date"] = pd.to_datetime(df["date"])
                df = df[(df["date"] >= start_date) & (df["date"] <= end_date_uk)].copy()
                df["city"] = zid
                df["city_label"] = info["label"]
                df["country"] = "GB"
                df["station_id"] = f"{zid}_{c}"
                rt = code_type.get(c, "Urban Background").lower()
                df["site_class"] = (
                    "industrial" if "industr" in rt
                    else ("rural_background" if "rural" in rt
                          else ("roadside_kerbside" if "traffic" in rt else "urban_background"))
                )
                df["data_source"] = "defra_aurn_rdata_ogl3_ring_v2"
                df = df.merge(wdf, on="date", how="inner")
                parts_uk.append(df)
        uk_ring_df = _attach_no2_nox_ratio(pd.concat(parts_uk, ignore_index=True)) if parts_uk else pd.DataFrame()
        if not uk_ring_df.empty:
            uk_ring_df.to_parquet(uk_ring_p, index=False)

    # 2. EU added Lyon inside (FR20070, FR20069) + FR/BE ring controls
    if lyon_p.exists() and eu_ring_p.exists() and not force_refresh:
        lyon_extra_df = _attach_no2_nox_ratio(pd.read_parquet(lyon_p))
        eu_ring_df = _attach_no2_nox_ratio(pd.read_parquet(eu_ring_p))
    else:
        eea_meta = _load_eea_metadata()
        poll_map = {"NO2": "no2_ug_m3", "NO": "no_ug_m3", "O3": "o3_ug_m3", "PM2.5": "pm25_ug_m3", "PM10": "pm10_ug_m3"}
        code_poll_map = {8: "no2_ug_m3", 38: "no_ug_m3", 7: "o3_ug_m3", 6001: "pm25_ug_m3", 5: "pm10_ug_m3"}
        sp_meta: dict[str, tuple[str, str, str]] = {}
        eoi_sc: dict[str, str] = {}
        for _, r in eea_meta[eea_meta["Countrycode"].isin(["FR", "BE"]) & eea_meta["AirPollutant"].isin(list(poll_map))].iterrows():
            eoi = str(r.get("AirQualityStationEoICode", "")).strip()
            pc = poll_map.get(str(r["AirPollutant"]).strip())
            if not eoi or not pc:
                continue
            sc = classify_eea_site_class(
                str(r.get("AirQualityStationType", "")).lower(),
                str(r.get("AirQualityStationArea", "")).lower(),
            )
            sp = str(r["SamplingPoint"]).strip()
            sp_meta[sp] = (eoi, pc, sc)
            sp_meta[sp.split("/")[-1]] = (eoi, pc, sc)
            if eoi not in eoi_sc or sc in ("roadside_kerbside", "urban_background"):
                eoi_sc[eoi] = sc

        eoi_to_zone_role: dict[str, tuple[str, str, str]] = {}
        for zid, spec in EXTRA_EU_STATIONS_BY_ZONE.items():
            cc = EU_TREATED_LEZ_CITIES[zid]["country"]
            for code in spec.get("inside_added", []):
                eoi_to_zone_role[code] = (zid, cc, "inside")
            for code in spec.get("ring_added", []):
                eoi_to_zone_role[code] = (zid, cc, "ring")

        # Supplement site_class from LCSQA XML for newer French stations (e.g., FR20069, FR20070) absent from legacy eea_metadata.csv
        try:
            from src.station_coords import load_fr_station_coords
            fr_sc_df = load_fr_station_coords()
            for _, fr_r in fr_sc_df.iterrows():
                eoi_sc.setdefault(str(fr_r["raw_station_code"]).strip(), str(fr_r["site_class"]).strip())
        except Exception:
            pass

        jobs: list[tuple[str, str]] = []
        for cc in ("FR", "BE"):
            cc_eois = [k for k, v in eoi_to_zone_role.items() if v[1] == cc]
            urls = _fetch_eea_urls_for_eois(cc, cc_eois, eea_meta, polls_api=("NO2", "NO"))
            jobs.extend((cc, u) for u in urls)

        pq_dir = DATA_RAW_DIR / "aq" / "extra_eu_ring_eea_v2"
        pq_dir.mkdir(parents=True, exist_ok=True)
        dt_s, dt_e = pd.Timestamp(start_date), pd.Timestamp(end_date_eu)

        def _proc_extra(job: tuple[str, str]) -> pd.DataFrame | None:
            cc, url = job
            fname = url.rsplit("/", 1)[-1]
            ds_tag = "e1a" if "e1a" in url.lower() else "e2a"
            lp = pq_dir / f"{cc}_{ds_tag}_{fname}"
            try:
                if not lp.exists() or lp.stat().st_size < 100:
                    r = requests.get(url, headers=HDR, timeout=60)
                    if r.status_code != 200 or len(r.content) < 100:
                        return None
                    lp.write_bytes(r.content)
                df = pd.read_parquet(lp)
                if df.empty:
                    return None
                sp_val = str(df["Samplingpoint"].iloc[0]).strip()
                m = sp_meta.get(sp_val) or sp_meta.get(sp_val.split("/")[-1]) or sp_meta.get(fname.replace(".parquet", ""))
                if m is None:
                    # Fallback for newer stations (e.g., FR20069/FR20070) whose SamplingPoint matches EOI directly
                    matched_eoi = next((e for e in eoi_to_zone_role if e in sp_val or e in fname), None)
                    pval_raw = pd.to_numeric(df["Pollutant"].iloc[0], errors="coerce") if "Pollutant" in df.columns else np.nan
                    pc_fb = code_poll_map.get(int(pval_raw)) if pd.notna(pval_raw) else None
                    if matched_eoi is None or pc_fb is None:
                        return None
                    m = (matched_eoi, pc_fb, eoi_sc.get(matched_eoi, "urban_background"))
                eoi, pc, sc = m
                if eoi not in eoi_to_zone_role:
                    return None
                zid, _, role = eoi_to_zone_role[eoi]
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
                    daily = df.groupby("date", as_index=False).agg(val=("Value", "mean"), n=("Value", "count"))
                    daily = daily[daily["n"] >= 18][["date", "val"]]
                else:
                    daily = df.groupby("date", as_index=False).agg(val=("Value", "mean"))
                if daily.empty:
                    return None
                daily["city"] = zid
                daily["raw_station_code"] = eoi
                daily["poll"] = pc
                daily["site_class"] = sc if sc in ("roadside_kerbside", "urban_background") else "urban_background"
                daily["role"] = role
                daily["priority"] = 1 if ds_tag == "e1a" else 2
                return daily
            except Exception:
                return None

        parts_eu: list[pd.DataFrame] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
            for res in ex.map(_proc_extra, jobs):
                if res is not None and not res.empty:
                    parts_eu.append(res)

        if parts_eu:
            raw_d = pd.concat(parts_eu, ignore_index=True)
            raw_d = (
                raw_d.sort_values(["city", "raw_station_code", "poll", "date", "priority"])
                .groupby(["city", "raw_station_code", "poll", "date"], as_index=False)
                .agg(val=("val", "first"), site_class=("site_class", "first"), role=("role", "first"))
            )
            st_m = raw_d[["city", "raw_station_code", "site_class", "role"]].drop_duplicates(["city", "raw_station_code"])
            piv = raw_d.pivot_table(index=["city", "raw_station_code", "date"], columns="poll", values="val", aggfunc="mean").reset_index()
            for pc in ("no2_ug_m3", "no_ug_m3", "o3_ug_m3", "pm25_ug_m3", "pm10_ug_m3"):
                if pc not in piv.columns:
                    piv[pc] = np.nan
            piv["nox_ug_m3"] = piv["no2_ug_m3"] + NO_TO_NO2_MASS_RATIO * piv["no_ug_m3"]
            piv = piv.merge(st_m, on=["city", "raw_station_code"], how="left")
            w_parts: list[pd.DataFrame] = []
            for zid in sorted(piv["city"].unique()):
                info = EU_TREATED_LEZ_CITIES[zid]
                wdf = fetch_nasa_power_daily(zid, info["lat"], info["lon"], start_date, end_date_eu)
                sub = piv[piv["city"] == zid].copy()
                sub["city_label"] = info["label"]
                sub["country"] = info["country"]
                sub["station_id"] = zid + "_" + sub["raw_station_code"].astype(str)
                sub["data_source"] = "eea_parquet_e1a_e2a_extra_v2"
                sub = sub.merge(wdf, on="date", how="inner")
                w_parts.append(sub)
            all_extra = _attach_no2_nox_ratio(pd.concat(w_parts, ignore_index=True))
            lyon_extra_df = all_extra[all_extra["role"] == "inside"].drop(columns=["role"]).reset_index(drop=True)
            eu_ring_df = all_extra[all_extra["role"] == "ring"].drop(columns=["role"]).reset_index(drop=True)
            lyon_extra_df.to_parquet(lyon_p, index=False)
            eu_ring_df.to_parquet(eu_ring_p, index=False)
        else:
            lyon_extra_df = pd.DataFrame()
            eu_ring_df = pd.DataFrame()

    print(
        f"[staggered/extra_v2] Loaded added Lyon inside ({len(lyon_extra_df):,} rows), "
        f"EU ring ({len(eu_ring_df):,} rows), UK ring ({len(uk_ring_df):,} rows).",
        flush=True,
    )
    return lyon_extra_df, eu_ring_df, uk_ring_df


def audit_uk_non_aurn_caz_monitors() -> pd.DataFrame:
    """Audit UK non-AURN local-authority continuous chemiluminescence NO2 monitors (AQE/LMAM/SAQN).

    Applies strict `~is_sensor` exclusion (zero low-cost/indicative sensor pods or diffusion tubes),
    computes exact signed metric distances (EPSG:27700) to all 8 UK CAZ/LEZ polygons, deduplicates
    against DEFRA AURN (>250 m), and keeps results strictly separate from baseline AURN regressions.
    """
    import geopandas as gpd
    from shapely.geometry import Point
    from shapely.ops import unary_union

    cache_dir = DATA_RAW_DIR / "aq" / "station_meta_v2"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Load AURN coordinates for 250 m deduplication
    aurn_p = DATA_RAW_DIR / "aq" / "aurn_metadata.RData"
    aurn_df = next(iter(rdata.conversion.convert(rdata.parser.parse_data(aurn_p.read_bytes())).values()))
    aurn_pts = gpd.GeoDataFrame(
        aurn_df.drop_duplicates("site_id")[["site_id", "latitude", "longitude"]].dropna(),
        geometry=[
            Point(float(lon), float(lat))
            for lon, lat in zip(
                aurn_df.drop_duplicates("site_id")["longitude"],
                aurn_df.drop_duplicates("site_id")["latitude"],
            )
        ],
        crs="EPSG:4326",
    ).to_crs(epsg=27700)
    aurn_union = unary_union(aurn_pts.geometry)

    net_frames: list[pd.DataFrame] = []
    for net_name, url, fn in [
        ("AirQualityEngland", AQE_META_URL, "AQE_metadata.RData"),
        ("DEFRA_LMAM", LMAM_META_URL, "LMAM_metadata.RData"),
    ]:
        p = cache_dir / fn
        if not p.exists() or p.stat().st_size < 1000:
            r = requests.get(url, headers=HDR, timeout=45)
            r.raise_for_status()
            p.write_bytes(r.content)
        df = next(iter(rdata.conversion.convert(rdata.parser.parse_data(p.read_bytes())).values())).copy()
        df["network"] = net_name
        net_frames.append(df)

    # SAQN retry / API status row (SAQN_metadata.RData returned HTTP 500; record cleanly without failing)
    saqn_status_rows: list[dict[str, Any]] = []
    saqn_ok = False
    for saqn_url in (
        "https://www.scottishairquality.scot/openair/R_data/SAQN_metadata.RData",
        "https://api.scottishairquality.scot/api/v1/no2/dataByYearLa",
    ):
        try:
            r = requests.get(saqn_url, headers=HDR, timeout=15)
            if r.status_code == 200 and saqn_url.endswith(".RData") and not r.content[:20].startswith(b"<!DOCTYPE"):
                df_s = next(iter(rdata.conversion.convert(rdata.parser.parse_data(r.content)).values())).copy()
                df_s["network"] = "SAQN"
                net_frames.append(df_s)
                saqn_ok = True
                break
        except Exception:
            continue
    if not saqn_ok:
        saqn_status_rows.append(
            {
                "zone_id": "lez_glasgow",
                "network": "SAQN",
                "site_id": "SAQN_ENDPOINT_STATUS",
                "site_name": "SAQN openair RData unavailable (HTTP 500; baseline Glasgow AURN GHSR/GLA4/GLKP intact)",
                "location_type": "audit_note",
                "is_sensor_excluded": False,
                "latitude": float("nan"),
                "longitude": float("nan"),
                "signed_dist_m": float("nan"),
                "inside_polygon": False,
                "min_dist_to_aurn_m": float("nan"),
                "distinct_from_aurn_gt250m": False,
                "start_date": "",
                "end_date": "",
                "kept_separate_from_baseline_aurn": True,
            }
        )

    comb = pd.concat(net_frames, ignore_index=True)
    # Filter to NO2 continuous analyzers & strictly exclude low-cost sensors (`~is_sensor`)
    comb = comb[comb["parameter"].astype(str).str.upper() == "NO2"].copy()
    name_and_type = comb["site_name"].astype(str) + " " + comb["location_type"].astype(str)
    comb["is_sensor_excluded"] = name_and_type.str.contains(SENSOR_EXCLUDE_RE, case=False, regex=True, na=False)
    comb = comb[~comb["is_sensor_excluded"]].copy()
    comb["latitude"] = pd.to_numeric(comb["latitude"], errors="coerce")
    comb["longitude"] = pd.to_numeric(comb["longitude"], errors="coerce")
    comb = comb.dropna(subset=["latitude", "longitude"]).drop_duplicates(subset=["network", "site_id"]).reset_index(drop=True)

    pts_all = gpd.GeoDataFrame(
        comb,
        geometry=[Point(float(lon), float(lat)) for lon, lat in zip(comb["longitude"], comb["latitude"])],
        crs="EPSG:4326",
    ).to_crs(epsg=27700)

    audit_rows: list[dict[str, Any]] = []
    for zid in UK_CAZ_TREATED_CITIES:
        poly_gdf, epsg = load_zone_polygon(zid)
        poly_m = unary_union(poly_gdf.to_crs(epsg=epsg).geometry)
        b_m = poly_m.boundary
        dists = pts_all.geometry.distance(b_m)
        inside_mask = pts_all.geometry.apply(poly_m.covers)
        signed_m = np.where(inside_mask, -dists, dists)
        near_idx = np.where(signed_m <= 5000.0)[0]
        for idx in near_idx:
            r = pts_all.iloc[idx]
            d_aurn = float(r.geometry.distance(aurn_union))
            audit_rows.append(
                {
                    "zone_id": zid,
                    "network": str(r["network"]),
                    "site_id": str(r["site_id"]),
                    "site_name": str(r["site_name"]),
                    "location_type": str(r["location_type"]),
                    "is_sensor_excluded": False,
                    "latitude": round(float(r["latitude"]), 6),
                    "longitude": round(float(r["longitude"]), 6),
                    "signed_dist_m": round(float(signed_m[idx]), 2),
                    "inside_polygon": bool(inside_mask.iloc[idx]),
                    "min_dist_to_aurn_m": round(d_aurn, 1),
                    "distinct_from_aurn_gt250m": bool(d_aurn > 250.0),
                    "start_date": str(r.get("start_date", ""))[:10],
                    "end_date": str(r.get("end_date", ""))[:10],
                    "kept_separate_from_baseline_aurn": True,
                }
            )

    audit_rows.extend(saqn_status_rows)
    out_df = pd.DataFrame(audit_rows).sort_values(["zone_id", "signed_dist_m", "network", "site_id"]).reset_index(drop=True)
    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUTPUT_TABLES_DIR / "staggered_lez_non_aurn_audit.csv"
    out_df.to_csv(out_csv, index=False)
    print(
        f"[staggered/non_aurn] Saved {out_csv.name}: {len(out_df)} continuous chemiluminescence rows "
        f"(inside_polygon={int(out_df['inside_polygon'].sum())}, distinct>250m={int((out_df['inside_polygon'] & out_df['distinct_from_aurn_gt250m']).sum())}).",
        flush=True,
    )
    return out_df


def build_polygon_clip_audit_table(
    episodes_unclipped: list[dict[str, Any]],
    tags_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build `outputs/tables/staggered_lez_polygon_clip_audit.csv` documenting exact station counts & site-type shifts."""
    rows: list[dict[str, Any]] = []
    for ep in episodes_unclipped:
        zid = str(ep["zone_id"])
        tag_zid = "paris_a86_full" if zid == "paris_critair4_2021" else zid
        tz = tags_df[tags_df["zone_id"] == tag_zid].copy()
        df_u = ep["df"].copy()
        if "raw_station_code" not in df_u.columns:
            df_u["raw_station_code"] = df_u["station_id"].astype(str).str.split("_").str[-1]
        u_codes = set(df_u["raw_station_code"].astype(str).unique())
        tz_u = tz[tz["raw_station_code"].astype(str).isin(u_codes)].copy()
        if tz_u.empty:
            tz_u = tz.copy()

        n_tot = int(len(tz_u))
        in_df = tz_u[tz_u["signed_dist_m"] <= 0.0]
        b50_df = tz_u[tz_u["signed_dist_m"] <= 50.0]
        n_in = int(len(in_df))
        n_50 = int(len(b50_df))
        n_rd_u = int((tz_u["site_class"] == "roadside_kerbside").sum())
        n_bg_u = int((tz_u["site_class"] == "urban_background").sum())
        n_rd_in = int((in_df["site_class"] == "roadside_kerbside").sum())
        n_bg_in = int((in_df["site_class"] == "urban_background").sum())

        note_parts = []
        if n_in == 0:
            note_parts.append("ZERO_INSIDE_FLAG: 0 AURN stations inside statutory polygon (nearest straddles boundary within 50m)")
        elif n_rd_u > n_rd_in:
            note_parts.append(f"Roadside count shifts {n_rd_u}->{n_rd_in} under strict inside_polygon clipping")
        if n_50 > n_in:
            straddlers = sorted(tz_u[(tz_u["signed_dist_m"] > 0.0) & (tz_u["signed_dist_m"] <= 50.0)]["raw_station_code"].astype(str).tolist())
            note_parts.append(f"50m perimeter straddlers recovered in inside_plus_50m_border: {','.join(straddlers)}")
        if not note_parts:
            note_parts.append("Clean inside-polygon containment")

        rows.append(
            {
                "zone_id": zid,
                "city_label": ep["city_label"],
                "country": ep["country"],
                "is_core_paper1": bool(ep["is_core_paper1"]),
                "polygon_license_class": str(tz_u["polygon_license_class"].iloc[0]) if not tz_u.empty else "open_gov",
                "n_total": n_tot,
                "n_inside": n_in,
                "n_inside_plus_50m": n_50,
                "n_perimeter_0_5km": int(((tz_u["signed_dist_m"] > 0.0) & (tz_u["signed_dist_m"] <= 5000.0)).sum()),
                "n_outer_5_15km": int(((tz_u["signed_dist_m"] > 5000.0) & (tz_u["signed_dist_m"] <= 15000.0)).sum()),
                "n_ring_0_2km": int((tz_u["ring_band"] == "0_2km").sum()),
                "n_ring_2_4km": int((tz_u["ring_band"] == "2_4km").sum()),
                "n_ring_4_15km": int((tz_u["ring_band"] == "4_15km").sum()),
                "n_roadside_unclipped": n_rd_u,
                "n_roadside_inside": n_rd_in,
                "n_background_unclipped": n_bg_u,
                "n_background_inside": n_bg_in,
                "zero_inside_flag": bool(n_in == 0),
                "min_signed_dist_m": round(float(tz_u["signed_dist_m"].min()), 2) if not tz_u.empty else float("nan"),
                "median_signed_dist_m": round(float(tz_u["signed_dist_m"].median()), 2) if not tz_u.empty else float("nan"),
                "max_signed_dist_m": round(float(tz_u["signed_dist_m"].max()), 2) if not tz_u.empty else float("nan"),
                "composition_shift_note": "; ".join(note_parts),
            }
        )
    out_df = pd.DataFrame(rows)
    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUTPUT_TABLES_DIR / "staggered_lez_polygon_clip_audit.csv", index=False)
    return out_df


def filter_episode_df_by_spatial_scope(
    df: pd.DataFrame,
    zone_id: str,
    spatial_scope: str,
    tags_df: pd.DataFrame,
    is_core_paper1: bool = False,
) -> pd.DataFrame:
    """Filter a treated episode DataFrame strictly according to `spatial_scope`."""
    assert spatial_scope in SPATIAL_SCOPES, f"Invalid spatial_scope: {spatial_scope!r}"
    if is_core_paper1 or spatial_scope == "citywide_unclipped":
        return df.copy()
    tz = tags_df[tags_df["zone_id"] == zone_id]
    if tz.empty:
        return df.copy()
    max_dist_m = 0.0 if spatial_scope == "inside_polygon" else 50.0
    keep_codes = set(tz.loc[tz["signed_dist_m"] <= max_dist_m, "raw_station_code"].astype(str))
    out = df.copy()
    if "raw_station_code" not in out.columns:
        out["raw_station_code"] = out["station_id"].astype(str).str.split("_").str[-1]
    return out[out["raw_station_code"].astype(str).isin(keep_codes)].copy()


# ---------------------------------------------------------------------------
# Matrix Completion with Nuclear-Norm Regularization (Athey et al., 2021, JASA)
# ---------------------------------------------------------------------------


def _fit_mc_nnm_fixed_lambda(
    Y: np.ndarray,
    obs_mask: np.ndarray,
    lam_nuc: float,
    max_iter: int = 120,
    tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve min_{a, g, L} 0.5 * ||P_Omega(Y - a 1^T - 1 g^T - L)||_F^2 + lam_nuc ||L||_* via Soft-Impute."""
    N, T = Y.shape
    obs = obs_mask.astype(bool)
    mu_obs = float(np.mean(Y[obs]))
    Y_fill = np.where(obs, Y, mu_obs)

    # Initialize additive unit + time fixed effects
    alpha = Y_fill.mean(axis=1)
    gamma = (Y_fill - alpha[:, None]).mean(axis=0)
    L = np.zeros((N, T), dtype=float)

    for _ in range(max_iter):
        pred_old = alpha[:, None] + gamma[None, :] + L
        # Impute missing/treated entries with current counterfactual prediction
        Z = np.where(obs, Y, pred_old)
        # Update two-way fixed effects on (Z - L)
        R_fe = Z - L
        alpha = R_fe.mean(axis=1)
        gamma = (R_fe - alpha[:, None]).mean(axis=0)
        # Soft-threshold SVD of residual matrix (Z - alpha - gamma)
        R_svd = Z - alpha[:, None] - gamma[None, :]
        U, s, Vt = np.linalg.svd(R_svd, full_matrices=False)
        s_thresh = np.maximum(s - lam_nuc, 0.0)
        L_new = (U * s_thresh[None, :]) @ Vt
        pred_new = alpha[:, None] + gamma[None, :] + L_new
        diff = float(np.linalg.norm(pred_new - pred_old) / max(np.linalg.norm(pred_old), 1e-8))
        L = L_new
        if diff < tol:
            break

    Y0_hat = alpha[:, None] + gamma[None, :] + L
    return Y0_hat, alpha, gamma, L


@dataclass
class MatrixCompletionResult:
    tau_pooled: float
    tau_per_unit: np.ndarray
    pre_rmspe_per_unit: np.ndarray
    lambda_cv: float
    effective_rank: int
    se_placebo: float
    p_value_t: float
    p_value_perm: float
    se_fp: float
    p_fp_t: float
    p_fp_perm: float
    honestdid_mbar_breakdown: float
    event_time_df: pd.DataFrame
    Y0_hat: np.ndarray
    se_placebo_strat: float = float("nan")
    p_value_t_strat: float = float("nan")
    p_value_perm_strat: float = float("nan")
    se_fp_strat: float = float("nan")
    p_fp_t_strat: float = float("nan")
    p_fp_perm_strat: float = float("nan")
    ci_low_fp_strat: float = float("nan")
    ci_high_fp_strat: float = float("nan")
    ci_low_fp_perm_strat: float = float("nan")
    ci_high_fp_perm_strat: float = float("nan")
    mean_placebo_strat: float = float("nan")
    stratification_scheme: str = "unstratified"
    df_t_donors: int = 1
    spectral_effective_rank: float = 0.0
    unstrat_inference_method: str = "simultaneous_holdout_perm"
    strat_inference_method: str = "unstratified"
    inference_method: str = "simultaneous_holdout_perm"
    n_valid_perm_draws: int = 0
    n_target_perm_draws: int = 0



def _draw_country_stratified_cohort(
    rng: np.random.Generator,
    treated_countries: Sequence[str],
    donor_countries: Sequence[str],
    allow_within_stratum_replacement: bool = True,
) -> list[int]:
    """Draw one donor-cohort index list matching the treated country composition.

    For each country stratum c with k treated zones and m never-treated donors:
      - If m >= k + 2: draw k distinct donors from country c without replacement.
      - Else if m >= 1 and allow_within_stratum_replacement: draw k donors from country c
        with replacement (prevents zero-variance collapse when m <= k, e.g. 5 GB donors for 5-6 UK zones).
      - Else if m >= 1 (distinct-unit constraint, e.g. MC-NNM mask): draw min(k, m) distinct donors from
        country c and fill remaining slots from unused continental/other donors.
      - If m == 0 (e.g. ES has 0 never-treated donors): draw from unused non-GB continental donors.
    """
    n_tr = len(treated_countries)
    by_c: dict[str, list[int]] = {}
    for j, c in enumerate(donor_countries):
        by_c.setdefault(str(c), []).append(j)
    non_gb_all = [j for j, c in enumerate(donor_countries) if str(c) != "GB"]
    all_idx = list(range(len(donor_countries)))

    slots_by_c: dict[str, list[int]] = {}
    for s_i, c in enumerate(treated_countries):
        slots_by_c.setdefault(str(c), []).append(s_i)

    chosen: list[int] = [-1] * n_tr
    used_distinct: set[int] = set()

    # Pass 1: countries with donors present
    overflow_slots: list[int] = []
    for c, s_list in slots_by_c.items():
        pool_c = [j for j in by_c.get(c, []) if (allow_within_stratum_replacement or j not in used_distinct)]
        k = len(s_list)
        m = len(pool_c)
        if m == 0:
            overflow_slots.extend(s_list)
            continue
        if m >= k + 2:
            picks = [int(x) for x in rng.choice(pool_c, size=k, replace=False)]
            for s_i, u in zip(s_list, picks):
                chosen[s_i] = u
                used_distinct.add(u)
        elif allow_within_stratum_replacement:
            picks = [int(x) for x in rng.choice(pool_c, size=k, replace=True)]
            for s_i, u in zip(s_list, picks):
                chosen[s_i] = u
                used_distinct.add(u)
        else:
            take = min(k, m)
            picks = [int(x) for x in rng.choice(pool_c, size=take, replace=False)]
            for s_i, u in zip(s_list[:take], picks):
                chosen[s_i] = u
                used_distinct.add(u)
            overflow_slots.extend(s_list[take:])

    # Pass 2: fill zero-donor / overflow slots from unused continental (non-GB) donors, then any unused donor
    for s_i in overflow_slots:
        avail_cont = [j for j in non_gb_all if j not in used_distinct]
        avail_any = [j for j in all_idx if j not in used_distinct]
        if avail_cont:
            u = int(rng.choice(avail_cont))
        elif avail_any:
            u = int(rng.choice(avail_any))
        elif non_gb_all:
            u = int(rng.choice(non_gb_all))
        else:
            u = int(rng.choice(all_idx))
        chosen[s_i] = u
        used_distinct.add(u)

    return chosen


def _drop_col_idx(arr: np.ndarray, drop_idx: int | None) -> np.ndarray:
    """Drop a single partial-launch month column (axis=-1) when `drop_idx is not None`."""
    if drop_idx is None:
        return arr
    T = arr.shape[-1]
    keep = np.ones(T, dtype=bool)
    if 0 <= int(drop_idx) < T:
        keep[int(drop_idx)] = False
    return arr[..., keep]


SIMULTANEOUS_HOLDOUT_MIN_CONTROLS = 5
STRAT_HOLDOUT_MIN_STRATUM_CONTROLS = 3


def _can_use_country_stratified_holdout(
    treated_countries: Sequence[str],
    donor_countries: Sequence[str],
) -> bool:
    """Return True iff donor-only country-stratified simultaneous holdout leaves adequate controls.

    Requires:
      1. Total remaining controls `N_co - k >= SIMULTANEOUS_HOLDOUT_MIN_CONTROLS` (5).
      2. For every represented treated country stratum c (`m_c >= 1`), `m_c >= k_c + 3`
         so holding out `k_c` placebo units leaves at least 3 same-country controls.
      3. For any zero-donor treated countries (`m_c == 0`), at least `k_overflow + 3`
         unused non-GB continental donors exist.
    """
    n_tr = len(treated_countries)
    n_co = len(donor_countries)
    if n_co < n_tr + SIMULTANEOUS_HOLDOUT_MIN_CONTROLS:
        return False

    k_by_c: dict[str, int] = {}
    for c in treated_countries:
        sc = str(c)
        k_by_c[sc] = k_by_c.get(sc, 0) + 1
    m_by_c: dict[str, int] = {}
    for c in donor_countries:
        sc = str(c)
        m_by_c[sc] = m_by_c.get(sc, 0) + 1

    k_overflow = 0
    for c, k_c in k_by_c.items():
        m_c = m_by_c.get(c, 0)
        if m_c == 0:
            k_overflow += k_c
        elif m_c < k_c + STRAT_HOLDOUT_MIN_STRATUM_CONTROLS:
            return False

    if k_overflow > 0:
        unused_cont = sum(1 for c in donor_countries if str(c) != "GB" and str(c) not in k_by_c)
        if unused_cont < k_overflow + STRAT_HOLDOUT_MIN_STRATUM_CONTROLS:
            return False

    return True


def _sample_simultaneous_cohort_assignment(
    rng: np.random.Generator,
    n_tr: int,
    n_co: int,
    treated_countries: Sequence[str] | None,
    donor_countries: Sequence[str] | None,
    stratified: bool,
    full_pool: bool,
) -> tuple[list[int], list[int]]:
    """Sample one simultaneous k-unit assignment `(treated_idx, control_idx)`.

    - When `full_pool=False`: indices are drawn from never-treated donors `0..n_co-1`;
      ALL `n_tr` sampled placebo units are held out simultaneously so `len(control_idx) = n_co - n_tr`.
    - When `full_pool=True`: indices are drawn from the combined pool `0..(n_tr + n_co - 1)`
      (where `0..n_tr-1` are observed treated units and `n_tr..n_tr+n_co-1` are observed donors),
      giving exact sharp-null randomization with `len(treated_idx) = n_tr` and `len(control_idx) = n_co`.
    """
    if not full_pool:
        if not stratified or treated_countries is None or donor_countries is None:
            chosen = [int(x) for x in rng.choice(n_co, size=n_tr, replace=False)]
            chosen_set = set(chosen)
            controls = [j for j in range(n_co) if j not in chosen_set]
            return chosen, controls

        by_c: dict[str, list[int]] = {}
        for j, c in enumerate(donor_countries):
            by_c.setdefault(str(c), []).append(j)
        slots_by_c: dict[str, list[int]] = {}
        for s_i, c in enumerate(treated_countries):
            slots_by_c.setdefault(str(c), []).append(s_i)

        chosen = [-1] * n_tr
        used: set[int] = set()
        overflow_slots: list[int] = []
        for c, s_list in slots_by_c.items():
            pool_c = by_c.get(c, [])
            if not pool_c:
                overflow_slots.extend(s_list)
                continue
            picks = [int(x) for x in rng.choice(pool_c, size=len(s_list), replace=False)]
            for s_i, u in zip(s_list, picks):
                chosen[s_i] = u
                used.add(u)

        if overflow_slots:
            unused_cont = [
                j for j, c in enumerate(donor_countries)
                if str(c) != "GB" and str(c) not in slots_by_c and j not in used
            ]
            pool_ov = unused_cont if len(unused_cont) >= len(overflow_slots) else [
                j for j in range(n_co) if j not in used
            ]
            picks_ov = [int(x) for x in rng.choice(pool_ov, size=len(overflow_slots), replace=False)]
            for s_i, u in zip(overflow_slots, picks_ov):
                chosen[s_i] = u
                used.add(u)

        controls = [j for j in range(n_co) if j not in used]
        return chosen, controls

    # Full-pool sharp-null permutation over all (n_tr + n_co) cities
    n_all = n_tr + n_co
    if not stratified or treated_countries is None or donor_countries is None:
        perm = rng.permutation(n_all)
        return [int(x) for x in perm[:n_tr]], [int(x) for x in perm[n_tr:]]

    slots_by_c = {}
    for s_i, c in enumerate(treated_countries):
        slots_by_c.setdefault(str(c), []).append(s_i)
    don_by_c: dict[str, list[int]] = {}
    for j, c in enumerate(donor_countries):
        don_by_c.setdefault(str(c), []).append(n_tr + j)

    chosen = [-1] * n_tr
    assigned_tr: set[int] = set()
    overflow_slots: list[int] = []
    overflow_tr_units: list[int] = []

    for c, s_list in slots_by_c.items():
        d_pool = don_by_c.get(c, [])
        if not d_pool:
            overflow_slots.extend(s_list)
            overflow_tr_units.extend(s_list)
            continue
        combined_c = list(s_list) + list(d_pool)
        picks = [int(x) for x in rng.choice(combined_c, size=len(s_list), replace=False)]
        for s_i, u in zip(s_list, picks):
            chosen[s_i] = u
            assigned_tr.add(u)

    if overflow_slots:
        unused_cont_d = [
            n_tr + j for j, c in enumerate(donor_countries)
            if str(c) != "GB" and str(c) not in slots_by_c
        ]
        if not unused_cont_d:
            unused_cont_d = [
                n_tr + j for j, c in enumerate(donor_countries)
                if str(c) not in slots_by_c
            ]
        ov_pool = list(overflow_tr_units) + unused_cont_d
        picks_ov = [int(x) for x in rng.choice(ov_pool, size=len(overflow_slots), replace=False)]
        for s_i, u in zip(overflow_slots, picks_ov):
            chosen[s_i] = u
            assigned_tr.add(u)

    controls = [u for u in range(n_all) if u not in assigned_tr]
    return chosen, controls


def _eval_one_slot_sdid_safe(
    Y_mat: np.ndarray,
    ctrl_idx: Sequence[int],
    tr_idx: int,
    t_pre: int,
) -> tuple[float, float] | None:
    """Evaluate single-slot SDID `(tau, pre_rmspe)` cleanly on balanced or unbalanced slot matrices."""
    y_u = Y_mat[tr_idx]
    Y_c = Y_mat[list(ctrl_idx)]
    if np.all(np.isfinite(y_u)) and np.all(np.isfinite(Y_c)):
        if Y_c.shape[0] < 2:
            return None
        try:
            t_val, _, _, _, _, _, r_val, _ = estimate_sdid_point(Y_c, y_u, t_pre=int(t_pre))
            if np.isfinite(t_val) and np.isfinite(r_val):
                return float(t_val), float(r_val)
        except Exception:
            return None
        return None

    # Unbalanced path (e.g., full-pool permutation with unbalanced UK CAZ units)
    valid_u = np.isfinite(y_u)
    tp_eff = int(np.sum(valid_u[: int(t_pre)]))
    tpost_eff = int(np.sum(valid_u[int(t_pre) :]))
    if tp_eff < 4 or tpost_eff < 4:
        return None
    y_u_sub = y_u[valid_u]
    Y_c_sub = Y_c[:, valid_u]
    complete_c = np.all(np.isfinite(Y_c_sub), axis=1)
    min_c_target = min(Y_c_sub.shape[0], 3)
    if int(np.sum(complete_c)) >= min_c_target:
        Y_use = Y_c_sub[complete_c]
        y_use = y_u_sub
        tp_use = tp_eff
    else:
        cov = np.sum(np.isfinite(Y_c_sub), axis=1)
        order = np.argsort(-cov)
        Y_cand = Y_c_sub[order[: max(2, min_c_target)]]
        col_ok = np.all(np.isfinite(Y_cand), axis=0)
        tp_use = int(np.sum(col_ok[:tp_eff]))
        tpost_use = int(np.sum(col_ok[tp_eff:]))
        if tp_use < 4 or tpost_use < 4:
            return None
        Y_use = Y_cand[:, col_ok]
        y_use = y_u_sub[col_ok]

    if Y_use.shape[0] < 2:
        return None
    try:
        t_val, _, _, _, _, _, r_val, _ = estimate_sdid_point(Y_use, y_use, t_pre=int(tp_use))
        if np.isfinite(t_val) and np.isfinite(r_val):
            return float(t_val), float(r_val)
    except Exception:
        return None
    return None


def _eval_perm_chunk_worker(
    args: tuple[list[np.ndarray], list[int], list[tuple[list[int], list[int]]]],
) -> tuple[list[float], list[float]]:
    """Top-level pickleable worker evaluating a batch of simultaneous cohort permutation draws."""
    slot_mats, t_pre_list, draws = args
    n_slots = len(slot_mats)
    taus_out: list[float] = []
    rms_out: list[float] = []
    for chosen, controls in draws:
        t_vals: list[float] = []
        r_vals: list[float] = []
        ok = True
        for i in range(n_slots):
            res = _eval_one_slot_sdid_safe(slot_mats[i], controls, chosen[i], t_pre_list[i])
            if res is None:
                ok = False
                break
            t_vals.append(res[0])
            r_vals.append(res[1])
        if ok and len(t_vals) == n_slots:
            taus_out.append(float(np.mean(t_vals)))
            rms_out.append(float(np.sqrt(np.mean(np.square(r_vals)))))
    return taus_out, rms_out


def run_simultaneous_cohort_permutation(
    slot_mats: list[np.ndarray],
    t_pre_list: Sequence[int],
    n_tr: int,
    n_co: int,
    n_placebo_cohorts: int,
    seed: int,
    treated_countries: Sequence[str] | None,
    donor_countries: Sequence[str] | None,
    stratified: bool,
    full_pool: bool,
    max_workers: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run B simultaneous k-unit holdout or exact full-pool sharp-null cohort SDID draws."""
    if n_placebo_cohorts <= 0:
        return np.array([], dtype=float), np.array([], dtype=float)
    rng = np.random.default_rng(seed)
    draws: list[tuple[list[int], list[int]]] = [
        _sample_simultaneous_cohort_assignment(
            rng=rng,
            n_tr=n_tr,
            n_co=n_co,
            treated_countries=treated_countries,
            donor_countries=donor_countries,
            stratified=stratified,
            full_pool=full_pool,
        )
        for _ in range(n_placebo_cohorts)
    ]
    tp_ints = [int(tp) for tp in t_pre_list]
    if max_workers is None:
        n_cpu = os.cpu_count() or 4
        max_workers = min(16, max(1, n_cpu // 2)) if n_placebo_cohorts >= 80 else 1

    if max_workers <= 1 or n_placebo_cohorts < 40:
        t_list, r_list = _eval_perm_chunk_worker((slot_mats, tp_ints, draws))
        return np.asarray(t_list, dtype=float), np.asarray(r_list, dtype=float)

    n_chunks = min(max_workers, len(draws))
    chunk_size = (len(draws) + n_chunks - 1) // n_chunks
    tasks = [
        (slot_mats, tp_ints, draws[i : i + chunk_size])
        for i in range(0, len(draws), chunk_size)
    ]
    all_t: list[float] = []
    all_r: list[float] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_chunks) as ex:
        for t_part, r_part in ex.map(_eval_perm_chunk_worker, tasks):
            all_t.extend(t_part)
            all_r.extend(r_part)
    return np.asarray(all_t, dtype=float), np.asarray(all_r, dtype=float)


def precompute_donor_sdid_placebos(
    Y_co: np.ndarray,
    t_pre_list: Sequence[int],
    Y_co_by_cutoff: dict[str, np.ndarray] | None = None,
    slot_keys: Sequence[tuple[str, int, int | None]] | None = None,
) -> tuple[dict[Any, np.ndarray], dict[Any, np.ndarray]]:
    """Precompute leave-one-donor-out SDID placebo taus and pre-RMSPEs for all unique adoption slots.

    When `Y_co_by_cutoff` and `slot_keys = [(pre_cutoff, t_pre, drop_month_idx), ...]` are supplied,
    each donor placebo slot uses the EXACT same symmetric Stage 1 `pre_cutoff` matrix and drops the
    exact same partial launch month as the treated zone occupying that slot.
    """
    donor_pl_tau: dict[Any, np.ndarray] = {}
    donor_pl_rmspe: dict[Any, np.ndarray] = {}

    if Y_co_by_cutoff is not None and slot_keys is not None:
        unique_slots = sorted(set(slot_keys), key=lambda x: (str(x[0]), int(x[1]), -1 if x[2] is None else int(x[2])))
        for sk in unique_slots:
            cutoff_k, tp_k, drop_k = sk
            Y_slot = _drop_col_idx(Y_co_by_cutoff[cutoff_k], drop_k)
            n_co = Y_slot.shape[0]
            pt = np.full(n_co, np.nan, dtype=float)
            pr = np.full(n_co, np.nan, dtype=float)
            for j in range(n_co):
                mask = np.ones(n_co, dtype=bool)
                mask[j] = False
                try:
                    tau_j, _, _, _, _, _, r_j, _ = estimate_sdid_point(Y_slot[mask], Y_slot[j], t_pre=int(tp_k))
                    pt[j] = tau_j
                    pr[j] = r_j
                except Exception:
                    continue
            donor_pl_tau[sk] = pt
            donor_pl_rmspe[sk] = pr
        return donor_pl_tau, donor_pl_rmspe

    n_co = Y_co.shape[0]
    unique_tps = sorted({int(tp) for tp in t_pre_list})
    for tp in unique_tps:
        pt = np.full(n_co, np.nan, dtype=float)
        pr = np.full(n_co, np.nan, dtype=float)
        for j in range(n_co):
            mask = np.ones(n_co, dtype=bool)
            mask[j] = False
            try:
                tau_j, _, _, _, _, _, r_j, _ = estimate_sdid_point(Y_co[mask], Y_co[j], t_pre=tp)
                pt[j] = tau_j
                pr[j] = r_j
            except Exception:
                continue
        donor_pl_tau[tp] = pt
        donor_pl_rmspe[tp] = pr
    return donor_pl_tau, donor_pl_rmspe


def estimate_matrix_completion_nnm(
    Y_tr: np.ndarray,
    Y_co: np.ndarray,
    t_pre_list: Sequence[int],
    n_placebo_cohorts: int = 200,
    cv_folds: int = 5,
    seed: int = 2026,
    treated_countries: Sequence[str] | None = None,
    donor_countries: Sequence[str] | None = None,
    drop_month_indices: Sequence[int | None] | None = None,
    end_month_indices: Sequence[int | None] | None = None,
) -> MatrixCompletionResult:
    """Staggered Matrix Completion with Nuclear-Norm Regularization (Athey et al., 2021, JASA).

    Uses Athey et al. (2021) staggered-suffix holdout cross-validation over a wide regularized
    nuclear-norm grid `[0.12 * s_max, 1.25 * s_max]` with paired 0.5-SE parsimony so Pan-EU
    fits never degenerate to unregularized high-rank matrices. Zero-centered RMS SEs and true
    unique donor degrees of freedom (`df_t_donors = n_co - 1`, never Monte Carlo draw count)
    are enforced throughout; exact country-stratified permutation is primary.
    """
    n_tr, T = Y_tr.shape
    n_co = Y_co.shape[0]
    Y_all_raw = np.vstack([Y_tr, Y_co])
    Y_all = np.where(np.isfinite(Y_all_raw), Y_all_raw, 0.0)
    N_all = n_tr + n_co
    drop_list = (
        list(drop_month_indices)
        if drop_month_indices is not None and len(drop_month_indices) == n_tr
        else [None] * n_tr
    )
    end_list = [
        int(end_month_indices[i])
        if (end_month_indices is not None and i < len(end_month_indices) and end_month_indices[i] is not None)
        else T
        for i in range(n_tr)
    ]

    # Mask all post-treatment entries AND any partial launch month / truncated tail out of obs_mask
    W = np.zeros((N_all, T), dtype=bool)
    post_starts: list[int] = []
    for i, (tp, d_idx) in enumerate(zip(t_pre_list, drop_list)):
        tp_i = int(tp)
        W[i, tp_i:] = True
        if d_idx is not None and 0 <= int(d_idx) < T:
            W[i, int(d_idx)] = True
            post_starts.append(tp_i + 1 if int(d_idx) == tp_i else tp_i)
        else:
            post_starts.append(tp_i)
    obs_mask = (~W) & np.isfinite(Y_all_raw)

    # 5-fold staggered-suffix block CV over never-treated units (Athey et al., 2021, Sec. 5.1)
    R0 = Y_all - Y_all.mean(axis=1, keepdims=True)
    R0 = R0 - R0.mean(axis=0, keepdims=True)
    s_max = float(np.linalg.svd(np.where(obs_mask, R0, 0.0), compute_uv=False)[0])
    s_max = max(s_max, 1e-6)
    lam_grid = np.geomspace(0.20 * s_max, 1.35 * s_max, 16)

    rng = np.random.default_rng(seed)
    cv_masks: list[np.ndarray] = []
    n_val_u = max(2, min(n_tr, max(2, n_co // 4)))
    for _ in range(cv_folds):
        val_m = np.zeros((N_all, T), dtype=bool)
        sel_u = rng.choice(np.arange(n_tr, N_all), size=min(n_co, n_val_u), replace=False)
        for k, u in enumerate(sel_u):
            tp_k = int(t_pre_list[k % n_tr])
            val_m[u, tp_k:] = True
        cv_masks.append(val_m & obs_mask)

    valid_cv_masks = [vm for vm in cv_masks if vm.any()]
    if valid_cv_masks:
        mse_mat = np.full((len(lam_grid), len(valid_cv_masks)), np.inf, dtype=float)
        for gi, lam in enumerate(lam_grid):
            for fi, val_m in enumerate(valid_cv_masks):
                train_m = obs_mask & (~val_m)
                Y0_cv, *_ = _fit_mc_nnm_fixed_lambda(Y_all, train_m, float(lam), max_iter=60, tol=1e-4)
                err = Y_all[val_m] - Y0_cv[val_m]
                mse_mat[gi, fi] = float(np.mean(err ** 2))
        mean_mses = mse_mat.mean(axis=1)
        best_i = int(np.argmin(mean_mses))
        # Paired 0.5-SE parsimony rule: choose largest lambda within 0.5 paired-fold SE of min CV MSE
        # (prevents overfitting the Marchenko-Pastur noise bulk while preserving genuine low-rank factors)
        if len(valid_cv_masks) >= 3:
            paired_diff = mse_mat - mse_mat[best_i : best_i + 1, :]
            d_mean = paired_diff.mean(axis=1)
            d_se = paired_diff.std(axis=1, ddof=1) / np.sqrt(float(len(valid_cv_masks)))
            parsimonious = [i for i in range(best_i, len(lam_grid)) if d_mean[i] <= 0.5 * d_se[i] + 1e-12]
            sel_i = max(parsimonious) if parsimonious else best_i
        else:
            sel_i = best_i
        best_lam = float(lam_grid[sel_i])
    else:
        best_lam = float(lam_grid[len(lam_grid) // 2])

    # Full fit at CV-selected lambda_nuc
    Y0_hat, _, _, L_hat = _fit_mc_nnm_fixed_lambda(Y_all, obs_mask, best_lam, max_iter=150, tol=1e-6)
    s_vals = np.linalg.svd(L_hat, compute_uv=False)
    if s_vals.size > 0 and s_vals[0] > 1e-8:
        eff_rank = int(np.sum(s_vals > 1e-4 * float(s_vals[0])))
        s_pos = s_vals[s_vals > 1e-10]
        p_sv = s_pos / float(np.sum(s_pos))
        spectral_eff_rank = float(np.exp(-np.sum(p_sv * np.log(p_sv))))
    else:
        eff_rank = 0
        spectral_eff_rank = 0.0

    gaps = Y_all_raw - Y0_hat
    tau_units = np.array(
        [float(np.nanmean(gaps[i, post_starts[i] : end_list[i]])) for i in range(n_tr)],
        dtype=float,
    )
    pre_rmspes = np.array(
        [float(np.sqrt(np.nanmean(gaps[i, : int(t_pre_list[i])] ** 2))) for i in range(n_tr)],
        dtype=float,
    )
    tau_pooled = float(np.mean(tau_units))
    pre_rmspe_pooled = float(np.sqrt(np.mean(pre_rmspes ** 2)))

    # Dynamic event-time average trajectory (e = -12..+18), skipping partial launch month & truncated tails cleanly
    ev_rows: list[dict[str, Any]] = []
    for e in range(-12, 19):
        vals_e = []
        for i, tp in enumerate(t_pre_list):
            idx = int(tp) + e if e < 0 else int(post_starts[i]) + e
            if 0 <= idx < end_list[i] and (drop_list[i] is None or idx != int(drop_list[i])) and np.isfinite(gaps[i, idx]):
                vals_e.append(float(gaps[i, idx]))
        if vals_e:
            ev_rows.append(
                {
                    "event_month": int(e),
                    "mean_gap_mc": float(np.mean(vals_e)),
                    "se_gap_mc": float(np.std(vals_e, ddof=1) / np.sqrt(len(vals_e))) if len(vals_e) >= 2 else float("nan"),
                    "n_zones": int(len(vals_e)),
                }
            )
    ev_df = pd.DataFrame(ev_rows)

    df_t_donors = max(1, n_co - 1)

    # Multi-treated staggered placebo randomization inference:
    # Simultaneous k-unit donor holdout when N_co >= k + SIMULTANEOUS_HOLDOUT_MIN_CONTROLS (5),
    # else exact sharp-null full-pool permutation over Y_all = [Y_tr; Y_co].
    use_unstrat_holdout = bool(n_co >= n_tr + SIMULTANEOUS_HOLDOUT_MIN_CONTROLS)
    unstrat_method = "simultaneous_holdout_perm" if use_unstrat_holdout else "full_pool_sharp_null_perm"
    pl_taus: list[float] = []
    pl_rmspes: list[float] = []
    if n_co >= 4:
        Y_unstrat_raw = Y_co if use_unstrat_holdout else Y_all_raw
        Y_unstrat_mat = np.where(np.isfinite(Y_unstrat_raw), Y_unstrat_raw, 0.0)
        n_rows_u = Y_unstrat_mat.shape[0]
        rng_p = np.random.default_rng(seed + 101)
        for _ in range(n_placebo_cohorts):
            pl_idx, _ = _sample_simultaneous_cohort_assignment(
                rng=rng_p,
                n_tr=n_tr,
                n_co=n_co,
                treated_countries=None,
                donor_countries=None,
                stratified=False,
                full_pool=not use_unstrat_holdout,
            )
            W_pl = np.zeros((n_rows_u, T), dtype=bool)
            for k, u_idx in enumerate(pl_idx):
                W_pl[u_idx, int(t_pre_list[k]) :] = True
                if drop_list[k] is not None and 0 <= int(drop_list[k]) < T:
                    W_pl[u_idx, int(drop_list[k])] = True
            Y0_pl, *_ = _fit_mc_nnm_fixed_lambda(Y_unstrat_mat, (~W_pl) & np.isfinite(Y_unstrat_raw), best_lam, max_iter=50, tol=1e-4)
            g_pl = Y_unstrat_raw - Y0_pl
            t_u = [float(np.nanmean(g_pl[u_idx, post_starts[k] : end_list[k]])) for k, u_idx in enumerate(pl_idx)]
            r_u = [float(np.sqrt(np.nanmean(g_pl[u_idx, : int(t_pre_list[k])] ** 2))) for k, u_idx in enumerate(pl_idx)]
            if np.all(np.isfinite(t_u)) and np.all(np.isfinite(r_u)):
                pl_taus.append(float(np.mean(t_u)))
                pl_rmspes.append(float(np.sqrt(np.mean(np.square(r_u)))))

    pl_arr = np.asarray(pl_taus, dtype=float)
    pl_r_arr = np.asarray(pl_rmspes, dtype=float)
    # Zero-centered RMS SE and true donor df_t = n_co - 1 (NEVER Monte Carlo draw count!)
    se_pl = float(np.sqrt(np.mean(pl_arr ** 2))) if len(pl_arr) >= 2 else float("nan")
    df_t = max(1, min(df_t_donors, len(pl_arr) - 1))
    p_t = float(2.0 * stats.t.sf(abs(tau_pooled) / se_pl, df=df_t)) if (np.isfinite(se_pl) and se_pl > 0) else float("nan")
    p_perm = float((1 + np.sum(np.abs(pl_arr) >= abs(tau_pooled) - 1e-12)) / (len(pl_arr) + 1)) if len(pl_arr) else float("nan")

    fp = compute_ferman_pinto_inference(
        tau_tr=tau_pooled,
        pre_rmspe_tr=pre_rmspe_pooled,
        placebo_taus=pl_arr,
        placebo_pre_rmspes=pl_r_arr,
        df_t_override=df_t_donors,
    )

    # Country-stratified placebo cohorts — PRIMARY inference
    # Uses donor-only simultaneous holdout ONLY when _can_use_country_stratified_holdout() holds
    # (N_co >= k + 5 AND m_c >= k_c + 3 per represented stratum); otherwise exact country-stratified
    # full-pool sharp-null permutation on Y_all = [Y_tr; Y_co] preserving GB/BE controls in every draw.
    se_pl_s = float("nan")
    p_t_s = float("nan")
    p_perm_s = float("nan")
    se_fp_s = float("nan")
    p_fp_t_s = float("nan")
    p_fp_perm_s = float("nan")
    ci_lo_fp_s = float("nan")
    ci_hi_fp_s = float("nan")
    ci_lo_fp_perm_s = float("nan")
    ci_hi_fp_perm_s = float("nan")
    mean_pl_s = float("nan")
    strat_scheme = "unstratified"
    strat_method = unstrat_method
    n_valid_perm_draws = int(len(pl_arr))
    if (
        treated_countries is not None
        and donor_countries is not None
        and len(treated_countries) == n_tr
        and len(donor_countries) == n_co
        and n_co >= 4
    ):
        single_country_pool = (
            len(set(str(c) for c in donor_countries)) == 1
            and len(set(str(c) for c in treated_countries)) == 1
        )
        if single_country_pool:
            strat_method = unstrat_method
            strat_scheme = (
                f"domestic_uk_{unstrat_method}"
                if "GB" in {str(c) for c in donor_countries}
                else f"single_country_{unstrat_method}"
            )
            mean_pl_s = float(np.mean(pl_arr)) if len(pl_arr) else float("nan")
            se_pl_s = se_pl
            p_t_s = p_t
            p_perm_s = p_perm
            se_fp_s = fp.se_fp
            p_fp_t_s = fp.p_fp_t
            p_fp_perm_s = fp.p_fp_perm
            ci_lo_fp_s = fp.ci_low_fp
            ci_hi_fp_s = fp.ci_high_fp
            ci_lo_fp_perm_s = fp.ci_low_fp_perm
            ci_hi_fp_perm_s = fp.ci_high_fp_perm
            n_valid_perm_draws = int(len(pl_arr))
        else:
            can_strat_holdout = _can_use_country_stratified_holdout(treated_countries, donor_countries)
            strat_method = (
                "country_stratified_simultaneous_holdout_perm"
                if can_strat_holdout
                else "country_stratified_full_pool_sharp_null_perm"
            )
            strat_scheme = strat_method
            Y_strat_raw = Y_co if can_strat_holdout else Y_all_raw
            Y_strat_mat = np.where(np.isfinite(Y_strat_raw), Y_strat_raw, 0.0)
            n_rows_s = Y_strat_mat.shape[0]
            rng_ps = np.random.default_rng(seed + 707)
            pls_taus: list[float] = []
            pls_rmspes: list[float] = []
            for _ in range(n_placebo_cohorts):
                pl_idx, _ = _sample_simultaneous_cohort_assignment(
                    rng=rng_ps,
                    n_tr=n_tr,
                    n_co=n_co,
                    treated_countries=treated_countries,
                    donor_countries=donor_countries,
                    stratified=True,
                    full_pool=not can_strat_holdout,
                )
                W_pl = np.zeros((n_rows_s, T), dtype=bool)
                for k, u_idx in enumerate(pl_idx):
                    W_pl[u_idx, int(t_pre_list[k]) :] = True
                    if drop_list[k] is not None and 0 <= int(drop_list[k]) < T:
                        W_pl[u_idx, int(drop_list[k])] = True
                Y0_pl, *_ = _fit_mc_nnm_fixed_lambda(Y_strat_mat, (~W_pl) & np.isfinite(Y_strat_raw), best_lam, max_iter=50, tol=1e-4)
                g_pl = Y_strat_raw - Y0_pl
                t_u = [float(np.nanmean(g_pl[u_idx, post_starts[k] : end_list[k]])) for k, u_idx in enumerate(pl_idx)]
                r_u = [float(np.sqrt(np.nanmean(g_pl[u_idx, : int(t_pre_list[k])] ** 2))) for k, u_idx in enumerate(pl_idx)]
                if np.all(np.isfinite(t_u)) and np.all(np.isfinite(r_u)):
                    pls_taus.append(float(np.mean(t_u)))
                    pls_rmspes.append(float(np.sqrt(np.mean(np.square(r_u)))))
            pls_arr = np.asarray(pls_taus, dtype=float)
            pls_r_arr = np.asarray(pls_rmspes, dtype=float)
            n_valid_perm_draws = int(len(pls_arr))
            mean_pl_s = float(np.mean(pls_arr)) if len(pls_arr) else float("nan")
            se_pl_s = float(np.sqrt(np.mean(pls_arr ** 2))) if len(pls_arr) >= 2 else float("nan")
            df_ts = max(1, min(df_t_donors, len(pls_arr) - 1))
            p_t_s = float(2.0 * stats.t.sf(abs(tau_pooled) / se_pl_s, df=df_ts)) if (np.isfinite(se_pl_s) and se_pl_s > 0) else float("nan")
            p_perm_s = float((1 + np.sum(np.abs(pls_arr) >= abs(tau_pooled) - 1e-12)) / (len(pls_arr) + 1)) if len(pls_arr) else float("nan")
            fp_s = compute_ferman_pinto_inference(
                tau_tr=tau_pooled,
                pre_rmspe_tr=pre_rmspe_pooled,
                placebo_taus=pls_arr,
                placebo_pre_rmspes=pls_r_arr,
                df_t_override=df_t_donors,
            )
            se_fp_s = fp_s.se_fp
            p_fp_t_s = fp_s.p_fp_t
            p_fp_perm_s = fp_s.p_fp_perm
            ci_lo_fp_s = fp_s.ci_low_fp
            ci_hi_fp_s = fp_s.ci_high_fp
            ci_lo_fp_perm_s = fp_s.ci_low_fp_perm
            ci_hi_fp_perm_s = fp_s.ci_high_fp_perm

    # Pooled HonestDiD breakdown M_bar* over cohort's actual mean post-treatment horizon
    # (keeping saved ev_df plot range unchanged at e = -12..+18)
    ev_pre = ev_df[ev_df["event_month"] < 0]["mean_gap_mc"].to_numpy(dtype=float)
    t_post_list = [max(1, T - int(ps)) for ps in post_starts]
    mean_t_post = max(1, int(round(float(np.mean(t_post_list)))))
    ev_post_full = np.zeros(mean_t_post, dtype=float)
    for e in range(mean_t_post):
        vals_e = []
        for i in range(n_tr):
            idx = int(post_starts[i]) + e
            if 0 <= idx < T and (drop_list[i] is None or idx != int(drop_list[i])):
                vals_e.append(float(gaps[i, idx]))
        if vals_e:
            ev_post_full[e] = float(np.mean(vals_e))
    se_hd = (
        se_fp_s if (np.isfinite(se_fp_s) and se_fp_s > 0)
        else (fp.se_fp if (np.isfinite(fp.se_fp) and fp.se_fp > 0) else se_pl)
    )
    lam_ev = np.full(len(ev_pre), 1.0 / max(1, len(ev_pre)), dtype=float) if len(ev_pre) > 0 else None
    hd = compute_honestdid_rm_bounds(
        gap_series=np.concatenate([ev_pre, ev_post_full]),
        t_pre=len(ev_pre),
        tau_hat=tau_pooled,
        se_tau=se_hd,
        lam=lam_ev,
        df_t=df_t_donors,
    )

    return MatrixCompletionResult(
        tau_pooled=tau_pooled,
        tau_per_unit=tau_units,
        pre_rmspe_per_unit=pre_rmspes,
        lambda_cv=best_lam,
        effective_rank=eff_rank,
        se_placebo=se_pl,
        p_value_t=p_t,
        p_value_perm=p_perm,
        se_fp=fp.se_fp,
        p_fp_t=fp.p_fp_t,
        p_fp_perm=fp.p_fp_perm,
        honestdid_mbar_breakdown=hd.m_bar_breakdown,
        event_time_df=ev_df,
        Y0_hat=Y0_hat,
        se_placebo_strat=se_pl_s,
        p_value_t_strat=p_t_s,
        p_value_perm_strat=p_perm_s,
        se_fp_strat=se_fp_s,
        p_fp_t_strat=p_fp_t_s,
        p_fp_perm_strat=p_fp_perm_s,
        ci_low_fp_strat=ci_lo_fp_s,
        ci_high_fp_strat=ci_hi_fp_s,
        ci_low_fp_perm_strat=ci_lo_fp_perm_s,
        ci_high_fp_perm_strat=ci_hi_fp_perm_s,
        mean_placebo_strat=mean_pl_s,
        stratification_scheme=strat_scheme,
        df_t_donors=df_t_donors,
        spectral_effective_rank=spectral_eff_rank,
        unstrat_inference_method=unstrat_method,
        strat_inference_method=strat_method,
        inference_method=strat_method,
        n_valid_perm_draws=n_valid_perm_draws,
        n_target_perm_draws=int(n_placebo_cohorts),
    )


# ---------------------------------------------------------------------------
# Pooled Staggered Cohort-Aggregated SDID (Never-Treated Donors Only)
# ---------------------------------------------------------------------------


def estimate_pooled_staggered_sdid(
    Y_tr: np.ndarray,
    Y_co: np.ndarray,
    t_pre_list: Sequence[int],
    n_placebo_cohorts: int = 500,
    seed: int = 2026,
    treated_countries: Sequence[str] | None = None,
    donor_countries: Sequence[str] | None = None,
    precomputed_donor_placebos: tuple[dict[Any, np.ndarray], dict[Any, np.ndarray]] | None = None,
    Y_co_by_cutoff: dict[str, np.ndarray] | None = None,
    slot_keys: Sequence[tuple[str, int, int | None]] | None = None,
    Y_tr_by_cutoff: dict[str, np.ndarray] | None = None,
    max_workers: int | None = None,
) -> dict[str, Any]:
    """Cohort-aggregated multi-treated staggered SDID against strictly never-treated donors.

    Avoids all forbidden already-treated comparisons (Goodman-Bacon 2021): each treated city i
    with adoption slot `(pre_cutoff_i, t_pre_i, drop_month_idx_i)` is matched via regularized
    SDID strictly against the N_co never-treated donors weather-normalized at the EXACT SAME
    symmetric `pre_cutoff_i` (with partial launch months dropped symmetrically).

    Inference eliminates single-unit LOO zero-sum variance collapse by using:
      - Simultaneous k-unit holdout cohort SDID (`simultaneous_holdout_perm` /
        `country_stratified_simultaneous_holdout_perm`) whenever holding out k placebo units
        leaves adequate controls (`N_co >= k + 5`, and `m_c >= k_c + 3` per represented
        country stratum when country-stratified).
      - Exact sharp-null full-pool permutation across all `N_tr + N_co` cities
        (`full_pool_sharp_null_perm` / `country_stratified_full_pool_sharp_null_perm`)
        otherwise, holding each city's observed series fixed and permuting treatment
        assignment without replacement while preserving exact country composition.
    """
    del precomputed_donor_placebos  # Retained in signature for API compatibility; LOO averaging removed.
    n_tr, T = Y_tr.shape
    n_co = Y_co.shape[0]
    tau_u = np.empty(n_tr, dtype=float)
    rmspe_u = np.empty(n_tr, dtype=float)
    gaps_u = np.full((n_tr, T), np.nan, dtype=float)
    use_slots = Y_co_by_cutoff is not None and slot_keys is not None and len(slot_keys) == n_tr
    post_starts: list[int] = []
    drop_list: list[int | None] = []
    co_slot_mats: list[np.ndarray] = []
    full_slot_mats: list[np.ndarray] = []

    for i, tp in enumerate(t_pre_list):
        tp_i = int(tp)
        end_i = T
        if use_slots:
            sk_i = slot_keys[i]  # type: ignore[index]
            cutoff_i, _, drop_i = sk_i[0], sk_i[1], sk_i[2]
            if len(sk_i) >= 4 and sk_i[3] is not None:
                end_i = int(sk_i[3])
            Y_co_raw_i = Y_co_by_cutoff[cutoff_i][:, :end_i]  # type: ignore[index]
            Y_co_i = _drop_col_idx(Y_co_raw_i, drop_i)
            y_tr_i = _drop_col_idx(Y_tr[i, :end_i], drop_i)
            if Y_tr_by_cutoff is not None and cutoff_i in Y_tr_by_cutoff:
                Y_tr_raw_i = np.asarray(Y_tr_by_cutoff[cutoff_i], dtype=float)[:, :end_i].copy()
                Y_tr_raw_i[i] = Y_tr[i, :end_i]
            else:
                Y_tr_raw_i = Y_tr[:, :end_i]
            Y_full_i = _drop_col_idx(np.vstack([Y_tr_raw_i, Y_co_raw_i]), drop_i)
            drop_list.append(drop_i)
            post_starts.append(tp_i + 1 if (drop_i is not None and int(drop_i) == tp_i) else tp_i)
        else:
            Y_co_i = Y_co
            y_tr_i = Y_tr[i]
            Y_full_i = np.vstack([Y_tr, Y_co])
            drop_i = None
            drop_list.append(None)
            post_starts.append(tp_i)

        co_slot_mats.append(Y_co_i)
        full_slot_mats.append(Y_full_i)

        tau_i, _, _, om_i, _, om0_i, pr_i, _ = estimate_sdid_point(Y_co_i, y_tr_i, t_pre=tp_i)
        tau_u[i] = tau_i
        rmspe_u[i] = pr_i
        gap_red = y_tr_i - (om0_i + om_i @ Y_co_i)
        if drop_i is not None and 0 <= int(drop_i) < end_i:
            keep_m = np.ones(end_i, dtype=bool)
            keep_m[int(drop_i)] = False
            gaps_u[i, :end_i][keep_m] = gap_red
        else:
            gaps_u[i, :end_i] = gap_red

    tau_pool = float(np.mean(tau_u))
    rmspe_pool = float(np.sqrt(np.mean(rmspe_u ** 2)))
    df_t_donors = max(1, n_co - 1)

    # 1. Unstratified simultaneous k-unit holdout (if N_co >= k + 5) or full-pool sharp-null permutation
    use_unstrat_holdout = bool(n_co >= n_tr + SIMULTANEOUS_HOLDOUT_MIN_CONTROLS)
    unstrat_method = "simultaneous_holdout_perm" if use_unstrat_holdout else "full_pool_sharp_null_perm"
    pl_arr, pl_r_arr = run_simultaneous_cohort_permutation(
        slot_mats=co_slot_mats if use_unstrat_holdout else full_slot_mats,
        t_pre_list=t_pre_list,
        n_tr=n_tr,
        n_co=n_co,
        n_placebo_cohorts=n_placebo_cohorts,
        seed=seed,
        treated_countries=None,
        donor_countries=None,
        stratified=False,
        full_pool=not use_unstrat_holdout,
        max_workers=max_workers,
    )
    se_pl = float(np.sqrt(np.mean(pl_arr ** 2))) if len(pl_arr) >= 2 else float("nan")
    df_t = max(1, min(df_t_donors, len(pl_arr) - 1))
    p_t = float(2.0 * stats.t.sf(abs(tau_pool) / se_pl, df=df_t)) if (np.isfinite(se_pl) and se_pl > 0) else float("nan")
    p_perm = float((1 + np.sum(np.abs(pl_arr) >= abs(tau_pool) - 1e-12)) / (len(pl_arr) + 1)) if len(pl_arr) else float("nan")

    fp = compute_ferman_pinto_inference(
        tau_tr=tau_pool,
        pre_rmspe_tr=rmspe_pool,
        placebo_taus=pl_arr,
        placebo_pre_rmspes=pl_r_arr,
        df_t_override=df_t_donors,
    )

    # 2. Country-stratified simultaneous holdout / full-pool sharp-null permutation — PRIMARY inference
    se_pl_s = float("nan")
    p_t_s = float("nan")
    p_perm_s = float("nan")
    se_fp_s = float("nan")
    p_fp_t_s = float("nan")
    p_fp_perm_s = float("nan")
    ci_lo_fp_s = float("nan")
    ci_hi_fp_s = float("nan")
    ci_lo_fp_perm_s = float("nan")
    ci_hi_fp_perm_s = float("nan")
    mean_pl_s = float("nan")
    strat_scheme = "unstratified"
    strat_method = unstrat_method
    n_valid_perm_draws = int(len(pl_arr))
    if (
        treated_countries is not None
        and donor_countries is not None
        and len(treated_countries) == n_tr
        and len(donor_countries) == n_co
        and n_co >= 4
    ):
        single_country_pool = (
            len(set(str(c) for c in donor_countries)) == 1
            and len(set(str(c) for c in treated_countries)) == 1
        )
        if single_country_pool:
            strat_method = unstrat_method
            strat_scheme = (
                f"domestic_uk_{unstrat_method}"
                if "GB" in {str(c) for c in donor_countries}
                else f"single_country_{unstrat_method}"
            )
            mean_pl_s = float(np.mean(pl_arr)) if len(pl_arr) else float("nan")
            se_pl_s = se_pl
            p_t_s = p_t
            p_perm_s = p_perm
            se_fp_s = fp.se_fp
            p_fp_t_s = fp.p_fp_t
            p_fp_perm_s = fp.p_fp_perm
            ci_lo_fp_s = fp.ci_low_fp
            ci_hi_fp_s = fp.ci_high_fp
            ci_lo_fp_perm_s = fp.ci_low_fp_perm
            ci_hi_fp_perm_s = fp.ci_high_fp_perm
            n_valid_perm_draws = int(len(pl_arr))
        else:
            can_strat_holdout = _can_use_country_stratified_holdout(treated_countries, donor_countries)
            strat_method = (
                "country_stratified_simultaneous_holdout_perm"
                if can_strat_holdout
                else "country_stratified_full_pool_sharp_null_perm"
            )
            strat_scheme = strat_method
            pls_arr, pls_r_arr = run_simultaneous_cohort_permutation(
                slot_mats=co_slot_mats if can_strat_holdout else full_slot_mats,
                t_pre_list=t_pre_list,
                n_tr=n_tr,
                n_co=n_co,
                n_placebo_cohorts=n_placebo_cohorts,
                seed=seed + 707,
                treated_countries=treated_countries,
                donor_countries=donor_countries,
                stratified=True,
                full_pool=not can_strat_holdout,
                max_workers=max_workers,
            )
            n_valid_perm_draws = int(len(pls_arr))
            mean_pl_s = float(np.mean(pls_arr)) if len(pls_arr) else float("nan")
            se_pl_s = float(np.sqrt(np.mean(pls_arr ** 2))) if len(pls_arr) >= 2 else float("nan")
            df_ts = max(1, min(df_t_donors, len(pls_arr) - 1))
            p_t_s = float(2.0 * stats.t.sf(abs(tau_pool) / se_pl_s, df=df_ts)) if (np.isfinite(se_pl_s) and se_pl_s > 0) else float("nan")
            p_perm_s = float((1 + np.sum(np.abs(pls_arr) >= abs(tau_pool) - 1e-12)) / (len(pls_arr) + 1)) if len(pls_arr) else float("nan")
            fp_s = compute_ferman_pinto_inference(
                tau_tr=tau_pool,
                pre_rmspe_tr=rmspe_pool,
                placebo_taus=pls_arr,
                placebo_pre_rmspes=pls_r_arr,
                df_t_override=df_t_donors,
            )
            se_fp_s = fp_s.se_fp
            p_fp_t_s = fp_s.p_fp_t
            p_fp_perm_s = fp_s.p_fp_perm
            ci_lo_fp_s = fp_s.ci_low_fp
            ci_hi_fp_s = fp_s.ci_high_fp
            ci_lo_fp_perm_s = fp_s.ci_low_fp_perm
            ci_hi_fp_perm_s = fp_s.ci_high_fp_perm

    # Event-time dynamic ATT (e = -12..+18), skipping dropped partial launch months cleanly
    ev_rows: list[dict[str, Any]] = []
    for e in range(-12, 19):
        vals_e = []
        for i, tp in enumerate(t_pre_list):
            idx = int(tp) + e if e < 0 else int(post_starts[i]) + e
            if 0 <= idx < T and np.isfinite(gaps_u[i, idx]):
                vals_e.append(float(gaps_u[i, idx]))
        if vals_e:
            ev_rows.append(
                {
                    "event_month": int(e),
                    "mean_gap_sdid": float(np.mean(vals_e)),
                    "se_gap_sdid": float(np.std(vals_e, ddof=1) / np.sqrt(len(vals_e))) if len(vals_e) >= 2 else float("nan"),
                    "n_zones": int(len(vals_e)),
                }
            )
    ev_df = pd.DataFrame(ev_rows)
    ev_pre = ev_df[ev_df["event_month"] < 0]["mean_gap_sdid"].to_numpy(dtype=float)
    # Compute HonestDiD over cohort's actual mean post-treatment horizon (without cropping saved ev_df!)
    t_post_list = [max(1, T - int(ps)) for ps in post_starts]
    mean_t_post = max(1, int(round(float(np.mean(t_post_list)))))
    ev_post_full = np.zeros(mean_t_post, dtype=float)
    for e in range(mean_t_post):
        vals_e = []
        for i in range(n_tr):
            idx = int(post_starts[i]) + e
            if 0 <= idx < T and np.isfinite(gaps_u[i, idx]):
                vals_e.append(float(gaps_u[i, idx]))
        if vals_e:
            ev_post_full[e] = float(np.mean(vals_e))
    se_hd = (
        se_fp_s if (np.isfinite(se_fp_s) and se_fp_s > 0)
        else (fp.se_fp if (np.isfinite(fp.se_fp) and fp.se_fp > 0) else se_pl)
    )
    lam_ev = np.full(len(ev_pre), 1.0 / max(1, len(ev_pre)), dtype=float) if len(ev_pre) > 0 else None
    hd = compute_honestdid_rm_bounds(
        gap_series=np.concatenate([ev_pre, ev_post_full]),
        t_pre=len(ev_pre),
        tau_hat=tau_pool,
        se_tau=se_hd,
        lam=lam_ev,
        df_t=df_t_donors,
    )

    return {
        "tau_pooled": tau_pool,
        "tau_per_unit": tau_u,
        "pre_rmspe_per_unit": rmspe_u,
        "df_t_donors": df_t_donors,
        "unstrat_inference_method": unstrat_method,
        "strat_inference_method": strat_method,
        "inference_method": strat_method,
        "n_valid_perm_draws": n_valid_perm_draws,
        "n_target_perm_draws": int(n_placebo_cohorts),
        "se_placebo": se_pl,
        "p_value_t": p_t,
        "p_value_perm": p_perm,
        "se_fp": fp.se_fp,
        "p_fp_t": fp.p_fp_t,
        "p_fp_perm": fp.p_fp_perm,
        "ci_low_fp": fp.ci_low_fp,
        "ci_high_fp": fp.ci_high_fp,
        "ci_low_fp_perm": fp.ci_low_fp_perm,
        "ci_high_fp_perm": fp.ci_high_fp_perm,
        "se_placebo_strat": se_pl_s,
        "p_value_t_strat": p_t_s,
        "p_value_perm_strat": p_perm_s,
        "se_fp_strat": se_fp_s,
        "p_fp_t_strat": p_fp_t_s,
        "p_fp_perm_strat": p_fp_perm_s,
        "ci_low_fp_strat": ci_lo_fp_s,
        "ci_high_fp_strat": ci_hi_fp_s,
        "ci_low_fp_perm_strat": ci_lo_fp_perm_s,
        "ci_high_fp_perm_strat": ci_hi_fp_perm_s,
        "mean_placebo_strat": mean_pl_s,
        "stratification_scheme": strat_scheme,
        "honestdid_mbar_breakdown": hd.m_bar_breakdown,
        "event_time_df": ev_df,
    }


def run_leave_one_zone_out_staggered_sdid(
    Y_tr: np.ndarray,
    Y_co: np.ndarray,
    t_pre_list: Sequence[int],
    zone_ids: Sequence[str],
    treated_countries: Sequence[str],
    donor_countries: Sequence[str],
    subgroup: str,
    donor_pool: str,
    pollutant: str,
    n_placebo_cohorts: int = 500,
    seed: int = 2026,
    precomputed_donor_placebos: tuple[dict[Any, np.ndarray], dict[Any, np.ndarray]] | None = None,
    Y_co_by_cutoff: dict[str, np.ndarray] | None = None,
    slot_keys: Sequence[tuple[str, int, int | None]] | None = None,
    Y_tr_by_cutoff: dict[str, np.ndarray] | None = None,
    full_result: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Proper leave-one-zone-out re-estimation through `estimate_pooled_staggered_sdid`."""
    del precomputed_donor_placebos
    n_tr = len(zone_ids)
    n_co = Y_co.shape[0]

    full_res = full_result or estimate_pooled_staggered_sdid(
        Y_tr,
        Y_co,
        t_pre_list,
        n_placebo_cohorts=n_placebo_cohorts,
        seed=seed,
        treated_countries=treated_countries,
        donor_countries=donor_countries,
        Y_co_by_cutoff=Y_co_by_cutoff,
        slot_keys=slot_keys,
        Y_tr_by_cutoff=Y_tr_by_cutoff,
    )
    full_pct = float(100.0 * (np.exp(full_res["tau_pooled"]) - 1.0))

    def _row(dropped_zid: str, dropped_ctry: str, n_z: int, res: dict[str, Any]) -> dict[str, Any]:
        pct = float(100.0 * (np.exp(res["tau_pooled"]) - 1.0))
        return {
            "subgroup": subgroup,
            "donor_pool": donor_pool,
            "pollutant": pollutant,
            "primary_inference_method": "stratified_permutation",
            "inference_method": res["inference_method"],
            "unstrat_inference_method": res["unstrat_inference_method"],
            "primary_p_value": res["p_fp_perm_strat"],
            "df_t_donors": int(res["df_t_donors"]),
            "dropped_zone_id": dropped_zid,
            "dropped_country": dropped_ctry,
            "n_treated_zones": int(n_z),
            "n_never_treated_donors": int(n_co),
            "tau_pooled_log": res["tau_pooled"],
            "pct_pooled_log": pct,
            "delta_pct_vs_full": pct - full_pct,
            "se_placebo_log": res["se_placebo"],
            "p_value_t_log": res["p_value_t"],
            "p_value_perm_log": res["p_value_perm"],
            "se_fp_log": res["se_fp"],
            "p_fp_t_log": res["p_fp_t"],
            "p_fp_perm_log": res["p_fp_perm"],
            "se_placebo_strat_log": res["se_placebo_strat"],
            "p_value_t_strat_log": res["p_value_t_strat"],
            "p_value_perm_strat_log": res["p_value_perm_strat"],
            "se_fp_strat_log": res["se_fp_strat"],
            "p_fp_t_strat_log": res["p_fp_t_strat"],
            "p_fp_perm_strat_log": res["p_fp_perm_strat"],
            "ci_low_fp_perm_strat_log": res["ci_low_fp_perm_strat"],
            "ci_high_fp_perm_strat_log": res["ci_high_fp_perm_strat"],
            "mean_placebo_strat_log": res["mean_placebo_strat"],
            "stratification_scheme": res["stratification_scheme"],
            "honestdid_mbar_breakdown_log": res["honestdid_mbar_breakdown"],
        }

    out_rows = [_row("NONE_FULL_SAMPLE", "NONE", n_tr, full_res)]
    for drop_i in range(n_tr):
        keep = [k for k in range(n_tr) if k != drop_i]
        sub_tr_by_cut = (
            {c: mat[keep] for c, mat in Y_tr_by_cutoff.items()}
            if Y_tr_by_cutoff is not None
            else None
        )
        r_i = estimate_pooled_staggered_sdid(
            Y_tr[keep],
            Y_co,
            [t_pre_list[k] for k in keep],
            n_placebo_cohorts=n_placebo_cohorts,
            seed=seed,
            treated_countries=[treated_countries[k] for k in keep],
            donor_countries=donor_countries,
            Y_co_by_cutoff=Y_co_by_cutoff,
            slot_keys=[slot_keys[k] for k in keep] if slot_keys is not None else None,
            Y_tr_by_cutoff=sub_tr_by_cut,
        )
        out_rows.append(_row(str(zone_ids[drop_i]), str(treated_countries[drop_i]), len(keep), r_i))
    return out_rows


# ---------------------------------------------------------------------------
# Master Pipeline: City-Specific + Pooled Staggered SDID & MC-NNM
# ---------------------------------------------------------------------------


def run_staggered_european_lez_pipeline(
    n_boot_stage12: int = 250,
    pooled_only: bool = False,
    spatial_scopes: Sequence[str] = SPATIAL_SCOPES,
) -> dict[str, pd.DataFrame]:
    """Run full Wave 1B polygon-clipped multi-treated staggered European LEZ/CAZ pipeline (Contracts C1/C2/C4)."""
    del pooled_only  # Full multi-scope polygon-clipped run shares donor caches across scopes.
    # 1. Load never-treated donor pools (pan-EU + Western/Northern-EU + national UK)
    uk_donors = ingest_uk_donors()
    fr_donors = ingest_fr_donors()
    nl_donors = ingest_nl_donors()
    eu_donors = _attach_no2_nox_ratio(ingest_eu_donors())
    wn_extra = _attach_no2_nox_ratio(ingest_western_northern_eu_extra_donors())

    uk_donors = uk_donors[uk_donors["city"].isin(UK_DONOR_CITIES.keys())].copy()
    uk_donors_pure = uk_donors[~uk_donors["city"].isin(UK_DEFRA_CAP_FLAGGED_CITIES)].copy()
    nl_donors_urban = nl_donors[
        nl_donors["city"].isin(NL_DONOR_CITIES.keys())
        & (~nl_donors["city"].isin(NL_URBAN_EXCLUDED_CITIES))
        & (~nl_donors["city"].isin(NL_ROTTERDAM_RING_CITIES))
        & (nl_donors["site_class"].isin(["roadside_kerbside", "urban_background"]))
        & (pd.to_datetime(nl_donors["date"]) <= "2024-12-31")
    ].copy()

    common_cols = [
        "date", "city", "city_label", "country", "station_id", "site_class",
        "no2_ug_m3", "nox_ug_m3", "no_ug_m3", "no2_nox_ratio", "pm25_ug_m3", "pm10_ug_m3",
        *DEFAULT_WEATHER_COLS,
    ]

    def _align(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["date"] = pd.to_datetime(out["date"])
        for c in common_cols:
            if c not in out.columns:
                out[c] = np.nan
        return out[common_cols]

    don_pan_eu_2025 = pd.concat([_align(uk_donors_pure), _align(eu_donors), _align(wn_extra)], ignore_index=True)
    don_pan_eu_2024 = pd.concat(
        [
            _align(uk_donors_pure[pd.to_datetime(uk_donors_pure["date"]) <= "2024-12-31"]),
            _align(fr_donors[pd.to_datetime(fr_donors["date"]) <= "2024-12-31"]),
            _align(nl_donors_urban),
            _align(eu_donors[pd.to_datetime(eu_donors["date"]) <= "2024-12-31"]),
            _align(wn_extra[pd.to_datetime(wn_extra["date"]) <= "2024-12-31"]),
        ],
        ignore_index=True,
    )
    don_wn_eu_2025 = don_pan_eu_2025[don_pan_eu_2025["country"].isin(WESTERN_NORTHERN_EU_COUNTRIES)].copy()
    don_wn_eu_2024 = don_pan_eu_2024[don_pan_eu_2024["country"].isin(WESTERN_NORTHERN_EU_COUNTRIES)].copy()

    # 2. Ingest treated UK CAZ/LEZ (8 cities) + continental EU LEZ (5 cities) + Wave 1B added inside/ring controls
    uk_caz_df = ingest_uk_caz_treated()
    eu_lez_base_df = ingest_eu_treated_lez()
    lyon_extra_df, _, _ = ingest_extra_treated_and_ring_v2()
    eu_lez_clipped_df = (
        pd.concat([eu_lez_base_df, lyon_extra_df], ignore_index=True).drop_duplicates(subset=["city", "station_id", "date"])
        if not lyon_extra_df.empty
        else eu_lez_base_df.copy()
    )
    tags_df = load_all_station_polygon_tags()

    # 3. Load core 5 benchmark treated city panels (London W1/W2/W3, Paris, Amsterdam)
    lon_panel = _attach_no2_nox_ratio(apply_audit_cleaning(pd.read_parquet(DATA_PROCESSED_DIR / "london_multiwave_panel.parquet")))
    mp_panel = _attach_no2_nox_ratio(apply_audit_cleaning(pd.read_parquet(DATA_PROCESSED_DIR / "multipollutant_panel.parquet")))
    par_w = fetch_nasa_power_daily("paris_treated", lat=48.8566, lon=2.3522, start_date="2018-01-01", end_date="2024-12-31")
    ams_w = fetch_nasa_power_daily("amsterdam_treated", lat=52.3676, lon=4.9041, start_date="2019-01-01", end_date="2024-12-31")

    par_in = (
        mp_panel[(mp_panel["city"] == "paris") & (mp_panel["signed_dist_km"] < 0.0)]
        .drop(columns=[c for c in DEFAULT_WEATHER_COLS if c in mp_panel.columns], errors="ignore")
        .merge(par_w, on="date", how="inner")
    )
    par_in["city"] = "paris_inside"
    par_in["country"] = "FR"

    ams_in = (
        mp_panel[(mp_panel["city"] == "amsterdam") & (mp_panel["signed_dist_km"] < 0.0) & (pd.to_datetime(mp_panel["date"]) <= "2024-12-31")]
        .drop(columns=[c for c in DEFAULT_WEATHER_COLS if c in mp_panel.columns], errors="ignore")
        .merge(ams_w, on="date", how="inner")
    )
    ams_in["city"] = "amsterdam_inside"
    ams_in["country"] = "NL"

    lon_c = lon_panel[lon_panel["wave_zone"] == "central_2019"].copy()
    lon_c["city"] = "london_central_2019"
    lon_c["country"] = "GB"
    lon_i = lon_panel[lon_panel["wave_zone"] == "inner_2021"].copy()
    lon_i["city"] = "london_inner_2021"
    lon_i["country"] = "GB"
    lon_o = lon_panel[lon_panel["wave_zone"] == "outer_2023"].copy()
    lon_o["city"] = "london_outer_2023"
    lon_o["country"] = "GB"

    W3_ANTIC = ("2022-11", "2022-12", "2023-01", "2023-02", "2023-03", "2023-04", "2023-05", "2023-06", "2023-07", "2023-08")

    def _build_episodes(eu_src_df: pd.DataFrame) -> list[dict[str, Any]]:
        eps: list[dict[str, Any]] = [
            {
                "zone_id": "london_wave1_central", "city_key": "london_central_2019", "city_label": "London Wave 1 Central ULEZ",
                "country": "GB", "enforcement_date": "2019-04-08", "pre_cutoff": "2019-04-01",
                "win_start": "2018-01-01", "win_end": "2020-02-29", "exclude_months": (),
                "target_fleet_scope": "cars_and_vans_class_D", "includes_private_cars": True, "enforcement_type": "anpr_camera",
                "is_core_paper1": True, "df": lon_c, "don_eu": don_pan_eu_2024, "don_wn": don_wn_eu_2024, "don_nat": uk_donors,
            },
            {
                "zone_id": "london_wave2_inner", "city_key": "london_inner_2021", "city_label": "London Wave 2 Inner ULEZ",
                "country": "GB", "enforcement_date": "2021-10-25", "pre_cutoff": "2021-10-01",
                "win_start": "2020-07-01", "win_end": "2023-08-28", "exclude_months": (),
                "target_fleet_scope": "cars_and_vans_class_D", "includes_private_cars": True, "enforcement_type": "anpr_camera",
                "is_core_paper1": True, "df": lon_i, "don_eu": don_pan_eu_2024, "don_wn": don_wn_eu_2024, "don_nat": uk_donors,
            },
            {
                "zone_id": "london_wave3_outer", "city_key": "london_outer_2023", "city_label": "London Wave 3 Outer ULEZ",
                "country": "GB", "enforcement_date": "2023-08-29", "pre_cutoff": "2022-11-01",
                "win_start": "2021-11-01", "win_end": "2025-09-30", "exclude_months": W3_ANTIC,
                "target_fleet_scope": "cars_and_vans_class_D", "includes_private_cars": True, "enforcement_type": "anpr_camera",
                "is_core_paper1": True, "df": lon_o, "don_eu": don_pan_eu_2025, "don_wn": don_wn_eu_2025, "don_nat": uk_donors,
            },
            {
                "zone_id": "paris_critair4_2021", "city_key": "paris_inside", "city_label": "Paris ZFE-m Crit'Air 4 (Pre-Olympics)",
                "country": "FR", "enforcement_date": "2021-06-01", "pre_cutoff": "2021-06-01",
                "win_start": "2018-01-01", "win_end": "2023-12-31", "exclude_months": (),
                "target_fleet_scope": "cars_and_vans_zfe", "includes_private_cars": True, "enforcement_type": "manual_sticker",
                "is_core_paper1": True, "df": par_in, "don_eu": don_pan_eu_2024, "don_wn": don_wn_eu_2024, "don_nat": fr_donors,
            },
            {
                "zone_id": "amsterdam_euro6_2022", "city_key": "amsterdam_inside", "city_label": "Amsterdam Euro 6+ HGV Milieuzone",
                "country": "NL", "enforcement_date": "2022-01-01", "pre_cutoff": "2022-01-01",
                "win_start": "2019-01-01", "win_end": "2024-12-31", "exclude_months": (),
                "target_fleet_scope": "hgv_only", "includes_private_cars": False, "enforcement_type": "anpr_camera",
                "is_core_paper1": True, "df": ams_in, "don_eu": don_pan_eu_2024, "don_wn": don_wn_eu_2024, "don_nat": nl_donors_urban,
            },
        ]
        for cid, info in UK_CAZ_TREATED_CITIES.items():
            sub_c = uk_caz_df[uk_caz_df["city"] == cid].copy()
            if sub_c.empty:
                continue
            is_2025 = info["win_end"].startswith("2025")
            eps.append(
                {
                    "zone_id": cid, "city_key": cid, "city_label": info["label"],
                    "country": "GB", "enforcement_date": info["enforcement_date"], "pre_cutoff": info["pre_cutoff"],
                    "win_start": info["win_start"], "win_end": info["win_end"], "exclude_months": info.get("exclude_months", ()),
                    "target_fleet_scope": info["target_fleet_scope"], "includes_private_cars": bool(info["includes_private_cars"]),
                    "enforcement_type": info["enforcement_type"], "is_core_paper1": False,
                    "df": sub_c,
                    "don_eu": don_pan_eu_2025 if is_2025 else don_pan_eu_2024,
                    "don_wn": don_wn_eu_2025 if is_2025 else don_wn_eu_2024,
                    "don_nat": uk_donors,
                }
            )
        for cid, info in EU_TREATED_LEZ_CITIES.items():
            sub_c = eu_src_df[eu_src_df["city"] == cid].copy()
            if sub_c.empty:
                continue
            eps.append(
                {
                    "zone_id": cid, "city_key": cid, "city_label": info["label"],
                    "country": info["country"], "enforcement_date": info["enforcement_date"], "pre_cutoff": info["pre_cutoff"],
                    "win_start": info["win_start"], "win_end": info["win_end"], "exclude_months": (),
                    "target_fleet_scope": info["target_fleet_scope"], "includes_private_cars": bool(info["includes_private_cars"]),
                    "enforcement_type": info["enforcement_type"], "is_core_paper1": False,
                    "df": sub_c,
                    "don_eu": don_pan_eu_2024,
                    "don_wn": don_wn_eu_2024,
                    "don_nat": None,
                }
            )
        mad_df = eu_src_df[eu_src_df["city"] == "lez_madrid"].copy()
        if not mad_df.empty:
            mad_c = mad_df.copy()
            mad_c["city"] = "lez_madrid_central"
            eps.append(
                {
                    "zone_id": "lez_madrid_central_2018", "city_key": "lez_madrid_central",
                    "city_label": "Madrid Central LEZ (Nov 2018)",
                    "country": "ES", "enforcement_date": "2018-11-30", "pre_cutoff": "2018-11-01",
                    "win_start": "2018-01-01", "win_end": "2020-02-29", "exclude_months": (),
                    "target_fleet_scope": "cars_and_vans_lez", "includes_private_cars": True,
                    "enforcement_type": "anpr_camera", "is_core_paper1": False,
                    "df": mad_c,
                    "don_eu": don_pan_eu_2024,
                    "don_wn": don_wn_eu_2024,
                    "don_nat": None,
                }
            )
        return eps

    episodes_unclipped = _build_episodes(eu_lez_base_df)
    episodes_enriched = _build_episodes(eu_lez_clipped_df)

    clip_audit_df = build_polygon_clip_audit_table(episodes_enriched, tags_df)
    non_aurn_df = audit_uk_non_aurn_caz_monitors()

    clip_map = clip_audit_df.set_index("zone_id").to_dict("index")
    inv_rows: list[dict[str, Any]] = []
    for ep in episodes_enriched:
        gdf = ep["df"]
        sc_c = gdf.groupby("site_class")["station_id"].nunique().to_dict()
        ca = clip_map.get(ep["zone_id"], {})
        inv_rows.append(
            {
                "zone_id": ep["zone_id"],
                "city_label": ep["city_label"],
                "country": ep["country"],
                "enforcement_date": ep["enforcement_date"],
                "window": f"{ep['win_start']}..{ep['win_end']}",
                "target_fleet_scope": ep["target_fleet_scope"],
                "includes_private_cars": ep["includes_private_cars"],
                "enforcement_type": ep["enforcement_type"],
                "is_core_paper1": ep["is_core_paper1"],
                "n_stations_total": int(gdf["station_id"].nunique()),
                "n_stations_inside_polygon": int(ca.get("n_inside", gdf["station_id"].nunique())),
                "n_stations_inside_50m": int(ca.get("n_inside_plus_50m", gdf["station_id"].nunique())),
                "zero_inside_flag": bool(ca.get("zero_inside_flag", False)),
                "n_roadside": int(sc_c.get("roadside_kerbside", 0)),
                "n_background": int(sc_c.get("urban_background", 0)),
                "n_roadside_inside": int(ca.get("n_roadside_inside", sc_c.get("roadside_kerbside", 0))),
                "n_background_inside": int(ca.get("n_background_inside", sc_c.get("urban_background", 0))),
                "n_days_no2": int(gdf["no2_ug_m3"].notna().sum()),
                "n_days_no": int(gdf["no_ug_m3"].notna().sum()) if "no_ug_m3" in gdf.columns else 0,
                "n_days_o3": int(gdf["o3_ug_m3"].notna().sum()) if "o3_ug_m3" in gdf.columns else 0,
                "mean_no2_ug_m3": float(gdf["no2_ug_m3"].mean()),
            }
        )
    inv_df = pd.DataFrame(inv_rows)

    norm_cache: dict[tuple[Any, ...], pd.DataFrame] = {}
    pooled_donor_piv_cache: dict[tuple[str, str, str], pd.DataFrame] = {}

    def _get_st(df_obj: pd.DataFrame, tag: str, poll: str, pre_c: str, ws: str, we: str, req_m: tuple[str, ...], log_s: bool, sc_f: str | None) -> pd.DataFrame:
        k = (tag, poll, pre_c, ws, we, req_m, log_s)
        if k not in norm_cache:
            norm_cache[k] = _weather_normalize_station_monthly(
                df=df_obj, pollutant=poll, pre_cutoff_date=pre_c, win_start=ws, win_end=we,
                required_months=req_m, log_scale=log_s, site_class_filter=None,
                strict_100pct_balance=True, max_workers=12,
            )
        base = norm_cache[k]
        if base.empty or sc_f is None:
            return base
        return base[base["site_class"] == sc_f].copy()

    all_zone_rows: list[dict[str, Any]] = []
    all_pooled_rows: list[dict[str, Any]] = []
    all_ev_frames: list[pd.DataFrame] = []
    all_loo_rows: list[dict[str, Any]] = []
    all_enf_rows: list[dict[str, Any]] = []
    mc_zone_map: dict[tuple[str, str, str, str], float] = {}

    pooled_start, pooled_end = "2019-01-01", "2024-12-31"
    pooled_months = [str(p) for p in pd.period_range(pooled_start, pooled_end, freq="M")]
    pooled_m_set = set(pooled_months)
    pooled_m_tuple = tuple(pooled_months)

    for scope in spatial_scopes:
        assert scope in SPATIAL_SCOPES, f"Unsupported spatial_scope: {scope!r}"
        base_eps = episodes_unclipped if scope == "citywide_unclipped" else episodes_enriched
        episodes_sc: list[dict[str, Any]] = []
        for ep in base_eps:
            ep_c = dict(ep)
            ep_c["df"] = filter_episode_df_by_spatial_scope(
                ep["df"], ep["zone_id"], scope, tags_df, is_core_paper1=bool(ep["is_core_paper1"])
            )
            episodes_sc.append(ep_c)

        print(f"\n[staggered] === SPATIAL SCOPE: {scope} ({len(episodes_sc)} episodes) ===", flush=True)

        for idx_e, ep in enumerate(episodes_sc, start=1):
            zid = ep["zone_id"]
            ckey = ep["city_key"]
            enf_date = ep["enforcement_date"]
            pre_c = ep["pre_cutoff"]
            ws, we = ep["win_start"], ep["win_end"]
            excl_m = ep["exclude_months"]
            req_m = tuple(_expected_months(ws, we, enf_date, exclude_months=excl_m))

            pools = [
                ("pan_european_urban_non_lez", ep["don_eu"], f"eu_{id(ep['don_eu'])}"),
                ("western_northern_eu_non_lez", ep["don_wn"], f"wn_{id(ep['don_wn'])}"),
            ]
            if ep["don_nat"] is not None:
                pools.append(("national_non_lez", ep["don_nat"], f"nat_{id(ep['don_nat'])}"))

            if ep["df"].empty:
                for pool_tag, _, _ in pools:
                    all_zone_rows.append(
                        {
                            "spatial_scope": scope,
                            "zero_inside_flag": True,
                            "zone_id": zid,
                            "city_label": ep["city_label"],
                            "country": ep["country"],
                            "enforcement_date": enf_date,
                            "window": f"{ws}..{we}",
                            "target_fleet_scope": ep["target_fleet_scope"],
                            "includes_private_cars": bool(ep["includes_private_cars"]),
                            "enforcement_type": ep["enforcement_type"],
                            "is_core_paper1": bool(ep["is_core_paper1"]),
                            "donor_pool": pool_tag,
                            "pollutant": "no2_ug_m3",
                            "site_class": "all_sites",
                            "primary_inference_method": "zero_inside_stations",
                            "primary_p_value": float("nan"),
                            "perm_ci_95_achievable": False,
                            "n_treated_stations": 0,
                            "n_donors": 0,
                            "t_pre_months": 0,
                            "t_post_months": 0,
                            "pre_treated_mean_ug_m3": float("nan"),
                            "tau_sdid_log": float("nan"),
                            "pct_sdid_log": float("nan"),
                        }
                    )
                continue

            print(f"  [staggered/{scope}] ({idx_e}/{len(episodes_sc)}) {zid} ({ep['country']}, {enf_date}, n_st={ep['df']['station_id'].nunique()})...", flush=True)
            tr_tag = f"tr_{zid}" if ep["is_core_paper1"] else f"tr_{scope}_{zid}"

            for poll in ("no2_ug_m3", "no_ug_m3", "nox_ug_m3"):
                sc_list = [("all_sites", None), ("roadside_kerbside", "roadside_kerbside")] if poll in ("no2_ug_m3", "no_ug_m3") else [("all_sites", None)]
                for sc_lbl, sc_filt in sc_list:
                    tr_st_log = _get_st(ep["df"], tr_tag, poll, pre_c, ws, we, req_m, True, sc_filt)
                    tr_st_lvl = _get_st(ep["df"], tr_tag, poll, pre_c, ws, we, req_m, False, sc_filt)
                    if tr_st_log.empty or tr_st_lvl.empty:
                        continue
                    tr_rd_sh = (
                        float((tr_st_log.drop_duplicates("station_id")["site_class"] == "roadside_kerbside").mean())
                        if sc_lbl == "all_sites"
                        else None
                    )
                    tr_m_log = _aggregate_site_type_matched_city_monthly(tr_st_log, target_roadside_share=None)
                    tr_m_lvl = _aggregate_site_type_matched_city_monthly(tr_st_lvl, target_roadside_share=None)
                    tr_n_st = float(tr_st_log["station_id"].nunique())
                    tr_bal_sids = set(tr_st_log["station_id"].unique())
                    tr_daily_bal = ep["df"][ep["df"]["station_id"].isin(tr_bal_sids)]

                    for pool_tag, don_df, don_tag in pools:
                        dn_st_log = _get_st(don_df, don_tag, poll, pre_c, ws, we, req_m, True, sc_filt)
                        dn_st_lvl = _get_st(don_df, don_tag, poll, pre_c, ws, we, req_m, False, sc_filt)
                        if dn_st_log.empty or dn_st_lvl.empty:
                            continue
                        dn_m_log = _aggregate_site_type_matched_city_monthly(dn_st_log, target_roadside_share=tr_rd_sh)
                        dn_m_lvl = _aggregate_site_type_matched_city_monthly(dn_st_lvl, target_roadside_share=tr_rd_sh)

                        b_log = _build_balanced_matrix(tr_m_log, ckey, dn_m_log, enf_date, exclude_months=excl_m, require_full_balance=True)
                        b_lvl = _build_balanced_matrix(tr_m_lvl, ckey, dn_m_lvl, enf_date, exclude_months=excl_m, require_full_balance=True)
                        if b_log is None or b_lvl is None:
                            continue
                        Y_co_log, y_tr_log, d_names, months, t_pre = b_log
                        Y_co_lvl, y_tr_lvl, lvl_d, _, t_pre_lvl = b_lvl
                        if lvl_d != d_names:
                            imap = {d: i for i, d in enumerate(lvl_d)}
                            keep_i = [i for i, d in enumerate(d_names) if d in imap]
                            if len(keep_i) < 3:
                                continue
                            d_names = [d_names[i] for i in keep_i]
                            Y_co_log = Y_co_log[keep_i]
                            Y_co_lvl = Y_co_lvl[[imap[d] for d in d_names]]

                        dn_n_st_map = dn_st_log.groupby("city")["station_id"].nunique().to_dict()
                        co_n_st = np.array([float(dn_n_st_map.get(d, 1)) for d in d_names], dtype=float)

                        try:
                            sd_log = run_sdid_inference(
                                Y_co_log, y_tr_log, t_pre=t_pre, k_match=min(5, len(d_names)),
                                n_stations_tr=tr_n_st, n_stations_co=co_n_st,
                            )
                            sd_lvl = run_sdid_inference(
                                Y_co_lvl, y_tr_lvl, t_pre=t_pre_lvl, k_match=min(5, len(d_names)),
                                n_stations_tr=tr_n_st, n_stations_co=co_n_st,
                            )
                        except Exception:
                            continue

                        dn_bal_sids = set(dn_st_log[dn_st_log["city"].isin(d_names)]["station_id"].unique())
                        dn_daily_bal = don_df[don_df["station_id"].isin(dn_bal_sids)]
                        b_res = compute_stage12_block_bootstrap(
                            tr_daily=tr_daily_bal, don_daily=dn_daily_bal,
                            treated_key=ckey, donor_keys=d_names, pollutant=poll,
                            enf_date=enf_date, pre_cutoff_date=pre_c, keep_months=months,
                            log_scale=True, n_boot=n_boot_stage12, max_workers=8, tau_obs=sd_log.tau_sdid,
                            target_roadside_share=tr_rd_sh,
                        )

                        pre_mean = float(np.mean(y_tr_lvl[:t_pre]))
                        pct_log = float(100.0 * (np.exp(sd_log.tau_sdid) - 1.0))

                        all_zone_rows.append(
                            {
                                "spatial_scope": scope,
                                "zero_inside_flag": False,
                                "zone_id": zid,
                                "city_label": ep["city_label"],
                                "country": ep["country"],
                                "enforcement_date": enf_date,
                                "window": f"{ws}..{we}",
                                "target_fleet_scope": ep["target_fleet_scope"],
                                "includes_private_cars": bool(ep["includes_private_cars"]),
                                "enforcement_type": ep["enforcement_type"],
                                "is_core_paper1": bool(ep["is_core_paper1"]),
                                "donor_pool": pool_tag,
                                "pollutant": poll,
                                "site_class": sc_lbl,
                                "primary_inference_method": "ferman_pinto_perm",
                                "primary_p_value": sd_log.p_fp_perm,
                                "perm_ci_95_achievable": bool(sd_log.perm_ci_95_achievable),
                                "n_treated_stations": int(tr_n_st),
                                "n_donors": int(sd_log.n_donors),
                                "t_pre_months": int(sd_log.t_pre),
                                "t_post_months": int(sd_log.t_post),
                                "pre_treated_mean_ug_m3": pre_mean,
                                "tau_sdid_log": sd_log.tau_sdid,
                                "pct_sdid_log": pct_log,
                                "se_placebo_log": sd_log.se_placebo,
                                "se_fp_log": sd_log.se_fp,
                                "p_fp_t_log": sd_log.p_fp_t,
                                "p_fp_perm_log": sd_log.p_fp_perm,
                                "p_fp_size_perm_log": sd_log.p_fp_size_perm,
                                "ci_low_fp_log": sd_log.ci_low_fp,
                                "ci_high_fp_log": sd_log.ci_high_fp,
                                "ci_low_fp_perm_log": sd_log.ci_low_fp_perm,
                                "ci_high_fp_perm_log": sd_log.ci_high_fp_perm,
                                "se_stage12_boot_log": b_res.se_boot,
                                "p_stage12_boot_log": b_res.p_boot_empirical,
                                "n_boot_draws": int(b_res.n_boot_ok),
                                "ci_low_stage12_boot_log": b_res.ci_low_95,
                                "ci_high_stage12_boot_log": b_res.ci_high_95,
                                "p_conformal_cwz_log": sd_log.p_conformal_cwz,
                                "cwz_adf_p_log": sd_log.cwz_adf_p,
                                "cwz_ar1_rho_log": sd_log.cwz_ar1_rho,
                                "cwz_stationary_ok_log": bool(sd_log.cwz_stationary_ok),
                                "max_lambda_weight_log": sd_log.max_lambda_weight,
                                "pre_rmspe_sdid_log": sd_log.pre_rmspe_sdid,
                                "honestdid_mbar_breakdown_log": sd_log.honestdid_mbar_breakdown,
                                "tau_sdid_ug_m3": sd_lvl.tau_sdid,
                                "se_fp_ug_m3": sd_lvl.se_fp,
                                "p_fp_t_ug_m3": sd_lvl.p_fp_t,
                                "p_fp_perm_ug_m3": sd_lvl.p_fp_perm,
                            }
                        )

        staggered_eps = [
            ep for ep in episodes_sc
            if "2020-01-01" <= ep["enforcement_date"] <= "2023-09-01" and not ep["df"].empty
        ]
        tr_vec_cache: dict[tuple[str, str, str], tuple[np.ndarray, int] | None] = {}

        def _get_treated_vec_at_cutoff(ep: dict[str, Any], poll: str, cutoff_str: str) -> tuple[np.ndarray, int] | None:
            ck = (str(ep["zone_id"]), poll, cutoff_str)
            if ck not in tr_vec_cache:
                ep_end = min(pooled_end, str(ep["win_end"])) if str(ep["zone_id"]) == "lez_madrid" else pooled_end
                ep_months = [m for m in pooled_months if m <= ep_end[:7]]
                end_idx = len(ep_months)
                tr_st = _weather_normalize_station_monthly(
                    df=ep["df"], pollutant=poll, pre_cutoff_date=cutoff_str,
                    win_start=pooled_start, win_end=ep_end, required_months=tuple(ep_months),
                    log_scale=True, site_class_filter=None, strict_100pct_balance=True, max_workers=4,
                )
                if tr_st.empty:
                    tr_vec_cache[ck] = None
                else:
                    tr_m = tr_st.groupby("ym")["y_wn"].mean()
                    if not set(ep_months).issubset(set(tr_m.index)):
                        tr_vec_cache[ck] = None
                    else:
                        vec_sub = tr_m.loc[ep_months].to_numpy(dtype=float)
                        if not np.all(np.isfinite(vec_sub)):
                            tr_vec_cache[ck] = None
                        else:
                            full_vec = np.full(len(pooled_months), np.nan, dtype=float)
                            full_vec[:end_idx] = vec_sub
                            tr_vec_cache[ck] = (full_vec, end_idx)
            return tr_vec_cache[ck]

        for poll in ("no2_ug_m3", "no_ug_m3"):
            tr_vecs: list[np.ndarray] = []
            tr_tps: list[int] = []
            tr_drops: list[int | None] = []
            tr_ends: list[int] = []
            tr_cutoffs: list[str] = []
            tr_meta: list[dict[str, Any]] = []

            for ep in staggered_eps:
                res_v = _get_treated_vec_at_cutoff(ep, poll, str(ep["pre_cutoff"]))
                if res_v is None:
                    continue
                vec, end_idx = res_v
                enf_ts = pd.Timestamp(ep["enforcement_date"])
                enf_ym = enf_ts.to_period("M").strftime("%Y-%m")
                tp = sum(1 for m in pooled_months[:end_idx] if m < enf_ym)
                drop_idx = pooled_months.index(enf_ym) if (enf_ts.day > 1 and enf_ym in pooled_m_set) else None
                n_post_full = end_idx - tp - (1 if drop_idx is not None else 0)
                if tp < 6 or n_post_full < 6:
                    continue
                tr_vecs.append(vec)
                tr_tps.append(tp)
                tr_drops.append(drop_idx)
                tr_ends.append(end_idx)
                tr_cutoffs.append(str(ep["pre_cutoff"]))
                tr_meta.append(ep)

            if len(tr_vecs) < 6:
                continue

            Y_tr_all = np.vstack(tr_vecs)
            n_tr_tot = Y_tr_all.shape[0]
            tr_countries_all = [str(m["country"]) for m in tr_meta]
            tr_zones_all = [str(m["zone_id"]) for m in tr_meta]
            tr_slots_all: list[tuple[str, int, int | None, int]] = [
                (c, tp, dr, en) for c, tp, dr, en in zip(tr_cutoffs, tr_tps, tr_drops, tr_ends)
            ]
            unique_cutoffs = sorted(set(tr_cutoffs))
            dedup_idxs = [i for i, m in enumerate(tr_meta) if str(m["zone_id"]) != "london_wave3_outer"]

            for pool_name, don_pool_df in [
                ("pan_european_urban_non_lez", don_pan_eu_2024),
                ("western_northern_eu_non_lez", don_wn_eu_2024),
            ]:
                city_country_map = don_pool_df.drop_duplicates("city").set_index("city")["country"].to_dict()

                piv_by_cutoff: dict[str, pd.DataFrame] = {}
                for cut in unique_cutoffs:
                    dck = (pool_name, poll, cut)
                    if dck not in pooled_donor_piv_cache:
                        dn_st_c = _weather_normalize_station_monthly(
                            df=don_pool_df, pollutant=poll, pre_cutoff_date=cut,
                            win_start=pooled_start, win_end=pooled_end, required_months=pooled_m_tuple,
                            log_scale=True, site_class_filter=None, strict_100pct_balance=True, max_workers=6,
                        )
                        if not dn_st_c.empty:
                            dn_m_c = dn_st_c.groupby(["city", "ym"], as_index=False)["y_wn"].mean()
                            pooled_donor_piv_cache[dck] = dn_m_c.pivot(index="city", columns="ym", values="y_wn")[pooled_months].dropna(axis=0)
                        else:
                            pooled_donor_piv_cache[dck] = pd.DataFrame()
                    piv_c = pooled_donor_piv_cache[dck]
                    if len(piv_c) >= 10:
                        piv_by_cutoff[cut] = piv_c

                if len(piv_by_cutoff) != len(unique_cutoffs):
                    continue

                common_donors = sorted(set.intersection(*(set(p.index) for p in piv_by_cutoff.values())))
                if len(common_donors) < 10:
                    continue

                Y_co_by_cutoff: dict[str, np.ndarray] = {
                    cut: piv_by_cutoff[cut].loc[common_donors, pooled_months].to_numpy(dtype=float)
                    for cut in unique_cutoffs
                }
                Y_co_ref = Y_co_by_cutoff[unique_cutoffs[0]]
                don_countries_all = [str(city_country_map[c]) for c in common_donors]
                n_co_tot = len(common_donors)

                Y_tr_all_by_cutoff: dict[str, np.ndarray] = {}
                for cut in unique_cutoffs:
                    rows_c: list[np.ndarray] = []
                    for gi in range(n_tr_tot):
                        rv_c = _get_treated_vec_at_cutoff(tr_meta[gi], poll, cut)
                        rows_c.append(rv_c[0] if rv_c is not None else Y_tr_all[gi])
                    Y_tr_all_by_cutoff[cut] = np.vstack(rows_c)

                subgroups: list[tuple[str, list[int], bool]] = [
                    ("all_staggered_zones_no_london_dup", dedup_idxs, True),
                    ("all_staggered_zones_incl_both_london", list(range(n_tr_tot)), False),
                    ("private_car_ban_zones", [i for i in dedup_idxs if tr_meta[i]["includes_private_cars"]], True),
                    ("commercial_hgv_only_zones", [i for i in dedup_idxs if not tr_meta[i]["includes_private_cars"]], True),
                    ("anpr_camera_enforced", [i for i in dedup_idxs if tr_meta[i]["enforcement_type"] == "anpr_camera"], True),
                    ("uk_caz_and_ulez_only", [i for i in dedup_idxs if tr_meta[i]["country"] == "GB"], True),
                    ("continental_eu_lez_only", [i for i in dedup_idxs if tr_meta[i]["country"] != "GB"], True),
                ]
                sg_sdid_cache: dict[str, dict[str, Any]] = {}

                for sg_name, idxs, is_prim_sg in subgroups:
                    if len(idxs) < 3:
                        continue
                    Y_tr_sg = Y_tr_all[idxs]
                    Y_tr_sg_by_cut = {cut: mat[idxs] for cut, mat in Y_tr_all_by_cutoff.items()}
                    tps_sg = [tr_tps[i] for i in idxs]
                    drops_sg = [tr_drops[i] for i in idxs]
                    ends_sg = [tr_ends[i] for i in idxs]
                    slots_sg = [tr_slots_all[i] for i in idxs]
                    zones_sg = [tr_zones_all[i] for i in idxs]
                    countries_sg = [tr_countries_all[i] for i in idxs]

                    st_res = estimate_pooled_staggered_sdid(
                        Y_tr_sg, Y_co_ref, tps_sg, n_placebo_cohorts=500, seed=2026,
                        treated_countries=countries_sg, donor_countries=don_countries_all,
                        Y_co_by_cutoff=Y_co_by_cutoff,
                        slot_keys=slots_sg,
                        Y_tr_by_cutoff=Y_tr_sg_by_cut,
                    )
                    sg_sdid_cache[sg_name] = st_res

                    all_pooled_rows.append(
                        {
                            "spatial_scope": scope,
                            "estimator": "staggered_cohort_sdid",
                            "subgroup": sg_name,
                            "is_primary_subgroup": bool(is_prim_sg),
                            "london_deduplicated": bool("london_wave3_outer" not in zones_sg),
                            "stage1_cutoff_symmetry": "exact_per_zone_symmetric_cutoff_and_partial_month_dropped",
                            "donor_pool": pool_name,
                            "pollutant": poll,
                            "primary_inference_method": "stratified_permutation",
                            "inference_method": st_res["inference_method"],
                            "unstrat_inference_method": st_res["unstrat_inference_method"],
                            "n_valid_perm_draws": int(st_res["n_valid_perm_draws"]),
                            "n_target_perm_draws": int(st_res["n_target_perm_draws"]),
                            "primary_p_value": st_res["p_fp_perm_strat"],
                            "df_t_donors": int(st_res["df_t_donors"]),
                            "n_treated_zones": int(len(idxs)),
                            "n_never_treated_donors": int(n_co_tot),
                            "treated_zones_list": ";".join(zones_sg),
                            "tau_pooled_log": st_res["tau_pooled"],
                            "pct_pooled_log": float(100.0 * (np.exp(st_res["tau_pooled"]) - 1.0)),
                            "se_placebo_log": st_res["se_placebo"],
                            "p_value_t_log": st_res["p_value_t"],
                            "p_value_perm_log": st_res["p_value_perm"],
                            "se_fp_log": st_res["se_fp"],
                            "p_fp_t_log": st_res["p_fp_t"],
                            "p_fp_perm_log": st_res["p_fp_perm"],
                            "se_placebo_strat_log": st_res["se_placebo_strat"],
                            "p_value_t_strat_log": st_res["p_value_t_strat"],
                            "p_value_perm_strat_log": st_res["p_value_perm_strat"],
                            "se_fp_strat_log": st_res["se_fp_strat"],
                            "p_fp_t_strat_log": st_res["p_fp_t_strat"],
                            "p_fp_perm_strat_log": st_res["p_fp_perm_strat"],
                            "ci_low_fp_strat_log": st_res["ci_low_fp_strat"],
                            "ci_high_fp_strat_log": st_res["ci_high_fp_strat"],
                            "ci_low_fp_perm_strat_log": st_res["ci_low_fp_perm_strat"],
                            "ci_high_fp_perm_strat_log": st_res["ci_high_fp_perm_strat"],
                            "mean_placebo_strat_log": st_res["mean_placebo_strat"],
                            "stratification_scheme": st_res["stratification_scheme"],
                            "honestdid_mbar_breakdown_log": st_res["honestdid_mbar_breakdown"],
                            "mc_lambda_cv": float("nan"),
                            "mc_effective_rank": np.nan,
                            "mc_spectral_eff_rank": float("nan"),
                        }
                    )

                    sym_mc_cutoff = min(tr_cutoffs[i] for i in idxs)
                    mc_tr_vecs = []
                    mc_keep_local = []
                    for loc_k, gi in enumerate(idxs):
                        rv_mc = _get_treated_vec_at_cutoff(tr_meta[gi], poll, sym_mc_cutoff)
                        if rv_mc is not None:
                            mc_tr_vecs.append(rv_mc[0])
                            mc_keep_local.append(loc_k)
                    if len(mc_tr_vecs) < 3:
                        continue
                    Y_tr_mc = np.vstack(mc_tr_vecs)
                    Y_co_mc = Y_co_by_cutoff[sym_mc_cutoff]
                    tps_mc = [tps_sg[k] for k in mc_keep_local]
                    drops_mc = [drops_sg[k] for k in mc_keep_local]
                    ends_mc = [ends_sg[k] for k in mc_keep_local]
                    zones_mc = [zones_sg[k] for k in mc_keep_local]
                    countries_mc = [countries_sg[k] for k in mc_keep_local]

                    mc_res = estimate_matrix_completion_nnm(
                        Y_tr_mc, Y_co_mc, tps_mc,
                        n_placebo_cohorts=200,
                        cv_folds=5, seed=2026,
                        treated_countries=countries_mc, donor_countries=don_countries_all,
                        drop_month_indices=drops_mc,
                        end_month_indices=ends_mc,
                    )
                    if sg_name == "all_staggered_zones_incl_both_london":
                        for z_i, tau_mc_i in zip(zones_mc, mc_res.tau_per_unit):
                            mc_zone_map[(scope, z_i, pool_name, poll)] = float(tau_mc_i)

                    all_pooled_rows.append(
                        {
                            "spatial_scope": scope,
                            "estimator": "matrix_completion_nnm",
                            "subgroup": sg_name,
                            "is_primary_subgroup": bool(is_prim_sg),
                            "london_deduplicated": bool("london_wave3_outer" not in zones_mc),
                            "stage1_cutoff_symmetry": f"common_symmetric_pre_cutoff_{sym_mc_cutoff}_and_partial_month_masked",
                            "donor_pool": pool_name,
                            "pollutant": poll,
                            "primary_inference_method": "stratified_permutation",
                            "inference_method": mc_res.inference_method,
                            "unstrat_inference_method": mc_res.unstrat_inference_method,
                            "mc_inference_method": mc_res.inference_method,
                            "n_valid_perm_draws": int(mc_res.n_valid_perm_draws),
                            "n_target_perm_draws": int(mc_res.n_target_perm_draws),
                            "primary_p_value": mc_res.p_fp_perm_strat,
                            "df_t_donors": int(mc_res.df_t_donors),
                            "n_treated_zones": int(len(zones_mc)),
                            "n_never_treated_donors": int(n_co_tot),
                            "treated_zones_list": ";".join(zones_mc),
                            "tau_pooled_log": mc_res.tau_pooled,
                            "pct_pooled_log": float(100.0 * (np.exp(mc_res.tau_pooled) - 1.0)),
                            "se_placebo_log": mc_res.se_placebo,
                            "p_value_t_log": mc_res.p_value_t,
                            "p_value_perm_log": mc_res.p_value_perm,
                            "se_fp_log": mc_res.se_fp,
                            "p_fp_t_log": mc_res.p_fp_t,
                            "p_fp_perm_log": mc_res.p_fp_perm,
                            "se_placebo_strat_log": mc_res.se_placebo_strat,
                            "p_value_t_strat_log": mc_res.p_value_t_strat,
                            "p_value_perm_strat_log": mc_res.p_value_perm_strat,
                            "se_fp_strat_log": mc_res.se_fp_strat,
                            "p_fp_t_strat_log": mc_res.p_fp_t_strat,
                            "p_fp_perm_strat_log": mc_res.p_fp_perm_strat,
                            "ci_low_fp_strat_log": mc_res.ci_low_fp_strat,
                            "ci_high_fp_strat_log": mc_res.ci_high_fp_strat,
                            "ci_low_fp_perm_strat_log": mc_res.ci_low_fp_perm_strat,
                            "ci_high_fp_perm_strat_log": mc_res.ci_high_fp_perm_strat,
                            "mean_placebo_strat_log": mc_res.mean_placebo_strat,
                            "stratification_scheme": mc_res.stratification_scheme,
                            "honestdid_mbar_breakdown_log": mc_res.honestdid_mbar_breakdown,
                            "mc_lambda_cv": mc_res.lambda_cv,
                            "mc_effective_rank": mc_res.effective_rank,
                            "mc_spectral_eff_rank": mc_res.spectral_effective_rank,
                        }
                    )

                    if sg_name in (
                        "all_staggered_zones_no_london_dup",
                        "uk_caz_and_ulez_only",
                        "continental_eu_lez_only",
                        "private_car_ban_zones",
                        "commercial_hgv_only_zones",
                    ):
                        ev_m = st_res["event_time_df"].merge(mc_res.event_time_df, on=["event_month", "n_zones"], how="outer")
                        ev_m["spatial_scope"] = scope
                        ev_m["subgroup"] = sg_name
                        ev_m["donor_pool"] = pool_name
                        ev_m["pollutant"] = poll
                        all_ev_frames.append(ev_m)

                for loo_sg, loo_idxs in [
                    ("all_staggered_zones_no_london_dup", dedup_idxs),
                    ("uk_caz_and_ulez_only", [i for i in dedup_idxs if tr_meta[i]["country"] == "GB"]),
                ]:
                    if len(loo_idxs) >= 4:
                        l_rows = run_leave_one_zone_out_staggered_sdid(
                            Y_tr=Y_tr_all[loo_idxs],
                            Y_co=Y_co_ref,
                            t_pre_list=[tr_tps[i] for i in loo_idxs],
                            zone_ids=[tr_zones_all[i] for i in loo_idxs],
                            treated_countries=[tr_countries_all[i] for i in loo_idxs],
                            donor_countries=don_countries_all,
                            subgroup=loo_sg,
                            donor_pool=pool_name,
                            pollutant=poll,
                            n_placebo_cohorts=500,
                            seed=2026,
                            Y_co_by_cutoff=Y_co_by_cutoff,
                            slot_keys=[tr_slots_all[i] for i in loo_idxs],
                            Y_tr_by_cutoff={cut: mat[loo_idxs] for cut, mat in Y_tr_all_by_cutoff.items()},
                            full_result=sg_sdid_cache.get(loo_sg),
                        )
                        for lr in l_rows:
                            lr["spatial_scope"] = scope
                        all_loo_rows.extend(l_rows)

                enf_specs: list[tuple[str, list[int]]] = [
                    ("all_staggered_zones_no_london_dup", dedup_idxs),
                    ("all_staggered_zones_incl_both_london", list(range(n_tr_tot))),
                    ("anpr_camera_enforced", [i for i in dedup_idxs if tr_meta[i]["enforcement_type"] == "anpr_camera"]),
                    ("uk_caz_and_ulez_only", [i for i in dedup_idxs if tr_meta[i]["country"] == "GB"]),
                    ("uk_caz_and_ulez_incl_both_london", [i for i, m in enumerate(tr_meta) if m["country"] == "GB"]),
                    ("continental_eu_lez_only", [i for i in dedup_idxs if tr_meta[i]["country"] != "GB"]),
                    ("continental_anpr_camera_only", [i for i in dedup_idxs if tr_meta[i]["country"] != "GB" and tr_meta[i]["enforcement_type"] == "anpr_camera"]),
                    ("continental_manual_sticker_only", [i for i in dedup_idxs if tr_meta[i]["country"] != "GB" and tr_meta[i]["enforcement_type"] == "manual_sticker"]),
                ]
                for e_sg, e_idxs in enf_specs:
                    if len(e_idxs) < 2:
                        continue
                    if e_sg in sg_sdid_cache:
                        e_res = sg_sdid_cache[e_sg]
                    else:
                        e_res = estimate_pooled_staggered_sdid(
                            Y_tr_all[e_idxs], Y_co_ref, [tr_tps[i] for i in e_idxs],
                            n_placebo_cohorts=500, seed=2026,
                            treated_countries=[tr_countries_all[i] for i in e_idxs],
                            donor_countries=don_countries_all,
                            Y_co_by_cutoff=Y_co_by_cutoff,
                            slot_keys=[tr_slots_all[i] for i in e_idxs],
                            Y_tr_by_cutoff={cut: mat[e_idxs] for cut, mat in Y_tr_all_by_cutoff.items()},
                        )
                    all_enf_rows.append(
                        {
                            "spatial_scope": scope,
                            "subgroup": e_sg,
                            "donor_pool": pool_name,
                            "pollutant": poll,
                            "primary_inference_method": "stratified_permutation",
                            "inference_method": e_res["inference_method"],
                            "unstrat_inference_method": e_res["unstrat_inference_method"],
                            "stratification_scheme": e_res["stratification_scheme"],
                            "n_valid_perm_draws": int(e_res["n_valid_perm_draws"]),
                            "n_target_perm_draws": int(e_res["n_target_perm_draws"]),
                            "primary_p_value": e_res["p_fp_perm_strat"],
                            "df_t_donors": int(e_res["df_t_donors"]),
                            "n_treated_zones": int(len(e_idxs)),
                            "n_never_treated_donors": int(n_co_tot),
                            "treated_zones_list": ";".join(tr_zones_all[i] for i in e_idxs),
                            "tau_pooled_log": e_res["tau_pooled"],
                            "pct_pooled_log": float(100.0 * (np.exp(e_res["tau_pooled"]) - 1.0)),
                            "se_fp_log": e_res["se_fp"],
                            "p_fp_t_log": e_res["p_fp_t"],
                            "p_fp_perm_log": e_res["p_fp_perm"],
                            "se_fp_strat_log": e_res["se_fp_strat"],
                            "p_fp_t_strat_log": e_res["p_fp_t_strat"],
                            "p_fp_perm_strat_log": e_res["p_fp_perm_strat"],
                            "p_value_perm_strat_log": e_res["p_value_perm_strat"],
                            "ci_low_fp_perm_strat_log": e_res["ci_low_fp_perm_strat"],
                            "ci_high_fp_perm_strat_log": e_res["ci_high_fp_perm_strat"],
                            "mean_placebo_strat_log": e_res["mean_placebo_strat"],
                            "honestdid_mbar_breakdown_log": e_res["honestdid_mbar_breakdown"],
                        }
                    )

    zone_df = pd.DataFrame(all_zone_rows)
    zone_df["tau_mc_log"] = [
        mc_zone_map.get((r["spatial_scope"], r["zone_id"], r["donor_pool"], r["pollutant"]), float("nan"))
        if r["site_class"] == "all_sites"
        else float("nan")
        for _, r in zone_df.iterrows()
    ]
    zone_df["pct_mc_log"] = np.where(
        np.isfinite(zone_df["tau_mc_log"]),
        100.0 * (np.exp(zone_df["tau_mc_log"]) - 1.0),
        np.nan,
    )

    pooled_df = pd.DataFrame(all_pooled_rows)
    ev_df = pd.concat(all_ev_frames, ignore_index=True) if all_ev_frames else pd.DataFrame()
    loo_df = pd.DataFrame(all_loo_rows)
    enf_df = pd.DataFrame(all_enf_rows)

    mc_24_df = pooled_df[pooled_df["estimator"] == "matrix_completion_nnm"].copy().reset_index(drop=True)
    mc_24_df["sig_fp_perm_05"] = mc_24_df["p_fp_perm_log"] < 0.05
    mc_24_df["sig_raw_perm_05"] = mc_24_df["p_value_perm_log"] < 0.05
    mc_24_df["sig_fp_perm_strat_05"] = mc_24_df["p_fp_perm_strat_log"] < 0.05

    wedge_rows: list[dict[str, Any]] = []
    z_no2 = zone_df[
        (zone_df["pollutant"] == "no2_ug_m3")
        & (zone_df["site_class"] == "all_sites")
        & (zone_df["donor_pool"] == "pan_european_urban_non_lez")
    ]
    for zid, grp in z_no2.groupby("zone_id"):
        gmap = grp.set_index("spatial_scope")
        if "citywide_unclipped" not in gmap.index:
            continue
        cw = gmap.loc["citywide_unclipped"]
        for cmp_sc in ("inside_polygon", "inside_plus_50m_border"):
            if cmp_sc not in gmap.index:
                continue
            r_in = gmap.loc[cmp_sc]
            wedge_rows.append(
                {
                    "level": "zone_city_specific",
                    "unit_id": zid,
                    "country": str(cw["country"]),
                    "donor_pool": "pan_european_urban_non_lez",
                    "pollutant": "no2_ug_m3",
                    "clipped_scope": cmp_sc,
                    "n_stations_citywide": int(cw["n_treated_stations"]),
                    "n_stations_clipped": int(r_in["n_treated_stations"]),
                    "zero_inside_flag": bool(r_in.get("zero_inside_flag", False)),
                    "pct_citywide": float(cw["pct_sdid_log"]),
                    "pct_clipped": float(r_in["pct_sdid_log"]),
                    "dilution_wedge_pp": float(r_in["pct_sdid_log"] - cw["pct_sdid_log"]) if np.isfinite(r_in["pct_sdid_log"]) else float("nan"),
                    "tau_wedge_log": float(r_in["tau_sdid_log"] - cw["tau_sdid_log"]) if np.isfinite(r_in["tau_sdid_log"]) else float("nan"),
                    "p_citywide": float(cw["primary_p_value"]),
                    "p_clipped": float(r_in["primary_p_value"]),
                }
            )
    p_no2 = pooled_df[(pooled_df["estimator"] == "staggered_cohort_sdid") & (pooled_df["pollutant"] == "no2_ug_m3")]
    for (sg, dp), grp in p_no2.groupby(["subgroup", "donor_pool"]):
        gmap = grp.set_index("spatial_scope")
        if "citywide_unclipped" not in gmap.index:
            continue
        cw = gmap.loc["citywide_unclipped"]
        for cmp_sc in ("inside_polygon", "inside_plus_50m_border"):
            if cmp_sc not in gmap.index:
                continue
            r_in = gmap.loc[cmp_sc]
            wedge_rows.append(
                {
                    "level": "pooled_subgroup_sdid",
                    "unit_id": sg,
                    "country": "MULTI",
                    "donor_pool": dp,
                    "pollutant": "no2_ug_m3",
                    "clipped_scope": cmp_sc,
                    "n_stations_citywide": int(cw["n_treated_zones"]),
                    "n_stations_clipped": int(r_in["n_treated_zones"]),
                    "zero_inside_flag": False,
                    "pct_citywide": float(cw["pct_pooled_log"]),
                    "pct_clipped": float(r_in["pct_pooled_log"]),
                    "dilution_wedge_pp": float(r_in["pct_pooled_log"] - cw["pct_pooled_log"]),
                    "tau_wedge_log": float(r_in["tau_pooled_log"] - cw["tau_pooled_log"]),
                    "p_citywide": float(cw["primary_p_value"]),
                    "p_clipped": float(r_in["primary_p_value"]),
                }
            )
    wedge_df = pd.DataFrame(wedge_rows)

    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    inv_df.to_csv(OUTPUT_TABLES_DIR / "staggered_lez_zone_inventory.csv", index=False)
    zone_df.to_csv(OUTPUT_TABLES_DIR / "staggered_lez_zone_estimates.csv", index=False)
    pooled_df.to_csv(OUTPUT_TABLES_DIR / "staggered_lez_pooled_results.csv", index=False)
    ev_df.to_csv(OUTPUT_TABLES_DIR / "staggered_lez_event_study.csv", index=False)
    loo_df.to_csv(OUTPUT_TABLES_DIR / "staggered_lez_leave_one_out.csv", index=False)
    enf_df.to_csv(OUTPUT_TABLES_DIR / "staggered_lez_enforcement_decomposition.csv", index=False)
    mc_24_df.to_csv(OUTPUT_TABLES_DIR / "staggered_lez_mc_all_24_rows.csv", index=False)
    wedge_df.to_csv(OUTPUT_TABLES_DIR / "staggered_lez_dilution_wedge.csv", index=False)

    print(
        f"[staggered] Saved {len(inv_df)} zones, {len(zone_df)} city-specific rows, "
        f"{len(pooled_df)} pooled rows, {len(ev_df)} event-time rows, {len(loo_df)} LOO rows, "
        f"{len(enf_df)} enforcement rows, {len(mc_24_df)} MC-NNM rows, {len(wedge_df)} dilution-wedge rows "
        f"across spatial_scopes={list(spatial_scopes)}.",
        flush=True,
    )
    return {
        "inventory": inv_df,
        "zone_estimates": zone_df,
        "pooled": pooled_df,
        "event_study": ev_df,
        "leave_one_out": loo_df,
        "enforcement_decomposition": enf_df,
        "mc_all_24": mc_24_df,
        "polygon_clip_audit": clip_audit_df,
        "dilution_wedge": wedge_df,
        "non_aurn_audit": non_aurn_df,
    }


def compute_benjamini_hochberg_fdr(p_values: Sequence[float]) -> np.ndarray:
    """Compute exact Benjamini-Hochberg (1995) step-up FDR-adjusted q-values.

    Preserves NaN positions and enforces right-to-left step-up monotonicity so tied
    p-values receive identical q-values in `[0, 1]` with `q_i >= p_i`.
    """
    p = np.asarray(p_values, dtype=float)
    q = np.full(len(p), np.nan, dtype=float)
    valid = np.isfinite(p)
    m = int(np.sum(valid))
    if m == 0:
        return q
    pv = np.clip(p[valid], 0.0, 1.0)
    order = np.argsort(pv, kind="mergesort")
    p_sorted = pv[order]
    ranks = np.arange(1, m + 1, dtype=float)
    raw = p_sorted * (float(m) / ranks)
    q_sorted = np.minimum.accumulate(raw[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)
    qv = np.empty(m, dtype=float)
    qv[order] = q_sorted
    q[valid] = qv
    return q


def estimate_unbalanced_cohort_staggered_sdid(
    zone_ids: Sequence[str],
    treated_vecs: Sequence[np.ndarray],
    donor_mats: Sequence[np.ndarray],
    t_pre_list: Sequence[int],
    treated_countries: Sequence[str],
    donor_countries: Sequence[str],
    n_placebo_cohorts: int = 500,
    seed: int = 2026,
    primary_mode: str = "stratified",
    full_slot_mats: Sequence[np.ndarray] | None = None,
    max_workers: int | None = None,
) -> dict[str, Any]:
    """Unbalanced cohort-by-cohort staggered SDID with simultaneous holdout / full-pool permutation.

    Each treated zone g has its own balanced monthly vector `treated_vecs[g]` and exact
    matched donor matrix `donor_mats[g]` of shape `(N_co, T_g)` normalized at zone g's
    symmetric Stage-1 pre-cutoff with identical partial-month/gap exclusions.

    Eliminates single-unit LOO zero-sum variance collapse by using:
      - Simultaneous k-unit holdout cohort SDID (`simultaneous_holdout_perm`) whenever
        `N_co >= k + 5` (and `m_c >= k_c + 3` per represented country stratum when stratified).
      - Exact sharp-null full-pool permutation across all `N_tr + N_co` cities
        (`full_pool_sharp_null_perm` / `country_stratified_full_pool_sharp_null_perm`)
        otherwise, preserving each city's actual series and evaluating against the remaining
        `N_co` cities.
    """
    n_tr = len(zone_ids)
    if n_tr < 2:
        raise ValueError(f"Need at least 2 treated zones, got {n_tr}")
    n_co = int(donor_mats[0].shape[0])
    df_t_donors = max(1, n_co - 1)

    tau_u = np.empty(n_tr, dtype=float)
    rmspe_u = np.empty(n_tr, dtype=float)
    for i in range(n_tr):
        Y_co_i = np.asarray(donor_mats[i], dtype=float)
        y_tr_i = np.asarray(treated_vecs[i], dtype=float)
        tp_i = int(t_pre_list[i])
        tau_i, _, _, _, _, _, r_i, _ = estimate_sdid_point(Y_co_i, y_tr_i, t_pre=tp_i)
        tau_u[i] = tau_i
        rmspe_u[i] = r_i

    tau_pool = float(np.mean(tau_u))
    rmspe_pool = float(np.sqrt(np.mean(rmspe_u ** 2)))
    single_country_pool = (
        len(set(str(c) for c in donor_countries)) == 1
        and len(set(str(c) for c in treated_countries)) == 1
    )

    # Fallback full-pool slot matrices if caller passed equal-length vectors without explicit full_slot_mats
    resolved_full_mats: list[np.ndarray] | None = None
    if full_slot_mats is not None:
        resolved_full_mats = [np.asarray(m, dtype=float) for m in full_slot_mats]
    elif len({len(v) for v in treated_vecs}) == 1:
        Y_tr_stack = np.vstack([np.asarray(v, dtype=float) for v in treated_vecs])
        resolved_full_mats = [
            np.vstack([Y_tr_stack, np.asarray(donor_mats[i], dtype=float)])
            for i in range(n_tr)
        ]

    def _summarize_draws(
        keep_indices: Sequence[int],
        draw_mode: str,
        rng_seed: int,
    ) -> dict[str, Any]:
        k_n = len(keep_indices)
        t_p = float(np.mean(tau_u[list(keep_indices)]))
        r_p = float(np.sqrt(np.mean(rmspe_u[list(keep_indices)] ** 2)))
        k_ctrys = [str(treated_countries[idx]) for idx in keep_indices]
        sub_co_mats = [np.asarray(donor_mats[idx], dtype=float) for idx in keep_indices]
        sub_tps = [int(t_pre_list[idx]) for idx in keep_indices]

        strat_flag = (draw_mode == "stratified") and (not single_country_pool)
        if not strat_flag:
            use_holdout = bool(n_co >= k_n + SIMULTANEOUS_HOLDOUT_MIN_CONTROLS)
            method_lbl = "simultaneous_holdout_perm" if use_holdout else "full_pool_sharp_null_perm"
        else:
            use_holdout = _can_use_country_stratified_holdout(k_ctrys, donor_countries)
            method_lbl = (
                "country_stratified_simultaneous_holdout_perm"
                if use_holdout
                else "country_stratified_full_pool_sharp_null_perm"
            )

        if use_holdout:
            slot_mats_use = sub_co_mats
        else:
            if resolved_full_mats is None:
                raise ValueError(
                    "full_slot_mats is required for full_pool_sharp_null_perm on unbalanced cohorts."
                )
            keep_full_rows = list(keep_indices) + list(range(n_tr, n_tr + n_co))
            slot_mats_use = [resolved_full_mats[idx][keep_full_rows] for idx in keep_indices]

        pl_arr, pl_r_arr = run_simultaneous_cohort_permutation(
            slot_mats=slot_mats_use,
            t_pre_list=sub_tps,
            n_tr=k_n,
            n_co=n_co,
            n_placebo_cohorts=n_placebo_cohorts,
            seed=rng_seed,
            treated_countries=k_ctrys if strat_flag else None,
            donor_countries=donor_countries if strat_flag else None,
            stratified=strat_flag,
            full_pool=not use_holdout,
            max_workers=max_workers,
        )

        mean_pl = float(np.mean(pl_arr)) if len(pl_arr) else float("nan")
        se_pl = float(np.sqrt(np.mean(pl_arr ** 2))) if len(pl_arr) >= 2 else float("nan")
        p_val_perm = (
            float((1 + np.sum(np.abs(pl_arr) >= abs(t_p) - 1e-12)) / (len(pl_arr) + 1))
            if len(pl_arr)
            else float("nan")
        )
        fp = compute_ferman_pinto_inference(
            tau_tr=t_p,
            pre_rmspe_tr=r_p,
            placebo_taus=pl_arr,
            placebo_pre_rmspes=pl_r_arr,
            df_t_override=df_t_donors,
        )
        return {
            "tau_pooled": t_p,
            "inference_method": method_lbl,
            "n_valid_perm_draws": int(len(pl_arr)),
            "n_target_perm_draws": int(n_placebo_cohorts),
            "mean_placebo": mean_pl,
            "se_placebo": se_pl,
            "p_value_perm": p_val_perm,
            "se_fp": fp.se_fp,
            "p_fp_t": fp.p_fp_t,
            "p_fp_perm": fp.p_fp_perm,
            "ci_low_fp_t": fp.ci_low_fp,
            "ci_high_fp_t": fp.ci_high_fp,
            "ci_low_fp_perm": fp.ci_low_fp_perm,
            "ci_high_fp_perm": fp.ci_high_fp_perm,
        }

    all_idx = list(range(n_tr))
    unstrat = _summarize_draws(all_idx, "unstratified", seed)
    if single_country_pool:
        strat = dict(unstrat)
        strat_scheme = (
            f"domestic_uk_{unstrat['inference_method']}"
            if "GB" in {str(c) for c in donor_countries}
            else f"single_country_{unstrat['inference_method']}"
        )
    else:
        strat = _summarize_draws(all_idx, "stratified", seed + 707)
        strat_scheme = str(strat["inference_method"])

    # Exact LOO range and max LOO p-value using primary inference mode
    loo_pcts: list[tuple[float, str, float]] = []
    loo_draw_mode = "unstratified" if (primary_mode == "unstratified" or single_country_pool) else "stratified"
    loo_seed = seed if loo_draw_mode == "unstratified" else (seed + 707)
    for drop_k in range(n_tr):
        keep = [k for k in range(n_tr) if k != drop_k]
        l_res = _summarize_draws(keep, loo_draw_mode, loo_seed)
        l_pct = float(100.0 * (np.exp(l_res["tau_pooled"]) - 1.0))
        loo_pcts.append((l_pct, str(zone_ids[drop_k]), float(l_res["p_fp_perm"])))

    min_entry = min(loo_pcts, key=lambda x: x[0])
    max_entry = max(loo_pcts, key=lambda x: x[0])
    max_p_loo = float(max(x[2] for x in loo_pcts if np.isfinite(x[2])))

    return {
        "tau_pooled_log": tau_pool,
        "pct_pooled_log": float(100.0 * (np.exp(tau_pool) - 1.0)),
        "tau_per_unit": tau_u,
        "pre_rmspe_per_unit": rmspe_u,
        "df_t_donors": df_t_donors,
        "n_treated_zones": n_tr,
        "n_never_treated_donors": n_co,
        "unstrat_inference_method": str(unstrat["inference_method"]),
        "strat_inference_method": str(strat["inference_method"]),
        "inference_method": str(unstrat["inference_method"] if (primary_mode == "unstratified" or single_country_pool) else strat["inference_method"]),
        "n_valid_perm_draws_unstrat": int(unstrat["n_valid_perm_draws"]),
        "n_valid_perm_draws_strat": int(strat["n_valid_perm_draws"]),
        "n_valid_perm_draws": int(unstrat["n_valid_perm_draws"] if (primary_mode == "unstratified" or single_country_pool) else strat["n_valid_perm_draws"]),
        "n_target_perm_draws": int(n_placebo_cohorts),
        "mean_placebo_log": unstrat["mean_placebo"],
        "se_placebo_log": unstrat["se_placebo"],
        "se_fp_log": unstrat["se_fp"],
        "p_val_perm_log": unstrat["p_value_perm"],
        "p_fp_perm_log": unstrat["p_fp_perm"],
        "p_fp_t_log": unstrat["p_fp_t"],
        "ci_low_fp_t_log": unstrat["ci_low_fp_t"],
        "ci_high_fp_t_log": unstrat["ci_high_fp_t"],
        "ci_low_fp_perm_log": unstrat["ci_low_fp_perm"],
        "ci_high_fp_perm_log": unstrat["ci_high_fp_perm"],
        "mean_placebo_strat_log": strat["mean_placebo"],
        "se_placebo_strat_log": strat["se_placebo"],
        "se_fp_strat_log": strat["se_fp"],
        "p_val_perm_strat_log": strat["p_value_perm"],
        "p_fp_perm_strat_log": strat["p_fp_perm"],
        "p_fp_t_strat_log": strat["p_fp_t"],
        "ci_low_fp_t_strat_log": strat["ci_low_fp_t"],
        "ci_high_fp_t_strat_log": strat["ci_high_fp_t"],
        "ci_low_fp_perm_strat_log": strat["ci_low_fp_perm"],
        "ci_high_fp_perm_strat_log": strat["ci_high_fp_perm"],
        "stratification_scheme": strat_scheme,
        "loo_min_pct": min_entry[0],
        "loo_min_dropped_zone": min_entry[1],
        "loo_max_pct": max_entry[0],
        "loo_max_dropped_zone": max_entry[1],
        "loo_max_p_fp_perm": max_p_loo,
    }


def run_uk_decomposition_and_all9(
    n_placebo_cohorts: int = 500,
    seed: int = 2026,
    spatial_scopes: Sequence[str] = SPATIAL_SCOPES,
) -> pd.DataFrame:
    """Compute and export multi-scope `outputs/tables/staggered_uk_decomposition_and_all9.csv` ."""
    print(f"[staggered/uk-decomp] Running multi-scope UK attrition audit, domestic UK SDID, All-9/All-16 & BH-FDR across {list(spatial_scopes)}...", flush=True)

    uk_donors = ingest_uk_donors()
    fr_donors = ingest_fr_donors()
    nl_donors = ingest_nl_donors()
    eu_donors = _attach_no2_nox_ratio(ingest_eu_donors())
    wn_extra = _attach_no2_nox_ratio(ingest_western_northern_eu_extra_donors())

    uk_donors = uk_donors[uk_donors["city"].isin(UK_DONOR_CITIES.keys())].copy()
    uk_donors_pure = uk_donors[~uk_donors["city"].isin(UK_DEFRA_CAP_FLAGGED_CITIES)].copy()
    nl_donors_urban = nl_donors[
        nl_donors["city"].isin(NL_DONOR_CITIES.keys())
        & (~nl_donors["city"].isin(NL_URBAN_EXCLUDED_CITIES))
        & (~nl_donors["city"].isin(NL_ROTTERDAM_RING_CITIES))
        & (nl_donors["site_class"].isin(["roadside_kerbside", "urban_background"]))
        & (pd.to_datetime(nl_donors["date"]) <= "2024-12-31")
    ].copy()

    common_cols = [
        "date", "city", "city_label", "country", "station_id", "site_class",
        "no2_ug_m3", "nox_ug_m3", "no_ug_m3", "no2_nox_ratio", "pm25_ug_m3", "pm10_ug_m3",
        *DEFAULT_WEATHER_COLS,
    ]

    def _align(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["date"] = pd.to_datetime(out["date"])
        for c in common_cols:
            if c not in out.columns:
                out[c] = np.nan
        return out[common_cols]

    don_uk_2024 = _align(uk_donors[pd.to_datetime(uk_donors["date"]) <= "2024-12-31"])
    don_uk_pure_2024 = _align(uk_donors_pure[pd.to_datetime(uk_donors_pure["date"]) <= "2024-12-31"])
    don_pan_eu_2024 = pd.concat(
        [
            don_uk_pure_2024,
            _align(fr_donors[pd.to_datetime(fr_donors["date"]) <= "2024-12-31"]),
            _align(nl_donors_urban),
            _align(eu_donors[pd.to_datetime(eu_donors["date"]) <= "2024-12-31"]),
            _align(wn_extra[pd.to_datetime(wn_extra["date"]) <= "2024-12-31"]),
        ],
        ignore_index=True,
    )
    don_wn_eu_2024 = don_pan_eu_2024[don_pan_eu_2024["country"].isin(WESTERN_NORTHERN_EU_COUNTRIES)].copy()

    uk_caz_df = ingest_uk_caz_treated()
    eu_lez_base_df = ingest_eu_treated_lez()
    lyon_extra_df, _, _ = ingest_extra_treated_and_ring_v2()
    eu_lez_clipped_df = (
        pd.concat([eu_lez_base_df, lyon_extra_df], ignore_index=True).drop_duplicates(subset=["city", "station_id", "date"])
        if not lyon_extra_df.empty
        else eu_lez_base_df.copy()
    )
    tags_df = load_all_station_polygon_tags()

    lon_panel = _attach_no2_nox_ratio(apply_audit_cleaning(pd.read_parquet(DATA_PROCESSED_DIR / "london_multiwave_panel.parquet")))
    mp_panel = _attach_no2_nox_ratio(apply_audit_cleaning(pd.read_parquet(DATA_PROCESSED_DIR / "multipollutant_panel.parquet")))
    par_w = fetch_nasa_power_daily("paris_treated", lat=48.8566, lon=2.3522, start_date="2018-01-01", end_date="2024-12-31")
    ams_w = fetch_nasa_power_daily("amsterdam_treated", lat=52.3676, lon=4.9041, start_date="2019-01-01", end_date="2024-12-31")

    par_in = (
        mp_panel[(mp_panel["city"] == "paris") & (mp_panel["signed_dist_km"] < 0.0)]
        .drop(columns=[c for c in DEFAULT_WEATHER_COLS if c in mp_panel.columns], errors="ignore")
        .merge(par_w, on="date", how="inner")
    )
    par_in["city"] = "paris_inside"
    par_in["country"] = "FR"

    ams_in = (
        mp_panel[(mp_panel["city"] == "amsterdam") & (mp_panel["signed_dist_km"] < 0.0) & (pd.to_datetime(mp_panel["date"]) <= "2024-12-31")]
        .drop(columns=[c for c in DEFAULT_WEATHER_COLS if c in mp_panel.columns], errors="ignore")
        .merge(ams_w, on="date", how="inner")
    )
    ams_in["city"] = "amsterdam_inside"
    ams_in["country"] = "NL"

    lon_i = lon_panel[lon_panel["wave_zone"] == "inner_2021"].copy()
    lon_i["city"] = "london_inner_2021"
    lon_i["country"] = "GB"

    pooled_start, pooled_end = "2019-01-01", "2024-12-31"
    pooled_months = [str(p) for p in pd.period_range(pooled_start, pooled_end, freq="M")]
    pooled_m_set = set(pooled_months)
    pooled_m_tuple = tuple(pooled_months)

    donor_piv_cache: dict[tuple[str, str], pd.DataFrame] = {}

    def _get_donor_piv(pool_key: str, don_df: pd.DataFrame, cut: str) -> pd.DataFrame:
        ck = (pool_key, cut)
        if ck not in donor_piv_cache:
            dn_st = _weather_normalize_station_monthly(
                df=don_df, pollutant="no2_ug_m3", pre_cutoff_date=cut,
                win_start=pooled_start, win_end=pooled_end, required_months=pooled_m_tuple,
                log_scale=True, site_class_filter=None, strict_100pct_balance=True, max_workers=12,
            )
            dn_m = dn_st.groupby(["city", "ym"], as_index=False)["y_wn"].mean()
            donor_piv_cache[ck] = dn_m.pivot(index="city", columns="ym", values="y_wn")[pooled_months].dropna(axis=0)
        return donor_piv_cache[ck]

    zone_est_path = OUTPUT_TABLES_DIR / "staggered_lez_zone_estimates.csv"
    zone_est_all = pd.read_csv(zone_est_path) if zone_est_path.exists() else pd.DataFrame()
    pooled_csv = OUTPUT_TABLES_DIR / "staggered_lez_pooled_results.csv"
    pooled_all_csv = pd.read_csv(pooled_csv) if pooled_csv.exists() else pd.DataFrame()

    def _pct(val: float) -> float:
        return float(100.0 * (np.exp(val) - 1.0)) if np.isfinite(val) else float("nan")

    out_rows: list[dict[str, Any]] = []

    for scope in spatial_scopes:
        assert scope in SPATIAL_SCOPES
        eu_src = eu_lez_base_df if scope == "citywide_unclipped" else eu_lez_clipped_df

        base_specs: list[dict[str, Any]] = [
            {
                "zone_id": "london_wave2_inner", "city_label": "London Wave 2 Inner ULEZ", "country": "GB",
                "enforcement_date": "2021-10-25", "pre_cutoff": "2021-10-01",
                "win_start": "2019-01-01", "win_end": "2024-12-31", "exclude_months": (),
                "target_fleet_scope": "cars_and_vans_class_D", "includes_private_cars": True,
                "is_core": True, "df": lon_i,
            },
            {
                "zone_id": "caz_bath", "city_label": UK_CAZ_TREATED_CITIES["caz_bath"]["label"], "country": "GB",
                "enforcement_date": UK_CAZ_TREATED_CITIES["caz_bath"]["enforcement_date"],
                "pre_cutoff": UK_CAZ_TREATED_CITIES["caz_bath"]["pre_cutoff"],
                "win_start": "2019-11-01", "win_end": "2023-07-31", "exclude_months": (),
                "target_fleet_scope": UK_CAZ_TREATED_CITIES["caz_bath"]["target_fleet_scope"],
                "includes_private_cars": bool(UK_CAZ_TREATED_CITIES["caz_bath"]["includes_private_cars"]),
                "is_core": False, "df": uk_caz_df[uk_caz_df["city"] == "caz_bath"].copy(),
            },
            {
                "zone_id": "caz_birmingham", "city_label": UK_CAZ_TREATED_CITIES["caz_birmingham"]["label"], "country": "GB",
                "enforcement_date": UK_CAZ_TREATED_CITIES["caz_birmingham"]["enforcement_date"],
                "pre_cutoff": UK_CAZ_TREATED_CITIES["caz_birmingham"]["pre_cutoff"],
                "win_start": "2020-05-01", "win_end": "2024-12-31", "exclude_months": (),
                "target_fleet_scope": UK_CAZ_TREATED_CITIES["caz_birmingham"]["target_fleet_scope"],
                "includes_private_cars": bool(UK_CAZ_TREATED_CITIES["caz_birmingham"]["includes_private_cars"]),
                "is_core": False, "df": uk_caz_df[uk_caz_df["city"] == "caz_birmingham"].copy(),
            },
            {
                "zone_id": "caz_portsmouth", "city_label": UK_CAZ_TREATED_CITIES["caz_portsmouth"]["label"], "country": "GB",
                "enforcement_date": UK_CAZ_TREATED_CITIES["caz_portsmouth"]["enforcement_date"],
                "pre_cutoff": UK_CAZ_TREATED_CITIES["caz_portsmouth"]["pre_cutoff"],
                "win_start": "2019-01-01", "win_end": "2024-12-31", "exclude_months": (),
                "target_fleet_scope": UK_CAZ_TREATED_CITIES["caz_portsmouth"]["target_fleet_scope"],
                "includes_private_cars": bool(UK_CAZ_TREATED_CITIES["caz_portsmouth"]["includes_private_cars"]),
                "is_core": False, "df": uk_caz_df[uk_caz_df["city"] == "caz_portsmouth"].copy(),
            },
            {
                "zone_id": "caz_bradford", "city_label": UK_CAZ_TREATED_CITIES["caz_bradford"]["label"], "country": "GB",
                "enforcement_date": UK_CAZ_TREATED_CITIES["caz_bradford"]["enforcement_date"],
                "pre_cutoff": UK_CAZ_TREATED_CITIES["caz_bradford"]["pre_cutoff"],
                "win_start": "2020-07-01", "win_end": "2024-12-31", "exclude_months": ("2022-03",),
                "target_fleet_scope": UK_CAZ_TREATED_CITIES["caz_bradford"]["target_fleet_scope"],
                "includes_private_cars": bool(UK_CAZ_TREATED_CITIES["caz_bradford"]["includes_private_cars"]),
                "is_core": False, "df": uk_caz_df[uk_caz_df["city"] == "caz_bradford"].copy(),
            },
            {
                "zone_id": "caz_bristol", "city_label": UK_CAZ_TREATED_CITIES["caz_bristol"]["label"], "country": "GB",
                "enforcement_date": UK_CAZ_TREATED_CITIES["caz_bristol"]["enforcement_date"],
                "pre_cutoff": UK_CAZ_TREATED_CITIES["caz_bristol"]["pre_cutoff"],
                "win_start": "2019-01-01", "win_end": "2024-12-31", "exclude_months": (),
                "target_fleet_scope": UK_CAZ_TREATED_CITIES["caz_bristol"]["target_fleet_scope"],
                "includes_private_cars": bool(UK_CAZ_TREATED_CITIES["caz_bristol"]["includes_private_cars"]),
                "is_core": False, "df": uk_caz_df[uk_caz_df["city"] == "caz_bristol"].copy(),
            },
            {
                "zone_id": "caz_tyneside", "city_label": UK_CAZ_TREATED_CITIES["caz_tyneside"]["label"], "country": "GB",
                "enforcement_date": UK_CAZ_TREATED_CITIES["caz_tyneside"]["enforcement_date"],
                "pre_cutoff": UK_CAZ_TREATED_CITIES["caz_tyneside"]["pre_cutoff"],
                "win_start": "2019-01-01", "win_end": "2024-12-31", "exclude_months": (),
                "target_fleet_scope": UK_CAZ_TREATED_CITIES["caz_tyneside"]["target_fleet_scope"],
                "includes_private_cars": bool(UK_CAZ_TREATED_CITIES["caz_tyneside"]["includes_private_cars"]),
                "is_core": False, "df": uk_caz_df[uk_caz_df["city"] == "caz_tyneside"].copy(),
            },
            {
                "zone_id": "caz_sheffield", "city_label": UK_CAZ_TREATED_CITIES["caz_sheffield"]["label"], "country": "GB",
                "enforcement_date": UK_CAZ_TREATED_CITIES["caz_sheffield"]["enforcement_date"],
                "pre_cutoff": UK_CAZ_TREATED_CITIES["caz_sheffield"]["pre_cutoff"],
                "win_start": "2021-08-01", "win_end": "2024-12-31", "exclude_months": (),
                "target_fleet_scope": UK_CAZ_TREATED_CITIES["caz_sheffield"]["target_fleet_scope"],
                "includes_private_cars": bool(UK_CAZ_TREATED_CITIES["caz_sheffield"]["includes_private_cars"]),
                "is_core": False, "df": uk_caz_df[uk_caz_df["city"] == "caz_sheffield"].copy(),
            },
            {
                "zone_id": "lez_glasgow", "city_label": UK_CAZ_TREATED_CITIES["lez_glasgow"]["label"], "country": "GB",
                "enforcement_date": UK_CAZ_TREATED_CITIES["lez_glasgow"]["enforcement_date"],
                "pre_cutoff": UK_CAZ_TREATED_CITIES["lez_glasgow"]["pre_cutoff"],
                "win_start": "2019-01-01", "win_end": "2024-12-31", "exclude_months": (),
                "target_fleet_scope": UK_CAZ_TREATED_CITIES["lez_glasgow"]["target_fleet_scope"],
                "includes_private_cars": bool(UK_CAZ_TREATED_CITIES["lez_glasgow"]["includes_private_cars"]),
                "is_core": False, "df": uk_caz_df[uk_caz_df["city"] == "lez_glasgow"].copy(),
            },
            {
                "zone_id": "paris_critair4_2021", "city_label": "Paris ZFE-m Crit'Air 4 (Pre-Olympics)", "country": "FR",
                "enforcement_date": "2021-06-01", "pre_cutoff": "2021-06-01",
                "win_start": "2019-01-01", "win_end": "2024-12-31", "exclude_months": (),
                "target_fleet_scope": "cars_and_vans_zfe", "includes_private_cars": True,
                "is_core": True, "df": par_in,
            },
            {
                "zone_id": "amsterdam_euro6_2022", "city_label": "Amsterdam Euro 6+ HGV Milieuzone", "country": "NL",
                "enforcement_date": "2022-01-01", "pre_cutoff": "2022-01-01",
                "win_start": "2019-01-01", "win_end": "2024-12-31", "exclude_months": (),
                "target_fleet_scope": "hgv_only", "includes_private_cars": False,
                "is_core": True, "df": ams_in,
            },
            {
                "zone_id": "lez_brussels", "city_label": EU_TREATED_LEZ_CITIES["lez_brussels"]["label"], "country": "BE",
                "enforcement_date": "2022-01-01", "pre_cutoff": "2022-01-01",
                "win_start": "2019-01-01", "win_end": "2024-12-31", "exclude_months": (),
                "target_fleet_scope": "cars_and_vans_lez", "includes_private_cars": True,
                "is_core": False, "df": eu_src[eu_src["city"] == "lez_brussels"].copy(),
            },
            {
                "zone_id": "lez_antwerp", "city_label": EU_TREATED_LEZ_CITIES["lez_antwerp"]["label"], "country": "BE",
                "enforcement_date": "2020-01-01", "pre_cutoff": "2020-01-01",
                "win_start": "2019-01-01", "win_end": "2024-12-31", "exclude_months": (),
                "target_fleet_scope": "cars_and_vans_lez", "includes_private_cars": True,
                "is_core": False, "df": eu_src[eu_src["city"] == "lez_antwerp"].copy(),
            },
            {
                "zone_id": "lez_ghent", "city_label": EU_TREATED_LEZ_CITIES["lez_ghent"]["label"], "country": "BE",
                "enforcement_date": "2020-01-01", "pre_cutoff": "2020-01-01",
                "win_start": "2019-01-01", "win_end": "2024-12-31", "exclude_months": (),
                "target_fleet_scope": "cars_and_vans_lez", "includes_private_cars": True,
                "is_core": False, "df": eu_src[eu_src["city"] == "lez_ghent"].copy(),
            },
            {
                "zone_id": "lez_lyon", "city_label": EU_TREATED_LEZ_CITIES["lez_lyon"]["label"], "country": "FR",
                "enforcement_date": "2022-09-01", "pre_cutoff": "2022-09-01",
                "win_start": "2019-01-01", "win_end": "2024-12-31", "exclude_months": (),
                "target_fleet_scope": "cars_and_vans_zfe", "includes_private_cars": True,
                "is_core": False, "df": eu_src[eu_src["city"] == "lez_lyon"].copy(),
            },
            {
                "zone_id": "lez_madrid", "city_label": EU_TREATED_LEZ_CITIES["lez_madrid"]["label"], "country": "ES",
                "enforcement_date": "2022-01-01", "pre_cutoff": "2022-01-01",
                "win_start": "2019-01-01", "win_end": MADRID_M30_CUTOFF, "exclude_months": (),  # !
                "target_fleet_scope": "cars_and_vans_lez", "includes_private_cars": True,
                "is_core": False, "df": eu_src[eu_src["city"] == "lez_madrid"].copy(),
            },
        ]

        zone_specs: list[dict[str, Any]] = []
        tr_series: dict[str, dict[str, Any]] = {}
        for zs in base_specs:
            zs_c = dict(zs)
            zs_c["df"] = filter_episode_df_by_spatial_scope(
                zs["df"], zs["zone_id"], scope, tags_df, is_core_paper1=bool(zs["is_core"])
            )
            zone_specs.append(zs_c)
            if zs_c["df"].empty:
                continue
            req_m = tuple(_expected_months(zs_c["win_start"], zs_c["win_end"], zs_c["enforcement_date"], exclude_months=zs_c["exclude_months"]))
            tr_st = _weather_normalize_station_monthly(
                df=zs_c["df"], pollutant="no2_ug_m3", pre_cutoff_date=zs_c["pre_cutoff"],
                win_start=zs_c["win_start"], win_end=zs_c["win_end"], required_months=req_m,
                log_scale=True, site_class_filter=None, strict_100pct_balance=True, max_workers=6,
            )
            if tr_st.empty:
                continue
            enf_ym = pd.Timestamp(zs_c["enforcement_date"]).to_period("M").strftime("%Y-%m")
            tr_m = tr_st.groupby("ym")["y_wn"].mean()
            if not set(req_m).issubset(set(tr_m.index)):
                continue
            vec = tr_m.loc[list(req_m)].to_numpy(dtype=float)
            t_pre = sum(1 for m in req_m if m < enf_ym)
            tr_series[zs_c["zone_id"]] = {
                "vec": vec,
                "months": list(req_m),
                "t_pre": int(t_pre),
                "t_post": int(len(req_m) - t_pre),
                "n_stations_bal": int(tr_st["station_id"].nunique()),
            }

        tr_full_series_cache: dict[tuple[str, str], pd.Series] = {}
        zone_spec_map = {str(zs["zone_id"]): zs for zs in zone_specs}

        def _get_treated_series_at_cutoff(zid: str, cut: str) -> pd.Series:
            ck = (zid, cut)
            if ck not in tr_full_series_cache:
                zs = zone_spec_map[zid]
                if cut == str(zs["pre_cutoff"]):
                    s = pd.Series(tr_series[zid]["vec"], index=tr_series[zid]["months"], dtype=float)
                    tr_full_series_cache[ck] = s.reindex(pooled_months)
                else:
                    req_m = tuple(tr_series[zid]["months"])
                    tr_st = _weather_normalize_station_monthly(
                        df=zs["df"], pollutant="no2_ug_m3", pre_cutoff_date=cut,
                        win_start=zs["win_start"], win_end=zs["win_end"], required_months=req_m,
                        log_scale=True, site_class_filter=None, strict_100pct_balance=True, max_workers=6,
                    )
                    if tr_st.empty:
                        s = pd.Series(tr_series[zid]["vec"], index=tr_series[zid]["months"], dtype=float)
                    else:
                        s = tr_st.groupby("ym")["y_wn"].mean().reindex(list(req_m))
                    tr_full_series_cache[ck] = s.reindex(pooled_months)
            return tr_full_series_cache[ck]

        def _eval_cohort(
            pool_key: str,
            don_df: pd.DataFrame,
            selected_zids: Sequence[str],
            primary_mode: str,
        ) -> tuple[dict[str, Any], dict[str, float]]:
            sel_specs = [zs for zs in zone_specs if zs["zone_id"] in selected_zids and zs["zone_id"] in tr_series]
            unique_cuts = sorted({str(zs["pre_cutoff"]) for zs in sel_specs})
            city_ctry = don_df.drop_duplicates("city").set_index("city")["country"].to_dict()
            pivs = {c: _get_donor_piv(pool_key, don_df, c) for c in unique_cuts}
            common_d = sorted(set.intersection(*(set(p.index) for p in pivs.values())))
            don_ctrys = [str(city_ctry[c]) for c in common_d]

            zids = [str(zs["zone_id"]) for zs in sel_specs]
            t_vecs = [tr_series[z]["vec"] for z in zids]
            d_mats = [pivs[str(zs["pre_cutoff"])].loc[common_d, tr_series[zs["zone_id"]]["months"]].to_numpy(dtype=float) for zs in sel_specs]
            full_mats: list[np.ndarray] = []
            for idx_s, zs in enumerate(sel_specs):
                cut_s = str(zs["pre_cutoff"])
                m_s = tr_series[zs["zone_id"]]["months"]
                tr_rows_s = np.vstack([
                    _get_treated_series_at_cutoff(z_other, cut_s).loc[m_s].to_numpy(dtype=float)
                    for z_other in zids
                ])
                tr_rows_s[idx_s] = t_vecs[idx_s]
                full_mats.append(np.vstack([tr_rows_s, d_mats[idx_s]]))
            t_pres = [tr_series[z]["t_pre"] for z in zids]
            t_ctrys = [str(zs["country"]) for zs in sel_specs]

            res = estimate_unbalanced_cohort_staggered_sdid(
                zone_ids=zids,
                treated_vecs=t_vecs,
                donor_mats=d_mats,
                t_pre_list=t_pres,
                treated_countries=t_ctrys,
                donor_countries=don_ctrys,
                n_placebo_cohorts=n_placebo_cohorts,
                seed=seed,
                primary_mode=primary_mode,
                full_slot_mats=full_mats,
            )
            per_zone_pct = {
                z: float(100.0 * (np.exp(t_val) - 1.0))
                for z, t_val in zip(zids, res["tau_per_unit"])
            }
            return res, per_zone_pct

        # Determine active 72-mo balanced UK zones & all active UK zones for this spatial_scope
        uk_all_candidates = [
            "london_wave2_inner", "caz_bath", "caz_birmingham", "caz_portsmouth",
            "caz_bradford", "caz_bristol", "caz_tyneside", "caz_sheffield", "lez_glasgow",
        ]
        uk5_zids = [z for z in ["london_wave2_inner", "caz_portsmouth", "caz_bristol", "caz_tyneside", "lez_glasgow"] if z in tr_series]
        uk9_zids = [z for z in uk_all_candidates if z in tr_series]
        uk8_zids = [z for z in uk9_zids if z != "london_wave2_inner"]
        all16_zids = [str(zs["zone_id"]) for zs in zone_specs if zs["zone_id"] in tr_series]

        b_uk5, _ = _eval_cohort("uk_non_charging_caz", don_uk_2024, uk5_zids, primary_mode="unstratified")
        b_uk9, uk_dom_pct_9 = _eval_cohort("uk_non_charging_caz", don_uk_2024, uk9_zids, primary_mode="unstratified")
        b_uk8, _ = _eval_cohort("uk_non_charging_caz", don_uk_2024, uk8_zids, primary_mode="unstratified")

        b_uk5_pure, _ = _eval_cohort("uk_pure_no_defra_cap", don_uk_pure_2024, uk5_zids, primary_mode="unstratified")
        b_uk9_pure, _ = _eval_cohort("uk_pure_no_defra_cap", don_uk_pure_2024, uk9_zids, primary_mode="unstratified")
        b_uk8_pure, _ = _eval_cohort("uk_pure_no_defra_cap", don_uk_pure_2024, uk8_zids, primary_mode="unstratified")

        c_paneu_uk9, paneu_pct_9 = _eval_cohort("pan_european_urban_non_lez", don_pan_eu_2024, uk9_zids, primary_mode="stratified")
        c_wneu_uk9, _ = _eval_cohort("western_northern_eu_non_lez", don_wn_eu_2024, uk9_zids, primary_mode="stratified")
        c_paneu_all16, _ = _eval_cohort("pan_european_urban_non_lez", don_pan_eu_2024, all16_zids, primary_mode="stratified")
        c_wneu_all16, _ = _eval_cohort("western_northern_eu_non_lez", don_wn_eu_2024, all16_zids, primary_mode="stratified")

        zone_est_no2 = (
            zone_est_all[
                (zone_est_all["spatial_scope"] == scope)
                & (zone_est_all["pollutant"] == "no2_ug_m3")
                & (zone_est_all["site_class"] == "all_sites")
            ]
            if not zone_est_all.empty and "spatial_scope" in zone_est_all.columns
            else pd.DataFrame()
        )

        # --- BLOCK A: uk_72mo_attrition_audit ---
        for zs in zone_specs:
            if zs["country"] != "GB":
                continue
            zid = str(zs["zone_id"])
            raw_df = zs["df"].copy()
            if raw_df.empty:
                out_rows.append(
                    {
                        "spatial_scope": scope,
                        "zero_inside_flag": True,
                        "block": "uk_72mo_attrition_audit",
                        "estimator": "city_specific_sdid",
                        "donor_pool": "audit_72mo_panel",
                        "pollutant": "no2_ug_m3",
                        "subgroup": zid,
                        "zone_id": zid,
                        "city_label": zs["city_label"],
                        "enforcement_date": zs["enforcement_date"],
                        "target_fleet_scope": zs["target_fleet_scope"],
                        "includes_private_cars": bool(zs["includes_private_cars"]),
                        "included_in_72mo_balanced": False,
                        "n_stations_total_raw": 0,
                        "n_stations_72mo_balanced": 0,
                        "best_station_id": "",
                        "best_station_first_month": "",
                        "best_station_last_month": "",
                        "best_station_valid_months_72": 0,
                        "best_station_missing_months_72": 72,
                        "missing_months_list": "",
                        "exclusion_reason": f"ZERO_INSIDE_FLAG ({scope}): 0 AURN monitors strictly inside statutory polygon (recovered in inside_plus_50m_border).",
                        "natural_window": f"{zs['win_start']}..{zs['win_end']}",
                        "natural_t_pre_months": np.nan,
                        "natural_t_post_months": np.nan,
                        "panel_2019_2024_window": f"{zs['win_start']}..{zs['win_end']}",
                        "panel_2019_2024_t_pre_months": np.nan,
                        "panel_2019_2024_t_post_months": np.nan,
                        "window_design": f"{zs['win_start']}..{zs['win_end']}",
                        "t_pre_months": np.nan,
                        "t_post_months": np.nan,
                    }
                )
                continue

            raw_df["date"] = pd.to_datetime(raw_df["date"])
            raw_df = raw_df[
                (raw_df["date"] >= pooled_start)
                & (raw_df["date"] <= pooled_end)
                & (raw_df["site_class"].isin(["roadside_kerbside", "urban_background"]))
            ].dropna(subset=["no2_ug_m3"]).copy()
            raw_df["ym"] = raw_df["date"].dt.to_period("M").astype(str)
            st_stats = []
            for sid, sg in raw_df.groupby("station_id"):
                mc = sg.groupby("ym").size()
                good = sorted(mc[mc >= 10].index.tolist())
                miss = sorted(pooled_m_set - set(good))
                st_stats.append((len(good), str(sid), good[0] if good else "", good[-1] if good else "", miss))
            st_stats.sort(key=lambda x: (-x[0], x[1]))
            n_st_raw = len(st_stats)
            n_st_72 = sum(1 for s in st_stats if s[0] == 72)
            best_good, best_sid, best_first, best_last, best_miss = st_stats[0] if st_stats else (0, "", "", "", [])
            ts_info = tr_series.get(zid, {"t_pre": np.nan, "t_post": np.nan})

            def _lookup_z(pool_t: str) -> tuple[float, float, float, str, float, float]:
                if zone_est_no2.empty:
                    return float("nan"), float("nan"), float("nan"), "", float("nan"), float("nan")
                sub_z = zone_est_no2[(zone_est_no2["zone_id"] == zid) & (zone_est_no2["donor_pool"] == pool_t)]
                if sub_z.empty:
                    return float("nan"), float("nan"), float("nan"), "", float("nan"), float("nan")
                r0 = sub_z.iloc[0]
                return (
                    float(r0["pct_sdid_log"]), float(r0["p_fp_perm_log"]), float(r0["p_fp_t_log"]),
                    str(r0.get("window", "")), float(r0.get("t_pre_months", np.nan)), float(r0.get("t_post_months", np.nan)),
                )

            uk_nat_pct, uk_nat_pp, uk_nat_pt, nat_win, nat_tpre, nat_tpost = _lookup_z("national_non_lez")
            eu_nat_pct, eu_nat_pp, eu_nat_pt, eu_win, eu_tpre, eu_tpost = _lookup_z("pan_european_urban_non_lez")
            if not nat_win:
                nat_win, nat_tpre, nat_tpost = eu_win, eu_tpre, eu_tpost

            out_rows.append(
                {
                    "spatial_scope": scope,
                    "zero_inside_flag": False,
                    "block": "uk_72mo_attrition_audit",
                    "estimator": "city_specific_sdid",
                    "donor_pool": "audit_72mo_panel",
                    "pollutant": "no2_ug_m3",
                    "subgroup": zid,
                    "zone_id": zid,
                    "city_label": zs["city_label"],
                    "enforcement_date": zs["enforcement_date"],
                    "target_fleet_scope": zs["target_fleet_scope"],
                    "includes_private_cars": bool(zs["includes_private_cars"]),
                    "included_in_72mo_balanced": bool(n_st_72 > 0),
                    "n_stations_total_raw": int(n_st_raw),
                    "n_stations_72mo_balanced": int(n_st_72),
                    "best_station_id": best_sid,
                    "best_station_first_month": best_first,
                    "best_station_last_month": best_last,
                    "best_station_valid_months_72": int(best_good),
                    "best_station_missing_months_72": int(72 - best_good),
                    "missing_months_list": ";".join(best_miss),
                    "exclusion_reason": f"INCLUDED ({n_st_72}/{n_st_raw} stations reach 72/72)" if n_st_72 > 0 else f"OMITTED (mechanical 72-mo gate; best {best_sid} has {best_good}/72)",
                    "natural_window": nat_win,
                    "natural_t_pre_months": int(nat_tpre) if np.isfinite(nat_tpre) else np.nan,
                    "natural_t_post_months": int(nat_tpost) if np.isfinite(nat_tpost) else np.nan,
                    "panel_2019_2024_window": f"{zs['win_start']}..{zs['win_end']}",
                    "panel_2019_2024_t_pre_months": int(ts_info["t_pre"]) if np.isfinite(ts_info["t_pre"]) else np.nan,
                    "panel_2019_2024_t_post_months": int(ts_info["t_post"]) if np.isfinite(ts_info["t_post"]) else np.nan,
                    "window_design": f"{zs['win_start']}..{zs['win_end']}",
                    "t_pre_months": int(ts_info["t_pre"]) if np.isfinite(ts_info["t_pre"]) else np.nan,
                    "t_post_months": int(ts_info["t_post"]) if np.isfinite(ts_info["t_post"]) else np.nan,
                    "indiv_uk_dom_pct": uk_nat_pct,
                    "indiv_uk_dom_p_fp_perm": uk_nat_pp,
                    "indiv_uk_dom_p_fp_t": uk_nat_pt,
                    "indiv_uk_dom_2019_2024_pct": uk_dom_pct_9.get(zid, float("nan")),
                    "indiv_pan_eu_pct": eu_nat_pct,
                    "indiv_pan_eu_p_fp_perm": eu_nat_pp,
                    "indiv_pan_eu_p_fp_t": eu_nat_pt,
                    "indiv_pan_eu_2019_2024_pct": paneu_pct_9.get(zid, float("nan")),
                }
            )

        # --- BLOCK B: domestic_uk_pooled_sdid ---
        for dp_name, sg_name, z_list, w_des, res in [
            ("uk_non_charging_caz", "uk_balanced_5_zones", uk5_zids, "balanced_72mo_2019_01_to_2024_12", b_uk5),
            ("uk_non_charging_caz", "uk_all_9_post2020_zones", uk9_zids, "unbalanced_matched_window_within_2019_2024", b_uk9),
            ("uk_non_charging_caz", "uk_all_8_non_london_caz", uk8_zids, "unbalanced_matched_window_within_2019_2024", b_uk8),
            ("uk_pure_no_defra_cap", "uk_balanced_5_zones", uk5_zids, "balanced_72mo_2019_01_to_2024_12", b_uk5_pure),
            ("uk_pure_no_defra_cap", "uk_all_9_post2020_zones", uk9_zids, "unbalanced_matched_window_within_2019_2024", b_uk9_pure),
            ("uk_pure_no_defra_cap", "uk_all_8_non_london_caz", uk8_zids, "unbalanced_matched_window_within_2019_2024", b_uk8_pure),
        ]:
            out_rows.append(
                {
                    "spatial_scope": scope,
                    "block": "domestic_uk_pooled_sdid",
                    "estimator": "staggered_cohort_sdid",
                    "donor_pool": dp_name,
                    "pollutant": "no2_ug_m3",
                    "subgroup": sg_name,
                    "window_design": w_des,
                    "primary_inference_method": str(res["unstrat_inference_method"]),
                    "inference_method": str(res["unstrat_inference_method"]),
                    "unstrat_inference_method": str(res["unstrat_inference_method"]),
                    "n_valid_perm_draws": int(res["n_valid_perm_draws_unstrat"]),
                    "n_target_perm_draws": int(res["n_target_perm_draws"]),
                    "primary_p_value": res["p_fp_perm_log"],
                    "n_treated_zones": int(res["n_treated_zones"]),
                    "n_never_treated_donors": int(res["n_never_treated_donors"]),
                    "df_t_donors": int(res["df_t_donors"]),
                    "treated_zones_list": ";".join(z_list),
                    "tau_pooled_log": res["tau_pooled_log"],
                    "pct_pooled_log": res["pct_pooled_log"],
                    "se_placebo_log": res["se_placebo_log"],
                    "se_fp_log": res["se_fp_log"],
                    "p_fp_perm_log": res["p_fp_perm_log"],
                    "p_val_perm_log": res["p_val_perm_log"],
                    "p_fp_t_log": res["p_fp_t_log"],
                    "mean_placebo_log": res["mean_placebo_log"],
                    "ci_low_fp_perm_log": res["ci_low_fp_perm_log"],
                    "ci_high_fp_perm_log": res["ci_high_fp_perm_log"],
                    "ci_low_fp_perm_pct": _pct(res["ci_low_fp_perm_log"]),
                    "ci_high_fp_perm_pct": _pct(res["ci_high_fp_perm_log"]),
                    "ci_low_fp_t_log": res["ci_low_fp_t_log"],
                    "ci_high_fp_t_log": res["ci_high_fp_t_log"],
                    "ci_low_fp_t_pct": _pct(res["ci_low_fp_t_log"]),
                    "ci_high_fp_t_pct": _pct(res["ci_high_fp_t_log"]),
                    "se_fp_strat_log": res["se_fp_strat_log"],
                    "p_fp_perm_strat_log": res["p_fp_perm_strat_log"],
                    "p_val_perm_strat_log": res["p_val_perm_strat_log"],
                    "p_fp_t_strat_log": res["p_fp_t_strat_log"],
                    "mean_placebo_strat_log": res["mean_placebo_strat_log"],
                    "ci_low_fp_perm_strat_pct": _pct(res["ci_low_fp_perm_strat_log"]),
                    "ci_high_fp_perm_strat_pct": _pct(res["ci_high_fp_perm_strat_log"]),
                    "ci_low_fp_t_strat_pct": _pct(res["ci_low_fp_t_strat_log"]),
                    "ci_high_fp_t_strat_pct": _pct(res["ci_high_fp_t_strat_log"]),
                    "stratification_scheme": res["stratification_scheme"],
                    "loo_min_pct": res["loo_min_pct"],
                    "loo_min_dropped_zone": res["loo_min_dropped_zone"],
                    "loo_max_pct": res["loo_max_pct"],
                    "loo_max_dropped_zone": res["loo_max_dropped_zone"],
                    "loo_max_p_fp_perm": res["loo_max_p_fp_perm"],
                }
            )

        # --- BLOCK C: pan_eu_and_wne_all9_uk_and_all16_sensitivity ---
        for dp_name, sg_name, z_list, res in [
            ("pan_european_urban_non_lez", "uk_all_9_post2020_zones", uk9_zids, c_paneu_uk9),
            ("western_northern_eu_non_lez", "uk_all_9_post2020_zones", uk9_zids, c_wneu_uk9),
            ("pan_european_urban_non_lez", "all_16_post2020_zones_no_london_dup", all16_zids, c_paneu_all16),
            ("western_northern_eu_non_lez", "all_16_post2020_zones_no_london_dup", all16_zids, c_wneu_all16),
        ]:
            out_rows.append(
                {
                    "spatial_scope": scope,
                    "block": "pan_eu_and_wne_all9_uk_and_all16_sensitivity",
                    "estimator": "staggered_cohort_sdid",
                    "donor_pool": dp_name,
                    "pollutant": "no2_ug_m3",
                    "subgroup": sg_name,
                    "window_design": "unbalanced_matched_window_within_2019_2024",
                    "primary_inference_method": str(res["strat_inference_method"]),
                    "inference_method": str(res["strat_inference_method"]),
                    "unstrat_inference_method": str(res["unstrat_inference_method"]),
                    "n_valid_perm_draws": int(res["n_valid_perm_draws_strat"]),
                    "n_target_perm_draws": int(res["n_target_perm_draws"]),
                    "primary_p_value": res["p_fp_perm_strat_log"],
                    "n_treated_zones": int(res["n_treated_zones"]),
                    "n_never_treated_donors": int(res["n_never_treated_donors"]),
                    "df_t_donors": int(res["df_t_donors"]),
                    "treated_zones_list": ";".join(z_list),
                    "tau_pooled_log": res["tau_pooled_log"],
                    "pct_pooled_log": res["pct_pooled_log"],
                    "se_placebo_log": res["se_placebo_log"],
                    "se_fp_log": res["se_fp_log"],
                    "p_fp_perm_log": res["p_fp_perm_log"],
                    "p_val_perm_log": res["p_val_perm_log"],
                    "p_fp_t_log": res["p_fp_t_log"],
                    "mean_placebo_log": res["mean_placebo_log"],
                    "ci_low_fp_perm_log": res["ci_low_fp_perm_log"],
                    "ci_high_fp_perm_log": res["ci_high_fp_perm_log"],
                    "ci_low_fp_perm_pct": _pct(res["ci_low_fp_perm_log"]),
                    "ci_high_fp_perm_pct": _pct(res["ci_high_fp_perm_log"]),
                    "ci_low_fp_t_log": res["ci_low_fp_t_log"],
                    "ci_high_fp_t_log": res["ci_high_fp_t_log"],
                    "ci_low_fp_t_pct": _pct(res["ci_low_fp_t_log"]),
                    "ci_high_fp_t_pct": _pct(res["ci_high_fp_t_log"]),
                    "se_fp_strat_log": res["se_fp_strat_log"],
                    "p_fp_perm_strat_log": res["p_fp_perm_strat_log"],
                    "p_val_perm_strat_log": res["p_val_perm_strat_log"],
                    "p_fp_t_strat_log": res["p_fp_t_strat_log"],
                    "mean_placebo_strat_log": res["mean_placebo_strat_log"],
                    "ci_low_fp_perm_strat_pct": _pct(res["ci_low_fp_perm_strat_log"]),
                    "ci_high_fp_perm_strat_pct": _pct(res["ci_high_fp_perm_strat_log"]),
                    "ci_low_fp_t_strat_pct": _pct(res["ci_low_fp_t_strat_log"]),
                    "ci_high_fp_t_strat_pct": _pct(res["ci_high_fp_t_strat_log"]),
                    "stratification_scheme": res["stratification_scheme"],
                    "loo_min_pct": res["loo_min_pct"],
                    "loo_min_dropped_zone": res["loo_min_dropped_zone"],
                    "loo_max_pct": res["loo_max_pct"],
                    "loo_max_dropped_zone": res["loo_max_dropped_zone"],
                    "loo_max_p_fp_perm": res["loo_max_p_fp_perm"],
                }
            )

        # --- BLOCK D: bh_fdr_table4_subgroups (computed cleanly per spatial_scope) ---
        if not pooled_all_csv.empty:
            p_sc = pooled_all_csv[
                (pooled_all_csv["spatial_scope"] == scope) & (pooled_all_csv["is_primary_subgroup"].astype(bool))
            ].copy().reset_index(drop=True)
            if not p_sc.empty:
                p_sc["q_bh_fdr_all48_combined"] = compute_benjamini_hochberg_fdr(p_sc["primary_p_value"].to_numpy(dtype=float))
                for poll, fam_name in [
                    ("no2_ug_m3", "no2_primary_sdid_and_mcnnm_m24"),
                    ("no_ug_m3", "no_secondary_sdid_and_mcnnm_m24"),
                ]:
                    sub_f = p_sc[p_sc["pollutant"] == poll].copy().reset_index(drop=True)
                    if sub_f.empty:
                        continue
                    raw_p = sub_f["primary_p_value"].to_numpy(dtype=float)
                    sub_f["q_bh_fdr"] = compute_benjamini_hochberg_fdr(raw_p)
                    sub_f["bh_rank_in_family"] = stats.rankdata(raw_p, method="min").astype(int)
                    sub_f["q_bh_fdr_within_estimator"] = np.nan
                    for est_name in sub_f["estimator"].unique():
                        m_e = sub_f["estimator"] == est_name
                        sub_f.loc[m_e, "q_bh_fdr_within_estimator"] = compute_benjamini_hochberg_fdr(
                            sub_f.loc[m_e, "primary_p_value"].to_numpy(dtype=float)
                        )
                    for _, r in sub_f.iterrows():
                        out_rows.append(
                            {
                                "spatial_scope": scope,
                                "block": "bh_fdr_table4_subgroups",
                                "estimator": str(r["estimator"]),
                                "donor_pool": str(r["donor_pool"]),
                                "pollutant": poll,
                                "subgroup": str(r["subgroup"]),
                                "n_treated_zones": int(r["n_treated_zones"]),
                                "n_never_treated_donors": int(r["n_never_treated_donors"]),
                                "df_t_donors": int(r["df_t_donors"]),
                                "tau_pooled_log": float(r["tau_pooled_log"]),
                                "pct_pooled_log": float(r["pct_pooled_log"]),
                                "primary_inference_method": str(r["primary_inference_method"]),
                                "inference_method": str(r.get("inference_method", r["primary_inference_method"])),
                                "n_valid_perm_draws": int(r["n_valid_perm_draws"]) if pd.notna(r.get("n_valid_perm_draws")) else np.nan,
                                "n_target_perm_draws": int(r["n_target_perm_draws"]) if pd.notna(r.get("n_target_perm_draws")) else np.nan,
                                "primary_p_value": float(r["primary_p_value"]),
                                "p_fp_perm_strat_log": float(r["p_fp_perm_strat_log"]),
                                "p_fp_t_strat_log": float(r["p_fp_t_strat_log"]),
                                "fdr_family": fam_name,
                                "fdr_family_size": int(len(sub_f)),
                                "bh_rank_in_family": int(r["bh_rank_in_family"]),
                                "raw_p_value": float(r["primary_p_value"]),
                                "q_bh_fdr": float(r["q_bh_fdr"]),
                                "survives_fdr_05": bool(r["q_bh_fdr"] < 0.05),
                                "survives_fdr_10": bool(r["q_bh_fdr"] < 0.10),
                                "q_bh_fdr_within_estimator": float(r["q_bh_fdr_within_estimator"]),
                                "q_bh_fdr_all48_combined": float(r["q_bh_fdr_all48_combined"]),
                            }
                        )

    out_df = pd.DataFrame(out_rows)
    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_TABLES_DIR / "staggered_uk_decomposition_and_all9.csv"
    out_df.to_csv(out_path, index=False)
    print(f"[staggered/uk-decomp] Saved {out_path.name} ({len(out_df)} rows across {list(spatial_scopes)}).", flush=True)
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Polygon-Clipped Staggered European LEZ SDID, MC-NNM & Audits (Wave 1B / #33)")
    parser.add_argument("--pooled-only", action="store_true")
    parser.add_argument("--uk-decomposition", action="store_true")
    parser.add_argument("--n-boot-stage12", type=int, default=250)
    args = parser.parse_args()

    if args.uk_decomposition:
        run_uk_decomposition_and_all9()
        return

    out = run_staggered_european_lez_pipeline(n_boot_stage12=args.n_boot_stage12, pooled_only=args.pooled_only)
    run_uk_decomposition_and_all9()
    print("\n=== POOLED STAGGERED EUROPEAN LEZ RESULTS (inside_polygon, NO2 & NO) ===")
    p = out["pooled"]
    p_in = p[p["spatial_scope"] == "inside_polygon"]
    cols = [
        "estimator", "subgroup", "donor_pool", "pollutant", "n_treated_zones",
        "n_never_treated_donors", "pct_pooled_log", "p_fp_t_log", "p_fp_perm_log",
        "p_fp_perm_strat_log", "honestdid_mbar_breakdown_log",
    ]
    print(p_in[cols].to_string(index=False))


if __name__ == "__main__":
    main()
