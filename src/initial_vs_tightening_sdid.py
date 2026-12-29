"""2015–2024 Initial-Launch vs. Mature-Tightening Staggered SDID .

Tests the central compliance-saturation / diminishing-returns mechanism directly across
Europe's 10-year (2015–2024) LEZ/CAZ rollout using strictly polygon-clipped stations
`), read-only imports
from `src/staggered_lez_sdid.py` , Madrid M-30 truncation <= 2023-12-31
, and 100% US Gov Public Domain NASA POWER MERRA-2 meteorology:

  1. Re-aggregates cached 2013–2025 EEA E1a parquets back to 2015-01-01 (zero multi-GB EEA
     downloads) + downloads only ~60 MB net-new 2015 DEFRA AURN, 2015 Imperial LAQN, and
     2015–2024 NASA POWER daily weather JSON.
  2. Applies an audited 2015–2019 donor-purity blocklist (`donor_inventory_2015_2024.csv`),
     strictly excluding `eu_linz` (2016 IG-L), `eu_stavanger` (2018 toll ring), Rotterdam-ring
     NL (`schiedam, ridderkerk, vlaardingen, maassluis`), `nl_veldhoven`, 5 NL rural towers,
     and 8 UK CAP cities, while unlocking 4 pure NL urban cities (`groningen, nijmegen,
     heerlen, dordrecht`) -> >= 35 (target ~40–49) pure balanced donors + `no_de_purity` sens.
  3. Estimates 3-tier polygon-clipped SDID across co-primary specs (`pan_eu_pure_2015_2024`,
     `wn_eu_oxcgrt_pure_2015_2024` [retained spec key for the Western/Northern-EU geographic
     pool restriction; `Z_co=None, cov_weight=0.0`, since OxCGRT stringency begins 2020-01 and
     cannot match pre-2020 Tier 1 launches and is used solely in post-2020 single-city covariate
     checks], `decovid_pure_2015_2024`, `no_de_purity`):
       - Tier 1 (Early Initial, 2017–2019, 100% pre-COVID post): Antwerp Ph1, Brussels Ph1,
         Madrid Central (n_inside=1 flagged), Paris Intra-Muros 2017, London W1 Central 2019.
       - Tier 2 (Mature Tightenings & Outer Expansions, 2020–2023): Antwerp Ph2, Brussels
         Euro 4 (post-2020-01 Euro 3 ban), Madrid M-30 (<= 2023-12-31 primary + 2024 sens.),
         Paris Intra-Muros 2019 (same-footprint), Paris A86 Annulus 2021 (disjoint), London W3.
       - Tier 3 (Late Initial, 2020–2023): Polygon-clipped UK CAZs/LEZs + Ghent + Lyon.
  4. Runs B = 1,000 shared-donor matched-calendar paired permutation tests (`p_perm_pair`),
     exact 2^K sign-flip tests, LOO dropping Madrid (n_inside=1), strict same-footprint pairs
     (Antwerp Ph1->Ph2, Brussels Ph1->Euro4, Paris Intra-muros 2017->2019), Tier 1 vs. Tier 3
     & Tier 3 vs. Tier 2 contrasts, and Benjamini–Hochberg FDR q-values.

Outputs:
  - outputs/tables/donor_inventory_2015_2024.csv
  - outputs/tables/initial_vs_tightening_zone_estimates.csv
  - outputs/tables/initial_vs_tightening_paired_tests.csv
  - outputs/tables/initial_vs_tightening_event_study.csv

Usage:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \\
        .venv/bin/python -m src.initial_vs_tightening_sdid
"""

from __future__ import annotations

import concurrent.futures
import itertools
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rdata
import requests

from src.donor_cities_sdid import (
    FR_DONOR_CITIES,
    NL_DONOR_CITIES,
    NL_ROTTERDAM_RING_CITIES,
    NL_URBAN_EXCLUDED_CITIES,
    UK_DEFRA_CAP_FLAGGED_CITIES,
    UK_DONOR_CITIES,
    WESTERN_NORTHERN_EU_COUNTRIES,
    _build_balanced_matrix,
    _expected_months,
    _weather_normalize_station_monthly,
)
from src.donor_pool_eu import (
    EU_NON_LEZ_DONOR_CITIES,
    WN_EXTRA_NON_LEZ_DONOR_CITIES,
    classify_eea_site_class,
)
from src.sdid_inference import estimate_sdid_point, run_sdid_inference
from src.stage1_dml import DEFAULT_WEATHER_COLS, apply_audit_cleaning
# strictly read-only imports from src/staggered_lez_sdid.py
from src.staggered_lez_sdid import (
    EU_TREATED_LEZ_CITIES,
    MADRID_M30_CUTOFF,
    UK_CAZ_TREATED_CITIES,
    compute_benjamini_hochberg_fdr,
)
from src.station_coords import load_all_station_polygon_tags
from src.weather_power import fetch_nasa_power_daily

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = REPO_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = REPO_ROOT / "data" / "processed"
OUTPUT_TABLES_DIR = REPO_ROOT / "outputs" / "tables"

HDR = {"User-Agent": "AvernsysLabsResearch/0.2 (academic-lez-study)"}
AURN_RDATA_URL = "https://uk-air.defra.gov.uk/openair/R_data/{code}_{year}.RData"
LAQN_SITE_API = "https://api.erg.ic.ac.uk/AirQuality/Data/Site/SiteCode={code}/StartDate={start}/EndDate={end}/Json"

# Audited 2015-2019 donor-purity blocklist 
PURITY_EXCLUSION_REASONS: dict[str, str] = {
    "eu_linz": "2016_austrian_ig_l_a1_lez_policy",
    "eu_stavanger": "2018_norwegian_toll_ring_policy",
    **{c: "rotterdam_2016_2019_lez_ring_spillover" for c in NL_ROTTERDAM_RING_CITIES},
    "nl_veldhoven": "eindhoven_suburb_spillover",
    **{c: "nl_rural_background_tower" for c in NL_URBAN_EXCLUDED_CITIES if c not in NL_ROTTERDAM_RING_CITIES and c != "nl_veldhoven"},
    **{c: "uk_defra_clean_air_plan_city" for c in UK_DEFRA_CAP_FLAGGED_CITIES},
}

# Pure NL urban non-LEZ cities unlocked for 2015-2024
PURE_NL_URBAN_CITIES: frozenset[str] = frozenset({
    "nl_groningen",
    "nl_nijmegen",
    "nl_heerlen",
    "nl_dordrecht",
    "nl_arnhem",
    "nl_zwolle",
    "nl_breda",
    "nl_enschede",
})

W3_ANTIC_MONTHS: tuple[str, ...] = (
    "2022-11", "2022-12", "2023-01", "2023-02", "2023-03",
    "2023-04", "2023-05", "2023-06", "2023-07", "2023-08",
)
COVID_LOCK_2020_2021: tuple[str, ...] = (
    "2020-03", "2020-04", "2020-05", "2020-06", "2020-07", "2020-08", "2020-09",
    "2020-10", "2020-11", "2020-12", "2021-01", "2021-02", "2021-03", "2021-04", "2021-05",
)
COVID_W23_PRE_2020_2021: tuple[str, ...] = (
    "2020-11", "2020-12", "2021-01", "2021-02", "2021-03", "2021-04",
)


def classify_donor_purity_2015_2024(city_id: str) -> tuple[bool, str]:
    """Return `(is_pure_2015_2024, exclusion_reason)` under the audited blocklist."""
    if city_id in PURITY_EXCLUSION_REASONS:
        return False, PURITY_EXCLUSION_REASONS[city_id]
    return True, "pure_non_lez_urban"


# ---------------------------------------------------------------------------
# Fast 2015-2024 Data Backfill (Cached EEA E1a + ~60 MB 2015 AURN/LAQN/POWER)
# ---------------------------------------------------------------------------


def _load_eea_station_lookup() -> tuple[dict[str, tuple[str, str]], dict[str, str]]:
    """Build SamplingPoint/NatCode -> (eoi_code, site_class) and EOI -> site_class from eea_metadata.csv."""
    m = pd.read_csv(DATA_RAW_DIR / "aq" / "eea_metadata.csv", sep="\t", low_memory=False)
    m = m[m["AirPollutant"] == "NO2"].copy()
    sp_map: dict[str, tuple[str, str]] = {}
    eoi_sc: dict[str, str] = {}
    for _, r in m.iterrows():
        eoi = str(r.get("AirQualityStationEoICode", "")).strip()
        if not eoi or eoi == "nan":
            continue
        sc = classify_eea_site_class(
            str(r.get("AirQualityStationType", "")).lower(),
            str(r.get("AirQualityStationArea", "")).lower(),
        )
        sp = str(r["SamplingPoint"]).strip()
        sp_map[sp] = (eoi, sc)
        sp_map[sp.split("/")[-1]] = (eoi, sc)
        nat = str(r.get("AirQualityStationNatCode", "")).strip()
        if nat and nat != "nan":
            sp_map[nat] = (eoi, sc)
        if eoi not in eoi_sc or sc in ("roadside_kerbside", "urban_background"):
            eoi_sc[eoi] = sc
    return sp_map, eoi_sc


def _read_eea_e1a_no2_daily(
    pq_path: Path,
    sp_map: dict[str, tuple[str, str]],
    eoi_sc: dict[str, str],
    start_date: str = "2015-01-01",
    end_date: str = "2024-12-31",
) -> pd.DataFrame | None:
    """Aggregate one cached EEA E1a hourly/daily Parquet to daily NO2 (>=18 h/day)."""
    try:
        df = pd.read_parquet(pq_path)
        if df.empty or "Start" not in df.columns or "Value" not in df.columns:
            return None
        if "Pollutant" in df.columns:
            p0 = pd.to_numeric(df["Pollutant"].iloc[0], errors="coerce")
            if pd.notna(p0) and int(p0) != 8:
                return None
        sp_val = str(df["Samplingpoint"].iloc[0]).strip() if "Samplingpoint" in df.columns else pq_path.stem
        sp_tail = sp_val.split("/")[-1]
        meta = sp_map.get(sp_val) or sp_map.get(sp_tail) or sp_map.get(pq_path.stem)
        if meta is None:
            # Handle Spanish/EEA SamplingPoint strings like `ES/SP_28079035_8_8` using AirQualityStationNatCode
            for part in sp_tail.split("_"):
                if len(part) >= 5 and part in sp_map:
                    meta = sp_map[part]
                    break
        if meta is None:
            # Try extracting EOI directly from filename or Samplingpoint
            eoi_guess = ""
            for tok in [sp_val, pq_path.stem]:
                for cand_eoi in eoi_sc:
                    if cand_eoi in tok:
                        eoi_guess = cand_eoi
                        break
                if eoi_guess:
                    break
            if not eoi_guess:
                return None
            meta = (eoi_guess, eoi_sc[eoi_guess])
        eoi, sc = meta
        if sc not in ("roadside_kerbside", "urban_background"):
            return None
        if "Validity" in df.columns:
            df = df[pd.to_numeric(df["Validity"], errors="coerce") >= 1].copy()
        if df.empty:
            return None
        dt = pd.to_datetime(df["Start"], errors="coerce", utc=True).dt.tz_localize(None)
        m_dt = (dt >= pd.Timestamp(start_date)) & (dt <= pd.Timestamp(end_date) + pd.Timedelta(days=1))
        df = df[m_dt].copy()
        if df.empty:
            return None
        val = pd.to_numeric(df["Value"], errors="coerce")
        if "Unit" in df.columns:
            u = df["Unit"].astype(str).str.lower()
            val = val.where(~u.str.contains("mg"), val * 1000.0)
        val = val.where((val >= 0.0) & (val <= 500.0), np.nan)
        tmp = pd.DataFrame({"date": dt[m_dt].dt.floor("D"), "no2_ug_m3": val})
        agg_type = str(df["AggType"].iloc[0]).lower() if "AggType" in df.columns else "hour"
        if "hour" in agg_type:
            d = tmp.groupby("date", as_index=False).agg(no2_ug_m3=("no2_ug_m3", "mean"), n=("no2_ug_m3", "count"))
            d = d[d["n"] >= 18][["date", "no2_ug_m3"]]
        else:
            d = tmp.groupby("date", as_index=False).agg(no2_ug_m3=("no2_ug_m3", "mean"))
        if d.empty:
            return None
        d["raw_station_code"] = eoi
        d["site_class"] = sc
        return d
    except Exception:
        return None


def _fetch_aurn_2015_site(code: str, cache_dir: Path) -> pd.DataFrame | None:
    """Download/cache ONLY year 2015 DEFRA AURN hourly RData for one site."""
    cp = cache_dir / f"aurn_no2_2015_{code}.parquet"
    if cp.exists():
        return pd.read_parquet(cp)
    try:
        r = requests.get(AURN_RDATA_URL.format(code=code, year=2015), headers=HDR, timeout=25)
        if r.status_code != 200 or len(r.content) < 200:
            return None
        conv = rdata.conversion.convert(rdata.parser.parse_data(r.content))
        if not conv:
            return None
        df_h = next(iter(conv.values()))
        if not isinstance(df_h, pd.DataFrame) or "date" not in df_h.columns or "NO2" not in df_h.columns:
            return None
        dt = pd.to_datetime(pd.to_numeric(df_h["date"], errors="coerce"), unit="s", utc=True).dt.tz_localize(None)
        v = pd.to_numeric(df_h["NO2"], errors="coerce")
        v = v.where((v >= 0.0) & (v <= 500.0), np.nan)
        tmp = pd.DataFrame({"date": dt.dt.floor("D"), "no2_ug_m3": v})
        agg = tmp.groupby("date", as_index=False).agg(no2_ug_m3=("no2_ug_m3", "mean"), n=("no2_ug_m3", "count"))
        agg = agg[agg["n"] >= 18][["date", "no2_ug_m3"]]
        if agg.empty:
            return None
        agg["raw_station_code"] = code
        agg.to_parquet(cp, index=False)
        return agg
    except Exception:
        return None


def _fetch_laqn_2015_site(code: str, cache_dir: Path) -> pd.DataFrame | None:
    """Download/cache ONLY year 2015 Imperial LAQN NO2 for one London site (keyless OGL v2.0)."""
    cp = cache_dir / f"laqn_no2_2015_{code}.parquet"
    if cp.exists():
        return pd.read_parquet(cp)
    try:
        url = LAQN_SITE_API.format(code=code, start="2015-01-01", end="2016-01-01")
        r = requests.get(url, headers=HDR, timeout=30)
        if r.status_code != 200 or len(r.content) < 100:
            return None
        payload = r.json()
        recs = payload.get("AirQualityData", {}).get("Data", [])
        rows = []
        for rec in recs:
            if str(rec.get("@SpeciesCode", "")).upper() != "NO2":
                continue
            val = rec.get("@Value")
            ts = rec.get("@MeasurementDateGMT")
            if val in (None, "", "NaN") or not ts:
                continue
            try:
                fv = float(val)
            except Exception:
                continue
            if 0.0 <= fv <= 500.0:
                rows.append((ts[:10], fv))
        if not rows:
            return None
        tmp = pd.DataFrame(rows, columns=["date", "no2_ug_m3"])
        tmp["date"] = pd.to_datetime(tmp["date"])
        agg = tmp.groupby("date", as_index=False).agg(no2_ug_m3=("no2_ug_m3", "mean"), n=("no2_ug_m3", "count"))
        agg = agg[agg["n"] >= 18][["date", "no2_ug_m3"]]
        if agg.empty:
            return None
        agg["raw_station_code"] = code
        agg.to_parquet(cp, index=False)
        return agg
    except Exception:
        return None


def build_2015_2024_panels(force_refresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build private 2015–2024 donor panel, treated panel, and donor-purity inventory CSV.

    Re-aggregates cached EEA E1a parquets back to 2015-01-01 and fetches only ~60 MB of
    2015 DEFRA AURN, 2015 LAQN, and 2015–2024 NASA POWER daily weather JSON.
    """
    cache_dir = DATA_RAW_DIR / "aq" / "backfill_2015_v2"
    cache_dir.mkdir(parents=True, exist_ok=True)
    don_cache_p = cache_dir / "donors_2015_2024_panel_v2.parquet"
    tr_cache_p = cache_dir / "treated_2015_2024_panel_v2.parquet"
    inv_p = OUTPUT_TABLES_DIR / "donor_inventory_2015_2024.csv"

    if don_cache_p.exists() and tr_cache_p.exists() and inv_p.exists() and not force_refresh:
        return pd.read_parquet(don_cache_p), pd.read_parquet(tr_cache_p), pd.read_csv(inv_p)

    sp_map, eoi_sc = _load_eea_station_lookup()
    print("[backfill_2015] Building 2015–2024 donor & treated panels from cached EEA E1a + 2015 AURN/LAQN/POWER...", flush=True)

    # ------------------------------------------------------------------
    # 1. DONORS (2015-2024)
    # ------------------------------------------------------------------
    donor_frames: list[pd.DataFrame] = []
    city_meta: dict[str, dict[str, Any]] = {}

    # 1a. Cached EU & WN-extra EEA E1a parquets (filenames encode `<city_id>_e1a_<sp>.parquet`)
    all_eu_cities: dict[str, dict[str, Any]] = {**EU_NON_LEZ_DONOR_CITIES, **WN_EXTRA_NON_LEZ_DONOR_CITIES}
    for cid, info in all_eu_cities.items():
        city_meta[cid] = {"country": info["country"], "lat": info["lat"], "lon": info["lon"], "label": info["label"]}

    eu_jobs: list[tuple[str, Path]] = []
    for folder in ("donors_eu_eea", "donors_wn_extra_eea"):
        fdir = DATA_RAW_DIR / "aq" / folder
        if not fdir.exists():
            continue
        for pq in sorted(fdir.glob("*e1a*.parquet")):
            matched_cid = next((cid for cid in sorted(all_eu_cities, key=len, reverse=True) if pq.name.startswith(cid + "_")), None)
            if matched_cid is not None:
                eu_jobs.append((matched_cid, pq))

    def _proc_eu_don(job: tuple[str, Path]) -> pd.DataFrame | None:
        cid, pq = job
        d = _read_eea_e1a_no2_daily(pq, sp_map, eoi_sc, "2015-01-01", "2024-12-31")
        if d is None:
            return None
        d["city"] = cid
        d["country"] = all_eu_cities[cid]["country"]
        d["station_id"] = f"{cid}_{d['raw_station_code'].iloc[0]}"
        return d

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_proc_eu_don, eu_jobs):
            if res is not None:
                donor_frames.append(res)

    # Supplement 2016-2024 EU/WN rows from already-merged ext/daily parquets (fills any 2024 E2a months cleanly)
    for fn in ("donors_eu_ext_2016_2026.parquet", "donors_wn_extra_daily.parquet"):
        p = DATA_RAW_DIR / "aq" / fn
        if p.exists():
            df = pd.read_parquet(p)
            df["date"] = pd.to_datetime(df["date"])
            df = df[(df["date"] >= "2016-01-01") & (df["date"] <= "2024-12-31") & df["no2_ug_m3"].notna()].copy()
            donor_frames.append(df[["date", "city", "country", "station_id", "raw_station_code", "site_class", "no2_ug_m3"]])

    # 1b. French non-ZFE donors (2015 from cached donors_fr_eea_ext2026 + 2016-2024 from donors_fr_ext_2016_2026.parquet)
    fr_ext = pd.read_parquet(DATA_RAW_DIR / "aq" / "donors_fr_ext_2016_2026.parquet")
    fr_ext["date"] = pd.to_datetime(fr_ext["date"])
    fr_ext = fr_ext[(fr_ext["date"] >= "2016-01-01") & (fr_ext["date"] <= "2024-12-31") & fr_ext["no2_ug_m3"].notna()].copy()
    fr_eoi_to_city = fr_ext.drop_duplicates("raw_station_code").set_index("raw_station_code")[["city", "station_id", "site_class"]].to_dict("index")
    for cid, info in FR_DONOR_CITIES.items():
        city_meta[cid] = {"country": "FR", "lat": info["lat"], "lon": info["lon"], "label": info["label"]}
    donor_frames.append(fr_ext[["date", "city", "country", "station_id", "raw_station_code", "site_class", "no2_ug_m3"]])

    fr_dir = DATA_RAW_DIR / "aq" / "donors_fr_eea_ext2026"
    if fr_dir.exists():
        for pq in sorted(fr_dir.glob("*e1a*.parquet")):
            d = _read_eea_e1a_no2_daily(pq, sp_map, eoi_sc, "2015-01-01", "2015-12-31")
            if d is None:
                continue
            code = str(d["raw_station_code"].iloc[0])
            if code in fr_eoi_to_city:
                info = fr_eoi_to_city[code]
                d["city"] = info["city"]
                d["country"] = "FR"
                d["station_id"] = info["station_id"]
                d["site_class"] = info["site_class"]
                donor_frames.append(d)

    # 1c. Dutch pure urban donors (2015 from cached donors_nl_eea + 2016-2024 from donors_nl_ext_2016_2026.parquet)
    nl_ext = pd.read_parquet(DATA_RAW_DIR / "aq" / "donors_nl_ext_2016_2026.parquet")
    nl_ext["date"] = pd.to_datetime(nl_ext["date"])
    nl_ext = nl_ext[
        (nl_ext["date"] >= "2016-01-01")
        & (nl_ext["date"] <= "2024-12-31")
        & nl_ext["no2_ug_m3"].notna()
        & (nl_ext["site_class"].isin(["roadside_kerbside", "urban_background"]))
    ].copy()
    nl_eoi_to_city = nl_ext.drop_duplicates("raw_station_code").set_index("raw_station_code")[["city", "station_id", "site_class"]].to_dict("index")
    for cid, info in NL_DONOR_CITIES.items():
        city_meta[cid] = {"country": "NL", "lat": info["lat"], "lon": info["lon"], "label": info["label"]}
    donor_frames.append(nl_ext[["date", "city", "country", "station_id", "raw_station_code", "site_class", "no2_ug_m3"]])

    nl_dir = DATA_RAW_DIR / "aq" / "donors_nl_eea"
    if nl_dir.exists():
        for pq in sorted(nl_dir.glob("*.parquet")):
            d = _read_eea_e1a_no2_daily(pq, sp_map, eoi_sc, "2015-01-01", "2015-12-31")
            if d is None:
                continue
            code = str(d["raw_station_code"].iloc[0])
            if code in nl_eoi_to_city:
                info = nl_eoi_to_city[code]
                d["city"] = info["city"]
                d["country"] = "NL"
                d["station_id"] = info["station_id"]
                d["site_class"] = info["site_class"]
                donor_frames.append(d)

    # 1d. UK pure non-CAP donors (download ONLY 2015 AURN RData + merge 2016-2024 from donors_uk_ext_2016_2026.parquet)
    uk_ext = pd.read_parquet(DATA_RAW_DIR / "aq" / "donors_uk_ext_2016_2026.parquet")
    uk_ext["date"] = pd.to_datetime(uk_ext["date"])
    uk_ext = uk_ext[
        (uk_ext["date"] >= "2016-01-01")
        & (uk_ext["date"] <= "2024-12-31")
        & uk_ext["no2_ug_m3"].notna()
        & (uk_ext["site_class"].isin(["roadside_kerbside", "urban_background"]))
    ].copy()
    for cid, info in UK_DONOR_CITIES.items():
        city_meta[cid] = {"country": "GB", "lat": info["lat"], "lon": info["lon"], "label": info["label"]}
    donor_frames.append(uk_ext[["date", "city", "country", "station_id", "raw_station_code", "site_class", "no2_ug_m3"]])

    uk_code_meta = uk_ext.drop_duplicates("raw_station_code").set_index("raw_station_code")[["city", "station_id", "site_class"]].to_dict("index")
    aurn15_dir = cache_dir / "aurn_2015"
    aurn15_dir.mkdir(exist_ok=True)
    uk_codes = sorted(uk_code_meta.keys())
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(_fetch_aurn_2015_site, c, aurn15_dir): c for c in uk_codes}
        for fut, c in futs.items():
            d15 = fut.result()
            if d15 is not None and not d15.empty:
                info = uk_code_meta[c]
                d15["city"] = info["city"]
                d15["country"] = "GB"
                d15["station_id"] = info["station_id"]
                d15["site_class"] = info["site_class"]
                donor_frames.append(d15[["date", "city", "country", "station_id", "raw_station_code", "site_class", "no2_ug_m3"]])

    don_raw = pd.concat(donor_frames, ignore_index=True)
    don_raw["date"] = pd.to_datetime(don_raw["date"])
    don_raw = (
        don_raw.dropna(subset=["no2_ug_m3"])
        .groupby(["city", "country", "station_id", "raw_station_code", "site_class", "date"], as_index=False)["no2_ug_m3"]
        .mean()
    )

    # Merge 2015-2024 NASA POWER MERRA-2 daily weather per donor city (parallel fetch)
    don_cities_present = sorted(c for c in don_raw["city"].unique() if c in city_meta)

    def _get_w(cid: str) -> tuple[str, pd.DataFrame]:
        m = city_meta[cid]
        return cid, fetch_nasa_power_daily(cid, float(m["lat"]), float(m["lon"]), "2015-01-01", "2024-12-31")

    w_map: dict[str, pd.DataFrame] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for cid, wdf in ex.map(_get_w, don_cities_present):
            wdf = wdf.copy()
            wdf["date"] = pd.to_datetime(wdf["date"])
            w_map[cid] = wdf

    don_merged_parts: list[pd.DataFrame] = []
    for cid, grp in don_raw.groupby("city"):
        if cid not in w_map:
            continue
        don_merged_parts.append(grp.merge(w_map[cid], on="date", how="inner"))
    don_full = pd.concat(don_merged_parts, ignore_index=True)

    # Build audited donor_inventory_2015_2024.csv
    don_full["ym"] = don_full["date"].dt.to_period("M").astype(str)
    inv_rows: list[dict[str, Any]] = []
    for cid in sorted(city_meta.keys()):
        is_pure, reason = classify_donor_purity_2015_2024(cid)
        sub = don_full[don_full["city"] == cid]
        n_st = int(sub["station_id"].nunique())
        first_ym = str(sub["ym"].min()) if not sub.empty else ""
        last_ym = str(sub["ym"].max()) if not sub.empty else ""
        # Check if at least one station spans 2015-01..2019-12 AND 2015-01..2024-12
        st_m_cnt = sub.groupby("station_id")["ym"].nunique() if not sub.empty else pd.Series(dtype=int)
        st_15_19 = sub[sub["date"] <= "2019-12-31"].groupby("station_id")["ym"].nunique() if not sub.empty else pd.Series(dtype=int)
        bal_15_19 = bool((st_15_19 >= 56).any()) if not st_15_19.empty else False
        bal_15_24 = bool((st_m_cnt >= 108).any()) if not st_m_cnt.empty else False
        ctry = str(city_meta[cid]["country"])
        inv_rows.append(
            {
                "city": cid,
                "city_label": str(city_meta[cid]["label"]),
                "country": ctry,
                "in_pure_2015_2024_pool": bool(is_pure and bal_15_19),
                "purity_passed": bool(is_pure),
                "purity_status_reason": reason,
                "in_wn_eu": bool(ctry in WESTERN_NORTHERN_EU_COUNTRIES),
                "in_no_de_purity": bool(is_pure and bal_15_19 and ctry != "DE"),
                "n_stations_2015_2024": n_st,
                "first_ym": first_ym,
                "last_ym": last_ym,
                "balanced_2015_2019": bal_15_19,
                "balanced_2015_2024": bal_15_24,
            }
        )
    inv_df = pd.DataFrame(inv_rows)
    n_pure_ok = int(inv_df["in_pure_2015_2024_pool"].sum())
    print(f"[backfill_2015] Audited donor_inventory_2015_2024.csv: {n_pure_ok} pure 2015-2024 donors ({int(inv_df['in_no_de_purity'].sum())} excl. DE).", flush=True)
    assert n_pure_ok >= 35, f"violation: only {n_pure_ok} < 35 pure 2015-2024 donors!"

    # Filter don_full strictly to pure donors
    pure_cities = set(inv_df.loc[inv_df["purity_passed"], "city"])
    don_pure = don_full[don_full["city"].isin(pure_cities)].drop(columns=["ym"]).reset_index(drop=True)

    # ------------------------------------------------------------------
    # 2. TREATED ZONES (2015-2024)
    # ------------------------------------------------------------------
    tr_frames: list[pd.DataFrame] = []

    # 2a. Antwerp, Brussels, Ghent, Lyon, Madrid (2015-2023 cached E1a + 2018-2024 treated_eu_lez_daily + Lyon v2)
    eu_tr_dir = DATA_RAW_DIR / "aq" / "treated_eu_lez_eea"
    eu_tr_jobs: list[tuple[str, Path]] = []
    if eu_tr_dir.exists():
        for pq in sorted(eu_tr_dir.glob("*e1a*.parquet")):
            matched_zid = next((z for z in sorted(EU_TREATED_LEZ_CITIES, key=len, reverse=True) if pq.name.startswith(z + "_")), None)
            if matched_zid is not None:
                eu_tr_jobs.append((matched_zid, pq))

    def _proc_eu_tr(job: tuple[str, Path]) -> pd.DataFrame | None:
        zid, pq = job
        d = _read_eea_e1a_no2_daily(pq, sp_map, eoi_sc, "2015-01-01", "2024-12-31")
        if d is None:
            return None
        d["city"] = zid
        d["country"] = EU_TREATED_LEZ_CITIES[zid]["country"]
        d["station_id"] = f"{zid}_{d['raw_station_code'].iloc[0]}"
        return d

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_proc_eu_tr, eu_tr_jobs):
            if res is not None:
                tr_frames.append(res)

    for fn in ("treated_eu_lez_daily.parquet", "treated_lyon_extra_inside_v2.parquet"):
        p = DATA_RAW_DIR / "aq" / fn
        if p.exists():
            df = pd.read_parquet(p)
            df["date"] = pd.to_datetime(df["date"])
            df = df[(df["date"] >= "2018-01-01") & (df["date"] <= "2024-12-31") & df["no2_ug_m3"].notna()].copy()
            tr_frames.append(df[["date", "city", "country", "station_id", "raw_station_code", "site_class", "no2_ug_m3"]])

    # 2b. Paris (2015-2024 from cached eea_paris_ext2026 + paris_extended_2016_2026_panel.parquet)
    par_ext = apply_audit_cleaning(pd.read_parquet(DATA_PROCESSED_DIR / "paris_extended_2016_2026_panel.parquet"))
    par_ext["date"] = pd.to_datetime(par_ext["date"])
    par_ext = par_ext[(par_ext["date"] >= "2016-01-01") & (par_ext["date"] <= "2024-12-31") & par_ext["no2_ug_m3"].notna()].copy()
    if "site_class" not in par_ext.columns:
        par_ext["site_class"] = par_ext["station_type"].map(lambda x: "roadside_kerbside" if str(x).lower() == "traffic" else "urban_background")
    par_ext["city"] = "paris"
    par_ext["country"] = "FR"
    tr_frames.append(par_ext[["date", "city", "country", "station_id", "raw_station_code", "site_class", "no2_ug_m3"]])

    par_eoi_meta = par_ext.drop_duplicates("raw_station_code").set_index("raw_station_code")[["station_id", "site_class"]].to_dict("index")
    par_dir = DATA_RAW_DIR / "aq" / "eea_paris_ext2026"
    if par_dir.exists():
        for pq in sorted(par_dir.glob("*e1a*.parquet")):
            d = _read_eea_e1a_no2_daily(pq, sp_map, eoi_sc, "2015-01-01", "2015-12-31")
            if d is None:
                continue
            code = str(d["raw_station_code"].iloc[0])
            if code in par_eoi_meta:
                d["city"] = "paris"
                d["country"] = "FR"
                d["station_id"] = par_eoi_meta[code]["station_id"]
                d["site_class"] = par_eoi_meta[code]["site_class"]
                tr_frames.append(d[["date", "city", "country", "station_id", "raw_station_code", "site_class", "no2_ug_m3"]])

    # 2c. London (2015 LAQN for W1 Central sites + 2016-2024 london_extended_2016_2026_panel.parquet)
    lon_ext = apply_audit_cleaning(pd.read_parquet(DATA_PROCESSED_DIR / "london_extended_2016_2026_panel.parquet"))
    lon_ext["date"] = pd.to_datetime(lon_ext["date"])
    lon_ext = lon_ext[(lon_ext["date"] >= "2016-01-01") & (lon_ext["date"] <= "2024-12-31") & lon_ext["no2_ug_m3"].notna()].copy()
    lon_ext["city"] = "london"
    lon_ext["country"] = "GB"
    tr_frames.append(lon_ext[["date", "city", "country", "station_id", "raw_station_code", "site_class", "no2_ug_m3"]])

    tags_df = load_all_station_polygon_tags()
    w1_in_codes = sorted(tags_df.loc[(tags_df["zone_id"] == "london_wave1_central") & tags_df["inside_polygon"], "raw_station_code"].astype(str).unique())
    lon_code_meta = lon_ext.drop_duplicates("raw_station_code").set_index("raw_station_code")[["station_id", "site_class"]].to_dict("index")
    laqn15_dir = cache_dir / "laqn_2015"
    laqn15_dir.mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(_fetch_laqn_2015_site, c, laqn15_dir): c for c in w1_in_codes if c in lon_code_meta}
        for fut, c in futs.items():
            d15 = fut.result()
            if d15 is not None and not d15.empty:
                d15["city"] = "london"
                d15["country"] = "GB"
                d15["station_id"] = lon_code_meta[c]["station_id"]
                d15["site_class"] = lon_code_meta[c]["site_class"]
                tr_frames.append(d15[["date", "city", "country", "station_id", "raw_station_code", "site_class", "no2_ug_m3"]])

    # 2d. UK CAZs (2018-2024 from treated_uk_caz_daily.parquet for Tier 3 Late Initial)
    uk_caz = pd.read_parquet(DATA_RAW_DIR / "aq" / "treated_uk_caz_daily.parquet")
    uk_caz["date"] = pd.to_datetime(uk_caz["date"])
    uk_caz = uk_caz[(uk_caz["date"] >= "2018-01-01") & (uk_caz["date"] <= "2024-12-31") & uk_caz["no2_ug_m3"].notna()].copy()
    tr_frames.append(uk_caz[["date", "city", "country", "station_id", "raw_station_code", "site_class", "no2_ug_m3"]])

    tr_raw = pd.concat(tr_frames, ignore_index=True)
    tr_raw["date"] = pd.to_datetime(tr_raw["date"])
    tr_raw = (
        tr_raw.dropna(subset=["no2_ug_m3"])
        .groupby(["city", "country", "station_id", "raw_station_code", "site_class", "date"], as_index=False)["no2_ug_m3"]
        .mean()
    )

    # Merge 2015-2024 NASA POWER MERRA-2 daily weather per treated city
    tr_coords: dict[str, tuple[float, float]] = {
        "london": (51.5074, -0.1278),
        "paris": (48.8566, 2.3522),
        **{k: (float(v["lat"]), float(v["lon"])) for k, v in EU_TREATED_LEZ_CITIES.items()},
        **{k: (float(v["lat"]), float(v["lon"])) for k, v in UK_CAZ_TREATED_CITIES.items()},
    }
    tr_parts: list[pd.DataFrame] = []
    for cid, grp in tr_raw.groupby("city"):
        if cid not in tr_coords:
            continue
        la, lo = tr_coords[cid]
        wdf = fetch_nasa_power_daily(f"tr2015_{cid}", la, lo, "2015-01-01", "2024-12-31")
        wdf["date"] = pd.to_datetime(wdf["date"])
        tr_parts.append(grp.merge(wdf, on="date", how="inner"))
    tr_full = pd.concat(tr_parts, ignore_index=True)

    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    inv_df.to_csv(inv_p, index=False)
    don_pure.to_parquet(don_cache_p, index=False)
    tr_full.to_parquet(tr_cache_p, index=False)
    return don_pure, tr_full, inv_df


# ---------------------------------------------------------------------------
# Shared-Donor Matched-Calendar Paired Permutation (B = 1,000) & Exact 2^K Sign-Flip
# ---------------------------------------------------------------------------


def run_shared_donor_paired_permutation(
    pair_specs: list[tuple[dict[str, Any], dict[str, Any]]],
    B: int = 1000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Shared-donor matched-calendar paired permutation test for `mean(tau_A - tau_B)`.

    Each element of `pair_specs` is `(ep_A_data, ep_B_data)` containing:
      - `tau_obs`: observed treated SDID log estimate
      - `placebo_by_donor`: dict[donor_city -> placebo_tau_log] evaluated on that episode's exact calendar window
    Because episodes A and B share the same never-treated donor cities, sampling a donor city
    `d` jointly across BOTH episode A's calendar window AND episode B's calendar window preserves
    cross-period donor serial correlation!
    """
    obs_diffs = np.array([float(a["tau_obs"]) - float(b["tau_obs"]) for a, b in pair_specs], dtype=float)
    obs_mean = float(np.mean(obs_diffs))
    k = len(obs_diffs)

    # Exact 2^k sign-flip permutation p-value (disclosed honestly alongside shared-donor perm!)
    sf_means = []
    for signs in itertools.product((-1.0, 1.0), repeat=k):
        sf_means.append(float(np.mean(obs_diffs * np.asarray(signs))))
    sf_arr = np.asarray(sf_means, dtype=float)
    p_signflip = float(np.mean(np.abs(sf_arr) >= abs(obs_mean) - 1e-12))

    # Shared-donor matched-calendar permutation (B=1,000)
    rng = np.random.default_rng(seed)
    shared_lists: list[list[float]] = []
    for a, b in pair_specs:
        pa: dict[str, float] = a["placebo_by_donor"]
        pb: dict[str, float] = b["placebo_by_donor"]
        common_d = sorted(set(pa.keys()) & set(pb.keys()))
        if not common_d:
            # Fallback to independent donor draws if disjoint windows had no shared city
            da_vals = list(pa.values())
            db_vals = list(pb.values())
            shared_lists.append([float(x - y) for x in da_vals for y in db_vals[:5]])
        else:
            shared_lists.append([float(pa[d] - pb[d]) for d in common_d])

    perm_means = np.empty(B, dtype=float)
    for b_idx in range(B):
        draws = [sl[int(rng.integers(0, len(sl)))] for sl in shared_lists]
        perm_means[b_idx] = float(np.mean(draws))

    p_perm = float((1 + np.sum(np.abs(perm_means) >= abs(obs_mean) - 1e-12)) / (B + 1))
    se_perm = float(np.sqrt(np.mean(perm_means ** 2)))
    # Test-inverted / centered percentile 95% CI around obs_mean using placebo distribution
    q_lo, q_hi = np.quantile(perm_means, [0.025, 0.975])
    ci_lo = float(obs_mean - q_hi)
    ci_hi = float(obs_mean - q_lo)
    return {
        "n_pairs": int(k),
        "obs_mean_diff_log": obs_mean,
        "obs_mean_diff_pct": float(100.0 * (np.exp(obs_mean) - 1.0)),
        "se_perm_pair_log": se_perm,
        "p_perm_pair": p_perm,
        "ci_low_perm_log": ci_lo,
        "ci_high_perm_log": ci_hi,
        "ci_low_perm_pct": float(100.0 * (np.exp(ci_lo) - 1.0)),
        "ci_high_perm_pct": float(100.0 * (np.exp(ci_hi) - 1.0)),
        "p_signflip_exact": p_signflip,
        "n_perm_draws": int(B),
    }


def run_unpaired_tier_permutation(
    group_a: list[dict[str, Any]],
    group_b: list[dict[str, Any]],
    B: int = 1000,
    seed: int = 2027,
) -> dict[str, Any]:
    """Matched-calendar donor permutation test for `mean(group_A) - mean(group_B)` across unequal tiers."""
    mean_a = float(np.mean([float(x["tau_obs"]) for x in group_a]))
    mean_b = float(np.mean([float(x["tau_obs"]) for x in group_b]))
    obs_diff = mean_a - mean_b

    rng = np.random.default_rng(seed)
    a_lists = [list(x["placebo_by_donor"].values()) for x in group_a]
    b_lists = [list(x["placebo_by_donor"].values()) for x in group_b]
    perm_diffs = np.empty(B, dtype=float)
    for b_idx in range(B):
        ma = float(np.mean([sl[int(rng.integers(0, len(sl)))] for sl in a_lists]))
        mb = float(np.mean([sl[int(rng.integers(0, len(sl)))] for sl in b_lists]))
        perm_diffs[b_idx] = ma - mb

    p_perm = float((1 + np.sum(np.abs(perm_diffs) >= abs(obs_diff) - 1e-12)) / (B + 1))
    se_perm = float(np.sqrt(np.mean(perm_diffs ** 2)))
    q_lo, q_hi = np.quantile(perm_diffs, [0.025, 0.975])
    ci_lo, ci_hi = float(obs_diff - q_hi), float(obs_diff - q_lo)
    return {
        "n_pairs": int(min(len(group_a), len(group_b))),
        "obs_mean_diff_log": obs_diff,
        "obs_mean_diff_pct": float(100.0 * (np.exp(obs_diff) - 1.0)),
        "se_perm_pair_log": se_perm,
        "p_perm_pair": p_perm,
        "ci_low_perm_log": ci_lo,
        "ci_high_perm_log": ci_hi,
        "ci_low_perm_pct": float(100.0 * (np.exp(ci_lo) - 1.0)),
        "ci_high_perm_pct": float(100.0 * (np.exp(ci_hi) - 1.0)),
        "p_signflip_exact": float("nan"),
        "n_perm_draws": int(B),
    }


# ---------------------------------------------------------------------------
# Main 3-Tier Initial vs. Tightening Pipeline
# ---------------------------------------------------------------------------


def run_initial_vs_tightening_pipeline() -> dict[str, pd.DataFrame]:
    don_pure, tr_full, inv_df = build_2015_2024_panels()
    tags = load_all_station_polygon_tags()

    # Helper to select strictly polygon-clipped inside stations 
    def _inside_codes(tag_zid: str, exclude_tag_zid: str | None = None) -> set[str]:
        inc = set(tags.loc[(tags["zone_id"] == tag_zid) & tags["inside_polygon"], "raw_station_code"].astype(str))
        if exclude_tag_zid is not None:
            exc = set(tags.loc[(tags["zone_id"] == exclude_tag_zid) & tags["inside_polygon"], "raw_station_code"].astype(str))
            inc = inc - exc
        return inc

    # Episode definitions across 3 tiers (zero forbidden comparisons; Madrid M-30 <= 2023-12-31 )
    episodes: list[dict[str, Any]] = [
        # --- TIER 1: Early Initial Launches (2017-2019, 100% pre-COVID post) ---
        {
            "episode_id": "antwerp_initial_2017", "tier": "tier1_early_initial", "city_pair_key": "antwerp",
            "panel_city": "lez_antwerp", "country": "BE", "tag_zid": "lez_antwerp", "excl_tag_zid": None,
            "enforcement_date": "2017-02-01", "pre_cutoff": "2017-02-01",
            "win_start": "2015-01-01", "win_end": "2019-12-31", "base_excl": (), "decovid_excl": (),
            "same_footprint_pair": True, "is_sensitivity": False,
        },
        {
            "episode_id": "brussels_initial_2018", "tier": "tier1_early_initial", "city_pair_key": "brussels",
            "panel_city": "lez_brussels", "country": "BE", "tag_zid": "lez_brussels", "excl_tag_zid": None,
            "enforcement_date": "2018-01-01", "pre_cutoff": "2018-01-01",
            "win_start": "2015-01-01", "win_end": "2019-12-31", "base_excl": (), "decovid_excl": (),
            "same_footprint_pair": True, "is_sensitivity": False,
        },
        {
            "episode_id": "madrid_central_initial_2018", "tier": "tier1_early_initial", "city_pair_key": "madrid",
            "panel_city": "lez_madrid", "country": "ES", "tag_zid": "lez_madrid_central_2018", "excl_tag_zid": None,
            "enforcement_date": "2018-11-30", "pre_cutoff": "2018-11-01",
            "win_start": "2015-01-01", "win_end": "2020-02-29", "base_excl": (), "decovid_excl": (),
            "same_footprint_pair": False, "is_sensitivity": False,
        },
        {
            "episode_id": "paris_intramuros_initial_2017", "tier": "tier1_early_initial", "city_pair_key": "paris",
            "panel_city": "paris", "country": "FR", "tag_zid": "paris_intramuros", "excl_tag_zid": None,
            "enforcement_date": "2017-07-01", "pre_cutoff": "2016-07-01",
            "win_start": "2015-01-01", "win_end": "2019-06-30",
            "base_excl": ("2016-07", "2016-08", "2016-09", "2016-10", "2016-11", "2016-12", "2017-01", "2017-02", "2017-03", "2017-04", "2017-05", "2017-06"),
            "decovid_excl": (),
            "same_footprint_pair": True, "is_sensitivity": False,
        },
        {
            "episode_id": "london_w1_central_2019", "tier": "tier1_early_initial", "city_pair_key": "london",
            "panel_city": "london", "country": "GB", "tag_zid": "london_wave1_central", "excl_tag_zid": None,
            "enforcement_date": "2019-04-08", "pre_cutoff": "2019-04-01",
            "win_start": "2016-01-01", "win_end": "2020-02-29", "base_excl": (), "decovid_excl": (),
            "same_footprint_pair": False, "is_sensitivity": False,
        },
        # --- TIER 2: Mature Tightenings & Outer Expansions (2020-2023) ---
        {
            "episode_id": "antwerp_tightening_2020", "tier": "tier2_mature_tightening", "city_pair_key": "antwerp",
            "panel_city": "lez_antwerp", "country": "BE", "tag_zid": "lez_antwerp", "excl_tag_zid": None,
            "enforcement_date": "2020-01-01", "pre_cutoff": "2020-01-01",
            "win_start": "2018-01-01", "win_end": "2022-12-31", "base_excl": (), "decovid_excl": COVID_LOCK_2020_2021,
            "same_footprint_pair": True, "is_sensitivity": False,
        },
        {
            "episode_id": "brussels_tightening_2022", "tier": "tier2_mature_tightening", "city_pair_key": "brussels",
            "panel_city": "lez_brussels", "country": "BE", "tag_zid": "lez_brussels", "excl_tag_zid": None,
            "enforcement_date": "2022-01-01", "pre_cutoff": "2022-01-01",
            "win_start": "2020-01-01", "win_end": "2024-12-31", "base_excl": (), "decovid_excl": COVID_W23_PRE_2020_2021,
            "same_footprint_pair": True, "is_sensitivity": False,
        },
        {
            "episode_id": "madrid_m30_expansion_2022", "tier": "tier2_mature_tightening", "city_pair_key": "madrid",
            "panel_city": "lez_madrid", "country": "ES", "tag_zid": "lez_madrid", "excl_tag_zid": "lez_madrid_central_2018",
            "enforcement_date": "2022-01-01", "pre_cutoff": "2022-01-01",
            "win_start": "2019-01-01", "win_end": MADRID_M30_CUTOFF, "base_excl": (), "decovid_excl": COVID_W23_PRE_2020_2021,
            "same_footprint_pair": False, "is_sensitivity": False,
        },
        {
            "episode_id": "madrid_m30_expansion_2022_incl2024", "tier": "tier2_sensitivity", "city_pair_key": "madrid_sens2024",
            "panel_city": "lez_madrid", "country": "ES", "tag_zid": "lez_madrid", "excl_tag_zid": "lez_madrid_central_2018",
            "enforcement_date": "2022-01-01", "pre_cutoff": "2022-01-01",
            "win_start": "2019-01-01", "win_end": "2024-12-31", "base_excl": (), "decovid_excl": COVID_W23_PRE_2020_2021,
            "same_footprint_pair": False, "is_sensitivity": True,
        },
        {
            "episode_id": "paris_intramuros_tightening_2019", "tier": "tier2_same_footprint_only", "city_pair_key": "paris_sf",
            "panel_city": "paris", "country": "FR", "tag_zid": "paris_intramuros", "excl_tag_zid": None,
            "enforcement_date": "2019-07-01", "pre_cutoff": "2019-07-01",
            "win_start": "2017-07-01", "win_end": "2021-05-31", "base_excl": (), "decovid_excl": COVID_LOCK_2020_2021,
            "same_footprint_pair": True, "is_sensitivity": False,
        },
        {
            "episode_id": "paris_a86_annulus_2021", "tier": "tier2_mature_tightening", "city_pair_key": "paris",
            "panel_city": "paris", "country": "FR", "tag_zid": "paris_a86_annulus", "excl_tag_zid": None,
            "enforcement_date": "2021-06-01", "pre_cutoff": "2021-06-01",
            "win_start": "2019-07-01", "win_end": "2023-12-31", "base_excl": (), "decovid_excl": COVID_W23_PRE_2020_2021,
            "same_footprint_pair": False, "is_sensitivity": False,
        },
        {
            "episode_id": "london_w3_outer_2023", "tier": "tier2_mature_tightening", "city_pair_key": "london",
            "panel_city": "london", "country": "GB", "tag_zid": "london_wave3_outer", "excl_tag_zid": "london_wave2_inner",
            "enforcement_date": "2023-08-29", "pre_cutoff": "2022-11-01",
            "win_start": "2021-11-01", "win_end": "2024-12-31", "base_excl": W3_ANTIC_MONTHS, "decovid_excl": (),
            "same_footprint_pair": False, "is_sensitivity": False,
        },
        # --- TIER 3: Late Initial Launches (2020-2023, controlling for COVID era!) ---
        {
            "episode_id": "ghent_initial_2020", "tier": "tier3_late_initial", "city_pair_key": "ghent",
            "panel_city": "lez_ghent", "country": "BE", "tag_zid": "lez_ghent", "excl_tag_zid": None,
            "enforcement_date": "2020-01-01", "pre_cutoff": "2020-01-01",
            "win_start": "2018-01-01", "win_end": "2022-12-31", "base_excl": (), "decovid_excl": COVID_LOCK_2020_2021,
            "same_footprint_pair": False, "is_sensitivity": False,
        },
        {
            "episode_id": "lyon_initial_2022", "tier": "tier3_late_initial", "city_pair_key": "lyon",
            "panel_city": "lez_lyon", "country": "FR", "tag_zid": "lez_lyon", "excl_tag_zid": None,
            "enforcement_date": "2022-09-01", "pre_cutoff": "2022-09-01",
            "win_start": "2020-07-01", "win_end": "2024-12-31", "base_excl": (), "decovid_excl": COVID_W23_PRE_2020_2021,
            "same_footprint_pair": False, "is_sensitivity": False,
        },
        {
            "episode_id": "caz_birmingham_initial_2021", "tier": "tier3_late_initial", "city_pair_key": "birmingham",
            "panel_city": "caz_birmingham", "country": "GB", "tag_zid": "caz_birmingham", "excl_tag_zid": None,
            "enforcement_date": "2021-06-01", "pre_cutoff": "2021-06-01",
            "win_start": "2020-05-01", "win_end": "2024-12-31", "base_excl": (), "decovid_excl": COVID_W23_PRE_2020_2021,
            "same_footprint_pair": False, "is_sensitivity": False,
        },
        {
            "episode_id": "caz_portsmouth_initial_2021", "tier": "tier3_late_initial", "city_pair_key": "portsmouth",
            "panel_city": "caz_portsmouth", "country": "GB", "tag_zid": "caz_portsmouth", "excl_tag_zid": None,
            "enforcement_date": "2021-11-29", "pre_cutoff": "2021-11-01",
            "win_start": "2019-01-01", "win_end": "2024-12-31", "base_excl": (), "decovid_excl": COVID_W23_PRE_2020_2021,
            "same_footprint_pair": False, "is_sensitivity": False,
        },
        {
            "episode_id": "caz_bradford_initial_2022", "tier": "tier3_late_initial", "city_pair_key": "bradford",
            "panel_city": "caz_bradford", "country": "GB", "tag_zid": "caz_bradford", "excl_tag_zid": None,
            "enforcement_date": "2022-09-26", "pre_cutoff": "2022-09-01",
            "win_start": "2020-07-01", "win_end": "2024-12-31", "base_excl": ("2022-03",), "decovid_excl": COVID_W23_PRE_2020_2021,
            "same_footprint_pair": False, "is_sensitivity": False,
        },
        {
            "episode_id": "caz_bristol_initial_2022", "tier": "tier3_late_initial", "city_pair_key": "bristol",
            "panel_city": "caz_bristol", "country": "GB", "tag_zid": "caz_bristol", "excl_tag_zid": None,
            "enforcement_date": "2022-11-28", "pre_cutoff": "2022-11-01",
            "win_start": "2019-01-01", "win_end": "2024-12-31", "base_excl": (), "decovid_excl": COVID_W23_PRE_2020_2021,
            "same_footprint_pair": False, "is_sensitivity": False,
        },
        {
            "episode_id": "caz_tyneside_initial_2023", "tier": "tier3_late_initial", "city_pair_key": "tyneside",
            "panel_city": "caz_tyneside", "country": "GB", "tag_zid": "caz_tyneside", "excl_tag_zid": None,
            "enforcement_date": "2023-01-30", "pre_cutoff": "2023-01-01",
            "win_start": "2019-01-01", "win_end": "2024-12-31", "base_excl": (), "decovid_excl": COVID_W23_PRE_2020_2021,
            "same_footprint_pair": False, "is_sensitivity": False,
        },
        {
            "episode_id": "caz_sheffield_initial_2023", "tier": "tier3_late_initial", "city_pair_key": "sheffield",
            "panel_city": "caz_sheffield", "country": "GB", "tag_zid": "caz_sheffield", "excl_tag_zid": None,
            "enforcement_date": "2023-02-27", "pre_cutoff": "2023-02-01",
            "win_start": "2021-08-01", "win_end": "2024-12-31", "base_excl": (), "decovid_excl": (),
            "same_footprint_pair": False, "is_sensitivity": False,
        },
        {
            "episode_id": "glasgow_initial_2023", "tier": "tier3_late_initial", "city_pair_key": "glasgow",
            "panel_city": "lez_glasgow", "country": "GB", "tag_zid": "lez_glasgow", "excl_tag_zid": None,
            "enforcement_date": "2023-06-01", "pre_cutoff": "2023-06-01",
            "win_start": "2019-01-01", "win_end": "2024-12-31", "base_excl": (), "decovid_excl": COVID_W23_PRE_2020_2021,
            "same_footprint_pair": False, "is_sensitivity": False,
        },
    ]

    # Pre-split pure donor pools.
    # NOTE: `wn_eu_oxcgrt_pure_2015_2024` retains its downstream column key for compatibility,
    # but restricts the donor pool geographically to Western/Northern-EU countries with
    # Z_co=None, cov_weight=0.0 (OxCGRT stringency begins 2020-01 and cannot match pre-2020
    # Tier 1 launches; OxCGRT covariate matching is used solely in post-2020 single-city checks).
    don_pools: dict[str, pd.DataFrame] = {
        "pan_eu_pure_2015_2024": don_pure,
        "wn_eu_oxcgrt_pure_2015_2024": don_pure[don_pure["country"].isin(WESTERN_NORTHERN_EU_COUNTRIES)].copy(),
        "decovid_pure_2015_2024": don_pure,
        "no_de_purity": don_pure[don_pure["country"] != "DE"].copy(),
    }

    norm_cache: dict[tuple[Any, ...], pd.DataFrame] = {}

    def _get_norm(df_in: pd.DataFrame, tag: str, pre_c: str, ws: str, we: str, req_m: tuple[str, ...]) -> pd.DataFrame:
        k = (tag, pre_c, ws, we, req_m)
        if k not in norm_cache:
            norm_cache[k] = _weather_normalize_station_monthly(
                df=df_in, pollutant="no2_ug_m3", pre_cutoff_date=pre_c, win_start=ws, win_end=we,
                required_months=req_m, log_scale=True, site_class_filter=None,
                strict_100pct_balance=True, max_workers=8,
            )
        return norm_cache[k]

    zone_rows: list[dict[str, Any]] = []
    ev_rows: list[dict[str, Any]] = []
    ep_store: dict[tuple[str, str], dict[str, Any]] = {}

    print(f"[backfill_2015] Estimating {len(episodes)} polygon-clipped episodes across 4 co-primary/sensitivity specs...", flush=True)
    for ep in episodes:
        eid = ep["episode_id"]
        in_codes = _inside_codes(ep["tag_zid"], ep["excl_tag_zid"])
        df_tr = tr_full[(tr_full["city"] == ep["panel_city"]) & (tr_full["raw_station_code"].astype(str).isin(in_codes))].copy()
        if df_tr.empty:
            continue
        df_tr["city"] = eid

        for spec_name, don_df in don_pools.items():
            excl_m = tuple(sorted(set(ep["base_excl"]) | (set(ep["decovid_excl"]) if spec_name == "decovid_pure_2015_2024" else set())))
            ws, we, enf, pre_c = ep["win_start"], ep["win_end"], ep["enforcement_date"], ep["pre_cutoff"]
            req_m = tuple(_expected_months(ws, we, enf, exclude_months=excl_m))
            if len(req_m) < 12:
                continue

            tr_st = _get_norm(df_tr, f"tr_{eid}", pre_c, ws, we, req_m)
            if tr_st.empty:
                continue
            don_tag = "don_pan" if spec_name in ("pan_eu_pure_2015_2024", "decovid_pure_2015_2024") else f"don_{spec_name}"
            dn_st = _get_norm(don_df, don_tag, pre_c, ws, we, req_m)
            if dn_st.empty:
                continue

            tr_m = tr_st.groupby("ym", as_index=False)["y_wn"].mean().assign(city=eid)
            dn_m = dn_st.groupby(["city", "ym"], as_index=False)["y_wn"].mean()
            b = _build_balanced_matrix(tr_m, eid, dn_m, enf, exclude_months=excl_m, require_full_balance=True)
            if b is None:
                continue
            Y_co, y_tr, d_names, months, t_pre = b
            if len(d_names) < 8 or t_pre < 6 or len(months) - t_pre < 6:
                continue

            n_st_tr = int(tr_st["station_id"].nunique())
            dn_nst = dn_st.groupby("city")["station_id"].nunique().to_dict()
            co_nst = np.array([float(dn_nst.get(d, 1)) for d in d_names], dtype=float)

            sd = run_sdid_inference(Y_co, y_tr, t_pre=t_pre, k_match=min(5, len(d_names)), n_stations_tr=float(n_st_tr), n_stations_co=co_nst)
            max_lam = float(sd.max_lambda_weight)

            # Reuse exact per-donor placebos already computed by run_sdid_inference on THIS episode's calendar window!
            pl_by_donor: dict[str, float] = {}
            for pl_tau, di in zip(sd.placebo_taus, sd.valid_donor_indices):
                if 0 <= int(di) < len(d_names) and np.isfinite(pl_tau):
                    pl_by_donor[str(d_names[int(di)])] = float(pl_tau)

            ep_store[(spec_name, eid)] = {
                "episode_id": eid,
                "tier": ep["tier"],
                "city_pair_key": ep["city_pair_key"],
                "tau_obs": float(sd.tau_sdid),
                "placebo_by_donor": pl_by_donor,
                "same_footprint_pair": bool(ep["same_footprint_pair"]),
            }

            pct = float(100.0 * (np.exp(sd.tau_sdid) - 1.0))
            ci_lo = float(100.0 * (np.exp(sd.ci_low_fp_perm) - 1.0)) if np.isfinite(sd.ci_low_fp_perm) else float("nan")
            ci_hi = float(100.0 * (np.exp(sd.ci_high_fp_perm) - 1.0)) if np.isfinite(sd.ci_high_fp_perm) else float("nan")
            zone_rows.append(
                {
                    "spec": spec_name,
                    "tier": ep["tier"],
                    "episode_id": eid,
                    "city_pair_key": ep["city_pair_key"],
                    "country": ep["country"],
                    "enforcement_date": enf,
                    "window": f"{ws}..{we}",
                    "exclude_months": ";".join(excl_m),
                    "same_footprint_pair": bool(ep["same_footprint_pair"]),
                    "is_sensitivity": bool(ep["is_sensitivity"]),
                    "single_station_flag": bool(n_st_tr <= 1),
                    "n_inside_stations": n_st_tr,
                    "n_donors": int(len(d_names)),
                    "t_pre_months": int(t_pre),
                    "t_post_months": int(len(months) - t_pre),
                    "tau_sdid_log": float(sd.tau_sdid),
                    "pct_sdid_log": pct,
                    "se_fp_log": float(sd.se_fp),
                    "p_fp_perm_log": float(sd.p_fp_perm),
                    "p_fp_t_log": float(sd.p_fp_t),
                    "ci_low_fp_perm_pct": ci_lo,
                    "ci_high_fp_perm_pct": ci_hi,
                    "max_lambda_weight": max_lam,
                    "pre_rmspe_log": float(sd.pre_rmspe_sdid),
                }
            )

            # Event-time gaps (-12..+18) for primary pan_eu & decovid specs
            if spec_name in ("pan_eu_pure_2015_2024", "decovid_pure_2015_2024") and not ep["is_sensitivity"]:
                synth = float(sd.omega_intercept) + (sd.omega @ Y_co)
                gaps = y_tr - synth
                for e_idx in range(-12, 19):
                    pos = t_pre + e_idx
                    if 0 <= pos < len(gaps) and np.isfinite(gaps[pos]):
                        ev_rows.append(
                            {
                                "spec": spec_name,
                                "tier": ep["tier"],
                                "episode_id": eid,
                                "event_month": int(e_idx),
                                "gap_log": float(gaps[pos]),
                            }
                        )

    zone_df = pd.DataFrame(zone_rows)

    # Paired & Cross-Tier Tests (B = 1,000 shared-donor matched-calendar paired permutation + exact sign-flip + BH-FDR)
    pair_rows: list[dict[str, Any]] = []
    five_city_pairs = [
        ("antwerp_initial_2017", "antwerp_tightening_2020"),
        ("brussels_initial_2018", "brussels_tightening_2022"),
        ("madrid_central_initial_2018", "madrid_m30_expansion_2022"),
        ("paris_intramuros_initial_2017", "paris_a86_annulus_2021"),
        ("london_w1_central_2019", "london_w3_outer_2023"),
    ]
    same_footprint_3 = [
        ("antwerp_initial_2017", "antwerp_tightening_2020"),
        ("brussels_initial_2018", "brussels_tightening_2022"),
        ("paris_intramuros_initial_2017", "paris_intramuros_tightening_2019"),
    ]

    for spec_name in don_pools:
        # 1. Primary 5-city paired Initial vs Tightening
        p5 = [(ep_store[(spec_name, a)], ep_store[(spec_name, b)]) for a, b in five_city_pairs if (spec_name, a) in ep_store and (spec_name, b) in ep_store]
        if len(p5) >= 3:
            res = run_shared_donor_paired_permutation(p5, B=1000, seed=2026)
            pair_rows.append({"spec": spec_name, "contrast": "initial_5city_minus_tightening_5city", "pairs_included": ";".join(f"{a}->{b}" for a, b in five_city_pairs if (spec_name, a) in ep_store and (spec_name, b) in ep_store), **res})

        # 2. LOO dropping Madrid (single inside station n_inside=1)
        p4_nomad = [(ep_store[(spec_name, a)], ep_store[(spec_name, b)]) for a, b in five_city_pairs if "madrid" not in a and (spec_name, a) in ep_store and (spec_name, b) in ep_store]
        if len(p4_nomad) >= 3:
            res = run_shared_donor_paired_permutation(p4_nomad, B=1000, seed=2027)
            pair_rows.append({"spec": spec_name, "contrast": "initial_4city_loo_drop_madrid", "pairs_included": ";".join(f"{a}->{b}" for a, b in five_city_pairs if "madrid" not in a and (spec_name, a) in ep_store and (spec_name, b) in ep_store), **res})

        # 3. Strict 3-city same-footprint tightening pairs (Antwerp Ph1->Ph2, Brussels Ph1->Euro4, Paris Intra 2017->2019)
        p3_sf = [(ep_store[(spec_name, a)], ep_store[(spec_name, b)]) for a, b in same_footprint_3 if (spec_name, a) in ep_store and (spec_name, b) in ep_store]
        if len(p3_sf) >= 2:
            res = run_shared_donor_paired_permutation(p3_sf, B=1000, seed=2028)
            pair_rows.append({"spec": spec_name, "contrast": "same_footprint_3city_initial_minus_tightening", "pairs_included": ";".join(f"{a}->{b}" for a, b in same_footprint_3 if (spec_name, a) in ep_store and (spec_name, b) in ep_store), **res})

        # 4. Tier 1 (Early Initial 2017-2019) vs Tier 3 (Late Initial 2020-2023)
        t1 = [v for (sp, _), v in ep_store.items() if sp == spec_name and v["tier"] == "tier1_early_initial"]
        t2 = [v for (sp, _), v in ep_store.items() if sp == spec_name and v["tier"] == "tier2_mature_tightening"]
        t3 = [v for (sp, _), v in ep_store.items() if sp == spec_name and v["tier"] == "tier3_late_initial"]
        if len(t1) >= 3 and len(t3) >= 3:
            res = run_unpaired_tier_permutation(t1, t3, B=1000, seed=2029)
            pair_rows.append({"spec": spec_name, "contrast": "tier1_early_initial_minus_tier3_late_initial", "pairs_included": f"T1(n={len(t1)}) vs T3(n={len(t3)})", **res})
        if len(t3) >= 3 and len(t2) >= 3:
            res = run_unpaired_tier_permutation(t3, t2, B=1000, seed=2030)
            pair_rows.append({"spec": spec_name, "contrast": "tier3_late_initial_minus_tier2_mature_tightening", "pairs_included": f"T3(n={len(t3)}) vs T2(n={len(t2)})", **res})

    pair_df = pd.DataFrame(pair_rows)
    if not pair_df.empty:
        pair_df["q_bh_fdr"] = compute_benjamini_hochberg_fdr(pair_df["p_perm_pair"].to_numpy(dtype=float))

    ev_raw = pd.DataFrame(ev_rows)
    if not ev_raw.empty:
        ev_df = (
            ev_raw.groupby(["spec", "tier", "event_month"], as_index=False)
            .agg(
                mean_gap_log=("gap_log", "mean"),
                se_gap_log=("gap_log", lambda s: float(np.std(s, ddof=1) / np.sqrt(len(s))) if len(s) >= 2 else float("nan")),
                n_zones=("gap_log", "size"),
            )
        )
        ev_df["mean_gap_pct"] = 100.0 * (np.exp(ev_df["mean_gap_log"]) - 1.0)
    else:
        ev_df = pd.DataFrame(columns=["spec", "tier", "event_month", "mean_gap_log", "se_gap_log", "n_zones", "mean_gap_pct"])

    # guard: primary madrid_m30_expansion_2022 truncated <= 2023-12-31
    mad_prim = zone_df[zone_df["episode_id"] == "madrid_m30_expansion_2022"]
    assert not mad_prim.empty and mad_prim["window"].str.endswith(MADRID_M30_CUTOFF).all(), "Madrid M-30 violation!"

    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    zone_df.to_csv(OUTPUT_TABLES_DIR / "initial_vs_tightening_zone_estimates.csv", index=False)
    pair_df.to_csv(OUTPUT_TABLES_DIR / "initial_vs_tightening_paired_tests.csv", index=False)
    ev_df.to_csv(OUTPUT_TABLES_DIR / "initial_vs_tightening_event_study.csv", index=False)
    print(
        f"[backfill_2015] Saved zone_estimates ({len(zone_df)}), paired_tests ({len(pair_df)}), "
        f"event_study ({len(ev_df)}), donor_inventory ({len(inv_df)}).",
        flush=True,
    )
    return {"inventory": inv_df, "zones": zone_df, "paired_tests": pair_df, "event_study": ev_df}


def main() -> None:
    out = run_initial_vs_tightening_pipeline()
    print("\n=== INITIAL VS. TIGHTENING PAIRED TESTS (B=1,000 SHARED-DONOR PERMUTATION) ===")
    print(
        out["paired_tests"][
            ["spec", "contrast", "n_pairs", "obs_mean_diff_pct", "p_perm_pair", "p_signflip_exact", "q_bh_fdr"]
        ].to_string(index=False)
    )
    print("\n=== TIER 1 & TIER 2 ZONE ESTIMATES (pan_eu_pure_2015_2024) ===")
    z = out["zones"][
        (out["zones"]["spec"] == "pan_eu_pure_2015_2024")
        & (out["zones"]["tier"].isin(["tier1_early_initial", "tier2_mature_tightening", "tier2_same_footprint_only"]))
    ]
    print(
        z[["tier", "episode_id", "n_inside_stations", "n_donors", "pct_sdid_log", "p_fp_perm_log", "max_lambda_weight"]].to_string(index=False)
    )


if __name__ == "__main__":
    main()
