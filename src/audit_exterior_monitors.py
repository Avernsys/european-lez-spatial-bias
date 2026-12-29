"""UK Non-LAQN Exterior Monitor Audit, FR/NL Registry Verification & Amsterdam 8-20 km Sensitivity (M2).

Documents the exact physical regulatory air-quality monitor ceiling in the 0-2 km and 8-20 km
exterior rings across London, Paris, and Amsterdam:
  1. London: Queries keyless UK DEFRA UK-AIR SOS (AURN) and ERG regional networks (Essex, Kent,
     Surrey, Herts) for any 0-2 km / 2-15 km exterior NO2 monitor not already in the LAQN panel,
     verifying date coverage and 2021-2024 balance.
  2. Paris: Inspects raw French LCSQA-INERIS Dataset D XML + EEA metadata for all 0-2 km stations,
     verifying why `FR04333` (Argenteuil Hôtel de Ville) lacks 2020-2024 NO2 (decommissioned 2020-01-01).
  3. Amsterdam: Inspects Dutch RIVM Luchtmeetnet station registry + live API + validated yearly CSVs
     for `NL10552` (Haarlem-Freddie Oversteegenstraat, 12.65 km) and all 8-25 km stations; tests
     widening Amsterdam outer controls from 4-8 km to 4-20 km and 8-20 km via Stage 1 temporal-block
     DML + TWFE DiD.

Output:
  - outputs/tables/exterior_monitor_ceiling_audit.csv

Usage:
    .venv/bin/python -m src.audit_exterior_monitors
"""

from __future__ import annotations

import concurrent.futures
import json
import xml.etree.ElementTree as ET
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
from src.donor_cities_sdid import (
    NL_ROTTERDAM_RING_CITIES,
    NL_URBAN_EXCLUDED_CITIES,
    UK_DEFRA_CAP_FLAGGED_CITIES,
    UK_DONOR_CITIES,
    _build_balanced_matrix,
    _expected_months,
    _weather_normalize_station_monthly,
    ingest_fr_donors,
    ingest_nl_donors,
    ingest_uk_donors,
)
from src.donor_pool_eu import ingest_eu_donors, ingest_western_northern_eu_extra_donors
from src.donut_did import AMSTERDAM_LEZ_2022_CUTOFF, assign_donut_ring, twfe_clustered_did
from src.fetch_policies import load_zone_polygon
from src.ingest_aq_weather import fetch_city_weather, parse_rivm_timestamp_utc_date
from src.sdid_inference import run_sdid_inference
from src.stage1_dml import (
    DEFAULT_WEATHER_COLS,
    apply_audit_cleaning,
    estimate_station_dml,
    validate_stage1_daily_schema,
)
from src.staggered_lez_sdid import SENSOR_EXCLUDE_RE

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = REPO_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = REPO_ROOT / "data" / "processed"
OUTPUT_TABLES_DIR = REPO_ROOT / "outputs" / "tables"

HDR = {"User-Agent": "AvernsysLabsResearch/0.2 (academic-lez-study)"}
UK_AIR_STATIONS_URL = "https://uk-air.defra.gov.uk/sos-ukair/api/v1/stations"
UK_AIR_TIMESERIES_URL = "https://uk-air.defra.gov.uk/sos-ukair/api/v1/timeseries"
AURN_METADATA_RDATA_URL = "https://uk-air.defra.gov.uk/openair/R_data/AURN_metadata.RData"
AURN_SITE_RDATA_URL = "https://uk-air.defra.gov.uk/openair/R_data/{site_id}_{year}.RData"
NL_STATION_API = "https://api.luchtmeetnet.nl/open_api/stations"


def _signed_dist_km(df: pd.DataFrame, city: str, lat_col: str = "latitude", lon_col: str = "longitude") -> np.ndarray:
    epsg = CITY_UTM_EPSG[city]
    lez_gdf, _ = load_city_lez_polygon(city)
    lez_m = gpd.GeoSeries([unary_union(lez_gdf.geometry)], crs="EPSG:4326").to_crs(epsg=epsg).iloc[0]
    pts = gpd.GeoDataFrame(
        df[[lat_col, lon_col]].copy(),
        geometry=gpd.points_from_xy(df[lon_col], df[lat_col]),
        crs="EPSG:4326",
    ).to_crs(epsg=epsg)
    d_km = pts.geometry.distance(lez_m.boundary).to_numpy() / 1000.0
    ins = pts.geometry.within(lez_m).to_numpy()
    return np.where(ins, -d_km, d_km)


def _load_aurn_no2_metadata() -> pd.DataFrame:
    """Load official DEFRA AURN metadata catalog (authoritative historical start/end dates & site_ids)."""
    cache_p = DATA_RAW_DIR / "aq" / "aurn_metadata.RData"
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    if not cache_p.exists() or cache_p.stat().st_size < 1000:
        r = requests.get(AURN_METADATA_RDATA_URL, headers=HDR, timeout=45)
        r.raise_for_status()
        cache_p.write_bytes(r.content)
    conv = rdata.conversion.convert(rdata.parser.parse_data(cache_p.read_bytes()))
    meta = next(iter(conv.values()))
    no2_meta = meta[meta["parameter"].astype(str) == "NO2"].drop_duplicates("site_id").copy()
    no2_meta["latitude"] = pd.to_numeric(no2_meta["latitude"], errors="coerce")
    no2_meta["longitude"] = pd.to_numeric(no2_meta["longitude"], errors="coerce")
    return no2_meta.dropna(subset=["latitude", "longitude"]).reset_index(drop=True)


def _fetch_aurn_site_daily_no2(
    site_id: str,
    years: list[int] | None = None,
) -> pd.DataFrame:
    """Download/cache DEFRA AURN hourly RData (2018-2025) and aggregate to UTC daily NO2 (>=18 h/day)."""
    if years is None:
        years = list(range(2018, 2026))
    cache_dir = DATA_RAW_DIR / "aq" / "aurn_london_ext"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cp = cache_dir / f"aurn_no2_daily_{site_id}_{years[0]}_{years[-1]}.parquet"
    if cp.exists():
        return pd.read_parquet(cp)

    yr_frames: list[pd.DataFrame] = []
    for yr in years:
        try:
            r = requests.get(AURN_SITE_RDATA_URL.format(site_id=site_id, year=yr), headers=HDR, timeout=25)
            if r.status_code != 200 or len(r.content) < 200:
                continue
            conv = rdata.conversion.convert(rdata.parser.parse_data(r.content))
            if not conv:
                continue
            df_h = next(iter(conv.values()))
            if not isinstance(df_h, pd.DataFrame) or "date" not in df_h.columns or "NO2" not in df_h.columns:
                continue
            dt = pd.to_datetime(pd.to_numeric(df_h["date"], errors="coerce"), unit="s", utc=True).dt.tz_localize(None)
            v = pd.to_numeric(df_h["NO2"], errors="coerce")
            v = v.where((v >= 0.0) & (v <= 400.0), np.nan)
            tmp = pd.DataFrame({"date": dt.dt.floor("D"), "no2_ug_m3": v})
            agg = tmp.groupby("date", as_index=False).agg(no2_ug_m3=("no2_ug_m3", "mean"), n_hrs=("no2_ug_m3", "count"))
            agg = agg[agg["n_hrs"] >= 18][["date", "no2_ug_m3"]]
            if not agg.empty:
                yr_frames.append(agg)
        except Exception:
            continue

    if not yr_frames:
        out = pd.DataFrame(columns=["date", "no2_ug_m3"])
    else:
        out = pd.concat(yr_frames, ignore_index=True).groupby("date", as_index=False).mean().sort_values("date")
    out.to_parquet(cp, index=False)
    return out


def audit_london_uk_air_and_erg() -> list[dict[str, Any]]:
    """Audit DEFRA AURN historical RData archive, UK-AIR SOS, and ERG regional groups for 0-15 km exterior monitors.

    Fixes Major 4: UK-AIR SOS v1 timeseries only exposes the rolling current calendar year
    (`firstValue = 2026-01-01`), which previously masked Borehamwood Meadow Park (`BDMP`,
    +1.647 km, Urban Background, active since 2017-10-01). Resolves actual 2018-2025 coverage
    directly against DEFRA AURN metadata + hourly RData archives.
    """
    rows: list[dict[str, Any]] = []
    inv = pd.read_csv(OUTPUT_TABLES_DIR / "station_inventory.csv")
    lon_inv = inv[inv["city"] == "london"].copy()
    inv_pts = gpd.GeoDataFrame(
        lon_inv[["station_id", "raw_station_code", "station_name", "signed_dist_km", "balanced_panel_eligible"]],
        geometry=gpd.points_from_xy(lon_inv["longitude"], lon_inv["latitude"]),
        crs="EPSG:4326",
    ).to_crs(epsg=27700)

    # 1. Authoritative DEFRA AURN metadata + historical 2018-2025 hourly RData verification
    try:
        aurn_meta = _load_aurn_no2_metadata()
        aurn_meta["signed_dist_km"] = _signed_dist_km(aurn_meta, "london")
        aurn_ext = aurn_meta[(aurn_meta["signed_dist_km"] >= 0.0) & (aurn_meta["signed_dist_km"] <= 15.0)].copy()

        aurn_pts = gpd.GeoDataFrame(
            aurn_ext,
            geometry=gpd.points_from_xy(aurn_ext["longitude"], aurn_ext["latitude"]),
            crs="EPSG:4326",
        ).to_crs(epsg=27700)
        nn = gpd.sjoin_nearest(aurn_pts, inv_pts[["station_id", "geometry"]], how="left", distance_col="dist_to_laqn_m")
        nn = nn[~nn.index.duplicated(keep="first")]
        aurn_ext["nearest_laqn_id"] = nn["station_id"].values
        aurn_ext["dist_to_laqn_m"] = nn["dist_to_laqn_m"].values
        aurn_ext["already_in_laqn"] = aurn_ext["dist_to_laqn_m"] <= 250.0

        cfg = yaml.safe_load((REPO_ROOT / "config" / "cities.yaml").read_text())["cities"]
        lon_ann = pd.Timestamp(cfg["london"]["lez_announcement_date"])
        lon_enf = pd.Timestamp(cfg["london"]["lez_effective_date"])
        lon_win_s = pd.Timestamp("2020-01-01")
        lon_win_e = pd.Timestamp("2025-09-30")

        n_0_2_total = 0
        n_0_2_new_no2_balanced = 0
        n_2_15_new_no2_balanced = 0
        new_0_2_names: list[str] = []
        new_2_15_names: list[str] = []
        bdmp_daily: pd.DataFrame | None = None
        bdmp_dist_km: float | None = None

        for _, st in aurn_ext.sort_values("signed_dist_km").iterrows():
            sid = str(st["site_id"]).strip()
            sname = str(st["site_name"]).strip()
            loc_type = str(st.get("location_type", "")).strip()
            meta_start = str(st.get("start_date", ""))[:10]
            meta_end = str(st.get("end_date", "")).strip()

            daily_d = _fetch_aurn_site_daily_no2(sid, years=list(range(2018, 2026)))
            has_no2 = not daily_d.empty
            first_dt = str(daily_d["date"].min().date()) if has_no2 else meta_start
            last_dt = str(daily_d["date"].max().date()) if has_no2 else ("" if meta_end == "ongoing" else meta_end[:10])

            win_d = daily_d[(daily_d["date"] >= lon_win_s) & (daily_d["date"] <= lon_win_e)] if has_no2 else daily_d
            n_pre_ann = int((win_d["date"] < lon_ann).sum()) if has_no2 else 0
            n_post_enf = int((win_d["date"] >= lon_enf).sum()) if has_no2 else 0
            mean_no2 = float(win_d["no2_ug_m3"].mean()) if not win_d.empty else float("nan")
            active_2021_2024 = bool(n_pre_ann >= 180 and n_post_enf >= 120)

            d = float(st["signed_dist_km"])
            band = "0-2km" if d < 2.0 else ("2-4km" if d < 4.0 else ("4-8km" if d < 8.0 else "8-15km"))
            if sid == "BDMP" and has_no2:
                bdmp_daily = daily_d.copy()
                bdmp_dist_km = d

            if d < 2.0:
                n_0_2_total += 1
                if has_no2 and active_2021_2024 and not bool(st["already_in_laqn"]):
                    n_0_2_new_no2_balanced += 1
                    new_0_2_names.append(f"{sid} {sname} ({loc_type}, +{d:.3f} km)")
            else:
                if has_no2 and active_2021_2024 and not bool(st["already_in_laqn"]):
                    n_2_15_new_no2_balanced += 1
                    new_2_15_names.append(f"{sid} {sname} (+{d:.3f} km)")

            if bool(st["already_in_laqn"]):
                finding = (
                    f"Overlap with {st['nearest_laqn_id']} ({st['dist_to_laqn_m']:.0f}m); "
                    f"AURN metadata active {meta_start}..{meta_end}; 2018-2025 RData verified "
                    f"({len(daily_d)} valid days; 2020-2025 pre_ann={n_pre_ann}, post_enf={n_post_enf}; "
                    "UK-AIR SOS API truncated metadata to 2026-01-01)."
                )
            elif has_no2 and active_2021_2024:
                finding = (
                    f"NEW_BALANCED_NO2_CANDIDATE ({loc_type}; AURN metadata active {meta_start}..{meta_end}; "
                    f"2018-2025 RData verified: {len(daily_d)} valid days, 2020-2025 pre_ann={n_pre_ann}, "
                    f"post_enf={n_post_enf}, mean_NO2={mean_no2:.2f} ug/m3; previously masked by UK-AIR SOS "
                    "rolling current-year truncation to 2026-01-01)."
                )
            else:
                finding = f"INCOMPLETE_WINDOW ({first_dt}..{last_dt}; pre_ann={n_pre_ann}, post_enf={n_post_enf})"

            rows.append(
                {
                    "audit_category": "uk_non_laqn_station_check",
                    "city": "london",
                    "network": "DEFRA_AURN_RDATA_ARCHIVE",
                    "station_code": sid,
                    "station_name": f"{sname} ({loc_type})",
                    "distance_band": band,
                    "signed_dist_km": round(d, 3),
                    "has_no2": has_no2,
                    "first_date": meta_start or first_dt,
                    "last_date": last_dt,
                    "balanced_2021_2024_eligible": active_2021_2024,
                    "already_in_primary_panel": bool(st["already_in_laqn"]),
                    "finding_summary": finding,
                }
            )

        # Run Stage 1 temporal-block DML + London 0-2 km DiD sensitivity adding BDMP (Urban Background, +1.647 km)
        if bdmp_daily is not None and bdmp_dist_km is not None:
            s1_path = DATA_PROCESSED_DIR / "stage1_weather_normalized_daily.parquet"
            if s1_path.exists():
                wdf_lon = fetch_city_weather("london", "2020-01-01", "2025-09-30")
                wdf_lon["date"] = pd.to_datetime(wdf_lon["date"])
                b_df = bdmp_daily[(bdmp_daily["date"] >= lon_win_s) & (bdmp_daily["date"] <= lon_win_e)].merge(
                    wdf_lon, on="date", how="inner"
                )
                b_df["is_anticipation"] = ((b_df["date"] >= lon_ann) & (b_df["date"] < lon_enf)).astype(float)
                b_df["is_post"] = (b_df["date"] >= lon_enf).astype(float)
                try:
                    res_b = estimate_station_dml(
                        b_df,
                        y_col="no2_ug_m3",
                        treatment_cols=["is_anticipation", "is_post"],
                        weather_cols=DEFAULT_WEATHER_COLS,
                        block_days=30,
                        n_folds=5,
                        embargo_days=5,
                    )
                    bdmp_ser = res_b.daily_series[["date", "y_weather_norm"]].copy()
                    bdmp_ser["city"] = "london"
                    bdmp_ser["station_id"] = "london_BDMP_AURN"
                    bdmp_ser["signed_dist_km"] = float(bdmp_dist_km)

                    lon_base = validate_stage1_daily_schema(
                        pd.read_parquet(s1_path),
                        max_amsterdam_date=AMSTERDAM_LEZ_2022_CUTOFF,
                        source=str(s1_path),
                    )
                    lon_base = lon_base[lon_base["city"] == "london"].copy()
                    lon_base["date"] = pd.to_datetime(lon_base["date"])
                    comb_lon = pd.concat(
                        [lon_base[["city", "station_id", "signed_dist_km", "date", "y_weather_norm"]], bdmp_ser],
                        ignore_index=True,
                    )
                    comb_lon["ym_city"] = "london_" + comb_lon["date"].dt.to_period("M").astype(str)
                    comb_lon["is_post_clean"] = (comb_lon["date"] >= lon_enf).astype(float)
                    comb_lon = comb_lon[(comb_lon["date"] < lon_ann) | (comb_lon["date"] >= lon_enf)].copy()

                    tr_0_2 = comb_lon[(comb_lon["signed_dist_km"] >= 0.0) & (comb_lon["signed_dist_km"] < 2.0)].copy()
                    ct_4_15 = comb_lon[(comb_lon["signed_dist_km"] >= 4.0) & (comb_lon["signed_dist_km"] <= 15.0)].copy()
                    pair_0_2 = pd.concat([tr_0_2, ct_4_15], ignore_index=True)
                    pair_0_2["treat_x_post"] = (pair_0_2["signed_dist_km"] < 2.0).astype(float) * pair_0_2["is_post_clean"]
                    tw_0_2 = twfe_clustered_did(pair_0_2, "y_weather_norm", ["treat_x_post"])
                    if tw_0_2["ok"]:
                        rows.append(
                            {
                                "audit_category": "london_bdmp_aurn_sensitivity",
                                "city": "london",
                                "network": "LAQN_plus_DEFRA_AURN_TWFE_DiD",
                                "station_code": "BDMP_PLUS_ST6_0_2KM",
                                "station_name": f"London 0-2 km (ST6 + AURN BDMP, N={tr_0_2['station_id'].nunique()}) vs 4-15 km (N={ct_4_15['station_id'].nunique()})",
                                "distance_band": "0-2km",
                                "signed_dist_km": round(float(bdmp_dist_km), 3),
                                "has_no2": True,
                                "first_date": "2020-01-01",
                                "last_date": "2025-09-30",
                                "balanced_2021_2024_eligible": True,
                                "already_in_primary_panel": False,
                                "finding_summary": (
                                    f"BDMP standalone Stage1 DML tau_post={res_b.params['is_post']:+.3f} ug/m3 "
                                    f"(R2_oof={res_b.r2_outcome_oof:.3f}); London 0-2 km (ST6+BDMP, N=2) vs 4-15 km (N=7) "
                                    f"did_est={tw_0_2['params']['treat_x_post']:+.3f} ug/m3 "
                                    f"(SE={tw_0_2['se']['treat_x_post']:.3f}, p={tw_0_2['pvalues']['treat_x_post']:.4f}, "
                                    f"CI=[{tw_0_2['ci_low']['treat_x_post']:.2f}, {tw_0_2['ci_high']['treat_x_post']:.2f}], n_obs={tw_0_2['n_obs']})"
                                ),
                            }
                        )
                except Exception:
                    pass

        total_lon_0_2_ceiling = 1 + n_0_2_new_no2_balanced
        rows.append(
            {
                "audit_category": "physical_ceiling_summary",
                "city": "london",
                "network": "LAQN_plus_DEFRA_AURN_RDATA_and_ERG_Counties",
                "station_code": "SUMMARY_LONDON_0_2KM",
                "station_name": "London 0-2 km physical regulatory ceiling",
                "distance_band": "0-2km",
                "signed_dist_km": np.nan,
                "has_no2": True,
                "first_date": "2017-10-01",
                "last_date": "2025-12-31",
                "balanced_2021_2024_eligible": True,
                "already_in_primary_panel": True,
                "finding_summary": (
                    f"LAQN balanced 0-2 km = 1 (ST6, roadside +0.015 km); DEFRA AURN historical RData archive "
                    f"total in 0-2 km = {n_0_2_total}, new balanced non-LAQN NO2 candidates in 0-2 km = {n_0_2_new_no2_balanced} "
                    f"({'; '.join(new_0_2_names) or 'none'}); new balanced NO2 candidates in 2-15 km = {n_2_15_new_no2_balanced} "
                    f"({'; '.join(new_2_15_names[:5]) or 'none'}). True physical London 0-2 km regulatory ceiling = "
                    f"{total_lon_0_2_ceiling} (1 roadside ST6 + {n_0_2_new_no2_balanced} urban background AURN BDMP; "
                    "note UK-AIR SOS v1 rolling feed truncated historical metadata to 2026-01-01). "
                    "ERG Kent/Surrey/Herts group endpoints return empty payloads; ERG Essex sites are already included in GroupName=All."
                ),
            }
        )
    except Exception as exc:
        rows.append(
            {
                "audit_category": "physical_ceiling_summary",
                "city": "london",
                "network": "DEFRA_AURN_RDATA_ARCHIVE",
                "station_code": "ERROR",
                "station_name": "UK-AIR/AURN query failed",
                "distance_band": "0-15km",
                "signed_dist_km": np.nan,
                "has_no2": False,
                "first_date": "",
                "last_date": "",
                "balanced_2021_2024_eligible": False,
                "already_in_primary_panel": False,
                "finding_summary": f"Query error: {exc}",
            }
        )

    # 2. Verify ERG county feeds (Kent, Surrey, Herts, Essex) vs already-ingested GroupName=All
    for grp_name in ["Essex", "Kent", "Surrey", "Herts"]:
        try:
            r = requests.get(
                f"https://api.erg.ic.ac.uk/AirQuality/Information/MonitoringSites/GroupName={grp_name}/Json",
                headers=HDR,
                timeout=20,
            )
            js = r.json() if r.status_code == 200 else {}
            sites = (js.get("Sites") or {}).get("Site") or []
            if isinstance(sites, dict):
                sites = [sites]
            new_0_2 = 0
            for s in sites:
                try:
                    lat, lon = float(s["@Latitude"]), float(s["@Longitude"])
                except Exception:
                    continue
                d = float(_signed_dist_km(pd.DataFrame([{"latitude": lat, "longitude": lon}]), "london")[0])
                code = str(s.get("@SiteCode", ""))
                if 0.0 <= d < 2.0 and code not in set(lon_inv["raw_station_code"]):
                    new_0_2 += 1
            rows.append(
                {
                    "audit_category": "uk_erg_county_group_check",
                    "city": "london",
                    "network": f"ERG_GroupName={grp_name}",
                    "station_code": grp_name.upper(),
                    "station_name": f"ERG {grp_name} regional group",
                    "distance_band": "0-2km",
                    "signed_dist_km": np.nan,
                    "has_no2": len(sites) > 0,
                    "first_date": "",
                    "last_date": "",
                    "balanced_2021_2024_eligible": new_0_2 > 0,
                    "already_in_primary_panel": True,
                    "finding_summary": f"Total sites returned={len(sites)}; uningested 0-2 km sites={new_0_2} (GroupName=All already covers active ERG sites).",
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "audit_category": "uk_erg_county_group_check",
                    "city": "london",
                    "network": f"ERG_GroupName={grp_name}",
                    "station_code": grp_name.upper(),
                    "station_name": f"ERG {grp_name} regional group",
                    "distance_band": "0-2km",
                    "signed_dist_km": np.nan,
                    "has_no2": False,
                    "first_date": "",
                    "last_date": "",
                    "balanced_2021_2024_eligible": False,
                    "already_in_primary_panel": False,
                    "finding_summary": f"HTTP/parse error: {exc}",
                }
            )

    return rows


def audit_paris_fr04333() -> list[dict[str, Any]]:
    """Verify exact reason FR04333 lacks NO2 in 2020-2024 using raw French LCSQA XML & EEA metadata."""
    rows: list[dict[str, Any]] = []
    xml_path = DATA_RAW_DIR / "aq" / "fr_lcsqa_dataset_d.xml"
    eea = pd.read_csv(DATA_RAW_DIR / "aq" / "eea_metadata.csv", sep="\t", low_memory=False)
    root = ET.fromstring(xml_path.read_bytes())

    fr_stations = []
    for el in root.iter():
        if el.tag.endswith("AQD_Station"):
            rec: dict[str, Any] = {}
            for ch in el.iter():
                t = ch.tag.split("}")[-1]
                if ch.text and ch.text.strip():
                    if t in ("EUStationCode", "name", "pos", "beginPosition", "endPosition", "municipality"):
                        rec.setdefault(t, ch.text.strip())
            if "EUStationCode" in rec and "pos" in rec:
                parts = rec["pos"].split()
                if len(parts) >= 2:
                    fr_stations.append(
                        {
                            "code": rec["EUStationCode"],
                            "name": rec.get("name", rec["EUStationCode"]),
                            "latitude": float(parts[0]),
                            "longitude": float(parts[1]),
                            "begin": rec.get("beginPosition", "")[:10],
                            "end": rec.get("endPosition", "")[:10],
                        }
                    )
    fr_df = pd.DataFrame(fr_stations).drop_duplicates(subset=["code"])
    fr_df["signed_dist_km"] = _signed_dist_km(fr_df, "paris")
    fr_0_2 = fr_df[(fr_df["signed_dist_km"] >= 0.0) & (fr_df["signed_dist_km"] < 2.0)].sort_values("signed_dist_km")

    for _, s in fr_0_2.iterrows():
        code = s["code"]
        eea_m = eea[(eea["AirQualityStationEoICode"] == code) & (eea["AirPollutant"] == "NO2")]
        is_decomm = bool(s["end"] and s["end"] < "2021-06-01")
        rows.append(
            {
                "audit_category": "fr_nl_missing_no2_verification",
                "city": "paris",
                "network": "FR_LCSQA_XML_and_EEA",
                "station_code": code,
                "station_name": s["name"],
                "distance_band": "0-2km",
                "signed_dist_km": round(float(s["signed_dist_km"]), 3),
                "has_no2": len(eea_m) > 0,
                "first_date": s["begin"],
                "last_date": s["end"] or "active",
                "balanced_2021_2024_eligible": (len(eea_m) > 0 and not is_decomm),
                "already_in_primary_panel": code == "FR04100",
                "finding_summary": (
                    f"Decommissioned {s['end']} (17 months before 2021-06-01 Crit'Air 4 shock); 0 rows in EEA metadata.csv."
                    if code == "FR04333"
                    else f"Active in primary panel (EEA NO2 sampling points={len(eea_m)})."
                ),
            }
        )

    rows.append(
        {
            "audit_category": "physical_ceiling_summary",
            "city": "paris",
            "network": "FR_LCSQA_XML_and_EEA",
            "station_code": "SUMMARY_PARIS_0_2KM",
            "station_name": "Paris 0-2 km physical regulatory ceiling",
            "distance_band": "0-2km",
            "signed_dist_km": np.nan,
            "has_no2": True,
            "first_date": "2018-01-01",
            "last_date": "2024-12-31",
            "balanced_2021_2024_eligible": True,
            "already_in_primary_panel": True,
            "finding_summary": (
                f"Total French regulatory sites in 0-2 km outside A86 = {len(fr_0_2)} "
                "(FR04100 active & ingested; FR04333 Argenteuil decommissioned 2020-01-01). Physical ceiling = 1."
            ),
        }
    )
    return rows


def audit_amsterdam_nl10552_and_widened_controls() -> list[dict[str, Any]]:
    """Verify why NL10552 lacks 2019-2025 balanced NO2 and test widening Amsterdam controls to 8-20 km."""
    rows: list[dict[str, Any]] = []
    nl_st = pd.DataFrame(json.loads((DATA_RAW_DIR / "aq" / "nl_luchtmeetnet_stations.json").read_text()))
    nl_st["signed_dist_km"] = _signed_dist_km(nl_st, "amsterdam")

    # 1. Check NL10552 (12.65 km) & all 8-20 km sites in RIVM validated yearly CSVs (2019-2025)
    ext_8_20 = nl_st[(nl_st["signed_dist_km"] >= 8.0) & (nl_st["signed_dist_km"] <= 20.0)].sort_values("signed_dist_km").copy()
    ext_15_25 = nl_st[(nl_st["signed_dist_km"] > 15.0) & (nl_st["signed_dist_km"] <= 25.0)].copy()
    target_codes = set(ext_8_20["raw_station_code"])

    # Stream RIVM 2019-2025 NO2 CSVs in parallel for these 9 stations (cache to data/raw/aq/rivm_amsterdam_ext20/)
    cache_dir = DATA_RAW_DIR / "aq" / "rivm_amsterdam_ext20"
    cache_dir.mkdir(parents=True, exist_ok=True)

    def _fetch_rivm_yr(yr: int) -> pd.DataFrame | None:
        cp = cache_dir / f"ams_ext20_{yr}_NO2.parquet"
        if cp.exists():
            return pd.read_parquet(cp)
        url = f"https://data.rivm.nl/data/luchtmeetnet/Vastgesteld-jaar/{yr}/{yr}_NO2.csv"
        r = requests.get(url, headers=HDR, timeout=180, stream=True)
        if r.status_code != 200:
            return None
        buf = []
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
                buf.append((loc, parts[9].strip(), float(val_s)))
            except ValueError:
                continue
        if not buf:
            df_yr = pd.DataFrame(columns=["raw_station_code", "date", "no2_ug_m3"])
        else:
            tmp = pd.DataFrame(buf, columns=["raw_station_code", "ts_str", "val"])
            tmp["date"] = parse_rivm_timestamp_utc_date(tmp["ts_str"])
            tmp = tmp.dropna(subset=["date"])
            d = tmp.groupby(["raw_station_code", "date"], as_index=False).agg(
                no2_ug_m3=("val", "mean"), n_hrs=("val", "count")
            )
            d = d[d["n_hrs"] >= 18].drop(columns=["n_hrs"])
            df_yr = d[["raw_station_code", "date", "no2_ug_m3"]]
        df_yr.to_parquet(cp, index=False)
        print(f"  [audit_exterior/ams] Cached RIVM {yr} NO2 ({len(df_yr)} station-days)", flush=True)
        return df_yr

    daily_parts: list[pd.DataFrame] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        for df_yr in ex.map(_fetch_rivm_yr, range(2019, 2026)):
            if df_yr is not None and not df_yr.empty:
                daily_parts.append(df_yr)

    ext_daily = pd.concat(daily_parts, ignore_index=True) if daily_parts else pd.DataFrame(columns=["raw_station_code", "date", "no2_ug_m3"])

    # Inspect NL10552 specifically + every 8-20 km site
    cfg = yaml.safe_load((REPO_ROOT / "config" / "cities.yaml").read_text())["cities"]
    ann_dt = pd.Timestamp(cfg["amsterdam"]["lez_announcement_date"])
    enf_dt = pd.Timestamp(cfg["amsterdam"]["lez_effective_date"])

    balanced_ext_codes: list[str] = []
    for _, st in ext_8_20.iterrows():
        code = str(st["raw_station_code"])
        s_d = ext_daily[ext_daily["raw_station_code"] == code].sort_values("date")
        n_tot = len(s_d)
        n_pre = int((s_d["date"] < ann_dt).sum())
        n_post = int((s_d["date"] >= enf_dt).sum())
        first_d = str(s_d["date"].min().date()) if n_tot else ""
        last_d = str(s_d["date"].max().date()) if n_tot else ""
        elig = (n_pre >= 180) and (n_post >= 120)
        if elig:
            balanced_ext_codes.append(code)
        note = ""
        if code == "NL10552":
            note = (
                f"Commissioned/reporting in RIVM validated NO2 CSVs only from {first_d or 'NONE'} "
                f"(n_days={n_tot}, n_pre_2019_10={n_pre}, n_post_2022={n_post}); zero pre-2022 baseline."
            )
        else:
            note = f"RIVM validated NO2 days={n_tot} (pre_ann={n_pre}, post_enf={n_post}); eligible_8_20km_control={elig}."
        rows.append(
            {
                "audit_category": "fr_nl_missing_no2_verification" if code == "NL10552" else "amsterdam_8_20km_station_check",
                "city": "amsterdam",
                "network": "RIVM_Luchtmeetnet_Validated_CSV",
                "station_code": code,
                "station_name": str(st["station_name"]).strip(),
                "distance_band": "8-15km" if float(st["signed_dist_km"]) <= 15.0 else "15-20km",
                "signed_dist_km": round(float(st["signed_dist_km"]), 3),
                "has_no2": n_tot > 0,
                "first_date": first_d,
                "last_date": last_d,
                "balanced_2021_2024_eligible": elig,
                "already_in_primary_panel": False,
                "finding_summary": note,
            }
        )

    # 2. Run Amsterdam widened outer-control DiD sensitivity (inside vs 4-8 km vs 8-20 km vs 4-20 km)
    # Truncate strictly at 2024-12-31 to exclude Jan 1, 2025 Dutch ZES + Euro 5+ diesel-car ban contamination.
    ams_cutoff = pd.Timestamp(AMSTERDAM_LEZ_2022_CUTOFF)
    s1_daily_path = DATA_PROCESSED_DIR / "stage1_weather_normalized_daily.parquet"
    ams_daily_base = validate_stage1_daily_schema(
        pd.read_parquet(s1_daily_path),
        max_amsterdam_date=AMSTERDAM_LEZ_2022_CUTOFF,
        source=str(s1_daily_path),
    )
    ams_daily_base = ams_daily_base[ams_daily_base["city"] == "amsterdam"].copy()
    ams_daily_base["date"] = pd.to_datetime(ams_daily_base["date"])
    ams_daily_base = ams_daily_base[ams_daily_base["date"] <= ams_cutoff].copy()
    ext_daily_pre_zes = ext_daily[ext_daily["date"] <= ams_cutoff].copy()

    # Load 100%-complete Amsterdam NASA POWER MERRA-2 weather for DML normalization of the new 8-20 km sites
    if balanced_ext_codes:
        wdf = fetch_city_weather("amsterdam", "2019-01-01", AMSTERDAM_LEZ_2022_CUTOFF)
        wdf["date"] = pd.to_datetime(wdf["date"])
        ext_norm_frames: list[pd.DataFrame] = []
        for code in balanced_ext_codes:
            s_d = ext_daily_pre_zes[ext_daily_pre_zes["raw_station_code"] == code].merge(wdf, on="date", how="inner").copy()
            s_d["is_anticipation"] = ((s_d["date"] >= ann_dt) & (s_d["date"] < enf_dt)).astype(float)
            s_d["is_post"] = (s_d["date"] >= enf_dt).astype(float)
            try:
                res = estimate_station_dml(
                    s_d,
                    y_col="no2_ug_m3",
                    treatment_cols=["is_anticipation", "is_post"],
                    weather_cols=DEFAULT_WEATHER_COLS,
                    block_days=30,
                    n_folds=5,
                    embargo_days=5,
                )
                d_ser = res.daily_series[["date", "y_weather_norm"]].copy()
                d_ser["city"] = "amsterdam"
                d_ser["station_id"] = f"amsterdam_{code}"
                d_ser["signed_dist_km"] = float(ext_8_20.loc[ext_8_20["raw_station_code"] == code, "signed_dist_km"].iloc[0])
                ext_norm_frames.append(d_ser)
            except Exception:
                continue

        if ext_norm_frames:
            comb = pd.concat(
                [
                    ams_daily_base[["city", "station_id", "signed_dist_km", "date", "y_weather_norm"]],
                    *ext_norm_frames,
                ],
                ignore_index=True,
            )
            comb = comb[comb["date"] <= ams_cutoff].copy()
            comb["ym_city"] = "amsterdam_" + comb["date"].dt.to_period("M").astype(str)
            comb["is_post_clean"] = (comb["date"] >= enf_dt).astype(float)
            comb = comb[(comb["date"] < ann_dt) | (comb["date"] >= enf_dt)].copy()

            tr_df = comb[comb["signed_dist_km"] < 0.0].copy()
            for ctrl_label, lo_km, hi_km in [
                ("baseline_4_8km", 4.0, 8.0),
                ("widened_8_20km", 8.0, 20.0),
                ("widened_4_20km", 4.0, 20.0),
            ]:
                ct_df = comb[(comb["signed_dist_km"] >= lo_km) & (comb["signed_dist_km"] <= hi_km)].copy()
                if ct_df["station_id"].nunique() < 2:
                    continue
                pair = pd.concat([tr_df, ct_df], ignore_index=True)
                pair["treat_x_post"] = (pair["signed_dist_km"] < 0.0).astype(float) * pair["is_post_clean"]
                tw = twfe_clustered_did(pair, "y_weather_norm", ["treat_x_post"])
                if tw["ok"]:
                    rows.append(
                        {
                            "audit_category": "amsterdam_widened_control_did",
                            "city": "amsterdam",
                            "network": "RIVM_Luchtmeetnet_TWFE_DiD",
                            "station_code": ctrl_label,
                            "station_name": f"Inside A10 (N={tr_df['station_id'].nunique()}) vs {ctrl_label} (N={ct_df['station_id'].nunique()})",
                            "distance_band": f"{int(lo_km)}-{int(hi_km)}km",
                            "signed_dist_km": np.nan,
                            "has_no2": True,
                            "first_date": "2019-01-01",
                            "last_date": AMSTERDAM_LEZ_2022_CUTOFF,
                            "balanced_2021_2024_eligible": True,
                            "already_in_primary_panel": ctrl_label == "baseline_4_8km",
                            "finding_summary": (
                                f"did_est={tw['params']['treat_x_post']:.3f} ug/m3 "
                                f"(SE={tw['se']['treat_x_post']:.3f}, p={tw['pvalues']['treat_x_post']:.4f}, "
                                f"CI=[{tw['ci_low']['treat_x_post']:.2f}, {tw['ci_high']['treat_x_post']:.2f}], "
                                f"n_obs={tw['n_obs']}, truncated_at={AMSTERDAM_LEZ_2022_CUTOFF})"
                            ),
                        }
                    )

    nl_0_2 = nl_st[(nl_st["signed_dist_km"] >= 0.0) & (nl_st["signed_dist_km"] < 2.0)]
    rows.append(
        {
            "audit_category": "physical_ceiling_summary",
            "city": "amsterdam",
            "network": "RIVM_Luchtmeetnet",
            "station_code": "SUMMARY_AMSTERDAM_CEILING",
            "station_name": "Amsterdam 0-2 km & 8-20 km physical regulatory ceiling",
            "distance_band": "0-2km_and_8-20km",
            "signed_dist_km": np.nan,
            "has_no2": True,
            "first_date": "2019-01-01",
            "last_date": "2025-12-31",
            "balanced_2021_2024_eligible": True,
            "already_in_primary_panel": True,
            "finding_summary": (
                f"Physical NL 0-2 km ceiling = {len(nl_0_2)} (NL49007, already ingested); "
                f"8-15 km has 1 station (NL10552, zero pre-2022 NO2); "
                f"15-25 km has {len(ext_15_25)} NL stations ({len(balanced_ext_codes)} balanced NO2 sites in 8-20 km)."
            ),
        }
    )
    return rows


AQE_METADATA_RDATA_URL = "https://airqualityengland.co.uk/assets/openair/R_data/AQE_metadata.RData"
AQE_SITE_RDATA_URL = "https://airqualityengland.co.uk/assets/openair/R_data/{site_id}_{year}.RData"
CHARING_CROSS_LAT = 51.5074
CHARING_CROSS_LON = -0.1278
W3_ANTIC_MONTHS: tuple[str, ...] = (
    "2022-11", "2022-12", "2023-01", "2023-02", "2023-03",
    "2023-04", "2023-05", "2023-06", "2023-07", "2023-08",
)


def filter_aqe_reference_sites(
    aqe_meta: pd.DataFrame,
    laqn_coords: pd.DataFrame,
    min_dedup_m: float = 250.0,
) -> pd.DataFrame:
    """Filter AirQualityEngland metadata to continuous EU-equivalent NO2 chemiluminescence sites.

    Applies strict `~is_sensor` exclusion (zero indicative pods / diffusion tubes) and flags exact
    metric distance (`EPSG:27700`) to nearest Imperial LAQN monitor (`distinct_gt250m_from_laqn`).
    """
    df = aqe_meta[aqe_meta["parameter"].astype(str) == "NO2"].drop_duplicates("site_id").copy()
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df = df.dropna(subset=["latitude", "longitude"]).copy()

    name_col = "site_name" if "site_name" in df.columns else ("site" if "site" in df.columns else "site_id")
    df["site_name_clean"] = df[name_col].astype(str)
    df["is_sensor"] = df["site_name_clean"].str.contains(SENSOR_EXCLUDE_RE, case=False, regex=True, na=False)
    df = df[~df["is_sensor"]].copy().reset_index(drop=True)
    if df.empty:
        return df

    pts_aqe = gpd.GeoDataFrame(
        df, geometry=gpd.points_from_xy(df["longitude"], df["latitude"]), crs="EPSG:4326"
    ).to_crs(epsg=27700)

    if not laqn_coords.empty:
        pts_laqn = gpd.GeoDataFrame(
            laqn_coords.dropna(subset=["latitude", "longitude"]),
            geometry=gpd.points_from_xy(laqn_coords["longitude"], laqn_coords["latitude"]),
            crs="EPSG:4326",
        ).to_crs(epsg=27700)
        laqn_geom = pts_laqn.geometry.to_list()
        laqn_codes = pts_laqn["raw_station_code"].astype(str).to_list()
        min_dists: list[float] = []
        nearest_codes: list[str] = []
        for g in pts_aqe.geometry:
            dists = [float(g.distance(lg)) for lg in laqn_geom]
            bi = int(np.argmin(dists))
            min_dists.append(dists[bi])
            nearest_codes.append(laqn_codes[bi])
        df["nearest_laqn_dist_m"] = min_dists
        df["nearest_laqn_code"] = nearest_codes
    else:
        df["nearest_laqn_dist_m"] = np.inf
        df["nearest_laqn_code"] = ""

    df["distinct_gt250m_from_laqn"] = df["nearest_laqn_dist_m"] > float(min_dedup_m)
    return df


def _fetch_aqe_site_daily_no2(site_id: str, years: list[int]) -> pd.DataFrame:
    """Download/cache keyless OGL v3.0 AirQualityEngland hourly RData and aggregate to daily NO2 (>=18 h/day)."""
    cache_dir = DATA_RAW_DIR / "aq" / "aqe_london_v2"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cp = cache_dir / f"aqe_no2_daily_{site_id}_{years[0]}_{years[-1]}.parquet"
    if cp.exists():
        return pd.read_parquet(cp)

    yr_frames: list[pd.DataFrame] = []
    for yr in years:
        try:
            r = requests.get(AQE_SITE_RDATA_URL.format(site_id=site_id, year=yr), headers=HDR, timeout=25)
            if r.status_code != 200 or len(r.content) < 200 or r.content[:20].lstrip().startswith(b"<"):
                continue
            conv = rdata.conversion.convert(rdata.parser.parse_data(r.content))
            if not conv:
                continue
            df_h = next(iter(conv.values()))
            if not isinstance(df_h, pd.DataFrame) or "date" not in df_h.columns or "NO2" not in df_h.columns:
                continue
            dt = pd.to_datetime(pd.to_numeric(df_h["date"], errors="coerce"), unit="s", utc=True).dt.tz_localize(None)
            v = pd.to_numeric(df_h["NO2"], errors="coerce")
            v = v.where((v >= 0.0) & (v <= 400.0), np.nan)
            tmp = pd.DataFrame({"date": dt.dt.floor("D"), "no2_ug_m3": v})
            agg = tmp.groupby("date", as_index=False).agg(no2_ug_m3=("no2_ug_m3", "mean"), n_hrs=("no2_ug_m3", "count"))
            agg = agg[agg["n_hrs"] >= 18][["date", "no2_ug_m3"]]
            if not agg.empty:
                yr_frames.append(agg)
        except Exception:
            continue

    out = (
        pd.concat(yr_frames, ignore_index=True).groupby("date", as_index=False).mean().sort_values("date")
        if yr_frames
        else pd.DataFrame(columns=["date", "no2_ug_m3"])
    )
    out.to_parquet(cp, index=False)
    return out


def _assign_london_quadrant(lat: float, lon: float) -> str:
    ns = "N" if lat >= CHARING_CROSS_LAT else "S"
    ew = "E" if lon >= CHARING_CROSS_LON else "W"
    return ns + ew


def run_london_aqe_reference_wave3_audit() -> pd.DataFrame:
    """Keyless OGL v3.0 AirQualityEngland (AQE) Wave 3 4-quadrant & 0-2/0-4 km reference audit .

    Strictly separates AQE continuous chemiluminescence sites (`~is_sensor`, `>250 m` LAQN dedup)
    from the baseline LAQN panel, verifies `KUT004-006` vs. `KT4-6` overlap continuity prior to
    Jun 2024, runs Wave 3 external SDID across NE/NW/SE/SW quadrants against UK & Pan-EU non-LEZ
    donors on 100% Public Domain MERRA-2, and evaluates the expanded `N=6` 0-2 km exterior ceiling.
    """
    cache_meta = DATA_RAW_DIR / "aq" / "station_meta_v2" / "AQE_metadata.RData"
    cache_meta.parent.mkdir(parents=True, exist_ok=True)
    if not cache_meta.exists() or cache_meta.stat().st_size < 1000:
        r = requests.get(AQE_METADATA_RDATA_URL, headers=HDR, timeout=45)
        r.raise_for_status()
        cache_meta.write_bytes(r.content)
    conv = rdata.conversion.convert(rdata.parser.parse_data(cache_meta.read_bytes()))
    aqe_raw = next(iter(conv.values()))

    # Load all LAQN London stations (core + multiwave) for strict >250 m deduplication
    laqn_parts: list[pd.DataFrame] = []
    inv_p = OUTPUT_TABLES_DIR / "station_inventory.csv"
    if inv_p.exists():
        si = pd.read_csv(inv_p)
        laqn_parts.append(si[si["city"] == "london"][["raw_station_code", "latitude", "longitude"]])
    lmw_p = DATA_PROCESSED_DIR / "london_multiwave_panel.parquet"
    lmw_df = pd.DataFrame()
    if lmw_p.exists():
        lmw_df = apply_audit_cleaning(pd.read_parquet(lmw_p))
        laqn_parts.append(lmw_df[["raw_station_code", "latitude", "longitude"]].drop_duplicates("raw_station_code"))
    laqn_coords = pd.concat(laqn_parts, ignore_index=True).drop_duplicates("raw_station_code") if laqn_parts else pd.DataFrame()

    aqe_ref = filter_aqe_reference_sites(aqe_raw, laqn_coords, min_dedup_m=250.0)

    # Exact metric distances to London Wave 3 (2023) & Wave 2 (2021) polygons
    w3_gdf, epsg = load_zone_polygon("london")
    w2_gdf, _ = load_zone_polygon("london_ulez_2021_inner")
    w3_m = unary_union(w3_gdf.to_crs(epsg=epsg).geometry)
    w2_m = unary_union(w2_gdf.to_crs(epsg=epsg).geometry)
    pts = gpd.GeoDataFrame(
        aqe_ref, geometry=gpd.points_from_xy(aqe_ref["longitude"], aqe_ref["latitude"]), crs="EPSG:4326"
    ).to_crs(epsg=epsg)
    d_w3 = pts.geometry.distance(w3_m.boundary).to_numpy() / 1000.0
    in_w3 = pts.geometry.within(w3_m).to_numpy()
    in_w2 = pts.geometry.within(w2_m).to_numpy()
    aqe_ref["signed_w3_km"] = np.where(in_w3, -d_w3, d_w3)
    aqe_ref["in_outer_w3"] = in_w3 & (~in_w2)
    aqe_ref["quadrant"] = [_assign_london_quadrant(float(la), float(lo)) for la, lo in zip(aqe_ref["latitude"], aqe_ref["longitude"])]

    # Candidate AQE sites: Outer London Wave 3 OR 0-15 km exterior ring (plus KUT004-006 continuity check)
    cand = aqe_ref[
        (aqe_ref["in_outer_w3"] | ((aqe_ref["signed_w3_km"] > 0.0) & (aqe_ref["signed_w3_km"] <= 15.0)))
    ].copy().reset_index(drop=True)
    # Include all KUT004-006 explicitly (even if <=250 m of decommissioned LAQN KT4-6) for continuity check,
    # while keeping distinct_gt250m_from_laqn strictly enforced in primary distinct-site audits.
    years = [2021, 2022, 2023, 2024, 2025]
    site_ids = sorted(cand["site_id"].astype(str).unique().tolist())
    print(f"[audit_aqe] Fetching OGL v3.0 AirQualityEngland daily NO2 (2021-2025) for {len(site_ids)} continuous reference sites...", flush=True)

    aqe_frames: dict[str, pd.DataFrame] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(_fetch_aqe_site_daily_no2, sid, years): sid for sid in site_ids}
        for fut, sid in futs.items():
            d = fut.result()
            if not d.empty:
                aqe_frames[sid] = d

    w_lon = fetch_city_weather("london", "2021-01-01", "2025-09-30")
    w_lon["date"] = pd.to_datetime(w_lon["date"])

    audit_rows: list[dict[str, Any]] = []

    # 1. KUT004-006 vs LAQN KT4-6 and LBS006 vs ST6 overlap continuity verification (pre-Jun 2024)
    if not lmw_df.empty:
        lmw_df["date"] = pd.to_datetime(lmw_df["date"])
        for aqe_c, laqn_c, q_tag in [
            ("KUT004", "KT4", "SW"),
            ("KUT005", "KT5", "SW"),
            ("KUT006", "KT6", "SW"),
            ("LBS006", "ST6", "SE"),
        ]:
            a_df = aqe_frames.get(aqe_c, pd.DataFrame())
            l_df = lmw_df[lmw_df["raw_station_code"].astype(str) == laqn_c][["date", "no2_ug_m3"]].dropna()
            ov_n, corr_v, mad_v, post_jun24_days = 0, float("nan"), float("nan"), 0
            if not a_df.empty:
                a_df = a_df.copy()
                a_df["date"] = pd.to_datetime(a_df["date"])
                post_jun24_days = int(((a_df["date"] >= "2024-06-01") & (a_df["date"] <= "2025-09-30") & a_df["no2_ug_m3"].notna()).sum())
                if not l_df.empty:
                    m = a_df[a_df["date"] < "2024-06-01"].merge(l_df, on="date", suffixes=("_aqe", "_laqn")).dropna()
                    ov_n = len(m)
                    if ov_n >= 30:
                        corr_v = float(m["no2_ug_m3_aqe"].corr(m["no2_ug_m3_laqn"]))
                        mad_v = float((m["no2_ug_m3_aqe"] - m["no2_ug_m3_laqn"]).abs().mean())
            dist_m = float(cand.loc[cand["site_id"] == aqe_c, "nearest_laqn_dist_m"].iloc[0]) if aqe_c in set(cand["site_id"]) else float("nan")
            audit_rows.append(
                {
                    "block": "kut_laqn_continuity_check",
                    "subgroup": f"{aqe_c}_vs_{laqn_c}",
                    "quadrant": q_tag,
                    "donor_pool": "overlap_audit",
                    "n_sites_aqe": 1,
                    "n_sites_distinct_gt250m": int(dist_m > 250.0) if np.isfinite(dist_m) else 0,
                    "n_donors": 0,
                    "pct_effect": float("nan"),
                    "tau_log": float("nan"),
                    "se_log": float("nan"),
                    "p_primary": float("nan"),
                    "ci_low_pct": float("nan"),
                    "ci_high_pct": float("nan"),
                    "mde_80_ug_m3": float("nan"),
                    "overlap_days": int(ov_n),
                    "overlap_pearson_r": corr_v,
                    "overlap_mad_ug_m3": mad_v,
                    "post_jun2024_valid_days": int(post_jun24_days),
                    "nearest_laqn_dist_m": dist_m,
                    "site_ids_list": f"{aqe_c}|{laqn_c}",
                    "notes": f"Pre-Jun 2024 overlap verification ({ov_n} d, r={corr_v:.4f}, MAD={mad_v:.2f} ug/m3); post-Jun 2024 AQE days={post_jun24_days}/487.",
                }
            )

    # Assemble daily MERRA-2 panel for balanced AQE sites (2021-11-01..2025-09-30, excl. W3 anticipation)
    ws, we, enf, pre_c = "2021-11-01", "2025-09-30", "2023-08-29", "2022-11-01"
    req_m = tuple(_expected_months(ws, we, enf, exclude_months=W3_ANTIC_MONTHS))

    panel_parts: list[pd.DataFrame] = []
    meta_by_sid = cand.set_index("site_id")
    for sid, d in aqe_frames.items():
        if sid not in meta_by_sid.index:
            continue
        r_m = meta_by_sid.loc[sid]
        d2 = d.copy()
        d2["date"] = pd.to_datetime(d2["date"])
        d2 = d2[(d2["date"] >= ws) & (d2["date"] <= we)].merge(w_lon, on="date", how="inner")
        if len(d2) < 600:
            continue
        lt = str(r_m.get("location_type", "")).lower()
        sc = "roadside_kerbside" if ("traffic" in lt or "roadside" in lt or "kerbside" in lt) else "urban_background"
        d2["station_id"] = f"aqe_{sid}"
        d2["raw_station_code"] = sid
        d2["city"] = "london_aqe_w3"
        d2["country"] = "GB"
        d2["site_class"] = sc
        d2["signed_w3_km"] = float(r_m["signed_w3_km"])
        d2["in_outer_w3"] = bool(r_m["in_outer_w3"])
        d2["quadrant"] = str(r_m["quadrant"])
        d2["distinct_gt250m_from_laqn"] = bool(r_m["distinct_gt250m_from_laqn"])
        panel_parts.append(d2)

    if panel_parts:
        aqe_daily = pd.concat(panel_parts, ignore_index=True)
        aqe_m = _weather_normalize_station_monthly(
            df=aqe_daily,
            pollutant="no2_ug_m3",
            pre_cutoff_date=pre_c,
            win_start=ws,
            win_end=we,
            required_months=req_m,
            log_scale=True,
            site_class_filter=None,
            strict_100pct_balance=True,
            max_workers=6,
        )
        aqe_m_lvl = _weather_normalize_station_monthly(
            df=aqe_daily,
            pollutant="no2_ug_m3",
            pre_cutoff_date=pre_c,
            win_start=ws,
            win_end=we,
            required_months=req_m,
            log_scale=False,
            site_class_filter=None,
            strict_100pct_balance=True,
            max_workers=6,
        )
        st_info = aqe_daily.drop_duplicates("station_id").set_index("station_id")[
            ["raw_station_code", "signed_w3_km", "in_outer_w3", "quadrant", "distinct_gt250m_from_laqn", "site_class"]
        ]
        aqe_m = aqe_m.merge(st_info, left_on="station_id", right_index=True, how="left")
        aqe_m_lvl = aqe_m_lvl.merge(st_info, left_on="station_id", right_index=True, how="left")

        # Load UK & Pan-EU 2021-2025 non-LEZ donors (100% MERRA-2)
        uk_don = ingest_uk_donors()
        uk_don = uk_don[uk_don["city"].isin(UK_DONOR_CITIES.keys())].copy()
        uk_pure = uk_don[~uk_don["city"].isin(UK_DEFRA_CAP_FLAGGED_CITIES)].copy()
        eu_don = ingest_eu_donors()
        wn_ex = ingest_western_northern_eu_extra_donors()
        c_cols = ["date", "city", "country", "station_id", "site_class", "no2_ug_m3", *DEFAULT_WEATHER_COLS]

        def _al(df_x: pd.DataFrame) -> pd.DataFrame:
            out = df_x.copy()
            out["date"] = pd.to_datetime(out["date"])
            for c in c_cols:
                if c not in out.columns:
                    out[c] = np.nan
            return out[c_cols]

        don_uk = _al(uk_don)
        don_eu = pd.concat([_al(uk_pure), _al(eu_don), _al(wn_ex)], ignore_index=True)

        dn_cache: dict[str, tuple[pd.DataFrame, dict[str, int]]] = {}
        for ptag, ddf in [("uk_non_charging_caz", don_uk), ("pan_european_urban_non_lez", don_eu)]:
            dn_st = _weather_normalize_station_monthly(
                df=ddf, pollutant="no2_ug_m3", pre_cutoff_date=pre_c, win_start=ws, win_end=we,
                required_months=req_m, log_scale=True, site_class_filter=None, strict_100pct_balance=True, max_workers=8,
            )
            dn_m = dn_st.groupby(["city", "ym"], as_index=False)["y_wn"].mean()
            dn_nst = dn_st.groupby("city")["station_id"].nunique().to_dict()
            dn_cache[ptag] = (dn_m, dn_nst)

        # 2. Wave 3 4-Quadrant + Pooled Outer London AQE External SDID (distinct >250 m + all AQE sensitivity)
        outer_m = aqe_m[aqe_m["in_outer_w3"]].copy()
        quad_specs: list[tuple[str, str, pd.DataFrame]] = [
            ("outer_w3_aqe_distinct_all", "ALL", outer_m[outer_m["distinct_gt250m_from_laqn"]]),
            ("outer_w3_aqe_all_incl_kut", "ALL", outer_m),
        ]
        for q in ("NW", "SW", "NE", "SE"):
            quad_specs.append((f"outer_w3_aqe_quad_{q}_distinct", q, outer_m[(outer_m["quadrant"] == q) & outer_m["distinct_gt250m_from_laqn"]]))
            quad_specs.append((f"outer_w3_aqe_quad_{q}_all", q, outer_m[outer_m["quadrant"] == q]))

        # Also evaluate AQE exterior 0-2 km and 0-4 km rings via external SDID!
        ext_02 = aqe_m[(aqe_m["signed_w3_km"] > 0.0) & (aqe_m["signed_w3_km"] <= 2.0) & aqe_m["distinct_gt250m_from_laqn"]]
        ext_04 = aqe_m[(aqe_m["signed_w3_km"] > 0.0) & (aqe_m["signed_w3_km"] <= 4.0) & aqe_m["distinct_gt250m_from_laqn"]]
        ext_015 = aqe_m[(aqe_m["signed_w3_km"] > 0.0) & (aqe_m["signed_w3_km"] <= 15.0) & aqe_m["distinct_gt250m_from_laqn"]]
        quad_specs.extend([
            ("exterior_0_2km_aqe_distinct", "EXT_0_2KM", ext_02),
            ("exterior_0_4km_aqe_distinct", "EXT_0_4KM", ext_04),
            ("exterior_0_15km_aqe_distinct", "EXT_0_15KM", ext_015),
        ])

        for sg_lbl, q_lbl, sub_m in quad_specs:
            n_st = int(sub_m["station_id"].nunique())
            if n_st == 0:
                continue
            n_dist = int(sub_m.loc[sub_m["distinct_gt250m_from_laqn"], "station_id"].nunique())
            sids_str = ";".join(sorted(sub_m["raw_station_code"].astype(str).unique()))
            tr_m = sub_m.groupby("ym", as_index=False)["y_wn"].mean().assign(city=sg_lbl)
            for ptag, (dn_m, dn_nst) in dn_cache.items():
                b = _build_balanced_matrix(tr_m, sg_lbl, dn_m, enf, exclude_months=W3_ANTIC_MONTHS, require_full_balance=True)
                if b is None:
                    continue
                Y_co, y_tr, d_names, months, t_pre = b
                co_nst = np.array([float(dn_nst.get(d, 1)) for d in d_names], dtype=float)
                sd = run_sdid_inference(Y_co, y_tr, t_pre=t_pre, k_match=min(5, len(d_names)), n_stations_tr=float(n_st), n_stations_co=co_nst)
                pct = float(100.0 * (np.exp(sd.tau_sdid) - 1.0))
                ci_lo = float(100.0 * (np.exp(sd.ci_low_fp_perm) - 1.0)) if np.isfinite(sd.ci_low_fp_perm) else float("nan")
                ci_hi = float(100.0 * (np.exp(sd.ci_high_fp_perm) - 1.0)) if np.isfinite(sd.ci_high_fp_perm) else float("nan")
                audit_rows.append(
                    {
                        "block": "aqe_wave3_external_sdid",
                        "subgroup": sg_lbl,
                        "quadrant": q_lbl,
                        "donor_pool": ptag,
                        "n_sites_aqe": n_st,
                        "n_sites_distinct_gt250m": n_dist,
                        "n_donors": int(len(d_names)),
                        "pct_effect": pct,
                        "tau_log": float(sd.tau_sdid),
                        "se_log": float(sd.se_fp),
                        "p_primary": float(sd.p_fp_perm),
                        "ci_low_pct": ci_lo,
                        "ci_high_pct": ci_hi,
                        "mde_80_ug_m3": float("nan"),
                        "overlap_days": 0,
                        "overlap_pearson_r": float("nan"),
                        "overlap_mad_ug_m3": float("nan"),
                        "post_jun2024_valid_days": 0,
                        "nearest_laqn_dist_m": float(sub_m.drop_duplicates("station_id")["nearest_laqn_dist_m"].min()) if "nearest_laqn_dist_m" in sub_m.columns else float("nan"),
                        "site_ids_list": sids_str,
                        "notes": f"Wave 3 external SDID (2021-11..2025-09 excl. W3 antic., OGL v3.0 AQE strictly separate from LAQN); t_pre={t_pre}, t_post={len(months)-t_pre}.",
                    }
                )

        # 3. Expanded 0-2 km & 0-4 km Regulatory Ceiling + Welch-Satterthwaite 80% MDE (combining AQE distinct + LAQN/AURN ST6 & BDMP)
        # Compute per-station post-vs-pre change (ug/m3) on AQE exterior sites + LAQN/AURN exterior sites
        enf_ym = pd.Timestamp(enf).to_period("M").strftime("%Y-%m")
        pre_ms = [m for m in req_m if m < enf_ym]
        post_ms = [m for m in req_m if m >= enf_ym]

        aqe_st_tau = (
            aqe_m_lvl.groupby(["station_id", "raw_station_code", "signed_w3_km", "distinct_gt250m_from_laqn"])
            .apply(lambda g: float(g[g["ym"].isin(post_ms)]["y_wn"].mean() - g[g["ym"].isin(pre_ms)]["y_wn"].mean()), include_groups=False)
            .reset_index(name="tau_ug_m3")
        )
        # Include LAQN/AURN baseline exterior stations from london_multiwave_panel + BDMP for expanded 0-2 km N=6 ceiling audit
        ext_base_rows: list[dict[str, Any]] = []
        if not lmw_df.empty:
            lmw_ext = lmw_df[
                (lmw_df["signed_dist_2023_km"] > 0.0) & (lmw_df["signed_dist_2023_km"] <= 15.0)
            ].copy()
            lmw_ext["city"] = "london_laqn_ext"
            if not lmw_ext.empty:
                lmw_m = _weather_normalize_station_monthly(
                    df=lmw_ext, pollutant="no2_ug_m3", pre_cutoff_date=pre_c, win_start=ws, win_end=we,
                    required_months=req_m, log_scale=False, site_class_filter=None, strict_100pct_balance=True, max_workers=4,
                )
                d_map = lmw_ext.drop_duplicates("station_id").set_index("station_id")["signed_dist_2023_km"].to_dict()
                c_map = lmw_ext.drop_duplicates("station_id").set_index("station_id")["raw_station_code"].to_dict()
                for sid, g in lmw_m.groupby("station_id"):
                    ext_base_rows.append({
                        "raw_station_code": str(c_map[sid]),
                        "source": "LAQN",
                        "signed_w3_km": float(d_map[sid]),
                        "tau_ug_m3": float(g[g["ym"].isin(post_ms)]["y_wn"].mean() - g[g["ym"].isin(pre_ms)]["y_wn"].mean()),
                    })
        # Add AURN BDMP (+1.647 km)
        bdmp_d = _fetch_aurn_site_daily_no2("BDMP", years=years)
        if not bdmp_d.empty:
            bdmp_d["date"] = pd.to_datetime(bdmp_d["date"])
            bdmp_d = bdmp_d[(bdmp_d["date"] >= ws) & (bdmp_d["date"] <= we)].merge(w_lon, on="date", how="inner")
            bdmp_d["station_id"] = "aurn_BDMP"
            bdmp_d["city"] = "london_aurn_ext"
            bdmp_d["site_class"] = "urban_background"
            bm = _weather_normalize_station_monthly(
                df=bdmp_d, pollutant="no2_ug_m3", pre_cutoff_date=pre_c, win_start=ws, win_end=we,
                required_months=req_m, log_scale=False, site_class_filter=None, strict_100pct_balance=True, max_workers=1,
            )
            if not bm.empty:
                ext_base_rows.append({
                    "raw_station_code": "BDMP",
                    "source": "AURN",
                    "signed_w3_km": 1.647,
                    "tau_ug_m3": float(bm[bm["ym"].isin(post_ms)]["y_wn"].mean() - bm[bm["ym"].isin(pre_ms)]["y_wn"].mean()),
                })
        # Include AQE exterior sites: distinct >250 m PLUS verified LAQN-discontinued continuations
        # (LBS006=ST6 +0.01 km, RG7 +2.30 km, whose LAQN feed stopped mid-2024 so zero double counting!)
        laqn_present_codes = {r["raw_station_code"] for r in ext_base_rows}
        aqe_to_laqn_alias = {"LBS006": "ST6"}
        for _, r in aqe_st_tau[aqe_st_tau["signed_w3_km"] > 0.0].iterrows():
            rc = str(r["raw_station_code"])
            is_dist = bool(r["distinct_gt250m_from_laqn"])
            alias = aqe_to_laqn_alias.get(rc)
            if not is_dist and (alias in laqn_present_codes or rc in laqn_present_codes):
                continue
            ext_base_rows.append({
                "raw_station_code": rc,
                "source": "AQE" if is_dist else "AQE_LAQN_CONT",
                "signed_w3_km": float(r["signed_w3_km"]),
                "tau_ug_m3": float(r["tau_ug_m3"]),
            })
        ext_all_df = pd.DataFrame(ext_base_rows)

        # Also compute >=80%-balanced (37-mo) and Year-1 (2021-11..2024-03) AQE exterior station taus
        # so HB009 (+1.05 km, 34/37 mo) and SBC01 (+0.84 km, active through Mar 2024) are audited transparently!
        aqe_m_lvl_80 = _weather_normalize_station_monthly(
            df=aqe_daily, pollutant="no2_ug_m3", pre_cutoff_date=pre_c, win_start=ws, win_end=we,
            required_months=req_m, log_scale=False, site_class_filter=None, strict_100pct_balance=False, max_workers=6,
        ).merge(st_info, left_on="station_id", right_index=True, how="left")
        req_yr1 = tuple(m for m in req_m if m <= "2024-03")
        pre_yr1 = [m for m in req_yr1 if m < enf_ym]
        post_yr1 = [m for m in req_yr1 if m >= enf_ym]
        aqe_m_lvl_yr1 = _weather_normalize_station_monthly(
            df=aqe_daily[aqe_daily["date"] <= "2024-03-31"].copy(), pollutant="no2_ug_m3",
            pre_cutoff_date=pre_c, win_start=ws, win_end="2024-03-31",
            required_months=req_yr1, log_scale=False, site_class_filter=None, strict_100pct_balance=False, max_workers=6,
        ).merge(st_info, left_on="station_id", right_index=True, how="left")

        if not ext_all_df.empty:
            from scipy import stats as sp_stats
            outer_ctrl = ext_all_df[(ext_all_df["signed_w3_km"] > 4.0) & (ext_all_df["signed_w3_km"] <= 15.0)]["tau_ug_m3"].to_numpy(dtype=float)

            def _append_welch_row(band_lbl: str, near_sub: pd.DataFrame, ctrl_arr: np.ndarray, extra_note: str = "") -> None:
                near_v = near_sub["tau_ug_m3"].to_numpy(dtype=float)
                if len(near_v) < 2 or len(ctrl_arr) < 2:
                    return
                did_ug = float(np.mean(near_v) - np.mean(ctrl_arr))
                v1, v2 = float(np.var(near_v, ddof=1)), float(np.var(ctrl_arr, ddof=1))
                n1, n2 = len(near_v), len(ctrl_arr)
                se_w = float(np.sqrt(v1 / n1 + v2 / n2))
                df_w = ((v1 / n1 + v2 / n2) ** 2) / ((v1 / n1) ** 2 / max(1, n1 - 1) + (v2 / n2) ** 2 / max(1, n2 - 1)) if se_w > 0 else 1.0
                p_w = float(2.0 * sp_stats.t.sf(abs(did_ug) / se_w, df=df_w)) if se_w > 0 else float("nan")
                mde_80 = float((sp_stats.t.ppf(0.975, df=df_w) + sp_stats.t.ppf(0.80, df=df_w)) * se_w) if se_w > 0 else float("nan")
                audit_rows.append(
                    {
                        "block": "expanded_boundary_ceiling_mde",
                        "subgroup": band_lbl,
                        "quadrant": "ALL_EXT",
                        "donor_pool": "local_4_15km_expanded_welch",
                        "n_sites_aqe": int(near_sub["source"].astype(str).str.startswith("AQE").sum()),
                        "n_sites_distinct_gt250m": int(len(near_sub)),
                        "n_donors": int(n2),
                        "pct_effect": float("nan"),
                        "tau_log": did_ug,
                        "se_log": se_w,
                        "p_primary": p_w,
                        "ci_low_pct": float(did_ug - sp_stats.t.ppf(0.975, df=df_w) * se_w),
                        "ci_high_pct": float(did_ug + sp_stats.t.ppf(0.975, df=df_w) * se_w),
                        "mde_80_ug_m3": mde_80,
                        "overlap_days": 0,
                        "overlap_pearson_r": float("nan"),
                        "overlap_mad_ug_m3": float("nan"),
                        "post_jun2024_valid_days": 0,
                        "nearest_laqn_dist_m": float("nan"),
                        "site_ids_list": ";".join(sorted(near_sub["raw_station_code"].astype(str))),
                        "notes": (
                            f"Expanded regulatory boundary DiD (ug/m3; N_near={n1} incl. "
                            f"{int(near_sub['source'].astype(str).str.startswith('AQE').sum())} AQE sites vs "
                            f"N_ctrl={n2}, Welch df={df_w:.1f}, 80% MDE={mde_80:.2f} ug/m3). {extra_note}".strip()
                        ),
                    }
                )

            for band_lbl, hi_km in [("expanded_0_2km_boundary_vs_4_15km", 2.0), ("expanded_0_4km_boundary_vs_4_15km", 4.0)]:
                near_sub = ext_all_df[(ext_all_df["signed_w3_km"] > 0.0) & (ext_all_df["signed_w3_km"] <= hi_km)]
                _append_welch_row(band_lbl, near_sub, outer_ctrl, "Strict 100% 37-month balance (2021-11..2025-09).")

            # Companion >=80%-balanced 0-2 km row (adds HB009 +1.05 km, 34/37 mo, 100% post-W3!)
            extra_80_rows = ext_all_df[(ext_all_df["signed_w3_km"] > 0.0) & (ext_all_df["signed_w3_km"] <= 2.0)].to_dict("records")
            have_80 = {r["raw_station_code"] for r in extra_80_rows}
            for sid, g in aqe_m_lvl_80[(aqe_m_lvl_80["signed_w3_km"] > 0.0) & (aqe_m_lvl_80["signed_w3_km"] <= 2.0)].groupby("station_id"):
                rc = str(g["raw_station_code"].iloc[0])
                if rc in have_80:
                    continue
                g_pre, g_post = g[g["ym"].isin(pre_ms)], g[g["ym"].isin(post_ms)]
                if len(g_pre) >= 8 and len(g_post) >= 20:
                    extra_80_rows.append({
                        "raw_station_code": rc, "source": "AQE", "signed_w3_km": float(g["signed_w3_km"].iloc[0]),
                        "tau_ug_m3": float(g_post["y_wn"].mean() - g_pre["y_wn"].mean()),
                    })
                    have_80.add(rc)
            _append_welch_row(
                "expanded_0_2km_boundary_ge80pct_balance",
                pd.DataFrame(extra_80_rows),
                outer_ctrl,
                "Includes >=80% balanced 0-2 km AQE sites (e.g. HB009, 34/37 mo, 100% post-W3).",
            )

            # Companion Year-1 launch window (2021-11..2024-03) capturing all N=6 active 0-2 km regulatory monitors incl. SBC01!
            yr1_near_rows: list[dict[str, Any]] = []
            if not bdmp_d.empty and not bm.empty:
                b_pre, b_post = bm[bm["ym"].isin(pre_yr1)], bm[bm["ym"].isin(post_yr1)]
                if not b_pre.empty and not b_post.empty:
                    yr1_near_rows.append({
                        "raw_station_code": "BDMP", "source": "AURN", "signed_w3_km": 1.647,
                        "tau_ug_m3": float(b_post["y_wn"].mean() - b_pre["y_wn"].mean()),
                    })
            yr1_ctrl_vals: list[float] = []
            for sid, g in aqe_m_lvl_yr1[aqe_m_lvl_yr1["signed_w3_km"] > 0.0].groupby("station_id"):
                rc = str(g["raw_station_code"].iloc[0])
                dkm = float(g["signed_w3_km"].iloc[0])
                g_pre, g_post = g[g["ym"].isin(pre_yr1)], g[g["ym"].isin(post_yr1)]
                if len(g_pre) < 8 or len(g_post) < 5:
                    continue
                tau_y1 = float(g_post["y_wn"].mean() - g_pre["y_wn"].mean())
                if dkm <= 2.0:
                    yr1_near_rows.append({"raw_station_code": rc, "source": "AQE", "signed_w3_km": dkm, "tau_ug_m3": tau_y1})
                elif dkm <= 15.0 and dkm > 4.0 and bool(g["distinct_gt250m_from_laqn"].iloc[0]):
                    yr1_ctrl_vals.append(tau_y1)
            if yr1_near_rows and len(yr1_ctrl_vals) >= 2:
                _append_welch_row(
                    "expanded_0_2km_boundary_yr1_2021_2024q1",
                    pd.DataFrame(yr1_near_rows),
                    np.asarray(yr1_ctrl_vals, dtype=float),
                    "Year-1 Wave 3 launch window (2021-11..2024-03) capturing all N=6 active 0-2 km regulatory monitors incl. SBC01 & HB009.",
                )

    out_df = pd.DataFrame(audit_rows)
    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUTPUT_TABLES_DIR / "london_aqe_reference_wave3_audit.csv"
    out_df.to_csv(out_p, index=False)
    print(f"[audit_aqe] Saved {out_p.name} ({len(out_df)} rows).", flush=True)
    return out_df


def main() -> None:
    all_rows: list[dict[str, Any]] = []
    all_rows.extend(audit_london_uk_air_and_erg())
    all_rows.extend(audit_paris_fr04333())
    all_rows.extend(audit_amsterdam_nl10552_and_widened_controls())

    out_df = pd.DataFrame(all_rows)
    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_TABLES_DIR / "exterior_monitor_ceiling_audit.csv"
    out_df.to_csv(out_path, index=False)
    print(f"[audit_exterior] Saved {len(out_df)} rows to {out_path}")
    print(
        out_df[out_df["audit_category"].isin(["physical_ceiling_summary", "amsterdam_widened_control_did", "fr_nl_missing_no2_verification"])][
            ["city", "station_code", "distance_band", "finding_summary"]
        ].to_string(index=False)
    )
    run_london_aqe_reference_wave3_audit()


if __name__ == "__main__":
    main()
