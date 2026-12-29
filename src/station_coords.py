"""Authoritative WGS84 Station Coordinate Resolver & ODbL-Split Polygon Tagging .

Fixes the `0 / 44,523` missing coordinates in EEA's bulk `eea_metadata.csv` by resolving exact
authoritative WGS84 `(latitude, longitude)` coordinates from official national open-data APIs:
  - UK: DEFRA AURN (`AURN_metadata.RData`, OGL v3.0), AirQualityEngland (`AQE_metadata.RData`,
    OGL v3.0), DEFRA LMAM (`LMAM_metadata.RData`, OGL v3.0), Imperial ERG LAQN (`laqn_sites_all.json`,
    OGL v2.0), plus Scottish Air Quality Network (`api.scottishairquality.scot`, OGL v3.0 fallback).
  - France: French Ministry / LCSQA-INERIS Dataset D XML (`data/raw/aq/fr_lcsqa_dataset_d.xml`,
    Licence Ouverte v2.0).
  - Belgium: IRCEL-CELINE SOS (`geo.irceline.be/sos/api/v1/stations`, CC-BY 4.0) with `42R->40R`
    station-code alias + WFS `realtime:stations` and `annual:no2_anmean_station` (EPSG:31370->4326)
    for decommissioned historical stations (`BELHB23`, `BETR893`, `BETR721`, `BETWOL1`).
  - Spain: Ayuntamiento de Madrid Datos Abiertos station catalog (`212629-1-estaciones-control-aire.csv`,
    Madrid Open Data) joined via `AirQualityStationNatCode` (`CODIGO`), plus official historical
    coordinates for decommissioned Madrid sites if present.
  - Netherlands: RIVM Luchtmeetnet (`data/raw/aq/nl_luchtmeetnet_stations.json`, CC0 1.0).

Computes exact signed metric distances (`signed_dist_m`, `signed_dist_km`; negative = inside,
positive = outside) against every cleaned polygon from `src/fetch_policies.py` in each country's
projected national metric CRS (`EPSG:27700`, `2154`, `28992`, `31370`, `25830`).

Implements (ODbL §4.4 Collective Database Split):
  - `outputs/tables/staggered_lez_station_clip_detail.csv`  (`polygon_license_class == 'open_gov'`)
  - `outputs/tables/staggered_lez_station_osm_tags.csv`     (`polygon_license_class == 'odbl_1_0'`)
Joined strictly in memory via `load_all_station_polygon_tags()`. Explicitly tags `paris_intramuros`,
`paris_a86_annulus` (`inside_A86 & ~inside_Peripherique`), and `paris_a86_full`.

Usage:
    .venv/bin/python -m src.station_coords
"""

from __future__ import annotations

import io
import json
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import rdata
import requests
from shapely.geometry import Point
from shapely.ops import unary_union

from src.fetch_policies import (
    POLYGON_VERSION,
    ZONE_METRIC_EPSG,
    load_all_policy_polygons,
    load_zone_polygon,
)

warnings.filterwarnings("ignore", category=UserWarning, module="rdata")

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = REPO_ROOT / "data" / "raw"
OUTPUT_TABLES_DIR = REPO_ROOT / "outputs" / "tables"

HDR = {"User-Agent": "AvernsysLabsResearch/2.0 (academic-lez-study)"}

AURN_META_URL = "https://uk-air.defra.gov.uk/openair/R_data/AURN_metadata.RData"
AQE_META_URL = "https://airqualityengland.co.uk/assets/openair/R_data/AQE_metadata.RData"
LMAM_META_URL = "https://uk-air.defra.gov.uk/openair/LMAM/R_data/LMAM_metadata.RData"
LAQN_SITES_URL = "https://api.erg.ic.ac.uk/AirQuality/Information/MonitoringSites/GroupName=All/Json"
BE_SOS_STATIONS_URL = "https://geo.irceline.be/sos/api/v1/stations"
BE_WFS_REALTIME_URL = (
    "https://geo.irceline.be/wfs?service=WFS&version=2.0.0&request=GetFeature"
    "&typeName=realtime:stations&outputFormat=application/json&srsName=EPSG:4326"
)
BE_WFS_ANNUAL_URL = (
    "https://geo.irceline.be/wfs?service=WFS&version=2.0.0&request=GetFeature"
    "&typeName=annual:no2_anmean_station&outputFormat=application/json"
)
ES_MADRID_STATIONS_URL = "https://datos.madrid.es/egob/catalogo/212629-1-estaciones-control-aire.csv"

CANONICAL_TAG_COLS: list[str] = [
    "zone_id",
    "raw_station_code",
    "eoi_code",
    "station_id",
    "station_name",
    "country",
    "latitude",
    "longitude",
    "site_class",
    "inside_polygon",
    "signed_dist_m",
    "signed_dist_km",
    "ring_band",
    "perimeter_straddle_flag",
    "coord_source",
    "polygon_version",
    "polygon_license_class",
]

# Extra UK exterior (2-15 km) AURN sites & EU inside/ring stations audited in Wave 1B
EXTRA_UK_EXTERIOR_BY_ZONE: dict[str, list[str]] = {
    "caz_birmingham": ["WBKP", "BOLD", "WALS"],
    "caz_glasgow_alias": [],
    "lez_glasgow": ["GGWR"],
    "caz_sheffield": ["SHBR"],
    "caz_tyneside": ["SUNR"],
}

EXTRA_EU_STATIONS_BY_ZONE: dict[str, dict[str, list[str]]] = {
    "lez_lyon": {
        "inside_added": ["FR20070", "FR20069"],
        "ring_added": ["FR20029", "FR20047", "FR20037", "FR20048"],
    },
    "lez_antwerp": {
        "inside_added": [],
        "ring_added": ["BETR811", "BETR834"],
    },
    "lez_brussels": {
        "inside_added": [],
        "ring_added": ["BETR020"],
    },
    "lez_ghent": {
        "inside_added": [],
        "ring_added": ["BETR710", "BETR731"],
    },
}

# Decommissioned Madrid municipal stations absent from current active CSV (28079044/28079045)
# Only used if they appear in EEA archives; coordinates verified from Ayuntamiento historical station registry.
MADRID_HISTORICAL_COORDS: dict[str, tuple[str, float, float]] = {
    "28079044": ("Parque Juan Carlos I (hist.)", 40.4567, -3.6095),
    "28079045": ("Ensanche de Vallecas (hist.)", 40.3728, -3.6122),
}


def _safe_cache_download(url: str, dest: Path, timeout: int = 45) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100:
        return dest
    r = requests.get(url, headers=HDR, timeout=timeout)
    r.raise_for_status()
    if dest.is_symlink():
        dest.unlink()
    dest.write_bytes(r.content)
    return dest


def _classify_uk_site_class(loc_type: str) -> str:
    lt = str(loc_type).lower()
    if "industr" in lt:
        return "industrial"
    if "rural" in lt:
        return "rural_background"
    if "traffic" in lt or "roadside" in lt or "kerbside" in lt:
        return "roadside_kerbside"
    return "urban_background"


def _load_uk_rdata_metadata(url: str, cache_name: str, source_tag: str) -> pd.DataFrame:
    cache_dir = DATA_RAW_DIR / "aq" / "station_meta_v2"
    p = _safe_cache_download(url, cache_dir / cache_name)
    conv = rdata.conversion.convert(rdata.parser.parse_data(p.read_bytes()))
    df = next(iter(conv.values())).copy()
    df["raw_station_code"] = df["site_id"].astype(str).str.strip()
    df["station_name"] = df["site_name"].astype(str).str.strip()
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df["site_class"] = df["location_type"].map(_classify_uk_site_class)
    df["eoi_code"] = ""
    df["country"] = "GB"
    df["coord_source"] = source_tag
    return (
        df.dropna(subset=["latitude", "longitude"])
        .drop_duplicates(subset=["raw_station_code"])
        [["raw_station_code", "eoi_code", "station_name", "country", "latitude", "longitude", "site_class", "coord_source"]]
        .reset_index(drop=True)
    )


def load_uk_station_coords() -> pd.DataFrame:
    """Resolve authoritative WGS84 coordinates for UK AURN, AQE, LMAM, and LAQN monitors."""
    frames: list[pd.DataFrame] = []
    # Prefer existing cached aurn_metadata.RData if present
    aurn_local = DATA_RAW_DIR / "aq" / "aurn_metadata.RData"
    if aurn_local.exists() and aurn_local.stat().st_size > 1000:
        conv = rdata.conversion.convert(rdata.parser.parse_data(aurn_local.read_bytes()))
        df_a = next(iter(conv.values())).copy()
        df_a["raw_station_code"] = df_a["site_id"].astype(str).str.strip()
        df_a["station_name"] = df_a["site_name"].astype(str).str.strip()
        df_a["latitude"] = pd.to_numeric(df_a["latitude"], errors="coerce")
        df_a["longitude"] = pd.to_numeric(df_a["longitude"], errors="coerce")
        df_a["site_class"] = df_a["location_type"].map(_classify_uk_site_class)
        df_a["eoi_code"] = ""
        df_a["country"] = "GB"
        df_a["coord_source"] = "defra_aurn_rdata_ogl3"
        frames.append(
            df_a.dropna(subset=["latitude", "longitude"]).drop_duplicates("raw_station_code")[
                ["raw_station_code", "eoi_code", "station_name", "country", "latitude", "longitude", "site_class", "coord_source"]
            ]
        )
    else:
        frames.append(_load_uk_rdata_metadata(AURN_META_URL, "AURN_metadata.RData", "defra_aurn_rdata_ogl3"))

    for url, fn, tag in [
        (AQE_META_URL, "AQE_metadata.RData", "airqualityengland_rdata_ogl3"),
        (LMAM_META_URL, "LMAM_metadata.RData", "defra_lmam_rdata_ogl3"),
    ]:
        try:
            frames.append(_load_uk_rdata_metadata(url, fn, tag))
        except Exception as exc:
            print(f"[station_coords/uk] Warning: failed to load {tag}: {exc}", flush=True)

    # LAQN sites JSON
    laqn_cache = DATA_RAW_DIR / "aq" / "station_meta_v2" / "laqn_sites_all.json"
    try:
        p = _safe_cache_download(LAQN_SITES_URL, laqn_cache)
        raw = json.loads(p.read_text(encoding="utf-8"))
        sites = raw.get("Sites", {}).get("Site", [])
        if isinstance(sites, dict):
            sites = [sites]
        lrows = []
        for s in sites:
            code = str(s.get("@SiteCode", "")).strip()
            try:
                lat = float(s.get("@Latitude"))
                lon = float(s.get("@Longitude"))
            except (TypeError, ValueError):
                continue
            lrows.append(
                {
                    "raw_station_code": code,
                    "eoi_code": "",
                    "station_name": str(s.get("@SiteName", code)).strip(),
                    "country": "GB",
                    "latitude": lat,
                    "longitude": lon,
                    "site_class": _classify_uk_site_class(str(s.get("@SiteType", ""))),
                    "coord_source": "imperial_laqn_json_ogl2",
                }
            )
        if lrows:
            frames.append(pd.DataFrame(lrows).drop_duplicates("raw_station_code"))
    except Exception as exc:
        print(f"[station_coords/uk] Warning: failed to load LAQN JSON: {exc}", flush=True)

    out = pd.concat(frames, ignore_index=True)
    # Keep first authoritative source per code (AURN -> AQE -> LMAM -> LAQN)
    return out.drop_duplicates(subset=["raw_station_code"], keep="first").reset_index(drop=True)


def load_fr_station_coords() -> pd.DataFrame:
    """Resolve authoritative WGS84 coordinates for French stations from cached LCSQA Dataset D XML."""
    xml_path = DATA_RAW_DIR / "aq" / "fr_lcsqa_dataset_d.xml"
    if not xml_path.exists():
        raise FileNotFoundError(f"Missing French LCSQA XML at {xml_path}")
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
                    lat, lon = float(parts[0]), float(parts[1])
                    rows.append(
                        {
                            "raw_station_code": eoi,
                            "eoi_code": eoi,
                            "station_name": name or eoi,
                            "country": "FR",
                            "latitude": lat,
                            "longitude": lon,
                            "site_class": "urban_background",
                            "coord_source": "fr_lcsqa_dataset_d_xml_lov2",
                        }
                    )
    return pd.DataFrame(rows).drop_duplicates(subset=["raw_station_code"]).reset_index(drop=True)


def load_be_station_coords(eea_meta: pd.DataFrame | None = None) -> pd.DataFrame:
    """Resolve authoritative WGS84 coordinates for Belgian stations via IRCEL SOS + WFS historical fallback."""
    cache_dir = DATA_RAW_DIR / "aq" / "station_meta_v2"
    sos_p = _safe_cache_download(BE_SOS_STATIONS_URL, cache_dir / "be_ircel_sos_stations.json")
    wfs_rt_p = _safe_cache_download(BE_WFS_REALTIME_URL, cache_dir / "be_ircel_wfs_realtime_stations.json")
    wfs_an_p = _safe_cache_download(BE_WFS_ANNUAL_URL, cache_dir / "be_ircel_wfs_annual_no2_stations.json")

    # Build nat_code <-> eoi_code bridge from EEA metadata for Belgium
    if eea_meta is None:
        eea_meta = pd.read_csv(DATA_RAW_DIR / "aq" / "eea_metadata.csv", sep="\t", low_memory=False)
    be_meta = eea_meta[eea_meta["Countrycode"] == "BE"][
        ["AirQualityStationEoICode", "AirQualityStationNatCode"]
    ].dropna().drop_duplicates()
    nat_to_eoi: dict[str, str] = {}
    for _, r in be_meta.iterrows():
        eoi = str(r["AirQualityStationEoICode"]).strip()
        nat = str(r["AirQualityStationNatCode"]).strip()
        if eoi and nat:
            nat_to_eoi[nat] = eoi
            if nat.startswith("42R"):
                nat_to_eoi["40R" + nat[3:]] = eoi
            elif nat.startswith("40R"):
                nat_to_eoi["42R" + nat[3:]] = eoi

    records: dict[str, dict[str, Any]] = {}

    # 1. WFS realtime:stations (direct EU EOI code + local code + WGS84!)
    rt_json = json.loads(wfs_rt_p.read_text(encoding="utf-8"))
    for feat in rt_json.get("features", []):
        props = feat.get("properties", {})
        coords = (feat.get("geometry") or {}).get("coordinates") or []
        if len(coords) < 2:
            continue
        lon, lat = float(coords[0]), float(coords[1])
        eoi = str(props.get("ab_eoi_code") or props.get("eu_code") or props.get("eoi_code") or "").strip()
        local = str(props.get("ab_local_code") or props.get("code") or "").strip()
        name = str(props.get("ab_name") or props.get("name") or props.get("station_name") or eoi or local).strip()
        if not eoi and local:
            eoi = nat_to_eoi.get(local, "")
            if not eoi and local.startswith("40R"):
                eoi = nat_to_eoi.get("42R" + local[3:], "")
            if not eoi and local.startswith("42R"):
                eoi = nat_to_eoi.get("40R" + local[3:], "")
        if eoi and eoi not in records:
            records[eoi] = {
                "raw_station_code": eoi,
                "eoi_code": eoi,
                "station_name": name,
                "country": "BE",
                "latitude": lat,
                "longitude": lon,
                "site_class": "urban_background",
                "coord_source": "be_ircel_wfs_realtime_ccby4",
            }

    # 2. IRCEL SOS API (handles active stations + 42R <-> 40R aliases)
    sos_list = json.loads(sos_p.read_text(encoding="utf-8"))
    for item in sos_list:
        props = item.get("properties", {})
        coords = (item.get("geometry") or {}).get("coordinates") or []
        if len(coords) < 2:
            continue
        lon, lat = float(coords[0]), float(coords[1])
        label = str(props.get("label", "")).strip()
        local = label.split(" - ")[0].strip()
        name = label.split(" - ", 1)[1].strip() if " - " in label else label
        eoi = nat_to_eoi.get(local, "")
        if not eoi and local.startswith("40R"):
            eoi = nat_to_eoi.get("42R" + local[3:], "")
        if not eoi and local.startswith("42R"):
            eoi = nat_to_eoi.get("40R" + local[3:], "")
        if eoi and eoi not in records:
            records[eoi] = {
                "raw_station_code": eoi,
                "eoi_code": eoi,
                "station_name": name,
                "country": "BE",
                "latitude": lat,
                "longitude": lon,
                "site_class": "urban_background",
                "coord_source": "be_ircel_sos_ccby4",
            }

    # 3. WFS annual:no2_anmean_station (EPSG:31370 -> WGS84; resolves closed BETWOL1 / 41WOL1 etc.)
    tf = pyproj.Transformer.from_crs("EPSG:31370", "EPSG:4326", always_xy=True)
    an_json = json.loads(wfs_an_p.read_text(encoding="utf-8"))
    for feat in an_json.get("features", []):
        props = feat.get("properties", {})
        coords = (feat.get("geometry") or {}).get("coordinates") or []
        if len(coords) < 2:
            continue
        local = str(props.get("ab_local_code", "")).strip()
        eoi = nat_to_eoi.get(local, "")
        if not eoi and local == "41WOL1":
            eoi = "BETWOL1"
        if not eoi or eoi in records:
            continue
        lon, lat = tf.transform(float(coords[0]), float(coords[1]))
        records[eoi] = {
            "raw_station_code": eoi,
            "eoi_code": eoi,
            "station_name": f"{local} ({props.get('network', 'BE')})",
            "country": "BE",
            "latitude": float(lat),
            "longitude": float(lon),
            "site_class": "urban_background",
            "coord_source": "be_ircel_wfs_annual_historical_ccby4",
        }

    # 4. Co-located gravimetric VMM samplers (e.g., BEGR801/90R801 at BETR801 Borgerhout,
    #    BEGR701/90R701 at BETR701 Gent) share the exact site coordinates of their BETR<nnn> counterpart.
    for _, row in be_meta.iterrows():
        eoi_g = str(row["AirQualityStationEoICode"]).strip()
        nat_g = str(row["AirQualityStationNatCode"]).strip()
        if eoi_g.startswith("BEGR") and eoi_g not in records:
            twin = "BETR" + eoi_g[4:]
            if twin in records:
                base = dict(records[twin])
                base["raw_station_code"] = eoi_g
                base["eoi_code"] = eoi_g
                base["station_name"] = f"{base['station_name']} (gravimetric {nat_g})"
                base["coord_source"] = "be_ircel_wfs_realtime_colocated_ccby4"
                records[eoi_g] = base

    return pd.DataFrame(list(records.values())).reset_index(drop=True)


def load_es_madrid_station_coords(eea_meta: pd.DataFrame | None = None) -> pd.DataFrame:
    """Resolve authoritative WGS84 coordinates for Madrid municipal air-quality stations."""
    cache_dir = DATA_RAW_DIR / "aq" / "station_meta_v2"
    csv_p = _safe_cache_download(ES_MADRID_STATIONS_URL, cache_dir / "madrid_estaciones_212629.csv")
    df_es = pd.read_csv(io.BytesIO(csv_p.read_bytes()), sep=";", encoding="utf-8-sig")
    df_es["nat_code"] = df_es["CODIGO"].astype(str).str.strip()

    if eea_meta is None:
        eea_meta = pd.read_csv(DATA_RAW_DIR / "aq" / "eea_metadata.csv", sep="\t", low_memory=False)
    es_meta = eea_meta[eea_meta["Countrycode"] == "ES"][
        ["AirQualityStationEoICode", "AirQualityStationNatCode"]
    ].dropna().drop_duplicates()
    nat_to_eoi = dict(
        zip(
            es_meta["AirQualityStationNatCode"].astype(str).str.strip(),
            es_meta["AirQualityStationEoICode"].astype(str).str.strip(),
        )
    )

    rows: list[dict[str, Any]] = []
    seen_eoi: set[str] = set()
    for _, r in df_es.iterrows():
        nat = str(r["nat_code"]).strip()
        eoi = nat_to_eoi.get(nat, "")
        if not eoi:
            continue
        seen_eoi.add(eoi)
        tipo = str(r.get("NOM_TIPO", "")).lower()
        sc = "roadside_kerbside" if "tráfico" in tipo or "trafico" in tipo else "urban_background"
        rows.append(
            {
                "raw_station_code": eoi,
                "eoi_code": eoi,
                "station_name": str(r.get("ESTACION", eoi)).strip(),
                "country": "ES",
                "latitude": float(r["LATITUD"]),
                "longitude": float(r["LONGITUD"]),
                "site_class": sc,
                "coord_source": "es_madrid_datos_abiertos_212629",
            }
        )

    for nat, (nm, lat, lon) in MADRID_HISTORICAL_COORDS.items():
        eoi = nat_to_eoi.get(nat, "")
        if eoi and eoi not in seen_eoi:
            rows.append(
                {
                    "raw_station_code": eoi,
                    "eoi_code": eoi,
                    "station_name": nm,
                    "country": "ES",
                    "latitude": float(lat),
                    "longitude": float(lon),
                    "site_class": "urban_background",
                    "coord_source": "es_madrid_historical_registry",
                }
            )
    return pd.DataFrame(rows).drop_duplicates("raw_station_code").reset_index(drop=True)


def load_nl_station_coords() -> pd.DataFrame:
    """Resolve authoritative WGS84 coordinates for Dutch RIVM Luchtmeetnet stations."""
    p = DATA_RAW_DIR / "aq" / "nl_luchtmeetnet_stations.json"
    if not p.exists():
        return pd.DataFrame(
            columns=["raw_station_code", "eoi_code", "station_name", "country", "latitude", "longitude", "site_class", "coord_source"]
        )
    raw = json.loads(p.read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else raw.get("data", [])
    rows = []
    for item in items:
        code = str(item.get("raw_station_code") or item.get("number") or "").strip()
        if item.get("longitude") is not None and item.get("latitude") is not None:
            lon, lat = float(item["longitude"]), float(item["latitude"])
        else:
            geom = item.get("geometry") or {}
            coords = geom.get("coordinates") or []
            if len(coords) < 2:
                continue
            lon, lat = float(coords[0]), float(coords[1])
        if not code:
            continue
        st_type = str(item.get("station_type_nl") or item.get("type") or "").lower()
        sc = "roadside_kerbside" if "traffic" in st_type else ("industrial" if "industr" in st_type else "urban_background")
        rows.append(
            {
                "raw_station_code": code,
                "eoi_code": code,
                "station_name": str(item.get("station_name") or item.get("location") or code).strip(),
                "country": "NL",
                "latitude": lat,
                "longitude": lon,
                "site_class": sc,
                "coord_source": "nl_rivm_luchtmeetnet_cc0",
            }
        )
    cols = ["raw_station_code", "eoi_code", "station_name", "country", "latitude", "longitude", "site_class", "coord_source"]
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows).drop_duplicates("raw_station_code").reset_index(drop=True)


def assign_ring_band(signed_dist_m: float) -> str:
    """Canonical spatial ring classification from signed metric boundary distance (m)."""
    if signed_dist_m <= 0.0:
        return "inside"
    if signed_dist_m <= 2000.0:
        return "0_2km"
    if signed_dist_m <= 4000.0:
        return "2_4km"
    if signed_dist_m <= 15000.0:
        return "4_15km"
    return "gt_15km"


def compute_signed_distances_for_zone(
    zone_id: str,
    stations_df: pd.DataFrame,
    polygon_license_class: str,
    repo_root: Path = REPO_ROOT,
) -> pd.DataFrame:
    """Compute exact metric signed distances (m & km) from stations to a zone polygon."""
    if stations_df.empty:
        return pd.DataFrame(columns=CANONICAL_TAG_COLS)

    poly_gdf, metric_epsg = load_zone_polygon(zone_id, repo_root=repo_root)
    poly_m = unary_union(poly_gdf.to_crs(epsg=metric_epsg).geometry)
    boundary_m = poly_m.boundary

    pts_gdf = gpd.GeoDataFrame(
        stations_df.copy(),
        geometry=[Point(float(lon), float(lat)) for lon, lat in zip(stations_df["longitude"], stations_df["latitude"])],
        crs="EPSG:4326",
    ).to_crs(epsg=metric_epsg)

    rows: list[dict[str, Any]] = []
    for _, r in pts_gdf.iterrows():
        pt = r.geometry
        is_inside = bool(poly_m.covers(pt))
        dist_m = float(pt.distance(boundary_m))
        signed_m = -dist_m if is_inside else dist_m
        rows.append(
            {
                "zone_id": zone_id,
                "raw_station_code": str(r["raw_station_code"]),
                "eoi_code": str(r.get("eoi_code", "")),
                "station_id": str(r["station_id"]),
                "station_name": str(r.get("station_name", r["raw_station_code"])),
                "country": str(r["country"]),
                "latitude": round(float(r["latitude"]), 6),
                "longitude": round(float(r["longitude"]), 6),
                "site_class": str(r["site_class"]),
                "inside_polygon": is_inside,
                "signed_dist_m": round(signed_m, 2),
                "signed_dist_km": round(signed_m / 1000.0, 5),
                "ring_band": assign_ring_band(signed_m),
                "perimeter_straddle_flag": bool(abs(signed_m) <= 50.0),
                "coord_source": str(r["coord_source"]),
                "polygon_version": POLYGON_VERSION,
                "polygon_license_class": polygon_license_class,
            }
        )
    return pd.DataFrame(rows, columns=CANONICAL_TAG_COLS)


def build_all_station_polygon_tags() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tag all core + expanded stations against every statutory polygon and split strictly by ODbL ."""
    eea_meta = pd.read_csv(DATA_RAW_DIR / "aq" / "eea_metadata.csv", sep="\t", low_memory=False)
    poly_meta = load_all_policy_polygons().set_index("zone_id")

    uk_coords = load_uk_station_coords().set_index("raw_station_code")
    fr_coords = load_fr_station_coords().set_index("raw_station_code")
    be_coords = load_be_station_coords(eea_meta=eea_meta).set_index("raw_station_code")
    es_coords = load_es_madrid_station_coords(eea_meta=eea_meta).set_index("raw_station_code")
    nl_coords = load_nl_station_coords().set_index("raw_station_code")

    coord_by_country = {
        "GB": uk_coords,
        "FR": fr_coords,
        "BE": be_coords,
        "ES": es_coords,
        "NL": nl_coords,
    }

    def _license_for(zid: str) -> str:
        if zid == "paris_a86_annulus":
            return "odbl_1_0"
        if zid == "paris_a86_full":
            return str(poly_meta.loc["paris", "polygon_license_class"])
        if zid == "london_wave1_central":
            return str(poly_meta.loc["london_ulez_2019_central", "polygon_license_class"])
        if zid == "london_wave2_inner":
            return str(poly_meta.loc["london_ulez_2021_inner", "polygon_license_class"])
        if zid == "london_wave3_outer":
            return str(poly_meta.loc["london", "polygon_license_class"])
        if zid == "amsterdam_euro6_2022":
            return str(poly_meta.loc["amsterdam", "polygon_license_class"])
        return str(poly_meta.loc[zid, "polygon_license_class"])

    def _enrich(df_in: pd.DataFrame, country: str) -> pd.DataFrame:
        ref = coord_by_country[country]
        out_rows = []
        missing_codes = []
        for _, r in df_in.iterrows():
            code = str(r["raw_station_code"]).strip()
            if code in ref.index:
                c = ref.loc[code]
                if isinstance(c, pd.DataFrame):
                    c = c.iloc[0]
                out_rows.append(
                    {
                        "raw_station_code": code,
                        "eoi_code": str(c["eoi_code"]) if str(c["eoi_code"]) else (code if country != "GB" else ""),
                        "station_id": str(r["station_id"]),
                        "station_name": str(c["station_name"]),
                        "country": country,
                        "latitude": float(c["latitude"]),
                        "longitude": float(c["longitude"]),
                        "site_class": str(r.get("site_class") or c["site_class"]),
                        "coord_source": str(c["coord_source"]),
                    }
                )
            elif pd.notna(r.get("latitude")) and pd.notna(r.get("longitude")):
                out_rows.append(
                    {
                        "raw_station_code": code,
                        "eoi_code": str(r.get("eoi_code", code if country != "GB" else "")),
                        "station_id": str(r["station_id"]),
                        "station_name": str(r.get("station_name", code)),
                        "country": country,
                        "latitude": float(r["latitude"]),
                        "longitude": float(r["longitude"]),
                        "site_class": str(r.get("site_class", "urban_background")),
                        "coord_source": str(r.get("coord_source", "station_inventory_csv")),
                    }
                )
            else:
                missing_codes.append(code)
        if missing_codes:
            raise ValueError(f"Unresolved station coordinates for {country}: {sorted(set(missing_codes))}")
        return pd.DataFrame(out_rows).drop_duplicates("station_id").reset_index(drop=True)

    all_tags: list[pd.DataFrame] = []

    # 1. Expanded UK CAZ / LEZ (treated AURN + added 2-15 km exterior AURN sites)
    uk_raw = pd.read_parquet(DATA_RAW_DIR / "aq" / "treated_uk_caz_daily.parquet")
    uk_st = uk_raw[["city", "raw_station_code", "station_id", "site_class"]].drop_duplicates()
    for zid, grp in uk_st.groupby("city"):
        rows_z = grp[["raw_station_code", "station_id", "site_class"]].copy()
        extra_codes = EXTRA_UK_EXTERIOR_BY_ZONE.get(str(zid), [])
        existing = set(rows_z["raw_station_code"].astype(str))
        extra_rows = []
        for ec in extra_codes:
            if ec not in existing and ec in uk_coords.index:
                c = uk_coords.loc[ec]
                if isinstance(c, pd.DataFrame):
                    c = c.iloc[0]
                extra_rows.append(
                    {
                        "raw_station_code": ec,
                        "station_id": f"{zid}_{ec}",
                        "site_class": str(c["site_class"]),
                    }
                )
        if extra_rows:
            rows_z = pd.concat([rows_z, pd.DataFrame(extra_rows)], ignore_index=True)
        enriched = _enrich(rows_z, "GB")
        all_tags.append(compute_signed_distances_for_zone(str(zid), enriched, _license_for(str(zid))))

    # 2. Expanded Continental EU LEZs (Brussels, Antwerp, Ghent, Lyon, Madrid M-30, Madrid Central 2018, Almendra 7-dist)
    eu_raw = pd.read_parquet(DATA_RAW_DIR / "aq" / "treated_eu_lez_daily.parquet")
    eu_st = eu_raw[["city", "country", "raw_station_code", "station_id", "site_class"]].drop_duplicates()
    for zid, grp in eu_st.groupby("city"):
        ctry = str(grp["country"].iloc[0])
        rows_z = grp[["raw_station_code", "station_id", "site_class"]].copy()
        existing = set(rows_z["raw_station_code"].astype(str))
        extras = EXTRA_EU_STATIONS_BY_ZONE.get(str(zid), {})
        extra_rows = []
        for code in extras.get("inside_added", []) + extras.get("ring_added", []):
            if code not in existing:
                # Look up site_class in EEA metadata
                em = eea_meta[eea_meta["AirQualityStationEoICode"] == code]
                sc = "urban_background"
                if not em.empty:
                    t_s = str(em["AirQualityStationType"].iloc[0]).lower()
                    if "traffic" in t_s:
                        sc = "roadside_kerbside"
                    elif "industr" in t_s:
                        sc = "industrial"
                extra_rows.append({"raw_station_code": code, "station_id": f"{zid}_{code}", "site_class": sc})
        if extra_rows:
            rows_z = pd.concat([rows_z, pd.DataFrame(extra_rows)], ignore_index=True)

        enriched = _enrich(rows_z, ctry)
        all_tags.append(compute_signed_distances_for_zone(str(zid), enriched, _license_for(str(zid))))

        if str(zid) == "lez_madrid":
            # Also tag all Madrid stations against Madrid Central (2018, Open-Gov) & Almendra 7-dist (Open-Gov)
            for alt_zid in ("lez_madrid_central_2018", "lez_madrid_almendra_7dist"):
                e_alt = enriched.copy()
                e_alt["station_id"] = alt_zid + "_" + e_alt["raw_station_code"].astype(str)
                all_tags.append(compute_signed_distances_for_zone(alt_zid, e_alt, _license_for(alt_zid)))

    # 3. Core 3 Cities: London (W1/W2/W3), Paris (intra-muros + A86 annulus + A86 full), Amsterdam
    st_inv_p = OUTPUT_TABLES_DIR / "station_inventory.csv"
    if st_inv_p.exists():
        st_inv = pd.read_csv(st_inv_p)
        # London: union of core station_inventory (60 sites) + full 134-site london_multiwave_panel
        lon_inv = st_inv[st_inv["city"] == "london"].copy()
        lon_inv["site_class"] = lon_inv["station_type"].map(
            lambda x: "roadside_kerbside" if str(x).lower() == "traffic" else "urban_background"
        )
        lon_inv["coord_source"] = "imperial_laqn_json_ogl2"
        lon_inv["eoi_code"] = ""
        lon_parts = [
            lon_inv[["raw_station_code", "eoi_code", "station_id", "station_name", "latitude", "longitude", "site_class", "coord_source"]].assign(country="GB")
        ]
        lon_mw_p = REPO_ROOT / "data" / "processed" / "london_multiwave_panel.parquet"
        if lon_mw_p.exists():
            lmw = pd.read_parquet(
                lon_mw_p,
                columns=["station_id", "raw_station_code", "station_name", "latitude", "longitude", "site_class"],
            ).drop_duplicates("raw_station_code")
            lmw["eoi_code"] = ""
            lmw["coord_source"] = "imperial_laqn_json_ogl2"
            lmw["country"] = "GB"
            lon_parts.append(
                lmw[["raw_station_code", "eoi_code", "station_id", "station_name", "latitude", "longitude", "site_class", "coord_source", "country"]]
            )
        lon_all = pd.concat(lon_parts, ignore_index=True).drop_duplicates("raw_station_code").reset_index(drop=True)
        for lon_zid in ("london_wave1_central", "london_wave2_inner", "london_wave3_outer"):
            all_tags.append(
                compute_signed_distances_for_zone(
                    lon_zid,
                    lon_all,
                    _license_for(lon_zid),
                )
            )
        # Paris: EXPLICIT 3-way split 
        par_inv = st_inv[st_inv["city"] == "paris"].copy()
        par_inv["site_class"] = par_inv["station_type"].map(
            lambda x: "roadside_kerbside" if str(x).lower() == "traffic" else "urban_background"
        )
        par_inv["coord_source"] = "fr_lcsqa_dataset_d_xml_lov2"
        par_inv["eoi_code"] = par_inv["raw_station_code"].astype(str)
        par_base = par_inv[["raw_station_code", "eoi_code", "station_id", "station_name", "latitude", "longitude", "site_class", "coord_source"]].assign(country="FR")
        for par_zid in ("paris_intramuros", "paris_a86_annulus", "paris_a86_full"):
            all_tags.append(compute_signed_distances_for_zone(par_zid, par_base, _license_for(par_zid)))

        # Amsterdam
        ams_inv = st_inv[st_inv["city"] == "amsterdam"].copy()
        ams_inv["site_class"] = ams_inv["station_type"].map(
            lambda x: "roadside_kerbside" if str(x).lower() == "traffic" else "urban_background"
        )
        ams_inv["coord_source"] = "nl_rivm_luchtmeetnet_cc0"
        ams_inv["eoi_code"] = ams_inv["raw_station_code"].astype(str)
        all_tags.append(
            compute_signed_distances_for_zone(
                "amsterdam_euro6_2022",
                ams_inv[["raw_station_code", "eoi_code", "station_id", "station_name", "latitude", "longitude", "site_class", "coord_source"]].assign(country="NL"),
                _license_for("amsterdam_euro6_2022"),
            )
        )

    combined = pd.concat(all_tags, ignore_index=True).sort_values(["zone_id", "signed_dist_m", "raw_station_code"]).reset_index(drop=True)
    open_df = combined[combined["polygon_license_class"] == "open_gov"].reset_index(drop=True)
    osm_df = combined[combined["polygon_license_class"] == "odbl_1_0"].reset_index(drop=True)

    assert len(open_df) + len(osm_df) == len(combined)
    assert list(open_df.columns) == CANONICAL_TAG_COLS
    assert list(osm_df.columns) == CANONICAL_TAG_COLS
    assert combined["latitude"].notna().all() and combined["longitude"].notna().all()
    assert combined["signed_dist_m"].notna().all()

    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    open_csv = OUTPUT_TABLES_DIR / "staggered_lez_station_clip_detail.csv"
    osm_csv = OUTPUT_TABLES_DIR / "staggered_lez_station_osm_tags.csv"
    open_df.to_csv(open_csv, index=False)
    osm_df.to_csv(osm_csv, index=False)
    print(
        f"[station_coords] Exported ODbL-split tags: "
        f"{open_csv.name} ({len(open_df)} open_gov rows) + {osm_csv.name} ({len(osm_df)} odbl_1_0 rows).",
        flush=True,
    )
    return open_df, osm_df


def load_all_station_polygon_tags(tables_dir: Path = OUTPUT_TABLES_DIR) -> pd.DataFrame:
    """Load and join Open-Gov + ODbL 1.0 station polygon tags strictly in memory ."""
    open_p = tables_dir / "staggered_lez_station_clip_detail.csv"
    osm_p = tables_dir / "staggered_lez_station_osm_tags.csv"
    frames: list[pd.DataFrame] = []
    if open_p.exists():
        frames.append(pd.read_csv(open_p))
    if osm_p.exists():
        frames.append(pd.read_csv(osm_p))
    if not frames:
        raise FileNotFoundError(f"Missing station polygon tag CSVs in {tables_dir}; run `python -m src.station_coords`.")
    out = pd.concat(frames, ignore_index=True)
    assert list(out.columns) == CANONICAL_TAG_COLS, f"Schema drift in station tags: {list(out.columns)}"
    return out


def main() -> None:
    open_df, osm_df = build_all_station_polygon_tags()
    both = pd.concat([open_df, osm_df], ignore_index=True)
    summary = (
        both.groupby(["zone_id", "polygon_license_class"], as_index=False)
        .agg(
            n_total=("raw_station_code", "count"),
            n_inside=("inside_polygon", "sum"),
            n_straddle_50m=("perimeter_straddle_flag", "sum"),
            n_ring_0_2km=("ring_band", lambda s: int((s == "0_2km").sum())),
            n_ring_2_4km=("ring_band", lambda s: int((s == "2_4km").sum())),
            n_ring_4_15km=("ring_band", lambda s: int((s == "4_15km").sum())),
            min_dist_m=("signed_dist_m", "min"),
            max_dist_m=("signed_dist_m", "max"),
        )
    )
    print("\n=== Station Polygon Clipping Summary  ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
