"""Download, validate, and license-split official European LEZ/CAZ/ZEZ boundary polygons (Replication / ).

Implements (ODbL §4.4 Collective Database Split) across all 3 core cities +
14 expanded staggered zones + Paris intra-muros + London Waves 1–2 + Madrid 7-district sensitivity:
  - Open-Gov polygons (`outputs/tables/policy_polygons_summary.csv`, `polygon_license_class='open_gov'`):
      * London (2023 London-wide, 2021 Inner, 2019 Central; GLA/TfL OGL v2.0)
      * Paris intra-muros (Ville de Paris ZFE, Licence Ouverte v2.0)
      * Amsterdam (unified A10+S100 Milieuzone/ZEZ-F, CC0 1.0)
      * Bath & Bristol CAZ (WECA Open Data GeoJSON, OGL v3.0)
      * Birmingham CAZ (BCC ArcGIS Open Data, OGL v3.0)
      * Bradford CAZ (Bradford Council ArcGIS Open Data, OGL v3.0)
      * Portsmouth CAZ (Cleaner Air Portsmouth / Portsmouth City Council polygon API, OGL v3.0)
      * Lyon ZFE-m (National BNZFE `200046977-ZFE-001`, Licence Ouverte v2.0)
      * Brussels LEZ (Brussels Mobility WFS, CC0 1.0)
      * Antwerp LEZ (Stad Antwerpen ArcGIS, Flemish Open Data)
      * Ghent LEZ (Stad Gent Open Data, Flemish Open Data)
      * Madrid Central 2018 ZBEDEP (`ZBEDEP_Distrito_Centro_Limite.shp`, Madrid Open Data CC-BY 4.0)
      * Madrid Almendra Central 7-District sensitivity (`Distritos.zip` COD_DIS 1..7, Madrid Open Data)
  - ODbL 1.0 OSM-extracted polygons (`outputs/tables/policy_polygons_osm_odbl.csv`, `polygon_license_class='odbl_1_0'`):
      * Paris Grand Paris A86 (`rel 9979634`, Geofabrik Ile-de-France PBF)
      * Sheffield CAZ (`rel 16389126`, Geofabrik South Yorkshire PBF)
      * Glasgow LEZ (`rel 17878889`, Geofabrik Scotland PBF)
      * Tyneside / Newcastle-Gateshead CAZ (`way 1338896773`, Geofabrik Tyne & Wear PBF)
      * Madrid ZBE M-30 ring loop (`rel 5518772`, Geofabrik Madrid PBF)

Clean GeoJSON geometries are saved under `data/raw/lez/<zone_id>/<zone_id>_lez_clean.geojson`
(gitignored) with safe symlink-unlinking so shared read-only raw caches are never mutated in place.
The two license-separated metadata CSVs share an identical schema and are joined strictly in
memory via `load_all_policy_polygons()`.

Usage:
    .venv/bin/python -m src.fetch_policies
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import zipfile
import os
from pathlib import Path
from typing import Any

import geopandas as gpd
import osmium
import pandas as pd
import requests
import yaml
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize, unary_union
from shapely.validation import make_valid

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = REPO_ROOT / "data" / "raw"
OUTPUT_TABLES_DIR = REPO_ROOT / "outputs" / "tables"

POLYGON_VERSION = "v2.0_2026-12-28"
HDR = {"User-Agent": "AvernsysLabsResearch/2.0 (academic-lez-study)"}

URLS: dict[str, str] = {
    "london_geojson": (
        "https://data.london.gov.uk/download/vd455/"
        "0cab9a8b-ca8a-47b0-aaf8-0e77a9041a19/LondonWideUltraLowEmissionZone.geojson"
    ),
    "paris_ville_geojson": (
        "https://opendata.paris.fr/api/explore/v2.1/catalog/datasets/"
        "zone-a-faibles-emissions/exports/geojson"
    ),
    "paris_bnzfe_geojson": (
        "https://static.data.gouv.fr/resources/"
        "base-nationale-consolidee-des-zones-a-faibles-emissions/"
        "673a16bf-49ec-4645-9da2-cf975d0aa0ea/20261217-153005/aires.geojson"
    ),
    "amsterdam_vracht_geojson": (
        "https://api.data.amsterdam.nl/v1/milieuzones2025/vracht_en_bestelauto?_format=geojson"
    ),
    "amsterdam_personen_geojson": (
        "https://api.data.amsterdam.nl/v1/milieuzones2025/personenauto?_format=geojson"
    ),
    "amsterdam_ndw_xml_gz": "https://opendata.ndw.nu/emissiezones.xml.gz",
    "weca_caz_geojson": (
        "https://opendata.westofengland-ca.gov.uk/api/explore/v2.1/catalog/datasets/weca_caz/exports/geojson"
    ),
    "birmingham_caz_geojson": (
        "https://services8.arcgis.com/pyZO1twqdVI0YIld/arcgis/rest/services/"
        "Clean_Air_Zone/FeatureServer/0/query?where=1=1&outSR=4326&f=geojson"
    ),
    "bradford_caz_geojson": (
        "https://gis.bradford.gov.uk/server/rest/services/Open_Data/"
        "Clean_Air_Zone_Boundary/MapServer/0/query?where=1=1&outSR=4326&f=geojson"
    ),
    "portsmouth_caz_wpgmza": "https://cleanerairportsmouth.co.uk/wp-json/wpgmza/v1/polygons",
    "brussels_lez_wfs": (
        "https://data.mobility.brussels/geoserver/ows?service=WFS&version=2.0.0"
        "&request=GetFeature&typeName=bm_network:lez_zone&outputFormat=application/json&srsName=EPSG:4326"
    ),
    "antwerp_lez_geojson": (
        "https://geodata.antwerpen.be/arcgissql/rest/services/P_Portal/portal_publiek4/"
        "MapServer/283/query?where=1=1&outSR=4326&f=geojson"
    ),
    "ghent_lez_geojson": (
        "https://data.stad.gent/api/explore/v2.1/catalog/datasets/lage-emissie-zone-gent/exports/geojson"
    ),
    "madrid_central_zip": (
        "https://geoportal.madrid.es/fsdescargas/IDEAM_WBGEOPORTAL/MOVILIDAD/ZBEDEP/ZBEDEP_Distrito_Centro.zip"
    ),
    "madrid_distritos_zip": (
        "https://geoportal.madrid.es/fsdescargas/IDEAM_WBGEOPORTAL/LIMITES_ADMINISTRATIVOS/Distritos/Distritos.zip"
    ),
    "geofabrik_south_yorkshire": (
        "https://download.geofabrik.de/europe/united-kingdom/england/south-yorkshire-latest.osm.pbf"
    ),
    "geofabrik_scotland": (
        "https://download.geofabrik.de/europe/united-kingdom/scotland-latest.osm.pbf"
    ),
    "geofabrik_tyne_and_wear": (
        "https://download.geofabrik.de/europe/united-kingdom/england/tyne-and-wear-latest.osm.pbf"
    ),
    "geofabrik_madrid": "https://download.geofabrik.de/europe/spain/madrid-latest.osm.pbf",
}

ZONE_METRIC_EPSG: dict[str, int] = {
    "london": 27700,
    "london_ulez_2019_central": 27700,
    "london_ulez_2021_inner": 27700,
    "london_wave1_central": 27700,
    "london_wave2_inner": 27700,
    "london_wave3_outer": 27700,
    "caz_bath": 27700,
    "caz_bristol": 27700,
    "caz_birmingham": 27700,
    "caz_bradford": 27700,
    "caz_portsmouth": 27700,
    "caz_tyneside": 27700,
    "caz_sheffield": 27700,
    "lez_glasgow": 27700,
    "paris": 2154,
    "paris_a86_full": 2154,
    "paris_a86_annulus": 2154,
    "paris_intramuros": 2154,
    "lez_lyon": 2154,
    "amsterdam": 28992,
    "amsterdam_euro6_2022": 28992,
    "lez_brussels": 31370,
    "lez_antwerp": 31370,
    "lez_ghent": 31370,
    "lez_madrid": 25830,
    "lez_madrid_central_2018": 25830,
    "lez_madrid_almendra_7dist": 25830,
}

# Mapping from logical zone_id to clean GeoJSON relative path (under data/raw/lez/)
ZONE_CLEAN_RELPATH: dict[str, str] = {
    "london": "data/raw/lez/london/london_lez_clean.geojson",
    "london_wave3_outer": "data/raw/lez/london/london_lez_clean.geojson",
    "london_ulez_2019_central": "data/raw/lez/london/london_ulez_2019_central_clean.geojson",
    "london_wave1_central": "data/raw/lez/london/london_ulez_2019_central_clean.geojson",
    "london_ulez_2021_inner": "data/raw/lez/london/london_ulez_2021_inner_clean.geojson",
    "london_wave2_inner": "data/raw/lez/london/london_ulez_2021_inner_clean.geojson",
    "paris": "data/raw/lez/paris/paris_lez_clean.geojson",
    "paris_a86_full": "data/raw/lez/paris/paris_lez_clean.geojson",
    "paris_intramuros": "data/raw/lez/paris_intramuros/paris_intramuros_lez_clean.geojson",
    "amsterdam": "data/raw/lez/amsterdam/amsterdam_lez_clean.geojson",
    "amsterdam_euro6_2022": "data/raw/lez/amsterdam/amsterdam_lez_clean.geojson",
    "caz_bath": "data/raw/lez/caz_bath/caz_bath_lez_clean.geojson",
    "caz_bristol": "data/raw/lez/caz_bristol/caz_bristol_lez_clean.geojson",
    "caz_birmingham": "data/raw/lez/caz_birmingham/caz_birmingham_lez_clean.geojson",
    "caz_bradford": "data/raw/lez/caz_bradford/caz_bradford_lez_clean.geojson",
    "caz_portsmouth": "data/raw/lez/caz_portsmouth/caz_portsmouth_lez_clean.geojson",
    "caz_tyneside": "data/raw/lez/caz_tyneside/caz_tyneside_lez_clean.geojson",
    "caz_sheffield": "data/raw/lez/caz_sheffield/caz_sheffield_lez_clean.geojson",
    "lez_glasgow": "data/raw/lez/lez_glasgow/lez_glasgow_lez_clean.geojson",
    "lez_lyon": "data/raw/lez/lez_lyon/lez_lyon_lez_clean.geojson",
    "lez_brussels": "data/raw/lez/lez_brussels/lez_brussels_lez_clean.geojson",
    "lez_antwerp": "data/raw/lez/lez_antwerp/lez_antwerp_lez_clean.geojson",
    "lez_ghent": "data/raw/lez/lez_ghent/lez_ghent_lez_clean.geojson",
    "lez_madrid": "data/raw/lez/lez_madrid/lez_madrid_lez_clean.geojson",
    "lez_madrid_central_2018": "data/raw/lez/lez_madrid_central_2018/lez_madrid_central_2018_lez_clean.geojson",
    "lez_madrid_almendra_7dist": "data/raw/lez/lez_madrid_almendra_7dist/lez_madrid_almendra_7dist_lez_clean.geojson",
}

_cache_env = os.environ.get("LEZ_V2_CACHE_DIR", "").strip()
SHARED_V2_CACHE_ROOT: Path | None = Path(_cache_env) if _cache_env else None


def _safe_write_bytes(dest: Path, content: bytes) -> None:
    """Write bytes without mutating symlink targets (hardlink/cache safety)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink():
        dest.unlink()
    dest.write_bytes(content)


def _download_file(url: str, dest: Path, timeout: int = 120) -> Path:
    """Download file if absent; checks shared read-only v2 cache first."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100:
        print(f"  [cached] {dest.name} ({dest.stat().st_size:,} bytes)", flush=True)
        return dest
    # Check optional shared read-only cache (via LEZ_V2_CACHE_DIR) before hitting network
    if SHARED_V2_CACHE_ROOT is not None:
        for sub in ("lez", "osm"):
            cand = SHARED_V2_CACHE_ROOT / sub / dest.name
            if cand.exists() and cand.stat().st_size > 100:
                print(f"  [shared-cache] {dest.name} <- {cand}", flush=True)
                dest.symlink_to(cand)
                return dest
    print(f"  [download] {url} -> {dest.name}", flush=True)
    r = requests.get(url, headers=HDR, timeout=timeout)
    r.raise_for_status()
    _safe_write_bytes(dest, r.content)
    print(f"  [saved] {dest.name} ({len(r.content):,} bytes)", flush=True)
    return dest


def _extract_osm_relation_polygon(
    pbf_path: Path,
    rel_id: int,
    metric_epsg: int,
    keep_largest_only: bool = False,
) -> gpd.GeoDataFrame:
    """Fast 2-pass OSM relation extraction via osmium + shapely.ops.polygonize."""
    needed_way_ids: set[int] = set()
    rel_name = ""
    for obj in (
        osmium.FileProcessor(str(pbf_path))
        .with_filter(osmium.filter.EntityFilter(osmium.osm.RELATION))
        .with_filter(osmium.filter.IdFilter([rel_id]))
    ):
        rel_name = obj.tags.get("name", f"rel_{rel_id}")
        for m in obj.members:
            if m.type == "w":
                needed_way_ids.add(int(m.ref))

    if not needed_way_ids:
        raise ValueError(f"OSM relation {rel_id} not found or has no way members in {pbf_path}")

    lines: list[LineString] = []
    for obj in (
        osmium.FileProcessor(str(pbf_path))
        .with_locations()
        .with_filter(osmium.filter.EntityFilter(osmium.osm.WAY))
        .with_filter(osmium.filter.IdFilter(needed_way_ids))
    ):
        pts = [(n.lon, n.lat) for n in obj.nodes if n.location.valid()]
        if len(pts) >= 2:
            lines.append(LineString(pts))

    polys = list(polygonize(unary_union(lines)))
    if not polys:
        polys = list(polygonize(lines))
    if not polys:
        raise ValueError(f"Could not polygonize OSM relation {rel_id} ({len(lines)} ways) in {pbf_path}")

    if keep_largest_only:
        areas = [
            float(gpd.GeoSeries([p], crs="EPSG:4326").to_crs(epsg=metric_epsg).area.iloc[0])
            for p in polys
        ]
        best_idx = int(max(range(len(areas)), key=lambda i: areas[i]))
        geom = make_valid(polys[best_idx])
    else:
        geom = make_valid(unary_union(polys))

    return gpd.GeoDataFrame(
        [{"osm_id": int(rel_id), "name": rel_name}],
        geometry=[geom],
        crs="EPSG:4326",
    )


def _extract_osm_closed_way_polygon(pbf_path: Path, way_id: int) -> gpd.GeoDataFrame:
    """Extract a single closed OSM way polygon (e.g., Tyneside CAZ way 1338896773)."""
    for obj in (
        osmium.FileProcessor(str(pbf_path))
        .with_locations()
        .with_filter(osmium.filter.EntityFilter(osmium.osm.WAY))
        .with_filter(osmium.filter.IdFilter([way_id]))
    ):
        pts = [(n.lon, n.lat) for n in obj.nodes if n.location.valid()]
        if len(pts) < 4:
            raise ValueError(f"OSM way {way_id} has < 4 valid nodes ({len(pts)})")
        if pts[0] != pts[-1]:
            pts.append(pts[0])
        geom = make_valid(Polygon(pts))
        return gpd.GeoDataFrame(
            [{"osm_id": int(way_id), "name": obj.tags.get("name", f"way_{way_id}")}],
            geometry=[geom],
            crs="EPSG:4326",
        )
    raise ValueError(f"OSM way {way_id} not found in {pbf_path}")


def _validate_and_save_clean(
    zone_id: str,
    city: str,
    country: str,
    gdf_raw: gpd.GeoDataFrame,
    metric_epsg: int,
    policy_name: str,
    announcement_date: str | None,
    effective_date: str | None,
    source_desc: str,
    license_str: str,
    polygon_license_class: str,
    out_clean_path: Path,
    statutory_area_km2: float | None = None,
    area_audit_note: str = "Within ±2% of statutory area",
) -> dict[str, Any]:
    """Ensure EPSG:4326 + valid Polygon/MultiPolygon geometry, compute metric area/perimeter + SHA-256."""
    assert polygon_license_class in ("open_gov", "odbl_1_0"), f"Invalid license class: {polygon_license_class}"

    gdf = gdf_raw.copy()
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    else:
        gdf = gdf.to_crs("EPSG:4326")

    was_valid_raw = bool(gdf.geometry.is_valid.all())
    repaired = [make_valid(g) for g in gdf.geometry if g is not None and not g.is_empty]
    unioned = unary_union(repaired)
    if not unioned.is_valid:
        unioned = make_valid(unioned)

    if unioned.geom_type == "GeometryCollection":
        polys = [g for g in unioned.geoms if g.geom_type in ("Polygon", "MultiPolygon")]
        unioned = unary_union(polys)

    n_polygons = 1 if unioned.geom_type == "Polygon" else len(list(unioned.geoms))

    clean_gdf = gpd.GeoDataFrame(
        [
            {
                "zone_id": zone_id,
                "city": city,
                "country": country,
                "policy": policy_name,
                "announcement_date": announcement_date or "",
                "effective_date": effective_date or "",
                "source": source_desc,
                "license": license_str,
                "polygon_license_class": polygon_license_class,
                "polygon_version": POLYGON_VERSION,
            }
        ],
        geometry=[unioned],
        crs="EPSG:4326",
    )
    out_clean_path.parent.mkdir(parents=True, exist_ok=True)
    if out_clean_path.is_symlink():
        out_clean_path.unlink()
    clean_gdf.to_file(out_clean_path, driver="GeoJSON")
    sha256_hex = hashlib.sha256(out_clean_path.read_bytes()).hexdigest()

    metric_geom = clean_gdf.to_crs(epsg=metric_epsg).geometry.iloc[0]
    area_km2 = float(metric_geom.area / 1e6)
    perim_km = float(metric_geom.length / 1000.0)
    minx, miny, maxx, maxy = clean_gdf.total_bounds
    c = unioned.centroid

    area_diff_pct = (
        round(100.0 * (area_km2 - statutory_area_km2) / statutory_area_km2, 2)
        if statutory_area_km2 and statutory_area_km2 > 0
        else float("nan")
    )

    return {
        "zone_id": zone_id,
        "city": city,
        "country": country,
        "policy": policy_name,
        "announcement_date": announcement_date or "",
        "effective_date": effective_date or "",
        "source": source_desc,
        "license": license_str,
        "polygon_license_class": polygon_license_class,
        "polygon_version": POLYGON_VERSION,
        "raw_crs": str(gdf_raw.crs),
        "clean_crs": "EPSG:4326",
        "metric_epsg": int(metric_epsg),
        "raw_geometry_valid": was_valid_raw,
        "clean_geometry_valid": bool(unioned.is_valid),
        "geom_type": unioned.geom_type,
        "n_polygons": int(n_polygons),
        "area_km2": round(area_km2, 3),
        "statutory_area_km2": round(float(statutory_area_km2), 3) if statutory_area_km2 is not None else float("nan"),
        "area_diff_pct": area_diff_pct,
        "area_audit_note": area_audit_note,
        "perimeter_km": round(perim_km, 3),
        "bbox_min_lon": round(float(minx), 5),
        "bbox_min_lat": round(float(miny), 5),
        "bbox_max_lon": round(float(maxx), 5),
        "bbox_max_lat": round(float(maxy), 5),
        "centroid_lat": round(float(c.y), 5),
        "centroid_lon": round(float(c.x), 5),
        "clean_geojson_relpath": str(out_clean_path.relative_to(REPO_ROOT)),
        "clean_geojson_sha256": sha256_hex,
    }


def load_all_policy_polygons(tables_dir: Path = OUTPUT_TABLES_DIR) -> pd.DataFrame:
    """Join Open-Gov and ODbL 1.0 policy polygon metadata strictly in memory ."""
    open_p = tables_dir / "policy_polygons_summary.csv"
    osm_p = tables_dir / "policy_polygons_osm_odbl.csv"
    frames: list[pd.DataFrame] = []
    if open_p.exists():
        frames.append(pd.read_csv(open_p))
    if osm_p.exists():
        frames.append(pd.read_csv(osm_p))
    if not frames:
        raise FileNotFoundError(f"No policy polygon summary tables found in {tables_dir}")
    out = pd.concat(frames, ignore_index=True)
    return out


def load_zone_polygon(zone_id: str, repo_root: Path = REPO_ROOT) -> tuple[gpd.GeoDataFrame, int]:
    """Load validated EPSG:4326 GeoDataFrame and national metric EPSG for any core or expanded zone."""
    if zone_id == "paris_a86_annulus":
        a86_gdf, epsg = load_zone_polygon("paris_a86_full", repo_root=repo_root)
        intra_gdf, _ = load_zone_polygon("paris_intramuros", repo_root=repo_root)
        ann = make_valid(unary_union(a86_gdf.geometry).difference(unary_union(intra_gdf.geometry)))
        return (
            gpd.GeoDataFrame([{"zone_id": "paris_a86_annulus"}], geometry=[ann], crs="EPSG:4326"),
            epsg,
        )

    rel = ZONE_CLEAN_RELPATH.get(zone_id)
    if rel is None:
        raise KeyError(f"Unknown zone_id {zone_id!r}; expected one of {sorted(ZONE_CLEAN_RELPATH)}")
    p = repo_root / rel
    if not p.exists():
        raise FileNotFoundError(f"Missing clean polygon for {zone_id} at {p}. Run `python -m src.fetch_policies`.")
    return gpd.read_file(p).to_crs("EPSG:4326"), ZONE_METRIC_EPSG[zone_id]


def _read_shapefile_from_zip(zip_path: Path, filename_contains: str) -> gpd.GeoDataFrame:
    with zipfile.ZipFile(zip_path) as zf, tempfile.TemporaryDirectory() as td:
        zf.extractall(td)
        matches = [p for p in Path(td).rglob("*.shp") if filename_contains.lower() in p.name.lower()]
        if not matches:
            raise FileNotFoundError(f"No shapefile matching {filename_contains!r} inside {zip_path}")
        return gpd.read_file(matches[0])


def main() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "config" / "cities.yaml").read_text())["cities"]
    open_rows: list[dict[str, Any]] = []
    osm_rows: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # PART 1: CORE 3 CITIES + SUB-ZONES
    # ------------------------------------------------------------------
    print("[v2/polygons] Processing Core 3 Cities (London Waves 1-3, Paris Intra-Muros & A86, Amsterdam)...", flush=True)

    # 1a. London 2023 London-wide ULEZ (Open-Gov OGL v2.0)
    lon_dir = DATA_RAW_DIR / "lez" / "london"
    lon_raw = _download_file(URLS["london_geojson"], lon_dir / "LondonWideUltraLowEmissionZone.geojson")
    open_rows.append(
        _validate_and_save_clean(
            zone_id="london",
            city="london",
            country="GB",
            gdf_raw=gpd.read_file(lon_raw),
            metric_epsg=27700,
            policy_name=cfg["london"]["lez_policy"],
            announcement_date=cfg["london"]["lez_announcement_date"],
            effective_date=cfg["london"]["lez_effective_date"],
            source_desc=URLS["london_geojson"],
            license_str=cfg["london"]["lez_license"],
            polygon_license_class="open_gov",
            out_clean_path=lon_dir / "london_lez_clean.geojson",
            statutory_area_km2=1594.7,
            area_audit_note="Exact GLA London-wide ULEZ boundary (OGL v2.0)",
        )
    )

    # 1b. London Wave 1 Central (2019) & Wave 2 Inner (2021) (cached GLA OGL v2.0)
    lon_w1_raw = lon_dir / "london_ulez_2019_central.geojson"
    lon_w1_p = lon_dir / "london_ulez_2019_central_clean.geojson"
    lon_w1_src = lon_w1_raw if lon_w1_raw.exists() else lon_w1_p
    if lon_w1_src.exists():
        open_rows.append(
            _validate_and_save_clean(
                zone_id="london_ulez_2019_central",
                city="london",
                country="GB",
                gdf_raw=gpd.read_file(lon_w1_src),
                metric_epsg=27700,
                policy_name="Central London ULEZ (Wave 1, Apr 2019)",
                announcement_date="2017-04-04",
                effective_date="2019-04-08",
                source_desc="GLA London Datastore CentralUltraLowEmissionZone.geojson",
                license_str="OGL v2.0 (Greater London Authority / TfL)",
                polygon_license_class="open_gov",
                out_clean_path=lon_w1_p,
                statutory_area_km2=21.0,
                area_audit_note="Exact GLA 2019 Central ULEZ boundary (~21 km2)",
            )
        )
    lon_w2_raw = lon_dir / "london_ulez_2021_inner.geojson"
    lon_w2_p = lon_dir / "london_ulez_2021_inner_clean.geojson"
    lon_w2_src = lon_w2_raw if lon_w2_raw.exists() else lon_w2_p
    if lon_w2_src.exists():
        open_rows.append(
            _validate_and_save_clean(
                zone_id="london_ulez_2021_inner",
                city="london",
                country="GB",
                gdf_raw=gpd.read_file(lon_w2_src),
                metric_epsg=27700,
                policy_name="Inner London ULEZ (Wave 2, Oct 2021)",
                announcement_date="2018-06-08",
                effective_date="2021-10-25",
                source_desc="GLA London Datastore InnerLondonULEZ2021.geojson",
                license_str="OGL v2.0 (Greater London Authority / TfL)",
                polygon_license_class="open_gov",
                out_clean_path=lon_w2_p,
                statutory_area_km2=380.0,
                area_audit_note="Exact GLA 2021 Inner ULEZ boundary (inside A406/A205)",
            )
        )

    # 1c. Paris Intra-Muros (Open-Gov Licence Ouverte v2.0)
    par_dir = DATA_RAW_DIR / "lez" / "paris"
    par_ville_path = _download_file(URLS["paris_ville_geojson"], par_dir / "ville_de_paris_zfe.geojson")
    bnzfe_path = _download_file(URLS["paris_bnzfe_geojson"], par_dir / "bnzfe_aires.geojson")
    open_rows.append(
        _validate_and_save_clean(
            zone_id="paris_intramuros",
            city="paris",
            country="FR",
            gdf_raw=gpd.read_file(par_ville_path),
            metric_epsg=2154,
            policy_name="Ville de Paris ZFE Intra-Muros (Crit'Air 5/4, 2017/2019)",
            announcement_date="2016-07-01",
            effective_date="2017-07-01",
            source_desc=URLS["paris_ville_geojson"],
            license_str="Licence Ouverte v2.0 (Ville de Paris)",
            polygon_license_class="open_gov",
            out_clean_path=DATA_RAW_DIR / "lez" / "paris_intramuros" / "paris_intramuros_lez_clean.geojson",
            statutory_area_km2=105.4,
            area_audit_note="Official Ville de Paris ZFE incl. Bois de Boulogne/Vincennes",
        )
    )

    # 1d. Paris Grand Paris A86 (ODbL 1.0 — strictly in policy_polygons_osm_odbl.csv )
    mgp_cached = par_dir / "grand_paris_mgp_a86_osm.geojson"
    if mgp_cached.exists():
        par_a86_gdf = gpd.read_file(mgp_cached)
    else:
        pbf_idf = DATA_RAW_DIR / "osm" / "ile-de-france-latest.osm.pbf"
        par_a86_gdf = _extract_osm_relation_polygon(pbf_idf, 9979634, metric_epsg=2154, keep_largest_only=False)
    osm_rows.append(
        _validate_and_save_clean(
            zone_id="paris",
            city="paris",
            country="FR",
            gdf_raw=par_a86_gdf,
            metric_epsg=2154,
            policy_name=cfg["paris"]["lez_policy"],
            announcement_date=cfg["paris"]["lez_announcement_date"],
            effective_date=cfg["paris"]["lez_effective_date"],
            source_desc="OSM relation 9979634 (boundary=low_emission_zone, Grand Paris A86 ZFE-m)",
            license_str="ODbL 1.0 (OpenStreetMap contributors via Geofabrik)",
            polygon_license_class="odbl_1_0",
            out_clean_path=par_dir / "paris_lez_clean.geojson",
            statutory_area_km2=456.0,
            area_audit_note="Exact A86 perimeter across 77 MGP communes (ODbL 1.0)",
        )
    )

    # 1e. Amsterdam A10 Unified (Open-Gov CC0 1.0)
    ams_dir = DATA_RAW_DIR / "lez" / "amsterdam"
    ams_vracht_path = _download_file(URLS["amsterdam_vracht_geojson"], ams_dir / "amsterdam_vracht_en_bestelauto.geojson")
    ams_pers_path = _download_file(URLS["amsterdam_personen_geojson"], ams_dir / "amsterdam_personenauto.geojson")
    ams_vracht_gdf = gpd.read_file(ams_vracht_path).to_crs("EPSG:4326")
    ams_pers_gdf = gpd.read_file(ams_pers_path).to_crs("EPSG:4326")
    ams_gdf = gpd.GeoDataFrame(
        pd.concat([ams_vracht_gdf[["geometry"]], ams_pers_gdf[["geometry"]]], ignore_index=True),
        crs="EPSG:4326",
    )
    open_rows.append(
        _validate_and_save_clean(
            zone_id="amsterdam",
            city="amsterdam",
            country="NL",
            gdf_raw=ams_gdf,
            metric_epsg=28992,
            policy_name=cfg["amsterdam"]["lez_policy"],
            announcement_date=cfg["amsterdam"]["lez_announcement_date"],
            effective_date=cfg["amsterdam"]["lez_effective_date"],
            source_desc=f"{URLS['amsterdam_vracht_geojson']} UNION {URLS['amsterdam_personen_geojson']}",
            license_str=cfg["amsterdam"]["lez_license"],
            polygon_license_class="open_gov",
            out_clean_path=ams_dir / "amsterdam_lez_clean.geojson",
            statutory_area_km2=60.6,
            area_audit_note="Unified A10 + S100 footprint (zero interior hole; CC0 1.0)",
        )
    )

    # ------------------------------------------------------------------
    # PART 2: EXPANDED UK CAZ / LEZ (8 ZONES: 5 Open-Gov + 3 ODbL 1.0)
    # ------------------------------------------------------------------
    print("[v2/polygons] Processing 8 UK CAZ / LEZ polygons...", flush=True)

    # 2a-b. Bath & Bristol (WECA Open Data GeoJSON, OGL v3.0)
    weca_path = _download_file(URLS["weca_caz_geojson"], DATA_RAW_DIR / "lez" / "weca_caz.geojson")
    weca_gdf = gpd.read_file(weca_path)
    bath_gdf = weca_gdf[weca_gdf["ladnm"].astype(str).str.contains("Bath", case=False, na=False)].copy()
    bristol_gdf = weca_gdf[weca_gdf["ladnm"].astype(str).str.contains("Bristol", case=False, na=False)].copy()

    open_rows.append(
        _validate_and_save_clean(
            zone_id="caz_bath",
            city="bath",
            country="GB",
            gdf_raw=bath_gdf,
            metric_epsg=27700,
            policy_name="Bath CAZ (Class C)",
            announcement_date="2020-01-21",
            effective_date="2021-03-15",
            source_desc=URLS["weca_caz_geojson"],
            license_str="OGL v3.0 (West of England Combined Authority)",
            polygon_license_class="open_gov",
            out_clean_path=DATA_RAW_DIR / "lez" / "caz_bath" / "caz_bath_lez_clean.geojson",
            statutory_area_km2=3.203,
            area_audit_note="Official WECA CAZ GeoJSON (3.203 km2; BHA4 lies +9.5 m outside on A4)",
        )
    )
    open_rows.append(
        _validate_and_save_clean(
            zone_id="caz_bristol",
            city="bristol",
            country="GB",
            gdf_raw=bristol_gdf,
            metric_epsg=27700,
            policy_name="Bristol CAZ (Class D)",
            announcement_date="2021-10-08",
            effective_date="2022-11-28",
            source_desc=URLS["weca_caz_geojson"],
            license_str="OGL v3.0 (West of England Combined Authority)",
            polygon_license_class="open_gov",
            out_clean_path=DATA_RAW_DIR / "lez" / "caz_bristol" / "caz_bristol_lez_clean.geojson",
            statutory_area_km2=3.048,
            area_audit_note="Official WECA CAZ GeoJSON (3.048 km2)",
        )
    )

    # 2c. Birmingham (BCC ArcGIS Open Data, OGL v3.0)
    bham_path = _download_file(URLS["birmingham_caz_geojson"], DATA_RAW_DIR / "lez" / "birmingham_caz.geojson")
    open_rows.append(
        _validate_and_save_clean(
            zone_id="caz_birmingham",
            city="birmingham",
            country="GB",
            gdf_raw=gpd.read_file(bham_path),
            metric_epsg=27700,
            policy_name="Birmingham CAZ (Class D)",
            announcement_date="2019-03-18",
            effective_date="2021-06-01",
            source_desc=URLS["birmingham_caz_geojson"],
            license_str="OGL v3.0 (Birmingham City Council)",
            polygon_license_class="open_gov",
            out_clean_path=DATA_RAW_DIR / "lez" / "caz_birmingham" / "caz_birmingham_lez_clean.geojson",
            statutory_area_km2=7.657,
            area_audit_note="Official BCC CAZ GeoJSON inside A4540 Middleway (7.657 km2; BIRR +34 m outside)",
        )
    )

    # 2d. Bradford (Bradford Council ArcGIS Open Data, OGL v3.0)
    brad_path = _download_file(URLS["bradford_caz_geojson"], DATA_RAW_DIR / "lez" / "bradford_caz.geojson")
    open_rows.append(
        _validate_and_save_clean(
            zone_id="caz_bradford",
            city="bradford",
            country="GB",
            gdf_raw=gpd.read_file(brad_path),
            metric_epsg=27700,
            policy_name="Bradford CAZ (Class C+)",
            announcement_date="2021-07-22",
            effective_date="2022-09-26",
            source_desc=URLS["bradford_caz_geojson"],
            license_str="OGL v3.0 (City of Bradford Metropolitan District Council)",
            polygon_license_class="open_gov",
            out_clean_path=DATA_RAW_DIR / "lez" / "caz_bradford" / "caz_bradford_lez_clean.geojson",
            statutory_area_km2=21.985,
            area_audit_note="Official Bradford Council CAZ GeoJSON incl. Shipley/Saltaire corridor (21.985 km2)",
        )
    )

    # 2e. Portsmouth (Official Cleaner Air Portsmouth polygon API, OGL v3.0)
    port_json_p = _download_file(URLS["portsmouth_caz_wpgmza"], DATA_RAW_DIR / "lez" / "portsmouth_caz_wpgmza.json")
    port_payload = json.loads(port_json_p.read_text(encoding="utf-8"))
    port_polys = port_payload.get("polygons", [])
    if not port_polys:
        raise ValueError("Cleaner Air Portsmouth polygon endpoint returned 0 polygons")
    pts_port = [(float(x["lng"]), float(x["lat"])) for x in port_polys[0]["polydata"]]
    if pts_port[0] != pts_port[-1]:
        pts_port.append(pts_port[0])
    port_gdf = gpd.GeoDataFrame(
        [{"name": port_polys[0].get("polyname", "Portsmouth Clean Air Zone")}],
        geometry=[make_valid(Polygon(pts_port))],
        crs="EPSG:4326",
    )
    open_rows.append(
        _validate_and_save_clean(
            zone_id="caz_portsmouth",
            city="portsmouth",
            country="GB",
            gdf_raw=port_gdf,
            metric_epsg=27700,
            policy_name="Portsmouth CAZ (Class B)",
            announcement_date="2020-03-19",
            effective_date="2021-11-29",
            source_desc=URLS["portsmouth_caz_wpgmza"],
            license_str="OGL v3.0 (Portsmouth City Council / Cleaner Air Portsmouth)",
            polygon_license_class="open_gov",
            out_clean_path=DATA_RAW_DIR / "lez" / "caz_portsmouth" / "caz_portsmouth_lez_clean.geojson",
            statutory_area_km2=2.625,
            area_audit_note="Official Cleaner Air Portsmouth boundary (2.625 km2 core excl. M275/Port access; marketing ~3 km2)",
        )
    )

    # 2f. Sheffield (OSM rel 16389126, ODbL 1.0)
    pbf_sy = _download_file(URLS["geofabrik_south_yorkshire"], DATA_RAW_DIR / "osm" / "south-yorkshire-latest.osm.pbf")
    shef_gdf = _extract_osm_relation_polygon(pbf_sy, 16389126, metric_epsg=27700, keep_largest_only=True)
    osm_rows.append(
        _validate_and_save_clean(
            zone_id="caz_sheffield",
            city="sheffield",
            country="GB",
            gdf_raw=shef_gdf,
            metric_epsg=27700,
            policy_name="Sheffield CAZ (Class C)",
            announcement_date="2022-09-21",
            effective_date="2023-02-27",
            source_desc="OSM relation 16389126 (boundary=low_emission_zone, Sheffield Clean Air Zone)",
            license_str="ODbL 1.0 (OpenStreetMap contributors via Geofabrik)",
            polygon_license_class="odbl_1_0",
            out_clean_path=DATA_RAW_DIR / "lez" / "caz_sheffield" / "caz_sheffield_lez_clean.geojson",
            statutory_area_km2=2.37,
            area_audit_note="OSM rel 16389126 inner ring road loop (2.371 km2; matches Sheffield CAZ boundary)",
        )
    )

    # 2g. Glasgow (OSM rel 17878889, ODbL 1.0)
    pbf_scot = _download_file(URLS["geofabrik_scotland"], DATA_RAW_DIR / "osm" / "scotland-latest.osm.pbf")
    glas_gdf = _extract_osm_relation_polygon(pbf_scot, 17878889, metric_epsg=27700, keep_largest_only=True)
    osm_rows.append(
        _validate_and_save_clean(
            zone_id="lez_glasgow",
            city="glasgow",
            country="GB",
            gdf_raw=glas_gdf,
            metric_epsg=27700,
            policy_name="Glasgow LEZ (Scottish PCN Ban)",
            announcement_date="2022-05-31",
            effective_date="2023-06-01",
            source_desc="OSM relation 17878889 (boundary=low_emission_zone, Glasgow Low Emission Zone)",
            license_str="ODbL 1.0 (OpenStreetMap contributors via Geofabrik)",
            polygon_license_class="odbl_1_0",
            out_clean_path=DATA_RAW_DIR / "lez" / "lez_glasgow" / "lez_glasgow_lez_clean.geojson",
            statutory_area_km2=3.08,
            area_audit_note="OSM rel 17878889 city-centre M8/River Clyde boundary (3.081 km2)",
        )
    )

    # 2h. Tyneside / Newcastle-Gateshead (OSM way 1338896773, ODbL 1.0)
    pbf_tyne = _download_file(URLS["geofabrik_tyne_and_wear"], DATA_RAW_DIR / "osm" / "tyne-and-wear-latest.osm.pbf")
    tyne_gdf = _extract_osm_closed_way_polygon(pbf_tyne, 1338896773)
    osm_rows.append(
        _validate_and_save_clean(
            zone_id="caz_tyneside",
            city="tyneside",
            country="GB",
            gdf_raw=tyne_gdf,
            metric_epsg=27700,
            policy_name="Tyneside/Newcastle CAZ (Class C)",
            announcement_date="2022-07-04",
            effective_date="2023-01-30",
            source_desc="OSM closed way 1338896773 (boundary=low_emission_zone, Newcastle Gateshead CAZ)",
            license_str="ODbL 1.0 (OpenStreetMap contributors via Geofabrik)",
            polygon_license_class="odbl_1_0",
            out_clean_path=DATA_RAW_DIR / "lez" / "caz_tyneside" / "caz_tyneside_lez_clean.geojson",
            statutory_area_km2=2.43,
            area_audit_note="OSM way 1338896773 Newcastle/Gateshead city-centre + Tyne bridges (2.446 km2, +0.66% vs 2.43)",
        )
    )

    # ------------------------------------------------------------------
    # PART 3: EXPANDED CONTINENTAL EU LEZs (6 ZONES: 5 Open-Gov + 1 ODbL 1.0 + 1 Open-Gov sens.)
    # ------------------------------------------------------------------
    print("[v2/polygons] Processing 6 Continental EU LEZ polygons (Lyon, Brussels, Antwerp, Ghent, Madrid Central & M-30)...", flush=True)

    # 3a. Lyon ZFE-m (BNZFE cached `200046977-ZFE-001`, Open-Gov Licence Ouverte v2.0)
    bnzfe_gdf = gpd.read_file(bnzfe_path)
    lyon_gdf = bnzfe_gdf[bnzfe_gdf["id"].astype(str).str.contains("200046977", na=False)].copy()
    if lyon_gdf.empty:
        raise ValueError("Grand Lyon ZFE (`200046977`) not found in bnzfe_aires.geojson")
    open_rows.append(
        _validate_and_save_clean(
            zone_id="lez_lyon",
            city="lyon",
            country="FR",
            gdf_raw=lyon_gdf,
            metric_epsg=2154,
            policy_name="Lyon ZFE-m (Crit'Air 5/NC Cars 2022)",
            announcement_date="2021-03-15",
            effective_date="2022-09-01",
            source_desc="National BNZFE aires.geojson (id=200046977-ZFE-001, Grand Lyon)",
            license_str="Licence Ouverte v2.0 (Métropole de Lyon / data.gouv.fr)",
            polygon_license_class="open_gov",
            out_clean_path=DATA_RAW_DIR / "lez" / "lez_lyon" / "lez_lyon_lez_clean.geojson",
            statutory_area_km2=71.791,
            area_audit_note="Official Grand Lyon BNZFE polygon (71.791 km2; Lyon + Villeurbanne + Bron + Venissieux + Caluire)",
        )
    )

    # 3b. Brussels LEZ (Brussels Mobility WFS, CC0 1.0)
    brus_path = _download_file(URLS["brussels_lez_wfs"], DATA_RAW_DIR / "lez" / "brussels_lez.geojson")
    open_rows.append(
        _validate_and_save_clean(
            zone_id="lez_brussels",
            city="brussels",
            country="BE",
            gdf_raw=gpd.read_file(brus_path),
            metric_epsg=31370,
            policy_name="Brussels LEZ (Launch 2018 / Euro 4 Diesel 2022)",
            announcement_date="2016-06-30",
            effective_date="2022-01-01",
            source_desc=URLS["brussels_lez_wfs"],
            license_str="CC0 1.0 (Brussels Mobility / OpenData Brussels)",
            polygon_license_class="open_gov",
            out_clean_path=DATA_RAW_DIR / "lez" / "lez_brussels" / "lez_brussels_lez_clean.geojson",
            statutory_area_km2=157.298,
            area_audit_note="Official Brussels-Capital Region LEZ excl. R0 ring road (157.298 km2)",
        )
    )

    # 3c. Antwerp LEZ (Stad Antwerpen ArcGIS, Flemish Open Data)
    antw_path = _download_file(URLS["antwerp_lez_geojson"], DATA_RAW_DIR / "lez" / "antwerp_lez.geojson")
    open_rows.append(
        _validate_and_save_clean(
            zone_id="lez_antwerp",
            city="antwerp",
            country="BE",
            gdf_raw=gpd.read_file(antw_path),
            metric_epsg=31370,
            policy_name="Antwerp LEZ (Phase 1 2017 / Phase 2 Euro 4 Diesel 2020)",
            announcement_date="2015-10-26",
            effective_date="2020-01-01",
            source_desc=URLS["antwerp_lez_geojson"],
            license_str="Flemish Open Data Licence (Stad Antwerpen)",
            polygon_license_class="open_gov",
            out_clean_path=DATA_RAW_DIR / "lez" / "lez_antwerp" / "lez_antwerp_lez_clean.geojson",
            statutory_area_km2=23.074,
            area_audit_note="Official Stad Antwerpen LEZ inside R1 + Linkeroever (23.074 km2)",
        )
    )

    # 3d. Ghent LEZ (Stad Gent Open Data, Flemish Open Data)
    ghen_path = _download_file(URLS["ghent_lez_geojson"], DATA_RAW_DIR / "lez" / "ghent_lez.geojson")
    open_rows.append(
        _validate_and_save_clean(
            zone_id="lez_ghent",
            city="ghent",
            country="BE",
            gdf_raw=gpd.read_file(ghen_path),
            metric_epsg=31370,
            policy_name="Ghent LEZ (Launch Euro 4 Diesel 2020)",
            announcement_date="2017-02-20",
            effective_date="2020-01-01",
            source_desc=URLS["ghent_lez_geojson"],
            license_str="Flemish Open Data Licence (Stad Gent)",
            polygon_license_class="open_gov",
            out_clean_path=DATA_RAW_DIR / "lez" / "lez_ghent" / "lez_ghent_lez_clean.geojson",
            statutory_area_km2=7.302,
            area_audit_note="Official Stad Gent LEZ inside R40 ring road (7.302 km2)",
        )
    )

    # 3e. Madrid Central 2018 ZBEDEP (Ayuntamiento de Madrid Geoportal, CC-BY 4.0)
    madc_zip = _download_file(URLS["madrid_central_zip"], DATA_RAW_DIR / "lez" / "madrid_central.zip")
    madc_gdf = _read_shapefile_from_zip(madc_zip, "ZBEDEP_Distrito_Centro_Limite")
    open_rows.append(
        _validate_and_save_clean(
            zone_id="lez_madrid_central_2018",
            city="madrid",
            country="ES",
            gdf_raw=madc_gdf,
            metric_epsg=25830,
            policy_name="Madrid Central ZBEDEP (Nov 2018)",
            announcement_date="2018-05-23",
            effective_date="2018-11-30",
            source_desc=URLS["madrid_central_zip"],
            license_str="Madrid Open Data Licence (CC-BY 4.0 compatible)",
            polygon_license_class="open_gov",
            out_clean_path=DATA_RAW_DIR / "lez" / "lez_madrid_central_2018" / "lez_madrid_central_2018_lez_clean.geojson",
            statutory_area_km2=4.72,
            area_audit_note="Official ZBEDEP interior polygon (4.434 km2 excl. exempt perimeter streets vs 4.72 km2 statutory incl. perimeter)",
        )
    )

    # 3f. Madrid Almendra Central 7-District Open-Gov Sensitivity (COD_DIS 1..7)
    madd_zip = _download_file(URLS["madrid_distritos_zip"], DATA_RAW_DIR / "lez" / "madrid_distritos.zip")
    madd_gdf = _read_shapefile_from_zip(madd_zip, "Distritos")
    cod_col = next(c for c in madd_gdf.columns if c.upper() == "COD_DIS")
    almendra_gdf = madd_gdf[pd.to_numeric(madd_gdf[cod_col], errors="coerce").isin([1, 2, 3, 4, 5, 6, 7])].copy()
    open_rows.append(
        _validate_and_save_clean(
            zone_id="lez_madrid_almendra_7dist",
            city="madrid",
            country="ES",
            gdf_raw=almendra_gdf,
            metric_epsg=25830,
            policy_name="Madrid Almendra Central (7 Inner Districts Open-Gov Sensitivity)",
            announcement_date="2021-09-13",
            effective_date="2022-01-01",
            source_desc=URLS["madrid_distritos_zip"],
            license_str="Madrid Open Data Licence (CC-BY 4.0 compatible)",
            polygon_license_class="open_gov",
            out_clean_path=DATA_RAW_DIR / "lez" / "lez_madrid_almendra_7dist" / "lez_madrid_almendra_7dist_lez_clean.geojson",
            statutory_area_km2=41.78,
            area_audit_note="100% Open-Gov 7 inner districts (Centro..Chamberi, 41.78 km2) sensitivity for M-30",
        )
    )

    # 3g. Madrid ZBE M-30 Exact Highway Loop (OSM rel 5518772, ODbL 1.0)
    pbf_mad = _download_file(URLS["geofabrik_madrid"], DATA_RAW_DIR / "osm" / "madrid-latest.osm.pbf")
    mad_m30_gdf = _extract_osm_relation_polygon(pbf_mad, 5518772, metric_epsg=25830, keep_largest_only=True)
    osm_rows.append(
        _validate_and_save_clean(
            zone_id="lez_madrid",
            city="madrid",
            country="ES",
            gdf_raw=mad_m30_gdf,
            metric_epsg=25830,
            policy_name="Madrid ZBE (Interior M-30 A-Label Ban, 2022–2023)",
            announcement_date="2021-09-13",
            effective_date="2022-01-01",
            source_desc="OSM relation 5518772 (Autovía de Circunvalación M-30 closed carriageway loop)",
            license_str="ODbL 1.0 (OpenStreetMap contributors via Geofabrik)",
            polygon_license_class="odbl_1_0",
            out_clean_path=DATA_RAW_DIR / "lez" / "lez_madrid" / "lez_madrid_lez_clean.geojson",
            statutory_area_km2=56.7,
            area_audit_note="Exact OSM M-30 highway loop (56.7 km2; keeps ES0115A Plaza de Espana inside; Open-Gov 7-dist Almendra 41.78 km2 audited alongside)",
        )
    )

    # ------------------------------------------------------------------
    # PART 4: STRICT ODbL §4.4 SPLIT EXPORT 
    # ------------------------------------------------------------------
    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    open_df = pd.DataFrame(open_rows)
    osm_df = pd.DataFrame(osm_rows)

    assert list(open_df.columns) == list(osm_df.columns), "violation: Open-Gov & ODbL schemas must match"
    assert (open_df["polygon_license_class"] == "open_gov").all()
    assert (osm_df["polygon_license_class"] == "odbl_1_0").all()
    assert not open_df["license"].str.contains("ODbL", case=False, na=False).any()
    assert open_df["clean_geometry_valid"].all() and osm_df["clean_geometry_valid"].all()

    open_csv = OUTPUT_TABLES_DIR / "policy_polygons_summary.csv"
    osm_csv = OUTPUT_TABLES_DIR / "policy_polygons_osm_odbl.csv"
    open_df.to_csv(open_csv, index=False)
    osm_df.to_csv(osm_csv, index=False)

    print(f"\n=== Open-Gov Policy Polygons ({len(open_df)} zones -> {open_csv.name}) ===", flush=True)
    print(open_df[["zone_id", "country", "area_km2", "statutory_area_km2", "area_diff_pct", "clean_geometry_valid"]].to_string(index=False))
    print(f"\n=== ODbL 1.0 Policy Polygons ({len(osm_df)} zones -> {osm_csv.name}) ===", flush=True)
    print(osm_df[["zone_id", "country", "area_km2", "statutory_area_km2", "area_diff_pct", "clean_geometry_valid"]].to_string(index=False))




CITY_UTM_EPSG: dict[str, int] = {
    "london": 27700,     # British National Grid (meters)
    "paris": 2154,       # RGF93 / Lambert-93 (meters)
    "amsterdam": 28992,  # Amersfoort / RD New (meters)
}


def load_city_lez_polygon(city: str) -> tuple[gpd.GeoDataFrame, str]:
    """Load validated core city LEZ polygon (EPSG:4326) from raw data cache."""
    cleaned_path = REPO_ROOT / "data" / "raw" / "lez" / city / f"{city}_lez_clean.geojson"
    if not cleaned_path.exists():
        raise FileNotFoundError(
            f"Cleaned LEZ polygon not found for {city} at {cleaned_path}. Run src/fetch_policies.py first."
        )
    gdf = gpd.read_file(cleaned_path).to_crs("EPSG:4326")
    return gdf, str(cleaned_path.relative_to(REPO_ROOT))


if __name__ == "__main__":
    main()
