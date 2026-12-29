"""Administrative Vehicle-Fleet Stock SDID Pipeline: UK DfT (VEH0105/VEH0142) & FR SDES .

Estimates causal vehicle-fleet turnover, Outer London Wave 2 commuter-halo vs. WFH dynamics,
donor-city SUTVA compliance (with 80% MDE & implied donor NO2 bias ceiling), and policy-scope
placebos (Private Petrol Cars everywhere; Private Diesel Cars in commercial-only UK CAZ B/C)
using official open-government administrative registries:

  1. UK DfT / DVLA Vehicle Licensing Statistics (OGL v3.0):
     - `data/fleet_cache/veh0105.ods`: Quarterly 361/361 LAD23 x BodyType x Fuel x Keepership
       (2016Q1–2025Q4, already back-cast across ONS local authority mergers; Private primary).
     - `data/fleet_cache/veh0142.ods`: Quarterly 361/361 LAD23 x BodyType x PiV Fuel x Keepership
       (Battery Electric & PHEV counts).
     - `data/fleet_cache/ons_lad23_uk_bgc.geojson`: Programmatic EPSG:27700 intersection with
       `london_ulez_2021_inner_clean.geojson` & `london_lez_clean.geojson` classifying
       Pure-Inner-W2 (f >= 0.85), Bisected-12, Pure-Outer-9 (f == 0.0, non-bordering locked set;
       plus Pure-Outer-10 incl. Merton), 5–25 km London Commuter Ring, 8 UK CAZ/LEZ LAs,
       16 GB AQ donors (17 UK incl. Belfast), and ~240 purified GB control LAs.
     - Algorithmic Corporate-Leasing HQ Guard: Keepership == "Private" primary for Cars;
       Total & LGV specs exclude leasing-HQ outliers (company_share > 0.50 or pre |Delta ln| > 0.25).
     - Outer London Wave 2 Halo vs. WFH: reports BOTH cumulative level SDID (pre <= 2018Q2,
       pre-announcement) AND YoY velocity SDID (Delta_4 ln, pre = 2018Q4–2020Q4, excl. 2021Q1–Q3),
       explicitly separating exempt Private Cars from the March 2021 London-wide Euro VI HGV LEZ.

  2. France SDES Communal Parc Automobile (RSVERO / DiDo, Licence Ouverte v2.0):
     - `PARC_2011..PARC_2024` (strictly truncated at Jan 1, 2024, pre-2025 vigilance ZFE),
       `STATUT_UTILISATEUR == "Particulier"` primary.
     - Exact Paris Intra-Muros (75101–75120), programmatic Paris A86 Annulus (~77 Petite Couronne
       communes inside A86) vs. Outside-A86 Ring, exact 5-commune Lyon ZFE-m, 11 AQ-matched FR
       donors, and ~45 expanded non-ZFE urban FR communes (pop > 50k, excl. all pre-2025 ZFEs).
     - Splits Paris A86 cleanly into 2019-07 CA5+NC (T_pre = 2011–2019) vs. 2021-06 CA4-ONLY
       (T_pre = 2011–2021 + 2011–2019 sens.), with Crit'Air 1+2 Petrol VP placebo.
     - Enforces T >= 10 guard for CWZ conformal inference (reports NaN when T < 10).

Outputs:
  - outputs/tables/fleet_turnover_uk_sdid.csv
  - outputs/tables/fleet_turnover_uk_event_study.csv
  - outputs/tables/fleet_donor_sutva_test.csv
  - outputs/tables/fleet_turnover_fr_sdes_sdid.csv

Usage:
    .venv/bin/python -m src.fleet_turnover_sdid
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import os
import warnings
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyproj
import requests
from scipy import stats
from shapely.geometry import Point, shape
from shapely.ops import transform as shp_transform
from shapely.ops import unary_union

from src.sdid_inference import (
    _project_simplex,
    compute_cwz_conformal_sdid,
    compute_ferman_pinto_inference,
    compute_honestdid_rm_bounds,
    default_zeta_lambda_multiplier,
    estimate_sdid_point,
    run_sdid_inference,
)

warnings.filterwarnings("ignore", category=DeprecationWarning, module="shapely")

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = REPO_ROOT / "data" / "raw"
FLEET_CACHE_DIR = REPO_ROOT / "data" / "fleet_cache"
OUTPUT_TABLES_DIR = REPO_ROOT / "outputs" / "tables"

HDR = {"User-Agent": "Avernsys-LEZ-Research/2.0 (academic non-commercial/open-science)"}

# Locked Pure-Outer-9 non-bordering Outer London boroughs (docs/PAPER1_V2_DESIGN_PLAN.md)
PURE_OUTER_9_CODES: tuple[str, ...] = (
    "E09000002",  # Barking and Dagenham
    "E09000004",  # Bexley
    "E09000006",  # Bromley
    "E09000008",  # Croydon
    "E09000015",  # Harrow
    "E09000016",  # Havering
    "E09000017",  # Hillingdon
    "E09000021",  # Kingston upon Thames
    "E09000029",  # Sutton
)

# 8 UK CAZ / Scottish LEZ local authorities (ONS LAD23 codes)
UK_CAZ_LA_SPECS: dict[str, dict[str, Any]] = {
    "caz_bath": {
        "label": "Bath CAZ (Class C)",
        "codes": ["E06000022"],
        "caz_class": "Class C (Commercial)",
        "targets_private_cars": False,
        "targets_lgvs": True,
        "enf_date": "2021-03-15",
        "pre_end_q": "2020 Q4",
        "post_start_q": "2021 Q2",
        "post_end_q": "2023 Q4",
    },
    "caz_birmingham": {
        "label": "Birmingham CAZ (Class D)",
        "codes": ["E08000025"],
        "caz_class": "Class D (All Vehicles)",
        "targets_private_cars": True,
        "targets_lgvs": True,
        "enf_date": "2021-06-01",
        "pre_end_q": "2021 Q1",
        "post_start_q": "2021 Q3",
        "post_end_q": "2024 Q4",
    },
    "caz_portsmouth": {
        "label": "Portsmouth CAZ (Class B)",
        "codes": ["E06000044"],
        "caz_class": "Class B (HGV/Bus/Taxi)",
        "targets_private_cars": False,
        "targets_lgvs": False,
        "enf_date": "2021-11-29",
        "pre_end_q": "2021 Q3",
        "post_start_q": "2022 Q1",
        "post_end_q": "2024 Q4",
    },
    "caz_bradford": {
        "label": "Bradford CAZ (Class C+)",
        "codes": ["E08000032"],
        "caz_class": "Class C+ (Commercial)",
        "targets_private_cars": False,
        "targets_lgvs": True,
        "enf_date": "2022-09-26",
        "pre_end_q": "2022 Q2",
        "post_start_q": "2022 Q4",
        "post_end_q": "2025 Q2",
    },
    "caz_bristol": {
        "label": "Bristol CAZ (Class D)",
        "codes": ["E06000023"],
        "caz_class": "Class D (All Vehicles)",
        "targets_private_cars": True,
        "targets_lgvs": True,
        "enf_date": "2022-11-28",
        "pre_end_q": "2022 Q3",
        "post_start_q": "2023 Q1",
        "post_end_q": "2025 Q2",
    },
    "caz_tyneside": {
        "label": "Tyneside CAZ (Class C)",
        "codes": ["E08000021", "E08000037"],  # Newcastle upon Tyne + Gateshead
        "caz_class": "Class C (Commercial)",
        "targets_private_cars": False,
        "targets_lgvs": True,
        "enf_date": "2023-01-30",
        "pre_end_q": "2022 Q4",
        "post_start_q": "2023 Q2",
        "post_end_q": "2025 Q2",
    },
    "caz_sheffield": {
        "label": "Sheffield CAZ (Class C)",
        "codes": ["E08000019"],
        "caz_class": "Class C (Commercial)",
        "targets_private_cars": False,
        "targets_lgvs": True,
        "enf_date": "2023-02-27",
        "pre_end_q": "2022 Q4",
        "post_start_q": "2023 Q2",
        "post_end_q": "2025 Q2",
    },
    "lez_glasgow": {
        "label": "Glasgow LEZ (All Vehicles)",
        "codes": ["S12000049"],
        "caz_class": "Scottish LEZ (All Vehicles)",
        "targets_private_cars": True,
        "targets_lgvs": True,
        "enf_date": "2023-06-01",
        "pre_end_q": "2023 Q1",
        "post_start_q": "2023 Q3",
        "post_end_q": "2025 Q2",
    },
}

# 16 GB (+ Belfast NI = 17 UK) Air-Quality Donor Cities from src/donor_cities_sdid.py
UK_AQ_DONOR_LA_CODES: dict[str, tuple[str, str]] = {
    "uk_leeds": ("E08000035", "Leeds"),
    "uk_liverpool": ("E08000012", "Liverpool"),
    "uk_manchester": ("E08000003", "Manchester"),
    "uk_southampton": ("E06000045", "Southampton"),
    "uk_cardiff": ("W06000015", "Cardiff"),
    "uk_hull": ("E06000010", "Kingston upon Hull, City of"),
    "uk_leicester": ("E06000016", "Leicester"),
    "uk_plymouth": ("E06000026", "Plymouth"),
    "uk_coventry": ("E08000026", "Coventry"),
    "uk_sunderland": ("E08000024", "Sunderland"),
    "uk_stoke": ("E06000021", "Stoke-on-Trent"),
    "uk_chesterfield": ("E07000034", "Chesterfield"),
    "uk_leamington": ("E07000222", "Warwick (Leamington Spa)"),
    "uk_middlesbrough": ("E06000002", "Middlesbrough"),
    "uk_nottingham": ("E06000018", "Nottingham"),
    "uk_reading": ("E06000038", "Reading"),
    "uk_belfast": ("N09000003", "Belfast"),
}

# Other UK LEZ / ZEZ / Bus CAZ authorities excluded from purified GB control pool
UK_OTHER_LEZ_EXCLUDED_CODES: frozenset[str] = frozenset({
    "S12000036",  # City of Edinburgh (LEZ Jun 2024)
    "S12000042",  # Dundee City (LEZ May 2024)
    "S12000033",  # Aberdeen City (LEZ Jun 2024)
    "E07000178",  # Oxford (ZEZ Feb 2022)
    "E06000014",  # York (Bus CAZ 2020)
    "E06000043",  # Brighton and Hove (Bus ULEZ)
    "E07000148",  # Norwich (Bus LEZ)
    "E06000053",  # Isles of Scilly (tiny outlier cell)
})

# French SDES DiDo API configuration
FR_DIDO_URL = (
    "https://data.statistiques.developpement-durable.gouv.fr/dido/api/v1/"
    "datafiles/1582861b-e042-4490-9161-6429d8229703/csv"
)
FR_DIDO_MILLESIME = "2026-06"

# 11 AQ-matched French non-ZFE donor cities (matching src/donor_cities_sdid.py)
FR_AQ_DONOR_COMMUNES: dict[str, str] = {
    "35238": "Rennes",
    "21231": "Dijon",
    "57463": "Metz",
    "54395": "Nancy",
    "29019": "Brest",
    "14118": "Caen",
    "80021": "Amiens",
    "87085": "Limoges",
    "76351": "Le Havre",
    "68224": "Mulhouse",
    "37261": "Tours",
}

# Expanded non-ZFE urban French communes (pop > ~45k, strictly non-ZFE through 2024-12-31,
# outside all 12 pre-2025 ZFE metropoles & outside Ile-de-France 75/77/78/91/92/93/94/95 & DOM-TOM)
FR_EXTRA_NON_ZFE_URBAN_COMMUNES: dict[str, str] = {
    "44109": "Nantes",
    "59350": "Lille",
    "33063": "Bordeaux",
    "49007": "Angers",
    "45234": "Orleans",
    "30189": "Nimes",
    "66136": "Perpignan",
    "25056": "Besancon",
    "84007": "Avignon",
    "83137": "Toulon",
    "64445": "Pau",
    "17300": "La Rochelle",
    "86194": "Poitiers",
    "59183": "Dunkerque",
    "62193": "Calais",
    "74010": "Annecy",
    "73065": "Chambery",
    "26362": "Valence",
    "34032": "Beziers",
    "64102": "Bayonne",
    "56121": "Lorient",
    "29232": "Quimper",
    "10387": "Troyes",
    "18033": "Bourges",
    "79191": "Niort",
    "56260": "Vannes",
    "60057": "Beauvais",
    "44184": "Saint-Nazaire",
    "02691": "Saint-Quentin",
    "49099": "Cholet",
    "53130": "Laval",
    "11262": "Narbonne",
    "68066": "Colmar",
    "2A004": "Ajaccio",
    "72181": "Le Mans",
    "59512": "Roubaix",
    "59599": "Tourcoing",
    "83069": "Hyeres",
    "83061": "Frejus",
    "16015": "Angouleme",
    "27229": "Evreux",
    "50129": "Cherbourg-en-Cotentin",
    "22278": "Saint-Brieuc",
    "35288": "Saint-Malo",
    "41018": "Blois",
    "36044": "Chateauroux",
    "19031": "Brive-la-Gaillarde",
    "81004": "Albi",
    "82121": "Montauban",
    "65440": "Tarbes",
}

# Exact 5-commune Lyon ZFE-m footprint (Lyon 9 arrondissements + 4 inner-ring communes)
LYON_ZFE_ARR_CODES: tuple[str, ...] = tuple(f"6938{i}" for i in range(1, 10))
LYON_ZFE_SUBURB_CODES: dict[str, str] = {
    "69266": "Villeurbanne",
    "69034": "Caluire-et-Cuire",
    "69029": "Bron",
    "69259": "Venissieux",
}

# Quarters ordered chronologically
def _quarter_sort_key(q: str) -> tuple[int, int]:
    yr_s, q_s = q.strip().split(" Q")
    return (int(yr_s), int(q_s))


def _quarter_to_iso(q: str) -> str:
    yr, qn = _quarter_sort_key(q)
    return f"{yr}Q{qn}"


def _read_ods_table(path: Path, sheet_name: str) -> tuple[list[str], list[list[str]]]:
    """Read an ODS worksheet using stdlib zipfile + ElementTree (zero external ODS deps)."""
    ns_t = "{urn:oasis:names:tc:opendocument:xmlns:table:1.0}"
    ns_p = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"
    with zipfile.ZipFile(path) as zf:
        root = ET.fromstring(zf.read("content.xml"))
    for sheet in root.findall(f".//{ns_t}table"):
        if sheet.attrib.get(f"{ns_t}name") == sheet_name:
            rows: list[list[str]] = []
            for r in sheet.findall(f"{ns_t}table-row"):
                vals: list[str] = []
                for c in r.findall(f"{ns_t}table-cell"):
                    txt = " ".join("".join(p.itertext()) for p in c.findall(f"{ns_p}p")).strip()
                    rep = int(c.attrib.get(f"{ns_t}number-columns-repeated", 1))
                    if rep > 250:
                        break
                    vals.extend([txt] * rep)
                if any(vals):
                    rows.append(vals)
            if len(rows) < 6:
                raise ValueError(f"Unexpectedly short ODS sheet {sheet_name} in {path}")
            return rows[4], rows[5:]
    raise KeyError(f"Sheet {sheet_name} not found in {path}")


def _parse_ods_num(val: str) -> float:
    if not val or val.startswith("["):
        return np.nan
    try:
        return float(val.replace(",", ""))
    except ValueError:
        return np.nan


def parse_uk_veh_panel(
    veh0105_path: Path,
    veh0142_path: Path,
    min_q: str = "2016 Q1",
    max_q: str = "2025 Q4",
) -> tuple[pd.DataFrame, list[str]]:
    """Parse VEH0105.ods + VEH0142.ods into a long LAD23 quarterly vehicle-count panel.

    All counts are converted to exact vehicle counts (VEH0105 Thousands * 1000; VEH0142 Number * 1).
    Returns (panel_df, sorted_quarters).
    """
    min_k, max_k = _quarter_sort_key(min_q), _quarter_sort_key(max_q)

    def _extract_series(
        path: Path,
        sheet: str,
        scale: float,
        target_specs: dict[tuple[str, str, str], str],
    ) -> tuple[pd.DataFrame, list[str]]:
        hdr, rows = _read_ods_table(path, sheet)
        q_cols = [
            (i, col)
            for i, col in enumerate(hdr)
            if len(col) == 7 and col[:4].isdigit() and " Q" in col
            and min_k <= _quarter_sort_key(col) <= max_k
        ]
        q_cols.sort(key=lambda x: _quarter_sort_key(x[1]))
        q_names = [c for _, c in q_cols]

        recs: list[dict[str, Any]] = []
        for r in rows:
            if len(r) < 10:
                continue
            ons_code = r[5].strip()
            # Keep only Local Authority District level (E06, E07, E08, E09, W06, S12, N09)
            if len(ons_code) != 9 or ons_code[:3] not in {
                "E06", "E07", "E08", "E09", "W06", "S12", "N09"
            }:
                continue
            key = (r[1].strip(), r[2].strip(), r[3].strip())
            series_name = target_specs.get(key)
            if series_name is None:
                continue
            rec: dict[str, Any] = {
                "ons_code": ons_code,
                "ons_name": r[6].strip(),
                "series": series_name,
            }
            for col_i, q_label in q_cols:
                val = _parse_ods_num(r[col_i]) if col_i < len(r) else np.nan
                rec[q_label] = val * scale if np.isfinite(val) else np.nan
            recs.append(rec)
        return pd.DataFrame(recs), q_names

    veh0105_targets: dict[tuple[str, str, str], str] = {
        ("Cars", "Diesel", "Private"): "cars_diesel_private",
        ("Cars", "Diesel", "Company"): "cars_diesel_company",
        ("Cars", "Diesel", "Total"): "cars_diesel_total",
        ("Cars", "Petrol", "Private"): "cars_petrol_private",
        ("Cars", "Petrol", "Total"): "cars_petrol_total",
        ("Cars", "Total", "Private"): "cars_all_private",
        ("Cars", "Total", "Company"): "cars_all_company",
        ("Cars", "Total", "Total"): "cars_all_total",
        ("Light goods vehicles", "Diesel", "Total"): "lgv_diesel_total",
        ("Light goods vehicles", "Diesel", "Private"): "lgv_diesel_private",
        ("Light goods vehicles", "Diesel", "Company"): "lgv_diesel_company",
        ("Light goods vehicles", "Total", "Total"): "lgv_all_total",
        ("Heavy goods vehicles", "Diesel", "Total"): "hgv_diesel_total",
        ("Heavy goods vehicles", "Total", "Total"): "hgv_all_total",
    }
    veh0142_targets: dict[tuple[str, str, str], str] = {
        ("Cars", "Battery electric", "Private"): "cars_bev_private",
        ("Cars", "Battery electric", "Total"): "cars_bev_total",
        ("Cars", "Total", "Private"): "cars_piv_private",
        ("Light goods vehicles", "Battery electric", "Total"): "lgv_bev_total",
    }

    df105, q105 = _extract_series(veh0105_path, "VEH0105", scale=1000.0, target_specs=veh0105_targets)
    df142, q142 = _extract_series(veh0142_path, "VEH0142", scale=1.0, target_specs=veh0142_targets)
    common_q = [q for q in q105 if q in set(q142)]
    panel = pd.concat([df105[["ons_code", "ons_name", "series"] + common_q],
                       df142[["ons_code", "ons_name", "series"] + common_q]], ignore_index=True)
    return panel, common_q


def classify_uk_lad23_geography(
    lad23_geojson_path: Path,
    london_w2_poly_path: Path,
    london_w3_poly_path: Path,
) -> pd.DataFrame:
    """Programmatically intersect ONS LAD23 polygons with ULEZ Wave 2 & Wave 3 in EPSG:27700."""
    to_bng = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:27700", always_xy=True).transform

    def _load_bng_poly(path: Path) -> Any:
        gj = json.loads(path.read_text(encoding="utf-8"))
        feats = gj["features"] if gj.get("type") == "FeatureCollection" else [{"geometry": gj}]
        geoms = [shape(f["geometry"]).buffer(0) for f in feats if f.get("geometry")]
        return shp_transform(to_bng, unary_union(geoms)).buffer(0)

    w2_poly = _load_bng_poly(london_w2_poly_path)
    w3_poly = _load_bng_poly(london_w3_poly_path)

    lad_gj = json.loads(lad23_geojson_path.read_text(encoding="utf-8"))
    geoms_by_code: dict[str, Any] = {}
    names_by_code: dict[str, str] = {}
    for feat in lad_gj["features"]:
        cd = str(feat["properties"]["LAD23CD"]).strip()
        nm = str(feat["properties"]["LAD23NM"]).strip()
        geoms_by_code[cd] = shp_transform(to_bng, shape(feat["geometry"])).buffer(0)
        names_by_code[cd] = nm

    # Precompute CAZ LA union centroids for 15 km CAZ ring exclusion
    caz_codes_all: set[str] = set()
    for spec in UK_CAZ_LA_SPECS.values():
        caz_codes_all.update(spec["codes"])
    caz_geoms = {c: geoms_by_code[c] for c in caz_codes_all if c in geoms_by_code}
    aq_donor_code_set = {cd for cd, _ in UK_AQ_DONOR_LA_CODES.values()}

    rows: list[dict[str, Any]] = []
    for cd, g in sorted(geoms_by_code.items()):
        nm = names_by_code[cd]
        area_km2 = g.area / 1e6
        frac_w2 = g.intersection(w2_poly).area / max(g.area, 1.0)
        dist_w2_km = g.distance(w2_poly) / 1000.0
        dist_w3_km = g.distance(w3_poly) / 1000.0
        cent_dist_w3_km = g.centroid.distance(w3_poly) / 1000.0
        min_caz_cent_km = (
            min(g.centroid.distance(cg) / 1000.0 for cg in caz_geoms.values())
            if caz_geoms else np.nan
        )

        if cd.startswith("E09"):
            if frac_w2 >= 0.85:
                geo_group = "london_pure_inner_w2"
            elif cd in PURE_OUTER_9_CODES:
                geo_group = "london_pure_outer_9"
            elif frac_w2 <= 0.005:
                geo_group = "london_pure_outer_merton"
            else:
                geo_group = "london_bisected_12"
        elif cd in caz_codes_all:
            geo_group = "uk_caz_lez_treated"
        elif cd in UK_OTHER_LEZ_EXCLUDED_CODES:
            geo_group = "uk_other_lez_excluded"
        elif cd.startswith("N09"):
            geo_group = "uk_aq_donor_ni" if cd in aq_donor_code_set else "ni_excluded_from_gb"
        elif cd in aq_donor_code_set:
            geo_group = "uk_aq_donor_gb"
        elif cent_dist_w3_km <= 25.0:
            geo_group = "london_commuter_ring_5_25km"
        elif np.isfinite(min_caz_cent_km) and min_caz_cent_km <= 15.0:
            geo_group = "caz_adjacent_buffer_excluded"
        else:
            geo_group = "gb_purified_control"

        rows.append({
            "ons_code": cd,
            "ons_name": nm,
            "area_km2": round(area_km2, 3),
            "frac_in_w2": round(frac_w2, 4),
            "dist_w2_km": round(dist_w2_km, 3),
            "dist_w3_km": round(dist_w3_km, 3),
            "cent_dist_w3_km": round(cent_dist_w3_km, 3),
            "min_caz_cent_km": round(min_caz_cent_km, 3) if np.isfinite(min_caz_cent_km) else np.nan,
            "geo_group": geo_group,
        })
    return pd.DataFrame(rows)


def screen_corporate_leasing_hqs(
    panel: pd.DataFrame,
    quarters: list[str],
    pre_quarters: list[str],
    series_name: str,
    company_share_threshold: float = 0.50,
    max_q_jump_log: float = 0.25,
) -> tuple[set[str], dict[str, str]]:
    """Algorithmically flag corporate-leasing HQ outliers (company_share > 0.50 or pre |Delta ln| > 0.25).

    Applied to Total/LGV/Company series; Private Cars naturally exclude company fleets but still
    screen extreme single-quarter administrative discontinuities (> 0.25 log jump).
    """
    flagged: set[str] = set()
    reasons: dict[str, str] = {}

    is_private = series_name.endswith("_private")
    if not is_private:
        comp_s = "cars_all_company" if series_name.startswith("cars_") else (
            "lgv_diesel_company" if series_name.startswith("lgv_") else None
        )
        tot_s = "cars_all_total" if series_name.startswith("cars_") else (
            "lgv_diesel_total" if series_name.startswith("lgv_") else None
        )
        if comp_s and tot_s:
            c_df = panel[panel["series"] == comp_s].set_index("ons_code")[pre_quarters]
            t_df = panel[panel["series"] == tot_s].set_index("ons_code")[pre_quarters]
            common = c_df.index.intersection(t_df.index)
            ratio = c_df.loc[common] / t_df.loc[common].replace(0.0, np.nan)
            max_share = ratio.max(axis=1)
            for cd, val in max_share.items():
                if np.isfinite(val) and float(val) > company_share_threshold:
                    flagged.add(str(cd))
                    reasons[str(cd)] = f"company_share={val:.2f}>{company_share_threshold}"

    sub = panel[panel["series"] == series_name].set_index("ons_code")[pre_quarters]
    for cd, row in sub.iterrows():
        vals = row.to_numpy(dtype=float)
        if not np.all(np.isfinite(vals)) or np.any(vals <= 0.0):
            flagged.add(str(cd))
            reasons[str(cd)] = "missing_or_zero_in_pre"
            continue
        diffs = np.abs(np.diff(np.log(vals)))
        max_j = float(np.max(diffs)) if len(diffs) > 0 else 0.0
        if max_j > max_q_jump_log:
            flagged.add(str(cd))
            reasons[str(cd)] = f"pre_q_jump={max_j:.3f}>{max_q_jump_log}"

    return flagged, reasons


def _build_outcome_matrix(
    panel: pd.DataFrame,
    treated_codes: list[str],
    control_codes: list[str],
    quarters: list[str],
    outcome_kind: str,
    yoy_velocity: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]] | None:
    """Construct balanced (y_tr, Y_co, used_quarters, used_controls) in log levels or Delta_4 ln.

    `treated_codes` are summed across LAs into the macro-zone stock before logging (exact fleet sum),
    while each `control_code` is a separate purified Local Authority unit.
    """
    if outcome_kind == "cars_diesel_petrol_ratio_private":
        s_num, s_den = "cars_diesel_private", "cars_petrol_private"
    else:
        s_num, s_den = outcome_kind, None

    q_all = list(quarters)
    num_df = panel[panel["series"] == s_num].set_index("ons_code")[q_all]
    den_df = panel[panel["series"] == s_den].set_index("ons_code")[q_all] if s_den else None

    tr_present = [c for c in treated_codes if c in num_df.index]
    if not tr_present:
        return None
    tr_num = num_df.loc[tr_present].sum(axis=0, min_count=len(tr_present)).to_numpy(dtype=float)
    if den_df is not None:
        if any(c not in den_df.index for c in tr_present):
            return None
        tr_den = den_df.loc[tr_present].sum(axis=0, min_count=len(tr_present)).to_numpy(dtype=float)
        if np.any(~np.isfinite(tr_num)) or np.any(tr_num <= 0) or np.any(~np.isfinite(tr_den)) or np.any(tr_den <= 0):
            return None
        tr_log = np.log(tr_num / tr_den)
    else:
        if np.any(~np.isfinite(tr_num)) or np.any(tr_num <= 0):
            return None
        tr_log = np.log(tr_num)

    co_rows: list[np.ndarray] = []
    used_co: list[str] = []
    for c in control_codes:
        if c not in num_df.index:
            continue
        v_num = num_df.loc[c].to_numpy(dtype=float)
        if np.any(~np.isfinite(v_num)) or np.any(v_num <= 0):
            continue
        if den_df is not None:
            if c not in den_df.index:
                continue
            v_den = den_df.loc[c].to_numpy(dtype=float)
            if np.any(~np.isfinite(v_den)) or np.any(v_den <= 0):
                continue
            co_rows.append(np.log(v_num / v_den))
        else:
            co_rows.append(np.log(v_num))
        used_co.append(c)

    if len(used_co) < 10:
        return None

    Y_co_full = np.vstack(co_rows)
    if yoy_velocity:
        if len(q_all) <= 4:
            return None
        y_tr = tr_log[4:] - tr_log[:-4]
        Y_co = Y_co_full[:, 4:] - Y_co_full[:, :-4]
        used_q = q_all[4:]
    else:
        y_tr = tr_log
        Y_co = Y_co_full
        used_q = q_all
    return y_tr, Y_co, used_q, used_co


def _fast_fista_simplex(
    A: np.ndarray,
    b: np.ndarray,
    reg_lambda: float,
    with_intercept: bool = True,
    max_iter: int = 1200,
    tol: float = 1e-9,
) -> tuple[np.ndarray, float]:
    """Fast exact Nesterov-FISTA simplex QP solver (matches solve_simplex_weights without slow SLSQP on unregularized SC)."""
    K, M = A.shape
    if M == 1:
        c = float(np.mean(b - A[:, 0])) if with_intercept else 0.0
        return np.array([1.0], dtype=float), c
    if with_intercept:
        A_c = A - A.mean(axis=0, keepdims=True)
        b_c = b - float(np.mean(b))
    else:
        A_c = A
        b_c = b
    pen = float(reg_lambda ** 2) * float(K)
    G = A_c.T @ A_c
    if pen > 0.0:
        G[np.diag_indices(M)] += pen
    g_rhs = A_c.T @ b_c
    eig_max = float(np.linalg.eigvalsh(G)[-1])
    if not np.isfinite(eig_max) or eig_max <= 1e-14:
        w_hat = np.full(M, 1.0 / M, dtype=float)
        c_hat = float(np.mean(b - A @ w_hat)) if with_intercept else 0.0
        return w_hat, c_hat
    step = 1.0 / (2.0 * eig_max)
    w = np.full(M, 1.0 / M, dtype=float)
    y = w.copy()
    t_k = 1.0
    for _ in range(max_iter):
        grad = 2.0 * (G @ y - g_rhs)
        w_next = _project_simplex(y - step * grad)
        diff = w_next - w
        if float(np.max(np.abs(diff))) < tol:
            w = w_next
            break
        if float(np.dot(y - w_next, w_next - w)) > 0.0:
            t_k = 1.0
            y = w_next.copy()
        else:
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_k * t_k))
            y = w_next + ((t_k - 1.0) / t_next) * diff
            t_k = t_next
        w = w_next
    w_hat = np.clip(w, 0.0, 1.0)
    s = float(np.sum(w_hat))
    w_hat = w_hat / s if s > 0 else np.full(M, 1.0 / M, dtype=float)
    c_hat = float(np.mean(b - A @ w_hat)) if with_intercept else 0.0
    return w_hat, c_hat


def _fast_sdid_point(
    Y_co: np.ndarray,
    y_tr: np.ndarray,
    t_pre: int,
    compute_sc: bool = False,
) -> tuple[float, float, float, np.ndarray, np.ndarray, float, float, float]:
    """Exact regularized SDID point estimate matching src.sdid_inference.estimate_sdid_point without SLSQP SC overhead on placebos."""
    n_co, T = Y_co.shape
    t_post = T - t_pre
    Y_co_pre = Y_co[:, :t_pre]
    Y_co_post = Y_co[:, t_pre:]
    y_tr_pre = y_tr[:t_pre]
    y_tr_post = y_tr[t_pre:]

    diffs = np.diff(Y_co_pre, axis=1)
    sigma_hat = max(float(np.std(diffs, ddof=1)) if diffs.size > 1 else 1.0, 1e-6)
    zeta_omega = (float(t_post)) ** 0.25 * sigma_hat
    zeta_lambda = default_zeta_lambda_multiplier(t_post) * sigma_hat

    omega, omega_0 = _fast_fista_simplex(Y_co_pre.T, y_tr_pre, reg_lambda=zeta_omega, with_intercept=True)
    y_co_post_mean = Y_co_post.mean(axis=1)
    lam, _ = _fast_fista_simplex(Y_co_pre, y_co_post_mean, reg_lambda=zeta_lambda, with_intercept=True)

    tr_diff = float(np.mean(y_tr_post) - np.dot(lam, y_tr_pre))
    co_diff = float(np.dot(omega, y_co_post_mean - (Y_co_pre @ lam)))
    tau_sdid = tr_diff - co_diff
    tau_did = float(
        (np.mean(y_tr_post) - np.mean(y_tr_pre))
        - np.mean(y_co_post_mean - Y_co_pre.mean(axis=1))
    )
    if compute_sc:
        omega_sc, _ = _fast_fista_simplex(Y_co_pre.T, y_tr_pre, reg_lambda=1e-4 * sigma_hat, with_intercept=False)
        tau_sc = float(np.mean(y_tr_post) - np.dot(omega_sc, y_co_post_mean))
    else:
        tau_sc = float("nan")

    pre_rmspe_sdid = float(np.sqrt(np.mean((y_tr_pre - (omega_0 + omega @ Y_co_pre)) ** 2)))
    tr_pre_m = float(np.mean(y_tr_pre))
    co_pre_m = float(np.mean(Y_co_pre))
    pre_rmspe_did = float(np.sqrt(np.mean(((y_tr_pre - tr_pre_m) - (Y_co_pre.mean(axis=0) - co_pre_m)) ** 2)))
    return tau_sdid, tau_did, tau_sc, omega, lam, omega_0, pre_rmspe_sdid, pre_rmspe_did


def _compute_donor_placebos_fast(Y_co: np.ndarray, t_pre: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact Algorithm-4 in-space donor placebos for every control j in Y_co (fast exact FISTA)."""
    n_co = Y_co.shape[0]
    p_taus = np.empty(n_co, dtype=float)
    p_rmspes = np.empty(n_co, dtype=float)
    for j in range(n_co):
        mask = np.ones(n_co, dtype=bool)
        mask[j] = False
        ptau, _, _, _, _, _, prmspe, _ = _fast_sdid_point(Y_co[mask], Y_co[j], t_pre, compute_sc=False)
        p_taus[j] = ptau
        p_rmspes[j] = prmspe
    return p_taus, p_rmspes


def _shared_v2_cache_dir() -> Path | None:
    """Optional external cache root provided via LEZ_V2_CACHE_DIR env var."""
    raw = os.environ.get("LEZ_V2_CACHE_DIR", "").strip()
    return Path(raw) if raw else None


def compute_pooled_caz_cohort_fp_permutation(
    treated_taus: np.ndarray,
    treated_pre_rmspes: np.ndarray,
    slot_placebo_taus_by_donor: list[dict[str, float]],
    slot_placebo_rmspes_by_donor: list[dict[str, float]],
    n_perm: int = 2000,
    seed: int = 20260428,
) -> dict[str, Any]:
    """Exact K-distinct-donor cohort Ferman-Pinto permutation for pooled UK CAZ/LEZ fleet SDID.

    Preserves cross-slot donor correlation (e.g. shared UK macro shocks across staggered CAZ
    windows) by drawing K distinct donor Local Authorities without replacement on each
    permutation draw and computing the cohort mean tau and cohort RMS pre-RMSPE.
    """
    taus_tr = np.asarray(treated_taus, dtype=float)
    rmspes_tr = np.asarray(treated_pre_rmspes, dtype=float)
    K = len(taus_tr)
    if K == 0 or len(slot_placebo_taus_by_donor) != K or len(slot_placebo_rmspes_by_donor) != K:
        raise ValueError("Mismatched slot lengths in compute_pooled_caz_cohort_fp_permutation")

    common_donors = sorted(set.intersection(*(set(d.keys()) for d in slot_placebo_taus_by_donor)))
    n_common = len(common_donors)
    if n_common < K + 5:
        raise ValueError(f"Insufficient common donors ({n_common}) for K={K} cohort permutation")

    tau_mat = np.array(
        [[slot_placebo_taus_by_donor[k][d] for d in common_donors] for k in range(K)],
        dtype=float,
    )
    rmspe_mat = np.array(
        [[slot_placebo_rmspes_by_donor[k][d] for d in common_donors] for k in range(K)],
        dtype=float,
    )

    obs_tau = float(np.mean(taus_tr))
    obs_rmspe = float(np.sqrt(np.mean(rmspes_tr ** 2)))

    rng = np.random.default_rng(seed)
    perm_taus = np.empty(n_perm, dtype=float)
    perm_rmspes = np.empty(n_perm, dtype=float)
    slot_idx = np.arange(K)
    for b in range(n_perm):
        picked = rng.choice(n_common, size=K, replace=False)
        perm_taus[b] = float(np.mean(tau_mat[slot_idx, picked]))
        perm_rmspes[b] = float(np.sqrt(np.mean(rmspe_mat[slot_idx, picked] ** 2)))

    fp = compute_ferman_pinto_inference(
        tau_tr=obs_tau,
        pre_rmspe_tr=obs_rmspe,
        placebo_taus=perm_taus,
        placebo_pre_rmspes=perm_rmspes,
        df_t_override=n_common - 1,
    )
    ci_lo = float(fp.ci_low_fp_perm) if (fp.perm_ci_95_achievable and np.isfinite(fp.ci_low_fp_perm)) else float(fp.ci_low_fp)
    ci_hi = float(fp.ci_high_fp_perm) if (fp.perm_ci_95_achievable and np.isfinite(fp.ci_high_fp_perm)) else float(fp.ci_high_fp)
    return {
        "tau_pooled": obs_tau,
        "cohort_rms_pre_rmspe": obs_rmspe,
        "se_fp": float(fp.se_fp),
        "p_fp_perm": float(fp.p_fp_perm),
        "p_fp_t": float(fp.p_fp_t),
        "ci_low": ci_lo,
        "ci_high": ci_hi,
        "n_common_donors": n_common,
        "n_perm": int(n_perm),
    }


def _run_fleet_sdid_row(
    *,
    experiment: str,
    zone_group: str,
    outcome: str,
    keepership: str,
    transform_type: str,
    policy_role: str,
    y_tr: np.ndarray,
    Y_co: np.ndarray,
    quarters: list[str],
    pre_quarters: list[str],
    post_quarters: list[str],
    n_hq_screened: int = 0,
    notes: str = "",
    precomputed_placebos: tuple[np.ndarray, np.ndarray] | None = None,
    return_placebos: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]] | tuple[dict[str, Any], list[dict[str, Any]], np.ndarray, np.ndarray]:
    """Run regularized SDID + exact Ferman-Pinto + HonestDiD on a selected pre/post quarter slice."""
    q_to_i = {q: i for i, q in enumerate(quarters)}
    pre_idx = [q_to_i[q] for q in pre_quarters if q in q_to_i]
    post_idx = [q_to_i[q] for q in post_quarters if q in q_to_i]
    if len(pre_idx) < 4 or len(post_idx) < 2:
        raise ValueError(f"{experiment}/{outcome}: insufficient periods (pre={len(pre_idx)}, post={len(post_idx)})")

    sel_idx = pre_idx + post_idx
    sel_q = [quarters[i] for i in sel_idx]
    t_pre = len(pre_idx)
    y_sub = y_tr[sel_idx]
    Y_sub = Y_co[:, sel_idx]
    T_total = len(sel_idx)

    tau_sdid, tau_did, tau_sc, omega, lam, omega_0, pre_rmspe_sdid, pre_rmspe_did = _fast_sdid_point(
        Y_sub, y_sub, t_pre=t_pre, compute_sc=True
    )
    if precomputed_placebos is not None:
        p_arr, p_rmspe_arr = precomputed_placebos
    else:
        p_arr, p_rmspe_arr = _compute_donor_placebos_fast(Y_sub, t_pre=t_pre)

    fp = compute_ferman_pinto_inference(
        tau_tr=tau_sdid,
        pre_rmspe_tr=pre_rmspe_sdid,
        placebo_taus=p_arr,
        placebo_pre_rmspes=p_rmspe_arr,
    )
    gap_sub = y_sub - (omega_0 + (omega @ Y_sub))
    se_hd = fp.se_fp if (np.isfinite(fp.se_fp) and fp.se_fp > 0) else float(np.std(p_arr, ddof=1))
    hd = compute_honestdid_rm_bounds(
        gap_series=gap_sub,
        t_pre=t_pre,
        tau_hat=tau_sdid,
        se_tau=se_hd,
        lam=lam,
        df_t=fp.df_t,
        block_months=1,
    )
    # Guard CWZ conformal when total periods < 10 (never report CWZ on T < 10!)
    p_cwz_val = np.nan
    if T_total >= 10 and Y_sub.shape[0] <= 100:
        cwz = compute_cwz_conformal_sdid(Y_sub, y_sub, t_pre=t_pre)
        if np.isfinite(cwz.p_value):
            p_cwz_val = float(cwz.p_value)

    tau = float(tau_sdid)
    pct_effect = (
        100.0 * (np.exp(tau) - 1.0)
        if transform_type == "log_level"
        else 100.0 * tau  # YoY velocity change in percentage points/yr (log-pts * 100)
    )
    ci_lo = float(fp.ci_low_fp_perm) if (fp.perm_ci_95_achievable and np.isfinite(fp.ci_low_fp_perm)) else float(fp.ci_low_fp)
    ci_hi = float(fp.ci_high_fp_perm) if (fp.perm_ci_95_achievable and np.isfinite(fp.ci_high_fp_perm)) else float(fp.ci_high_fp)
    ci_lo_pct = 100.0 * (np.exp(ci_lo) - 1.0) if transform_type == "log_level" else 100.0 * ci_lo
    ci_hi_pct = 100.0 * (np.exp(ci_hi) - 1.0) if transform_type == "log_level" else 100.0 * ci_hi

    mde_80_log = 2.80 * float(fp.se_fp) if np.isfinite(fp.se_fp) else np.nan
    mde_80_pct = (
        100.0 * (np.exp(mde_80_log) - 1.0)
        if (transform_type == "log_level" and np.isfinite(mde_80_log))
        else (100.0 * mde_80_log if np.isfinite(mde_80_log) else np.nan)
    )
    max_lam = float(np.max(lam)) if len(lam) else float("nan")

    summary = {
        "experiment": experiment,
        "zone_group": zone_group,
        "outcome": outcome,
        "keepership": keepership,
        "transform": transform_type,
        "policy_role": policy_role,
        "pre_start": pre_quarters[0],
        "pre_end": pre_quarters[-1],
        "post_start": post_quarters[0],
        "post_end": post_quarters[-1],
        "t_pre": t_pre,
        "t_post": len(post_idx),
        "n_donors": int(Y_sub.shape[0]),
        "n_hq_screened": int(n_hq_screened),
        "tau_sdid": round(tau, 6),
        "tau_did": round(float(tau_did), 6),
        "tau_sc": round(float(tau_sc), 6),
        "pct_effect": round(float(pct_effect), 3),
        "se_fp": round(float(fp.se_fp), 6),
        "p_fp_perm": round(float(fp.p_fp_perm), 5),
        "p_fp_t": round(float(fp.p_fp_t), 5),
        "ci_low": round(ci_lo, 6),
        "ci_high": round(ci_hi, 6),
        "ci_low_pct": round(float(ci_lo_pct), 3),
        "ci_high_pct": round(float(ci_hi_pct), 3),
        "p_cwz": round(float(p_cwz_val), 5) if np.isfinite(p_cwz_val) else np.nan,
        "mde_80_log": round(float(mde_80_log), 6) if np.isfinite(mde_80_log) else np.nan,
        "mde_80_pct": round(float(mde_80_pct), 3) if np.isfinite(mde_80_pct) else np.nan,
        "pre_rmspe_sdid": round(float(pre_rmspe_sdid), 6),
        "pre_rmspe_did": round(float(pre_rmspe_did), 6),
        "max_lambda_weight": round(max_lam, 4),
        "eff_n_donors": round(float(1.0 / max(np.sum(omega ** 2), 1e-12)), 2),
        "honestdid_mbar_star": round(float(hd.m_bar_breakdown), 3) if np.isfinite(hd.m_bar_breakdown) else np.nan,
        "notes": notes,
    }

    # Build full trajectory over ALL quarters in `quarters` using estimated omega & omega_0!
    synth_all = float(omega_0) + (omega @ Y_co)
    gap_all = y_tr - synth_all
    lam_map = {sel_q[i]: float(lam[i]) for i in range(t_pre)}
    pre_set = set(pre_quarters)
    post_set = set(post_quarters)
    es_rows: list[dict[str, Any]] = []
    for qi, q_label in enumerate(quarters):
        period_role = (
            "pre" if q_label in pre_set else ("post" if q_label in post_set else "excluded_buffer")
        )
        es_rows.append({
            "experiment": experiment,
            "zone_group": zone_group,
            "outcome": outcome,
            "transform": transform_type,
            "quarter": q_label,
            "quarter_iso": _quarter_to_iso(q_label),
            "period_role": period_role,
            "y_treated": round(float(y_tr[qi]), 6),
            "y_synthetic": round(float(synth_all[qi]), 6),
            "gap_tr_minus_sc": round(float(gap_all[qi]), 6),
            "lambda_weight": round(lam_map.get(q_label, 0.0), 6),
        })
    if return_placebos:
        return summary, es_rows, p_arr, p_rmspe_arr
    return summary, es_rows


def _find_london_polygon(filename: str) -> Path:
    candidates = [DATA_RAW_DIR / "lez" / "london" / filename]
    cache_root = _shared_v2_cache_dir()
    if cache_root is not None:
        candidates.append(cache_root / "lez_clean_snapshot" / "london" / filename)
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not find London polygon {filename} in {candidates}")


def _exec_uk_sdid_job(
    job: tuple[int, str, dict[str, Any], bool, dict[str, Any]],
) -> tuple[int, str, dict[str, Any], list[dict[str, Any]], bool, dict[str, Any], tuple[np.ndarray, np.ndarray] | None]:
    """Top-level picklable worker running one UK SDID job across ProcessPoolExecutor."""
    idx, bucket, kwargs, save_es, extra_meta = job
    if extra_meta.get("keep_placebos"):
        rec, traj, p_arr, p_rmspe_arr = _run_fleet_sdid_row(**kwargs, return_placebos=True)
        return idx, bucket, rec, (traj if save_es else []), save_es, extra_meta, (p_arr, p_rmspe_arr)
    rec, traj = _run_fleet_sdid_row(**kwargs)
    return idx, bucket, rec, (traj if save_es else []), save_es, extra_meta, None


def run_uk_dft_fleet_pipeline(
    cache_dir: Path = FLEET_CACHE_DIR,
    output_dir: Path = OUTPUT_TABLES_DIR,
    max_workers: int = 16,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run Component 1: UK DfT Quarterly Local-Authority Fleet SDID + Donor SUTVA."""
    veh0105_p = cache_dir / "veh0105.ods"
    veh0142_p = cache_dir / "veh0142.ods"
    lad23_p = cache_dir / "ons_lad23_uk_bgc.geojson"
    w2_poly_p = _find_london_polygon("london_ulez_2021_inner_clean.geojson")
    w3_poly_p = _find_london_polygon("london_lez_clean.geojson")

    print("[fleet_uk] Parsing VEH0105.ods + VEH0142.ods (2016 Q1 .. 2025 Q4)...", flush=True)
    panel, quarters = parse_uk_veh_panel(veh0105_p, veh0142_p, min_q="2016 Q1", max_q="2025 Q4")
    geo_df = classify_uk_lad23_geography(lad23_p, w2_poly_p, w3_poly_p)

    group_codes: dict[str, list[str]] = {
        g: sorted(sub["ons_code"].tolist())
        for g, sub in geo_df.groupby("geo_group")
    }
    pure_inner_codes = group_codes["london_pure_inner_w2"]
    bisected_codes = group_codes["london_bisected_12"]
    pure_outer_9 = list(PURE_OUTER_9_CODES)
    pure_outer_10 = sorted(pure_outer_9 + group_codes.get("london_pure_outer_merton", []))
    commuter_ring_codes = group_codes["london_commuter_ring_5_25km"]
    gb_controls_base = group_codes["gb_purified_control"]
    gb_aq_donor_codes = [cd for k, (cd, _) in UK_AQ_DONOR_LA_CODES.items() if k != "uk_belfast"]

    print(
        f"[fleet_uk] LAD23 partition: Pure-Inner-W2={len(pure_inner_codes)}, Bisected={len(bisected_codes)}, "
        f"Pure-Outer-9={len(pure_outer_9)} (+Merton={len(pure_outer_10)}), "
        f"Commuter-Ring={len(commuter_ring_codes)}, GB-AQ-Donors={len(gb_aq_donor_codes)}, "
        f"Purified-GB-Controls={len(gb_controls_base)}.",
        flush=True,
    )

    def _q_slice(start_q: str, end_q: str) -> list[str]:
        sk, ek = _quarter_sort_key(start_q), _quarter_sort_key(end_q)
        return [q for q in quarters if sk <= _quarter_sort_key(q) <= ek]

    # Pre-screen leasing HQs per outcome across 2016Q1–2021Q1
    pre_screen_q = _q_slice("2016 Q1", "2021 Q1")
    screened_cache: dict[str, tuple[list[str], int]] = {}

    def _get_controls(outcome: str, pool: list[str] | None = None) -> tuple[list[str], int]:
        base = gb_controls_base if pool is None else pool
        if pool is None and outcome in screened_cache:
            return screened_cache[outcome]
        check_series = "cars_diesel_private" if outcome == "cars_diesel_petrol_ratio_private" else outcome
        flagged, _ = screen_corporate_leasing_hqs(panel, quarters, pre_screen_q, check_series)
        clean = [c for c in base if c not in flagged]
        n_scr = len(base) - len(clean)
        if pool is None:
            screened_cache[outcome] = (clean, n_scr)
        return clean, n_scr

    pending_jobs: list[tuple[int, str, dict[str, Any], bool, dict[str, Any]]] = []

    def _eval_and_record(
        experiment: str,
        zone_group: str,
        treated_codes: list[str],
        outcome: str,
        keepership: str,
        transform_type: str,
        policy_role: str,
        pre_q: list[str],
        post_q: list[str],
        save_es: bool = False,
        notes: str = "",
        control_pool: list[str] | None = None,
        bucket: str = "main",
        extra_meta: dict[str, Any] | None = None,
    ) -> None:
        ctrls, n_scr = _get_controls(outcome, pool=control_pool)
        ctrls = [c for c in ctrls if c not in set(treated_codes)]
        built = _build_outcome_matrix(
            panel=panel,
            treated_codes=treated_codes,
            control_codes=ctrls,
            quarters=quarters,
            outcome_kind=outcome,
            yoy_velocity=(transform_type == "yoy_velocity_d4_log"),
        )
        if built is None:
            return
        y_tr, Y_co, used_q, used_co = built
        pre_u = [q for q in pre_q if q in set(used_q)]
        post_u = [q for q in post_q if q in set(used_q)]
        if len(pre_u) < 4 or len(post_u) < 2:
            return
        meta_out = dict(extra_meta or {})
        if meta_out.get("keep_placebos"):
            meta_out["used_co"] = used_co
        kwargs = {
            "experiment": experiment,
            "zone_group": zone_group,
            "outcome": outcome,
            "keepership": keepership,
            "transform_type": transform_type,
            "policy_role": policy_role,
            "y_tr": y_tr,
            "Y_co": Y_co,
            "quarters": used_q,
            "pre_quarters": pre_u,
            "post_quarters": post_u,
            "n_hq_screened": n_scr,
            "notes": notes,
        }
        pending_jobs.append((len(pending_jobs), bucket, kwargs, save_es, meta_out))

    # ------------------------------------------------------------------
    # A. London Wave 2 & Wave 3: Pure-Outer-9 (Halo vs. WFH), Pure-Inner-W2, Bisected-12, Ring
    # ------------------------------------------------------------------
    q_pre_cum = _q_slice("2016 Q1", "2018 Q2")  # Pre-Wave-2 announcement (verified parallel trends)
    q_antic_w2 = _q_slice("2018 Q3", "2021 Q3")
    q_post_w2 = _q_slice("2021 Q4", "2023 Q2")
    q_post_w3 = _q_slice("2023 Q3", "2025 Q2")
    q_pre_vel = _q_slice("2018 Q4", "2020 Q4")  # YoY velocity pre (excl. 2021Q1-Q3 anticipation)
    q_pre_w3_direct = _q_slice("2020 Q1", "2022 Q3")  # Pre-Wave-3 announcement (Nov 2022)

    london_blocks = [
        ("london_pure_outer_9", pure_outer_9, True),
        ("london_pure_outer_10_incl_merton", pure_outer_10, False),
        ("london_pure_inner_w2", pure_inner_codes, True),
        ("london_bisected_12", bisected_codes, False),
        ("london_commuter_ring_5_25km", commuter_ring_codes, True),
    ]

    for z_name, z_codes, keep_es in london_blocks:
        is_inner = z_name == "london_pure_inner_w2"
        is_outer = z_name.startswith("london_pure_outer")
        is_ring = z_name == "london_commuter_ring_5_25km"

        # 1. Cumulative Level SDID (pre <= 2018 Q2) -> W2 post & W3 post
        cum_outcomes = [
            ("cars_diesel_private", "Private", "targeted_or_halo" if not is_ring else "spillover_test"),
            ("cars_diesel_petrol_ratio_private", "Private", "targeted_or_halo_ratio"),
            ("cars_petrol_private", "Private", "placebo_compliant_petrol"),
            ("cars_bev_private", "Private", "ev_substitution"),
            ("lgv_diesel_total", "Total_HQ_Screened", "commercial_lgv_targeted" if not is_ring else "spillover_test"),
            ("hgv_diesel_total", "Total_HQ_Screened", "mar2021_londonwide_hgv_lez"),
        ]
        for out_k, keep_lbl, role in cum_outcomes:
            # Wave 2 post window
            _eval_and_record(
                experiment=f"{z_name}_w2_cumulative",
                zone_group=z_name,
                treated_codes=z_codes,
                outcome=out_k,
                keepership=keep_lbl,
                transform_type="log_level",
                policy_role=role,
                pre_q=q_pre_cum,
                post_q=q_post_w2,
                save_es=(keep_es and out_k in {"cars_diesel_private", "cars_petrol_private", "cars_bev_private", "lgv_diesel_total"}),
                notes="Pre<=2018Q2 pre-announcement cumulative level SDID; W2 post 2021Q4-2023Q2",
            )
            # Wave 3 post window
            _eval_and_record(
                experiment=f"{z_name}_w3_cumulative",
                zone_group=z_name,
                treated_codes=z_codes,
                outcome=out_k,
                keepership=keep_lbl,
                transform_type="log_level",
                policy_role=role,
                pre_q=q_pre_cum,
                post_q=q_post_w3,
                save_es=False,
                notes="Pre<=2018Q2 cumulative level SDID through W3 post 2023Q3-2025Q2",
            )
            # Pre-W2 anticipation window (for Pure-Outer-9 & Pure-Inner-W2 transparency)
            if z_name in {"london_pure_outer_9", "london_pure_inner_w2"} and out_k in {"cars_diesel_private", "cars_petrol_private"}:
                _eval_and_record(
                    experiment=f"{z_name}_w2_anticipation_2018q3_2021q3",
                    zone_group=z_name,
                    treated_codes=z_codes,
                    outcome=out_k,
                    keepership=keep_lbl,
                    transform_type="log_level",
                    policy_role="pre_w2_anticipation_divergence",
                    pre_q=q_pre_cum,
                    post_q=q_antic_w2,
                    save_es=False,
                    notes="Tests pre-2021Q4 anticipation/secular divergence vs 2016Q1-2018Q2 baseline",
                )

        # 2. Incremental Wave 2 YoY Velocity SDID (Delta_4 ln, pre=2018Q4-2020Q4, excl 2021Q1-Q3, post=2021Q4-2023Q2)
        vel_outcomes = [
            ("cars_diesel_private", "Private", "halo_velocity_test" if is_outer else ("targeted_velocity" if is_inner else "spillover_velocity")),
            ("cars_diesel_petrol_ratio_private", "Private", "halo_ratio_velocity_test"),
            ("cars_petrol_private", "Private", "placebo_compliant_petrol_velocity"),
            ("lgv_diesel_total", "Total_HQ_Screened", "commercial_lgv_velocity"),
            ("hgv_diesel_total", "Total_HQ_Screened", "mar2021_hgv_lez_velocity"),
        ]
        for out_k, keep_lbl, role in vel_outcomes:
            _eval_and_record(
                experiment=f"{z_name}_w2_yoy_velocity",
                zone_group=z_name,
                treated_codes=z_codes,
                outcome=out_k,
                keepership=keep_lbl,
                transform_type="yoy_velocity_d4_log",
                policy_role=role,
                pre_q=q_pre_vel,
                post_q=q_post_w2,
                save_es=(keep_es and out_k in {"cars_diesel_private", "cars_diesel_petrol_ratio_private", "cars_petrol_private"}),
                notes="Delta_4 ln YoY exit velocity SDID; pre=2018Q4-2020Q4, excl. 2021Q1-Q3 anticipation, post=2021Q4-2023Q2",
            )

        # 3. Direct Wave 3 SDID for Outer London & Commuter Ring (pre=2020Q1-2022Q3, excl 2022Q4-2023Q2)
        if is_outer or is_ring:
            for out_k, keep_lbl, role in [
                ("cars_diesel_private", "Private", "direct_w3_targeted" if is_outer else "w3_ring_spillover"),
                ("cars_petrol_private", "Private", "placebo_compliant_petrol"),
                ("cars_bev_private", "Private", "w3_ev_substitution"),
                ("lgv_diesel_total", "Total_HQ_Screened", "direct_w3_lgv" if is_outer else "w3_ring_lgv"),
            ]:
                _eval_and_record(
                    experiment=f"{z_name}_w3_direct",
                    zone_group=z_name,
                    treated_codes=z_codes,
                    outcome=out_k,
                    keepership=keep_lbl,
                    transform_type="log_level",
                    policy_role=role,
                    pre_q=q_pre_w3_direct,
                    post_q=q_post_w3,
                    save_es=False,
                    notes="Direct Wave 3 SDID; pre=2020Q1-2022Q3 (excl. Nov 2022-Aug 2023 anticipation), post=2023Q3-2025Q2",
                )

    # ------------------------------------------------------------------
    # B. All 8 UK CAZ / Scottish LEZ Local Authorities + Commercial-Only Placebos
    # ------------------------------------------------------------------
    for caz_id, spec in UK_CAZ_LA_SPECS.items():
        q_pre_caz = _q_slice("2016 Q1", spec["pre_end_q"])
        q_post_caz = _q_slice(spec["post_start_q"], spec["post_end_q"])
        save_caz_es = caz_id in {"caz_birmingham", "caz_bristol", "lez_glasgow", "caz_bath", "caz_bradford"}

        caz_outcomes = [
            (
                "cars_diesel_private",
                "Private",
                "targeted_private_diesel" if spec["targets_private_cars"] else "placebo_commercial_only_caz_private_diesel",
            ),
            ("cars_petrol_private", "Private", "placebo_compliant_petrol"),
            (
                "lgv_diesel_total",
                "Total_HQ_Screened",
                "targeted_commercial_lgv" if spec["targets_lgvs"] else "placebo_class_b_exempt_lgv",
            ),
            ("cars_bev_private", "Private", "ev_substitution"),
        ]
        for out_k, keep_lbl, role in caz_outcomes:
            _eval_and_record(
                experiment=f"{caz_id}_sdid",
                zone_group=caz_id,
                treated_codes=spec["codes"],
                outcome=out_k,
                keepership=keep_lbl,
                transform_type="log_level",
                policy_role=role,
                pre_q=q_pre_caz,
                post_q=q_post_caz,
                save_es=(save_caz_es and out_k in {"cars_diesel_private", "cars_petrol_private", "lgv_diesel_total"}),
                notes=f"{spec['label']} ({spec['caz_class']}, enf={spec['enf_date']})",
                extra_meta={"keep_placebos": True},
            )

    # ------------------------------------------------------------------
    # C. Queue Donor SUTVA Jobs + Execute All UK SDID Jobs in Parallel
    # ------------------------------------------------------------------
    cars_tot_2016 = panel[panel["series"] == "cars_all_total"].set_index("ons_code")["2016 Q1"]
    gb_ctrl_clean_cars, _ = _get_controls("cars_diesel_private")
    urban_ranked = sorted(
        [c for c in gb_ctrl_clean_cars if c in cars_tot_2016.index and np.isfinite(cars_tot_2016.loc[c])],
        key=lambda c: float(cars_tot_2016.loc[c]),
        reverse=True,
    )
    urban_matched_controls = urban_ranked[:80]

    sutva_windows = [
        ("london_w1_era", _q_slice("2016 Q1", "2019 Q1"), _q_slice("2019 Q2", "2021 Q3")),
        ("london_w2_era", _q_slice("2016 Q1", "2019 Q1"), _q_slice("2021 Q4", "2023 Q2")),
        ("london_w3_era", _q_slice("2016 Q1", "2019 Q1"), _q_slice("2023 Q3", "2025 Q2")),
        ("full_post_2019_2025", _q_slice("2016 Q1", "2019 Q1"), _q_slice("2019 Q2", "2025 Q2")),
    ]

    for pool_tag, ctrl_set in [("all_purified_gb", gb_controls_base), ("urban_matched_top80_gb", urban_matched_controls)]:
        for win_name, q_pre_s, q_post_s in sutva_windows:
            for out_k, trans_t in [
                ("cars_diesel_private", "log_level"),
                ("cars_diesel_private", "yoy_velocity_d4_log"),
                ("cars_petrol_private", "log_level"),
                ("lgv_diesel_total", "log_level"),
            ]:
                _eval_and_record(
                    experiment=f"donor_sutva_16gb_{pool_tag}_{win_name}",
                    zone_group="uk_16_gb_aq_donors",
                    treated_codes=gb_aq_donor_codes,
                    outcome=out_k,
                    keepership="Private" if out_k.endswith("_private") else "Total_HQ_Screened",
                    transform_type=trans_t,
                    policy_role="donor_sutva_test",
                    pre_q=q_pre_s,
                    post_q=q_post_s,
                    save_es=(pool_tag == "all_purified_gb" and win_name == "full_post_2019_2025" and out_k == "cars_diesel_private" and trans_t == "log_level"),
                    notes=f"16 GB AQ donors vs {pool_tag}",
                    control_pool=ctrl_set,
                    bucket="sutva",
                    extra_meta={"control_pool": pool_tag, "era_window": win_name, "donor_city": "ALL_16_GB_AQ_DONORS", "trans_t": trans_t},
                )

    q_pre_ind = _q_slice("2016 Q1", "2019 Q1")
    q_post_ind = _q_slice("2021 Q4", "2025 Q2")
    for city_key, (ons_cd, city_lbl) in UK_AQ_DONOR_LA_CODES.items():
        _eval_and_record(
            experiment=f"donor_sutva_city_{city_key}",
            zone_group=city_key,
            treated_codes=[ons_cd],
            outcome="cars_diesel_private",
            keepership="Private",
            transform_type="log_level",
            policy_role="donor_sutva_individual_city",
            pre_q=q_pre_ind,
            post_q=q_post_ind,
            save_es=False,
            notes=f"{city_lbl} ({ons_cd}) individual donor SUTVA check (2021Q4-2025Q2 vs 2016Q1-2019Q1)",
            bucket="sutva",
            extra_meta={"control_pool": "all_purified_gb", "era_window": "w2_w3_post_2021q4_2025q2", "donor_city": city_lbl, "trans_t": "log_level"},
        )

    print(f"[fleet_uk] Dispatching {len(pending_jobs)} UK SDID jobs across {max_workers} worker processes...", flush=True)
    results_ordered: list[
        tuple[int, str, dict[str, Any], list[dict[str, Any]], bool, dict[str, Any], tuple[np.ndarray, np.ndarray] | None]
    ] = []
    if max_workers <= 1:
        for job in pending_jobs:
            results_ordered.append(_exec_uk_sdid_job(job))
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as pool:
            done_cnt = 0
            for res in pool.map(_exec_uk_sdid_job, pending_jobs):
                results_ordered.append(res)
                done_cnt += 1
                if done_cnt % 40 == 0 or done_cnt == len(pending_jobs):
                    print(f"[fleet_uk] Completed {done_cnt}/{len(pending_jobs)} UK SDID jobs...", flush=True)

    results_ordered.sort(key=lambda x: x[0])
    sdid_rows: list[dict[str, Any]] = []
    es_rows: list[dict[str, Any]] = []
    sutva_rows: list[dict[str, Any]] = []
    caz_slot_placebos: dict[tuple[str, str], tuple[dict[str, float], dict[str, float]]] = {}

    for _, bucket, rec, traj, save_es, extra, pl_pack in results_ordered:
        if save_es and traj:
            es_rows.extend(traj)
        if pl_pack is not None and "used_co" in extra:
            p_arr, p_rmspe_arr = pl_pack
            used_co_list = extra["used_co"]
            caz_slot_placebos[(str(rec["zone_group"]), str(rec["outcome"]))] = (
                {d: float(v) for d, v in zip(used_co_list, p_arr)},
                {d: float(v) for d, v in zip(used_co_list, p_rmspe_arr)},
            )
        if bucket == "main":
            sdid_rows.append(rec)
        else:
            ub_inflow_pct = max(0.0, float(rec["ci_high_pct"]))
            rec["control_pool"] = extra["control_pool"]
            rec["era_window"] = extra["era_window"]
            rec["donor_city"] = extra["donor_city"]
            rec["implied_donor_no2_bias_upper_pct"] = (
                round(0.25 * ub_inflow_pct, 3) if extra["trans_t"] == "log_level" else np.nan
            )
            sutva_rows.append(rec)

    # Pooled summary rows for Car-Targeting UK CAZ/LEZ (Birmingham, Bristol, Glasgow) vs Commercial-Only (Bath, Portsmouth, Bradford, Tyneside, Sheffield)
    # Inference uses exact K-distinct-donor cohort Ferman-Pinto permutation (B=2000) preserving cross-slot donor correlation.
    sdid_df = pd.DataFrame(sdid_rows)
    for pool_label, caz_ids in [
        ("pooled_uk_caz_class_d_glasgow_car_targeting", ["caz_birmingham", "caz_bristol", "lez_glasgow"]),
        ("pooled_uk_caz_class_bc_commercial_only", ["caz_bath", "caz_portsmouth", "caz_bradford", "caz_tyneside", "caz_sheffield"]),
    ]:
        for out_k in ["cars_diesel_private", "cars_petrol_private", "lgv_diesel_total", "cars_bev_private"]:
            ordered_sub_rows = []
            slot_tau_dicts: list[dict[str, float]] = []
            slot_rmspe_dicts: list[dict[str, float]] = []
            for cid in caz_ids:
                m = sdid_df[(sdid_df["zone_group"] == cid) & (sdid_df["outcome"] == out_k)]
                if not m.empty and (cid, out_k) in caz_slot_placebos:
                    ordered_sub_rows.append(m.iloc[0])
                    td, rd = caz_slot_placebos[(cid, out_k)]
                    slot_tau_dicts.append(td)
                    slot_rmspe_dicts.append(rd)
            if not ordered_sub_rows:
                continue
            sub = pd.DataFrame(ordered_sub_rows)
            fp_pool = compute_pooled_caz_cohort_fp_permutation(
                treated_taus=sub["tau_sdid"].to_numpy(dtype=float),
                treated_pre_rmspes=sub["pre_rmspe_sdid"].to_numpy(dtype=float),
                slot_placebo_taus_by_donor=slot_tau_dicts,
                slot_placebo_rmspes_by_donor=slot_rmspe_dicts,
                n_perm=2000,
                seed=20260428,
            )
            mean_tau = float(fp_pool["tau_pooled"])
            se_fp_pool = float(fp_pool["se_fp"])
            ci_lo = float(fp_pool["ci_low"])
            ci_hi = float(fp_pool["ci_high"])
            sdid_rows.append({
                "experiment": pool_label,
                "zone_group": pool_label,
                "outcome": out_k,
                "keepership": str(sub["keepership"].iloc[0]),
                "transform": "log_level",
                "policy_role": str(sub["policy_role"].iloc[0]),
                "pre_start": str(sub["pre_start"].min()),
                "pre_end": str(sub["pre_end"].max()),
                "post_start": str(sub["post_start"].min()),
                "post_end": str(sub["post_end"].max()),
                "t_pre": int(round(sub["t_pre"].mean())),
                "t_post": int(round(sub["t_post"].mean())),
                "n_donors": int(fp_pool["n_common_donors"]),
                "n_hq_screened": int(round(sub["n_hq_screened"].mean())),
                "tau_sdid": round(mean_tau, 6),
                "tau_did": round(float(sub["tau_did"].mean()), 6),
                "tau_sc": round(float(sub["tau_sc"].mean()), 6),
                "pct_effect": round(100.0 * (np.exp(mean_tau) - 1.0), 3),
                "se_fp": round(se_fp_pool, 6),
                "p_fp_perm": round(float(fp_pool["p_fp_perm"]), 5),
                "p_fp_t": round(float(fp_pool["p_fp_t"]), 5),
                "ci_low": round(ci_lo, 6),
                "ci_high": round(ci_hi, 6),
                "ci_low_pct": round(100.0 * (np.exp(ci_lo) - 1.0), 3),
                "ci_high_pct": round(100.0 * (np.exp(ci_hi) - 1.0), 3),
                "p_cwz": np.nan,
                "mde_80_log": round(2.80 * se_fp_pool, 6),
                "mde_80_pct": round(100.0 * (np.exp(2.80 * se_fp_pool) - 1.0), 3),
                "pre_rmspe_sdid": round(float(fp_pool["cohort_rms_pre_rmspe"]), 6),
                "pre_rmspe_did": round(float(sub["pre_rmspe_did"].mean()), 6),
                "max_lambda_weight": round(float(sub["max_lambda_weight"].max()), 4),
                "eff_n_donors": round(float(sub["eff_n_donors"].mean()), 2),
                "honestdid_mbar_star": np.nan,
                "notes": (
                    f"Equal-weighted average across {len(sub)} UK zones ({','.join(caz_ids)}); "
                    f"exact K-distinct-donor cohort Ferman-Pinto permutation (B={fp_pool['n_perm']}, "
                    f"N_co={fp_pool['n_common_donors']})"
                ),
            })

    uk_sdid_df = pd.DataFrame(sdid_rows)
    uk_es_df = pd.DataFrame(es_rows)
    sutva_df = pd.DataFrame(sutva_rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    uk_sdid_df.to_csv(output_dir / "fleet_turnover_uk_sdid.csv", index=False)
    uk_es_df.to_csv(output_dir / "fleet_turnover_uk_event_study.csv", index=False)
    sutva_df.to_csv(output_dir / "fleet_donor_sutva_test.csv", index=False)
    print(
        f"[fleet_uk] Saved fleet_turnover_uk_sdid.csv ({len(uk_sdid_df)} rows), "
        f"fleet_turnover_uk_event_study.csv ({len(uk_es_df)} rows), "
        f"fleet_donor_sutva_test.csv ({len(sutva_df)} rows).",
        flush=True,
    )
    return uk_sdid_df, uk_es_df, sutva_df


# ---------------------------------------------------------------------------
# Component 3: France SDES Communal Crit'Air SDID (PARC_2011..PARC_2024)
# ---------------------------------------------------------------------------


def _fetch_fr_commune_centroids_92_93_94(cache_dir: Path) -> dict[str, tuple[float, float]]:
    """Fetch & cache Petite Couronne (Depts 92/93/94) commune centroids from open Etalab geo.api.gouv.fr."""
    cache_p = cache_dir / "fr_communes_92_93_94_centroids.json"
    if cache_p.exists():
        raw = json.loads(cache_p.read_text(encoding="utf-8"))
        return {k: (float(v[0]), float(v[1])) for k, v in raw.items()}

    out: dict[str, list[float]] = {}
    for dept in ("92", "93", "94"):
        url = f"https://geo.api.gouv.fr/departements/{dept}/communes?fields=code,nom,centre&format=json"
        r = requests.get(url, headers=HDR, timeout=30)
        r.raise_for_status()
        for item in r.json():
            c = item.get("centre", {}).get("coordinates")
            if c and len(c) == 2:
                out[str(item["code"])] = [float(c[0]), float(c[1])]  # lon, lat
    cache_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return {k: (float(v[0]), float(v[1])) for k, v in out.items()}


def _classify_paris_a86_communes(cache_dir: Path) -> tuple[list[str], list[str]]:
    """Classify Depts 92/93/94 communes into Inside-A86 Annulus (~77) vs Outside-A86 Ring (~46)."""
    a86_candidates = [DATA_RAW_DIR / "lez" / "paris" / "paris_lez_clean.geojson"]
    cache_root = _shared_v2_cache_dir()
    if cache_root is not None:
        a86_candidates.append(cache_root / "lez_clean_snapshot" / "paris" / "paris_lez_clean.geojson")
    a86_p = next((p for p in a86_candidates if p.exists()), None)
    if a86_p is None:
        raise FileNotFoundError(f"Paris A86 clean polygon not found in {a86_candidates}")

    gj = json.loads(a86_p.read_text(encoding="utf-8"))
    feats = gj["features"] if gj.get("type") == "FeatureCollection" else [{"geometry": gj}]
    a86_poly = unary_union([shape(f["geometry"]).buffer(0) for f in feats if f.get("geometry")]).buffer(0)

    centroids = _fetch_fr_commune_centroids_92_93_94(cache_dir)
    inside_a86: list[str] = []
    outside_a86: list[str] = []
    for code, (lon, lat) in sorted(centroids.items()):
        if a86_poly.contains(Point(lon, lat)):
            inside_a86.append(code)
        else:
            outside_a86.append(code)
    return inside_a86, outside_a86


def _fetch_sdes_communes_dido(commune_codes: list[str], cache_path: Path) -> pd.DataFrame:
    """Fetch & cache SDES communal Crit'Air CSV via DiDo API in clean batches."""
    if cache_path.exists() and cache_path.stat().st_size > 1000:
        return pd.read_csv(cache_path, sep=";", low_memory=False)

    frames: list[pd.DataFrame] = []
    batch_size = 20
    for i in range(0, len(commune_codes), batch_size):
        batch = commune_codes[i : i + batch_size]
        params = {
            "millesime": FR_DIDO_MILLESIME,
            "withColumnName": "true",
            "withColumnDescription": "false",
            "COMMUNE_CODE": f"in:{','.join(batch)}",
        }
        r = requests.get(FR_DIDO_URL, params=params, headers=HDR, timeout=60)
        r.raise_for_status()
        df_b = pd.read_csv(io.StringIO(r.text), sep=";", low_memory=False)
        frames.append(df_b)
    combined = pd.concat(frames, ignore_index=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(cache_path, sep=";", index=False)
    return combined


def _aggregate_sdes_commune_series(
    df: pd.DataFrame,
    years: list[int],
    groupe: str = "VP",
    statut: str = "Particulier",
) -> dict[str, pd.DataFrame]:
    """Aggregate SDES rows to commune x year matrices for Crit'Air policy cohorts."""
    sub = df[
        (df["GROUPE"].astype(str).str.strip() == groupe)
        & (df["STATUT_UTILISATEUR"].astype(str).str.strip() == statut)
    ].copy()
    sub["COMMUNE_CODE"] = sub["COMMUNE_CODE"].astype(str).str.strip()
    sub["CRIT_AIR"] = sub["CRIT_AIR"].astype(str).str.strip()
    sub["CARBURANT"] = sub["CARBURANT"].astype(str).str.strip()
    yr_cols = [f"PARC_{y}" for y in years]
    for yc in yr_cols:
        sub[yc] = pd.to_numeric(sub[yc], errors="coerce").fillna(0.0)

    is_ca5_nc = sub["CRIT_AIR"].isin({"Crit'Air 5", "Non classé"})
    is_ca4_only = sub["CRIT_AIR"] == "Crit'Air 4"
    is_ca4_plus = sub["CRIT_AIR"].isin({"Crit'Air 4", "Crit'Air 5", "Non classé"})
    is_petrol_ca12 = (
        sub["CARBURANT"].str.lower().str.contains("essence", na=False)
        & sub["CRIT_AIR"].isin({"Crit'Air 1", "Crit'Air 2"})
    )
    is_diesel_all = sub["CARBURANT"].str.lower().str.contains("diesel|gazole", na=False)
    is_ev = (sub["CRIT_AIR"] == "Crit'Air E") | sub["CARBURANT"].str.lower().str.contains("electr|électr", na=False)

    masks = {
        "ca5_nc_vp": is_ca5_nc,
        "ca4_only_vp": is_ca4_only,
        "ca4_ca5_nc_vp": is_ca4_plus,
        "petrol_ca1_ca2_vp_placebo": is_petrol_ca12,
        "diesel_total_vp": is_diesel_all,
        "ev_vp": is_ev,
    }
    return {
        name: sub.loc[m].groupby("COMMUNE_CODE")[yr_cols].sum()
        for name, m in masks.items()
    }


def run_fr_sdes_fleet_pipeline(
    cache_dir: Path = FLEET_CACHE_DIR,
    output_dir: Path = OUTPUT_TABLES_DIR,
) -> pd.DataFrame:
    """Run Component 3: France SDES Communal Crit'Air SDID (PARC_2011..PARC_2024)."""
    years = list(range(2011, 2025))  # Truncate strictly at PARC_2024 (pre-2025 vigilance ZFE!)
    yr_cols = [f"PARC_{y}" for y in years]

    print("[fleet_fr] Classifying Paris A86 annulus vs. outside-A86 Petite Couronne communes...")
    a86_inside, a86_outside = _classify_paris_a86_communes(cache_dir)
    print(f"[fleet_fr] Petite Couronne split: inside_A86={len(a86_inside)}, outside_A86={len(a86_outside)}.")

    # Fetch Lyon 4 suburban ZFE communes + 11 AQ FR donors + 50 extra non-ZFE urban FR communes
    all_fetch_codes = sorted(
        set(LYON_ZFE_SUBURB_CODES.keys())
        | set(FR_AQ_DONOR_COMMUNES.keys())
        | set(FR_EXTRA_NON_ZFE_URBAN_COMMUNES.keys())
    )
    dido_cache = cache_dir / "sdes_fr_urban_donors_and_lyon.csv"
    print(f"[fleet_fr] Loading/fetching {len(all_fetch_codes)} FR communes from SDES DiDo (PARC_2011..PARC_2024)...")
    df_dido = _fetch_sdes_communes_dido(all_fetch_codes, dido_cache)

    cached_frames = [
        pd.read_csv(cache_dir / fn, sep=";", low_memory=False)
        for fn in ["sdes_paris_all75.csv", "sdes_dept92.csv", "sdes_dept93.csv", "sdes_dept94.csv", "sdes_lyon_arr.csv"]
    ]
    df_all = pd.concat(cached_frames + [df_dido], ignore_index=True)

    # Primary: Particulier VP
    vp_mats = _aggregate_sdes_commune_series(df_all, years, groupe="VP", statut="Particulier")
    # Companion: Professionel VUL (light commercial vans)
    vul_mats = _aggregate_sdes_commune_series(df_all, years, groupe="VUL", statut="Professionel")

    paris_75_codes = [f"751{i:02d}" for i in range(1, 21)]
    lyon_zfe5_codes = list(LYON_ZFE_ARR_CODES) + list(LYON_ZFE_SUBURB_CODES.keys())
    aq_donor_codes = sorted(FR_AQ_DONOR_COMMUNES.keys())
    extra_donor_codes = sorted(FR_EXTRA_NON_ZFE_URBAN_COMMUNES.keys())
    all_fr_donor_codes = sorted(set(aq_donor_codes) | set(extra_donor_codes))

    def _run_fr_sdid(
        experiment: str,
        zone_group: str,
        treated_codes: list[str],
        donor_codes: list[str],
        mat: pd.DataFrame,
        outcome: str,
        statut_lbl: str,
        policy_role: str,
        pre_years: list[int],
        post_years: list[int],
        notes: str,
    ) -> dict[str, Any] | None:
        tr_pres = [c for c in treated_codes if c in mat.index]
        if not tr_pres:
            return None
        tr_vals = mat.loc[tr_pres, yr_cols].sum(axis=0).to_numpy(dtype=float)
        if np.any(tr_vals <= 0):
            return None
        y_tr_all = np.log(tr_vals)

        co_list: list[np.ndarray] = []
        used_co: list[str] = []
        for c in donor_codes:
            if c in set(treated_codes) or c not in mat.index:
                continue
            v = mat.loc[c, yr_cols].to_numpy(dtype=float)
            if np.all(np.isfinite(v)) and np.all(v > 0):
                co_list.append(np.log(v))
                used_co.append(c)
        if len(used_co) < 10:
            return None
        Y_co_all = np.vstack(co_list)

        y_to_i = {y: i for i, y in enumerate(years)}
        pre_idx = [y_to_i[y] for y in pre_years]
        post_idx = [y_to_i[y] for y in post_years]
        sel_idx = pre_idx + post_idx
        T_tot = len(sel_idx)

        sd = run_sdid_inference(
            Y_co=Y_co_all[:, sel_idx],
            y_tr=y_tr_all[sel_idx],
            t_pre=len(pre_idx),
            honestdid_block_months=1,
        )
        tau = float(sd.tau_sdid)
        ci_lo = float(sd.ci_low_fp_perm) if (sd.perm_ci_95_achievable and np.isfinite(sd.ci_low_fp_perm)) else float(sd.ci_low_fp)
        ci_hi = float(sd.ci_high_fp_perm) if (sd.perm_ci_95_achievable and np.isfinite(sd.ci_high_fp_perm)) else float(sd.ci_high_fp)
        return {
            "experiment": experiment,
            "zone_group": zone_group,
            "outcome": outcome,
            "statut_utilisateur": statut_lbl,
            "policy_role": policy_role,
            "pre_start_year": pre_years[0],
            "pre_end_year": pre_years[-1],
            "post_start_year": post_years[0],
            "post_end_year": post_years[-1],
            "t_pre": len(pre_idx),
            "t_post": len(post_idx),
            "n_treated_communes": len(tr_pres),
            "n_donors": len(used_co),
            "tau_sdid_log": round(tau, 6),
            "tau_did_log": round(float(sd.tau_did), 6),
            "tau_sc_log": round(float(sd.tau_sc), 6),
            "pct_effect": round(100.0 * (np.exp(tau) - 1.0), 3),
            "se_fp_log": round(float(sd.se_fp), 6),
            "p_fp_perm": round(float(sd.p_fp_perm), 5),
            "p_fp_t": round(float(sd.p_fp_t), 5),
            "ci_low_pct": round(100.0 * (np.exp(ci_lo) - 1.0), 3),
            "ci_high_pct": round(100.0 * (np.exp(ci_hi) - 1.0), 3),
            "p_cwz": round(float(sd.p_conformal_cwz), 5) if (T_tot >= 10 and np.isfinite(sd.p_conformal_cwz)) else np.nan,
            "pre_rmspe_sdid": round(float(sd.pre_rmspe_sdid), 6),
            "max_lambda_weight": round(float(sd.max_lambda_weight), 4),
            "eff_n_donors": round(float(1.0 / max(np.sum(sd.omega ** 2), 1e-12)), 2),
            "honestdid_mbar_star": round(float(sd.honestdid_mbar_breakdown), 3) if np.isfinite(sd.honestdid_mbar_breakdown) else np.nan,
            "notes": notes,
        }

    fr_specs: list[tuple[str, str, list[str], list[str], str, str, list[int], list[int], str]] = [
        # 1. Paris Intra-Muros 2017-07 CA5+NC (PARC_2011..2017 pre -> 2018..2020 & 2018..2024 post)
        ("paris_intramuros_2017_ca5_nc", "paris_intramuros", paris_75_codes, all_fr_donor_codes,
         "ca5_nc_vp", "targeted_ca5_nc", list(range(2011, 2018)), list(range(2018, 2021)),
         "Paris intra-muros (75101-75120) Jul 2017 Crit'Air 5/NC ban; pre=2011-2017, post=2018-2020"),
        ("paris_intramuros_2017_petrol_placebo", "paris_intramuros", paris_75_codes, all_fr_donor_codes,
         "petrol_ca1_ca2_vp_placebo", "placebo_compliant_petrol_ca12", list(range(2011, 2018)), list(range(2018, 2021)),
         "Compliant Crit'Air 1+2 Petrol VP placebo in Paris intra-muros (2018-2020)"),
        # 2. Paris Intra-Muros 2019-07 CA4-ONLY
        ("paris_intramuros_2019_ca4_only", "paris_intramuros", paris_75_codes, all_fr_donor_codes,
         "ca4_only_vp", "targeted_ca4_only", list(range(2011, 2020)), list(range(2020, 2025)),
         "Paris intra-muros Jul 2019 Crit'Air 4 ban; pre=2011-2019, post=2020-2024"),
        # 3. Paris A86 Annulus (77 communes): STRICT SPLIT 2019-07 CA5+NC vs 2021-06 CA4-ONLY!
        ("paris_a86_annulus_2019_ca5_nc", "paris_a86_annulus", a86_inside, all_fr_donor_codes,
         "ca5_nc_vp", "targeted_a86_2019_ca5_nc", list(range(2011, 2020)), list(range(2020, 2025)),
         "Paris A86 annulus Jul 2019 CA5+NC ban (pre=2011-2019; captures PARC_2020 drop)"),
        ("paris_a86_annulus_2019_petrol_placebo", "paris_a86_annulus", a86_inside, all_fr_donor_codes,
         "petrol_ca1_ca2_vp_placebo", "placebo_compliant_petrol_ca12", list(range(2011, 2020)), list(range(2020, 2025)),
         "Compliant Crit'Air 1+2 Petrol VP placebo in Paris A86 annulus (2020-2024)"),
        ("paris_a86_annulus_2021_ca4_only", "paris_a86_annulus", a86_inside, all_fr_donor_codes,
         "ca4_only_vp", "targeted_a86_2021_ca4_only", list(range(2011, 2022)), list(range(2022, 2025)),
         "Paris A86 annulus Jun 2021 CA4-ONLY ban (primary T_pre=2011-2021, T_post=2022-2024)"),
        ("paris_a86_annulus_2021_ca4_only_pre2019_sens", "paris_a86_annulus", a86_inside, all_fr_donor_codes,
         "ca4_only_vp", "targeted_a86_2021_ca4_sens", list(range(2011, 2020)), list(range(2022, 2025)),
         "Paris A86 annulus Jun 2021 CA4-ONLY sensitivity excl. 2020-2021 anticipation (T_pre=2011-2019)"),
        ("paris_a86_annulus_2021_petrol_placebo", "paris_a86_annulus", a86_inside, all_fr_donor_codes,
         "petrol_ca1_ca2_vp_placebo", "placebo_compliant_petrol_ca12", list(range(2011, 2022)), list(range(2022, 2025)),
         "Compliant Crit'Air 1+2 Petrol VP placebo in Paris A86 annulus (2022-2024)"),
        ("paris_a86_annulus_2021_diesel_total", "paris_a86_annulus", a86_inside, all_fr_donor_codes,
         "diesel_total_vp", "all_diesel_vp_a86", list(range(2011, 2022)), list(range(2022, 2025)),
         "All Private Diesel VP in Paris A86 annulus (2022-2024)"),
        ("paris_a86_full_2021_ca4_only", "paris_a86_full", paris_75_codes + a86_inside, all_fr_donor_codes,
         "ca4_only_vp", "targeted_a86_full_ca4", list(range(2011, 2022)), list(range(2022, 2025)),
         "Full Grand Paris A86 (Paris 75 + annulus) Jun 2021 CA4-ONLY (T_pre=2011-2021)"),
        # 4. Outside-A86 Petite Couronne Ring Spillover Test
        ("paris_outside_a86_ring_2019_ca5_nc", "paris_outside_a86_ring", a86_outside, all_fr_donor_codes,
         "ca5_nc_vp", "spillover_ring_ca5_nc", list(range(2011, 2020)), list(range(2020, 2025)),
         "Petite Couronne communes outside A86 ring spillover check (CA5+NC 2020-2024)"),
        ("paris_outside_a86_ring_2021_ca4_only", "paris_outside_a86_ring", a86_outside, all_fr_donor_codes,
         "ca4_only_vp", "spillover_ring_ca4_only", list(range(2011, 2022)), list(range(2022, 2025)),
         "Petite Couronne communes outside A86 ring spillover check (CA4-ONLY 2022-2024)"),
        # 5. Lyon ZFE-m Exact 5 Communes (Sep 2022 CA5+NC VP launch)
        ("lyon_zfe5_2022_ca5_nc", "lyon_zfe5", lyon_zfe5_codes, all_fr_donor_codes,
         "ca5_nc_vp", "targeted_lyon_2022_ca5_nc", list(range(2011, 2023)), [2023, 2024],
         "Lyon exact 5 ZFE communes Sep 2022 CA5+NC VP ban (T_pre=2011-2022, T_post=2023-2024)"),
        ("lyon_zfe5_2022_ca5_nc_pre2021_sens", "lyon_zfe5", lyon_zfe5_codes, all_fr_donor_codes,
         "ca5_nc_vp", "targeted_lyon_2022_ca5_sens", list(range(2011, 2022)), [2023, 2024],
         "Lyon exact 5 ZFE communes sensitivity excl. 2022 anticipation (T_pre=2011-2021)"),
        ("lyon_zfe5_2022_petrol_placebo", "lyon_zfe5", lyon_zfe5_codes, all_fr_donor_codes,
         "petrol_ca1_ca2_vp_placebo", "placebo_compliant_petrol_ca12", list(range(2011, 2023)), [2023, 2024],
         "Compliant Crit'Air 1+2 Petrol VP placebo in Lyon 5 ZFE communes (2023-2024)"),
        # 6. FR AQ Donor SUTVA Test (11 AQ FR donor communes vs ~50 extra non-ZFE urban FR communes)
        ("fr_11_aq_donors_sutva_ca5_nc", "fr_11_aq_donors", aq_donor_codes, extra_donor_codes,
         "ca5_nc_vp", "donor_sutva_test", list(range(2011, 2020)), list(range(2020, 2025)),
         "11 AQ-matched FR donors vs non-ZFE urban FR communes (CA5+NC SUTVA test 2020-2024)"),
        ("fr_11_aq_donors_sutva_ca4_only", "fr_11_aq_donors", aq_donor_codes, extra_donor_codes,
         "ca4_only_vp", "donor_sutva_test", list(range(2011, 2022)), list(range(2022, 2025)),
         "11 AQ-matched FR donors vs non-ZFE urban FR communes (CA4-ONLY SUTVA test 2022-2024)"),
    ]

    fr_rows: list[dict[str, Any]] = []
    for exp, zg, tr_c, co_c, out_k, role, pre_y, post_y, note in fr_specs:
        rec = _run_fr_sdid(exp, zg, tr_c, co_c, vp_mats[out_k], out_k, "Particulier", role, pre_y, post_y, note)
        if rec is not None:
            fr_rows.append(rec)

    # Companion Professionel VUL check for Paris A86 2021 CA4 & Lyon 2020/2022 VUL ZFE
    for exp, zg, tr_c, out_k, pre_y, post_y, note in [
        ("paris_a86_annulus_2021_ca4_vul_pro", "paris_a86_annulus", a86_inside, "ca4_only_vp",
         list(range(2011, 2022)), list(range(2022, 2025)),
         "Companion Professionel VUL (vans) Crit'Air 4 in Paris A86 annulus"),
        ("lyon_zfe5_2020_ca4_vul_pro", "lyon_zfe5", lyon_zfe5_codes, "ca4_ca5_nc_vp",
         list(range(2011, 2020)), list(range(2020, 2025)),
         "Companion Professionel VUL (vans) Jan 2020 Lyon ZFE Crit'Air 4+5+NC ban"),
    ]:
        rec = _run_fr_sdid(
            exp, zg, tr_c, all_fr_donor_codes, vul_mats[out_k],
            out_k.replace("_vp", "_vul"), "Professionel", "commercial_vul_companion", pre_y, post_y, note
        )
        if rec is not None:
            fr_rows.append(rec)

    fr_df = pd.DataFrame(fr_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    fr_df.to_csv(output_dir / "fleet_turnover_fr_sdes_sdid.csv", index=False)
    print(f"[fleet_fr] Saved fleet_turnover_fr_sdes_sdid.csv ({len(fr_df)} rows).")
    return fr_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Components 1 & 3: UK DfT & FR SDES Fleet Turnover SDID")
    parser.add_argument("--skip-uk", action="store_true")
    parser.add_argument("--skip-fr", action="store_true")
    parser.add_argument("--max-workers", type=int, default=16)
    args = parser.parse_args()

    if not args.skip_uk:
        run_uk_dft_fleet_pipeline(max_workers=args.max_workers)
    if not args.skip_fr:
        run_fr_sdes_fleet_pipeline()


if __name__ == "__main__":
    main()
