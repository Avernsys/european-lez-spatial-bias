"""Open Boundary Loop Traffic Count Triangulation (Milestone M5 / Peer-Review Revision).

Tests whether physical vehicle flows shifted across LEZ/ULEZ perimeter links alongside air-quality
changes using zero-auth open government traffic feeds verified in docs/LITERATURE_NOTES.md:
  1. London: UK DfT Road Traffic Counts AADF (`https://roadtraffic.dft.gov.uk/api/average-annual-daily-flow`,
     OGL v3.0) — annual count points across Greater London + Home Counties (2018–2025),
     disaggregated by `estimation_method_detailed` (`Automatic counter` vs `Manual count`,
     strictly excluding `"Dependent on a neighbouring ... link"` from directly counted slices),
     separating ULEZ-targeted classes (`cars_and_taxis`, `lgvs`) from `hgvs_2_rigid_axle`
     (manual-count reclassification diagnostic) and `3+ axle HGVs` (non-ULEZ, Mar 2021 LEZ).
     Uses 2-period Fixed-Effects PPML clustered at H3 resolution 6 (eliminating v_pre-weighted
     log-diff OLS regression-to-the-mean bias) and unified `count_point_id` coordinate
     deduplication shared with `src/robustness_extensions.py`.
  2. Paris: Ville de Paris `comptages-routiers-permanents` (opendata.paris.fr API v2.1) —
     check rolling/historical availability along Périphérique / inner arterials.
  3. Netherlands: NDW Dexter historical archive requires account -> logged transparently as BLOCKED.

Headline specification :
  - `automatic_counter_continuous`: restricts to links with direct `"Automatic counter"`
    observations in EVERY calendar year of the estimation window `[pre_year, post_year]`
    (zero intervening manual counts or estimated gap years). Endpoint-only
    `automatic_counter_both_years` is retained only as a non-headline audit slice because
    intervening manual counts re-benchmark DfT vehicle-class shares.

Outputs:
  - outputs/tables/traffic_triangulation.csv
  - outputs/tables/traffic_dft_reclassification_audit.csv
  - outputs/tables/traffic_continuous_split_audit.csv
  - outputs/tables/traffic_dft_gap_year_metadata_audit.csv
  - outputs/tables/london_multiwave_traffic_dft.csv
  - outputs/figures/traffic_triangulation.png

Usage:
    .venv/bin/python -m src.traffic_counts
"""

from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path
from typing import Any

import geopandas as gpd
import h3
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import statsmodels.api as sm
from scipy import stats
from shapely.ops import unary_union

from src.fetch_policies import load_city_lez_polygon
from src.london_multiwave import ensure_london_wave_polygons

matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = REPO_ROOT / "data" / "raw"
OUTPUT_TABLES_DIR = REPO_ROOT / "outputs" / "tables"
OUTPUT_FIGURES_DIR = REPO_ROOT / "outputs" / "figures"

HDR = {"User-Agent": "AvernsysLabsResearch/0.1 (academic-lez-study)"}

DFT_AADF_API = "https://roadtraffic.dft.gov.uk/api/average-annual-daily-flow"
DFT_REGIONS_LONDON_CSV = "https://storage.googleapis.com/dft-statistics/road-traffic/downloads/aadf/region_id/dft_aadf_region_id_6.csv"
DFT_REGIONS_SE_CSV = "https://storage.googleapis.com/dft-statistics/road-traffic/downloads/aadf/region_id/dft_aadf_region_id_9.csv"
DFT_REGIONS_EE_CSV = "https://storage.googleapis.com/dft-statistics/road-traffic/downloads/aadf/region_id/dft_aadf_region_id_7.csv"

HGV_3PLUS_COLS: tuple[str, ...] = (
    "hgvs_3_rigid_axle",
    "hgvs_4_or_more_rigid_axle",
    "hgvs_3_or_4_articulated_axle",
    "hgvs_5_articulated_axle",
    "hgvs_6_articulated_axle",
)

# Primary ULEZ-targeted classes (cars/taxis and LGVs <= 3.5 t) come first;
# HGVs (> 3.5 t) are separated into 3+ axle (true heavy trucks, regulated by Mar 2021 LEZ)
# and 2-axle rigid (manual-count 2023->2024 reclassification diagnostic).
DFT_VEHICLE_CLASSES: list[tuple[str, str, str]] = [
    ("cars_and_taxis", "cars_and_taxis", "primary_ulez_target"),
    ("lgvs", "lgv_vans", "primary_ulez_target"),
    ("all_motor_vehicles", "all_motor_vehicles", "aggregate"),
    ("hgvs_3plus_axle", "hgv_3plus_axle", "non_ulez_lez_regulated"),
    ("hgvs_2_rigid_axle", "hgv_2_rigid_axle", "reclassification_artifact_diagnostic"),
    ("all_hgvs", "hgv_trucks", "non_ulez_lez_regulated_total"),
]

# Headline DfT traffic slice : strictly continuous automatic counters across
# every calendar year in [pre_year, post_year] with zero intervening method changes.
HEADLINE_DFT_SLICE: str = "automatic_counter_continuous"

DFT_STATIC_METADATA_COLS: tuple[str, ...] = (
    "road_name",
    "road_type",
    "local_authority_name",
    "start_junction_road_name",
    "end_junction_road_name",
    "easting",
    "northing",
    "latitude",
    "longitude",
    "link_length_km",
    "link_length_miles",
)


def _fetch_london_dft_aadf() -> tuple[pd.DataFrame, str]:
    """Download UK DfT AADF traffic count CSVs for London + South East + East of England."""
    t_dir = DATA_RAW_DIR / "traffic" / "london"
    t_dir.mkdir(parents=True, exist_ok=True)

    frames: list[pd.DataFrame] = []
    sources_used: list[str] = []
    for tag, url in [
        ("london_r6", DFT_REGIONS_LONDON_CSV),
        ("southeast_r9", DFT_REGIONS_SE_CSV),
        ("east_r7", DFT_REGIONS_EE_CSV),
    ]:
        local_p = t_dir / f"{tag}.csv"
        try:
            if not local_p.exists() or local_p.stat().st_size < 1000:
                print(f"[traffic/london] Downloading UK DfT AADF ({tag})...")
                r = requests.get(url, headers=HDR, timeout=90)
                if r.status_code != 200:
                    print(f"  [traffic/london] {tag} returned HTTP {r.status_code}")
                    continue
                local_p.write_bytes(r.content)
            df = pd.read_csv(local_p, low_memory=False)
            frames.append(df)
            sources_used.append(tag)
        except Exception as exc:
            print(f"  [traffic/london] {tag} error: {exc}")

    if not frames:
        print("[traffic/london] Bulk CSVs unavailable; trying DfT REST API...")
        api_rows: list[dict[str, Any]] = []
        for yr in (2021, 2022, 2023, 2024):
            try:
                r = requests.get(
                    DFT_AADF_API,
                    params={"filter[region_id]": 6, "filter[year]": yr, "page[size]": 1000},
                    headers=HDR,
                    timeout=45,
                )
                if r.status_code == 200:
                    for item in r.json().get("data", []):
                        api_rows.append(item.get("attributes", item))
            except Exception:
                continue
        if api_rows:
            return pd.DataFrame(api_rows), "dft_rest_api_region6"
        return pd.DataFrame(), "BLOCKED"

    all_df = pd.concat(frames, ignore_index=True)
    return all_df, "dft_bulk_csv_" + "_".join(sources_used)


def log_pts_to_exact_pct(log_pts: float) -> float:
    """Convert 100 * ln(Y_1 / Y_0) log-point change to exact percentage change 100 * (exp(d) - 1)."""
    if not np.isfinite(log_pts):
        return float("nan")
    return float(100.0 * (np.exp(log_pts / 100.0) - 1.0))


def classify_dft_estimation_method(series: pd.Series) -> pd.Series:
    """Classify UK DfT `estimation_method_detailed` strictly, isolating neighbouring-link estimates.

    Returns one of:
      - `automatic_counter`: strictly direct `"Automatic counter"`
      - `manual_count`: strictly direct `"Manual count"`
      - `dependent_neighbouring_link`: `"Dependent on a neighbouring counted link"` or
        `"Dependent on an automatic counter on a neighbouring link"` (MUST be excluded from
        directly counted slices!)
      - `estimated_other`: `"Estimated using AADF from previous year on this link"` / other
    """
    s = series.fillna("").astype(str).str.strip().str.lower()
    out = np.full(len(s), "estimated_other", dtype=object)
    is_dep = s.str.contains("dependent on", regex=False) | s.str.contains("neighbouring", regex=False)
    is_auto = (s == "automatic counter") & (~is_dep)
    is_man = (s == "manual count") & (~is_dep)
    out[is_dep.to_numpy()] = "dependent_neighbouring_link"
    out[is_auto.to_numpy()] = "automatic_counter"
    out[is_man.to_numpy()] = "manual_count"
    return pd.Series(out, index=series.index, dtype="object")


def _compute_hgvs_3plus_axle(df: pd.DataFrame) -> pd.Series:
    """Compute 3+ axle HGVs (articulated + 3/4+ rigid) separate from 2-axle rigid HGVs."""
    present_3p = [c for c in HGV_3PLUS_COLS if c in df.columns]
    if len(present_3p) == len(HGV_3PLUS_COLS):
        vals = df[present_3p].apply(pd.to_numeric, errors="coerce")
        all_missing = vals.isna().all(axis=1)
        s = vals.fillna(0.0).sum(axis=1)
        return s.where(~all_missing, np.nan)
    if "all_hgvs" in df.columns and "hgvs_2_rigid_axle" in df.columns:
        all_h = pd.to_numeric(df["all_hgvs"], errors="coerce")
        h2 = pd.to_numeric(df["hgvs_2_rigid_axle"], errors="coerce")
        return (all_h - h2).clip(lower=0.0)
    return pd.Series(np.nan, index=df.index, dtype=float)


def prepare_london_dft_panel(
    df_raw: pd.DataFrame,
    max_dist_km: float = 15.0,
) -> pd.DataFrame:
    """Canonical UK DfT AADF preparation & unified `count_point_id` coordinate deduplication.

    Shared identically by `src/traffic_counts.py` and `src/robustness_extensions.py` so that
    every `count_point_id` receives the exact same coordinate (most recent official DfT geocoded
    year across the full dataset BEFORE any wave-specific year filtering), exact same ULEZ wave
    ring / distance assignment, and exact same H3 resolution-6 spatial cluster.
    """
    if df_raw.empty:
        return pd.DataFrame()

    df = df_raw.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    if "count_point_id" not in df.columns or "year" not in df.columns:
        return pd.DataFrame()

    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df = df.dropna(subset=["count_point_id", "year", "latitude", "longitude"]).copy()
    df["year"] = df["year"].astype(int)

    # Compute 3+ axle HGVs and clean estimation_method_detailed taxonomy
    df["hgvs_3plus_axle"] = _compute_hgvs_3plus_axle(df)
    if "estimation_method_detailed" in df.columns:
        df["est_method_clean"] = classify_dft_estimation_method(df["estimation_method_detailed"])
    elif "estimation_method" in df.columns:
        # Legacy fallback when detailed column is absent
        m_low = df["estimation_method"].fillna("").astype(str).str.strip().str.lower()
        df["est_method_clean"] = np.where(m_low == "counted", "manual_count", "estimated_other")
    else:
        df["est_method_clean"] = "estimated_other"

    # UNIFIED coordinate deduplication BEFORE year subsetting:
    # sort ascending by (count_point_id, year) and keep the latest official DfT coordinate.
    df_sorted = df.sort_values(["count_point_id", "year"], kind="mergesort")
    pts_unique = (
        df_sorted[["count_point_id", "latitude", "longitude"]]
        .drop_duplicates(subset=["count_point_id"], keep="last")
        .reset_index(drop=True)
    )

    # Load official GLA 2019 Central, 2021 Inner, and 2023 Outer ULEZ polygons (EPSG:27700)
    try:
        polys = ensure_london_wave_polygons()
        g_central = polys["central_2019"]
        g_inner = polys["inner_2021"]
        g_outer = polys["outer_2023"]
    except Exception:
        lez_gdf, _ = load_city_lez_polygon("london")
        g_outer = gpd.GeoSeries([unary_union(lez_gdf.geometry)], crs="EPSG:4326").to_crs(epsg=27700).iloc[0]
        g_central = g_outer.buffer(-1e9)  # empty geometry fallback
        g_inner = g_outer.buffer(-1e9)

    outer_boundary = g_outer.boundary
    gdf_pts = gpd.GeoDataFrame(
        pts_unique,
        geometry=gpd.points_from_xy(pts_unique["longitude"], pts_unique["latitude"]),
        crs="EPSG:4326",
    ).to_crs(epsg=27700)

    in_c = gdf_pts.geometry.within(g_central).to_numpy()
    in_i = gdf_pts.geometry.within(g_inner).to_numpy()
    in_o = gdf_pts.geometry.within(g_outer).to_numpy()
    # Enforce strict polygon nesting (prevents 1-m boundary sliver between inner_2021 and outer_2023)
    in_any_ulez = in_o | in_i | in_c
    d_out_km = gdf_pts.geometry.distance(outer_boundary).to_numpy() / 1000.0
    signed_out = np.where(in_any_ulez, -d_out_km, d_out_km)

    pts_unique["signed_dist_km"] = signed_out
    pts_unique["signed_dist_outer_km"] = signed_out
    pts_unique["wave_ring"] = np.where(
        in_c,
        "central_2019",
        np.where(
            in_i,
            "inner_2021",
            np.where(
                in_any_ulez,
                "outer_2023",
                np.where(
                    signed_out < 2.0,
                    "edge_0_2km",
                    np.where(
                        signed_out < 5.0,
                        "ring_2_5km",
                        np.where(
                            signed_out <= 15.0,
                            "outer_5_15km",
                            np.where(
                                signed_out <= 25.0,
                                "buffer_15_25km",
                                "regional_gt25km",
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )
    pts_unique["ring_group"] = np.where(
        in_any_ulez,
        "inside_ulez",
        np.where(
            signed_out < 2.0,
            "edge_0_2km",
            np.where(
                signed_out < 5.0,
                "ring_2_5km",
                np.where(
                    signed_out <= 15.0,
                    "outer_5_15km",
                    np.where(
                        signed_out <= 25.0,
                        "buffer_15_25km",
                        "regional_gt25km",
                    ),
                ),
            ),
        ),
    )
    pts_unique = pts_unique[pts_unique["signed_dist_km"] <= max_dist_km].copy()
    pts_unique["h3_cluster_r6"] = [
        h3.latlng_to_cell(lat, lon, 6)
        for lat, lon in zip(pts_unique["latitude"], pts_unique["longitude"])
    ]

    # Deduplicate (count_point_id, year) canonically before merging spatial assignments
    df_dedup = (
        df_sorted.drop_duplicates(subset=["count_point_id", "year"], keep="last")
        .drop(columns=["latitude", "longitude"])
        .merge(
            pts_unique[
                [
                    "count_point_id",
                    "latitude",
                    "longitude",
                    "signed_dist_km",
                    "signed_dist_outer_km",
                    "wave_ring",
                    "ring_group",
                    "h3_cluster_r6",
                ]
            ],
            on="count_point_id",
            how="inner",
        )
    )
    return df_dedup


WEBB_6PT_WEIGHTS: np.ndarray = np.array(
    [-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)],
    dtype=float,
)


def ppml_small_cluster_inference(
    y0_g: np.ndarray,
    y1_g: np.ndarray,
    cl_g: np.ndarray,
    y0_c: np.ndarray,
    y1_c: np.ndarray,
    cl_c: np.ndarray,
    beta_obs: float,
    t_cr1_obs: float,
    n_boot: int = 1999,
    n_perm: int = 1999,
    seed: int = 2026,
) -> dict[str, Any]:
    """Finite-sample small-cluster inference for 2-period FE-PPML when N_co <= 5 or G_co <= 5.

    Implements two complementary finite-sample procedures:
      1. Null-imposed Kline & Santos (2012, J. Econometrics) score wild cluster bootstrap
         with Webb (2023) 6-point weights (`p_webb_score_boot`), which reflects the exact
         small-control leverage under H0: beta = 0.
      2. Cluster-level randomization / permutation inference (`p_perm_cluster` on |beta|
         and `p_perm_studentized` on |t_CR1| per Chung & Romano 2013), enumerating all
         exact combinations when C(G_tot, G_co) <= 4000 and drawing `n_perm` without-
         replacement permutations otherwise.
    """
    n_cl_tr = int(len(pd.unique(cl_g)))
    n_cl_co = int(len(pd.unique(cl_c)))
    small_flag = bool((len(y0_c) <= 5) or (n_cl_co <= 5))

    nan_res = {
        "n_clusters_target": n_cl_tr,
        "n_clusters_control": n_cl_co,
        "small_control_flag": small_flag,
        "p_webb_score_boot": float("nan"),
        "p_perm_cluster": float("nan"),
        "p_perm_studentized": float("nan"),
        "n_perm_evaluated": 0,
        "n_perm_clusters": 0,
        "n_shared_h3_clusters": 0,
        "perm_is_exact": False,
    }
    if len(y0_g) < 2 or len(y0_c) < 2 or not np.isfinite(beta_obs):
        return nan_res

    s_g = y0_g + y1_g
    s_c = y0_c + y1_c
    tot_s = float(np.sum(s_g) + np.sum(s_c))
    tot_y1 = float(np.sum(y1_g) + np.sum(y1_c))
    if tot_s <= 0.0 or tot_y1 <= 0.0 or tot_y1 >= tot_s:
        return nan_res

    # 1. Null-imposed Kline & Santos (2012) Webb 6-point score wild cluster bootstrap
    p0 = tot_y1 / tot_s
    u0_g = y1_g - s_g * p0
    u0_c = y1_c - s_c * p0
    h0_g = float(np.sum(s_g) * p0 * (1.0 - p0))
    h0_c = float(np.sum(s_c) * p0 * (1.0 - p0))

    all_cl = np.concatenate([cl_g, cl_c])
    all_codes, all_uniques = pd.factorize(all_cl)
    G = len(all_uniques)

    p_webb = float("nan")
    if G >= 3 and h0_g > 0.0 and h0_c > 0.0:
        psi0_unit = np.concatenate([u0_g / h0_g, -u0_c / h0_c])
        psi0_cl = np.bincount(all_codes, weights=psi0_unit, minlength=G)
        s_obs = float(np.sum(psi0_cl))
        v_obs = (G / (G - 1.0)) * float(np.sum((psi0_cl - np.mean(psi0_cl)) ** 2))
        if v_obs > 1e-18:
            t_sc_obs = abs(s_obs) / np.sqrt(v_obs)
            rng_b = np.random.default_rng(seed)
            W = rng_b.choice(WEBB_6PT_WEIGHTS, size=(n_boot, G))
            wp = W * psi0_cl[None, :]
            s_b = wp.sum(axis=1)
            v_b = (G / (G - 1.0)) * np.sum((wp - wp.mean(axis=1, keepdims=True)) ** 2, axis=1)
            t_sc_b = np.abs(s_b) / np.sqrt(np.maximum(v_b, 1e-18))
            p_webb = float((1 + np.sum(t_sc_b >= t_sc_obs - 1e-12)) / (n_boot + 1))

    # 2. Cluster-level permutation / randomization test (exact when C(M, M_c) <= 4000).
    # Fix Major 3 H3 boundary-straddling bug: collapse strictly to unique H3 clusters so no
    # straddling hexagon is ever split into two independent pseudo-clusters.
    g_agg = pd.DataFrame({"cl": cl_g, "y0": y0_g, "y1": y1_g}).groupby("cl", as_index=False).sum()
    c_agg = pd.DataFrame({"cl": cl_c, "y0": y0_c, "y1": y1_c}).groupby("cl", as_index=False).sum()
    shared_cls = set(g_agg["cl"].tolist()) & set(c_agg["cl"].tolist())
    n_shared_cl = len(shared_cls)

    if n_shared_cl == 0:
        Y0 = np.concatenate([g_agg["y0"].to_numpy(dtype=float), c_agg["y0"].to_numpy(dtype=float)])
        Y1 = np.concatenate([g_agg["y1"].to_numpy(dtype=float), c_agg["y1"].to_numpy(dtype=float)])
        M = len(Y0)
        M_c = len(c_agg)
        b_obs_abs = abs(beta_obs)
        t_obs_abs = abs(t_cr1_obs) if np.isfinite(t_cr1_obs) else float("nan")
    else:
        # Assign each straddling H3 cluster strictly once to its majority-volume side,
        # preserving exact 1-to-1 unique H3 cluster count M == G without splitting hexagons.
        m_cl = g_agg.merge(c_agg, on="cl", how="outer", suffixes=("_g", "_c")).fillna(0.0)
        m_cl["y0_tot"] = m_cl["y0_g"] + m_cl["y0_c"]
        m_cl["y1_tot"] = m_cl["y1_g"] + m_cl["y1_c"]
        m_cl["s_g"] = m_cl["y0_g"] + m_cl["y1_g"]
        m_cl["s_c"] = m_cl["y0_c"] + m_cl["y1_c"]
        is_ctrl_cl = (m_cl["s_c"] > m_cl["s_g"]).to_numpy(dtype=bool)
        Y0 = m_cl["y0_tot"].to_numpy(dtype=float)
        Y1 = m_cl["y1_tot"].to_numpy(dtype=float)
        M = len(Y0)
        M_c = int(np.sum(is_ctrl_cl))
        obs_c0 = float(np.sum(Y0[is_ctrl_cl]))
        obs_c1 = float(np.sum(Y1[is_ctrl_cl]))
        obs_g0 = float(np.sum(Y0[~is_ctrl_cl]))
        obs_g1 = float(np.sum(Y1[~is_ctrl_cl]))
        if obs_c0 > 0.0 and obs_c1 > 0.0 and obs_g0 > 0.0 and obs_g1 > 0.0:
            b_cl = float(np.log(obs_g1 / obs_g0) - np.log(obs_c1 / obs_c0))
            b_obs_abs = abs(b_cl)
            S_obs = Y0 + Y1
            pg_o = obs_g1 / (obs_g0 + obs_g1)
            pc_o = obs_c1 / (obs_c0 + obs_c1)
            hg_o = (obs_g0 + obs_g1) * pg_o * (1.0 - pg_o)
            hc_o = (obs_c0 + obs_c1) * pc_o * (1.0 - pc_o)
            psi_o = np.where(is_ctrl_cl, -(Y1 - S_obs * pc_o) / hc_o, (Y1 - S_obs * pg_o) / hg_o)
            se_o = float(np.sqrt((M / max(1.0, M - 1.0)) * np.sum(psi_o ** 2)))
            t_obs_abs = abs(b_cl) / max(se_o, 1e-18) if se_o > 1e-18 else float("nan")
        else:
            b_obs_abs = abs(beta_obs)
            t_obs_abs = abs(t_cr1_obs) if np.isfinite(t_cr1_obs) else float("nan")

    S = Y0 + Y1
    tot0 = float(np.sum(Y0))
    tot1 = float(np.sum(Y1))

    p_perm_b = float("nan")
    p_perm_t = float("nan")
    n_eval = 0
    is_exact = False
    if M >= M_c + 2 and M_c >= 2:
        n_comb = math.comb(M, M_c)
        if n_comb <= 4000:
            is_exact = True
            combos = list(itertools.combinations(range(M), M_c))
        else:
            rng_p = np.random.default_rng(seed + 17)
            combos = [tuple(rng_p.choice(M, size=M_c, replace=False)) for _ in range(n_perm)]

        ge_b = 0
        ge_t = 0

        for idx_c in combos:
            mask_c = np.zeros(M, dtype=bool)
            mask_c[list(idx_c)] = True
            c0 = float(np.sum(Y0[mask_c]))
            c1 = float(np.sum(Y1[mask_c]))
            g0 = tot0 - c0
            g1 = tot1 - c1
            if c0 <= 0.0 or c1 <= 0.0 or g0 <= 0.0 or g1 <= 0.0:
                continue
            n_eval += 1
            bb = float(np.log(g1 / g0) - np.log(c1 / c0))
            if abs(bb) >= b_obs_abs - 1e-12:
                ge_b += 1
            if np.isfinite(t_obs_abs):
                pg_b = g1 / (g0 + g1)
                pc_b = c1 / (c0 + c1)
                hg_b = (g0 + g1) * pg_b * (1.0 - pg_b)
                hc_b = (c0 + c1) * pc_b * (1.0 - pc_b)
                psi_b = np.where(mask_c, -(Y1 - S * pc_b) / hc_b, (Y1 - S * pg_b) / hg_b)
                se_b = float(np.sqrt((M / (M - 1.0)) * np.sum(psi_b ** 2)))
                tb = abs(bb) / max(se_b, 1e-18)
                if tb >= t_obs_abs - 1e-12:
                    ge_t += 1

        if n_eval > 0:
            if is_exact:
                p_perm_b = float(ge_b / n_eval)
                p_perm_t = float(ge_t / n_eval) if np.isfinite(t_obs_abs) else float("nan")
            else:
                p_perm_b = float((1 + ge_b) / (n_eval + 1))
                p_perm_t = float((1 + ge_t) / (n_eval + 1)) if np.isfinite(t_obs_abs) else float("nan")

    return {
        "n_clusters_target": n_cl_tr,
        "n_clusters_control": n_cl_co,
        "small_control_flag": small_flag,
        "p_webb_score_boot": p_webb,
        "p_perm_cluster": p_perm_b,
        "p_perm_studentized": p_perm_t,
        "n_perm_evaluated": int(n_eval),
        "n_perm_clusters": int(M),
        "n_shared_h3_clusters": int(n_shared_cl),
        "perm_is_exact": is_exact,
    }


def ppml_fe_clustered_did(
    grp_pre: np.ndarray,
    grp_post: np.ndarray,
    grp_clusters: np.ndarray,
    ctrl_pre: np.ndarray | None = None,
    ctrl_post: np.ndarray | None = None,
    ctrl_clusters: np.ndarray | None = None,
    compute_small_cluster: bool = True,
    n_boot_small: int = 1999,
    n_perm_small: int = 1999,
) -> dict[str, Any]:
    """Exact 2-period Fixed-Effects Poisson Pseudo-Maximum Likelihood (FE-PPML) with CR1 cluster SEs.

    Estimates E[Y_{it} | alpha_i, T_i, P_t] = exp(alpha_i + gamma * P_t + beta * T_i * P_t)
    via exact concentrated conditional Poisson QMLE (equivalent to `fixest::fepois` / `sm.GLM`
    Poisson with link fixed effects), clustered at H3 resolution 6 with CR1 G/(G-1) correction
    and conservative Student-t(G-1) inference.

    Eliminates regression-to-the-mean bias caused by weighting log(v_post / v_pre) by noisy v_pre,
    handles zero counts cleanly whenever pre + post > 0, and accounts for shared H3 clusters
    spanning ring boundaries.
    """
    y0_g = np.asarray(grp_pre, dtype=float)
    y1_g = np.asarray(grp_post, dtype=float)
    cl_g = np.asarray(grp_clusters)
    ok_g = np.isfinite(y0_g) & np.isfinite(y1_g) & (y0_g >= 0.0) & (y1_g >= 0.0) & ((y0_g + y1_g) > 0.0)
    y0_g, y1_g, cl_g = y0_g[ok_g], y1_g[ok_g], cl_g[ok_g]

    nan_out = {
        "mean_log_pts": float("nan"),
        "se_log_pts": float("nan"),
        "mean_exact_pct": float("nan"),
        "did_log_pts": float("nan"),
        "se_did_log_pts": float("nan"),
        "did_exact_pct": float("nan"),
        "p_did": float("nan"),
        "p_did_cr1": float("nan"),
        "p_webb_score_boot": float("nan"),
        "p_perm_cluster": float("nan"),
        "p_perm_studentized": float("nan"),
        "small_control_flag": False,
        "inference_method": "fe_ppml_h3_res6_cr1",
        "n_clusters": 0,
        "n_clusters_target": 0,
        "n_clusters_control": 0,
        "n_links_target": int(len(y0_g)),
        "n_links_control": 0,
    }
    if len(y0_g) < 2:
        return nan_out

    sum_pre_g = float(np.sum(y0_g))
    sum_post_g = float(np.sum(y1_g))
    if sum_pre_g <= 0.0 or sum_post_g <= 0.0:
        return nan_out

    s_g = y0_g + y1_g
    gamma_g = float(np.log(sum_post_g / sum_pre_g))
    p_g = sum_post_g / (sum_pre_g + sum_post_g)
    h_g = float(np.sum(s_g * p_g * (1.0 - p_g)))
    u_g = y1_g - s_g * p_g

    g_codes, g_uniques = pd.factorize(cl_g)
    n_cl_g = len(g_uniques)
    if n_cl_g >= 2 and h_g > 0.0:
        cl_u_g = np.bincount(g_codes, weights=u_g, minlength=n_cl_g)
        var_g = (n_cl_g / (n_cl_g - 1.0)) * float(np.sum(cl_u_g ** 2)) / (h_g ** 2)
    elif len(y0_g) >= 2 and h_g > 0.0:
        var_g = (len(y0_g) / (len(y0_g) - 1.0)) * float(np.sum(u_g ** 2)) / (h_g ** 2)
    else:
        var_g = float("nan")
    se_g = float(np.sqrt(max(var_g, 0.0))) if np.isfinite(var_g) else float("nan")

    if ctrl_pre is None or ctrl_post is None or ctrl_clusters is None:
        return {
            "mean_log_pts": 100.0 * gamma_g,
            "se_log_pts": 100.0 * se_g,
            "mean_exact_pct": 100.0 * (np.exp(gamma_g) - 1.0),
            "did_log_pts": 0.0,
            "se_did_log_pts": float("nan"),
            "did_exact_pct": 0.0,
            "p_did": float("nan"),
            "p_did_cr1": float("nan"),
            "p_webb_score_boot": float("nan"),
            "p_perm_cluster": float("nan"),
            "p_perm_studentized": float("nan"),
            "small_control_flag": False,
            "inference_method": "reference_ring",
            "n_clusters": int(n_cl_g),
            "n_clusters_target": int(n_cl_g),
            "n_clusters_control": 0,
            "n_links_target": int(len(y0_g)),
            "n_links_control": 0,
        }

    y0_c = np.asarray(ctrl_pre, dtype=float)
    y1_c = np.asarray(ctrl_post, dtype=float)
    cl_c = np.asarray(ctrl_clusters)
    ok_c = np.isfinite(y0_c) & np.isfinite(y1_c) & (y0_c >= 0.0) & (y1_c >= 0.0) & ((y0_c + y1_c) > 0.0)
    y0_c, y1_c, cl_c = y0_c[ok_c], y1_c[ok_c], cl_c[ok_c]

    if len(y0_c) < 2:
        return {
            **nan_out,
            "mean_log_pts": 100.0 * gamma_g,
            "se_log_pts": 100.0 * se_g,
            "mean_exact_pct": 100.0 * (np.exp(gamma_g) - 1.0),
            "n_clusters": int(n_cl_g),
            "n_links_target": int(len(y0_g)),
            "n_links_control": int(len(y0_c)),
        }

    sum_pre_c = float(np.sum(y0_c))
    sum_post_c = float(np.sum(y1_c))
    if sum_pre_c <= 0.0 or sum_post_c <= 0.0:
        return {
            **nan_out,
            "mean_log_pts": 100.0 * gamma_g,
            "se_log_pts": 100.0 * se_g,
            "mean_exact_pct": 100.0 * (np.exp(gamma_g) - 1.0),
            "n_clusters": int(n_cl_g),
            "n_links_target": int(len(y0_g)),
            "n_links_control": int(len(y0_c)),
        }

    s_c = y0_c + y1_c
    gamma_c = float(np.log(sum_post_c / sum_pre_c))
    p_c = sum_post_c / (sum_pre_c + sum_post_c)
    h_c = float(np.sum(s_c * p_c * (1.0 - p_c)))
    u_c = y1_c - s_c * p_c

    beta = gamma_g - gamma_c

    # Exact Schur-complement influence function for beta = gamma_g - gamma_c across all clusters
    all_cl = np.concatenate([cl_g, cl_c])
    all_codes, all_uniques = pd.factorize(all_cl)
    n_cl = len(all_uniques)
    psi_unit = np.concatenate([u_g / h_g, -u_c / h_c])

    if n_cl >= 3:
        psi_cl = np.bincount(all_codes, weights=psi_unit, minlength=n_cl)
        var_beta = (n_cl / (n_cl - 1.0)) * float(np.sum(psi_cl ** 2))
        se_beta = float(np.sqrt(max(var_beta, 0.0)))
        t_stat = beta / se_beta if se_beta > 0.0 else float("nan")
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=n_cl - 1)) if np.isfinite(t_stat) else float("nan")
    else:
        n_tot = len(psi_unit)
        var_beta = (n_tot / max(1.0, n_tot - 2.0)) * float(np.sum(psi_unit ** 2))
        se_beta = float(np.sqrt(max(var_beta, 0.0)))
        t_stat = beta / se_beta if se_beta > 0.0 else float("nan")
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=max(1, n_tot - 2))) if np.isfinite(t_stat) else float("nan")

    n_cl_tr = int(len(pd.unique(cl_g)))
    n_cl_co = int(len(pd.unique(cl_c)))
    small_flag = bool((len(y0_c) <= 5) or (n_cl_co <= 5))
    p_webb = float("nan")
    p_perm_b = float("nan")
    p_perm_t = float("nan")
    p_primary = p_val
    inf_method = "fe_ppml_h3_res6_cr1"

    if compute_small_cluster and small_flag:
        sc_inf = ppml_small_cluster_inference(
            y0_g=y0_g,
            y1_g=y1_g,
            cl_g=cl_g,
            y0_c=y0_c,
            y1_c=y1_c,
            cl_c=cl_c,
            beta_obs=beta,
            t_cr1_obs=t_stat,
            n_boot=n_boot_small,
            n_perm=n_perm_small,
        )
        p_webb = float(sc_inf["p_webb_score_boot"])
        p_perm_b = float(sc_inf["p_perm_cluster"])
        p_perm_t = float(sc_inf["p_perm_studentized"])
        cand_ps = [x for x in (p_webb, p_perm_b) if np.isfinite(x)]
        if cand_ps:
            p_primary = float(max(cand_ps))
            inf_method = "webb_score_boot_and_cluster_perm_small_control"

    return {
        "mean_log_pts": 100.0 * gamma_g,
        "se_log_pts": 100.0 * se_g,
        "mean_exact_pct": 100.0 * (np.exp(gamma_g) - 1.0),
        "did_log_pts": 100.0 * beta,
        "se_did_log_pts": 100.0 * se_beta,
        "did_exact_pct": 100.0 * (np.exp(beta) - 1.0),
        "p_did": p_primary,
        "p_did_cr1": p_val,
        "p_webb_score_boot": p_webb,
        "p_perm_cluster": p_perm_b,
        "p_perm_studentized": p_perm_t,
        "small_control_flag": small_flag,
        "inference_method": inf_method,
        "n_clusters": int(n_cl),
        "n_clusters_target": n_cl_tr,
        "n_clusters_control": n_cl_co,
        "n_links_target": int(len(y0_g)),
        "n_links_control": int(len(y0_c)),
    }


def _clustered_mean_and_did(
    grp_vals: np.ndarray,
    grp_clusters: np.ndarray,
    ctrl_vals: np.ndarray | None = None,
    ctrl_clusters: np.ndarray | None = None,
    grp_weights: np.ndarray | None = None,
    ctrl_weights: np.ndarray | None = None,
) -> dict[str, float]:
    """Estimate unweighted (or externally weighted) ring mean and DiD with CRV1 spatial cluster SEs.

    Note: Retained for unweighted log-diff sensitivity checks and backward-compatible unit tests.
    Primary DfT traffic estimation uses `ppml_fe_clustered_did` (NEVER v_pre-weighted log-diff OLS).
    """
    y_g = np.asarray(grp_vals, dtype=float)
    cl_g = np.asarray(grp_clusters)
    w_g = np.ones(len(y_g), dtype=float) if grp_weights is None else np.asarray(grp_weights, dtype=float)

    X_g = np.ones((len(y_g), 1), dtype=float)
    mod_g = sm.WLS(y_g, X_g, weights=w_g) if grp_weights is not None else sm.OLS(y_g, X_g)
    if len(pd.unique(cl_g)) >= 2:
        fit_g = mod_g.fit(cov_type="cluster", cov_kwds={"groups": cl_g, "use_correction": True})
    else:
        fit_g = mod_g.fit(cov_type="HC1")
    mean_log = float(fit_g.params[0])
    se_log = float(fit_g.bse[0])

    if ctrl_vals is None or ctrl_clusters is None or len(ctrl_vals) < 3:
        return {
            "mean_log_pts": mean_log,
            "se_log_pts": se_log,
            "did_log_pts": 0.0,
            "se_did_log_pts": float("nan"),
            "p_did": float("nan"),
            "n_clusters": int(len(pd.unique(cl_g))),
        }

    y_c = np.asarray(ctrl_vals, dtype=float)
    cl_c = np.asarray(ctrl_clusters)
    w_c = np.ones(len(y_c), dtype=float) if ctrl_weights is None else np.asarray(ctrl_weights, dtype=float)

    y_all = np.concatenate([y_g, y_c])
    is_tr = np.concatenate([np.ones(len(y_g), dtype=float), np.zeros(len(y_c), dtype=float)])
    cl_all = np.concatenate([cl_g, cl_c])
    w_all = np.concatenate([w_g, w_c])
    n_cl = int(len(pd.unique(cl_all)))

    X_all = np.column_stack([np.ones(len(y_all), dtype=float), is_tr])
    mod = sm.WLS(y_all, X_all, weights=w_all) if (grp_weights is not None or ctrl_weights is not None) else sm.OLS(y_all, X_all)
    if n_cl >= 3:
        fit = mod.fit(cov_type="cluster", cov_kwds={"groups": cl_all, "use_correction": True})
        did_log = float(fit.params[1])
        se_did = float(fit.bse[1])
        t_stat = did_log / se_did if se_did > 0 else float("nan")
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=n_cl - 1)) if np.isfinite(t_stat) else float("nan")
    else:
        fit = mod.fit(cov_type="HC1")
        did_log = float(fit.params[1])
        se_did = float(fit.bse[1])
        p_val = float(fit.pvalues[1])

    return {
        "mean_log_pts": mean_log,
        "se_log_pts": se_log,
        "did_log_pts": did_log,
        "se_did_log_pts": se_did,
        "p_did": p_val,
        "n_clusters": n_cl,
    }


def annotate_window_method_continuity(
    panel_df: pd.DataFrame,
    bal_df: pd.DataFrame,
    pre_year: int,
    post_year: int,
) -> pd.DataFrame:
    """Annotate a 2-year balanced DfT link table with full `[pre_year, post_year]` method continuity.

    Inspects every calendar year `y in range(pre_year, post_year + 1)` in `panel_df` for each
    `count_point_id` in `bal_df` and flags any link whose `est_method_clean` changes (or is
    missing) inside the estimation window.
    """
    if post_year < pre_year:
        raise ValueError(f"post_year ({post_year}) must be >= pre_year ({pre_year})")
    out = bal_df.copy()
    years = list(range(int(pre_year), int(post_year) + 1))
    mid_years = list(range(int(pre_year) + 1, int(post_year)))
    n_win = len(years)

    if out.empty:
        for col, default in [
            ("n_window_years", n_win),
            ("n_years_observed_in_window", 0),
            ("n_years_automatic_in_window", 0),
            ("method_trajectory", ""),
            ("intermediate_methods", ""),
            ("has_manual_in_gap", False),
            ("has_estimated_in_gap", False),
            ("method_changed_in_window", False),
            ("is_continuous_automatic", False),
        ]:
            out[col] = pd.Series(dtype=type(default))
        return out

    win = panel_df[
        panel_df["year"].isin(years) & panel_df["count_point_id"].isin(out["count_point_id"])
    ][["count_point_id", "year", "est_method_clean"]].drop_duplicates(
        subset=["count_point_id", "year"], keep="last"
    )
    piv = win.pivot(index="count_point_id", columns="year", values="est_method_clean")
    for yr in years:
        if yr not in piv.columns:
            piv[yr] = np.nan
    piv = piv[years]

    trajs: list[str] = []
    mid_strs: list[str] = []
    n_obs_list: list[int] = []
    n_auto_list: list[int] = []
    has_man_gap: list[bool] = []
    has_est_gap: list[bool] = []
    changed_list: list[bool] = []
    cont_auto_list: list[bool] = []

    for cid in out["count_point_id"].tolist():
        if cid in piv.index:
            row_vals = [
                str(piv.at[cid, yr]) if pd.notna(piv.at[cid, yr]) else "missing"
                for yr in years
            ]
            mid_vals = [
                str(piv.at[cid, yr]) if pd.notna(piv.at[cid, yr]) else "missing"
                for yr in mid_years
            ]
        else:
            row_vals = ["missing"] * n_win
            mid_vals = ["missing"] * len(mid_years)

        n_obs = sum(v != "missing" for v in row_vals)
        n_auto = sum(v == "automatic_counter" for v in row_vals)
        method_changed = (len(set(row_vals)) > 1) or ("missing" in row_vals)
        is_cont_auto = (n_auto == n_win) and (not method_changed)

        trajs.append("->".join(row_vals))
        mid_strs.append("|".join(mid_vals))
        n_obs_list.append(int(n_obs))
        n_auto_list.append(int(n_auto))
        has_man_gap.append(any(v == "manual_count" for v in mid_vals))
        has_est_gap.append(any(v == "estimated_other" for v in mid_vals))
        changed_list.append(bool(method_changed))
        cont_auto_list.append(bool(is_cont_auto))

    out["n_window_years"] = int(n_win)
    out["n_years_observed_in_window"] = n_obs_list
    out["n_years_automatic_in_window"] = n_auto_list
    out["method_trajectory"] = trajs
    out["intermediate_methods"] = mid_strs
    out["has_manual_in_gap"] = has_man_gap
    out["has_estimated_in_gap"] = has_est_gap
    out["method_changed_in_window"] = changed_list
    out["is_continuous_automatic"] = cont_auto_list
    return out


def flag_estimation_method_changes(
    df_or_panel: pd.DataFrame,
    pre_year: int,
    post_year: int,
) -> pd.DataFrame:
    """Flag every balanced `[pre_year, post_year]` DfT link whose counting method changes in-window.

    Accepts either a prepared panel (with `est_method_clean`) or raw DfT AADF records (with
    `estimation_method_detailed` / `estimation_method`). Returns one row per `count_point_id`
    observed in both `pre_year` and `post_year` with continuity indicators and method trajectory.
    """
    if df_or_panel.empty:
        return pd.DataFrame()
    df = df_or_panel.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df = df.dropna(subset=["count_point_id", "year"]).copy()
    df["year"] = df["year"].astype(int)
    if "est_method_clean" not in df.columns:
        if "estimation_method_detailed" in df.columns:
            df["est_method_clean"] = classify_dft_estimation_method(df["estimation_method_detailed"])
        elif "estimation_method" in df.columns:
            m_low = df["estimation_method"].fillna("").astype(str).str.strip().str.lower()
            df["est_method_clean"] = np.where(m_low == "counted", "manual_count", "estimated_other")
        else:
            df["est_method_clean"] = "estimated_other"

    df = df.sort_values(["count_point_id", "year"], kind="mergesort").drop_duplicates(
        subset=["count_point_id", "year"], keep="last"
    )
    keep_cols = ["count_point_id", "est_method_clean"]
    for extra_col in ("ring_group", "wave_ring", "region_name", "road_name", "local_authority_name"):
        if extra_col in df.columns:
            keep_cols.append(extra_col)
    pre = df[df["year"] == int(pre_year)][keep_cols].copy()
    post = df[df["year"] == int(post_year)][["count_point_id", "est_method_clean"]].copy()
    bal = pre.merge(post, on="count_point_id", suffixes=("_pre", "_post"))
    return annotate_window_method_continuity(df, bal, pre_year=int(pre_year), post_year=int(post_year))


def filter_dft_estimation_slice(bal: pd.DataFrame, slice_name: str) -> pd.DataFrame:
    """Apply strict `estimation_method_detailed` filter to a balanced DfT link table.

    Strictly excludes `"Dependent on a neighbouring ... link"` from all directly counted slices.
    The headline slice `automatic_counter_continuous` further requires direct `"Automatic counter"`
    observations in EVERY calendar year of `[pre_year, post_year]` (`is_continuous_automatic=True`,
    `method_changed_in_window=False`) and raises `ValueError` if continuity metadata is missing.
    """
    m_pre = bal["est_method_clean_pre"].astype(str)
    m_post = bal["est_method_clean_post"].astype(str)
    if slice_name == "automatic_counter_continuous":
        if "is_continuous_automatic" not in bal.columns or "method_changed_in_window" not in bal.columns:
            raise ValueError(
                "Slice 'automatic_counter_continuous' requires annotate_window_method_continuity() columns "
                "('is_continuous_automatic', 'method_changed_in_window')."
            )
        return bal[
            (m_pre == "automatic_counter")
            & (m_post == "automatic_counter")
            & bal["is_continuous_automatic"].astype(bool)
            & (~bal["method_changed_in_window"].astype(bool))
        ].copy()
    if slice_name == "automatic_counter_gap_year":
        if "is_continuous_automatic" not in bal.columns:
            raise ValueError(
                "Slice 'automatic_counter_gap_year' requires annotate_window_method_continuity() column "
                "'is_continuous_automatic'."
            )
        return bal[
            (m_pre == "automatic_counter")
            & (m_post == "automatic_counter")
            & (~bal["is_continuous_automatic"].astype(bool))
        ].copy()
    if slice_name == "automatic_counter_both_years":
        return bal[(m_pre == "automatic_counter") & (m_post == "automatic_counter")].copy()
    if slice_name == "manual_count_both_years":
        return bal[(m_pre == "manual_count") & (m_post == "manual_count")].copy()
    if slice_name == "directly_counted_both_years":
        direct = {"automatic_counter", "manual_count"}
        return bal[m_pre.isin(direct) & m_post.isin(direct)].copy()
    if slice_name == "all_balanced":
        return bal.copy()
    raise ValueError(f"Unknown DfT slice_name: {slice_name}")


def audit_dft_reclassification_yoy(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Audit the UK DfT 2023->2024 manual-count 2-axle rigid HGV reclassification artifact.

    Compares Automatic counter vs Manual count YoY volume shifts across London (region_id=6)
    and South East England (region_id=9) on balanced 2023->2024 links, proving that the
    apparent HGV collapse is confined to manual-count `hgvs_2_rigid_axle` while automatic
    counters show flat HGVs and 3+ axle HGVs remain stable.
    """
    if df_raw.empty:
        return pd.DataFrame()
    df = df_raw.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    if "count_point_id" not in df.columns or "year" not in df.columns or "region_id" not in df.columns:
        return pd.DataFrame()
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["region_id"] = pd.to_numeric(df["region_id"], errors="coerce")
    df = df[df["year"].isin([2023, 2024]) & df["region_id"].isin([6, 9])].copy()
    df["hgvs_3plus_axle"] = _compute_hgvs_3plus_axle(df)
    if "estimation_method_detailed" in df.columns:
        df["est_method_clean"] = classify_dft_estimation_method(df["estimation_method_detailed"])
    else:
        return pd.DataFrame()

    df = df.sort_values(["count_point_id", "year"]).drop_duplicates(["count_point_id", "year"], keep="last")
    pre = df[df["year"] == 2023]
    post = df[df["year"] == 2024]
    bal = pre.merge(post, on=["count_point_id", "region_id"], suffixes=("_pre", "_post"))

    rows: list[dict[str, Any]] = []
    for reg_id, reg_name in [(6, "London"), (9, "South_East")]:
        r_bal = bal[bal["region_id"] == reg_id]
        n_dep_pre = int((r_bal["est_method_clean_pre"] == "dependent_neighbouring_link").sum())
        n_dep_post = int((r_bal["est_method_clean_post"] == "dependent_neighbouring_link").sum())
        for method_tag in ("automatic_counter", "manual_count"):
            m_bal = r_bal[
                (r_bal["est_method_clean_pre"] == method_tag)
                & (r_bal["est_method_clean_post"] == method_tag)
            ]
            if m_bal.empty:
                continue
            for raw_col, veh_lbl, policy_role in DFT_VEHICLE_CLASSES:
                c0, c1 = f"{raw_col}_pre", f"{raw_col}_post"
                if c0 not in m_bal.columns or c1 not in m_bal.columns:
                    continue
                v0 = pd.to_numeric(m_bal[c0], errors="coerce")
                v1 = pd.to_numeric(m_bal[c1], errors="coerce")
                ok = v0.notna() & v1.notna() & (v0 >= 0) & (v1 >= 0) & ((v0 + v1) > 0)
                v0_ok, v1_ok = v0[ok], v1[ok]
                if len(v0_ok) < 5 or v0_ok.sum() <= 0 or v1_ok.sum() <= 0:
                    continue
                yoy_pct = float(100.0 * (v1_ok.sum() / v0_ok.sum() - 1.0))
                rows.append(
                    {
                        "region_id": reg_id,
                        "region_name": reg_name,
                        "comparison": "2024_vs_2023_yoy",
                        "estimation_method_clean": method_tag,
                        "vehicle_class": veh_lbl,
                        "policy_role": policy_role,
                        "n_balanced_links": int(len(v0_ok)),
                        "sum_aadf_2023": float(v0_ok.sum()),
                        "sum_aadf_2024": float(v1_ok.sum()),
                        "yoy_agg_volume_pct_change": round(yoy_pct, 3),
                        "n_dependent_neighbouring_excluded_2023": n_dep_pre,
                        "n_dependent_neighbouring_excluded_2024": n_dep_post,
                    }
                )
    return pd.DataFrame(rows)


def analyze_london_dft(df: pd.DataFrame) -> pd.DataFrame:
    """Compute balanced 2024-vs-2022 AADF shifts by ring using H3 res-6 clustered FE-PPML.

    Disaggregates strictly by `estimation_method_detailed` (`automatic_counter_both_years` as
    primary, `manual_count_both_years`, `directly_counted_both_years` excluding neighbouring-link
    estimates, and `all_balanced`), covers ALL 6 vehicle classes (ULEZ-targeted `cars_and_taxis`
    and `lgv_vans` primary; `hgv_3plus_axle` vs `hgv_2_rigid_axle` separated), and uses the
    unified `prepare_london_dft_panel` coordinate deduplication.
    """
    sub = prepare_london_dft_panel(df, max_dist_km=15.0)
    if sub.empty:
        return pd.DataFrame()

    pre = sub[sub["year"] == 2022].copy()
    post = sub[sub["year"] == 2024].copy()
    if post.empty:
        post_yr = int(sub["year"].max())
        post = sub[sub["year"] == post_yr].copy()
        post_yr_label = str(post_yr)
    else:
        post_yr = 2024
        post_yr_label = "2024"

    bal = pre.merge(
        post,
        on=["count_point_id", "ring_group", "wave_ring", "signed_dist_km", "signed_dist_outer_km", "h3_cluster_r6"],
        suffixes=("_pre", "_post"),
    )
    if bal.empty:
        return pd.DataFrame()
    bal = annotate_window_method_continuity(sub, bal, pre_year=2022, post_year=post_yr)

    sample_slices = [
        HEADLINE_DFT_SLICE,
        "automatic_counter_both_years",
        "manual_count_both_years",
        "directly_counted_both_years",
        "all_balanced",
    ]

    rows: list[dict[str, Any]] = []
    for sample_name in sample_slices:
        s_bal = filter_dft_estimation_slice(bal, sample_name)
        if s_bal.empty:
            continue
        for raw_col, label, policy_role in DFT_VEHICLE_CLASSES:
            c_pre, c_post = f"{raw_col}_pre", f"{raw_col}_post"
            if c_pre not in s_bal.columns or c_post not in s_bal.columns:
                continue
            s_work = s_bal.copy()
            s_work[c_pre] = pd.to_numeric(s_work[c_pre], errors="coerce")
            s_work[c_post] = pd.to_numeric(s_work[c_post], errors="coerce")
            valid = s_work[
                s_work[c_pre].notna()
                & s_work[c_post].notna()
                & (s_work[c_pre] >= 0.0)
                & (s_work[c_post] >= 0.0)
                & ((s_work[c_pre] + s_work[c_post]) > 0.0)
            ].copy()
            if valid.empty:
                continue

            ctrl_df = valid[valid["ring_group"] == "outer_5_15km"]
            for rg in ["inside_ulez", "edge_0_2km", "ring_2_5km", "outer_5_15km"]:
                grp = valid[valid["ring_group"] == rg]
                if len(grp) < 3:
                    continue

                is_ref = rg == "outer_5_15km"
                est = ppml_fe_clustered_did(
                    grp_pre=grp[c_pre].to_numpy(dtype=float),
                    grp_post=grp[c_post].to_numpy(dtype=float),
                    grp_clusters=grp["h3_cluster_r6"].to_numpy(),
                    ctrl_pre=None if is_ref else ctrl_df[c_pre].to_numpy(dtype=float),
                    ctrl_post=None if is_ref else ctrl_df[c_post].to_numpy(dtype=float),
                    ctrl_clusters=None if is_ref else ctrl_df["h3_cluster_r6"].to_numpy(),
                )

                # Secondary unweighted log-diff OLS diagnostic (strictly positive links only; NEVER v_pre weighted)
                grp_pos = grp[(grp[c_pre] > 0.0) & (grp[c_post] > 0.0)]
                ctrl_pos = ctrl_df[(ctrl_df[c_pre] > 0.0) & (ctrl_df[c_post] > 0.0)]
                ols_did_pct = float("nan")
                ols_p = float("nan")
                if not is_ref and len(grp_pos) >= 3 and len(ctrl_pos) >= 3:
                    g_ld = 100.0 * (np.log(grp_pos[c_post].to_numpy()) - np.log(grp_pos[c_pre].to_numpy()))
                    c_ld = 100.0 * (np.log(ctrl_pos[c_post].to_numpy()) - np.log(ctrl_pos[c_pre].to_numpy()))
                    ols_est = _clustered_mean_and_did(
                        g_ld, grp_pos["h3_cluster_r6"].to_numpy(), c_ld, ctrl_pos["h3_cluster_r6"].to_numpy()
                    )
                    ols_did_pct = log_pts_to_exact_pct(ols_est["did_log_pts"])
                    ols_p = float(ols_est["p_did"])
                elif is_ref:
                    ols_did_pct = 0.0

                agg_pct_grp = 100.0 * (float(grp[c_post].sum()) / float(grp[c_pre].sum()) - 1.0)
                if not is_ref and len(ctrl_df) >= 3 and float(ctrl_df[c_pre].sum()) > 0.0:
                    agg_pct_ctrl = 100.0 * (float(ctrl_df[c_post].sum()) / float(ctrl_df[c_pre].sum()) - 1.0)
                    agg_did_pct = agg_pct_grp - agg_pct_ctrl
                else:
                    agg_did_pct = 0.0 if is_ref else float("nan")

                auto_share_pre = round(100.0 * (grp["est_method_clean_pre"] == "automatic_counter").mean(), 1)
                man_share_pre = round(100.0 * (grp["est_method_clean_pre"] == "manual_count").mean(), 1)
                dep_share_pre = round(100.0 * (grp["est_method_clean_pre"] == "dependent_neighbouring_link").mean(), 1)
                cnt_pre_pct = round(100.0 * grp["est_method_clean_pre"].isin(["automatic_counter", "manual_count"]).mean(), 1)
                cnt_post_pct = round(100.0 * grp["est_method_clean_post"].isin(["automatic_counter", "manual_count"]).mean(), 1)

                rows.append(
                    {
                        "city": "london",
                        "source": f"uk_dft_aadf_{sample_name}",
                        "slice": sample_name,
                        "is_headline_spec": bool(sample_name == HEADLINE_DFT_SLICE),
                        "n_window_years": int(post_yr - 2022 + 1),
                        "n_links_method_changed_in_window_target": int(grp["method_changed_in_window"].sum()),
                        "n_links_method_changed_in_window_control": 0 if is_ref else int(ctrl_df["method_changed_in_window"].sum()),
                        "estimator": "fe_ppml_h3_res6",
                        "comparison": f"{post_yr_label}_vs_2022",
                        "vehicle_class": label,
                        "policy_role": policy_role,
                        "ring_group": rg,
                        "n_count_points": int(est["n_links_target"]),
                        "n_control_points": int(est["n_links_control"]) if not is_ref else 0,
                        "n_clusters": int(est["n_clusters"]),
                        "cluster_def": "h3_res6",
                        "auto_counter_share_pre_pct": auto_share_pre,
                        "manual_count_share_pre_pct": man_share_pre,
                        "dependent_neighbouring_share_pre_pct": dep_share_pre,
                        "counted_share_pre_pct": cnt_pre_pct,
                        "counted_share_post_pct": cnt_post_pct,
                        "mean_aadf_pre": round(float(grp[c_pre].mean()), 1),
                        "mean_aadf_post": round(float(grp[c_post].mean()), 1),
                        "agg_volume_pct_change": round(agg_pct_grp, 3),
                        "agg_volume_did_pct": round(agg_did_pct, 3) if np.isfinite(agg_did_pct) else np.nan,
                        "mean_log_pts_change": round(float(est["mean_log_pts"]), 3) if np.isfinite(est["mean_log_pts"]) else np.nan,
                        "se_log_pts_change": round(float(est["se_log_pts"]), 3) if np.isfinite(est["se_log_pts"]) else np.nan,
                        "mean_exact_pct_change": round(float(est["mean_exact_pct"]), 3) if np.isfinite(est["mean_exact_pct"]) else np.nan,
                        "did_vs_outer_5_15km_log_pts": round(float(est["did_log_pts"]), 3) if np.isfinite(est["did_log_pts"]) else np.nan,
                        "did_vs_outer_5_15km_exact_pct": round(float(est["did_exact_pct"]), 3) if np.isfinite(est["did_exact_pct"]) else np.nan,
                        "se_did_log_pts": round(float(est["se_did_log_pts"]), 3) if np.isfinite(est["se_did_log_pts"]) else np.nan,
                        "p_did": round(float(est["p_did"]), 4) if np.isfinite(est["p_did"]) else np.nan,
                        "p_did_cr1": round(float(est["p_did_cr1"]), 4) if np.isfinite(est["p_did_cr1"]) else np.nan,
                        "p_webb_score_boot": round(float(est["p_webb_score_boot"]), 4) if np.isfinite(est["p_webb_score_boot"]) else np.nan,
                        "p_perm_cluster": round(float(est["p_perm_cluster"]), 4) if np.isfinite(est["p_perm_cluster"]) else np.nan,
                        "p_perm_studentized": round(float(est["p_perm_studentized"]), 4) if np.isfinite(est["p_perm_studentized"]) else np.nan,
                        "n_clusters_target": int(est["n_clusters_target"]),
                        "n_clusters_control": int(est["n_clusters_control"]),
                        "small_control_flag": bool(est["small_control_flag"]),
                        "inference_method": str(est["inference_method"]),
                        "ols_unweighted_did_exact_pct": round(ols_did_pct, 3) if np.isfinite(ols_did_pct) else np.nan,
                        "ols_unweighted_p_did": round(ols_p, 4) if np.isfinite(ols_p) else np.nan,
                        "status": "AVAILABLE",
                    }
                )
    return pd.DataFrame(rows)


def check_paris_and_amsterdam_traffic() -> list[dict[str, Any]]:
    """Probe Paris opendata.paris.fr traffic loop availability and log NDW Dexter auth wall."""
    blank_metrics = {
        "slice": "",
        "is_headline_spec": False,
        "n_window_years": np.nan,
        "n_links_method_changed_in_window_target": np.nan,
        "n_links_method_changed_in_window_control": np.nan,
        "estimator": "",
        "policy_role": "",
        "n_control_points": np.nan,
        "n_clusters": np.nan,
        "cluster_def": "",
        "auto_counter_share_pre_pct": np.nan,
        "manual_count_share_pre_pct": np.nan,
        "dependent_neighbouring_share_pre_pct": np.nan,
        "counted_share_pre_pct": np.nan,
        "counted_share_post_pct": np.nan,
        "mean_aadf_pre": np.nan,
        "mean_aadf_post": np.nan,
        "agg_volume_pct_change": np.nan,
        "agg_volume_did_pct": np.nan,
        "mean_log_pts_change": np.nan,
        "se_log_pts_change": np.nan,
        "mean_exact_pct_change": np.nan,
        "did_vs_outer_5_15km_log_pts": np.nan,
        "did_vs_outer_5_15km_exact_pct": np.nan,
        "se_did_log_pts": np.nan,
        "p_did": np.nan,
        "p_did_cr1": np.nan,
        "p_webb_score_boot": np.nan,
        "p_perm_cluster": np.nan,
        "p_perm_studentized": np.nan,
        "n_clusters_target": np.nan,
        "n_clusters_control": np.nan,
        "small_control_flag": False,
        "inference_method": "",
        "ols_unweighted_did_exact_pct": np.nan,
        "ols_unweighted_p_did": np.nan,
    }
    extra_rows: list[dict[str, Any]] = []
    try:
        r = requests.get(
            "https://opendata.paris.fr/api/explore/v2.1/catalog/datasets/comptages-routiers-permanents/records",
            params={"limit": 5, "order_by": "t_1h asc"},
            headers=HDR,
            timeout=25,
        )
        if r.status_code == 200:
            recs = r.json().get("results", [])
            earliest = recs[0].get("t_1h", "") if recs else ""
            extra_rows.append(
                {
                    "city": "paris",
                    "source": "opendata.paris.fr_comptages_routiers",
                    "comparison": f"rolling_live_from_{earliest[:10]}",
                    "vehicle_class": "all_vehicles",
                    "ring_group": "intra_muros_and_peripherique",
                    "n_count_points": np.nan,
                    **blank_metrics,
                    "status": "PARTIAL_ROLLING_WINDOW_ONLY_POST_2021_SHOCK",
                }
            )
        else:
            raise RuntimeError(f"HTTP {r.status_code}")
    except Exception as exc:
        extra_rows.append(
            {
                "city": "paris",
                "source": "opendata.paris.fr_comptages_routiers",
                "comparison": "N/A",
                "vehicle_class": "all_vehicles",
                "ring_group": "N/A",
                "n_count_points": 0,
                **blank_metrics,
                "status": f"BLOCKED: {exc}",
            }
        )

    extra_rows.append(
        {
            "city": "amsterdam",
            "source": "ndw_dexter_historical_loop_counts",
            "comparison": "N/A",
            "vehicle_class": "all_vehicles",
            "ring_group": "N/A",
            "n_count_points": 0,
            **blank_metrics,
            "status": "BLOCKED_ACCOUNT_REQUIRED_FOR_HISTORICAL_DEXTER",
        }
    )
    return extra_rows


def _plot_traffic_triangulation(df: pd.DataFrame, out_path: Path) -> None:
    sub = df[
        (df["city"] == "london")
        & (df["slice"] == HEADLINE_DFT_SLICE)
        & (df["status"] == "AVAILABLE")
    ].copy()
    if sub.empty:
        sub = df[
            (df["city"] == "london")
            & (df["slice"] == "automatic_counter_both_years")
            & (df["status"] == "AVAILABLE")
        ].copy()
    if sub.empty:
        sub = df[(df["city"] == "london") & (df["slice"] == "all_balanced") & (df["status"] == "AVAILABLE")].copy()
    if sub.empty:
        return

    fig, ax = plt.subplots(figsize=(10.8, 5.4), dpi=180)
    rings = [r for r in ["inside_ulez", "edge_0_2km", "ring_2_5km", "outer_5_15km"] if r in set(sub["ring_group"])]
    veh_classes = [
        ("cars_and_taxis", "Cars & Taxis (ULEZ Target)", "#1d4ed8", -0.27),
        ("lgv_vans", "LGVs / Vans (ULEZ Target)", "#f59e0b", -0.09),
        ("hgv_3plus_axle", "3+ Axle HGVs (Non-ULEZ / Mar 2021 LEZ)", "#059669", 0.09),
        ("hgv_2_rigid_axle", "2-Axle Rigid HGVs (Artifact Diagnostic)", "#dc2626", 0.27),
    ]
    x = np.arange(len(rings))
    for vc, label, col, off in veh_classes:
        s = sub[sub["vehicle_class"] == vc].set_index("ring_group").reindex(rings)
        if s["mean_exact_pct_change"].notna().any():
            yerr_pct = 1.96 * s["se_log_pts_change"] * np.exp(s["mean_log_pts_change"] / 100.0)
            ax.bar(
                x + off,
                s["mean_exact_pct_change"],
                width=0.17,
                yerr=yerr_pct,
                capsize=3,
                label=label,
                color=col,
                alpha=0.88,
            )
    ax.axhline(0.0, color="#374151", linestyle="--", linewidth=1.0)
    ring_labels = {
        "inside_ulez": "Inside ULEZ",
        "edge_0_2km": "Edge 0–2 km",
        "ring_2_5km": "Ring 2–5 km",
        "outer_5_15km": "Outer 5–15 km",
    }
    ax.set_xticks(x)
    ax.set_xticklabels([ring_labels.get(r, r) for r in rings])
    ax.set_ylabel("FE-PPML Exact % Volume Change (Post vs 2022)")
    comp = sub["comparison"].iloc[0]
    sl = sub["slice"].iloc[0]
    ax.set_title(f"London UK DfT Traffic Shifts — {sl} ({comp}, FE-PPML H3 r6 Clustered 95% CI)")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(True, axis="y", linestyle=":", alpha=0.35)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)




def analyze_london_multiwave_dft(
    df_raw: pd.DataFrame,
    src_tag: str = "dft_bulk_csv",
    compute_small_cluster_all_table_s4: bool = True,
) -> pd.DataFrame:
    """Evaluate UK DfT AADF traffic flows (2018-2025) across all 3 ULEZ waves + Mar 2021 LEZ (Table S4).

    Uses the unified `prepare_london_dft_panel` coordinate deduplication and `ppml_fe_clustered_did`,
    evaluating EVERY wave against BOTH the within-city commuter-belt control (`outer_5_15km`) AND
    external non-commuter regional UK control benchmarks (`regional_gt25km` >25 km and
    `regional_30_80km` 30-80 km outside Greater London ULEZ in East & South East England, away
    from London's 0-15 km commuter belt). Automatically flags `N_co <= 5` (or `G_co <= 5`) rows
    and reports null-imposed Webb 6-point score wild cluster bootstrap and unique-H3 cluster
    permutation p-values alongside CR1.
    """
    sub = prepare_london_dft_panel(df_raw, max_dist_km=500.0)
    if sub.empty:
        return pd.DataFrame()

    wave_specs = [
        ("wave1_central_2019_vs_2018", "ulez_wave1_central_apr2019", 2018, 2019, ["central_2019", "inner_2021", "outer_2023", "all_inside_ulez"], ["outer_5_15km", "regional_gt25km", "regional_30_80km"]),
        ("lez_mar2021_hgv_2021_vs_2019", "lez_euro6_hgv_mar2021", 2019, 2021, ["all_inside_ulez", "outer_2023", "inner_2021", "central_2019"], ["outer_5_15km", "regional_gt25km", "regional_30_80km"]),
        ("lez_mar2021_hgv_2021_vs_2020", "lez_euro6_hgv_mar2021", 2020, 2021, ["all_inside_ulez", "outer_2023", "inner_2021", "central_2019"], ["outer_5_15km", "regional_gt25km", "regional_30_80km"]),
        ("wave2_inner_2022_vs_2019", "ulez_wave2_inner_oct2021_plus_lez2021", 2019, 2022, ["central_2019", "inner_2021", "outer_2023", "all_inside_ulez"], ["outer_5_15km", "regional_gt25km", "regional_30_80km"]),
        ("wave2_inner_2022_vs_2021", "ulez_wave2_inner_oct2021", 2021, 2022, ["central_2019", "inner_2021", "outer_2023", "all_inside_ulez"], ["outer_5_15km", "regional_gt25km", "regional_30_80km"]),
        ("wave3_outer_2024_vs_2022", "ulez_wave3_outer_aug2023", 2022, 2024, ["outer_2023", "all_inside_ulez", "edge_0_2km"], ["outer_5_15km", "regional_gt25km", "regional_30_80km"]),
        ("wave3_outer_2025_vs_2022", "ulez_wave3_outer_aug2023", 2022, 2025, ["outer_2023", "all_inside_ulez", "edge_0_2km"], ["outer_5_15km", "regional_gt25km", "regional_30_80km"]),
    ]
    slices = [
        HEADLINE_DFT_SLICE,
        "automatic_counter_both_years",
        "manual_count_both_years",
        "directly_counted_both_years",
        "all_balanced",
    ]

    rows: list[dict[str, Any]] = []
    for wave_id, policy_event, y0, y1, targets, ctrl_rings in wave_specs:
        pre = sub[sub["year"] == y0].copy()
        post = sub[sub["year"] == y1].copy()
        if pre.empty or post.empty:
            continue
        bal = pre.merge(
            post,
            on=["count_point_id", "wave_ring", "ring_group", "signed_dist_km", "signed_dist_outer_km", "h3_cluster_r6"],
            suffixes=("_pre", "_post"),
        )
        if bal.empty:
            continue
        bal = annotate_window_method_continuity(sub, bal, pre_year=y0, post_year=y1)

        for ctrl_ring in ctrl_rings:
            for slice_name in slices:
                s_bal = filter_dft_estimation_slice(bal, slice_name)
                if len(s_bal) < 10:
                    continue

                for col_raw, veh_lbl, policy_role in DFT_VEHICLE_CLASSES:
                    c0, c1 = f"{col_raw}_pre", f"{col_raw}_post"
                    if c0 not in s_bal.columns or c1 not in s_bal.columns:
                        continue
                    v0 = pd.to_numeric(s_bal[c0], errors="coerce")
                    v1 = pd.to_numeric(s_bal[c1], errors="coerce")
                    valid = v0.notna() & v1.notna() & (v0 >= 0.0) & (v1 >= 0.0) & ((v0 + v1) > 0.0)
                    vdf = s_bal[valid].copy()
                    vdf["v_pre"] = v0[valid].to_numpy(dtype=float)
                    vdf["v_post"] = v1[valid].to_numpy(dtype=float)

                    if ctrl_ring == "regional_30_80km":
                        ctrl_df = vdf[(vdf["signed_dist_km"] >= 30.0) & (vdf["signed_dist_km"] <= 80.0)]
                    else:
                        ctrl_df = vdf[vdf["wave_ring"] == ctrl_ring]
                    if len(ctrl_df) < 3:
                        continue

                    for tgt in targets:
                        if tgt == "all_inside_ulez":
                            g_df = vdf[vdf["wave_ring"].isin(["central_2019", "inner_2021", "outer_2023"])]
                        else:
                            g_df = vdf[vdf["wave_ring"] == tgt]
                        if len(g_df) < 3:
                            continue

                        est = ppml_fe_clustered_did(
                            grp_pre=g_df["v_pre"].to_numpy(dtype=float),
                            grp_post=g_df["v_post"].to_numpy(dtype=float),
                            grp_clusters=g_df["h3_cluster_r6"].to_numpy(),
                            ctrl_pre=ctrl_df["v_pre"].to_numpy(dtype=float),
                            ctrl_post=ctrl_df["v_post"].to_numpy(dtype=float),
                            ctrl_clusters=ctrl_df["h3_cluster_r6"].to_numpy(),
                            compute_small_cluster=compute_small_cluster_all_table_s4,
                        )
                        if not np.isfinite(est["did_log_pts"]):
                            continue

                        g_pos = g_df[(g_df["v_pre"] > 0.0) & (g_df["v_post"] > 0.0)]
                        c_pos = ctrl_df[(ctrl_df["v_pre"] > 0.0) & (ctrl_df["v_post"] > 0.0)]
                        ols_did_pct = float("nan")
                        ols_p = float("nan")
                        if len(g_pos) >= 3 and len(c_pos) >= 3:
                            g_ld = 100.0 * (np.log(g_pos["v_post"].to_numpy()) - np.log(g_pos["v_pre"].to_numpy()))
                            c_ld = 100.0 * (np.log(c_pos["v_post"].to_numpy()) - np.log(c_pos["v_pre"].to_numpy()))
                            ols_est = _clustered_mean_and_did(
                                g_ld, g_pos["h3_cluster_r6"].to_numpy(), c_ld, c_pos["h3_cluster_r6"].to_numpy()
                            )
                            ols_did_pct = log_pts_to_exact_pct(ols_est["did_log_pts"])
                            ols_p = float(ols_est["p_did"])

                        dep_share = float((g_df["est_method_clean_pre"] == "dependent_neighbouring_link").mean() * 100.0)
                        rows.append(
                            {
                                "wave_comparison": wave_id,
                                "policy_event": policy_event,
                                "pre_year": y0,
                                "post_year": y1,
                                "slice": slice_name,
                                "is_headline_spec": bool(slice_name == HEADLINE_DFT_SLICE),
                                "n_window_years": int(y1 - y0 + 1),
                                "n_links_method_changed_in_window_target": int(g_df["method_changed_in_window"].sum()),
                                "n_links_method_changed_in_window_control": int(ctrl_df["method_changed_in_window"].sum()),
                                "estimator": "fe_ppml_h3_res6",
                                "vehicle_class": veh_lbl,
                                "policy_role": policy_role,
                                "target_ring": tgt,
                                "control_ring": ctrl_ring,
                                "n_links_target": int(est["n_links_target"]),
                                "n_links_control": int(est["n_links_control"]),
                                "n_h3_clusters": int(est["n_clusters"]),
                                "n_clusters_target": int(est["n_clusters_target"]),
                                "n_clusters_control": int(est["n_clusters_control"]),
                                "small_control_flag": bool(est["small_control_flag"]),
                                "inference_method": str(est["inference_method"]),
                                "dependent_neighbouring_share_pre_pct": round(dep_share, 2),
                                "mean_pre_aadf": float(g_df["v_pre"].mean()),
                                "mean_post_aadf": float(g_df["v_post"].mean()),
                                "target_exact_pct_change": float(est["mean_exact_pct"]),
                                "did_log_pts": float(est["did_log_pts"]),
                                "did_exact_pct": float(est["did_exact_pct"]),
                                "se_did_log_pts": float(est["se_did_log_pts"]),
                                "p_did": float(est["p_did"]),
                                "p_did_cr1": float(est["p_did_cr1"]),
                                "p_webb_score_boot": float(est["p_webb_score_boot"]),
                                "p_perm_cluster": float(est["p_perm_cluster"]),
                                "p_perm_studentized": float(est["p_perm_studentized"]),
                                "ols_unweighted_did_exact_pct": ols_did_pct,
                                "ols_unweighted_p_did": ols_p,
                                "dft_source": src_tag,
                            }
                        )
    return pd.DataFrame(rows)




def audit_dft_continuous_vs_gap_split(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Audit continuous-automatic vs gap-year vs all-endpoint-automatic DfT traffic splits .

    Produces SI table `outputs/tables/traffic_continuous_split_audit.csv` covering both:
      - `wave3_outer_2024_vs_2022` (2022->2024, 3-year window: 2022, 2023, 2024)
      - `wave3_outer_2025_vs_2022` (2022->2025, 4-year window: 2022, 2023, 2024, 2025)
    For each comparison, exports:
      1. `row_type == "group_raw"`: raw aggregate volume changes for `inside_ulez`, `outer_2023`,
         and `outer_5_15km` (control), split into `continuous_automatic`, `gap_year_non_continuous`,
         and `all_endpoint_automatic`.
      2. `row_type == "did_contrast"`: FE-PPML H3-r6 clustered DiD contrasts (including Webb 6-pt
         score wild cluster bootstrap and cluster permutation p-values whenever N_co <= 5 or
         G_co <= 5) for continuous vs continuous (headline), continuous vs all controls, gap vs gap,
         gap vs all controls, and all vs all (legacy endpoint-only), for both `all_inside_ulez`
         and `outer_2023`.
    """
    sub = prepare_london_dft_panel(df_raw, max_dist_km=500.0)
    if sub.empty:
        return pd.DataFrame()

    avail_years = set(sub["year"].unique().tolist())
    windows = [("wave3_outer_2024_vs_2022", 2022, 2024)]
    if 2025 in avail_years:
        windows.append(("wave3_outer_2025_vs_2022", 2022, 2025))

    rows: list[dict[str, Any]] = []
    for comp_id, y0, y1 in windows:
        pre = sub[sub["year"] == y0].copy()
        post = sub[sub["year"] == y1].copy()
        if pre.empty or post.empty:
            continue
        bal = pre.merge(
            post,
            on=["count_point_id", "ring_group", "wave_ring", "signed_dist_km", "signed_dist_outer_km", "h3_cluster_r6"],
            suffixes=("_pre", "_post"),
        )
        if bal.empty:
            continue
        bal = annotate_window_method_continuity(sub, bal, pre_year=y0, post_year=y1)
        auto_ep = bal[
            (bal["est_method_clean_pre"] == "automatic_counter")
            & (bal["est_method_clean_post"] == "automatic_counter")
        ].copy()
        if auto_ep.empty:
            continue

        # 1. Group-level raw aggregate changes (reproduces split table + regional benchmarks)
        group_defs = [
            ("inside_ulez", auto_ep["ring_group"] == "inside_ulez"),
            ("outer_2023", auto_ep["wave_ring"] == "outer_2023"),
            ("outer_5_15km", auto_ep["ring_group"] == "outer_5_15km"),
            ("regional_gt25km", auto_ep["ring_group"] == "regional_gt25km"),
            ("regional_30_80km", (auto_ep["signed_dist_km"] >= 30.0) & (auto_ep["signed_dist_km"] <= 80.0)),
        ]
        for ring_lbl, ring_mask in group_defs:
            r_all = auto_ep[ring_mask]
            subgroups = [
                ("continuous_automatic", r_all[r_all["is_continuous_automatic"]]),
                ("gap_year_non_continuous", r_all[~r_all["is_continuous_automatic"]]),
                ("all_endpoint_automatic", r_all),
            ]
            for sg_lbl, g in subgroups:
                if g.empty:
                    continue
                n_man_gap = int(g["has_manual_in_gap"].sum())
                n_est_gap = int((g["has_estimated_in_gap"] & (~g["has_manual_in_gap"])).sum())
                for raw_col, veh_lbl, policy_role in DFT_VEHICLE_CLASSES:
                    c0, c1 = f"{raw_col}_pre", f"{raw_col}_post"
                    if c0 not in g.columns or c1 not in g.columns:
                        continue
                    v0 = pd.to_numeric(g[c0], errors="coerce")
                    v1 = pd.to_numeric(g[c1], errors="coerce")
                    ok = v0.notna() & v1.notna() & (v0 >= 0.0) & (v1 >= 0.0) & ((v0 + v1) > 0.0)
                    v0_ok, v1_ok = v0[ok], v1[ok]
                    if len(v0_ok) == 0 or v0_ok.sum() <= 0.0:
                        continue
                    ring_pre_tot = float(pd.to_numeric(r_all[c0], errors="coerce").sum())
                    vol_share = (100.0 * float(v0_ok.sum()) / ring_pre_tot) if ring_pre_tot > 0.0 else float("nan")
                    raw_pct = 100.0 * (float(v1_ok.sum()) / float(v0_ok.sum()) - 1.0)
                    rows.append(
                        {
                            "row_type": "group_raw",
                            "comparison": comp_id,
                            "pre_year": y0,
                            "post_year": y1,
                            "n_window_years": int(y1 - y0 + 1),
                            "target_ring": ring_lbl,
                            "control_ring": "",
                            "subgroup": sg_lbl,
                            "is_headline_spec": bool(sg_lbl == "continuous_automatic"),
                            "vehicle_class": veh_lbl,
                            "policy_role": policy_role,
                            "n_links_target": int(len(v0_ok)),
                            "n_links_control": 0,
                            "n_manual_in_gap_target": n_man_gap,
                            "n_estimated_only_in_gap_target": n_est_gap,
                            "n_clusters_target": int(g.loc[ok, "h3_cluster_r6"].nunique()),
                            "n_clusters_control": 0,
                            "small_control_flag": False,
                            "inference_method": "raw_aggregate_volume",
                            "sum_aadf_pre": round(float(v0_ok.sum()), 1),
                            "sum_aadf_post": round(float(v1_ok.sum()), 1),
                            "mean_aadf_pre": round(float(v0_ok.mean()), 1),
                            "volume_share_of_ring_pre_pct": round(vol_share, 2),
                            "raw_agg_pct_change": round(raw_pct, 3),
                            "did_exact_pct": np.nan,
                            "se_did_log_pts": np.nan,
                            "p_did": np.nan,
                            "p_did_cr1": np.nan,
                            "p_webb_score_boot": np.nan,
                            "p_perm_cluster": np.nan,
                            "p_perm_studentized": np.nan,
                        }
                    )

        # 2. FE-PPML DiD contrasts across continuous vs gap vs endpoint-only
        in_all = auto_ep[auto_ep["ring_group"] == "inside_ulez"]
        in_cont = in_all[in_all["is_continuous_automatic"]]
        in_gap = in_all[~in_all["is_continuous_automatic"]]

        o23_all = auto_ep[auto_ep["wave_ring"] == "outer_2023"]
        o23_cont = o23_all[o23_all["is_continuous_automatic"]]
        o23_gap = o23_all[~o23_all["is_continuous_automatic"]]

        ct_all = auto_ep[auto_ep["ring_group"] == "outer_5_15km"]
        ct_cont = ct_all[ct_all["is_continuous_automatic"]]
        ct_gap = ct_all[~ct_all["is_continuous_automatic"]]

        reg25_all = auto_ep[auto_ep["ring_group"] == "regional_gt25km"]
        reg25_cont = reg25_all[reg25_all["is_continuous_automatic"]]
        reg30_80_all = auto_ep[(auto_ep["signed_dist_km"] >= 30.0) & (auto_ep["signed_dist_km"] <= 80.0)]
        reg30_80_cont = reg30_80_all[reg30_80_all["is_continuous_automatic"]]

        contrasts = [
            ("all_inside_ulez", "outer_5_15km", "continuous_vs_continuous_ctrl", in_cont, ct_cont, True),
            ("all_inside_ulez", "outer_5_15km", "continuous_vs_all_ctrl", in_cont, ct_all, False),
            ("all_inside_ulez", "outer_5_15km", "gap_year_vs_gap_year_ctrl", in_gap, ct_gap, False),
            ("all_inside_ulez", "outer_5_15km", "gap_year_vs_all_ctrl", in_gap, ct_all, False),
            ("all_inside_ulez", "outer_5_15km", "all_endpoint_vs_all_ctrl", in_all, ct_all, False),
            ("all_inside_ulez", "regional_gt25km", "continuous_vs_regional_gt25km_ctrl", in_cont, reg25_cont, True),
            ("all_inside_ulez", "regional_gt25km", "all_endpoint_vs_regional_gt25km_ctrl", in_all, reg25_all, False),
            ("all_inside_ulez", "regional_30_80km", "continuous_vs_regional_30_80km_ctrl", in_cont, reg30_80_cont, False),
            ("outer_2023", "outer_5_15km", "continuous_vs_continuous_ctrl", o23_cont, ct_cont, True),
            ("outer_2023", "outer_5_15km", "continuous_vs_all_ctrl", o23_cont, ct_all, False),
            ("outer_2023", "outer_5_15km", "gap_year_vs_gap_year_ctrl", o23_gap, ct_gap, False),
            ("outer_2023", "outer_5_15km", "gap_year_vs_all_ctrl", o23_gap, ct_all, False),
            ("outer_2023", "outer_5_15km", "all_endpoint_vs_all_ctrl", o23_all, ct_all, False),
            ("outer_2023", "regional_gt25km", "continuous_vs_regional_gt25km_ctrl", o23_cont, reg25_cont, True),
            ("outer_2023", "regional_gt25km", "all_endpoint_vs_regional_gt25km_ctrl", o23_all, reg25_all, False),
            ("outer_2023", "regional_30_80km", "continuous_vs_regional_30_80km_ctrl", o23_cont, reg30_80_cont, False),
        ]
        for tgt_lbl, ctrl_lbl, cg_lbl, t_df, c_df, is_hl in contrasts:
            if len(t_df) < 3 or len(c_df) < 3:
                continue
            n_man_gap = int(t_df["has_manual_in_gap"].sum())
            n_est_gap = int((t_df["has_estimated_in_gap"] & (~t_df["has_manual_in_gap"])).sum())
            for raw_col, veh_lbl, policy_role in DFT_VEHICLE_CLASSES:
                c0, c1 = f"{raw_col}_pre", f"{raw_col}_post"
                if c0 not in t_df.columns or c1 not in t_df.columns:
                    continue
                t0 = pd.to_numeric(t_df[c0], errors="coerce").to_numpy(dtype=float)
                t1 = pd.to_numeric(t_df[c1], errors="coerce").to_numpy(dtype=float)
                k0 = pd.to_numeric(c_df[c0], errors="coerce").to_numpy(dtype=float)
                k1 = pd.to_numeric(c_df[c1], errors="coerce").to_numpy(dtype=float)
                est = ppml_fe_clustered_did(
                    grp_pre=t0,
                    grp_post=t1,
                    grp_clusters=t_df["h3_cluster_r6"].to_numpy(),
                    ctrl_pre=k0,
                    ctrl_post=k1,
                    ctrl_clusters=c_df["h3_cluster_r6"].to_numpy(),
                )
                if not np.isfinite(est["did_exact_pct"]):
                    continue
                rows.append(
                    {
                        "row_type": "did_contrast",
                        "comparison": comp_id,
                        "pre_year": y0,
                        "post_year": y1,
                        "n_window_years": int(y1 - y0 + 1),
                        "target_ring": tgt_lbl,
                        "control_ring": ctrl_lbl,
                        "subgroup": cg_lbl,
                        "is_headline_spec": bool(is_hl),
                        "vehicle_class": veh_lbl,
                        "policy_role": policy_role,
                        "n_links_target": int(est["n_links_target"]),
                        "n_links_control": int(est["n_links_control"]),
                        "n_manual_in_gap_target": n_man_gap,
                        "n_estimated_only_in_gap_target": n_est_gap,
                        "n_clusters_target": int(est["n_clusters_target"]),
                        "n_clusters_control": int(est["n_clusters_control"]),
                        "small_control_flag": bool(est["small_control_flag"]),
                        "inference_method": str(est["inference_method"]),
                        "sum_aadf_pre": round(float(np.nansum(t0)), 1),
                        "sum_aadf_post": round(float(np.nansum(t1)), 1),
                        "mean_aadf_pre": round(float(np.nanmean(t0)), 1),
                        "volume_share_of_ring_pre_pct": np.nan,
                        "raw_agg_pct_change": round(float(est["mean_exact_pct"]), 3),
                        "did_exact_pct": round(float(est["did_exact_pct"]), 3),
                        "se_did_log_pts": round(float(est["se_did_log_pts"]), 3),
                        "p_did": round(float(est["p_did"]), 4),
                        "p_did_cr1": round(float(est["p_did_cr1"]), 4),
                        "p_webb_score_boot": round(float(est["p_webb_score_boot"]), 4) if np.isfinite(est["p_webb_score_boot"]) else np.nan,
                        "p_perm_cluster": round(float(est["p_perm_cluster"]), 4) if np.isfinite(est["p_perm_cluster"]) else np.nan,
                        "p_perm_studentized": round(float(est["p_perm_studentized"]), 4) if np.isfinite(est["p_perm_studentized"]) else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def audit_dft_gap_year_metadata(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Audit DfT link metadata invariance and manual-count class-share re-benchmarking .

    Checks whether any static DfT link metadata attributes (`road_name`, `road_type`,
    `local_authority_name`, junctions, coordinates, link length) changed in 2022-2024 and
    quantifies the LGV-share re-benchmarking signature (`sh_23 / sh_22` vs `sh_24 / sh_23`)
    across both London study subgroups and all three DfT regions (London, East of England,
    South East).
    """
    if df_raw.empty:
        return pd.DataFrame()
    raw_lc = df_raw.copy()
    raw_lc.columns = [c.strip().lower() for c in raw_lc.columns]
    raw_lc["year"] = pd.to_numeric(raw_lc["year"], errors="coerce")
    raw_lc = raw_lc.dropna(subset=["count_point_id", "year"]).copy()
    raw_lc["year"] = raw_lc["year"].astype(int)
    if "estimation_method_detailed" not in raw_lc.columns:
        return pd.DataFrame()
    raw_lc["est_method_clean"] = classify_dft_estimation_method(raw_lc["estimation_method_detailed"])
    raw_lc = raw_lc.sort_values(["count_point_id", "year"], kind="mergesort").drop_duplicates(
        subset=["count_point_id", "year"], keep="last"
    )

    panel = prepare_london_dft_panel(df_raw, max_dist_km=15.0)
    if panel.empty:
        return pd.DataFrame()

    # Build 2022-2024 (and 2025 if present) wide index on full 3-region dataset
    r22 = raw_lc[raw_lc["year"] == 2022].set_index("count_point_id")
    r23 = raw_lc[raw_lc["year"] == 2023].set_index("count_point_id")
    r24 = raw_lc[raw_lc["year"] == 2024].set_index("count_point_id")
    r25 = raw_lc[raw_lc["year"] == 2025].set_index("count_point_id")
    common = r22.index.intersection(r23.index).intersection(r24.index)
    ab = pd.DataFrame(index=common)
    ab["region_name"] = r24.loc[common, "region_name"]
    ab["m22"] = r22.loc[common, "est_method_clean"]
    ab["m23"] = r23.loc[common, "est_method_clean"]
    ab["m24"] = r24.loc[common, "est_method_clean"]
    ab["m25"] = r25.reindex(common)["est_method_clean"]
    for yr_tag, src in [("22", r22), ("23", r23), ("24", r24)]:
        ab[f"lgv{yr_tag}"] = pd.to_numeric(src.loc[common, "lgvs"], errors="coerce")
        ab[f"car{yr_tag}"] = pd.to_numeric(src.loc[common, "cars_and_taxis"], errors="coerce")
        ab[f"all{yr_tag}"] = pd.to_numeric(src.loc[common, "all_motor_vehicles"], errors="coerce")
        ab[f"sh{yr_tag}"] = ab[f"lgv{yr_tag}"] / ab[f"all{yr_tag}"].replace(0.0, np.nan)
    ab["lgv25"] = pd.to_numeric(r25.reindex(common)["lgvs"], errors="coerce")
    ab["all25"] = pd.to_numeric(r25.reindex(common)["all_motor_vehicles"], errors="coerce")
    ab["r_23_22"] = ab["sh23"] / ab["sh22"]
    ab["r_24_23"] = ab["sh24"] / ab["sh23"]
    ab = ab[(ab["m22"] == "automatic_counter") & (ab["m24"] == "automatic_counter")].copy()

    # Map study-area ring_group onto ab
    ring_map = panel[panel["year"] == 2024].drop_duplicates("count_point_id").set_index("count_point_id")["ring_group"]
    ab["ring_group"] = ab.index.map(ring_map)

    present_static = [c for c in DFT_STATIC_METADATA_COLS if c in raw_lc.columns]
    raw_22_24 = raw_lc[raw_lc["year"].isin([2022, 2023, 2024])]

    def _summarize(scope: str, group_name: str, m23_label: str, sub_ab: pd.DataFrame) -> dict[str, Any]:
        ids = set(sub_ab.index)
        sub_meta = raw_22_24[raw_22_24["count_point_id"].isin(ids)]
        n_meta_chg = 0
        for col in present_static:
            n_meta_chg += sum(
                g[col].dropna().astype(str).nunique() > 1 for _, g in sub_meta.groupby("count_point_id")
            )
        lgv_pct = 100.0 * (float(sub_ab["lgv24"].sum()) / float(sub_ab["lgv22"].sum()) - 1.0)
        car_pct = 100.0 * (float(sub_ab["car24"].sum()) / float(sub_ab["car22"].sum()) - 1.0)
        all_pct = 100.0 * (float(sub_ab["all24"].sum()) / float(sub_ab["all22"].sum()) - 1.0)
        sh22 = 100.0 * float(sub_ab["lgv22"].sum()) / float(sub_ab["all22"].sum())
        sh23 = 100.0 * float(sub_ab["lgv23"].sum()) / float(sub_ab["all23"].sum())
        sh24 = 100.0 * float(sub_ab["lgv24"].sum()) / float(sub_ab["all24"].sum())
        has25 = sub_ab["all25"].notna() & (sub_ab["all25"] > 0)
        sh25 = (
            100.0 * float(sub_ab.loc[has25, "lgv25"].sum()) / float(sub_ab.loc[has25, "all25"].sum())
            if has25.any()
            else float("nan")
        )
        n_man25 = int((sub_ab["m25"] == "manual_count").sum())
        r23 = sub_ab["r_23_22"].dropna()
        r24 = sub_ab["r_24_23"].dropna()
        return {
            "scope": scope,
            "group_name": group_name,
            "method_2023": m23_label,
            "n_links": int(len(sub_ab)),
            "n_static_metadata_changes_2022_2024": int(n_meta_chg),
            "mean_all_mv_2022": round(float(sub_ab["all22"].mean()), 1),
            "mean_lgv_2022": round(float(sub_ab["lgv22"].mean()), 1),
            "lgv_agg_pct_2022_2024": round(lgv_pct, 3),
            "cars_agg_pct_2022_2024": round(car_pct, 3),
            "all_mv_agg_pct_2022_2024": round(all_pct, 3),
            "lgv_share_2022_pct": round(sh22, 3),
            "lgv_share_2023_pct": round(sh23, 3),
            "lgv_share_2024_pct": round(sh24, 3),
            "mean_lgv_share_ratio_23_22": round(float(r23.mean()), 4) if len(r23) else np.nan,
            "sd_lgv_share_ratio_23_22": round(float(r23.std(ddof=1)), 4) if len(r23) > 1 else np.nan,
            "mean_lgv_share_ratio_24_23": round(float(r24.mean()), 4) if len(r24) else np.nan,
            "sd_lgv_share_ratio_24_23": round(float(r24.std(ddof=1)), 4) if len(r24) > 1 else np.nan,
            "n_manual_2025": n_man25,
            "lgv_share_2025_pct": round(sh25, 3) if np.isfinite(sh25) else np.nan,
        }

    rows: list[dict[str, Any]] = []
    study_groups = [
        ("inside_continuous_96", "automatic_counter", ab[(ab["ring_group"] == "inside_ulez") & (ab["m23"] == "automatic_counter")]),
        ("inside_gap_manual_26", "manual_count", ab[(ab["ring_group"] == "inside_ulez") & (ab["m23"] == "manual_count")]),
        ("inside_gap_estimated_2", "estimated_other", ab[(ab["ring_group"] == "inside_ulez") & (ab["m23"] == "estimated_other")]),
        ("ctrl_continuous_6", "automatic_counter", ab[(ab["ring_group"] == "outer_5_15km") & (ab["m23"] == "automatic_counter")]),
        ("ctrl_gap_manual_2", "manual_count", ab[(ab["ring_group"] == "outer_5_15km") & (ab["m23"] == "manual_count")]),
        ("ctrl_gap_estimated_8", "estimated_other", ab[(ab["ring_group"] == "outer_5_15km") & (ab["m23"] == "estimated_other")]),
    ]
    for gname, m23_lbl, sub_ab in study_groups:
        if not sub_ab.empty:
            rows.append(_summarize("london_study_area_15km", gname, m23_lbl, sub_ab))

    for reg_name in sorted(ab["region_name"].dropna().unique().tolist()):
        reg_tag = str(reg_name).replace(" ", "_")
        for m23_lbl in ("automatic_counter", "manual_count", "estimated_other"):
            sub_ab = ab[(ab["region_name"] == reg_name) & (ab["m23"] == m23_lbl)]
            if len(sub_ab) >= 2:
                rows.append(_summarize("dft_region_all_links", f"{reg_tag}_{m23_lbl}", m23_lbl, sub_ab))

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Open Loop Traffic Count Triangulation (M5 / PPML).")
    parser.parse_args()

    raw_lon, src_tag = _fetch_london_dft_aadf()
    lon_res = analyze_london_dft(raw_lon)
    reclass_audit = audit_dft_reclassification_yoy(raw_lon)
    split_audit = audit_dft_continuous_vs_gap_split(raw_lon)
    meta_audit = audit_dft_gap_year_metadata(raw_lon)
    extra = pd.DataFrame(check_paris_and_amsterdam_traffic())
    out = pd.concat([lon_res, extra], ignore_index=True)

    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    mw_res = analyze_london_multiwave_dft(raw_lon, src_tag=src_tag)
    out.to_csv(OUTPUT_TABLES_DIR / "traffic_triangulation.csv", index=False)
    reclass_audit.to_csv(OUTPUT_TABLES_DIR / "traffic_dft_reclassification_audit.csv", index=False)
    if not split_audit.empty:
        split_audit.to_csv(OUTPUT_TABLES_DIR / "traffic_continuous_split_audit.csv", index=False)
    if not meta_audit.empty:
        meta_audit.to_csv(OUTPUT_TABLES_DIR / "traffic_dft_gap_year_metadata_audit.csv", index=False)
    if not mw_res.empty:
        mw_res.to_csv(OUTPUT_TABLES_DIR / "london_multiwave_traffic_dft.csv", index=False)
    _plot_traffic_triangulation(out, OUTPUT_FIGURES_DIR / "traffic_triangulation.png")

    print(
        f"[traffic] Saved traffic_triangulation ({len(out)} rows), "
        f"traffic_dft_reclassification_audit ({len(reclass_audit)} rows), "
        f"traffic_continuous_split_audit ({len(split_audit)} rows), "
        f"traffic_dft_gap_year_metadata_audit ({len(meta_audit)} rows), london_src={src_tag}."
    )
    if not lon_res.empty:
        auto_in = lon_res[
            (lon_res["slice"].isin([HEADLINE_DFT_SLICE, "automatic_counter_both_years", "manual_count_both_years"]))
            & (lon_res["ring_group"] == "inside_ulez")
        ]
        print(
            auto_in[
                [
                    "slice",
                    "vehicle_class",
                    "n_count_points",
                    "n_control_points",
                    "n_clusters",
                    "did_vs_outer_5_15km_exact_pct",
                    "se_did_log_pts",
                    "p_did",
                ]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()
