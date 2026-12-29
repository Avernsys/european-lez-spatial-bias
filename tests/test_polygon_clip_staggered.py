"""Unit & Integration Tests for Wave 1B (#33): Polygon Clipping, ODbL Split & Proposition 1 Closure."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.fetch_policies import load_all_policy_polygons
from src.multicity_spatial_bias import MADRID_M30_CUTOFF, compute_prop1_exact_decomposition, select_inside_station_ids
from src.sdid_inference import estimate_sdid_point
from src.staggered_lez_sdid import SENSOR_EXCLUDE_RE, SPATIAL_SCOPES, filter_episode_df_by_spatial_scope
from src.station_coords import CANONICAL_TAG_COLS, assign_ring_band, load_all_station_polygon_tags
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = REPO_ROOT / "outputs" / "tables"


def test_prop1_exact_algebraic_closure_1e12_synthetic() -> None:
    """Proposition 1 monthly-log identity closes to <= 1e-12 on arbitrary panels."""
    rng = np.random.default_rng(42)
    N_co, T_pre, T_post = 20, 24, 18
    T = T_pre + T_post
    f_common = np.sin(np.linspace(0, 6 * np.pi, T)) * 0.15 + np.linspace(0, -0.08, T)
    Y_co = 3.2 + rng.normal(0, 0.25, size=(N_co, 1)) + f_common[None, :] + rng.normal(0, 0.03, size=(N_co, T))
    # True inside cut = -12%, ring halo cut = -5%
    y_in = 3.4 + f_common + rng.normal(0, 0.02, size=T)
    y_in[T_pre:] -= 0.12
    y_ring = 3.1 + f_common + rng.normal(0, 0.02, size=T)
    y_ring[T_pre:] -= 0.05

    dec = compute_prop1_exact_decomposition(y_in=y_in, y_ring=y_ring, Y_co=Y_co, t_pre=T_pre)
    lhs = dec["tau_local_did_monthly_log"] - dec["tau_sdid_in_log"]
    rhs = -dec["tau_sdid_ring_shared_w_log"] + dec["time_weight_wedge_log"]
    assert abs(lhs - rhs) <= 1e-12
    assert abs(dec["prop1_closure_residual"]) <= 1e-12
    # Local DiD attenuated by ring halo: |tau_local| < |tau_sdid_in|
    assert dec["tau_sdid_in_log"] < dec["tau_local_did_monthly_log"] < 0.0
    assert dec["tau_sdid_ring_shared_w_log"] < -0.02


def test_synthetic_two_ring_spatial_dilution_recovery() -> None:
    """Planted truth: polygon-clipping recovers true -15% inside cut diluted to -5% in citywide mean."""
    rng = np.random.default_rng(2026)
    N_co, T_pre, T_post = 18, 24, 12
    T = T_pre + T_post
    f_t = np.cos(np.linspace(0, 4 * np.pi, T)) * 0.12
    Y_co = 3.0 + rng.normal(0, 0.2, size=(N_co, 1)) + f_t[None, :] + rng.normal(0, 0.015, size=(N_co, T))

    # 1 inside station (-0.15) + 2 outer stations (0.00) -> citywide mean = -0.05
    y_in = 3.2 + f_t + rng.normal(0, 0.01, size=T)
    y_in[T_pre:] -= 0.15
    y_out1 = 3.0 + f_t + rng.normal(0, 0.01, size=T)
    y_out2 = 2.9 + f_t + rng.normal(0, 0.01, size=T)
    y_citywide = (y_in + y_out1 + y_out2) / 3.0

    tau_in, *_ = estimate_sdid_point(Y_co, y_in, t_pre=T_pre)
    tau_cw, *_ = estimate_sdid_point(Y_co, y_citywide, t_pre=T_pre)
    assert tau_in == pytest.approx(-0.15, abs=0.025)
    assert tau_cw == pytest.approx(-0.05, abs=0.025)
    assert (tau_in - tau_cw) < -0.07


def test_spatial_scope_filter_and_ring_bands() -> None:
    """Verify inside_polygon vs inside_plus_50m_border vs citywide_unclipped filter logic."""
    assert assign_ring_band(-10.0) == "inside"
    assert assign_ring_band(0.0) == "inside"
    assert assign_ring_band(9.5) == "0_2km"
    assert assign_ring_band(2500.0) == "2_4km"
    assert assign_ring_band(6000.0) == "4_15km"
    assert assign_ring_band(18000.0) == "gt_15km"

    df = pd.DataFrame(
        {
            "station_id": ["caz_bath_BHA4", "caz_bham_BIRR", "caz_bham_BMLD", "caz_bham_AGRN"],
            "raw_station_code": ["BHA4", "BIRR", "BMLD", "AGRN"],
            "no2_ug_m3": [30.0, 35.0, 22.0, 18.0],
        }
    )
    tags = pd.DataFrame(
        {
            "zone_id": ["caz_bath", "caz_birmingham", "caz_birmingham", "caz_birmingham"],
            "raw_station_code": ["BHA4", "BIRR", "BMLD", "AGRN"],
            "signed_dist_m": [9.5, 34.0, -500.0, 4840.0],
        }
    )
    # Bath has 0 stations inside_polygon, 1 inside_plus_50m_border
    bath_df = df[df["raw_station_code"] == "BHA4"]
    assert len(filter_episode_df_by_spatial_scope(bath_df, "caz_bath", "inside_polygon", tags)) == 0
    assert len(filter_episode_df_by_spatial_scope(bath_df, "caz_bath", "inside_plus_50m_border", tags)) == 1
    # Birmingham has BMLD inside_polygon, BMLD+BIRR inside_plus_50m_border, all 3 citywide_unclipped
    bham_df = df[df["raw_station_code"] != "BHA4"]
    assert set(filter_episode_df_by_spatial_scope(bham_df, "caz_birmingham", "inside_polygon", tags)["raw_station_code"]) == {"BMLD"}
    assert set(filter_episode_df_by_spatial_scope(bham_df, "caz_birmingham", "inside_plus_50m_border", tags)["raw_station_code"]) == {"BMLD", "BIRR"}
    assert set(filter_episode_df_by_spatial_scope(bham_df, "caz_birmingham", "citywide_unclipped", tags)["raw_station_code"]) == {"BMLD", "BIRR", "AGRN"}


def test_sensor_exclusion_regex_filters_low_cost_pods() -> None:
    """Verify non-AURN audit rejects low-cost/indicative sensor pods while keeping chemiluminescence sites."""
    import re

    pat = re.compile(SENSOR_EXCLUDE_RE, flags=re.IGNORECASE)
    for bad in ("Bath Guildhall (Sensor)", "Clarity Node-S 014", "Zephyr Air Pod", "AQMesh Roadside"):
        assert pat.search(bad), f"Failed to exclude sensor: {bad}"
    for good in ("Bath Chelsea House", "Birmingham Ladywood", "Kingston Cromwell Road"):
        assert not pat.search(good), f"Falsely excluded reference site: {good}"


def test_wave1b_exported_tables_contracts_c1_c2_c3_c4_c7() -> None:
    """Verify exported Wave 1B CSVs satisfy Contracts C1, C2, C3, C4, and C7 once generated."""
    open_poly_p = TABLES_DIR / "policy_polygons_summary.csv"
    osm_poly_p = TABLES_DIR / "policy_polygons_osm_odbl.csv"
    if not osm_poly_p.exists():
        pytest.skip("Wave 1B polygon tables not yet generated on this checkout.")

    # C7: Policy polygon ODbL split + statutory area guard
    open_poly = pd.read_csv(open_poly_p)
    osm_poly = pd.read_csv(osm_poly_p)
    assert list(open_poly.columns) == list(osm_poly.columns)
    assert (open_poly["polygon_license_class"] == "open_gov").all()
    assert (osm_poly["polygon_license_class"] == "odbl_1_0").all()
    assert not open_poly["license"].str.contains("ODbL", case=False, na=False).any()
    all_poly = load_all_policy_polygons(TABLES_DIR)
    assert all_poly["clean_geometry_valid"].all()
    required_zones = {
        "london", "paris", "paris_intramuros", "amsterdam",
        "caz_bath", "caz_bristol", "caz_birmingham", "caz_bradford",
        "caz_portsmouth", "caz_tyneside", "caz_sheffield", "lez_glasgow",
        "lez_lyon", "lez_brussels", "lez_antwerp", "lez_ghent",
        "lez_madrid", "lez_madrid_central_2018",
    }
    assert required_zones.issubset(set(all_poly["zone_id"]))

    # C1: Station polygon tags ODbL split + Paris 3-way split
    open_tags = pd.read_csv(TABLES_DIR / "staggered_lez_station_clip_detail.csv")
    osm_tags = pd.read_csv(TABLES_DIR / "staggered_lez_station_osm_tags.csv")
    assert list(open_tags.columns) == CANONICAL_TAG_COLS
    assert list(osm_tags.columns) == CANONICAL_TAG_COLS
    assert (open_tags["polygon_license_class"] == "open_gov").all()
    assert (osm_tags["polygon_license_class"] == "odbl_1_0").all()
    all_tags = load_all_station_polygon_tags(TABLES_DIR)
    assert {"paris_intramuros", "paris_a86_annulus", "paris_a86_full"}.issubset(set(all_tags["zone_id"]))
    assert all_tags["signed_dist_m"].notna().all() and all_tags["signed_dist_km"].notna().all()

    # Bath zero_inside_flag transparency
    clip_aud = pd.read_csv(TABLES_DIR / "staggered_lez_polygon_clip_audit.csv").set_index("zone_id")
    assert bool(clip_aud.loc["caz_bath", "zero_inside_flag"]) is True
    assert int(clip_aud.loc["caz_bath", "n_inside"]) == 0

    # C2: spatial_scope across all 7 staggered CSVs
    for fn in (
        "staggered_lez_zone_estimates.csv",
        "staggered_lez_pooled_results.csv",
        "staggered_lez_event_study.csv",
        "staggered_lez_enforcement_decomposition.csv",
        "staggered_lez_leave_one_out.csv",
        "staggered_lez_mc_all_24_rows.csv",
        "staggered_uk_decomposition_and_all9.csv",
    ):
        df = pd.read_csv(TABLES_DIR / fn)
        assert "spatial_scope" in df.columns, f"{fn} missing spatial_scope column"
        assert set(SPATIAL_SCOPES).issubset(set(df["spatial_scope"].unique())), f"{fn} missing scopes: {set(df['spatial_scope'].unique())}"

    # C4: Madrid M-30 cutoff <= 2023-12-31
    ze = pd.read_csv(TABLES_DIR / "staggered_lez_zone_estimates.csv")
    mad_ze = ze[ze["zone_id"] == "lez_madrid"]
    assert not mad_ze.empty
    assert mad_ze["window"].str.endswith(MADRID_M30_CUTOFF).all(), f"Madrid M-30 window violated C4: {mad_ze['window'].unique()}"

    # C3: Multi-city spatial control bias exact 1e-12 closure & 14+ cities / 15+ episodes
    sb = pd.read_csv(TABLES_DIR / "spatial_control_bias_multicity.csv")
    max_res = float(
        (
            (sb["tau_local_did_monthly_log"] - sb["tau_sdid_in_log"])
            - (-sb["tau_sdid_ring_shared_w_log"] + sb["time_weight_wedge_log"])
        )
        .abs()
        .max()
    )
    assert max_res <= 1e-12, f"Proposition 1 closure residual {max_res:.3e} > 1e-12"
    mad_sb = sb[sb["episode_id"] == "lez_madrid"]
    assert (mad_sb["win_end"] <= MADRID_M30_CUTOFF).all()
    assert sb["episode_id"].nunique() >= 15
    assert sb["city"].nunique() >= 14
    lt4 = sb[sb["n_ring"] < 4]
    assert lt4["p_local_conley_taber_ctrl"].isna().all(), "Control-only Conley-Taber must be NaN when n_ring < 4"
    # T1-1: Newly treated London wave counts strictly exclude already-treated core stations
    w2_rows = sb[sb["episode_id"] == "london_wave2_inner"]
    w3_rows = sb[sb["episode_id"] == "london_wave3_outer"]
    assert (w2_rows["n_inside"] == 11).all(), f"london_wave2_inner contaminated by central_2019: {w2_rows['n_inside'].tolist()}"
    assert (w3_rows["n_inside"] == 8).all(), f"london_wave3_outer contaminated by central_2019/inner_2021: {w3_rows['n_inside'].tolist()}"


def test_select_inside_station_ids_excludes_already_treated_london_waves() -> None:
    """T1-1 regression: Wave 2 excludes central_2019; Wave 3 excludes central_2019 and inner_2021."""
    st_meta = pd.DataFrame(
        {
            "station_id": ["c1", "c2", "i1", "i2", "o1", "o2", "ext1"],
            "signed_dist_m": [-5000.0, -4000.0, -2000.0, -500.0, -100.0, -50.0, 3000.0],
            "wave_zone": ["central_2019", "central_2019", "inner_2021", "inner_2021", "outer_2023", "outer_2023", "outside"],
        }
    )
    w1_ids = select_inside_station_ids(st_meta, inside_wave_zone="central_2019")
    w2_ids = select_inside_station_ids(st_meta, inside_wave_zone="inner_2021", exclude_wave_zones=("central_2019",))
    w3_ids = select_inside_station_ids(
        st_meta, inside_wave_zone="outer_2023", exclude_wave_zones=("central_2019", "inner_2021")
    )
    assert w1_ids == {"c1", "c2"}
    assert w2_ids == {"i1", "i2"}
    assert w3_ids == {"o1", "o2"}
    assert w2_ids.isdisjoint({"c1", "c2"})
    assert w3_ids.isdisjoint({"c1", "c2", "i1", "i2"})
