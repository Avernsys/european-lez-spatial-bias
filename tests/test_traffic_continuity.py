"""Tests: Continuous-Automatic Link Restriction & Gap-Year Metadata Audit.

Verifies:
  1. Synthetic 3-year (2022-2024) and 4-year (2022-2025) window continuity flagging catches
     every link whose counting/estimation method changes (or is missing) inside the window.
  2. `filter_dft_estimation_slice(..., "automatic_counter_continuous")` strictly keeps only
     continuous-automatic links and refuses to silently fall back if continuity columns are absent.
  3. Real DfT data flags the exact 28 inside / 16 Outer-2023 / 10 control gap-year links in
     2022-2024 and 23 inside / 9 Outer-2023 / 0 control gap-year links in 2022-2025.
  4. Headline rows (`is_headline_spec == True`) in `traffic_triangulation.csv` and
     `london_multiwave_traffic_dft.csv` use ONLY `automatic_counter_continuous` with zero
     in-window method changes and reproduce the null continuous-automatic Wave 3 results.
  5. SI audit tables (`traffic_continuous_split_audit.csv`, `traffic_dft_gap_year_metadata_audit.csv`)
     reproduce 's exact split table and the manual-count class-share re-benchmarking signature.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.traffic_counts import (
    HEADLINE_DFT_SLICE,
    _fetch_london_dft_aadf,
    annotate_window_method_continuity,
    filter_dft_estimation_slice,
    flag_estimation_method_changes,
    prepare_london_dft_panel,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = REPO_ROOT / "outputs" / "tables"


def test_flag_estimation_method_changes_synthetic_3yr_and_4yr() -> None:
    """Explicitly flag any link whose estimation method changes or is missing inside a window."""
    synth_rows = [
        # cp 1: continuous automatic 2022-2025
        (1, 2022, "Automatic counter"),
        (1, 2023, "Automatic counter"),
        (1, 2024, "Automatic counter"),
        (1, 2025, "Automatic counter"),
        # cp 2: Auto -> Manual (2023) -> Auto -> Auto (2023 gap-year manual)
        (2, 2022, "Automatic counter"),
        (2, 2023, "Manual count"),
        (2, 2024, "Automatic counter"),
        (2, 2025, "Automatic counter"),
        # cp 3: Auto -> Estimated (2023) -> Auto -> Auto (2023 gap-year estimated)
        (3, 2022, "Automatic counter"),
        (3, 2023, "Estimated using AADF from previous year on this link"),
        (3, 2024, "Automatic counter"),
        (3, 2025, "Automatic counter"),
        # cp 4: Auto -> Dependent neighbouring (2023) -> Auto -> Auto
        (4, 2022, "Automatic counter"),
        (4, 2023, "Dependent on a neighbouring counted link"),
        (4, 2024, "Automatic counter"),
        (4, 2025, "Automatic counter"),
        # cp 5: Auto -> MISSING (2023) -> Auto -> Auto
        (5, 2022, "Automatic counter"),
        (5, 2024, "Automatic counter"),
        (5, 2025, "Automatic counter"),
        # cp 6: continuous manual 2022-2025 (no method change, but not automatic)
        (6, 2022, "Manual count"),
        (6, 2023, "Manual count"),
        (6, 2024, "Manual count"),
        (6, 2025, "Manual count"),
        # cp 7: continuous auto 2022-2024, then Manual in 2024? No: Auto 22, Auto 23, Manual 24, Auto 25
        # -> clean in 2022-2023, flagged in 2022-2025
        (7, 2022, "Automatic counter"),
        (7, 2023, "Automatic counter"),
        (7, 2024, "Manual count"),
        (7, 2025, "Automatic counter"),
    ]
    df_synth = pd.DataFrame(
        synth_rows, columns=["count_point_id", "year", "estimation_method_detailed"]
    )

    # 3-year window: 2022-2024
    fl_24 = flag_estimation_method_changes(df_synth, 2022, 2024).set_index("count_point_id")
    assert bool(fl_24.loc[1, "is_continuous_automatic"]) is True
    assert bool(fl_24.loc[1, "method_changed_in_window"]) is False

    for bad_id in (2, 3, 4, 5):
        assert bool(fl_24.loc[bad_id, "method_changed_in_window"]) is True, f"cp {bad_id} must be flagged"
        assert bool(fl_24.loc[bad_id, "is_continuous_automatic"]) is False
    assert bool(fl_24.loc[2, "has_manual_in_gap"]) is True
    assert bool(fl_24.loc[3, "has_estimated_in_gap"]) is True
    assert fl_24.loc[5, "method_trajectory"] == "automatic_counter->missing->automatic_counter"

    assert bool(fl_24.loc[6, "method_changed_in_window"]) is False
    assert bool(fl_24.loc[6, "is_continuous_automatic"]) is False

    # filter_dft_estimation_slice("automatic_counter_continuous") keeps ONLY cp 1
    kept_24 = filter_dft_estimation_slice(fl_24.reset_index(), HEADLINE_DFT_SLICE)
    assert list(kept_24["count_point_id"]) == [1]

    # Gap-year slice captures cp 2, 3, 4, 5 (endpoint-auto in 2022 & 2024, but not continuous)
    gap_24 = filter_dft_estimation_slice(fl_24.reset_index(), "automatic_counter_gap_year")
    assert sorted(gap_24["count_point_id"].tolist()) == [2, 3, 4, 5]

    # 4-year window: 2022-2025 flags BOTH 2023 gap (cp 2..5) AND 2024 gap (cp 7)
    fl_25 = flag_estimation_method_changes(df_synth, 2022, 2025).set_index("count_point_id")
    assert bool(fl_25.loc[7, "method_changed_in_window"]) is True
    assert bool(fl_25.loc[7, "has_manual_in_gap"]) is True
    assert bool(fl_25.loc[7, "is_continuous_automatic"]) is False
    kept_25 = filter_dft_estimation_slice(fl_25.reset_index(), HEADLINE_DFT_SLICE)
    assert list(kept_25["count_point_id"]) == [1]

    # Refuses to silently run automatic_counter_continuous without continuity metadata
    bare_bal = pd.DataFrame(
        {
            "count_point_id": [1],
            "est_method_clean_pre": ["automatic_counter"],
            "est_method_clean_post": ["automatic_counter"],
        }
    )
    with pytest.raises(ValueError, match="annotate_window_method_continuity"):
        filter_dft_estimation_slice(bare_bal, HEADLINE_DFT_SLICE)


def test_real_dft_panel_flags_exact_gap_year_links() -> None:
    """Flagging on real London DfT AADF reproduces the exact 28 inside / 10 control gap-year counts."""
    from pathlib import Path
    repo_root = Path(__file__).resolve().parents[1]
    if not (repo_root / "data" / "raw" / "lez" / "london" / "london_lez_clean.geojson").exists():
        pytest.skip("Raw London ULEZ polygon cache (data/raw/lez/) not downloaded locally")
    raw, _ = _fetch_london_dft_aadf()
    if raw.empty:
        pytest.skip("Raw DfT AADF CSVs unavailable")
    panel = prepare_london_dft_panel(raw, max_dist_km=15.0)

    # 2022 -> 2024
    fl24 = flag_estimation_method_changes(panel, 2022, 2024)
    ep24 = fl24[
        (fl24["est_method_clean_pre"] == "automatic_counter")
        & (fl24["est_method_clean_post"] == "automatic_counter")
    ]
    in24 = ep24[ep24["ring_group"] == "inside_ulez"]
    o23_24 = ep24[ep24["wave_ring"] == "outer_2023"]
    ct24 = ep24[ep24["ring_group"] == "outer_5_15km"]

    assert len(in24) == 124
    assert int(in24["is_continuous_automatic"].sum()) == 96
    assert int(in24["method_changed_in_window"].sum()) == 28
    assert int(in24.loc[in24["method_changed_in_window"], "has_manual_in_gap"].sum()) == 26
    assert int(in24.loc[in24["method_changed_in_window"], "has_estimated_in_gap"].sum()) == 2

    assert len(o23_24) == 52
    assert int(o23_24["is_continuous_automatic"].sum()) == 36
    assert int(o23_24["method_changed_in_window"].sum()) == 16

    assert len(ct24) == 16
    assert int(ct24["is_continuous_automatic"].sum()) == 6
    assert int(ct24["method_changed_in_window"].sum()) == 10
    assert int(ct24.loc[ct24["method_changed_in_window"], "has_manual_in_gap"].sum()) == 2
    assert int(ct24.loc[ct24["method_changed_in_window"], "has_estimated_in_gap"].sum()) == 8

    # 2022 -> 2025
    fl25 = flag_estimation_method_changes(panel, 2022, 2025)
    ep25 = fl25[
        (fl25["est_method_clean_pre"] == "automatic_counter")
        & (fl25["est_method_clean_post"] == "automatic_counter")
    ]
    in25 = ep25[ep25["ring_group"] == "inside_ulez"]
    o23_25 = ep25[ep25["wave_ring"] == "outer_2023"]
    ct25 = ep25[ep25["ring_group"] == "outer_5_15km"]

    assert len(in25) == 112
    assert int(in25["is_continuous_automatic"].sum()) == 89
    assert int(in25["method_changed_in_window"].sum()) == 23
    assert len(o23_25) == 43
    assert int(o23_25["is_continuous_automatic"].sum()) == 34
    assert int(o23_25["method_changed_in_window"].sum()) == 9
    assert len(ct25) == 5
    assert int(ct25["is_continuous_automatic"].sum()) == 5
    assert int(ct25["method_changed_in_window"].sum()) == 0


def test_headline_spec_uses_only_continuous_automatic_links() -> None:
    """Assert headline specification in output CSVs uses ONLY continuous-automatic links (zero gap changes)."""
    tri = pd.read_csv(TABLES_DIR / "traffic_triangulation.csv")
    mw = pd.read_csv(TABLES_DIR / "london_multiwave_traffic_dft.csv")

    lon_tri = tri[tri["city"] == "london"]
    for name, df in [("traffic_triangulation", lon_tri), ("london_multiwave_traffic_dft", mw)]:
        assert "is_headline_spec" in df.columns, f"{name} missing is_headline_spec"
        hl = df[df["is_headline_spec"] == True]  # noqa: E712
        non_hl = df[df["is_headline_spec"] == False]  # noqa: E712
        assert not hl.empty, f"{name} has no headline rows"
        assert set(hl["slice"].unique()) == {HEADLINE_DFT_SLICE}
        assert HEADLINE_DFT_SLICE not in set(non_hl["slice"].unique())
        assert (hl["n_links_method_changed_in_window_target"] == 0).all()
        assert (hl["n_links_method_changed_in_window_control"] == 0).all()
        assert (hl["dependent_neighbouring_share_pre_pct"] == 0.0).all()

    # Unified coordinate agreement on automatic_counter_continuous between tri & mw
    for vc in ("cars_and_taxis", "lgv_vans", "all_motor_vehicles", "hgv_3plus_axle", "hgv_2_rigid_axle", "hgv_trucks"):
        t_row = lon_tri[
            (lon_tri["slice"] == HEADLINE_DFT_SLICE)
            & (lon_tri["vehicle_class"] == vc)
            & (lon_tri["ring_group"] == "inside_ulez")
        ].iloc[0]
        m_row = mw[
            (mw["wave_comparison"] == "wave3_outer_2024_vs_2022")
            & (mw["slice"] == HEADLINE_DFT_SLICE)
            & (mw["vehicle_class"] == vc)
            & (mw["target_ring"] == "all_inside_ulez")
            & (mw["control_ring"] == "outer_5_15km")
        ].iloc[0]
        assert int(t_row["n_count_points"]) == int(m_row["n_links_target"]) == 96
        assert int(t_row["n_control_points"]) == int(m_row["n_links_control"]) == 6
        assert float(t_row["did_vs_outer_5_15km_exact_pct"]) == pytest.approx(
            float(m_row["did_exact_pct"]), abs=0.002
        )

    # Wave 3 2024 vs 2022 headline LGV results are null under continuous-automatic restriction vs outer_5_15km
    w3_24_all = mw[
        (mw["wave_comparison"] == "wave3_outer_2024_vs_2022")
        & (mw["slice"] == HEADLINE_DFT_SLICE)
        & (mw["target_ring"] == "all_inside_ulez")
        & (mw["control_ring"] == "outer_5_15km")
        & (mw["vehicle_class"] == "lgv_vans")
    ].iloc[0]
    assert int(w3_24_all["n_links_target"]) == 96 and int(w3_24_all["n_links_control"]) == 6
    assert bool(w3_24_all["small_control_flag"]) is True
    assert float(w3_24_all["did_exact_pct"]) == pytest.approx(-1.08, abs=0.05)
    assert float(w3_24_all["p_did"]) > 0.40

    w3_24_out = mw[
        (mw["wave_comparison"] == "wave3_outer_2024_vs_2022")
        & (mw["slice"] == HEADLINE_DFT_SLICE)
        & (mw["target_ring"] == "outer_2023")
        & (mw["control_ring"] == "outer_5_15km")
        & (mw["vehicle_class"] == "lgv_vans")
    ].iloc[0]
    assert int(w3_24_out["n_links_target"]) == 36 and int(w3_24_out["n_links_control"]) == 6
    assert bool(w3_24_out["small_control_flag"]) is True
    assert float(w3_24_out["did_exact_pct"]) == pytest.approx(-0.69, abs=0.05)
    assert float(w3_24_out["p_did"]) > 0.50

    # Wave 3 2025 vs 2022 headline LGV results under 4-year continuous-automatic restriction vs outer_5_15km
    w3_25_all = mw[
        (mw["wave_comparison"] == "wave3_outer_2025_vs_2022")
        & (mw["slice"] == HEADLINE_DFT_SLICE)
        & (mw["target_ring"] == "all_inside_ulez")
        & (mw["control_ring"] == "outer_5_15km")
        & (mw["vehicle_class"] == "lgv_vans")
    ].iloc[0]
    assert int(w3_25_all["n_links_target"]) == 89 and int(w3_25_all["n_links_control"]) == 5
    assert bool(w3_25_all["small_control_flag"]) is True
    assert float(w3_25_all["target_exact_pct_change"]) == pytest.approx(2.45, abs=0.05)
    assert float(w3_25_all["did_exact_pct"]) == pytest.approx(-3.83, abs=0.05)
    assert float(w3_25_all["p_did"]) > 0.10

    w3_25_out = mw[
        (mw["wave_comparison"] == "wave3_outer_2025_vs_2022")
        & (mw["slice"] == HEADLINE_DFT_SLICE)
        & (mw["target_ring"] == "outer_2023")
        & (mw["control_ring"] == "outer_5_15km")
        & (mw["vehicle_class"] == "lgv_vans")
    ].iloc[0]
    assert int(w3_25_out["n_links_target"]) == 34 and int(w3_25_out["n_links_control"]) == 5
    assert float(w3_25_out["target_exact_pct_change"]) == pytest.approx(2.47, abs=0.05)
    assert float(w3_25_out["did_exact_pct"]) == pytest.approx(-3.80, abs=0.05)
    assert float(w3_25_out["p_did"]) > 0.05

    # External non-commuter regional UK benchmark (>25 km) has large N_co & zero small-control flag
    w3_24_reg = mw[
        (mw["wave_comparison"] == "wave3_outer_2024_vs_2022")
        & (mw["slice"] == HEADLINE_DFT_SLICE)
        & (mw["target_ring"] == "all_inside_ulez")
        & (mw["control_ring"] == "regional_gt25km")
        & (mw["vehicle_class"] == "lgv_vans")
    ].iloc[0]
    assert int(w3_24_reg["n_links_target"]) == 96 and int(w3_24_reg["n_links_control"]) == 38
    assert bool(w3_24_reg["small_control_flag"]) is False

    w3_25_reg = mw[
        (mw["wave_comparison"] == "wave3_outer_2025_vs_2022")
        & (mw["slice"] == HEADLINE_DFT_SLICE)
        & (mw["target_ring"] == "all_inside_ulez")
        & (mw["control_ring"] == "regional_gt25km")
        & (mw["vehicle_class"] == "lgv_vans")
    ].iloc[0]
    assert int(w3_25_reg["n_links_target"]) == 89 and int(w3_25_reg["n_links_control"]) == 33
    assert bool(w3_25_reg["small_control_flag"]) is False


def test_continuous_split_and_metadata_audit_tables() -> None:
    """Verify SI audit tables reproduce the exact split table and metadata diagnosis."""
    sp = pd.read_csv(TABLES_DIR / "traffic_continuous_split_audit.csv")
    md = pd.read_csv(TABLES_DIR / "traffic_dft_gap_year_metadata_audit.csv")

    # 1. Exact reproduction of 's 6-row split table (2022->2024, vans & cars)
    raw24 = sp[(sp["row_type"] == "group_raw") & (sp["comparison"] == "wave3_outer_2024_vs_2022")]
    expected = [
        ("inside_ulez", "continuous_automatic", 96, 1.42, -1.43),
        ("inside_ulez", "gap_year_non_continuous", 28, -10.02, 1.06),
        ("inside_ulez", "all_endpoint_automatic", 124, -3.71, -0.30),
        ("outer_5_15km", "continuous_automatic", 6, 2.53, -0.32),
        ("outer_5_15km", "gap_year_non_continuous", 10, 0.71, -1.24),
        ("outer_5_15km", "all_endpoint_automatic", 16, 0.90, -1.12),
    ]
    for ring, sg, n_exp, van_exp, car_exp in expected:
        rv = raw24[(raw24["target_ring"] == ring) & (raw24["subgroup"] == sg) & (raw24["vehicle_class"] == "lgv_vans")].iloc[0]
        rc = raw24[(raw24["target_ring"] == ring) & (raw24["subgroup"] == sg) & (raw24["vehicle_class"] == "cars_and_taxis")].iloc[0]
        assert int(rv["n_links_target"]) == n_exp
        assert float(rv["raw_agg_pct_change"]) == pytest.approx(van_exp, abs=0.02)
        assert float(rc["raw_agg_pct_change"]) == pytest.approx(car_exp, abs=0.02)

    # Both 2024 and 2025 comparisons present, plus external regional benchmarks (>25 km & 30-80 km)
    assert {"wave3_outer_2024_vs_2022", "wave3_outer_2025_vs_2022"}.issubset(set(sp["comparison"]))
    assert {"outer_5_15km", "regional_gt25km", "regional_30_80km"}.issubset(
        set(sp.loc[sp["row_type"] == "did_contrast", "control_ring"])
    )

    # 2. Metadata audit confirms zero static metadata changes in 2022-2024 and proves
    #    manual-count class-share re-benchmarking signature inside & outside London
    study = md[md["scope"] == "london_study_area_15km"].set_index("group_name")
    assert (study["n_static_metadata_changes_2022_2024"] == 0).all()
    assert float(study.loc["inside_gap_manual_26", "mean_lgv_share_ratio_23_22"]) < 0.92
    assert float(study.loc["inside_gap_manual_26", "sd_lgv_share_ratio_23_22"]) > 0.05
    assert float(study.loc["inside_gap_manual_26", "sd_lgv_share_ratio_24_23"]) < 0.01
    assert float(study.loc["inside_continuous_96", "sd_lgv_share_ratio_23_22"]) < 0.01
    assert float(study.loc["inside_continuous_96", "sd_lgv_share_ratio_24_23"]) < 0.01
    # Control gap estimated links (8/10) received manual counts in 2025 and immediately plunged in LGV share
    assert int(study.loc["ctrl_gap_estimated_8", "n_manual_2025"]) >= 7
    assert float(study.loc["ctrl_gap_estimated_8", "lgv_share_2025_pct"]) < float(study.loc["ctrl_gap_estimated_8", "lgv_share_2024_pct"]) - 2.0

    # Outside-London replication in East of England
    reg = md[md["scope"] == "dft_region_all_links"].set_index("group_name")
    assert float(reg.loc["East_of_England_manual_count", "lgv_agg_pct_2022_2024"]) < -8.0
