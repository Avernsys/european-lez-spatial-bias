"""Unit & integration tests for src/mot_vkt_panel.py ."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.mot_vkt_panel import (
    UK_AQ_DONOR_PC_EXCL_S,
    classify_postcode_area,
    estimate_cell_weighted_ddd_webb,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = REPO_ROOT / "outputs" / "tables"


def test_postcode_classification_excludes_S_from_donors_and_maps_groups() -> None:
    """Postcode area `S` (Sheffield/Chesterfield overlap) MUST NOT be in donors or controls."""
    assert "S" not in UK_AQ_DONOR_PC_EXCL_S
    assert classify_postcode_area("S") == "uk_caz_sheffield_S_overlap"
    assert classify_postcode_area("SW") == "london_inner"
    assert classify_postcode_area("BR") == "london_outer"
    assert classify_postcode_area("B") == "uk_caz_car_targeting"
    assert classify_postcode_area("BA") == "uk_caz_commercial"
    assert classify_postcode_area("LS") == "uk_aq_donors_excl_S"
    assert classify_postcode_area("CV") == "uk_aq_donors_excl_S"
    assert classify_postcode_area("EH") == "uk_other_lez_excluded"
    assert classify_postcode_area("PL") == "uk_aq_donors_excl_S"
    assert classify_postcode_area("EX") == "gb_purified_control"


def test_cell_weighted_ddd_recovers_planted_effect_and_zero_null() -> None:
    """Saturated cell-weighted DDD recovers planted -0.08 effect even under asymmetric WFH area-time shock."""
    rng = np.random.default_rng(123)
    tr_pcs = {f"T{i}" for i in range(6)}
    co_pcs = {f"C{i}" for i in range(24)}
    pre_p = {"2019H1", "2019H2", "2020H1", "2020H2"}
    post_p = {"2021H2", "2022H1", "2022H2"}
    all_p = sorted(pre_p | post_p)

    rows = []
    for pc in sorted(tr_pcs | co_pcs):
        is_tr = pc in tr_pcs
        a_fx = rng.normal(0.0, 0.2)
        for hy in all_p:
            is_post = hy in post_p
            # Huge London-specific WFH shock (-0.25) hitting BOTH cohorts identically in treated areas!
            wfh_shock = -0.25 if (is_tr and is_post) else 0.0
            t_fx = -0.02 * all_p.index(hy)
            for cohort in ("diesel_pre_euro6", "petrol_compliant_old"):
                c_fx = 0.30 if cohort == "diesel_pre_euro6" else 0.0
                # Planted policy effect (-0.08) ONLY on treated areas * post * diesel_pre_euro6
                tau = -0.08 if (is_tr and is_post and cohort == "diesel_pre_euro6") else 0.0
                y = 8.8 + a_fx + t_fx + wfh_shock + c_fx + tau + rng.normal(0.0, 0.005)
                rows.append({
                    "postcode_area": pc,
                    "half_year": hy,
                    "cohort_bin": cohort,
                    "n_obs": int(rng.integers(500, 5000)),
                    "mean_ln_vkt": y,
                })
    df = pd.DataFrame(rows)
    res = estimate_cell_weighted_ddd_webb(
        df, tr_pcs, co_pcs, "diesel_pre_euro6", "petrol_compliant_old",
        pre_p, post_p, outcome_col="mean_ln_vkt", n_boot=199,
    )
    assert res["ok"] is True
    assert abs(res["beta_ddd"] - (-0.08)) < 0.008, f"DDD failed to isolate -0.08 from -0.25 WFH shock: {res}"
    assert res["p_webb_wcr"] < 0.05


def test_exported_mot_tables_gate_g2() -> None:
    """verification on DVSA MOT continuity, VKT/survival DDD, and relocation CSVs."""
    g0_p = TABLES_DIR / "mot_vehicle_id_continuity_audit.csv"
    ddd_p = TABLES_DIR / "mot_vkt_survival_ddd.csv"
    rel_p = TABLES_DIR / "mot_relocation_sutva_matrix.csv"
    if not g0_p.exists() or not ddd_p.exists() or not rel_p.exists():
        pytest.skip("Wave 2a MOT CSVs not yet generated on this checkout.")

    g0 = pd.read_csv(g0_p)
    assert len(g0) >= 8
    assert "selected_linkage_regime" in g0.columns
    assert "km_to_miles_breaks_dropped" in g0.columns

    ddd = pd.read_csv(ddd_p)
    assert {"cell_weighted_ddd_vkt", "cell_weighted_ddd_survival", "fixed_vintage_age4plus_log_count_sdid"}.issubset(
        set(ddd["estimand_family"].unique())
    )
    assert (ddd["policy_role"] == "placebo_commercial_only_caz_cars").any()

    rel = pd.read_csv(rel_p)
    assert "scrapped_or_exited_gb" in set(rel["dest_status"])
    assert "uk_aq_donors_excl_S" in set(rel["dest_status"])

    # T1-3: Exact WCR test-inversion (convex hull of {beta_0: p_WCR(beta_0) >= 0.05})
    ddd_only = ddd[ddd["estimand_family"].str.startswith("cell_weighted_ddd")]
    assert np.isfinite(ddd_only["ci_low"]).all() and np.isfinite(ddd_only["ci_high"]).all()
    zero_in = (ddd_only["ci_low"] <= 0.0) & (ddd_only["ci_high"] >= 0.0)
    p_ge_05 = ddd_only["p_primary"] >= 0.05
    # Whenever p_WCR(0) >= 0.05, 0 MUST lie inside the convex-hull WCR 95% CI
    assert zero_in[p_ge_05].all(), "WCR CI excludes 0 on a row with p_WCR(0) >= 0.05"
    # Across all 12 primary Table 4B rows (VKT + local survival, diesel vs petrol), exact two-way parity holds
    t4_rows = ddd_only[
        ddd_only["experiment"].isin({
            "london_inner_w2_cars", "london_pure_outer_w2_halo_cars", "london_commuter_ring_w2_cars",
            "uk_caz_car_targeting_cars", "uk_caz_commercial_placebo_cars", "uk_14_aq_donors_excl_S_sutva_w2",
        })
        & (ddd_only["cohort_contrast"] == "diesel_pre_euro6_vs_petrol_2006_2014")
        & (ddd_only["outcome"].isin({"ln_annual_vkt_miles", "local_survival_18m_prob"}))
    ]
    assert len(t4_rows) == 12
    t4_zero = (t4_rows["ci_low"] <= 0.0) & (t4_rows["ci_high"] >= 0.0)
    assert (t4_zero == (t4_rows["p_primary"] >= 0.05)).all()

    # T1-3: Hybrid share keeps only spatially aligned London + GB National rows with aligned GB numerator/denominator
    hyb = ddd[ddd["estimand_family"] == "hybrid_mot_veh0105_share"]
    assert set(hyb["experiment"]) == {"greater_london_hybrid_share", "gb_national_benchmark_hybrid_share"}
    gb_row = hyb[hyb["experiment"] == "gb_national_benchmark_hybrid_share"].iloc[0]
    assert int(gb_row["n_clusters_or_donors"]) >= 110
    assert 25.0 <= float(gb_row["ci_low"]) <= 35.0


def test_wcr_test_inversion_asymmetric_and_matches_p_boundary() -> None:
    """T1-3 regression: test-inverted Webb WCR CI is non-symmetric under heterogeneous treated clusters."""
    rng = np.random.default_rng(77)
    tr_pcs = {"T0", "T1", "T2", "T3"}
    co_pcs = {f"C{i}" for i in range(24)}
    pre_p = {"2019H1", "2019H2", "2020H1", "2020H2"}
    post_p = {"2021H2", "2022H1", "2022H2"}
    all_p = sorted(pre_p | post_p)
    tr_effects = {"T0": -0.02, "T1": -0.03, "T2": -0.04, "T3": -0.18}

    rows = []
    for pc in sorted(tr_pcs | co_pcs):
        a_fx = rng.normal(0.0, 0.1)
        for hy in all_p:
            is_post = hy in post_p
            for cohort in ("diesel_pre_euro6", "petrol_compliant_old"):
                tau = tr_effects[pc] if (pc in tr_pcs and is_post and cohort == "diesel_pre_euro6") else 0.0
                rows.append({
                    "postcode_area": pc,
                    "half_year": hy,
                    "cohort_bin": cohort,
                    "n_obs": 1000,
                    "mean_ln_vkt": 8.8 + a_fx + tau + rng.normal(0.0, 0.004),
                })
    res = estimate_cell_weighted_ddd_webb(
        pd.DataFrame(rows), tr_pcs, co_pcs, "diesel_pre_euro6", "petrol_compliant_old",
        pre_p, post_p, outcome_col="mean_ln_vkt", n_boot=399, seed=202604,
    )
    assert res["ok"] is True
    lo, hi, b = res["ci_low_webb"], res["ci_high_webb"], res["beta_ddd"]
    assert np.isfinite(lo) and np.isfinite(hi) and lo < b < hi
    # Asymmetric under skewed treated-cluster effects (would be ~0 under invalid symmetric beta +/- q*se)
    assert abs((hi - b) - (b - lo)) > 1e-3
    assert (res["p_webb_wcr"] >= 0.05) == (lo <= 0.0 <= hi)
