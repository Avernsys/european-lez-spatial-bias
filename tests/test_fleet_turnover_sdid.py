"""Unit & integration tests for src/fleet_turnover_sdid.py ."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.fleet_turnover_sdid import (
    PURE_OUTER_9_CODES,
    _fast_sdid_point,
    _run_fleet_sdid_row,
    compute_pooled_caz_cohort_fp_permutation,
    screen_corporate_leasing_hqs,
)
from src.sdid_inference import estimate_sdid_point

REPO_ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = REPO_ROOT / "outputs" / "tables"


def test_corporate_leasing_hq_screen_catches_company_jump_and_preserves_private() -> None:
    """Algorithmic leasing-HQ guard flags company_share > 0.50 or pre |Delta ln| > 0.25."""
    quarters = ["2016 Q1", "2016 Q2", "2016 Q3", "2016 Q4", "2017 Q1"]
    rows = [
        # Normal LA
        {"ons_code": "E01", "ons_name": "Normal", "series": "cars_all_company", "2016 Q1": 2000, "2016 Q2": 2050, "2016 Q3": 2020, "2016 Q4": 2040, "2017 Q1": 2060},
        {"ons_code": "E01", "ons_name": "Normal", "series": "cars_all_total", "2016 Q1": 40000, "2016 Q2": 40200, "2016 Q3": 40300, "2016 Q4": 40500, "2017 Q1": 40600},
        {"ons_code": "E01", "ons_name": "Normal", "series": "cars_diesel_total", "2016 Q1": 15000, "2016 Q2": 15100, "2016 Q3": 15050, "2016 Q4": 14950, "2017 Q1": 14900},
        {"ons_code": "E01", "ons_name": "Normal", "series": "cars_diesel_private", "2016 Q1": 13500, "2016 Q2": 13550, "2016 Q3": 13500, "2016 Q4": 13450, "2017 Q1": 13400},
        # Leasing HQ (company_share = 0.70 AND huge jump)
        {"ons_code": "E02", "ons_name": "LeasingHQ", "series": "cars_all_company", "2016 Q1": 70000, "2016 Q2": 72000, "2016 Q3": 10000, "2016 Q4": 10500, "2017 Q1": 11000},
        {"ons_code": "E02", "ons_name": "LeasingHQ", "series": "cars_all_total", "2016 Q1": 100000, "2016 Q2": 102000, "2016 Q3": 40000, "2016 Q4": 40500, "2017 Q1": 41000},
        {"ons_code": "E02", "ons_name": "LeasingHQ", "series": "cars_diesel_total", "2016 Q1": 50000, "2016 Q2": 51000, "2016 Q3": 15000, "2016 Q4": 15100, "2017 Q1": 15200},
        # Private fleet in same LA stays smooth!
        {"ons_code": "E02", "ons_name": "LeasingHQ", "series": "cars_diesel_private", "2016 Q1": 12000, "2016 Q2": 12050, "2016 Q3": 11980, "2016 Q4": 11950, "2017 Q1": 11900},
    ]
    panel = pd.DataFrame(rows)
    flagged_tot, _ = screen_corporate_leasing_hqs(panel, quarters, quarters, "cars_diesel_total")
    flagged_priv, _ = screen_corporate_leasing_hqs(panel, quarters, quarters, "cars_diesel_private")
    assert "E02" in flagged_tot and "E01" not in flagged_tot
    assert "E02" not in flagged_priv and "E01" not in flagged_priv


def test_planted_truth_fleet_sdid_recovery_and_cwz_t_lt_10_guard() -> None:
    """SDID recovers a planted -0.10 log shock and enforces NaN p_cwz when T < 10."""
    rng = np.random.default_rng(42)
    T = 8  # Strictly < 10 -> p_cwz must be NaN!
    N_co = 25
    quarters = [f"2018 Q{i}" for i in range(1, 5)] + [f"2019 Q{i}" for i in range(1, 5)]
    time_fx = np.linspace(0.0, -0.08, T)
    unit_fx = rng.normal(9.5, 0.4, size=(N_co, 1))
    Y_co = unit_fx + time_fx[None, :] + rng.normal(0.0, 0.002, size=(N_co, T))
    y_tr = 10.2 + time_fx.copy()
    y_tr[5:] += -0.10  # Planted -10 log-pt shock in final 3 quarters

    rec, es = _run_fleet_sdid_row(
        experiment="planted_test",
        zone_group="synth",
        outcome="cars_diesel_private",
        keepership="Private",
        transform_type="log_level",
        policy_role="test",
        y_tr=y_tr,
        Y_co=Y_co,
        quarters=quarters,
        pre_quarters=quarters[:5],
        post_quarters=quarters[5:],
    )
    assert abs(rec["tau_sdid"] - (-0.10)) < 0.015
    assert np.isnan(rec["p_cwz"]), "CWZ conformal must be NaN when T < 10!"
    assert len(es) == T
    # Exact parity against src.sdid_inference.estimate_sdid_point
    t_fast = _fast_sdid_point(Y_co, y_tr, t_pre=5, compute_sc=False)[0]
    t_ref = estimate_sdid_point(Y_co, y_tr, t_pre=5)[0]
    assert abs(t_fast - t_ref) < 1e-6, f"Fast FISTA diverged from reference SDID: {t_fast} vs {t_ref}"


def test_locked_pure_outer_9_set_exact() -> None:
    assert len(PURE_OUTER_9_CODES) == 9
    assert "E09000002" in PURE_OUTER_9_CODES and "E09000029" in PURE_OUTER_9_CODES


def test_exported_fleet_turnover_tables_gate_g2() -> None:
    """verification on UK DfT, Donor SUTVA, and FR SDES CSVs once generated."""
    uk_p = TABLES_DIR / "fleet_turnover_uk_sdid.csv"
    sutva_p = TABLES_DIR / "fleet_donor_sutva_test.csv"
    fr_p = TABLES_DIR / "fleet_turnover_fr_sdes_sdid.csv"
    if not uk_p.exists() or not sutva_p.exists() or not fr_p.exists():
        pytest.skip("Wave 2a fleet CSVs not yet generated on this checkout.")

    uk = pd.read_csv(uk_p)
    assert "london_pure_outer_9_w2_yoy_velocity" in set(uk["experiment"])
    assert "london_pure_outer_9_w2_cumulative" in set(uk["experiment"])
    # Check petrol placebo & commercial-only CAZ placebo rows exist
    assert (uk["policy_role"] == "placebo_compliant_petrol").any()
    assert (uk["policy_role"] == "placebo_commercial_only_caz_private_diesel").any()
    # Keepership == Private for Cars primary
    cars_priv = uk[uk["outcome"] == "cars_diesel_private"]
    assert (cars_priv["keepership"] == "Private").all()

    sutva = pd.read_csv(sutva_p)
    assert (sutva["mde_80_pct"].dropna() > 0).all()
    assert (sutva["implied_donor_no2_bias_upper_pct"].dropna() >= 0).all()

    fr = pd.read_csv(fr_p)
    assert (fr["post_end_year"] <= 2024).all(), "FR SDES must truncate strictly <= PARC_2024!"
    assert "paris_a86_annulus_2019_ca5_nc" in set(fr["experiment"])
    assert "paris_a86_annulus_2021_ca4_only" in set(fr["experiment"])
    assert (fr["n_donors"] >= 35).all() or (fr[fr["zone_group"] != "fr_11_aq_donors"]["n_donors"] >= 35).all()
    # Check CWZ guard whenever T < 10
    short_fr = fr[(fr["t_pre"] + fr["t_post"]) < 10]
    if not short_fr.empty:
        assert short_fr["p_cwz"].isna().all()

    # T1-2: Quarterly HonestDiD uses block_months=1 (no artificial 128.0 cap on Pure-Outer-9 W2)
    po9_w2 = uk[(uk["experiment"] == "london_pure_outer_9_w2_cumulative") & (uk["outcome"] == "cars_diesel_private")].iloc[0]
    assert 15.0 < float(po9_w2["honestdid_mbar_star"]) < 25.0, f"Unexpected Pure-Outer-9 W2 M_bar*: {po9_w2['honestdid_mbar_star']}"
    assert (uk["honestdid_mbar_star"].dropna() < 120.0).all(), "Artificial 128.0 HonestDiD cap still present in UK fleet SDID"

    # T1-2: Pooled UK CAZ rows use exact K-distinct-donor cohort FP permutation (not Gaussian z-test)
    pooled = uk[uk["experiment"].str.startswith("pooled_uk_caz")]
    assert len(pooled) == 8
    assert pooled["notes"].str.contains("K-distinct-donor", na=False).all()


def test_pooled_caz_cohort_fp_permutation_exact_k_donor() -> None:
    """T1-2 regression: exact K-distinct-donor FP permutation preserves shared-donor correlation."""
    rng = np.random.default_rng(2026)
    donors = [f"E{i:03d}" for i in range(60)]
    common_shock = rng.normal(0.0, 0.04, size=len(donors))
    slot_taus = []
    slot_rmspes = []
    for _ in range(3):
        vals = common_shock + rng.normal(0.0, 0.015, size=len(donors))
        rmspes = rng.uniform(0.008, 0.014, size=len(donors))
        slot_taus.append({d: float(v) for d, v in zip(donors, vals)})
        slot_rmspes.append({d: float(r) for d, r in zip(donors, rmspes)})

    res = compute_pooled_caz_cohort_fp_permutation(
        treated_taus=np.array([-0.08, -0.06, -0.07]),
        treated_pre_rmspes=np.array([0.010, 0.011, 0.010]),
        slot_placebo_taus_by_donor=slot_taus,
        slot_placebo_rmspes_by_donor=slot_rmspes,
        n_perm=2000,
        seed=20260428,
    )
    assert res["n_common_donors"] == 60
    assert res["tau_pooled"] == pytest.approx(-0.07, abs=1e-12)
    assert 0.0 < res["p_fp_perm"] < 0.05
    assert res["ci_low"] < res["tau_pooled"] < res["ci_high"] < 0.0
