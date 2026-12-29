"""Unit & Contract Tests for (2015-2024 Initial vs. Tightening) & #35B (OGL v3.0 AQE Audit)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.audit_exterior_monitors import filter_aqe_reference_sites
from src.initial_vs_tightening_sdid import (
    classify_donor_purity_2015_2024,
    run_shared_donor_paired_permutation,
)
from src.staggered_lez_sdid import MADRID_M30_CUTOFF

REPO_ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = REPO_ROOT / "outputs" / "tables"


def test_donor_purity_blocklist_2015_2024() -> None:
    """Verify 2015-2019 donor-purity blocklist excludes Linz, Stavanger, Rotterdam ring, Veldhoven, UK CAP."""
    for bad in ("eu_linz", "eu_stavanger", "nl_schiedam", "nl_ridderkerk", "nl_vlaardingen", "nl_maassluis", "nl_veldhoven", "uk_manchester"):
        ok, reason = classify_donor_purity_2015_2024(bad)
        assert ok is False and reason != "pure_non_lez_urban", f"Failed to blocklist {bad}"
    for good in ("nl_groningen", "nl_nijmegen", "nl_heerlen", "nl_dordrecht", "uk_plymouth", "fr_bordeaux"):
        ok, reason = classify_donor_purity_2015_2024(good)
        assert ok is True and reason == "pure_non_lez_urban", f"Falsely excluded pure donor {good}"


def test_shared_donor_paired_permutation_synthetic() -> None:
    """Verify B=1,000 shared-donor paired permutation detects a real -0.10 initial-vs-tightening gap & preserves null."""
    rng = np.random.default_rng(7)
    donors = [f"d{i:02d}" for i in range(40)]
    pair_specs = []
    for k in range(5):
        # Correlated donor shocks across early & late periods
        u = rng.normal(0.0, 0.03, len(donors))
        pa = {d: float(u[i] + rng.normal(0.0, 0.02)) for i, d in enumerate(donors)}
        pb = {d: float(u[i] + rng.normal(0.0, 0.02)) for i, d in enumerate(donors)}
        pair_specs.append(({"tau_obs": -0.12, "placebo_by_donor": pa}, {"tau_obs": -0.02, "placebo_by_donor": pb}))
    res = run_shared_donor_paired_permutation(pair_specs, B=1000, seed=42)
    assert res["n_pairs"] == 5
    assert res["obs_mean_diff_log"] == pytest.approx(-0.10, abs=1e-12)
    assert res["p_perm_pair"] < 0.005
    assert res["p_signflip_exact"] == pytest.approx(2.0 / 32.0, abs=1e-12)
    assert res["ci_high_perm_log"] < 0.0


def test_aqe_sensor_exclusion_and_250m_laqn_deduplication() -> None:
    """Verify OGL v3.0 AirQualityEngland filter rejects indicative/sensor pods and deduplicates <=250 m LAQN."""
    aqe_meta = pd.DataFrame([
        {"site_id": "T54", "site_name": "Thurrock Purfleet", "parameter": "NO2", "latitude": 51.4820, "longitude": 0.2410},
        {"site_id": "POD1", "site_name": "Ealing Mesh (Sensor)", "parameter": "NO2", "latitude": 51.5130, "longitude": -0.3080},
        {"site_id": "TUBE1", "site_name": "Slough Diffusion Tube", "parameter": "NO2", "latitude": 51.5100, "longitude": -0.5950},
        {"site_id": "KUT004", "site_name": "Kingston Cromwell Road", "parameter": "NO2", "latitude": 51.4120, "longitude": -0.3010},
        {"site_id": "O3ONLY", "site_name": "Clean O3 Site", "parameter": "O3", "latitude": 51.5000, "longitude": -0.1000},
    ])
    laqn_coords = pd.DataFrame([
        {"raw_station_code": "KT4", "latitude": 51.41205, "longitude": -0.30105},  # ~6 m from KUT004
    ])
    out = filter_aqe_reference_sites(aqe_meta, laqn_coords, min_dedup_m=250.0).set_index("site_id")
    assert set(out.index) == {"T54", "KUT004"}
    assert bool(out.loc["T54", "distinct_gt250m_from_laqn"]) is True
    assert bool(out.loc["KUT004", "distinct_gt250m_from_laqn"]) is False
    assert float(out.loc["KUT004", "nearest_laqn_dist_m"]) < 50.0


def test_exported_wave2a_backfill_and_aqe_tables_gate_g2() -> None:
    """Verify exported 2015-2024 initial-vs.-tightening and OGL v3.0 AQE audit tables."""
    inv_p = TABLES_DIR / "donor_inventory_2015_2024.csv"
    z_p = TABLES_DIR / "initial_vs_tightening_zone_estimates.csv"
    pt_p = TABLES_DIR / "initial_vs_tightening_paired_tests.csv"
    aqe_p = TABLES_DIR / "london_aqe_reference_wave3_audit.csv"
    if not inv_p.exists() or not z_p.exists() or not aqe_p.exists():
        pytest.skip("Wave 2a backfill/AQE CSVs not yet generated on this checkout.")

    inv = pd.read_csv(inv_p)
    assert int(inv["in_pure_2015_2024_pool"].sum()) >= 35
    for bad in ("eu_linz", "eu_stavanger"):
        if bad in set(inv["city"]):
            assert bool(inv.set_index("city").loc[bad, "purity_passed"]) is False

    z = pd.read_csv(z_p)
    assert {"pan_eu_pure_2015_2024", "wn_eu_oxcgrt_pure_2015_2024", "decovid_pure_2015_2024", "no_de_purity"}.issubset(set(z["spec"].unique()))
    # primary Madrid M-30 truncated <= 2023-12-31
    mad_prim = z[z["episode_id"] == "madrid_m30_expansion_2022"]
    assert not mad_prim.empty and mad_prim["window"].str.endswith(MADRID_M30_CUTOFF).all()
    # Gate G2: max_lambda_weight well-behaved (<0.50) across primary pan_eu episodes
    prim_z = z[(z["spec"] == "pan_eu_pure_2015_2024") & (~z["is_sensitivity"].astype(bool))]
    assert (prim_z["max_lambda_weight"] < 0.50).all(), f"High lambda concentration: {prim_z[['episode_id','max_lambda_weight']].to_dict('records')}"

    pt = pd.read_csv(pt_p)
    assert {"initial_5city_minus_tightening_5city", "same_footprint_3city_initial_minus_tightening"}.issubset(set(pt["contrast"].unique()))
    assert (pt["n_perm_draws"] == 1000).all()
    p5 = pt[(pt["spec"] == "pan_eu_pure_2015_2024") & (pt["contrast"] == "initial_5city_minus_tightening_5city")]
    assert not p5.empty and int(p5["n_pairs"].iloc[0]) == 5
    p4 = pt[(pt["spec"] == "pan_eu_pure_2015_2024") & (pt["contrast"] == "initial_4city_loo_drop_madrid")]
    assert not p4.empty and int(p4["n_pairs"].iloc[0]) == 4

    aqe = pd.read_csv(aqe_p)
    assert {"kut_laqn_continuity_check", "aqe_wave3_external_sdid", "expanded_boundary_ceiling_mde"}.issubset(set(aqe["block"].unique()))
    b02 = aqe[aqe["subgroup"] == "expanded_0_2km_boundary_vs_4_15km"]
    assert not b02.empty and int(b02["n_sites_distinct_gt250m"].iloc[0]) >= 4
    b04 = aqe[aqe["subgroup"] == "expanded_0_4km_boundary_vs_4_15km"]
    assert not b04.empty and int(b04["n_sites_distinct_gt250m"].iloc[0]) >= 6
    # Verify KUT004-006 vs KT4-6 & LBS006 vs ST6 overlap Pearson r > 0.98
    kut = aqe[aqe["block"] == "kut_laqn_continuity_check"]
    assert len(kut) >= 4 and (kut["overlap_pearson_r"] > 0.98).all()
