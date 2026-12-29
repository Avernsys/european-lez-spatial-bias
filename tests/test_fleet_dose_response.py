"""Unit and integration tests for verified-only compliance dose-response (`src/fleet_dose_response.py`)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.fleet_dose_response import (
    EXCLUDED_NO_OPEN_REGISTRY_ZONES,
    FLEET_CACHE_DIR,
    REPO_ROOT,
    TABLES_DIR,
    WEIGHTING_SCHEME_ID,
    _fit_ols_hc3_and_webb_wild_bootstrap,
    compute_leave_one_out_summary,
    fit_dersimonian_laird_metareg,
    get_nox_ef,
    ingest_econ_sdid_causal_table,
    parse_fr_sdes_fleet,
    parse_nl_rdw_fleet,
    parse_uk_dft_euro_distributions,
    reg_year_to_euro,
    run_fleet_dose_response_pipeline,
)


def test_no_hardcoded_home_paths_in_fleet_module() -> None:
    """Verify zero hardcoded `/home/` paths remain in src/fleet_dose_response.py."""
    src_text = (REPO_ROOT / "src" / "fleet_dose_response.py").read_text(encoding="utf-8")
    assert "/home/" not in src_text


def test_copert_eft_emission_factor_physics() -> None:
    assert get_nox_ef("car", "bev", 6) == 0.0
    assert get_nox_ef("lgv", "bev", 6) == 0.0
    for e in (4, 5, 6):
        assert get_nox_ef("car", "diesel", e) > get_nox_ef("car", "petrol", e)
        assert get_nox_ef("lgv", "diesel", e) > get_nox_ef("lgv", "petrol", e)
    assert get_nox_ef("hgv", "diesel", 6) < 0.25 * get_nox_ef("hgv", "diesel", 5)


def test_reg_year_to_euro_mapping() -> None:
    assert reg_year_to_euro("hgv", "diesel", 2013) == [(5, 1.0)]
    assert reg_year_to_euro("hgv", "diesel", 2014) == [(6, 1.0)]
    e2015 = dict(reg_year_to_euro("car", "diesel", 2015))
    assert np.isclose(sum(e2015.values()), 1.0)
    assert set(e2015.keys()) == {5, 6}


def test_open_fleet_registries_parse_cleanly() -> None:
    if not (FLEET_CACHE_DIR / "veh1111.ods").exists():
        pytest.skip("Raw fleet registry cache (data/fleet_cache/) not downloaded locally")
    uk_euro = parse_uk_dft_euro_distributions(FLEET_CACHE_DIR, geography="Great Britain")
    for vc in ("car", "lgv", "hgv", "bus"):
        assert (2021, vc, "diesel") in uk_euro
        assert np.isclose(sum(uk_euro[(2021, vc, "diesel")].values()), 1.0, atol=1e-6)
    fr_paris = parse_fr_sdes_fleet([FLEET_CACHE_DIR / "sdes_paris_all75.csv"], year_col="PARC_2021")
    assert sum(fr_paris.values()) > 500_000
    nl_rdw = parse_nl_rdw_fleet(FLEET_CACHE_DIR)
    assert nl_rdw[("hgv", "diesel", 6)] > nl_rdw[("hgv", "diesel", 5)]


def test_dersimonian_laird_metareg_and_loo_synthetic() -> None:
    rng = np.random.default_rng(123)
    x = np.linspace(0.5, 4.0, 12)
    se = np.full_like(x, 0.02)
    y = -0.01 - 0.03 * x + rng.normal(0, 0.005, size=len(x))
    X = np.column_stack([np.ones_like(x), x])
    res = fit_dersimonian_laird_metareg(y, se, X, ["intercept", "slope"])
    assert res["params"]["slope"]["coef"] < -0.025
    assert res["params"]["slope"]["p_value"] < 0.001
    ep_ids = ["london_wave1_central", "london_wave2_inner"] + [f"ep_{i}" for i in range(10)]
    loo = compute_leave_one_out_summary(y, se, X, ["intercept", "slope"], ep_ids, res["params"])
    assert np.isfinite(loo["slope"]["loo_drop_london_w1_coef"])
    assert np.isfinite(loo["slope"]["loo_drop_all_london_coef"])


def test_polygon_clipped_sdid_ingestion() -> None:
    wn_in = ingest_econ_sdid_causal_table(donor_pool="western_northern_eu_non_lez", spatial_scope="inside_polygon")
    wn_50 = ingest_econ_sdid_causal_table(donor_pool="western_northern_eu_non_lez", spatial_scope="inside_plus_50m_border")
    assert "london_wave1_central" in wn_in
    assert "caz_bath" not in wn_in  # zero_inside_flag = True (BHA4 at +9.52m)
    assert "caz_bath" in wn_50


def test_zero_proxy_zero_fallback_dose_response(tmp_path) -> None:
    """Verify zero proxy fleets, zero conv_fallback, strictly direct-target Track C (N=9), and WCR CI inversion."""
    if not (FLEET_CACHE_DIR / "veh1111.ods").exists():
        pytest.skip("Raw fleet registry cache (data/fleet_cache/) not downloaded locally")
    panel, meta, prov = run_fleet_dose_response_pipeline(n_boot=999, output_dir=tmp_path)

    # 1. Zero proxy fleets & zero conv_fallback anywhere in fitted panel or meta-regression!
    assert (~panel["uses_proxy_fleet"]).all()
    assert (~panel["conv_fallback_used"]).all()
    assert (~meta["uses_proxy_fleet"]).all()
    assert (~meta["conv_fallback_used"]).all()
    excl_ids = {x["episode_id"] for x in EXCLUDED_NO_OPEN_REGISTRY_ZONES}
    assert set(panel["episode_id"]).isdisjoint(excl_ids), "Excluded BE/ES proxy zones must NEVER enter fitted panel!"

    # 2. All 5 BE/ES zones recorded strictly as `excluded_no_open_registry` in provenance table
    excl_prov = prov[prov["episode_id"].isin(excl_ids)]
    assert len(excl_prov) == 5
    assert (excl_prov["provenance_status"] == "excluded_no_open_registry").all()
    assert (~excl_prov["included_in_verified_panel"]).all()

    # 3. Primary scope is strictly inside_polygon with Tracks A, B, and C present
    prim = meta[meta["spatial_scope"] == "inside_polygon"]
    assert not prim.empty
    assert set(prim["weighting_scheme"].unique()) == {WEIGHTING_SCHEME_ID}
    for trk in (
        "track_A_pre_nc_eft_nox_registry",
        "track_B_anpr_verified_only_delta_nc",
        "track_C_causal_first_stage_fleet_sdid",
    ):
        assert trk in set(prim["track"].unique())

    # 4. T1-3 Track C strict direct-target purity: N=9 inside_polygon, zero Portsmouth / London W1 proxy
    c_no2 = prim[(prim["track"] == "track_C_causal_first_stage_fleet_sdid") & (prim["outcome"] == "delta_ln_no2")]
    assert not c_no2.empty
    assert (c_no2["n_episodes"] == 9).all(), f"Expected Track C N=9 direct-target episodes, got {c_no2['n_episodes'].tolist()}"
    for eps_str in c_no2["episodes_included"]:
        ep_set = set(str(eps_str).split(";"))
        assert "caz_portsmouth" not in ep_set, "Class B exempt LGV placebo caz_portsmouth must not enter Track C"
        assert "london_wave1_central" not in ep_set, "Inner-W2 anticipation proxy london_wave1_central must not enter Track C"

    # 5. Webb wild bootstrap, HC3 OLS, and LOO checks
    a_no2 = prim[(prim["track"] == "track_A_pre_nc_eft_nox_registry") & (prim["outcome"] == "delta_ln_no2")]
    assert not a_no2.empty
    assert a_no2["p_webb_wls_boot"].notna().all()
    assert a_no2["p_webb_ols_boot"].notna().all()
    assert a_no2["loo_drop_london_w1_coef"].notna().all()
    assert a_no2["loo_drop_all_london_coef"].notna().all()

    # 6. Verify on-disk production CSV retains B=4999 and 100% WCR CI zero-inclusion parity
    disk_meta = pd.read_csv(TABLES_DIR / "compliance_saturation_metaregression.csv")
    assert (disk_meta["n_boot"] == 4999).all(), "Production compliance_saturation_metaregression.csv must be exported with B=4999"
    for pcol, lo, hi in [
        ("p_webb_wls_boot", "ci95_lo_webb_wls", "ci95_hi_webb_wls"),
        ("p_webb_ols_boot", "ci95_lo_webb_ols", "ci95_hi_webb_ols"),
    ]:
        z_in = (disk_meta[lo] <= 0.0) & (disk_meta[hi] >= 0.0)
        assert (z_in == (disk_meta[pcol] >= 0.05)).all()


def test_wcr_wild_bootstrap_test_inversion_asymmetric() -> None:
    """T1-3 regression: _fit_ols_hc3_and_webb_wild_bootstrap inverts p_WCR(beta_0)=0.05 (non-symmetric)."""
    x = np.array([0.4, 0.6, 0.8, 1.0, 1.3, 1.6, 2.8], dtype=float)
    y = np.array([-0.01, -0.02, -0.06, -0.03, -0.05, -0.08, -0.18], dtype=float)
    res = _fit_ols_hc3_and_webb_wild_bootstrap(y, x, weights=None, B=1999, seed=20260428)
    b1, lo, hi = res["coef_ols_hc3"], res["ci95_lo_webb"], res["ci95_hi_webb"]
    assert np.isfinite(lo) and np.isfinite(hi) and lo < b1 < hi
    assert abs((hi - b1) - (b1 - lo)) > 1e-4, f"WCR CI unexpectedly symmetric: {res}"
    assert (res["p_webb_wild_boot"] >= 0.05) == (lo <= 0.0 <= hi)
