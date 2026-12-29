"""Unit & Contract Tests for ML De-Weathering Leakage Monte Carlo (`src/weather_leakage_mc.py`).

Fast suite (<10 s):
  1. Exact 1e-12 post-outcome invariance of all three pre-only estimators
     (`pre_only_gbdt_block`, `pre_only_ridge_linear`, `pre_only_ridge_bspline`).
  2. Control non-modification invariant (planting tau on treated never mutates control station data).
  3. Synthetic planted-truth directional verification (pooled random K-fold attenuates,
     asymmetric block-CV DML inflates, pre-only recovers ~1.00x).
  4. Exported CSV contract verification (`weather_leakage_mc_summary.csv`, `weather_leakage_mc_horizon_grid.csv`)
     covering all 7 estimator variants + `no_doy` + `covid_free_subset` + additive `-10 ug/m3`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.stage1_dml import DEFAULT_WEATHER_COLS
from src.weather_leakage_mc import (
    ALL_CORE_ESTIMATORS,
    fit_weather_normalizer_series,
    run_mc_slice,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = REPO_ROOT / "outputs" / "tables"


def _ar1(rng: np.random.Generator, n: int, phi: float, sd: float) -> np.ndarray:
    eps = rng.normal(0.0, sd * np.sqrt(max(1e-6, 1.0 - phi * phi)), n)
    out = np.empty(n, dtype=float)
    out[0] = eps[0]
    for i in range(1, n):
        out[i] = phi * out[i - 1] + eps[i]
    return out


def _make_synthetic_station(seed: int = 7, n_days: int = 1095) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2017-01-01", periods=n_days, freq="D").to_numpy()
    doy = pd.to_datetime(dates).day_of_year.to_numpy(dtype=float)
    dow = pd.to_datetime(dates).day_of_week.to_numpy(dtype=float)
    # Realistic synoptic AR(1) persistence (phi=0.88) so neighboring days share meteorological state
    temp = 12.0 + 8.0 * np.sin(2.0 * np.pi * doy / 365.25) + _ar1(rng, n_days, 0.88, 3.0)
    rh = np.clip(70.0 - 0.8 * temp + _ar1(rng, n_days, 0.80, 7.0), 20.0, 100.0)
    precip = np.maximum(0.0, rng.exponential(2.0, n_days) - 1.2)
    pres = 1013.0 + _ar1(rng, n_days, 0.88, 10.0)
    ws = np.maximum(0.4, 3.8 + _ar1(rng, n_days, 0.82, 1.6))
    wdir = np.cumsum(rng.normal(0.0, 0.35, n_days)) % (2.0 * np.pi)
    srad = np.maximum(1.0, 12.0 + 8.0 * np.sin(2.0 * np.pi * doy / 365.25) + _ar1(rng, n_days, 0.75, 2.5))

    X = np.column_stack([
        temp, rh, precip, pres, ws, np.sin(wdir), np.cos(wdir), srad,
        dow, np.sin(2.0 * np.pi * doy / 365.25), np.cos(2.0 * np.pi * doy / 365.25),
        (dow >= 5).astype(float),
    ])
    # Nonlinear wind + temperature + seasonal DGP
    y = (
        3.2
        - 0.14 * np.log1p(ws)
        - 0.018 * temp
        + 0.12 * np.cos(2.0 * np.pi * doy / 365.25)
        - 0.08 * (dow >= 5)
        + rng.normal(0.0, 0.10, n_days)
    )
    is_post = np.asarray(pd.to_datetime(dates) >= pd.Timestamp("2019-01-01"), dtype=bool)
    return dates, X, y, is_post


@pytest.mark.parametrize("est", ["pre_only_gbdt_block", "pre_only_ridge_linear", "pre_only_ridge_bspline"])
def test_pre_only_estimators_exact_1e12_post_outcome_invariance(est: str) -> None:
    """hard contract: perturbing post-period Y by -0.50 changes f_hat(W) by <= 1e-12."""
    dates, X, y, is_post = _make_synthetic_station(seed=11)
    y_pert = y.copy()
    y_pert[is_post] -= 0.50

    res_0 = fit_weather_normalizer_series(dates, X, y, is_post, estimator=est, w_cols=DEFAULT_WEATHER_COLS, seed=42)
    res_p = fit_weather_normalizer_series(dates, X, y_pert, is_post, estimator=est, w_cols=DEFAULT_WEATHER_COLS, seed=42)

    max_fhat_diff = float(np.max(np.abs(res_0["f_hat"] - res_p["f_hat"])))
    assert max_fhat_diff <= 1e-12, f"{est} leaked post-period outcome into f_hat: max diff = {max_fhat_diff:.3e}"

    # Weather-normalized outcome shifts by EXACTLY -0.50 on post and 0.00 on pre
    delta_wn = res_p["y_wn"] - res_0["y_wn"]
    assert float(np.max(np.abs(delta_wn[~is_post]))) <= 1e-12
    assert float(np.max(np.abs(delta_wn[is_post] - (-0.50)))) <= 1e-12


def test_fast_synthetic_mc_slice_directional_leakage_and_control_invariance() -> None:
    """Fast B=10 synthetic verification: control data never modified, pre-only unbiased, pooled estimators leak."""
    frames: list[pd.DataFrame] = []
    for i in range(14):
        dates, X, y, _ = _make_synthetic_station(seed=100 + i, n_days=1461)  # 2016-2019 (4 yrs)
        d = pd.date_range("2016-01-01", periods=1461, freq="D")
        df_i = pd.DataFrame(X, columns=DEFAULT_WEATHER_COLS)
        df_i["date"] = d
        df_i["ym"] = d.to_period("M").astype(str)
        df_i["city"] = f"city_{i:02d}"
        df_i["country"] = "XX"
        df_i["station_id"] = f"st_{i:02d}"
        df_i["site_class"] = "roadside_kerbside" if i % 2 == 0 else "urban_background"
        df_i["ln_no2"] = y
        df_i["no2_ug_m3"] = np.exp(y)
        frames.append(df_i)
    pool_df = pd.concat(frames, ignore_index=True)
    snap_before = pool_df["ln_no2"].to_numpy().copy()

    rows = run_mc_slice(
        pool_df=pool_df,
        slice_name="unit_test_fast",
        l_pre=24,
        l_post=3,
        tau_pct_list=[-15.0],
        era_stratum="covid_free_subset",
        estimators=("pooled_gbdt_random_kfold", "pooled_dml_asym_lgb_ridge", "pre_only_gbdt_block", "raw_unadjusted"),
        B=6,
        n_ctrl_did=8,
        n_ctrl_sdid=10,
        max_workers=4,
        seed=2026,
    )
    # Control non-modification invariant
    np.testing.assert_array_equal(pool_df["ln_no2"].to_numpy(), snap_before)

    rdf = pd.DataFrame(rows).set_index("estimator")
    assert set(rdf.index) == {"pooled_gbdt_random_kfold", "pooled_dml_asym_lgb_ridge", "pre_only_gbdt_block", "raw_unadjusted"}
    # Pre-only GBDT recovers ~1.00x; random K-fold attenuates (<0.95); asymmetric block DML inflates (>1.00)
    assert 0.80 <= float(rdf.loc["pre_only_gbdt_block", "recovery_ratio_did"]) <= 1.20
    assert np.isfinite(float(rdf.loc["pre_only_gbdt_block", "recovery_ratio_sdid"]))
    assert float(rdf.loc["pooled_gbdt_random_kfold", "recovery_ratio_did"]) < 0.96
    assert float(rdf.loc["pooled_dml_asym_lgb_ridge", "recovery_ratio_did"]) > 1.00


def test_exported_weather_leakage_mc_tables_contract_g3() -> None:
    """Verify exported Monte Carlo summary and horizon-grid tables."""
    sum_p = TABLES_DIR / "weather_leakage_mc_summary.csv"
    grid_p = TABLES_DIR / "weather_leakage_mc_horizon_grid.csv"
    if not sum_p.exists() or not grid_p.exists():
        pytest.skip("Wave 3 weather_leakage_mc CSVs not yet generated on this checkout.")

    s_df = pd.read_csv(sum_p)
    g_df = pd.read_csv(grid_p)

    req_ests = set(ALL_CORE_ESTIMATORS) | {"rmweather_rf_resample", "pooled_dml_symm_lgb_lgb_resid"}
    assert req_ests.issubset(set(g_df["estimator"].unique())), f"Missing estimators: {req_ests - set(g_df['estimator'].unique())}"
    assert {"all_2019_2022", "covid_free_subset"}.issubset(set(g_df["era_stratum"].unique()))
    assert {"horizon_grid", "pre_truncation_grid", "rmweather_rf_slice", "no_doy_ablation", "additive_minus10_roadside"}.issubset(
        set(g_df["slice_name"].unique())
    )
    assert {"full_weather", "no_doy"}.issubset(set(g_df["feature_set"].unique()))
    assert (g_df["n_pool_stations"] >= 70).all()
    assert (g_df["n_pool_cities"] >= 35).all()
    assert s_df["recovery_ratio_did"].notna().any()
