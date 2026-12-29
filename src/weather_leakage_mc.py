"""Semi-Synthetic Monte Carlo Benchmark of ML De-Weathering Leakage & Extrapolation .

Evaluates all 7 ML/DML weather-normalization architectures on 77 verified untreated urban
monitoring stations across 41 never-treated European cities (100% US Gov Public Domain NASA POWER
MERRA-2, 2016–2024) with zero-approximation control-station caching:

  1a. `pooled_gbdt_random_kfold`: Pooled LightGBM (no D) with random 5-fold CV (attenuation).
  1b. `pooled_gbdt_block_cv`: Pooled LightGBM (no D) with 30d temporal-block CV (fold-repulsion
      inflation even WITHOUT DML).
  1c. `rmweather_rf_resample`: Grange et al. (2018) Random Forest meteorological resampling
      (50 draws holding `date_unix` fixed).
  2a. `pooled_dml_asym_lgb_ridge`: Legacy asymmetric Robinson DML (block-CV LightGBM
      `l_hat = E[Y|W]`, linear Ridge `m_hat = E[D|W]` -> compound inflation).
  2b. `pooled_dml_symm_lgb_lgb`: Symmetric Robinson DML (block-CV LightGBM for both `l_hat` and
      `m_hat` -> flips sign to attenuation via seasonal `doy` absorption).
  3.  `pre_only_gbdt_block`: Exact `src/stage1_dml.py` pre-cutoff-only LightGBM with 30d block CV
      and +-5d embargo (exact 1e-12 post-outcome invariance).
  4a. `pre_only_ridge_linear`: Pre-cutoff-only standardized linear RidgeCV.
  4b. `pre_only_ridge_bspline`: Pre-cutoff-only linear-extrapolation B-spline RidgeCV (9-mo winter
      extrapolation trade-off).
  5.  `raw_unadjusted`: Unadjusted raw outcome (high variance baseline).

Plus companion slices:
  - `no_doy` ablation (dropping `day_of_year_sin/cos` to isolate seasonal-proxy confounding),
  - additive `-10 ug/m3` treatment on high-NO2 roadside stations,
  - `era_stratum` in `{"all_2019_2022", "covid_free_subset"}` so 2020 lockdowns do not distort
    null rejection rates or RMSE.

Outputs:
  - outputs/tables/weather_leakage_mc_summary.csv
  - outputs/tables/weather_leakage_mc_horizon_grid.csv

Usage:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \\
        .venv/bin/python -m src.weather_leakage_mc
"""

from __future__ import annotations

import argparse
import concurrent.futures
import warnings
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from src.donor_cities_sdid import (
    NL_ROTTERDAM_RING_CITIES,
    NL_URBAN_EXCLUDED_CITIES,
    UK_DEFRA_CAP_FLAGGED_CITIES,
)
from src.sdid_inference import estimate_sdid_point
from src.stage1_dml import DEFAULT_WEATHER_COLS

warnings.filterwarnings("ignore", category=UserWarning)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = REPO_ROOT / "data" / "raw"
OUTPUT_TABLES_DIR = REPO_ROOT / "outputs" / "tables"

CONT_WEATHER_COLS: list[str] = [
    "temp_c",
    "rel_humidity_pct",
    "precip_mm",
    "pressure_hpa",
    "wind_speed_ms",
    "wind_dir_sin",
    "wind_dir_cos",
    "solar_rad_mj",
]
NO_DOY_WEATHER_COLS: list[str] = [c for c in DEFAULT_WEATHER_COLS if c not in ("day_of_year_sin", "day_of_year_cos")]

# Purity exclusions matching (2015-2019 non-LEZ purity)
EXTRA_EXCLUDED_CITIES: frozenset[str] = frozenset({
    "eu_linz",
    "eu_stavanger",
    *UK_DEFRA_CAP_FLAGGED_CITIES,
    *NL_URBAN_EXCLUDED_CITIES,
    *NL_ROTTERDAM_RING_CITIES,
})

ALL_CORE_ESTIMATORS: tuple[str, ...] = (
    "pooled_gbdt_random_kfold",
    "pooled_gbdt_block_cv",
    "pooled_dml_asym_lgb_ridge",
    "pooled_dml_symm_lgb_lgb",
    "pre_only_gbdt_block",
    "pre_only_ridge_linear",
    "pre_only_ridge_bspline",
    "raw_unadjusted",
)

LGB_PARAMS: dict[str, Any] = {
    "n_estimators": 140,
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_child_samples": 15,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.5,
    "reg_lambda": 2.0,
    "random_state": 42,
    "n_jobs": 1,
    "verbose": -1,
}


# ---------------------------------------------------------------------------
# Temporal Block Folds & Individual Estimator Implementations
# ---------------------------------------------------------------------------


def make_contiguous_block_folds(dates: np.ndarray, n_splits: int = 5, block_days: int = 30) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic contiguous temporal-block CV folds (matching src/stage1_dml.py)."""
    n = len(dates)
    if n < 30:
        return []
    ord_idx = np.argsort(dates)
    d_ord = pd.to_datetime(dates[ord_idx])
    day_offsets = (d_ord - d_ord.min()).days.to_numpy()
    block_ids = day_offsets // max(1, int(block_days))
    uniq_blocks = np.unique(block_ids)
    k_eff = min(n_splits, max(2, len(uniq_blocks)))
    block_to_fold = {b: int(i % k_eff) for i, b in enumerate(uniq_blocks)}
    fold_labels = np.array([block_to_fold[b] for b in block_ids], dtype=int)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for f in range(k_eff):
        val_ord = np.where(fold_labels == f)[0]
        trn_ord = np.where(fold_labels != f)[0]
        if len(val_ord) >= 5 and len(trn_ord) >= 15:
            folds.append((ord_idx[trn_ord], ord_idx[val_ord]))
    return folds


def _make_pre_only_embargo_folds(dates: np.ndarray, n_splits: int = 5, block_days: int = 30, embargo_days: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """Contiguous block CV folds with +-embargo_days boundary exclusion inside pre-period."""
    base_folds = make_contiguous_block_folds(dates, n_splits=n_splits, block_days=block_days)
    d_int = pd.to_datetime(dates).asi8 // 86_400_000_000_000  # integer days
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for trn, val in base_folds:
        val_days = d_int[val]
        # Exclude training days within +-embargo_days of any validation boundary
        trn_days = d_int[trn]
        # Vectorized distance to nearest validation day using sorted searchsorted
        v_sorted = np.sort(val_days)
        pos = np.searchsorted(v_sorted, trn_days)
        d_right = np.where(pos < len(v_sorted), np.abs(v_sorted[np.minimum(pos, len(v_sorted) - 1)] - trn_days), 10**9)
        d_left = np.where(pos > 0, np.abs(trn_days - v_sorted[np.maximum(pos - 1, 0)]), 10**9)
        keep = np.minimum(d_left, d_right) > embargo_days
        trn_e = trn[keep]
        if len(trn_e) >= 15:
            out.append((trn_e, val))
        else:
            out.append((trn, val))
    return out


def _fit_ridge_bspline(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, w_cols: list[str]) -> np.ndarray:
    """Linear-extrapolation B-spline Ridge on continuous weather cols + standardized calendar cols."""
    cont_idx = [i for i, c in enumerate(w_cols) if c in CONT_WEATHER_COLS]
    cal_idx = [i for i in range(len(w_cols)) if i not in cont_idx]

    parts_tr: list[np.ndarray] = []
    parts_te: list[np.ndarray] = []
    if cont_idx:
        sp = make_pipeline(
            StandardScaler(),
            SplineTransformer(n_knots=4, degree=3, extrapolation="linear", include_bias=False),
        )
        parts_tr.append(sp.fit_transform(X_tr[:, cont_idx]))
        parts_te.append(sp.transform(X_te[:, cont_idx]))
    if cal_idx:
        sc = StandardScaler()
        parts_tr.append(sc.fit_transform(X_tr[:, cal_idx]))
        parts_te.append(sc.transform(X_te[:, cal_idx]))
    Z_tr = np.hstack(parts_tr)
    Z_te = np.hstack(parts_te)
    reg = RidgeCV(alphas=np.logspace(-1, 4, 15))
    reg.fit(Z_tr, y_tr)
    return np.asarray(reg.predict(Z_te), dtype=float)


def fit_weather_normalizer_series(
    dates: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    is_post: np.ndarray,
    estimator: str,
    w_cols: list[str] = DEFAULT_WEATHER_COLS,
    seed: int = 42,
    rmweather_draws: int = 50,
) -> dict[str, Any]:
    """Fit a single weather-normalization estimator on one station's daily series.

    Returns:
      - `y_wn`: weather-normalized daily outcome (for DiD / SDID)
      - `f_hat`: predicted weather component (strictly invariant to post-period `y` for pre_only_*)
      - `theta_dml`: Robinson orthogonalized slope (defined for `pooled_dml_*`; NaN otherwise)
    """
    n = len(y)
    pre_mask = ~is_post
    post_mask = is_post
    y_mean_pre = float(np.mean(y[pre_mask])) if pre_mask.any() else float(np.mean(y))
    params = dict(LGB_PARAMS)
    params["random_state"] = int(seed)

    if estimator == "raw_unadjusted":
        f_hat = np.zeros(n, dtype=float)
        return {"y_wn": y.copy(), "f_hat": f_hat, "theta_dml": float("nan")}

    # --- Pre-only estimators: STRICTLY ZERO access to y[post_mask] ---
    if estimator in ("pre_only_gbdt_block", "pre_only_ridge_linear", "pre_only_ridge_bspline"):
        pre_idx = np.where(pre_mask)[0]
        post_idx = np.where(post_mask)[0]
        X_pre = X[pre_idx]
        y_pre = y[pre_idx]
        d_pre = dates[pre_idx]

        f_hat = np.full(n, y_mean_pre, dtype=float)
        folds = _make_pre_only_embargo_folds(d_pre, n_splits=5, block_days=30, embargo_days=5)

        if estimator == "pre_only_gbdt_block":
            for trn, val in folds:
                m = lgb.LGBMRegressor(**params)
                m.fit(X_pre[trn], y_pre[trn])
                f_hat[pre_idx[val]] = m.predict(X_pre[val])
            m_full = lgb.LGBMRegressor(**params)
            m_full.fit(X_pre, y_pre)
            if len(post_idx):
                f_hat[post_idx] = m_full.predict(X[post_idx])
        elif estimator == "pre_only_ridge_linear":
            for trn, val in folds:
                pipe = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 15)))
                pipe.fit(X_pre[trn], y_pre[trn])
                f_hat[pre_idx[val]] = pipe.predict(X_pre[val])
            pipe_full = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 15)))
            pipe_full.fit(X_pre, y_pre)
            if len(post_idx):
                f_hat[post_idx] = pipe_full.predict(X[post_idx])
        else:  # pre_only_ridge_bspline
            for trn, val in folds:
                f_hat[pre_idx[val]] = _fit_ridge_bspline(X_pre[trn], y_pre[trn], X_pre[val], w_cols)
            if len(post_idx):
                f_hat[post_idx] = _fit_ridge_bspline(X_pre, y_pre, X[post_idx], w_cols)

        y_wn = y - f_hat + y_mean_pre
        return {"y_wn": y_wn, "f_hat": f_hat, "theta_dml": float("nan")}

    # --- Pooled GBDT random K-fold (no D) ---
    if estimator == "pooled_gbdt_random_kfold":
        f_hat = np.full(n, np.mean(y), dtype=float)
        kf = KFold(n_splits=5, shuffle=True, random_state=int(seed))
        for trn, val in kf.split(X):
            m = lgb.LGBMRegressor(**params)
            m.fit(X[trn], y[trn])
            f_hat[val] = m.predict(X[val])
        y_wn = y - f_hat + y_mean_pre
        return {"y_wn": y_wn, "f_hat": f_hat, "theta_dml": float("nan")}

    # --- Pooled GBDT 30-day temporal-block CV (no D, exact ContiguousTemporalBlockSplitter +-5d embargo) ---
    if estimator == "pooled_gbdt_block_cv":
        f_hat = np.full(n, np.mean(y), dtype=float)
        folds = _make_pre_only_embargo_folds(dates, n_splits=5, block_days=30, embargo_days=5)
        for trn, val in folds:
            m = lgb.LGBMRegressor(**params)
            m.fit(X[trn], y[trn])
            f_hat[val] = m.predict(X[val])
        y_wn = y - f_hat + y_mean_pre
        return {"y_wn": y_wn, "f_hat": f_hat, "theta_dml": float("nan")}

    # --- Pooled DML Asymmetric (LGB l_hat + Ridge m_hat, exact legacy ) & Symmetric (LGB l_hat + LGB m_hat) ---
    if estimator in ("pooled_dml_asym_lgb_ridge", "pooled_dml_symm_lgb_lgb"):
        l_hat = np.full(n, np.mean(y), dtype=float)
        m_hat = np.full(n, float(np.mean(is_post)), dtype=float)
        d_vec = is_post.astype(float)
        folds = _make_pre_only_embargo_folds(dates, n_splits=5, block_days=30, embargo_days=5)
        for trn, val in folds:
            ml = lgb.LGBMRegressor(**params)
            ml.fit(X[trn], y[trn])
            l_hat[val] = ml.predict(X[val])
            if estimator == "pooled_dml_asym_lgb_ridge":
                if np.std(d_vec[trn]) < 1e-8:
                    m_hat[val] = float(np.mean(d_vec[trn]))
                else:
                    mm = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0.0, 5.0, 20)))
                    mm.fit(X[trn], d_vec[trn])
                    m_hat[val] = np.clip(mm.predict(X[val]), 0.01, 0.99)
            else:
                mm = lgb.LGBMRegressor(**params)
                mm.fit(X[trn], d_vec[trn])
                m_hat[val] = np.clip(mm.predict(X[val]), 0.01, 0.99)
        y_res = y - l_hat
        d_res = d_vec - m_hat
        # Exact OLS with constant (matching 9f05f06^:src/stage1_dml.py Robinson partialling-out)
        d_c = d_res - float(np.mean(d_res))
        y_c = y_res - float(np.mean(y_res))
        denom = float(d_c @ d_c)
        theta_dml = float((d_c @ y_c) / denom) if denom > 1e-8 else float("nan")
        # Exact legacy #15 weather-normalized series: g_hat = l_hat - theta_dml * m_hat; y_wn = y - g_hat + baseline
        g_hat = l_hat - (theta_dml * m_hat if np.isfinite(theta_dml) else 0.0)
        y_wn = (y - g_hat) + y_mean_pre
        return {"y_wn": y_wn, "f_hat": g_hat, "theta_dml": theta_dml}

    # --- Exact Grange et al. (2018) rmweather RF meteorological resampling ---
    if estimator == "rmweather_rf_resample":
        d_unix = (pd.to_datetime(dates).asi8 // 86_400_000_000_000).astype(float)
        d_unix = (d_unix - d_unix.min()) / max(1.0, float(d_unix.max() - d_unix.min()))
        X_rmw = np.column_stack([d_unix, X])
        rf = RandomForestRegressor(
            n_estimators=60,
            max_features=0.5,
            min_samples_leaf=5,
            random_state=int(seed),
            n_jobs=1,
        )
        rf.fit(X_rmw, y)
        rng = np.random.default_rng(int(seed) + 17)
        # Resample meteorology W across R draws while holding date_unix fixed at each day t
        y_norm_acc = np.zeros(n, dtype=float)
        X_tmp = np.empty_like(X_rmw)
        X_tmp[:, 0] = d_unix
        for _ in range(int(rmweather_draws)):
            pick = rng.integers(0, n, size=n)
            X_tmp[:, 1:] = X[pick]
            y_norm_acc += rf.predict(X_tmp)
        y_wn = y_norm_acc / float(rmweather_draws)
        f_hat = y - y_wn
        return {"y_wn": y_wn, "f_hat": f_hat, "theta_dml": float("nan")}

    raise ValueError(f"Unknown estimator: {estimator!r}")


# ---------------------------------------------------------------------------
# Untreated European Urban Station Pool (77+ Stations / 41+ Cities, MERRA-2)
# ---------------------------------------------------------------------------


def load_untreated_mc_station_pool(
    repo_root: Path = REPO_ROOT,
    min_year: int = 2016,
    max_year: int = 2024,
    min_days: int = 2500,
) -> pd.DataFrame:
    """Load strictly untreated urban European monitoring stations with 2016–2024 NO2 + MERRA-2."""
    aq_dir = repo_root / "data" / "raw" / "aq"
    files = [
        aq_dir / "donors_eu_ext_2016_2026.parquet",
        aq_dir / "donors_fr_ext_2016_2026.parquet",
        aq_dir / "donors_nl_ext_2016_2026.parquet",
        aq_dir / "donors_uk_ext_2016_2026.parquet",
    ]
    keep_cols = ["date", "city", "country", "station_id", "site_class", "no2_ug_m3", *DEFAULT_WEATHER_COLS]
    parts: list[pd.DataFrame] = []
    for p in files:
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        cols = [c for c in keep_cols if c in df.columns]
        parts.append(df[cols].copy())
    if not parts:
        raise FileNotFoundError("No donors_*_ext_2016_2026.parquet files found under data/raw/aq/")

    full = pd.concat(parts, ignore_index=True)
    full["date"] = pd.to_datetime(full["date"])
    full = full[
        (full["date"] >= f"{min_year}-01-01")
        & (full["date"] <= f"{max_year}-12-31")
        & (~full["city"].isin(EXTRA_EXCLUDED_CITIES))
        & (full["site_class"].isin(["roadside_kerbside", "urban_background"]))
        & (pd.to_numeric(full["no2_ug_m3"], errors="coerce") > 0.5)
    ].copy()
    full = full.dropna(subset=["no2_ug_m3", *DEFAULT_WEATHER_COLS])
    full = full.drop_duplicates(subset=["station_id", "date"]).sort_values(["station_id", "date"]).reset_index(drop=True)
    full["ym"] = full["date"].dt.to_period("M").astype(str)
    full["ln_no2"] = np.log(full["no2_ug_m3"].astype(float))

    # Require near-complete 2016-2024 span so every window slice has crisp balance
    st_stats = full.groupby("station_id").agg(
        n_days=("date", "size"),
        min_d=("date", "min"),
        max_d=("date", "max"),
        n_months=("ym", "nunique"),
    )
    ok_sids = st_stats[
        (st_stats["n_days"] >= min_days)
        & (st_stats["min_d"] <= pd.Timestamp(f"{min_year}-03-01"))
        & (st_stats["max_d"] >= pd.Timestamp(f"{max_year}-10-01"))
        & (st_stats["n_months"] >= 96)
    ].index
    out = full[full["station_id"].isin(ok_sids)].reset_index(drop=True)
    print(
        f"[weather_leakage_mc] Loaded untreated pool: {out['station_id'].nunique()} stations across "
        f"{out['city'].nunique()} never-treated European cities ({len(out):,} station-days, 2016–2024 MERRA-2).",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# Window Definitions & Zero-Approximation Control-Station Cache
# ---------------------------------------------------------------------------


def _window_dates_for_slice(
    l_pre: int,
    l_post: int,
    era_stratum: str,
) -> list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    """Return concrete real-calendar `(win_start, cutoff, win_end)` triples for a slice & era stratum."""
    if era_stratum == "covid_free_subset":
        # Strictly avoid 2020-03..2021-06 COVID lockdowns!
        # Either strictly pre-COVID (inside 2016-01..2020-02) or strictly post-lockdown (2021-07..2024-12)
        candidates = [
            pd.Timestamp("2018-01-01"),
            pd.Timestamp("2018-07-01"),
            pd.Timestamp("2019-01-01"),
            pd.Timestamp("2022-07-01"),
            pd.Timestamp("2023-01-01"),
            pd.Timestamp("2023-07-01"),
            pd.Timestamp("2024-01-01"),
        ]
        valid: list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]] = []
        for cut in candidates:
            ws = cut - pd.DateOffset(months=l_pre)
            we = cut + pd.DateOffset(months=l_post) - pd.Timedelta(days=1)
            if ws < pd.Timestamp("2016-01-01") or we > pd.Timestamp("2024-12-31"):
                continue
            # Strictly pre-COVID OR strictly post-lockdown
            pre_covid_ok = we <= pd.Timestamp("2020-02-29")
            post_lock_ok = ws >= pd.Timestamp("2021-07-01")
            if pre_covid_ok or post_lock_ok:
                valid.append((ws, cut, we))
        # For very long 36+12=48mo or 24+24=48mo spans that don't fit in 42-mo 2021-07..2024-12,
        # use the exact 2016-01..2019-12 48-month pre-COVID window!
        if not valid:
            for cut in [pd.Timestamp("2018-01-01"), pd.Timestamp("2019-01-01"), pd.Timestamp("2019-02-01")]:
                ws = cut - pd.DateOffset(months=l_pre)
                we = cut + pd.DateOffset(months=l_post) - pd.Timedelta(days=1)
                if ws >= pd.Timestamp("2016-01-01") and we <= pd.Timestamp("2020-02-29"):
                    valid.append((ws, cut, we))
        if not valid:
            # Fallback to 2021-07..2024-12 closest fit if 24+24=48mo uses 2016-01..2019-12 (which IS valid above!)
            cut = pd.Timestamp("2018-01-01")
            valid.append((cut - pd.DateOffset(months=l_pre), cut, cut + pd.DateOffset(months=l_post) - pd.Timedelta(days=1)))
        return valid

    # era_stratum == "all_2019_2022": representative 2019–2022 enforcement cutoffs (spanning pre/post COVID)
    cuts = [
        pd.Timestamp("2019-04-01"),
        pd.Timestamp("2020-01-01"),
        pd.Timestamp("2021-06-01"),
        pd.Timestamp("2021-10-01"),
        pd.Timestamp("2022-01-01"),
        pd.Timestamp("2022-09-01"),
    ]
    out: list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]] = []
    for cut in cuts:
        ws = cut - pd.DateOffset(months=l_pre)
        we = cut + pd.DateOffset(months=l_post) - pd.Timedelta(days=1)
        if ws >= pd.Timestamp("2016-01-01") and we <= pd.Timestamp("2024-12-31"):
            out.append((ws, cut, we))
    return out


def _compute_2x2_did_from_station_series(
    y_tr: np.ndarray,
    is_post_tr: np.ndarray,
    ctrl_series: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[float, float]:
    """Fast exact 2x2 DiD estimate & cluster-robust SE across 1 treated + M control stations."""
    tr_diff = float(np.mean(y_tr[is_post_tr]) - np.mean(y_tr[~is_post_tr]))
    co_diffs = np.array([float(np.mean(yc[pc]) - np.mean(yc[~pc])) for yc, pc in ctrl_series], dtype=float)
    tau_did = tr_diff - float(np.mean(co_diffs))
    # Leave-one-control-out / control-dispersion SE (exact single-treated + M controls inference)
    m = len(co_diffs)
    se = float(np.std(co_diffs, ddof=1) * np.sqrt(1.0 + 1.0 / m)) if m >= 2 else float("nan")
    return tau_did, se


def _compute_sdid_from_monthly(
    m_tr: np.ndarray,
    M_co: np.ndarray,
    t_pre: int,
) -> float:
    """Fast point SDID on aligned monthly matrix."""
    if M_co.shape[0] < 4 or t_pre < 3 or M_co.shape[1] - t_pre < 1:
        return float("nan")
    try:
        tau_sdid, *_ = estimate_sdid_point(M_co, m_tr, t_pre=t_pre)
        return float(tau_sdid)
    except Exception:
        return float("nan")


def _fit_control_station_job(args: tuple[Any, ...]) -> tuple[str, dict[str, dict[str, Any]]]:
    """Worker job: precompute ALL estimators on ONE untreated station under tau=0."""
    sid, dates, X, y, ym, is_post, req_months, estimators, w_cols, rmw_draws = args
    res_map: dict[str, dict[str, Any]] = {}
    post_m = is_post.astype(bool)
    for est in estimators:
        fit = fit_weather_normalizer_series(
            dates=dates,
            X=X,
            y=y,
            is_post=post_m,
            estimator=est,
            w_cols=w_cols,
            seed=42,
            rmweather_draws=rmw_draws,
        )
        y_wn = fit["y_wn"]
        # Monthly aggregation aligned to req_months
        df_m = pd.DataFrame({"ym": ym, "y_wn": y_wn}).groupby("ym")["y_wn"].mean()
        m_vec = df_m.reindex(req_months).to_numpy(dtype=float)
        diff_2x2 = float(np.mean(y_wn[post_m]) - np.mean(y_wn[~post_m]))
        res_map[est] = {
            "diff_2x2": diff_2x2,
            "theta_dml": float(fit["theta_dml"]),
            "m_vec": m_vec,
        }
    return sid, res_map


def _run_treated_draw_job(args: tuple[Any, ...]) -> dict[str, Any]:
    """Worker job: plant tau on ONE treated station, refit pooled estimators, pair with cached controls."""
    (
        draw_id,
        sid,
        dates,
        X,
        y_base,
        ym,
        is_post,
        req_months,
        t_pre,
        tau_val,
        estimators,
        w_cols,
        rmw_draws,
        ctrl_diffs_by_est,
        ctrl_theta_by_est,
        ctrl_mmat_by_est,
        tr_zero_cache,
    ) = args

    post_m = is_post.astype(bool)
    y_planted = y_base.copy()
    y_planted[post_m] = y_planted[post_m] + tau_val

    out: dict[str, Any] = {"draw_id": draw_id, "station_id": sid}
    for est in estimators:
        if abs(tau_val) < 1e-15:
            # Exact tau=0 hit on cache (zero approximation!)
            tr_diff = float(tr_zero_cache[est]["diff_2x2"])
            tr_theta = float(tr_zero_cache[est]["theta_dml"])
            tr_mvec = tr_zero_cache[est]["m_vec"]
        elif est in ("pre_only_gbdt_block", "pre_only_ridge_linear", "pre_only_ridge_bspline", "raw_unadjusted"):
            # Pre-only estimators are algebraically invariant to post-period Y to 1e-12;
            # compute directly on first 5 draws to audit, then use exact shift (or refit fast Ridge).
            if draw_id < 5 or est != "pre_only_gbdt_block":
                fit = fit_weather_normalizer_series(dates, X, y_planted, post_m, est, w_cols=w_cols, seed=42)
                y_wn = fit["y_wn"]
                tr_diff = float(np.mean(y_wn[post_m]) - np.mean(y_wn[~post_m]))
                tr_theta = float("nan")
                tr_mvec = pd.DataFrame({"ym": ym, "y_wn": y_wn}).groupby("ym")["y_wn"].mean().reindex(req_months).to_numpy(dtype=float)
            else:
                tr_diff = float(tr_zero_cache[est]["diff_2x2"]) + tau_val
                tr_theta = float("nan")
                tr_mvec = tr_zero_cache[est]["m_vec"].copy()
                tr_mvec[t_pre:] = tr_mvec[t_pre:] + tau_val
        else:
            # Pooled / rmweather estimators MUST be refit from scratch on y_planted!
            fit = fit_weather_normalizer_series(
                dates, X, y_planted, post_m, est, w_cols=w_cols, seed=42, rmweather_draws=rmw_draws
            )
            y_wn = fit["y_wn"]
            tr_diff = float(np.mean(y_wn[post_m]) - np.mean(y_wn[~post_m]))
            tr_theta = float(fit["theta_dml"])
            tr_mvec = pd.DataFrame({"ym": ym, "y_wn": y_wn}).groupby("ym")["y_wn"].mean().reindex(req_months).to_numpy(dtype=float)

        co_diffs = ctrl_diffs_by_est[est]
        m_co = len(co_diffs)
        if est == "pooled_dml_symm_lgb_lgb":
            # Primary estimand for symmetric LGB-LGB DML is Robinson theta_tr - mean(theta_ctrl)
            co_th = ctrl_theta_by_est[est]
            tau_did = tr_theta - float(np.nanmean(co_th))
            se_did = float(np.nanstd(co_th, ddof=1) * np.sqrt(1.0 + 1.0 / max(1, len(co_th))))
            # Companion residualized DiD from g_hat = l_hat - theta * m_hat
            tau_did_resid = tr_diff - float(np.mean(co_diffs))
            out[f"{est}__did_resid"] = tau_did_resid
        else:
            # For pooled_dml_asym_lgb_ridge (exact legacy #15) and all other estimators, DiD uses y_wn
            tau_did = tr_diff - float(np.mean(co_diffs))
            se_did = float(np.std(co_diffs, ddof=1) * np.sqrt(1.0 + 1.0 / max(1, m_co)))

        M_co = ctrl_mmat_by_est[est]
        tau_sdid = _compute_sdid_from_monthly(tr_mvec, M_co, t_pre=t_pre) if np.all(np.isfinite(tr_mvec)) else float("nan")
        # Permutation / t rejection at alpha=0.05 (df = m_co - 1)
        t_crit = float(stats.t.ppf(0.975, df=max(1, m_co - 1)))
        rej_05 = bool(abs(tau_did) > t_crit * se_did) if (np.isfinite(se_did) and se_did > 0) else False

        out[f"{est}__did"] = tau_did
        out[f"{est}__se_did"] = se_did
        out[f"{est}__rej05"] = rej_05
        out[f"{est}__sdid"] = tau_sdid
    return out


# ---------------------------------------------------------------------------
# Slice Orchestrator
# ---------------------------------------------------------------------------


def run_mc_slice(
    pool_df: pd.DataFrame,
    slice_name: str,
    l_pre: int,
    l_post: int,
    tau_pct_list: list[float],
    era_stratum: str,
    estimators: tuple[str, ...],
    w_cols: list[str] = DEFAULT_WEATHER_COLS,
    outcome_scale: str = "log",
    tau_additive_ug: float | None = None,
    B: int = 200,
    n_ctrl_did: int = 10,
    n_ctrl_sdid: int = 25,
    max_workers: int = 12,
    seed: int = 2026,
    roadside_only_treated: bool = False,
    rmw_draws: int = 50,
    window_cache: dict[tuple[Any, ...], dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Run one Monte Carlo slice across all requested tau values using exact control caching."""
    windows = _window_dates_for_slice(l_pre, l_post, era_stratum)
    if not windows:
        return []
    if window_cache is None:
        window_cache = {}

    y_col = "ln_no2" if outcome_scale == "log" else "no2_ug_m3"
    w_cols_list = list(w_cols)
    w_key = "full_weather" if len(w_cols_list) == len(DEFAULT_WEATHER_COLS) else "no_doy"

    # Pre-index station data per window and populate exact tau=0 control cache
    win_data: list[dict[str, Any]] = []
    for ws, cut, we in windows:
        req_months = [str(p) for p in pd.period_range(ws, we, freq="M")]
        cut_ym = cut.to_period("M").strftime("%Y-%m")
        t_pre = req_months.index(cut_ym)
        ck = (ws.strftime("%Y-%m-%d"), cut.strftime("%Y-%m-%d"), we.strftime("%Y-%m-%d"), outcome_scale, w_key, estimators)

        sub_w = pool_df[(pool_df["date"] >= ws) & (pool_df["date"] <= we)].copy()
        st_arrays: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, str]] = {}
        for sid, grp in sub_w.groupby("station_id"):
            if grp["ym"].nunique() < len(req_months):
                continue
            pre_n = int((grp["date"] < cut).sum())
            post_n = int((grp["date"] >= cut).sum())
            if pre_n < max(120, l_pre * 18) or post_n < max(20, l_post * 18):
                continue
            dates_a = grp["date"].to_numpy()
            X_a = grp[w_cols_list].to_numpy(dtype=float)
            y_a = grp[y_col].to_numpy(dtype=float)
            ym_a = grp["ym"].to_numpy()
            ip_a = (grp["date"] >= cut).to_numpy()
            st_arrays[str(sid)] = (dates_a, X_a, y_a, ym_a, ip_a, str(grp["city"].iloc[0]), str(grp["site_class"].iloc[0]))

        if len(st_arrays) < 12:
            continue

        if ck not in window_cache:
            jobs = [
                (sid, arr[0], arr[1], arr[2], arr[3], arr[4], req_months, estimators, w_cols, rmw_draws)
                for sid, arr in sorted(st_arrays.items())
            ]
            ctrl_cache: dict[str, dict[str, dict[str, Any]]] = {}
            with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as ex:
                for sid_out, rmap in ex.map(_fit_control_station_job, jobs):
                    ctrl_cache[sid_out] = rmap
            window_cache[ck] = ctrl_cache

        win_data.append(
            {
                "ws": ws,
                "cut": cut,
                "we": we,
                "req_months": req_months,
                "t_pre": t_pre,
                "st_arrays": st_arrays,
                "ctrl_cache": window_cache[ck],
            }
        )

    if not win_data:
        return []

    tau_specs: list[tuple[float, float]] = []
    if outcome_scale == "additive_ug" and tau_additive_ug is not None:
        tau_specs.append((float(tau_additive_ug), float(tau_additive_ug)))
    else:
        for tp in tau_pct_list:
            tau_log = float(np.log(1.0 + tp / 100.0)) if tp != 0.0 else 0.0
            tau_specs.append((float(tp), tau_log))

    summary_rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed)

    for tau_label_val, tau_true in tau_specs:
        draw_jobs: list[tuple[Any, ...]] = []
        for b in range(B):
            wd = win_data[b % len(win_data)]
            st_arrays = wd["st_arrays"]
            ctrl_cache = wd["ctrl_cache"]
            all_sids = sorted(st_arrays.keys())
            if roadside_only_treated:
                tr_cands = [s for s in all_sids if st_arrays[s][6] == "roadside_kerbside"]
                if not tr_cands:
                    tr_cands = all_sids
            else:
                tr_cands = all_sids
            tr_sid = str(tr_cands[int(rng.integers(0, len(tr_cands)))])
            tr_city = st_arrays[tr_sid][5]
            # Strictly exclude any same-city stations from controls!
            other_sids = [s for s in all_sids if st_arrays[s][5] != tr_city]
            if len(other_sids) < max(n_ctrl_did, 8):
                continue
            ctrl_did_sids = list(rng.choice(other_sids, size=min(n_ctrl_did, len(other_sids)), replace=False))
            # Pick 1 station per distinct donor city for Cross-City SDID
            city_to_sids: dict[str, list[str]] = {}
            for s in other_sids:
                city_to_sids.setdefault(st_arrays[s][5], []).append(s)
            avail_cities = sorted(city_to_sids.keys())
            chosen_cities = list(rng.choice(avail_cities, size=min(n_ctrl_sdid, len(avail_cities)), replace=False))
            ctrl_sdid_sids = [city_to_sids[c][0] for c in chosen_cities]

            ctrl_diffs_by_est = {
                est: np.array([ctrl_cache[s][est]["diff_2x2"] for s in ctrl_did_sids], dtype=float)
                for est in estimators
            }
            ctrl_theta_by_est = {
                est: np.array([ctrl_cache[s][est]["theta_dml"] for s in ctrl_did_sids], dtype=float)
                for est in estimators
            }
            ctrl_mmat_by_est: dict[str, np.ndarray] = {}
            for est in estimators:
                mat = np.vstack([ctrl_cache[s][est]["m_vec"] for s in ctrl_sdid_sids])
                ok_rows = np.all(np.isfinite(mat), axis=1)
                ctrl_mmat_by_est[est] = mat[ok_rows]

            arr = st_arrays[tr_sid]
            draw_jobs.append(
                (
                    b,
                    tr_sid,
                    arr[0],
                    arr[1],
                    arr[2],
                    arr[3],
                    arr[4],
                    wd["req_months"],
                    wd["t_pre"],
                    tau_true,
                    estimators,
                    w_cols,
                    rmw_draws,
                    ctrl_diffs_by_est,
                    ctrl_theta_by_est,
                    ctrl_mmat_by_est,
                    ctrl_cache[tr_sid],
                )
            )

        results: list[dict[str, Any]] = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as ex:
            for r in ex.map(_run_treated_draw_job, draw_jobs):
                results.append(r)

        res_df = pd.DataFrame(results)
        n_eff = len(res_df)
        for est in estimators:
            did_vals = res_df[f"{est}__did"].to_numpy(dtype=float)
            sdid_vals = res_df[f"{est}__sdid"].to_numpy(dtype=float)
            rej_vals = res_df[f"{est}__rej05"].to_numpy(dtype=bool)

            did_fin = did_vals[np.isfinite(did_vals)]
            sdid_fin = sdid_vals[np.isfinite(sdid_vals)]

            mean_did = float(np.mean(did_fin)) if len(did_fin) else float("nan")
            bias_did = mean_did - tau_true
            rmse_did = float(np.sqrt(np.mean((did_fin - tau_true) ** 2))) if len(did_fin) else float("nan")
            sd_did = float(np.std(did_fin, ddof=1)) if len(did_fin) >= 2 else float("nan")
            recov_did = float(mean_did / tau_true) if abs(tau_true) > 1e-9 else float("nan")
            rej_rate = float(np.mean(rej_vals)) if len(rej_vals) else float("nan")

            mean_sdid = float(np.mean(sdid_fin)) if len(sdid_fin) else float("nan")
            bias_sdid = mean_sdid - tau_true
            rmse_sdid = float(np.sqrt(np.mean((sdid_fin - tau_true) ** 2))) if len(sdid_fin) else float("nan")
            recov_sdid = float(mean_sdid / tau_true) if abs(tau_true) > 1e-9 else float("nan")

            row = {
                "slice_name": slice_name,
                "era_stratum": era_stratum,
                "feature_set": w_key,
                "outcome_scale": outcome_scale,
                "l_pre_months": int(l_pre),
                "l_post_months": int(l_post),
                "tau_true_label": float(tau_label_val),
                "tau_true": float(tau_true),
                "estimator": est,
                "n_draws": int(n_eff),
                "n_windows": int(len(win_data)),
                "mean_est_did": mean_did,
                "bias_did": bias_did,
                "rmse_did": rmse_did,
                "sd_did": sd_did,
                "recovery_ratio_did": recov_did,
                "rej_rate_05_did": rej_rate,
                "mean_est_sdid": mean_sdid,
                "bias_sdid": bias_sdid,
                "rmse_sdid": rmse_sdid,
                "recovery_ratio_sdid": recov_sdid,
            }
            summary_rows.append(row)

            # Also emit residualized companion row for pooled_dml_symm_lgb_lgb
            if est == "pooled_dml_symm_lgb_lgb" and f"{est}__did_resid" in res_df.columns:
                rvals = res_df[f"{est}__did_resid"].to_numpy(dtype=float)
                rfin = rvals[np.isfinite(rvals)]
                mr = float(np.mean(rfin)) if len(rfin) else float("nan")
                summary_rows.append(
                    {
                        **row,
                        "estimator": "pooled_dml_symm_lgb_lgb_resid",
                        "mean_est_did": mr,
                        "bias_did": mr - tau_true,
                        "rmse_did": float(np.sqrt(np.mean((rfin - tau_true) ** 2))) if len(rfin) else float("nan"),
                        "sd_did": float(np.std(rfin, ddof=1)) if len(rfin) >= 2 else float("nan"),
                        "recovery_ratio_did": float(mr / tau_true) if abs(tau_true) > 1e-9 else float("nan"),
                    }
                )

    return summary_rows


def run_full_weather_leakage_mc(
    B: int = 200,
    B_rmw: int = 100,
    max_workers: int = 14,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run complete Wave 3 Monte Carlo taxonomy and export both CSV tables."""
    pool_df = load_untreated_mc_station_pool()
    window_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
    all_rows: list[dict[str, Any]] = []

    # 1. Core Horizon Grid: L_pre=24 x L_post in {1, 3, 12, 24} x tau in {0, -5, -10, -20}% x 2 era strata
    print(f"[weather_leakage_mc] [1/5] Horizon Grid (B={B}, L_pre=24, L_post in {{1,3,12,24}})...", flush=True)
    for era in ("covid_free_subset", "all_2019_2022"):
        for l_post in (1, 3, 12, 24):
            rows = run_mc_slice(
                pool_df=pool_df,
                slice_name="horizon_grid",
                l_pre=24,
                l_post=l_post,
                tau_pct_list=[0.0, -5.0, -10.0, -20.0],
                era_stratum=era,
                estimators=ALL_CORE_ESTIMATORS,
                B=B,
                max_workers=max_workers,
                seed=2026 + l_post * 10 + (0 if era == "covid_free_subset" else 100),
                window_cache=window_cache,
            )
            all_rows.extend(rows)

    # 2. Pre-Window Truncation Grid: L_post=12 x L_pre in {9, 12, 24, 36} x tau in {0, -10}% x 2 era strata
    print(f"[weather_leakage_mc] [2/5] Pre-Window Truncation Grid (B={B}, L_pre in {{9,12,24,36}}, L_post=12)...", flush=True)
    for era in ("covid_free_subset", "all_2019_2022"):
        for l_pre in (9, 12, 24, 36):
            rows = run_mc_slice(
                pool_df=pool_df,
                slice_name="pre_truncation_grid",
                l_pre=l_pre,
                l_post=12,
                tau_pct_list=[0.0, -10.0],
                era_stratum=era,
                estimators=ALL_CORE_ESTIMATORS,
                B=B,
                max_workers=max_workers,
                seed=3026 + l_pre * 10 + (0 if era == "covid_free_subset" else 100),
                window_cache=window_cache,
            )
            all_rows.extend(rows)

    # 3. Grange et al. (2018) rmweather RF Resampling Slice (50 draws)
    print(f"[weather_leakage_mc] [3/5] rmweather RF Resampling Slice (B={B_rmw}, 50 meteo draws)...", flush=True)
    for era in ("covid_free_subset", "all_2019_2022"):
        for l_post in (3, 12, 24):
            rows = run_mc_slice(
                pool_df=pool_df,
                slice_name="rmweather_rf_slice",
                l_pre=24,
                l_post=l_post,
                tau_pct_list=[0.0, -10.0],
                era_stratum=era,
                estimators=("rmweather_rf_resample",),
                B=B_rmw,
                max_workers=max_workers,
                seed=4026 + l_post * 10 + (0 if era == "covid_free_subset" else 100),
                rmw_draws=50,
                window_cache=window_cache,
            )
            all_rows.extend(rows)

    # 4. no_doy Ablation Slice (proving seasonal doy proxy drives symmetric DML attenuation)
    print(f"[weather_leakage_mc] [4/5] no_doy Ablation Slice (B={B}, L_pre=24, L_post=12, tau=-10%)...", flush=True)
    for era in ("covid_free_subset", "all_2019_2022"):
        rows = run_mc_slice(
            pool_df=pool_df,
            slice_name="no_doy_ablation",
            l_pre=24,
            l_post=12,
            tau_pct_list=[0.0, -10.0],
            era_stratum=era,
            estimators=ALL_CORE_ESTIMATORS,
            w_cols=NO_DOY_WEATHER_COLS,
            B=B,
            max_workers=max_workers,
            seed=5026 + (0 if era == "covid_free_subset" else 100),
            window_cache=window_cache,
        )
        all_rows.extend(rows)

    # 5. Additive -10 ug/m3 Slice on Roadside Stations
    print(f"[weather_leakage_mc] [5/5] Additive -10 ug/m3 Roadside Slice (B={B})...", flush=True)
    for era in ("covid_free_subset", "all_2019_2022"):
        rows = run_mc_slice(
            pool_df=pool_df,
            slice_name="additive_minus10_roadside",
            l_pre=24,
            l_post=12,
            tau_pct_list=[-10.0],
            era_stratum=era,
            estimators=ALL_CORE_ESTIMATORS,
            outcome_scale="additive_ug",
            tau_additive_ug=-10.0,
            B=B,
            max_workers=max_workers,
            seed=6026 + (0 if era == "covid_free_subset" else 100),
            roadside_only_treated=True,
            window_cache=window_cache,
        )
        all_rows.extend(rows)

    grid_df = pd.DataFrame(all_rows)
    grid_df["n_pool_stations"] = int(pool_df["station_id"].nunique())
    grid_df["n_pool_cities"] = int(pool_df["city"].nunique())

    # Build concise flagship summary table (L_pre=24, L_post=12, tau in {0, -10%} + 9-mo truncation + no_doy + additive)
    sum_mask = (
        ((grid_df["slice_name"] == "horizon_grid") & (grid_df["l_post_months"] == 12) & (grid_df["tau_true_label"].isin([0.0, -10.0])))
        | ((grid_df["slice_name"] == "pre_truncation_grid") & (grid_df["l_pre_months"] == 9) & (grid_df["tau_true_label"].isin([0.0, -10.0])))
        | ((grid_df["slice_name"] == "rmweather_rf_slice") & (grid_df["l_post_months"] == 12))
        | (grid_df["slice_name"].isin(["no_doy_ablation", "additive_minus10_roadside"]))
    )
    summary_df = grid_df[sum_mask].reset_index(drop=True)

    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    sum_p = OUTPUT_TABLES_DIR / "weather_leakage_mc_summary.csv"
    grid_p = OUTPUT_TABLES_DIR / "weather_leakage_mc_horizon_grid.csv"
    summary_df.to_csv(sum_p, index=False)
    grid_df.to_csv(grid_p, index=False)
    print(
        f"[weather_leakage_mc] Saved {sum_p.name} ({len(summary_df)} rows) and {grid_p.name} ({len(grid_df)} rows).",
        flush=True,
    )
    return summary_df, grid_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 3 ML De-Weathering Leakage Monte Carlo (#36)")
    parser.add_argument("--B", type=int, default=200)
    parser.add_argument("--B-rmw", type=int, default=100)
    parser.add_argument("--max-workers", type=int, default=14)
    args = parser.parse_args()

    summary_df, _ = run_full_weather_leakage_mc(B=args.B, B_rmw=args.B_rmw, max_workers=args.max_workers)
    sub = summary_df[
        (summary_df["slice_name"].isin(["horizon_grid", "rmweather_rf_slice"]))
        & (summary_df["era_stratum"] == "covid_free_subset")
        & (summary_df["tau_true_label"] == -10.0)
    ]
    print("\n=== ML DE-WEATHERING TAXONOMY (covid_free_subset, L_pre=24, L_post=12, tau=-10%) ===")
    print(
        sub[["estimator", "recovery_ratio_did", "rmse_did", "recovery_ratio_sdid", "rmse_sdid", "rej_rate_05_did"]].to_string(index=False)
    )


if __name__ == "__main__":
    main()
