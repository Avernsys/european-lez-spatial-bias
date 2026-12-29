"""Rigorous Synthetic Difference-in-Differences (SDID) Estimation & Inference Engine.

Addresses all six econometric issues documented in 
  1. Log-scale primary estimand (`ln Y_st`) from Stage 1 weather normalization onward,
     with leakage-free pre-period / untreated weather orthogonalization (symmetric across
     treated and donor units, zero post-period outcome leakage into nuisance learners).
  2. Regularized SDID time weights (`zeta_lambda > 0`) preventing single-month COVID
     concentration (`max_lambda_weight` and effective pre-period count `eff_t_pre` reported).
  3. Mathematically fixed Chernozhukov, Wüthrich & Zhu (2021, JASA) conformal inference
     evaluating the exact `lambda_t`-weighted SDID contrast over cyclic residual shifts,
     paired with explicit residual stationarity verification (ADF p-value & AR(1) rho).
  4. Ferman & Pinto (2019, REStat) heteroskedasticity-rescaled placebo inference:
       - Nonparametric pre-RMSPE studentized rescaling (`se_fp`, `p_fp_t`, `p_fp_perm`)
       - Cluster-size variance-function rescaling `v(M) = a + b / M` (`se_fp_size`, `p_fp_size_perm`)
  5. Rambachan & Roth (2023, REStud) HonestDiD Relative Magnitudes (`Delta^RM(M_bar)`)
     sensitivity bounds, exact Armstrong-Kolesar bias-aware 95% FLCIs, and breakdown `M_bar*`.
  6. Stage 1 -> Stage 2 stratified 30-day temporal-block bootstrap propagating weather
     estimation uncertainty jointly across treated and donor cities into SDID SEs.
"""

from __future__ import annotations

import concurrent.futures
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.stattools import adfuller

from src.stage1_dml import (
    DEFAULT_WEATHER_COLS,
    ContiguousTemporalBlockSplitter,
    _make_lgbm,
)


# ---------------------------------------------------------------------------
# Convex Simplex Solver & Point Estimation (Arkhangelsky et al., 2021, AER)
# ---------------------------------------------------------------------------


def _project_simplex(v: np.ndarray) -> np.ndarray:
    """Exact Euclidean projection onto the probability simplex {w >= 0, sum(w) = 1} (Duchi et al., 2008)."""
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1, dtype=float)
    cond = u - cssv / ind > 0
    rho = int(np.nonzero(cond)[0][-1])
    theta = cssv[rho] / float(rho + 1)
    return np.maximum(v - theta, 0.0)


def solve_simplex_weights(
    A: np.ndarray,
    b: np.ndarray,
    reg_lambda: float,
    with_intercept: bool = True,
    Z_cov: np.ndarray | None = None,
    z_target: np.ndarray | None = None,
    cov_weight: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Solve min_{w in Delta^M, c} ||c + A w - b||_2^2 + reg_lambda^2 * K * ||w||_2^2.

    Uses exact Nesterov-accelerated projected gradient descent (FISTA with adaptive restart)
    on the precomputed Gram matrix `G = A_c^T A_c + pen * I` (50x faster than SLSQP with
    identical global optimum to < 1e-9 for strictly convex simplex QPs).
    """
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

    if Z_cov is not None and z_target is not None and cov_weight > 0.0:
        # Z_cov has shape (P, M), z_target has shape (P,)
        cov_pen = float(cov_weight) * float(K)
        G = G + cov_pen * (Z_cov.T @ Z_cov)
        g_rhs = g_rhs + cov_pen * (Z_cov.T @ z_target)

    # Lipschitz constant L = 2 * lambda_max(G)
    eig_max = float(np.linalg.eigvalsh(G)[-1])
    if not np.isfinite(eig_max) or eig_max <= 1e-14:
        w_hat = np.full(M, 1.0 / M, dtype=float)
        c_hat = float(np.mean(b - A @ w_hat)) if with_intercept else 0.0
        return w_hat, c_hat

    step = 1.0 / (2.0 * eig_max)
    w = np.full(M, 1.0 / M, dtype=float)
    y = w.copy()
    t_k = 1.0

    for _ in range(600):
        grad = 2.0 * (G @ y - g_rhs)
        w_next = _project_simplex(y - step * grad)
        diff = w_next - w
        if float(np.max(np.abs(diff))) < 1e-10:
            w = w_next
            break
        # Adaptive restart (O'Donoghue & Candes 2015) prevents oscillations
        if float(np.dot(y - w_next, w_next - w)) > 0.0:
            t_k = 1.0
            y = w_next.copy()
        else:
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_k * t_k))
            y = w_next + ((t_k - 1.0) / t_next) * diff
            t_k = t_next
        w = w_next

    # Exact KKT duality gap check: polish with warm-started SLSQP if ill-conditioned (e.g. pen ~ 0)
    grad_w = 2.0 * (G @ w - g_rhs)
    kkt_gap = float(np.dot(w, grad_w) - np.min(grad_w))
    if kkt_gap > 1e-6 * max(1.0, float(np.dot(b_c, b_c))):
        def _obj(v: np.ndarray) -> float:
            r = A_c @ v - b_c
            val = float(np.dot(r, r) + pen * np.dot(v, v))
            if Z_cov is not None and z_target is not None and cov_weight > 0.0:
                rc = Z_cov @ v - z_target
                val += float(cov_weight) * float(K) * float(np.dot(rc, rc))
            return val

        def _grad(v: np.ndarray) -> np.ndarray:
            return 2.0 * (G @ v - g_rhs)

        bounds = [(0.0, 1.0)] * M
        cons = {"type": "eq", "fun": lambda v: float(np.sum(v) - 1.0), "jac": lambda v: np.ones(M, dtype=float)}
        res = optimize.minimize(
            _obj, w, jac=_grad, method="SLSQP", bounds=bounds, constraints=cons,
            options={"ftol": 1e-12, "maxiter": 500},
        )
        if res.success or _obj(res.x) < _obj(w):
            w = res.x

    w_hat = np.clip(w, 0.0, 1.0)
    s = float(np.sum(w_hat))
    w_hat = w_hat / s if s > 0 else np.full(M, 1.0 / M, dtype=float)
    c_hat = float(np.mean(b - A @ w_hat)) if with_intercept else 0.0
    return w_hat, c_hat


def default_zeta_lambda_multiplier(t_post: int) -> float:
    """Principled non-degenerate time-weight ridge multiplier (symmetric with zeta_omega).

    Setting `zeta_lambda = (t_post ** 0.25) * sigma_hat` penalizes the Herfindahl
    concentration `sum_t lambda_t^2`, shrinking time weights smoothly toward uniform
    in proportion to panel noise `sigma_hat` so `lambda_t` never collapses onto a
    single anomalous COVID month while still matching genuine pre-to-post drift.
    """
    return float(max(1, t_post)) ** 0.25


def estimate_sdid_point(
    Y_co: np.ndarray,
    y_tr: np.ndarray,
    t_pre: int,
    zeta_lambda_mult: float | None = None,
    Z_co: np.ndarray | None = None,
    z_tr: np.ndarray | None = None,
    cov_weight: float = 0.0,
) -> tuple[float, float, float, np.ndarray, np.ndarray, float, float, float]:
    """Compute regularized SDID, unweighted DiD, and SC point estimates on balanced panel.

    Parameters
    ----------
    Y_co : ndarray of shape (N_co, T)
        Donor outcomes across `T = t_pre + t_post` periods.
    y_tr : ndarray of shape (T,)
        Treated unit outcomes across `T` periods.
    t_pre : int
        Number of pre-treatment periods.
    zeta_lambda_mult : float or None
        Multiplier for `zeta_lambda = zeta_lambda_mult * sigma_hat`. Defaults to
        `(t_post ** 0.25)` (strictly positive regularization preventing single-month
        COVID concentration). Pass `1e-6` only for unregularized sensitivity audits.
    """
    n_co, T = Y_co.shape
    t_post = T - t_pre
    if t_pre < 3 or t_post < 1 or n_co < 2:
        raise ValueError(
            f"Insufficient panel dimensions for SDID: N_co={n_co}, T_pre={t_pre}, T_post={t_post}"
        )

    Y_co_pre = Y_co[:, :t_pre]
    Y_co_post = Y_co[:, t_pre:]
    y_tr_pre = y_tr[:t_pre]
    y_tr_post = y_tr[t_pre:]

    # Arkhangelsky et al. (2021) Eq. 5 noise scale sigma_hat from donor first differences
    diffs = np.diff(Y_co_pre, axis=1)
    sigma_hat = float(np.std(diffs, ddof=1)) if diffs.size > 1 else 1.0
    sigma_hat = max(sigma_hat, 1e-6)

    zeta_omega = (float(t_post)) ** 0.25 * sigma_hat
    zl_mult = default_zeta_lambda_multiplier(t_post) if zeta_lambda_mult is None else float(zeta_lambda_mult)
    if zl_mult < 0.0:
        raise ValueError(f"zeta_lambda_mult must be >= 0, got {zl_mult}")
    zeta_lambda = zl_mult * sigma_hat

    # 1. Unit weights omega (matching pre-treatment trajectory + optional standardized covariates)
    omega, omega_0 = solve_simplex_weights(
        Y_co_pre.T,
        y_tr_pre,
        reg_lambda=zeta_omega,
        with_intercept=True,
        Z_cov=Z_co.T if Z_co is not None else None,
        z_target=z_tr,
        cov_weight=cov_weight * (sigma_hat ** 2) if (Z_co is not None and cov_weight > 0.0) else 0.0,
    )

    # 2. Regularized time weights lambda (matching pre-treatment donor periods to post donor means)
    y_co_post_mean = Y_co_post.mean(axis=1)
    lam, _ = solve_simplex_weights(
        Y_co_pre, y_co_post_mean, reg_lambda=zeta_lambda, with_intercept=True
    )

    # 3. Exact SDID estimator
    tr_diff = float(np.mean(y_tr_post) - np.dot(lam, y_tr_pre))
    co_diff = float(np.dot(omega, y_co_post_mean - (Y_co_pre @ lam)))
    tau_sdid = tr_diff - co_diff

    # 4. Unweighted DiD benchmark
    tau_did = float(
        (np.mean(y_tr_post) - np.mean(y_tr_pre))
        - np.mean(y_co_post_mean - Y_co_pre.mean(axis=1))
    )

    # 5. Classic Synthetic Control (SC: no intercept, level match)
    omega_sc, _ = solve_simplex_weights(
        Y_co_pre.T, y_tr_pre, reg_lambda=1e-4 * sigma_hat, with_intercept=False
    )
    tau_sc = float(np.mean(y_tr_post) - np.dot(omega_sc, y_co_post_mean))

    # Pre-treatment RMSPE diagnostics
    synth_pre = omega_0 + (omega @ Y_co_pre)
    pre_rmspe_sdid = float(np.sqrt(np.mean((y_tr_pre - synth_pre) ** 2)))
    did_pre_shift = float(np.mean(y_tr_pre) - np.mean(Y_co_pre.mean(axis=0)))
    pre_rmspe_did = float(
        np.sqrt(np.mean((y_tr_pre - (Y_co_pre.mean(axis=0) + did_pre_shift)) ** 2))
    )

    return tau_sdid, tau_did, tau_sc, omega, lam, omega_0, pre_rmspe_sdid, pre_rmspe_did


# ---------------------------------------------------------------------------
# Mathematically Fixed CWZ (2021, JASA) Conformal Inference for SDID
# ---------------------------------------------------------------------------


@dataclass
class CwzConformalResult:
    """Outputs & stationarity diagnostics for exact lambda-weighted CWZ (2021) conformal inference."""

    p_value: float
    observed_stat: float
    adf_pvalue: float
    ar1_rho: float
    stationary_ok: bool
    n_periods: int


def compute_cwz_conformal_sdid(
    Y_co: np.ndarray,
    y_tr: np.ndarray,
    t_pre: int,
    zeta_lambda_mult: float | None = None,
) -> CwzConformalResult:
    """Chernozhukov, Wüthrich & Zhu (2021, JASA) exact moving-block conformal p-value for SDID.

    Fixes the fatal bug in the legacy implementation (which omitted `lambda_t` and tested an
    unweighted post-minus-pre mean shift, rejecting nulls under drift/COVID breaks):
      1. Under H0: tau_t = 0 for all t > t_pre, fits simplex unit weights `(omega_H0, omega0_H0)`
         on the full sample `1..T` to form null residuals `u_hat = y_tr - (omega0_H0 + omega_H0 @ Y_co)`.
      2. Computes the regularized SDID time weights `lam` strictly from the untreated donor
         panel `Y_co` (invariant under H0!).
      3. Evaluates the exact `lambda_t`-weighted SDID contrast statistic:
             S(u) = | mean(u[t_pre:]) - sum_{t < t_pre} lam_t * u_t | = | c^T u |
         across all `T` cyclic shifts `np.roll(u_hat, s)`, preserving serial correlation.
      4. Explicitly verifies stationarity of `u_hat` via Augmented Dickey-Fuller (`adf_pvalue`)
         and lag-1 autocorrelation `ar1_rho`, flagging `stationary_ok` so non-stationary
         residuals are never silently passed off as valid conformal tests.
    """
    n_co, T = Y_co.shape
    t_post = T - t_pre
    if t_pre < 3 or t_post < 1 or n_co < 2 or T < 6:
        return CwzConformalResult(
            p_value=float("nan"),
            observed_stat=float("nan"),
            adf_pvalue=float("nan"),
            ar1_rho=float("nan"),
            stationary_ok=False,
            n_periods=T,
        )

    diffs_pre = np.diff(Y_co[:, :t_pre], axis=1)
    sigma_pre = max(float(np.std(diffs_pre, ddof=1)) if diffs_pre.size > 1 else 1.0, 1e-6)
    diffs_all = np.diff(Y_co, axis=1)
    sigma_all = max(float(np.std(diffs_all, ddof=1)) if diffs_all.size > 1 else 1.0, 1e-6)

    zeta_omega = (float(t_post)) ** 0.25 * sigma_all
    zl_mult = default_zeta_lambda_multiplier(t_post) if zeta_lambda_mult is None else float(zeta_lambda_mult)
    zeta_lambda = zl_mult * sigma_pre

    # Null-imposed full-sample unit weights (H0: tau = 0)
    omega_h0, omega0_h0 = solve_simplex_weights(
        Y_co.T, y_tr, reg_lambda=zeta_omega, with_intercept=True
    )
    u_hat = y_tr - (omega0_h0 + (omega_h0 @ Y_co))

    # SDID time weights depend strictly on Y_co (invariant under H0)
    lam, _ = solve_simplex_weights(
        Y_co[:, :t_pre], Y_co[:, t_pre:].mean(axis=1), reg_lambda=zeta_lambda, with_intercept=True
    )

    # Exact lambda-weighted SDID contrast vector c (sum(c) == 0)
    c_vec = np.empty(T, dtype=float)
    c_vec[:t_pre] = -lam
    c_vec[t_pre:] = 1.0 / float(t_post)

    s_obs = float(abs(np.dot(c_vec, u_hat)))
    ge_count = 0
    for shift in range(T):
        u_perm = np.roll(u_hat, shift)
        if float(abs(np.dot(c_vec, u_perm))) >= s_obs - 1e-12:
            ge_count += 1
    p_val = float(ge_count / T)

    # Residual stationarity verification (CWZ Theorem 1 prerequisite)
    ar1_rho = float("nan")
    if len(u_hat) >= 4 and np.std(u_hat[:-1]) > 1e-12 and np.std(u_hat[1:]) > 1e-12:
        ar1_rho = float(np.corrcoef(u_hat[:-1], u_hat[1:])[0, 1])
    adf_p = float("nan")
    try:
        if len(u_hat) >= 10 and np.std(u_hat) > 1e-12:
            maxlag = max(1, min(4, len(u_hat) // 5))
            adf_res = adfuller(u_hat, maxlag=maxlag, regression="c", autolag=None, result_object=False)
            adf_p = float(adf_res[1])
    except Exception:
        adf_p = float("nan")

    stationary_ok = bool(
        np.isfinite(ar1_rho)
        and abs(ar1_rho) < 0.75
        and (not np.isfinite(adf_p) or adf_p < 0.10)
    )

    return CwzConformalResult(
        p_value=p_val,
        observed_stat=s_obs,
        adf_pvalue=adf_p,
        ar1_rho=ar1_rho,
        stationary_ok=stationary_ok,
        n_periods=T,
    )


def compute_cwz_conformal_pvalue(
    Y_co: np.ndarray,
    y_tr: np.ndarray,
    t_pre: int,
    zeta_lambda_mult: float | None = None,
) -> float:
    """Backward-compatible wrapper returning the fixed lambda-weighted CWZ conformal p-value."""
    return compute_cwz_conformal_sdid(
        Y_co, y_tr, t_pre=t_pre, zeta_lambda_mult=zeta_lambda_mult
    ).p_value


# ---------------------------------------------------------------------------
# Ferman & Pinto (2019, REStat) Heteroskedasticity-Rescaled Placebo Inference
# ---------------------------------------------------------------------------


@dataclass
class FermanPintoResult:
    """Ferman & Pinto (2019, REStat) heteroskedasticity-rescaled placebo inference.

    Primary inference is exact finite-sample studentized randomization (`p_fp_perm`, and
    group-size `p_fp_size_perm` when station counts are supplied) with exact test-inverted
    (1 - alpha) permutation confidence sets `[ci_low_fp_perm, ci_high_fp_perm]` whenever
    `1 / (N_co + 1) <= alpha` (e.g., `N_co >= 19` at alpha = 0.05). `se_fp` uses the
    zero-centered RMS `sqrt(mean(rescaled ** 2))` so nonzero placebo mean drift never
    shrinks SEs; `p_fp_t` and `[ci_low_fp, ci_high_fp]` are kept strictly as secondary
    diagnostics using the true unique donor degrees of freedom `df_t` (never Monte Carlo
    draw counts).
    """

    se_fp: float
    p_fp_t: float
    p_fp_perm: float
    ci_low_fp: float
    ci_high_fp: float
    rescaled_placebos: np.ndarray
    se_fp_size: float
    p_fp_size_perm: float
    ci_low_fp_perm: float = float("nan")
    ci_high_fp_perm: float = float("nan")
    perm_ci_95_achievable: bool = False
    fp_perm_q_stud: float = float("nan")
    df_t: int = 1
    ci_low_fp_size_perm: float = float("nan")
    ci_high_fp_size_perm: float = float("nan")


def compute_ferman_pinto_inference(
    tau_tr: float,
    pre_rmspe_tr: float,
    placebo_taus: np.ndarray,
    placebo_pre_rmspes: np.ndarray,
    n_stations_tr: float | None = None,
    n_stations_co: np.ndarray | None = None,
    df_t_override: int | None = None,
    alpha: float = 0.05,
) -> FermanPintoResult:
    """Compute Ferman & Pinto (2019, REStat) heteroskedasticity-rescaled placebo inference.

    Addresses megacity-vs-provincial heteroskedasticity (both in levels where capitals have
    higher baseline variance and in logs where 1-station donors have higher measurement noise):
      1. Nonparametric pre-RMSPE studentized randomization (PRIMARY): rescales each donor
         placebo to the treated unit's pre-treatment noise scale
         `tau_tilde_j = tau_j * (s_tr / s_j)`, forming the exact permutation p-value
         `p_fp_perm` on `|tau_j / s_j|` and exact test-inverted (1 - alpha) confidence set
         `[tau_tr - q_stud * s_tr, tau_tr + q_stud * s_tr]` where `q_stud` is the exact
         `ceil((1 - alpha) * (N_co + 1))`-th order statistic of `|tau_j / s_j|` when
         `1 / (N_co + 1) <= alpha` (flagged `perm_ci_95_achievable = False` otherwise).
      2. Zero-centered RMS scale `se_fp = sqrt(mean(tau_tilde_j^2))` (unbiased under
         H0: E[tau_tilde_j] = 0 so nonzero placebo mean drift never shrinks SEs), paired
         with a strictly secondary Student-t diagnostic `p_fp_t` using true donor
         degrees of freedom `df_t` (capped by `df_t_override = N_donors - 1` whenever
         `placebo_taus` come from Monte Carlo cohort draws).
      3. Parametric cluster-size variance model (Ferman & Pinto 2019, Eq. 7): when station
         counts `M_j` are supplied, fits constrained NNLS `s_j^2 = a + b / M_j` (`a, b >= 0`)
         on donors to estimate `v_hat(M_j) = a + b / M_j`, rescales placebos by
         `sqrt(v_hat(M_tr) / v_hat(M_j))`, and computes zero-centered RMS `se_fp_size`,
         exact permutation `p_fp_size_perm`, and exact test-inverted permutation CIs.
    """
    p_taus = np.asarray(placebo_taus, dtype=float)
    p_rmspes = np.asarray(placebo_pre_rmspes, dtype=float)
    valid = np.isfinite(p_taus) & np.isfinite(p_rmspes) & (p_rmspes > 0.0)
    p_taus = p_taus[valid]
    p_rmspes = p_rmspes[valid]

    if len(p_taus) < 2 or not np.isfinite(pre_rmspe_tr) or pre_rmspe_tr <= 0.0:
        return FermanPintoResult(
            se_fp=float("nan"),
            p_fp_t=float("nan"),
            p_fp_perm=float("nan"),
            ci_low_fp=float("nan"),
            ci_high_fp=float("nan"),
            rescaled_placebos=np.array([], dtype=float),
            se_fp_size=float("nan"),
            p_fp_size_perm=float("nan"),
            ci_low_fp_perm=float("nan"),
            ci_high_fp_perm=float("nan"),
            perm_ci_95_achievable=False,
            fp_perm_q_stud=float("nan"),
            df_t=1,
            ci_low_fp_size_perm=float("nan"),
            ci_high_fp_size_perm=float("nan"),
        )

    # Guard against near-zero donor pre-RMSPE inflating a single donor ratio
    floor_s = max(1e-6, 0.15 * float(np.median(p_rmspes)))
    s_co = np.maximum(p_rmspes, floor_s)
    s_tr = max(float(pre_rmspe_tr), floor_s)
    n_p = len(p_taus)

    # 1. Pre-RMSPE studentized / rescaled placebos at treated unit's scale (zero-centered RMS!)
    rescaled = p_taus * (s_tr / s_co)
    se_fp = float(np.sqrt(np.mean(rescaled ** 2)))
    df_raw = max(1, n_p - 1)
    df_t = max(1, min(df_raw, int(df_t_override))) if df_t_override is not None else df_raw
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df_t))
    p_fp_t = (
        float(2.0 * stats.t.sf(abs(tau_tr) / se_fp, df=df_t))
        if (np.isfinite(se_fp) and se_fp > 0)
        else float("nan")
    )
    ci_low_fp = float(tau_tr - t_crit * se_fp) if np.isfinite(se_fp) else float("nan")
    ci_high_fp = float(tau_tr + t_crit * se_fp) if np.isfinite(se_fp) else float("nan")

    # PRIMARY: exact studentized permutation p-value & test-inverted (1 - alpha) confidence set
    t_tr_stud = abs(tau_tr) / s_tr
    t_co_stud = np.abs(p_taus) / s_co
    p_fp_perm = float((1 + np.sum(t_co_stud >= t_tr_stud - 1e-12)) / (n_p + 1))

    k_rej = int(np.floor(alpha * (n_p + 1) + 1e-12))
    perm_ci_achievable = bool(k_rej >= 1)
    if perm_ci_achievable:
        # Exact ceil((1 - alpha) * (n_p + 1))-th order statistic (1-indexed = n_p - k_rej + 1)
        order_idx = min(n_p - 1, max(0, n_p - k_rej))
        q_stud = float(np.sort(t_co_stud)[order_idx])
        ci_low_fp_perm = float(tau_tr - q_stud * s_tr)
        ci_high_fp_perm = float(tau_tr + q_stud * s_tr)
    else:
        order_idx = -1
        q_stud = float("nan")
        ci_low_fp_perm = float("nan")
        ci_high_fp_perm = float("nan")

    # 2. Parametric cluster-size Ferman & Pinto Eq. 7: s_j^2 = a + b / M_j (a >= 0, b >= 0)
    se_fp_size = float("nan")
    p_fp_size_perm = float("nan")
    ci_low_fp_size_perm = float("nan")
    ci_high_fp_size_perm = float("nan")
    if (
        n_stations_tr is not None
        and n_stations_co is not None
        and np.isfinite(n_stations_tr)
        and n_stations_tr > 0
    ):
        m_co = np.asarray(n_stations_co, dtype=float)[valid]
        if len(m_co) == n_p and np.all(np.isfinite(m_co)) and np.all(m_co > 0):
            X_nnls = np.column_stack([np.ones(len(m_co)), 1.0 / m_co])
            y_var = s_co ** 2
            coef, _ = optimize.nnls(X_nnls, y_var)
            v_co = np.maximum(coef[0] + coef[1] / m_co, floor_s ** 2)
            v_tr = max(float(coef[0] + coef[1] / float(n_stations_tr)), floor_s ** 2)
            rescaled_sz = p_taus * np.sqrt(v_tr / v_co)
            se_fp_size = float(np.sqrt(np.mean(rescaled_sz ** 2)))
            t_tr_sz = abs(tau_tr) / np.sqrt(v_tr)
            t_co_sz = np.abs(p_taus) / np.sqrt(v_co)
            p_fp_size_perm = float(
                (1 + np.sum(t_co_sz >= t_tr_sz - 1e-12)) / (n_p + 1)
            )
            if perm_ci_achievable:
                q_sz = float(np.sort(t_co_sz)[order_idx])
                ci_low_fp_size_perm = float(tau_tr - q_sz * np.sqrt(v_tr))
                ci_high_fp_size_perm = float(tau_tr + q_sz * np.sqrt(v_tr))

    return FermanPintoResult(
        se_fp=se_fp,
        p_fp_t=p_fp_t,
        p_fp_perm=p_fp_perm,
        ci_low_fp=ci_low_fp,
        ci_high_fp=ci_high_fp,
        rescaled_placebos=rescaled,
        se_fp_size=se_fp_size,
        p_fp_size_perm=p_fp_size_perm,
        ci_low_fp_perm=ci_low_fp_perm,
        ci_high_fp_perm=ci_high_fp_perm,
        perm_ci_95_achievable=perm_ci_achievable,
        fp_perm_q_stud=q_stud,
        df_t=df_t,
        ci_low_fp_size_perm=ci_low_fp_size_perm,
        ci_high_fp_size_perm=ci_high_fp_size_perm,
    )


# ---------------------------------------------------------------------------
# Rambachan & Roth (2023, REStud) HonestDiD Pre-Trend Sensitivity Bounds
# ---------------------------------------------------------------------------


def armstrong_kolesar_flci_cv(
    bias_over_se: float,
    alpha: float = 0.05,
    df_t: int | None = None,
) -> float:
    """Exact bias-aware Fixed-Length CI critical value cv_alpha(b) solving:
        F(c - b) - F(-c - b) = 1 - alpha,
    where F is the Student-t CDF with `df_t` degrees of freedom when `df_t` is finite
    (eliminating small-N Gaussian anti-conservatism), and standard Normal when `df_t is None`.
    """
    b = abs(float(bias_over_se))
    if not np.isfinite(b):
        return float("nan")
    target = 1.0 - alpha

    if df_t is not None and np.isfinite(df_t):
        df_val = max(1.0, float(df_t))
        base_q = float(stats.t.ppf(1.0 - alpha / 2.0, df=df_val))
        if b < 1e-9:
            return base_q

        def _f(c: float) -> float:
            return float(stats.t.cdf(c - b, df=df_val) - stats.t.cdf(-c - b, df=df_val) - target)

        lo = 0.0
        hi = b + base_q + 5.0
        while _f(hi) < 0.0:
            hi *= 2.0
        return float(optimize.brentq(_f, lo, hi, xtol=1e-10))

    if b < 1e-9:
        return float(stats.norm.ppf(1.0 - alpha / 2.0))

    def _f_norm(c: float) -> float:
        return float(stats.norm.cdf(c - b) - stats.norm.cdf(-c - b) - target)

    lo = 0.0
    hi = b + 10.0
    while _f_norm(hi) < 0.0:
        hi *= 2.0
    return float(optimize.brentq(_f_norm, lo, hi, xtol=1e-10))


@dataclass
class HonestDidBoundRow:
    m_bar: float
    max_bias: float
    id_set_low: float
    id_set_high: float
    ci_low_95: float
    ci_high_95: float
    excludes_zero: bool


@dataclass
class HonestDidResult:
    """Rambachan & Roth (2023) Delta^RM(M_bar) pre-trend sensitivity summary."""

    delta_pre_max: float
    n_pre_blocks: int
    n_post_blocks: int
    m_bar_breakdown: float
    rows: list[HonestDidBoundRow]
    avg_horizon_factor: float = float("nan")
    pre_horizon_factor: float = 0.0
    post_horizon_factor: float = float("nan")
    df_t: int | None = None


def compute_honestdid_rm_bounds(
    gap_series: np.ndarray,
    t_pre: int,
    tau_hat: float,
    se_tau: float,
    lam: np.ndarray | None = None,
    m_bar_grid: Sequence[float] = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0),
    block_months: int = 3,
    alpha: float = 0.05,
    df_t: int | None = None,
) -> HonestDidResult:
    """Compute Rambachan & Roth (2023, REStud) Relative Magnitudes Delta^RM(M_bar) bounds.

    Aggregates monthly SDID gaps `g_t = y_tr_t - (omega_0 + omega @ Y_co_t)` into
    `block_months` (default quarterly=3 months) event-time blocks so single-month noise
    does not distort pre-trend slopes, then solves the exact Delta^RM(M_bar) worst-case
    bias program for the SDID contrast:
        B(delta) = (1 / Q_post) * sum_{q=1}^{Q_post} delta_q - sum_{r=0}^{Q_pre-1} lam_tilde_{Q_pre - r} * delta_{-r}
    subject to `delta_0 = 0` and `|delta_q - delta_{q-1}| <= M_bar * delta_pre_max` for all
    consecutive pre- and post-period blocks. Because post-steps and pre-steps are disjoint,
    the exact worst-case horizon multiplier equals:
        avg_horizon_factor = 0.5 * (Q_post + 1) + sum_{q=0}^{Q_pre - 1} lam_tilde_{Q_pre - q} * q,
    incorporating the pre-period SDID time-weight drift whenever `lam` is supplied (and
    using Student-t folded Armstrong-Kolesar critical values whenever `df_t` is finite).
    """
    g = np.asarray(gap_series, dtype=float)
    T = len(g)
    t_post = T - t_pre
    if t_pre < 4 or t_post < 1 or not np.isfinite(se_tau) or se_tau <= 0:
        return HonestDidResult(
            delta_pre_max=float("nan"),
            n_pre_blocks=0,
            n_post_blocks=0,
            m_bar_breakdown=float("nan"),
            rows=[],
            avg_horizon_factor=float("nan"),
            pre_horizon_factor=0.0,
            post_horizon_factor=float("nan"),
            df_t=df_t,
        )

    # Aggregate pre and post gaps into contiguous quarterly blocks (fall back to monthly if short)
    blk = block_months if (t_pre >= 2 * block_months and t_post >= block_months) else 1

    n_pre_b = t_pre // blk
    if n_pre_b < 2:
        g_pre_b = g[:t_pre].copy()
        pre_blk_used = 1
        rem_pre = 0
    else:
        rem_pre = t_pre - n_pre_b * blk
        # Align from the enforcement boundary outward so the last pre block is full
        trimmed_pre = g[rem_pre:t_pre] if rem_pre > 0 else g[:t_pre]
        g_pre_b = trimmed_pre.reshape(n_pre_b, blk).mean(axis=1)
        pre_blk_used = blk

    # Post blocks start immediately after enforcement
    n_post_b = max(1, t_post // blk)
    g_post_b = np.array(
        [
            float(np.mean(g[t_pre + k * blk : min(T, t_pre + (k + 1) * blk)]))
            for k in range(n_post_b)
        ],
        dtype=float,
    )

    pre_diffs = np.abs(np.diff(g_pre_b))
    delta_pre_max = float(np.max(pre_diffs)) if len(pre_diffs) > 0 else 0.0

    # Exact Delta^RM(M_bar) worst-case horizon factor for SDID:
    #   post term: (1 / Q_post) * sum_{q=1}^{Q_post} q = 0.5 * (Q_post + 1)
    #   pre term:  sum_{q=0}^{Q_pre - 1} tilde_lam_{Q_pre - q} * q
    # where tilde_lam aggregates `lam` into the exact same pre-blocks as `g_pre_b`.
    Q_pre = len(g_pre_b)
    Q_post = len(g_post_b)
    post_horizon_factor = 0.5 * float(Q_post + 1)
    pre_horizon_factor = 0.0
    if lam is not None and len(lam) >= t_pre:
        lam_pre = np.clip(np.asarray(lam[:t_pre], dtype=float), 0.0, None)
        if pre_blk_used == 1:
            lam_b = lam_pre.copy()
        else:
            lam_trim = lam_pre[rem_pre:] if rem_pre > 0 else lam_pre
            lam_b = lam_trim.reshape(Q_pre, pre_blk_used).sum(axis=1)
        lam_sum = float(np.sum(lam_b))
        if np.isfinite(lam_sum) and lam_sum > 0.0:
            lam_b = lam_b / lam_sum
        else:
            lam_b = np.full(Q_pre, 1.0 / float(Q_pre), dtype=float)
        # Distance q from the enforcement boundary block (last pre-block has q=0, earliest has q=Q_pre-1)
        q_dist = np.arange(Q_pre - 1, -1, -1, dtype=float)
        pre_horizon_factor = float(np.dot(lam_b, q_dist))

    avg_horizon_factor = post_horizon_factor + pre_horizon_factor

    def _flci_at(m_bar: float) -> HonestDidBoundRow:
        max_bias = float(m_bar * delta_pre_max * avg_horizon_factor)
        cv = armstrong_kolesar_flci_cv(max_bias / se_tau, alpha=alpha, df_t=df_t)
        ci_lo = float(tau_hat - cv * se_tau)
        ci_hi = float(tau_hat + cv * se_tau)
        id_lo = float(tau_hat - max_bias)
        id_hi = float(tau_hat + max_bias)
        excl = bool((ci_lo > 0.0) or (ci_hi < 0.0))
        return HonestDidBoundRow(
            m_bar=float(m_bar),
            max_bias=max_bias,
            id_set_low=id_lo,
            id_set_high=id_hi,
            ci_low_95=ci_lo,
            ci_high_95=ci_hi,
            excludes_zero=excl,
        )

    rows = [_flci_at(m) for m in m_bar_grid]

    # Exact breakdown M_bar*: largest M_bar >= 0 where 95% FLCI excludes zero
    row0 = _flci_at(0.0)
    if not row0.excludes_zero or delta_pre_max <= 1e-12:
        m_break = 0.0 if not row0.excludes_zero else float("inf")
    else:
        def _margin(m_val: float) -> float:
            r = _flci_at(m_val)
            # Positive while CI excludes zero, negative once CI contains zero
            return float(abs(tau_hat) - (r.ci_high_95 - tau_hat))

        hi = 0.5
        while _margin(hi) > 0.0 and hi < 100.0:
            hi *= 2.0
        if _margin(hi) > 0.0:
            m_break = float(hi)
        else:
            m_break = float(optimize.brentq(_margin, 0.0, hi, xtol=1e-5))

    return HonestDidResult(
        delta_pre_max=delta_pre_max,
        n_pre_blocks=Q_pre,
        n_post_blocks=Q_post,
        m_bar_breakdown=m_break,
        rows=rows,
        avg_horizon_factor=avg_horizon_factor,
        pre_horizon_factor=pre_horizon_factor,
        post_horizon_factor=post_horizon_factor,
        df_t=df_t,
    )


# ---------------------------------------------------------------------------
# Full SDID Inference Bundle
# ---------------------------------------------------------------------------


@dataclass
class SdidEstimate:
    """Comprehensive SDID, SC, DiD, Ferman-Pinto, CWZ, HonestDiD, and Jackknife outputs."""

    tau_sdid: float
    se_placebo: float
    p_value_t: float
    p_value_normal: float
    p_value_perm: float
    min_possible_perm_p: float
    p_conformal_cwz: float
    cwz_adf_p: float
    cwz_ar1_rho: float
    cwz_stationary_ok: bool
    ci_low_95: float
    ci_high_95: float
    # Ferman & Pinto (2019) heteroskedasticity-rescaled inference
    se_fp: float
    p_fp_t: float
    p_fp_perm: float
    ci_low_fp: float
    ci_high_fp: float
    se_fp_size: float
    p_fp_size_perm: float
    # Rambachan & Roth (2023) HonestDiD sensitivity
    honestdid_delta_pre_max: float
    honestdid_mbar_breakdown: float
    honestdid_ci_lo_mbar05: float
    honestdid_ci_hi_mbar05: float
    honestdid_ci_lo_mbar10: float
    honestdid_ci_hi_mbar10: float
    honestdid_rows: list[HonestDidBoundRow]
    # Lambda concentration diagnostics
    max_lambda_weight: float
    eff_t_pre: float
    # Benchmark estimators
    tau_did: float
    se_did_placebo: float
    p_did_t: float
    tau_sc: float
    tau_matched_did: float
    pre_rmspe_sdid: float
    pre_rmspe_did: float
    pre_rmspe_ratio_perm_p: float
    jackknife_min: float
    jackknife_max: float
    omega: np.ndarray
    lam: np.ndarray
    omega_intercept: float
    n_donors: int
    t_pre: int
    t_post: int
    placebo_taus: np.ndarray
    placebo_pre_rmspes: np.ndarray
    rescaled_placebos: np.ndarray
    valid_donor_indices: list[int]
    # Exact test-inverted Ferman-Pinto permutation CIs, true donor df, and HonestDiD horizon factor
    ci_low_fp_perm: float = float("nan")
    ci_high_fp_perm: float = float("nan")
    perm_ci_95_achievable: bool = False
    fp_df_t: int = 1
    ci_low_fp_size_perm: float = float("nan")
    ci_high_fp_size_perm: float = float("nan")
    honestdid_avg_horizon_factor: float = float("nan")


def run_sdid_inference(
    Y_co: np.ndarray,
    y_tr: np.ndarray,
    t_pre: int,
    k_match: int = 5,
    zeta_lambda_mult: float | None = None,
    n_stations_tr: float | None = None,
    n_stations_co: np.ndarray | None = None,
    Z_co: np.ndarray | None = None,
    z_tr: np.ndarray | None = None,
    cov_weight: float = 0.0,
    honestdid_block_months: int = 3,
) -> SdidEstimate:
    """Run full regularized SDID + Algorithm 4 + Ferman-Pinto + fixed CWZ + HonestDiD."""
    n_co, T = Y_co.shape
    t_post = T - t_pre

    (
        tau_sdid,
        tau_did,
        tau_sc,
        omega,
        lam,
        omega_0,
        pre_rmspe_sdid,
        pre_rmspe_did,
    ) = estimate_sdid_point(
        Y_co, y_tr, t_pre, zeta_lambda_mult=zeta_lambda_mult,
        Z_co=Z_co, z_tr=z_tr, cov_weight=cov_weight,
    )

    max_lam = float(np.max(lam)) if len(lam) else float("nan")
    lam_sq_sum = float(np.sum(lam ** 2)) if len(lam) else float("nan")
    eff_t_pre = float(1.0 / lam_sq_sum) if (np.isfinite(lam_sq_sum) and lam_sq_sum > 0) else float("nan")

    # Matched-city DiD (top-k donors closest in pre-treatment level; no slope matching)
    tr_lvl = float(np.mean(y_tr[:t_pre]))
    co_lvls = Y_co[:, :t_pre].mean(axis=1)
    dists = np.abs(co_lvls - tr_lvl)
    k_eff = min(k_match, n_co)
    top_k = np.argsort(dists)[:k_eff]
    tau_matched_did = float(
        (np.mean(y_tr[t_pre:]) - np.mean(y_tr[:t_pre]))
        - np.mean(Y_co[top_k, t_pre:].mean(axis=1) - Y_co[top_k, :t_pre].mean(axis=1))
    )

    # Exact in-space donor placebo distribution (Arkhangelsky et al. Algorithm 4)
    placebo_taus: list[float] = []
    placebo_dids: list[float] = []
    placebo_pre_rmspes: list[float] = []
    placebo_ratios: list[float] = []
    valid_co_idx: list[int] = []
    tr_post_rmspe = float(
        np.sqrt(np.mean((y_tr[t_pre:] - (omega_0 + omega @ Y_co[:, t_pre:])) ** 2))
    )
    tr_ratio = tr_post_rmspe / max(pre_rmspe_sdid, 1e-6)

    for j in range(n_co):
        mask = np.ones(n_co, dtype=bool)
        mask[j] = False
        try:
            ptau, pdid, _, pom, _, po0, prmspe, _ = estimate_sdid_point(
                Y_co[mask], Y_co[j], t_pre, zeta_lambda_mult=zeta_lambda_mult,
                Z_co=Z_co[mask] if Z_co is not None else None,
                z_tr=Z_co[j] if Z_co is not None else None,
                cov_weight=cov_weight,
            )
            placebo_taus.append(ptau)
            placebo_dids.append(pdid)
            placebo_pre_rmspes.append(prmspe)
            valid_co_idx.append(j)
            p_post_rmspe = float(
                np.sqrt(np.mean((Y_co[j, t_pre:] - (po0 + pom @ Y_co[mask, t_pre:])) ** 2))
            )
            placebo_ratios.append(p_post_rmspe / max(prmspe, 1e-6))
        except Exception:
            continue

    p_arr = np.asarray(placebo_taus, dtype=float)
    p_rmspe_arr = np.asarray(placebo_pre_rmspes, dtype=float)
    pdid_arr = np.asarray(placebo_dids, dtype=float)
    se_placebo = float(np.std(p_arr, ddof=1)) if len(p_arr) >= 2 else float("nan")
    se_did = float(np.std(pdid_arr, ddof=1)) if len(pdid_arr) >= 2 else float("nan")

    df_t = max(1, len(p_arr) - 1)
    t_crit = float(stats.t.ppf(0.975, df=df_t))
    p_t = (
        float(2.0 * stats.t.sf(abs(tau_sdid) / se_placebo, df=df_t))
        if (np.isfinite(se_placebo) and se_placebo > 0)
        else float("nan")
    )
    p_norm = (
        float(2.0 * stats.norm.sf(abs(tau_sdid) / se_placebo))
        if (np.isfinite(se_placebo) and se_placebo > 0)
        else float("nan")
    )
    p_did_t = (
        float(2.0 * stats.t.sf(abs(tau_did) / se_did, df=df_t))
        if (np.isfinite(se_did) and se_did > 0)
        else float("nan")
    )
    p_perm = (
        float((1 + np.sum(np.abs(p_arr) >= abs(tau_sdid) - 1e-12)) / (len(p_arr) + 1))
        if len(p_arr)
        else float("nan")
    )
    min_perm_p = float(1.0 / (len(p_arr) + 1)) if len(p_arr) else float("nan")
    p_ratio_perm = (
        float((1 + np.sum(np.asarray(placebo_ratios) >= tr_ratio - 1e-12)) / (len(placebo_ratios) + 1))
        if placebo_ratios
        else float("nan")
    )

    # Fixed lambda-weighted CWZ conformal inference + stationarity verification
    cwz = compute_cwz_conformal_sdid(
        Y_co, y_tr, t_pre=t_pre, zeta_lambda_mult=zeta_lambda_mult
    )

    # Ferman & Pinto (2019) heteroskedasticity-rescaled placebo inference
    n_st_co_valid = (
        np.asarray(n_stations_co, dtype=float)[valid_co_idx]
        if n_stations_co is not None and len(n_stations_co) == n_co
        else None
    )
    fp = compute_ferman_pinto_inference(
        tau_tr=tau_sdid,
        pre_rmspe_tr=pre_rmspe_sdid,
        placebo_taus=p_arr,
        placebo_pre_rmspes=p_rmspe_arr,
        n_stations_tr=n_stations_tr,
        n_stations_co=n_st_co_valid,
    )

    # Rambachan & Roth (2023) HonestDiD sensitivity bounds using zero-centered Ferman-Pinto SE,
    # exact SDID time weights `lam`, and finite-sample Student-t critical values (`df_t = N_donors - 1`).
    gap_series = y_tr - (omega_0 + (omega @ Y_co))
    se_for_hd = fp.se_fp if (np.isfinite(fp.se_fp) and fp.se_fp > 0) else se_placebo
    hd = compute_honestdid_rm_bounds(
        gap_series=gap_series,
        t_pre=t_pre,
        tau_hat=tau_sdid,
        se_tau=se_for_hd,
        lam=lam,
        block_months=honestdid_block_months,
        df_t=fp.df_t,
    )
    row_m05 = next((r for r in hd.rows if abs(r.m_bar - 0.5) < 1e-9), None)
    row_m10 = next((r for r in hd.rows if abs(r.m_bar - 1.0) < 1e-9), None)

    # Leave-one-donor-out jackknife range
    jk_taus: list[float] = []
    if n_co >= 4:
        for j in range(n_co):
            mask = np.ones(n_co, dtype=bool)
            mask[j] = False
            try:
                jtau, *_ = estimate_sdid_point(
                    Y_co[mask], y_tr, t_pre, zeta_lambda_mult=zeta_lambda_mult,
                    Z_co=Z_co[mask] if Z_co is not None else None,
                    z_tr=z_tr,
                    cov_weight=cov_weight,
                )
                jk_taus.append(jtau)
            except Exception:
                continue

    return SdidEstimate(
        tau_sdid=tau_sdid,
        se_placebo=se_placebo,
        p_value_t=p_t,
        p_value_normal=p_norm,
        p_value_perm=p_perm,
        min_possible_perm_p=min_perm_p,
        p_conformal_cwz=cwz.p_value,
        cwz_adf_p=cwz.adf_pvalue,
        cwz_ar1_rho=cwz.ar1_rho,
        cwz_stationary_ok=cwz.stationary_ok,
        ci_low_95=tau_sdid - t_crit * se_placebo if np.isfinite(se_placebo) else float("nan"),
        ci_high_95=tau_sdid + t_crit * se_placebo if np.isfinite(se_placebo) else float("nan"),
        se_fp=fp.se_fp,
        p_fp_t=fp.p_fp_t,
        p_fp_perm=fp.p_fp_perm,
        ci_low_fp=fp.ci_low_fp,
        ci_high_fp=fp.ci_high_fp,
        se_fp_size=fp.se_fp_size,
        p_fp_size_perm=fp.p_fp_size_perm,
        honestdid_delta_pre_max=hd.delta_pre_max,
        honestdid_mbar_breakdown=hd.m_bar_breakdown,
        honestdid_ci_lo_mbar05=row_m05.ci_low_95 if row_m05 else float("nan"),
        honestdid_ci_hi_mbar05=row_m05.ci_high_95 if row_m05 else float("nan"),
        honestdid_ci_lo_mbar10=row_m10.ci_low_95 if row_m10 else float("nan"),
        honestdid_ci_hi_mbar10=row_m10.ci_high_95 if row_m10 else float("nan"),
        honestdid_rows=hd.rows,
        max_lambda_weight=max_lam,
        eff_t_pre=eff_t_pre,
        tau_did=tau_did,
        se_did_placebo=se_did,
        p_did_t=p_did_t,
        tau_sc=tau_sc,
        tau_matched_did=tau_matched_did,
        pre_rmspe_sdid=pre_rmspe_sdid,
        pre_rmspe_did=pre_rmspe_did,
        pre_rmspe_ratio_perm_p=p_ratio_perm,
        jackknife_min=float(np.min(jk_taus)) if jk_taus else float("nan"),
        jackknife_max=float(np.max(jk_taus)) if jk_taus else float("nan"),
        omega=omega,
        lam=lam,
        omega_intercept=omega_0,
        n_donors=n_co,
        t_pre=t_pre,
        t_post=t_post,
        placebo_taus=p_arr,
        placebo_pre_rmspes=p_rmspe_arr,
        rescaled_placebos=fp.rescaled_placebos,
        valid_donor_indices=valid_co_idx,
        ci_low_fp_perm=fp.ci_low_fp_perm,
        ci_high_fp_perm=fp.ci_high_fp_perm,
        perm_ci_95_achievable=fp.perm_ci_95_achievable,
        fp_df_t=fp.df_t,
        ci_low_fp_size_perm=fp.ci_low_fp_size_perm,
        ci_high_fp_size_perm=fp.ci_high_fp_size_perm,
        honestdid_avg_horizon_factor=hd.avg_horizon_factor,
    )


# ---------------------------------------------------------------------------
# Stage 1 Leakage-Free Log/Level Weather Normalization & Stage 1->2 Bootstrap
# ---------------------------------------------------------------------------


def _impute_weather_matrix(W_tr: np.ndarray, W_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    col_meds = np.nanmedian(W_tr, axis=0)
    col_meds = np.where(np.isfinite(col_meds), col_meds, 0.0)
    W_tr_c = W_tr.copy()
    W_te_c = W_te.copy()
    tr_nan = np.isnan(W_tr_c)
    if tr_nan.any():
        W_tr_c[tr_nan] = np.take(col_meds, np.where(tr_nan)[1])
    te_nan = np.isnan(W_te_c)
    if te_nan.any():
        W_te_c[te_nan] = np.take(col_meds, np.where(te_nan)[1])
    return W_tr_c, W_te_c


def normalize_station_pre_only_dml(
    sdf: pd.DataFrame,
    y_col: str,
    pre_cutoff_date: str | pd.Timestamp,
    weather_cols: Sequence[str] = DEFAULT_WEATHER_COLS,
    log_scale: bool = True,
    log_floor: float = 0.5,
    block_days: int = 30,
    n_folds: int = 5,
    embargo_days: int = 5,
    random_state: int = 42,
    use_fast_ridge: bool = False,
) -> pd.DataFrame | None:
    """Leakage-free Stage 1 weather normalization fit STRICTLY on `date < pre_cutoff_date`.

    Applied identically to BOTH treated and donor stations so:
      1. Zero post-cutoff outcomes ever enter the weather nuisance learner `g_hat(W)`.
      2. Treated and donor units share symmetric OOF (pre) / ensemble-OOS (post) variance.
      3. When `log_scale=True` (primary specification), `ln(max(Y_st, log_floor))` is
         orthogonalized directly in Stage 1 rather than taking `log()` of additive
         level-deweathered monthly averages.
    """
    avail_w = [c for c in weather_cols if c in sdf.columns and sdf[c].notna().mean() > 0.5]
    if not avail_w:
        return None

    work = sdf[["date", y_col, *avail_w]].dropna(subset=["date", y_col]).copy()
    work["date"] = pd.to_datetime(work["date"])
    work = work.sort_values("date").reset_index(drop=True)
    if len(work) < 120:
        return None

    y_raw = work[y_col].to_numpy(dtype=float)
    y_target = np.log(np.clip(y_raw, log_floor, None)) if log_scale else y_raw.copy()
    W_all = work[avail_w].to_numpy(dtype=float)

    cutoff_ts = pd.Timestamp(pre_cutoff_date)
    pre_mask = (work["date"] < cutoff_ts).to_numpy()
    post_mask = ~pre_mask
    n_pre = int(pre_mask.sum())
    if n_pre < 90:
        return None

    pre_idx_global = np.where(pre_mask)[0]
    post_idx_global = np.where(post_mask)[0]
    W_pre = W_all[pre_idx_global]
    y_pre = y_target[pre_idx_global]
    dates_pre = work.loc[pre_mask, "date"].reset_index(drop=True)

    # Contiguous temporal-block cross-fitting strictly within pre_mask
    eff_folds = min(n_folds, max(2, n_pre // max(block_days, 15)))
    splitter = ContiguousTemporalBlockSplitter(
        block_days=block_days, n_folds=eff_folds, embargo_days=embargo_days
    )
    try:
        splits = splitter.split(dates_pre)
    except ValueError:
        splitter = ContiguousTemporalBlockSplitter(
            block_days=15, n_folds=min(3, eff_folds), embargo_days=2
        )
        splits = splitter.split(dates_pre)

    g_hat_pre = np.full(n_pre, np.nan, dtype=float)
    post_preds: list[np.ndarray] = []

    for fold_i, (tr_i, te_i) in enumerate(splits):
        W_tr, W_te = _impute_weather_matrix(W_pre[tr_i], W_pre[te_i])
        if use_fast_ridge:
            model = make_pipeline(
                StandardScaler(),
                RidgeCV(alphas=np.logspace(-1.0, 4.0, 12)),
            )
            model.fit(W_tr, y_pre[tr_i])
        else:
            model = _make_lgbm(random_state=random_state + fold_i, n_samples=len(tr_i))
            model.set_params(n_estimators=80, learning_rate=0.08, n_jobs=1)
            model.fit(W_tr, y_pre[tr_i])

        g_hat_pre[te_i] = model.predict(W_te)
        if len(post_idx_global) > 0:
            _, W_post_imp = _impute_weather_matrix(W_pre[tr_i], W_all[post_idx_global])
            post_preds.append(model.predict(W_post_imp))

    g_hat = np.full(len(work), np.nan, dtype=float)
    g_hat[pre_idx_global] = g_hat_pre
    if len(post_idx_global) > 0 and post_preds:
        g_hat[post_idx_global] = np.mean(np.vstack(post_preds), axis=0)

    baseline_pre = float(np.mean(y_pre))
    y_wn = (y_target - g_hat) + baseline_pre
    # Center pre-period weather-normalized mean exactly to pre-period observed mean
    y_wn = y_wn - (float(np.nanmean(y_wn[pre_mask])) - baseline_pre)

    return pd.DataFrame(
        {
            "date": work["date"],
            "y_raw": y_raw,
            "y_target": y_target,
            "y_weather_norm": y_wn,
        }
    )


def _expand_weather_features_ridge(W: np.ndarray) -> np.ndarray:
    """Fast nonlinear weather basis (standardized linear + squares + key dispersion interactions).

    Used inside the Stage 1 -> Stage 2 temporal-block bootstrap so 100-200 full
    Stage 1 re-estimations + SDID solves propagate Stage 1 meteorological uncertainty
    rigorously and rapidly.
    """
    # Columns follow DEFAULT_WEATHER_COLS order when present:
    # add squared terms for continuous meteorological variables (first 8 cols)
    n_cont = min(8, W.shape[1])
    sq = W[:, :n_cont] ** 2
    parts = [W, sq]
    if n_cont >= 2:
        # temp x wind_speed interaction (thermal inversion / dispersion proxy)
        parts.append((W[:, 0] * W[:, 1])[:, None])
    if n_cont >= 7:
        # pressure x wind_speed (anticyclonic stagnation proxy)
        parts.append((W[:, 6] * W[:, 1])[:, None])
    return np.hstack(parts)


@dataclass
class Stage12BootstrapResult:
    """Stage 1 -> Stage 2 two-way (city + chronological moving-block month) bootstrap result.

    Note: With N_tr = 1 treated city, bootstrap inference is strictly a secondary SI
    diagnostic; primary cross-city SDID inference is exact Ferman & Pinto (2019)
    studentized randomization (`p_fp_perm`). Uses chronological 3-month contiguous
    moving-block calendar resampling (preserving serial correlation and valid adjacent
    `np.diff` scaling in SDID), site-type-matched donor aggregation, and pre-period GCV
    Ridge regularization. Never uses a Gaussian tail approximation from small draw counts:
    `p_boot_empirical` uses exact finite-sample Phipson-Smyth (+1) continuity-corrected
    empirical counts (`>= 2 / (n_boot_ok + 1)`).
    """

    se_boot: float
    p_boot_normal: float  # Deprecated compatibility alias: max(p_boot_empirical, Student-t p on min(N_co-1, B-1) df); never Gaussian tail
    p_boot_percentile: float
    ci_low_95: float
    ci_high_95: float
    n_boot_ok: int
    boot_taus: np.ndarray
    p_boot_empirical: float = float("nan")
    resample_mode: str = "two_way_city_and_month"
    resample_cities: bool = True
    resample_months: bool = True
    temporal_block_months: int = 3
    ridge_gcv_median_alpha: float = float("nan")


def _draw_chronological_moving_blocks(
    rng: np.random.Generator,
    start_idx: int,
    length: int,
    block_months: int = 3,
) -> np.ndarray:
    """Draw contiguous `block_months` calendar blocks sorted in chronological order.

    Preserves within-block serial correlation and ensures adjacent columns passed to
    `np.diff(Y_co_pre, axis=1)` in `estimate_sdid_point` represent valid contiguous
    calendar transitions rather than i.i.d. shuffled months.
    """
    blk = max(1, min(int(block_months), max(1, length // 2)))
    n_full = length // blk
    rem = length - n_full * blk
    blocks: list[tuple[int, int]] = []
    if n_full > 0:
        starts = rng.integers(0, length - blk + 1, size=n_full)
        for s in starts:
            blocks.append((int(s), blk))
    if rem > 0:
        s_rem = int(rng.integers(0, length - rem + 1))
        blocks.append((s_rem, rem))
    blocks.sort(key=lambda b: (b[0], b[1]))
    return np.concatenate([start_idx + np.arange(s, s + bl, dtype=int) for s, bl in blocks])


def _select_gcv_ridge_alphas(
    N_pre: np.ndarray,
    X_pre: np.ndarray,
    XX_pre: np.ndarray,
    Y_pre: np.ndarray,
    XY_pre: np.ndarray,
    YY_pre: np.ndarray,
    alpha_grid: np.ndarray,
) -> np.ndarray:
    """Fast exact Golub-Heath-Wahba GCV Ridge penalty selection per station on pre-period stats."""
    n_st = N_pre.shape[0]
    p_dim = X_pre.shape[1]
    alphas_out = np.full(n_st, float(np.median(alpha_grid)), dtype=float)

    for s in range(n_st):
        n_obs = float(N_pre[s])
        if n_obs < max(40.0, float(p_dim) + 5.0):
            continue
        mu_x = X_pre[s] / n_obs
        y_mean = float(Y_pre[s]) / n_obs
        Sxx_c = XX_pre[s] - n_obs * np.outer(mu_x, mu_x)
        Sxy_c = XY_pre[s] - (n_obs * y_mean) * mu_x
        syy_c = max(0.0, float(YY_pre[s]) - n_obs * (y_mean ** 2))
        if syy_c <= 1e-12:
            continue
        sd_x = np.sqrt(np.maximum(np.diag(Sxx_c) / n_obs, 0.0))
        sd_x = np.where(sd_x > 1e-8, sd_x, 1.0)
        inv_sd = 1.0 / sd_x
        ZtZ = Sxx_c * np.outer(inv_sd, inv_sd)
        Zty = Sxy_c * inv_sd
        try:
            eigvals, Q = np.linalg.eigh(ZtZ)
        except np.linalg.LinAlgError:
            continue
        eigvals = np.maximum(eigvals, 0.0)
        u2 = (Q.T @ Zty) ** 2

        best_gcv = float("inf")
        best_a = float(alpha_grid[len(alpha_grid) // 2])
        for a in alpha_grid:
            a_f = float(a)
            denom_e = eigvals + a_f
            rss = max(1e-12, syy_c - float(np.sum(((eigvals + 2.0 * a_f) / (denom_e ** 2)) * u2)))
            df_eff = 1.0 + float(np.sum(eigvals / denom_e))
            if df_eff >= n_obs - 1.0:
                continue
            gcv = (rss / n_obs) / ((1.0 - df_eff / n_obs) ** 2)
            if np.isfinite(gcv) and gcv < best_gcv:
                best_gcv = gcv
                best_a = a_f
        alphas_out[s] = best_a
    return alphas_out


def compute_stage12_block_bootstrap(
    tr_daily: pd.DataFrame,
    don_daily: pd.DataFrame,
    treated_key: str,
    donor_keys: Sequence[str],
    pollutant: str,
    enf_date: str,
    pre_cutoff_date: str,
    keep_months: Sequence[str],
    log_scale: bool = True,
    log_floor: float = 0.5,
    zeta_lambda_mult: float | None = None,
    n_boot: int = 500,
    block_days: int = 30,
    random_state: int = 2026,
    max_workers: int = 12,
    tau_obs: float | None = None,
    Z_co_map: dict[str, np.ndarray] | None = None,
    z_tr: np.ndarray | None = None,
    cov_weight: float = 0.0,
    resample_cities: bool = True,
    resample_treated_stations: bool = True,
    temporal_block_months: int = 3,
    target_roadside_share: float | None = None,
    ridge_alpha_grid: Sequence[float] | None = None,
) -> Stage12BootstrapResult:
    """Propagate Stage 1 meteorological AND cross-city donor uncertainty into SDID SEs.

    Procedure (Two-Way Unit + Chronological Moving-Block Calendar Bootstrap):
      1. Restricts daily station-days strictly to balanced stations in `treated_key` and
         `donor_keys` across `keep_months`, indexed by contiguous calendar-month blocks
         stratified into pre-enforcement and post-enforcement strata.
      2. Selects each station's Stage 1 nonlinear-weather Ridge penalty `alpha_s*` strictly
         on the pre-period via exact Golub-Heath-Wahba GCV over `logspace(-1, 4, 12)`
         (matching `RidgeCV` in `normalize_station_pre_only_dml`, replacing hardcoded 50.0).
      3. For each draw `b = 1..n_boot` (default 500):
         a) Resamples contiguous `temporal_block_months`-month blocks (default 3 months)
            WITH replacement within pre and post strata jointly across treated and donor
            cities, sorted chronologically so `np.diff` in `estimate_sdid_point` operates
            on valid adjacent calendar steps rather than shuffled months.
         b) When `resample_cities=True` (default), resamples donor cities WITH replacement
            (size `N_co`, requiring >= 2 distinct donors); when `resample_treated_stations=True`
            and the treated zone has >= 2 balanced monitors, resamples treated stations as well.
         c) Aggregates each city's stations using exact site-type matching weights
            `(target_roadside_share, 1 - target_roadside_share)` whenever provided and the
            city contains both roadside and urban-background monitors.
      4. Re-fits Stage 1 per station on the resampled pre-period blocks using `alpha_s*`,
         re-solves SDID (`omega^(b)`, `lambda^(b)`, `tau^(b)`), and computes bias-centered
         empirical 95% CIs around `tau_obs` plus exact Phipson-Smyth (+1) empirical p-values
         bounded below by `2 / (n_boot_ok + 1)`.
    """
    mode_lbl = "two_way_city_and_month" if resample_cities else "month_only"

    def _empty_result(n_ok: int = 0, arr: np.ndarray | None = None) -> Stage12BootstrapResult:
        return Stage12BootstrapResult(
            se_boot=float("nan"),
            p_boot_normal=float("nan"),
            p_boot_percentile=float("nan"),
            ci_low_95=float("nan"),
            ci_high_95=float("nan"),
            n_boot_ok=n_ok,
            boot_taus=np.array([], dtype=float) if arr is None else arr,
            p_boot_empirical=float("nan"),
            resample_mode=mode_lbl,
            resample_cities=bool(resample_cities),
            resample_months=True,
            temporal_block_months=int(temporal_block_months),
            ridge_gcv_median_alpha=float("nan"),
        )

    keep_set = set(keep_months)
    enf_ts = pd.Timestamp(enf_date)
    enf_ym = enf_ts.to_period("M").strftime("%Y-%m")
    pre_months = sorted([m for m in keep_months if m < enf_ym])
    post_months = sorted([m for m in keep_months if m >= enf_ym])
    t_pre = len(pre_months)
    t_post = len(post_months)
    if t_pre < 4 or t_post < 2 or len(donor_keys) < 2:
        return _empty_result()

    avail_w = [
        c
        for c in DEFAULT_WEATHER_COLS
        if c in tr_daily.columns and c in don_daily.columns
    ]
    if not avail_w:
        return _empty_result()

    has_site_class = ("site_class" in tr_daily.columns) and ("site_class" in don_daily.columns)
    cols = ["city", "station_id", "date", pollutant, *avail_w]
    if has_site_class:
        cols = [*cols, "site_class"]

    tr_sub = tr_daily[cols].dropna(subset=["date", pollutant]).copy()
    tr_sub["date"] = pd.to_datetime(tr_sub["date"])
    tr_sub["ym"] = tr_sub["date"].dt.to_period("M").astype(str)
    tr_sub = tr_sub[tr_sub["ym"].isin(keep_set)].copy()

    dn_sub = don_daily[don_daily["city"].isin(set(donor_keys))][cols].dropna(subset=["date", pollutant]).copy()
    dn_sub["date"] = pd.to_datetime(dn_sub["date"])
    dn_sub["ym"] = dn_sub["date"].dt.to_period("M").astype(str)
    dn_sub = dn_sub[dn_sub["ym"].isin(keep_set)].copy()

    if tr_sub.empty or dn_sub.empty:
        return _empty_result()

    all_months_order = pre_months + post_months
    month_to_idx = {m: i for i, m in enumerate(all_months_order)}
    n_months = len(all_months_order)

    # Pack all stations into contiguous NumPy sufficient-statistic tensors for batched C/BLAS solves
    def _pack_city_tensors(
        df_in: pd.DataFrame, city_list: list[str]
    ) -> dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]]]:
        packed: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]]] = {}
        for cid in city_list:
            cdf = df_in[df_in["city"] == cid]
            st_list = []
            for _, sdf in cdf.groupby("station_id"):
                y_raw = sdf[pollutant].to_numpy(dtype=float)
                y_tgt = np.log(np.clip(y_raw, log_floor, None)) if log_scale else y_raw
                W_mat = sdf[avail_w].to_numpy(dtype=float)
                meds = np.nanmedian(W_mat, axis=0)
                meds = np.where(np.isfinite(meds), meds, 0.0)
                nans = np.isnan(W_mat)
                if nans.any():
                    W_mat[nans] = np.take(meds, np.where(nans)[1])
                X_exp = _expand_weather_features_ridge(W_mat)
                p_dim = X_exp.shape[1]
                m_idx = sdf["ym"].map(month_to_idx).to_numpy(dtype=int)
                uniq_m = np.unique(m_idx)
                if len(uniq_m) < max(4, int(0.8 * n_months)):
                    continue
                N_m = np.zeros(n_months, dtype=float)
                X_m = np.zeros((n_months, p_dim), dtype=float)
                XX_m = np.zeros((n_months, p_dim, p_dim), dtype=float)
                Y_m = np.zeros(n_months, dtype=float)
                YY_m = np.zeros(n_months, dtype=float)
                XY_m = np.zeros((n_months, p_dim), dtype=float)
                Xbar_m = np.zeros((n_months, p_dim), dtype=float)
                Ybar_m = np.full(n_months, np.nan, dtype=float)
                for mi in uniq_m:
                    mi_i = int(mi)
                    sel = m_idx == mi_i
                    Xm = X_exp[sel]
                    ym = y_tgt[sel]
                    nm = float(len(ym))
                    N_m[mi_i] = nm
                    xs = Xm.sum(axis=0)
                    ys = float(ym.sum())
                    X_m[mi_i] = xs
                    XX_m[mi_i] = Xm.T @ Xm
                    Y_m[mi_i] = ys
                    YY_m[mi_i] = float(np.dot(ym, ym))
                    XY_m[mi_i] = Xm.T @ ym
                    Xbar_m[mi_i] = xs / nm
                    Ybar_m[mi_i] = ys / nm
                is_rd = bool(has_site_class and str(sdf["site_class"].iloc[0]) == "roadside_kerbside")
                st_list.append((N_m, X_m, XX_m, Y_m, YY_m, XY_m, Xbar_m, Ybar_m, is_rd))
            if st_list:
                packed[cid] = st_list
        return packed

    tr_packed = _pack_city_tensors(tr_sub, [treated_key])
    dn_packed = _pack_city_tensors(dn_sub, list(donor_keys))
    valid_donors = [d for d in donor_keys if d in dn_packed]
    if treated_key not in tr_packed or len(valid_donors) < 2:
        return _empty_result()

    n_don = len(valid_donors)
    n_tr_st = len(tr_packed[treated_key])

    # Concatenate all stations into single batched tensors: [treated_stations..., donor_0_stations..., ...]
    all_st_tuples = list(tr_packed[treated_key])
    tr_slice = np.arange(0, n_tr_st, dtype=int)
    dn_slices: list[np.ndarray] = []
    offset = n_tr_st
    for cid in valid_donors:
        sts = dn_packed[cid]
        dn_slices.append(np.arange(offset, offset + len(sts), dtype=int))
        all_st_tuples.extend(sts)
        offset += len(sts)

    N_all = np.stack([t[0] for t in all_st_tuples], axis=0)        # (S, M)
    X_all = np.stack([t[1] for t in all_st_tuples], axis=0)        # (S, M, p)
    XX_all = np.stack([t[2] for t in all_st_tuples], axis=0)       # (S, M, p, p)
    Y_all = np.stack([t[3] for t in all_st_tuples], axis=0)        # (S, M)
    YY_all = np.stack([t[4] for t in all_st_tuples], axis=0)       # (S, M)
    XY_all = np.stack([t[5] for t in all_st_tuples], axis=0)       # (S, M, p)
    Xbar_all = np.stack([t[6] for t in all_st_tuples], axis=0)     # (S, M, p)
    Ybar_all = np.stack([t[7] for t in all_st_tuples], axis=0)     # (S, M)
    is_rd_all = np.array([t[8] for t in all_st_tuples], dtype=bool)
    p_dim = X_all.shape[2]
    diag_idx = np.arange(p_dim)

    # Pre-period exact GCV Ridge penalty selection per station (strictly on pre_months)
    alpha_grid = (
        np.asarray(ridge_alpha_grid, dtype=float)
        if ridge_alpha_grid is not None
        else np.logspace(-1.0, 4.0, 12)
    )
    w_orig_pre = np.zeros(n_months, dtype=float)
    w_orig_pre[:t_pre] = 1.0
    alpha_opt_all = _select_gcv_ridge_alphas(
        N_pre=N_all @ w_orig_pre,
        X_pre=np.einsum("smp,m->sp", X_all, w_orig_pre),
        XX_pre=np.einsum("smpq,m->spq", XX_all, w_orig_pre),
        Y_pre=Y_all @ w_orig_pre,
        XY_pre=np.einsum("smp,m->sp", XY_all, w_orig_pre),
        YY_pre=YY_all @ w_orig_pre,
        alpha_grid=alpha_grid,
    )
    med_gcv_alpha = float(np.median(alpha_opt_all))

    use_st_weights = (
        target_roadside_share is not None
        and np.isfinite(target_roadside_share)
        and has_site_class
    )
    w_rd_target = float(np.clip(target_roadside_share, 0.0, 1.0)) if use_st_weights else 0.5
    w_bg_target = 1.0 - w_rd_target

    rng = np.random.default_rng(random_state)
    draws: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for _ in range(n_boot):
        pre_d = _draw_chronological_moving_blocks(rng, 0, t_pre, block_months=temporal_block_months)
        post_d = _draw_chronological_moving_blocks(rng, t_pre, t_post, block_months=temporal_block_months)
        if resample_cities:
            don_idx = rng.integers(0, n_don, size=n_don)
            tries = 0
            while len(np.unique(don_idx)) < 2 and tries < 10:
                don_idx = rng.integers(0, n_don, size=n_don)
                tries += 1
        else:
            don_idx = np.arange(n_don, dtype=int)
        if resample_treated_stations and n_tr_st >= 2:
            tr_st_idx = rng.integers(0, n_tr_st, size=n_tr_st)
        else:
            tr_st_idx = np.arange(n_tr_st, dtype=int)
        draws.append((pre_d, post_d, don_idx, tr_st_idx))

    def _agg_city_series(d_mat: np.ndarray, rd_mask: np.ndarray) -> np.ndarray | None:
        if d_mat.size == 0 or np.all(np.isnan(d_mat)):
            return None
        if use_st_weights and rd_mask.any() and (~rd_mask).any():
            with np.errstate(all="ignore"):
                rd_vec = np.nanmean(d_mat[rd_mask], axis=0)
                bg_vec = np.nanmean(d_mat[~rd_mask], axis=0)
            if np.all(np.isfinite(rd_vec)) and np.all(np.isfinite(bg_vec)):
                return w_rd_target * rd_vec + w_bg_target * bg_vec
        with np.errstate(all="ignore"):
            c_vec = np.nanmean(d_mat, axis=0)
        return c_vec if np.all(np.isfinite(c_vec)) else None

    def _one_draw(
        spec: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ) -> float | None:
        pre_d, post_d, don_idx, tr_st_idx = spec
        # Batched Stage 1 GCV-Ridge fit across ALL S stations simultaneously in C/BLAS
        w = np.bincount(pre_d, minlength=n_months).astype(float)
        n_pre_all = N_all @ w
        ok_st = n_pre_all >= 40.0
        n_safe = np.where(ok_st, n_pre_all, 1.0)
        sx = np.einsum("smp,m->sp", X_all, w)
        sxx = np.einsum("smpq,m->spq", XX_all, w)
        sy = Y_all @ w
        sxy = np.einsum("smp,m->sp", XY_all, w)

        mu_x = sx / n_safe[:, None]
        y_mean = sy / n_safe
        Sxx_c = sxx - n_safe[:, None, None] * (mu_x[:, :, None] * mu_x[:, None, :])
        Sxy_c = sxy - (n_safe * y_mean)[:, None] * mu_x
        diag_c = np.diagonal(Sxx_c, axis1=1, axis2=2)
        sd_x = np.sqrt(np.maximum(diag_c / n_safe[:, None], 0.0))
        sd_x = np.where(sd_x > 1e-8, sd_x, 1.0)
        inv_sd = 1.0 / sd_x
        ZtZ = Sxx_c * (inv_sd[:, :, None] * inv_sd[:, None, :])
        ZtZ[:, diag_idx, diag_idx] += alpha_opt_all[:, None]
        Zty = Sxy_c * inv_sd
        try:
            beta = np.linalg.solve(ZtZ, Zty[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            return None
        coef_x = beta * inv_sd

        all_draw = np.concatenate([pre_d, post_d])
        series_all = Ybar_all[:, all_draw] - np.einsum(
            "stp,sp->st", Xbar_all[:, all_draw, :] - mu_x[:, None, :], coef_x
        )
        if not np.all(ok_st):
            series_all[~ok_st, :] = np.nan

        tr_sel = tr_slice[tr_st_idx]
        tr_mat = series_all[tr_sel]
        if tr_mat.size == 0 or np.all(np.isnan(tr_mat)):
            return None
        with np.errstate(all="ignore"):
            y_tr_b = np.nanmean(tr_mat, axis=0)
        if np.any(~np.isfinite(y_tr_b)):
            return None

        uniq_di = np.unique(don_idx)
        dn_cache: dict[int, np.ndarray | None] = {}
        for di in uniq_di:
            di_int = int(di)
            sl = dn_slices[di_int]
            dn_cache[di_int] = _agg_city_series(series_all[sl], is_rd_all[sl])

        co_rows: list[np.ndarray] = []
        co_cids: list[str] = []
        for di in don_idx:
            di_int = int(di)
            c_vec = dn_cache.get(di_int)
            if c_vec is not None:
                co_rows.append(c_vec)
                co_cids.append(valid_donors[di_int])
        if len(co_rows) < 2 or len(set(co_cids)) < 2:
            return None
        Y_co_b = np.vstack(co_rows)
        Z_co_b = None
        if Z_co_map is not None and z_tr is not None and cov_weight > 0.0:
            if all(c in Z_co_map for c in co_cids):
                Z_co_b = np.vstack([Z_co_map[c] for c in co_cids])
        try:
            tau_b, *_ = estimate_sdid_point(
                Y_co_b, y_tr_b, t_pre=t_pre, zeta_lambda_mult=zeta_lambda_mult,
                Z_co=Z_co_b, z_tr=z_tr if Z_co_b is not None else None,
                cov_weight=cov_weight if Z_co_b is not None else 0.0,
            )
            return float(tau_b) if np.isfinite(tau_b) else None
        except Exception:
            return None

    boot_vals: list[float] = []
    if max_workers > 1 and n_boot >= 20:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            for val in ex.map(_one_draw, draws):
                if val is not None:
                    boot_vals.append(val)
    else:
        for d in draws:
            val = _one_draw(d)
            if val is not None:
                boot_vals.append(val)

    arr = np.asarray(boot_vals, dtype=float)
    if len(arr) < 10:
        return _empty_result(n_ok=len(arr), arr=arr)

    se_b = float(np.std(arr, ddof=1))
    center = float(tau_obs) if (tau_obs is not None and np.isfinite(tau_obs)) else float(np.mean(arr))
    # Bias-center replicates around tau_obs so fast-Ridge vs LightGBM mean shift does not bias CIs or p-values
    shifted = center + (arr - float(np.mean(arr)))
    n_ok = len(shifted)

    # Exact finite-sample Phipson-Smyth (+1) empirical two-sided bootstrap p-value:
    # strictly bounded below by 2 / (n_ok + 1), never a Gaussian-tail <.001 from small draws!
    p_hi = float((1.0 + np.sum(shifted >= 0.0)) / (float(n_ok) + 1.0))
    p_lo = float((1.0 + np.sum(shifted <= 0.0)) / (float(n_ok) + 1.0))
    p_emp = float(min(1.0, 2.0 * min(p_hi, p_lo)))

    # Conservative Student-t diagnostic on df = min(n_don - 1, n_ok - 1) (NEVER Gaussian norm.sf!)
    df_eff = max(1, min(n_don - 1, n_ok - 1))
    p_t_df = (
        float(2.0 * stats.t.sf(abs(center) / se_b, df=df_eff))
        if se_b > 0
        else float("nan")
    )
    p_compat = float(max(p_emp, p_t_df)) if np.isfinite(p_t_df) else p_emp

    ci_lo = float(np.quantile(shifted, 0.025))
    ci_hi = float(np.quantile(shifted, 0.975))

    return Stage12BootstrapResult(
        se_boot=se_b,
        p_boot_normal=p_compat,
        p_boot_percentile=p_emp,
        ci_low_95=ci_lo,
        ci_high_95=ci_hi,
        n_boot_ok=n_ok,
        boot_taus=shifted,
        p_boot_empirical=p_emp,
        resample_mode=mode_lbl,
        resample_cities=bool(resample_cities),
        resample_months=True,
        temporal_block_months=int(temporal_block_months),
        ridge_gcv_median_alpha=med_gcv_alpha,
    )


# ---------------------------------------------------------------------------
# Formal Joint & Pairwise Wave-Comparison Tests 
# ---------------------------------------------------------------------------


@dataclass
class WaveContrastRow:
    """Pairwise contrast or trend test between two waves."""

    contrast_label: str
    wave_a: str
    wave_b: str
    diff_log: float
    diff_pct_points: float
    se_ind: float
    se_cov: float
    df_welch: float
    t_stat_ind: float
    p_value_t_ind: float
    ci_low_95_ind: float
    ci_high_95_ind: float
    t_stat_cov: float
    p_value_t_cov: float
    ci_low_95_cov: float
    ci_high_95_cov: float
    rho_ab: float
    n_shared_donors_ab: int
    raw_rho_ab: float = float("nan")
    df_cov: float = float("nan")
    collinear_placebo_flag: bool = False


@dataclass
class JointWaveComparisonResult:
    """Formal joint test of H0: tau_W1 = tau_W2 = tau_W3 ."""

    wave_names: list[str]
    taus_log: list[float]
    pcts_log: list[float]
    ses_fp_log: list[float]
    dfs: list[int]
    is_monotonically_attenuating: bool
    # Independent-wave Ferman-Pinto joint Wald test
    wald_chi2_ind: float
    p_joint_chi2_ind: float
    f_stat_ind: float
    df1: int
    df2_min: int
    p_joint_f_ind: float
    # Shared-donor covariance-adjusted Ferman-Pinto joint Wald test
    wald_chi2_cov: float
    p_joint_chi2_cov: float
    f_stat_cov: float
    p_joint_f_cov: float
    p_joint_perm_shared: float
    n_shared_donors_all3: int
    rho_12: float
    rho_23: float
    rho_13: float
    contrasts: list[WaveContrastRow]


def compute_joint_wave_comparison(
    wave_names: Sequence[str],
    taus_log: Sequence[float],
    ses_fp_log: Sequence[float],
    dfs: Sequence[int],
    rescaled_placebos_by_wave: Sequence[dict[str, float]] | None = None,
) -> JointWaveComparisonResult:
    """Test H0: tau_1 = tau_2 = ... = tau_K jointly and pairwise across London ULEZ waves.

    Computes:
      1. Independent-wave Ferman-Pinto Wald chi^2_{K-1} and conservative F_{K-1, min(df)} tests.
      2. Shared-donor covariance-adjusted Wald chi^2 and F tests using the empirical correlation
         of Ferman-Pinto rescaled placebos across donor cities shared between wave pairs.
      3. Exact nonparametric shared-donor permutation joint test over donors present in all K waves.
      4. All pairwise contrasts (W2 - W1, W3 - W2, W3 - W1) with Welch-Satterthwaite t-tests & 95% CIs.
      5. Strict monotonicity check (`is_monotonically_attenuating`: tau_1 <= tau_2 <= tau_3 <= 0
         or monotonically shrinking abatement magnitude from Wave 1 -> Wave 2 -> Wave 3).
    """
    names = list(wave_names)
    K = len(names)
    if K < 2:
        raise ValueError("compute_joint_wave_comparison requires at least 2 waves.")
    tau = np.asarray(taus_log, dtype=float)
    se = np.asarray(ses_fp_log, dtype=float)
    df_arr = np.asarray(dfs, dtype=int)
    pct = 100.0 * (np.exp(tau) - 1.0)

    # Monotonic attenuation check for abatement waves:
    # Wave 1 has the largest reduction (most negative tau), Wave 2 intermediate, Wave 3 smallest
    is_mono = bool(all(tau[i] <= tau[i + 1] + 1e-12 for i in range(K - 1)) and tau[0] < 0.0)

    # Contrast matrix R of shape (K-1, K): rows test tau_{i+1} - tau_i = 0
    R = np.zeros((K - 1, K), dtype=float)
    for i in range(K - 1):
        R[i, i] = -1.0
        R[i, i + 1] = 1.0

    Sigma_ind = np.diag(se ** 2)
    diff_vec = R @ tau
    V_ind = R @ Sigma_ind @ R.T
    wald_ind = float(diff_vec @ np.linalg.solve(V_ind, diff_vec))
    df1 = K - 1
    df2_min = int(max(1, np.min(df_arr)))
    p_chi2_ind = float(stats.chi2.sf(wald_ind, df=df1))
    f_ind = wald_ind / float(df1)
    p_f_ind = float(stats.f.sf(f_ind, df1, df2_min))

    # Build shared-donor correlation matrix across waves from Ferman-Pinto rescaled placebos
    corr_mat = np.eye(K, dtype=float)
    raw_rho_mat = np.eye(K, dtype=float)
    collinear_mat = np.zeros((K, K), dtype=bool)
    shared_counts = np.zeros((K, K), dtype=int)
    if rescaled_placebos_by_wave is not None and len(rescaled_placebos_by_wave) == K:
        for i in range(K):
            shared_counts[i, i] = len(rescaled_placebos_by_wave[i])
            for j in range(i + 1, K):
                common = sorted(
                    set(rescaled_placebos_by_wave[i].keys()) & set(rescaled_placebos_by_wave[j].keys())
                )
                shared_counts[i, j] = shared_counts[j, i] = len(common)
                if len(common) >= 4:
                    vi = np.array([rescaled_placebos_by_wave[i][c] for c in common], dtype=float)
                    vj = np.array([rescaled_placebos_by_wave[j][c] for c in common], dtype=float)
                    if np.std(vi) > 1e-12 and np.std(vj) > 1e-12:
                        raw_rho = float(np.corrcoef(vi, vj)[0, 1])
                        raw_rho_mat[i, j] = raw_rho_mat[j, i] = raw_rho
                        if raw_rho > 0.98:
                            # Trivially collinear same-window / same-donor-pool placebos:
                            # subtracting 2 * rho * se_i * se_j collapses SE and inflates Type-I
                            # error (~56%). Flag collinearity and disable covariance subtraction.
                            collinear_mat[i, j] = collinear_mat[j, i] = True
                            corr_mat[i, j] = corr_mat[j, i] = 0.0
                        else:
                            rho_ij = float(np.clip(raw_rho, -0.95, 0.95))
                            corr_mat[i, j] = corr_mat[j, i] = rho_ij

    # Ensure positive-definite covariance matrix via eigenvalue floor
    Sigma_cov = np.outer(se, se) * corr_mat
    eigvals, eigvecs = np.linalg.eigh(Sigma_cov)
    min_eig = 1e-6 * float(np.mean(se ** 2))
    if np.any(eigvals < min_eig):
        eigvals = np.maximum(eigvals, min_eig)
        Sigma_cov = (eigvecs * eigvals) @ eigvecs.T

    # Exact nonparametric shared-donor permutation joint test over donors present in ALL K waves
    n_shared_all = 0
    p_perm_shared = float("nan")
    V_cov = R @ Sigma_cov @ R.T
    wald_cov = float(diff_vec @ np.linalg.solve(V_cov, diff_vec))
    p_chi2_cov = float(stats.chi2.sf(wald_cov, df=df1))
    f_cov = wald_cov / float(df1)
    if rescaled_placebos_by_wave is not None and len(rescaled_placebos_by_wave) == K:
        common_all = sorted(set.intersection(*(set(m.keys()) for m in rescaled_placebos_by_wave)))
        n_shared_all = len(common_all)
        if n_shared_all >= 3:
            V_cov_inv = np.linalg.inv(V_cov)
            perm_stats: list[float] = []
            for cid in common_all:
                p_vec = np.array([rescaled_placebos_by_wave[w][cid] for w in range(K)], dtype=float)
                pd_vec = R @ p_vec
                perm_stats.append(float(pd_vec @ (V_cov_inv @ pd_vec)))
            p_arr_joint = np.asarray(perm_stats, dtype=float)
            p_perm_shared = float((1.0 + np.sum(p_arr_joint >= wald_cov - 1e-12)) / (float(n_shared_all) + 1.0))
    df2_cov_joint = int(max(1, min(df2_min, n_shared_all - 1))) if n_shared_all >= 4 else df2_min
    p_f_cov = float(stats.f.sf(f_cov, df1, df2_cov_joint))

    # Pairwise contrasts: all (i, j) with i < j, evaluating tau_j - tau_i
    contrasts: list[WaveContrastRow] = []
    for i in range(K):
        for j in range(i + 1, K):
            d_log = float(tau[j] - tau[i])
            d_pct = float(pct[j] - pct[i])
            v_i = float(se[i] ** 2)
            v_j = float(se[j] ** 2)
            se_ij_ind = float(np.sqrt(v_i + v_j))
            var_cov = max(float(Sigma_cov[i, i] + Sigma_cov[j, j] - 2.0 * Sigma_cov[i, j]), 1e-14)
            se_ij_cov = float(np.sqrt(var_cov))
            # Welch-Satterthwaite effective df for independent contrast
            num_w = (v_i + v_j) ** 2
            den_w = (v_i ** 2) / max(1, int(df_arr[i])) + (v_j ** 2) / max(1, int(df_arr[j]))
            df_w = float(max(1.0, num_w / den_w)) if den_w > 0 else float(df2_min)
            t_crit_ind = float(stats.t.ppf(0.975, df=df_w))

            # Shared-donor covariance df strictly capped at min(df_i, df_j, n_shared - 1)
            n_sh_ij = int(shared_counts[i, j])
            if n_sh_ij >= 4:
                df_cov_ij = float(max(1, min(int(df_arr[i]), int(df_arr[j]), n_sh_ij - 1)))
            else:
                df_cov_ij = df_w
            t_crit_cov = float(stats.t.ppf(0.975, df=df_cov_ij))

            t_ind = d_log / se_ij_ind if se_ij_ind > 0 else float("nan")
            p_ind = float(2.0 * stats.t.sf(abs(t_ind), df=df_w)) if np.isfinite(t_ind) else float("nan")
            t_cov = d_log / se_ij_cov if se_ij_cov > 0 else float("nan")
            p_cov = float(2.0 * stats.t.sf(abs(t_cov), df=df_cov_ij)) if np.isfinite(t_cov) else float("nan")

            contrasts.append(
                WaveContrastRow(
                    contrast_label=f"{names[j]}_minus_{names[i]}",
                    wave_a=names[i],
                    wave_b=names[j],
                    diff_log=d_log,
                    diff_pct_points=d_pct,
                    se_ind=se_ij_ind,
                    se_cov=se_ij_cov,
                    df_welch=df_w,
                    t_stat_ind=float(t_ind),
                    p_value_t_ind=p_ind,
                    ci_low_95_ind=float(d_log - t_crit_ind * se_ij_ind),
                    ci_high_95_ind=float(d_log + t_crit_ind * se_ij_ind),
                    t_stat_cov=float(t_cov),
                    p_value_t_cov=p_cov,
                    ci_low_95_cov=float(d_log - t_crit_cov * se_ij_cov),
                    ci_high_95_cov=float(d_log + t_crit_cov * se_ij_cov),
                    rho_ab=float(corr_mat[i, j]),
                    n_shared_donors_ab=n_sh_ij,
                    raw_rho_ab=float(raw_rho_mat[i, j]),
                    df_cov=df_cov_ij,
                    collinear_placebo_flag=bool(collinear_mat[i, j]),
                )
            )

    rho_12 = float(corr_mat[0, 1]) if K >= 2 else float("nan")
    rho_23 = float(corr_mat[1, 2]) if K >= 3 else float("nan")
    rho_13 = float(corr_mat[0, 2]) if K >= 3 else float("nan")

    return JointWaveComparisonResult(
        wave_names=names,
        taus_log=[float(x) for x in tau],
        pcts_log=[float(x) for x in pct],
        ses_fp_log=[float(x) for x in se],
        dfs=[int(x) for x in df_arr],
        is_monotonically_attenuating=is_mono,
        wald_chi2_ind=wald_ind,
        p_joint_chi2_ind=p_chi2_ind,
        f_stat_ind=f_ind,
        df1=df1,
        df2_min=df2_min,
        p_joint_f_ind=p_f_ind,
        wald_chi2_cov=wald_cov,
        p_joint_chi2_cov=p_chi2_cov,
        f_stat_cov=f_cov,
        p_joint_f_cov=p_f_cov,
        p_joint_perm_shared=p_perm_shared,
        n_shared_donors_all3=n_shared_all,
        rho_12=rho_12,
        rho_23=rho_23,
        rho_13=rho_13,
        contrasts=contrasts,
    )
