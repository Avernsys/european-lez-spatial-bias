"""Stage 1 Donut-Ring Bias Audit, Anticipation Split, Mechanisms, Event Study & Placebos (M4).

Consumes Stage 1 weather-normalized daily series (`stage1_weather_normalized_daily.parquet`)
and station-level DML estimates (`stage1_station_effects.csv`) to produce:
  1. outputs/tables/donut_sweep.csv         (Ring-by-ring + 3-city & 2-city constant-sample Donut audit)
  2. outputs/tables/anticipation_split.csv  (Pre-announcement vs Anticipation vs Post-enforcement)
  3. outputs/tables/mechanisms.csv          (Traffic vs Background & saturated Weekday vs Sunday DDD)
  4. outputs/tables/event_study.csv         (Quarterly leads & lags + formal pre-trend F-tests + df2)
  5. outputs/tables/placebos.csv            (Pre-enforcement -1y/-2y & pre-announcement -1y placebos)
  6. outputs/figures/donut_sweep.png
  7. outputs/figures/event_study.png
  8. outputs/figures/mechanisms_placebos.png

Usage:
    .venv/bin/python -m src.donut_did
"""

from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy import optimize, stats

from src.stage1_dml import (
    AMSTERDAM_MAX_DATE,
    AUDIT_EXCLUDED_STATIONS,
    DEFAULT_WEATHER_COLS,
    ContiguousTemporalBlockSplitter,
    apply_audit_cleaning,
    estimate_station_dml,
    validate_stage1_daily_schema,
)

matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_PROCESSED_DIR = REPO_ROOT / "data" / "processed"
OUTPUT_TABLES_DIR = REPO_ROOT / "outputs" / "tables"
OUTPUT_FIGURES_DIR = REPO_ROOT / "outputs" / "figures"

# Strict pre-ZES truncation date for Amsterdam 2022 Euro 6 LEZ evaluation:
# excludes Jan 1, 2025 Dutch ZES + Euro 5+ diesel-car ban contamination (6,108 station-days).
AMSTERDAM_LEZ_2022_CUTOFF = "2024-12-31"


def round_half_up(val: float, decimals: int) -> float:
    """Deterministic half-up rounding for exact consistency across CSV tables and manuscript."""
    if not np.isfinite(val):
        return float("nan")
    q = Decimal("1") if decimals == 0 else Decimal(f"1e-{decimals}")
    return float(Decimal(str(float(val))).quantize(q, rounding=ROUND_HALF_UP))


def truncate_amsterdam_pre_zes(
    daily_df: pd.DataFrame,
    cutoff_date: str = AMSTERDAM_LEZ_2022_CUTOFF,
) -> tuple[pd.DataFrame, int]:
    """Exclude Amsterdam station-days strictly after `cutoff_date` (2024-12-31).

    Prevents Amsterdam's Jan 1, 2025 ZES + Euro 5+ diesel-car ban from contaminating the
    2022 Euro 6 freight LEZ Donut DiD, anticipation split, mechanisms, and event study.
    """
    out = daily_df.copy()
    out["date"] = pd.to_datetime(out["date"])
    if "city" not in out.columns:
        return out, 0
    is_ams_post_zes = (out["city"] == "amsterdam") & (out["date"] > pd.Timestamp(cutoff_date))
    n_dropped = int(is_ams_post_zes.sum())
    if n_dropped > 0:
        out = out[~is_ams_post_zes].copy()
    return out, n_dropped


def _refresh_amsterdam_station_tau(
    station_df: pd.DataFrame,
    daily_trunc: pd.DataFrame,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """Recompute Amsterdam station-level `tau_post_dml` strictly on the truncated <=2024-12-31 panel."""
    if "amsterdam" not in cfg or daily_trunc.empty or "city" not in station_df.columns:
        return station_df
    out = station_df.copy()
    ann = pd.Timestamp(cfg["amsterdam"].get("lez_announcement_date", cfg["amsterdam"]["lez_effective_date"]))
    enf = pd.Timestamp(cfg["amsterdam"]["lez_effective_date"])
    ams_d = daily_trunc[daily_trunc["city"] == "amsterdam"].copy()
    if ams_d.empty or "y_weather_norm" not in ams_d.columns:
        return out
    ams_d["date"] = pd.to_datetime(ams_d["date"])
    for sid, grp in ams_d.groupby("station_id"):
        pre_v = grp.loc[grp["date"] < ann, "y_weather_norm"].dropna()
        post_v = grp.loc[grp["date"] >= enf, "y_weather_norm"].dropna()
        if not pre_v.empty and not post_v.empty:
            out.loc[out["station_id"] == sid, "tau_post_dml"] = float(post_v.mean() - pre_v.mean())
    return out

RING_ORDER = [
    "inside",
    "edge_0_1km",
    "edge_1_2km",
    "ring_2_4km",
    "ring_4_8km",
    "control_8_15km",
]


def assign_donut_ring(signed_dist_km: float) -> str:
    """Assign exact donut ring from signed metric distance to LEZ boundary (<0 inside, >0 outside)."""
    if signed_dist_km < 0.0:
        return "inside"
    if signed_dist_km < 1.0:
        return "edge_0_1km"
    if signed_dist_km < 2.0:
        return "edge_1_2km"
    if signed_dist_km < 4.0:
        return "ring_2_4km"
    if signed_dist_km < 8.0:
        return "ring_4_8km"
    if signed_dist_km <= 15.0:
        return "control_8_15km"
    return "far_gt_15km"


def assign_zone_group(signed_dist_km: pd.Series | np.ndarray) -> np.ndarray:
    """Consistent 4-band zone classifier: inside (<0), edge_0_2km, ring_2_4km, outer_4_15km."""
    d = np.asarray(signed_dist_km, dtype=float)
    return np.where(
        d < 0.0,
        "inside",
        np.where(
            d < 2.0,
            "edge_0_2km",
            np.where(d < 4.0, "ring_2_4km", "outer_4_15km"),
        ),
    )


def filter_identifying_cities(
    tr_df: pd.DataFrame,
    ctrl_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Ensure disjoint treated/control sets and drop cities lacking either treated or control units.

    Under city-by-time fixed effects, any city with 0 treated or 0 control stations contributes
    zero identifying variation to the DiD parameter while inflating station/cluster counts.
    """
    tr_ids = set(tr_df["station_id"])
    ctrl_ids = set(ctrl_df["station_id"])
    assert tr_ids.isdisjoint(ctrl_ids), (
        f"Treated and control station sets overlap! Shared: {sorted(tr_ids & ctrl_ids)}"
    )
    if "city" not in tr_df.columns or "city" not in ctrl_df.columns:
        return tr_df, ctrl_df, "unknown"
    valid_cities = sorted(set(tr_df["city"].unique()) & set(ctrl_df["city"].unique()))
    if not valid_cities:
        return tr_df.iloc[0:0].copy(), ctrl_df.iloc[0:0].copy(), ""
    tr_out = tr_df[tr_df["city"].isin(valid_cities)].copy()
    ctrl_out = ctrl_df[ctrl_df["city"].isin(valid_cities)].copy()
    return tr_out, ctrl_out, ",".join(valid_cities)


def twfe_clustered_did(
    df: pd.DataFrame,
    y_col: str,
    x_cols: list[str],
    unit_col: str = "station_id",
    time_col: str = "ym_city",
    weights_col: str | None = None,
) -> dict[str, Any]:
    """Two-way fixed effects (station FE + time-by-city FE) OLS with station-clustered SEs.

    Uses alternating projection (Frisch-Waugh-Lovell within-transformation) for exact TWFE
    estimation followed by CR1 station-clustered covariance with small-cluster DOF adjustment.
    """
    cols = [y_col, *x_cols, unit_col, time_col]
    if weights_col:
        cols.append(weights_col)
    sub = df[cols].dropna().copy()
    if len(sub) < 30 or sub[unit_col].nunique() < 4:
        return {"ok": False, "n_obs": len(sub), "n_clusters": int(sub[unit_col].nunique())}

    u_codes, u_uniques = pd.factorize(sub[unit_col])
    t_codes, t_uniques = pd.factorize(sub[time_col])
    n = len(sub)
    n_u = len(u_uniques)
    n_t = len(t_uniques)

    w = sub[weights_col].to_numpy(dtype=float) if weights_col else np.ones(n, dtype=float)
    M = sub[[y_col, *x_cols]].to_numpy(dtype=float).copy()

    u_wsum = np.bincount(u_codes, weights=w, minlength=n_u)
    t_wsum = np.bincount(t_codes, weights=w, minlength=n_t)
    for _ in range(30):
        prev = M.copy()
        for j in range(M.shape[1]):
            u_mean = np.bincount(u_codes, weights=w * M[:, j], minlength=n_u) / np.maximum(u_wsum, 1e-12)
            M[:, j] -= u_mean[u_codes]
            t_mean = np.bincount(t_codes, weights=w * M[:, j], minlength=n_t) / np.maximum(t_wsum, 1e-12)
            M[:, j] -= t_mean[t_codes]
        if np.max(np.abs(M - prev)) < 1e-9:
            break

    y_d = M[:, 0]
    X_d = M[:, 1:]
    sw = np.sqrt(w)
    Xw = X_d * sw[:, None]
    yw = y_d * sw

    k = Xw.shape[1]
    XtX = Xw.T @ Xw
    if np.linalg.matrix_rank(XtX) < k:
        XtX_inv = np.linalg.pinv(XtX)
    else:
        XtX_inv = np.linalg.inv(XtX)
    beta = XtX_inv @ (Xw.T @ yw)
    resid = yw - Xw @ beta

    scores = Xw * resid[:, None]
    cluster_scores = np.zeros((n_u, k), dtype=float)
    np.add.at(cluster_scores, u_codes, scores)
    meat = cluster_scores.T @ cluster_scores

    # Exact bipartite connected-component count (equals n_cities under city-by-time FEs)
    parent = list(range(n_u + n_t))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for uc, tc in zip(u_codes, t_codes):
        ru, rt = _find(int(uc)), _find(n_u + int(tc))
        if ru != rt:
            parent[rt] = ru
    n_components = len({_find(i) for i in range(n_u + n_t)})

    dof_denom = max(1, n - n_u - n_t - k + n_components)
    scale = (n_u / max(1, n_u - 1)) * ((n - 1) / dof_denom)
    vcov = scale * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))

    df_t = max(1, n_u - 1)
    tvals = np.divide(beta, se, out=np.full_like(beta, np.nan), where=se > 0)
    pvals = 2.0 * stats.t.sf(np.abs(tvals), df=df_t)
    t_crit = float(stats.t.ppf(0.975, df=df_t))

    return {
        "ok": True,
        "n_obs": n,
        "n_clusters": n_u,
        "n_fe_components": n_components,
        "params": {c: float(beta[i]) for i, c in enumerate(x_cols)},
        "se": {c: float(se[i]) for i, c in enumerate(x_cols)},
        "pvalues": {c: float(pvals[i]) for i, c in enumerate(x_cols)},
        "ci_low": {c: float(beta[i] - t_crit * se[i]) for i, c in enumerate(x_cols)},
        "ci_high": {c: float(beta[i] + t_crit * se[i]) for i, c in enumerate(x_cols)},
        "vcov": vcov,
        "x_cols": x_cols,
        "df_t": df_t,
        "cluster_scores": cluster_scores,
        "cluster_ids": np.asarray(u_uniques),
    }


def _compute_station_pretrend_slopes(
    daily_df: pd.DataFrame,
    cfg: dict[str, Any],
) -> dict[str, float]:
    """Compute pre-announcement linear trend slope (ug/m3 per year) per station for matching."""
    slopes: dict[str, float] = {}
    for (city, sid), grp in daily_df.groupby(["city", "station_id"]):
        ann_date = pd.Timestamp(cfg[city].get("lez_announcement_date", cfg[city]["lez_effective_date"]))
        pre = grp[grp["date"] < ann_date].dropna(subset=["y_weather_norm"])
        if len(pre) < 60:
            slopes[sid] = 0.0
            continue
        t_yr = (pre["date"] - pre["date"].min()).dt.days.to_numpy(dtype=float) / 365.25
        y = pre["y_weather_norm"].to_numpy(dtype=float)
        if np.std(t_yr) < 1e-6:
            slopes[sid] = 0.0
        else:
            slopes[sid] = float(np.cov(t_yr, y, ddof=0)[0, 1] / np.var(t_yr))
    return slopes


def compute_welch_satterthwaite_df(
    cluster_scores: np.ndarray,
    cluster_ids: np.ndarray,
    treated_ids: set[str],
    control_ids: set[str],
) -> dict[str, float]:
    """Compute conservative imbalance-aware degrees of freedom for a 2-group cluster DiD.

    Replaces naive `df_t = N_total - 1` (which ignores severe treatment/control imbalance such as
    N_tr=3, N_co=17) with Bell-McCaffrey / Welch-Satterthwaite effective degrees of freedom:
      - `df_two_sample`: `max(1, N_tr + N_co - 2)`
      - `df_imbalance_hom`: homoskedastic imbalance-aware Welch-Satterthwaite df
        `(1/N_tr + 1/N_co)^2 / ((1/N_tr)^2/(N_tr - 1) + (1/N_co)^2/(N_co - 1))`
      - `df_welch`: empirical Welch-Satterthwaite df from treated vs control cluster score variances
        `v_g = (N_g / (N_g - 1)) * sum((c_i - mean_g)^2)`, bounded in `[min(N_tr,N_co)-1, N_tr+N_co-2]`
      - `df_min_group`: `max(1, min(N_tr, N_co) - 1)` (conservative small-group lower bound)
      - `df_mde_effective`: `min(df_welch, df_imbalance_hom)` — conservative effective df that
        penalizes both unequal group sizes AND unequal cluster-score variances.
    """
    scores_1d = np.asarray(cluster_scores, dtype=float)
    if scores_1d.ndim == 2:
        scores_1d = scores_1d[:, 0]
    cids = np.asarray(cluster_ids)
    is_tr = np.array([cid in treated_ids for cid in cids], dtype=bool)
    is_co = np.array([cid in control_ids for cid in cids], dtype=bool)

    s_tr = scores_1d[is_tr]
    s_co = scores_1d[is_co]
    n_tr = int(len(s_tr))
    n_co = int(len(s_co))

    df_two = float(max(1, n_tr + n_co - 2))
    df_min = float(max(1, min(n_tr, n_co) - 1))

    if n_tr < 2 or n_co < 2:
        return {
            "df_two_sample": df_two,
            "df_imbalance_hom": df_min,
            "df_welch": df_min,
            "df_min_group": df_min,
            "df_mde_effective": df_min,
        }

    # Homoskedastic imbalance-aware Bell-McCaffrey / Welch-Satterthwaite df
    a_tr = 1.0 / n_tr
    a_co = 1.0 / n_co
    df_imb_hom = float(((a_tr + a_co) ** 2) / ((a_tr ** 2) / (n_tr - 1.0) + (a_co ** 2) / (n_co - 1.0)))

    # Empirical Welch-Satterthwaite df from within-group cluster score dispersion
    v_tr = (n_tr / (n_tr - 1.0)) * float(np.sum((s_tr - float(np.mean(s_tr))) ** 2))
    v_co = (n_co / (n_co - 1.0)) * float(np.sum((s_co - float(np.mean(s_co))) ** 2))
    denom_w = (v_tr ** 2) / (n_tr - 1.0) + (v_co ** 2) / (n_co - 1.0)
    if denom_w > 1e-24 and (v_tr + v_co) > 0.0:
        df_welch = float(((v_tr + v_co) ** 2) / denom_w)
        df_welch = float(np.clip(df_welch, df_min, df_two))
    else:
        df_welch = df_imb_hom

    df_eff = float(max(1.0, min(df_welch, df_imb_hom)))
    return {
        "df_two_sample": df_two,
        "df_imbalance_hom": df_imb_hom,
        "df_welch": df_welch,
        "df_min_group": df_min,
        "df_mde_effective": df_eff,
    }


def compute_two_sided_mde(
    se: float,
    df: int | float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> float:
    """Compute exact small-sample two-sided Minimum Detectable Effect (MDE) via noncentral-t.

    Solves P(|T_{df, nc}| > t_{1 - alpha/2, df}) = power for noncentrality `nc`, returning
    MDE = nc * se. Supports continuous (Welch-Satterthwaite) degrees of freedom `df >= 1.0`
    and falls back to normal approximation when `df > 500`.
    """
    df_f = float(df)
    if not np.isfinite(se) or se <= 0.0 or not np.isfinite(df_f) or df_f < 1.0:
        return float("nan")
    if df_f > 500.0:
        z_a = float(stats.norm.ppf(1.0 - alpha / 2.0))
        z_b = float(stats.norm.ppf(power))
        return float((z_a + z_b) * se)

    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df_f))

    def _power_gap(nc: float) -> float:
        p_hi = float(stats.nct.sf(t_crit, df_f, nc))
        p_lo = float(stats.nct.cdf(-t_crit, df_f, nc))
        if not np.isfinite(p_hi):
            p_hi = 1.0 if nc > t_crit else 0.0
        if not np.isfinite(p_lo):
            p_lo = 0.0
        return (p_hi + p_lo) - power

    t_approx = t_crit + float(stats.t.ppf(power, df=df_f))
    hi = max(4.0, 1.4 * t_approx)
    while _power_gap(hi) < 0.0 and hi < 2000.0:
        hi *= 1.5
    if _power_gap(hi) < 0.0:
        return float("nan")
    nc_star = float(optimize.brentq(_power_gap, 0.0, hi, xtol=1e-8))
    return float(nc_star * se)


def _match_controls_to_treated(
    station_meta: pd.DataFrame,
    treated_ids: set[str],
    control_ids: set[str],
    k_neighbors: int = 3,
) -> dict[str, float]:
    """Match each treated station to k nearest out-of-ring controls on baseline NO2 & road type ONLY.

    Per (Daw & Hatfield 2018 regression-to-the-mean bias), noisy `pre_trend_slope`
    is strictly excluded from matching covariates.
    """
    tr = station_meta[station_meta["station_id"].isin(treated_ids)].copy()
    ct = station_meta[station_meta["station_id"].isin(control_ids)].copy()
    if tr.empty or ct.empty:
        return {}

    feat_cols = ["baseline_pre_mean", "is_traffic_num"]
    combined = pd.concat([tr[feat_cols], ct[feat_cols]], ignore_index=True)
    mu = combined.mean()
    sd = combined.std(ddof=0).replace(0.0, 1.0)

    Z_tr = ((tr[feat_cols] - mu) / sd).to_numpy(dtype=float) * np.array([1.0, 2.0])
    Z_ct = ((ct[feat_cols] - mu) / sd).to_numpy(dtype=float) * np.array([1.0, 2.0])

    weights: dict[str, float] = {sid: 1.0 for sid in tr["station_id"]}
    k_eff = min(k_neighbors, len(ct))
    ct_ids = ct["station_id"].to_numpy()
    for i in range(len(tr)):
        dists = np.linalg.norm(Z_ct - Z_tr[i], axis=1)
        for idx in np.argsort(dists)[:k_eff]:
            cid = str(ct_ids[idx])
            weights[cid] = weights.get(cid, 0.0) + (1.0 / k_eff)
    return weights


def _run_pair_raw_and_matched(
    sub: pd.DataFrame,
    sub_meta: pd.DataFrame,
    tr_ids: set[str],
    ctrl_ids: set[str],
    scope: str,
    analysis_type: str,
    ring_or_buffer: str,
    control_def: str,
    rows: list[dict[str, Any]],
) -> None:
    """Run disjoint, identifying-city-filtered raw & matched TWFE DiD and append to rows."""
    tr_df = sub[sub["station_id"].isin(tr_ids)]
    ctrl_df = sub[sub["station_id"].isin(ctrl_ids)]
    tr_df, ctrl_df, id_cities = filter_identifying_cities(tr_df, ctrl_df)
    if tr_df["station_id"].nunique() < 2 or ctrl_df["station_id"].nunique() < 2:
        return

    id_tr_ids = set(tr_df["station_id"].unique())
    id_ctrl_ids = set(ctrl_df["station_id"].unique())
    pre_tr_mean = float(
        sub_meta.loc[sub_meta["station_id"].isin(id_tr_ids), "baseline_pre_mean"].mean()
    ) if "baseline_pre_mean" in sub_meta.columns else float("nan")
    pair_df = pd.concat([tr_df, ctrl_df], ignore_index=True)
    pair_df["treat_x_post"] = pair_df["station_id"].isin(id_tr_ids).astype(float) * pair_df["is_post_clean"]

    res_raw = twfe_clustered_did(pair_df, "y_weather_norm", ["treat_x_post"])
    if res_raw["ok"]:
        # Same regression on measured concentrations, without any weather adjustment.
        res_u = twfe_clustered_did(pair_df, "y_raw", ["treat_x_post"])
        se_r = float(res_raw["se"]["treat_x_post"])
        df_r = int(res_raw["df_t"])
        dfs_r = compute_welch_satterthwaite_df(
            res_raw["cluster_scores"], res_raw["cluster_ids"], id_tr_ids, id_ctrl_ids
        )
        mde_r = compute_two_sided_mde(se_r, dfs_r["df_mde_effective"], alpha=0.05, power=0.80)
        mde_r_pct = (100.0 * mde_r / pre_tr_mean) if (np.isfinite(mde_r) and np.isfinite(pre_tr_mean) and pre_tr_mean > 0) else np.nan
        mde_r_two = compute_two_sided_mde(se_r, dfs_r["df_two_sample"], alpha=0.05, power=0.80)
        mde_r_min = compute_two_sided_mde(se_r, dfs_r["df_min_group"], alpha=0.05, power=0.80)
        mde_r_min_pct = (100.0 * mde_r_min / pre_tr_mean) if (np.isfinite(mde_r_min) and np.isfinite(pre_tr_mean) and pre_tr_mean > 0) else np.nan
        rows.append(
            {
                "scope": scope,
                "identifying_cities": id_cities,
                "analysis_type": analysis_type,
                "ring_or_buffer": ring_or_buffer,
                "control_def": control_def,
                "spec": "raw_twfe",
                "n_treated_stations": len(id_tr_ids),
                "n_control_stations": len(id_ctrl_ids),
                "n_obs": res_raw["n_obs"],
                "df_t": df_r,
                "df_two_sample": int(dfs_r["df_two_sample"]),
                "df_welch": float(dfs_r["df_welch"]),
                "df_imbalance_hom": float(dfs_r["df_imbalance_hom"]),
                "df_mde_effective": float(dfs_r["df_mde_effective"]),
                "df_min_group": int(dfs_r["df_min_group"]),
                "pre_treated_mean": pre_tr_mean,
                "did_est": res_raw["params"]["treat_x_post"],
                "se_cluster": se_r,
                "p_value": res_raw["pvalues"]["treat_x_post"],
                "ci_low_95": res_raw["ci_low"]["treat_x_post"],
                "ci_high_95": res_raw["ci_high"]["treat_x_post"],
                "mde_80_ug_m3": mde_r,
                "mde_80_pct_of_pre_mean": mde_r_pct,
                "mde_80_two_sample_ug_m3": mde_r_two,
                "mde_80_min_group_ug_m3": mde_r_min,
                "mde_80_min_group_pct_of_pre_mean": mde_r_min_pct,
                "did_unadjusted": res_u["params"]["treat_x_post"],
                "p_value_unadjusted": res_u["pvalues"]["treat_x_post"],
            }
        )

    # Within-city nearest-neighbor matching on identifying cities only (baseline NO2 + road type ONLY)
    w_map: dict[str, float] = {}
    id_meta = sub_meta[sub_meta["station_id"].isin(id_tr_ids | id_ctrl_ids)]
    for _, c_meta in id_meta.groupby("city"):
        c_tr = set(c_meta.loc[c_meta["station_id"].isin(id_tr_ids), "station_id"])
        c_ct = set(c_meta.loc[c_meta["station_id"].isin(id_ctrl_ids), "station_id"])
        w_map.update(_match_controls_to_treated(c_meta, c_tr, c_ct, k_neighbors=3))

    if w_map:
        mdf = pair_df[pair_df["station_id"].isin(w_map.keys())].copy()
        mdf["match_w"] = mdf["station_id"].map(w_map)
        res_m = twfe_clustered_did(mdf, "y_weather_norm", ["treat_x_post"], weights_col="match_w")
        if res_m["ok"]:
            m_tr_ids = id_tr_ids & set(w_map.keys())
            m_ct_ids = id_ctrl_ids & set(w_map.keys())
            m_tr = len(m_tr_ids)
            m_ct = len(m_ct_ids)
            m_cities = ",".join(sorted(mdf["city"].unique()))
            res_mu = twfe_clustered_did(mdf, "y_raw", ["treat_x_post"], weights_col="match_w")
            se_m = float(res_m["se"]["treat_x_post"])
            df_m = int(res_m["df_t"])
            dfs_m = compute_welch_satterthwaite_df(
                res_m["cluster_scores"], res_m["cluster_ids"], m_tr_ids, m_ct_ids
            )
            mde_m = compute_two_sided_mde(se_m, dfs_m["df_mde_effective"], alpha=0.05, power=0.80)
            mde_m_pct = (100.0 * mde_m / pre_tr_mean) if (np.isfinite(mde_m) and np.isfinite(pre_tr_mean) and pre_tr_mean > 0) else np.nan
            mde_m_two = compute_two_sided_mde(se_m, dfs_m["df_two_sample"], alpha=0.05, power=0.80)
            mde_m_min = compute_two_sided_mde(se_m, dfs_m["df_min_group"], alpha=0.05, power=0.80)
            mde_m_min_pct = (100.0 * mde_m_min / pre_tr_mean) if (np.isfinite(mde_m_min) and np.isfinite(pre_tr_mean) and pre_tr_mean > 0) else np.nan
            rows.append(
                {
                    "scope": scope,
                    "identifying_cities": m_cities,
                    "analysis_type": analysis_type,
                    "ring_or_buffer": ring_or_buffer,
                    "control_def": control_def,
                    "spec": "matched_twfe",
                    "n_treated_stations": m_tr,
                    "n_control_stations": m_ct,
                    "n_obs": res_m["n_obs"],
                    "df_t": df_m,
                    "df_two_sample": int(dfs_m["df_two_sample"]),
                    "df_welch": float(dfs_m["df_welch"]),
                    "df_imbalance_hom": float(dfs_m["df_imbalance_hom"]),
                    "df_mde_effective": float(dfs_m["df_mde_effective"]),
                    "df_min_group": int(dfs_m["df_min_group"]),
                    "pre_treated_mean": pre_tr_mean,
                    "did_est": res_m["params"]["treat_x_post"],
                    "se_cluster": se_m,
                    "p_value": res_m["pvalues"]["treat_x_post"],
                    "ci_low_95": res_m["ci_low"]["treat_x_post"],
                    "ci_high_95": res_m["ci_high"]["treat_x_post"],
                    "mde_80_ug_m3": mde_m,
                    "mde_80_pct_of_pre_mean": mde_m_pct,
                    "mde_80_two_sample_ug_m3": mde_m_two,
                    "mde_80_min_group_ug_m3": mde_m_min,
                    "mde_80_min_group_pct_of_pre_mean": mde_m_min_pct,
                    "did_unadjusted": res_mu["params"]["treat_x_post"],
                    "p_value_unadjusted": res_mu["pvalues"]["treat_x_post"],
                }
            )


def run_donut_sweep(
    daily_df: pd.DataFrame,
    station_df: pd.DataFrame,
    cfg: dict[str, Any],
    truncate_ams_2025: bool = True,
) -> pd.DataFrame:
    """Run (A) ring-by-ring effects and (B) constant-sample 3-city & 2-city Donut-buffer bias audits."""
    df = daily_df.copy()
    if truncate_ams_2025:
        df, _ = truncate_amsterdam_pre_zes(df)
    df["date"] = pd.to_datetime(df["date"])
    df["ring"] = df["signed_dist_km"].apply(assign_donut_ring)
    df["ym_city"] = df["city"] + "_" + df["date"].dt.to_period("M").astype(str)

    smeta = _refresh_amsterdam_station_tau(station_df, df, cfg) if truncate_ams_2025 else station_df.copy()
    smeta["ring"] = smeta["signed_dist_km"].apply(assign_donut_ring)
    smeta["is_traffic_num"] = (smeta["station_type"].str.lower() == "traffic").astype(float)

    df["is_post_clean"] = 0.0
    df["keep_pre_or_post"] = False
    for city, cinfo in cfg.items():
        if cinfo.get("role") != "primary_empirical":
            continue
        ann = pd.Timestamp(cinfo.get("lez_announcement_date", cinfo["lez_effective_date"]))
        enf = pd.Timestamp(cinfo["lez_effective_date"])
        m_c = df["city"] == city
        df.loc[m_c & (df["date"] >= enf), "is_post_clean"] = 1.0
        df.loc[m_c & ((df["date"] < ann) | (df["date"] >= enf)), "keep_pre_or_post"] = True

    clean_df = df[df["keep_pre_or_post"]].copy()

    rows: list[dict[str, Any]] = []
    # Include both 3-city pooled AND constant 2-city (london+paris, which have 8-15km controls)
    scope_defs = [
        ("pooled", clean_df, smeta),
        (
            "pooled_2city_lp",
            clean_df[clean_df["city"].isin(["london", "paris"])].copy(),
            smeta[smeta["city"].isin(["london", "paris"])].copy(),
        ),
    ]
    for c, info in cfg.items():
        if info.get("role") == "primary_empirical":
            scope_defs.append((c, clean_df[clean_df["city"] == c].copy(), smeta[smeta["city"] == c].copy()))

    for scope, sub, sub_meta in scope_defs:
        if sub.empty:
            continue

        # Outer control for ring-by-ring sweep: 4-15 km for 3-city pooled (keeps all 3 cities!),
        # and 8-15 km for 2-city LP & London where >=3 8-15km stations exist.
        ctrl_8_15 = set(sub_meta.loc[sub_meta["ring"] == "control_8_15km", "station_id"])
        ctrl_4_15 = set(sub_meta.loc[sub_meta["ring"].isin(["ring_4_8km", "control_8_15km"]), "station_id"])
        if scope in ("pooled_2city_lp", "london") and len(ctrl_8_15) >= 3:
            ctrl_ids, ctrl_label = ctrl_8_15, "8-15km"
        else:
            ctrl_ids, ctrl_label = ctrl_4_15, "4-15km"

        # Part A: Ring-by-ring DiD relative to outer control (raw & matched)
        for ring in RING_ORDER:
            tr_ids = set(sub_meta.loc[sub_meta["ring"] == ring, "station_id"])
            if not tr_ids:
                continue
            if tr_ids.issubset(ctrl_ids):
                vals = sub_meta.loc[sub_meta["station_id"].isin(tr_ids), "tau_post_dml"]
                se_mean = float(vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else np.nan
                rows.append(
                    {
                        "scope": scope,
                        "identifying_cities": ",".join(sorted(sub_meta.loc[sub_meta["station_id"].isin(tr_ids), "city"].unique())),
                        "analysis_type": "ring_vs_outer_control",
                        "ring_or_buffer": ring,
                        "control_def": f"ref_{ctrl_label}",
                        "spec": "reference_ring_mean",
                        "n_treated_stations": len(tr_ids),
                        "n_control_stations": 0,
                        "n_obs": int(sub[sub["station_id"].isin(tr_ids)].shape[0]),
                        "df_t": max(0, len(tr_ids) - 1),
                        "pre_treated_mean": float(sub_meta.loc[sub_meta["station_id"].isin(tr_ids), "baseline_pre_mean"].mean())
                        if "baseline_pre_mean" in sub_meta.columns
                        else np.nan,
                        "did_est": float(vals.mean()),
                        "se_cluster": se_mean,
                        "p_value": np.nan,
                        "ci_low_95": float(vals.mean() - 1.96 * se_mean) if np.isfinite(se_mean) else np.nan,
                        "ci_high_95": float(vals.mean() + 1.96 * se_mean) if np.isfinite(se_mean) else np.nan,
                        "mde_80_ug_m3": np.nan,
                        "mde_80_pct_of_pre_mean": np.nan,
                    }
                )
                continue

            _run_pair_raw_and_matched(
                sub, sub_meta, tr_ids, ctrl_ids, scope, "ring_vs_outer_control", ring, ctrl_label, rows
            )

        # Part A2: Near-perimeter (0-4 km) vs 4-15 km
        tr_0_4 = set(sub_meta.loc[(sub_meta["signed_dist_km"] >= 0.0) & (sub_meta["signed_dist_km"] < 4.0), "station_id"])
        _run_pair_raw_and_matched(
            sub, sub_meta, tr_0_4, ctrl_4_15, scope, "near_edge_0_4km_vs_4_15km", "near_edge_0_4km", "4-15km", rows
        )

        # Part B: Contaminated-Control / Donut Buffer Audit (inside vs outside[buffer_km..15km])
        inside_ids = set(sub_meta.loc[sub_meta["signed_dist_km"] < 0.0, "station_id"])
        for buf_km in [0.0, 1.0, 2.0, 4.0, 8.0]:
            out_ids = set(
                sub_meta.loc[
                    (sub_meta["signed_dist_km"] >= buf_km) & (sub_meta["signed_dist_km"] <= 15.0),
                    "station_id",
                ]
            )
            _run_pair_raw_and_matched(
                sub,
                sub_meta,
                inside_ids,
                out_ids,
                scope,
                "donut_buffer_bias_audit",
                f"exclude_0_{int(buf_km)}km",
                f"{int(buf_km)}-15km",
                rows,
            )

    return pd.DataFrame(rows)


def run_anticipation_split(
    daily_df: pd.DataFrame,
    station_df: pd.DataFrame,
    cfg: dict[str, Any],
    truncate_ams_2025: bool = True,
) -> pd.DataFrame:
    """Separate pre-announcement, anticipation, and post-enforcement DiD shifts across rings."""
    df = daily_df.copy()
    if truncate_ams_2025:
        df, _ = truncate_amsterdam_pre_zes(df)
    df["date"] = pd.to_datetime(df["date"])
    df["ym_city"] = df["city"] + "_" + df["date"].dt.to_period("M").astype(str)
    df["zone_group"] = assign_zone_group(df["signed_dist_km"])

    df["is_ant"] = 0.0
    df["is_post"] = 0.0
    for city, cinfo in cfg.items():
        if cinfo.get("role") != "primary_empirical":
            continue
        ann = pd.Timestamp(cinfo.get("lez_announcement_date", cinfo["lez_effective_date"]))
        enf = pd.Timestamp(cinfo["lez_effective_date"])
        m = df["city"] == city
        df.loc[m & (df["date"] >= ann) & (df["date"] < enf), "is_ant"] = 1.0
        df.loc[m & (df["date"] >= enf), "is_post"] = 1.0

    rows: list[dict[str, Any]] = []
    scopes = ["pooled"] + [c for c, info in cfg.items() if info.get("role") == "primary_empirical"]
    for scope in scopes:
        sub = df if scope == "pooled" else df[df["city"] == scope]
        ctrl = sub[sub["zone_group"] == "outer_4_15km"]
        if ctrl["station_id"].nunique() < 2:
            continue
        for zg, zg_mask in [
            ("inside", sub["signed_dist_km"] < 0.0),
            ("edge_0_2km", (sub["signed_dist_km"] >= 0.0) & (sub["signed_dist_km"] < 2.0)),
            ("near_edge_0_4km", (sub["signed_dist_km"] >= 0.0) & (sub["signed_dist_km"] < 4.0)),
            ("ring_2_4km", (sub["signed_dist_km"] >= 2.0) & (sub["signed_dist_km"] < 4.0)),
        ]:
            tr_raw = sub[zg_mask]
            tr, ctrl_id, id_cities = filter_identifying_cities(tr_raw, ctrl)
            if tr["station_id"].nunique() < 2 or ctrl_id["station_id"].nunique() < 2:
                continue
            pair = pd.concat([tr, ctrl_id], ignore_index=True)
            is_tr = pair["station_id"].isin(set(tr["station_id"])).astype(float)
            pair["tr_x_ant"] = is_tr * pair["is_ant"]
            pair["tr_x_post"] = is_tr * pair["is_post"]
            x_cols = ["tr_x_ant", "tr_x_post"] if pair["tr_x_ant"].sum() > 30 else ["tr_x_post"]
            res = twfe_clustered_did(pair, "y_weather_norm", x_cols)
            if not res["ok"]:
                continue
            for period_col, period_name in [("tr_x_ant", "anticipation"), ("tr_x_post", "post_enforcement")]:
                if period_col not in res["params"]:
                    continue
                rows.append(
                    {
                        "scope": scope,
                        "identifying_cities": id_cities,
                        "zone_group": zg,
                        "control_group": "outer_4_15km",
                        "period": period_name,
                        "n_treated_stations": int(tr["station_id"].nunique()),
                        "n_control_stations": int(ctrl_id["station_id"].nunique()),
                        "n_obs": res["n_obs"],
                        "did_est": res["params"][period_col],
                        "se_cluster": res["se"][period_col],
                        "p_value": res["pvalues"][period_col],
                        "ci_low_95": res["ci_low"][period_col],
                        "ci_high_95": res["ci_high"][period_col],
                    }
                )
    return pd.DataFrame(rows)


def run_mechanisms(
    daily_df: pd.DataFrame,
    cfg: dict[str, Any],
    truncate_ams_2025: bool = True,
) -> pd.DataFrame:
    """Mechanism splits: (1) Traffic vs Background, (2) Weekday vs Sunday & saturated DDD.

    Fixes adversary Pass 1 C1 (saturated ym_city_wk FE in DDD absorbs is_weekday main effect),
    C2 (properly separates ring_2_4km from outer_4_15km controls >= 4 km), and M2 (drops
    zero-control cities before pooled TWFE so traffic DiD reports true identifying N).
    """
    df = daily_df.copy()
    if truncate_ams_2025:
        df, _ = truncate_amsterdam_pre_zes(df)
    df["date"] = pd.to_datetime(df["date"])
    df["ym_city"] = df["city"] + "_" + df["date"].dt.to_period("M").astype(str)
    df["zone_group"] = assign_zone_group(df["signed_dist_km"])

    df["is_post"] = 0.0
    df["keep"] = False
    for city, cinfo in cfg.items():
        if cinfo.get("role") != "primary_empirical":
            continue
        ann = pd.Timestamp(cinfo.get("lez_announcement_date", cinfo["lez_effective_date"]))
        enf = pd.Timestamp(cinfo["lez_effective_date"])
        m = df["city"] == city
        df.loc[m & (df["date"] >= enf), "is_post"] = 1.0
        df.loc[m & ((df["date"] < ann) | (df["date"] >= enf)), "keep"] = True

    clean = df[df["keep"]].copy()
    clean["st_type_clean"] = clean["station_type"].str.lower().apply(
        lambda s: "traffic" if any(k in str(s) for k in ("traffic", "kerb", "road")) else "background"
    )
    clean["dow"] = clean["date"].dt.day_of_week

    rows: list[dict[str, Any]] = []
    scopes = ["pooled"] + [c for c, info in cfg.items() if info.get("role") == "primary_empirical"]

    for scope in scopes:
        sub = clean if scope == "pooled" else clean[clean["city"] == scope]

        # 1. Traffic vs Background split (strictly disjoint outer_4_15km controls >= 4 km!)
        for st_type in ["traffic", "background"]:
            s_sub = sub[sub["st_type_clean"] == st_type]
            ctrl_same = s_sub[s_sub["zone_group"] == "outer_4_15km"]
            for zg, zg_mask in [
                ("inside", s_sub["signed_dist_km"] < 0.0),
                ("edge_0_2km", (s_sub["signed_dist_km"] >= 0.0) & (s_sub["signed_dist_km"] < 2.0)),
                ("near_edge_0_4km", (s_sub["signed_dist_km"] >= 0.0) & (s_sub["signed_dist_km"] < 4.0)),
            ]:
                tr_raw = s_sub[zg_mask]
                tr, ctrl_id, id_cities = filter_identifying_cities(tr_raw, ctrl_same)
                if tr["station_id"].nunique() < 2 or ctrl_id["station_id"].nunique() < 2:
                    continue
                pair = pd.concat([tr, ctrl_id], ignore_index=True)
                pair["treat_x_post"] = pair["station_id"].isin(set(tr["station_id"])).astype(float) * pair["is_post"]
                res = twfe_clustered_did(pair, "y_weather_norm", ["treat_x_post"])
                if res["ok"]:
                    rows.append(
                        {
                            "scope": scope,
                            "identifying_cities": id_cities,
                            "mechanism": "monitor_type",
                            "stratum": st_type,
                            "zone_group": zg,
                            "control_group": f"outer_4_15km_{st_type}",
                            "n_treated_stations": int(tr["station_id"].nunique()),
                            "n_control_stations": int(ctrl_id["station_id"].nunique()),
                            "n_obs": res["n_obs"],
                            "did_est": res["params"]["treat_x_post"],
                            "se_cluster": res["se"]["treat_x_post"],
                            "p_value": res["pvalues"]["treat_x_post"],
                            "ci_low_95": res["ci_low"]["treat_x_post"],
                            "ci_high_95": res["ci_high"]["treat_x_post"],
                        }
                    )

        # 2. Weekday (Mon-Fri) vs Sunday split (strictly outer_4_15km controls >= 4 km!)
        for day_label, mask_fn in [
            ("weekday_mon_fri", lambda d: d["dow"] < 5),
            ("sunday", lambda d: d["dow"] == 6),
        ]:
            d_sub = sub[mask_fn(sub)]
            ctrl = d_sub[d_sub["zone_group"] == "outer_4_15km"]
            for zg, zg_mask in [
                ("inside", d_sub["signed_dist_km"] < 0.0),
                ("edge_0_2km", (d_sub["signed_dist_km"] >= 0.0) & (d_sub["signed_dist_km"] < 2.0)),
                ("near_edge_0_4km", (d_sub["signed_dist_km"] >= 0.0) & (d_sub["signed_dist_km"] < 4.0)),
            ]:
                tr_raw = d_sub[zg_mask]
                tr, ctrl_id, id_cities = filter_identifying_cities(tr_raw, ctrl)
                if tr["station_id"].nunique() < 2 or ctrl_id["station_id"].nunique() < 2:
                    continue
                pair = pd.concat([tr, ctrl_id], ignore_index=True)
                pair["treat_x_post"] = pair["station_id"].isin(set(tr["station_id"])).astype(float) * pair["is_post"]
                res = twfe_clustered_did(pair, "y_weather_norm", ["treat_x_post"])
                if res["ok"]:
                    rows.append(
                        {
                            "scope": scope,
                            "identifying_cities": id_cities,
                            "mechanism": "day_of_week",
                            "stratum": day_label,
                            "zone_group": zg,
                            "control_group": "outer_4_15km",
                            "n_treated_stations": int(tr["station_id"].nunique()),
                            "n_control_stations": int(ctrl_id["station_id"].nunique()),
                            "n_obs": res["n_obs"],
                            "did_est": res["params"]["treat_x_post"],
                            "se_cluster": res["se"]["treat_x_post"],
                            "p_value": res["pvalues"]["treat_x_post"],
                            "ci_low_95": res["ci_low"]["treat_x_post"],
                            "ci_high_95": res["ci_high"]["treat_x_post"],
                        }
                    )

        # 3. Saturated Triple-Difference: Post x Zone x Weekday (vs Sunday)
        # Uses `ym_city_wk` FE (city x month x is_weekday), which absorbs the `is_weekday` main
        # effect and `post x weekday` citywide seasonality cleanly (fixes C1).
        d_wk_sun = sub[sub["dow"].isin([0, 1, 2, 3, 4, 6])].copy()
        d_wk_sun["is_weekday"] = (d_wk_sun["dow"] < 5).astype(float)
        d_wk_sun["ym_city_wk"] = (
            d_wk_sun["ym_city"] + "_wk" + d_wk_sun["is_weekday"].astype(int).astype(str)
        )
        ctrl = d_wk_sun[d_wk_sun["zone_group"] == "outer_4_15km"]
        for zg, zg_mask in [
            ("inside", d_wk_sun["signed_dist_km"] < 0.0),
            ("edge_0_2km", (d_wk_sun["signed_dist_km"] >= 0.0) & (d_wk_sun["signed_dist_km"] < 2.0)),
            ("near_edge_0_4km", (d_wk_sun["signed_dist_km"] >= 0.0) & (d_wk_sun["signed_dist_km"] < 4.0)),
        ]:
            tr_raw = d_wk_sun[zg_mask]
            tr, ctrl_id, id_cities = filter_identifying_cities(tr_raw, ctrl)
            if tr["station_id"].nunique() < 2 or ctrl_id["station_id"].nunique() < 2:
                continue
            pair = pd.concat([tr, ctrl_id], ignore_index=True)
            is_tr = pair["station_id"].isin(set(tr["station_id"])).astype(float)
            pair["tr_x_post"] = is_tr * pair["is_post"]
            pair["tr_x_wk"] = is_tr * pair["is_weekday"]
            pair["tr_x_post_x_wk"] = is_tr * pair["is_post"] * pair["is_weekday"]
            res = twfe_clustered_did(
                pair,
                "y_weather_norm",
                ["tr_x_post", "tr_x_wk", "tr_x_post_x_wk"],
                time_col="ym_city_wk",
            )
            if res["ok"]:
                rows.append(
                    {
                        "scope": scope,
                        "identifying_cities": id_cities,
                        "mechanism": "day_of_week_ddd",
                        "stratum": "weekday_minus_sunday_saturated",
                        "zone_group": zg,
                        "control_group": "outer_4_15km",
                        "n_treated_stations": int(tr["station_id"].nunique()),
                        "n_control_stations": int(ctrl_id["station_id"].nunique()),
                        "n_obs": res["n_obs"],
                        "did_est": res["params"]["tr_x_post_x_wk"],
                        "se_cluster": res["se"]["tr_x_post_x_wk"],
                        "p_value": res["pvalues"]["tr_x_post_x_wk"],
                        "ci_low_95": res["ci_low"]["tr_x_post_x_wk"],
                        "ci_high_95": res["ci_high"]["tr_x_post_x_wk"],
                    }
                )
    return pd.DataFrame(rows)


def run_event_study(
    daily_df: pd.DataFrame,
    cfg: dict[str, Any],
    min_q: int = -8,
    max_q: int = 6,
    truncate_ams_2025: bool = True,
) -> pd.DataFrame:
    """Quarterly event-study leads & lags with formal pre-trend F-tests & exact df2.

    Fixes adversary Pass 1 C2: properly separates `ring_2_4km` from `outer_4_15km` (>= 4 km),
    asserts disjoint treated/control sets before concat, filters to identifying cities, and
    records `pretrend_df2` directly in `event_study.csv`.
    """
    df = daily_df.copy()
    if truncate_ams_2025:
        df, _ = truncate_amsterdam_pre_zes(df)
    df["date"] = pd.to_datetime(df["date"])
    df["zone_group"] = assign_zone_group(df["signed_dist_km"])

    df["rel_q"] = np.nan
    for city, cinfo in cfg.items():
        if cinfo.get("role") != "primary_empirical":
            continue
        enf = pd.Timestamp(cinfo["lez_effective_date"])
        m = df["city"] == city
        rel_days = (df.loc[m, "date"] - enf).dt.days
        df.loc[m, "rel_q"] = np.floor(rel_days / 90.0)

    df = df.dropna(subset=["rel_q"]).copy()
    df["rel_q"] = df["rel_q"].astype(int).clip(min_q, max_q)
    df["q_city"] = df["city"] + "_q" + df["rel_q"].astype(str)

    rows: list[dict[str, Any]] = []
    scopes = ["pooled"] + [c for c, info in cfg.items() if info.get("role") == "primary_empirical"]

    for scope in scopes:
        sub = df if scope == "pooled" else df[df["city"] == scope]
        ctrl = sub[sub["zone_group"] == "outer_4_15km"]
        if ctrl["station_id"].nunique() < 2:
            continue

        for zg, mask_zg in [
            ("inside", sub["signed_dist_km"] < 0.0),
            ("edge_0_2km", (sub["signed_dist_km"] >= 0.0) & (sub["signed_dist_km"] < 2.0)),
            ("near_edge_0_4km", (sub["signed_dist_km"] >= 0.0) & (sub["signed_dist_km"] < 4.0)),
        ]:
            tr_raw = sub[mask_zg]
            tr, ctrl_id, id_cities = filter_identifying_cities(tr_raw, ctrl)
            if tr["station_id"].nunique() < 2 or ctrl_id["station_id"].nunique() < 2:
                continue
            pair = pd.concat([tr, ctrl_id], ignore_index=True)
            is_tr = pair["station_id"].isin(set(tr["station_id"])).astype(float)

            q_present = sorted(q for q in pair["rel_q"].unique() if q != -1)
            q_cols: list[str] = []
            for q in q_present:
                cname = f"es_q_{q:+d}"
                col_vals = is_tr * (pair["rel_q"] == q).astype(float)
                if col_vals.sum() >= 15:
                    pair[cname] = col_vals
                    q_cols.append(cname)
            if not q_cols:
                continue

            res = twfe_clustered_did(pair, "y_weather_norm", q_cols, time_col="q_city")
            if not res["ok"]:
                continue

            lead_indices = [i for i, c in enumerate(q_cols) if int(c.replace("es_q_", "")) <= -2]
            pre_f, pre_p, pre_df1 = np.nan, np.nan, 0
            mean_pre_est, mean_pre_se, mean_pre_p = np.nan, np.nan, np.nan
            n_tr_u = int(tr["station_id"].nunique())
            n_ct_u = int(ctrl_id["station_id"].nunique())
            df2 = int(res["df_t"])

            if lead_indices:
                b_pre = np.array([res["params"][q_cols[i]] for i in lead_indices])
                V_pre = res["vcov"][np.ix_(lead_indices, lead_indices)]
                pre_df1 = len(lead_indices)
                w_avg = np.ones(pre_df1, dtype=float) / pre_df1
                mean_pre_est = float(w_avg @ b_pre)
                var_avg = float(w_avg @ V_pre @ w_avg)
                if var_avg > 0:
                    mean_pre_se = float(np.sqrt(var_avg))
                    mean_pre_p = float(2.0 * stats.t.sf(abs(mean_pre_est / mean_pre_se), df=df2))
                if n_tr_u >= pre_df1:
                    try:
                        wald = float(b_pre.T @ np.linalg.pinv(V_pre) @ b_pre)
                        pre_f = wald / pre_df1
                        pre_p = float(stats.f.sf(pre_f, pre_df1, df2))
                    except Exception:
                        pass

            small_cluster_warn = bool(n_tr_u < pre_df1)
            pass_flag = (
                bool(np.isfinite(pre_p) and pre_p >= 0.05)
                if not small_cluster_warn
                else bool(np.isfinite(mean_pre_p) and mean_pre_p >= 0.05)
            )
            base_meta = {
                "scope": scope,
                "identifying_cities": id_cities,
                "zone_group": zg,
                "control_group": "outer_4_15km",
                "n_treated_stations": n_tr_u,
                "n_control_stations": n_ct_u,
                "pretrend_f_stat": pre_f,
                "pretrend_df": pre_df1,
                "pretrend_df2": df2,
                "pretrend_p_value": pre_p,
                "pretrend_pass_05": pass_flag,
                "pretrend_small_cluster_rank_warn": small_cluster_warn,
                "mean_pre_lead_est": mean_pre_est,
                "mean_pre_lead_se": mean_pre_se,
                "mean_pre_lead_p": mean_pre_p,
            }
            rows.append(
                {
                    **base_meta,
                    "rel_quarter": -1,
                    "did_est": 0.0,
                    "se_cluster": 0.0,
                    "p_value": np.nan,
                    "ci_low_95": 0.0,
                    "ci_high_95": 0.0,
                }
            )
            for c in q_cols:
                q_val = int(c.replace("es_q_", ""))
                rows.append(
                    {
                        **base_meta,
                        "rel_quarter": q_val,
                        "did_est": res["params"][c],
                        "se_cluster": res["se"][c],
                        "p_value": res["pvalues"][c],
                        "ci_low_95": res["ci_low"][c],
                        "ci_high_95": res["ci_high"][c],
                    }
                )
    return pd.DataFrame(rows).sort_values(["scope", "zone_group", "rel_quarter"]).reset_index(drop=True)


def run_fake_date_placebos(
    panel_path: Path,
    cfg: dict[str, Any],
    exclude_stations: set[str] | None = None,
    pollutant_col: str = "no2_ug_m3",
) -> pd.DataFrame:
    """Re-run identical Stage 1 temporal-block DML + Donut DiD at fake policy dates.

    Addresses adversary Pass 1 M1:
      - Runs pre-enforcement placebos at -1y and -2y relative to enforcement (recording
        exact anticipation-window overlap transparently).
      - Runs strictly pre-announcement -1y placebo (`date < announcement_date`, zero
        anticipation overlap) where >=2 years of pre-announcement data exist (London & Paris).
    """
    panel = apply_audit_cleaning(pd.read_parquet(panel_path), extra_exclude=exclude_stations)
    inv_path = OUTPUT_TABLES_DIR / "station_inventory.csv"
    if inv_path.exists():
        inv_df = pd.read_csv(inv_path)
        elig = (
            set(inv_df.loc[inv_df["balanced_panel_eligible"].astype(bool), "station_id"])
            - set(AUDIT_EXCLUDED_STATIONS)
            - (exclude_stations or set())
        )
        panel = panel[panel["station_id"].isin(elig)].copy()

    specs = [
        ("pre_enforcement", "-1y", 1, "lez_effective_date"),
        ("pre_enforcement", "-2y", 2, "lez_effective_date"),
        ("pre_announcement_strict", "-1y_pre_ann", 1, "lez_announcement_date"),
    ]
    rows: list[dict[str, Any]] = []

    for window_type, offset_label, offset_years, anchor_key in specs:
        daily_placebo_frames: list[pd.DataFrame] = []
        overlap_notes: dict[str, float] = {}
        for city, cinfo in cfg.items():
            if cinfo.get("role") != "primary_empirical":
                continue
            cutoff_date = pd.Timestamp(cinfo.get(anchor_key, cinfo["lez_effective_date"]))
            ann_real = pd.Timestamp(cinfo.get("lez_announcement_date", cinfo["lez_effective_date"]))
            fake_date = cutoff_date - pd.DateOffset(years=offset_years)
            c_df = panel[(panel["city"] == city) & (panel["date"] < cutoff_date)].copy()
            if c_df.empty:
                continue
            # Compute anticipation overlap % of fake post window [fake_date, cutoff_date)
            fake_post_days = max(1, (cutoff_date - fake_date).days)
            ant_overlap_days = max(0, (cutoff_date - max(fake_date, ann_real)).days)
            overlap_notes[city] = round(100.0 * ant_overlap_days / fake_post_days, 1)

            c_df["is_fake_post"] = (c_df["date"] >= fake_date).astype(float)
            for sid, s_df in c_df.groupby("station_id"):
                sv = s_df.dropna(subset=[pollutant_col]).copy()
                if (sv["date"] < fake_date).sum() < 120 or (sv["date"] >= fake_date).sum() < 120:
                    continue
                try:
                    res = estimate_station_dml(
                        sv,
                        y_col=pollutant_col,
                        treatment_cols=["is_fake_post"],
                        weather_cols=DEFAULT_WEATHER_COLS,
                        block_days=30,
                        n_folds=5,
                        embargo_days=5,
                    )
                except Exception:
                    continue
                d = res.daily_series[["date", "y_weather_norm", "is_fake_post"]].copy()
                d["city"] = city
                d["station_id"] = sid
                d["signed_dist_km"] = float(sv["signed_dist_km"].iloc[0])
                d["ym_city"] = city + "_" + d["date"].dt.to_period("M").astype(str)
                daily_placebo_frames.append(d)

        if not daily_placebo_frames:
            continue
        p_all = pd.concat(daily_placebo_frames, ignore_index=True)

        scopes = ["pooled"] + [c for c, info in cfg.items() if info.get("role") == "primary_empirical"]
        for scope in scopes:
            sub = p_all if scope == "pooled" else p_all[p_all["city"] == scope]
            if sub.empty:
                continue
            ctrl = sub[sub["signed_dist_km"] >= 4.0]
            for zg, zg_mask in [
                ("inside", sub["signed_dist_km"] < 0.0),
                ("edge_0_2km", (sub["signed_dist_km"] >= 0.0) & (sub["signed_dist_km"] < 2.0)),
                ("near_edge_0_4km", (sub["signed_dist_km"] >= 0.0) & (sub["signed_dist_km"] < 4.0)),
            ]:
                tr_raw = sub[zg_mask]
                tr, ctrl_id, id_cities = filter_identifying_cities(tr_raw, ctrl)
                if tr["station_id"].nunique() < 2 or ctrl_id["station_id"].nunique() < 2:
                    continue
                pair = pd.concat([tr, ctrl_id], ignore_index=True)
                pair["treat_x_fake_post"] = (
                    pair["station_id"].isin(set(tr["station_id"])).astype(float) * pair["is_fake_post"]
                )
                res = twfe_clustered_did(pair, "y_weather_norm", ["treat_x_fake_post"])
                if res["ok"]:
                    est = res["params"]["treat_x_fake_post"]
                    ci_l = res["ci_low"]["treat_x_fake_post"]
                    ci_h = res["ci_high"]["treat_x_fake_post"]
                    ov_pct = (
                        overlap_notes.get(scope, np.nan)
                        if scope != "pooled"
                        else float(np.mean([overlap_notes[c] for c in id_cities.split(",") if c in overlap_notes]))
                    )
                    rows.append(
                        {
                            "placebo_window_type": window_type,
                            "placebo_offset": offset_label,
                            "scope": scope,
                            "identifying_cities": id_cities,
                            "anticipation_overlap_pct": round(ov_pct, 1),
                            "zone_group": zg,
                            "control_group": "outer_4_15km",
                            "n_treated_stations": int(tr["station_id"].nunique()),
                            "n_control_stations": int(ctrl_id["station_id"].nunique()),
                            "n_obs": res["n_obs"],
                            "did_est": est,
                            "se_cluster": res["se"]["treat_x_fake_post"],
                            "p_value": res["pvalues"]["treat_x_fake_post"],
                            "ci_low_95": ci_l,
                            "ci_high_95": ci_h,
                            "ci_covers_zero": bool(ci_l <= 0.0 <= ci_h),
                        }
                    )
    return pd.DataFrame(rows)


def _plot_donut_sweep(donut_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=180)

    # Panel A: Pooled Ring-by-ring effects (raw vs matched, 3-city vs 4-15km)
    ax = axes[0]
    sub = donut_df[
        (donut_df["scope"] == "pooled")
        & (donut_df["analysis_type"] == "ring_vs_outer_control")
        & (donut_df["spec"].isin(["raw_twfe", "matched_twfe"]))
    ]
    rings = [r for r in RING_ORDER if r in sub["ring_or_buffer"].values]
    x = np.arange(len(rings))
    for offset, spec, label, color in [
        (-0.14, "raw_twfe", "Raw TWFE DiD (3-city vs 4–15 km)", "#2563eb"),
        (0.14, "matched_twfe", "Matched TWFE DiD", "#dc2626"),
    ]:
        s = sub[sub["spec"] == spec].set_index("ring_or_buffer").reindex(rings)
        if s["did_est"].notna().any():
            yerr = np.vstack([s["did_est"] - s["ci_low_95"], s["ci_high_95"] - s["did_est"]])
            ax.errorbar(x + offset, s["did_est"], yerr=yerr, fmt="o", capsize=4, label=label, color=color, linewidth=1.8)
    ax.axhline(0.0, color="#374151", linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(rings, rotation=22, ha="right")
    ax.set_ylabel("Weather-Adjusted NO2 DiD (µg/m³)")
    ax.set_title("A. Pooled 3-City Donut-Ring Profile (95% t-CIs)")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(True, linestyle=":", alpha=0.4)

    # Panel B: Constant-sample Donut Buffer Bias Audit (3-city 0->4 km & 2-city LP 0->8 km)
    ax = axes[1]
    bufs = ["exclude_0_0km", "exclude_0_1km", "exclude_0_2km", "exclude_0_4km", "exclude_0_8km"]
    xb = np.arange(len(bufs))
    for offset, scope_k, label, color in [
        (-0.12, "pooled", "3-City Matched (0–4 km constant N=68)", "#2563eb"),
        (0.12, "pooled_2city_lp", "2-City London+Paris Matched (0–8 km constant N=61)", "#dc2626"),
    ]:
        sub_b = donut_df[
            (donut_df["scope"] == scope_k)
            & (donut_df["analysis_type"] == "donut_buffer_bias_audit")
            & (donut_df["spec"] == "matched_twfe")
        ].set_index("ring_or_buffer").reindex(bufs)
        if scope_k == "pooled":
            sub_b.loc["exclude_0_8km", :] = np.nan  # keep 3-city line strictly constant-sample
        valid = sub_b["did_est"].notna()
        if valid.any():
            yerr = np.vstack([sub_b.loc[valid, "did_est"] - sub_b.loc[valid, "ci_low_95"], sub_b.loc[valid, "ci_high_95"] - sub_b.loc[valid, "did_est"]])
            ax.errorbar(xb[valid] + offset, sub_b.loc[valid, "did_est"], yerr=yerr, fmt="s-", capsize=4, label=label, color=color, linewidth=1.8)
    ax.axhline(0.0, color="#374151", linestyle="--", linewidth=1.0)
    ax.set_xticks(xb)
    ax.set_xticklabels([b.replace("exclude_", "Excl. ") for b in bufs], rotation=18, ha="right")
    ax.set_ylabel("Estimated Inside-LEZ NO2 Effect (µg/m³)")
    ax.set_title("B. Constant-Sample Donut Bias Audit (Matched TWFE)")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(True, linestyle=":", alpha=0.4)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_event_study(es_df: pd.DataFrame, out_path: Path) -> None:
    scopes = [s for s in ["pooled", "london", "paris", "amsterdam"] if s in es_df["scope"].unique()]
    if not scopes:
        return
    fig, axes = plt.subplots(len(scopes), 2, figsize=(13, 3.6 * len(scopes)), dpi=180, sharex=True)
    if len(scopes) == 1:
        axes = np.array([axes])

    for r_i, scope in enumerate(scopes):
        for c_i, zg in enumerate(["inside", "near_edge_0_4km"]):
            ax = axes[r_i, c_i]
            sub = es_df[(es_df["scope"] == scope) & (es_df["zone_group"] == zg)].sort_values("rel_quarter")
            if sub.empty:
                ax.set_title(f"{scope.title()} — {zg} (insufficient stations)")
                continue
            yerr = np.vstack([sub["did_est"] - sub["ci_low_95"], sub["ci_high_95"] - sub["did_est"]])
            ax.errorbar(
                sub["rel_quarter"],
                sub["did_est"],
                yerr=yerr,
                fmt="o-",
                capsize=3,
                color="#1d4ed8" if zg == "inside" else "#d97706",
                linewidth=1.6,
            )
            ax.axhline(0.0, color="#374151", linestyle="--", linewidth=1.0)
            ax.axvline(-0.5, color="#dc2626", linestyle=":", linewidth=1.3)
            p_pre = sub["pretrend_p_value"].iloc[0]
            p_avg = sub["mean_pre_lead_p"].iloc[0] if "mean_pre_lead_p" in sub.columns else np.nan
            n_tr = int(sub["n_treated_stations"].iloc[0])
            n_ct = int(sub["n_control_stations"].iloc[0])
            if np.isfinite(p_pre):
                p_txt = f"F p={p_pre:.3f} (N={n_tr}/{n_ct})"
            elif np.isfinite(p_avg):
                p_txt = f"1-df Pre-lead p={p_avg:.3f} (N={n_tr}/{n_ct})"
            else:
                p_txt = f"N={n_tr}/{n_ct}"
            ax.set_title(f"{scope.title()} — {zg} ({p_txt})", fontsize=10)
            ax.set_ylabel("NO2 DiD (µg/m³)")
            ax.grid(True, linestyle=":", alpha=0.35)
            if r_i == len(scopes) - 1:
                ax.set_xlabel("Quarters Relative to Enforcement (ref = q-1)")

    fig.suptitle("Quarterly Weather-Normalized Event Studies vs Outer 4–15 km Controls (95% t-CIs)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_mechanisms_placebos(mech_df: pd.DataFrame, plac_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), dpi=180)

    ax = axes[0]
    m_sub = mech_df[
        (mech_df["scope"] == "pooled")
        & (mech_df["zone_group"].isin(["inside", "near_edge_0_4km"]))
        & (mech_df["mechanism"].isin(["monitor_type", "day_of_week", "day_of_week_ddd"]))
    ]
    if not m_sub.empty:
        labels = [f"{r['zone_group']} | {r['stratum']}" for _, r in m_sub.iterrows()]
        y_pos = np.arange(len(labels))
        colors = ["#1d4ed8" if z == "inside" else "#d97706" for z in m_sub["zone_group"]]
        xerr = np.vstack([m_sub["did_est"] - m_sub["ci_low_95"], m_sub["ci_high_95"] - m_sub["did_est"]])
        ax.errorbar(m_sub["did_est"], y_pos, xerr=xerr, fmt="o", capsize=4, ecolor="#4b5563", color="#111827")
        for yp, est, col in zip(y_pos, m_sub["did_est"], colors):
            ax.scatter([est], [yp], color=col, s=55, zorder=5)
        ax.axvline(0.0, color="#374151", linestyle="--", linewidth=1.0)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.set_xlabel("Weather-Adjusted NO2 DiD / DDD (µg/m³, 95% t-CI)")
        ax.set_title("A. Pooled Mechanisms vs Outer 4–15 km Controls")
        ax.grid(True, linestyle=":", alpha=0.4)

    ax = axes[1]
    p_sub = plac_df[(plac_df["scope"] == "pooled") & (plac_df["zone_group"].isin(["inside", "near_edge_0_4km"]))] if not plac_df.empty else pd.DataFrame()
    if not p_sub.empty:
        labels = [f"{r['placebo_offset']} | {r['zone_group']}" for _, r in p_sub.iterrows()]
        y_pos = np.arange(len(labels))
        xerr = np.vstack([p_sub["did_est"] - p_sub["ci_low_95"], p_sub["ci_high_95"] - p_sub["did_est"]])
        ax.errorbar(p_sub["did_est"], y_pos, xerr=xerr, fmt="s", capsize=4, color="#059669")
        ax.axvline(0.0, color="#374151", linestyle="--", linewidth=1.0)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.set_xlabel("Placebo Weather-Adjusted NO2 DiD (µg/m³, 95% t-CI)")
        ax.set_title("B. Fake Policy-Date Placebos (Pre-Enf & Strict Pre-Ann)")
        ax.grid(True, linestyle=":", alpha=0.4)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_london_attrition_sensitivity(
    daily_df: pd.DataFrame,
    station_df: pd.DataFrame,
    cfg: dict[str, Any],
    censor_cutoff: str = "2024-07-01",
) -> pd.DataFrame:
    """Re-run London inside-ULEZ Donut sweep, anticipation split & pre-trend check dropping
    the 9 monitors that right-censor in Apr-Jun 2024 (`max(date) < censor_cutoff`)."""
    lon_daily = daily_df[daily_df["city"] == "london"].copy()
    lon_daily["date"] = pd.to_datetime(lon_daily["date"])
    lon_meta = station_df[station_df["city"] == "london"].copy()

    max_dates = lon_daily.groupby("station_id")["date"].max()
    censored_ids = sorted(max_dates[max_dates < pd.Timestamp(censor_cutoff)].index.tolist())
    keep_ids = set(lon_meta["station_id"]) - set(censored_ids)

    lon_daily_full = lon_daily
    lon_daily_no_attr = lon_daily[lon_daily["station_id"].isin(keep_ids)].copy()
    lon_meta_no_attr = lon_meta[lon_meta["station_id"].isin(keep_ids)].copy()

    lon_cfg = {"london": cfg["london"]}
    out_rows: list[dict[str, Any]] = []

    for sample_label, d_sub, m_sub in [
        ("full_london_51", lon_daily_full, lon_meta),
        ("no_right_censored_42", lon_daily_no_attr, lon_meta_no_attr),
    ]:
        dn = run_donut_sweep(d_sub, m_sub, lon_cfg)
        dn_lon = dn[
            (dn["scope"] == "london") & (dn["analysis_type"] == "donut_buffer_bias_audit")
        ].copy()
        for _, r in dn_lon.iterrows():
            out_rows.append(
                {
                    "sample": sample_label,
                    "dropped_n": 0 if sample_label == "full_london_51" else len(censored_ids),
                    "dropped_stations": "" if sample_label == "full_london_51" else ",".join(censored_ids),
                    "analysis": "donut_buffer_bias_audit",
                    "ring_or_buffer": r["ring_or_buffer"],
                    "control_def": r["control_def"],
                    "spec": r["spec"],
                    "n_treated_stations": int(r["n_treated_stations"]),
                    "n_control_stations": int(r["n_control_stations"]),
                    "n_obs": int(r["n_obs"]),
                    "did_est": float(r["did_est"]),
                    "se_cluster": float(r["se_cluster"]),
                    "p_value": float(r["p_value"]),
                    "ci_low_95": float(r["ci_low_95"]),
                    "ci_high_95": float(r["ci_high_95"]),
                    "pretrend_f_stat": np.nan,
                    "pretrend_df1": np.nan,
                    "pretrend_df2": np.nan,
                    "pretrend_p_value": np.nan,
                }
            )

        ant = run_anticipation_split(d_sub, m_sub, lon_cfg)
        ant_in = ant[(ant["scope"] == "london") & (ant["zone_group"] == "inside")]
        for _, r in ant_in.iterrows():
            out_rows.append(
                {
                    "sample": sample_label,
                    "dropped_n": 0 if sample_label == "full_london_51" else len(censored_ids),
                    "dropped_stations": "" if sample_label == "full_london_51" else ",".join(censored_ids),
                    "analysis": f"anticipation_split_{r['period']}",
                    "ring_or_buffer": "inside",
                    "control_def": r["control_group"],
                    "spec": "raw_twfe",
                    "n_treated_stations": int(r["n_treated_stations"]),
                    "n_control_stations": int(r["n_control_stations"]),
                    "n_obs": int(r["n_obs"]),
                    "did_est": float(r["did_est"]),
                    "se_cluster": float(r["se_cluster"]),
                    "p_value": float(r["p_value"]),
                    "ci_low_95": float(r["ci_low_95"]),
                    "ci_high_95": float(r["ci_high_95"]),
                    "pretrend_f_stat": np.nan,
                    "pretrend_df1": np.nan,
                    "pretrend_df2": np.nan,
                    "pretrend_p_value": np.nan,
                }
            )

        es = run_event_study(d_sub, lon_cfg)
        es_in = es[(es["scope"] == "london") & (es["zone_group"] == "inside")]
        if not es_in.empty:
            r0 = es_in.iloc[0]
            out_rows.append(
                {
                    "sample": sample_label,
                    "dropped_n": 0 if sample_label == "full_london_51" else len(censored_ids),
                    "dropped_stations": "" if sample_label == "full_london_51" else ",".join(censored_ids),
                    "analysis": "event_study_pretrend_f",
                    "ring_or_buffer": "inside",
                    "control_def": "outer_4_15km",
                    "spec": "twfe_quarterly_leads",
                    "n_treated_stations": int(r0["n_treated_stations"]),
                    "n_control_stations": int(r0["n_control_stations"]),
                    "n_obs": int(d_sub[d_sub["signed_dist_km"].lt(0.0) | d_sub["signed_dist_km"].ge(4.0)].shape[0]),
                    "did_est": float(r0["mean_pre_lead_est"]),
                    "se_cluster": float(r0["mean_pre_lead_se"]),
                    "p_value": float(r0["mean_pre_lead_p"]),
                    "ci_low_95": np.nan,
                    "ci_high_95": np.nan,
                    "pretrend_f_stat": float(r0["pretrend_f_stat"]),
                    "pretrend_df1": int(r0["pretrend_df"]),
                    "pretrend_df2": int(r0["pretrend_df2"]),
                    "pretrend_p_value": float(r0["pretrend_p_value"]),
                }
            )

    return pd.DataFrame(out_rows)


def build_donut_mde_summary(
    donut_df: pd.DataFrame,
    station_df: pd.DataFrame,
) -> pd.DataFrame:
    """Export formal 80%-power two-sided MDEs & monitor siting-gap diagnostics for every 0-2 / 0-4 km null."""
    ext_rings = {"edge_0_1km", "edge_1_2km", "edge_0_2km", "ring_2_4km", "near_edge_0_4km"}
    sub = donut_df[
        donut_df["ring_or_buffer"].isin(ext_rings)
        & donut_df["spec"].isin(["raw_twfe", "matched_twfe"])
    ].copy()
    if sub.empty:
        return pd.DataFrame()

    siting_path = OUTPUT_TABLES_DIR / "stage2_bdi_siting_gap.csv"
    siting_df = pd.read_csv(siting_path) if siting_path.exists() else pd.DataFrame()

    st = station_df.copy()
    st["ring"] = st["signed_dist_km"].apply(assign_donut_ring)
    st["is_traffic"] = st["station_type"].astype(str).str.lower().apply(
        lambda s: any(k in s for k in ("traffic", "road", "kerb"))
    )

    out_rows: list[dict[str, Any]] = []
    for _, r in sub.iterrows():
        cities = [c.strip() for c in str(r["identifying_cities"]).split(",") if c.strip()]
        ring_k = str(r["ring_or_buffer"])
        st_c = st[st["city"].isin(cities)]
        if ring_k == "edge_0_1km":
            tr_st = st_c[(st_c["signed_dist_km"] >= 0.0) & (st_c["signed_dist_km"] < 1.0)]
        elif ring_k == "edge_1_2km":
            tr_st = st_c[(st_c["signed_dist_km"] >= 1.0) & (st_c["signed_dist_km"] < 2.0)]
        elif ring_k == "edge_0_2km":
            tr_st = st_c[(st_c["signed_dist_km"] >= 0.0) & (st_c["signed_dist_km"] < 2.0)]
        elif ring_k == "ring_2_4km":
            tr_st = st_c[(st_c["signed_dist_km"] >= 2.0) & (st_c["signed_dist_km"] < 4.0)]
        else:
            tr_st = st_c[(st_c["signed_dist_km"] >= 0.0) & (st_c["signed_dist_km"] < 4.0)]

        n_tr_traf = int(tr_st["is_traffic"].sum())
        n_tr_bg = int(len(tr_st) - n_tr_traf)
        min_d = float(tr_st["signed_dist_km"].min()) if not tr_st.empty else np.nan
        med_d = float(tr_st["signed_dist_km"].median()) if not tr_st.empty else np.nan
        max_d = float(tr_st["signed_dist_km"].max()) if not tr_st.empty else np.nan

        max_bdi_pct = np.nan
        n_top_dec = 0
        if not siting_df.empty and not tr_st.empty:
            ss = siting_df[siting_df["station_id"].isin(set(tr_st["station_id"]))]
            if not ss.empty:
                max_bdi_pct = float(ss["bdi_pct_rank_in_city_perim_0_5km"].max())
                n_top_dec = int(ss["in_top_decile_bdi_chokepoint"].sum())

        out_rows.append(
            {
                "scope": r["scope"],
                "identifying_cities": r["identifying_cities"],
                "ring_or_buffer": ring_k,
                "control_def": r["control_def"],
                "spec": r["spec"],
                "n_treated_stations": int(r["n_treated_stations"]),
                "n_control_stations": int(r["n_control_stations"]),
                "df_t": int(r["df_t"]),
                "df_two_sample": int(r["df_two_sample"]) if pd.notna(r.get("df_two_sample")) else int(r["n_treated_stations"] + r["n_control_stations"] - 2),
                "df_welch": round_half_up(float(r["df_welch"]), 2) if pd.notna(r.get("df_welch")) else np.nan,
                "df_imbalance_hom": round_half_up(float(r["df_imbalance_hom"]), 2) if pd.notna(r.get("df_imbalance_hom")) else np.nan,
                "df_mde_effective": round_half_up(float(r["df_mde_effective"]), 2) if pd.notna(r.get("df_mde_effective")) else np.nan,
                "df_min_group": int(r["df_min_group"]) if pd.notna(r.get("df_min_group")) else max(1, min(int(r["n_treated_stations"]), int(r["n_control_stations"])) - 1),
                "pre_treated_mean": round_half_up(float(r["pre_treated_mean"]), 3) if pd.notna(r["pre_treated_mean"]) else np.nan,
                "did_est": round_half_up(float(r["did_est"]), 4),
                "se_cluster": round_half_up(float(r["se_cluster"]), 4),
                "p_value": round_half_up(float(r["p_value"]), 4),
                "ci_low_95": round_half_up(float(r["ci_low_95"]), 4),
                "ci_high_95": round_half_up(float(r["ci_high_95"]), 4),
                "mde_80_ug_m3": round_half_up(float(r["mde_80_ug_m3"]), 3) if pd.notna(r["mde_80_ug_m3"]) else np.nan,
                "mde_80_pct_of_pre_mean": round_half_up(float(r["mde_80_pct_of_pre_mean"]), 2) if pd.notna(r["mde_80_pct_of_pre_mean"]) else np.nan,
                "mde_80_two_sample_ug_m3": round_half_up(float(r["mde_80_two_sample_ug_m3"]), 3) if pd.notna(r.get("mde_80_two_sample_ug_m3")) else np.nan,
                "mde_80_min_group_ug_m3": round_half_up(float(r["mde_80_min_group_ug_m3"]), 3) if pd.notna(r.get("mde_80_min_group_ug_m3")) else np.nan,
                "mde_80_min_group_pct_of_pre_mean": round_half_up(float(r["mde_80_min_group_pct_of_pre_mean"]), 2) if pd.notna(r.get("mde_80_min_group_pct_of_pre_mean")) else np.nan,
                "n_traffic_treated": n_tr_traf,
                "n_background_or_ind_treated": n_tr_bg,
                "min_dist_km": round_half_up(min_d, 4) if np.isfinite(min_d) else np.nan,
                "median_dist_km": round_half_up(med_d, 4) if np.isfinite(med_d) else np.nan,
                "max_dist_km": round_half_up(max_d, 4) if np.isfinite(max_d) else np.nan,
                "max_bdi_pct_rank_in_perim": round_half_up(max_bdi_pct, 1) if np.isfinite(max_bdi_pct) else np.nan,
                "n_monitors_in_top_decile_bdi": n_top_dec,
                "siting_gap_disclosure": (
                    f"{n_tr_traf}/{len(tr_st)} traffic monitors; {n_top_dec}/{len(tr_st)} in top-decile BDI "
                    f"(max BDI pct={max_bdi_pct:.1f}); dist {min_d:.3f}-{max_d:.3f} km"
                    if (not tr_st.empty and np.isfinite(max_bdi_pct))
                    else f"{n_tr_traf}/{len(tr_st)} traffic monitors; dist {min_d:.3f}-{max_d:.3f} km"
                ),
            }
        )
    return pd.DataFrame(out_rows)


def build_sample_flow_and_audit_disclosures(
    station_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    n_ams_2025_excluded: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Export unified sample-flow reconciliation (N=134/131, 110/101/95, 91, N_co) & station audit disclosures."""
    inv_path = OUTPUT_TABLES_DIR / "station_inventory.csv"
    mw_path = OUTPUT_TABLES_DIR / "london_multiwave_stations.csv"
    mp_path = DATA_PROCESSED_DIR / "multipollutant_panel.parquet"
    donor_inv_path = OUTPUT_TABLES_DIR / "donor_city_inventory.csv"
    donor_eu_path = OUTPUT_TABLES_DIR / "sdid_donor_inventory_eu.csv"
    sdid_path = OUTPUT_TABLES_DIR / "sdid_cross_city_results.csv"
    siting_path = OUTPUT_TABLES_DIR / "stage2_bdi_siting_gap.csv"

    inv_df = pd.read_csv(inv_path) if inv_path.exists() else pd.DataFrame()
    mw_df = pd.read_csv(mw_path) if mw_path.exists() else pd.DataFrame()
    mp_df = pd.read_parquet(mp_path, columns=["city", "station_id"]) if mp_path.exists() else pd.DataFrame()
    donor_inv = pd.read_csv(donor_inv_path) if donor_inv_path.exists() else pd.DataFrame()
    donor_eu = pd.read_csv(donor_eu_path) if donor_eu_path.exists() else pd.DataFrame()
    sdid_df = pd.read_csv(sdid_path) if sdid_path.exists() else pd.DataFrame()
    siting_df = pd.read_csv(siting_path) if siting_path.exists() else pd.DataFrame()

    flow_rows: list[dict[str, Any]] = []

    # 1. Primary 3-city NO2 Donut/Stage 1 panel flow (N = 110 -> 101 -> 95)
    if not inv_df.empty:
        c_all = inv_df.groupby("city").size().to_dict()
        bal_df = inv_df[inv_df["balanced_panel_eligible"].astype(bool)]
        c_bal = bal_df.groupby("city").size().to_dict()
        unbal_ids = sorted(inv_df.loc[~inv_df["balanced_panel_eligible"].astype(bool), "station_id"])
        flow_rows.append(
            {
                "stage_order": 1,
                "panel_family": "primary_3city_no2",
                "stage_label": "raw_ingested_within_15km",
                "n_total": int(len(inv_df)),
                "n_london": int(c_all.get("london", 0)),
                "n_paris": int(c_all.get("paris", 0)),
                "n_amsterdam": int(c_all.get("amsterdam", 0)),
                "n_donors": np.nan,
                "delta_dropped": 0,
                "reconciliation_note": "All regulatory NO2 stations within <=15 km of London/Paris/Amsterdam LEZ polygons.",
            }
        )
        flow_rows.append(
            {
                "stage_order": 2,
                "panel_family": "primary_3city_no2",
                "stage_label": "balanced_panel_eligible",
                "n_total": int(len(bal_df)),
                "n_london": int(c_bal.get("london", 0)),
                "n_paris": int(c_bal.get("paris", 0)),
                "n_amsterdam": int(c_bal.get("amsterdam", 0)),
                "n_donors": np.nan,
                "delta_dropped": -int(len(unbal_ids)),
                "reconciliation_note": f"Requires >=180 pre-ann & >=120 post-enf days; dropped {len(unbal_ids)} unbalanced: {', '.join(unbal_ids)}.",
            }
        )

    c_s1 = station_df.groupby("city").size().to_dict()
    flow_rows.append(
        {
            "stage_order": 3,
            "panel_family": "primary_3city_no2",
            "stage_label": "audited_stage1_donut_panel_N95",
            "n_total": int(len(station_df)),
            "n_london": int(c_s1.get("london", 0)),
            "n_paris": int(c_s1.get("paris", 0)),
            "n_amsterdam": int(c_s1.get("amsterdam", 0)),
            "n_donors": np.nan,
            "delta_dropped": -len(AUDIT_EXCLUDED_STATIONS),
            "reconciliation_note": (
                f"Drops 6 AUDIT_EXCLUDED_STATIONS ({', '.join(sorted(AUDIT_EXCLUDED_STATIONS))}) "
                "for severe policy-spanning outages or site relocation."
            ),
        }
    )

    # 2. Multi-pollutant 3-city panel (N = 91)
    if not mp_df.empty:
        mp_u = mp_df.drop_duplicates("station_id")
        c_mp = mp_u.groupby("city").size().to_dict()
        missing_mp = sorted(set(station_df["station_id"]) - set(mp_u["station_id"]))
        flow_rows.append(
            {
                "stage_order": 4,
                "panel_family": "multipollutant_3city",
                "stage_label": "multipollutant_panel_N91",
                "n_total": int(len(mp_u)),
                "n_london": int(c_mp.get("london", 0)),
                "n_paris": int(c_mp.get("paris", 0)),
                "n_amsterdam": int(c_mp.get("amsterdam", 0)),
                "n_donors": np.nan,
                "delta_dropped": -len(missing_mp),
                "reconciliation_note": (
                    f"Subset of N=95 with ratified multi-pollutant NO2/NOx/NO/PM feed; omits {len(missing_mp)} "
                    f"outer Amsterdam RIVM Noord-Holland/Zaanstad stations ({', '.join(missing_mp)})."
                ),
            }
        )

    # 3. London 2018-2025 extended multi-wave panel (N = 134 raw -> 131 audit-excluded)
    if not mw_df.empty:
        n_mw = int(len(mw_df))
        lon_excl = sorted(s for s in AUDIT_EXCLUDED_STATIONS if s.startswith("london_"))
        has_excl = any(s in set(mw_df["station_id"]) for s in lon_excl)
        n_mw_raw = n_mw if has_excl else n_mw + len(lon_excl)
        n_mw_clean = n_mw - len(lon_excl) if has_excl else n_mw
        flow_rows.append(
            {
                "stage_order": 5,
                "panel_family": "london_multiwave_2018_2025",
                "stage_label": "london_laqn_2018_2025_pre_audit_N134",
                "n_total": n_mw_raw,
                "n_london": n_mw_raw,
                "n_paris": 0,
                "n_amsterdam": 0,
                "n_donors": np.nan,
                "delta_dropped": 0,
                "reconciliation_note": (
                    "Extended 2018-2025 London LAQN multi-pollutant universe (includes Wave 1/2 historical "
                    "sites decommissioned before 2023 and PM-only FDMS/FIDAS co-located instruments)."
                ),
            }
        )
        flow_rows.append(
            {
                "stage_order": 6,
                "panel_family": "london_multiwave_2018_2025",
                "stage_label": "london_laqn_2018_2025_audited_N131",
                "n_total": n_mw_clean,
                "n_london": n_mw_clean,
                "n_paris": 0,
                "n_amsterdam": 0,
                "n_donors": np.nan,
                "delta_dropped": -len(lon_excl),
                "reconciliation_note": (
                    f"Consistent exclusion of {len(lon_excl)} London AUDIT_EXCLUDED_STATIONS "
                    f"({', '.join(lon_excl)}); Wave 1 pre-dropout sensitivity exported separately."
                ),
            }
        )

    # 4. Cross-city SDID donor pool reconciliation (N_co: national audited + purified pan-EU)
    ord_i = 7
    if not donor_inv.empty:
        by_ctry = donor_inv.groupby("country").size().to_dict()
        n_purified_nat = (
            int(donor_inv["in_purified_urban_pool"].astype(bool).sum())
            if "in_purified_urban_pool" in donor_inv.columns
            else int(len(donor_inv))
        )
        flow_rows.append(
            {
                "stage_order": ord_i,
                "panel_family": "sdid_donor_cities",
                "stage_label": "donor_city_inventory_national_audited",
                "n_total": int(len(donor_inv)),
                "n_london": int(by_ctry.get("GB", 0)),
                "n_paris": int(by_ctry.get("FR", 0)),
                "n_amsterdam": int(by_ctry.get("NL", 0)),
                "n_donors": int(len(donor_inv)),
                "delta_dropped": 0,
                "reconciliation_note": (
                    f"Audited national donor inventory (country breakdown: {by_ctry}; "
                    f"purified urban non-LEZ national subset={n_purified_nat} after removing 5 NL rural towers, "
                    "nl_maassluis industrial, and nl_veldhoven Eindhoven-suburb)."
                ),
            }
        )
        ord_i += 1
    if not donor_eu.empty:
        by_scope = donor_eu.groupby("pool_scope").size().to_dict() if "pool_scope" in donor_eu.columns else {}
        by_ctry_eu = donor_eu.groupby("country").size().to_dict()
        flow_rows.append(
            {
                "stage_order": ord_i,
                "panel_family": "sdid_donor_cities",
                "stage_label": "donor_city_inventory_pan_eu_purified",
                "n_total": int(len(donor_eu)),
                "n_london": int(by_ctry_eu.get("GB", 0)),
                "n_paris": int(by_ctry_eu.get("FR", 0)),
                "n_amsterdam": int(by_ctry_eu.get("NL", 0)),
                "n_donors": int(len(donor_eu)),
                "delta_dropped": 0,
                "reconciliation_note": (
                    f"Purified pan-European + national urban non-LEZ donor pool in sdid_donor_inventory_eu.csv "
                    f"(N={len(donor_eu)} urban cities across {donor_eu['country'].nunique()} countries; "
                    f"pool_scope={by_scope}; 0 rural/industrial; yields active N_co=31-42 on primary EU NO2 runs)."
                ),
            }
        )
        ord_i += 1
    if not sdid_df.empty and {"experiment", "pollutant", "site_class", "n_donors"}.issubset(sdid_df.columns):
        for _, sr in sdid_df.iterrows():
            pool_lbl = f"|{sr['donor_pool']}" if "donor_pool" in sdid_df.columns and pd.notna(sr["donor_pool"]) else ""
            flow_rows.append(
                {
                    "stage_order": ord_i,
                    "panel_family": "sdid_active_donors_by_experiment",
                    "stage_label": f"{sr['experiment']}|{sr['pollutant']}|{sr['site_class']}{pool_lbl}",
                    "n_total": np.nan,
                    "n_london": np.nan,
                    "n_paris": np.nan,
                    "n_amsterdam": np.nan,
                    "n_donors": int(sr["n_donors"]),
                    "delta_dropped": np.nan,
                    "reconciliation_note": f"Window {sr.get('window', '')}: T_pre={sr.get('t_pre_months', '')}, T_post={sr.get('t_post_months', '')}.",
                }
            )
            ord_i += 1

    flow_df = pd.DataFrame(flow_rows)

    # Explicit station-level audit disclosures (LW4 anomaly, border distances KT4/NL49007/ST6,
    # exterior 0-4 km siting gap, Amsterdam 2025 ZES overlap, and 6 AUDIT_EXCLUDED_STATIONS)
    audit_rows: list[dict[str, Any]] = []

    # A. london_LW4 micro-site anomaly
    lw4 = station_df[station_df["station_id"] == "london_LW4"]
    if not lw4.empty:
        r = lw4.iloc[0]
        audit_rows.append(
            {
                "disclosure_category": "micro_site_anomaly",
                "city": "london",
                "station_id": "london_LW4",
                "station_name": str(r["station_name"]),
                "station_type": str(r["station_type"]),
                "signed_dist_km": round(float(r["signed_dist_km"]), 4),
                "signed_dist_m": round(float(r["signed_dist_km"]) * 1000.0, 1),
                "tau_post_dml": round(float(r["tau_post_dml"]), 4),
                "r2_weather_oof": round(float(r["r2_weather_oof"]), 4),
                "bdi_pct_rank_in_perim": np.nan,
                "audit_finding": (
                    f"Micro-site construction/re-routing outlier inside ULEZ: tau_post_dml={float(r['tau_post_dml']):+.2f} ug/m3, "
                    f"anticipation={float(r['tau_anticipation_dml']):+.2f} ug/m3, lowest London weather R^2={float(r['r2_weather_oof']):.3f}. "
                    "Retained in primary N=95 to avoid post-hoc cherry-picking; disclosed transparently."
                ),
            }
        )

    # B. Border-straddling monitors (KT4 -3.9 m, NL49007 +8.2 m, ST6 +14.8 m)
    for b_sid, b_note in [
        ("london_KT4", "Strictly inside 2023 Outer ULEZ polygon by 3.9 m (Tolworth Broadway, A240/A3 junction); boundary-straddling."),
        ("amsterdam_NL49007", "Strictly outside A10 ring polygon by 8.2 m (Einsteinweg A10 West carriageway); treated as edge_0_1km."),
        ("london_ST6", "Strictly outside 2023 Outer ULEZ polygon by 14.8 m (Worcester Park); sole balanced London 0-2 km exterior monitor."),
    ]:
        bm = station_df[station_df["station_id"] == b_sid]
        if not bm.empty:
            r = bm.iloc[0]
            bdi_pct = np.nan
            if not siting_df.empty and b_sid in set(siting_df["station_id"]):
                bdi_pct = float(siting_df.loc[siting_df["station_id"] == b_sid, "bdi_pct_rank_in_city_perim_0_5km"].iloc[0])
            audit_rows.append(
                {
                    "disclosure_category": "border_straddling_monitor",
                    "city": str(r["city"]),
                    "station_id": b_sid,
                    "station_name": str(r["station_name"]),
                    "station_type": str(r["station_type"]),
                    "signed_dist_km": round(float(r["signed_dist_km"]), 4),
                    "signed_dist_m": round(float(r["signed_dist_km"]) * 1000.0, 1),
                    "tau_post_dml": round(float(r["tau_post_dml"]), 4),
                    "r2_weather_oof": round(float(r["r2_weather_oof"]), 4),
                    "bdi_pct_rank_in_perim": round(bdi_pct, 1) if np.isfinite(bdi_pct) else np.nan,
                    "audit_finding": b_note,
                }
            )

    # C. All 10 exterior 0-4 km monitors (documenting 7/10 background/industrial and 0 in top-decile BDI)
    ext_0_4 = station_df[(station_df["signed_dist_km"] >= 0.0) & (station_df["signed_dist_km"] < 4.0)].sort_values(
        ["city", "signed_dist_km"]
    )
    for _, r in ext_0_4.iterrows():
        sid = str(r["station_id"])
        bdi_pct = np.nan
        if not siting_df.empty and sid in set(siting_df["station_id"]):
            bdi_pct = float(siting_df.loc[siting_df["station_id"] == sid, "bdi_pct_rank_in_city_perim_0_5km"].iloc[0])
        audit_rows.append(
            {
                "disclosure_category": "exterior_0_4km_siting_gap",
                "city": str(r["city"]),
                "station_id": sid,
                "station_name": str(r["station_name"]),
                "station_type": str(r["station_type"]),
                "signed_dist_km": round(float(r["signed_dist_km"]), 4),
                "signed_dist_m": round(float(r["signed_dist_km"]) * 1000.0, 1),
                "tau_post_dml": round(float(r["tau_post_dml"]), 4),
                "r2_weather_oof": round(float(r["r2_weather_oof"]), 4),
                "bdi_pct_rank_in_perim": round(bdi_pct, 1) if np.isfinite(bdi_pct) else np.nan,
                "audit_finding": (
                    f"Exterior 0-4 km monitor ({r['station_type']}); within-city perimeter BDI rank = "
                    f"{bdi_pct:.1f}th pct ("
                    + (
                        "top-decile BDI cell, non-traffic background site 2.5-3.7 km from ring)."
                        if bdi_pct >= 90.0
                        else "not in top-decile chokepoint)."
                    )
                    if np.isfinite(bdi_pct)
                    else f"Exterior 0-4 km monitor ({r['station_type']})."
                ),
            }
        )

    # D. Amsterdam 2025 ZES window overlap audit in daily_df (must be 0 after truncation at 2024-12-31)
    ams_d = daily_df[daily_df["city"] == "amsterdam"].copy()
    if not ams_d.empty:
        ams_d["date"] = pd.to_datetime(ams_d["date"])
        n_ams_2025_rows = int((ams_d["date"] >= pd.Timestamp("2025-01-01")).sum())
        max_ams_dt = str(ams_d["date"].max().date())
        if n_ams_2025_rows == 0:
            trunc_detail = (
                f"{n_ams_2025_excluded:,} post-2024 station-days dropped downstream"
                if n_ams_2025_excluded > 0
                else "upstream Stage 1 parquet already truncated strictly <= 2024-12-31"
            )
            zes_msg = (
                f"RESOLVED: Amsterdam Donut DiD, anticipation split, mechanisms, and event study are truncated "
                f"strictly at {max_ams_dt} (0 overlapping 2025 station-days retained; {trunc_detail}; "
                "excludes Amsterdam's Jan 1, 2025 ZES + Euro 5+ diesel-car ban from the 2022 Euro 6 LEZ evaluation, "
                "matching cross-city SDID)."
            )
        else:
            zes_msg = (
                f"WARNING: {n_ams_2025_rows:,} Amsterdam 2025 station-days remain (max_date={max_ams_dt}) "
                "overlapping Jan 1, 2025 Dutch ZES launch."
            )
        audit_rows.append(
            {
                "disclosure_category": "amsterdam_2025_zes_overlap",
                "city": "amsterdam",
                "station_id": "ALL_17_AMSTERDAM_STATIONS",
                "station_name": "Amsterdam Stage 1 / Donut panel",
                "station_type": "all",
                "signed_dist_km": np.nan,
                "signed_dist_m": np.nan,
                "tau_post_dml": np.nan,
                "r2_weather_oof": np.nan,
                "bdi_pct_rank_in_perim": np.nan,
                "audit_finding": zes_msg,
            }
        )

    # E. All 6 AUDIT_EXCLUDED_STATIONS
    excl_reasons = {
        "london_WA9": "723-day contiguous gap spanning announcement + enforcement; now consistently excluded in london_multiwave.py too.",
        "london_CD1": "618-day gap, winter/summer ratio=0.609, pre-split jump z=+7.32; now consistently excluded in london_multiwave.py too.",
        "london_CR7": "304-day gap spanning announcement; now consistently excluded in london_multiwave.py too.",
        "paris_FR04150": "671-day gap offline across Crit'Air 4 enforcement + 2022.",
        "paris_FR04012": "571-day gap with 0 valid days in 2019.",
        "paris_FR04055": "Commissioned 2019-10-04 replacing relocated FR04143.",
    }
    for sid in sorted(AUDIT_EXCLUDED_STATIONS):
        row_inv = inv_df[inv_df["station_id"] == sid] if not inv_df.empty else pd.DataFrame()
        audit_rows.append(
            {
                "disclosure_category": "audit_excluded_station",
                "city": sid.split("_")[0],
                "station_id": sid,
                "station_name": str(row_inv["station_name"].iloc[0]) if not row_inv.empty else sid,
                "station_type": str(row_inv["station_type"].iloc[0]) if not row_inv.empty else "",
                "signed_dist_km": round(float(row_inv["signed_dist_km"].iloc[0]), 4) if not row_inv.empty else np.nan,
                "signed_dist_m": round(float(row_inv["signed_dist_km"].iloc[0]) * 1000.0, 1) if not row_inv.empty else np.nan,
                "tau_post_dml": np.nan,
                "r2_weather_oof": np.nan,
                "bdi_pct_rank_in_perim": np.nan,
                "audit_finding": excl_reasons.get(sid, "Excluded per data audit."),
            }
        )

    audit_df = pd.DataFrame(audit_rows)
    return flow_df, audit_df



def run_phased_announcement_did(
    wn_df: pd.DataFrame,
    tr_ids: set[str],
    ctrl_ids: set[str],
    phase_windows: list[tuple[str, str, str]],
    pre_anchor_date: str,
    y_col: str = "y_weather_norm",
    city_label: str = "london",
    q_min: int = -4,
    q_max: int = 12,
    n_boot_webb: int = 1999,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Estimate multi-phase Announcement + Launch TWFE DiD and pre-announcement event study.

    Parameters
    ----------
    wn_df : DataFrame with columns `station_id`, `date`, `y_weather_norm`, `y_raw`.
    tr_ids, ctrl_ids : Disjoint sets of treated and control station IDs.
    phase_windows : List of `(phase_name, start_date_inclusive, end_date_inclusive)` tuples.
        All dates strictly before `pre_anchor_date` serve as the omitted clean pre-announcement reference.
    pre_anchor_date : Reference date `q = 0` for the quarterly event study and pre-announcement
        joint Wald F-test (`q <= -2`, omitting `q = -1` immediately preceding announcement).
    """
    from src.london_multiwave import conley_taber_small_control_did, webb_wild_cluster_bootstrap_did

    assert tr_ids.isdisjoint(ctrl_ids), "Treated and control sets must be disjoint."
    pair = wn_df[wn_df["station_id"].isin(tr_ids | ctrl_ids)].copy()
    if pair.empty or len(tr_ids) < 2 or len(ctrl_ids) < 2:
        return [], [], {"ok": False}

    pair["date"] = pd.to_datetime(pair["date"])
    pair["ym_city"] = f"{city_label}_" + pair["date"].dt.to_period("M").astype(str)
    pair["is_tr"] = pair["station_id"].isin(tr_ids).astype(float)
    dt_anchor = pd.Timestamp(pre_anchor_date)

    x_cols: list[str] = []
    phase_meta: list[tuple[str, str, pd.Timestamp, pd.Timestamp]] = []
    for p_name, p_s, p_e in phase_windows:
        ts_s, ts_e = pd.Timestamp(p_s), pd.Timestamp(p_e)
        col = f"tr_x_{p_name}"
        in_p = (pair["date"] >= ts_s) & (pair["date"] <= ts_e)
        if int(in_p.sum()) < 20:
            continue
        pair[col] = pair["is_tr"] * in_p.astype(float)
        x_cols.append(col)
        phase_meta.append((p_name, col, ts_s, ts_e))

    if not x_cols:
        return [], [], {"ok": False}

    res_joint = twfe_clustered_did(pair, y_col, x_cols)
    pre_tr_mean = float(
        pair.loc[(pair["is_tr"] == 1.0) & (pair["date"] < dt_anchor), "y_raw"].mean()
    )

    phase_rows: list[dict[str, Any]] = []
    if res_joint["ok"]:
        for p_name, col, ts_s, ts_e in phase_meta:
            est = float(res_joint["params"][col])
            se_cr1 = float(res_joint["se"][col])
            p_cr1 = float(res_joint["pvalues"][col])
            ci_lo = float(res_joint["ci_low"][col])
            ci_hi = float(res_joint["ci_high"][col])

            sub_p = pair[(pair["date"] < dt_anchor) | ((pair["date"] >= ts_s) & (pair["date"] <= ts_e))].copy()
            sub_p["is_post"] = (sub_p["date"] >= ts_s).astype(float)
            sub_p["treat_x_post"] = sub_p["is_tr"] * sub_p["is_post"]
            webb = webb_wild_cluster_bootstrap_did(
                sub_p, y_col=y_col, treat_col="treat_x_post", n_boot=n_boot_webb, seed=42
            )
            p_ct = float(conley_taber_small_control_did(sub_p, tr_ids, ctrl_ids, y_col=y_col, post_col="is_post"))
            phase_rows.append(
                {
                    "phase": p_name,
                    "phase_window": f"{ts_s.date()}..{ts_e.date()}",
                    "pre_anchor_date": pre_anchor_date,
                    "n_treated": len(tr_ids),
                    "n_control": len(ctrl_ids),
                    "n_obs": int(res_joint["n_obs"]),
                    "pre_treated_mean": pre_tr_mean,
                    "did_est": est,
                    "se_cluster": se_cr1,
                    "p_value_cr1": p_cr1,
                    "p_value_webb_wcr": float(webb["p_webb_wcr"]),
                    "p_value_conley_taber": p_ct,
                    "ci_low_95": ci_lo,
                    "ci_high_95": ci_hi,
                    "pct_of_pre_mean": (100.0 * est / pre_tr_mean) if (np.isfinite(pre_tr_mean) and pre_tr_mean > 0) else np.nan,
                }
            )

    pair["rel_q"] = np.floor((pair["date"] - dt_anchor).dt.days / 91.25).astype(int)
    es_sub = pair[(pair["rel_q"] >= q_min) & (pair["rel_q"] <= q_max)].copy()
    qs = sorted(int(q) for q in es_sub["rel_q"].unique() if q != -1)
    q_cols: list[str] = []
    for q in qs:
        c = f"q_{q}"
        es_sub[c] = es_sub["is_tr"] * (es_sub["rel_q"] == q).astype(float)
        q_cols.append(c)

    res_es = twfe_clustered_did(es_sub, y_col, q_cols) if q_cols else {"ok": False}
    es_rows: list[dict[str, Any]] = []
    pt_stats: dict[str, Any] = {
        "ok": bool(res_es.get("ok")),
        "pretrend_f_stat": float("nan"),
        "pretrend_p_value": float("nan"),
        "pretrend_df1": 0,
        "pretrend_df2": int(res_es.get("df_t", 0)) if res_es.get("ok") else 0,
    }
    if res_es.get("ok"):
        lead_qs = [q for q in qs if q <= -2]
        if lead_qs:
            idx = [q_cols.index(f"q_{q}") for q in lead_qs]
            b = np.array([res_es["params"][f"q_{q}"] for q in lead_qs], dtype=float)
            V = res_es["vcov"][np.ix_(idx, idx)]
            try:
                chi2 = float(b.T @ np.linalg.pinv(V) @ b)
                df1 = len(lead_qs)
                df2 = max(1, int(res_es["df_t"]))
                f_stat = chi2 / df1
                pt_stats.update(
                    {
                        "pretrend_f_stat": float(f_stat),
                        "pretrend_p_value": float(stats.f.sf(f_stat, df1, df2)),
                        "pretrend_df1": df1,
                        "pretrend_df2": df2,
                    }
                )
            except Exception:
                pass
        es_rows.append(
            {"rel_quarter": -1, "coef": 0.0, "se": 0.0, "p_value": np.nan, "ci_low_95": 0.0, "ci_high_95": 0.0}
        )
        for q in qs:
            c = f"q_{q}"
            es_rows.append(
                {
                    "rel_quarter": int(q),
                    "coef": float(res_es["params"][c]),
                    "se": float(res_es["se"][c]),
                    "p_value": float(res_es["pvalues"][c]),
                    "ci_low_95": float(res_es["ci_low"][c]),
                    "ci_high_95": float(res_es["ci_high"][c]),
                }
            )
    return phase_rows, es_rows, pt_stats


def run_dynamic_horizon_did(
    wn_df: pd.DataFrame,
    tr_ids: set[str],
    ctrl_ids: set[str],
    pre_start_date: str,
    pre_end_date: str,
    horizon_windows: list[tuple[str, str, str, str]],
    y_col: str = "y_weather_norm",
    city_label: str = "london",
    n_boot_webb: int = 1999,
) -> list[dict[str, Any]]:
    """Estimate post-policy dynamic horizons vs a common clean pre-policy baseline with small-cluster inference.

    `horizon_windows`: list of `(horizon_label, start_date, end_date, data_status_tag)`.
    """
    from src.london_multiwave import conley_taber_small_control_did, webb_wild_cluster_bootstrap_did

    assert tr_ids.isdisjoint(ctrl_ids), "Treated and control sets must be disjoint."
    base = wn_df[wn_df["station_id"].isin(tr_ids | ctrl_ids)].copy()
    if base.empty or len(tr_ids) < 2 or len(ctrl_ids) < 2:
        return []
    base["date"] = pd.to_datetime(base["date"])
    base["ym_city"] = f"{city_label}_" + base["date"].dt.to_period("M").astype(str)
    base["is_tr"] = base["station_id"].isin(tr_ids).astype(float)

    ts_pre_s, ts_pre_e = pd.Timestamp(pre_start_date), pd.Timestamp(pre_end_date)
    pre_mask = (base["date"] >= ts_pre_s) & (base["date"] <= ts_pre_e)
    pre_tr_mean = float(base.loc[pre_mask & (base["is_tr"] == 1.0), "y_raw"].mean())

    out: list[dict[str, Any]] = []
    for h_lbl, h_s, h_e, status_tag in horizon_windows:
        ts_s, ts_e = pd.Timestamp(h_s), pd.Timestamp(h_e)
        post_mask = (base["date"] >= ts_s) & (base["date"] <= ts_e)
        pair = base[pre_mask | post_mask].copy()
        n_tr_post = pair.loc[post_mask & (pair["is_tr"] == 1.0), "station_id"].nunique()
        n_ct_post = pair.loc[post_mask & (pair["is_tr"] == 0.0), "station_id"].nunique()
        if n_tr_post < 2 or n_ct_post < 2:
            continue
        pair["is_post"] = post_mask.loc[pair.index].astype(float)
        pair["treat_x_post"] = pair["is_tr"] * pair["is_post"]
        res = twfe_clustered_did(pair, y_col, ["treat_x_post"])
        if not res["ok"]:
            continue

        est = float(res["params"]["treat_x_post"])
        se_cr1 = float(res["se"]["treat_x_post"])
        p_cr1 = float(res["pvalues"]["treat_x_post"])
        webb = webb_wild_cluster_bootstrap_did(
            pair, y_col=y_col, treat_col="treat_x_post", n_boot=n_boot_webb, seed=42
        )
        p_webb = float(webb["p_webb_wcr"])
        p_ct = float(conley_taber_small_control_did(pair, tr_ids, ctrl_ids, y_col=y_col, post_col="is_post"))
        small_ctrl = bool(len(ctrl_ids) < 5)
        valid_sm = [p for p in (p_webb, p_ct) if np.isfinite(p)]
        p_primary = float(max(valid_sm)) if (small_ctrl and valid_sm) else p_cr1

        out.append(
            {
                "horizon": h_lbl,
                "horizon_window": f"{h_s}..{h_e}",
                "pre_window": f"{pre_start_date}..{pre_end_date}",
                "data_status": status_tag,
                "n_treated": int(n_tr_post),
                "n_control": int(n_ct_post),
                "n_obs": int(res["n_obs"]),
                "pre_treated_mean": pre_tr_mean,
                "did_est": est,
                "se_cluster": se_cr1,
                "p_value": p_primary,
                "p_value_cr1": p_cr1,
                "p_value_webb_wcr": p_webb,
                "p_value_conley_taber": p_ct,
                "small_control_flag": small_ctrl,
                "ci_low_95": float(webb["ci_low_webb"]) if (small_ctrl and np.isfinite(webb["ci_low_webb"])) else float(res["ci_low"]["treat_x_post"]),
                "ci_high_95": float(webb["ci_high_webb"]) if (small_ctrl and np.isfinite(webb["ci_high_webb"])) else float(res["ci_high"]["treat_x_post"]),
                "pct_of_pre_mean": (100.0 * est / pre_tr_mean) if (np.isfinite(pre_tr_mean) and pre_tr_mean > 0) else np.nan,
            }
        )
    return out


def run_amsterdam_weather_extrapolation_check(
    panel_path: Path = DATA_PROCESSED_DIR / "aq_weather_panel.parquet",
    stage1_daily_path: Path = DATA_PROCESSED_DIR / "stage1_weather_normalized_daily.parquet",
    config_path: Path = REPO_ROOT / "config" / "cities.yaml",
    cutoff_date: str = AMSTERDAM_LEZ_2022_CUTOFF,
) -> pd.DataFrame:
    """Audit Amsterdam 9-month (Jan-Sep 2019) weather-model extrapolation into Oct-Dec winter.

    Compares on the exact same 9-month `2019-01-01..2019-09-30` pre-announcement training
    window (with identical 30-day contiguous temporal-block CV & +/-5-day embargo, strictly
    truncated <= 2024-12-31):
      1. `lgbm_stage1_baseline`: Existing Stage 1 LightGBM series powering `donut_sweep.csv`;
      2. `lgbm_pre_only_9mo`: Fresh strictly pre-announcement LightGBM GBDT (`estimate_station_dml`);
      3. `ridge_linear_9mo`: Regularized Linear Ridge (standardized meteorological + cyclical +
         one-hot DOW features, CV-selected alpha, smooth linear extrapolation into Oct-Dec);
      4. `ridge_bspline_linear_extrap_9mo`: Regularized B-Spline Ridge
         (`SplineTransformer(n_knots=3, degree=2, knots='quantile', extrapolation='linear')`
         on temperature, humidity, wind, solar radiation, pressure + linear/cyclical/DOW terms,
         CV-selected alpha — nonlinear inside Jan-Sep, linear extrapolation into Oct-Dec).

    Evaluates Amsterdam inside A10 vs 4-15 km Donut DiD (`raw_twfe` & `matched_twfe`) on:
      - `full_period_2019_2024` (Pre Jan-Sep 2019 vs Post Jan-Dec 2022-2024),
      - `oct_dec_winter_only` (Pre Jan-Sep 2019 vs Post Oct-Dec 2022-2024 out-of-support months),
      - `jan_sep_insupport_only` (Pre Jan-Sep 2019 vs Post Jan-Sep 2022-2024 in-support match),
      - `oct_dec_strict_calendar_post_vs_ant` (Oct-Dec 2019-2021 vs Oct-Dec 2022-2024).

    Also records an explicit benchmark row documenting that cross-city Amsterdam SDID trains
    on `2019-01-01..2021-12-31` (36 months, 3 full winters, zero seasonal extrapolation).
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

    cfg = yaml.safe_load(config_path.read_text())["cities"]
    ann = pd.Timestamp(cfg["amsterdam"]["lez_announcement_date"])
    enf = pd.Timestamp(cfg["amsterdam"]["lez_effective_date"])
    cut_ts = pd.Timestamp(cutoff_date)

    # Load existing Stage 1 baseline (assert strictly pre-only schema & <= 2024-12-31)
    s1_raw = validate_stage1_daily_schema(
        pd.read_parquet(stage1_daily_path),
        max_amsterdam_date=cutoff_date,
        source=str(stage1_daily_path),
    )
    s1_exist, _ = truncate_amsterdam_pre_zes(s1_raw, cutoff_date=cutoff_date)
    s1_exist = s1_exist[s1_exist["city"] == "amsterdam"].copy()
    s1_exist["date"] = pd.to_datetime(s1_exist["date"])

    # Load raw Amsterdam AQ + weather daily panel for identical balanced eligible stations
    aq = apply_audit_cleaning(pd.read_parquet(panel_path))
    inv_path = OUTPUT_TABLES_DIR / "station_inventory.csv"
    if inv_path.exists():
        inv_df = pd.read_csv(inv_path)
        elig_ids = (
            set(inv_df.loc[inv_df["balanced_panel_eligible"].astype(bool), "station_id"])
            - set(AUDIT_EXCLUDED_STATIONS)
        )
    else:
        elig_ids = set(s1_exist["station_id"].unique())

    ams_aq = aq[
        (aq["city"] == "amsterdam")
        & (aq["station_id"].isin(elig_ids))
        & (aq["date"] <= cut_ts)
    ].copy()
    ams_aq["date"] = pd.to_datetime(ams_aq["date"])
    ams_aq["is_anticipation"] = ((ams_aq["date"] >= ann) & (ams_aq["date"] < enf)).astype(float)
    ams_aq["is_post"] = (ams_aq["date"] >= enf).astype(float)

    spline_cols = ["temp_c", "rel_humidity_pct", "wind_speed_ms", "solar_rad_mj", "pressure_hpa"]
    lin_extra_cols = ["precip_mm", "wind_dir_sin", "wind_dir_cos", "day_of_year_sin", "day_of_year_cos", "is_weekend"]
    dow_col = ["day_of_week"]
    alphas = np.logspace(-2, 4, 25)

    def _fit_model(model_kind: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        daily_parts: list[pd.DataFrame] = []
        st_rows: list[dict[str, Any]] = []
        for sid, s_df in ams_aq.groupby("station_id"):
            sv = s_df.dropna(subset=["no2_ug_m3"]).sort_values("date").reset_index(drop=True)
            if sv.empty:
                continue
            meta = sv.iloc[0]
            alpha_vals: list[float] = []

            if model_kind == "lgbm_stage1_baseline":
                sub_e = s1_exist[s1_exist["station_id"] == sid].sort_values("date").copy()
                if sub_e.empty:
                    continue
                pre_m = (sub_e["date"] < ann).to_numpy()
                y_raw_s = sub_e["y_raw"].to_numpy(dtype=float)
                g_hat_s = sub_e["g_hat"].to_numpy(dtype=float)
                r2 = float(1.0 - np.var(y_raw_s[pre_m] - g_hat_s[pre_m]) / np.var(y_raw_s[pre_m]))
                d = sub_e[["date", "y_raw", "g_hat", "y_weather_norm"]].copy()
            elif model_kind == "lgbm_pre_only_9mo":
                res = estimate_station_dml(
                    sv,
                    y_col="no2_ug_m3",
                    treatment_cols=["is_anticipation", "is_post"],
                    weather_cols=DEFAULT_WEATHER_COLS,
                    block_days=30,
                    n_folds=5,
                    embargo_days=5,
                )
                d = res.daily_series[["date", "y_raw", "g_hat", "y_weather_norm"]].copy()
                r2 = float(res.r2_outcome_oof)
            else:
                y = sv["no2_ug_m3"].to_numpy(dtype=float)
                pre_mask = (sv["date"] < ann).to_numpy()
                pre_idx = np.flatnonzero(pre_mask)
                later_idx = np.flatnonzero(~pre_mask)
                splitter = ContiguousTemporalBlockSplitter(block_days=30, n_folds=5, embargo_days=5)
                g_hat = np.full(len(sv), np.nan, dtype=float)
                later_preds: list[np.ndarray] = []
                avail_cols = [c for c in DEFAULT_WEATHER_COLS if c in sv.columns]
                X_raw = sv[avail_cols].copy()

                sp_present = [c for c in spline_cols if c in X_raw.columns]
                lin_present = [c for c in lin_extra_cols if c in X_raw.columns]
                for tr_pos, te_pos in splitter.split(sv.loc[pre_mask, "date"]):
                    tr_idx, te_idx = pre_idx[tr_pos], pre_idx[te_pos]
                    meds = X_raw.iloc[tr_idx].median(numeric_only=True)
                    X_df = X_raw.fillna(meds)
                    if model_kind == "ridge_linear_9mo":
                        ct = ColumnTransformer(
                            [
                                ("num", StandardScaler(), sp_present + lin_present),
                                ("dow", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), dow_col),
                            ]
                        )
                    elif model_kind == "ridge_bspline_linear_extrap_9mo":
                        ct = ColumnTransformer(
                            [
                                (
                                    "spl",
                                    Pipeline(
                                        [
                                            (
                                                "sp",
                                                SplineTransformer(
                                                    n_knots=3,
                                                    degree=2,
                                                    knots="quantile",
                                                    extrapolation="linear",
                                                    include_bias=False,
                                                ),
                                            ),
                                            ("sc", StandardScaler()),
                                        ]
                                    ),
                                    sp_present,
                                ),
                                ("lin", StandardScaler(), lin_present),
                                ("dow", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), dow_col),
                            ]
                        )
                    else:
                        raise ValueError(f"Unknown model_kind: {model_kind}")

                    pipe = Pipeline([("prep", ct), ("reg", RidgeCV(alphas=alphas))])
                    pipe.fit(X_df.iloc[tr_idx], y[tr_idx])
                    alpha_vals.append(float(pipe.named_steps["reg"].alpha_))
                    g_hat[te_idx] = pipe.predict(X_df.iloc[te_idx])
                    later_preds.append(pipe.predict(X_df.iloc[later_idx]))

                g_hat[later_idx] = np.mean(later_preds, axis=0)
                resid = y - g_hat
                var_y = float(np.var(y[pre_mask]))
                r2 = float(1.0 - np.var(resid[pre_mask]) / var_y) if var_y > 1e-12 else 0.0
                y_wn = resid - float(np.mean(resid[pre_mask])) + float(np.mean(y[pre_mask]))
                d = pd.DataFrame({"date": sv["date"], "y_raw": y, "g_hat": g_hat, "y_weather_norm": y_wn})

            d["city"] = "amsterdam"
            d["station_id"] = sid
            d["station_type"] = str(meta["station_type"])
            d["signed_dist_km"] = float(meta["signed_dist_km"])
            d["ring"] = assign_donut_ring(float(meta["signed_dist_km"]))
            d["ym_city"] = "amsterdam_" + d["date"].dt.to_period("M").astype(str)
            d["month"] = d["date"].dt.month
            daily_parts.append(d)

            pre_m_d = d["date"] < ann
            post_m_d = d["date"] >= enf
            tau_full = float(d.loc[post_m_d, "y_weather_norm"].mean() - d.loc[pre_m_d, "y_weather_norm"].mean())
            tau_octdec = float(
                d.loc[post_m_d & d["month"].isin([10, 11, 12]), "y_weather_norm"].mean()
                - d.loc[pre_m_d, "y_weather_norm"].mean()
            )
            st_rows.append(
                {
                    "station_id": sid,
                    "city": "amsterdam",
                    "station_type": str(meta["station_type"]),
                    "signed_dist_km": float(meta["signed_dist_km"]),
                    "ring": assign_donut_ring(float(meta["signed_dist_km"])),
                    "is_traffic_num": float(str(meta["station_type"]).lower() == "traffic"),
                    "baseline_pre_mean": float(d.loc[pre_m_d, "y_raw"].mean()),
                    "tau_post_full": tau_full,
                    "tau_post_oct_dec": tau_octdec,
                    "r2_weather_oof": r2,
                    "median_cv_alpha": float(np.median(alpha_vals)) if alpha_vals else float("nan"),
                }
            )
        return pd.concat(daily_parts, ignore_index=True), pd.DataFrame(st_rows)

    model_specs = [
        (
            "lgbm_stage1_baseline",
            "Existing Stage 1 LightGBM GBDT (stage1_weather_normalized_daily.parquet; matches donut_sweep.csv)",
            "2019-01-01..2019-09-30",
            9,
            0,
            "Within-city Stage 1 pre-announcement window lacks Oct-Dec (0 full winters; tree leaf flattening outside support).",
        ),
        (
            "lgbm_pre_only_9mo",
            "Fresh strictly pre-announcement LightGBM GBDT (Jan-Sep 2019, 30d block CV +/-5d embargo)",
            "2019-01-01..2019-09-30",
            9,
            0,
            "Strict 9-month Jan-Sep 2019 pre-announcement training (0 Oct-Dec months); trees extrapolate flatly outside support.",
        ),
        (
            "ridge_linear_9mo",
            "Regularized Linear RidgeCV (standardized weather + cyclical DOY/wind + one-hot DOW; Jan-Sep 2019)",
            "2019-01-01..2019-09-30",
            9,
            0,
            "Strict 9-month Jan-Sep 2019 training; smooth linear extrapolation into Oct-Dec winter inversions.",
        ),
        (
            "ridge_bspline_linear_extrap_9mo",
            "Regularized B-Spline RidgeCV (SplineTransformer n_knots=3 deg=2 extrapolation=linear on T/RH/W/S/P + cyclical/DOW)",
            "2019-01-01..2019-09-30",
            9,
            0,
            "Strict 9-month Jan-Sep 2019 training; nonlinear B-spline fit in-support with linear extrapolation into Oct-Dec.",
        ),
    ]

    fitted: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {
        mk: _fit_model(mk) for mk, *_ in model_specs
    }
    ref_lgbm_pre = fitted["lgbm_pre_only_9mo"][1].set_index("station_id")["tau_post_full"]
    ref_lgbm_base = fitted["lgbm_stage1_baseline"][1].set_index("station_id")["tau_post_full"]
    ref_lgbm_pre_od = fitted["lgbm_pre_only_9mo"][1].set_index("station_id")["tau_post_oct_dec"]

    seasonal_slices = [
        (
            "full_period_2019_2024",
            "Pre 2019-01..2019-09 vs Post 2022-01..2024-12 (all months)",
            lambda d: (d["date"] < ann) | (d["date"] >= enf),
            lambda d: (d["date"] >= enf).astype(float),
        ),
        (
            "oct_dec_winter_only",
            "Pre 2019-01..2019-09 baseline vs Post 2022-2024 Oct-Dec out-of-support winter months only",
            lambda d: (d["date"] < ann) | ((d["date"] >= enf) & (d["month"].isin([10, 11, 12]))),
            lambda d: (d["date"] >= enf).astype(float),
        ),
        (
            "jan_sep_insupport_only",
            "Pre 2019-01..2019-09 vs Post 2022-2024 Jan-Sep in-support calendar months only",
            lambda d: (d["date"] < ann) | ((d["date"] >= enf) & (~d["month"].isin([10, 11, 12]))),
            lambda d: (d["date"] >= enf).astype(float),
        ),
        (
            "oct_dec_strict_calendar_post_vs_ant",
            "Strict Oct-Dec calendar contrast: 2019-2021 Oct-Dec (anticipation) vs 2022-2024 Oct-Dec (post)",
            lambda d: d["month"].isin([10, 11, 12]),
            lambda d: (d["date"] >= enf).astype(float),
        ),
    ]

    rows: list[dict[str, Any]] = []
    for mk, m_desc, train_win, n_tr_mo, n_winters, extrap_note in model_specs:
        ddf, mdf = fitted[mk]
        st_idx = mdf.set_index("station_id")
        r_vs_pre = float(np.corrcoef(st_idx.loc[ref_lgbm_pre.index, "tau_post_full"], ref_lgbm_pre)[0, 1])
        r_vs_base = float(np.corrcoef(st_idx.loc[ref_lgbm_base.index, "tau_post_full"], ref_lgbm_base)[0, 1])
        r_vs_pre_od = float(np.corrcoef(st_idx.loc[ref_lgbm_pre_od.index, "tau_post_oct_dec"], ref_lgbm_pre_od)[0, 1])
        mean_r2 = float(mdf["r2_weather_oof"].mean())
        med_alpha = float(mdf["median_cv_alpha"].median()) if mdf["median_cv_alpha"].notna().any() else float("nan")

        tr_ids = set(mdf.loc[mdf["signed_dist_km"] < 0.0, "station_id"])
        ctrl_ids = set(mdf.loc[mdf["ring"].isin(["ring_4_8km", "control_8_15km"]), "station_id"])
        w_map = _match_controls_to_treated(mdf, tr_ids, ctrl_ids, k_neighbors=3)
        pre_tr_mean = float(mdf.loc[mdf["station_id"].isin(tr_ids), "baseline_pre_mean"].mean())

        for sl_name, sl_desc, mask_fn, post_fn in seasonal_slices:
            sub = ddf[ddf["station_id"].isin(tr_ids | ctrl_ids) & mask_fn(ddf)].copy()
            sub["is_post_c"] = post_fn(sub)
            sub["treat_x_post"] = sub["station_id"].isin(tr_ids).astype(float) * sub["is_post_c"]

            r_raw = twfe_clustered_did(sub, "y_weather_norm", ["treat_x_post"])
            sub_m = sub[sub["station_id"].isin(w_map.keys())].copy()
            sub_m["match_w"] = sub_m["station_id"].map(w_map)
            r_mat = twfe_clustered_did(sub_m, "y_weather_norm", ["treat_x_post"], weights_col="match_w")

            for spec_name, res in [("raw_twfe", r_raw), ("matched_twfe", r_mat)]:
                if not res.get("ok"):
                    continue
                rows.append(
                    {
                        "design": "within_city_donut_did",
                        "weather_model": mk,
                        "model_description": m_desc,
                        "seasonal_slice": sl_name,
                        "seasonal_slice_description": sl_desc,
                        "spec": spec_name,
                        "control_def": "4-15km",
                        "train_window": train_win,
                        "n_train_months": int(n_tr_mo),
                        "n_full_winters_in_train": int(n_winters),
                        "n_treated_stations": int(len(tr_ids)),
                        "n_control_stations": int(len(ctrl_ids)),
                        "n_obs": int(res["n_obs"]),
                        "df_t": int(res["df_t"]),
                        "pre_treated_mean_ug_m3": pre_tr_mean,
                        "did_est": float(res["params"]["treat_x_post"]),
                        "se_cluster": float(res["se"]["treat_x_post"]),
                        "p_value": float(res["pvalues"]["treat_x_post"]),
                        "ci_low_95": float(res["ci_low"]["treat_x_post"]),
                        "ci_high_95": float(res["ci_high"]["treat_x_post"]),
                        "pct_effect": float(100.0 * res["params"]["treat_x_post"] / pre_tr_mean) if pre_tr_mean > 0 else float("nan"),
                        "r2_weather_oof_mean": mean_r2,
                        "median_cv_alpha": med_alpha,
                        "r_station_tau_vs_lgbm": r_vs_pre,
                        "r_station_tau_vs_stage1_baseline": r_vs_base,
                        "r_station_tau_oct_dec_vs_lgbm": r_vs_pre_od,
                        "seasonal_extrapolation_note": extrap_note,
                    }
                )

    # Explicitly record the primary cross-city Amsterdam SDID specification (36 months, 3 full winters, zero extrapolation!)
    sdid_csv = OUTPUT_TABLES_DIR / "sdid_cross_city_results.csv"
    sdid_est_lvl = float("nan")
    sdid_se_lvl = float("nan")
    sdid_p_perm = float("nan")
    sdid_pct = float("nan")
    sdid_ci_lo_pct = float("nan")
    sdid_ci_hi_pct = float("nan")
    sdid_n_tr = 7
    sdid_n_co = 42
    sdid_pre_mean = float("nan")
    if sdid_csv.exists():
        sdid_df = pd.read_csv(sdid_csv)
        ams_sd = sdid_df[
            (sdid_df["experiment"] == "amsterdam_euro6_2022_eu_pool")
            & (sdid_df["pollutant"] == "no2_ug_m3")
            & (sdid_df["site_class"] == "all_sites")
        ]
        if not ams_sd.empty:
            sr = ams_sd.iloc[0]
            sdid_est_lvl = float(sr["tau_sdid"])
            sdid_se_lvl = float(sr["se_fp"])
            sdid_p_perm = float(sr["p_fp_perm_log"])
            sdid_pct = float(sr["pct_sdid_log"])
            sdid_ci_lo_pct = float(sr["ci_low_pct"])
            sdid_ci_hi_pct = float(sr["ci_high_pct"])
            sdid_n_tr = int(sr["n_treated_stations"])
            sdid_n_co = int(sr["n_donors"])
            sdid_pre_mean = float(sr["pre_treated_mean"])

    rows.append(
        {
            "design": "cross_city_sdid_benchmark",
            "weather_model": "cross_city_sdid_lgbm_36mo",
            "model_description": "Primary cross-city Amsterdam SDID (Pan-EU urban non-LEZ donors; NASA POWER MERRA-2)",
            "seasonal_slice": "full_period_2019_2024_36mo_pre_3_winters",
            "seasonal_slice_description": "Pre 2019-01..2021-12 (36 months, 3 full winters) vs Post 2022-01..2024-12 (36 months)",
            "spec": "cross_city_sdid_pan_eu_all_sites",
            "control_def": f"pan_european_urban_non_lez (N_co={sdid_n_co})",
            "train_window": "2019-01-01..2021-12-31",
            "n_train_months": 36,
            "n_full_winters_in_train": 3,
            "n_treated_stations": sdid_n_tr,
            "n_control_stations": sdid_n_co,
            "n_obs": 72,
            "df_t": max(1, sdid_n_co - 1),
            "pre_treated_mean_ug_m3": sdid_pre_mean,
            "did_est": sdid_est_lvl,
            "se_cluster": sdid_se_lvl,
            "p_value": sdid_p_perm,
            "ci_low_95": sdid_ci_lo_pct,
            "ci_high_95": sdid_ci_hi_pct,
            "pct_effect": sdid_pct,
            "r2_weather_oof_mean": float("nan"),
            "median_cv_alpha": float("nan"),
            "r_station_tau_vs_lgbm": float("nan"),
            "r_station_tau_vs_stage1_baseline": float("nan"),
            "r_station_tau_oct_dec_vs_lgbm": float("nan"),
            "seasonal_extrapolation_note": (
                "Cross-city Amsterdam SDID trains Stage 1 weather models on 2019-01..2021-12 "
                "(36 months, 3 full Oct-Dec winters, zero seasonal extrapolation); ci_low_95/ci_high_95 "
                "report log-SDID 95% permutation CI in percent."
            ),
        }
    )

    out_df = pd.DataFrame(rows)
    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_TABLES_DIR / "amsterdam_weather_extrapolation_check.csv"
    out_df.to_csv(out_path, index=False)
    print(f"[donut_did/ams-weather] Saved {out_path.name} ({len(out_df)} rows).", flush=True)
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 1 Donut DiD, MDEs, Mechanisms, Event Study & Placebos (M4).")
    parser.add_argument("--exclude", nargs="*", default=[])
    parser.add_argument(
        "--ams-weather-check",
        action="store_true",
        help="Fast standalone run: Amsterdam 9-month (Jan-Sep 2019) Linear/B-Spline Ridge weather extrapolation check",
    )
    args = parser.parse_args()

    if args.ams_weather_check:
        run_amsterdam_weather_extrapolation_check()
        return

    cfg = yaml.safe_load((REPO_ROOT / "config" / "cities.yaml").read_text())["cities"]
    s1_daily_path = DATA_PROCESSED_DIR / "stage1_weather_normalized_daily.parquet"
    daily_raw = validate_stage1_daily_schema(
        pd.read_parquet(s1_daily_path),
        max_amsterdam_date=AMSTERDAM_LEZ_2022_CUTOFF,
        source=str(s1_daily_path),
    )
    daily_df, n_ams_2025_dropped = truncate_amsterdam_pre_zes(daily_raw, cutoff_date=AMSTERDAM_LEZ_2022_CUTOFF)
    station_raw = pd.read_csv(OUTPUT_TABLES_DIR / "stage1_station_effects.csv")
    station_df = _refresh_amsterdam_station_tau(station_raw, daily_df, cfg)
    print(
        f"[donut_did] Truncated Amsterdam strictly at {AMSTERDAM_LEZ_2022_CUTOFF}: "
        f"excluded {n_ams_2025_dropped:,} post-2025-01-01 ZES station-days.",
        flush=True,
    )

    donut_df = run_donut_sweep(daily_df, station_df, cfg)
    mde_df = build_donut_mde_summary(donut_df, station_df)
    flow_df, audit_df = build_sample_flow_and_audit_disclosures(
        station_df, daily_df, n_ams_2025_excluded=n_ams_2025_dropped
    )
    ant_df = run_anticipation_split(daily_df, station_df, cfg)
    mech_df = run_mechanisms(daily_df, cfg)
    es_df = run_event_study(daily_df, cfg)
    lon_attr_df = run_london_attrition_sensitivity(daily_df, station_df, cfg)
    plac_df = run_fake_date_placebos(
        DATA_PROCESSED_DIR / "aq_weather_panel.parquet",
        cfg,
        exclude_stations=set(args.exclude),
    )

    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    donut_df.to_csv(OUTPUT_TABLES_DIR / "donut_sweep.csv", index=False)
    mde_df.to_csv(OUTPUT_TABLES_DIR / "donut_mde_summary.csv", index=False)
    flow_df.to_csv(OUTPUT_TABLES_DIR / "sample_flow_reconciliation.csv", index=False)
    audit_df.to_csv(OUTPUT_TABLES_DIR / "audit_station_disclosures.csv", index=False)
    ant_df.to_csv(OUTPUT_TABLES_DIR / "anticipation_split.csv", index=False)
    mech_df.to_csv(OUTPUT_TABLES_DIR / "mechanisms.csv", index=False)
    es_df.to_csv(OUTPUT_TABLES_DIR / "event_study.csv", index=False)
    lon_attr_df.to_csv(OUTPUT_TABLES_DIR / "london_attrition_sensitivity.csv", index=False)
    plac_df.to_csv(OUTPUT_TABLES_DIR / "placebos.csv", index=False)

    ams_wx_df = run_amsterdam_weather_extrapolation_check()

    _plot_donut_sweep(donut_df, OUTPUT_FIGURES_DIR / "donut_sweep.png")
    _plot_event_study(es_df, OUTPUT_FIGURES_DIR / "event_study.png")
    _plot_mechanisms_placebos(mech_df, plac_df, OUTPUT_FIGURES_DIR / "mechanisms_placebos.png")

    print(
        f"[donut_did] Saved donut_sweep ({len(donut_df)}), donut_mde_summary ({len(mde_df)}), "
        f"sample_flow_reconciliation ({len(flow_df)}), audit_station_disclosures ({len(audit_df)}), "
        f"anticipation ({len(ant_df)}), mechanisms ({len(mech_df)}), event_study ({len(es_df)}), "
        f"london_attrition ({len(lon_attr_df)}), placebos ({len(plac_df)}), "
        f"amsterdam_weather_extrapolation_check ({len(ams_wx_df)})."
    )


if __name__ == "__main__":
    main()
