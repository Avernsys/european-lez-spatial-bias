"""Multi-City Spatial Control Bias Diagnostic & Exact Proposition 1 Closure .

Evaluates 15+ policy episodes across 14 European cities comparing:
  - Within-City Local Donut DiD (inside statutory polygon vs. local surrounding ring), and
  - External Cross-City SDID (inside statutory polygon vs. never-treated European urban donors),
using 100% Public Domain NASA POWER MERRA-2 meteorology, identical `(win_start, win_end,
pre_cutoff, exclude_months)`, and identical pre-launch-only Stage 1 weather normalization.

Implements exact algebraic closure to <= 1e-12:
    tau_local_did_monthly_log - tau_sdid_in_log
        == -tau_sdid_ring_shared_w_log + time_weight_wedge_log
where:
  - `tau_sdid_in_log` = Delta_{lambda_I}(Y_I) - Delta_{lambda_I}(omega_I' Y_co)
  - `tau_sdid_ring_shared_w_log` = Delta_{lambda_I}(Y_R) - Delta_{lambda_I}(omega_I' Y_co)
    (local control ring evaluated on the inside-zone's exact SDID weights (omega_I, lambda_I))
  - `tau_local_did_monthly_log` = Delta_t(Y_I) - Delta_t(Y_R) (uniform pre/post contrast)
  - `time_weight_wedge_log` = (Delta_t - Delta_{lambda_I})(Y_I - Y_R)
  - `counterfactual_weight_wedge_log` = tau_sdid_ring_own_log - tau_sdid_ring_shared_w_log

Also reports daily `tau_local_did_log`, Webb 6-point WCR CIs, control-only Conley-Taber p-values
(strictly NaN when `n_ring < 4`), monthly Newey-West HAC SEs whenever `n_inside == 1` or
`n_ring == 1`, `ring_contamination_flag`, and `small_n_local_flag`.
Truncates Madrid M-30 (`lez_madrid`) strictly at `2023-12-31` .

Output:
  - outputs/tables/spatial_control_bias_multicity.csv

Usage:
    .venv/bin/python -m src.multicity_spatial_bias
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from src.donor_cities_sdid import (
    NL_DONOR_CITIES,
    NL_ROTTERDAM_RING_CITIES,
    NL_URBAN_EXCLUDED_CITIES,
    UK_DEFRA_CAP_FLAGGED_CITIES,
    UK_DONOR_CITIES,
    _attach_no2_nox_ratio,
    _build_balanced_matrix,
    _expected_months,
    _weather_normalize_station_monthly,
    ingest_fr_donors,
    ingest_nl_donors,
    ingest_uk_donors,
)
from src.donor_pool_eu import ingest_eu_donors, ingest_western_northern_eu_extra_donors
from src.donut_did import twfe_clustered_did
from src.london_multiwave import webb_wild_cluster_bootstrap_did
from src.sdid_inference import estimate_sdid_point, run_sdid_inference
from src.stage1_dml import DEFAULT_WEATHER_COLS, apply_audit_cleaning, estimate_station_dml
from src.station_coords import load_all_station_polygon_tags
from src.weather_power import fetch_nasa_power_daily

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = REPO_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = REPO_ROOT / "data" / "processed"
OUTPUT_TABLES_DIR = REPO_ROOT / "outputs" / "tables"

MADRID_M30_CUTOFF = "2023-12-31"
W3_ANTIC = ("2022-11", "2022-12", "2023-01", "2023-02", "2023-03", "2023-04", "2023-05", "2023-06", "2023-07", "2023-08")


def compute_prop1_exact_decomposition(
    y_in: np.ndarray,
    y_ring: np.ndarray,
    Y_co: np.ndarray,
    t_pre: int,
) -> dict[str, float]:
    """Compute exact Proposition 1 monthly-log decomposition closing to <= 1e-12 .

    Exact algebraic identity:
        tau_local_did_monthly_log - tau_sdid_in_log
            == -tau_sdid_ring_shared_w_log + time_weight_wedge_log
    """
    y_in = np.asarray(y_in, dtype=float)
    y_ring = np.asarray(y_ring, dtype=float)
    Y_co = np.asarray(Y_co, dtype=float)
    T = len(y_in)
    assert len(y_ring) == T and Y_co.shape[1] == T
    assert 1 <= t_pre < T

    # Fit inside-zone SDID weights (omega_I, lambda_I)
    tau_in, _, _, omega_in, lam_in, _, pre_rmspe_in, _ = estimate_sdid_point(Y_co, y_in, t_pre=t_pre)
    # Fit ring's own SDID weights (omega_R, lambda_R)
    tau_ring_own, _, _, _, _, _, pre_rmspe_ring_own, _ = estimate_sdid_point(Y_co, y_ring, t_pre=t_pre)

    # Synthetic control trajectory under inside-zone weights omega_I
    synth_in = omega_in @ Y_co  # shape (T,)

    def _delta_uniform(x: np.ndarray) -> float:
        return float(np.mean(x[t_pre:]) - np.mean(x[:t_pre]))

    def _delta_lam(x: np.ndarray, lam: np.ndarray) -> float:
        return float(np.mean(x[t_pre:]) - float(np.dot(lam, x[:t_pre])))

    tau_sdid_in_exact = _delta_lam(y_in, lam_in) - _delta_lam(synth_in, lam_in)
    tau_sdid_ring_shared_w = _delta_lam(y_ring, lam_in) - _delta_lam(synth_in, lam_in)
    tau_local_did_monthly = _delta_uniform(y_in) - _delta_uniform(y_ring)
    time_weight_wedge = _delta_uniform(y_in - y_ring) - _delta_lam(y_in - y_ring, lam_in)
    counterfactual_weight_wedge = float(tau_ring_own - tau_sdid_ring_shared_w)

    # Algebraic closure residual (must be <= 1e-12)
    closure_residual = float(
        (tau_local_did_monthly - tau_sdid_in_exact) - (-tau_sdid_ring_shared_w + time_weight_wedge)
    )
    assert abs(closure_residual) <= 1e-12, f"Proposition 1 closure violated: residual={closure_residual:.3e}"
    assert abs(tau_sdid_in_exact - float(tau_in)) <= 1e-10

    return {
        "tau_sdid_in_log": float(tau_sdid_in_exact),
        "tau_local_did_monthly_log": float(tau_local_did_monthly),
        "tau_sdid_ring_shared_w_log": float(tau_sdid_ring_shared_w),
        "tau_sdid_ring_own_log": float(tau_ring_own),
        "time_weight_wedge_log": float(time_weight_wedge),
        "counterfactual_weight_wedge_log": float(counterfactual_weight_wedge),
        "prop1_closure_residual": float(closure_residual),
        "pre_rmspe_in_log": float(pre_rmspe_in),
        "pre_rmspe_ring_own_log": float(pre_rmspe_ring_own),
        "max_lambda_weight_in": float(np.max(lam_in)),
    }


def _monthly_newey_west_se(diff_series: np.ndarray, t_pre: int, maxlags: int = 3) -> tuple[float, float]:
    """Monthly Newey-West HAC SE and two-sided p-value for a single-cluster difference series (Y_in - Y_ring)."""
    T = len(diff_series)
    post = np.zeros(T, dtype=float)
    post[t_pre:] = 1.0
    X = sm.add_constant(post)
    lags = min(maxlags, max(1, T // 8))
    fit = sm.OLS(diff_series, X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    se = float(fit.bse[1])
    pval = float(fit.pvalues[1])
    return se, pval


def _control_only_conley_taber_pvalue(
    st_monthly: pd.DataFrame,
    in_ids: set[str],
    ring_ids: set[str],
    enf_ym: str,
    tau_obs: float,
) -> float:
    """Control-only Conley-Taber (2011) randomization p-value; returns NaN strictly when n_ring < 4."""
    if len(ring_ids) < 4:
        return float("nan")
    sub = st_monthly[st_monthly["station_id"].isin(ring_ids)].copy()
    sub["is_post"] = (sub["ym"] >= enf_ym).astype(float)
    # Station-demeaned post-minus-pre residuals across ring controls
    piv = sub.pivot(index="station_id", columns="ym", values="y_wn")
    post_cols = [c for c in piv.columns if c >= enf_ym]
    pre_cols = [c for c in piv.columns if c < enf_ym]
    if not pre_cols or not post_cols:
        return float("nan")
    # Leave-one-control-out difference
    deltas = piv[post_cols].mean(axis=1) - piv[pre_cols].mean(axis=1)
    deltas = deltas.dropna()
    if len(deltas) < 4:
        return float("nan")
    centered = deltas - deltas.mean()
    # Exact two-sided placebo exceedance among control stations
    return float((1 + np.sum(np.abs(centered.to_numpy()) >= abs(tau_obs) - 1e-12)) / (len(centered) + 1))


def _daily_local_did_log(
    daily_df: pd.DataFrame,
    in_ids: set[str],
    ring_ids: set[str],
    pre_cutoff: str,
    enf_date: str,
    win_start: str,
    win_end: str,
    exclude_months: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Compute daily log weather-normalized local DiD, cluster SE, and Webb WCR 95% CI."""
    sub = daily_df[daily_df["station_id"].isin(in_ids | ring_ids)].copy()
    sub["date"] = pd.to_datetime(sub["date"])
    sub = sub[(sub["date"] >= pd.Timestamp(win_start)) & (sub["date"] <= pd.Timestamp(win_end))].copy()
    sub["ym"] = sub["date"].dt.to_period("M").astype(str)
    if exclude_months:
        sub = sub[~sub["ym"].isin(set(exclude_months))].copy()
    # Exclude partial launch month if enforcement is mid-month (match monthly matrix exactly)
    enf_ts = pd.Timestamp(enf_date)
    enf_ym = enf_ts.to_period("M").strftime("%Y-%m")
    if enf_ts.day > 1:
        sub = sub[sub["ym"] != enf_ym].copy()

    sub = sub.dropna(subset=["no2_ug_m3"]).copy()
    sub = sub[sub["no2_ug_m3"] > 0.0].copy()
    sub["ln_no2"] = np.log(sub["no2_ug_m3"].astype(float))

    pre_cut_ts = pd.Timestamp(pre_cutoff)
    d_frames: list[pd.DataFrame] = []
    for sid, sdf in sub.groupby("station_id"):
        sdf = sdf.sort_values("date").copy()
        sdf["is_post"] = (sdf["date"] >= pre_cut_ts).astype(float)
        if int((sdf["date"] < pre_cut_ts).sum()) < 60 or int((sdf["date"] >= enf_ts).sum()) < 30:
            continue
        try:
            res = estimate_station_dml(
                sdf,
                y_col="ln_no2",
                treatment_cols=["is_post"],
                weather_cols=DEFAULT_WEATHER_COLS,
                block_days=30,
                n_folds=5,
                embargo_days=5,
            )
            ds = res.daily_series[["date", "y_weather_norm"]].copy()
            ds["station_id"] = str(sid)
            ds["ym_city"] = ds["date"].dt.to_period("M").astype(str)
            ds["is_post"] = (ds["date"] >= enf_ts).astype(float)
            ds["treat_x_post"] = float(sid in in_ids) * ds["is_post"]
            d_frames.append(ds)
        except Exception:
            continue

    if not d_frames:
        return {
            "tau_local_did_log": float("nan"),
            "se_local_daily_cr1": float("nan"),
            "p_local_daily_cr1": float("nan"),
            "p_local_daily_webb_wcr": float("nan"),
            "ci_low_webb_wcr_log": float("nan"),
            "ci_high_webb_wcr_log": float("nan"),
            "n_obs_daily": 0,
        }

    pair = pd.concat(d_frames, ignore_index=True)
    n_in_ok = len(set(pair["station_id"]) & in_ids)
    n_rg_ok = len(set(pair["station_id"]) & ring_ids)
    if n_in_ok == 0 or n_rg_ok == 0:
        return {
            "tau_local_did_log": float("nan"),
            "se_local_daily_cr1": float("nan"),
            "p_local_daily_cr1": float("nan"),
            "p_local_daily_webb_wcr": float("nan"),
            "ci_low_webb_wcr_log": float("nan"),
            "ci_high_webb_wcr_log": float("nan"),
            "n_obs_daily": 0,
        }

    fit = twfe_clustered_did(pair, y_col="y_weather_norm", x_cols=["treat_x_post"], unit_col="station_id", time_col="ym_city")
    if fit.get("ok"):
        tau_d = float(fit["params"]["treat_x_post"])
        se_d = float(fit["se"]["treat_x_post"])
        p_d = float(fit["pvalues"]["treat_x_post"])
    else:
        # Fewer than 4 total stations (e.g., 1 inside + 1-2 ring): compute exact TWFE point estimate via FWL
        # and leave cluster-robust CR1 SE/p as NaN (relying honestly on monthly Newey-West HAC SEs).
        u_codes, _ = pd.factorize(pair["station_id"])
        t_codes, _ = pd.factorize(pair["ym_city"])
        n_u = int(u_codes.max()) + 1
        n_t = int(t_codes.max()) + 1
        M = pair[["y_weather_norm", "treat_x_post"]].to_numpy(dtype=float).copy()
        u_cnt = np.bincount(u_codes, minlength=n_u).astype(float)
        t_cnt = np.bincount(t_codes, minlength=n_t).astype(float)
        for _ in range(30):
            prev = M.copy()
            for j in range(2):
                M[:, j] -= (np.bincount(u_codes, weights=M[:, j], minlength=n_u) / np.maximum(u_cnt, 1.0))[u_codes]
                M[:, j] -= (np.bincount(t_codes, weights=M[:, j], minlength=n_t) / np.maximum(t_cnt, 1.0))[t_codes]
            if float(np.max(np.abs(M - prev))) < 1e-9:
                break
        denom = float(M[:, 1] @ M[:, 1])
        tau_d = float((M[:, 1] @ M[:, 0]) / denom) if denom > 1e-12 else float("nan")
        se_d = float("nan")
        p_d = float("nan")

    # Webb 6-point WCR bootstrap (valid for n_clusters >= 4; NaN if too few clusters)
    p_webb, ci_lo, ci_hi = float("nan"), float("nan"), float("nan")
    if (n_in_ok + n_rg_ok) >= 4:
        try:
            wb = webb_wild_cluster_bootstrap_did(
                pair,
                y_col="y_weather_norm",
                treat_col="treat_x_post",
                unit_col="station_id",
                time_col="ym_city",
                n_boot=999,
                seed=2026,
            )
            p_webb = float(wb["p_webb_wcr"])
            ci_lo = float(wb["ci_low_webb"])
            ci_hi = float(wb["ci_high_webb"])
        except Exception:
            pass

    return {
        "tau_local_did_log": tau_d,
        "se_local_daily_cr1": se_d,
        "p_local_daily_cr1": p_d,
        "p_local_daily_webb_wcr": p_webb,
        "ci_low_webb_wcr_log": ci_lo,
        "ci_high_webb_wcr_log": ci_hi,
        "n_obs_daily": int(len(pair)),
    }


def _load_all_episode_station_panels() -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    """Load daily MERRA-2-enriched station panels for all core + expanded episodes plus Pan-EU donor pools."""
    uk_donors = ingest_uk_donors()
    fr_donors = ingest_fr_donors()
    nl_donors = ingest_nl_donors()
    eu_donors = _attach_no2_nox_ratio(ingest_eu_donors())
    wn_extra = _attach_no2_nox_ratio(ingest_western_northern_eu_extra_donors())

    uk_donors_pure = uk_donors[
        uk_donors["city"].isin(UK_DONOR_CITIES.keys())
        & (~uk_donors["city"].isin(UK_DEFRA_CAP_FLAGGED_CITIES))
    ].copy()
    nl_donors_urban = nl_donors[
        nl_donors["city"].isin(NL_DONOR_CITIES.keys())
        & (~nl_donors["city"].isin(NL_URBAN_EXCLUDED_CITIES))
        & (~nl_donors["city"].isin(NL_ROTTERDAM_RING_CITIES))
        & (nl_donors["site_class"].isin(["roadside_kerbside", "urban_background"]))
        & (pd.to_datetime(nl_donors["date"]) <= "2024-12-31")
    ].copy()

    common_cols = ["date", "city", "country", "station_id", "site_class", "no2_ug_m3", *DEFAULT_WEATHER_COLS]

    def _align(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["date"] = pd.to_datetime(out["date"])
        for c in common_cols:
            if c not in out.columns:
                out[c] = np.nan
        return out[common_cols]

    don_2025 = pd.concat([_align(uk_donors_pure), _align(eu_donors), _align(wn_extra)], ignore_index=True)
    don_2024 = pd.concat(
        [
            _align(uk_donors_pure[pd.to_datetime(uk_donors_pure["date"]) <= "2024-12-31"]),
            _align(fr_donors[pd.to_datetime(fr_donors["date"]) <= "2024-12-31"]),
            _align(nl_donors_urban),
            _align(eu_donors[pd.to_datetime(eu_donors["date"]) <= "2024-12-31"]),
            _align(wn_extra[pd.to_datetime(wn_extra["date"]) <= "2024-12-31"]),
        ],
        ignore_index=True,
    )

    # Core 3 cities daily panels (100% MERRA-2!)
    lon_mw = apply_audit_cleaning(pd.read_parquet(DATA_PROCESSED_DIR / "london_multiwave_panel.parquet"))
    aq_core = apply_audit_cleaning(pd.read_parquet(DATA_PROCESSED_DIR / "aq_weather_panel.parquet"))
    par_w = fetch_nasa_power_daily("paris_treated", lat=48.8566, lon=2.3522, start_date="2018-01-01", end_date="2024-12-31")
    ams_w = fetch_nasa_power_daily("amsterdam_treated", lat=52.3676, lon=4.9041, start_date="2019-01-01", end_date="2024-12-31")

    def _swap_w(df: pd.DataFrame, wdf: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        d["date"] = pd.to_datetime(d["date"])
        w = wdf.copy()
        w["date"] = pd.to_datetime(w["date"])
        d = d.drop(columns=[c for c in DEFAULT_WEATHER_COLS if c in d.columns], errors="ignore")
        return d.merge(w[["date", *DEFAULT_WEATHER_COLS]], on="date", how="inner")

    par_all = _swap_w(aq_core[aq_core["city"] == "paris"], par_w)
    ams_all = _swap_w(aq_core[(aq_core["city"] == "amsterdam") & (pd.to_datetime(aq_core["date"]) <= "2024-12-31")], ams_w)
    for df_c in (par_all, ams_all):
        if "site_class" not in df_c.columns and "station_type" in df_c.columns:
            df_c["site_class"] = df_c["station_type"].map(
                lambda x: "roadside_kerbside" if str(x).lower() == "traffic" else "urban_background"
            )

    # Expanded UK & EU treated + v2 extra inside/ring controls (if present)
    uk_caz = pd.read_parquet(DATA_RAW_DIR / "aq" / "treated_uk_caz_daily.parquet")
    eu_lez = pd.read_parquet(DATA_RAW_DIR / "aq" / "treated_eu_lez_daily.parquet")

    extra_parts_uk = [uk_caz]
    uk_ring_p = DATA_RAW_DIR / "aq" / "local_ring_controls_uk_v2.parquet"
    if uk_ring_p.exists():
        extra_parts_uk.append(pd.read_parquet(uk_ring_p))
    uk_combined = pd.concat(extra_parts_uk, ignore_index=True).drop_duplicates(subset=["city", "station_id", "date"])

    extra_parts_eu = [eu_lez]
    for fn in ("treated_lyon_extra_inside_v2.parquet", "local_ring_controls_eu_v2.parquet"):
        p = DATA_RAW_DIR / "aq" / fn
        if p.exists():
            extra_parts_eu.append(pd.read_parquet(p))
    eu_combined = pd.concat(extra_parts_eu, ignore_index=True).drop_duplicates(subset=["city", "station_id", "date"])

    city_panels: dict[str, pd.DataFrame] = {
        "london": lon_mw,
        "paris": par_all,
        "amsterdam": ams_all,
    }
    for cid, grp in uk_combined.groupby("city"):
        city_panels[str(cid)] = grp.copy()
    for cid, grp in eu_combined.groupby("city"):
        city_panels[str(cid)] = grp.copy()
    return city_panels, don_2024, don_2025


def select_inside_station_ids(
    st_meta: pd.DataFrame,
    inside_wave_zone: str | None = None,
    exclude_wave_zones: tuple[str, ...] = (),
) -> set[str]:
    """Select strictly newly treated inside-polygon station IDs for an episode.

    For cumulative London ULEZ waves (Wave 2 Inner, Wave 3 Outer), `signed_dist_m <= 0`
    on cumulative statutory polygons includes already-treated earlier-wave core stations
    (`central_2019` in Wave 2; `central_2019` and `inner_2021` in Wave 3). Passing
    `inside_wave_zone` / `exclude_wave_zones` restricts inside stations strictly to the
    newly treated zone, matching `src/staggered_lez_sdid.py` and `src/london_multiwave.py`.
    """
    mask = st_meta["signed_dist_m"] <= 0.0
    if "wave_zone" in st_meta.columns:
        wz = st_meta["wave_zone"].astype(str)
        if exclude_wave_zones:
            mask = mask & (~wz.isin(set(exclude_wave_zones)))
        if inside_wave_zone is not None:
            mask = mask & (wz == str(inside_wave_zone))
    return set(st_meta.loc[mask, "station_id"].unique())


def run_multicity_spatial_bias() -> pd.DataFrame:
    """Run paired Local Donut DiD vs. External SDID & exact Proposition 1 closure across 15+ European episodes."""
    tags = load_all_station_polygon_tags()
    city_panels, don_2024, don_2025 = _load_all_episode_station_panels()

    episodes: list[dict[str, Any]] = [
        # Core 3 cities (5 episodes)
        {
            "episode_id": "london_wave1_central", "city": "london", "tag_zone_id": "london_wave1_central",
            "country": "GB", "panel_key": "london", "enforcement_date": "2019-04-08", "pre_cutoff": "2019-04-01",
            "win_start": "2018-01-01", "win_end": "2020-02-29", "exclude_months": (), "use_2025_donors": False,
            "inside_wave_zone": "central_2019", "exclude_wave_zones": (),
        },
        {
            "episode_id": "london_wave2_inner", "city": "london", "tag_zone_id": "london_wave2_inner",
            "country": "GB", "panel_key": "london", "enforcement_date": "2021-10-25", "pre_cutoff": "2021-10-01",
            "win_start": "2020-07-01", "win_end": "2023-08-28", "exclude_months": (), "use_2025_donors": False,
            "inside_wave_zone": "inner_2021", "exclude_wave_zones": ("central_2019",),
        },
        {
            "episode_id": "london_wave3_outer", "city": "london", "tag_zone_id": "london_wave3_outer",
            "country": "GB", "panel_key": "london", "enforcement_date": "2023-08-29", "pre_cutoff": "2022-11-01",
            "win_start": "2021-11-01", "win_end": "2025-09-30", "exclude_months": W3_ANTIC, "use_2025_donors": True,
            "inside_wave_zone": "outer_2023", "exclude_wave_zones": ("central_2019", "inner_2021"),
        },
        {
            "episode_id": "paris_critair4_2021", "city": "paris", "tag_zone_id": "paris_a86_full",
            "country": "FR", "panel_key": "paris", "enforcement_date": "2021-06-01", "pre_cutoff": "2021-06-01",
            "win_start": "2018-01-01", "win_end": "2023-12-31", "exclude_months": (), "use_2025_donors": False,
        },
        {
            "episode_id": "amsterdam_euro6_2022", "city": "amsterdam", "tag_zone_id": "amsterdam_euro6_2022",
            "country": "NL", "panel_key": "amsterdam", "enforcement_date": "2022-01-01", "pre_cutoff": "2022-01-01",
            "win_start": "2019-01-01", "win_end": "2024-12-31", "exclude_months": (), "use_2025_donors": False,
        },
        # Expanded UK CAZs / LEZs
        {
            "episode_id": "caz_birmingham", "city": "birmingham", "tag_zone_id": "caz_birmingham",
            "country": "GB", "panel_key": "caz_birmingham", "enforcement_date": "2021-06-01", "pre_cutoff": "2021-06-01",
            "win_start": "2020-05-01", "win_end": "2024-12-31", "exclude_months": (), "use_2025_donors": False,
        },
        {
            "episode_id": "caz_portsmouth", "city": "portsmouth", "tag_zone_id": "caz_portsmouth",
            "country": "GB", "panel_key": "caz_portsmouth", "enforcement_date": "2021-11-29", "pre_cutoff": "2021-11-01",
            "win_start": "2019-01-01", "win_end": "2024-12-31",
            "exclude_months": (
                "2020-03", "2020-04", "2020-05", "2020-06", "2020-07", "2020-08", "2020-09",
                "2020-10", "2020-11", "2020-12", "2021-01", "2021-02", "2021-03", "2021-04",
                "2024-02",
            ),
            "use_2025_donors": False,
        },
        {
            "episode_id": "caz_bristol", "city": "bristol", "tag_zone_id": "caz_bristol",
            "country": "GB", "panel_key": "caz_bristol", "enforcement_date": "2022-11-28", "pre_cutoff": "2022-11-01",
            "win_start": "2020-07-01", "win_end": "2025-09-30", "exclude_months": (), "use_2025_donors": True,
        },
        {
            "episode_id": "caz_tyneside", "city": "tyneside", "tag_zone_id": "caz_tyneside",
            "country": "GB", "panel_key": "caz_tyneside", "enforcement_date": "2023-01-30", "pre_cutoff": "2023-01-01",
            "win_start": "2020-07-01", "win_end": "2025-09-30", "exclude_months": (), "use_2025_donors": True,
        },
        {
            "episode_id": "caz_sheffield", "city": "sheffield", "tag_zone_id": "caz_sheffield",
            "country": "GB", "panel_key": "caz_sheffield", "enforcement_date": "2023-02-27", "pre_cutoff": "2023-02-01",
            "win_start": "2021-10-01", "win_end": "2025-09-30",
            "exclude_months": ("2024-02", "2024-03", "2024-04"),
            "use_2025_donors": True,
        },
        {
            "episode_id": "lez_glasgow", "city": "glasgow", "tag_zone_id": "lez_glasgow",
            "country": "GB", "panel_key": "lez_glasgow", "enforcement_date": "2023-06-01", "pre_cutoff": "2023-06-01",
            "win_start": "2020-07-01", "win_end": "2025-09-30", "exclude_months": (), "use_2025_donors": True,
        },
        # Expanded Continental EU LEZs (Madrid M-30 truncated strictly <= 2023-12-31 )
        {
            "episode_id": "lez_antwerp", "city": "antwerp", "tag_zone_id": "lez_antwerp",
            "country": "BE", "panel_key": "lez_antwerp", "enforcement_date": "2020-01-01", "pre_cutoff": "2020-01-01",
            "win_start": "2018-01-01", "win_end": "2022-12-31", "exclude_months": (), "use_2025_donors": False,
        },
        {
            "episode_id": "lez_ghent", "city": "ghent", "tag_zone_id": "lez_ghent",
            "country": "BE", "panel_key": "lez_ghent", "enforcement_date": "2020-01-01", "pre_cutoff": "2020-01-01",
            "win_start": "2018-01-01", "win_end": "2022-12-31", "exclude_months": (), "use_2025_donors": False,
        },
        {
            "episode_id": "lez_brussels", "city": "brussels", "tag_zone_id": "lez_brussels",
            "country": "BE", "panel_key": "lez_brussels", "enforcement_date": "2022-01-01", "pre_cutoff": "2022-01-01",
            "win_start": "2019-01-01", "win_end": "2024-12-31", "exclude_months": (), "use_2025_donors": False,
        },
        {
            "episode_id": "lez_lyon", "city": "lyon", "tag_zone_id": "lez_lyon",
            "country": "FR", "panel_key": "lez_lyon", "enforcement_date": "2022-09-01", "pre_cutoff": "2022-09-01",
            "win_start": "2020-07-01", "win_end": "2024-12-31", "exclude_months": (), "use_2025_donors": False,
        },
        {
            "episode_id": "lez_madrid_central_2018", "city": "madrid", "tag_zone_id": "lez_madrid_central_2018",
            "country": "ES", "panel_key": "lez_madrid", "enforcement_date": "2018-11-30", "pre_cutoff": "2018-11-01",
            "win_start": "2018-01-01", "win_end": "2020-02-29", "exclude_months": (), "use_2025_donors": False,
        },
        {
            "episode_id": "lez_madrid", "city": "madrid", "tag_zone_id": "lez_madrid",
            "country": "ES", "panel_key": "lez_madrid", "enforcement_date": "2022-01-01", "pre_cutoff": "2022-01-01",
            "win_start": "2019-01-01", "win_end": MADRID_M30_CUTOFF, "exclude_months": (), "use_2025_donors": False,
        },
    ]

    ring_defs: list[tuple[str, float, float]] = [
        ("ring_4_15km", 4000.0, 15000.0),
        ("ring_2_15km", 2000.0, 15000.0),
        ("ring_0_15km_naive", 0.0, 15000.0),
    ]

    donor_norm_cache: dict[tuple[Any, ...], pd.DataFrame] = {}
    rows: list[dict[str, Any]] = []

    print(f"[multicity_spatial_bias] Evaluating {len(episodes)} European policy episodes across 3 local ring definitions...", flush=True)
    for ep in episodes:
        eid = ep["episode_id"]
        pk = ep["panel_key"]
        if pk not in city_panels:
            continue
        df_city = city_panels[pk].copy()
        df_city["date"] = pd.to_datetime(df_city["date"])
        # Match station tags on raw_station_code
        tz = tags[tags["zone_id"] == ep["tag_zone_id"]].copy()
        if tz.empty:
            continue
        code_col = "raw_station_code" if "raw_station_code" in df_city.columns else None
        if code_col is None:
            df_city["raw_station_code"] = df_city["station_id"].astype(str).str.split("_").str[-1]
        df_city = df_city.drop(
            columns=["inside_polygon", "signed_dist_m", "signed_dist_km", "ring_band"],
            errors="ignore",
        ).merge(
            tz[["raw_station_code", "inside_polygon", "signed_dist_m", "signed_dist_km", "ring_band"]],
            on="raw_station_code",
            how="inner",
        )
        # Keep urban roadside/background monitors (exclude industrial/rural when tagged)
        if "site_class" in df_city.columns:
            df_city = df_city[df_city["site_class"].isin(["roadside_kerbside", "urban_background"])].copy()
        # Exclude already-treated earlier-wave core stations for cumulative London ULEZ expansions
        excl_wz = tuple(ep.get("exclude_wave_zones", ()))
        if excl_wz and "wave_zone" in df_city.columns:
            df_city = df_city[~df_city["wave_zone"].astype(str).isin(set(excl_wz))].copy()
        if df_city.empty:
            continue

        ws, we = ep["win_start"], ep["win_end"]
        enf, pre_c = ep["enforcement_date"], ep["pre_cutoff"]
        excl = ep["exclude_months"]
        req_m = tuple(_expected_months(ws, we, enf, exclude_months=excl))
        enf_ym = pd.Timestamp(enf).to_period("M").strftime("%Y-%m")

        # Weather-normalize all stations in this city on identical monthly grid (log scale)
        st_m = _weather_normalize_station_monthly(
            df=df_city.assign(city=eid),
            pollutant="no2_ug_m3",
            pre_cutoff_date=pre_c,
            win_start=ws,
            win_end=we,
            required_months=req_m,
            log_scale=True,
            site_class_filter=None,
            strict_100pct_balance=True,
            max_workers=4,
        )
        if st_m.empty:
            continue
        st_meta_cols = ["signed_dist_m", "inside_polygon"]
        if "wave_zone" in df_city.columns:
            st_meta_cols.append("wave_zone")
        st_dist = df_city.drop_duplicates("station_id").set_index("station_id")[st_meta_cols]
        st_m = st_m.merge(st_dist, left_on="station_id", right_index=True, how="left")

        in_sids = select_inside_station_ids(
            st_m,
            inside_wave_zone=ep.get("inside_wave_zone"),
            exclude_wave_zones=excl_wz,
        )
        if not in_sids:
            continue

        # External donor monthly log matrix on identical (ws, we, pre_c, req_m)
        don_df = don_2025 if ep["use_2025_donors"] else don_2024
        dk = (ep["use_2025_donors"], pre_c, ws, we, req_m)
        if dk not in donor_norm_cache:
            donor_norm_cache[dk] = _weather_normalize_station_monthly(
                df=don_df,
                pollutant="no2_ug_m3",
                pre_cutoff_date=pre_c,
                win_start=ws,
                win_end=we,
                required_months=req_m,
                log_scale=True,
                site_class_filter=None,
                strict_100pct_balance=True,
                max_workers=12,
            )
        dn_st = donor_norm_cache[dk]
        if dn_st.empty:
            continue
        dn_city_m = dn_st.groupby(["city", "ym"], as_index=False)["y_wn"].mean()

        # Inside-zone monthly mean
        in_m = (
            st_m[st_m["station_id"].isin(in_sids)]
            .groupby("ym", as_index=False)["y_wn"]
            .mean()
            .assign(city=eid)
        )
        b_in = _build_balanced_matrix(in_m, eid, dn_city_m, enf, exclude_months=excl, require_full_balance=True)
        if b_in is None:
            continue
        Y_co, y_in, d_names, months, t_pre = b_in
        dn_n_st_map = dn_st.groupby("city")["station_id"].nunique().to_dict()
        co_n_st = np.array([float(dn_n_st_map.get(d, 1)) for d in d_names], dtype=float)
        sd_in = run_sdid_inference(
            Y_co, y_in, t_pre=t_pre, k_match=min(5, len(d_names)),
            n_stations_tr=float(len(in_sids)), n_stations_co=co_n_st,
        )

        for ring_lbl, lo_m, hi_m in ring_defs:
            rg_sids = set(
                st_m.loc[(st_m["signed_dist_m"] > lo_m) & (st_m["signed_dist_m"] <= hi_m), "station_id"].unique()
            )
            if not rg_sids:
                continue

            rg_m = (
                st_m[st_m["station_id"].isin(rg_sids)]
                .groupby("ym", as_index=False)["y_wn"]
                .mean()
                .set_index("ym")
                .loc[months, "y_wn"]
                .to_numpy(dtype=float)
            )
            if not np.all(np.isfinite(rg_m)):
                continue

            # Exact Proposition 1 decomposition 
            prop1 = compute_prop1_exact_decomposition(y_in=y_in, y_ring=rg_m, Y_co=Y_co, t_pre=t_pre)
            sd_rg = run_sdid_inference(
                Y_co, rg_m, t_pre=t_pre, k_match=min(5, len(d_names)),
                n_stations_tr=float(len(rg_sids)), n_stations_co=co_n_st,
            )

            # Daily local DiD + Webb WCR
            daily_loc = _daily_local_did_log(
                daily_df=df_city,
                in_ids=in_sids,
                ring_ids=rg_sids,
                pre_cutoff=pre_c,
                enf_date=enf,
                win_start=ws,
                win_end=we,
                exclude_months=excl,
            )

            # Monthly Newey-West HAC SE (essential when n_inside==1 or n_ring==1!)
            se_nw, p_nw = _monthly_newey_west_se(y_in - rg_m, t_pre=t_pre, maxlags=3)
            p_ct = _control_only_conley_taber_pvalue(st_m, in_sids, rg_sids, enf_ym, prop1["tau_local_did_monthly_log"])

            small_n_flag = bool(len(in_sids) <= 1 or len(rg_sids) <= 1)
            ring_contam_flag = bool(sd_rg.p_fp_perm < 0.10 or abs(prop1["tau_sdid_ring_shared_w_log"]) >= 0.03)
            bias_monthly = prop1["tau_local_did_monthly_log"] - prop1["tau_sdid_in_log"]

            rows.append(
                {
                    "episode_id": eid,
                    "city": ep["city"],
                    "country": ep["country"],
                    "ring_def": ring_lbl,
                    "enforcement_date": enf,
                    "pre_cutoff": pre_c,
                    "win_start": ws,
                    "win_end": we,
                    "exclude_months": ";".join(excl),
                    "n_inside": int(len(in_sids)),
                    "n_ring": int(len(rg_sids)),
                    "n_donors": int(len(d_names)),
                    "t_pre_months": int(t_pre),
                    "t_post_months": int(len(months) - t_pre),
                    # exact Proposition 1 closing legs (monthly log):
                    "tau_sdid_in_log": prop1["tau_sdid_in_log"],
                    "pct_sdid_in": float(100.0 * (np.exp(prop1["tau_sdid_in_log"]) - 1.0)),
                    "se_fp_in_log": float(sd_in.se_fp),
                    "p_fp_perm_in_log": float(sd_in.p_fp_perm),
                    "tau_local_did_log": daily_loc["tau_local_did_log"],
                    "pct_local_did_daily": float(100.0 * (np.exp(daily_loc["tau_local_did_log"]) - 1.0))
                    if np.isfinite(daily_loc["tau_local_did_log"])
                    else float("nan"),
                    "se_local_daily_cr1": daily_loc["se_local_daily_cr1"],
                    "p_local_daily_cr1": daily_loc["p_local_daily_cr1"],
                    "p_local_daily_webb_wcr": daily_loc["p_local_daily_webb_wcr"],
                    "ci_low_webb_wcr_log": daily_loc["ci_low_webb_wcr_log"],
                    "ci_high_webb_wcr_log": daily_loc["ci_high_webb_wcr_log"],
                    "tau_local_did_monthly_log": prop1["tau_local_did_monthly_log"],
                    "pct_local_did_monthly": float(100.0 * (np.exp(prop1["tau_local_did_monthly_log"]) - 1.0)),
                    "se_local_monthly_nw_hac": se_nw,
                    "p_local_monthly_nw_hac": p_nw,
                    "p_local_conley_taber_ctrl": p_ct,
                    "tau_sdid_ring_shared_w_log": prop1["tau_sdid_ring_shared_w_log"],
                    "pct_sdid_ring_shared_w": float(100.0 * (np.exp(prop1["tau_sdid_ring_shared_w_log"]) - 1.0)),
                    "tau_sdid_ring_own_log": prop1["tau_sdid_ring_own_log"],
                    "pct_sdid_ring_own": float(100.0 * (np.exp(prop1["tau_sdid_ring_own_log"]) - 1.0)),
                    "se_fp_ring_own_log": float(sd_rg.se_fp),
                    "p_fp_perm_ring_own_log": float(sd_rg.p_fp_perm),
                    "time_weight_wedge_log": prop1["time_weight_wedge_log"],
                    "counterfactual_weight_wedge_log": prop1["counterfactual_weight_wedge_log"],
                    "spatial_bias_local_minus_sdid_log": float(bias_monthly),
                    "prop1_closure_residual": prop1["prop1_closure_residual"],
                    "ring_contamination_flag": ring_contam_flag,
                    "small_n_local_flag": small_n_flag,
                    "n_obs_daily": int(daily_loc["n_obs_daily"]),
                }
            )

    out_df = pd.DataFrame(rows)
    if out_df.empty:
        raise RuntimeError("No qualifying multi-city spatial bias episodes found.")

    # Verify exact 1e-12 closure across EVERY row!
    max_res = float(
        (
            (out_df["tau_local_did_monthly_log"] - out_df["tau_sdid_in_log"])
            - (-out_df["tau_sdid_ring_shared_w_log"] + out_df["time_weight_wedge_log"])
        )
        .abs()
        .max()
    )
    assert max_res <= 1e-12, f"closure failed: max residual = {max_res:.3e}"
    # Verify Madrid M-30 cutoff parity
    mad_rows = out_df[out_df["episode_id"] == "lez_madrid"]
    assert (mad_rows["win_end"] <= MADRID_M30_CUTOFF).all(), "violation: Madrid M-30 exceeds 2023-12-31"

    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUTPUT_TABLES_DIR / "spatial_control_bias_multicity.csv"
    out_df.to_csv(out_csv, index=False)
    print(
        f"[multicity_spatial_bias] Saved {out_csv.name}: {len(out_df)} rows across "
        f"{out_df['episode_id'].nunique()} episodes / {out_df['city'].nunique()} cities "
        f"(max Prop. 1 closure residual = {max_res:.2e}).",
        flush=True,
    )
    return out_df


def main() -> None:
    df = run_multicity_spatial_bias()
    sub = df[df["ring_def"] == "ring_2_15km"]
    print("\n=== MULTI-CITY SPATIAL CONTROL BIAS (ring_2_15km, EXACT PROP. 1 CLOSURE) ===")
    print(
        sub[
            [
                "episode_id", "city", "n_inside", "n_ring",
                "pct_sdid_in", "pct_local_did_monthly",
                "pct_sdid_ring_shared_w", "time_weight_wedge_log",
                "ring_contamination_flag", "small_n_local_flag",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
