"""Stage 1 temporal-block cross-fitted meteorological normalization (Milestone M4).

  - The weather model E[Y | W] is fitted ONLY on days before the first treated day, the same rule
    `sdid_inference.normalize_station_pre_only_dml` applies on the cross-city path. Fitting it on
    pre- and post-launch days together lets part of the policy effect into the weather prediction
    and returned a known step inflated by 1.1-1.4x .
  - Pre-launch days are predicted out of fold: strictly contiguous 30-day temporal blocks
    (NEVER random K-fold!) with a +/-5-day synoptic embargo between train and test blocks.
  - Treated days are predicted by the average of the fold models, none of which saw them.
  - Regularized LightGBM nuisance learner; Newey-West (HAC) standard errors for serial correlation.
  - Weather-normalized daily series: Y_wn(t) = Y(t) - g_hat(W_t) + mean_pre, so the post-minus-pre
    contrast of Y_wn equals the reported Stage 1 coefficient.

Usage:
    .venv/bin/python -m src.stage1_dml
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.api as sm
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_PROCESSED_DIR = REPO_ROOT / "data" / "processed"
OUTPUT_TABLES_DIR = REPO_ROOT / "outputs" / "tables"

# 8 100%-complete Public Domain NASA POWER MERRA-2 meteorological covariates + calendar harmonics.
# Complete hypsometric MERRA-2 BLH (`blh_merra2_m`, 0% NaNs) and diurnal wind persistence `R`
# are audited separately in `outputs/tables/blh_weather_invariance.csv`.
DEFAULT_WEATHER_COLS: tuple[str, ...] = (
    "temp_c",
    "wind_speed_ms",
    "wind_dir_sin",
    "wind_dir_cos",
    "precip_mm",
    "rel_humidity_pct",
    "pressure_hpa",
    "solar_rad_mj",
    "day_of_week",
    "day_of_year_sin",
    "day_of_year_cos",
    "is_weekend",
)

# Verified data-auditor exclusions (#12): severe outages spanning policy dates or relocations
AUDIT_EXCLUDED_STATIONS: frozenset[str] = frozenset(
    {
        "london_WA9",    # 723d gap spanning announcement + enforcement
        "london_CD1",    # 618d gap, seasonal w/s=0.609, pre-jump z=+7.32
        "london_CR7",    # 304d gap spanning announcement
        "paris_FR04150", # 671d gap offline across Crit'Air 4 enforcement + 2022
        "paris_FR04012", # 571d gap, 0 days in 2019
        "paris_FR04055", # Commissioned 2019-10-04 replacing relocated FR04143
    }
)


# Strict pre-ZES truncation date for Amsterdam 2022 Euro 6 LEZ evaluation:
# excludes Jan 1, 2025 Dutch ZES + Euro 5+ diesel-car ban rows everywhere.
AMSTERDAM_MAX_DATE = "2024-12-31"

# Legacy pooled-DML columns from superseded Dec 21 runs that MUST NEVER reappear
# in pre-launch-only `stage1_weather_normalized_daily.parquet`.
LEGACY_POOLED_DML_COLS: frozenset[str] = frozenset(
    {
        "l_hat",
        "m_hat_is_post",
        "m_hat_is_anticipation",
    }
)


def truncate_amsterdam_panel(
    df: pd.DataFrame,
    max_date: str = AMSTERDAM_MAX_DATE,
    date_col: str = "date",
) -> tuple[pd.DataFrame, int]:
    """Exclude Amsterdam observations strictly after `max_date` (default 2024-12-31)."""
    out = df.copy()
    if date_col not in out.columns:
        return out, 0
    out[date_col] = pd.to_datetime(out[date_col])
    if "city" not in out.columns:
        return out, 0
    mask = (out["city"] == "amsterdam") & (out[date_col] > pd.Timestamp(max_date))
    n_dropped = int(mask.sum())
    if n_dropped > 0:
        out = out[~mask].copy()
    return out, n_dropped


def validate_stage1_daily_schema(
    df: pd.DataFrame,
    max_amsterdam_date: str = AMSTERDAM_MAX_DATE,
    source: str = "stage1_weather_normalized_daily.parquet",
) -> pd.DataFrame:
    """Assert Stage 1 daily parquet uses strictly pre-launch-only schema and Amsterdam <= 2024-12-31."""
    bad_cols = sorted(
        c for c in df.columns if c in LEGACY_POOLED_DML_COLS or str(c).startswith("m_hat_")
    )
    if bad_cols:
        raise ValueError(
            f"{source} contains legacy pooled-DML column(s) {bad_cols}. "
            "Regenerate via `python -m src.stage1_dml` (pre-launch-only)."
        )
    req_cols = {"date", "y_raw", "g_hat", "y_weather_norm"}
    missing = sorted(req_cols - set(df.columns))
    if missing:
        raise ValueError(f"{source} missing required pre-launch-only column(s): {missing}.")
    if "city" in df.columns:
        ams = df[df["city"] == "amsterdam"]
        if not ams.empty:
            ams_max = pd.to_datetime(ams["date"]).max()
            if ams_max > pd.Timestamp(max_amsterdam_date):
                raise ValueError(
                    f"{source} contains Amsterdam rows past {max_amsterdam_date} "
                    f"(max_date={ams_max.date()}); violates pre-ZES truncation."
                )
    return df


def apply_audit_cleaning(
    panel: pd.DataFrame,
    extra_exclude: set[str] | None = None,
) -> pd.DataFrame:
    """Apply independent data-auditor (#12) station exclusions and sensor-spike masks."""
    out = panel.copy()
    out["date"] = pd.to_datetime(out["date"])
    excl = set(AUDIT_EXCLUDED_STATIONS) | (extra_exclude or set())
    out = out[~out["station_id"].isin(excl)].copy()

    # Mask verified sensor drift / post-outage spikes (#12 item 3)
    mask_zv2 = (
        (out["station_id"] == "london_ZV2")
        & (out["date"] >= "2024-01-15")
        & (out["date"] <= "2024-01-20")
    )
    mask_sk8 = (out["station_id"] == "london_SK8") & (out["date"] == "2021-09-08")
    if "no2_ug_m3" in out.columns:
        out.loc[mask_zv2 | mask_sk8, "no2_ug_m3"] = np.nan
    return out


class ContiguousTemporalBlockSplitter:
    """Strictly contiguous temporal-block cross-fitter with synoptic embargo buffer.

    Partitions dates into contiguous blocks of `block_days` (default 30 days), assigns each
    contiguous block atomically to one of `n_folds` folds (`block_id % n_folds`), and
    purges training observations within `embargo_days` of any test observation to prevent
    short-range synoptic meteorological autocorrelation leakage across block boundaries.
    """

    def __init__(
        self,
        block_days: int = 30,
        n_folds: int = 5,
        embargo_days: int = 5,
    ) -> None:
        if block_days < 1:
            raise ValueError("block_days must be >= 1")
        if n_folds < 2:
            raise ValueError("n_folds must be >= 2")
        if embargo_days < 0:
            raise ValueError("embargo_days must be >= 0")
        self.block_days = block_days
        self.n_folds = n_folds
        self.embargo_days = embargo_days

    def get_block_ids(self, dates: Sequence[Any] | pd.Series | np.ndarray) -> np.ndarray:
        """Assign each observation to its contiguous `block_days` block ID."""
        dt = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
        day_offsets = (dt - dt.min()).dt.days.to_numpy(dtype=np.int64)
        return day_offsets // self.block_days

    def split(
        self,
        dates: Sequence[Any] | pd.Series | np.ndarray,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Yield (train_idx, test_idx) arrays with zero block overlap and strict embargo."""
        dt = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
        day_offsets = (dt - dt.min()).dt.days.to_numpy(dtype=np.int64)
        block_ids = day_offsets // self.block_days
        fold_ids = block_ids % self.n_folds

        n = len(dt)
        all_idx = np.arange(n, dtype=np.int64)
        splits: list[tuple[np.ndarray, np.ndarray]] = []

        for f in range(self.n_folds):
            test_mask = fold_ids == f
            if not np.any(test_mask):
                continue
            test_idx = all_idx[test_mask]
            if self.embargo_days > 0:
                test_days = np.unique(day_offsets[test_mask])
                # Compute min distance from every day to any test day via searchsorted
                pos = np.searchsorted(test_days, day_offsets)
                dist_right = np.where(
                    pos < len(test_days),
                    np.abs(test_days[np.minimum(pos, len(test_days) - 1)] - day_offsets),
                    np.iinfo(np.int64).max,
                )
                dist_left = np.where(
                    pos > 0,
                    np.abs(day_offsets - test_days[np.maximum(pos - 1, 0)]),
                    np.iinfo(np.int64).max,
                )
                min_dist = np.minimum(dist_left, dist_right)
                train_mask = (~test_mask) & (min_dist > self.embargo_days)
            else:
                train_mask = ~test_mask

            train_idx = all_idx[train_mask]
            if len(train_idx) == 0:
                raise ValueError(
                    f"Fold {f} has empty training set; reduce embargo_days or block_days."
                )
            splits.append((train_idx, test_idx))
        return splits


# Fewest pre-launch days a station needs before a weather model can be fitted to it at all.
# Individual analyses apply their own, stricter coverage gates.
MIN_PRE_DAYS = 40


@dataclass
class StationDmlResult:
    """Outputs of Stage 1 weather normalization for a single monitoring station.

    `r2_outcome_oof` is the out-of-fold weather R^2 on pre-launch days.
    """

    params: dict[str, float]
    se_hac: dict[str, float]
    pvalues_hac: dict[str, float]
    ci_low: dict[str, float]
    ci_high: dict[str, float]
    n_obs: int
    n_blocks: int
    r2_outcome_oof: float
    daily_series: pd.DataFrame


def _make_lgbm(random_state: int = 42, n_samples: int = 500) -> lgb.LGBMRegressor:
    min_child = max(10, min(25, n_samples // 30))
    return lgb.LGBMRegressor(
        n_estimators=150,
        learning_rate=0.05,
        num_leaves=15,
        max_depth=5,
        min_child_samples=min_child,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=random_state,
        verbosity=-1,
        n_jobs=1,
    )


def estimate_station_dml(
    df: pd.DataFrame,
    y_col: str,
    treatment_cols: Sequence[str],
    weather_cols: Sequence[str],
    date_col: str = "date",
    block_days: int = 30,
    n_folds: int = 5,
    embargo_days: int = 5,
    hac_maxlags: int = 14,
    random_state: int = 42,
) -> StationDmlResult:
    """Estimate weather-adjusted treatment shift(s) from a weather model fitted before treatment.

    Parameters
    ----------
    df:
        Single-station daily DataFrame sorted by date (missing outcome rows are dropped).
    y_col:
        Target air quality column (e.g. `no2_ug_m3`).
    treatment_cols:
        Binary treatment indicator columns (e.g. `["is_post"]` or `["is_anticipation", "is_post"]`).
        Only days before the first day on which any of them is on count as pre-launch.
    weather_cols:
        Meteorological and calendar seasonality covariates (must exclude linear year/date trends).
    """
    avail_weather = [c for c in weather_cols if c in df.columns and df[c].notna().mean() > 0.5]
    if not avail_weather:
        raise ValueError("No valid weather covariates found in DataFrame.")

    cols_needed = [date_col, y_col, *treatment_cols, *avail_weather]
    work = df[cols_needed].dropna(subset=[date_col, y_col, *treatment_cols]).copy()
    work[date_col] = pd.to_datetime(work[date_col])
    work = work.sort_values(date_col).reset_index(drop=True)

    n = len(work)
    if n < 120:
        raise ValueError(f"Insufficient observations for weather normalization: n={n} < 120")

    y = work[y_col].to_numpy(dtype=float)
    D_mat = work[list(treatment_cols)].to_numpy(dtype=float)
    W_raw = work[avail_weather].to_numpy(dtype=float)

    treated = np.any(D_mat != 0.0, axis=1)
    if not treated.any():
        raise ValueError("No treated days in window.")
    pre_mask = (work[date_col] < work.loc[treated, date_col].min()).to_numpy()
    n_pre = int(pre_mask.sum())
    if n_pre < MIN_PRE_DAYS:
        raise ValueError(f"Insufficient pre-launch days: n_pre={n_pre} < {MIN_PRE_DAYS}")

    pre_idx = np.flatnonzero(pre_mask)
    later_idx = np.flatnonzero(~pre_mask)
    pre_dates = work.loc[pre_mask, date_col]
    splitter = ContiguousTemporalBlockSplitter(
        block_days=block_days, n_folds=n_folds, embargo_days=embargo_days
    )
    g_hat = np.full(n, np.nan, dtype=float)
    later_preds: list[np.ndarray] = []

    for fold_i, (tr_pos, te_pos) in enumerate(splitter.split(pre_dates)):
        tr_idx, te_idx = pre_idx[tr_pos], pre_idx[te_pos]
        # Fold-local median imputation (prevents any distributional leakage across blocks)
        col_meds = np.nanmedian(W_raw[tr_idx], axis=0)
        col_meds = np.where(np.isfinite(col_meds), col_meds, 0.0)
        W = np.where(np.isnan(W_raw), col_meds, W_raw)

        model_y = _make_lgbm(random_state=random_state + fold_i, n_samples=len(tr_idx))
        model_y.fit(W[tr_idx], y[tr_idx])
        g_hat[te_idx] = model_y.predict(W[te_idx])
        later_preds.append(model_y.predict(W[later_idx]))

    g_hat[later_idx] = np.mean(later_preds, axis=0)
    resid = y - g_hat

    # Phase means of the weather-adjusted residual relative to pre-launch days, with Newey-West HAC
    # standard errors (lags index consecutive valid observation rows in sorted time order). Days
    # after launch that belong to no phase get their own mean so they never enter the baseline.
    X_reg = np.column_stack([np.ones(n), D_mat])
    unassigned = ~pre_mask & ~treated
    if unassigned.any():
        X_reg = np.column_stack([X_reg, unassigned.astype(float)])
    ols_hac = sm.OLS(resid, X_reg).fit(cov_type="HAC", cov_kwds={"maxlags": hac_maxlags})

    params: dict[str, float] = {}
    se_hac: dict[str, float] = {}
    pvalues_hac: dict[str, float] = {}
    ci_low: dict[str, float] = {}
    ci_high: dict[str, float] = {}
    for j, col in enumerate(treatment_cols):
        idx = j + 1  # index 0 is constant
        est = float(ols_hac.params[idx])
        se = float(ols_hac.bse[idx])
        params[col] = est
        se_hac[col] = se
        pvalues_hac[col] = float(ols_hac.pvalues[idx])
        ci_low[col] = est - 1.96 * se
        ci_high[col] = est + 1.96 * se

    var_y = float(np.var(y[pre_mask]))
    r2_y = float(1.0 - np.var(resid[pre_mask]) / var_y) if var_y > 1e-12 else 0.0

    # Weather-normalized daily series, centred so its pre-launch mean equals the observed one.
    y_wn = resid - float(np.mean(resid[pre_mask])) + float(np.mean(y[pre_mask]))
    block_ids = splitter.get_block_ids(work[date_col])
    out_daily = pd.DataFrame(
        {
            date_col: work[date_col],
            "y_raw": y,
            "g_hat": g_hat,
            "y_weather_norm": y_wn,
            "block_id": block_ids,
        }
    )
    for j, col in enumerate(treatment_cols):
        out_daily[col] = D_mat[:, j]

    return StationDmlResult(
        params=params,
        se_hac=se_hac,
        pvalues_hac=pvalues_hac,
        ci_low=ci_low,
        ci_high=ci_high,
        n_obs=n,
        n_blocks=int(len(np.unique(block_ids))),
        r2_outcome_oof=r2_y,
        daily_series=out_daily,
    )


def run_stage1_all_cities(
    panel_path: Path = DATA_PROCESSED_DIR / "aq_weather_panel.parquet",
    config_path: Path = REPO_ROOT / "config" / "cities.yaml",
    exclude_stations: set[str] | None = None,
    pollutant_col: str = "no2_ug_m3",
    block_days: int = 30,
    n_folds: int = 5,
    embargo_days: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Stage 1 temporal-block DML across all balanced stations in primary cities."""
    cfg = yaml.safe_load(config_path.read_text())["cities"]
    panel = apply_audit_cleaning(pd.read_parquet(panel_path), extra_exclude=exclude_stations)
    panel, n_ams_trunc = truncate_amsterdam_panel(panel, max_date=AMSTERDAM_MAX_DATE)
    if n_ams_trunc > 0:
        print(
            f"[stage1] Truncated Amsterdam strictly at {AMSTERDAM_MAX_DATE}: "
            f"excluded {n_ams_trunc:,} post-2025-01-01 ZES station-days."
        )
    inv_path = OUTPUT_TABLES_DIR / "station_inventory.csv"
    eligible_ids: set[str] | None = None
    if inv_path.exists():
        inv_df = pd.read_csv(inv_path)
        eligible_ids = set(
            inv_df.loc[inv_df["balanced_panel_eligible"].astype(bool), "station_id"]
        ) - set(AUDIT_EXCLUDED_STATIONS) - (exclude_stations or set())
        panel = panel[panel["station_id"].isin(eligible_ids)].copy()

    station_rows: list[dict[str, Any]] = []
    daily_frames: list[pd.DataFrame] = []

    for city, cinfo in cfg.items():
        if cinfo.get("role") != "primary_empirical":
            continue
        enf_date = pd.Timestamp(cinfo["lez_effective_date"])
        ann_date = pd.Timestamp(cinfo.get("lez_announcement_date", cinfo["lez_effective_date"]))

        c_df = panel[panel["city"] == city].copy()
        if c_df.empty:
            continue

        c_df["is_anticipation"] = ((c_df["date"] >= ann_date) & (c_df["date"] < enf_date)).astype(float)
        c_df["is_post"] = (c_df["date"] >= enf_date).astype(float)
        has_anticipation_window = (enf_date - ann_date).days >= 45

        for sid, s_df in c_df.groupby("station_id"):
            s_valid = s_df.dropna(subset=[pollutant_col]).copy()
            # Balanced panel gate: must have sufficient pre-announcement AND post-enforcement days
            n_pre = int((s_valid["date"] < ann_date).sum())
            n_post = int((s_valid["date"] >= enf_date).sum())
            if n_pre < 180 or n_post < 120:
                continue

            # 1. Primary post-vs-pre specification (simple post indicator on pre-ann + post, OR
            #    joint anticipation + post indicator so pre-announcement is the clean reference!)
            treat_cols = ["is_anticipation", "is_post"] if has_anticipation_window else ["is_post"]
            try:
                res = estimate_station_dml(
                    s_valid,
                    y_col=pollutant_col,
                    treatment_cols=treat_cols,
                    weather_cols=DEFAULT_WEATHER_COLS,
                    block_days=block_days,
                    n_folds=n_folds,
                    embargo_days=embargo_days,
                )
            except Exception as exc:
                print(f"[stage1] Skipping {city}/{sid}: {exc}")
                continue

            meta = s_valid.iloc[0]
            pre_vals = s_valid.loc[s_valid["date"] < ann_date, pollutant_col]
            post_vals = s_valid.loc[s_valid["date"] >= enf_date, pollutant_col]

            row = {
                "city": city,
                "station_id": sid,
                "station_name": meta.get("station_name", sid),
                "station_type": meta.get("station_type", "unknown"),
                "latitude": float(meta["latitude"]),
                "longitude": float(meta["longitude"]),
                "signed_dist_km": float(meta["signed_dist_km"]),
                "ring": str(meta["ring"]),
                "pollutant": pollutant_col,
                "n_obs": res.n_obs,
                "n_pre_days": n_pre,
                "n_post_days": n_post,
                "n_blocks": res.n_blocks,
                "baseline_pre_mean": float(pre_vals.mean()),
                "baseline_pre_sd": float(pre_vals.std()),
                "raw_post_minus_pre": float(post_vals.mean() - pre_vals.mean()),
                "tau_post_dml": res.params["is_post"],
                "se_post_hac": res.se_hac["is_post"],
                "p_post_hac": res.pvalues_hac["is_post"],
                "ci_low_post": res.ci_low["is_post"],
                "ci_high_post": res.ci_high["is_post"],
                "tau_anticipation_dml": res.params.get("is_anticipation", np.nan),
                "se_anticipation_hac": res.se_hac.get("is_anticipation", np.nan),
                "p_anticipation_hac": res.pvalues_hac.get("is_anticipation", np.nan),
                "r2_weather_oof": res.r2_outcome_oof,
                "announcement_date": ann_date.strftime("%Y-%m-%d"),
                "enforcement_date": enf_date.strftime("%Y-%m-%d"),
            }
            station_rows.append(row)

            d_out = res.daily_series.copy()
            d_out["city"] = city
            d_out["station_id"] = sid
            d_out["station_type"] = meta.get("station_type", "unknown")
            d_out["signed_dist_km"] = float(meta["signed_dist_km"])
            d_out["ring"] = str(meta["ring"])
            d_out["day_of_week"] = d_out["date"].dt.day_of_week
            d_out["is_sunday"] = (d_out["day_of_week"] == 6).astype(int)
            daily_frames.append(d_out)

    station_df = pd.DataFrame(station_rows).sort_values(["city", "signed_dist_km", "station_id"]).reset_index(drop=True)
    daily_df = pd.concat(daily_frames, ignore_index=True) if daily_frames else pd.DataFrame()

    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    station_df.to_csv(OUTPUT_TABLES_DIR / "stage1_station_effects.csv", index=False)
    if not daily_df.empty:
        validate_stage1_daily_schema(daily_df, max_amsterdam_date=AMSTERDAM_MAX_DATE)
        daily_df.to_parquet(DATA_PROCESSED_DIR / "stage1_weather_normalized_daily.parquet", index=False)

    print(
        f"[stage1] Completed temporal-block DML for {len(station_df)} balanced stations "
        f"({len(daily_df)} station-days)."
    )
    return station_df, daily_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 1 temporal-block DML (M4).")
    parser.add_argument("--exclude", nargs="*", default=[], help="Station IDs to exclude per data-auditor.")
    parser.add_argument("--pollutant", default="no2_ug_m3")
    args = parser.parse_args()
    run_stage1_all_cities(exclude_stations=set(args.exclude), pollutant_col=args.pollutant)


if __name__ == "__main__":
    main()
