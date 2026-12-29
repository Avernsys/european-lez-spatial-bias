"""Purified National & Pan-European Urban Non-LEZ Donor Cities & Cross-City SDID Pipeline.

Addresses Issues #2, #3, #6 (cross-city SDID half), and #7 (item 3):
  - Primary estimand on `ln(Y_st)` from Stage 1 DML onward (fit strictly on pre-cutoff
    observations identically across treated and donor stations, zero post-period leakage),
    with companion level-scale Stage 1 -> SDID reported transparently alongside log-scale.
  - Regularized SDID time weights (`zeta_lambda = t_post**0.25 * sigma_hat > 0`) plus
    explicit de-COVID sensitivities so `lambda_t` never collapses onto single COVID months.
  - London Wave 3 primary SDID strictly excludes the `2022-11..2023-08` anticipation
    window from `T_pre` (`2021-11..2022-10` = 12 clean post-Wave-2 months), with full-
    window sensitivity reported alongside it.
  - Mathematically fixed `lambda_t`-weighted CWZ (2021) conformal inference with explicit
    stationarity checks, Ferman & Pinto (2019) heteroskedasticity-rescaled placebo inference,
    Rambachan & Roth (2023) HonestDiD `Delta^RM(M_bar)` pre-trend bounds, and Stage 1 -> 2
    stratified 30-day calendar-block bootstrap SEs.
  - Leakage-free in-time placebos (Stage 1 DML strictly re-fit on `date < real_enf_date`
    or `date < anticipation_start`) computed for BOTH `all_sites` AND true `roadside_kerbside`.
  - Purified national donors:
      * NL: true EEA `rural_background` / `industrial` / `urban_background` / `roadside_kerbside`
        classifications preserved; drops the 5 rural towers (`nl_cabauw`, `nl_eibergen`,
        `nl_vredepeel`, `nl_wieringerwerf`, `nl_zierikzee`), `nl_maassluis` (`industrial`),
        and `nl_veldhoven` (Eindhoven 2022-LEZ suburb) in urban-only runs.
      * UK: honestly labeled `DEFRA_AURN_non_charging_CAZ`; flags the 7 DEFRA Clean Air
        Plan cities + Reading and runs an explicit UK purity sensitivity dropping them.
      * FR: explicitly flags all 11 cities with their August 2021 Loi Climat ZFE-2025 status.
  - Pan-European urban non-LEZ EEA donor pool (`N_co >= 25-40`, exact `p_perm < 0.05`
    achievable) with 100% month-balanced stations (zero 20% missing-month churn) and
    site-type-matched city averages (separate `roadside_kerbside`, `urban_background`,
    and roadside-share-matched `all_sites`).
  - Cross-city SDID on cached `no_ug_m3` and `no2_nox_ratio` (`NO2/NOx`) alongside
    `no2_ug_m3`, `nox_ug_m3`, `pm25_ug_m3`, and `pm10_ug_m3`.

Outputs:
  - outputs/tables/donor_city_inventory.csv          (41 audited national donor records)
  - outputs/tables/sdid_donor_inventory_eu.csv       (full pan-European + national urban pool)
  - outputs/tables/sdid_cross_city_results.csv       (comprehensive log + level SDID results)
  - outputs/tables/sdid_donor_weights.csv            (unit weights omega per experiment)
  - outputs/tables/sdid_event_study.csv              (monthly treated vs synthetic + lambda_t)
  - outputs/tables/sdid_intime_placebos.csv          (leakage-free all_sites + roadside placebos)
  - outputs/tables/sdid_honestdid_bounds.csv         (Rambachan-Roth M_bar sensitivity grid)

Usage:
    .venv/bin/python -m src.donor_cities_sdid
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import rdata
import requests

from src.donor_pool_eu import (
    EU_NON_LEZ_DONOR_CITIES,
    NL_INDUSTRIAL_CITIES,
    NL_LEZ_SUBURB_CITIES,
    NL_ROTTERDAM_RING_CITIES,
    NL_RURAL_TOWER_CITIES,
    NL_ZES_2025_PREP_CITIES,
    UK_DEFRA_CAP_FLAGGED_CITIES,
    WESTERN_NORTHERN_EU_COUNTRIES,
    WN_EXTRA_NON_LEZ_DONOR_CITIES,
    build_city_covariate_matrix,
    classify_eea_site_class,
    compute_covariate_balance_rows,
    fetch_oxcgrt_stringency,
    ingest_eu_donors,
    ingest_western_northern_eu_extra_donors,
    select_covariate_matched_donors,
)
from src.ingest_aq_weather import (
    HDR,
    _download_eea_parquet_urls,
    _load_eea_metadata,
)
from src.sdid_inference import (
    SdidEstimate,
    compute_cwz_conformal_pvalue,
    compute_cwz_conformal_sdid,
    compute_joint_wave_comparison,
    compute_stage12_block_bootstrap,
    estimate_sdid_point,
    normalize_station_pre_only_dml,
    run_sdid_inference,
    solve_simplex_weights,
)
from src.stage1_dml import DEFAULT_WEATHER_COLS, apply_audit_cleaning
from src.weather_power import fetch_nasa_power_daily

warnings.filterwarnings("ignore", category=UserWarning, module="rdata")

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = REPO_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = REPO_ROOT / "data" / "processed"
OUTPUT_TABLES_DIR = REPO_ROOT / "outputs" / "tables"

AURN_RDATA_URL = "https://uk-air.defra.gov.uk/openair/R_data/{code}_{year}.RData"
NO_TO_NO2_MASS_RATIO = 46.0055 / 30.0061

# Unified inference & donor-pool rule (Editorial Board Rebuild):
#   - Primary inference test: Exact Ferman & Pinto (2019, REStat) studentized randomization
#     test (`p_fp_perm`, plus group-size `p_fp_size_perm` when station counts are supplied)
#     with exact test-inverted 95% permutation confidence sets whenever `1/(N_co + 1) <= 0.05`
#     (`N_co >= 19`). Zero-centered RMS Student-t (`p_fp_t`, `ci_low_fp`/`ci_high_fp`),
#     stationarity-audited CWZ conformal (`p_conformal_cwz`), and chronological moving-block
#     two-way Stage 1->2 bootstrap (`p_stage12_boot`) are companion diagnostics.
#   - Primary donor-pool rule:
#       * UK zones (all three London waves: Wave 1 Central, Wave 2 Inner, Wave 3 Outer / All-Inside):
#         national UK urban non-charging-CAZ pool (`uk_non_charging_caz`) is PRIMARY because UK cities
#         share national macroeconomic, fuel-tax, fleet-turnover, and lockdown shocks; pan-European urban
#         non-LEZ pool (`pan_european_urban_non_lez`) is CROSS-NATIONAL ROBUSTNESS.
#       * Continental European zones with small national non-LEZ pools (Paris Pre-Olympics 2018-2023,
#         avoiding the 2024 Olympics shock; Amsterdam Euro 6 2019-2024, pre-ZES 2025): pan-European urban
#         non-LEZ pool is PRIMARY; national pool is NATIONAL ROBUSTNESS; Paris Full 2018-2024 is SENSITIVITY.
PRIMARY_INFERENCE_METHOD = "ferman_pinto_perm"
PRIMARY_DONOR_POOL_RULE = "national_uk_for_london_waves_paneu_for_continental_and_uk_robustness"

PRIMARY_EXPERIMENTS_BY_RULE: set[tuple[str, str]] = {
    ("london_wave1_central", "uk_non_charging_caz"),
    ("london_wave2_inner", "uk_non_charging_caz"),
    ("london_wave3_outer", "uk_non_charging_caz"),
    ("london_wave3_all_inside", "uk_non_charging_caz"),
    ("paris_critair4_2021_pre_olympics_eu_pool", "pan_european_urban_non_lez"),
    ("amsterdam_euro6_2022_eu_pool", "pan_european_urban_non_lez"),
}

CROSS_NATIONAL_ROBUSTNESS_EXPERIMENTS: set[tuple[str, str]] = {
    ("london_wave1_central_eu_pool", "pan_european_urban_non_lez"),
    ("london_wave2_inner_eu_pool", "pan_european_urban_non_lez"),
    ("london_wave3_outer_eu_pool", "pan_european_urban_non_lez"),
    ("london_wave3_all_inside_eu_pool", "pan_european_urban_non_lez"),
}

NATIONAL_ROBUSTNESS_EXPERIMENTS: set[tuple[str, str]] = {
    ("paris_critair4_2021_pre_olympics", "fr_non_zfe_2025_vigilance"),
    ("paris_critair4_2021", "fr_non_zfe_2025_vigilance"),
    ("amsterdam_euro6_2022", "nl_urban_non_lez"),
}

# Explicit, documented donor-pool exclusion rationales (zero silent drops)
DONOR_POOL_EXCLUSION_RATIONALE: dict[str, str] = {
    "uk_non_charging_caz": (
        "excludes_active_uk_caz_lez_bus_ulez_oxford_scottish_lez;"
        "retains_17_non_charging_caz_cities_incl_8_defra_cap_flagged"
    ),
    "uk_pure_no_defra_cap": (
        "excludes_active_uk_caz_lez_plus_8_defra_cap_or_m4_cities"
        "(leeds,manchester,southampton,nottingham,coventry,cardiff,leicester,reading)"
    ),
    "fr_non_zfe_2025_vigilance": (
        "excludes_active_fr_zfe_m_cities;"
        "retains_11_loi_climat_2021_zfe2025_vigilance_cities_ending_2024_12"
    ),
    "nl_urban_non_lez": (
        "excludes_active_nl_lez_plus_5_nl_rural_towers_maassluis_industrial_veldhoven_eindhoven_suburb;"
        "truncated_2024_12_pre_zes2025"
    ),
    "nl_urban_no_rtm_ring": (
        "nl_urban_non_lez_plus_excludes_3_rotterdam_ring_suburbs(schiedam,ridderkerk,vlaardingen)"
    ),
    "eu_pool_uk": (
        "35_eu_urban_non_lez_plus_9_pure_uk_non_cap;"
        "excludes_8_uk_defra_cap_cities_11_fr_zfe2025_vigilance_ending_2024_and_nl_starting_2019_or_zes2025"
    ),
    "eu_pool_fr": (
        "35_eu_urban_non_lez_plus_9_pure_uk_non_cap_plus_11_fr_non_zfe;"
        "excludes_8_uk_defra_cap_cities_and_nl_starting_2019_after_2018_paris_start"
    ),
    "eu_pool_nl": (
        "35_eu_urban_non_lez_plus_9_pure_uk_non_cap_plus_11_fr_non_zfe_plus_4_nl_no_rtm_ring;"
        "excludes_8_uk_defra_cap_5_nl_rural_maassluis_veldhoven_3_rtm_ring_suburbs;"
        "truncated_2024_12_pre_zes2025"
    ),
}


def _resolve_primary_fp_ci(
    sd_est: SdidEstimate,
    is_ratio: bool,
    pre_tr_mean: float,
) -> tuple[float, float, float, float, str]:
    """Return finite unified (ci_low, ci_high, ci_low_pct, ci_high_pct, ci_method).

    Uses exact test-inverted studentized permutation 95% bounds whenever `1/(N_co + 1) <= 0.05`
    (`perm_ci_95_achievable=True`) and falls back transparently to zero-centered Student-t
    bounds when `N_co < 19` (where exact 95% permutation CIs are unbounded).
    """
    use_perm = bool(
        sd_est.perm_ci_95_achievable
        and np.isfinite(sd_est.ci_low_fp_perm)
        and np.isfinite(sd_est.ci_high_fp_perm)
        and (sd_est.ci_low_fp_perm < sd_est.tau_sdid < sd_est.ci_high_fp_perm)
    )
    if use_perm:
        lo, hi = float(sd_est.ci_low_fp_perm), float(sd_est.ci_high_fp_perm)
        method = "ferman_pinto_perm_exact"
    else:
        lo, hi = float(sd_est.ci_low_fp), float(sd_est.ci_high_fp)
        method = (
            "ferman_pinto_t_zero_centered_fallback_n_lt_19"
            if not sd_est.perm_ci_95_achievable
            else "ferman_pinto_t_zero_centered_fallback_degenerate_perm"
        )
    if is_ratio:
        lo_pct = float(100.0 * lo / pre_tr_mean) if (pre_tr_mean > 0 and np.isfinite(lo)) else float("nan")
        hi_pct = float(100.0 * hi / pre_tr_mean) if (pre_tr_mean > 0 and np.isfinite(hi)) else float("nan")
    else:
        lo_pct = float(100.0 * (np.exp(lo) - 1.0)) if np.isfinite(lo) else float("nan")
        hi_pct = float(100.0 * (np.exp(hi) - 1.0)) if np.isfinite(hi) else float("nan")
    return lo, hi, lo_pct, hi_pct, method


def classify_primary_donor_pool(experiment: str, donor_pool: str) -> tuple[bool, str]:
    """Return (is_primary_donor_pool, donor_pool_role) under the unified rule."""
    key = (experiment, donor_pool)
    if key in PRIMARY_EXPERIMENTS_BY_RULE:
        return True, "primary"
    if key in CROSS_NATIONAL_ROBUSTNESS_EXPERIMENTS:
        return False, "cross_national_robustness"
    if key in NATIONAL_ROBUSTNESS_EXPERIMENTS:
        return False, "national_robustness"
    return False, "sensitivity"

# Backward-compatible alias
_solve_simplex_weights = solve_simplex_weights

# UK non-charging-CAZ donor cities (explicitly excludes charging CAZs, London ULEZ,
# Oxford ZEZ, York Class A Bus CAZ, Brighton bus ULEZ, Norwich bus LEZ, Scottish LEZs;
# 7 DEFRA Clean Air Plan cities + Reading are flagged in UK_DEFRA_CAP_FLAGGED_CITIES).
UK_DONOR_CITIES: dict[str, dict[str, Any]] = {
    "uk_leeds": {"label": "Leeds", "codes": ["LEED", "LED6"], "lat": 53.8038, "lon": -1.5465},
    "uk_liverpool": {"label": "Liverpool/Merseyside", "codes": ["LVP", "SHLW", "BBRD", "TRAN"], "lat": 53.3886, "lon": -2.9500},
    "uk_manchester": {"label": "Greater Manchester", "codes": ["MAN3", "ECCL", "BURW", "CW"], "lat": 53.4815, "lon": -2.2379},
    "uk_southampton": {"label": "Southampton", "codes": ["SOUT", "SA33"], "lat": 50.9082, "lon": -1.3958},
    "uk_cardiff": {"label": "Cardiff", "codes": ["CARD", "CNPR"], "lat": 51.4818, "lon": -3.1763},
    "uk_belfast": {"label": "Belfast", "codes": ["BEL2", "BEL1"], "lat": 54.5997, "lon": -5.9288},
    "uk_hull": {"label": "Kingston upon Hull", "codes": ["HUL2", "HULR"], "lat": 53.7488, "lon": -0.3412},
    "uk_leicester": {"label": "Leicester", "codes": ["LECU", "LEIR"], "lat": 52.6199, "lon": -1.1272},
    "uk_plymouth": {"label": "Plymouth", "codes": ["PLYM", "PLYR"], "lat": 50.3717, "lon": -4.1424},
    "uk_coventry": {"label": "Coventry", "codes": ["COAL", "COBR"], "lat": 52.4116, "lon": -1.5602},
    "uk_sunderland": {"label": "Sunderland", "codes": ["SUN2", "SUNR"], "lat": 54.8836, "lon": -1.4069},
    "uk_stoke": {"label": "Stoke-on-Trent", "codes": ["STOK", "STKR"], "lat": 53.0282, "lon": -2.1751},
    "uk_chesterfield": {"label": "Chesterfield", "codes": ["CHLG", "CHS7"], "lat": 53.2441, "lon": -1.4549},
    "uk_leamington": {"label": "Leamington Spa", "codes": ["LEAM", "LEAR"], "lat": 52.2888, "lon": -1.5331},
    "uk_middlesbrough": {"label": "Teesside/Middlesbrough", "codes": ["MID", "SOTR"], "lat": 54.5693, "lon": -1.2209},
    "uk_nottingham": {"label": "Nottingham", "codes": ["NWBV"], "lat": 52.9694, "lon": -1.1889},
    "uk_reading": {"label": "Reading", "codes": ["REA1"], "lat": 51.4531, "lon": -0.9441},
}

# French non-ZFE-m cities during 2018-2024 (all designated ZFE-2025 territoires de vigilance
# under the Aug 2021 Loi Climat; disclosed explicitly in donor inventory tables).
FR_DONOR_CITIES: dict[str, dict[str, Any]] = {
    "fr_rennes": {"label": "Rennes", "codes": ["FR19002", "FR19007", "FR19010"], "lat": 48.1173, "lon": -1.6778},
    "fr_dijon": {"label": "Dijon", "codes": ["FR26005", "FR26014"], "lat": 47.3220, "lon": 5.0415},
    "fr_metz": {"label": "Metz", "codes": ["FR01011", "FR01017"], "lat": 49.1193, "lon": 6.1757},
    "fr_nancy": {"label": "Nancy", "codes": ["FR30031", "FR30034", "FR30036"], "lat": 48.6921, "lon": 6.1844},
    "fr_brest": {"label": "Brest", "codes": ["FR19012", "FR19014", "FR19015"], "lat": 48.3904, "lon": -4.4861},
    "fr_caen": {"label": "Caen", "codes": ["FR21001", "FR21016", "FR21019"], "lat": 49.1829, "lon": -0.3707},
    "fr_amiens": {"label": "Amiens", "codes": ["FR18053", "FR18079"], "lat": 49.8941, "lon": 2.2958},
    "fr_limoges": {"label": "Limoges", "codes": ["FR35003", "FR35010"], "lat": 45.8336, "lon": 1.2611},
    "fr_le_havre": {"label": "Le Havre", "codes": ["FR05074", "FR05078", "FR05100"], "lat": 49.4944, "lon": 0.1079},
    "fr_mulhouse": {"label": "Mulhouse", "codes": ["FR16057", "FR16066"], "lat": 47.7508, "lon": 7.3359},
    "fr_tours": {"label": "Tours", "codes": ["FR34024"], "lat": 47.3941, "lon": 0.6848},
}

# Dutch registry (full audited inventory including rural towers / industrial / Eindhoven suburb
# preserved with true EEA classifications; urban-only runs strictly exclude rural/industrial/veldhoven!)
NL_DONOR_CITIES: dict[str, dict[str, Any]] = {
    "nl_groningen": {"label": "Groningen", "codes": ["NL10937", "NL10938"], "lat": 53.2194, "lon": 6.5665},
    "nl_nijmegen": {"label": "Nijmegen", "codes": ["NL10741", "NL10742"], "lat": 51.8426, "lon": 5.8528},
    "nl_heerlen": {"label": "Heerlen", "codes": ["NL10136", "NL10138"], "lat": 50.8882, "lon": 5.9795},
    "nl_enschede": {"label": "Enschede", "codes": ["NL10821"], "lat": 52.2215, "lon": 6.8937},
    "nl_dordrecht": {"label": "Dordrecht", "codes": ["NL10442"], "lat": 51.8133, "lon": 4.6901},
    "nl_vlaardingen": {"label": "Vlaardingen", "codes": ["NL10449"], "lat": 51.9125, "lon": 4.3419},
    "nl_schiedam": {"label": "Schiedam", "codes": ["NL01494"], "lat": 51.9192, "lon": 4.3889},
    "nl_almere": {"label": "Almere", "codes": ["NL49680"], "lat": 52.3508, "lon": 5.2647},
    "nl_beverwijk": {"label": "Beverwijk", "codes": ["NL49570"], "lat": 52.4833, "lon": 4.6569},
    "nl_geleen": {"label": "Geleen", "codes": ["NL50002", "NL50003"], "lat": 50.9742, "lon": 5.8292},
    "nl_veldhoven": {"label": "Veldhoven", "codes": ["NL10247"], "lat": 51.4200, "lon": 5.4050},
    "nl_ridderkerk": {"label": "Ridderkerk", "codes": ["NL01489", "NL01912"], "lat": 51.8725, "lon": 4.6028},
    "nl_maassluis": {"label": "Maassluis", "codes": ["NL01495"], "lat": 51.9233, "lon": 4.2500},
    "nl_cabauw": {"label": "Cabauw/Lopik", "codes": ["NL10644"], "lat": 51.9745, "lon": 4.9233},
    "nl_wieringerwerf": {"label": "Wieringerwerf", "codes": ["NL10538"], "lat": 52.8034, "lon": 5.0490},
    "nl_eibergen": {"label": "Eibergen", "codes": ["NL10722"], "lat": 52.0917, "lon": 6.6054},
    "nl_vredepeel": {"label": "Vredepeel", "codes": ["NL10131"], "lat": 51.5405, "lon": 5.8531},
    "nl_zierikzee": {"label": "Zierikzee", "codes": ["NL10301"], "lat": 51.6347, "lon": 3.9166},
}

NL_URBAN_EXCLUDED_CITIES: frozenset[str] = (
    NL_RURAL_TOWER_CITIES | NL_INDUSTRIAL_CITIES | NL_LEZ_SUBURB_CITIES
)


# ---------------------------------------------------------------------------
# Donor-City Ingestion (UK DEFRA AURN, FR EEA, NL RIVM/EEA + True EEA Classes)
# ---------------------------------------------------------------------------


def _attach_no2_nox_ratio(df: pd.DataFrame) -> pd.DataFrame:
    """Compute physically valid daily `no2_nox_ratio = NO2 / NOx_as_NO2` in `(0, 1.05]`."""
    out = df.copy()
    if "no2_ug_m3" in out.columns and "nox_ug_m3" in out.columns:
        no2 = pd.to_numeric(out["no2_ug_m3"], errors="coerce")
        nox = pd.to_numeric(out["nox_ug_m3"], errors="coerce")
        ratio = np.where((nox >= 1.0) & (no2 >= 0.0), no2 / nox, np.nan)
        ratio = np.where((ratio > 0.0) & (ratio <= 1.05), np.clip(ratio, 0.01, 1.0), np.nan)
        out["no2_nox_ratio"] = ratio
    else:
        out["no2_nox_ratio"] = np.nan
    return out


def _apply_nl_true_eea_classification(nl_df: pd.DataFrame) -> pd.DataFrame:
    """Apply official EEA `AirQualityStationType` & `AirQualityStationArea` to NL donors.

    Fixes item 1: stops collapsing the 5 rural towers (`nl_cabauw`, `nl_eibergen`,
    `nl_vredepeel`, `nl_wieringerwerf`, `nl_zierikzee`) and `nl_maassluis` (`industrial`)
    into `urban_background`.
    """
    out = nl_df.copy()
    eea_meta = _load_eea_metadata()
    nl_eea = eea_meta[
        (eea_meta["Countrycode"] == "NL")
        & (eea_meta["AirPollutant"].isin(["NO2", "NO", "PM2.5", "PM10"]))
    ].copy()
    nl_eea["rivm_code"] = (
        "NL"
        + nl_eea["AirQualityNetwork"].astype(str).str.slice(7, 9)
        + nl_eea["AirQualityStationEoICode"].astype(str).str.slice(-3)
    )
    nl_meta_dedup = nl_eea.drop_duplicates("rivm_code").set_index("rivm_code")

    nl_json_path = DATA_RAW_DIR / "aq" / "nl_luchtmeetnet_stations.json"
    nl_json_type: dict[str, str] = {}
    if nl_json_path.exists():
        jdf = pd.DataFrame(json.loads(nl_json_path.read_text(encoding="utf-8")))
        nl_json_type = dict(zip(jdf["raw_station_code"].astype(str), jdf["station_type_nl"].astype(str)))

    sc_map: dict[str, str] = {}
    raw_type_map: dict[str, str] = {}
    raw_area_map: dict[str, str] = {}

    for rc in out["raw_station_code"].astype(str).unique():
        if rc in nl_meta_dedup.index:
            rt = str(nl_meta_dedup.loc[rc, "AirQualityStationType"]).strip().lower()
            ra = str(nl_meta_dedup.loc[rc, "AirQualityStationArea"]).strip().lower()
            sc = classify_eea_site_class(rt, ra)
            # Ridderkerk NL01489 has AirQualityStationType=traffic, Area=NaN -> urban motorway roadside
            if sc == "background_unspecified_area":
                sc = "urban_background"
            raw_type_map[rc] = rt
            raw_area_map[rc] = ra
            sc_map[rc] = sc
        else:
            jt = nl_json_type.get(rc, "background").lower()
            raw_type_map[rc] = jt
            raw_area_map[rc] = "unknown"
            if jt == "traffic":
                sc_map[rc] = "roadside_kerbside"
            elif jt == "industrial":
                sc_map[rc] = "industrial"
            else:
                sc_map[rc] = "urban_background"

    out["eea_station_type"] = out["raw_station_code"].astype(str).map(raw_type_map)
    out["eea_station_area"] = out["raw_station_code"].astype(str).map(raw_area_map)
    out["site_class"] = out["raw_station_code"].astype(str).map(sc_map)

    # Explicit defensive guarantee for known rural towers & industrial station
    out.loc[out["city"].isin(NL_RURAL_TOWER_CITIES), "site_class"] = "rural_background"
    out.loc[out["city"].isin(NL_INDUSTRIAL_CITIES), "site_class"] = "industrial"
    return out


def _fetch_aurn_site_daily(code: str, years: list[int], cache_dir: Path) -> pd.DataFrame | None:
    cache_p = cache_dir / f"aurn_daily_{code}_{years[0]}_{years[-1]}.parquet"
    if cache_p.exists():
        return pd.read_parquet(cache_p)

    frames: list[pd.DataFrame] = []
    for yr in years:
        try:
            r = requests.get(AURN_RDATA_URL.format(code=code, year=yr), headers=HDR, timeout=20)
            if r.status_code != 200 or len(r.content) < 200:
                continue
            conv = rdata.conversion.convert(rdata.parser.parse_data(r.content))
            if not conv:
                continue
            df_h = next(iter(conv.values()))
            if not isinstance(df_h, pd.DataFrame) or "date" not in df_h.columns:
                continue
            dt = pd.to_datetime(pd.to_numeric(df_h["date"], errors="coerce"), unit="s", utc=True).dt.tz_localize(None)
            tmp = pd.DataFrame({"date": dt.dt.floor("D")})
            for src, dst in [("NO2", "no2_ug_m3"), ("NOXasNO2", "nox_ug_m3"), ("NO", "no_ug_m3"), ("PM2.5", "pm25_ug_m3"), ("PM10", "pm10_ug_m3")]:
                if src in df_h.columns:
                    v = pd.to_numeric(df_h[src], errors="coerce")
                    tmp[dst] = v.where(v >= 0.0, np.nan)
                else:
                    tmp[dst] = np.nan
            d_parts: list[pd.DataFrame] = []
            for pc in ("no2_ug_m3", "nox_ug_m3", "no_ug_m3", "pm25_ug_m3", "pm10_ug_m3"):
                agg = tmp.groupby("date", as_index=False).agg(v=(pc, "mean"), n=(pc, "count"))
                agg = agg[agg["n"] >= 18][["date", "v"]].rename(columns={"v": pc})
                if not agg.empty:
                    d_parts.append(agg)
            if d_parts:
                dy = d_parts[0]
                for dp in d_parts[1:]:
                    dy = dy.merge(dp, on="date", how="outer")
                frames.append(dy)
        except Exception:
            continue

    if not frames:
        return None
    out = pd.concat(frames, ignore_index=True).groupby("date", as_index=False).mean()
    out["raw_station_code"] = code
    out.to_parquet(cache_p, index=False)
    return out


def ingest_uk_donors(start_date: str = "2018-01-01", end_date: str = "2025-09-30") -> pd.DataFrame:
    cache_p = DATA_RAW_DIR / "aq" / "donors_uk_daily.parquet"
    if cache_p.exists():
        df = pd.read_parquet(cache_p)
        return _attach_no2_nox_ratio(df)

    meta_r = requests.get("https://uk-air.defra.gov.uk/openair/R_data/AURN_metadata.RData", headers=HDR, timeout=30)
    meta_df = next(iter(rdata.conversion.convert(rdata.parser.parse_data(meta_r.content)).values()))
    code_type = (
        meta_df.drop_duplicates("site_id")
        .set_index("site_id")["location_type"]
        .astype(str)
        .to_dict()
    )

    years = list(range(pd.Timestamp(start_date).year, pd.Timestamp(end_date).year + 1))
    site_cache = DATA_RAW_DIR / "aq" / "donors_uk_aurn"
    site_cache.mkdir(parents=True, exist_ok=True)
    all_codes = sorted({c for info in UK_DONOR_CITIES.values() for c in info["codes"]})

    code_frames: dict[str, pd.DataFrame] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(_fetch_aurn_site_daily, c, years, site_cache): c for c in all_codes}
        for f, c in futs.items():
            res = f.result()
            if res is not None and not res.empty:
                code_frames[c] = res

    rows_parts: list[pd.DataFrame] = []
    for city_id, info in UK_DONOR_CITIES.items():
        wdf = fetch_nasa_power_daily(city_id, info["lat"], info["lon"], start_date, end_date)
        for c in info["codes"]:
            if c not in code_frames:
                continue
            df = code_frames[c].copy()
            df["date"] = pd.to_datetime(df["date"])
            df = df[(df["date"] >= start_date) & (df["date"] <= end_date)].copy()
            df["city"] = city_id
            df["city_label"] = info["label"]
            df["country"] = "GB"
            df["station_id"] = f"{city_id}_{c}"
            rt = code_type.get(c, "Urban Background").lower()
            if "industr" in rt:
                df["site_class"] = "industrial"
            elif "rural" in rt:
                df["site_class"] = "rural_background"
            elif "traffic" in rt:
                df["site_class"] = "roadside_kerbside"
            else:
                df["site_class"] = "urban_background"
            df["data_source"] = "defra_aurn_rdata_ogl3"
            df = df.merge(wdf, on="date", how="inner")
            rows_parts.append(df)

    out = _attach_no2_nox_ratio(pd.concat(rows_parts, ignore_index=True))
    out.to_parquet(cache_p, index=False)
    return out


def ingest_fr_donors(start_date: str = "2018-01-01", end_date: str = "2024-12-31") -> pd.DataFrame:
    cache_p = DATA_RAW_DIR / "aq" / "donors_fr_daily.parquet"
    if cache_p.exists():
        df = pd.read_parquet(cache_p)
        return _attach_no2_nox_ratio(df)

    eea_meta = _load_eea_metadata()
    code_to_city = {c: cid for cid, info in FR_DONOR_CITIES.items() for c in info["codes"]}
    target_codes = set(code_to_city.keys())

    eea_sub = eea_meta[
        (eea_meta["Countrycode"] == "FR")
        & (eea_meta["AirQualityStationEoICode"].isin(target_codes))
        & (eea_meta["AirPollutant"].isin(["NO2", "NO", "PM10", "PM2.5"]))
    ].copy()

    poll_map = {"NO2": "no2_ug_m3", "NO": "no_ug_m3", "PM2.5": "pm25_ug_m3", "PM10": "pm10_ug_m3"}
    code_poll_map = {8: "no2_ug_m3", 38: "no_ug_m3", 6001: "pm25_ug_m3", 5: "pm10_ug_m3"}
    code_type: dict[str, str] = {}
    sp_to_meta: dict[str, tuple[str, str]] = {}
    for _, row in eea_sub.iterrows():
        c = str(row["AirQualityStationEoICode"]).strip()
        code_type[c] = classify_eea_site_class(row.get("AirQualityStationType"), row.get("AirQualityStationArea"))
        pc = poll_map.get(str(row["AirPollutant"]).strip())
        if not pc:
            continue
        sp = str(row["SamplingPoint"]).strip()
        sp_to_meta[sp] = (c, pc)
        sp_to_meta[sp.split("/")[-1]] = (c, pc)

    urls: list[str] = []
    for ds in (2, 1):
        try:
            urls.extend(_download_eea_parquet_urls("FR", ["NO2", "NO", "PM10", "PM2.5"], dataset=ds))
        except Exception as exc:
            print(f"  [donors/fr] EEA dataset {ds} warning: {exc}", flush=True)

    sp_keys = set(sp_to_meta.keys())
    matched = sorted(
        {
            u
            for u in urls
            if (u.rsplit("/", 1)[-1].replace(".parquet", "") in sp_keys or any(c in u for c in target_codes))
        }
    )

    pq_dir = DATA_RAW_DIR / "aq" / "donors_fr_eea"
    pq_dir.mkdir(parents=True, exist_ok=True)
    dt_s, dt_e = pd.Timestamp(start_date), pd.Timestamp(end_date)

    def _proc(url: str) -> pd.DataFrame | None:
        fname = url.rsplit("/", 1)[-1]
        ds_tag = "e1a" if "/E1a/" in url else ("e2a" if "/E2a/" in url else "e")
        lp = pq_dir / f"{ds_tag}_{fname}"
        try:
            if not lp.exists() or lp.stat().st_size < 100:
                r = requests.get(url, headers=HDR, timeout=60)
                if r.status_code != 200:
                    return None
                lp.write_bytes(r.content)
            df = pd.read_parquet(lp)
            if df.empty:
                return None
            sp_val = str(df["Samplingpoint"].iloc[0]).strip()
            meta = sp_to_meta.get(sp_val) or sp_to_meta.get(sp_val.split("/")[-1])
            if meta is None:
                pval = int(pd.to_numeric(df["Pollutant"].iloc[0], errors="coerce") or 0)
                pc = code_poll_map.get(pval)
                c = next((tc for tc in target_codes if tc in sp_val), None)
                if not c or not pc:
                    return None
                meta = (c, pc)
            c, pc = meta
            if "Validity" in df.columns:
                df = df[pd.to_numeric(df["Validity"], errors="coerce") >= 1].copy()
            df["Start"] = pd.to_datetime(df["Start"], errors="coerce", utc=True).dt.tz_localize(None)
            df = df[(df["Start"] >= dt_s) & (df["Start"] <= dt_e + pd.Timedelta(days=1))].copy()
            if df.empty:
                return None
            df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
            if "Unit" in df.columns:
                df.loc[df["Unit"].astype(str).str.lower().str.contains("mg"), "Value"] *= 1000.0
            df.loc[df["Value"] < 0.0, "Value"] = np.nan
            df["date"] = df["Start"].dt.floor("D")
            agg_type = str(df["AggType"].iloc[0]).lower() if "AggType" in df.columns else "hour"
            if "hour" in agg_type:
                daily = df.groupby("date", as_index=False).agg(val=("Value", "mean"), n=("Value", "count"))
                daily = daily[daily["n"] >= 18][["date", "val"]]
            else:
                daily = df.groupby("date", as_index=False).agg(val=("Value", "mean"))
            if daily.empty:
                return None
            daily["raw_station_code"] = c
            daily["poll"] = pc
            daily["priority"] = 1 if ds_tag == "e1a" else 2
            return daily
        except Exception:
            return None

    parts: list[pd.DataFrame] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for res in ex.map(_proc, matched):
            if res is not None and not res.empty:
                parts.append(res)

    raw_d = pd.concat(parts, ignore_index=True)
    raw_d = (
        raw_d.sort_values(["raw_station_code", "poll", "date", "priority"])
        .groupby(["raw_station_code", "poll", "date"], as_index=False)
        .agg(val=("val", "first"))
    )
    piv = raw_d.pivot_table(index=["raw_station_code", "date"], columns="poll", values="val", aggfunc="mean").reset_index()
    for pc in ("no2_ug_m3", "no_ug_m3", "pm25_ug_m3", "pm10_ug_m3"):
        if pc not in piv.columns:
            piv[pc] = np.nan
    piv["nox_ug_m3"] = piv["no2_ug_m3"] + NO_TO_NO2_MASS_RATIO * piv["no_ug_m3"]

    rows_parts: list[pd.DataFrame] = []
    for city_id, info in FR_DONOR_CITIES.items():
        wdf = fetch_nasa_power_daily(city_id, info["lat"], info["lon"], start_date, end_date)
        sub = piv[piv["raw_station_code"].isin(info["codes"])].copy()
        if sub.empty:
            continue
        sub["city"] = city_id
        sub["city_label"] = info["label"]
        sub["country"] = "FR"
        sub["station_id"] = city_id + "_" + sub["raw_station_code"].astype(str)
        sub["site_class"] = sub["raw_station_code"].map(code_type).fillna("urban_background")
        sub["data_source"] = "eea_parquet_e1a_e2a"
        sub = sub.merge(wdf, on="date", how="inner")
        rows_parts.append(sub)

    out = _attach_no2_nox_ratio(pd.concat(rows_parts, ignore_index=True))
    out.to_parquet(cache_p, index=False)
    return out


def ingest_nl_donors(start_date: str = "2019-01-01", end_date: str = "2025-12-31") -> pd.DataFrame:
    """Ingest Dutch donors preserving true official EEA rural / industrial / urban site classes."""
    cache_p = DATA_RAW_DIR / "aq" / "donors_nl_daily.parquet"
    if cache_p.exists():
        df = pd.read_parquet(cache_p)
        df = _apply_nl_true_eea_classification(df)
        df = _attach_no2_nox_ratio(df)
        return df

    code_to_city = {c: cid for cid, info in NL_DONOR_CITIES.items() for c in info["codes"]}
    target_codes = set(code_to_city.keys())

    eea_meta = _load_eea_metadata()
    nl_eea = eea_meta[
        (eea_meta["Countrycode"] == "NL")
        & (eea_meta["AirPollutant"].isin(["NO2", "NO", "PM2.5", "PM10"]))
    ].copy()
    nl_eea["rivm_code"] = (
        "NL"
        + nl_eea["AirQualityNetwork"].astype(str).str.slice(7, 9)
        + nl_eea["AirQualityStationEoICode"].astype(str).str.slice(-3)
    )
    nl_sub = nl_eea[nl_eea["rivm_code"].isin(target_codes)].copy()

    poll_map = {"NO2": "no2_ug_m3", "NO": "no_ug_m3", "PM2.5": "pm25_ug_m3", "PM10": "pm10_ug_m3"}
    sp_to_meta: dict[str, tuple[str, str]] = {}
    for _, row in nl_sub.iterrows():
        rc = str(row["rivm_code"])
        pc = poll_map.get(str(row["AirPollutant"]).strip())
        if not pc:
            continue
        sp_raw = str(row["SamplingPoint"]).strip()
        sp_to_meta[sp_raw] = (rc, pc)
        sp_to_meta[sp_raw.split("/")[-1]] = (rc, pc)

    urls: list[str] = []
    for ds in (2, 1):
        try:
            urls.extend(_download_eea_parquet_urls("NL", ["NO2", "NO", "PM2.5", "PM10"], dataset=ds))
        except Exception as exc:
            print(f"  [donors/nl] EEA NL dataset {ds} warning: {exc}", flush=True)

    sp_keys = set(sp_to_meta.keys())
    matched = sorted({u for u in urls if u.rsplit("/", 1)[-1].replace(".parquet", "") in sp_keys})

    pq_dir = DATA_RAW_DIR / "aq" / "donors_nl_eea"
    pq_dir.mkdir(parents=True, exist_ok=True)
    dt_s, dt_e = pd.Timestamp(start_date), pd.Timestamp(end_date)

    def _proc(url: str) -> pd.DataFrame | None:
        fname = url.rsplit("/", 1)[-1]
        ds_tag = "e1a" if "/E1a/" in url else ("e2a" if "/E2a/" in url else "e")
        lp = pq_dir / f"{ds_tag}_{fname}"
        try:
            if not lp.exists() or lp.stat().st_size < 100:
                r = requests.get(url, headers=HDR, timeout=60)
                if r.status_code != 200:
                    return None
                lp.write_bytes(r.content)
            df = pd.read_parquet(lp)
            if df.empty:
                return None
            sp_val = str(df["Samplingpoint"].iloc[0]).strip()
            meta = sp_to_meta.get(sp_val) or sp_to_meta.get(sp_val.split("/")[-1])
            if meta is None:
                return None
            rc, pc = meta
            if "Validity" in df.columns:
                df = df[pd.to_numeric(df["Validity"], errors="coerce") >= 1].copy()
            df["Start"] = pd.to_datetime(df["Start"], errors="coerce", utc=True).dt.tz_localize(None)
            df = df[(df["Start"] >= dt_s) & (df["Start"] <= dt_e + pd.Timedelta(days=1))].copy()
            if df.empty:
                return None
            df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
            df.loc[df["Value"] < 0.0, "Value"] = np.nan
            df["date"] = df["Start"].dt.floor("D")
            agg_type = str(df["AggType"].iloc[0]).lower() if "AggType" in df.columns else "hour"
            if "hour" in agg_type:
                daily = df.groupby("date", as_index=False).agg(val=("Value", "mean"), n=("Value", "count"))
                daily = daily[daily["n"] >= 18][["date", "val"]]
            else:
                daily = df.groupby("date", as_index=False).agg(val=("Value", "mean"))
            if daily.empty:
                return None
            daily["raw_station_code"] = rc
            daily["poll"] = pc
            daily["priority"] = 1 if ds_tag == "e1a" else 2
            return daily
        except Exception:
            return None

    parts: list[pd.DataFrame] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for res in ex.map(_proc, matched):
            if res is not None and not res.empty:
                parts.append(res)

    raw_d = pd.concat(parts, ignore_index=True)
    raw_d = (
        raw_d.sort_values(["raw_station_code", "poll", "date", "priority"])
        .groupby(["raw_station_code", "poll", "date"], as_index=False)
        .agg(val=("val", "first"))
    )
    piv = raw_d.pivot_table(index=["raw_station_code", "date"], columns="poll", values="val", aggfunc="mean").reset_index()
    for pc in ("no2_ug_m3", "no_ug_m3", "pm25_ug_m3", "pm10_ug_m3"):
        if pc not in piv.columns:
            piv[pc] = np.nan
    piv["nox_ug_m3"] = piv["no2_ug_m3"] + NO_TO_NO2_MASS_RATIO * piv["no_ug_m3"]

    rows_parts: list[pd.DataFrame] = []
    for city_id, info in NL_DONOR_CITIES.items():
        wdf = fetch_nasa_power_daily(city_id, info["lat"], info["lon"], start_date, end_date)
        sub = piv[piv["raw_station_code"].isin(info["codes"])].copy()
        if sub.empty:
            continue
        sub["city"] = city_id
        sub["city_label"] = info["label"]
        sub["country"] = "NL"
        sub["station_id"] = city_id + "_" + sub["raw_station_code"].astype(str)
        sub["data_source"] = "rivm_via_eea_parquet_e1a_e2a"
        sub = sub.merge(wdf, on="date", how="inner")
        rows_parts.append(sub)

    out = _apply_nl_true_eea_classification(pd.concat(rows_parts, ignore_index=True))
    out = _attach_no2_nox_ratio(out)
    out.to_parquet(cache_p, index=False)
    return out


# ---------------------------------------------------------------------------
# Strictly Balanced, Site-Type-Matched, Leakage-Free Stage 1 Monthly Panels
# ---------------------------------------------------------------------------


def _expected_months(
    win_start: str,
    win_end: str,
    enf_date: str,
    exclude_months: Sequence[str] | None = None,
) -> list[str]:
    all_m = [str(p) for p in pd.period_range(pd.Timestamp(win_start), pd.Timestamp(win_end), freq="M")]
    excl = set(exclude_months or [])
    enf_ts = pd.Timestamp(enf_date)
    if enf_ts.day > 1:
        excl.add(enf_ts.to_period("M").strftime("%Y-%m"))
    return [m for m in all_m if m not in excl]


def _weather_normalize_station_monthly(
    df: pd.DataFrame,
    pollutant: str,
    pre_cutoff_date: str,
    win_start: str,
    win_end: str,
    required_months: Sequence[str],
    log_scale: bool = True,
    site_class_filter: str | None = None,
    min_days_per_month: int = 10,
    strict_100pct_balance: bool = True,
    max_workers: int = 10,
) -> pd.DataFrame:
    """Leakage-free Stage 1 weather normalization + 100%-balanced station-monthly table.

    Every station's weather model `g_hat(W)` is fit STRICTLY on `date < pre_cutoff_date`
    using contiguous 30-day temporal-block CV with +/-5d embargo (symmetric across treated
    and donor cities). When `strict_100pct_balance=True`, ONLY stations with valid monthly
    observations in 100% of `required_months` are retained — completely eliminating the
    20% missing-month composition churn flagged in .
    """
    dt_s, dt_e = pd.Timestamp(win_start), pd.Timestamp(win_end)
    req_set = set(required_months)
    n_req = len(req_set)
    if n_req < 6:
        return pd.DataFrame()

    sub = df.copy()
    sub["date"] = pd.to_datetime(sub["date"])
    sub = sub[(sub["date"] >= dt_s) & (sub["date"] <= dt_e)].dropna(subset=[pollutant]).copy()
    if site_class_filter is not None:
        sub = sub[sub["site_class"] == site_class_filter].copy()
    else:
        # Never allow rural towers or industrial sites into urban all_sites averages!
        sub = sub[sub["site_class"].isin(["roadside_kerbside", "urban_background"])].copy()
    if sub.empty:
        return pd.DataFrame()

    # Pre-filter to stations that satisfy 100% month balance in raw observations BEFORE fitting DML!
    sub["ym"] = sub["date"].dt.to_period("M").astype(str)
    sub_req = sub[sub["ym"].isin(req_set)]
    m_counts = sub_req.groupby(["station_id", "ym"]).size().reset_index(name="n_d")
    m_counts = m_counts[m_counts["n_d"] >= min_days_per_month]
    st_n_months = m_counts.groupby("station_id")["ym"].nunique()
    min_req_m = n_req if strict_100pct_balance else int(np.ceil(0.95 * n_req))
    eligible_sids = set(st_n_months[st_n_months >= min_req_m].index)
    if not eligible_sids:
        return pd.DataFrame()

    sub = sub[sub["station_id"].isin(eligible_sids)].copy()
    groups = [(city, sid, sdf.copy()) for (city, sid), sdf in sub.groupby(["city", "station_id"])]

    def _fit_one(item: tuple[str, str, pd.DataFrame]) -> pd.DataFrame | None:
        city, sid, sdf = item
        sc_val = str(sdf["site_class"].iloc[0])
        norm_d = normalize_station_pre_only_dml(
            sdf=sdf,
            y_col=pollutant,
            pre_cutoff_date=pre_cutoff_date,
            weather_cols=DEFAULT_WEATHER_COLS,
            log_scale=log_scale,
            log_floor=0.5,
            block_days=30,
            n_folds=5,
            embargo_days=5,
        )
        if norm_d is None or norm_d.empty:
            return None
        norm_d["ym"] = norm_d["date"].dt.to_period("M").astype(str)
        norm_d = norm_d[norm_d["ym"].isin(req_set)]
        m = norm_d.groupby("ym", as_index=False).agg(
            y_wn=("y_weather_norm", "mean"),
            y_raw=("y_raw", "mean"),
            n_days=("y_raw", "count"),
        )
        m = m[m["n_days"] >= min_days_per_month].copy()
        if len(m) < min_req_m:
            return None
        m["city"] = city
        m["station_id"] = sid
        m["site_class"] = sc_val
        return m

    st_frames: list[pd.DataFrame] = []
    if max_workers > 1 and len(groups) >= 4:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            for res in ex.map(_fit_one, groups):
                if res is not None and not res.empty:
                    st_frames.append(res)
    else:
        for item in groups:
            res = _fit_one(item)
            if res is not None and not res.empty:
                st_frames.append(res)

    if not st_frames:
        return pd.DataFrame()
    return pd.concat(st_frames, ignore_index=True)


def _aggregate_site_type_matched_city_monthly(
    st_monthly: pd.DataFrame,
    target_roadside_share: float | None = None,
) -> pd.DataFrame:
    """Aggregate 100%-balanced station-monthly series to city-monthly series.

    When `target_roadside_share` is specified (for `all_sites`), cities possessing BOTH
    `roadside_kerbside` and `urban_background` balanced stations are aggregated using the
    treated city's exact `(target_roadside_share, 1 - target_roadside_share)` site-type
    weights so donor cities match the treated capital's roadside/background composition!
    Cities with only one site type are retained as-is if needed, or filtered by caller.
    """
    if st_monthly.empty:
        return pd.DataFrame()

    if target_roadside_share is None or not np.isfinite(target_roadside_share):
        return st_monthly.groupby(["city", "ym"], as_index=False).agg(
            y_wn=("y_wn", "mean"),
            y_raw=("y_raw", "mean"),
            n_stations=("station_id", "nunique"),
        )

    w_rd = float(np.clip(target_roadside_share, 0.0, 1.0))
    w_bg = 1.0 - w_rd
    rows: list[pd.DataFrame] = []
    for cid, grp in st_monthly.groupby("city"):
        n_st = int(grp["station_id"].nunique())
        has_rd = (grp["site_class"] == "roadside_kerbside").any()
        has_bg = (grp["site_class"] == "urban_background").any()
        if has_rd and has_bg:
            rd_m = grp[grp["site_class"] == "roadside_kerbside"].groupby("ym", as_index=False).agg(
                y_wn_rd=("y_wn", "mean"), y_raw_rd=("y_raw", "mean")
            )
            bg_m = grp[grp["site_class"] == "urban_background"].groupby("ym", as_index=False).agg(
                y_wn_bg=("y_wn", "mean"), y_raw_bg=("y_raw", "mean")
            )
            m = rd_m.merge(bg_m, on="ym", how="inner")
            m["city"] = cid
            m["y_wn"] = w_rd * m["y_wn_rd"] + w_bg * m["y_wn_bg"]
            m["y_raw"] = w_rd * m["y_raw_rd"] + w_bg * m["y_raw_bg"]
            m["n_stations"] = n_st
            rows.append(m[["city", "ym", "y_wn", "y_raw", "n_stations"]])
        else:
            m = grp.groupby("ym", as_index=False).agg(
                y_wn=("y_wn", "mean"), y_raw=("y_raw", "mean")
            )
            m["city"] = cid
            m["n_stations"] = n_st
            rows.append(m[["city", "ym", "y_wn", "y_raw", "n_stations"]])
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _build_balanced_matrix(
    treated_monthly: pd.DataFrame,
    treated_key: str,
    donor_monthly: pd.DataFrame,
    enf_date: str,
    exclude_months: Sequence[str] | None = None,
    require_full_balance: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str], int] | None:
    """Pivot treated + donor monthly series into a strictly balanced (N_co x T) matrix & (T,) vector.

    Drops partial mid-month transition months (`day > 1`) and any explicitly excluded
    months (`exclude_months`, e.g., Wave 3 anticipation window `2022-11..2023-08` or
    COVID acute lockdown/reopening outliers). When `require_full_balance=True`, requires
    100% observed months per donor (zero missing-month interpolation).
    """
    t_sub = treated_monthly[treated_monthly["city"] == treated_key][["ym", "y_wn"]].rename(columns={"y_wn": "tr"})
    if t_sub.empty:
        return None
    piv_d = donor_monthly.pivot(index="city", columns="ym", values="y_wn")
    enf_ts = pd.Timestamp(enf_date)
    enf_ym = enf_ts.to_period("M").strftime("%Y-%m")
    excl_set = set(exclude_months or [])
    if enf_ts.day > 1:
        excl_set.add(enf_ym)

    common_months = sorted((set(t_sub["ym"]) & set(piv_d.columns)) - excl_set)
    if len(common_months) < 10:
        return None

    piv_d = piv_d[common_months]
    if require_full_balance:
        valid_donors = piv_d.index[piv_d.notna().all(axis=1)].tolist()
        if len(valid_donors) < 3:
            return None
        piv_d = piv_d.loc[valid_donors]
    else:
        valid_donors = piv_d.index[piv_d.notna().mean(axis=1) >= 0.95].tolist()
        if len(valid_donors) < 3:
            return None
        piv_d = piv_d.loc[valid_donors].interpolate(axis=1, limit=2, limit_direction="both").dropna(axis=0)
        if len(piv_d) < 3:
            return None

    t_series = t_sub.set_index("ym").loc[common_months, "tr"]
    if t_series.isna().any():
        keep_m = [m for m in common_months if pd.notna(t_series.loc[m])]
        t_series = t_series.loc[keep_m]
        piv_d = piv_d[keep_m]
        common_months = keep_m

    t_pre = sum(1 for m in common_months if m < enf_ym)
    if t_pre < 4 or (len(common_months) - t_pre) < 3:
        return None

    return (
        piv_d.to_numpy(dtype=float),
        t_series.to_numpy(dtype=float),
        list(piv_d.index),
        common_months,
        t_pre,
    )


# ---------------------------------------------------------------------------
# Master Cross-City SDID Runner (National Purified + Pan-European + Sensitivities)
# ---------------------------------------------------------------------------


def _build_donor_inventories(
    uk_donors: pd.DataFrame,
    fr_donors: pd.DataFrame,
    nl_donors: pd.DataFrame,
    eu_donors: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build (1) audited 41-row national inventory & (2) full pan-European urban non-LEZ inventory."""

    def _summarize(df: pd.DataFrame, reg_name: str, pool_scope: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for cid, g in df.groupby("city"):
            cc = str(g["country"].iloc[0])
            sc_counts = g.groupby("site_class")["station_id"].nunique().to_dict()
            n_rd = int(sc_counts.get("roadside_kerbside", 0))
            n_bg = int(sc_counts.get("urban_background", 0))
            n_rur = int(sc_counts.get("rural_background", 0))
            n_ind = int(sc_counts.get("industrial", 0))

            # Explicit policy & purity flags 
            flags: list[str] = []
            in_purified_urban = True
            if cid in UK_DEFRA_CAP_FLAGGED_CITIES:
                flags.append("uk_defra_cap_or_m4_commuter")
            if cc == "FR":
                flags.append("fr_loi_climat_2021_zfe2025_vigilance")
            if cid in NL_RURAL_TOWER_CITIES:
                flags.append("nl_rural_tower_excluded_urban")
                in_purified_urban = False
            if cid in NL_INDUSTRIAL_CITIES:
                flags.append("nl_industrial_excluded_urban")
                in_purified_urban = False
            if cid in NL_LEZ_SUBURB_CITIES:
                flags.append("nl_eindhoven_2022_lez_suburb_excluded")
                in_purified_urban = False
            if cid in NL_ROTTERDAM_RING_CITIES and cid not in NL_INDUSTRIAL_CITIES:
                flags.append("nl_rotterdam_ring_suburb")
            if cid in NL_ZES_2025_PREP_CITIES:
                flags.append("nl_zes_2025_prep_truncated_2024")
            if cid == "eu_luxembourg":
                flags.append("lu_free_public_transit_2020_03")
            if not flags:
                flags.append("clean_urban_non_lez")

            is_cap = bool(EU_NON_LEZ_DONOR_CITIES.get(cid, {}).get("is_capital", False))
            rows.append(
                {
                    "country": cc,
                    "donor_city_id": cid,
                    "donor_city_label": str(g["city_label"].iloc[0]),
                    "registry": reg_name,
                    "pool_scope": pool_scope,
                    "is_capital": is_cap,
                    "policy_flag": ";".join(flags),
                    "in_purified_urban_pool": bool(in_purified_urban and (n_rd + n_bg > 0)),
                    "n_stations": int(g["station_id"].nunique()),
                    "n_roadside": n_rd,
                    "n_background": n_bg,
                    "n_rural": n_rur,
                    "n_industrial": n_ind,
                    "first_date": str(pd.to_datetime(g["date"]).min().date()),
                    "last_date": str(pd.to_datetime(g["date"]).max().date()),
                    "n_days_no2": int(g["no2_ug_m3"].notna().sum()),
                    "n_days_nox": int(g["nox_ug_m3"].notna().sum()),
                    "n_days_no": int(g["no_ug_m3"].notna().sum()) if "no_ug_m3" in g.columns else 0,
                    "n_days_pm25": int(g["pm25_ug_m3"].notna().sum()),
                    "n_days_pm10": int(g["pm10_ug_m3"].notna().sum()),
                    "mean_no2_ug_m3": float(g["no2_ug_m3"].mean()),
                }
            )
        return rows

    nat_rows = (
        _summarize(uk_donors, "DEFRA_AURN_non_charging_CAZ", "national_uk")
        + _summarize(fr_donors, "EEA_FR_non_ZFE_2025_vigilance", "national_fr")
        + _summarize(nl_donors, "RIVM_NL_non_LEZ", "national_nl")
    )
    nat_inv = pd.DataFrame(nat_rows).sort_values(["country", "donor_city_id"]).reset_index(drop=True)

    eu_rows = _summarize(eu_donors, "EEA_EU_urban_non_LEZ", "pan_european_eu")
    full_eu_inv = (
        pd.DataFrame([r for r in nat_rows if r["in_purified_urban_pool"]] + eu_rows)
        .sort_values(["pool_scope", "country", "donor_city_id"])
        .reset_index(drop=True)
    )
    return nat_inv, full_eu_inv


def run_all_cross_city_sdid(n_boot_stage12: int = 500) -> dict[str, pd.DataFrame]:
    """Run purified national + pan-European cross-city SDID with all /#3/#6/#7 fixes."""
    uk_donors = ingest_uk_donors()
    fr_donors = ingest_fr_donors()
    nl_donors = ingest_nl_donors()
    eu_donors = _attach_no2_nox_ratio(ingest_eu_donors())

    # Filter national pools cleanly
    uk_donors = uk_donors[uk_donors["city"].isin(UK_DONOR_CITIES.keys())].copy()
    uk_donors_pure = uk_donors[~uk_donors["city"].isin(UK_DEFRA_CAP_FLAGGED_CITIES)].copy()
    nl_donors_all = nl_donors[
        nl_donors["city"].isin(NL_DONOR_CITIES.keys()) & (pd.to_datetime(nl_donors["date"]) <= "2024-12-31")
    ].copy()
    # Urban-only purified Dutch pool: strictly drops 5 rural towers, Maassluis (industrial), Veldhoven (Eindhoven suburb)!
    nl_donors_urban = nl_donors_all[
        (~nl_donors_all["city"].isin(NL_URBAN_EXCLUDED_CITIES))
        & (nl_donors_all["site_class"].isin(["roadside_kerbside", "urban_background"]))
    ].copy()
    nl_donors_no_rtm = nl_donors_urban[~nl_donors_urban["city"].isin(NL_ROTTERDAM_RING_CITIES)].copy()

    # Build pan-European urban non-LEZ donor pools:
    # Combine verified EU non-LEZ urban cities + purified national urban non-LEZ cities
    common_cols = [
        "date", "city", "city_label", "country", "station_id", "site_class",
        "no2_ug_m3", "nox_ug_m3", "no_ug_m3", "no2_nox_ratio", "pm25_ug_m3", "pm10_ug_m3",
        *DEFAULT_WEATHER_COLS,
    ]
    def _align_cols(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["date"] = pd.to_datetime(out["date"])
        for c in common_cols:
            if c not in out.columns:
                out[c] = np.nan
        return out[common_cols]

    eu_pool_uk = pd.concat([_align_cols(uk_donors_pure), _align_cols(eu_donors)], ignore_index=True)
    eu_pool_fr = pd.concat(
        [
            _align_cols(fr_donors),
            _align_cols(uk_donors_pure[pd.to_datetime(uk_donors_pure["date"]) <= "2024-12-31"]),
            _align_cols(eu_donors[pd.to_datetime(eu_donors["date"]) <= "2024-12-31"]),
        ],
        ignore_index=True,
    )
    eu_pool_nl = pd.concat(
        [
            _align_cols(nl_donors_no_rtm),
            _align_cols(uk_donors_pure[(pd.to_datetime(uk_donors_pure["date"]) >= "2019-01-01") & (pd.to_datetime(uk_donors_pure["date"]) <= "2024-12-31")]),
            _align_cols(fr_donors[pd.to_datetime(fr_donors["date"]) >= "2019-01-01"]),
            _align_cols(eu_donors[(pd.to_datetime(eu_donors["date"]) >= "2019-01-01") & (pd.to_datetime(eu_donors["date"]) <= "2024-12-31")]),
        ],
        ignore_index=True,
    )

    # Load treated city panels (applying independent audit station exclusions!)
    lon_panel = apply_audit_cleaning(pd.read_parquet(DATA_PROCESSED_DIR / "london_multiwave_panel.parquet"))
    lon_panel = _attach_no2_nox_ratio(lon_panel)
    mp_panel = apply_audit_cleaning(pd.read_parquet(DATA_PROCESSED_DIR / "multipollutant_panel.parquet"))
    mp_panel = _attach_no2_nox_ratio(mp_panel)

    # Replace Paris & Amsterdam weather with NASA POWER MERRA-2 for identical cross-city meteorology
    par_w = fetch_nasa_power_daily("paris_treated", lat=48.8566, lon=2.3522, start_date="2018-01-01", end_date="2024-12-31")
    ams_w = fetch_nasa_power_daily("amsterdam_treated", lat=52.3676, lon=4.9041, start_date="2019-01-01", end_date="2024-12-31")

    par_in = (
        mp_panel[(mp_panel["city"] == "paris") & (mp_panel["signed_dist_km"] < 0.0)]
        .drop(columns=[c for c in DEFAULT_WEATHER_COLS if c in mp_panel.columns], errors="ignore")
        .merge(par_w, on="date", how="inner")
    )
    par_in["city"] = "paris_inside"

    ams_in = (
        mp_panel[
            (mp_panel["city"] == "amsterdam")
            & (mp_panel["signed_dist_km"] < 0.0)
            & (pd.to_datetime(mp_panel["date"]) <= "2024-12-31")
        ]
        .drop(columns=[c for c in DEFAULT_WEATHER_COLS if c in mp_panel.columns], errors="ignore")
        .merge(ams_w, on="date", how="inner")
    )
    ams_in["city"] = "amsterdam_inside"

    lon_central = lon_panel[lon_panel["wave_zone"] == "central_2019"].copy()
    lon_central["city"] = "london_central_2019"
    lon_inner = lon_panel[lon_panel["wave_zone"] == "inner_2021"].copy()
    lon_inner["city"] = "london_inner_2021"
    lon_outer = lon_panel[lon_panel["wave_zone"] == "outer_2023"].copy()
    lon_outer["city"] = "london_outer_2023"
    lon_all_in = lon_panel[lon_panel["wave_zone"].isin(["central_2019", "inner_2021", "outer_2023"])].copy()
    lon_all_in["city"] = "london_all_inside_2023"

    # Build audited national & pan-European donor inventories
    nat_inv, full_eu_inv = _build_donor_inventories(uk_donors, fr_donors, nl_donors_all, eu_donors)

    # Anticipation & de-COVID exclusion calendars
    WAVE3_ANTICIPATION_MONTHS = (
        "2022-11", "2022-12", "2023-01", "2023-02", "2023-03",
        "2023-04", "2023-05", "2023-06", "2023-07", "2023-08",
    )
    COVID_ACUTE_EU_MONTHS = ("2020-03", "2020-04", "2020-05", "2020-06", "2020-07", "2020-08")
    COVID_UK_W2_MONTHS = ("2020-07", "2020-08", "2020-11", "2021-01")

    ALL_POLLS_FULL = ["no2_ug_m3", "nox_ug_m3", "no_ug_m3", "no2_nox_ratio", "pm25_ug_m3", "pm10_ug_m3"]

    # Map each donor DataFrame id -> documented pool-exclusion rationale key
    pool_excl_by_id: dict[int, str] = {
        id(uk_donors): DONOR_POOL_EXCLUSION_RATIONALE["uk_non_charging_caz"],
        id(uk_donors_pure): DONOR_POOL_EXCLUSION_RATIONALE["uk_pure_no_defra_cap"],
        id(fr_donors): DONOR_POOL_EXCLUSION_RATIONALE["fr_non_zfe_2025_vigilance"],
        id(nl_donors_urban): DONOR_POOL_EXCLUSION_RATIONALE["nl_urban_non_lez"],
        id(nl_donors_no_rtm): DONOR_POOL_EXCLUSION_RATIONALE["nl_urban_no_rtm_ring"],
        id(eu_pool_uk): DONOR_POOL_EXCLUSION_RATIONALE["eu_pool_uk"],
        id(eu_pool_fr): DONOR_POOL_EXCLUSION_RATIONALE["eu_pool_fr"],
        id(eu_pool_nl): DONOR_POOL_EXCLUSION_RATIONALE["eu_pool_nl"],
    }

    # Experiment specs:
    # (exp_id, pool_tag, tr_key, tr_df, don_df, enf_date, pre_cutoff, w_start, w_end, exclude_months, polls, run_boot, is_primary)
    experiments: list[tuple[Any, ...]] = [
        # --- A. CORE NATIONAL DONOR POOL EXPERIMENTS (purified & fixed; full multipollutant incl. PM2.5/PM10) ---
        ("london_wave1_central", "uk_non_charging_caz", "london_central_2019", lon_central, uk_donors, "2019-04-08", "2019-04-01", "2018-01-01", "2020-02-29", (), ALL_POLLS_FULL, True, True),
        ("london_wave2_inner", "uk_non_charging_caz", "london_inner_2021", lon_inner, uk_donors, "2021-10-25", "2021-10-01", "2020-07-01", "2023-08-28", (), ALL_POLLS_FULL, True, True),
        # Wave 3 PRIMARY: strictly excludes 2022-11..2023-08 anticipation window! (12 clean post-W2 pre-months 2021-11..2022-10)
        ("london_wave3_outer", "uk_non_charging_caz", "london_outer_2023", lon_outer, uk_donors, "2023-08-29", "2022-11-01", "2021-11-01", "2025-09-30", WAVE3_ANTICIPATION_MONTHS, ALL_POLLS_FULL, True, True),
        ("london_wave3_all_inside", "uk_non_charging_caz", "london_all_inside_2023", lon_all_in, uk_donors, "2023-08-29", "2022-11-01", "2021-11-01", "2025-09-30", WAVE3_ANTICIPATION_MONTHS, ALL_POLLS_FULL, True, True),
        ("paris_critair4_2021", "fr_non_zfe_2025_vigilance", "paris_inside", par_in, fr_donors, "2021-06-01", "2021-06-01", "2018-01-01", "2024-12-31", (), ALL_POLLS_FULL, True, False),
        # Amsterdam PRIMARY: purified urban-only NL non-LEZ (drops 5 rural towers, Maassluis industrial, Veldhoven!)
        ("amsterdam_euro6_2022", "nl_urban_non_lez", "amsterdam_inside", ams_in, nl_donors_urban, "2022-01-01", "2022-01-01", "2019-01-01", "2024-12-31", (), ALL_POLLS_FULL, True, True),
        ("amsterdam_euro6_2022_no_rtm_ring", "nl_urban_no_rtm_ring", "amsterdam_inside", ams_in, nl_donors_no_rtm, "2022-01-01", "2022-01-01", "2019-01-01", "2024-12-31", (), ["no2_ug_m3", "nox_ug_m3", "no_ug_m3", "no2_nox_ratio"], True, False),

        # --- B. PAN-EUROPEAN URBAN NON-LEZ EEA DONOR POOL EXPERIMENTS (N_co >= 25-40) ---
        ("london_wave1_central_eu_pool", "pan_european_urban_non_lez", "london_central_2019", lon_central, eu_pool_uk, "2019-04-08", "2019-04-01", "2018-01-01", "2020-02-29", (), ALL_POLLS_FULL, True, True),
        ("london_wave2_inner_eu_pool", "pan_european_urban_non_lez", "london_inner_2021", lon_inner, eu_pool_uk, "2021-10-25", "2021-10-01", "2020-07-01", "2023-08-28", (), ALL_POLLS_FULL, True, True),
        ("london_wave3_outer_eu_pool", "pan_european_urban_non_lez", "london_outer_2023", lon_outer, eu_pool_uk, "2023-08-29", "2022-11-01", "2021-11-01", "2025-09-30", WAVE3_ANTICIPATION_MONTHS, ALL_POLLS_FULL, True, True),
        ("london_wave3_all_inside_eu_pool", "pan_european_urban_non_lez", "london_all_inside_2023", lon_all_in, eu_pool_uk, "2023-08-29", "2022-11-01", "2021-11-01", "2025-09-30", WAVE3_ANTICIPATION_MONTHS, ALL_POLLS_FULL, True, True),
        # Paris PRIMARY Pan-EU: Pre-Olympics 2018-2023 (avoids 2024 Olympics traffic/security shock), full multipollutant!
        ("paris_critair4_2021_pre_olympics_eu_pool", "pan_european_urban_non_lez", "paris_inside", par_in, eu_pool_fr, "2021-06-01", "2021-06-01", "2018-01-01", "2023-12-31", (), ALL_POLLS_FULL, True, True),
        # Paris Sensitivity Pan-EU: Full 2018-2024 (including 2024 Olympics)
        ("paris_critair4_2021_eu_pool", "pan_european_urban_non_lez", "paris_inside", par_in, eu_pool_fr, "2021-06-01", "2021-06-01", "2018-01-01", "2024-12-31", (), ALL_POLLS_FULL, True, False),
        ("amsterdam_euro6_2022_eu_pool", "pan_european_urban_non_lez", "amsterdam_inside", ams_in, eu_pool_nl, "2022-01-01", "2022-01-01", "2019-01-01", "2024-12-31", (), ALL_POLLS_FULL, True, True),

        # --- C. EXPLICIT SENSITIVITIES (Wave 3 full-window, UK purity, De-COVID, Paris pre-Olympics FR) ---
        ("london_wave3_outer_incl_anticipation", "uk_non_charging_caz", "london_outer_2023", lon_outer, uk_donors, "2023-08-29", "2023-08-01", "2022-01-01", "2025-09-30", (), ["no2_ug_m3", "nox_ug_m3", "no_ug_m3"], True, False),
        ("london_wave3_all_inside_incl_anticipation", "uk_non_charging_caz", "london_all_inside_2023", lon_all_in, uk_donors, "2023-08-29", "2023-08-01", "2022-01-01", "2025-09-30", (), ["no2_ug_m3"], True, False),
        ("london_wave1_central_uk_pure", "uk_pure_no_defra_cap", "london_central_2019", lon_central, uk_donors_pure, "2019-04-08", "2019-04-01", "2018-01-01", "2020-02-29", (), ["no2_ug_m3"], True, False),
        ("london_wave2_inner_uk_pure", "uk_pure_no_defra_cap", "london_inner_2021", lon_inner, uk_donors_pure, "2021-10-25", "2021-10-01", "2020-07-01", "2023-08-28", (), ["no2_ug_m3"], True, False),
        ("london_wave3_outer_uk_pure", "uk_pure_no_defra_cap", "london_outer_2023", lon_outer, uk_donors_pure, "2023-08-29", "2022-11-01", "2021-11-01", "2025-09-30", WAVE3_ANTICIPATION_MONTHS, ["no2_ug_m3"], True, False),
        ("london_wave2_inner_decovid", "uk_non_charging_caz", "london_inner_2021", lon_inner, uk_donors, "2021-10-25", "2021-10-01", "2020-07-01", "2023-08-28", COVID_UK_W2_MONTHS, ["no2_ug_m3"], True, False),
        ("london_wave2_inner_eu_pool_decovid", "pan_european_urban_non_lez", "london_inner_2021", lon_inner, eu_pool_uk, "2021-10-25", "2021-10-01", "2020-07-01", "2023-08-28", COVID_UK_W2_MONTHS, ["no2_ug_m3"], True, False),
        ("paris_critair4_2021_decovid", "fr_non_zfe_2025_vigilance", "paris_inside", par_in, fr_donors, "2021-06-01", "2021-06-01", "2018-01-01", "2024-12-31", COVID_ACUTE_EU_MONTHS, ["no2_ug_m3"], True, False),
        ("paris_critair4_2021_eu_pool_decovid", "pan_european_urban_non_lez", "paris_inside", par_in, eu_pool_fr, "2021-06-01", "2021-06-01", "2018-01-01", "2024-12-31", COVID_ACUTE_EU_MONTHS, ["no2_ug_m3"], True, False),
        ("paris_critair4_2021_pre_olympics", "fr_non_zfe_2025_vigilance", "paris_inside", par_in, fr_donors, "2021-06-01", "2021-06-01", "2018-01-01", "2023-12-31", (), ALL_POLLS_FULL, True, False),
        ("amsterdam_euro6_2022_decovid", "nl_urban_non_lez", "amsterdam_inside", ams_in, nl_donors_urban, "2022-01-01", "2022-01-01", "2019-01-01", "2024-12-31", COVID_ACUTE_EU_MONTHS, ["no2_ug_m3"], True, False),
        ("amsterdam_euro6_2022_eu_pool_decovid", "pan_european_urban_non_lez", "amsterdam_inside", ams_in, eu_pool_nl, "2022-01-01", "2022-01-01", "2019-01-01", "2024-12-31", COVID_ACUTE_EU_MONTHS, ["no2_ug_m3"], True, False),
    ]

    # Cache Stage 1 station-monthly panels (fit ALL urban stations once, then filter site_class in O(1)!)
    norm_cache: dict[tuple[Any, ...], pd.DataFrame] = {}

    def _get_station_monthly(
        df_obj: pd.DataFrame,
        df_tag: str,
        poll: str,
        pre_cutoff: str,
        w_start: str,
        w_end: str,
        req_months: tuple[str, ...],
        log_scale: bool,
        sc_filt: str | None,
    ) -> pd.DataFrame:
        key = (df_tag, poll, pre_cutoff, w_start, w_end, req_months, log_scale)
        if key not in norm_cache:
            norm_cache[key] = _weather_normalize_station_monthly(
                df=df_obj,
                pollutant=poll,
                pre_cutoff_date=pre_cutoff,
                win_start=w_start,
                win_end=w_end,
                required_months=req_months,
                log_scale=log_scale,
                site_class_filter=None,
                strict_100pct_balance=True,
                max_workers=6,
            )
        base = norm_cache[key]
        if base.empty or sc_filt is None:
            return base
        return base[base["site_class"] == sc_filt].copy()

    res_rows: list[dict[str, Any]] = []
    wt_rows: list[dict[str, Any]] = []
    es_rows: list[dict[str, Any]] = []
    hd_rows: list[dict[str, Any]] = []
    pl_rows: list[dict[str, Any]] = []
    # Store per-donor Ferman-Pinto rescaled placebos for shared-donor joint wave comparisons
    wave_placebo_store: dict[tuple[str, str, str, str], dict[str, Any]] = {}

    print(f"[sdid] Running {len(experiments)} cross-city SDID experiments (log-primary + level companion)...", flush=True)

    for exp_idx, (
        exp_id,
        pool_tag,
        tr_key,
        tr_df,
        don_df,
        enf_date,
        pre_cutoff,
        w_start,
        w_end,
        excl_m,
        polls,
        run_boot,
        is_primary,
    ) in enumerate(experiments, start=1):
        print(f"  [sdid] ({exp_idx}/{len(experiments)}) {exp_id} [{pool_tag}]...", flush=True)
        req_months = tuple(_expected_months(w_start, w_end, enf_date, exclude_months=excl_m))
        don_tag = f"{pool_tag}_{id(don_df)}"
        tr_tag = f"{tr_key}_{id(tr_df)}"

        for poll in polls:
            # Site-type splits for NO2, primary NO, and NO2/NOx on primary experiments
            if poll == "no2_ug_m3" or (is_primary and poll in ("no_ug_m3", "no2_nox_ratio")):
                sc_list = [
                    ("all_sites", None),
                    ("roadside_kerbside", "roadside_kerbside"),
                    ("urban_background", "urban_background"),
                ]
            else:
                sc_list = [("all_sites", None)]

            is_ratio_poll = poll == "no2_nox_ratio"

            for sc_lbl, sc_filt in sc_list:
                # 1. Stage 1 leakage-free station-monthly normalization (LOG PRIMARY for concentrations; LEVEL for ratio)
                tr_st_log = _get_station_monthly(
                    tr_df, tr_tag, poll, pre_cutoff, w_start, w_end, req_months,
                    log_scale=(not is_ratio_poll), sc_filt=sc_filt,
                )
                dn_st_log = _get_station_monthly(
                    don_df, don_tag, poll, pre_cutoff, w_start, w_end, req_months,
                    log_scale=(not is_ratio_poll), sc_filt=sc_filt,
                )
                if tr_st_log.empty or dn_st_log.empty:
                    continue

                # Compute treated roadside share for site-type-matched all_sites city aggregation
                tr_rd_share: float | None = None
                if sc_lbl == "all_sites":
                    st_types = tr_st_log.drop_duplicates("station_id")["site_class"]
                    tr_rd_share = float((st_types == "roadside_kerbside").mean())

                tr_m_log = _aggregate_site_type_matched_city_monthly(tr_st_log, target_roadside_share=None)
                dn_m_log = _aggregate_site_type_matched_city_monthly(dn_st_log, target_roadside_share=tr_rd_share)

                built_log = _build_balanced_matrix(
                    tr_m_log, tr_key, dn_m_log, enf_date, exclude_months=excl_m, require_full_balance=True
                )
                if built_log is None:
                    continue
                Y_co_log, y_tr_log, donor_names, months, t_pre = built_log

                # Station counts per unit for Ferman & Pinto Eq. 7 cluster-size variance model
                tr_n_st = float(tr_st_log["station_id"].nunique())
                dn_n_st_map = dn_st_log.groupby("city")["station_id"].nunique().to_dict()
                co_n_st = np.array([float(dn_n_st_map.get(d, 1)) for d in donor_names], dtype=float)

                # Run PRIMARY log-scale SDID inference (or level-scale for bounded NO2/NOx ratio)
                try:
                    sd_log = run_sdid_inference(
                        Y_co_log, y_tr_log, t_pre=t_pre, k_match=min(5, len(donor_names)),
                        n_stations_tr=tr_n_st, n_stations_co=co_n_st,
                    )
                except Exception as exc:
                    print(f"  [sdid] Warning log {exp_id}/{poll}/{sc_lbl}: {exc}", flush=True)
                    continue

                # 2. Companion LEVEL-scale Stage 1 leakage-free -> SDID (identical balanced stations & months)
                if is_ratio_poll:
                    sd_lvl = sd_log
                    Y_co_lvl, y_tr_lvl = Y_co_log, y_tr_log
                else:
                    tr_st_lvl = _get_station_monthly(
                        tr_df, tr_tag, poll, pre_cutoff, w_start, w_end, req_months,
                        log_scale=False, sc_filt=sc_filt,
                    )
                    dn_st_lvl = _get_station_monthly(
                        don_df, don_tag, poll, pre_cutoff, w_start, w_end, req_months,
                        log_scale=False, sc_filt=sc_filt,
                    )
                    tr_m_lvl = _aggregate_site_type_matched_city_monthly(tr_st_lvl, target_roadside_share=None)
                    dn_m_lvl = _aggregate_site_type_matched_city_monthly(dn_st_lvl, target_roadside_share=tr_rd_share)
                    built_lvl = _build_balanced_matrix(
                        tr_m_lvl, tr_key, dn_m_lvl, enf_date, exclude_months=excl_m, require_full_balance=True
                    )
                    if built_lvl is None:
                        continue
                    Y_co_lvl, y_tr_lvl, lvl_donors, _, t_pre_lvl = built_lvl
                    # Align donor order exactly with log matrix
                    if lvl_donors != donor_names:
                        idx_map = {d: i for i, d in enumerate(lvl_donors)}
                        common_d = [d for d in donor_names if d in idx_map]
                        if len(common_d) < 3:
                            continue
                        Y_co_lvl = Y_co_lvl[[idx_map[d] for d in common_d]]
                        lvl_co_n_st = np.array([float(dn_n_st_map.get(d, 1)) for d in common_d], dtype=float)
                    else:
                        lvl_co_n_st = co_n_st
                    try:
                        sd_lvl = run_sdid_inference(
                            Y_co_lvl, y_tr_lvl, t_pre=t_pre_lvl, k_match=min(5, Y_co_lvl.shape[0]),
                            n_stations_tr=tr_n_st, n_stations_co=lvl_co_n_st,
                        )
                    except Exception as exc:
                        print(f"  [sdid] Warning lvl {exp_id}/{poll}/{sc_lbl}: {exc}", flush=True)
                        continue

                # Store Ferman-Pinto rescaled donor placebos for joint London wave comparison tests
                if exp_id.startswith("london_wave") and not is_ratio_poll and sc_lbl in ("all_sites", "roadside_kerbside"):
                    rp_map = {
                        donor_names[idx]: float(sd_log.rescaled_placebos[k])
                        for k, idx in enumerate(sd_log.valid_donor_indices)
                        if k < len(sd_log.rescaled_placebos) and np.isfinite(sd_log.rescaled_placebos[k])
                    }
                    wave_placebo_store[(exp_id, pool_tag, poll, sc_lbl)] = {
                        "tau_log": float(sd_log.tau_sdid),
                        "se_fp_log": float(sd_log.se_fp),
                        "ci_low_fp_log": float(sd_log.ci_low_fp),
                        "ci_high_fp_log": float(sd_log.ci_high_fp),
                        "df": max(1, len(sd_log.rescaled_placebos) - 1),
                        "rescaled_placebos": rp_map,
                    }

                # 3. Stage 1 -> Stage 2 two-way (city + month) block bootstrap SE (SI diagnostic only; )
                se_s12_log = p_s12_log = ci_lo_s12_log = ci_hi_s12_log = float("nan")
                se_s12_lvl = p_s12_lvl = float("nan")
                boot_mode_lbl = ""
                n_boot_ok_val = 0
                if run_boot and n_boot_stage12 > 0 and (poll in ("no2_ug_m3", "nox_ug_m3", "no_ug_m3", "no2_nox_ratio") or sc_lbl == "all_sites"):
                    tr_bal_sids = set(tr_st_log["station_id"].unique())
                    dn_bal_sids = set(dn_st_log["station_id"].unique())
                    tr_daily_bal = tr_df[tr_df["station_id"].isin(tr_bal_sids)]
                    dn_daily_bal = don_df[don_df["station_id"].isin(dn_bal_sids)]
                    b_log = compute_stage12_block_bootstrap(
                        tr_daily=tr_daily_bal,
                        don_daily=dn_daily_bal,
                        treated_key=tr_key,
                        donor_keys=donor_names,
                        pollutant=poll,
                        enf_date=enf_date,
                        pre_cutoff_date=pre_cutoff,
                        keep_months=months,
                        log_scale=(not is_ratio_poll),
                        n_boot=n_boot_stage12,
                        max_workers=12,
                        tau_obs=sd_log.tau_sdid,
                        resample_cities=True,
                        resample_treated_stations=True,
                        target_roadside_share=tr_rd_share,
                    )
                    se_s12_log = b_log.se_boot
                    p_s12_log = b_log.p_boot_empirical
                    ci_lo_s12_log = b_log.ci_low_95
                    ci_hi_s12_log = b_log.ci_high_95
                    boot_mode_lbl = b_log.resample_mode
                    n_boot_ok_val = int(b_log.n_boot_ok)
                    if is_ratio_poll:
                        se_s12_lvl, p_s12_lvl = se_s12_log, p_s12_log
                    elif poll == "no2_ug_m3" and sc_lbl == "all_sites":
                        b_lvl = compute_stage12_block_bootstrap(
                            tr_daily=tr_daily_bal,
                            don_daily=dn_daily_bal,
                            treated_key=tr_key,
                            donor_keys=donor_names,
                            pollutant=poll,
                            enf_date=enf_date,
                            pre_cutoff_date=pre_cutoff,
                            keep_months=months,
                            log_scale=False,
                            n_boot=n_boot_stage12,
                            max_workers=12,
                            tau_obs=sd_lvl.tau_sdid,
                            resample_cities=True,
                            resample_treated_stations=True,
                            target_roadside_share=tr_rd_share,
                        )
                        se_s12_lvl = b_lvl.se_boot
                        p_s12_lvl = b_lvl.p_boot_empirical

                pre_tr_mean = float(np.mean(y_tr_lvl[:t_pre]))
                pct_sdid_lvl = 100.0 * sd_lvl.tau_sdid / pre_tr_mean if pre_tr_mean > 0 else float("nan")
                pct_sdid_log = float(100.0 * (np.exp(sd_log.tau_sdid) - 1.0)) if not is_ratio_poll else float("nan")
                is_prim_pool, pool_role = classify_primary_donor_pool(exp_id, pool_tag)

                # Zero-centered Student-t companion 95% CIs + exact test-inverted permutation 95% CIs
                ci_lo_fp_pct_log = float(100.0 * (np.exp(sd_log.ci_low_fp) - 1.0)) if (not is_ratio_poll and np.isfinite(sd_log.ci_low_fp)) else float("nan")
                ci_hi_fp_pct_log = float(100.0 * (np.exp(sd_log.ci_high_fp) - 1.0)) if (not is_ratio_poll and np.isfinite(sd_log.ci_high_fp)) else float("nan")
                ci_lo_fp_perm_pct_log = float(100.0 * (np.exp(sd_log.ci_low_fp_perm) - 1.0)) if (not is_ratio_poll and np.isfinite(sd_log.ci_low_fp_perm)) else float("nan")
                ci_hi_fp_perm_pct_log = float(100.0 * (np.exp(sd_log.ci_high_fp_perm) - 1.0)) if (not is_ratio_poll and np.isfinite(sd_log.ci_high_fp_perm)) else float("nan")
                ci_lo_fp_pct_lvl = float(100.0 * sd_lvl.ci_low_fp / pre_tr_mean) if (pre_tr_mean > 0 and np.isfinite(sd_lvl.ci_low_fp)) else float("nan")
                ci_hi_fp_pct_lvl = float(100.0 * sd_lvl.ci_high_fp / pre_tr_mean) if (pre_tr_mean > 0 and np.isfinite(sd_lvl.ci_high_fp)) else float("nan")

                sd_prim = sd_lvl if is_ratio_poll else sd_log
                primary_est = sd_prim.tau_sdid
                primary_se = sd_prim.se_fp
                primary_p = sd_prim.p_fp_perm
                ci_low_prim, ci_high_prim, ci_low_pct_prim, ci_high_pct_prim, ci_method_prim = _resolve_primary_fp_ci(
                    sd_prim, is_ratio=is_ratio_poll, pre_tr_mean=pre_tr_mean
                )

                res_rows.append(
                    {
                        "experiment": exp_id,
                        "donor_pool": pool_tag,
                        "donor_pool_exclusions": pool_excl_by_id.get(id(don_df), pool_tag),
                        "treated_city": tr_key,
                        "pollutant": poll,
                        "site_class": sc_lbl,
                        "primary_scale": "level_ratio" if is_ratio_poll else "log_stage1_dml",
                        "primary_inference_method": PRIMARY_INFERENCE_METHOD,
                        "primary_donor_pool_rule": PRIMARY_DONOR_POOL_RULE,
                        "is_primary_donor_pool": bool(is_prim_pool),
                        "donor_pool_role": pool_role,
                        "primary_est": primary_est,
                        "primary_se": primary_se,
                        "primary_p_value": primary_p,
                        "ci_method": ci_method_prim,
                        "perm_ci_95_achievable": bool(sd_prim.perm_ci_95_achievable),
                        "fp_df_t": int(sd_prim.fp_df_t),
                        "ci_low": ci_low_prim,
                        "ci_high": ci_high_prim,
                        "ci_low_pct": ci_low_pct_prim,
                        "ci_high_pct": ci_high_pct_prim,
                        "anticipation_excluded": bool(len(excl_m) > 0 and "2022-11" in excl_m),
                        "decovid_excluded": bool(len(excl_m) > 0 and "2020-08" in excl_m),
                        "station_balance_rule": "100pct_strict_balanced",
                        "matched_roadside_share": tr_rd_share if tr_rd_share is not None else float("nan"),
                        "enforcement_date": enf_date,
                        "pre_cutoff_date": pre_cutoff,
                        "window": f"{w_start}..{w_end}",
                        "n_donors": sd_log.n_donors,
                        "n_treated_stations": int(tr_n_st),
                        "t_pre_months": sd_log.t_pre,
                        "t_post_months": sd_log.t_post,
                        "pre_treated_mean": pre_tr_mean,
                        # PRIMARY LOG-SCALE Stage 1 DML -> SDID (or level for NO2/NOx ratio)
                        "tau_sdid_log": sd_log.tau_sdid if not is_ratio_poll else float("nan"),
                        "pct_sdid_log": pct_sdid_log,
                        "se_placebo_log": sd_log.se_placebo if not is_ratio_poll else float("nan"),
                        "p_value_t_log": sd_log.p_value_t if not is_ratio_poll else float("nan"),
                        "p_value_perm_log": sd_log.p_value_perm if not is_ratio_poll else float("nan"),
                        "se_fp_log": sd_log.se_fp if not is_ratio_poll else float("nan"),
                        "p_fp_t_log": sd_log.p_fp_t if not is_ratio_poll else float("nan"),
                        "p_fp_perm_log": sd_log.p_fp_perm if not is_ratio_poll else float("nan"),
                        "ci_low_fp_log": sd_log.ci_low_fp if not is_ratio_poll else float("nan"),
                        "ci_high_fp_log": sd_log.ci_high_fp if not is_ratio_poll else float("nan"),
                        "ci_low_fp_pct_log": ci_lo_fp_pct_log,
                        "ci_high_fp_pct_log": ci_hi_fp_pct_log,
                        "ci_low_fp_perm_log": sd_log.ci_low_fp_perm if not is_ratio_poll else float("nan"),
                        "ci_high_fp_perm_log": sd_log.ci_high_fp_perm if not is_ratio_poll else float("nan"),
                        "ci_low_fp_perm_pct_log": ci_lo_fp_perm_pct_log,
                        "ci_high_fp_perm_pct_log": ci_hi_fp_perm_pct_log,
                        "se_fp_size_log": sd_log.se_fp_size if not is_ratio_poll else float("nan"),
                        "p_fp_size_perm_log": sd_log.p_fp_size_perm if not is_ratio_poll else float("nan"),
                        "se_stage12_boot_log": se_s12_log if not is_ratio_poll else float("nan"),
                        "p_stage12_boot_log": p_s12_log if not is_ratio_poll else float("nan"),
                        "ci_low_stage12_boot_log": ci_lo_s12_log if not is_ratio_poll else float("nan"),
                        "ci_high_stage12_boot_log": ci_hi_s12_log if not is_ratio_poll else float("nan"),
                        "boot_resample_mode": boot_mode_lbl,
                        "n_boot_draws": n_boot_ok_val,
                        "p_conformal_cwz_log": sd_log.p_conformal_cwz if not is_ratio_poll else float("nan"),
                        "cwz_adf_p_log": sd_log.cwz_adf_p if not is_ratio_poll else float("nan"),
                        "cwz_ar1_rho_log": sd_log.cwz_ar1_rho if not is_ratio_poll else float("nan"),
                        "cwz_stationary_ok_log": sd_log.cwz_stationary_ok if not is_ratio_poll else False,
                        "pre_rmspe_sdid_log": sd_log.pre_rmspe_sdid if not is_ratio_poll else float("nan"),
                        "max_lambda_weight_log": sd_log.max_lambda_weight if not is_ratio_poll else float("nan"),
                        "eff_t_pre_log": sd_log.eff_t_pre if not is_ratio_poll else float("nan"),
                        "honestdid_delta_pre_max_log": sd_log.honestdid_delta_pre_max if not is_ratio_poll else float("nan"),
                        "honestdid_avg_horizon_factor_log": sd_log.honestdid_avg_horizon_factor if not is_ratio_poll else float("nan"),
                        "honestdid_mbar_breakdown_log": sd_log.honestdid_mbar_breakdown if not is_ratio_poll else float("nan"),
                        "honestdid_ci_lo_mbar05_log": sd_log.honestdid_ci_lo_mbar05 if not is_ratio_poll else float("nan"),
                        "honestdid_ci_hi_mbar05_log": sd_log.honestdid_ci_hi_mbar05 if not is_ratio_poll else float("nan"),
                        "honestdid_ci_lo_mbar10_log": sd_log.honestdid_ci_lo_mbar10 if not is_ratio_poll else float("nan"),
                        "honestdid_ci_hi_mbar10_log": sd_log.honestdid_ci_hi_mbar10 if not is_ratio_poll else float("nan"),
                        "jackknife_min_log": sd_log.jackknife_min if not is_ratio_poll else float("nan"),
                        "jackknife_max_log": sd_log.jackknife_max if not is_ratio_poll else float("nan"),
                        # LEVEL-SCALE COMPANION (backward-compatible column names + Ferman-Pinto / HonestDiD / lambda diagnostics)
                        "tau_sdid": sd_lvl.tau_sdid,
                        "se_placebo": sd_lvl.se_placebo,
                        "p_value_t": sd_lvl.p_value_t,
                        "p_value_normal": sd_lvl.p_value_normal,
                        "p_value_perm": sd_lvl.p_value_perm,
                        "min_possible_perm_p": sd_lvl.min_possible_perm_p,
                        "se_fp": sd_lvl.se_fp,
                        "p_fp_t": sd_lvl.p_fp_t,
                        "p_fp_perm": sd_lvl.p_fp_perm,
                        "ci_low_fp": sd_lvl.ci_low_fp,
                        "ci_high_fp": sd_lvl.ci_high_fp,
                        "ci_low_fp_perm": sd_lvl.ci_low_fp_perm,
                        "ci_high_fp_perm": sd_lvl.ci_high_fp_perm,
                        "ci_low_fp_pct_level": ci_lo_fp_pct_lvl,
                        "ci_high_fp_pct_level": ci_hi_fp_pct_lvl,
                        "se_stage12_boot": se_s12_lvl,
                        "p_stage12_boot": p_s12_lvl,
                        "p_conformal_cwz": sd_lvl.p_conformal_cwz,
                        "cwz_adf_p": sd_lvl.cwz_adf_p,
                        "cwz_ar1_rho": sd_lvl.cwz_ar1_rho,
                        "cwz_stationary_ok": sd_lvl.cwz_stationary_ok,
                        "ci_low_95": sd_lvl.ci_low_95,
                        "ci_high_95": sd_lvl.ci_high_95,
                        "pct_of_pre_mean": pct_sdid_lvl,
                        "max_lambda_weight": sd_lvl.max_lambda_weight,
                        "eff_t_pre": sd_lvl.eff_t_pre,
                        "honestdid_mbar_breakdown": sd_lvl.honestdid_mbar_breakdown,
                        "tau_did": sd_lvl.tau_did,
                        "se_did_placebo": sd_lvl.se_did_placebo,
                        "p_did_t": sd_lvl.p_did_t,
                        "tau_sc": sd_lvl.tau_sc,
                        "tau_matched_did": sd_lvl.tau_matched_did,
                        "pre_rmspe_sdid": sd_lvl.pre_rmspe_sdid,
                        "pre_rmspe_did": sd_lvl.pre_rmspe_did,
                        "rmspe_ratio_perm_p": sd_lvl.pre_rmspe_ratio_perm_p,
                        "jackknife_min": sd_lvl.jackknife_min,
                        "jackknife_max": sd_lvl.jackknife_max,
                    }
                )

                # Save HonestDiD sensitivity grid for NO2 (all_sites & roadside) and PM2.5/PM10 (all_sites)
                if (poll == "no2_ug_m3" and sc_lbl in ("all_sites", "roadside_kerbside")) or (
                    poll in ("pm25_ug_m3", "pm10_ug_m3") and sc_lbl == "all_sites"
                ):
                    for scale_lbl, hd_list in [("log", sd_log.honestdid_rows), ("level", sd_lvl.honestdid_rows)]:
                        for hr in hd_list:
                            hd_rows.append(
                                {
                                    "experiment": exp_id,
                                    "donor_pool": pool_tag,
                                    "pollutant": poll,
                                    "site_class": sc_lbl,
                                    "scale": scale_lbl,
                                    "m_bar": hr.m_bar,
                                    "max_bias": hr.max_bias,
                                    "id_set_low": hr.id_set_low,
                                    "id_set_high": hr.id_set_high,
                                    "ci_low_95": hr.ci_low_95,
                                    "ci_high_95": hr.ci_high_95,
                                    "excludes_zero": hr.excludes_zero,
                                }
                            )

                # Save donor weights & event-study trajectories (1 primary NO2 all_sites row per experiment)
                if sc_lbl == "all_sites" and poll == "no2_ug_m3":
                    for dname, wv_log, wv_lvl in zip(donor_names, sd_log.omega, sd_lvl.omega):
                        wt_rows.append(
                            {
                                "experiment": exp_id,
                                "donor_pool": pool_tag,
                                "pollutant": poll,
                                "donor_city_id": dname,
                                "omega_weight": float(wv_log),
                                "omega_weight_level": float(wv_lvl),
                            }
                        )
                    synth_lvl = sd_lvl.omega_intercept + (sd_lvl.omega @ Y_co_lvl)
                    synth_log = sd_log.omega_intercept + (sd_log.omega @ Y_co_log)
                    enf_ym = pd.Timestamp(enf_date).to_period("M").strftime("%Y-%m")
                    enf_idx = next((i for i, m in enumerate(months) if m >= enf_ym), t_pre)
                    for idx_m, ym in enumerate(months):
                        es_rows.append(
                            {
                                "experiment": exp_id,
                                "donor_pool": pool_tag,
                                "pollutant": poll,
                                "ym": ym,
                                "rel_month": int(idx_m - enf_idx),
                                "treated_wn": float(y_tr_lvl[idx_m]),
                                "synthetic_wn": float(synth_lvl[idx_m]),
                                "gap_tr_minus_synth": float(y_tr_lvl[idx_m] - synth_lvl[idx_m]),
                                "lambda_weight": float(sd_lvl.lam[idx_m]) if idx_m < t_pre else 0.0,
                                "treated_wn_log": float(y_tr_log[idx_m]),
                                "synthetic_wn_log": float(synth_log[idx_m]),
                                "gap_tr_minus_synth_log": float(y_tr_log[idx_m] - synth_log[idx_m]),
                                "lambda_weight_log": float(sd_log.lam[idx_m]) if idx_m < t_pre else 0.0,
                            }
                        )

    # -----------------------------------------------------------------------
    # Leakage-Free In-Time Backdated Placebos (ALL SITES + TRUE ROADSIDE!)
    # Strictly truncates daily data to `date < real_pre_end` BEFORE fitting Stage 1 DML!
    # -----------------------------------------------------------------------
    intime_jobs: list[tuple[str, str, str, pd.DataFrame, pd.DataFrame, str, str, str, str]] = [
        # (exp_id, pool_tag, tr_key, tr_df, don_df, pl_label, fake_date, real_enf_date, pre_win_start, pre_win_end_strict)
        ("london_wave1_central", "uk_non_charging_caz", "london_central_2019", lon_central, uk_donors, "pre_midpoint_2018_09", "2018-09-01", "2019-04-08", "2018-01-01", "2019-03-31"),
        ("london_wave2_inner", "uk_non_charging_caz", "london_inner_2021", lon_inner, uk_donors, "pre_midpoint_2021_03", "2021-03-01", "2021-10-25", "2020-07-01", "2021-09-30"),
        # Wave 3 anticipation-period placebo (tests 2022-11..2023-07 strictly before 2023-08-29 enforcement!)
        ("london_wave3_outer", "uk_non_charging_caz", "london_outer_2023", lon_outer, uk_donors, "announcement_2022_11", "2022-11-01", "2023-08-29", "2021-11-01", "2023-07-31"),
        ("london_wave3_all_inside", "uk_non_charging_caz", "london_all_inside_2023", lon_all_in, uk_donors, "announcement_2022_11", "2022-11-01", "2023-08-29", "2021-11-01", "2023-07-31"),
        ("paris_critair4_2021", "fr_non_zfe_2025_vigilance", "paris_inside", par_in, fr_donors, "minus_12m_2020_06", "2020-06-01", "2021-06-01", "2018-01-01", "2021-05-31"),
        ("paris_critair4_2021", "fr_non_zfe_2025_vigilance", "paris_inside", par_in, fr_donors, "critair5_2019_07", "2019-07-01", "2021-06-01", "2018-01-01", "2021-05-31"),
        ("amsterdam_euro6_2022", "nl_urban_non_lez", "amsterdam_inside", ams_in, nl_donors_urban, "minus_12m_2021_01", "2021-01-01", "2022-01-01", "2019-01-01", "2021-12-31"),
        ("amsterdam_euro6_2022", "nl_urban_non_lez", "amsterdam_inside", ams_in, nl_donors_urban, "euro4_2020_11", "2020-11-01", "2022-01-01", "2019-01-01", "2021-12-31"),
        # Pan-European donor pool in-time placebos
        ("london_wave1_central_eu_pool", "pan_european_urban_non_lez", "london_central_2019", lon_central, eu_pool_uk, "pre_midpoint_2018_09", "2018-09-01", "2019-04-08", "2018-01-01", "2019-03-31"),
        ("london_wave2_inner_eu_pool", "pan_european_urban_non_lez", "london_inner_2021", lon_inner, eu_pool_uk, "pre_midpoint_2021_03", "2021-03-01", "2021-10-25", "2020-07-01", "2021-09-30"),
        ("london_wave3_outer_eu_pool", "pan_european_urban_non_lez", "london_outer_2023", lon_outer, eu_pool_uk, "announcement_2022_11", "2022-11-01", "2023-08-29", "2021-11-01", "2023-07-31"),
        ("paris_critair4_2021_eu_pool", "pan_european_urban_non_lez", "paris_inside", par_in, eu_pool_fr, "minus_12m_2020_06", "2020-06-01", "2021-06-01", "2018-01-01", "2021-05-31"),
        ("paris_critair4_2021_eu_pool", "pan_european_urban_non_lez", "paris_inside", par_in, eu_pool_fr, "critair5_2019_07", "2019-07-01", "2021-06-01", "2018-01-01", "2021-05-31"),
        ("amsterdam_euro6_2022_eu_pool", "pan_european_urban_non_lez", "amsterdam_inside", ams_in, eu_pool_nl, "minus_12m_2021_01", "2021-01-01", "2022-01-01", "2019-01-01", "2021-12-31"),
        ("amsterdam_euro6_2022_eu_pool", "pan_european_urban_non_lez", "amsterdam_inside", ams_in, eu_pool_nl, "euro4_2020_11", "2020-11-01", "2022-01-01", "2019-01-01", "2021-12-31"),
    ]

    print(f"[sdid-placebo] Running {len(intime_jobs)} leakage-free in-time placebos (all_sites + roadside)...", flush=True)
    for (
        exp_id, pool_tag, tr_key, tr_df, don_df, pl_label, fake_date, real_enf_date, pre_start, pre_end
    ) in intime_jobs:
        # HARD LEAKAGE GUARD: physically drop ALL rows >= real_enf_date BEFORE Stage 1 DML!
        dt_real = pd.Timestamp(real_enf_date)
        tr_strict_pre = tr_df[pd.to_datetime(tr_df["date"]) < dt_real].copy()
        dn_strict_pre = don_df[pd.to_datetime(don_df["date"]) < dt_real].copy()
        req_m_pl = tuple(_expected_months(pre_start, pre_end, fake_date, exclude_months=()))

        # Fit Stage 1 DML strictly pre-enforcement ONCE for all urban stations, then slice site_class
        tr_st_log_all = _weather_normalize_station_monthly(
            tr_strict_pre, "no2_ug_m3", pre_cutoff_date=fake_date,
            win_start=pre_start, win_end=pre_end, required_months=req_m_pl,
            log_scale=True, site_class_filter=None, strict_100pct_balance=True, max_workers=6,
        )
        dn_st_log_all = _weather_normalize_station_monthly(
            dn_strict_pre, "no2_ug_m3", pre_cutoff_date=fake_date,
            win_start=pre_start, win_end=pre_end, required_months=req_m_pl,
            log_scale=True, site_class_filter=None, strict_100pct_balance=True, max_workers=6,
        )
        tr_st_lvl_all = _weather_normalize_station_monthly(
            tr_strict_pre, "no2_ug_m3", pre_cutoff_date=fake_date,
            win_start=pre_start, win_end=pre_end, required_months=req_m_pl,
            log_scale=False, site_class_filter=None, strict_100pct_balance=True, max_workers=6,
        )
        dn_st_lvl_all = _weather_normalize_station_monthly(
            dn_strict_pre, "no2_ug_m3", pre_cutoff_date=fake_date,
            win_start=pre_start, win_end=pre_end, required_months=req_m_pl,
            log_scale=False, site_class_filter=None, strict_100pct_balance=True, max_workers=6,
        )
        if tr_st_log_all.empty or dn_st_log_all.empty or tr_st_lvl_all.empty or dn_st_lvl_all.empty:
            continue

        for sc_lbl, sc_filt in [("all_sites", None), ("roadside_kerbside", "roadside_kerbside")]:
            tr_st_log = tr_st_log_all if sc_filt is None else tr_st_log_all[tr_st_log_all["site_class"] == sc_filt]
            dn_st_log = dn_st_log_all if sc_filt is None else dn_st_log_all[dn_st_log_all["site_class"] == sc_filt]
            tr_st_lvl = tr_st_lvl_all if sc_filt is None else tr_st_lvl_all[tr_st_lvl_all["site_class"] == sc_filt]
            dn_st_lvl = dn_st_lvl_all if sc_filt is None else dn_st_lvl_all[dn_st_lvl_all["site_class"] == sc_filt]
            if tr_st_log.empty or dn_st_log.empty or tr_st_lvl.empty or dn_st_lvl.empty:
                continue

            tr_rd_sh = (
                float((tr_st_log.drop_duplicates("station_id")["site_class"] == "roadside_kerbside").mean())
                if sc_lbl == "all_sites"
                else None
            )
            tr_m_log = _aggregate_site_type_matched_city_monthly(tr_st_log, target_roadside_share=None)
            dn_m_log = _aggregate_site_type_matched_city_monthly(dn_st_log, target_roadside_share=tr_rd_sh)
            built_pl_log = _build_balanced_matrix(
                tr_m_log, tr_key, dn_m_log, fake_date, require_full_balance=True
            )
            if built_pl_log is None:
                continue
            Y_pl_log, y_pl_log, pl_donors, pl_months, t_pre_pl = built_pl_log

            tr_m_lvl = _aggregate_site_type_matched_city_monthly(tr_st_lvl, target_roadside_share=None)
            dn_m_lvl = _aggregate_site_type_matched_city_monthly(dn_st_lvl, target_roadside_share=tr_rd_sh)
            built_pl_lvl = _build_balanced_matrix(
                tr_m_lvl, tr_key, dn_m_lvl, fake_date, require_full_balance=True
            )
            if built_pl_lvl is None:
                continue
            Y_pl_lvl, y_pl_lvl, _, _, t_pre_pl_lvl = built_pl_lvl

            pl_tr_n_st = float(tr_st_log["station_id"].nunique())
            pl_dn_n_map = dn_st_log.groupby("city")["station_id"].nunique().to_dict()
            pl_co_n_st = np.array([float(pl_dn_n_map.get(d, 1)) for d in pl_donors], dtype=float)

            try:
                sd_pl_log = run_sdid_inference(
                    Y_pl_log, y_pl_log, t_pre=t_pre_pl, k_match=min(5, len(pl_donors)),
                    n_stations_tr=pl_tr_n_st, n_stations_co=pl_co_n_st,
                )
                sd_pl_lvl = run_sdid_inference(
                    Y_pl_lvl, y_pl_lvl, t_pre=t_pre_pl_lvl, k_match=min(5, Y_pl_lvl.shape[0]),
                    n_stations_tr=pl_tr_n_st, n_stations_co=pl_co_n_st[: Y_pl_lvl.shape[0]],
                )
                pl_rows.append(
                    {
                        "experiment": exp_id,
                        "donor_pool": pool_tag,
                        "site_class": sc_lbl,
                        "placebo_label": pl_label,
                        "fake_enforcement_date": fake_date,
                        "real_enforcement_date": real_enf_date,
                        "pre_window_months": f"{pl_months[0]}..{pl_months[-1]}",
                        "stage1_refit_strictly_pre": True,
                        "primary_inference_method": PRIMARY_INFERENCE_METHOD,
                        "primary_p_value": sd_pl_log.p_fp_perm,
                        "n_donors": sd_pl_log.n_donors,
                        "t_pre_placebo": sd_pl_log.t_pre,
                        "t_post_placebo": sd_pl_log.t_post,
                        "tau_sdid_log": sd_pl_log.tau_sdid,
                        "pct_sdid_log": float(100.0 * (np.exp(sd_pl_log.tau_sdid) - 1.0)),
                        "se_placebo_log": sd_pl_log.se_placebo,
                        "p_value_t_log": sd_pl_log.p_value_t,
                        "se_fp_log": sd_pl_log.se_fp,
                        "p_fp_t_log": sd_pl_log.p_fp_t,
                        "p_fp_perm_log": sd_pl_log.p_fp_perm,
                        "se_fp_size_log": sd_pl_log.se_fp_size,
                        "p_fp_size_perm_log": sd_pl_log.p_fp_size_perm,
                        "ci_low_fp_log": sd_pl_log.ci_low_fp,
                        "ci_high_fp_log": sd_pl_log.ci_high_fp,
                        "ci_low_fp_perm_log": sd_pl_log.ci_low_fp_perm,
                        "ci_high_fp_perm_log": sd_pl_log.ci_high_fp_perm,
                        "perm_ci_95_achievable": bool(sd_pl_log.perm_ci_95_achievable),
                        "p_conformal_cwz_log": sd_pl_log.p_conformal_cwz,
                        "cwz_adf_p_log": sd_pl_log.cwz_adf_p,
                        "cwz_ar1_rho_log": sd_pl_log.cwz_ar1_rho,
                        "cwz_stationary_ok_log": sd_pl_log.cwz_stationary_ok,
                        "tau_sdid": sd_pl_lvl.tau_sdid,
                        "se_placebo": sd_pl_lvl.se_placebo,
                        "p_value_t": sd_pl_lvl.p_value_t,
                        "p_value_perm": sd_pl_lvl.p_value_perm,
                        "se_fp": sd_pl_lvl.se_fp,
                        "p_fp_t": sd_pl_lvl.p_fp_t,
                        "p_fp_perm": sd_pl_lvl.p_fp_perm,
                        "p_fp_size_perm": sd_pl_lvl.p_fp_size_perm,
                        "p_conformal_cwz": sd_pl_lvl.p_conformal_cwz,
                        "cwz_stationary_ok": sd_pl_lvl.cwz_stationary_ok,
                        "pre_rmspe_sdid": sd_pl_lvl.pre_rmspe_sdid,
                        "pre_rmspe_sdid_log": sd_pl_log.pre_rmspe_sdid,
                    }
                )
            except Exception as exc:
                print(f"  [sdid-placebo] Warning {exp_id}/{sc_lbl}/{pl_label}: {exc}", flush=True)

    res_df = pd.DataFrame(res_rows)
    wt_df = pd.DataFrame(wt_rows)
    es_df = pd.DataFrame(es_rows)
    hd_df = pd.DataFrame(hd_rows)
    pl_df = pd.DataFrame(pl_rows)

    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    nat_inv.to_csv(OUTPUT_TABLES_DIR / "donor_city_inventory.csv", index=False)
    full_eu_inv.to_csv(OUTPUT_TABLES_DIR / "sdid_donor_inventory_eu.csv", index=False)
    res_df.to_csv(OUTPUT_TABLES_DIR / "sdid_cross_city_results.csv", index=False)
    wt_df.to_csv(OUTPUT_TABLES_DIR / "sdid_donor_weights.csv", index=False)
    es_df.to_csv(OUTPUT_TABLES_DIR / "sdid_event_study.csv", index=False)
    hd_df.to_csv(OUTPUT_TABLES_DIR / "sdid_honestdid_bounds.csv", index=False)
    pl_df.to_csv(OUTPUT_TABLES_DIR / "sdid_intime_placebos.csv", index=False)

    # Formal joint & pairwise London wave comparison tests 
    wave_comp_df = _build_london_wave_comparison_table(wave_placebo_store)
    wave_comp_df.to_csv(OUTPUT_TABLES_DIR / "london_wave_comparison_tests.csv", index=False)

    print(
        f"[sdid] Saved {len(nat_inv)} national donors, {len(full_eu_inv)} pan-EU urban donors, "
        f"{len(res_df)} SDID results, {len(hd_df)} HonestDiD bounds, {len(pl_df)} leakage-free placebos & "
        f"{len(wave_comp_df)} joint wave-comparison test rows.",
        flush=True,
    )
    return {
        "inventory": nat_inv,
        "inventory_eu": full_eu_inv,
        "results": res_df,
        "weights": wt_df,
        "event_study": es_df,
        "honestdid": hd_df,
        "placebos": pl_df,
        "wave_comparisons": wave_comp_df,
    }


def _build_london_wave_comparison_table(
    wave_placebo_store: dict[tuple[str, str, str, str], dict[str, Any]]
) -> pd.DataFrame:
    """Build formal joint & pairwise tests of H0: tau_W1 = tau_W2 = tau_W3 across London waves ."""
    rows: list[dict[str, Any]] = []
    pool_configs = [
        ("uk_non_charging_caz", True, ("london_wave1_central", "london_wave2_inner", "london_wave3_outer"), "wave3_outer"),
        ("uk_non_charging_caz", True, ("london_wave1_central", "london_wave2_inner", "london_wave3_all_inside"), "wave3_all_inside"),
        ("pan_european_urban_non_lez", False, ("london_wave1_central_eu_pool", "london_wave2_inner_eu_pool", "london_wave3_outer_eu_pool"), "wave3_outer"),
        ("pan_european_urban_non_lez", False, ("london_wave1_central_eu_pool", "london_wave2_inner_eu_pool", "london_wave3_all_inside_eu_pool"), "wave3_all_inside"),
    ]
    for pool_tag, is_prim_pool, (e1, e2, e3), w3_def in pool_configs:
        for poll in ("no2_ug_m3", "no_ug_m3"):
            for sc_lbl in ("all_sites", "roadside_kerbside"):
                d1 = wave_placebo_store.get((e1, pool_tag, poll, sc_lbl))
                d2 = wave_placebo_store.get((e2, pool_tag, poll, sc_lbl))
                d3 = wave_placebo_store.get((e3, pool_tag, poll, sc_lbl))
                if not (d1 and d2 and d3):
                    continue
                jres = compute_joint_wave_comparison(
                    wave_names=["wave1_central", "wave2_inner", w3_def],
                    taus_log=[d1["tau_log"], d2["tau_log"], d3["tau_log"]],
                    ses_fp_log=[d1["se_fp_log"], d2["se_fp_log"], d3["se_fp_log"]],
                    dfs=[d1["df"], d2["df"], d3["df"]],
                    rescaled_placebos_by_wave=[
                        d1["rescaled_placebos"],
                        d2["rescaled_placebos"],
                        d3["rescaled_placebos"],
                    ],
                )
                base_meta = {
                    "donor_pool": pool_tag,
                    "is_primary_donor_pool": bool(is_prim_pool),
                    "primary_inference_method": PRIMARY_INFERENCE_METHOD,
                    "pollutant": poll,
                    "site_class": sc_lbl,
                    "wave3_def": w3_def,
                    "wave1_pct": jres.pcts_log[0],
                    "wave1_ci_low_pct": float(100.0 * (np.exp(d1["ci_low_fp_log"]) - 1.0)),
                    "wave1_ci_high_pct": float(100.0 * (np.exp(d1["ci_high_fp_log"]) - 1.0)),
                    "wave2_pct": jres.pcts_log[1],
                    "wave2_ci_low_pct": float(100.0 * (np.exp(d2["ci_low_fp_log"]) - 1.0)),
                    "wave2_ci_high_pct": float(100.0 * (np.exp(d2["ci_high_fp_log"]) - 1.0)),
                    "wave3_pct": jres.pcts_log[2],
                    "wave3_ci_low_pct": float(100.0 * (np.exp(d3["ci_low_fp_log"]) - 1.0)),
                    "wave3_ci_high_pct": float(100.0 * (np.exp(d3["ci_high_fp_log"]) - 1.0)),
                    "is_monotonically_attenuating": bool(jres.is_monotonically_attenuating),
                    "rho_12": jres.rho_12,
                    "rho_23": jres.rho_23,
                    "rho_13": jres.rho_13,
                }
                # 1. Joint equality row (H0: tau_W1 = tau_W2 = tau_W3)
                rows.append(
                    {
                        **base_meta,
                        "test_type": "joint_equality",
                        "contrast_label": f"joint_W1_eq_W2_eq_{w3_def}",
                        "diff_log": float("nan"),
                        "diff_pct_points": float("nan"),
                        "se_ind": float("nan"),
                        "se_cov": float("nan"),
                        "wald_chi2_ind": jres.wald_chi2_ind,
                        "f_stat_ind": jres.f_stat_ind,
                        "df1": jres.df1,
                        "df2": float(jres.df2_min),
                        "df2_cov": float(max(1, min(jres.df2_min, jres.n_shared_donors_all3 - 1))) if jres.n_shared_donors_all3 >= 4 else float(jres.df2_min),
                        "raw_rho_ab": float("nan"),
                        "collinear_placebo_flag": False,
                        "p_joint_chi2_ind": jres.p_joint_chi2_ind,
                        "p_joint_f_ind": jres.p_joint_f_ind,
                        "wald_chi2_cov": jres.wald_chi2_cov,
                        "f_stat_cov": jres.f_stat_cov,
                        "p_joint_chi2_cov": jres.p_joint_chi2_cov,
                        "p_joint_f_cov": jres.p_joint_f_cov,
                        "p_joint_perm_shared": jres.p_joint_perm_shared,
                        "t_stat_ind": float("nan"),
                        "p_value_t_ind": float("nan"),
                        "ci_low_95_ind": float("nan"),
                        "ci_high_95_ind": float("nan"),
                        "t_stat_cov": float("nan"),
                        "p_value_t_cov": float("nan"),
                        "ci_low_95_cov": float("nan"),
                        "ci_high_95_cov": float("nan"),
                        "n_shared_donors": int(jres.n_shared_donors_all3),
                    }
                )
                # 2. Pairwise contrast rows
                for c in jres.contrasts:
                    rows.append(
                        {
                            **base_meta,
                            "test_type": "pairwise_contrast",
                            "contrast_label": c.contrast_label,
                            "diff_log": c.diff_log,
                            "diff_pct_points": c.diff_pct_points,
                            "se_ind": c.se_ind,
                            "se_cov": c.se_cov,
                            "wald_chi2_ind": float("nan"),
                            "f_stat_ind": float("nan"),
                            "df1": 1,
                            "df2": c.df_welch,
                            "df2_cov": c.df_cov,
                            "raw_rho_ab": c.raw_rho_ab,
                            "collinear_placebo_flag": bool(c.collinear_placebo_flag),
                            "p_joint_chi2_ind": float("nan"),
                            "p_joint_f_ind": float("nan"),
                            "wald_chi2_cov": float("nan"),
                            "f_stat_cov": float("nan"),
                            "p_joint_chi2_cov": float("nan"),
                            "p_joint_f_cov": float("nan"),
                            "p_joint_perm_shared": float("nan"),
                            "t_stat_ind": c.t_stat_ind,
                            "p_value_t_ind": c.p_value_t_ind,
                            "ci_low_95_ind": c.ci_low_95_ind,
                            "ci_high_95_ind": c.ci_high_95_ind,
                            "t_stat_cov": c.t_stat_cov,
                            "p_value_t_cov": c.p_value_t_cov,
                            "ci_low_95_cov": c.ci_low_95_cov,
                            "ci_high_95_cov": c.ci_high_95_cov,
                            "n_shared_donors": int(c.n_shared_donors_ab),
                        }
                    )
    return pd.DataFrame(rows)


def run_o3_ox_cross_city_sdid(n_boot_stage12: int = 500) -> pd.DataFrame:
    """Run cross-city SDID on cached molar `o3_ppb` and `ox_ppb = NO2_ppb + O3_ppb` panels.

    Uses the open-licensed donor & treated O3/Ox caches produced in 
    (`donors_{uk,fr,nl}_o3_ox_daily.parquet`, `photochem_{3city,london_multiwave}_panel.parquet`)
    with identical leakage-free Stage 1 log+level DML, regularized lambda weights, Ferman-Pinto
    heteroskedasticity-rescaled inference, fixed CWZ conformal inference, HonestDiD bounds,
    and strictly purified urban NL donors (dropping rural towers, Maassluis, and Veldhoven).
    """
    uk_p = DATA_RAW_DIR / "aq" / "donors_uk_o3_ox_daily.parquet"
    fr_p = DATA_RAW_DIR / "aq" / "donors_fr_o3_ox_daily.parquet"
    nl_p = DATA_RAW_DIR / "aq" / "donors_nl_o3_ox_daily.parquet"
    lon_p = DATA_PROCESSED_DIR / "photochem_london_multiwave_panel.parquet"
    p3_p = DATA_PROCESSED_DIR / "photochem_3city_panel.parquet"
    if not all(p.exists() for p in (uk_p, fr_p, nl_p, lon_p, p3_p)):
        return pd.DataFrame()

    uk_d = pd.read_parquet(uk_p)
    uk_d = uk_d[uk_d["city"].isin(UK_DONOR_CITIES.keys())].copy()
    fr_d = pd.read_parquet(fr_p)
    nl_d = _apply_nl_true_eea_classification(pd.read_parquet(nl_p))
    nl_d = nl_d[
        nl_d["city"].isin(NL_DONOR_CITIES.keys())
        & (~nl_d["city"].isin(NL_URBAN_EXCLUDED_CITIES))
        & (nl_d["site_class"].isin(["roadside_kerbside", "urban_background"]))
        & (pd.to_datetime(nl_d["date"]) <= "2024-12-31")
    ].copy()

    # Cross-national pooled urban O3/Ox donors for N_co >= 25 exact permutation power
    common_cols = ["date", "city", "station_id", "site_class", "o3_ppb", "ox_ppb", *DEFAULT_WEATHER_COLS]

    def _align(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["date"] = pd.to_datetime(out["date"])
        return out[[c for c in common_cols if c in out.columns]]

    eu_o3_fr = pd.concat(
        [
            _align(fr_d),
            _align(uk_d[pd.to_datetime(uk_d["date"]) <= "2024-12-31"]),
            _align(nl_d),
        ],
        ignore_index=True,
    )
    eu_o3_nl = pd.concat(
        [
            _align(nl_d),
            _align(uk_d[(pd.to_datetime(uk_d["date"]) >= "2019-01-01") & (pd.to_datetime(uk_d["date"]) <= "2024-12-31")]),
            _align(fr_d[pd.to_datetime(fr_d["date"]) >= "2019-01-01"]),
        ],
        ignore_index=True,
    )

    lon_panel = apply_audit_cleaning(pd.read_parquet(lon_p))
    p3_panel = apply_audit_cleaning(pd.read_parquet(p3_p))

    par_w = fetch_nasa_power_daily("paris_treated", lat=48.8566, lon=2.3522, start_date="2018-01-01", end_date="2024-12-31")
    ams_w = fetch_nasa_power_daily("amsterdam_treated", lat=52.3676, lon=4.9041, start_date="2019-01-01", end_date="2024-12-31")

    par_in = (
        p3_panel[(p3_panel["city"] == "paris") & (p3_panel["signed_dist_km"] < 0.0)]
        .drop(columns=[c for c in DEFAULT_WEATHER_COLS if c in p3_panel.columns], errors="ignore")
        .merge(par_w, on="date", how="inner")
    )
    par_in["city"] = "paris_inside"

    ams_in = (
        p3_panel[
            (p3_panel["city"] == "amsterdam")
            & (p3_panel["signed_dist_km"] < 0.0)
            & (pd.to_datetime(p3_panel["date"]) <= "2024-12-31")
        ]
        .drop(columns=[c for c in DEFAULT_WEATHER_COLS if c in p3_panel.columns], errors="ignore")
        .merge(ams_w, on="date", how="inner")
    )
    ams_in["city"] = "amsterdam_inside"

    lon_c = lon_panel[lon_panel["wave_zone"] == "central_2019"].copy()
    lon_c["city"] = "london_central_2019"
    lon_i = lon_panel[lon_panel["wave_zone"] == "inner_2021"].copy()
    lon_i["city"] = "london_inner_2021"
    lon_o = lon_panel[lon_panel["wave_zone"] == "outer_2023"].copy()
    lon_o["city"] = "london_outer_2023"
    lon_a = lon_panel[lon_panel["wave_zone"].isin(["central_2019", "inner_2021", "outer_2023"])].copy()
    lon_a["city"] = "london_all_inside_2023"

    W3_ANTIC = ("2022-11", "2022-12", "2023-01", "2023-02", "2023-03", "2023-04", "2023-05", "2023-06", "2023-07", "2023-08")
    o3_exps = [
        ("london_wave1_central", "uk_non_charging_caz", "london_central_2019", lon_c, uk_d, "2019-04-08", "2019-04-01", "2018-01-01", "2020-02-29", ()),
        ("london_wave2_inner", "uk_non_charging_caz", "london_inner_2021", lon_i, uk_d, "2021-10-25", "2021-10-01", "2020-07-01", "2023-08-28", ()),
        ("london_wave3_outer", "uk_non_charging_caz", "london_outer_2023", lon_o, uk_d, "2023-08-29", "2022-11-01", "2021-11-01", "2025-09-30", W3_ANTIC),
        ("london_wave3_all_inside", "uk_non_charging_caz", "london_all_inside_2023", lon_a, uk_d, "2023-08-29", "2022-11-01", "2021-11-01", "2025-09-30", W3_ANTIC),
        ("paris_critair4_2021", "fr_non_zfe_2025_vigilance", "paris_inside", par_in, fr_d, "2021-06-01", "2021-06-01", "2018-01-01", "2024-12-31", ()),
        ("paris_critair4_2021_pre_olympics", "fr_non_zfe_2025_vigilance", "paris_inside", par_in, fr_d, "2021-06-01", "2021-06-01", "2018-01-01", "2023-12-31", ()),
        ("paris_critair4_2021_pre_olympics_eu3_pool", "eu_3country_urban_o3", "paris_inside", par_in, eu_o3_fr, "2021-06-01", "2021-06-01", "2018-01-01", "2023-12-31", ()),
        ("paris_critair4_2021_eu3_pool", "eu_3country_urban_o3", "paris_inside", par_in, eu_o3_fr, "2021-06-01", "2021-06-01", "2018-01-01", "2024-12-31", ()),
        ("amsterdam_euro6_2022", "nl_urban_non_lez", "amsterdam_inside", ams_in, nl_d, "2022-01-01", "2022-01-01", "2019-01-01", "2024-12-31", ()),
        ("amsterdam_euro6_2022_eu3_pool", "eu_3country_urban_o3", "amsterdam_inside", ams_in, eu_o3_nl, "2022-01-01", "2022-01-01", "2019-01-01", "2024-12-31", ()),
    ]

    rows: list[dict[str, Any]] = []
    for exp_id, pool_tag, tr_key, tr_df, don_df, enf_date, pre_cutoff, w_start, w_end, excl_m in o3_exps:
        req_m = tuple(_expected_months(w_start, w_end, enf_date, exclude_months=excl_m))
        for poll in ("o3_ppb", "ox_ppb"):
            tr_st_log = _weather_normalize_station_monthly(
                tr_df, poll, pre_cutoff, w_start, w_end, req_m, log_scale=True, strict_100pct_balance=True, max_workers=6
            )
            dn_st_log = _weather_normalize_station_monthly(
                don_df, poll, pre_cutoff, w_start, w_end, req_m, log_scale=True, strict_100pct_balance=True, max_workers=6
            )
            tr_st_lvl = _weather_normalize_station_monthly(
                tr_df, poll, pre_cutoff, w_start, w_end, req_m, log_scale=False, strict_100pct_balance=True, max_workers=6
            )
            dn_st_lvl = _weather_normalize_station_monthly(
                don_df, poll, pre_cutoff, w_start, w_end, req_m, log_scale=False, strict_100pct_balance=True, max_workers=6
            )
            if tr_st_log.empty or dn_st_log.empty or tr_st_lvl.empty or dn_st_lvl.empty:
                continue
            tr_rd_sh = float((tr_st_log.drop_duplicates("station_id")["site_class"] == "roadside_kerbside").mean())
            tr_m_log = _aggregate_site_type_matched_city_monthly(tr_st_log)
            dn_m_log = _aggregate_site_type_matched_city_monthly(dn_st_log, target_roadside_share=tr_rd_sh)
            tr_m_lvl = _aggregate_site_type_matched_city_monthly(tr_st_lvl)
            dn_m_lvl = _aggregate_site_type_matched_city_monthly(dn_st_lvl, target_roadside_share=tr_rd_sh)
            b_log = _build_balanced_matrix(tr_m_log, tr_key, dn_m_log, enf_date, exclude_months=excl_m, require_full_balance=True)
            b_lvl = _build_balanced_matrix(tr_m_lvl, tr_key, dn_m_lvl, enf_date, exclude_months=excl_m, require_full_balance=True)
            if b_log is None or b_lvl is None:
                continue
            Y_co_log, y_tr_log, d_names, months, t_pre = b_log
            Y_co_lvl, y_tr_lvl, _, _, t_pre_lvl = b_lvl
            tr_n_st_o3 = float(tr_st_log["station_id"].nunique())
            dn_n_st_o3_map = dn_st_log.groupby("city")["station_id"].nunique().to_dict()
            co_n_st_o3 = np.array([float(dn_n_st_o3_map.get(d, 1)) for d in d_names], dtype=float)
            sd_log = run_sdid_inference(
                Y_co_log, y_tr_log, t_pre=t_pre, k_match=min(5, len(d_names)),
                n_stations_tr=tr_n_st_o3, n_stations_co=co_n_st_o3,
            )
            sd_lvl = run_sdid_inference(
                Y_co_lvl, y_tr_lvl, t_pre=t_pre_lvl, k_match=min(5, Y_co_lvl.shape[0]),
                n_stations_tr=tr_n_st_o3, n_stations_co=co_n_st_o3[: Y_co_lvl.shape[0]],
            )
            tr_bal = tr_df[tr_df["station_id"].isin(set(tr_st_log["station_id"].unique()))]
            dn_bal = don_df[don_df["station_id"].isin(set(dn_st_log["station_id"].unique()))]
            boot = compute_stage12_block_bootstrap(
                tr_bal, dn_bal, tr_key, d_names, poll, enf_date, pre_cutoff, months,
                log_scale=True, n_boot=n_boot_stage12, max_workers=12, tau_obs=sd_log.tau_sdid,
                resample_cities=True, resample_treated_stations=True, target_roadside_share=tr_rd_sh,
            )
            pre_mean = float(np.mean(y_tr_lvl[:t_pre]))
            ci_lo_o3, ci_hi_o3, ci_lo_pct_o3, ci_hi_pct_o3, ci_method_o3 = _resolve_primary_fp_ci(
                sd_log, is_ratio=False, pre_tr_mean=pre_mean
            )
            active_ctry_set = {str(d).split("_", 1)[0].upper() for d in d_names}
            donor_countries_active = "+".join(
                c for c in ("FR", "UK", "NL") if c in active_ctry_set
            )
            if pool_tag == "uk_non_charging_caz":
                purity_note = (
                    "National UK non-charging-CAZ O3/Ox registry (retains non-charging UK DEFRA CAP cities "
                    "to preserve finite-donor permutation headroom)."
                )
            elif pool_tag == "fr_non_zfe_2025_vigilance":
                purity_note = "National FR non-ZFE vigilance O3/Ox registry (pre-2025 non-ZFE urban cities)."
            elif pool_tag == "nl_urban_non_lez":
                purity_note = (
                    "Purified urban NL non-LEZ O3/Ox registry (excludes rural towers, Maassluis, Veldhoven; "
                    "retains nl_schiedam to preserve permutation headroom)."
                )
            elif "NL" not in active_ctry_set:
                purity_note = (
                    "Two-country FR+UK national O3/Ox union (NL O3/Ox series starts 2019-01-01, so 0 NL "
                    "donors enter 2018-start Paris windows; retains UK non-charging-CAZ CAP cities to "
                    "preserve permutation headroom)."
                )
            else:
                purity_note = (
                    "Three-country FR+UK+NL national O3/Ox union (retains UK non-charging-CAZ CAP cities "
                    "and nl_schiedam to preserve permutation headroom)."
                )
            rows.append(
                {
                    "experiment": exp_id,
                    "donor_pool": pool_tag,
                    "donor_countries_active": donor_countries_active,
                    "donor_pool_purity_note": purity_note,
                    "pollutant": poll,
                    "site_class": "all_sites",
                    "primary_inference_method": PRIMARY_INFERENCE_METHOD,
                    "primary_p_value": sd_log.p_fp_perm,
                    "ci_method": ci_method_o3,
                    "perm_ci_95_achievable": bool(sd_log.perm_ci_95_achievable),
                    "n_donors": sd_log.n_donors,
                    "t_pre_months": sd_log.t_pre,
                    "t_post_months": sd_log.t_post,
                    "pre_treated_mean_ppb": pre_mean,
                    "tau_sdid_log": sd_log.tau_sdid,
                    "pct_sdid_log": float(100.0 * (np.exp(sd_log.tau_sdid) - 1.0)),
                    "se_fp_log": sd_log.se_fp,
                    "p_fp_t_log": sd_log.p_fp_t,
                    "p_fp_perm_log": sd_log.p_fp_perm,
                    "p_fp_size_perm_log": sd_log.p_fp_size_perm,
                    "ci_low": ci_lo_o3,
                    "ci_high": ci_hi_o3,
                    "ci_low_fp_log": sd_log.ci_low_fp,
                    "ci_high_fp_log": sd_log.ci_high_fp,
                    "ci_low_fp_perm_log": sd_log.ci_low_fp_perm,
                    "ci_high_fp_perm_log": sd_log.ci_high_fp_perm,
                    "ci_low_pct": ci_lo_pct_o3,
                    "ci_high_pct": ci_hi_pct_o3,
                    "se_stage12_boot_log": boot.se_boot,
                    "p_stage12_boot_log": boot.p_boot_empirical,
                    "boot_resample_mode": boot.resample_mode,
                    "n_boot_draws": int(boot.n_boot_ok),
                    "p_conformal_cwz_log": sd_log.p_conformal_cwz,
                    "cwz_adf_p_log": sd_log.cwz_adf_p,
                    "cwz_ar1_rho_log": sd_log.cwz_ar1_rho,
                    "cwz_stationary_ok_log": sd_log.cwz_stationary_ok,
                    "max_lambda_weight_log": sd_log.max_lambda_weight,
                    "honestdid_mbar_breakdown_log": sd_log.honestdid_mbar_breakdown,
                    "tau_sdid_ppb": sd_lvl.tau_sdid,
                    "se_fp_ppb": sd_lvl.se_fp,
                    "p_fp_t_ppb": sd_lvl.p_fp_t,
                    "p_fp_perm_ppb": sd_lvl.p_fp_perm,
                    "ci_low_fp_ppb": sd_lvl.ci_low_fp,
                    "ci_high_fp_ppb": sd_lvl.ci_high_fp,
                    "p_conformal_cwz_ppb": sd_lvl.p_conformal_cwz,
                }
            )

    out_df = pd.DataFrame(rows)
    if not out_df.empty:
        OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(OUTPUT_TABLES_DIR / "sdid_o3_ox_results.csv", index=False)
        print(f"[sdid-o3] Saved {len(out_df)} cross-city O3/Ox SDID results to sdid_o3_ox_results.csv.", flush=True)
    return out_df



def run_western_eu_and_covariate_sdid(
    n_boot_stage12: int = 500,
    cov_weight: float = 0.5,
    top_k_matched: int = 25,
) -> dict[str, pd.DataFrame]:
    """Part A: Western/Northern-EU Comparable-Regime & Covariate-Matched/Weighted SDID.

    Evaluates all core London (Waves 1-3), Paris, and Amsterdam experiments across four
    complementary donor-selection regimes:
      1. `western_northern_eu_non_lez`: explicit Western/Northern European comparable-regime
         pool (`GB/IE/FR/BE/NL/DE/CH/AT/SE/NO/FI/LU` — excludes Central/Eastern/Southern EU).
      2. `covariate_matched_topK_eu`: top-K donors closest in standardized pre-treatment
         `(baseline NO2, ln(pop density), latitude, pre-treatment temp, OxCGRT stringency)`.
      3. `covariate_weighted_eu`: covariate-augmented convex simplex SDID (`cov_weight > 0`)
         simultaneously matching pre-treatment trajectories and all city covariates.
      4. `covariate_weighted_western_eu`: Western/Northern-EU pool + covariate-augmented SDID.

    Propagates Ferman-Pinto `p_fp_t`/`p_fp_perm`, Stage 1->2 30-day block-bootstrap `p_boot`,
    fixed CWZ conformal `p_cwz`, Rambachan-Roth HonestDiD breakdown `M_bar*`, and pre/post
    covariate Standardized Mean Differences (SMDs).
    """
    uk_donors = ingest_uk_donors()
    fr_donors = ingest_fr_donors()
    nl_donors = ingest_nl_donors()
    eu_donors = _attach_no2_nox_ratio(ingest_eu_donors())
    wn_extra = _attach_no2_nox_ratio(ingest_western_northern_eu_extra_donors())
    oxcgrt = fetch_oxcgrt_stringency()

    uk_donors = uk_donors[uk_donors["city"].isin(UK_DONOR_CITIES.keys())].copy()
    uk_donors_pure = uk_donors[~uk_donors["city"].isin(UK_DEFRA_CAP_FLAGGED_CITIES)].copy()
    nl_donors_all = nl_donors[
        nl_donors["city"].isin(NL_DONOR_CITIES.keys()) & (pd.to_datetime(nl_donors["date"]) <= "2024-12-31")
    ].copy()
    nl_donors_urban = nl_donors_all[
        (~nl_donors_all["city"].isin(NL_URBAN_EXCLUDED_CITIES))
        & (nl_donors_all["site_class"].isin(["roadside_kerbside", "urban_background"]))
    ].copy()
    nl_donors_no_rtm = nl_donors_urban[~nl_donors_urban["city"].isin(NL_ROTTERDAM_RING_CITIES)].copy()

    common_cols = [
        "date", "city", "city_label", "country", "station_id", "site_class",
        "no2_ug_m3", "nox_ug_m3", "no_ug_m3", "no2_nox_ratio", "pm25_ug_m3", "pm10_ug_m3",
        *DEFAULT_WEATHER_COLS,
    ]

    def _align(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["date"] = pd.to_datetime(out["date"])
        for c in common_cols:
            if c not in out.columns:
                out[c] = np.nan
        return out[common_cols]

    # Full expanded pan-EU pool (69 base + 7 active DE/NO/SE = 76 total) and strict Western/Northern-EU subset
    eu_all_uk = pd.concat([_align(uk_donors_pure), _align(eu_donors), _align(wn_extra)], ignore_index=True)
    eu_all_fr = pd.concat(
        [
            _align(fr_donors),
            _align(uk_donors_pure[pd.to_datetime(uk_donors_pure["date"]) <= "2024-12-31"]),
            _align(eu_donors[pd.to_datetime(eu_donors["date"]) <= "2024-12-31"]),
            _align(wn_extra[pd.to_datetime(wn_extra["date"]) <= "2024-12-31"]),
        ],
        ignore_index=True,
    )
    eu_all_nl = pd.concat(
        [
            _align(nl_donors_no_rtm),
            _align(uk_donors_pure[(pd.to_datetime(uk_donors_pure["date"]) >= "2019-01-01") & (pd.to_datetime(uk_donors_pure["date"]) <= "2024-12-31")]),
            _align(fr_donors[pd.to_datetime(fr_donors["date"]) >= "2019-01-01"]),
            _align(eu_donors[(pd.to_datetime(eu_donors["date"]) >= "2019-01-01") & (pd.to_datetime(eu_donors["date"]) <= "2024-12-31")]),
            _align(wn_extra[(pd.to_datetime(wn_extra["date"]) >= "2019-01-01") & (pd.to_datetime(wn_extra["date"]) <= "2024-12-31")]),
        ],
        ignore_index=True,
    )

    wn_pool_uk = eu_all_uk[eu_all_uk["country"].isin(WESTERN_NORTHERN_EU_COUNTRIES)].copy()
    wn_pool_fr = eu_all_fr[eu_all_fr["country"].isin(WESTERN_NORTHERN_EU_COUNTRIES)].copy()
    wn_pool_nl = eu_all_nl[eu_all_nl["country"].isin(WESTERN_NORTHERN_EU_COUNTRIES)].copy()

    # Export Western/Northern-EU donor inventory
    wn_all_cities = pd.concat(
        [
            _align(uk_donors_pure),
            _align(fr_donors),
            _align(nl_donors_urban),
            _align(eu_donors[eu_donors["country"].isin(WESTERN_NORTHERN_EU_COUNTRIES)]),
            _align(wn_extra),
        ],
        ignore_index=True,
    )
    wn_inv_rows: list[dict[str, Any]] = []
    for cid, g in wn_all_cities.groupby("city"):
        sc_c = g.groupby("site_class")["station_id"].nunique().to_dict()
        wn_inv_rows.append(
            {
                "country": str(g["country"].iloc[0]),
                "donor_city_id": cid,
                "donor_city_label": str(g["city_label"].iloc[0]),
                "pool_scope": "western_northern_eu_non_lez",
                "n_stations": int(g["station_id"].nunique()),
                "n_roadside": int(sc_c.get("roadside_kerbside", 0)),
                "n_background": int(sc_c.get("urban_background", 0)),
                "n_rural": int(sc_c.get("rural_background", 0)),
                "n_industrial": int(sc_c.get("industrial", 0)),
                "first_date": str(pd.to_datetime(g["date"]).min().date()),
                "last_date": str(pd.to_datetime(g["date"]).max().date()),
                "mean_no2_ug_m3": float(g["no2_ug_m3"].mean()),
            }
        )
    wn_inv_df = pd.DataFrame(wn_inv_rows).sort_values(["country", "donor_city_id"]).reset_index(drop=True)

    # Load treated city panels
    lon_panel = _attach_no2_nox_ratio(apply_audit_cleaning(pd.read_parquet(DATA_PROCESSED_DIR / "london_multiwave_panel.parquet")))
    mp_panel = _attach_no2_nox_ratio(apply_audit_cleaning(pd.read_parquet(DATA_PROCESSED_DIR / "multipollutant_panel.parquet")))
    par_w = fetch_nasa_power_daily("paris_treated", lat=48.8566, lon=2.3522, start_date="2018-01-01", end_date="2024-12-31")
    ams_w = fetch_nasa_power_daily("amsterdam_treated", lat=52.3676, lon=4.9041, start_date="2019-01-01", end_date="2024-12-31")

    par_in = (
        mp_panel[(mp_panel["city"] == "paris") & (mp_panel["signed_dist_km"] < 0.0)]
        .drop(columns=[c for c in DEFAULT_WEATHER_COLS if c in mp_panel.columns], errors="ignore")
        .merge(par_w, on="date", how="inner")
    )
    par_in["city"] = "paris_inside"
    par_in["country"] = "FR"

    ams_in = (
        mp_panel[
            (mp_panel["city"] == "amsterdam")
            & (mp_panel["signed_dist_km"] < 0.0)
            & (pd.to_datetime(mp_panel["date"]) <= "2024-12-31")
        ]
        .drop(columns=[c for c in DEFAULT_WEATHER_COLS if c in mp_panel.columns], errors="ignore")
        .merge(ams_w, on="date", how="inner")
    )
    ams_in["city"] = "amsterdam_inside"
    ams_in["country"] = "NL"

    lon_central = lon_panel[lon_panel["wave_zone"] == "central_2019"].copy()
    lon_central["city"] = "london_central_2019"
    lon_central["country"] = "GB"
    lon_inner = lon_panel[lon_panel["wave_zone"] == "inner_2021"].copy()
    lon_inner["city"] = "london_inner_2021"
    lon_inner["country"] = "GB"
    lon_outer = lon_panel[lon_panel["wave_zone"] == "outer_2023"].copy()
    lon_outer["city"] = "london_outer_2023"
    lon_outer["country"] = "GB"
    lon_all_in = lon_panel[lon_panel["wave_zone"].isin(["central_2019", "inner_2021", "outer_2023"])].copy()
    lon_all_in["city"] = "london_all_inside_2023"
    lon_all_in["country"] = "GB"

    W3_ANTIC = ("2022-11", "2022-12", "2023-01", "2023-02", "2023-03", "2023-04", "2023-05", "2023-06", "2023-07", "2023-08")

    # Core treated episodes
    core_specs = [
        ("london_wave1_central", "london_central_2019", lon_central, eu_all_uk, wn_pool_uk, "2019-04-08", "2019-04-01", "2018-01-01", "2020-02-29", ()),
        ("london_wave2_inner", "london_inner_2021", lon_inner, eu_all_uk, wn_pool_uk, "2021-10-25", "2021-10-01", "2020-07-01", "2023-08-28", ()),
        ("london_wave3_outer", "london_outer_2023", lon_outer, eu_all_uk, wn_pool_uk, "2023-08-29", "2022-11-01", "2021-11-01", "2025-09-30", W3_ANTIC),
        ("london_wave3_all_inside", "london_all_inside_2023", lon_all_in, eu_all_uk, wn_pool_uk, "2023-08-29", "2022-11-01", "2021-11-01", "2025-09-30", W3_ANTIC),
        ("paris_critair4_2021_pre_olympics", "paris_inside", par_in, eu_all_fr, wn_pool_fr, "2021-06-01", "2021-06-01", "2018-01-01", "2023-12-31", ()),
        ("paris_critair4_2021", "paris_inside", par_in, eu_all_fr, wn_pool_fr, "2021-06-01", "2021-06-01", "2018-01-01", "2024-12-31", ()),
        ("amsterdam_euro6_2022", "amsterdam_inside", ams_in, eu_all_nl, wn_pool_nl, "2022-01-01", "2022-01-01", "2019-01-01", "2024-12-31", ()),
    ]

    norm_cache: dict[tuple[Any, ...], pd.DataFrame] = {}

    def _get_st(df_obj: pd.DataFrame, tag: str, poll: str, pre_c: str, ws: str, we: str, req_m: tuple[str, ...], log_s: bool, sc_f: str | None) -> pd.DataFrame:
        k = (tag, poll, pre_c, ws, we, req_m, log_s)
        if k not in norm_cache:
            norm_cache[k] = _weather_normalize_station_monthly(
                df=df_obj, pollutant=poll, pre_cutoff_date=pre_c, win_start=ws, win_end=we,
                required_months=req_m, log_scale=log_s, site_class_filter=None,
                strict_100pct_balance=True, max_workers=6,
            )
        base = norm_cache[k]
        if base.empty or sc_f is None:
            return base
        return base[base["site_class"] == sc_f].copy()

    rows: list[dict[str, Any]] = []
    bal_rows: list[dict[str, Any]] = []

    print(f"[sdid-wn-cov] Running Part A (Western/Northern-EU + Covariate-Matched/Weighted SDID) across {len(core_specs)} episodes...", flush=True)

    for base_exp, tr_key, tr_df, eu_df, wn_df, enf_date, pre_c, ws, we, excl_m in core_specs:
        req_m = tuple(_expected_months(ws, we, enf_date, exclude_months=excl_m))
        # Define 4 donor/weighting regimes per episode
        regimes = [
            (f"{base_exp}_western_eu", "western_northern_eu_non_lez", wn_df, f"wn_{id(wn_df)}", False, 0.0),
            (f"{base_exp}_cov_matched_eu", "covariate_matched_topK_eu", eu_df, f"eu_{id(eu_df)}", True, 0.0),
            (f"{base_exp}_cov_weighted_eu", "covariate_weighted_eu", eu_df, f"eu_{id(eu_df)}", False, cov_weight),
            (f"{base_exp}_cov_weighted_western_eu", "covariate_weighted_western_eu", wn_df, f"wn_{id(wn_df)}", False, cov_weight),
        ]

        for poll, sc_list in [
            ("no2_ug_m3", [("all_sites", None), ("roadside_kerbside", "roadside_kerbside")]),
            ("no_ug_m3", [("all_sites", None), ("roadside_kerbside", "roadside_kerbside")]),
        ]:
            for sc_lbl, sc_filt in sc_list:
                tr_st_log = _get_st(tr_df, f"tr_{tr_key}", poll, pre_c, ws, we, req_m, True, sc_filt)
                tr_st_lvl = _get_st(tr_df, f"tr_{tr_key}", poll, pre_c, ws, we, req_m, False, sc_filt)
                if tr_st_log.empty or tr_st_lvl.empty:
                    continue
                tr_rd_sh = (
                    float((tr_st_log.drop_duplicates("station_id")["site_class"] == "roadside_kerbside").mean())
                    if sc_lbl == "all_sites"
                    else None
                )
                tr_m_log = _aggregate_site_type_matched_city_monthly(tr_st_log, target_roadside_share=None)
                tr_m_lvl = _aggregate_site_type_matched_city_monthly(tr_st_lvl, target_roadside_share=None)
                tr_n_st = float(tr_st_log["station_id"].nunique())
                tr_bal_sids = set(tr_st_log["station_id"].unique())
                tr_daily_bal = tr_df[tr_df["station_id"].isin(tr_bal_sids)]

                for exp_id, pool_tag, don_df, don_tag, do_top_k, cw in regimes:
                    dn_st_log = _get_st(don_df, don_tag, poll, pre_c, ws, we, req_m, True, sc_filt)
                    dn_st_lvl = _get_st(don_df, don_tag, poll, pre_c, ws, we, req_m, False, sc_filt)
                    if dn_st_log.empty or dn_st_lvl.empty:
                        continue
                    dn_m_log = _aggregate_site_type_matched_city_monthly(dn_st_log, target_roadside_share=tr_rd_sh)
                    dn_m_lvl = _aggregate_site_type_matched_city_monthly(dn_st_lvl, target_roadside_share=tr_rd_sh)

                    built_log = _build_balanced_matrix(tr_m_log, tr_key, dn_m_log, enf_date, exclude_months=excl_m, require_full_balance=True)
                    built_lvl = _build_balanced_matrix(tr_m_lvl, tr_key, dn_m_lvl, enf_date, exclude_months=excl_m, require_full_balance=True)
                    if built_log is None or built_lvl is None:
                        continue
                    Y_co_log, y_tr_log, donor_names, months, t_pre = built_log
                    Y_co_lvl, y_tr_lvl, lvl_donors, _, t_pre_lvl = built_lvl
                    if lvl_donors != donor_names:
                        idx_map = {d: i for i, d in enumerate(lvl_donors)}
                        keep_i = [i for i, d in enumerate(donor_names) if d in idx_map]
                        if len(keep_i) < 4:
                            continue
                        donor_names = [donor_names[i] for i in keep_i]
                        Y_co_log = Y_co_log[keep_i]
                        Y_co_lvl = Y_co_lvl[[idx_map[d] for d in donor_names]]

                    # Build standardized pre-treatment city covariates
                    Z_co, z_tr, feat_cols, raw_cov_df = build_city_covariate_matrix(
                        tr_df=tr_df, don_df=don_df, tr_key=tr_key, donor_keys=donor_names,
                        pre_start=ws, pre_cutoff=pre_c, oxcgrt_df=oxcgrt,
                    )

                    if do_top_k:
                        k_sel = min(top_k_matched, max(12, int(0.60 * len(donor_names))))
                        matched_d, _ = select_covariate_matched_donors(donor_names, Z_co, z_tr, top_k=k_sel)
                        m_idx = [donor_names.index(d) for d in matched_d]
                        donor_names = matched_d
                        Y_co_log = Y_co_log[m_idx]
                        Y_co_lvl = Y_co_lvl[m_idx]
                        Z_co, z_tr, feat_cols, raw_cov_df = build_city_covariate_matrix(
                            tr_df=tr_df, don_df=don_df, tr_key=tr_key, donor_keys=donor_names,
                            pre_start=ws, pre_cutoff=pre_c, oxcgrt_df=oxcgrt,
                        )

                    dn_n_st_map = dn_st_log.groupby("city")["station_id"].nunique().to_dict()
                    co_n_st = np.array([float(dn_n_st_map.get(d, 1)) for d in donor_names], dtype=float)

                    try:
                        sd_log = run_sdid_inference(
                            Y_co_log, y_tr_log, t_pre=t_pre, k_match=min(5, len(donor_names)),
                            n_stations_tr=tr_n_st, n_stations_co=co_n_st,
                            Z_co=Z_co if cw > 0.0 else None,
                            z_tr=z_tr if cw > 0.0 else None,
                            cov_weight=cw,
                        )
                        sd_lvl = run_sdid_inference(
                            Y_co_lvl, y_tr_lvl, t_pre=t_pre_lvl, k_match=min(5, len(donor_names)),
                            n_stations_tr=tr_n_st, n_stations_co=co_n_st,
                            Z_co=Z_co if cw > 0.0 else None,
                            z_tr=z_tr if cw > 0.0 else None,
                            cov_weight=cw,
                        )
                    except Exception as exc:
                        print(f"  [sdid-wn-cov] Warning {exp_id}/{poll}/{sc_lbl}: {exc}", flush=True)
                        continue

                    # Stage 1 -> 2 30-day block bootstrap
                    dn_bal_sids = set(dn_st_log[dn_st_log["city"].isin(donor_names)]["station_id"].unique())
                    dn_daily_bal = don_df[don_df["station_id"].isin(dn_bal_sids)]
                    z_map = {d: Z_co[i] for i, d in enumerate(donor_names)} if cw > 0.0 else None
                    boot_log = compute_stage12_block_bootstrap(
                        tr_daily=tr_daily_bal, don_daily=dn_daily_bal,
                        treated_key=tr_key, donor_keys=donor_names,
                        pollutant=poll, enf_date=enf_date, pre_cutoff_date=pre_c,
                        keep_months=months, log_scale=True, n_boot=n_boot_stage12,
                        max_workers=12, tau_obs=sd_log.tau_sdid,
                        Z_co_map=z_map, z_tr=z_tr if cw > 0.0 else None, cov_weight=cw,
                        resample_cities=True, resample_treated_stations=True,
                        target_roadside_share=tr_rd_sh,
                    )

                    pre_tr_mean = float(np.mean(y_tr_lvl[:t_pre]))
                    pct_log = float(100.0 * (np.exp(sd_log.tau_sdid) - 1.0))
                    ci_lo_wn, ci_hi_wn, ci_lo_pct_wn, ci_hi_pct_wn, ci_method_wn = _resolve_primary_fp_ci(
                        sd_log, is_ratio=False, pre_tr_mean=pre_tr_mean
                    )

                    if poll == "no2_ug_m3" and sc_lbl == "all_sites":
                        bal_rows.extend(
                            compute_covariate_balance_rows(exp_id, pool_tag, raw_cov_df, feat_cols, sd_log.omega)
                        )

                    rows.append(
                        {
                            "experiment": exp_id,
                            "base_experiment": base_exp,
                            "donor_pool": pool_tag,
                            "treated_city": tr_key,
                            "pollutant": poll,
                            "site_class": sc_lbl,
                            "covariates_used": ";".join(feat_cols),
                            "cov_weight": float(cw),
                            "n_donors": int(sd_log.n_donors),
                            "n_treated_stations": int(tr_n_st),
                            "t_pre_months": int(sd_log.t_pre),
                            "t_post_months": int(sd_log.t_post),
                            "pre_treated_mean": pre_tr_mean,
                            "tau_sdid_log": sd_log.tau_sdid,
                            "pct_sdid_log": pct_log,
                            "primary_inference_method": PRIMARY_INFERENCE_METHOD,
                            "primary_p_value": sd_log.p_fp_perm,
                            "ci_method": ci_method_wn,
                            "perm_ci_95_achievable": bool(sd_log.perm_ci_95_achievable),
                            "se_fp_log": sd_log.se_fp,
                            "p_fp_t_log": sd_log.p_fp_t,
                            "p_fp_perm_log": sd_log.p_fp_perm,
                            "p_fp_size_perm_log": sd_log.p_fp_size_perm,
                            "ci_low": ci_lo_wn,
                            "ci_high": ci_hi_wn,
                            "ci_low_fp_log": sd_log.ci_low_fp,
                            "ci_high_fp_log": sd_log.ci_high_fp,
                            "ci_low_fp_perm_log": sd_log.ci_low_fp_perm,
                            "ci_high_fp_perm_log": sd_log.ci_high_fp_perm,
                            "ci_low_pct": ci_lo_pct_wn,
                            "ci_high_pct": ci_hi_pct_wn,
                            "se_stage12_boot_log": boot_log.se_boot,
                            "p_stage12_boot_log": boot_log.p_boot_empirical,
                            "boot_resample_mode": boot_log.resample_mode,
                            "n_boot_draws": int(boot_log.n_boot_ok),
                            "ci_low_stage12_boot_log": boot_log.ci_low_95,
                            "ci_high_stage12_boot_log": boot_log.ci_high_95,
                            "p_conformal_cwz_log": sd_log.p_conformal_cwz,
                            "cwz_adf_p_log": sd_log.cwz_adf_p,
                            "cwz_ar1_rho_log": sd_log.cwz_ar1_rho,
                            "cwz_stationary_ok_log": sd_log.cwz_stationary_ok,
                            "max_lambda_weight_log": sd_log.max_lambda_weight,
                            "eff_t_pre_log": sd_log.eff_t_pre,
                            "pre_rmspe_sdid_log": sd_log.pre_rmspe_sdid,
                            "honestdid_mbar_breakdown_log": sd_log.honestdid_mbar_breakdown,
                            "tau_sdid": sd_lvl.tau_sdid,
                            "se_fp": sd_lvl.se_fp,
                            "p_fp_t": sd_lvl.p_fp_t,
                            "p_fp_perm": sd_lvl.p_fp_perm,
                            "max_omega_weight_log": float(np.max(sd_log.omega)),
                        }
                    )

    res_df = pd.DataFrame(rows)
    bal_df = pd.DataFrame(bal_rows)
    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    wn_inv_df.to_csv(OUTPUT_TABLES_DIR / "sdid_donor_inventory_western_eu.csv", index=False)
    res_df.to_csv(OUTPUT_TABLES_DIR / "sdid_western_eu_and_covariate_results.csv", index=False)
    bal_df.to_csv(OUTPUT_TABLES_DIR / "sdid_covariate_balance.csv", index=False)
    print(
        f"[sdid-wn-cov] Saved {len(wn_inv_df)} Western/Northern-EU donors, {len(res_df)} SDID rows, "
        f"and {len(bal_df)} covariate balance diagnostics.",
        flush=True,
    )
    return {
        "inventory_western_eu": wn_inv_df,
        "results": res_df,
        "balance": bal_df,
    }

# ---------------------------------------------------------------------------
# Outer London as Treated Unit over Wave 2 Window + Fleet Compliance
# ---------------------------------------------------------------------------

# Official TfL / GLA ANPR on-road Outer London ULEZ compliance milestones over Wave 2 (2020-07..2023-08)
TFL_OUTER_LONDON_WAVE2_MILESTONES: list[dict[str, Any]] = [
    {
        "series_type": "tfl_anpr_observed",
        "period": "2020-06",
        "phase": "pre_wave2_start",
        "zone": "Outer London",
        "compliance_pct": 75.0,
        "noncompliant_pct": 25.0,
        "source": "TfL / GLA ULEZ Expansion Impact Assessment & Outer London ANPR baseline (Jun 2020 approx. 75%)",
    },
    {
        "series_type": "tfl_anpr_observed",
        "period": "2021-11",
        "phase": "wave2_launch_month",
        "zone": "Outer London",
        "compliance_pct": 85.0,
        "noncompliant_pct": 15.0,
        "source": "TfL / GLA Outer London ANPR car/vehicle compliance estimate at Inner ULEZ launch (Nov 2021 ~85%)",
    },
    {
        "series_type": "tfl_anpr_observed",
        "period": "2022-05",
        "phase": "wave2_post_consultation_launch",
        "zone": "Outer London",
        "compliance_pct": 85.0,
        "noncompliant_pct": 15.0,
        "source": "GLA / TfL London-Wide ULEZ Expansion Consultation & One-Year Report (May 2022: 85.0% in Outer London)",
    },
    {
        "series_type": "tfl_anpr_observed",
        "period": "2023-03",
        "phase": "wave2_post_w3_anticipation",
        "zone": "Outer London",
        "compliance_pct": 90.0,
        "noncompliant_pct": 10.0,
        "source": "TfL Outer London ANPR compliance update (Mar 2023: ~90% of cars compliant)",
    },
    {
        "series_type": "tfl_anpr_observed",
        "period": "2023-06",
        "phase": "wave2_end_pre_wave3",
        "zone": "Outer London",
        "compliance_pct": 90.9,
        "noncompliant_pct": 9.1,
        "source": "GLA / TfL London-Wide ULEZ One-Year Report (Mar 2025): 90.9% compliant in Outer London in Jun 2023",
    },
    {
        "series_type": "tfl_anpr_observed",
        "period": "2023-09",
        "phase": "post_wave3_reference",
        "zone": "Outer London",
        "compliance_pct": 95.2,
        "noncompliant_pct": 4.8,
        "source": "GLA / TfL London-Wide ULEZ First-Month / One-Year Report: 95.2% compliant in Outer London in Sep 2023",
    },
]


def compile_outer_london_wave2_compliance() -> pd.DataFrame:
    """Compile Outer London fleet compliance over the Wave 2 window (2020-07..2023-08).

    Combines:
      1. Official TfL / GLA ANPR on-road Outer London ULEZ compliance milestones (Jun 2020 -> Jun 2023).
      2. Official UK DVLA / DfT quarterly licensed fleet registry series (`VEH0105` LA stock x `VEH1111`
         GB Euro-class shares) for Outer London and Inner London across 2020 Q3 through 2023 Q4.
    """
    rows: list[dict[str, Any]] = []
    for m in TFL_OUTER_LONDON_WAVE2_MILESTONES:
        rows.append(
            {
                **m,
                "inner_london_compliance_pct": float("nan"),
                "outer_minus_inner_pp": float("nan"),
                "nox_noncompliant_emission_share_pct": float("nan"),
            }
        )

    fleet_cache = REPO_ROOT / "data" / "fleet_cache"
    if (fleet_cache / "veh0105.ods").exists() and (fleet_cache / "veh1111.ods").exists():
        from src.fleet_dose_response import (
            _rule_ulez_all,
            _uk_cohort_from_registries,
            compute_vkt_eft_metrics,
            parse_uk_dft_euro_distributions,
            parse_uk_dft_la_fleet_mix,
        )

        euro = parse_uk_dft_euro_distributions(cache_dir=fleet_cache)
        la = parse_uk_dft_la_fleet_mix(cache_dir=fleet_cache)
        target_qs = [
            "2020 Q3", "2020 Q4",
            "2021 Q1", "2021 Q2", "2021 Q3", "2021 Q4",
            "2022 Q1", "2022 Q2", "2022 Q3", "2022 Q4",
            "2023 Q1", "2023 Q2", "2023 Q3", "2023 Q4",
        ]
        for q in target_qs:
            if ("Outer London", q) not in la:
                continue
            yr = int(q[:4])
            co_o = _uk_cohort_from_registries(["Outer London"], q, yr, la, euro)
            co_i = _uk_cohort_from_registries(["Inner London"], q, yr, la, euro)
            m_o = compute_vkt_eft_metrics(co_o, _rule_ulez_all, 0.0)
            m_i = compute_vkt_eft_metrics(co_i, _rule_ulez_all, 0.0)
            comp_o = 100.0 - float(m_o["registry_raw_nc_count_pct"])
            comp_i = 100.0 - float(m_i["registry_raw_nc_count_pct"])
            phase = (
                "wave2_pre" if q <= "2021 Q3"
                else ("wave2_post_pre_w3_ann" if q <= "2022 Q3"
                else ("wave2_post_w3_anticipation" if q <= "2023 Q3" else "post_wave3_reference"))
            )
            rows.append(
                {
                    "series_type": "dvla_veh0105_veh1111_registry",
                    "period": q,
                    "phase": phase,
                    "zone": "Outer London",
                    "compliance_pct": comp_o,
                    "noncompliant_pct": float(m_o["registry_raw_nc_count_pct"]),
                    "source": "UK DfT/DVLA VEH0105 (Outer London body x fuel) x VEH1111 (GB Euro-class shares); OGL v3.0",
                    "inner_london_compliance_pct": comp_i,
                    "outer_minus_inner_pp": comp_o - comp_i,
                    "nox_noncompliant_emission_share_pct": float(m_o["eft_copert_nc_nox_share_pre_pct"]),
                }
            )

    comp_df = pd.DataFrame(rows)
    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    comp_df.to_csv(OUTPUT_TABLES_DIR / "outer_london_wave2_compliance.csv", index=False)
    print(f"[sdid-outer-w2] Saved Outer London Wave 2 fleet compliance ({len(comp_df)} rows).", flush=True)
    return comp_df


def _compute_direct_balanced_station_contrast(
    tr_in_st: pd.DataFrame,
    tr_out_st: pd.DataFrame,
    enf_date: str,
    n_boot_webb: int = 1999,
    seed: int = 42,
) -> dict[str, Any]:
    """Direct balanced-station Welch t-test and Webb (2023) WCR Inner-vs.-Outer Wave 2 contrast.

    Avoids the collinear donor-placebo SE collapse (`raw_rho = 0.984-1.000`, 56% null Type-I error)
    that occurs when `compute_joint_wave_comparison` is applied to two same-window treated zones
    benchmarked against the same donor pool. Operates directly on the 100%-balanced weather-normalized
    log station-monthly series `y_wn` for Inner and Outer London stations.
    """
    from scipy import stats as _stats
    from src.london_multiwave import webb_wild_cluster_bootstrap_did

    enf_ts = pd.Timestamp(enf_date)
    enf_ym = enf_ts.to_period("M").strftime("%Y-%m")
    drop_partial = enf_ts.day > 1

    def _station_deltas(df_st: pd.DataFrame) -> pd.Series:
        sub = df_st[df_st["ym"] != enf_ym].copy() if drop_partial else df_st.copy()
        if sub.empty:
            return pd.Series(dtype=float)
        pre = sub[sub["ym"] < enf_ym].groupby("station_id")["y_wn"].mean()
        post = sub[sub["ym"] > enf_ym if drop_partial else sub["ym"] >= enf_ym].groupby("station_id")["y_wn"].mean()
        both = pre.index.intersection(post.index)
        return (post.loc[both] - pre.loc[both]).astype(float)

    d_in = _station_deltas(tr_in_st)
    d_out = _station_deltas(tr_out_st)
    n_in = int(len(d_in))
    n_out = int(len(d_out))

    out: dict[str, Any] = {
        "n_treated_inner": n_in,
        "n_treated_outer": n_out,
        "direct_did_log": float("nan"),
        "direct_did_pct": float("nan"),
        "se_welch": float("nan"),
        "df_welch": float("nan"),
        "p_welch": float("nan"),
        "ci_low_welch_pct": float("nan"),
        "ci_high_welch_pct": float("nan"),
        "p_webb_wcr": float("nan"),
        "ci_low_webb_pct": float("nan"),
        "ci_high_webb_pct": float("nan"),
        "contrast_method": "direct_balanced_station_welch_and_webb_wcr",
    }
    if n_in < 1 or n_out < 1:
        return out

    diff_log = float(d_in.mean() - d_out.mean())
    out["direct_did_log"] = diff_log
    out["direct_did_pct"] = float(100.0 * (np.exp(diff_log) - 1.0))

    if n_in >= 2 and n_out >= 2:
        v_in = float(d_in.var(ddof=1))
        v_out = float(d_out.var(ddof=1))
        se_w = float(np.sqrt(v_in / n_in + v_out / n_out))
        out["se_welch"] = se_w
        if np.isfinite(se_w) and se_w > 1e-12:
            t_res = _stats.ttest_ind(d_in.to_numpy(dtype=float), d_out.to_numpy(dtype=float), equal_var=False)
            df_w = float(t_res.df)
            p_w = float(t_res.pvalue)
            t_crit = float(_stats.t.ppf(0.975, df=df_w))
            out["df_welch"] = df_w
            out["p_welch"] = p_w
            out["ci_low_welch_pct"] = float(100.0 * (np.exp(diff_log - t_crit * se_w) - 1.0))
            out["ci_high_welch_pct"] = float(100.0 * (np.exp(diff_log + t_crit * se_w) - 1.0))

    # Webb (2023) 6-point WCR bootstrap on exact balanced (station_id, ym) panel
    if n_in + n_out >= 4:
        s_in = tr_in_st[tr_in_st["ym"] != enf_ym].copy() if drop_partial else tr_in_st.copy()
        s_out = tr_out_st[tr_out_st["ym"] != enf_ym].copy() if drop_partial else tr_out_st.copy()
        s_in["is_tr"] = 1.0
        s_out["is_tr"] = 0.0
        comb = pd.concat([s_in[["station_id", "ym", "y_wn", "is_tr"]], s_out[["station_id", "ym", "y_wn", "is_tr"]]], ignore_index=True)
        comb["is_post"] = (comb["ym"] > enf_ym if drop_partial else comb["ym"] >= enf_ym).astype(float)
        comb["treat_x_post"] = comb["is_tr"] * comb["is_post"]
        webb = webb_wild_cluster_bootstrap_did(
            comb,
            y_col="y_wn",
            treat_col="treat_x_post",
            unit_col="station_id",
            time_col="ym",
            n_boot=n_boot_webb,
            seed=seed,
        )
        out["p_webb_wcr"] = float(webb["p_webb_wcr"])
        if np.isfinite(webb["ci_low_webb"]):
            out["ci_low_webb_pct"] = float(100.0 * (np.exp(float(webb["ci_low_webb"])) - 1.0))
        if np.isfinite(webb["ci_high_webb"]):
            out["ci_high_webb_pct"] = float(100.0 * (np.exp(float(webb["ci_high_webb"])) - 1.0))

    return out


def refresh_london_wave_comparison_tests() -> pd.DataFrame:
    """Recompute ONLY `outputs/tables/london_wave_comparison_tests.csv` with capped shared-donor df."""
    uk_donors = ingest_uk_donors()
    eu_donors = _attach_no2_nox_ratio(ingest_eu_donors())
    uk_donors = uk_donors[uk_donors["city"].isin(UK_DONOR_CITIES.keys())].copy()
    uk_donors_pure = uk_donors[~uk_donors["city"].isin(UK_DEFRA_CAP_FLAGGED_CITIES)].copy()

    common_cols = [
        "date", "city", "city_label", "country", "station_id", "site_class",
        "no2_ug_m3", "nox_ug_m3", "no_ug_m3", "no2_nox_ratio", "pm25_ug_m3", "pm10_ug_m3",
        *DEFAULT_WEATHER_COLS,
    ]
    def _align(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["date"] = pd.to_datetime(out["date"])
        for c in common_cols:
            if c not in out.columns:
                out[c] = np.nan
        return out[common_cols]

    eu_pool_uk = pd.concat([_align(uk_donors_pure), _align(eu_donors)], ignore_index=True)
    lon_panel = _attach_no2_nox_ratio(apply_audit_cleaning(pd.read_parquet(DATA_PROCESSED_DIR / "london_multiwave_panel.parquet")))
    lon_central = lon_panel[lon_panel["wave_zone"] == "central_2019"].copy(); lon_central["city"] = "london_central_2019"
    lon_inner = lon_panel[lon_panel["wave_zone"] == "inner_2021"].copy(); lon_inner["city"] = "london_inner_2021"
    lon_outer = lon_panel[lon_panel["wave_zone"] == "outer_2023"].copy(); lon_outer["city"] = "london_outer_2023"
    lon_all_in = lon_panel[lon_panel["wave_zone"].isin(["central_2019", "inner_2021", "outer_2023"])].copy(); lon_all_in["city"] = "london_all_inside_2023"

    w3_antic = (
        "2022-11", "2022-12", "2023-01", "2023-02", "2023-03",
        "2023-04", "2023-05", "2023-06", "2023-07", "2023-08",
    )

    wave_specs = [
        ("london_wave1_central", "uk_non_charging_caz", "london_central_2019", lon_central, uk_donors, "2019-04-08", "2019-04-01", "2018-01-01", "2020-02-29", ()),
        ("london_wave2_inner", "uk_non_charging_caz", "london_inner_2021", lon_inner, uk_donors, "2021-10-25", "2021-10-01", "2020-07-01", "2023-08-28", ()),
        ("london_wave3_outer", "uk_non_charging_caz", "london_outer_2023", lon_outer, uk_donors, "2023-08-29", "2022-11-01", "2021-11-01", "2025-09-30", w3_antic),
        ("london_wave3_all_inside", "uk_non_charging_caz", "london_all_inside_2023", lon_all_in, uk_donors, "2023-08-29", "2022-11-01", "2021-11-01", "2025-09-30", w3_antic),
        ("london_wave1_central_eu_pool", "pan_european_urban_non_lez", "london_central_2019", lon_central, eu_pool_uk, "2019-04-08", "2019-04-01", "2018-01-01", "2020-02-29", ()),
        ("london_wave2_inner_eu_pool", "pan_european_urban_non_lez", "london_inner_2021", lon_inner, eu_pool_uk, "2021-10-25", "2021-10-01", "2020-07-01", "2023-08-28", ()),
        ("london_wave3_outer_eu_pool", "pan_european_urban_non_lez", "london_outer_2023", lon_outer, eu_pool_uk, "2023-08-29", "2022-11-01", "2021-11-01", "2025-09-30", w3_antic),
        ("london_wave3_all_inside_eu_pool", "pan_european_urban_non_lez", "london_all_inside_2023", lon_all_in, eu_pool_uk, "2023-08-29", "2022-11-01", "2021-11-01", "2025-09-30", w3_antic),
    ]

    norm_cache: dict[tuple[Any, ...], pd.DataFrame] = {}
    def _get_st(df_obj: pd.DataFrame, tag: str, poll: str, pre_c: str, ws: str, we: str, req_m: tuple[str, ...], sc_f: str | None) -> pd.DataFrame:
        k = (tag, poll, pre_c, ws, we, req_m)
        if k not in norm_cache:
            norm_cache[k] = _weather_normalize_station_monthly(
                df=df_obj, pollutant=poll, pre_cutoff_date=pre_c, win_start=ws, win_end=we,
                required_months=req_m, log_scale=True, site_class_filter=None, strict_100pct_balance=True, max_workers=8,
            )
        base = norm_cache[k]
        return base if (base.empty or sc_f is None) else base[base["site_class"] == sc_f].copy()

    wave_placebo_store: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for exp_id, pool_tag, tr_key, tr_df, don_df, enf_date, pre_cutoff, w_start, w_end, excl_m in wave_specs:
        req_months = tuple(_expected_months(w_start, w_end, enf_date, exclude_months=excl_m))
        for poll in ("no2_ug_m3", "no_ug_m3"):
            for sc_lbl, sc_filt in [("all_sites", None), ("roadside_kerbside", "roadside_kerbside")]:
                tr_st = _get_st(tr_df, f"{tr_key}_{id(tr_df)}", poll, pre_cutoff, w_start, w_end, req_months, sc_filt)
                dn_st = _get_st(don_df, f"{pool_tag}_{id(don_df)}", poll, pre_cutoff, w_start, w_end, req_months, sc_filt)
                if tr_st.empty or dn_st.empty:
                    continue
                tr_rd = float((tr_st.drop_duplicates("station_id")["site_class"] == "roadside_kerbside").mean()) if sc_lbl == "all_sites" else None
                built = _build_balanced_matrix(
                    _aggregate_site_type_matched_city_monthly(tr_st, target_roadside_share=None),
                    tr_key,
                    _aggregate_site_type_matched_city_monthly(dn_st, target_roadside_share=tr_rd),
                    enf_date, exclude_months=excl_m, require_full_balance=True,
                )
                if built is None:
                    continue
                Y_co, y_tr, donor_names, _, t_pre = built
                tr_n_st = float(tr_st["station_id"].nunique())
                dn_map = dn_st.groupby("city")["station_id"].nunique().to_dict()
                co_n_st = np.array([float(dn_map.get(d, 1)) for d in donor_names], dtype=float)
                sd_log = run_sdid_inference(Y_co, y_tr, t_pre=t_pre, k_match=min(5, len(donor_names)), n_stations_tr=tr_n_st, n_stations_co=co_n_st)
                rp_map = {
                    donor_names[idx]: float(sd_log.rescaled_placebos[k])
                    for k, idx in enumerate(sd_log.valid_donor_indices)
                    if k < len(sd_log.rescaled_placebos) and np.isfinite(sd_log.rescaled_placebos[k])
                }
                wave_placebo_store[(exp_id, pool_tag, poll, sc_lbl)] = {
                    "tau_log": float(sd_log.tau_sdid),
                    "se_fp_log": float(sd_log.se_fp),
                    "ci_low_fp_log": float(sd_log.ci_low_fp),
                    "ci_high_fp_log": float(sd_log.ci_high_fp),
                    "df": max(1, len(sd_log.rescaled_placebos) - 1),
                    "rescaled_placebos": rp_map,
                }

    wave_comp_df = _build_london_wave_comparison_table(wave_placebo_store)
    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    wave_comp_df.to_csv(OUTPUT_TABLES_DIR / "london_wave_comparison_tests.csv", index=False)
    print(f"[sdid-wave-comp] Refreshed london_wave_comparison_tests.csv ({len(wave_comp_df)} rows).", flush=True)
    return wave_comp_df


def run_outer_london_wave2_external_sdid(
    n_boot_stage12: int = 500,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Outer London as a treated unit against external UK and pan-EU donors over Wave 2 .

    Tests whether Outer London (the within-city control ring during Inner ULEZ Wave 2, Oct 2021)
    experienced an NO2/NOx/NO/PM decline against external non-LEZ donor cities over:
      1. `post_lockdown_2020h2_2023` (2020-07-01..2023-08-28, matching Wave 2 Inner SDID window)
      2. `post_lockdown_pre_w3_ann_2020h2_2022m10` (2020-07-01..2022-10-31, strictly BEFORE the Nov 2022 Wave 3 announcement)
      3. `full_2018_2023` (2018-01-01..2023-08-28, matching the full within-city Wave 2 window)

    Includes formal pre-trend slope checks, leakage-free in-time pre-enforcement placebos, 95% CIs,
    a formal shared-donor Inner-vs-Outer Wave 2 SDID difference test, and Outer London Wave 2 fleet compliance.
    """
    from scipy import stats as _stats

    comp_df = compile_outer_london_wave2_compliance()

    uk_donors = ingest_uk_donors()
    eu_donors = _attach_no2_nox_ratio(ingest_eu_donors())
    uk_donors = uk_donors[uk_donors["city"].isin(UK_DONOR_CITIES.keys())].copy()
    uk_donors_pure = uk_donors[~uk_donors["city"].isin(UK_DEFRA_CAP_FLAGGED_CITIES)].copy()

    common_cols = [
        "date", "city", "city_label", "country", "station_id", "site_class",
        "no2_ug_m3", "nox_ug_m3", "no_ug_m3", "no2_nox_ratio", "pm25_ug_m3", "pm10_ug_m3",
        *DEFAULT_WEATHER_COLS,
    ]
    def _align(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["date"] = pd.to_datetime(out["date"])
        for c in common_cols:
            if c not in out.columns:
                out[c] = np.nan
        return out[common_cols]

    eu_pool_uk = pd.concat([_align(uk_donors_pure), _align(eu_donors)], ignore_index=True)

    lon_panel = apply_audit_cleaning(pd.read_parquet(DATA_PROCESSED_DIR / "london_multiwave_panel.parquet"))
    lon_panel = _attach_no2_nox_ratio(lon_panel)
    lon_outer = lon_panel[lon_panel["wave_zone"] == "outer_2023"].copy()
    lon_outer["city"] = "london_outer_wave2_test"
    lon_inner = lon_panel[lon_panel["wave_zone"] == "inner_2021"].copy()
    lon_inner["city"] = "london_inner_wave2_comp"

    # Extract summary compliance milestones for annotation
    dvla_sub = comp_df[comp_df["series_type"] == "dvla_veh0105_veh1111_registry"].set_index("period")
    dvla_20q3 = float(dvla_sub.loc["2020 Q3", "compliance_pct"]) if "2020 Q3" in dvla_sub.index else float("nan")
    dvla_21q3 = float(dvla_sub.loc["2021 Q3", "compliance_pct"]) if "2021 Q3" in dvla_sub.index else float("nan")
    dvla_23q3 = float(dvla_sub.loc["2023 Q3", "compliance_pct"]) if "2023 Q3" in dvla_sub.index else float("nan")

    # (win_label, w_start, w_end, enf_date, pre_cutoff, pl_fake_date, pl_start, pl_end, polls)
    win_specs = [
        (
            "post_lockdown_2020h2_2023",
            "2020-07-01", "2023-08-28", "2021-10-25", "2021-10-01",
            "2021-03-01", "2020-07-01", "2021-09-30",
            ["no2_ug_m3", "nox_ug_m3", "no_ug_m3", "pm25_ug_m3", "pm10_ug_m3"],
        ),
        (
            "post_lockdown_pre_w3_ann_2020h2_2022m10",
            "2020-07-01", "2022-10-31", "2021-10-25", "2021-10-01",
            "2021-03-01", "2020-07-01", "2021-09-30",
            ["no2_ug_m3", "nox_ug_m3", "no_ug_m3"],
        ),
        (
            "full_2018_2023",
            "2018-01-01", "2023-08-28", "2021-10-25", "2021-10-01",
            "2020-01-01", "2018-01-01", "2021-09-30",
            ["no2_ug_m3"],
        ),
    ]

    pool_specs = [
        ("uk_non_charging_caz", True, "primary", uk_donors),
        ("pan_european_urban_non_lez", False, "cross_national_robustness", eu_pool_uk),
    ]

    norm_cache: dict[tuple[Any, ...], pd.DataFrame] = {}

    def _get_st(df_obj: pd.DataFrame, tag: str, poll: str, pre_c: str, ws: str, we: str, req_m: tuple[str, ...], log_s: bool, sc_f: str | None) -> pd.DataFrame:
        k = (tag, poll, pre_c, ws, we, req_m, log_s)
        if k not in norm_cache:
            norm_cache[k] = _weather_normalize_station_monthly(
                df=df_obj, pollutant=poll, pre_cutoff_date=pre_c,
                win_start=ws, win_end=we, required_months=req_m,
                log_scale=log_s, site_class_filter=None,
                strict_100pct_balance=True, max_workers=8,
            )
        base = norm_cache[k]
        if base.empty or sc_f is None:
            return base
        return base[base["site_class"] == sc_f].copy()

    rows: list[dict[str, Any]] = []
    print("[sdid-outer-w2] Running Outer London external-donor SDID over Wave 2 windows...", flush=True)

    for win_lbl, w_start, w_end, enf_date, pre_c, pl_fake, pl_start, pl_end, polls in win_specs:
        req_months = tuple(_expected_months(w_start, w_end, enf_date, exclude_months=()))
        req_m_pl = tuple(_expected_months(pl_start, pl_end, pl_fake, exclude_months=()))
        dt_real = pd.Timestamp(enf_date)

        for pool_tag, is_prim, pool_role, don_df in pool_specs:
            for poll in polls:
                sc_list = (
                    [("all_sites", None), ("roadside_kerbside", "roadside_kerbside"), ("urban_background", "urban_background")]
                    if poll == "no2_ug_m3"
                    else [("all_sites", None)]
                )
                for sc_lbl, sc_filt in sc_list:
                    # Outer London (treated) & donors (log + level)
                    tr_st_log = _get_st(lon_outer, "outer", poll, pre_c, w_start, w_end, req_months, True, sc_filt)
                    dn_st_log = _get_st(don_df, pool_tag, poll, pre_c, w_start, w_end, req_months, True, sc_filt)
                    tr_st_lvl = _get_st(lon_outer, "outer", poll, pre_c, w_start, w_end, req_months, False, sc_filt)
                    dn_st_lvl = _get_st(don_df, pool_tag, poll, pre_c, w_start, w_end, req_months, False, sc_filt)
                    if tr_st_log.empty or dn_st_log.empty or tr_st_lvl.empty or dn_st_lvl.empty:
                        continue

                    tr_rd_sh = (
                        float((tr_st_log.drop_duplicates("station_id")["site_class"] == "roadside_kerbside").mean())
                        if sc_lbl == "all_sites"
                        else None
                    )
                    tr_m_log = _aggregate_site_type_matched_city_monthly(tr_st_log, target_roadside_share=None)
                    dn_m_log = _aggregate_site_type_matched_city_monthly(dn_st_log, target_roadside_share=tr_rd_sh)
                    built_log = _build_balanced_matrix(tr_m_log, "london_outer_wave2_test", dn_m_log, enf_date, require_full_balance=True)
                    if built_log is None:
                        continue
                    Y_co_log, y_tr_log, donor_names, months, t_pre = built_log

                    tr_m_lvl = _aggregate_site_type_matched_city_monthly(tr_st_lvl, target_roadside_share=None)
                    dn_m_lvl = _aggregate_site_type_matched_city_monthly(dn_st_lvl, target_roadside_share=tr_rd_sh)
                    built_lvl = _build_balanced_matrix(tr_m_lvl, "london_outer_wave2_test", dn_m_lvl, enf_date, require_full_balance=True)
                    if built_lvl is None:
                        continue
                    Y_co_lvl, y_tr_lvl, lvl_donors, _, t_pre_lvl = built_lvl
                    tr_n_st = float(tr_st_log["station_id"].nunique())
                    dn_n_st_map = dn_st_log.groupby("city")["station_id"].nunique().to_dict()
                    co_n_st = np.array([float(dn_n_st_map.get(d, 1)) for d in donor_names], dtype=float)
                    if lvl_donors != donor_names:
                        idx_map = {d: i for i, d in enumerate(lvl_donors)}
                        common_d = [d for d in donor_names if d in idx_map]
                        if len(common_d) < 3:
                            continue
                        Y_co_lvl = Y_co_lvl[[idx_map[d] for d in common_d]]
                        lvl_co_n_st = np.array([float(dn_n_st_map.get(d, 1)) for d in common_d], dtype=float)
                    else:
                        lvl_co_n_st = co_n_st

                    sd_log = run_sdid_inference(
                        Y_co_log, y_tr_log, t_pre=t_pre, k_match=min(5, len(donor_names)),
                        n_stations_tr=tr_n_st, n_stations_co=co_n_st,
                    )
                    sd_lvl = run_sdid_inference(
                        Y_co_lvl, y_tr_lvl, t_pre=t_pre_lvl, k_match=min(5, Y_co_lvl.shape[0]),
                        n_stations_tr=tr_n_st, n_stations_co=lvl_co_n_st,
                    )

                    # Two-way city+month bootstrap (SI diagnostic)
                    tr_bal = lon_outer[lon_outer["station_id"].isin(set(tr_st_log["station_id"].unique()))]
                    dn_bal = don_df[don_df["station_id"].isin(set(dn_st_log["station_id"].unique()))]
                    b_log = compute_stage12_block_bootstrap(
                        tr_daily=tr_bal, don_daily=dn_bal, treated_key="london_outer_wave2_test",
                        donor_keys=donor_names, pollutant=poll, enf_date=enf_date,
                        pre_cutoff_date=pre_c, keep_months=months, log_scale=True,
                        n_boot=n_boot_stage12, max_workers=12, tau_obs=sd_log.tau_sdid,
                        resample_cities=True, resample_treated_stations=True,
                        target_roadside_share=tr_rd_sh,
                    )

                    # Pre-trend check 1: OLS linear slope test on monthly pre-treatment SDID gaps
                    gaps_pre = (y_tr_log - (sd_log.omega_intercept + (sd_log.omega @ Y_co_log)))[:t_pre]
                    t_idx = np.arange(t_pre, dtype=float)
                    lr = _stats.linregress(t_idx, gaps_pre)
                    pretrend_slope = float(lr.slope)
                    pretrend_slope_se = float(lr.stderr)
                    pretrend_slope_p = float(lr.pvalue)

                    # Pre-trend check 2: leakage-free in-time pre-enforcement placebo (NO2)
                    pl_tau = pl_pct = pl_p_fp = pl_p_fp_perm = pl_ci_lo_pct = pl_ci_hi_pct = float("nan")
                    if poll == "no2_ug_m3" and sc_lbl in ("all_sites", "roadside_kerbside"):
                        tr_pre_only = lon_outer[pd.to_datetime(lon_outer["date"]) < dt_real].copy()
                        dn_pre_only = don_df[pd.to_datetime(don_df["date"]) < dt_real].copy()
                        tr_pl_st = _get_st(tr_pre_only, f"outer_pl_{win_lbl}", poll, pl_fake, pl_start, pl_end, req_m_pl, True, sc_filt)
                        dn_pl_st = _get_st(dn_pre_only, f"{pool_tag}_pl_{win_lbl}", poll, pl_fake, pl_start, pl_end, req_m_pl, True, sc_filt)
                        if not tr_pl_st.empty and not dn_pl_st.empty:
                            pl_rd = float((tr_pl_st.drop_duplicates("station_id")["site_class"] == "roadside_kerbside").mean()) if sc_lbl == "all_sites" else None
                            b_pl = _build_balanced_matrix(
                                _aggregate_site_type_matched_city_monthly(tr_pl_st, target_roadside_share=None),
                                "london_outer_wave2_test",
                                _aggregate_site_type_matched_city_monthly(dn_pl_st, target_roadside_share=pl_rd),
                                pl_fake,
                                require_full_balance=True,
                            )
                            if b_pl is not None:
                                Y_pl, y_pl, pl_d, _, t_pl = b_pl
                                sd_pl = run_sdid_inference(Y_pl, y_pl, t_pre=t_pl, k_match=min(5, len(pl_d)))
                                pl_tau = float(sd_pl.tau_sdid)
                                pl_pct = float(100.0 * (np.exp(sd_pl.tau_sdid) - 1.0))
                                pl_p_fp = float(sd_pl.p_fp_t)
                                pl_p_fp_perm = float(sd_pl.p_fp_perm)
                                pl_ci_lo_pct = float(100.0 * (np.exp(sd_pl.ci_low_fp) - 1.0)) if np.isfinite(sd_pl.ci_low_fp) else float("nan")
                                pl_ci_hi_pct = float(100.0 * (np.exp(sd_pl.ci_high_fp) - 1.0)) if np.isfinite(sd_pl.ci_high_fp) else float("nan")

                    # Inner vs Outer Wave 2 external SDID point estimates + direct balanced-station Welch/Webb contrast
                    # (DO NOT use compute_joint_wave_comparison collinear p_cov on same-window same-donor-pool contrasts!)
                    in_tau = in_pct = in_p_fp = in_p_fp_perm = diff_io_log = diff_io_pct = float("nan")
                    in_n_st_int = 0
                    direct_io: dict[str, Any] = {
                        "n_treated_inner": 0,
                        "n_treated_outer": int(tr_n_st),
                        "direct_did_log": float("nan"),
                        "direct_did_pct": float("nan"),
                        "se_welch": float("nan"),
                        "df_welch": float("nan"),
                        "p_welch": float("nan"),
                        "ci_low_welch_pct": float("nan"),
                        "ci_high_welch_pct": float("nan"),
                        "p_webb_wcr": float("nan"),
                        "ci_low_webb_pct": float("nan"),
                        "ci_high_webb_pct": float("nan"),
                        "contrast_method": "direct_balanced_station_welch_and_webb_wcr",
                    }
                    tr_in_st = _get_st(lon_inner, "inner", poll, pre_c, w_start, w_end, req_months, True, sc_filt)
                    if not tr_in_st.empty:
                        in_n_st_int = int(tr_in_st["station_id"].nunique())
                        in_rd = float((tr_in_st.drop_duplicates("station_id")["site_class"] == "roadside_kerbside").mean()) if sc_lbl == "all_sites" else None
                        b_in = _build_balanced_matrix(
                            _aggregate_site_type_matched_city_monthly(tr_in_st, target_roadside_share=None),
                            "london_inner_wave2_comp",
                            _aggregate_site_type_matched_city_monthly(dn_st_log, target_roadside_share=in_rd),
                            enf_date,
                            require_full_balance=True,
                        )
                        if b_in is not None:
                            Y_in, y_in, in_d, _, t_in = b_in
                            in_n_st = float(in_n_st_int)
                            in_co_n = np.array([float(dn_n_st_map.get(d, 1)) for d in in_d], dtype=float)
                            sd_in = run_sdid_inference(Y_in, y_in, t_pre=t_in, k_match=min(5, len(in_d)), n_stations_tr=in_n_st, n_stations_co=in_co_n)
                            in_tau = float(sd_in.tau_sdid)
                            in_pct = float(100.0 * (np.exp(sd_in.tau_sdid) - 1.0))
                            in_p_fp = float(sd_in.p_fp_t)
                            in_p_fp_perm = float(sd_in.p_fp_perm)
                            diff_io_log = float(in_tau - float(sd_log.tau_sdid))
                            diff_io_pct = float(in_pct - float(100.0 * (np.exp(sd_log.tau_sdid) - 1.0)))
                        direct_io = _compute_direct_balanced_station_contrast(
                            tr_in_st=tr_in_st,
                            tr_out_st=tr_st_log,
                            enf_date=enf_date,
                            n_boot_webb=1999,
                            seed=42,
                        )

                    pre_tr_mean = float(np.mean(y_tr_lvl[:t_pre]))
                    ci_lo_out, ci_hi_out, ci_lo_pct, ci_hi_pct, ci_method_out = _resolve_primary_fp_ci(
                        sd_log, is_ratio=False, pre_tr_mean=pre_tr_mean
                    )

                    rows.append(
                        {
                            "experiment": f"outer_london_wave2_{win_lbl}",
                            "window_label": win_lbl,
                            "window": f"{w_start}..{w_end}",
                            "enforcement_date": enf_date,
                            "treated_zone": "outer_2023",
                            "donor_pool": pool_tag,
                            "is_primary_donor_pool": bool(is_prim),
                            "donor_pool_role": pool_role,
                            "primary_inference_method": PRIMARY_INFERENCE_METHOD,
                            "ci_method": ci_method_out,
                            "perm_ci_95_achievable": bool(sd_log.perm_ci_95_achievable),
                            "pollutant": poll,
                            "site_class": sc_lbl,
                            "n_donors": int(sd_log.n_donors),
                            "n_treated_stations": int(tr_n_st),
                            "n_treated_outer": int(tr_n_st),
                            "n_treated_inner": int(in_n_st_int),
                            "t_pre_months": int(sd_log.t_pre),
                            "t_post_months": int(sd_log.t_post),
                            "pre_treated_mean": pre_tr_mean,
                            "tau_sdid_log": float(sd_log.tau_sdid),
                            "pct_sdid_log": float(100.0 * (np.exp(sd_log.tau_sdid) - 1.0)),
                            "se_fp_log": float(sd_log.se_fp),
                            "primary_p_value": float(sd_log.p_fp_perm),
                            "p_fp_t_log": float(sd_log.p_fp_t),
                            "p_fp_perm_log": float(sd_log.p_fp_perm),
                            "p_fp_size_perm_log": float(sd_log.p_fp_size_perm),
                            "ci_low": ci_lo_out,
                            "ci_high": ci_hi_out,
                            "ci_low_fp_log": float(sd_log.ci_low_fp),
                            "ci_high_fp_log": float(sd_log.ci_high_fp),
                            "ci_low_fp_perm_log": float(sd_log.ci_low_fp_perm),
                            "ci_high_fp_perm_log": float(sd_log.ci_high_fp_perm),
                            "ci_low_pct": ci_lo_pct,
                            "ci_high_pct": ci_hi_pct,
                            "se_stage12_boot_log": float(b_log.se_boot),
                            "p_stage12_boot_log": float(b_log.p_boot_empirical),
                            "boot_resample_mode": b_log.resample_mode,
                            "n_boot_draws": int(b_log.n_boot_ok),
                            "p_conformal_cwz_log": float(sd_log.p_conformal_cwz),
                            "cwz_adf_p_log": float(sd_log.cwz_adf_p),
                            "cwz_ar1_rho_log": float(sd_log.cwz_ar1_rho),
                            "cwz_stationary_ok_log": bool(sd_log.cwz_stationary_ok),
                            "tau_sdid_level": float(sd_lvl.tau_sdid),
                            "se_fp_level": float(sd_lvl.se_fp),
                            "p_fp_t_level": float(sd_lvl.p_fp_t),
                            "p_fp_perm_level": float(sd_lvl.p_fp_perm),
                            "ci_low_fp_level": float(sd_lvl.ci_low_fp),
                            "ci_high_fp_level": float(sd_lvl.ci_high_fp),
                            "pre_rmspe_sdid_log": float(sd_log.pre_rmspe_sdid),
                            "max_lambda_weight_log": float(sd_log.max_lambda_weight),
                            "eff_t_pre_log": float(sd_log.eff_t_pre),
                            "honestdid_delta_pre_max_log": float(sd_log.honestdid_delta_pre_max),
                            "honestdid_mbar_breakdown_log": float(sd_log.honestdid_mbar_breakdown),
                            "pretrend_slope_log_per_mo": pretrend_slope,
                            "pretrend_slope_se": pretrend_slope_se,
                            "pretrend_slope_p": pretrend_slope_p,
                            "intime_placebo_fake_date": pl_fake,
                            "intime_placebo_tau_log": pl_tau,
                            "intime_placebo_pct_log": pl_pct,
                            "intime_placebo_p_fp_t_log": pl_p_fp,
                            "intime_placebo_p_fp_perm_log": pl_p_fp_perm,
                            "intime_placebo_ci_low_pct": pl_ci_lo_pct,
                            "intime_placebo_ci_high_pct": pl_ci_hi_pct,
                            "inner_london_tau_sdid_log": in_tau,
                            "inner_london_pct_sdid_log": in_pct,
                            "inner_london_p_fp_t_log": in_p_fp,
                            "inner_london_p_fp_perm_log": in_p_fp_perm,
                            "inner_minus_outer_tau_log": diff_io_log,
                            "inner_minus_outer_pct_pts": diff_io_pct,
                            "inner_minus_outer_contrast_method": direct_io["contrast_method"],
                            "inner_minus_outer_direct_did_log": direct_io["direct_did_log"],
                            "inner_minus_outer_direct_did_pct": direct_io["direct_did_pct"],
                            "inner_minus_outer_se_welch": direct_io["se_welch"],
                            "inner_minus_outer_df_welch": direct_io["df_welch"],
                            "inner_minus_outer_p_welch": direct_io["p_welch"],
                            "inner_minus_outer_ci_low_welch_pct": direct_io["ci_low_welch_pct"],
                            "inner_minus_outer_ci_high_welch_pct": direct_io["ci_high_welch_pct"],
                            "inner_minus_outer_p_webb_wcr": direct_io["p_webb_wcr"],
                            "inner_minus_outer_ci_low_webb_pct": direct_io["ci_low_webb_pct"],
                            "inner_minus_outer_ci_high_webb_pct": direct_io["ci_high_webb_pct"],
                            "tfl_outer_compliance_jun2020_pct": 75.0,
                            "tfl_outer_compliance_may2022_pct": 85.0,
                            "tfl_outer_compliance_jun2023_pct": 90.9,
                            "dvla_outer_compliance_2020q3_pct": dvla_20q3,
                            "dvla_outer_compliance_2021q3_pct": dvla_21q3,
                            "dvla_outer_compliance_2023q3_pct": dvla_23q3,
                        }
                    )

    out_df = pd.DataFrame(rows)
    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUTPUT_TABLES_DIR / "outer_london_wave2_external_sdid.csv", index=False)
    print(f"[sdid-outer-w2] Saved {len(out_df)} Outer London Wave 2 external-donor SDID rows.", flush=True)
    return out_df, comp_df


def build_wave2_contrast_matrix(
    sdid_df: pd.DataFrame | None = None,
    outer_df: pd.DataFrame | None = None,
    mw_did_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Tabulate Wave 2 cross-city vs within-city contrast across BOTH windows & BOTH donor pools ."""
    if sdid_df is None:
        sdid_df = pd.read_csv(OUTPUT_TABLES_DIR / "sdid_cross_city_results.csv")
    if outer_df is None:
        outer_df = pd.read_csv(OUTPUT_TABLES_DIR / "outer_london_wave2_external_sdid.csv")
    if mw_did_df is None:
        mw_did_df = pd.read_csv(OUTPUT_TABLES_DIR / "london_multiwave_did.csv")

    rows: list[dict[str, Any]] = []
    for sc in ("all_sites", "roadside_kerbside"):
        for win_lbl in ("post_lockdown_2020h2_2023", "full_2018_2023"):
            w_sub = mw_did_df[
                (mw_did_df["wave"] == "wave2_inner_2021")
                & (mw_did_df["window_label"] == win_lbl)
                & (mw_did_df["pollutant"] == "no2_ug_m3")
                & (mw_did_df["site_class"] == sc)
                & (mw_did_df["control_def"] == "all_wave_controls")
            ]
            if w_sub.empty:
                continue
            wr = w_sub.iloc[0]

            for pool_tag, exp_id, is_prim in [
                ("uk_non_charging_caz", "london_wave2_inner", True),
                ("pan_european_urban_non_lez", "london_wave2_inner_eu_pool", False),
            ]:
                s_sub = sdid_df[
                    (sdid_df["experiment"] == exp_id)
                    & (sdid_df["donor_pool"] == pool_tag)
                    & (sdid_df["pollutant"] == "no2_ug_m3")
                    & (sdid_df["site_class"] == sc)
                ]
                if s_sub.empty:
                    continue
                sr = s_sub.iloc[0]

                o_sub = outer_df[
                    (outer_df["window_label"] == win_lbl)
                    & (outer_df["donor_pool"] == pool_tag)
                    & (outer_df["pollutant"] == "no2_ug_m3")
                    & (outer_df["site_class"] == sc)
                ]
                o_pct = float(o_sub.iloc[0]["pct_sdid_log"]) if not o_sub.empty else float("nan")
                o_ci_lo = float(o_sub.iloc[0]["ci_low_pct"]) if not o_sub.empty else float("nan")
                o_ci_hi = float(o_sub.iloc[0]["ci_high_pct"]) if not o_sub.empty else float("nan")
                o_p = float(o_sub.iloc[0]["p_fp_t_log"]) if not o_sub.empty else float("nan")
                o_p_perm = float(o_sub.iloc[0]["p_fp_perm_log"]) if (not o_sub.empty and "p_fp_perm_log" in o_sub.columns) else float("nan")

                w_did = float(wr["did_est"])
                w_ci_lo = float(wr["ci_low"]) if "ci_low" in wr else float(wr["ci_low_95"])
                w_ci_hi = float(wr["ci_high"]) if "ci_high" in wr else float(wr["ci_high_95"])
                w_pct = float(wr["pct_of_pre_mean"])
                w_pct_lo = float(wr["ci_low_pct"]) if "ci_low_pct" in wr else float(100.0 * w_ci_lo / float(wr["pre_treated_mean"]))
                w_pct_hi = float(wr["ci_high_pct"]) if "ci_high_pct" in wr else float(100.0 * w_ci_hi / float(wr["pre_treated_mean"]))
                w_ci_covers_zero = bool(w_ci_lo <= 0.0 <= w_ci_hi)

                c_pct = float(sr["pct_sdid_log"])
                c_lvl = float(sr["tau_sdid"])
                implied_atten_pct = (
                    float(100.0 * (1.0 - (w_pct / c_pct)))
                    if (np.isfinite(c_pct) and abs(c_pct) > 1e-6)
                    else float("nan")
                )
                implied_atten_lvl = (
                    float(100.0 * (1.0 - (w_did / c_lvl)))
                    if (np.isfinite(c_lvl) and abs(c_lvl) > 1e-6)
                    else float("nan")
                )

                rows.append(
                    {
                        "site_class": sc,
                        "within_window": win_lbl,
                        "cross_donor_pool": pool_tag,
                        "is_primary_donor_pool": bool(is_prim),
                        "within_did_ug_m3": w_did,
                        "within_ci_low_ug_m3": w_ci_lo,
                        "within_ci_high_ug_m3": w_ci_hi,
                        "within_pct": w_pct,
                        "within_ci_low_pct": w_pct_lo,
                        "within_ci_high_pct": w_pct_hi,
                        "within_p_value": float(wr["p_value"]),
                        "within_pretrend_p": float(wr["pretrend_p_value"]),
                        "within_ci_includes_zero": w_ci_covers_zero,
                        "cross_tau_log": float(sr["tau_sdid_log"]),
                        "cross_pct": c_pct,
                        "cross_ci_low_pct": float(sr["ci_low_pct"]),
                        "cross_ci_high_pct": float(sr["ci_high_pct"]),
                        "cross_p_fp_t": float(sr["p_fp_t_log"]),
                        "cross_p_fp_perm": float(sr["p_fp_perm_log"]),
                        "cross_level_ug_m3": c_lvl,
                        "cross_ci_low_ug_m3": float(sr["ci_low_fp"]),
                        "cross_ci_high_ug_m3": float(sr["ci_high_fp"]),
                        "outer_ext_pct": o_pct,
                        "outer_ext_ci_low_pct": o_ci_lo,
                        "outer_ext_ci_high_pct": o_ci_hi,
                        "outer_ext_p_fp_t": o_p,
                        "outer_ext_p_fp_perm": o_p_perm,
                        "gap_cross_minus_within_pct_pts": c_pct - w_pct,
                        "implied_attenuation_pct_scale": implied_atten_pct,
                        "implied_attenuation_level_scale": implied_atten_lvl,
                        "ratio_denominator_unstable": w_ci_covers_zero,
                    }
                )

    mat_df = pd.DataFrame(rows)
    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    mat_df.to_csv(OUTPUT_TABLES_DIR / "london_wave2_contrast_matrix.csv", index=False)
    print(f"[sdid-w2-contrast] Saved Wave 2 cross-city vs within-city contrast matrix ({len(mat_df)} rows).", flush=True)
    return mat_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Purified National & Pan-European Cross-City SDID Pipeline")
    parser.add_argument(
        "--wave-tests-and-outer-w2",
        action="store_true",
        help="Refresh only london_wave_comparison_tests.csv, outer_london_wave2_external_sdid.csv, and london_wave2_contrast_matrix.csv",
    )
    args = parser.parse_args()
    if args.wave_tests_and_outer_w2:
        refresh_london_wave_comparison_tests()
        outer_df, _ = run_outer_london_wave2_external_sdid()
        build_wave2_contrast_matrix(outer_df=outer_df)
        return

    out = run_all_cross_city_sdid()
    run_o3_ox_cross_city_sdid()
    run_western_eu_and_covariate_sdid()
    outer_df, _ = run_outer_london_wave2_external_sdid()
    build_wave2_contrast_matrix(sdid_df=out["results"], outer_df=outer_df)
    r = out["results"]
    print("\n=== CROSS-CITY SDID SUMMARY (NO2 ALL SITES, LOG-SCALE PRIMARY, p_FP,perm PRIMARY) ===")
    sub = r[(r["site_class"] == "all_sites") & (r["pollutant"] == "no2_ug_m3")]
    cols = [
        "experiment", "donor_pool", "donor_pool_role", "n_donors", "pct_sdid_log",
        "ci_low_pct", "ci_high_pct", "p_fp_perm_log", "p_fp_size_perm_log", "p_fp_t_log",
        "p_stage12_boot_log", "p_conformal_cwz_log", "cwz_stationary_ok_log",
        "honestdid_mbar_breakdown_log",
    ]
    print(sub[cols].to_string(index=False))


if __name__ == "__main__":
    main()
