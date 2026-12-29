"""DVSA Open MOT 2016–2024 Streaming Microdata Pipeline: Gate-0, VKT/Survival DDD, Fixed-Vintage SDID & Relocation SUTVA .

Streams GB DVSA Open MOT test_result archives (2016–2024, ~11 GB compressed, OGL v3.0; 2025 unpublished)
using DuckDB capped at `memory_limit='12GB'`, `threads=8`, plus native Deflate64
streaming (`inflate64`) for compression-type-9 ZIPs (`2017, 2022, 2023_dft, 2023_s3`).

Methodological & Hygiene Guards (docs/PAPER1_V2_DESIGN_PLAN.md & ):
  1. Gate-0 `vehicle_id` Continuity Audit (`mot_vehicle_id_continuity_audit.csv`):
     Measures exact `vehicle_id` overlap across every consecutive archive pair (including
     `2023_dft -> 2023_s3 -> 2024_s3` and `2023_dft -> 2024_s3`). Automatically activates clean
     split-regime linkage (`2016–2023_dft` + `2023_s3–2024_s3`) if an S3 hash reset occurred
     (`overlap < 0.70`), with zero fuzzy multi-column re-linking.
  2. Strict Mileage & Cohort Hygiene:
     - `test_class_id IN (4, 7)`, `test_type = 'NT'`, `test_result IN ('P', 'F', 'PRS')`.
     - Drops null/0/>=999,999 mileage, `1971-01-01` sentinels, `age < 4` years, and hybrids
       (`fuel_type IN ('DI', 'PE')` only for DDD).
     - Enforces `180 <= delta_days <= 640` (safe for COVID 6-month MOT extensions) with midpoint dating.
     - Drops pre-2022 km->miles unit breaks (`0.58 <= m_curr / m_prev <= 0.66`) and reverse miles->km
       jumps (`1.52 <= m_curr / m_prev <= 1.72`), plus implausible annual VKT `< 100` or `> 100,000` mi.
     - Excludes `S` (Sheffield/Chesterfield postcode overlap) from the donor MOT pool and explicitly
       documents `CV` (Coventry + Leamington Spa overlap) and `RG` (Reading / Home Counties overlap).
  3. Three Complementary Estimands:
     (a) Cell-weighted saturated Triple-Diff (`postcode_area x half_year x cohort_bin`, Webb 6-point
         wild cluster bootstrap CIs by `postcode_area`) on `ln(annual_vkt_miles)`, 18-month local
         survival, and 18-month GB survival (`Pre-Euro-6 Diesel <=2014` vs. `Compliant Petrol 2006–2014`
         and `Euro-6 Diesel 2016–2019`).
     (b) Fixed-vintage `age >= 4` log-count SDID (`first_use_year <= 2012`, eliminating 3-year new-car
         MOT exemption bias) + hybrid `N_MOT(Pre-Euro-6 Diesel <=2014) / N_VEH0105(Total Private Cars)`
         share (eliminating MOT-only denominator distortion).
     (c) Longitudinal `vehicle_id` Origin -> Destination Relocation SUTVA Matrix separating GB
         scrappage/exit from dirty-vehicle export into the London commuter ring and 14 GB AQ donors.

Outputs:
  - outputs/tables/mot_vehicle_id_continuity_audit.csv
  - outputs/tables/mot_vkt_survival_ddd.csv
  - outputs/tables/mot_relocation_sutva_matrix.csv

Usage:
    LEZ_V2_CACHE_DIR=/path/to/cache .venv/bin/python -m src.mot_vkt_panel
    # or explicitly: .venv/bin/python -m src.mot_vkt_panel --mot-dir data/mot --parquet-dir data/mot_parquet
"""

from __future__ import annotations

import argparse
import gzip
import os
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

from src.fleet_turnover_sdid import FLEET_CACHE_DIR, PURE_OUTER_9_CODES, UK_CAZ_LA_SPECS, parse_uk_veh_panel
from src.sdid_inference import run_sdid_inference

try:
    import inflate64
except ImportError:  # pragma: no cover
    inflate64 = None

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_TABLES_DIR = REPO_ROOT / "outputs" / "tables"

_MOT_CACHE_BASE = Path(os.environ.get("LEZ_V2_CACHE_DIR", str(REPO_ROOT / "data")))
DEFAULT_MOT_RAW_DIR = _MOT_CACHE_BASE / "mot"
DEFAULT_MOT_PARQUET_DIR = _MOT_CACHE_BASE / "mot_parquet"
DEFAULT_MOT_TMP_DIR = _MOT_CACHE_BASE / "mot_tmp"

# Ordered DVSA archive inventory (tag -> (filename, delimiter))
MOT_ARCHIVES: list[tuple[str, str, str]] = [
    ("2016", "test_result_2016.txt.gz", "|"),
    ("2017", "dft_test_result_2017.zip", "|"),
    ("2018", "dft_test_result_2018.zip", ","),
    ("2019", "dft_test_result_2019.zip", ","),
    ("2020", "dft_test_result_2020.zip", ","),
    ("2021", "dft_test_result_2021.zip", ","),
    ("2022", "dft_test_result_2022.zip", "|"),
    ("2023_dft", "dft_test_result_2023_dft.zip", "|"),
    ("2023_s3", "dft_test_result_2023_s3.zip", "|"),
    ("2024_s3", "mot_test_result_2024_s3.zip", ","),
]

# Postcode-area geographic classification (GB DVSA MOT; NI 'BT' absent from GB DVSA)
LONDON_CENTRAL_PC: frozenset[str] = frozenset({"EC", "WC"})
LONDON_INNER_COMPASS_PC: frozenset[str] = frozenset({"E", "N", "NW", "SE", "SW", "W"})
LONDON_INNER_ALL_PC: frozenset[str] = LONDON_CENTRAL_PC | LONDON_INNER_COMPASS_PC
LONDON_PURE_OUTER_PC: frozenset[str] = frozenset({"BR", "CR", "DA", "HA", "RM", "SM", "UB"})
LONDON_OUTER_MIXED_PC: frozenset[str] = frozenset({"EN", "IG", "KT", "TW"})
LONDON_OUTER_ALL_PC: frozenset[str] = LONDON_PURE_OUTER_PC | LONDON_OUTER_MIXED_PC

# 5–25 km Home Counties commuter ring around Greater London (excl. RG Reading AQ donor)
LONDON_COMMUTER_RING_PC: frozenset[str] = frozenset({
    "AL", "CM", "GU", "HP", "LU", "ME", "RH", "SG", "SL", "SS", "TN", "WD",
})

# UK CAZ / LEZ postcode areas (S strictly separated because S spans Sheffield CAZ + Chesterfield donor!)
UK_CAZ_CAR_TARGETING_PC: frozenset[str] = frozenset({"B", "BS", "G"})  # Birmingham, Bristol, Glasgow
UK_CAZ_COMMERCIAL_PC: frozenset[str] = frozenset({"BA", "PO", "BD", "NE"})  # Bath, Portsmouth, Bradford, Tyneside
UK_CAZ_SHEFFIELD_OVERLAP_PC: frozenset[str] = frozenset({"S"})  # Sheffield CAZ + Chesterfield overlap -> excl. from donors!

# 14 GB AQ Donor postcode areas (excluding S Sheffield/Chesterfield overlap; CV=Coventry+Leamington flagged; RG=Reading flagged)
UK_AQ_DONOR_PC_EXCL_S: frozenset[str] = frozenset({
    "LS", "L", "M", "SO", "CF", "HU", "LE", "PL", "CV", "SR", "ST", "TS", "NG", "RG",
})

# Other UK LEZ / ZEZ / Bus CAZ postcode areas excluded from purified GB controls
UK_OTHER_LEZ_EXCL_PC: frozenset[str] = frozenset({"AB", "DD", "EH", "OX", "YO", "BN", "NR"})
NON_GB_OR_ISLAND_EXCL_PC: frozenset[str] = frozenset({"BT", "GY", "IM", "JE", "KW", "ZE", "HS", "IV", "XX", "UN", ""})

KM_TO_MILES_RATIO_LO = 0.58
KM_TO_MILES_RATIO_HI = 0.66
MILES_TO_KM_RATIO_LO = 1.52
MILES_TO_KM_RATIO_HI = 1.72

WEBB_6_WEIGHTS = np.array(
    [-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)],
    dtype=float,
)


def classify_postcode_area(pc: str) -> str:
    """Map GB postcode area to mutually exclusive policy/control zone group."""
    p = str(pc).strip().upper()
    if p in LONDON_INNER_ALL_PC:
        return "london_inner"
    if p in LONDON_OUTER_ALL_PC:
        return "london_outer"
    if p in LONDON_COMMUTER_RING_PC:
        return "london_commuter_ring"
    if p in UK_CAZ_CAR_TARGETING_PC:
        return "uk_caz_car_targeting"
    if p in UK_CAZ_COMMERCIAL_PC:
        return "uk_caz_commercial"
    if p in UK_CAZ_SHEFFIELD_OVERLAP_PC:
        return "uk_caz_sheffield_S_overlap"
    if p in UK_AQ_DONOR_PC_EXCL_S:
        return "uk_aq_donors_excl_S"
    if p in UK_OTHER_LEZ_EXCL_PC:
        return "uk_other_lez_excluded"
    if p in NON_GB_OR_ISLAND_EXCL_PC or not p.isalpha() or len(p) > 2:
        return "excluded_invalid_or_island"
    return "gb_purified_control"


def _connect_duckdb(memory_limit: str = "12GB", threads: int = 8) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(database=":memory:")
    con.execute(f"SET memory_limit='{memory_limit}';")
    con.execute(f"SET threads={int(threads)};")
    con.execute("SET preserve_insertion_order=false;")
    return con


def _stream_extract_zip_member(zip_path: Path, info: zipfile.ZipInfo, out_path: Path) -> None:
    """Decompress a single ZIP member (Store/Deflate or Deflate64 type 9) to `out_path` in 4 MiB chunks."""
    if info.compress_type in (0, 8):
        with zipfile.ZipFile(zip_path, "r") as zf:
            with zf.open(info, "r") as src, open(out_path, "wb") as dst:
                shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
        return

    if info.compress_type == 9:
        if inflate64 is None:
            raise RuntimeError("`inflate64` package is required for Deflate64 (type 9) MOT archives.")
        with open(zip_path, "rb") as rawf, open(out_path, "wb") as dst:
            rawf.seek(info.header_offset)
            lh = rawf.read(30)
            if lh[:4] != b"PK\x03\x04":
                raise ValueError(f"Invalid local file header in {zip_path} for {info.filename}")
            fn_len = int.from_bytes(lh[26:28], "little")
            ex_len = int.from_bytes(lh[28:30], "little")
            rawf.seek(info.header_offset + 30 + fn_len + ex_len)

            inf = inflate64.Inflater()
            remaining = int(info.compress_size)
            chunk_size = 4 * 1024 * 1024
            while remaining > 0:
                buf = rawf.read(min(chunk_size, remaining))
                if not buf:
                    break
                remaining -= len(buf)
                dec = inf.inflate(buf)
                if dec:
                    dst.write(dec)
            tail = inf.inflate(b"")
            if tail:
                dst.write(tail)
        return

    raise NotImplementedError(f"Unsupported ZIP compression type {info.compress_type} in {zip_path}")


def ingest_mot_archive_to_parquet(
    tag: str,
    raw_path: Path,
    delim: str,
    parquet_path: Path,
    tmp_dir: Path,
    memory_limit: str = "12GB",
    threads: int = 8,
) -> dict[str, Any]:
    """Stream-filter one raw MOT archive (.txt.gz or .zip) into a compact ZSTD annual Parquet."""
    if parquet_path.exists() and parquet_path.stat().st_size > 100_000:
        con = _connect_duckdb(memory_limit=memory_limit, threads=threads)
        n_rows, n_veh = con.execute(
            f"SELECT COUNT(*), COUNT(DISTINCT vehicle_id) FROM read_parquet('{parquet_path}')"
        ).fetchone()
        con.close()
        return {"tag": tag, "n_rows": int(n_rows), "n_distinct_vehicles": int(n_veh), "cached": True}

    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    part_parquets: list[Path] = []
    con = _connect_duckdb(memory_limit=memory_limit, threads=threads)

    def _ingest_csv_file(csv_p: Path, out_pq: Path) -> None:
        # DuckDB all_varchar + TRY_CAST safely handles float mileage ("65494.0"), quotes, & trailing completed_date
        def _build_q(extra_opts: str) -> str:
            return f"""
        COPY (
            SELECT
                TRY_CAST(TRIM(vehicle_id) AS BIGINT) AS vehicle_id,
                TRY_CAST(SUBSTR(TRIM(test_date), 1, 10) AS DATE) AS test_date,
                TRY_CAST(TRIM(test_class_id) AS TINYINT) AS test_class_id,
                UPPER(TRIM(test_result)) AS test_result,
                CAST(ROUND(TRY_CAST(TRIM(test_mileage) AS DOUBLE)) AS INTEGER) AS test_mileage,
                UPPER(TRIM(postcode_area)) AS postcode_area,
                UPPER(TRIM(fuel_type)) AS fuel_type,
                TRY_CAST(SUBSTR(TRIM(first_use_date), 1, 10) AS DATE) AS first_use_date,
                CAST(EXTRACT(YEAR FROM TRY_CAST(SUBSTR(TRIM(first_use_date), 1, 10) AS DATE)) AS SMALLINT) AS first_use_year
            FROM read_csv(
                '{csv_p}',
                delim='{delim}',
                header=true,
                all_varchar=true,
                ignore_errors=true,
                {extra_opts}
            )
            WHERE TRY_CAST(TRIM(vehicle_id) AS BIGINT) IS NOT NULL
              AND TRY_CAST(TRIM(test_class_id) AS TINYINT) IN (4, 7)
              AND UPPER(TRIM(test_type)) = 'NT'
              AND UPPER(TRIM(test_result)) IN ('P', 'F', 'PRS')
              AND TRY_CAST(SUBSTR(TRIM(test_date), 1, 10) AS DATE) IS NOT NULL
              AND TRY_CAST(SUBSTR(TRIM(first_use_date), 1, 10) AS DATE) IS NOT NULL
              AND TRY_CAST(SUBSTR(TRIM(first_use_date), 1, 10) AS DATE) != DATE '1971-01-01'
              AND EXTRACT(YEAR FROM TRY_CAST(SUBSTR(TRIM(first_use_date), 1, 10) AS DATE)) BETWEEN 1981 AND 2024
              AND TRY_CAST(TRIM(test_mileage) AS DOUBLE) > 0
              AND TRY_CAST(TRIM(test_mileage) AS DOUBLE) < 999999
              AND LENGTH(TRIM(postcode_area)) BETWEEN 1 AND 2
        ) TO '{out_pq}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 500000);
        """

        try:
            con.execute(_build_q("strict_mode=false"))
        except duckdb.Error:
            con.execute(_build_q("strict_mode=false, null_padding=true, parallel=false"))

    try:
        if raw_path.name.endswith(".gz"):
            # DuckDB natively reads .gz directly!
            _ingest_csv_file(raw_path, parquet_path)
        elif raw_path.name.endswith(".zip"):
            with zipfile.ZipFile(raw_path, "r") as zf:
                members = [
                    i for i in zf.infolist()
                    if not i.is_dir()
                    and not i.filename.startswith("__MACOSX")
                    and (i.filename.lower().endswith(".csv") or i.filename.lower().endswith(".txt"))
                ]
            for idx, info in enumerate(members):
                tmp_csv = tmp_dir / f"mot_{tag}_m{idx:02d}.csv"
                part_pq = tmp_dir / f"mot_{tag}_m{idx:02d}.parquet"
                try:
                    _stream_extract_zip_member(raw_path, info, tmp_csv)
                    _ingest_csv_file(tmp_csv, part_pq)
                    part_parquets.append(part_pq)
                finally:
                    if tmp_csv.exists():
                        tmp_csv.unlink()
            if len(part_parquets) == 1:
                shutil.move(str(part_parquets[0]), str(parquet_path))
                part_parquets.clear()
            else:
                pq_list_sql = ", ".join(f"'{p}'" for p in part_parquets)
                con.execute(
                    f"COPY (SELECT * FROM read_parquet([{pq_list_sql}])) "
                    f"TO '{parquet_path}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 500000);"
                )
        else:
            raise ValueError(f"Unsupported MOT archive format: {raw_path}")

        n_rows, n_veh = con.execute(
            f"SELECT COUNT(*), COUNT(DISTINCT vehicle_id) FROM read_parquet('{parquet_path}')"
        ).fetchone()
    finally:
        for p in part_parquets:
            if p.exists():
                p.unlink()
        con.close()

    print(f"[mot] Ingested {tag}: {n_rows:,} rows, {n_veh:,} distinct vehicles -> {parquet_path.name}", flush=True)
    return {"tag": tag, "n_rows": int(n_rows), "n_distinct_vehicles": int(n_veh), "cached": False}


def run_gate0_continuity_audit(
    parquet_map: dict[str, Path],
    memory_limit: str = "12GB",
    threads: int = 8,
) -> tuple[pd.DataFrame, str]:
    """Gate-0 audit: compute exact consecutive `vehicle_id` overlap rates across all archive pairs."""
    pairs = [
        ("2016", "2017"),
        ("2017", "2018"),
        ("2018", "2019"),
        ("2019", "2020"),
        ("2020", "2021"),
        ("2021", "2022"),
        ("2022", "2023_dft"),
        ("2023_dft", "2023_s3"),
        ("2023_s3", "2024_s3"),
        ("2023_dft", "2024_s3"),
    ]
    con = _connect_duckdb(memory_limit=memory_limit, threads=threads)
    rows: list[dict[str, Any]] = []
    overlap_lookup: dict[tuple[str, str], float] = {}

    for a, b in pairs:
        if a not in parquet_map or b not in parquet_map:
            continue
        pa, pb = parquet_map[a], parquet_map[b]
        res = con.execute(f"""
            WITH va AS (SELECT DISTINCT vehicle_id FROM read_parquet('{pa}')),
                 vb AS (SELECT DISTINCT vehicle_id FROM read_parquet('{pb}'))
            SELECT
                (SELECT COUNT(*) FROM va) AS n_a,
                (SELECT COUNT(*) FROM vb) AS n_b,
                (SELECT COUNT(*) FROM va INNER JOIN vb USING (vehicle_id)) AS n_overlap
        """).fetchone()
        n_a, n_b, n_ov = int(res[0]), int(res[1]), int(res[2])
        rate_a = n_ov / max(n_a, 1)
        rate_b = n_ov / max(n_b, 1)
        overlap_lookup[(a, b)] = rate_a
        rows.append({
            "archive_from": a,
            "archive_to": b,
            "n_vehicles_from": n_a,
            "n_vehicles_to": n_b,
            "n_overlap": n_ov,
            "overlap_rate_from": round(rate_a, 5),
            "overlap_rate_to": round(rate_b, 5),
            "gate0_pass_ge_070": bool(rate_a >= 0.70),
        })
    con.close()

    # Determine linkage regime strictly from Gate-0 evidence (zero fuzzy re-linking!)
    ov_23dft_24s3 = overlap_lookup.get(("2023_dft", "2024_s3"), 0.0)
    ov_23s3_24s3 = overlap_lookup.get(("2023_s3", "2024_s3"), 0.0)
    ov_22_23dft = overlap_lookup.get(("2022", "2023_dft"), 0.0)

    if ov_23dft_24s3 >= 0.70 and ov_22_23dft >= 0.70:
        linkage_regime = "continuous_2016_2024_via_2023_dft"
    elif ov_22_23dft >= 0.70 and ov_23s3_24s3 >= 0.70:
        linkage_regime = "split_regime_2016_2023dft_and_2023s3_2024s3"
    else:
        linkage_regime = "regime_2016_2023dft_only_2024_unlinked"

    df = pd.DataFrame(rows)
    df["selected_linkage_regime"] = linkage_regime
    df["split_regime_triggered"] = linkage_regime != "continuous_2016_2024_via_2023_dft"
    print(f"[mot/gate0] Selected linkage regime: {linkage_regime} (2023_dft->2024_s3={ov_23dft_24s3:.4f}, 2023_s3->2024_s3={ov_23s3_24s3:.4f})", flush=True)
    return df, linkage_regime


def _postcode_case_sql(col: str = "postcode_area") -> str:
    def _in(s: frozenset[str]) -> str:
        return ", ".join(f"'{x}'" for x in sorted(s))

    return f"""
        CASE
            WHEN {col} IN ({_in(LONDON_INNER_ALL_PC)}) THEN 'london_inner'
            WHEN {col} IN ({_in(LONDON_OUTER_ALL_PC)}) THEN 'london_outer'
            WHEN {col} IN ({_in(LONDON_COMMUTER_RING_PC)}) THEN 'london_commuter_ring'
            WHEN {col} IN ({_in(UK_CAZ_CAR_TARGETING_PC)}) THEN 'uk_caz_car_targeting'
            WHEN {col} IN ({_in(UK_CAZ_COMMERCIAL_PC)}) THEN 'uk_caz_commercial'
            WHEN {col} IN ({_in(UK_CAZ_SHEFFIELD_OVERLAP_PC)}) THEN 'uk_caz_sheffield_S_overlap'
            WHEN {col} IN ({_in(UK_AQ_DONOR_PC_EXCL_S)}) THEN 'uk_aq_donors_excl_S'
            WHEN {col} IN ({_in(UK_OTHER_LEZ_EXCL_PC)}) THEN 'uk_other_lez_excluded'
            WHEN {col} IN ({_in(NON_GB_OR_ISLAND_EXCL_PC)}) THEN 'excluded_invalid_or_island'
            ELSE 'gb_purified_control'
        END
    """


def estimate_cell_weighted_ddd_webb(
    cell_df: pd.DataFrame,
    treated_pcs: set[str],
    control_pcs: set[str],
    treated_cohort: str,
    control_cohort: str,
    pre_periods: set[str],
    post_periods: set[str],
    outcome_col: str,
    weight_col: str = "n_obs",
    n_boot: int = 999,
    seed: int = 202604,
) -> dict[str, Any]:
    """Exact cell-weighted saturated Triple-Diff (area*cohort, period*cohort, area*period FE) + Webb WCR CI.

    Because the saturated 3-way model has exact 2-cohort contrast `d_it = Y_{i,t,tr_cohort} - Y_{i,t,co_cohort}`
    within every `(postcode_area, half_year)` cell, the exact cell-weighted saturated DDD estimator
    equals the precision-weighted TWFE DiD on the within-(area, period) cohort difference `d_it` with
    weights `w_it = (w_1 * w_0) / (w_1 + w_0)` (algebraically identical by Frisch-Waugh-Lovell!).
    """
    all_pcs = treated_pcs | control_pcs
    all_per = pre_periods | post_periods
    sub = cell_df[
        cell_df["postcode_area"].isin(all_pcs)
        & cell_df["half_year"].isin(all_per)
        & cell_df["cohort_bin"].isin({treated_cohort, control_cohort})
        & (cell_df[weight_col] > 0)
        & np.isfinite(cell_df[outcome_col])
    ].copy()

    # Pivot to paired (postcode_area, half_year) cells with both cohorts present
    c1 = sub[sub["cohort_bin"] == treated_cohort].set_index(["postcode_area", "half_year"])
    c0 = sub[sub["cohort_bin"] == control_cohort].set_index(["postcode_area", "half_year"])
    common = c1.index.intersection(c0.index)
    if len(common) < 20:
        return {"ok": False, "n_cells": len(common)}

    d_df = pd.DataFrame(index=common)
    d_df["d_y"] = c1.loc[common, outcome_col].to_numpy(dtype=float) - c0.loc[common, outcome_col].to_numpy(dtype=float)
    w1 = c1.loc[common, weight_col].to_numpy(dtype=float)
    w0 = c0.loc[common, weight_col].to_numpy(dtype=float)
    # Harmonic cell weight = exact FWL weight for saturated 3-way FE cell-weighted OLS!
    d_df["w"] = (w1 * w0) / np.maximum(w1 + w0, 1e-12)
    d_df["n_tr_veh"] = w1
    d_df["n_co_veh"] = w0
    d_df = d_df.reset_index()
    d_df["is_treated"] = d_df["postcode_area"].isin(treated_pcs).astype(float)
    d_df["is_post"] = d_df["half_year"].isin(post_periods).astype(float)
    d_df["D"] = d_df["is_treated"] * d_df["is_post"]

    # Keep only postcode_areas present in both pre and post
    area_spans = d_df.groupby("postcode_area")["is_post"].nunique()
    valid_areas = set(area_spans[area_spans == 2].index)
    d_df = d_df[d_df["postcode_area"].isin(valid_areas)].reset_index(drop=True)
    if d_df["is_treated"].sum() < 2 or (1.0 - d_df["is_treated"]).sum() < 5:
        return {"ok": False, "n_cells": len(d_df)}

    # Weighted two-way within-transformation (area FE + half_year FE) via alternating projections (exact to 1e-12)
    y = d_df["d_y"].to_numpy(dtype=float)
    x = d_df["D"].to_numpy(dtype=float)
    w = d_df["w"].to_numpy(dtype=float)
    areas, area_idx = np.unique(d_df["postcode_area"].to_numpy(), return_inverse=True)
    periods, per_idx = np.unique(d_df["half_year"].to_numpy(), return_inverse=True)
    G = len(areas)
    T = len(periods)

    def _demean_2way(v: np.ndarray) -> np.ndarray:
        r = v.copy()
        w_area = np.bincount(area_idx, weights=w, minlength=G)
        w_per = np.bincount(per_idx, weights=w, minlength=T)
        for _ in range(80):
            m_a = np.bincount(area_idx, weights=w * r, minlength=G) / np.maximum(w_area, 1e-15)
            r = r - m_a[area_idx]
            m_t = np.bincount(per_idx, weights=w * r, minlength=T) / np.maximum(w_per, 1e-15)
            r = r - m_t[per_idx]
            if np.max(np.abs(m_a)) < 1e-12 and np.max(np.abs(m_t)) < 1e-12:
                break
        return r

    y_til = _demean_2way(y)
    x_til = _demean_2way(x)
    denom = float(np.sum(w * x_til * x_til))
    if denom <= 1e-12:
        return {"ok": False, "n_cells": len(d_df)}

    beta = float(np.sum(w * x_til * y_til) / denom)
    resid = y_til - beta * x_til

    # CR1 cluster-robust SE by postcode_area
    scores = np.bincount(area_idx, weights=w * x_til * resid, minlength=G)
    n_obs = len(d_df)
    dof_corr = (G / max(G - 1, 1)) * ((n_obs - 1) / max(n_obs - G - T, 1))
    se_cr1 = float(np.sqrt(dof_corr * np.sum(scores ** 2)) / denom)
    t_obs = beta / max(se_cr1, 1e-12)
    p_cr1 = float(2.0 * (1.0 - stats.t.cdf(abs(t_obs), df=max(G - 1, 1))))

    # Restricted Wild Cluster Bootstrap (Webb 6-point weights) with exact test-inverted 95% CI
    # Exploits exact linearity of the WCR restricted residual u(beta_0) = y_til - beta_0 * x_til
    # (Roodman, Nielsen, MacKinnon & Webb 2019; MacKinnon, Nielsen & Webb 2023).
    rng = np.random.default_rng(seed)
    W_boot = rng.choice(WEBB_6_WEIGHTS, size=(n_boot, G))

    w_area = np.bincount(area_idx, weights=w, minlength=G)
    w_per = np.bincount(per_idx, weights=w, minlength=T)
    u_inv = 1.0 / np.maximum(w_area, 1e-15)
    t_inv = 1.0 / np.maximum(w_per, 1e-15)
    U_w = np.zeros((G, n_obs), dtype=float)
    U_w[area_idx, np.arange(n_obs)] = w
    T_w = np.zeros((T, n_obs), dtype=float)
    T_w[per_idx, np.arange(n_obs)] = w
    U_ind = np.zeros((G, n_obs), dtype=float)
    U_ind[area_idx, np.arange(n_obs)] = 1.0
    wx = w * x_til

    def _demean_2way_mat(mat: np.ndarray) -> np.ndarray:
        R = mat.copy()
        for _ in range(80):
            m_a = (U_w @ R) * u_inv[:, None]
            R -= m_a[area_idx, :]
            m_t = (T_w @ R) * t_inv[:, None]
            R -= m_t[per_idx, :]
            if float(np.max(np.abs(m_a))) < 1e-12 and float(np.max(np.abs(m_t))) < 1e-12:
                break
        return R

    dA_parts: list[np.ndarray] = []
    dB_parts: list[np.ndarray] = []
    qAA_parts: list[np.ndarray] = []
    qAB_parts: list[np.ndarray] = []
    qBB_parts: list[np.ndarray] = []
    batch_size = 500
    for start in range(0, n_boot, batch_size):
        V_c = W_boot[start : start + batch_size, area_idx].T  # (n_obs, b_cur)
        A = _demean_2way_mat(y_til[:, None] * V_c)
        B = _demean_2way_mat(x_til[:, None] * V_c)
        dA = (wx @ A) / denom
        dB = (wx @ B) / denom
        EA = A - x_til[:, None] * dA[None, :]
        EB = B - x_til[:, None] * dB[None, :]
        SA = U_ind @ (wx[:, None] * EA)
        SB = U_ind @ (wx[:, None] * EB)
        dA_parts.append(dA)
        dB_parts.append(dB)
        qAA_parts.append(np.sum(SA * SA, axis=0))
        qAB_parts.append(np.sum(SA * SB, axis=0))
        qBB_parts.append(np.sum(SB * SB, axis=0))

    dA_all = np.concatenate(dA_parts)
    dB_all = np.concatenate(dB_parts)
    qAA_all = np.concatenate(qAA_parts)
    qAB_all = np.concatenate(qAB_parts)
    qBB_all = np.concatenate(qBB_parts)
    c2 = dof_corr / (denom * denom)

    def _p_wcr(beta0: float) -> float:
        t_o = abs((beta - beta0) / max(se_cr1, 1e-12))
        num = np.abs(dA_all - beta0 * dB_all)
        se_b = np.sqrt(np.maximum(c2 * (qAA_all - 2.0 * beta0 * qAB_all + (beta0 * beta0) * qBB_all), 0.0))
        t_b = num / np.maximum(se_b, 1e-12)
        return float((1.0 + np.sum(t_b >= t_o)) / (n_boot + 1.0))

    p_webb = _p_wcr(0.0)
    alpha = 0.05

    def _invert_wcr_side(direction: float) -> float:
        """Find outermost crossing of p_WCR(beta_0) = alpha (convex hull of exact WCR confidence set).

        With small treated-cluster counts (e.g. G_tr = 3 CAZs), p_WCR(beta_0) can dip locally
        below alpha before rising back above alpha. Expanding past any interior dip and scanning
        a dense grid from beta to outer guarantees we bisect the true outermost boundary.
        """
        step = max(se_cr1, 1e-4)
        # Ensure search bracket extends well past 0.0 whenever 0.0 is in the search direction
        min_reach = max(4.0 * step, (abs(beta) + 4.0 * step) if (direction * (-beta) > 0) else 0.0)
        outer = beta + direction * min_reach
        found = False
        for _ in range(28):
            if (
                _p_wcr(outer) < alpha
                and _p_wcr(beta + direction * (2.0 * abs(outer - beta))) < alpha
                and _p_wcr(beta + direction * (4.0 * abs(outer - beta))) < alpha
            ):
                found = True
                break
            outer = beta + direction * (2.0 * abs(outer - beta))
        if not found:
            return float(direction * np.inf)

        grid = np.linspace(beta, outer, 256)
        p_vals = np.array([_p_wcr(float(g)) for g in grid], dtype=float)
        in_set = np.where(p_vals >= alpha)[0]
        if len(in_set) == 0:
            return float(beta)
        k_last = int(in_set[-1])
        if k_last >= len(grid) - 1:
            return float(outer)
        lo_b, hi_b = float(grid[k_last]), float(grid[k_last + 1])
        for _ in range(44):
            mid = 0.5 * (lo_b + hi_b)
            if _p_wcr(mid) >= alpha:
                lo_b = mid
            else:
                hi_b = mid
            if abs(hi_b - lo_b) <= 1e-6 * max(se_cr1, 1e-4):
                break
        return float(0.5 * (lo_b + hi_b))

    ci_lo_webb = _invert_wcr_side(-1.0)
    ci_hi_webb = _invert_wcr_side(+1.0)

    return {
        "ok": True,
        "beta_ddd": round(beta, 6),
        "se_cr1": round(se_cr1, 6),
        "p_cr1": round(p_cr1, 5),
        "p_webb_wcr": round(p_webb, 5),
        "ci_low_webb": round(ci_lo_webb, 6) if np.isfinite(ci_lo_webb) else float(ci_lo_webb),
        "ci_high_webb": round(ci_hi_webb, 6) if np.isfinite(ci_hi_webb) else float(ci_hi_webb),
        "n_clusters": int(G),
        "n_treated_areas": int(d_df.loc[d_df["is_treated"] == 1.0, "postcode_area"].nunique()),
        "n_control_areas": int(d_df.loc[d_df["is_treated"] == 0.0, "postcode_area"].nunique()),
        "n_cells": int(len(d_df)),
        "n_treated_cohort_obs": int(d_df["n_tr_veh"].sum()),
        "n_control_cohort_obs": int(d_df["n_co_veh"].sum()),
    }


def run_mot_vkt_pipeline(
    mot_raw_dir: Path = DEFAULT_MOT_RAW_DIR,
    parquet_dir: Path = DEFAULT_MOT_PARQUET_DIR,
    tmp_dir: Path = DEFAULT_MOT_TMP_DIR,
    output_dir: Path = OUTPUT_TABLES_DIR,
    memory_limit: str = "12GB",
    threads: int = 8,
    n_boot: int = 999,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Execute full DVSA Open MOT 2016–2024 pipeline: Gate-0, VKT/Survival DDD, Fixed-Vintage SDID & Relocation Matrix."""
    parquet_map: dict[str, Path] = {}
    for tag, fname, delim in MOT_ARCHIVES:
        pq_p = parquet_dir / f"mot_clean_{tag}.parquet"
        if pq_p.exists() and pq_p.stat().st_size > 100_000:
            parquet_map[tag] = pq_p
            continue
        raw_p = mot_raw_dir / fname
        if not raw_p.exists():
            raise FileNotFoundError(f"Missing MOT raw archive: {raw_p}")
        ingest_mot_archive_to_parquet(
            tag=tag,
            raw_path=raw_p,
            delim=delim,
            parquet_path=pq_p,
            tmp_dir=tmp_dir,
            memory_limit=memory_limit,
            threads=threads,
        )
        parquet_map[tag] = pq_p

    # Stage 1: Gate-0 vehicle_id continuity audit
    gate0_df, linkage_regime = run_gate0_continuity_audit(
        parquet_map, memory_limit=memory_limit, threads=threads
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    gate0_df.to_csv(output_dir / "mot_vehicle_id_continuity_audit.csv", index=False)

    # Select non-overlapping longitudinal parquet sets cleanly respecting Gate-0!
    if linkage_regime == "continuous_2016_2024_via_2023_dft":
        regime_sets = [
            ("full_2016_2024", ["2016", "2017", "2018", "2019", "2020", "2021", "2022", "2023_dft", "2024_s3"])
        ]
    elif linkage_regime == "split_regime_2016_2023dft_and_2023s3_2024s3":
        regime_sets = [
            ("regime_a_2016_2023dft", ["2016", "2017", "2018", "2019", "2020", "2021", "2022", "2023_dft"]),
            ("regime_b_2023s3_2024s3", ["2023_s3", "2024_s3"]),
        ]
    else:
        regime_sets = [
            ("regime_a_2016_2023dft", ["2016", "2017", "2018", "2019", "2020", "2021", "2022", "2023_dft"])
        ]

    # Always use the non-duplicate 2016..2024 annual stack (with 2023_dft) for cross-sectional fixed-vintage counts!
    all_annual_pqs = [
        parquet_map[t] for t in ["2016", "2017", "2018", "2019", "2020", "2021", "2022", "2023_dft", "2024_s3"]
    ]
    all_annual_sql = ", ".join(f"'{p}'" for p in all_annual_pqs)
    pc_case_sql = _postcode_case_sql("postcode_area")

    con = _connect_duckdb(memory_limit=memory_limit, threads=threads)

    # ------------------------------------------------------------------
    # Stage 2A: Compute consecutive-test VKT & 18-month survival cells in DuckDB
    # ------------------------------------------------------------------
    print(f"[mot] Aggregating VKT & 18-month survival cells in DuckDB (regime={linkage_regime})...", flush=True)
    vkt_cell_frames: list[pd.DataFrame] = []
    surv_cell_frames: list[pd.DataFrame] = []
    km_break_total = 0
    reloc_frames: list[pd.DataFrame] = []

    for reg_name, tags in regime_sets:
        pq_sql = ", ".join(f"'{parquet_map[t]}'" for t in tags)
        max_yr = 2024 if "2024_s3" in tags else 2023

        # Count pre-2022 km->miles unit breaks dropped for audit transparency
        km_cnt = con.execute(f"""
            WITH dedup AS (
                SELECT
                    vehicle_id,
                    test_date,
                    MAX(test_mileage) AS test_mileage,
                    ANY_VALUE(fuel_type) AS fuel_type,
                    ANY_VALUE(first_use_date) AS first_use_date
                FROM read_parquet([{pq_sql}])
                WHERE fuel_type IN ('DI', 'PE')
                GROUP BY vehicle_id, test_date
            ),
            seq AS (
                SELECT
                    test_mileage,
                    LEAD(test_mileage) OVER (PARTITION BY vehicle_id ORDER BY test_date) AS next_mileage,
                    DATEDIFF('day', test_date, LEAD(test_date) OVER (PARTITION BY vehicle_id ORDER BY test_date)) AS delta_days
                FROM dedup
                WHERE DATEDIFF('day', first_use_date, test_date) >= 1461
            )
            SELECT COUNT(*)
            FROM seq
            WHERE delta_days BETWEEN 180 AND 640
              AND test_mileage > 0 AND next_mileage > 0
              AND (CAST(next_mileage AS DOUBLE) / CAST(test_mileage AS DOUBLE)) BETWEEN {KM_TO_MILES_RATIO_LO} AND {KM_TO_MILES_RATIO_HI}
        """).fetchone()[0]
        km_break_total += int(km_cnt)

        # VKT cell table (midpoint dating, age>=4, DI vs PE, 180..640d, km->miles break removed)
        vkt_df_reg = con.execute(f"""
            WITH dedup AS (
                SELECT
                    vehicle_id,
                    test_date,
                    MAX(test_mileage) AS test_mileage,
                    ANY_VALUE(test_class_id) AS test_class_id,
                    ANY_VALUE(postcode_area) AS postcode_area,
                    ANY_VALUE(fuel_type) AS fuel_type,
                    ANY_VALUE(first_use_date) AS first_use_date,
                    ANY_VALUE(first_use_year) AS first_use_year
                FROM read_parquet([{pq_sql}])
                WHERE fuel_type IN ('DI', 'PE')
                GROUP BY vehicle_id, test_date
            ),
            seq AS (
                SELECT
                    vehicle_id,
                    test_date,
                    test_mileage,
                    test_class_id,
                    postcode_area,
                    fuel_type,
                    first_use_date,
                    first_use_year,
                    LEAD(test_date) OVER (PARTITION BY vehicle_id ORDER BY test_date) AS next_date,
                    LEAD(test_mileage) OVER (PARTITION BY vehicle_id ORDER BY test_date) AS next_mileage
                FROM dedup
            ),
            clean AS (
                SELECT
                    postcode_area,
                    test_class_id,
                    CASE
                        WHEN fuel_type = 'DI' AND first_use_year <= 2014 THEN 'diesel_pre_euro6'
                        WHEN fuel_type = 'DI' AND first_use_year BETWEEN 2016 AND 2019 THEN 'diesel_euro6_compliant'
                        WHEN fuel_type = 'PE' AND first_use_year BETWEEN 2006 AND 2014 THEN 'petrol_compliant_old'
                        WHEN fuel_type = 'PE' AND first_use_year <= 2004 THEN 'petrol_pre_euro4'
                        ELSE 'other'
                    END AS cohort_bin,
                    (test_date + CAST(DATEDIFF('day', test_date, next_date) / 2 AS INTEGER)) AS mid_date,
                    ((next_mileage - test_mileage) * 365.25 / DATEDIFF('day', test_date, next_date)) AS annual_vkt_miles
                FROM seq
                WHERE next_date IS NOT NULL
                  AND DATEDIFF('day', first_use_date, test_date) >= 1461
                  AND DATEDIFF('day', test_date, next_date) BETWEEN 180 AND 640
                  AND next_mileage > test_mileage
                  AND NOT ((CAST(next_mileage AS DOUBLE) / CAST(test_mileage AS DOUBLE)) BETWEEN {KM_TO_MILES_RATIO_LO} AND {KM_TO_MILES_RATIO_HI})
                  AND NOT ((CAST(next_mileage AS DOUBLE) / CAST(test_mileage AS DOUBLE)) BETWEEN {MILES_TO_KM_RATIO_LO} AND {MILES_TO_KM_RATIO_HI})
            )
            SELECT
                postcode_area,
                CAST(EXTRACT(YEAR FROM mid_date) AS VARCHAR) || 'H' || CASE WHEN EXTRACT(MONTH FROM mid_date) <= 6 THEN '1' ELSE '2' END AS half_year,
                test_class_id,
                cohort_bin,
                COUNT(*) AS n_obs,
                AVG(LN(annual_vkt_miles)) AS mean_ln_vkt,
                AVG(annual_vkt_miles) AS mean_vkt_miles
            FROM clean
            WHERE cohort_bin != 'other'
              AND annual_vkt_miles BETWEEN 100.0 AND 100000.0
            GROUP BY postcode_area, half_year, test_class_id, cohort_bin
        """).df()
        vkt_df_reg["regime"] = reg_name
        vkt_cell_frames.append(vkt_df_reg)

        # 18-month local & GB survival cells (restricted to test dates with >= 550 days of follow-up!)
        surv_cutoff_date = f"{max_yr - 1}-06-30"
        surv_df_reg = con.execute(f"""
            WITH dedup AS (
                SELECT
                    vehicle_id,
                    test_date,
                    ANY_VALUE(test_class_id) AS test_class_id,
                    ANY_VALUE(postcode_area) AS postcode_area,
                    ANY_VALUE(fuel_type) AS fuel_type,
                    ANY_VALUE(first_use_date) AS first_use_date,
                    ANY_VALUE(first_use_year) AS first_use_year
                FROM read_parquet([{pq_sql}])
                WHERE fuel_type IN ('DI', 'PE')
                GROUP BY vehicle_id, test_date
            ),
            seq AS (
                SELECT
                    vehicle_id,
                    test_date,
                    test_class_id,
                    postcode_area,
                    {pc_case_sql} AS zone_group,
                    fuel_type,
                    first_use_date,
                    first_use_year,
                    LEAD(test_date) OVER (PARTITION BY vehicle_id ORDER BY test_date) AS next_date,
                    LEAD(postcode_area) OVER (PARTITION BY vehicle_id ORDER BY test_date) AS next_pc
                FROM dedup
            ),
            flagged AS (
                SELECT
                    postcode_area,
                    test_class_id,
                    CAST(EXTRACT(YEAR FROM test_date) AS VARCHAR) || 'H' || CASE WHEN EXTRACT(MONTH FROM test_date) <= 6 THEN '1' ELSE '2' END AS half_year,
                    CASE
                        WHEN fuel_type = 'DI' AND first_use_year <= 2014 THEN 'diesel_pre_euro6'
                        WHEN fuel_type = 'DI' AND first_use_year BETWEEN 2016 AND 2019 THEN 'diesel_euro6_compliant'
                        WHEN fuel_type = 'PE' AND first_use_year BETWEEN 2006 AND 2014 THEN 'petrol_compliant_old'
                        ELSE 'other'
                    END AS cohort_bin,
                    CASE WHEN next_date IS NOT NULL AND DATEDIFF('day', test_date, next_date) BETWEEN 180 AND 550 THEN 1.0 ELSE 0.0 END AS surv_gb_18m,
                    CASE WHEN next_date IS NOT NULL AND DATEDIFF('day', test_date, next_date) BETWEEN 180 AND 550 AND next_pc = postcode_area THEN 1.0 ELSE 0.0 END AS surv_local_18m,
                    CASE WHEN next_date IS NOT NULL AND DATEDIFF('day', test_date, next_date) BETWEEN 180 AND 550 AND next_pc != postcode_area THEN 1.0 ELSE 0.0 END AS reloc_out_18m
                FROM seq
                WHERE DATEDIFF('day', first_use_date, test_date) >= 1461
                  AND test_date <= DATE '{surv_cutoff_date}'
                  AND (next_date IS NULL OR DATEDIFF('day', test_date, next_date) >= 180)
            )
            SELECT
                postcode_area,
                half_year,
                test_class_id,
                cohort_bin,
                COUNT(*) AS n_obs,
                AVG(surv_gb_18m) AS mean_surv_gb_18m,
                AVG(surv_local_18m) AS mean_surv_local_18m,
                AVG(reloc_out_18m) AS mean_reloc_out_18m
            FROM flagged
            WHERE cohort_bin != 'other'
            GROUP BY postcode_area, half_year, test_class_id, cohort_bin
        """).df()
        surv_df_reg["regime"] = reg_name
        surv_cell_frames.append(surv_df_reg)

        # Stage 3: Origin -> Destination Longitudinal Relocation SUTVA Matrix (Class 4 cars)
        dest_case_sql = _postcode_case_sql("next_pc")
        reloc_windows = [
            ("pre_w1_2017_2018_to_2019_2020", 2017, 2018),
            ("w2_2020_2021_to_2022_2023", 2020, 2021),
        ]
        if max_yr >= 2024:
            reloc_windows.append(("w3_2022_to_2023_2024", 2022, 2022))

        for w_lbl, y0, y1 in reloc_windows:
            if reg_name == "regime_b_2023s3_2024s3":
                continue
            r_df = con.execute(f"""
                WITH base_yr AS (
                    SELECT
                        vehicle_id,
                        MAX(test_date) AS base_date,
                        ARG_MAX(postcode_area, test_date) AS origin_pc,
                        ANY_VALUE(fuel_type) AS fuel_type,
                        ANY_VALUE(first_use_year) AS first_use_year
                    FROM read_parquet([{pq_sql}])
                    WHERE test_class_id = 4
                      AND fuel_type IN ('DI', 'PE')
                      AND EXTRACT(YEAR FROM test_date) BETWEEN {y0} AND {y1}
                      AND ((fuel_type = 'DI' AND first_use_year <= 2014) OR (fuel_type = 'PE' AND first_use_year BETWEEN 2006 AND 2014))
                    GROUP BY vehicle_id
                ),
                followup AS (
                    SELECT
                        b.vehicle_id,
                        {pc_case_sql.replace('postcode_area', 'b.origin_pc')} AS origin_group,
                        CASE WHEN b.fuel_type = 'DI' THEN 'diesel_pre_euro6' ELSE 'petrol_compliant_old' END AS cohort_bin,
                        ARG_MAX(f.postcode_area, f.test_date) AS next_pc
                    FROM base_yr b
                    LEFT JOIN read_parquet([{pq_sql}]) f
                      ON b.vehicle_id = f.vehicle_id
                     AND DATEDIFF('day', b.base_date, f.test_date) BETWEEN 300 AND 730
                    GROUP BY b.vehicle_id, origin_group, cohort_bin
                )
                SELECT
                    origin_group,
                    cohort_bin,
                    CASE
                        WHEN next_pc IS NULL THEN 'scrapped_or_exited_gb'
                        WHEN {dest_case_sql} = origin_group THEN 'stayed_origin'
                        ELSE {dest_case_sql}
                    END AS dest_status,
                    COUNT(*) AS n_vehicles
                FROM followup
                WHERE origin_group IN ('london_inner', 'london_outer', 'uk_caz_car_targeting', 'uk_caz_commercial', 'gb_purified_control')
                GROUP BY origin_group, cohort_bin, dest_status
            """).df()
            r_df["transition_window"] = w_lbl
            r_df["regime"] = reg_name
            reloc_frames.append(r_df)

    # Stage 2B: Fixed-vintage (first_use_year <= 2012, age >= 4 in EVERY year 2016..2024) annual/half-year counts
    # + Hybrid MOT(Pre-Euro-6 Diesel <= 2014) counts for denominator pairing with VEH0105!
    print("[mot] Extracting fixed-vintage (<=2012) & Pre-Euro-6 (<=2014) distinct vehicle counts...", flush=True)
    fv_counts_df = con.execute(f"""
        SELECT
            postcode_area,
            CAST(EXTRACT(YEAR FROM test_date) AS INTEGER) AS test_year,
            CAST(EXTRACT(YEAR FROM test_date) AS VARCHAR) || 'H' || CASE WHEN EXTRACT(MONTH FROM test_date) <= 6 THEN '1' ELSE '2' END AS half_year,
            test_class_id,
            CASE
                WHEN fuel_type = 'DI' AND first_use_year <= 2012 THEN 'fixed_vintage_diesel_le2012'
                WHEN fuel_type = 'PE' AND first_use_year BETWEEN 2006 AND 2012 THEN 'fixed_vintage_petrol_2006_2012'
                WHEN fuel_type = 'DI' AND first_use_year BETWEEN 2013 AND 2014 THEN 'diesel_2013_2014'
                ELSE 'other'
            END AS vintage_bin,
            COUNT(DISTINCT vehicle_id) AS n_distinct_vehicles
        FROM read_parquet([{all_annual_sql}])
        WHERE fuel_type IN ('DI', 'PE')
          AND DATEDIFF('day', first_use_date, test_date) >= 1461
        GROUP BY postcode_area, test_year, half_year, test_class_id, vintage_bin
    """).df()
    con.close()

    # Combine cell frames (primary = full_2016_2024 or regime_a_2016_2023dft)
    vkt_cells = pd.concat(vkt_cell_frames, ignore_index=True)
    surv_cells = pd.concat(surv_cell_frames, ignore_index=True)
    primary_reg = regime_sets[0][0]
    vkt_prim = vkt_cells[vkt_cells["regime"] == primary_reg].copy()
    surv_prim = surv_cells[surv_cells["regime"] == primary_reg].copy()

    # Discover actual purified GB control postcode areas present in MOT
    all_pcs_obs = set(vkt_prim["postcode_area"].unique())
    purified_ctrl_pcs = {p for p in all_pcs_obs if classify_postcode_area(p) == "gb_purified_control"}
    print(f"[mot] Km->miles break pairs dropped: {km_break_total:,}; purified GB control postcode areas: {len(purified_ctrl_pcs)}.", flush=True)

    # Update Gate-0 audit CSV with km->miles count note
    gate0_df["km_to_miles_breaks_dropped"] = km_break_total
    gate0_df.to_csv(output_dir / "mot_vehicle_id_continuity_audit.csv", index=False)

    # ------------------------------------------------------------------
    # Run Saturated Cell-Weighted DDD with Webb Wild Cluster Bootstrap
    # ------------------------------------------------------------------
    ddd_rows: list[dict[str, Any]] = []
    pre_w1 = {"2016H2", "2017H1", "2017H2", "2018H1", "2018H2"}
    post_w1 = {"2019H1", "2019H2", "2020H1", "2020H2", "2021H1"}
    pre_w2 = {"2017H1", "2017H2", "2018H1", "2018H2", "2019H1", "2019H2", "2020H1", "2020H2"}
    post_w2 = {"2021H2", "2022H1", "2022H2", "2023H1"}
    pre_w3 = {"2020H1", "2020H2", "2021H1", "2021H2", "2022H1", "2022H2"}
    post_w3 = {"2023H2", "2024H1"} if primary_reg == "full_2016_2024" else {"2023H2"}
    pre_caz = {"2017H1", "2017H2", "2018H1", "2018H2", "2019H1", "2019H2", "2020H1", "2020H2"}
    post_caz = {"2022H1", "2022H2", "2023H1", "2023H2"}

    ddd_specs: list[tuple[str, str, set[str], int, set[str], set[str], str]] = [
        ("london_inner_w1", "london_inner", set(LONDON_INNER_ALL_PC), 4, pre_w1, post_w1, "targeted_cars_w1"),
        ("london_inner_w2_cars", "london_inner", set(LONDON_INNER_ALL_PC), 4, pre_w2, post_w2, "targeted_cars_w2"),
        ("london_inner_w2_lgv_class7", "london_inner", set(LONDON_INNER_ALL_PC), 7, pre_w2, post_w2, "targeted_vans_w2"),
        ("london_outer_w2_halo_cars", "london_outer", set(LONDON_OUTER_ALL_PC), 4, pre_w2, post_w2, "commuter_halo_w2_test"),
        ("london_pure_outer_w2_halo_cars", "london_pure_outer_pc", set(LONDON_PURE_OUTER_PC), 4, pre_w2, post_w2, "pure_outer_halo_w2_test"),
        ("london_outer_w2_lgv_class7", "london_outer", set(LONDON_OUTER_ALL_PC), 7, pre_w2, post_w2, "commuter_halo_vans_w2"),
        ("london_outer_w3_direct_cars", "london_outer", set(LONDON_OUTER_ALL_PC), 4, pre_w3, post_w3, "direct_w3_targeted"),
        ("london_commuter_ring_w2_cars", "london_commuter_ring", set(LONDON_COMMUTER_RING_PC), 4, pre_w2, post_w2, "ring_spillover_w2"),
        ("london_commuter_ring_w3_cars", "london_commuter_ring", set(LONDON_COMMUTER_RING_PC), 4, pre_w3, post_w3, "ring_spillover_w3"),
        ("uk_caz_car_targeting_cars", "uk_caz_car_targeting", set(UK_CAZ_CAR_TARGETING_PC), 4, pre_caz, post_caz, "targeted_caz_class_d_glasgow"),
        ("uk_caz_car_targeting_lgv_class7", "uk_caz_car_targeting", set(UK_CAZ_CAR_TARGETING_PC), 7, pre_caz, post_caz, "targeted_caz_vans"),
        ("uk_caz_commercial_placebo_cars", "uk_caz_commercial", set(UK_CAZ_COMMERCIAL_PC), 4, pre_caz, post_caz, "placebo_commercial_only_caz_cars"),
        ("uk_caz_commercial_targeted_lgv_class7", "uk_caz_commercial", set(UK_CAZ_COMMERCIAL_PC), 7, pre_caz, post_caz, "targeted_commercial_caz_vans"),
        ("uk_14_aq_donors_excl_S_sutva_w2", "uk_aq_donors_excl_S", set(UK_AQ_DONOR_PC_EXCL_S), 4, pre_w2, post_w2, "donor_sutva_test_excl_S_CV_RG_flagged"),
    ]

    for exp_id, zg, tr_pcs, vclass, pre_p, post_p, role in ddd_specs:
        for ctrl_cohort, ctrl_lbl in [
            ("petrol_compliant_old", "vs_petrol_2006_2014"),
            ("diesel_euro6_compliant", "vs_diesel_euro6_2016_2019"),
        ]:
            # 1) Annual VKT (ln miles)
            v_sub = vkt_prim[vkt_prim["test_class_id"] == vclass]
            res_vkt = estimate_cell_weighted_ddd_webb(
                v_sub, tr_pcs, purified_ctrl_pcs, "diesel_pre_euro6", ctrl_cohort,
                pre_p, post_p, outcome_col="mean_ln_vkt", n_boot=n_boot,
            )
            if res_vkt.get("ok"):
                ddd_rows.append({
                    "estimand_family": "cell_weighted_ddd_vkt",
                    "experiment": exp_id,
                    "zone_group": zg,
                    "test_class_id": vclass,
                    "outcome": "ln_annual_vkt_miles",
                    "cohort_contrast": f"diesel_pre_euro6_{ctrl_lbl}",
                    "policy_role": role,
                    "pre_window": f"{min(pre_p)}..{max(pre_p)}",
                    "post_window": f"{min(post_p)}..{max(post_p)}",
                    "estimate": res_vkt["beta_ddd"],
                    "pct_or_pp_effect": round(100.0 * (np.exp(res_vkt["beta_ddd"]) - 1.0), 3),
                    "se": res_vkt["se_cr1"],
                    "p_primary": res_vkt["p_webb_wcr"],
                    "p_cr1": res_vkt["p_cr1"],
                    "ci_low": res_vkt["ci_low_webb"],
                    "ci_high": res_vkt["ci_high_webb"],
                    "n_clusters_or_donors": res_vkt["n_clusters"],
                    "n_treated_units": res_vkt["n_treated_areas"],
                    "n_obs_total": res_vkt["n_treated_cohort_obs"] + res_vkt["n_control_cohort_obs"],
                    "notes": f"Cell-weighted saturated DDD (Webb 6-pt WCR, B={n_boot}); excl. S from donors, CV=Coventry+Leamington flagged",
                })

            # 2) 18-month local & GB survival (where post periods have >= 18m follow-up, i.e., <= 2023H1)
            post_surv = {p for p in post_p if p <= "2023H1"}
            if len(post_surv) >= 1:
                s_sub = surv_prim[surv_prim["test_class_id"] == vclass]
                for s_col, s_name in [
                    ("mean_surv_local_18m", "local_survival_18m_prob"),
                    ("mean_surv_gb_18m", "gb_survival_18m_prob"),
                ]:
                    res_s = estimate_cell_weighted_ddd_webb(
                        s_sub, tr_pcs, purified_ctrl_pcs, "diesel_pre_euro6", ctrl_cohort,
                        pre_p, post_surv, outcome_col=s_col, n_boot=n_boot,
                    )
                    if res_s.get("ok"):
                        ddd_rows.append({
                            "estimand_family": "cell_weighted_ddd_survival",
                            "experiment": exp_id,
                            "zone_group": zg,
                            "test_class_id": vclass,
                            "outcome": s_name,
                            "cohort_contrast": f"diesel_pre_euro6_{ctrl_lbl}",
                            "policy_role": role,
                            "pre_window": f"{min(pre_p)}..{max(pre_p)}",
                            "post_window": f"{min(post_surv)}..{max(post_surv)}",
                            "estimate": res_s["beta_ddd"],
                            "pct_or_pp_effect": round(100.0 * res_s["beta_ddd"], 3),  # percentage points!
                            "se": res_s["se_cr1"],
                            "p_primary": res_s["p_webb_wcr"],
                            "p_cr1": res_s["p_cr1"],
                            "ci_low": res_s["ci_low_webb"],
                            "ci_high": res_s["ci_high_webb"],
                            "n_clusters_or_donors": res_s["n_clusters"],
                            "n_treated_units": res_s["n_treated_areas"],
                            "n_obs_total": res_s["n_treated_cohort_obs"] + res_s["n_control_cohort_obs"],
                            "notes": f"18-month survival probability DDD (pp, Webb 6-pt WCR, B={n_boot})",
                        })

    # ------------------------------------------------------------------
    # Stage 2B: Fixed-Vintage (first_use_year <= 2012, age >= 4 always) Log-Count SDID
    # ------------------------------------------------------------------
    fv_c4 = fv_counts_df[fv_counts_df["test_class_id"] == 4].copy()
    half_years_all = sorted([h for h in fv_c4["half_year"].unique() if "2016H1" <= h <= "2024H2"])
    ctrl_pc_list = sorted(purified_ctrl_pcs)

    for zg, tr_pcs, pre_hy, post_hy, role in [
        ("london_inner", LONDON_INNER_ALL_PC, [h for h in half_years_all if "2016H1" <= h <= "2018H2"], [h for h in half_years_all if "2021H2" <= h <= "2023H1"], "fixed_vintage_targeted_w2"),
        ("london_outer", LONDON_OUTER_ALL_PC, [h for h in half_years_all if "2016H1" <= h <= "2018H2"], [h for h in half_years_all if "2021H2" <= h <= "2023H1"], "fixed_vintage_outer_halo_w2"),
        ("london_outer_w3", LONDON_OUTER_ALL_PC, [h for h in half_years_all if "2019H1" <= h <= "2022H1"], [h for h in half_years_all if "2023H2" <= h <= "2024H2"], "fixed_vintage_outer_w3"),
        ("london_commuter_ring", LONDON_COMMUTER_RING_PC, [h for h in half_years_all if "2016H1" <= h <= "2018H2"], [h for h in half_years_all if "2021H2" <= h <= "2024H2"], "fixed_vintage_ring_spillover"),
        ("uk_caz_car_targeting", UK_CAZ_CAR_TARGETING_PC, [h for h in half_years_all if "2016H1" <= h <= "2020H2"], [h for h in half_years_all if "2022H1" <= h <= "2024H2"], "fixed_vintage_caz_d_glasgow"),
        ("uk_caz_commercial", UK_CAZ_COMMERCIAL_PC, [h for h in half_years_all if "2016H1" <= h <= "2020H2"], [h for h in half_years_all if "2022H1" <= h <= "2024H2"], "fixed_vintage_placebo_commercial_caz"),
        ("uk_aq_donors_excl_S", UK_AQ_DONOR_PC_EXCL_S, [h for h in half_years_all if "2016H1" <= h <= "2018H2"], [h for h in half_years_all if "2021H2" <= h <= "2024H2"], "fixed_vintage_donor_sutva"),
    ]:
        sel_hy = pre_hy + post_hy
        if len(pre_hy) < 4 or len(post_hy) < 2:
            continue
        for vbin, vrole in [
            ("fixed_vintage_diesel_le2012", role),
            ("fixed_vintage_petrol_2006_2012", f"{role}_petrol_placebo"),
        ]:
            piv = (
                fv_c4[fv_c4["vintage_bin"] == vbin]
                .pivot_table(index="postcode_area", columns="half_year", values="n_distinct_vehicles", aggfunc="sum")
                .reindex(columns=sel_hy)
            )
            tr_pres = [p for p in tr_pcs if p in piv.index]
            if not tr_pres:
                continue
            y_tr_cnt = piv.loc[tr_pres].sum(axis=0).to_numpy(dtype=float)
            if np.any(~np.isfinite(y_tr_cnt)) or np.any(y_tr_cnt <= 0):
                continue
            co_rows = []
            for cp in ctrl_pc_list:
                if cp in piv.index:
                    v = piv.loc[cp].to_numpy(dtype=float)
                    if np.all(np.isfinite(v)) and np.all(v > 0):
                        co_rows.append(np.log(v))
            if len(co_rows) < 15:
                continue
            sd = run_sdid_inference(
                Y_co=np.vstack(co_rows),
                y_tr=np.log(y_tr_cnt),
                t_pre=len(pre_hy),
            )
            ci_lo = float(sd.ci_low_fp_perm) if (sd.perm_ci_95_achievable and np.isfinite(sd.ci_low_fp_perm)) else float(sd.ci_low_fp)
            ci_hi = float(sd.ci_high_fp_perm) if (sd.perm_ci_95_achievable and np.isfinite(sd.ci_high_fp_perm)) else float(sd.ci_high_fp)
            ddd_rows.append({
                "estimand_family": "fixed_vintage_age4plus_log_count_sdid",
                "experiment": f"mot_fv_sdid_{zg}",
                "zone_group": zg,
                "test_class_id": 4,
                "outcome": f"ln_count_{vbin}",
                "cohort_contrast": vbin,
                "policy_role": vrole,
                "pre_window": f"{pre_hy[0]}..{pre_hy[-1]}",
                "post_window": f"{post_hy[0]}..{post_hy[-1]}",
                "estimate": round(float(sd.tau_sdid), 6),
                "pct_or_pp_effect": round(100.0 * (np.exp(float(sd.tau_sdid)) - 1.0), 3),
                "se": round(float(sd.se_fp), 6),
                "p_primary": round(float(sd.p_fp_perm), 5),
                "p_cr1": round(float(sd.p_fp_t), 5),
                "ci_low": round(ci_lo, 6),
                "ci_high": round(ci_hi, 6),
                "n_clusters_or_donors": len(co_rows),
                "n_treated_units": len(tr_pres),
                "n_obs_total": int(y_tr_cnt.sum()),
                "notes": f"Fixed-vintage (first_use<=2012, age>=4 always) log-count SDID eliminating 3-yr MOT exemption bias; max_lam={sd.max_lambda_weight:.3f}",
            })

    # ------------------------------------------------------------------
    # Stage 2C: Hybrid Share N_MOT(Pre-Euro-6 Diesel <=2014) / N_VEH0105(Total Private Cars)
    # ------------------------------------------------------------------
    veh0105_p = FLEET_CACHE_DIR / "veh0105.ods"
    veh0142_p = FLEET_CACHE_DIR / "veh0142.ods"
    if veh0105_p.exists() and veh0142_p.exists():
        veh_panel, _ = parse_uk_veh_panel(veh0105_p, veh0142_p, min_q="2016 Q1", max_q="2024 Q4")
        priv_cars = veh_panel[veh_panel["series"] == "cars_all_private"].set_index("ons_code")
        # Annual Q4 stock for each year 2016..2024
        yrs_hyb = list(range(2016, 2025))
        q4_cols = [f"{y} Q4" for y in yrs_hyb if f"{y} Q4" in priv_cars.columns]
        yrs_hyb = [int(c[:4]) for c in q4_cols]

        # Pre-Euro-6 diesel <= 2014 annual distinct vehicles from MOT
        mot_pre6 = fv_c4[fv_c4["vintage_bin"].isin({"fixed_vintage_diesel_le2012", "diesel_2013_2014"})]
        mot_yr_pc = mot_pre6.groupby(["postcode_area", "test_year"])["n_distinct_vehicles"].sum().unstack(fill_value=0)

        # Spatially aligned zone pairings only: Greater London (33 E09* vs all 19 London PC areas)
        # and Great Britain national benchmark (all GB LAs vs all valid GB postcode areas).
        # Single-LAD regional CAZs (B, BS, G) and Pure-Outer-9 are intentionally excluded because
        # multi-LAD UK postcode areas spill well beyond single local authority boundaries.
        all_gb_la = [c for c in priv_cars.index if c[:3] in {"E06", "E07", "E08", "E09", "W06", "S12"}]
        london_e09 = [c for c in all_gb_la if c.startswith("E09")]
        all_valid_gb_pcs = {
            str(p)
            for p in mot_yr_pc.index
            if str(p).isalpha() and 1 <= len(str(p)) <= 2 and str(p) not in {"BT", "GY", "IM", "JE", "XX", "UN"}
        }
        hybrid_zones = [
            ("greater_london_hybrid_share", london_e09, LONDON_INNER_ALL_PC | LONDON_OUTER_ALL_PC, 2018, 2023),
            ("gb_national_benchmark_hybrid_share", all_gb_la, all_valid_gb_pcs, 2018, 2023),
        ]
        gb_shares: dict[int, float] = {}
        # Compute spatially aligned GB benchmark share (all valid GB postcode areas / all GB LAs)
        gb_num = {y: float(mot_yr_pc.loc[mot_yr_pc.index.intersection(sorted(all_valid_gb_pcs)), y].sum()) for y in yrs_hyb if y in mot_yr_pc.columns}
        gb_den = {y: float(priv_cars.loc[priv_cars.index.intersection(all_gb_la), f"{y} Q4"].sum()) for y in yrs_hyb}
        for y in yrs_hyb:
            gb_shares[y] = 100.0 * gb_num.get(y, 0.0) / max(gb_den.get(y, 1.0), 1.0)

        for hz_name, la_codes, pc_set, y_pre, y_post in hybrid_zones:
            if y_pre not in mot_yr_pc.columns or y_post not in mot_yr_pc.columns:
                continue
            la_pres = [c for c in la_codes if c in priv_cars.index]
            pc_pres = [p for p in pc_set if p in mot_yr_pc.index]
            if not la_pres or not pc_pres:
                continue
            sh_pre = 100.0 * float(mot_yr_pc.loc[pc_pres, y_pre].sum()) / max(float(priv_cars.loc[la_pres, f"{y_pre} Q4"].sum()), 1.0)
            sh_post = 100.0 * float(mot_yr_pc.loc[pc_pres, y_post].sum()) / max(float(priv_cars.loc[la_pres, f"{y_post} Q4"].sum()), 1.0)
            d_tr = sh_post - sh_pre
            d_gb = gb_shares[y_post] - gb_shares[y_pre]
            ddd_rows.append({
                "estimand_family": "hybrid_mot_veh0105_share",
                "experiment": hz_name,
                "zone_group": hz_name,
                "test_class_id": 4,
                "outcome": "hybrid_pre_euro6_diesel_share_pct",
                "cohort_contrast": "N_MOT(diesel<=2014)/N_VEH0105(total_private_cars)",
                "policy_role": "denominator_bias_free_hybrid_share",
                "pre_window": str(y_pre),
                "post_window": str(y_post),
                "estimate": round(d_tr - d_gb, 4) if hz_name != "gb_national_benchmark_hybrid_share" else round(d_tr, 4),
                "pct_or_pp_effect": round(d_tr - d_gb, 3) if hz_name != "gb_national_benchmark_hybrid_share" else round(d_tr, 3),
                "se": np.nan,
                "p_primary": np.nan,
                "p_cr1": np.nan,
                "ci_low": round(sh_pre, 3),   # Store pre share (%) transparently in ci_low/ci_high? No, put in notes!
                "ci_high": round(sh_post, 3),
                "n_clusters_or_donors": len(pc_pres),
                "n_treated_units": len(la_pres),
                "n_obs_total": int(mot_yr_pc.loc[pc_pres, y_pre].sum()),
                "notes": f"Hybrid share pre({y_pre})={sh_pre:.2f}% -> post({y_post})={sh_post:.2f}% (raw delta={d_tr:+.2f} pp vs GB={d_gb:+.2f} pp); ci_low=sh_pre_pct, ci_high=sh_post_pct",
            })

    ddd_df = pd.DataFrame(ddd_rows)
    ddd_df.to_csv(output_dir / "mot_vkt_survival_ddd.csv", index=False)

    # ------------------------------------------------------------------
    # Stage 3: Format Relocation SUTVA Matrix with Excess Diesel - Petrol Export (pp)
    # ------------------------------------------------------------------
    reloc_raw = pd.concat(reloc_frames, ignore_index=True)
    tot_by_orig = reloc_raw.groupby(["transition_window", "origin_group", "cohort_bin"])["n_vehicles"].transform("sum")
    reloc_raw["share_pct"] = 100.0 * reloc_raw["n_vehicles"] / np.maximum(tot_by_orig, 1.0)
    reloc_raw["origin_total_vehicles"] = tot_by_orig

    # Compute diesel_pre_euro6 minus petrol_compliant_old excess transition share (pp) & exact binomial SE
    di_r = reloc_raw[reloc_raw["cohort_bin"] == "diesel_pre_euro6"].copy()
    pe_r = reloc_raw[reloc_raw["cohort_bin"] == "petrol_compliant_old"][
        ["transition_window", "origin_group", "dest_status", "n_vehicles", "origin_total_vehicles", "share_pct"]
    ].rename(columns={
        "n_vehicles": "petrol_n_vehicles",
        "origin_total_vehicles": "petrol_origin_total",
        "share_pct": "petrol_share_pct",
    })
    reloc_merged = di_r.merge(pe_r, on=["transition_window", "origin_group", "dest_status"], how="outer")
    reloc_merged["cohort_bin"] = "diesel_pre_euro6_vs_petrol_2006_2014"
    reloc_merged["n_vehicles"] = reloc_merged["n_vehicles"].fillna(0).astype(int)
    reloc_merged["petrol_n_vehicles"] = reloc_merged["petrol_n_vehicles"].fillna(0).astype(int)
    reloc_merged["share_pct"] = reloc_merged["share_pct"].fillna(0.0)
    reloc_merged["petrol_share_pct"] = reloc_merged["petrol_share_pct"].fillna(0.0)
    reloc_merged["excess_diesel_minus_petrol_pp"] = reloc_merged["share_pct"] - reloc_merged["petrol_share_pct"]

    p1 = reloc_merged["share_pct"] / 100.0
    p0 = reloc_merged["petrol_share_pct"] / 100.0
    n1 = reloc_merged["origin_total_vehicles"].fillna(1.0).clip(lower=1.0)
    n0 = reloc_merged["petrol_origin_total"].fillna(1.0).clip(lower=1.0)
    se_pp = 100.0 * np.sqrt(np.maximum(p1 * (1.0 - p1) / n1 + p0 * (1.0 - p0) / n0, 0.0))
    reloc_merged["se_excess_pp"] = np.round(se_pp, 4)
    z_stat = reloc_merged["excess_diesel_minus_petrol_pp"] / np.maximum(se_pp, 1e-9)
    reloc_merged["p_excess"] = np.round(2.0 * (1.0 - stats.norm.cdf(np.abs(z_stat))), 5)
    reloc_merged["share_pct"] = np.round(reloc_merged["share_pct"], 4)
    reloc_merged["petrol_share_pct"] = np.round(reloc_merged["petrol_share_pct"], 4)
    reloc_merged["excess_diesel_minus_petrol_pp"] = np.round(reloc_merged["excess_diesel_minus_petrol_pp"], 4)

    reloc_merged = reloc_merged.sort_values(["transition_window", "origin_group", "dest_status"]).reset_index(drop=True)
    reloc_merged.to_csv(output_dir / "mot_relocation_sutva_matrix.csv", index=False)

    print(
        f"[mot] Saved mot_vehicle_id_continuity_audit.csv ({len(gate0_df)} rows), "
        f"mot_vkt_survival_ddd.csv ({len(ddd_df)} rows), "
        f"mot_relocation_sutva_matrix.csv ({len(reloc_merged)} rows)."
    )
    return gate0_df, ddd_df, reloc_merged


def main() -> None:
    parser = argparse.ArgumentParser(description="Component 2: DVSA Open MOT 2016–2024 Pipeline")
    parser.add_argument("--mot-dir", type=Path, default=DEFAULT_MOT_RAW_DIR)
    parser.add_argument("--parquet-dir", type=Path, default=DEFAULT_MOT_PARQUET_DIR)
    parser.add_argument("--tmp-dir", type=Path, default=DEFAULT_MOT_TMP_DIR)
    parser.add_argument("--memory-limit", type=str, default="12GB")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--n-boot", type=int, default=999)
    args = parser.parse_args()

    run_mot_vkt_pipeline(
        mot_raw_dir=args.mot_dir,
        parquet_dir=args.parquet_dir,
        tmp_dir=args.tmp_dir,
        memory_limit=args.memory_limit,
        threads=args.threads,
        n_boot=args.n_boot,
    )


if __name__ == "__main__":
    main()
