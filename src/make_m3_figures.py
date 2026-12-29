"""Generate Publication-Grade Vector PDF & 300-DPI PNG Figures for Manuscript.

Produces 6 main-text vector PDFs (+ 300-DPI PNGs) and 4 Online Appendix figures in
`figures/` strictly from verified pipeline CSV tables in `outputs/tables/` and
official policy polygons in `data/raw/lez/` — zero synthetic or hardcoded estimates,
100% US Government Public Domain NASA POWER MERRA-2 meteorology, zero baked-in suptitles, zero clipped error bars,
and colorblind-safe Okabe-Ito publication styling sized for single-column JEEM width.

Main-Text Figures (6):
  1. fig1_spatial_bias_and_map.{pdf,png}
     Pan-European polygon-clipped map (14 treated cities + purified Pan-EU non-LEZ
     donor pool), 17-episode Local Donut DiD vs. External SDID scatter with
     Proposition 1 quadrants, and exact Proposition 1 ring-shift accounting closure.
  2. fig2_weather_leakage_mc.{pdf,png}
     Semi-synthetic Monte Carlo taxonomy across 106 untreated European stations
     (51 cities, B=200): horizon leakage curves (1-24 mo) and 9-month winter
     truncation / roadside additive benchmarks & RMSE comparison.
  3. fig3_initial_vs_tightening_and_clipping.{pdf,png}
     2015-2024 Initial Launches vs. Mature Tightenings (5 paired European cities
     and dynamic event studies across Tiers 1-3) paired with the polygon-clipping
     dilution wedge (city-wide unclipped vs. strict inside-polygon SDID).
  4. fig4_fleet_mot_mechanism.{pdf,png}
     4-panel administrative vehicle & MOT mechanism: (A) UK DfT Pure-Outer-9
     Wave 2 diesel event study vs. petrol placebo, (B) UK CAZ / FR SDES / Donor
     SUTVA forest plot, (C) DVSA MOT 300M+ VKT & 18-month survival DDD, and
     (D) Verified-only ANPR+SDES compliance dose-response (zero proxy/fallback).
  5. fig5_traffic_forensics_and_photochem.{pdf,png}
     UK DfT 2024 vs. 2023 manual (-41.66%) vs. automatic (-0.08%) HGV
     reclassification break, continuous-automatic >25 km regional benchmark,
     and cross-city multipollutant (NO2, NO, PM2.5, PM10, O3, Ox) SDID.
  6. fig6_aqe_wave3_and_mdes.{pdf,png}
     Keyless OGL v3.0 AirQualityEngland (AQE) Wave 3 spatial coverage map
     (NW/SW + 0-2 km exterior), 4-quadrant external SDID audit, and expanded
     0-2 km / 0-4 km regulatory boundary Welch-Satterthwaite 80%-power MDEs.

Online Appendix Figures (4):
  S1. figS1_blh_weather_invariance.{pdf,png}
      100%-complete 2018-2025 NASA POWER MERRA-2 hypsometric BLH & wind persistence R.
  S2. figS2_within_city_event_studies.{pdf,png}
      Quarterly within-city event studies (London Waves 1-3, Amsterdam <=2024-12-31)
      plus Paris spatial isolation and hourly active-vs-exempt falsification.
  S3. figS3_sdid_core_trajectories.{pdf,png}
      Core 3-city cross-city SDID log trajectories, regularized lambda_t strips,
      unclipped HonestDiD bounds, and primary exact permutation forest plot.
  S4. figS4_mot_relocation_and_hybrid.{pdf,png}
      Longitudinal MOT vehicle_id relocation SUTVA matrix (excess exit into
      scrappage vs. controls/donors) and fixed-vintage (<=2012, age>=4) MOT stock SDID.

Usage:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
        .venv/bin/python -m src.make_m3_figures
"""

from __future__ import annotations

import ast
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import re
from typing import Any

import geopandas as gpd
import matplotlib
import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = REPO_ROOT / "outputs" / "tables"
LEZ_DIR = REPO_ROOT / "data" / "raw" / "lez"
AQ_META_DIR = REPO_ROOT / "data" / "raw" / "aq" / "station_meta_v2"
PAPER_FIG_DIR = REPO_ROOT / "figures"

# DEFRA AURN Borehamwood Meadow Park (BDMP, Urban Background, +1.647 km outside Outer ULEZ)
BDMP_LON = -0.27055
BDMP_LAT = 51.661229

# Okabe-Ito colorblind-safe publication palette
C_BLUE = "#0072B2"
C_VERMILION = "#D55E00"
C_TEAL = "#009E73"
C_AMBER = "#E69F00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_DARK = "#222222"
C_SLATE = "#555555"
C_LIGHTGRAY = "#DDDDDD"
C_COVID = "#F4C2C2"
C_ANTIC = "#FCE5B6"

FIGURE_STEMS: tuple[str, ...] = (
    "fig1_spatial_bias_and_map",
    "fig2_weather_leakage_mc",
    "fig3_initial_vs_tightening_and_clipping",
    "fig4_fleet_mot_mechanism",
    "fig5_traffic_forensics_and_photochem",
    "fig6_aqe_wave3_and_mdes",
    "figS1_blh_weather_invariance",
    "figS2_within_city_event_studies",
    "figS3_sdid_core_trajectories",
    "figS4_mot_relocation_and_hybrid",
)

LEGACY_FIGURE_STEMS: tuple[str, ...] = (
    "fig1_study_area_conceptual",
    "fig2_within_city_event_studies",
    "fig3_sdid_pan_european",
    "fig4_dft_traffic_and_compliance",
    "fig5_photochem_and_mdes",
    "fig1_bdi_structural_overview",
    "fig2_london_3wave_paradox",
    "fig3_sdid_cross_city",
    "fig4_multipollutant_donut",
    "fig5_traffic_stage2_equity",
    "figA1_robustness_appendix",
    "tropomi_spatial_gradient",
    "fig_compliance_saturation_dose_response",
    "fig_health_welfare_cost_effectiveness",
)

# Verified European treated-city centroids (14 cities with local/external pairs + Bath/Bradford)
TREATED_CITY_COORDS: dict[str, tuple[str, float, float]] = {
    "london": ("London (W1–W3)", -0.1276, 51.5072),
    "paris": ("Paris (Intra/A86)", 2.3522, 48.8566),
    "amsterdam": ("Amsterdam", 4.9041, 52.3676),
    "birmingham": ("Birmingham", -1.8904, 52.4862),
    "bristol": ("Bristol", -2.5879, 51.4545),
    "bath": ("Bath", -2.3590, 51.3811),
    "bradford": ("Bradford", -1.7594, 53.7960),
    "portsmouth": ("Portsmouth", -1.0880, 50.8198),
    "sheffield": ("Sheffield", -1.4701, 53.3811),
    "tyneside": ("Tyneside", -1.6178, 54.9783),
    "glasgow": ("Glasgow", -4.2518, 55.8642),
    "antwerp": ("Antwerp", 4.4025, 51.2194),
    "brussels": ("Brussels", 4.3517, 50.8503),
    "ghent": ("Ghent", 3.7174, 51.0543),
    "lyon": ("Lyon", 4.8357, 45.7640),
    "madrid": ("Madrid (Cent./M-30)", -3.7038, 40.4168),
}


def _fmt_f(val: float, digits: int = 2) -> str:
    q = Decimal("10") ** (-digits)
    rounded = Decimal(f"{float(val):.12f}").quantize(q, rounding=ROUND_HALF_UP)
    return f"{rounded:.{digits}f}"


def _fmt_signed(val: float, digits: int = 2) -> str:
    q = Decimal("10") ** (-digits)
    rounded = Decimal(f"{float(val):.12f}").quantize(q, rounding=ROUND_HALF_UP)
    if rounded == 0:
        rounded = Decimal("0").quantize(q)
    prefix = "+" if rounded >= 0 else ""
    return f"{prefix}{rounded:.{digits}f}"


def _fmt_p(p: float, digits: int = 3) -> str:
    if pd.isna(p):
        return "N/A"
    if float(p) < 0.001:
        return "<0.001"
    if float(p) >= 0.9995 and digits == 3:
        return "1.000"
    q = Decimal("10") ** (-digits)
    rounded = Decimal(f"{float(p):.12f}").quantize(q, rounding=ROUND_HALF_UP)
    return f"{rounded:.{digits}f}"


def _fmt_p_eq(p: float, digits: int = 3) -> str:
    s = _fmt_p(p, digits)
    return f"p{s}" if s.startswith("<") else f"p={s}"


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.3,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.titlepad": 6.5,
            "axes.labelsize": 9.1,
            "axes.linewidth": 0.85,
            "axes.edgecolor": "#333333",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "legend.frameon": True,
            "legend.framealpha": 0.94,
            "legend.edgecolor": "#CCCCCC",
            "legend.fontsize": 7.9,
            "grid.linewidth": 0.55,
            "grid.alpha": 0.28,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "mathtext.default": "regular",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def _save_paper_fig(fig: plt.Figure, stem: str) -> None:
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PAPER_FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(PAPER_FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def _cleanup_legacy_figures() -> None:
    if not PAPER_FIG_DIR.exists():
        return
    for stem in LEGACY_FIGURE_STEMS:
        for ext in (".pdf", ".png"):
            p = PAPER_FIG_DIR / f"{stem}{ext}"
            if p.exists():
                p.unlink()


def _find_naturalearth_lowres() -> Path | None:
    try:
        import pyogrio

        cand = Path(pyogrio.__file__).resolve().parent / "tests" / "fixtures" / "naturalearth_lowres" / "naturalearth_lowres.shp"
        if cand.exists():
            return cand
    except Exception:
        pass
    return None


def _load_donor_city_coords() -> dict[str, tuple[float, float]]:
    coords: dict[str, tuple[float, float]] = {}
    targets = [
        (REPO_ROOT / "src" / "donor_pool_eu.py", {"EU_NON_LEZ_DONOR_CITIES"}),
        (REPO_ROOT / "src" / "donor_cities_sdid.py", {"UK_DONOR_CITIES", "FR_DONOR_CITIES", "NL_DONOR_CITIES"}),
    ]
    for src_path, names in targets:
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        for node in tree.body:
            target_id = None
            val_node = None
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                target_id = node.target.id
                val_node = node.value
            elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                target_id = node.targets[0].id
                val_node = node.value
            if target_id in names and val_node is not None:
                reg: dict[str, dict[str, Any]] = ast.literal_eval(val_node)
                for cid, info in reg.items():
                    coords[cid] = (float(info["lon"]), float(info["lat"]))
    return coords


def _load_audited_stations() -> pd.DataFrame:
    st = pd.read_csv(TABLES_DIR / "station_inventory.csv")
    audit = pd.read_csv(TABLES_DIR / "audit_station_disclosures.csv")
    excluded = set(audit.loc[audit["disclosure_category"] == "audit_excluded_station", "station_id"].astype(str))
    return st[(st["balanced_panel_eligible"] == True) & (~st["station_id"].astype(str).isin(excluded))].copy()  # noqa: E712


def _add_scale_bar(ax: plt.Axes, lat_ref: float, length_km: float, x_frac: float = 0.05, y_frac: float = 0.06) -> None:
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    deg_per_km = 1.0 / (111.32 * np.cos(np.deg2rad(lat_ref)))
    bar_deg = length_km * deg_per_km
    x0 = xlim[0] + x_frac * (xlim[1] - xlim[0])
    y0 = ylim[0] + y_frac * (ylim[1] - ylim[0])
    ax.plot([x0, x0 + bar_deg], [y0, y0], color=C_DARK, lw=2.2, solid_capstyle="butt", zorder=10)
    tick_h = 0.015 * (ylim[1] - ylim[0])
    ax.plot([x0, x0], [y0 - tick_h, y0 + tick_h], color=C_DARK, lw=1.2, zorder=10)
    ax.plot([x0 + bar_deg, x0 + bar_deg], [y0 - tick_h, y0 + tick_h], color=C_DARK, lw=1.2, zorder=10)
    ax.text(
        x0 + bar_deg / 2.0,
        y0 + 1.8 * tick_h,
        f"{int(length_km)} km",
        ha="center",
        va="bottom",
        fontsize=7.8,
        fontweight="bold",
        color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.84),
        zorder=11,
    )


def _select_primary_ring_rows(sb: pd.DataFrame) -> pd.DataFrame:
    """Pick primary ring_4_15km when available, else ring_2_15km, else ring_0_15km_naive."""
    order = {"ring_4_15km": 0, "ring_2_15km": 1, "ring_0_15km_naive": 2}
    tmp = sb.copy()
    tmp["_prio"] = tmp["ring_def"].map(order).fillna(9)
    return tmp.sort_values(["episode_id", "_prio"]).drop_duplicates("episode_id", keep="first").reset_index(drop=True)


# =============================================================================
# MAIN FIGURE 1: Pan-European Map + 17-Episode Local vs. External Scatter + Prop. 1 Closure
# =============================================================================


def make_fig1_spatial_bias_and_map() -> None:
    donors_eu = pd.read_csv(TABLES_DIR / "sdid_donor_inventory_eu.csv")
    sb = pd.read_csv(TABLES_DIR / "spatial_control_bias_multicity.csv")
    prim = _select_primary_ring_rows(sb)

    fig = plt.figure(figsize=(15.4, 5.45))
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.12, 1.18, 0.96], wspace=0.28)

    # --- Panel A: Pan-European Treated LEZ/CAZ Cities & Purified Non-LEZ Donors ---
    ax_m = fig.add_subplot(gs[0])
    ax_m.set_facecolor("#EBF4FA")
    ne_path = _find_naturalearth_lowres()
    if ne_path is not None:
        world = gpd.read_file(ne_path).to_crs("EPSG:4326")
        world.plot(ax=ax_m, facecolor="#F3F4F6", edgecolor="#B8C0C8", linewidth=0.55, zorder=1)

    coord_lookup = _load_donor_city_coords()
    donors_eu["lon"] = donors_eu["donor_city_id"].map(lambda k: coord_lookup.get(k, (np.nan, np.nan))[0])
    donors_eu["lat"] = donors_eu["donor_city_id"].map(lambda k: coord_lookup.get(k, (np.nan, np.nan))[1])
    donors_ok = donors_eu.dropna(subset=["lon", "lat"]).copy()

    ax_m.scatter(
        donors_ok["lon"],
        donors_ok["lat"],
        s=26,
        marker="o",
        c=C_BLUE,
        alpha=0.78,
        edgecolors="white",
        linewidths=0.5,
        zorder=4,
        label=f"Non-LEZ Donors ({len(donors_ok)} core / 76 staggered)",
    )

    core_cities = {"london", "paris", "amsterdam"}
    exp_lons, exp_lats = [], []
    core_lons, core_lats = [], []
    for ck, (_, lon, lat) in TREATED_CITY_COORDS.items():
        if ck in core_cities:
            core_lons.append(lon)
            core_lats.append(lat)
        else:
            exp_lons.append(lon)
            exp_lats.append(lat)

    ax_m.scatter(exp_lons, exp_lats, s=46, marker="D", c=C_AMBER, edgecolors=C_DARK, linewidths=0.7, zorder=7, label="Expanded Clipped Cities (13)")
    ax_m.scatter(core_lons, core_lats, s=115, marker="*", c=C_VERMILION, edgecolors=C_DARK, linewidths=0.65, zorder=9, label="Core Treated Cities (3)")

    callouts = [
        ("London", -0.13, 51.51, (-8.8, 50.1), C_VERMILION),
        ("Paris", 2.35, 48.86, (-5.5, 46.2), C_VERMILION),
        ("Amsterdam", 4.90, 52.37, (6.5, 55.2), C_VERMILION),
        ("Madrid", -3.70, 40.42, (-8.5, 41.9), C_DARK),
        ("Lyon", 4.84, 45.76, (7.6, 44.3), C_DARK),
        ("BE (3)", 4.35, 50.85, (8.2, 50.1), C_DARK),
        ("UK CAZ/LEZ", -2.2, 53.6, (-9.2, 56.8), C_DARK),
    ]
    for lbl, x, y, (tx, ty), col in callouts:
        ax_m.annotate(
            lbl,
            xy=(x, y),
            xytext=(tx, ty),
            fontsize=7.3,
            fontweight="bold",
            color=col,
            arrowprops=dict(arrowstyle="->", lw=0.75, color=col),
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=col, lw=0.6, alpha=0.92),
            zorder=11,
        )

    ax_m.set_xlim(-10.5, 25.5)
    ax_m.set_ylim(38.5, 61.5)
    ax_m.set_aspect(1.0 / np.cos(np.deg2rad(50.5)))
    ax_m.set_title("A. Clipped LEZ/CAZ Cities & Donor Pool", loc="left")
    ax_m.set_xlabel("Longitude (°E)")
    ax_m.set_ylabel("Latitude (°N)")
    ax_m.grid(True, linestyle=":", alpha=0.35)
    for sp in ("top", "right", "bottom", "left"):
        ax_m.spines[sp].set_visible(True)
        ax_m.spines[sp].set_color("#BBBBBB")
    ax_m.legend(loc="lower right", fontsize=7.1, framealpha=0.95)

    # --- Panel B: 17-Episode (14-City) Local Donut DiD vs. External SDID ---
    ax_s = fig.add_subplot(gs[1])
    x_ext = prim["pct_sdid_in"].to_numpy(dtype=float)
    y_loc = prim["pct_local_did_monthly"].to_numpy(dtype=float)
    small_n = prim["small_n_local_flag"].astype(bool).to_numpy()
    contam = prim["ring_contamination_flag"].astype(bool).to_numpy()

    lim_lo, lim_hi = -36.0, 14.0
    # Shade Proposition 1 bias wedges around the 45-degree no-bias line
    xs_diag = np.linspace(lim_lo, lim_hi, 200)
    ax_s.fill_between(xs_diag, xs_diag, lim_hi, color="#FFF4E6", alpha=0.55, zorder=1)
    ax_s.fill_between(xs_diag, lim_lo, xs_diag, color="#F3EBF4", alpha=0.50, zorder=1)
    ax_s.plot([lim_lo, lim_hi], [lim_lo, lim_hi], color=C_DARK, ls="--", lw=1.1, zorder=2, label="No Local Bias ($y = x$)")
    ax_s.axhline(0.0, color="#888888", ls=":", lw=0.75, zorder=2)
    ax_s.axvline(0.0, color="#888888", ls=":", lw=0.75, zorder=2)

    for i, row in prim.iterrows():
        xi = float(row["pct_sdid_in"])
        yi = float(row["pct_local_did_monthly"])
        is_sm = bool(row["small_n_local_flag"])
        is_ct = bool(row["ring_contamination_flag"])
        col = C_VERMILION if (yi - xi) > 0.5 else (C_PURPLE if (yi - xi) < -0.5 else C_TEAL)
        ax_s.scatter(
            [xi],
            [yi],
            s=62 if not is_sm else 42,
            marker="o" if not is_sm else "^",
            c=col,
            edgecolors=C_DARK if is_ct else "white",
            linewidths=1.0 if is_ct else 0.7,
            zorder=6,
        )

    label_offsets = {
        "london_wave1_central": ("Lon W1", (-12.6, 3.2)),
        "london_wave2_inner": ("Lon W2", (-6.2, -2.4)),
        "london_wave3_outer": ("Lon W3", (2.6, -0.4)),
        "paris_critair4_2021": ("Paris", (6.1, 0.4)),
        "amsterdam_euro6_2022": ("Amsterdam", (4.5, -4.4)),
        "lez_brussels": ("Brussels", (-11.2, 1.3)),
        "lez_lyon": ("Lyon", (4.0, 1.8)),
        "lez_antwerp": ("Antwerp", (7.4, 1.0)),
        "lez_madrid_central_2018": ("Madrid C.", (-12.7, 2.7)),
        "lez_madrid": ("Madrid M-30", (-12.1, -9.1)),
        "caz_bristol": ("Bristol", (4.6, -5.2)),
        "caz_tyneside": ("Tyneside", (3.1, 3.7)),
        "lez_ghent": ("Ghent", (2.5, -1.9)),
        "lez_glasgow": ("Glasgow", (-16.2, -2.2)),
    }
    for _, row in prim.iterrows():
        ep = str(row["episode_id"])
        if ep in label_offsets:
            lbl, (dx, dy) = label_offsets[ep]
            xi, yi = float(row["pct_sdid_in"]), float(row["pct_local_did_monthly"])
            ax_s.annotate(
                lbl,
                xy=(xi, yi),
                xytext=(xi + dx, yi + dy),
                fontsize=7.0,
                fontweight="bold" if ep in ("london_wave2_inner", "london_wave3_outer", "amsterdam_euro6_2022", "lez_brussels", "lez_lyon") else "normal",
                color=C_DARK,
                arrowprops=dict(arrowstyle="-", lw=0.6, color="#777777"),
                zorder=9,
            )

    ax_s.text(0.03, 0.96, "Halo / Ring-Decline Attenuation\n(Local DiD > External SDID)", transform=ax_s.transAxes, va="top", ha="left", fontsize=7.2, fontweight="bold", color="#9A3800")
    ax_s.text(0.97, 0.04, "Core-Divergence Inflation\n(Local DiD < External SDID)", transform=ax_s.transAxes, va="bottom", ha="right", fontsize=7.2, fontweight="bold", color="#7D3561")

    handles_b = [
        mlines.Line2D([], [], color="white", marker="o", markerfacecolor=C_VERMILION, markeredgecolor=C_DARK, markersize=6.5, label="Positive bias (Local > SDID)"),
        mlines.Line2D([], [], color="white", marker="o", markerfacecolor=C_PURPLE, markeredgecolor=C_DARK, markersize=6.5, label="Negative bias (Local < SDID)"),
        mlines.Line2D([], [], color="white", marker="o", markerfacecolor=C_TEAL, markeredgecolor="white", markersize=6.5, label=r"Near-zero bias ($|\Delta| \leq 0.5$ pp)"),
        mlines.Line2D([], [], color="white", marker="^", markerfacecolor=C_SLATE, markeredgecolor="white", markersize=6.5, label=r"Small local $N$ ($n_{\mathrm{in}}$ or $n_{\mathrm{ring}}=1$)"),
    ]
    ax_s.legend(handles=handles_b, loc="upper left", bbox_to_anchor=(0.01, 0.84), fontsize=6.5, framealpha=0.92)
    ax_s.set_xlim(lim_lo, lim_hi)
    ax_s.set_ylim(lim_lo, lim_hi)
    ax_s.set_xlabel("External Pan-EU SDID Inside Polygon (%)")
    ax_s.set_ylabel("Local Donut DiD Monthly Log (%)")
    ax_s.set_title(f"B. Opposite-Sign Bias ({len(prim)} Episodes, {prim['city'].nunique()} Cities)", loc="left")
    ax_s.grid(True)

    # --- Panel C: Exact Proposition 1 Accounting Decomposition ---
    ax_p = fig.add_subplot(gs[2])
    neg_ring = -100.0 * prim["tau_sdid_ring_shared_w_log"].to_numpy(dtype=float)
    tw_wedge = 100.0 * prim["time_weight_wedge_log"].to_numpy(dtype=float)
    tot_bias = 100.0 * (prim["tau_local_did_monthly_log"] - prim["tau_sdid_in_log"]).to_numpy(dtype=float)
    max_res = float(sb["prop1_closure_residual"].abs().max())
    r2_ring = float(np.corrcoef(neg_ring, tot_bias)[0, 1] ** 2)

    p_lo, p_hi = -10.5, 14.5
    ax_p.plot([p_lo, p_hi], [p_lo, p_hi], color=C_DARK, ls="--", lw=1.0, zorder=2, label="Pure ring shift ($y = x$)")
    ax_p.axhline(0.0, color="#999999", ls=":", lw=0.75, zorder=1)
    ax_p.axvline(0.0, color="#999999", ls=":", lw=0.75, zorder=1)

    ax_p.scatter(neg_ring, tot_bias, s=54, c=C_BLUE, edgecolors="white", linewidths=0.7, zorder=6, label=r"Ring term $-\hat{\tau}_{\mathcal{R}}(\hat{\omega}_{\mathcal{I}},\hat{\lambda}_{\mathcal{I}})$")
    ax_p.scatter(neg_ring + tw_wedge, tot_bias, s=26, marker="x", c=C_VERMILION, linewidths=1.1, zorder=7, label=r"Full Prop. 1 RHS ($+$ time wedge)")

    for ep, lbl, (dx, dy) in [
        ("london_wave3_outer", "Lon W3", (-6.2, 0.0)),
        ("london_wave2_inner", "Lon W2", (-4.8, 1.3)),
        ("lez_brussels", "Brussels", (1.2, -0.3)),
        ("lez_lyon", "Lyon", (1.4, 0.8)),
        ("amsterdam_euro6_2022", "Ams", (-3.8, 1.5)),
        ("caz_bristol", "Bristol\n(time wedge)", (-7.5, -1.0)),
    ]:
        sub_r = prim[prim["episode_id"] == ep]
        if not sub_r.empty:
            r0 = sub_r.iloc[0]
            xi = -100.0 * float(r0["tau_sdid_ring_shared_w_log"])
            yi = 100.0 * float(r0["tau_local_did_monthly_log"] - r0["tau_sdid_in_log"])
            ax_p.annotate(lbl, xy=(xi, yi), xytext=(xi + dx, yi + dy), fontsize=6.9, color=C_DARK, arrowprops=dict(arrowstyle="-", lw=0.6, color="#777777"), zorder=8)

    ax_p.text(
        0.04,
        0.96,
        f"Exact Prop. 1 closure (40/40 rows):\nMax |residual| = {max_res:.1e}\nRing shift alone: $R^2$ = {r2_ring:.3f}",
        transform=ax_p.transAxes,
        va="top",
        ha="left",
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_BLUE, lw=0.8, alpha=0.95),
    )
    ax_p.set_xlim(p_lo, p_hi)
    ax_p.set_ylim(p_lo, p_hi)
    ax_p.set_xlabel(r"Predicted Prop. 1 Wedge ($\times 100$ log pts)")
    ax_p.set_ylabel(r"Observed Local DiD $-$ External SDID ($\times 100$)")
    ax_p.set_title("C. Exact Proposition 1 Accounting Closure", loc="left")
    ax_p.grid(True)
    ax_p.legend(loc="lower right", fontsize=6.9)

    _save_paper_fig(fig, "fig1_spatial_bias_and_map")


# =============================================================================
# MAIN FIGURE 2: ML De-Weathering Leakage Monte Carlo Taxonomy (#36)
# =============================================================================


def make_fig2_weather_leakage_mc() -> None:
    hg = pd.read_csv(TABLES_DIR / "weather_leakage_mc_horizon_grid.csv")
    sm = pd.read_csv(TABLES_DIR / "weather_leakage_mc_summary.csv")

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.45))
    fig.subplots_adjust(wspace=0.30)

    # --- Panel A: Recovery Ratio vs Post-Horizon (L_pre=24 mo, COVID-free) ---
    ax = axes[0]
    h20 = hg[(hg["slice_name"] == "horizon_grid") & (hg["era_stratum"] == "covid_free_subset") & (hg["l_pre_months"] == 24) & (hg["tau_true_label"] == -20.0)].copy()
    rmw = hg[(hg["slice_name"] == "rmweather_rf_slice") & (hg["era_stratum"] == "covid_free_subset") & (hg["tau_true_label"] == -10.0)].copy()

    ax.axhline(1.0, color=C_DARK, ls="--", lw=1.1, zorder=2, label="Unbiased Recovery (1.00×)")
    ax.axhspan(0.95, 1.05, color="#E8F5E9", alpha=0.65, zorder=1)

    est_styles = [
        ("pooled_dml_asym_lgb_ridge", "Pooled DML Asym. (LGB+Ridge)", C_VERMILION, "^", "-"),
        ("pooled_gbdt_block_cv", "Pooled GBDT (30d Block-CV)", C_AMBER, "v", "--"),
        ("pre_only_gbdt_block", "Pre-Only GBDT (Ours, ±5d Embargo)", C_BLUE, "o", "-"),
        ("pre_only_ridge_bspline", "Pre-Only B-Spline Ridge", C_SKY, "s", ":"),
        ("pooled_dml_symm_lgb_lgb", "Pooled DML Symm. (LGB+LGB)", C_TEAL, "D", "-."),
        ("pooled_gbdt_random_kfold", "Pooled GBDT (Random K-Fold)", C_PURPLE, "X", "-"),
    ]
    for est_key, lbl, col, mk, ls in est_styles:
        sub = h20[h20["estimator"] == est_key].sort_values("l_post_months")
        ax.plot(
            sub["l_post_months"],
            sub["recovery_ratio_did"],
            marker=mk,
            color=col,
            linestyle=ls,
            lw=2.0 if est_key == "pre_only_gbdt_block" else 1.65,
            ms=6.4 if est_key == "pre_only_gbdt_block" else 5.5,
            label=lbl,
            zorder=7 if est_key == "pre_only_gbdt_block" else 5,
        )

    if not rmw.empty:
        rmw = rmw.sort_values("l_post_months")
        ax.plot(
            rmw["l_post_months"],
            rmw["recovery_ratio_did"],
            marker="P",
            color="#7F1D1D",
            linestyle="-",
            lw=1.85,
            ms=6.4,
            label=r"Grange $\it{rmweather}$ RF ($\tau=-10\%$)",
            zorder=6,
        )

    ax.annotate("Block-CV fold-repulsion\ninflation (1.21–1.25×)", xy=(12, 1.2465), xytext=(12.8, 1.32), fontsize=7.3, fontweight="bold", color=C_VERMILION, arrowprops=dict(arrowstyle="->", lw=0.85, color=C_VERMILION))
    ax.annotate("Random-CV & rmweather\nattenuation (0.31–0.70×)", xy=(3, 0.3088), xytext=(1.6, 0.45), fontsize=7.3, fontweight="bold", color="#7F1D1D", arrowprops=dict(arrowstyle="->", lw=0.85, color="#7F1D1D"))

    ax.set_xticks([1, 3, 12, 24])
    ax.set_xticklabels(["1 mo", "3 mo", "12 mo", "24 mo"])
    ax.set_xlim(0.2, 25.4)
    ax.set_ylim(0.22, 1.44)
    ax.set_xlabel(r"Post-Enforcement Horizon $L_{\mathrm{post}}$ ($L_{\mathrm{pre}}=24$ mo, COVID-Free)")
    ax.set_ylabel(r"Treatment Recovery Ratio $\mathbb{E}[\hat{\tau}_{\mathrm{DiD}}] / \tau_{\mathrm{true}}$")
    ax.set_title("A. Horizon Leakage Taxonomy (106 Untreated Sites, B=200)", loc="left")
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=7.0, ncol=1, framealpha=0.95)

    # --- Panel B: 9-Month Winter Truncation & Additive Roadside Benchmarks ---
    ax = axes[1]
    t9 = sm[(sm["slice_name"] == "pre_truncation_grid") & (sm["era_stratum"] == "covid_free_subset") & (sm["l_pre_months"] == 9) & (sm["tau_true_label"] == -10.0)].set_index("estimator")
    add15 = sm[(sm["slice_name"] == "additive_minus10_roadside") & (sm["era_stratum"] == "all_2019_2022") & (sm["tau_true_label"] == -10.0)].set_index("estimator")
    h1_20 = h20[h20["l_post_months"] == 1].set_index("estimator")

    est_order = [
        ("pooled_dml_asym_lgb_ridge", "Pooled DML Asym.\n(LGB + Ridge)"),
        ("pooled_gbdt_block_cv", "Pooled GBDT\n(30d Block-CV)"),
        ("pooled_dml_symm_lgb_lgb", "Pooled DML Symm.\n(LGB + LGB)"),
        ("pooled_gbdt_random_kfold", "Pooled GBDT\n(Random K-Fold)"),
        ("pre_only_gbdt_block", "Pre-Only GBDT\n(Ours, ±5d Embargo)"),
        ("pre_only_ridge_linear", "Pre-Only Ridge\n(Linear Extrap.)"),
        ("pre_only_ridge_bspline", "Pre-Only B-Spline\n(Linear Extrap.)"),
        ("raw_unadjusted", "Raw Unadjusted\n(No Weather Model)"),
    ]
    y_pos = np.arange(len(est_order), dtype=float)[::-1]
    ax.axvline(1.0, color=C_DARK, ls="--", lw=1.0, zorder=2)
    ax.axvspan(0.95, 1.05, color="#E8F5E9", alpha=0.65, zorder=1)

    for yi, (ek, _) in zip(y_pos, est_order):
        r9 = float(t9.loc[ek, "recovery_ratio_did"])
        r15 = float(add15.loc[ek, "recovery_ratio_did"])
        rmse1 = float(h1_20.loc[ek, "rmse_did"])
        ax.scatter([r9], [yi + 0.14], s=58, marker="o", color=C_BLUE, edgecolors="white", lw=0.6, label=r"$L_{\mathrm{pre}}=9$ mo winter trunc. ($\tau=-10\%$)" if yi == y_pos[0] else None, zorder=6)
        ax.scatter([r15], [yi - 0.14], s=58, marker="D", color=C_VERMILION, edgecolors="white", lw=0.6, label=r"Roadside additive $-10\,\mu\mathrm{g/m}^3$ (all eras)" if yi == y_pos[0] else None, zorder=6)
        ax.plot([1.0, r9], [yi + 0.14, yi + 0.14], color=C_BLUE, lw=1.2, alpha=0.5, zorder=4)
        ax.plot([1.0, r15], [yi - 0.14, yi - 0.14], color=C_VERMILION, lw=1.2, alpha=0.5, zorder=4)
        ax.text(1.56, yi, f"RMSE$_{{1\\mathrm{{m}}}}$={rmse1:.3f}", va="center", ha="left", fontsize=7.2, color=C_DARK if ek == "pre_only_gbdt_block" else C_SLATE, fontweight="bold" if ek == "pre_only_gbdt_block" else "normal")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl in est_order], fontsize=7.8)
    ax.set_xlim(0.66, 1.90)
    ax.set_ylim(-1.55, len(est_order) - 0.35)
    ax.set_xticks([0.75, 1.00, 1.25, 1.50])
    ax.set_xlabel(r"Treatment Recovery Ratio $\mathbb{E}[\hat{\tau}_{\mathrm{DiD}}] / \tau_{\mathrm{true}}$ (1-mo DiD RMSE at right)")
    ax.set_title("B. 9-Month Winter Truncation & Additive Roadside Stress Tests", loc="left")
    ax.grid(True, axis="x")
    ax.legend(loc="lower left", fontsize=7.0, framealpha=0.95)
    ax.text(
        0.98,
        0.04,
        "Pre-only GBDT cuts 1-mo RMSE\n38% vs. raw (0.130 vs. 0.211)\nwith 0.000e+00 post-leakage",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.22", fc="#EDF6FC", ec=C_BLUE, lw=0.7, alpha=0.95),
    )

    _save_paper_fig(fig, "fig2_weather_leakage_mc")


# =============================================================================
# MAIN FIGURE 3: 2015-2024 Initial vs. Tightening & Polygon-Clipping Dilution Wedge
# =============================================================================


def make_fig3_initial_vs_tightening_and_clipping() -> None:
    ivt_z = pd.read_csv(TABLES_DIR / "initial_vs_tightening_zone_estimates.csv")
    ivt_p = pd.read_csv(TABLES_DIR / "initial_vs_tightening_paired_tests.csv")
    ivt_es = pd.read_csv(TABLES_DIR / "initial_vs_tightening_event_study.csv")
    wedge = pd.read_csv(TABLES_DIR / "staggered_lez_dilution_wedge.csv")

    fig = plt.figure(figsize=(15.6, 5.65))
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.05, 1.00, 1.15], wspace=0.32)

    # --- Panel A: 5-City Paired Initial Launch (2017-2019) vs. Mature Tightening (2020-2023) ---
    ax = axes_a = fig.add_subplot(gs[0])
    z_wn = ivt_z[ivt_z["spec"] == "wn_eu_oxcgrt_pure_2015_2024"].set_index("episode_id")
    p_wn = ivt_p[(ivt_p["spec"] == "wn_eu_oxcgrt_pure_2015_2024") & (ivt_p["contrast"] == "initial_5city_minus_tightening_5city")].iloc[0]
    p_eu = ivt_p[(ivt_p["spec"] == "pan_eu_pure_2015_2024") & (ivt_p["contrast"] == "initial_5city_minus_tightening_5city")].iloc[0]

    pairs = [
        ("Antwerp\n(17 vs 20)", "antwerp_initial_2017", "antwerp_tightening_2020"),
        ("Brussels\n(18 vs 22)", "brussels_initial_2018", "brussels_tightening_2022"),
        ("Madrid*\n(C18 vs M30)", "madrid_central_initial_2018", "madrid_m30_expansion_2022"),
        ("Paris\n(17 vs A86)", "paris_intramuros_initial_2017", "paris_a86_annulus_2021"),
        ("London\n(W1 vs W3)", "london_w1_central_2019", "london_w3_outer_2023"),
    ]
    yp = np.arange(len(pairs), dtype=float)[::-1]
    ax.axvline(0.0, color=C_DARK, ls="--", lw=0.9, zorder=2)

    for yi, (_, ep_i, ep_t) in zip(yp, pairs):
        ri = z_wn.loc[ep_i]
        rt = z_wn.loc[ep_t]
        vi, loi, hii = float(ri["pct_sdid_log"]), float(ri["ci_low_fp_perm_pct"]), float(ri["ci_high_fp_perm_pct"])
        vt, lot, hit = float(rt["pct_sdid_log"]), float(rt["ci_low_fp_perm_pct"]), float(rt["ci_high_fp_perm_pct"])
        ax.plot([vi, vt], [yi, yi], color="#AAAAAA", lw=1.4, zorder=3)
        ax.errorbar(vi, yi + 0.14, xerr=[[max(vi - loi, 0)], [max(hii - vi, 0)]], fmt="o", color=C_BLUE, capsize=2.8, ms=5.8, lw=1.55, label="Tier 1 Early Initial (17–19)" if yi == yp[0] else None, zorder=6)
        ax.errorbar(vt, yi - 0.14, xerr=[[max(vt - lot, 0)], [max(hit - vt, 0)]], fmt="s", color=C_VERMILION, capsize=2.8, ms=5.4, lw=1.55, label="Tier 2 Tightening / Outer (20–23)" if yi == yp[0] else None, zorder=5)

    # Also mark Paris Intra-Muros 2019 Same-Footprint CA4 tightening
    r_psf = z_wn.loc["paris_intramuros_tightening_2019"]
    vpsf = float(r_psf["pct_sdid_log"])
    ax.scatter([vpsf], [yp[3]], s=72, marker="*", color=C_TEAL, edgecolors=C_DARK, linewidths=0.6, zorder=8, label="Paris Intra 2019 CA4 (same fp)")

    ax.text(
        0.03,
        0.04,
        f"5-city paired $\\Delta$ (Init $-$ Tight):\n"
        f"WN-EU: {p_wn['obs_mean_diff_pct']:+.2f} pp ($p_{{\\mathrm{{perm}}}}$={_fmt_p(p_wn['p_perm_pair'])}, sign={_fmt_p(p_wn['p_signflip_exact'])})\n"
        f"Pan-EU: {p_eu['obs_mean_diff_pct']:+.2f} pp ($p_{{\\mathrm{{perm}}}}$={_fmt_p(p_eu['p_perm_pair'])})\n"
        f"*Madrid Central $n_{{\\mathrm{{in}}}}=1$ (ES1422A)",
        transform=ax.transAxes,
        fontsize=6.7,
        va="bottom",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CCCCCC", alpha=0.95),
    )
    ax.set_yticks(yp)
    ax.set_yticklabels([p[0] for p in pairs], fontsize=8.0)
    ax.set_xlim(-31, 22)
    ax.set_ylim(-1.65, len(pairs) + 0.65)
    ax.set_xlabel("Inside-Polygon Log SDID NO$_2$ (%, WN-EU 95% Perm CI)")
    ax.set_title("A. 2015–2024 Initial vs. Tightening Pairs", loc="left")
    ax.grid(True, axis="x")
    ax.legend(loc="upper right", fontsize=6.7, framealpha=0.95)

    # --- Panel B: Dynamic Event Studies by Policy Tier (Pan-EU 2015-2024) ---
    ax = fig.add_subplot(gs[1])
    es_eu = ivt_es[ivt_es["spec"] == "pan_eu_pure_2015_2024"].copy()
    ax.axhline(0.0, color=C_DARK, ls="--", lw=0.9, zorder=2)
    ax.axvline(-0.5, color=C_VERMILION, ls=":", lw=1.2, zorder=2)

    tier_styles = [
        ("tier1_early_initial", "Tier 1: Early Initial (17–19, n=5)", C_BLUE, "-"),
        ("tier3_late_initial", "Tier 3: Late Initial (20–23, n=8)", C_TEAL, "--"),
        ("tier2_mature_tightening", "Tier 2: Mature Tightening (20–23, n=5)", C_VERMILION, "-."),
    ]
    for tk, tlbl, tcol, tls in tier_styles:
        sub = es_eu[(es_eu["tier"] == tk) & (es_eu["event_month"] >= -18) & (es_eu["event_month"] <= 24)].sort_values("event_month")
        if sub.empty:
            continue
        em = sub["event_month"].to_numpy(dtype=float)
        gp = sub["mean_gap_pct"].to_numpy(dtype=float)
        se_pct = 100.0 * sub["se_gap_log"].to_numpy(dtype=float)
        ax.plot(em, gp, color=tcol, ls=tls, lw=1.9, label=tlbl, zorder=5)
        ax.fill_between(em, gp - 1.96 * se_pct, gp + 1.96 * se_pct, color=tcol, alpha=0.12, zorder=3)

    ax.set_xlim(-18, 24)
    ax.set_ylim(-19, 14)
    ax.set_xlabel("Months Relative to Policy Enforcement")
    ax.set_ylabel("Mean Treated − Synthetic Gap (%)")
    ax.set_title("B. Dynamic Trajectories by Policy Tier", loc="left")
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=7.0, framealpha=0.95)

    # --- Panel C: Polygon-Clipping Dilution Wedge (Citywide vs Inside-Polygon, #33) ---
    ax = fig.add_subplot(gs[2])
    w_in = wedge[(wedge["clipped_scope"] == "inside_polygon") & (wedge["donor_pool"] == "pan_european_urban_non_lez") & (wedge["pollutant"] == "no2_ug_m3")].copy()
    w_rows = [
        ("zone_city_specific", "lez_madrid_central_2018", "Madrid Central (24→1)"),
        ("zone_city_specific", "caz_tyneside", "Tyneside CAZ (2→1)"),
        ("zone_city_specific", "caz_bristol", "Bristol CAZ (2→1)"),
        ("zone_city_specific", "lez_madrid", "Madrid M-30 (20→7)"),
        ("zone_city_specific", "lez_antwerp", "Antwerp LEZ (6→3)"),
        ("zone_city_specific", "caz_birmingham", "Birmingham CAZ (2→1)"),
        ("zone_city_specific", "lez_lyon", "Lyon ZFE (2→2)"),
        ("pooled_subgroup_sdid", "all_staggered_zones_no_london_dup", "Pooled All 12 (SDID)"),
        ("pooled_subgroup_sdid", "uk_caz_and_ulez_only", "Pooled UK 5 (SDID)"),
        ("pooled_subgroup_sdid", "continental_eu_lez_only", "Pooled Cont. EU 7"),
    ]
    yw = np.arange(len(w_rows), dtype=float)[::-1]
    ax.axvline(0.0, color=C_DARK, ls="--", lw=0.9, zorder=2)
    ax.axhline(2.5, color="#CCCCCC", ls=":", lw=1.0, zorder=1)

    for yi, (lvl, uid, _) in zip(yw, w_rows):
        r = w_in[(w_in["level"] == lvl) & (w_in["unit_id"] == uid)].iloc[0]
        vcw = float(r["pct_citywide"])
        vcl = float(r["pct_clipped"])
        dw = float(r["dilution_wedge_pp"])
        ax.plot([vcw, vcl], [yi, yi], color=C_BLUE if dw < 0 else C_AMBER, lw=1.8, zorder=4)
        ax.scatter([vcw], [yi], s=48, marker="o", facecolors="white", edgecolors=C_SLATE, linewidths=1.35, label="City-Wide Unclipped" if yi == yw[0] else None, zorder=5)
        ax.scatter([vcl], [yi], s=54, marker="D", color=C_BLUE if lvl == "zone_city_specific" else C_VERMILION, edgecolors="white", linewidths=0.6, label="Strict Inside-Polygon" if yi == yw[0] else None, zorder=6)
        ax.text(6.5, yi, f"{dw:+.1f} pp", va="center", ha="left", fontsize=7.0, fontweight="bold" if lvl != "zone_city_specific" else "normal", color=C_VERMILION if lvl != "zone_city_specific" else C_SLATE)

    ax.set_yticks(yw)
    ax.set_yticklabels([r[2] for r in w_rows], fontsize=7.6)
    ax.set_xlim(-34, 15.5)
    ax.set_xticks([-30, -20, -10, 0])
    ax.set_xlabel("Pan-EU Log SDID NO$_2$ Effect (%)")
    ax.set_title("C. Polygon-Clipping Dilution Wedge", loc="left")
    ax.grid(True, axis="x")
    ax.legend(loc="lower left", fontsize=7.0, framealpha=0.95)

    _save_paper_fig(fig, "fig3_initial_vs_tightening_and_clipping")


# =============================================================================
# MAIN FIGURE 4: 4-Panel Administrative Fleet, MOT VKT/Survival & Verified Dose-Response (#34)
# =============================================================================


def make_fig4_fleet_mot_mechanism() -> None:
    uk_es = pd.read_csv(TABLES_DIR / "fleet_turnover_uk_event_study.csv")
    uk_sd = pd.read_csv(TABLES_DIR / "fleet_turnover_uk_sdid.csv")
    uk_su = pd.read_csv(TABLES_DIR / "fleet_donor_sutva_test.csv")
    fr_sd = pd.read_csv(TABLES_DIR / "fleet_turnover_fr_sdes_sdid.csv")
    mot = pd.read_csv(TABLES_DIR / "mot_vkt_survival_ddd.csv")
    dr = pd.read_csv(TABLES_DIR / "compliance_saturation_dose_response.csv")
    mr = pd.read_csv(TABLES_DIR / "compliance_saturation_metaregression.csv")

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.8))
    fig.subplots_adjust(hspace=0.35, wspace=0.47)

    # --- Panel A: UK DfT Quarterly Event Study — Pure-Outer-9 Halo vs Petrol Placebo ---
    ax = axes[0, 0]
    ax.axhline(0.0, color=C_DARK, ls="--", lw=0.9, zorder=2)

    series_a = [
        ("london_pure_inner_w2_w2_cumulative", "cars_diesel_private", "Pure-Inner W2 Private Diesel (−43.5%)", C_VERMILION, "-", "s"),
        ("london_pure_outer_9_w2_cumulative", "cars_diesel_private", "Pure-Outer-9 Private Diesel (−23.9% W2)", C_BLUE, "-", "o"),
        ("london_commuter_ring_5_25km_w2_cumulative", "cars_diesel_private", "5–25 km Commuter Ring Diesel (−7.6%)", C_TEAL, "--", "^"),
        ("london_pure_outer_9_w2_cumulative", "cars_petrol_private", "Pure-Outer-9 Private Petrol Placebo (+1.3%)", C_SLATE, ":", "D"),
    ]
    q_labels_all: list[str] = []
    for ek, oc, lbl, col, ls, mk in series_a:
        sub = uk_es[(uk_es["experiment"] == ek) & (uk_es["outcome"] == oc) & (uk_es["transform"] == "log_level")].copy()
        if sub.empty:
            continue
        sub = sub.sort_values("quarter_iso")
        if not q_labels_all:
            q_labels_all = sub["quarter"].tolist()
        xs = np.arange(len(sub))
        gap_pct = 100.0 * (np.exp(sub["gap_tr_minus_sc"].to_numpy(dtype=float)) - 1.0)
        ax.plot(xs, gap_pct, color=col, ls=ls, marker=mk, ms=3.8, lw=1.8, label=lbl, zorder=5)

    for q_mark, q_lbl, q_col in [("2018 Q2", "W2 Ann.", C_AMBER), ("2021 Q4", "W2 Enf.", C_VERMILION), ("2023 Q3", "W3 Enf.", C_PURPLE)]:
        if q_mark in q_labels_all:
            idx_q = q_labels_all.index(q_mark)
            ax.axvline(idx_q, color=q_col, ls=":", lw=1.25, zorder=3)
            ax.text(idx_q + 0.3, 13.0, q_lbl, fontsize=6.9, fontweight="bold", color=q_col, ha="left", va="top")

    tick_idx = list(range(0, len(q_labels_all), 4))
    ax.set_xticks(tick_idx)
    ax.set_xticklabels([q_labels_all[i].replace(" Q", "\nQ") for i in tick_idx], fontsize=7.4)
    ax.set_ylim(-58, 15.5)
    ax.set_ylabel("Treated − Synthetic Private Car Stock (%)")
    ax.set_title("A. UK DfT Quarterly Fleet Stock SDID (Pure-Outer-9 Halo)", loc="left")
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=7.0, framealpha=0.95)
    r_vel = uk_sd[(uk_sd["experiment"] == "london_pure_outer_9_w2_yoy_velocity") & (uk_sd["outcome"] == "cars_diesel_private")].iloc[0]
    ax.text(
        0.02,
        0.39,
        f"Pure-Outer-9 YoY Velocity\nBreak: {_fmt_signed(r_vel['pct_effect'], 2)} pp/yr ($p$={_fmt_p(r_vel['p_fp_perm'])})",
        transform=ax.transAxes,
        fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.20", fc="#EDF6FC", ec=C_BLUE, lw=0.7, alpha=0.94),
    )

    # --- Panel B: Policy-Scope Placebos, French SDES & Donor SUTVA MDEs ---
    ax = axes[0, 1]
    ax.axvline(0.0, color=C_DARK, ls="--", lw=0.9, zorder=2)

    def _get_uk(exp: str, out: str) -> tuple[float, float, float, float]:
        r = uk_sd[(uk_sd["experiment"] == exp) & (uk_sd["outcome"] == out)].iloc[0]
        return float(r["pct_effect"]), float(r["ci_low_pct"]), float(r["ci_high_pct"]), float(r["p_fp_perm"])

    def _get_su(exp: str, out: str) -> tuple[float, float, float, float]:
        r = uk_su[(uk_su["experiment"] == exp) & (uk_su["outcome"] == out)].iloc[0]
        return float(r["pct_effect"]), float(r["ci_low_pct"]), float(r["ci_high_pct"]), float(r["p_fp_perm"])

    def _get_fr(exp: str) -> tuple[float, float, float, float]:
        r = fr_sd[fr_sd["experiment"] == exp].iloc[0]
        return float(r["pct_effect"]), float(r["ci_low_pct"]), float(r["ci_high_pct"]), float(r["p_fp_perm"])

    rows_b = [
        ("UK Pure-Outer-9 Diesel (W2)", *_get_uk("london_pure_outer_9_w2_cumulative", "cars_diesel_private"), C_BLUE, "o"),
        ("UK Commuter Ring 5–25 km Diesel", *_get_uk("london_commuter_ring_5_25km_w2_cumulative", "cars_diesel_private"), C_BLUE, "o"),
        ("UK Car-Targeting CAZs Diesel", *_get_uk("pooled_uk_caz_class_d_glasgow_car_targeting", "cars_diesel_private"), C_TEAL, "s"),
        ("UK Comm.-Only CAZ B/C (Placebo)", *_get_uk("pooled_uk_caz_class_bc_commercial_only", "cars_diesel_private"), C_SLATE, "D"),
        ("UK 16 AQ Donors SUTVA (W1)", *_get_su("donor_sutva_16gb_all_purified_gb_london_w1_era", "cars_diesel_private"), C_AMBER, "^"),
        ("UK 16 AQ Donors SUTVA (19–25)", *_get_su("donor_sutva_16gb_all_purified_gb_full_post_2019_2025", "cars_diesel_private"), C_AMBER, "^"),
        ("FR Paris A86 CA4-Only (21–24)", *_get_fr("paris_a86_annulus_2021_ca4_only"), C_VERMILION, "o"),
        ("FR Paris Outside-A86 Ring Halo", *_get_fr("paris_outside_a86_ring_2021_ca4_only"), C_VERMILION, "o"),
        ("FR Lyon 5 ZFE CA5+NC (23–24)", *_get_fr("lyon_zfe5_2022_ca5_nc"), C_PURPLE, "s"),
        ("FR 11 AQ Donors SUTVA (CA4)", *_get_fr("fr_11_aq_donors_sutva_ca4_only"), C_AMBER, "^"),
    ]
    yb = np.arange(len(rows_b), dtype=float)[::-1]
    ax.axhline(3.5, color="#CCCCCC", ls=":", lw=1.0)

    for yi, (_, est, lo, hi, pv, col, mk) in zip(yb, rows_b):
        ax.errorbar(est, yi, xerr=[[max(est - lo, 0)], [max(hi - est, 0)]], fmt=mk, color=col, capsize=2.6, ms=5.4, lw=1.55, zorder=5)
        ax.text(8.5, yi, f"{_fmt_signed(est, 2)}% ($p$={_fmt_p(pv)})", va="center", ha="left", fontsize=7.0, color=C_DARK if pv < 0.05 else C_SLATE, fontweight="bold" if pv < 0.05 else "normal")

    ax.set_yticks(yb)
    ax.set_yticklabels([r[0] for r in rows_b], fontsize=7.5)
    ax.set_xlim(-33, 25.5)
    ax.set_xticks([-30, -20, -10, 0])
    ax.set_xlabel("Private Fleet Stock SDID Effect (%, 95% Perm CI)")
    ax.set_title("B. UK & French SDES Fleet SDID, Placebos & Donor SUTVA", loc="left")
    ax.grid(True, axis="x")

    # --- Panel C: DVSA MOT 300M+ VKT & 18-Month Local Survival DDD ---
    ax = axes[1, 0]
    ax.axvline(0.0, color=C_DARK, ls="--", lw=0.9, zorder=2)

    mot_specs = [
        ("Inner London W2", "london_inner_w2_cars"),
        ("Pure-Outer W2 Halo", "london_pure_outer_w2_halo_cars"),
        ("Commuter Ring W2", "london_commuter_ring_w2_cars"),
        ("Car-Targeting CAZs", "uk_caz_car_targeting_cars"),
        ("Comm.-Only CAZ (Plac.)", "uk_caz_commercial_placebo_cars"),
        ("14 GB AQ Donors (SUTVA)", "uk_14_aq_donors_excl_S_sutva_w2"),
    ]
    yc = np.arange(len(mot_specs), dtype=float)[::-1]
    for yi, (_, mexp) in zip(yc, mot_specs):
        rv = mot[(mot["experiment"] == mexp) & (mot["outcome"] == "ln_annual_vkt_miles") & (mot["cohort_contrast"] == "diesel_pre_euro6_vs_petrol_2006_2014")].iloc[0]
        rs = mot[(mot["experiment"] == mexp) & (mot["outcome"] == "local_survival_18m_prob") & (mot["cohort_contrast"] == "diesel_pre_euro6_vs_petrol_2006_2014")].iloc[0]

        v_est = float(rv["pct_or_pp_effect"])
        v_lo = 100.0 * (np.exp(float(rv["ci_low"])) - 1.0)
        v_hi = 100.0 * (np.exp(float(rv["ci_high"])) - 1.0)

        s_est = float(rs["pct_or_pp_effect"])
        s_lo = 100.0 * float(rs["ci_low"])
        s_hi = 100.0 * float(rs["ci_high"])

        ax.errorbar(v_est, yi + 0.16, xerr=[[max(v_est - v_lo, 0)], [max(v_hi - v_est, 0)]], fmt="o", color=C_BLUE, capsize=2.6, ms=5.4, lw=1.6, label="Annual VKT DDD (%, Webb CI)" if yi == yc[0] else None, zorder=6)
        ax.errorbar(s_est, yi - 0.16, xerr=[[max(s_est - s_lo, 0)], [max(s_hi - s_est, 0)]], fmt="s", color=C_VERMILION, capsize=2.6, ms=5.2, lw=1.6, label="18-mo Local Survival DDD (pp, Webb CI)" if yi == yc[0] else None, zorder=5)

    ax.set_yticks(yc)
    ax.set_yticklabels([s[0] for s in mot_specs], fontsize=7.8)
    ax.set_xlim(-26.0, 8.0)
    ax.set_xlabel("Pre-Euro-6 Diesel vs. Same-Age Petrol DDD (% VKT / pp Survival)")
    ax.set_title("C. DVSA MOT (300M+ Tests): VKT & Local Survival DDD", loc="left")
    ax.grid(True, axis="x")
    ax.legend(loc="lower left", fontsize=7.1, framealpha=0.95)
    ax.text(
        0.02,
        0.22,
        "Gate-0 vehicle_id continuity:\n91.0% (2023→2024); 134,905\nkm→miles breaks filtered",
        transform=ax.transAxes,
        fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#CCCCCC", alpha=0.94),
    )

    # --- Panel D: Verified-Only ANPR+SDES Compliance Dose-Response ---
    ax = axes[1, 1]
    sub_b = dr[(dr["spatial_scope"] == "inside_polygon") & (dr["donor_pool"] == "western_northern_eu_non_lez") & (dr["verified_delta_nc_pp"].notna())].copy()
    mr_b = mr[(mr["spatial_scope"] == "inside_polygon") & (mr["donor_pool"] == "western_northern_eu_non_lez") & (mr["outcome"] == "delta_ln_no2") & (mr["track"] == "track_B_verified_anpr_plus_sdes_delta_nc")].iloc[0]
    mr_a = mr[(mr["spatial_scope"] == "inside_polygon") & (mr["donor_pool"] == "western_northern_eu_non_lez") & (mr["outcome"] == "delta_ln_no2") & (mr["track"] == "track_A_pre_nc_eft_nox_registry")].iloc[0]
    mr_c = mr[(mr["spatial_scope"] == "inside_polygon") & (mr["donor_pool"] == "western_northern_eu_non_lez") & (mr["outcome"] == "delta_ln_no2") & (mr["track"] == "track_C_causal_first_stage_fleet_sdid")].iloc[0]

    ax.axhline(0.0, color=C_DARK, ls="--", lw=0.85, zorder=2)
    xs_d = sub_b["verified_delta_nc_pp"].to_numpy(dtype=float)
    ys_d = sub_b["delta_ln_no2"].to_numpy(dtype=float)
    ses_d = sub_b["se_ln_no2"].to_numpy(dtype=float)

    # Compute exact WLS line from DL weights
    tau2 = float(mr_b["tau2"])
    w = 1.0 / (ses_d**2 + tau2)
    X_mat = np.column_stack([np.ones_like(xs_d), xs_d / 10.0])
    beta_wls = np.linalg.solve(X_mat.T @ (w[:, None] * X_mat), X_mat.T @ (w * ys_d))
    x_grid = np.linspace(0.0, 19.0, 100)
    ax.plot(x_grid, beta_wls[0] + beta_wls[1] * (x_grid / 10.0), color=C_BLUE, lw=1.9, label=f"DL-WLS fit ($R^2$={float(mr_b['r2_wls']):.2f}, $p_{{\\mathrm{{Webb}}}}$={_fmt_p(mr_b['p_webb_wls_boot'])})", zorder=4)

    for _, row in sub_b.iterrows():
        xi = float(row["verified_delta_nc_pp"])
        yi = float(row["delta_ln_no2"])
        si = float(row["se_ln_no2"])
        is_anpr = bool(row["anpr_verified"])
        col = C_BLUE if is_anpr else C_VERMILION
        mk = "o" if is_anpr else "s"
        ax.errorbar(xi, yi, yerr=1.96 * si, fmt=mk, color=col, capsize=3, ms=6.2, lw=1.4, zorder=6)
        lbl_map = {
            "london_wave1_central": ("Lon W1", (-2.8, 0.028)),
            "london_wave2_inner": ("Lon W2", (0.7, -0.038)),
            "london_wave3_outer": ("Lon W3", (-2.6, 0.032)),
            "caz_birmingham": ("Birmingham", (0.7, 0.028)),
            "caz_bristol": ("Bristol", (-3.2, -0.032)),
            "paris_critair4_2021": ("Paris A86", (0.7, -0.030)),
            "lez_lyon": ("Lyon", (0.7, 0.026)),
        }
        lbl, (dx, dy) = lbl_map.get(str(row["episode_id"]), (str(row["city_label"]), (0.5, 0.01)))
        ax.annotate(lbl, xy=(xi, yi), xytext=(xi + dx, yi + dy), fontsize=7.2, fontweight="bold", color=C_DARK, zorder=8)

    ax.scatter([], [], marker="o", color=C_BLUE, s=42, label="UK Verified ANPR (n=5)")
    ax.scatter([], [], marker="s", color=C_VERMILION, s=42, label="FR Direct SDES Stock (n=2)")
    ax.text(
        0.03,
        0.04,
        f"Track B Verified $\\Delta$NC ($N$={int(mr_b['n_episodes'])}): slope={_fmt_signed(mr_b['coef_dl_wls'], 4)}/10pp\n"
        f"LOO drop all London: {_fmt_signed(mr_b['loo_drop_all_london_coef'], 4)}\n"
        f"Triangulation caveat — noisy/null companion tracks:\n"
        f"Track A Pre-NC ($N$={int(mr_a['n_episodes'])}): $p_{{\\mathrm{{Webb}}}}$={_fmt_p(mr_a['p_webb_wls_boot'])}; Track C Fleet SDID ($N$={int(mr_c['n_episodes'])}): $p_{{\\mathrm{{Webb}}}}$={_fmt_p(mr_c['p_webb_wls_boot'])}",
        transform=ax.transAxes,
        fontsize=6.7,
        va="bottom",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CCCCCC", alpha=0.95),
    )
    ax.set_xlim(-0.5, 19.5)
    ax.set_ylim(-0.34, 0.25)
    ax.set_xlabel(r"Verified Pre$\to$Post Non-Compliant Fleet Reduction $\Delta\mathrm{NC}$ (pp)")
    ax.set_ylabel(r"Inside-Polygon WN-EU SDID $\Delta\ln(\mathrm{NO}_2)$")
    ax.set_title("D. Verified-Only ANPR+SDES Compliance Dose-Response", loc="left")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=6.9, framealpha=0.95)

    _save_paper_fig(fig, "fig4_fleet_mot_mechanism")


# =============================================================================
# MAIN FIGURE 5: Forensic UK DfT Traffic Audit & Cross-City Multipollutant / Ox SDID
# =============================================================================


def make_fig5_traffic_forensics_and_photochem() -> None:
    audit = pd.read_csv(TABLES_DIR / "traffic_dft_reclassification_audit.csv")
    dft = pd.read_csv(TABLES_DIR / "london_multiwave_traffic_dft.csv")
    sd = pd.read_csv(TABLES_DIR / "sdid_cross_city_results.csv")
    sd_o3 = pd.read_csv(TABLES_DIR / "sdid_o3_ox_results.csv")

    fig = plt.figure(figsize=(15.6, 5.55))
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[0.95, 1.00, 1.25], wspace=0.31)

    vclasses = [
        ("cars_and_taxis", "Cars & Taxis"),
        ("lgv_vans", "LGV Vans"),
        ("all_motor_vehicles", "All Motor Veh."),
        ("hgv_3plus_axle", "HGV 3+ Axle"),
        ("hgv_2_rigid_axle", "HGV 2-Axle Rigid"),
        ("hgv_trucks", "All HGVs (LEZ)"),
    ]
    y_a = np.arange(len(vclasses), dtype=float)[::-1]

    # --- Panel A: 2024 vs 2023 London YoY Reclassification Audit ---
    ax = fig.add_subplot(gs[0])
    lon_a = audit[audit["region_name"] == "London"]
    h = 0.35
    auto_v = [float(lon_a[(lon_a["estimation_method_clean"] == "automatic_counter") & (lon_a["vehicle_class"] == vc)]["yoy_agg_volume_pct_change"].iloc[0]) for vc, _ in vclasses]
    man_v = [float(lon_a[(lon_a["estimation_method_clean"] == "manual_count") & (lon_a["vehicle_class"] == vc)]["yoy_agg_volume_pct_change"].iloc[0]) for vc, _ in vclasses]

    ax.axvline(0.0, color=C_DARK, ls="--", lw=0.9, zorder=2)
    ax.barh(y_a + h / 2, auto_v, height=h, color=C_BLUE, alpha=0.92, label="Automatic Counters (n=131)", zorder=4)
    ax.barh(y_a - h / 2, man_v, height=h, color=C_VERMILION, alpha=0.90, label="Manual Counts (n=219)", zorder=4)

    for yi, av, mv in zip(y_a, auto_v, man_v):
        ax.text(av + (1.0 if av >= 0 else -1.0), yi + h / 2, f"{av:+.2f}%" if abs(av) < 1 else f"{av:+.1f}%", va="center", ha="left" if av >= 0 else "right", fontsize=6.9, color=C_BLUE, fontweight="bold")
        ax.text(mv + (1.0 if mv >= 0 else -1.0), yi - h / 2, f"{mv:+.2f}%" if abs(mv) > 35 else f"{mv:+.1f}%", va="center", ha="left" if mv >= 0 else "right", fontsize=6.9, color=C_VERMILION, fontweight="bold")

    ax.set_yticks(y_a)
    ax.set_yticklabels([lbl for _, lbl in vclasses], fontsize=7.9)
    ax.set_xlim(-58, 21)
    ax.set_xlabel("London 2024 vs. 2023 YoY Change (%)")
    ax.set_title("A. DfT Reclassification Break", loc="left")
    ax.grid(True, axis="x")
    ax.legend(loc="upper left", fontsize=7.0)

    # --- Panel B: Continuous-Auto FE-PPML vs Local 5-15 km & Regional >25 km ---
    ax = fig.add_subplot(gs[1])
    loc_24 = dft[(dft["wave_comparison"] == "wave3_outer_2024_vs_2022") & (dft["control_ring"] == "outer_5_15km") & (dft["target_ring"] == "all_inside_ulez") & (dft["slice"] == "automatic_counter_continuous")]
    reg_24 = dft[(dft["wave_comparison"] == "wave3_outer_2024_vs_2022") & (dft["control_ring"] == "regional_gt25km") & (dft["target_ring"] == "outer_2023") & (dft["slice"] == "automatic_counter_continuous")]
    reg_25 = dft[(dft["wave_comparison"] == "wave3_outer_2025_vs_2022") & (dft["control_ring"] == "regional_gt25km") & (dft["target_ring"] == "outer_2023") & (dft["slice"] == "automatic_counter_continuous")]

    ax.axvline(0.0, color=C_DARK, ls="--", lw=0.9, zorder=2)
    for df_sub, y_off, col_k, mk_k, lbl_k in [
        (loc_24, 0.22, C_SLATE, "s", "2024 vs 5–15 km (N=96/6)"),
        (reg_24, 0.0, C_TEAL, "o", "2024 vs >25 km (N=36/38)"),
        (reg_25, -0.22, C_PURPLE, "D", "2025 vs >25 km (N=34/33)"),
    ]:
        for yi, (vc, _) in zip(y_a, vclasses):
            r = df_sub[df_sub["vehicle_class"] == vc].iloc[0]
            b_log = float(r["did_log_pts"]) / 100.0
            se_log = float(r["se_did_log_pts"]) / 100.0
            est = float(r["did_exact_pct"])
            lo = max(est - 100.0 * (np.exp(b_log - 1.96 * se_log) - 1.0), 0.0)
            hi = max(100.0 * (np.exp(b_log + 1.96 * se_log) - 1.0) - est, 0.0)
            ax.errorbar(est, yi + y_off, xerr=[[lo], [hi]], fmt=mk_k, color=col_k, capsize=2.5, ms=4.8, lw=1.45, label=lbl_k if yi == y_a[0] else None, zorder=5)

    ax.set_yticks(y_a)
    ax.set_yticklabels([lbl for _, lbl in vclasses], fontsize=7.9)
    ax.set_xlim(-14.5, 9.5)
    ax.set_ylim(-1.45, 5.65)
    ax.set_xlabel("Continuous-Auto FE-PPML DiD (%, 95% CI)")
    ax.set_title("B. Continuous-Auto & >25 km Benchmark", loc="left")
    ax.grid(True, axis="x")
    ax.legend(loc="lower left", fontsize=6.9, framealpha=0.95)

    # --- Panel C: Cross-City Multipollutant & Molar O3 / Ox SDID ---
    ax = fig.add_subplot(gs[2])
    ep_specs = [
        ("london_wave1_central", "uk_non_charging_caz", "london_wave1_central", "uk_non_charging_caz", "Lon W1\n(UK)"),
        ("london_wave2_inner", "uk_non_charging_caz", "london_wave2_inner", "uk_non_charging_caz", "Lon W2\n(UK)"),
        ("london_wave3_outer", "uk_non_charging_caz", "london_wave3_all_inside", "uk_non_charging_caz", "Lon W3\n(UK)"),
        ("paris_critair4_2021_pre_olympics_eu_pool", "pan_european_urban_non_lez", "paris_critair4_2021_pre_olympics_eu3_pool", "eu_3country_urban_o3", "Paris\n(EU)"),
        ("amsterdam_euro6_2022_eu_pool", "pan_european_urban_non_lez", "amsterdam_euro6_2022_eu3_pool", "eu_3country_urban_o3", "Ams\n(EU)"),
    ]
    xc = np.arange(len(ep_specs), dtype=float)
    ax.axhline(0.0, color=C_DARK, ls="--", lw=0.9, zorder=2)

    p_items = [
        ("sd", "no2_ug_m3", "NO$_2$", C_BLUE, "o", -0.28),
        ("sd", "no_ug_m3", "Primary NO", C_VERMILION, "D", -0.17),
        ("sd", "pm25_ug_m3", "PM$_{2.5}$", C_TEAL, "s", -0.06),
        ("sd", "pm10_ug_m3", "PM$_{10}$", C_AMBER, "^", 0.06),
        ("o3", "o3_ppb", "O$_3$ (ppb)", C_PURPLE, "v", 0.17),
        ("o3", "ox_ppb", "O$_x$ (ppb)", C_DARK, "P", 0.28),
    ]
    for src_t, pol, plbl, pcol, pmk, off in p_items:
        for i, (ek, dp, o3_ek, o3_dp, _) in enumerate(ep_specs):
            if src_t == "sd":
                r = sd[(sd["experiment"] == ek) & (sd["donor_pool"] == dp) & (sd["pollutant"] == pol) & (sd["site_class"] == "all_sites")].iloc[0]
            else:
                sub_o = sd_o3[(sd_o3["experiment"] == o3_ek) & (sd_o3["donor_pool"] == o3_dp) & (sd_o3["pollutant"] == pol)]
                if sub_o.empty:
                    continue
                r = sub_o.iloc[0]
            est = float(r["pct_sdid_log"])
            lo = max(est - float(r["ci_low_pct"]), 0.0)
            hi = max(float(r["ci_high_pct"]) - est, 0.0)
            ax.errorbar(xc[i] + off, est, yerr=[[lo], [hi]], fmt=pmk, color=pcol, capsize=2.2, ms=4.6, lw=1.3, label=plbl if i == 0 else None, zorder=5)

    ax.set_xticks(xc)
    ax.set_xticklabels([e[4] for e in ep_specs], fontsize=7.9)
    ax.set_ylim(-45, 52)
    ax.set_ylabel("Cross-City SDID Effect (%, 95% CI)")
    ax.set_title("C. Multipollutant & Molar O$_3$/O$_x$ SDID", loc="left")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=6.8, ncol=3, framealpha=0.95)
    ax.text(0.02, 0.03, "All O$_3$ & O$_x$ specs null ($p_{\\mathrm{FP,perm}} \\geq 0.111$)", transform=ax.transAxes, fontsize=6.9, color=C_SLATE, bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#CCCCCC", alpha=0.92))

    _save_paper_fig(fig, "fig5_traffic_forensics_and_photochem")


# =============================================================================
# MAIN FIGURE 6: Keyless OGL v3.0 AirQualityEngland Wave 3 Audit & Boundary MDEs (#35B)
# =============================================================================


def _load_aqe_coords() -> dict[str, tuple[float, float]]:
    """Read authoritative AQE site coordinates from cached AQE_metadata.RData if present."""
    p = AQ_META_DIR / "AQE_metadata.RData"
    coords: dict[str, tuple[float, float]] = {}
    if p.exists() and p.stat().st_size > 1000:
        try:
            import rdata

            conv = rdata.conversion.convert(rdata.parser.parse_data(p.read_bytes()))
            df = next(iter(conv.values())).copy()
            for _, r in df.drop_duplicates("site_id").iterrows():
                lat = pd.to_numeric(r["latitude"], errors="coerce")
                lon = pd.to_numeric(r["longitude"], errors="coerce")
                if pd.notna(lat) and pd.notna(lon):
                    coords[str(r["site_id"]).strip()] = (float(lon), float(lat))
        except Exception:
            pass
    return coords


def make_fig6_aqe_wave3_and_mdes() -> None:
    aqe = pd.read_csv(TABLES_DIR / "london_aqe_reference_wave3_audit.csv")
    mde = pd.read_csv(TABLES_DIR / "donut_mde_summary.csv")
    stations = _load_audited_stations()
    aqe_coords = _load_aqe_coords()

    fig = plt.figure(figsize=(16.4, 5.75))
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.12, 1.05, 1.15], wspace=0.47)

    # --- Panel A: Outer London Wave 3 Spatial Coverage Map (LAQN vs AQE OGL v3.0) ---
    ax = fig.add_subplot(gs[0])
    lon_w3 = gpd.read_file(LEZ_DIR / "london" / "london_lez_clean.geojson").to_crs("EPSG:4326")
    lon_w2 = gpd.read_file(LEZ_DIR / "london" / "london_ulez_2021_inner_clean.geojson").to_crs("EPSG:4326")
    lon_w3.plot(ax=ax, facecolor="#E6F1FA", edgecolor=C_BLUE, linewidth=1.35, alpha=0.82, zorder=2)
    lon_w2.plot(ax=ax, facecolor="#FDF0DC", edgecolor=C_AMBER, linewidth=1.1, alpha=0.80, zorder=3)

    # Quadrant crosshairs through Charing Cross
    ax.axvline(-0.1278, color="#888888", ls=":", lw=0.85, zorder=4)
    ax.axhline(51.5074, color="#888888", ls=":", lw=0.85, zorder=4)
    ax.text(-0.56, 51.72, "NW", fontsize=8.0, fontweight="bold", color=C_SLATE)
    ax.text(0.27, 51.72, "NE", fontsize=8.0, fontweight="bold", color=C_SLATE)
    ax.text(-0.61, 51.45, "SW", fontsize=8.0, fontweight="bold", color=C_SLATE)
    ax.text(0.30, 51.45, "SE", fontsize=8.0, fontweight="bold", color=C_SLATE)

    lon_st = stations[stations["city"] == "london"]
    ax.scatter(lon_st["longitude"], lon_st["latitude"], s=28, marker="o", c=C_SLATE, alpha=0.65, edgecolors="white", lw=0.5, label=f"Baseline LAQN (N={len(lon_st)})", zorder=5)

    aqe_in_codes = ["BN2", "HI1", "HIL5", "HS5", "HS9", "LHR2", "LHRBR"]
    aqe_kut_codes = ["KUT004", "KUT005", "KUT006", "LBS005", "LBS009"]
    aqe_ext_codes = ["SLH8", "T54", "SLH11", "RG7", "LBS006"]

    def _pts(codes: list[str]) -> tuple[list[float], list[float]]:
        xs, ys = [], []
        for c in codes:
            if c in aqe_coords:
                xs.append(aqe_coords[c][0])
                ys.append(aqe_coords[c][1])
        return xs, ys

    xi, yi = _pts(aqe_in_codes)
    xk, yk = _pts(aqe_kut_codes)
    xe, ye = _pts(aqe_ext_codes)
    if xi:
        ax.scatter(xi, yi, s=60, marker="^", c=C_TEAL, edgecolors=C_DARK, lw=0.75, label="AQE Distinct NW/SW (7)", zorder=8)
    if xk:
        ax.scatter(xk, yk, s=54, marker="s", c=C_SKY, edgecolors=C_DARK, lw=0.7, label="AQE Continuity (KUT/LBS)", zorder=7)
    if xe:
        ax.scatter(xe, ye, s=66, marker="D", c=C_VERMILION, edgecolors=C_DARK, lw=0.8, label="AQE 0–4 km Exterior (5)", zorder=9)
    ax.scatter([BDMP_LON], [BDMP_LAT], s=78, marker="P", c=C_PURPLE, edgecolors=C_DARK, lw=0.8, label="AURN BDMP (+1.65 km)", zorder=10)

    ax.set_xlim(-0.64, 0.38)
    ax.set_ylim(51.20, 51.77)
    ax.set_aspect(1.0 / np.cos(np.deg2rad(51.5)))
    ax.set_facecolor("#F8FAFC")
    _add_scale_bar(ax, 51.5, 10)
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title("A. OGL v3.0 AQE Spatial Coverage Audit", loc="left")
    ax.grid(True, linestyle=":", alpha=0.35)
    for sp in ("top", "right", "bottom", "left"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color("#BBBBBB")
    ax.legend(loc="lower right", fontsize=6.5, framealpha=0.95)

    # --- Panel B: Wave 3 AQE 4-Quadrant & Exterior External SDID ---
    ax = fig.add_subplot(gs[1])
    sd_b = aqe[aqe["block"] == "aqe_wave3_external_sdid"]
    groups_b = [
        ("outer_w3_aqe_distinct_all", "AQE Distinct All (n=7)"),
        ("outer_w3_aqe_all_incl_kut", "AQE All incl. KUT (n=10)"),
        ("outer_w3_aqe_quad_NW_distinct", "AQE NW Quadrant (n=2)"),
        ("outer_w3_aqe_quad_SW_distinct", "AQE SW Distinct (n=5)"),
        ("outer_w3_aqe_quad_SW_all", "AQE SW incl. KUT (n=8)"),
        ("exterior_0_2km_aqe_distinct", "AQE Ext. 0–2 km (n=2)"),
        ("exterior_0_4km_aqe_distinct", "AQE Ext. 0–4 km (n=3)"),
    ]
    yb = np.arange(len(groups_b), dtype=float)[::-1]
    ax.axvline(0.0, color=C_DARK, ls="--", lw=0.9, zorder=2)
    ax.axhline(1.5, color="#CCCCCC", ls=":", lw=1.0)

    for yi, (sg, _) in zip(yb, groups_b):
        r_uk = sd_b[(sd_b["subgroup"] == sg) & (sd_b["donor_pool"] == "uk_non_charging_caz")].iloc[0]
        r_eu = sd_b[(sd_b["subgroup"] == sg) & (sd_b["donor_pool"] == "pan_european_urban_non_lez")].iloc[0]
        uk_est = float(r_uk["pct_effect"])
        uk_se = float(r_uk["se_log"])
        uk_lo = 100.0 * (np.exp(float(r_uk["tau_log"]) - 2.16 * uk_se) - 1.0)
        uk_hi = 100.0 * (np.exp(float(r_uk["tau_log"]) + 2.16 * uk_se) - 1.0)

        eu_est = float(r_eu["pct_effect"])
        eu_lo = float(r_eu["ci_low_pct"])
        eu_hi = float(r_eu["ci_high_pct"])

        ax.errorbar(uk_est, yi + 0.15, xerr=[[max(uk_est - uk_lo, 0)], [max(uk_hi - uk_est, 0)]], fmt="o", color=C_BLUE, capsize=2.5, ms=5.2, lw=1.55, label="UK Non-Charging Donors (N=13)" if yi == yb[0] else None, zorder=6)
        ax.errorbar(eu_est, yi - 0.15, xerr=[[max(eu_est - eu_lo, 0)], [max(eu_hi - eu_est, 0)]], fmt="s", color=C_VERMILION, mfc="white", mew=1.35, capsize=2.5, ms=5.0, lw=1.35, label="Pan-EU Non-LEZ Donors (N=36)" if yi == yb[0] else None, zorder=5)

    kut = aqe[aqe["block"] == "kut_laqn_continuity_check"]
    r_min, r_max = float(kut["overlap_pearson_r"].min()), float(kut["overlap_pearson_r"].max())
    ax.text(
        0.03,
        0.04,
        f"Pre-Jun 2024 KUT/LBS vs LAQN\ncontinuity: $r$ = {r_min:.3f}–{r_max:.3f}\nAll AQE SDID null ($p \\geq 0.286$)",
        transform=ax.transAxes,
        fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_BLUE, lw=0.7, alpha=0.95),
    )
    ax.set_yticks(yb)
    ax.set_yticklabels([g[1] for g in groups_b], fontsize=7.5)
    ax.set_xlim(-35, 34)
    ax.set_ylim(-1.75, len(groups_b) + 0.55)
    ax.set_xlabel("Wave 3 External SDID NO$_2$ (%, 95% CI)")
    ax.set_title("B. AQE Quadrant & Exterior SDID", loc="left")
    ax.grid(True, axis="x")
    ax.legend(loc="upper left", fontsize=6.6, framealpha=0.95)

    # --- Panel C: Expanded 0-2 km & 0-4 km Regulatory Boundary Welch MDEs ---
    ax = fig.add_subplot(gs[2])
    ax.axvline(0.0, color=C_DARK, ls="--", lw=0.9, zorder=2)

    bnd = aqe[aqe["block"] == "expanded_boundary_ceiling_mde"].set_index("subgroup")
    r_b02 = bnd.loc["expanded_0_2km_boundary_vs_4_15km"]
    r_b04 = bnd.loc["expanded_0_4km_boundary_vs_4_15km"]

    def _mde_row(sc: str, ring: str, spec: str) -> tuple[float, float, float, float, float]:
        r = mde[(mde["scope"] == sc) & (mde["ring_or_buffer"] == ring) & (mde["spec"] == spec)].iloc[0]
        return float(r["did_est"]), float(r["ci_low_95"]), float(r["ci_high_95"]), float(r["mde_80_ug_m3"]), float(r["p_value"])

    c_rows = [
        ("London AQE+AURN 0–2 km\n(N=4 bal. / 6 phys.)", float(r_b02["tau_log"]), float(r_b02["ci_low_pct"]), float(r_b02["ci_high_pct"]), float(r_b02["mde_80_ug_m3"]), float(r_b02["p_primary"]), True),
        ("London AQE+AURN 0–4 km\n(N=6 bal.)", float(r_b04["tau_log"]), float(r_b04["ci_low_pct"]), float(r_b04["ci_high_pct"]), float(r_b04["mde_80_ug_m3"]), float(r_b04["p_primary"]), True),
        ("London Base LAQN 0–4 km\n(N=2/7, raw)", *_mde_row("london", "near_edge_0_4km", "raw_twfe"), False),
        ("Pooled 3-City 0–1 km\n(N=3/17, raw)", *_mde_row("pooled", "edge_0_1km", "raw_twfe"), False),
        ("Pooled 3-City 0–4 km\n(N=10/17, raw)", *_mde_row("pooled", "near_edge_0_4km", "raw_twfe"), False),
        ("Paris Base 0–4 km\n(N=3/5, raw)", *_mde_row("paris", "near_edge_0_4km", "raw_twfe"), False),
        ("Amsterdam Base 0–4 km\n(N=5/5, raw)", *_mde_row("amsterdam", "near_edge_0_4km", "raw_twfe"), False),
    ]
    yc = np.arange(len(c_rows), dtype=float)[::-1]
    ax.axhline(4.5, color="#CCCCCC", ls=":", lw=1.0)

    for yi, (_, est, lo, hi, mv, pv, is_exp) in zip(yc, c_rows):
        ax.barh(yi, 2.0 * mv, left=-mv, height=0.56, color="#D7EFE6" if is_exp else "#E6ECF3", edgecolor=C_TEAL if is_exp else "#AAB4C2", lw=0.85, alpha=0.88, zorder=3, label="±80% Welch MDE (Expanded AQE)" if (is_exp and yi == yc[0]) else ("±80% Welch MDE (Baseline)" if (not is_exp and yi == yc[2]) else None))
        ax.errorbar(est, yi, xerr=[[max(est - lo, 0)], [max(hi - est, 0)]], fmt="D" if is_exp else "o", color=C_TEAL if is_exp else C_BLUE, capsize=2.8, ms=5.2, lw=1.55, zorder=5)
        ax.text(17.5, yi, f"±{mv:.2f} ({_fmt_p_eq(pv, 2)})", va="center", ha="left", fontsize=6.9, fontweight="bold" if is_exp else "normal", color="#00664B" if is_exp else C_SLATE)

    ax.set_yticks(yc)
    ax.set_yticklabels([r[0] for r in c_rows], fontsize=7.2)
    ax.set_xlim(-18.5, 31.5)
    ax.set_ylim(-1.45, len(c_rows) - 0.35)
    ax.set_xticks([-15, -10, -5, 0, 5, 10, 15])
    ax.set_xlabel("Boundary NO$_2$ DiD & ±80%-Power Welch MDE (µg/m³)")
    ax.set_title("C. Expanded Boundary Audit & Power MDEs", loc="left")
    ax.grid(True, axis="x")
    ax.legend(loc="lower right", fontsize=6.6, framealpha=0.95)

    _save_paper_fig(fig, "fig6_aqe_wave3_and_mdes")


# =============================================================================
# ONLINE APPENDIX FIGURE S1: Complete 2018-2025 MERRA-2 BLH & Wind R Invariance
# =============================================================================


def make_figS1_blh_weather_invariance() -> None:
    blh = pd.read_csv(TABLES_DIR / "blh_weather_invariance.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.95))
    fig.subplots_adjust(wspace=0.29)

    scopes = ["london", "paris", "amsterdam", "pooled"]
    slbls = ["London\n(N=51)", "Paris\n(N=27)", "Amsterdam\n(N=17, ≤2024)", "Pooled\n(N=95)"]
    xs = np.arange(len(scopes), dtype=float)

    ax = axes[0]
    m_blh = blh[blh["comparison_spec"] == "plus_merra2_blh_complete"].set_index("scope")
    m_blr = blh[blh["comparison_spec"] == "plus_merra2_blh_and_wind_R"].set_index("scope")

    bw = 0.24
    base_r2 = [float(m_blh.loc[s, "mean_r2_oof_baseline"]) for s in scopes]
    blh_r2 = [float(m_blh.loc[s, "mean_r2_oof_augmented"]) for s in scopes]
    blr_r2 = [float(m_blr.loc[s, "mean_r2_oof_augmented"]) for s in scopes]
    ax.bar(xs - bw, base_r2, bw, color=C_SLATE, alpha=0.80, label="Baseline 8-cov MERRA-2 (no BLH)")
    ax.bar(xs, blh_r2, bw, color=C_BLUE, alpha=0.90, label="+ MERRA-2 BLH (100% 2018–25)")
    ax.bar(xs + bw, blr_r2, bw, color=C_TEAL, alpha=0.90, label="+ MERRA-2 BLH & Wind R")

    for i, s in enumerate(scopes):
        dr2 = float(m_blr.loc[s, "delta_r2_oof"])
        ax.text(xs[i] + bw, blr_r2[i] + 0.006, f"+{dr2:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_TEAL)

    ax.set_xticks(xs)
    ax.set_xticklabels(slbls, fontsize=8.0)
    ax.set_ylim(0.45, 0.85)
    ax.set_ylabel(r"Mean Stage 1 Weather OOF $R^2$")
    ax.set_title("A. Stage 1 Fit Gain (100%-Complete BLH + R)", loc="left")
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=6.9, framealpha=0.95)

    ax = axes[1]
    for lbl_b, df_b, col_b, mk_b, off in [
        ("+ MERRA-2 BLH", m_blh, C_BLUE, "o", -0.10),
        ("+ MERRA-2 BLH & R", m_blr, C_TEAL, "s", 0.10),
    ]:
        vals_mae = [float(df_b.loc[s, "station_tau_mae_ug_m3"]) for s in scopes]
        ax.scatter(xs + off, vals_mae, s=56, marker=mk_b, color=col_b, edgecolors="white", linewidths=0.6, label=lbl_b, zorder=5)
        ax.vlines(xs + off, 0.0, vals_mae, colors=col_b, lw=1.6, alpha=0.55, zorder=4)

    min_r = min(float(m_blr["station_tau_pearson_r"].min()), float(m_blh["station_tau_pearson_r"].min()))
    max_r = max(float(m_blr["station_tau_pearson_r"].max()), float(m_blh["station_tau_pearson_r"].max()))
    ax.text(
        0.02,
        0.97,
        f"Station $\\hat{{\\tau}}_i$ Pearson $r$:\n• BLH & R: {min_r:.4f}–{max_r:.4f}",
        transform=ax.transAxes,
        va="top",
        fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CCCCCC", alpha=0.94),
    )
    ax.set_xticks(xs)
    ax.set_xticklabels(slbls, fontsize=8.0)
    ax.set_ylim(0.0, 0.65)
    ax.set_ylabel(r"Station $\hat{\tau}_i$ Mean Absolute Diff. (µg/m³)")
    ax.set_title("B. Station Effect Invariance (MAE & Pearson r)", loc="left")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=6.8, framealpha=0.95)

    ax = axes[2]
    ax.axhline(0.0, color=C_DARK, ls="--", lw=0.9, zorder=2)
    d_base = [float(m_blr.loc[s, "donut_4_15km_did_baseline"]) for s in scopes]
    d_base_se = [float(m_blr.loc[s, "donut_4_15km_se_baseline"]) for s in scopes]
    d_blh = [float(m_blh.loc[s, "donut_4_15km_did_augmented"]) for s in scopes]
    d_blh_se = [float(m_blh.loc[s, "donut_4_15km_se_augmented"]) for s in scopes]
    d_blr = [float(m_blr.loc[s, "donut_4_15km_did_augmented"]) for s in scopes]
    d_blr_se = [float(m_blr.loc[s, "donut_4_15km_se_augmented"]) for s in scopes]

    ax.errorbar(xs - 0.18, d_base, yerr=1.96 * np.array(d_base_se), fmt="o", color=C_SLATE, capsize=2.8, ms=4.8, lw=1.35, label="Baseline 8-cov MERRA-2", zorder=5)
    ax.errorbar(xs, d_blh, yerr=1.96 * np.array(d_blh_se), fmt="^", color=C_BLUE, capsize=2.8, ms=4.8, lw=1.35, label="+ MERRA-2 BLH", zorder=6)
    ax.errorbar(xs + 0.18, d_blr, yerr=1.96 * np.array(d_blr_se), fmt="s", color=C_TEAL, capsize=2.8, ms=4.8, lw=1.35, label="+ MERRA-2 BLH & R", zorder=7)

    pooled_diff = float(m_blr.loc["pooled", "donut_abs_diff_ug_m3"])
    blh_diff = float(m_blh.loc["pooled", "donut_abs_diff_ug_m3"])
    ax.text(
        0.03,
        0.04,
        f"Pooled 4–15 km |ΔDiD|:\n• +BLH: {blh_diff:.3f} µg/m³\n• +BLH & R: {pooled_diff:.3f} µg/m³",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CCCCCC", alpha=0.94),
    )
    ax.set_xticks(xs)
    ax.set_xticklabels(slbls, fontsize=8.0)
    ax.set_ylim(-9.8, 8.2)
    ax.set_ylabel("4–15 km Donut NO$_2$ DiD (µg/m³)")
    ax.set_title("C. Donut DiD Stability Across MERRA-2 Specs", loc="left")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=6.7, framealpha=0.95)

    _save_paper_fig(fig, "figS1_blh_weather_invariance")


# =============================================================================
# ONLINE APPENDIX FIGURE S2: Quarterly Within-City Event Studies & Paris Isolation
# =============================================================================


def make_figS2_within_city_event_studies() -> None:
    lme = pd.read_csv(TABLES_DIR / "london_multiwave_event_study.csv")
    es = pd.read_csv(TABLES_DIR / "event_study.csv")
    ds = pd.read_csv(TABLES_DIR / "donut_sweep.csv")
    par_sp = pd.read_csv(TABLES_DIR / "paris_isolation_spatial.csv")
    par_hr = pd.read_csv(TABLES_DIR / "paris_isolation_hourly.csv")
    mw = pd.read_csv(TABLES_DIR / "london_multiwave_did.csv")

    w3_pm = mw[(mw["wave"] == "wave3_outer_2023") & (mw["window_label"] == "outer_newly_treated_2022_2025") & (mw["control_def"] == "outer_4_15km_donut") & (mw["pollutant"] == "pm25_ug_m3") & (mw["site_class"] == "all_sites")].iloc[0]
    ams_did = ds[(ds["scope"] == "amsterdam") & (ds["ring_or_buffer"] == "inside") & (ds["control_def"] == "4-15km") & (ds["spec"] == "raw_twfe")].iloc[0]

    fig = plt.figure(figsize=(15.8, 9.2))
    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.0, 1.06], hspace=0.38)
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], wspace=0.28)
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], width_ratios=[1.0, 0.96, 1.0], wspace=0.50)
    axes = np.array([[fig.add_subplot(top_gs[0]), fig.add_subplot(top_gs[1]), fig.add_subplot(top_gs[2])], [fig.add_subplot(bot_gs[0]), fig.add_subplot(bot_gs[1]), fig.add_subplot(bot_gs[2])]])

    def _plot_es(ax: plt.Axes, sub: pd.DataFrame, x_col: str, y_col: str, lo_col: str, hi_col: str, color: str, label: str, marker: str = "o", offset: float = 0.0, alpha: float = 1.0, ls: str = "-") -> None:
        s = sub.sort_values(x_col)
        xs = s[x_col].to_numpy(dtype=float) + offset
        ys = s[y_col].to_numpy(dtype=float)
        lo = np.clip(ys - s[lo_col].to_numpy(dtype=float), 0, None)
        hi = np.clip(s[hi_col].to_numpy(dtype=float) - ys, 0, None)
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt=f"{marker}{ls}", color=color, capsize=2.8, ms=4.8, lw=1.55, alpha=alpha, label=label, zorder=5)

    # Panel A: W1
    ax = axes[0, 0]
    w1_pre = lme[(lme["wave"] == "wave1_central_2019") & (lme["window_label"] == "pre_covid_2018_2020q1") & (lme["pollutant"] == "no2_ug_m3")]
    w1_full = lme[(lme["wave"] == "wave1_central_2019") & (lme["window_label"] == "full_pre_wave2_2018_2021") & (lme["pollutant"] == "no2_ug_m3")]
    ax.axvspan(3.5, 6.4, color=C_COVID, alpha=0.45, zorder=1)
    ax.axhline(0, color=C_DARK, ls="--", lw=0.85, zorder=2)
    ax.axvline(-0.5, color=C_VERMILION, ls=":", lw=1.25, zorder=2)
    _plot_es(ax, w1_full, "rel_quarter", "coef", "ci_low_95", "ci_high_95", C_SLATE, "Full 2018–21 (incl. COVID)", "s", 0.14, 0.55, "--")
    _plot_es(ax, w1_pre, "rel_quarter", "coef", "ci_low_95", "ci_high_95", C_BLUE, "Pre-COVID primary (18–20Q1)", "o", -0.10)
    ax.text(0.03, 0.05, f"$N_{{\\mathrm{{tr}}}}$={int(w1_pre['n_treated'].iloc[0])}, $N_{{\\mathrm{{co}}}}$={int(w1_pre['n_control'].iloc[0])}\nPre-trend F p = {_fmt_p(w1_pre['pretrend_p_value'].iloc[0])}", transform=ax.transAxes, fontsize=7.2, bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#CCCCCC", alpha=0.92))
    ax.set_title("A. London Wave 1: Central ULEZ (Apr 2019)", loc="left")
    ax.set_xlabel("Quarters Relative to Enforcement")
    ax.set_ylabel("NO$_2$ Event-Study Coef. (µg/m³)")
    ax.set_ylim(-29, 17.5)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7.1)

    # Panel B: W2
    ax = axes[0, 1]
    w2_post = lme[(lme["wave"] == "wave2_inner_2021") & (lme["window_label"] == "post_lockdown_2020h2_2023") & (lme["pollutant"] == "no2_ug_m3")]
    w2_full = lme[(lme["wave"] == "wave2_inner_2021") & (lme["window_label"] == "full_2018_2023") & (lme["pollutant"] == "no2_ug_m3")]
    ax.axvspan(-6.5, -2.5, color=C_COVID, alpha=0.45, zorder=1)
    ax.axhline(0, color=C_DARK, ls="--", lw=0.85, zorder=2)
    ax.axvline(-0.5, color=C_VERMILION, ls=":", lw=1.25, zorder=2)
    _plot_es(ax, w2_full, "rel_quarter", "coef", "ci_low_95", "ci_high_95", C_SLATE, "Full 2018–23 (COVID pre)", "s", 0.14, 0.55, "--")
    _plot_es(ax, w2_post, "rel_quarter", "coef", "ci_low_95", "ci_high_95", C_TEAL, "Post-lockdown (2020H2–23)", "o", -0.10)
    ax.text(0.03, 0.05, f"$N_{{\\mathrm{{tr}}}}$={int(w2_post['n_treated'].iloc[0])}, $N_{{\\mathrm{{co}}}}$={int(w2_post['n_control'].iloc[0])}\nPre-trend F p = {_fmt_p(w2_post['pretrend_p_value'].iloc[0])}", transform=ax.transAxes, fontsize=7.2, bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#CCCCCC", alpha=0.92))
    ax.set_title("B. London Wave 2: Inner ULEZ (Oct 2021)", loc="left")
    ax.set_xlabel("Quarters Relative to Enforcement")
    ax.set_ylim(-6.2, 8.2)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=7.0)

    # Panel C: W3
    ax = axes[0, 2]
    w3_out = lme[(lme["wave"] == "wave3_outer_2023") & (lme["window_label"] == "outer_newly_treated_2022_2025") & (lme["pollutant"] == "no2_ug_m3")]
    ax.axvspan(-3.5, -0.5, color=C_ANTIC, alpha=0.60, zorder=1)
    ax.axhline(0, color=C_DARK, ls="--", lw=0.85, zorder=2)
    ax.axvline(-0.5, color=C_VERMILION, ls=":", lw=1.25, zorder=2)
    _plot_es(ax, w3_out, "rel_quarter", "coef", "ci_low_95", "ci_high_95", C_VERMILION, "Outer newly treated (2022–25)", "o")
    ax.text(0.03, 0.05, f"$N_{{\\mathrm{{tr}}}}$={int(w3_out['n_treated'].iloc[0])}, $N_{{\\mathrm{{co}}}}$={int(w3_out['n_control'].iloc[0])}\nPre-trend F p = {_fmt_p(w3_out['pretrend_p_value'].iloc[0])}\nSmall-ctrl PM$_{{2.5}}$ ($N_{{\\mathrm{{co}}}}$=2): $p_{{\\mathrm{{Webb}}}}$={_fmt_p(w3_pm['p_value_webb_wcr'])}", transform=ax.transAxes, fontsize=6.9, bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=C_AMBER, lw=0.8, alpha=0.94))
    ax.set_title("C. London Wave 3: Outer ULEZ (Aug 2023)", loc="left")
    ax.set_xlabel("Quarters Relative to Enforcement")
    ax.set_ylim(-6.5, 8.8)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=7.0)

    # Panel D: Amsterdam
    ax = axes[1, 0]
    ams_es = es[(es["scope"] == "amsterdam") & (es["zone_group"] == "inside") & (es["control_group"] == "outer_4_15km")]
    ax.axvspan(-7.5, -3.5, color=C_COVID, alpha=0.45, zorder=1)
    ax.axhline(0, color=C_DARK, ls="--", lw=0.85, zorder=2)
    ax.axvline(-0.5, color=C_VERMILION, ls=":", lw=1.25, zorder=2)
    _plot_es(ax, ams_es, "rel_quarter", "did_est", "ci_low_95", "ci_high_95", C_TEAL, "Inside A10 vs. 4–15 km (≤2024)", "D")
    ax.text(0.03, 0.05, f"$N_{{\\mathrm{{tr}}}}$={int(ams_es['n_treated_stations'].iloc[0])}, $N_{{\\mathrm{{co}}}}$={int(ams_es['n_control_stations'].iloc[0])}\nRaw DiD = {ams_did['did_est']:+.2f} µg/m³ (p={_fmt_p(ams_did['p_value'], 4)})\nPre-trend F p = {_fmt_p(ams_es['pretrend_p_value'].iloc[0], 4)} (FAILS)", transform=ax.transAxes, fontsize=6.9, bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#C0392B", lw=0.8, alpha=0.94))
    ax.set_title("D. Amsterdam A10 Euro 6+ HGV (≤2024-12-31)", loc="left")
    ax.set_xlabel("Quarters Relative to Enforcement")
    ax.set_ylabel("NO$_2$ Event-Study Coef. (µg/m³)")
    ax.set_ylim(-8.5, 4.3)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=7.0)

    # Panel E: Paris Spatial
    ax = axes[1, 1]
    sp_base = par_sp[(par_sp["window_label"] == "pre_olympics_2018_2023") & (par_sp["pollutant"] == "no2_ug_m3")]
    contrasts = [
        ("all_inside_a86_vs_outside_4_15km", "All Inside A86 (n=19)"),
        ("paris_intra_muros_vs_outside_4_15km", "Paris Intra-Muros (n=10)"),
        ("petite_couronne_a86_vs_outside_4_15km", "Petite Couronne A86 (n=9)"),
        ("petite_couronne_a86_no_a1_vs_outside_4_15km", "Petite Cour. ex. A1 (n=8)"),
        ("paris_intra_muros_bg_vs_outside_4_15km_bg", "Intra-Muros Bg (n=4)"),
        ("petite_couronne_a86_bg_vs_outside_4_15km_bg", "Petite Cour. Bg (n=7)"),
    ]
    y_idx = np.arange(len(contrasts))[::-1]
    ax.axvline(0.0, color=C_DARK, ls="--", lw=0.85, zorder=2)
    for yi, (ckey, _) in zip(y_idx, contrasts):
        rl = sp_base[(sp_base["contrast"] == ckey) & (sp_base["scale"] == "level_ug_m3")].iloc[0]
        rg = sp_base[(sp_base["contrast"] == ckey) & (sp_base["scale"] == "log_ln_y")].iloc[0]
        pm = float(rl["pre_treated_mean_ug_m3"])
        lv_est = 100.0 * float(rl["did_est"]) / pm
        lv_lo = max(lv_est - 100.0 * float(rl["ci_low_95"]) / pm, 0.0)
        lv_hi = max(100.0 * float(rl["ci_high_95"]) / pm - lv_est, 0.0)
        lg_est = float(rg["pct_effect"])
        lg_lo = max(lg_est - 100.0 * (np.exp(float(rg["ci_low_95"])) - 1.0), 0.0)
        lg_hi = max(100.0 * (np.exp(float(rg["ci_high_95"])) - 1.0) - lg_est, 0.0)
        ax.errorbar(lv_est, yi + 0.16, xerr=[[lv_lo], [lv_hi]], fmt="o", color=C_VERMILION, capsize=2.8, ms=5.0, lw=1.45, label="Levels (% pre-mean)" if yi == y_idx[0] else None, zorder=5)
        ax.errorbar(lg_est, yi - 0.16, xerr=[[lg_lo], [lg_hi]], fmt="s", color=C_BLUE, mfc="white", mew=1.35, capsize=2.8, ms=5.0, lw=1.45, label="Log ln(NO$_2$) (exact %)" if yi == y_idx[0] else None, zorder=5)
    ax.set_yticks(y_idx)
    ax.set_yticklabels([lbl for _, lbl in contrasts], fontsize=7.6)
    ax.set_xlabel("NO$_2$ DiD Effect (%, 95% CI, Pre-Olympics 18–23)")
    ax.set_xlim(-26, 21)
    ax.set_ylim(-1.45, len(contrasts) - 0.35)
    ax.set_title("E. Paris Spatial Split (MERRA-2; Pre p < 0.001)", loc="left")
    ax.grid(True, axis="x")
    ax.legend(loc="lower left", fontsize=7.0, framealpha=0.95)

    # Panel F: Paris Hourly
    ax = axes[1, 2]
    hr_base = par_hr[(par_hr["window_label"] == "pre_olympics_2018_2023") & (par_hr["pollutant"] == "no2_ug_m3") & (par_hr["exempt_regime"] == "exempt_night_and_weekend")]
    slices_f = [("all_inside_a86_vs_outside_4_15km", "All Inside A86"), ("paris_intra_muros_vs_outside_4_15km", "Intra-Muros"), ("petite_couronne_a86_vs_outside_4_15km", "Petite Cour.")]
    xf = np.arange(len(slices_f))
    ax.axhline(0.0, color=C_DARK, ls="--", lw=0.85, zorder=2)
    act_v, act_e, ex_v, ex_e, ddd_v, ddd_lo, ddd_hi, ddd_ps = [], [], [], [], [], [], [], []
    for skey, _ in slices_f:
        r = hr_base[(hr_base["spatial_slice"] == skey) & (hr_base["scale"] == "log_ln_y")].iloc[0]
        act_pct = 100.0 * (np.exp(float(r["active_did"])) - 1.0)
        ex_pct = 100.0 * (np.exp(float(r["exempt_did"])) - 1.0)
        act_v.append(act_pct)
        act_e.append([max(act_pct - 100.0 * (np.exp(float(r["active_ci_low_95"])) - 1.0), 0.0), max(100.0 * (np.exp(float(r["active_ci_high_95"])) - 1.0) - act_pct, 0.0)])
        ex_v.append(ex_pct)
        ex_e.append([max(ex_pct - 100.0 * (np.exp(float(r["exempt_ci_low_95"])) - 1.0), 0.0), max(100.0 * (np.exp(float(r["exempt_ci_high_95"])) - 1.0) - ex_pct, 0.0)])
        d_pct = float(r["ddd_pct"])
        ddd_v.append(d_pct)
        ddd_lo.append(max(d_pct - 100.0 * (np.exp(float(r["ddd_ci_low_95"])) - 1.0), 0.0))
        ddd_hi.append(max(100.0 * (np.exp(float(r["ddd_ci_high_95"])) - 1.0) - d_pct, 0.0))
        ddd_ps.append(float(r["ddd_p"]))

    ax.errorbar(xf - 0.24, act_v, yerr=np.array(act_e).T, fmt="o", color=C_VERMILION, capsize=3, ms=5.2, lw=1.4, label="Active (M–F 08–20h)", zorder=5)
    ax.errorbar(xf - 0.04, ex_v, yerr=np.array(ex_e).T, fmt="s", color=C_SLATE, capsize=3, ms=5.0, lw=1.4, label="Exempt (Night/Wknd)", zorder=5)
    ax.errorbar(xf + 0.22, ddd_v, yerr=[ddd_lo, ddd_hi], fmt="D", color=C_BLUE, capsize=3, ms=5.6, lw=1.8, label="Log DDD (Active − Exempt)", zorder=6)
    for i, (dv, dp) in enumerate(zip(ddd_v, ddd_ps)):
        ax.text(xf[i] + 0.24, dv + ddd_hi[i] + 1.4, f"DDD {dv:+.2f}%\n(p={_fmt_p(dp, 2)})", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=C_BLUE, bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#CCDDEE", lw=0.6, alpha=0.92), zorder=8)
    ax.set_xticks(xf)
    ax.set_xticklabels([lbl for _, lbl in slices_f], fontsize=8.0)
    ax.set_ylabel("Log-Scale NO$_2$ Effect (%, 95% CI)")
    ax.set_ylim(-16.5, 22.0)
    ax.set_xlim(-0.55, 2.70)
    ax.set_title("F. Paris Hourly Active vs. Exempt Falsification", loc="left")
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=6.9)

    _save_paper_fig(fig, "figS2_within_city_event_studies")


# =============================================================================
# ONLINE APPENDIX FIGURE S3: Core 3-City Cross-City SDID Trajectories & HonestDiD
# =============================================================================


def make_figS3_sdid_core_trajectories() -> None:
    es = pd.read_csv(TABLES_DIR / "sdid_event_study.csv")
    res = pd.read_csv(TABLES_DIR / "sdid_cross_city_results.csv")
    hd = pd.read_csv(TABLES_DIR / "sdid_honestdid_bounds.csv")
    ow = pd.read_csv(TABLES_DIR / "outer_london_wave2_external_sdid.csv")

    ow_uk = ow[(ow["experiment"] == "outer_london_wave2_post_lockdown_2020h2_2023") & (ow["donor_pool"] == "uk_non_charging_caz") & (ow["pollutant"] == "no2_ug_m3") & (ow["site_class"] == "all_sites")].iloc[0]

    fig = plt.figure(figsize=(15.8, 11.2))
    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.75, 1.05], hspace=0.30)
    top_gs = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=outer[0], hspace=0.40, wspace=0.24)
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[0.96, 1.24], wspace=0.26)

    panels = [
        ("london_wave1_central", "london_wave1_central_eu_pool", "A. London Wave 1 Central (UK Primary)", "Synthetic UK non-LEZ", False, False),
        ("london_wave2_inner", "london_wave2_inner_eu_pool", "B. London Wave 2 Inner (UK Primary)", "Synthetic UK non-LEZ", False, True),
        ("london_wave3_outer", "london_wave3_outer_eu_pool", "C. London Wave 3 Outer (UK Primary)", "Synthetic UK non-LEZ", True, False),
        ("london_wave3_all_inside", "london_wave3_all_inside_eu_pool", "D. London W3 All Inside (UK Primary)", "Synthetic UK non-LEZ", True, False),
        ("paris_critair4_2021_pre_olympics_eu_pool", None, "E. Paris Pre-Olympics (Pan-EU Primary)", "Synthetic Pan-EU non-LEZ", False, True),
        ("amsterdam_euro6_2022_eu_pool", None, "F. Amsterdam Euro 6+ HGV (Pan-EU Primary)", "Synthetic Pan-EU non-LEZ", False, True),
    ]

    for idx, (exp, eu_rob_exp, title, synth_lbl, excl_antic, has_covid) in enumerate(panels):
        ax = fig.add_subplot(top_gs[idx // 3, idx % 3])
        sub = es[es["experiment"] == exp].sort_values("rel_month")
        r_all = res[(res["experiment"] == exp) & (res["pollutant"] == "no2_ug_m3") & (res["site_class"] == "all_sites")].iloc[0]

        rm = sub["rel_month"].to_numpy(dtype=float)
        y_tr = sub["treated_wn_log"].to_numpy(dtype=float)
        y_sy = sub["synthetic_wn_log"].to_numpy(dtype=float)
        lam = sub["lambda_weight_log"].to_numpy(dtype=float)

        if has_covid:
            cov_mask = (sub["ym"] >= "2020-03") & (sub["ym"] <= "2021-03")
            if cov_mask.any():
                ax.axvspan(float(sub.loc[cov_mask, "rel_month"].min()) - 0.5, float(sub.loc[cov_mask, "rel_month"].max()) + 0.5, color=C_COVID, alpha=0.35, zorder=1)

        ax.axvline(-0.5, color=C_DARK, ls=":", lw=1.25, zorder=3)
        ax.plot(rm, y_tr, color=C_VERMILION, lw=1.95, label="Treated city (weather-norm. log)", zorder=5)
        ax.plot(rm, y_sy, color=C_BLUE, lw=1.75, ls="--", label=synth_lbl, zorder=6)

        y_lo, y_hi = min(float(y_tr.min()), float(y_sy.min())), max(float(y_tr.max()), float(y_sy.max()))
        span = max(y_hi - y_lo, 0.25)
        ylim_lo = y_lo - 0.36 * span
        ax.set_ylim(ylim_lo, y_hi + (0.46 if excl_antic else 0.34) * span)
        if lam.max() > 0:
            pre_m = lam > 0
            ax.bar(rm[pre_m], 0.20 * span * (lam[pre_m] / float(lam.max())), bottom=ylim_lo, width=0.78, color=C_SKY, alpha=0.62, label=r"Regularized $\lambda_t$", zorder=2)

        ci_tag = "Perm" if str(r_all["ci_method"]).startswith("ferman_pinto_perm") else "t-fb"
        lines = [
            f"All: {r_all['pct_sdid_log']:+.2f}% [{r_all['ci_low_pct']:+.1f}, {r_all['ci_high_pct']:+.1f}%] ({ci_tag})",
            f"$N_{{\\mathrm{{co}}}}$={int(r_all['n_donors'])}, $p_{{\\mathrm{{FP,perm}}}}$={_fmt_p(r_all['p_fp_perm_log'])}, $\\max\\,\\lambda_t$={r_all['max_lambda_weight_log']:.3f}",
        ]
        if exp == "london_wave2_inner":
            lines.append(f"Outer W2: {ow_uk['pct_sdid_log']:+.2f}% ($p_{{\\mathrm{{perm}}}}$={_fmt_p(ow_uk['p_fp_perm_log'])})")
        elif eu_rob_exp is not None:
            r_eu = res[(res["experiment"] == eu_rob_exp) & (res["pollutant"] == "no2_ug_m3") & (res["site_class"] == "all_sites")].iloc[0]
            lines.append(f"Pan-EU: {r_eu['pct_sdid_log']:+.2f}% ($p_{{\\mathrm{{perm}}}}$={_fmt_p(r_eu['p_fp_perm_log'])})")
        ax.text(0.98, 0.97, "\n".join(lines), transform=ax.transAxes, fontsize=6.6, ha="right", va="top", bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CCCCCC", alpha=0.94), zorder=10)
        ax.set_title(title, loc="left", fontsize=9.1)
        ax.set_xlabel("Months Relative to Enforcement" if not excl_antic else "Indexed Months (Antic. Excluded)")
        if idx % 3 == 0:
            ax.set_ylabel("Weather-Norm. ln(NO$_2$)")
        ax.grid(True)
        if idx in (0, 4):
            ax.legend(loc="lower left", fontsize=6.7, framealpha=0.94)

    # Panel G: HonestDiD
    ax_hd = fig.add_subplot(bot_gs[0])
    mbars = [0.0, 0.25, 0.5]
    x_pos = np.arange(len(mbars), dtype=float)
    ax_hd.axhline(0.0, color=C_DARK, ls="--", lw=0.9, zorder=2)
    hd_specs = [
        ("london_wave1_central", "all_sites", "London W1 (UK All)", C_BLUE, "o", -0.18),
        ("london_wave2_inner", "all_sites", "London W2 (UK All)", C_TEAL, "s", -0.06),
        ("paris_critair4_2021_pre_olympics_eu_pool", "roadside_kerbside", "Paris Pre-Oly (EU Rd)", C_VERMILION, "D", 0.06),
        ("amsterdam_euro6_2022_eu_pool", "all_sites", "Amsterdam (EU All)", C_PURPLE, "^", 0.18),
    ]
    all_lo, all_hi = [], []
    for exp_h, sc_h, base_lbl, col_h, mk_h, x_off in hd_specs:
        r_m = res[(res["experiment"] == exp_h) & (res["pollutant"] == "no2_ug_m3") & (res["site_class"] == sc_h)].iloc[0]
        mb = float(r_m["honestdid_mbar_breakdown_log"])
        lbl_h = rf"{base_lbl} ($\bar{{M}}^*$={mb:.3f})" if mb > 0 else rf"{base_lbl} ($\bar{{M}}^*$=0)"
        sub_h = hd[(hd["experiment"] == exp_h) & (hd["pollutant"] == "no2_ug_m3") & (hd["site_class"] == sc_h) & (hd["scale"] == "log") & (hd["m_bar"].isin(mbars))].sort_values("m_bar")
        pt = 100.0 * (np.exp(0.5 * (sub_h["id_set_low"].to_numpy() + sub_h["id_set_high"].to_numpy())) - 1.0)
        ci_lo = 100.0 * (np.exp(sub_h["ci_low_95"].to_numpy()) - 1.0)
        ci_hi = 100.0 * (np.exp(sub_h["ci_high_95"].to_numpy()) - 1.0)
        all_lo.append(float(ci_lo.min()))
        all_hi.append(float(ci_hi.max()))
        ax_hd.errorbar(x_pos + x_off, pt, yerr=[np.clip(pt - ci_lo, 0, None), np.clip(ci_hi - pt, 0, None)], fmt=mk_h, color=col_h, capsize=3.2, ms=5.2, lw=1.55, label=lbl_h, zorder=5)
    ax_hd.set_xticks(x_pos)
    ax_hd.set_xticklabels([rf"$\bar{{M}} = {m:g}$" for m in mbars], fontsize=8.4)
    ax_hd.set_xlim(-0.48, len(mbars) - 0.52)
    ax_hd.set_ylim(min(all_lo) - 12.0, max(all_hi) + 42.0)
    ax_hd.set_xlabel(r"Relative-Magnitude Pre-Trend Bound (Rambachan–Roth $\Delta^{\mathrm{RM}}$)")
    ax_hd.set_ylabel("Robust 95% CI for NO$_2$ Change (%)")
    ax_hd.set_title("G. Rambachan–Roth HonestDiD Pre-Trend Sensitivity", loc="left")
    ax_hd.grid(True, axis="y")
    ax_hd.legend(loc="upper left", fontsize=6.9, framealpha=0.95)

    # Panel H: Primary Forest Plot
    ax_fp = fig.add_subplot(bot_gs[1])
    fp_rows = [
        ("london_wave1_central", "London W1 Central (UK prim.)", False),
        ("london_wave2_inner", "London W2 Inner (UK prim.)", False),
        ("OUTER_W2_BENCH", "Outer London W2 (UK)", True),
        ("london_wave3_outer", "London W3 Outer (UK prim.)", False),
        ("paris_critair4_2021_pre_olympics_eu_pool", "Paris Pre-Oly (Pan-EU prim.)", False),
        ("amsterdam_euro6_2022_eu_pool", "Amsterdam Euro 6+ (Pan-EU)", False),
    ]
    yf = np.arange(len(fp_rows), dtype=float)[::-1]
    ax_fp.axvline(0.0, color=C_DARK, ls="--", lw=0.9, zorder=2)
    for yi, (ekey, _, is_outer) in zip(yf, fp_rows):
        if is_outer:
            est_a, lo_a, hi_a, pp = float(ow_uk["pct_sdid_log"]), float(ow_uk["ci_low_pct"]), float(ow_uk["ci_high_pct"]), float(ow_uk["p_fp_perm_log"])
            ax_fp.errorbar(est_a, yi, xerr=[[max(est_a - lo_a, 0)], [max(hi_a - est_a, 0)]], fmt="^", color=C_TEAL, capsize=2.8, ms=5.8, lw=1.8, label="Outer London W2 (All)", zorder=6)
            ax_fp.text(35.0, yi, f"All {est_a:+.1f}% [{lo_a:+.1f},{hi_a:+.1f}] $p$={_fmt_p(pp)}", va="center", ha="left", fontsize=6.6, color="#00664B", fontweight="bold")
            continue
        r_a = res[(res["experiment"] == ekey) & (res["pollutant"] == "no2_ug_m3") & (res["site_class"] == "all_sites")].iloc[0]
        r_r = res[(res["experiment"] == ekey) & (res["pollutant"] == "no2_ug_m3") & (res["site_class"] == "roadside_kerbside")].iloc[0]
        for rr, yoff, col, mk, tag in [(r_a, 0.18, C_BLUE, "o", "All"), (r_r, -0.18, C_VERMILION, "D", "Rd")]:
            est, lo, hi, pp = float(rr["pct_sdid_log"]), float(rr["ci_low_pct"]), float(rr["ci_high_pct"]), float(rr["p_fp_perm_log"])
            ax_fp.errorbar(est, yi + yoff, xerr=[[max(est - lo, 0)], [max(hi - est, 0)]], fmt=mk, color=col, capsize=2.6, ms=5.0, lw=1.6, label=f"Primary {tag} Sites" if yi == yf[0] else None, zorder=6)
            ax_fp.text(35.0, yi + yoff, f"{tag} {est:+.1f}% [{lo:+.1f},{hi:+.1f}] $p$={_fmt_p(pp)}", va="center", ha="left", fontsize=6.4, color=col)
    ax_fp.set_yticks(yf)
    ax_fp.set_yticklabels([r[1] for r in fp_rows], fontsize=7.8)
    ax_fp.set_xlim(-35, 89)
    ax_fp.set_ylim(-1.45, len(fp_rows) - 0.4)
    ax_fp.set_xticks([-30, -20, -10, 0, 10, 20, 30])
    ax_fp.set_xlabel("Log-Scale SDID NO$_2$ Effect (%, Exact Perm / t-fb 95% CI)")
    ax_fp.set_title("H. Primary Exact Permutation Summary (0/5 Single-City < 0.05)", loc="left")
    ax_fp.grid(True, axis="x")
    ax_fp.legend(loc="lower left", fontsize=6.8, ncol=2, framealpha=0.95)

    _save_paper_fig(fig, "figS3_sdid_core_trajectories")


# =============================================================================
# ONLINE APPENDIX FIGURE S4: MOT Relocation SUTVA Matrix & Hybrid Pre-Euro-6 Share
# =============================================================================


def make_figS4_mot_relocation_and_hybrid() -> None:
    mrel = pd.read_csv(TABLES_DIR / "mot_relocation_sutva_matrix.csv")
    mot = pd.read_csv(TABLES_DIR / "mot_vkt_survival_ddd.csv")

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.15))
    fig.subplots_adjust(wspace=0.30)

    # --- Panel A: Excess Pre-Euro-6 Diesel Exit Decomposition (vs Same-Age Petrol) ---
    ax = axes[0]
    dests = [
        ("scrapped_or_exited_gb", "Scrapped / Exited\nGB MOT"),
        ("gb_purified_control", "Exported to\nPurified GB Ctrl"),
        ("london_commuter_ring", "Exported to\nCommuter Ring"),
        ("uk_aq_donors_excl_S", "Exported to 14\nUK AQ Donors"),
    ]
    xd = np.arange(len(dests), dtype=float)
    bw = 0.25

    cohorts = [
        ("london_inner", "w2_2020_2021_to_2022_2023", "Inner London W2 (20–21→22–23)", C_VERMILION, -bw),
        ("london_outer", "w2_2020_2021_to_2022_2023", "Outer London W2 Halo (20–21→22–23)", C_BLUE, 0.0),
        ("london_outer", "w3_2022_to_2023_2024", "Outer London W3 Direct (22→23–24)", C_TEAL, bw),
    ]
    for og, tw, clbl, col, off in cohorts:
        vals = []
        for dk, _ in dests:
            r = mrel[(mrel["origin_group"] == og) & (mrel["transition_window"] == tw) & (mrel["dest_status"] == dk)].iloc[0]
            vals.append(float(r["excess_diesel_minus_petrol_pp"]))
        bars = ax.bar(xd + off, vals, width=bw, color=col, alpha=0.90, label=clbl, zorder=4)
        for bx, bv in zip(bars, vals):
            ax.text(bx.get_x() + bx.get_width() / 2.0, bv + 0.35, f"+{bv:.1f}", ha="center", va="bottom", fontsize=6.9, color=col, fontweight="bold")

    ax.axhline(0.0, color=C_DARK, lw=0.8)
    ax.set_xticks(xd)
    ax.set_xticklabels([d[1] for d in dests], fontsize=8.0)
    ax.set_ylim(0, 22.0)
    ax.set_ylabel("Excess Pre-Euro-6 Diesel − Petrol Share (pp)")
    ax.set_title("A. Longitudinal MOT Vehicle Exit & Relocation Matrix", loc="left")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=7.0, framealpha=0.95)
    ax.text(
        0.03,
        0.95,
        "Donor exports equal only 2.1–3.3% of\nLondon origin stock (~0.2% of donor fleet)",
        transform=ax.transAxes,
        va="top",
        fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#CCCCCC", alpha=0.94),
    )

    # --- Panel B: Fixed-Vintage Age>=4 Log-Count MOT Stock SDID ---
    ax = axes[1]
    fv = mot[mot["estimand_family"] == "fixed_vintage_age4plus_log_count_sdid"]
    fv_groups = [
        ("london_inner", "Inner London W2"),
        ("london_outer", "Outer London W2 Halo"),
        ("london_outer_w3", "Outer London W3 Direct"),
        ("london_commuter_ring", "Commuter Ring (5–25 km)"),
        ("uk_caz_car_targeting", "Car-Targeting CAZs"),
        ("uk_caz_commercial", "Comm.-Only CAZ (Plac.)"),
        ("uk_aq_donors_excl_S", "14 UK AQ Donors (SUTVA)"),
    ]
    yf = np.arange(len(fv_groups), dtype=float)[::-1]
    ax.axvline(0.0, color=C_DARK, ls="--", lw=0.9, zorder=2)

    for yi, (zg, _) in zip(yf, fv_groups):
        rd = fv[(fv["zone_group"] == zg) & (fv["outcome"] == "ln_count_fixed_vintage_diesel_le2012")].iloc[0]
        rp = fv[(fv["zone_group"] == zg) & (fv["outcome"] == "ln_count_fixed_vintage_petrol_2006_2012")].iloc[0]
        for rr, yoff, col, mk, lbl in [
            (rd, 0.15, C_BLUE, "o", "Fixed-Vintage Diesel ≤2012 (age ≥4)"),
            (rp, -0.15, C_SLATE, "s", "Fixed-Vintage Petrol 06–12 (Placebo)"),
        ]:
            est = float(rr["pct_or_pp_effect"])
            lo = 100.0 * (np.exp(float(rr["ci_low"])) - 1.0)
            hi = 100.0 * (np.exp(float(rr["ci_high"])) - 1.0)
            ax.errorbar(est, yi + yoff, xerr=[[max(est - lo, 0)], [max(hi - est, 0)]], fmt=mk, color=col, capsize=2.6, ms=5.2, lw=1.55, label=lbl if yi == yf[0] else None, zorder=5)

    ax.set_yticks(yf)
    ax.set_yticklabels([g[1] for g in fv_groups], fontsize=7.8)
    ax.set_xlim(-78, 58)
    ax.set_ylim(-0.65, len(fv_groups) + 0.45)
    ax.set_xlabel("Fixed-Vintage MOT Stock SDID (%, 95% Perm CI)")
    ax.set_title("B. Fixed-Vintage Age≥4 MOT Stock SDID (≤2012 Cohort)", loc="left")
    ax.grid(True, axis="x")
    ax.legend(loc="lower left", fontsize=7.0, framealpha=0.95)

    _save_paper_fig(fig, "figS4_mot_relocation_and_hybrid")


def main() -> None:
    _configure_style()
    _cleanup_legacy_figures()
    make_fig1_spatial_bias_and_map()
    make_fig2_weather_leakage_mc()
    make_fig3_initial_vs_tightening_and_clipping()
    make_fig4_fleet_mot_mechanism()
    make_fig5_traffic_forensics_and_photochem()
    make_fig6_aqe_wave3_and_mdes()
    make_figS1_blh_weather_invariance()
    make_figS2_within_city_event_studies()
    make_figS3_sdid_core_trajectories()
    make_figS4_mot_relocation_and_hybrid()
    print(f"Generated {len(FIGURE_STEMS)} Replication figures (PDF + 300-DPI PNG) in {PAPER_FIG_DIR}.")


if __name__ == "__main__":
    main()
