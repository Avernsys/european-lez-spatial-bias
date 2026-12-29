# Spatial Control Bias and Fleet Dynamics in European Low Emission Zones

> **Authors:** Doruk Yalcin, Damla Durukan, Onur Senturk, Elif Eroglu (Avernsys Labs, Avernsys Inc., Palo Alto, CA, USA)
> **DOI:** [10.5281/zenodo.25769346](https://doi.org/10.5281/zenodo.25769346) · **Preprint (Combined):** [`paper/preprint_combined.pdf`](paper/preprint_combined.pdf) · **Separate Files:** [`paper/manuscript.pdf`](paper/manuscript.pdf) · [`paper/online_appendix.pdf`](paper/online_appendix.pdf)
> **Paper Showcase:** [avernsys.com/research/european-lez-spatial-bias](https://avernsys.com/research/european-lez-spatial-bias) · **ResearchGate:** [Publication #420013457](https://www.researchgate.net/publication/420013457_Spatial_Control_Bias_and_Fleet_Dynamics_in_European_Low_Emission_Zones) · **Operational Summary:** [The Dispatch](https://avernsys.com/dispatch/european-low-emission-zones-fleet-impact)
> **License:** Dual [`LICENSE`](LICENSE) (MIT code + ODbL 1.0 strictly isolated OpenStreetMap boundary tables)

Replication code, exported tables, and publication figures for *Spatial Control Bias and Fleet Dynamics in European Low Emission Zones*. All empirical pipelines rely exclusively on open public air-quality, vehicle-registry, traffic, policy-boundary, and US Government Public Domain NASA POWER MERRA-2 meteorological archives.

---

## 1. Environment Setup

Dependencies are declared in [`pyproject.toml`](pyproject.toml) and pinned in [`uv.lock`](uv.lock) (Python $\ge 3.11$, tested on Python `3.12`).

```bash
# Install exact locked environment (core + geo + causal + dev extras)
uv sync --locked --all-extras

# Pin single-threaded BLAS for deterministic execution
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
```

### Meteorology & ODbL Licensing Architecture
- **100% US Government Public Domain Meteorology:** Every air-quality, within-city, cross-city, staggered, Monte Carlo, and photochemistry panel runs on **NASA POWER MERRA-2** daily and hourly reanalysis (`src/weather_power.py`, zero daily BLH NaNs). An optional Copernicus CDS `cdsapi` loader is available behind an explicit opt-in flag for users supplying personal CDS credentials.
- **Strict ODbL 1.0 Collective Database Isolation:** Open-government zone polygons (`outputs/tables/policy_polygons_summary.csv`) and station tags (`outputs/tables/staggered_lez_station_clip_detail.csv`) are strictly separated on disk from the 5 OpenStreetMap ODbL 1.0 fallback polygons (`outputs/tables/policy_polygons_osm_odbl.csv`) and tags (`outputs/tables/staggered_lez_station_osm_tags.csv`), joined strictly in memory at runtime.

---

## 2. End-to-End Replication Order

All modules execute from the repository root using `.venv/bin/python` (or `uv run python`). Raw binary cache checksums are recorded in [`outputs/tables/data_provenance_manifest.csv`](outputs/tables/data_provenance_manifest.csv), and all 85 committed CSV output tables are cataloged and licensed in [`outputs/tables/DATA_LICENSES.md`](outputs/tables/DATA_LICENSES.md).

### Stage A — Policy Polygons, Station Coordinates & Ground AQ/MERRA-2 Ingestion
```bash
.venv/bin/python -m src.fetch_policies
.venv/bin/python -m src.station_coords
.venv/bin/python -m src.ingest_aq_weather
.venv/bin/python -m src.multipollutant_pipeline
.venv/bin/python -m src.london_multiwave
.venv/bin/python -m src.audit_exterior_monitors
```

### Stage B — Pre-Launch Weather Normalization, Within-City Diagnostics, Paris Isolation & Spatial Control Bias
```bash
.venv/bin/python -m src.stage1_dml
.venv/bin/python -m src.donut_did
.venv/bin/python -m src.paris_isolation
.venv/bin/python -m src.multicity_spatial_bias
```

### Stage C — Cross-City Donor SDID, Polygon-Clipped Staggered Panel & 2015–2024 Initial-vs.-Tightening Backfill
```bash
.venv/bin/python -m src.donor_pool_eu
.venv/bin/python -m src.donor_cities_sdid
.venv/bin/python -m src.staggered_lez_sdid
.venv/bin/python -m src.initial_vs_tightening_sdid
```

### Stage D — Administrative Fleet Registries, 300M+ DVSA MOT Panel, Dose-Response, ML Leakage MC & Traffic Audits
```bash
.venv/bin/python -m src.fleet_turnover_sdid
.venv/bin/python -m src.mot_vkt_panel
.venv/bin/python -m src.fleet_dose_response
.venv/bin/python -m src.weather_leakage_mc
.venv/bin/python -m src.traffic_counts
.venv/bin/python -m src.photochemistry_blh
```

### Stage E — Publication Figures & Unit Tests
```bash
# Generate all 10 publication figures (6 main + 4 appendix, vector PDF + 300-DPI PNG in figures/)
.venv/bin/python -m src.make_m3_figures

# Run unit & integration test suite
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 .venv/bin/python -m pytest -q
```

---

## 3. Repository Layout

```text
├── config/                    # City coordinates, policy dates, and pipeline parameters
├── src/                       # Econometric, fleet, MOT, MC, traffic, and figure pipelines
├── tests/                     # Unit and integration tests
├── outputs/tables/            # 85 exported CSV tables, provenance manifest & DATA_LICENSES.md
├── figures/                   # 10 publication vector PDF + 300-DPI PNG figures
├── paper/                     # Compiled PDFs (preprint_combined.pdf, manuscript.pdf, online_appendix.pdf)
├── pyproject.toml             # Python project metadata & dependencies
├── uv.lock                    # Pinned reproducible dependency lockfile
└── LICENSE                    # Dual MIT (code) + ODbL 1.0 (isolated OSM-derived boundary tables)
```
