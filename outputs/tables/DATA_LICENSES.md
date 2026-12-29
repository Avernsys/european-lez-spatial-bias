# Output Table License Manifest & ODbL / Open-Government / Public-Domain Provenance

This manifest catalogs **100% of all 85 CSV tables** in `outputs/tables/` (rebuilt centrally by `scripts/build_provenance_manifest.py`), cleanly organized into:
- **Part A — Active Replication Tables (85 CSVs):** Outputs powering the main paper and online appendix (100% Public Domain NASA POWER MERRA-2 meteorology, exact Open-Gov vs. isolated ODbL 1.0 policy polygons and station tags, multi-city AQ ground monitors, within-city Donut DiD & Paris hourly falsification, 17-episode / 14-city spatial control bias closure, cross-city SDID & Outer London spillover audit, polygon-clipped staggered European LEZ/CAZ SDID & MC-NNM, ratified 2016–2020 & `<=2025-12-31` checks, forensic UK DfT traffic audit, administrative fleet/MOT panels, 2015–2024 initial-vs.-tightening & keyless OGL v3.0 AirQualityEngland audits, and ML de-weathering leakage Monte Carlo).

## Licensing & Meteorology Provenance Safeguards

1. **ODbL 1.0 Collective Database Boundary:** To strictly prevent **ODbL 1.0** share-alike contamination of **CC-BY 4.0 / OGL / Licence Ouverte / CC0 / US Gov Public Domain** open-government tables (ODbL §4.4 Collective Database boundary), every OpenStreetMap-derived table is strictly isolated on disk:
   - Isolated ODbL 1.0 tables (Section A.1b): `policy_polygons_osm_odbl.csv` and `staggered_lez_station_osm_tags.csv` (joined strictly in memory at runtime via `src/fetch_policies.py:load_all_policy_polygons()` and `src/station_coords.py:load_all_station_polygon_tags()`).
2. **100% Commercial-Safe Public Domain Meteorology:** Every panel uses **NASA Langley Research Center (LaRC) POWER MERRA-2 / CERES** daily and hourly reanalysis (`src/weather_power.py`, **US Government Public Domain**, 17 U.S.C. § 105; 0 daily BLH NaNs across all 3-city panels). An optional user-configured Copernicus CDS `cdsapi` backend remains available behind `--weather-backend cds-era5` for users supplying their own `~/.cdsapirc`.

---

## Part A — Active Replication Tables (85 CSVs)

### A.1 Policy Polygons (Open-Gov), Station Inventories, Sample Flow & Provenance Metadata (11 CSVs)

| Output Table | License | Upstream Sources & Attribution | Collective DB Class |
| :--- | :--- | :--- | :--- |
| `audit_station_disclosures.csv` | **OGL / LO v2.0 / CC-BY 4.0 / CC0** | Station-level QA audit disclosures (dropouts, sensor masks, border-straddling distances, Amsterdam `<=2024-12-31` truncation) | Audit Metadata |
| `data_coverage_summary.csv` | **OGL / LO v2.0 / CC-BY 4.0 / CC0 / US Gov Public Domain** | Aggregate coverage summary of `station_inventory.csv` + NASA POWER MERRA-2 meteorology (US Gov Public Domain; 0 daily BLH NaNs) | Non-OSM Collective Member |
| `data_provenance_manifest.csv` | **MIT / Provenance Metadata** | SHA-256 checksums, byte sizes, UTC retrieval timestamps, sources, and licenses for git-ignored binary caches (100% Public Domain MERRA-2) | Provenance Metadata |
| `exterior_monitor_ceiling_audit.csv` | **OGL v3.0 / OGL v2.0 / LO v2.0 / CC-BY 4.0 / CC0 / US Gov Public Domain** | DEFRA UK-AIR SOS & AURN (OGL v3.0), Imperial ERG LondonAir (OGL v2.0), LCSQA/EEA (LO v2.0 / CC-BY 4.0), RIVM Luchtmeetnet (CC0 1.0) + NASA POWER MERRA-2 | Non-OSM Collective Member |
| `london_aqe_reference_wave3_audit.csv` | **OGL v3.0 / US Gov Public Domain** | Keyless AirQualityEngland (AQE) continuous EU-equivalent chemiluminescence monitors (`~is_sensor`, `>250 m` LAQN deduplicated, `KUT004–006` continuity verified) + NASA POWER MERRA-2 | Non-OSM Collective Member |
| `policy_polygons_summary.csv` | **OGL v2.0 / OGL v3.0 / LO v2.0 / CC0 1.0 / CC-BY 4.0 (100% Open-Gov)** | GLA/TfL ULEZ W1–W3 (OGL v2.0), WECA Bath/Bristol, Birmingham, Bradford, Cleaner Air Portsmouth (OGL v3.0), Ville de Paris & Lyon BNZFE (LO v2.0), Brussels Mobility (CC0 1.0), Antwerp/Ghent (Flemish Open Data), Ayuntamiento de Madrid Central & Almendra 7-District (CC-BY 4.0), Gemeente Amsterdam (CC0 1.0) — zero OSM geometries | Non-OSM Collective Member (Open-Gov Polygons) |
| `sample_flow_reconciliation.csv` | **OGL / LO v2.0 / CC-BY 4.0 / CC0 / US Gov Public Domain** | Unified station and donor-city count reconciliation across study panels | Audit Metadata |
| `staggered_lez_non_aurn_audit.csv` | **OGL v3.0 (UK-AIR AQE / LMAM / SAQN)** | Audit of continuous chemiluminescence non-AURN local-authority UK monitors (`~is_sensor`, `>250 m` AURN deduplication, strictly separate from baseline AURN regressions) | Non-OSM Collective Member |
| `staggered_lez_polygon_clip_audit.csv` | **OGL / LO v2.0 / CC-BY 4.0 / CC0 / MIT** | Aggregate zone-level inside vs. exterior monitor count audit (`zero_inside_flag` for Bath CAZ `BHA4` at `+9.52 m`, roadside/background composition shift) | Audit Metadata |
| `staggered_lez_station_clip_detail.csv` | **OGL v2.0 / OGL v3.0 / LO v2.0 / CC-BY 4.0 / CC0 1.0 (100% Open-Gov)** | Signed metric station distances & ring classifications strictly against Open-Gov polygons (`station_coords.py`: UK AURN/LAQN/AQE/LMAM, FR LCSQA, BE IRCEL-CELINE, ES Ayuntamiento de Madrid, NL RIVM) | Non-OSM Collective Member (Open-Gov Station Tags) |
| `station_inventory.csv` | **OGL v2.0 / LO v2.0 / CC-BY 4.0 / CC0 1.0** | Imperial ERG LondonAir LAQN (OGL v2.0), LCSQA-INERIS (LO v2.0), EEA (CC-BY 4.0), RIVM Luchtmeetnet (CC0 1.0) | Non-OSM Collective Member |

### A.1b Isolated ODbL 1.0 Policy Polygon & Station Tag Tables (ODbL §4.4 Collective Database) (2 CSVs)

| Output Table | License | Upstream Sources & Attribution | Collective DB Class |
| :--- | :--- | :--- | :--- |
| `policy_polygons_osm_odbl.csv` | **ODbL 1.0** | `© OpenStreetMap contributors` via Geofabrik regional PBFs: Paris A86 (`rel 9979634`), Sheffield (`rel 16389126`), Glasgow (`rel 17878889`), Tyneside (`way 1338896773`), Madrid M-30 (`rel 5518772`); joined strictly in memory via `load_all_policy_polygons()` | OSM Derivative Database (ODbL 1.0 Isolated) |
| `staggered_lez_station_osm_tags.csv` | **ODbL 1.0** | Signed metric station distances & ring classifications against ODbL 1.0 OSM-derived polygons (`paris_a86_full`, `paris_a86_annulus`, `caz_sheffield`, `lez_glasgow`, `caz_tyneside`, `lez_madrid`); joined strictly in memory via `load_all_station_polygon_tags()` | OSM Derivative Database (ODbL 1.0 Isolated) |

### A.2 Stage 1 Weather Normalization, Within-City Donut DiD, Spatial Bias & Paris Isolation (100% MERRA-2) (18 CSVs)

| Output Table | License | Upstream Sources & Attribution | Collective DB Class |
| :--- | :--- | :--- | :--- |
| `amsterdam_weather_extrapolation_check.csv` | **CC0 1.0 / US Gov Public Domain** | Amsterdam 9-month (`Jan–Sep 2019`) pre-announcement weather-model extrapolation audit (LightGBM vs. Linear Ridge & B-Spline Ridge on NASA POWER MERRA-2) | Statistical Output |
| `anticipation_split.csv` | **OGL / LO v2.0 / CC-BY 4.0 / CC0 / US Gov Public Domain** | Aggregate anticipation vs. post-enforcement within-city TWFE DiD estimates (NASA POWER MERRA-2) | Statistical Output |
| `blh_weather_invariance.csv` | **OGL / LO v2.0 / CC0 / US Gov Public Domain** | Stage 1 & Donut DiD invariance adding 100%-complete 2018–2025 NASA POWER MERRA-2 hypsometric BLH & diurnal wind persistence R (0 daily BLH NaNs) | Statistical Output |
| `donut_mde_summary.csv` | **OGL / LO v2.0 / CC-BY 4.0 / CC0 / US Gov Public Domain** | 80%-power exterior Minimum Detectable Effects across 0–2 km and 0–4 km rings (NASA POWER MERRA-2) | Statistical Output |
| `donut_sweep.csv` | **OGL / LO v2.0 / CC-BY 4.0 / CC0 / US Gov Public Domain** | Aggregate 3-city Donut-ring TWFE DiD estimates (Stage 1 weather-normalized AQ panel on NASA POWER MERRA-2) | Statistical Output |
| `event_study.csv` | **OGL / LO v2.0 / CC-BY 4.0 / CC0 / US Gov Public Domain** | Aggregate quarterly within-city event-study leads/lags & pre-trend F-tests (NASA POWER MERRA-2) | Statistical Output |
| `london_attrition_sensitivity.csv` | **OGL v2.0 / US Gov Public Domain** | Aggregate London within-city DiD & Donut estimates dropping 9 right-censored monitors (NASA POWER MERRA-2) | Statistical Output |
| `mechanisms.csv` | **OGL / LO v2.0 / CC-BY 4.0 / CC0 / US Gov Public Domain** | Aggregate traffic/background & weekday/Sunday DDD within-city estimates (NASA POWER MERRA-2) | Statistical Output |
| `multipollutant_donut_did.csv` | **OGL / LO v2.0 / CC-BY 4.0 / CC0 / US Gov Public Domain** | 3-city 5-pollutant Donut-ring TWFE DiD estimates (NASA POWER MERRA-2) | Statistical Output |
| `multipollutant_event_study.csv` | **OGL / LO v2.0 / CC-BY 4.0 / CC0 / US Gov Public Domain** | 3-city 5-pollutant quarterly event-study pre-trend F-tests (NASA POWER MERRA-2) | Statistical Output |
| `multipollutant_site_type_split.csv` | **OGL / LO v2.0 / CC-BY 4.0 / CC0 / US Gov Public Domain** | 3-city 5-pollutant roadside/kerbside vs. urban background splits (NASA POWER MERRA-2) | Statistical Output |
| `multipollutant_stage1_summary.csv` | **OGL / LO v2.0 / CC-BY 4.0 / CC0 / US Gov Public Domain** | 3-city 5-pollutant Stage 1 summaries (`NO2`, `NOx`, `NO`, `PM2.5`, `PM10`; NASA POWER MERRA-2) | Statistical Output |
| `paris_isolation_hourly.csv` | **LO v2.0 / CC-BY 4.0 / US Gov Public Domain** | Paris DST-aware hourly Mon–Fri 08:00–20:00 active vs. exempt falsification DDD (LCSQA/EEA + NASA POWER MERRA-2) | Statistical Output |
| `paris_isolation_spatial.csv` | **LO v2.0 / CC-BY 4.0 / US Gov Public Domain** | Paris *intra-muros* vs. *Petite Couronne* spatial DiD contrasts (LCSQA/EEA + NASA POWER MERRA-2) | Statistical Output |
| `photochem_ox_o3_did.csv` | **OGL / LO v2.0 / CC-BY 4.0 / CC0 / US Gov Public Domain** | Molar NO2, NO, O3, and total oxidant Ox within-city DiD diagnostics (100% NASA POWER MERRA-2 across London multi-wave & 3-city panels) | Statistical Output |
| `placebos.csv` | **OGL / LO v2.0 / CC-BY 4.0 / CC0 / US Gov Public Domain** | Aggregate fake-date pre-enforcement & strict pre-announcement within-city placebo DiD estimates (NASA POWER MERRA-2) | Statistical Output |
| `spatial_control_bias_multicity.csv` | **OGL / LO v2.0 / CC-BY 4.0 / CC0 / US Gov Public Domain** | Multi-city paired Local Donut DiD vs. External SDID & exact Proposition 1 accounting closure (`<=1e-12`) across 17 episodes / 14 European cities (Madrid `<=2023-12-31`) | Statistical Output |
| `stage1_station_effects.csv` | **OGL / LO v2.0 / CC-BY 4.0 / CC0 / US Gov Public Domain** | Stage 1 pre-launch GBDT station effects on 3-city AQ panel + NASA POWER MERRA-2 (0 daily BLH NaNs) | Non-OSM Collective Member |

### A.3 London 3-Wave Multi-Pollutant Panel & Verified Official TfL Compliance Context (6 CSVs)

| Output Table | License | Upstream Sources & Attribution | Collective DB Class |
| :--- | :--- | :--- | :--- |
| `london_multiwave_audit_exclusion_sensitivity.csv` | **OGL v2.0 / OGL v3.0 / US Gov Public Domain** | Sensitivity of London 3-wave DiD to retaining vs. excluding 3 audited dropout stations (`CD1`, `CR7`, `WA9`) | Statistical Output |
| `london_multiwave_compliance.csv` | **OGL v2.0 / OGL v3.0 / US Gov Public Domain** | Verified official GLA/TfL descriptive compliance trajectory paired with London multi-wave DiD | Statistical Output |
| `london_multiwave_did.csv` | **OGL v2.0 / OGL v3.0 / US Gov Public Domain** | 3-wave London multi-pollutant & site-type TWFE DiD estimates with Webb WCR & Conley–Taber inference (NASA POWER MERRA-2) | Statistical Output |
| `london_multiwave_event_study.csv` | **OGL v2.0 / OGL v3.0 / US Gov Public Domain** | 3-wave London quarterly event-study leads/lags & pre-trend F-tests (NASA POWER MERRA-2) | Statistical Output |
| `london_multiwave_stations.csv` | **OGL v2.0 / OGL v3.0 / US Gov Public Domain** | Extended 2018–2025 London LAQN (OGL v2.0), co-located DEFRA AURN PM (OGL v3.0), GLA 2019/2021/2023 ULEZ polygons (OGL v2.0), NASA POWER MERRA-2 | Non-OSM Collective Member |
| `outer_london_wave2_compliance.csv` | **OGL v2.0 / OGL v3.0** | Verified official GLA/TfL Outer London descriptive compliance trajectory during Wave 2 | Non-OSM Collective Member |

### A.4 Cross-City Donor SDID, Outer London Spillover & Multipollutant / O3–Ox SDID (14 CSVs)

| Output Table | License | Upstream Sources & Attribution | Collective DB Class |
| :--- | :--- | :--- | :--- |
| `donor_city_inventory.csv` | **OGL v3.0 / CC-BY 4.0 / CC0 / US Gov Public Domain** | 41 national non-LEZ donor cities (UK DEFRA AURN, French EEA, Dutch EEA/RIVM) + NASA POWER MERRA-2 | Non-OSM Collective Member |
| `london_wave2_contrast_matrix.csv` | **OGL v2.0 / OGL v3.0 / CC-BY 4.0 / US Gov Public Domain** | Direct contrast matrix comparing within-city London Wave 2 DiD against cross-city UK and Pan-EU SDID | Statistical Output |
| `london_wave_comparison_tests.csv` | **OGL v2.0 / OGL v3.0 / CC-BY 4.0 / US Gov Public Domain** | Formal cross-wave equality & pairwise contrast tests across London Waves 1–3 accounting for shared-donor covariance | Statistical Output |
| `outer_london_wave2_external_sdid.csv` | **OGL v2.0 / OGL v3.0 / CC-BY 4.0 / US Gov Public Domain** | Outer London Wave 2 spillover audit against external UK & Pan-EU non-LEZ donor cities (NASA POWER MERRA-2) | Statistical Output |
| `sdid_covariate_balance.csv` | **OGL / CC-BY 4.0 / CC0 / US Gov Public Domain** | Pre-treatment covariate balance diagnostics (baseline NO2, population density, latitude, MERRA-2 temperature, OxCGRT CC-BY 4.0) | Statistical Output |
| `sdid_cross_city_results.csv` | **OGL / CC-BY 4.0 / CC0 / US Gov Public Domain** | Primary cross-city SDID estimates (`NO2`, `NOx`, `NO`, `PM2.5`, `PM10`) with Ferman–Pinto permutation, conformal & HonestDiD diagnostics (NASA POWER MERRA-2) | Statistical Output |
| `sdid_donor_inventory_eu.csv` | **OGL v3.0 / CC-BY 4.0 / CC0 / US Gov Public Domain** | 69 purified pan-European urban non-LEZ donor cities across 18 core countries (76 across 21 countries with WN-EU additions) + NASA POWER MERRA-2 | Non-OSM Collective Member |
| `sdid_donor_inventory_western_eu.csv` | **OGL v3.0 / CC-BY 4.0 / CC0 / US Gov Public Domain** | 46 Western/Northern-European comparable-regime urban non-LEZ donor cities + NASA POWER MERRA-2 | Non-OSM Collective Member |
| `sdid_donor_weights.csv` | **OGL / CC-BY 4.0 / CC0 / US Gov Public Domain** | Simplex SDID unit weights across national and pan-European non-LEZ donor cities | Statistical Output |
| `sdid_event_study.csv` | **OGL / CC-BY 4.0 / CC0 / US Gov Public Domain** | Monthly treated vs. synthetic counterfactual trajectories & ridge-regularized SDID time weights | Statistical Output |
| `sdid_honestdid_bounds.csv` | **OGL / CC-BY 4.0 / CC0 / US Gov Public Domain** | Rambachan–Roth (2023) HonestDiD relative-magnitude sensitivity grids & breakdown thresholds | Statistical Output |
| `sdid_intime_placebos.csv` | **OGL / CC-BY 4.0 / CC0 / US Gov Public Domain** | 30 leakage-free pre-enforcement in-time backdated SDID placebos (strictly pre-cutoff Stage 1 refits, NASA POWER MERRA-2) | Statistical Output |
| `sdid_o3_ox_results.csv` | **OGL / CC-BY 4.0 / CC0 / US Gov Public Domain** | Cross-city SDID estimates for molar O3 and total oxidant Ox = NO2 + O3 (NASA POWER MERRA-2) | Statistical Output |
| `sdid_western_eu_and_covariate_results.csv` | **OGL / CC-BY 4.0 / CC0 / US Gov Public Domain** | 46-city Western/Northern-EU and pre-treatment covariate-matched/weighted SDID sensitivities (NASA POWER MERRA-2 + OxCGRT) | Statistical Output |

### A.5 Polygon-Clipped Staggered European LEZ/CAZ Panel (SDID & MC-NNM) & 2015–2024 Initial-vs.-Tightening (13 CSVs)

| Output Table | License | Upstream Sources & Attribution | Collective DB Class |
| :--- | :--- | :--- | :--- |
| `donor_inventory_2015_2024.csv` | **OGL v3.0 / CC-BY 4.0 / CC0 / US Gov Public Domain** | Audited 2015–2024 pure non-LEZ European urban donor inventory with explicit 2015–2019 donor-purity blocklist | Non-OSM Collective Member |
| `initial_vs_tightening_event_study.csv` | **OGL / LO v2.0 / CC-BY 4.0 / CC0 / US Gov Public Domain** | Dynamic event-time trajectories comparing Early Initial Launches (2017–2019) against Mature Tightenings (2020–2023) | Statistical Output |
| `initial_vs_tightening_paired_tests.csv` | **OGL / LO v2.0 / CC-BY 4.0 / CC0 / US Gov Public Domain** | Shared-donor matched-calendar paired permutation (`B=1,000`), exact sign-flip, same-footprint pair, and Tier 1 vs. Tier 3 tests with BH-FDR q-values | Statistical Output |
| `initial_vs_tightening_zone_estimates.csv` | **OGL / LO v2.0 / CC-BY 4.0 / CC0 / US Gov Public Domain** | Polygon-clipped 2015–2024 3-tier Initial Launches vs. Mature Tightenings zone SDID estimates (Pan-EU, Western/Northern-EU geographic restriction, and de-COVID; Madrid `<=2023-12-31`) | Statistical Output |
| `staggered_lez_dilution_wedge.csv` | **OGL / LO v2.0 / CC-BY 4.0 / CC0 / US Gov Public Domain** | Direct city-wide vs. polygon-clipped (`inside_polygon`, `inside_plus_50m_border`) dilution-wedge audit across zones and pooled cohorts | Statistical Output |
| `staggered_lez_enforcement_decomposition.csv` | **OGL / LO v2.0 / CC-BY 4.0 / CC0 / US Gov Public Domain** | Regional enforcement decomposition across all 3 `spatial_scope`s (UK ANPR vs. Continental ANPR vs. manual-sticker LEZs) | Statistical Output |
| `staggered_lez_event_study.csv` | **OGL / LO v2.0 / CC-BY 4.0 / CC0 / US Gov Public Domain** | Event-time dynamic trajectories for pooled staggered European cohort SDID & MC-NNM across all 3 `spatial_scope`s | Statistical Output |
| `staggered_lez_leave_one_out.csv` | **OGL / LO v2.0 / CC-BY 4.0 / CC0 / US Gov Public Domain** | Leave-one-zone-out sensitivity checks across staggered European LEZ/CAZ subgroups and all 3 `spatial_scope`s | Statistical Output |
| `staggered_lez_mc_all_24_rows.csv` | **OGL / LO v2.0 / CC-BY 4.0 / CC0 / US Gov Public Domain** | Complete nuclear-norm Matrix Completion (MC-NNM) companion output across 7 subgroups, 2 pools, 2 pollutants, and 3 `spatial_scope`s | Statistical Output |
| `staggered_lez_pooled_results.csv` | **OGL / LO v2.0 / CC-BY 4.0 / CC0 / US Gov Public Domain** | Pooled staggered cohort SDID & MC-NNM estimates across all 3 `spatial_scope`s (UK vs. Continental EU, Pan-EU & WN-EU pools, stratified permutation) | Statistical Output |
| `staggered_lez_zone_estimates.csv` | **OGL / LO v2.0 / CC-BY 4.0 / CC0 / US Gov Public Domain** | Per-zone cross-city SDID estimates across all 19 European LEZ/CAZ episodes and 3 `spatial_scope`s (Madrid `<=2023-12-31`) | Statistical Output |
| `staggered_lez_zone_inventory.csv` | **OGL v2.0 / OGL v3.0 / LO v2.0 / CC-BY 4.0 / CC0 / US Gov Public Domain** | Inventory of all 19 audited European LEZ/CAZ episodes with exact inside-polygon vs. city-wide monitor counts (LAQN, DEFRA AURN, EEA, RIVM + MERRA-2) | Non-OSM Collective Member |
| `staggered_uk_decomposition_and_all9.csv` | **OGL v2.0 / OGL v3.0 / LO v2.0 / CC-BY 4.0 / CC0 / US Gov Public Domain** | Multi-scope UK 8→5 attrition audit, domestic UK staggered SDID, Pan-EU/WN-EU All-9 UK & All-16 sensitivity, and Table IV BH-FDR q-values | Statistical Output |

### A.6 Ratified 2016–2020 Wave 1 Pre-Announcement & Ratified <=2025-12-31 Temporal Checks (3 CSVs)

| Output Table | License | Upstream Sources & Attribution | Collective DB Class |
| :--- | :--- | :--- | :--- |
| `ratified_temporal_checks_2025.csv` | **OGL v2.0 / OGL v3.0 / LO v2.0 / CC-BY 4.0 / US Gov Public Domain** | Strictly ratified (`<=2025-12-31`, zero provisional 2026 rows) temporal check rows: London Wave 3 2023–2025 & Paris Crit'Air 3 zero-fine 2025 (NASA POWER MERRA-2) | Statistical Output |
| `wave1_anticipation_2016_2020.csv` | **OGL v2.0 / OGL v3.0 / CC-BY 4.0 / US Gov Public Domain** | Ratified 2016–2020 Central London Wave 1 pre-announcement & cumulative SDID / within-city DiD (NASA POWER MERRA-2; zero 2026 rows) | Statistical Output |
| `wave1_anticipation_event_study_2016_2020.csv` | **OGL v2.0 / OGL v3.0 / CC-BY 4.0 / US Gov Public Domain** | Ratified 2016–2020 quarterly event-study trajectories for Central London Wave 1 anticipation (NASA POWER MERRA-2) | Statistical Output |

### A.7 Forensic UK DfT Traffic Count Audit & Administrative Fleet / MOT Mechanism (15 CSVs)

| Output Table | License | Upstream Sources & Attribution | Collective DB Class |
| :--- | :--- | :--- | :--- |
| `compliance_saturation_dose_response.csv` | **OGL v3.0 / LO v2.0 / CC0 / MIT** | Verified-only polygon-clipped compliance-saturation dose-response panel (zero proxy fleets, zero `conv_fallback`, strictly `inside_polygon`) | Statistical Output |
| `compliance_saturation_metaregression.csv` | **MIT / Statistical Output** | Reduced-form cross-city compliance triangulation (DL-WLS + HC3 OLS + test-inverted Webb 6-pt wild bootstrap `B=4,999` + LOO dropping London W1 & all London waves) | Statistical Output |
| `fleet_compliance_provenance.csv` | **MIT / Provenance Audit** | Zone-by-zone provenance ledger documenting 14 verified open-registry zones and 5 `excluded_no_open_registry` zones (zero proxies, zero `conv_fallback`) | Audit Metadata |
| `fleet_donor_sutva_test.csv` | **OGL v3.0** | Donor SUTVA pre-trend-matched fleet turnover test & 80% MDE across 16 GB AQ donor LAs vs. purified GB controls | Statistical Output |
| `fleet_turnover_fr_sdes_sdid.csv` | **Licence Ouverte v2.0** | France SDES DiDo (`PARC_2011..2024`, `Particulier`) Crit'Air SDID for Paris Intra-Muros, Paris A86 (`2019-07 CA5+NC` vs. `2021-06 CA4-ONLY`), Lyon, and non-ZFE urban donors | Statistical Output |
| `fleet_turnover_uk_event_study.csv` | **OGL v3.0** | Quarterly UK administrative fleet stock & YoY velocity event studies for London rings and UK CAZs | Statistical Output |
| `fleet_turnover_uk_sdid.csv` | **OGL v3.0** | UK DfT `VEH0105`/`VEH0142` Private-keepership quarterly fleet stock level & YoY velocity SDID across Pure-Inner-W2, Pure-Outer-9, commuter ring, and UK CAZs (exact K-distinct-donor FP permutation for pooled CAZs) | Statistical Output |
| `london_multiwave_traffic_dft.csv` | **OGL v3.0 / OGL v2.0** | 3-wave 2018–2025 London UK DfT AADF FE-PPML shifts across GLA ULEZ rings & external regional UK controls | Statistical Output |
| `mot_relocation_sutva_matrix.csv` | **OGL v3.0** | DVSA Open MOT longitudinal `vehicle_id` origin→destination relocation SUTVA matrix separating GB scrappage vs. London/CAZ→Donor export | Statistical Output |
| `mot_vehicle_id_continuity_audit.csv` | **OGL v3.0** | DVSA Open MOT Gate-0 consecutive-year `vehicle_id` overlap & linkage-regime audit (`2016–2024`) | Audit Metadata |
| `mot_vkt_survival_ddd.csv` | **OGL v3.0** | DVSA Open MOT cell-weighted DDD on `ln(annual_vkt_miles)` & 18-month survival (test-inverted Webb WCR 95% CIs) + fixed-vintage `age>=4` log-count SDID & spatially aligned hybrid MOT/VEH0105 share | Statistical Output |
| `traffic_continuous_split_audit.csv` | **OGL v3.0 / OGL v2.0** | Continuity audit splitting UK DfT automatic links into continuous-automatic vs. gap-year links & external regional controls | Statistical Output |
| `traffic_dft_gap_year_metadata_audit.csv` | **OGL v3.0** | UK DfT count-method metadata audit documenting gap-year manual re-benchmarking breaks across London, East, and South East regions | Statistical Output |
| `traffic_dft_reclassification_audit.csv` | **OGL v3.0** | Forensic 2023→2024 UK DfT year-over-year audit exposing the `-41.66%` manual 2-axle rigid HGV reclassification artifact vs. `-0.08%` automatic | Statistical Output |
| `traffic_triangulation.csv` | **OGL v3.0 / LO v2.0 / CC0** | UK DfT Road Traffic Counts AADF (OGL v3.0) + Paris (`opendata.paris.fr`, LO v2.0) / Amsterdam NDW status logs | Non-OSM Collective Member |

### A.8 ML De-Weathering Leakage Monte Carlo & Literature Reconciliation (3 CSVs)

| Output Table | License | Upstream Sources & Attribution | Collective DB Class |
| :--- | :--- | :--- | :--- |
| `published_ulez_estimates_si.csv` | **MIT / Literature Synthesis Metadata** | Structured SI comparison of 13 published London ULEZ, 2008 LEZ, and UK CAZ evaluation rows against matched study estimates | Literature Synthesis |
| `weather_leakage_mc_horizon_grid.csv` | **OGL / CC-BY 4.0 / CC0 / US Gov Public Domain / MIT** | Horizon (`1–24 mo`) and pre-window truncation (`9–36 mo`) grid for ML de-weathering leakage, attenuation, and winter extrapolation | Statistical Output |
| `weather_leakage_mc_summary.csv` | **OGL / CC-BY 4.0 / CC0 / US Gov Public Domain / MIT** | Semi-synthetic Monte Carlo benchmark (`B=200`, 106 untreated stations / 51 European cities, MERRA-2) across all 7 ML/DML weather-normalization estimators + `no_doy` & `covid_free_subset` | Statistical Output |
