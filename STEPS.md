# Research Progress & Home PC Handoff Guide (`STEPS.md`)

**Project:** Solar-Powered Irrigation and Groundwater Sustainability in Northwest Bangladesh (High Barind Tract)  
**Target Venue:** Frontiers Research Topic — *Sustainable Water Resource Management and Climate Resilience in Developing Regions* (Submission deadline: **15 March 2027**)  
**Last Updated:** 2026-12-13  

---

## 1. Quick Status Overview

| Methodology Step (from `Plan (1).pdf`) | Status | Key Script / Output |
|---|---|---|
| **Step 1:** Study area, data audit & public datasets | **Done** | 3 Barind sites in `configs/barind_sites.yaml`; Jameel et al. (2022) + MacDonald et al. (2016) + Copernicus DEM |
| **Step 2:** Climate & Boro crop-water demand | **Done** | `src/climate.py`, `src/cropwater.py`, `data/processed/godagari_boro_demand_2001_2024.csv` |
| **Step 3:** Solar-pump engineering model (Zuffinetti physics) | **Done** | `references/zuffinetti2026/`, `src/barind_pilot.py`, `data/processed/godagari_pilot_2024_results.csv` |
| **Step 4:** Groundwater depth & abstraction scenarios | **Done** | `data/processed/barind_3sites_monthly_dtw.csv` + `low/medium/high_stress` in `configs/godagari_baseline.yaml` |
| **Coupled Simulator:** PV + Pump + Theis + Tank + Crop + Cap + Cost | **Done** | `src/simulator.py`, `data/processed/godagari_coupled_sweep.csv` |
| **Step 5:** LHS simulation dataset (3 sites × 13 years) | **Done** | `src/generate_dataset.py`, `data/processed/barind_lhs_dataset.csv` (`1,950` runs) |
| **Step 6:** ML surrogates (RF, MLP, XGBoost, PhysicsXGB) & SHAP | **Done** | `src/train_surrogate.py`, `models/*.joblib`, `data/processed/surrogate_metrics.csv`, `figures/*.png` |
| **Step 7:** Multiobjective optimization (`pymoo` NSGA-II) | **Done** | `src/optimize.py`, `data/processed/pareto_fronts_3sites_2006.csv`, `pareto_knee_designs.csv`, `figures/pareto_fronts_3sites.png`, `surrogate_vs_physics_nsga2.png` |
| **Step 8:** Climate resilience, sensitivity & uncertainty analysis | **Done** | `src/robustness.py`, `data/processed/climate_robustness_13yrs.csv`, `sensitivity_analysis.csv`, `figures/climate_robustness_13yrs.png`, `sensitivity_tornado.png` |
| **Step 9:** Manuscript writing, figures & Frontiers submission | **Draft ready** | `paper/manuscript_draft.md`, `docs/assumptions_log.md`, `docs/literature_gap_table.md` (format & review before 15 March 2027) |

---

## 2. Setting Up on Your Home PC

If you copy or clone this folder (`version-1/`) to your home PC, `.venv/` is machine-specific and should be recreated:

```bash
cd /path/to/version-1
python3 -m venv .venv
source .venv/bin/activate
pip install pandas openpyxl pyshp rasterio shapely pvlib scipy pyyaml scikit-learn xgboost shap matplotlib
# For Step 7 (next phase), also install:
pip install pymoo
```

> **Note on data portability:** All raw downloads (`data/raw/`), extracted Zuffinetti reference code (`references/zuffinetti2026/`, only `5.8 MB` out of the `19.7 GB` Zenodo zip), and cached weather files (`data/processed/hourly_cache/*.pkl`) are already saved locally inside `version-1/`. Once `.venv` is created, everything runs offline without re-downloading anything.

---

## 3. Repository Structure & File Inventory

```text
version-1/
├── Plan (1).pdf                          # Original research plan
├── STEPS.md                              # This progress & handoff file
├── configs/
│   ├── godagari_baseline.yaml            # Aquifer, PV/pump, Boro crop, GW scenario & cost parameters
│   └── barind_sites.yaml                 # 3 High Barind sites + train/test year splits
├── data/
│   ├── raw/
│   │   ├── climate/                      # NASA POWER daily (2001-2024) & hourly JSONs
│   │   └── groundwater_jameel2022/       # BWDB mean monthly levels (2000-2014) from HydroShare
│   └── processed/
│       ├── hourly_cache/                 # 39 pickled hourly POA + T2M files (3 sites × 13 years)
│       ├── daily_<site>_2001_2024.pkl    # Daily weather + FAO-56 ET0 for each site
│       ├── gt8134029_monthly_dtw.csv     # Godagari monthly depth-to-water
│       ├── barind_3sites_monthly_dtw.csv # Monthly depth-to-water for all 3 sites
│       ├── godagari_boro_demand_2001_2024.csv
│       ├── barind_3sites_boro_demand.csv
│       ├── godagari_pilot_2024_results.csv
│   │   ├── godagari_coupled_sweep.csv
│   │   ├── barind_lhs_dataset.csv        # 1,950 LHS seasonal simulations (1,500 train / 450 test)
│   │   ├── surrogate_metrics.csv         # Held-out 2022-2024 MAE, RMSE, R2, NRMSE, speed-up
│   │   ├── shap_importance.csv           # SHAP feature importance shares
│   │   ├── pareto_fronts_3sites_2006.csv # Physics-verified Pareto fronts (3 sites × 3 GW scenarios)
│   │   ├── pareto_knee_designs.csv       # Balanced high-reliability knee designs
│   │   ├── benchmark_physics_nsga2_front.csv # Direct physics-only NSGA-II benchmark front
│       ├── climate_robustness_13yrs.csv  # 13-year climate stress test across 3 sites
│       ├── sensitivity_analysis.csv      # OAT hydrogeological, pump, crop & cost sensitivity
│       └── awd_and_pumpcurve_comparison.csv # Safe AWD & part-load VFD pump curve results
├── docs/
│   ├── assumptions_log.md                # Full parameter provenance & units table
│   └── literature_gap_table.md           # Comparison against References 1-5
├── paper/
│   └── manuscript_draft.md               # Complete structured Frontiers manuscript draft
├── models/
│   ├── physics_xgb_<target>.joblib       # Monotonic-constrained XGBoost surrogates
│   └── best_<target>.joblib              # Best unconstrained models (RF / MLP / XGBoost)
├── figures/
│   ├── surrogate_parity_2022_2024.png    # 4-panel parity plot on held-out years
│   ├── shap_reliability.png              # SHAP summary for irrigation reliability
│   ├── shap_unmet_m3.png                 # SHAP summary for unmet demand
│   ├── shap_pumped_m3.png                # SHAP summary for seasonal groundwater pumped
│   ├── pareto_fronts_3sites.png          # 3-site cost/ha vs reliability Pareto fronts
│   ├── surrogate_vs_physics_nsga2.png    # Surrogate vs direct physics NSGA-II comparison
│   ├── climate_robustness_13yrs.png      # 13-year dry/normal/wet reliability boxplots
│   ├── sensitivity_tornado.png           # Reliability sensitivity tornado chart
│   └── awd_and_pumpcurve_impact.png      # Safe AWD & part-load curve reliability chart
├── references/
│   └── zuffinetti2026/                   # Extracted physics code + IGB/BD aquifer shapefiles (Zenodo 17961240)
└── src/
    ├── climate.py                        # NASA POWER daily & hourly loader + pvlib POA conversion
    ├── cropwater.py                      # FAO-56 Penman-Monteith ET0 & Boro paddy water balance
    ├── barind_pilot.py                   # Direct wrapper calling Zuffinetti's original Theis()
    ├── prepare_multisite_data.py         # Builds 3-site DTW & downloads/caches 39 hourly datasets
    ├── simulator.py                      # Fast coupled hourly PV-pump-Theis-tank-crop-cap simulator
    ├── generate_dataset.py               # Parallel Latin Hypercube Sampling (1,950 simulations)
    ├── train_surrogate.py                # Trains RF, MLP, XGBoost, PhysicsXGB + SHAP + parity plots
    ├── optimize.py                       # Surrogate NSGA-II + physics verification + physics benchmark
    ├── robustness.py                     # 13-year dry/normal/wet stress test + OAT sensitivity
    └── extensions_awd_pumpcurve.py       # Safe AWD & part-load pump curve extensions
```

---

## 4. What Has Been Done & Verified (Exact Numbers)

### A. Public Datasets Assembled (Zero Fieldwork Needed)
1. **Groundwater Seasonal Levels:** `data/raw/groundwater_jameel2022/monthly_groundwater_levels.xlsx` (Jameel et al., 2022, HydroShare, BWDB 2000–2014). Converted from m asl to **depth-to-water (DTW = DEM − GWL)** using Copernicus DEM 90m (`open-meteo` elevation API) for three representative High Barind wells:
   - **Godagari, Rajshahi (`GT8134029`, 24.53°N, 88.41°E, DEM 34 m):** Jan `22.25 m`, Apr `25.00 m`, Oct `18.37 m`, annual mean `21.83 m`.
   - **Nachole, Chapainawabganj (`GT7056006`, 24.68°N, 88.43°E, DEM 36 m):** Jan `16.38 m`, Apr `20.65 m`, Oct `12.87 m`, annual mean `16.96 m`.
   - **Sapahar, Naogaon (`GT6486051`, 25.10°N, 88.57°E, DEM 39 m):** Jan `17.85 m`, Apr `24.39 m`, Oct `14.94 m`, annual mean `19.44 m`.
2. **Aquifer & Multi-Year Trend:** Extracted from `references/zuffinetti2026/.../combined_SY_wls_districts.shp` (MacDonald et al., 2016): Barind districts show specific yield `0.14` (range `0.04–0.20`), saturated thickness `200 m`, transmissivity `0.1389 m²/s` (tested down to `0.005 m²/s` in sensitivity), and groundwater trend `-0.12 to -0.15 m/yr`.
3. **Climate Data (NASA POWER):**
   - Daily weather (`2001–2024`, 0 missing days) for all 3 sites.
   - Hourly weather (`2006`, `2013–2024`, 13 years × 3 sites = 39 files), converting `ALLSKY_SFC_SW_DWN` from `MJ/hr` to `W/m²` and transposing to tilted POA irradiance via `pvlib` (`disc` + `isotropic`, midpoint UTC timestamps).

### B. Crop-Water Validation (`src/cropwater.py`)
- **Command:** `.venv/bin/python src/cropwater.py`
- Across `2001–2024` in Godagari, Boro net irrigation demand ranges from **`753.5 mm`** (wettest year `2020`) to **`914.3 mm`** (median; `916.3 mm` in `2006`) to **`1,045.6 mm`** (driest year `2013`).
- Gross demand at `85%` field application efficiency: `886.4–1,230.1 mm`.
- **Sanity check:** Matches Alam et al. (2025, *Nature Water*) empirical solar Boro plot water use in Bangladesh (`694–1,014 mm`).

### C. Zuffinetti Physics Integration & Fast Coupled Simulator (`src/barind_pilot.py`, `src/simulator.py`)
- **Numerical verification:** Our vectorized NumPy `np.dot` Theis solver in `src/simulator.py` matches Zuffinetti's original `Theis.py` across all 8,784 hours of 2024 (`max |ΔQ| = 3.02 × 10⁻⁶ m³/s`) while cutting runtime from `~3.7 s` (full year) down to `~52 ms` per Boro season.
- **Pilot insight (`2024` Godagari):**
  - `3 kWp` delivers `9,691.3 m³` in Boro (`63.34 m³/day`) at annual mean depth (`21.83 m`) and `8,568.1 m³` (`56.00 m³/day`) at April worst-case depth (`25.00 m`).
  - Instantaneous borehole dry-out (`stop_hours_yr = 0.0`) does not bind in Barind because `Hmp` sits 60 m below static depth; instead, **seasonal water-table drop and seasonal abstraction caps** are the binding limits.
- **Coupled sweep (`src/simulator.py`):** 48 simulations (`2.48 s` total) showed that under `medium_stress` (`+3 m`, `850 mm` cap) and `high_stress` (`+6 m`, `700 mm` cap), oversizing PV/pump/tank above `4 kWp / 3 kW / 60 m³` yields zero extra reliability because the seasonal groundwater cap binds first.

### D. LHS Dataset & ML Surrogates (`src/generate_dataset.py`, `src/train_surrogate.py`)
- **Dataset (`1,950` runs in `27.9 s`, `52.9 ms/run`):**
  - Strict **time-based split**: `train` = `1,500` runs (`years ≤ 2021`), `test` = `450` runs (`years 2022–2024`).
- **Held-out `2022–2024` performance (`surrogate_metrics.csv`):**
  - `pumped_m3`: RandomForest `R² = 0.9555` (`NRMSE = 4.55%`), XGBoost `R² = 0.9545` (`4.60%`), PhysicsXGB `R² = 0.9289` (`5.75%`)
  - `unmet_m3`: MLP `R² = 0.9689` (`3.97%`), XGBoost `R² = 0.9628` (`4.34%`), PhysicsXGB `R² = 0.9573` (`4.65%`)
  - `reliability`: XGBoost `R² = 0.9482` (`5.40%`), RandomForest `R² = 0.9369` (`5.96%`), PhysicsXGB `R² = 0.9185` (`6.78%`)
  - `max_drawdown_m`: XGBoost `R² = 0.9887` (`2.81%`), PhysicsXGB `R² = 0.9855` (`3.17%`)
  - **Inference speed-up:** `~0.0038 ms/run` for XGBoost/PhysicsXGB = **`13,900×` faster** than our vectorized simulator (and `>300,000×` faster than Zuffinetti's unvectorized loop).
- **SHAP drivers (`shap_importance.csv`):**
  - Irrigation `reliability` is driven primarily by `ppeak_w` (`30.6%`), `area_ha` (`27.8%`), and `abstraction_cap_mm` (`19.2%`) — together **77.6%** — followed by `boro_mean_dtw_m` (`5.2%`), `pump_rated_w` (`4.9%`), and `demand_mm` (`4.7%`).

### E. Multiobjective Optimization (`src/optimize.py`, `pymoo` NSGA-II)
- **Surrogate vs. Physics-Only NSGA-II Benchmark (Godagari, `medium_stress`, 2006):**
  - Surrogate NSGA-II (`6,400` evals): **`3.12 s`** (`HV = 1,168,759.5` after physics verification).
  - Direct Physics NSGA-II (`1,200` evals): **`50.18 s`** (`HV = 1,130,295.6`).
  - Surrogate search ran **16× faster total wall-clock while evaluating 5.3× more designs** and achieved **`1.034×` hypervolume**.
- **Scenario Knee Designs (`pareto_knee_designs.csv`, 2006 normal year):**
  - Under `low_stress` (`1,000 mm` cap), Pareto knees achieve **`87.0–90.7%`** reliability at **`$500–$772/ha/yr`** (`938–941 mm` pumped).
  - Under `medium_stress` (`850 mm` cap), reliability caps at **`74.2–79.4%`** (`$418–$573/ha/yr`, `800–823 mm` pumped).
  - Under `high_stress` (`700 mm` cap), reliability caps at **`62.5–62.8%`** (`$356–$407/ha/yr`, `650–676 mm` pumped).

### F. Climate Resilience & Parameter Sensitivity (`src/robustness.py`)
- **13-Year Climate Stress Test (`2006`, `2013–2024`, `climate_robustness_13yrs.csv`):**
  - Godagari `low_stress` knee (`$584/ha/yr`) achieves **`83.6%`** 13-year mean reliability (`76.5%` worst dry year), outperforming the `conventional_notank` reference (`$670/ha/yr`, `78.3%` mean, `69.1%` worst dry) at **`$86/ha/yr` lower cost**.
  - Sapahar `low_stress` knee reaches **`89.3%`** mean (`84.2–94.7%`).
  - Under `medium_stress` and `high_stress`, dry-year worst-case reliability drops to `61.7–67.7%` and `50.8–52.0%` respectively—quantifying why water-saving agronomy (e.g., AWD) or reduced Boro area is necessary under strict groundwater caps.
- **Parameter Sensitivity (Godagari `medium_stress` knee, 2006, `sensitivity_analysis.csv`):**
  - Motor-pump efficiency (`0.28–0.42`): **`-9.30` to `+4.63 pp`** reliability (`13.93 pp` span).
  - Groundwater depth decline (`+0` to `+9 m`): **`+3.87` to `-7.63 pp`** (`11.50 pp` span).
  - Rice percolation (`1.5–3.0 mm/day`): **`+1.81` to `-4.43 pp`** (`6.24 pp` span).
  - Transmissivity (`0.005–0.1389 m²/s`): **`-2.19 pp`** (drawdown increases `2.40 → 4.41 m`).
  - Specific yield (`0.04–0.20`): **`-0.01 pp`** (negligible impact).
  - Economic sensitivity: PV CAPEX ±25% shifts cost by **`±$49.9/ha/yr`**; discount rate `4%–8%` shifts cost by **`-$51.2 to +$54.5/ha/yr`**.

---

## 5. Key Research & Paper-Framing Decisions Already Made

1. **Clear novelty vs. Zuffinetti et al. (2026):** Zuffinetti's dataset is blank (`NaN`) over Bangladesh and models only instantaneous pump flow/stoppage. Our framework adds **FAO-56 Boro rice crop demand, storage tank buffering, seasonal groundwater depth & abstraction limits, lifecycle cost, and NSGA-II sizing** across 3 Barind districts.
2. **Honest title & framing:** Since ML is trained on simulator outputs (not field measurements), describe the ML as a **physics-constrained / explainable ML surrogate** (`PhysicsXGB` with monotonic constraints) rather than "physics-guided ML" alone, and verify final Pareto designs directly on the physics simulator.
3. **Honest groundwater claims:** Because Jameel et al. (2022) provides 2000–2014 monthly means (not annual time series), frame results as **design under observed seasonal water-table dynamics and labelled decline/abstraction scenarios** — never claim a locally validated "safe yield".

---

## 6. Next Steps to Run When You Continue (Step 9: Manuscript)

All modelling, ML surrogate, SHAP, NSGA-II optimization, and robustness/sensitivity analyses (Steps 1–8) are now **complete**. Remaining work is manuscript preparation before **15 March 2027**:

1. **Literature Synthesis Table:** Complete full comparison table against References 1–5 (Zuffinetti 2026, Alam 2025, Meunier 2025, 2026 SciRep reliability paper, Islam 2026 Barind stress paper).
2. **Write Manuscript Sections:** Introduction, Study Area & Data, Methodology (crop-water + Zuffinetti hydraulics + tank/cap + PhysicsXGB + SHAP + NSGA-II), Results (using `figures/*.png` and `data/processed/*.csv`), Discussion (limitations, no field validation, scenario-based groundwater framing), and Data/Code Availability.
3. **Internal Review & Frontiers Submission:** Check Frontiers Research Topic formatting, abstract/APC status, and submit before **15 March 2027**.

---

## 7. Quick Re-Run Commands (To Verify Everything Works on Home PC)

```bash
source .venv/bin/activate
python src/cropwater.py           # Verifies 24-year Boro demand
python src/simulator.py           # Verifies 48 coupled simulations (~2.5 s)
python src/generate_dataset.py    # Re-generates 1,950 LHS runs (~28 s)
python src/train_surrogate.py     # Re-trains RF/MLP/XGB/PhysicsXGB + SHAP plots (~15 s)
python src/optimize.py            # Runs 3-site NSGA-II + physics verification + benchmark (~2 min)
python src/robustness.py          # Runs 13-year climate test + OAT sensitivity (~10 s)
python src/extensions_awd_pumpcurve.py # Runs Safe AWD & part-load pump curve (~3 s)
```
