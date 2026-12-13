# Explainable Machine-Learning Surrogate and Multiobjective Planning of Climate-Resilient Solar-Powered Irrigation Under Groundwater Constraints in Northwest Bangladesh

**Target Venue:** *Frontiers* Research Topic — Sustainable Water Resource Management and Climate Resilience in Developing Regions  
**Status:** Complete simulation-based draft (ready for co-author review, reference expansion, and Frontiers template formatting)

---

## Abstract

Solar-powered irrigation systems (SPIS) offer a low-carbon alternative to diesel pumping for dry-season Boro rice in Bangladesh, yet expanding solar pumping without explicit water-demand and aquifer constraints risks aggravating groundwater depletion in stressed regions such as the High Barind Tract. Here, we develop and evaluate a coupled simulation, explainable machine-learning (ML) surrogate, and multiobjective optimization framework across three High Barind districts in northwest Bangladesh: Godagari (Rajshahi), Nachole (Chapainawabganj), and Sapahar (Naogaon). The framework integrates (i) an FAO-56 Penman-Monteith Boro rice paddy water balance (2001–2024), (ii) the hourly photovoltaic-pump and transient Theis wellbore physics model of Zuffinetti et al. (2026) extended with decoupled PV/pump sizing, storage tank buffering, observed seasonal groundwater depth (`12.87–25.00 m`), and explicit seasonal abstraction limits (`700–1,000 mm`), (iii) Random Forest, MLP, XGBoost, and monotonic physics-constrained XGBoost (`PhysicsXGB`) surrogates trained on `1,500` Latin Hypercube runs (`≤2021`) and evaluated on `450` strictly held-out future runs (`2022–2024`), and (iv) physics-verified NSGA-II multiobjective sizing across 13 historical years (`2006`, `2013–2024`). Crop-water demand (`753.5–1,045.6 mm` net) agrees closely with empirical Bangladesh solar Boro water use (`694–1,014 mm`). Across held-out years, XGBoost achieves `R² = 0.9482–0.9887` (`NRMSE = 2.81–5.40%`) while `PhysicsXGB` achieves `R² = 0.9185–0.9855` with guaranteed physical monotonicity at `~14,000×` inference speed-up over the vectorized physics simulator. Surrogate-assisted NSGA-II discovers Pareto fronts in `3.12 s` (`6,400` evaluations) with `1.034×` higher physics-verified hypervolume than a `50.18 s` (`1,200`-evaluation) physics-only run. Under `low_stress` (`1,000 mm` cap), balanced Pareto designs achieve `83.6–89.3%` 13-year mean reliability at `$500–$772 ha⁻¹ yr⁻¹`, outperforming a conventional no-tank reference (`$670 ha⁻¹ yr⁻¹`, `78.3%` mean in Godagari). Under strict `medium_stress` (`850 mm`) and `high_stress` (`700 mm`) caps, reliability ceilings drop to `74.2–79.4%` and `62.5–62.8%` regardless of hardware oversizing, while SHAP identifies PV capacity (`30.6%`), irrigated command area (`27.8%`), and the abstraction cap (`19.2%`) as the dominant drivers of reliability. Combining optimized sizing with Safe Alternate Wetting and Drying (AWD) raises high-stress reliability by `+5.7 percentage points` (`62.5–62.8%` to `68.2–68.5%`) while cutting groundwater pumping by `54–87 mm` under low-to-medium stress.

---

## 1. Introduction

Dry-season Boro rice accounts for the majority of agricultural groundwater extraction in northwest Bangladesh, where the uplifted clay-capped High Barind Tract experiences pronounced seasonal water-table declines and long-term aquifer stress (Islam et al., 2026). Solar-powered irrigation systems (SPIS) are rapidly promoted to decarbonize agriculture and displace expensive diesel pumping. However, because solar electricity has near-zero marginal operating cost, uncoordinated deployment could accelerate groundwater depletion unless system sizing and operation are explicitly linked to crop water requirements and local aquifer limits.

Recent empirical evidence underscores that solar irrigation impacts depend strongly on institutional and operational management. Alam et al. (2025) compared diesel and solar fee-for-service Boro rice plots in Bangladesh and found no statistically significant difference in plot-level water application (`694–1,014 mm` on solar plots vs. `663–775 mm` on diesel plots) and minimal short-term regional aquifer impact under controlled supply, while warning that unrestrained expansion of irrigated area or water intensity would heighten future groundwater risk. They recommended volumetric limits and water-saving practices such as Alternate Wetting and Drying (AWD). Rather than claiming that solar pumps inherently save or harm groundwater, planning tools are needed to size and operate solar systems within explicit water-demand and groundwater-abstraction constraints.

Previous modelling studies address parts of this challenge in isolation. Zuffinetti et al. (2026) coupled hourly photovoltaic (PV) power generation with transient Theis wellbore hydraulics and trained two-stage machine-learning (ML) emulators achieving `>1,500×` speed-up across Africa and the Indian Indo-Gangetic Basin—yet their open dataset leaves Bangladesh unmodelled and omits crop irrigation demand, water storage, lifecycle cost, multiobjective optimization, and seasonal abstraction caps. Sheline et al. (2025) developed predictive optimal control (POWEIr) for solar drip irrigation, and Demirci et al. (2026) optimized standalone PV pumping cost and storage reliability, but neither couples regional Barind groundwater-level dynamics with seasonal rice irrigation caps, explainable ML surrogates, and multi-year climate stress testing.

To bridge these gaps, this simulation-based study connects four components in one reproducible planning framework:
1. **Crop-water modelling:** Daily FAO-56 Penman-Monteith Boro rice water balance (continuous flooding and Safe AWD) across 24 historical years (`2001–2024`), benchmarked against published Bangladesh solar Boro measurements.
2. **Extended solar-pump and aquifer physics:** Reuse of Zuffinetti et al.'s (2026) hourly PV-Theis physics engine extended with decoupled PV and pump sizing, load-dependent pump efficiency sensitivity, surface tank buffering, observed seasonal water-table depth (`12.87–25.00 m`), and explicit seasonal groundwater abstraction caps (`700–1,000 mm`).
3. **Explainable and monotonic ML surrogates:** Time-split validation (`train ≤ 2021`, `test = 2022–2024`) comparing Random Forest, MLP, XGBoost, and monotonic physics-constrained XGBoost (`PhysicsXGB`), paired with SHAP explainability.
4. **Physics-verified multiobjective sizing and climate robustness:** NSGA-II optimization over PV array capacity, pump rating, tank volume, and irrigated command area (`area_ha`), verified directly in the physical simulator and stress-tested across 13 hourly historical years (`2006`, `2013–2024`) and hydrogeological, engineering, and economic uncertainty ranges.

---

## 2. Study Area and Data

Three representative High Barind monitoring locations were selected across the three Barind districts using open-access observations (full parameter provenance in [assumptions_log.md](file:///home/rashid/personal/research/version-1/docs/assumptions_log.md)):
- **Godagari (Rajshahi, BWDB `GT8134029`):** `24.53°N, 88.41°E`, ground elevation `34.0 m`; observed seasonal depth-to-water (DTW) ranges from `18.37 m` (October) to `25.00 m` (April), annual mean `21.83 m`.
- **Nachole (Chapainawabganj, BWDB `GT7056006`):** `24.68°N, 88.43°E`, ground elevation `36.0 m`; observed DTW ranges from `12.87 m` (October) to `20.65 m` (April), annual mean `16.96 m`.
- **Sapahar (Naogaon, BWDB `GT6486051`):** `25.10°N, 88.57°E`, ground elevation `39.0 m`; observed DTW ranges from `14.94 m` (October) to `24.39 m` (April), annual mean `19.44 m`.

Mean monthly groundwater levels (`2000–2014`) were obtained from Jameel et al. (2022) on HydroShare and converted to DTW below ground surface (`DTW = DEM − GWL`) using Copernicus GLO-90 DEM elevations via the Open-Meteo Elevation API. Because Jameel et al. (2022) report climatological monthly means rather than multi-year annual well time series, long-term decline and abstraction limits are represented via transparent labelled scenarios (`low_stress`: `+0 m` offset, `1,000 mm` cap; `medium_stress`: `+3 m`, `850 mm` cap; `high_stress`: `+6 m`, `700 mm` cap) informed by MacDonald et al. (2016) district trends (`-0.12 to -0.14 m/yr`), specific yield (`0.14`, range `0.04–0.20`), and saturated thickness (`200 m`). Daily agro-climate data (`2001–2024`, zero missing values) and hourly irradiance/temperature (`2006`, `2013–2024`) were retrieved from NASA POWER.

---

## 3. Methodology

### 3.1 FAO-56 Boro Crop-Water Balance
Daily reference evapotranspiration ($\text{ET}_0$) is computed using FAO-56 Penman-Monteith. Boro rice follows a 10-day land-preparation phase (`150 mm`, Jan 5–14) and a 120-day main field season (Jan 15–May 14; stages `25/30/40/25` days; $K_c = 1.05 \rightarrow 1.20 \rightarrow 0.75$) with `2.0 mm/day` percolation (`75 mm` bund height, `30 mm` target ponding, `85%` piped application efficiency). A rotational **Safe AWD** management variant (`15 mm` shallow ponding, `1.0 mm/day` percolation, `15`-day terminal drainage) is evaluated for comparison under groundwater constraints.

### 3.2 Coupled Hourly PV–Pump–Aquifer–Tank Simulator
Hourly global horizontal irradiance (`MJ/hr` converted to `W/m²`) is transposed to latitude-optimal tilted plane-of-array irradiance (`Gpv`) using `pvlib` (`disc` + `isotropic`) at UTC interval midpoints (`+30 min`). Unlike Zuffinetti et al. (2026), pump rated power ($P_{\text{pump,rated}}$) is decoupled from PV peak capacity ($P_{\text{peak}}$): available electrical power is clipped at $P_{\text{pump,rated}}$ with startup cutoff $P_{\text{mp0}} = 0.20\, P_{\text{pump,rated}}$ and baseline wire-to-water efficiency $\eta = 0.35$ (plus a part-load VFD pump curve peaking at `0.42` tested separately).

At each hour $t$, the transient Theis step-response drawdown $s_{\text{prev},t}$ and quadratic pipe/borehole losses ($\lambda Q_t^3 + W_0 Q_t^2 + (H_{bs,t} + \Delta H_{\text{gw}} + s_{\text{prev},t}) Q_t - P_{\text{hyd},t}/(\rho g) = 0$) are solved using a vectorized NumPy convolution verified numerically against Zuffinetti's original `Theis.py` (`max |ΔQ| = 3.02 × 10⁻⁶ m³/s` over 8,784 hours). Pumped water feeds a surface tank (`V_tank`) supplying daily Boro demand across `06:00–17:00 BST`, with automatic shutoff when tank headroom is full or seasonal cumulative pumping reaches `abstraction_cap_mm`. Lifecycle annualized cost (`USD/yr`) uses a `6%` discount rate over a 20-year horizon (`$0.45/W` PV, `$0.55/W` pump with 10-year replacement, `$45/m³` tank, `$1,200` borehole/piping, `2%/yr` O&M).

### 3.3 LHS Dataset, ML Surrogates, and SHAP
Using Latin Hypercube Sampling across `(ppeak_w ∈ [1500, 10000] W, pump_ratio ∈ [0.45, 1.15], tank_volume_m3 ∈ [0, 150] m³, area_ha ∈ [0.5, 2.5] ha, dtw_offset_m ∈ [0, 8] m, abstraction_cap_mm ∈ [500, 1300] mm)`, `1,950` seasonal hourly simulations were executed across all 3 sites (`1,500` training runs in `2006, 2013–2021`; `450` strictly held-out test runs in `2022–2024`). Four surrogate models—`RandomForest`, `MLP`, `XGBoost`, and monotonic-constrained `PhysicsXGB`—were evaluated on `pumped_m3`, `unmet_m3`, `reliability`, and `max_drawdown_m` using 13 pre-simulation design, groundwater, and climate features. Feature attributions were quantified on held-out years via `shap.TreeExplainer`.

### 3.4 Multiobjective Optimization and Robustness Testing
NSGA-II (`pymoo 0.6.2`, population `80`, `80` generations) minimizes three objectives: (1) annualized cost per hectare (`USD/ha/yr`), (2) unmet irrigation fraction (`1 - reliability`), and (3) seasonal groundwater abstraction (`pumped_mm`), subject to `0.45 Ppeak <= Ppump <= 1.15 Ppeak` and `pumped_mm <= cap_mm`. All surrogate-derived Pareto candidates are re-evaluated through the exact physics simulator and filtered to the true physics-verified non-dominated front. Surrogate NSGA-II is benchmarked against a direct physics-only NSGA-II run (`40 × 30` evaluations) in Godagari (`medium_stress`, `2006`). Balanced high-reliability knee designs (`≥90%` of each scenario's reliability ceiling) are stress-tested across all 13 hourly years (`2006`, `2013–2024`, spanning dry `2013` to wet `2020`) and one-at-a-time hydrogeological, pump, crop, and cost perturbations.

---

## 4. Results

### 4.1 Boro Crop-Water Demand Validation (`2001–2024`)
Across 24 years in Godagari, net Boro irrigation demand spans `753.5 mm` (wettest year `2020`, `239.0 mm` rain) to `914.3 mm` (median; `916.3 mm` in `2006`, `147.0 mm` rain) to `1,045.6 mm` (driest year `2013`, `126.7 mm` rain), corresponding to `886.4–1,230.1 mm` gross demand at `85%` application efficiency. These values align closely with empirical solar Boro water application reported by Alam et al. (2025) (`694–1,014 mm`).

### 4.2 Surrogate Accuracy, Speed-Up, and Explainability (`RQ4`, `RQ5`)
On the strictly held-out `2022–2024` test set (`n = 450`; [surrogate_metrics.csv](file:///home/rashid/personal/research/version-1/data/processed/surrogate_metrics.csv), [surrogate_parity_2022_2024.png](file:///home/rashid/personal/research/version-1/figures/surrogate_parity_2022_2024.png)):
- **Unconstrained surrogates:** `XGBoost` achieves `R² = 0.9482` (`NRMSE = 5.40%`) on `reliability`, `0.9628` (`4.34%`) on `unmet_m3`, `0.9545` (`4.60%`) on `pumped_m3`, and `0.9887` (`2.81%`) on `max_drawdown_m` (`MLP` reaches `R² = 0.9689` on `unmet_m3`; `RandomForest` reaches `0.9555` on `pumped_m3`).
- **Physics-constrained `PhysicsXGB`:** Guarantees physically consistent monotonicity with modest accuracy trade-off (`R² = 0.9185` on `reliability`, `0.9573` on `unmet_m3`, `0.9289` on `pumped_m3`, `0.9855` on `max_drawdown_m`), running in `0.0038 ms/run`—**`13,926–14,004×` faster** than our vectorized simulator (`52.9 ms/run`) and `>300,000×` faster than the unvectorized reference loop.
- **SHAP drivers** ([shap_reliability.png](file:///home/rashid/personal/research/version-1/figures/shap_reliability.png), [shap_importance.csv](file:///home/rashid/personal/research/version-1/data/processed/shap_importance.csv)): Irrigation `reliability` is governed primarily by `ppeak_w` (`30.6%`), `area_ha` (`27.8%`), and `abstraction_cap_mm` (`19.2%`)—accounting for `77.6%` of total SHAP impact—followed by `boro_mean_dtw_m` (`5.2%`), `pump_rated_w` (`4.9%`), and `demand_mm` (`4.7%`).

### 4.3 Multiobjective Sizing & Groundwater Trade-Offs (`RQ2`, `RQ3`)
In the Godagari `medium_stress` benchmark ([surrogate_vs_physics_nsga2.png](file:///home/rashid/personal/research/version-1/figures/surrogate_vs_physics_nsga2.png)), surrogate-assisted NSGA-II (`6,400` evaluations in `3.12 s`) outperformed direct physics-only NSGA-II (`1,200` evaluations in `50.18 s`), yielding a `1.034×` higher physics-verified hypervolume (`1,168,759.5` vs. `1,130,295.6`).

Across all three Barind sites ([pareto_fronts_3sites.png](file:///home/rashid/personal/research/version-1/figures/pareto_fronts_3sites.png), [pareto_knee_designs.csv](file:///home/rashid/personal/research/version-1/data/processed/pareto_knee_designs.csv)), groundwater caps dictate the achievable reliability frontier:
- **`low_stress` (`1,000 mm` cap):** Knee designs achieve `87.0–90.7%` reliability in `2006` (`937.6–940.5 mm` pumped) at `$499.5–$772.3 ha⁻¹ yr⁻¹`.
- **`medium_stress` (`850 mm` cap):** Reliability plateaus at `74.2–79.4%` (`800.1–823.4 mm` pumped) at `$418.3–$573.3 ha⁻¹ yr⁻¹`.
- **`high_stress` (`700 mm` cap):** Reliability plateaus at `62.5–62.8%` (`650.4–675.7 mm` pumped) at `$356.2–$407.3 ha⁻¹ yr⁻¹`.
Oversizing PV or pump capacity beyond the groundwater cap yields zero reliability gain while increasing cost.

### 4.4 Climate Resilience, Sensitivity, and Safe AWD (`RQ1`, Step 8)
Across 13 historical years (`2006`, `2013–2024`; [climate_robustness_13yrs.png](file:///home/rashid/personal/research/version-1/figures/climate_robustness_13yrs.png)):
- In Godagari, the `low_stress` Pareto knee (`$584.2 ha⁻¹ yr⁻¹`) maintains **`83.6%`** mean reliability (`76.5%` in the driest year `2013`), outperforming a conventional no-tank reference (`$669.8 ha⁻¹ yr⁻¹`, `78.3%` mean, `69.1%` dry) at **`$85.6 ha⁻¹ yr⁻¹` lower cost**. Sapahar `low_stress` averages `89.3%` (`84.2–94.7%`).
- Under `medium_stress` and `high_stress`, worst-year dry reliability falls to `61.7–67.7%` and `50.8–52.0%`.
- **Parameter sensitivity** ([sensitivity_tornado.png](file:///home/rashid/personal/research/version-1/figures/sensitivity_tornado.png)): Reliability is most sensitive to motor-pump efficiency (`0.28–0.42`: `-9.30` to `+4.63 pp`) and multi-year groundwater depth decline (`+0` to `+9 m`: `+3.87` to `-7.63 pp`), followed by percolation rate (`1.5–3.0 mm/d`: `+1.81` to `-4.43 pp`), aquifer transmissivity (`0.005–0.1389 m²/s`: `-2.19 pp`, max drawdown `2.40 → 4.41 m`), and specific yield (`0.04–0.20`: `-0.01 pp`). Using a realistic part-load VFD pump curve (`peak 0.42`) increases `2006` reliability by `+0.9 to +4.7 pp` over the conservative `0.35` baseline ([awd_and_pumpcurve_impact.png](file:///home/rashid/personal/research/version-1/figures/awd_and_pumpcurve_impact.png)).
- **Safe AWD co-management:** Adopting rotational Safe AWD cuts `2006` gross Boro demand by `~16%` (`1,078 → 908 mm`), boosting `high_stress` reliability from `62.5–62.8%` to **`68.2–68.5%`** and saving `54–87 mm` of groundwater pumping under `low/medium_stress`.

---

## 5. Discussion and Limitations

1. **Simulation-based validation:** No field pump-test or farm-level flow-meter measurements were collected; ML surrogate accuracy measures emulation fidelity relative to the physics simulator rather than real-farm proof.
2. **Groundwater data constraints:** Jameel et al. (2022) provide 2000–2014 monthly-mean well records rather than continuous multi-decade well hydrographs. Accordingly, long-term decline and abstraction limits are framed as transparent planning scenarios (`+0/+3/+6/+9 m`; `700–1,000 mm`), and this study does not claim to establish a locally validated safe aquifer yield.
3. **Engineering & agronomic scope:** Single-well Theis drawdown (`0.1–4.5 m`) does not trigger borehole dry-out in High Barind, highlighting that regional water-table decline and cumulative abstraction caps—not single-well instantaneous stoppage—govern sustainability. Combining right-sized command areas with Safe AWD or lower-water-demand dry-season crops is essential under high groundwater stress.

---

## 6. Conclusions

Extending Zuffinetti et al.'s (2026) solar-pump model with Boro crop demand, storage, seasonal groundwater depth, and abstraction limits demonstrates that sustainable solar irrigation planning in northwest Bangladesh requires sizing **command area and seasonal pumping limits alongside PV hardware**. Surrogate-assisted NSGA-II accelerates multiobjective planning while maintaining physics-verified accuracy, and integrating Safe AWD offers a practical pathway to preserve reliability where aquifer caps tighten.

---

## Data and Code Availability

All simulation code, configuration files, processed datasets, trained surrogates, and scripts to reproduce every table and figure are organized in `src/`, `configs/`, `data/processed/`, `models/`, and `figures/`. Public source data originate from NASA POWER, CUAHSI HydroShare (Jameel et al., 2022), Copernicus DEM, and Zenodo record `17961240` (Zuffinetti et al., 2026, CC-BY 4.0).

---

## References

See the complete verified bibliography (papers, reference manuals/books, and datasets) in [references.md](file:///home/rashid/personal/research/version-1/docs/references.md).
