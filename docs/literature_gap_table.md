# Literature Review & Research Gap (References 1–10)

> Tip: In VS Code / Antigravity, press **Ctrl+Shift+V** to open the formatted Markdown Preview.
> This file uses short sections instead of wide tables so it is easy to read even in raw text.

---

## Core 5 References (from Plan (1).pdf)

### Reference 1 — Main PV-pump & ML methodology
**Zuffinetti et al. (2026).** Large-scale modeling of solar water pumps using machine learning.  
*Applied Energy*, 406, 127268.  
DOI: https://doi.org/10.1016/j.apenergy.2025.127268

- **Region:** Africa and Indian Indo-Gangetic Basin (Bangladesh data layers are blank).
- **What it does:** Hourly `pvlib` solar model + transient Theis well drawdown + two-stage ML emulator (>1,500× faster).
- **What is missing (our gap):** No crop water demand, no storage tank, no cost, no seasonal abstraction limit, no optimization, and no Bangladesh case study.

### Reference 2 — Empirical solar vs. diesel groundwater trade-offs in Bangladesh
**Alam et al. (2025).** Bangladesh's groundwater trade-offs from decarbonizing irrigation through solar-powered pumps.  
*Nature Water*, 3, 1411–1423.  
DOI: https://doi.org/10.1038/s44221-025-00534-4

- **Region:** Bangladesh (empirical Boro plots + regional groundwater modelling).
- **What it does:** Measures field water use (`694–1,014 mm` solar vs. `663–775 mm` diesel) and warns against unrestrained area expansion; recommends volumetric caps and AWD.
- **What is missing (our gap):** No engineering sizing framework, storage optimization, or ML surrogate to design systems under those recommended caps.

### Reference 3 — Solar irrigation predictive control
**Sheline et al. (2025).** *(listed as Meunier et al. in Plan.pdf)* Designing a predictive optimal water and energy irrigation (POWEIr) controller for solar-powered drip irrigation systems in resource-constrained contexts.  
*Applied Energy*, 377, 124107.  
DOI: https://doi.org/10.1016/j.apenergy.2024.124107

- **What it does:** Operational predictive control coordinating solar power, tank storage, and drip irrigation.
- **What is missing (our gap):** Focuses on drip scheduling/control rather than Barind Boro rice planning, seasonal groundwater caps, or multiobjective sizing.

### Reference 4 — Reliability-constrained PV pump sizing
**Demirci et al. (2026).** Reliability-constrained cost optimization of standalone photovoltaic water pumping systems under time-structured irrigation demand.  
*Scientific Reports*.  
DOI: https://doi.org/10.1038/s41598-026-65280-3

- **What it does:** Multiobjective sizing of PV, pump, water storage, and cost under time-structured demand.
- **What is missing (our gap):** Lacks regional seasonal groundwater-level dynamics, explicit aquifer abstraction limits, ML surrogate acceleration, and SHAP explainability.

### Reference 5 — Barind groundwater stress context
**Islam et al. (2026).** Mapping for Groundwater Stressed Areas in Barind Region of Bangladesh and Its Implication on Water Management.  
*Journal of Water Resource and Protection*, 18, 53–69.  
DOI: https://doi.org/10.4236/jwarp.2026.181004

- **Region:** Barind Region, Bangladesh.
- **What it does:** Maps regional groundwater stress using institutional monitoring records.
- **What is missing (our gap):** Regional hydrogeological assessment only; no solar-pump design, crop-water coupling, or optimization.

---

## 5 Additional Supporting References (Verified via Crossref)

### Reference 6 — Regional aquifer parameters & trends used in our model
**MacDonald et al. (2016).** Groundwater quality and depletion in the Indo-Gangetic Basin mapped from in situ observations.  
*Nature Geoscience*.  
DOI: https://doi.org/10.1038/ngeo2791

- **Why cite it:** Primary source of the aquifer specific yield (`0.14`, range `0.04–0.20`), saturated thickness (`200 m`), and Barind water-level decline trends (`-0.12 to -0.14 m/yr`) bundled in Zuffinetti's repository.

### Reference 7 — Northwest Bangladesh Boro rice crop-water demand baseline
**Shahid (2010).** Impact of climate change on irrigation water demand of dry season Boro rice in northwest Bangladesh.  
*Climatic Change*.  
DOI: https://doi.org/10.1007/s10584-010-9895-5

- **Why cite it:** Foundational FAO-56 / climate-driven Boro rice irrigation demand analysis specifically for northwest Bangladesh, supporting our `cropwater.py` setup and dry-season climate framing.

### Reference 8 — Regional groundwater depletion from Boro expansion
**Kirby et al. (2015).** The impact of irrigation development on regional groundwater resources in Bangladesh.  
*Agricultural Water Management*, 159, 264–276.  
DOI: https://doi.org/10.1016/j.agwat.2015.05.026

- **Why cite it:** Quantifies regional water balances across Bangladesh and shows how dry-season Boro groundwater extraction drives pre-monsoon water-table declines in the Barind Tract.

### Reference 9 — Safe Alternate Wetting and Drying (AWD) in Bangladesh
**Price et al. (2013).** Alternate wetting and drying irrigation for rice in Bangladesh: Is it sustainable and has plant breeding something to offer?  
*Food and Energy Security*.  
DOI: https://doi.org/10.1002/fes3.29

- **Why cite it:** Peer-reviewed evidence supporting Safe AWD water savings and sustainability trade-offs in Bangladeshi rice systems (directly backing our `Safe AWD` extension).

### Reference 10 — Multiobjective PV water-pumping & tank optimization
**Ahmed et al. (2022).** Multi-stage and multi-objective optimization for optimal sizing of stand-alone photovoltaic water pumping systems.  
*Energy*.  
DOI: https://doi.org/10.1016/j.energy.2022.124048

- **Why cite it:** Strong methodological reference for multiobjective sizing of standalone PV water pumping with storage tanks balancing lifecycle cost and reliability.

---

## How Our Study Connects Everything

- **Region:** 3 High Barind districts (Godagari–Rajshahi, Nachole–Chapainawabganj, Sapahar–Naogaon).
- **Physics + Crop:** Zuffinetti hourly PV–Theis physics + FAO-56 Boro rice demand (continuous and Safe AWD) + storage tank + seasonal groundwater depth & abstraction caps (`700 / 850 / 1,000 mm`).
- **AI + Optimization:** `PhysicsXGB` (monotonic) & unconstrained surrogates (`~14,000×` speed-up) + SHAP explainability + physics-verified NSGA-II sizing (`PV`, `pump`, `tank`, `area_ha`) + 13-year climate & sensitivity stress testing.
