# Solar-Powered Irrigation Planning Under Groundwater Constraints in Northwest Bangladesh

Simulation, explainable machine-learning surrogate (`PhysicsXGB` + `SHAP`), and physics-verified multiobjective optimization (`NSGA-II`) for climate-resilient solar-powered Boro rice irrigation across three High Barind districts in northwest Bangladesh (**Godagari–Rajshahi**, **Nachole–Chapainawabganj**, and **Sapahar–Naogaon**).

## Project Structure

- `configs/` — Baseline system, crop, aquifer, groundwater scenario, and cost configs (`godagari_baseline.yaml`, `barind_sites.yaml`)
- `src/` — Reproducible Python pipeline:
  - `climate.py` — NASA POWER daily (2001–2024) & hourly (2006, 2013–2024) loader + `pvlib` POA transposition
  - `cropwater.py` — FAO-56 Penman-Monteith ET₀ & Boro rice paddy water balance (continuous and Safe AWD)
  - `barind_pilot.py` — Direct benchmark wrapper calling Zuffinetti et al. (2026) `Theis()`
  - `prepare_multisite_data.py` — 3-site depth-to-water extraction & climate caching
  - `simulator.py` — Coupled hourly PV–pump–Theis–tank–crop–groundwater cap simulator
  - `generate_dataset.py` — 1,950-run Latin Hypercube Sampling (LHS) dataset generator
  - `train_surrogate.py` — Random Forest, MLP, XGBoost, and monotonic `PhysicsXGB` + SHAP explainability
  - `optimize.py` — Surrogate-assisted NSGA-II (`pymoo`) + physics verification + physics-only benchmark
  - `robustness.py` — 13-year climate resilience & one-at-a-time parameter sensitivity
  - `extensions_awd_pumpcurve.py` — Safe AWD & part-load VFD pump efficiency curve experiments
- `data/` — Public well records (Jameel et al., 2022), NASA POWER cache, and processed CSV outputs
- `models/` — Trained surrogate models (`PhysicsXGB` and best unconstrained models)
- `figures/` — Publication-ready parity, SHAP, Pareto, robustness, sensitivity, and AWD plots
- `docs/` — [assumptions_log.md](docs/assumptions_log.md) and [literature_gap_table.md](docs/literature_gap_table.md)
- `paper/` — [manuscript_draft.md](paper/manuscript_draft.md)
- `STEPS.md` — Detailed progress log and home-PC setup guide

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Re-run any stage (all datasets and hourly caches are already stored locally)
python src/cropwater.py
python src/simulator.py
python src/train_surrogate.py
python src/optimize.py
python src/robustness.py
python src/extensions_awd_pumpcurve.py
```

## Attribution & Data Sources

- **Solar groundwater pump physics (`references/zuffinetti2026/`):** Extracted from Zuffinetti et al. (2026), *Applied Energy* 406, 127268 ([Zenodo 17961240](https://zenodo.org/records/17961240), CC-BY 4.0), including regional aquifer layers from MacDonald et al. (2016).
- **Groundwater levels:** Jameel et al. (2022), CUAHSI HydroShare (*Groundwater level in Bangladesh*, BWDB 2000–2014 monthly means).
- **Elevation & Climate:** Copernicus DEM 90m (via Open-Meteo Elevation API) and NASA POWER Agroclimatology API.
