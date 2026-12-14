# Solar Electricity Efficiency & Water Sustainability (Barind, Bangladesh)

Clean, minimal simulation and ML workflow studying the trade-off between **solar electricity utilization (`%`)** and **groundwater-constrained Boro rice irrigation reliability** across three High Barind districts in northwest Bangladesh (**Godagari–Rajshahi**, **Nachole–Chapainawabganj**, and **Sapahar–Naogaon**).

## Structure

- `configs/` — Site coordinates (`barind_sites.yaml`) and baseline aquifer, crop, PV/pump, and groundwater scenario settings (`godagari_baseline.yaml`)
- `src/` — Minimal pipeline:
  - `climate.py` — NASA POWER daily (2001–2024) & hourly (2006, 2013–2024) loader + `pvlib` POA irradiance
  - `cropwater.py` — FAO-56 Penman-Monteith ET₀ & Boro rice paddy water balance
  - `simulator.py` — Coupled hourly PV–pump–Theis–tank–crop–groundwater cap simulator (tracks `solar_utilization_pct` & `reliability`)
  - `prepare_multisite_data.py` — Extracts 3-site depth-to-water and caches climate data
  - `simple_solar_water.py` — Runs 1,950 LHS simulations, trains XGBoost models on held-out `2022–2024`, and plots SHAP & trade-offs
- `data/`
  - `raw/` — BWDB well records (Jameel et al., 2022) and NASA POWER climate JSONs
  - `processed/simple_solar_water_dataset.csv` — Main dataset (`1,950` rows: 13 `X` inputs + `solar_utilization_pct` & `reliability`)
  - `processed/simple_solar_water_shap.csv` — SHAP feature importance shares
- `figures/`
  - `simple_solar_vs_water_tradeoff.png` — Solar electricity utilization vs. irrigation reliability + held-out parity
  - `simple_shap_solar_utilization.png` — SHAP feature drivers of solar electricity utilization
- `references/zuffinetti2026/` — Extracted PV–Theis physics module & regional aquifer layers (Zenodo `17961240`, CC-BY 4.0)

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python src/simple_solar_water.py
```
