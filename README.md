# Solar Electricity Efficiency & Water Sustainability (Barind, Bangladesh)

Minimal, lightweight (~1.9 MB) workflow studying the trade-off between **solar electricity utilization (`%`)** and **groundwater-constrained Boro rice irrigation reliability** across three High Barind districts in northwest Bangladesh (**Godagari–Rajshahi**, **Nachole–Chapainawabganj**, and **Sapahar–Naogaon**).

## Structure

- `configs/` — Site coordinates (`barind_sites.yaml`) and baseline aquifer, crop, PV/pump, and groundwater scenario settings (`godagari_baseline.yaml`)
- `src/`
  - `simple_solar_water.py` — Trains XGBoost models on `simple_solar_water_dataset.csv` (`2022–2024` held-out test) and generates SHAP & trade-off plots (pass `--simulate` to re-run all 1,950 physics simulations from scratch after `prepare_multisite_data.py`)
  - `simulator.py`, `cropwater.py`, `climate.py`, `prepare_multisite_data.py` — Coupled FAO-56 + PV–Theis–tank–groundwater cap simulator and NASA POWER data downloader
- `data/`
  - `raw/groundwater_jameel2022/` — BWDB 2000–2014 monthly groundwater levels (Jameel et al., 2022)
  - `processed/barind_3sites_monthly_dtw.csv` — Cleaned 3-site depth-to-water table
  - `processed/simple_solar_water_dataset.csv` — Main dataset (`1,950` rows: 13 `X` inputs + `solar_utilization_pct` & `reliability`)
  - `processed/simple_solar_water_shap.csv` — SHAP feature importance shares
- `figures/`
  - `simple_solar_vs_water_tradeoff.png` — Solar electricity utilization vs. irrigation reliability + held-out parity
  - `simple_shap_solar_utilization.png` — SHAP feature drivers of solar electricity utilization
- `references/zuffinetti2026/` — Zuffinetti et al. (2026) `GWPS_models` physics module & README (Zenodo `17961240`, CC-BY 4.0)

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Train XGBoost + generate SHAP & trade-off plots directly from the dataset (~2 s)
python src/simple_solar_water.py

# Optional: re-download NASA POWER weather and re-run all 1,950 simulations from scratch
python src/prepare_multisite_data.py
python src/simple_solar_water.py --simulate
```
