# Data Sources & Variable Reference

All public datasets, literature benchmarks, and column definitions used in this project, saved in one place.

---

## 1. Public Datasets Used

### 1) Bangladesh Groundwater Levels (2000–2014 Monthly Means)
- **Source:** Jameel, M. Y. (2022). *Groundwater level in Bangladesh.* CUAHSI HydroShare (BWDB monitoring wells).
- **Dataset page:** https://www.hydroshare.org/resource/41851504761a4ea89ccf5a8553447298/
- **Direct files:**
  - `https://www.hydroshare.org/resource/41851504761a4ea89ccf5a8553447298/data/contents/monthly_groundwater_levels.xlsx`
  - `https://www.hydroshare.org/resource/41851504761a4ea89ccf5a8553447298/data/contents/GW_locations_metadata.csv`
- **Local files:** `data/raw/groundwater_jameel2022/` and `data/processed/barind_3sites_monthly_dtw.csv`
- **Selected High Barind sites:**
  - `godagari` (`GT8134029`, Rajshahi): `24.53°N, 88.41°E`, DEM `34.0 m`, DTW `18.37 m` (Oct) – `25.00 m` (Apr)
  - `nachole` (`GT7056006`, Chapainawabganj): `24.68°N, 88.43°E`, DEM `36.0 m`, DTW `12.87 m` (Oct) – `20.65 m` (Apr)
  - `sapahar` (`GT6486051`, Naogaon): `25.10°N, 88.57°E`, DEM `39.0 m`, DTW `14.94 m` (Oct) – `24.39 m` (Apr)

### 2) Ground Surface Elevation (Copernicus GLO-90 DEM)
- **Source:** Open-Meteo Elevation API (Copernicus DEM 90m).
- **Docs:** https://open-meteo.com/en/docs/elevation-api
- **Endpoint:** `https://api.open-meteo.com/v1/elevation`
- **Use:** Converts well water levels (m asl) to depth-to-water below ground (`DTW = DEM − GWL`).

### 3) Solar Radiation & Weather (2001–2024 Daily, 2006 & 2013–2024 Hourly)
- **Source:** NASA POWER Agroclimatology API (`ALLSKY_SFC_SW_DWN`, `T2M`, `T2M_MAX`, `T2M_MIN`, `RH2M`, `WS2M`, `PRECTOTCORR`).
- **Portal:** https://power.larc.nasa.gov/data-access-viewer/
- **API endpoints (in `src/climate.py`):**
  - Daily: `https://power.larc.nasa.gov/api/temporal/daily/point`
  - Hourly: `https://power.larc.nasa.gov/api/temporal/hourly/point`

### 4) Aquifer Properties & Solar-Pump Physics Reference
- **Aquifer layers:** MacDonald et al. (2016), *Nature Geoscience* (`DOI: 10.1038/ngeo2791`) — Barind specific yield `0.14` (range `0.04–0.20`), thickness `200 m`, trend `-0.12 to -0.14 m/yr`.
- **Pump & wellbore physics:** Zuffinetti et al. (2026), *Applied Energy* 406, 127268 (`DOI: 10.1016/j.apenergy.2025.127268`; Zenodo `17961240`, CC-BY 4.0: https://zenodo.org/records/17961240).

### 5) Crop Water & Bangladesh Empirical Benchmark
- **ET₀ & crop coefficients:** Allen et al. (1998), *FAO Irrigation and Drainage Paper No. 56*.
- **Empirical Boro water use check:** Alam et al. (2025), *Nature Water* 3, 1411–1423 (`DOI: 10.1038/s44221-025-00534-4`) — observed solar Boro plot water use `694–1,014 mm`.

---

## 2. Dataset Columns (`data/processed/simple_solar_water_dataset.csv`)

1,950 rows total: `1,500` training (`2006, 2013–2021`) and `450` held-out test (`2022–2024`).

### Input Features (`X`: `x1`–`x13`)
- `x1` `ppeak_w`: Solar PV capacity (`W`, `1,500.50 – 9,996.10`)
- `x2` `pump_rated_w`: Motor-pump rated power (`W`, `1,000.00 – 8,000.00`)
- `x3` `tank_volume_m3`: Storage tank volume (`m³`, `0.00 – 149.94`)
- `x4` `area_ha`: Irrigated Boro command area (`ha`, `0.50 – 2.50`)
- `x5` `boro_mean_dtw_m`: Mean Boro depth-to-water (`m`, `19.18 – 31.89`)
- `x6` `dtw_apr_m`: April deepest-month depth-to-water (`m`, `20.66 – 32.99`)
- `x7` `abstraction_cap_mm`: Seasonal groundwater pumping cap (`mm`, `500.00 – 1,299.90`)
- `x8` `boro_mean_gpv_w_m2`: Mean daytime tilted POA irradiance (`W/m²`, `399.68 – 469.60`)
- `x9` `boro_solar_kwh_m2`: Total seasonal tilted solar energy (`kWh/m²`, `597.20 – 707.18`)
- `x10` `boro_mean_temp_c`: Mean daytime air temperature (`°C`, `25.80 – 31.14`)
- `x11` `boro_rain_mm`: Total seasonal rainfall (`mm`, `77.00 – 382.90`)
- `x12` `boro_et0_mm`: Total seasonal FAO-56 ET₀ (`mm`, `480.00 – 727.20`)
- `x13` `demand_mm`: Total gross Boro irrigation demand (`mm`, `779.70 – 1,230.10`)

### Target Outputs (`Y`: `y1`–`y2`)
- `y1` `solar_utilization_pct`: `%` of potential PV electricity used for pumping (`11.68 – 93.69%`)
- `y2` `reliability`: Share of Boro demand met within groundwater cap (`0.12 – 1.00`)

### Extra Reference Columns (not used in `X`)
- `split`: Time-based split (`train` ≤2021, `test` 2022–2024)
- `site_key`: Barind site (`godagari`, `nachole`, `sapahar`)
- `year`: Historical weather year (`2006`, `2013–2024`)
- `pv_potential_kwh`: Total potential seasonal PV DC energy (`kWh`, `835.50 – 6,154.80`)
- `pv_used_kwh`: PV electrical energy actually used for pumping (`kWh`, `493.00 – 4,872.80`)
- `pumped_mm`: Total seasonal groundwater extracted (`mm`, `124.80 – 1,220.50`)
