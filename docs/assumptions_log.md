# Model Assumptions & Parameter Provenance Log

All model parameters used in [configs/godagari_baseline.yaml](file:///home/rashid/personal/research/version-1/configs/godagari_baseline.yaml) and [configs/barind_sites.yaml](file:///home/rashid/personal/research/version-1/configs/barind_sites.yaml), with units, values, sensitivity ranges, and sources.

| Category | Parameter | Value Used | Sensitivity / Bounds Tested | Source / Justification |
|---|---|---:|---|---|
| **Study Sites** | Godagari (`GT8134029`) | `24.53°N, 88.41°E`, DEM `34.0 m` | 3 High Barind districts | Jameel et al. (2022) HydroShare BWDB well inventory; Copernicus DEM 90m via Open-Meteo Elevation API |
| **Study Sites** | Nachole (`GT7056006`) | `24.68°N, 88.43°E`, DEM `36.0 m` | 3 High Barind districts | Jameel et al. (2022); Copernicus DEM 90m |
| **Study Sites** | Sapahar (`GT6486051`) | `25.10°N, 88.57°E`, DEM `39.0 m` | 3 High Barind districts | Jameel et al. (2022); Copernicus DEM 90m |
| **Groundwater** | Monthly static depth (`dtw_m`) | `12.87–25.00 m` across sites/months | Scenario offsets `+0 / +3 / +6 / +9 m` | Computed as `DEM − GWL` from Jameel et al. (2022) 2000–2014 monthly means |
| **Groundwater** | Seasonal abstraction cap | `1,000 / 850 / 700 mm` | LHS `500–1,300 mm` | Transparent scenario bounds bracketed around Alam et al. (2025) Boro water use (`694–1,014 mm`) |
| **Aquifer** | Saturated thickness (`Hst`) | `200.0 m` | Fixed regional baseline | MacDonald et al. (2016) shapefile bundled in Zuffinetti et al. (2026) (`Lower ganges + Bram`) |
| **Aquifer** | Specific yield (`Sy`) | `0.14` | `0.04 – 0.20` | MacDonald et al. (2016) regional `Sy_mean`, `Sy_lr`, `Sy_upper` for Barind districts |
| **Aquifer** | Transmissivity (`T`) | `0.138889 m²/s` (`12,000 m²/d`) | `0.005 – 0.1389 m²/s` | Zuffinetti et al. (2026) `rasterized_Transmissivity.py` (`K = 60 m/d × 200 m`); `0.005 m²/s` tests semi-confined Barind clay |
| **Aquifer** | Multi-year DTW trend | `-0.12 to -0.14 m/yr` | Represented via `+3 / +6 / +9 m` offsets | MacDonald et al. (2016) district water-level trend (`RECL_mpyr`) |
| **Climate** | Hourly GHI & 2m Temp | 2006, 2013–2024 | 13 historical years (dry/normal/wet) | NASA POWER Hourly API (`ALLSKY_SFC_SW_DWN` in `MJ/hr` → `W/m²`, `T2M` in `°C`) |
| **Climate** | Daily weather & rainfall | 2001–2024 | 24-year Boro climatology | NASA POWER Daily API (`PRECTOTCORR`, `T2M_MAX/MIN`, `RH2M`, `WS2M`, `ALLSKY_SFC_SW_DWN`) |
| **PV & Pump** | Optimal PV tilt & albedo | Zuffinetti latitude formula, `albedo = 0.20` | Standard south-facing fixed tilt | Zuffinetti et al. (2026) `rasterized_Gpv.py` + `pvlib` (`disc` + `isotropic`) |
| **PV & Pump** | Temp coeff `gamma` & `NOCT` | `-0.004 /°C`, `44.0 °C` | Standard crystalline Si assumptions | Zuffinetti et al. (2026) `Main_GWPS_model.py` |
| **PV & Pump** | Motor-pump efficiency `eta` | `0.35` (constant baseline) | `0.28 – 0.42` + part-load curve (`peak 0.42`) | Zuffinetti et al. (2026) `Main_GWPS_model.py`; curve sensitivity in `extensions_awd_pumpcurve.py` |
| **PV & Pump** | Starting threshold `Pmp0` | `0.20 × pump_rated_w` | Decoupled `pump_rated_w` ∈ `[0.45, 1.15] Ppeak` | Zuffinetti et al. (2026) `Main_GWPS_model.py` (`0.2 * Ppeak`), generalized to independent pump rating |
| **Hydraulics** | Well & pipe losses (`rb, K, beta, vu`) | `0.10 m`, `1.7e4`, `5.0e4`, `8.9e2` | Fixed standard borehole geometry | Zuffinetti et al. (2026) `Main_GWPS_model.py` & `Theis.py` |
| **Crop (Boro)** | Land preparation | `10 days` (`150 mm`), `Jan 5–14` | Pre-transplanting saturation | Standard FAO/BRRI puddling requirement |
| **Crop (Boro)** | Growing stages & `Kc` | `25/30/40/25 d` (`Jan 15–May 14`), `Kc = 1.05 / 1.20 / 0.75` | Continuous ponding vs. Safe AWD | FAO-56 Table 11/12 paddy rice + Bangladesh Boro calendar |
| **Crop (Boro)** | Percolation & application eff. | `2.0 mm/d` (`1.0 mm/d` AWD), `eff = 0.85` | `1.5 – 3.0 mm/d` | Barind clay terrace seepage; buried uPVC distribution; calibrated against Alam et al. (2025) `694–1,014 mm` |
| **Economics** | Discount rate & project life | `6%`, `20 yr` (`pump life 10 yr`) | `4% – 8%` | Standard South Asia solar irrigation lifecycle assumptions |
| **Economics** | Component CAPEX & O&M | PV `$0.45/W`, Pump `$0.55/W`, Tank `$45/m³`, Borehole `$1,200`, O&M `2%/yr` | PV CAPEX `±25%` | Published South Asia / IDCOL / IRENA solar pumping cost ranges |
