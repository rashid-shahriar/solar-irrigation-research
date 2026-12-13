"""FAO-56 Penman-Monteith ET0 and Boro rice paddy irrigation demand model."""

from pathlib import Path
import numpy as np
import pandas as pd
import yaml

from climate import CLIMATE_DIR, fetch_nasa_power_daily

ROOT = Path(__file__).resolve().parent.parent


def compute_fao56_et0(daily_df: pd.DataFrame, lat_deg: float, elev_m: float) -> pd.Series:
    """Compute daily reference evapotranspiration ET0 (mm/day) via FAO-56 Penman-Monteith."""
    j = daily_df.index.day_of_year.to_numpy(dtype=float)
    tmax = daily_df["T2M_MAX"].to_numpy(dtype=float)
    tmin = daily_df["T2M_MIN"].to_numpy(dtype=float)
    tmean = 0.5 * (tmax + tmin)
    rh = daily_df["RH2M"].to_numpy(dtype=float)
    u2 = daily_df["WS2M"].to_numpy(dtype=float)
    rs = daily_df["ALLSKY_SFC_SW_DWN"].to_numpy(dtype=float)  # MJ/m2/day

    # Atmospheric pressure (kPa) & psychrometric constant (kPa/C)
    p_atm = 101.3 * ((293.0 - 0.0065 * elev_m) / 293.0) ** 5.26
    gamma = 0.000665 * p_atm

    # Saturation & actual vapor pressure (kPa)
    es_tmax = 0.6108 * np.exp((17.27 * tmax) / (tmax + 237.3))
    es_tmin = 0.6108 * np.exp((17.27 * tmin) / (tmin + 237.3))
    es = 0.5 * (es_tmax + es_tmin)
    ea = (rh / 100.0) * es

    # Slope of saturation vapor pressure curve (kPa/C)
    delta = (4098.0 * (0.6108 * np.exp((17.27 * tmean) / (tmean + 237.3)))) / ((tmean + 237.3) ** 2)

    # Extraterrestrial & clear-sky solar radiation (MJ/m2/day)
    phi = np.radians(lat_deg)
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * j / 365.0)
    decl = 0.409 * np.sin(2.0 * np.pi * j / 365.0 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(decl), -1.0, 1.0))
    ra = (24.0 * 60.0 / np.pi) * 0.0820 * dr * (
        ws * np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.sin(ws)
    )
    rso = (0.75 + 2.0e-5 * elev_m) * ra

    # Net shortwave & net longwave radiation (MJ/m2/day)
    rns = (1.0 - 0.23) * rs
    rs_rso = np.clip(rs / np.maximum(rso, 1e-6), 0.3, 1.0)
    sigma = 4.903e-9
    rnl = (
        sigma
        * 0.5
        * ((tmax + 273.16) ** 4 + (tmin + 273.16) ** 4)
        * (0.34 - 0.14 * np.sqrt(np.maximum(ea, 0.0)))
        * (1.35 * rs_rso - 0.35)
    )
    rn = rns - rnl

    num = 0.408 * delta * rn + gamma * (900.0 / (tmean + 273.0)) * u2 * np.maximum(es - ea, 0.0)
    den = delta + gamma * (1.0 + 0.34 * u2)
    et0 = np.maximum(num / den, 0.0)
    return pd.Series(et0, index=daily_df.index, name="et0_mm")


def build_boro_kc_series(year: int, crop_cfg: dict) -> pd.DataFrame:
    """Build daily Kc, ponding status, and land-preparation demand for one Boro season."""
    transplant_date = pd.Timestamp(year=year, month=crop_cfg["transplant_month"], day=crop_cfg["transplant_day"])
    prep_days = int(crop_cfg["land_prep_days"])
    prep_start = transplant_date - pd.Timedelta(days=prep_days)

    s_ini = int(crop_cfg["stage_days"]["initial"])
    s_dev = int(crop_cfg["stage_days"]["development"])
    s_mid = int(crop_cfg["stage_days"]["mid"])
    s_late = int(crop_cfg["stage_days"]["late"])
    total_field_days = s_ini + s_dev + s_mid + s_late
    harvest_end = transplant_date + pd.Timedelta(days=total_field_days - 1)
    drain_days = int(crop_cfg["terminal_drain_days"])

    kc_ini = float(crop_cfg["kc"]["initial"])
    kc_mid = float(crop_cfg["kc"]["mid"])
    kc_end = float(crop_cfg["kc"]["end"])

    dates = pd.date_range(prep_start, harvest_end, freq="D")
    rows = []
    for d in dates:
        day_rel = (d - transplant_date).days
        if day_rel < 0:
            stage = "land_prep"
            kc = 0.0
            prep_mm = float(crop_cfg["land_prep_water_mm"]) / prep_days
            perc_mm = 0.0
            ponded = False
        else:
            prep_mm = 0.0
            if day_rel < s_ini:
                stage = "initial"
                kc = kc_ini
            elif day_rel < s_ini + s_dev:
                stage = "development"
                frac = (day_rel - s_ini + 1) / s_dev
                kc = kc_ini + frac * (kc_mid - kc_ini)
            elif day_rel < s_ini + s_dev + s_mid:
                stage = "mid"
                kc = kc_mid
            else:
                stage = "late"
                frac = (day_rel - (s_ini + s_dev + s_mid) + 1) / s_late
                kc = kc_mid + frac * (kc_end - kc_mid)

            ponded = day_rel < (total_field_days - drain_days)
            perc_mm = float(crop_cfg["percolation_mm_day"]) if ponded else 0.0

        rows.append({
            "date": d,
            "stage": stage,
            "kc": kc,
            "land_prep_mm": prep_mm,
            "perc_mm": perc_mm,
            "ponded": ponded,
        })
    return pd.DataFrame(rows).set_index("date")


def simulate_boro_demand_year(daily_year_df: pd.DataFrame, year: int, crop_cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Simulate daily Boro paddy water balance and net/gross irrigation demand for one year."""
    sched = build_boro_kc_series(year, crop_cfg)
    merged = sched.join(daily_year_df[["et0_mm", "PRECTOTCORR"]], how="left")
    if merged["et0_mm"].isna().any():
        raise ValueError(f"Missing daily climate data inside Boro season for year {year}")

    bund_max = float(crop_cfg["bund_height_mm"])
    d_target = float(crop_cfg["target_ponding_mm"])
    d_trigger = float(crop_cfg["trigger_ponding_mm"])
    eff = float(crop_cfg["field_application_eff"])

    ponding_mm = 0.0
    etc_list, net_ir_list, gross_ir_list, runoff_list, eff_rain_list, depth_list = [], [], [], [], [], []

    for _, row in merged.iterrows():
        rain = float(row["PRECTOTCORR"])
        etc = float(row["kc"] * row["et0_mm"])
        perc = float(row["perc_mm"])
        prep = float(row["land_prep_mm"])

        if row["stage"] == "land_prep":
            # Rain offsets part of land-preparation water; no standing pond until end of prep
            net_ir = max(0.0, prep - rain)
            eff_rain = min(rain, prep)
            runoff = max(0.0, rain - prep)
            # Final day of land prep leaves initial standing water ~15 mm if we want, or start day 0 from 0
        else:
            prev_depth = ponding_mm
            bal = prev_depth + rain - etc - perc
            if bal > bund_max:
                runoff = bal - bund_max
                eff_rain = max(0.0, rain - runoff)
                bal = bund_max
            else:
                runoff = 0.0
                eff_rain = rain

            if row["ponded"] and bal < d_trigger:
                net_ir = max(0.0, d_target - bal)
                ponding_mm = bal + net_ir
            elif (not row["ponded"]) and bal < 0.0:
                # Terminal drainage: only supply if root-zone/surface deficit goes negative (prevent stress until final 5 days)
                net_ir = max(0.0, -bal)
                ponding_mm = 0.0
            else:
                net_ir = 0.0
                ponding_mm = bal if d_trigger < 0 else max(0.0, bal)

        etc_list.append(etc)
        net_ir_list.append(net_ir)
        gross_ir_list.append(net_ir / eff)
        runoff_list.append(runoff)
        eff_rain_list.append(eff_rain)
        depth_list.append(ponding_mm)

    merged["etc_mm"] = etc_list
    merged["net_irr_mm"] = net_ir_list
    merged["gross_irr_mm"] = gross_ir_list
    merged["runoff_mm"] = runoff_list
    merged["eff_rain_mm"] = eff_rain_list
    merged["pond_depth_mm"] = depth_list

    summary = {
        "year": year,
        "et0_total_mm": round(float(merged["et0_mm"].sum()), 1),
        "etc_total_mm": round(float(merged["etc_mm"].sum()), 1),
        "rain_total_mm": round(float(merged["PRECTOTCORR"].sum()), 1),
        "eff_rain_mm": round(float(merged["eff_rain_mm"].sum()), 1),
        "perc_total_mm": round(float(merged["perc_mm"].sum()), 1),
        "land_prep_mm": round(float(merged["land_prep_mm"].sum()), 1),
        "net_irr_mm": round(float(merged["net_irr_mm"].sum()), 1),
        "gross_irr_mm": round(float(merged["gross_irr_mm"].sum()), 1),
    }
    return merged, summary


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "godagari_baseline.yaml").read_text())
    site = cfg["site"]
    crop_cfg = cfg["crop_boro"]

    daily = fetch_nasa_power_daily(
        site["latitude"], site["longitude"], 2001, 2024,
        cache_path=CLIMATE_DIR / "nasa_power_daily_godagari_2001_2024.json",
    )
    daily["et0_mm"] = compute_fao56_et0(daily, site["latitude"], site["dem_elevation_m"])

    summaries = []
    for y in range(2001, 2025):
        _, s = simulate_boro_demand_year(daily, y, crop_cfg)
        summaries.append(s)

    sum_df = pd.DataFrame(summaries)
    sum_df.to_csv(ROOT / "data" / "processed" / "godagari_boro_demand_2001_2024.csv", index=False)
    print("24-year Boro demand summary (Godagari, 2001-2024):")
    print(sum_df.describe().loc[["min", "25%", "50%", "75%", "max"]].round(1).to_string())

    # Identify representative dry, normal (median), and wet Boro years by net irrigation demand
    s_sorted = sum_df.sort_values("net_irr_mm").reset_index(drop=True)
    wet_row = s_sorted.iloc[0]
    med_row = s_sorted.iloc[len(s_sorted) // 2]
    dry_row = s_sorted.iloc[-1]
    print("\nRepresentative Boro years (wettest/lowest demand, median, driest/highest demand):")
    print(pd.DataFrame([wet_row, med_row, dry_row]).to_string(index=False))


if __name__ == "__main__":
    main()
