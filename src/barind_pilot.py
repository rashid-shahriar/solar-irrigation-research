"""Run Zuffinetti et al. (2026) PV groundwater pump physics model for a Barind site."""

from pathlib import Path
import json
import sys
import time
import yaml
import numpy as np
import pandas as pd
import pvlib

ROOT = Path(__file__).resolve().parent.parent
ZUFF_DIR = ROOT / "references" / "zuffinetti2026" / "Code_python" / "GWPS_models"
sys.path.insert(0, str(ZUFF_DIR))

from Power_block import Power_block  # noqa: E402
from Hmp import Hmp  # noqa: E402
from quadratic_losses import quadratic_losses  # noqa: E402
from Theis import Theis  # noqa: E402

MONTH_COLS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]


def load_well_dtw(station_id: str, dem_m: float) -> pd.DataFrame:
    """Extract monthly groundwater level and depth-to-water for a BWDB well."""
    xlsx = ROOT / "data" / "raw" / "groundwater_jameel2022" / "monthly_groundwater_levels.xlsx"
    df = pd.read_excel(xlsx)
    row = df.loc[df["StationID"].astype(str) == station_id]
    if row.empty:
        raise ValueError(f"StationID {station_id} not found in {xlsx}")
    row = row.iloc[0]
    records = []
    for idx, m in enumerate(MONTH_COLS, start=1):
        gwl_masl = float(row[m])
        records.append({
            "month": idx,
            "month_name": m,
            "gwl_masl": gwl_masl,
            "dem_m": dem_m,
            "dtw_m": dem_m - gwl_masl,
        })
    out = pd.DataFrame(records)
    out.to_csv(ROOT / "data" / "processed" / f"{station_id.lower()}_monthly_dtw.csv", index=False)
    return out


def compute_poa_from_nasa_power(json_path: Path, lat: float, lon: float, albedo: float = 0.2) -> pd.DataFrame:
    """Convert NASA POWER hourly GHI (MJ/m2/hr) and T2M (C) to POA irradiance (W/m2)."""
    raw = json.loads(json_path.read_text())
    ghi_unit = raw["parameters"]["ALLSKY_SFC_SW_DWN"]["units"]
    if ghi_unit != "MJ/hr":
        raise ValueError(f"Unexpected NASA POWER irradiance unit: {ghi_unit}")

    params = raw["properties"]["parameter"]
    keys = sorted(params["ALLSKY_SFC_SW_DWN"].keys())
    times_start = pd.to_datetime(keys, format="%Y%m%d%H", utc=True)
    # NASA POWER hourly values represent the 1-hour interval starting at timestamp; use midpoint for solar geometry.
    times_mid = times_start + pd.Timedelta(minutes=30)

    ghi_w = np.array([params["ALLSKY_SFC_SW_DWN"][k] for k in keys], dtype=float) * (1e6 / 3600.0)
    temp_c = np.array([params["T2M"][k] for k in keys], dtype=float)
    ghi_w = np.where(ghi_w < 0, 0.0, ghi_w)

    # Optimal tilt formula from Zuffinetti et al. (2026) rasterized_Gpv.py
    surf_tilt = 1.3793 + (1.2011 + (-0.014404 + 0.000080509 * lat) * lat) * lat
    if 0 <= surf_tilt < 10:
        surf_tilt = 10.0
    surf_azimuth = 180.0

    solpos = pvlib.solarposition.get_solarposition(times_mid, lat, lon)
    zenith = solpos["apparent_zenith"]
    azimuth = solpos["azimuth"]

    ghi_series = pd.Series(ghi_w, index=times_mid)
    dni = np.clip(pvlib.irradiance.disc(ghi_series, zenith, times_mid.day_of_year)["dni"], 0.0, None)
    dhi = np.clip(ghi_series.values - dni * np.cos(np.radians(zenith.values)), 0.0, None)

    poa = pvlib.irradiance.get_total_irradiance(
        surface_tilt=surf_tilt,
        surface_azimuth=surf_azimuth,
        solar_zenith=zenith,
        solar_azimuth=azimuth,
        dni=dni,
        ghi=ghi_series,
        dhi=pd.Series(dhi, index=times_mid),
        albedo=albedo,
        model="isotropic",
    )

    return pd.DataFrame({
        "time_utc": times_start,
        "time_bst": times_start.tz_convert("Asia/Dhaka"),
        "ghi_w_m2": ghi_w,
        "gpv_w_m2": poa["poa_global"].fillna(0.0).clip(lower=0.0).values,
        "temp_c": temp_c,
    })


def run_zuffinetti_point(
    gpv: np.ndarray,
    temp: np.ndarray,
    hbs: float,
    hst: float,
    t_m2_s: float,
    sy: float,
    ppeak: float,
    cfg: dict,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Run Zuffinetti's Power_block + Hmp + quadratic_losses + Theis on a single 1x1 site."""
    pv = cfg["pv_pump"]
    n_days = len(gpv) // 24
    time_step = int(pv["time_step_min"])
    dt = int(pv["shutdown_dt_min"])

    gpv_3d = gpv.reshape(1, 1, -1).astype(np.float32)
    temp_3d = temp.reshape(1, 1, -1).astype(np.float32)

    hbs_mat = np.array([[hbs]], dtype=np.float32)
    hst_mat = np.array([[hst]], dtype=np.float32)
    hmp_mat = Hmp(hbs_mat, hst_mat)
    t_mat = np.array([[t_m2_s]], dtype=np.float32)
    s_mat = np.array([[sy]], dtype=np.float32)
    rb_mat = np.array([[pv["borehole_radius_m"]]], dtype=np.float32)
    k_mat = np.array([[pv["junction_loss_k"]]], dtype=np.float32)
    nu_mat = np.array([[pv["pipe_loss_nu"]]], dtype=np.float32)
    beta_mat = np.array([[pv["borehole_loss_beta"]]], dtype=np.float32)
    eta_mat = np.array([[pv["eta_motor_pump"]]], dtype=np.float32)
    ppeak_mat = np.array([[ppeak]], dtype=np.float32)
    pmp0_mat = np.array([[pv["pmp0_fraction"] * ppeak]], dtype=np.float32)
    gamma_mat = np.array([[pv["gamma_per_c"]]], dtype=np.float32)
    noct_mat = np.array([[pv["noct_c"]]], dtype=np.float32)

    p_mat = Power_block(
        "IGB", "PV", ppeak_mat, eta_mat, time_step, n_days,
        Gpv=gpv_3d, gamma_mat=gamma_mat, NOCT_mat=noct_mat, temp=temp_3d, Pmp0_mat=pmp0_mat,
    )
    lam_mat = quadratic_losses(hmp_mat, nu_mat, k_mat, beta_mat)

    t0 = time.time()
    q_list, stop_min, hb_list = Theis(
        hbs_mat, hst_mat, hmp_mat, t_mat, s_mat, rb_mat, beta_mat, p_mat, lam_mat,
        time_step, n_days * 24 * 60, 0, 0, dt,
    )
    elapsed = time.time() - t0
    return np.array(q_list, dtype=float), np.array(hb_list, dtype=float), float(stop_min), elapsed


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "godagari_baseline.yaml").read_text())
    site = cfg["site"]
    aq = cfg["aquifer"]

    dtw_df = load_well_dtw(site["station_id"], site["dem_elevation_m"])
    hbs_mean = float(dtw_df["dtw_m"].mean())
    hbs_apr = float(dtw_df.loc[dtw_df["month"] == 4, "dtw_m"].iloc[0])
    hbs_boro = float(dtw_df.loc[dtw_df["month"].isin(cfg["simulation"]["boro_months"]), "dtw_m"].mean())
    print(f"Site {site['name']} ({site['station_id']}): mean DTW={hbs_mean:.2f} m, Boro-mean={hbs_boro:.2f} m, April-worst={hbs_apr:.2f} m")

    climate_json = ROOT / "data" / "raw" / "climate" / "nasa_power_hourly_godagari_2024.json"
    met = compute_poa_from_nasa_power(climate_json, site["latitude"], site["longitude"], cfg["pv_pump"]["albedo"])
    boro_mask = met["time_bst"].dt.month.isin(cfg["simulation"]["boro_months"]).values
    boro_days = met.loc[boro_mask, "time_bst"].dt.date.nunique()

    cases = [
        ("annual_mean_DTW", hbs_mean, aq["transmissivity_m2_s"]),
        ("april_worst_DTW", hbs_apr, aq["transmissivity_m2_s"]),
        ("april_low_T_barind", hbs_apr, 0.005),  # ~432 m2/day local semi-confined sensitivity
    ]

    summary_rows = []
    hourly_3kw = None
    for case_name, hbs_val, t_val in cases:
        for ppeak in cfg["pv_pump"]["ppeak_w_list"]:
            q_m3_s, hb_m, stop_min, elapsed = run_zuffinetti_point(
                met["gpv_w_m2"].values, met["temp_c"].values,
                hbs_val, aq["saturated_thickness_m"], t_val, aq["specific_yield"],
                ppeak, cfg,
            )
            vol_hr = q_m3_s * 3600.0
            ann_m3_day = vol_hr.sum() / 366.0
            boro_total_m3 = vol_hr[boro_mask].sum()
            boro_m3_day = boro_total_m3 / boro_days
            active_hrs = int((q_m3_s > 0).sum())
            max_drawdown = float((hb_m - hbs_val).max())

            summary_rows.append({
                "case": case_name,
                "hbs_m": round(hbs_val, 2),
                "T_m2_s": t_val,
                "Ppeak_W": ppeak,
                "annual_m3_day": round(ann_m3_day, 2),
                "boro_m3_day": round(boro_m3_day, 2),
                "boro_total_m3": round(boro_total_m3, 1),
                "active_hours_yr": active_hrs,
                "stop_hours_yr": round(stop_min / 60.0, 1),
                "max_drawdown_m": round(max_drawdown, 2),
                "runtime_s": round(elapsed, 2),
            })
            if case_name == "april_worst_DTW" and ppeak == 3000:
                hourly_3kw = met.copy()
                hourly_3kw["q_m3_hr"] = vol_hr
                hourly_3kw["hb_m"] = hb_m

    res_df = pd.DataFrame(summary_rows)
    res_df.to_csv(ROOT / "data" / "processed" / "godagari_pilot_2024_results.csv", index=False)
    if hourly_3kw is not None:
        hourly_3kw.to_csv(ROOT / "data" / "processed" / "godagari_pilot_2024_hourly_3kW.csv", index=False)

    print("\nSimulation summary (Godagari 2024, Zuffinetti physics):")
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()
