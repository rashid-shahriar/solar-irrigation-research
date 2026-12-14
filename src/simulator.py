"""Coupled hourly PV-pump-aquifer-tank-crop simulator for Barind solar irrigation."""

from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np
from numpy.polynomial.polynomial import Polynomial
import pandas as pd
from scipy.special import expn
import yaml

from climate import CLIMATE_DIR, fetch_nasa_power_daily, fetch_nasa_power_hourly_year
from cropwater import compute_fao56_et0, simulate_boro_demand_year

ROOT = Path(__file__).resolve().parent.parent
ZUFF_DIR = ROOT / "references" / "zuffinetti2026" / "Code_python" / "GWPS_models"
sys.path.insert(0, str(ZUFF_DIR))
from quadratic_losses import quadratic_losses  # noqa: E402


@dataclass(frozen=True)
class Design:
    ppeak_w: float
    pump_rated_w: float
    tank_volume_m3: float
    area_ha: float = 1.0


def capital_recovery_factor(r: float, n: int) -> float:
    return (r * (1.0 + r) ** n) / ((1.0 + r) ** n - 1.0)


def compute_annualized_cost(design: Design, econ: dict) -> dict:
    """Compute CAPEX and annualized lifecycle cost (USD/yr) for a PV-pump-tank design."""
    r = float(econ["discount_rate"])
    pv_cost = design.ppeak_w * float(econ["pv_capex_per_w"])
    pump_cost = design.pump_rated_w * float(econ["pump_capex_per_w"])
    tank_cost = design.tank_volume_m3 * float(econ["tank_capex_per_m3"])
    fixed_cost = float(econ["borehole_fixed_capex"])

    total_capex = pv_cost + pump_cost + tank_cost + fixed_cost
    ann_pv = pv_cost * capital_recovery_factor(r, int(econ["pv_life_yr"]))
    ann_pump = pump_cost * capital_recovery_factor(r, int(econ["pump_life_yr"]))
    ann_tank = tank_cost * capital_recovery_factor(r, int(econ["tank_life_yr"]))
    ann_fixed = fixed_cost * capital_recovery_factor(r, int(econ["project_life_yr"]))
    ann_om = total_capex * float(econ["om_fraction_of_capex"])

    return {
        "capex_usd": round(total_capex, 1),
        "annualized_cost_usd": round(ann_pv + ann_pump + ann_tank + ann_fixed + ann_om, 1),
    }


def compute_pv_pump_power(
    gpv_w_m2: np.ndarray,
    temp_c: np.ndarray,
    ppeak_w: float,
    pump_rated_w: float,
    pv_cfg: dict,
    return_pv_dc: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Compute hourly hydraulic-equivalent electrical power (W) supplied to the motor-pump."""
    gamma = float(pv_cfg["gamma_per_c"])
    noct = float(pv_cfg["noct_c"])
    eta = float(pv_cfg["eta_motor_pump"])
    pmp0 = float(pv_cfg["pmp0_fraction"]) * pump_rated_w

    t_cell = temp_c + ((noct - 20.0) / 800.0) * gpv_w_m2
    p_pv_dc = np.maximum(gpv_w_m2 * ppeak_w * (1.0 + gamma * (t_cell - 25.0)) / 1000.0, 0.0)
    p_avail = np.minimum(p_pv_dc, pump_rated_w)
    p_hyd = np.where(p_avail <= pmp0, 0.0, p_avail * eta)
    if return_pv_dc:
        return p_hyd, p_pv_dc
    return p_hyd


def precompute_well_function(n_steps: int, time_step_min: int, rb: float, sy: float, t_m2_s: float) -> np.ndarray:
    """Precompute Zuffinetti's step-response Theis well function vector wf[0..n_steps-1]."""
    steps = np.arange(1, n_steps + 1, dtype=float)
    u = (rb ** 2) * sy / (4.0 * t_m2_s * (60.0 * time_step_min * steps))
    e_vals = expn(1, u)
    wf = np.empty(n_steps, dtype=float)
    wf[0] = e_vals[0] / (4.0 * np.pi * t_m2_s)
    if n_steps > 1:
        wf[1:] = (e_vals[1:] - e_vals[:-1]) / (4.0 * np.pi * t_m2_s)
    return wf


def simulate_season(
    design: Design,
    met_hourly: pd.DataFrame,
    crop_daily: pd.DataFrame,
    monthly_dtw: pd.Series,
    gw_scenario: dict,
    cfg: dict,
    auto_shutoff: bool = True,
) -> tuple[dict, pd.DataFrame]:
    """
    Simulate one Boro season at hourly resolution coupling PV, Zuffinetti Theis well hydraulics,
    monthly groundwater depth + scenario offset, storage tank, crop demand, and abstraction cap.
    """
    aq = cfg["aquifer"]
    pv_cfg = cfg["pv_pump"]

    # Align hourly window to Boro season (BST calendar dates)
    start_date = crop_daily.index.min()
    end_date = crop_daily.index.max()
    met_bst_date = met_hourly["time_bst"].dt.tz_localize(None).dt.normalize()
    mask = (met_bst_date >= start_date) & (met_bst_date <= end_date)
    met_win = met_hourly.loc[mask].reset_index(drop=True)
    n_steps = len(met_win)

    dtw_offset = float(gw_scenario["dtw_offset_m"])
    cap_mm = float(gw_scenario["abstraction_cap_mm"])
    cap_m3 = cap_mm * 10.0 * design.area_ha

    months = met_win["time_bst"].dt.month.to_numpy()
    hbs_series = monthly_dtw.loc[months].to_numpy(dtype=float) + dtw_offset
    hbs_ref = float(hbs_series.mean())
    hst = float(aq["saturated_thickness_m"])
    hmp = float(hbs_series.max() + min(hst, 60.0))

    t_m2_s = float(aq["transmissivity_m2_s"])
    sy = float(aq["specific_yield"])
    rb = float(pv_cfg["borehole_radius_m"])
    beta = float(pv_cfg["borehole_loss_beta"])
    lam = float(quadratic_losses(
        np.array([[hmp]], dtype=float),
        np.array([[float(pv_cfg["pipe_loss_nu"])]], dtype=float),
        np.array([[float(pv_cfg["junction_loss_k"])]], dtype=float),
        np.array([[beta]], dtype=float),
    )[0, 0])

    eta_pump = float(pv_cfg["eta_motor_pump"])
    p_hyd, p_pv_dc = compute_pv_pump_power(
        met_win["gpv_w_m2"].to_numpy(), met_win["temp_c"].to_numpy(),
        design.ppeak_w, design.pump_rated_w, pv_cfg, return_pv_dc=True,
    )
    pv_potential_kwh = float(p_pv_dc.sum() / 1000.0)
    pv_used_kwh = 0.0

    time_step_min = int(pv_cfg["time_step_min"])
    dt_min = int(pv_cfg["shutdown_dt_min"])
    shut_steps = max(1, dt_min // time_step_min)
    wf = precompute_well_function(n_steps, time_step_min, rb, sy, t_m2_s)
    wf_rev = wf[::-1]

    # Map daily gross irrigation demand (m3) by BST calendar date; supply continuously over 06:00-17:00 BST
    bst_dates = met_win["time_bst"].dt.tz_localize(None).dt.normalize()
    bst_hours = met_win["time_bst"].dt.hour.to_numpy()
    daily_req_m3 = (crop_daily["gross_irr_mm"] * (10.0 * design.area_ha)).to_dict()

    q_arr = np.zeros(n_steps, dtype=float)
    hb_arr = np.zeros(n_steps, dtype=float)
    tank_arr = np.zeros(n_steps, dtype=float)
    delivered_arr = np.zeros(n_steps, dtype=float)
    unmet_arr = np.zeros(n_steps, dtype=float)
    overflow_arr = np.zeros(n_steps, dtype=float)

    tank_vol = 0.0
    tank_max = float(design.tank_volume_m3)
    cum_pump_m3 = 0.0
    stop_steps = 0
    cap_stop_hours = 0
    tank_full_hours = 0
    shutdown_until = -1

    current_date = None
    day_req_rem = 0.0
    total_req_m3 = 0.0

    for t in range(n_steps):
        d_t = bst_dates.iloc[t]
        h_t = int(bst_hours[t])
        if d_t != current_date:
            current_date = d_t
            day_req_rem = float(daily_req_m3.get(d_t, 0.0))
            total_req_m3 += day_req_rem

        hbs_t = hbs_series[t]
        somme = float(np.dot(q_arr[:t], wf_rev[n_steps - t:])) if t > 0 else 0.0

        # Headroom includes today's remaining daytime irrigation demand if inside 06:00-17:00 BST
        in_irr_window = (6 <= h_t <= 17)
        eff_headroom = (tank_max - tank_vol) + (day_req_rem if in_irr_window else 0.0)

        p_loop = 0.0 if t <= shutdown_until else p_hyd[t]
        if auto_shutoff and eff_headroom <= 1e-6:
            if p_loop > 0:
                tank_full_hours += 1
            p_loop = 0.0
        if cum_pump_m3 >= cap_m3 - 1e-6:
            if p_loop > 0:
                cap_stop_hours += 1
            p_loop = 0.0

        if p_loop <= 0.0:
            q_t = 0.0
        else:
            coeffs = [-p_loop / (1000.0 * 9.81), (hbs_t + somme), wf[0], lam]
            roots = Polynomial(coeffs).roots()
            valid = [r.real for r in roots if np.isreal(r) and r.real >= 0.0]
            if len(valid) == 1:
                q_t = valid[0]
                hbd = somme + q_t * wf[0] + beta * (q_t ** 2)
                if hbd + hbs_t > hmp:
                    q_t = 0.0
                    shutdown_until = t + shut_steps - 1
                    stop_steps += shut_steps
            else:
                q_t = 0.0
                shutdown_until = t + shut_steps - 1
                stop_steps += shut_steps

        orig_pumped_m3 = q_t * 3600.0
        pumped_m3 = orig_pumped_m3
        if cum_pump_m3 + pumped_m3 > cap_m3:
            pumped_m3 = max(0.0, cap_m3 - cum_pump_m3)
            q_t = pumped_m3 / 3600.0

        if auto_shutoff and pumped_m3 > eff_headroom:
            pumped_m3 = max(0.0, eff_headroom)
            q_t = pumped_m3 / 3600.0

        if orig_pumped_m3 > 0.0 and pumped_m3 > 0.0:
            pv_used_kwh += (p_loop / max(eta_pump, 1e-6)) * (pumped_m3 / orig_pumped_m3) / 1000.0

        q_arr[t] = q_t
        cum_pump_m3 += pumped_m3
        hb_arr[t] = somme + q_t * wf[0] + beta * (q_t ** 2) + hbs_t

        # Supply field demand during irrigation window (06:00-17:00 BST) from tank + pumped inflow
        tank_vol += pumped_m3
        if in_irr_window and day_req_rem > 0.0:
            deliv_t = min(tank_vol, day_req_rem)
            tank_vol -= deliv_t
            day_req_rem -= deliv_t
        else:
            deliv_t = 0.0

        # End of irrigation window (17:00 BST): any remaining daily request is unmet
        if h_t == 17 and day_req_rem > 0.0:
            unmet_t = day_req_rem
            day_req_rem = 0.0
        else:
            unmet_t = 0.0

        if tank_vol > tank_max:
            overflow_t = tank_vol - tank_max
            tank_vol = tank_max
        else:
            overflow_t = 0.0

        tank_arr[t] = tank_vol
        delivered_arr[t] = deliv_t
        unmet_arr[t] = unmet_t
        overflow_arr[t] = overflow_t

    total_deliv_m3 = float(delivered_arr.sum())
    total_unmet_m3 = float(unmet_arr.sum())
    total_pumped_m3 = float(cum_pump_m3)
    rel_vol = 1.0 - (total_unmet_m3 / total_req_m3) if total_req_m3 > 0 else 1.0
    costs = compute_annualized_cost(design, cfg["economics"])

    summary = {
        "ppeak_w": design.ppeak_w,
        "pump_rated_w": design.pump_rated_w,
        "tank_m3": design.tank_volume_m3,
        "area_ha": design.area_ha,
        "mean_hbs_m": round(hbs_ref, 2),
        "demand_m3": round(total_req_m3, 1),
        "demand_mm": round(total_req_m3 / (10.0 * design.area_ha), 1),
        "pumped_m3": round(total_pumped_m3, 1),
        "pumped_mm": round(total_pumped_m3 / (10.0 * design.area_ha), 1),
        "delivered_m3": round(total_deliv_m3, 1),
        "unmet_m3": round(total_unmet_m3, 1),
        "overflow_m3": round(float(overflow_arr.sum()), 1),
        "reliability": round(rel_vol, 4),
        "max_drawdown_m": round(float((hb_arr - hbs_series).max()), 2),
        "well_stop_hrs": stop_steps,
        "tank_full_hrs": tank_full_hours,
        "cap_stop_hrs": cap_stop_hours,
        "pv_potential_kwh": round(pv_potential_kwh, 1),
        "pv_used_kwh": round(pv_used_kwh, 1),
        "solar_utilization_pct": round(100.0 * pv_used_kwh / pv_potential_kwh, 2) if pv_potential_kwh > 0 else 0.0,
        **costs,
    }

    trace = pd.DataFrame({
        "time_bst": met_win["time_bst"],
        "hbs_m": hbs_series,
        "hb_m": hb_arr,
        "q_m3_hr": q_arr * 3600.0,
        "tank_m3": tank_arr,
        "delivered_m3": delivered_arr,
        "unmet_m3": unmet_arr,
        "overflow_m3": overflow_arr,
    })
    return summary, trace


def main() -> None:
    import time

    cfg = yaml.safe_load((ROOT / "configs" / "godagari_baseline.yaml").read_text())
    site = cfg["site"]

    dtw_df = pd.read_csv(ROOT / "data" / "processed" / f"{site['station_id'].lower()}_monthly_dtw.csv")
    monthly_dtw = dtw_df.set_index("month")["dtw_m"]

    daily = fetch_nasa_power_daily(
        site["latitude"], site["longitude"], 2001, 2024,
        cache_path=CLIMATE_DIR / "nasa_power_daily_godagari_2001_2024.json",
    )
    daily["et0_mm"] = compute_fao56_et0(daily, site["latitude"], site["dem_elevation_m"])

    # Representative wet (2020), normal/median (2006), dry (2013), plus recent (2024)
    test_years = [(2020, "wet"), (2006, "normal"), (2013, "dry"), (2024, "2024_ref")]
    hourly_cache = {}
    for y, label in test_years:
        cache = (
            CLIMATE_DIR / "nasa_power_hourly_godagari_2024.json"
            if y == 2024
            else CLIMATE_DIR / f"nasa_power_hourly_godagari_{y}.json"
        )
        print(f"Loading hourly weather for {y} ({label})...")
        hourly_cache[y] = fetch_nasa_power_hourly_year(
            site["latitude"], site["longitude"], y, cfg["pv_pump"]["albedo"], cache_path=cache,
        )

    designs = [
        Design(3000, 3000, 20.0, 1.0),
        Design(4000, 3000, 60.0, 1.0),
        Design(5000, 3500, 80.0, 1.0),
        Design(6000, 4000, 100.0, 1.0),
    ]

    rows = []
    t0 = time.time()
    for y, yr_type in test_years:
        crop_daily, _ = simulate_boro_demand_year(daily, y, cfg["crop_boro"])
        for gw_name, gw_cfg in cfg["groundwater_scenarios"].items():
            for d in designs:
                s, _ = simulate_season(d, hourly_cache[y], crop_daily, monthly_dtw, gw_cfg, cfg)
                rows.append({"year": y, "yr_type": yr_type, "gw_scenario": gw_name, **s})
    elapsed = time.time() - t0

    out_df = pd.DataFrame(rows)
    out_df.to_csv(ROOT / "data" / "processed" / "godagari_coupled_sweep.csv", index=False)
    print(f"\nCompleted {len(rows)} coupled seasonal simulations in {elapsed:.2f} s ({elapsed/len(rows)*1000:.1f} ms/run)")
    cols = [
        "year", "yr_type", "gw_scenario", "ppeak_w", "pump_rated_w", "tank_m3",
        "demand_mm", "pumped_mm", "unmet_m3", "reliability", "annualized_cost_usd",
    ]
    print("\nNormal year (2006) across groundwater scenarios:")
    print(out_df[out_df["year"] == 2006][cols].to_string(index=False))
    print("\nMedium groundwater stress across wet (2020), normal (2006), dry (2013):")
    print(out_df[(out_df["gw_scenario"] == "medium_stress") & (out_df["year"].isin([2020, 2006, 2013]))][cols].to_string(index=False))


if __name__ == "__main__":
    main()
