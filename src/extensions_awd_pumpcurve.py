"""Test Alternate Wetting & Drying (AWD) management and part-load pump efficiency curves."""

from copy import deepcopy
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from cropwater import simulate_boro_demand_year
from simulator import Design, precompute_well_function, simulate_season

ROOT = Path(__file__).resolve().parent.parent


def compute_part_load_eta(p_avail: np.ndarray, pump_rated_w: float) -> np.ndarray:
    """Realistic solar VFD submersible pump wire-to-water efficiency curve peaking ~0.42 at 80% load."""
    rp = np.clip(p_avail / max(pump_rated_w, 1.0), 0.0, 1.0)
    eta = 0.42 * (1.0 - 0.85 * (rp - 0.80) ** 2)
    return np.clip(eta, 0.20, 0.43)


def simulate_with_pump_curve(
    design: Design,
    met_hourly: pd.DataFrame,
    crop_daily: pd.DataFrame,
    monthly_dtw: pd.Series,
    gw_cfg: dict,
    cfg_base: dict,
) -> dict:
    """Run simulate_season with load-dependent pump efficiency instead of constant eta=0.35."""
    # Patch compute_pv_pump_power temporarily via module import without altering simulator.py
    import simulator as sim_mod

    orig_fn = sim_mod.compute_pv_pump_power

    def _curve_power(gpv_w_m2, temp_c, ppeak_w, pump_rated_w, pv_cfg):
        gamma = float(pv_cfg["gamma_per_c"])
        noct = float(pv_cfg["noct_c"])
        pmp0 = float(pv_cfg["pmp0_fraction"]) * pump_rated_w
        t_cell = temp_c + ((noct - 20.0) / 800.0) * gpv_w_m2
        p_pv_dc = gpv_w_m2 * ppeak_w * (1.0 + gamma * (t_cell - 25.0)) / 1000.0
        p_avail = np.minimum(np.maximum(p_pv_dc, 0.0), pump_rated_w)
        eta_var = compute_part_load_eta(p_avail, pump_rated_w)
        return np.where(p_avail <= pmp0, 0.0, p_avail * eta_var)

    sim_mod.compute_pv_pump_power = _curve_power
    try:
        res, _ = simulate_season(design, met_hourly, crop_daily, monthly_dtw, gw_cfg, cfg_base)
    finally:
        sim_mod.compute_pv_pump_power = orig_fn
    return res


def main() -> None:
    cfg_base = yaml.safe_load((ROOT / "configs" / "godagari_baseline.yaml").read_text())
    sites_cfg = yaml.safe_load((ROOT / "configs" / "barind_sites.yaml").read_text())["sites"]
    knee_df = pd.read_csv(ROOT / "data" / "processed" / "pareto_knee_designs.csv")
    dtw_all = pd.read_csv(ROOT / "data" / "processed" / "barind_3sites_monthly_dtw.csv")

    # Rotational Safe AWD configuration (shallow 15 mm ponding across rotated sub-plots, 1.0 mm/d perc, 15-day drain)
    cfg_awd = deepcopy(cfg_base)
    cfg_awd["crop_boro"]["target_ponding_mm"] = 15.0
    cfg_awd["crop_boro"]["trigger_ponding_mm"] = 14.9
    cfg_awd["crop_boro"]["percolation_mm_day"] = 1.0
    cfg_awd["crop_boro"]["terminal_drain_days"] = 15

    rows = []
    for skey in sites_cfg:
        monthly_dtw = dtw_all.loc[dtw_all["site_key"] == skey].set_index("month")["dtw_m"]
        daily = pd.read_pickle(ROOT / "data" / "processed" / f"daily_{skey}_2001_2024.pkl")

        for y, yr_lbl in [(2006, "normal"), (2013, "dry"), (2020, "wet")]:
            met_h = pd.read_pickle(ROOT / "data" / "processed" / "hourly_cache" / f"{skey}_{y}.pkl")
            crop_std, summ_std = simulate_boro_demand_year(daily, y, cfg_base["crop_boro"])
            crop_awd, summ_awd = simulate_boro_demand_year(daily, y, cfg_awd["crop_boro"])

            for gw_name in ("low_stress", "medium_stress", "high_stress"):
                r = knee_df[(knee_df["site_key"] == skey) & (knee_df["gw_scenario"] == gw_name)].iloc[0]
                d = Design(float(r["ppeak_w"]), float(r["pump_rated_w"]), float(r["tank_m3"]), float(r["area_ha"]))
                gw_cfg = cfg_base["groundwater_scenarios"][gw_name]

                res_std, _ = simulate_season(d, met_h, crop_std, monthly_dtw, gw_cfg, cfg_base)
                res_awd, _ = simulate_season(d, met_h, crop_awd, monthly_dtw, gw_cfg, cfg_awd)
                res_crv = simulate_with_pump_curve(d, met_h, crop_std, monthly_dtw, gw_cfg, cfg_base)

                for mode, res, net_mm in [
                    ("Baseline (continuous + const eta)", res_std, summ_std["net_irr_mm"]),
                    ("Safe AWD + const eta", res_awd, summ_awd["net_irr_mm"]),
                    ("Baseline + part-load pump curve", res_crv, summ_std["net_irr_mm"]),
                ]:
                    rows.append({
                        "site_key": skey,
                        "year": y,
                        "yr_lbl": yr_lbl,
                        "gw_scenario": gw_name,
                        "mode": mode,
                        "net_irr_mm": net_mm,
                        "demand_mm": res["demand_mm"],
                        "pumped_mm": res["pumped_mm"],
                        "reliability": res["reliability"],
                        "cost_per_ha_usd": round(res["annualized_cost_usd"] / d.area_ha, 1),
                    })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(ROOT / "data" / "processed" / "awd_and_pumpcurve_comparison.csv", index=False)

    # Summary table for normal year (2006) across sites & GW scenarios
    sub_2006 = out_df[out_df["year"] == 2006]
    piv = sub_2006.pivot_table(
        index=["site_key", "gw_scenario"],
        columns="mode",
        values=["reliability", "pumped_mm", "demand_mm"],
    ).round(3)
    print("2006 Normal Year Comparison (Baseline vs Safe AWD vs Part-Load Pump Curve):")
    print(piv.to_string())

    # Plot AWD vs Baseline reliability under Medium & High GW stress (2006)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, gw_name, ttl in [
        (axes[0], "medium_stress", "Medium GW Stress (850 mm cap)"),
        (axes[1], "high_stress", "High GW Stress (700 mm cap)"),
    ]:
        g = sub_2006[sub_2006["gw_scenario"] == gw_name]
        sites_order = list(sites_cfg.keys())
        x = np.arange(len(sites_order))
        w = 0.26
        for i, (m_name, col) in enumerate([
            ("Baseline (continuous + const eta)", "#4c72b0"),
            ("Baseline + part-load pump curve", "#dd8452"),
            ("Safe AWD + const eta", "#55a868"),
        ]):
            vals = [g[(g["site_key"] == s) & (g["mode"] == m_name)]["reliability"].iloc[0] * 100.0 for s in sites_order]
            ax.bar(x + (i - 1) * w, vals, width=w, label=m_name, color=col, alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([sites_cfg[s]["name"].split(" ")[0] for s in sites_order])
        ax.set_title(ttl)
        ax.grid(True, axis="y", alpha=0.25)
    axes[0].set_ylabel("Boro Irrigation Reliability (%)")
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Impact of Safe AWD & Realistic Pump Efficiency Curves Under GW Caps (2006)")
    plt.tight_layout()
    plt.savefig(ROOT / "figures" / "awd_and_pumpcurve_impact.png", dpi=200)
    plt.close()


if __name__ == "__main__":
    main()
