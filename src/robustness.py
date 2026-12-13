"""Climate resilience (13 years: dry/normal/wet) and parameter sensitivity analysis."""

from copy import deepcopy
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from cropwater import simulate_boro_demand_year
from simulator import Design, compute_annualized_cost, simulate_season

ROOT = Path(__file__).resolve().parent.parent


def run_multiyear_robustness(knee_df: pd.DataFrame, cfg_base: dict, sites_cfg: dict, years: list[int]) -> pd.DataFrame:
    """Evaluate each site's 3 scenario knee designs + a conventional direct-pumping baseline across 13 years."""
    dtw_all = pd.read_csv(ROOT / "data" / "processed" / "barind_3sites_monthly_dtw.csv")
    rows = []

    for skey in sites_cfg:
        monthly_dtw = dtw_all.loc[dtw_all["site_key"] == skey].set_index("month")["dtw_m"]
        daily = pd.read_pickle(ROOT / "data" / "processed" / f"daily_{skey}_2001_2024.pkl")

        # Build designs to test for this site: 3 Pareto knees + 1 conventional no-tank reference
        site_knees = knee_df[knee_df["site_key"] == skey]
        test_specs = []
        for _, r in site_knees.iterrows():
            test_specs.append((
                r["gw_scenario"],
                Design(float(r["ppeak_w"]), float(r["pump_rated_w"]), float(r["tank_m3"]), float(r["area_ha"])),
                cfg_base["groundwater_scenarios"][r["gw_scenario"]],
            ))
        test_specs.append((
            "conventional_notank",
            Design(5000.0, 3500.0, 0.0, 1.0),
            cfg_base["groundwater_scenarios"]["medium_stress"],
        ))

        for y in years:
            met_h = pd.read_pickle(ROOT / "data" / "processed" / "hourly_cache" / f"{skey}_{y}.pkl")
            crop_daily, crop_summ = simulate_boro_demand_year(daily, y, cfg_base["crop_boro"])
            yr_tag = "dry_2013" if y == 2013 else ("wet_2020" if y == 2020 else ("normal_2006" if y == 2006 else "other"))
            for label, d, gw_cfg in test_specs:
                res, _ = simulate_season(d, met_h, crop_daily, monthly_dtw, gw_cfg, cfg_base)
                rows.append({
                    "site_key": skey,
                    "design_label": label,
                    "year": y,
                    "yr_tag": yr_tag,
                    "rain_mm": float(crop_summ["rain_total_mm"]),
                    "cost_per_ha_usd": round(res["annualized_cost_usd"] / d.area_ha, 1),
                    **res,
                })
    return pd.DataFrame(rows)


def run_parameter_sensitivity(knee_df: pd.DataFrame, cfg_base: dict) -> pd.DataFrame:
    """One-at-a-time hydrogeological, engineering, crop, and economic sensitivity on Godagari medium_stress."""
    row = knee_df[(knee_df["site_key"] == "godagari") & (knee_df["gw_scenario"] == "medium_stress")].iloc[0]
    d = Design(float(row["ppeak_w"]), float(row["pump_rated_w"]), float(row["tank_m3"]), float(row["area_ha"]))
    dtw_all = pd.read_csv(ROOT / "data" / "processed" / "barind_3sites_monthly_dtw.csv")
    monthly_dtw = dtw_all.loc[dtw_all["site_key"] == "godagari"].set_index("month")["dtw_m"]
    daily = pd.read_pickle(ROOT / "data" / "processed" / "daily_godagari_2001_2024.pkl")
    met_2006 = pd.read_pickle(ROOT / "data" / "processed" / "hourly_cache" / "godagari_2006.pkl")
    gw_base = cfg_base["groundwater_scenarios"]["medium_stress"]

    def _eval(cfg_mod: dict, gw_mod: dict) -> dict:
        crop_d, _ = simulate_boro_demand_year(daily, 2006, cfg_mod["crop_boro"])
        res, _ = simulate_season(d, met_2006, crop_d, monthly_dtw, gw_mod, cfg_mod)
        return {
            "reliability": res["reliability"],
            "pumped_mm": res["pumped_mm"],
            "max_drawdown_m": res["max_drawdown_m"],
            "cost_per_ha_usd": round(res["annualized_cost_usd"] / d.area_ha, 1),
        }

    base_out = _eval(cfg_base, gw_base)
    tests = [
        ("Transmissivity T", "0.005 m2/s (low)", ("aquifer", "transmissivity_m2_s", 0.005), None),
        ("Transmissivity T", "0.020 m2/s (mid)", ("aquifer", "transmissivity_m2_s", 0.020), None),
        ("Specific yield Sy", "0.04 (low)", ("aquifer", "specific_yield", 0.04), None),
        ("Specific yield Sy", "0.20 (high)", ("aquifer", "specific_yield", 0.20), None),
        ("Motor-pump eff.", "0.28 (-20%)", ("pv_pump", "eta_motor_pump", 0.28), None),
        ("Motor-pump eff.", "0.42 (+20%)", ("pv_pump", "eta_motor_pump", 0.42), None),
        ("Rice percolation", "1.5 mm/d (low/AWD)", ("crop_boro", "percolation_mm_day", 1.5), None),
        ("Rice percolation", "3.0 mm/d (high)", ("crop_boro", "percolation_mm_day", 3.0), None),
        ("GW depth decline", "+0.0 m (present)", None, {"dtw_offset_m": 0.0, "abstraction_cap_mm": 850.0}),
        ("GW depth decline", "+6.0 m (severe)", None, {"dtw_offset_m": 6.0, "abstraction_cap_mm": 850.0}),
        ("GW depth decline", "+9.0 m (extreme)", None, {"dtw_offset_m": 9.0, "abstraction_cap_mm": 850.0}),
        ("PV CAPEX", "-25% ($0.338/W)", ("economics", "pv_capex_per_w", 0.3375), None),
        ("PV CAPEX", "+25% ($0.563/W)", ("economics", "pv_capex_per_w", 0.5625), None),
        ("Discount rate", "4%", ("economics", "discount_rate", 0.04), None),
        ("Discount rate", "8%", ("economics", "discount_rate", 0.08), None),
    ]

    sens_rows = [{"parameter": "Baseline", "case": "Godagari med-stress knee (2006)", **base_out, "delta_rel_pp": 0.0, "delta_cost_ha": 0.0}]
    for param, case_lbl, cfg_patch, gw_patch in tests:
        c = deepcopy(cfg_base)
        if cfg_patch is not None:
            sec, key, val = cfg_patch
            c[sec][key] = val
        g = dict(gw_base) if gw_patch is None else gw_patch
        out = _eval(c, g)
        sens_rows.append({
            "parameter": param,
            "case": case_lbl,
            **out,
            "delta_rel_pp": round((out["reliability"] - base_out["reliability"]) * 100.0, 2),
            "delta_cost_ha": round(out["cost_per_ha_usd"] - base_out["cost_per_ha_usd"], 1),
        })
    return pd.DataFrame(sens_rows)


def main() -> None:
    cfg_base = yaml.safe_load((ROOT / "configs" / "godagari_baseline.yaml").read_text())
    sites_all = yaml.safe_load((ROOT / "configs" / "barind_sites.yaml").read_text())
    sites_cfg = sites_all["sites"]
    years = sites_all["years"]["hourly_years"]
    knee_df = pd.read_csv(ROOT / "data" / "processed" / "pareto_knee_designs.csv")

    rob_df = run_multiyear_robustness(knee_df, cfg_base, sites_cfg, years)
    rob_df.to_csv(ROOT / "data" / "processed" / "climate_robustness_13yrs.csv", index=False)

    sens_df = run_parameter_sensitivity(knee_df, cfg_base)
    sens_df.to_csv(ROOT / "data" / "processed" / "sensitivity_analysis.csv", index=False)

    figs_dir = ROOT / "figures"

    # Plot 1: 13-year climate robustness boxplot + dry/normal/wet markers across 3 sites
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    order = ["low_stress", "medium_stress", "high_stress", "conventional_notank"]
    lbls = ["Low GW\nKnee", "Med GW\nKnee", "High GW\nKnee", "No-Tank\nRef"]
    for ax, skey in zip(axes, sites_cfg):
        sub = rob_df[rob_df["site_key"] == skey]
        data_boxes = [sub[sub["design_label"] == d]["reliability"].to_numpy() * 100.0 for d in order]
        ax.boxplot(data_boxes, tick_labels=lbls, patch_artist=True, boxprops=dict(facecolor="#d0e1f9", alpha=0.8))
        # Highlight Dry 2013 and Wet 2020
        for idx, d in enumerate(order, start=1):
            dry_v = sub[(sub["design_label"] == d) & (sub["year"] == 2013)]["reliability"].iloc[0] * 100.0
            wet_v = sub[(sub["design_label"] == d) & (sub["year"] == 2020)]["reliability"].iloc[0] * 100.0
            ax.scatter([idx], [dry_v], color="#d95f02", marker="v", s=45, zorder=5, label="Dry (2013)" if idx == 1 else None)
            ax.scatter([idx], [wet_v], color="#1b9e77", marker="^", s=45, zorder=5, label="Wet (2020)" if idx == 1 else None)
        ax.set_title(sites_cfg[skey]["name"])
        ax.grid(True, axis="y", alpha=0.25)
    axes[0].set_ylabel("Boro Irrigation Reliability (%)")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Climate Resilience Across 13 Historical Years (2006, 2013–2024)")
    plt.tight_layout()
    plt.savefig(figs_dir / "climate_robustness_13yrs.png", dpi=200)
    plt.close()

    # Plot 2: Reliability sensitivity range (Tornado-style bar chart)
    rel_sens = sens_df[sens_df["parameter"].isin([
        "Transmissivity T", "Specific yield Sy", "Motor-pump eff.", "Rice percolation", "GW depth decline"
    ])]
    grp = rel_sens.groupby("parameter")["delta_rel_pp"].agg(["min", "max"]).reset_index()
    grp["span"] = grp["max"] - grp["min"]
    grp = grp.sort_values("span", ascending=True)

    plt.figure(figsize=(8, 4.2))
    y_pos = np.arange(len(grp))
    plt.barh(y_pos, grp["max"] - grp["min"], left=grp["min"], height=0.55, color="#4c72b0", alpha=0.85)
    plt.axvline(0.0, color="black", lw=1)
    plt.yticks(y_pos, grp["parameter"])
    plt.xlabel("Change in Irrigation Reliability (percentage points vs. baseline)")
    plt.title("Sensitivity of Optimal Design Reliability (Godagari Medium-Stress Knee, 2006)")
    plt.grid(True, axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(figs_dir / "sensitivity_tornado.png", dpi=200)
    plt.close()

    print("\n13-Year Climate Robustness Summary (mean / min-dry / max-wet reliability):")
    summ = rob_df.groupby(["site_key", "design_label"])[["reliability", "pumped_mm", "cost_per_ha_usd"]].agg({
        "reliability": ["mean", "min", "max"],
        "pumped_mm": ["mean", "max"],
        "cost_per_ha_usd": "first",
    }).round(3)
    print(summ.to_string())

    print("\nParameter Sensitivity (Godagari medium-stress knee, 2006):")
    print(sens_df[["parameter", "case", "reliability", "delta_rel_pp", "pumped_mm", "max_drawdown_m", "cost_per_ha_usd", "delta_cost_ha"]].to_string(index=False))


if __name__ == "__main__":
    main()
