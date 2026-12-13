"""Surrogate-assisted and physics-verified NSGA-II multiobjective optimization for Barind SIPs."""

from pathlib import Path
import time
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.indicators.hv import HV
from pymoo.optimize import minimize
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
import yaml

from cropwater import simulate_boro_demand_year
from simulator import Design, compute_annualized_cost, simulate_season
from train_surrogate import FEATURES

ROOT = Path(__file__).resolve().parent.parent


def build_site_year_context(site_key: str, year: int, gw_cfg: dict, cfg_base: dict) -> dict:
    """Assemble pre-simulation climate, crop-demand, and groundwater features for one site-year."""
    dtw_all = pd.read_csv(ROOT / "data" / "processed" / "barind_3sites_monthly_dtw.csv")
    monthly_dtw = dtw_all.loc[dtw_all["site_key"] == site_key].set_index("month")["dtw_m"]
    daily = pd.read_pickle(ROOT / "data" / "processed" / f"daily_{site_key}_2001_2024.pkl")
    met_h = pd.read_pickle(ROOT / "data" / "processed" / "hourly_cache" / f"{site_key}_{year}.pkl")
    crop_daily, crop_summ = simulate_boro_demand_year(daily, year, cfg_base["crop_boro"])

    bst_dates = met_h["time_bst"].dt.tz_localize(None).dt.normalize()
    in_season = met_h[(bst_dates >= crop_daily.index.min()) & (bst_dates <= crop_daily.index.max())]
    daytime = in_season[in_season["gpv_w_m2"] > 10.0]
    boro_dtw = monthly_dtw.loc[[1, 2, 3, 4, 5]] + float(gw_cfg["dtw_offset_m"])

    return {
        "site_key": site_key,
        "year": year,
        "gw_cfg": gw_cfg,
        "cfg_base": cfg_base,
        "monthly_dtw": monthly_dtw,
        "met_h": met_h,
        "crop_daily": crop_daily,
        "env_features": {
            "boro_mean_dtw_m": float(boro_dtw.mean()),
            "dtw_apr_m": float(monthly_dtw.loc[4] + float(gw_cfg["dtw_offset_m"])),
            "abstraction_cap_mm": float(gw_cfg["abstraction_cap_mm"]),
            "boro_mean_gpv_w_m2": float(daytime["gpv_w_m2"].mean()),
            "boro_solar_kwh_m2": float(in_season["gpv_w_m2"].sum() / 1000.0),
            "boro_mean_temp_c": float(daytime["temp_c"].mean()),
            "boro_rain_mm": float(crop_summ["rain_total_mm"]),
            "boro_et0_mm": float(crop_summ["et0_total_mm"]),
            "demand_mm": float(crop_summ["gross_irr_mm"]),
        },
    }


def _annualized_cost_vec(ppeak: np.ndarray, pump_w: np.ndarray, tank_m3: np.ndarray, econ: dict) -> np.ndarray:
    r = float(econ["discount_rate"])
    crf = lambda n: (r * (1.0 + r) ** n) / ((1.0 + r) ** n - 1.0)
    pv_c = ppeak * float(econ["pv_capex_per_w"])
    pmp_c = pump_w * float(econ["pump_capex_per_w"])
    tnk_c = tank_m3 * float(econ["tank_capex_per_m3"])
    fix_c = float(econ["borehole_fixed_capex"])
    capex = pv_c + pmp_c + tnk_c + fix_c
    return (
        pv_c * crf(int(econ["pv_life_yr"]))
        + pmp_c * crf(int(econ["pump_life_yr"]))
        + tnk_c * crf(int(econ["tank_life_yr"]))
        + fix_c * crf(int(econ["project_life_yr"]))
        + capex * float(econ["om_fraction_of_capex"])
    )


class SurrogateSIPProblem(Problem):
    """Vectorized NSGA-II problem backed by trained ML surrogates."""

    def __init__(self, ctx: dict, rel_model, pump_model):
        super().__init__(
            n_var=4,
            n_obj=3,
            n_ieq_constr=3,
            xl=np.array([1500.0, 1000.0, 0.0, 0.5]),
            xu=np.array([10000.0, 7500.0, 150.0, 2.5]),
        )
        self.ctx = ctx
        self.rel_model = rel_model
        self.pump_model = pump_model
        self.cap_mm = float(ctx["gw_cfg"]["abstraction_cap_mm"])
        self.econ = ctx["cfg_base"]["economics"]

    def _evaluate(self, X, out, *args, **kwargs):
        ppeak, pump_w, tank_m3, area_ha = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
        env = self.ctx["env_features"]

        feat_df = pd.DataFrame({
            "ppeak_w": ppeak,
            "pump_rated_w": pump_w,
            "tank_volume_m3": tank_m3,
            "area_ha": area_ha,
            **{k: np.full(len(X), v) for k, v in env.items()},
        })[FEATURES]

        rel_pred = np.clip(self.rel_model.predict(feat_df), 0.0, 1.0)
        pumped_m3_pred = np.clip(self.pump_model.predict(feat_df), 0.0, None)
        pumped_mm_pred = pumped_m3_pred / (10.0 * area_ha)

        cost_per_ha = _annualized_cost_vec(ppeak, pump_w, tank_m3, self.econ) / area_ha
        out["F"] = np.column_stack([cost_per_ha, 1.0 - rel_pred, pumped_mm_pred])
        out["G"] = np.column_stack([
            0.45 * ppeak - pump_w,
            pump_w - 1.15 * ppeak,
            pumped_mm_pred - self.cap_mm,
        ])


class PhysicsSIPProblem(Problem):
    """Direct physics-only NSGA-II problem for benchmarking surrogate optimization."""

    def __init__(self, ctx: dict):
        super().__init__(
            n_var=4,
            n_obj=3,
            n_ieq_constr=3,
            xl=np.array([1500.0, 1000.0, 0.0, 0.5]),
            xu=np.array([10000.0, 7500.0, 150.0, 2.5]),
        )
        self.ctx = ctx
        self.cap_mm = float(ctx["gw_cfg"]["abstraction_cap_mm"])

    def _evaluate(self, X, out, *args, **kwargs):
        n = len(X)
        F = np.empty((n, 3), dtype=float)
        G = np.empty((n, 3), dtype=float)
        for i in range(n):
            ppeak, pump_w, tank_m3, area_ha = map(float, X[i])
            G[i, 0] = 0.45 * ppeak - pump_w
            G[i, 1] = pump_w - 1.15 * ppeak
            if G[i, 0] > 0 or G[i, 1] > 0:
                # Skip expensive physics evaluation on hardware-ratio infeasible candidates
                F[i] = [1e6, 1.0, 2000.0]
                G[i, 2] = 0.0
                continue
            d = Design(ppeak, pump_w, tank_m3, area_ha)
            res, _ = simulate_season(
                d, self.ctx["met_h"], self.ctx["crop_daily"],
                self.ctx["monthly_dtw"], self.ctx["gw_cfg"], self.ctx["cfg_base"],
            )
            F[i] = [
                res["annualized_cost_usd"] / area_ha,
                1.0 - res["reliability"],
                res["pumped_mm"],
            ]
            G[i, 2] = res["pumped_mm"] - self.cap_mm
        out["F"] = F
        out["G"] = G


def verify_candidates_with_physics(X: np.ndarray, ctx: dict, site_key: str, gw_name: str) -> pd.DataFrame:
    """Re-evaluate NSGA-II Pareto candidates in the exact physics simulator and retain true Pareto set."""
    rows = []
    for row_x in X:
        d = Design(
            ppeak_w=round(float(row_x[0]), 1),
            pump_rated_w=round(float(row_x[1]), 1),
            tank_volume_m3=round(float(row_x[2]), 1),
            area_ha=round(float(row_x[3]), 3),
        )
        res, _ = simulate_season(
            d, ctx["met_h"], ctx["crop_daily"],
            ctx["monthly_dtw"], ctx["gw_cfg"], ctx["cfg_base"],
        )
        cost_ha = res["annualized_cost_usd"] / d.area_ha
        rows.append({
            "site_key": site_key,
            "gw_scenario": gw_name,
            "year": ctx["year"],
            "cost_per_ha_usd": round(cost_ha, 1),
            "unmet_fraction": round(1.0 - res["reliability"], 4),
            **res,
        })
    df = pd.DataFrame(rows)
    objs = df[["cost_per_ha_usd", "unmet_fraction", "pumped_mm"]].to_numpy()
    nd_idx = NonDominatedSorting().do(objs, only_non_dominated_front=True)
    return df.iloc[nd_idx].sort_values("unmet_fraction").reset_index(drop=True)


def select_knee_design(front: pd.DataFrame) -> pd.Series:
    """Pick balanced high-reliability design within 90% of the scenario's feasible reliability ceiling."""
    rel_ceil = float(front["reliability"].max())
    sub = front[front["reliability"] >= 0.90 * rel_ceil]
    if sub.empty:
        sub = front
    pts = sub[["cost_per_ha_usd", "unmet_fraction", "pumped_mm"]].to_numpy()
    span = np.maximum(pts.max(axis=0) - pts.min(axis=0), 1e-6)
    norm = (pts - pts.min(axis=0)) / span
    best_i = int(np.argmin(np.linalg.norm(norm, axis=1)))
    return sub.iloc[best_i]


def main() -> None:
    cfg_base = yaml.safe_load((ROOT / "configs" / "godagari_baseline.yaml").read_text())
    sites_cfg = yaml.safe_load((ROOT / "configs" / "barind_sites.yaml").read_text())["sites"]

    # Use best unconstrained XGBoost for accurate NSGA-II search + Physics verification on final front
    rel_model = joblib.load(ROOT / "models" / "best_reliability.joblib")["model"]
    pump_model = joblib.load(ROOT / "models" / "best_pumped_m3.joblib")["model"]

    ref_year = 2006  # Median / normal Boro demand year
    all_fronts = []
    knee_rows = []
    bench_summary = None

    for skey in sites_cfg:
        for gw_name, gw_cfg in cfg_base["groundwater_scenarios"].items():
            ctx = build_site_year_context(skey, ref_year, gw_cfg, cfg_base)
            prob = SurrogateSIPProblem(ctx, rel_model, pump_model)

            t0 = time.perf_counter()
            res = minimize(
                prob,
                NSGA2(pop_size=80),
                ("n_gen", 80),
                seed=42,
                verbose=False,
            )
            surr_opt_s = time.perf_counter() - t0

            front_df = verify_candidates_with_physics(res.X, ctx, skey, gw_name)
            all_fronts.append(front_df)
            knee = select_knee_design(front_df)
            knee_rows.append(knee)

            # Direct Physics-Only NSGA-II benchmark on Godagari medium_stress
            if skey == "godagari" and gw_name == "medium_stress":
                phys_prob = PhysicsSIPProblem(ctx)
                tp0 = time.perf_counter()
                phys_res = minimize(
                    phys_prob,
                    NSGA2(pop_size=40),
                    ("n_gen", 30),
                    seed=42,
                    verbose=False,
                )
                phys_opt_s = time.perf_counter() - tp0
                phys_front = verify_candidates_with_physics(phys_res.X, ctx, skey, gw_name)
                phys_front.to_csv(ROOT / "data" / "processed" / "benchmark_physics_nsga2_front.csv", index=False)

                ref_pt = np.array([2500.0, 1.0, 1100.0])
                hv_calc = HV(ref_point=ref_pt)
                hv_surr = float(hv_calc(front_df[["cost_per_ha_usd", "unmet_fraction", "pumped_mm"]].to_numpy()))
                hv_phys = float(hv_calc(phys_front[["cost_per_ha_usd", "unmet_fraction", "pumped_mm"]].to_numpy()))
                bench_summary = {
                    "surrogate_opt_s": round(surr_opt_s, 2),
                    "surrogate_evals": 80 * 80,
                    "physics_opt_s": round(phys_opt_s, 2),
                    "physics_evals": 40 * 30,
                    "hv_surrogate_verified": round(hv_surr, 1),
                    "hv_physics_only": round(hv_phys, 1),
                    "hv_ratio": round(hv_surr / hv_phys, 4),
                }

    fronts_df = pd.concat(all_fronts, ignore_index=True)
    fronts_df.to_csv(ROOT / "data" / "processed" / "pareto_fronts_3sites_2006.csv", index=False)
    knee_df = pd.DataFrame(knee_rows)
    knee_df.to_csv(ROOT / "data" / "processed" / "pareto_knee_designs.csv", index=False)

    # Plot 3-site Pareto trade-off fronts (Cost/ha vs Reliability scatter + 2D non-dominated envelope)
    figs_dir = ROOT / "figures"
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True)
    markers = {"low_stress": "o", "medium_stress": "s", "high_stress": "^"}
    colors = {"low_stress": "#1b9e77", "medium_stress": "#d95f02", "high_stress": "#7570b3"}
    labels = {
        "low_stress": "Low GW stress (cap 1000 mm)",
        "medium_stress": "Medium GW stress (cap 850 mm)",
        "high_stress": "High GW stress (cap 700 mm)",
    }

    for ax, skey in zip(axes, sites_cfg):
        sub_site = fronts_df[fronts_df["site_key"] == skey]
        for gw_name in ("low_stress", "medium_stress", "high_stress"):
            g = sub_site[sub_site["gw_scenario"] == gw_name].sort_values("cost_per_ha_usd")
            ax.scatter(
                g["cost_per_ha_usd"], g["reliability"] * 100.0,
                marker=markers[gw_name], s=18, color=colors[gw_name], alpha=0.45,
            )
            # 2D upper envelope (non-dominated in cost vs reliability)
            nd2 = NonDominatedSorting().do(g[["cost_per_ha_usd", "unmet_fraction"]].to_numpy(), only_non_dominated_front=True)
            env = g.iloc[nd2].sort_values("cost_per_ha_usd")
            ax.plot(
                env["cost_per_ha_usd"], env["reliability"] * 100.0,
                lw=1.8, color=colors[gw_name], label=labels[gw_name],
            )
        ax.set_title(sites_cfg[skey]["name"])
        ax.set_xlabel("Annualized Cost (USD / ha / yr)")
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("Boro Irrigation Reliability (%)")
    axes[1].legend(loc="lower right", fontsize=8)
    fig.suptitle("Physics-Verified Pareto Trade-Offs Across Barind Districts & GW Constraints (2006 Normal Year)")
    plt.tight_layout()
    plt.savefig(figs_dir / "pareto_fronts_3sites.png", dpi=200)
    plt.close()

    # Plot Surrogate-NSGA-II vs Physics-NSGA-II benchmark comparison
    if bench_summary is not None:
        s_front = fronts_df[(fronts_df["site_key"] == "godagari") & (fronts_df["gw_scenario"] == "medium_stress")]
        p_front = pd.read_csv(ROOT / "data" / "processed" / "benchmark_physics_nsga2_front.csv")
        plt.figure(figsize=(7, 4.8))
        plt.scatter(s_front["cost_per_ha_usd"], s_front["reliability"] * 100.0, s=36, label="Surrogate NSGA-II (80×80, physics-verified)", alpha=0.85)
        plt.scatter(p_front["cost_per_ha_usd"], p_front["reliability"] * 100.0, s=42, marker="x", label="Direct Physics NSGA-II (40×30)", alpha=0.9)
        plt.xlabel("Annualized Cost (USD / ha / yr)")
        plt.ylabel("Boro Irrigation Reliability (%)")
        plt.title("Surrogate-Assisted vs. Physics-Only NSGA-II (Godagari, Medium GW Stress)")
        plt.grid(True, alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(figs_dir / "surrogate_vs_physics_nsga2.png", dpi=200)
        plt.close()

    print("\nSurrogate vs Physics NSGA-II Benchmark (Godagari, medium_stress):")
    print(bench_summary)
    print("\nBalanced Pareto Knee Designs across 3 Barind sites & 3 GW scenarios:")
    cols = [
        "site_key", "gw_scenario", "ppeak_w", "pump_rated_w", "tank_m3",
        "area_ha", "pumped_mm", "reliability", "cost_per_ha_usd", "annualized_cost_usd",
    ]
    print(knee_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
