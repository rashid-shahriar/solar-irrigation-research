"""Simple 2-target workflow focusing ONLY on:
  Y1 = solar_utilization_pct  (% of PV electricity actually used for pumping)
  Y2 = reliability            (share of Boro crop demand met under groundwater limits)
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import qmc
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from xgboost import XGBRegressor
import yaml

from cropwater import simulate_boro_demand_year
from simulator import Design, simulate_season

ROOT = Path(__file__).resolve().parent.parent
_STATE: dict = {}

FEATURES = [
    "ppeak_w",
    "pump_rated_w",
    "tank_volume_m3",
    "area_ha",
    "boro_mean_dtw_m",
    "dtw_apr_m",
    "abstraction_cap_mm",
    "boro_mean_gpv_w_m2",
    "boro_solar_kwh_m2",
    "boro_mean_temp_c",
    "boro_rain_mm",
    "boro_et0_mm",
    "demand_mm",
]


def make_lhs_samples(n: int, years: list[int], sites: list[str], split: str, seed: int) -> list[dict]:
    """Sample 6 continuous design/groundwater variables via Latin Hypercube Sampling."""
    sampler = qmc.LatinHypercube(d=6, seed=seed)
    u = sampler.random(n=n)
    l_bounds = [1500.0, 0.45, 0.0, 0.5, 0.0, 500.0]
    u_bounds = [10000.0, 1.15, 150.0, 2.5, 8.0, 1300.0]
    scaled = qmc.scale(u, l_bounds, u_bounds)

    rng = np.random.default_rng(seed)
    site_idx = rng.integers(0, len(sites), size=n)
    year_idx = rng.integers(0, len(years), size=n)

    samples = []
    for i in range(n):
        ppeak = round(float(scaled[i, 0]), 1)
        pump_w = round(float(np.clip(ppeak * scaled[i, 1], 1000.0, 8000.0)), 1)
        samples.append({
            "split": split,
            "site_key": sites[int(site_idx[i])],
            "year": int(years[int(year_idx[i])]),
            "ppeak_w": ppeak,
            "pump_rated_w": pump_w,
            "tank_volume_m3": round(float(scaled[i, 2]), 2),
            "area_ha": round(float(scaled[i, 3]), 3),
            "dtw_offset_m": round(float(scaled[i, 4]), 3),
            "abstraction_cap_mm": round(float(scaled[i, 5]), 1),
        })
    return samples


def _init_worker(cfg_base, site_dtw, hourly_paths, crop_by_site_year):
    _STATE["cfg"] = cfg_base
    _STATE["dtw"] = site_dtw
    _STATE["hourly_paths"] = hourly_paths
    _STATE["hourly_cache"] = {}
    _STATE["crop"] = crop_by_site_year


def _run_sample(sample: dict) -> dict:
    st = _STATE
    skey, yr = sample["site_key"], int(sample["year"])
    if (skey, yr) not in st["hourly_cache"]:
        st["hourly_cache"][(skey, yr)] = pd.read_pickle(st["hourly_paths"][(skey, yr)])
    met_h = st["hourly_cache"][(skey, yr)]
    crop_daily, crop_summ = st["crop"][(skey, yr)]
    monthly_dtw = st["dtw"][skey]

    design = Design(
        ppeak_w=float(sample["ppeak_w"]),
        pump_rated_w=float(sample["pump_rated_w"]),
        tank_volume_m3=float(sample["tank_volume_m3"]),
        area_ha=float(sample["area_ha"]),
    )
    gw_cfg = {
        "dtw_offset_m": float(sample["dtw_offset_m"]),
        "abstraction_cap_mm": float(sample["abstraction_cap_mm"]),
    }

    res, _ = simulate_season(design, met_h, crop_daily, monthly_dtw, gw_cfg, st["cfg"], auto_shutoff=True)

    bst_dates = met_h["time_bst"].dt.tz_localize(None).dt.normalize()
    in_season = met_h[(bst_dates >= crop_daily.index.min()) & (bst_dates <= crop_daily.index.max())]
    daytime = in_season[in_season["gpv_w_m2"] > 10.0]
    boro_dtw = monthly_dtw.loc[[1, 2, 3, 4, 5]] + gw_cfg["dtw_offset_m"]

    return {
        "split": sample["split"],
        "site_key": skey,
        "year": yr,
        # --- X: 13 Input Features ---
        "ppeak_w": design.ppeak_w,
        "pump_rated_w": design.pump_rated_w,
        "tank_volume_m3": design.tank_volume_m3,
        "area_ha": design.area_ha,
        "boro_mean_dtw_m": round(float(boro_dtw.mean()), 3),
        "dtw_apr_m": round(float(monthly_dtw.loc[4] + gw_cfg["dtw_offset_m"]), 3),
        "abstraction_cap_mm": gw_cfg["abstraction_cap_mm"],
        "boro_mean_gpv_w_m2": round(float(daytime["gpv_w_m2"].mean()), 2),
        "boro_solar_kwh_m2": round(float(in_season["gpv_w_m2"].sum() / 1000.0), 2),
        "boro_mean_temp_c": round(float(daytime["temp_c"].mean()), 2),
        "boro_rain_mm": float(crop_summ["rain_total_mm"]),
        "boro_et0_mm": float(crop_summ["et0_total_mm"]),
        "demand_mm": float(res["demand_mm"]),
        # --- Y1 & Y2: Solar Electricity Efficiency + Water Sustainability ---
        "solar_utilization_pct": float(res["solar_utilization_pct"]),
        "reliability": float(res["reliability"]),
        "pv_potential_kwh": float(res["pv_potential_kwh"]),
        "pv_used_kwh": float(res["pv_used_kwh"]),
        "pumped_mm": float(res["pumped_mm"]),
    }


def simulate_dataset(cfg_base: dict, sites_cfg: dict) -> pd.DataFrame:
    """Run 1,950 LHS simulations from scratch (requires cached or downloaded NASA POWER weather)."""
    site_keys = list(sites_cfg["sites"].keys())
    train_years = sites_cfg["years"]["train_years"]
    test_years = sites_cfg["years"]["test_years"]

    dtw_all = pd.read_csv(ROOT / "data" / "processed" / "barind_3sites_monthly_dtw.csv")
    site_dtw = {k: dtw_all.loc[dtw_all["site_key"] == k].set_index("month")["dtw_m"] for k in site_keys}
    daily_by_site = {k: pd.read_pickle(ROOT / "data" / "processed" / f"daily_{k}_2001_2024.pkl") for k in site_keys}
    hourly_paths = {
        (k, y): ROOT / "data" / "processed" / "hourly_cache" / f"{k}_{y}.pkl"
        for k in site_keys for y in (train_years + test_years)
    }
    crop_by_site_year = {
        (k, y): simulate_boro_demand_year(daily_by_site[k], y, cfg_base["crop_boro"])
        for k in site_keys for y in (train_years + test_years)
    }

    samples = (
        make_lhs_samples(1500, train_years, site_keys, split="train", seed=42)
        + make_lhs_samples(450, test_years, site_keys, split="test", seed=99)
    )

    t0 = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=4,
        initializer=_init_worker,
        initargs=(cfg_base, site_dtw, hourly_paths, crop_by_site_year),
    ) as pool:
        df = pd.DataFrame(list(pool.map(_run_sample, samples, chunksize=25)))
    print(f"Simulated {len(df)} runs in {time.perf_counter() - t0:.1f} s")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and explain 2-target solar-water XGBoost models.")
    parser.add_argument("--simulate", action="store_true", help="Re-run all 1,950 physics simulations first.")
    args = parser.parse_args()

    out_csv = ROOT / "data" / "processed" / "simple_solar_water_dataset.csv"
    if args.simulate or not out_csv.exists():
        cfg_base = yaml.safe_load((ROOT / "configs" / "godagari_baseline.yaml").read_text())
        sites_cfg = yaml.safe_load((ROOT / "configs" / "barind_sites.yaml").read_text())
        df = simulate_dataset(cfg_base, sites_cfg)
        df.to_csv(out_csv, index=False)
    else:
        df = pd.read_csv(out_csv)
        print(f"Loaded {len(df)} rows from {out_csv.name}")

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    x_train, x_test = train_df[FEATURES], test_df[FEATURES]

    targets = ["solar_utilization_pct", "reliability"]
    preds_map = {}
    shap_summary = []

    for tgt in targets:
        model = XGBRegressor(
            n_estimators=400, max_depth=5, learning_rate=0.05,
            subsample=0.85, colsample_bytree=0.85, random_state=42, n_jobs=4,
        )
        model.fit(x_train, train_df[tgt])
        pred = model.predict(x_test)
        pred = np.clip(pred, 0.0, 100.0 if tgt == "solar_utilization_pct" else 1.0)
        preds_map[tgt] = pred

        yt = test_df[tgt].to_numpy()
        mae = mean_absolute_error(yt, pred)
        rmse = root_mean_squared_error(yt, pred)
        r2 = r2_score(yt, pred)
        print(f"\n[{tgt}] Held-out 2022-2024: R2={r2:.4f}, RMSE={rmse:.4f}, MAE={mae:.4f}")

        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(x_test)
        mean_abs = np.abs(sv).mean(axis=0)
        imp = pd.DataFrame({
            "target": tgt,
            "feature": FEATURES,
            "share_pct": np.round(100.0 * mean_abs / mean_abs.sum(), 2),
        }).sort_values("share_pct", ascending=False)
        shap_summary.append(imp)
        print(f"Top 5 SHAP drivers for {tgt}:")
        print(imp.head(5).to_string(index=False))

        if tgt == "solar_utilization_pct":
            plt.figure(figsize=(8, 4.8))
            shap.summary_plot(sv, x_test, show=False, max_display=10)
            plt.title("What Controls Solar Electricity Utilization (%)?")
            plt.tight_layout()
            plt.savefig(ROOT / "figures" / "simple_shap_solar_utilization.png", dpi=200, bbox_inches="tight")
            plt.close()

    pd.concat(shap_summary, ignore_index=True).to_csv(
        ROOT / "data" / "processed" / "simple_solar_water_shap.csv", index=False
    )

    # Plot Solar Utilization (%) vs Water Sustainability (Reliability %) + Parity
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sc = axes[0].scatter(
        df["solar_utilization_pct"], df["reliability"] * 100.0,
        c=df["abstraction_cap_mm"], cmap="viridis", s=14, alpha=0.65,
    )
    plt.colorbar(sc, ax=axes[0], label="Groundwater Cap (mm)")
    axes[0].set_xlabel("Solar Electricity Utilization (%)")
    axes[0].set_ylabel("Boro Irrigation Reliability (%)")
    axes[0].set_title("Solar Efficiency vs. Water Sustainability (1,950 Runs)")
    axes[0].grid(True, alpha=0.25)

    yt_s = test_df["solar_utilization_pct"].to_numpy()
    yp_s = preds_map["solar_utilization_pct"]
    axes[1].scatter(yt_s, yp_s, s=16, alpha=0.65, color="#d95f02")
    lims = [min(yt_s.min(), yp_s.min()), max(yt_s.max(), yp_s.max())]
    axes[1].plot(lims, lims, "k--", lw=1)
    axes[1].set_xlabel("Physics Simulator: Solar Utilization (%)")
    axes[1].set_ylabel("XGBoost Prediction (%)")
    axes[1].set_title(f"Held-Out 2022–2024 Parity (R²={r2_score(yt_s, yp_s):.4f})")
    axes[1].grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(ROOT / "figures" / "simple_solar_vs_water_tradeoff.png", dpi=200)
    plt.close()

    print("\nDataset summary (Solar Utilization & Water Sustainability):")
    print(df[["solar_utilization_pct", "reliability", "pv_potential_kwh", "pv_used_kwh", "pumped_mm"]].describe().loc[["min", "50%", "mean", "max"]].round(2).to_string())


if __name__ == "__main__":
    main()
