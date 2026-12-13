"""Generate Latin Hypercube Sampling (LHS) physics simulation dataset across 3 Barind sites."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.stats import qmc
import yaml

from cropwater import simulate_boro_demand_year
from simulator import Design, simulate_season

ROOT = Path(__file__).resolve().parent.parent

# Global worker cache populated per worker process
_WORKER_STATE: dict = {}


def _init_worker(cfg_base: dict, site_dtw: dict, daily_by_site: dict, hourly_paths: dict, crop_by_site_year: dict):
    _WORKER_STATE["cfg"] = cfg_base
    _WORKER_STATE["dtw"] = site_dtw
    _WORKER_STATE["daily"] = daily_by_site
    _WORKER_STATE["hourly_paths"] = hourly_paths
    _WORKER_STATE["hourly_cache"] = {}
    _WORKER_STATE["crop"] = crop_by_site_year


def _run_one_sample(sample: dict) -> dict:
    st = _WORKER_STATE
    skey = sample["site_key"]
    yr = int(sample["year"])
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

    t0 = time.perf_counter()
    res, _ = simulate_season(design, met_h, crop_daily, monthly_dtw, gw_cfg, st["cfg"], auto_shutoff=True)
    sim_ms = (time.perf_counter() - t0) * 1000.0

    # Compute pre-simulation climate & groundwater input features
    bst_dates = met_h["time_bst"].dt.tz_localize(None).dt.normalize()
    in_season = met_h[(bst_dates >= crop_daily.index.min()) & (bst_dates <= crop_daily.index.max())]
    daytime = in_season[in_season["gpv_w_m2"] > 10.0]

    boro_dtw = monthly_dtw.loc[[1, 2, 3, 4, 5]] + gw_cfg["dtw_offset_m"]

    return {
        "split": sample["split"],
        "site_key": skey,
        "year": yr,
        "ppeak_w": design.ppeak_w,
        "pump_rated_w": design.pump_rated_w,
        "tank_volume_m3": design.tank_volume_m3,
        "area_ha": design.area_ha,
        "dtw_offset_m": gw_cfg["dtw_offset_m"],
        "abstraction_cap_mm": gw_cfg["abstraction_cap_mm"],
        "boro_mean_dtw_m": round(float(boro_dtw.mean()), 3),
        "dtw_apr_m": round(float(monthly_dtw.loc[4] + gw_cfg["dtw_offset_m"]), 3),
        "boro_mean_gpv_w_m2": round(float(daytime["gpv_w_m2"].mean()), 2),
        "boro_solar_kwh_m2": round(float(in_season["gpv_w_m2"].sum() / 1000.0), 2),
        "boro_mean_temp_c": round(float(daytime["temp_c"].mean()), 2),
        "boro_rain_mm": float(crop_summ["rain_total_mm"]),
        "boro_et0_mm": float(crop_summ["et0_total_mm"]),
        "demand_mm": float(res["demand_mm"]),
        "demand_m3": float(res["demand_m3"]),
        "pumped_m3": float(res["pumped_m3"]),
        "pumped_mm": float(res["pumped_mm"]),
        "delivered_m3": float(res["delivered_m3"]),
        "unmet_m3": float(res["unmet_m3"]),
        "overflow_m3": float(res["overflow_m3"]),
        "reliability": float(res["reliability"]),
        "max_drawdown_m": float(res["max_drawdown_m"]),
        "annualized_cost_usd": float(res["annualized_cost_usd"]),
        "sim_runtime_ms": round(sim_ms, 2),
    }


def make_lhs_samples(n: int, years: list[int], sites: list[str], split: str, seed: int) -> list[dict]:
    """Sample 6 continuous design/GW variables via LHS and stratify site & year."""
    sampler = qmc.LatinHypercube(d=6, seed=seed)
    u = sampler.random(n=n)
    # Bounds: ppeak_w, pump_ratio, tank_m3, area_ha, dtw_offset_m, abstraction_cap_mm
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


def main() -> None:
    cfg_base = yaml.safe_load((ROOT / "configs" / "godagari_baseline.yaml").read_text())
    sites_cfg = yaml.safe_load((ROOT / "configs" / "barind_sites.yaml").read_text())
    site_keys = list(sites_cfg["sites"].keys())
    train_years = sites_cfg["years"]["train_years"]
    test_years = sites_cfg["years"]["test_years"]

    dtw_all = pd.read_csv(ROOT / "data" / "processed" / "barind_3sites_monthly_dtw.csv")
    site_dtw = {
        k: dtw_all.loc[dtw_all["site_key"] == k].set_index("month")["dtw_m"]
        for k in site_keys
    }

    daily_by_site = {
        k: pd.read_pickle(ROOT / "data" / "processed" / f"daily_{k}_2001_2024.pkl")
        for k in site_keys
    }
    hourly_paths = {
        (k, y): ROOT / "data" / "processed" / "hourly_cache" / f"{k}_{y}.pkl"
        for k in site_keys
        for y in (train_years + test_years)
    }
    crop_by_site_year = {
        (k, y): simulate_boro_demand_year(daily_by_site[k], y, cfg_base["crop_boro"])
        for k in site_keys
        for y in (train_years + test_years)
    }

    samples = (
        make_lhs_samples(1500, train_years, site_keys, split="train", seed=42)
        + make_lhs_samples(450, test_years, site_keys, split="test", seed=99)
    )
    print(f"Running {len(samples)} LHS simulations (1500 train <=2021, 450 test 2022-2024)...")
    t0 = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=4,
        initializer=_init_worker,
        initargs=(cfg_base, site_dtw, daily_by_site, hourly_paths, crop_by_site_year),
    ) as pool:
        rows = list(pool.map(_run_one_sample, samples, chunksize=25))
    elapsed = time.perf_counter() - t0

    df = pd.DataFrame(rows)
    out_path = ROOT / "data" / "processed" / "barind_lhs_dataset.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows to {out_path} in {elapsed:.1f} s (mean physics runtime {df['sim_runtime_ms'].mean():.1f} ms/run)")
    print(df.groupby("split")[["reliability", "pumped_mm", "unmet_m3", "max_drawdown_m"]].describe().round(3).to_string())


if __name__ == "__main__":
    main()
