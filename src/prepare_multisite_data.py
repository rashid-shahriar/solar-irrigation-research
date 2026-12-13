"""Prepare groundwater depth tables and 2001-2024 daily + multi-year hourly climate for 3 Barind sites."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import pandas as pd
import yaml

from climate import CLIMATE_DIR, fetch_nasa_power_daily, fetch_nasa_power_hourly_year
from cropwater import compute_fao56_et0, simulate_boro_demand_year

ROOT = Path(__file__).resolve().parent.parent
MONTH_COLS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]


def build_3sites_dtw(sites_cfg: dict) -> pd.DataFrame:
    xlsx = ROOT / "data" / "raw" / "groundwater_jameel2022" / "monthly_groundwater_levels.xlsx"
    df = pd.read_excel(xlsx)
    rows = []
    for key, s in sites_cfg.items():
        match = df.loc[df["StationID"].astype(str) == s["station_id"]]
        if match.empty:
            raise ValueError(f"StationID {s['station_id']} not found")
        row = match.iloc[0]
        for idx, m in enumerate(MONTH_COLS, start=1):
            gwl = float(row[m])
            rows.append({
                "site_key": key,
                "site_name": s["name"],
                "station_id": s["station_id"],
                "month": idx,
                "month_name": m,
                "gwl_masl": gwl,
                "dem_m": float(s["dem_elevation_m"]),
                "dtw_m": float(s["dem_elevation_m"]) - gwl,
            })
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "data" / "processed" / "barind_3sites_monthly_dtw.csv", index=False)
    return out


def _download_hourly_task(site_key: str, lat: float, lon: float, year: int, albedo: float) -> tuple[str, int, int]:
    # Reuse existing Godagari 2024/2020/2013/2006 cache filenames if present
    alt_cache = CLIMATE_DIR / f"nasa_power_hourly_{site_key}_{year}.json"
    std_cache = CLIMATE_DIR / f"nasa_power_hourly_{lat:.2f}_{lon:.2f}_{year}.json"
    cache = alt_cache if alt_cache.exists() else std_cache
    met = fetch_nasa_power_hourly_year(lat, lon, year, albedo=albedo, cache_path=cache)
    parquet_dir = ROOT / "data" / "processed" / "hourly_cache"
    parquet_dir.mkdir(parents=True, exist_ok=True)
    met.to_pickle(parquet_dir / f"{site_key}_{year}.pkl")
    return site_key, year, len(met)


def main() -> None:
    base_cfg = yaml.safe_load((ROOT / "configs" / "godagari_baseline.yaml").read_text())
    sites_all = yaml.safe_load((ROOT / "configs" / "barind_sites.yaml").read_text())
    sites_cfg = sites_all["sites"]
    years_cfg = sites_all["years"]

    dtw_df = build_3sites_dtw(sites_cfg)
    print("3-site Barind DTW summary (Jan / Apr / Oct / Annual mean):")
    piv = dtw_df.pivot(index="site_key", columns="month", values="dtw_m")
    print(pd.DataFrame({
        "Jan_m": piv[1], "Apr_m": piv[4], "Oct_m": piv[10], "Mean_m": piv.mean(axis=1),
    }).round(2).to_string())

    # Daily climate + Boro demand for all 3 sites (2001-2024)
    demand_rows = []
    for key, s in sites_cfg.items():
        daily = fetch_nasa_power_daily(
            s["latitude"], s["longitude"], years_cfg["daily_start"], years_cfg["daily_end"],
            cache_path=CLIMATE_DIR / f"nasa_power_daily_{key}_{years_cfg['daily_start']}_{years_cfg['daily_end']}.json"
            if (CLIMATE_DIR / f"nasa_power_daily_{key}_{years_cfg['daily_start']}_{years_cfg['daily_end']}.json").exists()
            else None,
        )
        daily["et0_mm"] = compute_fao56_et0(daily, s["latitude"], s["dem_elevation_m"])
        daily.to_pickle(ROOT / "data" / "processed" / f"daily_{key}_2001_2024.pkl")
        for y in years_cfg["hourly_years"]:
            _, summ = simulate_boro_demand_year(daily, y, base_cfg["crop_boro"])
            demand_rows.append({"site_key": key, **summ})
    pd.DataFrame(demand_rows).to_csv(ROOT / "data" / "processed" / "barind_3sites_boro_demand.csv", index=False)

    # Hourly climate download + POA cache across 3 sites x 13 years
    tasks = [
        (key, s["latitude"], s["longitude"], y, base_cfg["pv_pump"]["albedo"])
        for key, s in sites_cfg.items()
        for y in years_cfg["hourly_years"]
    ]
    print(f"\nCaching {len(tasks)} hourly site-year weather datasets...")
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_download_hourly_task, *t) for t in tasks]
        done_cnt = 0
        for f in as_completed(futs):
            k, y, n = f.result()
            done_cnt += 1
            if done_cnt % 10 == 0 or done_cnt == len(tasks):
                print(f"  cached {done_cnt}/{len(tasks)} (latest: {k} {y}, {n} hrs)")


if __name__ == "__main__":
    main()
