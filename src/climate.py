"""Climate data loading and downloading utilities (NASA POWER daily & hourly)."""

from pathlib import Path
import json
import urllib.request
import numpy as np
import pandas as pd
import pvlib

ROOT = Path(__file__).resolve().parent.parent
CLIMATE_DIR = ROOT / "data" / "raw" / "climate"


def fetch_nasa_power_daily(
    lat: float,
    lon: float,
    start_year: int = 2001,
    end_year: int = 2024,
    cache_path: Path | None = None,
) -> pd.DataFrame:
    """Download or load cached NASA POWER daily agro-climate data."""
    if cache_path is None:
        cache_path = CLIMATE_DIR / f"nasa_power_daily_{lat:.2f}_{lon:.2f}_{start_year}_{end_year}.json"
    else:
        cache_path = Path(cache_path)

    if not cache_path.exists():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        url = (
            "https://power.larc.nasa.gov/api/temporal/daily/point"
            "?parameters=ALLSKY_SFC_SW_DWN,T2M_MAX,T2M_MIN,T2M,RH2M,WS2M,PRECTOTCORR"
            f"&community=AG&longitude={lon}&latitude={lat}"
            f"&start={start_year}0101&end={end_year}1231&format=JSON"
        )
        urllib.request.urlretrieve(url, cache_path)

    raw = json.loads(cache_path.read_text())
    df = pd.DataFrame(raw["properties"]["parameter"])
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    df.index.name = "date"
    df = df.replace(-999.0, np.nan).sort_index()
    return df


def fetch_nasa_power_hourly_year(
    lat: float,
    lon: float,
    year: int,
    albedo: float = 0.2,
    cache_path: Path | None = None,
) -> pd.DataFrame:
    """Download or load cached NASA POWER hourly data for one year and compute POA irradiance."""
    if cache_path is None:
        cache_path = CLIMATE_DIR / f"nasa_power_hourly_{lat:.2f}_{lon:.2f}_{year}.json"
    else:
        cache_path = Path(cache_path)

    if not cache_path.exists():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        url = (
            "https://power.larc.nasa.gov/api/temporal/hourly/point"
            "?parameters=ALLSKY_SFC_SW_DWN,T2M,WS2M,RH2M"
            f"&community=AG&longitude={lon}&latitude={lat}"
            f"&start={year}0101&end={year}1231&time-standard=UTC&format=JSON"
        )
        urllib.request.urlretrieve(url, cache_path)

    raw = json.loads(cache_path.read_text())
    unit = raw["parameters"]["ALLSKY_SFC_SW_DWN"]["units"]
    if unit == "MJ/hr":
        scale = 1e6 / 3600.0
    elif unit in ("W/m^2", "Wh/m^2"):
        scale = 1.0
    else:
        raise ValueError(f"Unexpected NASA POWER hourly irradiance unit: {unit}")

    params = raw["properties"]["parameter"]
    keys = sorted(params["ALLSKY_SFC_SW_DWN"].keys())
    times_start = pd.to_datetime(keys, format="%Y%m%d%H", utc=True)
    times_mid = times_start + pd.Timedelta(minutes=30)

    ghi_w = np.array([params["ALLSKY_SFC_SW_DWN"][k] for k in keys], dtype=float) * scale
    ghi_w = np.where(ghi_w < 0, 0.0, ghi_w)
    temp_c = np.array([params["T2M"][k] for k in keys], dtype=float)
    temp_c = np.where(temp_c < -90, np.nan, temp_c)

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

    df = pd.DataFrame({
        "time_utc": times_start,
        "time_bst": times_start.tz_convert("Asia/Dhaka"),
        "ghi_w_m2": ghi_w,
        "gpv_w_m2": poa["poa_global"].fillna(0.0).clip(lower=0.0).values,
        "temp_c": pd.Series(temp_c).ffill().bfill().values,
    })
    return df
