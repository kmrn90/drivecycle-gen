"""Ambient temperature models (date-driven climatology, seasonal presets, and optional Open-Meteo)."""

from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path

import numpy as np
import requests


class TemperatureModel(ABC):
    """Interface for ambient air temperature (degC) given wall-clock time and elevation."""

    @abstractmethod
    def temperature_at(
        self,
        dt: datetime,
        elevation_m: float | None = None,
        lat: float | None = None,
    ) -> float:
        """Return ambient temperature in degC."""


# NOAA 1991-2020 Detroit Metro monthly normal daily (min_c, max_c) for Jan..Dec (elev ~195 m)
DETROIT_MONTHLY_NORMALS_C: list[tuple[float, float]] = [
    (-7.4, -0.3),  # Jan
    (-6.5, 1.3),   # Feb
    (-2.1, 7.2),   # Mar
    (3.8, 14.3),   # Apr
    (9.9, 21.0),   # May
    (15.6, 26.4),  # Jun
    (18.1, 28.7),  # Jul
    (17.3, 27.6),  # Aug
    (13.1, 23.6),  # Sep
    (6.7, 16.4),   # Oct
    (1.1, 8.9),    # Nov
    (-4.1, 2.3),   # Dec
]

# NOAA 1991-2020 Denver Front Range monthly normal daily (min_c, max_c) for Jan..Dec (elev ~1,609 m)
# Reflects the wide Rocky Mountain high-altitude diurnal swing (14-16 degC day-to-night)
DENVER_MONTHLY_NORMALS_C: list[tuple[float, float]] = [
    (-7.9, 6.9),   # Jan
    (-6.7, 8.1),   # Feb
    (-2.5, 13.4),  # Mar
    (1.4, 16.8),   # Apr
    (6.7, 22.1),   # May
    (11.9, 28.4),  # Jun
    (15.5, 31.8),  # Jul
    (14.5, 30.6),  # Aug
    (9.6, 26.2),   # Sep
    (2.6, 18.8),   # Oct
    (-3.6, 11.7),  # Nov
    (-7.9, 6.7),   # Dec
]

# Approximate day-of-year midpoints for each month (Jan 15 .. Dec 15)
_MONTH_DOY = np.array([15, 45, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349], dtype=float)


class ClimatologyTemperatureModel(TemperatureModel):
    """Date-driven diurnal + synoptic temperature model anchored to monthly climate normals.

    Automatically derives realistic daily min/max from any calendar date (with circular
    interpolation across the year), diurnal peak at 15:00 / trough at 05:00, multi-day
    weather fronts, and elevation lapse rate (-6.5 degC per 1,000 m).
    """

    def __init__(
        self,
        monthly_normals_c: list[tuple[float, float]] | None = None,
        name: str = "climatology",
        reference_elevation_m: float = 195.0,
        synoptic_amp_c: float = 3.5,
        synoptic_period_days: float = 5.5,
        phase_offset_rad: float = 0.0,
        lapse_rate_c_per_km: float = 6.5,
        reference_lat: float = 42.50,
        lat_gradient_c_per_deg: float = -0.75,
    ) -> None:
        self.name = name
        normals = monthly_normals_c or DETROIT_MONTHLY_NORMALS_C
        mins = np.array([x[0] for x in normals], dtype=float)
        maxs = np.array([x[1] for x in normals], dtype=float)
        # Pad ends for smooth periodic wrap across Dec <-> Jan
        self._doy_knots = np.concatenate([[_MONTH_DOY[-1] - 365.0], _MONTH_DOY, [_MONTH_DOY[0] + 365.0]])
        self._min_knots = np.concatenate([[mins[-1]], mins, [mins[0]]])
        self._max_knots = np.concatenate([[maxs[-1]], maxs, [maxs[0]]])
        self.reference_elevation_m = reference_elevation_m
        self.synoptic_amp_c = synoptic_amp_c
        self.synoptic_period_days = synoptic_period_days
        self.phase_offset_rad = phase_offset_rad
        self.lapse_rate_c_per_km = lapse_rate_c_per_km
        self.reference_lat = reference_lat
        self.lat_gradient_c_per_deg = lat_gradient_c_per_deg

    def temperature_at(
        self,
        dt: datetime,
        elevation_m: float | None = None,
        lat: float | None = None,
    ) -> float:
        hour = dt.hour + dt.minute / 60.0 + dt.second / 3600.0
        doy = dt.timetuple().tm_yday + hour / 24.0
        t_min = float(np.interp(doy, self._doy_knots, self._min_knots))
        t_max = float(np.interp(doy, self._doy_knots, self._max_knots))
        t_mean = 0.5 * (t_min + t_max)
        half_amp = 0.5 * (t_max - t_min)

        diurnal = half_amp * math.cos(2.0 * math.pi * (hour - 15.0) / 24.0)
        synoptic = self.synoptic_amp_c * math.sin(
            2.0 * math.pi * doy / self.synoptic_period_days + self.phase_offset_rad
        )
        lapse = 0.0
        if elevation_m is not None:
            lapse = -self.lapse_rate_c_per_km * ((elevation_m - self.reference_elevation_m) / 1000.0)
        lat_shift = self.lat_gradient_c_per_deg * (lat - self.reference_lat) if lat is not None else 0.0
        return round(t_mean + diurnal + synoptic + lapse + lat_shift, 2)


class DiurnalTemperatureModel(TemperatureModel):
    """Fixed-season diurnal + multi-day synoptic drift + elevation lapse-rate model."""

    def __init__(
        self,
        name: str,
        mean_c: float,
        diurnal_half_amp_c: float,
        reference_elevation_m: float = 195.0,
        synoptic_amp_c: float = 2.5,
        synoptic_period_days: float = 5.5,
        phase_offset_rad: float = 0.0,
        lapse_rate_c_per_km: float = 6.5,
    ) -> None:
        self.name = name
        self.mean_c = mean_c
        self.diurnal_half_amp_c = diurnal_half_amp_c
        self.reference_elevation_m = reference_elevation_m
        self.synoptic_amp_c = synoptic_amp_c
        self.synoptic_period_days = synoptic_period_days
        self.phase_offset_rad = phase_offset_rad
        self.lapse_rate_c_per_km = lapse_rate_c_per_km

    def temperature_at(
        self,
        dt: datetime,
        elevation_m: float | None = None,
        lat: float | None = None,
    ) -> float:
        hour = dt.hour + dt.minute / 60.0 + dt.second / 3600.0
        diurnal = self.diurnal_half_amp_c * math.cos(2.0 * math.pi * (hour - 15.0) / 24.0)
        day_num = dt.timetuple().tm_yday + hour / 24.0
        synoptic = self.synoptic_amp_c * math.sin(
            2.0 * math.pi * day_num / self.synoptic_period_days + self.phase_offset_rad
        )
        lapse = 0.0
        if elevation_m is not None:
            lapse = -self.lapse_rate_c_per_km * ((elevation_m - self.reference_elevation_m) / 1000.0)
        return round(self.mean_c + diurnal + synoptic + lapse, 2)


class OpenMeteoTemperatureProvider(TemperatureModel):
    """Optional historical hourly ambient temperature lookup via Open-Meteo Archive API.

    Caches daily hourly series locally under `cache_dir/weather/` and falls back cleanly
    to `ClimatologyTemperatureModel` if offline or if a future date is requested.
    Note: Open-Meteo's free tier is licensed under CC BY 4.0 (non-commercial).
    """

    def __init__(
        self,
        lat: float,
        lon: float,
        cache_dir: Path | str = "cache",
        reference_elevation_m: float = 195.0,
        fallback: TemperatureModel | None = None,
        timeout_s: float = 10.0,
    ) -> None:
        self.name = "open-meteo"
        self.lat = lat
        self.lon = lon
        self.cache_dir = Path(cache_dir) / "weather"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.reference_elevation_m = reference_elevation_m
        self.fallback = fallback or ClimatologyTemperatureModel(reference_elevation_m=reference_elevation_m)
        self.timeout_s = timeout_s
        self._day_cache: dict[str, list[float] | None] = {}

    def _fetch_day_hourly(self, date_str: str) -> list[float] | None:
        if date_str in self._day_cache:
            return self._day_cache[date_str]

        cache_file = self.cache_dir / f"openmeteo_{self.lat:.2f}_{self.lon:.2f}_{date_str}.json"
        if cache_file.exists():
            temps = json.loads(cache_file.read_text()).get("temperature_2m")
            self._day_cache[date_str] = temps
            return temps

        url = "https://archive-api.open-meteo.com/v1/archive"
        params = {
            "latitude": round(self.lat, 4),
            "longitude": round(self.lon, 4),
            "start_date": date_str,
            "end_date": date_str,
            "hourly": "temperature_2m",
            "timezone": "auto",
        }
        try:
            resp = requests.get(url, params=params, timeout=self.timeout_s)
            resp.raise_for_status()
            temps = resp.json().get("hourly", {}).get("temperature_2m")
            if not temps or len(temps) < 24 or any(v is None for v in temps[:24]):
                raise ValueError("Incomplete hourly temperature response")
            temps_f = [float(v) for v in temps[:24]]
            cache_file.write_text(json.dumps({"date": date_str, "temperature_2m": temps_f}))
            self._day_cache[date_str] = temps_f
            return temps_f
        except Exception:
            self._day_cache[date_str] = None
            return None

    def temperature_at(
        self,
        dt: datetime,
        elevation_m: float | None = None,
        lat: float | None = None,
    ) -> float:
        hourly = self._fetch_day_hourly(dt.strftime("%Y-%m-%d"))
        if hourly is None:
            return self.fallback.temperature_at(dt, elevation_m=elevation_m, lat=lat)
        hour_f = dt.hour + dt.minute / 60.0 + dt.second / 3600.0
        base_c = float(np.interp(hour_f, np.arange(24, dtype=float), hourly))
        lapse = 0.0
        if elevation_m is not None:
            lapse = -6.5 * ((elevation_m - self.reference_elevation_m) / 1000.0)
        lat_shift = -0.75 * (lat - self.lat) if lat is not None else 0.0
        return round(base_c + lapse + lat_shift, 2)


SEASON_PRESETS: dict[str, dict[str, float]] = {
    "detroit_spring": {"mean_c": 12.0, "diurnal_half_amp_c": 5.5, "synoptic_amp_c": 3.0},
    "detroit_summer": {"mean_c": 25.0, "diurnal_half_amp_c": 5.5, "synoptic_amp_c": 2.5},
    "detroit_heatwave": {"mean_c": 34.0, "diurnal_half_amp_c": 4.5, "synoptic_amp_c": 2.0},
    "detroit_fall": {"mean_c": 11.0, "diurnal_half_amp_c": 5.0, "synoptic_amp_c": 3.0},
    "detroit_winter": {"mean_c": -4.0, "diurnal_half_amp_c": 3.5, "synoptic_amp_c": 4.0},
    "detroit_extreme_cold": {"mean_c": -14.0, "diurnal_half_amp_c": 3.5, "synoptic_amp_c": 3.0},
    "denver_spring": {"mean_c": 10.0, "diurnal_half_amp_c": 7.5, "synoptic_amp_c": 4.0},
    "denver_summer": {"mean_c": 23.5, "diurnal_half_amp_c": 8.0, "synoptic_amp_c": 2.5},
    "denver_winter": {"mean_c": -0.5, "diurnal_half_amp_c": 7.2, "synoptic_amp_c": 4.5},
}


def get_temperature_model(
    mode: str = "climatology",
    reference_elevation_m: float = 195.0,
    seed: int = 0,
    lat: float = 42.50,
    lon: float = -83.16,
    cache_dir: Path | str = "cache",
) -> TemperatureModel:
    """Create a TemperatureModel from 'climatology', 'open-meteo', or a fixed season preset.

    Automatically selects Colorado Front Range NOAA normals when `lon < -100` or
    `reference_elevation_m >= 1000 m`.
    """
    rng = np.random.default_rng(seed)
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    use_denver = (lon < -100.0) or (reference_elevation_m >= 1000.0)
    normals = DENVER_MONTHLY_NORMALS_C if use_denver else DETROIT_MONTHLY_NORMALS_C
    ref_lat = 39.74 if use_denver else 42.50
    clim_name = "climatology_denver" if use_denver else "climatology"

    if mode == "climatology":
        return ClimatologyTemperatureModel(
            monthly_normals_c=normals,
            name=clim_name,
            reference_elevation_m=reference_elevation_m,
            phase_offset_rad=phase,
            reference_lat=ref_lat,
        )
    if mode == "open-meteo":
        fallback = ClimatologyTemperatureModel(
            monthly_normals_c=normals,
            name=clim_name,
            reference_elevation_m=reference_elevation_m,
            phase_offset_rad=phase,
            reference_lat=ref_lat,
        )
        return OpenMeteoTemperatureProvider(
            lat=lat,
            lon=lon,
            cache_dir=cache_dir,
            reference_elevation_m=reference_elevation_m,
            fallback=fallback,
        )
    if mode not in SEASON_PRESETS:
        valid = ["climatology", "open-meteo", *sorted(SEASON_PRESETS)]
        raise KeyError(f"Unknown weather/season mode {mode!r}. Available: {valid}")
    p = SEASON_PRESETS[mode]
    return DiurnalTemperatureModel(
        name=mode,
        mean_c=p["mean_c"],
        diurnal_half_amp_c=p["diurnal_half_amp_c"],
        reference_elevation_m=reference_elevation_m,
        synoptic_amp_c=p["synoptic_amp_c"],
        phase_offset_rad=phase,
    )
