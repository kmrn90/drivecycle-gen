"""Ambient temperature models (date-driven climatology, seasonal presets, and optional Open-Meteo)."""

from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path

import numpy as np
import requests

from drivecycle_gen.models import WeatherCondition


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
        lat_shift = 0.0
        if lat is not None:
            # Seasonal & zonal North American latitude gradient:
            # - Mid-latitudes (33-50 N): ~-0.65 C/deg in summer, ~-0.85 C/deg in winter
            # - Subtropics (<33 N) & subarctic (>50 N): flattened in summer by maritime humidity & long Arctic daylight
            summer_frac = 0.5 * (1.0 - math.cos(2.0 * math.pi * (doy - 15.0) / 365.0))
            scale = self.lat_gradient_c_per_deg / -0.75
            g_mid = (-0.85 + 0.20 * summer_frac) * scale
            g_ext = (-0.70 + 0.45 * summer_frac) * scale
            if lat < 33.0:
                lat_shift = g_mid * (33.0 - self.reference_lat) + g_ext * (lat - 33.0)
                diurnal *= max(0.58, 1.0 - 0.05 * (33.0 - lat))
            elif lat > 50.0:
                lat_shift = g_mid * (50.0 - self.reference_lat) + g_ext * (lat - 50.0)
                diurnal *= max(0.62, 1.0 - 0.03 * (lat - 50.0))
            else:
                lat_shift = g_mid * (lat - self.reference_lat)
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
    "denver_heatwave": {"mean_c": 31.0, "diurnal_half_amp_c": 7.5, "synoptic_amp_c": 2.0},
    "denver_winter": {"mean_c": -0.5, "diurnal_half_amp_c": 7.2, "synoptic_amp_c": 4.5},
    "desert_summer": {"mean_c": 38.5, "diurnal_half_amp_c": 7.0, "synoptic_amp_c": 1.5},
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


# Empirical FHWA Road Weather Management & HCM adverse-weather road-surface friction & traffic modifiers
WEATHER_CONDITIONS: dict[str, WeatherCondition] = {
    "dry": WeatherCondition(
        name="dry",
        road_friction_mu=0.85,
        highway_speed_factor=1.00,
        arterial_speed_factor=1.00,
        accel_scale=1.00,
        decel_scale=1.00,
        lat_accel_scale=1.00,
        headway_mult=1.00,
        congestion_boost=0.00,
        signal_dwell_mult=1.00,
        passing_burst_scale=1.00,
        grade_traction_penalty_mps_per_pct=0.00,
    ),
    "rain": WeatherCondition(
        name="rain",
        road_friction_mu=0.62,
        highway_speed_factor=0.93,
        arterial_speed_factor=0.94,
        accel_scale=0.86,
        decel_scale=0.82,
        lat_accel_scale=0.80,
        headway_mult=1.18,
        congestion_boost=0.10,
        signal_dwell_mult=1.10,
        passing_burst_scale=0.55,
        grade_traction_penalty_mps_per_pct=0.15,
    ),
    "heavy_rain": WeatherCondition(
        name="heavy_rain",
        road_friction_mu=0.48,
        highway_speed_factor=0.85,
        arterial_speed_factor=0.88,
        accel_scale=0.74,
        decel_scale=0.70,
        lat_accel_scale=0.68,
        headway_mult=1.35,
        congestion_boost=0.18,
        signal_dwell_mult=1.18,
        passing_burst_scale=0.20,
        grade_traction_penalty_mps_per_pct=0.35,
    ),
    "snow": WeatherCondition(
        name="snow",
        road_friction_mu=0.32,
        highway_speed_factor=0.75,
        arterial_speed_factor=0.78,
        accel_scale=0.56,
        decel_scale=0.52,
        lat_accel_scale=0.55,
        headway_mult=1.55,
        congestion_boost=0.26,
        signal_dwell_mult=1.28,
        passing_burst_scale=0.05,
        grade_traction_penalty_mps_per_pct=0.90,
    ),
    "ice": WeatherCondition(
        name="ice",
        road_friction_mu=0.18,
        highway_speed_factor=0.60,
        arterial_speed_factor=0.64,
        accel_scale=0.38,
        decel_scale=0.36,
        lat_accel_scale=0.40,
        headway_mult=1.85,
        congestion_boost=0.36,
        signal_dwell_mult=1.42,
        passing_burst_scale=0.00,
        grade_traction_penalty_mps_per_pct=1.45,
    ),
}


def resolve_weather_condition(
    condition: WeatherCondition | str | None = "dry",
    ambient_temp_c: float | None = None,
    dt: datetime | None = None,
    rng: np.random.Generator | None = None,
) -> WeatherCondition:
    """Resolve a weather surface condition name ('dry', 'rain', 'heavy_rain', 'snow', 'ice', or 'auto').

    When `condition == 'auto'`, stochastically draws realistic dry/rain/snow/ice road conditions
    consistent with the trip's ambient temperature and calendar month.
    """
    if isinstance(condition, WeatherCondition):
        return condition
    if condition is None or condition == "dry":
        return WEATHER_CONDITIONS["dry"]
    if condition == "auto":
        if rng is None:
            rng = np.random.default_rng(0)
        temp_c = 12.0 if ambient_temp_c is None else float(ambient_temp_c)
        month = dt.month if dt is not None else 4
        u = float(rng.random())
        if temp_c <= -1.0:
            # Cold winter day: mostly dry cold pavement, ~24% snow, ~6% ice/freezing
            if u < 0.06:
                return WEATHER_CONDITIONS["ice"]
            if u < 0.30:
                return WEATHER_CONDITIONS["snow"]
            return WEATHER_CONDITIONS["dry"]
        if temp_c <= 2.0:
            # Near-freezing slush/black-ice transition zone
            if u < 0.07:
                return WEATHER_CONDITIONS["ice"]
            if u < 0.22:
                return WEATHER_CONDITIONS["snow"]
            if u < 0.32:
                return WEATHER_CONDITIONS["rain"]
            return WEATHER_CONDITIONS["dry"]
        # Above freezing: higher spring/summer/fall convective rain odds
        wet_prob = 0.22 if month in (4, 5, 6, 9, 10) else 0.14
        if u < wet_prob * 0.25:
            return WEATHER_CONDITIONS["heavy_rain"]
        if u < wet_prob:
            return WEATHER_CONDITIONS["rain"]
        return WEATHER_CONDITIONS["dry"]
    if condition not in WEATHER_CONDITIONS:
        valid = ["auto", *sorted(WEATHER_CONDITIONS)]
        raise KeyError(f"Unknown weather condition {condition!r}. Available: {valid}")
    return WEATHER_CONDITIONS[condition]


def cold_soak_accel_factor(ambient_temp_c: float, elapsed_s: float) -> float:
    """Sub-freezing cold-soak warm-up acceleration moderation during the first 120 s of driving."""
    if ambient_temp_c >= 0.0 or elapsed_s >= 120.0:
        return 1.0
    cold_depth = min(1.0, abs(ambient_temp_c) / 20.0)
    warmup_frac = max(0.0, 1.0 - elapsed_s / 120.0)
    return 1.0 - 0.16 * cold_depth * warmup_frac
