"""Ambient temperature models (date-driven climatology, seasonal presets, and optional Open-Meteo)."""

from __future__ import annotations

import math
import threading
import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import requests

from drivecycle_gen.cachefile import read_json_cache, write_json_cache
from drivecycle_gen.models import WeatherCondition

# Global physical temperature floor: never simulate colder than -30 degC
MIN_AMBIENT_TEMP_C = -30.0
MAX_CLIMATOLOGY_TEMP_C = 48.0
_EPOCH_2000 = datetime(2000, 1, 1, 0, 0, 0)

_NASA_LOCK = threading.Lock()
# After a failed NASA POWER request a provider waits this long before asking again. Failures are still never
# cached permanently, but an outage no longer turns every temperature lookup into a fresh HTTP attempt.
NASA_RETRY_COOLDOWN_S = 60.0
_NASA_MEM_CACHE: dict[str, dict[str, dict[str, float]]] = {}


def _continuous_days(dt: datetime) -> float:
    """Continuous elapsed days since 2000-01-01 (no discontinuity across Dec 31 -> Jan 1)."""
    naive = dt.replace(tzinfo=None) if dt.tzinfo is not None else dt
    return (naive - _EPOCH_2000).total_seconds() / 86400.0


class TemperatureModel(ABC):
    """Interface for ambient air temperature (degC) and optional historical weather/solar conditions."""

    @property
    def used_fallback(self) -> bool:
        """Whether this provider fell back to a secondary model (e.g. climatology) due to fetch failure."""
        return False

    @property
    def effective_source(self) -> str:
        """Resolved weather source label reflecting any runtime fallback."""
        return str(getattr(self, "name", "custom"))

    @abstractmethod
    def temperature_at(
        self,
        dt: datetime,
        elevation_m: float | None = None,
        lat: float | None = None,
        lon: float | None = None,
    ) -> float:
        """Return ambient temperature in degC (clamped >= MIN_AMBIENT_TEMP_C)."""

    def wind_at(
        self,
        dt: datetime,
        lat: float | None = None,
        lon: float | None = None,
        is_highway: bool = True,
    ) -> tuple[float, float]:
        """Return road-height (z=1.8 m) wind speed (m/s) and meteorological direction FROM (deg CW from N).

        Default climatological breeze uses a mild 10 m wind (~3.2 m/s) scaled by Hellman power law.
        """
        cdays = _continuous_days(dt)
        ws10 = 3.2 + 1.1 * math.sin(2.0 * math.pi * cdays / 4.7)
        wd_from = (255.0 + 55.0 * math.sin(2.0 * math.pi * cdays / 6.3)) % 360.0
        alpha = 0.16 if is_highway else 0.28
        v_road = max(0.0, ws10 * ((1.8 / 10.0) ** alpha))
        return round(v_road, 2), round(wd_from, 1)

    def condition_at(
        self,
        dt: datetime,
        elevation_m: float | None = None,
        lat: float | None = None,
        lon: float | None = None,
    ) -> str | None:
        """Optional coherent road-surface condition ('dry', 'rain', 'heavy_rain', 'snow', 'ice') or None."""
        return None

    def solar_irradiance_at(
        self,
        dt: datetime,
        lat: float | None = None,
        lon: float | None = None,
    ) -> float:
        """Estimated downwelling shortwave solar irradiance (W/m^2) for hot-weather AC load."""
        hour = dt.hour + dt.minute / 60.0
        if hour <= 6.5 or hour >= 19.5:
            return 0.0
        doy = dt.timetuple().tm_yday
        season = 0.60 + 0.40 * math.sin(2.0 * math.pi * (doy - 80.0) / 365.0)
        return round(max(0.0, 880.0 * season * math.sin(math.pi * (hour - 6.5) / 13.0)), 1)

    def prefetch_window(
        self,
        start_dt: datetime,
        end_dt: datetime,
        lat: float | None = None,
        lon: float | None = None,
    ) -> None:
        """Optional batch prefetch hook for multi-day simulations so remote APIs are called once."""
        return None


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

# NOAA 1991-2020 Pacific Northwest coastal maritime normals (Seattle, elev ~50 m, lat ~47.6 N)
PACIFIC_COAST_MONTHLY_NORMALS_C: list[tuple[float, float]] = [
    (2.9, 8.3),    # Jan
    (3.2, 9.8),    # Feb
    (4.3, 12.1),   # Mar
    (6.0, 14.9),   # Apr
    (8.8, 18.7),   # May
    (11.4, 21.4),  # Jun
    (13.6, 24.9),  # Jul
    (13.8, 25.1),  # Aug
    (11.4, 21.7),  # Sep
    (7.9, 15.6),   # Oct
    (4.6, 10.5),   # Nov
    (2.6, 7.8),    # Dec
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
        lon: float | None = None,
    ) -> float:
        hour = dt.hour + dt.minute / 60.0 + dt.second / 3600.0
        doy = dt.timetuple().tm_yday + hour / 24.0
        # Invert seasonal calendar by 6 months for Southern Hemisphere latitudes
        season_doy = ((doy - 1.0 + 182.625) % 365.25) + 1.0 if (lat is not None and lat < 0.0) else doy
        t_min = float(np.interp(season_doy, self._doy_knots, self._min_knots))
        t_max = float(np.interp(season_doy, self._doy_knots, self._max_knots))
        t_mean = 0.5 * (t_min + t_max)
        half_amp = 0.5 * (t_max - t_min)

        diurnal = half_amp * math.cos(2.0 * math.pi * (hour - 15.0) / 24.0)
        # Continuous epoch days avoid a synoptic discontinuity across Dec 31 -> Jan 1
        cdays = _continuous_days(dt)
        synoptic = self.synoptic_amp_c * math.sin(
            2.0 * math.pi * cdays / self.synoptic_period_days + self.phase_offset_rad
        )
        lapse = 0.0
        if elevation_m is not None:
            lapse = -self.lapse_rate_c_per_km * ((elevation_m - self.reference_elevation_m) / 1000.0)
        lat_shift = 0.0
        if lat is not None:
            abs_lat = min(75.0, abs(float(lat)))
            # Seasonal & zonal latitude gradient using |lat| (works in both hemispheres):
            # - Tropics (0-23.5 deg): warm maritime/tropical plateau with mild gradient & compressed diurnal swing
            # - Subtropics & mid-latitudes (23.5-50 deg): ~-0.60 C/deg summer, ~-0.80 C/deg winter
            # - High latitudes (50-75 deg): flattened in summer by long daylight
            summer_frac = 0.5 * (1.0 - math.cos(2.0 * math.pi * (season_doy - 15.0) / 365.25))
            scale = self.lat_gradient_c_per_deg / -0.75
            g_mid = (-0.85 + 0.20 * summer_frac) * scale
            g_ext = (-0.68 + 0.43 * summer_frac) * scale
            ref_abs = abs(self.reference_lat)
            if abs_lat < 23.5:
                lat_shift = g_mid * (23.5 - ref_abs) - 0.14 * (23.5 - abs_lat) * scale
                diurnal *= 0.55
            elif abs_lat < 33.0:
                lat_shift = g_mid * (33.0 - ref_abs) + g_ext * (abs_lat - 33.0)
                diurnal *= max(0.58, 1.0 - 0.04 * (33.0 - abs_lat))
            elif abs_lat > 50.0:
                lat_shift = g_mid * (50.0 - ref_abs) + g_ext * (abs_lat - 50.0)
                diurnal *= max(0.62, 1.0 - 0.025 * (abs_lat - 50.0))
            else:
                lat_shift = g_mid * (abs_lat - ref_abs)
            # Southern Hemisphere mid-to-high latitudes have stronger oceanic thermal moderation
            if lat < -23.5:
                diurnal *= 0.78
                if summer_frac > 0.5:
                    lat_shift -= 3.5 * (summer_frac - 0.5) * 2.0
                else:
                    lat_shift += 4.5 * (0.5 - summer_frac) * 2.0
        temp_c = t_mean + diurnal + synoptic + lapse + lat_shift
        return round(min(MAX_CLIMATOLOGY_TEMP_C, max(MIN_AMBIENT_TEMP_C, temp_c)), 2)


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
        lon: float | None = None,
    ) -> float:
        hour = dt.hour + dt.minute / 60.0 + dt.second / 3600.0
        diurnal = self.diurnal_half_amp_c * math.cos(2.0 * math.pi * (hour - 15.0) / 24.0)
        cdays = _continuous_days(dt)
        synoptic = self.synoptic_amp_c * math.sin(
            2.0 * math.pi * cdays / self.synoptic_period_days + self.phase_offset_rad
        )
        lapse = 0.0
        if elevation_m is not None:
            lapse = -self.lapse_rate_c_per_km * ((elevation_m - self.reference_elevation_m) / 1000.0)
        return round(max(MIN_AMBIENT_TEMP_C, self.mean_c + diurnal + synoptic + lapse), 2)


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
        self._grid_elev_m: float | None = None
        self._used_fallback = False
        self._used_live_data = False

    @property
    def used_fallback(self) -> bool:
        return self._used_fallback

    @property
    def effective_source(self) -> str:
        if self._used_fallback and not self._used_live_data:
            return self.fallback.effective_source
        return self.name

    def _fetch_day_hourly(self, date_str: str) -> list[float] | None:
        if date_str in self._day_cache:
            return self._day_cache[date_str]

        cache_file = self.cache_dir / f"openmeteo_{self.lat:.2f}_{self.lon:.2f}_{date_str}.json"
        cached = read_json_cache(cache_file)
        if isinstance(cached, dict) and "temperature_2m" in cached:
            if cached.get("elevation") is not None:
                self._grid_elev_m = float(cached["elevation"])
            temps = cached.get("temperature_2m")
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
            payload = resp.json()
            elev_val = payload.get("elevation")
            if elev_val is not None:
                self._grid_elev_m = float(elev_val)
            temps = payload.get("hourly", {}).get("temperature_2m")
            if not temps or len(temps) < 24 or any(v is None for v in temps[:24]):
                raise ValueError("Incomplete hourly temperature response")
            temps_f = [float(v) for v in temps[:24]]
            try:
                write_json_cache(cache_file, {"date": date_str, "elevation": self._grid_elev_m, "temperature_2m": temps_f})
            except OSError:
                pass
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
        lon: float | None = None,
    ) -> float:
        hourly = self._fetch_day_hourly(dt.strftime("%Y-%m-%d"))
        if hourly is None:
            self._used_fallback = True
            return self.fallback.temperature_at(dt, elevation_m=elevation_m, lat=lat)
        self._used_live_data = True
        hour_f = dt.hour + dt.minute / 60.0 + dt.second / 3600.0
        if dt.hour == 23 and (dt.minute > 0 or dt.second > 0):
            next_hourly = self._fetch_day_hourly((dt + timedelta(days=1)).strftime("%Y-%m-%d"))
            if next_hourly is not None and len(next_hourly) > 0:
                frac = (dt.minute * 60.0 + dt.second) / 3600.0
                base_c = hourly[23] + frac * (next_hourly[0] - hourly[23])
            else:
                base_c = float(hourly[23])
        else:
            base_c = float(np.interp(hour_f, np.arange(24, dtype=float), hourly))
        lapse = 0.0
        if elevation_m is not None:
            if self._grid_elev_m is not None:
                lapse = -6.5 * ((elevation_m - self._grid_elev_m) / 1000.0)
            elif self.reference_elevation_m >= 500.0:
                lapse = -6.5 * ((elevation_m - self.reference_elevation_m) / 1000.0)
        lat_shift = -0.75 * (lat - self.lat) if lat is not None else 0.0
        return round(max(MIN_AMBIENT_TEMP_C, base_c + lapse + lat_shift), 2)


_NASA_ARCHIVE_FIRST_YEAR = 2001
_NASA_ARCHIVE_LAST_YEAR = 2024  # last year treated as complete in NASA POWER


class NasaPowerWeatherProvider(TemperatureModel):
    """Public-domain NASA POWER historical hourly climate provider (temp, precip, solar irradiance).

    Anti-spam design:
    - Snaps coordinates to NASA POWER's 0.5 deg grid (~50 km) so nearby trips share one cache.
    - Prefetches an entire multi-day window in a single HTTP request (never per-driver or per-trip).
    - Caches on disk under `cache_dir/weather/` and in process memory behind a thread lock.
    - Automatically maps future/recent dates onto a completed historical year and clamps T >= -30 C.
    """

    def __init__(
        self,
        lat: float,
        lon: float,
        cache_dir: Path | str = "cache",
        reference_elevation_m: float = 195.0,
        fallback: TemperatureModel | None = None,
        historical_year: int = 2024,
        timeout_s: float = 9.0,
    ) -> None:
        self.name = "nasa_power"
        # Snap to 0.5-deg grid matching NASA POWER MERRA-2 resolution
        self.lat = round(float(lat) * 2.0) / 2.0
        self.lon = round(float(lon) * 2.0) / 2.0
        self.raw_lat = float(lat)
        self.raw_lon = float(lon)
        self.cache_dir = Path(cache_dir) / "weather"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.reference_elevation_m = reference_elevation_m
        self.fallback = fallback or ClimatologyTemperatureModel(reference_elevation_m=reference_elevation_m)
        self.historical_year = int(np.clip(historical_year, 2015, 2024))
        self.timeout_s = timeout_s
        # Hourly maps keyed by "YYYYMMDDHH" -> float
        self._t2m: dict[str, float] = {}
        self._precip: dict[str, float] = {}
        self._solar: dict[str, float] = {}
        self._ws10m: dict[str, float] = {}
        self._wd10m: dict[str, float] = {}
        self._grid_elev_m: float | None = None
        self._fetched_days: set[str] = set()
        self._used_fallback = False
        self._used_live_data = False
        self._fetch_failed = False
        # Monotonic deadlines: per request key after any failure, and provider-wide after a connection failure
        self._retry_after: dict[str, float] = {}
        self._offline_until = 0.0
        # Calendar year that maps onto `historical_year` (None: no mapping needed so far)
        self._anchor_year: int | None = None

    @property
    def used_fallback(self) -> bool:
        return self._used_fallback or (self._fetch_failed and not self._t2m)

    @property
    def effective_source(self) -> str:
        if self.used_fallback and not self._used_live_data and not self._t2m:
            return self.fallback.effective_source
        return self.name

    def _hist_date(self, d: date) -> date:
        """The archive day that stands in for calendar day `d`.

        Days inside the archive are themselves. Later ones are shifted back by whole years so that the
        latest year of the run lands on `historical_year` and the years before it on the years before
        that: a run over New Year reads two consecutive archive years rather than both ends of one.
        """
        anchor = self._anchor_year  # set by prefetch_window, which knows the run's span
        if _NASA_ARCHIVE_FIRST_YEAR <= d.year <= _NASA_ARCHIVE_LAST_YEAR and (
            anchor is None or anchor <= _NASA_ARCHIVE_LAST_YEAR
        ):
            return d
        # Without a prefetched span, and for a year after it, every year reuses `historical_year`
        year = self.historical_year - (max(0, anchor - d.year) if anchor is not None else 0)
        year = max(_NASA_ARCHIVE_FIRST_YEAR, year)
        try:
            return date(year, d.month, d.day)
        except ValueError:  # 29 February mapped onto a year without one
            return date(year, 2, 28)

    def _hist_dt(self, dt: datetime) -> datetime:
        hd = self._hist_date(dt.date())
        return datetime(hd.year, hd.month, hd.day, dt.hour, dt.minute, dt.second)

    def _hour_key(self, dt: datetime, offset_h: int = 0) -> str:
        """Archive key of the hour `offset_h` hours from `dt`, in calendar time.

        The offset is applied before mapping onto the archive, so the hour after 23:00 on a mapped
        31 December is the same archive hour the next lookup will read, not one a year further on.
        """
        return self._hist_dt(dt + timedelta(hours=offset_h)).strftime("%Y%m%d%H")

    def _load_range(self, start_d: date, end_d: date) -> None:
        s_str = start_d.strftime("%Y%m%d")
        e_str = end_d.strftime("%Y%m%d")
        # Skip if every requested day is already loaded in memory
        cur = start_d
        all_loaded = True
        while cur <= end_d:
            if cur.strftime("%Y%m%d") not in self._fetched_days:
                all_loaded = False
                break
            cur += timedelta(days=1)
        if all_loaded:
            return

        cache_key = f"nasa_v2_{self.lat:.1f}_{self.lon:.1f}_{s_str}_{e_str}"
        cache_file = self.cache_dir / f"{cache_key}.json"

        with _NASA_LOCK:
            data = _NASA_MEM_CACHE.get(cache_key)
            if data is None:
                data = read_json_cache(cache_file)
                if isinstance(data, dict) and "T2M" in data:
                    _NASA_MEM_CACHE[cache_key] = data
                else:
                    data = None

        # Skip the remote request while this provider is cooling down after a recent failure
        now = time.monotonic()
        if data is None and (now < self._offline_until or now < self._retry_after.get(cache_key, 0.0)):
            self._fetch_failed = True
            return

        # Perform remote HTTP request outside _NASA_LOCK so CorridorWeatherModel prefetches stations in parallel
        if data is None:
            url = "https://power.larc.nasa.gov/api/temporal/hourly/point"
            params = {
                "parameters": "T2M,PRECTOTCORR,ALLSKY_SFC_SW_DWN,WS10M,WD10M",
                "community": "RE",
                "longitude": round(self.lon, 2),
                "latitude": round(self.lat, 2),
                "start": s_str,
                "end": e_str,
                "format": "JSON",
                "time-standard": "LST",
            }
            try:
                resp = requests.get(url, params=params, timeout=(3.5, self.timeout_s))
                resp.raise_for_status()
                resp_json = resp.json()
                param_block = resp_json.get("properties", {}).get("parameter", {})
                geom_coords = resp_json.get("geometry", {}).get("coordinates") or []
                grid_elev_m = float(geom_coords[2]) if len(geom_coords) >= 3 and geom_coords[2] is not None else None
                t2m_raw = param_block.get("T2M") or {}
                pr_raw = param_block.get("PRECTOTCORR") or {}
                sw_raw = param_block.get("ALLSKY_SFC_SW_DWN") or {}
                ws_raw = param_block.get("WS10M") or {}
                wd_raw = param_block.get("WD10M") or {}
                data = {
                    "ELEV_M": grid_elev_m,
                    "T2M": {k: float(v) for k, v in t2m_raw.items() if v is not None and float(v) > -900.0},
                    "PRECTOTCORR": {k: max(0.0, float(v)) for k, v in pr_raw.items() if v is not None and float(v) > -900.0},
                    "ALLSKY_SFC_SW_DWN": {k: max(0.0, float(v)) for k, v in sw_raw.items() if v is not None and float(v) > -900.0},
                    "WS10M": {k: max(0.0, float(v)) for k, v in ws_raw.items() if v is not None and float(v) > -900.0},
                    "WD10M": {k: float(v) % 360.0 for k, v in wd_raw.items() if v is not None and float(v) > -900.0},
                }
                if not data["T2M"]:
                    self._retry_after[cache_key] = time.monotonic() + NASA_RETRY_COOLDOWN_S
                if data["T2M"]:
                    with _NASA_LOCK:
                        try:
                            write_json_cache(cache_file, data)
                        except Exception:
                            pass
                        _NASA_MEM_CACHE[cache_key] = data
            except Exception as exc:
                # Do not permanently poison _NASA_MEM_CACHE on transient network failures; back off instead
                retry_at = time.monotonic() + NASA_RETRY_COOLDOWN_S
                self._retry_after[cache_key] = retry_at
                if isinstance(exc, (requests.exceptions.ConnectionError, requests.exceptions.Timeout)):
                    self._offline_until = retry_at
                data = {"T2M": {}, "PRECTOTCORR": {}, "ALLSKY_SFC_SW_DWN": {}, "WS10M": {}, "WD10M": {}}

        if data.get("ELEV_M") is not None:
            self._grid_elev_m = float(data["ELEV_M"])
        self._t2m.update(data.get("T2M") or {})
        self._precip.update(data.get("PRECTOTCORR") or {})
        self._solar.update(data.get("ALLSKY_SFC_SW_DWN") or {})
        self._ws10m.update(data.get("WS10M") or {})
        self._wd10m.update(data.get("WD10M") or {})
        if data.get("T2M"):
            cur = start_d
            while cur <= end_d:
                self._fetched_days.add(cur.strftime("%Y%m%d"))
                cur += timedelta(days=1)
        else:
            self._fetch_failed = True

    def _load_chunked(self, start_d: date, end_d: date) -> None:
        """Load arbitrary multi-month windows in <= 90-day chunks without silent truncation."""
        cur = start_d
        while cur <= end_d:
            chunk_end = min(end_d, cur + timedelta(days=89))
            self._load_range(cur, chunk_end)
            cur = chunk_end + timedelta(days=1)

    def prefetch_window(
        self,
        start_dt: datetime,
        end_dt: datetime,
        lat: float | None = None,
        lon: float | None = None,
    ) -> None:
        # Include +1 trailing day so 23:00..23:59 on the last day interpolates smoothly into next-day 00:00
        raw_start = start_dt.date()
        raw_end = max(raw_start, end_dt.date()) + timedelta(days=1)
        in_archive = (
            _NASA_ARCHIVE_FIRST_YEAR <= raw_start.year <= _NASA_ARCHIVE_LAST_YEAR
            and _NASA_ARCHIVE_FIRST_YEAR <= raw_end.year <= _NASA_ARCHIVE_LAST_YEAR
        )
        # A window inside the archive is read as it is; otherwise its last year maps onto `historical_year`
        self._anchor_year = None if in_archive else raw_end.year
        h_start = self._hist_date(raw_start)
        h_end = self._hist_date(raw_end)
        if h_start <= h_end:
            self._load_chunked(h_start, h_end)
        else:  # longer than the archive reaches back: the clamped years overlap
            self._load_chunked(h_start, date(h_start.year, 12, 31))
            self._load_chunked(date(h_end.year, 1, 1), h_end)

    def _ensure_day(self, dt: datetime) -> datetime:
        """Load the archive day standing in for `dt` (and the next one near midnight); return the archive time."""
        hdt = self._hist_dt(dt)
        d_str = hdt.strftime("%Y%m%d")
        if d_str not in self._fetched_days:
            # Fetch a compact 3-day block around un-prefetched single trips so nearby days & midnight 00:00 are cached
            self._load_range(hdt.date(), min(hdt.date() + timedelta(days=2), date(hdt.year, 12, 31)))
        if hdt.hour == 23 and (hdt.minute > 0 or hdt.second > 0):
            next_hd = self._hist_date((dt + timedelta(hours=1)).date())
            if next_hd.strftime("%Y%m%d") not in self._fetched_days:
                self._load_range(next_hd, next_hd + timedelta(days=1))
        return hdt

    def temperature_at(
        self,
        dt: datetime,
        elevation_m: float | None = None,
        lat: float | None = None,
        lon: float | None = None,
    ) -> float:
        hdt = self._ensure_day(dt)
        k0 = hdt.strftime("%Y%m%d%H")
        k1 = self._hour_key(dt, 1)
        t0 = self._t2m.get(k0)
        if t0 is None:
            self._used_fallback = True
            return self.fallback.temperature_at(dt, elevation_m=elevation_m, lat=lat)
        self._used_live_data = True
        t1 = self._t2m.get(k1, t0)
        frac = (hdt.minute * 60.0 + hdt.second) / 3600.0
        base_c = t0 + frac * (t1 - t0)
        lapse = 0.0
        if elevation_m is not None:
            # NASA POWER T2M is already surface air temp at MERRA-2 grid elevation (`_grid_elev_m`).
            # Only apply sub-grid lapse rate relative to `_grid_elev_m` when known (avoiding -10..-20 C
            # bias against hardcoded ~250 m default reference elevations on custom high-altitude routes).
            if self._grid_elev_m is not None:
                lapse = -6.5 * ((elevation_m - self._grid_elev_m) / 1000.0)
            elif self.reference_elevation_m >= 500.0:
                lapse = -6.5 * ((elevation_m - self.reference_elevation_m) / 1000.0)
        lat_shift = -0.75 * (lat - self.raw_lat) if lat is not None else 0.0
        return round(max(MIN_AMBIENT_TEMP_C, base_c + lapse + lat_shift), 2)

    def wind_at(
        self,
        dt: datetime,
        lat: float | None = None,
        lon: float | None = None,
        is_highway: bool = True,
    ) -> tuple[float, float]:
        """Return road-height (z=1.8 m) wind speed (m/s) & direction FROM (deg) using Hellman power law."""
        hdt = self._ensure_day(dt)
        k0 = hdt.strftime("%Y%m%d%H")
        k1 = self._hour_key(dt, 1)
        ws0 = self._ws10m.get(k0)
        wd0 = self._wd10m.get(k0)
        if ws0 is None or wd0 is None:
            return self.fallback.wind_at(dt, lat=lat, lon=lon, is_highway=is_highway)
        ws1 = self._ws10m.get(k1, ws0)
        wd1 = self._wd10m.get(k1, wd0)
        frac = (hdt.minute * 60.0 + hdt.second) / 3600.0
        ws10 = max(0.0, ws0 + frac * (ws1 - ws0))
        r0, r1 = math.radians(wd0), math.radians(wd1)
        vx = (1.0 - frac) * math.sin(r0) + frac * math.sin(r1)
        vy = (1.0 - frac) * math.cos(r0) + frac * math.cos(r1)
        wd_deg = (math.degrees(math.atan2(vx, vy)) + 360.0) % 360.0
        alpha = 0.16 if is_highway else 0.28
        v_road = ws10 * ((1.8 / 10.0) ** alpha)
        return round(v_road, 2), round(wd_deg, 1)

    def solar_irradiance_at(
        self,
        dt: datetime,
        lat: float | None = None,
        lon: float | None = None,
    ) -> float:
        hdt = self._ensure_day(dt)
        k0 = hdt.strftime("%Y%m%d%H")
        val = self._solar.get(k0)
        if val is None:
            return super().solar_irradiance_at(dt, lat=lat, lon=lon)
        return round(max(0.0, float(val)), 1)

    def condition_at(
        self,
        dt: datetime,
        elevation_m: float | None = None,
        lat: float | None = None,
        lon: float | None = None,
    ) -> str | None:
        hdt = self._ensure_day(dt)
        k0 = hdt.strftime("%Y%m%d%H")
        if k0 not in self._t2m:
            return None
        temp_c = self.temperature_at(dt, elevation_m=elevation_m, lat=lat)
        p_now = float(self._precip.get(k0, 0.0))
        # Carryover wetness/snowpack from the prior 2 hours so roads remain slick after a storm passes
        p_prev1 = float(self._precip.get(self._hour_key(dt, -1), 0.0))
        p_prev2 = float(self._precip.get(self._hour_key(dt, -2), 0.0))
        eff_precip = max(p_now, 0.65 * p_prev1, 0.35 * p_prev2)

        if temp_c <= 0.8:
            if eff_precip >= 0.25:
                # Near-freezing rain/sleet transitions to black ice; colder precip is snow
                if -2.0 <= temp_c <= 0.5 and p_now >= 0.45:
                    return "ice"
                return "snow"
            # Refreeze check: was it wet and warmer earlier?
            t_prev2 = self._t2m.get(self._hour_key(dt, -2))
            if t_prev2 is not None and t_prev2 > 1.0 and max(p_prev1, p_prev2) >= 0.5:
                return "ice"
            # 6-hour snowpack persistence: accumulated recent snow stays slick below freezing
            if temp_c <= 0.5:
                snow_6h = sum(
                    float(self._precip.get(self._hour_key(dt, -h), 0.0))
                    for h in range(1, 7)
                )
                if snow_6h >= 1.5:
                    return "snow"
            return "dry"
        if eff_precip >= 3.5:
            return "heavy_rain"
        if eff_precip >= 0.30:
            return "rain"
        return "dry"


class CorridorWeatherModel(TemperatureModel):
    """Spatially interpolated multi-station weather model for long/cross-country corridors (> 180 km).

    Samples 2-5 unique NASA POWER (or climatology) grid stations along the route, prefetches them
    once in parallel, and interpolates temperature, wind vector, solar irradiance, and historical
    road conditions smoothly by (lat, lon) along the trip.
    """

    def __init__(
        self,
        stations: list[tuple[float, float, TemperatureModel]],
        name: str = "nasa_power_corridor",
    ) -> None:
        if not stations:
            raise ValueError("CorridorWeatherModel requires at least one station")
        self.name = name
        self.stations = stations

    @property
    def used_fallback(self) -> bool:
        return any(st.used_fallback for _, _, st in self.stations)

    @property
    def effective_source(self) -> str:
        if all(st.used_fallback and st.effective_source != getattr(st, "name", "") for _, _, st in self.stations):
            fb_name = self.stations[0][2].effective_source
            return f"{fb_name}_corridor"
        return self.name

    def _weights(self, lat: float | None, lon: float | None) -> list[float]:
        n = len(self.stations)
        if n == 1 or lat is None or lon is None:
            return [1.0] + [0.0] * (n - 1)
        cos_lat = max(0.2, math.cos(math.radians(lat)))
        inv_d2: list[float] = []
        for s_lat, s_lon, _ in self.stations:
            d2 = (lat - s_lat) ** 2 + ((lon - s_lon) * cos_lat) ** 2
            if d2 < 1e-6:
                return [1.0 if (sl == s_lat and slo == s_lon) else 0.0 for sl, slo, _ in self.stations]
            inv_d2.append(1.0 / d2)
        tot = sum(inv_d2)
        return [w / tot for w in inv_d2]

    def _nearest_station(self, lat: float | None, lon: float | None) -> TemperatureModel:
        if len(self.stations) == 1 or lat is None or lon is None:
            return self.stations[0][2]
        cos_lat = max(0.2, math.cos(math.radians(lat)))
        best = min(
            self.stations,
            key=lambda st: (lat - st[0]) ** 2 + ((lon - st[1]) * cos_lat) ** 2,
        )
        return best[2]

    def prefetch_window(
        self,
        start_dt: datetime,
        end_dt: datetime,
        lat: float | None = None,
        lon: float | None = None,
    ) -> None:
        if len(self.stations) == 1:
            self.stations[0][2].prefetch_window(start_dt, end_dt)
            return
        with ThreadPoolExecutor(max_workers=min(5, len(self.stations))) as ex:
            futs = [ex.submit(st.prefetch_window, start_dt, end_dt) for _, _, st in self.stations]
            for f in futs:
                try:
                    f.result()
                except Exception:
                    pass

    def temperature_at(
        self,
        dt: datetime,
        elevation_m: float | None = None,
        lat: float | None = None,
        lon: float | None = None,
    ) -> float:
        ws = self._weights(lat, lon)
        val = sum(
            w * st.temperature_at(dt, elevation_m=elevation_m, lat=lat, lon=lon)
            for w, (_, _, st) in zip(ws, self.stations)
            if w > 1e-4
        )
        return round(max(MIN_AMBIENT_TEMP_C, val), 2)

    def wind_at(
        self,
        dt: datetime,
        lat: float | None = None,
        lon: float | None = None,
        is_highway: bool = True,
    ) -> tuple[float, float]:
        ws = self._weights(lat, lon)
        ux = 0.0
        uy = 0.0
        for w, (_, _, st) in zip(ws, self.stations):
            if w <= 1e-4:
                continue
            spd, deg = st.wind_at(dt, lat=lat, lon=lon, is_highway=is_highway)
            rad = math.radians(deg)
            ux += w * spd * math.sin(rad)
            uy += w * spd * math.cos(rad)
        spd_out = math.hypot(ux, uy)
        deg_out = (math.degrees(math.atan2(ux, uy)) + 360.0) % 360.0 if spd_out > 1e-3 else 0.0
        return round(spd_out, 2), round(deg_out, 1)

    def solar_irradiance_at(
        self,
        dt: datetime,
        lat: float | None = None,
        lon: float | None = None,
    ) -> float:
        ws = self._weights(lat, lon)
        val = sum(
            w * st.solar_irradiance_at(dt, lat=lat, lon=lon)
            for w, (_, _, st) in zip(ws, self.stations)
            if w > 1e-4
        )
        return round(max(0.0, val), 1)

    def condition_at(
        self,
        dt: datetime,
        elevation_m: float | None = None,
        lat: float | None = None,
        lon: float | None = None,
    ) -> str | None:
        return self._nearest_station(lat, lon).condition_at(dt, elevation_m=elevation_m, lat=lat, lon=lon)


def get_corridor_temperature_model(
    points: list[tuple[float, float]],
    mode: str = "nasa_power",
    reference_elevation_m: float = 195.0,
    seed: int = 83,
    cache_dir: Path | str = "cache",
    max_stations: int = 5,
) -> TemperatureModel:
    """Create a CorridorWeatherModel for routes spanning > 180 km, or a single station otherwise."""
    if not points:
        return get_temperature_model(mode=mode, reference_elevation_m=reference_elevation_m, seed=seed, cache_dir=cache_dir)
    mid_lat = sum(p[0] for p in points) / len(points)
    mid_lon = sum(p[1] for p in points) / len(points)
    if len(points) < 2 or mode not in ("nasa_power", "historical", "climatology"):
        return get_temperature_model(
            mode=mode, reference_elevation_m=reference_elevation_m, seed=seed,
            lat=mid_lat, lon=mid_lon, cache_dir=cache_dir,
        )

    def _dist_km(a: tuple[float, float], b: tuple[float, float]) -> float:
        cos_l = max(0.2, math.cos(math.radians(0.5 * (a[0] + b[0]))))
        return math.hypot((b[0] - a[0]) * 111.32, (b[1] - a[1]) * 111.32 * cos_l)

    cum = [0.0]
    for p0, p1 in zip(points[:-1], points[1:]):
        cum.append(cum[-1] + _dist_km(p0, p1))
    total_km = cum[-1]
    if total_km < 180.0:
        return get_temperature_model(
            mode=mode, reference_elevation_m=reference_elevation_m, seed=seed,
            lat=mid_lat, lon=mid_lon, cache_dir=cache_dir,
        )

    n_target = min(max_stations, max(2, int(round(total_km / 350.0)) + 1))
    targets = np.linspace(0.0, total_km, n_target)
    sampled: list[tuple[float, float]] = []
    seen_grid: set[tuple[float, float]] = set()
    for d_t in targets:
        idx = int(np.searchsorted(cum, d_t, side="right")) - 1
        idx = max(0, min(len(points) - 2, idx))
        seg_len = max(1e-6, cum[idx + 1] - cum[idx])
        frac = max(0.0, min(1.0, (float(d_t) - cum[idx]) / seg_len))
        la = points[idx][0] + frac * (points[idx + 1][0] - points[idx][0])
        lo = points[idx][1] + frac * (points[idx + 1][1] - points[idx][1])
        gkey = (round(la * 2.0) / 2.0, round(lo * 2.0) / 2.0)
        if gkey not in seen_grid:
            seen_grid.add(gkey)
            sampled.append((la, lo))

    if len(sampled) <= 1:
        return get_temperature_model(
            mode=mode, reference_elevation_m=reference_elevation_m, seed=seed,
            lat=mid_lat, lon=mid_lon, cache_dir=cache_dir,
        )
    stations = [
        (
            la,
            lo,
            get_temperature_model(
                mode=mode,
                reference_elevation_m=reference_elevation_m,
                seed=seed,
                lat=la,
                lon=lo,
                cache_dir=cache_dir,
            ),
        )
        for la, lo in sampled
    ]
    norm_mode = "nasa_power" if mode == "historical" else mode
    return CorridorWeatherModel(stations=stations, name=f"{norm_mode}_corridor")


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


# Where each set of built-in monthly normals was measured: (latitude, elevation in m)
_CLIMATE_ZONE_STATION: dict[str, tuple[float, float]] = {
    "denver": (39.74, 1609.0),
    "pacific": (47.60, 50.0),
    "detroit": (42.50, 195.0),
}


def _climate_zone(lat: float, lon: float, reference_elevation_m: float | None = None) -> str:
    """Which built-in normals apply at a location: 'denver', 'pacific' or 'detroit' (the default)."""
    ref = reference_elevation_m
    if (ref is not None and ref >= 1000.0) or (-112.0 <= lon <= -101.0 and 35.0 <= lat <= 45.0):
        return "denver"
    if lon <= -116.5 and 30.0 <= lat <= 52.0 and (ref is None or ref < 600.0):
        return "pacific"
    return "detroit"


def climate_reference_elevation_m(lat: float, lon: float) -> float:
    """Elevation (m) at which the built-in climate normals for this location hold.

    A region's `reference_elevation_m` is the height its temperatures are lapsed from, so a region made on
    the fly (a custom map route, a city fleet) must take it from the normals it will be given. A fixed
    guess such as 250 m makes mile-high Denver about 9 degC too cold.
    """
    return _CLIMATE_ZONE_STATION[_climate_zone(lat, lon)][1]


def get_temperature_model(
    mode: str = "climatology",
    reference_elevation_m: float = 195.0,
    seed: int = 0,
    lat: float = 42.50,
    lon: float = -83.16,
    cache_dir: Path | str = "cache",
) -> TemperatureModel:
    """Create a TemperatureModel from 'climatology', 'open-meteo', or a fixed season preset.

    Climatology picks its monthly normals by location (see `_climate_zone`): Colorado Front Range, Pacific
    coast or Great Lakes. `reference_elevation_m` is the height a fixed season preset's mean applies at,
    and the fallback reference for live weather whose grid elevation is unknown.
    """
    rng = np.random.default_rng(seed)
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    zone = _climate_zone(lat, lon, reference_elevation_m)
    normals = {"denver": DENVER_MONTHLY_NORMALS_C, "pacific": PACIFIC_COAST_MONTHLY_NORMALS_C}.get(zone, DETROIT_MONTHLY_NORMALS_C)
    ref_lat = _CLIMATE_ZONE_STATION[zone][0]
    clim_name = "climatology" if zone == "detroit" else f"climatology_{zone}"
    # Monthly normals are lapsed from the height they were measured at, not from the caller's region: a
    # cross-country corridor passes one region reference for every station, Denver's included.
    normals_elev_m = _CLIMATE_ZONE_STATION[zone][1]

    if mode == "climatology":
        return ClimatologyTemperatureModel(
            monthly_normals_c=normals,
            name=clim_name,
            reference_elevation_m=normals_elev_m,
            phase_offset_rad=phase,
            reference_lat=ref_lat,
        )
    if mode in ("nasa_power", "historical"):
        fallback = ClimatologyTemperatureModel(
            monthly_normals_c=normals,
            name=clim_name,
            reference_elevation_m=normals_elev_m,
            phase_offset_rad=phase,
            reference_lat=ref_lat,
        )
        # Map seed deterministically to a completed historical year in 2019..2024
        hist_year = 2019 + (int(seed) % 6)
        return NasaPowerWeatherProvider(
            lat=lat,
            lon=lon,
            cache_dir=cache_dir,
            reference_elevation_m=reference_elevation_m,
            fallback=fallback,
            historical_year=hist_year,
        )
    if mode == "open-meteo":
        fallback = ClimatologyTemperatureModel(
            monthly_normals_c=normals,
            name=clim_name,
            reference_elevation_m=normals_elev_m,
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
        valid = ["nasa_power", "historical", "climatology", "open-meteo", *sorted(SEASON_PRESETS)]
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
    temp_model: TemperatureModel | None = None,
    elevation_m: float | None = None,
    lat: float | None = None,
    lon: float | None = None,
) -> WeatherCondition:
    """Resolve a weather surface condition name ('dry', 'rain', 'heavy_rain', 'snow', 'ice', or 'auto').

    When `condition == 'auto'`, uses coherent historical weather from `temp_model.condition_at(...)`
    if available (e.g. NASA POWER), otherwise stochastically draws realistic dry/rain/snow/ice
    conditions consistent with ambient temperature and calendar month.
    """
    if isinstance(condition, WeatherCondition):
        return condition
    if condition is None or condition == "dry":
        return WEATHER_CONDITIONS["dry"]
    if condition == "auto":
        # Always consume one uniform draw upfront so RNG stream stays invariant whether remote weather succeeds or falls back
        u = float(rng.random()) if rng is not None else float(np.random.default_rng(0).random())
        if temp_model is not None and dt is not None:
            hist_cond = temp_model.condition_at(dt, elevation_m=elevation_m, lat=lat, lon=lon)
            if hist_cond in WEATHER_CONDITIONS:
                return WEATHER_CONDITIONS[hist_cond]
        temp_c = 12.0 if ambient_temp_c is None else float(ambient_temp_c)
        month = dt.month if dt is not None else 4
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
