"""Ambient temperature models (parametric diurnal/seasonal + optional Open-Meteo)."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from datetime import datetime

import numpy as np


class TemperatureModel(ABC):
    """Interface for ambient air temperature (degC) given wall-clock time and elevation."""

    @abstractmethod
    def temperature_at(self, dt: datetime, elevation_m: float | None = None) -> float:
        """Return ambient temperature in degC."""


class DiurnalTemperatureModel(TemperatureModel):
    """Smooth diurnal + multi-day synoptic drift + elevation lapse-rate temperature model.

    Peaks around 15:00 local time and hits daily minimum around 05:00 local time.
    """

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

    def temperature_at(self, dt: datetime, elevation_m: float | None = None) -> float:
        hour = dt.hour + dt.minute / 60.0 + dt.second / 3600.0
        # Minimum at 05:00, maximum at 15:00 -> cos shifted so peak is at hour 15
        diurnal = self.diurnal_half_amp_c * math.cos(2.0 * math.pi * (hour - 15.0) / 24.0)

        day_num = dt.timetuple().tm_yday + hour / 24.0
        synoptic = self.synoptic_amp_c * math.sin(
            2.0 * math.pi * day_num / self.synoptic_period_days + self.phase_offset_rad
        )

        lapse = 0.0
        if elevation_m is not None:
            lapse = -self.lapse_rate_c_per_km * ((elevation_m - self.reference_elevation_m) / 1000.0)

        return round(self.mean_c + diurnal + synoptic + lapse, 2)


SEASON_PRESETS: dict[str, dict[str, float]] = {
    "detroit_spring": {"mean_c": 12.0, "diurnal_half_amp_c": 5.5, "synoptic_amp_c": 3.0},
    "detroit_summer": {"mean_c": 25.0, "diurnal_half_amp_c": 5.5, "synoptic_amp_c": 2.5},
    "detroit_heatwave": {"mean_c": 34.0, "diurnal_half_amp_c": 4.5, "synoptic_amp_c": 2.0},
    "detroit_fall": {"mean_c": 11.0, "diurnal_half_amp_c": 5.0, "synoptic_amp_c": 3.0},
    "detroit_winter": {"mean_c": -4.0, "diurnal_half_amp_c": 3.5, "synoptic_amp_c": 4.0},
    "detroit_extreme_cold": {"mean_c": -14.0, "diurnal_half_amp_c": 3.5, "synoptic_amp_c": 3.0},
}


def get_temperature_model(
    season: str = "detroit_spring",
    reference_elevation_m: float = 195.0,
    seed: int = 0,
) -> DiurnalTemperatureModel:
    if season not in SEASON_PRESETS:
        raise KeyError(f"Unknown season preset {season!r}. Available: {sorted(SEASON_PRESETS)}")
    p = SEASON_PRESETS[season]
    rng = np.random.default_rng(seed)
    return DiurnalTemperatureModel(
        name=season,
        mean_c=p["mean_c"],
        diurnal_half_amp_c=p["diurnal_half_amp_c"],
        reference_elevation_m=reference_elevation_m,
        synoptic_amp_c=p["synoptic_amp_c"],
        phase_offset_rad=float(rng.uniform(0.0, 2.0 * math.pi)),
    )
