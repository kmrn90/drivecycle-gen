"""Chronological multi-day commute, errand, soak/charging, and road-trip scheduler."""

from __future__ import annotations

import math
import multiprocessing
import os
import pickle
import sys
import tempfile
import traceback
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, as_completed, wait
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Callable, Literal

import numpy as np

from drivecycle_gen.charging import (
    AC_EFFICIENCY,
    AC_MAX_KW,
    DC_EFFICIENCY,
    charge_seconds,
    dc_session,
    session_profile,
)
from drivecycle_gen.kinematics import (
    SAMPLED_STYLE_NAMES,
    get_driving_style,
    sample_driver_style,
    with_speed_settings,
    synthesize_drive_cycle,
)
from drivecycle_gen.models import (
    DriveCycle,
    DrivingStyle,
    GeoPoint,
    RegionSpec,
    Route,
    ScheduleManifest,
    SoakEventRecord,
    StationRecord,
    StopMode,
    TrafficProfile,
    TrailerType,
    TripEventRecord,
    VehicleSpec,
    WaypointStop,
    WeatherCondition,
)
from drivecycle_gen.personas import (
    DEFAULT_PLUG_IN_MIX,
    FLEET_ARCHETYPES,
    PERSONAS,
    PersonaSpec,
    build_archetype_persona,
    get_persona,
    sample_weighted_key,
)
from drivecycle_gen.progress import SimulationCancelled, activate_progress, check_active_cancelled, get_active_progress
from drivecycle_gen.corridor import CorridorStations, RouteStation
from drivecycle_gen.routing import CachedRouteProvider, RouteProvider, fetch_osrm_table
from drivecycle_gen.station_lists import list_dates
from drivecycle_gen.stations import StationFinder, StationKind
from drivecycle_gen.vehicle import (
    PACK_SOAK_TAU_MIN,
    M_TO_MI,
    build_vehicle_spec,
    cold_pack_discharge_eff_factor,
    cold_regen_power_scale,
    estimate_cycle_energy,
    hvac_aux_power_kw,
    pack_cooling_per_s,
    propulsion_efficiency_vs_speed,
    soak_battery_pack_temp_c,
)
from drivecycle_gen.weather import TemperatureModel, get_corridor_temperature_model, get_temperature_model


@dataclass
class GeneratedSchedule:
    """In-memory multi-day schedule pairing the manifest with generated DriveCycle objects."""

    manifest: ScheduleManifest
    cycles: dict[str, DriveCycle]


@dataclass
class GeneratedFleet:
    """Multi-driver fleet dataset pairing a master manifest with per-driver schedules."""

    fleet_manifest: dict[str, object]
    schedules: dict[str, GeneratedSchedule]


def _planned_day_legs(
    day_index: int,
    day_start: datetime,
    persona: PersonaSpec,
    rng: np.random.Generator,
) -> tuple[list[tuple[datetime, str, str, str]], dict[str, object]]:
    """Plan chronological (depart_time, origin_id, dest_id, purpose) legs for one day."""
    in_shift = (
        persona.shift_start_day is not None
        and persona.shift_end_day is not None
        and persona.shift_start_day <= day_index < persona.shift_end_day
    )
    active_style = (persona.shift_driving_style if in_shift and persona.shift_driving_style else persona.driving_style)
    active_work = (persona.shift_work_id if in_shift and persona.shift_work_id else persona.work_id)
    home_plug_prob = (
        persona.shift_home_plug_prob
        if in_shift and persona.shift_home_plug_prob is not None
        else persona.home_plug_prob
    )
    work_plug_prob = (
        persona.shift_work_plug_prob
        if in_shift and persona.shift_work_plug_prob is not None
        else persona.work_plug_prob
    )

    weekday = day_start.weekday()  # 0=Mon .. 6=Sun
    legs: list[tuple[datetime, str, str, str]] = []

    if weekday < 5:
        if rng.random() < persona.weekday_commute_prob:
            # Weekday commute
            dep_jitter = float(rng.normal(0.0, persona.depart_jitter_min))
            ret_jitter = float(rng.normal(0.0, persona.depart_jitter_min))
            dep_dt = day_start + timedelta(hours=persona.weekday_depart_hour, minutes=dep_jitter)
            ret_dt = day_start + timedelta(hours=persona.weekday_return_hour, minutes=ret_jitter)

            legs.append((dep_dt, persona.home_id, active_work, "commute_to_work"))

            if persona.errand_ids and rng.random() < persona.weekday_errand_prob:
                errand_id = str(rng.choice(persona.errand_ids))
                if errand_id != active_work and errand_id != persona.home_id:
                    legs.append((ret_dt, active_work, errand_id, "post_work_errand"))
                    errand_dwell_min = float(rng.uniform(25.0, 60.0))
                    legs.append((ret_dt + timedelta(minutes=35.0 + errand_dwell_min), errand_id, persona.home_id, "errand_to_home"))
                else:
                    legs.append((ret_dt, active_work, persona.home_id, "commute_to_home"))
            else:
                legs.append((ret_dt, active_work, persona.home_id, "commute_to_home"))
        elif persona.errand_ids and rng.random() < max(persona.weekday_errand_prob, 0.55):
            # Remote / non-commute weekday local store errands
            errand_1 = str(rng.choice(persona.errand_ids))
            t1 = day_start + timedelta(hours=float(rng.uniform(10.0, 15.5)))
            legs.append((t1, persona.home_id, errand_1, "weekday_local_errand"))
            t2 = t1 + timedelta(minutes=float(rng.uniform(40.0, 85.0)))
            if len(persona.errand_ids) > 1 and rng.random() < 0.35:
                cands = [e for e in persona.errand_ids if e != errand_1]
                errand_2 = str(rng.choice(cands))
                legs.append((t2, errand_1, errand_2, "weekday_errand_hop"))
                t3 = t2 + timedelta(minutes=float(rng.uniform(35.0, 75.0)))
                legs.append((t3, errand_2, persona.home_id, "weekday_errand_home"))
            else:
                legs.append((t2, errand_1, persona.home_id, "weekday_errand_home"))

    elif persona.weekend_road_trip_day is not None and weekday == persona.weekend_road_trip_day and persona.road_trip_legs:
        # Multi-leg weekend highway excursion
        t_cur = day_start + timedelta(hours=9.0, minutes=float(rng.normal(0.0, 20.0)))
        prev = persona.home_id
        for idx, wp in enumerate(persona.road_trip_legs):
            if wp == prev:
                continue
            legs.append((t_cur, prev, wp, f"road_trip_leg_{idx + 1}"))
            prev = wp
            t_cur = t_cur + timedelta(minutes=float(rng.uniform(75.0, 120.0)))
        legs.append((t_cur, prev, persona.home_id, "road_trip_return"))

    else:
        # Regular weekend errands
        if persona.errand_ids and rng.random() < persona.weekend_errand_prob:
            errand_1 = str(rng.choice(persona.errand_ids))
            t1 = day_start + timedelta(hours=float(rng.uniform(10.0, 14.5)))
            legs.append((t1, persona.home_id, errand_1, "weekend_errand_out"))
            t2 = t1 + timedelta(minutes=float(rng.uniform(55.0, 110.0)))
            if len(persona.errand_ids) > 1 and rng.random() < 0.45:
                candidates = [e for e in persona.errand_ids if e != errand_1]
                errand_2 = str(rng.choice(candidates))
                legs.append((t2, errand_1, errand_2, "weekend_errand_hop"))
                t3 = t2 + timedelta(minutes=float(rng.uniform(45.0, 90.0)))
                legs.append((t3, errand_2, persona.home_id, "weekend_errand_home"))
            else:
                legs.append((t2, errand_1, persona.home_id, "weekend_errand_home"))

    day_ctx = {
        "in_shift": in_shift,
        "driving_style": active_style,
        "home_plug_prob": home_plug_prob,
        "work_plug_prob": work_plug_prob,
    }
    return legs, day_ctx


def _combined_energy_pct(vehicle: VehicleSpec, ev_frac: float, fuel_frac: float) -> float:
    if vehicle.vehicle_type == "bev":
        return float(np.clip(ev_frac, 0.0, 1.0) * 100.0)
    if vehicle.vehicle_type == "phev":
        return float(0.5 * (np.clip(ev_frac, 0.0, 1.0) + np.clip(fuel_frac, 0.0, 1.0)) * 100.0)
    return float(np.clip(fuel_frac, 0.0, 1.0) * 100.0)


def _nominal_remaining_range_mi(vehicle: VehicleSpec, ev_frac: float, fuel_frac: float) -> float:
    return max(0.0, ev_frac * vehicle.ev_range_mi) + max(0.0, fuel_frac * vehicle.fuel_range_mi)


def _apply_charge_soak(
    vehicle: VehicleSpec,
    cur_ev_frac: float,
    cur_fuel_frac: float,
    soak_dur_s: float,
    plugged: bool,
    charger_kw: float,
    target_soc: float = 1.0,
    pack_temp_c: float | None = None,
    ambient_c: float | None = None,
) -> tuple[float, dict[str, Any]]:
    """Compute post-soak EV fraction and exact charging telemetry for stitched exports.

    AC charging runs at a steady rate. A fast charge follows the car's charging curve from the battery
    temperature it is plugged in with (`charging.dc_session`; warm when not given), and its statistics carry
    that curve as `charge_profile`.
    """
    start_en = _combined_energy_pct(vehicle, cur_ev_frac, cur_fuel_frac)
    start_rng = _nominal_remaining_range_mi(vehicle, cur_ev_frac, cur_fuel_frac)
    if not plugged or charger_kw <= 0.0 or vehicle.usable_ev_kwh <= 0.0 or cur_ev_frac >= target_soc:
        return cur_ev_frac, {
            "charge_active_s": 0.0,
            "energy_added_kwh": 0.0,
            "energy_pct_start": round(start_en, 2),
            "energy_pct_end": round(start_en, 2),
            "range_mi_start": round(start_rng, 1),
            "range_mi_end": round(start_rng, 1),
        }

    if vehicle.vehicle_type == "phev":
        charger_kw = min(charger_kw, _PHEV_MAX_CHARGE_KW)
    dc_stats: dict[str, Any] = {}
    if charger_kw > AC_MAX_KW:
        session = dc_session(vehicle, cur_ev_frac, charger_kw, target_soc, pack_temp_c, ambient_c)
        active_s = min(soak_dur_s, session.time_s[-1])
        new_ev_frac = float(np.clip(session.frac_at(active_s), 0.0, 1.0))
        delivered_kwh = (new_ev_frac - cur_ev_frac) * vehicle.usable_ev_kwh
        if active_s > 1.0:
            t_pts, kw_pts, frac_pts = session_profile(session, active_s)
            dc_stats = {
                "charge_avg_kw": round(delivered_kwh / DC_EFFICIENCY / (active_s / 3600.0), 1),
                "charge_peak_kw": round(max(kw_pts), 1),
                "charge_profile": {
                    "time_s": [round(t, 1) for t in t_pts],
                    "power_kw": [round(kw, 2) for kw in kw_pts],
                    "battery_pct": [round(100.0 * f, 2) for f in frac_pts],
                },
            }
    else:
        needed_kwh = max(0.0, (target_soc - cur_ev_frac) * vehicle.usable_ev_kwh)
        delivered_kwh = min(needed_kwh, charger_kw * AC_EFFICIENCY * (soak_dur_s / 3600.0))
        active_s = min(soak_dur_s, (delivered_kwh / max(charger_kw * AC_EFFICIENCY, 0.1)) * 3600.0)
        new_ev_frac = float(np.clip(cur_ev_frac + delivered_kwh / vehicle.usable_ev_kwh, 0.0, 1.0))
    end_en = _combined_energy_pct(vehicle, new_ev_frac, cur_fuel_frac)
    end_rng = _nominal_remaining_range_mi(vehicle, new_ev_frac, cur_fuel_frac)
    return new_ev_frac, {
        "charge_active_s": round(active_s, 1),
        "energy_added_kwh": round(delivered_kwh, 2),
        "energy_pct_start": round(start_en, 2),
        "energy_pct_end": round(end_en, 2),
        "range_mi_start": round(start_rng, 1),
        "range_mi_end": round(end_rng, 1),
        **dc_stats,
    }


def _routine_charge_target(vehicle: VehicleSpec, charger_kw: float) -> float:
    """State of charge at which an everyday charging session ends.

    On AC (home, workplace) that is the vehicle's daily charge limit, `daily_charge_target_frac`; the
    field used to be ignored and every session ran to 100%. A DC fast session ends at 85%.
    """
    if charger_kw > AC_MAX_KW:
        return 0.85
    return float(np.clip(vehicle.daily_charge_target_frac, 0.2, 1.0))


_CADENCE_DAYS = {"every_day": 1, "every_other_day": 2, "every_3_days": 3}


_SOAK_PROFILE_STEP_S = 1800.0


def _soak_ambient(
    temp_model: TemperatureModel,
    start: datetime,
    dur_s: float,
    elevation_m: float,
    lat: float,
    lon: float,
    vehicle_type: str,
) -> tuple[float, float, float, dict[str, object]]:
    """Ambient temperature through a parked soak.

    Returns the start and end temperatures, the ambient the pack effectively soaked in, and (for soaks
    over an hour) a half-hourly profile for the manifest, so a stitched cycle shows the day/night swing
    instead of a straight line between the two ends.

    The effective ambient weights recent hours by the pack's thermal time constant: for a pack relaxing
    toward a changing ambient it gives exactly the end temperature a step-by-step integration would,
    where the plain mean of the two ends does not (a weekend soak ending at dawn is colder than its mean).
    """
    end = start + timedelta(seconds=dur_s)
    amb_start = temp_model.temperature_at(start, elevation_m=elevation_m, lat=lat, lon=lon)
    amb_end = temp_model.temperature_at(end, elevation_m=elevation_m, lat=lat, lon=lon)
    if dur_s <= 2.0 * _SOAK_PROFILE_STEP_S:
        return amb_start, amb_end, 0.5 * (amb_start + amb_end), {}
    n = int(math.ceil(dur_s / _SOAK_PROFILE_STEP_S))
    rel_s = np.linspace(0.0, dur_s, n + 1)
    temps = np.array(
        [amb_start]
        + [
            temp_model.temperature_at(start + timedelta(seconds=float(t)), elevation_m=elevation_m, lat=lat, lon=lon)
            for t in rel_s[1:-1]
        ]
        + [amb_end],
        dtype=float,
    )
    tau_s = 60.0 * PACK_SOAK_TAU_MIN.get(vehicle_type, 240.0)
    weights = np.exp(-(dur_s - rel_s) / tau_s)
    seg = np.diff(rel_s)
    w_area = float(np.sum(0.5 * (weights[1:] + weights[:-1]) * seg))
    tw = temps * weights
    amb_eff = float(np.sum(0.5 * (tw[1:] + tw[:-1]) * seg) / w_area) if w_area > 0.0 else float(amb_end)
    profile: dict[str, object] = {
        "ambient_profile_step_s": round(dur_s / n, 3),
        "ambient_profile_c": [round(float(t), 2) for t in temps],
    }
    return amb_start, amb_end, amb_eff, profile


# How many times a trip is drawn again when its speed trace fails the self-check
_CYCLE_ATTEMPTS = 3


def _synthesize_checked_cycle(what: str, *, trip_id: str, **kwargs: Any) -> DriveCycle:
    """`synthesize_drive_cycle`, drawing the trip again if the result fails `DriveCycle.validate()`.

    The traffic and speed noise are random, so one unlucky draw in hundreds of trips used to throw away the
    whole fleet. Every attempt continues the same random stream, so a seed still gives the same result.
    """
    violations: list[str] = []
    for _ in range(_CYCLE_ATTEMPTS):
        cycle = synthesize_drive_cycle(trip_id=trip_id, **kwargs)
        violations = cycle.validate()
        if not violations:
            return cycle
    raise RuntimeError(f"Generated {what} {trip_id} failed validation {_CYCLE_ATTEMPTS} times: {violations}")


class _FleetDriverFailed(Exception):
    """Carries one driver's own simulation error out of the worker pool loop.

    Workers hand their error back as a value (see `_fleet_worker_exec`). An exception re-raised by the
    pool cannot be used for this: a task that could not be pickled, or a broken pool, is tagged with
    the same remote traceback as an error raised inside a worker.
    """

    def __init__(self, driver_id: str, error: BaseException, worker_traceback: str) -> None:
        super().__init__(f"{driver_id}: {error}")
        self.driver_id = driver_id
        self.error = error
        self.worker_traceback = worker_traceback


def _stop_fleet_workers(pool: ProcessPoolExecutor) -> None:
    """Stop worker processes now instead of letting each finish the driver it is simulating."""
    terminate = getattr(pool, "terminate_workers", None)  # Python 3.14+
    if callable(terminate):
        try:
            terminate()
            return
        except Exception:
            pass
    for proc in list((getattr(pool, "_processes", None) or {}).values()):
        try:
            proc.terminate()
        except Exception:
            pass


def _driver_vehicle_from_template(template: VehicleSpec, sampled: VehicleSpec) -> VehicleSpec:
    """A fleet driver's copy of a user-supplied vehicle.

    `sampled` carries the driver-to-driver spread around the segment. Anything in `template` that differs
    from what `build_vehicle_spec` would have produced for the same segment, type and ranges was set by
    the user, so it is kept: scaled by the driver's spread for mass, road load and capacity, copied for
    the rest. A template that came straight from `build_vehicle_spec` leaves `sampled` unchanged.
    """
    reference = build_vehicle_spec(
        segment=template.segment,
        vehicle_type=template.vehicle_type,
        ev_range_mi=template.ev_range_mi if template.ev_range_mi > 0.0 else None,
        fuel_range_mi=template.fuel_range_mi if template.fuel_range_mi > 0.0 else None,
        plug_in_cadence=template.plug_in_cadence,
        home_charger_kw=template.home_charger_kw,
        regen_efficiency=template.regen_efficiency,
    )
    updates: dict[str, object] = {}
    for name in ("etw_lbs", "road_load_a_lbf", "road_load_c_lbf_per_mph2", "usable_ev_kwh", "usable_fuel_gal"):
        ref, val, drv = float(getattr(reference, name)), float(getattr(template, name)), float(getattr(sampled, name))
        if ref > 0.0 and abs(val - ref) > 1e-4 * abs(ref):
            updates[name] = round(val * drv / ref, 5)
    b_delta = float(template.road_load_b_lbf_per_mph) - float(reference.road_load_b_lbf_per_mph)
    if abs(b_delta) > 1e-6:
        updates["road_load_b_lbf_per_mph"] = round(float(sampled.road_load_b_lbf_per_mph) + b_delta, 5)
    for name in (
        "regen_power_cap_kw",
        "regen_rolling_60s_kwh_cap",
        "regen_soc_cutoff",
        "daily_charge_target_frac",
        "long_trip_ev_buffer_min_mi",
        "long_trip_ev_buffer_max_mi",
        "long_trip_fuel_min_mi",
        "long_trip_fuel_max_mi",
    ):
        if getattr(template, name) != getattr(reference, name):
            updates[name] = getattr(template, name)
    if not updates:
        return sampled
    if "etw_lbs" in updates:
        updates["etw_lbs"] = float(np.clip(float(updates["etw_lbs"]), 1600.0, 12000.0))
    return VehicleSpec(**{**sampled.model_dump(), **updates})


def _home_charger_kw(persona: PersonaSpec, vehicle: VehicleSpec) -> float:
    """Home charging power for this driver in kW, 0.0 when there is nowhere to plug in at home.

    `home_charger_kw=0` on the persona (the household has no charger) or on the vehicle (it is given
    none) both mean no home charging. Otherwise the vehicle's own charger rating applies.
    """
    if persona.home_charger_kw <= 0.0 or vehicle.home_charger_kw <= 0.0:
        return 0.0
    return vehicle.home_charger_kw


def _work_charger_kw(persona: PersonaSpec, anchor_charger_kw: float) -> float:
    """Workplace charging power in kW: the workplace's own chargers, unless the persona has no access to them."""
    if persona.work_charger_kw <= 0.0:
        return 0.0
    return anchor_charger_kw if anchor_charger_kw > 0.0 else 0.0


def _decide_cadence_charging(
    loc_id: str,
    soak_start: datetime,
    soak_dur_s: float,
    persona: PersonaSpec,
    vehicle: VehicleSpec,
    cur_ev_frac: float,
    last_cadence_plug_date: datetime,
    anchor_charger_kw: float,
    trip_num: int,
    habit_skip_home: bool = False,
    habit_skip_work: bool = False,
) -> tuple[bool, float, str]:
    """Cadence- and range-driven plug-in decision for BEV/PHEV vehicles.

    `habit_skip_home` / `habit_skip_work` mark the days of a persona's habit shift on which the driver
    stops plugging in there; only a BEV's low-range safety charge still happens.

    The cadence (`every_day`, `every_other_day`, `every_3_days`) is the driver's habit of plugging in at
    their regular charger: at home, or at work for a driver with no home charger. It counts days since
    the last plug-in *there* (`last_cadence_plug_date`); charging anywhere else (an opportunistic
    workplace top-up, a DC fast stop) does not reset it.
    """
    if vehicle.vehicle_type not in ("bev", "phev") or vehicle.usable_ev_kwh <= 0.0:
        return False, 0.0, "not_plug_in"
    if soak_dur_s < 1800.0:
        return False, 0.0, "short_stop"
    # Before the very first trip of the schedule, vehicle starts already charged
    if trip_num == 0 and cur_ev_frac >= 0.90:
        return False, 0.0, "already_full"

    ev_rem_mi = cur_ev_frac * vehicle.ev_range_mi
    cadence = vehicle.plug_in_cadence
    home_kw = _home_charger_kw(persona, vehicle)
    # Workplace charging is only possible if the workplace location actually has chargers
    work_kw = _work_charger_kw(persona, anchor_charger_kw)

    # BEV safety floor: only pure EVs trigger low-range safety charging; PHEVs simply run on gasoline
    bev_low_safety = (vehicle.vehicle_type == "bev" and ev_rem_mi < 45.0)

    if loc_id == persona.home_id and home_kw > 0.0 and soak_dur_s >= 3600.0:
        if bev_low_safety and cadence != "never":
            return True, home_kw, "bev_low_range_safety"
        if habit_skip_home:
            return False, 0.0, "habit_shift_unplugged"
        if cadence == "never":
            return False, 0.0, "cadence_never"
        if cadence == "workplace":
            return (True, home_kw, "bev_low_range_safety") if bev_low_safety else (False, 0.0, "workplace_only")
        cadence_days = _CADENCE_DAYS[cadence]
        days_since = (soak_start.date() - last_cadence_plug_date.date()).days
        if days_since >= cadence_days and cur_ev_frac < 0.98:
            return True, home_kw, f"cadence_{cadence}"
        return False, 0.0, f"cadence_skip_{cadence}"

    if loc_id == persona.work_id and soak_dur_s >= 5400.0:
        if work_kw <= 0.0:
            return False, 0.0, "no_workplace_charger"
        if habit_skip_work and not bev_low_safety:
            return False, 0.0, "habit_shift_unplugged"
        if cadence == "workplace" and cur_ev_frac < 0.92:
            return True, work_kw, "cadence_workplace"
        if home_kw <= 0.0 and cadence in _CADENCE_DAYS:
            # No home charger: work is where this driver keeps their plug-in habit
            days_since = (soak_start.date() - last_cadence_plug_date.date()).days
            if days_since >= _CADENCE_DAYS[cadence] and cur_ev_frac < 0.92:
                return True, work_kw, f"cadence_{cadence}_at_work"
        if vehicle.vehicle_type == "phev" and cadence != "never" and cur_ev_frac < 0.75:
            return True, work_kw, "phev_workplace_charger"
        if bev_low_safety:
            return True, work_kw, "bev_low_range_safety"

    # Only pure BEVs ever stop at public DC fast chargers mid-day; PHEVs run on gasoline instead
    if vehicle.vehicle_type == "bev" and bev_low_safety and anchor_charger_kw >= 50.0:
        return True, anchor_charger_kw, "bev_public_safety"

    if loc_id == persona.home_id and home_kw <= 0.0:
        return False, 0.0, "no_home_charger"
    return False, 0.0, "no_plug"


def generate_schedule(
    region: RegionSpec,
    route_provider: RouteProvider,
    persona: PersonaSpec | str = "nightly_commuter",
    days: int = 7,
    start_date: datetime | None = None,
    season: str | None = None,
    weather: str | None = None,
    weather_condition: WeatherCondition | str = "dry",
    temp_model: TemperatureModel | None = None,
    driving_style_override: DrivingStyle | str | None = None,
    style_is_baseline: bool = False,
    max_cruise_over_mph: float | None = None,
    max_passing_boost_mph: float | None = None,
    disruptions: str = "typical",
    grade_load_factor: float = 1.0,
    vehicle: VehicleSpec | None = None,
    snap_stations: bool = True,
    use_overpass: bool = False,
    dt_s: float = 0.05,
    grade_unit: Literal["percent", "fraction"] = "percent",
    seed: int = 83,
    cache_dir: str = "cache",
) -> GeneratedSchedule:
    """Generate a deterministic multi-day chronological schedule of trips and charging/refueling soaks.

    The schedule covers whole calendar days: it starts at 00:00 on the day of `start_date` (any time of
    day in it is dropped, because persona clocks are hours since midnight) and ends `days` later. No
    trip starts after that end, though one under way may finish past it.

    `driving_style_override` normally fixes the style for every day. With `style_is_baseline` it is the
    driver's usual style instead, and a persona's habit shift still moves them to the more aggressive
    shift style on its shift days (this is how fleets, which sample a style per driver, use it).

    `max_cruise_over_mph` and `max_passing_boost_mph` are upper limits on the driver's speeds on every day,
    shift days included (see `with_speed_settings`).

    `disruptions`: "typical" for crashes, breakdowns and roadworks on expressways at typical rates, or "none".
    """
    if isinstance(persona, str):
        persona = get_persona(persona)
    needed_anchors = [persona.home_id, persona.work_id, *persona.errand_ids, *persona.road_trip_legs]
    if persona.shift_work_id:
        needed_anchors.append(persona.shift_work_id)
    missing_anchors = [aid for aid in needed_anchors if aid not in region.anchors]
    if missing_anchors:
        compatible = _compatible_personas_for_region(region)
        raise ValueError(
            f"Persona {persona.name!r} is incompatible with region {region.name!r}: "
            f"missing anchor(s) {', '.join(missing_anchors)}. "
            f"Compatible personas for {region.name!r}: {', '.join(compatible) or 'none'}."
        )
    if start_date is None:
        # Start on a Monday at 00:00 so Day 0..4 are Mon-Fri and Day 5..6 are Sat-Sun
        start_date = datetime(2026, 4, 6, 0, 0, 0)
    start_date = start_date.replace(hour=0, minute=0, second=0, microsecond=0)
    schedule_end = start_date + timedelta(days=days)

    def _day_of(t: datetime) -> int:
        """Calendar day of the schedule an event starts on (0-based)."""
        return max(0, (t.date() - start_date.date()).days)

    requested_weather = weather or season or getattr(temp_model, "name", "climatology")
    if temp_model is None:
        weather_mode = weather or season or "climatology"
        center_lat = 0.5 * (region.south + region.north)
        center_lon = 0.5 * (region.west + region.east)
        temp_model = get_temperature_model(
            mode=weather_mode,
            reference_elevation_m=region.reference_elevation_m,
            seed=seed,
            lat=center_lat,
            lon=center_lon,
            cache_dir=cache_dir,
        )
    temp_model.prefetch_window(start_date, start_date + timedelta(days=days + 1))

    rng = np.random.default_rng(seed)
    station_finder = StationFinder(cache_dir=cache_dir, use_overpass=use_overpass) if snap_stations else None
    corridor = CorridorStations(cache_dir=cache_dir) if (snap_stations and use_overpass) else None

    explicit_vehicle = vehicle is not None
    if vehicle is None:
        non_plug = persona.home_plug_prob < 0.05 and persona.work_plug_prob < 0.05
        vspec = build_vehicle_spec(
            segment="midsize_suv",
            vehicle_type="ice" if non_plug else "phev",
            plug_in_cadence="never" if non_plug else "every_day",
            home_charger_kw=persona.home_charger_kw if persona.home_charger_kw > 0.0 else 7.2,
        )
    else:
        vspec = vehicle

    resolved_override: DrivingStyle | None = None
    if isinstance(driving_style_override, DrivingStyle):
        resolved_override = driving_style_override
    elif isinstance(driving_style_override, str):
        resolved_override = (
            sample_driver_style(rng) if driving_style_override in SAMPLED_STYLE_NAMES else get_driving_style(driving_style_override)
        )

    events: list[TripEventRecord | SoakEventRecord] = []
    cycles: dict[str, DriveCycle] = {}
    stranded_trip_ids: list[str] = []

    cur_time = start_date
    cur_loc_id = persona.home_id
    event_idx = 0
    trip_num = 0

    cur_ev_frac = 0.95 if vspec.usable_ev_kwh > 0.0 else 0.0
    cur_fuel_frac = float(rng.uniform(0.68, 0.98)) if vspec.usable_fuel_gal > 0.0 else 0.0
    cur_pack_temp_c: float | None = None
    last_soak_plugged_in: bool = False
    # The plug-in cadence counts plug-ins at the driver's regular charger only (see _decide_cadence_charging)
    last_cadence_plug_date = start_date - timedelta(days=1)
    cadence_loc_id = persona.home_id if _home_charger_kw(persona, vspec) > 0.0 else persona.work_id
    last_elev_m = float(region.reference_elevation_m)

    # Fuel stop interval: 200-300 miles (stochastic) for ICE / Hybrid / PHEV fuel usage
    fuel_miles_since_refuel = float(rng.uniform(0.0, 110.0)) if vspec.vehicle_type in ("ice", "hybrid") else 0.0
    next_refuel_mi = float(rng.uniform(vspec.long_trip_fuel_min_mi, vspec.long_trip_fuel_max_mi))
    next_bev_dc_buffer_mi = float(rng.uniform(vspec.long_trip_ev_buffer_min_mi, vspec.long_trip_ev_buffer_max_mi))

    def _public_dc_charge(
        lat: float,
        lon: float,
        station: StationRecord | None,
        charger_kw: float,
        target_soc: float,
        max_dwell_s: float,
        details: dict[str, object],
    ) -> None:
        """Charge at a public fast charger now, and record the stop."""
        nonlocal cur_ev_frac, cur_pack_temp_c, last_soak_plugged_in, cur_time, event_idx
        amb_s = temp_model.temperature_at(cur_time, elevation_m=last_elev_m, lat=lat, lon=lon)
        pack_before = cur_pack_temp_c if cur_pack_temp_c is not None else amb_s
        charge_s = charge_seconds(vspec, cur_ev_frac, charger_kw, target_soc, pack_before, amb_s)
        dwell_s = float(np.clip(charge_s + _PLUG_IN_AND_PAY_S, 600.0, max_dwell_s))
        soak_end = cur_time + timedelta(seconds=dwell_s)
        cur_ev_frac, stats = _apply_charge_soak(
            vehicle=vspec,
            cur_ev_frac=cur_ev_frac,
            cur_fuel_frac=cur_fuel_frac,
            soak_dur_s=dwell_s,
            plugged=True,
            charger_kw=charger_kw,
            target_soc=target_soc,
            pack_temp_c=pack_before,
            ambient_c=amb_s,
        )
        gt: dict[str, object] = {**details, "elevation_m": round(last_elev_m, 1), **stats}
        if station is not None:
            gt.update(
                {
                    "station_id": station.id,
                    "station_name": station.name,
                    "station_brand": station.brand,
                    "station_type": station.station_type,
                    "station_lat": station.lat,
                    "station_lon": station.lon,
                    "station_source": station.source,
                    "station_detour_km": station.detour_km,
                }
            )
        amb_e = temp_model.temperature_at(soak_end, elevation_m=last_elev_m, lat=lat, lon=lon)
        cur_pack_temp_c = soak_battery_pack_temp_c(
            pack_before,
            0.5 * (amb_s + amb_e),
            soak_min=dwell_s / 60.0,
            vehicle_type=vspec.vehicle_type,
            plugged_in=True,
            charger_kw=charger_kw,
        )
        last_soak_plugged_in = True
        gt["pack_temp_start_c"] = round(float(pack_before), 1)
        gt["pack_temp_end_c"] = round(float(cur_pack_temp_c), 1)
        events.append(
            SoakEventRecord(
                event_index=event_idx,
                day_index=_day_of(cur_time),
                start_time=cur_time,
                end_time=soak_end,
                duration_s=round(dwell_s, 1),
                stop_type="charge",
                plugged_in=True,
                charger_kw=charger_kw,
                refueled=False,
                ambient_temp_start_c=amb_s,
                ambient_temp_end_c=amb_e,
                ground_truth=gt,
            )
        )
        event_idx += 1
        cur_time = soak_end

    prog = get_active_progress()
    for day_idx in range(days):
        day_start = start_date + timedelta(days=day_idx)
        legs, day_ctx = _planned_day_legs(day_idx, day_start, persona, rng)
        style_obj = resolved_override or get_driving_style(str(day_ctx["driving_style"]))
        if resolved_override is not None and style_is_baseline and day_ctx["in_shift"] and persona.shift_driving_style:
            shifted_style = get_driving_style(persona.shift_driving_style)
            if shifted_style.aggressiveness_z > resolved_override.aggressiveness_z:
                style_obj = shifted_style
        style_obj = with_speed_settings(style_obj, max_cruise_over_mph, max_passing_boost_mph, as_cap=True)
        home_plug_prob = float(day_ctx["home_plug_prob"])
        work_plug_prob = float(day_ctx["work_plug_prob"])
        # Habit shift: places where this persona plugs in normally but not on these days
        habit_skip_home = bool(day_ctx["in_shift"]) and home_plug_prob < 0.05 <= persona.home_plug_prob
        habit_skip_work = bool(day_ctx["in_shift"]) and work_plug_prob < 0.05 <= persona.work_plug_prob

        for leg_i, (planned_depart, orig_id, dest_id, purpose) in enumerate(legs):
            # Ensure chronological monotonicity if a previous trip ran long
            depart_time = max(planned_depart, cur_time + timedelta(minutes=10))
            if depart_time >= schedule_end:
                break  # the schedule is over before this trip would start
            if orig_id != cur_loc_id:
                orig_id = cur_loc_id

            # Insert soak event between cur_time and depart_time
            soak_dur_s = (depart_time - cur_time).total_seconds()
            if soak_dur_s > 60.0:
                loc = region.anchors[cur_loc_id]
                if explicit_vehicle:
                    plugged, charger_kw, plug_reason = _decide_cadence_charging(
                        loc_id=cur_loc_id,
                        soak_start=cur_time,
                        soak_dur_s=soak_dur_s,
                        persona=persona,
                        vehicle=vspec,
                        cur_ev_frac=cur_ev_frac,
                        last_cadence_plug_date=last_cadence_plug_date,
                        anchor_charger_kw=loc.charger_kw,
                        trip_num=trip_num,
                        habit_skip_home=habit_skip_home,
                        habit_skip_work=habit_skip_work,
                    )
                else:
                    plugged, charger_kw = _decide_charging(
                        loc_id=cur_loc_id,
                        soak_dur_s=soak_dur_s,
                        persona=persona,
                        home_plug_prob=home_plug_prob,
                        work_plug_prob=work_plug_prob,
                        anchor_charger_kw=loc.charger_kw,
                        rng=rng,
                        vehicle_type=vspec.vehicle_type,
                    )
                    plug_reason = "persona_prob" if plugged else "persona_skip"

                target_soc = _routine_charge_target(vspec, charger_kw)
                cur_ev_frac, chg_stats = _apply_charge_soak(
                    vehicle=vspec,
                    cur_ev_frac=cur_ev_frac,
                    cur_fuel_frac=cur_fuel_frac,
                    soak_dur_s=soak_dur_s,
                    plugged=plugged,
                    charger_kw=charger_kw,
                    target_soc=target_soc,
                    pack_temp_c=cur_pack_temp_c,
                    ambient_c=temp_model.temperature_at(cur_time, elevation_m=last_elev_m, lat=loc.lat, lon=loc.lon),
                )
                if plugged and cur_loc_id == cadence_loc_id:
                    last_cadence_plug_date = cur_time

                amb_start_c, amb_end_c, amb_soak_c, amb_profile = _soak_ambient(
                    temp_model, cur_time, soak_dur_s, last_elev_m, loc.lat, loc.lon, vspec.vehicle_type
                )
                pack_t_before = cur_pack_temp_c if cur_pack_temp_c is not None else amb_start_c
                cur_pack_temp_c = soak_battery_pack_temp_c(
                    pack_t_before,
                    amb_soak_c,
                    soak_min=soak_dur_s / 60.0,
                    vehicle_type=vspec.vehicle_type,
                    plugged_in=plugged,
                    charger_kw=charger_kw,
                )
                last_soak_plugged_in = bool(plugged)

                events.append(
                    SoakEventRecord(
                        event_index=event_idx,
                        day_index=_day_of(cur_time),
                        start_time=cur_time,
                        end_time=depart_time,
                        duration_s=round(soak_dur_s, 1),
                        stop_type="charge" if plugged else "park",
                        plugged_in=plugged,
                        charger_kw=charger_kw,
                        refueled=False,
                        ambient_temp_start_c=amb_start_c,
                        ambient_temp_end_c=amb_end_c,
                        ground_truth={
                            "location_id": cur_loc_id,
                            "location_type": loc.location_type,
                            "in_habit_shift": bool(day_ctx["in_shift"]),
                            "plug_reason": plug_reason,
                            "elevation_m": round(last_elev_m, 1),
                            "pack_temp_start_c": round(float(pack_t_before), 1),
                            "pack_temp_end_c": round(float(cur_pack_temp_c), 1),
                            **chg_stats,
                            **amb_profile,
                        },
                    )
                )
                event_idx += 1

            # Route & synthesize drive cycle. Each trip gets its own slice of the progress bar: left on the
            # shared reporter, the first trip alone would run it to 100%.
            # Usually one part; more when the driver has to charge on the way.
            trip_parts: list[tuple[GeoPoint, GeoPoint, Route | None]] = [
                (region.anchors[orig_id], region.anchors[dest_id], None)
            ]
            en_route_stations: dict[str, StationRecord] = {}
            replans = 0
            part_i = 0
            while part_i < len(trip_parts):
                part_from, part_to, part_route = trip_parts[part_i]
                part_i += 1
                trip_day = _day_of(depart_time)
                trip_num += 1
                trip_id = f"d{trip_day + 1:02d}_t{trip_num:03d}"
                prior_soak_min = max(0.0, (depart_time - cur_time).total_seconds() / 60.0) if trip_num > 1 else 480.0
                trip_rep = (
                    prog.subrange(
                        100.0 * (day_idx + leg_i / len(legs)) / days,
                        100.0 * (day_idx + (leg_i + 1) / len(legs)) / days,
                    )
                    if prog is not None
                    else None
                )
                with activate_progress(trip_rep):
                    route = part_route or route_provider.route(part_from, part_to, region, rng=rng)
                    cycle = _synthesize_checked_cycle(
                        "cycle",
                        route=route,
                        trip_id=trip_id,
                        start_time=depart_time,
                        style=style_obj,
                        traffic=None,
                        temp_model=temp_model,
                        dt_out_s=dt_s,
                        rng=rng,
                        bottlenecks=region.bottlenecks,
                        grade_load_factor=grade_load_factor,
                        weather_condition=weather_condition,
                        vehicle=vspec,
                        init_ev_frac=cur_ev_frac,
                        init_fuel_frac=cur_fuel_frac,
                        prior_soak_min=prior_soak_min,
                        init_pack_temp_c=cur_pack_temp_c,
                        prior_plugged_in=last_soak_plugged_in,
                        disruptions=disruptions,
                    )

                if cycle.metadata.get("stopped_on_empty") and vspec.vehicle_type == "bev" and replans < 4:
                    # Too far for the charge in the battery: the driver charges on the way instead of being stranded
                    extra, extra_stations, extra_m, _, _ = _plan_vehicle_road_trip_stops(
                        leg_points=[part_from, part_to],
                        region=region,
                        route_provider=CachedRouteProvider({(part_from.id, part_to.id): route}),
                        vehicle=vspec,
                        style_obj=style_obj,
                        start_time=depart_time,
                        temp_model=temp_model,
                        grade_load_factor=grade_load_factor,
                        weather_condition=weather_condition,
                        finder=station_finder or StationFinder(cache_dir=cache_dir, use_overpass=False),
                        rng=rng,
                        init_ev_frac=cur_ev_frac,
                        min_route_mi=15.0,
                        init_pack_temp_c=cur_pack_temp_c,
                        prior_plugged_in=last_soak_plugged_in,
                        prior_soak_min=prior_soak_min,
                        corridor=corridor,
                    )
                    if extra:
                        replans += 1
                        extra, extra_stations = _with_unique_stop_ids(extra, extra_stations, f"{trip_id}_dc{replans}")
                        # Cut the route already driven at the stops: fleet workers cannot request new ones
                        parts, extra_stations = _cut_route_at_stops(
                            route, part_from, part_to, [ws.point for ws in extra], extra_m, extra_stations
                        )
                        en_route_stations.update(extra_stations)
                        trip_parts[part_i - 1 : part_i] = parts
                        trip_num -= 1
                        part_i -= 1
                        continue

                end_time = depart_time + timedelta(seconds=cycle.duration_s)
                metrics = cycle.summary_metrics()
                cycles[trip_id] = cycle
                if cycle.metadata.get("stopped_on_empty"):
                    stranded_trip_ids.append(trip_id)

                cur_ev_frac = float(cycle.metadata.get("end_ev_frac", cur_ev_frac))
                cur_fuel_frac = float(cycle.metadata.get("end_fuel_frac", cur_fuel_frac))
                if "pack_temp_end_c" in cycle.metadata:
                    cur_pack_temp_c = float(cycle.metadata["pack_temp_end_c"])
                last_soak_plugged_in = False
                if cycle.elevation_m is not None and len(cycle.elevation_m):
                    last_elev_m = float(cycle.elevation_m[-1])

                events.append(
                    TripEventRecord(
                        event_index=event_idx,
                        day_index=trip_day,
                        trip_id=trip_id,
                        start_time=depart_time,
                        end_time=end_time,
                        duration_s=round(cycle.duration_s, 2),
                        distance_km=metrics["distance_km"],
                        summary_metrics=metrics,
                        ground_truth={
                            "origin_id": part_from.id,
                            "destination_id": part_to.id,
                            "purpose": purpose,
                            "driving_style": style_obj.name,
                            "driving_tier": style_obj.tier,
                            "aggressiveness_z": style_obj.aggressiveness_z,
                            "traffic_profile": cycle.metadata["traffic_profile"],
                            "congestion_mean": cycle.metadata["congestion_mean"],
                            "congestion_max": cycle.metadata["congestion_max"],
                            "disruptions": cycle.metadata["disruptions"],
                            "idm_active_share": cycle.metadata["idm_active_share"],
                            "weather_condition": cycle.metadata["weather_condition"],
                            "road_friction_mu": cycle.metadata["road_friction_mu"],
                            "cold_soak_active": cycle.metadata["cold_soak_active"],
                            "in_habit_shift": bool(day_ctx["in_shift"]),
                            "vehicle_segment": vspec.segment,
                            "vehicle_type": vspec.vehicle_type,
                            "trip_ev_kwh": cycle.metadata.get("trip_ev_kwh", 0.0),
                            "trip_fuel_gal": cycle.metadata.get("trip_fuel_gal", 0.0),
                            "trip_regen_kwh": cycle.metadata.get("trip_regen_kwh", 0.0),
                            "end_range_mi": cycle.metadata.get("end_range_mi", 0.0),
                            **_depletion_ground_truth(cycle),
                        },
                    )
                )
                event_idx += 1
                cur_time = end_time
                if cycle.metadata.get("stopped_on_empty"):
                    break
                if part_i < len(trip_parts):
                    st_dc = en_route_stations.get(part_to.id)
                    part_kw = st_dc.power_kw if (st_dc is not None and st_dc.power_kw >= 50.0) else 150.0
                    _public_dc_charge(
                        lat=part_to.lat,
                        lon=part_to.lon,
                        station=st_dc,
                        charger_kw=part_kw,
                        target_soc=_stop_target_soc(part_kw),
                        max_dwell_s=_USUAL_CHARGE_STAY_S,
                        details={
                            "location_id": part_to.id,
                            "location_name": part_to.name,
                            "location_type": "dc_fast_station",
                            "purpose": "bev_en_route_dc_fast",
                            "lat": part_to.lat,
                            "lon": part_to.lon,
                        },
                    )
                    depart_time = cur_time
            cur_loc_id = dest_id

            # Track fuel miles burned for ICE / Hybrid / PHEV
            trip_fuel_gal = float(cycle.metadata.get("trip_fuel_gal", 0.0))
            if vspec.vehicle_type in ("ice", "hybrid"):
                fuel_miles_since_refuel += metrics["distance_km"] * 1000.0 * M_TO_MI
            elif vspec.vehicle_type == "phev" and trip_fuel_gal > 0.01 and vspec.usable_fuel_gal > 0.0:
                fuel_miles_since_refuel += (trip_fuel_gal / vspec.usable_fuel_gal) * vspec.fuel_range_mi

            # 1) ICE / Hybrid / PHEV refueling stop every 200-300 fuel miles (or low fuel tank floor)
            if vspec.vehicle_type in ("ice", "hybrid", "phev") and (
                fuel_miles_since_refuel >= next_refuel_mi
                or (vspec.fuel_range_mi > 0.0 and cur_fuel_frac * vspec.fuel_range_mi < 40.0)
            ):
                refuel_dur_s = float(rng.uniform(360.0, 600.0))
                refuel_end = cur_time + timedelta(seconds=refuel_dur_s)
                dest_loc = region.anchors[cur_loc_id]
                snapped_st = (
                    station_finder.find_nearest(dest_loc.lat, dest_loc.lon, kind="fuel", max_radius_km=12.0)
                    if station_finder is not None
                    else None
                )
                start_en = _combined_energy_pct(vspec, cur_ev_frac, cur_fuel_frac)
                start_rng = _nominal_remaining_range_mi(vspec, cur_ev_frac, cur_fuel_frac)
                cur_fuel_frac = 1.0
                end_en = _combined_energy_pct(vspec, cur_ev_frac, cur_fuel_frac)
                end_rng = _nominal_remaining_range_mi(vspec, cur_ev_frac, cur_fuel_frac)
                stop_gt: dict[str, object] = {
                    "location_id": cur_loc_id,
                    "location_type": "service_station",
                    "purpose": "refuel_stop",
                    "miles_since_last_refuel": round(fuel_miles_since_refuel, 1),
                    "elevation_m": round(last_elev_m, 1),
                    "energy_pct_start": round(start_en, 2),
                    "energy_pct_end": round(end_en, 2),
                    "range_mi_start": round(start_rng, 1),
                    "range_mi_end": round(end_rng, 1),
                }
                if snapped_st is not None:
                    stop_gt.update(
                        {
                            "station_id": snapped_st.id,
                            "station_name": snapped_st.name,
                            "station_brand": snapped_st.brand,
                            "station_type": snapped_st.station_type,
                            "station_lat": snapped_st.lat,
                            "station_lon": snapped_st.lon,
                            "station_source": snapped_st.source,
                            "station_detour_km": snapped_st.detour_km,
                        }
                    )
                amb_ref_s = temp_model.temperature_at(cur_time, elevation_m=last_elev_m, lat=dest_loc.lat, lon=dest_loc.lon)
                amb_ref_e = temp_model.temperature_at(refuel_end, elevation_m=last_elev_m, lat=dest_loc.lat, lon=dest_loc.lon)
                pack_t_before_rf = cur_pack_temp_c if cur_pack_temp_c is not None else amb_ref_s
                cur_pack_temp_c = soak_battery_pack_temp_c(
                    pack_t_before_rf,
                    0.5 * (amb_ref_s + amb_ref_e),
                    soak_min=refuel_dur_s / 60.0,
                    vehicle_type=vspec.vehicle_type,
                    plugged_in=False,
                    charger_kw=0.0,
                )
                last_soak_plugged_in = False
                stop_gt["pack_temp_start_c"] = round(float(pack_t_before_rf), 1)
                stop_gt["pack_temp_end_c"] = round(float(cur_pack_temp_c), 1)
                events.append(
                    SoakEventRecord(
                        event_index=event_idx,
                        day_index=_day_of(cur_time),
                        start_time=cur_time,
                        end_time=refuel_end,
                        duration_s=round(refuel_dur_s, 1),
                        stop_type="refuel",
                        plugged_in=False,
                        charger_kw=0.0,
                        refueled=True,
                        ambient_temp_start_c=amb_ref_s,
                        ambient_temp_end_c=amb_ref_e,
                        ground_truth=stop_gt,
                    )
                )
                event_idx += 1
                cur_time = refuel_end
                fuel_miles_since_refuel = 0.0
                next_refuel_mi = float(rng.uniform(vspec.long_trip_fuel_min_mi, vspec.long_trip_fuel_max_mi))

            # 2) BEV public DC fast-charge stop if remaining range hits 20-50 mi buffer away from home, or at home
            #    when the driver cannot or does not charge there (no home charger, or cadence 'never'/'workplace')
            elif vspec.vehicle_type == "bev" and (cur_ev_frac * vspec.ev_range_mi) <= next_bev_dc_buffer_mi and (
                cur_loc_id != persona.home_id
                or vspec.plug_in_cadence == "never"
                or _home_charger_kw(persona, vspec) <= 0.0
            ):
                dest_loc = region.anchors[cur_loc_id]
                snapped_dc = (
                    station_finder.find_nearest(dest_loc.lat, dest_loc.lon, kind="ev_dc_fast", max_radius_km=15.0)
                    if station_finder is not None
                    else None
                )
                dc_kw = snapped_dc.power_kw if (snapped_dc is not None and snapped_dc.power_kw >= 50.0) else 150.0
                _public_dc_charge(
                    lat=dest_loc.lat,
                    lon=dest_loc.lon,
                    station=snapped_dc,
                    charger_kw=dc_kw,
                    target_soc=0.80,
                    max_dwell_s=3000.0,
                    details={
                        "location_id": cur_loc_id,
                        "location_type": "dc_fast_station",
                        "purpose": "bev_low_range_dc_fast",
                        "buffer_trigger_mi": round(next_bev_dc_buffer_mi, 1),
                    },
                )
                next_bev_dc_buffer_mi = float(rng.uniform(vspec.long_trip_ev_buffer_min_mi, vspec.long_trip_ev_buffer_max_mi))

    if prog is not None:
        prog.report(100.0)

    # Final overnight soak through the end of the last day
    if schedule_end > cur_time + timedelta(minutes=1):
        soak_dur_s = (schedule_end - cur_time).total_seconds()
        loc = region.anchors[cur_loc_id]
        if explicit_vehicle:
            plugged, charger_kw, plug_reason = _decide_cadence_charging(
                loc_id=cur_loc_id,
                soak_start=cur_time,
                soak_dur_s=soak_dur_s,
                persona=persona,
                vehicle=vspec,
                cur_ev_frac=cur_ev_frac,
                last_cadence_plug_date=last_cadence_plug_date,
                anchor_charger_kw=loc.charger_kw,
                trip_num=trip_num,
            )
        else:
            plugged, charger_kw = _decide_charging(
                loc_id=cur_loc_id,
                soak_dur_s=soak_dur_s,
                persona=persona,
                home_plug_prob=persona.home_plug_prob,
                work_plug_prob=persona.work_plug_prob,
                anchor_charger_kw=loc.charger_kw,
                rng=rng,
                vehicle_type=vspec.vehicle_type,
            )
            plug_reason = "persona_prob" if plugged else "persona_skip"
        cur_ev_frac, chg_stats = _apply_charge_soak(
            vehicle=vspec,
            cur_ev_frac=cur_ev_frac,
            cur_fuel_frac=cur_fuel_frac,
            soak_dur_s=soak_dur_s,
            plugged=plugged,
            charger_kw=charger_kw,
            target_soc=_routine_charge_target(vspec, charger_kw),
            pack_temp_c=cur_pack_temp_c,
            ambient_c=temp_model.temperature_at(cur_time, elevation_m=last_elev_m, lat=loc.lat, lon=loc.lon),
        )
        amb_fin_s, amb_fin_e, amb_fin_soak, amb_fin_profile = _soak_ambient(
            temp_model, cur_time, soak_dur_s, last_elev_m, loc.lat, loc.lon, vspec.vehicle_type
        )
        pack_t_before_fin = cur_pack_temp_c if cur_pack_temp_c is not None else amb_fin_s
        cur_pack_temp_c = soak_battery_pack_temp_c(
            pack_t_before_fin,
            amb_fin_soak,
            soak_min=soak_dur_s / 60.0,
            vehicle_type=vspec.vehicle_type,
            plugged_in=plugged,
            charger_kw=charger_kw,
        )
        events.append(
            SoakEventRecord(
                event_index=event_idx,
                day_index=_day_of(cur_time),
                start_time=cur_time,
                end_time=schedule_end,
                duration_s=round(soak_dur_s, 1),
                stop_type="charge" if plugged else "park",
                plugged_in=plugged,
                charger_kw=charger_kw,
                refueled=False,
                ambient_temp_start_c=amb_fin_s,
                ambient_temp_end_c=amb_fin_e,
                ground_truth={
                    "location_id": cur_loc_id,
                    "location_type": loc.location_type,
                    "in_habit_shift": False,
                    "plug_reason": plug_reason,
                    "elevation_m": round(last_elev_m, 1),
                    "pack_temp_start_c": round(float(pack_t_before_fin), 1),
                    "pack_temp_end_c": round(float(cur_pack_temp_c), 1),
                    **chg_stats,
                    **amb_fin_profile,
                },
            )
        )

    manifest = ScheduleManifest(
        region=region.name,
        seed=seed,
        days=days,
        start_time=start_date,
        dt_s=dt_s,
        grade_unit=grade_unit,
        events=events,
        ground_truth={
            "persona": persona.name,
            "disruptions": disruptions,
            "persona_description": persona.description,
            "stranded_trips": stranded_trip_ids,
            "home_id": persona.home_id,
            "work_id": persona.work_id,
            "weather": temp_model.effective_source,
            "weather_requested": requested_weather,
            "weather_fallback_used": bool(temp_model.used_fallback),
            "elevation_fallback_used": any(c.metadata.get("elevation_substitute") for c in cycles.values()),
            "weather_condition": weather_condition.name if isinstance(weather_condition, WeatherCondition) else weather_condition,
            "driving_style_override": resolved_override.name if resolved_override else None,
            "vehicle": vspec.model_dump(),
        },
    )
    return GeneratedSchedule(manifest=manifest, cycles=cycles)


def _decide_charging(
    loc_id: str,
    soak_dur_s: float,
    persona: PersonaSpec,
    home_plug_prob: float,
    work_plug_prob: float,
    anchor_charger_kw: float,
    rng: np.random.Generator,
    vehicle_type: str = "phev",
) -> tuple[bool, float]:
    """Decide whether a parked soak connects to a charger and at what power (kW)."""
    if vehicle_type not in ("bev", "phev"):
        return False, 0.0
    if soak_dur_s < 1800.0:  # < 30 min quick stops do not plug in by default
        return False, 0.0
    if loc_id == persona.home_id and persona.home_charger_kw > 0.0:
        if rng.random() < home_plug_prob:
            return True, persona.home_charger_kw
        return False, 0.0
    # Workplace charging only when the workplace location actually has chargers the persona can use
    if loc_id == persona.work_id and _work_charger_kw(persona, anchor_charger_kw) > 0.0:
        if rng.random() < work_plug_prob:
            return True, anchor_charger_kw
        return False, 0.0
    # Only pure BEVs auto-charge at public DC fast stations
    if vehicle_type == "bev" and anchor_charger_kw >= 50.0 and soak_dur_s >= 1800.0 and rng.random() < 0.25:
        return True, anchor_charger_kw
    return False, 0.0


def _hotel_refuels(vehicle: VehicleSpec, miles_since_refuel: float, fuel_frac: float) -> bool:
    """Whether a fuel-burning vehicle tops off at an overnight hotel stop (shared by stop planner and executor)."""
    return bool(
        vehicle.vehicle_type in ("ice", "hybrid", "phev")
        and vehicle.usable_fuel_gal > 0.0
        and (miles_since_refuel >= 120.0 or fuel_frac < 0.65)
    )


def _stop_base_charger_kw(stop_spec: WaypointStop, snapped: StationRecord | None, default_kw: float) -> float:
    """Charger power available at a stop: explicit stop power, then snapped station, then waypoint, then default."""
    if stop_spec.charger_kw is not None and stop_spec.charger_kw > 0.0:
        return float(stop_spec.charger_kw)
    if snapped is not None and snapped.power_kw > 0.0:
        return float(snapped.power_kw)
    if stop_spec.point.charger_kw > 0.0:
        return float(stop_spec.point.charger_kw)
    return float(default_kw)


_PLUG_IN_AND_PAY_S = 180.0  # at the charger before and after charging itself
_USUAL_CHARGE_STAY_S = 3600.0
_MAX_CHARGE_STAY_S = 4.0 * 3600.0
_WIDE_SEARCH_KM = 40.0  # how far off the route a driver with no charger beside it looks for one


def _dc_charge_dwell_s(
    vehicle: VehicleSpec,
    ev_frac: float,
    charger_kw: float,
    until_frac: float | None = None,
    pack_temp_c: float | None = None,
    ambient_c: float | None = None,
) -> float:
    """Dwell at a range-driven charge stop: time to reach 85% on the car's charging curve, 10 to 60 minutes.

    `until_frac` is the share of the battery the plan needs on leaving because the next charger is far. Where
    the hour does not give that (a 24 kW charger adds some 19 kWh in it), the driver waits until it is there,
    four hours at most, and never past the level a session ends at (`_stop_target_soc`).
    """

    def seconds_to(level: float) -> float:
        if charger_kw <= AC_MAX_KW:
            return charge_seconds(vehicle, ev_frac, charger_kw, level)
        # The session as `_apply_charge_soak` runs it, up to where it would end
        return dc_session(vehicle, ev_frac, charger_kw, _stop_target_soc(charger_kw), pack_temp_c, ambient_c).seconds_to(level)

    usual_s = float(np.clip(seconds_to(0.85) + _PLUG_IN_AND_PAY_S, 600.0, _USUAL_CHARGE_STAY_S))
    if until_frac is None:
        return usual_s
    wait_s = seconds_to(min(until_frac, _stop_target_soc(charger_kw)))
    return float(np.clip(wait_s + _PLUG_IN_AND_PAY_S, usual_s, _MAX_CHARGE_STAY_S))


def _stop_target_soc(charger_kw: float) -> float:
    """DC fast sessions stop at 85%; slower AC sessions may fill to 100%."""
    return 0.85 if charger_kw >= 50.0 else 1.0


def _route_trace(route: Route) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vertex latitudes, longitudes, and cumulative metres along a routed path."""
    segs = route.segments
    lat = np.array([segs[0].start_lat, *(sg.end_lat for sg in segs)], dtype=float)
    lon = np.array([segs[0].start_lon, *(sg.end_lon for sg in segs)], dtype=float)
    cum = np.concatenate([[0.0], np.cumsum([sg.length_m for sg in segs])])
    return lat, lon, cum


def _ordered_along_route_m(
    trace_lat: np.ndarray,
    trace_lon: np.ndarray,
    trace_cum_m: np.ndarray,
    pts: list[GeoPoint],
) -> list[float]:
    """Distance along the route at which each point (given in visiting order) is passed.

    Searches forward from the previous point and takes the first pass that is about as close as the closest
    one, so out-and-back and looping routes resolve to the pass that matches the visiting order.
    """
    out: list[float] = []
    start = 0
    for p in pts:
        lat_r = np.radians(trace_lat[start:])
        d_lat = lat_r - math.radians(p.lat)
        d_lon = np.radians(trace_lon[start:]) - math.radians(p.lon)
        a_h = np.sin(0.5 * d_lat) ** 2 + np.cos(lat_r) * math.cos(math.radians(p.lat)) * np.sin(0.5 * d_lon) ** 2
        d_m = 2.0 * 6_371_000.0 * np.arcsin(np.minimum(1.0, np.sqrt(a_h)))
        d_min = float(np.min(d_m))
        j = start + int(np.argmax(d_m <= d_min + max(300.0, 0.15 * d_min)))
        out.append(float(trace_cum_m[j]))
        start = j
    return out


_DETOUR_ANCHOR_M = 5_000.0


def _measure_detours(
    cands: list[RouteStation], route_provider: RouteProvider, tr_lat: np.ndarray, tr_lon: np.ndarray, tr_cum: np.ndarray
) -> list[tuple[float, float]]:
    """Extra distance (km) and time (min) of calling at each station, against driving past it.

    Measured by road where the route comes from OSRM. Otherwise estimated from how far off the route it is: a
    station 2 km away beside a freeway can still mean a long way round, but nothing better is known.
    """
    est = [(2.6 * c.offset_km, 2.6 * c.offset_km / 45.0 * 60.0) for c in cands]
    base_url = getattr(route_provider, "base_url", None)
    if route_provider.provider_name != "osrm" or not base_url or not cands:
        return est
    pts: list[tuple[float, float]] = []
    for c in cands:
        before, after = max(0.0, c.pos_m - _DETOUR_ANCHOR_M), min(float(tr_cum[-1]), c.pos_m + _DETOUR_ANCHOR_M)
        for at in (before, after):
            pts.append((float(np.interp(at, tr_cum, tr_lat)), float(np.interp(at, tr_cum, tr_lon))))
        pts.append((c.record.lat, c.record.lon))
    table = fetch_osrm_table(base_url, pts, pts, route_provider.cache_dir.parent)  # type: ignore[attr-defined]
    if table is None:
        return est
    out = []
    for k in range(len(cands)):
        a, b, st = 3 * k, 3 * k + 1, 3 * k + 2
        legs = [(table["distances"][i][j], table["durations"][i][j]) for i, j in ((a, st), (st, b), (a, b))]
        if any(m is None or sec is None for m, sec in legs):
            out.append((math.inf, math.inf))
            continue
        out.append(tuple(max(0.0, legs[0][q] + legs[1][q] - legs[2][q]) / unit for q, unit in ((0, 1000.0), (1, 60.0))))
    return out


_PHEV_MAX_CHARGE_KW = 7.2  # plug-in hybrids charge on Level 2 only


def _overnight_kw(st: StationRecord | None, vehicle: VehicleSpec) -> float:
    """Power of overnight charging: the Level 2 charger's own, up to the 11.5 kW most electric cars take from one."""
    most = _PHEV_MAX_CHARGE_KW if vehicle.vehicle_type == "phev" else 11.5
    return min(most, st.power_kw) if st is not None and st.station_type == "ev_l2" and st.power_kw > 0.0 else 7.2


def _can_charge_at(vehicle: VehicleSpec, st: StationRecord) -> bool:
    """Whether the car's plug, or an adapter it carries, fits this fast charger. Unknown plugs are taken to fit.

    Teslas sold in Europe have a CCS2 socket, so there a Tesla can use every CCS2 charger as well as Tesla's own.
    Another car can use a Tesla site only where it is open to all, which is when its plugs include CCS2.
    """
    usable = {"ccs": {"CCS1", "CCS2"}, "nacs": {"NACS", "Tesla", "CCS2"}}.get(vehicle.dc_plug, {"CCS1", "NACS", "CCS2", "Tesla"})
    return not st.plugs or bool(usable & set(st.plugs))


def _fits_level2(vehicle: VehicleSpec, st: StationRecord) -> bool:
    """Whether the car can use this Level 2 charger. Unknown plugs are taken to fit.

    Every car can use a J1772 plug: a Tesla comes with the adapter for it. In Europe every car has a Type 2 socket.
    Tesla's own Level 2 plug needs an adapter that other cars do not come with, so a plug-in hybrid cannot use it,
    nor an EV said to charge on CCS. A European Tesla wall connector that is not known to serve other cars counts alike.
    """
    tesla_plug = vehicle.vehicle_type == "bev" and vehicle.dc_plug != "ccs"
    return not st.plugs or bool({"J1772", "Type 2"} & set(st.plugs)) or (tesla_plug and bool({"NACS", "Tesla"} & set(st.plugs)))


def _km_to_first_charger(
    pts: list[GeoPoint], region: RegionSpec, route_provider: RouteProvider, vehicle: VehicleSpec, corridor: CorridorStations
) -> float:
    """How far along the way through `pts` the first fast charger the car can use is (km), or that whole way
    if it has none. Looks 400 km ahead at most. 0 when the way cannot be routed."""
    try:
        lat, lon, cum = _route_trace(route_provider.route_through(pts, region))
    except (ValueError, RuntimeError):
        return 0.0
    ahead_m = min(float(cum[-1]), 400_000.0)
    found, _ = corridor.along(lat, lon, cum, "ev_dc_fast", 0.0, ahead_m)
    for c in found:
        if _can_charge_at(vehicle, c.record) and c.record.power_kw >= 24.0:
            return c.pos_m / 1000.0 + 1.3 * c.offset_km
    return ahead_m / 1000.0


def _plan_vehicle_road_trip_stops(
    leg_points: list[GeoPoint],
    region: RegionSpec,
    route_provider: RouteProvider,
    vehicle: VehicleSpec,
    style_obj: DrivingStyle,
    start_time: datetime,
    temp_model: TemperatureModel,
    grade_load_factor: float,
    weather_condition: WeatherCondition | str,
    finder: StationFinder,
    rng: np.random.Generator,
    init_ev_frac: float = 1.0,
    init_miles_since_refuel: float = 0.0,
    daily_drive_s: float = 0.0,
    max_daily_drive_s: float | None = None,
    id_offset: int = 0,
    trailer_weight_lbs: float | None = None,
    trailer_type: TrailerType = "auto",
    init_fuel_frac: float = 1.0,
    hotel_charge: bool = True,
    default_stop_charger_kw: float = 150.0,
    min_route_mi: float = 45.0,
    init_pack_temp_c: float | None = None,
    prior_plugged_in: bool = False,
    prior_soak_min: float = 480.0,
    corridor: CorridorStations | None = None,
    ends_at_bed: bool = False,
    after_end_km: float = 0.0,
) -> tuple[list[WaypointStop], dict[str, StationRecord], list[float], Route, set[str]]:
    """Plan realistic energy-, range-, and daily-driving-hour stops along a corridor leg.

    - BEV: simulates corridor road-load + grade + HVAC energy from `init_ev_frac` and inserts
      snapped DC fast stops when remaining range hits a stochastic 20-50 mile buffer before empty.
      Each planned stop is credited with what the executor will actually deliver there (charger power,
      10-60 minute dwell, 85% DC target, and no overnight charge when `hotel_charge` is off).
    - ICE / Hybrid / PHEV: tracks fuel burned along the corridor from `init_fuel_frac` and inserts snapped
      fuel stops at the driver's habitual 200-300 mile interval or when the tank nears its reserve,
      whichever comes first. Hotels refill the tank only when the executor would.
    - Multi-day cross-country: when `max_daily_drive_s` is set, upgrades stops near the daily
      driving limit (or inserts a standalone hotel stop) into overnight `hotel` soaks.

    With `corridor`, the real stations along the route are looked up first and the driver picks among all those
    in reach, by detour, time spent charging and how early the stop is, and among them one from which the trip
    gets as far as from any other. At a slow charger with the next one far off, the driver stays longer than
    the usual hour (`WaypointStop.charge_until`). With no charger beside the route in reach, one up to 40 km
    off it is used. When the list is complete and even that finds none, no stop is made up: the EV then runs
    out, as it would. Without `corridor`, the station nearest to the point where the energy runs low is used,
    or a made-up one.

    `after_end_km` is how far the car still has to get after this leg before it can charge (the leg ends at a
    stop without charging, such as a park stop in a place with no charger). The plan then keeps enough for
    that, charging at the last chargers of this leg if need be.

    The plan continues from where each stop actually lies on the route (a snapped station or a route node can
    sit some way before or after the point that triggered it), not from the trigger point.

    Returns the stops, their snapped stations, each stop's distance along the routed leg (m), the routed leg
    itself, and the ids of hotel stops where the plan counts on a fill-up.
    """
    base_route = route_provider.route_through(leg_points, region, rng=rng)
    # The forecast drives past where the battery would be empty, and a battery that gives no more power gets no
    # warmer. With one that never runs empty (nor so full that it takes no regen), it stays as warm as it will
    # be in a car that charges on the way.
    is_bev = vehicle.vehicle_type == "bev" and vehicle.usable_ev_kwh > 0.0
    preview_vehicle = vehicle.model_copy(update={"usable_ev_kwh": 1000.0 * vehicle.usable_ev_kwh}) if is_bev else vehicle
    preview_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
    preview = synthesize_drive_cycle(
        route=base_route,
        trip_id="rt_preview",
        start_time=start_time,
        style=style_obj,
        traffic=None,
        temp_model=temp_model,
        dt_out_s=1.0,
        rng=preview_rng,
        bottlenecks=region.bottlenecks,
        grade_load_factor=grade_load_factor,
        trailer_weight_lbs=trailer_weight_lbs,
        trailer_type=trailer_type,
        weather_condition=weather_condition,
        vehicle=preview_vehicle,
        init_ev_frac=0.5 if is_bev else init_ev_frac,
        init_fuel_frac=1.0,
        stop_on_empty=False,
        disruptions="none",  # nobody knows about a crash before leaving
        init_pack_temp_c=init_pack_temp_c,
        prior_plugged_in=prior_plugged_in,
        prior_soak_min=prior_soak_min,
    )
    if preview.lat is None or preview.lon is None or len(preview.time_s) < 10:
        return [], {}, [], base_route, set()

    dt_arr = np.diff(preview.time_s, prepend=preview.time_s[0])
    # Carried on a ferry, the car covers ground without being driven: the crossing counts neither as time at
    # the wheel nor as miles in the per-mile averages. Its energy is already nil in the preview.
    aboard = (preview.on_ferry >= 0.5) if preview.on_ferry is not None else np.zeros(len(dt_arr), dtype=bool)
    day_dt = np.where(aboard, 0.0, dt_arr)
    drive_left_s = float(np.sum(day_dt)) - np.cumsum(day_dt)

    def _bed_is_near(i: int, day_drive_s: float) -> bool:
        """Whether the leg ends where the night is spent anyway (the destination, a hotel the user planned) and
        that is close enough to drive on to, rather than stop for the night a little short of it."""
        return ends_at_bed and max_daily_drive_s is not None and day_drive_s + float(drive_left_s[i]) <= 1.1 * max_daily_drive_s

    dt_arr[0] = dt_arr[1]
    cum_mi = np.cumsum(preview.vel_mps * dt_arr) * M_TO_MI
    total_mi = float(cum_mi[-1])
    road_mi = float(np.sum(np.where(aboard, 0.0, preview.vel_mps) * dt_arr)) * M_TO_MI
    if total_mi < min_route_mi:
        return [], {}, [], base_route, set()

    mid_stops: list[WaypointStop] = []
    stop_route_m: list[float] = []
    hotel_refuel_ids: set[str] = set()
    station_by_wp_id: dict[str, StationRecord] = {}
    used_station_ids: set[str] = set()
    cur_day_drive_s = float(daily_drive_s)

    def _hav_km(la1: float, lo1: float, la2: float, lo2: float) -> float:
        p1, p2 = math.radians(la1), math.radians(la2)
        a_h = math.sin(0.5 * (p2 - p1)) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(0.5 * math.radians(lo2 - lo1)) ** 2
        return 2.0 * 6371.0 * math.asin(min(1.0, math.sqrt(a_h)))

    end_lat, end_lon = float(leg_points[-1].lat), float(leg_points[-1].lon)
    # The preview cycle and the routed leg describe the same path; positions below are metres along the route.
    tr_lat, tr_lon, tr_cum = _route_trace(base_route)
    n_prev = len(preview.time_s)
    n_vert = len(tr_cum)
    cum_m = cum_mi / M_TO_MI
    route_scale = float(tr_cum[-1]) / max(float(cum_m[-1]), 1.0)
    local_graph_routing = route_provider.provider_name == "osmnx"

    def _preview_idx(pos_m: float) -> int:
        """Preview sample at which the vehicle is `pos_m` metres along the route."""
        return int(np.clip(np.searchsorted(cum_m, pos_m / route_scale, side="left"), 0, n_prev - 1))

    def _road_m(a_pt: GeoPoint, b_pt: GeoPoint) -> float:
        try:
            return float(route_provider.route(a_pt, b_pt, region).total_distance_m)
        except ValueError as exc:
            if "snapped to the same node" in str(exc):
                return 0.0
            raise

    def _station_route_pos(st: StationRecord, trig_m: float) -> tuple[float, float]:
        """Where a station sits along the route (m) and the extra road distance of calling at it (km).

        A station can be close in a straight line yet far by road (opposite carriageway, no nearby exit on a
        highway-only corridor graph). The detour is measured around the station's own place on the route, so a
        station the vehicle reaches before the trigger point is simply an earlier stop, not a U-turn.
        Road distances are only measured for local graph routing; other providers use the nearest route vertex.
        """
        if n_vert < 3:
            return trig_m, 0.0
        v_trig = int(np.clip(np.searchsorted(tr_cum, trig_m, side="right") - 1, 0, n_vert - 2))
        lo = min(int(np.searchsorted(tr_cum, trig_m - 60_000.0, side="left")), v_trig)
        hi = max(int(np.searchsorted(tr_cum, trig_m + 60_000.0, side="right")), v_trig + 2)
        d_lat = np.radians(tr_lat[lo:hi] - st.lat)
        d_lon = np.radians(tr_lon[lo:hi] - st.lon) * math.cos(math.radians(st.lat))
        k = lo + int(np.argmin(d_lat * d_lat + d_lon * d_lon))
        if not local_graph_routing:
            return float(tr_cum[k]), 0.0
        v_a = int(np.clip(np.searchsorted(tr_cum, tr_cum[k] - 2_000.0, side="right") - 1, 0, n_vert - 1))
        v_b = int(np.clip(np.searchsorted(tr_cum, tr_cum[k] + 2_000.0, side="left"), 0, n_vert - 1))
        if v_a >= v_b:
            return float(tr_cum[k]), 0.0
        st_pt = st.to_geopoint()
        pt_a = GeoPoint(id="detour_a", name="detour_a", lat=float(tr_lat[v_a]), lon=float(tr_lon[v_a]))
        pt_b = GeoPoint(id="detour_b", name="detour_b", lat=float(tr_lat[v_b]), lon=float(tr_lon[v_b]))
        try:
            d_in, d_out = _road_m(pt_a, st_pt), _road_m(st_pt, pt_b)
        except Exception:
            return float(tr_cum[k]), float("inf")
        span_m = float(tr_cum[v_b] - tr_cum[v_a])
        pos_m = float(tr_cum[v_a]) + float(np.clip(0.5 * (d_in + span_m - d_out), 0.0, span_m))
        return pos_m, max(0.0, d_in + d_out - span_m) / 1000.0

    def _station_stop(st: StationRecord, mode: StopMode) -> WaypointStop:
        used_station_ids.add(st.id)
        gp = st.to_geopoint()
        station_by_wp_id[gp.id] = st
        return WaypointStop(
            point=gp,
            dwell_min=None,
            mode=mode,
            charger_kw=(_overnight_kw(st, vehicle) if mode == "hotel" else (st.power_kw if st.power_kw > 0.0 else None)),
        )

    def _pick(cands: list[RouteStation], cost_min: list[float], mode: StopMode) -> tuple[WaypointStop, float] | None:
        """The cheapest candidate once the detours of the best few are known by road. Costs are minutes."""
        guess = [c + 2.6 * st.offset_km / 45.0 * 60.0 for c, st in zip(cost_min, cands)]
        best = sorted(range(len(cands)), key=guess.__getitem__)[:8]
        if local_graph_routing:
            # A street graph may hold only the main roads, with no way to reach some stations
            km_on_graph = [_station_route_pos(cands[k].record, cands[k].pos_m)[1] for k in best]
            detours = [(d, d / 45.0 * 60.0) for d in km_on_graph]
        else:
            detours = _measure_detours([cands[k] for k in best], route_provider, tr_lat, tr_lon, tr_cum)
        total = {k: cost_min[k] + t_min for k, (_, t_min) in zip(best, detours)}
        km = {k: d_km for k, (d_km, _) in zip(best, detours)}
        k = min(best, key=total.__getitem__, default=None)
        if k is None or not math.isfinite(total[k]):
            return None
        st = cands[k].record.model_copy(update={"detour_km": round(km[k], 2)})
        return _station_stop(st, mode), cands[k].pos_m

    def _place_stop(
        i: int,
        kind: StationKind,
        mode: StopMode,
        fallback_prefix: str,
        max_forward_km: float,
        min_pos_m: float,
        reach_km: float,
        search: bool = True,
    ) -> tuple[WaypointStop, float] | None:
        """Choose the stop for a trigger at preview sample `i`; returns it with its position along the route (m).

        The position is where the vehicle really stops, which is what the plan continues from: a snapped station
        or a route node can sit some way before or after the trigger point. Returns None when the route offers
        no place to stop between the previous stop and the leg end. `max_forward_km` limits how far past the
        trigger a snapped station may be; `reach_km` is how far the vehicle can comfortably still drive, which
        decides whether the next route node is preferred over one that is further behind. `search` off skips
        the station lookup, for when all stations along the route are already known.
        """
        lat_i, lon_i = float(preview.lat[i]), float(preview.lon[i])
        trig_m = float(cum_m[i]) * route_scale
        max_forward_m = max_forward_km * 1000.0
        st = None
        if search:
            st = finder.find_nearest(lat_i, lon_i, kind=kind, max_radius_km=28.0, usable=lambda st: _can_charge_at(vehicle, st))
        if st is not None and st.id not in used_station_ids and _hav_km(st.lat, st.lon, end_lat, end_lon) >= 12.0:
            st_pos_m, detour_km = _station_route_pos(st, trig_m)
            # Reject snapped stations that are too far ahead (eating the reserve), a long drive off the
            # corridor, or not past the previous stop.
            if (st_pos_m - trig_m) <= max_forward_m and detour_km <= 15.0 and st_pos_m >= min_pos_m:
                return _station_stop(st, mode), st_pos_m

        # Generic highway stop. Place it on one of the route's own nodes: a point interpolated between nodes can
        # snap to the opposite carriageway or a parallel road, which turns the next leg into a long detour.
        # Prefer the nearer of the node behind and the node ahead, as long as the one ahead is within reach.
        reach_m = max(max_forward_m, reach_km * 1000.0)
        pos_m = trig_m
        if n_vert >= 3:
            v_back = int(np.clip(np.searchsorted(tr_cum, trig_m, side="right") - 1, 0, n_vert - 1))
            v_fwd = v_back + 1
            back_ok = 1 <= v_back <= n_vert - 2 and float(tr_cum[v_back]) >= min_pos_m
            fwd_exists = 1 <= v_fwd <= n_vert - 2
            back_gap_m = trig_m - float(tr_cum[v_back])
            fwd_gap_m = (float(tr_cum[v_fwd]) - trig_m) if fwd_exists else float("inf")
            if fwd_exists and fwd_gap_m <= reach_m and (not back_ok or fwd_gap_m < back_gap_m):
                v_idx = v_fwd
            elif back_ok:
                v_idx = v_back
            elif fwd_exists:
                v_idx = v_fwd  # No node behind that is past the previous stop: the next node is the only option
            else:
                return None
            lat_i, lon_i, pos_m = float(tr_lat[v_idx]), float(tr_lon[v_idx]), float(tr_cum[v_idx])
        idx_n = id_offset + len(mid_stops) + 1
        gp = GeoPoint(
            id=f"{fallback_prefix}_{idx_n}",
            name=(
                f"Overnight Hotel Stop {idx_n}"
                if mode == "hotel"
                else (f"Highway DC Fast Stop {idx_n}" if kind == "ev_dc_fast" else f"Highway Fuel Stop {idx_n}")
            ),
            lat=lat_i,
            lon=lon_i,
            location_type=("charger" if mode in ("charge", "hotel") else "other"),
            charger_kw=(7.2 if mode == "hotel" else (150.0 if kind == "ev_dc_fast" else 0.0)),
        )
        return WaypointStop(point=gp, dwell_min=None, mode=mode, charger_kw=(7.2 if mode == "hotel" else None)), pos_m

    def _charge_stop_at(hotel_stop: WaypointStop) -> WaypointStop:
        """A DC charge stop at the same place as `hotel_stop` (charging before leaving a non-charging hotel)."""
        st_h = station_by_wp_id.get(hotel_stop.point.id)
        if st_h is not None:
            gp = st_h.to_geopoint().model_copy(update={"id": f"{st_h.id}_dc"})
            station_by_wp_id[gp.id] = st_h
            return WaypointStop(
                point=gp, dwell_min=None, mode="charge", charger_kw=(st_h.power_kw if st_h.power_kw > 0.0 else None)
            )
        idx_n = id_offset + len(mid_stops) + 1
        gp = GeoPoint(
            id=f"corridor_dc_{idx_n}",
            name=f"Highway DC Fast Stop {idx_n}",
            lat=hotel_stop.point.lat,
            lon=hotel_stop.point.lon,
            location_type="charger",
            charger_kw=150.0,
        )
        return WaypointStop(point=gp, dwell_min=None, mode="charge", charger_kw=None)

    def _choose_overnight(
        i: int, can_reach: Callable[[float, float], bool], hotels_only: bool
    ) -> tuple[WaypointStop, float] | None:
        """A real Level 2 charger to spend the night at, rather one at a hotel than one beside something else.

        `can_reach(pos_m, offset_km)` says whether the car gets to a charger with something to spare.
        """
        assert corridor is not None
        trig_m = float(cum_m[i]) * route_scale
        lo, hi = max(last_stop_pos_m + 1000.0, trig_m - 60_000.0), min(trig_m + 40_000.0, float(tr_cum[-1]) - 5000.0)
        found, _ = corridor.along(tr_lat, tr_lon, tr_cum, "ev_l2", lo, hi)
        cands = [
            c for c in found
            if c.record.id not in used_station_ids and (c.record.lodging or not hotels_only)
            and _fits_level2(vehicle, c.record) and can_reach(c.pos_m, c.offset_km)
        ]
        cost = [0.5 * abs(c.pos_m - trig_m) / 1000.0 + (0.0 if c.record.lodging else 30.0) for c in cands]
        return _pick(cands, cost, "hotel") if cands else None

    # Per-sample state history, so the plan can step back to a stop that lies before its trigger point
    hist_energy = np.zeros(n_prev, dtype=float)
    hist_day_s = np.zeros(n_prev, dtype=float)
    last_stop_pos_m = 0.0

    if vehicle.vehicle_type == "bev" and vehicle.usable_ev_kwh > 0.0:
        p_w = preview.wheel_power_kw if preview.wheel_power_kw is not None else np.zeros_like(preview.time_s)
        ev_eff = propulsion_efficiency_vs_speed(preview.vel_mps, "bev")
        pack_t_arr = preview.battery_temp_c if preview.battery_temp_c is not None else preview.ambient_temp_c
        cold_dis_arr = np.array([cold_pack_discharge_eff_factor(float(tc)) for tc in pack_t_arr], dtype=float)
        cold_reg_arr = np.array([cold_regen_power_scale(float(tc)) for tc in pack_t_arr], dtype=float)
        aux_kw = (
            preview.aux_power_kw
            if preview.aux_power_kw is not None
            else hvac_aux_power_kw(
                preview.ambient_temp_c,
                vehicle_type="bev",
                cold_scale=vehicle.aux_cold_scale,
                hot_scale=vehicle.aux_hot_scale,
            )
        )
        dt_h = dt_arr / 3600.0
        eff_ev = np.maximum(0.55, ev_eff * cold_dis_arr)
        pos_kwh = (np.maximum(0.0, p_w) / eff_ev + aux_kw) * dt_h
        reg_kwh = np.where(
            (p_w < -0.2) & (preview.vel_mps > 1.4),
            np.minimum((-p_w) * vehicle.regen_efficiency, vehicle.regen_power_cap_kw * cold_reg_arr) * dt_h,
            0.0,
        )
        step_net_kwh = pos_kwh - reg_kwh
        avg_kwh_per_mi = max(0.15, float(np.sum(step_net_kwh)) / max(road_mi, 1.0))

        rem_kwh = vehicle.usable_ev_kwh * float(np.clip(init_ev_frac, 0.05, 1.0))
        buf_mi = float(rng.uniform(vehicle.long_trip_ev_buffer_min_mi, vehicle.long_trip_ev_buffer_max_mi))
        min_buf_kwh = (0.20 * vehicle.usable_ev_kwh) if total_mi > 350.0 else 0.0
        buf_kwh = max(min_buf_kwh, buf_mi * avg_kwh_per_mi)
        last_stop_mi = 0.0
        last_charge_mi: float | None = None

        def _drive_ev_sample(k: int) -> None:
            nonlocal rem_kwh, cur_day_drive_s
            soc_k = rem_kwh / max(vehicle.usable_ev_kwh, 1e-6)
            rem_kwh -= float(pos_kwh[k]) - (0.0 if soc_k >= vehicle.regen_soc_cutoff else float(reg_kwh[k]))
            cur_day_drive_s += float(day_dt[k])
            hist_energy[k] = rem_kwh
            hist_day_s[k] = cur_day_drive_s

        cum_kwh = np.cumsum(step_net_kwh)
        usable = float(vehicle.usable_ev_kwh)
        leg_end_m = float(tr_cum[-1])
        # What the battery must still hold at the end of the leg, where the car does not charge there: the way
        # to the first charger after it, and 10% on arriving at that one. No more than 70% is insisted on.
        end_reserve_kwh = (
            min(0.70 * usable, 1.15 * after_end_km / 1.609 * avg_kwh_per_mi + 0.10 * usable) if after_end_km > 0.0 else 0.0
        )
        end_tries = 0
        chargers: list[RouteStation] = []
        ch_pos = np.zeros(0)  # where the route passes each charger (m)
        ch_kwh = np.zeros(0)  # energy the leg has used on getting there
        ch_far = np.zeros(0)  # how far along the route (m) the trip gets by charging there and at later ones
        chargers_complete = False
        chargers_loaded = False

        # The forecast drives without stopping, but a charge warms the battery: how much warmer (or colder) it was
        # than the forecast on leaving the last stop, and how the difference fades on the road
        cooling = np.cumsum(pack_cooling_per_s(preview.vel_mps, "bev") * dt_arr)
        pack_extra_c, pack_extra_from = 0.0, 0

        def _pack_c(j: int) -> float:
            fade = math.exp(-max(0.0, float(cooling[j] - cooling[pack_extra_from])))
            return float(pack_t_arr[j]) + pack_extra_c * fade

        def _leave_pack_c(j: int, stay_s: float, charger_kw: float) -> None:
            """Take note of the battery's temperature after a stop at preview sample `j`."""
            nonlocal pack_extra_c, pack_extra_from
            after_c = soak_battery_pack_temp_c(
                _pack_c(j), float(preview.ambient_temp_c[j]), stay_s / 60.0, "bev", plugged_in=charger_kw > 0.0, charger_kw=charger_kw
            )
            pack_extra_c, pack_extra_from = after_c - float(pack_t_arr[j]), j

        def _depart_kwh(
            kw: float, arrive_kwh: float, until: float | None = None, pack_c: float | None = None, ambient_c: float | None = None
        ) -> tuple[float, float]:
            """Energy on leaving a fast charger, and the minutes spent there."""
            frac = float(np.clip(arrive_kwh / usable, 0.0, 1.0))
            dwell_s = _dc_charge_dwell_s(vehicle, frac, kw, until, pack_c, ambient_c)
            top = _stop_target_soc(kw)
            if frac >= top:
                return frac * usable, dwell_s / 60.0
            if kw <= AC_MAX_KW:
                return min(top * usable, frac * usable + kw * AC_EFFICIENCY * dwell_s / 3600.0), dwell_s / 60.0
            return dc_session(vehicle, frac, kw, top, pack_c, ambient_c).frac_at(dwell_s) * usable, dwell_s / 60.0

        def _far_from(pos_m: float, here_kwh: float, spend_kwh: float, first: int = 0) -> float:
            """How far along the route (m) the trip gets with `spend_kwh` to use from here, charging at the known
            chargers further on. Infinite when that is the end of the leg, with what the car must still hold there."""
            if float(cum_kwh[-1]) - here_kwh + max(0.0, end_reserve_kwh - 0.10 * usable) <= spend_kwh + 1e-6:
                return math.inf
            on = (ch_pos[first:] > pos_m) & (ch_kwh[first:] - here_kwh <= spend_kwh + 1e-6)
            return float(np.max(ch_far[first:][on], initial=pos_m))

        def _load_chargers() -> None:
            nonlocal chargers, ch_pos, ch_kwh, ch_far, chargers_complete, chargers_loaded
            chargers_loaded = True
            assert corridor is not None
            found, chargers_complete = corridor.along(tr_lat, tr_lon, tr_cum, "ev_dc_fast")
            chargers = [c for c in found if _can_charge_at(vehicle, c.record) and c.record.power_kw >= 24.0]
            ch_pos = np.array([c.pos_m for c in chargers], dtype=float)
            ch_kwh = np.array([float(cum_kwh[_preview_idx(c.pos_m)]) for c in chargers], dtype=float)
            ch_far = ch_pos.copy()
            for k in range(len(chargers) - 1, -1, -1):
                # Arriving with 15%, staying as long as it takes, and keeping 10% at the next one, as the
                # forecast is not exact
                j = _preview_idx(chargers[k].pos_m)
                pack_c, ambient_c = (5.0 * round(float(arr[j]) / 5.0) for arr in (pack_t_arr, preview.ambient_temp_c))
                spend = _depart_kwh(chargers[k].record.power_kw, 0.15 * usable, 1.0, pack_c, ambient_c)[0] - 0.10 * usable
                ch_far[k] = _far_from(float(ch_pos[k]), float(ch_kwh[k]), spend, k + 1)

        def _need_to_go_on(pos_m: float, top: float, side_kwh: float = 0.0) -> float:
            """What the battery must hold on leaving `pos_m` for the trip to go on, `top` being the most it can.

            Enough, with 10% to spare, for the nearest charger further on from which the trip gets as far as
            from any other in reach, or for the end of the leg. With neither in reach it is `top`, to get as
            far as possible. `side_kwh` is used on the way back to the route.
            """
            if not chargers_loaded:
                _load_chargers()
            here = float(cum_kwh[_preview_idx(pos_m)])
            spare = 0.10 * usable + side_kwh
            needs: list[float] = []
            to_end = float(cum_kwh[-1]) - here + max(end_reserve_kwh, 0.10 * usable) + side_kwh
            if to_end <= top:
                needs.append(to_end)
            ahead = (ch_pos > pos_m + 1000.0) & (ch_kwh - here + spare <= top)
            if ahead.any():
                best_far = float(np.max(ch_far[ahead]))
                nearest = int(np.flatnonzero(ahead & (ch_far >= best_far - 1.0))[0])
                needs.append(float(ch_kwh[nearest]) - here + spare)
            return min(min(needs, default=top), top)

        def _stay_until(pos_m: float, kw: float, arrive_kwh: float, side_kwh: float = 0.0) -> float | None:
            """How full the battery has to get at this charger for the trip to go on (`_need_to_go_on`), or None
            when the usual stay (an hour at most) gives that, or when not all the chargers ahead are known."""
            top = _stop_target_soc(kw) * usable
            j = _preview_idx(pos_m)
            usual = _depart_kwh(kw, arrive_kwh, None, _pack_c(j), float(preview.ambient_temp_c[j]))[0]
            if usual >= top - 1e-6 or not chargers_complete:
                return None
            need = _need_to_go_on(pos_m, top, side_kwh)
            return None if usual >= need else float(need / usable)

        def _choose_charger(i: int, hotel: bool, wide: bool = False, for_end: bool = False) -> tuple[WaypointStop, float] | None:
            """The best real fast charger between the last stop and where the battery would be empty.

            `wide` looks at the chargers up to 40 km off the route instead of those beside it. `for_end` is the
            choice of a last charge before a leg end where the car must arrive with `end_reserve_kwh`.
            """
            if not chargers_loaded:
                _load_chargers()
            trig_m = float(cum_m[i]) * route_scale
            pool = chargers
            if wide:
                assert corridor is not None
                empty_m = float(cum_m[min(int(np.searchsorted(cum_kwh, float(cum_kwh[i]) + max(rem_kwh, 0.0))), n_prev - 1)]) * route_scale
                found, _ = corridor.along(tr_lat, tr_lon, tr_cum, "ev_dc_fast", last_stop_pos_m, empty_m, radius_km=_WIDE_SEARCH_KM)
                beside = {c.record.id for c in chargers}
                pool = [
                    c for c in found
                    if c.record.id not in beside and _can_charge_at(vehicle, c.record) and c.record.power_kw >= 24.0
                ]
            cands: list[RouteStation] = []
            cost: list[float] = []
            far: list[float] = []
            best_min_per_kwh = charge_seconds(vehicle, 0.10, 1000.0, 0.80) / 60.0 / (0.70 * usable)
            for c in pool:
                if c.pos_m < last_stop_pos_m + 1000.0 or c.record.id in used_station_ids:
                    continue
                if c.pos_m > leg_end_m - 5000.0:
                    break  # as good as there (and the leg may well end at this very charger)
                j = _preview_idx(c.pos_m)
                arrive = float(hist_energy[j]) if j <= i else rem_kwh - float(cum_kwh[j] - cum_kwh[i])
                side_kwh = 1.3 * c.offset_km / 1.609 * avg_kwh_per_mi  # the way off the route; as much to get back
                arrive -= side_kwh
                if arrive < 0.04 * usable:
                    if j > i and not wide:
                        break  # the stations are in route order
                    continue
                past_km = (c.pos_m - trig_m) / 1000.0
                if hotel:
                    if abs(past_km) > 60.0:
                        continue
                    minutes, gets_to = 0.5 * abs(past_km), math.inf
                else:
                    kw = c.record.power_kw
                    depart, dwell_min = _depart_kwh(
                        kw, arrive, _stay_until(c.pos_m, kw, arrive, side_kwh), _pack_c(j), float(preview.ambient_temp_c[j])
                    )
                    if depart - arrive - 2.0 * side_kwh < 0.10 * usable:
                        # Back on the route with hardly more than without the stop: the charger just left, or one
                        # so far off the route that the way there and back uses what it gives. (A truck with a
                        # trailer drove Salina - Abilene - Salina three times, 78 km each, and gained nothing.)
                        continue
                    # Minutes lost against the fastest charging the car can do, plus the price of stopping
                    # sooner than needed (more stops in all) or of running the battery low
                    minutes = dwell_min - (depart - arrive) * best_min_per_kwh + 0.10 * max(0.0, -past_km)
                    short = max(0.0, 1.0 - arrive / max(buf_kwh, 1e-6))
                    minutes += 40.0 * short * short + (5.0 if c.record.ports == 1 else 0.0)
                    if for_end:
                        # Two minutes for each percent the car would arrive short of what it must still hold
                        at_end = depart - side_kwh - float(cum_kwh[-1] - cum_kwh[j])
                        minutes += 200.0 * max(0.0, end_reserve_kwh - at_end) / usable
                    gets_to = _far_from(c.pos_m, float(cum_kwh[j]), depart - side_kwh - 0.10 * usable)
                cands.append(c)
                cost.append(minutes)
                far.append(gets_to)
            if cands and not hotel:
                # Not one from which the trip ends sooner than from another. Where none leads all the way (a gap
                # further on that nothing bridges), the choice is still made on its merits up to the last one.
                furthest = max(far)
                cost = [m + (0.0 if f >= furthest - 1.0 else 600.0) for m, f in zip(cost, far)]
            return _pick(cands, cost, "hotel" if hotel else "charge")

        i = 0
        while i < n_prev:
            _drive_ev_sample(i)
            dist_left_mi = total_mi - float(cum_mi[i])
            since_last_mi = float(cum_mi[i]) - last_stop_mi
            # Skip redundant stop right before leg end if remaining energy safely reaches destination
            rem_to_end_kwh = float(np.sum(step_net_kwh[i + 1 :])) if dist_left_mi <= 35.0 else 1e9
            can_reach_end_safely = (rem_kwh - rem_to_end_kwh) >= max(0.05 * vehicle.usable_ev_kwh, end_reserve_kwh)
            # Space charge stops at least 25 mi apart; a stop that added no energy (hotel without charging)
            # or the leg start only needs a few miles of clearance before the next charger.
            clear_of_last_charge = (
                (float(cum_mi[i]) - last_charge_mi) > 25.0 if last_charge_mi is not None else since_last_mi > 8.0
            )
            need_charge = rem_kwh <= buf_kwh and dist_left_mi > 12.0 and clear_of_last_charge and not can_reach_end_safely
            need_hotel = (
                max_daily_drive_s is not None
                and cur_day_drive_s >= max_daily_drive_s
                and dist_left_mi > 35.0
                and since_last_mi > 30.0
            )
            # The leg ends where the car does not charge, with too little left for the way to the next charger:
            # go back and charge at one of the last chargers passed (twice at most, where one does not do)
            end_short = (
                corridor is not None and i == n_prev - 1 and rem_kwh < end_reserve_kwh and end_tries < 2
                and not (need_charge or need_hotel)
            )
            if need_charge or need_hotel or end_short:
                make_hotel = need_hotel or (
                    not end_short
                    and max_daily_drive_s is not None
                    and cur_day_drive_s >= max_daily_drive_s * 0.82
                    and dist_left_mi > 40.0
                    and not _bed_is_near(i, cur_day_drive_s)
                )
                reach_km = (max(rem_kwh, 0.0) / max(avg_kwh_per_mi, 0.15)) * 1.609 * 0.45
                max_fwd_km = max(4.0, min(14.0, reach_km))
                placed = None
                if corridor is not None and make_hotel and hotel_charge:

                    def _reach_kwh(pos_m: float, offset_km: float, i: int = i) -> bool:
                        j = _preview_idx(pos_m)
                        arrive = float(hist_energy[j]) if j <= i else rem_kwh - float(cum_kwh[j] - cum_kwh[i])
                        return arrive - 1.3 * offset_km / 1.609 * avg_kwh_per_mi >= 0.04 * vehicle.usable_ev_kwh

                    placed = _choose_overnight(i, _reach_kwh, hotels_only=False)
                if end_short:
                    end_tries += 1
                    placed = _choose_charger(i, False, for_end=True)
                    if placed is None:
                        break  # no charger passed that would help: the leg ends as it is
                placed = placed or (_choose_charger(i, make_hotel) if corridor is not None else None)
                if placed is None and corridor is not None and chargers_complete and not make_hotel:
                    placed = _choose_charger(i, False, wide=True)  # none beside the route: look further off it
                    if placed is None:
                        corridor.gaps += 1
                        break  # no charger in reach: none is made up, and the car runs out on the way
                placed = placed or _place_stop(
                    i,
                    "ev_dc_fast",
                    "hotel" if make_hotel else "charge",
                    "corridor_hotel" if make_hotel else "corridor_dc",
                    max_fwd_km,
                    last_stop_pos_m + 1000.0,
                    reach_km,
                    search=not chargers_complete,
                )
                if placed is None:
                    break
                first_stop, pos_m = placed
                # Continue the plan from where the vehicle actually stops
                j = _preview_idx(pos_m)
                if j > i:
                    for k in range(i + 1, j + 1):
                        _drive_ev_sample(k)
                elif j < i:
                    rem_kwh, cur_day_drive_s = float(hist_energy[j]), float(hist_day_s[j])
                i = j
                mi_here = float(cum_mi[i])
                # The way to the stop and back onto the route, which the forecast of the route itself leaves out
                st_first = station_by_wp_id.get(first_stop.point.id)
                detour_km = float(st_first.detour_km or 0.0) if st_first is not None else 0.0
                side_kwh = 0.5 * detour_km / 1.609 * avg_kwh_per_mi if math.isfinite(detour_km) else 0.0
                rem_kwh -= side_kwh
                dc_stop: WaypointStop | None = None
                if make_hotel:
                    mid_stops.append(first_stop)
                    stop_route_m.append(pos_m)
                    if hotel_charge:
                        # Realistic 8.5-hr hotel L2 charge addition (rather than assuming infinite instant 100%)
                        rem_kwh = min(vehicle.usable_ev_kwh, rem_kwh + (first_stop.charger_kw or 7.2) * AC_EFFICIENCY * 8.5)
                        last_charge_mi = mi_here
                    else:
                        # No overnight charging: the pack leaves as it arrived
                        last_charge_mi = None
                    _leave_pack_c(i, 8.5 * 3600.0, (first_stop.charger_kw or 7.2) if hotel_charge else 0.0)
                    cur_day_drive_s = 0.0
                    # Without a hotel charger a low pack cannot reach the next charger in the morning, so the
                    # driver fast-charges at the hotel stop before setting off (hotel first, then the charge).
                    at_real_charger = first_stop.point.id in station_by_wp_id or not chargers_complete
                    if (not hotel_charge) and rem_kwh <= buf_kwh + 0.25 * vehicle.usable_ev_kwh and at_real_charger:
                        dc_stop = _charge_stop_at(first_stop)
                    elif (
                        hotel_charge and corridor is not None and st_first is not None and st_first.station_type == "ev_dc_fast"
                        and chargers_complete and rem_kwh < _need_to_go_on(pos_m, _stop_target_soc(st_first.power_kw) * usable, side_kwh)
                    ):
                        # The night was spent beside a fast charger (no Level 2 charger was near), and what the
                        # hotel's outlet gave a large battery is not enough for the way to the next charger
                        dc_stop = _charge_stop_at(first_stop)
                else:
                    dc_stop = first_stop
                if dc_stop is not None:
                    # Credit exactly what the executor delivers at this stop: its charger power, the bounded
                    # 10-60 minute dwell (longer where the next charger is far and this one slow), and the 85%
                    # DC target (a slow charger adds far less than 85% in the hour).
                    dc_kw = _stop_base_charger_kw(dc_stop, station_by_wp_id.get(dc_stop.point.id), default_stop_charger_kw)
                    until = _stay_until(pos_m, dc_kw, rem_kwh, side_kwh) if corridor is not None else None
                    if until is not None:
                        until = min(1.0, math.ceil(until * 1000.0) / 1000.0)
                        dc_stop = dc_stop.model_copy(update={"charge_until": until})
                    mid_stops.append(dc_stop)
                    stop_route_m.append(pos_m)
                    rem_kwh, dwell_min = _depart_kwh(dc_kw, rem_kwh, until, _pack_c(i), float(preview.ambient_temp_c[i]))
                    _leave_pack_c(i, 60.0 * dwell_min, dc_kw)
                    last_charge_mi = mi_here
                rem_kwh -= side_kwh
                last_stop_mi = mi_here
                last_stop_pos_m = pos_m
                buf_mi = float(rng.uniform(vehicle.long_trip_ev_buffer_min_mi, vehicle.long_trip_ev_buffer_max_mi))
                buf_kwh = max(min_buf_kwh, buf_mi * avg_kwh_per_mi)
            i += 1
    else:
        # ICE / Hybrid / PHEV: fuel up at the driver's habitual 200-300 mile interval (stochastic) or when the
        # tank nears its reserve, whichever comes first, + optional overnight hotel stops.
        tank_gal = float(vehicle.usable_fuel_gal)
        # Re-run the energy model with an oversized tank so cumulative burn is not clipped at one tankful
        probe_scale = 200.0
        probe = estimate_cycle_energy(
            preview,
            vehicle.model_copy(update={"usable_fuel_gal": tank_gal * probe_scale}),
            init_ev_frac=init_ev_frac,
            init_fuel_frac=1.0,
            grade_load_factor=grade_load_factor,
            trailer_weight_lbs=trailer_weight_lbs,
            trailer_type=trailer_type,
        )
        cum_gal = (1.0 - np.asarray(probe["fuel_frac"], dtype=float)) * tank_gal * probe_scale
        total_gal = float(cum_gal[-1])
        avg_gal_per_mi = total_gal / max(road_mi, 1.0)
        # Low-fuel reserve: ~15% of the tank, and never less than about 45 miles of corridor consumption, which
        # covers a station a few miles past the trigger point plus preview-vs-actual consumption differences
        reserve_gal = max(0.15 * tank_gal, 45.0 * avg_gal_per_mi)
        gal_rem = tank_gal * float(np.clip(init_fuel_frac, 0.0, 1.0))

        habit_due_mi = max(
            30.0,
            float(rng.uniform(vehicle.long_trip_fuel_min_mi, vehicle.long_trip_fuel_max_mi)) - float(init_miles_since_refuel),
        )
        last_stop_mi = 0.0
        last_refuel_mi: float | None = None

        def _drive_fuel_sample(k: int) -> None:
            nonlocal gal_rem, cur_day_drive_s
            gal_rem -= float(cum_gal[k]) - (float(cum_gal[k - 1]) if k > 0 else 0.0)
            cur_day_drive_s += float(day_dt[k])
            hist_energy[k] = gal_rem
            hist_day_s[k] = cur_day_drive_s

        def _choose_fuel(i: int, hotel: bool) -> tuple[WaypointStop, float] | None:
            """The best real fuel station around the point where the driver wants to stop."""
            assert corridor is not None
            trig_m = float(cum_m[i]) * route_scale
            ahead_m = min(40_000.0, max(0.0, gal_rem) / max(avg_gal_per_mi, 1e-6) * 1609.0 * 0.6)
            for back_m, fwd_m in ((20_000.0, 20_000.0), (90_000.0, 40_000.0)):
                lo, hi = max(last_stop_pos_m + 1000.0, trig_m - back_m), trig_m + min(fwd_m, ahead_m)
                found, _ = corridor.along(tr_lat, tr_lon, tr_cum, "fuel", lo, hi)
                cands = [c for c in found if c.record.id not in used_station_ids]
                # Stopping early costs a little; driving on with a low tank more
                cost = [0.10 * max(0.0, trig_m - c.pos_m) / 1000.0 + 0.2 * max(0.0, c.pos_m - trig_m) / 1000.0 for c in cands]
                placed = _pick(cands, cost, "hotel" if hotel else "refuel")
                if placed is not None:
                    return placed
            return None

        i = 0
        while i < n_prev:
            _drive_fuel_sample(i)
            mi_i = float(cum_mi[i])
            dist_left_mi = total_mi - mi_i
            since_last_mi = mi_i - last_stop_mi
            can_reach_end = (gal_rem - (total_gal - float(cum_gal[i]))) >= 0.04 * tank_gal
            habit_fuel = mi_i >= habit_due_mi and dist_left_mi > 25.0 and since_last_mi > 10.0
            low_fuel = tank_gal > 0.0 and gal_rem <= reserve_gal and not can_reach_end and since_last_mi > 5.0
            need_fuel = habit_fuel or low_fuel
            need_hotel = (
                max_daily_drive_s is not None
                and cur_day_drive_s >= max_daily_drive_s
                and dist_left_mi > 40.0
                and since_last_mi > 30.0
            )
            if need_fuel or need_hotel:
                make_hotel = need_hotel or (
                    max_daily_drive_s is not None
                    and cur_day_drive_s >= max_daily_drive_s * 0.85
                    and dist_left_mi > 45.0
                    and not _bed_is_near(i, cur_day_drive_s)
                )
                placed = None
                if corridor is not None and make_hotel and hotel_charge and vehicle.vehicle_type == "phev":

                    def _reach_gal(pos_m: float, offset_km: float, i: int = i) -> bool:
                        # There is no fuel at the hotel, so keep some 30 miles' worth for the morning
                        j = _preview_idx(pos_m)
                        arrive = float(hist_energy[j]) if j <= i else gal_rem - float(cum_gal[j] - cum_gal[i])
                        return arrive >= (30.0 + 2.0 * offset_km) * avg_gal_per_mi

                    placed = _choose_overnight(i, _reach_gal, hotels_only=True)
                at_level2_hotel = placed is not None
                placed = placed or (_choose_fuel(i, make_hotel) if corridor is not None else None) or _place_stop(
                    i,
                    "fuel",
                    "hotel" if make_hotel else "refuel",
                    "corridor_hotel" if make_hotel else "corridor_fuel",
                    12.0,
                    last_stop_pos_m + 1000.0,
                    (max(gal_rem, 0.0) / max(avg_gal_per_mi, 1e-6)) * 1.609 * 0.45,
                )
                if placed is None:
                    break
                fuel_stop, pos_m = placed
                # Continue the plan from where the vehicle actually stops
                j = _preview_idx(pos_m)
                if j > i:
                    for k in range(i + 1, j + 1):
                        _drive_fuel_sample(k)
                elif j < i:
                    gal_rem, cur_day_drive_s = float(hist_energy[j]), float(hist_day_s[j])
                i = j
                mi_i = float(cum_mi[i])
                since_refuel_mi = (mi_i - last_refuel_mi) if last_refuel_mi is not None else (mi_i + float(init_miles_since_refuel))
                mid_stops.append(fuel_stop)
                stop_route_m.append(pos_m)
                if make_hotel:
                    cur_day_drive_s = 0.0
                    # The executor only tops off at a hotel when the tank is down or it has been a while
                    refuels_here = not at_level2_hotel and _hotel_refuels(vehicle, since_refuel_mi, gal_rem / max(tank_gal, 1e-9))
                    if refuels_here:
                        # Make the decision binding so a borderline estimate cannot flip it at execution time
                        hotel_refuel_ids.add(fuel_stop.point.id)
                else:
                    refuels_here = True
                last_stop_mi = mi_i
                last_stop_pos_m = pos_m
                if refuels_here:
                    gal_rem = tank_gal
                    last_refuel_mi = mi_i
                    habit_due_mi = mi_i + float(rng.uniform(vehicle.long_trip_fuel_min_mi, vehicle.long_trip_fuel_max_mi))
            i += 1

    return mid_stops, station_by_wp_id, stop_route_m, base_route, hotel_refuel_ids


def _split_leg_at_stops(
    chain: list[GeoPoint],
    end_stop: WaypointStop,
    is_trip_end: bool,
    end_origin: str,
    stops: list[WaypointStop],
    stop_route_m: list[float] | None,
    base_route: Route | None,
    route_provider: RouteProvider,
    region: RegionSpec,
) -> list[tuple[list[GeoPoint], WaypointStop, bool, str]]:
    """Cut the leg through `chain` at `stops`, keeping its pass-through points in the part they belong to."""
    if not stops:
        return [(chain, end_stop, is_trip_end, end_origin)]
    vias = chain[1:-1]
    via_buckets: list[list[GeoPoint]] = [[] for _ in range(len(stops) + 1)]
    if vias:
        # Order the vias into the right part by distance along the routed leg (a straight-line projection
        # collapses on out-and-back or looping trips and would put every via in the first part)
        if base_route is None:
            base_route = route_provider.route_through(chain, region)
        tr_lat, tr_lon, tr_cum = _route_trace(base_route)
        via_m = _ordered_along_route_m(tr_lat, tr_lon, tr_cum, vias)
        if stop_route_m is None or len(stop_route_m) != len(stops):
            stop_route_m = _ordered_along_route_m(tr_lat, tr_lon, tr_cum, [ws.point for ws in stops])
        for vp, v_m in zip(vias, via_m):
            b_idx = 0
            while b_idx < len(stop_route_m) and v_m > stop_route_m[b_idx]:
                b_idx += 1
            via_buckets[b_idx].append(vp)
    parts: list[tuple[list[GeoPoint], WaypointStop, bool, str]] = []
    prev_pt = chain[0]
    for k, ws in enumerate(stops):
        parts.append(([prev_pt, *via_buckets[k], ws.point], ws, False, "auto_hotel" if ws.mode == "hotel" else "auto_range"))
        prev_pt = ws.point
    parts.append(([prev_pt, *via_buckets[-1], chain[-1]], end_stop, is_trip_end, end_origin))
    return parts


def _cut_route_at_stops(
    route: Route,
    start: GeoPoint,
    end: GeoPoint,
    stops: list[GeoPoint],
    stop_route_m: list[float],
    stations: dict[str, StationRecord],
) -> tuple[list[tuple[GeoPoint, GeoPoint, Route | None]], dict[str, StationRecord]]:
    """Cut `route` at the node nearest each stop; returns the parts and the stations the stops still stand for.

    The vehicle stops on the route itself. A planned station keeps its name only when it lies beside that node.
    """
    lat, lon, cum = _route_trace(route)
    cuts: list[tuple[int, GeoPoint]] = []
    kept: dict[str, StationRecord] = {}
    for pt, pos_m in zip(stops, stop_route_m):
        v = int(np.argmin(np.abs(cum - pos_m)))
        if not (cuts[-1][0] if cuts else 0) < v < len(cum) - 1:
            continue
        east_km = (float(lon[v]) - pt.lon) * 111.32 * math.cos(math.radians(pt.lat))
        gap_km = math.hypot((float(lat[v]) - pt.lat) * 110.57, east_km)
        name = pt.name
        if pt.id in stations:
            if gap_km <= 3.0:
                kept[pt.id] = stations[pt.id]
            else:
                name = f"Highway DC Fast Stop {len(cuts) + 1}"
        cuts.append((v, pt.model_copy(update={"lat": float(lat[v]), "lon": float(lon[v]), "name": name})))
    parts: list[tuple[GeoPoint, GeoPoint, Route | None]] = []
    v0, p0 = 0, start
    for v1, p1 in [*cuts, (len(cum) - 1, end)]:
        share = float(cum[v1] - cum[v0]) / max(float(cum[-1]), 1.0)
        part = route.model_copy(
            update={
                "origin_id": p0.id,
                "destination_id": p1.id,
                "segments": route.segments[v0:v1],
                "total_distance_m": round(float(cum[v1] - cum[v0]), 2),
                "estimated_duration_s": round(route.estimated_duration_s * share, 2),
            }
        )
        parts.append((p0, p1, part))
        v0, p0 = v1, p1
    return parts, kept


def _with_unique_stop_ids(
    stops: list[WaypointStop], stations: dict[str, StationRecord], prefix: str
) -> tuple[list[WaypointStop], dict[str, StationRecord]]:
    """Copies of stops added during the drive, under ids that cannot clash with those of the original plan."""
    out: list[WaypointStop] = []
    out_stations: dict[str, StationRecord] = {}
    for k, ws in enumerate(stops):
        new_id = f"{prefix}_{k + 1}"
        out.append(ws.model_copy(update={"point": ws.point.model_copy(update={"id": new_id})}))
        if ws.point.id in stations:
            out_stations[new_id] = stations[ws.point.id]
    return out, out_stations


def _normalize_waypoints(waypoints: list[GeoPoint | WaypointStop]) -> list[WaypointStop]:
    out: list[WaypointStop] = []
    for idx, wp in enumerate(waypoints):
        if isinstance(wp, WaypointStop):
            out.append(wp)
        elif idx == 0 or idx == len(waypoints) - 1:
            out.append(WaypointStop(point=wp, dwell_min=0.0, mode="pass_through"))
        else:
            out.append(WaypointStop(point=wp, dwell_min=None, mode="auto"))
    return out


def _group_macro_legs(
    norm_wps: list[WaypointStop],
) -> list[tuple[GeoPoint, list[GeoPoint], WaypointStop]]:
    """Collapse 0-minute / pass_through via-waypoints into continuous macro-legs."""
    macro_legs: list[tuple[GeoPoint, list[GeoPoint], WaypointStop]] = []
    leg_start = norm_wps[0].point
    via_pts: list[GeoPoint] = []
    for ws in norm_wps[1:-1]:
        if ws.mode == "pass_through" or (ws.dwell_min is not None and ws.dwell_min <= 0.0):
            via_pts.append(ws.point)
        else:
            macro_legs.append((leg_start, via_pts, ws))
            leg_start = ws.point
            via_pts = []
    macro_legs.append((leg_start, via_pts, norm_wps[-1]))
    return macro_legs


def generate_road_trip(
    waypoints: list[GeoPoint | WaypointStop],
    region: RegionSpec,
    route_provider: RouteProvider,
    start_time: datetime | None = None,
    style: DrivingStyle | str = "moderate",
    cruise_over_mph: float | None = None,
    passing_boost_mph: float | None = None,
    disruptions: str = "typical",
    traffic: TrafficProfile | str | None = None,
    weather: str = "climatology",
    weather_condition: WeatherCondition | str = "dry",
    temp_model: TemperatureModel | None = None,
    stop_dwell_min: float = 25.0,
    plug_at_stops: bool = True,
    refuel_at_stops: bool = False,
    default_stop_charger_kw: float = 150.0,
    grade_load_factor: float = 1.0,
    trailer_weight_lbs: float | None = None,
    trailer_type: TrailerType = "auto",
    vehicle: VehicleSpec | None = None,
    auto_vehicle_stops: bool | None = None,
    auto_stop_interval_km: float | None = None,
    max_daily_drive_hours: float | None = None,
    hotel_charge: bool = True,
    snap_stops: bool = False,
    use_overpass: bool = True,
    dt_s: float = 0.05,
    grade_unit: Literal["percent", "fraction"] = "percent",
    seed: int = 83,
    cache_dir: str = "cache",
) -> GeneratedSchedule:
    """Generate a chronological multi-stop / cross-country road trip with hybrid manual + range-driven stops."""
    if len(waypoints) < 2:
        raise ValueError("generate_road_trip requires at least 2 waypoints (origin and destination)")

    if start_time is None:
        start_time = datetime(2026, 7, 11, 8, 30, 0)

    rng = np.random.default_rng(seed)
    if isinstance(style, DrivingStyle):
        style_obj = style
    else:
        style_obj = sample_driver_style(rng) if style in SAMPLED_STYLE_NAMES else get_driving_style(style)
    # The user's own cruising and passing speeds, in place of the style's (the forecast drives them too)
    style_obj = with_speed_settings(style_obj, cruise_over_mph, passing_boost_mph)

    norm_wps = _normalize_waypoints(waypoints)
    has_manual_stops = len(norm_wps) > 2

    explicit_vehicle = vehicle is not None
    if vehicle is None:
        inferred_type = "bev" if (plug_at_stops and not refuel_at_stops) else "ice"
        vspec = build_vehicle_spec(segment="midsize_suv", vehicle_type=inferred_type)
    else:
        vspec = vehicle
        if plug_at_stops or refuel_at_stops:
            if vspec.vehicle_type == "bev":
                # Pure EVs auto-stop for electrical DC fast charging only
                plug_at_stops = True
                refuel_at_stops = False
            else:
                # PHEV, HEV, and ICE never auto-stop for electrical recharging; they stop for gasoline refueling
                plug_at_stops = False
                refuel_at_stops = True

    # A driver who sees that the next planned stop is out of reach stops sooner. Not when stops are switched off.
    may_add_stops = auto_vehicle_stops is not False and (plug_at_stops or refuel_at_stops)
    if auto_vehicle_stops is None:
        auto_vehicle_stops = (plug_at_stops or refuel_at_stops) and auto_stop_interval_km is None
    if not math.isfinite(float(stop_dwell_min)) or stop_dwell_min < 0.0:
        raise ValueError(f"stop_dwell_min must be a finite number of minutes >= 0, got {stop_dwell_min!r}.")

    # Enable realistic 9.5 hr daily driving cap automatically on cross-country routes unless explicitly disabled (<= 0)
    if max_daily_drive_hours is None and region.name == "us_cross_country":
        max_daily_drive_s: float | None = 9.5 * 3600.0
    elif max_daily_drive_hours is not None and max_daily_drive_hours > 0.0:
        max_daily_drive_s = float(max_daily_drive_hours) * 3600.0
    else:
        max_daily_drive_s = None

    if temp_model is None:
        corridor_pts = [(w.point.lat, w.point.lon) for w in norm_wps]
        temp_model = get_corridor_temperature_model(
            points=corridor_pts,
            mode=weather,
            reference_elevation_m=region.reference_elevation_m,
            seed=seed,
            cache_dir=cache_dir,
        )
    temp_model.prefetch_window(start_time, start_time + timedelta(days=5))

    finder = StationFinder(cache_dir=cache_dir, use_overpass=use_overpass)
    corridor = CorridorStations(cache_dir=cache_dir) if use_overpass else None
    station_by_wp_id: dict[str, StationRecord] = {}
    planned_hotel_refuel_ids: set[str] = set()
    # A driver who never plugs the car in does not do so at a hotel either
    if vspec.vehicle_type == "phev" and vspec.plug_in_cadence == "never":
        hotel_charge = False
    stop_kind: StationKind = (
        "both"
        if (plug_at_stops and refuel_at_stops)
        else ("ev_dc_fast" if plug_at_stops else ("fuel" if refuel_at_stops else "any"))
    )

    macro_legs = _group_macro_legs(norm_wps)

    events: list[TripEventRecord | SoakEventRecord] = []
    cycles: dict[str, DriveCycle] = {}
    stranded: dict[str, Any] | None = None
    cur_time = start_time
    event_idx = 0
    leg_idx = 0
    cur_ev_frac = 1.0 if vspec.usable_ev_kwh > 0.0 else 0.0
    cur_fuel_frac = 1.0 if vspec.usable_fuel_gal > 0.0 else 0.0
    cur_pack_temp_c_rt: float | None = None
    last_soak_plugged_rt: bool = False
    prior_soak_min_rt: float = 480.0
    last_elev_m = float(region.reference_elevation_m)
    daily_drive_s = 0.0
    miles_since_refuel = 0.0
    visited_waypoint_ids: list[str] = [norm_wps[0].point.id]

    prog = get_active_progress()
    n_macros = max(1, len(macro_legs))
    snapped_start: GeoPoint | None = None  # where the previous leg really ended, when its stop was snapped

    for m_idx, (m_start, m_vias, m_end_stop) in enumerate(macro_legs):
        if snapped_start is not None:
            # Leave from the station the vehicle is parked at, not from the waypoint it was snapped from
            m_start = snapped_start
            snapped_start = None
        macro_lo = 5.0 + 90.0 * (m_idx / n_macros)
        macro_hi = 5.0 + 90.0 * ((m_idx + 1) / n_macros)
        if prog is not None:
            prog.report(macro_lo, f"Planning route segment {m_idx + 1}/{n_macros}…", force=True)

        is_final_macro = m_idx == len(macro_legs) - 1

        # Optionally snap manual intermediate stops (when mode is auto/charge/refuel)
        resolved_end_stop = m_end_stop
        if not is_final_macro and snap_stops and m_end_stop.mode in ("auto", "charge", "refuel", "charge_and_refuel"):
            snap_k: StationKind = (
                ("ev_l2" if vspec.vehicle_type == "phev" else "ev_dc_fast")
                if m_end_stop.mode == "charge"
                else ("fuel" if m_end_stop.mode == "refuel" else ("both" if m_end_stop.mode == "charge_and_refuel" else stop_kind))
            )
            # Only an electric car fast-charges: for the others the plug says nothing about where they can stop
            gp_s, st_s = finder.snap_waypoint(
                m_end_stop.point, kind=snap_k, max_radius_km=15.0,
                usable=lambda st: vspec.vehicle_type != "bev" or _can_charge_at(vspec, st),
            )
            if st_s is not None and (snap_k != "ev_l2" or _fits_level2(vspec, st_s)):
                station_by_wp_id[gp_s.id] = st_s
                resolved_end_stop = m_end_stop.model_copy(update={"point": gp_s})
                snapped_start = gp_s

        # Expand this macro-leg with automatic corridor/range/hotel stops if needed
        macro_chain = [m_start, *m_vias, resolved_end_stop.point]
        auto_mids: list[WaypointStop] = []
        auto_route_m: list[float] | None = None
        base_route: Route | None = None
        if auto_stop_interval_km and auto_stop_interval_km > 0.0:
            base_route = route_provider.route_through(macro_chain, region, rng=rng)
            discovered = finder.plan_corridor_stops(
                base_route, stop_interval_km=auto_stop_interval_km, kind=stop_kind, corridor=corridor,
                usable=lambda st: _can_charge_at(vspec, st),
            )
            for st in discovered:
                gp = st.to_geopoint()
                if st.source == "generic":
                    gp = gp.model_copy(update={"id": f"{gp.id}_{m_idx + 1}"})  # unique across route segments
                else:
                    station_by_wp_id[gp.id] = st
                auto_mids.append(WaypointStop(point=gp, dwell_min=None, mode="auto"))
        elif auto_vehicle_stops:
            plan_rep = prog.subrange(macro_lo, macro_lo + 0.25 * (macro_hi - macro_lo)) if prog is not None else None
            if plan_rep is not None:
                plan_rep.report(10.0, f"Checking range & station stops ({m_idx + 1}/{n_macros})…", force=True)
            # An EV that will not charge at the stop this part ends at (a park stop, say, where there may be no
            # charger for many miles) has to arrive with enough for the way on to the next charger. Planned
            # part by part, a truck with a trailer reached Death Valley on 37% and ran out 62 km after it.
            after_end_km = 0.0
            end_mode = resolved_end_stop.mode
            charges_at_end = (hotel_charge if end_mode == "hotel" else end_mode in ("charge", "charge_and_refuel")) or (
                end_mode == "auto" and plug_at_stops
            )
            if not is_final_macro and corridor is not None and vspec.vehicle_type == "bev" and not charges_at_end:
                _, next_vias, next_end = macro_legs[m_idx + 1]
                after_end_km = _km_to_first_charger(
                    [resolved_end_stop.point, *next_vias, next_end.point], region, route_provider, vspec, corridor
                )
            with activate_progress(plan_rep):
                planned_mids, planned_stations, auto_route_m, base_route, planned_refuels = _plan_vehicle_road_trip_stops(
                    leg_points=macro_chain,
                    region=region,
                    route_provider=route_provider,
                    vehicle=vspec,
                    style_obj=style_obj,
                    start_time=cur_time,
                    temp_model=temp_model,
                    grade_load_factor=grade_load_factor,
                    weather_condition=weather_condition,
                    finder=finder,
                    rng=rng,
                    init_ev_frac=cur_ev_frac,
                    init_miles_since_refuel=miles_since_refuel,
                    daily_drive_s=daily_drive_s,
                    max_daily_drive_s=max_daily_drive_s,
                    id_offset=leg_idx,
                    trailer_weight_lbs=trailer_weight_lbs,
                    trailer_type=trailer_type,
                    init_fuel_frac=cur_fuel_frac,
                    hotel_charge=hotel_charge,
                    default_stop_charger_kw=default_stop_charger_kw,
                    corridor=corridor,
                    ends_at_bed=is_final_macro or resolved_end_stop.mode == "hotel",
                    after_end_km=after_end_km,
                )
            station_by_wp_id.update(planned_stations)
            planned_hotel_refuel_ids.update(planned_refuels)
            auto_mids = planned_mids

        # Build sub-legs inside this macro-leg, preserving any user pass-through (`via`) waypoints
        sub_legs = _split_leg_at_stops(
            chain=macro_chain,
            end_stop=resolved_end_stop,
            is_trip_end=is_final_macro,
            end_origin="manual",
            stops=auto_mids,
            stop_route_m=auto_route_m,
            base_route=base_route,
            route_provider=route_provider,
            region=region,
        )

        sub_start = macro_lo + (0.25 * (macro_hi - macro_lo) if auto_vehicle_stops else 0.08 * (macro_hi - macro_lo))
        replans: dict[int, int] = {}  # times each sub-leg was planned again during the drive
        max_sub_legs = 3 * len(sub_legs) + 12  # added stops are legs of their own, so this ends any chain of them
        s_idx = -1
        while s_idx + 1 < len(sub_legs):
            s_idx += 1
            sub_pts, stop_spec, is_trip_end, stop_origin = sub_legs[s_idx]
            n_subs = len(sub_legs)
            leg_idx += 1
            sub_lo = sub_start + (macro_hi - sub_start) * (s_idx / n_subs)
            sub_hi = sub_start + (macro_hi - sub_start) * ((s_idx + 1) / n_subs)
            if prog is not None:
                prog.report(sub_lo, f"Routing & synthesizing leg {leg_idx}…", force=True)
            # Two consecutive stops can resolve to the same road-network node (e.g. a hotel and the charger next
            # door). There is nothing to drive between them, so skip straight to the stop instead of failing.
            route: Route | None
            try:
                route = route_provider.route_through(sub_pts, region, rng=rng)
            except ValueError as exc:
                if "snapped to the same node" not in str(exc):
                    raise
                route = None
                leg_idx -= 1
            if route is None:
                visited_waypoint_ids.append(stop_spec.point.id)
            else:
                trip_id = f"rt_leg{leg_idx:02d}"
                leg_rep = prog.subrange(sub_lo + 0.15 * (sub_hi - sub_lo), sub_hi) if prog is not None else None
                with activate_progress(leg_rep):
                    cycle = _synthesize_checked_cycle(
                        "road-trip leg",
                        route=route,
                        trip_id=trip_id,
                        start_time=cur_time,
                        style=style_obj,
                        traffic=traffic,
                        temp_model=temp_model,
                        dt_out_s=dt_s,
                        rng=rng,
                        bottlenecks=region.bottlenecks,
                        grade_load_factor=grade_load_factor,
                        trailer_weight_lbs=trailer_weight_lbs,
                        trailer_type=trailer_type,
                        weather_condition=weather_condition,
                        vehicle=vspec,
                        init_ev_frac=cur_ev_frac,
                        init_fuel_frac=cur_fuel_frac,
                        prior_soak_min=prior_soak_min_rt,
                        init_pack_temp_c=cur_pack_temp_c_rt,
                        prior_plugged_in=last_soak_plugged_rt,
                        disruptions=disruptions,
                    )

                # The plan for a long trip is made before leaving, from a forecast. When this leg would use up
                # the battery (or tank), or bring a pure EV in below the 5% the plan itself keeps, plan it again
                # from the energy and conditions the vehicle really has now, and stop on the way. The road
                # condition is the one this leg really had: with "auto" and no weather history it is a draw,
                # and a second draw of ice (slow, so little energy) for a dry, fast road found no stop needed.
                runs_low = bool(cycle.metadata.get("stopped_on_empty")) or (
                    vspec.vehicle_type == "bev" and float(cycle.metadata.get("end_ev_frac", 1.0)) < 0.05
                )
                if runs_low and may_add_stops and replans.get(s_idx, 0) < 2 and len(sub_legs) < max_sub_legs:
                    extra, extra_stations, extra_m, extra_route, _ = _plan_vehicle_road_trip_stops(
                        leg_points=sub_pts,
                        region=region,
                        route_provider=route_provider,
                        vehicle=vspec,
                        style_obj=style_obj,
                        start_time=cur_time,
                        temp_model=temp_model,
                        grade_load_factor=grade_load_factor,
                        weather_condition=str(cycle.metadata.get("weather_condition") or "") or weather_condition,
                        finder=finder,
                        rng=rng,
                        init_ev_frac=cur_ev_frac,
                        init_miles_since_refuel=miles_since_refuel,
                        id_offset=leg_idx,
                        trailer_weight_lbs=trailer_weight_lbs,
                        trailer_type=trailer_type,
                        init_fuel_frac=cur_fuel_frac,
                        hotel_charge=hotel_charge,
                        default_stop_charger_kw=default_stop_charger_kw,
                        min_route_mi=15.0,
                        init_pack_temp_c=cur_pack_temp_c_rt,
                        prior_plugged_in=last_soak_plugged_rt,
                        prior_soak_min=prior_soak_min_rt,
                        corridor=corridor,
                    )
                    if extra:
                        extra, extra_stations = _with_unique_stop_ids(extra, extra_stations, f"added_stop_{leg_idx}_{replans.get(s_idx, 0) + 1}")
                        station_by_wp_id.update(extra_stations)
                        parts = _split_leg_at_stops(
                            chain=sub_pts,
                            end_stop=stop_spec,
                            is_trip_end=is_trip_end,
                            end_origin=stop_origin,
                            stops=extra,
                            stop_route_m=extra_m,
                            base_route=extra_route,
                            route_provider=route_provider,
                            region=region,
                        )
                        sub_legs[s_idx : s_idx + 1] = parts
                        replans[s_idx] = replans.get(s_idx, 0) + 1
                        leg_idx -= 1
                        s_idx -= 1
                        continue

                end_time = cur_time + timedelta(seconds=cycle.duration_s)
                metrics = cycle.summary_metrics()
                cycles[trip_id] = cycle
                day_index = max(0, (cur_time.date() - start_time.date()).days)

                cur_ev_frac = float(cycle.metadata.get("end_ev_frac", cur_ev_frac))
                cur_fuel_frac = float(cycle.metadata.get("end_fuel_frac", cur_fuel_frac))
                if "pack_temp_end_c" in cycle.metadata:
                    cur_pack_temp_c_rt = float(cycle.metadata["pack_temp_end_c"])
                last_soak_plugged_rt = False
                if cycle.elevation_m is not None and len(cycle.elevation_m):
                    last_elev_m = float(cycle.elevation_m[-1])
                daily_drive_s += cycle.duration_s - 60.0 * cycle.ferry_km_and_min()[1]  # a crossing is a rest
                miles_since_refuel += metrics["distance_km"] * 1000.0 * M_TO_MI
                depletion_gt = _depletion_ground_truth(cycle)
                if depletion_gt:
                    # Out of battery/fuel before the next stop: the vehicle is stranded on the shoulder, so the
                    # road trip ends here rather than resuming from a waypoint it never reached.
                    stranded = {"trip_id": trip_id, "intended_destination_id": sub_pts[-1].id, **depletion_gt}
                else:
                    visited_waypoint_ids.append(stop_spec.point.id)

                events.append(
                    TripEventRecord(
                        event_index=event_idx,
                        day_index=day_index,
                        trip_id=trip_id,
                        start_time=cur_time,
                        end_time=end_time,
                        duration_s=round(cycle.duration_s, 2),
                        distance_km=metrics["distance_km"],
                        summary_metrics=metrics,
                        ground_truth={
                            "origin_id": sub_pts[0].id,
                            "destination_id": sub_pts[-1].id,
                            "via_ids": [p.id for p in sub_pts[1:-1]],
                            "purpose": f"road_trip_leg_{leg_idx}",
                            "route_provider": route.provider,
                            "driving_style": style_obj.name,
                            "driving_tier": style_obj.tier,
                            "aggressiveness_z": style_obj.aggressiveness_z,
                            "grade_load_factor": grade_load_factor,
                            "weather_condition": cycle.metadata["weather_condition"],
                            "road_friction_mu": cycle.metadata["road_friction_mu"],
                            "cold_soak_active": cycle.metadata["cold_soak_active"],
                            "elev_min_m": cycle.metadata["elev_min_m"],
                            "elev_max_m": cycle.metadata["elev_max_m"],
                            "elevation_gain_m": cycle.metadata["elevation_gain_m"],
                            "elevation_loss_m": cycle.metadata["elevation_loss_m"],
                            "traffic_profile": cycle.metadata["traffic_profile"],
                            "congestion_mean": cycle.metadata["congestion_mean"],
                            "congestion_max": cycle.metadata["congestion_max"],
                            "disruptions": cycle.metadata["disruptions"],
                            "idm_active_share": cycle.metadata["idm_active_share"],
                            "vehicle_segment": vspec.segment,
                            "vehicle_type": vspec.vehicle_type,
                            "trip_ev_kwh": cycle.metadata.get("trip_ev_kwh", 0.0),
                            "trip_fuel_gal": cycle.metadata.get("trip_fuel_gal", 0.0),
                            "trip_regen_kwh": cycle.metadata.get("trip_regen_kwh", 0.0),
                            "end_range_mi": cycle.metadata.get("end_range_mi", 0.0),
                            **depletion_gt,
                        },
                    )
                )
                event_idx += 1
                cur_time = end_time

            if stranded is not None:
                break
            if is_trip_end:
                continue
            if route is None and stop_origin != "manual" and stop_spec.mode == "charge" and vspec.vehicle_type == "bev":
                # A charge planned for the morning at the very spot of the night's stop. The plan counts 8.5
                # hours of the hotel's charger; after a longer night the battery is as full as this charge
                # would make it, and there is nothing to stop for.
                kw_here = _stop_base_charger_kw(stop_spec, station_by_wp_id.get(stop_spec.point.id), default_stop_charger_kw)
                if cur_ev_frac >= _stop_target_soc(kw_here) - 0.02:
                    continue

            # Resolve intermediate stop mode, power, and dwell duration
            dest_pt = stop_spec.point
            snapped = station_by_wp_id.get(dest_pt.id)
            eff_mode = stop_spec.mode
            amb_now_rt = temp_model.temperature_at(cur_time, elevation_m=last_elev_m, lat=dest_pt.lat, lon=dest_pt.lon)
            pack_t_before_rt = cur_pack_temp_c_rt if cur_pack_temp_c_rt is not None else amb_now_rt

            # A stop reached after the daily driving cap becomes the overnight stop, unless the user spelled
            # it out: a manual stop given a mode or a dwell is kept as asked (a 10-minute 'park' stays a
            # 10-minute park) and the cap carries on to the next stop that can be the overnight one.
            user_defined_stop = stop_origin == "manual" and (stop_spec.mode != "auto" or stop_spec.dwell_min is not None)
            if (
                eff_mode != "hotel"
                and not user_defined_stop
                and max_daily_drive_s is not None
                and daily_drive_s >= max_daily_drive_s
            ):
                eff_mode = "hotel"

            if eff_mode == "hotel":
                plugged = bool(hotel_charge and vspec.vehicle_type in ("bev", "phev") and vspec.usable_ev_kwh > 0.0)
                at_level2 = snapped is not None and snapped.station_type == "ev_l2"
                if vspec.vehicle_type == "phev" and corridor is not None and stop_origin != "manual":
                    plugged = plugged and at_level2  # a plug-in hybrid can do without: no charger there, no charging
                # ICE/Hybrid/PHEV travelers top off fuel at/near overnight hotel when tank is down, and always
                # where the stop plan counted on it. A hotel found by its Level 2 charger has no pumps.
                refueled_here = not at_level2 and (
                    _hotel_refuels(vspec, miles_since_refuel, cur_fuel_frac)
                    or (dest_pt.id in planned_hotel_refuel_ids and vspec.usable_fuel_gal > 0.0)
                )
                charger_kw = float(stop_spec.charger_kw or (7.2 if plugged else 0.0))
                if stop_spec.mode != "hotel":
                    # A charge/refuel stop that became the overnight stop still does what it was planned for:
                    # the range plan depends on that energy even when hotels themselves offer no charging.
                    can_plug = vspec.vehicle_type in ("bev", "phev") and vspec.usable_ev_kwh > 0.0
                    can_fuel = vspec.vehicle_type in ("ice", "hybrid", "phev") and vspec.usable_fuel_gal > 0.0
                    was_charge = stop_spec.mode in ("charge", "charge_and_refuel") or (
                        stop_spec.mode == "auto" and vspec.vehicle_type == "bev" and plug_at_stops
                    )
                    was_refuel = stop_spec.mode in ("refuel", "charge_and_refuel") or (
                        stop_spec.mode == "auto" and vspec.vehicle_type != "bev" and refuel_at_stops
                    )
                    if was_charge and can_plug and not plugged:
                        plugged = True
                        charger_kw = _stop_base_charger_kw(stop_spec, snapped, default_stop_charger_kw)
                    if was_refuel and can_fuel:
                        refueled_here = True
                if stop_spec.dwell_min is not None and stop_spec.dwell_min > 0.0:
                    dwell_s = float(stop_spec.dwell_min) * 60.0
                else:
                    # Sleep until the next morning, ~07:30-08:30, and at least 8.5 hr. The stay is not capped:
                    # cutting it at 13 hr sent a driver who checked in at midday back out at midnight, and
                    # every later check-out drifted further into the night.
                    next_morning = (cur_time + timedelta(days=1)).replace(
                        hour=7, minute=int(rng.integers(30, 59)), second=0, microsecond=0
                    )
                    if cur_time.hour < 4:
                        next_morning = cur_time.replace(hour=8, minute=0, second=0, microsecond=0)
                    dwell_s = max(8.5 * 3600.0, (next_morning - cur_time).total_seconds())
                stop_type: Literal["park", "charge", "refuel", "charge_and_refuel", "hotel"] = "hotel"
                target_soc = _stop_target_soc(charger_kw)  # a night beside a fast charger ends at 85% like any other session
                daily_drive_s = 0.0
            else:
                base_chg_kw = _stop_base_charger_kw(stop_spec, snapped, default_stop_charger_kw)
                if vspec.vehicle_type == "phev":
                    base_chg_kw = min(base_chg_kw, _PHEV_MAX_CHARGE_KW)
                if eff_mode == "park":
                    plugged, refueled_here, charger_kw = False, False, 0.0
                elif eff_mode == "charge":
                    can_plug = vspec.vehicle_type in ("bev", "phev") and vspec.usable_ev_kwh > 0.0
                    plugged, refueled_here, charger_kw = (can_plug and base_chg_kw > 0.0), False, (base_chg_kw if can_plug else 0.0)
                elif eff_mode == "refuel":
                    can_fuel = vspec.vehicle_type in ("ice", "hybrid", "phev") and vspec.usable_fuel_gal > 0.0
                    plugged, refueled_here, charger_kw = False, can_fuel, 0.0
                elif eff_mode == "charge_and_refuel":
                    can_plug = vspec.vehicle_type in ("bev", "phev") and vspec.usable_ev_kwh > 0.0
                    can_fuel = vspec.vehicle_type in ("ice", "hybrid", "phev") and vspec.usable_fuel_gal > 0.0
                    plugged, refueled_here, charger_kw = (can_plug and base_chg_kw > 0.0), can_fuel, (base_chg_kw if can_plug else 0.0)
                else:  # "auto": only pure BEVs auto-stop to charge; PHEV/HEV/ICE auto-stop for gasoline refueling
                    plugged = bool(vspec.vehicle_type == "bev" and plug_at_stops and base_chg_kw > 0.0)
                    refueled_here = bool(vspec.vehicle_type in ("ice", "hybrid", "phev") and refuel_at_stops)
                    charger_kw = base_chg_kw if plugged else 0.0

                if stop_spec.dwell_min is not None:
                    dwell_s = max(60.0, float(stop_spec.dwell_min) * 60.0)
                elif stop_dwell_min <= 0.0 and stop_origin == "manual":
                    # Driven straight through: the next leg follows this one with no soak between them
                    prior_soak_min_rt = 0.0
                    continue
                elif (explicit_vehicle or eff_mode == "refuel") and refueled_here and not plugged:
                    dwell_s = float(rng.uniform(360.0, 600.0))
                elif (explicit_vehicle or eff_mode == "charge") and plugged and vspec.usable_ev_kwh > 0.0:
                    dwell_s = _dc_charge_dwell_s(vspec, cur_ev_frac, charger_kw, stop_spec.charge_until, pack_t_before_rt, amb_now_rt)
                else:
                    dwell_s = max(300.0, float(rng.normal(stop_dwell_min, min(4.0, stop_dwell_min * 0.15))) * 60.0)

                if plugged and refueled_here:
                    stop_type = "charge_and_refuel"
                elif plugged:
                    stop_type = "charge"
                elif refueled_here:
                    stop_type = "refuel"
                else:
                    stop_type = "park"
                target_soc = _stop_target_soc(charger_kw)

            soak_end = cur_time + timedelta(seconds=dwell_s)
            start_en = _combined_energy_pct(vspec, cur_ev_frac, cur_fuel_frac)
            start_rng = _nominal_remaining_range_mi(vspec, cur_ev_frac, cur_fuel_frac)
            chg_stats: dict[str, Any] = {
                "charge_active_s": 0.0,
                "energy_added_kwh": 0.0,
                "energy_pct_start": round(start_en, 2),
                "energy_pct_end": round(start_en, 2),
                "range_mi_start": round(start_rng, 1),
                "range_mi_end": round(start_rng, 1),
            }
            if plugged and vspec.usable_ev_kwh > 0.0:
                cur_ev_frac, chg_stats = _apply_charge_soak(
                    vehicle=vspec,
                    cur_ev_frac=cur_ev_frac,
                    cur_fuel_frac=cur_fuel_frac,
                    soak_dur_s=dwell_s,
                    plugged=True,
                    charger_kw=charger_kw,
                    target_soc=target_soc,
                    pack_temp_c=pack_t_before_rt,
                    ambient_c=amb_now_rt,
                )
            if refueled_here and vspec.usable_fuel_gal > 0.0:
                cur_fuel_frac = 1.0
                miles_since_refuel = 0.0
                chg_stats["energy_pct_end"] = round(_combined_energy_pct(vspec, cur_ev_frac, cur_fuel_frac), 2)
                chg_stats["range_mi_end"] = round(_nominal_remaining_range_mi(vspec, cur_ev_frac, cur_fuel_frac), 1)

            stop_gt: dict[str, object] = {
                "location_id": dest_pt.id,
                "location_name": dest_pt.name,
                "location_type": dest_pt.location_type,
                "lat": dest_pt.lat,
                "lon": dest_pt.lon,
                "purpose": "overnight_hotel" if stop_type == "hotel" else "road_trip_stop",
                "stop_origin": stop_origin,
                "elevation_m": round(last_elev_m, 1),
                **chg_stats,
            }
            if snapped is not None:
                stop_gt.update(
                    {
                        "station_id": snapped.id,
                        "station_name": snapped.name,
                        "station_brand": snapped.brand,
                        "station_type": snapped.station_type,
                        "station_plugs": snapped.plugs,
                        "station_source": snapped.source,
                        "station_detour_km": snapped.detour_km,
                    }
                )
            amb_s_rt, amb_e_rt, amb_soak_rt, amb_profile_rt = _soak_ambient(
                temp_model, cur_time, dwell_s, last_elev_m, dest_pt.lat, dest_pt.lon, vspec.vehicle_type
            )
            stop_gt.update(amb_profile_rt)
            cur_pack_temp_c_rt = soak_battery_pack_temp_c(
                pack_t_before_rt,
                amb_soak_rt,
                soak_min=dwell_s / 60.0,
                vehicle_type=vspec.vehicle_type,
                plugged_in=plugged,
                charger_kw=charger_kw if plugged else 0.0,
            )
            last_soak_plugged_rt = bool(plugged)
            prior_soak_min_rt = max(1.0, dwell_s / 60.0)
            stop_gt["pack_temp_start_c"] = round(float(pack_t_before_rt), 1)
            stop_gt["pack_temp_end_c"] = round(float(cur_pack_temp_c_rt), 1)
            events.append(
                SoakEventRecord(
                    event_index=event_idx,
                    day_index=max(0, (cur_time.date() - start_time.date()).days),
                    start_time=cur_time,
                    end_time=soak_end,
                    duration_s=round(dwell_s, 1),
                    stop_type=stop_type,
                    plugged_in=plugged,
                    charger_kw=charger_kw if plugged else 0.0,
                    refueled=refueled_here,
                    ambient_temp_start_c=amb_s_rt,
                    ambient_temp_end_c=amb_e_rt,
                    ground_truth=stop_gt,
                )
            )
            event_idx += 1
            cur_time = soak_end

        if stranded is not None:
            break

    total_days = max(1, (cur_time.date() - start_time.date()).days + 1)
    manifest = ScheduleManifest(
        region=region.name,
        seed=seed,
        days=total_days,
        start_time=start_time,
        dt_s=dt_s,
        grade_unit=grade_unit,
        events=events,
        ground_truth={
            "mode": "road_trip",
            "completed": stranded is None,
            "stranded": stranded,
            "waypoints": visited_waypoint_ids,
            "snapped_stations": [st.model_dump() for st in {st.id: st for st in station_by_wp_id.values()}.values()],
            "station_search": {
                "live": corridor is not None,
                "list_dates": list_dates() if corridor is not None else {},
                "complete": corridor is not None and not corridor.incomplete,
                "no_charger_in_reach": corridor is not None and corridor.gaps > 0 and stranded is not None,
                "partial_list": corridor is not None and corridor.partial_list,
            },
            "route_provider": route_provider.provider_name,
            "weather": temp_model.effective_source,
            "weather_requested": weather,
            "weather_fallback_used": bool(temp_model.used_fallback),
            "elevation_fallback_used": any(c.metadata.get("elevation_substitute") for c in cycles.values()),
            "weather_condition": weather_condition.name if isinstance(weather_condition, WeatherCondition) else weather_condition,
            "driving_style": style_obj.name,
            "cruise_over_mph": cruise_over_mph,
            "passing_boost_mph": passing_boost_mph,
            "disruptions": disruptions,
            "grade_load_factor": grade_load_factor,
            "max_daily_drive_hours": round(max_daily_drive_s / 3600.0, 2) if max_daily_drive_s else None,
            "vehicle": vspec.model_dump(),
        },
    )
    return GeneratedSchedule(manifest=manifest, cycles=cycles)


def _depletion_ground_truth(cycle: DriveCycle) -> dict[str, Any]:
    """Describe a trip that ran out of battery/fuel before its destination (empty dict when it arrived)."""
    if not cycle.metadata.get("stopped_on_empty"):
        return {}
    info: dict[str, Any] = {
        "stopped_on_empty": True,
        "reached_destination": False,
        "planned_route_km": round(float(cycle.metadata.get("route_distance_m", 0.0)) / 1000.0, 3),
        "driven_km": round(cycle.distance_m / 1000.0, 3),
        "energy_shortfall_kwh": cycle.metadata.get("energy_shortfall_kwh", 0.0),
        "fuel_shortfall_gal": cycle.metadata.get("fuel_shortfall_gal", 0.0),
    }
    if cycle.lat is not None and cycle.lon is not None and len(cycle.lat):
        info["stopped_lat"] = round(float(cycle.lat[-1]), 6)
        info["stopped_lon"] = round(float(cycle.lon[-1]), 6)
    return info


def _compatible_personas_for_region(region: RegionSpec) -> list[str]:
    """Return built-in personas whose anchors all exist in `region`."""
    compatible: list[str] = []
    for name, per in PERSONAS.items():
        needed = [per.home_id, per.work_id, *per.errand_ids, *per.road_trip_legs]
        if per.shift_work_id:
            needed.append(per.shift_work_id)
        if all(aid in region.anchors for aid in needed):
            compatible.append(name)
    return compatible


_FLEET_WORKER_CTX: dict[str, Any] = {}


def _hold_map_library_open() -> None:
    """Keep PROJ's database in use by this thread while it starts worker processes.

    Street-graph routing loads PROJ (through pyproj). When the thread that used it ends, PROJ still has its
    SQLite database open but nothing uses it any more, and its handler for new processes then closes that
    database inside each child before the child's own program starts. On macOS that crashes the child, and the
    next fleet run in the app waited for it for ever. A database in use by a live thread is left alone.
    """
    if "pyproj" not in sys.modules:
        return
    try:
        from pyproj import CRS

        CRS.from_epsg(4326)
    except Exception:
        pass  # the pool falls back to one process if its workers cannot start


def _fleet_worker_init_from_file(path: str) -> None:
    """Load the shared fleet context from a file written by the parent process."""
    with open(path, "rb") as fh:
        _fleet_worker_init(*pickle.load(fh))


def _fleet_worker_init(
    region: RegionSpec,
    cached_provider: CachedRouteProvider,
    temp_model: TemperatureModel,
    fleet_start: datetime,
    days: int,
    weather: str | None,
    weather_condition: WeatherCondition | str,
    dt_s: float,
    grade_unit: Literal["percent", "fraction"],
    cache_dir: str,
    max_cruise_over_mph: float | None = None,
    max_passing_boost_mph: float | None = None,
    disruptions: str = "typical",
) -> None:
    """Initialize shared read-only fleet context once per worker process."""
    _FLEET_WORKER_CTX.clear()
    _FLEET_WORKER_CTX.update(
        {
            "region": region,
            "route_provider": cached_provider,
            "temp_model": temp_model,
            "fleet_start": fleet_start,
            "days": days,
            "weather": weather,
            "weather_condition": weather_condition,
            "dt_s": dt_s,
            "grade_unit": grade_unit,
            "cache_dir": cache_dir,
            "max_cruise_over_mph": max_cruise_over_mph,
            "max_passing_boost_mph": max_passing_boost_mph,
            "disruptions": disruptions,
        }
    )


def _fleet_worker_exec(
    task: tuple[int, str, PersonaSpec, DrivingStyle, VehicleSpec | None, float, int],
) -> tuple[int, str, GeneratedSchedule | None, BaseException | None, str]:
    """Execute one driver's full multi-day schedule inside a worker process.

    Returns `(index, driver_id, schedule, None, "")`, or `(index, driver_id, None, error, traceback)` when
    the simulation itself raised, so the parent can tell that from the pool being unable to run.
    """
    idx, driver_id, persona_obj, style_obj, driver_vehicle, driver_load, driver_seed = task
    try:
        return idx, driver_id, _fleet_worker_schedule(task), None, ""
    except Exception as exc:
        return idx, driver_id, None, exc, traceback.format_exc()


def _fleet_worker_schedule(
    task: tuple[int, str, PersonaSpec, DrivingStyle, VehicleSpec | None, float, int],
) -> GeneratedSchedule:
    idx, driver_id, persona_obj, style_obj, driver_vehicle, driver_load, driver_seed = task
    ctx = _FLEET_WORKER_CTX
    return generate_schedule(
        region=ctx["region"],
        route_provider=ctx["route_provider"],
        persona=persona_obj,
        days=ctx["days"],
        start_date=ctx["fleet_start"],
        weather=ctx["weather"],
        weather_condition=ctx["weather_condition"],
        temp_model=ctx["temp_model"],
        driving_style_override=style_obj,
        style_is_baseline=True,
        max_cruise_over_mph=ctx.get("max_cruise_over_mph"),
        max_passing_boost_mph=ctx.get("max_passing_boost_mph"),
        disruptions=ctx.get("disruptions", "typical"),
        grade_load_factor=driver_load,
        vehicle=driver_vehicle,
        dt_s=ctx["dt_s"],
        grade_unit=ctx["grade_unit"],
        seed=driver_seed,
        cache_dir=ctx["cache_dir"],
    )


def _collect_fleet_route_pairs(
    personas_list: list[PersonaSpec],
    region: RegionSpec,
) -> list[tuple[str, str]]:
    """Collect every unique directed (orig_id, dest_id) pair reachable by any driver in the fleet."""
    pairs: set[tuple[str, str]] = set()
    anchors = region.anchors

    def _add(a: str | None, b: str | None) -> None:
        if a and b and a != b and a in anchors and b in anchors:
            pairs.add((a, b))

    for per in personas_list:
        h = per.home_id
        works = [per.work_id] + ([per.shift_work_id] if per.shift_work_id else [])
        for w in works:
            _add(h, w)
            _add(w, h)
        for e in per.errand_ids:
            _add(h, e)
            _add(e, h)
            for w in works:
                _add(w, e)
            for e2 in per.errand_ids:
                _add(e, e2)
        if per.road_trip_legs:
            prev = h
            for leg_id in per.road_trip_legs:
                _add(prev, leg_id)
                prev = leg_id
            _add(prev, h)
    return sorted(pairs)


def generate_fleet(
    region: RegionSpec,
    route_provider: RouteProvider,
    n_drivers: int = 10,
    days: int = 7,
    personas: list[str] | None = None,
    archetype_mix: dict[str, float] | None = None,
    plug_in_mix: dict[str, float] | None = None,
    driver_anchors: list[dict[str, object]] | None = None,
    start_date: datetime | None = None,
    weather: str | None = None,
    weather_condition: WeatherCondition | str = "dry",
    towing_share: float = 0.0,
    max_cruise_over_mph: float | None = None,
    max_passing_boost_mph: float | None = None,
    disruptions: str = "typical",
    vehicle: VehicleSpec | None = None,
    dt_s: float = 0.05,
    grade_unit: Literal["percent", "fraction"] = "percent",
    seed: int = 83,
    cache_dir: str = "cache",
    workers: int | None = None,
) -> GeneratedFleet:
    """Generate a multi-driver synthetic customer fleet sampled from the 25/55/20% behavior mix.

    Pre-routes all unique anchor pairs once (deduplicated across drivers & days) and executes
    driver schedules across multiple CPU cores via ProcessPoolExecutor when `n_drivers >= 4`.
    Deterministic: identical `seed` produces identical schedules regardless of worker count.

    `max_cruise_over_mph` and `max_passing_boost_mph` cap how fast any driver of the fleet cruises over the
    limit and speeds up to pass. Drivers who are slower anyway keep their own speeds, and the mix of calm,
    moderate and aggressive drivers is drawn as before.

    `disruptions`: "typical" for crashes, breakdowns and roadworks on expressways at typical rates, or "none".
    Every driver meets the same roadworks; crashes and breakdowns are drawn for each trip.
    """
    if n_drivers < 1:
        raise ValueError("n_drivers must be >= 1")
    with_speed_settings(get_driving_style("moderate"), max_cruise_over_mph, max_passing_boost_mph, as_cap=True)  # refuse a bad value now
    if personas:
        for p_name in personas:
            p_obj = get_persona(p_name)
            needed = [p_obj.home_id, p_obj.work_id, *p_obj.errand_ids, *p_obj.road_trip_legs]
            if p_obj.shift_work_id:
                needed.append(p_obj.shift_work_id)
            missing = [aid for aid in needed if aid not in region.anchors]
            if missing:
                compatible = _compatible_personas_for_region(region)
                raise ValueError(
                    f"Persona {p_obj.name!r} is incompatible with region {region.name!r}: "
                    f"missing anchor(s) {', '.join(missing)}. "
                    f"Compatible personas for {region.name!r}: {', '.join(compatible) or 'none'}."
                )
    pool = personas or _compatible_personas_for_region(region)
    if not pool and not driver_anchors:
        raise ValueError(f"No built-in personas compatible with region {region.name!r}")
    if not pool and driver_anchors and len(driver_anchors) < n_drivers:
        # The drivers past the end of the list would be drawn from the region's personas, and there are none
        raise ValueError(
            f"driver_anchors describes {len(driver_anchors)} driver(s) but n_drivers is {n_drivers}, and region "
            f"{region.name!r} has no built-in personas to fill the rest. Give one entry per driver."
        )

    rng = np.random.default_rng(seed)
    # Towing has its own random stream, so changing `towing_share` changes who tows and nothing else:
    # the same seed gives the same drivers, styles, personas and vehicles with or without towing.
    tow_rng = np.random.default_rng([abs(int(seed)), 0x70A1])
    fleet_start = (start_date or datetime(2026, 4, 6)).replace(hour=0, minute=0, second=0, microsecond=0)
    center_lat = 0.5 * (region.south + region.north)
    center_lon = 0.5 * (region.west + region.east)
    fleet_temp_model = get_temperature_model(
        mode=weather or "climatology",
        reference_elevation_m=region.reference_elevation_m,
        seed=seed,
        lat=center_lat,
        lon=center_lon,
        cache_dir=cache_dir,
    )
    # Single batch prefetch for the entire fleet window (at most 1 NASA POWER HTTP request for up to 200 drivers!)
    fleet_temp_model.prefetch_window(fleet_start, fleet_start + timedelta(days=days + 1))
    arch_defaults = {k: float(v["default_pct"]) for k, v in FLEET_ARCHETYPES.items()}
    tier_counts = {"calm": 0, "moderate": 0, "aggressive": 0}
    archetype_counts: dict[str, int] = {}
    cadence_counts: dict[str, int] = {}

    prog_fleet = get_active_progress()

    # Phase 1: Sample all driver specifications upfront deterministically (independent of worker count)
    driver_specs: list[dict[str, Any]] = []
    for idx in range(1, n_drivers + 1):
        driver_id = f"driver_{idx:03d}"
        style_obj = sample_driver_style(rng)
        tier_counts[style_obj.tier] += 1
        driver_seed = int(rng.integers(0, 2**31 - 1))
        tow_draw = float(tow_rng.random())
        tow_load = round(float(tow_rng.uniform(1.35, 2.0)), 2)
        driver_load = tow_load if tow_draw < towing_share else 1.0

        if driver_anchors and idx - 1 < len(driver_anchors):
            da = driver_anchors[idx - 1]
            arch_name = str(da.get("archetype") or sample_weighted_key(archetype_mix, arch_defaults, rng))
            persona_obj = build_archetype_persona(
                archetype=arch_name,
                home_id=str(da["home_id"]),
                work_id=str(da["work_id"]),
                errand_ids=[str(x) for x in (da.get("errand_ids") or [])],  # type: ignore[union-attr]
                road_trip_legs=[str(x) for x in (da.get("road_trip_legs") or [])],  # type: ignore[union-attr]
                rng=rng,
                shift_work_id=str(da["shift_work_id"]) if da.get("shift_work_id") else None,
            )
            if persona_obj.archetype != arch_name:
                warnings.warn(
                    f"Unknown archetype {arch_name!r} for driver {idx}; using {persona_obj.archetype!r}. "
                    f"Known archetypes: {', '.join(FLEET_ARCHETYPES)}.",
                    UserWarning,
                    stacklevel=2,
                )
            # Count and label the routine that was built, not the name that was asked for
            arch_name = persona_obj.archetype
            persona_label = arch_name
        elif archetype_mix:
            base_per = get_persona(str(pool[int(rng.integers(0, len(pool)))]))
            arch_name = sample_weighted_key(archetype_mix, arch_defaults, rng)
            rt_legs = list(base_per.road_trip_legs)
            if not rt_legs:
                for p_nm in pool:
                    cand_p = get_persona(p_nm)
                    if cand_p.road_trip_legs:
                        rt_legs = list(cand_p.road_trip_legs)
                        break
            persona_obj = build_archetype_persona(
                archetype=arch_name,
                home_id=base_per.home_id,
                work_id=base_per.work_id,
                errand_ids=list(base_per.errand_ids),
                road_trip_legs=rt_legs,
                rng=rng,
                shift_work_id=base_per.shift_work_id,
            )
            persona_label = arch_name
        else:
            persona_label = str(pool[int(rng.integers(0, len(pool)))])
            persona_obj = get_persona(persona_label)
            arch_name = persona_obj.archetype

        archetype_counts[arch_name] = archetype_counts.get(arch_name, 0) + 1

        if vehicle is not None:
            if plug_in_mix and vehicle.vehicle_type in ("bev", "phev"):
                drv_cadence = sample_weighted_key(plug_in_mix, DEFAULT_PLUG_IN_MIX, rng)
            else:
                drv_cadence = vehicle.plug_in_cadence
            drv_home_kw = vehicle.home_charger_kw
            if plug_in_mix and vehicle.vehicle_type in ("bev", "phev") and drv_cadence != "never":
                mixed_home_kw = 1.4 if rng.random() < 0.15 else 7.2
                # The Level 1 / Level 2 mix stands in for an unspecified charger; one the user set is kept
                if abs(float(vehicle.home_charger_kw) - 7.2) < 1e-9:
                    drv_home_kw = mixed_home_kw
            sampled_vehicle = build_vehicle_spec(
                segment=vehicle.segment,
                vehicle_type=vehicle.vehicle_type,
                ev_range_mi=vehicle.ev_range_mi if vehicle.ev_range_mi > 0.0 else None,
                fuel_range_mi=vehicle.fuel_range_mi if vehicle.fuel_range_mi > 0.0 else None,
                plug_in_cadence=drv_cadence,  # type: ignore[arg-type]
                home_charger_kw=drv_home_kw,
                regen_efficiency=vehicle.regen_efficiency,
                rng=rng,
                sample_spread=True,
                cold_idle_warmup_enabled=vehicle.cold_idle_warmup_enabled,
                cold_idle_max_s=vehicle.cold_idle_max_s,
                cold_road_load_scale=vehicle.cold_road_load_scale,
                aux_cold_scale=vehicle.aux_cold_scale,
                aux_hot_scale=vehicle.aux_hot_scale,
            )
            driver_vehicle = _driver_vehicle_from_template(vehicle, sampled_vehicle)
            cadence_counts[drv_cadence] = cadence_counts.get(drv_cadence, 0) + 1
        else:
            drv_cadence = "persona"
            driver_vehicle = None

        driver_specs.append(
            {
                "idx": idx,
                "driver_id": driver_id,
                "style_obj": style_obj,
                "driver_seed": driver_seed,
                "driver_load": driver_load,
                "persona_obj": persona_obj,
                "persona_label": persona_label,
                "arch_name": arch_name,
                "drv_cadence": drv_cadence,
                "driver_vehicle": driver_vehicle,
            }
        )

    # Phase 2: Pre-route every unique (orig_id, dest_id) pair ONCE (deduplicated across drivers & days)
    unique_pairs = _collect_fleet_route_pairs([d["persona_obj"] for d in driver_specs], region)
    if prog_fleet is not None:
        prog_fleet.report(6.0, f"Pre-routing {len(unique_pairs)} unique fleet corridors…", force=True)

    precomputed_routes: dict[tuple[str, str], Any] = {}
    if route_provider.provider_name == "osrm" and len(unique_pairs) > 2:
        def _route_one(pair: tuple[str, str]) -> tuple[tuple[str, str], Any]:
            with activate_progress(prog_fleet):
                check_active_cancelled()
                a, b = pair
                return pair, route_provider.route(region.anchors[a], region.anchors[b], region)

        with ThreadPoolExecutor(max_workers=min(8, len(unique_pairs))) as rt_pool:
            futs = [rt_pool.submit(_route_one, pair) for pair in unique_pairs]
            done_r = 0
            for fut in as_completed(futs):
                check_active_cancelled()
                try:
                    pair, rt_obj = fut.result()
                    precomputed_routes[pair] = rt_obj
                except SimulationCancelled:
                    raise
                except Exception:
                    pass
                done_r += 1
                if prog_fleet is not None and (done_r == len(unique_pairs) or done_r % max(1, len(unique_pairs) // 8) == 0):
                    pct = 6.0 + 14.0 * (done_r / max(1, len(unique_pairs)))
                    prog_fleet.report(pct, f"Pre-routing corridors ({done_r}/{len(unique_pairs)})…", force=True)
    else:
        for r_i, (a, b) in enumerate(unique_pairs, start=1):
            check_active_cancelled()
            try:
                precomputed_routes[(a, b)] = route_provider.route(region.anchors[a], region.anchors[b], region)
            except SimulationCancelled:
                raise
            except Exception:
                pass
            if prog_fleet is not None and (r_i == len(unique_pairs) or r_i % max(1, len(unique_pairs) // 6) == 0):
                pct = 6.0 + 14.0 * (r_i / max(1, len(unique_pairs)))
                prog_fleet.report(pct, f"Pre-routing corridors ({r_i}/{len(unique_pairs)})…", force=True)

    cached_provider = CachedRouteProvider(precomputed_routes, provider_name=route_provider.provider_name)

    # Phase 3: Simulate drivers across multiple CPU cores (or in-process when tiny / workers == 1)
    cpu_cnt = os.cpu_count() or 2
    if workers is None:
        eff_workers = min(n_drivers, max(1, cpu_cnt - 1), 8) if n_drivers >= 4 else 1
    else:
        eff_workers = max(1, min(int(workers), n_drivers, 16))

    schedules_by_idx: dict[int, GeneratedSchedule] = {}
    worker_tasks = [
        (
            d["idx"],
            d["driver_id"],
            d["persona_obj"],
            d["style_obj"],
            d["driver_vehicle"],
            d["driver_load"],
            d["driver_seed"],
        )
        for d in driver_specs
    ]

    ran_parallel = False
    if eff_workers > 1 and len(precomputed_routes) == len(unique_pairs):
        if prog_fleet is not None:
            prog_fleet.report(22.0, f"Simulating {n_drivers} drivers across {eff_workers} CPU cores…", force=True)
        # Always use explicit 'spawn' context: identical behavior on Windows & macOS,
        # and avoids fork-after-threads deadlocks on Linux/Unix (e.g. inside ThreadingHTTPServer).
        mp_ctx = multiprocessing.get_context("spawn")
        proc_pool: ProcessPoolExecutor | None = None
        ctx_path: str | None = None
        cancelled = False  # cancelled, or a driver failed: either way the remaining work is abandoned
        try:
            # The routes are megabytes. Passed as `initargs` they are written into each new process's start-up
            # pipe, and that write never returns if the process dies while starting. Through a file, only its
            # path goes into the pipe, and a worker that dies is reported as a broken pool.
            ctx_fd, ctx_path = tempfile.mkstemp(prefix="drivecycle_fleet_", suffix=".pkl")
            with os.fdopen(ctx_fd, "wb") as fh:
                pickle.dump(
                    (
                        region,
                        cached_provider,
                        fleet_temp_model,
                        fleet_start,
                        days,
                        weather,
                        weather_condition,
                        dt_s,
                        grade_unit,
                        str(cache_dir),
                        max_cruise_over_mph,
                        max_passing_boost_mph,
                        disruptions,
                    ),
                    fh,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            _hold_map_library_open()
            proc_pool = ProcessPoolExecutor(
                max_workers=eff_workers,
                mp_context=mp_ctx,
                initializer=_fleet_worker_init_from_file,
                initargs=(ctx_path,),
            )
            pending = {proc_pool.submit(_fleet_worker_exec, t) for t in worker_tasks}
            done_n = 0
            while pending:
                check_active_cancelled()
                finished, pending = wait(pending, timeout=0.25, return_when=FIRST_COMPLETED)
                for fut in finished:
                    check_active_cancelled()
                    d_idx, d_id, sched, drv_error, drv_tb = fut.result()
                    if drv_error is not None or sched is None:
                        raise _FleetDriverFailed(d_id, drv_error or RuntimeError("no schedule returned"), drv_tb)
                    schedules_by_idx[d_idx] = sched
                    done_n += 1
                    if prog_fleet is not None:
                        pct = 22.0 + 73.0 * (done_n / max(1, n_drivers))
                        prog_fleet.report(
                            pct,
                            f"Simulated {done_n}/{n_drivers} drivers ({eff_workers} cores)…",
                            force=(done_n == n_drivers or done_n % max(1, n_drivers // 20) == 0),
                        )
            ran_parallel = True
        except (SimulationCancelled, KeyboardInterrupt):
            cancelled = True
            raise
        except _FleetDriverFailed as failed:
            # A driver's own simulation failed. Running the whole fleet again on one core would only
            # reach the same error later, so report it now.
            cancelled = True
            if hasattr(failed.error, "add_note"):
                failed.error.add_note(f"Raised while simulating {failed.driver_id} in a worker process:\n{failed.worker_traceback}")
            raise failed.error from None
        except Exception:
            # The pool itself could not run (Windows without a __main__ guard, a restricted sandbox, a
            # provider that cannot be pickled): fall back to one process.
            schedules_by_idx.clear()
            eff_workers = 1
        finally:
            if proc_pool is not None:
                if cancelled:
                    # Without this each worker finishes the driver it is on, keeping cores busy for a job
                    # that has already been reported as stopped.
                    _stop_fleet_workers(proc_pool)
                proc_pool.shutdown(wait=not cancelled, cancel_futures=cancelled)
            if ctx_path is not None:
                try:
                    os.unlink(ctx_path)
                except OSError:
                    pass  # Windows: a worker that is being stopped may still have it open

    if not ran_parallel:
        seq_provider: RouteProvider = cached_provider if len(precomputed_routes) == len(unique_pairs) else route_provider
        for d in driver_specs:
            idx = d["idx"]
            drv_lo = 22.0 + 73.0 * ((idx - 1) / max(1, n_drivers))
            drv_hi = 22.0 + 73.0 * (idx / max(1, n_drivers))
            if prog_fleet is not None:
                prog_fleet.report(drv_lo, f"Simulating fleet driver {idx}/{n_drivers} ({days}d)…", force=True)
            drv_rep = prog_fleet.subrange(drv_lo, drv_hi) if prog_fleet is not None else None
            with activate_progress(drv_rep):
                sched = generate_schedule(
                    region=region,
                    route_provider=seq_provider,
                    persona=d["persona_obj"],
                    days=days,
                    start_date=fleet_start,
                    weather=weather,
                    weather_condition=weather_condition,
                    temp_model=fleet_temp_model,
                    driving_style_override=d["style_obj"],
                    style_is_baseline=True,
                    max_cruise_over_mph=max_cruise_over_mph,
                    max_passing_boost_mph=max_passing_boost_mph,
                    disruptions=disruptions,
                    grade_load_factor=d["driver_load"],
                    vehicle=d["driver_vehicle"],
                    dt_s=dt_s,
                    grade_unit=grade_unit,
                    seed=d["driver_seed"],
                    cache_dir=cache_dir,
                )
            schedules_by_idx[idx] = sched

    # Phase 4: Assemble schedules and summary records in deterministic driver_001..driver_NNN order
    schedules: dict[str, GeneratedSchedule] = {}
    driver_records: list[dict[str, object]] = []
    total_trips = 0
    total_km = 0.0
    total_plug_stops = 0
    total_refuel_stops = 0
    total_empty_trips = 0

    for d in driver_specs:
        idx = d["idx"]
        driver_id = d["driver_id"]
        persona_obj = d["persona_obj"]
        persona_label = d["persona_label"]
        arch_name = d["arch_name"]
        drv_cadence = d["drv_cadence"]
        driver_load = d["driver_load"]
        style_obj = d["style_obj"]
        driver_seed = d["driver_seed"]
        sched = schedules_by_idx[idx]
        schedules[driver_id] = sched

        trips = [e for e in sched.manifest.events if isinstance(e, TripEventRecord)]
        soaks = [e for e in sched.manifest.events if isinstance(e, SoakEventRecord)]
        d_km = round(sum(t.distance_km for t in trips), 2)
        d_plugs = sum(1 for s in soaks if s.plugged_in)
        d_refuels = sum(1 for s in soaks if s.refueled)
        d_mean_spd = round(float(np.mean([t.summary_metrics["mean_speed_kph"] for t in trips])), 2) if trips else 0.0
        d_max_spd = round(float(np.max([t.summary_metrics["max_speed_kph"] for t in trips])), 2) if trips else 0.0
        d_arms = round(float(np.mean([t.summary_metrics["a_rms_mps2"] for t in trips])), 3) if trips else 0.0

        total_trips += len(trips)
        total_km += d_km
        total_plug_stops += d_plugs
        total_refuel_stops += d_refuels
        d_empty = len(sched.manifest.ground_truth.get("stranded_trips") or [])
        total_empty_trips += d_empty

        home_pt = region.anchors.get(persona_obj.home_id)
        work_pt = region.anchors.get(persona_obj.work_id)
        errand_names = [region.anchors[eid].name for eid in persona_obj.errand_ids if eid in region.anchors]

        driver_records.append(
            {
                "driver_id": driver_id,
                "persona": persona_label,
                "archetype": arch_name,
                "plug_in_cadence": drv_cadence,
                "grade_load_factor": driver_load,
                "home_id": persona_obj.home_id,
                "home_name": home_pt.name if home_pt else persona_obj.home_id,
                "home_lat": home_pt.lat if home_pt else 0.0,
                "home_lon": home_pt.lon if home_pt else 0.0,
                "work_id": persona_obj.work_id,
                "work_name": work_pt.name if work_pt else persona_obj.work_id,
                "work_lat": work_pt.lat if work_pt else 0.0,
                "work_lon": work_pt.lon if work_pt else 0.0,
                "errand_names": errand_names,
                "driving_style": style_obj.name,
                "driving_tier": style_obj.tier,
                "aggressiveness_z": style_obj.aggressiveness_z,
                "seed": driver_seed,
                "trips": len(trips),
                "distance_km": d_km,
                "mean_speed_kph": d_mean_spd,
                "max_speed_kph": d_max_spd,
                "mean_a_rms_mps2": d_arms,
                "charge_stops": d_plugs,
                "refuel_stops": d_refuels,
                "ran_empty_trips": d_empty,
                "schedule_path": f"{driver_id}/schedule.json",
            }
        )

    sched_weather_sources = [
        str(s.manifest.ground_truth.get("weather"))
        for s in schedules.values()
        if s.manifest.ground_truth.get("weather")
    ]
    fleet_fallback_used = bool(
        fleet_temp_model.used_fallback
        or any(bool(s.manifest.ground_truth.get("weather_fallback_used")) for s in schedules.values())
    )
    eff_fleet_weather = (
        sched_weather_sources[0]
        if sched_weather_sources and len(set(sched_weather_sources)) == 1
        else fleet_temp_model.effective_source
    )

    fleet_manifest: dict[str, object] = {
        "region": region.name,
        "region_display": region.display_name,
        "seed": seed,
        "days": days,
        "n_drivers": n_drivers,
        "workers_used": eff_workers,
        "unique_routes_cached": len(precomputed_routes),
        "towing_share": round(float(towing_share), 3),
        "max_cruise_over_mph": max_cruise_over_mph,
        "max_passing_boost_mph": max_passing_boost_mph,
        "disruptions": disruptions,
        "route_provider": route_provider.provider_name,
        "weather": eff_fleet_weather,
        "weather_requested": weather or "climatology",
        "weather_fallback_used": fleet_fallback_used,
        "elevation_fallback_used": any(bool(s.manifest.ground_truth.get("elevation_fallback_used")) for s in schedules.values()),
        "weather_condition": weather_condition.name if isinstance(weather_condition, WeatherCondition) else weather_condition,
        "vehicle": vehicle.model_dump() if vehicle is not None else None,
        "tier_counts": tier_counts,
        "archetype_counts": archetype_counts,
        "cadence_counts": cadence_counts,
        "summary": {
            "total_trips": total_trips,
            "total_distance_km": round(total_km, 2),
            "total_charge_stops": total_plug_stops,
            "total_refuel_stops": total_refuel_stops,
            "total_ran_empty_trips": total_empty_trips,
        },
        "drivers": driver_records,
    }
    return GeneratedFleet(fleet_manifest=fleet_manifest, schedules=schedules)
