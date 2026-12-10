"""Chronological multi-day commute, errand, soak/charging, and road-trip scheduler."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

import numpy as np

from drivecycle_gen.kinematics import (
    get_driving_style,
    sample_driver_style,
    synthesize_drive_cycle,
)
from drivecycle_gen.models import (
    DriveCycle,
    DrivingStyle,
    GeoPoint,
    RegionSpec,
    ScheduleManifest,
    SoakEventRecord,
    StationRecord,
    TripEventRecord,
    VehicleSpec,
    WeatherCondition,
)
from drivecycle_gen.personas import PERSONAS, PersonaSpec, get_persona
from drivecycle_gen.routing import RouteProvider
from drivecycle_gen.stations import StationFinder, StationKind
from drivecycle_gen.vehicle import (
    M_TO_MI,
    build_vehicle_spec,
    hvac_aux_power_kw,
    propulsion_efficiency_vs_speed,
)
from drivecycle_gen.weather import TemperatureModel, get_temperature_model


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
) -> tuple[float, dict[str, float]]:
    """Compute post-soak EV fraction and exact charging telemetry for stitched exports."""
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

    eff_chg = 0.90 if charger_kw <= 22.0 else 0.78  # DC fast effective avg power accounts for taper
    needed_kwh = max(0.0, (target_soc - cur_ev_frac) * vehicle.usable_ev_kwh)
    max_deliver_kwh = charger_kw * eff_chg * (soak_dur_s / 3600.0)
    delivered_kwh = min(needed_kwh, max_deliver_kwh)
    active_s = min(soak_dur_s, (delivered_kwh / max(charger_kw * eff_chg, 0.1)) * 3600.0)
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
    }


def _decide_cadence_charging(
    loc_id: str,
    soak_start: datetime,
    soak_dur_s: float,
    persona: PersonaSpec,
    vehicle: VehicleSpec,
    cur_ev_frac: float,
    last_plug_date: datetime,
    anchor_charger_kw: float,
    trip_num: int,
) -> tuple[bool, float, str]:
    """Cadence- and range-driven plug-in decision for BEV/PHEV vehicles."""
    if vehicle.vehicle_type not in ("bev", "phev") or vehicle.usable_ev_kwh <= 0.0:
        return False, 0.0, "not_plug_in"
    if soak_dur_s < 1800.0:
        return False, 0.0, "short_stop"
    # Before the very first trip of the schedule, vehicle starts already charged
    if trip_num == 0 and cur_ev_frac >= 0.90:
        return False, 0.0, "already_full"

    ev_rem_mi = cur_ev_frac * vehicle.ev_range_mi
    cadence = vehicle.plug_in_cadence
    home_kw = vehicle.home_charger_kw if vehicle.home_charger_kw > 0.0 else max(persona.home_charger_kw, 7.2)
    work_kw = persona.work_charger_kw if persona.work_charger_kw > 0.0 else 6.6

    # BEV safety floor: never leave a BEV below ~45 mi at home overnight
    bev_low_safety = (vehicle.vehicle_type == "bev" and ev_rem_mi < 45.0)

    if loc_id == persona.home_id and home_kw > 0.0 and soak_dur_s >= 3600.0:
        if bev_low_safety and cadence != "never":
            return True, home_kw, "bev_low_range_safety"
        if cadence == "never":
            return False, 0.0, "cadence_never"
        if cadence == "workplace":
            return (True, home_kw, "bev_low_range_safety") if bev_low_safety else (False, 0.0, "workplace_only")
        cadence_days = {"every_day": 1, "every_other_day": 2, "every_3_days": 3}[cadence]
        days_since = (soak_start.date() - last_plug_date.date()).days
        if days_since >= cadence_days and cur_ev_frac < 0.98:
            return True, home_kw, f"cadence_{cadence}"
        return False, 0.0, f"cadence_skip_{cadence}"

    if loc_id == persona.work_id and soak_dur_s >= 5400.0:
        if cadence == "workplace" and cur_ev_frac < 0.92:
            return True, work_kw, "cadence_workplace"
        if bev_low_safety and persona.work_charger_kw > 0.0:
            return True, work_kw, "bev_low_range_safety"

    if bev_low_safety and anchor_charger_kw >= 50.0:
        return True, anchor_charger_kw, "bev_public_safety"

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
    grade_load_factor: float = 1.0,
    vehicle: VehicleSpec | None = None,
    snap_stations: bool = True,
    use_overpass: bool = False,
    dt_s: float = 0.05,
    grade_unit: Literal["percent", "fraction"] = "percent",
    seed: int = 42,
    cache_dir: str = "cache",
) -> GeneratedSchedule:
    """Generate a deterministic multi-day chronological schedule of trips and charging/refueling soaks."""
    if isinstance(persona, str):
        persona = get_persona(persona)
    if start_date is None:
        # Start on a Monday at 00:00 so Day 0..4 are Mon-Fri and Day 5..6 are Sat-Sun
        start_date = datetime(2026, 4, 6, 0, 0, 0)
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

    rng = np.random.default_rng(seed)
    station_finder = StationFinder(cache_dir=cache_dir, use_overpass=use_overpass) if snap_stations else None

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
            sample_driver_style(rng) if driving_style_override == "sample" else get_driving_style(driving_style_override)
        )

    events: list[TripEventRecord | SoakEventRecord] = []
    cycles: dict[str, DriveCycle] = {}

    cur_time = start_date
    cur_loc_id = persona.home_id
    event_idx = 0
    trip_num = 0

    cur_ev_frac = 0.95 if vspec.usable_ev_kwh > 0.0 else 0.0
    cur_fuel_frac = float(rng.uniform(0.68, 0.98)) if vspec.usable_fuel_gal > 0.0 else 0.0
    last_plug_date = start_date - timedelta(days=1)
    last_elev_m = float(region.reference_elevation_m)

    # Fuel stop interval: 200-300 miles (stochastic) for ICE / Hybrid / PHEV fuel usage
    fuel_miles_since_refuel = float(rng.uniform(0.0, 110.0)) if vspec.vehicle_type in ("ice", "hybrid") else 0.0
    next_refuel_mi = float(rng.uniform(vspec.long_trip_fuel_min_mi, vspec.long_trip_fuel_max_mi))
    next_bev_dc_buffer_mi = float(rng.uniform(vspec.long_trip_ev_buffer_min_mi, vspec.long_trip_ev_buffer_max_mi))

    for day_idx in range(days):
        day_start = start_date + timedelta(days=day_idx)
        legs, day_ctx = _planned_day_legs(day_idx, day_start, persona, rng)
        style_obj = resolved_override or get_driving_style(str(day_ctx["driving_style"]))
        home_plug_prob = float(day_ctx["home_plug_prob"])
        work_plug_prob = float(day_ctx["work_plug_prob"])

        for planned_depart, orig_id, dest_id, purpose in legs:
            # Ensure chronological monotonicity if a previous trip ran long
            depart_time = max(planned_depart, cur_time + timedelta(minutes=10))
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
                        last_plug_date=last_plug_date,
                        anchor_charger_kw=loc.charger_kw,
                        trip_num=trip_num,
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
                    )
                    plug_reason = "persona_prob" if plugged else "persona_skip"

                target_soc = 1.0 if charger_kw <= 22.0 else 0.85
                cur_ev_frac, chg_stats = _apply_charge_soak(
                    vehicle=vspec,
                    cur_ev_frac=cur_ev_frac,
                    cur_fuel_frac=cur_fuel_frac,
                    soak_dur_s=soak_dur_s,
                    plugged=plugged,
                    charger_kw=charger_kw,
                    target_soc=target_soc,
                )
                if plugged:
                    last_plug_date = cur_time

                events.append(
                    SoakEventRecord(
                        event_index=event_idx,
                        day_index=day_idx,
                        start_time=cur_time,
                        end_time=depart_time,
                        duration_s=round(soak_dur_s, 1),
                        stop_type="charge" if plugged else "park",
                        plugged_in=plugged,
                        charger_kw=charger_kw,
                        refueled=False,
                        ambient_temp_start_c=temp_model.temperature_at(cur_time, lat=loc.lat),
                        ambient_temp_end_c=temp_model.temperature_at(depart_time, lat=loc.lat),
                        ground_truth={
                            "location_id": cur_loc_id,
                            "location_type": loc.location_type,
                            "in_habit_shift": bool(day_ctx["in_shift"]),
                            "plug_reason": plug_reason,
                            "elevation_m": round(last_elev_m, 1),
                            **chg_stats,
                        },
                    )
                )
                event_idx += 1

            # Route & synthesize drive cycle
            orig_pt = region.anchors[orig_id]
            dest_pt = region.anchors[dest_id]
            route = route_provider.route(orig_pt, dest_pt, region, rng=rng)

            trip_num += 1
            trip_id = f"d{day_idx + 1:02d}_t{trip_num:03d}"
            cycle = synthesize_drive_cycle(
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
            )
            violations = cycle.validate()
            if violations:
                raise RuntimeError(f"Generated cycle {trip_id} failed validation: {violations}")

            end_time = depart_time + timedelta(seconds=cycle.duration_s)
            metrics = cycle.summary_metrics()
            cycles[trip_id] = cycle

            cur_ev_frac = float(cycle.metadata.get("end_ev_frac", cur_ev_frac))
            cur_fuel_frac = float(cycle.metadata.get("end_fuel_frac", cur_fuel_frac))
            if cycle.elevation_m is not None and len(cycle.elevation_m):
                last_elev_m = float(cycle.elevation_m[-1])

            events.append(
                TripEventRecord(
                    event_index=event_idx,
                    day_index=day_idx,
                    trip_id=trip_id,
                    start_time=depart_time,
                    end_time=end_time,
                    duration_s=round(cycle.duration_s, 2),
                    distance_km=metrics["distance_km"],
                    summary_metrics=metrics,
                    ground_truth={
                        "origin_id": orig_id,
                        "destination_id": dest_id,
                        "purpose": purpose,
                        "driving_style": style_obj.name,
                        "driving_tier": style_obj.tier,
                        "aggressiveness_z": style_obj.aggressiveness_z,
                        "traffic_profile": cycle.metadata["traffic_profile"],
                        "congestion_mean": cycle.metadata["congestion_mean"],
                        "congestion_max": cycle.metadata["congestion_max"],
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
                    },
                )
            )
            event_idx += 1
            cur_time = end_time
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
                events.append(
                    SoakEventRecord(
                        event_index=event_idx,
                        day_index=day_idx,
                        start_time=cur_time,
                        end_time=refuel_end,
                        duration_s=round(refuel_dur_s, 1),
                        stop_type="refuel",
                        plugged_in=False,
                        charger_kw=0.0,
                        refueled=True,
                        ambient_temp_start_c=temp_model.temperature_at(cur_time, lat=dest_loc.lat),
                        ambient_temp_end_c=temp_model.temperature_at(refuel_end, lat=dest_loc.lat),
                        ground_truth=stop_gt,
                    )
                )
                event_idx += 1
                cur_time = refuel_end
                fuel_miles_since_refuel = 0.0
                next_refuel_mi = float(rng.uniform(vspec.long_trip_fuel_min_mi, vspec.long_trip_fuel_max_mi))

            # 2) BEV public DC fast-charge stop if remaining range hits 20-50 mi buffer away from home (or cadence='never')
            elif vspec.vehicle_type == "bev" and (cur_ev_frac * vspec.ev_range_mi) <= next_bev_dc_buffer_mi and (
                cur_loc_id != persona.home_id or vspec.plug_in_cadence == "never"
            ):
                dest_loc = region.anchors[cur_loc_id]
                snapped_dc = (
                    station_finder.find_nearest(dest_loc.lat, dest_loc.lon, kind="ev_dc_fast", max_radius_km=15.0)
                    if station_finder is not None
                    else None
                )
                dc_kw = snapped_dc.power_kw if (snapped_dc is not None and snapped_dc.power_kw >= 50.0) else 150.0
                target_soc = 0.80
                needed_kwh = max(0.0, (target_soc - cur_ev_frac) * vspec.usable_ev_kwh)
                dc_dur_s = float(np.clip((needed_kwh / max(dc_kw * 0.78, 25.0)) * 3600.0 + 180.0, 600.0, 3000.0))
                dc_end = cur_time + timedelta(seconds=dc_dur_s)
                cur_ev_frac, chg_stats = _apply_charge_soak(
                    vehicle=vspec,
                    cur_ev_frac=cur_ev_frac,
                    cur_fuel_frac=cur_fuel_frac,
                    soak_dur_s=dc_dur_s,
                    plugged=True,
                    charger_kw=dc_kw,
                    target_soc=target_soc,
                )
                last_plug_date = cur_time
                stop_gt = {
                    "location_id": cur_loc_id,
                    "location_type": "dc_fast_station",
                    "purpose": "bev_low_range_dc_fast",
                    "buffer_trigger_mi": round(next_bev_dc_buffer_mi, 1),
                    "elevation_m": round(last_elev_m, 1),
                    **chg_stats,
                }
                if snapped_dc is not None:
                    stop_gt.update(
                        {
                            "station_id": snapped_dc.id,
                            "station_name": snapped_dc.name,
                            "station_brand": snapped_dc.brand,
                            "station_type": snapped_dc.station_type,
                            "station_lat": snapped_dc.lat,
                            "station_lon": snapped_dc.lon,
                            "station_source": snapped_dc.source,
                            "station_detour_km": snapped_dc.detour_km,
                        }
                    )
                events.append(
                    SoakEventRecord(
                        event_index=event_idx,
                        day_index=day_idx,
                        start_time=cur_time,
                        end_time=dc_end,
                        duration_s=round(dc_dur_s, 1),
                        stop_type="charge",
                        plugged_in=True,
                        charger_kw=dc_kw,
                        refueled=False,
                        ambient_temp_start_c=temp_model.temperature_at(cur_time, lat=dest_loc.lat),
                        ambient_temp_end_c=temp_model.temperature_at(dc_end, lat=dest_loc.lat),
                        ground_truth=stop_gt,
                    )
                )
                event_idx += 1
                cur_time = dc_end
                next_bev_dc_buffer_mi = float(rng.uniform(vspec.long_trip_ev_buffer_min_mi, vspec.long_trip_ev_buffer_max_mi))

    # Final overnight soak through the end of the last day
    schedule_end = start_date + timedelta(days=days)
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
                last_plug_date=last_plug_date,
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
            )
            plug_reason = "persona_prob" if plugged else "persona_skip"
        cur_ev_frac, chg_stats = _apply_charge_soak(
            vehicle=vspec,
            cur_ev_frac=cur_ev_frac,
            cur_fuel_frac=cur_fuel_frac,
            soak_dur_s=soak_dur_s,
            plugged=plugged,
            charger_kw=charger_kw,
            target_soc=1.0 if charger_kw <= 22.0 else 0.85,
        )
        events.append(
            SoakEventRecord(
                event_index=event_idx,
                day_index=days - 1,
                start_time=cur_time,
                end_time=schedule_end,
                duration_s=round(soak_dur_s, 1),
                stop_type="charge" if plugged else "park",
                plugged_in=plugged,
                charger_kw=charger_kw,
                refueled=False,
                ambient_temp_start_c=temp_model.temperature_at(cur_time, lat=loc.lat),
                ambient_temp_end_c=temp_model.temperature_at(schedule_end, lat=loc.lat),
                ground_truth={
                    "location_id": cur_loc_id,
                    "location_type": loc.location_type,
                    "in_habit_shift": False,
                    "plug_reason": plug_reason,
                    "elevation_m": round(last_elev_m, 1),
                    **chg_stats,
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
            "persona_description": persona.description,
            "home_id": persona.home_id,
            "work_id": persona.work_id,
            "weather": getattr(temp_model, "name", "custom"),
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
) -> tuple[bool, float]:
    """Decide whether a parked soak connects to a charger and at what power (kW)."""
    if soak_dur_s < 1800.0:  # < 30 min quick stops do not plug in by default
        return False, 0.0
    if loc_id == persona.home_id and persona.home_charger_kw > 0.0:
        if rng.random() < home_plug_prob:
            return True, persona.home_charger_kw
        return False, 0.0
    if loc_id == persona.work_id and persona.work_charger_kw > 0.0:
        if rng.random() < work_plug_prob:
            return True, persona.work_charger_kw
        return False, 0.0
    if anchor_charger_kw >= 50.0 and soak_dur_s >= 1800.0 and rng.random() < 0.25:
        return True, anchor_charger_kw
    return False, 0.0


def _plan_vehicle_road_trip_stops(
    origin: GeoPoint,
    dest: GeoPoint,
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
) -> tuple[list[GeoPoint], dict[str, StationRecord]]:
    """Plan realistic energy- & range-driven stops along a long-trip corridor.

    - BEV: simulates corridor road-load + grade + HVAC energy and inserts real DC fast stops
      when remaining range hits a stochastic 20-50 mile buffer before empty.
    - ICE / Hybrid / PHEV: inserts real fuel station stops every 200-300 miles (stochastic).
    """
    base_route = route_provider.route(origin, dest, region, rng=rng)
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
        weather_condition=weather_condition,
        vehicle=vehicle,
        init_ev_frac=1.0,
        init_fuel_frac=1.0,
    )
    if preview.lat is None or preview.lon is None or len(preview.time_s) < 10:
        return [], {}

    dt_arr = np.diff(preview.time_s, prepend=preview.time_s[0])
    dt_arr[0] = dt_arr[1]
    cum_mi = np.cumsum(preview.vel_mps * dt_arr) * M_TO_MI
    total_mi = float(cum_mi[-1])
    if total_mi < 60.0:
        return [], {}

    mid_pts: list[GeoPoint] = []
    station_by_wp_id: dict[str, StationRecord] = {}
    used_station_ids: set[str] = set()

    if vehicle.vehicle_type == "bev" and vehicle.usable_ev_kwh > 0.0:
        p_w = preview.wheel_power_kw if preview.wheel_power_kw is not None else np.zeros_like(preview.time_s)
        ev_eff = propulsion_efficiency_vs_speed(preview.vel_mps, "bev")
        aux_kw = hvac_aux_power_kw(preview.ambient_temp_c, electric_cabin_heat=True)
        dt_h = dt_arr / 3600.0
        pos_kwh = (np.maximum(0.0, p_w) / ev_eff + aux_kw) * dt_h
        reg_kwh = np.where(
            (p_w < -0.2) & (preview.vel_mps > 1.4),
            np.minimum(-p_w, vehicle.regen_power_cap_kw) * vehicle.regen_efficiency * dt_h,
            0.0,
        )
        step_net_kwh = pos_kwh - reg_kwh
        avg_kwh_per_mi = max(0.15, float(np.sum(step_net_kwh)) / max(total_mi, 1.0))

        rem_kwh = vehicle.usable_ev_kwh * 1.0
        buf_mi = float(rng.uniform(vehicle.long_trip_ev_buffer_min_mi, vehicle.long_trip_ev_buffer_max_mi))
        buf_kwh = buf_mi * avg_kwh_per_mi
        last_stop_mi = 0.0

        for i in range(len(preview.time_s)):
            rem_kwh -= float(step_net_kwh[i])
            dist_left_mi = total_mi - float(cum_mi[i])
            if rem_kwh <= buf_kwh and dist_left_mi > 12.0 and (float(cum_mi[i]) - last_stop_mi) > 25.0:
                lat_i = float(preview.lat[i])
                lon_i = float(preview.lon[i])
                st = finder.find_nearest(lat_i, lon_i, kind="ev_dc_fast", max_radius_km=30.0)
                if st is not None and st.id not in used_station_ids:
                    used_station_ids.add(st.id)
                    gp = st.to_geopoint()
                    station_by_wp_id[gp.id] = st
                    mid_pts.append(gp)
                else:
                    idx_n = len(mid_pts) + 1
                    mid_pts.append(
                        GeoPoint(
                            id=f"corridor_dc_{idx_n}",
                            name=f"Highway DC Fast Stop {idx_n}",
                            lat=lat_i,
                            lon=lon_i,
                            location_type="charger",
                            charger_kw=150.0,
                        )
                    )
                last_stop_mi = float(cum_mi[i])
                # Charge to 80% (or up to 90% if that finishes the trip cleanly with buffer)
                rem_trip_kwh = float(np.sum(step_net_kwh[i + 1 :]))
                target_soc = 0.80
                if rem_trip_kwh + buf_kwh > 0.80 * vehicle.usable_ev_kwh and rem_trip_kwh + buf_kwh <= 0.92 * vehicle.usable_ev_kwh:
                    target_soc = min(0.92, (rem_trip_kwh + buf_kwh) / vehicle.usable_ev_kwh + 0.03)
                rem_kwh = vehicle.usable_ev_kwh * target_soc
                buf_mi = float(rng.uniform(vehicle.long_trip_ev_buffer_min_mi, vehicle.long_trip_ev_buffer_max_mi))
                buf_kwh = buf_mi * avg_kwh_per_mi
    else:
        # ICE / Hybrid / PHEV: fuel up every 200-300 miles (stochastic)
        next_stop_mi = float(rng.uniform(vehicle.long_trip_fuel_min_mi, vehicle.long_trip_fuel_max_mi))
        last_stop_mi = 0.0
        while last_stop_mi + next_stop_mi < total_mi - 25.0:
            target_mi = last_stop_mi + next_stop_mi
            idx = int(np.searchsorted(cum_mi, target_mi))
            idx = min(max(idx, 1), len(preview.time_s) - 1)
            lat_i = float(preview.lat[idx])
            lon_i = float(preview.lon[idx])
            st = finder.find_nearest(lat_i, lon_i, kind="fuel", max_radius_km=25.0)
            if st is not None and st.id not in used_station_ids:
                used_station_ids.add(st.id)
                gp = st.to_geopoint()
                station_by_wp_id[gp.id] = st
                mid_pts.append(gp)
            else:
                idx_n = len(mid_pts) + 1
                mid_pts.append(
                    GeoPoint(
                        id=f"corridor_fuel_{idx_n}",
                        name=f"Highway Fuel Stop {idx_n}",
                        lat=lat_i,
                        lon=lon_i,
                        location_type="other",
                        charger_kw=0.0,
                    )
                )
            last_stop_mi = target_mi
            next_stop_mi = float(rng.uniform(vehicle.long_trip_fuel_min_mi, vehicle.long_trip_fuel_max_mi))

    return mid_pts, station_by_wp_id


def generate_road_trip(
    waypoints: list[GeoPoint],
    region: RegionSpec,
    route_provider: RouteProvider,
    start_time: datetime | None = None,
    style: DrivingStyle | str = "moderate",
    weather: str = "climatology",
    weather_condition: WeatherCondition | str = "dry",
    temp_model: TemperatureModel | None = None,
    stop_dwell_min: float = 25.0,
    plug_at_stops: bool = True,
    refuel_at_stops: bool = False,
    default_stop_charger_kw: float = 150.0,
    grade_load_factor: float = 1.0,
    vehicle: VehicleSpec | None = None,
    auto_stop_interval_km: float | None = None,
    snap_stops: bool = False,
    use_overpass: bool = True,
    dt_s: float = 0.05,
    grade_unit: Literal["percent", "fraction"] = "percent",
    seed: int = 42,
    cache_dir: str = "cache",
) -> GeneratedSchedule:
    """Generate a chronological multi-leg interstate road trip with real-world station stops."""
    if len(waypoints) < 2:
        raise ValueError("generate_road_trip requires at least 2 waypoints (origin and destination)")

    if start_time is None:
        start_time = datetime(2026, 7, 11, 8, 30, 0)

    rng = np.random.default_rng(seed)
    if isinstance(style, DrivingStyle):
        style_obj = style
    else:
        style_obj = sample_driver_style(rng) if style == "sample" else get_driving_style(style)

    explicit_vehicle = vehicle is not None
    if vehicle is None:
        inferred_type = "bev" if (plug_at_stops and not refuel_at_stops) else "ice"
        vspec = build_vehicle_spec(segment="midsize_suv", vehicle_type=inferred_type)
    else:
        vspec = vehicle
        # Align stop behavior with explicit vehicle type when using automatic planning
        if vspec.vehicle_type == "bev":
            plug_at_stops = True
            refuel_at_stops = False
        elif vspec.vehicle_type in ("ice", "hybrid"):
            plug_at_stops = False
            refuel_at_stops = True
        elif vspec.vehicle_type == "phev" and len(waypoints) == 2 and auto_stop_interval_km is None:
            plug_at_stops = False
            refuel_at_stops = True

    if temp_model is None:
        mid_lat = sum(p.lat for p in waypoints) / len(waypoints)
        mid_lon = sum(p.lon for p in waypoints) / len(waypoints)
        temp_model = get_temperature_model(
            mode=weather,
            reference_elevation_m=region.reference_elevation_m,
            seed=seed,
            lat=mid_lat,
            lon=mid_lon,
            cache_dir=cache_dir,
        )

    # Optionally discover or snap intermediate stops to real-world gas stations / DC fast chargers
    station_by_wp_id: dict[str, StationRecord] = {}
    stop_kind: StationKind = (
        "both"
        if (plug_at_stops and refuel_at_stops)
        else ("ev_dc_fast" if plug_at_stops else ("fuel" if refuel_at_stops else "any"))
    )
    resolved_waypoints = list(waypoints)
    if (
        (auto_stop_interval_km and auto_stop_interval_km > 0.0 and len(resolved_waypoints) == 2)
        or (explicit_vehicle and len(resolved_waypoints) == 2 and auto_stop_interval_km is None)
        or (snap_stops and len(resolved_waypoints) > 2)
    ):
        finder = StationFinder(cache_dir=cache_dir, use_overpass=use_overpass)
        if auto_stop_interval_km and auto_stop_interval_km > 0.0 and len(resolved_waypoints) == 2:
            base_route = route_provider.route(resolved_waypoints[0], resolved_waypoints[-1], region, rng=rng)
            discovered = finder.plan_corridor_stops(
                base_route,
                stop_interval_km=auto_stop_interval_km,
                kind=stop_kind,
            )
            if discovered:
                mid_pts: list[GeoPoint] = []
                for st in discovered:
                    gp = st.to_geopoint()
                    station_by_wp_id[gp.id] = st
                    mid_pts.append(gp)
                resolved_waypoints = [resolved_waypoints[0], *mid_pts, resolved_waypoints[-1]]
        elif explicit_vehicle and len(resolved_waypoints) == 2 and auto_stop_interval_km is None:
            mid_pts, station_by_wp_id = _plan_vehicle_road_trip_stops(
                origin=resolved_waypoints[0],
                dest=resolved_waypoints[-1],
                region=region,
                route_provider=route_provider,
                vehicle=vspec,
                style_obj=style_obj,
                start_time=start_time,
                temp_model=temp_model,
                grade_load_factor=grade_load_factor,
                weather_condition=weather_condition,
                finder=finder,
                rng=rng,
            )
            if mid_pts:
                resolved_waypoints = [resolved_waypoints[0], *mid_pts, resolved_waypoints[-1]]
        elif snap_stops and len(resolved_waypoints) > 2:
            snapped_mid: list[GeoPoint] = []
            for wp in resolved_waypoints[1:-1]:
                gp, st = finder.snap_waypoint(wp, kind=stop_kind, max_radius_km=15.0)
                if st is not None:
                    station_by_wp_id[gp.id] = st
                snapped_mid.append(gp)
            resolved_waypoints = [resolved_waypoints[0], *snapped_mid, resolved_waypoints[-1]]

    waypoints = resolved_waypoints

    events: list[TripEventRecord | SoakEventRecord] = []
    cycles: dict[str, DriveCycle] = {}
    cur_time = start_time
    event_idx = 0
    cur_ev_frac = 1.0 if vspec.usable_ev_kwh > 0.0 else 0.0
    cur_fuel_frac = 1.0 if vspec.usable_fuel_gal > 0.0 else 0.0
    last_elev_m = float(region.reference_elevation_m)

    for leg_idx, (orig_pt, dest_pt) in enumerate(zip(waypoints[:-1], waypoints[1:]), start=1):
        route = route_provider.route(orig_pt, dest_pt, region, rng=rng)
        trip_id = f"rt_leg{leg_idx:02d}"
        cycle = synthesize_drive_cycle(
            route=route,
            trip_id=trip_id,
            start_time=cur_time,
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
        )
        violations = cycle.validate()
        if violations:
            raise RuntimeError(f"Generated road-trip leg {trip_id} failed validation: {violations}")

        end_time = cur_time + timedelta(seconds=cycle.duration_s)
        metrics = cycle.summary_metrics()
        cycles[trip_id] = cycle
        day_index = max(0, (cur_time.date() - start_time.date()).days)

        cur_ev_frac = float(cycle.metadata.get("end_ev_frac", cur_ev_frac))
        cur_fuel_frac = float(cycle.metadata.get("end_fuel_frac", cur_fuel_frac))
        if cycle.elevation_m is not None and len(cycle.elevation_m):
            last_elev_m = float(cycle.elevation_m[-1])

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
                    "origin_id": orig_pt.id,
                    "destination_id": dest_pt.id,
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
                    "idm_active_share": cycle.metadata["idm_active_share"],
                    "vehicle_segment": vspec.segment,
                    "vehicle_type": vspec.vehicle_type,
                    "trip_ev_kwh": cycle.metadata.get("trip_ev_kwh", 0.0),
                    "trip_fuel_gal": cycle.metadata.get("trip_fuel_gal", 0.0),
                    "trip_regen_kwh": cycle.metadata.get("trip_regen_kwh", 0.0),
                    "end_range_mi": cycle.metadata.get("end_range_mi", 0.0),
                },
            )
        )
        event_idx += 1
        cur_time = end_time

        # Insert rest / fast-charge / refuel soak between intermediate road-trip legs
        if leg_idx < len(waypoints) - 1 and stop_dwell_min > 0.0:
            snapped = station_by_wp_id.get(dest_pt.id)
            charger_kw = (
                snapped.power_kw
                if (snapped is not None and snapped.power_kw > 0.0)
                else (dest_pt.charger_kw if dest_pt.charger_kw > 0.0 else default_stop_charger_kw)
            )
            plugged = bool(plug_at_stops and charger_kw > 0.0)
            if explicit_vehicle and refuel_at_stops and not plugged:
                # Realistic 6-10 minute gas station fill-up dwell
                dwell_s = float(rng.uniform(360.0, 600.0))
            elif explicit_vehicle and plugged and vspec.usable_ev_kwh > 0.0:
                target_soc = 0.82
                needed_kwh = max(0.0, (target_soc - cur_ev_frac) * vspec.usable_ev_kwh)
                dwell_s = float(np.clip((needed_kwh / max(charger_kw * 0.78, 30.0)) * 3600.0 + 180.0, 600.0, 3300.0))
            else:
                dwell_s = max(300.0, float(rng.normal(stop_dwell_min, min(4.0, stop_dwell_min * 0.15))) * 60.0)
            soak_end = cur_time + timedelta(seconds=dwell_s)

            if plugged and refuel_at_stops:
                stop_type: Literal["park", "charge", "refuel", "charge_and_refuel"] = "charge_and_refuel"
            elif plugged:
                stop_type = "charge"
            elif refuel_at_stops:
                stop_type = "refuel"
            else:
                stop_type = "park"

            start_en = _combined_energy_pct(vspec, cur_ev_frac, cur_fuel_frac)
            start_rng = _nominal_remaining_range_mi(vspec, cur_ev_frac, cur_fuel_frac)
            chg_stats: dict[str, float] = {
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
                    target_soc=0.85,
                )
            if refuel_at_stops and vspec.usable_fuel_gal > 0.0:
                cur_fuel_frac = 1.0
                chg_stats["energy_pct_end"] = round(_combined_energy_pct(vspec, cur_ev_frac, cur_fuel_frac), 2)
                chg_stats["range_mi_end"] = round(_nominal_remaining_range_mi(vspec, cur_ev_frac, cur_fuel_frac), 1)

            stop_gt: dict[str, object] = {
                "location_id": dest_pt.id,
                "location_name": dest_pt.name,
                "location_type": dest_pt.location_type,
                "lat": dest_pt.lat,
                "lon": dest_pt.lon,
                "purpose": "road_trip_stop",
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
                    refueled=bool(refuel_at_stops),
                    ambient_temp_start_c=temp_model.temperature_at(cur_time, lat=dest_pt.lat),
                    ambient_temp_end_c=temp_model.temperature_at(soak_end, lat=dest_pt.lat),
                    ground_truth=stop_gt,
                )
            )
            event_idx += 1
            cur_time = soak_end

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
            "waypoints": [p.id for p in waypoints],
            "snapped_stations": [st.model_dump() for st in station_by_wp_id.values()],
            "route_provider": route_provider.provider_name,
            "weather": getattr(temp_model, "name", weather),
            "weather_condition": weather_condition.name if isinstance(weather_condition, WeatherCondition) else weather_condition,
            "driving_style": style_obj.name,
            "grade_load_factor": grade_load_factor,
            "vehicle": vspec.model_dump(),
        },
    )
    return GeneratedSchedule(manifest=manifest, cycles=cycles)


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


def generate_fleet(
    region: RegionSpec,
    route_provider: RouteProvider,
    n_drivers: int = 10,
    days: int = 7,
    personas: list[str] | None = None,
    start_date: datetime | None = None,
    weather: str | None = None,
    weather_condition: WeatherCondition | str = "dry",
    towing_share: float = 0.0,
    vehicle: VehicleSpec | None = None,
    dt_s: float = 0.05,
    grade_unit: Literal["percent", "fraction"] = "percent",
    seed: int = 42,
    cache_dir: str = "cache",
) -> GeneratedFleet:
    """Generate a multi-driver synthetic customer fleet sampled from the 25/55/20% behavior mix."""
    if n_drivers < 1:
        raise ValueError("n_drivers must be >= 1")
    pool = personas or _compatible_personas_for_region(region)
    if not pool:
        raise ValueError(f"No built-in personas compatible with region {region.name!r}")

    rng = np.random.default_rng(seed)
    schedules: dict[str, GeneratedSchedule] = {}
    driver_records: list[dict[str, object]] = []
    tier_counts = {"calm": 0, "moderate": 0, "aggressive": 0}
    total_trips = 0
    total_km = 0.0
    total_plug_stops = 0
    total_refuel_stops = 0

    for idx in range(1, n_drivers + 1):
        driver_id = f"driver_{idx:03d}"
        persona_name = str(pool[int(rng.integers(0, len(pool)))])
        style_obj = sample_driver_style(rng)
        tier_counts[style_obj.tier] += 1
        driver_seed = int(rng.integers(0, 2**31 - 1))
        driver_load = round(float(rng.uniform(1.35, 2.0)), 2) if (towing_share > 0.0 and rng.random() < towing_share) else 1.0
        driver_vehicle = (
            build_vehicle_spec(
                segment=vehicle.segment,
                vehicle_type=vehicle.vehicle_type,
                ev_range_mi=vehicle.ev_range_mi if vehicle.ev_range_mi > 0.0 else None,
                fuel_range_mi=vehicle.fuel_range_mi if vehicle.fuel_range_mi > 0.0 else None,
                plug_in_cadence=vehicle.plug_in_cadence,
                home_charger_kw=vehicle.home_charger_kw,
                regen_efficiency=vehicle.regen_efficiency,
                rng=rng,
                sample_spread=True,
            )
            if vehicle is not None
            else None
        )

        sched = generate_schedule(
            region=region,
            route_provider=route_provider,
            persona=persona_name,
            days=days,
            start_date=start_date,
            weather=weather,
            weather_condition=weather_condition,
            driving_style_override=style_obj,
            grade_load_factor=driver_load,
            vehicle=driver_vehicle,
            dt_s=dt_s,
            grade_unit=grade_unit,
            seed=driver_seed,
            cache_dir=cache_dir,
        )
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

        driver_records.append(
            {
                "driver_id": driver_id,
                "persona": persona_name,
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
                "schedule_path": f"{driver_id}/schedule.json",
            }
        )

    fleet_manifest: dict[str, object] = {
        "region": region.name,
        "seed": seed,
        "days": days,
        "n_drivers": n_drivers,
        "route_provider": route_provider.provider_name,
        "weather": weather or "climatology",
        "weather_condition": weather_condition.name if isinstance(weather_condition, WeatherCondition) else weather_condition,
        "vehicle": vehicle.model_dump() if vehicle is not None else None,
        "tier_counts": tier_counts,
        "summary": {
            "total_trips": total_trips,
            "total_distance_km": round(total_km, 2),
            "total_charge_stops": total_plug_stops,
            "total_refuel_stops": total_refuel_stops,
        },
        "drivers": driver_records,
    }
    return GeneratedFleet(fleet_manifest=fleet_manifest, schedules=schedules)
