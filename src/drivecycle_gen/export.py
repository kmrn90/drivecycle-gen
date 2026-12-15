"""Exporters for NumPy (.npz), MATLAB (.mat), variable-step stitched cycles, and JSON manifests."""

from __future__ import annotations

import csv
import io
import json
import math
import zipfile
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.io import savemat

from drivecycle_gen.models import DriveCycle, SoakEventRecord, TripEventRecord
from drivecycle_gen.scheduler import GeneratedFleet, GeneratedSchedule


def export_cycle_npz(
    cycle: DriveCycle,
    path: Path | str,
    grade_unit: Literal["percent", "fraction"] = "percent",
) -> Path:
    """Save a DriveCycle to compressed NumPy .npz format (including elevation & plug-in channels)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grade = cycle.grade_pct if grade_unit == "percent" else (cycle.grade_pct / 100.0)
    n = len(cycle.time_s)
    payload: dict[str, np.ndarray] = {
        "time": cycle.time_s.astype(np.float64),
        "vel": cycle.vel_mps.astype(np.float64),
        "accel": cycle.accel_mps2.astype(np.float64),
        "grade": grade.astype(np.float64),
        "elevation": (
            cycle.elevation_m.astype(np.float64)
            if cycle.elevation_m is not None
            else np.zeros(n, dtype=np.float64)
        ),
        "ambient_temp": cycle.ambient_temp_c.astype(np.float64),
        "plugged_in": (
            cycle.plugged_in.astype(np.float64)
            if cycle.plugged_in is not None
            else np.zeros(n, dtype=np.float64)
        ),
        "charger_kw": (
            cycle.charger_kw.astype(np.float64)
            if cycle.charger_kw is not None
            else np.zeros(n, dtype=np.float64)
        ),
        "refueling": (
            cycle.refueling.astype(np.float64)
            if cycle.refueling is not None
            else np.zeros(n, dtype=np.float64)
        ),
        "dt": np.array([cycle.dt_s], dtype=np.float64),
    }
    if cycle.wheel_power_kw is not None:
        payload["wheel_power_kw"] = cycle.wheel_power_kw.astype(np.float64)
    if cycle.aux_power_kw is not None:
        payload["aux_power_kw"] = cycle.aux_power_kw.astype(np.float64)
    if cycle.battery_temp_c is not None:
        payload["battery_temp_c"] = cycle.battery_temp_c.astype(np.float64)
    if cycle.headwind_mps is not None:
        payload["headwind_mps"] = cycle.headwind_mps.astype(np.float64)
    if cycle.crosswind_mps is not None:
        payload["crosswind_mps"] = cycle.crosswind_mps.astype(np.float64)
    if cycle.est_range_mi is not None:
        payload["est_range_mi"] = cycle.est_range_mi.astype(np.float64)
    if cycle.ev_range_rem_mi is not None:
        payload["ev_range_rem_mi"] = cycle.ev_range_rem_mi.astype(np.float64)
    if cycle.fuel_range_rem_mi is not None:
        payload["fuel_range_rem_mi"] = cycle.fuel_range_rem_mi.astype(np.float64)
    if cycle.energy_pct is not None:
        payload["energy_pct"] = cycle.energy_pct.astype(np.float64)
    if cycle.lat is not None and cycle.lon is not None:
        payload["lat"] = cycle.lat.astype(np.float64)
        payload["lon"] = cycle.lon.astype(np.float64)
    if cycle.speed_limit_mps is not None:
        payload["speed_limit"] = cycle.speed_limit_mps.astype(np.float64)
    np.savez_compressed(out_path, **payload)
    return out_path


def export_cycle_geo_json(cycle: DriveCycle, path: Path | str, trace_step_s: float = 2.0) -> Path:
    """Save traffic-colored route segments and a downsampled GPS playback trace for map visualization."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stride = max(1, int(round(trace_step_s / max(cycle.dt_s, 1e-6))))
    trace = {
        "t": [round(float(x), 1) for x in cycle.time_s[::stride]],
        "v_kph": [round(float(x) * 3.6, 1) for x in cycle.vel_mps[::stride]],
        "a": [round(float(x), 2) for x in cycle.accel_mps2[::stride]],
        "g": [round(float(x), 2) for x in cycle.grade_pct[::stride]],
        "elev_m": [round(float(x), 1) for x in cycle.elevation_m[::stride]] if cycle.elevation_m is not None else [],
        "temp_c": [round(float(x), 1) for x in cycle.ambient_temp_c[::stride]],
        "aux_kw": [round(float(x), 2) for x in cycle.aux_power_kw[::stride]] if cycle.aux_power_kw is not None else [],
        "headwind_mps": [round(float(x), 2) for x in cycle.headwind_mps[::stride]] if cycle.headwind_mps is not None else [],
        "plugged_in": [int(round(float(x))) for x in cycle.plugged_in[::stride]] if cycle.plugged_in is not None else [],
        "lat": [round(float(x), 5) for x in cycle.lat[::stride]] if cycle.lat is not None else [],
        "lon": [round(float(x), 5) for x in cycle.lon[::stride]] if cycle.lon is not None else [],
        "sl_kph": [round(float(x) * 3.6, 1) for x in cycle.speed_limit_mps[::stride]]
        if cycle.speed_limit_mps is not None
        else [],
    }
    out_path.write_text(
        json.dumps(
            {
                "trip_id": cycle.trip_id,
                "segments": cycle.route_segments_summary,
                "trace": trace,
            },
            separators=(",", ":"),
        )
    )
    return out_path


def export_cycle_mat(
    cycle: DriveCycle,
    path: Path | str,
    grade_unit: Literal["percent", "fraction"] = "percent",
) -> Path:
    """Save a DriveCycle to MATLAB .mat format as standard column vectors."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grade = cycle.grade_pct if grade_unit == "percent" else (cycle.grade_pct / 100.0)
    n = len(cycle.time_s)
    mat_payload: dict[str, object] = {
        "cyc_time": cycle.time_s.reshape(-1, 1).astype(np.float64),
        "cyc_vel": cycle.vel_mps.reshape(-1, 1).astype(np.float64),
        "cyc_accel": cycle.accel_mps2.reshape(-1, 1).astype(np.float64),
        "cyc_grade": grade.reshape(-1, 1).astype(np.float64),
        "cyc_elev": (
            cycle.elevation_m.reshape(-1, 1).astype(np.float64)
            if cycle.elevation_m is not None
            else np.zeros((n, 1), dtype=np.float64)
        ),
        "cyc_amb_temp": cycle.ambient_temp_c.reshape(-1, 1).astype(np.float64),
        "cyc_plugged_in": (
            cycle.plugged_in.reshape(-1, 1).astype(np.float64)
            if cycle.plugged_in is not None
            else np.zeros((n, 1), dtype=np.float64)
        ),
        "cyc_charger_kw": (
            cycle.charger_kw.reshape(-1, 1).astype(np.float64)
            if cycle.charger_kw is not None
            else np.zeros((n, 1), dtype=np.float64)
        ),
        "cyc_refueling": (
            cycle.refueling.reshape(-1, 1).astype(np.float64)
            if cycle.refueling is not None
            else np.zeros((n, 1), dtype=np.float64)
        ),
        "cyc_dt": np.array([[cycle.dt_s]], dtype=np.float64),
        "cyc_distance_m": np.array([[cycle.distance_m]], dtype=np.float64),
        "cyc_duration_s": np.array([[cycle.duration_s]], dtype=np.float64),
        "cyc_grade_unit": grade_unit,
    }
    if cycle.wheel_power_kw is not None:
        mat_payload["cyc_wheel_power_kw"] = cycle.wheel_power_kw.reshape(-1, 1).astype(np.float64)
    if cycle.aux_power_kw is not None:
        mat_payload["cyc_aux_power_kw"] = cycle.aux_power_kw.reshape(-1, 1).astype(np.float64)
    if cycle.battery_temp_c is not None:
        mat_payload["cyc_battery_temp_c"] = cycle.battery_temp_c.reshape(-1, 1).astype(np.float64)
    if cycle.headwind_mps is not None:
        mat_payload["cyc_headwind_mps"] = cycle.headwind_mps.reshape(-1, 1).astype(np.float64)
    if cycle.crosswind_mps is not None:
        mat_payload["cyc_crosswind_mps"] = cycle.crosswind_mps.reshape(-1, 1).astype(np.float64)
    if cycle.est_range_mi is not None:
        mat_payload["cyc_est_range_mi"] = cycle.est_range_mi.reshape(-1, 1).astype(np.float64)
    if cycle.ev_range_rem_mi is not None:
        mat_payload["cyc_ev_range_rem_mi"] = cycle.ev_range_rem_mi.reshape(-1, 1).astype(np.float64)
    if cycle.fuel_range_rem_mi is not None:
        mat_payload["cyc_fuel_range_rem_mi"] = cycle.fuel_range_rem_mi.reshape(-1, 1).astype(np.float64)
    if cycle.energy_pct is not None:
        mat_payload["cyc_energy_pct"] = cycle.energy_pct.reshape(-1, 1).astype(np.float64)
    savemat(out_path, mat_payload, do_compression=True)
    return out_path


def stitch_continuous_cycle(
    generated: GeneratedSchedule,
    soak_dt_s: float = 60.0,
) -> DriveCycle:
    """Stitch all trips and parked/charging/refueling soaks into one variable-step continuous DriveCycle.

    Preserves full driving resolution (`dt_s`, e.g. 0.05 s) during trips and uses coarse
    `soak_dt_s` (default 60 s) steps during parked/overnight charging/refueling windows,
    with crisp 1 s boundary edges so `plugged_in`, `charger_kw`, and `refueling` transitions
    are razor-sharp while keeping 7-day files compact (~2-6 MB).

    Carries every signal the per-trip cycles do, including `ev_range_rem_mi`, `fuel_range_rem_mi`,
    `crosswind_mps`, `lat` and `lon`; while parked the vehicle holds its position and the ranges move
    only with charging and refuelling. Ambient temperature follows the soak's recorded profile.
    """
    t0_wall = generated.manifest.start_time
    drive_dt = float(generated.manifest.dt_s)
    # A trip ends at the instant the next soak starts (and the reverse): samples closer than this are one
    # instant, and keeping both would give two rows with the same printed timestamp.
    min_gap_s = min(0.002, 0.25 * drive_dt) if drive_dt > 0.0 else 0.002
    names = (
        "t", "v", "a", "g", "elev", "amb", "plug", "chg", "ref", "wp", "aux", "batt",
        "hw", "cw", "rng", "ev_rng", "fuel_rng", "en", "lat", "lon",
    )  # fmt: skip
    parts: dict[str, list[np.ndarray]] = {k: [] for k in names}

    trip_cycles = [
        generated.cycles[ev.trip_id]
        for ev in generated.manifest.events
        if isinstance(ev, TripEventRecord) and ev.trip_id in generated.cycles
    ]
    has_split = any(c.ev_range_rem_mi is not None or c.fuel_range_rem_mi is not None for c in trip_cycles)
    has_pos = any(c.lat is not None and c.lon is not None for c in trip_cycles)
    has_cw = any(c.crosswind_mps is not None for c in trip_cycles)
    veh = generated.manifest.ground_truth.get("vehicle") or {}
    veh_kwh = float(veh.get("usable_ev_kwh") or 0.0)
    ev_mi_per_kwh = (float(veh.get("ev_range_mi") or 0.0) / veh_kwh) if veh_kwh > 0.0 else 0.0

    last_t = -math.inf
    last_elev = 200.0
    last_range = 0.0
    last_ev_rng = 0.0
    last_fuel_rng = 0.0
    last_energy_pct = 100.0
    last_batt_temp = 20.0
    last_lat = 0.0
    last_lon = 0.0

    def _first(arr: np.ndarray | None, default: float) -> float:
        return float(arr[0]) if arr is not None and len(arr) else default

    # Prime the parked state from the first trip, for a soak that precedes it
    if trip_cycles:
        c0 = trip_cycles[0]
        last_elev = _first(c0.elevation_m, last_elev)
        last_range = _first(c0.est_range_mi, last_range)
        last_ev_rng = _first(c0.ev_range_rem_mi, last_ev_rng)
        last_fuel_rng = _first(c0.fuel_range_rem_mi, last_fuel_rng)
        last_energy_pct = _first(c0.energy_pct, last_energy_pct)
        last_batt_temp = _first(c0.battery_temp_c, _first(c0.ambient_temp_c, last_batt_temp))
        last_lat = _first(c0.lat, last_lat)
        last_lon = _first(c0.lon, last_lon)

    def _append_block(block: dict[str, np.ndarray]) -> None:
        nonlocal last_t
        t_b = block["t"]
        if len(t_b) == 0:
            return
        mask = t_b > last_t + min_gap_s
        if not np.any(mask):
            return
        for key in names:
            parts[key].append(np.asarray(block[key], dtype=float)[mask])
        last_t = float(t_b[mask][-1])

    for ev in generated.manifest.events:
        ev_offset_s = (ev.start_time - t0_wall).total_seconds()
        if isinstance(ev, TripEventRecord):
            cyc = generated.cycles[ev.trip_id]
            n = len(cyc.time_s)

            def _or(arr: np.ndarray | None, fill: float) -> np.ndarray:
                return arr if arr is not None else np.full(n, fill, dtype=float)

            block = {
                "t": ev_offset_s + cyc.time_s,
                "v": cyc.vel_mps,
                "a": cyc.accel_mps2,
                "g": cyc.grade_pct,
                "elev": _or(cyc.elevation_m, last_elev),
                "amb": cyc.ambient_temp_c,
                "plug": _or(cyc.plugged_in, 0.0),
                "chg": _or(cyc.charger_kw, 0.0),
                "ref": _or(cyc.refueling, 0.0),
                "wp": _or(cyc.wheel_power_kw, 0.0),
                "aux": _or(cyc.aux_power_kw, 0.0),
                "batt": cyc.battery_temp_c if cyc.battery_temp_c is not None else cyc.ambient_temp_c,
                "hw": _or(cyc.headwind_mps, 0.0),
                "cw": _or(cyc.crosswind_mps, 0.0),
                "rng": _or(cyc.est_range_mi, last_range),
                "ev_rng": _or(cyc.ev_range_rem_mi, last_ev_rng),
                "fuel_rng": _or(cyc.fuel_range_rem_mi, last_fuel_rng),
                "en": _or(cyc.energy_pct, last_energy_pct),
                "lat": _or(cyc.lat, last_lat),
                "lon": _or(cyc.lon, last_lon),
            }
            _append_block(block)
            if n > 0:
                last_elev = float(block["elev"][-1])
                last_range = float(block["rng"][-1])
                last_ev_rng = float(block["ev_rng"][-1])
                last_fuel_rng = float(block["fuel_rng"][-1])
                last_energy_pct = float(block["en"][-1])
                last_batt_temp = float(block["batt"][-1])
                last_lat = float(block["lat"][-1])
                last_lon = float(block["lon"][-1])
        elif isinstance(ev, SoakEventRecord):
            # Exact wall-clock length: `duration_s` is rounded to 0.1 s, which left the soak's last sample
            # up to 50 ms before or after the first sample of the trip that follows it.
            dur = max(1.0, (ev.end_time - ev.start_time).total_seconds())
            step = max(1.0, float(soak_dt_s))
            # Build strictly increasing timestamps with crisp 1 s boundary edges for clean step transitions
            pts: list[float] = [0.0]
            if dur > 2.0:
                pts.append(1.0)
            cur = step
            while cur < dur - 1.0:
                if cur > pts[-1] + 1e-6:
                    pts.append(cur)
                cur += step
            if dur > 2.0 and (dur - 1.0) > pts[-1] + 1e-6:
                pts.append(dur - 1.0)
            if dur > pts[-1] + 1e-6:
                pts.append(dur)
            rel_t = np.asarray(pts, dtype=float)
            n = len(rel_t)
            frac = rel_t / max(dur, 1.0)

            gt = ev.ground_truth
            soak_elev = float(gt.get("elevation_m", last_elev))
            profile = gt.get("ambient_profile_c")
            profile_step = float(gt.get("ambient_profile_step_s") or 0.0)
            if profile and len(profile) >= 2 and profile_step > 0.0:
                # Recorded through the soak, so a weekend parked shows its nights and afternoons
                amb_b = np.interp(rel_t, np.arange(len(profile), dtype=float) * profile_step, np.asarray(profile, dtype=float))
            else:
                amb_b = ev.ambient_temp_start_c + frac * (ev.ambient_temp_end_c - ev.ambient_temp_start_c)

            # Ramp charger power cleanly: drops to 0 kW once target SOC is reached during long overnight soak
            charge_active_s = float(gt.get("charge_active_s", dur if ev.plugged_in else 0.0))
            if ev.plugged_in and ev.charger_kw > 0.0:
                chg_b = np.where(rel_t <= charge_active_s + 1e-6, float(ev.charger_kw), 0.0)
                chg_frac = np.clip(rel_t / max(charge_active_s, 1.0), 0.0, 1.0)
            else:
                chg_b = np.zeros(n, dtype=float)
                chg_frac = frac

            start_en = float(gt.get("energy_pct_start", last_energy_pct))
            end_en = float(gt.get("energy_pct_end", start_en))
            start_rng = float(gt.get("range_mi_start", last_range))
            end_rng = float(gt.get("range_mi_end", start_rng))
            ramp = chg_frac if ev.plugged_in else frac
            en_b = start_en + ramp * (end_en - start_en)

            # Charging adds electric range (while the charger is active); refuelling adds fuel range
            delta_rng = end_rng - start_rng
            if ev.plugged_in and ev.refueled:
                ev_delta = float(np.clip(float(gt.get("energy_added_kwh", 0.0)) * ev_mi_per_kwh, 0.0, max(0.0, delta_rng)))
                fuel_delta = delta_rng - ev_delta
            elif ev.refueled:
                ev_delta, fuel_delta = 0.0, delta_rng
            else:
                ev_delta, fuel_delta = delta_rng, 0.0
            ev_rng_b = last_ev_rng + chg_frac * ev_delta
            fuel_rng_b = last_fuel_rng + frac * fuel_delta
            rng_b = start_rng + chg_frac * ev_delta + frac * fuel_delta

            start_bt = float(gt.get("pack_temp_start_c", last_batt_temp))
            end_bt = float(gt.get("pack_temp_end_c", ev.ambient_temp_end_c))

            z = np.zeros(n, dtype=float)
            _append_block(
                {
                    "t": ev_offset_s + rel_t,
                    "v": z, "a": z, "g": z, "wp": z, "aux": z, "hw": z, "cw": z,
                    "elev": np.full(n, soak_elev, dtype=float),
                    "amb": amb_b,
                    "plug": np.full(n, 1.0 if ev.plugged_in else 0.0, dtype=float),
                    "chg": chg_b,
                    "ref": np.full(n, 1.0 if ev.refueled else 0.0, dtype=float),
                    "batt": start_bt + frac * (end_bt - start_bt),
                    "rng": rng_b,
                    "ev_rng": ev_rng_b,
                    "fuel_rng": fuel_rng_b,
                    "en": en_b,
                    "lat": np.full(n, float(gt.get("lat", last_lat)), dtype=float),
                    "lon": np.full(n, float(gt.get("lon", last_lon)), dtype=float),
                }  # fmt: skip
            )
            last_elev = soak_elev
            last_energy_pct = end_en
            last_range = end_rng
            last_ev_rng = float(ev_rng_b[-1])
            last_fuel_rng = float(fuel_rng_b[-1])
            last_batt_temp = end_bt

    if not parts["t"]:
        raise ValueError("Cannot stitch an empty schedule with zero events")

    cat = {k: np.concatenate(v) for k, v in parts.items()}
    return DriveCycle(
        trip_id="full_cycle",
        time_s=cat["t"],
        vel_mps=cat["v"],
        accel_mps2=cat["a"],
        grade_pct=cat["g"],
        ambient_temp_c=cat["amb"],
        dt_s=generated.manifest.dt_s,
        lat=cat["lat"] if has_pos else None,
        lon=cat["lon"] if has_pos else None,
        elevation_m=cat["elev"],
        plugged_in=cat["plug"],
        charger_kw=cat["chg"],
        refueling=cat["ref"],
        wheel_power_kw=cat["wp"],
        aux_power_kw=cat["aux"],
        battery_temp_c=cat["batt"],
        headwind_mps=cat["hw"],
        crosswind_mps=cat["cw"] if has_cw else None,
        est_range_mi=cat["rng"],
        ev_range_rem_mi=cat["ev_rng"] if has_split else None,
        fuel_range_rem_mi=cat["fuel_rng"] if has_split else None,
        energy_pct=cat["en"],
        metadata={
            "variable_step": True,
            "drive_dt_s": generated.manifest.dt_s,
            "soak_dt_s": soak_dt_s,
            "region": generated.manifest.region,
            "days": generated.manifest.days,
        },
    )


VALID_EXPORT_FORMATS: tuple[str, ...] = ("npz", "mat", "csv")


def export_cycle_csv(
    cycle: DriveCycle,
    path: Path | str,
    grade_unit: Literal["percent", "fraction"] = "percent",
) -> Path:
    """Write a DriveCycle as UTF-8 CSV."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(export_cycle_csv_bytes(cycle, grade_unit=grade_unit))
    return out


def export_schedule(
    generated: GeneratedSchedule,
    out_dir: Path | str,
    formats: tuple[str, ...] = ("npz", "mat"),
    export_stitched: bool = True,
    soak_dt_s: float = 60.0,
) -> Path:
    """Write per-trip cycles, variable-step stitched full_cycle, and schedule.json manifest to out_dir."""
    norm_formats = tuple(dict.fromkeys(f.strip().lower() for f in formats if f and f.strip()))
    if not norm_formats:
        raise ValueError(
            f"At least one export format is required. Valid formats: {', '.join(VALID_EXPORT_FORMATS)}"
        )
    unknown = [f for f in norm_formats if f not in VALID_EXPORT_FORMATS]
    if unknown:
        raise ValueError(
            f"Unknown export format(s): {', '.join(unknown)}. Valid formats: {', '.join(VALID_EXPORT_FORMATS)}"
        )

    root = Path(out_dir)
    trips_dir = root / "trips"
    trips_dir.mkdir(parents=True, exist_ok=True)
    grade_unit = generated.manifest.grade_unit

    for event in generated.manifest.events:
        if not isinstance(event, TripEventRecord):
            continue
        cycle = generated.cycles[event.trip_id]
        files: dict[str, str] = {}
        if "npz" in norm_formats:
            p = export_cycle_npz(cycle, trips_dir / f"{event.trip_id}.npz", grade_unit=grade_unit)
            files["npz"] = str(p.relative_to(root))
        if "mat" in norm_formats:
            p = export_cycle_mat(cycle, trips_dir / f"{event.trip_id}.mat", grade_unit=grade_unit)
            files["mat"] = str(p.relative_to(root))
        if "csv" in norm_formats:
            p = export_cycle_csv(cycle, trips_dir / f"{event.trip_id}.csv", grade_unit=grade_unit)
            files["csv"] = str(p.relative_to(root))
        if cycle.route_segments_summary:
            p = export_cycle_geo_json(cycle, trips_dir / f"{event.trip_id}_geo.json")
            files["geo"] = str(p.relative_to(root))
        event.cycle_files = files

    if export_stitched and generated.manifest.events:
        stitched = stitch_continuous_cycle(generated, soak_dt_s=soak_dt_s)
        stitched_files: dict[str, str] = {}
        if "npz" in norm_formats:
            sp = export_cycle_npz(stitched, root / "full_cycle.npz", grade_unit=grade_unit)
            stitched_files["npz"] = str(sp.relative_to(root))
        if "mat" in norm_formats:
            sp = export_cycle_mat(stitched, root / "full_cycle.mat", grade_unit=grade_unit)
            stitched_files["mat"] = str(sp.relative_to(root))
        if "csv" in norm_formats:
            sp = export_cycle_csv(stitched, root / "full_cycle.csv", grade_unit=grade_unit)
            stitched_files["csv"] = str(sp.relative_to(root))
        generated.manifest.ground_truth["stitched_cycle_files"] = stitched_files
        generated.manifest.ground_truth["soak_dt_s"] = soak_dt_s

    manifest_path = root / "schedule.json"
    manifest_path.write_text(generated.manifest.model_dump_json(indent=2))
    return manifest_path


def export_cycle_csv_bytes(
    cycle: DriveCycle,
    grade_unit: Literal["percent", "fraction"] = "percent",
) -> bytes:
    """Serialize a DriveCycle to UTF-8 CSV bytes."""
    n = len(cycle.time_s)
    grade_col = "grade_frac" if grade_unit == "fraction" else "grade_pct"
    grade_vals = (cycle.grade_pct / 100.0) if grade_unit == "fraction" else cycle.grade_pct
    grade_fmt = "{:.5f}" if grade_unit == "fraction" else "{:.3f}"
    elev = cycle.elevation_m if cycle.elevation_m is not None else np.zeros(n, dtype=np.float64)
    hw = cycle.headwind_mps if cycle.headwind_mps is not None else np.zeros(n, dtype=np.float64)
    wp = cycle.wheel_power_kw if cycle.wheel_power_kw is not None else np.zeros(n, dtype=np.float64)
    aux = cycle.aux_power_kw if cycle.aux_power_kw is not None else np.zeros(n, dtype=np.float64)
    batt = cycle.battery_temp_c if cycle.battery_temp_c is not None else cycle.ambient_temp_c
    plug = cycle.plugged_in if cycle.plugged_in is not None else np.zeros(n, dtype=np.float64)
    chg = cycle.charger_kw if cycle.charger_kw is not None else np.zeros(n, dtype=np.float64)
    ref = cycle.refueling if cycle.refueling is not None else np.zeros(n, dtype=np.float64)
    rng = cycle.est_range_mi if cycle.est_range_mi is not None else np.zeros(n, dtype=np.float64)
    en = cycle.energy_pct if cycle.energy_pct is not None else np.zeros(n, dtype=np.float64)
    ev_rng = cycle.ev_range_rem_mi if cycle.ev_range_rem_mi is not None else np.zeros(n, dtype=np.float64)
    fuel_rng = cycle.fuel_range_rem_mi if cycle.fuel_range_rem_mi is not None else np.zeros(n, dtype=np.float64)

    sio = io.StringIO()
    sio.write(
        f"time_s,vel_mps,accel_mps2,{grade_col},elevation_m,ambient_temp_c,battery_temp_c,"
        "headwind_mps,wheel_power_kw,aux_power_kw,plugged_in,charger_kw,"
        "refueling,est_range_mi,energy_pct,ev_range_rem_mi,fuel_range_rem_mi\n"
    )
    # Milliseconds on time_s: a trip that starts off a whole second keeps evenly spaced timestamps
    rows = [
        f"{cycle.time_s[i]:.3f},{cycle.vel_mps[i]:.4f},{cycle.accel_mps2[i]:.4f},"
        f"{grade_fmt.format(grade_vals[i])},{elev[i]:.2f},{cycle.ambient_temp_c[i]:.2f},{batt[i]:.2f},"
        f"{hw[i]:.3f},{wp[i]:.3f},{aux[i]:.3f},{int(round(plug[i]))},{chg[i]:.2f},"
        f"{int(round(ref[i]))},{rng[i]:.2f},{en[i]:.2f},{ev_rng[i]:.2f},{fuel_rng[i]:.2f}\n"
        for i in range(n)
    ]
    sio.writelines(rows)
    return sio.getvalue().encode("utf-8")


def export_cycle_npz_bytes(
    cycle: DriveCycle,
    grade_unit: Literal["percent", "fraction"] = "percent",
) -> bytes:
    """Serialize a DriveCycle to compressed NumPy .npz bytes in memory."""
    grade = cycle.grade_pct if grade_unit == "percent" else (cycle.grade_pct / 100.0)
    n = len(cycle.time_s)
    payload: dict[str, np.ndarray] = {
        "time": cycle.time_s.astype(np.float64),
        "vel": cycle.vel_mps.astype(np.float64),
        "accel": cycle.accel_mps2.astype(np.float64),
        "grade": grade.astype(np.float64),
        "elevation": (
            cycle.elevation_m.astype(np.float64)
            if cycle.elevation_m is not None
            else np.zeros(n, dtype=np.float64)
        ),
        "ambient_temp": cycle.ambient_temp_c.astype(np.float64),
        "plugged_in": (
            cycle.plugged_in.astype(np.float64)
            if cycle.plugged_in is not None
            else np.zeros(n, dtype=np.float64)
        ),
        "charger_kw": (
            cycle.charger_kw.astype(np.float64)
            if cycle.charger_kw is not None
            else np.zeros(n, dtype=np.float64)
        ),
        "refueling": (
            cycle.refueling.astype(np.float64)
            if cycle.refueling is not None
            else np.zeros(n, dtype=np.float64)
        ),
        "dt": np.array([cycle.dt_s], dtype=np.float64),
    }
    if cycle.wheel_power_kw is not None:
        payload["wheel_power_kw"] = cycle.wheel_power_kw.astype(np.float64)
    if cycle.aux_power_kw is not None:
        payload["aux_power_kw"] = cycle.aux_power_kw.astype(np.float64)
    if cycle.battery_temp_c is not None:
        payload["battery_temp_c"] = cycle.battery_temp_c.astype(np.float64)
    if cycle.headwind_mps is not None:
        payload["headwind_mps"] = cycle.headwind_mps.astype(np.float64)
    if cycle.crosswind_mps is not None:
        payload["crosswind_mps"] = cycle.crosswind_mps.astype(np.float64)
    if cycle.est_range_mi is not None:
        payload["est_range_mi"] = cycle.est_range_mi.astype(np.float64)
    if cycle.ev_range_rem_mi is not None:
        payload["ev_range_rem_mi"] = cycle.ev_range_rem_mi.astype(np.float64)
    if cycle.fuel_range_rem_mi is not None:
        payload["fuel_range_rem_mi"] = cycle.fuel_range_rem_mi.astype(np.float64)
    if cycle.energy_pct is not None:
        payload["energy_pct"] = cycle.energy_pct.astype(np.float64)
    if cycle.lat is not None and cycle.lon is not None:
        payload["lat"] = cycle.lat.astype(np.float64)
        payload["lon"] = cycle.lon.astype(np.float64)
    if cycle.speed_limit_mps is not None:
        payload["speed_limit"] = cycle.speed_limit_mps.astype(np.float64)
    buf = io.BytesIO()
    np.savez_compressed(buf, **payload)
    return buf.getvalue()


def export_cycle_mat_bytes(
    cycle: DriveCycle,
    grade_unit: Literal["percent", "fraction"] = "percent",
) -> bytes:
    """Serialize a DriveCycle to compressed MATLAB .mat bytes in memory."""
    grade = cycle.grade_pct if grade_unit == "percent" else (cycle.grade_pct / 100.0)
    n = len(cycle.time_s)
    mat_payload: dict[str, object] = {
        "cyc_time": cycle.time_s.reshape(-1, 1).astype(np.float64),
        "cyc_vel": cycle.vel_mps.reshape(-1, 1).astype(np.float64),
        "cyc_accel": cycle.accel_mps2.reshape(-1, 1).astype(np.float64),
        "cyc_grade": grade.reshape(-1, 1).astype(np.float64),
        "cyc_elev": (
            cycle.elevation_m.reshape(-1, 1).astype(np.float64)
            if cycle.elevation_m is not None
            else np.zeros((n, 1), dtype=np.float64)
        ),
        "cyc_amb_temp": cycle.ambient_temp_c.reshape(-1, 1).astype(np.float64),
        "cyc_plugged_in": (
            cycle.plugged_in.reshape(-1, 1).astype(np.float64)
            if cycle.plugged_in is not None
            else np.zeros((n, 1), dtype=np.float64)
        ),
        "cyc_charger_kw": (
            cycle.charger_kw.reshape(-1, 1).astype(np.float64)
            if cycle.charger_kw is not None
            else np.zeros((n, 1), dtype=np.float64)
        ),
        "cyc_refueling": (
            cycle.refueling.reshape(-1, 1).astype(np.float64)
            if cycle.refueling is not None
            else np.zeros((n, 1), dtype=np.float64)
        ),
        "cyc_dt": np.array([[cycle.dt_s]], dtype=np.float64),
        "cyc_distance_m": np.array([[cycle.distance_m]], dtype=np.float64),
        "cyc_duration_s": np.array([[cycle.duration_s]], dtype=np.float64),
        "cyc_grade_unit": grade_unit,
    }
    if cycle.wheel_power_kw is not None:
        mat_payload["cyc_wheel_power_kw"] = cycle.wheel_power_kw.reshape(-1, 1).astype(np.float64)
    if cycle.aux_power_kw is not None:
        mat_payload["cyc_aux_power_kw"] = cycle.aux_power_kw.reshape(-1, 1).astype(np.float64)
    if cycle.battery_temp_c is not None:
        mat_payload["cyc_battery_temp_c"] = cycle.battery_temp_c.reshape(-1, 1).astype(np.float64)
    if cycle.headwind_mps is not None:
        mat_payload["cyc_headwind_mps"] = cycle.headwind_mps.reshape(-1, 1).astype(np.float64)
    if cycle.crosswind_mps is not None:
        mat_payload["cyc_crosswind_mps"] = cycle.crosswind_mps.reshape(-1, 1).astype(np.float64)
    if cycle.est_range_mi is not None:
        mat_payload["cyc_est_range_mi"] = cycle.est_range_mi.reshape(-1, 1).astype(np.float64)
    if cycle.ev_range_rem_mi is not None:
        mat_payload["cyc_ev_range_rem_mi"] = cycle.ev_range_rem_mi.reshape(-1, 1).astype(np.float64)
    if cycle.fuel_range_rem_mi is not None:
        mat_payload["cyc_fuel_range_rem_mi"] = cycle.fuel_range_rem_mi.reshape(-1, 1).astype(np.float64)
    if cycle.energy_pct is not None:
        mat_payload["cyc_energy_pct"] = cycle.energy_pct.reshape(-1, 1).astype(np.float64)
    buf = io.BytesIO()
    savemat(buf, mat_payload, do_compression=True)
    return buf.getvalue()


def export_fleet_zip_bytes(
    fleet: GeneratedFleet,
    formats: tuple[str, ...] = ("csv",),
    soak_dt_s: float = 60.0,
) -> bytes:
    """Package a full fleet simulation into an in-memory ZIP archive.

    Archive layout:
      - `fleet_manifest.json`
      - `drivers_summary.csv`
      - `drivers/<driver_id>/schedule.json`
      - `drivers/<driver_id>/full_cycle.{csv,mat,npz}` (for each requested format)
    """
    valid_formats = tuple(f.lower() for f in formats if f.lower() in ("csv", "mat", "npz"))
    if not valid_formats:
        valid_formats = ("csv",)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        # In the archive each driver's files sit under drivers/<id>/, so the manifest's paths say so
        zip_manifest = dict(fleet.fleet_manifest)
        zip_manifest["drivers"] = [
            {**drv, "schedule_path": f"drivers/{drv['driver_id']}/schedule.json"} if isinstance(drv, dict) and drv.get("driver_id") else drv
            for drv in (fleet.fleet_manifest.get("drivers") or [])
        ]
        zf.writestr("fleet_manifest.json", json.dumps(zip_manifest, indent=2))

        # Per-driver summary CSV
        drv_rows = fleet.fleet_manifest.get("drivers") or []
        csv_buf = io.StringIO()
        fieldnames = [
            "driver_id",
            "archetype",
            "driving_tier",
            "driving_style",
            "plug_in_cadence",
            "grade_load_factor",
            "home_name",
            "work_name",
            "trips",
            "distance_km",
            "distance_mi",
            "mean_speed_kph",
            "max_speed_kph",
            "mean_a_rms_mps2",
            "charge_stops",
            "refuel_stops",
        ]
        writer = csv.DictWriter(csv_buf, fieldnames=fieldnames)
        writer.writeheader()
        for row in drv_rows:  # type: ignore[union-attr]
            d_km = float(row.get("distance_km", 0.0))
            writer.writerow(
                {
                    "driver_id": row.get("driver_id", ""),
                    "archetype": row.get("archetype", ""),
                    "driving_tier": row.get("driving_tier", ""),
                    "driving_style": row.get("driving_style", ""),
                    "plug_in_cadence": row.get("plug_in_cadence", ""),
                    "grade_load_factor": row.get("grade_load_factor", 1.0),
                    "home_name": row.get("home_name", ""),
                    "work_name": row.get("work_name", ""),
                    "trips": row.get("trips", 0),
                    "distance_km": round(d_km, 2),
                    "distance_mi": round(d_km * 0.621371, 2),
                    "mean_speed_kph": row.get("mean_speed_kph", 0.0),
                    "max_speed_kph": row.get("max_speed_kph", 0.0),
                    "mean_a_rms_mps2": row.get("mean_a_rms_mps2", 0.0),
                    "charge_stops": row.get("charge_stops", 0),
                    "refuel_stops": row.get("refuel_stops", 0),
                }
            )
        zf.writestr("drivers_summary.csv", csv_buf.getvalue().encode("utf-8"))

        for driver_id in sorted(fleet.schedules.keys()):
            sched = fleet.schedules[driver_id]
            prefix = f"drivers/{driver_id}"
            zf.writestr(f"{prefix}/schedule.json", sched.manifest.model_dump_json(indent=2))
            if not sched.manifest.events:
                continue
            stitched = stitch_continuous_cycle(sched, soak_dt_s=soak_dt_s)
            grade_unit = sched.manifest.grade_unit
            if "csv" in valid_formats:
                zf.writestr(f"{prefix}/full_cycle.csv", export_cycle_csv_bytes(stitched))
            if "mat" in valid_formats:
                zf.writestr(f"{prefix}/full_cycle.mat", export_cycle_mat_bytes(stitched, grade_unit=grade_unit))
            if "npz" in valid_formats:
                zf.writestr(f"{prefix}/full_cycle.npz", export_cycle_npz_bytes(stitched, grade_unit=grade_unit))

    return buf.getvalue()
