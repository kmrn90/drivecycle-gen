"""Exporters for NumPy (.npz), MATLAB (.mat), variable-step stitched cycles, and JSON manifests."""

from __future__ import annotations

import csv
import io
import json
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
    """
    t0_wall = generated.manifest.start_time
    t_parts: list[np.ndarray] = []
    v_parts: list[np.ndarray] = []
    a_parts: list[np.ndarray] = []
    g_parts: list[np.ndarray] = []
    e_parts: list[np.ndarray] = []
    amb_parts: list[np.ndarray] = []
    plug_parts: list[np.ndarray] = []
    chg_parts: list[np.ndarray] = []
    ref_parts: list[np.ndarray] = []
    wp_parts: list[np.ndarray] = []
    aux_parts: list[np.ndarray] = []
    batt_parts: list[np.ndarray] = []
    hw_parts: list[np.ndarray] = []
    rng_parts: list[np.ndarray] = []
    en_parts: list[np.ndarray] = []

    last_t = -1.0
    last_elev = 200.0
    last_range = 0.0
    last_energy_pct = 100.0
    last_batt_temp = 20.0

    # Prime initial elevation / range from the first trip if a soak precedes it
    for ev in generated.manifest.events:
        if isinstance(ev, TripEventRecord) and ev.trip_id in generated.cycles:
            c0 = generated.cycles[ev.trip_id]
            if c0.elevation_m is not None and len(c0.elevation_m):
                last_elev = float(c0.elevation_m[0])
            if c0.est_range_mi is not None and len(c0.est_range_mi):
                last_range = float(c0.est_range_mi[0])
            if c0.energy_pct is not None and len(c0.energy_pct):
                last_energy_pct = float(c0.energy_pct[0])
            if c0.battery_temp_c is not None and len(c0.battery_temp_c):
                last_batt_temp = float(c0.battery_temp_c[0])
            elif len(c0.ambient_temp_c):
                last_batt_temp = float(c0.ambient_temp_c[0])
            break

    def _append_block(
        t_b: np.ndarray,
        v_b: np.ndarray,
        a_b: np.ndarray,
        g_b: np.ndarray,
        e_b: np.ndarray,
        amb_b: np.ndarray,
        plug_b: np.ndarray,
        chg_b: np.ndarray,
        ref_b: np.ndarray,
        wp_b: np.ndarray,
        aux_b: np.ndarray,
        batt_b: np.ndarray,
        hw_b: np.ndarray,
        rng_b: np.ndarray,
        en_b: np.ndarray,
    ) -> None:
        nonlocal last_t
        if len(t_b) == 0:
            return
        mask = t_b > last_t + 1e-6
        if not np.any(mask):
            return
        t_parts.append(t_b[mask])
        v_parts.append(v_b[mask])
        a_parts.append(a_b[mask])
        g_parts.append(g_b[mask])
        e_parts.append(e_b[mask])
        amb_parts.append(amb_b[mask])
        plug_parts.append(plug_b[mask])
        chg_parts.append(chg_b[mask])
        ref_parts.append(ref_b[mask])
        wp_parts.append(wp_b[mask])
        aux_parts.append(aux_b[mask])
        batt_parts.append(batt_b[mask])
        hw_parts.append(hw_b[mask])
        rng_parts.append(rng_b[mask])
        en_parts.append(en_b[mask])
        last_t = float(t_b[mask][-1])

    for ev in generated.manifest.events:
        ev_offset_s = (ev.start_time - t0_wall).total_seconds()
        if isinstance(ev, TripEventRecord):
            cyc = generated.cycles[ev.trip_id]
            n = len(cyc.time_s)
            t_b = ev_offset_s + cyc.time_s
            e_b = cyc.elevation_m if cyc.elevation_m is not None else np.full(n, last_elev, dtype=float)
            plug_b = cyc.plugged_in if cyc.plugged_in is not None else np.zeros(n, dtype=float)
            chg_b = cyc.charger_kw if cyc.charger_kw is not None else np.zeros(n, dtype=float)
            ref_b = cyc.refueling if cyc.refueling is not None else np.zeros(n, dtype=float)
            wp_b = cyc.wheel_power_kw if cyc.wheel_power_kw is not None else np.zeros(n, dtype=float)
            aux_b = cyc.aux_power_kw if cyc.aux_power_kw is not None else np.zeros(n, dtype=float)
            batt_b = cyc.battery_temp_c if cyc.battery_temp_c is not None else cyc.ambient_temp_c
            hw_b = cyc.headwind_mps if cyc.headwind_mps is not None else np.zeros(n, dtype=float)
            rng_b = cyc.est_range_mi if cyc.est_range_mi is not None else np.full(n, last_range, dtype=float)
            en_b = cyc.energy_pct if cyc.energy_pct is not None else np.full(n, last_energy_pct, dtype=float)
            _append_block(t_b, cyc.vel_mps, cyc.accel_mps2, cyc.grade_pct, e_b, cyc.ambient_temp_c, plug_b, chg_b, ref_b, wp_b, aux_b, batt_b, hw_b, rng_b, en_b)
            if n > 0:
                last_elev = float(e_b[-1])
                last_range = float(rng_b[-1])
                last_energy_pct = float(en_b[-1])
                last_batt_temp = float(batt_b[-1])
        elif isinstance(ev, SoakEventRecord):
            dur = max(1.0, float(ev.duration_s))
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
            t_b = ev_offset_s + rel_t
            n = len(rel_t)
            frac = rel_t / max(dur, 1.0)

            gt = ev.ground_truth
            soak_elev = float(gt.get("elevation_m", last_elev))
            e_b = np.full(n, soak_elev, dtype=float)
            amb_b = ev.ambient_temp_start_c + frac * (ev.ambient_temp_end_c - ev.ambient_temp_start_c)
            plug_b = np.full(n, 1.0 if ev.plugged_in else 0.0, dtype=float)
            ref_b = np.full(n, 1.0 if ev.refueled else 0.0, dtype=float)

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
            rng_b = start_rng + ramp * (end_rng - start_rng)

            start_bt = float(gt.get("pack_temp_start_c", last_batt_temp))
            end_bt = float(gt.get("pack_temp_end_c", ev.ambient_temp_end_c))
            batt_b = start_bt + frac * (end_bt - start_bt)

            z = np.zeros(n, dtype=float)
            _append_block(t_b, z, z, z, e_b, amb_b, plug_b, chg_b, ref_b, z, z, batt_b, z, rng_b, en_b)
            last_elev = soak_elev
            last_energy_pct = end_en
            last_range = end_rng
            last_batt_temp = end_bt

    if not t_parts:
        raise ValueError("Cannot stitch an empty schedule with zero events")

    return DriveCycle(
        trip_id="full_cycle",
        time_s=np.concatenate(t_parts),
        vel_mps=np.concatenate(v_parts),
        accel_mps2=np.concatenate(a_parts),
        grade_pct=np.concatenate(g_parts),
        ambient_temp_c=np.concatenate(amb_parts),
        dt_s=generated.manifest.dt_s,
        elevation_m=np.concatenate(e_parts),
        plugged_in=np.concatenate(plug_parts),
        charger_kw=np.concatenate(chg_parts),
        refueling=np.concatenate(ref_parts),
        wheel_power_kw=np.concatenate(wp_parts),
        aux_power_kw=np.concatenate(aux_parts),
        battery_temp_c=np.concatenate(batt_parts),
        headwind_mps=np.concatenate(hw_parts),
        est_range_mi=np.concatenate(rng_parts),
        energy_pct=np.concatenate(en_parts),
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

    sio = io.StringIO()
    sio.write(
        f"time_s,vel_mps,accel_mps2,{grade_col},elevation_m,ambient_temp_c,battery_temp_c,"
        "headwind_mps,wheel_power_kw,aux_power_kw,plugged_in,charger_kw,"
        "refueling,est_range_mi,energy_pct\n"
    )
    rows = [
        f"{cycle.time_s[i]:.2f},{cycle.vel_mps[i]:.4f},{cycle.accel_mps2[i]:.4f},"
        f"{grade_fmt.format(grade_vals[i])},{elev[i]:.2f},{cycle.ambient_temp_c[i]:.2f},{batt[i]:.2f},"
        f"{hw[i]:.3f},{wp[i]:.3f},{aux[i]:.3f},{int(round(plug[i]))},{chg[i]:.2f},"
        f"{int(round(ref[i]))},{rng[i]:.2f},{en[i]:.2f}\n"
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
        zf.writestr("fleet_manifest.json", json.dumps(fleet.fleet_manifest, indent=2))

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
