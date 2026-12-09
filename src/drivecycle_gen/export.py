"""Exporters for NumPy (.npz), MATLAB (.mat), route telemetry, and JSON manifests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.io import savemat

from drivecycle_gen.models import DriveCycle, TripEventRecord
from drivecycle_gen.scheduler import GeneratedSchedule


def export_cycle_npz(
    cycle: DriveCycle,
    path: Path | str,
    grade_unit: Literal["percent", "fraction"] = "percent",
) -> Path:
    """Save a DriveCycle to compressed NumPy .npz format."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grade = cycle.grade_pct if grade_unit == "percent" else (cycle.grade_pct / 100.0)
    payload: dict[str, np.ndarray] = {
        "time": cycle.time_s.astype(np.float64),
        "vel": cycle.vel_mps.astype(np.float64),
        "accel": cycle.accel_mps2.astype(np.float64),
        "grade": grade.astype(np.float64),
        "ambient_temp": cycle.ambient_temp_c.astype(np.float64),
        "dt": np.array([cycle.dt_s], dtype=np.float64),
    }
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
        "temp_c": [round(float(x), 1) for x in cycle.ambient_temp_c[::stride]],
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
    savemat(
        out_path,
        {
            "cyc_time": cycle.time_s.reshape(-1, 1).astype(np.float64),
            "cyc_vel": cycle.vel_mps.reshape(-1, 1).astype(np.float64),
            "cyc_accel": cycle.accel_mps2.reshape(-1, 1).astype(np.float64),
            "cyc_grade": grade.reshape(-1, 1).astype(np.float64),
            "cyc_amb_temp": cycle.ambient_temp_c.reshape(-1, 1).astype(np.float64),
            "cyc_dt": np.array([[cycle.dt_s]], dtype=np.float64),
            "cyc_distance_m": np.array([[cycle.distance_m]], dtype=np.float64),
            "cyc_duration_s": np.array([[cycle.duration_s]], dtype=np.float64),
            "cyc_grade_unit": grade_unit,
        },
        do_compression=True,
    )
    return out_path


def export_schedule(
    generated: GeneratedSchedule,
    out_dir: Path | str,
    formats: tuple[str, ...] = ("npz", "mat"),
) -> Path:
    """Write all trip cycles and schedule.json manifest to out_dir."""
    root = Path(out_dir)
    trips_dir = root / "trips"
    trips_dir.mkdir(parents=True, exist_ok=True)
    grade_unit = generated.manifest.grade_unit

    for event in generated.manifest.events:
        if not isinstance(event, TripEventRecord):
            continue
        cycle = generated.cycles[event.trip_id]
        files: dict[str, str] = {}
        if "npz" in formats:
            p = export_cycle_npz(cycle, trips_dir / f"{event.trip_id}.npz", grade_unit=grade_unit)
            files["npz"] = str(p.relative_to(root))
        if "mat" in formats:
            p = export_cycle_mat(cycle, trips_dir / f"{event.trip_id}.mat", grade_unit=grade_unit)
            files["mat"] = str(p.relative_to(root))
        if cycle.route_segments_summary:
            p = export_cycle_geo_json(cycle, trips_dir / f"{event.trip_id}_geo.json")
            files["geo"] = str(p.relative_to(root))
        event.cycle_files = files

    manifest_path = root / "schedule.json"
    manifest_path.write_text(generated.manifest.model_dump_json(indent=2))
    return manifest_path
