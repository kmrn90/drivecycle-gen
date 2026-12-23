"""Lightweight zero-dependency local web server & API for DriveCycle Studio.

Launch via `drivecycle-gen ui` (or `python -m drivecycle_gen.web`). Serves the same
frontend (`docs/index.html`) that can also be deployed statically to GitHub Pages,
automatically upgrading it from static demo mode to live local Python simulation mode.
"""

from __future__ import annotations

import errno
import hashlib
import json
import math
import mimetypes
import os
import socket
import threading
import time
import uuid
import warnings
import webbrowser
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from socketserver import TCPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np

from drivecycle_gen.app_window import AppWindowClosed, AppWindowWatch, hold_page_connection, is_same_studio
from drivecycle_gen.city_fleet import build_city_fleet_region, expand_curated_fleet_region
from drivecycle_gen.cli import parse_location, parse_stop_spec
from drivecycle_gen.elevation import MetroDetroitTerrainProvider, OpenTopoDataProvider
from drivecycle_gen.export import export_cycle_csv_bytes, export_fleet_zip_bytes, stitch_continuous_cycle
from drivecycle_gen.fleet_stats import compute_fleet_analytics
from drivecycle_gen.geocoding import geocode_search, reverse_geocode
from drivecycle_gen.kinematics import (
    CRUISE_OVER_MPH_RANGE,
    DRIVING_STYLES,
    PASSING_BOOST_MPH_RANGE,
    SAMPLED_STYLE_NAMES,
    TRAFFIC_PROFILES,
    get_driving_style,
    sample_driver_style,
    synthesize_drive_cycle,
    with_speed_settings,
)
from drivecycle_gen.models import DriveCycle, GeoPoint, RegionSpec, ScheduleManifest, SoakEventRecord, TripEventRecord, WaypointStop
from drivecycle_gen.personas import DEFAULT_PLUG_IN_MIX, FLEET_ARCHETYPES, PERSONAS
from drivecycle_gen.progress import ProgressReporter, SimulationCancelled, activate_progress
from drivecycle_gen.regions import REGIONS, get_region, point_in_region
from drivecycle_gen.routing import (
    MapDownloadError,
    OSMnxRouteProvider,
    OSRMRouteProvider,
    RouteProvider,
    build_dynamic_bbox_region,
    region_crosses_antimeridian,
    waypoints_span_km,
)
from drivecycle_gen.scheduler import (
    GeneratedFleet,
    GeneratedSchedule,
    _depletion_ground_truth,
    generate_fleet,
    generate_road_trip,
)
from drivecycle_gen.stations import CURATED_STATIONS, StationFinder
from drivecycle_gen.vehicle import EPA_VEHICLE_SEGMENTS, PHEV_MAX_EV_RANGE_MI, build_vehicle_spec, trailer_lbs_to_load_factor
from drivecycle_gen.weather import get_corridor_temperature_model, get_temperature_model
from drivecycle_gen.weather import SEASON_PRESETS, WEATHER_CONDITIONS, get_temperature_model

_MAX_PROFILE_POINTS = 850
# The largest request the page makes is a route with a few dozen stops: a few kB
_MAX_POST_BYTES = 1_000_000

_STOP_MODES = ("auto", "park", "charge", "refuel", "both", "hotel", "pass_through")


def _locate_docs_dir() -> Path:
    """Locate the directory containing `index.html` and `demo_data.json`.

    A checkout (or editable install) serves the repository's `docs/`. An installed wheel carries a copy
    of the two files as `drivecycle_gen/ui/`, so `drivecycle-gen ui` works from any directory.
    """
    here = Path(__file__).resolve()
    candidates = [
        here.parents[2] / "docs",
        here.parent / "ui",
        Path.cwd() / "docs",
    ]
    for cand in candidates:
        if (cand / "index.html").exists():
            return cand
    return candidates[0]


def _num(
    body: dict[str, Any],
    key: str,
    default: float | None,
    *,
    lo: float | None = None,
    hi: float | None = None,
    gt: float | None = None,
) -> float | None:
    """A number from a request body, or `default` when the field is absent or empty.

    Refuses anything that is not a finite number inside the stated range, naming the field. NaN and
    infinity are valid for `float()` and used to travel through the simulator into the response, where
    they are not valid JSON.
    """
    raw = body.get(key)
    if raw is None or raw == "":
        return default
    try:
        if isinstance(raw, bool):
            raise TypeError
        val = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a number, got {raw!r}.") from None
    if not math.isfinite(val):
        raise ValueError(f"{key} must be a finite number, got {raw!r}.")
    if (lo is not None and val < lo) or (hi is not None and val > hi) or (gt is not None and val <= gt):

        def fmt(bound: float) -> str:
            return str(int(bound)) if bound == int(bound) else f"{bound:g}"

        if gt is not None:
            bounds = f"greater than {fmt(gt)}" + (f" and at most {fmt(hi)}" if hi is not None else "")
        elif lo is not None and hi is not None:
            bounds = f"in [{fmt(lo)}, {fmt(hi)}]"
        elif lo is not None:
            bounds = f"at least {fmt(lo)}"
        else:
            assert hi is not None
            bounds = f"at most {fmt(hi)}"
        raise ValueError(f"{key} must be {bounds}, got {raw!r}.")
    return val


SAME_PLACE_MESSAGE = (
    "The start and the destination are the same place, so there is nothing to drive. "
    "Choose a different destination, or add a stop on the way to make it a round trip."
)


def _require_somewhere_to_go(points: list[GeoPoint]) -> None:
    """Refuse a trip whose start, stops and end are all one spot, in words the user can act on."""
    if len(points) >= 2 and waypoints_span_km(points) < 0.05:
        raise ValueError(SAME_PLACE_MESSAGE)


def _in_plain_words(exc: BaseException) -> str:
    """The text of an error as the page shows it."""
    text = str(exc) or type(exc).__name__
    if "snapped to the same node" in text:
        # The router's way of saying that the points lie on one spot of the road network
        return SAME_PLACE_MESSAGE
    return text


def _ev_range_mi(body: dict[str, Any], vehicle_type: str) -> float | None:
    """The electric range asked for, or None for the vehicle's own.

    Only cars with a plug have one. A plug-in hybrid's is what it drives on its battery alone, so the range of a
    long-range EV is refused for it: the 280 miles left in the page's box from the EV chosen before gave a
    "hybrid" a 96 kWh battery, and it never used fuel.
    """
    if vehicle_type not in ("bev", "phev") or body.get("ev_range_mi") in (None, "", 0, "0"):
        return None
    ev_range = _num(body, "ev_range_mi", None, gt=0.0, hi=2000.0)
    if vehicle_type == "phev" and ev_range is not None and ev_range > PHEV_MAX_EV_RANGE_MI:
        raise ValueError(
            f"ev_range_mi is {ev_range:g} miles, but a plug-in hybrid drives at most {PHEV_MAX_EV_RANGE_MI:g} miles on its "
            "battery; leave it empty for the usual range, or choose Battery EV."
        )
    return ev_range


def _int(body: dict[str, Any], key: str, default: int, *, lo: int, hi: int) -> int:
    """A whole number from a request body within [lo, hi] (see `_num`)."""
    val = _num(body, key, float(default), lo=float(lo), hi=float(hi))
    assert val is not None
    if val != int(val):
        raise ValueError(f"{key} must be a whole number, got {body.get(key)!r}.")
    return int(val)


def _thermal_kwargs(body: dict[str, Any]) -> dict[str, Any]:
    """The vehicle thermal settings of a request, validated against the ranges the vehicle model accepts."""
    return {
        "cold_idle_warmup_enabled": bool(body.get("cold_idle_warmup_enabled", True)),
        "cold_idle_max_s": _num(body, "cold_idle_max_s", 120.0, lo=0.0, hi=300.0),
        "cold_road_load_scale": _num(body, "cold_road_load_scale", 1.0, lo=0.0, hi=2.0),
        "aux_cold_scale": _num(body, "aux_cold_scale", 1.0, lo=0.0, hi=40.0),
        "aux_hot_scale": _num(body, "aux_hot_scale", 1.0, lo=0.0, hi=15.0),
    }


def _own_vehicle_figures(body: dict[str, Any], vehicle_type: str) -> dict[str, Any]:
    """The weight, road load and battery of the user's own car, each None where the segment's average applies."""
    a, b, c = (_num(body, key, None) for key in ("road_load_a_lbf", "road_load_b_lbf_per_mph", "road_load_c_lbf_per_mph2"))
    given = [x is not None for x in (a, b, c)]
    if any(given) and not all(given):
        raise ValueError("Road load takes all three figures, A, B and C, or none of them.")
    return {
        "test_weight_lbs": _num(body, "test_weight_lbs", None),
        "road_load_lbf": (a, b, c) if all(given) else None,
        "battery_kwh": _num(body, "battery_kwh", None) if vehicle_type in ("bev", "phev") else None,
    }


def _dc_plug(body: dict[str, Any]) -> Any:
    """Which fast-charging plugs the car can use; anything unknown means its own plug and an adapter."""
    plug = str(body.get("dc_plug") or "any")
    return plug if plug in ("ccs", "nacs") else "any"


# A crash, breakdown or roadworks that costs less than this is not worth a word in the results
_NOTABLE_DELAY_MIN = 5.0

# Stops the simulator places by itself. One without a station behind it is made up.
_PLANNED_STOP_PURPOSES = ("road_trip_stop", "overnight_hotel", "bev_en_route_dc_fast", "bev_low_range_dc_fast", "refuel_stop")


def _speed_settings(body: dict[str, Any]) -> tuple[float | None, float | None]:
    """The user's own cruising speed over the limit and passing speed-up, in mph; None where left to the style."""
    return (
        _num(body, "cruise_over_mph", None, lo=CRUISE_OVER_MPH_RANGE[0], hi=CRUISE_OVER_MPH_RANGE[1]),
        _num(body, "passing_boost_mph", None, lo=PASSING_BOOST_MPH_RANGE[0], hi=PASSING_BOOST_MPH_RANGE[1]),
    )


def _disruptions(body: dict[str, Any]) -> str:
    """Whether the drive can meet crashes, breakdowns and roadworks; anything but "none" means it can."""
    return "none" if body.get("disruptions") == "none" else "typical"


def _cli_tail(
    body: dict[str, Any],
    *,
    load_factor: float | None,
    trailer_lbs: float | None,
    trailer_type: str,
    cadence: str,
    extra_notes: tuple[str, ...] = (),
) -> str:
    """The end of a "CLI equivalent": the load factor as simulated, then what the CLI cannot reproduce.

    The UI has settings with no command-line flag (trailer aerodynamics, thermal tuning). They are listed
    in a trailing shell comment, so the command still pastes and runs but does not claim to be the same run.
    """
    tail = f" --load-factor {round(float(load_factor), 3):g}" if load_factor is not None else ""
    if cadence and cadence != "every_day":
        tail += f" --plug-in {cadence}"
    if _dc_plug(body) != "any":
        tail += f" --dc-plug {_dc_plug(body)}"
    own = _own_vehicle_figures(body, str(body.get("vehicle_type", "bev")))
    if own["test_weight_lbs"] is not None:
        tail += f" --test-weight-lbs {own['test_weight_lbs']:.6g}"
    if own["road_load_lbf"] is not None:
        tail += " --road-load " + ",".join(f"{x:.6g}" for x in own["road_load_lbf"])
    if own["battery_kwh"] is not None:
        tail += f" --battery-kwh {own['battery_kwh']:.6g}"
    cruise_over, passing_boost = _speed_settings(body)
    if cruise_over is not None:
        tail += f" --cruise-over-mph {round(cruise_over, 2):g}"
    if passing_boost is not None:
        tail += f" --passing-boost-mph {round(passing_boost, 2):g}"
    if _disruptions(body) == "none":
        tail += " --disruptions none"
    notes: list[str] = list(extra_notes)
    if trailer_lbs:
        notes.append(f"trailer {trailer_lbs:.0f} lb ({trailer_type}): its aerodynamic drag")
    thermal = _thermal_kwargs(body)
    changed = [
        label
        for label, key, default in (
            ("cold idle warm-up off", "cold_idle_warmup_enabled", True),
            ("cold idle limit", "cold_idle_max_s", 120.0),
            ("cold road-load scale", "cold_road_load_scale", 1.0),
            ("cold aux scale", "aux_cold_scale", 1.0),
            ("hot aux scale", "aux_hot_scale", 1.0),
        )
        if thermal[key] != default
    ]
    if changed:
        notes.append("thermal settings (" + ", ".join(changed) + ")")
    if notes:
        tail += "  # closest CLI command; not reproduced: " + "; ".join(notes)
    return tail


def _json_safe(obj: Any) -> Any:
    """`obj` with every NaN / infinity replaced by None, so it can be sent as strict JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def _traffic_color_idx(ratio: float) -> int:
    if ratio >= 0.78:
        return 0
    if ratio >= 0.55:
        return 1
    if ratio >= 0.35:
        return 2
    return 3


# Map colour index of road that was planned but not driven (0-3 are the traffic colours)
_NOT_DRIVEN_IDX = 4


def _split_segs_at_km(
    segs: list[tuple[list[Any], int]], driven_km: float, planned_km: float
) -> tuple[list[tuple[list[Any], int]], list[tuple[list[Any], int]]]:
    """Cut a route's map lines where the car stopped, `driven_km` into a route of `planned_km`."""
    def _len(a: Any, b: Any) -> float:
        return math.hypot(float(b[0]) - float(a[0]), (float(b[1]) - float(a[1])) * math.cos(math.radians(float(a[0]))))

    total = sum(_len(a, b) for coords, _ in segs for a, b in zip(coords, coords[1:]))
    # Measured as a share of the line: its points are simplified, so it is a little shorter than the road
    left = total * min(1.0, driven_km / planned_km) if planned_km > 0.0 else 0.0
    driven: list[tuple[list[Any], int]] = []
    rest: list[tuple[list[Any], int]] = []
    for coords, color in segs:
        if rest:  # past the stop
            rest.append((coords, color))
            continue
        cut: int | None = None
        for i, (a, b) in enumerate(zip(coords, coords[1:])):
            step = _len(a, b)
            if step > left:
                cut = i
                break
            left -= step
        if cut is None:
            driven.append((coords, color))
            continue
        a, b = coords[cut], coords[cut + 1]
        f = left / _len(a, b)
        mid = (float(a[0]) + f * (float(b[0]) - float(a[0])), float(a[1]) + f * (float(b[1]) - float(a[1])))
        driven.append(([*coords[: cut + 1], mid], color))
        rest.append(([mid, *coords[cut + 1 :]], color))
    return driven, rest


def serialize_schedule_for_ui(
    sched: GeneratedSchedule,
    title: str,
    cli_command: str = "",
    *,
    max_points: int = _MAX_PROFILE_POINTS,
    dedupe_map_legs: bool = False,
    destination_name: str = "",
) -> dict[str, Any]:
    """Pack a single-trip or multi-leg GeneratedSchedule into a compact JSON payload for the Studio UI.

    `ran_empty` lists the trips on which the battery or tank ran out before the destination, and
    `elevation_substitute` names the stand-in terrain if real elevation data was missing for any of them: the
    page must be able to say so instead of presenting such a run as an ordinary one.
    """
    trips = [e for e in sched.manifest.events if isinstance(e, TripEventRecord)]
    soaks = [e for e in sched.manifest.events if isinstance(e, SoakEventRecord)]
    region = REGIONS.get(sched.manifest.region)

    segs_out: list[list[Any]] = []
    seen_leg_pairs: set[tuple[str, str]] = set()
    dist_all: list[float] = []
    time_all: list[float] = []
    spd_all: list[float] = []
    elev_all: list[float] = []
    grade_all: list[float] = []
    temp_all: list[float] = []
    lat_all: list[float] = []
    lon_all: list[float] = []
    sl_all: list[float] = []
    wp_all: list[float] = []
    aux_all: list[float] = []
    batt_all: list[float] = []
    hw_all: list[float] = []
    rng_all: list[float] = []
    ev_rng_all: list[float] = []
    fl_rng_all: list[float] = []
    en_pct_all: list[float] = []
    plug_all: list[int] = []
    chg_kw_all: list[float] = []
    refuel_all: list[int] = []
    stops_out: list[dict[str, Any]] = []
    ran_empty: list[dict[str, Any]] = []
    traffic_delays: list[dict[str, Any]] = []
    elevation_substitute: str | None = None

    cum_dist_km = 0.0
    cum_time_s = 0.0
    leg_records: list[dict[str, Any]] = []

    n_legs = max(1, len(trips))
    pts_per_leg = max(18 if dedupe_map_legs else 45, max_points // n_legs)

    # Iterate chronologically over events so pre-Trip-1 soaks and consecutive soaks never shift alignment
    all_events = sched.manifest.events
    next_trip_by_ev: dict[int, TripEventRecord | None] = {}
    nxt_t: TripEventRecord | None = None
    for idx_rev in range(len(all_events) - 1, -1, -1):
        next_trip_by_ev[idx_rev] = nxt_t
        if isinstance(all_events[idx_rev], TripEventRecord):
            nxt_t = all_events[idx_rev]

    seen_first_trip = False
    for ev_i, ev in enumerate(all_events):
        if isinstance(ev, TripEventRecord):
            seen_first_trip = True
            trip_rec = ev
            cyc: DriveCycle = sched.cycles[trip_rec.trip_id]
            m = trip_rec.summary_metrics
            gt = trip_rec.ground_truth

            # Merge adjacent same-color road segments for compact map rendering
            leg_pair = (str(gt.get("origin_id", "")), str(gt.get("destination_id", "")))
            emit_map_segs = not (dedupe_map_legs and leg_pair in seen_leg_pairs)
            shortfall = _depletion_ground_truth(cyc)
            map_segs: list[tuple[list[Any], int]] = [
                (seg.get("coords") or [], _traffic_color_idx(float(seg.get("traffic_ratio", 1.0))))
                for seg in cyc.route_segments_summary
            ]
            if shortfall:
                # The road beyond the place where the car stopped was not driven: drawn apart, or left out
                # of a fleet driver's map (where a later trip over the same road draws it)
                driven, not_driven = _split_segs_at_km(map_segs, float(shortfall["driven_km"]), float(shortfall["planned_route_km"]))
                map_segs = driven if dedupe_map_legs else driven + [(c, _NOT_DRIVEN_IDX) for c, _ in not_driven]
                ran_empty.append(
                    {
                        "trip_id": trip_rec.trip_id,
                        "energy": "charge" if str(cyc.metadata.get("vehicle_type", "bev")) == "bev" else "fuel",
                        "at_km": round(cum_dist_km + float(shortfall["driven_km"]), 2),
                        "leg_driven_km": round(float(shortfall["driven_km"]), 2),
                        "leg_planned_km": round(float(shortfall["planned_route_km"]), 2),
                        "lat": shortfall.get("stopped_lat"),
                        "lon": shortfall.get("stopped_lon"),
                    }
                )
            else:
                seen_leg_pairs.add(leg_pair)
            traffic_delays += [
                {"kind": d["kind"], "at_km": round(cum_dist_km + d["at_km"], 1), "near": d["near"], "delay_min": d["delay_min"]}
                for d in cyc.metadata.get("disruptions", [])
                if d["delay_min"] >= _NOTABLE_DELAY_MIN
            ]
            elevation_substitute = elevation_substitute or cyc.metadata.get("elevation_substitute")
            if emit_map_segs:
                for coords, c_idx in map_segs:
                    if len(coords) < 2:
                        continue
                    flat: list[float] = []
                    for pt in coords:
                        flat.extend([round(float(pt[0]), 5), round(float(pt[1]), 5)])
                    if segs_out and segs_out[-1][1] == c_idx and len(segs_out[-1][0]) < 28:
                        prev = segs_out[-1][0]
                        if prev[-2] == flat[0] and prev[-1] == flat[1]:
                            prev.extend(flat[2:])
                        else:
                            segs_out.append([flat, c_idx])
                    else:
                        segs_out.append([flat, c_idx])

            # Integrate distance & use native elevation array when present
            dt_arr = np.diff(cyc.time_s, prepend=cyc.time_s[0])
            s_m = np.cumsum(cyc.vel_mps * dt_arr)
            if cyc.elevation_m is not None and len(cyc.elevation_m) == len(cyc.time_s):
                elev_arr = cyc.elevation_m
            else:
                elev_start = float(cyc.metadata.get("elev_min_m", 200.0))
                de = cyc.vel_mps * dt_arr * (cyc.grade_pct / 100.0)
                elev_rel = np.cumsum(de)
                e_min_meta = float(cyc.metadata.get("elev_min_m", 0.0))
                e_max_meta = float(cyc.metadata.get("elev_max_m", 0.0))
                elev_arr = (elev_rel - float(np.min(elev_rel)) + e_min_meta) if e_max_meta > e_min_meta + 1.0 else np.full_like(cyc.time_s, elev_start)

            n_cyc = len(cyc.time_s)
            base_idx = np.linspace(0, n_cyc - 1, min(pts_per_leg, n_cyc)).astype(int)
            # The fastest moment of the leg is always one of the plotted points: thinned evenly, the plot
            # peaked below the "Peak" speed printed next to it
            base_idx = np.unique(np.append(base_idx, int(np.argmax(cyc.vel_mps))))
            # Preserve exact stop-entry/exit and low-speed creep transitions so zoomed-in plots show true decel ramps
            if n_cyc > 4 and not dedupe_map_legs:
                stopped = cyc.vel_mps < 0.15
                edges = np.flatnonzero(stopped[1:] != stopped[:-1])
                dt_step = max(float(cyc.dt_s), 0.1)
                one_s = max(1, int(round(1.0 / dt_step)))
                two_s = max(2, int(round(2.0 / dt_step)))
                extra: list[int] = []
                for e in edges[:60]:
                    for off in (-two_s, -one_s, 0, 1, one_s, two_s):
                        j = int(e) + off
                        if 0 <= j < n_cyc:
                            extra.append(j)
                idx_sample = np.unique(np.concatenate([base_idx, np.asarray(extra, dtype=int)])) if extra else base_idx
            else:
                idx_sample = base_idx
            vtype_leg = str(cyc.metadata.get("vehicle_type", "bev"))
            for k in idx_sample:
                dist_all.append(max(round(cum_dist_km + float(s_m[k]) / 1000.0, 2), dist_all[-1] if dist_all else 0.0))
                time_all.append(round(cum_time_s + float(cyc.time_s[k]), 1))
                spd_all.append(round(float(cyc.vel_mps[k] * 3.6), 1))
                elev_all.append(round(float(elev_arr[k]), 1))
                grade_all.append(round(float(cyc.grade_pct[k]), 2))
                temp_all.append(round(float(cyc.ambient_temp_c[k]), 1))
                lat_all.append(round(float(cyc.lat[k]), 5) if cyc.lat is not None else 0.0)
                lon_all.append(round(float(cyc.lon[k]), 5) if cyc.lon is not None else 0.0)
                sl_all.append(round(float(cyc.speed_limit_mps[k] * 3.6), 1) if cyc.speed_limit_mps is not None else 90.0)
                wp_all.append(round(float(cyc.wheel_power_kw[k]), 1) if cyc.wheel_power_kw is not None else 0.0)
                aux_all.append(round(float(cyc.aux_power_kw[k]), 2) if cyc.aux_power_kw is not None else 0.0)
                batt_all.append(round(float(cyc.battery_temp_c[k]), 1) if cyc.battery_temp_c is not None else round(float(cyc.ambient_temp_c[k]), 1))
                hw_all.append(round(float(cyc.headwind_mps[k]), 2) if cyc.headwind_mps is not None else 0.0)
                tot_r = round(float(cyc.est_range_mi[k]), 1) if cyc.est_range_mi is not None else 0.0
                rng_all.append(tot_r)
                if cyc.ev_range_rem_mi is not None:
                    ev_rng_all.append(round(float(cyc.ev_range_rem_mi[k]), 1))
                else:
                    ev_rng_all.append(tot_r if vtype_leg == "bev" else 0.0)
                if cyc.fuel_range_rem_mi is not None:
                    fl_rng_all.append(round(float(cyc.fuel_range_rem_mi[k]), 1))
                else:
                    fl_rng_all.append(0.0 if vtype_leg == "bev" else tot_r)
                en_pct_all.append(round(float(cyc.energy_pct[k]), 1) if cyc.energy_pct is not None else 0.0)
                plug_all.append(int(round(float(cyc.plugged_in[k]))) if cyc.plugged_in is not None else 0)
                chg_kw_all.append(round(float(cyc.charger_kw[k]), 1) if cyc.charger_kw is not None else 0.0)
                refuel_all.append(int(round(float(cyc.refueling[k]))) if cyc.refueling is not None else 0)

            leg_records.append(
                {
                    "trip_id": trip_rec.trip_id,
                    "origin_id": gt.get("origin_id", ""),
                    "destination_id": gt.get("destination_id", ""),
                    "distance_km": m["distance_km"],
                    "duration_min": round(m["duration_s"] / 60.0, 1),
                    "mean_speed_kph": m["mean_speed_kph"],
                    "max_speed_kph": m["max_speed_kph"],
                    "grade_min_pct": m["grade_min_pct"],
                    "grade_max_pct": m["grade_max_pct"],
                    "amb_temp_mean_c": m["amb_temp_mean_c"],
                    "weather_condition": cyc.metadata.get("weather_condition", "dry"),
                    "road_friction_mu": cyc.metadata.get("road_friction_mu", 0.85),
                    "idm_active_share": cyc.metadata.get("idm_active_share", 0.0),
                    "elevation_gain_m": cyc.metadata.get("elevation_gain_m", 0.0),
                    "elev_max_m": cyc.metadata.get("elev_max_m", 0.0),
                }
            )

            cum_dist_km += m["distance_km"]
            cum_time_s += m["duration_s"]
        elif isinstance(ev, SoakEventRecord) and seen_first_trip:
            sk = ev
            next_trip_rec = next_trip_by_ev.get(ev_i)
            # Only emit stop card / ramp for intermediate soaks (before another trip) or charging/refuel stops
            if next_trip_rec is None and not (sk.plugged_in or sk.refueled):
                continue
            sgt = sk.ground_truth
            s_lat = float(sgt.get("lat") or sgt.get("station_lat") or (lat_all[-1] if lat_all else 0.0))
            s_lon = float(sgt.get("lon") or sgt.get("station_lon") or (lon_all[-1] if lon_all else 0.0))
            # Never behind the last plotted point: the summed leg lengths can round 10 m short of it
            stop_km = max(round(cum_dist_km, 2), dist_all[-1] if dist_all else 0.0)
            stops_out.append(
                {
                    "dist_km": stop_km,
                    "start_time_s": round(cum_time_s, 1),
                    "end_time_s": round(cum_time_s + sk.duration_s, 1),
                    "stop_type": sk.stop_type,
                    "duration_min": round(sk.duration_s / 60.0, 1),
                    "charger_kw": sk.charger_kw,
                    # Power the car really drew from a fast charger, over the time it charged
                    **({"charge_avg_kw": sgt["charge_avg_kw"]} if sgt.get("charge_avg_kw") else {}),
                    "plugged_in": sk.plugged_in,
                    "refueled": sk.refueled,
                    "lat": round(s_lat, 5),
                    "lon": round(s_lon, 5),
                    "name": ("Overnight near " if sk.stop_type == "hotel" and sgt.get("station_name") else "")
                    + str(sgt.get("station_name") or sgt.get("location_name") or sgt.get("location_id") or "Stop"),
                    "made_up": bool(
                        not sgt.get("station_source")
                        and sgt.get("stop_origin") != "manual"
                        and sgt.get("purpose") in _PLANNED_STOP_PURPOSES
                    ),
                    "brand": str(sgt.get("station_brand") or ""),
                    "plugs": list(sgt.get("station_plugs") or []),
                    "source": str(sgt.get("station_source") or "anchor"),
                    "detour_km": float(sgt.get("station_detour_km") or 0.0),
                }
            )
            if sk.duration_s > 0.5 and dist_all:
                next_is_trip = (ev_i + 1 < len(all_events)) and isinstance(all_events[ev_i + 1], TripEventRecord)
                next_cyc = sched.cycles[all_events[ev_i + 1].trip_id] if next_is_trip else None  # type: ignore[union-attr]
                end_rng = (
                    round(float(sgt["range_mi_end"]), 1)
                    if "range_mi_end" in sgt
                    else (round(float(next_cyc.est_range_mi[0]), 1) if (next_cyc is not None and next_cyc.est_range_mi is not None) else rng_all[-1])
                )
                end_en = (
                    round(float(sgt["energy_pct_end"]), 1)
                    if "energy_pct_end" in sgt
                    else (round(float(next_cyc.energy_pct[0]), 1) if (next_cyc is not None and next_cyc.energy_pct is not None) else en_pct_all[-1])
                )
                end_ev_r = (
                    round(float(next_cyc.ev_range_rem_mi[0]), 1)
                    if (next_cyc is not None and next_cyc.ev_range_rem_mi is not None)
                    else (end_rng if sk.plugged_in and fl_rng_all[-1] <= 0.1 else ev_rng_all[-1])
                )
                end_fl_r = (
                    round(float(next_cyc.fuel_range_rem_mi[0]), 1)
                    if (next_cyc is not None and next_cyc.fuel_range_rem_mi is not None)
                    else (end_rng if sk.refueled and ev_rng_all[-1] <= 0.1 else fl_rng_all[-1])
                )
                end_bt = (
                    round(float(sgt["pack_temp_end_c"]), 1)
                    if "pack_temp_end_c" in sgt
                    else (round(float(next_cyc.battery_temp_c[0]), 1) if (next_cyc is not None and next_cyc.battery_temp_c is not None) else batt_all[-1])
                )
                is_plug = 1 if sk.plugged_in else 0
                c_kw = round(float(sk.charger_kw), 1) if sk.plugged_in else 0.0
                is_ref = 1 if sk.refueled else 0
                before = (rng_all[-1], ev_rng_all[-1], fl_rng_all[-1], en_pct_all[-1], batt_all[-1])
                after = (end_rng, end_ev_r, end_fl_r, end_en, end_bt)
                # Share of the way from `before` to `after`, by the time since the stop began, and the power
                soak_pts = [(0.0, 0.0, 0.0, c_kw), (sk.duration_s, 1.0, 1.0, c_kw)]
                profile = sgt.get("charge_profile")
                if is_plug and profile:
                    # A fast charge follows the car's charging curve, and ends before the stop does
                    pcts = profile["battery_pct"]
                    gain = max(pcts[-1] - pcts[0], 1e-6)
                    soak_pts = [
                        (t, t / sk.duration_s, (pct - pcts[0]) / gain, round(kw, 1))
                        for t, pct, kw in zip(profile["time_s"], pcts, profile["power_kw"])
                    ]
                    if sk.duration_s - soak_pts[-1][0] > 2.0:
                        soak_pts += [(soak_pts[-1][0] + 1.0, soak_pts[-1][1], 1.0, 0.0), (sk.duration_s, 1.0, 1.0, 0.0)]
                for t_rel, time_share, charge_share, kw_pt in soak_pts:
                    t_pt = cum_time_s + t_rel
                    r_pt, ev_pt, fl_pt, en_pt = (
                        round(b + charge_share * (a - b), 1) if 0.0 < charge_share < 1.0 else (a if charge_share else b)
                        for b, a in zip(before[:4], after[:4])
                    )
                    bt_pt = round(before[4] + time_share * (after[4] - before[4]), 1)
                    dist_all.append(stop_km)
                    time_all.append(round(t_pt, 1))
                    spd_all.append(0.0)
                    elev_all.append(elev_all[-1])
                    grade_all.append(0.0)
                    temp_all.append(round(float(sk.ambient_temp_start_c + time_share * (sk.ambient_temp_end_c - sk.ambient_temp_start_c)), 1))
                    lat_all.append(round(s_lat, 5))
                    lon_all.append(round(s_lon, 5))
                    sl_all.append(0.0)
                    wp_all.append(0.0)
                    aux_all.append(0.0)
                    batt_all.append(bt_pt)
                    hw_all.append(0.0)
                    rng_all.append(r_pt)
                    ev_rng_all.append(ev_pt)
                    fl_rng_all.append(fl_pt)
                    en_pct_all.append(en_pt)
                    plug_all.append(is_plug)
                    chg_kw_all.append(kw_pt)
                    refuel_all.append(is_ref)
            cum_time_s += sk.duration_s

    total_km = round(sum(t.distance_km for t in trips), 2)
    total_drive_s = sum(t.duration_s for t in trips)
    total_stop_s = sum(s.duration_s for s in soaks)
    first_cyc = sched.cycles[trips[0].trip_id] if trips else None
    last_cyc = sched.cycles[trips[-1].trip_id] if trips else None
    total_ev_kwh = round(sum(float(sched.cycles[t.trip_id].metadata.get("trip_ev_kwh", 0.0)) for t in trips), 2)
    total_fuel_gal = round(sum(float(sched.cycles[t.trip_id].metadata.get("trip_fuel_gal", 0.0)) for t in trips), 2)
    total_regen_kwh = round(sum(float(sched.cycles[t.trip_id].metadata.get("trip_regen_kwh", 0.0)) for t in trips), 2)
    # Ferry crossings: part of the distance covered and of the time the trip takes, but the car is carried
    # there, so they count neither as driving time nor in the speed and consumption of the driving
    ferry_parts = [sched.cycles[t.trip_id].ferry_km_and_min() for t in trips]
    ferry_km = round(sum(p[0] for p in ferry_parts), 2)
    ferry_min = round(sum(p[1] for p in ferry_parts), 1)
    total_drive_s = max(0.0, total_drive_s - 60.0 * ferry_min)
    road_km = max(0.0, total_km - ferry_km)
    total_mi = road_km * 0.621371
    summary = {
        "distance_km": total_km,
        "ferry_km": ferry_km,
        "ferry_min": ferry_min,
        "drive_min": round(total_drive_s / 60.0, 1),
        "stop_min": round(total_stop_s / 60.0, 1),
        "mean_speed_kph": round((road_km / (total_drive_s / 3600.0)) if total_drive_s > 0 else 0.0, 1),
        "max_speed_kph": round(max((t.summary_metrics["max_speed_kph"] for t in trips), default=0.0), 1),
        "stop_count": int(sum(t.summary_metrics["stop_count"] for t in trips)),
        "elev_min_m": round(min(elev_all), 0) if elev_all else 0.0,
        "elev_max_m": round(max(elev_all), 0) if elev_all else 0.0,
        "elevation_gain_m": round(sum(float(sched.cycles[t.trip_id].metadata.get("elevation_gain_m", 0.0)) for t in trips), 0),
        "grade_min_pct": round(min((t.summary_metrics["grade_min_pct"] for t in trips), default=0.0), 1),
        "grade_max_pct": round(max((t.summary_metrics["grade_max_pct"] for t in trips), default=0.0), 1),
        "amb_temp_mean_c": round(float(np.mean(temp_all)), 1) if temp_all else 15.0,
        "weather_condition": first_cyc.metadata.get("weather_condition", "dry") if first_cyc else "dry",
        "road_friction_mu": first_cyc.metadata.get("road_friction_mu", 0.85) if first_cyc else 0.85,
        "cold_soak_active": bool(first_cyc.metadata.get("cold_soak_active", False)) if first_cyc else False,
        "idm_active_share": round(float(np.mean([sched.cycles[t.trip_id].metadata.get("idm_active_share", 0.0) for t in trips])), 3) if trips else 0.0,
        "driving_style": first_cyc.metadata.get("driving_style", "moderate") if first_cyc else "moderate",
        "grade_load_factor": first_cyc.metadata.get("grade_load_factor", 1.0) if first_cyc else 1.0,
        "a_rms_mps2": round(float(np.mean([t.summary_metrics["a_rms_mps2"] for t in trips])), 3) if trips else 0.0,
        "vehicle_segment": first_cyc.metadata.get("vehicle_segment", "midsize_suv") if first_cyc else "midsize_suv",
        "vehicle_type": first_cyc.metadata.get("vehicle_type", "bev") if first_cyc else "bev",
        "aux_power_mean_kw": round(float(np.mean([sched.cycles[t.trip_id].metadata.get("aux_power_mean_kw", 0.0) for t in trips])), 2) if trips else 0.0,
        "aux_power_peak_kw": round(max((float(sched.cycles[t.trip_id].metadata.get("aux_power_peak_kw", 0.0)) for t in trips), default=0.0), 2),
        "pre_drive_idle_s": round(sum(float(sched.cycles[t.trip_id].metadata.get("pre_drive_idle_s", 0.0)) for t in trips), 1),
        "cold_road_load_mean_mult": round(float(np.mean([sched.cycles[t.trip_id].metadata.get("cold_road_load_mean_mult", 1.0) for t in trips])), 3) if trips else 1.0,
        "trailer_weight_lbs": round(float(first_cyc.metadata.get("trailer_weight_lbs", 0.0)), 0) if first_cyc else 0.0,
        "trailer_type": str(first_cyc.metadata.get("trailer_type", "auto")) if first_cyc else "auto",
        "road_load_mult_70mph": round(float(first_cyc.metadata.get("road_load_mult_70mph", 1.0)), 2) if first_cyc else 1.0,
        "mean_headwind_mps": round(float(np.mean([sched.cycles[t.trip_id].metadata.get("mean_headwind_mps", 0.0) for t in trips])), 2) if trips else 0.0,
        "pack_temp_start_c": round(float(first_cyc.metadata.get("pack_temp_start_c", temp_all[0] if temp_all else 20.0)), 1) if first_cyc else 20.0,
        "pack_temp_end_c": round(float(last_cyc.metadata.get("pack_temp_end_c", temp_all[-1] if temp_all else 20.0)), 1) if last_cyc else 20.0,
        "cold_regen_derated_s": round(sum(float(sched.cycles[t.trip_id].metadata.get("cold_regen_derated_s", 0.0)) for t in trips), 1),
        "curve_limited_pct": round(float(np.mean([sched.cycles[t.trip_id].metadata.get("curve_limited_pct", 0.0) for t in trips])), 2) if trips else 0.0,
        "min_curve_radius_m": round(min((float(sched.cycles[t.trip_id].metadata.get("min_curve_radius_m", 9999.0)) for t in trips), default=9999.0), 1),
        "trip_ev_kwh": total_ev_kwh,
        "trip_fuel_gal": total_fuel_gal,
        "trip_regen_kwh": total_regen_kwh,
        "wh_per_mi": round((total_ev_kwh * 1000.0 / total_mi), 1) if (total_mi > 0.1 and total_ev_kwh > 0.0) else 0.0,
        "mpg": round((total_mi / total_fuel_gal), 1) if (total_fuel_gal > 0.01 and total_mi > 0.1) else 0.0,
        "start_range_mi": float(rng_all[0]) if rng_all else 0.0,
        "end_range_mi": float(last_cyc.metadata.get("end_range_mi", 0.0)) if last_cyc else 0.0,
        "end_ev_range_mi": float(ev_rng_all[-1]) if ev_rng_all else 0.0,
        "end_fuel_range_mi": float(fl_rng_all[-1]) if fl_rng_all else 0.0,
        "end_energy_pct": float(en_pct_all[-1]) if en_pct_all else 0.0,
    }

    anchors_in_region = []
    if region is not None:
        for a in region.anchors.values():
            anchors_in_region.append({"id": a.id, "name": a.name, "lat": a.lat, "lon": a.lon, "type": a.location_type})

    return {
        "title": title,
        "region": sched.manifest.region,
        "mode": sched.manifest.ground_truth.get("mode", "trip"),
        "cli_command": cli_command,
        "summary": summary,
        "destination_name": destination_name,
        "ran_empty": ran_empty,
        "traffic_delays": traffic_delays,
        "station_search": sched.manifest.ground_truth.get("station_search"),
        "elevation_substitute": elevation_substitute,
        "legs": leg_records,
        "stops": stops_out,
        "anchors": anchors_in_region,
        "segs": segs_out,
        "prof": {
            "dist_km": dist_all,
            "time_s": time_all,
            "speed_kph": spd_all,
            "elev_m": elev_all,
            "grade_pct": grade_all,
            "temp_c": temp_all,
            "lat": lat_all,
            "lon": lon_all,
            "speed_limit_kph": sl_all,
            "wheel_power_kw": wp_all,
            "aux_power_kw": aux_all,
            "battery_temp_c": batt_all,
            "headwind_mps": hw_all,
            "est_range_mi": rng_all,
            "ev_range_mi": ev_rng_all,
            "fuel_range_mi": fl_rng_all,
            "energy_pct": en_pct_all,
            "plugged_in": plug_all,
            "charger_kw": chg_kw_all,
            "refueling": refuel_all,
        },
    }


def serialize_fleet_for_ui(
    fleet: GeneratedFleet,
    region: RegionSpec,
    *,
    poi_summary: dict[str, Any] | None = None,
    cli_command: str = "",
    router_used: str = "",
    fleet_id: str | None = None,
    inline_max_drivers: int = 12,
) -> dict[str, Any]:
    """Serialize a GeneratedFleet with fleet analytics, volume corridors, POIs, and driver drill-down."""
    analytics = compute_fleet_analytics(fleet, region)
    poi_visits: dict[str, int] = analytics.pop("poi_visits", {})
    corridors: list[list[Any]] = analytics.pop("corridors", [])

    if poi_summary is None:
        lats = [a.lat for a in region.anchors.values()] or [42.45]
        lons = [a.lon for a in region.anchors.values()] or [-83.15]
        homes: list[dict[str, Any]] = []
        workplaces: list[dict[str, Any]] = []
        stores: list[dict[str, Any]] = []
        excursions: list[dict[str, Any]] = []
        for a in region.anchors.values():
            rec = {"id": a.id, "name": a.name, "lat": a.lat, "lon": a.lon, "visits": int(poi_visits.get(a.id, 0))}
            if a.location_type == "home":
                homes.append({**rec, "kind": "home"})
            elif a.location_type == "work":
                workplaces.append({**rec, "kind": "work", "has_charger": a.charger_kw > 0.0})
            elif a.location_type == "errand":
                stores.append({**rec, "kind": "store"})
            else:
                excursions.append({**rec, "kind": "excursion"})
        poi_summary = {
            "city_name": region.display_name,
            "center_lat": round(sum(lats) / len(lats), 5),
            "center_lon": round(sum(lons) / len(lons), 5),
            "radius_km": 0.0,
            "poi_source": "curated",
            "homes": homes,
            "workplaces": workplaces,
            "stores": stores,
            "excursions": excursions,
        }
    else:
        for bucket in ("workplaces", "stores", "excursions"):
            for item in poi_summary.get(bucket) or []:
                item["visits"] = int(poi_visits.get(str(item.get("id", "")), 0))

    poi_summary["corridors"] = corridors
    poi_summary["max_corridor_count"] = analytics.get("max_corridor_count", 1)

    driver_payloads: dict[str, dict[str, Any]] = {}
    drv_meta_by_id = {str(d["driver_id"]): d for d in fleet.fleet_manifest.get("drivers", [])}  # type: ignore[union-attr]
    n_drv = len(fleet.schedules)
    ids_to_inline = list(fleet.schedules.keys()) if n_drv <= inline_max_drivers else list(fleet.schedules.keys())[:1]
    for drv_id in ids_to_inline:
        sched = fleet.schedules[drv_id]
        dm = drv_meta_by_id.get(drv_id, {})
        title = f"{drv_id} ({dm.get('archetype', dm.get('persona', ''))}) · {dm.get('home_name', '')} → {dm.get('work_name', '')}"
        dp = serialize_schedule_for_ui(
            sched,
            title=title,
            cli_command=cli_command,
            max_points=320,
            dedupe_map_legs=True,
        )
        dp["router_used"] = router_used
        driver_payloads[drv_id] = dp

    return {
        "mode": "fleet",
        "fleet_id": fleet_id,
        "cli_command": cli_command,
        "router_used": router_used,
        "fleet": fleet.fleet_manifest,
        "analytics": analytics,
        "fleet_map": poi_summary,
        "driver_payloads": driver_payloads,
    }


def _config_payload() -> dict[str, Any]:
    regions_out: dict[str, Any] = {}
    for name, reg in REGIONS.items():
        regions_out[name] = {
            "name": reg.name,
            "display_name": reg.display_name,
            "reference_elevation_m": reg.reference_elevation_m,
            "anchors": [
                {
                    "id": a.id,
                    "name": a.name,
                    "lat": a.lat,
                    "lon": a.lon,
                    "location_type": a.location_type,
                    "charger_kw": a.charger_kw,
                }
                for a in reg.anchors.values()
            ],
            "bottlenecks": [
                {"id": b.id, "name": b.name, "lat": b.lat, "lon": b.lon, "radius_m": b.radius_m}
                for b in reg.bottlenecks
            ],
        }
    return {
        "regions": regions_out,
        "styles": list(DRIVING_STYLES.keys()) + ["sample"],
        "traffic_profiles": ["auto", *sorted(TRAFFIC_PROFILES.keys())],
        "weather_modes": ["nasa_power", "historical", "climatology", *sorted(SEASON_PRESETS.keys())],
        "conditions": {k: v.model_dump() for k, v in WEATHER_CONDITIONS.items()},
        "personas": {k: {"name": v.name, "description": v.description} for k, v in PERSONAS.items()},
        "fleet_archetypes": FLEET_ARCHETYPES,
        "default_plug_in_mix": DEFAULT_PLUG_IN_MIX,
        "vehicle_segments": {
            k: {
                "display_name": v.display_name,
                "etw_lbs": v.etw_lbs_median,
                "a_lbf": v.a_lbf_median,
                "b_lbf_mph": v.b_lbf_per_mph_median,
                "c_lbf_mph2": v.c_lbf_per_mph2_median,
                "default_bev_range_mi": v.default_bev_range_mi,
                "default_phev_ev_range_mi": v.default_phev_ev_range_mi,
                "default_fuel_range_mi": v.default_fuel_range_mi,
            }
            for k, v in EPA_VEHICLE_SEGMENTS.items()
        },
        "curated_stations": [s.model_dump() for s in CURATED_STATIONS],
    }


@dataclass
class _StudioJob:
    job_id: str
    kind: str
    reporter: ProgressReporter
    started_at: float = field(default_factory=time.monotonic)
    finished_at: float | None = None
    status: str = "running"  # running | done | cancelled | error
    result: dict[str, Any] | None = None
    error: str | None = None
    thread: threading.Thread | None = None


class _StudioState:
    def __init__(self, cache_dir: str = "cache") -> None:
        self.cache_dir = cache_dir
        self.docs_dir = _locate_docs_dir()
        # Tells this installation's server apart from another checkout's without giving away its path
        self.instance = hashlib.sha256(str(self.docs_dir.resolve()).encode("utf-8")).hexdigest()[:16]
        self._lock = threading.Lock()
        self._jobs_lock = threading.Lock()
        self._providers: dict[str, RouteProvider] = {}
        self._jobs: dict[str, _StudioJob] = {}
        self._active_job_id: str | None = None
        self._fleets: dict[str, tuple[GeneratedFleet, str, str]] = {}
        self._fleet_order: list[str] = []
        # The last few trips / road trips at full resolution, so the page can export the real drive cycle
        # (what it plots is a decimated profile)
        self._runs: dict[str, tuple[GeneratedSchedule, str]] = {}
        self._run_order: list[str] = []

    def _remember_run(self, sched: GeneratedSchedule, label: str) -> str:
        run_id = uuid.uuid4().hex[:10]
        with self._jobs_lock:
            self._runs[run_id] = (sched, label)
            self._run_order.append(run_id)
            while len(self._run_order) > 4:
                self._runs.pop(self._run_order.pop(0), None)
        return run_id

    def export_run_csv(self, run_id: str) -> tuple[bytes, str] | None:
        """The full-rate drive cycle of a recent trip (stops stitched in for a multi-leg trip) as CSV."""
        with self._jobs_lock:
            entry = self._runs.get(run_id)
        if entry is None:
            return None
        sched, label = entry
        cycles = list(sched.cycles.values())
        has_soaks = any(isinstance(e, SoakEventRecord) for e in sched.manifest.events)
        cycle = cycles[0] if (len(cycles) == 1 and not has_soaks) else stitch_continuous_cycle(sched)
        return export_cycle_csv_bytes(cycle), f"drivecycle_{label}.csv"

    def get_provider(self, region_name: str = "metro_detroit_north", router: str = "auto") -> RouteProvider:
        use_osrm = router == "osrm" or (router == "auto" and region_name == "us_cross_country")
        use_dem = region_name != "metro_detroit_north" or use_osrm
        key = "osrm" if use_osrm else ("dem" if use_dem else "analytic")
        with self._lock:
            if key not in self._providers:
                elev = OpenTopoDataProvider(cache_dir=self.cache_dir) if use_dem else MetroDetroitTerrainProvider()
                if use_osrm:
                    self._providers[key] = OSRMRouteProvider(cache_dir=self.cache_dir, elevation_provider=elev)
                else:
                    self._providers[key] = OSMnxRouteProvider(cache_dir=self.cache_dir, elevation_provider=elev)
            return self._providers[key]

    def road_map_or_online(
        self, provider: RouteProvider, region: RegionSpec, router_used: str, progress: ProgressReporter | None = None
    ) -> tuple[RouteProvider, str, bool]:
        """The router as chosen, or the online routing service when the area's street map cannot be had.

        A built-in region is routed on its street map, downloaded once from the OpenStreetMap servers. With
        those down, a first run of Detroit -> Chicago sat for five minutes and ended in a network error. The
        third value says whether the online service stands in.
        """
        ensure = getattr(provider, "ensure_graph", None)
        if provider.provider_name != "osmnx" or ensure is None:
            return provider, router_used, False
        if progress is not None:
            progress.report(9.0, "Loading the street map of this area…", force=True)
        try:
            ensure(region)
        except MapDownloadError as exc:
            warnings.warn(f"{exc} Routing online instead.", UserWarning, stacklevel=2)
            if progress is not None:
                progress.report(9.5, "Street map unavailable; routing online instead…", force=True)
            return self.get_provider("us_cross_country", router="osrm"), "OSRM · Global Road Routing (street map unavailable)", True
        return provider, router_used, False

    def resolve_hybrid_routing(
        self,
        waypoints: list[GeoPoint],
        preferred_region: str | None = None,
        router: str = "auto",
        high_detail_osmnx: bool = False,
    ) -> tuple[RouteProvider, RegionSpec, str]:
        """Option B Hybrid Auto-Router:
        1. Compact cached curated region (full street grid) or curated anchor corridor -> OSMnx.
        2. Optional on-demand local OSMnx street-graph bbox download when `high_detail_osmnx=True` and span <= 55 km.
        3. Arbitrary global points / intercity / cross-country -> cached OSRM + DEM elevation + matching bottlenecks.
        """
        all_bns = [bn for reg in REGIONS.values() for bn in reg.bottlenecks]

        if router != "osrm":
            # Compact full-street curated region (e.g. Metro Detroit North) works for ANY clicked street inside bbox
            det = REGIONS["metro_detroit_north"]
            if all(point_in_region(p, det, margin_deg=0.01) for p in waypoints):
                return self.get_provider(det.name, router="osmnx"), det, "OSMnx · Metro Detroit Local Graph"

            # Curated corridor regions when routing between known anchors
            cand_names = [preferred_region] if preferred_region in ("colorado_i70_corridor", "great_lakes_corridor") else []
            for nm in ("colorado_i70_corridor", "great_lakes_corridor"):
                if nm not in cand_names:
                    cand_names.append(nm)
            for nm in cand_names:
                reg = REGIONS[nm]
                if all(p.id in reg.anchors for p in waypoints):
                    return self.get_provider(reg.name, router="osmnx"), reg, f"OSMnx · {reg.display_name}"

            # Optional on-demand high-detail local OSMnx street graph (< 55 km anywhere on Earth)
            span_km = waypoints_span_km(waypoints)
            if (high_detail_osmnx or router == "osmnx") and span_km <= 55.0:
                dyn_reg = build_dynamic_bbox_region(waypoints, pad_deg=0.025, bottleneck_pool=all_bns)
                # A street graph cannot be downloaded for a box that runs across the antimeridian
                if not region_crosses_antimeridian(dyn_reg):
                    return self.get_provider("custom_dem", router="osmnx"), dyn_reg, f"OSMnx · Local Street Graph ({span_km:.1f} km bbox)"

        # Fast global road routing via cached OSRM + OpenTopoData DEM
        dyn_reg = build_dynamic_bbox_region(waypoints, pad_deg=0.05, bottleneck_pool=all_bns)
        return self.get_provider("us_cross_country", router="osrm"), dyn_reg, "OSRM · Global Road Routing"

    def _parse_ui_point(self, raw: Any, region: RegionSpec, role: str) -> GeoPoint:
        if isinstance(raw, dict):
            anc_id = str(raw.get("anchor_id") or raw.get("id") or "").strip()
            if anc_id:
                for reg in (region, *REGIONS.values()):
                    if anc_id in reg.anchors:
                        return reg.anchors[anc_id]
            if raw.get("lat") is not None and raw.get("lon") is not None:
                lat = _num({f"{role} lat": raw["lat"]}, f"{role} lat", None, lo=-90.0, hi=90.0)
                lon = _num({f"{role} lon": raw["lon"]}, f"{role} lon", None, lo=-180.0, hi=180.0)
                if lat is None or lon is None:
                    raise ValueError(f"Invalid {role} point specification: {raw!r}")
                name = str(raw.get("name") or raw.get("label") or f"{lat:.4f}, {lon:.4f}").strip()
                return GeoPoint(
                    id=f"{lat:.5f},{lon:.5f}",
                    name=name,
                    lat=lat,
                    lon=lon,
                    location_type="other",
                    charger_kw=0.0,
                )
            if raw.get("location"):
                return parse_location(str(raw["location"]), region, role)
            raise ValueError(f"Invalid {role} point specification: {raw!r}")
        spec = str(raw).strip()
        for reg in (region, *REGIONS.values()):
            if spec in reg.anchors:
                return reg.anchors[spec]
        return parse_location(spec, region, role)

    def _parse_ui_stops(self, raw_stops: Any, region: RegionSpec) -> list[WaypointStop]:
        out: list[WaypointStop] = []
        for idx, item in enumerate(raw_stops or []):
            if isinstance(item, str) and item.strip():
                out.append(parse_stop_spec(item.strip(), region, role=f"stop{idx + 1}"))
            elif isinstance(item, dict):
                # `_parse_ui_point` understands an anchor id, coordinates or a location string, and raises
                # for anything else. A stop given only as {"anchor_id": ...} used to be dropped without a word.
                pt = self._parse_ui_point(item, region, f"stop{idx + 1}")
                mode = str(item.get("mode") or "auto")
                if mode not in _STOP_MODES:
                    raise ValueError(f"Unknown mode {mode!r} for stop #{idx + 1}; expected one of {', '.join(_STOP_MODES)}.")
                dwell = _num(item, "dwell_min", None, lo=0.0, hi=7 * 24 * 60.0)
                if mode == "pass_through" or (dwell is not None and dwell <= 0.0):
                    mode, dwell = "pass_through", 0.0
                out.append(WaypointStop(point=pt, dwell_min=dwell, mode=mode))  # type: ignore[arg-type]
            elif item not in (None, ""):
                raise ValueError(f"Stop #{idx + 1} must be a location string or an object, got {item!r}.")
        return out

    def run_trip(self, body: dict[str, Any], progress: ProgressReporter | None = None) -> dict[str, Any]:
        if progress is not None:
            progress.report(3.0, "Validating inputs & vehicle specs…", force=True)
        pref_reg_name = str(body.get("region") or "us_cross_country")
        pref_reg = REGIONS.get(pref_reg_name, REGIONS["us_cross_country"])
        orig = self._parse_ui_point(body["origin"], pref_reg, "from")
        dest = self._parse_ui_point(body["destination"], pref_reg, "to")
        ui_stops = self._parse_ui_stops(body.get("stops"), pref_reg)
        all_pts = [orig, *(s.point for s in ui_stops), dest]
        _require_somewhere_to_go(all_pts)
        dt = datetime.fromisoformat(str(body.get("datetime", "2026-04-06T07:45")))
        style_name = str(body.get("style", "moderate"))
        cruise_over, passing_boost = _speed_settings(body)
        traffic_val = body.get("traffic")
        if traffic_val in (None, "", "auto"):
            traffic_val = None
        weather_mode = str(body.get("weather", "climatology"))
        condition = str(body.get("condition", "dry"))
        load_factor = _num(body, "load_factor", 1.0, lo=1.0, hi=3.6)
        seed = _int(body, "seed", 83, lo=0, hi=2**32 - 1)
        v_seg = str(body.get("vehicle_segment", "midsize_suv"))
        v_type = str(body.get("vehicle_type", "bev"))
        ev_rng = _ev_range_mi(body, v_type)
        cadence = str(body.get("plug_in_cadence", "every_day"))
        high_detail = bool(body.get("high_detail_osmnx", False))
        vspec = build_vehicle_spec(
            segment=v_seg,  # type: ignore[arg-type]
            vehicle_type=v_type,  # type: ignore[arg-type]
            ev_range_mi=ev_rng,
            plug_in_cadence=cadence,  # type: ignore[arg-type]
            **_thermal_kwargs(body),
            dc_plug=_dc_plug(body),
            **_own_vehicle_figures(body, v_type),
        )
        trailer_lbs = _num(body, "trailer_weight_lbs", None, lo=0.0, hi=12000.0)
        trailer_type = str(body.get("trailer_type") or "auto")
        if trailer_type not in ("auto", "flatbed", "boat_utility", "enclosed_camper", "tall_rv"):
            trailer_type = "auto"
        if trailer_lbs is not None:
            load_factor = trailer_lbs_to_load_factor(trailer_lbs, vspec.etw_lbs)

        rng = np.random.default_rng(seed)
        if progress is not None:
            progress.report(8.0, "Resolving map route & DEM elevation…", force=True)
        provider, region, router_used = self.resolve_hybrid_routing(
            all_pts,
            preferred_region=pref_reg_name,
            router=str(body.get("router", "auto")),
            high_detail_osmnx=high_detail,
        )
        provider, router_used, map_fallback = self.road_map_or_online(provider, region, router_used, progress)
        cli_reg = region.name if region.name in REGIONS else "us_cross_country"
        cli_router_flag = " --router osrm" if provider.provider_name == "osrm" and cli_reg != "us_cross_country" else ""
        stop_cli_tokens = [
            f"{s.point.id}:{int(s.dwell_min) if s.dwell_min is not None else 5}m:{s.mode}"
            for s in ui_stops
        ]
        has_dwell = any(s.mode != "pass_through" and (s.dwell_min is None or s.dwell_min > 0.0) for s in ui_stops)
        if has_dwell:
            trip_stops = [
                s.model_copy(
                    update={
                        "mode": ("park" if s.mode == "auto" else s.mode),
                        "dwell_min": (5.0 if (s.dwell_min is None and s.mode in ("auto", "park")) else s.dwell_min),
                    }
                )
                for s in ui_stops
            ]
            sub_rep = progress.subrange(12.0, 92.0) if progress is not None else None
            try:
                with activate_progress(sub_rep):
                    sched = generate_road_trip(
                        waypoints=[orig, *trip_stops, dest],
                        region=region,
                        route_provider=provider,
                        start_time=dt,
                        style=style_name,
                        cruise_over_mph=cruise_over,
                        passing_boost_mph=passing_boost,
                        disruptions=_disruptions(body),
                        traffic=traffic_val,
                        weather=weather_mode,
                        weather_condition=condition,
                        stop_dwell_min=5.0,
                        plug_at_stops=False,
                        refuel_at_stops=False,
                        grade_load_factor=load_factor,
                        trailer_weight_lbs=trailer_lbs,
                        trailer_type=trailer_type,  # type: ignore[arg-type]
                        vehicle=vspec,
                        auto_vehicle_stops=False,
                        max_daily_drive_hours=0.0,
                        use_overpass=False,
                        dt_s=0.5 if waypoints_span_km(all_pts) > 400.0 else 0.2,
                        seed=seed,
                        cache_dir=self.cache_dir,
                    )
            except SimulationCancelled:
                raise
            except Exception:
                if provider.provider_name == "osmnx" and region.name.startswith("custom_bbox_"):
                    provider = self.get_provider("us_cross_country", router="osrm")
                    router_used = "OSRM · Global Road Routing (OSMnx fallback)"
                    with activate_progress(sub_rep):
                        sched = generate_road_trip(
                            waypoints=[orig, *trip_stops, dest],
                            region=region,
                            route_provider=provider,
                            start_time=dt,
                            style=style_name,
                            cruise_over_mph=cruise_over,
                            passing_boost_mph=passing_boost,
                            disruptions=_disruptions(body),
                            traffic=traffic_val,
                            weather=weather_mode,
                            weather_condition=condition,
                            stop_dwell_min=5.0,
                            plug_at_stops=False,
                            refuel_at_stops=False,
                            grade_load_factor=load_factor,
                            trailer_weight_lbs=trailer_lbs,
                            trailer_type=trailer_type,  # type: ignore[arg-type]
                            vehicle=vspec,
                            auto_vehicle_stops=False,
                            max_daily_drive_hours=0.0,
                            use_overpass=False,
                            dt_s=0.2,
                            seed=seed,
                            cache_dir=self.cache_dir,
                        )
                else:
                    raise
            if progress is not None:
                progress.report(94.0, "Serializing drive cycle telemetry…", force=True)
            cmd = (
                f"drivecycle-gen trip --region {cli_reg} --from {orig.id} --to {dest.id}{cli_router_flag} "
                f"--stops \"{';'.join(stop_cli_tokens)}\" "
                f"--datetime {dt.strftime('%Y-%m-%dT%H:%M')} --style {style_name} --weather {weather_mode} "
                f"--condition {condition} --segment {v_seg} --vehicle-type {v_type} --seed {seed}"
                + (f" --ev-range-mi {ev_rng:g}" if ev_rng else "")
                + (f" --traffic {traffic_val}" if traffic_val else "")
                + f" --dt {sched.manifest.dt_s:g}"
                + _cli_tail(body, load_factor=load_factor, trailer_lbs=trailer_lbs, trailer_type=trailer_type, cadence=cadence)
            )
            payload = serialize_schedule_for_ui(sched, title=f"{orig.name} → {dest.name}", cli_command=cmd, destination_name=dest.name)
            payload["router_used"] = router_used
            payload["map_fallback"] = map_fallback
            payload["run_id"] = self._remember_run(sched, cli_reg)
            if progress is not None:
                progress.report(100.0, "Complete", force=True)
            return payload

        style_obj = sample_driver_style(rng) if style_name in SAMPLED_STYLE_NAMES else get_driving_style(style_name)
        style_obj = with_speed_settings(style_obj, cruise_over, passing_boost)
        temp_model = get_corridor_temperature_model(
            points=[(p.lat, p.lon) for p in all_pts],
            mode=weather_mode,
            reference_elevation_m=region.reference_elevation_m,
            seed=seed,
            cache_dir=self.cache_dir,
        )
        temp_model.prefetch_window(dt, dt + timedelta(days=1))
        if progress is not None:
            progress.report(14.0, f"Routing via {router_used}…", force=True)
        try:
            route = provider.route_through(all_pts, region, rng=rng)
        except SimulationCancelled:
            raise
        except Exception:
            if provider.provider_name == "osmnx" and region.name.startswith("custom_bbox_"):
                provider = self.get_provider("us_cross_country", router="osrm")
                router_used = "OSRM · Global Road Routing (OSMnx fallback)"
                if progress is not None:
                    progress.report(20.0, "Falling back to OSRM global routing…", force=True)
                route = provider.route_through(all_pts, region, rng=rng)
            else:
                raise
        kin_rep = progress.subrange(30.0, 92.0) if progress is not None else None
        with activate_progress(kin_rep):
            cyc = synthesize_drive_cycle(
                route=route,
                trip_id="ui_trip",
                start_time=dt,
                style=style_obj,
                traffic=traffic_val,
                temp_model=temp_model,
                dt_out_s=0.5 if route.total_distance_m > 350_000 else 0.2,
                rng=rng,
                bottlenecks=region.bottlenecks,
                grade_load_factor=load_factor,
                trailer_weight_lbs=trailer_lbs,
                trailer_type=trailer_type,  # type: ignore[arg-type]
                weather_condition=condition,
                vehicle=vspec,
                disruptions=_disruptions(body),
            )
        if progress is not None:
            progress.report(94.0, "Serializing drive cycle telemetry…", force=True)
        m = cyc.summary_metrics()
        rec = TripEventRecord(
            event_index=0,
            day_index=0,
            trip_id="ui_trip",
            start_time=dt,
            end_time=dt + timedelta(seconds=cyc.duration_s),
            duration_s=round(cyc.duration_s, 2),
            distance_km=m["distance_km"],
            summary_metrics=m,
            ground_truth={
                "origin_id": orig.id,
                "destination_id": dest.id,
                "driving_style": style_obj.name,
                "weather_condition": cyc.metadata["weather_condition"],
                "road_friction_mu": cyc.metadata["road_friction_mu"],
                "idm_active_share": cyc.metadata["idm_active_share"],
            },
        )
        manifest = ScheduleManifest(
            region=cli_reg,
            seed=seed,
            days=1,
            start_time=dt,
            dt_s=cyc.dt_s,
            events=[rec],
            ground_truth={"mode": "trip"},
        )
        cmd = (
            f"drivecycle-gen trip --region {cli_reg} --from {orig.id} --to {dest.id}{cli_router_flag} "
            + (f"--stops \"{';'.join(stop_cli_tokens)}\" " if stop_cli_tokens else "")
            + f"--datetime {dt.strftime('%Y-%m-%dT%H:%M')} --style {style_name} --weather {weather_mode} "
            f"--condition {condition} --segment {v_seg} --vehicle-type {v_type} --seed {seed}"
            + (f" --ev-range-mi {ev_rng:g}" if ev_rng else "")
            + (f" --traffic {traffic_val}" if traffic_val else "")
            + f" --dt {cyc.dt_s:g}"
            + _cli_tail(body, load_factor=load_factor, trailer_lbs=trailer_lbs, trailer_type=trailer_type, cadence=cadence)
        )
        single = GeneratedSchedule(manifest=manifest, cycles={"ui_trip": cyc})
        payload = serialize_schedule_for_ui(
            single,
            title=f"{orig.name} → {dest.name}",
            cli_command=cmd,
            destination_name=dest.name,
        )
        payload["router_used"] = router_used
        payload["map_fallback"] = map_fallback
        payload["run_id"] = self._remember_run(single, cli_reg)
        if progress is not None:
            progress.report(100.0, "Complete", force=True)
        return payload

    def run_road_trip(self, body: dict[str, Any], progress: ProgressReporter | None = None) -> dict[str, Any]:
        if progress is not None:
            progress.report(3.0, "Validating road-trip waypoints & vehicle…", force=True)
        pref_reg_name = str(body.get("region") or "us_cross_country")
        pref_reg = REGIONS.get(pref_reg_name, REGIONS["us_cross_country"])
        orig = self._parse_ui_point(body["origin"], pref_reg, "from")
        dest = self._parse_ui_point(body["destination"], pref_reg, "to")
        ui_stops = self._parse_ui_stops(body.get("stops"), pref_reg)
        waypoints: list[GeoPoint | WaypointStop] = [orig, *ui_stops, dest]
        all_pts = [orig, *(s.point for s in ui_stops), dest]
        _require_somewhere_to_go(all_pts)
        dt = datetime.fromisoformat(str(body.get("datetime", "2026-07-11T08:30")))
        style_name = str(body.get("style", "moderate"))
        cruise_over, passing_boost = _speed_settings(body)
        rt_traffic_raw = body.get("traffic")
        rt_traffic = None if rt_traffic_raw in (None, "", "auto") else str(rt_traffic_raw)
        weather_mode = str(body.get("weather", "climatology"))
        condition = str(body.get("condition", "dry"))
        load_factor = _num(body, "load_factor", 1.0, lo=1.0, hi=3.6)
        stop_mode = str(body.get("stop_mode", "both"))
        plug = stop_mode in ("charge", "both")
        refuel = stop_mode in ("refuel", "both")
        stop_dwell = _num(body, "stop_min", 20.0, lo=0.0, hi=24 * 60.0)
        auto_km = body.get("auto_stops_km")
        auto_km_f = _num(body, "auto_stops_km", None, gt=0.0) if auto_km not in (None, "", 0, "0") else None
        max_hrs = body.get("max_drive_hours")
        span_km = waypoints_span_km(all_pts)
        max_hrs_f = _num(body, "max_drive_hours", None, lo=0.0, hi=24.0) if max_hrs not in (None, "") else (9.5 if span_km > 650.0 else None)
        snap_stops = bool(body.get("snap_stops", True))
        high_detail = bool(body.get("high_detail_osmnx", False))
        seed = _int(body, "seed", 83, lo=0, hi=2**32 - 1)
        v_seg = str(body.get("vehicle_segment", "midsize_suv"))
        v_type = str(body.get("vehicle_type", "bev"))
        ev_rng = _ev_range_mi(body, v_type)
        cadence = str(body.get("plug_in_cadence", "every_day"))
        vspec = build_vehicle_spec(
            segment=v_seg,  # type: ignore[arg-type]
            vehicle_type=v_type,  # type: ignore[arg-type]
            ev_range_mi=ev_rng,
            plug_in_cadence=cadence,  # type: ignore[arg-type]
            **_thermal_kwargs(body),
            dc_plug=_dc_plug(body),
            **_own_vehicle_figures(body, v_type),
        )
        trailer_lbs = _num(body, "trailer_weight_lbs", None, lo=0.0, hi=12000.0)
        trailer_type = str(body.get("trailer_type") or "auto")
        if trailer_type not in ("auto", "flatbed", "boat_utility", "enclosed_camper", "tall_rv"):
            trailer_type = "auto"
        if trailer_lbs is not None:
            load_factor = trailer_lbs_to_load_factor(trailer_lbs, vspec.etw_lbs)

        if progress is not None:
            progress.report(8.0, "Selecting hybrid routing backend…", force=True)
        provider, region, router_used = self.resolve_hybrid_routing(
            all_pts,
            preferred_region=pref_reg_name,
            router=str(body.get("router", "auto")),
            high_detail_osmnx=high_detail,
        )
        provider, router_used, map_fallback = self.road_map_or_online(provider, region, router_used, progress)
        use_overpass = bool(body.get("use_overpass", True))
        rt_rep = progress.subrange(10.0, 92.0) if progress is not None else None
        with activate_progress(rt_rep):
            sched = generate_road_trip(
                waypoints=waypoints,
                region=region,
                route_provider=provider,
                start_time=dt,
                style=style_name,
                cruise_over_mph=cruise_over,
                passing_boost_mph=passing_boost,
                disruptions=_disruptions(body),
                traffic=rt_traffic,
                weather=weather_mode,
                weather_condition=condition,
                stop_dwell_min=stop_dwell,
                plug_at_stops=plug,
                refuel_at_stops=refuel,
                grade_load_factor=load_factor,
                trailer_weight_lbs=trailer_lbs,
                trailer_type=trailer_type,  # type: ignore[arg-type]
                vehicle=vspec,
                auto_stop_interval_km=auto_km_f,
                max_daily_drive_hours=max_hrs_f,
                snap_stops=snap_stops,
                use_overpass=use_overpass,
                dt_s=0.5 if span_km > 400.0 else 0.2,
                seed=seed,
                cache_dir=self.cache_dir,
            )
        if progress is not None:
            progress.report(94.0, "Serializing road-trip telemetry…", force=True)
        cli_reg = region.name if region.name in REGIONS else "us_cross_country"
        stop_cli_tokens = [
            f"{s.point.id}:{int(s.dwell_min)}m:{s.mode}" if s.dwell_min is not None else f"{s.point.id}:{s.mode}"
            for s in ui_stops
        ]
        cmd = (
            f"drivecycle-gen road-trip --region {cli_reg} --from {orig.id} --to {dest.id} "
            + ("--router osrm " if provider.provider_name == "osrm" and cli_reg != "us_cross_country" else "")
            + (f"--stops \"{';'.join(stop_cli_tokens)}\" " if stop_cli_tokens else "")
            + (f"--auto-stops-km {auto_km_f:.0f} " if auto_km_f else "")
            + (f"--max-drive-hours {max_hrs_f:.1f} " if max_hrs_f else "")
            + ("--snap-stops " if snap_stops and ui_stops else "")
            + ("" if plug else "--no-plug ")
            + ("--refuel-stops " if refuel else "")
            + ("" if use_overpass else "--no-overpass ")
            + f"--segment {v_seg} --vehicle-type {v_type} "
            + (f"--ev-range-mi {ev_rng:g} " if ev_rng else "")
            + (f"--traffic {rt_traffic} " if rt_traffic else "")
            + f"--stop-min {stop_dwell:g} --datetime {dt.strftime('%Y-%m-%dT%H:%M')} "
            f"--style {style_name} --weather {weather_mode} --condition {condition} "
            f"--seed {seed} --dt {sched.manifest.dt_s:g}"
            + _cli_tail(body, load_factor=load_factor, trailer_lbs=trailer_lbs, trailer_type=trailer_type, cadence=cadence)
        )
        payload = serialize_schedule_for_ui(
            sched,
            title=f"{orig.name} → {dest.name}",
            cli_command=cmd,
            destination_name=dest.name,
        )
        payload["run_id"] = self._remember_run(sched, cli_reg)
        payload["router_used"] = router_used
        payload["map_fallback"] = map_fallback
        if progress is not None:
            progress.report(100.0, "Complete", force=True)
        return payload

    def run_fleet(self, body: dict[str, Any], progress: ProgressReporter | None = None) -> dict[str, Any]:
        if progress is not None:
            progress.report(2.0, "Preparing fleet configuration…", force=True)
        n_drivers = _int(body, "drivers", 6, lo=1, hi=200)
        days = _int(body, "days", 5, lo=1, hi=14)
        start_dt = datetime.fromisoformat(str(body.get("start_date", "2026-04-06")))
        weather_mode = str(body.get("weather", "climatology"))
        condition = str(body.get("condition", "auto"))
        towing_share = _num(body, "towing_share", 0.0, lo=0.0, hi=1.0)
        max_cruise_over, max_passing_boost = _speed_settings(body)  # in a fleet: no driver faster than this
        seed = _int(body, "seed", 83, lo=0, hi=2**32 - 1)
        v_seg = str(body.get("vehicle_segment", "midsize_suv"))
        v_type = str(body.get("vehicle_type", "bev"))
        ev_rng = _ev_range_mi(body, v_type)
        cadence = str(body.get("plug_in_cadence", "every_day"))
        archetype_mix = body.get("archetype_mix") if isinstance(body.get("archetype_mix"), dict) else None
        plug_in_mix = body.get("plug_in_mix") if isinstance(body.get("plug_in_mix"), dict) else None
        vspec = build_vehicle_spec(
            segment=v_seg,  # type: ignore[arg-type]
            vehicle_type=v_type,  # type: ignore[arg-type]
            ev_range_mi=ev_rng,
            plug_in_cadence=cadence,  # type: ignore[arg-type]
            **_thermal_kwargs(body),
            dc_plug=_dc_plug(body),
            **_own_vehicle_figures(body, v_type),
        )

        location_mode = str(body.get("location_mode", "region"))
        dispersion = _int(body, "dispersion", 5, lo=1, hi=10)
        dispersion_mode_raw = str(body.get("dispersion_mode", "both"))
        dispersion_mode = "residential_only" if dispersion_mode_raw == "residential_only" else "both"
        sw_raw = body.get("shared_workplace")
        shared_workplace = (
{
                "lat": _num(sw_raw, "lat", None, lo=-90.0, hi=90.0),
                "lon": _num(sw_raw, "lon", None, lo=-180.0, hi=180.0),
                "name": str(sw_raw.get("name") or "").strip(),
            }
            if isinstance(sw_raw, dict) and sw_raw.get("lat") is not None and sw_raw.get("lon") is not None
            else None
        )
        center_raw = body.get("center")
        driver_anchors: list[dict[str, Any]] | None = None
        poi_summary: dict[str, Any] | None = None

        if location_mode == "city" and isinstance(center_raw, dict) and center_raw.get("lat") is not None and center_raw.get("lon") is not None:
            c_lat = _num(center_raw, "lat", None, lo=-90.0, hi=90.0)
            c_lon = _num(center_raw, "lon", None, lo=-180.0, hi=180.0)
            assert c_lat is not None and c_lon is not None
            c_name = str(center_raw.get("name") or f"{c_lat:.3f}, {c_lon:.3f}").strip()
            rad_km = _num(body, "radius_km", 28.0, lo=10.0, hi=60.0)
            use_ov = bool(body.get("use_overpass", True))
            poi_rep = progress.subrange(2.0, 14.0) if progress is not None else None
            with activate_progress(poi_rep):
                region, driver_anchors, poi_summary = build_city_fleet_region(
                    center_lat=c_lat,
                    center_lon=c_lon,
                    city_name=c_name,
                    radius_km=rad_km,
                    n_drivers=n_drivers,
                    dispersion=dispersion,
                    dispersion_mode=dispersion_mode,  # type: ignore[arg-type]
                    shared_workplace=shared_workplace,
                    archetype_mix=archetype_mix,
                    rng=np.random.default_rng(seed),
                    cache_dir=self.cache_dir,
                    use_overpass=use_ov,
                    check_roads=True,  # its trips are routed online anyway
                )
            provider, map_fallback = self.get_provider("us_cross_country", router="osrm"), False
            poi_src = str(poi_summary.get("poi_source", "osm_photon"))
            router_used = "OSRM + invented places" if poi_src == "synthetic" else f"OSRM + Real POIs ({poi_src})"
            flt_start = 15.0
            cli_region_str = None  # a city fleet is built from live place data: the CLI has no command for it
        else:
            base_reg = get_region(str(body.get("region", "colorado_i70_corridor")))
            use_ov = bool(body.get("use_overpass", True))
            poi_rep = progress.subrange(2.0, 10.0) if progress is not None else None
            with activate_progress(poi_rep):
                region, driver_anchors, poi_summary = expand_curated_fleet_region(
                    base_region=base_reg,
                    n_drivers=n_drivers,
                    dispersion=dispersion,
                    dispersion_mode=dispersion_mode,  # type: ignore[arg-type]
                    shared_workplace=shared_workplace,
                    archetype_mix=archetype_mix,
                    rng=np.random.default_rng(seed),
                    cache_dir=self.cache_dir,
                    use_overpass=use_ov,
                )
            provider, router_used, map_fallback = self.road_map_or_online(
                self.get_provider(base_reg.name), region, f"OSMnx · {base_reg.display_name}", progress
            )
            flt_start = 10.0
            cli_region_str = base_reg.name

        flt_dt = 1.0 if n_drivers > 25 else (0.5 if (location_mode == "city" or n_drivers > 10) else 0.25)
        flt_rep = progress.subrange(flt_start, 88.0) if progress is not None else None
        with activate_progress(flt_rep):
            fleet = generate_fleet(
                region=region,
                route_provider=provider,
                n_drivers=n_drivers,
                days=days,
                archetype_mix=archetype_mix,
                plug_in_mix=plug_in_mix,
                driver_anchors=driver_anchors,
                start_date=start_dt,
                weather=weather_mode,
                weather_condition=condition,
                towing_share=towing_share,
                max_cruise_over_mph=max_cruise_over,
                max_passing_boost_mph=max_passing_boost,
                vehicle=vspec,
                dt_s=flt_dt,
                seed=seed,
                cache_dir=self.cache_dir,
                workers=(_int(body, "workers", 1, lo=1, hi=256) if body.get("workers") not in (None, "") else None),
            )
        if progress is not None:
            progress.report(90.0, "Aggregating fleet stats & corridor volume map…", force=True)
        if cli_region_str is None:
            cmd = (
                f"# No CLI equivalent: a city fleet ({(poi_summary or {}).get('city_name') or 'custom city'}, "
                f"{n_drivers} drivers, {days} days) is built by the UI from live map data. Start it with: drivecycle-gen ui"
            )
        else:
            cmd = (
                # The command line routes a fleet on the street map only
                ("# This run was routed online, as the street map could not be downloaded; the command needs the map.\n" if map_fallback else "")
                + f"drivecycle-gen fleet --region {cli_region_str} "
                f"--drivers {n_drivers} --days {days} --start-date {start_dt.strftime('%Y-%m-%d')} "
                f"--segment {v_seg} --vehicle-type {v_type} "
                + (f"--ev-range-mi {ev_rng:g} " if ev_rng else "")
                + (f"--towing-share {towing_share:.2f} " if towing_share > 0.0 else "")
                + f"--weather {weather_mode} --condition {condition} --seed {seed} --dt {flt_dt:g}"
                + _cli_tail(
                    body,
                    load_factor=None,
                    trailer_lbs=None,
                    trailer_type="auto",
                    cadence=cadence,
                    extra_notes=(
                        "the UI's dispersed homes and workplaces and its routine and plug-in mixes "
                        "(the CLI fleet uses the region's built-in anchors and personas)",
                    ),
                )
            )
        fleet_id = uuid.uuid4().hex[:10]
        with self._jobs_lock:
            self._fleets[fleet_id] = (fleet, cmd, router_used)
            self._fleet_order.append(fleet_id)
            while len(self._fleet_order) > 3:
                old_fid = self._fleet_order.pop(0)
                self._fleets.pop(old_fid, None)
        out = serialize_fleet_for_ui(
            fleet,
            region,
            poi_summary=poi_summary,
            cli_command=cmd,
            router_used=router_used,
            fleet_id=fleet_id,
            inline_max_drivers=12,
        )
        out["map_fallback"] = map_fallback
        if progress is not None:
            progress.report(100.0, "Complete", force=True)
        return out

    def get_fleet_driver_payload(self, fleet_id: str, driver_id: str) -> dict[str, Any] | None:
        with self._jobs_lock:
            entry = self._fleets.get(fleet_id)
        if entry is None:
            return None
        fleet, cmd, router_used = entry
        sched = fleet.schedules.get(driver_id)
        if sched is None:
            return None
        drv_meta = next(
            (d for d in (fleet.fleet_manifest.get("drivers") or []) if str(d.get("driver_id")) == driver_id),  # type: ignore[union-attr]
            {},
        )
        title = f"{driver_id} ({drv_meta.get('archetype', drv_meta.get('persona', ''))}) · {drv_meta.get('home_name', '')} → {drv_meta.get('work_name', '')}"
        dp = serialize_schedule_for_ui(
            sched,
            title=title,
            cli_command=cmd,
            max_points=320,
            dedupe_map_legs=True,
        )
        dp["router_used"] = router_used
        return dp

    def export_fleet_zip(
        self,
        fleet_id: str,
        formats: tuple[str, ...] = ("csv",),
    ) -> tuple[bytes, str] | None:
        with self._jobs_lock:
            entry = self._fleets.get(fleet_id)
        if entry is None:
            return None
        fleet, _cmd, _router_used = entry
        region_slug = str(fleet.fleet_manifest.get("region", "fleet")).replace(" ", "_").lower()
        n_drv = int(fleet.fleet_manifest.get("n_drivers", len(fleet.schedules)))
        days = int(fleet.fleet_manifest.get("days", 1))
        fmt_tag = "_".join(f.lower() for f in formats if f.lower() in ("csv", "mat", "npz")) or "csv"
        filename = f"fleet_{region_slug}_{n_drv}drv_{days}d_{fmt_tag}.zip"
        raw = export_fleet_zip_bytes(fleet, formats=formats)
        return raw, filename

    def _job_snapshot(self, job: _StudioJob, include_result: bool = True) -> dict[str, Any]:
        end_ts = job.finished_at if job.finished_at is not None else time.monotonic()
        snap: dict[str, Any] = {
            "job_id": job.job_id,
            "kind": job.kind,
            "status": job.status,
            "progress": round(100.0 if job.status == "done" else job.reporter.progress_pct, 1),
            "stage": "Cancelled" if job.status == "cancelled" else job.reporter.stage,
            "elapsed_s": round(max(0.0, end_ts - job.started_at), 2),
        }
        if include_result and job.status == "done" and job.result is not None:
            snap["result"] = job.result
        if job.status == "error" and job.error is not None:
            snap["error"] = job.error
        return snap

    def start_job(self, kind: str, params: dict[str, Any], *, cancel_previous: bool = True) -> dict[str, Any]:
        if kind not in ("trip", "road-trip", "fleet"):
            raise ValueError(f"Unsupported simulation job kind: {kind!r}")
        job_id = uuid.uuid4().hex[:12]
        reporter = ProgressReporter()
        job = _StudioJob(job_id=job_id, kind=kind, reporter=reporter)

        with self._jobs_lock:
            if cancel_previous and self._active_job_id and self._active_job_id in self._jobs:
                prev = self._jobs[self._active_job_id]
                if prev.status == "running":
                    prev.reporter.cancel()
                    prev.status = "cancelled"
                    prev.finished_at = time.monotonic()
            # Keep memory bounded by pruning oldest finished jobs
            if len(self._jobs) >= 16:
                finished = [
                    (j.finished_at or j.started_at, jid)
                    for jid, j in self._jobs.items()
                    if j.status != "running"
                ]
                finished.sort()
                for _, old_id in finished[: max(0, len(self._jobs) - 10)]:
                    self._jobs.pop(old_id, None)
            self._jobs[job_id] = job
            self._active_job_id = job_id

        def _worker() -> None:
            try:
                with activate_progress(reporter):
                    if kind == "trip":
                        res = self.run_trip(params, progress=reporter)
                    elif kind == "road-trip":
                        res = self.run_road_trip(params, progress=reporter)
                    else:
                        res = self.run_fleet(params, progress=reporter)
                with self._jobs_lock:
                    if job.status == "running" and not reporter.is_cancelled:
                        job.result = res
                        job.status = "done"
                        job.finished_at = time.monotonic()
            except SimulationCancelled:
                with self._jobs_lock:
                    job.status = "cancelled"
                    job.finished_at = time.monotonic()
            except Exception as exc:
                with self._jobs_lock:
                    if job.status != "cancelled":
                        job.status = "error"
                        job.error = _in_plain_words(exc)
                        job.finished_at = time.monotonic()

        job.thread = threading.Thread(target=_worker, name=f"studio-job-{job_id}", daemon=True)
        job.thread.start()
        return self._job_snapshot(job, include_result=False)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._jobs_lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            return self._job_snapshot(job, include_result=True)

    def cancel_job(self, job_id: str) -> dict[str, Any] | None:
        with self._jobs_lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            job.reporter.cancel()
            if job.status == "running":
                job.status = "cancelled"
                job.finished_at = time.monotonic()
            return self._job_snapshot(job, include_result=False)


    def stop_jobs(self, timeout_s: float = 5.0) -> None:
        """Cancel whatever is running and give it a moment to stop its worker processes."""
        with self._jobs_lock:
            jobs = list(self._jobs.values())
        for job in jobs:
            if job.status == "running":
                self.cancel_job(job.job_id)
        deadline = time.monotonic() + timeout_s
        for job in jobs:
            if job.thread is not None:
                job.thread.join(timeout=max(0.0, deadline - time.monotonic()))


_LOOPBACK_HOSTNAMES = frozenset({"127.0.0.1", "localhost", "::1"})
_WILDCARD_BIND_HOSTS = frozenset({"", "0.0.0.0", "::"})


def _hostname_of(host_header: str) -> str:
    """Lower-cased hostname from a `Host` header value (port and IPv6 brackets removed)."""
    value = (host_header or "").strip().lower()
    if value.startswith("["):
        return value[1:].split("]", 1)[0]
    return value.rsplit(":", 1)[0] if value.count(":") == 1 else value


def _allowed_hostnames(bind_host: str) -> frozenset[str] | None:
    """Hostnames a request may address the server by; None when bound to every interface (any name is valid)."""
    bind = (bind_host or "").strip().lower().strip("[]")
    if bind in _WILDCARD_BIND_HOSTS:
        return None
    names = set(_LOOPBACK_HOSTNAMES) | {bind}
    if bind not in _LOOPBACK_HOSTNAMES:
        machine = socket.gethostname().lower()
        names |= {machine, f"{machine}.local"}
    return frozenset(names)


def _make_handler(
    state: _StudioState, bind_host: str = "127.0.0.1", window: AppWindowWatch | None = None
) -> type[BaseHTTPRequestHandler]:
    allowed_hosts = _allowed_hostnames(bind_host)

    class StudioHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _reject_reason(self, path: str) -> str | None:
            """Why this request must be refused, or None if it is the local UI (or a local script) calling.

            The server only serves its own page, so it sends no CORS headers and refuses requests that another
            web site could make the user's browser send: a `Host` it does not answer to (DNS rebinding), and
            API calls whose `Origin` / `Sec-Fetch-Site` show they come from a different site.
            """
            host_header = str(self.headers.get("Host", ""))
            if allowed_hosts is not None and _hostname_of(host_header) not in allowed_hosts:
                return f"Host {host_header!r} is not served here"
            if not path.startswith("/api/"):
                return None
            origin = self.headers.get("Origin")
            if origin is not None:
                o = urlparse(origin.strip())
                if o.scheme not in ("http", "https") or o.netloc.lower() != host_header.strip().lower():
                    return "cross-origin requests are not allowed"
            fetch_site = self.headers.get("Sec-Fetch-Site")
            if fetch_site is not None and fetch_site.strip().lower() not in ("same-origin", "none"):
                return "cross-site requests are not allowed"
            return None

        def _send_json(self, obj: Any, status: int = 200) -> None:
            try:
                raw = json.dumps(obj, allow_nan=False).encode("utf-8")
            except ValueError:
                # A NaN or infinity somewhere in the result: `json.dumps` would write the bare word NaN,
                # which no browser can parse. Send null in its place.
                raw = json.dumps(_json_safe(obj), allow_nan=False).encode("utf-8")
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                return

        def _send_bytes(self, raw: bytes, content_type: str, filename: str | None = None) -> None:
            try:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                if filename:
                    self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                return

        def _send_file(self, path: Path) -> None:
            if not path.exists() or not path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "File not found")
                return
            mime, _ = mimetypes.guess_type(str(path))
            raw = path.read_bytes()
            try:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", (mime or "application/octet-stream") + "; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                return

        def do_OPTIONS(self) -> None:
            # No CORS headers: a cross-origin preflight gets no permission, so the browser blocks the request
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Allow", "GET, POST, OPTIONS")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            reason = self._reject_reason(parsed.path)
            if reason is not None:
                self._send_json({"error": reason}, status=403)
                return
            try:
                self._handle_get(parsed)
            except (ValueError, KeyError) as exc:
                # Malformed query values (e.g. lat=abc) get an answer instead of a dropped connection
                self._send_json({"error": f"Bad request: {exc}"}, status=400)

        def _handle_get(self, parsed: Any) -> None:
            if parsed.path == "/api/health":
                self._send_json(
                    {"status": "ok", "mode": "live", "app_window": window is not None, "instance": state.instance}
                )
                return
            if parsed.path == "/api/window" and window is not None:
                key = str(self.headers.get("Sec-WebSocket-Key", "")).strip()
                if str(self.headers.get("Upgrade", "")).lower() != "websocket" or not key.isascii() or not key:
                    self._send_json({"error": "This address only accepts a WebSocket"}, status=400)
                    return
                self.close_connection = True
                try:
                    hold_page_connection(self.connection, key, window)
                except OSError:
                    pass  # the page was gone before the answer
                return
            if parsed.path == "/api/config":
                self._send_json(_config_payload())
                return
            if parsed.path.startswith("/api/jobs/"):
                job_id = parsed.path[len("/api/jobs/") :].strip("/")
                snap = state.get_job(job_id)
                if snap is None:
                    self._send_json({"error": f"Unknown job {job_id}"}, status=404)
                else:
                    self._send_json(snap)
                return
            if parsed.path.startswith("/api/run/") and parsed.path.endswith("/cycle.csv"):
                run_id = parsed.path[len("/api/run/") : -len("/cycle.csv")].strip("/")
                exported_csv = state.export_run_csv(run_id)
                if exported_csv is None:
                    self._send_json({"error": f"Unknown or expired run {run_id}"}, status=404)
                else:
                    self._send_bytes(exported_csv[0], "text/csv; charset=utf-8", filename=exported_csv[1])
                return
            if parsed.path.startswith("/api/fleet/") and parsed.path.endswith("/export.zip"):
                fid = parsed.path[len("/api/fleet/") : -len("/export.zip")].strip("/")
                qs = parse_qs(parsed.query)
                fmt_raw = str(qs.get("formats", ["csv"])[0])
                fmts = tuple(f.strip().lower() for f in fmt_raw.split(",") if f.strip())
                exported = state.export_fleet_zip(fid, formats=fmts or ("csv",))
                if exported is None:
                    self._send_json({"error": f"Unknown or expired fleet {fid}"}, status=404)
                else:
                    raw_zip, fname = exported
                    self._send_bytes(raw_zip, "application/zip", filename=fname)
                return
            if parsed.path.startswith("/api/fleet/") and "/driver/" in parsed.path:
                tail = parsed.path[len("/api/fleet/") :]
                fid, did = tail.split("/driver/", 1)
                dp = state.get_fleet_driver_payload(fid.strip("/"), did.strip("/"))
                if dp is None:
                    self._send_json({"error": f"Unknown fleet/driver {fid}/{did}"}, status=404)
                else:
                    self._send_json(dp)
                return
            if parsed.path == "/api/geocode":
                qs = parse_qs(parsed.query)
                q = str(qs.get("q", [""])[0]).strip()
                q1 = {k: v[0] for k, v in qs.items() if v}
                lim = _int(q1, "limit", 6, lo=1, hi=10)
                b_lat = _num(q1, "lat", None, lo=-90.0, hi=90.0)
                b_lon = _num(q1, "lon", None, lo=-180.0, hi=180.0)
                res = geocode_search(q, cache_dir=state.cache_dir, limit=lim, bias_lat=b_lat, bias_lon=b_lon)
                self._send_json({"results": res})
                return
            if parsed.path == "/api/reverse":
                qs = parse_qs(parsed.query)
                q1 = {k: v[0] for k, v in qs.items() if v}
                lat = _num(q1, "lat", 42.3316, lo=-90.0, hi=90.0)
                lon = _num(q1, "lon", -83.0466, lo=-180.0, hi=180.0)
                place = reverse_geocode(lat, lon, cache_dir=state.cache_dir)
                self._send_json({"place": place})
                return
            if parsed.path == "/api/stations":
                qs = parse_qs(parsed.query)
                q1 = {k: v[0] for k, v in qs.items() if v}
                lat = _num(q1, "lat", 39.63, lo=-90.0, hi=90.0)
                lon = _num(q1, "lon", -106.07, lo=-180.0, hi=180.0)
                kind = str(qs.get("kind", ["any"])[0])
                use_ov = qs.get("overpass", ["1"])[0] != "0"
                finder = StationFinder(cache_dir=state.cache_dir, use_overpass=use_ov)
                st = finder.find_nearest(lat, lon, kind=kind, max_radius_km=20.0)  # type: ignore[arg-type]
                self._send_json({"station": st.model_dump() if st else None})
                return
            rel = "index.html" if parsed.path in ("/", "") else parsed.path.lstrip("/")
            if window is not None and rel == "index.html":
                window.page_requested()
            target = (state.docs_dir / rel).resolve()
            if not target.is_relative_to(state.docs_dir.resolve()):
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            self._send_file(target)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            reason = self._reject_reason(parsed.path)
            if reason is not None:
                self._send_json({"error": reason}, status=403)
                return
            try:
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._send_json({"error": "Content-Length must be a whole number"}, status=400)
                    return
                if length > _MAX_POST_BYTES:
                    # Nothing this page sends comes near the limit; the body is not read at all
                    self.close_connection = True
                    self._send_json(
                        {"error": f"Request body is {length:,} bytes; the limit is {_MAX_POST_BYTES:,}."}, status=413
                    )
                    return
                ctype = str(self.headers.get("Content-Type", "")).split(";", 1)[0].strip().lower()
                if length > 0 and ctype != "application/json":
                    # A JSON content type forces a CORS preflight from other sites, which this server never grants
                    self._send_json({"error": "Content-Type must be application/json"}, status=415)
                    return
                try:
                    body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
                except ValueError as exc:  # json.JSONDecodeError and UnicodeDecodeError
                    self._send_json({"error": f"Request body is not valid JSON: {exc}"}, status=400)
                    return
                if not isinstance(body, dict):
                    self._send_json({"error": "Request body must be a JSON object"}, status=400)
                    return
                if parsed.path == "/api/jobs":
                    kind = str(body.get("kind", "trip"))
                    params = body.get("params") if isinstance(body.get("params"), dict) else body
                    cancel_prev = bool(body.get("cancel_previous", True))
                    snap = state.start_job(kind, params, cancel_previous=cancel_prev)
                    self._send_json(snap, status=202)
                elif parsed.path.startswith("/api/jobs/") and parsed.path.endswith("/cancel"):
                    job_id = parsed.path[len("/api/jobs/") : -len("/cancel")].strip("/")
                    snap = state.cancel_job(job_id)
                    if snap is None:
                        self._send_json({"error": f"Unknown job {job_id}"}, status=404)
                    else:
                        self._send_json(snap)
                elif parsed.path == "/api/run/trip":
                    self._send_json(state.run_trip(body))
                elif parsed.path == "/api/run/road-trip":
                    self._send_json(state.run_road_trip(body))
                elif parsed.path == "/api/run/fleet":
                    self._send_json(state.run_fleet(body))
                else:
                    self._send_json({"error": f"Unknown endpoint {parsed.path}"}, status=404)
            except (ValueError, KeyError, FileNotFoundError) as exc:
                # The request asked for something that cannot be done: a bad value, an unknown region
                msg = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
                self._send_json({"error": str(msg)}, status=400)
            except Exception as exc:
                # Anything else is the simulator's failure (or a map service's), not the caller's
                self._send_json({"error": f"{type(exc).__name__}: {exc}"}, status=500)

    return StudioHandler


class _StudioServer(ThreadingHTTPServer):
    # On Windows this option lets two programs listen on one port, and either may get the requests
    allow_reuse_address = os.name != "nt"
    window: AppWindowWatch | None = None

    def server_bind(self) -> None:
        # HTTPServer also looks up the machine's full network name here, which nothing uses. Where name
        # lookups are slow, that held up every start by more than half a minute.
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

    def service_actions(self) -> None:  # called about twice a second by serve_forever()
        if self.window is not None and self.window.should_stop():
            raise AppWindowClosed


# How many ports after the requested one app mode tries when another program is using it
_APP_PORT_TRIES = 20


def serve_ui(
    host: str = "127.0.0.1",
    port: int = 8765,
    cache_dir: str = "cache",
    open_browser: bool = True,
    app: bool = False,
) -> None:
    """Start the local DriveCycle Studio HTTP server.

    With `app`, it behaves like a desktop program: it stops when its last browser window is closed, a second
    start opens the one already running, and a port in use by another program is stepped over.
    """
    state = _StudioState(cache_dir=cache_dir)
    window = AppWindowWatch() if app else None
    handler = _make_handler(state, bind_host=host, window=window)
    server: _StudioServer | None = None
    for candidate in range(port, min(port + _APP_PORT_TRIES, 65536) if app else port + 1):
        try:
            server = _StudioServer((host, candidate), handler)
            break
        except OSError as exc:
            if not app:
                if exc.errno in (errno.EADDRINUSE, errno.EACCES):
                    raise ValueError(f"Port {port} is already in use or not allowed; choose another with --port.") from exc
                raise
            url = f"http://{host}:{candidate}"
            if is_same_studio(url, state.instance):
                print(f"DriveCycle Studio is already running at {url}")
                if open_browser:
                    webbrowser.open(url)
                return
    if server is None:
        raise ValueError(f"No free port between {port} and {port + _APP_PORT_TRIES - 1}; choose another with --port.")
    server.window = window
    url = f"http://{host}:{server.server_address[1]}"
    print(f"DriveCycle Studio running at {url} (serving {state.docs_dir})")
    print("Close its browser window, or press Ctrl+C here, to stop it." if app else "Press Ctrl+C to stop.", flush=True)
    if open_browser:
        # The socket is already listening, so a browser that asks early just waits for the loop to start
        threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
    try:
        server.serve_forever()
    except AppWindowClosed:
        print("Browser window closed: DriveCycle Studio has stopped.")
    except KeyboardInterrupt:
        print("\nShutting down DriveCycle Studio.")
    finally:
        server.server_close()
        state.stop_jobs()


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()
    serve_ui()
