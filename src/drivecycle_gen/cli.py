"""Command-line interface for drivecycle-gen."""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from drivecycle_gen.elevation import ElevationFallbackWarning, MetroDetroitTerrainProvider, OpenTopoDataProvider
from drivecycle_gen.export import VALID_EXPORT_FORMATS, export_schedule
from drivecycle_gen.expressways import DISRUPTION_LEVELS
from drivecycle_gen.kinematics import (
    CRUISE_OVER_MPH_RANGE,
    PASSING_BOOST_MPH_RANGE,
    SAMPLED_STYLE_NAMES,
    TRAFFIC_PROFILES,
    get_driving_style,
    sample_driver_style,
    synthesize_drive_cycle,
    with_speed_settings,
)
from drivecycle_gen.map_view import write_map_viewer
from drivecycle_gen.models import (
    GeoPoint,
    RegionSpec,
    ScheduleManifest,
    SoakEventRecord,
    StopMode,
    TripEventRecord,
    VehicleSpec,
    WaypointStop,
)
from drivecycle_gen.personas import PERSONAS
from drivecycle_gen.regions import REGIONS, get_region, point_in_region
from drivecycle_gen.routing import OSMnxRouteProvider, OSRMRouteProvider, RouteProvider
from drivecycle_gen.scheduler import (
    GeneratedFleet,
    GeneratedSchedule,
    _depletion_ground_truth,
    generate_fleet,
    generate_road_trip,
    generate_schedule,
)
from drivecycle_gen.vehicle import EPA_VEHICLE_SEGMENTS, build_vehicle_spec
from drivecycle_gen.weather import SEASON_PRESETS, get_corridor_temperature_model, get_temperature_model

WEATHER_CHOICES = ["nasa_power", "historical", "climatology", "open-meteo", *sorted(SEASON_PRESETS)]
CONDITION_CHOICES = ["dry", "rain", "heavy_rain", "snow", "ice", "auto"]
STYLE_CHOICES = ["calm", "moderate", "aggressive", "sample", "gentle", "mixed"]
SEGMENT_CHOICES = list(EPA_VEHICLE_SEGMENTS.keys())
VEHICLE_TYPE_CHOICES = ["bev", "phev", "hybrid", "ice"]
CADENCE_CHOICES = ["every_day", "every_other_day", "every_3_days", "workplace", "never"]


def _add_speed_args(sp: argparse.ArgumentParser, fleet: bool = False) -> None:
    lo_c, hi_c = CRUISE_OVER_MPH_RANGE
    lo_p, hi_p = PASSING_BOOST_MPH_RANGE
    if fleet:
        cruise = f"No driver cruises more than this many mph over the limit on a freeway ({lo_c:g} to {hi_c:g}; default: each driver's own style)."
        boost = f"No driver speeds up by more than this many mph to pass ({lo_p:g} to {hi_p:g}; 0 = no passing speed-ups)."
    else:
        cruise = f"Cruising speed over the posted limit on a freeway, in mph ({lo_c:g} to {hi_c:g}; default: from --style: calm 2.5, moderate 7.5, aggressive 13, and less where the limit is above 65)."
        boost = f"Extra speed of a brief freeway pass, in mph ({lo_p:g} to {hi_p:g}; 0 = none; default: from --style: 5, 8, 12.5)."
    sp.add_argument("--cruise-over-mph", type=float, default=None, help=cruise)
    sp.add_argument("--passing-boost-mph", type=float, default=None, help=boost)
    _add_disruptions_arg(sp)


def _add_disruptions_arg(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--disruptions", default="typical", choices=DISRUPTION_LEVELS, help="Crashes, breakdowns and roadworks on expressways, at typical rates or none (default: typical).")


def _road_load(text: str) -> tuple[float, float, float]:
    try:
        a, b, c = (float(x) for x in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected three numbers A,B,C such as 27.02,0.2873,0.0122, got {text!r}") from None
    return a, b, c


def _add_vehicle_args(sp: argparse.ArgumentParser, default_vtype: str | None = None) -> None:
    sp.add_argument("--segment", default=None, choices=SEGMENT_CHOICES, help="EPA vehicle segment (default: midsize_suv).")
    sp.add_argument("--vehicle-type", default=default_vtype, choices=VEHICLE_TYPE_CHOICES, help="Vehicle propulsion class (bev, phev, hybrid, ice).")
    sp.add_argument("--ev-range-mi", type=float, default=None, help="Target rated EV range in miles (BEV/PHEV).")
    sp.add_argument("--fuel-range-mi", type=float, default=None, help="Target rated fuel tank range in miles (ICE/Hybrid/PHEV).")
    sp.add_argument("--test-weight-lbs", type=float, default=None, help="Your own car's EPA test weight in pounds: the empty car plus 300 (default: the segment's average).")
    sp.add_argument("--road-load", type=_road_load, default=None, metavar="A,B,C", help="Your own car's EPA target road-load coefficients in lbf, lbf/mph and lbf/mph^2, e.g. 27.02,0.2873,0.0122 (default: the segment's average).")
    sp.add_argument("--battery-kwh", type=float, default=None, help="Your own car's usable battery size in kWh (BEV/PHEV). Without --ev-range-mi the range follows from it.")
    sp.add_argument("--plug-in", default=None, choices=CADENCE_CHOICES, help="How often the driver plugs in at home, or at work when the persona has no home charger (every_day, every_other_day, every_3_days, workplace, never).")
    sp.add_argument("--dc-plug", default=None, choices=["any", "ccs", "nacs"], help="Fast chargers an EV can use on road trips: any (own plug plus adapter, the default), or only those with a CCS or a NACS plug. In Europe, ccs is a car that is not a Tesla (CCS2 chargers, and Tesla sites open to all) and nacs a Tesla (CCS2 chargers and all Tesla sites).")
    sp.add_argument("--regen-eff", type=float, default=None, help="Override braking regen capture efficiency (0.0-0.95).")
    sp.add_argument("--soak-dt", type=float, default=60.0, help="Coarse soak time step (s) for stitched continuous full_cycle export (default: 60.0).")
    sp.add_argument("--no-stitched", action="store_true", help="Skip exporting variable-step stitched full_cycle.npz/.mat.")


def _vehicle_from_args(args: argparse.Namespace, always_build: bool = False) -> VehicleSpec | None:
    has_explicit = any(
        getattr(args, k, None) is not None
        for k in (
            "segment", "vehicle_type", "ev_range_mi", "fuel_range_mi", "plug_in", "regen_eff", "dc_plug",
            "test_weight_lbs", "road_load", "battery_kwh",
        )
    )
    if not has_explicit and not always_build:
        return None
    return build_vehicle_spec(
        segment=getattr(args, "segment", None) or "midsize_suv",
        vehicle_type=getattr(args, "vehicle_type", None) or "bev",
        ev_range_mi=getattr(args, "ev_range_mi", None),
        fuel_range_mi=getattr(args, "fuel_range_mi", None),
        plug_in_cadence=getattr(args, "plug_in", None),
        regen_efficiency=getattr(args, "regen_eff", None),
        dc_plug=getattr(args, "dc_plug", None) or "any",
        test_weight_lbs=getattr(args, "test_weight_lbs", None),
        road_load_lbf=getattr(args, "road_load", None),
        battery_kwh=getattr(args, "battery_kwh", None),
    )


def _build_route_provider(
    cache_dir: str,
    elevation: str,
    region_name: str = "metro_detroit_north",
    router: str = "auto",
    waypoints: list[GeoPoint] | None = None,
) -> RouteProvider:
    region = get_region(region_name)
    outside_region = bool(waypoints and any(not point_in_region(pt, region) for pt in waypoints))
    use_osrm = router == "osrm" or (router == "auto" and (region_name == "us_cross_country" or outside_region))
    use_dem = elevation == "opentopodata" or (elevation == "auto" and (region_name != "metro_detroit_north" or use_osrm))
    elev = OpenTopoDataProvider(cache_dir=cache_dir) if use_dem else MetroDetroitTerrainProvider()
    if use_osrm:
        return OSRMRouteProvider(cache_dir=cache_dir, elevation_provider=elev)
    return OSMnxRouteProvider(cache_dir=cache_dir, elevation_provider=elev)


def _print_delays(events: list) -> None:
    """Print the crashes, breakdowns and roadworks that cost a trip at least 5 minutes."""
    for ev in events:
        for d in (getattr(ev, "ground_truth", None) or {}).get("disruptions") or []:
            if d["delay_min"] >= 5.0:
                where = f"near {d['near']}" if d["near"] else f"at {d['at_km']:.0f} km"
                print(f"  delay | {ev.trip_id} | {d['kind']} {where} (simulated) | {d['delay_min']:.0f} min")


def _warn_stopped_on_empty(events: list, label: str = "") -> int:
    """Print a stderr warning for every trip that ran out of battery/fuel before its destination."""
    n = 0
    for ev in events:
        gt = getattr(ev, "ground_truth", None) or {}
        if not gt.get("stopped_on_empty"):
            continue
        n += 1
        print(
            f"warning: {label}{getattr(ev, 'trip_id', 'trip')} ran out of energy after {gt.get('driven_km', 0.0):.1f} km "
            f"of a {gt.get('planned_route_km', 0.0):.1f} km route ({gt.get('origin_id')} -> {gt.get('destination_id')}); "
            "the vehicle stops there and does not reach its destination.",
            file=sys.stderr,
        )
    return n


def _warn_weather_fallback(ground_truth: dict, label: str = "") -> None:
    """Say so on stderr when the requested live/historical weather could not be fetched."""
    if not ground_truth.get("weather_fallback_used"):
        return
    print(
        f"warning: {label}weather {ground_truth.get('weather_requested')!r} could not be fetched for all or part of "
        f"the run; built-in climatology was used instead (the manifest records weather={ground_truth.get('weather')!r}).",
        file=sys.stderr,
    )


def _warn_ignored_vehicle_flags(args: argparse.Namespace) -> None:
    """Point out vehicle flags that cannot apply to the chosen vehicle type instead of dropping them silently."""
    vtype = getattr(args, "vehicle_type", None)
    if vtype is None:
        return
    ignored: list[str] = []
    if vtype in ("ice", "hybrid"):
        if getattr(args, "ev_range_mi", None) is not None:
            ignored.append("--ev-range-mi (no plug-in battery)")
        if getattr(args, "battery_kwh", None) is not None:
            ignored.append("--battery-kwh (no plug-in battery)")
        if getattr(args, "plug_in", None) is not None:
            ignored.append("--plug-in (it does not plug in)")
    if vtype == "bev" and getattr(args, "fuel_range_mi", None) is not None:
        ignored.append("--fuel-range-mi (no fuel tank)")
    for item in ignored:
        print(f"warning: {item} is ignored for --vehicle-type {vtype}.", file=sys.stderr)


def _check_fleet_out_dir(out_root: Path, driver_ids: list[str], clean: bool) -> None:
    """Refuse to mix a new fleet with driver folders an earlier, larger run left in the same output folder."""
    if not out_root.is_dir():
        return
    keep = set(driver_ids)
    stale = sorted(
        child for child in out_root.iterdir()
        if child.is_dir() and re.fullmatch(r"driver_\d+", child.name) and child.name not in keep and (child / "schedule.json").exists()
    )
    if not stale:
        return
    names = ", ".join(c.name for c in stale[:6]) + (f" and {len(stale) - 6} more" if len(stale) > 6 else "")
    if not clean:
        raise ValueError(
            f"Output folder {out_root} holds {len(stale)} driver folder(s) from an earlier fleet run that this run "
            f"would not replace ({names}). Use a different --out, or pass --clean to delete them."
        )
    for child in stale:
        shutil.rmtree(child)
    print(f"Removed {len(stale)} driver folder(s) left by an earlier fleet run: {names}.", file=sys.stderr)


def _whole_day_start(start_dt: datetime) -> datetime:
    """Schedules cover whole days from 00:00; say so when --start-date carries a time of day."""
    midnight = start_dt.replace(hour=0, minute=0, second=0, microsecond=0)
    if start_dt != midnight:
        print(
            f"warning: the time of day in --start-date ({start_dt:%H:%M}) is ignored; "
            f"the schedule starts at 00:00 on {midnight:%Y-%m-%d}.",
            file=sys.stderr,
        )
    return midnight


def _parse_formats(raw: str) -> tuple[str, ...]:
    """Parse and validate comma-separated export formats."""
    fmts = tuple(dict.fromkeys(f.strip().lower() for f in raw.split(",") if f.strip()))
    if not fmts:
        raise ValueError(
            f"--formats must include at least one format. Valid formats: {', '.join(VALID_EXPORT_FORMATS)}"
        )
    unknown = [f for f in fmts if f not in VALID_EXPORT_FORMATS]
    if unknown:
        raise ValueError(
            f"Unknown export format(s): {', '.join(unknown)}. Valid formats: {', '.join(VALID_EXPORT_FORMATS)}"
        )
    return fmts


def _parse_iso_datetime(raw: str, flag: str) -> datetime:
    """Parse an ISO date or datetime string with a clean user-facing error."""
    try:
        return datetime.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid {flag} value {raw!r}: expected ISO format (e.g. '2026-04-06T07:45' or '2026-04-06')."
        ) from exc


def _validate_origin_destination(orig: GeoPoint, dest: GeoPoint, stops: list[WaypointStop]) -> None:
    """Reject identical origin and destination unless intermediate stops make it a round trip."""
    if stops:
        return
    same_id = orig.id == dest.id
    same_coords = abs(orig.lat - dest.lat) < 1e-6 and abs(orig.lon - dest.lon) < 1e-6
    if same_id or same_coords:
        raise ValueError(
            f"Origin and destination are identical ({orig.id!r}). "
            "Choose a different destination or add intermediate --stops for a round trip."
        )


def _validate_common_args(args: argparse.Namespace) -> None:
    """Validate numeric ranges and shared CLI flags upfront before routing or simulation."""
    if hasattr(args, "dt"):
        if not math.isfinite(args.dt) or args.dt < 0.01 or args.dt > 2.0:
            raise ValueError(f"--dt must be a finite value in [0.01, 2.0] seconds, got {args.dt!r}.")
    if hasattr(args, "seed") and args.seed < 0:
        raise ValueError(f"--seed must be >= 0, got {args.seed!r}.")
    if hasattr(args, "days") and args.days < 1:
        raise ValueError(f"--days must be >= 1, got {args.days!r}.")
    if hasattr(args, "drivers") and args.drivers < 1:
        raise ValueError(f"--drivers must be >= 1, got {args.drivers!r}.")
    if hasattr(args, "load_factor"):
        if not math.isfinite(args.load_factor) or args.load_factor < 1.0 or args.load_factor > 3.6:
            raise ValueError(f"--load-factor must be a finite value in [1.0, 3.6], got {args.load_factor!r}.")
    for flag, attr, (lo, hi) in (
        ("--cruise-over-mph", "cruise_over_mph", CRUISE_OVER_MPH_RANGE),
        ("--passing-boost-mph", "passing_boost_mph", PASSING_BOOST_MPH_RANGE),
    ):
        val = getattr(args, attr, None)
        if val is not None and (not math.isfinite(val) or val < lo or val > hi):
            raise ValueError(f"{flag} must be a finite value in [{lo:g}, {hi:g}] mph, got {val!r}.")
    if hasattr(args, "towing_share"):
        if not math.isfinite(args.towing_share) or args.towing_share < 0.0 or args.towing_share > 1.0:
            raise ValueError(f"--towing-share must be a finite value in [0.0, 1.0], got {args.towing_share!r}.")
    if getattr(args, "ev_range_mi", None) is not None:
        if not math.isfinite(args.ev_range_mi) or args.ev_range_mi <= 0.0:
            raise ValueError(f"--ev-range-mi must be a finite value > 0, got {args.ev_range_mi!r}.")
    if getattr(args, "fuel_range_mi", None) is not None:
        if not math.isfinite(args.fuel_range_mi) or args.fuel_range_mi <= 0.0:
            raise ValueError(f"--fuel-range-mi must be a finite value > 0, got {args.fuel_range_mi!r}.")
    if getattr(args, "regen_eff", None) is not None:
        if not math.isfinite(args.regen_eff) or args.regen_eff < 0.0 or args.regen_eff > 0.95:
            raise ValueError(f"--regen-eff must be a finite value in [0.0, 0.95], got {args.regen_eff!r}.")
    if getattr(args, "soak_dt", None) is not None:
        if not math.isfinite(args.soak_dt) or args.soak_dt < 1.0:
            raise ValueError(f"--soak-dt must be a finite value >= 1.0 seconds, got {args.soak_dt!r}.")
    if getattr(args, "stop_min", None) is not None:
        if not math.isfinite(args.stop_min) or args.stop_min < 0.0:
            raise ValueError(f"--stop-min must be a finite value >= 0 minutes, got {args.stop_min!r}.")
    if getattr(args, "auto_stops_km", None) is not None:
        if not math.isfinite(args.auto_stops_km) or args.auto_stops_km <= 0.0:
            raise ValueError(f"--auto-stops-km must be a finite value > 0, got {args.auto_stops_km!r}.")
    if getattr(args, "max_drive_hours", None) is not None:
        if not math.isfinite(args.max_drive_hours) or args.max_drive_hours < 0.0:
            raise ValueError(f"--max-drive-hours must be a finite value >= 0, got {args.max_drive_hours!r}.")
    if getattr(args, "workers", None) is not None and args.workers < 1:
        raise ValueError(f"--workers must be >= 1, got {args.workers!r}.")
    if getattr(args, "max_trips", None) is not None and args.max_trips < 1:
        raise ValueError(f"--max-trips must be >= 1, got {args.max_trips!r}.")
    if getattr(args, "port", None) is not None and (args.port < 1 or args.port > 65535):
        raise ValueError(f"--port must be in [1, 65535], got {args.port!r}.")
    if hasattr(args, "formats"):
        _parse_formats(args.formats)
    _warn_ignored_vehicle_flags(args)


_DWELL_UNIT_MIN: dict[str, float] = {
    **dict.fromkeys(("h", "hr", "hrs", "hour", "hours"), 60.0),
    **dict.fromkeys(("m", "min", "mins", "minute", "minutes"), 1.0),
    **dict.fromkeys(("s", "sec", "secs", "second", "seconds"), 1.0 / 60.0),
}
_DWELL_PART_RE = re.compile(r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*([a-z]+)\s*")


def _parse_dwell_minutes(raw: str) -> float:
    """Minutes from a dwell such as '25', '25m', '30 mins', '1.5h', '2hrs', '90s' or '1h30m'."""
    s = raw.strip().lower()
    if not s:
        raise ValueError("Empty stop dwell value.")
    invalid = ValueError(
        f"Invalid stop dwell {raw!r}: expected a duration such as '25m', '30 mins', '1.5h', '1h30m', '90s' or '0m'."
    )
    try:
        val = float(s)  # a bare number is minutes
    except ValueError:
        val, pos, parts = 0.0, 0, 0
        while pos < len(s):
            m = _DWELL_PART_RE.match(s, pos)
            if m is None or m.group(2) not in _DWELL_UNIT_MIN:
                raise invalid from None
            val += float(m.group(1)) * _DWELL_UNIT_MIN[m.group(2)]
            pos, parts = m.end(), parts + 1
        if parts == 0:
            raise invalid from None
    if not math.isfinite(val):
        raise ValueError(f"Stop dwell must be finite, got {raw!r}.")
    if val < 0.0:
        raise ValueError(f"Stop dwell must be >= 0 minutes, got {raw!r}.")
    return val


_STOP_MODE_ALIASES: dict[str, StopMode] = {
    "auto": "auto",
    "via": "pass_through",
    "pass": "pass_through",
    "pass_through": "pass_through",
    "passthrough": "pass_through",
    "park": "park",
    "errand": "park",
    "charge": "charge",
    "ev": "charge",
    "refuel": "refuel",
    "fuel": "refuel",
    "gas": "refuel",
    "both": "charge_and_refuel",
    "charge_and_refuel": "charge_and_refuel",
    "hotel": "hotel",
    "overnight": "hotel",
}


def parse_stop_spec(spec: str, region: RegionSpec, role: str = "stop") -> WaypointStop:
    """Parse 'location[:dwell[:mode]]' into a WaypointStop.

    Examples:
    - 'birmingham_errands' -> auto mode, default dwell
    - 'birmingham_errands:5m' -> 5 min dwell, auto/park mode
    - '42.54,-83.21:0m' -> seamless pass-through (via) waypoint
    - 'denver_downtown:600m:hotel' or 'omaha:9h:hotel' -> overnight hotel stop
    - 'frisco_charge:25m:charge' -> 25 min charging stop
    """
    parts = [p.strip() for p in spec.split(":")]
    if len(parts) > 3:
        raise ValueError(f"Invalid stop spec {spec!r}: expected 'location[:dwell[:mode]]'.")
    pt = parse_location(parts[0], region, role)
    dwell_min: float | None = None
    mode: StopMode = "auto"
    explicit_mode = False

    if len(parts) >= 2 and parts[1]:
        # Allow either ':5m' or ':hotel' when dwell is omitted
        if parts[1].lower() in _STOP_MODE_ALIASES:
            mode = _STOP_MODE_ALIASES[parts[1].lower()]
            explicit_mode = True
        elif not any(ch.isdigit() for ch in parts[1]) and parts[1].lower() not in ("inf", "+inf", "-inf", "nan"):
            # A word with no number in it was meant as a mode, not a dwell
            raise ValueError(
                f"Unknown stop mode {parts[1]!r} in {spec!r}. Valid: {sorted(set(_STOP_MODE_ALIASES.values()))} "
                "(or give a dwell such as '25m')."
            )
        else:
            dwell_min = _parse_dwell_minutes(parts[1])
    if len(parts) >= 3 and parts[2]:
        m_key = parts[2].lower()
        if m_key not in _STOP_MODE_ALIASES:
            raise ValueError(f"Unknown stop mode {parts[2]!r} in {spec!r}. Valid: {sorted(set(_STOP_MODE_ALIASES.values()))}")
        mode = _STOP_MODE_ALIASES[m_key]
        explicit_mode = True

    if dwell_min is not None and dwell_min == 0.0:
        if explicit_mode and mode != "pass_through":
            raise ValueError(
                f"Zero dwell (0m) is incompatible with stop mode {mode!r} in {spec!r}; "
                "use a positive dwell or mode 'via'/'pass_through'."
            )
        mode = "pass_through"
        dwell_min = 0.0
    elif mode == "pass_through":
        if dwell_min is not None and dwell_min > 0.0:
            raise ValueError(
                f"Positive dwell ({dwell_min:g}m) is incompatible with pass_through/via mode in {spec!r}."
            )
        dwell_min = 0.0

    return WaypointStop(point=pt, dwell_min=dwell_min, mode=mode)


def parse_stops_list(raw_stops: str, region: RegionSpec) -> list[WaypointStop]:
    """Parse a ';', '|', or ','-delimited string of stop specs (preserving 'lat,lon' pairs)."""
    raw = raw_stops.strip()
    if not raw:
        return []
    if ";" in raw:
        tokens = [t.strip() for t in raw.split(";") if t.strip()]
    elif "|" in raw:
        tokens = [t.strip() for t in raw.split("|") if t.strip()]
    else:
        # Comma-split while re-joining numeric 'lat,lon' pairs
        pieces = [t.strip() for t in raw.split(",") if t.strip()]
        tokens = []
        i = 0
        while i < len(pieces):
            tok = pieces[i]
            try:
                float(tok)
                if i + 1 < len(pieces):
                    tokens.append(f"{tok},{pieces[i + 1]}")
                    i += 2
                    continue
            except ValueError:
                pass
            tokens.append(tok)
            i += 1
    return [parse_stop_spec(tok, region, role=f"stop{idx + 1}") for idx, tok in enumerate(tokens)]


def load_route_file(path: str | Path, default_region: str) -> tuple[RegionSpec, GeoPoint, list[WaypointStop], GeoPoint]:
    """Load a multi-stop itinerary JSON file."""
    try:
        data = json.loads(Path(path).read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"Route file {path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Route file {path} must hold a JSON object with 'origin' and 'destination'.")
    missing = [key for key in ("origin", "destination") if data.get(key) in (None, "")]
    if missing:
        raise ValueError(f"Route file {path} is missing required field(s): {', '.join(missing)}.")
    region = get_region(str(data.get("region", default_region)))
    orig = _route_file_location(data["origin"], region, "from", path, "origin")
    dest = _route_file_location(data["destination"], region, "to", path, "destination")
    stops: list[WaypointStop] = []
    for idx, item in enumerate(data.get("stops") or []):
        if isinstance(item, str):
            stops.append(parse_stop_spec(item, region, role=f"stop{idx + 1}"))
        elif isinstance(item, dict):
            if "location" not in item:
                raise ValueError(f"Stop #{idx + 1} in route file {path} is missing required 'location' field.")
            pt = _route_file_location(item["location"], region, f"stop{idx + 1}", path, f"location of stop #{idx + 1}")
            explicit_mode = "mode" in item and item.get("mode") is not None
            if explicit_mode:
                mode_raw = str(item["mode"]).strip().lower()
                if mode_raw not in _STOP_MODE_ALIASES:
                    raise ValueError(
                        f"Unknown stop mode {item['mode']!r} in route file {path} (stop #{idx + 1}). "
                        f"Valid: {sorted(set(_STOP_MODE_ALIASES.values()))}"
                    )
                mode: StopMode = _STOP_MODE_ALIASES[mode_raw]
            else:
                mode = "auto"

            dwell: float | None = None
            if item.get("dwell_min") is not None:
                dwell = float(item["dwell_min"])
                if not math.isfinite(dwell) or dwell < 0.0:
                    raise ValueError(
                        f"Invalid dwell_min {item['dwell_min']!r} in route file {path} (stop #{idx + 1}): must be finite and >= 0."
                    )

            if dwell is not None and dwell == 0.0:
                if explicit_mode and mode != "pass_through":
                    raise ValueError(
                        f"Zero dwell_min is incompatible with stop mode {mode!r} in route file {path} (stop #{idx + 1})."
                    )
                mode, dwell = "pass_through", 0.0
            elif mode == "pass_through":
                if dwell is not None and dwell > 0.0:
                    raise ValueError(
                        f"Positive dwell_min ({dwell:g}) is incompatible with pass_through mode in route file {path} (stop #{idx + 1})."
                    )
                dwell = 0.0

            chg: float | None = None
            if item.get("charger_kw") is not None:
                chg = float(item["charger_kw"])
                if not math.isfinite(chg) or chg < 0.0:
                    raise ValueError(
                        f"Invalid charger_kw {item['charger_kw']!r} in route file {path} (stop #{idx + 1}): must be finite and >= 0."
                    )
            stops.append(WaypointStop(point=pt, dwell_min=dwell, mode=mode, charger_kw=chg))
        else:
            raise ValueError(f"Stop #{idx + 1} in route file {path} must be a string or object.")
    return region, orig, stops, dest


def _anchor_key(anchor_id: str) -> str:
    return re.sub(r"[\s\-]+", "_", anchor_id.strip().lower())


def _route_file_location(value: object, region: RegionSpec, role: str, path: str | Path, what: str) -> GeoPoint:
    """A route-file location: an anchor ID or 'lat,lon' string, a [lat, lon] pair, or a {"lat", "lon"} object."""
    if isinstance(value, str):
        return parse_location(value, region, role)
    if isinstance(value, (list, tuple)) and len(value) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
        return parse_location(f"{value[0]!r},{value[1]!r}", region, role)
    if isinstance(value, dict):
        lat = value.get("lat", value.get("latitude"))
        lon = value.get("lon", value.get("lng", value.get("longitude")))
        if isinstance(lat, (int, float)) and isinstance(lon, (int, float)) and not isinstance(lat, bool) and not isinstance(lon, bool):
            pt = parse_location(f"{lat!r},{lon!r}", region, role)
            updates = {k: str(value[k]) for k in ("id", "name") if value.get(k)}
            return pt.model_copy(update=updates) if updates else pt
    raise ValueError(
        f"Invalid {what} {value!r} in route file {path}: expected an anchor ID, a 'lat,lon' string, "
        'a [lat, lon] pair or a {"lat": ..., "lon": ...} object.'
    )


def parse_location(spec: str, region: RegionSpec, role: str) -> GeoPoint:
    """Resolve an anchor ID or 'lat,lon' coordinate string into a GeoPoint.

    Anchor IDs match regardless of case, surrounding spaces, or spaces/hyphens in place of underscores.
    """
    spec = spec.strip()
    if spec in region.anchors:
        return region.anchors[spec]
    wanted = _anchor_key(spec)
    for anchor_id, anchor in region.anchors.items():
        if _anchor_key(anchor_id) == wanted:
            return anchor
    parts = [s.strip() for s in spec.split(",")]
    if len(parts) == 2:
        try:
            lat, lon = float(parts[0]), float(parts[1])
        except ValueError:
            lat = lon = None
        if lat is not None and lon is not None:
            if not (math.isfinite(lat) and math.isfinite(lon)):
                raise ValueError(
                    f"Invalid --{role} coordinates {spec!r}: latitude and longitude must be finite numbers."
                )
            if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                raise ValueError(
                    f"Out-of-range --{role} coordinates {spec!r}: latitude must be in [-90, 90] and longitude in [-180, 180]."
                )
            return GeoPoint(
                id=f"{role}_{lat:.4f}_{lon:.4f}",
                name=f"{lat:.5f}, {lon:.5f}",
                lat=lat,
                lon=lon,
            )
    available = ", ".join(sorted(region.anchors))
    raise ValueError(
        f"Could not parse --{role} {spec!r}. Pass 'lat,lon' (e.g. 42.5048,-83.1642) or an anchor ID: {available}"
    )


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="drivecycle-gen",
        description="Map-based synthetic drive cycle and multi-day commute generator.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list-regions", help="List built-in map regions and anchors.")
    sub.add_parser("list-personas", help="List built-in multi-day driver personas.")
    sub.add_parser("list-vehicles", help="List MY2026 EPA road-load vehicle segments.")

    fm = sub.add_parser("fetch-map", help="Download and cache an OpenStreetMap region graph.")
    fm.add_argument("--region", default="metro_detroit_north", help="Region name.")
    fm.add_argument("--cache-dir", default="cache", help="Local cache directory.")
    fm.add_argument("--force", action="store_true", help="Re-download even if cached.")

    tr = sub.add_parser("trip", help="Generate a point-to-point or multi-stop drive cycle for a specific date and time.")
    tr.add_argument("--from", dest="origin", default=None, help="Start anchor ID or 'lat,lon' (required unless --route-file is set).")
    tr.add_argument("--to", dest="destination", default=None, help="End anchor ID or 'lat,lon' (required unless --route-file is set).")
    tr.add_argument("--stops", default="", help="Optional intermediate stops 'loc[:dwell[:mode]]' (e.g. 'birmingham_errands:5m,42.56,-83.18:0m'). Use 0m for pass-through via-points.")
    tr.add_argument("--route-file", default=None, help="Optional JSON itinerary file specifying region, origin, stops, and destination.")
    tr.add_argument("--router", default="auto", choices=["auto", "osmnx", "osrm"], help="Routing engine ('auto' switches to cached OSRM for cross-country or out-of-region coords).")
    tr.add_argument("--datetime", dest="start_dt", default="2026-04-06T07:45", help="Departure ISO datetime (YYYY-MM-DDTHH:MM).")
    tr.add_argument("--region", default="metro_detroit_north", help="Region name.")
    tr.add_argument("--style", default="moderate", choices=STYLE_CHOICES, help="Driver style, or 'sample' (also 'mixed') for one drawn from the 25/55/20%% calm/moderate/aggressive mix.")
    _add_speed_args(tr)
    tr.add_argument("--traffic", default=None, choices=sorted(TRAFFIC_PROFILES), help="Traffic override (default: auto from time of day).")
    tr.add_argument("--weather", default="climatology", choices=WEATHER_CHOICES, help="Ambient temperature source.")
    tr.add_argument("--condition", default="dry", choices=CONDITION_CHOICES, help="Road-surface weather/friction condition (dry, rain, heavy_rain, snow, ice, auto).")
    tr.add_argument("--dt", type=float, default=0.05, help="Output sample step in seconds (default 0.05).")
    tr.add_argument("--grade-unit", default="percent", choices=["percent", "fraction"], help="Grade unit in exported files.")
    tr.add_argument("--seed", type=int, default=83, help="Deterministic RNG seed.")
    tr.add_argument("--elevation", default="auto", choices=["auto", "analytic", "opentopodata"], help="Elevation source ('auto' uses USGS 3DEP DEM outside Metro Detroit).")
    tr.add_argument("--load-factor", type=float, default=1.0, help="Grade climbing load factor (1.0=unladen, 1.5-2.0=loaded/towing).")
    tr.add_argument("--formats", default="npz,mat", help="Comma-separated export formats (npz,mat,csv).")
    tr.add_argument("--cache-dir", default="cache", help="Local map/elevation/weather cache directory.")
    tr.add_argument("--out", default="outputs/trip", help="Output directory.")
    tr.add_argument("--map", dest="make_map", action="store_true", help="Also generate offline map_view.html.")
    _add_vehicle_args(tr, default_vtype="bev")

    rt = sub.add_parser("road-trip", help="Generate a multi-stop interstate or cross-country road trip with real-world station & overnight hotel stops.")
    rt.add_argument("--from", dest="origin", default=None, help="Start anchor ID or 'lat,lon' (required unless --route-file is set).")
    rt.add_argument("--to", dest="destination", default=None, help="End anchor ID or 'lat,lon' (required unless --route-file is set).")
    rt.add_argument("--stops", default="", help="Optional intermediate stops 'loc[:dwell[:mode]]' (e.g. 'chicago_loop:45m:park;denver_downtown:600m:hotel;39.63,-106.07:0m').")
    rt.add_argument("--route-file", default=None, help="Optional JSON itinerary file specifying region, origin, stops, and destination.")
    rt.add_argument("--router", default="auto", choices=["auto", "osmnx", "osrm"], help="Routing engine ('auto' switches to cached OSRM for us_cross_country or out-of-region coords).")
    rt.add_argument("--stop-min", type=float, default=25.0, help="Default mean dwell duration at intermediate stops without explicit dwell (minutes).")
    rt.add_argument("--no-plug", action="store_true", help="Do not plug in at intermediate stops.")
    rt.add_argument("--refuel-stops", action="store_true", help="Mark intermediate stops as refueling stops.")
    rt.add_argument("--no-auto-stops", action="store_true", help="Disable automatic range-based charging/refueling stop insertion between manual stops.")
    rt.add_argument("--max-drive-hours", type=float, default=None, help="Max daily driving hours before automatic overnight hotel stop (default: 9.5 on us_cross_country; 0 disables).")
    rt.add_argument("--no-hotel-charge", action="store_true", help="Disable overnight Level 2 hotel charging for BEV/PHEV.")
    rt.add_argument("--auto-stops-km", type=float, default=None, help="Automatically discover real-world charging/refueling stations every N km along the corridor.")
    rt.add_argument("--snap-stops", action="store_true", help="Snap intermediate waypoints to nearest real-world charging/refueling station.")
    rt.add_argument("--no-overpass", action="store_true", help="Do not look up real stations along the route: use the small built-in list, and make up a stop where it has none.")
    rt.add_argument("--load-factor", type=float, default=1.0, help="Grade climbing load factor (1.0=unladen, 1.5-2.0=loaded/towing).")
    rt.add_argument("--datetime", dest="start_dt", default="2026-07-11T08:30", help="Departure ISO datetime (YYYY-MM-DDTHH:MM).")
    rt.add_argument("--region", default="great_lakes_corridor", help="Region name (default: great_lakes_corridor).")
    rt.add_argument("--style", default="moderate", choices=STYLE_CHOICES, help="Driver style or 'sample'.")
    _add_speed_args(rt)
    rt.add_argument("--traffic", default=None, choices=["free_flow", "moderate", "rush_hour"], help="Optional traffic regime override (default: time-of-day).")
    rt.add_argument("--weather", default="climatology", choices=WEATHER_CHOICES, help="Ambient temperature source.")
    rt.add_argument("--condition", default="dry", choices=CONDITION_CHOICES, help="Road-surface weather/friction condition.")
    rt.add_argument("--elevation", default="auto", choices=["auto", "analytic", "opentopodata"], help="Elevation source.")
    rt.add_argument("--dt", type=float, default=0.05, help="Output sample step in seconds (default 0.05).")
    rt.add_argument("--grade-unit", default="percent", choices=["percent", "fraction"], help="Grade unit in exported files.")
    rt.add_argument("--seed", type=int, default=83, help="Deterministic RNG seed.")
    rt.add_argument("--formats", default="npz,mat", help="Comma-separated export formats (npz,mat,csv).")
    rt.add_argument("--cache-dir", default="cache", help="Local cache directory.")
    rt.add_argument("--out", default="outputs/road_trip", help="Output directory.")
    rt.add_argument("--map", dest="make_map", action="store_true", help="Also generate offline map_view.html.")
    _add_vehicle_args(rt, default_vtype=None)

    fl = sub.add_parser("fleet", help="Generate a multi-driver synthetic customer fleet (25/55/20%% behavior mix).")
    fl.add_argument("--region", default="metro_detroit_north", help="Region name.")
    fl.add_argument("--drivers", type=int, default=10, help="Number of drivers to generate.")
    fl.add_argument("--days", type=int, default=7, help="Number of days per driver.")
    fl.add_argument("--personas", default="", help="Optional comma-separated persona pool (default: all compatible with region).")
    fl.add_argument("--weather", default=None, choices=WEATHER_CHOICES, help="Ambient temp mode (default: date-driven climatology).")
    fl.add_argument("--condition", default="auto", choices=CONDITION_CHOICES, help="Road-surface weather condition (default: auto).")
    fl.add_argument("--clean", action="store_true", help="Delete driver folders left in --out by an earlier fleet run with more drivers.")
    fl.add_argument("--towing-share", type=float, default=0.0, help="Fraction of fleet drivers towing trailers (0.0-1.0).")
    _add_speed_args(fl, fleet=True)
    fl.add_argument("--elevation", default="auto", choices=["auto", "analytic", "opentopodata"], help="Elevation source.")
    fl.add_argument("--dt", type=float, default=0.05, help="Output sample step in seconds.")
    fl.add_argument("--grade-unit", default="percent", choices=["percent", "fraction"], help="Grade unit.")
    fl.add_argument("--seed", type=int, default=83, help="Deterministic RNG seed.")
    fl.add_argument("--workers", type=int, default=None, help="CPU worker processes (default: auto multi-core).")
    fl.add_argument("--start-date", default="2026-04-06", help="Start date YYYY-MM-DD.")
    fl.add_argument("--formats", default="npz", help="Comma-separated export formats (npz,mat,csv; default: npz).")
    fl.add_argument("--cache-dir", default="cache", help="Local cache directory.")
    fl.add_argument("--out", default="outputs/fleet", help="Output directory.")
    _add_vehicle_args(fl, default_vtype=None)

    gen = sub.add_parser("generate", help="Generate a multi-day commute/road-trip schedule.")
    gen.add_argument("--region", default="metro_detroit_north", help="Region name.")
    gen.add_argument("--persona", default="nightly_commuter", help="Persona name.")
    gen.add_argument("--days", type=int, default=7, help="Number of days to generate.")
    gen.add_argument("--weather", default=None, choices=WEATHER_CHOICES, help="Ambient temp mode (default: date-driven climatology).")
    gen.add_argument("--condition", default="dry", choices=CONDITION_CHOICES, help="Road-surface weather/friction condition.")
    gen.add_argument("--season", default=None, choices=sorted(SEASON_PRESETS), help="Optional fixed season preset override.")
    gen.add_argument("--style", default=None, choices=STYLE_CHOICES, help="Override style or 'sample' from 25/55/20%% fleet mix.")
    _add_disruptions_arg(gen)
    gen.add_argument("--dt", type=float, default=0.05, help="Output sample step in seconds (default 0.05 = 50 ms).")
    gen.add_argument("--grade-unit", default="percent", choices=["percent", "fraction"], help="Grade unit in exported files.")
    gen.add_argument("--seed", type=int, default=83, help="Deterministic RNG seed.")
    gen.add_argument("--start-date", default="2026-04-06", help="Start date YYYY-MM-DD (default Monday 2026-04-06).")
    gen.add_argument("--elevation", default="auto", choices=["auto", "analytic", "opentopodata"], help="Elevation source (default: auto).")
    gen.add_argument("--formats", default="npz,mat", help="Comma-separated export formats (npz,mat,csv).")
    gen.add_argument("--cache-dir", default="cache", help="Local map/elevation cache directory.")
    gen.add_argument("--out", default="outputs/schedule", help="Output directory.")
    _add_vehicle_args(gen, default_vtype=None)

    ins = sub.add_parser("inspect", help="Print summary of an exported schedule.json, fleet_manifest.json, or output directory.")
    ins.add_argument("manifest", help="Path to schedule.json, fleet_manifest.json, or output directory.")

    mv = sub.add_parser("map-view", help="Generate an offline interactive traffic map HTML viewer.")
    mv.add_argument("schedule_dir", help="Path to generated schedule, trip, or fleet output directory.")
    mv.add_argument("--cache-dir", default="cache", help="Local map cache directory.")
    mv.add_argument("--out", default=None, help="Output HTML path (defaults to <schedule_dir>/map_view.html).")
    mv.add_argument("--max-trips", type=int, default=None, help="Optional cap on number of trips embedded.")
    mv.add_argument(
        "--download-streets",
        action="store_true",
        help="Download the region's streets from OpenStreetMap for the background when they are not in the cache.",
    )

    ui = sub.add_parser("ui", help="Launch the local interactive DriveCycle Studio web UI.")
    ui.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    ui.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    ui.add_argument("--cache-dir", default="cache", help="Local cache directory.")
    ui.add_argument("--no-browser", action="store_true", help="Do not open a browser window automatically.")
    ui.add_argument(
        "--app",
        action="store_true",
        help="Run like a desktop app (used by the launcher scripts): stop when the browser window is closed, open the "
        "Studio that is already running instead of a second one, and use the next port when this one is taken.",
    )
    return p


def _dispatch(args: argparse.Namespace) -> int:
    _validate_common_args(args)

    if args.cmd == "list-regions":
        for name, reg in REGIONS.items():
            print(f"{name}: {reg.display_name}")
            print(f"  bbox: S={reg.south}, N={reg.north}, W={reg.west}, E={reg.east}")
            print(f"  anchors ({len(reg.anchors)}): {', '.join(sorted(reg.anchors))}")
        return 0

    if args.cmd == "list-personas":
        for name, per in PERSONAS.items():
            print(f"{name}: {per.description}")
            print(
                f"  home={per.home_id} (plug={per.home_plug_prob:.0%}), "
                f"work={per.work_id} (plug={per.work_plug_prob:.0%}), style={per.driving_style}"
            )
        return 0

    if args.cmd == "list-vehicles":
        print("MY2026 U.S. EPA Certified Road-Load Vehicle Segments:")
        for seg_id, st in EPA_VEHICLE_SEGMENTS.items():
            print(
                f"  {seg_id:<17s} | {st.display_name:<17s} | n={st.sample_count:3d} | "
                f"ETW={st.etw_lbs_median:5.0f} lb | A={st.a_lbf_median:5.2f} lbf | "
                f"B={st.b_lbf_per_mph_median:6.4f} | C={st.c_lbf_per_mph2_median:7.5f} | "
                f"EV~{st.default_bev_range_mi:.0f} mi / Fuel~{st.default_fuel_range_mi:.0f} mi"
            )
        return 0

    if args.cmd == "fetch-map":
        region = get_region(args.region)
        provider = OSMnxRouteProvider(cache_dir=args.cache_dir)
        G = provider.ensure_graph(region, force_download=args.force)
        print(f"Cached {region.name} -> {provider.graph_path(region)} ({len(G.nodes):,} nodes, {len(G.edges):,} edges)")
        return 0

    if args.cmd == "trip":
        if args.route_file:
            region, orig_pt, parsed_stops, dest_pt = load_route_file(args.route_file, args.region)
        else:
            if not args.origin or not args.destination:
                raise ValueError("trip requires --from and --to (or --route-file)")
            region = get_region(args.region)
            orig_pt = parse_location(args.origin, region, "from")
            dest_pt = parse_location(args.destination, region, "to")
            parsed_stops = parse_stops_list(args.stops, region)

        _validate_origin_destination(orig_pt, dest_pt, parsed_stops)
        all_geo_pts = [orig_pt, *(s.point for s in parsed_stops), dest_pt]
        depart_dt = _parse_iso_datetime(args.start_dt, "--datetime")
        formats = _parse_formats(args.formats)
        rng = np.random.default_rng(args.seed)
        vspec = _vehicle_from_args(args, always_build=True)
        provider = _build_route_provider(
            cache_dir=args.cache_dir,
            elevation=args.elevation,
            region_name=region.name,
            router=args.router,
            waypoints=all_geo_pts,
        )

        # If any intermediate stop has dwell > 0 (or non-pass_through mode), run multi-stop trip scheduler
        has_dwell_stops = any(
            s.mode != "pass_through" and (s.dwell_min is None or s.dwell_min > 0.0)
            for s in parsed_stops
        )
        if has_dwell_stops:
            # Default unspecified stop modes on single errands trips to 'park' (5 min if dwell omitted)
            trip_stops = [
                s.model_copy(
                    update={
                        "mode": ("park" if s.mode == "auto" else s.mode),
                        "dwell_min": (5.0 if (s.dwell_min is None and s.mode in ("auto", "park")) else s.dwell_min),
                    }
                )
                for s in parsed_stops
            ]
            generated = generate_road_trip(
                waypoints=[orig_pt, *trip_stops, dest_pt],
                region=region,
                route_provider=provider,
                start_time=depart_dt,
                style=args.style,
                cruise_over_mph=args.cruise_over_mph,
                passing_boost_mph=args.passing_boost_mph,
                disruptions=args.disruptions,
                traffic=args.traffic,
                weather=args.weather,
                weather_condition=args.condition,
                stop_dwell_min=5.0,
                plug_at_stops=False,
                refuel_at_stops=False,
                grade_load_factor=args.load_factor,
                vehicle=vspec,
                auto_vehicle_stops=False,
                max_daily_drive_hours=0.0,
                use_overpass=False,
                dt_s=args.dt,
                grade_unit=args.grade_unit,
                seed=args.seed,
                cache_dir=args.cache_dir,
            )
            manifest_path = export_schedule(
                generated,
                args.out,
                formats=formats,
                export_stitched=not args.no_stitched,
                soak_dt_s=args.soak_dt,
            )
            trips = [e for e in generated.manifest.events if isinstance(e, TripEventRecord)]
            soaks = [e for e in generated.manifest.events if isinstance(e, SoakEventRecord)]
            print(
                f"Generated multi-stop trip ({' -> '.join(generated.manifest.ground_truth['waypoints'])}) via {provider.provider_name} | "
                f"{len(trips)} legs ({sum(t.distance_km for t in trips):.1f} km) + {len(soaks)} stops"
            )
            _print_delays(generated.manifest.events)
            _warn_stopped_on_empty(generated.manifest.events)
            _warn_weather_fallback(generated.manifest.ground_truth)
            print(f"Manifest written to {manifest_path}")
            if args.make_map:
                map_prov = provider if isinstance(provider, OSMnxRouteProvider) else None
                map_path = write_map_viewer(args.out, Path(args.out) / "map_view.html", cache_dir=args.cache_dir, provider=map_prov)
                print(f"Map viewer written to {map_path}")
            return 0

        style_obj = sample_driver_style(rng) if args.style in SAMPLED_STYLE_NAMES else get_driving_style(args.style)
        style_obj = with_speed_settings(style_obj, args.cruise_over_mph, args.passing_boost_mph)
        temp_model = get_corridor_temperature_model(
            [(p.lat, p.lon) for p in all_geo_pts],
            mode=args.weather,
            reference_elevation_m=region.reference_elevation_m,
            seed=args.seed,
            cache_dir=args.cache_dir,
        )
        temp_model.prefetch_window(depart_dt, depart_dt + timedelta(hours=12), lat=orig_pt.lat, lon=orig_pt.lon)
        route = provider.route_through(all_geo_pts, region, rng=rng)
        trip_id = f"trip_{depart_dt.strftime('%Y%m%d_%H%M')}"
        cycle = synthesize_drive_cycle(
            route=route,
            trip_id=trip_id,
            start_time=depart_dt,
            style=style_obj,
            traffic=args.traffic,
            temp_model=temp_model,
            dt_out_s=args.dt,
            rng=rng,
            bottlenecks=region.bottlenecks,
            grade_load_factor=args.load_factor,
            weather_condition=args.condition,
            vehicle=vspec,
            disruptions=args.disruptions,
        )
        violations = cycle.validate()
        if violations:
            raise RuntimeError(f"Generated trip failed validation: {violations}")

        metrics = cycle.summary_metrics()
        traffic_label = str(cycle.metadata["traffic_profile"])
        trip_rec = TripEventRecord(
            event_index=0,
            day_index=0,
            trip_id=trip_id,
            start_time=depart_dt,
            end_time=depart_dt + timedelta(seconds=cycle.duration_s),
            duration_s=round(cycle.duration_s, 2),
            distance_km=metrics["distance_km"],
            summary_metrics=metrics,
            ground_truth={
                "origin_id": orig_pt.id,
                "destination_id": dest_pt.id,
                "purpose": "point_to_point",
                "driving_style": style_obj.name,
                "driving_tier": style_obj.tier,
                "aggressiveness_z": style_obj.aggressiveness_z,
                "traffic_profile": traffic_label,
                "congestion_mean": cycle.metadata["congestion_mean"],
                "congestion_max": cycle.metadata["congestion_max"],
                "disruptions": cycle.metadata["disruptions"],
                "idm_active_share": cycle.metadata["idm_active_share"],
                "weather_condition": cycle.metadata["weather_condition"],
                "road_friction_mu": cycle.metadata["road_friction_mu"],
                "cold_soak_active": cycle.metadata["cold_soak_active"],
                **_depletion_ground_truth(cycle),
            },
        )
        manifest = ScheduleManifest(
            region=region.name,
            seed=args.seed,
            days=1,
            start_time=depart_dt,
            dt_s=args.dt,
            grade_unit=args.grade_unit,
            events=[trip_rec],
            ground_truth={
                "mode": "point_to_point",
                "weather": temp_model.effective_source,
                "weather_requested": args.weather,
                "weather_fallback_used": bool(temp_model.used_fallback),
                "driving_style": style_obj.name,
            },
        )
        generated = GeneratedSchedule(manifest=manifest, cycles={trip_id: cycle})
        manifest_path = export_schedule(
            generated,
            args.out,
            formats=formats,
            export_stitched=not args.no_stitched,
            soak_dt_s=args.soak_dt,
        )
        range_str = (
            f" | end_range={cycle.metadata.get('end_range_mi', 0.0):.0f} mi"
            if vspec
            else ""
        )
        print(
            f"Generated {trip_id} ({orig_pt.id} -> {dest_pt.id}) | style={style_obj.name} | "
            f"veh={vspec.segment}/{vspec.vehicle_type} | "
            f"cond={cycle.metadata['weather_condition']} (mu={cycle.metadata['road_friction_mu']:.2f}) | "
            f"traffic={traffic_label} (cong {cycle.metadata['congestion_mean']:.2f}/max {cycle.metadata['congestion_max']:.2f}, "
            f"IDM {cycle.metadata['idm_active_share']:.0%}) | {metrics['distance_km']:.1f} km | "
            f"{metrics['duration_s']/60:.1f} min | avg {metrics['mean_speed_kph']:.1f} kph | "
            f"max {metrics['max_speed_kph']:.1f} kph | stops {int(metrics['stop_count'])} | "
            f"T={metrics['amb_temp_mean_c']:.1f} C{range_str}"
        )
        _print_delays(generated.manifest.events)
        _warn_stopped_on_empty(generated.manifest.events)
        _warn_weather_fallback(generated.manifest.ground_truth)
        print(f"Manifest written to {manifest_path}")
        if args.make_map:
            map_prov = provider if isinstance(provider, OSMnxRouteProvider) else None
            map_path = write_map_viewer(args.out, Path(args.out) / "map_view.html", cache_dir=args.cache_dir, provider=map_prov)
            print(f"Map viewer written to {map_path}")
        return 0

    if args.cmd == "fleet":
        region = get_region(args.region)
        provider = _build_route_provider(
            cache_dir=args.cache_dir,
            elevation=args.elevation,
            region_name=region.name,
        )
        persona_list = [p.strip() for p in args.personas.split(",") if p.strip()] or None
        start_dt = _whole_day_start(_parse_iso_datetime(args.start_date, "--start-date"))
        formats = _parse_formats(args.formats)
        vspec = _vehicle_from_args(args, always_build=False)
        out_root = Path(args.out)
        # Checked before the fleet is generated so a long run is not thrown away at the export step
        _check_fleet_out_dir(out_root, [f"driver_{idx:03d}" for idx in range(1, args.drivers + 1)], clean=args.clean)
        fleet: GeneratedFleet = generate_fleet(
            region=region,
            route_provider=provider,
            n_drivers=args.drivers,
            days=args.days,
            personas=persona_list,
            start_date=start_dt,
            weather=args.weather,
            weather_condition=args.condition,
            towing_share=args.towing_share,
            max_cruise_over_mph=args.cruise_over_mph,
            max_passing_boost_mph=args.passing_boost_mph,
            disruptions=args.disruptions,
            vehicle=vspec,
            dt_s=args.dt,
            grade_unit=args.grade_unit,
            seed=args.seed,
            cache_dir=args.cache_dir,
            workers=args.workers,
        )
        out_root.mkdir(parents=True, exist_ok=True)
        for did, sched in fleet.schedules.items():
            export_schedule(
                sched,
                out_root / did,
                formats=formats,
                export_stitched=not args.no_stitched,
                soak_dt_s=args.soak_dt,
            )
        fm_path = out_root / "fleet_manifest.json"
        fm_path.write_text(json.dumps(fleet.fleet_manifest, indent=2))
        tc = fleet.fleet_manifest["tier_counts"]
        sm = fleet.fleet_manifest["summary"]
        print(
            f"Generated {args.drivers}-driver fleet ({args.days}d, {region.name}) | "
            f"tiers calm={tc['calm']} mod={tc['moderate']} aggr={tc['aggressive']} | "
            f"{sm['total_trips']} trips ({sm['total_distance_km']:.1f} km) | "
            f"charge stops={sm['total_charge_stops']} refuel stops={sm['total_refuel_stops']}"
        )
        for did, sched in fleet.schedules.items():
            _warn_stopped_on_empty(sched.manifest.events, label=f"{did} ")
        _warn_weather_fallback(fleet.fleet_manifest.get("ground_truth") or fleet.fleet_manifest)
        print(f"Fleet manifest written to {fm_path}")
        return 0

    if args.cmd == "road-trip":
        if args.route_file:
            region, orig_pt, parsed_stops, dest_pt = load_route_file(args.route_file, args.region)
        else:
            if not args.origin or not args.destination:
                raise ValueError("road-trip requires --from and --to (or --route-file)")
            region = get_region(args.region)
            orig_pt = parse_location(args.origin, region, "from")
            dest_pt = parse_location(args.destination, region, "to")
            parsed_stops = parse_stops_list(args.stops, region)

        _validate_origin_destination(orig_pt, dest_pt, parsed_stops)
        waypoints: list[GeoPoint | WaypointStop] = [orig_pt, *parsed_stops, dest_pt]
        geo_pts = [orig_pt, *(s.point for s in parsed_stops), dest_pt]

        provider = _build_route_provider(
            cache_dir=args.cache_dir,
            elevation=args.elevation,
            region_name=region.name,
            router=args.router,
            waypoints=geo_pts,
        )
        depart_dt = _parse_iso_datetime(args.start_dt, "--datetime")
        formats = _parse_formats(args.formats)
        vspec = _vehicle_from_args(args, always_build=False)
        generated = generate_road_trip(
            waypoints=waypoints,
            region=region,
            route_provider=provider,
            start_time=depart_dt,
            style=args.style,
            cruise_over_mph=args.cruise_over_mph,
            passing_boost_mph=args.passing_boost_mph,
            disruptions=args.disruptions,
            traffic=args.traffic,
            weather=args.weather,
            weather_condition=args.condition,
            stop_dwell_min=args.stop_min,
            plug_at_stops=not args.no_plug,
            refuel_at_stops=args.refuel_stops,
            grade_load_factor=args.load_factor,
            vehicle=vspec,
            auto_vehicle_stops=(False if args.no_auto_stops else None),
            auto_stop_interval_km=args.auto_stops_km,
            max_daily_drive_hours=args.max_drive_hours,
            hotel_charge=not args.no_hotel_charge,
            snap_stops=args.snap_stops,
            use_overpass=not args.no_overpass,
            dt_s=args.dt,
            grade_unit=args.grade_unit,
            seed=args.seed,
            cache_dir=args.cache_dir,
        )
        manifest_path = export_schedule(
            generated,
            args.out,
            formats=formats,
            export_stitched=not args.no_stitched,
            soak_dt_s=args.soak_dt,
        )

        trips = [e for e in generated.manifest.events if isinstance(e, TripEventRecord)]
        soaks = [e for e in generated.manifest.events if isinstance(e, SoakEventRecord)]
        total_km = sum(t.distance_km for t in trips)
        total_drive_min = sum(t.duration_s for t in trips) / 60.0
        total_soak_min = sum(s.duration_s for s in soaks) / 60.0
        print(
            f"Generated road trip ({' -> '.join(generated.manifest.ground_truth['waypoints'])}) via {provider.provider_name} | "
            f"{len(trips)} legs ({total_km:.1f} km, {total_drive_min:.1f} min drive) + "
            f"{len(soaks)} stops ({total_soak_min:.1f} min soak)"
        )
        for t in trips:
            m = t.summary_metrics
            gt = t.ground_truth
            print(
                f"  {t.trip_id} | {gt['origin_id']} -> {gt['destination_id']} | "
                f"{m['distance_km']:.1f} km | {m['duration_s']/60:.1f} min | "
                f"avg {m['mean_speed_kph']:.1f} | max {m['max_speed_kph']:.1f} kph | "
                f"cond={gt['weather_condition']} (mu={gt['road_friction_mu']:.2f}) | "
                f"grade [{m['grade_min_pct']:+.1f}%, {m['grade_max_pct']:+.1f}%] | "
                f"T={m['amb_temp_mean_c']:.1f} C | IDM {gt['idm_active_share']:.0%}"
            )
        for s in soaks:
            sgt = s.ground_truth
            st_label = sgt.get("station_name") or sgt.get("location_name") or sgt.get("location_id")
            print(
                f"  stop | {s.stop_type} | {st_label} | {s.duration_s/60:.1f} min"
                + (f" | {s.charger_kw:.0f} kW" if s.plugged_in else "")
                + (f" charger, {sgt['charge_avg_kw']:.0f} kW average" if sgt.get("charge_avg_kw") else "")
                + (f" | source={sgt['station_source']}" if "station_source" in sgt else "")
            )
        _print_delays(generated.manifest.events)
        _warn_stopped_on_empty(generated.manifest.events)
        _warn_weather_fallback(generated.manifest.ground_truth)
        print(f"Manifest written to {manifest_path}")
        if args.make_map:
            map_prov = provider if isinstance(provider, OSMnxRouteProvider) else None
            map_path = write_map_viewer(args.out, Path(args.out) / "map_view.html", cache_dir=args.cache_dir, provider=map_prov)
            print(f"Map viewer written to {map_path}")
        return 0

    if args.cmd == "generate":
        region = get_region(args.region)
        provider = _build_route_provider(
            cache_dir=args.cache_dir,
            elevation=args.elevation,
            region_name=region.name,
        )
        start_dt = _whole_day_start(_parse_iso_datetime(args.start_date, "--start-date"))
        formats = _parse_formats(args.formats)
        vspec = _vehicle_from_args(args, always_build=False)
        generated = generate_schedule(
            region=region,
            route_provider=provider,
            persona=args.persona,
            days=args.days,
            start_date=start_dt,
            season=args.season,
            weather=args.weather,
            weather_condition=args.condition,
            driving_style_override=args.style,
            disruptions=args.disruptions,
            vehicle=vspec,
            dt_s=args.dt,
            grade_unit=args.grade_unit,
            seed=args.seed,
            cache_dir=args.cache_dir,
        )
        manifest_path = export_schedule(
            generated,
            args.out,
            formats=formats,
            export_stitched=not args.no_stitched,
            soak_dt_s=args.soak_dt,
        )

        trips = [e for e in generated.manifest.events if isinstance(e, TripEventRecord)]
        soaks = [e for e in generated.manifest.events if isinstance(e, SoakEventRecord)]
        plug_soaks = [s for s in soaks if s.plugged_in]
        total_km = sum(t.distance_km for t in trips)
        print(f"Generated {len(trips)} trips ({total_km:.1f} km total) and {len(soaks)} soaks ({len(plug_soaks)} plugged in)")
        _print_delays(generated.manifest.events)
        _warn_stopped_on_empty(generated.manifest.events)
        _warn_weather_fallback(generated.manifest.ground_truth)
        print(f"Manifest written to {manifest_path}")
        return 0

    if args.cmd == "inspect":
        target = Path(args.manifest)
        if target.is_dir():
            if (target / "schedule.json").exists():
                target = target / "schedule.json"
            elif (target / "fleet_manifest.json").exists():
                target = target / "fleet_manifest.json"
            else:
                raise FileNotFoundError(f"No schedule.json or fleet_manifest.json found in {target}")
        data = json.loads(target.read_text())
        if isinstance(data, dict) and "drivers" in data and "events" not in data:
            tc = data.get("tier_counts") or {}
            sm = data.get("summary") or {}
            drivers = data.get("drivers") or []
            print(
                f"Fleet Region: {data.get('region')} | Drivers: {data.get('n_drivers', len(drivers))} | "
                f"Days: {data.get('days')} | Weather: {data.get('weather', 'climatology')}"
            )
            print(
                f"Tiers: calm={tc.get('calm', 0)} mod={tc.get('moderate', 0)} aggr={tc.get('aggressive', 0)} | "
                f"Trips: {sm.get('total_trips', 0)} | Total distance: {float(sm.get('total_distance_km', 0.0)):.1f} km | "
                f"Charge stops: {sm.get('total_charge_stops', 0)} | Refuel stops: {sm.get('total_refuel_stops', 0)}"
            )
            for d in drivers[:10]:
                print(
                    f"  {d['driver_id']} | {d.get('persona', '')} | {d.get('driving_style', '')} | "
                    f"trips={d.get('trips', 0)} | {float(d.get('distance_km', 0.0)):.1f} km | "
                    f"avg {float(d.get('mean_speed_kph', 0.0)):.1f} kph | "
                    f"charge={d.get('charge_stops', 0)} refuel={d.get('refuel_stops', 0)}"
                )
            if len(drivers) > 10:
                print(f"  ... ({len(drivers) - 10} more drivers)")
            return 0
        if not isinstance(data, dict) or "events" not in data:
            raise ValueError(f"Unrecognized manifest format in {target}")
        trips = [e for e in data["events"] if e["event_type"] == "trip"]
        soaks = [e for e in data["events"] if e["event_type"] == "soak"]
        plug_soaks = [s for s in soaks if s["plugged_in"]]
        label = data["ground_truth"].get("persona") or data["ground_truth"].get("mode")
        print(f"Region: {data['region']} | Mode/Persona: {label} | Days: {data['days']} | dt: {data['dt_s']} s")
        print(f"Trips: {len(trips)} | Total distance: {sum(t['distance_km'] for t in trips):.1f} km | Plug events: {len(plug_soaks)}/{len(soaks)}")
        for t in trips[:10]:
            m = t["summary_metrics"]
            gt = t["ground_truth"]
            print(
                f"  {t['trip_id']} | {t['start_time'][:16]} | {gt['origin_id']} -> {gt['destination_id']} | "
                f"{m['distance_km']:.1f} km | {m['duration_s']/60:.1f} min | "
                f"avg {m['mean_speed_kph']:.1f} kph | max {m['max_speed_kph']:.1f} kph | "
                f"stops {int(m['stop_count'])} | T={m['amb_temp_mean_c']:.1f} C"
            )
        if len(trips) > 10:
            print(f"  ... ({len(trips) - 10} more trips)")
        return 0

    if args.cmd == "map-view":
        out_html = Path(args.out) if args.out else (Path(args.schedule_dir) / "map_view.html")
        path = write_map_viewer(
            schedule_dir=args.schedule_dir,
            out_html=out_html,
            cache_dir=args.cache_dir,
            max_trips=args.max_trips,
            allow_download=args.download_streets,
        )
        print(f"Map viewer written to {path}")
        return 0

    if args.cmd == "ui":
        from drivecycle_gen.web import serve_ui

        serve_ui(host=args.host, port=args.port, cache_dir=args.cache_dir, open_browser=not args.no_browser, app=args.app)
        return 0

    return 1


def _show_cli_warning(message, category, filename, lineno, file=None, line=None) -> None:
    """Print library warnings as one plain `warning:` line instead of Python's file/line format."""
    print(f"warning: {message}", file=sys.stderr)


def _is_network_error(exc: BaseException) -> bool:
    """True for a failed network call anywhere in the chain of causes (requests, urllib, sockets)."""
    import requests

    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, (requests.RequestException, ConnectionError, TimeoutError)):
            return True
        if type(cur).__module__.split(".")[0] in ("urllib3", "socket"):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("always", ElevationFallbackWarning)
            warnings.showwarning = _show_cli_warning
            return _dispatch(args)
    except (ValueError, KeyError, FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        # Internal failure (e.g. a generated cycle failed its own validation): report it without a traceback.
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        # A map, routing or elevation service could not be reached and nothing cached could stand in.
        # `requests` raises its own error types (ProxyError, ConnectionError, Timeout): say what happened
        # in one line rather than with a stack trace.
        if not _is_network_error(exc):
            raise
        detail = str(exc).strip().splitlines()[0][:200] if str(exc).strip() else ""
        print(
            f"error: could not reach a map or routing service ({type(exc).__name__}{': ' + detail if detail else ''}). "
            "Check the network connection, or pass the --cache-dir of an earlier run so cached roads and "
            "elevations are used.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()
    raise SystemExit(main())
