"""Build `docs/demo_data.json` from real drivecycle-gen simulations for GitHub Pages.

The Pages site only displays this file, so it must be rebuilt whenever the simulator changes. The file
records a fingerprint of the source it was built from; `scripts/demo_fingerprint.py --check`, the test
suite and the Pages workflow all refuse a file whose fingerprint does not match the current source.

    python scripts/build_demo_data.py [--cache-dir DIR] [--out-dir DIR]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from drivecycle_gen.elevation import MetroDetroitTerrainProvider, OpenTopoDataProvider
from drivecycle_gen.kinematics import synthesize_drive_cycle
from drivecycle_gen.models import ScheduleManifest, TripEventRecord, WaypointStop
from drivecycle_gen.personas import DEFAULT_PLUG_IN_MIX, get_persona
from drivecycle_gen.regions import get_region
from drivecycle_gen.routing import OSMnxRouteProvider, OSRMRouteProvider
from drivecycle_gen.scheduler import GeneratedSchedule, generate_fleet, generate_road_trip
from drivecycle_gen.vehicle import build_vehicle_spec
from drivecycle_gen.weather import get_temperature_model
from drivecycle_gen.web import _config_payload, serialize_fleet_for_ui, serialize_schedule_for_ui

sys.path.insert(0, str(Path(__file__).resolve().parent))
from demo_fingerprint import backend_fingerprint  # noqa: E402


# The sample fleet's drivers: one per Denver-area home, one of each routine. Listed rather than drawn at random,
# so the published fleet always covers the metro area instead of whichever homes the seed happens to pick.
SAMPLE_FLEET_DRIVERS = (
    ("denver_mountain_weekender", "weekend_tripper"),  # Lakewood -> Denver Tech Center
    ("denver_arvada_commuter", "standard_commuter"),  # Arvada -> Downtown Denver
    ("denver_broomfield_commuter", "long_commuter"),  # Broomfield -> Boulder
    ("denver_thornton_commuter", "shift_high_mileage"),  # Thornton -> Downtown Denver
    ("denver_aurora_commuter", "remote_errand"),  # Aurora -> Denver Tech Center
    ("denver_highlands_ranch_commuter", "habit_shift"),  # Highlands Ranch -> Denver Tech Center, then Downtown
)


def sample_fleet_anchors() -> list[dict[str, object]]:
    """Each sample driver's routine, and where they live, work, shop and go at the weekend."""
    mountain_trip = get_persona("denver_mountain_weekender").road_trip_legs
    drivers: list[dict[str, object]] = []
    for persona_name, routine in SAMPLE_FLEET_DRIVERS:
        per = get_persona(persona_name)
        drivers.append(
            {
                "archetype": routine,
                "home_id": per.home_id,
                "work_id": per.work_id,
                "shift_work_id": "denver_downtown" if routine == "habit_shift" else None,
                "errand_ids": per.errand_ids,
                "road_trip_legs": per.road_trip_legs or mountain_trip,
            }
        )
    return drivers


def _run_trip_demo(
    *,
    preset_id: str,
    title: str,
    region_name: str,
    origin_id: str,
    dest_id: str,
    dt_str: str,
    style: str,
    condition: str,
    weather: str,
    traffic: str | None,
    load_factor: float,
    vehicle_segment: str = "midsize_suv",
    vehicle_type: str = "bev",
    cache_dir: str,
) -> dict:
    region = get_region(region_name)
    orig = region.anchors[origin_id]
    dest = region.anchors[dest_id]
    dt = datetime.fromisoformat(dt_str)
    rng = np.random.default_rng(83)
    vspec = build_vehicle_spec(segment=vehicle_segment, vehicle_type=vehicle_type)  # type: ignore[arg-type]
    elev = OpenTopoDataProvider(cache_dir=cache_dir) if region_name != "metro_detroit_north" else MetroDetroitTerrainProvider()
    prov = OSMnxRouteProvider(cache_dir=cache_dir, elevation_provider=elev)
    temp_model = get_temperature_model(
        mode=weather,
        reference_elevation_m=region.reference_elevation_m,
        seed=83,
        lat=0.5 * (orig.lat + dest.lat),
        lon=0.5 * (orig.lon + dest.lon),
        cache_dir=cache_dir,
    )
    route = prov.route(orig, dest, region, rng=rng)
    cyc = synthesize_drive_cycle(
        route=route,
        trip_id=preset_id,
        start_time=dt,
        style=style,
        traffic=traffic,
        temp_model=temp_model,
        dt_out_s=0.2,
        rng=rng,
        bottlenecks=region.bottlenecks,
        grade_load_factor=load_factor,
        weather_condition=condition,
        vehicle=vspec,
    )
    m = cyc.summary_metrics()
    from datetime import timedelta

    rec = TripEventRecord(
        event_index=0,
        day_index=0,
        trip_id=preset_id,
        start_time=dt,
        end_time=dt + timedelta(seconds=cyc.duration_s),
        duration_s=round(cyc.duration_s, 2),
        distance_km=m["distance_km"],
        summary_metrics=m,
        ground_truth={
            "origin_id": orig.id,
            "destination_id": dest.id,
            "driving_style": style,
            "weather_condition": cyc.metadata["weather_condition"],
            "road_friction_mu": cyc.metadata["road_friction_mu"],
            "idm_active_share": cyc.metadata["idm_active_share"],
        },
    )
    manifest = ScheduleManifest(
        region=region.name,
        seed=83,
        days=1,
        start_time=dt,
        dt_s=0.2,
        events=[rec],
        ground_truth={"mode": "trip"},
    )
    cmd = (
        f"drivecycle-gen trip --region {region_name} --from {origin_id} --to {dest_id} "
        f"--datetime {dt_str} --style {style} --segment {vehicle_segment} --vehicle-type {vehicle_type} "
        f"--weather {weather} --condition {condition} --load-factor {load_factor:.1f}"
        + (f" --traffic {traffic}" if traffic else "")
        + " --dt 0.2"
    )
    payload = serialize_schedule_for_ui(GeneratedSchedule(manifest=manifest, cycles={preset_id: cyc}), title=title, cli_command=cmd)
    payload["preset_id"] = preset_id
    payload["params"] = {
        "mode": "trip",
        "region": region_name,
        "origin": origin_id,
        "destination": dest_id,
        "datetime": dt_str,
        "style": style,
        "weather": weather,
        "condition": condition,
        "traffic": traffic or "auto",
        "load_factor": load_factor,
        "vehicle_segment": vehicle_segment,
        "vehicle_type": vehicle_type,
    }
    return payload


def _run_roadtrip_demo(
    *,
    preset_id: str,
    title: str,
    region_name: str,
    origin_id: str,
    dest_id: str,
    stop_ids: list[str],
    dt_str: str,
    style: str,
    condition: str,
    weather: str,
    load_factor: float,
    plug: bool,
    refuel: bool,
    stop_min: float,
    auto_stops_km: float | None,
    snap_stops: bool,
    vehicle_segment: str = "midsize_suv",
    vehicle_type: str = "bev",
    ev_range_mi: float | None = None,
    use_osrm: bool = False,
    dt_s: float = 0.2,
    cache_dir: str,
) -> dict:
    region = get_region(region_name)
    waypoints: list = [region.anchors[origin_id]]
    for s in stop_ids:
        if isinstance(s, dict):
            waypoints.append(
                WaypointStop(
                    point=region.anchors[s["location"]],
                    dwell_min=s.get("dwell_min"),
                    mode=s.get("mode", "auto"),
                )
            )
        else:
            waypoints.append(region.anchors[s])
    waypoints.append(region.anchors[dest_id])
    vspec = build_vehicle_spec(
        segment=vehicle_segment,  # type: ignore[arg-type]
        vehicle_type=vehicle_type,  # type: ignore[arg-type]
        ev_range_mi=ev_range_mi,
    )
    elev = OpenTopoDataProvider(cache_dir=cache_dir) if (region_name != "metro_detroit_north" or use_osrm) else MetroDetroitTerrainProvider()
    prov = (
        OSRMRouteProvider(cache_dir=cache_dir, elevation_provider=elev)
        if (use_osrm or region_name == "us_cross_country")
        else OSMnxRouteProvider(cache_dir=cache_dir, elevation_provider=elev)
    )
    sched = generate_road_trip(
        waypoints=waypoints,
        region=region,
        route_provider=prov,
        start_time=datetime.fromisoformat(dt_str),
        style=style,
        weather=weather,
        weather_condition=condition,
        stop_dwell_min=stop_min,
        plug_at_stops=plug,
        refuel_at_stops=refuel,
        grade_load_factor=load_factor,
        vehicle=vspec,
        auto_stop_interval_km=auto_stops_km,
        snap_stops=snap_stops,
        dt_s=dt_s,
        seed=83,
        cache_dir=cache_dir,
    )
    if not sched.manifest.ground_truth["station_search"]["complete"]:
        raise SystemExit(f"{preset_id}: the station search did not answer, so some stops are made up. Try again later.")
    stop_tokens = [
        (f"{s['location']}:{int(s['dwell_min'])}m:{s.get('mode', 'auto')}" if isinstance(s, dict) else s)
        for s in stop_ids
    ]
    cmd = (
        f"drivecycle-gen road-trip --region {region_name} --from {origin_id} --to {dest_id} "
        + (f"--stops \"{';'.join(stop_tokens)}\" " if stop_tokens else "")
        + (f"--auto-stops-km {auto_stops_km:.0f} " if auto_stops_km else "")
        + ("--snap-stops " if snap_stops and stop_ids else "")
        + f"--segment {vehicle_segment} --vehicle-type {vehicle_type} "
        + (f"--ev-range-mi {ev_range_mi:.0f} " if ev_range_mi else "")
        + f"--stop-min {stop_min:.0f} "
        + ("" if plug else "--no-plug ")
        + ("--refuel-stops " if refuel else "")
        + f"--datetime {dt_str} --style {style} --weather {weather} "
        f"--condition {condition} --load-factor {load_factor:.1f} --dt {dt_s:g}"
    )
    payload = serialize_schedule_for_ui(sched, title=title, cli_command=cmd)
    payload["preset_id"] = preset_id
    payload["params"] = {
        "mode": "road-trip",
        "region": region_name,
        "origin": origin_id,
        "destination": dest_id,
        "stops": stop_ids,
        "datetime": dt_str,
        "style": style,
        "weather": weather,
        "condition": condition,
        "load_factor": load_factor,
        "stop_mode": "both" if (plug and refuel) else ("charge" if plug else ("refuel" if refuel else "park")),
        "stop_min": stop_min,
        "auto_stops_km": auto_stops_km or 0,
        "snap_stops": snap_stops,
        "vehicle_segment": vehicle_segment,
        "vehicle_type": vehicle_type,
        "ev_range_mi": ev_range_mi,
    }
    return payload


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache-dir", default=str(repo_root / "cache"), help="map, route and elevation cache to use")
    parser.add_argument("--out-dir", default=str(repo_root / "docs"), help="directory to write demo_data.json into")
    args = parser.parse_args()
    cache_dir = str(args.cache_dir)
    docs_dir = Path(args.out_dir)
    docs_dir.mkdir(parents=True, exist_ok=True)

    presets = [
        _run_roadtrip_demo(
            preset_id="eisenhower_unladen",
            title="Eisenhower Grade Climb · Unladen (Dry Summer)",
            region_name="colorado_i70_corridor",
            origin_id="silverthorne_base",
            dest_id="silverthorne_base",
            stop_ids=[{"location": "eisenhower_tunnel_east", "dwell_min": 5, "mode": "park"}],
            dt_str="2026-07-11T10:00",
            style="moderate",
            condition="dry",
            weather="climatology",
            load_factor=1.0,
            plug=False,
            refuel=False,
            stop_min=5.0,
            auto_stops_km=None,
            snap_stops=False,
            vehicle_segment="midsize_suv",
            vehicle_type="hybrid",
            cache_dir=cache_dir,
        ),
        _run_roadtrip_demo(
            preset_id="eisenhower_summer_tow",
            title="Eisenhower Grade Climb · Heatwave GCW Tow 1.9x",
            region_name="colorado_i70_corridor",
            origin_id="silverthorne_base",
            dest_id="silverthorne_base",
            stop_ids=[{"location": "eisenhower_tunnel_east", "dwell_min": 5, "mode": "park"}],
            dt_str="2026-07-18T14:30",
            style="moderate",
            condition="dry",
            weather="denver_heatwave",
            load_factor=1.9,
            plug=False,
            refuel=False,
            stop_min=5.0,
            auto_stops_km=None,
            snap_stops=False,
            vehicle_segment="light_duty_truck",
            vehicle_type="ice",
            cache_dir=cache_dir,
        ),
        _run_roadtrip_demo(
            preset_id="eisenhower_snow",
            title="Eisenhower Grade Climb · Winter Snow Storm + Towing 1.6x",
            region_name="colorado_i70_corridor",
            origin_id="silverthorne_base",
            dest_id="silverthorne_base",
            stop_ids=[{"location": "eisenhower_tunnel_east", "dwell_min": 5, "mode": "park"}],
            dt_str="2026-01-24T08:15",
            style="moderate",
            condition="snow",
            weather="denver_winter",
            load_factor=1.6,
            plug=False,
            refuel=False,
            stop_min=5.0,
            auto_stops_km=None,
            snap_stops=False,
            vehicle_segment="light_duty_truck",
            vehicle_type="ice",
            cache_dir=cache_dir,
        ),
        _run_roadtrip_demo(
            preset_id="denver_vail_stations",
            title="Denver → Vail · BEV Mountain Corridor",
            region_name="colorado_i70_corridor",
            origin_id="denver_downtown",
            dest_id="vail_village",
            stop_ids=[],
            dt_str="2026-01-24T07:30",
            style="moderate",
            condition="snow",
            weather="climatology",
            load_factor=1.0,
            plug=True,
            refuel=False,
            stop_min=20.0,
            auto_stops_km=None,
            snap_stops=True,
            vehicle_segment="midsize_suv",
            vehicle_type="bev",
            ev_range_mi=260.0,
            cache_dir=cache_dir,
        ),
        _run_roadtrip_demo(
            preset_id="detroit_chicago_stations",
            title="Detroit → Chicago I-94 · BEV Range-Planned DC Fast",
            region_name="great_lakes_corridor",
            origin_id="downtown_detroit",
            dest_id="chicago_loop",
            stop_ids=[],
            dt_str="2026-07-11T08:30",
            style="moderate",
            condition="rain",
            weather="climatology",
            load_factor=1.0,
            plug=True,
            refuel=False,
            stop_min=22.0,
            auto_stops_km=None,
            snap_stops=True,
            vehicle_segment="midsize_suv",
            vehicle_type="bev",
            ev_range_mi=250.0,
            cache_dir=cache_dir,
        ),
        _run_roadtrip_demo(
            preset_id="detroit_la_cross_country",
            title="Detroit → Denver → LA · Cross-Country Multi-Day BEV (OSRM)",
            region_name="us_cross_country",
            origin_id="downtown_detroit",
            dest_id="los_angeles",
            stop_ids=[{"location": "denver_downtown", "dwell_min": 600, "mode": "hotel"}],
            dt_str="2026-07-11T08:00",
            style="moderate",
            condition="dry",
            weather="climatology",
            load_factor=1.0,
            plug=True,
            refuel=False,
            stop_min=22.0,
            auto_stops_km=None,
            snap_stops=True,
            vehicle_segment="midsize_suv",
            vehicle_type="bev",
            ev_range_mi=290.0,
            use_osrm=True,
            dt_s=0.5,
            cache_dir=cache_dir,
        ),
        _run_trip_demo(
            preset_id="detroit_rush",
            title="Metro Detroit · AM Rush Hour Commute (Rain)",
            region_name="metro_detroit_north",
            origin_id="royal_oak_home",
            dest_id="downtown_detroit",
            dt_str="2026-04-06T08:00",
            style="moderate",
            condition="rain",
            weather="climatology",
            traffic="rush_hour",
            load_factor=1.0,
            vehicle_segment="compact_suv",
            vehicle_type="bev",
            cache_dir=cache_dir,
        ),
    ]

    # Sample 6-driver 7-day Colorado fleet with mixed habits & interactive driver drill-down for GitHub Pages
    co_region = get_region("colorado_i70_corridor")
    co_prov = OSMnxRouteProvider(cache_dir=cache_dir, elevation_provider=OpenTopoDataProvider(cache_dir=cache_dir))
    co_veh = build_vehicle_spec(segment="midsize_suv", vehicle_type="bev", ev_range_mi=280.0)
    co_fleet = generate_fleet(
        region=co_region,
        route_provider=co_prov,
        n_drivers=len(SAMPLE_FLEET_DRIVERS),
        days=7,
        driver_anchors=sample_fleet_anchors(),
        plug_in_mix=DEFAULT_PLUG_IN_MIX,
        towing_share=0.2,
        vehicle=co_veh,
        start_date=datetime(2026, 1, 19),
        weather="climatology",
        weather_condition="auto",
        dt_s=0.35,
        seed=83,
        cache_dir=cache_dir,
    )
    sample_fleet_payload = serialize_fleet_for_ui(
        co_fleet,
        co_region,
        cli_command=(
            "drivecycle-gen fleet --region colorado_i70_corridor --drivers 6 --days 7 --start-date 2026-01-19 --segment midsize_suv --vehicle-type bev --ev-range-mi 280 --towing-share 0.20 --condition auto --dt 0.35"
            "  # closest CLI command; not reproduced: the sample's fixed homes and routines and its plug-in mix"
        ),
        router_used="OSMnx · Colorado I-70 Corridor",
    )
    # What the fleet was built with, so the page can set its controls to match what it shows
    sample_fleet_payload["params"] = {
        "mode": "fleet",
        "location_mode": "region",
        "region": "colorado_i70_corridor",
        "drivers": 6,
        "days": 7,
        "start_date": "2026-01-19",
        "vehicle_segment": "midsize_suv",
        "vehicle_type": "bev",
        "ev_range_mi": 280,
        "towing_share": 0.2,
        "weather": "climatology",
        "condition": "auto",
        "seed": 83,
    }

    out = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "backend_fingerprint": backend_fingerprint(repo_root),
        "config": _config_payload(),
        "presets": presets,
        "sample_fleet": sample_fleet_payload,
    }
    out_path = docs_dir / "demo_data.json"
    out_path.write_text(json.dumps(out, separators=(",", ":")))
    print(f"Wrote {out_path} ({out_path.stat().st_size:,} bytes) with {len(presets)} presets + 6-driver fleet.")


if __name__ == "__main__":
    main()
