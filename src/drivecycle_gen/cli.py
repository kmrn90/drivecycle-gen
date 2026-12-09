"""Command-line interface for drivecycle-gen."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from drivecycle_gen.elevation import MetroDetroitTerrainProvider, OpenTopoDataProvider
from drivecycle_gen.export import export_schedule
from drivecycle_gen.kinematics import (
    TRAFFIC_PROFILES,
    get_driving_style,
    sample_driver_style,
    synthesize_drive_cycle,
)
from drivecycle_gen.map_view import write_map_viewer
from drivecycle_gen.models import (
    GeoPoint,
    RegionSpec,
    ScheduleManifest,
    SoakEventRecord,
    TripEventRecord,
)
from drivecycle_gen.personas import PERSONAS
from drivecycle_gen.regions import REGIONS, get_region
from drivecycle_gen.routing import OSMnxRouteProvider
from drivecycle_gen.scheduler import GeneratedSchedule, generate_schedule
from drivecycle_gen.weather import SEASON_PRESETS, get_temperature_model

WEATHER_CHOICES = ["climatology", "open-meteo", *sorted(SEASON_PRESETS)]
STYLE_CHOICES = ["calm", "moderate", "aggressive", "sample", "gentle", "mixed"]


def parse_location(spec: str, region: RegionSpec, role: str) -> GeoPoint:
    """Resolve an anchor ID or 'lat,lon' coordinate string into a GeoPoint."""
    if spec in region.anchors:
        return region.anchors[spec]
    parts = [s.strip() for s in spec.split(",")]
    if len(parts) == 2:
        try:
            lat, lon = float(parts[0]), float(parts[1])
            return GeoPoint(
                id=f"{role}_{lat:.4f}_{lon:.4f}",
                name=f"{lat:.5f}, {lon:.5f}",
                lat=lat,
                lon=lon,
            )
        except ValueError:
            pass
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

    fm = sub.add_parser("fetch-map", help="Download and cache an OpenStreetMap region graph.")
    fm.add_argument("--region", default="metro_detroit_north", help="Region name.")
    fm.add_argument("--cache-dir", default="cache", help="Local cache directory.")
    fm.add_argument("--force", action="store_true", help="Re-download even if cached.")

    tr = sub.add_parser("trip", help="Generate a single point-to-point drive cycle for a specific date and time.")
    tr.add_argument("--from", dest="origin", required=True, help="Start anchor ID or 'lat,lon'.")
    tr.add_argument("--to", dest="destination", required=True, help="End anchor ID or 'lat,lon'.")
    tr.add_argument("--datetime", dest="start_dt", default="2026-04-06T07:45", help="Departure ISO datetime (YYYY-MM-DDTHH:MM).")
    tr.add_argument("--region", default="metro_detroit_north", help="Region name.")
    tr.add_argument("--style", default="moderate", choices=STYLE_CHOICES, help="Driver style or 'sample' (25/55/20% mix).")
    tr.add_argument("--traffic", default=None, choices=sorted(TRAFFIC_PROFILES), help="Traffic override (default: auto from time of day).")
    tr.add_argument("--weather", default="climatology", choices=WEATHER_CHOICES, help="Ambient temperature source.")
    tr.add_argument("--dt", type=float, default=0.05, help="Output sample step in seconds (default 0.05).")
    tr.add_argument("--grade-unit", default="percent", choices=["percent", "fraction"], help="Grade unit in exported files.")
    tr.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    tr.add_argument("--elevation", default="analytic", choices=["analytic", "opentopodata"], help="Elevation source.")
    tr.add_argument("--formats", default="npz,mat", help="Comma-separated export formats (npz,mat).")
    tr.add_argument("--cache-dir", default="cache", help="Local map/elevation/weather cache directory.")
    tr.add_argument("--out", default="outputs/trip", help="Output directory.")
    tr.add_argument("--map", dest="make_map", action="store_true", help="Also generate offline map_view.html.")

    gen = sub.add_parser("generate", help="Generate a multi-day commute/road-trip schedule.")
    gen.add_argument("--region", default="metro_detroit_north", help="Region name.")
    gen.add_argument("--persona", default="nightly_commuter", help="Persona name.")
    gen.add_argument("--days", type=int, default=7, help="Number of days to generate.")
    gen.add_argument("--weather", default=None, choices=WEATHER_CHOICES, help="Ambient temp mode (default: date-driven climatology).")
    gen.add_argument("--season", default=None, choices=sorted(SEASON_PRESETS), help="Optional fixed season preset override.")
    gen.add_argument("--style", default=None, choices=STYLE_CHOICES, help="Override style or 'sample' from 25/55/20% fleet mix.")
    gen.add_argument("--dt", type=float, default=0.05, help="Output sample step in seconds (default 0.05 = 50 ms).")
    gen.add_argument("--grade-unit", default="percent", choices=["percent", "fraction"], help="Grade unit in exported files.")
    gen.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    gen.add_argument("--start-date", default="2026-04-06", help="Start date YYYY-MM-DD (default Monday 2026-04-06).")
    gen.add_argument("--elevation", default="analytic", choices=["analytic", "opentopodata"], help="Elevation source.")
    gen.add_argument("--formats", default="npz,mat", help="Comma-separated export formats (npz,mat).")
    gen.add_argument("--cache-dir", default="cache", help="Local map/elevation cache directory.")
    gen.add_argument("--out", default="outputs/schedule", help="Output directory.")

    ins = sub.add_parser("inspect", help="Print summary of an exported schedule.json.")
    ins.add_argument("manifest", help="Path to schedule.json.")

    mv = sub.add_parser("map-view", help="Generate an offline interactive traffic map HTML viewer.")
    mv.add_argument("schedule_dir", help="Path to generated schedule or trip output directory.")
    mv.add_argument("--cache-dir", default="cache", help="Local map cache directory.")
    mv.add_argument("--out", default=None, help="Output HTML path (defaults to <schedule_dir>/map_view.html).")
    mv.add_argument("--max-trips", type=int, default=None, help="Optional cap on number of trips embedded.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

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

    if args.cmd == "fetch-map":
        region = get_region(args.region)
        provider = OSMnxRouteProvider(cache_dir=args.cache_dir)
        G = provider.ensure_graph(region, force_download=args.force)
        print(f"Cached {region.name} -> {provider.graph_path(region)} ({len(G.nodes):,} nodes, {len(G.edges):,} edges)")
        return 0

    if args.cmd == "trip":
        region = get_region(args.region)
        orig_pt = parse_location(args.origin, region, "from")
        dest_pt = parse_location(args.destination, region, "to")
        depart_dt = datetime.fromisoformat(args.start_dt)
        rng = np.random.default_rng(args.seed)

        style_obj = sample_driver_style(rng) if args.style == "sample" else get_driving_style(args.style)
        temp_model = get_temperature_model(
            mode=args.weather,
            reference_elevation_m=region.reference_elevation_m,
            seed=args.seed,
            lat=0.5 * (orig_pt.lat + dest_pt.lat),
            lon=0.5 * (orig_pt.lon + dest_pt.lon),
            cache_dir=args.cache_dir,
        )
        elev = (
            OpenTopoDataProvider(cache_dir=args.cache_dir)
            if args.elevation == "opentopodata"
            else MetroDetroitTerrainProvider()
        )
        provider = OSMnxRouteProvider(cache_dir=args.cache_dir, elevation_provider=elev)
        route = provider.route(orig_pt, dest_pt, region)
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
                "idm_active_share": cycle.metadata["idm_active_share"],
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
                "weather": getattr(temp_model, "name", args.weather),
                "driving_style": style_obj.name,
            },
        )
        generated = GeneratedSchedule(manifest=manifest, cycles={trip_id: cycle})
        formats = tuple(f.strip() for f in args.formats.split(",") if f.strip())
        manifest_path = export_schedule(generated, args.out, formats=formats)
        print(
            f"Generated {trip_id} ({orig_pt.id} -> {dest_pt.id}) | style={style_obj.name} | "
            f"traffic={traffic_label} (cong {cycle.metadata['congestion_mean']:.2f}/max {cycle.metadata['congestion_max']:.2f}, "
            f"IDM {cycle.metadata['idm_active_share']:.0%}) | {metrics['distance_km']:.1f} km | "
            f"{metrics['duration_s']/60:.1f} min | avg {metrics['mean_speed_kph']:.1f} kph | "
            f"max {metrics['max_speed_kph']:.1f} kph | stops {int(metrics['stop_count'])} | "
            f"T={metrics['amb_temp_mean_c']:.1f} C"
        )
        print(f"Manifest written to {manifest_path}")
        if args.make_map:
            map_path = write_map_viewer(args.out, Path(args.out) / "map_view.html", cache_dir=args.cache_dir, provider=provider)
            print(f"Map viewer written to {map_path}")
        return 0

    if args.cmd == "generate":
        region = get_region(args.region)
        elev = (
            OpenTopoDataProvider(cache_dir=args.cache_dir)
            if args.elevation == "opentopodata"
            else MetroDetroitTerrainProvider()
        )
        provider = OSMnxRouteProvider(cache_dir=args.cache_dir, elevation_provider=elev)
        start_dt = datetime.fromisoformat(args.start_date)
        generated = generate_schedule(
            region=region,
            route_provider=provider,
            persona=args.persona,
            days=args.days,
            start_date=start_dt,
            season=args.season,
            weather=args.weather,
            driving_style_override=args.style,
            dt_s=args.dt,
            grade_unit=args.grade_unit,
            seed=args.seed,
            cache_dir=args.cache_dir,
        )
        formats = tuple(f.strip() for f in args.formats.split(",") if f.strip())
        manifest_path = export_schedule(generated, args.out, formats=formats)

        trips = [e for e in generated.manifest.events if isinstance(e, TripEventRecord)]
        soaks = [e for e in generated.manifest.events if isinstance(e, SoakEventRecord)]
        plug_soaks = [s for s in soaks if s.plugged_in]
        total_km = sum(t.distance_km for t in trips)
        print(f"Generated {len(trips)} trips ({total_km:.1f} km total) and {len(soaks)} soaks ({len(plug_soaks)} plugged in)")
        print(f"Manifest written to {manifest_path}")
        return 0

    if args.cmd == "inspect":
        data = json.loads(Path(args.manifest).read_text())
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
        )
        print(f"Map viewer written to {path}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
