"""Command-line interface for drivecycle-gen."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from drivecycle_gen.elevation import MetroDetroitTerrainProvider, OpenTopoDataProvider
from drivecycle_gen.export import export_schedule
from drivecycle_gen.map_view import write_map_viewer
from drivecycle_gen.models import SoakEventRecord, TripEventRecord
from drivecycle_gen.personas import PERSONAS
from drivecycle_gen.regions import REGIONS, get_region
from drivecycle_gen.routing import OSMnxRouteProvider
from drivecycle_gen.scheduler import generate_schedule
from drivecycle_gen.weather import SEASON_PRESETS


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

    gen = sub.add_parser("generate", help="Generate a multi-day commute/road-trip schedule.")
    gen.add_argument("--region", default="metro_detroit_north", help="Region name.")
    gen.add_argument("--persona", default="nightly_commuter", help="Persona name.")
    gen.add_argument("--days", type=int, default=7, help="Number of days to generate.")
    gen.add_argument("--season", default=None, choices=sorted(SEASON_PRESETS), help="Season temperature preset.")
    gen.add_argument("--style", default=None, choices=["gentle", "mixed", "aggressive"], help="Override driving style.")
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

    mv = sub.add_parser("map-view", help="Generate an interactive Google/Apple Maps-style traffic HTML viewer.")
    mv.add_argument("schedule_dir", help="Path to generated schedule output directory.")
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
            print(f"  home={per.home_id} (plug={per.home_plug_prob:.0%}), work={per.work_id} (plug={per.work_plug_prob:.0%}), style={per.driving_style}")
        return 0

    if args.cmd == "fetch-map":
        region = get_region(args.region)
        provider = OSMnxRouteProvider(cache_dir=args.cache_dir)
        G = provider.ensure_graph(region, force_download=args.force)
        print(f"Cached {region.name} -> {provider.graph_path(region)} ({len(G.nodes):,} nodes, {len(G.edges):,} edges)")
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
            driving_style_override=args.style,
            dt_s=args.dt,
            grade_unit=args.grade_unit,
            seed=args.seed,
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
        print(f"Region: {data['region']} | Persona: {data['ground_truth'].get('persona')} | Days: {data['days']} | dt: {data['dt_s']} s")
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
