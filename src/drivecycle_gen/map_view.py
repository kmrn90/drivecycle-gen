"""Interactive Google/Apple Maps-style vector map & traffic viewer for generated schedules."""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Any

from drivecycle_gen.cachefile import read_json_cache, write_json_cache
from drivecycle_gen.models import RegionSpec
from drivecycle_gen.progress import SimulationCancelled
from drivecycle_gen.regions import get_region
from drivecycle_gen.routing import OSMnxRouteProvider, normalize_highway_type

BASEMAP_TIERS: dict[str, int] = {
    "motorway": 0,
    "motorway_link": 1,
    "trunk": 1,
    "trunk_link": 2,
    "primary": 2,
    "secondary": 3,
}

# Representative Metro Detroit labels (cities + major freeway shields) for map orientation
REGION_LABELS: dict[str, dict[str, Any]] = {
    "metro_detroit_north": {
        "cities": [
            {"name": "Detroit", "lat": 42.345, "lon": -83.055, "major": True},
            {"name": "Ferndale", "lat": 42.460, "lon": -83.135, "major": False},
            {"name": "Royal Oak", "lat": 42.495, "lon": -83.145, "major": True},
            {"name": "Birmingham", "lat": 42.547, "lon": -83.215, "major": False},
            {"name": "Troy", "lat": 42.580, "lon": -83.150, "major": True},
            {"name": "Rochester Hills", "lat": 42.665, "lon": -83.175, "major": False},
            {"name": "Auburn Hills", "lat": 42.670, "lon": -83.245, "major": True},
            {"name": "Pontiac", "lat": 42.640, "lon": -83.295, "major": False},
        ],
        "shields": [
            {"name": "I-75", "lat": 42.425, "lon": -83.105},
            {"name": "I-75", "lat": 42.565, "lon": -83.175},
            {"name": "I-75", "lat": 42.675, "lon": -83.260},
            {"name": "I-696", "lat": 42.478, "lon": -83.225},
            {"name": "M-59", "lat": 42.636, "lon": -83.155},
            {"name": "M-1", "lat": 42.515, "lon": -83.185},
        ],
    },
    "great_lakes_corridor": {
        "cities": [
            {"name": "Detroit", "lat": 42.332, "lon": -83.046, "major": True},
            {"name": "Ann Arbor", "lat": 42.280, "lon": -83.741, "major": False},
            {"name": "Flint", "lat": 43.012, "lon": -83.687, "major": False},
            {"name": "Saginaw", "lat": 43.419, "lon": -83.950, "major": False},
            {"name": "Clare", "lat": 43.819, "lon": -84.769, "major": False},
            {"name": "Grayling", "lat": 44.661, "lon": -84.715, "major": False},
            {"name": "Traverse City", "lat": 44.763, "lon": -85.621, "major": True},
            {"name": "Kalamazoo", "lat": 42.292, "lon": -85.587, "major": True},
            {"name": "South Bend", "lat": 41.676, "lon": -86.252, "major": False},
            {"name": "Gary", "lat": 41.593, "lon": -87.346, "major": False},
            {"name": "Chicago", "lat": 41.883, "lon": -87.623, "major": True},
        ],
        "shields": [
            {"name": "I-94", "lat": 42.240, "lon": -84.400},
            {"name": "I-94", "lat": 42.100, "lon": -86.300},
            {"name": "I-75", "lat": 43.150, "lon": -83.780},
            {"name": "US-127", "lat": 43.950, "lon": -84.780},
            {"name": "M-72", "lat": 44.710, "lon": -85.150},
        ],
    },
    "colorado_i70_corridor": {
        "cities": [
            {"name": "Denver", "lat": 39.739, "lon": -104.990, "major": True},
            {"name": "Boulder", "lat": 40.015, "lon": -105.271, "major": False},
            {"name": "Golden", "lat": 39.739, "lon": -105.212, "major": False},
            {"name": "Idaho Springs", "lat": 39.743, "lon": -105.514, "major": False},
            {"name": "Georgetown", "lat": 39.706, "lon": -105.698, "major": False},
            {"name": "Eisenhower Tunnel", "lat": 39.680, "lon": -105.915, "major": True},
            {"name": "Silverthorne", "lat": 39.630, "lon": -106.072, "major": True},
            {"name": "Vail", "lat": 39.640, "lon": -106.374, "major": True},
        ],
        "shields": [
            {"name": "I-70", "lat": 39.735, "lon": -105.380},
            {"name": "I-70", "lat": 39.655, "lon": -106.200},
            {"name": "I-25", "lat": 39.680, "lon": -104.950},
            {"name": "US-36", "lat": 39.900, "lon": -105.100},
        ],
    },
}


def _file_stamp(path: Path) -> str:
    """Size and modification time of a file as text; empty when the file is not there."""
    try:
        st = path.stat()
    except OSError:
        return ""
    return f"{st.st_size}:{st.st_mtime_ns}"


def _simplify_polyline(coords: list[tuple[float, float]], max_pts: int = 8) -> list[list[float]]:
    if len(coords) <= max_pts:
        return [[round(lat, 5), round(lon, 5)] for lat, lon in coords]
    step = max(1, (len(coords) - 1) // (max_pts - 1))
    out = [[round(coords[i][0], 5), round(coords[i][1], 5)] for i in range(0, len(coords) - 1, step)]
    out.append([round(coords[-1][0], 5), round(coords[-1][1], 5)])
    return out


def extract_vector_basemap(
    region: RegionSpec,
    cache_dir: Path | str = "cache",
    provider: OSMnxRouteProvider | None = None,
    force: bool = False,
    allow_download: bool = False,
) -> dict[str, Any]:
    """Extract and cache a compact vector road basemap (motorway..secondary) from the OSMnx graph.

    Falls back to a lightweight corridor basemap (cities, highway shields, bounding box)
    for multi-state road-trip regions that do not have a local OSMnx `.graphml` cache.
    The street graph is only read from the cache (or the provider's memory): drawing a background is no
    reason to download a whole region from OpenStreetMap unless `allow_download` asks for it.
    """
    cache_path = Path(cache_dir) / f"{region.name}_basemap.json"
    prov = provider or OSMnxRouteProvider(cache_dir=cache_dir)
    # The basemap is cut from the street graph file. It records which file it came from (size and time), so
    # a graph downloaded again later gets a new basemap instead of the old one for ever.
    graph_stamp = _file_stamp(prov.graph_path(region))
    if not force:
        cached = read_json_cache(cache_path)
        if isinstance(cached, dict) and isinstance(cached.get("layers"), dict):
            if not graph_stamp or cached.get("graph_stamp") == graph_stamp:
                return cached

    labels = REGION_LABELS.get(region.name, {"cities": [], "shields": []})
    loaded_graphs = getattr(prov, "_graphs", {})
    graph_exists = (region.name in loaded_graphs) or prov.graph_path(region).exists()
    # Corridor basemap without street lines: cities, highway shields, anchors and the bounding box
    light_basemap: dict[str, Any] = {
        "region": region.name,
        "display_name": region.display_name,
        "bbox": {"south": region.south, "north": region.north, "west": region.west, "east": region.east},
        "layers": {"0": [], "1": [], "2": [], "3": []},
        "anchors": [
            {
                "id": pt.id,
                "name": pt.name,
                "lat": pt.lat,
                "lon": pt.lon,
                "type": pt.location_type,
                "charger_kw": pt.charger_kw,
            }
            for pt in region.anchors.values()
        ],
        "cities": labels["cities"],
        "shields": labels["shields"],
    }
    if not graph_exists and (region.north - region.south > 1.0 or region.east - region.west > 1.0):
        return light_basemap
    if not (graph_exists or "__injected__" in loaded_graphs or allow_download):
        warnings.warn(
            f"No cached street map for {region.name} in {Path(cache_dir)}; the viewer is written without "
            "background streets. Pass the --cache-dir the trips were generated with, or --download-streets "
            "to fetch the streets from OpenStreetMap.",
            UserWarning,
            stacklevel=2,
        )
        return light_basemap  # not cached: a later run with the street graph gets the real one

    try:
        G = prov.ensure_graph(region)
    except SimulationCancelled:
        raise
    except Exception as exc:  # no cached street graph and the download failed (offline, Overpass down)
        warnings.warn(
            f"Could not load the street map for {region.name} ({type(exc).__name__}); the viewer is written "
            "without background streets. Run it again with a network connection, or pass the --cache-dir "
            "the trips were generated with.",
            UserWarning,
            stacklevel=2,
        )
        return light_basemap  # not cached: a later run can still fetch the real one

    layers: dict[str, list[list[list[float]]]] = {"0": [], "1": [], "2": [], "3": []}
    seen_undirected: set[tuple[int, int, int, int]] = set()

    for u, v, data in G.edges(data=True):
        hw = normalize_highway_type(data.get("highway"))
        tier = BASEMAP_TIERS.get(hw)
        if tier is None:
            continue
        # Deduplicate reverse edges on two-way roads to keep basemap lean and crisp. The length is part of
        # the signature: two different roads between the same pair of junctions are both drawn.
        edge_len = int(round(float(data.get("length") or 0.0)))
        edge_sig = (
            (min(int(u), int(v)), max(int(u), int(v)), tier, edge_len)
            if isinstance(u, int) and isinstance(v, int)
            else None
        )
        if edge_sig is not None:
            if edge_sig in seen_undirected:
                continue
            seen_undirected.add(edge_sig)

        geom = data.get("geometry")
        if geom is not None and hasattr(geom, "coords"):
            pts = [(float(y), float(x)) for x, y in geom.coords]
        else:
            pts = [
                (float(G.nodes[u]["y"]), float(G.nodes[u]["x"])),
                (float(G.nodes[v]["y"]), float(G.nodes[v]["x"])),
            ]
        layers[str(tier)].append(_simplify_polyline(pts, max_pts=6 if tier >= 2 else 10))

    labels = REGION_LABELS.get(region.name, {"cities": [], "shields": []})
    basemap = {
        "region": region.name,
        "display_name": region.display_name,
        "bbox": {"south": region.south, "north": region.north, "west": region.west, "east": region.east},
        "graph_stamp": graph_stamp,
        "layers": layers,
        "anchors": [
            {
                "id": pt.id,
                "name": pt.name,
                "lat": pt.lat,
                "lon": pt.lon,
                "type": pt.location_type,
                "charger_kw": pt.charger_kw,
            }
            for pt in region.anchors.values()
        ],
        "cities": labels["cities"],
        "shields": labels["shields"],
    }
    write_json_cache(cache_path, basemap, separators=(",", ":"))
    return basemap


def _region_for_viewer(name: str, trips: list[dict[str, Any]]) -> RegionSpec:
    """The region a manifest names; for a custom map route or a city fleet, one framed around its trips.

    Those regions are built on the fly (`custom_bbox_...`, `city_fleet_...`) and are not in the built-in
    table, so they are rebuilt here from where the trips actually went.
    """
    try:
        return get_region(name)
    except KeyError:
        pass
    lats: list[float] = []
    lons: list[float] = []
    for trip in trips:
        trace = trip.get("trace") or {}
        lats.extend(float(v) for v in trace.get("lat") or [])
        lons.extend(float(v) for v in trace.get("lon") or [])
    if not lats or len(lats) != len(lons):
        raise ValueError(
            f"Region {name!r} is not a built-in region and its trips carry no GPS trace to frame the map with."
        )
    pad_lat = max(0.01, 0.05 * (max(lats) - min(lats)))
    pad_lon = max(0.0125, 0.05 * (max(lons) - min(lons)))
    if name.startswith("city_fleet_"):
        display = f"City Fleet · {name.removeprefix('city_fleet_').replace('_', ' ').title()}"
    else:
        display = "Custom Map Route"
    return RegionSpec(
        name=name,
        display_name=display,
        north=max(lats) + pad_lat,
        south=min(lats) - pad_lat,
        east=max(lons) + pad_lon,
        west=min(lons) - pad_lon,
        anchors={},
    )


def build_map_viewer_html(
    schedule_dir: Path | str,
    cache_dir: Path | str = "cache",
    provider: OSMnxRouteProvider | None = None,
    max_trips: int | None = None,
    allow_download: bool = False,
) -> str:
    """Build a self-contained Google/Apple Maps-style HTML viewer for a generated schedule or fleet."""
    root = Path(schedule_dir)
    sched_file = root / "schedule.json"
    fleet_file = root / "fleet_manifest.json"

    def _collect_schedule_trips(
        sched_manifest: dict[str, Any],
        base_dir: Path,
        id_prefix: str = "",
    ) -> list[dict[str, Any]]:
        collected: list[dict[str, Any]] = []
        for ev in sched_manifest.get("events", []):
            if ev.get("event_type") != "trip":
                continue
            geo_rel = ev.get("cycle_files", {}).get("geo")
            if not geo_rel:
                continue
            if max_trips is not None and len(trips_payload) + len(collected) >= max_trips:
                break
            geo_path = base_dir / geo_rel
            if not geo_path.exists():
                missing_geo.append(str(geo_rel))
                continue
            geo = json.loads(geo_path.read_text())
            gt = ev.get("ground_truth", {})
            trip_label = f"{id_prefix}{ev['trip_id']}" if id_prefix else ev["trip_id"]
            collected.append(
                {
                    "id": trip_label,
                    "day": ev["day_index"] + 1,
                    "start": ev["start_time"][5:16].replace("T", " "),
                    "origin": gt.get("origin_id", ""),
                    "destination": gt.get("destination_id", ""),
                    "purpose": gt.get("purpose", ""),
                    "traffic": gt.get("traffic_profile", ""),
                    "style": gt.get("driving_style", ""),
                    "metrics": ev.get("summary_metrics", {}),
                    "segments": geo["segments"],
                    "trace": geo["trace"],
                }
            )
        return collected

    if max_trips is not None and max_trips < 1:
        raise ValueError(f"max_trips must be at least 1, got {max_trips}.")
    missing_geo: list[str] = []
    trips_payload: list[dict[str, Any]] = []
    if sched_file.exists():
        manifest = json.loads(sched_file.read_text())
        region_name = str(manifest["region"])
        trips_payload.extend(_collect_schedule_trips(manifest, root))
        persona_label = manifest.get("ground_truth", {}).get("persona") or manifest.get("ground_truth", {}).get("mode", "")
        days_count = manifest["days"]
    elif fleet_file.exists():
        fleet_manifest = json.loads(fleet_file.read_text())
        region_name = str(fleet_manifest["region"])
        drivers = fleet_manifest.get("drivers") or []
        for d in drivers:
            if max_trips is not None and len(trips_payload) >= max_trips:
                break
            did = str(d.get("driver_id", ""))
            d_sched_path = root / str(d.get("schedule_path") or f"{did}/schedule.json")
            if not d_sched_path.exists():
                continue
            d_manifest = json.loads(d_sched_path.read_text())
            trips_payload.extend(_collect_schedule_trips(d_manifest, d_sched_path.parent, id_prefix=f"{did}:"))
        persona_label = f"Fleet ({fleet_manifest.get('n_drivers', len(drivers))} drivers)"
        days_count = fleet_manifest["days"]
    else:
        raise FileNotFoundError(f"No schedule.json or fleet_manifest.json found in {root}")

    if not trips_payload:
        raise ValueError(f"No geo trip traces found in {root}. Re-run generate/fleet to export *_geo.json files.")
    if missing_geo:
        warnings.warn(
            f"{len(missing_geo)} trip(s) listed in the manifest have no map trace file and are left out of the "
            f"viewer (first: {missing_geo[0]}).",
            UserWarning,
            stacklevel=2,
        )
    region = _region_for_viewer(region_name, trips_payload)
    basemap = extract_vector_basemap(region, cache_dir=cache_dir, provider=provider, allow_download=allow_download)

    bundle = {
        "meta": {
            "region": region.display_name,
            "persona": persona_label,
            "days": days_count,
            "trip_count": len(trips_payload),
        },
        "basemap": basemap,
        "trips": trips_payload,
    }
    # The bundle is inlined into a <script> block. Road and place names come from OpenStreetMap, so make sure
    # no string in it can close the script element or open an HTML comment ("</script>", "<!--", "]]>").
    # json.dumps already escapes every non-ASCII character, including the U+2028/U+2029 line separators.
    data_json = (
        json.dumps(bundle, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    return _HTML_TEMPLATE.replace("__MAP_DATA_JSON__", data_json)


def write_map_viewer(
    schedule_dir: Path | str,
    out_html: Path | str,
    cache_dir: Path | str = "cache",
    provider: OSMnxRouteProvider | None = None,
    max_trips: int | None = None,
    allow_download: bool = False,
) -> Path:
    html = build_map_viewer_html(
        schedule_dir, cache_dir=cache_dir, provider=provider, max_trips=max_trips, allow_download=allow_download
    )
    out_path = Path(out_html)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html)
    return out_path


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Drivecycle Map &amp; Traffic View</title>
  <style>
    :root {
      --bg: #0f141d;
      --card: #161d29;
      --fg: #e5e7eb;
      --muted: #94a3b8;
      --border: #263143;
      --primary: #2563eb;
      --primary-fg: #ffffff;
    }
    html.light {
      --bg: #f8fafc;
      --card: #ffffff;
      --fg: #0f172a;
      --muted: #475569;
      --border: #cbd5e1;
      --primary: #2563eb;
      --primary-fg: #ffffff;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 14px;
      background: var(--bg);
      color: var(--fg);
      font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      font-size: 13px;
      -webkit-font-smoothing: antialiased;
    }
    .container { max-width: 1120px; margin: 0 auto; display: flex; flex-direction: column; gap: 12px; }
    .header {
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: 10px; padding-bottom: 10px; border-bottom: 1px solid var(--border);
    }
    .header h1 { margin: 0; font-size: 16px; font-weight: 600; letter-spacing: -0.01em; }
    .header p { margin: 2px 0 0; font-size: 12px; color: var(--muted); }
    .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
    select, button {
      font: inherit; font-size: 12px; color: var(--fg); background: var(--card);
      border: 1px solid var(--border); border-radius: 6px; padding: 6px 10px; cursor: pointer;
    }
    select { max-width: 340px; }
    button:hover { opacity: 0.9; }
    button.active { outline: 2px solid var(--primary); outline-offset: -1px; }
    button.primary { background: var(--primary); color: var(--primary-fg); border-color: transparent; font-weight: 600; }
    .map-wrap {
      position: relative; width: 100%; height: 520px; border-radius: 12px;
      overflow: hidden; border: 1px solid var(--border); background: var(--card);
    }
    #mapCanvas { display: block; width: 100%; height: 100%; cursor: grab; }
    #mapCanvas:active { cursor: grabbing; }
    .zoom-box {
      position: absolute; top: 12px; right: 12px; display: flex; flex-direction: column;
      border-radius: 8px; overflow: hidden; border: 1px solid var(--border); background: var(--card);
      box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25);
    }
    .zoom-box button {
      border: 0; border-radius: 0; border-bottom: 1px solid var(--border);
      padding: 6px 10px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 13px;
    }
    .zoom-box button:last-child { border-bottom: 0; font-family: inherit; font-size: 12px; }
    .hud {
      position: absolute; top: 12px; left: 12px; max-width: 280px; padding: 8px 12px;
      border-radius: 8px; border: 1px solid var(--border); background: var(--card);
      opacity: 0.95; box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25); font-size: 12px;
    }
    .hud-top { display: flex; align-items: center; justify-content: space-between; gap: 10px; }
    .hud-route { font-weight: 600; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .badge { padding: 2px 6px; border-radius: 4px; font-weight: 600; font-size: 11px; flex-shrink: 0; }
    .hud-road { color: var(--muted); margin-top: 3px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .hud-grid {
      display: grid; grid-template-columns: 1fr 1fr; gap: 2px 12px; margin-top: 6px; padding-top: 6px;
      border-top: 1px solid var(--border); font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-variant-numeric: tabular-nums;
    }
    .legend {
      position: absolute; bottom: 12px; left: 12px; padding: 6px 10px; border-radius: 8px;
      border: 1px solid var(--border); background: var(--card); opacity: 0.94;
      display: flex; flex-wrap: wrap; align-items: center; gap: 10px; font-size: 12px;
    }
    .swatch { display: inline-block; width: 12px; height: 6px; border-radius: 99px; margin-right: 4px; vertical-align: middle; }
    .attrib {
      position: absolute; bottom: 12px; right: 12px; padding: 4px 8px; border-radius: 6px;
      border: 1px solid var(--border); background: var(--card); opacity: 0.88;
      font-size: 11px; color: var(--muted);
    }
    .hover-tip {
      pointer-events: none; position: absolute; z-index: 20; padding: 6px 10px; border-radius: 8px;
      border: 1px solid var(--border); background: var(--card); box-shadow: 0 6px 18px rgba(0, 0, 0, 0.3);
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; display: none;
    }
    .panel {
      border-radius: 12px; border: 1px solid var(--border); background: var(--card);
      padding: 12px; display: flex; flex-direction: column; gap: 8px;
    }
    .play-row { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px; font-size: 12px; }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-variant-numeric: tabular-nums; color: var(--muted); }
    input[type="range"] { width: 100%; accent-color: var(--primary); }
    #sparkCanvas { display: block; width: 100%; height: 74px; }
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <div>
        <h1 id="title"></h1>
        <p id="subtitle"></p>
      </div>
      <div class="controls">
        <select id="tripSelect" aria-label="Select trip"></select>
        <button id="btnAll" type="button">All Trips</button>
        <button id="btnFit" type="button">Fit Route</button>
        <button id="btnTheme" type="button">Theme</button>
      </div>
    </div>

    <div id="mapWrap" class="map-wrap">
      <canvas id="mapCanvas"></canvas>

      <div class="zoom-box">
        <button id="zoomIn" type="button">+</button>
        <button id="zoomOut" type="button">&minus;</button>
        <button id="zoomReset" type="button">All</button>
      </div>

      <div id="hudCard" class="hud">
        <div class="hud-top">
          <span id="hudRoute" class="hud-route"></span>
          <span id="hudTrafficBadge" class="badge"></span>
        </div>
        <div id="hudRoad" class="hud-road"></div>
        <div id="hudMetrics" class="hud-grid"></div>
      </div>

      <div class="legend">
        <span style="color:var(--muted);font-weight:600">Traffic:</span>
        <span><span class="swatch" style="background:#22c55e"></span>Fast</span>
        <span><span class="swatch" style="background:#f59e0b"></span>Moderate</span>
        <span><span class="swatch" style="background:#ef4444"></span>Heavy</span>
        <span><span class="swatch" style="background:#991b1b"></span>Stop &amp; Go</span>
      </div>

      <div class="attrib">&copy; OpenStreetMap contributors (ODbL)</div>
      <div id="hoverTip" class="hover-tip"></div>
    </div>

    <div class="panel">
      <div class="play-row">
        <div class="controls">
          <button id="btnPlay" type="button" class="primary">&#9654; Play</button>
          <select id="playSpeed" aria-label="Playback speed">
            <option value="5">5&times; speed</option>
            <option value="15" selected>15&times; speed</option>
            <option value="40">40&times; speed</option>
          </select>
          <span id="timeReadout" class="mono">0.0 / 0.0 min</span>
        </div>
        <div id="tripSummary" class="mono"></div>
      </div>
      <input id="scrubber" type="range" min="0" max="100" value="0" />
      <canvas id="sparkCanvas"></canvas>
    </div>
  </div>

  <script>
  if (window.matchMedia && window.matchMedia('(prefers-color-scheme: light)').matches) {
    document.documentElement.classList.add('light');
  }
  const BUNDLE = __MAP_DATA_JSON__;
  const escHtml = (v) => String(v ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const BASE = BUNDLE.basemap;
  const TRIPS = BUNDLE.trips;

  document.getElementById('title').textContent = `${BASE.display_name} | Traffic & Drivecycle Map`;
  document.getElementById('subtitle').textContent =
    `Persona: ${BUNDLE.meta.persona || 'custom'} · ${BUNDLE.meta.days} days · ${BUNDLE.meta.trip_count} trips · Drag to pan, scroll to zoom, hover road segments`;

  const tripSelect = document.getElementById('tripSelect');
  TRIPS.forEach((tr, i) => {
    const opt = document.createElement('option');
    opt.value = String(i);
    opt.textContent = `${tr.id} · ${tr.start} · ${tr.origin} → ${tr.destination} (${tr.metrics.distance_km.toFixed(1)} km)`;
    tripSelect.appendChild(opt);
  });

  const refLat = 0.5 * (BASE.bbox.south + BASE.bbox.north);
  const cosLat = Math.cos(refLat * Math.PI / 180);
  const toWorld = (lat, lon) => [lon * cosLat, -lat];

  const mapCanvas = document.getElementById('mapCanvas');
  const mapCtx = mapCanvas.getContext('2d');
  const sparkCanvas = document.getElementById('sparkCanvas');
  const sparkCtx = sparkCanvas.getContext('2d');
  const hoverTip = document.getElementById('hoverTip');
  const scrubber = document.getElementById('scrubber');
  const btnPlay = document.getElementById('btnPlay');
  const btnAll = document.getElementById('btnAll');
  const playSpeed = document.getElementById('playSpeed');

  let activeIdx = 0;
  let showAllTrips = false;
  let playIdx = 0;
  let playing = false;
  let lastFrameTs = null;
  let playAccum = 0;

  let cam = { cx: 0, cy: 0, scale: 1 };
  let dragging = false;
  let dragStart = null;
  let hoveredSeg = null;

  function trafficColor(ratio) {
    if (ratio >= 0.78) return '#22c55e';
    if (ratio >= 0.55) return '#f59e0b';
    if (ratio >= 0.32) return '#ef4444';
    return '#991b1b';
  }

  function trafficLabel(ratio) {
    if (ratio >= 0.78) return ['Free Flow', '#22c55e'];
    if (ratio >= 0.55) return ['Moderate', '#f59e0b'];
    if (ratio >= 0.32) return ['Heavy', '#ef4444'];
    return ['Stop & Go', '#991b1b'];
  }

  function mapPalette() {
    if (document.documentElement.classList.contains('light')) {
      return {
        bg: '#edf1f5', road3: '#d8dee6', road2: '#cfd6df', road1: '#fcd99b',
        road0Case: '#d99a38', road0Fill: '#fde08d', routeCase: 'rgba(15, 23, 42, 0.55)',
        city: '#334155', cityHalo: 'rgba(255,255,255,0.88)', shieldBg: '#1d4ed8',
        shieldFg: '#ffffff', dimRoute: 'rgba(100,116,139,0.22)',
      };
    }
    return {
      bg: '#131922', road3: '#1e2736', road2: '#273347', road1: '#3b4a62',
      road0Case: '#1a2230', road0Fill: '#4a5a75', routeCase: 'rgba(6, 10, 18, 0.85)',
      city: '#cbd5e1', cityHalo: 'rgba(15,23,42,0.85)', shieldBg: '#2563eb',
      shieldFg: '#f8fafc', dimRoute: 'rgba(148,163,184,0.22)',
    };
  }

  function worldToScreen(wx, wy, w, h) {
    return [w * 0.5 + (wx - cam.cx) * cam.scale, h * 0.5 + (wy - cam.cy) * cam.scale];
  }

  // Zoom limits. A wide region is fitted at a scale far below 500, so a fixed [500, 90000] clamp made the
  // first wheel notch jump 4-27x. The lower limit therefore follows the scale the view already has.
  function clampScale(next, current) {
    const lo = Math.min(500, current);
    const hi = Math.max(90000, current);
    return Math.max(lo, Math.min(hi, next));
  }

  function fitBounds(south, north, west, east, padFrac = 0.14) {
    const rect = mapCanvas.getBoundingClientRect();
    const w = Math.max(300, rect.width);
    const h = Math.max(300, rect.height);
    const [x0, y0] = toWorld(north, west);
    const [x1, y1] = toWorld(south, east);
    const spanX = Math.max(1e-5, Math.abs(x1 - x0));
    const spanY = Math.max(1e-5, Math.abs(y1 - y0));
    cam.cx = 0.5 * (x0 + x1);
    cam.cy = 0.5 * (y0 + y1);
    cam.scale = Math.min((w * (1 - 2 * padFrac)) / spanX, (h * (1 - 2 * padFrac)) / spanY);
  }

  function fitActiveRoute() {
    if (showAllTrips) {
      fitBounds(BASE.bbox.south, BASE.bbox.north, BASE.bbox.west, BASE.bbox.east, 0.06);
      return;
    }
    const tr = TRIPS[activeIdx];
    let s = 90, n = -90, w = 180, e = -180;
    for (const seg of tr.segments) {
      for (const [lat, lon] of seg.coords) {
        if (lat < s) s = lat;
        if (lat > n) n = lat;
        if (lon < w) w = lon;
        if (lon > e) e = lon;
      }
    }
    fitBounds(s, n, w, e, 0.14);
  }

  function drawPolyline(ctx, coords, w, h) {
    ctx.beginPath();
    for (let i = 0; i < coords.length; i++) {
      const [wx, wy] = toWorld(coords[i][0], coords[i][1]);
      const [sx, sy] = worldToScreen(wx, wy, w, h);
      if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
    }
    ctx.stroke();
  }

  function updateHud() {
    const tr = TRIPS[activeIdx];
    const trace = tr.trace;
    const i = Math.min(playIdx, Math.max(0, trace.t.length - 1));
    const v = trace.v_kph[i] || 0;
    const sl = trace.sl_kph[i] || 60;
    const a = trace.a[i] || 0;
    const g = trace.g[i] || 0;
    const temp = trace.temp_c[i] || 0;
    const ratio = v / Math.max(sl, 1);
    const [tLbl, tCol] = v < 1.0 ? ['Stopped', '#991b1b'] : trafficLabel(ratio);

    document.getElementById('hudRoute').textContent = `${tr.origin} → ${tr.destination}`;
    const badge = document.getElementById('hudTrafficBadge');
    badge.textContent = tLbl;
    badge.style.background = tCol + '26';
    badge.style.color = tCol;

    let roadName = tr.traffic.replace('_', ' ');
    if (hoveredSeg && hoveredSeg.road_name) {
      roadName = hoveredSeg.road_name;
    } else if (tr.segments.length) {
      const segIdx = Math.min(tr.segments.length - 1, Math.floor((i / Math.max(1, trace.t.length - 1)) * tr.segments.length));
      roadName = tr.segments[segIdx].road_name || tr.segments[segIdx].highway_type;
    }
    document.getElementById('hudRoad').textContent = `${roadName} · Limit ${sl.toFixed(0)} km/h`;
    document.getElementById('hudMetrics').innerHTML =
      `<span>v: <b>${v.toFixed(1)}</b> kph</span>` +
      `<span>a: <b>${a.toFixed(2)}</b> m/s²</span>` +
      `<span>g: <b>${g.toFixed(2)}</b>%</span>` +
      `<span>T: <b>${temp.toFixed(1)}</b>°C</span>`;

    const tTot = trace.t[trace.t.length - 1] || 1;
    document.getElementById('timeReadout').textContent =
      `${(trace.t[i] / 60).toFixed(1)} / ${(tTot / 60).toFixed(1)} min`;
    const m = tr.metrics;
    document.getElementById('tripSummary').textContent =
      `${m.distance_km.toFixed(1)} km · avg ${m.mean_speed_kph.toFixed(1)} kph · ${Math.round(m.stop_count)} stops`;
  }

  function drawSpark() {
    const tr = TRIPS[activeIdx];
    const trace = tr.trace;
    const dpr = window.devicePixelRatio || 1;
    const rect = sparkCanvas.getBoundingClientRect();
    const w = Math.max(240, Math.floor(rect.width));
    const h = 74;
    if (sparkCanvas.width !== Math.floor(w * dpr) || sparkCanvas.height !== Math.floor(h * dpr)) {
      sparkCanvas.width = Math.floor(w * dpr);
      sparkCanvas.height = Math.floor(h * dpr);
    }
    sparkCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    sparkCtx.clearRect(0, 0, w, h);

    const cs = getComputedStyle(document.documentElement);
    const muted = cs.getPropertyValue('--muted').trim() || '#94a3b8';
    const border = cs.getPropertyValue('--border').trim() || '#263143';

    const padL = 36, padR = 8, padT = 8, padB = 18;
    const pw = w - padL - padR, ph = h - padT - padB;
    const n = trace.t.length;
    if (n < 2) return;
    const vMax = 155;

    sparkCtx.font = '12px ui-monospace, SFMono-Regular, Menlo, monospace';
    sparkCtx.textBaseline = 'middle';
    sparkCtx.strokeStyle = border;
    sparkCtx.lineWidth = 1;
    for (const tk of [0, 70, 140]) {
      const y = padT + ph - (tk / vMax) * ph;
      sparkCtx.beginPath(); sparkCtx.moveTo(padL, y); sparkCtx.lineTo(padL + pw, y); sparkCtx.stroke();
      sparkCtx.fillStyle = muted; sparkCtx.textAlign = 'right';
      sparkCtx.fillText(String(tk), padL - 5, y);
    }

    sparkCtx.lineWidth = 2;
    for (let i = 1; i < n; i++) {
      const x0 = padL + ((i - 1) / (n - 1)) * pw;
      const x1 = padL + (i / (n - 1)) * pw;
      const y0 = padT + ph - (Math.min(vMax, trace.v_kph[i - 1]) / vMax) * ph;
      const y1 = padT + ph - (Math.min(vMax, trace.v_kph[i]) / vMax) * ph;
      const ratio = trace.v_kph[i] / Math.max(trace.sl_kph[i] || 60, 1);
      sparkCtx.strokeStyle = trafficColor(ratio);
      sparkCtx.beginPath(); sparkCtx.moveTo(x0, y0); sparkCtx.lineTo(x1, y1); sparkCtx.stroke();
    }

    const cx = padL + (playIdx / Math.max(1, n - 1)) * pw;
    sparkCtx.strokeStyle = '#3b82f6';
    sparkCtx.lineWidth = 1.5;
    sparkCtx.beginPath(); sparkCtx.moveTo(cx, padT); sparkCtx.lineTo(cx, padT + ph); sparkCtx.stroke();
  }

  function drawMap() {
    const dpr = window.devicePixelRatio || 1;
    const rect = mapCanvas.getBoundingClientRect();
    const w = Math.max(300, Math.floor(rect.width));
    const h = Math.max(300, Math.floor(rect.height));
    if (mapCanvas.width !== Math.floor(w * dpr) || mapCanvas.height !== Math.floor(h * dpr)) {
      mapCanvas.width = Math.floor(w * dpr);
      mapCanvas.height = Math.floor(h * dpr);
    }
    mapCtx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const pal = mapPalette();
    mapCtx.fillStyle = pal.bg;
    mapCtx.fillRect(0, 0, w, h);

    mapCtx.lineCap = 'round';
    mapCtx.lineJoin = 'round';
    const zoomFactor = Math.max(0.7, Math.min(2.6, cam.scale / 2500));

    mapCtx.strokeStyle = pal.road3; mapCtx.lineWidth = 1.0 * zoomFactor;
    for (const poly of BASE.layers['3']) drawPolyline(mapCtx, poly, w, h);
    mapCtx.strokeStyle = pal.road2; mapCtx.lineWidth = 1.5 * zoomFactor;
    for (const poly of BASE.layers['2']) drawPolyline(mapCtx, poly, w, h);
    mapCtx.strokeStyle = pal.road1; mapCtx.lineWidth = 2.2 * zoomFactor;
    for (const poly of BASE.layers['1']) drawPolyline(mapCtx, poly, w, h);
    mapCtx.strokeStyle = pal.road0Case; mapCtx.lineWidth = 4.6 * zoomFactor;
    for (const poly of BASE.layers['0']) drawPolyline(mapCtx, poly, w, h);
    mapCtx.strokeStyle = pal.road0Fill; mapCtx.lineWidth = 2.8 * zoomFactor;
    for (const poly of BASE.layers['0']) drawPolyline(mapCtx, poly, w, h);

    const routeWidth = Math.max(4.5, Math.min(8.5, 4.5 * zoomFactor));
    if (showAllTrips) {
      for (const tr of TRIPS) {
        mapCtx.strokeStyle = pal.routeCase; mapCtx.lineWidth = routeWidth + 2;
        for (const seg of tr.segments) drawPolyline(mapCtx, seg.coords, w, h);
      }
      for (const tr of TRIPS) {
        for (const seg of tr.segments) {
          mapCtx.strokeStyle = trafficColor(seg.traffic_ratio);
          mapCtx.lineWidth = routeWidth - 0.8;
          drawPolyline(mapCtx, seg.coords, w, h);
        }
      }
    } else {
      mapCtx.strokeStyle = pal.dimRoute; mapCtx.lineWidth = 2.5;
      for (let i = 0; i < TRIPS.length; i++) {
        if (i === activeIdx) continue;
        for (const seg of TRIPS[i].segments) drawPolyline(mapCtx, seg.coords, w, h);
      }
      const tr = TRIPS[activeIdx];
      mapCtx.strokeStyle = pal.routeCase; mapCtx.lineWidth = routeWidth + 3;
      for (const seg of tr.segments) drawPolyline(mapCtx, seg.coords, w, h);
      for (const seg of tr.segments) {
        mapCtx.strokeStyle = trafficColor(seg.traffic_ratio);
        mapCtx.lineWidth = seg === hoveredSeg ? routeWidth + 2.5 : routeWidth;
        drawPolyline(mapCtx, seg.coords, w, h);
      }
    }

    mapCtx.font = 'bold 11px ui-sans-serif, system-ui, sans-serif';
    mapCtx.textAlign = 'center'; mapCtx.textBaseline = 'middle';
    for (const sh of BASE.shields) {
      const [wx, wy] = toWorld(sh.lat, sh.lon);
      const [sx, sy] = worldToScreen(wx, wy, w, h);
      if (sx < -40 || sx > w + 40 || sy < -20 || sy > h + 20) continue;
      mapCtx.fillStyle = pal.shieldBg;
      mapCtx.beginPath(); mapCtx.roundRect(sx - 16, sy - 8, 32, 16, 4); mapCtx.fill();
      mapCtx.fillStyle = pal.shieldFg; mapCtx.fillText(sh.name, sx, sy + 0.5);
    }

    for (const c of BASE.cities) {
      const [wx, wy] = toWorld(c.lat, c.lon);
      const [sx, sy] = worldToScreen(wx, wy, w, h);
      if (sx < -60 || sx > w + 60 || sy < -20 || sy > h + 20) continue;
      mapCtx.font = (c.major ? '600 13px ' : '500 12px ') + 'ui-sans-serif, system-ui, sans-serif';
      mapCtx.lineWidth = 3.5; mapCtx.strokeStyle = pal.cityHalo; mapCtx.strokeText(c.name, sx, sy);
      mapCtx.fillStyle = pal.city; mapCtx.fillText(c.name, sx, sy);
    }

    if (!showAllTrips) {
      const tr = TRIPS[activeIdx];
      const trace = tr.trace;
      if (trace.lat.length >= 2) {
        drawPin(trace.lat[0], trace.lon[0], '#16a34a', 'A', w, h);
        drawPin(trace.lat[trace.lat.length - 1], trace.lon[trace.lon.length - 1], '#dc2626', 'B', w, h);
        const idx = Math.min(playIdx, trace.lat.length - 1);
        const [vwx, vwy] = toWorld(trace.lat[idx], trace.lon[idx]);
        const [vsx, vsy] = worldToScreen(vwx, vwy, w, h);
        mapCtx.beginPath(); mapCtx.arc(vsx, vsy, 12, 0, Math.PI * 2); mapCtx.fillStyle = 'rgba(59, 130, 246, 0.28)'; mapCtx.fill();
        mapCtx.beginPath(); mapCtx.arc(vsx, vsy, 7, 0, Math.PI * 2); mapCtx.fillStyle = '#ffffff'; mapCtx.fill();
        mapCtx.beginPath(); mapCtx.arc(vsx, vsy, 5, 0, Math.PI * 2); mapCtx.fillStyle = '#2563eb'; mapCtx.fill();
      }
    }

    updateHud();
    drawSpark();
  }

  function drawPin(lat, lon, color, label, w, h) {
    const [wx, wy] = toWorld(lat, lon);
    const [sx, sy] = worldToScreen(wx, wy, w, h);
    mapCtx.beginPath(); mapCtx.arc(sx, sy, 10, 0, Math.PI * 2); mapCtx.fillStyle = color; mapCtx.fill();
    mapCtx.lineWidth = 2; mapCtx.strokeStyle = '#ffffff'; mapCtx.stroke();
    mapCtx.font = 'bold 11px ui-sans-serif, system-ui, sans-serif';
    mapCtx.fillStyle = '#ffffff'; mapCtx.textAlign = 'center'; mapCtx.textBaseline = 'middle';
    mapCtx.fillText(label, sx, sy + 0.5);
  }

  function findHoveredSegment(mx, my) {
    const rect = mapCanvas.getBoundingClientRect();
    const w = rect.width, h = rect.height;
    const tr = TRIPS[activeIdx];
    let best = null, bestDist = 14;
    for (const seg of tr.segments) {
      for (const [lat, lon] of seg.coords) {
        const [wx, wy] = toWorld(lat, lon);
        const [sx, sy] = worldToScreen(wx, wy, w, h);
        const d = Math.hypot(sx - mx, sy - my);
        if (d < bestDist) { bestDist = d; best = seg; }
      }
    }
    return best;
  }

  function selectTrip(idx) {
    activeIdx = idx;
    showAllTrips = false;
    btnAll.classList.remove('active');
    playIdx = 0;
    const n = TRIPS[activeIdx].trace.t.length;
    scrubber.max = String(Math.max(0, n - 1));
    scrubber.value = '0';
    hoveredSeg = null;
    fitActiveRoute();
    drawMap();
  }

  tripSelect.addEventListener('change', () => selectTrip(Number(tripSelect.value)));
  btnAll.addEventListener('click', () => {
    showAllTrips = !showAllTrips;
    btnAll.classList.toggle('active', showAllTrips);
    fitActiveRoute();
    drawMap();
  });
  document.getElementById('btnFit').addEventListener('click', () => { fitActiveRoute(); drawMap(); });
  document.getElementById('btnTheme').addEventListener('click', () => {
    document.documentElement.classList.toggle('light');
    drawMap();
  });
  document.getElementById('zoomIn').addEventListener('click', () => { cam.scale = clampScale(cam.scale * 1.35, cam.scale); drawMap(); });
  document.getElementById('zoomOut').addEventListener('click', () => { cam.scale = clampScale(cam.scale / 1.35, cam.scale); drawMap(); });
  document.getElementById('zoomReset').addEventListener('click', () => {
    fitBounds(BASE.bbox.south, BASE.bbox.north, BASE.bbox.west, BASE.bbox.east, 0.06);
    drawMap();
  });

  mapCanvas.addEventListener('mousedown', (e) => {
    dragging = true;
    dragStart = { x: e.clientX, y: e.clientY, cx: cam.cx, cy: cam.cy };
  });
  window.addEventListener('mouseup', () => { dragging = false; });
  mapCanvas.addEventListener('mousemove', (e) => {
    const rect = mapCanvas.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    if (dragging && dragStart) {
      cam.cx = dragStart.cx - (e.clientX - dragStart.x) / cam.scale;
      cam.cy = dragStart.cy - (e.clientY - dragStart.y) / cam.scale;
      hoverTip.style.display = 'none';
      drawMap();
      return;
    }
    if (!showAllTrips) {
      const seg = findHoveredSegment(mx, my);
      if (seg !== hoveredSeg) { hoveredSeg = seg; drawMap(); }
      if (seg) {
        const [lbl, col] = trafficLabel(seg.traffic_ratio);
        hoverTip.innerHTML =
          `<div style="font-weight:600">${escHtml(seg.road_name || seg.highway_type)}</div>` +
          `<div>${seg.mean_speed_kph.toFixed(1)} / ${seg.speed_limit_kph.toFixed(0)} kph ` +
          `<span style="color:${escHtml(col)};font-weight:600">(${escHtml(lbl)})</span> · grade ${seg.grade_pct.toFixed(2)}%</div>`;
        hoverTip.style.left = Math.min(rect.width - 230, mx + 14) + 'px';
        hoverTip.style.top = Math.max(8, my - 46) + 'px';
        hoverTip.style.display = 'block';
      } else {
        hoverTip.style.display = 'none';
      }
    }
  });
  mapCanvas.addEventListener('mouseleave', () => {
    hoveredSeg = null;
    hoverTip.style.display = 'none';
    drawMap();
  });
  mapCanvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    const rect = mapCanvas.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
    const wxBefore = cam.cx + (mx - rect.width * 0.5) / cam.scale;
    const wyBefore = cam.cy + (my - rect.height * 0.5) / cam.scale;
    cam.scale = clampScale(cam.scale * factor, cam.scale);
    cam.cx = wxBefore - (mx - rect.width * 0.5) / cam.scale;
    cam.cy = wyBefore - (my - rect.height * 0.5) / cam.scale;
    drawMap();
  }, { passive: false });

  scrubber.addEventListener('input', () => {
    playIdx = Number(scrubber.value);
    drawMap();
  });
  btnPlay.addEventListener('click', () => {
    playing = !playing;
    btnPlay.innerHTML = playing ? '&#9208; Pause' : '&#9654; Play';
    lastFrameTs = null;
    if (playing) requestAnimationFrame(tick);
  });
  function tick(ts) {
    if (!playing) return;
    if (lastFrameTs !== null) {
      const dtReal = Math.min(0.1, (ts - lastFrameTs) / 1000);
      const speedMult = Number(playSpeed.value);
      const tr = TRIPS[activeIdx].trace;
      const stepSec = tr.t.length > 1 ? Math.max(0.5, tr.t[1] - tr.t[0]) : 2.0;
      playAccum += (dtReal * speedMult) / stepSec;
      if (playAccum >= 1) {
        const adv = Math.floor(playAccum);
        playAccum -= adv;
        playIdx = (playIdx + adv) % Math.max(1, tr.t.length);
        scrubber.value = String(playIdx);
        drawMap();
      }
    }
    lastFrameTs = ts;
    requestAnimationFrame(tick);
  }

  new ResizeObserver(() => { drawMap(); }).observe(document.getElementById('mapWrap'));
  selectTrip(0);
  </script>
</body>
</html>
"""
