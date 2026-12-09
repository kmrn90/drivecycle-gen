# drivecycle-gen

Map-based synthetic drive cycle and multi-day commute generator (MIT license).

Generates physically consistent `vel(t)`, `accel(t)`, `grade(t)`, and `ambient_temp(t)` drive cycles from real OpenStreetMap road networks, schedules multi-day commutes, errands, parked/charging soaks, and occasional road trips, and renders an offline interactive traffic map viewer.

## Architecture

1. **Map & Routing (`routing.py`, `regions.py`, `elevation.py`):**
   - Pluggable `RouteProvider` interface.
   - `OSMnxRouteProvider` downloads and locally caches OpenStreetMap road graphs (`.graphml`) with speed limits, road classes, traffic signals/stop signs, curved road geometry, turn angles, and optional elevation/grade profiles.
   - `ValhallaRouteProvider` client ready for multi-state routing and native DEM elevation.
   - Built-in **Metro Detroit → Royal Oak → Troy → Auburn Hills** region with real anchor locations along urban/suburban arterial and freeway corridors.
2. **Driver Kinematics & Traffic (`kinematics.py`):**
   - Converts spatial route segments into smooth, physically realistic time-series drive cycles (default `50 ms` / `20 Hz` uniform output, configurable via `--dt`).
   - Parameterized driving styles (`gentle`, `mixed`, `aggressive`) and time-of-day congestion/signal stops.
3. **Weather & Multi-Day Scheduler (`weather.py`, `personas.py`, `scheduler.py`):**
   - Builds deterministic multi-day / multi-week timelines of trips and parked/charging soaks (`nightly_commuter`, `non_plugger`, `workplace_plugger`, `commuter_with_road_trip`, `habit_shift`).
   - Cleanly separates scenario `ground_truth` metadata from observable time-series signals.
4. **Exporters, Offline Map Viewer & CLI (`export.py`, `map_view.py`, `cli.py`):**
   - Exports NumPy `.npz`, MATLAB `.mat`, per-trip route/traffic telemetry `*_geo.json`, and `schedule.json` manifests with built-in kinematic validation and summary metrics.
   - Generates a zero-dependency offline HTML traffic map viewer with pan/zoom, road-segment traffic colors, and animated playback.

## Quickstart

```bash
# 1. Install into a virtual environment
uv venv ~/.venvs/drivecycle-gen --python 3.12
source ~/.venvs/drivecycle-gen/bin/activate
uv pip install -e ".[dev]"

# 2. Cache the Metro Detroit -> Troy -> Auburn Hills map once (requires internet)
drivecycle-gen fetch-map --region metro_detroit_north

# 3. Generate a 7-day commuter schedule (exports .npz, .mat, *_geo.json, and schedule.json)
drivecycle-gen generate --region metro_detroit_north --persona nightly_commuter --days 7 --out outputs/nightly_7d

# 4. Build an offline interactive traffic map viewer HTML
drivecycle-gen map-view outputs/nightly_7d --cache-dir cache

# 5. Run tests
pytest
```

## License & Data Attribution

* **Code:** Released under the [MIT License](LICENSE).
* **Map Data (fetched at runtime, not redistributed in this repository):** Road networks downloaded via `OSMnx` come from [OpenStreetMap](https://www.openstreetmap.org/copyright) under the **ODbL 1.0** license (`© OpenStreetMap contributors`). Generated map views include OpenStreetMap attribution automatically.
* **Elevation Data (optional):** `OpenTopoDataProvider` queries public-domain USGS 3DEP / SRTM elevation datasets.

See [REQUIREMENTS.md](REQUIREMENTS.md) for the full design specification and signal contract.
