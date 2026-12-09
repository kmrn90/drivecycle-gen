# drivecycle-gen

Map-based synthetic drive cycle and multi-day commute generator (MIT license).

Generates physically consistent `vel(t)`, `accel(t)`, `grade(t)`, and `ambient_temp(t)` drive cycles from real OpenStreetMap road networks, schedules multi-day commutes, errands, parked/charging soaks, and occasional road trips, and renders an offline interactive traffic map viewer.

## Architecture

1. **Map & Routing (`routing.py`, `regions.py`, `elevation.py`):**
   - Pluggable `RouteProvider` interface.
   - `OSMnxRouteProvider` downloads and locally caches OpenStreetMap road graphs (`.graphml`) with speed limits, road classes, traffic signals/stop signs, curved road geometry, turn angles, and optional elevation/grade profiles.
   - `ValhallaRouteProvider` connects to a public or self-hosted Valhalla server (`/route`, `/trace_attributes`, `/height`) with local JSON route caching for multi-state commutes and interstate road trips with real DEM elevation profiles.
   - Built-in **Metro Detroit → Royal Oak → Troy → Auburn Hills** (`metro_detroit_north`), **Great Lakes Road-Trip Corridors** (`great_lakes_corridor`: Detroit ↔ Chicago & Detroit ↔ Traverse City), and **Denver Front Range & I-70 Rocky Mountain Corridor** (`colorado_i70_corridor`: Denver Metro + Ike Gauntlet & Vail Pass) regions.
2. **Real-World Driver Kinematics & Traffic (`kinematics.py`, `traffic.py`, [docs/DRIVER_BEHAVIOR_MODEL.md](docs/DRIVER_BEHAVIOR_MODEL.md)):**
   - Grounded in empirical U.S. field studies (**NHTSA National Traffic Speeds Survey III**, **SHRP2 Naturalistic Driving Study**, and **MDOT/MSU freeway speed evaluations**) rather than legacy chassis-dyno test cycles.
   - Uses **road-class additive speed offsets** (freeway, major arterial, local), freeway passing bursts, and continuous latent driver sampling across a **25% Calm / 55% Moderate / 20% Aggressive** population mix.
   - Combines **directional spatial bottlenecks** (interchanges, merges, dense corridors with smooth weekday AM/PM and weekend curves) with a **virtual lead-vehicle IDM car-following** stream for realistic stop-and-go accordion waves while keeping uncongested stretches fast.
3. **Date-Driven Ambient Weather & Multi-Day Scheduler (`weather.py`, `personas.py`, `scheduler.py`):**
   - Automatically maps any calendar date and time of day to Detroit NOAA monthly climatology normals (plus diurnal swing, multi-day synoptic fronts, and elevation lapse rate), with optional historical hourly lookup via Open-Meteo (`--weather open-meteo`).
   - Builds deterministic multi-day / multi-week timelines of trips and parked/charging soaks (`nightly_commuter`, `non_plugger`, `workplace_plugger`, `commuter_with_road_trip`, `habit_shift`).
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

# 3. Generate a single point-to-point trip (anchor IDs or 'lat,lon', any date/time, optional map)
drivecycle-gen trip \
  --from 42.5048,-83.1642 --to 42.6685,-83.2285 \
  --datetime 2026-01-15T07:45 --style aggressive --map \
  --out outputs/jan_commute

# 4. Generate an Ike Gauntlet climb/descent or interstate road trip via Valhalla (with real DEM + tunnel correction)
drivecycle-gen road-trip \
  --from silverthorne_base --stops eisenhower_tunnel_east --to silverthorne_base \
  --region colorado_i70_corridor --datetime 2026-07-15T11:00 \
  --style moderate --load-factor 1.8 --stop-min 5 --no-plug --map \
  --out outputs/ike_gauntlet

# 5. Generate a multi-driver customer fleet (25/55/20% behavior mix + charging & refueling stops)
drivecycle-gen fleet --region metro_detroit_north --drivers 10 --days 7 --out outputs/fleet_10x7d

# 6. Generate a single-driver 7-day commuter schedule
drivecycle-gen generate --region metro_detroit_north --persona nightly_commuter --days 7 --out outputs/nightly_7d

# 7. Build an offline interactive traffic map viewer HTML
drivecycle-gen map-view outputs/nightly_7d --cache-dir cache

# 8. Run tests
pytest
```

## License & Data Attribution

* **Code:** Released under the [MIT License](LICENSE).
* **Map Data (fetched at runtime, not redistributed in this repository):** Road networks downloaded via `OSMnx` come from [OpenStreetMap](https://www.openstreetmap.org/copyright) under the **ODbL 1.0** license (`© OpenStreetMap contributors`). Generated map views include OpenStreetMap attribution automatically.
* **Elevation Data (optional):** `OpenTopoDataProvider` queries public-domain USGS 3DEP / SRTM elevation datasets.
* **Historical Weather Data (optional `--weather open-meteo`):** Queries the [Open-Meteo](https://open-meteo.com/) Archive API (CC BY 4.0; free tier is non-commercial). Default `--weather climatology` runs 100% offline from NOAA monthly climate normals.

See [REQUIREMENTS.md](REQUIREMENTS.md) and [docs/DRIVER_BEHAVIOR_MODEL.md](docs/DRIVER_BEHAVIOR_MODEL.md) for full specifications.
