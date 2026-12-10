# drivecycle-gen

Map-based synthetic drive cycle and multi-day commute generator (MIT license).

Generates physically consistent `vel(t)`, `accel(t)`, `grade(t)`, `elevation(t)`, `ambient_temp(t)`, `plugged_in(t)`, `charger_kw(t)`, `refueling(t)`, and EPA road-load energy/range drive cycles from real OpenStreetMap road networks, schedules multi-day commutes, errands, overnight charging, and range-planned road trips, and renders an offline interactive traffic map viewer.

## Architecture

1. **Map & Routing (`routing.py`, `regions.py`, `elevation.py`):**
   - `OSMnxRouteProvider` downloads and locally caches OpenStreetMap road graphs (`.graphml`) with speed limits, road classes, traffic signals/stop signs, tunnel/bridge tags, curved road geometry, and stochastic turn- & signal-penalized A* routing — automatically using compact **Corridor Graphs** for multi-state and mountain interstate corridors.
   - `OSRMRouteProvider` (`--router osrm`, or automatic via `--router auto` on `us_cross_country` / out-of-region coordinates) fetches cached turn-by-turn road geometry for **arbitrary cross-country or global routes** in ~1–2 seconds and enriches them with `OpenTopoDataProvider` (USGS 3DEP 10 m DEM with SRTM 90 m fallback), tunnel/bridge portal interpolation, and AASHTO grade caps.
   - Built-in **Metro Detroit → Auburn Hills** (`metro_detroit_north`), **Great Lakes Corridors** (`great_lakes_corridor`), **Denver & Colorado I-70 Corridor** (`colorado_i70_corridor`), and **U.S. Cross-Country Interstates** (`us_cross_country`) regions.
2. **Real-World Driver Kinematics & Traffic (`kinematics.py`, `traffic.py`, [docs/DRIVER_BEHAVIOR_MODEL.md](docs/DRIVER_BEHAVIOR_MODEL.md)):**
   - Grounded in empirical U.S. field studies (**NHTSA National Traffic Speeds Survey III**, **SHRP2 Naturalistic Driving Study**, and **MDOT/MSU freeway speed evaluations**).
   - Uses **road-class additive speed offsets** (freeway, major arterial, local), freeway passing bursts, and continuous latent driver sampling across a **25% Calm / 55% Moderate / 20% Aggressive** population mix.
   - Combines **directional spatial bottlenecks** (interchanges, merges, dense corridors with smooth weekday AM/PM and weekend curves) with a **virtual lead-vehicle IDM car-following** stream for realistic stop-and-go accordion waves while keeping uncongested stretches fast.
3. **Weather, Road-Surface Friction, Seasonal Traffic & Real-World Stations (`weather.py`, `traffic.py`, `stations.py`, `scheduler.py`):**
   - Date-driven NOAA monthly climatology (Metro Detroit & Mile-High Denver normals), elevation lapse rate, sub-freezing cold-soak warm-up moderation, and optional historical hourly lookup via Open-Meteo (`--weather open-meteo`).
   - Empirical road-surface weather & friction conditions (`dry μ=0.85`, `rain μ=0.62`, `heavy_rain μ=0.48`, `snow μ=0.32`, `ice μ=0.18`, or temperature-aware `auto`) bounding acceleration, braking, cornering, speed, IDM headway, and steep-grade traction — plus seasonal weekend ski/vacation corridor surges.
   - Real-world charging & refueling station snapping (`StationFinder` querying OSM Overpass with local caching + curated interstate plazas) for **multi-stop routes** (`--stops "loc[:dwell[:mode]]"`, `0m` pass-through via-points, `--route-file`), hybrid auto charging/refueling stops *between* manual stops (BEV 20–50 mi buffer; ICE/Hybrid 200–300 mi), automatic **multi-day overnight hotel stops** (`--max-drive-hours`, with Level 2 overnight hotel charging), and multi-day cadence-based overnight home charging (`every_day`, `every_other_day`, `every_3_days`, `workplace`, `never`).
4. **MY2026 EPA Road-Load Vehicle Model & Stitched Continuous Exports (`vehicle.py`, `export.py`):**
   - 9 vehicle segments (`compact_car` through `light_duty_truck`) calibrated from the public-domain U.S. EPA Model Year 2026 Test Car List (median & spread of `ETW`, `A`, `B`, `C`), speed-dependent propulsion efficiency (`BEV`, `PHEV`, `Hybrid`, `ICE`), ambient HVAC/aux draw, BEV/PHEV top-of-charge regen cutoff (`>= 90%`), and Hybrid `45 kW` + rolling 60-second `0.5 kWh` regen energy cap.
   - Exports per-trip `.npz` / `.mat` / `_geo.json` PLUS variable-step stitched continuous `full_cycle.npz` / `full_cycle.mat` (`0.05 s` driving, `60 s` overnight/parked soaks via `--soak-dt`) with `elevation`, `plugged_in`, `charger_kw`, `refueling`, `wheel_power_kw`, `est_range_mi`, and `energy_pct`.
5. **Interactive Web Studio, GitHub Pages Demo & CLI (`web.py`, `docs/index.html`, `map_view.py`, `cli.py`):**
   - Launch `drivecycle-gen ui` locally for a zero-dependency interactive web studio to configure settings, run single trips, road trips with station snapping, and multi-day fleets, visualize live traffic/elevation telemetry, and export CSV/JSON.
   - Automatically deploys to **GitHub Pages** (`docs/index.html` + `.github/workflows/pages.yml`) as an interactive static demo with client-side weather/friction/load/style physics re-synthesis and live CLI command generation.
   - Exports NumPy `.npz`, MATLAB `.mat`, per-trip route/traffic telemetry `*_geo.json`, and `schedule.json` manifests with built-in kinematic validation and summary metrics.

## Quickstart

```bash
# 1. Install into a virtual environment
uv venv ~/.venvs/drivecycle-gen --python 3.12
source ~/.venvs/drivecycle-gen/bin/activate
uv pip install -e ".[dev]"

# 2. Launch the interactive DriveCycle Studio web UI
drivecycle-gen ui

# 3. Cache the Metro Detroit -> Troy -> Auburn Hills map once (requires internet)
drivecycle-gen fetch-map --region metro_detroit_north

# 4. Generate a single trip with weather friction & cold-soak modeling
drivecycle-gen trip \
  --from 42.5048,-83.1642 --to 42.6685,-83.2285 \
  --datetime 2026-01-15T07:45 --style aggressive --condition snow --map \
  --out outputs/jan_snow_commute

# 5. Generate an Eisenhower Grade Climb or Denver -> Vail road trip with automatic real-world station snapping
drivecycle-gen road-trip \
  --from denver_downtown --to vail_village --region colorado_i70_corridor \
  --auto-stops-km 95 --refuel-stops --datetime 2026-01-24T07:30 \
  --style moderate --condition snow --load-factor 1.5 --map \
  --out outputs/denver_vail_winter

# 6. Generate a multi-driver customer fleet (25/55/20% behavior mix + charging & refueling stops)
drivecycle-gen fleet --region colorado_i70_corridor --drivers 10 --days 7 --condition auto --out outputs/fleet_10x7d

# 7. Run tests
pytest
```

## License & Data Attribution

* **Code:** Released under the [MIT License](LICENSE).
* **Map Data (fetched at runtime, not redistributed in this repository):** Road networks downloaded via `OSMnx` come from [OpenStreetMap](https://www.openstreetmap.org/copyright) under the **ODbL 1.0** license (`© OpenStreetMap contributors`). Generated map views include OpenStreetMap attribution automatically.
* **Elevation Data (optional):** `OpenTopoDataProvider` queries public-domain USGS 3DEP / SRTM elevation datasets.
* **Vehicle Road-Load Coefficients:** Segment statistics in `vehicle.py` are derived from the public-domain U.S. EPA Model Year 2026 Test Car List Data (`epa.gov`).
* **Historical Weather Data (optional `--weather open-meteo`):** Queries the [Open-Meteo](https://open-meteo.com/) Archive API (CC BY 4.0; free tier is non-commercial). Default `--weather climatology` runs 100% offline from NOAA monthly climate normals.

See [REQUIREMENTS.md](REQUIREMENTS.md) and [docs/DRIVER_BEHAVIOR_MODEL.md](docs/DRIVER_BEHAVIOR_MODEL.md) for full specifications.
