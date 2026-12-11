# drivecycle-gen

Map-based synthetic drive cycle, multi-stop road-trip, and multi-day fleet generator (**MIT License**).

Generates physically consistent `vel(t)`, `accel(t)`, `grade(t)`, `elevation(t)`, `ambient_temp(t)`, `plugged_in(t)`, `charger_kw(t)`, `refueling(t)`, `wheel_power_kw(t)`, and energy-equivalent remaining range (`ev_range_rem_mi(t)`, `fuel_range_rem_mi(t)`, `energy_pct(t)`) drive cycles directly from real OpenStreetMap road networks, with an interactive web studio (**DriveCycle Studio**) and CLI.

---

## Features & Architecture

1. **Hybrid Map Routing & DEM Elevation (`routing.py`, `regions.py`, `elevation.py`, `geocoding.py`):**
   - **Local OSMnx Street & Corridor Graphs (`OSMnxRouteProvider`):** Downloads and locally caches OpenStreetMap road networks (`.graphml`) with posted speed limits, road classes, traffic signals/stop signs, tunnel/bridge tags, curved road geometry, and stochastic lognormal signal & directional turn penalties. Uses full street grids for compact metro regions and lightweight **Corridor Graphs** for multi-state and mountain interstates.
   - **Global Cross-Country Routing (`OSRMRouteProvider`):** Routes arbitrary origin/stop/destination pins anywhere on Earth via cached OSRM turn-by-turn geometry, enriched with `OpenTopoDataProvider` (USGS 3DEP 10 m DEM with SRTM/ASTER fallbacks), tunnel/bridge portal interpolation, and AASHTO road-class grade caps.
   - **Built-in Regions:** Metro Detroit → Troy / Auburn Hills (`metro_detroit_north`), Great Lakes Corridors (`great_lakes_corridor`), Denver Front Range & Colorado I-70 / Eisenhower Grade (`colorado_i70_corridor`), and U.S. Cross-Country Interstates (`us_cross_country`).
   - **Cached Place Search (`geocoding.py`):** Address/place autocomplete and reverse-geocoding via Photon with Nominatim fallback and local disk caching.

2. **Real-World Driver Kinematics & Aperiodic Traffic (`kinematics.py`, `traffic.py`, [docs/DRIVER_BEHAVIOR_MODEL.md](docs/DRIVER_BEHAVIOR_MODEL.md)):**
   - Grounded in empirical U.S. field studies (**NHTSA National Traffic Speeds Survey III**, **SHRP2 Naturalistic Driving Study**, and **MDOT/MSU freeway speed evaluations**).
   - Road-class additive speed offsets (freeway, major arterial, local), freeway passing bursts, and continuous latent aggressiveness sampling across a **25% Calm / 55% Moderate / 20% Aggressive** customer mix.
   - **Aperiodic Rush-Hour Traffic & Multi-Anticipative Car-Following:** Directional spatial bottlenecks drive a Markov shockwave + Ornstein-Uhlenbeck virtual lead-vehicle stream (no artificial periodic sine waves). **Calm** drivers use a `2.15 s` IDM headway and `28 s` multi-car lookahead EMA to damp traffic fluctuations smoothly, while **Aggressive** drivers close to tight `0.80 s` headways with impatient lane-probe surges.

3. **Weather, Road Friction, Towing & Real-World Stations (`weather.py`, `stations.py`, `scheduler.py`):**
   - Date-driven NOAA monthly climatology (with elevation lapse rate and sub-freezing cold-soak warm-up moderation) plus optional historical hourly lookup via Open-Meteo (`--weather open-meteo`).
   - Empirical surface friction conditions (`dry μ=0.85`, `rain μ=0.62`, `heavy_rain μ=0.48`, `snow μ=0.32`, `ice μ=0.18`, or temperature-aware `auto`) plus seasonal weekend ski/vacation corridor surges and **summer vs. winter towing thermal/altitude climb derating** with stochastic fleet spread.
   - Real-world charging & refueling station snapping (`StationFinder` via cached OSM Overpass + curated interstate plazas) for multi-stop routes (`--stops "loc[:dwell[:mode]]"`, `0m` pass-through vias, `--route-file`), automatic intermediate DC fast charge / fuel stops (BEV 20–50 mi buffer; ICE/Hybrid 200–300 mi), overnight hotel stops (`--max-drive-hours`), and home plug-in cadences (`every_day`, `every_other_day`, `every_3_days`, `workplace`, `never`).

4. **MY2026 EPA Road-Load Vehicle Model & Stitched Exports (`vehicle.py`, `export.py`):**
   - 9 vehicle segments (`compact_car` through `light_duty_truck`) calibrated from public-domain U.S. EPA Model Year 2026 Test Car List road-load coefficients (`ETW`, `A`, `B`, `C`), speed-dependent propulsion efficiency (`BEV`, `PHEV`, `Hybrid`, `ICE`), ambient HVAC/aux draw, BEV/PHEV top-of-charge regen cutoff (`>= 90%`), and Hybrid `45 kW` + rolling 60-second `0.5 kWh` regen energy cap.
   - Remaining range (`ev_range_rem_mi`, `fuel_range_rem_mi`) tracks **true energy-equivalent rated range** (`remaining_energy / nominal_wh_mi`) monotonically without artificial rolling-window swings; the UI intentionally reports range and cycle dynamics rather than certified fuel-economy ratings.
   - Exports per-trip `.npz` / `.mat` / `_geo.json` and variable-step stitched continuous `full_cycle.npz` / `full_cycle.mat` (`0.05 s` driving, `60 s` parked soaks via `--soak-dt`).

5. **DriveCycle Studio Web UI & GitHub Pages Demo (`web.py`, `progress.py`, `docs/index.html`):**
   - Interactive **MapLibre GL + OpenFreeMap** map (with automatic offline canvas fallback), address autocomplete, click/right-click map placement, and draggable A / Stop / B pins.
   - Synchronized **Speed / Elevation** and **Range & Energy / Wheel Power** plots with drag-to-zoom, scroll-wheel zoom, Distance/Time X-axis, Imperial/SI + independent Speed Unit switcher, and **inline cursor value callouts** with live hover inspection.
   - Non-blocking background simulation jobs (`/api/jobs`) with a live **0–100% progress bar**, stage readouts, and instant **Cancel** / **Re-run** support when changing inputs rapidly.
   - Static **GitHub Pages** deployment (`.github/workflows/pages.yml`) ships pre-computed real OSM/DEM presets with client-side physics re-synthesis, interactive plots, CSV/JSON export, and copyable CLI commands.

---

## Quickstart

```bash
# 1. Install into a virtual environment
uv venv ~/.venvs/drivecycle-gen --python 3.12
source ~/.venvs/drivecycle-gen/bin/activate
uv pip install -e ".[dev]"

# 2. Launch DriveCycle Studio locally (live Python routing & simulation engine)
drivecycle-gen ui

# 3. Cache the Metro Detroit -> Troy -> Auburn Hills map once (requires internet)
drivecycle-gen fetch-map --region metro_detroit_north

# 4. Generate a single trip with weather friction & cold-soak modeling
drivecycle-gen trip \
  --from 42.5048,-83.1642 --to 42.6685,-83.2285 \
  --datetime 2026-01-15T07:45 --style aggressive --condition snow --map \
  --out outputs/jan_snow_commute

# 5. Generate an Eisenhower Grade Climb or Denver -> Vail road trip
drivecycle-gen road-trip \
  --from silverthorne_base --to silverthorne_base \
  --stops "eisenhower_tunnel_east:5m:park" --region colorado_i70_corridor \
  --no-plug --datetime 2026-07-18T14:30 --style moderate \
  --weather denver_heatwave --condition dry --load-factor 1.9 \
  --segment light_duty_truck --vehicle-type ice --map \
  --out outputs/eisenhower_heat_tow

# 6. Generate a cross-country multi-day road trip (OSRM + DEM + auto DC fast & hotel stops)
drivecycle-gen road-trip \
  --region us_cross_country --from downtown_detroit --to los_angeles \
  --stops "denver_downtown:600m:hotel" --segment midsize_suv --vehicle-type bev \
  --ev-range-mi 290 --datetime 2026-07-11T08:00 --out outputs/detroit_la_bev

# 7. Generate a multi-driver customer fleet (25/55/20% behavior mix + charging & refueling stops)
drivecycle-gen fleet --region colorado_i70_corridor --drivers 10 --days 7 --condition auto --out outputs/fleet_10x7d

# 8. Run tests
pytest
```

### DriveCycle Studio: Local Live Engine vs. GitHub Pages Demo

| Capability | Local (`drivecycle-gen ui`) | Static GitHub Pages (`docs/index.html`) |
| :--- | :--- | :--- |
| Pre-built OSM / DEM scenarios (Eisenhower, Denver→Vail, Detroit→Chicago, Detroit→LA, Rush Hour, 6-Driver Fleet) | Full | Full |
| Interactive MapLibre GL map, synchronized zoom, inline cursor value callouts, Imperial/SI units, CSV/JSON export | Full | Full |
| Changing style, weather, towing load, or vehicle type on loaded presets | Live Python synthesis (`0–100%` progress + Cancel) | Instant client-side physics re-synthesis |
| Arbitrary click/drag A→B routing anywhere on Earth (OSMnx / OSRM + DEM) & custom fleets | Full | Generates copyable CLI command for local execution |

> **GitHub Pages Deployment Note:** The workflow in `.github/workflows/pages.yml` skips gracefully while the repository is private on GitHub Free and automatically enables & deploys `docs/` as soon as the repository is made public (or triggered manually on GitHub Pro).

---

## License & Data Attribution

* **Code:** Released under the [MIT License](LICENSE).
* **Map Data & Basemaps (fetched at runtime, not redistributed in this repository):**
  * Road networks via `OSMnx` and routing via public [OSRM](https://project-osrm.org/) come from [OpenStreetMap](https://www.openstreetmap.org/copyright) under **ODbL 1.0** (`© OpenStreetMap contributors`).
  * Interactive web basemaps render with [MapLibre GL JS](https://maplibre.org/) (BSD-3-Clause) and [OpenFreeMap](https://openfreemap.org/) / OpenMapTiles vector styles.
  * Optional place autocomplete uses [Photon](https://photon.komoot.io/) / [Nominatim](https://nominatim.org/) (`© OpenStreetMap contributors`).
* **Elevation Data (optional):** `OpenTopoDataProvider` queries public-domain USGS 3DEP / SRTM / ASTER elevation datasets.
* **Vehicle Road-Load Coefficients:** Segment statistics in `vehicle.py` are derived from the public-domain U.S. EPA Model Year 2026 Test Car List Data (`epa.gov`).
* **Historical Weather Data (optional `--weather open-meteo`):** Queries the [Open-Meteo](https://open-meteo.com/) Archive API (CC BY 4.0; free tier is non-commercial). Default `--weather climatology` runs 100% offline from NOAA monthly climate normals.

See [REQUIREMENTS.md](REQUIREMENTS.md) and [docs/DRIVER_BEHAVIOR_MODEL.md](docs/DRIVER_BEHAVIOR_MODEL.md) for full specifications.
