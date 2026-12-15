# drivecycle-gen

Map-based synthetic drive cycle, road-trip, and multi-day fleet generator (MIT license).

**Results Viewer:** [DriveCycle Studio (GitHub Pages)](https://kmrn90.github.io/drivecycle-gen/) shows precomputed results from the simulator; run `drivecycle-gen ui` locally to simulate your own.

Generates physically consistent `vel(t)`, `accel(t)`, `grade(t)`, `elevation(t)`, `ambient_temp(t)`, `battery_temp_c(t)`, `headwind_mps(t)`, `aux_power_kw(t)`, `wheel_power_kw(t)`, `plugged_in(t)`, `charger_kw(t)`, `refueling(t)`, and remaining range signals from OpenStreetMap road networks, with a CLI and an interactive web UI (**DriveCycle Studio**).

## Key Capabilities

* **Hybrid Map Routing & Elevation:** Cached `OSMnx` street/corridor graphs with stochastic signal and turn penalties plus cached `OSRM` global routing, enriched with USGS 3DEP / SRTM DEM elevation and bridge/tunnel smoothing.
* **Empirical Driver, Curve & Traffic Model:** Grounded in NHTSA, SHRP2, and MDOT/MSU studies with a 25% Calm / 55% Moderate / 20% Aggressive population mix, curvature lateral-accel limits, ETA-aware directional bottlenecks, and aperiodic Markov + Ornstein-Uhlenbeck car-following traffic. See [docs/DRIVER_BEHAVIOR_MODEL.md](docs/DRIVER_BEHAVIOR_MODEL.md).
* **Weather, Wind, Friction & Towing:** Public-domain **NASA POWER** corridor-aware historical weather (plus offline NOAA climatology and optional Open-Meteo), surface friction presets (`dry`, `rain`, `heavy_rain`, `snow`, `ice`, `auto`), headwind/crosswind aerodynamics, cold-soak warm-up idle, and SAE J2807 trailer mass/drag and thermal climb derating.
* **MY2026 EPA Road-Load, Thermal & Stops:** 9 EPA vehicle segments (`BEV`, `PHEV`, `Hybrid`, `ICE`) with speed-dependent propulsion efficiency, dynamic HVAC load, lumped battery pack thermal soak with cold regen derating, real-world charging/fuel station snapping, overnight hotel stops, and home plug-in cadences.
* **DriveCycle Studio, Fleets & Exports:** Interactive MapLibre GL map, address search and draggable pins, synchronized zoom with inline cursor readouts, side-by-side run comparison, Imperial/SI units, multi-core fleet simulation with batch ZIP export, `0-100%` progress with Cancel, and `.npz`, `.mat` (including variable-step stitched `full_cycle.mat`), `.csv`, and `.json` exports.

## Start with a double-click

Download the repository (**Code → Download ZIP**, then unpack it, or `git clone`) and open the launcher for your system:

| System | File |
|---|---|
| macOS | `Launch DriveCycle Studio.command` |
| Windows | `Launch DriveCycle Studio.bat` |
| Linux | `launch.sh` (in most file managers: right-click, **Run as a Program**) |

The first start needs a network connection. It creates `.venv` in the folder, installs the package there with [uv](https://docs.astral.sh/uv/) if you have it and with Python 3.12 or newer and `pip` otherwise, and opens DriveCycle Studio in your browser. This takes a minute or two; later starts take a second or two. To stop it, close its browser tab or window: the app ends about three seconds after its last tab is gone, and a simulation still running is cancelled. A second double-click while it is running opens another tab of the same app.

If macOS blocks a launcher from a downloaded ZIP, allow it under **System Settings → Privacy & Security → Open Anyway**. On Windows, choose **More info → Run anyway**.

## Quickstart (command line)

Run directly from GitHub without cloning (requires [uv](https://docs.astral.sh/uv/)):

```bash
uvx --from git+https://github.com/kmrn90/drivecycle-gen.git drivecycle-gen ui --app
```

Or install from a local checkout (Python 3.12+):

```bash
# Install
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"

# Launch the interactive web UI (live local Python engine)
drivecycle-gen ui

# Single trip (Metro Detroit, winter snow)
drivecycle-gen trip \
  --from 42.5048,-83.1642 --to 42.6685,-83.2285 \
  --datetime 2026-01-15T07:45 --style aggressive --condition snow --map \
  --out outputs/jan_snow_commute

# Road trip (Eisenhower Grade Climb, summer towing)
drivecycle-gen road-trip \
  --region colorado_i70_corridor --from silverthorne_base --to silverthorne_base \
  --stops "eisenhower_tunnel_east:5m:park" --no-plug \
  --datetime 2026-07-18T14:30 --weather denver_heatwave --load-factor 1.9 \
  --segment light_duty_truck --vehicle-type ice --out outputs/eisenhower_heat_tow

# Multi-day fleet (10 drivers, 7 days)
drivecycle-gen fleet --region colorado_i70_corridor --drivers 10 --days 7 --condition auto --out outputs/fleet_10x7d

# Tests
pytest
```

## Web UI: Local vs. GitHub Pages

Running `drivecycle-gen ui` locally attaches the simulator to the page: arbitrary free-map routing anywhere on Earth (OSMnx/OSRM + DEM), custom trips, road trips and fleet runs.

Started this way it runs until you press Ctrl+C. With `--app`, which the launchers use, it stops when its last browser tab is closed, opens the Studio already running instead of a second one, and uses the next free port if 8765 is taken.

The GitHub Pages build (`docs/index.html`, deployed via `.github/workflows/pages.yml`) is a **viewer, not a simulator**. GitHub Pages can only serve files, so the page shows results that the Python simulator produced ahead of time (`docs/demo_data.json`: seven trips and a six-driver fleet), with the interactive map, plots and CSV/JSON export. Changing a setting there does not change a result; there is no Run button, and the box under the settings shows the `drivecycle-gen` command that runs those settings on your machine.

### Keeping the published results in step with the simulator

`docs/demo_data.json` records a fingerprint of the simulator source it was built from. After any change under `src/drivecycle_gen/` (or to the build script), rebuild it and commit the result:

```bash
python scripts/build_demo_data.py
```

The build uses the local `cache/` directory and fetches any route or elevation data it does not have yet from the public OSRM and OpenTopoData services. `python scripts/demo_fingerprint.py --check` reports whether the committed file matches the current source; the test suite runs the same check, and the Pages workflow refuses to publish a file that does not match.

## License & Attribution

* **Code:** [MIT License](LICENSE).
* **Map & Routing Data (fetched at runtime):** [OpenStreetMap](https://www.openstreetmap.org/copyright) (ODbL 1.0), [OSRM](https://project-osrm.org/), [MapLibre GL JS](https://maplibre.org/) / [OpenFreeMap](https://openfreemap.org/), and [Photon](https://photon.komoot.io/) / [Nominatim](https://nominatim.org/).
* **Elevation, Vehicle & Weather Data:** Public-domain USGS 3DEP / SRTM (`OpenTopoData`), U.S. EPA MY2026 Test Car List road-load data, public-domain [NASA POWER](https://power.larc.nasa.gov/) historical climate data, NOAA monthly climate normals (offline fallback), and optional [Open-Meteo](https://open-meteo.com/) historical weather (CC BY 4.0).

See [REQUIREMENTS.md](REQUIREMENTS.md) for the signal contract and specifications.
