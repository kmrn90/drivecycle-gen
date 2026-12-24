# drivecycle-gen

[![Build & Pages](https://github.com/kmrn90/drivecycle-gen/actions/workflows/pages.yml/badge.svg)](https://github.com/kmrn90/drivecycle-gen/actions/workflows/pages.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776ab.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Sample Results Viewer](https://img.shields.io/badge/demo-results%20viewer-2563eb.svg)](https://kmrn90.github.io/drivecycle-gen/)

Simulates how a car is driven along a real route: speed, road grade, temperature, energy use, and charging or refueling stops. Supports single trips, multi-day road trips, and multi-day fleets.

Use it in your browser with **DriveCycle Studio**, or from the command line.

> **Live site:** [kmrn90.github.io/drivecycle-gen](https://kmrn90.github.io/drivecycle-gen/) is a **read-only viewer of precomputed results** (seven sample trips and a six-driver fleet), not a live simulator. Settings there generate the local command instead of running a simulation. Start DriveCycle Studio locally below to simulate your own routes.

![DriveCycle Studio showing an electric road trip from Detroit to Chicago with a DC fast-charging stop at Benton Harbor, MI](docs/images/drivecycle-studio.png)

<details>
<summary>Preview: 6-driver fleet view</summary>

![DriveCycle Studio fleet view showing six BEV drivers over seven days in the Denver and I-70 corridor](docs/images/drivecycle-studio-fleet.png)

</details>

## What it does

- Routes on OpenStreetMap roads with real elevation.
- Models calm, moderate, and aggressive drivers in location- and hour-dependent traffic.
- Includes MY2026 EPA-based BEV, PHEV, hybrid, and gasoline vehicles across nine sizes, plus custom weight, road load, and battery size (under **Advanced**), and optional towing.
- Accounts for temperature, wind, rain, snow, and ice.
- Plans charging, fuel, and hotel stops at real stations where available.
- Exports `.npz`, `.mat`, CSV, and JSON.

## Start DriveCycle Studio

Download the repository (**Code > Download ZIP**, then unpack it) and double-click the launcher for your system. Requires Python 3.12+ or [uv](https://docs.astral.sh/uv/).

| System | File |
|---|---|
| macOS | `Launch DriveCycle Studio.command` |
| Windows | `Launch DriveCycle Studio.bat` |
| Linux | `launch.sh` (right-click, **Run as a Program**) |

The first launch installs dependencies and takes a minute or two. Closing the last browser tab stops the app.

If macOS blocks the launcher, allow it in **System Settings > Privacy & Security > Open Anyway**. On Windows, select **More info > Run anyway**.

To launch without downloading the repository (requires [uv](https://docs.astral.sh/uv/)):

```bash
uvx --from git+https://github.com/kmrn90/drivecycle-gen.git drivecycle-gen ui --app
```

## Use the command line

Install from a local checkout:

```bash
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"
```

Examples:

```bash
# Open DriveCycle Studio
drivecycle-gen ui

# A winter commute near Detroit
drivecycle-gen trip --from 42.5048,-83.1642 --to 42.6685,-83.2285 \
  --datetime 2026-01-15T07:45 --condition snow --out outputs/commute

# An electric road trip from Detroit to Chicago
drivecycle-gen road-trip --from 42.3314,-83.0458 --to 41.8781,-87.6298 \
  --datetime 2026-07-11T08:30 --vehicle-type bev --out outputs/detroit_chicago

# Ten drivers for a week in Colorado
drivecycle-gen fleet --region colorado_i70_corridor --drivers 10 --days 7 --out outputs/fleet
```

Run any subcommand with `--help` for full options.

## Limits

- Traffic, crashes, and roadworks are simulated, not live data (`--disruptions none` disables crashes and roadworks).
- Station and charger lists are bundled for the US, Canada, and Europe (fuel only for Mexico); elsewhere they are queried online. If a lookup fails, a stop may be synthesized and flagged in the output.
- European charger coverage is near-complete only in Germany and France; elsewhere EV trips may miss existing chargers.
- DC fast-charge stops end at 85% SOC.

## Accuracy

Median energy-use error vs. EPA MY2026 laboratory tests (positive = model uses more energy):

| Cars | City | Highway | US06 (fast driving) |
|---|---|---|---|
| Gasoline | -1.3% | +0.4% | +0.8% |
| Hybrid | +1.7% | +0.7% | +3.9% |
| Electric | +3.8% | +4.9% | not compared |

Gasoline and hybrid models were tuned on City and Highway, making US06 the independent check. See [scripts/validate_epa_cycles.py](scripts/validate_epa_cycles.py) to reproduce.

## Documentation

- [REQUIREMENTS.md](REQUIREMENTS.md) — exported signals, units, and architecture
- [docs/DRIVER_BEHAVIOR_MODEL.md](docs/DRIVER_BEHAVIOR_MODEL.md) — driver behavior, speed limits, and traffic model
- [src/drivecycle_gen/data/README.md](src/drivecycle_gen/data/README.md) — bundled station and charger lists
- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) — bundled data licenses and required notices

## Development

Run tests with `pytest`.

After changing `src/drivecycle_gen/`, rebuild the viewer data with [scripts/build_demo_data.py](scripts/build_demo_data.py) and commit `docs/demo_data.json`:

```bash
python scripts/build_demo_data.py
```

To refresh bundled station lists, run [scripts/build_station_lists.py](scripts/build_station_lists.py), then rebuild `docs/demo_data.json`.

## Citation

```bibtex
@software{drivecycle_gen,
  author = {kmrn90},
  title = {drivecycle-gen: Map-based synthetic vehicle drive cycle, road-trip, and fleet generator},
  year = {2026},
  url = {https://github.com/kmrn90/drivecycle-gen}
}
```

## License

Code: [MIT License](LICENSE). Bundled data licenses and notices: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Runtime map, elevation, and weather services: [OpenStreetMap](https://www.openstreetmap.org/copyright) (ODbL 1.0) via [OSRM](https://project-osrm.org/), [OpenFreeMap](https://openfreemap.org/), [Photon](https://photon.komoot.io/), and [Nominatim](https://nominatim.org/) rendered with [MapLibre](https://maplibre.org/); USGS 3DEP / SRTM via OpenTopoData; U.S. EPA vehicle data; [NASA POWER](https://power.larc.nasa.gov/), NOAA, and optional [Open-Meteo](https://open-meteo.com/) (CC BY 4.0).
