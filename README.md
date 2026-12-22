# drivecycle-gen

Simulates how a car is driven along a real route: its speed, the road grade, the temperature, the energy it uses, and where it stops to charge or refuel. It can generate a single trip, a road trip of several days, or a week of driving for a whole fleet.

Use it in the browser with DriveCycle Studio, or from the command line. [See sample results](https://kmrn90.github.io/drivecycle-gen/).

## What it does

- Finds routes on OpenStreetMap roads, with real elevation.
- Drives them with a calm, moderate, or aggressive driver, in traffic that depends on the place and the hour.
- Models electric, plug-in hybrid, hybrid, and gasoline vehicles in nine sizes, based on EPA data for model year 2026. Towing is optional.
- Accounts for temperature, wind, rain, snow, and ice.
- Plans charging, fuel, and hotel stops, at real stations where it can find them.
- Exports to NumPy (`.npz`), MATLAB (`.mat`), CSV, and JSON.

## Start DriveCycle Studio

Download the repository (**Code > Download ZIP**, then unpack it) and double-click the file for your system. You need Python 3.12 or newer, or [uv](https://docs.astral.sh/uv/).

| System | File |
|---|---|
| macOS | `Launch DriveCycle Studio.command` |
| Windows | `Launch DriveCycle Studio.bat` |
| Linux | `launch.sh` (right-click, **Run as a Program**) |

The first start downloads what it needs and takes a minute or two. The app then opens in your browser, and it stops when you close its last tab.

If macOS blocks the file, allow it under **System Settings > Privacy & Security > Open Anyway**. On Windows, choose **More info > Run anyway**.

## Use the command line

Install it from a copy of the repository:

```bash
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"
```

Then try one of these:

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

Add `--help` to any command to see its options. [REQUIREMENTS.md](REQUIREMENTS.md) lists the exported signals and their units.

To open the app without downloading the repository:

```bash
uvx --from git+https://github.com/kmrn90/drivecycle-gen.git drivecycle-gen ui --app
```

## Limits

- Traffic, crashes, and roadworks are simulated at typical levels. None of them is live data or a real event. `--disruptions none` turns off the crashes and roadworks.
- Fuel stations and chargers in the US, Canada, and Europe come from lists in the package, as do fuel stations in Mexico. Elsewhere they are looked up online. If the lookup fails, a stop may be made up, and the results say so.
- The European charger lists are close to complete only in Germany and France. In other countries an electric car may be reported as stranded where a real charger exists.
- A fast-charge stop ends at 85%. If no charger is within reach, the car runs out and the results say so.

[How the driver and traffic model works](docs/DRIVER_BEHAVIOR_MODEL.md)

## Accuracy

Median error in energy use against EPA laboratory tests of 2026 cars. A plus sign means the model uses more than the laboratory measured.

| Cars | City | Highway | US06 (fast driving) |
|---|---|---|---|
| Gasoline | -1.3% | +0.4% | +0.8% |
| Hybrid | +1.7% | +0.7% | +3.9% |
| Electric | +3.8% | +4.9% | not compared |

The gasoline and hybrid models were tuned on the city and highway tests, so only US06 is an independent check for them. Individual models can be further off. The comparison covers energy use and does not show how realistic the simulated driving is. To repeat it, see `scripts/validate_epa_cycles.py`.

## Development

Run the tests with `pytest`.

The website only shows saved results. After any change in `src/drivecycle_gen/`, rebuild them and commit `docs/demo_data.json`; the tests fail until you do:

```bash
python scripts/build_demo_data.py
```

To update the station lists, run `python scripts/build_station_lists.py`, then rebuild the saved results.

## License

The code is under the [MIT License](LICENSE). The data is not:

- The bundled station lists keep the licenses of their sources: © OpenStreetMap contributors (ODbL 1.0); U.S. Department of Energy (DOE)/NLR/ALLIANCE; Bundesnetzagentur.de (CC BY 4.0); Base nationale des IRVE, transport.data.gouv.fr (Licence Ouverte 2.0); and the Swiss Federal Office of Energy. [Details](src/drivecycle_gen/data/README.md)
- **The Swiss charger lists may not be used commercially** without permission from the Swiss Federal Office of Energy. For commercial use, delete `fast_chargers_ch.npz` and `level2_chargers_ch.npz` from `src/drivecycle_gen/data/`. Everything else works without them.
- Maps, routes, and place search use [OpenStreetMap](https://www.openstreetmap.org/copyright) data (ODbL 1.0) through [OSRM](https://project-osrm.org/), [OpenFreeMap](https://openfreemap.org/), [Photon](https://photon.komoot.io/), and [Nominatim](https://nominatim.org/), and are shown with [MapLibre](https://maplibre.org/).
- Elevation comes from USGS 3DEP and SRTM through OpenTopoData, and vehicle data from the U.S. EPA. Weather comes from [NASA POWER](https://power.larc.nasa.gov/) and NOAA, or optionally [Open-Meteo](https://open-meteo.com/) (CC BY 4.0).
