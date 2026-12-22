# drivecycle-gen

Map Based synthetic drive cycle, roadtrip, and multi-day fleet generator (MIT license).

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

## Charging and fuel stops

On a road trip the simulator first drives the whole route as a forecast, finds the real stations along it, and then picks each stop among those in reach: by detour, time spent charging, plug, how early the stop is, and how far the trip gets from there. A fast-charge stop ends at 85% and lasts an hour at most. Only where the charger is slow and the next one is far does the driver wait longer, up to four hours. Where no charger beside the route is in reach, one up to 40 km off it is used. A stop you add where the car does not charge (a park stop, say) is planned across: the car charges before it if the next charger after it is far. An EV spends the night at a Level 2 charger, at a hotel where there is one. A plug-in hybrid never stops at a fast charger: it fills up with fuel on the way and charges overnight if there is a hotel with a Level 2 charger. Tesla-only Level 2 chargers are left to Teslas. If an EV's route has no charger in reach, the car runs out, and the page says so.

**Fast-charging speed.** A car draws its peak power only while its battery is fairly empty and warm: about 97% of the peak up to 30%, 77% at half full, 43% at 80% and 28% at 85%. The charger's rating is a second limit. A typical EV takes about half an hour from 10 to 80% at a charger that can keep up with it. The curve is the typical shape among EVs measured by the [US national laboratories](https://www.osti.gov/servlets/purl/3013242) and in road tests, not that of any one model: measured cars take from 16 to 54 minutes for the same charge. A cold battery starts slowly and speeds up as it warms. That matters mostly for the first charge after a night outdoors, because an hour or two on the highway warms the battery. The cold slowdown is fitted to two cars that heat their batteries; an old one without a heater is slower still. The results give each charger's rating and the average power the car drew. Level 2 charging runs at a steady rate.

| Stations | Source |
|---|---|
| Fuel stations in the US, Canada and Mexico | List in the package, from OpenStreetMap |
| Fast and Level 2 chargers in the US and Canada | Lists in the package, from the US Department of Energy's [Alternative Fuel Stations](https://developer.nlr.gov/docs/transportation/alt-fuel-stations-v1/) database |
| Fuel stations, fast and Level 2 chargers in Europe | Lists in the package, from OpenStreetMap |
| Chargers in Germany, France and Switzerland, on top of those | Lists in the package, from the three official charger registers |
| Everywhere else | Live search in OpenStreetMap, through Photon and Overpass |

**Europe.** The fuel list is good. The charger lists are close to complete in Germany and France, where the official registers fill in what OpenStreetMap lacks. In Switzerland the register is still missing some networks, among them MOVE. Everywhere else in Europe the lists are OpenStreetMap alone and have gaps: in the three countries with a register it had only 31 to 39% of the fast-charging places. There a trip may miss chargers that exist, and an EV may be reported as stranded where a real driver would find one. About a fifth of the fast chargers from OpenStreetMap give no power; they get the usual power of their network, or else a cautious 50 kW. The figures are in [src/drivecycle_gen/data/README.md](src/drivecycle_gen/data/README.md).

**Plugs.** The fast-charge plug (`--dc-plug`) means the same car on both sides of the Atlantic:

| Choice | North America | Europe |
|---|---|---|
| `any` (default) | CCS1 and NACS chargers | CCS2 chargers and all Tesla sites |
| `ccs` | CCS1 chargers | CCS2 chargers, and Tesla sites open to all |
| `nacs` | NACS chargers | A Tesla: CCS2 chargers and all Tesla sites |

At a Level 2 charger every car can use Type 2 in Europe, as it can J1772 in North America.

The lists need no network. To bring them up to date, run `python scripts/build_station_lists.py` in a checkout, then rebuild the demo data with `python scripts/build_demo_data.py`. The charger database allows only a few requests a day without a key of your own. Sources, dates and licences are in [src/drivecycle_gen/data/README.md](src/drivecycle_gen/data/README.md); the lists are under the licences of their sources, not the MIT licence of the code. **The Swiss charger lists may not be used commercially** without permission from the Swiss Federal Office of Energy; delete `fast_chargers_ch.npz` and `level2_chargers_ch.npz` for commercial use, and the rest works without them.

When the live search does not answer, or with `--no-overpass`, stops can be made up. They are marked as such in the results.

The built-in regions route on a street map that is downloaded from the OpenStreetMap servers once and then kept. If those servers do not answer, the web UI routes the run with the online routing service instead and says so in the results.

## Ferries, city streets and place search

**Ferries.** Where a route crosses water by ferry, the car is carried: parked on deck and switched off. It uses no fuel or charge on board. The crossing is part of the trip's distance and of the time it takes, but not of the driving time, the daily driving limit, the average speed or the Wh/mi and mpg figures. The results say how far and how long the crossing is, and the exported cycle has an `on_ferry` column on such trips.

**Traffic lights on online routes.** The online routing service names a street once, from one turn to the next, however many cross streets it passes. The simulator places traffic lights at the crossroads along it: about half of them on a suburban arterial, nearly all in a city-centre grid. Around Detroit this gives the same number of lights per trip as the street map there has tagged (144 against 143 over 16 trips). In a city-centre grid the streets also fill up at busy hours. A drive down Manhattan on its avenues averages about 10 mph in the evening rush, 13 at midday and 20 at night.

**Expressway traffic.** Expressways slow down by city, hour and day of the week: most in the afternoon rush, less at midday and on weekend afternoons, hardly at night or in open country. For 101 urban areas the level comes from the Travel Time Index in the [2025 Urban Mobility Report](https://static.tti.tamu.edu/tti.tamu.edu/documents/mobility-report-2025.pdf). Elsewhere in North America and in Europe it is estimated from the number of fuel stations nearby, which is a rough guide: it gives a big city more delay than a small one, but not the difference between two big cities. For Europe the level is set by the [delays measured on English motorways](https://www.gov.uk/government/statistical-data-sets/average-speed-delay-and-reliability-of-travel-times-cgn). In the rest of the world every expressway counts as one near a small town. On an online route, an expressway is a road that hardly anything but ramps joins, or one with an Interstate number. In 288 simulated rush-hour drives through each of nine US cities, the freeway part took this many times as long as on a clear road:

| | Los Angeles | Seattle | Houston | Denver | Atlanta | Nashville | Boston | Salt Lake City | Toledo |
|---|---|---|---|---|---|---|---|---|---|
| Measured | 1.64 | 1.40 | 1.36 | 1.35 | 1.30 | 1.27 | 1.26 | 1.24 | 1.11 |
| Simulated | 1.54 | 1.33 | 1.32 | 1.28 | 1.30 | 1.24 | 1.22 | 1.19 | 1.09 |

**Crashes and roadworks.** A drive can also meet a crash, a breakdown or roadworks on an expressway. They are drawn at typical rates; none is a real event. A queue is as long as the traffic at that hour makes it, so a crash at 3 am costs little. Roadworks lower the speed limit and sometimes close a lane, stay in one place for about four months, and are twice as common in summer as in winter. The results name a delay of five minutes or more. To leave them out, set Crashes & Roadworks to None under Weather & Road, or use `--disruptions none`. The stops of a road trip are planned without knowing about them.

**Driver speed.** A driving style sets how far over the posted limit the driver cruises on a freeway (calm 2.5 mph, moderate 7.5, aggressive 13) and how much faster still for a brief pass (5, 8 and 12.5 mph). An aggressive driver therefore peaks near 90 mph in a 65 zone. Both can be set under Advanced in the web UI, or with `--cruise-over-mph` (-10 to 25) and `--passing-boost-mph` (0 to 20, 0 for none) on `trip`, `road-trip` and `fleet`. Other roads keep their proportion to the freeway figure. In a fleet the two are caps: no driver goes faster than them, and slower drivers keep their own style.

**Place search.** A search for "Monterey, CA" gives the town first and the county of the same name after it, marked as a county. Labels name the state, and the country outside the United States.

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

## Checking the energy model against EPA tests

`scripts/validate_epa_cycles.py` runs the energy model over EPA's city, highway and US06 speed traces with each certified car's own test weight and road load, and compares the result with the fuel economy EPA's laboratory tests measured (unadjusted, not the window-sticker figures). It needs four public EPA files, listed at the top of the script:

```bash
python scripts/validate_epa_cycles.py --test-cars cache/epa/26-testcar.xlsx --traces cache/epa
```

Results for model year 2026 (+ means the model uses more energy than the laboratory measured):

| Cars | Test | Tested setups | Median error | Within 10% |
|---|---|---|---|---|
| Gasoline | City / highway / US06 | 757 / 757 / 165 | -1.3% / +0.4% / +0.8% | 63% / 81% / 84% |
| Hybrid | City / highway / US06 | 123 / 123 / 90 | +1.7% / +0.7% / +3.9% | 75% / 98% / 87% |
| Electric | City / highway | 56 / 56 | +3.8% / +4.9% | 61% / 93% |

Gasoline and hybrid cars are calibrated per vehicle segment, so that each segment's cars, weighted by US sales, match the laboratory on the city and highway tests. A Mustang therefore counts for as much of the midsize segment as it sells. Gasoline engines get an efficiency scale and an idle fuel burn; hybrids get one efficiency scale for city speeds and one for highway speeds. Weighted by sales, over all segments:

| Cars | Test | Average error | Sales within 10% |
|---|---|---|---|
| Gasoline | City / highway / US06 | +0.0% / +0.0% / +0.2% | 83% / 95% / 95% |
| Hybrid | City / highway / US06 | +0.0% / +0.0% / +3.1% | 81% / 100% / 90% |

Add `--sales` with a CSV of US sales by nameplate to repeat the fit; the sales file is not included.

* City and highway were used for the fit, so those averages are not an independent check. US06 was not fitted. When each hybrid nameplate is left out of its own fit, the average error is +2.4% (city) and +0.7% (highway), with 66% and 99% of sales within 10%.
* A segment stands for its typical car. Individual models still differ: a Mustang V8 uses more than the model says, an Accord less. Midsize and large cars vary most. Among hybrids, the truck, midsize SUV and three-row SUV segments vary most in the city: trucks mix car-based models (Maverick) with truck-based ones (Tundra, F-150).
* Some hybrid segments rest on very few models: large cars on one (Crown), minivans and large SUVs on two each.
* Truck-based hybrids are assumed to recover less braking energy (35%, and 48% for the truck segment's mix, against 68% for car-based hybrids). The tests do not show this figure separately. At a steady 25-40 mph, the model's large hybrid SUV uses slightly more fuel than its gasoline version.
* Plug-in hybrids running on fuel use the hybrid calibration but were not part of the fit. The 12 tested use less than the model says: median error +6.1% (city), +7.7% (highway) and +11.2% (US06, 11 cars).
* Makers rarely publish hybrid or heavy-duty shares. Where none was found, a nameplate sold both ways counts as half hybrid, and 62% of Ford, GM and Ram full-size pickup sales count as light-duty. The shares used are listed in `scripts/us_nameplates.py`.
* The city test starts with a cold engine, which the model does not represent in mild weather.
* The comparison covers energy use only, not how realistic the simulated driving is.

## License & Attribution

* **Code:** [MIT License](LICENSE).
* **Bundled station lists:** fuel stations, and chargers in Europe, © OpenStreetMap contributors (ODbL 1.0); chargers in Germany from Bundesnetzagentur.de (CC BY 4.0), in France from the Base nationale des IRVE, transport.data.gouv.fr (Licence Ouverte 2.0), and in Switzerland from the Swiss Federal Office of Energy (commercial use only with its permission); chargers in the US and Canada from the U.S. Department of Energy (DOE)/NLR/ALLIANCE. See [src/drivecycle_gen/data/README.md](src/drivecycle_gen/data/README.md).
* **Map & Routing Data (fetched at runtime):** [OpenStreetMap](https://www.openstreetmap.org/copyright) (ODbL 1.0), [OSRM](https://project-osrm.org/), [MapLibre GL JS](https://maplibre.org/) / [OpenFreeMap](https://openfreemap.org/), and [Photon](https://photon.komoot.io/) / [Nominatim](https://nominatim.org/).
* **Elevation, Vehicle & Weather Data:** Public-domain USGS 3DEP / SRTM (`OpenTopoData`), U.S. EPA MY2026 Test Car List road-load data, public-domain [NASA POWER](https://power.larc.nasa.gov/) historical climate data, NOAA monthly climate normals (offline fallback), and optional [Open-Meteo](https://open-meteo.com/) historical weather (CC BY 4.0).

See [REQUIREMENTS.md](REQUIREMENTS.md) for the signal contract and specifications.
