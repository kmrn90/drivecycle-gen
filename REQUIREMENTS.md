# Drivecycle & Commute Generator Requirements

## 1. Purpose
Generate physically realistic, reproducible vehicle drive cycles and chronological multi-day commute/road-trip timelines from real-world road maps, along with offline interactive traffic map visualizations.

## 2. Signal & Format Contract
Each generated trip produces aligned time-series arrays:

| Signal | Unit | Description |
|---|---|---|
| `time` | `s` | Monotonic simulation clock starting at `0.0` |
| `vel` | `m/s` | Longitudinal vehicle velocity (`>= 0`) |
| `accel` | `m/s^2` | Longitudinal acceleration, kinematically consistent with `dv/dt` |
| `grade` | `%` (or fraction) | Smoothed road grade (`rise / run * 100` by default; configurable to fraction) |
| `elevation` | `m` | Terrain / DEM elevation profile along route (with tunnel/bridge portal interpolation) |
| `ambient_temp` | `degC` | Ambient air temperature along the trip |
| `plugged_in` / `charger_kw` / `refueling` | `0/1` / `kW` / `0/1` | Charging/refueling state signals across trips and parked soaks |
| `wheel_power_kw` / `ev_range_rem_mi` / `fuel_range_rem_mi` / `energy_pct` | `kW` / `mi` / `mi` / `%` | EPA MY2026 road-load wheel power and energy-equivalent remaining range/SOC |

* **Sampling rates:** Generated with fixed-step integration and deterministic resampling to any target step size (default `0.05 s` / `20 Hz`).
* **Export formats:**
  * `.npz` (compressed NumPy arrays, including `lat`, `lon`, and `speed_limit`).
  * `.mat` (`cyc_time`, `cyc_vel`, `cyc_accel`, `cyc_grade`, `cyc_amb_temp`, plus distance/duration metadata) as standard MATLAB column vectors.
  * `*_geo.json` (curved route segments with simulated speed-vs-limit traffic ratios and GPS playback trace).
  * `schedule.json` manifest describing the chronological sequence of trips and parked/soak windows.

## 3. Map & Routing Layer
* **Hybrid Routing Layer (`OSMnxRouteProvider` + `OSRMRouteProvider`):**
  * Local `OSMnx` road networks (`.graphml`) with stochastic intersection signal delays and directional turn penalties for metro grids and regional corridors, paired with cached `OSRM` global routing for arbitrary intercity and cross-country routes.
  * Automatically uses full `drive` street networks for compact metro regions and compact **Corridor Graphs** (highway backbone + local anchor streets) for multi-state and mountain interstate corridors.
  * Elevation fetched and cached locally via `OpenTopoDataProvider` (USGS 3DEP 10 m DEM with SRTM/ASTER fallbacks), OSM tunnel/bridge portal interpolation, and AASHTO road-class grade caps.
* **Initial Region:** Metro Detroit through Royal Oak, Troy, and Auburn Hills (flat urban/suburban arterial + I-75 / I-696 / M-59 / Woodward corridors).
* **Route features extracted:** Segment length, curved road geometry, road class (`highway` tag), posted speed limit (`maxspeed` with road-class fallbacks), traffic signals / stop signs / intersections, turn deflection angles (for cornering speed reduction), and distance-indexed elevation/grade.
* **Offline caching:** Road graphs, vector basemaps, and elevation profiles are cached on disk so repeated generations run offline and deterministically.

## 4. Longitudinal Driver Kinematics & Traffic Model
* **Driving styles (`calm`, `moderate`, `aggressive`, plus continuous `sample`):** Parameterize road-class speed offsets vs. posted speed limits, target/max acceleration and braking rates, jerk limits, cornering lateral-acceleration comfort limits, multi-anticipative IDM headway/damping, and cruise speed fluctuations.
* **Time-of-day traffic & stop modeling:**
  * Rush-hour speed compression and stochastic stop-and-go highway slowdowns.
  * Intersection stop probabilities (traffic signals, stop signs, turns) with realistic dwell times.
* **Physical validity checks:** Verify kinematic consistency (`vel >= 0`, `accel` matches `dv/dt`, bounded jerk/accel/grade, valid geographic bounds) and compute diagnostic drive-cycle metrics (`distance_km`, `duration_s`, `mean_speed_kph`, `max_speed_kph`, `stop_count`, `stops_per_km`, `idle_share`, `a_rms`, `pke_mps2`, `rpa_mps2`, `grade_min_pct`, `grade_max_pct`).

## 5. Multi-Day Commute, Weekly Behavior & Road-Trip Scheduler
* Generates chronological multi-day / multi-week timelines alternating **Trip Events** and **Parked/Soak Events** with wall-clock timestamps.
* **Parked/Soak metadata:** `start_time`, `duration_s`, `plugged_in`, `charger_kw` (e.g., `0.0`, `1.4`, `7.2`, `50+`), and `ambient_temp_start_c` / `ambient_temp_end_c`.
* **Built-in Weekly Personas:**
  1. `nightly_commuter`: Regular M–F home↔work commute + weekend errands, plugs in nightly at home.
  2. `non_plugger`: Regular urban+highway commute, rarely or never plugs in.
  3. `workplace_plugger`: Charges primarily during weekday work soaks.
  4. `commuter_with_road_trip`: Regular weekday commute plus an occasional longer highway excursion.
  5. `habit_shift`: Multi-week `A -> B -> A` behavior shift and return.
* **Separation of ground truth vs. observable fields:** Scenario manifests keep `ground_truth` metadata (persona ID, origin/destination labels, home/work semantics) cleanly separated from observable time-series signals and dwell/plug-in timestamps.

## 6. Ambient Temperature Model
* Diurnal temperature curve parameterized by season/date and local baseline plus optional elevation lapse rate (`-6.5 degC / 1000 m`), extensible to historical hourly weather archives.

## 7. Reproducibility & Licensing
* Deterministic seeding per scenario so repeated runs produce identical drives.
* MIT-licensed codebase using exclusively permissive open-source dependencies (`MIT`, `BSD`, `Apache-2.0`, `MPL-2.0`) and properly attributed open geospatial data (`© OpenStreetMap contributors`, ODbL 1.0).
