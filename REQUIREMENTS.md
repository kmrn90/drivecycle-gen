# Requirements & Signal Contract

## 1. Signal & Export Contract

Each trip outputs aligned, fixed-step time-series arrays (default `0.05 s` / `20 Hz`, configurable):

| Signal | Unit | Description |
|---|---|---|
| `time` | `s` | Monotonic simulation clock starting at `0.0` |
| `vel` | `m/s` | Longitudinal vehicle velocity (`>= 0`) |
| `accel` | `m/s^2` | Longitudinal acceleration consistent with `dv/dt` |
| `grade` | `%` or fraction | Smoothed road grade (`rise / run * 100` default) |
| `elevation` | `m` | DEM elevation with tunnel/bridge portal interpolation |
| `ambient_temp` / `battery_temp_c` | `degC` | Ambient air temperature and lumped battery pack thermal state |
| `headwind_mps` / `crosswind_mps` | `m/s` | Route-projected aerodynamic headwind and crosswind components |
| `plugged_in` / `charger_kw` / `refueling` | `0/1` / `kW` / `0/1` | Charging and refueling state across trips and soaks. `charger_kw` is the power drawn: in a DC fast charge it follows the battery's level and temperature (`charging.py`) |
| `on_ferry` | `0/1` | Only on trips with a ferry crossing: 1 while the car is carried, parked and switched off |
| `wheel_power_kw` / `aux_power_kw` | `kW` | EPA MY2026 road-load wheel power and dynamic HVAC/accessory load |
| `ev_range_rem_mi` / `fuel_range_rem_mi` / `energy_pct` | `mi` / `mi` / `%` | Energy-equivalent remaining range and state of charge |

* **Formats:** CLI `.npz`, `.mat` (MATLAB column vectors, including variable-step stitched `full_cycle.mat`), `.csv`, `*_geo.json`, `schedule.json`, and web UI `CSV`/`JSON`/fleet `.zip` exports.

## 2. Core Layers

* **Hybrid Routing (`routing.py`, `elevation.py`):** Cached `OSMnx` street/corridor graphs with stochastic signal and turn penalties plus cached `OSRM` global routing, enriched with `OpenTopoData` DEM elevation and AASHTO grade caps.
* **Kinematics & Traffic (`kinematics.py`, `traffic.py`, `expressways.py`):** `calm`, `moderate`, `aggressive`, and `sample`/`mixed` styles with curvature lateral-accel limits, ETA-aware directional bottlenecks, expressway congestion by city and hour, simulated crashes and roadworks (optional), aperiodic Markov + OU car-following, and physical validation checks (`vel >= 0`, `accel == dv/dt`, bounded jerk/grade).
* **Multi-Day Scheduler (`scheduler.py`, `personas.py`):** Chronological trip + parked/soak timelines with wall-clock timestamps, plug-in cadences, range-triggered stops, overnight hotels, multi-core fleets, and separated `ground_truth` vs. observable fields.
* **Weather & Friction (`weather.py`):** Public-domain NASA POWER historical hourly weather, offline NOAA monthly climatology, optional Open-Meteo archive, elevation lapse rate (`-6.5 degC / 1000 m`), cold-soak moderation, and surface friction presets.
* **Reproducibility & Licensing:** Deterministic per-scenario seeding; MIT codebase with permissive dependencies and ODbL 1.0 OpenStreetMap attribution.
