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
| `ambient_temp` | `degC` | Diurnal + lapse-rate ambient temperature along route |
| `plugged_in` / `charger_kw` / `refueling` | `0/1` / `kW` / `0/1` | Charging and refueling state across trips and soaks |
| `wheel_power_kw` / `ev_range_rem_mi` / `fuel_range_rem_mi` / `energy_pct` | `kW` / `mi` / `mi` / `%` | EPA MY2026 road-load power and energy-equivalent range/SOC |

* **Formats:** `.npz`, `.mat` (MATLAB column vectors, including variable-step stitched `full_cycle.mat`), `*_geo.json`, `schedule.json`, and web UI `CSV`/`JSON`.

## 2. Core Layers

* **Hybrid Routing (`routing.py`, `elevation.py`):** Cached `OSMnx` street/corridor graphs with stochastic signal and turn penalties plus cached `OSRM` global routing, enriched with `OpenTopoData` DEM elevation and AASHTO grade caps.
* **Kinematics & Traffic (`kinematics.py`, `traffic.py`):** `calm`, `moderate`, `aggressive`, and `sample` styles with directional bottlenecks, aperiodic Markov + OU car-following, and physical validation checks (`vel >= 0`, `accel == dv/dt`, bounded jerk/grade).
* **Multi-Day Scheduler (`scheduler.py`, `personas.py`):** Chronological trip + parked/soak timelines with wall-clock timestamps, plug-in cadences, range-triggered stops, overnight hotels, and separated `ground_truth` vs. observable fields.
* **Weather & Friction (`weather.py`):** Offline NOAA monthly climatology (or optional Open-Meteo archive), elevation lapse rate (`-6.5 degC / 1000 m`), cold-soak moderation, and surface friction presets.
* **Reproducibility & Licensing:** Deterministic per-scenario seeding; MIT codebase with permissive dependencies and ODbL 1.0 OpenStreetMap attribution.
