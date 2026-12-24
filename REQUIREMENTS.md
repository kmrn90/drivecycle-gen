# Signal Contract & Architecture

## 1. Exported Signals

Each trip produces aligned, fixed-step time-series arrays (default `0.05 s` / `20 Hz`, configurable):

| Signal | Unit | Description |
|---|---|---|
| `time` | `s` | Monotonic clock starting at `0.0` |
| `vel` | `m/s` | Vehicle velocity (`>= 0`) |
| `accel` | `m/s^2` | Longitudinal acceleration (`dv/dt`) |
| `grade` | `%` or fraction | Smoothed road grade (`rise / run * 100` by default) |
| `elevation` | `m` | DEM elevation with bridge/tunnel interpolation |
| `ambient_temp` / `battery_temp_c` | `degC` | Ambient temperature and lumped battery thermal state |
| `headwind_mps` / `crosswind_mps` | `m/s` | Route-projected wind components |
| `plugged_in` / `charger_kw` / `refueling` | `0/1` / `kW` / `0/1` | Charging and refueling state (`charger_kw` follows the DC taper/thermal curve in `charging.py`) |
| `on_ferry` | `0/1` | `1` during ferry crossings (present only on ferry trips) |
| `wheel_power_kw` / `aux_power_kw` | `kW` | EPA MY2026 road-load wheel power and HVAC/accessory load |
| `ev_range_rem_mi` / `fuel_range_rem_mi` / `energy_pct` | `mi` / `mi` / `%` | Remaining range and state of charge |

**Formats:** CLI exports `.npz`, `.mat` (including variable-step stitched `full_cycle.mat`), `.csv`, `*_geo.json`, and `schedule.json`. DriveCycle Studio exports `CSV`, `JSON`, and fleet `.zip`.

## 2. Core Modules

- **Routing & elevation (`routing.py`, `elevation.py`):** Cached `OSMnx` street graphs (with stochastic signal/turn penalties) and `OSRM` global routing, paired with `OpenTopoData` DEM elevation and AASHTO grade caps.
- **Kinematics & traffic (`kinematics.py`, `traffic.py`, `expressways.py`):** `calm`, `moderate`, `aggressive`, and `sample`/`mixed` driver styles; curve speed limits; city/hour expressway congestion; optional crashes and roadworks; Markov + OU car-following; kinematic checks (`vel >= 0`, `accel == dv/dt`, bounded jerk/grade).
- **Scheduler & fleets (`scheduler.py`, `personas.py`):** Chronological trip + soak timelines, plug-in cadences, range-triggered charging/fuel stops, overnight hotels, multi-core fleets, and separated `ground_truth` vs. observable fields.
- **Weather (`weather.py`):** NASA POWER historical hourly weather, offline NOAA monthly climatology, optional Open-Meteo archive, `-6.5 degC / 1000 m` lapse rate, cold-soak moderation, and surface friction presets.
- **Reproducibility & licensing:** Deterministic per-scenario seeds; MIT code with bundled data licenses listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
