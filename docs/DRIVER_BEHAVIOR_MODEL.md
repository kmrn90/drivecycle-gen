# Driver Behavior & Traffic Model

`drivecycle-gen` anchors driver kinematics and fleet cohorts to three empirical U.S. field datasets instead of regulatory chassis-dyno cycles.

## 1. Source Studies

1. **NHTSA National Traffic Speeds Survey III (DOT HS 812 485, 2015):** Over 12M free-flow (>5 s headway) observations across 677 U.S. sites. Roughly 68-70% of freeway traffic and 56-58% of arterial/collector traffic exceeds posted limits, with 16-20% traveling >10 mph over.
2. **SHRP2 Naturalistic Driving Study (3,500+ drivers):** 99.8% of drivers recorded 10+ mph speeding episodes. Calm vs. aggressive cohorts separate by cruise speed offset, upper-tail acceleration/braking/jerk, and passing frequency.
3. **MDOT / MSU Freeway Speed Evaluations (Savolainen & Gates):** On 70 mph Michigan freeways, 85th-percentile free-flow speeds routinely sit at 75-80+ mph.

## 2. Customer Distribution (25% / 55% / 20%)

Drivers apply road-class additive speed offsets rather than a flat multiplier:

| Parameter (Free-Flow) | Calm (~25%) | Moderate (~55%) | Aggressive (~20%) |
|---|---|---|---|
| Freeway offset (e.g., 70 mph limit) | +0 to +5 mph | +5 to +10 mph | +10 to +17 mph |
| Major arterial offset (45-55 mph) | +0 to +4 mph | +4 to +9 mph | +9 to +14 mph |
| Local / residential offset (25-35 mph) | -1 to +3 mph | +2 to +6 mph | +5 to +10 mph |
| Nominal launch accel (`0-50 kph`) | `1.2-1.5 m/s²` (`1.25` typ.) | `1.9-2.5 m/s²` | `2.8-3.6 m/s²` |
| Peak / merge / passing accel | `1.9-2.3 m/s²` | `2.9-3.6 m/s²` | `4.0-5.0 m/s²` |
| Nominal / peak braking decel | `1.3-1.6` / `2.6 m/s²` | `2.0-2.5` / `3.6 m/s²` | `2.7-3.4` / `4.8 m/s²` |
| Max jerk (`|da/dt|`) | `1.1-1.5 m/s³` (`1.20` typ.) | `2.4-3.2 m/s³` | `3.8-5.0 m/s³` |
| Freeway passing bursts | Rare (`~0.03/km`, `+5 mph`) | Occasional (`~0.10/km`, `+8 mph`) | Frequent (`~0.25/km`, `+10-15 mph`) |
| Cruise speed noise (`σ`) | `0.20 m/s` | `0.45 m/s` | `0.85 m/s` |
| IDM headway (`T`) / jam gap (`s₀`) | `2.15 s` / `3.2 m` (`28 s` lookahead) | `1.30 s` / `2.2 m` | `0.80 s` / `1.6 m` (+ surges) |

## 3. Continuous Latent Sampling

`sample_driver_style()` draws $z \sim \mathcal{N}(0, 1)$ (Calm $z < -0.674$, Moderate $-0.674 \le z \le 0.842$, Aggressive $z > 0.842$) and interpolates all kinematic parameters smoothly with small per-driver jitter so fleet drivers are not identical clones.

## 4. Bottleneck Traffic & Intersection Penalties (`traffic.py`, `routing.py`)

* **Directional Bottlenecks $c(s) \in [0, 1]$:** Regional `BottleneckZone` choke points modulate by weekday AM (`08:00`) / PM (`17:15`) and weekend curves, travel bearing alignment (`0.55-1.0`), and day-to-day variability while keeping uncongested stretches fast.
* **Aperiodic Car-Following Stream:** When $c(s) \ge 0.20$, a `VirtualLeadVehicle` follows a Markov shockwave + Ornstein-Uhlenbeck stream speed (no periodic sine waves). Calm drivers damp minor upstream fluctuations via a `2.15 s` IDM headway and `28 s` lookahead EMA (`~0.30 m/s²` RMS accel); aggressive drivers track tightly (`0.80 s`) with lane-probe surges.
* **Stochastic Signal & Turn Penalties:** Edge-state A* routing and turn kinematics sample right-skewed lognormal delays (`signal_delay_cv = 0.45`, `turn_penalty_cv = 0.40`) distinguishing signalized/unsignalized left, right, and U-turns.
