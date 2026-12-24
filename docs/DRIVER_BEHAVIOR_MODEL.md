# Driver Behavior & Traffic Model

`drivecycle-gen` calibrates driver kinematics and fleet cohorts to empirical U.S. driving studies.

## 1. Source Studies

1. **NHTSA National Traffic Speeds Survey III (DOT HS 812 485, 2015):** 12M+ free-flow observations across 677 U.S. sites. Roughly 68–70% of freeway traffic and 56–58% of arterial traffic exceed posted limits, with 16–20% over by more than 10 mph.
2. **SHRP2 Naturalistic Driving Study (3,500+ drivers):** Separates calm and aggressive cohorts by cruise offset, acceleration/braking tails, jerk, and passing frequency.
3. **MDOT / MSU Freeway Speed Evaluations (Savolainen & Gates):** 85th-percentile free-flow speeds on 70 mph Michigan freeways sit at 75–80+ mph.

## 2. Driver Distribution (25% / 55% / 20%)

Drivers apply additive, road-class speed offsets rather than flat multipliers:

| Parameter (Free-Flow) | Calm (~25%) | Moderate (~55%) | Aggressive (~20%) |
|---|---|---|---|
| Freeway offset (limits up to 65 mph) | +0 to +5 mph | +5 to +10 mph | +10 to +17 mph |
| Major arterial offset (45–55 mph) | +0 to +4 mph | +4 to +9 mph | +9 to +14 mph |
| Local / residential offset (25–35 mph) | -1 to +3 mph | +2 to +6 mph | +5 to +10 mph |
| Nominal launch accel (`0–50 kph`) | `1.2–1.5 m/s²` (`1.25` typ.) | `1.9–2.5 m/s²` | `2.8–3.6 m/s²` |
| Peak / merge / passing accel | `1.9–2.3 m/s²` | `2.9–3.6 m/s²` | `4.0–5.0 m/s²` |
| Nominal / peak braking decel | `1.3–1.6` / `2.6 m/s²` | `2.0–2.5` / `3.6 m/s²` | `2.7–3.4` / `4.8 m/s²` |
| Max jerk (`|da/dt|`) | `1.1–1.5 m/s³` (`1.20` typ.) | `2.4–3.2 m/s³` | `3.8–5.0 m/s³` |
| Freeway passing bursts | `~0.03/km` (`+5 mph`) | `~0.10/km` (`+8 mph`) | `~0.25/km` (`+10–15 mph`) |
| Cruise speed noise (`σ`) | `0.20 m/s` | `0.45 m/s` | `0.85 m/s` |
| IDM headway (`T`) / jam gap (`s₀`) | `2.15 s` / `3.2 m` (`28 s` lookahead) | `1.30 s` / `2.2 m` | `0.80 s` / `1.6 m` (+ surges) |

Above 65 mph (freeways) and 55 mph (arterials), offsets increase at half the posted-limit increment—giving average speeds of ~74.9 mph at 70 mph, 77.4 mph at 75 mph, and 79.9 mph at 80 mph (matching [MDOT OR 13-009](https://rosap.ntl.bts.gov/view/dot/27845) and [IIHS Utah 80 mph data](https://www.iihs.org/news/detail/average-speeds-increase-after-utah-raises-limit-to-80-mph)). An explicit user cruise speed overrides this cap.

**Speed limits:** Street-map routes read OpenStreetMap `maxspeed` tags. Online OSRM routes recover limits from segment speeds (~99% match on freeway test routes). Untagged roads use class defaults; ramps use 35–55 mph; unrestricted German autobahn uses the 130 km/h advisory speed.

## 3. Continuous Sampling

`sample_driver_style()` draws $z \sim \mathcal{N}(0, 1)$ (Calm $z < -0.674$, Moderate $-0.674 \le z \le 0.842$, Aggressive $z > 0.842$) and smoothly interpolates parameters with small per-driver jitter.

## 4. Traffic, Disruptions & Intersections (`traffic.py`, `expressways.py`, `routing.py`)

- **Expressway congestion (`expressways.py`):** Delay ratio = `(TTI - 1) × hour factor × direction × local factor`.
  - **City TTI:** 101 urban areas from the [2025 Urban Mobility Report](https://static.tti.tamu.edu/tti.tamu.edu/documents/mobility-report-2025.pdf) (`data/city_congestion.csv`), tapering into rural corridors by nearby fuel-station density. Unlisted areas estimate TTI from station density within 30 km (`exp(-3.71 + 0.373 ln N)`), scaled by 1.5× in Europe (fitted to 2025 English motorway delay, [UK DfT CGN0405e](https://www.gov.uk/government/statistical-data-sets/average-speed-delay-and-reliability-of-travel-times-cgn)).
  - **Hour & direction:** Uses the UMR hourly delay/traffic ratio (baseline floor at 35% of peak), plus up to +30% inbound in the morning and outbound in the afternoon.
  - **Local variation:** Log-normal spatial field (`σ = 0.6`, ~4 km correlation) reproduces realistic bottleneck concentration. Delays ≤24% lower free-flow speed; higher delays trigger car-following.
- **Crashes & breakdowns:** Sampled per trip proportional to traffic (1.2 crashes per million vehicle-miles; 5 incidents per crash; [FHWA](https://ops.fhwa.dot.gov/publications/fhwahop13042/appb.htm) / HCM shoulder and capacity-drop defaults, assuming 20% diversion).
- **Roadworks:** Deterministic by location and date (~1 per 200 mi, 125-day duration per [FHWA](https://ops.fhwa.dot.gov/Wz/resources/facts_stats.htm)), capping speed 10 mph below posted (floor 45 mph).
- **Regional bottlenecks:** `BottleneckZone` choke points modulate by weekday AM (`08:00`) / PM (`17:15`) and weekend curves, bearing alignment, and day-to-day noise.
- **Car-following stream:** When congestion $c(s) \ge 0.20$, a `VirtualLeadVehicle` generates an aperiodic Markov shockwave + Ornstein-Uhlenbeck stream speed.
- **Signals & turns:** Edge-state A* routing and turn kinematics apply lognormal delays (`signal_delay_cv = 0.45`, `turn_penalty_cv = 0.40`) across signalized/unsignalized left, right, and U-turns.
