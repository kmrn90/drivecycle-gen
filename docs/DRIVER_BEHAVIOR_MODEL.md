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
| Freeway offset (limits up to 65 mph) | +0 to +5 mph | +5 to +10 mph | +10 to +17 mph |
| Major arterial offset (45-55 mph) | +0 to +4 mph | +4 to +9 mph | +9 to +14 mph |
| Local / residential offset (25-35 mph) | -1 to +3 mph | +2 to +6 mph | +5 to +10 mph |
| Nominal launch accel (`0-50 kph`) | `1.2-1.5 m/s²` (`1.25` typ.) | `1.9-2.5 m/s²` | `2.8-3.6 m/s²` |
| Peak / merge / passing accel | `1.9-2.3 m/s²` | `2.9-3.6 m/s²` | `4.0-5.0 m/s²` |
| Nominal / peak braking decel | `1.3-1.6` / `2.6 m/s²` | `2.0-2.5` / `3.6 m/s²` | `2.7-3.4` / `4.8 m/s²` |
| Max jerk (`|da/dt|`) | `1.1-1.5 m/s³` (`1.20` typ.) | `2.4-3.2 m/s³` | `3.8-5.0 m/s³` |
| Freeway passing bursts | Rare (`~0.03/km`, `+5 mph`) | Occasional (`~0.10/km`, `+8 mph`) | Frequent (`~0.25/km`, `+10-15 mph`) |
| Cruise speed noise (`σ`) | `0.20 m/s` | `0.45 m/s` | `0.85 m/s` |
| IDM headway (`T`) / jam gap (`s₀`) | `2.15 s` / `3.2 m` (`28 s` lookahead) | `1.30 s` / `2.2 m` | `0.80 s` / `1.6 m` (+ surges) |

Above a limit of 65 mph on freeways, and 55 mph on arterials, drivers go only half as much faster as the limit rises. The average driver then does 74.9 mph where 70 is posted, 77.4 at 75 and 79.9 at 80. Cars were measured at 73.4 mph on average at 82 sites where 70 is posted ([Michigan DOT, OR 13-009](https://rosap.ntl.bts.gov/view/dot/27845), tables 37 to 39) and at 78 mph where 80 is ([Utah, IIHS](https://www.iihs.org/news/detail/average-speeds-increase-after-utah-raises-limit-to-80-mph)). A cruising speed set by the user holds at any limit.

**Speed limits.** Street-map routes use the limits tagged in OpenStreetMap. For online routes the routing service does not give the limit, but it drives every short piece of road at 80% of it, which gives the limit back. On 30 test routes this matched the tagged limit on 99% of 1,470 freeway miles. Roads with no limit on the map get a usual one for their class, and ramps a limit of 35 to 55 mph. Where Germany has no limit, the advised 130 km/h is used.

## 3. Continuous Latent Sampling

`sample_driver_style()` draws $z \sim \mathcal{N}(0, 1)$ (Calm $z < -0.674$, Moderate $-0.674 \le z \le 0.842$, Aggressive $z > 0.842$) and interpolates all kinematic parameters smoothly with small per-driver jitter so fleet drivers are not identical clones.

## 4. Bottleneck Traffic & Intersection Penalties (`traffic.py`, `expressways.py`, `routing.py`)

* **Expressways, regular congestion (`expressways.py`):** delay per free-flow time = (Travel Time Index of the city − 1) × hour factor × direction × fixed local pattern.
  * City: 101 urban areas of the [2025 Urban Mobility Report](https://static.tti.tamu.edu/tti.tamu.edu/documents/mobility-report-2025.pdf) in `data/city_congestion.csv`, faded into open country by the fuel stations within 10 km. Unlisted places use `exp(-3.71 + 0.373 ln N)`, with `N` the fuel stations within 30 km. Fitted to the 101 areas, this explains only 26% of their differences. In Europe it is multiplied by 1.5, fitted to the 2025 delay on 24 English motorways ([Department for Transport](https://www.gov.uk/government/statistical-data-sets/average-speed-delay-and-reliability-of-travel-times-cgn), table CGN0405e; correlation 0.54, plausible range of the factor 0.75 to 1.95). No other European country was fitted. A [study of five cities](https://create.pmb.ro/docs/en/deliverables/D3.4.pdf) suggests that this is too much for Copenhagen and Vienna and too little for Paris.
  * Hour: the report's share of weekday and weekend freeway delay in each hour, divided by its share of traffic. The delay per mile never falls below 35% of the peak's, even at night. That part is taken as crashes and roadworks, and only the rest as regular congestion.
  * Direction: up to 30% more towards the middle of the city in the morning and away from it in the afternoon (an assumption).
  * Local pattern: a log-normal factor (σ = 0.6) that changes over about 4 km. It gives the report's unevenness (40% of peak travel has 64% of the delay), but which places are slow is made up.
  * Delay up to 24% lowers everyone's speed. Above that the car follows a slower vehicle, as below.
* **Crashes and breakdowns:** drawn per trip, in proportion to the traffic. Assumed: 1.2 crashes per million vehicle miles. Five incidents to a crash, three in four on the shoulder, and the capacity left beside them are the defaults of [FHWA](https://ops.fhwa.dot.gov/publications/fhwahop13042/appb.htm) and the Highway Capacity Manual. The wait is the queue that builds while more traffic arrives than gets through, less 20% that goes another way.
* **Roadworks:** fixed by place and date, so all drivers and the way back meet the same ones: one per 200 miles, 125 days each ([FHWA](https://ops.fhwa.dot.gov/Wz/resources/facts_stats.htm)), 10 mph below the limit but not below 45. They cost less than the 10% of all delay that FHWA attributes to work zones.
* **Directional Bottlenecks $c(s) \in [0, 1]$:** Regional `BottleneckZone` choke points modulate by weekday AM (`08:00`) / PM (`17:15`) and weekend curves, travel bearing alignment (`0.55-1.0`), and day-to-day variability while keeping uncongested stretches fast.
* **Aperiodic Car-Following Stream:** When $c(s) \ge 0.20$, a `VirtualLeadVehicle` follows a Markov shockwave + Ornstein-Uhlenbeck stream speed (no periodic sine waves). Calm drivers damp minor upstream fluctuations via a `2.15 s` IDM headway and `28 s` lookahead EMA (`~0.30 m/s²` RMS accel); aggressive drivers track tightly (`0.80 s`) with lane-probe surges.
* **Stochastic Signal & Turn Penalties:** Edge-state A* routing and turn kinematics sample right-skewed lognormal delays (`signal_delay_cv = 0.45`, `turn_penalty_cv = 0.40`) distinguishing signalized/unsignalized left, right, and U-turns.
