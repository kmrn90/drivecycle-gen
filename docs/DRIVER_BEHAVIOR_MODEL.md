# Real-World Driver Behavior Model & Empirical Grounding

Standard regulatory chassis-dynamometer cycles (such as FTP-75 or HWFET) were designed decades ago under hardware acceleration caps and low peak speeds that do not reflect modern U.S. free-flow driving. `drivecycle-gen` instead anchors its driver kinematics and customer population mix directly to three empirical U.S. field datasets.

## 1. Source Field Studies

1. **NHTSA National Traffic Speeds Survey III (DOT HS 812 485, 2015)**
   * Over 12 million free-flow (>5 s headway) vehicle speed measurements across 677 U.S. sites.
   * **Limited-Access Freeways:** **68%–70%** of free-flow traffic exceeds the posted speed limit; **16%–20%** travels **>10 mph over** the limit.
   * **Major Arterials:** **~56%** exceeds the speed limit; **18.1%** travels **>10 mph over**.
   * **Collectors:** **~58%** exceeds the speed limit; **18.6%** travels **>10 mph over**.
2. **SHRP2 Naturalistic Driving Study (3,500+ instrumented U.S. drivers)**
   * **99.8% of drivers** recorded speeding episodes of 10+ mph over the posted limit across their trips (both momentary passing bursts and sustained cruising).
   * Naturalistic data shows that **calm** vs. **aggressive** drivers are separated primarily by (a) how far above the posted limit they cruise, (b) the upper tail of their longitudinal acceleration, braking, and jerk distributions, and (c) speed volatility / passing frequency—not by strict compliance vs. non-compliance.
3. **MDOT / Michigan State University Freeway Speed Evaluations (Savolainen & Gates)**
   * Michigan freeways use 85th-percentile free-flow speed methodology; on 70 mph urban/suburban Michigan corridors (e.g., Metro Detroit I-75), 85th-percentile free-flow speeds routinely sit at **75–80+ mph**, with fast-lane traffic regularly cruising **80–85+ mph**.

---

## 2. Distilled Customer Distribution (25% / 55% / 20%)

Mapping the NHTSA free-flow exceedance quantiles onto three customer cohorts yields a **25% Calm / 55% Moderate / 20% Aggressive** fleet mix (with the top ~20% matching NHTSA's >10 mph exceedance tail).

Drivers apply **road-class additive speed offsets** (rather than a single flat percentage multiplier across all road classes):

| Behavioral Parameter (Free-Flow) | **Calm (~25%, bottom quartile)** | **Moderate (~55%, middle half)** | **Aggressive (~20%, top quintile)** |
|---|---|---|---|
| **Freeway offset vs. posted limit (e.g., 70 mph)** | **+0 to +5 mph** (`70–75 mph` / `113–121 kph`) | **+5 to +10 mph** (`75–80 mph` / `121–129 kph`) | **+10 to +17 mph** (`80–87 mph` / `129–140 kph`) |
| **Major arterial offset (45–55 mph)** | **+0 to +4 mph** (`+0–6 kph`) | **+4 to +9 mph** (`+6–14 kph`) | **+9 to +14 mph** (`+14–23 kph`) |
| **Local / residential offset (25–35 mph)** | **-1 to +3 mph** | **+2 to +6 mph** | **+5 to +10 mph** |
| **Nominal launch accel (`0–50 kph`)** | `1.3–1.7 m/s²` | `1.9–2.5 m/s²` | `2.8–3.6 m/s²` |
| **Peak / merge / passing accel (99th pct)** | `2.1–2.5 m/s²` | `2.9–3.6 m/s²` | `4.0–5.0 m/s²` |
| **Nominal / peak braking decel** | `1.4–1.8` / `2.8 m/s²` | `2.0–2.5` / `3.6 m/s²` | `2.7–3.4` / `4.8 m/s²` |
| **Max jerk (`|da/dt|`)** | `1.5–2.0 m/s³` | `2.4–3.2 m/s³` | `3.8–5.0 m/s³` |
| **Freeway passing / surge bursts** | Rare (`~0.03 / km`, `+5 mph`) | Occasional (`~0.10 / km`, `+8 mph`) | Frequent (`~0.25 / km`, `+10–15 mph`) |
| **Cruise speed fluctuation (`σ`)** | `0.25 m/s` (steady) | `0.45 m/s` | `0.85 m/s` (lane changes / surges) |

---

## 3. Continuous Latent Driver Sampling

To avoid generating identical clones of three fixed templates when simulating a fleet of customers, `sample_driver_style()` draws a continuous latent aggressiveness score $z \sim \mathcal{N}(0, 1)$:

* **Calm:** $z < -0.674$ (bottom 25% of $\mathcal{N}(0, 1)$)
* **Moderate:** $-0.674 \le z \le 0.842$ (middle 55%)
* **Aggressive:** $z > 0.842$ (top 20%)

Every behavioral parameter (freeway/arterial/local speed offsets, nominal & peak accel/decel, jerk limit, lateral cornering comfort, passing-burst rate & magnitude, and cruise speed noise) is smoothly interpolated along $z$ with small independent per-driver jitter so each sampled driver has a unique, reproducible kinematic signature.
