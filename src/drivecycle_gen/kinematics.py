"""Longitudinal driver kinematics, empirical fleet style sampling, and IDM traffic synthesis.

Driver style cohorts and road-class additive speed offsets are anchored to:
- NHTSA National Traffic Speeds Survey III (DOT HS 812 485)
- SHRP2 Naturalistic Driving Study
- MDOT / MSU freeway operating-speed evaluations

Traffic congestion combines directional spatial bottlenecks (interchanges, merges, dense
corridors) with virtual lead-vehicle IDM car-following and stop-and-go accordion waves.
See docs/DRIVER_BEHAVIOR_MODEL.md for full parameter tables and references.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Any, Literal

import numpy as np

from drivecycle_gen.expressways import (
    DISRUPTION_LEVELS,
    EXPRESSWAY_CLASSES,
    LIGHT_DELAY,
    Disruptions,
    expressway_traffic,
    nearest_city,
    plan_disruptions,
    side_rng,
)
from drivecycle_gen.models import (
    BottleneckZone,
    DriveCycle,
    DrivingStyle,
    Route,
    TrafficProfile,
    TrailerType,
    VehicleSpec,
    WeatherCondition,
)
from drivecycle_gen.progress import get_active_progress
from drivecycle_gen.regions import REGIONS
from drivecycle_gen.traffic import (
    VirtualLeadVehicle,
    compute_route_congestion,
    idm_follow_accel,
    time_of_day_weights,
)
from drivecycle_gen.weather import (
    WEATHER_CONDITIONS,
    TemperatureModel,
    cold_soak_accel_factor,
    get_temperature_model,
    resolve_weather_condition,
)

MPH_TO_MPS = 0.44704

FREEWAY_CLASSES = {"motorway", "motorway_link"}
ARTERIAL_CLASSES = {"trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link"}
HIGHWAY_CLASSES = {"motorway", "motorway_link", "trunk", "trunk_link"}

# Standard normal quantile thresholds for 25% Calm / 55% Moderate / 20% Aggressive
Z_CALM_MAX = -0.6745
Z_MOD_MAX = 0.8416

DRIVING_STYLES: dict[str, DrivingStyle] = {
    "calm": DrivingStyle(
        name="calm",
        tier="calm",
        aggressiveness_z=-1.2,
        freeway_offset_mps=round(2.5 * MPH_TO_MPS, 3),    # +2.5 mph (~72.5 mph in 70)
        arterial_offset_mps=round(2.0 * MPH_TO_MPS, 3),   # +2.0 mph
        local_offset_mps=round(1.0 * MPH_TO_MPS, 3),      # +1.0 mph
        max_accel_mps2=2.35,
        nominal_accel_mps2=1.75,
        max_decel_mps2=2.6,
        nominal_decel_mps2=1.30,
        max_jerk_mps3=1.20,
        max_lat_accel_mps2=2.0,
        cruise_noise_std_mps=0.15,
        idm_headway_s=2.15,
        idm_min_gap_m=3.2,
        passing_burst_prob_per_km=0.03,
        passing_burst_delta_mps=round(5.0 * MPH_TO_MPS, 3),
        signal_stop_prob=0.36,
        stop_dwell_mean_s=33.5,
        stop_dwell_std_s=32.0,
    ),
    "moderate": DrivingStyle(
        name="moderate",
        tier="moderate",
        aggressiveness_z=0.0,
        freeway_offset_mps=round(7.5 * MPH_TO_MPS, 3),    # +7.5 mph (~77.5 mph in 70)
        arterial_offset_mps=round(6.5 * MPH_TO_MPS, 3),   # +6.5 mph
        local_offset_mps=round(4.0 * MPH_TO_MPS, 3),      # +4.0 mph
        max_accel_mps2=3.25,
        nominal_accel_mps2=2.1,
        max_decel_mps2=3.6,
        nominal_decel_mps2=2.25,
        max_jerk_mps3=2.8,
        max_lat_accel_mps2=2.65,
        cruise_noise_std_mps=0.45,
        idm_headway_s=1.30,
        idm_min_gap_m=2.2,
        passing_burst_prob_per_km=0.10,
        passing_burst_delta_mps=round(8.0 * MPH_TO_MPS, 3),
        signal_stop_prob=0.36,
        stop_dwell_mean_s=31.0,
        stop_dwell_std_s=29.5,
    ),
    "aggressive": DrivingStyle(
        name="aggressive",
        tier="aggressive",
        aggressiveness_z=1.35,
        freeway_offset_mps=round(13.0 * MPH_TO_MPS, 3),   # +13.0 mph (~83.0 mph in 70)
        arterial_offset_mps=round(11.5 * MPH_TO_MPS, 3),  # +11.5 mph
        local_offset_mps=round(7.5 * MPH_TO_MPS, 3),      # +7.5 mph
        max_accel_mps2=4.5,
        nominal_accel_mps2=2.7,
        max_decel_mps2=4.8,
        nominal_decel_mps2=3.05,
        max_jerk_mps3=4.4,
        max_lat_accel_mps2=3.3,
        cruise_noise_std_mps=0.85,
        idm_headway_s=0.80,
        idm_min_gap_m=1.6,
        passing_burst_prob_per_km=0.25,
        passing_burst_delta_mps=round(12.5 * MPH_TO_MPS, 3),
        signal_stop_prob=0.335,
        stop_dwell_mean_s=26.5,
        stop_dwell_std_s=25.0,
    ),
}

STYLE_ALIASES: dict[str, str] = {
    "gentle": "calm",
}

# Names that ask for a driver drawn from the 25/55/20% calm/moderate/aggressive mix. "mixed" used to be
# an alias for the moderate driver, which is not a mix.
SAMPLED_STYLE_NAMES: tuple[str, ...] = ("sample", "mixed")

TRAFFIC_PROFILES: dict[str, TrafficProfile] = {
    "free_flow": TrafficProfile(
        name="free_flow",
        arterial_speed_factor=1.0,
        highway_speed_factor=1.0,
        signal_stop_prob_mult=0.75,
        congestion_wave_prob=0.0,
        congestion_min_speed_mps=18.0,
    ),
    "moderate": TrafficProfile(
        name="moderate",
        arterial_speed_factor=0.96,
        highway_speed_factor=0.97,
        signal_stop_prob_mult=1.05,
        congestion_wave_prob=0.15,
        congestion_min_speed_mps=12.0,
    ),
    "rush_hour": TrafficProfile(
        name="rush_hour",
        arterial_speed_factor=0.92,
        highway_speed_factor=0.94,
        signal_stop_prob_mult=1.35,
        congestion_wave_prob=0.45,
        congestion_min_speed_mps=4.5,
    ),
}


# What a user may set, in mph: how far over the posted limit the driver cruises on a freeway, and how much
# faster still for a few hundred metres while passing.
CRUISE_OVER_MPH_RANGE = (-10.0, 25.0)
PASSING_BOOST_MPH_RANGE = (0.0, 20.0)


def with_speed_settings(
    style: DrivingStyle,
    cruise_over_mph: float | None = None,
    passing_boost_mph: float | None = None,
    *,
    as_cap: bool = False,
) -> DrivingStyle:
    """`style` with the user's own speeds in place of the ones that come with it.

    `cruise_over_mph` is the cruising speed over the posted limit on a freeway (below it, when negative), whatever the limit.
    The margins on arterials and on local streets keep their proportion to it: a moderate driver set to 5
    over on the freeway instead of 7.5 drives 4.3 over on an arterial instead of 6.5. `passing_boost_mph`
    is the extra speed of a brief freeway pass; 0 means the driver never speeds up to pass.

    With `as_cap` the values are upper limits: a driver who is slower than them anyway is left alone. This
    is how a fleet, whose drivers each have their own style, uses them.
    """
    update: dict[str, Any] = {}
    if cruise_over_mph is not None:
        lo, hi = CRUISE_OVER_MPH_RANGE
        if not math.isfinite(cruise_over_mph) or not lo <= cruise_over_mph <= hi:
            raise ValueError(f"cruise_over_mph must be between {lo:g} and {hi:g}, got {cruise_over_mph!r}")
        want = float(cruise_over_mph) * MPH_TO_MPS
        if not as_cap:
            update["same_offset_at_any_limit"] = True
        if not as_cap or style.freeway_offset_mps > want:
            base = style if style.freeway_offset_mps > 0.05 else DRIVING_STYLES["moderate"]
            scale = want / base.freeway_offset_mps
            update["freeway_offset_mps"] = round(want, 3)
            update["arterial_offset_mps"] = round(base.arterial_offset_mps * scale, 3)
            update["local_offset_mps"] = round(base.local_offset_mps * scale, 3)
    if passing_boost_mph is not None:
        lo, hi = PASSING_BOOST_MPH_RANGE
        if not math.isfinite(passing_boost_mph) or not lo <= passing_boost_mph <= hi:
            raise ValueError(f"passing_boost_mph must be between {lo:g} and {hi:g}, got {passing_boost_mph!r}")
        want = float(passing_boost_mph) * MPH_TO_MPS
        if not as_cap or style.passing_burst_delta_mps > want:
            update["passing_burst_delta_mps"] = round(want, 3)
            if want <= 0.0:
                update["passing_burst_prob_per_km"] = 0.0
    return style.model_copy(update=update) if update else style


def get_driving_style(name: str) -> DrivingStyle:
    canonical = STYLE_ALIASES.get(name, name)
    if canonical not in DRIVING_STYLES:
        raise KeyError(f"Unknown driving style {name!r}. Available: {sorted(DRIVING_STYLES)}")
    return DRIVING_STYLES[canonical]


def sample_driver_style(
    rng: np.random.Generator | None = None,
    tier: Literal["calm", "moderate", "aggressive"] | None = None,
) -> DrivingStyle:
    """Sample a continuous individual driver from the 25% Calm / 55% Moderate / 20% Aggressive fleet mix."""
    if rng is None:
        rng = np.random.default_rng()

    if tier is None:
        z = float(np.clip(rng.standard_normal(), -2.2, 2.2))
    else:
        lo, hi = {
            "calm": (-2.2, Z_CALM_MAX),
            "moderate": (Z_CALM_MAX, Z_MOD_MAX),
            "aggressive": (Z_MOD_MAX, 2.2),
        }[tier]
        z = 0.5 * (lo + hi)
        for _ in range(64):
            cand = float(rng.standard_normal())
            if lo <= cand <= hi:
                z = cand
                break

    if z < Z_CALM_MAX:
        assigned_tier: Literal["calm", "moderate", "aggressive"] = "calm"
    elif z <= Z_MOD_MAX:
        assigned_tier = "moderate"
    else:
        assigned_tier = "aggressive"

    zk = np.array([-1.8, -1.2, 0.0, 1.35, 2.2])

    def interp(vals: list[float], jitter_frac: float = 0.05) -> float:
        base = float(np.interp(z, zk, vals))
        j = 1.0 + float(rng.normal(0.0, jitter_frac))
        return max(0.0, base * max(0.85, min(1.15, j)))

    fwy_mph = float(np.interp(z, zk, [0.0, 2.5, 7.5, 13.0, 17.0])) + float(rng.normal(0.0, 0.6))
    art_mph = float(np.interp(z, zk, [0.0, 2.0, 6.5, 11.5, 14.0])) + float(rng.normal(0.0, 0.5))
    loc_mph = float(np.interp(z, zk, [-1.0, 1.0, 4.0, 7.5, 10.0])) + float(rng.normal(0.0, 0.4))

    nom_acc = interp([1.6, 1.75, 2.1, 2.7, 3.0])
    max_acc = max(nom_acc + 0.6, interp([1.9, 2.1, 3.25, 4.5, 5.0]))
    nom_dec = interp([1.15, 1.30, 2.25, 3.05, 3.4])
    max_dec = max(nom_dec + 0.8, interp([2.4, 2.6, 3.6, 4.8, 5.2]))
    dwell_s = float(np.interp(z, zk, [35.0, 33.5, 31.0, 26.5, 25.0]))

    return DrivingStyle(
        name=f"{assigned_tier}_z{z:+.2f}",
        tier=assigned_tier,
        aggressiveness_z=round(z, 3),
        freeway_offset_mps=round(max(0.0, fwy_mph) * MPH_TO_MPS, 3),
        arterial_offset_mps=round(max(0.0, art_mph) * MPH_TO_MPS, 3),
        local_offset_mps=round(max(-0.5, loc_mph) * MPH_TO_MPS, 3),
        nominal_accel_mps2=round(nom_acc, 3),
        max_accel_mps2=round(min(5.2, max_acc), 3),
        nominal_decel_mps2=round(nom_dec, 3),
        max_decel_mps2=round(min(5.5, max_dec), 3),
        max_jerk_mps3=round(interp([1.05, 1.20, 2.8, 4.4, 5.0]), 3),
        max_lat_accel_mps2=round(interp([1.85, 2.0, 2.65, 3.3, 3.6]), 3),
        cruise_noise_std_mps=round(interp([0.12, 0.15, 0.45, 0.85, 1.0]), 3),
        idm_headway_s=round(max(0.60, interp([2.35, 2.15, 1.30, 0.80, 0.65])), 3),
        idm_min_gap_m=round(max(1.30, interp([3.4, 3.2, 2.2, 1.6, 1.4])), 2),
        passing_burst_prob_per_km=round(interp([0.01, 0.03, 0.10, 0.25, 0.35], jitter_frac=0.08), 4),
        passing_burst_delta_mps=round(interp([4.0, 5.0, 8.0, 12.5, 15.0]) * MPH_TO_MPS, 3),
        signal_stop_prob=round(float(np.interp(z, zk, [0.365, 0.36, 0.36, 0.335, 0.32])), 3),
        stop_dwell_mean_s=round(dwell_s, 1),
        stop_dwell_std_s=round(0.95 * dwell_s, 1),
    )


def traffic_for_time_of_day(dt: datetime) -> TrafficProfile:
    """Classify a datetime into a summary traffic regime label."""
    am_w, pm_w, mid_w = time_of_day_weights(dt)
    if max(am_w, pm_w) >= 0.45:
        return TRAFFIC_PROFILES["rush_hour"]
    if mid_w >= 0.30:
        return TRAFFIC_PROFILES["moderate"]
    return TRAFFIC_PROFILES["free_flow"]


def _corner_speed_mps(turn_angle_deg: float, max_lat_accel_mps2: float) -> float:
    """Target cornering speed for a road junction deflection angle."""
    if turn_angle_deg < 22.0:
        return 100.0
    frac = min(1.0, max(0.0, (turn_angle_deg - 22.0) / 68.0))
    radius_m = 55.0 * (1.0 - frac) + 11.0 * frac
    return max(3.5, math.sqrt(max_lat_accel_mps2 * radius_m))


def compute_curvature_speed_cap(
    s_grid: np.ndarray,
    lat_grid: np.ndarray,
    lon_grid: np.ndarray,
    hw_grid: list[str],
    eff_lat_acc_mps2: float,
    grade_load_factor: float = 1.0,
    weather_mu: float = 0.85,
) -> tuple[np.ndarray, float]:
    """Compute road-geometry curvature speed cap `v_curve(s) = sqrt(a_lat_eff * R(s))` along the polyline.

    Uses multi-scale 3-point Menger curvature (50 m tight chord for ramps/switchbacks and
    120 m chord for sweeping highway curves), friction-bounded lateral acceleration,
    towing roll-stability derating, and dry/wet motorway superelevation credit.

    Returns `(v_curve_cap_mps, min_curve_radius_m)`.
    """
    n = len(s_grid)
    if n < 11:
        return np.full(n, 100.0, dtype=float), 9999.0

    mean_lat = float(np.mean(lat_grid))
    cos_lat = max(0.15, math.cos(math.radians(mean_lat)))
    x_m = (lon_grid - float(lon_grid[0])) * 111_320.0 * cos_lat
    y_m = (lat_grid - float(lat_grid[0])) * 111_132.9

    kappa_max = np.zeros(n, dtype=float)
    min_deflect_rad = math.radians(7.0)

    for w in (5, 12):
        if n <= 2 * w + 1:
            continue
        ux = x_m[w:-w] - x_m[: -2 * w]
        uy = y_m[w:-w] - y_m[: -2 * w]
        vx = x_m[2 * w :] - x_m[w:-w]
        vy = y_m[2 * w :] - y_m[w:-w]
        cx = x_m[2 * w :] - x_m[: -2 * w]
        cy = y_m[2 * w :] - y_m[: -2 * w]

        a = np.hypot(ux, uy)
        b = np.hypot(vx, vy)
        d = np.hypot(cx, cy)
        cross = np.abs(ux * vy - uy * vx)
        dot = ux * vx + uy * vy
        deflect = np.arctan2(cross, np.maximum(dot, 1e-6))

        valid = (a >= 8.0) & (b >= 8.0) & (d >= 8.0) & (deflect >= min_deflect_rad)
        denom = np.maximum(a * b * d, 1.0)
        k_win = np.where(valid, (2.0 * cross) / denom, 0.0)
        # Physical lower bound on road centerline radius (~10 m tightest hairpin/ramp)
        k_win = np.minimum(k_win, 1.0 / 10.0)
        kappa_max[w:-w] = np.maximum(kappa_max[w:-w], k_win)

    # Mild 5-point smoothing so curve entry/apex/exit transitions cleanly
    if n >= 7:
        kernel = np.array([0.12, 0.22, 0.32, 0.22, 0.12], dtype=float)
        kappa_max = np.convolve(kappa_max, kernel, mode="same")

    tow_frac = max(0.0, float(grade_load_factor) - 1.0)
    tow_lat_scale = 1.0 / (1.0 + 0.22 * min(1.5, tow_frac))
    base_lat = max(0.65, float(eff_lat_acc_mps2) * tow_lat_scale)
    bank_credit = 0.35 if weather_mu >= 0.55 else 0.0
    lat_arr = np.array(
        [
            base_lat + (bank_credit if hw in FREEWAY_CLASSES else 0.0)
            for hw in hw_grid
        ],
        dtype=float,
    )

    valid_k = kappa_max > 1e-4
    radii = np.where(valid_k, 1.0 / np.maximum(kappa_max, 1e-5), 9999.0)
    v_curve = np.where(valid_k, np.clip(np.sqrt(lat_arr * radii), 4.5, 100.0), 100.0)
    min_r = float(np.min(radii[valid_k])) if np.any(valid_k) else 9999.0
    return v_curve, round(min_r, 1)


def _sample_dwell_lognormal(
    mean_s: float,
    cv: float,
    lo_s: float,
    hi_s: float,
    rng: np.random.Generator,
) -> float:
    """Sample a right-skewed lognormal intersection/turn dwell time (seconds)."""
    if mean_s <= 0.0:
        return lo_s
    sigma2 = math.log(1.0 + cv * cv)
    sigma = math.sqrt(sigma2)
    mu = math.log(mean_s) - 0.5 * sigma2
    return float(np.clip(rng.lognormal(mu, sigma), lo_s, hi_s))


# Traffic lights and stop signs, as 162 cars met them on 7,770 trips in Ann Arbor, Michigan, in 2017-18 (Vehicle Energy
# Dataset, https://github.com/gsoh/VED). A driver going straight on is stopped by 36% of lights in the daytime, for 33 s on
# average: often 10 s, now and then 90 s. At night most lights stay green for the main road and the queues are gone.
_LIGHT_HOURS = (0.0, 2.5, 5.5, 6.5, 8.0, 14.5, 16.5, 19.0, 21.0, 23.0, 24.0)
_LIGHT_STOPS_BY_HOUR = (0.60, 0.42, 0.62, 0.86, 1.0, 1.0, 1.14, 0.95, 0.88, 0.75, 0.60)
_LIGHT_WAIT_BY_HOUR = (0.70, 0.68, 0.80, 0.95, 1.0, 0.97, 1.20, 1.0, 0.80, 0.72, 0.70)
# The smaller of two crossing streets gets the shorter green
_LIGHT_STOPS_BY_CLASS = {"trunk": 0.80, "primary": 0.85, "secondary": 1.0}
_LIGHT_STOPS_SMALL_STREET = 1.5
# Lights close to one another turn green one after the other for the traffic along the street
_LIGHT_GAP_M = (150.0, 250.0, 400.0, 600.0, 1000.0, 1600.0)
_LIGHT_STOPS_BY_GAP = (0.70, 0.72, 0.87, 1.0, 1.10, 1.30)
# A wide road has a light at each of its carriageways: lights this close along the route are one crossing, with one wait
_ONE_CROSSING_M = 90.0


# How hard a driver speeds up falls with speed: to half of the pull from a standstill at the first number (m/s), and no
# further than to the second one, a share of it. The same cars took 12 to 13 s from a standstill to 30 mph (median) and
# pushed on harder on the ramp to a freeway: 50 mph after 400 m. One launch differs from the next.
_PULL_ON_STREETS = (8.0, 0.33)
_PULL_ON_FREEWAYS = (16.0, 0.50)
_LAUNCH_SPREAD = 0.25


def _light_stop_chance_and_wait(
    style: DrivingStyle, highway_type: str, gap_m: float, turn_deg: float, congestion: float, hour: float | None
) -> tuple[float, float]:
    """The chance that a traffic light stops the driver, and for how many seconds on average if it does.

    `gap_m` is the distance since the light before it, `turn_deg` the turn made at the crossing (left is negative),
    `hour` the local time, or None to leave it out because the user has set the traffic.
    """
    stops = style.signal_stop_prob * (1.0 + 0.5 * congestion)
    wait_s = style.stop_dwell_mean_s
    if hour is not None:
        stops *= float(np.interp(hour, _LIGHT_HOURS, _LIGHT_STOPS_BY_HOUR))
        wait_s *= float(np.interp(hour, _LIGHT_HOURS, _LIGHT_WAIT_BY_HOUR))
    if turn_deg >= 45.0:
        # Right on red hardly helps: a car that has to stop is mostly behind others
        return min(0.90, 1.15 * stops), wait_s
    stops *= _LIGHT_STOPS_BY_CLASS.get(highway_type.removesuffix("_link"), _LIGHT_STOPS_SMALL_STREET)
    stops = min(0.90, stops * float(np.interp(gap_m, _LIGHT_GAP_M, _LIGHT_STOPS_BY_GAP)))
    if turn_deg <= -45.0:
        # Its own short green, or a gap in the oncoming traffic
        return min(0.95, stops + 0.58 * (1.0 - stops)), 1.5 * wait_s
    return stops, wait_s


def _full_stop_chance_and_roll_mps(style: DrivingStyle, congestion: float, rng: np.random.Generator) -> tuple[float, float]:
    """At a stop sign: the chance of a full stop, and the speed at which the driver rolls through otherwise.

    One in five of the measured drivers stood still, and half of the others were never below 5.4 mph.
    """
    z = style.aggressiveness_z
    full = float(np.clip(0.21 - 0.05 * z + 0.4 * congestion, 0.06, 0.80))
    return full, float(np.clip(5.4 * math.exp(0.12 * z) * rng.lognormal(0.0, 0.52), 2.5, 14.0)) * MPH_TO_MPS


# Above these limits drivers go only half as much faster as the limit rises. Cars were measured at 73.4 mph on average on
# 82 Midwestern freeway sites where 70 is posted (Michigan DOT, OR 13-009, tables 37-39) and at 78 mph where 80 is (Utah, IIHS
# 2016). On Michigan's ordinary roads raised from 55 to 65 mph, the share of cars over the limit fell from 91% to 41%.
_FULL_OFFSET_FREEWAY_MPS = 65.0 * MPH_TO_MPS
_FULL_OFFSET_ARTERIAL_MPS = 55.0 * MPH_TO_MPS


def _segment_freeflow_speed_mps(highway_type: str, speed_limit_mps: float, style: DrivingStyle) -> float:
    """Free-flow target speed: the limit plus the style's offset for the road class, less of it at very low and high limits."""
    low_scale = min(1.0, max(0.0, speed_limit_mps / 8.0))
    held_back = 0.0 if style.same_offset_at_any_limit else 0.5
    if highway_type in FREEWAY_CLASSES:
        return speed_limit_mps + style.freeway_offset_mps * low_scale - held_back * max(0.0, speed_limit_mps - _FULL_OFFSET_FREEWAY_MPS)
    if highway_type in ARTERIAL_CLASSES:
        return speed_limit_mps + style.arterial_offset_mps * low_scale - held_back * max(0.0, speed_limit_mps - _FULL_OFFSET_ARTERIAL_MPS)
    return speed_limit_mps + style.local_offset_mps * low_scale


def _sim_time_budget_s(total_len_m: float, planned_dwell_s: float) -> float:
    """Upper bound on simulated trip time before a trip is declared stuck and flagged `truncated`.

    Expressed in seconds of simulated time so it does not depend on the integration step: short routes may
    crawl at ~0.2 m/s through a severe ice jam, while long corridors are bounded by a ~2 m/s sustained average
    (a 1,000 km leg gets ~150 h) so a multi-hour highway leg is never cut short at fine output rates.
    """
    crawl_budget_s = min(total_len_m / 0.20, 40_000.0 + total_len_m / 2.0)
    return max(12_000.0, crawl_budget_s + planned_dwell_s + 3600.0)


COLD_SOAK_MIN_PARKED_MIN = 30.0


def synthesize_drive_cycle(
    route: Route,
    trip_id: str,
    start_time: datetime,
    style: DrivingStyle | str = "moderate",
    traffic: TrafficProfile | str | None = None,
    temp_model: TemperatureModel | None = None,
    dt_out_s: float = 0.05,
    rng: np.random.Generator | None = None,
    bottlenecks: list[BottleneckZone] | None = None,
    grade_load_factor: float = 1.0,
    weather_condition: WeatherCondition | str = "dry",
    vehicle: VehicleSpec | None = None,
    init_ev_frac: float = 1.0,
    init_fuel_frac: float = 1.0,
    prior_soak_min: float = 480.0,
    trailer_weight_lbs: float | None = None,
    trailer_type: TrailerType = "auto",
    init_pack_temp_c: float | None = None,
    prior_plugged_in: bool = False,
    stop_on_empty: bool = True,
    disruptions: str = "typical",
) -> DriveCycle:
    """Convert a spatial map Route into a physically consistent time-series DriveCycle.

    Uses directional spatial bottlenecks (`traffic.py`), tire-road weather friction and
    visibility moderation (`weather.py`), and virtual lead-vehicle IDM car-following.

    `disruptions` is "typical" for crashes, breakdowns and roadworks on expressways at typical rates, or "none".
    """
    if disruptions not in DISRUPTION_LEVELS:
        raise ValueError(f"disruptions must be one of {', '.join(DISRUPTION_LEVELS)}, got {disruptions!r}")
    if not math.isfinite(dt_out_s) or dt_out_s <= 0.0:
        raise ValueError(f"dt_out_s must be finite and > 0, got {dt_out_s!r}")
    if rng is None:
        rng = np.random.default_rng(0)
    if isinstance(style, str):
        style = sample_driver_style(rng) if style in SAMPLED_STYLE_NAMES else get_driving_style(style)

    forced_traffic: TrafficProfile | None = None
    if isinstance(traffic, str):
        forced_traffic = TRAFFIC_PROFILES[traffic]
        traffic_obj = forced_traffic
    elif isinstance(traffic, TrafficProfile):
        forced_traffic = traffic
        traffic_obj = traffic
    else:
        traffic_obj = traffic_for_time_of_day(start_time)

    if temp_model is None:
        temp_model = get_temperature_model("climatology")

    if bottlenecks is None:
        reg = REGIONS.get(route.region)
        bottlenecks = reg.bottlenecks if reg is not None else []

    total_len = sum(seg.length_m for seg in route.segments)
    if total_len < 5.0:
        raise ValueError(f"Route {route.origin_id}->{route.destination_id} is too short ({total_len:.1f} m)")

    # Resolve road-surface weather & friction physics (coherent NASA POWER history or stochastic 'auto')
    start_seg = route.segments[0]
    start_amb_c = temp_model.temperature_at(
        start_time, elevation_m=start_seg.start_elevation_m, lat=start_seg.start_lat, lon=start_seg.start_lon
    )
    w_cond = resolve_weather_condition(
        weather_condition,
        ambient_temp_c=start_amb_c,
        dt=start_time,
        rng=rng,
        temp_model=temp_model,
        elevation_m=start_seg.start_elevation_m,
        lat=start_seg.start_lat,
        lon=start_seg.start_lon,
    )
    # Cold-soaked means parked long enough in freezing air to cool down: a leg that follows straight on
    # from another, or a short fuel stop, starts warm however cold the day is.
    cold_soak_active = start_amb_c < 0.0 and prior_soak_min >= COLD_SOAK_MIN_PARKED_MIN

    # Sample cold-weather pre-drive cabin warm-up idle upfront (before weather-dependent driving RNG draws)
    pre_drive_idle_s = 0.0
    idle_enabled = True if vehicle is None else bool(vehicle.cold_idle_warmup_enabled)
    idle_max_s = 120.0 if vehicle is None else float(np.clip(vehicle.cold_idle_max_s, 0.0, 300.0))
    if idle_enabled and idle_max_s >= 5.0 and start_amb_c < 5.0 and prior_soak_min >= 90.0:
        cold_depth = float(np.clip((5.0 - start_amb_c) / 30.0, 0.0, 1.0))
        idle_prob = min(0.85, 0.85 * cold_depth)
        if float(rng.random()) < idle_prob:
            hi_dur = min(idle_max_s, max(20.0, 35.0 + 3.5 * (5.0 - start_amb_c)))
            lo_dur = min(hi_dur, max(12.0, 0.28 * hi_dur))
            pre_drive_idle_s = round(float(rng.uniform(lo_dur, hi_dur)), 1)

    # Derive effective grade_load_factor and total mass consistently before computing style limits
    veh_etw_lbs = float(vehicle.etw_lbs) if vehicle is not None else 4750.0
    if trailer_weight_lbs is not None and float(trailer_weight_lbs) > 0.0:
        derived_lf = min(3.6, 1.0 + max(0.0, float(trailer_weight_lbs)) / max(2000.0, veh_etw_lbs))
        grade_load_factor = max(float(grade_load_factor), derived_lf)
    eff_trailer_lbs_kin = (
        max(0.0, min(12000.0, float(trailer_weight_lbs)))
        if (trailer_weight_lbs is not None and float(trailer_weight_lbs) > 0.0)
        else max(0.0, min(12000.0, (max(1.0, float(grade_load_factor)) - 1.0) * veh_etw_lbs))
    )
    mass_tot_kg = (veh_etw_lbs + eff_trailer_lbs_kin) * 0.45359237
    tow_frac = max(0.0, float(grade_load_factor) - 1.0)

    # Mass / power-to-weight scaling when towing (reduces flat-road acceleration & braking realistically)
    tow_acc_scale = (1.0 / (1.0 + 0.58 * tow_frac)) if tow_frac > 0.02 else 1.0
    tow_dec_scale = (1.0 / (1.0 + 0.22 * tow_frac)) if tow_frac > 0.02 else 1.0
    seg_peak_kw_map = {
        "compact_car": 150.0,
        "midsize_car": 185.0,
        "large_car": 220.0,
        "compact_suv": 185.0,
        "midsize_suv": 235.0,
        "three_row_suv": 265.0,
        "minivan": 225.0,
        "large_suv": 300.0,
        "light_duty_truck": 310.0,
    }
    veh_peak_power_kw = seg_peak_kw_map.get(vehicle.segment, 240.0) if vehicle is not None else 240.0

    def _style_for(w: WeatherCondition) -> DrivingStyle:
        """`style` as driven on road surface `w`: bounded by tire grip (mu * g) and the load being towed."""
        # Drivers behave calmer overall in rain/snow/ice: compress speed-over-limit offsets as well as accel/headway
        calm_offset_scale = {
            "dry": 1.00,
            "rain": 0.70,
            "heavy_rain": 0.42,
            "snow": 0.18,
            "ice": 0.00,
        }.get(w.name, 1.0)
        mu_g = w.road_friction_mu * 9.81
        eff_max_acc = max(0.45, min(style.max_accel_mps2 * w.accel_scale * tow_acc_scale, mu_g * 0.85))
        eff_nom_acc = max(0.35, min(style.nominal_accel_mps2 * w.accel_scale * tow_acc_scale, eff_max_acc * 0.88))
        eff_max_dec = max(0.80, min(style.max_decel_mps2 * w.decel_scale * tow_dec_scale, mu_g * 0.90))
        eff_nom_dec = max(0.60, min(style.nominal_decel_mps2 * w.decel_scale * tow_dec_scale, eff_max_dec * 0.86))
        eff_max_jerk = max(0.75, style.max_jerk_mps3 * min(w.accel_scale, w.decel_scale) * (0.65 + 0.35 * tow_acc_scale))
        eff_lat_acc = max(0.65, min(style.max_lat_accel_mps2 * w.lat_accel_scale, mu_g * 0.65))
        return style.model_copy(
            update={
                "freeway_offset_mps": round(style.freeway_offset_mps * calm_offset_scale, 3),
                "arterial_offset_mps": round(style.arterial_offset_mps * calm_offset_scale, 3),
                "local_offset_mps": round(style.local_offset_mps * calm_offset_scale, 3),
                "max_accel_mps2": round(eff_max_acc, 3),
                "nominal_accel_mps2": round(eff_nom_acc, 3),
                "max_decel_mps2": round(eff_max_dec, 3),
                "nominal_decel_mps2": round(eff_nom_dec, 3),
                "max_jerk_mps3": round(eff_max_jerk, 3),
                "max_lat_accel_mps2": round(eff_lat_acc, 3),
                "idm_headway_s": round(style.idm_headway_s * w.headway_mult, 3),
                "idm_min_gap_m": round(style.idm_min_gap_m * (0.65 + 0.35 * w.headway_mult), 2),
            }
        )

    eff_style = _style_for(w_cond)

    # Road surface along the route. A named condition, or 'auto' without weather history, holds for the whole
    # trip. With 'auto' and a history-backed weather model, each segment takes the surface recorded where and
    # when the vehicle gets there, so a storm met two hours in slows that stretch and not the dry start.
    # `conds[i]` / `cond_styles[i]` are the distinct surfaces met, the departure one first.
    follow_weather_history = isinstance(weather_condition, str) and weather_condition == "auto"
    conds: list[WeatherCondition] = [w_cond]
    cond_styles: list[DrivingStyle] = [eff_style]
    seg_cond_idx: list[int] = []

    # Per-trip stochastic towing thermal & climb variability (ensures fleets of towing
    # cycles have realistic vehicle/trailer/cooling-margin spread rather than identical curves)
    if tow_frac > 0.02:
        tow_climb_var = _sample_dwell_lognormal(1.0, 0.22, 0.62, 1.55, rng)
        tow_thermal_var = _sample_dwell_lognormal(1.0, 0.25, 0.55, 1.65, rng)
    else:
        tow_climb_var = 1.0
        tow_thermal_var = 1.0

    # 1. Build spatial speed-cap, speed-limit, grade, elevation, road-class, and curved lat/lon grids (ds = 5 m)
    ds = 5.0
    n_grid = int(math.ceil(total_len / ds)) + 1
    s_grid = np.linspace(0.0, total_len, n_grid)
    v_cap = np.full(n_grid, 15.0, dtype=float)
    v_limit_grid = np.full(n_grid, 15.0, dtype=float)
    grade_grid = np.zeros(n_grid, dtype=float)
    elev_grid = np.full(n_grid, route.segments[0].start_elevation_m, dtype=float)
    thermal_derate_grid = np.zeros(n_grid, dtype=float)
    lat_grid = np.full(n_grid, route.segments[0].start_lat, dtype=float)
    lon_grid = np.full(n_grid, route.segments[0].start_lon, dtype=float)
    hw_grid: list[str] = ["unclassified"] * n_grid
    core_grid = np.zeros(n_grid, dtype=float)
    is_hwy_grid = np.zeros(n_grid, dtype=bool)
    seg_s_bounds: list[tuple[float, float]] = []
    thermal_trims_mps: list[float] = []

    s_cursor = 0.0
    eta_cursor_s = 0.0
    eta_s_grid = np.zeros(n_grid, dtype=float)
    cond_idx_grid = np.zeros(n_grid, dtype=np.intp)
    regime_time_s: dict[str, float] = {}
    for seg_idx, seg in enumerate(route.segments):
        s_next = s_cursor + seg.length_m
        seg_s_bounds.append((s_cursor, s_next))
        i0 = int(np.searchsorted(s_grid, s_cursor, side="left"))
        i1 = n_grid if seg_idx == len(route.segments) - 1 else int(np.searchsorted(s_grid, s_next, side="right"))
        i1 = min(n_grid, max(i0 + 1, i1))

        is_hwy = seg.highway_type in HIGHWAY_CLASSES
        is_hwy_grid[i0:i1] = is_hwy
        core_grid[i0:i1] = seg.crossroads_per_km
        v_limit_grid[i0:i1] = seg.speed_limit_mps
        for k in range(i0, i1):
            hw_grid[k] = seg.highway_type

        v_ff = _segment_freeflow_speed_mps(seg.highway_type, seg.speed_limit_mps, eff_style)
        seg_dt = start_time + timedelta(seconds=eta_cursor_s + 0.5 * seg.length_m / max(v_ff, 2.0))
        seg_traffic_obj = forced_traffic if forced_traffic is not None else traffic_for_time_of_day(seg_dt)
        tfac = seg_traffic_obj.highway_speed_factor if is_hwy else seg_traffic_obj.arterial_speed_factor
        if forced_traffic is None and seg.highway_type in EXPRESSWAY_CLASSES:
            tfac = 1.0  # expressways slow down by place and hour, see `expressway_traffic` below

        # Local ambient temperature at estimated segment arrival time + altitude air-density loss
        seg_elev_m = 0.5 * (seg.start_elevation_m + seg.end_elevation_m)
        seg_lat = 0.5 * (seg.start_lat + seg.end_lat)
        seg_lon = 0.5 * (seg.start_lon + seg.end_lon)

        # Road surface on this segment (see `follow_weather_history` above)
        seg_ci = 0
        if follow_weather_history:
            hist_cond = temp_model.condition_at(seg_dt, elevation_m=seg_elev_m, lat=seg_lat, lon=seg_lon)
            if hist_cond in WEATHER_CONDITIONS and hist_cond != w_cond.name:
                seg_ci = next((ci for ci, c in enumerate(conds) if c.name == hist_cond), -1)
                if seg_ci < 0:
                    conds.append(WEATHER_CONDITIONS[hist_cond])
                    cond_styles.append(_style_for(WEATHER_CONDITIONS[hist_cond]))
                    seg_ci = len(conds) - 1
        seg_cond_idx.append(seg_ci)
        cond_idx_grid[i0:i1] = seg_ci
        seg_w = conds[seg_ci]
        if seg_ci != 0:
            v_ff = _segment_freeflow_speed_mps(seg.highway_type, seg.speed_limit_mps, cond_styles[seg_ci])
        wfac = seg_w.highway_speed_factor if is_hwy else seg_w.arterial_speed_factor
        seg_amb_c = temp_model.temperature_at(seg_dt, elevation_m=seg_elev_m, lat=seg_lat, lon=seg_lon)
        # Cooling-pack heat-rejection margin shrinks nonlinearly above 10 C (SAE J2807 Davis Dam physics)
        thermal_factor = max(0.0, (seg_amb_c - 10.0) / 30.0) ** 1.25
        # Thin mountain air reduces cooling airflow mass (~30% density loss at 3,000 m)
        alt_density_loss = max(0.0, 1.0 - math.exp(-max(0.0, seg_elev_m) / 8500.0))
        alt_thermal_add = alt_density_loss * (0.25 + 0.55 * min(1.3, thermal_factor))
        local_thermal_load = (thermal_factor + alt_thermal_add) * tow_thermal_var
        thermal_derate_grid[i0:i1] = local_thermal_load

        # Steep grade speed moderation:
        # - Unladen: mild moderation above +4% climb / -4.5% descent
        # - Loaded/towing: mechanical climb trim + strong summer thermal/altitude derating
        #   (e.g. GCW 2.0x on +6% Davis Dam at 42 C -> ~72 kph / 45 mph median with stochastic fleet spread,
        #    while crisp dry winter 0 C climbs substantially faster)
        g_pct = float(seg.grade_pct)
        grade_speed_trim = 0.0
        if g_pct > 2.0 and tow_frac > 0.02:
            # Subtle per-segment climb drift (+/- 4%) so long grades don't hold a robotic flat speed
            seg_jitter = float(np.clip(rng.normal(1.0, 0.04), 0.88, 1.12))
            mech_trim = (g_pct - 2.0) * 1.15 * (tow_frac ** 1.15) * tow_climb_var * seg_jitter
            therm_trim = (g_pct - 2.0) * 1.65 * (tow_frac ** 1.10) * local_thermal_load * seg_jitter
            grade_speed_trim = mech_trim + therm_trim
            if g_pct > 4.0:
                grade_speed_trim += (g_pct - 4.0) * 0.40
            thermal_trims_mps.append(therm_trim)
        elif g_pct > 4.0:
            # Unladen vehicle on steep grades (with tiny hot-weather A/C & altitude trim)
            grade_speed_trim = (g_pct - 4.0) * (0.50 + 0.12 * thermal_factor + 0.10 * alt_density_loss)
        elif g_pct < -4.5:
            # Drivers moderate speed on steep sustained mountain descents (-5%..-7%), more so when towing
            desc_var = tow_climb_var if tow_frac > 0.02 else 1.0
            grade_speed_trim = (abs(g_pct) - 4.5) * (0.75 * max(1.0, grade_load_factor) ** 1.1) * (0.7 + 0.3 * desc_var)

        if abs(g_pct) > 2.5 and seg_w.grade_traction_penalty_mps_per_pct > 0.0:
            grade_speed_trim += (abs(g_pct) - 2.5) * seg_w.grade_traction_penalty_mps_per_pct

        v_base = max(0.5, v_ff * tfac * wfac)
        min_grade_speed = min(v_base, 9.0 if (is_hwy and g_pct > 3.0) else 4.0)
        seg_v_cap = float(np.clip(v_base - grade_speed_trim, min_grade_speed, 42.5))
        v_cap[i0:i1] = seg_v_cap
        grade_grid[i0:i1] = seg.grade_pct

        seg_dur_est = seg.length_m / max(seg_v_cap, 1.0)
        regime_time_s[seg_traffic_obj.name] = regime_time_s.get(seg_traffic_obj.name, 0.0) + seg_dur_est
        if i1 > i0:
            local_frac = np.clip((s_grid[i0:i1] - s_cursor) / max(seg.length_m, 1.0), 0.0, 1.0)
            eta_s_grid[i0:i1] = eta_cursor_s + local_frac * seg_dur_est
            elev_grid[i0:i1] = seg.start_elevation_m + local_frac * (seg.end_elevation_m - seg.start_elevation_m)
            pts = seg.geometry if len(seg.geometry) >= 2 else [(seg.start_lat, seg.start_lon), (seg.end_lat, seg.end_lon)]
            pt_arr = np.asarray(pts, dtype=float)
            if len(pt_arr) == 2:
                lat_grid[i0:i1] = pt_arr[0, 0] + local_frac * (pt_arr[1, 0] - pt_arr[0, 0])
                lon_grid[i0:i1] = pt_arr[0, 1] + local_frac * (pt_arr[1, 1] - pt_arr[0, 1])
            else:
                diffs = np.diff(pt_arr, axis=0)
                seg_d = np.hypot(diffs[:, 0], diffs[:, 1] * math.cos(math.radians(float(pt_arr[0, 0]))))
                cum_d = np.concatenate([[0.0], np.cumsum(seg_d)])
                tot_d = float(cum_d[-1]) if cum_d[-1] > 0 else 1.0
                p_frac = cum_d / tot_d
                lat_grid[i0:i1] = np.interp(local_frac, p_frac, pt_arr[:, 0])
                lon_grid[i0:i1] = np.interp(local_frac, p_frac, pt_arr[:, 1])

        s_cursor = s_next
        eta_cursor_s += seg_dur_est

    weather_varies = len(conds) > 1
    # The trip as a whole is labelled with the surface it covered the most distance on
    cond_len_m = [0.0] * len(conds)
    for seg, seg_ci in zip(route.segments, seg_cond_idx):
        cond_len_m[seg_ci] += seg.length_m
    trip_cond = conds[int(np.argmax(cond_len_m))]
    if forced_traffic is None and regime_time_s:
        # Label the trip by the traffic regime it spent the most time in, not the one at departure
        traffic_obj = TRAFFIC_PROFILES[max(regime_time_s, key=lambda name: regime_time_s[name])]

    # Expressways: regular congestion by place and hour. A light one is a slower flow everyone goes along with;
    # a heavier one works through the car in front (`cong_grid`)
    road = expressway_traffic(
        s_grid, lat_grid, lon_grid, hw_grid, start_time, eta_s_grid,
        traffic=forced_traffic,
        traffic_weights=time_of_day_weights(start_time, traffic=forced_traffic) if forced_traffic is not None else None,
    )
    expressway_delay_grid = None
    if road is not None:
        expressway_delay_grid = np.interp(s_grid, road.at, road.delay) * np.array([h in EXPRESSWAY_CLASSES for h in hw_grid])
        v_cap /= 1.0 + np.minimum(expressway_delay_grid, LIGHT_DELAY)

    # 2. Compute ETA-aware directional bottleneck congestion field c(s) in [0, 1] along the route
    cong_grid = compute_route_congestion(
        s_grid=s_grid,
        lat_grid=lat_grid,
        lon_grid=lon_grid,
        hw_grid=hw_grid,
        dt=start_time,
        bottlenecks=bottlenecks,
        traffic=forced_traffic,
        rng=rng,
        weather=w_cond,
        region_name=route.region,
        eta_s_grid=eta_s_grid,
        weather_boost_grid=np.array([c.congestion_boost for c in conds], dtype=float)[cond_idx_grid] if weather_varies else None,
        core_grid=core_grid if bool(np.any(core_grid > 0.0)) else None,
        expressway_delay_grid=expressway_delay_grid,
    )

    # Crashes, breakdowns and roadworks
    met = Disruptions()
    if road is not None and disruptions != "none" and (forced_traffic is None or forced_traffic.name != "free_flow"):
        met = plan_disruptions(road, s_grid, lat_grid, lon_grid, v_limit_grid, start_time, eta_s_grid, side_rng(rng))
    if met.items:
        regular_v = np.minimum(v_cap, np.where(cong_grid >= 0.24, v_limit_grid * np.maximum(0.08, 1.0 - 1.08 * cong_grid**1.45), np.inf))
        cong_grid = np.maximum(cong_grid, met.congestion)
        v_cap = v_cap * met.limit / np.maximum(v_limit_grid, 0.1)
        v_limit_grid = met.limit

    # 3. Apply freeway passing bursts (where traffic is open) and junction corners/stops
    stops: list[tuple[float, float]] = []
    min_stop_spacing_m = 90.0
    last_stop_s = -min_stop_spacing_m
    signal_stops = 0
    signal_delay_s = 0.0
    turn_stops = 0
    turn_delay_s = 0.0
    last_light_s = -1e9  # where the last crossing with traffic lights began

    for seg_idx, (seg, (s_start, s_end)) in enumerate(zip(route.segments, seg_s_bounds)):
        is_hwy = seg.highway_type in HIGHWAY_CLASSES
        seg_style, seg_w = cond_styles[seg_cond_idx[seg_idx]], conds[seg_cond_idx[seg_idx]]
        mid_c = float(np.interp(0.5 * (s_start + s_end), s_grid, cong_grid))

        # Freeway passing / overtaking bursts only when local traffic is relatively open, grade is mild, and road is not icy
        eff_burst_prob = seg_style.passing_burst_prob_per_km * seg_w.passing_burst_scale
        if is_hwy and seg.length_m >= 400.0 and eff_burst_prob > 0.0 and mid_c < 0.35 and abs(seg.grade_pct) <= 4.0:
            flow_opp = max(0.0, 1.0 - mid_c / 0.35)
            expected_bursts = eff_burst_prob * (seg.length_m / 1000.0) * flow_opp
            n_bursts = int(rng.poisson(expected_bursts))
            for _ in range(min(n_bursts, 3)):
                b_len = float(rng.uniform(220.0, min(480.0, seg.length_m * 0.6)))
                b_start = float(rng.uniform(s_start + 40.0, max(s_start + 50.0, s_end - b_len)))
                b_end = min(s_end, b_start + b_len)
                b0 = int(np.searchsorted(s_grid, b_start))
                b1 = int(np.searchsorted(s_grid, b_end))
                if b1 > b0 + 2:
                    phase = np.linspace(0.0, math.pi, b1 - b0)
                    boost = seg_style.passing_burst_delta_mps * seg_w.highway_speed_factor * np.sin(phase)
                    v_cap[b0:b1] = np.minimum(43.5, v_cap[b0:b1] + boost)

        is_last = seg_idx == len(route.segments) - 1
        if not is_last:
            j_idx = min(n_grid - 1, int(round(s_end / ds)))
            j_cong = float(cong_grid[j_idx])
            is_left = (not is_hwy) and (seg.signed_turn_deg <= -45.0)
            is_right = (not is_hwy) and (seg.signed_turn_deg >= 45.0)

            if seg.turn_angle_deg >= 22.0:
                # Per-turn stochastic lateral-comfort jitter strictly bounded by tire friction cap
                turn_jitter = float(np.clip(rng.normal(1.0, 0.09), 0.78, 1.15))
                lat_comfort = min(
                    seg_style.max_lat_accel_mps2,
                    seg_style.max_lat_accel_mps2 * (0.90 if is_left else 1.0) * turn_jitter,
                )
                v_turn = _corner_speed_mps(seg.turn_angle_deg, lat_comfort)
                c0 = max(0, j_idx - 2)
                c1 = min(n_grid, j_idx + 3)
                v_cap[c0:c1] = np.minimum(v_cap[c0:c1], v_turn)

            light_gap_m = s_end - last_light_s
            same_crossing = light_gap_m < _ONE_CROSSING_M
            if seg.has_signal and not seg.has_stop_sign and not same_crossing:
                last_light_s = s_end

            can_stop = (s_end - last_stop_s) >= min_stop_spacing_m and (total_len - s_end) >= 40.0
            if can_stop:
                # Stops and right-skewed waits grow in congested corridors & bad weather
                profile_sig_mult = forced_traffic.signal_stop_prob_mult if forced_traffic is not None else 1.0
                sig_mult = (0.75 + 0.90 * j_cong) * max(0.0, float(profile_sig_mult))
                dw_mult = seg_w.signal_dwell_mult
                if seg.has_stop_sign:
                    p_full, v_roll = _full_stop_chance_and_roll_mps(seg_style, j_cong, rng)
                    if rng.random() < p_full:
                        dwell = _sample_dwell_lognormal((8.5 + 6.0 * j_cong) * dw_mult, 1.3, 1.0, 45.0, rng)
                        stops.append((s_end, dwell))
                        last_stop_s = s_end
                        turn_stops += 1
                        turn_delay_s += dwell
                    else:
                        v_cap[max(0, j_idx - 1) : j_idx + 1] = np.minimum(v_cap[max(0, j_idx - 1) : j_idx + 1], v_roll)
                elif same_crossing:
                    pass  # the far side of a crossing whose light has already let the driver through
                elif seg.has_signal:
                    # The turn at a wide crossing often comes at its far carriageway, the wait before the first
                    turn_deg, k = seg.signed_turn_deg, seg_idx + 1
                    while k < len(route.segments) - 1 and seg_s_bounds[k][1] - s_end < _ONE_CROSSING_M:
                        turn_deg += route.segments[k].signed_turn_deg
                        k += 1
                    clock = start_time + timedelta(seconds=float(eta_s_grid[j_idx]))
                    p_stop, wait_s = _light_stop_chance_and_wait(
                        seg_style, seg.highway_type, light_gap_m, 0.0 if is_hwy else turn_deg, j_cong,
                        None if forced_traffic is not None else clock.hour + clock.minute / 60.0,
                    )
                    if rng.random() < min(0.95, p_stop * max(0.0, float(profile_sig_mult))):
                        cv_sig = max(0.25, seg_style.stop_dwell_std_s / max(seg_style.stop_dwell_mean_s, 1.0))
                        dwell = _sample_dwell_lognormal(wait_s * dw_mult, cv_sig, 3.0, 150.0, rng)
                        if j_cong > 0.08:
                            dwell += _sample_dwell_lognormal(3.8 * j_cong * dw_mult, 0.45, 0.0, 18.0, rng)
                        stops.append((s_end, dwell))
                        last_stop_s = s_end
                        signal_stops += 1
                        signal_delay_s += dwell
                elif is_left and rng.random() < min(0.60, 0.22 * sig_mult):
                    # Unsignalized left turn across opposing traffic (right-skewed gap acceptance)
                    dwell = _sample_dwell_lognormal((14.0 + 5.5 * j_cong) * dw_mult, 0.80, 3.0, 60.0, rng)
                    stops.append((s_end, dwell))
                    last_stop_s = s_end
                    turn_stops += 1
                    turn_delay_s += dwell
                elif is_right and rng.random() < min(0.30, 0.09 * sig_mult):
                    dwell = _sample_dwell_lognormal((10.0 + 3.0 * j_cong) * dw_mult, 0.80, 2.0, 40.0, rng)
                    stops.append((s_end, dwell))
                    last_stop_s = s_end
                    turn_stops += 1
                    turn_delay_s += dwell
                elif (not is_hwy) and seg.signed_turn_deg == 0.0 and seg.turn_angle_deg >= 60.0 and rng.random() < 0.22 * sig_mult:
                    dwell = _sample_dwell_lognormal(6.0 * dw_mult, 0.45, 2.5, 18.0, rng)
                    stops.append((s_end, dwell))
                    last_stop_s = s_end
                    turn_stops += 1
                    turn_delay_s += dwell

    # Destination stop at the end of the route
    stops.append((total_len, 3.0))

    # 3b. Intentional low-speed creep behavior:
    #  - Parking / driveway pull-out & pull-in creep on non-highway origins/destinations
    #  - Traffic-queue / red-light inch-up creep during long stops in congested corridors
    parking_creep_events = 0
    if total_len >= 250.0:
        if route.segments[0].highway_type not in HIGHWAY_CLASSES:
            pullout_m = float(rng.uniform(14.0, 26.0))
            pullout_v = float(rng.uniform(2.3, 3.4))  # ~5.1-7.6 mph driveway/parking pull-out
            p0_end = int(np.searchsorted(s_grid, pullout_m))
            v_cap[: max(2, p0_end)] = np.minimum(v_cap[: max(2, p0_end)], pullout_v)
            parking_creep_events += 1
        if route.segments[-1].highway_type not in HIGHWAY_CLASSES:
            pullin_m = float(rng.uniform(12.0, 24.0))
            pullin_v = float(rng.uniform(2.0, 3.1))  # ~4.5-6.9 mph parking pull-in
            p1_start = int(np.searchsorted(s_grid, max(0.0, total_len - pullin_m)))
            v_cap[p1_start:] = np.minimum(v_cap[p1_start:], pullin_v)
            parking_creep_events += 1

    # Expand selected congested/long signal stops into a realistic 2-stage queue-compression creep:
    # stop 5-12 m behind the stop line, wait, creep forward at 3.4-5.8 mph, then stop crisply at the line.
    # Each entry in `stop_plan` is (s_stop_m, dwell_s, approach_v_cap_mps | None).
    stop_plan: list[tuple[float, float, float | None]] = []
    queue_creep_events = 0
    prev_stop_s = 0.0
    for idx_st, (s_stop, dwell_s) in enumerate(stops):
        is_dest = idx_st == len(stops) - 1
        st_cong = float(np.interp(s_stop, s_grid, cong_grid))
        can_queue_creep = (
            (not is_dest)
            and dwell_s >= 11.0
            and (st_cong >= 0.18 or dwell_s >= 22.0)
            and (s_stop - prev_stop_s) >= 45.0
        )
        creep_prob = min(0.60, 0.15 + 0.45 * st_cong) if can_queue_creep else 0.0
        if can_queue_creep and float(rng.random()) < creep_prob:
            creep_gap = float(rng.uniform(5.5, 11.5))
            creep_v_cap = float(rng.uniform(1.5, 2.55))  # ~3.4-5.7 mph traffic-queue creep
            wait_1 = round(dwell_s * float(rng.uniform(0.35, 0.58)), 1)
            wait_2 = round(max(3.0, dwell_s - wait_1 - (creep_gap / max(creep_v_cap * 0.65, 0.8))), 1)
            stop_plan.append((s_stop - creep_gap, wait_1, None))
            stop_plan.append((s_stop, wait_2, creep_v_cap))
            queue_creep_events += 1
        else:
            stop_plan.append((s_stop, dwell_s, None))
        prev_stop_s = s_stop

    # 3c. Polyline road-curvature lateral-acceleration speed cap (ramps, switchbacks, canyon bends)
    v_curve_cap, min_curve_radius_m = compute_curvature_speed_cap(
        s_grid=s_grid,
        lat_grid=lat_grid,
        lon_grid=lon_grid,
        hw_grid=hw_grid,
        eff_lat_acc_mps2=eff_style.max_lat_accel_mps2,
        grade_load_factor=grade_load_factor,
        weather_mu=w_cond.road_friction_mu,
    )
    for ci in range(1, len(conds)):
        cap_ci, _ = compute_curvature_speed_cap(
            s_grid=s_grid,
            lat_grid=lat_grid,
            lon_grid=lon_grid,
            hw_grid=hw_grid,
            eff_lat_acc_mps2=cond_styles[ci].max_lat_accel_mps2,
            grade_load_factor=grade_load_factor,
            weather_mu=conds[ci].road_friction_mu,
        )
        v_curve_cap = np.where(cond_idx_grid == ci, cap_ci, v_curve_cap)
    curve_limited_pct = round(float(np.mean(v_curve_cap < (v_cap - 0.5)) * 100.0), 2)
    v_cap = np.minimum(v_cap, v_curve_cap)

    # 4. Backward corner & speed-drop braking envelope (stops are handled cleanly by exact stop-line kinematics)
    v_env = v_cap.copy()
    a_brake_by_cond = [st.nominal_decel_mps2 * 0.85 for st in cond_styles]
    a_brake_plan = a_brake_by_cond[0]
    for k in range(n_grid - 2, -1, -1):
        if weather_varies:
            a_brake_plan = a_brake_by_cond[cond_idx_grid[k]]
        v_max_here = math.sqrt(v_env[k + 1] ** 2 + 2.0 * a_brake_plan * ds)
        if v_env[k] > v_max_here:
            v_env[k] = v_max_here

    # 5. Forward time-stepping integration with virtual lead-vehicle IDM car-following
    # Run natively at 0.05 s for standard 20 Hz trips (<= 80 km) so jerk is natively bounded with zero upsampling error;
    # for long multi-hour corridors or coarser dt_out_s, step at 0.10-0.25 s and PCHIP-upsample smoothly.
    if dt_out_s <= 0.05 and total_len <= 80_000.0:
        dt_sim = 0.05
    elif dt_out_s <= 0.10:
        dt_sim = 0.10
    elif dt_out_s < 0.5:
        dt_sim = 0.20
    else:
        dt_sim = 0.25
    max_steps = int(math.ceil(_sim_time_budget_s(total_len, sum(d for _, d, _ in stop_plan)) / dt_sim))

    t_list: list[float] = []
    v_list: list[float] = []
    s_list: list[float] = []

    s = 0.0
    v = 0.0
    a = 0.0
    eta = 0.0
    dwell_rem = 2.0
    launch = 1.0  # how briskly the driver pulls away this time
    stop_ptr = 0
    lead = VirtualLeadVehicle()
    idm_steps = 0
    aggr_surge_timer = 0.0
    aggr_surge_cooldown = 12.0

    calm_w = float(np.clip((0.85 - eff_style.aggressiveness_z) / 2.0, 0.0, 1.0))
    calm_deep = float(np.clip((calm_w - 0.55) / 0.45, 0.0, 1.0))
    ou_decay = math.exp(-dt_sim / max(eff_style.cruise_noise_tau_s, 1.0))
    ou_scale_by_cond = [
        eff_style.cruise_noise_std_mps * c.highway_speed_factor * math.sqrt(max(0.0, 1.0 - ou_decay * ou_decay)) for c in conds
    ]
    # `w_cond`, `eff_style`, `a_brake_plan` and `ou_scale` follow the surface under the vehicle from here on
    cur_ci = int(cond_idx_grid[0])
    w_cond, eff_style, a_brake_plan, ou_scale = conds[cur_ci], cond_styles[cur_ci], a_brake_by_cond[cur_ci], ou_scale_by_cond[cur_ci]

    prog = get_active_progress()
    if prog is not None:
        prog.report(5.0, "Synthesizing longitudinal kinematics…")

    for step_idx in range(max_steps):
        t = step_idx * dt_sim
        if prog is not None and (step_idx & 255) == 0:
            prog.check_cancelled()
            if total_len > 1.0:
                prog.report(5.0 + 80.0 * min(1.0, s / total_len))
        t_list.append(t)
        v_list.append(v)
        s_list.append(s)

        if stop_ptr >= len(stop_plan):
            if dwell_rem <= 0.0:
                break
            v = 0.0
            a = 0.0
            lead.active = False
            dwell_rem -= dt_sim
            continue

        next_stop_s, next_dwell, creep_approach_cap = stop_plan[stop_ptr]

        if dwell_rem > 0.0:
            v = 0.0
            a = 0.0
            lead.active = False  # Lead car clears intersection while ego waits at signal
            dwell_rem -= dt_sim
            continue

        dist_to_stop = next_stop_s - s
        if dist_to_stop <= 0.15 and v <= 1e-4:
            v = 0.0
            a = 0.0
            lead.active = False
            dwell_rem = next_dwell
            launch = float(np.clip(rng.lognormal(0.0, _LAUNCH_SPREAD), 0.5, 1.8))
            stop_ptr += 1
            continue

        if weather_varies:
            here_ci = int(cond_idx_grid[min(n_grid - 1, max(0, int(round(s / ds))))])
            if here_ci != cur_ci:
                cur_ci = here_ci
                w_cond, eff_style = conds[cur_ci], cond_styles[cur_ci]
                a_brake_plan, ou_scale = a_brake_by_cond[cur_ci], ou_scale_by_cond[cur_ci]

        eta = ou_decay * eta + ou_scale * float(rng.standard_normal())

        v_lim_here = float(np.interp(s, s_grid, v_env))
        lookahead_s = min(total_len, s + max(6.0, v * (1.1 + 1.1 * calm_w)))
        v_lim_ahead = float(np.interp(lookahead_s, s_grid, v_env))
        v_cap_here = float(np.interp(s, s_grid, v_cap))
        v_limit_here = float(np.interp(s, s_grid, v_limit_grid))
        local_cong = float(np.interp(s, s_grid, cong_grid))
        local_grade_pct = float(np.interp(s, s_grid, grade_grid))
        local_therm = float(np.interp(s, s_grid, thermal_derate_grid))
        local_is_hwy = bool(is_hwy_grid[min(n_grid - 1, max(0, int(round(s / ds))))])

        # Step virtual lead vehicle when inside a congested bottleneck or busy corridor (not during queue creep)
        if creep_approach_cap is None:
            has_lead, gap_m, v_lead, v_stream_smooth = lead.step(
                dt=dt_sim,
                ego_s=s,
                ego_v=v,
                local_cong=local_cong,
                v_limit_mps=v_limit_here,
                ego_style=eff_style,
                rng=rng,
                weather=w_cond,
                is_highway=local_is_hwy,
                traffic=forced_traffic,
            )
        else:
            has_lead = False
            gap_m, v_lead, v_stream_smooth = 1e6, 0.0, 0.0

        v_stop_curve = math.sqrt(2.0 * a_brake_plan * max(dist_to_stop, 0.0))

        free_cruise = (not has_lead) and (creep_approach_cap is None) and (v > 4.0) and (dist_to_stop > max(35.0, v * v / (2.0 * a_brake_plan) + 15.0))
        v_target = min(v_lim_here, v_lim_ahead, v_stop_curve)
        if creep_approach_cap is not None:
            v_target = min(v_target, creep_approach_cap)
        elif free_cruise:
            v_target = float(np.clip(v_target + eta, min(3.0, v_cap_here), min(44.0, v_cap_here + 2.5 * w_cond.highway_speed_factor)))

        # Free-road / stop-line desired acceleration (friction-bounded stop capture without velocity snaps)
        cold_fac = cold_soak_accel_factor(start_amb_c, t) if cold_soak_active else 1.0
        a_req_stop = -(v * v) / (2.0 * max(dist_to_stop, 0.12)) if dist_to_stop > 0.0 else -eff_style.max_decel_mps2
        d_stop_trigger = max(3.5, (v * v) / (2.0 * max(a_brake_plan, 0.35)) * 1.24)
        in_stop_capture = (dist_to_stop <= 0.0) or (
            v > 0.02 and (dist_to_stop <= d_stop_trigger or a_req_stop <= -a_brake_plan * 0.72)
        )
        if in_stop_capture:
            # Maintain firm braking down to low speed, then feather smoothly into standstill ("limo stop")
            # so final release jerk at v -> 0 stays bounded while keeping dry 3.5->0 mph stops crisp (<= 2.5 s).
            a_min_firm = -min(
                eff_style.max_decel_mps2,
                max(0.55, (0.85 + 0.45 * min(1.0, v / 2.2)) * w_cond.decel_scale),
            )
            a_cmd = min(a_min_firm, a_req_stop * 1.06)
            if v < 0.75 and dist_to_stop > -0.45:
                # Smooth brake-pedal release below ~1.7 mph so acceleration tapers cleanly toward -0.22 m/s^2
                a_feather = -(0.22 + 1.10 * (v / 0.75)) * max(0.55, w_cond.decel_scale)
                a_cmd = max(a_cmd, a_feather)
            a_des = max(-eff_style.max_decel_mps2, a_cmd)
            jerk_cap = eff_style.max_jerk_mps3 * 1.35
        elif v < v_target:
            ratio = min(1.0, v / max(v_target, 0.5))
            # Physical uphill gravity pull + summer thermal/altitude derating + power-limited launch
            g_pull = 9.81 * max(0.0, local_grade_pct / 100.0)
            therm_acc_mult = (1.0 + 0.55 * local_therm) if tow_frac > 0.02 else 1.0
            a_nom_eff = max(0.25, eff_style.nominal_accel_mps2 * launch * cold_fac - g_pull * 0.45 * max(1.0, grade_load_factor) * tow_climb_var * therm_acc_mult)
            if creep_approach_cap is not None:
                a_nom_eff = min(a_nom_eff, 0.85)
            # Gentler with speed on the way up; the small corrections that hold a cruising speed stay as brisk
            halves_at, left = _PULL_ON_FREEWAYS if local_is_hwy else _PULL_ON_STREETS
            a_free = a_nom_eff * min(1.0 - ratio**4, max(left, 1.0 / (1.0 + v / halves_at)))
            if v < 3.0 and v_target > 6.0 and tow_frac <= 0.02:
                a_free = min(eff_style.max_accel_mps2 * cold_fac, a_free * 1.15)
            # Cap acceleration by realistic powertrain peak wheel power (critical under heavy towing)
            a_pwr_cap = max(0.20, (veh_peak_power_kw * 1000.0) / (mass_tot_kg * max(v, 5.5)) - g_pull)
            a_des = min(eff_style.max_accel_mps2 * cold_fac, a_pwr_cap, max(0.0, a_free))
            jerk_cap = eff_style.max_jerk_mps3
        else:
            # Proactive kinematic braking into corners / speed-limit drops so lateral grip caps are respected
            a_env_req = -((v * v - v_lim_ahead * v_lim_ahead) / (2.0 * max(lookahead_s - s, 1.0))) if v > v_lim_ahead else 0.0
            tau_slow = 1.1 + 1.1 * calm_w
            a_prop = -(v - v_target) / tau_slow
            if v > v_lim_here + 0.15:
                a_prop = min(a_prop, -(v - v_lim_here) / 0.40)
            a_des = max(-eff_style.max_decel_mps2, min(0.0, a_prop, a_env_req * 1.15))
            if v > v_cap_here + 0.15:
                jerk_cap = eff_style.max_jerk_mps3 * 1.6
            else:
                jerk_cap = eff_style.max_jerk_mps3 * (1.0 - 0.25 * calm_deep)

        # Blend multi-anticipative IDM car-following constraint when following a virtual lead vehicle
        emergency_follow = False
        if has_lead:
            idm_steps += 1
            if aggr_surge_cooldown > 0.0:
                aggr_surge_cooldown = max(0.0, aggr_surge_cooldown - dt_sim)
            surge_mps = 0.0
            surge_clear_gap = eff_style.idm_min_gap_m + v * eff_style.idm_headway_s * 1.35 + 4.0
            if (
                eff_style.aggressiveness_z > 0.65
                and local_cong >= 0.30
                and v > 2.5
                and dist_to_stop > 60.0
                and gap_m > surge_clear_gap
                and v < v_lead + 2.5
            ):
                if aggr_surge_timer > 0.0:
                    aggr_surge_timer = max(0.0, aggr_surge_timer - dt_sim)
                    # Impatient lane-probe surge strictly within verified true headway margin
                    surge_mps = min(4.0, eff_style.passing_burst_delta_mps * 0.60)
                    if aggr_surge_timer <= 0.0:
                        aggr_surge_cooldown = float(rng.uniform(14.0, 32.0))
                elif aggr_surge_cooldown <= 0.0 and rng.random() < 0.065 * dt_sim:
                    aggr_surge_timer = float(rng.uniform(3.0, 6.5))
            else:
                aggr_surge_timer = 0.0

            a_follow = idm_follow_accel(
                v=v,
                v_target=max(v_target, 1.0),
                gap_m=gap_m,
                v_lead=v_lead,
                style=eff_style,
                v_stream_smooth=v_stream_smooth,
                aggressive_surge_mps=surge_mps,
            )
            if gap_m < max(2.2, eff_style.idm_min_gap_m + 0.8) and v > v_lead:
                emergency_follow = True
            if a_follow < a_des:
                a_des = a_follow
                if emergency_follow:
                    jerk_cap = eff_style.max_jerk_mps3 * 2.5
                elif a_follow < -eff_style.nominal_decel_mps2:
                    jerk_cap = eff_style.max_jerk_mps3 * 1.35
                elif calm_deep > 0.0:
                    jerk_cap = eff_style.max_jerk_mps3 * (1.0 - 0.35 * calm_deep)

        da_max = jerk_cap * dt_sim
        a = float(np.clip(a_des, a - da_max, a + da_max))

        # Clamp deceleration step cleanly so v_next reaches 0.0 smoothly without overshooting negative
        if v + a * dt_sim <= 0.0:
            a_eff = -v / dt_sim if v > 0.0 else 0.0
            v_next = 0.0
            a = a_eff
        else:
            v_next = v + a * dt_sim
        s_next = min(total_len, s + 0.5 * (v + v_next) * dt_sim)

        # Latch stop cleanly once smoothly decelerated to rest near the stop line (zero teleport, zero snap)
        if in_stop_capture and v_next <= 1e-4 and (dist_to_stop <= 3.5 or s_next >= next_stop_s - 3.5):
            v_next = 0.0
            a = 0.0
            lead.active = False
            dwell_rem = next_dwell
            launch = float(np.clip(rng.lognormal(0.0, _LAUNCH_SPREAD), 0.5, 1.8))
            stop_ptr += 1

        s = s_next
        v = v_next

    truncated = stop_ptr < len(stop_plan)
    if truncated and v > 0.0:
        # Bring a safety-capped trip cleanly to a halt rather than ending mid-motion
        step_k = len(t_list)
        dec_lim = eff_style.max_decel_mps2
        while v > 1e-4:
            v_next = max(0.0, v - min(dec_lim, 1.4) * dt_sim)
            s = min(total_len, s + 0.5 * (v + v_next) * dt_sim)
            v = v_next
            t_list.append(step_k * dt_sim)
            v_list.append(v)
            s_list.append(s)
            step_k += 1
        for _ in range(int(round(2.0 / dt_sim))):
            t_list.append(step_k * dt_sim)
            v_list.append(0.0)
            s_list.append(s)
            step_k += 1

    t_arr = np.asarray(t_list, dtype=float)
    v_arr = np.asarray(v_list, dtype=float)
    s_arr = np.asarray(s_list, dtype=float)

    disruptions_met = []
    if met.items:
        # Time lost on each 5 m against regular traffic there. The longest queue has first claim on a stretch, and
        # keeps 400 m more in which to get back up to speed.
        lost_s = np.diff(np.searchsorted(s_arr, s_grid) * dt_sim) - ds / np.maximum(regular_v[:-1], 1.0)
        lost_s[s_grid[1:] > s_arr[-1]] = 0.0  # not driven
        free = np.ones(len(lost_s), dtype=bool)
        for d in sorted(met.items, key=lambda d: -d.wait_s):
            g0, g1 = np.searchsorted(s_grid, (d.from_m, d.to_m + 400.0))
            if d.from_m >= s_arr[-1]:
                continue
            mine = free[g0:g1].copy()
            free[g0:g1] = False
            disruptions_met.append(
                {
                    "kind": d.kind,
                    "at_km": round(d.from_m / 1000.0, 1),
                    "length_km": round((d.to_m - d.from_m) / 1000.0, 1),
                    "lat": round(d.lat, 4),
                    "lon": round(d.lon, 4),
                    "near": nearest_city(d.lat, d.lon),
                    "delay_min": round(max(0.0, float(lost_s[g0:g1][mine[: len(lost_s[g0:g1])]].sum())) / 60.0, 1),
                }
            )
        disruptions_met.sort(key=lambda d: d["at_km"])

    grade_arr = np.interp(s_arr, s_grid, grade_grid)
    elev_arr = np.interp(s_arr, s_grid, elev_grid)
    lat_arr = np.interp(s_arr, s_grid, lat_grid)
    lon_arr = np.interp(s_arr, s_grid, lon_grid)
    sl_arr = np.interp(s_arr, s_grid, v_limit_grid)
    a_arr = np.gradient(v_arr, dt_sim) if len(v_arr) > 1 else np.zeros_like(v_arr)

    # Compute circular route compass bearing (deg CW from North) via sin/cos interpolation
    # so North-crossing roads (359 deg <-> 1 deg) never wrap through 180 deg (South).
    dlat_g = np.gradient(lat_grid)
    dlon_g = np.gradient(lon_grid) * np.maximum(0.2, np.cos(np.radians(lat_grid)))
    brg_rad_grid = np.arctan2(dlon_g, dlat_g)
    sin_b = np.interp(s_arr, s_grid, np.sin(brg_rad_grid))
    cos_b = np.interp(s_arr, s_grid, np.cos(brg_rad_grid))
    bearing_arr = (np.degrees(np.arctan2(sin_b, cos_b)) + 360.0) % 360.0
    hwy_arr = np.interp(s_arr, s_grid, is_hwy_grid.astype(float)) >= 0.5
    ferry_grid = np.array([h == "ferry" for h in hw_grid], dtype=float)
    ferry_arr = (np.interp(s_arr, s_grid, ferry_grid) >= 0.5).astype(float) if bool(np.any(ferry_grid)) else None

    # Evaluate ambient temperature and projected headwind/crosswind at ~10 s intervals and interpolate
    n_t = len(t_arr)
    if n_t <= 1:
        amb_arr = np.array(
            [temp_model.temperature_at(start_time, elevation_m=float(elev_arr[0]), lat=float(lat_arr[0]), lon=float(lon_arr[0]))],
            dtype=float,
        )
        w_spd0, w_from0 = temp_model.wind_at(start_time, lat=float(lat_arr[0]), lon=float(lon_arr[0]), is_highway=bool(hwy_arr[0]))
        ang0 = math.radians(w_from0 - float(bearing_arr[0]))
        hw_arr = np.array([round(w_spd0 * math.cos(ang0), 2)], dtype=float)
        cw_arr = np.array([round(abs(w_spd0 * math.sin(ang0)), 2)], dtype=float)
    else:
        step_t = max(1, int(round(10.0 / dt_sim)))
        t_idx = np.arange(0, n_t, step_t)
        if t_idx[-1] != n_t - 1:
            t_idx = np.append(t_idx, n_t - 1)
        amb_sparse = np.zeros(len(t_idx), dtype=float)
        hw_sparse = np.zeros(len(t_idx), dtype=float)
        cw_sparse = np.zeros(len(t_idx), dtype=float)
        for j, k in enumerate(t_idx):
            dt_k = start_time + timedelta(seconds=float(t_arr[k]))
            la_k, lo_k = float(lat_arr[k]), float(lon_arr[k])
            amb_sparse[j] = temp_model.temperature_at(dt_k, elevation_m=float(elev_arr[k]), lat=la_k, lon=lo_k)
            w_spd, w_from = temp_model.wind_at(dt_k, lat=la_k, lon=lo_k, is_highway=bool(hwy_arr[k]))
            rel_ang = math.radians(w_from - float(bearing_arr[k]))
            hw_sparse[j] = w_spd * math.cos(rel_ang)
            cw_sparse[j] = abs(w_spd * math.sin(rel_ang))
        amb_arr = np.interp(t_arr, t_arr[t_idx], amb_sparse)
        hw_arr = np.interp(t_arr, t_arr[t_idx], hw_sparse)
        cw_arr = np.interp(t_arr, t_arr[t_idx], cw_sparse)

    # Prepend sampled cold-weather pre-drive cabin warm-up idle segment if active
    if pre_drive_idle_s > 0.0:
        n_idle = int(round(pre_drive_idle_s / dt_sim))
        if n_idle > 0:
            t_idle = np.arange(n_idle, dtype=float) * dt_sim
            shift_s = n_idle * dt_sim
            t_arr = np.concatenate([t_idle, t_arr + shift_s])
            v_arr = np.concatenate([np.zeros(n_idle, dtype=float), v_arr])
            a_arr = np.concatenate([np.zeros(n_idle, dtype=float), a_arr])
            s_arr = np.concatenate([np.zeros(n_idle, dtype=float), s_arr])
            grade_arr = np.concatenate([np.full(n_idle, float(grade_arr[0]), dtype=float), grade_arr])
            elev_arr = np.concatenate([np.full(n_idle, float(elev_arr[0]), dtype=float), elev_arr])
            lat_arr = np.concatenate([np.full(n_idle, float(lat_arr[0]), dtype=float), lat_arr])
            lon_arr = np.concatenate([np.full(n_idle, float(lon_arr[0]), dtype=float), lon_arr])
            sl_arr = np.concatenate([np.full(n_idle, float(sl_arr[0]), dtype=float), sl_arr])
            amb_arr = np.concatenate([np.full(n_idle, float(amb_arr[0]), dtype=float), amb_arr])
            hw_arr = np.concatenate([np.zeros(n_idle, dtype=float), hw_arr])
            cw_arr = np.concatenate([np.zeros(n_idle, dtype=float), cw_arr])
            if ferry_arr is not None:
                ferry_arr = np.concatenate([np.zeros(n_idle, dtype=float), ferry_arr])

    seg_summaries: list[dict[str, object]] = []
    sub_step_m = max(300.0, total_len / 600.0)
    for seg, (s0, s1) in zip(route.segments, seg_s_bounds):
        n_sub = max(1, int(round(seg.length_m / sub_step_m)))
        sub_edges = np.linspace(s0, s1, n_sub + 1)
        for a_s, b_s in zip(sub_edges[:-1], sub_edges[1:]):
            mask = (s_arr >= a_s) & (s_arr <= b_s)
            if np.any(mask):
                v_mean = float(np.mean(v_arr[mask]))
            else:
                v_mean = float(np.interp(0.5 * (a_s + b_s), s_grid, v_cap))
            ratio = float(np.clip(v_mean / max(seg.speed_limit_mps, 1.0), 0.0, 1.4))
            g0 = min(n_grid - 1, int(np.searchsorted(s_grid, a_s, side="left")))
            g1 = int(np.searchsorted(s_grid, b_s, side="right"))
            g1 = min(n_grid - 1, max(g0 + 1, g1))
            step_g = max(1, (g1 - g0) // 6)
            idxs = list(range(g0, g1, step_g)) or [g0]
            if idxs[-1] != g1:
                idxs.append(g1)
            poly = [[round(float(lat_grid[k]), 5), round(float(lon_grid[k]), 5)] for k in idxs]
            seg_summaries.append(
                {
                    "coords": poly,
                    "road_name": seg.road_name,
                    "highway_type": seg.highway_type,
                    "speed_limit_kph": round(seg.speed_limit_mps * 3.6, 1),
                    "mean_speed_kph": round(v_mean * 3.6, 1),
                    "traffic_ratio": round(ratio, 3),
                    "grade_pct": round(seg.grade_pct, 2),
                }
            )

    de_pos = float(np.sum(np.maximum(0.0, np.diff(elev_arr)))) if len(elev_arr) > 1 else 0.0
    de_neg = float(np.sum(np.maximum(0.0, -np.diff(elev_arr)))) if len(elev_arr) > 1 else 0.0

    cycle = DriveCycle(
        trip_id=trip_id,
        time_s=t_arr,
        vel_mps=v_arr,
        accel_mps2=a_arr,
        grade_pct=grade_arr,
        ambient_temp_c=amb_arr,
        dt_s=dt_sim,
        metadata={
            "origin_id": route.origin_id,
            "destination_id": route.destination_id,
            "region": route.region,
            "route_provider": route.provider,
            "driving_style": style.name,
            "driving_tier": style.tier,
            "aggressiveness_z": style.aggressiveness_z,
            "traffic_profile": traffic_obj.name,
            "traffic_profiles_en_route": list(regime_time_s) if forced_traffic is None else [traffic_obj.name],
            "congestion_mean": round(float(np.mean(cong_grid)), 3),
            "congestion_max": round(float(np.max(cong_grid)), 3),
            "disruptions": disruptions_met,
            "idm_active_share": round(idm_steps / max(len(t_arr), 1), 3),
            "signal_stops": signal_stops,
            "signal_delay_s": round(signal_delay_s, 1),
            "turn_stops": turn_stops,
            "turn_delay_s": round(turn_delay_s, 1),
            "parking_creep_events": parking_creep_events,
            "queue_creep_events": queue_creep_events,
            "curve_limited_pct": curve_limited_pct,
            "min_curve_radius_m": min_curve_radius_m,
            "grade_load_factor": round(float(grade_load_factor), 2),
            "tow_climb_variability": round(float(tow_climb_var), 3),
            "tow_thermal_variability": round(float(tow_thermal_var), 3),
            "tow_thermal_trim_mean_kph": round(float(np.mean(thermal_trims_mps) * 3.6), 2) if thermal_trims_mps else 0.0,
            "weather_condition": trip_cond.name,
            "weather_conditions_en_route": [conds[ci].name for ci in dict.fromkeys(seg_cond_idx)],
            "road_friction_mu": round(float(trip_cond.road_friction_mu), 2),
            "weather_speed_factor": round(float(trip_cond.highway_speed_factor), 2),
            "cold_soak_active": cold_soak_active,
            "pre_drive_idle_s": pre_drive_idle_s,
            "elev_min_m": round(float(np.min(elev_arr)), 1),
            "elev_max_m": round(float(np.max(elev_arr)), 1),
            "elevation_gain_m": round(de_pos, 1),
            "elevation_loss_m": round(de_neg, 1),
            "start_time": start_time.isoformat(),
            "route_distance_m": route.total_distance_m,
            "truncated": bool(truncated),
        },
        lat=lat_arr,
        lon=lon_arr,
        speed_limit_mps=sl_arr,
        elevation_m=elev_arr,
        plugged_in=np.zeros(len(t_arr), dtype=float),
        charger_kw=np.zeros(len(t_arr), dtype=float),
        refueling=np.zeros(len(t_arr), dtype=float),
        headwind_mps=hw_arr,
        crosswind_mps=cw_arr,
        route_segments_summary=seg_summaries,
        on_ferry=ferry_arr,
    )
    if route.elevation_substitute:
        # Only present when it applies: the grades of this trip are not those of the real road
        cycle.metadata["elevation_substitute"] = route.elevation_substitute
    out = cycle.resample(dt_out_s)
    if prog is not None:
        prog.report(90.0, "Integrating vehicle road-load & range…")
    if vehicle is not None:
        from drivecycle_gen.vehicle import apply_vehicle_energy_to_cycle, stop_cycle_on_depletion

        soak_cold_frac = float(np.clip(prior_soak_min / 180.0, 0.15, 1.0))
        solar_w_m2 = float(temp_model.solar_irradiance_at(start_time, lat=start_seg.start_lat, lon=start_seg.start_lon))
        res_en = apply_vehicle_energy_to_cycle(
            out,
            vehicle=vehicle,
            init_ev_frac=init_ev_frac,
            init_fuel_frac=init_fuel_frac,
            grade_load_factor=grade_load_factor,
            soak_cold_frac=soak_cold_frac,
            solar_w_m2=solar_w_m2,
            trailer_weight_lbs=trailer_weight_lbs,
            trailer_type=trailer_type,
            init_pack_temp_c=init_pack_temp_c,
            prior_plugged_in=prior_plugged_in,
        )
        if stop_on_empty and res_en.get("energy_depleted"):
            out = stop_cycle_on_depletion(
                out,
                depletion_result=res_en,
                vehicle=vehicle,
                init_ev_frac=init_ev_frac,
                init_fuel_frac=init_fuel_frac,
                grade_load_factor=grade_load_factor,
                soak_cold_frac=soak_cold_frac,
                solar_w_m2=solar_w_m2,
                trailer_weight_lbs=trailer_weight_lbs,
                trailer_type=trailer_type,
                init_pack_temp_c=init_pack_temp_c,
                prior_plugged_in=prior_plugged_in,
            )
    if prog is not None:
        prog.report(100.0)
    return out
