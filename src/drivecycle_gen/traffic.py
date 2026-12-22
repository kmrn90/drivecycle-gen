"""Directional bottleneck congestion fields and virtual lead-vehicle traffic stream models.

Combines:
1. Spatial & directional congestion from real region bottlenecks (interchanges, merges,
   corridors) modulated by smooth weekday AM/PM rush-hour and weekend time-of-day curves.
2. A virtual lead-vehicle traffic-stream generator producing realistic stop-and-go
   accordion waves in heavy bottlenecks, followed by the ego vehicle via the
   Intelligent Driver Model (IDM).

How busy an expressway is by city and hour, and its crashes and roadworks, come from `expressways.py`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from drivecycle_gen.expressways import congestion_from_delay
from drivecycle_gen.models import BottleneckZone, DrivingStyle, TrafficProfile, WeatherCondition


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp * 0.5) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl * 0.5) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def _bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def _direction_weight(travel_bearing_deg: float, peak_bearing_deg: float | None) -> float:
    """Return directional congestion multiplier in [0.55, 1.0].

    Aligned with peak rush direction -> 1.0; opposite (reverse commute) -> 0.55.
    Bidirectional bottlenecks (`peak_bearing_deg is None`) always return 1.0.
    """
    if peak_bearing_deg is None:
        return 1.0
    diff = abs(travel_bearing_deg - peak_bearing_deg) % 360.0
    if diff > 180.0:
        diff = 360.0 - diff
    # cos(0) = +1 -> 1.0; cos(180) = -1 -> 0.55
    align = 0.5 * (1.0 + math.cos(math.radians(diff)))
    return 0.55 + 0.45 * align


_MOTORWAY_CONG_CLASSES = {"motorway", "motorway_link"}
_ARTERIAL_CONG_CLASSES = {"trunk", "trunk_link", "primary", "primary_link"}
_COLLECTOR_CONG_CLASSES = {"secondary", "secondary_link", "tertiary", "tertiary_link"}


def time_of_day_weights(dt: datetime, traffic: TrafficProfile | None = None) -> tuple[float, float, float]:
    """Return continuous (am_peak, pm_peak, midday) congestion weights in [0, 1].

    Calibrated to empirical U.S. weekday/weekend probe-speed profiles:
    - Mon: 0.96x AM, 0.97x PM
    - Tue-Thu: full commuter baseline (Thu PM slightly elevated)
    - Fri: lighter AM (0.84x), earlier & broader PM peak (~16:15), heavier midday
    - Sat: strong midday retail/errand peak (~13:45), quiet early morning
    - Sun: quiet morning, moderate afternoon return wave (~14:30)

    If `traffic` is explicitly forced (e.g. --traffic rush_hour or free_flow),
    the weights reflect that regime while keeping AM/PM directional orientation from `dt`.
    """
    hour = dt.hour + dt.minute / 60.0
    wd = dt.weekday()  # 0=Mon .. 4=Fri, 5=Sat, 6=Sun

    if traffic is not None:
        if traffic.name == "free_flow":
            return 0.0, 0.0, 0.04
        if traffic.name == "moderate":
            return 0.15 if hour < 12.0 else 0.0, 0.15 if hour >= 12.0 else 0.0, 0.65
        if traffic.name == "rush_hour":
            if hour < 12.5:
                return 0.95, 0.0, 0.35
            return 0.0, 0.98, 0.35
        # Custom-named TrafficProfile: derive weights directly from its numeric speed/wave parameters
        # Calibrated against TRAFFIC_PROFILES: free_flow (0.0/0.0/18), moderate (0.035/0.15/12), rush_hour (0.07/0.45/4.5)
        spd_drop = max(0.0, 1.0 - 0.5 * (traffic.highway_speed_factor + traffic.arterial_speed_factor))
        spd_sev = spd_drop / 0.07
        wave_sev = max(0.0, float(traffic.congestion_wave_prob)) / 0.45
        minv_sev = float(np.clip((18.0 - float(traffic.congestion_min_speed_mps)) / 13.5, 0.0, 1.0))
        sev = float(np.clip(max(spd_sev, wave_sev, 0.85 * minv_sev), 0.0, 1.0))
        if sev <= 0.12:
            return 0.0, 0.0, max(0.04, sev * 0.5)
        if sev < 0.75:
            pk = 0.30 * sev
            return (
                pk if hour < 12.0 else 0.0,
                pk if hour >= 12.0 else 0.0,
                float(np.clip(0.35 + 0.60 * sev, 0.0, 0.90)),
            )
        if hour < 12.5:
            return float(min(1.0, 0.75 + 0.20 * sev)), 0.0, 0.35
        return 0.0, float(min(1.0, 0.78 + 0.20 * sev)), 0.35

    if wd < 5:
        if wd == 0:  # Monday
            am = 0.96 * math.exp(-0.5 * ((hour - 8.0) / 0.95) ** 2)
            pm = 0.97 * math.exp(-0.5 * ((hour - 17.25) / 1.10) ** 2)
            midday = 0.52 * math.exp(-0.5 * ((hour - 13.0) / 3.0) ** 2)
        elif wd == 4:  # Friday: lighter AM, earlier & wider PM rush, heavier midday
            am = 0.84 * math.exp(-0.5 * ((hour - 8.05) / 0.95) ** 2)
            pm = min(1.0, 1.05 * math.exp(-0.5 * ((hour - 16.25) / 1.45) ** 2))
            midday = 0.68 * math.exp(-0.5 * ((hour - 13.0) / 3.1) ** 2)
        else:  # Tue / Wed / Thu
            pm_scale = 1.03 if wd == 3 else 1.00
            am = math.exp(-0.5 * ((hour - 8.0) / 0.95) ** 2)
            pm = min(1.0, pm_scale * math.exp(-0.5 * ((hour - 17.25) / 1.12) ** 2))
            midday = 0.56 * math.exp(-0.5 * ((hour - 13.0) / 3.0) ** 2)
        return am, pm, midday

    if wd == 5:  # Saturday: strong midday retail/errand peak
        sat_mid = 0.78 * math.exp(-0.5 * ((hour - 13.75) / 2.55) ** 2)
        return 0.0, 0.0, sat_mid

    # Sunday: quiet morning, moderate afternoon return peak
    sun_mid = 0.52 * math.exp(-0.5 * ((hour - 14.5) / 2.75) ** 2)
    return 0.0, 0.0, sun_mid


# City-centre congestion: from this many crossroads per km of route the streets count as a centre grid, fully
# so 4 more per km on (a Manhattan avenue has 12 per km, a street across it 4 to 5, a suburban arterial 1 to 2). At the height of the rush such a grid adds CORE_PEAK_CONGESTION to the road's own, and
# through the working day CORE_MIDDAY_CONGESTION times the midday weight (which tops out near 0.56). Set so
# that a drive down Manhattan averages about 10 mph in the rush, 13 at midday and 20 at night (25 before, at
# any hour; taxis there average 7-9 by day), while a centre with half the crossroads slows only a little.
CORE_FROM_CROSSROADS_PER_KM = 3.0
CORE_PEAK_CONGESTION = 0.70
CORE_MIDDAY_CONGESTION = 0.90


def road_class_congestion_baseline(
    highway_type: str,
    am_w: float,
    pm_w: float,
    mid_w: float,
    surge_w: float,
    weather_boost: float,
    is_weekend: bool,
) -> float:
    """Return ambient baseline congestion c0(road_class, time, day) before localized bottlenecks.

    Differentiates urban arterials (high midday/Saturday retail & commute corridor friction),
    suburban collectors, interstates (bottleneck-driven), and quiet residential streets.
    """
    peak_w = max(am_w, pm_w)
    if highway_type in _MOTORWAY_CONG_CLASSES:
        return 0.03 * mid_w + 0.09 * peak_w + 0.16 * surge_w + 0.55 * weather_boost
    if highway_type in _ARTERIAL_CONG_CLASSES:
        mid_coeff = 0.26 if is_weekend else 0.16
        return mid_coeff * mid_w + 0.28 * peak_w + 0.08 * surge_w + 0.60 * weather_boost
    if highway_type in _COLLECTOR_CONG_CLASSES:
        mid_coeff = 0.15 if is_weekend else 0.09
        return mid_coeff * mid_w + 0.17 * peak_w + 0.04 * surge_w + 0.48 * weather_boost
    return 0.015 * mid_w + 0.03 * peak_w + 0.22 * weather_boost


def seasonal_corridor_surge(
    dt: datetime,
    region_name: str = "",
) -> tuple[float, float | None]:
    """Return `(surge_weight, peak_bearing_deg)` for real seasonal weekend recreation surges.

    Models:
    - Colorado I-70 winter ski traffic (Dec-Mar): Sat/Sun AM westbound (06:00-10:30, bearing 270 deg)
      heading to Summit/Vail resorts and Sun PM eastbound (13:30-18:30, bearing 90 deg) returning to Denver.
    - Great Lakes summer vacation traffic (Jun-Aug): Fri PM northbound (14:30-19:30, bearing 350 deg)
      and Sun PM southbound (13:30-18:30, bearing 170 deg).
    """
    hour = dt.hour + dt.minute / 60.0
    wd = dt.weekday()  # 0=Mon .. 4=Fri, 5=Sat, 6=Sun
    month = dt.month

    if "colorado" in region_name or "i70" in region_name:
        if month in (12, 1, 2, 3):
            if wd in (5, 6) and 5.5 <= hour <= 11.5:
                w = 0.78 * math.exp(-0.5 * ((hour - 8.0) / 1.35) ** 2)
                return w, 270.0
            if wd == 6 and 12.5 <= hour <= 19.5:
                w = 0.85 * math.exp(-0.5 * ((hour - 16.0) / 1.50) ** 2)
                return w, 90.0
        elif month in (6, 7, 8) and wd == 6 and 13.0 <= hour <= 19.0:
            w = 0.45 * math.exp(-0.5 * ((hour - 16.0) / 1.60) ** 2)
            return w, 90.0

    if "great_lakes" in region_name and month in (6, 7, 8):
        if wd == 4 and 14.0 <= hour <= 20.0:
            w = 0.55 * math.exp(-0.5 * ((hour - 17.0) / 1.50) ** 2)
            return w, 350.0
        if wd == 6 and 13.0 <= hour <= 19.0:
            w = 0.60 * math.exp(-0.5 * ((hour - 16.0) / 1.50) ** 2)
            return w, 170.0

    return 0.0, None


def compute_route_congestion(
    s_grid: np.ndarray,
    lat_grid: np.ndarray,
    lon_grid: np.ndarray,
    hw_grid: list[str],
    dt: datetime,
    bottlenecks: list[BottleneckZone],
    traffic: TrafficProfile | None = None,
    rng: np.random.Generator | None = None,
    weather: WeatherCondition | None = None,
    region_name: str = "",
    eta_s_grid: np.ndarray | None = None,
    weather_boost_grid: np.ndarray | None = None,
    core_grid: np.ndarray | None = None,
    expressway_delay_grid: np.ndarray | None = None,
) -> np.ndarray:
    """Compute local congestion severity c(s) in [0, 1] along the spatial grid.

    `core_grid` is how built-up each point is, in crossroads per km (`RouteSegment.crossroads_per_km`). In a
    city-centre grid the streets fill up between the lights at busy hours, whatever class of road they are.

    `expressway_delay_grid` is the regular delay on expressways by place and hour (`expressways.py`). With it, and
    no forced `traffic`, expressways get neither the same rush-hour level everywhere nor the stray slowdowns below.

    `weather` is the road surface for the whole route. When the surface changes along the way, pass
    `weather_boost_grid` instead: each grid point's `WeatherCondition.congestion_boost`.

    When `eta_s_grid` is provided (estimated elapsed seconds along `s_grid`), time-of-day
    and seasonal corridor congestion weights are evaluated at each point's arrival time
    `dt + eta_s_grid[k]` instead of freezing at departure time.

    - 0.00 - 0.18: Free-flow (no constraining lead vehicle)
    - 0.18 - 0.50: Moderate traffic stream (headway interaction, gentle slowdowns)
    - 0.50 - 0.72: Heavy traffic (sustained slowdowns + mild accordion oscillations)
    - 0.72 - 1.00: Severe bottleneck jam (stop-crawl-stop freeway/corridor queues)
    """
    n = len(s_grid)
    if n < 2:
        return np.zeros(n, dtype=float)
    if rng is None:
        rng = np.random.default_rng(0)

    from datetime import timedelta

    use_dynamic_eta = eta_s_grid is not None and len(eta_s_grid) == n and float(eta_s_grid[-1]) >= 300.0
    weather_boost = weather.congestion_boost if weather is not None else 0.0
    if weather_boost_grid is not None and len(weather_boost_grid) == n:
        wb_grid = np.asarray(weather_boost_grid, dtype=float)
        weather_boost = float(np.max(wb_grid))  # the worst stretch sets how likely stray slowdowns are
    else:
        wb_grid = None

    # Day-to-day traffic variability (+/- 15% multiplier across the trip)
    day_factor = float(np.clip(rng.normal(1.0, 0.12), 0.72, 1.28))

    # Compute local travel bearing along the route (using ~100 m lookahead for stability)
    step_idx = max(1, int(round(100.0 / max(float(s_grid[1] - s_grid[0]), 1.0))))
    bearings = np.zeros(n, dtype=float)
    for k in range(n):
        k2 = min(n - 1, k + step_idx)
        k1 = max(0, k2 - step_idx)
        if k2 > k1:
            bearings[k] = _bearing_deg(float(lat_grid[k1]), float(lon_grid[k1]), float(lat_grid[k2]), float(lon_grid[k2]))

    # Spatial sampling every 10th grid point (~50 m) for dynamic ETA weights & bottlenecks
    sample_idx = np.arange(0, n, 10)
    if sample_idx[-1] != n - 1:
        sample_idx = np.append(sample_idx, n - 1)

    if use_dynamic_eta:
        # Precompute time-of-day & seasonal surge weights at each spatial sample's arrival timestamp
        am_s = np.empty(len(sample_idx), dtype=float)
        pm_s = np.empty(len(sample_idx), dtype=float)
        mid_s = np.empty(len(sample_idx), dtype=float)
        surge_s = np.empty(len(sample_idx), dtype=float)
        surge_brgs: list[float | None] = [None] * len(sample_idx)
        wknd_s = np.zeros(len(sample_idx), dtype=bool)
        for j, idx in enumerate(sample_idx):
            dt_j = dt + timedelta(seconds=float(eta_s_grid[idx]))  # type: ignore[index]
            a_j, p_j, m_j = time_of_day_weights(dt_j, traffic=traffic)
            sw_j, sb_j = seasonal_corridor_surge(dt_j, region_name=region_name) if traffic is None else (0.0, None)
            am_s[j], pm_s[j], mid_s[j], surge_s[j] = a_j, p_j, m_j, sw_j
            surge_brgs[j] = sb_j
            wknd_s[j] = dt_j.weekday() >= 5
        base_samples = np.empty(len(sample_idx), dtype=float)
        for j, idx in enumerate(sample_idx):
            base_samples[j] = road_class_congestion_baseline(
                hw_grid[idx], float(am_s[j]), float(pm_s[j]), float(mid_s[j]),
                float(surge_s[j]), weather_boost if wb_grid is None else float(wb_grid[idx]), bool(wknd_s[j]),
            ) * day_factor
        cong = np.interp(np.arange(n), sample_idx, base_samples)
        peak_intensity = float(max(
            float(np.max(am_s)), float(np.max(pm_s)), 0.45 * float(np.max(mid_s)),
            float(np.max(surge_s)), 0.75 * weather_boost,
        ))
    else:
        am_w, pm_w, mid_w = time_of_day_weights(dt, traffic=traffic)
        surge_w, surge_brg = seasonal_corridor_surge(dt, region_name=region_name) if traffic is None else (0.0, None)
        is_weekend = dt.weekday() >= 5
        hw_base_cache: dict[tuple[str, float], float] = {}
        cong = np.empty(n, dtype=float)
        for k in range(n):
            hw_k = hw_grid[k]
            wb_k = weather_boost if wb_grid is None else float(wb_grid[k])
            b = hw_base_cache.get((hw_k, wb_k))
            if b is None:
                b = road_class_congestion_baseline(hw_k, am_w, pm_w, mid_w, surge_w, wb_k, is_weekend)
                hw_base_cache[(hw_k, wb_k)] = b
            cong[k] = b * day_factor
        peak_intensity = max(am_w, pm_w, 0.45 * mid_w, surge_w, 0.75 * weather_boost)

    on_expressway = None
    if expressway_delay_grid is not None and len(expressway_delay_grid) == n:
        on_expressway = np.array([h in _MOTORWAY_CONG_CLASSES for h in hw_grid])
        if traffic is None:
            # Only the seasonal and weather parts of the road's own level stay; place and hour come from the delay
            if use_dynamic_eta:
                hourly = np.interp(np.arange(n), sample_idx, 0.03 * mid_s + 0.09 * np.maximum(am_s, pm_s))
            else:
                hourly = np.full(n, 0.03 * mid_w + 0.09 * max(am_w, pm_w))
            cong = np.where(on_expressway, np.maximum(0.0, cong - hourly * day_factor), cong)
        cong = cong + np.where(on_expressway, congestion_from_delay(np.asarray(expressway_delay_grid) * day_factor), 0.0)

    if core_grid is not None and len(core_grid) == n:
        core = np.clip((np.asarray(core_grid, dtype=float) - CORE_FROM_CROSSROADS_PER_KM) / 4.0, 0.0, 1.0)
        if bool(np.any(core > 0.0)):
            if use_dynamic_eta:
                peak_k = np.interp(np.arange(n), sample_idx, np.maximum(am_s, pm_s))
                mid_k = np.interp(np.arange(n), sample_idx, mid_s)
            else:
                peak_k, mid_k = max(am_w, pm_w), mid_w
            cong = cong + core * np.maximum(CORE_PEAK_CONGESTION * peak_k, CORE_MIDDAY_CONGESTION * mid_k) * day_factor

    if bottlenecks:
        bn_vals = np.zeros(len(sample_idx), dtype=float)
        for j, idx in enumerate(sample_idx):
            lat_k, lon_k = float(lat_grid[idx]), float(lon_grid[idx])
            hw_k = hw_grid[idx]
            brg_k = float(bearings[idx])
            wb_j = weather_boost if wb_grid is None else float(wb_grid[idx])
            if use_dynamic_eta:
                am_j, pm_j, mid_j, surge_j, sbrg_j = float(am_s[j]), float(pm_s[j]), float(mid_s[j]), float(surge_s[j]), surge_brgs[j]
            else:
                am_j, pm_j, mid_j, surge_j, sbrg_j = am_w, pm_w, mid_w, surge_w, surge_brg
            best_c = 0.0
            for bn in bottlenecks:
                if bn.road_classes and hw_k not in bn.road_classes:
                    continue
                d_m = _haversine_m(lat_k, lon_k, bn.lat, bn.lon)
                if d_m > bn.radius_m * 2.2:
                    continue
                spatial = math.exp(-0.5 * (d_m / max(bn.radius_m * 0.72, 100.0)) ** 2)
                am_dir = _direction_weight(brg_k, bn.am_peak_bearing_deg)
                pm_peak_brg = (bn.am_peak_bearing_deg + 180.0) % 360.0 if bn.am_peak_bearing_deg is not None else None
                pm_dir = _direction_weight(brg_k, pm_peak_brg)
                surge_dir = _direction_weight(brg_k, sbrg_j) if surge_j > 0.0 else 0.0
                c_here = spatial * max(
                    am_j * bn.am_severity * am_dir,
                    pm_j * bn.pm_severity * pm_dir,
                    mid_j * bn.midday_severity,
                    surge_j * max(bn.am_severity, bn.pm_severity) * surge_dir,
                )
                if wb_j > 0.0 and c_here > 0.05:
                    c_here = min(1.0, c_here + spatial * wb_j * 0.85)
                if c_here > best_c:
                    best_c = c_here
            bn_vals[j] = best_c * day_factor
        cong = np.maximum(cong, np.interp(np.arange(n), sample_idx, bn_vals))

    # Add occasional stochastic localized slowdowns (scaled by TrafficProfile.congestion_wave_prob when forced)
    wave_scale = 1.0 if traffic is None else float(np.clip(traffic.congestion_wave_prob * 2.2, 0.0, 2.2))
    total_len = float(s_grid[-1])
    if peak_intensity > 0.25 and wave_scale > 0.0 and total_len >= 1500.0:
        n_events = int(rng.poisson(0.08 * (total_len / 1000.0) * peak_intensity * wave_scale))
        for _ in range(min(n_events, 3)):
            ev_center = float(rng.uniform(400.0, total_len - 400.0))
            ev_rad = float(rng.uniform(300.0, 900.0))
            ev_sev = float(rng.uniform(0.35, 0.80)) * peak_intensity
            bump = ev_sev * np.exp(-0.5 * ((s_grid - ev_center) / ev_rad) ** 2)
            if on_expressway is not None and traffic is None:
                bump = np.where(on_expressway, 0.0, bump)  # there, crashes and roadworks slow traffic instead
            cong = np.maximum(cong, bump)

    return np.clip(cong, 0.0, 1.0)


@dataclass
class VirtualLeadVehicle:
    """Aperiodic stochastic traffic stream for realistic IDM car-following.

    Replaces artificial periodic sine-wave oscillations with an empirical
    Ornstein-Uhlenbeck + Markov shockwave stream:
    - Urban arterials hold steady congested platoon speeds between traffic signals
      with only gentle, slow speed drift (stops come from actual intersections).
    - Congested freeways (`c >= 0.52`) cruise in steady congested plateaus punctuated
      by irregular, aperiodic braking shockwaves (separated by 25-75 s refractory
      cooldowns) and occasional full crawl-to-stop holds in severe jams (`c >= 0.74`).
    - Maintains a low-pass-filtered `stream_mean_v` for multi-anticipative calm drivers
      who look several vehicles ahead and damp upstream ripples in their headway buffer.
    """

    active: bool = False
    s: float = 0.0
    v: float = 0.0
    a: float = 0.0
    ou_noise: float = 0.0
    stream_mean_v: float = 0.0
    shock_timer: float = 0.0
    shock_target_ratio: float = 1.0
    shock_cooldown: float = 20.0
    stop_timer: float = 0.0
    veh_length_m: float = 4.6

    def step(
        self,
        dt: float,
        ego_s: float,
        ego_v: float,
        local_cong: float,
        v_limit_mps: float,
        ego_style: DrivingStyle,
        rng: np.random.Generator,
        weather: WeatherCondition | None = None,
        is_highway: bool = True,
        traffic: TrafficProfile | None = None,
    ) -> tuple[bool, float, float, float]:
        """Advance the virtual lead vehicle one step.

        Returns `(is_constraining, net_gap_m, lead_vel_mps, smooth_stream_vel_mps)`.
        """
        engage_thresh = 0.24
        disengage_thresh = 0.16
        w_spd = weather.highway_speed_factor if weather is not None else 1.0
        w_acc = weather.accel_scale if weather is not None else 1.0
        w_dec = weather.decel_scale if weather is not None else 1.0
        eff_v_lim = v_limit_mps * w_spd

        base_stream_v = self._target_stream_speed(local_cong, eff_v_lim)
        if traffic is not None and local_cong >= engage_thresh:
            min_v_floor = max(0.0, float(traffic.congestion_min_speed_mps)) * w_spd
            base_stream_v = max(base_stream_v, min(eff_v_lim, min_v_floor))

        if not self.active:
            if local_cong < engage_thresh:
                return False, 1e6, eff_v_lim, eff_v_lim
            # Spawn lead vehicle cleanly ahead at generous preview headway (ego_style already includes weather headway_mult)
            init_gap = max(25.0, ego_style.idm_min_gap_m + ego_v * (ego_style.idm_headway_s + 1.5))
            self.active = True
            self.s = ego_s + self.veh_length_m + init_gap
            self.v = max(0.0, min(ego_v + 1.5, max(base_stream_v, ego_v * 0.92)))
            self.stream_mean_v = self.v
            self.a = 0.0
            self.ou_noise = 0.0
            self.shock_timer = 0.0
            self.shock_target_ratio = 1.0
            self.shock_cooldown = float(rng.uniform(18.0, 50.0))
            self.stop_timer = 0.0
        elif local_cong < disengage_thresh and (self.s - ego_s - self.veh_length_m) > 60.0:
            self.active = False
            return False, 1e6, eff_v_lim, eff_v_lim

        # Slow Ornstein-Uhlenbeck stream drift (aperiodic, tau = 22 s; very mild on arterials)
        ou_tau = 22.0
        ou_decay = math.exp(-dt / ou_tau)
        ou_std = (0.55 + 1.15 * local_cong) if is_highway else (0.35 + 0.45 * local_cong)
        self.ou_noise = ou_decay * self.ou_noise + ou_std * math.sqrt(max(0.0, 1.0 - ou_decay * ou_decay)) * float(rng.standard_normal())

        if self.shock_cooldown > 0.0:
            self.shock_cooldown = max(0.0, self.shock_cooldown - dt)

        # In open stretches below disengage_thresh, lead vehicle pulls away cleanly so traffic opens up
        if local_cong < disengage_thresh:
            self.stop_timer = 0.0
            self.shock_timer = 0.0
            v_des = max(eff_v_lim * 1.15, ego_v + 4.5)
        elif self.stop_timer > 0.0:
            self.stop_timer = max(0.0, self.stop_timer - dt)
            v_des = 0.0
        elif self.shock_timer > 0.0:
            self.shock_timer = max(0.0, self.shock_timer - dt)
            v_des = max(0.0, base_stream_v * self.shock_target_ratio + 0.35 * self.ou_noise)
            if self.shock_timer <= 0.0:
                self.shock_cooldown = float(rng.uniform(28.0, 75.0))
        else:
            # Irregular, aperiodic freeway shockwaves only in heavy/severe congestion (never metronomic)
            wave_mult = 1.0 if traffic is None else max(0.0, float(traffic.congestion_wave_prob) / 0.55)
            if is_highway and local_cong >= 0.52 and self.shock_cooldown <= 0.0 and wave_mult > 0.0:
                # Mean interval between shockwaves: ~75 s at c=0.55 down to ~35 s at c=0.90
                rate_per_s = (0.010 + 0.025 * (local_cong - 0.52) / 0.48) * wave_mult
                if rng.random() < rate_per_s * dt:
                    allow_full_stop = traffic is None or traffic.congestion_min_speed_mps <= 2.5
                    if allow_full_stop and local_cong >= 0.74 and rng.random() < 0.45:
                        self.stop_timer = float(rng.uniform(3.5, 10.5))
                        self.shock_cooldown = float(rng.uniform(30.0, 70.0))
                        v_des = 0.0
                    else:
                        self.shock_timer = float(rng.uniform(9.0, 24.0))
                        self.shock_target_ratio = float(rng.uniform(0.32, 0.65))
                        min_shock_v = (
                            min(base_stream_v, max(0.0, float(traffic.congestion_min_speed_mps) * w_spd))
                            if traffic is not None
                            else 0.0
                        )
                        v_des = max(min_shock_v, base_stream_v * self.shock_target_ratio)
                else:
                    v_des = max(0.0, base_stream_v + self.ou_noise)
            else:
                v_des = max(0.0, base_stream_v + self.ou_noise)

        # Smooth physical lead-car longitudinal dynamics (scaled by road friction, never pushed forward by ego)
        a_cmd = np.clip((v_des - self.v) / 2.8, -2.8 * w_dec, 2.0 * w_acc)
        self.a = float(np.clip(a_cmd, self.a - 2.0 * dt, self.a + 2.0 * dt))
        v_next = max(0.0, self.v + self.a * dt)
        self.s = self.s + 0.5 * (self.v + v_next) * dt
        self.v = v_next

        # Multi-vehicle smoothed stream velocity (calm drivers look ~28 s / 5-6 cars ahead)
        calm_w = float(np.clip((0.85 - ego_style.aggressiveness_z) / 2.0, 0.0, 1.0))
        tau_smooth = 10.0 + 18.0 * calm_w
        alpha_smooth = min(1.0, dt / tau_smooth)
        self.stream_mean_v = (1.0 - alpha_smooth) * self.stream_mean_v + alpha_smooth * self.v

        gap = self.s - ego_s - self.veh_length_m
        if gap > 95.0 and local_cong < engage_thresh:
            self.active = False
            return False, 1e6, eff_v_lim, eff_v_lim
        return True, gap, self.v, self.stream_mean_v

    @staticmethod
    def _target_stream_speed(local_cong: float, v_limit_mps: float) -> float:
        """Fundamental-diagram mean traffic stream speed as a function of congestion c in [0, 1]."""
        c = float(np.clip(local_cong, 0.0, 1.0))
        # c=0.20 -> ~0.90*v_lim, c=0.50 -> ~0.60*v_lim, c=0.75 -> ~0.29*v_lim, c=0.90 -> ~0.12*v_lim
        mean_ratio = max(0.08, 1.0 - 1.08 * (c ** 1.45))
        return max(0.0, v_limit_mps * mean_ratio)


def idm_follow_accel(
    v: float,
    v_target: float,
    gap_m: float,
    v_lead: float,
    style: DrivingStyle,
    v_stream_smooth: float | None = None,
    aggressive_surge_mps: float = 0.0,
) -> float:
    """Compute multi-anticipative Intelligent Driver Model (IDM) longitudinal acceleration (m/s^2).

    Models real-world string stability differences across driver tiers:
    - Calm drivers (`z < -0.5`, headway ~1.8-2.1 s) look multiple vehicles ahead
      (`v_stream_smooth`), cap chase speed near the smoothed platoon average, and absorb
      upstream ripples inside their generous gap buffer (string-stable, smooth trace).
    - Moderate drivers (`-0.5 <= z <= 0.65`) damp ripples mildly while tracking the stream.
    - Aggressive drivers (`z > 0.65`, headway ~0.65-0.85 s) track the immediate bumper
      tightly, accelerate assertively into brief gaps, and brake late (rubber-banding).
    """
    a_nom = max(0.5, style.nominal_accel_mps2)
    b_nom = max(0.5, style.nominal_decel_mps2)

    # Continuous calm-to-aggressive damping weight: 1.0 = very calm, 0.0 = very aggressive
    calm_w = float(np.clip((0.85 - style.aggressiveness_z) / 2.0, 0.0, 1.0))
    calm_deep = float(np.clip((calm_w - 0.55) / 0.45, 0.0, 1.0))

    # Multi-anticipation: calm drivers blend lead speed strongly with smoothed multi-car stream speed
    # and absorb upstream ripples inside their large headway buffer; aggressive drivers track bumper-to-bumper
    v_lead_eff = v_lead
    v_des_eff = v_target
    if v_stream_smooth is not None:
        safe_gap_ref = style.idm_min_gap_m + max(4.0, v * 0.85)
        gap_margin = float(np.clip((gap_m - safe_gap_ref) / max(10.0, safe_gap_ref), 0.0, 1.0))
        if calm_w > 0.25:
            # Deeply calm drivers filter out short-term dips/surges strongly when safe gap exists
            blend = min(0.92, calm_w * (0.72 + 0.20 * calm_deep) * (0.25 * calm_deep + (1.0 - 0.25 * calm_deep) * gap_margin))
            v_lead_eff = (1.0 - blend) * v_lead + blend * v_stream_smooth
            # Calm drivers hold near the steady platoon flow instead of lunging into transient openings
            platoon_margin = (0.4 + 2.8 * (1.0 - calm_w))
            v_des_eff = min(v_target, max(v_stream_smooth + platoon_margin, v_lead_eff + 0.4))
        elif (
            aggressive_surge_mps > 0.0
            and gap_m > style.idm_min_gap_m + v * style.idm_headway_s * 1.35 + 4.0
            and v < v_lead + 3.0
        ):
            # Aggressive drivers accelerate impatiently only into genuine open headway before braking late
            v_des_eff = min(v_target + aggressive_surge_mps, v_target * 1.15)

    dv = v - v_lead_eff
    # Calm drivers use softer acceleration & closing-rate gain in traffic (strong string stability)
    a_nom_eff = a_nom * (1.0 - 0.38 * calm_deep)
    b_nom_eff = b_nom * (1.0 - 0.22 * calm_deep)
    dv_gain = 0.55 + 0.62 * (1.0 - calm_w)
    s_star = style.idm_min_gap_m + max(
        0.0,
        v * style.idm_headway_s + (v * dv * dv_gain) / (2.0 * math.sqrt(a_nom_eff * b_nom_eff)),
    )
    free_term = (v / max(v_des_eff, 0.5)) ** 4
    interact_term = (s_star / max(gap_m, 0.4)) ** 2
    a_idm = a_nom_eff * (1.0 - free_term - interact_term)

    # Physical braking required to avoid closing past jam gap (always uses true immediate v_lead)
    dv_true = max(0.0, v - v_lead)
    net_clear = max(0.35, gap_m - style.idm_min_gap_m)
    a_kin = -(dv_true ** 2) / (2.0 * net_clear)
    if gap_m < style.idm_min_gap_m + 1.0 and dv_true > 0.05:
        a_idm = min(a_idm, a_kin * 1.35)
    a_floor = -min(style.max_decel_mps2, max(b_nom_eff * (0.88 + 0.32 * (1.0 - calm_w)), abs(a_kin) * 1.35))
    return float(np.clip(a_idm, a_floor, style.max_accel_mps2))
