"""Directional bottleneck congestion fields and virtual lead-vehicle traffic stream models.

Combines:
1. Spatial & directional congestion from real region bottlenecks (interchanges, merges,
   corridors) modulated by smooth weekday AM/PM rush-hour and weekend time-of-day curves.
2. A virtual lead-vehicle traffic-stream generator producing realistic stop-and-go
   accordion waves in heavy bottlenecks, followed by the ego vehicle via the
   Intelligent Driver Model (IDM).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime

import numpy as np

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


def time_of_day_weights(dt: datetime, traffic: TrafficProfile | None = None) -> tuple[float, float, float]:
    """Return continuous (am_peak, pm_peak, midday) congestion weights in [0, 1].

    If `traffic` is explicitly forced (e.g. --traffic rush_hour or free_flow),
    the weights reflect that regime while keeping AM/PM directional orientation from `dt`.
    """
    hour = dt.hour + dt.minute / 60.0
    is_weekday = dt.weekday() < 5

    if traffic is not None:
        if traffic.name == "free_flow":
            return 0.0, 0.0, 0.04
        if traffic.name == "moderate":
            return 0.15 if hour < 12.0 else 0.0, 0.15 if hour >= 12.0 else 0.0, 0.65
        if traffic.name == "rush_hour":
            if hour < 12.5:
                return 0.95, 0.0, 0.35
            return 0.0, 0.98, 0.35

    if is_weekday:
        am = math.exp(-0.5 * ((hour - 8.0) / 0.95) ** 2)
        pm = math.exp(-0.5 * ((hour - 17.25) / 1.10) ** 2)
        midday = 0.55 * math.exp(-0.5 * ((hour - 13.0) / 3.0) ** 2)
        return am, pm, midday

    # Weekend: midday retail/recreation bump, minimal AM/PM commuter peak
    weekend_mid = 0.55 * math.exp(-0.5 * ((hour - 14.0) / 3.0) ** 2)
    return 0.0, 0.0, weekend_mid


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
) -> np.ndarray:
    """Compute local congestion severity c(s) in [0, 1] along the spatial grid.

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

    am_w, pm_w, mid_w = time_of_day_weights(dt, traffic=traffic)
    surge_w, surge_brg = seasonal_corridor_surge(dt, region_name=region_name) if traffic is None else (0.0, None)
    weather_boost = weather.congestion_boost if weather is not None else 0.0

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

    # Ambient corridor baseline (elevated under rain/snow/ice or seasonal ski/vacation surges)
    base_level = 0.03 * mid_w + 0.09 * max(am_w, pm_w) + 0.14 * surge_w + 0.55 * weather_boost
    cong = np.full(n, base_level * day_factor, dtype=float)

    # Spatial bottleneck contributions (sample every 10th grid point = 50 m and interpolate for speed)
    sample_idx = np.arange(0, n, 10)
    if sample_idx[-1] != n - 1:
        sample_idx = np.append(sample_idx, n - 1)

    if bottlenecks:
        bn_vals = np.zeros(len(sample_idx), dtype=float)
        for j, idx in enumerate(sample_idx):
            lat_k, lon_k = float(lat_grid[idx]), float(lon_grid[idx])
            hw_k = hw_grid[idx]
            brg_k = float(bearings[idx])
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
                surge_dir = _direction_weight(brg_k, surge_brg) if surge_w > 0.0 else 0.0
                c_here = spatial * max(
                    am_w * bn.am_severity * am_dir,
                    pm_w * bn.pm_severity * pm_dir,
                    mid_w * bn.midday_severity,
                    surge_w * max(bn.am_severity, bn.pm_severity) * surge_dir,
                )
                if weather_boost > 0.0 and c_here > 0.05:
                    c_here = min(1.0, c_here + spatial * weather_boost * 0.85)
                if c_here > best_c:
                    best_c = c_here
            bn_vals[j] = best_c * day_factor
        cong = np.maximum(cong, np.interp(np.arange(n), sample_idx, bn_vals))

    # Add occasional stochastic localized slowdowns (e.g. merges / minor incidents / weather queues)
    peak_intensity = max(am_w, pm_w, 0.45 * mid_w, surge_w, 0.75 * weather_boost)
    total_len = float(s_grid[-1])
    if peak_intensity > 0.25 and total_len >= 1500.0:
        n_events = int(rng.poisson(0.08 * (total_len / 1000.0) * peak_intensity))
        for _ in range(min(n_events, 3)):
            ev_center = float(rng.uniform(400.0, total_len - 400.0))
            ev_rad = float(rng.uniform(300.0, 900.0))
            ev_sev = float(rng.uniform(0.35, 0.80)) * peak_intensity
            bump = ev_sev * np.exp(-0.5 * ((s_grid - ev_center) / ev_rad) ** 2)
            cong = np.maximum(cong, bump)

    return np.clip(cong, 0.0, 1.0)


@dataclass
class VirtualLeadVehicle:
    """Stochastic lead-vehicle stream for IDM car-following & stop-and-go accordion waves."""

    active: bool = False
    s: float = 0.0
    v: float = 0.0
    a: float = 0.0
    wave_phase: float = 0.0
    wave_omega: float = 0.22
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
    ) -> tuple[bool, float, float]:
        """Advance the virtual lead vehicle one step.

        Returns `(is_constraining, net_gap_m, lead_vel_mps)`.
        """
        engage_thresh = 0.24
        disengage_thresh = 0.16
        w_spd = weather.highway_speed_factor if weather is not None else 1.0
        w_acc = weather.accel_scale if weather is not None else 1.0
        w_dec = weather.decel_scale if weather is not None else 1.0
        w_hdw = weather.headway_mult if weather is not None else 1.0
        eff_v_lim = v_limit_mps * w_spd

        if not self.active:
            if local_cong < engage_thresh:
                return False, 1e6, eff_v_lim
            # Spawn lead vehicle cleanly ahead at generous preview headway so entry is smooth
            stream_v = self._target_stream_speed(local_cong, eff_v_lim, 0.0)
            init_gap = max(25.0, ego_style.idm_min_gap_m + ego_v * (ego_style.idm_headway_s * w_hdw + 1.4))
            self.active = True
            self.s = ego_s + self.veh_length_m + init_gap
            self.v = max(0.0, min(ego_v + 1.5, max(stream_v, ego_v * 0.92)))
            self.a = 0.0
            self.wave_phase = float(rng.uniform(0.0, 2.0 * math.pi))
            self.wave_omega = float(rng.uniform(0.14, 0.30))  # 20-45 s accordion wave period
            self.stop_timer = 0.0
        elif local_cong < disengage_thresh and (self.s - ego_s - self.veh_length_m) > 60.0:
            self.active = False
            return False, 1e6, eff_v_lim

        # Advance accordion wave oscillation
        self.wave_phase += self.wave_omega * dt + float(rng.normal(0.0, 0.04)) * math.sqrt(dt)

        # In open stretches below disengage_thresh, lead vehicle pulls away cleanly so traffic opens up
        if local_cong < disengage_thresh:
            self.stop_timer = 0.0
            v_des = max(eff_v_lim * 1.15, ego_v + 4.5)
        elif self.stop_timer > 0.0:
            self.stop_timer -= dt
            v_des = 0.0
        else:
            # In severe bottleneck jams (c >= 0.72), periodically trigger full freeway crawl-to-stop holds
            if local_cong >= 0.72 and self.v < 6.5 and rng.random() < (0.045 * (local_cong - 0.65) * dt * 10.0):
                self.stop_timer = float(rng.uniform(3.0, 10.0))
                v_des = 0.0
            else:
                v_des = self._target_stream_speed(local_cong, eff_v_lim, math.sin(self.wave_phase))

        # Smooth physical lead-car longitudinal dynamics (scaled by road friction)
        a_cmd = np.clip((v_des - self.v) / 2.2, -3.0 * w_dec, 2.4 * w_acc)
        self.a = float(np.clip(a_cmd, self.a - 2.4 * dt, self.a + 2.4 * dt))
        v_next = max(0.0, self.v + self.a * dt)
        self.s = max(self.s + 0.5 * (self.v + v_next) * dt, ego_s + self.veh_length_m + 1.2)
        self.v = v_next

        gap = max(1.0, self.s - ego_s - self.veh_length_m)
        if gap > 90.0 and local_cong < engage_thresh:
            self.active = False
            return False, 1e6, eff_v_lim
        return True, gap, self.v

    @staticmethod
    def _target_stream_speed(local_cong: float, v_limit_mps: float, wave_sin: float) -> float:
        """Traffic stream mean speed + accordion wave swing as a function of congestion c in [0, 1]."""
        c = float(np.clip(local_cong, 0.0, 1.0))
        # Nonlinear fundamental-diagram drop:
        # c=0.20 -> ~0.92*v_lim, c=0.50 -> ~0.58*v_lim, c=0.75 -> ~0.26*v_lim, c=0.90 -> ~0.12*v_lim
        mean_ratio = max(0.08, 1.0 - 1.08 * (c ** 1.45))
        mean_v = v_limit_mps * mean_ratio
        # Accordion wave amplitude peaks in heavy/severe congestion (c in 0.45..0.90)
        wave_amp = 0.0
        if c >= 0.35:
            wave_amp = min(6.5, 0.48 * mean_v + 2.5 * (c - 0.35))
        return max(0.0, mean_v + wave_amp * wave_sin)


def idm_follow_accel(
    v: float,
    v_target: float,
    gap_m: float,
    v_lead: float,
    style: DrivingStyle,
) -> float:
    """Compute Intelligent Driver Model (IDM) longitudinal acceleration (m/s^2).

    Uses a kinematic safety-floor guard (similar to IDM/CAH) so calm drivers with
    long desired headways damp smoothly near `-nominal_decel_mps2` when gaps are
    still generous, reserving emergency braking for genuine close-range closure.
    """
    a_nom = max(0.5, style.nominal_accel_mps2)
    b_nom = max(0.5, style.nominal_decel_mps2)
    dv = v - v_lead
    s_star = style.idm_min_gap_m + max(
        0.0,
        v * style.idm_headway_s + (v * dv) / (2.0 * math.sqrt(a_nom * b_nom)),
    )
    free_term = (v / max(v_target, 0.5)) ** 4
    interact_term = (s_star / max(gap_m, 0.8)) ** 2
    a_idm = a_nom * (1.0 - free_term - interact_term)

    # Physical braking required to avoid closing past jam gap
    net_clear = max(0.6, gap_m - style.idm_min_gap_m)
    a_kin = -(max(0.0, dv) ** 2) / (2.0 * net_clear)
    a_floor = -min(style.max_decel_mps2, max(b_nom * 1.10, abs(a_kin) * 1.30))
    return float(np.clip(a_idm, a_floor, style.max_accel_mps2))
