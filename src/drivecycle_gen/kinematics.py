"""Longitudinal driver kinematics and time-of-day traffic synthesizer."""

from __future__ import annotations

import math
from datetime import datetime, timedelta

import numpy as np

from drivecycle_gen.models import DriveCycle, DrivingStyle, Route, TrafficProfile
from drivecycle_gen.weather import TemperatureModel, get_temperature_model

HIGHWAY_CLASSES = {"motorway", "motorway_link", "trunk", "trunk_link"}

DRIVING_STYLES: dict[str, DrivingStyle] = {
    "gentle": DrivingStyle(
        name="gentle",
        speed_limit_factor=0.95,
        highway_speed_offset_mps=-1.5,
        max_accel_mps2=2.0,
        nominal_accel_mps2=1.25,
        max_decel_mps2=2.6,
        nominal_decel_mps2=1.45,
        max_jerk_mps3=1.4,
        max_lat_accel_mps2=2.0,
        cruise_noise_std_mps=0.25,
        signal_stop_prob=0.45,
        stop_dwell_mean_s=24.0,
        stop_dwell_std_s=10.0,
    ),
    "mixed": DrivingStyle(
        name="mixed",
        speed_limit_factor=1.03,
        highway_speed_offset_mps=1.5,
        max_accel_mps2=2.8,
        nominal_accel_mps2=1.75,
        max_decel_mps2=3.4,
        nominal_decel_mps2=1.95,
        max_jerk_mps3=2.2,
        max_lat_accel_mps2=2.6,
        cruise_noise_std_mps=0.40,
        signal_stop_prob=0.45,
        stop_dwell_mean_s=21.0,
        stop_dwell_std_s=9.0,
    ),
    "aggressive": DrivingStyle(
        name="aggressive",
        speed_limit_factor=1.10,
        highway_speed_offset_mps=3.5,
        max_accel_mps2=3.8,
        nominal_accel_mps2=2.55,
        max_decel_mps2=4.4,
        nominal_decel_mps2=2.65,
        max_jerk_mps3=3.5,
        max_lat_accel_mps2=3.2,
        cruise_noise_std_mps=0.65,
        signal_stop_prob=0.42,
        stop_dwell_mean_s=18.0,
        stop_dwell_std_s=8.0,
    ),
}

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
        arterial_speed_factor=0.92,
        highway_speed_factor=0.93,
        signal_stop_prob_mult=1.05,
        congestion_wave_prob=0.15,
        congestion_min_speed_mps=12.0,
    ),
    "rush_hour": TrafficProfile(
        name="rush_hour",
        arterial_speed_factor=0.82,
        highway_speed_factor=0.74,
        signal_stop_prob_mult=1.35,
        congestion_wave_prob=0.45,
        congestion_min_speed_mps=4.5,
    ),
}


def get_driving_style(name: str) -> DrivingStyle:
    if name not in DRIVING_STYLES:
        raise KeyError(f"Unknown driving style {name!r}. Available: {sorted(DRIVING_STYLES)}")
    return DRIVING_STYLES[name]


def traffic_for_time_of_day(dt: datetime) -> TrafficProfile:
    """Select a realistic Metro Detroit traffic profile from wall-clock day & hour."""
    is_weekday = dt.weekday() < 5
    hour = dt.hour + dt.minute / 60.0
    if is_weekday and ((7.0 <= hour <= 9.25) or (16.0 <= hour <= 18.5)):
        return TRAFFIC_PROFILES["rush_hour"]
    if (9.25 < hour < 16.0) or (not is_weekday and 11.0 <= hour <= 17.5):
        return TRAFFIC_PROFILES["moderate"]
    return TRAFFIC_PROFILES["free_flow"]


def _corner_speed_mps(turn_angle_deg: float, max_lat_accel_mps2: float) -> float:
    """Target cornering speed for a road junction deflection angle."""
    if turn_angle_deg < 22.0:
        return 100.0
    # Effective turning radius shrinks from ~55 m (gentle 25 deg bend) to ~11 m (90 deg turn)
    frac = min(1.0, max(0.0, (turn_angle_deg - 22.0) / 68.0))
    radius_m = 55.0 * (1.0 - frac) + 11.0 * frac
    return max(3.5, math.sqrt(max_lat_accel_mps2 * radius_m))


def synthesize_drive_cycle(
    route: Route,
    trip_id: str,
    start_time: datetime,
    style: DrivingStyle | str = "mixed",
    traffic: TrafficProfile | str | None = None,
    temp_model: TemperatureModel | None = None,
    dt_out_s: float = 0.05,
    rng: np.random.Generator | None = None,
) -> DriveCycle:
    """Convert a spatial map Route into a physically consistent time-series DriveCycle."""
    if isinstance(style, str):
        style = get_driving_style(style)
    if traffic is None:
        traffic = traffic_for_time_of_day(start_time)
    elif isinstance(traffic, str):
        traffic = TRAFFIC_PROFILES[traffic]
    if temp_model is None:
        temp_model = get_temperature_model("detroit_spring")
    if rng is None:
        rng = np.random.default_rng(0)

    total_len = sum(seg.length_m for seg in route.segments)
    if total_len < 5.0:
        raise ValueError(f"Route {route.origin_id}->{route.destination_id} is too short ({total_len:.1f} m)")

    # 1. Build spatial speed-cap, speed-limit, grade, elevation, and curved lat/lon grids every ds = 5 m
    ds = 5.0
    n_grid = int(math.ceil(total_len / ds)) + 1
    s_grid = np.linspace(0.0, total_len, n_grid)
    v_cap = np.full(n_grid, 15.0, dtype=float)
    v_limit_grid = np.full(n_grid, 15.0, dtype=float)
    grade_grid = np.zeros(n_grid, dtype=float)
    elev_grid = np.full(n_grid, route.segments[0].start_elevation_m, dtype=float)
    lat_grid = np.full(n_grid, route.segments[0].start_lat, dtype=float)
    lon_grid = np.full(n_grid, route.segments[0].start_lon, dtype=float)
    is_hwy_grid = np.zeros(n_grid, dtype=bool)
    seg_s_bounds: list[tuple[float, float]] = []

    # Track scheduled stops: list of (distance_m, dwell_s)
    stops: list[tuple[float, float]] = []
    min_stop_spacing_m = 90.0
    last_stop_s = -min_stop_spacing_m

    s_cursor = 0.0
    for seg_idx, seg in enumerate(route.segments):
        s_next = s_cursor + seg.length_m
        seg_s_bounds.append((s_cursor, s_next))
        i0 = int(np.searchsorted(s_grid, s_cursor, side="left"))
        i1 = n_grid if seg_idx == len(route.segments) - 1 else int(np.searchsorted(s_grid, s_next, side="right"))
        i1 = min(n_grid, max(i0 + 1, i1))

        is_hwy = seg.highway_type in HIGHWAY_CLASSES
        is_hwy_grid[i0:i1] = is_hwy
        v_limit_grid[i0:i1] = seg.speed_limit_mps

        if is_hwy:
            v_target = (seg.speed_limit_mps * style.speed_limit_factor + style.highway_speed_offset_mps) * traffic.highway_speed_factor
        else:
            v_target = seg.speed_limit_mps * style.speed_limit_factor * traffic.arterial_speed_factor
        v_target = float(np.clip(v_target, 4.5, 38.0))
        v_cap[i0:i1] = v_target
        grade_grid[i0:i1] = seg.grade_pct

        # Linearly interpolate elevation and curved lat/lon polyline across the segment
        if i1 > i0:
            local_frac = np.clip((s_grid[i0:i1] - s_cursor) / max(seg.length_m, 1.0), 0.0, 1.0)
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

        # Highway congestion waves during rush hour / moderate traffic
        if is_hwy and seg.length_m >= 500.0 and traffic.congestion_wave_prob > 0.0:
            n_chances = max(1, int(seg.length_m // 1200.0))
            for _ in range(n_chances):
                if rng.random() < traffic.congestion_wave_prob:
                    wave_len = float(rng.uniform(250.0, min(900.0, seg.length_m * 0.7)))
                    wave_start = float(rng.uniform(s_cursor + 50.0, max(s_cursor + 60.0, s_next - wave_len)))
                    wave_end = min(s_next, wave_start + wave_len)
                    w0 = int(np.searchsorted(s_grid, wave_start))
                    w1 = int(np.searchsorted(s_grid, wave_end))
                    if w1 > w0 + 2:
                        phase = np.linspace(0.0, math.pi, w1 - w0)
                        dip_speed = float(rng.uniform(traffic.congestion_min_speed_mps, max(traffic.congestion_min_speed_mps + 2.0, v_target * 0.65)))
                        wave_v = v_target - (v_target - dip_speed) * np.sin(phase)
                        v_cap[w0:w1] = np.minimum(v_cap[w0:w1], wave_v)

        # Evaluate junction behavior at s_next (skip very end, handled as destination stop)
        is_last = seg_idx == len(route.segments) - 1
        if not is_last:
            j_idx = min(n_grid - 1, int(round(s_next / ds)))
            if seg.turn_angle_deg >= 22.0:
                v_turn = _corner_speed_mps(seg.turn_angle_deg, style.max_lat_accel_mps2)
                # Apply corner cap across 15 m around junction
                c0 = max(0, j_idx - 2)
                c1 = min(n_grid, j_idx + 3)
                v_cap[c0:c1] = np.minimum(v_cap[c0:c1], v_turn)

            can_stop = (s_next - last_stop_s) >= min_stop_spacing_m and (total_len - s_next) >= 40.0
            if can_stop:
                if seg.has_stop_sign:
                    dwell = float(rng.uniform(2.5, 5.5))
                    stops.append((s_next, dwell))
                    last_stop_s = s_next
                elif seg.has_signal:
                    p_stop = min(0.95, style.signal_stop_prob * traffic.signal_stop_prob_mult)
                    if rng.random() < p_stop:
                        dwell = float(np.clip(rng.normal(style.stop_dwell_mean_s, style.stop_dwell_std_s), 6.0, 65.0))
                        stops.append((s_next, dwell))
                        last_stop_s = s_next
                elif (not is_hwy) and seg.turn_angle_deg >= 60.0 and rng.random() < 0.25 * traffic.signal_stop_prob_mult:
                    dwell = float(rng.uniform(3.0, 12.0))
                    stops.append((s_next, dwell))
                    last_stop_s = s_next

        s_cursor = s_next

    # Destination stop at the end of the route
    stops.append((total_len, 3.0))

    # 2. Backward braking envelope so the vehicle decelerates naturally into every stop/turn/zone
    v_env = v_cap.copy()
    for s_stop, _ in stops:
        idx = min(n_grid - 1, int(round(s_stop / ds)))
        v_env[idx] = 0.0

    a_brake_plan = style.nominal_decel_mps2 * 0.85
    for k in range(n_grid - 2, -1, -1):
        v_max_here = math.sqrt(v_env[k + 1] ** 2 + 2.0 * a_brake_plan * ds)
        if v_env[k] > v_max_here:
            v_env[k] = v_max_here

    # 3. Forward time-stepping integration (dt_sim = 0.2 s)
    dt_sim = 0.2
    # Safety ceiling on steps so degenerate graphs can never loop infinitely
    max_steps = int(max(3600.0, total_len / 1.5 + sum(d for _, d in stops) + 600.0) / dt_sim)

    t_list: list[float] = []
    v_list: list[float] = []
    s_list: list[float] = []

    t = 0.0
    s = 0.0
    v = 0.0
    a = 0.0
    eta = 0.0
    dwell_rem = 2.0  # brief key-on idle before moving
    stop_ptr = 0

    ou_decay = math.exp(-dt_sim / max(style.cruise_noise_tau_s, 1.0))
    ou_scale = style.cruise_noise_std_mps * math.sqrt(max(0.0, 1.0 - ou_decay * ou_decay))

    for _ in range(max_steps):
        t_list.append(t)
        v_list.append(v)
        s_list.append(s)

        if stop_ptr >= len(stops):
            break

        next_stop_s, next_dwell = stops[stop_ptr]

        if dwell_rem > 0.0:
            v = 0.0
            a = 0.0
            dwell_rem -= dt_sim
            t += dt_sim
            continue

        dist_to_stop = next_stop_s - s
        if dist_to_stop <= 1.5 and v <= style.max_decel_mps2 * dt_sim:
            s = min(total_len, max(s, next_stop_s))
            v = 0.0
            a = 0.0
            dwell_rem = next_dwell
            stop_ptr += 1
            t += dt_sim
            continue

        # Update human cruise speed modulation (OU process)
        eta = ou_decay * eta + ou_scale * float(rng.standard_normal())

        # Spatial envelope lookahead (clamped just short of the stop so we never stall short of the line)
        v_lim_here = float(np.interp(s, s_grid, v_env))
        lookahead_s = min(total_len, s + max(6.0, v * 1.1))
        if next_stop_s > s + 1.0:
            lookahead_s = min(lookahead_s, next_stop_s - 0.5)
        v_lim_ahead = float(np.interp(lookahead_s, s_grid, v_env))
        v_cap_here = float(np.interp(s, s_grid, v_cap))

        v_stop_curve = math.sqrt(2.0 * a_brake_plan * max(dist_to_stop, 0.0))

        # Apply subtle cruise noise only when cruising freely away from stops
        free_cruise = (v > 4.0) and (dist_to_stop > max(35.0, v * v / (2.0 * a_brake_plan) + 15.0))
        v_target = min(v_lim_here, v_lim_ahead, v_stop_curve)
        if free_cruise:
            v_target = float(np.clip(v_target + eta, 3.0, min(39.0, v_cap_here + 2.0)))
        elif dist_to_stop > 1.5:
            # Ensure smooth approach to the stop line instead of stalling early
            v_target = max(v_target, min(1.8, v_stop_curve))

        # Decelerate smoothly along the stopping parabola (with margin for jerk-ramp lag)
        a_req_stop = -(v * v) / (2.0 * max(dist_to_stop, 0.5)) if dist_to_stop > 0.0 else -style.max_decel_mps2
        if dist_to_stop <= 0.0 or (v > 0.05 and a_req_stop <= -a_brake_plan * 0.80):
            a_des = max(-style.max_decel_mps2, min(-0.2, a_req_stop * 1.10))
            jerk_cap = style.max_jerk_mps3 * 1.8
        elif v < v_target:
            # Smooth IDM-inspired acceleration tapering into cruise
            ratio = min(1.0, v / max(v_target, 0.5))
            a_idm = style.nominal_accel_mps2 * (1.0 - ratio**4)
            # Gentle boost off the line for realistic launch feel
            if v < 3.0 and v_target > 6.0:
                a_idm = min(style.max_accel_mps2, a_idm * 1.15)
            a_des = min(style.max_accel_mps2, max(0.0, a_idm))
            jerk_cap = style.max_jerk_mps3
        else:
            # Decelerating to a lower speed zone or corner
            a_des = max(-style.max_decel_mps2, min(0.0, -(v - v_target) / 1.4))
            jerk_cap = style.max_jerk_mps3

        # Apply jerk limit
        da_max = jerk_cap * dt_sim
        a = float(np.clip(a_des, a - da_max, a + da_max))

        v_next = max(0.0, v + a * dt_sim)
        s_next = min(total_len, s + 0.5 * (v + v_next) * dt_sim)

        # Enter stop dwell once smoothly stopped at/near the stop line (never snap velocity discontinuously)
        if s_next >= next_stop_s:
            if v_next <= style.max_decel_mps2 * dt_sim:
                s_next = min(total_len, max(s_next, next_stop_s))
                v_next = 0.0
                a = 0.0
                dwell_rem = next_dwell
                stop_ptr += 1

        s = s_next
        v = v_next
        t += dt_sim

    t_arr = np.asarray(t_list, dtype=float)
    v_arr = np.asarray(v_list, dtype=float)
    s_arr = np.asarray(s_list, dtype=float)

    grade_arr = np.interp(s_arr, s_grid, grade_grid)
    elev_arr = np.interp(s_arr, s_grid, elev_grid)
    lat_arr = np.interp(s_arr, s_grid, lat_grid)
    lon_arr = np.interp(s_arr, s_grid, lon_grid)
    sl_arr = np.interp(s_arr, s_grid, v_limit_grid)
    a_arr = np.gradient(v_arr, dt_sim) if len(v_arr) > 1 else np.zeros_like(v_arr)

    # Ambient temperature along trip (accounting for wall-clock progression & elevation)
    amb_arr = np.array(
        [
            temp_model.temperature_at(start_time + timedelta(seconds=float(tk)), elevation_m=float(ek))
            for tk, ek in zip(t_arr, elev_arr)
        ],
        dtype=float,
    )

    # Build spatially-binned traffic segments (subdividing long highway edges every ~300 m
    # so rush-hour congestion waves show up as Google/Apple Maps color bands along the highway)
    seg_summaries: list[dict[str, object]] = []
    for seg, (s0, s1) in zip(route.segments, seg_s_bounds):
        n_sub = max(1, int(round(seg.length_m / 300.0)))
        sub_edges = np.linspace(s0, s1, n_sub + 1)
        for a_s, b_s in zip(sub_edges[:-1], sub_edges[1:]):
            mask = (s_arr >= a_s) & (s_arr <= b_s)
            if np.any(mask):
                v_mean = float(np.mean(v_arr[mask]))
            else:
                v_mean = float(np.interp(0.5 * (a_s + b_s), s_grid, v_cap))
            ratio = float(np.clip(v_mean / max(seg.speed_limit_mps, 1.0), 0.0, 1.4))
            # Extract polyline coordinates spanning [a_s, b_s]
            g0 = int(np.searchsorted(s_grid, a_s, side="left"))
            g1 = int(np.searchsorted(s_grid, b_s, side="right"))
            g1 = min(n_grid - 1, max(g0 + 1, g1))
            step_g = max(1, (g1 - g0) // 6)
            idxs = list(range(g0, g1, step_g))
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
            "traffic_profile": traffic.name,
            "start_time": start_time.isoformat(),
            "route_distance_m": route.total_distance_m,
        },
        lat=lat_arr,
        lon=lon_arr,
        speed_limit_mps=sl_arr,
        route_segments_summary=seg_summaries,
    )
    return cycle.resample(dt_out_s)
