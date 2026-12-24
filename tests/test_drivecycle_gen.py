"""Unit and integration tests for drivecycle-gen (runs completely offline)."""

from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.io import loadmat

from drivecycle_gen import (
    COLORADO_I70_CORRIDOR,
    GREAT_LAKES_CORRIDOR,
    METRO_DETROIT_NORTH,
    BottleneckZone,
    ClimatologyTemperatureModel,
    OSMnxRouteProvider,
    compute_route_congestion,
    export_schedule,
    generate_fleet,
    generate_road_trip,
    generate_schedule,
    get_driving_style,
    get_temperature_model,
    sample_driver_style,
    synthesize_drive_cycle,
    time_of_day_weights,
    write_map_viewer,
)
from drivecycle_gen.cli import parse_location
from drivecycle_gen.elevation import compute_smoothed_grades
from drivecycle_gen.models import GeoPoint, Route, RouteSegment, RoutingCostConfig, SoakEventRecord, TripEventRecord
from drivecycle_gen.routing import _is_osm_flag, _signed_turn_deg, _turn_and_signal_penalty_components, parse_maxspeed_mps


def _build_synthetic_detroit_graph() -> nx.MultiDiGraph:
    """Build a small realistic multi-node road graph connecting all Metro Detroit anchors."""
    G = nx.MultiDiGraph()
    anchors = list(METRO_DETROIT_NORTH.anchors.values())

    # Create a hub-and-corridor road graph with intermediate arterial & highway nodes
    node_id = 1
    anchor_nodes: dict[str, int] = {}
    for pt in anchors:
        G.add_node(node_id, y=pt.lat, x=pt.lon, highway="traffic_signals")
        anchor_nodes[pt.id] = node_id
        node_id += 1

    # Add an I-75 spine running north-south through the corridor
    spine_coords = [
        (42.340, -83.055),
        (42.410, -83.105),
        (42.480, -83.140),
        (42.555, -83.170),
        (42.630, -83.215),
        (42.695, -83.290),
    ]
    spine_nodes: list[int] = []
    for lat, lon in spine_coords:
        G.add_node(node_id, y=lat, x=lon)
        spine_nodes.append(node_id)
        node_id += 1

    def add_bidirectional(u: int, v: int, length_m: float, highway: str, maxspeed: str) -> None:
        spd = parse_maxspeed_mps(maxspeed, highway)
        for a, b in [(u, v), (v, u)]:
            G.add_edge(
                a,
                b,
                length=length_m,
                highway=highway,
                maxspeed=maxspeed,
                speed_mps=spd,
                travel_time=length_m / spd,
                name="I-75" if highway == "motorway" else "Arterial Rd",
            )

    # Connect I-75 spine (5-8 km motorway hops)
    for u, v in zip(spine_nodes[:-1], spine_nodes[1:]):
        add_bidirectional(u, v, length_m=7500.0, highway="motorway", maxspeed="70 mph")

    # Connect each anchor via 2 arterial segments (with a traffic signal node) to nearest spine node
    for pt in anchors:
        a_node = anchor_nodes[pt.id]
        nearest_spine = min(
            spine_nodes,
            key=lambda s: (G.nodes[s]["y"] - pt.lat) ** 2 + (G.nodes[s]["x"] - pt.lon) ** 2,
        )
        mid_lat = 0.5 * (pt.lat + G.nodes[nearest_spine]["y"])
        mid_lon = 0.5 * (pt.lon + G.nodes[nearest_spine]["x"])
        mid_node = node_id
        G.add_node(mid_node, y=mid_lat, x=mid_lon, highway="traffic_signals")
        node_id += 1

        add_bidirectional(a_node, mid_node, length_m=1200.0, highway="secondary", maxspeed="40 mph")
        add_bidirectional(mid_node, nearest_spine, length_m=1800.0, highway="primary", maxspeed="45 mph")

    return G


def test_parse_maxspeed_units() -> None:
    assert abs(parse_maxspeed_mps("70 mph", "motorway") - 70 * 0.44704) < 1e-6
    assert abs(parse_maxspeed_mps("50", "primary") - 50 / 3.6) < 1e-6
    assert abs(parse_maxspeed_mps(None, "residential") - 25 * 0.44704) < 1e-6


def test_kinematics_validity_and_style_differentiation() -> None:
    G = _build_synthetic_detroit_graph()
    provider = OSMnxRouteProvider(graph=G)
    route = provider.route(
        METRO_DETROIT_NORTH.anchors["royal_oak_home"],
        METRO_DETROIT_NORTH.anchors["auburn_hills_office"],
        METRO_DETROIT_NORTH,
    )
    assert route.total_distance_m > 10_000.0

    t0 = datetime(2026, 4, 6, 7, 45)
    c_calm = synthesize_drive_cycle(route, "c1", t0, style="calm", traffic="free_flow", dt_out_s=0.05, rng=np.random.default_rng(7))
    c_mod = synthesize_drive_cycle(route, "m1", t0, style="moderate", traffic="free_flow", dt_out_s=0.05, rng=np.random.default_rng(7))
    c_aggr = synthesize_drive_cycle(route, "a1", t0, style="aggressive", traffic="free_flow", dt_out_s=0.05, rng=np.random.default_rng(7))
    c_rush = synthesize_drive_cycle(route, "r1", t0, style="moderate", traffic="rush_hour", dt_out_s=0.05, rng=np.random.default_rng(7))

    for cyc in (c_calm, c_mod, c_aggr, c_rush):
        assert cyc.validate() == []
        assert abs(cyc.dt_s - 0.05) < 1e-9
        # Distance covered should match route length within ~2%
        assert abs(cyc.distance_m - route.total_distance_m) / route.total_distance_m < 0.02
        assert cyc.lat is not None and cyc.lon is not None
        assert float(np.min(cyc.lat)) > 42.0 and float(np.max(cyc.lat)) < 43.0
        assert float(np.min(cyc.lon)) > -84.0 and float(np.max(cyc.lon)) < -82.5

    m_c = c_calm.summary_metrics()
    m_m = c_mod.summary_metrics()
    m_a = c_aggr.summary_metrics()
    m_r = c_rush.summary_metrics()

    # Real-world NHTSA/MDOT behavior: even calm drivers cruise slightly above a 70 mph (112.7 kph) limit in free-flow
    assert m_c["max_speed_kph"] > 113.0
    assert m_m["max_speed_kph"] > m_c["max_speed_kph"]
    assert m_a["max_speed_kph"] > m_m["max_speed_kph"]
    assert m_a["a_rms_mps2"] > m_c["a_rms_mps2"]
    assert m_r["mean_speed_kph"] < m_a["mean_speed_kph"]


def test_fleet_driver_distribution_and_climatology() -> None:
    rng = np.random.default_rng(2026)
    counts = {"calm": 0, "moderate": 0, "aggressive": 0}
    for _ in range(2000):
        st = sample_driver_style(rng)
        counts[st.tier] += 1
        assert st.freeway_offset_mps >= 0.0
    assert 0.21 <= counts["calm"] / 2000 <= 0.29
    assert 0.50 <= counts["moderate"] / 2000 <= 0.60
    assert 0.16 <= counts["aggressive"] / 2000 <= 0.24

    clim = ClimatologyTemperatureModel(phase_offset_rad=0.0)
    t_jan_am = clim.temperature_at(datetime(2026, 1, 15, 5, 0))
    t_jan_pm = clim.temperature_at(datetime(2026, 1, 15, 15, 0))
    t_jul_pm = clim.temperature_at(datetime(2026, 7, 15, 15, 0))
    assert t_jan_am < t_jan_pm < 8.0
    assert t_jul_pm > 22.0

    pt_coord = parse_location("42.5048,-83.1642", METRO_DETROIT_NORTH, "from")
    assert abs(pt_coord.lat - 42.5048) < 1e-6 and abs(pt_coord.lon + 83.1642) < 1e-6
    pt_anchor = parse_location("royal_oak_home", METRO_DETROIT_NORTH, "from")
    assert pt_anchor.id == "royal_oak_home"


def test_multiday_schedules_determinism_and_export(tmp_path: Path) -> None:
    G = _build_synthetic_detroit_graph()
    provider = OSMnxRouteProvider(graph=G)

    s1 = generate_schedule(METRO_DETROIT_NORTH, provider, persona="nightly_commuter", days=7, dt_s=0.05, seed=123)
    s2 = generate_schedule(METRO_DETROIT_NORTH, provider, persona="nightly_commuter", days=7, dt_s=0.05, seed=123)

    assert len(s1.manifest.events) == len(s2.manifest.events)
    trips = [e for e in s1.manifest.events if isinstance(e, TripEventRecord)]
    soaks = [e for e in s1.manifest.events if isinstance(e, SoakEventRecord)]
    assert len(trips) >= 10
    assert sum(1 for s in soaks if s.plugged_in) >= 5

    # Exact bit-level determinism for same seed
    first_id = trips[0].trip_id
    assert np.array_equal(s1.cycles[first_id].vel_mps, s2.cycles[first_id].vel_mps)

    # Chronological monotonicity across all events
    for prev, nxt in zip(s1.manifest.events[:-1], s1.manifest.events[1:]):
        assert prev.end_time <= nxt.start_time

    # Export to .npz and .mat and verify round-trip
    out_dir = tmp_path / "nightly_7d"
    manifest_path = export_schedule(s1, out_dir, formats=("npz", "mat"))
    assert manifest_path.exists()

    npz_data = np.load(out_dir / trips[0].cycle_files["npz"])
    for key in ("time", "vel", "accel", "grade", "ambient_temp", "dt"):
        assert key in npz_data

    mat_data = loadmat(out_dir / trips[0].cycle_files["mat"])
    for key in ("cyc_time", "cyc_vel", "cyc_accel", "cyc_grade", "cyc_amb_temp"):
        assert key in mat_data
        assert mat_data[key].shape[0] == len(npz_data["time"])

    # Verify geo export and map-view HTML generation
    assert "geo" in trips[0].cycle_files
    assert (out_dir / trips[0].cycle_files["geo"]).exists()
    map_html = write_map_viewer(out_dir, out_dir / "map_view.html", cache_dir=tmp_path / "cache", provider=provider)
    assert map_html.exists()
    html_text = map_html.read_text()
    assert "traffic_ratio" in html_text
    assert trips[0].trip_id in html_text


def test_non_plugger_and_habit_shift_personas() -> None:
    G = _build_synthetic_detroit_graph()
    provider = OSMnxRouteProvider(graph=G)

    np_sched = generate_schedule(METRO_DETROIT_NORTH, provider, persona="non_plugger", days=7, dt_s=0.2, seed=99)
    np_soaks = [e for e in np_sched.manifest.events if isinstance(e, SoakEventRecord)]
    assert all(not s.plugged_in for s in np_soaks)

    hs_sched = generate_schedule(METRO_DETROIT_NORTH, provider, persona="habit_shift", days=14, dt_s=0.2, seed=11)
    shift_trips = [
        e for e in hs_sched.manifest.events
        if isinstance(e, TripEventRecord) and e.ground_truth.get("in_habit_shift")
    ]
    normal_trips = [
        e for e in hs_sched.manifest.events
        if isinstance(e, TripEventRecord) and not e.ground_truth.get("in_habit_shift")
    ]
    assert len(shift_trips) > 0 and len(normal_trips) > 0
    assert all(t.ground_truth["driving_style"] == "aggressive" for t in shift_trips)
    assert all(t.ground_truth["driving_style"] == "calm" for t in normal_trips)


def test_directional_bottleneck_and_idm_car_following() -> None:
    # 1. Verify directional AM/PM rush-hour asymmetry on a synthetic north-south freeway corridor
    s_grid = np.linspace(0.0, 10_000.0, 2001)
    lat_sb = np.linspace(42.54, 42.45, 2001)  # Southbound (~180 deg)
    lat_nb = lat_sb[::-1].copy()              # Northbound (~0 deg)
    lon_const = np.full(2001, -83.12)
    hw_grid = ["motorway"] * 2001

    bn = [
        BottleneckZone(
            id="test_interchange",
            name="Test Interchange",
            lat=42.495,
            lon=-83.12,
            radius_m=1800.0,
            road_classes=("motorway",),
            am_severity=0.88,
            pm_severity=0.88,
            midday_severity=0.25,
            am_peak_bearing_deg=180.0,  # Southbound heavier in AM; Northbound heavier in PM
        )
    ]

    am_dt = datetime(2026, 4, 6, 8, 0)   # Monday 08:00
    pm_dt = datetime(2026, 4, 6, 17, 15) # Monday 17:15
    wknd_dt = datetime(2026, 4, 11, 8, 0) # Saturday 08:00

    c_am_sb = compute_route_congestion(s_grid, lat_sb, lon_const, hw_grid, am_dt, bn, rng=np.random.default_rng(1))
    c_am_nb = compute_route_congestion(s_grid, lat_nb, lon_const, hw_grid, am_dt, bn, rng=np.random.default_rng(1))
    c_pm_sb = compute_route_congestion(s_grid, lat_sb, lon_const, hw_grid, pm_dt, bn, rng=np.random.default_rng(1))
    c_pm_nb = compute_route_congestion(s_grid, lat_nb, lon_const, hw_grid, pm_dt, bn, rng=np.random.default_rng(1))
    c_wknd = compute_route_congestion(s_grid, lat_sb, lon_const, hw_grid, wknd_dt, bn, rng=np.random.default_rng(1))

    assert float(np.max(c_am_sb)) > float(np.max(c_am_nb)) + 0.20
    assert float(np.max(c_pm_nb)) > float(np.max(c_pm_sb)) + 0.20
    assert float(np.max(c_wknd)) < 0.25
    # Open road far from the bottleneck should stay much lighter than the bottleneck core
    assert float(c_am_sb[0]) < 0.30 and float(np.max(c_am_sb)) > 0.70

    am_w, pm_w, _ = time_of_day_weights(am_dt)
    assert am_w > 0.95 and pm_w < 0.05

    # 2. End-to-end IDM car-following & bottleneck impact on synthetic Detroit route
    G = _build_synthetic_detroit_graph()
    provider = OSMnxRouteProvider(graph=G)
    route_sb = provider.route(
        METRO_DETROIT_NORTH.anchors["auburn_hills_office"],
        METRO_DETROIT_NORTH.anchors["downtown_detroit"],
        METRO_DETROIT_NORTH,
    )

    cyc_free = synthesize_drive_cycle(
        route_sb, "free_sb", am_dt, style="moderate", traffic="free_flow", dt_out_s=0.1,
        rng=np.random.default_rng(12), bottlenecks=[],
    )
    cyc_calm_jam = synthesize_drive_cycle(
        route_sb, "calm_jam", am_dt, style="calm", traffic=None, dt_out_s=0.1,
        rng=np.random.default_rng(12), bottlenecks=METRO_DETROIT_NORTH.bottlenecks,
    )
    cyc_aggr_jam = synthesize_drive_cycle(
        route_sb, "aggr_jam", am_dt, style="aggressive", traffic=None, dt_out_s=0.1,
        rng=np.random.default_rng(12), bottlenecks=METRO_DETROIT_NORTH.bottlenecks,
    )

    for cyc in (cyc_free, cyc_calm_jam, cyc_aggr_jam):
        assert cyc.validate() == []

    assert cyc_calm_jam.metadata["congestion_max"] > 0.65
    assert cyc_calm_jam.metadata["idm_active_share"] > 0.20
    assert cyc_calm_jam.summary_metrics()["mean_speed_kph"] < cyc_free.summary_metrics()["mean_speed_kph"] - 8.0
    assert get_driving_style("aggressive").idm_headway_s < get_driving_style("calm").idm_headway_s
    assert cyc_aggr_jam.summary_metrics()["a_rms_mps2"] > cyc_calm_jam.summary_metrics()["a_rms_mps2"] * 1.25

    # Calm driver must NOT exhibit artificial high-frequency speed toggling during rush hour
    def _accel_reversals_per_min(cyc: DriveCycle) -> float:
        # Count significant accel->decel reversals (> 0.25 m/s^2 hysteresis) while moving
        a_s = np.convolve(cyc.accel_mps2, np.ones(11) / 11.0, mode="same")
        state = 0
        rev = 0
        for ai, vi in zip(a_s, cyc.vel_mps):
            if vi < 2.0:
                continue
            if ai > 0.25 and state <= 0:
                if state == -1:
                    rev += 1
                state = 1
            elif ai < -0.25 and state >= 0:
                if state == 1:
                    rev += 1
                state = -1
        return rev / max(cyc.duration_s / 60.0, 0.1)

    calm_rev = _accel_reversals_per_min(cyc_calm_jam)
    aggr_rev = _accel_reversals_per_min(cyc_aggr_jam)
    assert calm_rev < 1.6, f"Calm driver toggled too often in rush hour: {calm_rev:.2f}/min"
    assert aggr_rev > calm_rev * 1.35, f"Expected aggressive ({aggr_rev:.2f}/min) to toggle more than calm ({calm_rev:.2f}/min)"


def test_corridor_osmnx_road_trip_and_tunnel_flags(tmp_path: Path) -> None:
    # 1. Verify OSM tunnel/bridge tag parsing handles boolean strings cleanly
    assert _is_osm_flag("yes") is True
    assert _is_osm_flag("building_passage") is True
    assert _is_osm_flag(["no", "viaduct"]) is True
    assert _is_osm_flag("no") is False
    assert _is_osm_flag("false") is False
    assert _is_osm_flag(None) is False
    assert OSMnxRouteProvider._is_corridor_region(COLORADO_I70_CORRIDOR) is True
    assert OSMnxRouteProvider._is_corridor_region(GREAT_LAKES_CORRIDOR) is True
    assert OSMnxRouteProvider._is_corridor_region(METRO_DETROIT_NORTH) is False

    # 2. Verify multi-leg road trip via pure OSMnxRouteProvider on a synthetic Great Lakes graph
    G_gl = nx.MultiDiGraph()
    gl_pts = [
        GREAT_LAKES_CORRIDOR.anchors["downtown_detroit"],
        GREAT_LAKES_CORRIDOR.anchors["clare_rest"],
        GREAT_LAKES_CORRIDOR.anchors["traverse_city"],
    ]
    for idx, pt in enumerate(gl_pts):
        G_gl.add_node(idx, y=pt.lat, x=pt.lon, highway="traffic_signals" if idx == 2 else "")
    G_gl.add_edge(0, 1, length=240_000.0, highway="motorway", maxspeed="70 mph", name="I-75")
    G_gl.add_edge(1, 2, length=165_000.0, highway="motorway", maxspeed="70 mph", name="US-127")
    prov = OSMnxRouteProvider(graph=G_gl, cache_dir=tmp_path / "cache")

    rt = generate_road_trip(
        waypoints=gl_pts,
        region=GREAT_LAKES_CORRIDOR,
        route_provider=prov,
        start_time=datetime(2026, 7, 11, 8, 30),
        style="moderate",
        stop_dwell_min=25.0,
        use_overpass=False,
        dt_s=0.5,
        seed=7,
        cache_dir=str(tmp_path / "cache"),
    )
    trips = [e for e in rt.manifest.events if isinstance(e, TripEventRecord)]
    soaks = [e for e in rt.manifest.events if isinstance(e, SoakEventRecord)]
    assert len(trips) == 2 and len(soaks) == 1
    assert soaks[0].plugged_in and soaks[0].charger_kw == 150.0
    assert rt.cycles["rt_leg01"].validate() == []

    # Verify latitude temperature lapse (Traverse City cooler than Detroit at same time/elevation)
    clim = ClimatologyTemperatureModel(phase_offset_rad=0.0)
    t_det = clim.temperature_at(datetime(2026, 7, 11, 12, 0), elevation_m=200.0, lat=42.33)
    t_tvc = clim.temperature_at(datetime(2026, 7, 11, 12, 0), elevation_m=200.0, lat=44.76)
    assert t_tvc < t_det - 1.5

    # Verify corridor fallback map viewer renders cleanly
    out_dir = tmp_path / "rt_out"
    export_schedule(rt, out_dir, formats=("npz",))
    map_html = write_map_viewer(out_dir, out_dir / "map_view.html", cache_dir=tmp_path / "cache")
    assert map_html.exists() and "rt_leg01" in map_html.read_text()


def test_signal_delay_and_directional_turn_penalties() -> None:
    # 1. Signed turn convention: positive = right turn, negative = left turn
    assert abs(_signed_turn_deg(0.0, 90.0) - 90.0) < 1e-6
    assert abs(_signed_turn_deg(0.0, 270.0) + 90.0) < 1e-6
    assert abs(_signed_turn_deg(90.0, 0.0) + 90.0) < 1e-6
    assert abs(_signed_turn_deg(0.0, 180.0) - 180.0) < 1e-6

    # 2. Routing: OSMnx with signal/turn penalties should bypass a signal-heavy arterial in favor of a slightly longer freeway
    G = nx.MultiDiGraph()
    # Start (0) -> End (10)
    # Path A (arterial, 4.0 km @ 20 m/s = 200 s raw, but 5 traffic signals -> +75 s penalty = 275 s)
    # Path B (motorway, 6.2 km @ 30 m/s = 207 s raw, 0 signals -> ~199 s with motorway flow factor)
    G.add_node(0, y=42.400, x=-83.150)
    G.add_node(10, y=42.440, x=-83.150)
    for k in range(1, 6):
        G.add_node(k, y=42.400 + k * 0.0065, x=-83.150, highway="traffic_signals")
    G.add_node(20, y=42.420, x=-83.120)

    art_nodes = [0, 1, 2, 3, 4, 5, 10]
    for u, v in zip(art_nodes[:-1], art_nodes[1:]):
        G.add_edge(u, v, length=667.0, highway="primary", speed_mps=20.0, travel_time=667.0 / 20.0, name="Arterial")
    G.add_edge(0, 20, length=3100.0, highway="motorway", speed_mps=30.0, travel_time=3100.0 / 30.0, name="Freeway")
    G.add_edge(20, 10, length=3100.0, highway="motorway", speed_mps=30.0, travel_time=3100.0 / 30.0, name="Freeway")

    p_orig = GeoPoint(id="start", name="Start", lat=42.400, lon=-83.150)
    p_dest = GeoPoint(id="end", name="End", lat=42.440, lon=-83.150)

    r_raw = OSMnxRouteProvider(graph=G, use_turn_and_signal_penalties=False).route(p_orig, p_dest, METRO_DETROIT_NORTH)
    r_pen = OSMnxRouteProvider(
        graph=G, use_turn_and_signal_penalties=True, cost_config=RoutingCostConfig()
    ).route(p_orig, p_dest, METRO_DETROIT_NORTH)

    assert all(s.highway_type == "primary" for s in r_raw.segments)
    assert all(s.highway_type == "motorway" for s in r_pen.segments)

    # 3. Kinematics: signalized left turns accumulate longer expected delay than right turns (RTOR)
    def make_turn_route(signed_deg: float) -> Route:
        segs = [
            RouteSegment(
                length_m=400.0,
                speed_limit_mps=18.0,
                highway_type="primary",
                has_signal=True,
                turn_angle_deg=abs(signed_deg),
                signed_turn_deg=signed_deg,
                start_lat=42.50,
                start_lon=-83.15,
                end_lat=42.504,
                end_lon=-83.15,
            )
            for _ in range(8)
        ]
        return Route(
            origin_id="a",
            destination_id="b",
            region="metro_detroit_north",
            provider="test",
            total_distance_m=3200.0,
            estimated_duration_s=240.0,
            segments=segs,
        )

    t0 = datetime(2026, 4, 6, 12, 0)
    left_delays = []
    right_delays = []
    for seed in range(10):
        c_l = synthesize_drive_cycle(
            make_turn_route(-90.0), f"l{seed}", t0, style="moderate", traffic="free_flow",
            dt_out_s=0.2, rng=np.random.default_rng(seed), bottlenecks=[],
        )
        c_r = synthesize_drive_cycle(
            make_turn_route(+90.0), f"r{seed}", t0, style="moderate", traffic="free_flow",
            dt_out_s=0.2, rng=np.random.default_rng(seed), bottlenecks=[],
        )
        assert c_l.validate() == [] and c_r.validate() == []
        left_delays.append(float(c_l.metadata["signal_delay_s"]))
        right_delays.append(float(c_r.metadata["signal_delay_s"]))

    assert float(np.mean(left_delays)) > float(np.mean(right_delays)) + 40.0

    # 4. Stochastic routing penalty distributions: each turn/signal gets a distinct draw around target mean
    cfg_st = RoutingCostConfig(stochastic=True, signal_delay_cv=0.45, turn_penalty_cv=0.40)
    rng_dist = np.random.default_rng(1234)
    sig_draws = []
    left_draws = []
    right_draws = []
    for _ in range(1000):
        sp, lp = _turn_and_signal_penalty_components(-90.0, True, False, "primary", "primary", cfg_st, rng=rng_dist)
        _, rp = _turn_and_signal_penalty_components(+90.0, False, False, "primary", "primary", cfg_st, rng=rng_dist)
        sig_draws.append(sp)
        left_draws.append(lp)
        right_draws.append(rp)

    assert len(set(round(x, 3) for x in left_draws[:20])) >= 15
    assert float(np.std(sig_draws)) > 5.0 and float(np.std(left_draws)) > 3.0
    # Empirical means stay close to configured targets (22 s signal+left, 14 s left, 5 s right)
    assert 19.0 <= float(np.mean(sig_draws)) <= 25.0
    assert 12.0 <= float(np.mean(left_draws)) <= 16.0
    assert 4.0 <= float(np.mean(right_draws)) <= 6.0

    # Deterministic per-intersection variation on a multi-signal arterial graph
    r_art1 = OSMnxRouteProvider(graph=G, use_turn_and_signal_penalties=False).route(p_orig, p_dest, METRO_DETROIT_NORTH)
    # Force arterial path by removing motorway edge and check each signal gets a distinct penalty draw
    G_art = G.copy()
    G_art.remove_node(20)
    prov_art = OSMnxRouteProvider(graph=G_art, cost_config=cfg_st)
    r_a = prov_art.route(p_orig, p_dest, METRO_DETROIT_NORTH, rng=np.random.default_rng(77))
    r_b = prov_art.route(p_orig, p_dest, METRO_DETROIT_NORTH, rng=np.random.default_rng(77))
    r_c = prov_art.route(p_orig, p_dest, METRO_DETROIT_NORTH, rng=np.random.default_rng(88))
    sig_pens_a = [s.routing_signal_penalty_s for s in r_a.segments if s.has_signal]
    sig_pens_b = [s.routing_signal_penalty_s for s in r_b.segments if s.has_signal]
    sig_pens_c = [s.routing_signal_penalty_s for s in r_c.segments if s.has_signal]
    assert len(sig_pens_a) == 5 and len(set(sig_pens_a)) >= 4
    assert sig_pens_a == sig_pens_b  # Exact reproducibility for same seed
    assert sig_pens_a != sig_pens_c  # Fresh draws for different seed
    assert len(r_art1.segments) == 6


def test_tunnel_dem_fix_eisenhower_grade_and_fleet(tmp_path: Path) -> None:
    # 1. Verify tunnel DEM interpolation eliminates mountain-ridge spike over Eisenhower Tunnel
    lengths = np.array([1000.0, 1000.0, 1000.0, 2700.0, 1000.0], dtype=float)
    # Surface DEM spikes up to 3835 m ridge above the 2.7 km tunnel (segment index 3)
    raw_elevs = np.array([3190.0, 3260.0, 3330.0, 3400.0, 3358.0, 3295.0], dtype=float)
    # Insert mid-tunnel ridge node to simulate multi-segment tunnel DEM spike
    lengths2 = np.array([1000.0, 1000.0, 1350.0, 1350.0, 1000.0], dtype=float)
    raw_elevs2 = np.array([3260.0, 3330.0, 3400.0, 3835.0, 3358.0, 3295.0], dtype=float)
    struct_flags = [False, False, True, True, False]
    hw_types = ["motorway"] * 5

    sm_elev, grades = compute_smoothed_grades(lengths2, raw_elevs2, structure_flags=struct_flags, highway_types=hw_types)
    assert float(np.max(sm_elev)) < 3420.0
    assert float(np.max(np.abs(grades))) <= 7.5 + 1e-6

    # 2. Verify Denver altitude-aware climatology lapse from Mile High (1609 m) to Eisenhower Tunnel (3401 m)
    tm_den = get_temperature_model("climatology", reference_elevation_m=COLORADO_I70_CORRIDOR.reference_elevation_m, seed=1, lat=39.74, lon=-104.99)
    assert getattr(tm_den, "name", "") == "climatology_denver"
    t_den = tm_den.temperature_at(datetime(2026, 7, 15, 14, 0), elevation_m=1609.0, lat=39.74)
    t_ike = tm_den.temperature_at(datetime(2026, 7, 15, 14, 0), elevation_m=3401.0, lat=39.68)
    assert 10.5 <= (t_den - t_ike) <= 13.0

    # 3. Verify sustained +7% Eisenhower Grade climb with grade_load_factor moderation (unladen vs towing)
    ike_segs = [
        RouteSegment(
            length_m=1000.0,
            speed_limit_mps=29.058,  # 65 mph
            highway_type="motorway",
            grade_pct=7.0,
            start_elevation_m=2670.0 + k * 70.0,
            end_elevation_m=2740.0 + k * 70.0,
            start_lat=39.63 + k * 0.005,
            start_lon=-106.07 + k * 0.015,
            end_lat=39.635 + k * 0.005,
            end_lon=-106.055 + k * 0.015,
        )
        for k in range(10)
    ]
    ike_route = Route(
        origin_id="silverthorne_base",
        destination_id="eisenhower_tunnel_east",
        region="colorado_i70_corridor",
        provider="test",
        total_distance_m=10_000.0,
        estimated_duration_s=360.0,
        segments=ike_segs,
    )
    c_unladen = synthesize_drive_cycle(
        ike_route, "ike_1x", datetime(2026, 7, 15, 11, 0), style="moderate", traffic="free_flow",
        temp_model=tm_den, dt_out_s=0.2, rng=np.random.default_rng(5), bottlenecks=[], grade_load_factor=1.0,
    )
    c_towing = synthesize_drive_cycle(
        ike_route, "ike_2x", datetime(2026, 7, 15, 11, 0), style="moderate", traffic="free_flow",
        temp_model=tm_den, dt_out_s=0.2, rng=np.random.default_rng(5), bottlenecks=[], grade_load_factor=2.0,
    )
    assert c_unladen.validate() == [] and c_towing.validate() == []
    assert c_towing.summary_metrics()["mean_speed_kph"] < c_unladen.summary_metrics()["mean_speed_kph"] - 5.0
    assert c_unladen.metadata["elevation_gain_m"] > 650.0

    # 4. Verify fleet batch generation + charging & refueling stops on synthetic Detroit graph
    G = _build_synthetic_detroit_graph()
    provider = OSMnxRouteProvider(graph=G)
    fleet = generate_fleet(
        region=METRO_DETROIT_NORTH,
        route_provider=provider,
        n_drivers=4,
        days=14,
        personas=["non_plugger", "nightly_commuter"],
        dt_s=0.5,
        seed=42,
        cache_dir=str(tmp_path / "cache"),
    )
    assert fleet.fleet_manifest["n_drivers"] == 4
    assert len(fleet.schedules) == 4
    assert fleet.fleet_manifest["summary"]["total_trips"] >= 60
    # Over 14 days, non-pluggers accumulate >600 km and must trigger at least one refueling stop
    assert fleet.fleet_manifest["summary"]["total_refuel_stops"] >= 1
    assert sum(fleet.fleet_manifest["tier_counts"].values()) == 4


def test_weather_friction_cold_soak_and_seasonal_ski_surge() -> None:
    from drivecycle_gen import (
        WEATHER_CONDITIONS,
        cold_soak_accel_factor,
        resolve_weather_condition,
        seasonal_corridor_surge,
    )

    # 1. Seasonal winter I-70 ski surge: Sat AM westbound & Sun PM eastbound peak; Tuesday quiet
    w_sat_am, brg_sat = seasonal_corridor_surge(datetime(2026, 1, 24, 8, 0), "colorado_i70_corridor")
    w_sun_pm, brg_sun = seasonal_corridor_surge(datetime(2026, 1, 25, 16, 0), "colorado_i70_corridor")
    w_tue, brg_tue = seasonal_corridor_surge(datetime(2026, 1, 20, 8, 0), "colorado_i70_corridor")
    assert w_sat_am > 0.70 and brg_sat == 270.0
    assert w_sun_pm > 0.75 and brg_sun == 90.0
    assert w_tue == 0.0 and brg_tue is None

    # 2. Cold-soak warm-up factor reduces acceleration at -15 C start, recovers by 120 s
    assert cold_soak_accel_factor(-15.0, 0.0) < 0.90
    assert cold_soak_accel_factor(-15.0, 125.0) == 1.0
    assert cold_soak_accel_factor(15.0, 0.0) == 1.0

    # 3. Auto weather condition produces snow/ice only at cold temps and rain/dry when warm
    cold_draws = {resolve_weather_condition("auto", ambient_temp_c=-6.0, dt=datetime(2026, 1, 24, 8, 0), rng=np.random.default_rng(i)).name for i in range(60)}
    warm_draws = {resolve_weather_condition("auto", ambient_temp_c=22.0, dt=datetime(2026, 6, 15, 14, 0), rng=np.random.default_rng(i)).name for i in range(60)}
    assert "snow" in cold_draws and "rain" not in cold_draws
    assert "rain" in warm_draws and "snow" not in warm_draws and "ice" not in warm_draws

    # 4. End-to-end physics ordering: Dry > Rain > Snow > Ice speed & friction-capped peak accel
    G = _build_synthetic_detroit_graph()
    provider = OSMnxRouteProvider(graph=G)
    route = provider.route(
        METRO_DETROIT_NORTH.anchors["royal_oak_home"],
        METRO_DETROIT_NORTH.anchors["auburn_hills_office"],
        METRO_DETROIT_NORTH,
    )
    t_win = datetime(2026, 1, 20, 7, 30)
    tm_cold = get_temperature_model("detroit_extreme_cold", seed=1)

    c_dry = synthesize_drive_cycle(route, "w_dry", t_win, style="aggressive", traffic="free_flow", temp_model=tm_cold, dt_out_s=0.1, rng=np.random.default_rng(7), weather_condition="dry")
    c_rain = synthesize_drive_cycle(route, "w_rain", t_win, style="aggressive", traffic="free_flow", temp_model=tm_cold, dt_out_s=0.1, rng=np.random.default_rng(7), weather_condition="rain")
    c_snow = synthesize_drive_cycle(route, "w_snow", t_win, style="aggressive", traffic="free_flow", temp_model=tm_cold, dt_out_s=0.1, rng=np.random.default_rng(7), weather_condition="snow")
    c_ice = synthesize_drive_cycle(route, "w_ice", t_win, style="aggressive", traffic="free_flow", temp_model=tm_cold, dt_out_s=0.1, rng=np.random.default_rng(7), weather_condition="ice")

    for cyc in (c_dry, c_rain, c_snow, c_ice):
        assert cyc.validate() == []

    assert c_dry.metadata["cold_soak_active"] is True
    assert c_snow.metadata["road_friction_mu"] == WEATHER_CONDITIONS["snow"].road_friction_mu
    assert c_dry.summary_metrics()["mean_speed_kph"] > c_rain.summary_metrics()["mean_speed_kph"]
    assert c_rain.summary_metrics()["mean_speed_kph"] > c_snow.summary_metrics()["mean_speed_kph"]
    assert c_snow.summary_metrics()["mean_speed_kph"] > c_ice.summary_metrics()["mean_speed_kph"]
    assert c_ice.summary_metrics()["a_max_mps2"] < c_dry.summary_metrics()["a_max_mps2"] - 0.8


def test_station_snapping_and_ui_serialization(tmp_path: Path) -> None:
    from drivecycle_gen import StationFinder
    from drivecycle_gen.web import _config_payload, serialize_schedule_for_ui

    # 1. Offline curated station lookup near Silverthorne I-70 and Kalamazoo I-94
    finder = StationFinder(cache_dir=tmp_path / "cache", use_overpass=False)
    st_co = finder.find_nearest(39.630, -106.072, kind="ev_dc_fast", max_radius_km=10.0)
    assert st_co is not None and st_co.power_kw >= 150.0 and st_co.source == "curated"

    st_fuel = finder.find_nearest(39.589, -106.098, kind="fuel", max_radius_km=10.0)
    assert st_fuel is not None and st_fuel.station_type in ("fuel", "combo")

    # 2. Automatic corridor stop planning on a 360 km Great Lakes I-94 route
    segs = [
        RouteSegment(
            length_m=60_000.0,
            speed_limit_mps=31.3,
            highway_type="motorway",
            start_lat=42.33 - k * 0.06,
            start_lon=-83.05 - k * 0.72,
            end_lat=42.33 - (k + 1) * 0.06,
            end_lon=-83.05 - (k + 1) * 0.72,
        )
        for k in range(6)
    ]
    long_route = Route(
        origin_id="detroit_downtown",
        destination_id="chicago_loop",
        region="great_lakes_corridor",
        provider="test",
        total_distance_m=360_000.0,
        estimated_duration_s=12_000.0,
        segments=segs,
    )
    planned = finder.plan_corridor_stops(long_route, stop_interval_km=160.0, kind="both", max_detour_km=35.0)
    assert len(planned) >= 1
    assert all(st.station_type in ("combo", "ev_dc_fast", "fuel") for st in planned)

    # 3. Verify Web Studio config and schedule serialization payload
    cfg = _config_payload()
    assert "colorado_i70_corridor" in cfg["regions"]
    assert "snow" in cfg["conditions"]

    G = _build_synthetic_detroit_graph()
    provider = OSMnxRouteProvider(graph=G)
    sched = generate_schedule(METRO_DETROIT_NORTH, provider, persona="nightly_commuter", days=1, dt_s=0.2, seed=5)
    ui_payload = serialize_schedule_for_ui(sched, title="Test Trip")
    assert ui_payload["summary"]["distance_km"] > 5.0
    assert len(ui_payload["prof"]["speed_kph"]) >= 20
    assert len(ui_payload["segs"]) >= 1


def test_summer_vs_winter_towing_thermal_derating_and_fleet_variability() -> None:
    """Verify SAE J2807-style summer uphill towing thermal derating and stochastic 100-cycle fleet spread."""
    from drivecycle_gen import DiurnalTemperatureModel

    # Synthetic Davis Dam grade: 18 km sustained +6.0% climb from 200 m to 1,280 m (65 mph limit)
    davis_segs = [
        RouteSegment(
            length_m=1500.0,
            speed_limit_mps=29.058,  # 65 mph
            highway_type="motorway",
            grade_pct=6.0,
            start_elevation_m=200.0 + k * 90.0,
            end_elevation_m=290.0 + k * 90.0,
            start_lat=35.19 + k * 0.005,
            start_lon=-114.57 + k * 0.012,
            end_lat=35.195 + k * 0.005,
            end_lon=-114.558 + k * 0.012,
        )
        for k in range(12)
    ]
    davis_route = Route(
        origin_id="laughlin_base",
        destination_id="union_pass",
        region="davis_dam_benchmark",
        provider="test",
        total_distance_m=18_000.0,
        estimated_duration_s=720.0,
        segments=davis_segs,
    )

    tm_summer = DiurnalTemperatureModel("davis_summer", mean_c=42.0, diurnal_half_amp_c=2.0, reference_elevation_m=200.0, synoptic_amp_c=0.0)
    tm_winter = DiurnalTemperatureModel("davis_winter", mean_c=2.0, diurnal_half_amp_c=2.0, reference_elevation_m=200.0, synoptic_amp_c=0.0)
    t_midday = datetime(2026, 7, 18, 15, 0)

    summer_speeds_kph: list[float] = []
    winter_speeds_kph: list[float] = []
    for seed in range(100):
        c_sum = synthesize_drive_cycle(
            davis_route, f"dd_sum_{seed}", t_midday, style="moderate", traffic="free_flow",
            temp_model=tm_summer, dt_out_s=0.5, rng=np.random.default_rng(seed),
            bottlenecks=[], grade_load_factor=2.0, weather_condition="dry",
        )
        summer_speeds_kph.append(c_sum.summary_metrics()["mean_speed_kph"])
        if seed < 25:
            c_win = synthesize_drive_cycle(
                davis_route, f"dd_win_{seed}", t_midday, style="moderate", traffic="free_flow",
                temp_model=tm_winter, dt_out_s=0.5, rng=np.random.default_rng(seed),
                bottlenecks=[], grade_load_factor=2.0, weather_condition="dry",
            )
            winter_speeds_kph.append(c_win.summary_metrics()["mean_speed_kph"])

    mean_sum = float(np.mean(summer_speeds_kph))
    std_sum = float(np.std(summer_speeds_kph))
    mean_win = float(np.mean(winter_speeds_kph))

    # 1. Summer 42 C GCW uphill towing averages near ~45 mph (64-82 kph), far slower than dry winter!
    assert 62.0 <= mean_sum <= 84.0
    assert mean_win > mean_sum + 18.0
    # 2. Genuine stochastic fleet variability across 100 towing cycles (not identical clones)
    assert std_sum >= 4.0
    assert len(set(round(v, 1) for v in summer_speeds_kph)) >= 50
    assert (max(summer_speeds_kph) - min(summer_speeds_kph)) >= 18.0


def test_epa_road_load_segments_and_regen_top_of_charge_caps() -> None:
    """Verify MY2026 EPA 9-segment road loads, BEV/PHEV >=90% regen cutoff, Hybrid 60s 0.5kWh cap, and ICE zero regen."""
    from drivecycle_gen import EPA_VEHICLE_SEGMENTS, build_vehicle_spec, estimate_cycle_energy

    # 1. All 9 EPA segments present with physically ordered mass/drag
    expected_segs = {
        "compact_car", "midsize_car", "large_car",
        "compact_suv", "midsize_suv", "three_row_suv",
        "minivan", "large_suv", "light_duty_truck",
    }
    assert set(EPA_VEHICLE_SEGMENTS.keys()) == expected_segs
    v_compact = build_vehicle_spec("compact_car", "bev")
    v_mid_suv = build_vehicle_spec("midsize_suv", "bev")
    v_truck = build_vehicle_spec("light_duty_truck", "bev")
    v_phev = build_vehicle_spec("midsize_suv", "phev")
    v_hybrid = build_vehicle_spec("midsize_suv", "hybrid")
    v_ice = build_vehicle_spec("midsize_suv", "ice")

    assert v_compact.etw_lbs < v_mid_suv.etw_lbs < v_truck.etw_lbs
    assert v_mid_suv.regen_efficiency == v_phev.regen_efficiency
    assert v_mid_suv.regen_soc_cutoff == 0.90 and v_phev.regen_soc_cutoff == 0.90
    assert v_hybrid.regen_rolling_60s_kwh_cap == 0.50 and v_hybrid.regen_power_cap_kw == 45.0
    assert v_ice.regen_efficiency == 0.0

    # 2. Sustained 10 km -7.0% mountain descent (Eisenhower Grade) at 105 kph (29.2 m/s)
    n_desc = 341
    t_desc = np.linspace(0.0, 340.0, n_desc)
    from drivecycle_gen.models import DriveCycle

    descent_cyc = DriveCycle(
        trip_id="mtn_descent",
        time_s=t_desc,
        vel_mps=np.full(n_desc, 29.2),
        accel_mps2=np.zeros(n_desc),
        grade_pct=np.full(n_desc, -7.0),
        ambient_temp_c=np.full(n_desc, 18.0),
        dt_s=1.0,
        elevation_m=np.linspace(3400.0, 2700.0, n_desc),
    )

    # BEV at 60% SOC captures strong regen (~2.0 kWh on 10 km -7% descent); BEV at 95% SOC disables regen (>=90% cutoff)
    res_bev_60 = estimate_cycle_energy(descent_cyc, v_mid_suv, init_ev_frac=0.60)
    res_bev_95 = estimate_cycle_energy(descent_cyc, v_mid_suv, init_ev_frac=0.95)
    assert res_bev_60["trip_regen_kwh"] > 1.9
    assert res_bev_60["trip_regen_capped_s"] == 0.0
    assert res_bev_95["trip_regen_capped_s"] > 250.0
    assert res_bev_95["trip_regen_kwh"] < 0.1

    # PHEV shares BEV regen behavior & 90% cutoff
    res_phev_60 = estimate_cycle_energy(descent_cyc, v_phev, init_ev_frac=0.60)
    res_phev_95 = estimate_cycle_energy(descent_cyc, v_phev, init_ev_frac=0.95)
    assert abs(res_phev_60["trip_regen_kwh"] - res_bev_60["trip_regen_kwh"]) < 0.05
    assert res_phev_95["trip_regen_capped_s"] > 250.0

    # Hybrid hits rolling 60-second 0.5 kWh cap on sustained steep descent (with 1.4x load) and throttles regen cleanly
    v_hyb_large = build_vehicle_spec("large_suv", "hybrid")
    res_hyb = estimate_cycle_energy(descent_cyc, v_hyb_large, init_fuel_frac=0.80, grade_load_factor=1.4)
    assert res_hyb["trip_regen_capped_s"] > 20.0
    assert 0.5 <= res_hyb["trip_regen_kwh"] < res_bev_60["trip_regen_kwh"] * 1.5

    # Conventional ICE recovers zero regen
    res_ice_desc = estimate_cycle_energy(descent_cyc, v_ice, init_fuel_frac=0.80)
    assert res_ice_desc["trip_regen_kwh"] == 0.0

    # 3. Flat highway cruise: compact car uses less Wh/mi than midsize SUV < light-duty truck
    flat_hwy = DriveCycle(
        trip_id="flat_hwy",
        time_s=np.linspace(0.0, 600.0, 601),
        vel_mps=np.full(601, 29.0),  # ~65 mph
        accel_mps2=np.zeros(601),
        grade_pct=np.zeros(601),
        ambient_temp_c=np.full(601, 20.0),
        dt_s=1.0,
        elevation_m=np.full(601, 250.0),
    )
    wh_compact = estimate_cycle_energy(flat_hwy, v_compact)["wh_per_mi"]
    wh_suv = estimate_cycle_energy(flat_hwy, v_mid_suv)["wh_per_mi"]
    wh_truck = estimate_cycle_energy(flat_hwy, v_truck)["wh_per_mi"]
    assert 180.0 < wh_compact < wh_suv < wh_truck < 700.0

    # Conventional ICE highway MPG beats realistic stop-and-go city MPG (speed-dependent efficiency + accel losses)
    t_city = np.linspace(0.0, 600.0, 601)
    phase = t_city % 60.0
    v_city = np.where(phase < 10.0, 1.5 * phase, np.where(phase < 30.0, 15.0, np.where(phase < 40.0, 15.0 - 1.5 * (phase - 30.0), 0.0)))
    a_city = np.gradient(v_city, t_city)
    city_slow = DriveCycle(
        trip_id="city_slow",
        time_s=t_city,
        vel_mps=v_city,
        accel_mps2=a_city,
        grade_pct=np.zeros(601),
        ambient_temp_c=np.full(601, 20.0),
        dt_s=1.0,
        elevation_m=np.full(601, 250.0),
    )
    mpg_hwy = estimate_cycle_energy(flat_hwy, v_ice)["mpg"]
    mpg_city = estimate_cycle_energy(city_slow, v_ice)["mpg"]
    assert mpg_hwy > mpg_city + 5.0


def test_cadence_overnight_plugin_and_range_driven_road_trips(tmp_path: Path) -> None:
    """Verify plug-in cadence scheduling, BEV 20-50 mi buffer stops, and ICE 200-300 mi refuel stops."""
    from drivecycle_gen import build_vehicle_spec

    G = _build_synthetic_detroit_graph()
    prov = OSMnxRouteProvider(graph=G)

    v_daily = build_vehicle_spec("midsize_suv", "bev", ev_range_mi=280.0, plug_in_cadence="every_day")
    v_eod = build_vehicle_spec("midsize_suv", "bev", ev_range_mi=280.0, plug_in_cadence="every_other_day")
    v_3d = build_vehicle_spec("midsize_suv", "bev", ev_range_mi=280.0, plug_in_cadence="every_3_days")

    s_daily = generate_schedule(METRO_DETROIT_NORTH, prov, persona="nightly_commuter", days=7, vehicle=v_daily, dt_s=0.5, seed=21)
    s_eod = generate_schedule(METRO_DETROIT_NORTH, prov, persona="nightly_commuter", days=7, vehicle=v_eod, dt_s=0.5, seed=21)
    s_3d = generate_schedule(METRO_DETROIT_NORTH, prov, persona="nightly_commuter", days=7, vehicle=v_3d, dt_s=0.5, seed=21)

    p_daily = sum(1 for e in s_daily.manifest.events if isinstance(e, SoakEventRecord) and e.plugged_in)
    p_eod = sum(1 for e in s_eod.manifest.events if isinstance(e, SoakEventRecord) and e.plugged_in)
    p_3d = sum(1 for e in s_3d.manifest.events if isinstance(e, SoakEventRecord) and e.plugged_in)
    assert p_daily > p_eod >= p_3d >= 2

    # Long-trip corridor: ~455 km (~283 mi) synthetic highway across Great Lakes
    G_long = nx.MultiDiGraph()
    coords = [
        (42.3314, -83.0458),  # Detroit
        (42.2800, -83.7500),  # Ann Arbor
        (42.2900, -84.4000),  # Jackson
        (42.3100, -85.1800),  # Battle Creek
        (42.2900, -85.5900),  # Kalamazoo
        (42.1000, -86.4500),  # Benton Harbor
        (41.7200, -86.9000),  # Michigan City
        (41.8781, -87.6298),  # Chicago
    ]
    for i, (la, lo) in enumerate(coords):
        G_long.add_node(i, y=la, x=lo)
    for u, v in zip(range(len(coords) - 1), range(1, len(coords))):
        G_long.add_edge(u, v, length=65_000.0, highway="motorway", maxspeed="70 mph", name="I-94")
        G_long.add_edge(v, u, length=65_000.0, highway="motorway", maxspeed="70 mph", name="I-94")
    prov_long = OSMnxRouteProvider(graph=G_long, cache_dir=tmp_path / "cache")
    orig = GREAT_LAKES_CORRIDOR.anchors["downtown_detroit"]
    dest = GREAT_LAKES_CORRIDOR.anchors["chicago_loop"]

    # 1) 210-mi BEV on 283-mi trip must insert at least 1 DC fast charging stop
    v_bev_short = build_vehicle_spec("midsize_suv", "bev", ev_range_mi=210.0)
    rt_bev_short = generate_road_trip(
        [orig, dest], GREAT_LAKES_CORRIDOR, prov_long, vehicle=v_bev_short,
        use_overpass=False, dt_s=1.0, seed=17, cache_dir=str(tmp_path / "cache"),
    )
    soaks_short = [e for e in rt_bev_short.manifest.events if isinstance(e, SoakEventRecord)]
    assert len(soaks_short) >= 1
    assert all(s.plugged_in and not s.refueled for s in soaks_short)

    # 2) Long-range 460-mi BEV on 283-mi 75+ mph summer trip finishes non-stop (0 stops)
    v_bev_long = build_vehicle_spec("compact_car", "bev", ev_range_mi=460.0)
    rt_bev_long = generate_road_trip(
        [orig, dest], GREAT_LAKES_CORRIDOR, prov_long, vehicle=v_bev_long,
        use_overpass=False, dt_s=1.0, seed=17, cache_dir=str(tmp_path / "cache"),
    )
    soaks_long = [e for e in rt_bev_long.manifest.events if isinstance(e, SoakEventRecord)]
    assert len(soaks_long) == 0

    # 3) Conventional ICE on 283-mi trip with deterministic seed triggering 200-255 mi fuel stop -> quick 6-10 min refuel
    v_ice = build_vehicle_spec("midsize_suv", "ice")
    rt_ice = generate_road_trip(
        [orig, dest], GREAT_LAKES_CORRIDOR, prov_long, vehicle=v_ice,
        use_overpass=False, dt_s=1.0, seed=3, cache_dir=str(tmp_path / "cache"),
    )
    soaks_ice = [e for e in rt_ice.manifest.events if isinstance(e, SoakEventRecord)]
    assert len(soaks_ice) >= 1
    assert all(s.refueled and not s.plugged_in for s in soaks_ice)
    assert all(350.0 <= s.duration_s <= 620.0 for s in soaks_ice)


def test_stitched_continuous_variable_step_export_and_channels(tmp_path: Path) -> None:
    """Verify full_cycle.npz/.mat variable-step stitching (60s soaks, elevation, plugged_in, charger_kw, refueling)."""
    from drivecycle_gen import build_vehicle_spec

    G = _build_synthetic_detroit_graph()
    prov = OSMnxRouteProvider(graph=G)
    v_bev = build_vehicle_spec("midsize_suv", "bev", ev_range_mi=260.0, plug_in_cadence="every_day")
    sched = generate_schedule(
        METRO_DETROIT_NORTH, prov, persona="nightly_commuter", days=3,
        vehicle=v_bev, dt_s=0.2, seed=42,
    )

    out_dir = tmp_path / "stitched_3d"
    export_schedule(sched, out_dir, formats=("npz", "mat"), export_stitched=True, soak_dt_s=60.0)

    npz_path = out_dir / "full_cycle.npz"
    mat_path = out_dir / "full_cycle.mat"
    assert npz_path.exists() and mat_path.exists()

    npz = np.load(npz_path)
    for key in ("time", "vel", "accel", "grade", "elevation", "ambient_temp", "plugged_in", "charger_kw", "refueling", "wheel_power_kw", "est_range_mi", "energy_pct"):
        assert key in npz, f"Missing {key} in full_cycle.npz"
        assert len(npz[key]) == len(npz["time"])

    t = npz["time"]
    dt = np.diff(t)
    assert float(np.min(dt)) > 0.0  # strictly monotonic
    assert float(t[-1]) > 2.5 * 86400.0  # spans ~3 full days
    # Variable-step: driving steps ~0.2 s, parked/overnight soak steps ~60 s
    assert float(np.min(dt)) <= 0.25
    assert float(np.max(dt)) >= 59.5
    # Overnight plug-in shows up cleanly while parked (vel == 0) and is 0 while driving (vel > 1)
    assert np.any(npz["plugged_in"] > 0.5)
    assert np.all(npz["vel"][npz["plugged_in"] > 0.5] < 1e-6)
    assert np.all(npz["plugged_in"][npz["vel"] > 1.0] == 0.0)
    assert np.any(npz["charger_kw"] > 5.0)
    assert float(np.min(npz["elevation"])) > 100.0

    mat = loadmat(mat_path)
    for key in ("cyc_time", "cyc_vel", "cyc_elev", "cyc_plugged_in", "cyc_charger_kw", "cyc_refueling", "cyc_wheel_power_kw", "cyc_est_range_mi", "cyc_energy_pct"):
        assert key in mat, f"Missing {key} in full_cycle.mat"
        assert mat[key].shape[0] == len(t)


def test_multistop_via_dwell_hybrid_auto_stops_and_overnight_hotels(tmp_path: Path) -> None:
    """Verify multi-stop parsing, 0m pass-through via routing, hybrid auto-stops between manual stops, and overnight hotel stops."""
    import json

    from drivecycle_gen import US_CROSS_COUNTRY, WaypointStop, build_vehicle_spec, point_in_region
    from drivecycle_gen.cli import load_route_file, parse_stop_spec, parse_stops_list

    # 1. Stop spec parsing (pass-through 0m, errand dwell, hours, hotel, lat/lon comma safety, route JSON)
    s_via = parse_stop_spec("42.5467,-83.2113:0m", METRO_DETROIT_NORTH)
    assert s_via.mode == "pass_through" and s_via.dwell_min == 0.0
    s_park = parse_stop_spec("birmingham_errands:7m:park", METRO_DETROIT_NORTH)
    assert s_park.mode == "park" and s_park.dwell_min == 7.0
    s_hotel = parse_stop_spec("denver_downtown:10h:hotel", US_CROSS_COUNTRY)
    assert s_hotel.mode == "hotel" and s_hotel.dwell_min == 600.0
    parsed_list = parse_stops_list("42.5467,-83.2113:0m,birmingham_errands:5m:park", METRO_DETROIT_NORTH)
    assert len(parsed_list) == 2 and parsed_list[0].mode == "pass_through" and parsed_list[1].dwell_min == 5.0

    rf = tmp_path / "itinerary.json"
    rf.write_text(json.dumps({
        "region": "metro_detroit_north",
        "origin": "royal_oak_home",
        "destination": "auburn_hills_office",
        "stops": [
            {"location": "birmingham_errands", "dwell_min": 0, "mode": "pass_through"},
            {"location": "troy_somerset", "dwell_min": 8, "mode": "park"},
        ],
    }))
    r_reg, r_o, r_stops, r_d = load_route_file(rf, "metro_detroit_north")
    assert r_reg.name == "metro_detroit_north" and r_o.id == "royal_oak_home" and r_d.id == "auburn_hills_office"
    assert len(r_stops) == 2 and r_stops[0].mode == "pass_through" and r_stops[1].dwell_min == 8.0

    # 2. Pass-through (0m) merges seamlessly into 1 continuous leg; park stop inserts exact soak
    G = _build_synthetic_detroit_graph()
    prov = OSMnxRouteProvider(graph=G)
    sched_via = generate_road_trip(
        waypoints=[
            METRO_DETROIT_NORTH.anchors["royal_oak_home"],
            WaypointStop(point=METRO_DETROIT_NORTH.anchors["birmingham_errands"], dwell_min=0.0, mode="pass_through"),
            WaypointStop(point=METRO_DETROIT_NORTH.anchors["troy_somerset"], dwell_min=8.0, mode="park"),
            METRO_DETROIT_NORTH.anchors["auburn_hills_office"],
        ],
        region=METRO_DETROIT_NORTH,
        route_provider=prov,
        auto_vehicle_stops=False,
        dt_s=0.5,
        seed=5,
    )
    trips_via = [e for e in sched_via.manifest.events if isinstance(e, TripEventRecord)]
    soaks_via = [e for e in sched_via.manifest.events if isinstance(e, SoakEventRecord)]
    assert len(trips_via) == 2 and len(soaks_via) == 1
    assert "birmingham_errands" in trips_via[0].ground_truth["via_ids"]
    assert soaks_via[0].stop_type == "park" and abs(soaks_via[0].duration_s - 480.0) < 1.0

    # 3. Hybrid manual stop + automatic BEV DC fast stops + automatic overnight hotel on 1,100 km multi-day corridor
    G_xc = nx.MultiDiGraph()
    xc_lons = np.linspace(-83.05, -96.0, 12)
    for i, lo in enumerate(xc_lons):
        G_xc.add_node(i, y=41.5, x=float(lo))
    for u, v in zip(range(len(xc_lons) - 1), range(1, len(xc_lons))):
        G_xc.add_edge(u, v, length=100_000.0, highway="motorway", maxspeed="70 mph", name="I-80")
        G_xc.add_edge(v, u, length=100_000.0, highway="motorway", maxspeed="70 mph", name="I-80")
    prov_xc = OSMnxRouteProvider(graph=G_xc, cache_dir=tmp_path / "cache")

    v_bev = build_vehicle_spec("midsize_suv", "bev", ev_range_mi=260.0)
    mid_lunch = WaypointStop(
        point=GeoPoint(id="mid_lunch", name="Midway Lunch Stop", lat=41.5, lon=float(xc_lons[5])),
        dwell_min=45.0,
        mode="park",
    )
    rt_xc = generate_road_trip(
        waypoints=[
            GeoPoint(id="xc_start", name="East Start", lat=41.5, lon=-83.05),
            mid_lunch,
            GeoPoint(id="xc_end", name="West End", lat=41.5, lon=-96.0),
        ],
        region=US_CROSS_COUNTRY,
        route_provider=prov_xc,
        vehicle=v_bev,
        max_daily_drive_hours=6.0,
        hotel_charge=True,
        use_overpass=False,
        dt_s=1.0,
        seed=9,
        cache_dir=str(tmp_path / "cache"),
    )
    soaks_xc = [e for e in rt_xc.manifest.events if isinstance(e, SoakEventRecord)]
    stop_types = {s.stop_type for s in soaks_xc}
    assert "park" in stop_types        # Manual 45-min lunch stop honored
    assert "charge" in stop_types      # Auto BEV DC fast stops inserted within legs
    assert "hotel" in stop_types       # Auto overnight hotel stop triggered past 6 hr driving
    hotel_soaks = [s for s in soaks_xc if s.stop_type == "hotel"]
    assert all(s.plugged_in and s.charger_kw == 7.2 and s.duration_s >= 8.0 * 3600.0 for s in hotel_soaks)
    assert rt_xc.manifest.days >= 2

    # 4. Out-of-region detection triggers auto OSRM switching cleanly
    assert point_in_region(METRO_DETROIT_NORTH.anchors["royal_oak_home"], METRO_DETROIT_NORTH) is True
    assert point_in_region(US_CROSS_COUNTRY.anchors["los_angeles"], GREAT_LAKES_CORRIDOR) is False


def test_osrm_route_provider_parsing_and_tunnel_smoothing(tmp_path: Path) -> None:
    """Verify OSRMRouteProvider offline step parsing, chunking, tunnel smoothing, and elevation enrichment."""
    from drivecycle_gen import OSRMRouteProvider, US_CROSS_COUNTRY

    mock_payload = {
        "code": "Ok",
        "routes": [
            {
                "distance": 18500.0,
                "duration": 640.0,
                "legs": [
                    {
                        "steps": [
                            {
                                "distance": 12000.0,
                                "duration": 390.0,
                                "name": "Interstate 70 West",
                                "ref": "I 70",
                                "maneuver": {"type": "depart", "bearing_before": 0, "bearing_after": 270},
                                "intersections": [{"classes": ["motorway"]}],
                                "geometry": {
                                    "type": "LineString",
                                    "coordinates": [[-105.70, 39.70], [-105.77, 39.69], [-105.84, 39.685]],
                                },
                            },
                            {
                                "distance": 2800.0,
                                "duration": 100.0,
                                "name": "Eisenhower-Johnson Memorial Tunnel",
                                "ref": "I 70",
                                "maneuver": {"type": "continue", "bearing_before": 270, "bearing_after": 265},
                                "intersections": [{"classes": ["motorway", "tunnel"]}],
                                "geometry": {
                                    "type": "LineString",
                                    "coordinates": [[-105.84, 39.685], [-105.875, 39.682]],
                                },
                            },
                            {
                                "distance": 3700.0,
                                "duration": 150.0,
                                "name": "Silverthorne Exit Ramp",
                                "ref": "",
                                "maneuver": {"type": "off ramp", "bearing_before": 265, "bearing_after": 210},
                                "intersections": [{"classes": ["motorway"]}],
                                "geometry": {
                                    "type": "LineString",
                                    "coordinates": [[-105.875, 39.682], [-105.915, 39.665]],
                                },
                            },
                        ]
                    }
                ],
            }
        ],
    }

    prov = OSRMRouteProvider(cache_dir=tmp_path / "cache")
    o = GeoPoint(id="o", name="Georgetown", lat=39.70, lon=-105.70)
    d = GeoPoint(id="d", name="Silverthorne", lat=39.665, lon=-105.915)
    route = prov._build_route_from_osrm([o, d], US_CROSS_COUNTRY, mock_payload, rng=np.random.default_rng(1))

    assert route.provider == "osrm"
    assert route.total_distance_m > 15_000.0
    assert len(route.segments) >= 4  # 12 km step split into <= 4 km sub-segments
    assert route.segments[0].highway_type == "motorway"
    assert any(s.highway_type == "motorway_link" for s in route.segments)
    cyc = synthesize_drive_cycle(route, "osrm_test", datetime(2026, 7, 11, 10, 0), dt_out_s=0.5, rng=np.random.default_rng(1))
    assert cyc.validate() == []


def test_hybrid_option_b_routing_and_geocoding(tmp_path: Path) -> None:
    """Verify Option B hybrid router selection (Detroit OSMnx, curated anchors, on-demand bbox, global OSRM) and geocoder."""
    from drivecycle_gen.geocoding import geocode_search
    from drivecycle_gen.regions import COLORADO_I70_CORRIDOR
    from drivecycle_gen.routing import build_dynamic_bbox_region, waypoints_span_km
    from drivecycle_gen.web import _StudioState

    st = _StudioState(cache_dir=str(tmp_path / "cache"))

    # 1. Arbitrary clicked points inside Metro Detroit -> local full-street OSMnx graph
    p_det1 = GeoPoint(id="42.45,-83.14", name="Ferndale St", lat=42.45, lon=-83.14)
    p_det2 = GeoPoint(id="42.58,-83.15", name="Troy St", lat=42.58, lon=-83.15)
    prov1, reg1, label1 = st.resolve_hybrid_routing([p_det1, p_det2])
    assert prov1.provider_name == "osmnx"
    assert reg1.name == "metro_detroit_north"
    assert "OSMnx" in label1

    # 2. Curated Colorado I-70 anchors -> curated OSMnx corridor graph
    p_co1 = COLORADO_I70_CORRIDOR.anchors["denver_downtown"]
    p_co2 = COLORADO_I70_CORRIDOR.anchors["golden_gateway"]
    prov2, reg2, label2 = st.resolve_hybrid_routing([p_co1, p_co2])
    assert prov2.provider_name == "osmnx"
    assert reg2.name == "colorado_i70_corridor"

    # 3. Arbitrary points in Austin, TX -> fast global OSRM by default
    p_aus1 = GeoPoint(id="30.2672,-97.7431", name="Austin Downtown", lat=30.2672, lon=-97.7431)
    p_aus2 = GeoPoint(id="30.4021,-97.7253", name="The Domain, Austin", lat=30.4021, lon=-97.7253)
    assert 10.0 < waypoints_span_km([p_aus1, p_aus2]) < 25.0
    prov3, reg3, label3 = st.resolve_hybrid_routing([p_aus1, p_aus2], high_detail_osmnx=False)
    assert prov3.provider_name == "osrm"
    assert reg3.name.startswith("custom_bbox_")
    assert "OSRM" in label3

    # 4. Same short Austin trip with high_detail_osmnx=True (< 55 km) -> on-demand OSMnx local street graph
    prov4, reg4, label4 = st.resolve_hybrid_routing([p_aus1, p_aus2], high_detail_osmnx=True)
    assert prov4.provider_name == "osmnx"
    assert reg4.name.startswith("custom_bbox_")
    assert "Local Street Graph" in label4

    # 5. Dynamic bbox near Eisenhower Tunnel still captures curated bottleneck automatically
    p_e1 = GeoPoint(id="e1", name="East", lat=39.70, lon=-105.70)
    p_e2 = GeoPoint(id="e2", name="West", lat=39.63, lon=-106.07)
    dyn = build_dynamic_bbox_region([p_e1, p_e2], bottleneck_pool=COLORADO_I70_CORRIDOR.bottlenecks)
    assert len(dyn.bottlenecks) >= 1

    # 6. Coordinate search parses directly offline without network calls
    coord_hits = geocode_search("30.2672, -97.7431", cache_dir=tmp_path / "cache")
    assert len(coord_hits) == 1
    assert abs(coord_hits[0]["lat"] - 30.2672) < 1e-4
    assert coord_hits[0]["source"] == "coords"


def test_energy_equivalent_range_and_park_stop_carryover(tmp_path):
    """Range remaining tracks true stored energy (no guess-o-meter swings) and park stops never refuel."""
    import networkx as nx
    from drivecycle_gen import COLORADO_I70_CORRIDOR, build_vehicle_spec
    from drivecycle_gen.elevation import ElevationProvider
    from drivecycle_gen.models import SoakEventRecord

    # 8-mile +5.3% uphill out-and-back synthetic corridor
    base = COLORADO_I70_CORRIDOR.anchors["silverthorne_base"]
    top = COLORADO_I70_CORRIDOR.anchors["eisenhower_tunnel_east"]
    G = nx.MultiDiGraph()
    G.graph["crs"] = "epsg:4326"
    G.add_node(0, y=base.lat, x=base.lon, highway="")
    G.add_node(1, y=top.lat, x=top.lon, highway="")
    G.add_edge(0, 1, length=12_800.0, highway="motorway", maxspeed="65 mph", name="I-70 E")
    G.add_edge(1, 0, length=12_800.0, highway="motorway", maxspeed="65 mph", name="I-70 W")

    class LinearGradeElevation(ElevationProvider):
        def get_elevations(self, coords):
            lons = np.array([c[1] for c in coords], dtype=float)
            frac = np.clip((lons - base.lon) / max(top.lon - base.lon, 1e-6), 0.0, 1.0)
            return 2675.0 + 683.0 * frac

    prov = OSMnxRouteProvider(graph=G, elevation_provider=LinearGradeElevation(), cache_dir=tmp_path / "cache")
    vspec = build_vehicle_spec("midsize_suv", "hybrid")

    sched = generate_road_trip(
        waypoints=[base, top, base],
        region=COLORADO_I70_CORRIDOR,
        route_provider=prov,
        start_time=datetime(2026, 7, 11, 10, 0),
        style="moderate",
        stop_dwell_min=5.0,
        plug_at_stops=False,
        refuel_at_stops=False,
        vehicle=vspec,
        use_overpass=False,
        dt_s=0.5,
        seed=42,
        cache_dir=str(tmp_path / "cache"),
    )

    soaks = [e for e in sched.manifest.events if isinstance(e, SoakEventRecord)]
    assert len(soaks) == 1
    assert soaks[0].stop_type == "park"
    assert not soaks[0].refueled and not soaks[0].plugged_in

    leg1 = sched.cycles["rt_leg01"]
    leg2 = sched.cycles["rt_leg02"]
    assert leg1.fuel_range_rem_mi is not None and leg2.fuel_range_rem_mi is not None

    # Climbing 8 mi at ~5.3% grade should consume ~15-45 rated-equivalent mi (NOT a 200-mi guess-o-meter plunge)
    drop_leg1 = float(leg1.fuel_range_rem_mi[0] - leg1.fuel_range_rem_mi[-1])
    assert 10.0 < drop_leg1 < 55.0, f"Unexpected climb range drop: {drop_leg1:.1f} mi"

    # Fuel range must be monotonically non-increasing across Leg 1, the unrefueled park stop, and Leg 2
    assert float(np.max(np.diff(leg1.fuel_range_rem_mi))) <= 1e-6
    assert float(leg2.fuel_range_rem_mi[0]) <= float(leg1.fuel_range_rem_mi[-1]) + 0.1
    assert float(np.max(np.diff(leg2.fuel_range_rem_mi))) <= 1e-6
    assert float(leg2.fuel_range_rem_mi[-1]) <= float(leg1.fuel_range_rem_mi[-1]) + 0.05


def test_async_simulation_job_progress_and_cancellation(tmp_path):
    """Background studio jobs report monotonic 0-100% progress and cancel cleanly on user abort or rapid re-run."""
    import time
    import pytest
    from drivecycle_gen.progress import ProgressReporter, SimulationCancelled, activate_progress
    from drivecycle_gen.web import _StudioState

    # 1. ProgressReporter subrange mapping + cooperative cancellation inside synthesize_drive_cycle
    G = _build_synthetic_detroit_graph()
    prov = OSMnxRouteProvider(graph=G, cache_dir=tmp_path / "cache")
    route = prov.route(
        METRO_DETROIT_NORTH.anchors["royal_oak_home"],
        METRO_DETROIT_NORTH.anchors["auburn_hills_office"],
        METRO_DETROIT_NORTH,
    )
    seen_pcts: list[float] = []
    rep = ProgressReporter(on_update=lambda p, _s: seen_pcts.append(p))
    with activate_progress(rep.subrange(10.0, 90.0)):
        cyc = synthesize_drive_cycle(
            route,
            trip_id="prog_test",
            start_time=datetime(2026, 4, 6, 8, 0),
            dt_out_s=0.5,
            rng=np.random.default_rng(7),
        )
    assert cyc.duration_s > 0.0
    assert len(seen_pcts) >= 2
    assert seen_pcts[0] >= 10.0 and seen_pcts[-1] <= 90.0 + 1e-6
    assert all(b >= a - 1e-9 for a, b in zip(seen_pcts, seen_pcts[1:]))

    # Pre-cancelled reporter aborts immediately with SimulationCancelled
    rep_cancel = ProgressReporter()
    rep_cancel.cancel()
    with pytest.raises(SimulationCancelled):
        with activate_progress(rep_cancel):
            synthesize_drive_cycle(
                route,
                trip_id="cancel_test",
                start_time=datetime(2026, 4, 6, 8, 0),
                dt_out_s=0.5,
                rng=np.random.default_rng(7),
            )

    # 2. _StudioState async job lifecycle: rapid re-run cancels previous job and completes latest cleanly
    state = _StudioState(cache_dir=str(tmp_path / "cache"))
    state._providers["analytic"] = prov
    state._providers["dem"] = prov

    params = {
        "region": "metro_detroit_north",
        "origin": "royal_oak_home",
        "destination": "auburn_hills_office",
        "datetime": "2026-04-06T08:00",
        "style": "moderate",
        "traffic": "rush_hour",
        "condition": "dry",
        "weather": "climatology",
        "vehicle_segment": "compact_suv",
        "vehicle_type": "bev",
        "seed": 42,
    }
    snap1 = state.start_job("trip", params, cancel_previous=True)
    snap2 = state.start_job("trip", {**params, "style": "calm"}, cancel_previous=True)
    assert snap1["job_id"] != snap2["job_id"]

    # Wait for job 2 to finish (up to 10s)
    final2 = snap2
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        final2 = state.get_job(snap2["job_id"])
        assert final2 is not None
        if final2["status"] in ("done", "error", "cancelled"):
            break
        time.sleep(0.05)

    assert final2["status"] == "done", f"Job 2 failed: {final2}"
    assert final2["progress"] == 100.0
    assert "result" in final2 and final2["result"]["summary"]["distance_km"] > 0.0

    # Explicit cancel_job on a fresh job marks it cancelled immediately
    snap3 = state.start_job("trip", params, cancel_previous=True)
    cancelled = state.cancel_job(snap3["job_id"])
    assert cancelled is not None
    assert cancelled["status"] == "cancelled"


def test_custom_fleet_mixes_and_any_city_poi_builder(tmp_path):
    """Custom archetype/plug-in mixes, any-city POI region synthesis, and fleet UI drill-down serialization."""
    import networkx as nx
    from drivecycle_gen import build_vehicle_spec
    from drivecycle_gen.city_fleet import build_city_fleet_region
    from drivecycle_gen.web import serialize_fleet_for_ui

    # 1. Build a 4-driver custom-city fleet region offline (no Overpass)
    rng = np.random.default_rng(19)
    arch_mix = {
        "standard_commuter": 50.0,
        "remote_errand": 50.0,
        "long_commuter": 0.0,
        "weekend_tripper": 0.0,
        "shift_high_mileage": 0.0,
        "habit_shift": 0.0,
    }
    plug_mix = {
        "every_day": 50.0,
        "every_other_day": 0.0,
        "every_3_days": 0.0,
        "workplace": 50.0,
        "never": 0.0,
    }
    city_reg, drv_anchors, poi_sum = build_city_fleet_region(
        center_lat=30.2672,
        center_lon=-97.7431,
        city_name="Austin, TX",
        radius_km=22.0,
        n_drivers=4,
        archetype_mix=arch_mix,
        rng=rng,
        cache_dir=tmp_path / "cache",
        use_overpass=False,
    )
    assert len(drv_anchors) == 4
    assert len(poi_sum["homes"]) == 4
    assert len(poi_sum["workplaces"]) >= 6
    assert len(poi_sum["stores"]) >= 8
    assert all(da["archetype"] in ("standard_commuter", "remote_errand") for da in drv_anchors)

    # 2. Build a small synthetic connected graph spanning all city_reg anchors and run generate_fleet
    G = nx.MultiDiGraph()
    G.graph["crs"] = "epsg:4326"
    anc_list = list(city_reg.anchors.values())
    for i, pt in enumerate(anc_list):
        G.add_node(i, y=pt.lat, x=pt.lon, highway="traffic_signals" if i % 3 == 0 else "")
    for i in range(len(anc_list)):
        j = (i + 1) % len(anc_list)
        G.add_edge(i, j, length=6500.0, highway="primary", maxspeed="45 mph", name="Congress Ave")
        G.add_edge(j, i, length=6500.0, highway="primary", maxspeed="45 mph", name="Congress Ave")
    prov = OSMnxRouteProvider(graph=G, cache_dir=tmp_path / "cache")

    vspec = build_vehicle_spec("midsize_suv", "bev", ev_range_mi=260.0)
    fleet = generate_fleet(
        region=city_reg,
        route_provider=prov,
        n_drivers=4,
        days=3,
        archetype_mix=arch_mix,
        plug_in_mix=plug_mix,
        driver_anchors=drv_anchors,
        towing_share=0.5,
        vehicle=vspec,
        start_date=datetime(2026, 4, 6),
        weather="climatology",
        weather_condition="dry",
        dt_s=0.5,
        seed=19,
        cache_dir=str(tmp_path / "cache"),
    )
    drivers = fleet.fleet_manifest["drivers"]
    assert len(drivers) == 4
    assert all(d["plug_in_cadence"] in ("every_day", "workplace") for d in drivers)
    assert all(d["archetype"] in ("standard_commuter", "remote_errand") for d in drivers)
    assert all(d["home_name"] and d["work_name"] for d in drivers)

    # 3. Verify serialize_fleet_for_ui produces analytics, volume corridors, POIs, and driver drill-down payloads
    ui_payload = serialize_fleet_for_ui(fleet, city_reg, poi_summary=poi_sum, cli_command="test")
    assert ui_payload["mode"] == "fleet"
    assert len(ui_payload["driver_payloads"]) == 4
    first_dp = ui_payload["driver_payloads"]["driver_001"]
    assert len(first_dp["prof"]["time_s"]) > 10
    assert len(first_dp["prof"]["ev_range_mi"]) == len(first_dp["prof"]["time_s"])
    assert ui_payload["fleet_map"]["radius_km"] == 22.0
    assert len(ui_payload["fleet_map"]["corridors"]) > 0
    an = ui_payload["analytics"]
    assert len(an["speed_hist"]["all_pct"]) == 20
    assert an["speed_hist"]["p85_kph"] >= an["speed_hist"]["p50_kph"] > 0.0
    assert len(an["accel_hist"]["pct"]) == 20 and an["accel_hist"]["rms_mps2"] > 0.0
    assert len(an["diurnal"]["hours"]) == 48
    assert an["daily_distance"]["p95_km"] >= an["daily_distance"]["p50_km"] >= 0.0


def test_fleet_dispersion_and_residential_only_mode(tmp_path):
    """Dispersion scales residential/workplace hubs, and residential_only converges commuters on one shared workplace."""
    from drivecycle_gen.city_fleet import build_city_fleet_region, expand_curated_fleet_region

    # 1. City mode: dispersion=8 spreads into far more home & office hubs than dispersion=2
    _, da_low, poi_low = build_city_fleet_region(
        center_lat=30.2672,
        center_lon=-97.7431,
        city_name="Austin, TX",
        radius_km=25.0,
        n_drivers=24,
        dispersion=2,
        dispersion_mode="both",
        rng=np.random.default_rng(7),
        cache_dir=tmp_path / "cache",
        use_overpass=False,
    )
    _, da_high, poi_high = build_city_fleet_region(
        center_lat=30.2672,
        center_lon=-97.7431,
        city_name="Austin, TX",
        radius_km=25.0,
        n_drivers=24,
        dispersion=8,
        dispersion_mode="both",
        rng=np.random.default_rng(7),
        cache_dir=tmp_path / "cache",
        use_overpass=False,
    )
    assert poi_high["n_home_hubs"] > poi_low["n_home_hubs"]
    assert poi_high["n_work_hubs"] > poi_low["n_work_hubs"]
    assert len({d["home_id"] for d in da_high}) > len({d["home_id"] for d in da_low})
    assert len({d["work_id"] for d in da_high}) > len({d["work_id"] for d in da_low})
    assert poi_high["shared_workplace"] is None

    # 2. City mode: residential_only spreads homes across neighborhoods while converging all drivers on 1 shared workplace
    reg_res, da_res, poi_res = build_city_fleet_region(
        center_lat=30.2672,
        center_lon=-97.7431,
        city_name="Austin, TX",
        radius_km=25.0,
        n_drivers=16,
        dispersion=6,
        dispersion_mode="residential_only",
        rng=np.random.default_rng(11),
        cache_dir=tmp_path / "cache",
        use_overpass=False,
    )
    assert poi_res["dispersion_mode"] == "residential_only"
    assert poi_res["n_work_hubs"] == 1
    assert len(poi_res["workplaces"]) == 1
    assert poi_res["shared_workplace"] == poi_res["workplaces"][0]["name"]
    assert len({d["work_id"] for d in da_res}) == 1
    assert len({d["home_id"] for d in da_res}) >= 12
    assert all(reg_res.anchors[d["work_id"]].name == poi_res["shared_workplace"] for d in da_res)

    # 3. Curated Metro Detroit region: residential_only vs both dispersion stay inside region bbox
    det_res, det_da_res, det_poi_res = expand_curated_fleet_region(
        METRO_DETROIT_NORTH,
        n_drivers=12,
        dispersion=5,
        dispersion_mode="residential_only",
        rng=np.random.default_rng(5),
        cache_dir=tmp_path / "cache",
        use_overpass=False,
    )
    assert det_poi_res["n_work_hubs"] == 1
    assert det_poi_res["shared_workplace"] is not None
    assert len({d["work_id"] for d in det_da_res}) == 1
    assert len({d["home_id"] for d in det_da_res}) >= 8
    for home in det_poi_res["homes"]:
        assert METRO_DETROIT_NORTH.south <= home["lat"] <= METRO_DETROIT_NORTH.north
        assert METRO_DETROIT_NORTH.west <= home["lon"] <= METRO_DETROIT_NORTH.east

    _, det_da_both, det_poi_both = expand_curated_fleet_region(
        METRO_DETROIT_NORTH,
        n_drivers=12,
        dispersion=8,
        dispersion_mode="both",
        rng=np.random.default_rng(5),
        cache_dir=tmp_path / "cache",
        use_overpass=False,
    )
    assert det_poi_both["n_work_hubs"] >= 10
    assert len({d["work_id"] for d in det_da_both}) >= 4
    assert det_poi_both["shared_workplace"] is None

    # 4. Feasibility & land-use masking: residential homes never overlap workplaces or highways
    from drivecycle_gen.city_fleet import _NON_RESIDENTIAL_ROAD_RE, _haversine_km, _is_land_use_compatible

    wp_list = [{"lat": 41.8827, "lon": -87.6233}]
    assert not _is_land_use_compatible(41.8830, -87.6235, "home", workplaces=wp_list)
    assert not _is_land_use_compatible(41.8900, -87.6233, "home", shared_workplace=wp_list[0])
    assert _is_land_use_compatible(41.9200, -87.6600, "home", workplaces=wp_list, shared_workplace=wp_list[0])
    assert _NON_RESIDENTIAL_ROAD_RE.search("North Lake Shore Drive")
    assert _NON_RESIDENTIAL_ROAD_RE.search("I-90 Express")
    assert not _NON_RESIDENTIAL_ROAD_RE.search("West Roscoe Street")

    # All placed city home hubs stay clear of every workplace hub (>= 0.30 km)
    for h in poi_high["homes"]:
        for w in poi_high["workplaces"]:
            assert _haversine_km(h["lat"], h["lon"], w["lat"], w["lon"]) >= 0.30

    # 5. Locked shared workplace address in residential_only mode (e.g., Chrysler Tech Center in Auburn Hills)
    locked_ctc = {"name": "Chrysler Technology Center", "lat": 42.6552, "lon": -83.2292}
    reg_ctc, da_ctc, poi_ctc = build_city_fleet_region(
        center_lat=42.6875,
        center_lon=-83.2341,
        city_name="Auburn Hills, MI",
        radius_km=25.0,
        n_drivers=20,
        dispersion=5,
        dispersion_mode="residential_only",
        shared_workplace=locked_ctc,
        rng=np.random.default_rng(13),
        cache_dir=tmp_path / "cache",
        use_overpass=False,
    )
    assert poi_ctc["shared_workplace"] == "Chrysler Technology Center"
    assert len(poi_ctc["workplaces"]) == 1
    assert abs(poi_ctc["workplaces"][0]["lat"] - 42.6552) < 1e-4
    assert all(reg_ctc.anchors[d["work_id"]].name == "Chrysler Technology Center" for d in da_ctc)

    det_ctc, det_da_ctc, det_poi_ctc = expand_curated_fleet_region(
        METRO_DETROIT_NORTH,
        n_drivers=10,
        dispersion=5,
        dispersion_mode="residential_only",
        shared_workplace=locked_ctc,
        rng=np.random.default_rng(13),
        cache_dir=tmp_path / "cache",
        use_overpass=False,
    )
    assert det_poi_ctc["shared_workplace"] == "Chrysler Technology Center"
    assert all(det_ctc.anchors[d["work_id"]].name == "Chrysler Technology Center" for d in det_da_ctc)


def test_nasa_power_cold_road_load_aux_ordering_and_pre_drive_idle(tmp_path, monkeypatch):
    """Verify -30 C floor, EPA cold road-load curve, Conv<HEV<PHEV<BEV cold aux, hot AC regimes, cold idle, and NASA POWER batch caching."""
    import requests
    from drivecycle_gen import (
        DiurnalTemperatureModel,
        MIN_AMBIENT_TEMP_C,
        NasaPowerWeatherProvider,
        build_vehicle_spec,
        cold_road_load_multiplier,
        hvac_aux_power_kw,
    )
    from drivecycle_gen.export import export_cycle_npz

    # 1. Global -30 degC temperature floor
    tm_arctic = DiurnalTemperatureModel("arctic", mean_c=-42.0, diurnal_half_amp_c=4.0)
    assert tm_arctic.temperature_at(datetime(2026, 1, 15, 5, 0)) == MIN_AMBIENT_TEMP_C == -30.0

    # 2. EPA cold road-load curve: +0% @ 20 C, +10% @ -7 C, +25% max @ -30 C (and clamped below -30 C)
    assert abs(float(cold_road_load_multiplier(20.0)) - 1.00) < 1e-4
    assert abs(float(cold_road_load_multiplier(-7.0)) - 1.10) < 0.005
    assert abs(float(cold_road_load_multiplier(-30.0)) - 1.25) < 0.005
    assert abs(float(cold_road_load_multiplier(-45.0)) - 1.25) < 0.005

    # 3. Cold accessory power: strict ordering Conv < HEV < PHEV < BEV & high-to-low decay over time
    t_grid = np.array([0.0, 120.0, 300.0, 900.0, 1800.0])
    cold_t = np.full_like(t_grid, -20.0)
    aux_ice = hvac_aux_power_kw(cold_t, vehicle_type="ice", elapsed_s=t_grid)
    aux_hev = hvac_aux_power_kw(cold_t, vehicle_type="hybrid", elapsed_s=t_grid)
    aux_phev = hvac_aux_power_kw(cold_t, vehicle_type="phev", elapsed_s=t_grid)
    aux_bev = hvac_aux_power_kw(cold_t, vehicle_type="bev", elapsed_s=t_grid)
    assert np.all(aux_ice < aux_hev)
    assert np.all(aux_hev < aux_phev)
    assert np.all(aux_phev < aux_bev)
    assert 4.5 <= aux_bev[0] <= 7.1
    assert 1.2 <= aux_bev[-1] <= 2.4
    assert aux_bev[0] > aux_bev[-1] + 2.5

    # 4. Hot climate regimes: 30 C levels out vs 42 C extreme heat stays continuously high
    aux_30 = hvac_aux_power_kw(np.full_like(t_grid, 30.0), vehicle_type="bev", elapsed_s=t_grid, solar_w_m2=750.0)
    aux_42 = hvac_aux_power_kw(np.full_like(t_grid, 42.0), vehicle_type="bev", elapsed_s=t_grid, solar_w_m2=850.0)
    assert aux_30[0] > aux_30[-1] + 0.6
    assert aux_30[-1] < 2.2
    assert aux_42[-1] > 3.2 and aux_42[-1] > aux_30[-1] + 1.5

    # 5. Cold pre-drive idle probability scales with cold severity, respects 120 s cap, and exports aux_power_kw
    G = _build_synthetic_detroit_graph()
    prov = OSMnxRouteProvider(graph=G)
    route = prov.route(
        METRO_DETROIT_NORTH.anchors["royal_oak_home"],
        METRO_DETROIT_NORTH.anchors["auburn_hills_office"],
        METRO_DETROIT_NORTH,
    )
    tm_warm = DiurnalTemperatureModel("warm", mean_c=20.0, diurnal_half_amp_c=1.0, synoptic_amp_c=0.0)
    tm_mild = DiurnalTemperatureModel("mild_cold", mean_c=0.0, diurnal_half_amp_c=0.5, synoptic_amp_c=0.0)
    tm_frigid = DiurnalTemperatureModel("frigid", mean_c=-22.0, diurnal_half_amp_c=0.5, synoptic_amp_c=0.0)
    v_bev = build_vehicle_spec("midsize_suv", "bev", cold_idle_warmup_enabled=True, cold_idle_max_s=120.0)
    v_no_idle = build_vehicle_spec("midsize_suv", "bev", cold_idle_warmup_enabled=False)

    warm_idles = [
        synthesize_drive_cycle(route, f"w{i}", datetime(2026, 7, 10, 8, 0), temp_model=tm_warm, vehicle=v_bev, dt_out_s=0.5, rng=np.random.default_rng(i)).metadata["pre_drive_idle_s"]
        for i in range(12)
    ]
    mild_idles = [
        synthesize_drive_cycle(route, f"m{i}", datetime(2026, 1, 10, 8, 0), temp_model=tm_mild, vehicle=v_bev, dt_out_s=0.5, rng=np.random.default_rng(i)).metadata["pre_drive_idle_s"]
        for i in range(25)
    ]
    frigid_cycles = [
        synthesize_drive_cycle(route, f"f{i}", datetime(2026, 1, 10, 8, 0), temp_model=tm_frigid, vehicle=v_bev, dt_out_s=0.5, rng=np.random.default_rng(i))
        for i in range(25)
    ]
    frigid_idles = [c.metadata["pre_drive_idle_s"] for c in frigid_cycles]
    off_idle = synthesize_drive_cycle(route, "off", datetime(2026, 1, 10, 8, 0), temp_model=tm_frigid, vehicle=v_no_idle, dt_out_s=0.5, rng=np.random.default_rng(1)).metadata["pre_drive_idle_s"]

    assert all(x == 0.0 for x in warm_idles)
    assert off_idle == 0.0
    assert sum(x > 0 for x in frigid_idles) > sum(x > 0 for x in mild_idles)
    assert all(0.0 <= x <= 120.0 for x in frigid_idles)
    c0 = frigid_cycles[0]
    assert c0.aux_power_kw is not None and len(c0.aux_power_kw) == len(c0.time_s)
    assert float(c0.aux_power_kw[0]) > float(c0.aux_power_kw[-1]) + 1.0
    npz_p = export_cycle_npz(c0, tmp_path / "cold.npz")
    assert "aux_power_kw" in np.load(npz_p)

    # 6. NASA POWER single-batch prefetch & anti-spam caching (1 HTTP call total for multi-day window)
    call_count = {"n": 0}

    class _FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "properties": {
                    "parameter": {
                        "T2M": {"2024011907": -8.0, "2024011908": -7.5, "2024012008": 4.0},
                        "PRECTOTCORR": {"2024011907": 1.2, "2024011908": 1.5, "2024012008": 0.0},
                        "ALLSKY_SFC_SW_DWN": {"2024011907": 20.0, "2024011908": 65.0, "2024012008": 180.0},
                    }
                }
            }

    def _fake_get(url, params=None, timeout=None):
        call_count["n"] += 1
        return _FakeResp()

    monkeypatch.setattr(requests, "get", _fake_get)
    nasa = NasaPowerWeatherProvider(lat=42.6875, lon=-83.2341, cache_dir=tmp_path / "nasa_cache", historical_year=2024)
    assert nasa.lat == 42.5 and nasa.lon == -83.0  # Snapped to 0.5-deg grid
    # Future date (2028-01-19) maps cleanly onto completed historical year 2024
    nasa.prefetch_window(datetime(2028, 1, 19, 0, 0), datetime(2028, 1, 21, 0, 0))
    assert call_count["n"] == 1
    assert nasa.condition_at(datetime(2028, 1, 19, 8, 0)) == "snow"
    assert nasa.condition_at(datetime(2028, 1, 20, 8, 0)) == "dry"
    assert abs(nasa.temperature_at(datetime(2028, 1, 19, 8, 0)) - (-7.5)) < 1.0
    # Second instance with same cache dir must hit disk/memory with 0 additional HTTP calls
    nasa2 = NasaPowerWeatherProvider(lat=42.65, lon=-83.22, cache_dir=tmp_path / "nasa_cache", historical_year=2024)
    nasa2.prefetch_window(datetime(2028, 1, 19, 0, 0), datetime(2028, 1, 21, 0, 0))
    assert call_count["n"] == 1


def test_crisp_low_speed_stop_decel_and_creep_behavior() -> None:
    """Verify 3.5 mph -> 0 mph stop decel completes crisply (<= 2.5 s) and parking + traffic-queue creep work."""
    # Build a synthetic 2.4 km urban arterial corridor with 5 signalized intersections & local start/end
    segs = [
        RouteSegment(length_m=300.0, speed_limit_mps=13.4, highway_type="residential", has_signal=True, start_lat=42.50, start_lon=-83.16, end_lat=42.503, end_lon=-83.16),
        RouteSegment(length_m=450.0, speed_limit_mps=17.9, highway_type="primary", has_signal=True, start_lat=42.503, start_lon=-83.16, end_lat=42.507, end_lon=-83.16),
        RouteSegment(length_m=450.0, speed_limit_mps=17.9, highway_type="primary", has_signal=True, start_lat=42.507, start_lon=-83.16, end_lat=42.511, end_lon=-83.16),
        RouteSegment(length_m=450.0, speed_limit_mps=17.9, highway_type="primary", has_signal=True, start_lat=42.511, start_lon=-83.16, end_lat=42.515, end_lon=-83.16),
        RouteSegment(length_m=450.0, speed_limit_mps=17.9, highway_type="primary", has_signal=True, start_lat=42.515, start_lon=-83.16, end_lat=42.519, end_lon=-83.16),
        RouteSegment(length_m=300.0, speed_limit_mps=13.4, highway_type="residential", has_signal=False, start_lat=42.519, start_lon=-83.16, end_lat=42.522, end_lon=-83.16),
    ]
    urban_route = Route(
        origin_id="res_start",
        destination_id="res_end",
        region="metro_detroit_north",
        provider="test",
        total_distance_m=sum(s.length_m for s in segs),
        estimated_duration_s=240.0,
        segments=segs,
    )

    low_spd_stop_durs: list[float] = []
    total_queue_creeps = 0
    for seed in range(8):
        cyc = synthesize_drive_cycle(
            urban_route,
            trip_id=f"urb_{seed}",
            start_time=datetime(2026, 4, 6, 8, 15),
            style="moderate",
            traffic="rush_hour",
            dt_out_s=0.2,
            rng=np.random.default_rng(seed),
            weather_condition="dry",
        )
        assert cyc.validate() == []
        assert cyc.metadata["parking_creep_events"] == 2
        total_queue_creeps += int(cyc.metadata["queue_creep_events"])

        # Measure duration of every final stop decel from crossing 3.5 mph (1.56 m/s) down to standstill (< 0.1 m/s)
        v = cyc.vel_mps
        t = cyc.time_s
        stopped = v < 0.10
        entries = np.flatnonzero((~stopped[:-1]) & stopped[1:]) + 1
        for idx_stop in entries:
            j = idx_stop - 1
            while j > 0 and v[j] < 1.56 and v[j] > 0.05:
                j -= 1
            if v[j] >= 1.56:
                dur = float(t[idx_stop] - t[j])
                low_spd_stop_durs.append(dur)

    assert len(low_spd_stop_durs) >= 10
    assert float(np.median(low_spd_stop_durs)) <= 2.0, f"Low-speed stop decel too sluggish: median={np.median(low_spd_stop_durs):.2f}s"
    assert max(low_spd_stop_durs) <= 3.0, f"Max 3.5->0 mph stop decel too long: {max(low_spd_stop_durs):.2f}s"
    assert total_queue_creeps >= 1, "Expected at least one traffic-queue creep event across 8 rush-hour urban trips"


def test_towing_weight_and_kw_aux_bounds() -> None:
    """Verify physical trailer weight conversion (up to 12,000 lb), 12 kW cold / 10 kW hot aux bounds, and seed 83 default."""
    from drivecycle_gen.cli import _build_parser
    from drivecycle_gen.vehicle import build_vehicle_spec, hvac_aux_power_kw, trailer_lbs_to_load_factor
    from drivecycle_gen.weather import NasaPowerWeatherProvider, resolve_weather_condition

    assert trailer_lbs_to_load_factor(0.0, 4750.0) == 1.0
    assert trailer_lbs_to_load_factor(4750.0, 4750.0) == 2.0
    assert trailer_lbs_to_load_factor(12000.0, 5500.0) == round(1.0 + 12000.0 / 5500.0, 3)
    assert trailer_lbs_to_load_factor(12000.0, 4750.0) <= 3.6

    # Powertrain-specific minimum accessory power floors: 0.7 kW for HEV/PHEV, 0.3 kW for ICE/BEV
    vspec_zero = build_vehicle_spec(segment="midsize_suv", vehicle_type="bev", aux_cold_scale=0.0, aux_hot_scale=0.0)
    assert vspec_zero.aux_cold_scale == 0.0 and vspec_zero.aux_hot_scale == 0.0
    assert np.allclose(hvac_aux_power_kw(np.array([-20.0, 20.0, 40.0]), vehicle_type="bev", cold_scale=0.0, hot_scale=0.0), 0.30)
    assert np.allclose(hvac_aux_power_kw(np.array([-20.0, 20.0, 40.0]), vehicle_type="ice", cold_scale=0.0, hot_scale=0.0), 0.30)
    assert np.allclose(hvac_aux_power_kw(np.array([-20.0, 20.0, 40.0]), vehicle_type="hybrid", cold_scale=0.0, hot_scale=0.0), 0.70)
    assert np.allclose(hvac_aux_power_kw(np.array([-20.0, 20.0, 40.0]), vehicle_type="phev", cold_scale=0.0, hot_scale=0.0), 0.70)
    # Mild 20 C ambient also respects exact minimum cap
    assert float(hvac_aux_power_kw(np.array([20.0]), vehicle_type="hybrid")[0]) == 0.70
    assert float(hvac_aux_power_kw(np.array([20.0]), vehicle_type="phev")[0]) == 0.70
    assert float(hvac_aux_power_kw(np.array([20.0]), vehicle_type="bev")[0]) == 0.30
    assert float(hvac_aux_power_kw(np.array([20.0]), vehicle_type="ice")[0]) == 0.30

    vspec_max = build_vehicle_spec(segment="midsize_suv", vehicle_type="ice", aux_cold_scale=30.0, aux_hot_scale=12.0)
    assert vspec_max.aux_cold_scale == 30.0 and vspec_max.aux_hot_scale == 12.0

    # Default CLI seed is 83
    args = _build_parser().parse_args(["trip", "--from", "a", "--to", "b"])
    assert args.seed == 83

    # Historical NASA POWER auto road conditions: rain, heavy_rain, snow, snowpack persistence, and ice
    nasa = NasaPowerWeatherProvider(lat=42.5, lon=-83.0, historical_year=2024)
    nasa._fetched_days.add("20240115")
    nasa._t2m.update({
        "2024011506": -4.0, "2024011507": -4.0, "2024011508": -4.0,
        "2024011509": -4.0, "2024011510": -4.0, "2024011511": -3.0,
        "2024011512": 0.0,  "2024011515": 10.0, "2024011516": 12.0,
    })
    nasa._precip.update({
        "2024011506": 2.0, "2024011507": 0.0, "2024011508": 0.0,
        "2024011509": 0.0, "2024011510": 0.0, "2024011511": 0.0,
        "2024011512": 0.8, "2024011515": 1.2, "2024011516": 5.0,
    })
    assert resolve_weather_condition("auto", dt=datetime(2026, 1, 15, 6, 0), temp_model=nasa).name == "snow"
    # 5 hours after a 2.0 mm snowfall below freezing -> snowpack persistence keeps roads snowy
    assert resolve_weather_condition("auto", dt=datetime(2026, 1, 15, 11, 0), temp_model=nasa).name == "snow"
    assert resolve_weather_condition("auto", dt=datetime(2026, 1, 15, 12, 0), temp_model=nasa).name == "ice"
    assert resolve_weather_condition("auto", dt=datetime(2026, 1, 15, 15, 0), temp_model=nasa).name == "rain"
    assert resolve_weather_condition("auto", dt=datetime(2026, 1, 15, 16, 0), temp_model=nasa).name == "heavy_rain"


def test_only_bev_auto_charges_and_phev_rare_workplace_charging() -> None:
    """Only pure BEVs auto-stop for electrical charging; PHEV/HEV refuel gasoline and PHEV only charges at work if chargers exist."""
    from drivecycle_gen.models import GeoPoint, RegionSpec, SoakEventRecord
    from drivecycle_gen.personas import PersonaSpec
    from drivecycle_gen.scheduler import _decide_cadence_charging, generate_road_trip
    from drivecycle_gen.vehicle import build_vehicle_spec

    per = PersonaSpec(
        name="test_commuter",
        description="Test commuter",
        home_id="h1",
        work_id="w1",
        errand_ids=[],
        home_charger_kw=7.2,
        work_charger_kw=7.2,
    )
    phev = build_vehicle_spec(segment="midsize_suv", vehicle_type="phev", plug_in_cadence="every_day")
    phev_wp = build_vehicle_spec(segment="midsize_suv", vehicle_type="phev", plug_in_cadence="workplace")
    bev = build_vehicle_spec(segment="midsize_suv", vehicle_type="bev", plug_in_cadence="every_day")
    t_now = datetime(2026, 4, 7, 21, 0)
    t_last = datetime(2026, 4, 6, 21, 0)

    # 1. PHEV overnight at home -> plugs in
    pl, kw, _ = _decide_cadence_charging("h1", t_now, 8 * 3600.0, per, phev, 0.1, t_last, 7.2, 2)
    assert pl is True and kw == 7.2

    # 2. PHEV at workplace WITHOUT chargers (anchor_charger_kw=0.0) -> NEVER plugs in (even with workplace cadence!)
    pl_no, kw_no, reason_no = _decide_cadence_charging("w1", t_now, 8 * 3600.0, per, phev_wp, 0.1, t_last, 0.0, 2)
    assert pl_no is False and kw_no == 0.0 and reason_no == "no_workplace_charger"

    # 3. PHEV at workplace WITH chargers (anchor_charger_kw=7.2) -> can plug in
    pl_yes, kw_yes, _ = _decide_cadence_charging("w1", t_now, 8 * 3600.0, per, phev, 0.2, t_last, 7.2, 2)
    assert pl_yes is True and kw_yes == 7.2

    # 4. Mid-day public DC fast charger when EV battery is empty: BEV plugs in, PHEV does NOT
    pl_phev_dc, _, _ = _decide_cadence_charging("public_dc", t_now, 3600.0, per, phev, 0.0, t_last, 150.0, 2)
    pl_bev_dc, kw_bev_dc, _ = _decide_cadence_charging("public_dc", t_now, 3600.0, per, bev, 0.05, t_last, 150.0, 2)
    assert pl_phev_dc is False
    assert pl_bev_dc is True and kw_bev_dc == 150.0

    # 5. Highway road trip with auto corridor stops: BEV charges, PHEV and HEV ONLY refuel gasoline
    p_a = GeoPoint(id="a", name="Start", lat=42.33, lon=-83.05, location_type="home", charger_kw=7.2)
    p_b = GeoPoint(id="b", name="End", lat=41.88, lon=-87.63, location_type="highway_dest", charger_kw=0.0)
    reg = RegionSpec(
        name="test_corridor",
        display_name="Test Corridor",
        south=41.5, north=42.6, west=-88.0, east=-82.8,
        reference_elevation_m=200.0,
        anchors={"a": p_a, "b": p_b},
    )

    class _StraightHighwayProvider:
        provider_name = "test"

        def route_through(self, pts: list[GeoPoint], region: RegionSpec, rng=None) -> Route:
            segs: list[RouteSegment] = []
            for p0, p1 in zip(pts[:-1], pts[1:]):
                d_km = max(5.0, float(np.hypot((p1.lat - p0.lat) * 111.0, (p1.lon - p0.lon) * 82.0)))
                n_s = max(4, int(d_km / 20.0))
                for k in range(n_s):
                    f0, f1 = k / n_s, (k + 1) / n_s
                    segs.append(
                        RouteSegment(
                            length_m=(d_km * 1000.0) / n_s,
                            speed_limit_mps=31.3,
                            highway_type="motorway",
                            start_lat=p0.lat + (p1.lat - p0.lat) * f0,
                            start_lon=p0.lon + (p1.lon - p0.lon) * f0,
                            end_lat=p0.lat + (p1.lat - p0.lat) * f1,
                            end_lon=p0.lon + (p1.lon - p0.lon) * f1,
                        )
                    )
            tot = sum(s.length_m for s in segs)
            return Route(
                origin_id=pts[0].id, destination_id=pts[-1].id, region=region.name,
                provider="test", total_distance_m=tot, estimated_duration_s=tot / 30.0, segments=segs,
            )

    prov = _StraightHighwayProvider()
    for vtype in ("bev", "phev", "hybrid"):
        vs = build_vehicle_spec(segment="midsize_suv", vehicle_type=vtype)
        sched = generate_road_trip(
            waypoints=[p_a, p_b],
            region=reg,
            route_provider=prov,  # type: ignore[arg-type]
            vehicle=vs,
            plug_at_stops=True,
            refuel_at_stops=True,
            auto_stop_interval_km=150.0,
            use_overpass=False,
            dt_s=1.0,
            seed=42,
        )
        soaks = [e for e in sched.manifest.events if isinstance(e, SoakEventRecord)]
        assert len(soaks) >= 1, f"Expected auto-stops for {vtype}"
        if vtype == "bev":
            assert all(s.plugged_in and not s.refueled for s in soaks)
        else:
            assert all((not s.plugged_in) and s.refueled for s in soaks), f"{vtype} must only refuel, never auto-stop to charge"


def test_sae_j2807_towing_road_load_wind_aero_and_corridor_climate() -> None:
    """Verify SAE J2807 towing road-load curve, trailer profile ordering, wind aero, and CorridorWeatherModel."""
    from drivecycle_gen.models import DriveCycle
    from drivecycle_gen.vehicle import build_vehicle_spec, estimate_cycle_energy, towing_road_load_coeffs
    from drivecycle_gen.weather import (
        CorridorWeatherModel,
        DiurnalTemperatureModel,
        get_corridor_temperature_model,
    )

    truck = build_vehicle_spec(segment="light_duty_truck", vehicle_type="bev")
    c0 = towing_road_load_coeffs(truck, 0.0, "auto")
    c5 = towing_road_load_coeffs(truck, 5000.0, "auto")
    c10 = towing_road_load_coeffs(truck, 10000.0, "auto")
    c12 = towing_road_load_coeffs(truck, 12000.0, "auto")
    assert c0["road_load_mult_70mph"] == 1.0
    assert 1.80 <= c5["road_load_mult_70mph"] <= 2.15
    assert 2.40 <= c10["road_load_mult_70mph"] <= 2.85
    assert c12["road_load_mult_70mph"] > c10["road_load_mult_70mph"]

    # Trailer profile ordering at 7,500 lb
    mults = [
        towing_road_load_coeffs(truck, 7500.0, t)["road_load_mult_70mph"]  # type: ignore[arg-type]
        for t in ("flatbed", "boat_utility", "auto", "enclosed_camper", "tall_rv")
    ]
    assert mults == sorted(mults) and mults[0] < mults[-1]

    # Headwind > crosswind > calm > tailwind on steady 70 mph (31.3 m/s) flat cruise
    n = 120
    t_s = np.arange(n, dtype=float)
    v_mps = np.full(n, 31.3, dtype=float)
    z = np.zeros(n, dtype=float)
    amb = np.full(n, 20.0, dtype=float)

    def _run_wind(hw: float, cw: float, tow_lbs: float = 0.0, ttype: str = "auto") -> float:
        cyc = DriveCycle(
            trip_id="wind_test",
            time_s=t_s,
            vel_mps=v_mps,
            accel_mps2=z,
            grade_pct=z,
            ambient_temp_c=amb,
            dt_s=1.0,
            headwind_mps=np.full(n, hw, dtype=float),
            crosswind_mps=np.full(n, cw, dtype=float),
        )
        res = estimate_cycle_energy(cyc, truck, trailer_weight_lbs=tow_lbs, trailer_type=ttype)  # type: ignore[arg-type]
        return float(np.mean(res["wheel_power_kw"]))

    p_tail = _run_wind(-8.0, 0.0)
    p_calm = _run_wind(0.0, 0.0)
    p_cross = _run_wind(0.0, 8.0)
    p_head = _run_wind(8.0, 0.0)
    assert p_tail < p_calm < p_cross < p_head

    # Tall RV experiences much higher road load & crosswind yaw penalty than flatbed
    p_flat = _run_wind(0.0, 8.0, tow_lbs=7500.0, ttype="flatbed")
    p_rv = _run_wind(0.0, 8.0, tow_lbs=7500.0, ttype="tall_rv")
    assert p_rv > p_flat * 1.25

    # CorridorWeatherModel spatial interpolation across long corridor
    st_cold = DiurnalTemperatureModel(name="cold", mean_c=-10.0, diurnal_half_amp_c=0.0, synoptic_amp_c=0.0)
    st_hot = DiurnalTemperatureModel(name="hot", mean_c=38.0, diurnal_half_amp_c=0.0, synoptic_amp_c=0.0)
    cm = CorridorWeatherModel([(42.33, -83.05, st_cold), (33.45, -112.07, st_hot)])
    dt_t = datetime(2026, 7, 15, 14, 0)
    t_det = cm.temperature_at(dt_t, lat=42.33, lon=-83.05)
    t_phx = cm.temperature_at(dt_t, lat=33.45, lon=-112.07)
    t_mid = cm.temperature_at(dt_t, lat=37.89, lon=-97.56)
    assert t_det < 0.0 and t_phx > 30.0 and (t_det + 10.0 < t_mid < t_phx - 10.0)

    # Factory chooses CorridorWeatherModel for Detroit -> LA, single station for 15 km local trip
    long_m = get_corridor_temperature_model([(42.33, -83.05), (39.74, -104.99), (34.05, -118.24)], mode="climatology")
    short_m = get_corridor_temperature_model([(42.33, -83.05), (42.45, -83.14)], mode="climatology")
    assert isinstance(long_m, CorridorWeatherModel) and len(long_m.stations) >= 3
    assert not isinstance(short_m, CorridorWeatherModel)


def test_multicore_fleet_spawn_determinism() -> None:
    """Verify multi-core spawn ProcessPoolExecutor produces bit-for-bit identical fleet output to 1-core sequential."""
    from drivecycle_gen.vehicle import build_vehicle_spec

    G = _build_synthetic_detroit_graph()
    provider = OSMnxRouteProvider(graph=G)
    veh = build_vehicle_spec(segment="midsize_suv", vehicle_type="bev")

    f1 = generate_fleet(
        METRO_DETROIT_NORTH,
        provider,
        n_drivers=6,
        days=3,
        vehicle=veh,
        weather="detroit_winter",
        weather_condition="dry",
        dt_s=0.5,
        seed=83,
        workers=1,
    )
    f4 = generate_fleet(
        METRO_DETROIT_NORTH,
        provider,
        n_drivers=6,
        days=3,
        vehicle=veh,
        weather="detroit_winter",
        weather_condition="dry",
        dt_s=0.5,
        seed=83,
        workers=4,
    )
    assert f1.fleet_manifest["workers_used"] == 1
    assert f4.fleet_manifest["workers_used"] == 4
    assert f1.fleet_manifest["summary"] == f4.fleet_manifest["summary"]
    assert f1.fleet_manifest["drivers"] == f4.fleet_manifest["drivers"]
    for did in f1.schedules:
        assert list(f1.schedules[did].cycles.keys()) == list(f4.schedules[did].cycles.keys())
        for tid, cyc1 in f1.schedules[did].cycles.items():
            cyc4 = f4.schedules[did].cycles[tid]
            assert np.allclose(cyc1.vel_mps, cyc4.vel_mps)
            assert np.allclose(cyc1.aux_power_kw, cyc4.aux_power_kw)


def test_fleet_zip_batch_export_csv_mat_npz() -> None:
    """Verify export_fleet_zip_bytes packages manifest, drivers_summary.csv, and per-driver CSV/MAT/NPZ cycles."""
    import io
    import json
    import zipfile

    from drivecycle_gen.export import export_fleet_zip_bytes
    from drivecycle_gen.vehicle import build_vehicle_spec

    G = _build_synthetic_detroit_graph()
    provider = OSMnxRouteProvider(graph=G)
    veh = build_vehicle_spec(segment="midsize_suv", vehicle_type="bev")

    fleet = generate_fleet(
        METRO_DETROIT_NORTH,
        provider,
        n_drivers=3,
        days=2,
        vehicle=veh,
        weather="detroit_winter",
        weather_condition="dry",
        dt_s=0.5,
        seed=83,
        workers=1,
    )
    raw_zip = export_fleet_zip_bytes(fleet, formats=("csv", "mat", "npz"), soak_dt_s=60.0)
    assert len(raw_zip) > 2000

    with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
        names = set(zf.namelist())
        assert "fleet_manifest.json" in names
        assert "drivers_summary.csv" in names

        manifest = json.loads(zf.read("fleet_manifest.json").decode("utf-8"))
        assert manifest["n_drivers"] == 3
        summary_lines = zf.read("drivers_summary.csv").decode("utf-8").strip().splitlines()
        assert len(summary_lines) == 4  # header + 3 drivers
        assert "driver_id" in summary_lines[0] and "distance_mi" in summary_lines[0]

        for did in sorted(fleet.schedules.keys()):
            assert f"drivers/{did}/schedule.json" in names
            assert f"drivers/{did}/full_cycle.csv" in names
            assert f"drivers/{did}/full_cycle.mat" in names
            assert f"drivers/{did}/full_cycle.npz" in names

            csv_head = zf.read(f"drivers/{did}/full_cycle.csv").decode("utf-8").splitlines()[0]
            assert "headwind_mps" in csv_head and "aux_power_kw" in csv_head

            npz_data = np.load(io.BytesIO(zf.read(f"drivers/{did}/full_cycle.npz")))
            assert "time" in npz_data and "headwind_mps" in npz_data and len(npz_data["time"]) > 50

            mat_data = loadmat(io.BytesIO(zf.read(f"drivers/{did}/full_cycle.mat")))
            assert "cyc_time" in mat_data and "cyc_headwind_mps" in mat_data


def test_cold_battery_regen_derating_and_thermal_soak() -> None:
    """Verify cold-pack regen power derating, plugged-in thermal preconditioning, and in-drive pack warming."""
    from drivecycle_gen.models import DriveCycle
    from drivecycle_gen.vehicle import (
        build_vehicle_spec,
        cold_regen_power_scale,
        estimate_cycle_energy,
        soak_battery_pack_temp_c,
    )

    assert cold_regen_power_scale(20.0) == 1.0
    assert 0.30 <= cold_regen_power_scale(0.0) <= 0.40
    assert 0.08 <= cold_regen_power_scale(-10.0) <= 0.12
    assert cold_regen_power_scale(-20.0) <= 0.05

    # Unplugged overnight cold soak cools toward -15 C; plugged-in L2 keeps pack warm (> 8 C)
    t_unplugged = soak_battery_pack_temp_c(15.0, -15.0, soak_min=600.0, vehicle_type="bev", plugged_in=False)
    t_plugged = soak_battery_pack_temp_c(15.0, -15.0, soak_min=600.0, vehicle_type="bev", plugged_in=True, charger_kw=7.2)
    assert t_unplugged < -5.0
    assert t_plugged > 8.0

    # Steep descent at 60% SOC: cold-soaked BEV captures far less regen than preconditioned or warm BEV
    bev = build_vehicle_spec("midsize_suv", "bev")
    n = 301
    t = np.linspace(0.0, 300.0, n)

    def _descent(amb_c: float, prior_plugged: bool = False) -> dict[str, object]:
        cyc = DriveCycle(
            trip_id="cold_desc",
            time_s=t,
            vel_mps=np.full(n, 28.0),
            accel_mps2=np.zeros(n),
            grade_pct=np.full(n, -7.0),
            ambient_temp_c=np.full(n, amb_c),
            dt_s=1.0,
            elevation_m=np.linspace(3200.0, 2600.0, n),
        )
        return estimate_cycle_energy(cyc, bev, init_ev_frac=0.60, prior_plugged_in=prior_plugged)

    r_warm = _descent(20.0, prior_plugged=False)
    r_pre = _descent(-15.0, prior_plugged=True)
    r_cold = _descent(-15.0, prior_plugged=False)

    assert float(r_cold["trip_regen_kwh"]) < float(r_pre["trip_regen_kwh"]) < float(r_warm["trip_regen_kwh"])
    assert float(r_cold["cold_regen_derated_s"]) > 150.0
    assert float(r_warm["cold_regen_derated_s"]) == 0.0

    # Cold-soaked winter highway drive warms the pack over time via ohmic + heater thermal input
    winter_drive = DriveCycle(
        trip_id="winter_drive",
        time_s=np.linspace(0.0, 1200.0, 1201),
        vel_mps=np.full(1201, 29.0),
        accel_mps2=np.zeros(1201),
        grade_pct=np.zeros(1201),
        ambient_temp_c=np.full(1201, -12.0),
        dt_s=1.0,
        elevation_m=np.full(1201, 250.0),
    )
    r_drv = estimate_cycle_energy(winter_drive, bev, init_ev_frac=0.80, init_pack_temp_c=-12.0)
    assert float(r_drv["pack_temp_end_c"]) > float(r_drv["pack_temp_start_c"]) + 3.0


def test_curvature_lateral_accel_speed_physics() -> None:
    """Verify polyline curvature caps speed by sqrt(a_lat * R), scaling down in snow and towing."""
    import math

    # Build a ~600 m highway segment with a smooth 90-deg circular arc of radius R = 70 m in the middle
    r_arc = 70.0
    lat0, lon0 = 39.74, -105.00
    cos_lat = math.cos(math.radians(lat0))
    pts_xy: list[tuple[float, float]] = []
    # 250 m straight east
    for x in np.linspace(0.0, 250.0, 26):
        pts_xy.append((float(x), 0.0))
    # 90-deg curve turning north (center at (250, 70))
    for ang in np.linspace(-math.pi / 2.0, 0.0, 24)[1:]:
        pts_xy.append((250.0 + r_arc * math.cos(ang), r_arc + r_arc * math.sin(ang)))
    # 250 m straight north
    for y in np.linspace(r_arc, r_arc + 250.0, 26)[1:]:
        pts_xy.append((250.0 + r_arc, float(y)))

    geom_curve = [(lat0 + y / 111_132.9, lon0 + x / (111_320.0 * cos_lat)) for x, y in pts_xy]
    arc_len = 250.0 + (0.5 * math.pi * r_arc) + 250.0

    route_curve = Route(
        origin_id="a",
        destination_id="b",
        region="test",
        provider="synthetic",
        total_distance_m=arc_len,
        estimated_duration_s=arc_len / 31.0,
        segments=[
            RouteSegment(
                length_m=arc_len,
                speed_limit_mps=31.3,  # 70 mph
                highway_type="motorway_link",
                start_lat=geom_curve[0][0],
                start_lon=geom_curve[0][1],
                end_lat=geom_curve[-1][0],
                end_lon=geom_curve[-1][1],
                geometry=geom_curve,
            )
        ],
    )
    geom_straight = [
        (lat0, lon0),
        (lat0, lon0 + arc_len / (111_320.0 * cos_lat)),
    ]
    route_straight = Route(
        origin_id="a",
        destination_id="b",
        region="test",
        provider="synthetic",
        total_distance_m=arc_len,
        estimated_duration_s=arc_len / 31.0,
        segments=[
            RouteSegment(
                length_m=arc_len,
                speed_limit_mps=31.3,
                highway_type="motorway_link",
                start_lat=geom_straight[0][0],
                start_lon=geom_straight[0][1],
                end_lat=geom_straight[-1][0],
                end_lon=geom_straight[-1][1],
                geometry=geom_straight,
            )
        ],
    )

    t0 = datetime(2026, 7, 15, 10, 0)
    c_str = synthesize_drive_cycle(route_straight, "str", t0, style="moderate", traffic="free_flow", dt_out_s=0.2, rng=np.random.default_rng(11))
    c_dry = synthesize_drive_cycle(route_curve, "dry", t0, style="moderate", traffic="free_flow", dt_out_s=0.2, rng=np.random.default_rng(11))
    c_tow = synthesize_drive_cycle(route_curve, "tow", t0, style="moderate", traffic="free_flow", grade_load_factor=2.2, dt_out_s=0.2, rng=np.random.default_rng(11))
    c_snw = synthesize_drive_cycle(route_curve, "snw", t0, style="moderate", traffic="free_flow", weather_condition="snow", dt_out_s=0.2, rng=np.random.default_rng(11))

    assert c_dry.validate() == [] and c_tow.validate() == [] and c_snw.validate() == []
    assert 55.0 <= float(c_dry.metadata["min_curve_radius_m"]) <= 85.0
    assert float(c_dry.metadata["curve_limited_pct"]) > 10.0
    assert float(c_str.metadata["curve_limited_pct"]) == 0.0

    # Measure mid-route speed right through the curve apex (s between 240 m and 360 m)
    def _apex_min_speed(cyc: object) -> float:
        s_m = np.cumsum(cyc.vel_mps * cyc.dt_s)  # type: ignore[attr-defined]
        mask = (s_m >= 230.0) & (s_m <= 370.0)
        return float(np.min(cyc.vel_mps[mask]))  # type: ignore[attr-defined]

    v_str = _apex_min_speed(c_str)
    v_dry = _apex_min_speed(c_dry)
    v_tow = _apex_min_speed(c_tow)
    v_snw = _apex_min_speed(c_snw)
    assert v_snw < v_tow < v_dry < v_str - 5.0


def test_bridge_overpass_and_tunnel_dem_filtering() -> None:
    """Verify short bridges/overpasses (>=25 m) and untagged motorway V-dips/tunnel humps are bridged cleanly."""
    # 1. Tagged 60 m highway overpass with a -12 m river/underpass DEM dip beneath
    lens = np.full(10, 60.0)
    raw_elev = np.array([200.0, 200.2, 200.4, 200.6, 188.5, 201.0, 201.2, 201.4, 201.6, 201.8, 202.0])
    flags = [False, False, False, True, True, False, False, False, False, False]
    sm_e, gr = compute_smoothed_grades(lens, raw_elev, structure_flags=flags, highway_types=["motorway"] * 10)
    assert float(np.max(np.abs(gr))) < 1.5
    assert abs(float(sm_e[4]) - 200.8) < 1.5

    # 2. Untagged motorway bridge V-dip (-14 m dip across 240 m) with structure_flags=None
    lens2 = np.full(12, 80.0)
    raw_dip = np.array([250.0, 250.0, 250.0, 250.0, 238.0, 236.0, 250.0, 250.0, 250.0, 250.0, 250.0, 250.0, 250.0])
    sm_dip, gr_dip = compute_smoothed_grades(lens2, raw_dip, structure_flags=None, highway_types=["motorway"] * 12)
    assert float(np.max(np.abs(gr_dip))) < 1.5
    assert float(np.min(sm_dip)) > 248.0

    # 3. Untagged short tunnel ridge hump (+16 m spike across 240 m)
    raw_hump = np.array([300.0, 300.0, 300.0, 300.0, 314.0, 316.0, 300.0, 300.0, 300.0, 300.0, 300.0, 300.0, 300.0])
    sm_hump, gr_hump = compute_smoothed_grades(lens2, raw_hump, structure_flags=None, highway_types=["motorway"] * 12)
    assert float(np.max(np.abs(gr_hump))) < 1.5
    assert float(np.max(sm_hump)) < 302.0


def test_day_of_week_and_road_class_traffic_calibration() -> None:
    """Verify Fri vs Tue profiles, Sat vs Sun midday retail peaks, and road-class congestion hierarchy."""
    # Tue Apr 7 vs Fri Apr 10 vs Sat Apr 11 vs Sun Apr 12, 2026
    tue_am = time_of_day_weights(datetime(2026, 4, 7, 8, 0))
    fri_am = time_of_day_weights(datetime(2026, 4, 10, 8, 0))
    tue_pm_early = time_of_day_weights(datetime(2026, 4, 7, 16, 15))
    fri_pm_early = time_of_day_weights(datetime(2026, 4, 10, 16, 15))
    sat_mid = time_of_day_weights(datetime(2026, 4, 11, 13, 45))
    sun_mid = time_of_day_weights(datetime(2026, 4, 12, 13, 45))

    assert fri_am[0] < tue_am[0] - 0.10
    assert fri_pm_early[1] > tue_pm_early[1] + 0.15
    assert sat_mid[2] > sun_mid[2] + 0.15
    assert sat_mid[0] == 0.0 and sun_mid[0] == 0.0

    # Road-class hierarchy with zero bottlenecks: primary arterial > secondary collector > residential
    n = 100
    s_grid = np.linspace(0.0, 500.0, n)
    lat = np.linspace(42.33, 42.335, n)
    lon = np.full(n, -83.05)
    dt_sat = datetime(2026, 4, 11, 13, 45)
    c_prim = compute_route_congestion(s_grid, lat, lon, ["primary"] * n, dt_sat, [], rng=np.random.default_rng(5))
    c_sec = compute_route_congestion(s_grid, lat, lon, ["secondary"] * n, dt_sat, [], rng=np.random.default_rng(5))
    c_res = compute_route_congestion(s_grid, lat, lon, ["residential"] * n, dt_sat, [], rng=np.random.default_rng(5))
    assert float(np.mean(c_prim)) > float(np.mean(c_sec)) > float(np.mean(c_res)) + 0.05


def test_regression_osmnx_cache_key_includes_coordinates() -> None:
    """Regression: OSMnxRouteProvider must not return stale routes when an anchor ID moves to new coordinates."""
    G = _build_synthetic_detroit_graph()
    prov = OSMnxRouteProvider(graph=G)
    orig = METRO_DETROIT_NORTH.anchors["royal_oak_home"]
    work_a = GeoPoint(id="shared_work_01", name="Work A", lat=42.58, lon=-83.15, location_type="work")
    work_b = GeoPoint(id="shared_work_01", name="Work B", lat=42.68, lon=-83.23, location_type="work")

    rt_a = prov.route(orig, work_a, METRO_DETROIT_NORTH, rng=None)
    rt_b = prov.route(orig, work_b, METRO_DETROIT_NORTH, rng=None)
    assert rt_b.total_distance_m > rt_a.total_distance_m + 3000.0
    assert abs(rt_b.segments[-1].end_lat - rt_a.segments[-1].end_lat) > 0.05


def test_regression_road_trip_via_waypoints_hotel_refuel_and_prior_soak(tmp_path: Path) -> None:
    """Regression: road trips preserve pass-through vias with auto-stops, refuel ICE at hotels, and pass real prior_soak_min."""
    from drivecycle_gen.models import WaypointStop
    from drivecycle_gen.vehicle import build_vehicle_spec

    # Build a ~620 km (~385 mi) synthetic highway corridor with an off-axis via waypoint in the middle
    G_long = nx.MultiDiGraph()
    pts = [
        (42.33, -83.05),
        (42.30, -83.85),
        (42.28, -84.65),
        (42.26, -85.45),
        (42.22, -86.25),
        (42.10, -87.05),
        (41.88, -87.63),
        (41.80, -88.55),
        (41.75, -89.45),
        (41.70, -90.35),
    ]
    for i, (la, lo) in enumerate(pts):
        G_long.add_node(i, y=la, x=lo)
    for u, v in zip(range(len(pts) - 1), range(1, len(pts))):
        G_long.add_edge(u, v, length=70_000.0, highway="motorway", maxspeed="70 mph", name="I-80")
        G_long.add_edge(v, u, length=70_000.0, highway="motorway", maxspeed="70 mph", name="I-80")
    prov = OSMnxRouteProvider(graph=G_long, cache_dir=tmp_path / "cache")

    orig = GeoPoint(id="start", name="Start", lat=pts[0][0], lon=pts[0][1])
    via_pt = GeoPoint(id="via_mid", name="Via Mid", lat=pts[4][0], lon=pts[4][1])
    dest = GeoPoint(id="end", name="End", lat=pts[-1][0], lon=pts[-1][1])

    # 1. BEV with 200-mi range + pass-through via: auto DCFC stops fire, via_mid is preserved, and SOC never hits 0%
    bev = build_vehicle_spec("midsize_suv", "bev", ev_range_mi=200.0)
    sched_bev = generate_road_trip(
        [orig, WaypointStop(point=via_pt, dwell_min=0.0, mode="pass_through"), dest],
        GREAT_LAKES_CORRIDOR,
        prov,
        start_time=datetime(2026, 1, 15, 7, 30),
        weather="detroit_winter",
        weather_condition="dry",
        vehicle=bev,
        use_overpass=False,
        dt_s=1.0,
        seed=83,
        cache_dir=str(tmp_path / "cache"),
    )
    trips_bev = [e for e in sched_bev.manifest.events if isinstance(e, TripEventRecord)]
    soaks_bev = [e for e in sched_bev.manifest.events if isinstance(e, SoakEventRecord)]
    assert len(soaks_bev) >= 1
    # Verify via_mid was preserved inside one of the sub-legs
    all_vias = [vid for t in trips_bev for vid in (t.ground_truth.get("via_ids") or [])]
    assert "via_mid" in all_vias
    # Verify BEV never ran dead to 0.0% SOC on any leg
    for t in trips_bev:
        cyc = sched_bev.cycles[t.trip_id]
        assert float(np.min(cyc.energy_pct)) > 2.0  # type: ignore[arg-type]
    # Verify Leg 2 after a brief DCFC stop (< 90 min) did NOT trigger cold-start warm-up idle
    if len(trips_bev) >= 2 and soaks_bev[0].duration_s < 5400.0:
        cyc2 = sched_bev.cycles[trips_bev[1].trip_id]
        assert float(cyc2.metadata.get("pre_drive_idle_s", 0.0)) == 0.0

    # 2. ICE on multi-day road trip with low max_daily_drive_hours -> hotel stop refuels tank instead of leaving dry
    ice = build_vehicle_spec("midsize_suv", "ice", fuel_range_mi=320.0)
    sched_ice = generate_road_trip(
        [orig, dest],
        GREAT_LAKES_CORRIDOR,
        prov,
        start_time=datetime(2026, 7, 15, 8, 0),
        weather="detroit_summer",
        weather_condition="dry",
        vehicle=ice,
        max_daily_drive_hours=3.0,
        use_overpass=False,
        dt_s=1.0,
        seed=83,
        cache_dir=str(tmp_path / "cache"),
    )
    hotel_soaks = [e for e in sched_ice.manifest.events if isinstance(e, SoakEventRecord) and e.stop_type == "hotel"]
    assert len(hotel_soaks) >= 1
    assert any(h.refueled for h in hotel_soaks)
    for t in [e for e in sched_ice.manifest.events if isinstance(e, TripEventRecord)]:
        cyc = sched_ice.cycles[t.trip_id]
        assert float(np.min(cyc.energy_pct)) > 5.0  # type: ignore[arg-type]


def test_regression_phev_cs_regen_and_ui_soak_alignment() -> None:
    """Regression: PHEV CS-mode hybrid regen is not subtracted from EV kWh, and UI serialization aligns soaks chronologically."""
    from drivecycle_gen.models import DriveCycle
    from drivecycle_gen.vehicle import build_vehicle_spec, estimate_cycle_energy
    from drivecycle_gen.web import serialize_schedule_for_ui

    # 1. PHEV starting depleted (0%) vs low EV (5%) both recover full mountain-descent regen into HV pack
    phev = build_vehicle_spec("midsize_suv", "phev", ev_range_mi=40.0)
    n = 601
    t = np.linspace(0.0, 600.0, n)
    grade = np.where(t < 240.0, 4.0, -6.5)
    cyc = DriveCycle(
        trip_id="phev_cs",
        time_s=t,
        vel_mps=np.full(n, 26.0),
        accel_mps2=np.zeros(n),
        grade_pct=grade,
        ambient_temp_c=np.full(n, 20.0),
        dt_s=1.0,
        elevation_m=200.0 + np.cumsum(26.0 * (grade / 100.0)),
    )
    res_00 = estimate_cycle_energy(cyc, phev, init_ev_frac=0.0, init_fuel_frac=0.80)
    res_05 = estimate_cycle_energy(cyc, phev, init_ev_frac=0.05, init_fuel_frac=0.80)
    assert res_00["trip_regen_kwh"] > 1.2
    assert res_05["trip_regen_kwh"] > 1.2
    assert abs(res_00["trip_regen_kwh"] - res_05["trip_regen_kwh"]) < 0.05
    assert res_00["end_ev_frac"] > 0.08 and res_05["end_ev_frac"] > 0.08

    # 2. Multi-day schedule with pre-Trip-1 home soak: serialize_schedule_for_ui must align post-Trip-1 soaks chronologically
    G = _build_synthetic_detroit_graph()
    prov = OSMnxRouteProvider(graph=G)
    bev = build_vehicle_spec("midsize_suv", "bev", ev_range_mi=260.0)
    sched = generate_schedule(
        METRO_DETROIT_NORTH, prov, persona="nightly_commuter", days=2, vehicle=bev, dt_s=0.5, seed=83
    )
    ui_payload = serialize_schedule_for_ui(sched, title="Align Test", max_points=200)
    # First event in schedule is the pre-Trip-1 soak; first UI stop must match the soak AFTER Trip 1 (not events[0])
    assert isinstance(sched.manifest.events[0], SoakEventRecord)
    assert len(ui_payload["stops"]) >= 1
    first_stop = ui_payload["stops"][0]
    first_trip = next(e for e in sched.manifest.events if isinstance(e, TripEventRecord))
    assert abs(first_stop["dist_km"] - first_trip.distance_km) < 0.25
    assert first_stop["start_time_s"] >= first_trip.duration_s - 1.0


def test_regression_north_wind_bearing_trailer_kinematics_cli_nasa_and_ev_l2() -> None:
    """Regression: North-crossing wind bearing never flips, trailer_weight_lbs activates kinematics, CLI accepts nasa_power, ev_l2 ignores gas."""
    from drivecycle_gen.cli import _build_parser
    from drivecycle_gen.stations import _matches_kind
    from drivecycle_gen.models import StationRecord
    from drivecycle_gen.vehicle import build_vehicle_spec
    from drivecycle_gen.weather import DiurnalTemperatureModel

    # 1. North-crossing road oscillating 359 deg <-> 1 deg with pure North wind (from 0 deg) must stay strong headwind
    class _NorthWindModel(DiurnalTemperatureModel):
        def wind_at(self, dt: datetime, lat: float | None = None, lon: float | None = None, is_highway: bool = True) -> tuple[float, float]:
            return 10.0, 0.0  # 10 m/s wind blowing FROM due North

    geom_nb = [
        (42.300, -83.1000),
        (42.305, -83.1001),  # ~359 deg
        (42.310, -83.0999),  # ~1 deg
        (42.315, -83.1001),  # ~359 deg
        (42.320, -83.0999),  # ~1 deg
    ]
    rt_nb = Route(
        origin_id="s",
        destination_id="n",
        region="test",
        provider="synthetic",
        total_distance_m=2220.0,
        estimated_duration_s=80.0,
        segments=[
            RouteSegment(
                length_m=2220.0,
                speed_limit_mps=29.0,
                highway_type="motorway",
                start_lat=geom_nb[0][0],
                start_lon=geom_nb[0][1],
                end_lat=geom_nb[-1][0],
                end_lon=geom_nb[-1][1],
                geometry=geom_nb,
            )
        ],
    )
    cyc_nb = synthesize_drive_cycle(
        rt_nb, "nb_wind", datetime(2026, 7, 15, 10, 0), style="moderate", traffic="free_flow",
        temp_model=_NorthWindModel(name="nw", mean_c=20.0, diurnal_half_amp_c=0.0), dt_out_s=0.5, rng=np.random.default_rng(7),
    )
    moving = cyc_nb.vel_mps > 5.0
    assert float(np.min(cyc_nb.headwind_mps[moving])) > 8.5  # type: ignore[index]

    # 2. Passing trailer_weight_lbs alone (grade_load_factor=1.0) still triggers towing uphill speed moderation
    truck = build_vehicle_spec("light_duty_truck", "ice")
    rt_climb = Route(
        origin_id="a", destination_id="b", region="test", provider="synthetic",
        total_distance_m=3000.0, estimated_duration_s=110.0,
        segments=[
            RouteSegment(
                length_m=3000.0, speed_limit_mps=31.3, highway_type="motorway", grade_pct=6.5,
                start_elevation_m=2600.0, end_elevation_m=2795.0,
                start_lat=39.63, start_lon=-106.07, end_lat=39.66, end_lon=-106.05,
            )
        ],
    )
    hot_m = DiurnalTemperatureModel(name="hot", mean_c=36.0, diurnal_half_amp_c=0.0, synoptic_amp_c=0.0)
    c_unl = synthesize_drive_cycle(rt_climb, "unl", datetime(2026, 7, 15, 14, 0), temp_model=hot_m, vehicle=truck, dt_out_s=0.5, rng=np.random.default_rng(9))
    c_tow = synthesize_drive_cycle(rt_climb, "tow", datetime(2026, 7, 15, 14, 0), temp_model=hot_m, vehicle=truck, trailer_weight_lbs=8000.0, dt_out_s=0.5, rng=np.random.default_rng(9))
    assert c_tow.summary_metrics()["mean_speed_kph"] < c_unl.summary_metrics()["mean_speed_kph"] - 15.0

    # 3. CLI accepts --weather nasa_power and --traffic on road-trip
    parser = _build_parser()
    ns = parser.parse_args(["road-trip", "--from", "denver_downtown", "--to", "vail_village", "--weather", "nasa_power", "--traffic", "rush_hour"])
    assert ns.weather == "nasa_power" and ns.traffic == "rush_hour"

    # 4. StationFinder _matches_kind('ev_l2') rejects fuel-only stations and accepts ev_l2 / combo
    gas_only = StationRecord(id="g1", name="Gas", station_type="fuel", lat=42.0, lon=-83.0, power_kw=0.0)
    l2_st = StationRecord(id="e1", name="L2", station_type="ev_l2", lat=42.0, lon=-83.0, power_kw=7.2)
    assert not _matches_kind(gas_only, "ev_l2")
    assert _matches_kind(l2_st, "ev_l2")


def test_cli_road_trip_default_vehicle_plans_stops_and_end_at_rest(tmp_path: Path, monkeypatch) -> None:
    """Verify default road-trip (no vehicle flags) plans DCFC stops on long corridors and trips end at rest."""
    import json
    from drivecycle_gen import cli

    # Build a 1,100 km corridor graph with 21 nodes (20 x 55 km motorway edges)
    G_long = nx.MultiDiGraph()
    n_nodes = 21
    for i in range(n_nodes):
        G_long.add_node(i, y=41.5, x=-83.0 - i * 0.66, highway="")
    for i in range(n_nodes - 1):
        G_long.add_edge(i, i + 1, length=55_000.0, highway="motorway", maxspeed="70 mph", name="I-80")
    prov = OSMnxRouteProvider(graph=G_long, cache_dir=tmp_path / "cache")

    monkeypatch.setattr(cli, "_build_route_provider", lambda **kwargs: prov)
    out_dir = tmp_path / "rt_default_veh"
    rc = cli.main([
        "road-trip",
        "--region", "great_lakes_corridor",
        "--from", "41.5,-83.0",
        "--to", f"41.5,{-83.0 - (n_nodes - 1) * 0.66:.3f}",
        "--no-overpass",
        "--dt", "0.5",
        "--formats", "csv",
        "--out", str(out_dir),
        "--cache-dir", str(tmp_path / "cache"),
    ])
    assert rc == 0
    manifest = json.loads((out_dir / "schedule.json").read_text())
    trips = [e for e in manifest["events"] if e["event_type"] == "trip"]
    soaks = [e for e in manifest["events"] if e["event_type"] == "soak"]
    # Must insert multiple DC fast-charge stops and never strand BEV at 0% SOC
    assert len(trips) >= 3
    assert len(soaks) >= 2
    assert any(s["plugged_in"] for s in soaks)
    for t in trips:
        assert t["cycle_files"]["csv"].endswith(".csv")
        csv_path = out_dir / t["cycle_files"]["csv"]
        assert csv_path.exists()
        lines = csv_path.read_text().strip().splitlines()
        assert lines[0].startswith("time_s,vel_mps,accel_mps2,grade_pct,")
        last_row = dict(zip(lines[0].split(","), lines[-1].split(",")))
        assert float(last_row["vel_mps"]) == 0.0
        assert float(last_row["energy_pct"]) > 5.0
        # The range split is part of the signal contract, in the CSV as well as in NPZ/MAT
        assert float(last_row["ev_range_rem_mi"]) > 0.0 and float(last_row["fuel_range_rem_mi"]) == 0.0
    assert (out_dir / "full_cycle.csv").exists()
    assert manifest["ground_truth"]["stitched_cycle_files"]["csv"] == "full_cycle.csv"


def test_trips_end_strictly_at_rest_across_dt_values() -> None:
    """Every synthesized drive cycle must start and end cleanly at 0.0 m/s across all supported dt values."""
    G = _build_synthetic_detroit_graph()
    prov = OSMnxRouteProvider(graph=G)
    route = prov.route(
        METRO_DETROIT_NORTH.anchors["royal_oak_home"],
        METRO_DETROIT_NORTH.anchors["auburn_hills_office"],
        METRO_DETROIT_NORTH,
    )
    for dt in (0.05, 0.2, 0.5, 1.0, 2.0):
        cyc = synthesize_drive_cycle(
            route,
            trip_id=f"rest_{dt}",
            start_time=datetime(2026, 4, 6, 8, 0),
            style="moderate",
            traffic="moderate",
            dt_out_s=dt,
            rng=np.random.default_rng(83),
        )
        assert cyc.vel_mps[0] == 0.0
        assert cyc.vel_mps[-1] == 0.0, f"Trip did not end at rest for dt={dt}: vel[-1]={cyc.vel_mps[-1]}"
        assert cyc.validate() == [], f"Validation failed at dt={dt}: {cyc.validate()}"


def test_cli_validation_and_stop_parsing_errors(tmp_path: Path, capsys) -> None:
    """Invalid CLI flags, coordinates, formats, stop specs, and route files must fail cleanly without tracebacks."""
    import json
    import pytest
    from drivecycle_gen import cli
    from drivecycle_gen.cli import load_route_file, parse_stop_spec

    bad_cli_invocations = [
        ["trip", "--from", "royal_oak_home", "--to", "auburn_hills_office", "--dt", "0"],
        ["trip", "--from", "royal_oak_home", "--to", "auburn_hills_office", "--dt", "-1"],
        ["trip", "--from", "royal_oak_home", "--to", "auburn_hills_office", "--dt", "5"],
        ["trip", "--from", "royal_oak_home", "--to", "auburn_hills_office", "--seed", "-1"],
        ["trip", "--from", "royal_oak_home", "--to", "royal_oak_home"],
        ["trip", "--from", "royal_oak_home", "--to", "auburn_hills_office", "--datetime", "not-a-date"],
        ["trip", "--region", "nonexistent_region", "--from", "royal_oak_home", "--to", "auburn_hills_office"],
        ["generate", "--region", "metro_detroit_north", "--persona", "nonexistent_persona"],
        ["generate", "--region", "colorado_i70_corridor", "--persona", "nightly_commuter"],
        ["trip", "--from", "royal_oak_home", "--to", "auburn_hills_office", "--load-factor", "0"],
        ["trip", "--from", "royal_oak_home", "--to", "auburn_hills_office", "--load-factor", "-3"],
        ["fleet", "--towing-share", "5"],
        ["generate", "--days", "-2"],
        ["trip", "--from", "royal_oak_home", "--to", "auburn_hills_office", "--ev-range-mi", "0"],
        ["trip", "--from", "91,181", "--to", "42.50,-83.16"],
        ["trip", "--from", "nan,nan", "--to", "42.50,-83.16"],
        ["trip", "--from", "royal_oak_home", "--to", "auburn_hills_office", "--stops", "birmingham_errands:inf:charge"],
        ["trip", "--from", "royal_oak_home", "--to", "auburn_hills_office", "--formats", "bogus"],
        ["trip", "--from", "royal_oak_home", "--to", "auburn_hills_office", "--formats", ""],
    ]
    for argv in bad_cli_invocations:
        rc = cli.main(argv)
        captured = capsys.readouterr()
        assert rc == 2, f"Expected exit code 2 for {argv}, got {rc}"
        assert "error:" in captured.err.lower(), f"Expected clean error message for {argv}, got stderr={captured.err!r}"
        assert "Traceback" not in captured.err

    # Stop parsing strictness
    with pytest.raises(ValueError):
        parse_stop_spec("birmingham_errands:0m:hotel", METRO_DETROIT_NORTH)
    with pytest.raises(ValueError):
        parse_stop_spec("birmingham_errands:-5m:charge", METRO_DETROIT_NORTH)
    with pytest.raises(ValueError):
        parse_stop_spec("birmingham_errands:inf:charge", METRO_DETROIT_NORTH)
    with pytest.raises(ValueError):
        parse_stop_spec("birmingham_errands:10m:via", METRO_DETROIT_NORTH)
    # Valid pass-through forms remain accepted
    ok_via = parse_stop_spec("birmingham_errands:0m", METRO_DETROIT_NORTH)
    assert ok_via.mode == "pass_through" and ok_via.dwell_min == 0.0
    ok_via2 = parse_stop_spec("birmingham_errands:0m:via", METRO_DETROIT_NORTH)
    assert ok_via2.mode == "pass_through" and ok_via2.dwell_min == 0.0

    # Route file strictness: unknown mode, negative dwell, and 0m+hotel must raise ValueError
    rf_bad_mode = tmp_path / "bad_mode.json"
    rf_bad_mode.write_text(json.dumps({
        "region": "metro_detroit_north",
        "origin": "royal_oak_home",
        "destination": "auburn_hills_office",
        "stops": [{"location": "birmingham_errands", "dwell_min": 10, "mode": "teleport"}],
    }))
    with pytest.raises(ValueError):
        load_route_file(rf_bad_mode, "metro_detroit_north")

    rf_bad_zero = tmp_path / "bad_zero.json"
    rf_bad_zero.write_text(json.dumps({
        "region": "metro_detroit_north",
        "origin": "royal_oak_home",
        "destination": "auburn_hills_office",
        "stops": [{"location": "birmingham_errands", "dwell_min": 0, "mode": "hotel"}],
    }))
    with pytest.raises(ValueError):
        load_route_file(rf_bad_zero, "metro_detroit_north")


def test_weather_historical_fallback_provenance_and_fleet_inspect_map_view(tmp_path: Path, monkeypatch, capsys) -> None:
    """Verify failed historical weather reports climatology fallback in manifests and inspect/map-view work on fleets."""
    import json
    import requests
    from drivecycle_gen import cli, map_view
    from drivecycle_gen.weather import _NASA_MEM_CACHE

    _NASA_MEM_CACHE.clear()

    def _fail_get(*args, **kwargs):
        raise requests.ConnectionError("offline test")

    monkeypatch.setattr(requests, "get", _fail_get)

    G = _build_synthetic_detroit_graph()
    prov = OSMnxRouteProvider(graph=G, cache_dir=tmp_path / "cache")
    monkeypatch.setattr(cli, "_build_route_provider", lambda **kwargs: prov)
    monkeypatch.setattr(map_view, "OSMnxRouteProvider", lambda **kwargs: prov)

    # 1. Single trip with --weather historical offline -> manifest weather reflects climatology fallback
    trip_out = tmp_path / "trip_hist_offline"
    rc = cli.main([
        "trip",
        "--region", "metro_detroit_north",
        "--from", "royal_oak_home",
        "--to", "auburn_hills_office",
        "--weather", "historical",
        "--dt", "0.5",
        "--formats", "csv",
        "--out", str(trip_out),
        "--cache-dir", str(tmp_path / "cache"),
    ])
    assert rc == 0
    trip_manifest = json.loads((trip_out / "schedule.json").read_text())
    assert trip_manifest["ground_truth"]["weather"] == "climatology"
    assert trip_manifest["ground_truth"]["weather_requested"] == "historical"
    assert trip_manifest["ground_truth"]["weather_fallback_used"] is True

    # 2. Fleet with --weather historical offline + inspect & map-view on fleet output directory
    fleet_out = tmp_path / "fleet_out"
    rc = cli.main([
        "fleet",
        "--region", "metro_detroit_north",
        "--drivers", "2",
        "--days", "1",
        "--weather", "historical",
        "--dt", "0.5",
        "--formats", "csv",
        "--out", str(fleet_out),
        "--cache-dir", str(tmp_path / "cache"),
    ])
    assert rc == 0
    fm = json.loads((fleet_out / "fleet_manifest.json").read_text())
    assert fm["weather"] == "climatology"
    assert fm["weather_requested"] == "historical"
    assert fm["weather_fallback_used"] is True

    # inspect accepts fleet directory directly as well as fleet_manifest.json
    capsys.readouterr()
    assert cli.main(["inspect", str(fleet_out)]) == 0
    out_dir_text = capsys.readouterr().out
    assert "Fleet Region: metro_detroit_north" in out_dir_text
    assert "driver_001" in out_dir_text and "driver_002" in out_dir_text

    assert cli.main(["inspect", str(fleet_out / "fleet_manifest.json")]) == 0
    assert "Fleet Region: metro_detroit_north" in capsys.readouterr().out

    # map-view renders fleet output directory cleanly
    assert cli.main(["map-view", str(fleet_out), "--cache-dir", str(tmp_path / "cache")]) == 0
    html_path = fleet_out / "map_view.html"
    assert html_path.exists()
    html_text = html_path.read_text()
    assert "driver_001:" in html_text and "driver_002:" in html_text


def test_physics_surge_safety_eta_congestion_and_custom_traffic() -> None:
    """Verify aggressive IDM surge never drives into lead vehicle, ETA-aware congestion works, and custom TrafficProfiles apply."""
    from drivecycle_gen.kinematics import TRAFFIC_PROFILES
    from drivecycle_gen.models import BottleneckZone, TrafficProfile
    from drivecycle_gen.traffic import VirtualLeadVehicle, idm_follow_accel, time_of_day_weights

    # 1. Aggressive surge with tight true gap (4.1 m behind 3 m/s lead) must brake, never accelerate into lead
    aggr = get_driving_style("aggressive")
    a_close = idm_follow_accel(
        v=5.5,
        v_target=25.0,
        gap_m=4.1,
        v_lead=3.0,
        style=aggr,
        v_stream_smooth=3.5,
        aggressive_surge_mps=4.0,
    )
    assert a_close < -0.5

    # Lead vehicle advances kinematically without clamping forward to hide ego overlap
    lead = VirtualLeadVehicle(active=True, s=100.0, v=3.0, stream_mean_v=3.0)
    _, gap_after, _, _ = lead.step(
        dt=0.2, ego_s=95.0, ego_v=5.0, local_cong=0.75, v_limit_mps=25.0,
        ego_style=aggr, rng=np.random.default_rng(1), is_highway=True,
    )
    assert lead.s < 101.0  # Pure lead kinematics (~100.6 m), not pushed forward
    assert gap_after < 1.15  # Strictly below old 1.2 m artificial clamp

    # 2. ETA-aware congestion on 250 km corridor with morning bottleneck at km 220
    n_segs = 25
    segs = [
        RouteSegment(
            length_m=10_000.0,
            speed_limit_mps=31.3,
            highway_type="motorway",
            start_lat=42.0,
            start_lon=-83.0 - i * 0.12,
            end_lat=42.0,
            end_lon=-83.0 - (i + 1) * 0.12,
        )
        for i in range(n_segs)
    ]
    corridor = Route(
        origin_id="o",
        destination_id="d",
        region="test_eta",
        provider="synthetic",
        total_distance_m=250_000.0,
        estimated_duration_s=8000.0,
        segments=segs,
    )
    bn_km220 = [
        BottleneckZone(
            id="am_bn_km220",
            name="Morning Bottleneck at km 220",
            lat=42.0,
            lon=-83.0 - 22.0 * 0.12,
            radius_m=8000.0,
            am_severity=0.92,
            pm_severity=0.20,
            midday_severity=0.10,
            am_peak_bearing_deg=270.0,
            road_classes=["motorway"],
        )
    ]
    # Depart 05:30 -> arrives at km 220 around ~07:20 (near AM peak)
    c_early = synthesize_drive_cycle(
        corridor, "early", datetime(2026, 4, 7, 5, 30), style="moderate",
        bottlenecks=bn_km220, dt_out_s=1.0, rng=np.random.default_rng(11),
    )
    # Depart 08:00 -> arrives at km 220 around ~10:15 (off-peak)
    c_late = synthesize_drive_cycle(
        corridor, "late", datetime(2026, 4, 7, 8, 0), style="moderate",
        bottlenecks=bn_km220, dt_out_s=1.0, rng=np.random.default_rng(11),
    )
    # Near km 220 (final ~15% of route), 05:30 departure must see slower speeds / heavier congestion than 08:00 departure
    tail_early = c_early.vel_mps[int(len(c_early.vel_mps) * 0.80) : int(len(c_early.vel_mps) * 0.94)]
    tail_late = c_late.vel_mps[int(len(c_late.vel_mps) * 0.80) : int(len(c_late.vel_mps) * 0.94)]
    assert float(np.mean(tail_early)) < float(np.mean(tail_late)) - 2.0

    # 3. Custom-named TrafficProfile applies full weights + signal_stop_prob_mult / wave_prob / min_speed
    rush = TRAFFIC_PROFILES["rush_hour"]
    gridlock = TrafficProfile(
        name="gridlock",
        arterial_speed_factor=rush.arterial_speed_factor,
        highway_speed_factor=rush.highway_speed_factor,
        signal_stop_prob_mult=rush.signal_stop_prob_mult,
        congestion_wave_prob=rush.congestion_wave_prob,
        congestion_min_speed_mps=rush.congestion_min_speed_mps,
    )
    w_rush = time_of_day_weights(datetime(2026, 4, 7, 8, 0), traffic=rush)
    w_grid = time_of_day_weights(datetime(2026, 4, 7, 8, 0), traffic=gridlock)
    assert w_grid[0] > 0.85 and abs(w_grid[0] - w_rush[0]) < 0.15

    # Changing signal_stop_prob_mult affects signal stops on an arterial corridor
    urban_segs = [
        RouteSegment(
            length_m=300.0, speed_limit_mps=15.0, highway_type="primary", has_signal=True,
            start_lat=42.5 + i * 0.0027, start_lon=-83.16, end_lat=42.5 + (i + 1) * 0.0027, end_lon=-83.16,
        )
        for i in range(12)
    ]
    urban_rt = Route(
        origin_id="u0", destination_id="u1", region="test", provider="synthetic",
        total_distance_m=3600.0, estimated_duration_s=300.0, segments=urban_segs,
    )
    tp_low = TrafficProfile(name="low_sig", arterial_speed_factor=0.95, highway_speed_factor=0.98, signal_stop_prob_mult=0.0, congestion_wave_prob=0.0, congestion_min_speed_mps=10.0)
    tp_hi = TrafficProfile(name="hi_sig", arterial_speed_factor=0.95, highway_speed_factor=0.98, signal_stop_prob_mult=2.5, congestion_wave_prob=0.0, congestion_min_speed_mps=10.0)
    c_low_sig = synthesize_drive_cycle(urban_rt, "ls", datetime(2026, 4, 7, 11, 0), traffic=tp_low, dt_out_s=0.5, rng=np.random.default_rng(4))
    c_hi_sig = synthesize_drive_cycle(urban_rt, "hs", datetime(2026, 4, 7, 11, 0), traffic=tp_hi, dt_out_s=0.5, rng=np.random.default_rng(4))
    assert c_hi_sig.metadata["signal_stops"] > c_low_sig.metadata["signal_stops"]


def test_physics_towing_flat_accel_ice_stops_corners_and_low_limits() -> None:
    """Verify flat-road towing acceleration, ice stop grip/completion, snow corner caps, low speed limits, and 20 Hz smoothness."""
    from drivecycle_gen.models import BottleneckZone
    from drivecycle_gen.vehicle import build_vehicle_spec, estimate_cycle_energy

    # 1. Flat-road 0-60 mph towing slowdown & realistic peak wheel power (< 360 kW vs previous 601 kW)
    truck = build_vehicle_spec("light_duty_truck", "ice")
    flat_rt = Route(
        origin_id="f0", destination_id="f1", region="test", provider="synthetic",
        total_distance_m=3500.0, estimated_duration_s=120.0,
        segments=[
            RouteSegment(
                length_m=3500.0, speed_limit_mps=31.3, highway_type="motorway", grade_pct=0.0,
                start_lat=42.5, start_lon=-83.1, end_lat=42.53, end_lon=-83.1,
            )
        ],
    )
    c_unladen = synthesize_drive_cycle(flat_rt, "u", datetime(2026, 7, 10, 12, 0), style="moderate", traffic="free_flow", vehicle=truck, dt_out_s=0.05, rng=np.random.default_rng(5))
    c_towing = synthesize_drive_cycle(flat_rt, "t", datetime(2026, 7, 10, 12, 0), style="moderate", traffic="free_flow", vehicle=truck, trailer_weight_lbs=12000.0, dt_out_s=0.05, rng=np.random.default_rng(5))
    t60_unladen = float(c_unladen.time_s[np.argmax(c_unladen.vel_mps >= 26.82)])
    t60_towing = float(c_towing.time_s[np.argmax(c_towing.vel_mps >= 26.82)])
    assert t60_towing > t60_unladen + 5.0
    assert float(np.max(c_towing.wheel_power_kw)) < 380.0  # type: ignore[arg-type]
    assert float(np.min(c_towing.wheel_power_kw)) > -320.0  # type: ignore[arg-type]

    # 2. trailer_weight_lbs=0.0 with grade_load_factor=2.0 matches trailer_weight_lbs=None
    r_none = estimate_cycle_energy(c_unladen, truck, grade_load_factor=2.0, trailer_weight_lbs=None)
    r_zero = estimate_cycle_energy(c_unladen, truck, grade_load_factor=2.0, trailer_weight_lbs=0.0)
    assert abs(float(np.mean(r_none["wheel_power_kw"])) - float(np.mean(r_zero["wheel_power_kw"]))) < 1e-6

    # 3. 8 km route on ice with wide bottleneck completes fully (no silent truncation) and respects ice friction
    ice_segs = [
        RouteSegment(
            length_m=1000.0, speed_limit_mps=20.0, highway_type="primary", has_signal=(i % 2 == 1),
            start_lat=42.5 + i * 0.009, start_lon=-83.16, end_lat=42.5 + (i + 1) * 0.009, end_lon=-83.16,
        )
        for i in range(8)
    ]
    ice_rt = Route(
        origin_id="i0", destination_id="i1", region="test", provider="synthetic",
        total_distance_m=8000.0, estimated_duration_s=900.0, segments=ice_segs,
    )
    wide_bn = [
        BottleneckZone(
            id="ice_jam_bn",
            name="Ice Jam", lat=42.536, lon=-83.16, radius_m=4000.0,
            am_severity=0.95, pm_severity=0.95, midday_severity=0.90, road_classes=["primary"],
        )
    ]
    c_ice = synthesize_drive_cycle(
        ice_rt, "ice_jam", datetime(2026, 1, 15, 8, 0), style="moderate",
        weather_condition="ice", bottlenecks=wide_bn, dt_out_s=0.2, rng=np.random.default_rng(13),
    )
    assert c_ice.metadata["truncated"] is False
    assert c_ice.validate() == []
    assert abs(c_ice.distance_m - 8000.0) < 120.0
    # Ice mu=0.18 -> mu*g = 1.766 m/s^2; decel must not violate tire friction
    assert float(np.min(c_ice.accel_mps2)) >= -1.85
    # Exact grid time_s (zero cumulative floating-point drift)
    expected_t = np.arange(len(c_ice.time_s), dtype=float) * c_ice.dt_s
    assert float(np.max(np.abs(c_ice.time_s - expected_t))) < 1e-12

    # 4. Tight 90-deg corner on snow with aggressive driver stays within lateral friction budget
    snow_turn_rt = Route(
        origin_id="s0", destination_id="s1", region="test", provider="synthetic",
        total_distance_m=800.0, estimated_duration_s=60.0,
        segments=[
            RouteSegment(length_m=400.0, speed_limit_mps=20.0, highway_type="secondary", turn_angle_deg=90.0, signed_turn_deg=90.0, start_lat=42.5, start_lon=-83.16, end_lat=42.5036, end_lon=-83.16),
            RouteSegment(length_m=400.0, speed_limit_mps=20.0, highway_type="secondary", start_lat=42.5036, start_lon=-83.16, end_lat=42.5036, end_lon=-83.155),
        ],
    )
    c_snow_turn = synthesize_drive_cycle(
        snow_turn_rt, "snow_turn", datetime(2026, 1, 15, 11, 0), style="aggressive",
        traffic="free_flow", weather_condition="snow", dt_out_s=0.05, rng=np.random.default_rng(3),
    )
    # Speed at the 400 m apex must dip below snow lateral-friction speed (~5.2 m/s for 90 deg turn)
    s_cum = np.cumsum(c_snow_turn.vel_mps * c_snow_turn.dt_s)
    apex_mask = (s_cum >= 385.0) & (s_cum <= 415.0)
    assert float(np.min(c_snow_turn.vel_mps[apex_mask])) < 5.6

    # 5. Low speed limit (3 mph = 1.34 m/s) is respected instead of floored up to 4.0 m/s
    slow_rt = Route(
        origin_id="sl0", destination_id="sl1", region="test", provider="synthetic",
        total_distance_m=300.0, estimated_duration_s=240.0,
        segments=[RouteSegment(length_m=300.0, speed_limit_mps=1.34, highway_type="service", start_lat=42.5, start_lon=-83.16, end_lat=42.5027, end_lon=-83.16)],
    )
    c_slow = synthesize_drive_cycle(slow_rt, "slow", datetime(2026, 7, 10, 12, 0), style="moderate", traffic="free_flow", dt_out_s=0.2, rng=np.random.default_rng(2))
    assert float(np.max(c_slow.vel_mps)) < 2.2


def test_physics_vehicle_energy_regen_idle_pack_temp_and_stop_on_empty() -> None:
    """Verify rotational inertia, ICE smooth creep, hybrid 60s window at fine dt, VehicleSpec defaults, pack temp, PHEV metrics, and stop-on-empty."""
    import math
    import pytest
    from drivecycle_gen.models import DriveCycle, VehicleSpec
    from drivecycle_gen.vehicle import build_vehicle_spec, estimate_cycle_energy, soak_battery_pack_temp_c

    # 1. Bare VehicleSpec() defaults have non-zero usable_ev_kwh matching 280 mi range
    v_bare = VehicleSpec()
    assert v_bare.ev_range_mi == 280.0 and v_bare.usable_ev_kwh > 75.0

    # 2. build_vehicle_spec(sample_spread=True) without rng raises ValueError
    with pytest.raises(ValueError):
        build_vehicle_spec("midsize_suv", "bev", sample_spread=True, rng=None)

    # 3. 1.04 rotational inertia applies to accel only, not steady-speed climb gravity
    v_truck = build_vehicle_spec("light_duty_truck", "bev")
    t_s = np.linspace(0.0, 20.0, 21)
    c_climb = DriveCycle(
        trip_id="steady_climb", time_s=t_s, vel_mps=np.full(21, 20.0), accel_mps2=np.zeros(21),
        grade_pct=np.full(21, 6.0), ambient_temp_c=np.full(21, 20.0), dt_s=1.0, elevation_m=np.full(21, 200.0),
    )
    c_flat = DriveCycle(
        trip_id="steady_flat", time_s=t_s, vel_mps=np.full(21, 20.0), accel_mps2=np.zeros(21),
        grade_pct=np.zeros(21), ambient_temp_c=np.full(21, 20.0), dt_s=1.0, elevation_m=np.full(21, 200.0),
    )
    p_climb = float(np.mean(estimate_cycle_energy(c_climb, v_truck)["wheel_power_kw"]))
    p_flat = float(np.mean(estimate_cycle_energy(c_flat, v_truck)["wheel_power_kw"]))
    expected_grav_kw = (v_truck.etw_lbs * 0.45359237) * 9.81 * math.sin(math.atan(0.06)) * 20.0 / 1000.0
    assert abs((p_climb - p_flat) - expected_grav_kw) < 0.05

    # 4. ICE fuel burn transitions smoothly across 0.29 vs 0.31 m/s (no 78% cliff)
    v_ice = build_vehicle_spec("midsize_suv", "ice")
    c_29 = DriveCycle(trip_id="c29", time_s=np.linspace(0, 60, 61), vel_mps=np.full(61, 0.29), accel_mps2=np.zeros(61), grade_pct=np.zeros(61), ambient_temp_c=np.full(61, 20.0), dt_s=1.0)
    c_31 = DriveCycle(trip_id="c31", time_s=np.linspace(0, 60, 61), vel_mps=np.full(61, 0.31), accel_mps2=np.zeros(61), grade_pct=np.zeros(61), ambient_temp_c=np.full(61, 20.0), dt_s=1.0)
    f_29 = estimate_cycle_energy(c_29, v_ice)["trip_fuel_gal"]
    f_31 = estimate_cycle_energy(c_31, v_ice)["trip_fuel_gal"]
    assert abs(f_29 - f_31) / max(f_29, 1e-6) < 0.05

    # 5. Hybrid rolling 60 s regen cap holds identically at dt=0.01 s and dt=0.05 s (saturated 45 kW regen for 55 s)
    v_hyb = build_vehicle_spec("large_suv", "hybrid", regen_efficiency=0.68)
    for dt_t in (0.05, 0.01):
        n_h = int(round(55.0 / dt_t)) + 1
        c_h = DriveCycle(
            trip_id=f"hyb_{dt_t}", time_s=np.arange(n_h, dtype=float) * dt_t,
            vel_mps=np.full(n_h, 29.0), accel_mps2=np.zeros(n_h),
            grade_pct=np.full(n_h, -12.0), ambient_temp_c=np.full(n_h, 20.0),
            dt_s=dt_t, elevation_m=np.full(n_h, 1500.0),
        )
        res_h = estimate_cycle_energy(c_h, v_hyb)
        assert res_h["trip_regen_kwh"] <= 0.505 and res_h["trip_regen_capped_s"] > 5.0

    # 6. Pack temp edge cases: 0-min plugged soak stays at -10 C; unplugged 47 C hot soak does not step to 42 C
    assert soak_battery_pack_temp_c(-10.0, -10.0, soak_min=0.0, vehicle_type="bev", plugged_in=True, charger_kw=7.2) == -10.0
    c_hot = DriveCycle(trip_id="hot", time_s=np.linspace(0, 10, 11), vel_mps=np.full(11, 15.0), accel_mps2=np.zeros(11), grade_pct=np.zeros(11), ambient_temp_c=np.full(11, 47.0), dt_s=1.0)
    res_hot = estimate_cycle_energy(c_hot, v_bare, init_pack_temp_c=47.0)
    assert abs(float(res_hot["battery_temp_c"][1]) - float(res_hot["battery_temp_c"][0])) < 1.0

    # 7. PHEV energy_pct is range-weighted (0% EV + 100% fuel -> ~91%, not 50%)
    v_phev = build_vehicle_spec("midsize_suv", "phev", ev_range_mi=40.0, fuel_range_mi=400.0)
    res_phev_cs = estimate_cycle_energy(c_flat, v_phev, init_ev_frac=0.0, init_fuel_frac=1.0)
    assert float(res_phev_cs["energy_pct"][0]) > 88.0

    # 8. Depleted 30-mi BEV on 70-mi route stops cleanly at empty with capped energy & metadata flags
    v_tiny = build_vehicle_spec("midsize_suv", "bev", ev_range_mi=30.0)
    rt_70mi = Route(
        origin_id="e0", destination_id="e1", region="test", provider="synthetic",
        total_distance_m=112_654.0, estimated_duration_s=3600.0,
        segments=[RouteSegment(length_m=112_654.0, speed_limit_mps=31.3, highway_type="motorway", start_lat=42.5, start_lon=-83.0, end_lat=42.5, end_lon=-84.35)],
    )
    c_dep = synthesize_drive_cycle(
        rt_70mi, "dep_bev", datetime(2026, 7, 10, 12, 0), style="moderate", traffic="free_flow",
        vehicle=v_tiny, dt_out_s=0.5, rng=np.random.default_rng(7),
    )
    assert c_dep.validate() == []
    assert c_dep.vel_mps[-1] == 0.0
    assert c_dep.metadata["energy_depleted"] is True
    assert c_dep.metadata["stopped_on_empty"] is True
    assert c_dep.metadata["depleted_distance_mi"] > 20.0
    assert c_dep.metadata["energy_shortfall_kwh"] > 5.0
    assert c_dep.metadata["trip_ev_kwh"] <= v_tiny.usable_ev_kwh + 0.05
    assert c_dep.distance_m < 80_000.0


def test_physics_weather_continuity_global_climatology_prefetch_and_validate(tmp_path: Path, monkeypatch) -> None:
    """Verify New Year continuity, global climatology, parallel NASA prefetch, midnight interp, and hardened DriveCycle.validate."""
    import time
    from datetime import timedelta
    import pytest
    import requests
    from drivecycle_gen.models import DriveCycle
    from drivecycle_gen.weather import (
        CorridorWeatherModel,
        NasaPowerWeatherProvider,
        OpenMeteoTemperatureProvider,
        _NASA_MEM_CACHE,
        get_temperature_model,
        resolve_weather_condition,
    )

    # 1. Zero New Year's midnight discontinuity in climatology, seasonal preset, and wind
    dt_pre = datetime(2026, 12, 31, 23, 59, 59)
    dt_post = datetime(2027, 1, 1, 0, 0, 0)
    for model in (get_temperature_model("climatology", seed=5), get_temperature_model("denver_winter", seed=5)):
        assert abs(model.temperature_at(dt_post) - model.temperature_at(dt_pre)) < 0.05
        w0, wd0 = model.wind_at(dt_pre)
        w1, wd1 = model.wind_at(dt_post)
        assert abs(w1 - w0) < 0.05 and abs(wd1 - wd0) < 0.5

    # 2. Global climatology sanity (Southern Hemisphere & Pacific Coast)
    jan_noon = datetime(2026, 1, 15, 13, 0)
    t_sydney = get_temperature_model("climatology", lat=-33.87, lon=151.21, reference_elevation_m=20.0, seed=1).temperature_at(jan_noon, elevation_m=20.0, lat=-33.87, lon=151.21)
    t_ushuaia = get_temperature_model("climatology", lat=-54.80, lon=-68.30, reference_elevation_m=20.0, seed=1).temperature_at(jan_noon, elevation_m=20.0, lat=-54.80, lon=-68.30)
    t_seattle = get_temperature_model("climatology", lat=47.60, lon=-122.33, reference_elevation_m=50.0, seed=1).temperature_at(jan_noon, elevation_m=50.0, lat=47.60, lon=-122.33)
    t_la = get_temperature_model("climatology", lat=34.05, lon=-118.24, reference_elevation_m=90.0, seed=1).temperature_at(jan_noon, elevation_m=90.0, lat=34.05, lon=-118.24)
    assert 16.0 <= t_sydney <= 35.0
    assert 2.0 <= t_ushuaia <= 23.0
    assert 0.0 <= t_seattle <= 14.0
    assert 8.0 <= t_la <= 24.0

    # 3. resolve_weather_condition("auto") consumes identical RNG count whether condition_at hits or misses
    class _HitModel(ClimatologyTemperatureModel):
        def condition_at(self, dt, elevation_m=None, lat=None, lon=None):
            return "dry"

    r1 = np.random.default_rng(99)
    r2 = np.random.default_rng(99)
    resolve_weather_condition("auto", ambient_temp_c=15.0, dt=jan_noon, rng=r1, temp_model=_HitModel())
    resolve_weather_condition("auto", ambient_temp_c=15.0, dt=jan_noon, rng=r2, temp_model=ClimatologyTemperatureModel())
    assert float(r1.random()) == float(r2.random())

    # 4. Parallel CorridorWeatherModel prefetch (not serialized by _NASA_LOCK) + cross-year + 45-day + 23:30 interpolation
    _NASA_MEM_CACHE.clear()
    fetched_windows: list[tuple[str, str]] = []

    class _SlowNasaResp:
        def __init__(self, s_str: str, e_str: str) -> None:
            self.s_str = s_str
            self.e_str = e_str

        def raise_for_status(self):
            return None

        def json(self):
            cur = datetime.strptime(self.s_str, "%Y%m%d").date()
            end = datetime.strptime(self.e_str, "%Y%m%d").date()
            t2m: dict[str, float] = {}
            while cur <= end:
                for h in range(24):
                    # Distinct midnight ramp: hour 23 = 10 C, next day hour 0 = 20 C
                    t2m[f"{cur.strftime('%Y%m%d')}{h:02d}"] = 20.0 if h == 0 else (10.0 if h == 23 else 15.0)
                cur += timedelta(days=1)
            return {
                "geometry": {"coordinates": [-83.0, 42.5, 200.0]},
                "properties": {"parameter": {"T2M": t2m, "PRECTOTCORR": {}, "ALLSKY_SFC_SW_DWN": {}, "WS10M": {}, "WD10M": {}}},
            }

    def _fake_nasa_get(url, params=None, timeout=None):
        time.sleep(0.18)
        fetched_windows.append((params["start"], params["end"]))
        return _SlowNasaResp(params["start"], params["end"])

    monkeypatch.setattr(requests, "get", _fake_nasa_get)
    stations = [
        (40.0 + i, -83.0 - i * 3.0, NasaPowerWeatherProvider(lat=40.0 + i, lon=-83.0 - i * 3.0, cache_dir=tmp_path / "nc"))
        for i in range(4)
    ]
    corridor_w = CorridorWeatherModel(stations=stations)
    t0_wall = time.perf_counter()
    corridor_w.prefetch_window(datetime(2023, 12, 29, 0, 0), datetime(2024, 1, 4, 0, 0))
    elapsed_wall = time.perf_counter() - t0_wall
    assert elapsed_wall < 0.55  # 4 x 0.18 s must run in parallel, not 0.72+ s serial
    # Cross-year 2023-12-29 -> 2024-01-04 must fetch exact contiguous window through 2024-01-05
    assert ("20231229", "20240105") in fetched_windows
    # 23:30 interpolates smoothly halfway between 10 C (23:00) and 20 C (next-day 00:00) -> ~15 C
    st0 = stations[0][2]
    assert abs(st0.temperature_at(datetime(2024, 1, 4, 23, 30), elevation_m=200.0) - 15.0) < 0.2
    # 45-day window loads all 45+ days (not truncated at 31)
    st0.prefetch_window(datetime(2024, 3, 1, 0, 0), datetime(2024, 4, 15, 0, 0))
    assert "20240415" in st0._fetched_days

    # Open-Meteo reads JSON "elevation" and interpolates 23:30 into next-day 00:00
    class _FakeOMResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"elevation": 3200.0, "hourly": {"temperature_2m": [20.0] + [15.0] * 22 + [10.0]}}

    monkeypatch.setattr(requests, "get", lambda *a, **kw: _FakeOMResp())
    om = OpenMeteoTemperatureProvider(lat=39.68, lon=-105.92, cache_dir=tmp_path / "omc", reference_elevation_m=1609.0)
    # Query at 3200 m (same as grid elevation) -> zero false lapse from 1609 m reference, and 23:30 == 15.0 C
    assert abs(om.temperature_at(datetime(2024, 6, 10, 23, 30), elevation_m=3200.0) - 15.0) < 0.2

    # 5. Hardened DriveCycle.validate() and DriveCycle.resample()
    bad_len = DriveCycle(
        trip_id="bad_len",
        time_s=np.array([0.0, 1.0, 2.0, 3.0]),
        vel_mps=np.array([0.0, 1.0, 2.0, 1.0]),
        accel_mps2=np.array([1.0, 1.0, -1.0]),  # 1 sample short
        grade_pct=np.zeros(4),
        ambient_temp_c=np.full(4, 20.0),
        dt_s=1.0,
        lat=np.array([42.0, 42.1, 42.2]),  # wrong length optional
        elevation_m=np.array([200.0, np.nan, 200.0, 200.0]),  # NaN optional
    )
    errs = bad_len.validate()
    assert any("accel_mps2 length" in e for e in errs)
    assert any("lat length" in e for e in errs)
    assert any("elevation_m contains NaN" in e for e in errs)

    bad_dt = DriveCycle(
        trip_id="bad_dt",
        time_s=np.array([0.0, 0.5, 2.0, 3.0]),  # non-uniform
        vel_mps=np.zeros(4),
        accel_mps2=np.zeros(4),
        grade_pct=np.zeros(4),
        ambient_temp_c=np.full(4, 20.0),
        dt_s=1.0,
    )
    assert any("non-uniform" in e for e in bad_dt.validate())
    for invalid_dt in (0.0, -0.5, float("nan")):
        with pytest.raises(ValueError):
            bad_dt.resample(invalid_dt)



def test_regression_fleet_survives_failed_preroute(tmp_path: Path) -> None:
    """One transient routing failure during fleet pre-routing must not abort the fleet (no UnboundLocalError)."""
    provider = OSMnxRouteProvider(graph=_build_synthetic_detroit_graph(), cache_dir=tmp_path / "cache")
    real_route = provider.route
    calls = {"n": 0}

    def _flaky_route(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ConnectionError("transient routing outage")
        return real_route(*args, **kwargs)

    provider.route = _flaky_route  # type: ignore[method-assign]
    fleet = generate_fleet(
        METRO_DETROIT_NORTH,
        provider,
        n_drivers=2,
        days=1,
        personas=["nightly_commuter"],
        dt_s=0.5,
        seed=5,
        workers=1,
        cache_dir=str(tmp_path / "cache"),
    )
    assert calls["n"] > 1
    assert len(fleet.schedules) == 2
    assert fleet.fleet_manifest["summary"]["total_trips"] >= 2


def test_regression_cli_help_renders_for_every_subcommand(capsys) -> None:
    """Help text must format without errors (argparse %-interpolates help strings)."""
    import pytest
    from drivecycle_gen import cli

    for argv in (["--help"], *[[cmd, "--help"] for cmd in ("trip", "road-trip", "fleet", "generate", "inspect", "map-view", "ui")]):
        with pytest.raises(SystemExit) as exc:
            cli.main(argv)
        assert exc.value.code == 0, argv
        assert "usage:" in capsys.readouterr().out


def test_regression_stop_on_empty_is_smooth_flagged_and_ends_road_trip(tmp_path: Path, monkeypatch, capsys) -> None:
    """Running dry mid-acceleration must not trip the jerk check; road trips end at the stranded leg with a warning."""
    import json
    from drivecycle_gen import cli
    from drivecycle_gen.vehicle import build_vehicle_spec

    # 1. Depletion while pulling away hard (nearly empty pack at departure) still validates at every output rate
    rt = Route(
        origin_id="a", destination_id="b", region="test", provider="synthetic",
        total_distance_m=30_000.0, estimated_duration_s=1200.0,
        segments=[RouteSegment(length_m=30_000.0, speed_limit_mps=31.3, highway_type="motorway", start_lat=42.5, start_lon=-83.0, end_lat=42.5, end_lon=-83.36)],
    )
    veh = build_vehicle_spec("midsize_suv", "bev", ev_range_mi=100.0)
    for dt in (0.05, 0.2, 1.0):
        for frac in (0.0005, 0.002, 0.01):
            for style in ("moderate", "aggressive"):
                cyc = synthesize_drive_cycle(
                    rt, "dry", datetime(2026, 7, 10, 12, 0), style=style, traffic="free_flow",
                    vehicle=veh, init_ev_frac=frac, dt_out_s=dt, rng=np.random.default_rng(3),
                )
                assert cyc.metadata["stopped_on_empty"] is True
                assert cyc.validate() == [], (dt, frac, style, cyc.validate())
                assert cyc.vel_mps[-1] == 0.0
                assert cyc.distance_m < 30_000.0
                # Position keeps advancing along the route while the vehicle coasts to a halt
                assert cyc.lon is not None and cyc.lon[-1] <= cyc.lon[0]

    # 2. Road trip: a 100-mile BEV that cannot charge strands on leg 1; the trip ends there instead of teleporting on
    G_long = nx.MultiDiGraph()
    n_nodes = 9
    for i in range(n_nodes):
        G_long.add_node(i, y=41.5, x=-83.0 - i * 0.66, highway="")
    for i in range(n_nodes - 1):
        G_long.add_edge(i, i + 1, length=55_000.0, highway="motorway", maxspeed="70 mph", name="I-80")
    prov = OSMnxRouteProvider(graph=G_long, cache_dir=tmp_path / "cache")
    monkeypatch.setattr(cli, "_build_route_provider", lambda **kwargs: prov)
    out_dir = tmp_path / "rt_dry"
    rc = cli.main([
        "road-trip",
        "--region", "great_lakes_corridor",
        "--from", "41.5,-83.0",
        "--to", f"41.5,{-83.0 - (n_nodes - 1) * 0.66:.3f}",
        "--stops", f"41.5,{-83.0 - 5 * 0.66:.3f}:10m:park",
        "--vehicle-type", "bev",
        "--ev-range-mi", "100",
        "--no-auto-stops",
        "--no-plug",
        "--no-overpass",
        "--dt", "0.5",
        "--formats", "csv",
        "--out", str(out_dir),
        "--cache-dir", str(tmp_path / "cache"),
    ])
    captured = capsys.readouterr()
    assert rc == 0
    assert "ran out of energy" in captured.err
    manifest = json.loads((out_dir / "schedule.json").read_text())
    gt = manifest["ground_truth"]
    assert gt["completed"] is False
    assert gt["stranded"]["trip_id"] == "rt_leg01"
    assert gt["stranded"]["driven_km"] < gt["stranded"]["planned_route_km"]
    assert len(gt["waypoints"]) == 1  # only the origin was reached
    assert [e["event_type"] for e in manifest["events"]] == ["trip"]
    leg_gt = manifest["events"][0]["ground_truth"]
    assert leg_gt["stopped_on_empty"] is True and leg_gt["reached_destination"] is False

    # 3. The same trip with charging allowed completes and is marked as such
    out_ok = tmp_path / "rt_ok"
    rc_ok = cli.main([
        "road-trip",
        "--region", "great_lakes_corridor",
        "--from", "41.5,-83.0",
        "--to", f"41.5,{-83.0 - (n_nodes - 1) * 0.66:.3f}",
        "--no-overpass",
        "--dt", "0.5",
        "--formats", "csv",
        "--out", str(out_ok),
        "--cache-dir", str(tmp_path / "cache"),
    ])
    assert rc_ok == 0
    assert "ran out of energy" not in capsys.readouterr().err
    gt_ok = json.loads((out_ok / "schedule.json").read_text())["ground_truth"]
    assert gt_ok["completed"] is True and gt_ok["stranded"] is None


def test_regression_nasa_outage_backs_off_instead_of_retrying_every_lookup(tmp_path: Path, monkeypatch) -> None:
    """During an outage a NASA POWER provider asks once, then waits out a cooldown before asking again."""
    import requests
    import drivecycle_gen.weather as weather
    from drivecycle_gen.weather import _NASA_MEM_CACHE, NasaPowerWeatherProvider

    _NASA_MEM_CACHE.clear()
    calls = {"n": 0}

    def _fail_get(*args, **kwargs):
        calls["n"] += 1
        raise requests.exceptions.ConnectionError("offline")

    monkeypatch.setattr(requests, "get", _fail_get)
    prov = NasaPowerWeatherProvider(lat=42.5, lon=-83.1, cache_dir=tmp_path / "cache")
    t0 = datetime(2024, 4, 6, 8, 0)
    temps = [prov.temperature_at(t0.replace(minute=m), elevation_m=200.0) for m in range(60)]
    assert calls["n"] == 1
    assert prov.used_fallback is True
    assert all(-40.0 < t < 50.0 for t in temps)

    # Once the cooldown has passed the same provider asks again (failures are not cached forever)
    monkeypatch.setattr(weather.time, "monotonic", lambda: 1e12)
    prov.temperature_at(t0, elevation_m=200.0)
    assert calls["n"] == 2
    _NASA_MEM_CACHE.clear()


def test_regression_trip_time_budget_is_independent_of_time_step() -> None:
    """The stuck-trip guard is a simulated-time budget, so fine output rates do not truncate long legs."""
    from drivecycle_gen.kinematics import _sim_time_budget_s

    # A 1,000 km leg needs ~8.5 h at highway speed; the budget must comfortably exceed that at any dt
    assert _sim_time_budget_s(1_000_000.0, 0.0) > 24 * 3600.0
    # Short routes may still crawl at ~0.2 m/s through a severe jam
    assert _sim_time_budget_s(8_000.0, 0.0) >= 8_000.0 / 0.20
    assert _sim_time_budget_s(500.0, 0.0) == 12_000.0

    # 420 km motorway leg at 20 Hz (previously capped at 300,000 steps regardless of route length)
    rt = Route(
        origin_id="a", destination_id="b", region="test", provider="synthetic",
        total_distance_m=420_000.0, estimated_duration_s=14_000.0,
        segments=[RouteSegment(length_m=420_000.0, speed_limit_mps=10.0, highway_type="motorway", start_lat=42.5, start_lon=-83.0, end_lat=42.5, end_lon=-88.0)],
    )
    cyc = synthesize_drive_cycle(rt, "long", datetime(2026, 7, 10, 3, 0), style="calm", traffic="free_flow", dt_out_s=0.1, rng=np.random.default_rng(1))
    assert cyc.metadata["truncated"] is False
    assert cyc.validate() == []
    assert abs(cyc.distance_m - 420_000.0) < 50.0
    assert cyc.duration_s > 30_000.0  # longer than the old 300,000-step x 0.1 s cap


def _straight_corridor_provider(tmp_path: Path, n_edges: int, edge_km: float = 55.0) -> OSMnxRouteProvider:
    """Two-way straight motorway with a node every `edge_km`, for long road-trip planning tests."""
    G = nx.MultiDiGraph()
    for i in range(n_edges + 1):
        G.add_node(i, y=41.5, x=-83.0 - i * 0.66 * (edge_km / 55.0), highway="")
    for i in range(n_edges):
        for a, b in ((i, i + 1), (i + 1, i)):
            G.add_edge(a, b, length=edge_km * 1000.0, highway="motorway", maxspeed="70 mph", name="I-80")
    return OSMnxRouteProvider(graph=G, cache_dir=tmp_path / "cache")


def _corridor_pt(i: int, name: str, edge_km: float = 55.0) -> GeoPoint:
    return GeoPoint(id=name, name=name, lat=41.5, lon=-83.0 - i * 0.66 * (edge_km / 55.0))


def _road_trip_events(generated):
    trips = [e for e in generated.manifest.events if isinstance(e, TripEventRecord)]
    soaks = [e for e in generated.manifest.events if isinstance(e, SoakEventRecord)]
    return trips, soaks


def test_regression_fuel_stops_follow_tank_range_and_hotel_fillups(tmp_path: Path) -> None:
    """Fuel stops are planned from fuel actually burned, so small tanks, towing, and hotel days never run dry."""
    from drivecycle_gen.vehicle import build_vehicle_spec

    start = datetime(2026, 7, 11, 8, 0)

    # 1. Compact hybrid (7.6 gal): a 200-300 mile habit interval outruns the tank at highway speed
    prov = _straight_corridor_provider(tmp_path, 15)
    hyb = build_vehicle_spec("compact_car", "hybrid")
    for seed in (1, 5):
        g = generate_road_trip(
            [_corridor_pt(0, "A"), _corridor_pt(15, "Z")], GREAT_LAKES_CORRIDOR, prov, start_time=start,
            vehicle=hyb, use_overpass=False, dt_s=1.0, seed=seed, cache_dir=str(tmp_path / "cache"),
        )
        trips, soaks = _road_trip_events(g)
        assert g.manifest.ground_truth["completed"] is True, seed
        assert all(not t.ground_truth.get("stopped_on_empty") for t in trips)
        assert sum(t.distance_km for t in trips) > 800.0
        assert len([s for s in soaks if s.refueled]) >= 2
        assert min(float(t.ground_truth["end_range_mi"]) for t in trips) > 5.0

    # 2. Towing a 10,000 lb trailer roughly halves range: the truck must stop well before 200 miles
    truck = build_vehicle_spec("light_duty_truck", "ice")
    g_tow = generate_road_trip(
        [_corridor_pt(0, "A"), _corridor_pt(15, "Z")], GREAT_LAKES_CORRIDOR, prov, start_time=start,
        vehicle=truck, trailer_weight_lbs=10_000.0, use_overpass=False, dt_s=1.0, seed=0, cache_dir=str(tmp_path / "cache"),
    )
    trips_tow, soaks_tow = _road_trip_events(g_tow)
    assert g_tow.manifest.ground_truth["completed"] is True
    assert max(t.distance_km for t in trips_tow) * 0.621371 < 190.0
    assert len([s for s in soaks_tow if s.refueled]) >= 3

    # 3. Short driving days: a hotel that does not refill the tank must not be counted as a fill-up
    prov_long = _straight_corridor_provider(tmp_path, 31)
    ice = build_vehicle_spec("midsize_suv", "ice")
    g_cap = generate_road_trip(
        [_corridor_pt(0, "A"), _corridor_pt(31, "Z")], GREAT_LAKES_CORRIDOR, prov_long, start_time=start,
        vehicle=ice, max_daily_drive_hours=5.5, use_overpass=False, dt_s=1.0, seed=1, cache_dir=str(tmp_path / "cache"),
    )
    trips_cap, soaks_cap = _road_trip_events(g_cap)
    assert g_cap.manifest.ground_truth["completed"] is True
    assert sum(t.distance_km for t in trips_cap) > 1690.0
    assert any(s.stop_type == "hotel" for s in soaks_cap)


def test_regression_bev_plan_credits_only_what_each_stop_delivers(tmp_path: Path, monkeypatch) -> None:
    """Hotels without charging and slow DC stations are planned for what they add, not a flat 85%."""
    import drivecycle_gen.scheduler as scheduler_mod
    from drivecycle_gen.models import StationRecord
    from drivecycle_gen.vehicle import build_vehicle_spec

    start = datetime(2026, 7, 11, 8, 0)
    bev = build_vehicle_spec("midsize_suv", "bev")

    # 1. hotel_charge=False: the pack leaves the hotel as it arrived, so the plan fast-charges there first.
    #    On this sparse graph the hotel and its charger share a node: the zero-length hop must be skipped.
    prov = _straight_corridor_provider(tmp_path, 21)
    g = generate_road_trip(
        [_corridor_pt(0, "A"), _corridor_pt(21, "Z")], GREAT_LAKES_CORRIDOR, prov, start_time=start,
        vehicle=bev, max_daily_drive_hours=4.0, hotel_charge=False, use_overpass=False, dt_s=1.0, seed=2,
        cache_dir=str(tmp_path / "cache"),
    )
    trips, soaks = _road_trip_events(g)
    assert g.manifest.ground_truth["completed"] is True
    assert sum(t.distance_km for t in trips) > 1140.0
    hotels = [s for s in soaks if s.stop_type == "hotel"]
    assert hotels and all(not h.plugged_in for h in hotels)
    assert all(h.ground_truth["energy_pct_end"] == h.ground_truth["energy_pct_start"] for h in hotels)
    events = g.manifest.events
    hotel_then_charge = [
        (a, b) for a, b in zip(events[:-1], events[1:])
        if isinstance(a, SoakEventRecord) and isinstance(b, SoakEventRecord) and a.stop_type == "hotel" and b.stop_type == "charge"
    ]
    assert hotel_then_charge, "a low pack at a non-charging hotel should be fast-charged before departure"

    # 2. 50 kW stations add ~39% in the 60-minute dwell cap; the plan must stop again sooner instead of assuming 85%
    real_finder = scheduler_mod.StationFinder

    class _SlowFinder(real_finder):  # type: ignore[misc, valid-type]
        def find_nearest(self, lat, lon, kind="any", max_radius_km=12.0, **kw):
            return StationRecord(
                id=f"slow_{lat:.3f}_{lon:.3f}", name="Slow DC", lat=lat, lon=lon,
                station_type="ev_dc_fast", power_kw=50.0, source="curated",
            )

    monkeypatch.setattr(scheduler_mod, "StationFinder", _SlowFinder)
    prov_dense = _straight_corridor_provider(tmp_path, 165, edge_km=5.0)
    g_slow = generate_road_trip(
        [_corridor_pt(0, "A", 5.0), _corridor_pt(165, "Z", 5.0)], GREAT_LAKES_CORRIDOR, prov_dense, start_time=start,
        vehicle=bev, use_overpass=False, dt_s=1.0, seed=0, cache_dir=str(tmp_path / "cache"),
    )
    trips_slow, soaks_slow = _road_trip_events(g_slow)
    assert g_slow.manifest.ground_truth["completed"] is True
    charges = [s for s in soaks_slow if s.stop_type == "charge"]
    assert len(charges) >= 4
    assert all(s.charger_kw == 50.0 and s.duration_s <= 3600.0 for s in charges)
    assert any(float(s.ground_truth["energy_pct_end"]) < 80.0 for s in charges)
    monkeypatch.setattr(scheduler_mod, "StationFinder", real_finder)


def test_regression_via_points_are_ordered_by_route_distance(tmp_path: Path) -> None:
    """A pass-through via on an out-and-back trip lands in the sub-leg where the route actually passes it."""
    from drivecycle_gen.models import WaypointStop
    from drivecycle_gen.vehicle import build_vehicle_spec

    prov = _straight_corridor_provider(tmp_path, 8)
    turn = _corridor_pt(8, "Turn")
    g = generate_road_trip(
        [_corridor_pt(0, "A"), WaypointStop(point=turn, dwell_min=0.0, mode="pass_through"), _corridor_pt(0, "A2")],
        GREAT_LAKES_CORRIDOR, prov, start_time=datetime(2026, 7, 11, 8, 0),
        vehicle=build_vehicle_spec("midsize_suv", "bev"), use_overpass=False, dt_s=1.0, seed=0,
        cache_dir=str(tmp_path / "cache"),
    )
    trips, soaks = _road_trip_events(g)
    assert g.manifest.ground_truth["completed"] is True
    assert abs(sum(t.distance_km for t in trips) - 880.0) < 10.0  # 2 x 440 km, not a detour past the turn twice
    legs_with_via = [i for i, t in enumerate(trips) if "Turn" in t.ground_truth["via_ids"]]
    assert len(legs_with_via) == 1 and legs_with_via[0] > 0
    assert len([s for s in soaks if s.stop_type == "charge"]) >= 2

    # Unit check of the along-route ordering on the out-and-back trace
    from drivecycle_gen.scheduler import _ordered_along_route_m, _route_trace

    route = prov.route_through([_corridor_pt(0, "A"), turn, _corridor_pt(0, "A2")], GREAT_LAKES_CORRIDOR)
    tr_lat, tr_lon, tr_cum = _route_trace(route)
    out_pt, back_pt = _corridor_pt(3, "out"), _corridor_pt(3, "back")
    d_out, d_turn, d_back = _ordered_along_route_m(tr_lat, tr_lon, tr_cum, [out_pt, turn, back_pt])
    assert abs(d_out - 165_000.0) < 1.0
    assert abs(d_turn - 440_000.0) < 1.0
    assert abs(d_back - 715_000.0) < 1.0


def test_regression_planned_stops_stay_on_the_corridor(tmp_path: Path, monkeypatch) -> None:
    """A station that is close in a straight line but a long drive away (opposite carriageway) is not used."""
    import drivecycle_gen.scheduler as scheduler_mod
    from drivecycle_gen.models import StationRecord
    from drivecycle_gen.vehicle import build_vehicle_spec

    # Dual carriageway: westbound nodes 0..75 and separate eastbound nodes 100..175, joined only at both ends
    n_edges, edge_km = 75, 11.0
    G = nx.MultiDiGraph()
    for i in range(n_edges + 1):
        G.add_node(i, y=41.5, x=-83.0 - i * 0.132, highway="")
        G.add_node(100 + i, y=41.501, x=-83.0 - i * 0.132, highway="")
    for i in range(n_edges):
        G.add_edge(i, i + 1, length=edge_km * 1000.0, highway="motorway", maxspeed="70 mph", name="I-80 W")
        G.add_edge(100 + i + 1, 100 + i, length=edge_km * 1000.0, highway="motorway", maxspeed="70 mph", name="I-80 E")
    for a, b in ((0, 100), (n_edges, 100 + n_edges)):
        G.add_edge(a, b, length=300.0, highway="motorway_link", maxspeed="35 mph", name="ramp")
        G.add_edge(b, a, length=300.0, highway="motorway_link", maxspeed="35 mph", name="ramp")
    prov = OSMnxRouteProvider(graph=G, cache_dir=tmp_path / "cache")

    real_finder = scheduler_mod.StationFinder

    class _WrongSideFinder(real_finder):  # type: ignore[misc, valid-type]
        def find_nearest(self, lat, lon, kind="any", max_radius_km=12.0, **kw):
            # ~130 m north of the route: nearest graph node is on the opposite (eastbound) carriageway
            return StationRecord(
                id=f"wrong_side_{lon:.3f}", name="Wrong-Side Plaza", lat=41.5012, lon=lon,
                station_type="ev_dc_fast", power_kw=150.0, source="curated",
            )

    monkeypatch.setattr(scheduler_mod, "StationFinder", _WrongSideFinder)
    g = generate_road_trip(
        [GeoPoint(id="A", name="A", lat=41.5, lon=-83.0), GeoPoint(id="Z", name="Z", lat=41.5, lon=-83.0 - n_edges * 0.132)],
        GREAT_LAKES_CORRIDOR, prov, start_time=datetime(2026, 7, 11, 8, 0),
        vehicle=build_vehicle_spec("midsize_suv", "bev"), use_overpass=False, dt_s=1.0, seed=0,
        cache_dir=str(tmp_path / "cache"),
    )
    trips, soaks = _road_trip_events(g)
    assert g.manifest.ground_truth["completed"] is True
    assert abs(sum(t.distance_km for t in trips) - n_edges * edge_km) < 15.0  # no detour to the far interchange
    assert len([s for s in soaks if s.stop_type == "charge"]) >= 2
    assert g.manifest.ground_truth["snapped_stations"] == []


def test_regression_stop_plan_continues_from_where_each_stop_really_is(tmp_path: Path, monkeypatch) -> None:
    """Stops land on a station or route node that can be before or after the trigger; the plan follows that."""
    import drivecycle_gen.scheduler as scheduler_mod
    from drivecycle_gen.models import StationRecord, WaypointStop
    from drivecycle_gen.vehicle import build_vehicle_spec

    start = datetime(2026, 7, 11, 8, 0)
    bev = build_vehicle_spec("midsize_suv", "bev")
    real_finder = scheduler_mod.StationFinder

    def _offset_finder(lon_offset: float):
        class _Finder(real_finder):  # type: ignore[misc, valid-type]
            def find_nearest(self, lat, lon, kind="any", max_radius_km=12.0, **kw):
                s_lon = round((lon + lon_offset) / 0.01) * 0.01
                return StationRecord(
                    id=f"st_{s_lon:.2f}", name="Plaza", lat=41.5, lon=s_lon,
                    station_type="ev_dc_fast", power_kw=150.0, source="curated",
                )

        return _Finder

    def _run(prov, n_edges, edge_km, vias=(), **kw):
        pts = [_corridor_pt(0, "A", edge_km), *vias, _corridor_pt(n_edges, "Z", edge_km)]
        g = generate_road_trip(
            pts, GREAT_LAKES_CORRIDOR, prov, start_time=start, vehicle=kw.pop("vehicle", bev),
            use_overpass=False, dt_s=1.0, cache_dir=str(tmp_path / "cache"), **kw,
        )
        trips, soaks = _road_trip_events(g)
        return g, trips, soaks, sum(t.distance_km for t in trips)

    # 1. A station ~10 km BEFORE the trigger point (already passed, westbound) is simply an earlier stop
    prov5 = _straight_corridor_provider(tmp_path, 165, edge_km=5.0)
    monkeypatch.setattr(scheduler_mod, "StationFinder", _offset_finder(+0.12))
    g, trips, soaks, total_km = _run(prov5, 165, 5.0, seed=0)
    charges = [s for s in soaks if s.stop_type == "charge"]
    assert g.manifest.ground_truth["completed"] is True
    assert len(charges) >= 2 and all(s.ground_truth["location_id"].startswith("st_") for s in charges)
    assert abs(total_km - 825.0) < 1.0
    assert min(float(t.ground_truth["end_range_mi"]) for t in trips) > 15.0

    # 2. A pass-through via between the trigger point and a station ~6 km AHEAD belongs to the leg into that
    #    station; bucketing it after the stop made the car drive past it, charge, and double back.
    prov3 = _straight_corridor_provider(tmp_path, 200, edge_km=3.0)
    monkeypatch.setattr(scheduler_mod, "StationFinder", _offset_finder(-0.072))
    _, _, soaks_ref, total_ref = _run(prov3, 200, 3.0, seed=0)
    first_station_lon = float(soaks_ref[0].ground_truth["lon"])
    via = WaypointStop(
        point=GeoPoint(id="VIA", name="VIA", lat=41.5, lon=first_station_lon + 0.035), dwell_min=0.0, mode="pass_through"
    )
    _, trips_via, _, total_via = _run(prov3, 200, 3.0, vias=(via,), seed=0)
    assert "VIA" in trips_via[0].ground_truth["via_ids"]
    assert abs(total_via - total_ref) < 0.5

    # 3. hotel_charge=False with a low pack: the morning fast charge is at the hotel's own plaza, not at a
    #    made-up charger back up the road.
    prov_long = _straight_corridor_provider(tmp_path, 231, edge_km=5.0)
    g_h, trips_h, soaks_h, total_h = _run(prov_long, 231, 5.0, seed=0, max_daily_drive_hours=4.0, hotel_charge=False)
    assert g_h.manifest.ground_truth["completed"] is True
    assert abs(total_h - 1155.0) < 1.0
    events = g_h.manifest.events
    pairs = [
        (a, b) for a, b in zip(events[:-1], events[1:])
        if isinstance(a, SoakEventRecord) and isinstance(b, SoakEventRecord) and a.stop_type == "hotel" and b.stop_type == "charge"
    ]
    assert pairs
    for hotel, charge in pairs:
        assert charge.ground_truth["location_id"] == hotel.ground_truth["location_id"] + "_dc"
        assert (charge.ground_truth["lat"], charge.ground_truth["lon"]) == (hotel.ground_truth["lat"], hotel.ground_truth["lon"])
        assert charge.charger_kw == 150.0 and not hotel.plugged_in
    station_ids = [st["id"] for st in g_h.manifest.ground_truth["snapped_stations"]]
    assert len(station_ids) == len(set(station_ids))
    monkeypatch.setattr(scheduler_mod, "StationFinder", real_finder)

    # 4. Corridor with one 165 km edge: the stop goes to the reachable node just ahead of the trigger. Falling
    #    back to the node 160+ km behind left the car at ~73% there and then running dry on the next leg.
    edges_km = [80.0, 165.0] + [10.0] * 60
    G = nx.MultiDiGraph()
    G.add_node(0, y=41.5, x=-83.0, highway="")
    cum_km = 0.0
    for i, length_km in enumerate(edges_km):
        cum_km += length_km
        G.add_node(i + 1, y=41.5, x=-83.0 - cum_km / 83.4, highway="")
        for a, b in ((i, i + 1), (i + 1, i)):
            G.add_edge(a, b, length=length_km * 1000.0, highway="motorway", maxspeed="70 mph", name="I-80")
    prov_edge = OSMnxRouteProvider(graph=G, cache_dir=tmp_path / "cache")

    class _NoStations(real_finder):  # type: ignore[misc, valid-type]
        def find_nearest(self, lat, lon, kind="any", max_radius_km=12.0, **kw):
            return None

    monkeypatch.setattr(scheduler_mod, "StationFinder", _NoStations)
    compact = build_vehicle_spec("compact_car", "bev")
    for seed in (1, 5):
        g_e = generate_road_trip(
            [GeoPoint(id="A", name="A", lat=41.5, lon=-83.0), GeoPoint(id="Z", name="Z", lat=41.5, lon=-83.0 - cum_km / 83.4)],
            GREAT_LAKES_CORRIDOR, prov_edge, start_time=start, vehicle=compact, use_overpass=False, dt_s=1.0, seed=seed,
            cache_dir=str(tmp_path / "cache"),
        )
        trips_e, soaks_e = _road_trip_events(g_e)
        assert g_e.manifest.ground_truth["completed"] is True, seed
        assert abs(sum(t.distance_km for t in trips_e) - cum_km) < 1.0
        assert float(soaks_e[0].ground_truth["energy_pct_start"]) < 40.0


def _osrm_line(lat0: float, lon0: float, lat1: float, lon1: float, n: int = 40) -> list[list[float]]:
    return [[lon0 + (lon1 - lon0) * i / n, lat0 + (lat1 - lat0) * i / n] for i in range(n + 1)]


def _osrm_step(typ, coords, dist, dur, b_before, b_after, classes=("motorway",), ref="I 75", name="I 75"):
    return {
        "distance": dist, "duration": dur, "name": name, "ref": ref,
        "geometry": {"type": "LineString", "coordinates": coords},
        "maneuver": {"type": typ, "bearing_before": b_before, "bearing_after": b_after},
        "intersections": [{"classes": list(classes)}] if classes else [{}],
    }


def _osrm_arrive(lat: float, lon: float, b_before: float) -> dict:
    # OSRM always reports bearing_after=0 on "arrive" (and bearing_before=0 on "depart")
    return _osrm_step("arrive", [[lon, lat], [lon, lat]], 0, 0, b_before, 0)


def test_regression_osrm_arrive_steps_do_not_create_phantom_turns(tmp_path: Path) -> None:
    """Via-points and the destination carry placeholder bearings; they are not 180-degree turns."""
    from drivecycle_gen import OSRMRouteProvider, US_CROSS_COUNTRY

    prov = OSRMRouteProvider(cache_dir=tmp_path / "cache")
    a, v, z = (42.60, -83.20), (42.33, -83.20), (42.06, -83.20)
    pts = [GeoPoint(id=n, name=n, lat=la, lon=lo) for n, (la, lo) in zip("AVZ", (a, v, z))]

    # Southbound interstate straight through one via-point
    legs = [
        {"steps": [_osrm_step("depart", _osrm_line(*a, *v), 30_000, 1000, 0, 180), _osrm_arrive(*v, 180)]},
        {"steps": [_osrm_step("depart", _osrm_line(*v, *z), 30_000, 1000, 0, 180), _osrm_arrive(*z, 180)]},
    ]
    route = prov._build_route_from_osrm(pts, US_CROSS_COUNTRY, {"routes": [{"legs": legs}]}, rng=np.random.default_rng(1))
    assert all(abs(s.signed_turn_deg) < 1.0 for s in route.segments)
    assert all(s.routing_turn_penalty_s == 0.0 and not s.has_signal and not s.has_stop_sign for s in route.segments)
    cycle = synthesize_drive_cycle(
        route=route, trip_id="osrm_via", dt_out_s=1.0, rng=np.random.default_rng(1), start_time=datetime(2026, 7, 11, 10, 0)
    )
    dist = np.cumsum(cycle.vel_mps)
    mid = (dist > 0.15 * dist[-1]) & (dist < 0.95 * dist[-1])
    assert float(cycle.vel_mps[mid].min()) * 2.23694 > 55.0  # was braking to ~12 mph at the via

    # A route that really reverses at the via (out and back) keeps its genuine U-turn there
    legs_back = [
        {"steps": [_osrm_step("depart", _osrm_line(*a, *v), 30_000, 1000, 0, 180), _osrm_arrive(*v, 180)]},
        {"steps": [_osrm_step("depart", _osrm_line(*v, *a), 30_000, 1000, 0, 0), _osrm_arrive(*a, 0)]},
    ]
    back = prov._build_route_from_osrm(
        [pts[0], pts[1], pts[0]], US_CROSS_COUNTRY, {"routes": [{"legs": legs_back}]}, rng=np.random.default_rng(1)
    )
    big_turns = [s for s in back.segments if abs(s.signed_turn_deg) > 145.0]
    assert len(big_turns) == 1 and abs(back.segments[-1].signed_turn_deg) < 1.0


def test_regression_osrm_merge_and_fork_steps_are_not_ramps(tmp_path: Path) -> None:
    """A "merge" step is the freeway merged onto; a "fork" step is a ramp only if short, slow, and unnumbered."""
    from drivecycle_gen import OSRMRouteProvider, US_CROSS_COUNTRY

    prov = OSRMRouteProvider(cache_dir=tmp_path / "cache")
    b0, b1, b2, b3, b4 = (42.60, -83.20), (42.59, -83.20), (42.12, -83.20), (41.90, -83.20), (41.888, -83.20)
    legs = [{"steps": [
        _osrm_step("depart", _osrm_line(42.605, -83.20, *b0, n=4), 500, 40, 0, 180, classes=(), ref="", name="Main St"),
        _osrm_step("on ramp", _osrm_line(*b0, *b1, n=6), 1100, 55, 180, 180, ref="", name=""),
        _osrm_step("merge", _osrm_line(*b1, *b2), 53_000, 1900, 180, 180),
        _osrm_step("fork", _osrm_line(*b2, *b3), 24_000, 860, 180, 175),
        _osrm_step("fork", _osrm_line(*b3, *b4, n=6), 1300, 70, 175, 190, ref="", name=""),
        _osrm_arrive(*b4, 190),
    ]}]
    o = GeoPoint(id="o", name="o", lat=42.605, lon=-83.20)
    d = GeoPoint(id="d", name="d", lat=b4[0], lon=b4[1])
    route = prov._build_route_from_osrm([o, d], US_CROSS_COUNTRY, {"routes": [{"legs": legs}]}, rng=np.random.default_rng(1))
    km: dict[str, float] = {}
    for s in route.segments:
        km[s.highway_type] = km.get(s.highway_type, 0.0) + s.length_m / 1000.0
    assert km["motorway"] > 75.0  # the 53 km merge step and the 24 km numbered fork are mainline
    assert 2.0 < km["motorway_link"] < 3.0  # only the on-ramp and the short unnumbered fork
    mainline = [s for s in route.segments if s.highway_type == "motorway"]
    assert min(s.speed_limit_mps for s in mainline) * 2.23694 >= 65.0


def test_regression_bridge_and_tunnel_names_need_a_real_structure_name(tmp_path: Path) -> None:
    """Streets like "Cambridge Street" or "Tunnel Road" keep their grades; only real structures are flattened."""
    from drivecycle_gen import OSRMRouteProvider, US_CROSS_COUNTRY
    from drivecycle_gen.elevation import ElevationProvider

    class _Hill(ElevationProvider):
        def get_elevations(self, coords):
            n = len(coords)
            return np.array([200.0 + 40.0 * np.sin(np.pi * i / (n - 1)) for i in range(n)])

    def _graph_route(name: str):
        G = nx.MultiDiGraph()
        for i in range(9):
            G.add_node(i, y=42.30, x=-83.10 - i * 0.003, highway="")
        for i in range(8):
            for a, b in ((i, i + 1), (i + 1, i)):
                G.add_edge(a, b, length=250.0, highway="secondary", maxspeed="35 mph", name=name)
        prov = OSMnxRouteProvider(graph=G, cache_dir=tmp_path / "cache", elevation_provider=_Hill())
        return prov.route(
            GeoPoint(id="a", name="a", lat=42.30, lon=-83.10), GeoPoint(id="b", name="b", lat=42.30, lon=-83.124),
            METRO_DETROIT_NORTH,
        )

    def _osrm_route(name: str):
        legs = [{"steps": [
            _osrm_step("depart", _osrm_line(42.30, -83.10, 42.30, -83.124, n=8), 2000, 130, 0, 270, classes=(), ref="", name=name),
            _osrm_arrive(42.30, -83.124, 270),
        ]}]
        prov = OSRMRouteProvider(cache_dir=tmp_path / "cache", elevation_provider=_Hill())
        o = GeoPoint(id="o", name="o", lat=42.30, lon=-83.10)
        d = GeoPoint(id="d", name="d", lat=42.30, lon=-83.124)
        return prov._build_route_from_osrm([o, d], US_CROSS_COUNTRY, {"routes": [{"legs": legs}]})

    ordinary = ("Oak Street", "Cambridge Street", "Woodbridge Avenue", "Tunnel Road", "Arboretum Drive", "Bridge Street")
    for name in ordinary:
        for route in (_graph_route(name), _osrm_route(name)):
            assert not any(s.is_bridge or s.is_tunnel for s in route.segments), name
        assert max(abs(s.grade_pct) for s in _graph_route(name).segments) > 3.0, name

    structures = {
        "Ambassador Bridge": (False, True),
        "Detroit-Windsor Tunnel": (True, False),
        "MacArthur Causeway": (False, True),
        "Caldecott Tunnel Fourth Bore": (True, False),
        "Mackinac Bridge (Northbound)": (False, True),
    }
    for name, (is_tunnel, is_bridge) in structures.items():
        for route in (_graph_route(name), _osrm_route(name)):
            assert all(s.is_tunnel == is_tunnel and s.is_bridge == is_bridge for s in route.segments), name
        assert max(abs(s.grade_pct) for s in _graph_route(name).segments) < 0.01, name


class _FakeElevationResponse:
    def __init__(self, status: int, results: list | None = None, headers: dict | None = None) -> None:
        self.status_code = status
        self._results = results or []
        self.headers = headers or {}

    def json(self) -> dict:
        return {"results": self._results}


def _patch_elevation_service(monkeypatch, behaviour) -> tuple[list[str], list[float]]:
    """Route OpenTopoData requests to `behaviour(dataset, n_points, call_no)`; returns (datasets hit, sleeps)."""
    import drivecycle_gen.elevation as elevation_mod

    calls: list[str] = []
    sleeps: list[float] = []

    def _post(url, json=None, timeout=None, **kwargs):
        dataset = url.rsplit("/", 1)[-1]
        calls.append(dataset)
        return behaviour(dataset, len(json["locations"].split("|")), len(calls))

    monkeypatch.setattr(elevation_mod.requests, "post", _post)
    monkeypatch.setattr(elevation_mod, "sleep_or_cancel", lambda s: sleeps.append(round(float(s), 2)))
    return calls, sleeps


def _dem_ok(dataset: str, n: int) -> _FakeElevationResponse:
    base = {"ned10m": 1609.0, "srtm90m": 1500.0, "aster30m": 1400.0, "etopo1": 1300.0}[dataset]
    return _FakeElevationResponse(200, [{"elevation": base + i} for i in range(n)])


def test_regression_elevation_outage_never_substitutes_detroit_terrain_elsewhere(tmp_path: Path, monkeypatch) -> None:
    """A failing elevation service is retried, then warned about; Denver never gets Detroit's ~200 m terrain."""
    import pytest

    from drivecycle_gen.elevation import ElevationFallbackWarning, OpenTopoDataProvider

    denver = [(39.74 + 0.001 * i, -104.99 - 0.002 * i) for i in range(30)]
    detroit = [(42.40 + 0.001 * i, -83.10 - 0.001 * i) for i in range(30)]

    # 1. Service rate-limited throughout: retried with backoff on the SAME dataset, then flat terrain at the
    #    region's altitude with a warning, nothing cached, and no further requests while cooling down.
    calls, sleeps = _patch_elevation_service(monkeypatch, lambda ds, n, k: _FakeElevationResponse(429))
    prov = OpenTopoDataProvider(cache_dir=tmp_path / "out", min_request_interval_s=0.0)
    with pytest.warns(ElevationFallbackWarning, match="flat terrain at 1609 m"):
        elevs = prov.get_elevations(denver, reference_elevation_m=1609.0)
    assert np.allclose(elevs, 1609.0)
    assert calls == ["ned10m"] * 3 and sleeps == [2.0, 5.0]
    assert np.allclose(prov.get_elevations(denver, reference_elevation_m=1609.0), 1609.0)
    assert len(calls) == 3  # cooling down: no new requests
    assert prov.lookup_stats["fallback"] == 2 and not list((tmp_path / "out" / "elevation").glob("*.json"))

    # 2. Inside Metro Detroit the analytic Detroit model is still the substitute
    prov_det = OpenTopoDataProvider(cache_dir=tmp_path / "det", min_request_interval_s=0.0, retry_delays_s=())
    with pytest.warns(ElevationFallbackWarning, match="Metro Detroit terrain model"):
        det = prov_det.get_elevations(detroit, reference_elevation_m=190.0)
    assert 170.0 < float(det.min()) and float(det.max()) < 320.0 and float(np.ptp(det)) > 1.0

    # 3. With no altitude to fall back on, the lookup fails loudly instead of inventing terrain
    prov_raw = OpenTopoDataProvider(cache_dir=tmp_path / "raw", min_request_interval_s=0.0, retry_delays_s=())
    with pytest.raises(RuntimeError, match="elevation lookup failed"):
        prov_raw.get_elevations(denver)

    # 4. Through the router: a Colorado route gets the region's altitude, not ~200 m
    G = nx.MultiDiGraph()
    for i in range(6):
        G.add_node(i, y=39.70, x=-105.00 - i * 0.01, highway="")
    for i in range(5):
        for a, b in ((i, i + 1), (i + 1, i)):
            G.add_edge(a, b, length=850.0, highway="primary", maxspeed="45 mph", name="Colfax Avenue")
    router = OSMnxRouteProvider(
        graph=G, cache_dir=tmp_path / "cache",
        elevation_provider=OpenTopoDataProvider(cache_dir=tmp_path / "rt", min_request_interval_s=0.0, retry_delays_s=()),
    )
    with pytest.warns(ElevationFallbackWarning):
        route = router.route(
            GeoPoint(id="a", name="a", lat=39.70, lon=-105.00), GeoPoint(id="b", name="b", lat=39.70, lon=-105.05),
            COLORADO_I70_CORRIDOR,
        )
    ref_m = COLORADO_I70_CORRIDOR.reference_elevation_m
    assert ref_m > 1000.0
    assert all(abs(s.start_elevation_m - ref_m) < 1.0 and abs(s.grade_pct) < 1e-6 for s in route.segments)


def test_regression_elevation_cache_is_not_poisoned_by_a_transient_failure(tmp_path: Path, monkeypatch) -> None:
    """One 429 must not store a coarser dataset under the requested dataset's cache key."""
    import json
    import time

    import pytest

    from drivecycle_gen.elevation import OpenTopoDataProvider

    denver = [(39.74 + 0.001 * i, -104.99 - 0.002 * i) for i in range(30)]

    # 1. A single 429 (with Retry-After) is retried and the REQUESTED dataset is what gets cached
    calls, sleeps = _patch_elevation_service(
        monkeypatch,
        lambda ds, n, k: _FakeElevationResponse(429, headers={"Retry-After": "3"}) if k == 1 else _dem_ok(ds, n),
    )
    prov = OpenTopoDataProvider(cache_dir=tmp_path / "a", min_request_interval_s=0.0)
    first = prov.get_elevations(denver, reference_elevation_m=1609.0)
    assert calls == ["ned10m", "ned10m"] and sleeps == [3.0]
    assert float(first[0]) == 1609.0  # ned10m values, not srtm90m's 1500
    cache_files = list((tmp_path / "a" / "elevation").glob("*.json"))
    assert len(cache_files) == 1 and json.loads(cache_files[0].read_text())["dataset"] == "ned10m"
    assert np.array_equal(prov.get_elevations(denver), first) and len(calls) == 2
    assert prov.lookup_stats == {"cached": 1, "primary": 1, "other_dataset": 0, "fallback": 0}

    # 2. A dataset that genuinely has no data here falls through to the next one, and that IS cached (labelled)
    calls2, _ = _patch_elevation_service(
        monkeypatch,
        lambda ds, n, k: _FakeElevationResponse(200, [{"elevation": None}] * n) if ds == "ned10m" else _dem_ok(ds, n),
    )
    prov2 = OpenTopoDataProvider(cache_dir=tmp_path / "b", min_request_interval_s=0.0)
    other = prov2.get_elevations(denver, reference_elevation_m=1609.0)
    assert calls2 == ["ned10m", "srtm90m"] and float(other[0]) == 1500.0
    cache_files2 = list((tmp_path / "b" / "elevation").glob("*.json"))
    assert len(cache_files2) == 1 and json.loads(cache_files2[0].read_text())["dataset"] == "srtm90m"

    # 3. After the cooldown the real data is fetched and cached; the substitute never was
    state = {"down": True}
    calls3, _ = _patch_elevation_service(
        monkeypatch, lambda ds, n, k: _FakeElevationResponse(503) if state["down"] else _dem_ok(ds, n)
    )
    prov3 = OpenTopoDataProvider(
        cache_dir=tmp_path / "c", min_request_interval_s=0.0, retry_delays_s=(), unavailable_cooldown_s=0.05
    )
    with pytest.warns(UserWarning):
        assert float(prov3.get_elevations(denver, reference_elevation_m=1609.0).max()) == 1609.0
    state["down"] = False
    time.sleep(0.08)
    assert float(prov3.get_elevations(denver, reference_elevation_m=1609.0).max()) == 1638.0
    assert calls3 == ["ned10m", "ned10m"]


def test_regression_ui_server_refuses_other_sites_and_bad_requests(tmp_path: Path) -> None:
    """The local UI server answers its own page and local scripts, not requests another web site can forge."""
    import http.client
    import json
    import threading
    from http.server import ThreadingHTTPServer

    from drivecycle_gen.web import _allowed_hostnames, _make_handler, _StudioState

    state = _StudioState(cache_dir=str(tmp_path / "cache"))
    started: list[str] = []
    state.start_job = lambda kind, params, cancel_previous=True: (started.append(kind) or {"id": "job1"})  # type: ignore[method-assign]
    state.cancel_job = lambda job_id: {"id": job_id, "status": "cancelled"}  # type: ignore[method-assign]
    state.get_job = lambda job_id: {"id": job_id, "result": {"private": 1}}  # type: ignore[method-assign]
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state, bind_host="127.0.0.1"))
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def req(method, path, headers=None, body=None, host=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        data = body.encode() if isinstance(body, str) else body
        conn.putrequest(method, path, skip_host=True)
        conn.putheader("Host", host or f"127.0.0.1:{port}")
        if data is not None:
            conn.putheader("Content-Length", str(len(data)))
        for k, v in (headers or {}).items():
            conn.putheader(k, v)
        conn.endheaders(data)
        resp = conn.getresponse()
        resp.read()
        conn.close()
        return resp.status, resp.getheader("Access-Control-Allow-Origin")

    try:
        same = f"http://127.0.0.1:{port}"
        evil = "https://evil.example"
        job = json.dumps({"kind": "fleet", "params": {}})
        as_json = {"Content-Type": "application/json"}

        # The UI itself (same origin) and a local script (no Origin header) are served, with no CORS grant
        assert req("POST", "/api/jobs", {**as_json, "Origin": same, "Sec-Fetch-Site": "same-origin"}, job) == (202, None)
        assert req("POST", "/api/jobs", as_json, job) == (202, None)
        assert req("POST", "/api/jobs/job1/cancel", {"Origin": same}) == (200, None)
        assert req("GET", "/api/jobs/job1", {"Sec-Fetch-Site": "same-origin"}) == (200, None)
        assert req("GET", "/api/health", host=f"localhost:{port}") == (200, None)
        assert len(started) == 2

        # Another site cannot start, cancel or read jobs; a "simple" text/plain POST is refused outright
        assert req("POST", "/api/jobs", {"Content-Type": "text/plain", "Origin": evil}, job)[0] == 403
        assert req("POST", "/api/jobs", {**as_json, "Origin": evil}, job)[0] == 403
        assert req("POST", "/api/jobs", {**as_json, "Origin": "null"}, job)[0] == 403
        assert req("POST", "/api/jobs", {"Content-Type": "text/plain"}, job)[0] == 415
        assert req("POST", "/api/jobs/job1/cancel", {"Origin": evil})[0] == 403
        assert req("GET", "/api/jobs/job1", {"Sec-Fetch-Site": "cross-site"})[0] == 403
        assert req("GET", "/api/jobs/job1", host=f"evil.example:{port}")[0] == 403  # DNS rebinding
        assert req("OPTIONS", "/api/jobs", {"Origin": evil, "Access-Control-Request-Method": "POST"}) == (204, None)
        assert len(started) == 2

        # Opening the page from a link on another site still works; malformed queries get an answer (W4)
        assert req("GET", "/", {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate"})[0] == 200
        assert req("GET", "/api/geocode?q=x&limit=abc")[0] == 400
        assert req("GET", "/api/reverse?lat=abc")[0] == 400
    finally:
        server.shutdown()
        server.server_close()

    # Bound to every interface, any host name is valid; bound to one address, only that and loopback names
    assert _allowed_hostnames("0.0.0.0") is None
    assert {"127.0.0.1", "localhost", "::1", "192.168.1.20"} <= _allowed_hostnames("192.168.1.20")


def test_regression_names_are_escaped_in_ui_and_map_viewer(tmp_path: Path) -> None:
    """Road and place names from map services are data: they cannot inject markup or close a script block."""
    evil = '</script><script>window.__pwned=1</script><img src=x onerror="window.__pwned=2">'
    G = _build_synthetic_detroit_graph()
    for _, _, data in G.edges(data=True):
        data["name"] = evil
    provider = OSMnxRouteProvider(graph=G)
    sched = generate_schedule(METRO_DETROIT_NORTH, provider, persona="nightly_commuter", days=1, dt_s=0.5, seed=7)
    out_dir = tmp_path / "evil_names"
    export_schedule(sched, out_dir, formats=("npz",))
    html_text = write_map_viewer(out_dir, out_dir / "map_view.html", cache_dir=tmp_path / "cache", provider=provider).read_text()
    assert "window.__pwned" in html_text  # the name is still in the data ...
    assert "<script>window.__pwned" not in html_text and "</script><script>" not in html_text  # ... but inert
    assert '<img src=x onerror="window.__pwned' not in html_text
    assert html_text.count("</script>") == 1
    assert "escHtml(seg.road_name || seg.highway_type)" in html_text

    # The web UI escapes every name it places into markup
    ui = (Path(__file__).resolve().parents[1] / "docs" / "index.html").read_text()
    assert "function escHtml(" in ui
    for raw in (
        "${it.short_name || it.label}</span>",
        "${it.label} ·",
        "<span>${label}</span>",
        "<strong>${st.name}</strong>",
        "<strong>${p.name}</strong>",
        "</span>${st.name}</div>",
        "Source: ${st.source}",
        '<div class="k-val">${val}</div>',
        "<td><strong>${d.driver_id}</strong></td>",
        'data-drv-id="${d.driver_id}"',
        "Base: ${pinnedBaseline.label}</span>",
    ):
        assert raw not in ui, raw


def _load_demo_fingerprint_module():
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "demo_fingerprint.py"
    spec = importlib.util.spec_from_file_location("demo_fingerprint", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_demo_data_was_built_from_the_current_simulator(tmp_path: Path) -> None:
    """The published page only displays docs/demo_data.json, so that file must come from this source.

    If this fails after a change to the simulator, rebuild the file: python scripts/build_demo_data.py
    """
    import json

    fp = _load_demo_fingerprint_module()
    ok, message = fp.check_demo_data()
    assert ok, message

    # The check notices any change to the simulator source, and only that
    root = tmp_path / "repo"
    (root / "src" / "drivecycle_gen").mkdir(parents=True)
    (root / "scripts").mkdir()
    (root / "docs").mkdir()
    (root / "src" / "drivecycle_gen" / "kinematics.py").write_text("SPEED = 1\n")
    (root / "scripts" / "build_demo_data.py").write_text("# build\n")
    built_from = fp.backend_fingerprint(root)
    (root / "docs" / "demo_data.json").write_text(json.dumps({"backend_fingerprint": built_from}))
    assert fp.check_demo_data(root) == (True, f"demo_data.json matches the simulator source ({built_from[:12]}).")
    (root / "README.md").write_text("docs do not affect results\n")
    (root / "src" / "drivecycle_gen" / "data").mkdir(parents=True)
    (root / "src" / "drivecycle_gen" / "data" / "README.md").write_text("docs do not affect results\n")
    (root / "src" / "drivecycle_gen" / "._kinematics.py").write_bytes(b"\x00macOS metadata")
    assert fp.check_demo_data(root)[0] is True
    (root / "src" / "drivecycle_gen" / "kinematics.py").write_text("SPEED = 2\n")
    stale, why = fp.check_demo_data(root)
    assert stale is False and "build_demo_data.py" in why
    (root / "docs" / "demo_data.json").write_text(json.dumps({"presets": []}))  # a file from before fingerprints
    assert fp.check_demo_data(root)[0] is False

    # Every driver of the sample fleet ships its real cycle: the page has nothing to synthesize one with
    bundle = json.loads((Path(__file__).resolve().parents[1] / "docs" / "demo_data.json").read_text())
    fleet = bundle["sample_fleet"]
    assert {d["driver_id"] for d in fleet["fleet"]["drivers"]} == set(fleet["driver_payloads"])
    assert len(bundle["presets"]) >= 7


def test_regression_static_page_is_a_viewer_that_never_alters_results() -> None:
    """Static page (W5/W6): it cannot simulate, so it has no Run button and nothing alters a precomputed result."""
    import json
    import shutil
    import subprocess

    import pytest

    root = Path(__file__).resolve().parents[1]
    ui = (root / "docs" / "index.html").read_text()
    # No browser-side stand-ins for the simulator are left in the page
    for gone in ("resynthesizeClientDemo", "runClientFleetDemo", "buildClientDriverPayload", "_clientSpec", "COND_PARAMS"):
        assert gone not in ui, gone
    assert "applyViewerMode();" in ui and "Precomputed Results Viewer" in ui

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is needed to execute the page's own Run handler")
    proc = subprocess.run(
        [node, str(root / "tests" / "static_demo_harness.js"), str(root / "docs")],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    res = json.loads(proc.stdout)

    # No Run button without a simulator: the command for the current settings is shown in its place
    assert res["run_button_hidden"] is True and res["command_box_hidden"] is False
    assert res["badge"] == "Precomputed Results Viewer"
    assert len(res["presets"]) >= 7
    for preset_id, r in res["presets"].items():
        # Style, traffic, weather, powertrain and seed were all changed, then the Run handler called twice
        assert r["shown_is_the_preset"], preset_id
        assert "--style aggressive" in r["command"] and "--vehicle-type ice" in r["command"] and "--seed 99" in r["command"]
        assert r["command_matches_advanced_panel"], preset_id
    assert "Click Run Simulation" not in res["pin_prompt"] and "cannot simulate" in res["pin_prompt"]


def test_regression_plug_in_cadence_counts_home_plug_ins_and_respects_no_home_charger():
    """A workplace top-up must not reset the home cadence, and a persona without a home charger never charges there."""
    from datetime import datetime

    from drivecycle_gen.models import SoakEventRecord
    from drivecycle_gen.personas import get_persona
    from drivecycle_gen.regions import METRO_DETROIT_NORTH
    from drivecycle_gen.routing import OSMnxRouteProvider
    from drivecycle_gen.scheduler import _decide_cadence_charging, generate_schedule
    from drivecycle_gen.vehicle import build_vehicle_spec

    provider = OSMnxRouteProvider(graph=_build_synthetic_detroit_graph())

    def soaks(persona_name: str, vehicle_type: str, cadence: str, days: int = 8):
        persona = get_persona(persona_name)
        vehicle = build_vehicle_spec(segment="midsize_suv", vehicle_type=vehicle_type, plug_in_cadence=cadence)
        sched = generate_schedule(
            METRO_DETROIT_NORTH, provider, persona=persona_name, days=days, dt_s=1.0, seed=7,
            vehicle=vehicle, start_date=datetime(2026, 4, 6),
        )
        home, work = [], []
        for ev in sched.manifest.events:
            if not isinstance(ev, SoakEventRecord):
                continue
            loc = (ev.ground_truth or {}).get("location_id")
            if loc == persona.home_id and ev.duration_s >= 6 * 3600:
                home.append(ev)
            elif loc == persona.work_id and ev.duration_s >= 5400:
                work.append(ev)
        return home, work

    # A PHEV that tops up at work every day still plugs in at home on its home cadence
    home, work = soaks("nightly_commuter", "phev", "every_day")
    assert sum(ev.plugged_in for ev in work) >= 4, "the scenario needs workplace charging to mean anything"
    later_nights = [ev for ev in home if ev.ground_truth["plug_reason"] != "already_full"]
    assert len(later_nights) >= 6
    assert all(ev.plugged_in for ev in later_nights), [ev.ground_truth["plug_reason"] for ev in later_nights]

    home, work = soaks("nightly_commuter", "phev", "every_3_days")
    plug_days = [ev.start_time.date() for ev in home if ev.plugged_in]
    assert len(plug_days) >= 2, "an every-3-days driver still plugs in at home"
    for a, b in zip(plug_days, plug_days[1:]):
        # The first time the driver comes home three days or more after the last plug-in (a day spent at home has no arrival)
        assert b == min(ev.start_time.date() for ev in home if (ev.start_time.date() - a).days >= 3), plug_days

    # No home charger means no home charging, whatever the vehicle's cadence says
    for persona_name in ("non_plugger", "workplace_plugger"):
        assert get_persona(persona_name).home_charger_kw == 0.0
        home, work = soaks(persona_name, "bev", "every_day", days=6)
        assert home and not any(ev.plugged_in for ev in home), persona_name
        assert all(ev.charger_kw == 0.0 for ev in home)
        if persona_name == "non_plugger":
            assert not any(ev.plugged_in for ev in work), "non_plugger has no workplace charging either"
        else:
            assert sum(ev.plugged_in for ev in work) >= 3, "with no home charger the daily habit moves to work"

    # The decision itself: a home charger of 0 kW on either the persona or the vehicle is 'none'
    persona = get_persona("nightly_commuter")
    no_charger_vehicle = build_vehicle_spec(segment="midsize_suv", vehicle_type="bev", plug_in_cadence="every_day", home_charger_kw=0.0)
    plugged, kw, reason = _decide_cadence_charging(
        loc_id=persona.home_id, soak_start=datetime(2026, 4, 7, 18, 0), soak_dur_s=12 * 3600.0, persona=persona,
        vehicle=no_charger_vehicle, cur_ev_frac=0.5, last_cadence_plug_date=datetime(2026, 4, 1), anchor_charger_kw=0.0, trip_num=3,
    )
    assert (plugged, kw, reason) == (False, 0.0, "no_home_charger")


def test_regression_weather_and_traffic_follow_the_trip_not_the_departure():
    """With 'auto' weather history, snow met mid-trip slows that stretch; fixed-condition trips are unaffected."""
    import math
    from datetime import datetime

    from drivecycle_gen.kinematics import synthesize_drive_cycle
    from drivecycle_gen.models import BottleneckZone, Route, RouteSegment
    from drivecycle_gen.weather import get_temperature_model

    lat0 = 42.0

    def lon_at(km: float) -> float:
        return -85.0 + km / (111.32 * math.cos(math.radians(lat0)))

    def straight_motorway(total_km: int) -> Route:
        segs = [
            RouteSegment(
                length_m=5000.0, speed_limit_mps=31.3, highway_type="motorway",
                start_lat=lat0, start_lon=lon_at(5 * i), end_lat=lat0, end_lon=lon_at(5 * (i + 1)),
            )
            for i in range(total_km // 5)
        ]
        return Route(
            origin_id="a", destination_id="b", region="test", provider="test",
            total_distance_m=total_km * 1000.0, estimated_duration_s=total_km * 1000.0 / 30.0, segments=segs,
        )

    climatology = get_temperature_model("climatology")

    class SnowBelt(type(climatology)):
        """Weather history with snow on the road east of km 100 and dry pavement before it."""

        def condition_at(self, dt, elevation_m=None, lat=None, lon=None):
            return "snow" if lon is not None and lon >= lon_at(100) else "dry"

    snow_belt = SnowBelt.__new__(SnowBelt)
    snow_belt.__dict__.update(climatology.__dict__)

    def drive(temp_model, condition: str, depart: str = "2026-01-13T08:00", bottlenecks=None, traffic="free_flow", km: int = 200):
        cyc = synthesize_drive_cycle(
            route=straight_motorway(km), trip_id="t", start_time=datetime.fromisoformat(depart), dt_out_s=1.0,
            rng=np.random.default_rng(5), temp_model=temp_model, weather_condition=condition,
            bottlenecks=bottlenecks or [], traffic=traffic,
        )
        v = np.asarray(cyc.vel_mps)
        d_km = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(np.asarray(cyc.time_s)))]) / 1000.0

        def mph(lo: float, hi: float) -> float:
            return float(v[(d_km >= lo) & (d_km < hi)].mean()) * 2.23694

        return cyc, mph

    dry, dry_mph = drive(climatology, "dry")
    snow, snow_mph = drive(climatology, "snow")
    mixed, mixed_mph = drive(snow_belt, "auto")

    assert abs(mixed_mph(10, 90) - dry_mph(10, 90)) < 1.0, "the dry start drives like a dry trip"
    assert abs(mixed_mph(110, 190) - snow_mph(110, 190)) < 1.5, "the snowy half drives like a snow trip"
    assert mixed_mph(110, 190) < mixed_mph(10, 90) - 15.0
    assert float(dry.time_s[-1]) + 600.0 < float(mixed.time_s[-1]) < float(snow.time_s[-1]) - 600.0
    assert not mixed.metadata["truncated"]
    assert mixed.metadata["weather_conditions_en_route"] == ["dry", "snow"]

    # A named condition holds for the whole trip even when the model has history that disagrees
    fixed, fixed_mph = drive(snow_belt, "dry")
    assert fixed.metadata["weather_conditions_en_route"] == ["dry"]
    assert np.array_equal(np.asarray(fixed.vel_mps), np.asarray(dry.vel_mps))

    # Congestion at a bottleneck depends on when the vehicle gets there, and the trip's traffic label on where
    # its time went: leaving at 05:30 the pinch at km 220 is met in the morning peak, leaving at 12:00 it is not.
    pinch = [BottleneckZone(
        id="bn", name="AM pinch", lat=lat0, lon=lon_at(220), radius_m=4000.0,
        am_severity=0.9, pm_severity=0.1, midday_severity=0.05, am_peak_bearing_deg=90.0,
    )]
    early, early_mph = drive(climatology, "dry", depart="2026-04-07T05:30", bottlenecks=pinch, traffic=None, km=250)
    noon, noon_mph = drive(climatology, "dry", depart="2026-04-07T12:00", bottlenecks=pinch, traffic=None, km=250)
    assert early_mph(216, 224) < noon_mph(216, 224) - 15.0
    assert len(early.metadata["traffic_profiles_en_route"]) >= 2, early.metadata["traffic_profiles_en_route"]
    assert early.metadata["traffic_profile"] in early.metadata["traffic_profiles_en_route"]


def test_regression_station_search_is_not_cut_off_before_the_nearest(tmp_path: Path, monkeypatch) -> None:
    """Overpass answers in ID order, so a limited result must never be taken for the full list of stations."""
    import math
    import re

    from drivecycle_gen import stations as st_mod

    lat0, lon0 = 47.0, 100.0  # Mongolia: outside the lists in the package, where the search is live

    def element(el_id: int, amenity: str, km_north: float, km_east: float, **tags: str) -> dict:
        return {
            "type": "node", "id": el_id,
            "lat": lat0 + km_north / 111.32,
            "lon": lon0 + km_east / (111.32 * math.cos(math.radians(lat0))),
            "tags": {"amenity": amenity, **tags},
        }

    class FakeOverpass:
        """Answers like the real service: what lies inside the radius, in ID order, cut to the `out` limit."""

        def __init__(self, elements: list[dict]) -> None:
            self.elements = sorted(elements, key=lambda e: e["id"])
            self.queries: list[str] = []

        def post(self, url, data=None, headers=None, timeout=None):
            assert headers and headers.get("User-Agent"), "Overpass turns away requests that do not name the program"
            ql = data["data"]
            self.queries.append(ql)
            limit = re.search(r"out center (\d+);", ql)
            hits: dict[int, dict] = {}
            for amenity, radius, q_lat, q_lon in re.findall(r'\["amenity"="(\w+)"\]\(around:(\d+),([-\d.]+),([-\d.]+)\)', ql):
                for e in self.elements:
                    if e["tags"]["amenity"] == amenity and st_mod._haversine_km(float(q_lat), float(q_lon), e["lat"], e["lon"]) * 1000.0 <= float(radius):
                        hits[e["id"]] = e
            found = [hits[k] for k in sorted(hits)]
            if limit:
                found = found[: int(limit.group(1))]

            class Response:
                def raise_for_status(self) -> None:
                    return None

                def json(self) -> dict:
                    return {"elements": found}

            return Response()

    def nearest(elements: list[dict], kind: str, cache_name: str):
        fake = FakeOverpass(elements)
        monkeypatch.setattr(st_mod.requests, "post", fake.post)
        finder = st_mod.StationFinder(cache_dir=tmp_path / cache_name, use_overpass=True)
        return finder.find_nearest(lat0, lon0, kind=kind, max_radius_km=12.0), fake

    # 400 long-standing fuel stations 2-9 km out, and a new one (highest ID) 20 m from the point
    old_fuel = [element(i, "fuel", 2.0 + 7.0 * (i % 50) / 50.0, -3.0 + 6.0 * (i // 50) / 8.0, name=f"Old {i}") for i in range(1, 401)]
    found, fake = nearest(old_fuel + [element(9000, "fuel", 0.02, 0.0, name="Corner Gas")], "fuel", "c1")
    assert found is not None and found.name == "Corner Gas" and found.detour_km <= 0.05
    assert not any(re.search(r"out center 30;", q) for q in fake.queries)

    # kind='any': the early IDs are all fuel, the nearest station is a charger
    found, _ = nearest(old_fuel + [element(9001, "charging_station", 0.3, 0.0, name="Plaza Charger")], "any", "c2")
    assert found is not None and found.name == "Plaza Charger"

    # DC fast: hundreds of slow chargers close by, the only fast one 5 km out with the newest ID
    slow = [element(i, "charging_station", 0.2 + 2.5 * (i % 40) / 40.0, -1.0 + 2.0 * (i // 40) / 10.0, name=f"L2 {i}") for i in range(1, 401)]
    found, _ = nearest(slow + [element(9002, "charging_station", 5.0, 0.0, name="Fast Hub", **{"socket:ccs:output": "150 kW"})], "ev_dc_fast", "c3")
    assert found is not None and found.name == "Fast Hub" and 4.9 <= found.detour_km <= 5.1

    # Outside cities one request is enough
    found, fake = nearest([element(5, "fuel", 6.0, 0.0, name="Lonely Fuel")], "fuel", "c4")
    assert found is not None and found.name == "Lonely Fuel" and len(fake.queries) == 1


def test_regression_custom_regions_use_the_elevation_their_climate_normals_hold_at() -> None:
    """A custom map route or city fleet in Denver must be as warm as the curated Colorado region, not 9 degC colder."""
    from datetime import datetime

    from drivecycle_gen.models import GeoPoint
    from drivecycle_gen.regions import REGIONS
    from drivecycle_gen.routing import build_dynamic_bbox_region
    from drivecycle_gen.weather import climate_reference_elevation_m, get_corridor_temperature_model, get_temperature_model

    july_3pm = datetime(2026, 7, 14, 15, 0)
    denver = (39.74, -104.99, 1609.0)

    def temp_c(region, mode: str) -> float:
        model = get_temperature_model(
            mode, reference_elevation_m=region.reference_elevation_m, seed=3,
            lat=0.5 * (region.north + region.south), lon=0.5 * (region.east + region.west),
        )
        return model.temperature_at(july_3pm, elevation_m=denver[2], lat=denver[0], lon=denver[1])

    curated = REGIONS["colorado_i70_corridor"]
    custom = build_dynamic_bbox_region([
        GeoPoint(id="a", name="a", lat=39.74, lon=-104.99), GeoPoint(id="b", name="b", lat=39.80, lon=-104.90),
    ])
    assert custom.reference_elevation_m == curated.reference_elevation_m == 1609.0
    for mode in ("climatology", "denver_summer"):
        assert abs(temp_c(custom, mode) - temp_c(curated, mode)) < 0.5, mode

    assert climate_reference_elevation_m(42.33, -83.05) == 195.0   # Detroit
    assert climate_reference_elevation_m(47.61, -122.33) == 50.0   # Seattle

    # A cross-country corridor passes one region reference to every station; Denver's normals must still be
    # lapsed from Denver's own elevation.
    corridor = get_corridor_temperature_model(
        [(42.33, -83.05), (41.26, -95.94), (39.74, -104.99), (36.17, -115.14)],
        mode="climatology", reference_elevation_m=REGIONS["us_cross_country"].reference_elevation_m, seed=3,
    )
    by_zone = {model.name: model.reference_elevation_m for _, _, model in corridor.stations}
    assert by_zone == {"climatology": 195.0, "climatology_denver": 1609.0}, by_zone
    # Denver sits between a Great Lakes and a Front Range station here, so it is blended, but no longer ~9 degC low
    in_denver = corridor.temperature_at(july_3pm, elevation_m=denver[2], lat=denver[0], lon=denver[1])
    assert abs(in_denver - temp_c(curated, "climatology")) < 4.5


def test_regression_cli_stop_and_route_file_inputs_keep_the_users_intent(tmp_path: Path) -> None:
    """Dwell units, anchor spelling and route-file locations are read as written instead of rejected or dropped."""
    import json

    import pytest

    from drivecycle_gen.cli import _parse_dwell_minutes, load_route_file, parse_location, parse_stop_spec
    from drivecycle_gen.regions import METRO_DETROIT_NORTH as region

    for text, minutes in {
        "25": 25.0, "25m": 25.0, "5 min": 5.0, "30 mins": 30.0, "5mins": 5.0, "2hrs": 120.0, "1.5h": 90.0,
        "90s": 1.5, "1h30m": 90.0, "2 hours 15 minutes": 135.0, "0m": 0.0,
    }.items():
        assert _parse_dwell_minutes(text) == pytest.approx(minutes), text
    for text in ("bogus", "5x", "1h30", "m", "inf", "-5m", ""):
        with pytest.raises(ValueError):
            _parse_dwell_minutes(text)

    assert parse_stop_spec("troy_office:30 mins", region).dwell_min == 30.0
    assert parse_stop_spec("troy_office:park", region).mode == "park"
    with pytest.raises(ValueError, match="Unknown stop mode 'bogus'"):
        parse_stop_spec("troy_office:bogus", region)

    # Anchor IDs match whatever the case, padding, or spaces/hyphens for underscores
    home = region.anchors["royal_oak_home"]
    for spelling in (" Royal_Oak_Home ", "ROYAL_OAK_HOME", "royal oak home", "royal-oak-home"):
        assert parse_location(spelling, region, "from") is home, spelling
    with pytest.raises(ValueError, match="Could not parse"):
        parse_location("royal_oak_hom", region, "from")

    def route_file(payload) -> Path:
        path = tmp_path / "route.json"
        path.write_text(payload if isinstance(payload, str) else json.dumps(payload))
        return path

    # A route file may give a location as an anchor, a 'lat,lon' string, a [lat, lon] pair or a {lat, lon} object
    _, orig, stops, dest = load_route_file(route_file({
        "origin": [42.5048, -83.1642],
        "destination": {"lat": 42.6875, "lon": -83.2341, "name": "Office"},
        "stops": ["Troy_Office:5 min", {"location": [42.55, -83.2], "dwell_min": 10}],
    }), "metro_detroit_north")
    assert (orig.lat, orig.lon) == (42.5048, -83.1642)
    assert (dest.lat, dest.lon, dest.name) == (42.6875, -83.2341, "Office")
    assert stops[0].point is region.anchors["troy_office"] and stops[0].dwell_min == 5.0
    assert (stops[1].point.lat, stops[1].point.lon, stops[1].dwell_min) == (42.55, -83.2, 10.0)

    with pytest.raises(ValueError, match="missing required field.*origin"):
        load_route_file(route_file({"destination": "auburn_hills_office"}), "metro_detroit_north")
    with pytest.raises(ValueError, match="route.json is not valid JSON"):
        load_route_file(route_file('{"origin": "royal_oak_home", '), "metro_detroit_north")
    with pytest.raises(ValueError, match="Invalid origin"):
        load_route_file(route_file({"origin": [42.5, -83.1, 7], "destination": "auburn_hills_office"}), "metro_detroit_north")
    with pytest.raises(ValueError, match="Out-of-range"):
        load_route_file(route_file({"origin": [91, 181], "destination": "auburn_hills_office"}), "metro_detroit_north")


def test_regression_cli_says_when_it_drops_or_replaces_something(tmp_path: Path, capsys) -> None:
    """Stale fleet folders, ignored vehicle flags, weather fallbacks and missing basemaps are reported, not silent."""
    import argparse
    import warnings

    import pytest

    from drivecycle_gen import cli
    from drivecycle_gen.elevation import ElevationFallbackWarning, MetroDetroitTerrainProvider
    from drivecycle_gen.map_view import extract_vector_basemap
    from drivecycle_gen.regions import METRO_DETROIT_NORTH
    from drivecycle_gen.routing import OSMnxRouteProvider

    # A smaller fleet must not be written next to an earlier run's extra drivers
    out = tmp_path / "fleet"
    for name in ("driver_001", "driver_002", "driver_003"):
        (out / name).mkdir(parents=True)
        (out / name / "schedule.json").write_text("{}")
    (out / "notes").mkdir()
    (out / "driver_notes.txt").write_text("mine")
    with pytest.raises(ValueError, match=r"2 driver folder\(s\).*driver_002, driver_003.*--clean"):
        cli._check_fleet_out_dir(out, ["driver_001"], clean=False)
    assert (out / "driver_003" / "schedule.json").exists(), "a refused run deletes nothing"
    cli._check_fleet_out_dir(out, ["driver_001", "driver_002", "driver_003"], clean=False)  # same fleet size: fine
    cli._check_fleet_out_dir(out, ["driver_001"], clean=True)
    assert sorted(p.name for p in out.iterdir()) == ["driver_001", "driver_notes.txt", "notes"]
    assert "Removed 2 driver folder(s)" in capsys.readouterr().err
    assert cli.main(["fleet", "--drivers", "0", "--out", str(out)]) == 2  # still validated before anything is touched
    capsys.readouterr()

    # Vehicle flags that cannot apply to the chosen type are pointed out
    cli._warn_ignored_vehicle_flags(argparse.Namespace(vehicle_type="ice", ev_range_mi=300.0, plug_in="every_day", fuel_range_mi=400.0))
    err = capsys.readouterr().err
    assert "--ev-range-mi" in err and "--plug-in" in err and "--fuel-range-mi" not in err
    cli._warn_ignored_vehicle_flags(argparse.Namespace(vehicle_type="bev", ev_range_mi=300.0, plug_in="every_day", fuel_range_mi=400.0))
    err = capsys.readouterr().err
    assert "--fuel-range-mi" in err and "--ev-range-mi" not in err
    cli._warn_ignored_vehicle_flags(argparse.Namespace(vehicle_type=None, ev_range_mi=300.0, plug_in=None, fuel_range_mi=None))
    assert capsys.readouterr().err == ""

    # A weather fallback is said out loud as well as recorded
    cli._warn_weather_fallback({"weather": "climatology", "weather_requested": "historical", "weather_fallback_used": True})
    assert "'historical' could not be fetched" in capsys.readouterr().err
    cli._warn_weather_fallback({"weather": "nasa_power", "weather_requested": "historical", "weather_fallback_used": False})
    assert capsys.readouterr().err == ""

    # The analytic terrain model describes Metro Detroit only
    terrain = MetroDetroitTerrainProvider()
    detroit = [(42.50, -83.16), (42.68, -83.23)]
    colorado = [(39.74, -105.51), (39.70, -105.70)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        inside = terrain.get_elevations(detroit, reference_elevation_m=195.0)
    assert inside[1] - inside[0] > 20.0, "inside Metro Detroit the modelled climb is kept"
    with pytest.warns(ElevationFallbackWarning, match="only covers Metro Detroit.*1609 m"):
        outside = terrain.get_elevations(colorado, reference_elevation_m=1609.0)
    assert list(outside) == [1609.0, 1609.0]

    # map-view without a cached street graph and without a network still writes a viewer, and says what is missing
    class OfflineProvider(OSMnxRouteProvider):
        def ensure_graph(self, region):
            raise ConnectionError("no network")

    cache = tmp_path / "cache"
    with pytest.warns(UserWarning, match="Could not load the street map"):
        basemap = extract_vector_basemap(METRO_DETROIT_NORTH, cache_dir=cache, provider=OfflineProvider(cache_dir=cache), allow_download=True)
    assert basemap["layers"] == {"0": [], "1": [], "2": [], "3": []} and len(basemap["anchors"]) == len(METRO_DETROIT_NORTH.anchors)
    assert not (cache / "metro_detroit_north_basemap.json").exists(), "the stand-in basemap is not cached"


def test_regression_historical_weather_is_continuous_over_new_year(tmp_path: Path, monkeypatch) -> None:
    """A run over New Year reads two consecutive archive years, with no step at midnight on 1 January."""
    import math
    from datetime import timedelta

    import drivecycle_gen.weather as weather_mod

    requested: list[tuple[str, str]] = []

    class Response:
        def __init__(self, payload):
            self.payload = payload

        def raise_for_status(self):
            pass

        def json(self):
            return self.payload

    def fake_nasa(url, params=None, timeout=None):
        requested.append((params["start"], params["end"]))
        hour = datetime.strptime(params["start"], "%Y%m%d")
        last = datetime.strptime(params["end"], "%Y%m%d") + timedelta(hours=23)
        t2m, flat = {}, {}
        while hour <= last:
            key = hour.strftime("%Y%m%d%H")
            # Smooth within a year and 10 degC apart between years, so reading the wrong year shows
            t2m[key] = (hour.year - 2024) * 10.0 + 3.0 * math.sin(2.0 * math.pi * (hour.hour - 9) / 24.0)
            flat[key] = 2.0
            hour += timedelta(hours=1)
        params_out = {"T2M": t2m, "PRECTOTCORR": dict.fromkeys(t2m, 0.0), "ALLSKY_SFC_SW_DWN": flat, "WS10M": flat, "WD10M": flat}
        return Response({"geometry": {"coordinates": [0, 0, 200.0]}, "properties": {"parameter": params_out}})

    monkeypatch.setattr(weather_mod.requests, "get", fake_nasa)

    def series(start: datetime, hours: int, prefetch: bool, cache: str):
        weather_mod._NASA_MEM_CACHE.clear()
        requested.clear()
        provider = weather_mod.NasaPowerWeatherProvider(42.5, -83.1, cache_dir=tmp_path / cache)
        if prefetch:
            provider.prefetch_window(start, start + timedelta(hours=hours))
        times = [start + timedelta(minutes=10 * i) for i in range(hours * 6)]
        temps = np.array([provider.temperature_at(t) for t in times])
        assert not provider.used_fallback
        return temps, list(requested)

    # A week over New Year 2026/27 (beyond the archive): Dec reads 2023 and Jan reads 2024, in one request
    temps, calls = series(datetime(2026, 12, 29, 8), 7 * 24, prefetch=True, cache="a")
    assert calls == [("20231229", "20240106")], calls
    assert float(np.max(np.abs(np.diff(temps)))) < 2.0, "temperature steps at New Year midnight"
    assert temps[0] < -5.0 < 5.0 > temps[-1] > -5.0, "December is the year before January"

    # The same dates inside the archive are read as themselves
    _, calls = series(datetime(2023, 12, 29, 8), 7 * 24, prefetch=True, cache="b")
    assert calls == [("20231229", "20240106")], calls

    # Without a prefetch both sides reuse one archive year: no request past the archive, and a ramp, not a step
    temps, calls = series(datetime(2026, 12, 31, 20), 8, prefetch=False, cache="c")
    assert all(start[:4] == "2024" and end[:4] == "2024" for start, end in calls), calls
    assert float(np.max(np.abs(np.diff(temps)))) < 1.0

    # A run within one year is unchanged: it reads `historical_year`
    _, calls = series(datetime(2026, 3, 1, 8), 3 * 24, prefetch=True, cache="d")
    assert calls == [("20240301", "20240305")], calls


def test_regression_validate_tolerance_follows_the_time_step() -> None:
    """The vel/accel consistency check accepts a valid 2 s cycle and still catches a wrong accel channel at 20 Hz."""
    from drivecycle_gen.models import DriveCycle

    def cycle(dt: float, accel_scale: float = 1.0, accel_offset: float = 0.0) -> DriveCycle:
        t_fine = np.arange(0.0, 600.0 + 1e-9, 0.01)
        # Stop-and-go speed profile with ~1.9 m/s2 peaks, sampled exactly: accel is the true derivative
        v_fine = 12.0 * (1.0 - np.cos(2.0 * np.pi * t_fine / 40.0)) * 0.5
        a_fine = 12.0 * 0.5 * (2.0 * np.pi / 40.0) * np.sin(2.0 * np.pi * t_fine / 40.0)
        t = np.arange(0.0, 600.0 + 1e-9, dt)
        v = np.interp(t, t_fine, v_fine)
        a = np.interp(t, t_fine, a_fine) * accel_scale + accel_offset
        return DriveCycle(trip_id="v", time_s=t, vel_mps=v, accel_mps2=a, grade_pct=np.zeros(len(t)), ambient_temp_c=np.full(len(t), 20.0), dt_s=dt)

    for dt in (0.05, 0.5, 1.0, 2.0):
        assert cycle(dt).validate() == [], dt

    # A valid cycle whose sampled accel drifts 1.6 m/s from velocity at a 2 s step (as real trips do) is accepted
    drifting = cycle(2.0, accel_offset=0.0027)
    drift = float(np.max(np.abs(drifting.vel_mps[0] + np.cumsum(0.5 * (drifting.accel_mps2[:-1] + drifting.accel_mps2[1:]) * 2.0) - drifting.vel_mps[1:])))
    assert 1.5 < drift < 2.4 and drifting.validate() == []

    # At 20 Hz the same 1.6 m/s drift, or an accel channel 5% off, is an error (both passed the old 1.5 m/s limit)
    assert any("kinematic mismatch" in e for e in cycle(0.05, accel_offset=0.0027).validate())
    assert any("kinematic mismatch" in e for e in cycle(0.05, accel_scale=1.05).validate())
    assert cycle(0.05, accel_scale=1.05).validate(max_kinematic_err_mps=1.5) == []


def test_regression_weekly_schedule_whole_days_labels_progress_and_habit_shift() -> None:
    """A schedule covers whole days, labels events by the day they start, reports real progress, and shifts habits."""
    from datetime import timedelta

    from drivecycle_gen.progress import ProgressReporter, activate_progress
    from drivecycle_gen.vehicle import build_vehicle_spec

    prov = OSMnxRouteProvider(graph=_build_synthetic_detroit_graph())

    def trips_of(generated):
        return [e for e in generated.manifest.events if isinstance(e, TripEventRecord)]

    # A time of day in the start date does not shift every persona clock (commutes left at 17:30 and 02:45)
    marks: list[float] = []
    with activate_progress(ProgressReporter(on_update=lambda pct, _stage: marks.append(pct))):
        midnight = generate_schedule(METRO_DETROIT_NORTH, prov, "nightly_commuter", days=3, start_date=datetime(2026, 4, 6), dt_s=1.0, seed=5, snap_stations=False)
    shifted = generate_schedule(METRO_DETROIT_NORTH, prov, "nightly_commuter", days=3, start_date=datetime(2026, 4, 6, 9, 30), dt_s=1.0, seed=5, snap_stations=False)
    assert shifted.manifest.start_time == datetime(2026, 4, 6)
    assert [(t.start_time, t.ground_truth["purpose"]) for t in trips_of(shifted)] == [(t.start_time, t.ground_truth["purpose"]) for t in trips_of(midnight)]
    assert 6 <= trips_of(midnight)[0].start_time.hour <= 9

    # Progress is shared out over the trips instead of each one running the bar to 100%
    assert len(trips_of(midnight)) >= 5 and marks[-1] == 100.0
    assert sum(pct < 90.0 for pct in marks) > 0.6 * len(marks), "the bar reached 100% after the first trip"

    # Every event is labelled with the day it starts on, and nothing starts after the last day ends
    end = midnight.manifest.start_time + timedelta(days=3)
    overnight = 0
    for ev in midnight.manifest.events:
        assert ev.day_index == (ev.start_time.date() - midnight.manifest.start_time.date()).days
        assert ev.start_time < end
        if isinstance(ev, TripEventRecord):
            assert ev.trip_id.startswith(f"d{ev.day_index + 1:02d}_")
        elif ev.end_time.date() > ev.start_time.date():
            overnight += 1
    assert overnight >= 3, "overnight soaks were labelled with the following day"

    # Habit shift with an explicit vehicle: the unplugged days really are unplugged
    phev = build_vehicle_spec("midsize_suv", "phev")
    calm = get_driving_style("calm")
    habit = generate_schedule(METRO_DETROIT_NORTH, prov, "habit_shift", days=9, dt_s=2.0, seed=4, snap_stations=False, vehicle=phev, driving_style_override=calm, style_is_baseline=True)
    home_soaks = [
        e for e in habit.manifest.events
        if isinstance(e, SoakEventRecord) and e.ground_truth["location_id"] == "royal_oak_home" and e.duration_s > 3600.0
    ]
    in_shift = [s for s in home_soaks if s.ground_truth["in_habit_shift"]]
    normal = [s for s in home_soaks if not s.ground_truth["in_habit_shift"]]
    assert len(in_shift) >= 2 and not any(s.plugged_in for s in in_shift)
    assert {s.ground_truth["plug_reason"] for s in in_shift} == {"habit_shift_unplugged"}
    assert sum(s.plugged_in for s in normal) >= 3

    # A baseline style (what a fleet samples per driver) shifts with the persona; a fixed override does not
    def styles(generated, shift: bool) -> set[str]:
        return {t.ground_truth["driving_style"] for t in trips_of(generated) if t.ground_truth["in_habit_shift"] is shift}

    assert styles(habit, False) == {"calm"} and styles(habit, True) == {"aggressive"}
    fixed = generate_schedule(METRO_DETROIT_NORTH, prov, "habit_shift", days=9, dt_s=2.0, seed=4, snap_stations=False, vehicle=phev, driving_style_override=calm)
    assert styles(fixed, False) == styles(fixed, True) == {"calm"}


def test_regression_road_trip_hotel_checkout_manual_stop_snapped_stop_and_warm_legs(tmp_path: Path, monkeypatch) -> None:
    """Hotel stays end in the morning, explicit stops stay as asked, and legs start where and how the last one ended."""
    import drivecycle_gen.scheduler as scheduler_mod
    import drivecycle_gen.stations as stations_mod
    from drivecycle_gen.models import WaypointStop
    from drivecycle_gen.vehicle import build_vehicle_spec

    ice = build_vehicle_spec("midsize_suv", "ice")
    common = dict(vehicle=ice, use_overpass=False, dt_s=2.0, seed=83, cache_dir=str(tmp_path / "cache"))
    summer = datetime(2026, 7, 11, 8, 30)

    # 1. A 3-hour daily cap puts the driver in a hotel before noon. They leave the next morning, every day,
    #    not 13 hours later at midnight with each check-out drifting further into the night.
    prov = _straight_corridor_provider(tmp_path, 16)
    capped = generate_road_trip([_corridor_pt(0, "start"), _corridor_pt(16, "end")], GREAT_LAKES_CORRIDOR, prov, start_time=summer, max_daily_drive_hours=3.0, **common)
    hotels = [s for s in _road_trip_events(capped)[1] if s.stop_type == "hotel"]
    assert len(hotels) >= 2
    for stay in hotels:
        assert stay.end_time.date() > stay.start_time.date() and 7 <= stay.end_time.hour <= 8, (stay.start_time, stay.end_time)
        assert stay.duration_s >= 8.5 * 3600.0

    # 2. A manual 10-minute 'park' reached after the cap stays a 10-minute park (it became a 10-minute "hotel"
    #    that also refuelled the car)
    prov12 = _straight_corridor_provider(tmp_path, 12)
    viewpoint = WaypointStop(point=_corridor_pt(6, "viewpoint"), dwell_min=10.0, mode="park")
    parked = generate_road_trip([_corridor_pt(0, "start"), viewpoint, _corridor_pt(8, "end")], GREAT_LAKES_CORRIDOR, prov12, start_time=summer, max_daily_drive_hours=2.0, auto_vehicle_stops=False, **common)
    (stop,) = _road_trip_events(parked)[1]
    assert (stop.stop_type, stop.refueled, stop.plugged_in, stop.duration_s) == ("park", False, False, 600.0)
    # A stop the user left open is still the one that becomes the overnight stay
    open_stop = WaypointStop(point=_corridor_pt(6, "motel"))
    slept = generate_road_trip([_corridor_pt(0, "start"), open_stop, _corridor_pt(8, "end")], GREAT_LAKES_CORRIDOR, prov12, start_time=summer, max_daily_drive_hours=2.0, auto_vehicle_stops=False, **common)
    assert [s.stop_type for s in _road_trip_events(slept)[1]] == ["hotel"]

    # 3. A leg driven straight on from the last one in January does not start cold-soaked
    winter = generate_road_trip([_corridor_pt(0, "start"), _corridor_pt(2, "mid"), _corridor_pt(4, "end")], GREAT_LAKES_CORRIDOR, prov12, start_time=datetime(2026, 1, 15, 8, 30), weather="detroit_winter", stop_dwell_min=0.0, auto_vehicle_stops=False, **common)
    legs, stops = _road_trip_events(winter)
    assert stops == [] and [leg.ground_truth["cold_soak_active"] for leg in legs] == [True, False]

    # 4. With snapped stops the next leg leaves from the station the vehicle is parked at
    class SnappingFinder(stations_mod.StationFinder):
        def snap_waypoint(self, point, kind="both", max_radius_km=15.0, **kw):
            station = stations_mod.StationRecord(id="st_snap", name="Snap Fuel", lat=point.lat, lon=point.lon - 0.132, station_type="fuel", source="curated", detour_km=11.0)
            return station.to_geopoint(), station

    monkeypatch.setattr(scheduler_mod, "StationFinder", SnappingFinder)
    fuel_stop = WaypointStop(point=_corridor_pt(4, "fuelstop"), mode="refuel")
    snapped = generate_road_trip([_corridor_pt(0, "start"), fuel_stop, _corridor_pt(8, "end")], GREAT_LAKES_CORRIDOR, prov12, start_time=summer, snap_stops=True, auto_vehicle_stops=False, **common)
    legs, (stop,) = _road_trip_events(snapped)
    assert legs[0].ground_truth["destination_id"] == stop.ground_truth["location_id"] == legs[1].ground_truth["origin_id"]
    assert stop.ground_truth["location_id"] != "fuelstop"


def test_regression_stitched_cycle_carries_all_signals_and_real_time() -> None:
    """The stitched full cycle has every signal, the soak's real temperatures, time-weighted metrics and clean joins."""
    from datetime import timedelta

    from drivecycle_gen.export import export_cycle_csv_bytes, stitch_continuous_cycle
    from drivecycle_gen.vehicle import build_vehicle_spec
    from drivecycle_gen.weather import get_temperature_model

    prov = OSMnxRouteProvider(graph=_build_synthetic_detroit_graph())
    phev = build_vehicle_spec("midsize_suv", "phev")
    generated = generate_schedule(METRO_DETROIT_NORTH, prov, "nightly_commuter", days=3, dt_s=0.5, seed=5, snap_stations=False, vehicle=phev, season="detroit_winter")
    stitched = stitch_continuous_cycle(generated)
    n = len(stitched.time_s)
    assert stitched.validate() == []

    # Every signal of the contract is there, and consistent
    for name in ("ev_range_rem_mi", "fuel_range_rem_mi", "crosswind_mps", "lat", "lon", "est_range_mi", "energy_pct"):
        channel = getattr(stitched, name)
        assert channel is not None and len(channel) == n and np.all(np.isfinite(channel)), name
    assert float(np.max(np.abs(stitched.ev_range_rem_mi + stitched.fuel_range_rem_mi - stitched.est_range_mi))) < 0.6
    assert float(np.ptp(stitched.ev_range_rem_mi)) > 5.0, "electric range is used on trips and restored by charging"
    assert 42.0 < float(stitched.lat.min()) <= float(stitched.lat.max()) < 43.0
    header, *rows = export_cycle_csv_bytes(stitched).decode().splitlines()
    assert header.endswith(",est_range_mi,energy_pct,ev_range_rem_mi,fuel_range_rem_mi")

    # No two samples share an instant at a trip/soak join, in the data or as printed
    assert float(np.min(np.diff(stitched.time_s))) >= 0.002
    stamps = [row.split(",", 1)[0] for row in rows]
    assert len(set(stamps)) == len(stamps)

    # A long soak follows the day/night cycle (it was a straight line between its two ends, up to 7 degC off)
    soaks = [e for e in generated.manifest.events if isinstance(e, SoakEventRecord)]
    longest = max(soaks, key=lambda e: e.duration_s)
    assert longest.duration_s > 10 * 3600.0 and len(longest.ground_truth["ambient_profile_c"]) >= 20
    offset = (longest.start_time - generated.manifest.start_time).total_seconds()
    in_soak = (stitched.time_s >= offset) & (stitched.time_s <= offset + longest.duration_s)
    model = get_temperature_model("detroit_winter", seed=5, reference_elevation_m=METRO_DETROIT_NORTH.reference_elevation_m, lat=42.5, lon=-83.1)
    truth = np.array([
        model.temperature_at(generated.manifest.start_time + timedelta(seconds=float(t)), elevation_m=longest.ground_truth["elevation_m"], lat=42.5, lon=-83.1)
        for t in stitched.time_s[in_soak]
    ])
    line = np.linspace(longest.ambient_temp_start_c, longest.ambient_temp_end_c, int(in_soak.sum()))
    assert float(np.max(np.abs(truth - line))) > 3.0, "this soak has a real swing a straight line misses"
    assert float(np.max(np.abs(stitched.ambient_temp_c[in_soak] - truth))) < 1.0

    # Metrics weigh each sample by the time it stands for: three days are almost all parked
    steps = np.diff(stitched.time_s)
    parked_share = float(np.sum(steps[stitched.vel_mps[1:] < 0.25]) / np.sum(steps))
    assert parked_share > 0.9
    assert abs(stitched.summary_metrics()["idle_share"] - parked_share) < 0.01
    # A uniform trip cycle is untouched by that
    trip = next(iter(generated.cycles.values()))
    assert trip.summary_metrics()["idle_share"] == round(float(np.mean(trip.vel_mps < 0.25)), 4)


def test_regression_fleet_towing_template_zip_paths_and_worker_failures() -> None:
    """Towing does not reshuffle the fleet, a custom vehicle keeps its fields, and pool failures are handled once."""
    import io
    import json
    import multiprocessing
    import time
    import zipfile
    from concurrent.futures import ProcessPoolExecutor

    import pytest

    from drivecycle_gen.export import export_fleet_zip_bytes
    from drivecycle_gen.progress import ProgressReporter, activate_progress
    from drivecycle_gen.vehicle import build_vehicle_spec

    prov = OSMnxRouteProvider(graph=_build_synthetic_detroit_graph())
    fleet_args = dict(n_drivers=6, days=1, dt_s=2.0, seed=11, workers=1)

    def drivers(fleet):
        return [(d["persona"], d["driving_style"], d["seed"]) for d in fleet.fleet_manifest["drivers"]]

    # The same seed is the same fleet whatever the towing share (0.0 and 1e-9 used to give different drivers)
    plain = generate_fleet(METRO_DETROIT_NORTH, prov, **fleet_args)
    towing = generate_fleet(METRO_DETROIT_NORTH, prov, towing_share=0.5, **fleet_args)
    assert drivers(plain) == drivers(towing)
    assert plain.fleet_manifest["tier_counts"] == towing.fleet_manifest["tier_counts"]
    loads = [d["grade_load_factor"] for d in towing.fleet_manifest["drivers"]]
    assert {d["grade_load_factor"] for d in plain.fleet_manifest["drivers"]} == {1.0}
    assert 0 < sum(load > 1.0 for load in loads) < len(loads)
    # Raising the share only adds towing drivers
    all_tow = generate_fleet(METRO_DETROIT_NORTH, prov, towing_share=1.0, **fleet_args)
    assert all(b == a for a, b in zip(loads, [d["grade_load_factor"] for d in all_tow.fleet_manifest["drivers"]]) if a > 1.0)

    # A custom vehicle keeps what the user set, with the driver-to-driver spread on top
    stock = build_vehicle_spec("midsize_suv", "bev")
    custom = stock.model_copy(update={"usable_ev_kwh": 131.0, "etw_lbs": 7000.0, "home_charger_kw": 11.5, "regen_power_cap_kw": 90.0})
    custom_fleet = generate_fleet(METRO_DETROIT_NORTH, prov, vehicle=custom, plug_in_mix={"every_day": 1.0}, **fleet_args)
    specs = [s.manifest.ground_truth["vehicle"] for s in custom_fleet.schedules.values()]
    assert all(6300.0 < v["etw_lbs"] < 7700.0 for v in specs), [v["etw_lbs"] for v in specs]
    assert all(105.0 < v["usable_ev_kwh"] < 150.0 for v in specs), [v["usable_ev_kwh"] for v in specs]
    assert len({v["etw_lbs"] for v in specs}) > 1
    assert {v["home_charger_kw"] for v in specs} == {11.5} and {v["regen_power_cap_kw"] for v in specs} == {90.0}
    # A vehicle straight from the builder is sampled exactly as before
    stock_fleet = generate_fleet(METRO_DETROIT_NORTH, prov, vehicle=stock, plug_in_mix={"every_day": 1.0}, **fleet_args)
    stock_specs = [s.manifest.ground_truth["vehicle"] for s in stock_fleet.schedules.values()]
    assert all(v["etw_lbs"] < 6000.0 and v["home_charger_kw"] in (1.4, 7.2) for v in stock_specs)

    # The manifest inside the ZIP points at files that are in the ZIP
    archive = zipfile.ZipFile(io.BytesIO(export_fleet_zip_bytes(stock_fleet, formats=("csv",))))
    zip_manifest = json.loads(archive.read("fleet_manifest.json"))
    assert all(d["schedule_path"] in archive.namelist() for d in zip_manifest["drivers"])
    assert stock_fleet.fleet_manifest["drivers"][0]["schedule_path"] == "driver_001/schedule.json", "the on-disk layout is unchanged"

    # A driver whose simulation fails in a worker fails the fleet once, with its own error. It used to be
    # swallowed and the whole fleet run again on one core, only to hit the same error later.
    stages: list[str] = []
    with activate_progress(ProgressReporter(on_update=lambda _pct, stage: stages.append(stage))):
        with pytest.raises(KeyError, match="Unknown weather condition"):
            generate_fleet(METRO_DETROIT_NORTH, prov, n_drivers=4, days=1, dt_s=2.0, seed=11, workers=2, weather_condition="no_such_weather")
    assert any("CPU cores" in stage for stage in stages), "the fleet ran in worker processes"
    assert not any("Simulating fleet driver" in stage for stage in stages), "the fleet was re-run on one core"

    from drivecycle_gen.scheduler import _stop_fleet_workers

    pool = ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn"))
    try:
        # Stopping the pool ends workers that are mid-task instead of waiting for them
        for _ in range(2):
            pool.submit(time.sleep, 120)
        time.sleep(0.5)
        procs = list(pool._processes.values())
        assert procs and all(p.is_alive() for p in procs)
        _stop_fleet_workers(pool)
        # Asked repeatedly: the pool's own thread waits on the same processes, and while it collects one that
        # has exited, is_alive() briefly answers True (and join() returns early)
        deadline = time.monotonic() + 10.0
        while any(p.is_alive() for p in procs) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not any(p.is_alive() for p in procs)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


class _FakeHttp:
    """Minimal stand-in for a `requests` response."""

    def __init__(self, status: int, payload=None, headers: dict | None = None) -> None:
        self.status_code = status
        self.ok = status < 400
        self._payload = payload
        self.headers = headers or {}

    def json(self):
        if self._payload is None:
            raise ValueError("not JSON")
        return self._payload


def test_regression_odd_speed_tags_unreachable_points_and_osrm_errors(tmp_path: Path, monkeypatch) -> None:
    """Bad maxspeed tags get the class default, and a route that cannot be found says so in plain words."""
    import pytest

    import drivecycle_gen.routing as routing_mod
    from drivecycle_gen.routing import NoRouteError, OSRMRouteProvider

    # Speed tags that are not a usable speed fall back to the road class (primary: 45 mph)
    default = 45.0 * 0.44704
    for tag in ("0", "walk", True, "none", "signals", "-5", "999", None, "", "DE:urban"):
        assert parse_maxspeed_mps(tag, "primary") == default, tag
    assert abs(parse_maxspeed_mps("50 km/h", "primary") - 50 / 3.6) < 1e-9
    assert abs(parse_maxspeed_mps(["25 mph", "35 mph"], "primary") - 25 * 0.44704) < 1e-9
    assert abs(parse_maxspeed_mps("walk;30 mph", "primary") - 30 * 0.44704) < 1e-9
    assert abs(parse_maxspeed_mps(40, "primary") - 40 / 3.6) < 1e-9

    def line_graph(maxspeed) -> nx.MultiDiGraph:
        G = nx.MultiDiGraph()
        for i in range(4):
            G.add_node(i, y=42.50 + 0.01 * i, x=-83.10)
        for u, v in ((0, 1), (1, 2), (2, 3)):
            G.add_edge(u, v, length=1100.0, highway="primary", maxspeed=maxspeed, name="Main")
            G.add_edge(v, u, length=1100.0, highway="primary", maxspeed=maxspeed, name="Main")
        # A second piece of road with no link to the first
        G.add_node(10, y=42.60, x=-83.10)
        G.add_node(11, y=42.61, x=-83.10)
        G.add_edge(10, 11, length=1100.0, highway="primary", name="Island Rd")
        G.add_edge(11, 10, length=1100.0, highway="primary", name="Island Rd")
        return G

    a = GeoPoint(id="a", name="Start", lat=42.50, lon=-83.10)
    b = GeoPoint(id="b", name="End", lat=42.53, lon=-83.10)
    island = GeoPoint(id="island", name="Island", lat=42.61, lon=-83.10)
    # maxspeed="0" used to fail route construction with a pydantic error
    route = OSMnxRouteProvider(graph=line_graph("0")).route(a, b, METRO_DETROIT_NORTH)
    assert {round(seg.speed_limit_mps, 4) for seg in route.segments} == {round(default, 4)}
    # An unreachable destination used to leak networkx.NetworkXNoPath ("No path between 0 and 11")
    for penalties in (True, False):
        prov = OSMnxRouteProvider(graph=line_graph("35 mph"), use_turn_and_signal_penalties=penalties)
        with pytest.raises(NoRouteError, match="No drivable route from 'Start' .* to 'Island' .* not connected"):
            prov.route(a, island, METRO_DETROIT_NORTH)
    assert issubclass(NoRouteError, ValueError), "reported as a problem with the input, not a crash"

    # OSRM: the error body is read before the HTTP status, a busy server is retried, HTML is not parsed as JSON
    answers: list[_FakeHttp] = []
    asked: list[str] = []

    def fake_get(url, **kwargs):
        asked.append(url)
        return answers.pop(0)

    waits: list[float] = []
    monkeypatch.setattr(routing_mod.requests, "get", fake_get)
    monkeypatch.setattr(routing_mod, "sleep_or_cancel", lambda s: waits.append(float(s)))
    osrm = OSRMRouteProvider(cache_dir=tmp_path / "cache")

    answers[:] = [_FakeHttp(400, {"code": "NoRoute", "message": "Impossible route between points"})]
    with pytest.raises(NoRouteError, match="No drivable route from 'Start' .* Impossible route between points"):
        osrm._fetch_osrm_json([a, b])
    answers[:] = [_FakeHttp(200, None)]  # an HTML error page served with status 200
    with pytest.raises(RuntimeError, match="HTTP 200 without a route"):
        osrm._fetch_osrm_json([a, b])
    answers[:] = [_FakeHttp(429, None)] * 3
    with pytest.raises(RuntimeError, match="rate limited"):
        osrm._fetch_osrm_json([a, b])
    assert len(waits) == 2 and not list(osrm.cache_dir.glob("*.json")), "failures are retried, and never cached"

    good = {"code": "Ok", "routes": [{"legs": []}]}
    answers[:] = [_FakeHttp(429, {"message": "Too Many Requests"}, {"Retry-After": "7"}), _FakeHttp(200, good)]
    waits.clear()
    assert osrm._fetch_osrm_json([a, b]) == good and waits == [7.0]
    (cache_file,) = osrm.cache_dir.glob("osrm_*.json")
    asked.clear()
    assert osrm._fetch_osrm_json([a, b]) == good and asked == [], "the answer is served from the cache"

    # A cache file cut short by an interrupted run is fetched again instead of failing every later call
    cache_file.write_text(cache_file.read_text()[:9])
    answers[:] = [_FakeHttp(200, good)]
    assert osrm._fetch_osrm_json([a, b]) == good and len(asked) == 1
    assert json_loads_file(cache_file) == good


def json_loads_file(path: Path):
    import json

    return json.loads(path.read_text())


def test_regression_cache_files_recover_and_offline_search_is_not_kept(tmp_path: Path, monkeypatch) -> None:
    """Cache files are written whole or not at all, a damaged one is refetched, and offline answers are not stored."""
    import requests

    import drivecycle_gen.geocoding as geocoding_mod
    from drivecycle_gen.cachefile import read_json_cache, write_json_cache
    from drivecycle_gen.elevation import OpenTopoDataProvider
    from drivecycle_gen.map_view import extract_vector_basemap

    # The helper: nothing is left behind by a failed write, and an unreadable file reads as "not cached"
    target = tmp_path / "c" / "data.json"
    write_json_cache(target, {"a": 1})
    assert read_json_cache(target) == {"a": 1}
    try:
        write_json_cache(target, {"a": {1, 2}})  # a set cannot be written as JSON
    except TypeError:
        pass
    assert read_json_cache(target) == {"a": 1} and [f.name for f in target.parent.iterdir()] == ["data.json"]
    target.write_text('{"a": [1, 2')
    assert read_json_cache(target) is None and not target.exists()
    assert read_json_cache(tmp_path / "c" / "missing.json") is None

    # Elevation: a truncated file used to raise JSONDecodeError on every later lookup
    coords = [(40.0 + 0.001 * i, -105.0) for i in range(6)]
    calls, _ = _patch_elevation_service(monkeypatch, lambda ds, n, k: _dem_ok(ds, n))
    dem = OpenTopoDataProvider(cache_dir=tmp_path / "elev", min_request_interval_s=0.0)
    first = dem.get_elevations(coords)
    (elev_file,) = (tmp_path / "elev").rglob("*.json")
    elev_file.write_text(elev_file.read_text()[:15])
    assert list(dem.get_elevations(coords)) == list(first) and len(calls) == 2
    assert list(dem.get_elevations(coords)) == list(first) and len(calls) == 2, "and it is cached again"

    # Basemap: the same for the map viewer's cached background
    bm_cache = tmp_path / "bm"
    bm_cache.mkdir()
    (bm_cache / "metro_detroit_north_basemap.json").write_text('{"region": "metro_detr')
    basemap = extract_vector_basemap(METRO_DETROIT_NORTH, cache_dir=bm_cache, provider=OSMnxRouteProvider(graph=_build_synthetic_detroit_graph()))
    assert sum(len(v) for v in basemap["layers"].values()) > 0
    assert json_loads_file(bm_cache / "metro_detroit_north_basemap.json") == basemap

    # Geocoder: built-in anchors offered while offline used to be stored for good, hiding real results later
    def offline(*args, **kwargs):
        raise requests.exceptions.ConnectionError("offline")

    monkeypatch.setattr(geocoding_mod.requests, "get", offline)
    while_offline = geocoding_mod.geocode_search("troy", cache_dir=tmp_path / "geo", limit=5)
    assert while_offline and {r["source"] for r in while_offline} == {"anchor"}
    assert not list((tmp_path / "geo").rglob("search_*.json"))

    feature = {"geometry": {"coordinates": [-73.69, 42.73]}, "properties": {"name": "Troy", "state": "New York", "country": "United States", "osm_key": "place", "osm_value": "city"}}
    monkeypatch.setattr(geocoding_mod.requests, "get", lambda *a, **k: _FakeHttp(200, {"features": [feature]}))
    online = geocoding_mod.geocode_search("troy", cache_dir=tmp_path / "geo", limit=5)
    assert online[0]["source"] == "photon" and abs(online[0]["lat"] - 42.73) < 1e-6
    monkeypatch.setattr(geocoding_mod.requests, "get", offline)
    assert geocoding_mod.geocode_search("troy", cache_dir=tmp_path / "geo", limit=5) == online, "a real answer is kept"


def test_regression_elevation_samples_long_routes_by_distance_and_fills_gaps(tmp_path: Path, monkeypatch) -> None:
    """A long route is sampled along the road, and a single missing value does not discard the dataset."""
    import drivecycle_gen.elevation as elevation_mod
    from drivecycle_gen.elevation import OpenTopoDataProvider

    # A constant 5% climb with very uneven node spacing (15 m in town, 400 m on the open road), 1,500 nodes.
    # Sampling every k-th node and interpolating by node count reported grades from 1.4% to over 100%.
    rng = np.random.default_rng(1)
    dist = np.concatenate([[0.0], np.cumsum(rng.choice([15.0, 400.0], 1499))])
    coords = [(40.0 + d / 111_194.9, -100.0) for d in dist]
    asked: list[int] = []

    def slope(url, json=None, timeout=None, **kwargs):
        pts = [float(p.split(",")[0]) for p in json["locations"].split("|")]
        asked.append(len(pts))
        return _FakeElevationResponse(200, [{"elevation": 1000.0 + 0.05 * (lat - 40.0) * 111_194.9} for lat in pts])

    monkeypatch.setattr(elevation_mod.requests, "post", slope)
    dem = OpenTopoDataProvider(cache_dir=tmp_path / "elev", min_request_interval_s=0.0)
    elev = dem.get_elevations(coords)
    assert sum(asked) <= 380
    grades = np.diff(elev) / np.diff(dist) * 100.0
    assert float(np.max(np.abs(elev - (1000.0 + 0.05 * dist)))) < 0.5
    assert 4.8 < float(grades.min()) <= float(grades.max()) < 5.2, (grades.min(), grades.max())

    # One null among 20 points: the value is filled from its neighbours. It used to throw away the 10 m
    # dataset and store the 90 m one in its place.
    def one_void(dataset, n, call_no):
        base = {"ned10m": 1609.0, "srtm90m": 900.0}[dataset]
        return _FakeElevationResponse(200, [{"elevation": None if i == 3 else base + 2.0 * i} for i in range(n)])

    calls, _ = _patch_elevation_service(monkeypatch, one_void)
    short = [(39.7 + 0.001 * i, -105.0) for i in range(20)]
    dem2 = OpenTopoDataProvider(cache_dir=tmp_path / "elev2", min_request_interval_s=0.0)
    filled = dem2.get_elevations(short)
    assert calls == ["ned10m"] and dem2.lookup_stats["primary"] == 1
    assert np.allclose(filled, 1609.0 + 2.0 * np.arange(20))

    # A dataset that is mostly empty here still gives way to the next one
    def no_coverage(dataset, n, call_no):
        if dataset == "ned10m":
            return _FakeElevationResponse(200, [{"elevation": None if i % 2 else 5.0} for i in range(n)])
        return _dem_ok(dataset, n)

    calls, _ = _patch_elevation_service(monkeypatch, no_coverage)
    dem3 = OpenTopoDataProvider(cache_dir=tmp_path / "elev3", min_request_interval_s=0.0)
    assert float(dem3.get_elevations(short)[0]) == 1500.0 and calls == ["ned10m", "srtm90m"]


def test_regression_station_lookup_radius_cells_outages_and_charger_tags(tmp_path: Path) -> None:
    """The station search honours the radius asked for, forgets an outage, and reads charger tags correctly."""
    from drivecycle_gen.stations import StationFinder, _parse_plugs, _parse_power_kw

    # Charger output tags
    assert _parse_power_kw({"socket:type2_combo:output": "2 x 150 kW"}) == 150.0  # was 2 kW
    assert _parse_power_kw({"socket:type2:output": "3x22kW"}) == 22.0
    assert _parse_power_kw({"socket:type2:output": "150000"}) == 150.0  # watts; was 150,000 kW
    assert _parse_power_kw({"maxpower": "22000"}) == 22.0
    assert _parse_power_kw({"socket:ccs:output": "50 kW;150 kW"}) == 150.0
    assert _parse_power_kw({"socket:type2:output": "11000 W"}) == 11.0
    assert _parse_power_kw({"maxpower": "7.4"}) == 7.4
    assert _parse_power_kw({"charging_station:output": "350kW"}) == 350.0
    # "This station has no CHAdeMO socket" is not a DC fast charger (it was read as 150 kW)
    assert _parse_power_kw({"socket:chademo": "no"}) == 7.2 and _parse_plugs({"socket:chademo": "no"}, False) == ["CCS1"]
    assert _parse_power_kw({"socket:type1_combo": "0"}) == 7.2
    assert _parse_power_kw({"socket:chademo": "2"}) == 150.0 and _parse_plugs({"socket:chademo": "2"}, False) == ["CHAdeMO"]
    assert _parse_plugs({"name": "Tesla Supercharger", "socket:type1": "no"}, False) == ["NACS"]

    asked: list[tuple[float, float, int]] = []

    class Finder(StationFinder):
        answer: list | None = []

        def _fetch_overpass(self, lat, lon, radius_m, kind, limit):
            asked.append((lat, lon, radius_m))
            return self.answer

        def _query_photon(self, lat, lon, radius_km, kind):
            return []

    # In Mongolia, outside the lists in the package. The radius asked for is the radius searched: 20, 28 and 35 km were all cut to 15 km
    finder = Finder(cache_dir=tmp_path / "st")
    for km in (12.0, 20.0, 28.0, 35.0):
        finder.find_nearest(46.0 + km / 100.0, 100.0, kind="fuel", max_radius_km=km)
    assert [r for _, _, r in asked] == [12_800, 20_800, 28_800, 35_800]

    # A fuel station 30 km out is found when 35 km is asked for (the scheduler's last resort)
    far = {"type": "node", "id": 7, "lat": 48.27, "lon": 100.0, "tags": {"amenity": "fuel", "name": "Far Fuel"}}
    finder.answer = [far]
    found = finder.find_nearest(48.0, 100.0, kind="fuel", max_radius_km=35.0)
    assert found is not None and found.name == "Far Fuel" and 29.0 < found.detour_km < 31.0
    assert finder.find_nearest(48.0, 100.0, kind="fuel", max_radius_km=12.0) is None

    # Points in the same cache cell share one answer, fetched around the cell centre with a margin, so it
    # holds for each of them; distances are measured from the point that asked
    asked.clear()
    near = {"type": "node", "id": 1, "lat": 46.005, "lon": 100.0, "tags": {"amenity": "fuel", "name": "A"}}
    finder.answer = [near]
    north = finder.find_nearest(46.0049, 100.0, kind="fuel")
    south = finder.find_nearest(45.9951, 100.0, kind="fuel")
    assert asked == [(46.0, 100.0, 12_800)]
    assert north.detour_km == 0.01 and south.detour_km == 1.1
    assert len(list((tmp_path / "st").rglob("ov3_46.00_100.00_fuel_12000.json"))) == 1

    # No server answering is not "no stations here": it used to be remembered for the life of the finder
    asked.clear()
    outage = Finder(cache_dir=tmp_path / "st2")
    outage.answer = None
    assert outage.find_nearest(47.0, 100.0, kind="fuel") is None
    assert outage.find_nearest(47.0, 100.0, kind="fuel") is None and len(asked) == 1, "no hammering during the outage"
    outage.answer = [{"type": "node", "id": 2, "lat": 47.001, "lon": 100.0, "tags": {"amenity": "fuel", "name": "B"}}]
    outage._outage_until = 0.0  # the cooldown has passed
    assert outage.find_nearest(47.0, 100.0, kind="fuel").name == "B"


def test_regression_city_pois_cache_order_and_curated_fleet_regions(tmp_path: Path, monkeypatch) -> None:
    """Place discovery is repeatable and cached consistently; curated fleets stay in their own metro area."""
    import json
    import random
    import time

    import requests

    import drivecycle_gen.city_fleet as city_fleet_mod
    from drivecycle_gen import US_CROSS_COUNTRY
    from drivecycle_gen.city_fleet import _haversine_km, discover_city_pois, expand_curated_fleet_region

    def no_overpass(*args, **kwargs):
        raise requests.exceptions.ConnectionError("offline")

    monkeypatch.setattr(city_fleet_mod.requests, "post", no_overpass)

    # A cached set for another centre is cut to the area asked for (a workplace 75.7 km out was returned)
    cdir = tmp_path / "poi" / "city_pois"
    cdir.mkdir(parents=True)
    other_centre = {
        "center_lat": 42.5, "center_lon": -83.1, "radius_km": 60, "source": "osm_photon",
        "workplaces": [{"name": "Far Works", "lat": 43.03, "lon": -83.1, "category": "office"}, {"name": "Near Works", "lat": 42.36, "lon": -83.06, "category": "office"}],
        "stores": [{"name": "Far Store", "lat": 42.5, "lon": -83.1, "category": "mall"}],
        "neighborhoods": [],
    }
    (cdir / "pois_other.json").write_text(json.dumps(other_centre))
    offline = discover_city_pois(42.35, -83.05, radius_km=10.0, cache_dir=tmp_path / "poi", use_overpass=False)
    assert [w["name"] for w in offline["workplaces"]] == ["Near Works"] and offline["stores"] == []
    assert (offline["center_lat"], offline["center_lon"], offline["radius_km"]) == (42.35, -83.05, 10.0)

    # What is written to the cache is read back: a city with offices but no stores repeated all 29 queries
    queries: list[str] = []

    def offices_only(q, bbox, tag, limit, timeout):
        queries.append(q)
        return [{"name": f"Office {q}", "lat": 45.0 + 0.01 * (len(queries) % 7), "lon": -93.0, "category": "office"}] if tag == "office" else []

    monkeypatch.setattr(city_fleet_mod, "_photon_bbox_query", offices_only)
    first = discover_city_pois(45.0, -93.0, radius_km=10.0, cache_dir=tmp_path / "poi2")
    assert len(queries) == 29 and first["workplaces"] and not first["stores"]
    assert discover_city_pois(45.0, -93.0, radius_km=10.0, cache_dir=tmp_path / "poi2") == first and len(queries) == 29

    # A run where the search service mostly failed is used but not kept as the city's place list
    def flaky(q, bbox, tag, limit, timeout):
        return [{"name": "Lone Office", "lat": 45.0, "lon": -93.0, "category": "office"}] if q == "tech" else None

    monkeypatch.setattr(city_fleet_mod, "_photon_bbox_query", flaky)
    partial = discover_city_pois(44.0, -93.0, radius_km=10.0, cache_dir=tmp_path / "poi3")
    assert [w["name"] for w in partial["workplaces"]] == ["Lone Office"]
    assert not list((tmp_path / "poi3" / "city_pois").glob("*.json"))

    # The same places whatever order the answers arrive in (results were appended as threads finished)
    def slow(q, bbox, tag, limit, timeout):
        time.sleep(random.random() * 0.01)
        shift = sum(map(ord, q)) % 11
        return [{"name": f"{q} {i}", "lat": 45.0 + 0.004 * i + 0.0001 * shift, "lon": -93.0 + 0.004 * shift, "category": tag} for i in range(6)]

    monkeypatch.setattr(city_fleet_mod, "_photon_bbox_query", slow)
    runs = {json.dumps(discover_city_pois(45.0, -93.0, radius_km=10.0, cache_dir=tmp_path / f"order{i}"), sort_keys=True) for i in range(5)}
    assert len(runs) == 1

    # Curated regions: excursions are the region's out-of-town destinations (the lookup matched no anchor
    # type curated regions use, so every "excursion" was the first office)
    def expand(region, n=8):
        return expand_curated_fleet_region(region, n_drivers=n, rng=np.random.default_rng(3), cache_dir=tmp_path / "cf", use_overpass=False)

    def km(reg, a_id, b_id):
        return _haversine_km(reg.anchors[a_id].lat, reg.anchors[a_id].lon, reg.anchors[b_id].lat, reg.anchors[b_id].lon)

    for region in (METRO_DETROIT_NORTH, COLORADO_I70_CORRIDOR):
        reg, drivers, summary = expand(region)
        excursions = {d["road_trip_legs"][0] for d in drivers}
        assert excursions and all(reg.anchors[e].location_type == "highway_dest" for e in excursions), excursions
        assert {e["id"] for e in summary["excursions"]} >= excursions
    assert len({d["road_trip_legs"][0] for d in expand(COLORADO_I70_CORRIDOR)[1]}) >= 4

    # The cross-country region's fleet lives around its Detroit homes, not at the middle of the map in
    # Kansas with offices 1,800 km from home
    reg, drivers, summary = expand(US_CROSS_COUNTRY, n=12)
    assert abs(summary["center_lat"] - 42.46) < 0.2 and abs(summary["center_lon"] + 83.15) < 0.2
    assert max(km(reg, d["home_id"], d["work_id"]) for d in drivers) < 60.0
    assert max(km(reg, d["home_id"], d["road_trip_legs"][0]) for d in drivers) < 330.0
    assert all(reg.anchors[d["road_trip_legs"][0]].location_type == "highway_dest" for d in drivers)


def test_regression_map_viewer_custom_regions_without_unasked_downloads(tmp_path: Path) -> None:
    """The viewer opens custom-route output and never downloads a street graph just to draw a background."""
    import warnings

    import pytest

    from drivecycle_gen.map_view import build_map_viewer_html, extract_vector_basemap
    from drivecycle_gen.routing import build_dynamic_bbox_region
    from drivecycle_gen.vehicle import build_vehicle_spec

    prov = OSMnxRouteProvider(graph=_build_synthetic_detroit_graph())
    start = GeoPoint(id="p_a", name="Start", lat=42.49, lon=-83.14)
    end = GeoPoint(id="p_b", name="End", lat=42.60, lon=-83.20)
    region = build_dynamic_bbox_region([start, end])
    assert region.name.startswith("custom_bbox_")
    trip = generate_road_trip([start, end], region, prov, start_time=datetime(2026, 7, 11, 8, 30), vehicle=build_vehicle_spec("midsize_suv", "ice"), use_overpass=False, auto_vehicle_stops=False, dt_s=1.0, seed=3, cache_dir=str(tmp_path / "cache"))
    out_dir = tmp_path / "out"
    export_schedule(trip, out_dir, formats=("csv",))

    class NoDownload(OSMnxRouteProvider):
        def ensure_graph(self, region, force_download=False):
            raise AssertionError("the viewer tried to download the street graph")

    # Used to fail with KeyError: Unknown region 'custom_bbox_...'
    with pytest.warns(UserWarning, match="No cached street map for custom_bbox_.*--download-streets"):
        html_text = build_map_viewer_html(out_dir, cache_dir=tmp_path / "cache", provider=NoDownload(cache_dir=tmp_path / "cache"))
    assert "Custom Map Route" in html_text and "rt_leg01" in html_text
    assert not list((tmp_path / "cache").glob("*_basemap.json")), "the street-less stand-in is not cached"

    # With the provider the trip was routed with, the streets are drawn and nothing is warned about
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with_streets = build_map_viewer_html(out_dir, cache_dir=tmp_path / "cache", provider=prov)
    assert len(with_streets) > len(html_text)

    # A built-in region with an empty cache: no download unless asked for
    with pytest.warns(UserWarning, match="No cached street map for metro_detroit_north"):
        basemap = extract_vector_basemap(METRO_DETROIT_NORTH, cache_dir=tmp_path / "empty", provider=NoDownload(cache_dir=tmp_path / "empty"))
    assert sum(len(v) for v in basemap["layers"].values()) == 0 and len(basemap["anchors"]) == len(METRO_DETROIT_NORTH.anchors)
    # Asked for, the download is attempted (here it fails, which is reported as before)
    with pytest.warns(UserWarning, match="Could not load the street map"):
        extract_vector_basemap(METRO_DETROIT_NORTH, cache_dir=tmp_path / "empty", provider=NoDownload(cache_dir=tmp_path / "empty"), allow_download=True)


def _ui_state_with_synthetic_roads(tmp_path: Path):
    """A UI server state that routes on the synthetic Detroit grid (no network)."""
    from drivecycle_gen.web import _StudioState

    state = _StudioState(cache_dir=str(tmp_path / "cache"))
    provider = OSMnxRouteProvider(graph=_build_synthetic_detroit_graph())
    state._providers = {"analytic": provider, "dem": provider, "osrm": provider}
    return state


def test_regression_ui_api_refuses_bad_numbers_and_keeps_every_stop(tmp_path: Path) -> None:
    """W23/W24: NaN and out-of-range inputs are named and refused, answers are strict JSON, anchor stops are kept."""
    import http.client
    import json
    import threading
    from http.server import ThreadingHTTPServer

    import pytest

    from drivecycle_gen.web import _json_safe, _make_handler

    state = _ui_state_with_synthetic_roads(tmp_path)
    base = {
        "region": "metro_detroit_north",
        "origin": {"anchor_id": "royal_oak_home"},
        "destination": {"anchor_id": "troy_office"},
        "datetime": "2026-04-06T07:45",
        "seed": 5,
    }
    for field, value in (
        ("load_factor", float("nan")),
        ("load_factor", 99),
        ("seed", -3),
        ("seed", 2.5),
        ("ev_range_mi", float("inf")),
        ("aux_cold_scale", float("nan")),
        ("trailer_weight_lbs", "abc"),
        ("trailer_weight_lbs", 50000),
    ):
        with pytest.raises(ValueError, match=field):
            state.run_trip({**base, field: value})
    with pytest.raises(ValueError, match="from lat"):
        state.run_trip({**base, "origin": {"lat": float("nan"), "lon": -83.1}})
    with pytest.raises(ValueError, match="from lat"):
        state.run_trip({**base, "origin": {"lat": 95, "lon": -83.1}})
    for field, value in (("drivers", 0), ("days", float("nan")), ("towing_share", 1.5), ("dispersion", 99)):
        with pytest.raises(ValueError, match=field):
            state.run_fleet({"region": "metro_detroit_north", field: value})

    # A stop given only by its anchor id is a stop (it used to vanish); one that says nothing is refused
    out = state.run_trip({**base, "stops": [{"anchor_id": "birmingham_errands", "dwell_min": 10, "mode": "park"}]})
    assert len(out["legs"]) == 2 and [s["duration_min"] for s in out["stops"]] == [10.0]
    assert "birmingham_errands:10m:park" in out["cli_command"]
    with pytest.raises(ValueError, match="stop1"):
        state.run_trip({**base, "stops": [{"dwell_min": 10}]})
    with pytest.raises(ValueError, match="Unknown mode"):
        state.run_trip({**base, "stops": [{"anchor_id": "birmingham_errands", "mode": "nap"}]})
    with pytest.raises(ValueError, match="Stop #1"):
        state.run_trip({**base, "stops": [42]})

    # Whatever a result holds, the server answers in JSON a browser can parse
    assert _json_safe({"a": [1.0, float("nan"), {"b": float("-inf")}], "c": "x"}) == {"a": [1.0, None, {"b": None}], "c": "x"}
    state.get_job = lambda job_id: {"id": job_id, "result": {"mean": float("nan"), "ok": 1.5}}  # type: ignore[method-assign]
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state, bind_host="127.0.0.1"))
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def get(path: str) -> tuple[int, str, bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("GET", path)
        resp = conn.getresponse()
        body = resp.read()
        conn.close()
        return resp.status, resp.getheader("Content-Type") or "", body

    def strict(raw: bytes):
        def refuse(token: str):
            raise AssertionError(f"{token} is not JSON")

        return json.loads(raw, parse_constant=refuse)

    try:
        status, _, body = get("/api/jobs/job1")
        assert status == 200 and strict(body)["result"] == {"mean": None, "ok": 1.5}
        status, _, body = get("/api/stations?lat=nan&lon=-83.1")
        assert status == 400 and "lat" in strict(body)["error"]
        status, _, body = get("/api/reverse?lat=42.3&lon=999")
        assert status == 400 and "lon" in strict(body)["error"]

        # W11: the full-rate drive cycle of a recent run, not the profile the page plots
        status, ctype, body = get(f"/api/run/{out['run_id']}/cycle.csv")
        rows = body.decode().splitlines()
        assert status == 200 and ctype.startswith("text/csv")
        assert rows[0].startswith("time_s,vel_mps,accel_mps2,grade_pct") and "refueling" in rows[0]
        assert len(rows) - 1 > 4 * len(out["prof"]["dist_km"])
        times = [float(r.split(",")[0]) for r in rows[1:]]
        assert min(b - a for a, b in zip(times, times[1:])) == pytest.approx(0.2)
        assert times[-1] > 600.0  # the 10-minute stop is part of the exported cycle
        assert get("/api/run/nope/cycle.csv")[0] == 404
    finally:
        server.shutdown()
        server.server_close()

    # Only the last few runs are kept
    ids = [state.run_trip(base)["run_id"] for _ in range(5)]
    assert state.export_run_csv(ids[0]) is None and state.export_run_csv(ids[-1]) is not None
    assert state.export_run_csv(out["run_id"]) is None


def test_regression_ui_cli_equivalent_says_what_was_simulated(tmp_path: Path) -> None:
    """W15: the command shown for a UI run carries the settings the CLI has, and says which it cannot reproduce."""
    from drivecycle_gen.cli import _build_parser as build_parser

    state = _ui_state_with_synthetic_roads(tmp_path)
    base = {
        "region": "metro_detroit_north",
        "origin": {"anchor_id": "royal_oak_home"},
        "destination": {"anchor_id": "troy_office"},
        "datetime": "2026-04-06T07:45",
        "seed": 5,
    }
    towing = state.run_trip(
        {
            **base,
            "stops": [{"anchor_id": "birmingham_errands", "dwell_min": 10, "mode": "park"}],
            "ev_range_mi": 210,
            "traffic": "rush_hour",
            "trailer_weight_lbs": 1700,
            "trailer_type": "enclosed_camper",
            "aux_cold_scale": 1.5,
            "plug_in_cadence": "every_other_day",
        }
    )
    cmd = towing["cli_command"]
    command, _, note = cmd.partition("  # ")
    assert "--ev-range-mi 210" in command and "--traffic rush_hour" in command and "--plug-in every_other_day" in command
    # 1700 lb behind a 4750 lb vehicle is 1.358, which used to be printed as 1.4
    assert "--load-factor 1.358" in command and "--load-factor 1.4" not in command
    assert "not reproduced" in note and "trailer 1700 lb" in note and "cold aux scale" in note
    # What is before the comment is a command the CLI accepts
    import shlex

    args = build_parser().parse_args(shlex.split(command)[1:])
    assert args.ev_range_mi == 210.0 and args.traffic == "rush_hour" and args.load_factor == 1.358

    plain = state.run_trip(base)["cli_command"]
    assert "#" not in plain and "--plug-in" not in plain
    build_parser().parse_args(shlex.split(plain)[1:])


def test_regression_ui_page_presets_tabs_exports_and_copy() -> None:
    """W9-W22 in the page: its own functions, lifted out of docs/index.html and run under Node."""
    import json
    import shutil
    import subprocess

    import pytest

    root = Path(__file__).resolve().parents[1]
    ui = (root / "docs" / "index.html").read_text()
    # W19: a touch drag on a plot selects a range instead of being taken over by the browser half-way
    assert "#profCanvas, #energyCanvas { touch-action: pan-y; }" in ui
    assert "canvas.addEventListener('pointercancel'" in ui
    # W10: one function switches tabs, and the tab buttons use it
    assert "addEventListener('click', () => switchMode(btn.dataset.mode))" in ui
    # W22: the old fallback read 0 degC as "no temperature"
    assert "Number(tempC) || 20.0" not in ui

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is needed to execute the page's functions")
    proc = subprocess.run(
        [node, str(root / "tests" / "ui_page_harness.js"), str(root / "docs")],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    res = json.loads(proc.stdout)

    # W22: freezing is not room temperature
    assert res["hvac_kw"]["at_0c"] > 2.0 > res["hvac_kw"]["at_20c"] == res["hvac_kw"]["no_value"]

    # W9: the fleet preset sets the controls to the fleet it shows
    fp = res["fleet_preset"]
    assert fp["has_params"], "docs/demo_data.json: the sample fleet records what it was built with"
    assert (fp["mode"], fp["region"], fp["segment"], fp["vehicle_type"]) == ("fleet", "colorado_i70_corridor", "midsize_suv", "bev")
    assert (fp["ev_range"], fp["condition"], fp["towing_pct"]) == ("280", "auto", "20")
    assert (fp["drivers"], fp["days"], fp["start_date"]) == ("6", "7", "2026-01-19")

    # W13: MAT / NPZ cannot be made for a precomputed fleet, and the page says so instead of sending CSV
    opts = res["sample_fleet_export_options"]
    assert opts[0].startswith("Plot profiles CSV") and all(o.endswith("[disabled]") for o in opts[1:4])
    assert res["sample_fleet_mat_export"]["downloads"] == 0 and "precomputed fleet" in res["sample_fleet_mat_export"]["status"]
    assert not any("[disabled]" in o for o in res["held_fleet_export_options"])
    assert res["held_fleet_export_options"][0] == "Drive cycles CSV (.zip)"

    # W11: the browser's archive is named for what it holds and its entries carry a real date
    bz = res["browser_zip"]
    assert bz["file"].endswith("_plot_profiles.zip") and bz["names"][0] == "README.txt"
    assert "drivers/driver_001/plot_profile.csv" in bz["names"] and not any("full_cycle" in n for n in bz["names"])
    assert bz["year"] >= 2026 and "not full drive cycles" in bz["status"]
    assert res["zip_stamp"] == {"date": ((2026 - 1980) << 9) | (12 << 5) | 15, "time": (10 << 11) | (30 << 5) | 4}

    # W10: Fleet shows a fleet; leaving it brings back the route and its preset, not a driver's week
    in_fleet, back = res["tabs"]["in_fleet"], res["tabs"]["back"]
    assert in_fleet["mode"] == "fleet" and in_fleet["calls"] == ["renderFleet {}"]
    assert (in_fleet["vehicle_type"], in_fleet["condition"]) == ("bev", "auto")
    assert back["mode"] == "trip" and back["preset"] == "detroit_rush" and back["shown"].startswith("Metro Detroit")
    # ... with the vehicle and surface the route was made with, not the fleet's
    assert (back["vehicle_type"], back["condition"]) == ("ice", "rain")

    # W20: a units change keeps the selected driver, zoom and cursor
    assert res["units_change"] == ['renderFleet {"keepView":true}']

    # W14: a fleet the simulator dropped is reported, for a driver and for an export
    assert "no longer held by the simulator" in res["expired_driver"]["status"] and res["expired_driver"]["selected"] is None
    assert "no longer held by the simulator" in res["expired_export"] and "HTTP 404" not in res["expired_export"]
    assert "HTTP 500" in res["failed_driver"]

    # W21: "Copied!" only when it was
    cp = res["copy"]
    assert (cp["ok"], cp["fallback"], cp["none"], cp["rejected"]) == ("Copied!", "Copied!", "Copy failed", "Copy failed")
    assert cp["written"] == ["drivecycle-gen trip"] and "copy it by hand" in cp["status"]

    # W16: in the viewer a moved pin changes the command, and the page says the result is still the preset
    vp = res["viewer_pin"]
    assert "still the precomputed one" in vp["status"] and vp["shown"] in vp["status"]
    assert "Click Run Simulation" not in vp["status"] and "my_pin" in vp["command"]


def test_regression_installed_package_carries_the_ui_page(tmp_path: Path, monkeypatch) -> None:
    """W25: `drivecycle-gen ui` finds its page in an installed wheel, not only in a checkout."""
    import tomllib

    from drivecycle_gen import web

    root = Path(__file__).resolve().parents[1]
    wheel = tomllib.loads((root / "pyproject.toml").read_text())["tool"]["hatch"]["build"]["targets"]["wheel"]
    assert wheel["force-include"] == {
        "docs/index.html": "drivecycle_gen/ui/index.html",
        "docs/demo_data.json": "drivecycle_gen/ui/demo_data.json",
    }

    # An installed copy: the module in site-packages, the page beside it, and no docs/ anywhere near
    site = tmp_path / "site-packages" / "drivecycle_gen"
    (site / "ui").mkdir(parents=True)
    (site / "ui" / "index.html").write_text("<html></html>")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.setattr(web, "__file__", str(site / "web.py"))
    assert web._locate_docs_dir() == site / "ui"


def test_regression_low_severity_scheduler_export_and_style_findings(tmp_path: Path) -> None:
    """P31 and S26-S33: the mixed style, fleet driver lists, export files, charge limits and progress order."""
    import json
    import threading

    import pytest

    from drivecycle_gen import scheduler as sched_mod
    from drivecycle_gen.export import export_cycle_npz, export_schedule, stitch_continuous_cycle
    from drivecycle_gen.fleet_stats import compute_fleet_analytics
    from drivecycle_gen.progress import ProgressReporter
    from drivecycle_gen.scheduler import GeneratedFleet, generate_fleet, generate_road_trip, generate_schedule
    from drivecycle_gen.vehicle import build_vehicle_spec

    region = METRO_DETROIT_NORTH
    provider = OSMnxRouteProvider(graph=_build_synthetic_detroit_graph())
    home, office = region.anchors["royal_oak_home"], region.anchors["troy_office"]

    # P31: "mixed" draws a driver from the mix; it was a second name for the moderate driver
    route = provider.route(home, office, region)
    tiers = {
        synthesize_drive_cycle(route, "t", datetime(2026, 4, 6, 8), style="mixed", rng=np.random.default_rng(i)).metadata["driving_tier"]
        for i in range(12)
    }
    assert tiers == {"calm", "moderate", "aggressive"}

    # S26: the fleet reports the routine it built, and says when the driver list cannot be completed
    anchors = [{"home_id": "royal_oak_home", "work_id": "troy_office", "archetype": "space_pirate"}]
    with pytest.warns(UserWarning, match="Unknown archetype 'space_pirate'"):
        fleet = generate_fleet(region=region, route_provider=provider, n_drivers=1, days=1, driver_anchors=anchors, seed=3, workers=1)
    assert fleet.fleet_manifest["archetype_counts"] == {"standard_commuter": 1}
    assert fleet.fleet_manifest["drivers"][0]["persona"] == "standard_commuter"
    original = sched_mod._compatible_personas_for_region
    sched_mod._compatible_personas_for_region = lambda _region: []
    try:
        with pytest.raises(ValueError, match="driver_anchors describes 1 driver"):
            generate_fleet(region=region, route_provider=provider, n_drivers=3, days=1, driver_anchors=anchors, seed=3, workers=1)
    finally:
        sched_mod._compatible_personas_for_region = original

    sched = generate_schedule(
        region=region,
        route_provider=provider,
        persona="nightly_commuter",
        days=2,
        seed=4,
        start_date=datetime(2026, 4, 6),
        vehicle=build_vehicle_spec("midsize_suv", "bev"),
    )
    sched.manifest.grade_unit = "fraction"
    charges = [e for e in sched.manifest.events if isinstance(e, SoakEventRecord) and e.ground_truth.get("energy_added_kwh", 0.0) > 0.0]
    assert charges

    # S29: a BEV's everyday AC charging stops at its daily limit (90%), which was never applied; a PHEV fills up
    assert build_vehicle_spec("midsize_suv", "bev").daily_charge_target_frac == 0.90
    assert {e.ground_truth["energy_pct_end"] for e in charges} == {90.0}
    assert build_vehicle_spec("midsize_suv", "phev").daily_charge_target_frac == 1.0

    # S28: the exported charger power integrates to the energy the manifest reports (0.90 AC efficiency)...
    stitched = stitch_continuous_cycle(sched, soak_dt_s=60.0)
    claimed_kwh = sum(e.ground_truth["energy_added_kwh"] for e in charges)
    exported_kwh = float(np.trapezoid(stitched.charger_kw, stitched.time_s)) / 3600.0 * 0.90
    assert exported_kwh == pytest.approx(claimed_kwh, abs=0.02)
    # ... and a soak step that cannot be used is refused instead of becoming 1 s
    for bad in (0.0, 0.5, float("nan")):
        with pytest.raises(ValueError, match="soak_dt_s"):
            stitch_continuous_cycle(sched, soak_dt_s=bad)

    # S27 / S30: files say what they hold and the manifest lists only what was written
    export_schedule(sched, tmp_path / "a", formats=("npz", "mat"))
    full_npz = np.load(tmp_path / "a" / "full_cycle.npz")
    assert str(full_npz["grade_unit"]) == "fraction" and float(np.max(np.abs(full_npz["grade"]))) < 0.5
    first_trip = sorted((tmp_path / "a" / "trips").glob("*.mat"))[0]
    trip_mat = loadmat(first_trip)
    trip_npz = np.load(first_trip.with_suffix(".npz"))
    for name in ("lat", "lon", "speed_limit"):
        assert np.allclose(trip_mat[f"cyc_{name}"].ravel(), trip_npz[name])
    geo = json.loads(next((tmp_path / "a" / "trips").glob("*_geo.json")).read_text())
    assert geo["grade_unit"] == "percent"
    export_schedule(sched, tmp_path / "b", formats=("npz",), export_stitched=False)
    manifest_b = json.loads((tmp_path / "b" / "schedule.json").read_text())
    assert "stitched_cycle_files" not in manifest_b["ground_truth"] and not (tmp_path / "b" / "full_cycle.npz").exists()
    written = export_cycle_npz(next(iter(sched.cycles.values())), tmp_path / "c" / "cycle_a")
    assert written.name == "cycle_a.npz" and written.exists()

    # S31: a negative dwell is named, not passed to the random generator
    with pytest.raises(ValueError, match="stop_dwell_min"):
        generate_road_trip(
            waypoints=[home, office], region=region, route_provider=provider, start_time=datetime(2026, 4, 6, 8),
            stop_dwell_min=-5.0, auto_stop_interval_km=3.0, seed=1,
        )

    # S32: a later update cannot overtake an earlier one on its way to the callback
    seen: list[float] = []
    reporter = ProgressReporter()

    def on_update(pct: float, _stage: str) -> None:
        if pct == 10.0:
            other = threading.Thread(target=lambda: reporter.report(20.0, force=True))
            other.start()
            other.join(timeout=0.5)
        seen.append(pct)

    reporter._on_update = on_update
    reporter.report(10.0, force=True)
    deadline = datetime.now().timestamp() + 5.0
    while len(seen) < 2 and datetime.now().timestamp() < deadline:
        threading.Event().wait(0.01)
    assert seen == [10.0, 20.0]

    # S33: an empty fleet has no driver-days
    empty = GeneratedFleet(fleet_manifest={"n_drivers": 0, "days": 7, "drivers": []}, schedules={})
    daily = compute_fleet_analytics(empty, region)["daily_distance"]
    assert sum(daily["counts"]) == 0 and daily["mean_km"] == 0.0


def test_regression_low_severity_routing_findings(tmp_path: Path, monkeypatch) -> None:
    """R23-R27, R31, R32: via-point turns, cache ids, OSRM step classes, stop signs, snapping, boxes, weights."""
    import math
    import warnings

    import pytest

    import drivecycle_gen.routing as routing_mod
    from drivecycle_gen import OSRMRouteProvider, US_CROSS_COUNTRY
    from drivecycle_gen.routing import NoRouteError, build_dynamic_bbox_region

    def pt(pid: str, lat: float, lon: float) -> GeoPoint:
        return GeoPoint(id=pid, name=pid, lat=lat, lon=lon)

    prov = OSMnxRouteProvider(graph=_build_synthetic_detroit_graph())
    anchors = METRO_DETROIT_NORTH.anchors
    home, city = anchors["royal_oak_home"], anchors["downtown_detroit"]

    # R23: an out-and-back route turns round at the via-point (each leg used to end with "no turn")
    one_way = prov.route(home, city, METRO_DETROIT_NORTH)
    back = prov.route_through([home, city, home], METRO_DETROIT_NORTH)
    join = back.segments[len(one_way.segments) - 1]
    assert join.turn_angle_deg > 170.0 and abs(join.signed_turn_deg) > 170.0
    assert one_way.segments[-1].turn_angle_deg == 0.0 and back.segments[-1].turn_angle_deg == 0.0

    # R24: the same coordinates asked for under other names get their own ids back from the memory cache
    a, z = (42.60, -83.20), (42.06, -83.20)
    osrm = OSRMRouteProvider(cache_dir=tmp_path / "osrm")
    payload = {"routes": [{"legs": [{"steps": [
        _osrm_step("depart", _osrm_line(*a, *z), 60_000, 2000, 0, 180), _osrm_arrive(*z, 180),
    ]}]}]}
    fetched: list[int] = []
    monkeypatch.setattr(osrm, "_fetch_osrm_json", lambda wps: (fetched.append(1), payload)[1])
    first = osrm.route_through([pt("A", *a), pt("Z", *z)], US_CROSS_COUNTRY)
    second = osrm.route_through([pt("home", *a), pt("work", *z)], US_CROSS_COUNTRY)
    assert (first.origin_id, first.destination_id) == ("A", "Z")
    assert (second.origin_id, second.destination_id) == ("home", "work") and len(fetched) == 1
    assert second.total_distance_m == first.total_distance_m

    # R25: a step too short to time takes its neighbours' speed; a US route through town is a street;
    # a ferry is a ferry
    p0, p1, p2, p3, p4, p5 = (42.60, -83.20), (42.33, -83.20), (42.3299, -83.20), (42.06, -83.20), (42.033, -83.20), (41.979, -83.20)
    ferry = _osrm_step("continue", _osrm_line(*p4, *p5), 6000, 1200, 180, 180, classes=("ferry",), ref="", name="Lake Ferry")
    ferry["mode"] = "ferry"
    legs = [{"steps": [
        _osrm_step("depart", _osrm_line(*p0, *p1), 30_000, 1000, 0, 180),
        _osrm_step("new name", _osrm_line(*p1, *p2, n=2), 11, 0.4, 180, 180, classes=(), ref="", name="Connector"),
        _osrm_step("continue", _osrm_line(*p2, *p3), 30_000, 1000, 180, 180),
        _osrm_step("new name", _osrm_line(*p3, *p4), 3000, 230, 180, 180, classes=(), ref="US 23", name="Main St"),
        ferry,
        _osrm_arrive(*p5, 180),
    ]}]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mixed = OSRMRouteProvider(cache_dir=tmp_path / "osrm2")._build_route_from_osrm(
            [pt("a", *p0), pt("z", *p5)], US_CROSS_COUNTRY, {"routes": [{"legs": legs}]}, rng=np.random.default_rng(1)
        )
    by_name = {}
    for seg in mixed.segments:
        by_name.setdefault(seg.road_name, seg)
    assert by_name["Connector"].highway_type in ("trunk", "motorway") and by_name["Connector"].speed_limit_mps > 24.0
    assert by_name["Main St"].highway_type == "primary" and by_name["Main St"].speed_limit_mps < 18.0  # was trunk, 50 mph
    assert by_name["Lake Ferry"].highway_type == "ferry" and abs(by_name["Lake Ferry"].speed_limit_mps - 5.0) < 0.01
    assert not any("ferry" in str(w.message) for w in caught)  # the crossing is modelled now, not warned about
    crossing = synthesize_drive_cycle(
        route=mixed, trip_id="ferry", dt_out_s=1.0, rng=np.random.default_rng(1), start_time=datetime(2026, 7, 11, 10, 0)
    )
    assert float(crossing.time_s[-1]) > 2750.0  # the boat's pace; 2,334 s when the ferry was a 25 mph street
    ferry_km, ferry_min = crossing.ferry_km_and_min()
    assert abs(ferry_km - 6.0) < 0.3 and 17.0 < ferry_min < 24.0

    # R26: a bus stop is not a stop sign ...
    assert routing_mod._node_is_stop_sign("stop") and routing_mod._node_is_stop_sign(["crossing", "stop"])
    assert not routing_mod._node_is_stop_sign("bus_stop") and not routing_mod._node_is_stop_sign("stop_position")
    line = nx.MultiDiGraph()
    for node, (lat, tag) in enumerate([(42.50, None), (42.51, "bus_stop"), (42.52, None)], start=1):
        line.add_node(node, y=lat, x=-83.20, **({"highway": tag} if tag else {}))
    for u, v in ((1, 2), (2, 3), (2, 1), (3, 2)):
        line.add_edge(u, v, length=1112.0, highway="tertiary", maxspeed="35 mph", speed_mps=15.6, travel_time=71.0, name="Elm St")
    elm = OSMnxRouteProvider(graph=line).route(pt("s", 42.50, -83.20), pt("t", 42.52, -83.20), METRO_DETROIT_NORTH)
    assert [seg.has_stop_sign for seg in elm.segments] == [False, False]
    # ... and a point 370 km outside the street graph is refused, not snapped to its edge (was a 43 km route)
    with pytest.raises(NoRouteError, match="outside this region"):
        prov.route(pt("Chicago", 41.88, -87.63), city, METRO_DETROIT_NORTH)

    # R27: a 45 km request at 62 degrees north is a city, not a corridor (thresholds were in degrees)
    lon_span = 45.0 / (111.32 * math.cos(math.radians(62.0)))
    north = build_dynamic_bbox_region([pt("a", 62.0, 10.0), pt("b", 62.1, 10.0 + lon_span)], pad_deg=0.025)
    assert not OSMnxRouteProvider._is_corridor_region(north)
    assert OSMnxRouteProvider._is_corridor_region(COLORADO_I70_CORRIDOR)
    assert not OSMnxRouteProvider._is_corridor_region(METRO_DETROIT_NORTH)
    # ... two points either side of the antimeridian are 21 km apart, not 359.9 degrees
    fiji = build_dynamic_bbox_region([pt("a", -16.8, 179.9), pt("b", -16.8, -179.9)], pad_deg=0.025)
    assert fiji.east - fiji.west < 1.0 and routing_mod.region_crosses_antimeridian(fiji)
    assert not routing_mod.region_crosses_antimeridian(north)
    # ... and moving a pin 130 m keeps the same street graph (its name is made from the box)
    box1 = build_dynamic_bbox_region([pt("a", 42.512, -83.212), pt("b", 42.563, -83.137)], pad_deg=0.025)
    box2 = build_dynamic_bbox_region([pt("a", 42.5132, -83.2136), pt("b", 42.563, -83.137)], pad_deg=0.025)
    assert box1.name == box2.name and (box1.south, box1.west) == (box2.south, box2.west)
    assert box1.south <= 42.512 - 0.025 and box1.north >= 42.563 + 0.025

    # R31: with penalties switched off the estimate is the driving time alone
    plain = OSMnxRouteProvider(graph=_build_synthetic_detroit_graph(), use_turn_and_signal_penalties=False)
    quiet = plain.route(home, city, METRO_DETROIT_NORTH)
    assert abs(quiet.estimated_duration_s - sum(s.length_m / s.speed_limit_mps for s in quiet.segments)) < 0.05
    assert all(s.routing_signal_penalty_s == 0.0 and s.routing_turn_penalty_s == 0.0 for s in quiet.segments)
    # ... an unknown weight is refused (networkx would count edges instead)
    with pytest.raises(ValueError, match="Unknown routing weight 'bogus'"):
        prov.route(home, city, METRO_DETROIT_NORTH, weight="bogus")
    # ... and the search stays optimal on a road faster than 38 m/s (it took the slower direct road)
    fast = nx.MultiDiGraph()
    for node, lat in ((1, 42.50), (2, 42.545), (3, 42.59)):
        fast.add_node(node, y=lat, x=-83.20)
    for u, v, length, tt, name in ((1, 2, 5000.0, 112.5, "Fast Rd"), (2, 3, 5000.0, 112.5, "Fast Rd"), (1, 3, 10_000.0, 235.0, "Direct Rd")):
        fast.add_edge(u, v, length=length, highway="trunk", maxspeed="160", speed_mps=length / tt, travel_time=tt, name=name)
    best = OSMnxRouteProvider(graph=fast).route(pt("s", 42.50, -83.20), pt("t", 42.59, -83.20), METRO_DETROIT_NORTH)
    assert [s.road_name for s in best.segments] == ["Fast Rd", "Fast Rd"] and abs(best.estimated_duration_s - 225.0) < 0.1

    # R32: OSMnx keeps its own download cache where this provider keeps the rest, and the setting is put back
    import osmnx as ox

    before = ox.settings.cache_folder
    seen: list[str] = []
    graph_prov = OSMnxRouteProvider(cache_dir=tmp_path / "graphs")
    graph_prov._run_with_overpass_mirrors(lambda o: (seen.append(str(o.settings.cache_folder)), nx.MultiDiGraph())[1])
    assert seen == [str(tmp_path / "graphs")] and ox.settings.cache_folder == before


def test_regression_low_severity_grades_city_fleet_viewer_geocoder_and_cli(tmp_path: Path, monkeypatch, capsys) -> None:
    """R28-R30, R33, R34: grade smoothing ends, city-fleet fallbacks, map viewer, place search, CLI network errors."""
    import time
    import warnings

    import pytest
    import requests

    import drivecycle_gen.city_fleet as cf
    import drivecycle_gen.cli as cli_mod
    import drivecycle_gen.geocoding as geocoding_mod
    from drivecycle_gen.map_view import build_map_viewer_html, extract_vector_basemap

    # R28: a steady 5% ramp ends at 5% (the smoothing grid stopped up to 25 m short and held the end flat)
    lengths = np.array([100.0] * 10 + [30.0])
    ramp = np.concatenate([[0.0], np.cumsum(lengths * 0.05)])
    _, grades = compute_smoothed_grades(lengths, ramp)
    assert abs(float(grades[-1]) - 5.0) < 0.1 and abs(float(grades[-2]) - 5.0) < 0.1
    # ... the elevations returned always add up to the grades returned
    rng = np.random.default_rng(0)
    for _ in range(60):
        n = int(rng.integers(8, 40))
        seg = rng.uniform(20.0, 400.0, n)
        raw = np.cumsum(np.concatenate([[100.0], rng.normal(0.0, 0.09, n) * seg]))
        smooth, g = compute_smoothed_grades(seg, raw)
        assert float(np.max(np.abs(np.diff(smooth) / seg * 100.0 - g))) < 1e-6
    # ... and one missing reading is bridged instead of turning the whole profile into NaN
    holed = ramp.copy()
    holed[4] = np.nan
    smooth, g = compute_smoothed_grades(lengths, holed)
    assert np.isfinite(smooth).all() and np.isfinite(g).all() and abs(float(g[3]) - 5.0) < 0.2

    # R29: a home turned away from a freeway is not put there after all when the attempts run out
    monkeypatch.setattr(cf, "_check_road_feasibility_osrm", lambda lat, lon, role="home", **kw: (False, 41.9001, -87.7001, 12.0, "I-90 Express"))
    seeds = [(41.90, -87.70)]
    lat, lon, road = cf._sample_feasible_land_point(41.95, -87.65, 30.0, "home", np.random.default_rng(1), land_seeds=list(seeds), use_osrm=True)
    assert road != "I-90 Express" and (round(lat, 4), round(lon, 4)) != (41.9001, -87.7001)
    # ... past the limit on road lookups a point stays next to known land (the centre here is in Lake Michigan)
    for seed in range(8):
        lat, lon, _ = cf._sample_feasible_land_point(42.0, -87.3, 30.0, "work", np.random.default_rng(seed), land_seeds=list(seeds), use_osrm=False, near_known_land=True)
        assert cf._haversine_km(lat, lon, *seeds[0]) < 1.5
    # ... clear of the workplace that the only known place may be, and not at a seed in another state
    for seed in range(8):
        lat, lon, _ = cf._sample_feasible_land_point(
            42.0, -87.6, 30.0, "home", np.random.default_rng(seed), land_seeds=[*seeds, (39.74, -104.99)],
            shared_workplace={"lat": seeds[0][0], "lon": seeds[0][1]}, use_osrm=False, near_known_land=True, max_attempts=40,
        )
        assert 1.8 <= cf._haversine_km(lat, lon, *seeds[0]) < 12.0
    # ... and "no charger found" during a station-service outage is not an answer

    class _Finder:
        outage_s = 60.0

        def __init__(self, **kwargs) -> None:
            self._outage_until = time.monotonic() + self.outage_s

        def find_nearest(self, lat, lon, kind="ev_l2", max_radius_km=0.6):
            return None

    class _AlwaysLow:
        def random(self) -> float:
            return 0.0

    monkeypatch.setattr(cf, "StationFinder", _Finder)
    assert cf._workplace_charger_kw(41.9, -87.7, _AlwaysLow(), check_real=True) == 7.2  # falls back to the usual odds
    _Finder.outage_s = -60.0
    assert cf._workplace_charger_kw(41.9, -87.7, _AlwaysLow(), check_real=True) == 0.0  # the service answered: none

    # R30: the map viewer
    provider = OSMnxRouteProvider(graph=_build_synthetic_detroit_graph())
    sched = generate_schedule(METRO_DETROIT_NORTH, provider, persona="nightly_commuter", days=1, dt_s=0.5, seed=7)
    out_dir = tmp_path / "viewer"
    export_schedule(sched, out_dir, formats=("npz",))
    geo_files = sorted(out_dir.rglob("*_geo.json"))
    assert len(geo_files) >= 2
    with pytest.raises(ValueError, match="max_trips must be at least 1"):
        build_map_viewer_html(out_dir, cache_dir=tmp_path / "vc", provider=provider, max_trips=0)  # embedded one trip
    one = build_map_viewer_html(out_dir, cache_dir=tmp_path / "vc", provider=provider, max_trips=1)
    assert '"trip_count":1' in one.replace(" ", "")
    geo_files[0].unlink()
    with pytest.warns(UserWarning, match="1 trip.s. listed in the manifest have no map trace file"):
        build_map_viewer_html(out_dir, cache_dir=tmp_path / "vc", provider=provider)
    # ... the cached background is rebuilt when the street graph file it was cut from changes
    bm_cache = tmp_path / "bm"
    bm_cache.mkdir()
    graph_file = bm_cache / "metro_detroit_north.graphml"
    graph_file.write_text("first download")
    first = extract_vector_basemap(METRO_DETROIT_NORTH, cache_dir=bm_cache, provider=OSMnxRouteProvider(graph=_build_synthetic_detroit_graph(), cache_dir=bm_cache))
    bigger = _build_synthetic_detroit_graph()
    bigger.add_node(9001, y=42.40, x=-83.30)
    bigger.add_node(9002, y=42.45, x=-83.35)
    bigger.add_edge(9001, 9002, length=6900.0, highway="motorway", maxspeed="70 mph", speed_mps=31.3, travel_time=220.0, name="I-96")
    # ... two different roads between the same pair of junctions are both drawn
    bigger.add_edge(9001, 9002, length=9400.0, highway="motorway", maxspeed="70 mph", speed_mps=31.3, travel_time=300.0, name="I-96 Loop")
    same = extract_vector_basemap(METRO_DETROIT_NORTH, cache_dir=bm_cache, provider=OSMnxRouteProvider(graph=bigger, cache_dir=bm_cache))
    assert same == first  # the graph file is unchanged: the cached background is used
    graph_file.write_text("second download, more roads")
    second = extract_vector_basemap(METRO_DETROIT_NORTH, cache_dir=bm_cache, provider=OSMnxRouteProvider(graph=bigger, cache_dir=bm_cache))
    count = lambda bm: sum(len(v) for v in bm["layers"].values())
    assert count(second) == count(first) + 2 and second["graph_stamp"] != first["graph_stamp"]
    # ... and the first wheel notch on a wide region moves the zoom by one notch, not to a fixed floor
    assert "cam.scale = clampScale(cam.scale * factor, cam.scale);" in one
    assert "Math.max(500, Math.min(90000, cam.scale * factor))" not in one

    # R33: one unreadable search result does not cost the others, and a limit below 1 is a limit of 1
    good = {"geometry": {"coordinates": [-83.05, 42.33]}, "properties": {"name": "Detroit", "state": "Michigan", "country": "United States"}}
    bad = {"geometry": {"coordinates": ["east", "north"]}, "properties": {"name": "Broken"}}
    features = [bad, good, dict(good, properties=dict(good["properties"], name="Detroit Zoo"), geometry={"coordinates": [-83.16, 42.48]})]
    monkeypatch.setattr(geocoding_mod.requests, "get", lambda url, **kw: _FakeHttp(200, {"features": features} if "photon" in url else []))
    found = geocoding_mod.geocode_search("zzz nowhere town", cache_dir=tmp_path / "geo", limit=6)
    assert [r["short_name"].split(",")[0] for r in found] == ["Detroit", "Detroit Zoo"]
    assert len(geocoding_mod.geocode_search("zzz nowhere town", cache_dir=tmp_path / "geo2", limit=-1)) == 1  # was 1 short of all

    # R34: a failed network call ends the CLI with one line, not a stack trace
    def no_network(args):
        try:
            raise OSError("Tunnel connection failed: 403 Forbidden")
        except OSError as inner:
            raise requests.exceptions.ProxyError("HTTPSConnectionPool(host='overpass-api.de', port=443): Max retries exceeded") from inner

    monkeypatch.setattr(cli_mod, "_dispatch", no_network)
    assert cli_mod.main(["trip", "--from", "royal_oak_home", "--to", "downtown_detroit"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: could not reach a map or routing service (ProxyError") and "Traceback" not in err
    assert "--cache-dir" in err and len(err.strip().splitlines()) == 1
    # ... while a real programming error still shows itself
    monkeypatch.setattr(cli_mod, "_dispatch", lambda args: [][1])
    with pytest.raises(IndexError):
        cli_mod.main(["trip", "--from", "royal_oak_home", "--to", "downtown_detroit"])


def test_regression_low_severity_web_findings(tmp_path: Path) -> None:
    """W26-W31: page details (run under Node), the UI server's error answers, demo commands and the workflows."""
    import http.client
    import json
    import shutil
    import subprocess
    import threading
    from http.server import ThreadingHTTPServer

    import pytest

    from drivecycle_gen.web import _make_handler, serialize_schedule_for_ui

    root = Path(__file__).resolve().parents[1]

    # W31: the UI server tells a bad request (400) from its own failure (500) and refuses huge bodies unread
    state = _ui_state_with_synthetic_roads(tmp_path)

    def run_trip(body):
        if body.get("explode"):
            raise RuntimeError("cycle failed validation")
        raise ValueError("load_factor must be between 1 and 3.6")

    state.run_trip = run_trip  # type: ignore[method-assign]
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state, bind_host="127.0.0.1"))
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def post(body: bytes | None, declared: int | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.putrequest("POST", "/api/run/trip")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", str(declared if declared is not None else len(body or b"")))
        conn.endheaders(body)
        resp = conn.getresponse()
        text = resp.read().decode()
        conn.close()
        return resp.status, json.loads(text)["error"]

    try:
        assert post(b"{}") == (400, "load_factor must be between 1 and 3.6")
        status, msg = post(b'{"explode": true}')
        assert status == 500 and msg == "RuntimeError: cycle failed validation"
        status, msg = post(b'{"a": ')
        assert status == 400 and msg.startswith("Request body is not valid JSON")
        assert post(b"[1, 2]") == (400, "Request body must be a JSON object")
        status, msg = post(None, declared=60_000_000)  # 60 MB used to be read into memory
        assert status == 413 and "limit is 1,000,000" in msg
    finally:
        server.shutdown()
        server.server_close()

    # W30: the plotted profile reaches the peak speed printed beside it
    provider = OSMnxRouteProvider(graph=_build_synthetic_detroit_graph())
    sched = generate_schedule(METRO_DETROIT_NORTH, provider, persona="nightly_commuter", days=1, dt_s=0.5, seed=7)
    payload = serialize_schedule_for_ui(sched, title="t", max_points=60)
    true_peak = max(float(c.vel_mps.max()) for c in sched.cycles.values()) * 3.6
    assert abs(max(payload["prof"]["speed_kph"]) - true_peak) < 0.06
    # ... and never runs backwards, not by the 10 m a rounded stop position used to
    assert all(b >= a for a, b in zip(payload["prof"]["dist_km"], payload["prof"]["dist_km"][1:]))
    # ... and the demo's commands say how its trips were run
    demo = json_loads_file(root / "docs" / "demo_data.json")
    for preset in demo["presets"]:
        cmd, params = preset["cli_command"], preset["params"]
        dt = "0.5" if preset["preset_id"] == "detroit_la_cross_country" else "0.2"
        assert cmd.endswith(f" --dt {dt}"), preset["preset_id"]
        if params["mode"] == "road-trip":
            # Its trips stop at real stations, so the command must not turn the lookup off
            assert " --no-overpass" not in cmd and preset["station_search"]["live"] and preset["station_search"]["complete"]
            assert not any(st.get("made_up") for st in preset["stops"]), preset["preset_id"]
            assert (" --no-plug" in cmd) == (params["stop_mode"] in ("park", "refuel")), preset["preset_id"]
    assert "--dt 0.35  # closest CLI command; not reproduced:" in demo["sample_fleet"]["cli_command"]

    # W29: the oldest supported Python is tested, and the site is published only from a commit that passes.
    # The merge rule on main waits for a check named exactly "pytest".
    ci = (root / ".github" / "workflows" / "ci.yml").read_text()
    pages = (root / ".github" / "workflows" / "pages.yml").read_text()
    assert 'python-version: "3.12"' in ci and "\n    name: pytest\n" in ci and "workflow_call:" in ci
    assert 'requires-python = ">=3.12"' in (root / "pyproject.toml").read_text()
    assert "uses: ./.github/workflows/ci.yml" in pages and "needs: test" in pages
    assert "enablement: true\n" not in pages.replace('("enablement: true")', "")
    # Publishing is a job of its own: repeating it must not upload the site a second time
    publish = pages.split("\n  deploy:\n")[1]
    assert "needs: upload" in publish and "actions/deploy-pages@" in publish and "upload-pages-artifact" not in publish

    # W26-W28, W31 in the page itself
    ui = (root / "docs" / "index.html").read_text()
    assert "mapGl.on('mouseenter', 'stops-circle'" not in ui and ui.count("mapGl.on('mouseenter'") == 1
    assert "+${s.grade_max_pct.toFixed(1)}%" not in ui
    assert "window.addEventListener('keydown', handleGlobalEscape);" in ui
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is needed to execute the page's functions")
    proc = subprocess.run(
        [node, str(root / "tests" / "ui_page_harness.js"), str(root / "docs")], capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, proc.stderr
    res = json.loads(proc.stdout)
    assert res["signed_pct"] == ["-0.1%", "+4.2%", "0.0%", "0.0%"]  # was "+-0.1%"
    phone, desktop = res["chart_header"]["phone"], res["chart_header"]["desktop"]
    assert phone["k"] < 1.0 and phone["left_end"] < phone["right_start"] and phone["right_end"] <= phone["x1"] + 1e-6
    assert desktop["k"] == 1 and abs(desktop["right_end"] - desktop["x1"]) < 1e-6
    units = res["unit_inputs"]
    assert units["imp"] == {"label": "EV Range (mi)", "stop_label": "Stop Interval (mi)", "shown": "280"}
    assert units["met"] == {"label": "EV Range (km)", "stop_label": "Stop Interval (km)", "shown": "451", "miles": 280}
    assert abs(units["typed"]["miles"] - 310.69) < 0.01 and units["typed"]["stop_km"] == 200
    assert units["again"] == {"shown": "311", "stop_shown": "124", "stop_km": 200}
    assert units["round_trip"] == {"shown": "280", "miles": 280}  # switching back and forth does not drift
    # The figures of the user's own car: blank sends nothing and shows the segment's average
    own = res["own_car"]
    blank, given = own["own_blank"], own["own_set"]
    assert set(blank["sent"].values()) == {None} and blank["cli"] == "" and blank["state"] == "Optional" and blank["weight_used"] == 4000
    assert blank["hints"] == ["Auto 4000", None, "39.36", "0.2284", "0.01937"] and blank["range_hint"] == "Auto (EPA)"
    assert given["sent"] == {
        "test_weight_lbs": 4250, "battery_kwh": 75, "road_load_a_lbf": 27.02, "road_load_b_lbf_per_mph": 0.2873, "road_load_c_lbf_per_mph2": 0.0122
    }
    assert given["cli"] == " --test-weight-lbs 4250 --road-load 27.02,0.2873,0.0122 --battery-kwh 75"
    assert given["state"] == "In use" and given["range_hint"] == "From battery" and given["weight_used"] == 4250 and not given["warn"]
    # shown in kg and newtons, sent in pounds; switching back and forth changes nothing
    metric = own["own_metric"]
    assert metric["shown"][:3] == ["1928", "75", "120.19"] and metric["labels"][:3] == ["Test Weight (kg)", "Usable Battery (kWh)", "A (N)"]
    assert metric["sent"] == given["sent"] == own["own_back"]["sent"] and own["own_back"]["shown"] == given["shown"]
    assert abs(own["own_typed_kg"] - 4409.2) < 0.1
    assert own["own_in_fleet"] == "" and own["own_after_fleet"] == given["cli"]  # kept across a visit to the Fleet tab
    # two of the three road-load figures are of no use: the page says so and leaves them out of the command
    assert own["own_two_of_three"]["warn"] and "--road-load" not in own["own_two_of_three"]["cli"]
    # a gasoline car has no battery to set, and a battery typed for an electric car does not come back later
    gas = own["own_gas"]
    assert gas["battery_hidden"] and gas["shown"][1] == "" and gas["cli"] == " --test-weight-lbs 4250 --road-load 27.02,-0.2,0.0122"
    # The driver's own cruising and passing speeds: blank leaves them to the style and sends nothing
    spd = res["speed_settings"]
    assert spd["blank"]["cruise_mph"] is None and spd["blank"]["pass_mph"] is None and spd["blank"]["cli"] == ""
    assert spd["blank"]["hints"] == ["Style (13)", "Style (12.5)"] and spd["blank"]["summary"] == ""
    assert spd["blank"]["labels"] == ["Cruise Over Limit (mph)", "Passing Speed-Up (mph)"]
    assert (spd["set_mph"]["cruise_mph"], spd["set_mph"]["pass_mph"]) == (5, 0)  # 0 is a setting, not a blank
    assert spd["set_mph"]["cli"] == " --cruise-over-mph 5 --passing-boost-mph 0"
    assert spd["set_mph"]["summary"] == " · cruise +5 mph · pass +0"
    # shown in km/h, sent in mph; the style's own values in the hints follow the unit too
    assert (spd["in_kph"]["cruise"], spd["in_kph"]["pass"]) == ("8", "0") and spd["in_kph"]["cruise_mph"] == 5
    assert spd["in_kph"]["labels"] == ["Cruise Over Limit (kph)", "Passing Speed-Up (kph)"]
    assert spd["in_kph"]["hints"] == ["Style (20.9)", "Style (20.1)"]
    # a value outside what the simulator accepts is brought to the nearest it does
    assert (spd["clamped"]["cruise_mph"], spd["clamped"]["pass_mph"]) == (25, 0)
    assert (spd["clamped"]["cruise"], spd["clamped"]["pass"]) == ("40.2", "0")
    assert (spd["back"]["cruise"], spd["back"]["pass"], spd["back"]["cruise_mph"], spd["back"]["pass_mph"]) == ("5", "6", 5, 6)
    assert spd["in_fleet_tab"] == [None, None] and spd["after_fleet_tab"] == [5, 6]  # kept across a visit to Fleet
    # in a fleet the same two fields are caps, and say so
    assert spd["fleet"]["labels"] == ["Max Cruise Over Limit (mph)", "Max Passing Speed-Up (mph)"]
    assert spd["fleet"]["hints"] == ["Each driver's own"] * 2 and "cap for the whole fleet" in spd["fleet"]["note"]
    assert spd["fleet"]["cli"] == " --cruise-over-mph 5 --passing-boost-mph 6" and spd["fleet"]["summary"].startswith(" · max cruise +5 mph")
    assert spd["drawn"]["hints"] == ["Style (drawn)"] * 2 and spd["drawn"]["cli"] == " --cruise-over-mph 5 --passing-boost-mph 6"
    assert res["escape"] == {"while_typing": 0, "elsewhere": 1}
    assert res["hover_handlers"] == [
        "mouseenter stops-circle", "mouseleave stops-circle", "mouseenter fleet-pois-circle", "mouseleave fleet-pois-circle",
    ]


def test_app_mode_stops_with_its_last_browser_window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`drivecycle-gen ui --app`, which the double-click launchers run, lives as long as its browser window."""
    import http.client
    import json
    import socket
    import threading
    import time

    import pytest

    import drivecycle_gen.web as web
    from drivecycle_gen.app_window import AppWindowWatch, websocket_accept

    # When to stop, on a clock the test moves
    now = [0.0]
    watch = AppWindowWatch(clock=lambda: now[0])
    watch.page_requested()
    now[0] = 1e6
    assert not watch.should_stop()  # no page has opened yet: the browser may be slow, or never start
    watch.page_opened()
    watch.page_opened()
    watch.page_gone()
    now[0] += 1e6
    assert not watch.should_stop()  # one of two tabs is still open
    watch.page_gone()
    assert not watch.should_stop()
    now[0] += 3.1
    assert watch.should_stop()
    watch.page_requested()  # a reload: the page is asked for again, and connects once its scripts have loaded
    assert not watch.should_stop()
    now[0] += 30.0
    assert not watch.should_stop()
    watch.page_opened()
    now[0] += 1e6
    assert not watch.should_stop()

    assert websocket_accept("dGhlIHNhbXBsZSBub25jZQ==") == "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="  # RFC 6455's example

    # The real server
    opened: list[str] = []
    monkeypatch.setattr(web.webbrowser, "open", lambda url: opened.append(url) or True)
    monkeypatch.setattr(web, "AppWindowWatch", lambda: AppWindowWatch(closed_grace_s=0.2))
    other_program = socket.create_server(("127.0.0.1", 0))
    taken = other_program.getsockname()[1]

    def health(port: int) -> dict:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/api/health")
        info = json.loads(conn.getresponse().read())
        conn.close()
        return info

    def open_page(port: int, origin: str | None = None) -> tuple[socket.socket, bytes]:
        conn = socket.create_connection(("127.0.0.1", port), timeout=5)
        conn.sendall(
            f"GET /api/window HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nOrigin: {origin or f'http://127.0.0.1:{port}'}\r\n"
            "Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n".encode()
        )
        return conn, conn.recv(4096)

    try:
        # Without --app a port in use is an error that names the option
        with pytest.raises(ValueError, match="--port"):
            web.serve_ui(port=taken, cache_dir=str(tmp_path / "cache"))

        # With it the next free port is used. Starting asks for no name lookup, which can take half a minute
        lookups: list[str] = []
        monkeypatch.setattr(socket, "getfqdn", lambda name="": lookups.append(name) or name)
        app = threading.Thread(
            target=web.serve_ui, kwargs={"port": taken, "cache_dir": str(tmp_path / "cache"), "app": True}, daemon=True
        )
        monkeypatch.setattr(web, "is_same_studio", lambda url, instance: False)
        app.start()
        deadline = time.monotonic() + 10.0
        while not opened and time.monotonic() < deadline:
            time.sleep(0.02)
        port = int(opened[0].rsplit(":", 1)[1])
        assert taken < port < taken + 20
        assert health(port)["app_window"] is True
        assert not lookups
        monkeypatch.undo()
        monkeypatch.setattr(web.webbrowser, "open", lambda url: opened.append(url) or True)

        # A second start opens the app that is running, and returns
        web.serve_ui(port=port, cache_dir=str(tmp_path / "cache"), app=True)
        assert opened[1:] == [f"http://127.0.0.1:{port}"]

        # Another site's page cannot hold the app open, or close it
        conn, answer = open_page(port, origin="https://evil.example")
        assert b" 403 " in answer.split(b"\r\n", 1)[0]
        conn.close()

        first, answer = open_page(port)
        assert answer.startswith(b"HTTP/1.1 101 ") and b"s3pPLMBiTxaQ9kYGzzhZRbK+xOo=" in answer
        second, _ = open_page(port)
        first.close()

        # Firefox pings when the network changes, and drops a connection whose ping gets no answer. Neither a
        # ping nor a message is the page closing, however the bytes are split up
        def frame(opcode: int, payload: bytes, mask: bytes = b"\x11\x22\x33\x44") -> bytes:
            n = len(payload)
            size = bytes([0x80 | n]) if n < 126 else bytes([0xFE]) + n.to_bytes(2, "big")
            return bytes([0x80 | opcode]) + size + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload))

        second.sendall(frame(0x9, b""))
        assert second.recv(100) == b"\x8a\x00"
        for piece in (frame(0x1, b"x" * 3000) + frame(0xA, b"") + frame(0x9, b"hello")[:4], frame(0x9, b"hello")[4:]):
            second.sendall(piece)
            time.sleep(0.05)
        assert second.recv(100) == b"\x8a\x05hello"
        app.join(timeout=1.5)
        assert app.is_alive()

        # A closing frame is answered, and ends it even while the connection itself is still open
        second.sendall(frame(0x8, b"\x03\xe9"))
        assert second.recv(100) == b"\x88\x00"
        app.join(timeout=10.0)
        assert not app.is_alive()
        second.close()
    finally:
        other_program.close()

    # The published page has no server to hold on to, and a plain `ui` does not ask for it
    root = Path(__file__).resolve().parents[1]
    page = (root / "docs" / "index.html").read_text()
    assert "if (health.app_window) connectAppWindow();" in page and page.count("connectAppWindow()") == 2

    # Every launcher starts app mode, and reaches its system with line endings that work there
    for name in ("launch.sh", "Launch DriveCycle Studio.bat"):
        assert "-m drivecycle_gen.cli ui --app" in (root / name).read_text()
    assert "./launch.sh" in (root / "Launch DriveCycle Studio.command").read_text()
    for name in ("launch.sh", "Launch DriveCycle Studio.command"):
        assert b"\r" not in (root / name).read_bytes()
    rules = (root / ".gitattributes").read_text().split("\n")
    assert {"*.bat      text eol=crlf", "*.command  text eol=lf", "*.sh       text eol=lf"} <= set(rules)


def test_colorado_fleet_homes_are_spread_over_the_metro_area(tmp_path: Path) -> None:
    """Colorado drivers live around Denver, not all in one Lakewood street, in the sample fleet and the UI alike."""
    import json
    from itertools import combinations

    from drivecycle_gen.city_fleet import _haversine_km, expand_curated_fleet_region
    from drivecycle_gen.personas import FLEET_ARCHETYPES, PERSONAS
    from drivecycle_gen.regions import US_CROSS_COUNTRY
    from drivecycle_gen.scheduler import _compatible_personas_for_region

    homes = [a for a in COLORADO_I70_CORRIDOR.anchors.values() if a.location_type == "home"]
    assert len(homes) >= 6
    assert min(_haversine_km(a.lat, a.lon, b.lat, b.lon) for a, b in combinations(homes, 2)) > 8.0
    # Every home has a built-in driver, who shops near home instead of across town
    local = [PERSONAS[n] for n in _compatible_personas_for_region(COLORADO_I70_CORRIDOR)]
    assert {p.home_id for p in local} == {h.id for h in homes}
    for per in local:
        home = COLORADO_I70_CORRIDOR.anchors[per.home_id]
        shops = [COLORADO_I70_CORRIDOR.anchors[e] for e in per.errand_ids]
        assert min(_haversine_km(home.lat, home.lon, s.lat, s.lon) for s in shops) < 10.0, per.name

    # The published sample fleet: six drivers, six homes, one of each routine
    root = Path(__file__).resolve().parents[1]
    sample = json.loads((root / "docs" / "demo_data.json").read_text())["sample_fleet"]["fleet"]["drivers"]
    assert {d["home_id"] for d in sample} == {h.id for h in homes[:6]} and len(sample) == 6
    assert {d["archetype"] for d in sample} == set(FLEET_ARCHETYPES)

    # A six-driver fleet started from the UI uses the same six homes
    _, drivers, _ = expand_curated_fleet_region(
        COLORADO_I70_CORRIDOR, n_drivers=6, rng=np.random.default_rng(3), cache_dir=tmp_path, use_overpass=False
    )
    assert [d["home_id"] for d in drivers] == [d["home_id"] for d in sample]

    # More homes in Denver than in Detroit must not move the cross-country fleet, which starts from Detroit
    _, _, summary = expand_curated_fleet_region(
        US_CROSS_COUNTRY, n_drivers=6, rng=np.random.default_rng(3), cache_dir=tmp_path, use_overpass=False
    )
    assert abs(summary["center_lat"] - 42.5) < 0.2 and abs(summary["center_lon"] + 83.15) < 0.2


def test_epa_validation_script_reads_the_lab_tests_correctly(tmp_path: Path) -> None:
    """`scripts/validate_epa_cycles.py`: units, hybrids and unusable rows are sorted out before anything is compared."""
    import importlib.util

    import pytest

    path = Path(__file__).resolve().parents[1] / "scripts" / "validate_epa_cycles.py"
    spec = importlib.util.spec_from_file_location("validate_epa_cycles", path)
    assert spec and spec.loader
    val = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(val)

    def row(car: str, test: str, fe: str, fuel: str = "61", derived: str = "No") -> dict[str, str]:
        electric = fuel == "62"
        return {
            "Represented Test Veh Make": "X", "Represented Test Veh Model": car, "Test Vehicle ID": car,
            "Test Veh Configuration #": "0", "RND_ADJ_FE": fe, "Equivalent Test Weight (lbs.)": "4000",
            "Target Coef A (lbf)": "30", "Target Coef B (lbf/mph)": "0.1", "Target Coef C (lbf/mph**2)": "0.018",
            "Analytically Derived FE?": derived, "Test Fuel Type Cd": fuel,
            "Test Category": "CD" if electric else test, "Test Procedure Description": test if electric else "",
        }

    city, highway = "Charge Depleting UDDS", "Charge Depleting Highway"
    tests = val.collect_tests([
        row("gas", "FTP", "28"), row("gas", "FTP", "32"), row("gas", "HWY", "45"),
        row("hybrid", "FTP", "60"), row("hybrid", "HWY", "58"),
        row("unclear", "FTP", "40"), row("unclear", "HWY", "47"),
        row("named hybrid", "FTP", "22"), row("named hybrid", "HWY", "30"),
        row("calculated", "FTP", "30", derived="Yes"), row("calculated", "HWY", "45"),
        row("mpge", city, "168.5", "62"), row("mpge", highway, "134.8", "62"),
        row("kwh", city, "20", "62"), row("kwh", highway, "25", "62"),
        row("placeholder", city, "999", "62"), row("placeholder", highway, "999", "62"),
    ])
    got = {(t["car"][2:], t["cycle"]): (t["powertrain"], round(t["measured"], 3)) for t in tests}
    assert got == {
        ("gas", "city"): ("ice", round((33.7 / 28 + 33.7 / 32) / 2, 3)), ("gas", "highway"): ("ice", round(33.7 / 45, 3)),
        ("hybrid", "city"): ("hybrid", round(33.7 / 60, 3)), ("hybrid", "highway"): ("hybrid", round(33.7 / 58, 3)),
        ("named hybrid", "city"): ("hybrid", round(33.7 / 22, 3)), ("named hybrid", "highway"): ("hybrid", round(33.7 / 30, 3)),
        ("mpge", "city"): ("bev", 0.2), ("mpge", "highway"): ("bev", 0.25),
        ("kwh", "city"): ("bev", 0.2), ("kwh", "highway"): ("bev", 0.25),
    }

    # A steady 36 mph for 100 s between two 10 s ramps is 1.1 miles; the wheel energy has a closed form
    trace = tmp_path / "t.txt"
    speeds = [3.6 * s for s in range(10)] + [36.0] * 101 + [36.0 - 3.6 * s for s in range(1, 11)]
    trace.write_text("T.TXT\tTest\nTest Time, secs Target Speed, mph\n" + "".join(f"{i}\t{v:.1f}\n" for i, v in enumerate(speeds)))
    cyc = val.load_trace(trace, 0.5)
    miles = cyc.vel_mps.sum() * 0.5 / 1609.344
    assert miles == pytest.approx(1.1, rel=1e-3)
    kinetic_kwh = 1.04 * 0.5 * 4000 * 0.45359237 * (36.0 / 2.23693629) ** 2 / 3.6e6
    assert val.wheel_energy_kwh_per_mi(cyc, 4000.0, 0.0, 0.0, 0.0) * miles == pytest.approx(kinetic_kwh, rel=1e-3)


def test_gasoline_engines_are_calibrated_per_segment_and_tank_follows() -> None:
    """Each segment has its own gasoline engine: big vehicles idle thirstier, and a tank still gives the rated range."""
    from typing import get_args

    import pytest

    from drivecycle_gen.models import DriveCycle, VehicleSegment
    from drivecycle_gen.vehicle import GASOLINE_ENGINE_CALIBRATION, build_vehicle_spec, estimate_cycle_energy

    assert set(GASOLINE_ENGINE_CALIBRATION) == set(get_args(VehicleSegment))

    def steady(mph: float, n: int = 601) -> DriveCycle:
        return DriveCycle(
            trip_id="steady", time_s=np.arange(n, dtype=float), vel_mps=np.full(n, mph / 2.23693629), accel_mps2=np.zeros(n),
            grade_pct=np.zeros(n), ambient_temp_c=np.full(n, 20.0), dt_s=1.0, elevation_m=np.zeros(n),
        )

    idle_gal: dict[str, float] = {}
    for segment, engine in GASOLINE_ENGINE_CALIBRATION.items():
        ice = build_vehicle_spec(segment, "ice")
        res = estimate_cycle_energy(steady(55.0), ice)
        fuel_kw = res["trip_fuel_gal"] * 33.7 / (601 / 3600.0)
        assert 0.28 <= (float(res["wheel_power_kw"][0]) + 0.3) / fuel_kw <= 0.33
        # Rated range is mixed driving, so a steady 55 mph goes further on a tank, by about the same in every segment
        assert 1.3 <= res["mpg"] * ice.usable_fuel_gal / ice.fuel_range_mi <= 1.5
        # At cruising speeds a hybrid of the same segment still uses less fuel
        for mph in (55.0, 65.0, 75.0):
            hybrid_mpg = estimate_cycle_energy(steady(mph), build_vehicle_spec(segment, "hybrid"))["mpg"]
            assert hybrid_mpg > estimate_cycle_energy(steady(mph), ice)["mpg"], (segment, mph)

        idle_gal[segment] = estimate_cycle_energy(steady(0.0, 3601), ice)["trip_fuel_gal"]
        accessories_kw = 0.3 / 0.20  # accessory load at the model's 20% floor for a standing engine
        assert idle_gal[segment] == pytest.approx((engine.idle_fuel_kw + accessories_kw) * 3601 / 3600 / 33.7, abs=0.002)
    assert idle_gal["compact_car"] < idle_gal["midsize_suv"] < idle_gal["light_duty_truck"]


def test_hybrids_are_calibrated_per_segment_for_city_and_highway() -> None:
    """The city figure applies at low speed, the highway one at high speed, and plug-ins running on fuel use the same."""
    from typing import get_args

    import pytest

    from drivecycle_gen.models import VehicleSegment
    from drivecycle_gen.vehicle import HYBRID_CALIBRATION, build_vehicle_spec, propulsion_efficiency_vs_speed

    assert set(HYBRID_CALIBRATION) == set(get_args(VehicleSegment))
    v = np.array([20.0, 40.0, 65.0, 90.0, 120.0]) / 3.6
    per_segment = {s: propulsion_efficiency_vs_speed(v, "hybrid", s) for s in HYBRID_CALIBRATION}
    ref = per_segment["compact_car"]
    ref_cal = HYBRID_CALIBRATION["compact_car"]
    for segment, cal in HYBRID_CALIBRATION.items():
        ratio = per_segment[segment] / ref
        assert ratio[:2] == pytest.approx(cal.city_efficiency_scale / ref_cal.city_efficiency_scale, rel=1e-6)
        assert ratio[3:] == pytest.approx(cal.highway_efficiency_scale / ref_cal.highway_efficiency_scale, rel=1e-6)
        assert min(ratio[1], ratio[3]) - 1e-9 <= ratio[2] <= max(ratio[1], ratio[3]) + 1e-9
        assert propulsion_efficiency_vs_speed(v, "phev", segment) == pytest.approx(per_segment[segment])

    # Truck-based hybrids recover less braking energy, unless the caller sets it
    assert build_vehicle_spec("large_suv", "hybrid").regen_efficiency < build_vehicle_spec("compact_suv", "hybrid").regen_efficiency
    assert build_vehicle_spec("large_suv", "hybrid", regen_efficiency=0.6).regen_efficiency == 0.6


def test_epa_validation_weights_cars_by_sales() -> None:
    """A car that sells ten times as much counts ten times as much, and the fit returns the engine that fits that mix."""
    import importlib.util

    import pytest

    path = Path(__file__).resolve().parents[1] / "scripts" / "validate_epa_cycles.py"
    spec = importlib.util.spec_from_file_location("validate_epa_cycles", path)
    assert spec and spec.loader
    val = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(val)

    def segment(name: str, powertrain: str = "ice") -> str | None:
        return val.nameplate_segment(name, powertrain)

    assert segment("Ford F150 PICKUP 4WD") == "light_duty_truck"
    assert segment("TOYOTA COROLLA CROSS") == "compact_suv" and segment("TOYOTA COROLLA XSE") == "compact_car"
    assert segment("CHEVROLET CORVETTE E-RAY") is None and segment("Ferrari 296 GTB") is None
    # The Sequoia is only sold as a hybrid
    assert segment("TOYOTA SEQUOIA 4WD") is None and segment("TOYOTA SEQUOIA 4WD", "hybrid") == "large_suv"

    def car(name: str, cycle: str, measured: float, predicted: float) -> dict[str, object]:
        return {"car": name, "powertrain": "ice", "cycle": cycle, "measured": measured, "predicted": predicted}

    now = val.GASOLINE_ENGINE_CALIBRATION["midsize_car"]
    idle_per_kw = {"city": 0.015, "highway": 0.0005}
    moving = {"city": 1.0, "highway": 0.7}  # fuel apart from idling, before any efficiency scale

    def lab(scale: float, idle_kw: float, cycle: str) -> float:
        return moving[cycle] / scale + idle_kw * idle_per_kw[cycle]

    tests = []
    for cyc in ("city", "highway"):
        predicted = lab(now.efficiency_scale, now.idle_fuel_kw, cyc)
        tests += [car("NISSAN ALTIMA SV", cyc, lab(1.2, 5.0, cyc), predicted), car("Ford Mustang", cyc, lab(0.9, 20.0, cyc), predicted)]
        # One rare extreme version does not move the nameplate, whose middle version counts
        tests += [car("Ford Mustang", cyc, lab(0.9, 20.0, cyc), predicted), car("Ford Mustang GTD", cyc, 9.0, predicted)]

    only_altima = val.nameplate_results(tests, {"Nissan Altima": 50_000.0, "Ford Mustang": 1e-6})
    assert val.fit_engine(only_altima, "midsize_car", idle_per_kw) == pytest.approx((1.2, 5.0), rel=1e-4)
    mixed = val.nameplate_results(tests, {"Nissan Altima": 50_000.0, "Ford Mustang": 5_000.0})
    scale, idle_kw = val.fit_engine(mixed, "midsize_car", idle_per_kw)
    assert 1.0 / scale == pytest.approx((10 / 1.2 + 1 / 0.9) / 11, rel=1e-6) and idle_kw == pytest.approx((10 * 5.0 + 20.0) / 11, rel=1e-6)

    # A nameplate sold both ways is split between its gasoline and its hybrid share (Honda: 44% of Accords are hybrids)
    def hybrid(name: str, cycle: str, city_scale: float, highway_scale: float) -> dict[str, object]:
        low, high = {"city": (0.5, 0.1), "highway": (0.1, 0.6)}[cycle]  # fuel at low and high speed, before any scale
        return {**car(name, cycle, low / city_scale + high / highway_scale, low + high), "powertrain": "hybrid",
                "low_speed": low, "high_speed": high}

    both = [car("HONDA ACCORD", c, 1.0, 1.0) for c in moving] + [hybrid("HONDA ACCORD HYBRID", c, 0.8, 1.1) for c in moving]
    for powertrain, weight in (("ice", 56.0), ("hybrid", 44.0)):
        accord = val.nameplate_results(both, {"Honda Accord": 100.0}, powertrain)
        assert [r["weight"] for r in accord] == pytest.approx([weight])

    # The hybrid fit returns the two scales the cars were made with; a plug-in version does not count
    assert val.fit_hybrid(accord) == pytest.approx((0.8, 1.1), rel=1e-6)
    rav4 = [hybrid("TOYOTA RAV4 HYBRID AWD", c, 0.9, 1.0) for c in moving] + [hybrid("TOYOTA RAV4 PHEV AWD", c, 0.5, 0.5) for c in moving]
    assert val.fit_hybrid(val.nameplate_results(rav4, {"Toyota RAV4": 1.0}, "hybrid")) == pytest.approx((0.9, 1.0), rel=1e-6)


def _page_harness_result() -> dict:
    """What tests/ui_page_harness.js saw when it ran the page's own functions."""
    import json
    import shutil
    import subprocess

    import pytest

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is needed to execute the page's functions")
    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [node, str(root / "tests" / "ui_page_harness.js"), str(root / "docs")], capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_fleet_workers_start_after_the_map_library_was_used_in_a_finished_thread(monkeypatch) -> None:
    """The app's second fleet ran for ever: its workers crashed at launch and the parent kept writing to them."""
    import threading

    from pyproj import CRS

    import drivecycle_gen.scheduler as scheduler_mod

    prov = OSMnxRouteProvider(graph=_build_synthetic_detroit_graph())
    args = dict(n_drivers=4, days=1, dt_s=2.0, seed=11, workers=2)

    def in_thread(fn):
        """As the app does it: every job runs in a thread of its own."""
        box: list[object] = []
        th = threading.Thread(target=lambda: box.append(fn()), daemon=True)
        th.start()
        th.join(120.0)
        assert not th.is_alive(), "the fleet never finished"
        return box[0]

    in_thread(lambda: CRS.from_epsg(32617).to_wkt())  # what a street-graph job leaves behind
    fleet = in_thread(lambda: generate_fleet(METRO_DETROIT_NORTH, prov, **args))
    assert fleet.fleet_manifest["workers_used"] == 2, "the workers could not start, so the fleet ran on one core"

    # Workers that die at launch end in the one-core fallback with the same result, and leave no file behind
    made: list[str] = []
    real_mkstemp = scheduler_mod.tempfile.mkstemp

    def mkstemp(**kwargs):
        fd, path = real_mkstemp(**kwargs)
        made.append(path)
        return fd, path

    monkeypatch.setattr(scheduler_mod.tempfile, "mkstemp", mkstemp)
    monkeypatch.setattr(scheduler_mod, "_fleet_worker_init_from_file", abs)  # fails in the worker: abs("path")
    fallback = in_thread(lambda: generate_fleet(METRO_DETROIT_NORTH, prov, **args))
    assert fallback.fleet_manifest["workers_used"] == 1
    assert [d["distance_km"] for d in fallback.fleet_manifest["drivers"]] == [d["distance_km"] for d in fleet.fleet_manifest["drivers"]]
    assert made and not any(Path(p).exists() for p in made)


def test_one_bad_draw_is_drawn_again_instead_of_failing_the_fleet(monkeypatch) -> None:
    """A trip that fails its self-check is simulated again; one that always fails still stops the run."""
    import pytest

    import drivecycle_gen.scheduler as scheduler_mod

    prov = OSMnxRouteProvider(graph=_build_synthetic_detroit_graph())
    args = dict(region=METRO_DETROIT_NORTH, route_provider=prov, persona="nightly_commuter", days=1, dt_s=1.0, seed=3)
    real = scheduler_mod.synthesize_drive_cycle
    seen: list[str] = []

    def bad(cycle):
        cycle.accel_mps2 = cycle.accel_mps2 + 0.5  # no longer the derivative of the speed
        return cycle

    def first_draw_bad(**kwargs):
        seen.append(kwargs["trip_id"])
        cycle = real(**kwargs)
        return bad(cycle) if seen.count(kwargs["trip_id"]) == 1 else cycle

    monkeypatch.setattr(scheduler_mod, "synthesize_drive_cycle", first_draw_bad)
    sched = generate_schedule(**args)
    assert sched.cycles and all(seen.count(tid) == 2 and c.validate() == [] for tid, c in sched.cycles.items())

    monkeypatch.setattr(scheduler_mod, "synthesize_drive_cycle", lambda **kw: bad(real(**kw)))
    with pytest.raises(RuntimeError, match="failed validation 3 times.*kinematic mismatch"):
        generate_schedule(**args)

    # The drift that ended a 100-driver fleet at a 1 s step (1.25 m/s) is ordinary sampling error
    t = np.arange(0.0, 601.0)
    cyc = synthesize_drive_cycle(
        route=prov.route(*list(METRO_DETROIT_NORTH.anchors.values())[:2], METRO_DETROIT_NORTH), trip_id="x", dt_out_s=1.0,
        start_time=datetime(2026, 7, 11, 8),
    )
    cyc.time_s, cyc.vel_mps, cyc.accel_mps2 = t, np.full(601, 10.0), np.full(601, 1.25 / 600.0)
    for name in ("grade_pct", "ambient_temp_c"):
        setattr(cyc, name, np.zeros(601))
    assert not any("kinematic" in e for e in cyc.validate())
    cyc.accel_mps2 = np.full(601, 2.2 / 600.0)
    assert any("kinematic" in e for e in cyc.validate())


def test_street_graph_drops_roads_with_no_way_back(tmp_path: Path) -> None:
    """A home beside a one-way road cut off at the map's edge failed the whole fleet: 'No drivable route'."""
    import osmnx as ox

    n = 11
    G = nx.MultiDiGraph(crs="epsg:4326")
    for i in range(n * n):
        G.add_node(i, y=42.40 + 0.005 * (i // n), x=-83.20 + 0.005 * (i % n))
    for i in range(n * n):
        for j in ([i + 1] if i % n < n - 1 else []) + ([i + n] if i + n < n * n else []):
            for a, b in ((i, j), (j, i)):
                G.add_edge(a, b, length=450.0, highway="residential", maxspeed="25 mph")
    G.add_node(999, y=42.40, x=-83.206)  # can only be left
    G.add_edge(999, 0, length=500.0, highway="residential", maxspeed="25 mph")
    (tmp_path / "cache").mkdir()
    ox.save_graphml(G, tmp_path / "cache" / "metro_detroit_north.graphml")  # as an earlier version cached it

    (tmp_path / "cache" / "metro_detroit_north_stop_signs.json").write_text("[]")  # no map server is asked in a test
    prov = OSMnxRouteProvider(cache_dir=tmp_path / "cache")
    home = GeoPoint(id="home", name="Home", lat=42.40, lon=-83.2065)
    shop = GeoPoint(id="shop", name="Shop", lat=42.44, lon=-83.16)
    assert prov.route(home, shop, METRO_DETROIT_NORTH).total_distance_m > 1000.0
    assert prov.route(shop, home, METRO_DETROIT_NORTH).total_distance_m > 1000.0
    kept = prov.ensure_graph(METRO_DETROIT_NORTH)
    assert 999 not in kept and len(kept) == n * n


def test_missing_elevation_is_recorded_and_not_kept(tmp_path: Path, monkeypatch) -> None:
    """Flat stand-in terrain is marked on the route, the cycle, the manifest and the page's result."""
    import warnings

    from drivecycle_gen.elevation import OpenTopoDataProvider
    from drivecycle_gen.regions import US_CROSS_COUNTRY
    from drivecycle_gen.web import serialize_schedule_for_ui

    up = [False]
    _patch_elevation_service(
        monkeypatch, lambda ds, n, k: _dem_ok(ds, n) if up[0] else _FakeElevationResponse(503)
    )
    prov = _straight_corridor_provider(tmp_path, 3)
    prov.elevation_provider = OpenTopoDataProvider(
        cache_dir=tmp_path / "e", min_request_interval_s=0.0, retry_delays_s=(), unavailable_cooldown_s=0.0
    )

    def run():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sched = generate_road_trip(
                waypoints=[_corridor_pt(0, "A"), _corridor_pt(2, "B")], region=US_CROSS_COUNTRY, route_provider=prov,
                start_time=datetime(2026, 7, 11, 8), weather="climatology", use_overpass=False, dt_s=1.0, cache_dir=tmp_path / "cache",
            )
        return sched, serialize_schedule_for_ui(sched, title="A to B", destination_name="B")

    sched, payload = run()
    assert payload["elevation_substitute"] == "flat" and payload["summary"]["elevation_gain_m"] == 0
    assert sched.manifest.ground_truth["elevation_fallback_used"] is True
    assert all(c.metadata["elevation_substitute"] == "flat" for c in sched.cycles.values())

    # The service is back: the same provider looks again instead of reusing the flat route
    up[0] = True
    sched, payload = run()
    assert payload["elevation_substitute"] is None and payload["summary"]["elevation_gain_m"] > 0
    assert sched.manifest.ground_truth["elevation_fallback_used"] is False


def test_running_empty_reaches_the_page(tmp_path: Path) -> None:
    """A car that ran out of charge used to be drawn all the way to its destination under 'complete'."""
    from drivecycle_gen.regions import US_CROSS_COUNTRY
    from drivecycle_gen.vehicle import build_vehicle_spec
    from drivecycle_gen.web import _NOT_DRIVEN_IDX, serialize_schedule_for_ui

    def run(**kwargs):
        return generate_road_trip(
            waypoints=[_corridor_pt(0, "A"), _corridor_pt(6, "B")], region=US_CROSS_COUNTRY,
            route_provider=_straight_corridor_provider(tmp_path, 6), start_time=datetime(2026, 7, 11, 8), weather="climatology",
            vehicle=build_vehicle_spec(segment="midsize_suv", vehicle_type="bev", ev_range_mi=100), use_overpass=False,
            dt_s=1.0, cache_dir=tmp_path / "cache", **kwargs,
        )

    payload = serialize_schedule_for_ui(run(auto_vehicle_stops=False), title="A to B", destination_name="B")
    (empty,) = payload["ran_empty"]
    assert payload["destination_name"] == "B" and empty["energy"] == "charge"
    assert 0.0 < empty["at_km"] < empty["leg_planned_km"] and abs(empty["leg_planned_km"] - 330.0) < 1.0
    assert abs(empty["at_km"] - payload["summary"]["distance_km"]) < 0.1
    # The climb shown is that of the road driven, not of the whole plan
    elev = np.asarray(payload["prof"]["elev_m"])
    assert abs(payload["summary"]["elevation_gain_m"] - float(np.sum(np.maximum(0.0, np.diff(elev))))) < 5.0
    # The map line changes colour where the car stopped
    driven = [c for c, idx in payload["segs"] if idx != _NOT_DRIVEN_IDX]
    ahead = [c for c, idx in payload["segs"] if idx == _NOT_DRIVEN_IDX]
    assert abs(driven[-1][-1] - empty["lon"]) < 0.02 and abs(ahead[0][1] - empty["lon"]) < 0.02
    assert driven[0][1] == -83.0 and abs(ahead[-1][-1] - _corridor_pt(6, "B").lon) < 1e-4
    # In a fleet driver's map the part that was not driven is left out
    fleet_view = serialize_schedule_for_ui(run(auto_vehicle_stops=False), title="", dedupe_map_legs=True)
    assert fleet_view["segs"] and all(idx != _NOT_DRIVEN_IDX for _, idx in fleet_view["segs"])

    ok = serialize_schedule_for_ui(run(plug_at_stops=True), title="A to B")
    assert ok["ran_empty"] == [] and all(idx != _NOT_DRIVEN_IDX for _, idx in ok["segs"])


def test_fleet_counts_empty_trips_and_invented_places(tmp_path: Path, monkeypatch) -> None:
    """The fleet manifest counts trips that ran out, and the map data how many places are made up."""
    import drivecycle_gen.scheduler as scheduler_mod
    from drivecycle_gen.city_fleet import build_city_fleet_region
    from drivecycle_gen.vehicle import build_vehicle_spec

    prov = OSMnxRouteProvider(graph=_build_synthetic_detroit_graph())
    args = dict(n_drivers=2, days=3, dt_s=2.0, seed=11, workers=1)
    weak = build_vehicle_spec(segment="midsize_suv", vehicle_type="bev", ev_range_mi=12, plug_in_cadence="never")
    with monkeypatch.context() as mp:  # no charger anywhere on the way
        mp.setattr(scheduler_mod, "_plan_vehicle_road_trip_stops", lambda **kw: ([], {}, [], None, set()))
        manifest = generate_fleet(METRO_DETROIT_NORTH, prov, vehicle=weak, **args).fleet_manifest
    per_driver = [d["ran_empty_trips"] for d in manifest["drivers"]]
    assert sum(per_driver) == manifest["summary"]["total_ran_empty_trips"] > 0
    fine = generate_fleet(METRO_DETROIT_NORTH, prov, **args).fleet_manifest
    assert fine["summary"]["total_ran_empty_trips"] == 0 and fine["elevation_fallback_used"] is False

    _, _, pois = build_city_fleet_region(
        center_lat=30.2672, center_lon=-97.7431, city_name="Austin, TX", n_drivers=4, cache_dir=tmp_path / "cache", use_overpass=False
    )
    assert pois["poi_source"] == "synthetic"
    assert pois["n_invented_places"] == pois["n_places"] == len(pois["workplaces"]) + len(pois["stores"])


def test_page_looks_up_typed_places_and_shows_notices() -> None:
    """Text typed without picking a suggestion is what runs, and the page says when a result is not what it seems."""
    res = _page_harness_result()

    tp = res["typed_places"]
    # The box said Memphis while Franklin, picked earlier, was simulated. Unchanged text is not looked up again.
    assert tp["typed_dest"] == {"origin": "Nashville, TN", "dest": "Memphis, Tennessee", "lat": 35.15, "lookups": ["Memphis, TN"]}
    assert 'could not find the destination "Nowhereville"' in tp["not_found"]["error"]
    assert tp["not_found"]["dest"] == "Memphis, Tennessee" and tp["empty_box"] == "Enter the destination."
    assert "the fleet city" in tp["fleet_city"]["error"] and tp["fleet_city"]["city"] == "Austin, TX"
    assert 'the shared workplace "No Such Office"' in tp["shared"]

    # The page opens on a climb with "Park only" and a tunnel stop: kept for a new route, the car was never charged
    sc = res["scenario_stops"]
    assert sc["same_route"] == [["Tunnel"], "park"] and sc["new_route"] == [[], "both"]
    assert sc["user_kept"] == [["Tunnel"], "park"]

    n = res["notices"]
    assert len(n["trip"]) == 2 and n["old_payload"] == []
    assert n["no_map"] == n["fleet_no_map"] and n["no_map"][0].startswith("The street map of this area could not be downloaded")
    # A plug-in hybrid chosen after an EV does not keep the EV's 280 miles as its electric range
    changed = res["type_change"]
    assert changed["as_ev"] == {"shown": "280", "max": "600"} and (changed["shown"], changed["miles"], changed["max"]) == ("", None, "150")
    assert n["trip"][0].startswith("The car ran out of charge after 377.3 mi and did not reach Seattle")
    assert "flat ground was used" in n["trip"][1]
    assert n["shown_box"]["hidden"] is False and "Seattle &lt;b&gt;" in n["shown_box"]["html"] and n["clean_hidden"] is True
    empty, elev, places = n["fleet"]
    assert empty.startswith("2 of 6 cars ran out of charge or fuel, on 5 trips") and "No elevation data" in elev
    assert places.startswith("25 of the 25 offices and stores are invented, because the place search did not answer")
    assert len(n["fleet_some"]) == 1 and "found too few real ones" in n["fleet_some"][0]
    assert n["fleet_clean"] == []
    # A ferry crossing is named, with what it does and does not count towards; a trip without one says nothing
    assert len(n["ferry"]) == 1 and n["ferry"][0].startswith("110.2 mi of this trip is by ferry (7 h 05 min on board).")
    assert n["delays"] == [
        "", "", "Lost on the way (simulated): 14 min to a crash near Gary.",
        "Lost on the way (simulated): 1 h 12 min to a crash near Gary, 9 min to roadworks after 75 mi, 13 min to 2 more.",
    ]
    assert "uses no fuel or charge" in n["ferry"][0] and not any("ferry" in line for line in n["trip"] + n["no_map"])

    st = res["station_notices"]
    assert st["all_real"] == []
    assert st["outage"][0].startswith("2 of the 3 charging and fuel stops are made up, because the station search did not answer")
    assert st["one"][0].startswith("1 of the 2 charging and fuel stops is made up, because")
    assert "this run did not look up real stations" in st["off"][0]
    assert len(st["gap"]) == 2 and st["gap"][1].startswith("No public fast charger that fits this car is known within its reach")
    assert st["labels"] == [
        "Source: US/Canada charger list", "Made up: no real station looked up here", "Place not looked up", "Source: OpenStreetMap", "",
    ]
    assert st["dated"] == "Source: US/Canada charger list, 2026-12-17"
    assert "because no suitable one is known near there" in st["none_known"][0] and "did not answer" in st["outage"][0]
    assert st["dated_in_europe"] == "Source: OpenStreetMap, 2026-12-20"
    assert "in Europe" not in st["gap"][1] and "in Europe, the charger list is close to complete only in Germany and France" in st["gap_in_europe"][1]
    assert st["dated_registers"] == [
        "Source: Bundesnetzagentur.de, 2026-12-08", "Source: French charger register (IRVE), 2026-12-08", "Source: Swiss Federal Office of Energy, 2026-12-08"]
    assert st["power"] == [" · 350 kW charger, 132 kW on average", " · 7 kW", ""]


def test_long_stretch_after_a_ramp_is_not_a_ramp(tmp_path: Path) -> None:
    """OSRM folds the ramp into the freeway: 633 miles of I-80 got a ramp's 55 mph, and the stop plan half the energy."""
    from drivecycle_gen import OSRMRouteProvider, US_CROSS_COUNTRY

    prov = OSRMRouteProvider(cache_dir=tmp_path / "cache")
    a, b, z = (41.0, -112.0), (41.0, -112.01), (41.0, -115.0)
    pts = [GeoPoint(id=n, name=n, lat=la, lon=lo) for n, (la, lo) in zip("AZ", (a, z))]

    def limits(ramp_to, ramp_m, ramp_s):
        steps = [
            _osrm_step("on ramp", _osrm_line(*a, *ramp_to), ramp_m, ramp_s, 270, 270, classes=(), ref="I 80", name="I 80"),
            _osrm_arrive(*ramp_to, 270),
        ]
        route = prov._build_route_from_osrm(pts, US_CROSS_COUNTRY, {"routes": [{"legs": [{"steps": steps}]}]})
        return {(sg.highway_type, round(sg.speed_limit_mps * 2.23694)) for sg in route.segments}

    assert limits(z, 250_000, 9_150) == {("motorway", 75)}
    assert {hw for hw, _ in limits(b, 840, 45)} == {"motorway_link"}


def _leg_with_speeds(steps: list[dict], speeds_mps: list[float]) -> dict:
    """A route leg the way OSRM gives it with `annotations=speed`: lengths over times that are rounded to 0.1 s."""
    given = []
    for (a, b), v in zip([p for s in steps for p in zip(s["geometry"]["coordinates"], s["geometry"]["coordinates"][1:]) if s["distance"]], speeds_mps):
        d = 111_195.0 * float(np.hypot((b[0] - a[0]) * np.cos(np.radians(a[1])), b[1] - a[1]))
        given.append(round(d / max(round(d / v, 1), 0.1), 1))
    return {"steps": steps, "annotation": {"speed": given}}


def test_speed_limits_of_an_online_route_are_the_posted_ones(tmp_path: Path) -> None:
    """Interstates never got less than 65 mph, even where 45 is posted (I-278), and streets got 5 to 10 mph too little."""
    import pytest

    from drivecycle_gen import OSRMRouteProvider, US_CROSS_COUNTRY

    prov = OSRMRouteProvider(cache_dir=tmp_path / "cache")

    def limits(lat, lon, zones, unit, ref="I 80", typ="depart", classes=(), with_speeds=True):
        """Drive east through zones of (km, posted limit), in points 25 to 55 m apart; returns [(class, limit, km)]."""
        posted = [v * unit for km, v in zones for _ in range(int(km * 25))]
        apart = np.concatenate([np.random.default_rng(3).permutation(np.linspace(25.0, 55.0, int(km * 25))) for km, _ in zones])
        lons = lon + np.concatenate(([0.0], np.cumsum(apart))) / (111_195.0 * np.cos(np.radians(lat)))
        end = float(lons[-1])
        line = [[float(x), lat] for x in lons]
        step = _osrm_step(typ, line, float(apart.sum()), float(sum(apart / (0.8 * np.array(posted)))), 90, 90, classes=classes, ref=ref, name=ref)
        leg = _leg_with_speeds([step, _osrm_arrive(lat, end, 90)], [0.8 * v for v in posted])
        if not with_speeds:
            leg["annotation"]["speed"].pop()  # does not fit the points of the route
        pts = [GeoPoint(id="a", name="a", lat=lat, lon=lon), GeoPoint(id="z", name="z", lat=lat, lon=end)]
        out: list[tuple[str, float, float]] = []
        for sg in prov._build_route_from_osrm(pts, US_CROSS_COUNTRY, {"routes": [{"legs": [leg]}]}).segments:
            v = round(sg.speed_limit_mps / unit, 1)
            if out and out[-1][:2] == (sg.highway_type, v):
                out[-1] = (sg.highway_type, v, out[-1][2] + sg.length_m / 1000.0)
            else:
                out.append((sg.highway_type, v, sg.length_m / 1000.0))
        return [(hw, v, round(km, 1)) for hw, v, km in out]

    mph, kph = 0.44704, 1 / 3.6
    # Each zone gets its own limit, where it is posted
    assert limits(41.0, -100.0, [(20, 75), (6, 45), (3, 60), (10, 80)], mph) == [
        ("motorway", 75, 20), ("motorway", 45, 6), ("motorway", 60, 3), ("motorway", 80, 10)]
    # One odd piece of 80 m is no zone of its own
    assert limits(41.0, -100.0, [(5, 55), (0.08, 70), (5, 55)], mph) == [("motorway", 55, 10.1)]
    # A street, and a business loop: it has an Interstate's number and was given a freeway's 65 mph
    assert limits(42.5, -83.0, [(3, 45)], mph, ref="") == [("secondary", 45, 3)]
    assert limits(39.6, -106.0, [(3, 35), (2, 45)], mph, ref="I 70 BUS; US 40") == [("primary", 35, 3), ("primary", 45, 2)]
    # Back roads without a limit on the map are driven at 40 km/h, which reads as 50 km/h: not in Texas
    assert limits(30.5, -99.8, [(6, 50)], kph, ref="") == [("tertiary", pytest.approx(48.3), 6)]
    # Signs in km/h, on both sides of a border and wherever they are
    motorway = {"ref": "A 6", "classes": ("motorway",)}
    assert limits(43.7, -79.4, [(5, 110), (5, 100)], kph, ref="ON 401", classes=("motorway",)) == [("motorway", 110, 5), ("motorway", 100, 5)]
    assert limits(47.5, 3.5, [(5, 130), (5, 110)], kph, **motorway) == [("motorway", 130, 5), ("motorway", 110, 5)]
    assert limits(51.7, -1.0, [(8, 70)], mph, ref="M40", classes=("motorway",)) == [("motorway", 70, 8)]
    # 140 km/h is the limit in Poland, but stands for "no limit" in Germany, where 130 is advised
    assert limits(52.3, 17.0, [(8, 140)], kph, **motorway) == [("motorway", 140, 8)]
    assert limits(52.3, 11.0, [(8, 140)], kph, **motorway) == [("motorway", 130, 8)]
    # Without a speed for each piece, one limit for the whole road comes from its average speed
    assert limits(41.0, -100.0, [(20, 55)], mph, with_speeds=False) == [("motorway", 55, 20)]
    # A ramp's signs only advise a speed, so it keeps the usual limit; one that is mostly the freeway is no ramp
    assert limits(52.35, 5.1, [(1, 50), (7, 100)], kph, ref="A 1", typ="on ramp", classes=("motorway",)) == [("motorway", 50, 1), ("motorway", 100, 7)]
    assert limits(41.0, -100.0, [(0.6, 35)], mph, typ="off ramp") == [("motorway_link", 40, 0.6)]


def test_routes_kept_without_speeds_are_asked_for_again_once(tmp_path: Path, monkeypatch) -> None:
    """The limits need the service's speed on each piece of road, which routes kept by earlier versions lack."""
    import json

    import requests

    import drivecycle_gen.routing as routing_mod
    from drivecycle_gen import OSRMRouteProvider

    a, b = GeoPoint(id="a", name="Start", lat=42.0, lon=-83.0), GeoPoint(id="b", name="End", lat=42.1, lon=-83.1)
    answers: list = []
    asked: list[dict] = []

    def fake_get(url, params=None, timeout=None, **_):
        asked.append(params)
        if isinstance(answers[0], Exception):
            raise answers.pop(0)
        return answers.pop(0)

    monkeypatch.setattr(routing_mod.requests, "get", fake_get)
    monkeypatch.setattr(routing_mod, "sleep_or_cancel", lambda s: None)
    osrm = OSRMRouteProvider(cache_dir=tmp_path / "cache")
    old = {"code": "Ok", "routes": [{"legs": [{"steps": []}]}]}
    answers[:] = [_FakeHttp(200, dict(old))]
    osrm._fetch_osrm_json([a, b])
    (cache_file,) = osrm.cache_dir.glob("osrm_*.json")
    cache_file.write_text(json.dumps(old))  # as an earlier version kept it

    # Offline, or with the service in trouble, the kept route still serves
    for trouble in (requests.ConnectionError("offline"), _FakeHttp(400, {"code": "NoRoute"})):
        answers[:] = [trouble]
        assert osrm._fetch_osrm_json([a, b]) == old and json_loads_file(cache_file) == old
    asked.clear()
    new = {"code": "Ok", "routes": [{"legs": [{"steps": [], "annotation": {"speed": [20.0]}}]}]}
    answers[:] = [_FakeHttp(200, new)]
    assert osrm._fetch_osrm_json([a, b])["routes"] == new["routes"] and asked[0]["annotations"] == "speed"
    assert osrm._fetch_osrm_json([a, b])["routes"] == new["routes"] and len(asked) == 1
    # A server that never gives them is not asked every time
    cache_file.write_text(json.dumps(old))
    answers[:] = [_FakeHttp(200, dict(old))]
    assert osrm._fetch_osrm_json([a, b])["routes"] == osrm._fetch_osrm_json([a, b])["routes"] == old["routes"] and len(asked) == 2


def test_drivers_exceed_a_high_limit_by_less(tmp_path: Path) -> None:
    """On US freeways cars average 73.4 mph where 70 is posted and 78 where 80 is, not 7.5 over at any limit."""
    import pytest

    from drivecycle_gen.kinematics import _segment_freeflow_speed_mps, get_driving_style, with_speed_settings

    mph = 0.44704
    mix = {"calm": 0.25, "moderate": 0.55, "aggressive": 0.20}

    def average(limit, hw="motorway"):
        return sum(share * _segment_freeflow_speed_mps(hw, limit * mph, get_driving_style(n)) / mph for n, share in mix.items())

    for limit, measured in ((70, 73.4), (80, 78.0)):
        assert average(limit) == pytest.approx(measured, abs=2.0), limit
    assert average(55) == pytest.approx(55 + average(65) - 65)  # below 65 mph the margin stays the same
    assert average(65, "trunk") - average(55, "trunk") == pytest.approx(5.0)
    # A speed the user sets holds at any limit
    own = with_speed_settings(get_driving_style("aggressive"), 5.0)
    assert [round(_segment_freeflow_speed_mps("motorway", v * mph, own) / mph, 1) for v in (55, 80)] == [60.0, 85.0]
    capped = with_speed_settings(get_driving_style("aggressive"), 5.0, as_cap=True)
    assert _segment_freeflow_speed_mps("motorway", 80 * mph, capped) / mph == pytest.approx(77.5, abs=0.01)


def test_driver_stops_sooner_when_the_next_stop_is_out_of_reach(tmp_path: Path, monkeypatch) -> None:
    """The stop plan is a forecast. A leg that uses more than planned used to leave the car on the shoulder."""
    import drivecycle_gen.scheduler as scheduler_mod
    from drivecycle_gen.models import WaypointStop
    from drivecycle_gen.regions import US_CROSS_COUNTRY
    from drivecycle_gen.vehicle import build_vehicle_spec

    real = scheduler_mod._plan_vehicle_road_trip_stops
    calls: list[float] = []

    def too_hopeful(**kwargs):
        """The plan made before leaving sees no need to stop at all."""
        calls.append(kwargs["init_ev_frac"])
        stops, stations, pos, route, hotels = real(**kwargs)
        return ([], {}, [], route, set()) if len(calls) == 1 else (stops, stations, pos, route, hotels)

    monkeypatch.setattr(scheduler_mod, "_plan_vehicle_road_trip_stops", too_hopeful)
    via = WaypointStop(point=_corridor_pt(5, "Via"), dwell_min=0.0, mode="pass_through")
    args = dict(
        waypoints=[_corridor_pt(0, "A"), via, _corridor_pt(6, "B")], region=US_CROSS_COUNTRY,
        start_time=datetime(2026, 7, 11, 8), weather="climatology", use_overpass=False, dt_s=1.0, cache_dir=str(tmp_path / "cache"),
    )
    ev = build_vehicle_spec(segment="midsize_suv", vehicle_type="bev", ev_range_mi=150)
    sched = generate_road_trip(route_provider=_straight_corridor_provider(tmp_path, 6), vehicle=ev, **args)
    trips, soaks = _road_trip_events(sched)
    assert sched.manifest.ground_truth["completed"] is True and len(calls) >= 2
    assert [s for s in soaks if s.plugged_in] and abs(sum(t.distance_km for t in trips) - 330.0) < 2.0
    assert [t.trip_id for t in trips] == [f"rt_leg{k + 1:02d}" for k in range(len(trips))]
    ends_km = np.cumsum([t.distance_km for t in trips])
    past_via = trips[int(np.searchsorted(ends_km, 275.0 - 0.5))]
    assert [t for t in trips if t.ground_truth["via_ids"]] == [past_via]  # the pass-through point stays in its own part

    # Stops switched off by the user stay off
    sched = generate_road_trip(
        route_provider=_straight_corridor_provider(tmp_path, 6), vehicle=ev, auto_vehicle_stops=False, **args
    )
    assert sched.manifest.ground_truth["completed"] is False


def test_fixed_interval_stops_do_not_need_a_known_station(tmp_path: Path, monkeypatch) -> None:
    """'Stop every 150 km' planned no stop at all where no station was known, and the car ran out of gas."""
    from drivecycle_gen.regions import US_CROSS_COUNTRY
    from drivecycle_gen.stations import StationFinder
    from drivecycle_gen.vehicle import build_vehicle_spec

    monkeypatch.setattr(StationFinder, "find_nearest", lambda self, *a, **k: None)
    for vtype in ("ice", "bev"):
        sched = generate_road_trip(
            waypoints=[_corridor_pt(0, "A"), _corridor_pt(15, "B")], region=US_CROSS_COUNTRY,
            route_provider=_straight_corridor_provider(tmp_path, 15), start_time=datetime(2026, 7, 11, 8), weather="climatology",
            vehicle=build_vehicle_spec(segment="midsize_suv", vehicle_type=vtype), auto_stop_interval_km=160.0,
            use_overpass=False, dt_s=1.0, cache_dir=str(tmp_path / "cache"),
        )
        _, soaks = _road_trip_events(sched)
        assert sched.manifest.ground_truth["completed"] is True
        assert len(soaks) == 5 and sum(s.refueled if vtype == "ice" else s.plugged_in for s in soaks) >= 4
        assert sched.manifest.ground_truth["snapped_stations"] == []


def test_fleet_ev_charges_on_the_way_when_the_trip_is_too_long() -> None:
    """Fleet drivers only charged where they parked, so a commute beyond the battery always ended on the shoulder."""
    from drivecycle_gen.vehicle import build_vehicle_spec

    graph = _build_synthetic_detroit_graph()
    for _, _, edge in graph.edges(data=True):
        edge["length"] *= 4.0  # a commute of about 50 miles
    prov = OSMnxRouteProvider(graph=graph)
    ev = build_vehicle_spec(segment="midsize_suv", vehicle_type="bev", ev_range_mi=45)
    args = dict(vehicle=ev, n_drivers=4, days=3, dt_s=2.0, seed=11)
    one = generate_fleet(METRO_DETROIT_NORTH, prov, workers=1, **args)
    assert one.fleet_manifest["summary"]["total_ran_empty_trips"] == 0
    n_stops = 0
    for sched in one.schedules.values():
        ev_list = sched.manifest.events
        for k, e in enumerate(ev_list):
            if getattr(e, "ground_truth", {}).get("purpose") != "bev_en_route_dc_fast":
                continue
            n_stops += 1
            before, after = ev_list[k - 1], ev_list[k + 1]
            here = e.ground_truth["location_id"]
            assert before.ground_truth["destination_id"] == here == after.ground_truth["origin_id"]
            end, start = sched.cycles[before.trip_id], sched.cycles[after.trip_id]
            assert abs(end.lat[-1] - start.lat[0]) < 2e-3 and abs(end.lon[-1] - start.lon[0]) < 2e-3
            assert before.end_time <= e.start_time < e.end_time <= after.start_time
    assert n_stops > 0
    many = generate_fleet(METRO_DETROIT_NORTH, prov, workers=2, **args)
    assert many.fleet_manifest["workers_used"] == 2
    assert [d["distance_km"] for d in many.fleet_manifest["drivers"]] == [d["distance_km"] for d in one.fleet_manifest["drivers"]]


def test_city_fleet_places_stay_on_the_reachable_side_of_the_water(tmp_path: Path, monkeypatch) -> None:
    """Nobody gets a home, office, store or day trip that is only a long way round a bay by road."""
    import requests as rq

    import drivecycle_gen.city_fleet as cf

    c_lat, c_lon, shore = 47.60, -122.33, -122.40  # west of `shore` is the far side: 150 km round by road
    n_calls = {"table": 0}

    def fake_get(url, params=None, **_kw):
        assert "/table/v1/driving/" in url, url
        n_calls["table"] += 1
        pts = [tuple(float(v) for v in p.split(",")) for p in url.rsplit("/", 1)[1].split(";")]
        assert len(pts) <= 100
        n_src = len(params["sources"].split(";"))
        src, dst = pts[:n_src], pts[n_src:]
        km = [
            [cf._haversine_km(a[1], a[0], b[1], b[0]) * 1.3 + (150.0 if (a[0] < shore) != (b[0] < shore) else 0.0) for b in dst]
            for a in src
        ]
        return _FakeHttp(200, {
            "code": "Ok",
            "distances": [[v * 1000.0 for v in row] for row in km],
            "durations": [[v * 72.0 for v in row] for row in km],
            "destinations": [{"location": list(b), "distance": 5.0, "name": "Elm Street"} for b in dst],
        })

    def build(seed: int, cache: str, **kw):
        return cf.build_city_fleet_region(
            center_lat=c_lat, center_lon=c_lon, city_name="Bay City, WA", n_drivers=10,
            rng=np.random.default_rng(seed), cache_dir=tmp_path / cache, use_overpass=False, **kw,
        )

    def sides(region, drivers) -> set[bool]:
        ids = {i for d in drivers for i in (d["home_id"], d["work_id"], d["shift_work_id"], *d["errand_ids"], *d["road_trip_legs"])}
        return {region.anchors[i].lon < shore for i in ids}

    monkeypatch.setattr(cf.requests, "get", fake_get)
    for seed in (1, 2, 3):
        # Without the check the same draw does put places on both sides
        assert sides(*build(seed, "off")[:2]) == {True, False}
        assert sides(*build(seed, "on", check_roads=True)[:2]) == {False}

    # The same fleet again comes from the cache, place for place
    first, before = build(1, "on", check_roads=True), n_calls["table"]
    assert n_calls["table"] == before and first[1] == build(1, "on", check_roads=True)[1]
    assert n_calls["table"] == before

    # A shared workplace picked on the far side: its staff live over there too
    far_office = {"lat": 47.62, "lon": -122.52, "name": "Island Office"}
    reg, drivers, _ = build(4, "on", check_roads=True, dispersion_mode="residential_only", shared_workplace=far_office)
    assert sides(reg, drivers) == {True}

    # No answer from the routing service: the fleet is still built, as without the check
    def no_network(*_a, **_kw):
        raise rq.ConnectionError("offline")

    monkeypatch.setattr(cf.requests, "get", no_network)
    assert build(1, "none", check_roads=True)[1] == build(1, "off")[1]


def _charger(name: str, km: float, power: float = 250.0, plugs=("CCS1",), off_km: float = 0.2, ports: int = 4, edge_km: float = 55.0):
    """A fast charger `km` along the straight test corridor, `off_km` north of it."""
    from drivecycle_gen.models import StationRecord

    at = _corridor_pt(km / edge_km, name, edge_km)
    return StationRecord(
        id=f"afdc_{name}", name=name, lat=at.lat + off_km / 111.32, lon=at.lon, station_type="ev_dc_fast",
        power_kw=power, plugs=list(plugs), ports=ports, source="afdc",
    )


def _build_station_lists():
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "build_station_lists.py"
    spec = importlib.util.spec_from_file_location("build_station_lists", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bundled_station_lists_are_complete_small_and_searchable() -> None:
    """North American trips need no station service: the lists come with the package."""
    from drivecycle_gen.station_lists import DATA_DIR, LIST_FILES, list_dates, station_list

    fuel, fast = station_list("fuel"), station_list("ev_dc_fast")
    assert len(fuel) > 120_000 and len(fast) > 12_000
    assert sum((DATA_DIR / f).stat().st_size for files in LIST_FILES.values() for f in files.values() if (DATA_DIR / f).exists()) < 8_000_000
    slow = station_list("ev_l2")
    assert len(slow) > 50_000 and sum(s.lodging for s in slow.near(39.74, -104.99, 40.0)) >= 5
    assert all(3.0 <= s.power_kw <= 19.5 and s.station_type == "ev_l2" for s in slow.near(39.74, -104.99, 40.0))
    assert all(datetime.fromisoformat(d) >= datetime(2026, 12, 1) for d in list_dates().values())
    for spot in ((42.33, -83.05), (39.74, -104.99), (49.28, -123.12), (43.65, -79.38)):
        pumps, chargers = fuel.near(*spot, 10.0), fast.near(*spot, 15.0)
        assert len(pumps) >= 10 and all(p.station_type == "fuel" and p.name for p in pumps)
        assert len(chargers) >= 3 and all(20.0 <= c.power_kw <= 400.0 and c.source == "afdc" for c in chargers)
        assert any({"CCS1", "NACS"} & set(c.plugs) for c in chargers)
    assert len(fuel.near(19.43, -99.13, 10.0)) >= 10  # Mexico City: fuel is listed there, fast chargers are not
    # The charger lists are used exactly where they are complete: on the US side of the Mexican border, which a
    # coarse outline had wrong along I-10 near El Paso and in the Rio Grande Valley, and in Puerto Rico
    from drivecycle_gen.station_lists import covers

    for chargers in (fast, slow):
        assert covers("ev_dc_fast", chargers.lat, chargers.lon).all()
    ours = {"El Paso": (31.7619, -106.485), "I-10 at Fort Hancock": (31.175, -105.688), "Brownsville": (25.93, -97.49), "McAllen": (26.2, -98.23),
            "San Ysidro": (32.555, -117.04), "Laredo": (27.53, -99.48), "San Juan": (18.4655, -66.1057), "Key West": (24.555, -81.78), "Halifax": (44.65, -63.58)}
    theirs = {"Tijuana": (32.5149, -117.0382), "Ciudad Juarez": (31.69, -106.42), "Nuevo Laredo": (27.48, -99.51), "Reynosa": (26.05, -98.28),
              "Mexicali": (32.62, -115.45), "Matamoros": (25.85, -97.5), "Nassau": (25.05, -77.35), "Bermuda": (32.3, -64.78), "Havana": (23.11, -82.37)}
    assert all(covers("ev_dc_fast", *at) and covers("ev_l2", *at) for at in ours.values())
    assert not any(covers("ev_dc_fast", *at) for at in theirs.values())
    assert "OpenStreetMap contributors" in (Path(__file__).resolve().parents[1] / "THIRD_PARTY_NOTICES.md").read_text()


def test_station_list_files_keep_what_the_sources_say(tmp_path: Path) -> None:
    from drivecycle_gen.station_lists import StationList, write_list

    build = _build_station_lists()
    none = {"power_kw": None, "port_count": 0}

    def station(sid, la, lo, conns, network="eVgo Network", **kw):
        units = [{"connectors": {"J1772": none, "J1772COMBO": none, "CHADEMO": none, "TESLA": none, **c}} for c in conns]
        return {"id": sid, "station_name": f"S{sid}", "latitude": la, "longitude": lo, "ev_network": network, "ev_dc_fast_num": len(units),
                "ev_connector_types": [], "ev_charging_units": units, "restricted_access": None, **kw}

    ccs = {"J1772COMBO": {"power_kw": 350.0, "port_count": 1}}
    rows = build.charger_rows([
        station(2, 41.50004, -84.2, [{"TESLA": {"power_kw": None, "port_count": 8}}], network="Tesla"),
        station(1, 41.51, -85.4, [ccs, {"CHADEMO": {"power_kw": 400.0, "port_count": 1}}]),
        station(3, 41.50, -84.4, [ccs], restricted_access=True),
    ])
    write_list(tmp_path / "c.npz", rows, "2026-12-17")
    chargers = StationList(tmp_path / "c.npz")
    (tesla,), (evgo,) = chargers.near(41.5, -84.2, 1.0), chargers.near(41.5, -85.4, 2.0)
    assert chargers.as_of == "2026-12-17" and len(chargers) == 2
    assert (tesla.id, tesla.name, tesla.brand, tesla.lat, tesla.lon) == ("afdc_2", "S2", "Tesla", 41.5, -84.2)
    assert (tesla.power_kw, tesla.plugs, tesla.ports) == (150.0, ["NACS"], 1)
    assert (evgo.power_kw, evgo.plugs, evgo.ports, evgo.brand) == (350.0, ["CCS1", "CHAdeMO"], 2, "eVgo")

    # Level 2: the hotel's own charger is told from the fast one beside it
    both = station(5, 41.6, -84.2, [{"J1772": {"power_kw": 9.6, "port_count": 2}}, {"TESLA": {"power_kw": 250.0, "port_count": 8}}],
                   ev_level2_evse_num=2, facility_type="HOTEL")
    plain = station(6, 41.6, -84.5, [{"J1772": {"power_kw": None, "port_count": 1}}], network="Non-Networked", ev_level2_evse_num=1, facility_type="LIBRARY")
    write_list(tmp_path / "l2.npz", build.charger_rows([both, plain], fast=False), "2026-12-17")
    (hotel,), (library,) = (StationList(tmp_path / "l2.npz").near(41.6, lon, 1.0) for lon in (-84.2, -84.5))
    assert (hotel.station_type, hotel.power_kw, hotel.plugs, hotel.ports, hotel.lodging) == ("ev_l2", 9.6, ["J1772"], 2, True)
    assert (library.power_kw, library.brand, library.lodging) == (7.2, "", False)
    # Most stations give no facility type: the name says it then. A "hotel de ville" is a town hall
    assert all(build.at_lodging(n) for n in ("Hampton Inn Kearney", "HYATT GARAGE 1ST FL", "Auberge du Lac", "Moab KOA", "Red Lion Hotel"))
    assert not any(build.at_lodging(n) for n in ("City Library", "BRCC - Roberval - Hôtel de Ville", "Elks Lodge 1204", "Winnipeg Transit"))
    assert build.at_lodging("Budget Host", "HOTEL") and not build.at_lodging("Budget Host", "LIBRARY")

    head = "s,lat,lon,name,brand,operator,access\n"
    rows = build.fuel_rows(head + "a,45.1,-100.2,,Petro‑Canada é,,\nb,45.2,-100.2,,,,\nc,45.3,-100.2,Depot,,,private\n")
    write_list(tmp_path / "f.npz", rows, "2026-12-12")
    assert [r.name for r in StationList(tmp_path / "f.npz").near(45.2, -100.2, 50.0)] == ["Petro‑Canada é", "Gas station"]


def test_stations_along_a_route_need_no_request_in_north_america_and_outages_are_not_taken_for_none(tmp_path: Path, monkeypatch) -> None:
    import requests as rq

    import drivecycle_gen.corridor as co
    from drivecycle_gen.station_lists import covers
    from drivecycle_gen.stations import StationFinder

    asked: list[str] = []

    def down(url, *_a, **_k):
        asked.append(url)
        raise rq.ConnectionError("offline")

    monkeypatch.setattr(co.requests, "post", down)
    monkeypatch.setattr(co.requests, "get", down)

    def line(lat0: float, lon0: float, km: int = 300):
        return np.full(km + 1, lat0), lon0 - np.arange(km + 1) / (111.32 * np.cos(np.radians(lat0))), np.arange(km + 1) * 1000.0

    # I-94 country, west of Detroit
    lat, lon, cum = line(42.27, -83.2)
    cs = co.CorridorStations(cache_dir=tmp_path / "c")
    for kind, radius in (("fuel", 4.0), ("ev_dc_fast", 8.0)):
        found, complete = cs.along(lat, lon, cum, kind)
        assert complete and len(found) >= 5 and all(f.offset_km <= radius for f in found)
        assert [f.pos_m for f in found] == sorted(f.pos_m for f in found)
        part, _ = cs.along(lat, lon, cum, kind, 50_000.0, 120_000.0)
        assert {f.record.id for f in part} <= {f.record.id for f in found} and all(50_000.0 <= f.pos_m <= 120_000.0 for f in part)
    near = StationFinder(cache_dir=tmp_path / "c").find_nearest(42.33, -83.05, kind="fuel")
    assert near is not None and near.source == "osm_list" and near.detour_km < 5.0
    assert not cs.incomplete and asked == []

    # Passing the same station on the way out and on the way back gives two places to stop
    rec = _charger("Once", 100.0)
    lat, lon = np.full(301, 41.5), -83.0 - np.arange(301) / 83.4
    out_back = co.place_on_route([rec], np.r_[lat, lat[:-1]], np.r_[lon, lon[-2::-1]], np.arange(601) * 1000.0, 5.0)
    assert [round(f.pos_m / 1000.0) for f in out_back] == [100, 500]

    # Elsewhere the search is live. Nobody answers: that is not "no stations here"
    lat, lon, cum = line(-33.9, 150.9)
    assert cs.along(lat, lon, cum, "ev_dc_fast") == ([], False) and cs.incomplete and asked

    # Where the lists hold good: Detroit, El Paso, San Luis Potosi, Ciudad Juarez, London, Sydney
    lats, lons = [42.3, 31.8, 22.2, 31.5, 51.5, -33.9], [-83.0, -106.3, -100.9, -106.6, -0.1, 151.2]
    assert list(covers("ev_dc_fast", lats, lons)) == [True, True, False, False, True, False]
    assert list(covers("fuel", lats, lons)) == [True, True, True, True, True, False]
    assert covers("ev_dc_fast", 51.5, -0.1) and not covers("anything", 51.5, -0.1)


def test_european_trips_use_the_bundled_lists_without_any_request(tmp_path: Path, monkeypatch) -> None:
    import requests as rq

    import drivecycle_gen.corridor as co
    from drivecycle_gen.station_lists import covers, in_europe, list_dates, station_list, stations_near
    from drivecycle_gen.stations import StationFinder

    asked: list[str] = []

    def down(url, *_a, **_k):
        asked.append(url)
        raise rq.ConnectionError("offline")

    monkeypatch.setattr(co.requests, "post", down)
    monkeypatch.setattr(co.requests, "get", down)

    # The A9 from Munich towards Nuremberg, as a straight line
    n = 150
    lat, lon, cum = np.linspace(48.14, 49.43, n + 1), np.linspace(11.60, 11.12, n + 1), np.arange(n + 1) * 1000.0
    cs = co.CorridorStations(cache_dir=tmp_path / "c")
    for kind in ("fuel", "ev_dc_fast", "ev_l2"):
        found, complete = cs.along(lat, lon, cum, kind)
        sources = {f.record.source for f in found}
        assert complete and len(found) >= 10 and sources == ({"osm_eu"} if kind == "fuel" else {"osm_eu", "bnetza"})
    assert cs.partial_list is False
    found, complete = cs.along(lat, lon + 5.0, cum, "ev_dc_fast")  # the same in Austria and Czechia: OpenStreetMap alone
    assert complete and {f.record.source for f in found} == {"osm_eu"} and cs.partial_list  # the page says that the list has gaps
    assert not cs.incomplete and asked == []
    near = StationFinder(cache_dir=tmp_path / "c").find_nearest(48.8566, 2.3522, kind="fuel")
    assert near is not None and near.source == "osm_eu" and near.detour_km < 5.0 and asked == []

    fuel, fast, slow = (station_list(kind, "europe") for kind in ("fuel", "ev_dc_fast", "ev_l2"))
    assert len(fuel) > 150_000 and len(fast) > 25_000 and len(slow) > 100_000
    assert datetime.fromisoformat(list_dates()["osm_eu"]) >= datetime(2026, 12, 1)
    for spot in ((48.14, 11.58), (48.86, 2.35), (51.51, -0.13), (59.91, 10.75), (40.42, -3.70), (52.23, 21.01)):
        chargers = stations_near("ev_dc_fast", *spot, 25.0)
        assert len(stations_near("fuel", *spot, 10.0)) >= 10 and len(chargers) >= 3
        assert all(20.0 <= c.power_kw <= 400.0 and {"CCS2", "Tesla"} & set(c.plugs) for c in chargers)
        assert not any({"CCS1", "NACS", "J1772"} & set(c.plugs) for c in chargers)
        assert all(2.0 <= c.power_kw <= 22.0 and set(c.plugs) <= {"Type 2", "Tesla"} for c in stations_near("ev_l2", *spot, 5.0))
    assert len(stations_near("fuel", 28.12, -15.43, 10.0)) >= 10  # Las Palmas, on the Canary Islands
    assert sum(c.lodging for c in stations_near("ev_l2", 47.27, 11.39, 30.0)) >= 5  # hotels around Innsbruck
    # The lists reach past the area they are used in, so a road along its edge has the stations on both sides
    for chargers in (fuel, fast, slow):
        assert in_europe(chargers.lat, chargers.lon, 0.51).all() and not in_europe(chargers.lat, chargers.lon).all()
    assert list(covers("fuel", [64.1, 28.1, 41.0, 35.7, 30.0], [-21.9, -15.4, 29.0, 51.4, 31.2])) == [True, True, True, False, False]


def test_charger_registers_add_to_openstreetmap_without_listing_a_site_twice(tmp_path: Path, monkeypatch) -> None:
    import drivecycle_gen.station_lists as sl

    # The bundled lists: much more than OpenStreetMap alone, in Germany and France (Swiss register files are not bundled)
    for area, spot, least in (("germany", (50.11, 8.68), 100), ("france", (45.76, 4.84), 60)):
        found = sl.stations_near("ev_dc_fast", *spot, 15.0)
        register = [c for c in found if c.source == sl.REGISTERS[area]]
        assert len(register) >= least and all(20.0 <= c.power_kw <= 400.0 and "CCS2" in c.plugs and c.name for c in register)
        alone = sl.station_list("ev_dc_fast", "europe").near(*spot, 15.0)
        assert len(found) > 1.3 * len(alone) and len({c.id for c in found}) == len(found)
        assert all(2.0 <= c.power_kw <= 22.0 and "Type 2" in c.plugs for c in sl.stations_near("ev_l2", *spot, 3.0) if c.source == sl.REGISTERS[area])
    assert {"bnetza", "irve"} < set(sl.list_dates())

    # Where the lists still have gaps: not in Germany and France, even right at the border
    towns = {"Kehl": (48.57, 7.81), "Strasbourg": (48.58, 7.75), "Ajaccio": (41.93, 8.74), "Basel": (47.55, 7.59), "Salzburg": (47.80, 13.04), "Turin": (45.07, 7.69), "Denver": (39.74, -104.99)}
    lat, lon = np.array(list(towns.values())).T
    assert dict(zip(towns, sl.has_gaps("ev_dc_fast", lat, lon).tolist())) == {
        "Kehl": False, "Strasbourg": False, "Ajaccio": False, "Basel": True, "Salzburg": True, "Turin": True, "Denver": False}
    assert not sl.has_gaps("fuel", lat, lon).any()

    # Lists made up for the purpose, in northern Germany (0.001 degrees of latitude are 111 m)
    def site(lat, name, plugs=("CCS2",), power=150.0, **more):
        return {"lat": lat, "lon": 9.0, "name": name, "brand": name, "power_kw": power, "ports": 2, "plugs": list(plugs), **more}

    for name in {f for files in sl.LIST_FILES.values() for f in files.values()} | {sl.REGISTER_AREA_FILE}:
        src = sl.DATA_DIR / name
        if src.exists():
            (tmp_path / name).write_bytes(src.read_bytes())
    sl.write_list(tmp_path / "fast_chargers_eu.npz", [
        site(53.0, "Same"), site(53.1, "Only here"), site(53.2, "Supercharger", ("CCS2", "Tesla")), site(53.3, "Tesla twice", ("Tesla",))], "2026-12-20")
    sl.write_list(tmp_path / "fast_chargers_de.npz", [
        site(53.001, "Same GmbH", power=300.0), site(53.2005, "Next to a Tesla site"), site(53.301, "Tesla", ("CCS2", "Tesla"))], "2026-12-08")
    sl.write_list(tmp_path / "level2_chargers_eu.npz", [site(53.0, "Inn", ("Type 2",), 11.0, lodging=True)], "2026-12-20")
    sl.write_list(tmp_path / "level2_chargers_de.npz", [site(53.0005, "Town works", ("Type 2",), 22.0, lodging=False)], "2026-12-08")

    def forget():
        for cached in (sl.station_list, sl._in_both, sl._list_dates, sl._outlines):
            cached.cache_clear()

    monkeypatch.setattr(sl, "DATA_DIR", tmp_path)
    try:
        forget()
        found = {c.name: c for c in sl.stations_near("ev_dc_fast", 53.15, 9.0, 40.0)}
        assert set(found) == {"Same GmbH", "Only here", "Supercharger", "Next to a Tesla site", "Tesla"}
        assert (found["Same GmbH"].source, found["Same GmbH"].power_kw, found["Same GmbH"].id) == ("bnetza", 300.0, "bnetza_dc_53.0010_9.0000")
        # A hotel that only OpenStreetMap knows of makes the register's charger a place to spend the night
        (inn,) = sl.stations_near("ev_l2", 53.0, 9.0, 5.0)
        assert (inn.name, inn.source, inn.lodging, inn.power_kw) == ("Town works", "bnetza", True, 22.0)

        # The register files may be deleted: OpenStreetMap is left
        for name in ("fast_chargers_de.npz", "level2_chargers_de.npz"):
            (tmp_path / name).unlink()
        forget()
        assert {c.name for c in sl.stations_near("ev_dc_fast", 53.15, 9.0, 40.0)} == {"Same", "Only here", "Supercharger", "Tesla twice"}
        assert set(sl.list_dates()) == {"osm_list", "afdc", "osm_eu", "irve"} and sl.has_gaps("ev_dc_fast", [53.0], [9.0]).all()
    finally:
        monkeypatch.undo()
        forget()


def test_charger_registers_are_read_and_put_together_into_sites(tmp_path: Path) -> None:
    import csv
    import json

    build = _build_station_lists()

    # Germany: up to six points on a line, a decimal comma, and either a power for each plug or one for all
    head = "Ladeeinrichtungs-ID;Betreiber;Anzeigename (Karte);Ort;Breitengrad;Längengrad;Standortbezeichnung;" + ";".join(f"Steckertypen{k};Nennleistung Stecker{k}" for k in range(1, 7))
    ccs, socket = "DC Fahrzeugkupplung Typ Combo 2 (CCS)", "AC Typ 2 Steckdose"
    lines = [
        f'1;IONITY GmbH;;Greding;49,0400;11,3500;;{ccs};350;"{ccs}; DC CHAdeMO";"350; 50"' + ";" * 8,
        f'2;Volt AG & Co. KG;;HOF;50,3000;11,9000;Hotel Post;{socket};22;"{socket}; AC Schuko";"11; 3,7"' + ";" * 8,
        f"3;Tesla Germany GmbH;;Hof;50,3100;11,9000;;{ccs};250" + ";" * 10,
    ]
    (tmp_path / "de.csv").write_text("Ladesäulenregister;\nLetzte Aktualisierung vom: 08.12.2026;\n" + "\n".join([head, *lines]) + "\n", encoding="utf-8-sig")
    fast, slow, as_of = build.germany(tmp_path / "de.csv")
    assert as_of == "2026-12-08" and [(p["name"], p["power_kw"], p["plugs"]) for p in fast] == [
        ("IONITY, Greding", 350.0, ["CCS2"]), ("IONITY, Greding", 350.0, ["CCS2", "CHAdeMO"]), ("Tesla Germany, Hof", 250.0, ["CCS2", "Tesla"])]
    assert [(p["name"], p["power_kw"], p["lodging"]) for p in slow] == [("Volt, Hof", 22.0, True), ("Volt, Hof", 11.0, True)]
    (ionity, tesla), about = build.register_sites(fast, True)
    assert (ionity["ports"], ionity["plugs"], tesla["ports"]) == (2, ["CCS2", "CHAdeMO"], 1)
    assert about == {"sites": 2, "points": 3, "power given": 2, "power network": 0, "power assumed": 0}

    # France: one point on a line, power in watts now and then, two-wheelers and lorries among them
    cols = ["nom_enseigne", "nom_operateur", "nom_station", "adresse_station", "puissance_nominale", "prise_type_2", "prise_type_combo_ccs", "prise_type_chademo",
            "condition_acces", "station_deux_roues", "consolidated_latitude", "consolidated_longitude", "datagouv_last_modified"]
    base = dict.fromkeys(cols, "false") | {"nom_operateur": "Op", "nom_station": "S", "adresse_station": "1 Rue X, 38000 GRENOBLE", "condition_acces": "Accès libre",
                                           "consolidated_latitude": "45.2", "consolidated_longitude": "5.7", "datagouv_last_modified": "2026-12-19T05:40:06"}
    rows = [
        {"nom_enseigne": "Tesla", "puissance_nominale": "250", "prise_type_combo_ccs": "true", "nom_station": "Avallon, France", "adresse_station": "33, rue X"},
        {"nom_enseigne": "IONITY GmbH IONITY Langres", "puissance_nominale": "350", "prise_type_combo_ccs": "true", "adresse_station": "Aire de Langres"},
        {"nom_enseigne": "Fast SAS", "puissance_nominale": "150000", "prise_type_combo_ccs": "true", "condition_acces": "Accès réservé"},
        {"nom_enseigne": "Both", "puissance_nominale": "22", "prise_type_combo_ccs": "true", "prise_type_2": "true"},
        {"nom_enseigne": "Bikes", "puissance_nominale": "3", "prise_type_2": "true", "station_deux_roues": "true"},
        {"nom_enseigne": "Milence", "puissance_nominale": "400", "prise_type_combo_ccs": "true"},
        {"nom_enseigne": "Town", "nom_station": "Hôtel de Ville", "puissance_nominale": "0", "prise_type_2": "true"},
        {"nom_enseigne": "Household", "puissance_nominale": "3"},
    ]
    with open(tmp_path / "fr.csv", "w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, cols)
        out.writeheader()
        out.writerows(base | r for r in rows)
    fast, slow, as_of = build.france(tmp_path / "fr.csv")
    assert as_of == "2026-12-19" and [(p["name"], p["power_kw"]) for p in fast] == [("Tesla, Avallon", 250.0), ("IONITY Langres", 350.0), ("Fast, Grenoble", 150.0)]
    assert [(p["brand"], p["power_kw"], p["lodging"]) for p in slow] == [("Both", 22.0, False), ("Town", 0.0, False)]
    (site,), about = build.register_sites(slow, False)  # the same place, reported by two
    assert (site["brand"], site["power_kw"], site["ports"], about["power given"]) == ("Both", 22.0, 1, 1)

    # Switzerland: the facts are in the text shown on the map
    text = ("<tr><td>Socket CCS<br/>150.0kW<br/>x</td></tr><tr><td>Socket Type 2<br/>43.0kW<br/>x</td></tr>"
            '<td class="cell-left">Operator</td><td>{}</td></tr><tr><td class="cell-left">Location</td><td>Dorfstrasse 2, 7220 Schiers</td>')
    data = {"generated_at": "2026-12-21T23:37:29Z", "features": [
        {"id": f"{code}*1", "geometry": {"coordinates": [9.68, lat]}, "properties": {"description": text.format(who)}}
        for code, lat, who in (("CH*SIN", 46.9, '<a href="https://sintio.ch">Sintio</a>'), ("CH*ECU", 47.0, "Not specified"))]}
    (tmp_path / "ch.json").write_text(json.dumps(data), encoding="utf-8")
    fast, slow, as_of = build.switzerland(tmp_path / "ch.json")
    assert as_of == "2026-12-21" and [p["name"] for p in fast] == ["Sintio, Schiers", "eCarUp, Schiers"] and len(slow) == 2
    assert [s["power_kw"] for s in build.register_sites(slow, False)[0]] == [22.0, 22.0]

    # A network's other sites speak for one without a power; a position outside the country is a wrong one
    volt = [build._register_row(48.0 + 0.1 * k, 10.0, 200.0, True, "Volt GmbH", "") for k in range(10)]
    silent = [build._register_row(50.0, 10.0, 0.0, True, who, "") for who in ("Volt GmbH", "Else AG", "Tesla SARL")]
    got = {s["brand"]: (s["power_kw"], s["how"]) for s in build.register_sites([*volt, *({**p, "lat": 50.0 + k} for k, p in enumerate(silent))], True)[0] if s["lat"] >= 50.0}
    assert got == {"Volt": (200.0, "network"), "Else": (50.0, "assumed"), "Tesla": (150.0, "assumed")}
    square = [np.array([[9.0, 47.0], [11.0, 47.0], [11.0, 49.0], [9.0, 49.0], [9.0, 47.0]])]
    assert [p["lat"] for p in build._near_country([{"lat": x, "lon": 10.0} for x in (48.0, 49.01, 49.1, 0.0)], square)] == [48.0, 49.01]


def test_european_plugs_fit_the_cars_that_can_use_them() -> None:
    from drivecycle_gen.scheduler import _can_charge_at, _fits_level2
    from drivecycle_gen.stations import StationFinder
    from drivecycle_gen.vehicle import build_vehicle_spec

    ev = {plug: build_vehicle_spec("midsize_suv", "bev", dc_plug=plug) for plug in ("any", "ccs", "nacs")}
    phev = build_vehicle_spec("midsize_suv", "phev")

    def fits(check, *plugs):
        return [check(ev[p], _charger("X", 100.0, plugs=plugs)) for p in ("any", "ccs", "nacs")]

    # Any CCS2 charger takes every car; a site for Teslas alone only a Tesla; an old CHAdeMO one none
    assert fits(_can_charge_at, "CCS2") == fits(_can_charge_at, "CCS2", "Tesla") == [True, True, True]
    assert fits(_can_charge_at, "Tesla") == [True, False, True] and fits(_can_charge_at, "CHAdeMO") == [False, False, False]
    # North America is as it was: a CCS1 charger is no use to a car that charges on NACS only
    assert fits(_can_charge_at, "CCS1") == [True, True, False] and fits(_can_charge_at, "NACS") == [True, False, True]
    assert fits(_fits_level2, "Type 2") == [True, True, True] and fits(_fits_level2, "Tesla") == [True, False, True]
    assert _fits_level2(phev, _charger("X", 100.0, plugs=("Type 2",))) and not _fits_level2(phev, _charger("X", 100.0, plugs=("Tesla",)))

    # The live search, still used on other continents, tells the two CCS plugs apart as well
    def found(tags):
        (rec,) = StationFinder._records_from_elements([{"type": "node", "id": 1, "lat": -33.9, "lon": 151.2, "tags": {"amenity": "charging_station", **tags}}], -33.9, 151.2)
        return rec.plugs

    assert found({"socket:type2_combo": "2"}) == ["CCS2"] and found({"socket:type1_combo": "2"}) == ["CCS1", "J1772"]


def test_european_charger_rows_say_what_openstreetmap_says_and_guess_with_care() -> None:
    build = _build_station_lists()

    def at(lat, lon=10.0, **tags):
        return {"lat": lat, "lon": lon, "tags": {k.replace("__", ":"): v for k, v in tags.items()}}

    def rows(stations, points=(), lodging=()):
        fast, slow, about = build.european_charger_rows(list(stations), list(points), list(lodging))
        return {r["name"]: r for r in fast}, {r["name"]: r for r in slow}, about

    fast, slow, about = rows([
        at(50.0, name="Hub", socket__type2_combo="4", socket__type2_combo__output="2 x 300 kW", socket__chademo="1", socket__type2="2", socket__type2__output="43 kW"),
        at(50.1, name="Megawatt", socket__type2_combo="2", socket__type2_combo__output="600 kW"),
        at(50.2, name="No power", socket__type2_combo="yes"),
        at(50.3, name="Open", brand="Tesla Supercharger", socket__type2_combo="8", access="customers"),
        at(50.4, name="Teslas only", brand="Tesla Supercharger", socket__tesla_supercharger="8", socket__type2_combo="8", access__conditional="yes @ tesla_vehicles"),
        at(50.5, name="Street", capacity="2"),
        at(50.6, name="Strong", maxpower="150 kW", capacity="150"),  # the power given as the number of plugs too
        *(at(51.0 + 0.1 * k, name=name, **tags) for k, (name, tags) in enumerate({
            "Private": {"socket__type2_combo": "1", "access": "private"}, "Lorries": {"socket__type2_combo": "1", "motorcar": "no"},
            "Bikes": {"bicycle": "yes"}, "Household": {"socket__schuko": "2"}, "Old Leaf": {"socket__chademo": "1"}}.items())),
    ])
    assert set(fast) == {"Hub", "Megawatt", "No power", "Open", "Teslas only", "Strong"} and set(slow) == {"Hub", "Street"}
    assert {n: r["power_kw"] for n, r in fast.items()} == {"Hub": 300.0, "Megawatt": 400.0, "No power": 50.0, "Open": 150.0, "Teslas only": 150.0, "Strong": 150.0}
    assert (fast["Hub"]["plugs"], fast["Hub"]["ports"]) == (["CCS2", "CHAdeMO"], 4) and (fast["Strong"]["plugs"], fast["Strong"]["ports"]) == (["CCS2"], 0)
    assert fast["Open"]["plugs"] == ["CCS2", "Tesla"] and fast["Teslas only"]["plugs"] == ["Tesla"]
    # No more than the 22 kW up to which the simulator takes a charger for an AC one; nothing said is 11 kW, plug unknown
    assert (slow["Hub"]["power_kw"], slow["Hub"]["plugs"]) == (22.0, ["Type 2"])
    assert (slow["Street"]["power_kw"], slow["Street"]["plugs"], slow["Street"]["ports"]) == (11.0, [], 2)
    assert about["fast"] == {"sites": 6, "plug not given": 1, "power given": 3, "power network": 0, "power assumed": 3}

    # A network's other sites speak for one that says nothing, once there are ten of them
    net = [at(40.0 + 0.1 * k, name=f"N{k}", network="Volt", socket__type2_combo="2", socket__type2_combo__output="200 kW") for k in range(10)]
    silent = at(45.0, name="Silent", network="Volt")
    fast, slow, _ = rows([*net, silent])
    assert fast["Silent"]["power_kw"] == 200.0 and fast["Silent"]["how"] == "network" and not slow
    fast, slow, _ = rows([*net[:9], silent])
    assert "Silent" not in fast and slow["Silent"]["power_kw"] == 11.0

    # The charge points mapped beside a station fill in what it does not say; a hotel next door makes it a place to sleep
    points = [at(50.0 + 1e-5 * k, man_made="charge_point", socket__type2_combo="1", socket__type2_combo__output="150 kW") for k in range(3)]
    fast, _, _ = rows([at(50.0, name="Row")], points)
    assert (fast["Row"]["power_kw"], fast["Row"]["ports"]) == (150.0, 3)
    _, slow, _ = rows([at(50.0, name="By the inn", socket__type2="2"), at(50.1, name="Alone", socket__type2="2")], lodging=[(50.0005, 10.0)])
    assert (slow["By the inn"]["lodging"], slow["Alone"]["lodging"]) == (True, False)
    # Columns mapped one by one are one site; another network's beside them is its own
    row = [at(50.0 + 2e-4 * k, name=f"C{k}", brand="Volt", socket__type2_combo="1", socket__type2_combo__output="100 kW") for k in range(3)]
    fast, _, _ = rows([*row, at(50.0, name="Other", brand="Ampere", socket__type2_combo="1")])
    assert len(fast) == 2 and max(r["ports"] for r in fast.values()) == 3


def test_driver_looks_ahead_and_picks_among_the_chargers_in_reach(tmp_path: Path, monkeypatch) -> None:
    """The stop was the station nearest to where the battery ran low, or a made-up charger at that very spot."""
    import drivecycle_gen.scheduler as scheduler_mod
    from drivecycle_gen.corridor import CorridorStations, place_on_route
    from drivecycle_gen.regions import US_CROSS_COUNTRY
    from drivecycle_gen.vehicle import build_vehicle_spec

    def drive(chargers, edges=9, complete=True, plug="any", vtype="bev", fuel=(), level2=(), **kw):
        n = edges * 11
        class Known(CorridorStations):
            def along(self, lat, lon, cum_m, kind, lo_m=0.0, hi_m=float("inf"), radius_km=None):
                self.incomplete |= not complete
                found = place_on_route(list({"ev_dc_fast": chargers, "fuel": fuel, "ev_l2": level2}[kind]), lat, lon, cum_m, 8.0)
                return [f for f in found if lo_m <= f.pos_m <= hi_m], complete

        monkeypatch.setattr(scheduler_mod, "CorridorStations", Known)
        monkeypatch.setattr(scheduler_mod.StationFinder, "find_nearest", lambda self, *a, **k: None)
        sched = generate_road_trip(
            waypoints=[_corridor_pt(0, "A", 5.0), _corridor_pt(n, "B", 5.0)], region=US_CROSS_COUNTRY,
            route_provider=_straight_corridor_provider(tmp_path, n, 5.0), start_time=datetime(2026, 7, 11, 8), weather="climatology",
            vehicle=build_vehicle_spec("midsize_suv", vtype, ev_range_mi=280 if vtype == "bev" else None, dc_plug=plug),
            use_overpass=True, dt_s=1.0, seed=0, cache_dir=str(tmp_path / "cache"), **kw,
        )
        _, soaks = _road_trip_events(sched)
        return sched.manifest.ground_truth, [s.ground_truth["location_name"] for s in soaks], soaks, sched

    # The fast one wins over a slow one that is nearer to where the battery runs low
    gt, names, soaks, _ = drive([_charger("Fast", 290.0), _charger("Slow", 330.0, power=50.0)])
    assert gt["completed"] and names == ["Fast"] and soaks[0].ground_truth["station_source"] == "afdc"
    # A station right beside the road wins over one 6 km off it
    assert drive([_charger("Beside", 300.0), _charger("Far off", 320.0, off_km=6.0)])[1] == ["Beside"]

    # There is nothing between 170 and 390 km, so the driver charges before the gap, well before running low
    gt, names, soaks, _ = drive([_charger("Before gap", 170.0), _charger("After gap", 390.0)], edges=10)
    assert gt["completed"] and names[0] == "Before gap" and float(soaks[0].ground_truth["energy_pct_start"]) > 45.0

    # Plugs that do not fit are passed by; a CHAdeMO-only charger fits no car here
    mix = [_charger("Tesla", 250.0, plugs=("NACS",)), _charger("Combo", 190.0), _charger("Old", 255.0, plugs=("CHAdeMO",))]
    assert [drive(mix, plug=p)[1] for p in ("any", "ccs", "nacs")] == [["Tesla"], ["Combo"], ["Tesla"]]

    # All stations are known and none is in reach: no charger is made up, and the car runs out
    gt, names, *_ = drive([_charger("Too far", 480.0)])
    search = gt["station_search"]
    assert gt["completed"] is False and names == []
    assert (search["live"], search["complete"], search["no_charger_in_reach"], set(search["list_dates"])) == (True, True, True, {"afdc", "osm_list", "osm_eu", "bnetza", "irve"})
    assert search["partial_list"] is False
    # A gap too long for the car: it gets as far as it can, without charging again and again before the gap
    gt, names, *_ = drive([_charger("Before gap", 170.0), _charger("Too far", 700.0)], edges=13)
    assert gt["completed"] is False and names == ["Before gap"]
    # The search did not answer: the stop is still planned, and can be told from a real one
    gt, names, soaks, _ = drive([], complete=False)
    assert gt["completed"] and names and all("station_source" not in s.ground_truth for s in soaks)
    assert gt["station_search"]["complete"] is False
    from drivecycle_gen.web import serialize_schedule_for_ui

    def shown(*args, **kw):
        return serialize_schedule_for_ui(drive(*args, **kw)[3], title="t", cli_command="c")

    made_up, real = shown([], complete=False), shown([_charger("Fast", 290.0)])
    assert [s["made_up"] for s in made_up["stops"]] == [True] and made_up["station_search"]["complete"] is False
    assert [(s["name"], s["made_up"], s["source"]) for s in real["stops"]] == [("Fast", False, "afdc")]

    # The night is spent at a Level 2 charger, rather a hotel's than one nearer by, and charges at its power
    def slow(name, km, power, lodging):
        return _charger(name, km, power=power, plugs=("J1772",)).model_copy(
            update={"id": f"afdc_l2_{name}", "station_type": "ev_l2", "lodging": lodging})

    road = [_charger(f"DC {k}", 60.0 * k) for k in range(1, 13)]
    day = dict(edges=13, max_daily_drive_hours=3.5)
    nights = [slow("Town hall", 415.0, 7.2, False), slow("Inn", 395.0, 11.0, True), slow("Museum", 430.0, 19.2, False)]
    gt, names, soaks, _ = drive(road, level2=nights, **day)
    night = next(s for s in soaks if s.stop_type == "hotel")
    assert gt["completed"] and night.ground_truth["location_name"] == "Inn" and night.charger_kw == 11.0
    assert night.ground_truth["energy_pct_end"] > 90.0
    # No hotel around: any Level 2 charger, at no more than the 11.5 kW the car takes. None at all: as before
    night = next(s for s in drive(road, level2=nights[2:], **day)[2] if s.stop_type == "hotel")
    assert (night.ground_truth["location_name"], night.charger_kw) == ("Museum", 11.5)
    night = next(s for s in drive(road, **day)[2] if s.stop_type == "hotel")
    assert night.ground_truth["location_name"].startswith("DC") and night.charger_kw == 7.2

    # Fuel stops use the real stations too
    pumps = [_charger("Pump", 330.0 + 14.0 * k).model_copy(update={"id": f"f{k}", "name": f"Pump {k}", "station_type": "fuel"}) for k in range(20)]
    gt, names, soaks, _ = drive([], edges=13, vtype="ice", fuel=pumps)
    assert gt["completed"] and names and all(n.startswith("Pump") and s.refueled for n, s in zip(names, soaks))


def test_added_charging_stop_goes_to_a_charger_that_fits_the_car(tmp_path: Path, monkeypatch) -> None:
    """A charging stop added by hand went to the nearest charger, for a CCS car also to one for Teslas alone."""
    import drivecycle_gen.stations as stations_mod
    from drivecycle_gen.models import WaypointStop
    from drivecycle_gen.scheduler import _can_charge_at
    from drivecycle_gen.station_lists import station_list, stations_near
    from drivecycle_gen.stations import StationFinder
    from drivecycle_gen.vehicle import build_vehicle_spec

    cars = {plug: build_vehicle_spec("midsize_suv", "bev", ev_range_mi=280, dc_plug=plug) for plug in ("any", "ccs", "nacs")}

    # 1. The bundled lists of both continents, with their names for Tesla's plug and for the one of other cars: stops
    #    at sites for Teslas alone, spread over the continent
    finder = StationFinder(cache_dir=tmp_path / "c")
    for area, tesla_plug, ccs_plug in (("north_america", "NACS", "CCS1"), ("europe", "Tesla", "CCS2")):
        chargers = station_list("ev_dc_fast", area)
        sites = [st for st in chargers.near(chargers.lat, chargers.lon, 0.01) if st.plugs == [tesla_plug]]
        sites = sites[:: max(1, len(sites) // 80)]
        moved = 0
        for site in sites:
            plain = finder.find_nearest(site.lat, site.lon, kind="ev_dc_fast", max_radius_km=15.0)
            found = {
                plug: finder.find_nearest(site.lat, site.lon, kind="ev_dc_fast", max_radius_km=15.0, usable=lambda st: _can_charge_at(car, st))
                for plug, car in cars.items()
            }
            assert found["nacs"] is not None and _can_charge_at(cars["nacs"], found["nacs"])
            assert found["any"] == plain or plain.plugs == ["CHAdeMO"]
            fitting = [st for st in stations_near("ev_dc_fast", site.lat, site.lon, 15.0) if ccs_plug in st.plugs]
            assert (found["ccs"] is None) == (not fitting)
            if found["ccs"] is not None:
                assert ccs_plug in found["ccs"].plugs
                moved += found["ccs"].id != plain.id
        assert moved > len(sites) // 3

    # Elsewhere, among what a live search finds, and what the place search finds while that one is down
    here = [_charger(name, km, plugs=plugs).model_copy(update={"lat": -33.9, "detour_km": km}) for name, km, plugs in (("Tesla", 1.0, ("NACS",)), ("Combo", 4.0, ("CCS1",)))]
    for down in (False, True):
        finder._outage_until = float("inf") if down else 0.0
        monkeypatch.setattr(finder, "_query_overpass", lambda *a, **k: [] if down else here)
        monkeypatch.setattr(finder, "_query_photon", lambda *a: here)
        names = [finder.find_nearest(-33.9, here[0].lon, kind="ev_dc_fast", usable=lambda st: _can_charge_at(car, st)).name for car in cars.values()]
        assert names == ["Tesla", "Combo", "Tesla"]

    # 2. Whole trips, with a stop asked for 110 km along the road
    def stops_of(stations, plug="any", vtype="bev", mode="charge", n=44, by_hand=True, **kw):
        monkeypatch.setattr(stations_mod, "CURATED_STATIONS", list(stations))
        asked = [WaypointStop(point=_corridor_pt(22, "Asked for", 5.0), mode=mode)] if by_hand else []
        car = cars[plug] if vtype == "bev" else build_vehicle_spec("midsize_suv", vtype, dc_plug=plug)
        trip = generate_road_trip(
            [_corridor_pt(0, "A", 5.0), *asked, _corridor_pt(n, "B", 5.0)], GREAT_LAKES_CORRIDOR, _straight_corridor_provider(tmp_path, n, 5.0),
            start_time=datetime(2026, 7, 11, 8), weather="climatology", vehicle=car, use_overpass=False, dt_s=1.0, seed=0,
            cache_dir=str(tmp_path / "cache"), **{"auto_vehicle_stops": False, "snap_stops": True, **kw},
        )
        return [s.ground_truth["location_name"] for s in _road_trip_events(trip)[1]]

    tesla, combo = _charger("Tesla", 111.0, plugs=("NACS",)), _charger("Combo", 116.0)
    old = _charger("Old", 110.0, plugs=("CHAdeMO",))
    for mode in ("charge", "auto"):
        assert [stops_of([old, tesla, combo], plug, mode=mode) for plug in cars] == [["Tesla"], ["Combo"], ["Tesla"]]
    # None that fits within 15 km: the stop stays where it was asked for, as it does where there is no charger
    assert stops_of([old, tesla, _charger("Far", 130.0)], "ccs") == stops_of([], "ccs") == ["Asked for"]

    # A stop to charge and refuel: plazas have to fit too. What fits a fast charger is no matter to a car that
    # does not use one, whatever plug the page still has selected for it
    plaza = tesla.model_copy(update={"id": "plaza", "name": "Plaza", "station_type": "combo", "plugs": ["NACS", "Gasoline"]})
    pump = tesla.model_copy(update={"id": "pump", "name": "Pump", "station_type": "fuel", "power_kw": 0.0, "plugs": ["Gasoline", "Diesel"]})
    assert [stops_of([plaza, combo], plug, mode="charge_and_refuel") for plug in cars] == [["Plaza"], ["Combo"], ["Plaza"]]
    for vtype in ("ice", "phev"):
        assert stops_of([plaza, combo], "ccs", vtype, mode="charge_and_refuel") == ["Plaza"]
        assert stops_of([pump, combo], "ccs", vtype, mode="refuel") == ["Pump"]
    assert stops_of([pump, combo], "ccs", mode="refuel") == ["Pump"]

    # 3. Stops the planner adds without the list of stations beside the road: at a fixed distance, and by range
    road = [_charger(f"{name} {k}", 20.0 * k + off, plugs=plugs) for k in range(1, 30) for name, off, plugs in (("Tesla", 0.0, ("NACS",)), ("Combo", 6.0, ("CCS1",)))]
    for how in ({"auto_stop_interval_km": 100.0}, {"auto_vehicle_stops": True}):
        for plug, kinds in (("ccs", {"Combo"}), ("nacs", {"Tesla"})):
            names = stops_of(road, plug, n=110, by_hand=False, **how)
            assert names and {name.split()[0] for name in names} == kinds, (how, plug, names)


def test_plugin_hybrid_sleeps_at_a_level2_hotel_and_never_fast_charges(tmp_path: Path, monkeypatch) -> None:
    """A plug-in hybrid charged overnight at a gas station, and at 50 kW where the user asked for a charge."""
    import drivecycle_gen.scheduler as scheduler_mod
    from drivecycle_gen.corridor import CorridorStations, place_on_route
    from drivecycle_gen.regions import US_CROSS_COUNTRY
    from drivecycle_gen.scheduler import _apply_charge_soak
    from drivecycle_gen.vehicle import build_vehicle_spec

    def place(name, km, kind, power=0.0, lodging=False):
        return _charger(name, km, power=power, plugs=()).model_copy(update={"id": f"{kind}_{name}", "station_type": kind, "lodging": lodging})

    pumps = [place(f"Pump {k}", 20.0 * k, "fuel") for k in range(1, 70)]
    fast = [_charger(f"DC {k}", 30.0 * k) for k in range(1, 46)]

    def drive(level2, cadence="every_day", stops=(), fuel_range=None, n=1300 // 5):
        class Known(CorridorStations):
            def along(self, lat, lon, cum_m, kind, lo_m=0.0, hi_m=float("inf"), radius_km=None):
                found = place_on_route(list({"ev_dc_fast": fast, "fuel": pumps, "ev_l2": level2}[kind]), lat, lon, cum_m, 8.0)
                return [f for f in found if lo_m <= f.pos_m <= hi_m], True

        monkeypatch.setattr(scheduler_mod, "CorridorStations", Known)
        monkeypatch.setattr(scheduler_mod.StationFinder, "find_nearest", lambda self, *a, **k: None)
        car = build_vehicle_spec("midsize_suv", "phev", plug_in_cadence=cadence, fuel_range_mi=fuel_range)
        sched = generate_road_trip(
            waypoints=[_corridor_pt(0, "A", 5.0), *stops, _corridor_pt(n, "B", 5.0)], region=US_CROSS_COUNTRY,
            route_provider=_straight_corridor_provider(tmp_path, n, 5.0), start_time=datetime(2026, 7, 11, 8), weather="climatology",
            vehicle=car, use_overpass=True, dt_s=1.0, seed=0, cache_dir=str(tmp_path / "cache"), max_daily_drive_hours=6.0,
        )
        _, soaks = _road_trip_events(sched)
        assert sched.manifest.ground_truth["completed"]
        assert all(not s.plugged_in or s.charger_kw <= 7.2 for s in soaks) and not any("DC" in s.ground_truth["location_name"] for s in soaks)
        return [s for s in soaks if s.stop_type == "hotel"], [s for s in soaks if s.stop_type != "hotel"]

    inns = [place(f"Inn {k}", 45.0 * k, "ev_l2", power=11.0, lodging=True) for k in range(1, 29)]
    for fuel_range in (None, 300.0):  # also with a small tank, which then runs low around bedtime
        nights, days = drive(inns, fuel_range=fuel_range)
        assert nights and all(s.ground_truth["location_name"].startswith("Inn") for s in nights)
        # It leaves with a full battery, and gets its fuel at a fuel station
        assert all(s.plugged_in and s.charger_kw == 7.2 and s.ground_truth["energy_added_kwh"] > 5.0 and not s.refueled for s in nights)
        assert days and all(s.refueled and not s.plugged_in and s.ground_truth["location_name"].startswith("Pump") for s in days)

    # A library's charger is no place to sleep. Without a hotel charger the car stays uncharged, as it does for
    # a driver who never plugs in
    libraries = [c.model_copy(update={"lodging": False, "id": f"lib_{k}"}) for k, c in enumerate(inns)]
    # nor is a charger with only Tesla's plug of use: a plug-in hybrid has no adapter for it
    tesla_only = [c.model_copy(update={"plugs": ["NACS"]}) for c in inns]
    for level2, cadence in (((), "every_day"), (libraries, "every_day"), (tesla_only, "every_day"), (inns, "never")):
        nights, _ = drive(level2, cadence=cadence)
        assert nights and all(not s.plugged_in and s.charger_kw == 0.0 for s in nights)
        assert all(s.ground_truth["location_name"].startswith("Pump") for s in nights)

    from drivecycle_gen.scheduler import _fits_level2

    tesla_plug, both_plugs = tesla_only[0], tesla_only[0].model_copy(update={"plugs": ["J1772", "NACS"]})
    ev = {plug: build_vehicle_spec("midsize_suv", "bev", dc_plug=plug) for plug in ("any", "ccs", "nacs")}
    assert [_fits_level2(ev[plug], tesla_plug) for plug in ("any", "ccs", "nacs")] == [True, False, True]
    assert not _fits_level2(build_vehicle_spec("midsize_suv", "phev"), tesla_plug)
    assert all(_fits_level2(car, both_plugs) and _fits_level2(car, inns[0]) for car in (*ev.values(), build_vehicle_spec("midsize_suv", "phev")))

    # A charge stop the user adds is a Level 2 stop too
    from drivecycle_gen.models import WaypointStop

    _, days = drive(inns, stops=[WaypointStop(point=_corridor_pt(40, "Lunch", 5.0), mode="charge", dwell_min=60.0)])
    (lunch,) = [s for s in days if s.ground_truth["location_name"] == "Lunch"]
    assert lunch.plugged_in and lunch.charger_kw == 7.2 and 4.0 < lunch.ground_truth["energy_added_kwh"] < 7.0
    phev = build_vehicle_spec("midsize_suv", "phev")
    soak = dict(vehicle=phev, cur_ev_frac=0.0, cur_fuel_frac=1.0, soak_dur_s=1800.0, plugged=True)
    assert _apply_charge_soak(charger_kw=150.0, **soak) == _apply_charge_soak(charger_kw=7.2, **soak)


def test_driver_drives_on_to_the_hotel_they_planned(tmp_path: Path, monkeypatch) -> None:
    """Late in the day a charge stop became the night's stop, even an hour short of the hotel the user had planned."""
    import drivecycle_gen.scheduler as scheduler_mod
    from drivecycle_gen.corridor import CorridorStations, place_on_route
    from drivecycle_gen.models import WaypointStop
    from drivecycle_gen.regions import US_CROSS_COUNTRY
    from drivecycle_gen.vehicle import build_vehicle_spec

    fast = [_charger(f"DC {k}", 30.0 * k) for k in range(1, 46)]

    class Known(CorridorStations):
        def along(self, lat, lon, cum_m, kind, lo_m=0.0, hi_m=float("inf"), radius_km=None):
            found = place_on_route(fast if kind == "ev_dc_fast" else [], lat, lon, cum_m, 8.0)
            return [f for f in found if lo_m <= f.pos_m <= hi_m], True

    monkeypatch.setattr(scheduler_mod, "CorridorStations", Known)
    monkeypatch.setattr(scheduler_mod.StationFinder, "find_nearest", lambda self, *a, **k: None)

    def stops_before_the_motel(mode, dwell_min):
        motel = WaypointStop(point=_corridor_pt(140, "Motel", 5.0), mode=mode, dwell_min=dwell_min)  # 700 km on, an hour past the last charge
        sched = generate_road_trip(
            waypoints=[_corridor_pt(0, "A", 5.0), motel, _corridor_pt(260, "B", 5.0)], region=US_CROSS_COUNTRY,
            route_provider=_straight_corridor_provider(tmp_path / mode, 260, 5.0), start_time=datetime(2026, 7, 11, 8), weather="climatology",
            vehicle=build_vehicle_spec("midsize_suv", "bev", ev_range_mi=180.0), use_overpass=True, dt_s=1.0, seed=0,
            cache_dir=str(tmp_path / "cache"), max_daily_drive_hours=5.45,
        )
        _, soaks = _road_trip_events(sched)
        assert sched.manifest.ground_truth["completed"]
        names = [s.ground_truth["location_name"] for s in soaks]
        return [s.stop_type for s in soaks[: names.index("Motel")]]

    before = stops_before_the_motel("hotel", 600.0)
    assert len(before) >= 4 and set(before) == {"charge"}
    # A stop that is no bed changes nothing: the day's driving still ends at the charger
    assert stops_before_the_motel("park", 20.0)[-1] == "hotel"


def test_driver_copes_where_chargers_are_slow_far_apart_or_off_the_route(tmp_path: Path, monkeypatch) -> None:
    """Found by driving the app: an EV ran out in northern BC and after Death Valley on trips that can be driven."""
    import drivecycle_gen.scheduler as scheduler_mod
    from drivecycle_gen.corridor import CorridorStations, place_on_route
    from drivecycle_gen.models import WaypointStop
    from drivecycle_gen.regions import US_CROSS_COUNTRY
    from drivecycle_gen.scheduler import _MAX_CHARGE_STAY_S, _apply_charge_soak, _dc_charge_dwell_s
    from drivecycle_gen.vehicle import build_vehicle_spec

    car = build_vehicle_spec("midsize_suv", "bev", ev_range_mi=280)
    asked_radius: list[float] = []

    def drive(chargers, edges, via=None, vehicle=car, start_hour=8, **kw):
        n = edges * 11

        class Known(CorridorStations):
            def along(self, lat, lon, cum_m, kind, lo_m=0.0, hi_m=float("inf"), radius_km=None):
                asked_radius.append(radius_km or 8.0)
                found = place_on_route(list(chargers if kind == "ev_dc_fast" else []), lat, lon, cum_m, radius_km or 8.0)
                return [f for f in found if lo_m <= f.pos_m <= hi_m], True

        monkeypatch.setattr(scheduler_mod, "CorridorStations", Known)
        monkeypatch.setattr(scheduler_mod.StationFinder, "find_nearest", lambda self, *a, **k: None)
        sched = generate_road_trip(
            waypoints=[_corridor_pt(0, "A", 5.0), *([via] if via else []), _corridor_pt(n, "B", 5.0)], region=US_CROSS_COUNTRY,
            route_provider=_straight_corridor_provider(tmp_path / f"g{len(asked_radius)}", n, 5.0),
            start_time=datetime(2026, 7, 11, start_hour), weather="climatology", vehicle=vehicle, use_overpass=True, dt_s=1.0, seed=0,
            cache_dir=str(tmp_path / "cache"), **kw,
        )
        _, soaks = _road_trip_events(sched)
        return sched.manifest.ground_truth, [s.ground_truth["location_name"] for s in soaks], soaks

    # The only charger before a 250 km gap is a 24 kW one. An hour there adds some 19 kWh, which is not enough
    # for the gap: the driver stays until it is, and no longer.
    gt, names, soaks = drive([_charger("Slow", 250.0, power=24.0), _charger("Next", 500.0)], edges=12)
    assert gt["completed"] and names == ["Slow", "Next"]
    slow, nxt = soaks
    assert 90.0 * 60.0 < slow.duration_s < _MAX_CHARGE_STAY_S and nxt.duration_s <= 3600.0
    assert 80.0 < slow.ground_truth["energy_pct_end"] < 97.0 and nxt.ground_truth["energy_pct_start"] > 4.0

    # The hour is the limit where it does: the wait is for what the plan needs, up to where a session ends
    assert _dc_charge_dwell_s(car, 0.2, 24.0) == 3600.0 == _dc_charge_dwell_s(car, 0.2, 24.0, until_frac=0.3)
    need_s = _dc_charge_dwell_s(car, 0.2, 24.0, until_frac=0.8)
    assert 3600.0 < need_s < _MAX_CHARGE_STAY_S == _dc_charge_dwell_s(car, 0.05, 24.0, until_frac=1.0)
    left, _ = _apply_charge_soak(vehicle=car, cur_ev_frac=0.2, cur_fuel_frac=0.0, soak_dur_s=need_s, plugged=True, charger_kw=24.0, target_soc=1.0)
    assert 0.80 <= left < 0.82
    assert _dc_charge_dwell_s(car, 0.2, 150.0, until_frac=1.0) == _dc_charge_dwell_s(car, 0.2, 150.0)  # 85% is still the end

    # A gap far ahead that nothing bridges spoiled every choice before it: the stop was the last charger in
    # reach whatever its power (62 kW for an hour, and then the 300 kW one a kilometre on)
    gt, names, _ = drive([_charger("Fast", 295.0), _charger("Slow", 300.0, power=62.0), _charger("Too far", 1000.0)], edges=20)
    assert gt["completed"] is False and names == ["Fast"]

    # No charger beside the route, one 20 km off it: a driver with no other choice goes there
    asked_radius.clear()
    gt, names, soaks = drive([_charger("Off the route", 230.0, off_km=20.0)], edges=8)
    assert gt["completed"] and names == ["Off the route"] and max(asked_radius) == 40.0
    assert gt["station_search"]["no_charger_in_reach"] is False
    # But not to one where the way there and back uses what the charge gives: a truck with a trailer drove
    # Salina - Abilene - Salina three times, 78 km each time, and was no further for it
    gt, names, soaks = drive([_charger("Near", 200.0), _charger("No gain", 210.0, off_km=30.0)], edges=10)
    assert gt["completed"] is False and names == ["Near"]

    # A stop of the user's where the car does not charge, 200 km before the next charger: the plan for the
    # part before it ended there on 20%, and the car ran out after it. Now it charges at the last charger
    # before the stop.
    road = [_charger("Before", 230.0), _charger("After", 450.0)]
    lookout = WaypointStop(point=_corridor_pt(50, "Lookout", 5.0), mode="park", dwell_min=60.0)
    gt, names, soaks = drive(road, edges=11, via=lookout)
    assert gt["completed"] and names == ["Before", "Lookout", "After"]
    assert soaks[1].ground_truth["energy_pct_start"] > 60.0 and soaks[2].ground_truth["energy_pct_start"] > 5.0
    # Where the car charges at that stop, nothing is added before it
    plug_in = lookout.model_copy(update={"mode": "charge", "charger_kw": 150.0})
    assert drive(road, edges=11, via=plug_in)[1][0] == "Lookout"

    # A short night beside a fast charger, with no Level 2 charger near and 320 km to the next charger. The
    # hotel's outlet gives a large battery 40% by the morning, so the driver fast-charges before leaving. (The
    # car used to leave on what the night gave, as the charger it slept at counted as used.)
    road = [_charger(f"DC {k}", float(k)) for k in (400, 720, 780, 840)]
    long_range = build_vehicle_spec("midsize_suv", "bev", ev_range_mi=400)
    gt, names, soaks = drive(road, edges=16, vehicle=long_range, start_hour=22, max_daily_drive_hours=3.2)
    night, top_up, after_gap = soaks[:3]
    assert gt["completed"] and names[:3] == ["DC 400", "DC 400", "DC 720"]
    assert (night.stop_type, night.charger_kw, top_up.stop_type, top_up.charger_kw) == ("hotel", 7.2, "charge", 250.0)
    assert night.ground_truth["energy_pct_end"] < 60.0 and top_up.ground_truth["energy_pct_end"] > 84.0
    assert after_gap.ground_truth["energy_pct_start"] > 5.0


def test_plugin_hybrid_keeps_its_own_electric_range_and_a_map_outage_is_routed_around(tmp_path: Path, monkeypatch) -> None:
    """A hybrid chosen after an EV got its 280 miles (a 96 kWh battery); a built-in scenario hung with the map servers down."""
    import pytest

    import drivecycle_gen.routing as routing_mod
    from drivecycle_gen.regions import GREAT_LAKES_CORRIDOR
    from drivecycle_gen.routing import MapDownloadError, _NoLongWaits
    from drivecycle_gen.web import _StudioState, _ev_range_mi

    assert _ev_range_mi({"ev_range_mi": 280}, "bev") == 280.0 and _ev_range_mi({"ev_range_mi": 40}, "phev") == 40.0
    assert _ev_range_mi({"ev_range_mi": ""}, "phev") is None and _ev_range_mi({}, "bev") is None
    assert _ev_range_mi({"ev_range_mi": 280}, "hybrid") is None and _ev_range_mi({"ev_range_mi": 280}, "ice") is None
    with pytest.raises(ValueError, match="a plug-in hybrid drives at most 150 miles on its battery"):
        _ev_range_mi({"ev_range_mi": 280}, "phev")

    # A server that says "busy" is left for the next one instead of being asked again every 55 s for ever
    import osmnx as ox

    with pytest.raises(MapDownloadError):
        _NoLongWaits.sleep(55)
    _NoLongWaits.sleep(0.0)
    asked: list[str] = []

    def busy(o):
        asked.append(o.settings.overpass_url)
        assert isinstance(o._overpass.time, _NoLongWaits)
        o._overpass.time.sleep(55)

    prov = OSMnxRouteProvider(cache_dir=tmp_path / "graphs")
    with pytest.raises(MapDownloadError, match="none of the 4 OpenStreetMap servers gave it"):
        prov._run_with_overpass_mirrors(busy)
    assert asked == list(prov.OVERPASS_MIRRORS) and ox._overpass.time is routing_mod.time

    # The run then goes on with the online routing service, and says so
    state = _StudioState(cache_dir=str(tmp_path / "cache"))

    class NoMap:
        provider_name = "osmnx"

        def ensure_graph(self, region):
            raise MapDownloadError("The street map of this area could not be downloaded.")

    class HasMap(NoMap):
        def ensure_graph(self, region):
            return None

    with pytest.warns(UserWarning, match="Routing online instead"):
        online, label, fell_back = state.road_map_or_online(NoMap(), GREAT_LAKES_CORRIDOR, "OSMnx · Great Lakes")
    assert online.provider_name == "osrm" and fell_back and "street map unavailable" in label
    kept = HasMap()
    assert state.road_map_or_online(kept, GREAT_LAKES_CORRIDOR, "OSMnx · Great Lakes") == (kept, "OSMnx · Great Lakes", False)
    assert state.road_map_or_online(online, GREAT_LAKES_CORRIDOR, "OSRM") == (online, "OSRM", False)

    # A night beside a fast charger and a charge there in the morning are two stops at one spot. The online
    # router then says the same as the street-map one ("nothing to drive") instead of failing the whole trip.
    from drivecycle_gen.routing import OSRMRouteProvider

    here, there = _corridor_pt(0, "Inn"), _corridor_pt(1, "Next town")
    again = here.model_copy(update={"id": "Inn_dc"})
    nothing = {"routes": [{"legs": [{"steps": []}]}]}
    with pytest.raises(ValueError, match="snapped to the same node"):
        online._build_route_from_osrm([here, again], GREAT_LAKES_CORRIDOR, nothing)
    with pytest.raises(RuntimeError, match="zero traversable segments"):
        OSRMRouteProvider(cache_dir=tmp_path / "osrm")._build_route_from_osrm([here, there], GREAT_LAKES_CORRIDOR, nothing)


def test_fast_charging_is_limited_by_the_car_as_well_as_the_charger() -> None:
    """A small EV at a 350 kW charger used to fill up at 273 kW."""
    from drivecycle_gen.scheduler import _apply_charge_soak, _dc_charge_dwell_s
    from drivecycle_gen.vehicle import build_vehicle_spec

    small = build_vehicle_spec("compact_car", "bev", ev_range_mi=100)
    assert small.dc_charge_limit_kw == max(50.0, 2.0 * small.usable_ev_kwh) < 150.0
    assert _dc_charge_dwell_s(small, 0.1, 350.0) == _dc_charge_dwell_s(small, 0.1, 150.0)
    soak = dict(vehicle=small, cur_ev_frac=0.1, cur_fuel_frac=0.0, soak_dur_s=600.0, plugged=True, target_soc=0.85)
    assert _apply_charge_soak(charger_kw=350.0, **soak) == _apply_charge_soak(charger_kw=150.0, **soak)
    assert small.model_copy(update={"max_dc_charge_kw": 120.0}).dc_charge_limit_kw == 120.0
    assert build_vehicle_spec("light_duty_truck", "bev").dc_charge_limit_kw == 250.0


def test_fast_charging_follows_the_battery_level_and_temperature() -> None:
    """Power used to be flat at 78% of the car's limit from empty to 85%, in any weather."""
    import pytest

    from drivecycle_gen.charging import DC_EFFICIENCY, charge_seconds, dc_level_share, dc_session, dc_temperature_share
    from drivecycle_gen.scheduler import _apply_charge_soak, _dc_charge_dwell_s
    from drivecycle_gen.vehicle import build_vehicle_spec

    car = build_vehicle_spec("midsize_suv", "bev", ev_range_mi=280)
    minutes = lambda a, b, kw=1000.0, pack=None, amb=None: charge_seconds(car, a, kw, b, pack, amb) / 60.0  # noqa: E731

    # The curve: full power while fairly empty, less than half at 80%, a trickle at the end
    shares = [dc_level_share(x) for x in (0.2, 0.5, 0.8, 0.9, 1.0)]
    assert shares == sorted(shares, reverse=True) and shares[0] > 0.95 and shares[2] < 0.5 and shares[4] < 0.05
    # Five measured EVs took 16 to 54 minutes from 10 to 80%, three of them 33 to 36; the last 20% takes longer still
    assert 25.0 < minutes(0.1, 0.8) < 36.0
    assert minutes(0.8, 1.0) > minutes(0.1, 0.8)

    # A cold battery is slow to begin with and warms as it charges; a hot one is no faster than a warm one
    assert dc_temperature_share(-10.0) < 0.2 and dc_temperature_share(20.0) == dc_temperature_share(40.0) == 1.0
    assert minutes(0.1, 0.3, pack=-7.0, amb=-7.0) > 2.0 * minutes(0.1, 0.3)
    assert 1.15 < minutes(0.1, 0.8, pack=-7.0, amb=-7.0) / minutes(0.1, 0.8) < 1.8
    cold = dc_session(car, 0.1, 350.0, 0.85, -7.0, -7.0)
    assert max(cold.power_kw) > 3.0 * cold.power_kw[0]

    # A 50 kW charger is the limit until the car's own curve falls below it: some 45 kW, steady
    slow = dc_session(car, 0.1, 50.0, 0.85)
    assert slow.power_kw[0] == slow.power_at(slow.seconds_to(0.7)) == pytest.approx(45.0)

    # What a stop delivers is what its length was worked out from, and its curve adds up to that energy
    for pack, kw in ((25.0, 150.0), (-5.0, 350.0)):
        stay_s = _dc_charge_dwell_s(car, 0.2, kw, None, pack, 0.0)
        left, stats = _apply_charge_soak(car, 0.2, 0.0, stay_s, True, kw, 0.85, pack, 0.0)
        assert left == pytest.approx(0.85) and stats["charge_active_s"] == pytest.approx(stay_s - 180.0, abs=0.1)
        curve = stats["charge_profile"]
        assert (curve["battery_pct"][0], curve["battery_pct"][-1]) == (20.0, 85.0)
        drawn_kwh = float(np.trapezoid(curve["power_kw"], curve["time_s"])) / 3600.0
        assert drawn_kwh * DC_EFFICIENCY == pytest.approx(stats["energy_added_kwh"], rel=0.01)
        assert stats["charge_avg_kw"] < stats["charge_peak_kw"] <= car.dc_charge_limit_kw
    # An AC charge is as it was: steady, with no curve
    _, stats = _apply_charge_soak(car, 0.2, 0.0, 3600.0, True, 7.2)
    assert stats["energy_added_kwh"] == pytest.approx(7.2 * 0.9, abs=0.01) and "charge_profile" not in stats


def test_charging_curve_reaches_the_plan_the_results_and_the_export(tmp_path: Path, monkeypatch) -> None:
    """A morning charge with a frozen battery takes longer than one on the road, and every output shows the curve."""
    import pytest

    import drivecycle_gen.scheduler as scheduler_mod
    from drivecycle_gen.charging import DC_EFFICIENCY
    from drivecycle_gen.corridor import CorridorStations, place_on_route
    from drivecycle_gen.export import stitch_continuous_cycle
    from drivecycle_gen.regions import US_CROSS_COUNTRY
    from drivecycle_gen.vehicle import build_vehicle_spec
    from drivecycle_gen.web import serialize_schedule_for_ui

    chargers = [_charger(f"C{km}", float(km)) for km in range(60, 1100, 60)]

    class Known(CorridorStations):
        def along(self, lat, lon, cum_m, kind, lo_m=0.0, hi_m=float("inf"), radius_km=None):
            found = place_on_route(chargers if kind == "ev_dc_fast" else [], lat, lon, cum_m, radius_km or 8.0)
            return [f for f in found if lo_m <= f.pos_m <= hi_m], True

    monkeypatch.setattr(scheduler_mod, "CorridorStations", Known)
    monkeypatch.setattr(scheduler_mod.StationFinder, "find_nearest", lambda self, *a, **k: None)
    sched = generate_road_trip(
        waypoints=[_corridor_pt(0, "A"), _corridor_pt(20, "B")], region=US_CROSS_COUNTRY,
        route_provider=_straight_corridor_provider(tmp_path, 20), start_time=datetime(2026, 1, 15, 11), weather="climatology",
        vehicle=build_vehicle_spec("midsize_suv", "bev", ev_range_mi=280), max_daily_drive_hours=5.0, hotel_charge=False,
        dt_s=1.0, seed=0, cache_dir=str(tmp_path / "cache"),
    )
    assert sched.manifest.ground_truth["completed"]
    _, soaks = _road_trip_events(sched)
    fast = [s for s in soaks if s.plugged_in and s.charger_kw > 22.0]
    assert len(fast) >= 3 and all(s.ground_truth["energy_pct_end"] <= 85.0 for s in fast)

    # The night outdoors freezes the battery; on the road it had warmed up by the time of the stop
    coldest = min(fast, key=lambda s: s.ground_truth["pack_temp_start_c"])
    warm = max(fast, key=lambda s: s.ground_truth["pack_temp_start_c"])
    assert coldest.ground_truth["pack_temp_start_c"] < 12.0 < 18.0 < warm.ground_truth["pack_temp_start_c"]
    rate = lambda s: s.ground_truth["energy_added_kwh"] / s.ground_truth["charge_active_s"]  # noqa: E731
    assert rate(coldest) < 0.95 * rate(warm)

    # The app's stop cards have the average power, and its chart the falling power and the matching battery level
    ui = serialize_schedule_for_ui(sched, title="Winter trip")
    assert [st["charge_avg_kw"] for st in ui["stops"] if st["plugged_in"]] == [s.ground_truth["charge_avg_kw"] for s in fast]
    prof = ui["prof"]
    assert len({len(prof[k]) for k in ("time_s", "charger_kw", "energy_pct", "plugged_in", "battery_temp_c")}) == 1
    assert np.all(np.diff(prof["time_s"]) >= 0.0)
    kw = np.asarray(prof["charger_kw"])
    assert np.max(kw) == pytest.approx(max(s.ground_truth["charge_peak_kw"] for s in fast), abs=0.1)
    claimed_kwh = sum(s.ground_truth["energy_added_kwh"] for s in fast)
    assert float(np.trapezoid(kw, prof["time_s"])) / 3600.0 * DC_EFFICIENCY == pytest.approx(claimed_kwh, rel=0.01)

    # So does the exported cycle
    stitched = stitch_continuous_cycle(sched, soak_dt_s=60.0)
    exported_kwh = float(np.trapezoid(stitched.charger_kw, stitched.time_s)) / 3600.0 * DC_EFFICIENCY
    assert exported_kwh == pytest.approx(claimed_kwh, rel=0.01)


def test_a_ferry_carries_the_car_and_a_replan_uses_the_road_as_it_is(tmp_path: Path, monkeypatch) -> None:
    """A crossing uses no energy and is no driving; a plan made again mid-trip takes the leg's own road condition."""
    import pytest

    import drivecycle_gen.scheduler as sched_mod
    import drivecycle_gen.web as web_mod
    from drivecycle_gen import OSRMRouteProvider, US_CROSS_COUNTRY
    from drivecycle_gen.export import export_cycle_csv_bytes
    from drivecycle_gen.vehicle import build_vehicle_spec

    def pt(pid: str, lat: float, lon: float) -> GeoPoint:
        return GeoPoint(id=pid, name=pid, lat=lat, lon=lon)

    # 30 km of road, 6 km of ferry at 5 m/s, 30 km of road
    p0, p1, p2, p3 = (42.60, -83.20), (42.33, -83.20), (42.276, -83.20), (42.006, -83.20)
    boat = _osrm_step("continue", _osrm_line(*p1, *p2), 6000, 1200, 180, 180, classes=("ferry",), ref="", name="Lake Ferry")
    boat["mode"] = "ferry"
    legs = [{"steps": [
        _osrm_step("depart", _osrm_line(*p0, *p1), 30_000, 1000, 0, 180),
        boat,
        _osrm_step("continue", _osrm_line(*p2, *p3), 30_000, 1000, 180, 180),
        _osrm_arrive(*p3, 180),
    ]}]
    route = OSRMRouteProvider(cache_dir=tmp_path / "osrm")._build_route_from_osrm(
        [pt("a", *p0), pt("z", *p3)], US_CROSS_COUNTRY, {"routes": [{"legs": legs}]}, rng=np.random.default_rng(1)
    )
    start = datetime(2026, 7, 11, 10, 0)
    for vtype in ("ice", "bev", "hybrid"):
        cyc = synthesize_drive_cycle(
            route=route, trip_id="boat", dt_out_s=1.0, rng=np.random.default_rng(1), start_time=start,
            vehicle=build_vehicle_spec("midsize_suv", vtype),
        )
        aboard = cyc.on_ferry >= 0.5
        km, minutes = cyc.ferry_km_and_min()
        assert abs(km - 6.0) < 0.3 and 17.0 < minutes < 24.0, vtype
        # parked on deck and switched off: no power at the wheels, none for heating or cooling, nothing used
        assert float(np.max(np.abs(cyc.wheel_power_kw[aboard]))) == 0.0 and float(np.max(cyc.aux_power_kw[aboard])) == 0.0
        assert float(np.ptp(cyc.energy_pct[aboard])) < 1e-6, vtype
        assert float(np.ptp(cyc.energy_pct[~aboard])) > 1.0
        # consumption is per mile driven: the crossing is not in it
        road_mi = (cyc.distance_m / 1000.0 - km) * 0.621371
        if vtype == "bev":
            assert abs(cyc.metadata["wh_per_mi"] - cyc.metadata["trip_ev_kwh"] * 1000.0 / road_mi) < 3.0
        else:
            assert abs(cyc.metadata["mpg"] - road_mi / cyc.metadata["trip_fuel_gal"]) < 0.4
    assert np.array_equal(cyc.resample(0.5).on_ferry[::2] >= 0.5, aboard[: len(cyc.resample(0.5).on_ferry[::2])])
    header = export_cycle_csv_bytes(cyc).split(b"\n", 1)[0]
    assert header.endswith(b",on_ferry")
    dry_land = OSRMRouteProvider(cache_dir=tmp_path / "osrm")._build_route_from_osrm(
        [pt("a", *p0), pt("m", *p1)], US_CROSS_COUNTRY,
        {"routes": [{"legs": [{"steps": [_osrm_step("depart", _osrm_line(*p0, *p1), 30_000, 1000, 0, 180), _osrm_arrive(*p1, 180)]}]}]},
        rng=np.random.default_rng(1),
    )
    no_boat = synthesize_drive_cycle(route=dry_land, trip_id="road", dt_out_s=1.0, rng=np.random.default_rng(1), start_time=start)
    assert no_boat.on_ferry is None and no_boat.ferry_km_and_min() == (0.0, 0.0)
    assert not export_cycle_csv_bytes(no_boat).split(b"\n", 1)[0].endswith(b"on_ferry")

    # A trip that goes nowhere is refused in words a user can act on
    here = pt("x", 39.73924, -104.98486)
    with pytest.raises(ValueError, match="same place"):
        web_mod._require_somewhere_to_go([here, pt("y", 39.73925, -104.98487)])
    web_mod._require_somewhere_to_go([here, pt("far", 39.80, -104.98)])
    web_mod._require_somewhere_to_go([here, pt("out", 39.80, -104.98), here])  # out and back is a trip
    assert web_mod._in_plain_words(ValueError("All waypoints between 'a' and 'b' snapped to the same node.")) == web_mod.SAME_PLACE_MESSAGE
    assert web_mod._in_plain_words(RuntimeError("OSRM routing failed")) == "OSRM routing failed"

    # The leg that runs low is planned again for the road condition it really had. With "auto" and no weather
    # history the condition is a draw: a second draw of ice for a dry, fast road found no stop to be needed.
    real_cycle, real_plan = sched_mod._synthesize_checked_cycle, sched_mod._plan_vehicle_road_trip_stops
    legs_driven: list[str] = []
    plans: list[tuple[object, float]] = []

    def low_on_snow(label, **kw):
        cyc = real_cycle(label, **kw)
        if label == "road-trip leg":
            legs_driven.append(kw["trip_id"])
            if len(legs_driven) == 1:
                cyc.metadata["end_ev_frac"] = 0.01
                cyc.metadata["weather_condition"] = "snow"
        return cyc

    def watch_plan(**kw):
        plans.append((kw["weather_condition"], kw.get("min_route_mi", 45.0)))
        return real_plan(**kw)

    monkeypatch.setattr(sched_mod, "_synthesize_checked_cycle", low_on_snow)
    monkeypatch.setattr(sched_mod, "_plan_vehicle_road_trip_stops", watch_plan)
    generate_road_trip(
        [_corridor_pt(0, "A"), _corridor_pt(4, "Z")], GREAT_LAKES_CORRIDOR, _straight_corridor_provider(tmp_path, 4),
        start_time=datetime(2026, 1, 13, 8, 0), vehicle=build_vehicle_spec("midsize_suv", "bev"), weather_condition="auto",
        use_overpass=False, dt_s=1.0, seed=3, cache_dir=str(tmp_path / "cache"),
    )
    assert plans[0] == ("auto", 45.0)
    assert ("snow", 15.0) in plans


def test_place_search_puts_the_town_before_the_county_named_after_it(tmp_path: Path, monkeypatch) -> None:
    """ "Monterey, CA" is the town, not the middle of Monterey County 62 km away; labels say which is which."""
    import requests

    import drivecycle_gen.geocoding as geo

    def row(name: str, kind: str, lat: float, lon: float, **addr: str) -> dict:
        return {"lat": str(lat), "lon": str(lon), "name": name, "addresstype": kind, "display_name": name, "address": addr}

    usa = {"country": "United States"}
    answers = {
        "Monterey, CA": [
            row("Monterey County", "county", 36.22311, -121.38774, county="Monterey County", state="California", **usa),
            row("Monterey", "city", 36.60026, -121.89464, city="Monterey", county="Monterey County", state="California", **usa),
            row("Monterey", "city", 36.5814, -121.84455, city="Monterey", county="Monterey County", state="California", **usa),
        ],
        "Mendoza, Argentina": [
            row("Mendoza", "state", -34.59703, -68.73048, state="Mendoza", country="Argentina"),
            row("Mendoza", "city", -32.88942, -68.84462, city="Mendoza", state="Mendoza", country="Argentina"),
        ],
        "London": [
            row("Greater London", "city", 51.50745, -0.12777, city="Greater London", state="England", country="United Kingdom"),
            row("City of London", "city", 51.51562, -0.092, city="City of London", state="England", country="United Kingdom"),
            row("London", "city", 42.98367, -81.24961, city="London", state="Ontario", country="Canada"),
        ],
        "Niagara Falls, NY": [
            row("Niagara Falls", "waterway", 43.08484, -79.07018, city="City of Niagara Falls", county="Niagara County", state="New York", **usa),
        ],
        "New York": [
            row("New York", "city", 40.71273, -74.00602, city="New York", state="New York", **usa),
            row("New York", "state", 43.15617, -75.84499, state="New York", **usa),
        ],
        "Springfield County": [row("Springfield County", "county", 40.0, -90.0, county="Springfield County", state="Illinois", **usa)],
    }
    asked: list[dict] = []

    class _Resp:
        ok = True

        def __init__(self, data):
            self._data = data

        def json(self):
            return self._data

    def fake_get(url, params=None, headers=None, timeout=None):
        if "photon" in url:
            raise requests.ConnectionError("down")
        asked.append(dict(params or {}))
        return _Resp(answers[params["q"]])

    monkeypatch.setattr(geo.requests, "get", fake_get)

    def find(q: str) -> list[dict]:
        return geo.geocode_search(q, cache_dir=tmp_path / "geo")

    monterey = find("Monterey, CA")
    assert [r["label"] for r in monterey] == ["Monterey, California", "Monterey County, California"]  # and the town once
    assert (monterey[0]["lat"], monterey[0]["lon"]) == (36.60026, -121.89464)
    mendoza = find("Mendoza, Argentina")
    assert [r["label"] for r in mendoza] == ["Mendoza, Argentina", "Mendoza (state), Argentina"]
    assert mendoza[0]["lat"] == -32.88942
    # an area that no town in the list is named after keeps its place, and nothing is reordered among towns
    london = find("London")
    assert [r["label"] for r in london] == [
        "Greater London, England, United Kingdom", "City of London, England, United Kingdom", "London, Ontario, Canada",
    ]
    assert [r["short_name"] for r in london] == ["Greater London, England", "City of London, England", "London, Ontario"]
    assert find("Springfield County")[0]["label"] == "Springfield County, Illinois"
    assert [r["label"] for r in find("New York")][:2] == ["New York", "New York (state)"]
    # a part that only repeats the name is dropped: this was "Niagara Falls, City of Niagara Falls"
    assert find("Niagara Falls, NY")[0]["label"] == "Niagara Falls, New York"
    assert all(a.get("accept-language") == "en" for a in asked)  # "Seoul", not its name in Korean

    # The first search service: the county is not the town's name ("Duluth, Saint Louis"), and its county
    # result of the same name goes behind the town
    def feature(name: str, kind: str, lat: float, lon: float, **props: str) -> dict:
        return {"geometry": {"coordinates": [lon, lat]}, "properties": {"name": name, "type": kind, **props}}

    duluth = geo._format_photon_feature(feature("Duluth", "city", 46.78, -92.1, county="Saint Louis", state="Minnesota", **usa))
    assert (duluth["label"], duluth["short_name"]) == ("Duluth, Minnesota", "Duluth, Minnesota")
    cafe = geo._format_photon_feature(feature("Zeitgeist", "house", 46.79, -92.1, street="Superior St", housenumber="222", city="Duluth", state="Minnesota", **usa))
    assert (cafe["label"], cafe["short_name"]) == ("Zeitgeist, 222 Superior St, Duluth, Minnesota", "Zeitgeist, Duluth")
    midland = geo._towns_before_their_regions([
        geo._format_photon_feature(feature("Midland", "county", 31.83688, -102.01038, state="Texas", **usa)),
        geo._format_photon_feature(feature("Midland", "city", 31.99737, -102.07795, state="Texas", **usa)),
        geo._format_photon_feature(feature("Midland", "city", 43.6156, -84.2472, state="Michigan", **usa)),
    ])
    assert [r["label"] for r in midland] == ["Midland, Texas", "Midland (county), Texas", "Midland, Michigan"]
    assert midland[0]["lat"] == 31.99737


def test_city_streets_have_their_traffic_lights_and_fill_up_at_busy_hours(tmp_path: Path) -> None:
    """An online route names a street once however many cross streets it passes: it had one light at most."""
    from drivecycle_gen import OSRMRouteProvider, US_CROSS_COUNTRY
    from drivecycle_gen.routing import _crossroads_light_share
    from drivecycle_gen.traffic import compute_route_congestion

    def pt(pid: str, lat: float, lon: float) -> GeoPoint:
        return GeoPoint(id=pid, name=pid, lat=lat, lon=lon)

    def street(km: float, every_m: float, speed_mps: float, classes=(), ref="", name="Grid St", lat0: float = 40.75):
        """A straight street running south with a crossroads every `every_m` metres."""
        n = int(round(km * 1000.0 / 50.0))
        lat1 = lat0 - km / 111.2
        line = _osrm_line(lat0, -73.99, lat1, -73.99, n=n)
        step = _osrm_step("depart", line, km * 1000.0, km * 1000.0 / speed_mps, 0, 180, classes=classes, ref=ref, name=name)
        k_step = int(round(every_m / 50.0))
        step["intersections"] = [{"classes": list(classes), "bearings": [180], "location": line[0]}] + [
            {"classes": list(classes), "bearings": [0, 90, 180, 270], "location": line[k]} for k in range(k_step, n, k_step)
        ]
        return step, (lat1, -73.99)

    def build(step, end):
        prov = OSRMRouteProvider(cache_dir=tmp_path / "osrm")
        payload = {"routes": [{"legs": [{"steps": [step, _osrm_arrive(*end, 180)]}]}]}
        return prov._build_route_from_osrm([pt("a", 40.75, -73.99), pt("z", *end)], US_CROSS_COUNTRY, payload, rng=np.random.default_rng(1))

    # A city-centre street: 3 km at 8 m/s with a crossroads every 100 m
    centre = build(*street(3.0, 100.0, 8.0))
    lights = [s for s in centre.segments if s.has_signal]
    assert len(lights) >= 10  # one at most before
    assert min(s.length_m for s in centre.segments[:-1]) >= 100.0  # no two lights closer than a block or so
    assert all(s.crossroads_per_km > 8.0 for s in centre.segments[2:-2])
    again = build(*street(3.0, 100.0, 8.0))
    assert [s.length_m for s in again.segments] == [s.length_m for s in centre.segments]  # the same lights on every trip
    assert abs(sum(s.length_m for s in centre.segments) - 3000.0) < 60.0

    # A suburban arterial: a crossroads every 400 m, about half of them with a light
    suburb = build(*street(8.0, 400.0, 13.0, name="Mile Rd"))
    n_cross = 19
    assert 5 <= sum(s.has_signal for s in suburb.segments) <= 14 < n_cross
    assert all(s.crossroads_per_km < 4.0 for s in suburb.segments)
    # A freeway has none, whatever crosses over it
    freeway = build(*street(8.0, 400.0, 30.0, classes=("motorway",), ref="I 95", name="I 95"))
    assert not any(s.has_signal for s in freeway.segments) and all(s.crossroads_per_km == 0.0 for s in freeway.segments)
    assert _crossroads_light_share("residential", 3.0) < 0.1 < 0.8 < _crossroads_light_share("residential", 9.0)
    assert 0.4 < _crossroads_light_share("secondary", 2.5) < 0.6 and _crossroads_light_share("motorway", 9.0) == 0.0
    # a slow street the route follows for a long way is a main street of a slow city, not a residential one:
    # 42nd Street in Manhattan (1.8 km, an avenue every 220 m) had no light at all
    assert _crossroads_light_share("residential", 4.7, street_m=300.0) < 0.35 < 0.6 < _crossroads_light_share("residential", 4.7, street_m=1760.0)
    crosstown = build(*street(1.8, 200.0, 7.7, name="Cross St"))
    assert sum(s.has_signal for s in crosstown.segments) >= 3 and all(2.5 < s.crossroads_per_km < 6.5 for s in crosstown.segments)

    # The centre fills up in the rush and at midday, not at night; the suburb's roads are as they were
    n = 400
    s_grid = np.linspace(0.0, 3000.0, n)
    lat_grid, lon_grid = np.linspace(40.75, 40.723, n), np.full(n, -73.99)

    def congestion(hour: int, per_km: float | None) -> float:
        return float(np.mean(compute_route_congestion(
            s_grid=s_grid, lat_grid=lat_grid, lon_grid=lon_grid, hw_grid=["residential"] * n,
            dt=datetime(2026, 5, 12, hour, 30), bottlenecks=[], rng=np.random.default_rng(4),
            core_grid=None if per_km is None else np.full(n, per_km),
        )))

    assert congestion(17, 10.0) > congestion(17, None) + 0.4
    assert congestion(12, 10.0) > congestion(12, None) + 0.25
    assert abs(congestion(3, 10.0) - congestion(3, None)) < 0.02
    assert abs(congestion(17, 3.0) - congestion(17, None)) < 1e-9
    assert congestion(17, 10.0) > congestion(17, 4.7) > congestion(17, None) + 0.15  # a cross street fills up too, if less

    def drive(route, hour: int):
        return synthesize_drive_cycle(
            route=route, trip_id="city", dt_out_s=1.0, rng=np.random.default_rng(2), start_time=datetime(2026, 5, 12, hour, 30)
        ).summary_metrics()

    rush, night = drive(centre, 17), drive(centre, 3)
    assert rush["stop_count"] >= 4 and rush["mean_speed_kph"] < 0.85 * night["mean_speed_kph"]
    assert rush["mean_speed_kph"] < 25.0  # 40 km/h before, at any hour


def test_the_user_can_set_how_fast_the_driver_cruises_and_passes(tmp_path: Path, monkeypatch) -> None:
    """An aggressive driver reached 92 mph in a 65 zone: 13 over, plus 12.5 more while passing. Both can be set."""
    import pytest

    import drivecycle_gen.scheduler as sched_mod
    import drivecycle_gen.web as web_mod
    from drivecycle_gen import OSRMRouteProvider, US_CROSS_COUNTRY
    from drivecycle_gen.cli import _build_parser, _validate_common_args
    from drivecycle_gen.kinematics import MPH_TO_MPS, get_driving_style, sample_driver_style, with_speed_settings
    from drivecycle_gen.vehicle import build_vehicle_spec

    mph = lambda mps: mps / MPH_TO_MPS  # noqa: E731
    aggressive, moderate, calm = (get_driving_style(n) for n in ("aggressive", "moderate", "calm"))

    # Nothing set: the style as it is (the same object, so results without the settings cannot change)
    assert with_speed_settings(aggressive) is aggressive and with_speed_settings(aggressive, None, None, as_cap=True) is aggressive
    # The freeway margin is the number given; arterials and local streets keep their proportion to it
    eased = with_speed_settings(aggressive, 5.0, 0.0)
    assert abs(mph(eased.freeway_offset_mps) - 5.0) < 0.01
    assert abs(mph(eased.arterial_offset_mps) - 5.0 * 11.5 / 13.0) < 0.01 and abs(mph(eased.local_offset_mps) - 5.0 * 7.5 / 13.0) < 0.01
    assert eased.passing_burst_delta_mps == 0.0 and eased.passing_burst_prob_per_km == 0.0  # 0 = never speeds up to pass
    assert (eased.name, eased.tier, eased.max_accel_mps2) == (aggressive.name, aggressive.tier, aggressive.max_accel_mps2)
    under = with_speed_settings(moderate, -5.0)
    assert mph(under.freeway_offset_mps) == pytest.approx(-5.0, abs=0.01) and under.local_offset_mps < 0.0
    assert under.passing_burst_delta_mps == moderate.passing_burst_delta_mps  # the one left blank is the style's
    # a drawn driver with no margin of their own gets the moderate driver's proportions
    still = moderate.model_copy(update={"freeway_offset_mps": 0.0, "arterial_offset_mps": 0.0, "local_offset_mps": -0.2})
    assert mph(with_speed_settings(still, 7.5).arterial_offset_mps) == pytest.approx(6.5, abs=0.01)
    # As a cap, a slower driver is left alone and a faster one is brought down to it
    assert with_speed_settings(calm, 9.0, 6.0, as_cap=True) is calm
    capped = with_speed_settings(aggressive, 9.0, 6.0, as_cap=True)
    assert mph(capped.freeway_offset_mps) == pytest.approx(9.0, abs=0.01) and mph(capped.passing_burst_delta_mps) == pytest.approx(6.0, abs=0.01)
    half = with_speed_settings(moderate, 9.0, 6.0, as_cap=True)  # 7.5 over is under the cap, an 8 mph pass is not
    assert half.freeway_offset_mps == moderate.freeway_offset_mps and mph(half.passing_burst_delta_mps) == pytest.approx(6.0, abs=0.01)
    for bad in ({"cruise_over_mph": 26.0}, {"cruise_over_mph": -11.0}, {"cruise_over_mph": float("nan")}, {"passing_boost_mph": -1.0}, {"passing_boost_mph": 21.0}):
        with pytest.raises(ValueError, match="_mph must be between"):
            with_speed_settings(moderate, **bad)

    # On the road: 100 km of open freeway at night, with a limit of 65 mph
    a, z = (42.60, -83.20), (41.70, -83.20)
    payload = {"routes": [{"legs": [{"steps": [_osrm_step("depart", _osrm_line(*a, *z, n=400), 100_000, 4302, 0, 180), _osrm_arrive(*z, 180)]}]}]}
    route = OSRMRouteProvider(cache_dir=tmp_path / "osrm")._build_route_from_osrm(
        [GeoPoint(id="a", name="a", lat=a[0], lon=a[1]), GeoPoint(id="z", name="z", lat=z[0], lon=z[1])],
        US_CROSS_COUNTRY, payload, rng=np.random.default_rng(1),
    )
    limit_mph = mph(route.segments[0].speed_limit_mps)
    assert round(limit_mph) == 65

    def drive(style) -> tuple[float, float]:
        cyc = synthesize_drive_cycle(
            route=route, trip_id="fwy", dt_out_s=1.0, rng=np.random.default_rng(5), start_time=datetime(2026, 7, 11, 3, 0),
            style=style, traffic="free_flow",
        )
        v = mph(cyc.vel_mps)
        return float(np.median(v[v > 20.0])), float(v.max())

    as_is, set_down = drive(aggressive), drive(eased)
    assert as_is[0] == pytest.approx(limit_mph + 13.0, abs=1.5) and as_is[1] > limit_mph + 16.0
    assert set_down[0] == pytest.approx(limit_mph + 5.0, abs=1.5) and set_down[1] < as_is[1] - 6.0
    assert drive(with_speed_settings(moderate, 0.0, 0.0))[0] == pytest.approx(limit_mph, abs=1.5)

    # A road trip drives, and forecasts its stops, with the speeds set; they are in its record
    styles_driven: list[float] = []
    real_cycle = sched_mod._synthesize_checked_cycle

    def watch_cycle(label, **kw):
        styles_driven.append(round(mph(kw["style"].freeway_offset_mps), 2))
        return real_cycle(label, **kw)

    monkeypatch.setattr(sched_mod, "_synthesize_checked_cycle", watch_cycle)
    trip = generate_road_trip(
        [_corridor_pt(0, "A"), _corridor_pt(3, "Z")], GREAT_LAKES_CORRIDOR, _straight_corridor_provider(tmp_path, 3),
        start_time=datetime(2026, 7, 11, 8, 0), style="aggressive", cruise_over_mph=4.0, passing_boost_mph=0.0,
        vehicle=build_vehicle_spec("midsize_suv", "ice"), use_overpass=False, dt_s=1.0, seed=3, cache_dir=str(tmp_path / "cache"),
    )
    assert styles_driven and set(styles_driven) == {4.0}
    truth = trip.manifest.ground_truth
    assert (truth["cruise_over_mph"], truth["passing_boost_mph"], truth["driving_style"]) == (4.0, 0.0, "aggressive")

    # A fleet: the same drivers are drawn, and none drives faster than the cap on any day (shift days included)
    styles_driven.clear()
    provider = OSMnxRouteProvider(graph=_build_synthetic_detroit_graph())
    fleet_kw = dict(n_drivers=6, days=2, vehicle=build_vehicle_spec("midsize_suv", "bev"), weather="detroit_winter", weather_condition="dry", dt_s=1.0, seed=83, workers=1)
    free = generate_fleet(METRO_DETROIT_NORTH, provider, **fleet_kw)
    assert max(styles_driven) > 9.0  # an aggressive driver is among the six
    styles_driven.clear()
    capped_fleet = generate_fleet(METRO_DETROIT_NORTH, provider, max_cruise_over_mph=6.0, max_passing_boost_mph=4.0, **fleet_kw)
    assert styles_driven and max(styles_driven) <= 6.0 and min(styles_driven) < 6.0  # slower drivers keep their own
    assert capped_fleet.fleet_manifest["tier_counts"] == free.fleet_manifest["tier_counts"]
    assert [d["aggressiveness_z"] for d in capped_fleet.fleet_manifest["drivers"]] == [d["aggressiveness_z"] for d in free.fleet_manifest["drivers"]]
    assert (capped_fleet.fleet_manifest["max_cruise_over_mph"], capped_fleet.fleet_manifest["max_passing_boost_mph"]) == (6.0, 4.0)
    assert free.fleet_manifest["max_cruise_over_mph"] is None
    with pytest.raises(ValueError, match="cruise_over_mph must be between"):
        generate_fleet(METRO_DETROIT_NORTH, provider, max_cruise_over_mph=40.0, **fleet_kw)

    # The app: blank or absent is "the style's", 0 is a setting, and the command line shown says the same
    assert web_mod._speed_settings({}) == (None, None) and web_mod._speed_settings({"cruise_over_mph": "", "passing_boost_mph": None}) == (None, None)
    assert web_mod._speed_settings({"cruise_over_mph": 5, "passing_boost_mph": 0}) == (5.0, 0.0)
    with pytest.raises(ValueError, match="cruise_over_mph must be"):
        web_mod._speed_settings({"cruise_over_mph": 60})
    with pytest.raises(ValueError, match="passing_boost_mph must be"):
        web_mod._speed_settings({"passing_boost_mph": -2})
    tail = dict(load_factor=1.0, trailer_lbs=None, trailer_type="auto", cadence="every_day")
    assert "--cruise-over-mph" not in web_mod._cli_tail({}, **tail)
    assert " --cruise-over-mph 5 --passing-boost-mph 0" in web_mod._cli_tail({"cruise_over_mph": 5, "passing_boost_mph": 0}, **tail)

    # The command line takes the same two settings on a trip, a road trip and a fleet
    parser = _build_parser()
    for cmd in (["trip", "--from", "a", "--to", "b"], ["road-trip", "--from", "a", "--to", "b"], ["fleet"]):
        args = parser.parse_args([*cmd, "--cruise-over-mph", "5", "--passing-boost-mph", "0"])
        assert (args.cruise_over_mph, args.passing_boost_mph) == (5.0, 0.0)
        _validate_common_args(args)
        assert parser.parse_args(cmd).cruise_over_mph is None
    with pytest.raises(ValueError, match="--cruise-over-mph must be"):
        _validate_common_args(parser.parse_args(["trip", "--from", "a", "--to", "b", "--cruise-over-mph", "40"]))


def _straight_expressway(lat: float, lon: float, km: int = 40, limit_mph: float = 65.0, eastbound: bool = True, highway_type: str = "motorway"):
    """A level expressway along a parallel, `km` long and centred on (lat, lon)."""
    step = 1.0 / (111.2 * math.cos(math.radians(lat)))
    lons = [lon + (k - km / 2) * step for k in range(km + 1)]
    lons = lons if eastbound else lons[::-1]
    segs = [
        RouteSegment(length_m=1000.0, speed_limit_mps=limit_mph * 0.44704, highway_type=highway_type, start_lat=lat, start_lon=a, end_lat=lat, end_lon=b)
        for a, b in zip(lons[:-1], lons[1:])
    ]
    return Route(
        origin_id="a", destination_id="b", region="us_cross_country", provider="test", segments=segs,
        total_distance_m=1000.0 * km, estimated_duration_s=1000.0 * km / (limit_mph * 0.44704),
    )


def test_expressways_slow_down_by_city_and_hour() -> None:
    """Every expressway lost the same 10% at rush hour: Los Angeles too fast, open country in Nebraska too slow."""
    import pytest
    from drivecycle_gen import expressways as ex
    from drivecycle_gen.kinematics import TRAFFIC_PROFILES

    assert len(ex._cities()) == 101 and {c.name for c in ex._cities()} >= {"Los Angeles", "Toledo", "Winston-Salem"}
    places = {"la": (34.03, -118.20), "seattle": (47.60, -122.33), "toledo": (41.65, -83.57), "nebraska": (40.82, -99.60), "london": (51.50, -0.12), "burgundy": (47.10, 4.75), "tokyo": (35.68, 139.69)}

    def delay(place: str, when: datetime, eastbound: bool = True, traffic=None, weights=None) -> float:
        lat, lon = places[place]
        n = 8001
        half = 20.0 / (111.2 * math.cos(math.radians(lat)))
        lons = np.linspace(lon - half, lon + half, n)
        road = ex.expressway_traffic(
            np.linspace(0.0, 40_000.0, n), np.full(n, lat), lons if eastbound else lons[::-1], ["motorway"] * n, when, np.zeros(n), traffic, weights
        )
        return float(road.delay.mean())

    wed = lambda h, m=0: datetime(2026, 4, 8, h, m)  # noqa: E731
    both = lambda p, t: 0.5 * (delay(p, t) + delay(p, t, eastbound=False))  # noqa: E731
    # In the order the Urban Mobility Report has them, and open country keeps moving
    assert both("la", wed(17)) > both("seattle", wed(17)) > both("toledo", wed(17)) > 0.02 > both("nebraska", wed(17))
    assert both("la", wed(17)) > 0.35 and both("nebraska", wed(17)) < 0.005
    # Not only at rush hour: midday and Saturday afternoon are slower than clear, the night is clear
    assert both("la", wed(17)) > both("la", wed(8)) > both("la", wed(12, 30)) > 0.08
    assert both("la", datetime(2026, 4, 11, 14)) > 0.05 and both("la", wed(3)) < 0.05
    assert delay("la", wed(17)) == delay("la", wed(17))  # queues come back at the same places
    # Europe has its own list of fuel stations: a big city there is slow as well, and the country is clear
    assert both("london", wed(17)) > 0.25 and both("burgundy", wed(17)) < 0.005
    # Where no list says how built-up the place is, it counts as near a small town
    assert 0.03 < both("tokyo", wed(17)) < 0.25
    # A forced regime holds at any hour
    assert delay("la", wed(3), traffic=TRAFFIC_PROFILES["rush_hour"], weights=(0.95, 0.0, 0.35)) > 0.35
    assert delay("la", wed(17), traffic=TRAFFIC_PROFILES["free_flow"], weights=(0.0, 0.0, 0.04)) == 0.0
    # The delay turns into the speed it stands for
    c = float(ex.congestion_from_delay(np.array([0.5]))[0])
    assert (1.0 - 1.08 * c**1.45) == pytest.approx(1.07 / 1.5)

    # On the road: the big city at 5 pm against 3 am, and open country at both
    def mph(place: str, when: datetime) -> float:
        cycle = synthesize_drive_cycle(
            route=_straight_expressway(*places[place]), trip_id="x", start_time=when, dt_out_s=1.0, rng=np.random.default_rng(3), bottlenecks=[], disruptions="none"
        )
        return cycle.summary_metrics()["mean_speed_kph"] / 1.609344

    la, la_night, plains = mph("la", wed(17)), mph("la", wed(3)), mph("nebraska", wed(17))
    assert la_night > 65.0 and plains > 65.0 and 30.0 < la < 55.0


def test_an_expressway_is_known_by_its_ramps_not_only_by_an_interstate_number(tmp_path: Path) -> None:
    """The routing service gives no road classes: US 101 in Los Angeles and the Dutch A1 passed for ordinary roads."""
    import pytest
    from drivecycle_gen import OSRMRouteProvider, US_CROSS_COUNTRY

    def road(ref: str, side_bearings: list[int], speed_mps: float = 23.0):
        """40 km due east with a junction every 2 km; at each, one more road at the next of `side_bearings`."""
        line = _osrm_line(52.3, 5.1, 52.3, 5.69, n=80)
        step = _osrm_step("depart", line, 40_000.0, 40_000.0 / speed_mps, 0, 90, ref=ref, name=ref)
        step["intersections"] = [{"bearings": [90], "entry": [True], "out": 0, "location": line[0]}] + [
            {"bearings": [90, side_bearings[k % len(side_bearings)], 270], "entry": [True, True, False], "in": 2, "out": 0, "location": line[4 * k]}
            for k in range(1, 20)
        ]
        a, z = (GeoPoint(id=i, name=i, lat=52.3, lon=lon) for i, lon in (("a", 5.1), ("z", 5.69)))
        payload = {"routes": [{"legs": [{"steps": [step, _osrm_arrive(52.3, 5.69, 90)]}]}]}
        route = OSRMRouteProvider(cache_dir=tmp_path / "osrm")._build_route_from_osrm([a, z], US_CROSS_COUNTRY, payload, rng=np.random.default_rng(1))
        return {s.highway_type for s in route.segments}, max(s.speed_limit_mps for s in route.segments) * 3.6

    ramps = [100, 285, 78, 250]  # off to one side ahead, or in from behind
    assert road("A1", ramps, speed_mps=22.3) == ({"motorway"}, pytest.approx(96.6, abs=0.5))  # 100 km/h posted; was a primary road at 80
    assert road("A 6", ramps, speed_mps=28.4) == ({"motorway"}, pytest.approx(128.7, abs=0.5))  # 130 posted
    assert road("M-30", ramps, speed_mps=17.5) == ({"motorway"}, pytest.approx(80.5, abs=0.5))  # a city ring is slower
    assert road("US 101", ramps)[0] == {"motorway"} and road("I 80", [180, 0])[0] == {"motorway"}
    assert road("US 50", [180, 0])[0] == {"trunk"}  # side roads: an ordinary highway, however fast
    assert road("US 50", [100, 180, 285, 0])[0] == {"trunk"}
    assert "motorway" not in road("Mile Rd", ramps, speed_mps=14.0)[0]  # and a slow street with slip roads is none


def test_crashes_and_roadworks_cost_the_time_they_should_and_can_be_switched_off() -> None:
    import pytest
    from drivecycle_gen import expressways as ex
    from drivecycle_gen.kinematics import TRAFFIC_PROFILES

    rush = datetime(2026, 7, 15, 16, 0)
    route = _straight_expressway(34.03, -118.20, km=60)

    def drive(seed: int, disruptions: str = "typical", route=route, when=rush, **kw):
        return synthesize_drive_cycle(route=route, trip_id="x", start_time=when, dt_out_s=1.0, rng=np.random.default_rng(seed), bottlenecks=[], disruptions=disruptions, **kw)

    # Some drives lose real time to a crash, most do not, and the time reported is the time lost
    met = {seed: drive(seed) for seed in range(24)}
    lost = {seed: sum(d["delay_min"] for d in c.metadata["disruptions"] if d["kind"] != "roadworks") for seed, c in met.items()}
    worst = max(lost, key=lambda s: lost[s])
    assert lost[worst] > 5.0 and sorted(lost.values())[len(lost) // 2] < 5.0
    calm = drive(worst, "none")
    assert calm.metadata["disruptions"] == [] and not met[worst].validate()
    total = sum(d["delay_min"] for d in met[worst].metadata["disruptions"])
    assert (met[worst].duration_s - calm.duration_s) / 60.0 == pytest.approx(total, abs=max(2.0, 0.3 * total))
    d = max(met[worst].metadata["disruptions"], key=lambda d: d["delay_min"])
    assert d["kind"] in ("crash", "breakdown") and d["near"] == "Los Angeles" and 0.0 <= d["at_km"] <= 60.0 and d["length_km"] > 0.3
    # The same seed gives the same drive, and drawing the disruptions leaves the other random numbers alone
    assert drive(worst).metadata["disruptions"] == met[worst].metadata["disruptions"]
    rng = np.random.default_rng(1)
    before = rng.bit_generator.state
    assert ex.side_rng(rng).random() == ex.side_rng(rng).random() and rng.bit_generator.state == before
    # None on a forced clear road, none off the expressway, and no other word is accepted
    assert drive(worst, traffic=TRAFFIC_PROFILES["free_flow"]).metadata["disruptions"] == []
    assert drive(worst, route=_straight_expressway(34.03, -118.20, km=20, highway_type="primary")).metadata["disruptions"] == []
    with pytest.raises(ValueError, match="disruptions must be one of typical, none"):
        drive(0, "many")

    # Roadworks go by place and date: every driver meets the same ones, in both directions, and more in summer
    def works(when: datetime, seed: int = 0, eastbound: bool = True, km: int = 1500):
        r = _straight_expressway(40.82, -99.60, km=km, eastbound=eastbound, limit_mph=75.0)
        s = np.arange(0.0, km * 1000.0, 50.0)
        lons = np.interp(s, np.arange(km + 1) * 1000.0, [r.segments[0].start_lon] + [g.end_lon for g in r.segments])
        lat, limit, eta = np.full(len(s), 40.82), np.full(len(s), 75.0 * 0.44704), np.zeros(len(s))
        road = ex.expressway_traffic(s, lat, lons, ["motorway"] * len(s), when, eta)
        p = ex.plan_disruptions(road, s, lat, lons, limit, when, eta, np.random.default_rng(seed))
        return p, sorted({(math.floor(w.lon / 0.16)) for w in p.items if w.kind == "roadworks"})

    plan, zones = works(rush)
    assert len(zones) >= 2 and works(rush, seed=9)[1] == zones
    back = works(rush, eastbound=False)[0]
    assert sum(w.kind == "roadworks" for w in back.items) == sum(w.kind == "roadworks" for w in plan.items)
    assert set(np.round(np.unique(plan.limit) / 0.44704).astype(int)) == {65, 75}
    per_mile = [np.mean([len(works(datetime(y, m, 10, 12))[1]) for y in range(2020, 2032) for m in months]) / 932.0 for months in ((6, 7, 8), (12, 1, 2))]
    assert 1 / 300 < per_mile[0] < 1 / 100 and per_mile[0] > 1.4 * per_mile[1]
    assert ex._works_limit(np.array([55.0, 45.0, 35.0]) * 0.44704) / 0.44704 == pytest.approx([45.0, 45.0, 35.0])
    assert ex._works_limit(np.array([110.0, 100.0]) / 3.6) * 3.6 == pytest.approx([90.0, 80.0])


def test_the_disruptions_setting_reaches_every_kind_of_run(tmp_path: Path, monkeypatch) -> None:
    import drivecycle_gen.scheduler as sched_mod
    import drivecycle_gen.web as web_mod
    from drivecycle_gen.cli import _build_parser, _print_delays

    # A road trip and a fleet hand it to every leg; the forecast that plans the stops knows of no crash
    seen: list[tuple[str, str]] = []
    real = sched_mod.synthesize_drive_cycle

    def watch(*a, **kw):
        seen.append((kw["trip_id"], kw["disruptions"]))
        return real(*a, **kw)

    monkeypatch.setattr(sched_mod, "synthesize_drive_cycle", watch)
    trip_kw = dict(start_time=datetime(2026, 7, 11, 8, 0), use_overpass=False, dt_s=1.0, seed=3, cache_dir=str(tmp_path / "cache"))
    for given, want in (({}, "typical"), ({"disruptions": "none"}, "none")):
        seen.clear()
        trip = generate_road_trip([_corridor_pt(0, "A"), _corridor_pt(20, "Z")], GREAT_LAKES_CORRIDOR, _straight_corridor_provider(tmp_path, 20), **trip_kw, **given)
        assert {d for t, d in seen if t != "rt_preview"} == {want} and {d for t, d in seen if t == "rt_preview"} <= {"none"}
        assert "rt_preview" in dict(seen) and trip.manifest.ground_truth["disruptions"] == want
        seen.clear()
        fleet = generate_fleet(METRO_DETROIT_NORTH, OSMnxRouteProvider(graph=_build_synthetic_detroit_graph()), n_drivers=1, days=1, weather="detroit_winter", weather_condition="dry", dt_s=1.0, seed=83, workers=1, **given)
        assert {d for _, d in seen} == {want} and fleet.fleet_manifest["disruptions"] == want

    # The results carry only the delays worth a word, counted from the start of the whole trip
    legs = [t for t in trip.manifest.events if hasattr(t, "distance_km")]
    trip.cycles[legs[0].trip_id].metadata["disruptions"] = [
        {"kind": "crash", "at_km": 12.0, "length_km": 2.0, "lat": 41.5, "lon": -83.6, "near": "Toledo", "delay_min": 14.2},
        {"kind": "roadworks", "at_km": 30.0, "length_km": 9.0, "lat": 41.5, "lon": -83.9, "near": None, "delay_min": 1.1},
    ]
    payload = web_mod.serialize_schedule_for_ui(trip, title="t", cli_command="c")
    assert payload["traffic_delays"] == [{"kind": "crash", "at_km": 12.0, "near": "Toledo", "delay_min": 14.2}]

    # The app and the command line say the same thing, and say nothing when nothing was changed
    tail = dict(load_factor=1.0, trailer_lbs=None, trailer_type="auto", cadence="every_day")
    assert "--disruptions" not in web_mod._cli_tail({"disruptions": "typical"}, **tail) and web_mod._disruptions({}) == "typical"
    assert " --disruptions none" in web_mod._cli_tail({"disruptions": "none"}, **tail)
    parser = _build_parser()
    for cmd in (["trip", "--from", "a", "--to", "b"], ["road-trip", "--from", "a", "--to", "b"], ["fleet"], ["generate"]):
        assert parser.parse_args(cmd).disruptions == "typical" and parser.parse_args([*cmd, "--disruptions", "none"]).disruptions == "none"
    legs[0].ground_truth["disruptions"] = trip.cycles[legs[0].trip_id].metadata["disruptions"]
    import contextlib
    import io

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        _print_delays(trip.manifest.events)
    assert out.getvalue().count("delay |") == 1 and "crash near Toledo (simulated) | 14 min" in out.getvalue()


def _lights_road(n: int, every_m: float, highway: str = "secondary", mph: float = 40.0, **last) -> Route:
    """A straight road with a traffic light every `every_m` metres; `last` changes every other piece of it."""
    segs = []
    for i in range(n):
        lat = 42.0 + i * every_m / 111_200.0
        segs.append(RouteSegment(
            length_m=every_m, speed_limit_mps=mph * 0.44704, highway_type=highway, has_signal=True, start_lat=lat, start_lon=-83.7,
            end_lat=lat + every_m / 111_200.0, end_lon=-83.7, **(last if i % 2 else {}),
        ))
    return Route(origin_id="a", destination_id="b", region="t", provider="t", total_distance_m=n * every_m, estimated_duration_s=60.0 * n, segments=segs)


def test_traffic_lights_stop_drivers_as_often_and_as_long_as_real_ones() -> None:
    """162 real cars: 36% of the lights stopped them by day, for 33 s on average, and 16% at 3 am, for 24 s."""
    road = _lights_road(41, 500.0)

    def drive(route: Route, hour: int, seeds: int = 16, **kw):
        out = [
            synthesize_drive_cycle(route, str(k), datetime(2026, 5, 12, hour, 0), style="moderate", dt_out_s=1.0,
                                   rng=np.random.default_rng(k), weather_condition="dry", disruptions="none", **kw)
            for k in range(seeds)
        ]
        stops = sum(int(c.metadata["signal_stops"]) for c in out)
        return stops / (seeds * 40), sum(float(c.metadata["signal_delay_s"]) for c in out) / max(stops, 1)

    day, day_wait = drive(road, 11)
    night, night_wait = drive(road, 2)
    evening, evening_wait = drive(road, 16)
    assert 0.30 < day < 0.45 and 26.0 < day_wait < 40.0
    assert 0.10 < night < 0.24 and night_wait < 0.85 * day_wait
    assert evening > day and evening_wait > day_wait
    # Where the user has set the traffic, the clock has no say
    assert abs(drive(road, 2, traffic="moderate")[0] - drive(road, 11, traffic="moderate")[0]) < 0.06

    # The smaller street waits more often for the bigger one, and lights close together are timed for the traffic along them
    assert drive(_lights_road(41, 500.0, "tertiary"), 11)[0] > day + 0.08
    assert drive(_lights_road(41, 200.0), 11)[0] < day - 0.05

    # Two lights 30 m apart are the two carriageways of one wide road: one wait there, not two
    wide = _lights_road(41, 500.0)
    segs = [p for s in wide.segments for p in (s.model_copy(update={"length_m": 470.0}), s.model_copy(update={"length_m": 30.0}))]
    both, _ = drive(wide.model_copy(update={"segments": segs}), 11)
    assert abs(both - day) < 0.08  # stops per crossing; two chances to be stopped gave 60%

    # A left turn has its own short green, also where it comes at the far carriageway
    left = [s.model_copy(update={"signed_turn_deg": -90.0, "turn_angle_deg": 90.0}) if i % 2 else s for i, s in enumerate(segs)]
    turning, turning_wait = drive(wide.model_copy(update={"segments": left}), 11)
    assert turning > 0.60 and turning_wait > 1.25 * day_wait


def test_drivers_pull_away_gently_and_push_on_harder_on_a_ramp() -> None:
    """Real cars took 10 s from 10 to 30 mph (median); the simulated ones took 5."""

    def speeds(highway: str, style: str, seed: int) -> np.ndarray:
        road = Route(origin_id="a", destination_id="b", region="t", provider="t", total_distance_m=2000.0, estimated_duration_s=100.0, segments=[
            RouteSegment(length_m=2000.0, speed_limit_mps=55 * 0.44704 if "motorway" in highway else 45 * 0.44704, highway_type=highway,
                         start_lat=42.0, start_lon=-83.7, end_lat=42.018, end_lon=-83.7)])
        return synthesize_drive_cycle(road, "x", datetime(2026, 7, 14, 2, 0), style=style, traffic="free_flow", dt_out_s=0.2,
                                      rng=np.random.default_rng(seed), weather_condition="dry").vel_mps

    def seconds(v: np.ndarray, mph: float) -> float:
        """From 10 mph, because a drive begins with a crawl out of the parking place."""
        return 0.2 * (int(np.argmax(v >= mph * 0.44704)) - int(np.argmax(v >= 10.0 * 0.44704)))

    to_30 = {st: float(np.median([seconds(speeds("primary", st, k), 30.0) for k in range(6)])) for st in ("calm", "moderate", "aggressive")}
    assert 7.0 < to_30["moderate"] < 13.0 and to_30["aggressive"] < to_30["moderate"] < to_30["calm"] < 17.0
    street, ramp = (np.median([seconds(speeds(hw, "moderate", k), 45.0) for k in range(6)]) for hw in ("primary", "motorway_link"))
    assert ramp < 0.85 * street


def test_stop_signs_beside_the_crossing_reach_the_drive_and_are_rolled_through(tmp_path: Path, monkeypatch) -> None:
    """On the map a stop sign is a point of the street before the crossing: 9 in 10 were lost with the street's shape."""
    import osmnx as ox
    import pytest
    from shapely.geometry import LineString

    from drivecycle_gen import routing as routing_mod
    from drivecycle_gen.routing import MapDownloadError, _ends_at_stop_sign, _place_stop_signs

    def graph() -> nx.MultiDiGraph:
        G = nx.MultiDiGraph()
        for n in range(5):
            G.add_node(n, y=42.40 + 0.004 * n, x=-83.10, **({"highway": "traffic_signals"} if n == 3 else {}))
        for a in range(4):
            shape = [(-83.10, 42.40 + 0.004 * a), (-83.10, 42.4001 + 0.004 * a), (-83.10, 42.4039 + 0.004 * a), (-83.10, 42.404 + 0.004 * a)]
            common = dict(length=445.0, highway="residential", maxspeed="25 mph", speed_mps=11.2, travel_time=39.8, name="Elm St")
            G.add_edge(a, a + 1, geometry=LineString(shape), reversed=False, **common)
            G.add_edge(a + 1, a, geometry=LineString(shape[::-1]), reversed=True, **common)
        return G

    signed = lambda G: sorted((u, v) for u, v, d in G.edges(data=True) if d.get("stop_sign"))  # noqa: E731
    G = graph()
    signs = [
        (42.4039, -83.10, "forward"),    # before crossing 1, for those driving north
        (42.4041, -83.10, "backward"),   # after it, for those driving south
        (42.4079, -83.10, "backward"),   # before crossing 2 but facing the other way: for nobody
        (42.4119, -83.10, ""),           # before crossing 3, which has a traffic light
        (42.4159, -83.10, ""),           # before crossing 4; the map does not say which way it faces
        (42.5000, -83.10, "forward"),    # on another street
    ]
    assert _place_stop_signs(G, signs) == 4 and signed(G) == [(0, 1), (2, 1), (2, 3), (3, 4)]
    assert [_ends_at_stop_sign(G[a][a + 1][0], G.nodes[a + 1].get("highway")) for a in range(4)] == [True, False, False, True]
    pt = lambda n: GeoPoint(id=str(n), name=str(n), lat=42.40 + 0.004 * n, lon=-83.10)  # noqa: E731
    route = OSMnxRouteProvider(graph=G, cache_dir=tmp_path / "x").route(pt(0), pt(4), METRO_DETROIT_NORTH)
    assert [s.has_stop_sign for s in route.segments] == [True, False, False, True]
    assert route.segments[0].routing_signal_penalty_s > 0.0 == route.segments[1].routing_signal_penalty_s  # and it costs time in the choice of route

    # The signs come from the map servers once, and are kept beside the street graph
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setattr(routing_mod, "_largest_connected_part", lambda g: g)
    ox.save_graphml(graph(), cache / "metro_detroit_north.graphml")
    asked: list[int] = []

    def servers_down(self, fn, single_tile=False):
        asked.append(1)
        raise MapDownloadError("none of them gave it")

    monkeypatch.setattr(OSMnxRouteProvider, "_run_with_overpass_mirrors", servers_down)
    assert signed(OSMnxRouteProvider(cache_dir=cache).ensure_graph(METRO_DETROIT_NORTH)) == []  # the streets work without them ...
    signs_file = cache / "metro_detroit_north_stop_signs.json"
    assert len(asked) == 1 and not signs_file.exists()  # ... and "no answer" is not kept as "no signs"
    monkeypatch.setattr(OSMnxRouteProvider, "_run_with_overpass_mirrors", lambda self, fn, single_tile=False: signs)
    assert signed(OSMnxRouteProvider(cache_dir=cache).ensure_graph(METRO_DETROIT_NORTH)) == [(0, 1), (2, 1), (2, 3), (3, 4)]
    monkeypatch.setattr(OSMnxRouteProvider, "_run_with_overpass_mirrors", servers_down)
    assert signs_file.exists() and len(signed(OSMnxRouteProvider(cache_dir=cache).ensure_graph(METRO_DETROIT_NORTH))) == 4 and len(asked) == 1

    # A busy server's error page looks to OSMnx like an area without stop signs; only the real thing counts as one
    def answer(message: str):
        def features(*a, **k):
            raise ox._errors.InsufficientResponseError(message)

        return features

    monkeypatch.setattr(OSMnxRouteProvider, "_run_with_overpass_mirrors", lambda self, fn, single_tile=False: fn(ox))
    signs_file.unlink()
    monkeypatch.setattr(ox, "features_from_bbox", answer("No matching features. Check query location, tags, and log."))
    assert OSMnxRouteProvider(cache_dir=cache)._stop_signs(METRO_DETROIT_NORTH) == [] and signs_file.exists()
    signs_file.unlink()
    monkeypatch.setattr(ox, "features_from_bbox", answer("'a.server' responded: 200 OK <html>busy</html>"))
    with pytest.raises(ox._errors.InsufficientResponseError):
        OSMnxRouteProvider(cache_dir=cache)._stop_signs(METRO_DETROIT_NORTH)
    assert not signs_file.exists()

    # One real driver in five stood still at a stop sign; nine in ten were below 10 mph
    signs_road = _lights_road(31, 400.0, "residential", 30.0)
    signs_road.segments[:] = [s.model_copy(update={"has_signal": False, "has_stop_sign": True}) for s in signs_road.segments]
    lowest: list[float] = []
    full = 0
    for k in range(8):
        c = synthesize_drive_cycle(signs_road, str(k), datetime(2026, 5, 12, 11, 0), style="moderate", dt_out_s=0.5,
                                   rng=np.random.default_rng(k), weather_condition="dry", disruptions="none")
        pos = np.concatenate([[0.0], np.cumsum(0.5 * (c.vel_mps[1:] + c.vel_mps[:-1]) * np.diff(c.time_s))])
        lowest += [float(c.vel_mps[(pos > 400.0 * i - 40.0) & (pos < 400.0 * i + 15.0)].min()) / 0.44704 for i in range(1, 31)]
        full += int(c.metadata["turn_stops"])
    assert 0.12 < full / len(lowest) < 0.36
    assert np.mean(np.array(lowest) < 10.0) > 0.80 and 2.5 < np.median(lowest) < 7.0


def test_a_night_beside_a_fast_charger_ends_at_85_percent_too(tmp_path: Path) -> None:
    """A fast-charging stop that became the overnight stop filled the battery to 100%."""
    from drivecycle_gen.models import WaypointStop
    from drivecycle_gen.regions import US_CROSS_COUNTRY
    from drivecycle_gen.vehicle import build_vehicle_spec

    def night(charger_kw: float):
        """Four hours to a charger on a day with two hours of driving at most: the driver sleeps there."""
        stop = WaypointStop(point=_corridor_pt(5, "Charger"), mode="auto", charger_kw=charger_kw)
        sched = generate_road_trip(
            waypoints=[_corridor_pt(0, "A"), stop, _corridor_pt(7, "B")], region=US_CROSS_COUNTRY,
            route_provider=_straight_corridor_provider(tmp_path / f"{charger_kw}", 7), start_time=datetime(2026, 7, 11, 11),
            weather="climatology", vehicle=build_vehicle_spec("midsize_suv", "bev", ev_range_mi=280), max_daily_drive_hours=2.0,
            hotel_charge=False, plug_at_stops=True, auto_vehicle_stops=False, dt_s=1.0, seed=0, cache_dir=str(tmp_path / "cache"),
        )
        (sleep,) = [s for s in _road_trip_events(sched)[1] if s.ground_truth["location_name"] == "Charger"]
        assert sleep.stop_type == "hotel" and sleep.charger_kw == charger_kw and sleep.duration_s >= 8.5 * 3600.0
        return sleep.ground_truth["energy_pct_end"]

    assert 84.0 < night(250.0) <= 85.0
    assert night(11.0) > 99.0  # a slow charger may fill it by the morning


def test_a_users_own_car_replaces_the_segment_average(tmp_path: Path, capsys) -> None:
    """Weight, road load and battery of one particular car, from the simulator up to the app's command line."""
    import shlex

    import pytest

    from drivecycle_gen import web as web_mod
    from drivecycle_gen.cli import _build_parser, _vehicle_from_args, _warn_ignored_vehicle_flags
    from drivecycle_gen.models import DriveCycle, VehicleSpec
    from drivecycle_gen.vehicle import build_vehicle_spec, estimate_cycle_energy

    slippery = (27.02, 0.2873, 0.0122)  # Tesla Model 3 Long Range RWD in EPA's 2026 list
    average = build_vehicle_spec("midsize_car", "bev")
    own = build_vehicle_spec("midsize_car", "bev", test_weight_lbs=4250.0, road_load_lbf=slippery, battery_kwh=75.0)
    assert (own.etw_lbs, own.road_load_a_lbf, own.road_load_b_lbf_per_mph, own.road_load_c_lbf_per_mph2) == (4250.0, *slippery)
    assert own.usable_ev_kwh == 75.0 and 300.0 < own.ev_range_mi < 380.0  # the range follows from the battery; EPA rates it 363
    assert build_vehicle_spec("midsize_car", "bev", battery_kwh=75.0, ev_range_mi=363.0).ev_range_mi == 363.0
    assert build_vehicle_spec("midsize_car", "bev", road_load_lbf=(29.592, 0.50534, 0.019847)).road_load_c_lbf_per_mph2 == 0.019847
    # Nothing given, nothing changed; a gasoline car has no battery to set
    assert build_vehicle_spec("midsize_car", "bev", test_weight_lbs=None, road_load_lbf=None, battery_kwh=None) == average
    assert build_vehicle_spec("midsize_car", "ice", battery_kwh=75.0) == build_vehicle_spec("midsize_car", "ice")

    # At a steady 70 mph the difference in consumption is the difference in drag
    n = 1200
    cruise = DriveCycle(
        trip_id="c", time_s=np.arange(n, dtype=float), vel_mps=np.full(n, 70.0 * 0.44704), accel_mps2=np.zeros(n), grade_pct=np.zeros(n),
        ambient_temp_c=np.full(n, 20.0), dt_s=1.0, elevation_m=np.zeros(n),
    )
    drag = lambda v: v.road_load_a_lbf + 70.0 * v.road_load_b_lbf_per_mph + 4900.0 * v.road_load_c_lbf_per_mph2  # noqa: E731
    used = {}
    for name, car in (("average", average), ("own", own)):
        used[name] = estimate_cycle_energy(cruise, car)["trip_ev_kwh"]
    assert used["own"] / used["average"] == pytest.approx(drag(own) / drag(average), abs=0.03) and drag(own) < 0.75 * drag(average)

    # Figures no car has are refused, in words that show the slip
    for bad, words in (
        ({"test_weight_lbs": 1500.0}, "test weight must be between 2000 and 10000 lb .907.2 to 4536 kg."),
        ({"road_load_lbf": (165.0, 0.58, 0.0415)}, "A must be between 10 and 120 lbf .44.48 to 533.8 N."),  # newtons
        ({"road_load_lbf": (100.0, 1.4, 0.079)}, "drag of 368 lbf at 50 mph"),
        ({"road_load_lbf": (60.0, -1.0, 0.005)}, "at 50 mph"),
        ({"road_load_lbf": (30.0, float("nan"), 0.02)}, "B must be"),
        ({"battery_kwh": 0.0}, "battery size must be"),
        ({"battery_kwh": 75.0, "ev_range_mi": 40.0}, "do not fit together"),
        ({"battery_kwh": 75.0, "vehicle_type": "phev"}, "at most 150 miles on the battery"),
    ):
        with pytest.raises(ValueError, match=words):
            build_vehicle_spec(**bad)

    # Every car of a fleet is a variation of the user's, not of the segment's average
    fleet = generate_fleet(
        METRO_DETROIT_NORTH, OSMnxRouteProvider(graph=_build_synthetic_detroit_graph()), n_drivers=8, days=1, vehicle=own,
        weather="detroit_winter", weather_condition="dry", dt_s=1.0, seed=83, workers=1,
    )
    cars = [VehicleSpec(**s.manifest.ground_truth["vehicle"]) for s in fleet.schedules.values()]
    assert len({c.etw_lbs for c in cars}) > 4 and np.mean([c.etw_lbs for c in cars]) == pytest.approx(4250.0, rel=0.05)
    assert np.mean([drag(c) for c in cars]) == pytest.approx(drag(own), rel=0.15) and np.mean([c.usable_ev_kwh for c in cars]) == pytest.approx(75.0, rel=0.15)

    # The command line
    parser = _build_parser()
    flags = ["--segment", "midsize_car", "--test-weight-lbs", "4250", "--road-load", "27.02,0.2873,0.0122", "--battery-kwh", "75"]
    for cmd in (["trip", "--from", "a", "--to", "b"], ["road-trip", "--from", "a", "--to", "b"], ["fleet"], ["generate"]):
        assert _vehicle_from_args(parser.parse_args([*cmd, "--vehicle-type", "bev", *flags])) == own
    assert _vehicle_from_args(parser.parse_args(["fleet", "--test-weight-lbs", "4250"])).etw_lbs == 4250.0  # any one of them is enough
    with pytest.raises(SystemExit):
        parser.parse_args(["fleet", "--road-load", "27.02,0.2873"])
    assert "expected three numbers A,B,C" in capsys.readouterr().err
    _warn_ignored_vehicle_flags(parser.parse_args(["fleet", "--vehicle-type", "ice", "--battery-kwh", "75"]))
    assert "--battery-kwh (no plug-in battery) is ignored" in capsys.readouterr().err

    # The app: the same car, the trailer weighed against it, and a command that repeats the run
    state = _ui_state_with_synthetic_roads(tmp_path)
    body = {
        "region": "metro_detroit_north", "origin": {"anchor_id": "royal_oak_home"}, "destination": {"anchor_id": "troy_office"},
        "datetime": "2026-04-06T07:45", "seed": 5, "vehicle_segment": "midsize_car", "vehicle_type": "bev", "trailer_weight_lbs": 1700,
        "test_weight_lbs": 4250, "battery_kwh": 75, "road_load_a_lbf": 27.02, "road_load_b_lbf_per_mph": 0.2873, "road_load_c_lbf_per_mph2": 0.0122,
    }
    command = state.run_trip(body)["cli_command"].partition("  # ")[0]
    assert "--load-factor 1.4" in command
    assert _vehicle_from_args(parser.parse_args(shlex.split(command)[1:])) == own
    plain = state.run_trip({k: v for k, v in body.items() if not k.startswith(("test_", "road_", "battery"))})["cli_command"]
    assert not any(flag in plain for flag in ("--test-weight", "--road-load", "--battery"))
    assert web_mod._own_vehicle_figures({"battery_kwh": 75, "test_weight_lbs": ""}, "ice") == {"test_weight_lbs": None, "road_load_lbf": None, "battery_kwh": None}
    with pytest.raises(ValueError, match="all three figures"):
        web_mod._own_vehicle_figures({"road_load_a_lbf": 30, "road_load_c_lbf_per_mph2": 0.02}, "bev")
