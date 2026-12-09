"""Pluggable routing backends (OSMnx v0 + Valhalla v1 interface)."""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import requests

from drivecycle_gen.elevation import (
    ElevationProvider,
    MetroDetroitTerrainProvider,
    compute_smoothed_grades,
)
from drivecycle_gen.models import GeoPoint, RegionSpec, Route, RouteSegment, RoutingCostConfig

MPH_TO_MPS = 0.44704
KPH_TO_MPS = 1.0 / 3.6

# Realistic Michigan / US default speed limits (mph) by OSM highway class when maxspeed is absent
DEFAULT_SPEED_MPH: dict[str, float] = {
    "motorway": 70.0,
    "motorway_link": 45.0,
    "trunk": 55.0,
    "trunk_link": 40.0,
    "primary": 45.0,
    "primary_link": 35.0,
    "secondary": 40.0,
    "secondary_link": 30.0,
    "tertiary": 35.0,
    "tertiary_link": 25.0,
    "residential": 25.0,
    "unclassified": 30.0,
    "living_street": 15.0,
    "service": 15.0,
}


def parse_maxspeed_mps(raw: Any, highway_type: str) -> float:
    """Parse OSM maxspeed tag into m/s, falling back to road-class defaults."""
    if isinstance(raw, list) and raw:
        raw = raw[0]
    if isinstance(raw, (int, float)) and raw > 0:
        return float(raw) * KPH_TO_MPS
    if isinstance(raw, str):
        s = raw.strip().lower()
        m = re.search(r"(\d+(?:\.\d+)?)", s)
        if m:
            val = float(m.group(1))
            if "mph" in s:
                return val * MPH_TO_MPS
            return val * KPH_TO_MPS
    mph = DEFAULT_SPEED_MPH.get(highway_type, 35.0)
    return mph * MPH_TO_MPS


def normalize_highway_type(raw: Any) -> str:
    if isinstance(raw, list) and raw:
        return str(raw[0])
    return str(raw) if raw else "unclassified"


def _bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dlon = math.radians(lon2 - lon1)
    y = math.sin(dlon) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlon)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def _angle_diff_deg(b1: float, b2: float) -> float:
    d = abs(b2 - b1) % 360.0
    return 360.0 - d if d > 180.0 else d


def _signed_turn_deg(b_in: float, b_out: float) -> float:
    """Signed deflection angle in (-180, +180]: negative = left turn, positive = right turn."""
    d = ((b_out - b_in + 180.0) % 360.0) - 180.0
    return 180.0 if d <= -180.0 else d


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp * 0.5) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl * 0.5) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def _edge_entry_exit_bearings(
    lat_u: float,
    lon_u: float,
    lat_v: float,
    lon_v: float,
    geom: Any = None,
) -> tuple[float, float]:
    """Return (entry_bearing, exit_bearing) in degrees using curved geometry if available."""
    if geom is not None and hasattr(geom, "coords"):
        pts = list(geom.coords)
        if len(pts) >= 2:
            b_in = _bearing_deg(float(pts[0][1]), float(pts[0][0]), float(pts[1][1]), float(pts[1][0]))
            b_out = _bearing_deg(float(pts[-2][1]), float(pts[-2][0]), float(pts[-1][1]), float(pts[-1][0]))
            return b_in, b_out
    b = _bearing_deg(lat_u, lon_u, lat_v, lon_v)
    return b, b


_FREEWAY_ROUTING_CLASSES = {"motorway", "motorway_link"}


def _sample_lognormal(mean: float, cv: float, rng: np.random.Generator | None) -> float:
    """Sample a positive right-skewed lognormal penalty with exact target `mean` and `cv`."""
    if mean <= 0.0:
        return 0.0
    if rng is None or cv <= 0.0:
        return mean
    sigma2 = math.log(1.0 + cv * cv)
    sigma = math.sqrt(sigma2)
    mu = math.log(mean) - 0.5 * sigma2
    val = float(rng.lognormal(mu, sigma))
    return float(np.clip(val, 0.25 * mean, 3.0 * mean))


def _turn_and_signal_penalty_components(
    signed_turn_deg: float,
    has_signal: bool,
    has_stop_sign: bool,
    in_hw: str,
    out_hw: str,
    cfg: RoutingCostConfig,
    rng: np.random.Generator | None = None,
) -> tuple[float, float]:
    """Return `(signal_penalty_s, turn_penalty_s)` sampled from distributions when `cfg.stochastic`."""
    sig_mean = 0.0
    turn_mean = 0.0
    on_freeway = (in_hw in _FREEWAY_ROUTING_CLASSES) and (out_hw in _FREEWAY_ROUTING_CLASSES)
    abs_turn = abs(signed_turn_deg)

    # Traffic signal / stop-sign expected delay (not applied when continuing on a motorway)
    if out_hw != "motorway":
        if has_signal:
            sig_mean = cfg.signal_delay_s
            if signed_turn_deg <= -35.0 and not on_freeway:
                sig_mean += cfg.signal_left_extra_s
        elif has_stop_sign:
            sig_mean = cfg.stop_sign_delay_s

    # Directional turn penalty (reduced for freeway ramp geometry curves)
    ramp_scale = 0.25 if on_freeway else 1.0
    if abs_turn > 145.0:
        turn_mean = cfg.uturn_penalty_s
    elif signed_turn_deg <= -35.0:
        mag = min(1.0, (abs_turn - 35.0) / 35.0)
        turn_mean = cfg.left_turn_penalty_s * (0.45 + 0.55 * mag) * ramp_scale
    elif signed_turn_deg >= 35.0:
        mag = min(1.0, (abs_turn - 35.0) / 35.0)
        turn_mean = cfg.right_turn_penalty_s * (0.45 + 0.55 * mag) * ramp_scale

    use_rng = rng if cfg.stochastic else None
    sig_pen = _sample_lognormal(sig_mean, cfg.signal_delay_cv, use_rng)
    turn_pen = _sample_lognormal(turn_mean, cfg.turn_penalty_cv, use_rng)
    return sig_pen, turn_pen


def _turn_and_signal_penalty_s(
    signed_turn_deg: float,
    has_signal: bool,
    has_stop_sign: bool,
    in_hw: str,
    out_hw: str,
    cfg: RoutingCostConfig,
    rng: np.random.Generator | None = None,
) -> float:
    """Compute realistic expected intersection signal delay + directional turn penalty (seconds)."""
    sig_p, turn_p = _turn_and_signal_penalty_components(
        signed_turn_deg, has_signal, has_stop_sign, in_hw, out_hw, cfg, rng=rng
    )
    return sig_p + turn_p


class RouteProvider(ABC):
    """Abstract interface for map-based routing engines (OSMnx, Valhalla, etc.)."""

    provider_name: str = "base"

    @abstractmethod
    def route(
        self,
        origin: GeoPoint,
        destination: GeoPoint,
        region: RegionSpec,
        weight: str = "travel_time",
        rng: np.random.Generator | None = None,
    ) -> Route:
        """Compute a routed path between two geographic anchor points."""


class OSMnxRouteProvider(RouteProvider):
    """Local OpenStreetMap routing backed by cached OSMnx GraphML files."""

    provider_name: str = "osmnx"

    def __init__(
        self,
        cache_dir: Path | str = "cache",
        elevation_provider: ElevationProvider | None = None,
        graph: nx.MultiDiGraph | None = None,
        cost_config: RoutingCostConfig | None = None,
        use_turn_and_signal_penalties: bool = True,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.elevation_provider = elevation_provider or MetroDetroitTerrainProvider()
        self.cost_config = cost_config or RoutingCostConfig()
        self.use_turn_and_signal_penalties = use_turn_and_signal_penalties
        self._graphs: dict[str, nx.MultiDiGraph] = {}
        self._adj_cache: dict[int, tuple[dict[Any, tuple[float, float, bool, bool]], dict[Any, list[tuple[Any, float, str, float, float]]]]] = {}
        self._route_cache: dict[tuple[str, str, str, str], Route] = {}
        if graph is not None:
            self._graphs["__injected__"] = graph

    def graph_path(self, region: RegionSpec) -> Path:
        return self.cache_dir / f"{region.name}.graphml"

    def ensure_graph(self, region: RegionSpec, force_download: bool = False) -> nx.MultiDiGraph:
        """Load cached GraphML for a region, downloading from OpenStreetMap if absent."""
        if "__injected__" in self._graphs:
            return self._graphs["__injected__"]
        if region.name in self._graphs and not force_download:
            return self._graphs[region.name]

        import osmnx as ox

        path = self.graph_path(region)
        if path.exists() and not force_download:
            G = ox.load_graphml(path)
        else:
            # OSMnx v2 bbox convention: (left/west, bottom/south, right/east, top/north)
            bbox = (region.west, region.south, region.east, region.north)
            G = ox.graph_from_bbox(bbox=bbox, network_type="drive", simplify=True)
            G = self._enrich_graph_speeds(G)
            ox.save_graphml(G, path)

        if not self._has_travel_times(G):
            G = self._enrich_graph_speeds(G)
        self._graphs[region.name] = G
        return G

    @staticmethod
    def _has_travel_times(G: nx.MultiDiGraph) -> bool:
        for _, _, data in G.edges(data=True):
            return "travel_time" in data
        return True

    @staticmethod
    def _enrich_graph_speeds(G: nx.MultiDiGraph) -> nx.MultiDiGraph:
        for _, _, _, data in G.edges(keys=True, data=True):
            hw = normalize_highway_type(data.get("highway"))
            spd = parse_maxspeed_mps(data.get("maxspeed"), hw)
            length_m = max(1.0, float(data.get("length", 10.0)))
            data["speed_mps"] = spd
            data["travel_time"] = length_m / max(spd, 1.0)
        return G

    def _nearest_node(self, G: nx.MultiDiGraph, lat: float, lon: float) -> Any:
        try:
            import osmnx as ox

            return ox.distance.nearest_nodes(G, X=lon, Y=lat)
        except Exception:
            # Pure-Python fallback (useful for synthetic test graphs without spatial index)
            best_node = None
            best_d2 = float("inf")
            for n, d in G.nodes(data=True):
                dy = float(d["y"]) - lat
                dx = (float(d["x"]) - lon) * math.cos(math.radians(lat))
                d2 = dx * dx + dy * dy
                if d2 < best_d2:
                    best_d2 = d2
                    best_node = n
            return best_node

    def _build_fast_adjacency(
        self, G: nx.MultiDiGraph
    ) -> tuple[dict[Any, tuple[float, float, bool, bool]], dict[Any, list[tuple[Any, float, str, float, float]]]]:
        """Pre-index node attributes and outgoing edges for fast turn- & signal-penalized A*."""
        gid = id(G)
        if gid in self._adj_cache:
            return self._adj_cache[gid]

        nodes_info: dict[Any, tuple[float, float, bool, bool]] = {}
        for n, d in G.nodes(data=True):
            hw_node = str(d.get("highway", "")).lower()
            nodes_info[n] = (
                float(d["y"]),
                float(d["x"]),
                "traffic_signals" in hw_node,
                "stop" in hw_node,
            )

        adj: dict[Any, list[tuple[Any, float, str, float, float]]] = {}
        for u in G.nodes:
            lat_u, lon_u, _, _ = nodes_info[u]
            out_list: list[tuple[Any, float, str, float, float]] = []
            for v, edge_dict in G[u].items():
                best_edge = min(edge_dict.values(), key=lambda d: float(d.get("travel_time", d.get("length", 1e9))))
                tt = float(best_edge.get("travel_time", 0.0))
                hw = normalize_highway_type(best_edge.get("highway"))
                if tt <= 0.0:
                    spd = float(best_edge.get("speed_mps") or parse_maxspeed_mps(best_edge.get("maxspeed"), hw))
                    tt = max(1.0, float(best_edge.get("length", 10.0))) / max(spd, 1.0)
                lat_v, lon_v, _, _ = nodes_info[v]
                b_in, b_out = _edge_entry_exit_bearings(lat_u, lon_u, lat_v, lon_v, best_edge.get("geometry"))
                out_list.append((v, tt, hw, b_in, b_out))
            adj[u] = out_list

        self._adj_cache[gid] = (nodes_info, adj)
        return nodes_info, adj

    def _shortest_path_with_penalties(
        self,
        G: nx.MultiDiGraph,
        orig_node: Any,
        dest_node: Any,
        route_rng: np.random.Generator | None = None,
    ) -> tuple[list[Any], dict[tuple[Any, Any, Any], tuple[float, float]]]:
        """Edge-state A* shortest path with stochastic per-intersection signal delays & turn penalties."""
        nodes_info, adj = self._build_fast_adjacency(G)
        dest_lat, dest_lon, _, _ = nodes_info[dest_node]
        cos_ref = math.cos(math.radians(dest_lat))
        inv_vmax = 1.0 / 38.0  # Admissible upper-bound speed (m/s) for Euclidean/equirectangular A* heuristic
        cfg = self.cost_config

        def h_sec(n: Any) -> float:
            la, lo, _, _ = nodes_info[n]
            dy = (la - dest_lat) * 111_132.0
            dx = (lo - dest_lon) * 111_320.0 * cos_ref
            return math.hypot(dx, dy) * inv_vmax

        # Cache sampled (sig_pen_s, turn_pen_s) per (prev_n, u, v) transition for A* weight consistency
        pen_cache: dict[tuple[Any, Any, Any], tuple[float, float]] = {}

        # State key = (prev_node, curr_node); start state = (None, orig_node)
        start_state = (None, orig_node)
        g_score: dict[tuple[Any, Any], float] = {start_state: 0.0}
        parent: dict[tuple[Any, Any], tuple[Any, Any] | None] = {start_state: None}
        # Heap items: (f_cost, tie_id, g_cost, prev_node, curr_node, prev_exit_brg, prev_hw)
        tie = 0
        pq: list[tuple[float, int, float, Any, Any, float, str]] = [
            (h_sec(orig_node), tie, 0.0, None, orig_node, 0.0, "")
        ]

        goal_state: tuple[Any, Any] | None = None
        while pq:
            _, _, g_cur, prev_n, u, prev_exit_brg, prev_hw = heapq.heappop(pq)
            state = (prev_n, u)
            if g_cur > g_score.get(state, float("inf")) + 1e-9:
                continue
            if u == dest_node:
                goal_state = state
                break

            _, _, u_sig, u_stop = nodes_info[u]
            for v, tt, hw, b_in, b_out in adj.get(u, ()):
                step_cost = tt * (cfg.freeway_bonus_factor if hw == "motorway" else 1.0)
                if prev_n is not None:
                    tkey = (prev_n, u, v)
                    pens = pen_cache.get(tkey)
                    if pens is None:
                        signed = _signed_turn_deg(prev_exit_brg, b_in)
                        pens = _turn_and_signal_penalty_components(
                            signed, u_sig, u_stop, prev_hw, hw, cfg, rng=route_rng
                        )
                        pen_cache[tkey] = pens
                    step_cost += pens[0] + pens[1]
                ng = g_cur + step_cost
                nxt_state = (u, v)
                if ng < g_score.get(nxt_state, float("inf")):
                    g_score[nxt_state] = ng
                    parent[nxt_state] = state
                    tie += 1
                    heapq.heappush(pq, (ng + h_sec(v), tie, ng, u, v, b_out, hw))

        if goal_state is None:
            raise nx.NetworkXNoPath(f"No path between {orig_node} and {dest_node}")

        path: list[Any] = []
        cur: tuple[Any, Any] | None = goal_state
        while cur is not None:
            path.append(cur[1])
            cur = parent[cur]
        path.reverse()
        return path, pen_cache

    def route(
        self,
        origin: GeoPoint,
        destination: GeoPoint,
        region: RegionSpec,
        weight: str = "travel_time",
        rng: np.random.Generator | None = None,
    ) -> Route:
        use_stochastic = self.use_turn_and_signal_penalties and self.cost_config.stochastic and weight == "travel_time"
        cache_key: tuple[str, str, str, str] | None = None
        if rng is None or not use_stochastic:
            cache_key = (
                region.name,
                origin.id,
                destination.id,
                f"{weight}|pen={self.use_turn_and_signal_penalties}|st={self.cost_config.stochastic}",
            )
            if cache_key in self._route_cache:
                return self._route_cache[cache_key]

        G = self.ensure_graph(region)
        orig_node = self._nearest_node(G, origin.lat, origin.lon)
        dest_node = self._nearest_node(G, destination.lat, destination.lon)
        if orig_node == dest_node:
            raise ValueError(f"Origin {origin.id!r} and destination {destination.id!r} snapped to the same node.")

        pen_cache: dict[tuple[Any, Any, Any], tuple[float, float]] = {}
        route_rng: np.random.Generator | None = None
        if self.use_turn_and_signal_penalties and weight == "travel_time":
            if self.cost_config.stochastic:
                if rng is not None:
                    route_seed = int(rng.integers(0, 2**31 - 1))
                else:
                    h = hashlib.sha256(f"{region.name}|{origin.id}|{destination.id}".encode()).digest()
                    route_seed = int.from_bytes(h[:4], "little")
                route_rng = np.random.default_rng(route_seed)
            node_path, pen_cache = self._shortest_path_with_penalties(G, orig_node, dest_node, route_rng=route_rng)
        else:
            node_path = nx.shortest_path(G, orig_node, dest_node, weight=weight)
        coords = [(float(G.nodes[n]["y"]), float(G.nodes[n]["x"])) for n in node_path]

        raw_edges: list[dict[str, Any]] = []
        lengths: list[float] = []
        entry_bearings: list[float] = []
        exit_bearings: list[float] = []

        for u, v in zip(node_path[:-1], node_path[1:]):
            edge_dict = G.get_edge_data(u, v)
            best_edge = min(edge_dict.values(), key=lambda d: float(d.get(weight, d.get("length", 1e9))))
            length_m = max(1.0, float(best_edge.get("length", 10.0)))
            lat_u, lon_u = float(G.nodes[u]["y"]), float(G.nodes[u]["x"])
            lat_v, lon_v = float(G.nodes[v]["y"]), float(G.nodes[v]["x"])
            b_in, b_out = _edge_entry_exit_bearings(lat_u, lon_u, lat_v, lon_v, best_edge.get("geometry"))
            raw_edges.append(best_edge)
            lengths.append(length_m)
            entry_bearings.append(b_in)
            exit_bearings.append(b_out)

        node_elevs = self.elevation_provider.get_elevations(coords)
        struct_flags = [
            bool(e.get("tunnel")) or (bool(e.get("bridge")) and lengths[idx] >= 120.0)
            for idx, e in enumerate(raw_edges)
        ]
        hw_types = [normalize_highway_type(e.get("highway")) for e in raw_edges]
        smooth_elevs, grades_pct = compute_smoothed_grades(
            np.asarray(lengths, dtype=float), node_elevs, structure_flags=struct_flags, highway_types=hw_types
        )

        segments: list[RouteSegment] = []
        total_dist = 0.0
        est_time = 0.0
        for i, (u, v) in enumerate(zip(node_path[:-1], node_path[1:])):
            data = raw_edges[i]
            hw = normalize_highway_type(data.get("highway"))
            spd = float(data.get("speed_mps") or parse_maxspeed_mps(data.get("maxspeed"), hw))
            length_m = lengths[i]
            total_dist += length_m
            est_time += length_m / max(spd, 1.0)

            end_node_hw = str(G.nodes[v].get("highway", "")).lower()
            has_signal = "traffic_signals" in end_node_hw
            has_stop_sign = "stop" in end_node_hw
            sig_pen_s = 0.0
            turn_pen_s = 0.0
            if i + 1 < len(entry_bearings):
                signed_turn = _signed_turn_deg(exit_bearings[i], entry_bearings[i + 1])
                turn_angle = abs(signed_turn)
                next_hw = normalize_highway_type(raw_edges[i + 1].get("highway"))
                nxt_node = node_path[i + 2]
                cached_p = pen_cache.get((u, v, nxt_node))
                if cached_p is not None:
                    sig_pen_s, turn_pen_s = cached_p
                else:
                    sig_pen_s, turn_pen_s = _turn_and_signal_penalty_components(
                        signed_turn, has_signal, has_stop_sign, hw, next_hw, self.cost_config, rng=route_rng
                    )
                est_time += sig_pen_s + turn_pen_s
            else:
                signed_turn = 0.0
                turn_angle = 0.0

            name_raw = data.get("name", "")
            road_name = str(name_raw[0]) if isinstance(name_raw, list) and name_raw else str(name_raw or "")

            geom = data.get("geometry")
            if geom is not None and hasattr(geom, "coords"):
                # Shapely LineString stores (lon, lat); convert to (lat, lon)
                seg_geom = [(round(float(y), 6), round(float(x), 6)) for x, y in geom.coords]
            else:
                seg_geom = [
                    (round(coords[i][0], 6), round(coords[i][1], 6)),
                    (round(coords[i + 1][0], 6), round(coords[i + 1][1], 6)),
                ]

            segments.append(
                RouteSegment(
                    length_m=length_m,
                    speed_limit_mps=spd,
                    highway_type=hw,
                    grade_pct=float(grades_pct[i]),
                    start_elevation_m=float(smooth_elevs[i]),
                    end_elevation_m=float(smooth_elevs[i + 1]),
                    has_signal=has_signal,
                    has_stop_sign=has_stop_sign,
                    turn_angle_deg=round(turn_angle, 2),
                    signed_turn_deg=round(signed_turn, 2),
                    routing_signal_penalty_s=round(sig_pen_s, 2),
                    routing_turn_penalty_s=round(turn_pen_s, 2),
                    road_name=road_name,
                    start_lat=coords[i][0],
                    start_lon=coords[i][1],
                    end_lat=coords[i + 1][0],
                    end_lon=coords[i + 1][1],
                    geometry=seg_geom,
                )
            )

        route = Route(
            origin_id=origin.id,
            destination_id=destination.id,
            region=region.name,
            provider=self.provider_name,
            total_distance_m=round(total_dist, 2),
            estimated_duration_s=round(est_time, 2),
            segments=segments,
        )
        if cache_key is not None:
            self._route_cache[cache_key] = route
        return route


def decode_polyline6(encoded: str) -> list[tuple[float, float]]:
    """Decode a Valhalla 6-decimal-place encoded polyline into [(lat, lon), ...]."""
    coords: list[tuple[float, float]] = []
    idx = 0
    n = len(encoded)
    lat = 0
    lon = 0
    while idx < n:
        shift = 0
        result = 0
        while True:
            b = ord(encoded[idx]) - 63
            idx += 1
            result |= (b & 0x1F) << shift
            shift += 5
            if b < 0x20:
                break
        lat += ~(result >> 1) if (result & 1) else (result >> 1)

        shift = 0
        result = 0
        while True:
            b = ord(encoded[idx]) - 63
            idx += 1
            result |= (b & 0x1F) << shift
            shift += 5
            if b < 0x20:
                break
        lon += ~(result >> 1) if (result & 1) else (result >> 1)
        coords.append((lat * 1e-6, lon * 1e-6))
    return coords


def _map_valhalla_road_class(road_class: str | None, use: str | None = None) -> str:
    """Map Valhalla edge `road_class` and `use` into canonical OSM highway tags."""
    rc = (road_class or "unclassified").lower()
    u = (use or "").lower()
    if u in ("ramp", "turn_channel"):
        if rc == "motorway":
            return "motorway_link"
        if rc == "trunk":
            return "trunk_link"
        if rc == "primary":
            return "primary_link"
    mapping = {
        "motorway": "motorway",
        "trunk": "trunk",
        "primary": "primary",
        "secondary": "secondary",
        "tertiary": "tertiary",
        "unclassified": "unclassified",
        "residential": "residential",
        "service_other": "service",
    }
    return mapping.get(rc, "unclassified")


def _subsample_coords(pts: list[tuple[float, float]], max_pts: int = 12) -> list[tuple[float, float]]:
    if len(pts) <= max_pts:
        return [(round(lat, 6), round(lon, 6)) for lat, lon in pts]
    step = max(1, (len(pts) - 1) // (max_pts - 1))
    out = [(round(pts[i][0], 6), round(pts[i][1], 6)) for i in range(0, len(pts) - 1, step)]
    out.append((round(pts[-1][0], 6), round(pts[-1][1], 6)))
    return out


class ValhallaRouteProvider(RouteProvider):
    """Valhalla HTTP routing client (MIT) for metro commutes and multi-state road trips.

    Calls a public or local Valhalla server (`/route`, `/trace_attributes`, `/height`)
    and translates the road network edges, curved geometry, posted speed limits,
    traffic signals, turn angles, and DEM elevation profiles into the exact same
    `Route` model used by `OSMnxRouteProvider`. Results are cached locally as JSON.
    """

    provider_name: str = "valhalla"
    DEFAULT_PUBLIC_URL: str = "https://valhalla1.openstreetmap.de"

    def __init__(
        self,
        base_url: str = DEFAULT_PUBLIC_URL,
        cache_dir: Path | str = "cache",
        elevation_provider: ElevationProvider | None = None,
        use_valhalla_height: bool = True,
        timeout_s: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.cache_dir = Path(cache_dir) / "valhalla"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.elevation_provider = elevation_provider or MetroDetroitTerrainProvider()
        self.use_valhalla_height = use_valhalla_height
        self.timeout_s = timeout_s
        self._headers = {
            "Content-Type": "application/json",
            "User-Agent": "drivecycle-gen/0.4",
        }
        self._route_cache: dict[str, Route] = {}

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        resp = requests.post(
            f"{self.base_url}{path}",
            json=payload,
            headers=self._headers,
            timeout=self.timeout_s,
        )
        resp.raise_for_status()
        return resp.json()

    def _query_elevations(
        self,
        encoded_shape: str,
        cum_dist_m: np.ndarray,
        node_coords: list[tuple[float, float]],
        total_km: float,
    ) -> np.ndarray:
        """Query Valhalla `/height` DEM elevations along the route, with fallback."""
        if self.use_valhalla_height:
            try:
                resample_m = 100 if total_km < 50.0 else (250 if total_km < 150.0 else 500)
                h_resp = self._post(
                    "/height",
                    {
                        "encoded_polyline": encoded_shape,
                        "range": True,
                        "resample_distance": resample_m,
                    },
                )
                rh = h_resp.get("range_height") or []
                valid = [(float(d), float(e)) for d, e in rh if d is not None and e is not None]
                if len(valid) >= 2:
                    d_arr = np.array([p[0] for p in valid], dtype=float)
                    e_arr = np.array([p[1] for p in valid], dtype=float)
                    return np.interp(cum_dist_m, d_arr, e_arr)
            except Exception:
                pass
        return self.elevation_provider.get_elevations(node_coords)

    def route(
        self,
        origin: GeoPoint,
        destination: GeoPoint,
        region: RegionSpec,
        weight: str = "travel_time",
        rng: np.random.Generator | None = None,
    ) -> Route:
        key = hashlib.sha256(
            f"v5|{origin.lat:.5f},{origin.lon:.5f}->{destination.lat:.5f},{destination.lon:.5f}".encode()
        ).hexdigest()[:16]
        if key in self._route_cache:
            return self._route_cache[key]
        cache_file = self.cache_dir / f"route_{key}.json"
        if cache_file.exists():
            route = Route.model_validate_json(cache_file.read_text())
            self._route_cache[key] = route
            return route

        req = {
            "locations": [
                {"lat": origin.lat, "lon": origin.lon},
                {"lat": destination.lat, "lon": destination.lon},
            ],
            "costing": "auto",
            "units": "kilometers",
            "directions_options": {"units": "kilometers"},
        }
        trip_resp = self._post("/route", req)
        leg = trip_resp["trip"]["legs"][0]
        encoded_shape: str = leg["shape"]
        shape_pts = decode_polyline6(encoded_shape)
        if len(shape_pts) < 2:
            raise ValueError(f"Valhalla returned degenerate shape for {origin.id}->{destination.id}")

        total_km = float(leg.get("summary", {}).get("length", 0.0))

        # Fetch true OSM edge attributes (posted speed limits, road classes, traffic signals)
        edges: list[dict[str, Any]] = []
        try:
            ta_resp = self._post(
                "/trace_attributes",
                {
                    "encoded_polyline": encoded_shape,
                    "shape_match": "edge_walk",
                    "costing": "auto",
                    "filters": {
                        "attributes": [
                            "edge.names",
                            "edge.length",
                            "edge.speed",
                            "edge.speed_limit",
                            "edge.road_class",
                            "edge.use",
                            "edge.tunnel",
                            "edge.bridge",
                            "edge.begin_shape_index",
                            "edge.end_shape_index",
                            "node.type",
                            "node.traffic_signal",
                        ],
                        "action": "include",
                    },
                },
            )
            edges = ta_resp.get("edges") or []
        except Exception:
            edges = []

        raw_segs: list[dict[str, Any]] = []
        n_shape = len(shape_pts)

        if edges:
            for e in edges:
                i0 = max(0, min(n_shape - 2, int(e.get("begin_shape_index", 0))))
                i1 = max(i0 + 1, min(n_shape - 1, int(e.get("end_shape_index", i0 + 1))))
                pts = shape_pts[i0 : i1 + 1]
                length_m = max(1.0, float(e.get("length", 0.0)) * 1000.0)
                hw = _map_valhalla_road_class(e.get("road_class"), e.get("use"))
                sl_kph = e.get("speed_limit")
                spd_kph = e.get("speed")
                if sl_kph is not None and float(sl_kph) > 0:
                    spd_mps = float(sl_kph) * KPH_TO_MPS
                elif spd_kph is not None and float(spd_kph) > 0:
                    spd_mps = float(spd_kph) * KPH_TO_MPS
                else:
                    spd_mps = DEFAULT_SPEED_MPH.get(hw, 35.0) * MPH_TO_MPS
                spd_mps = float(np.clip(spd_mps, 4.5, 36.0))
                end_node = e.get("end_node") or {}
                has_signal = bool(end_node.get("traffic_signal", False))
                names = e.get("names") or []
                road_name = str(names[0]) if names else hw
                raw_segs.append(
                    {
                        "pts": pts,
                        "length_m": length_m,
                        "speed_mps": spd_mps,
                        "highway": hw,
                        "has_signal": has_signal,
                        "road_name": road_name,
                        "is_structure": bool(e.get("tunnel")) or (bool(e.get("bridge")) and length_m >= 120.0),
                    }
                )
        else:
            # Graceful fallback to maneuvers if trace_attributes is unavailable
            for m in leg.get("maneuvers", []):
                length_m = float(m.get("length", 0.0)) * 1000.0
                if length_m < 1.0:
                    continue
                i0 = max(0, min(n_shape - 2, int(m.get("begin_shape_index", 0))))
                i1 = max(i0 + 1, min(n_shape - 1, int(m.get("end_shape_index", i0 + 1))))
                pts = shape_pts[i0 : i1 + 1]
                dur_s = max(1.0, float(m.get("time", 1.0)))
                spd_mps = float(np.clip(length_m / dur_s, 4.5, 34.0))
                hw = "motorway" if spd_mps >= 25.0 else ("primary" if spd_mps >= 15.0 else "secondary")
                names = m.get("street_names") or []
                raw_segs.append(
                    {
                        "pts": pts,
                        "length_m": length_m,
                        "speed_mps": spd_mps,
                        "highway": hw,
                        "has_signal": False,
                        "road_name": ", ".join(names) if names else hw,
                    }
                )

        if not raw_segs:
            raise ValueError(f"Valhalla produced zero segments for {origin.id}->{destination.id}")

        lengths = np.array([s["length_m"] for s in raw_segs], dtype=float)
        cum_dist = np.concatenate([[0.0], np.cumsum(lengths)])
        node_coords = [raw_segs[0]["pts"][0]] + [s["pts"][-1] for s in raw_segs]

        raw_elevs = self._query_elevations(encoded_shape, cum_dist, node_coords, total_km=max(total_km, float(cum_dist[-1]) / 1000.0))
        struct_flags = [bool(s.get("is_structure", False)) for s in raw_segs]
        hw_types = [str(s["highway"]) for s in raw_segs]
        smooth_elevs, grades_pct = compute_smoothed_grades(
            lengths, raw_elevs, structure_flags=struct_flags, highway_types=hw_types
        )

        # Compute local entry/exit bearings for signed turn angles between consecutive edges
        entry_bearings: list[float] = []
        exit_bearings: list[float] = []
        for s in raw_segs:
            pts = s["pts"]
            if len(pts) >= 2:
                entry_bearings.append(_bearing_deg(pts[0][0], pts[0][1], pts[1][0], pts[1][1]))
                exit_bearings.append(_bearing_deg(pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1]))
            else:
                entry_bearings.append(0.0)
                exit_bearings.append(0.0)

        segments: list[RouteSegment] = []
        total_dist = 0.0
        total_time = 0.0
        for i, s in enumerate(raw_segs):
            length_m = float(s["length_m"])
            spd = float(s["speed_mps"])
            total_dist += length_m
            total_time += length_m / max(spd, 1.0)
            if i + 1 < len(entry_bearings):
                signed_turn = _signed_turn_deg(exit_bearings[i], entry_bearings[i + 1])
                turn_angle = abs(signed_turn)
            else:
                signed_turn = 0.0
                turn_angle = 0.0
            pts = s["pts"]
            segments.append(
                RouteSegment(
                    length_m=round(length_m, 2),
                    speed_limit_mps=round(spd, 3),
                    highway_type=str(s["highway"]),
                    grade_pct=round(float(grades_pct[i]), 3),
                    start_elevation_m=round(float(smooth_elevs[i]), 2),
                    end_elevation_m=round(float(smooth_elevs[i + 1]), 2),
                    has_signal=bool(s["has_signal"]),
                    has_stop_sign=False,
                    turn_angle_deg=round(turn_angle, 2),
                    signed_turn_deg=round(signed_turn, 2),
                    road_name=str(s["road_name"]),
                    start_lat=round(pts[0][0], 6),
                    start_lon=round(pts[0][1], 6),
                    end_lat=round(pts[-1][0], 6),
                    end_lon=round(pts[-1][1], 6),
                    geometry=_subsample_coords(pts, max_pts=12),
                )
            )

        route = Route(
            origin_id=origin.id,
            destination_id=destination.id,
            region=region.name,
            provider=self.provider_name,
            total_distance_m=round(total_dist, 2),
            estimated_duration_s=round(total_time, 2),
            segments=segments,
        )
        cache_file.write_text(route.model_dump_json(indent=2))
        self._route_cache[key] = route
        return route
