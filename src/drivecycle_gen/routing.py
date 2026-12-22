"""Local OpenStreetMap routing engine with stochastic signal/turn penalties and corridor graphs."""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import os
import re
import threading
import time
import warnings
import zlib
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import requests

from drivecycle_gen.elevation import (
    ElevationProvider,
    MetroDetroitTerrainProvider,
    OpenTopoDataProvider,
    compute_smoothed_grades,
    lookup_substitute,
    reset_lookup_substitute,
)
from drivecycle_gen.cachefile import read_json_cache, write_json_cache
from drivecycle_gen.models import GeoPoint, RegionSpec, Route, RouteSegment, RoutingCostConfig
from drivecycle_gen.progress import check_active_cancelled, sleep_or_cancel
from drivecycle_gen.station_lists import covers, in_countries, in_europe
from drivecycle_gen.weather import climate_reference_elevation_m

_OSMNX_LOCK = threading.Lock()

MPH_TO_MPS = 0.44704
KPH_TO_MPS = 1.0 / 3.6

# Realistic US default speed limits (mph) by OSM highway class when maxspeed is absent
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


class NoRouteError(ValueError):
    """The two points cannot be joined by road in the street network that was searched."""


class MapDownloadError(RuntimeError):
    """The street map of an area could not be downloaded: no OpenStreetMap server gave it."""


class _NoLongWaits:
    """Stands in for `time` inside OSMnx's downloader while a street map is fetched.

    A server that answers "busy" (429, 502, 504) makes OSMnx sleep 55 s and ask the same server again, for as
    long as it keeps saying so, and nothing can cancel that sleep. Here such a wait ends the attempt, so the
    next server is asked instead.
    """

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)

    @staticmethod
    def sleep(seconds: float) -> None:
        if seconds >= 30.0:
            raise MapDownloadError("the server is busy")
        time.sleep(seconds)


# A posted limit outside this range is a tagging mistake ("0", "999") rather than a road rule
_MAXSPEED_MIN_MPS = 5.0 * KPH_TO_MPS
_MAXSPEED_MAX_MPS = 160.0 * KPH_TO_MPS
_MAXSPEED_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(mph|km/h|kmh|kph|knots)?")
_MAXSPEED_UNIT_MPS = {"mph": MPH_TO_MPS, "knots": 0.514444}


def _maxspeed_value_mps(raw: Any) -> float | None:
    """One OSM maxspeed value in m/s, or None when it is not a usable number ("walk", "none", "0", True)."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        mps = float(raw) * KPH_TO_MPS
    elif isinstance(raw, str):
        m = _MAXSPEED_RE.fullmatch(raw.strip().lower())
        if m is None:
            return None
        mps = float(m.group(1)) * _MAXSPEED_UNIT_MPS.get(m.group(2) or "", KPH_TO_MPS)
    else:
        return None
    return mps if _MAXSPEED_MIN_MPS <= mps <= _MAXSPEED_MAX_MPS else None


def parse_maxspeed_mps(raw: Any, highway_type: str) -> float:
    """Parse OSM maxspeed tag into m/s, falling back to road-class defaults.

    Takes the first usable value of a list or of a "30;50" tag. Anything that is not a plain speed in a
    sane range (words, country codes, zero, negative or absurd numbers) gets the road-class default.
    """
    values = raw if isinstance(raw, (list, tuple)) else [raw]
    for value in values:
        for part in re.split(r"[;,|]", value) if isinstance(value, str) else [value]:
            mps = _maxspeed_value_mps(part)
            if mps is not None:
                return mps
    mph = DEFAULT_SPEED_MPH.get(highway_type, 35.0)
    return mph * MPH_TO_MPS


def normalize_highway_type(raw: Any) -> str:
    if isinstance(raw, list) and raw:
        return str(raw[0])
    return str(raw) if raw else "unclassified"


def _is_osm_flag(raw: Any) -> bool:
    """Return True if an OSM boolean-like edge tag (`tunnel`, `bridge`) is active."""
    if raw is None or raw is False:
        return False
    if raw is True:
        return True
    if isinstance(raw, list):
        return any(_is_osm_flag(item) for item in raw)
    s = str(raw).strip().lower()
    return s not in ("", "no", "false", "0", "none", "nan")


_BRIDGE_NAME_RE = re.compile(r"(?:^|[\s\-\u2013])(?:bridge|viaduct|overpass|causeway|skyway)$")
_TUNNEL_NAME_RE = re.compile(r"(?:^|[\s\-\u2013])(?:tunnel|bore)$")
_NAME_TRAILER_RE = re.compile(
    r"\s+(?:north|south|east|west|northbound|southbound|eastbound|westbound|nb|sb|eb|wb"
    r"|upper level|lower level|upper deck|lower deck)$"
)


def _structure_from_road_name(raw_name: Any) -> tuple[bool, bool]:
    """Return `(is_tunnel, is_bridge)` judged from a road name alone.

    Only a name that ends in the structure word counts ("Ambassador Bridge", "Detroit-Windsor Tunnel",
    "Caldecott Tunnel Fourth Bore"). Streets merely named after one ("Bridge Street", "Tunnel Road") and
    words that contain it ("Cambridge", "Woodbridge", "Arboretum") are ordinary roads.
    """
    if isinstance(raw_name, (list, tuple)):
        names = [str(n) for n in raw_name]
    else:
        names = re.split(r"[;/]", str(raw_name or ""))
    is_tunnel = False
    is_bridge = False
    for nm in names:
        cleaned = re.sub(r"\s*\([^)]*\)\s*$", "", nm.strip().lower())
        cleaned = _NAME_TRAILER_RE.sub("", cleaned).strip()
        if not cleaned:
            continue
        is_tunnel = is_tunnel or bool(_TUNNEL_NAME_RE.search(cleaned))
        is_bridge = is_bridge or bool(_BRIDGE_NAME_RE.search(cleaned))
    return is_tunnel, is_bridge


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


def _segment_bearings(seg: RouteSegment) -> tuple[float, float]:
    """(entry, exit) bearing of a route segment, from its polyline when it has one."""
    pts = seg.geometry if len(seg.geometry) >= 2 else [(seg.start_lat, seg.start_lon), (seg.end_lat, seg.end_lon)]
    return (
        _bearing_deg(pts[0][0], pts[0][1], pts[1][0], pts[1][1]),
        _bearing_deg(pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1]),
    )


def _region_extent_km(region: RegionSpec) -> tuple[float, float]:
    """(east-west, north-south) size of a region's bounding box in km, at its middle latitude."""
    mid_lat = 0.5 * (region.north + region.south)
    width_km = abs(region.east - region.west) * 111.32 * max(0.05, math.cos(math.radians(mid_lat)))
    height_km = abs(region.north - region.south) * 111.13
    return width_km, height_km


_STOP_SIGN_RE = re.compile(r"(?<![a-z_])stop(?![a-z_])")


def _node_is_stop_sign(node_highway: Any) -> bool:
    """True for an OSM node tagged `highway=stop`. `bus_stop` and `stop_position` are not stop signs."""
    return bool(_STOP_SIGN_RE.search(str(node_highway or "").lower()))


def _ends_at_stop_sign(edge: dict[str, Any], end_node_highway: Any) -> bool:
    """Whether a driver who reaches the end of this piece of street has a stop sign there, and no traffic light."""
    if "traffic_signals" in str(end_node_highway or "").lower():
        return False
    return bool(edge.get("stop_sign")) or _node_is_stop_sign(end_node_highway)


def _place_stop_signs(G: nx.MultiDiGraph, signs: list[tuple[float, float, str]]) -> int:
    """Mark the pieces of street that end at one of these stop signs (lat, lon, direction tag); returns how many.

    On the map a stop sign is a point of the street a few metres before the crossing. The street graph only keeps
    crossings, so nine signs in ten were lost. The point is still there in the shape of the street. It counts for
    the driver whose way ends at the crossing next to it and, where the map says which way the sign faces, only
    if that agrees: on 213 real passes of a sign that faced the other way, no car slowed below 10 mph.
    """
    facing = {(round(lon, 7), round(lat, 7)): direction for lat, lon, direction in signs}
    placed = 0
    for _, _, data in G.edges(data=True):
        geom = data.get("geometry")
        if geom is None or not hasattr(geom, "coords"):
            continue
        pts = [(float(x), float(y)) for x, y in geom.coords]
        found = [(k, facing[key]) for k in range(1, len(pts) - 1) if (key := (round(pts[k][0], 7), round(pts[k][1], 7))) in facing]
        if not found:
            continue
        done_m = [0.0]
        for a, b in zip(pts[:-1], pts[1:]):
            done_m.append(done_m[-1] + _haversine_m(a[1], a[0], b[1], b[0]))
        for k, direction in found:
            if done_m[k] <= 0.5 * done_m[-1]:
                continue  # it stands at the start of this piece, for drivers who come the other way
            backwards = data.get("reversed")
            if direction in ("forward", "backward") and isinstance(backwards, bool) and (direction == "backward") != backwards:
                continue
            data["stop_sign"] = True
            placed += 1
            break
    return placed


# A waypoint further than this from every road of a region's street graph is outside the region
_MAX_SNAP_DISTANCE_M = 25_000.0
_ROUTE_WEIGHTS = ("travel_time", "length")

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


def _route_elevations(
    provider: ElevationProvider, coords: list[tuple[float, float]], region: RegionSpec
) -> tuple[np.ndarray, str | None]:
    """Node elevations for a route, and what stood in for real data if the service did not answer (or None).

    Tells a DEM provider the region's altitude in case it must substitute terrain.
    """
    reset_lookup_substitute()
    if isinstance(provider, (OpenTopoDataProvider, MetroDetroitTerrainProvider)):
        elevs = provider.get_elevations(coords, reference_elevation_m=region.reference_elevation_m)
    else:
        elevs = provider.get_elevations(coords)
    return elevs, lookup_substitute()


def _largest_connected_part(G: nx.MultiDiGraph) -> nx.MultiDiGraph:
    """The part of a street graph where every point can be reached from every other.

    The edge of a downloaded box cuts roads off: some can then only be left, or only be reached. A home placed
    next to one had no way back, and the whole fleet failed with "No drivable route".
    """
    if len(G.nodes) <= 100:
        return G
    scc = max(nx.strongly_connected_components(G), key=len)
    return G if len(scc) == len(G.nodes) else G.subgraph(scc).copy()


class RouteProvider(ABC):
    """Abstract interface for map-based routing engines."""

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

    def route_through(
        self,
        waypoints: list[GeoPoint],
        region: RegionSpec,
        weight: str = "travel_time",
        rng: np.random.Generator | None = None,
    ) -> Route:
        """Compute a single continuous Route passing through an ordered sequence of waypoints."""
        if len(waypoints) < 2:
            raise ValueError("route_through requires at least 2 waypoints")
        if len(waypoints) == 2:
            return self.route(waypoints[0], waypoints[1], region, weight=weight, rng=rng)
        all_segs: list[RouteSegment] = []
        elev_substitute: str | None = None
        total_dist = 0.0
        est_dur = 0.0
        for a, b in zip(waypoints[:-1], waypoints[1:]):
            try:
                sub = self.route(a, b, region, weight=weight, rng=rng)
            except ValueError as exc:
                if "snapped to the same node" in str(exc):
                    continue
                raise
            if all_segs and sub.segments:
                # The turn made at the via-point itself. Each leg is routed on its own and ends with no
                # turn, so an out-and-back used to reverse direction at full speed.
                signed = _signed_turn_deg(_segment_bearings(all_segs[-1])[1], _segment_bearings(sub.segments[0])[0])
                all_segs[-1] = all_segs[-1].model_copy(
                    update={"turn_angle_deg": round(abs(signed), 2), "signed_turn_deg": round(signed, 2)}
                )
            all_segs.extend(sub.segments)
            elev_substitute = elev_substitute or sub.elevation_substitute
            total_dist += sub.total_distance_m
            est_dur += sub.estimated_duration_s
        if not all_segs:
            raise ValueError(f"All waypoints between {waypoints[0].id!r} and {waypoints[-1].id!r} snapped to the same node.")
        return Route(
            origin_id=waypoints[0].id,
            destination_id=waypoints[-1].id,
            region=region.name,
            provider=self.provider_name,
            total_distance_m=round(total_dist, 2),
            estimated_duration_s=round(est_dur, 2),
            segments=all_segs,
            elevation_substitute=elev_substitute,
        )


def fetch_osrm_table(
    base_url: str, sources: list[tuple[float, float]], destinations: list[tuple[float, float]], cache_dir: Path | str
) -> dict[str, Any] | None:
    """Road distances (m) and times (s) from every source to every destination; None when OSRM does not answer."""
    n_src, n_dst = len(sources), len(destinations)
    coords = ";".join(f"{lon:.5f},{lat:.5f}" for lat, lon in [*sources, *destinations])
    key = hashlib.sha256(f"{base_url}|{n_src}|{coords}".encode()).hexdigest()[:20]
    cache_file = Path(cache_dir) / "osrm" / f"table_{key}.json"
    table = read_json_cache(cache_file)
    if isinstance(table, dict):
        return table
    params = {
        "annotations": "duration,distance",
        "sources": ";".join(str(i) for i in range(n_src)),
        "destinations": ";".join(str(n_src + i) for i in range(n_dst)),
    }
    for wait_s in (0.0, 2.0):
        try:
            if wait_s:
                sleep_or_cancel(wait_s)
            resp = requests.get(f"{base_url}/table/v1/driving/{coords}", params=params, timeout=(3.0, 15.0))
            table = resp.json() if resp.ok else None
        except (requests.RequestException, ValueError):
            return None
        if resp.status_code not in (429, 502, 503, 504):
            break
    if not (
        isinstance(table, dict)
        and table.get("code") == "Ok"
        and all(len(table.get(k) or []) == n_src for k in ("distances", "durations"))
        and len(table.get("destinations") or []) == n_dst
    ):
        return None
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        write_json_cache(cache_file, table)
    except OSError:
        pass
    return table


class CachedRouteProvider(RouteProvider):
    """Lightweight, pickleable RouteProvider backed by pre-routed (origin_id, dest_id) pairs.

    Used by multi-core fleet simulation so worker processes never serialize large OSMnx graphs
    or duplicate OSRM network requests.
    """

    def __init__(self, routes: dict[tuple[str, str], Route], provider_name: str = "cached") -> None:
        self.routes = routes
        self.provider_name = provider_name

    def route(
        self,
        origin: GeoPoint,
        destination: GeoPoint,
        region: RegionSpec,
        weight: str = "travel_time",
        rng: np.random.Generator | None = None,
    ) -> Route:
        rt = self.routes.get((origin.id, destination.id))
        if rt is None:
            raise KeyError(f"Route ({origin.id!r} -> {destination.id!r}) not found in precomputed fleet cache")
        return rt


class OSMnxRouteProvider(RouteProvider):
    """Local OpenStreetMap routing backed by cached OSMnx GraphML files.

    Automatically selects:
    - Full `drive` street network download for compact metro boxes (<= 0.75 deg lat x 0.90 deg lon).
    - Compact **Corridor Graph** (highway backbone + local `drive` streets around each anchor)
      for multi-state and mountain interstate corridors so graphs stay small and fast offline.
    """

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
        self._adj_cache: dict[int, tuple[dict[Any, tuple[float, float, bool]], dict[Any, list[tuple[Any, float, str, float, float, bool]]]]] = {}
        self._vmax_cache: dict[int, float] = {}
        self._route_cache: dict[tuple[str, str, str, str], Route] = {}
        if graph is not None:
            self._graphs["__injected__"] = graph

    def graph_path(self, region: RegionSpec) -> Path:
        return self.cache_dir / f"{region.name}.graphml"

    @staticmethod
    def _is_corridor_region(region: RegionSpec) -> bool:
        # Measured on the ground, not in degrees: a degree of longitude is 74 km at Detroit and 57 km at
        # Stockholm, where a 50 km request used to be handed the major-roads-only graph
        width_km, height_km = _region_extent_km(region)
        return height_km > 83.0 or width_km > 74.0

    OVERPASS_MIRRORS: tuple[str, ...] = (
        "https://overpass-api.de/api",
        "https://overpass.kumi.systems/api",
        "https://overpass.private.coffee/api",
        "https://maps.mail.ru/osm/tools/overpass/api",
    )

    def _run_with_overpass_mirrors(self, fn: Any, single_tile: bool = False) -> Any:
        """Execute an OSMnx download function, failing over across public Overpass mirrors."""
        import osmnx as ox

        with _OSMNX_LOCK:
            check_active_cancelled()
            last_exc: Exception | None = None
            orig_url = ox.settings.overpass_url
            orig_timeout = ox.settings.requests_timeout
            orig_area = ox.settings.max_query_area_size
            orig_rl = ox.settings.overpass_rate_limit
            orig_cache = ox.settings.cache_folder
            downloader = getattr(ox, "_overpass", None)
            orig_time = getattr(downloader, "time", None)
            try:
                if orig_time is not None:
                    downloader.time = _NoLongWaits()
                # OSMnx keeps its own copy of every Overpass answer; put it with the rest of this
                # provider's cache instead of ./cache in whatever directory the program was started from
                ox.settings.cache_folder = str(self.cache_dir)
                ox.settings.requests_timeout = 20
                ox.settings.overpass_rate_limit = False
                if single_tile:
                    ox.settings.max_query_area_size = 500_000_000_000
                for mirror in self.OVERPASS_MIRRORS:
                    check_active_cancelled()
                    ox.settings.overpass_url = mirror
                    try:
                        return fn(ox)
                    except Exception as exc:
                        last_exc = exc
                        continue
            finally:
                if orig_time is not None:
                    downloader.time = orig_time
                ox.settings.overpass_url = orig_url
                ox.settings.requests_timeout = orig_timeout
                ox.settings.max_query_area_size = orig_area
                ox.settings.overpass_rate_limit = orig_rl
                ox.settings.cache_folder = orig_cache
            assert last_exc is not None
            raise MapDownloadError(
                f"The street map of this area could not be downloaded: none of the {len(self.OVERPASS_MIRRORS)} OpenStreetMap "
                f"servers gave it (the last one: {type(last_exc).__name__}: {str(last_exc)[:160]})."
            ) from last_exc

    def _download_corridor_graph(self, region: RegionSpec) -> nx.MultiDiGraph:
        """Build a compact interstate corridor graph in a single Overpass query."""
        bbox = (region.west, region.south, region.east, region.north)
        width_km, height_km = _region_extent_km(region)
        wide = width_km > 213.0 or height_km > 222.0
        hwy_filter = (
            '["highway"~"motorway|motorway_link|trunk|trunk_link"]'
            if wide
            else '["highway"~"motorway|motorway_link|trunk|trunk_link|primary|primary_link|secondary|secondary_link"]'
        )
        G = self._run_with_overpass_mirrors(
            lambda ox: ox.graph_from_bbox(bbox=bbox, custom_filter=hwy_filter, simplify=True, retain_all=True),
            single_tile=True,
        )
        return G

    def _stop_signs(self, region: RegionSpec, force_download: bool = False) -> list[tuple[float, float, str]]:
        """The stop signs of a region (lat, lon, direction tag), kept in a small file next to its street graph.

        Without them the streets can still be driven, so a map server that does not answer is no error: the signs are
        asked for again the next time the program starts.
        """
        path = self.cache_dir / f"{region.name}_stop_signs.json"
        kept = None if force_download else read_json_cache(path)
        if isinstance(kept, list):
            return [(float(lat), float(lon), str(direction)) for lat, lon, direction in kept]

        def download(ox: Any) -> list[tuple[float, float, str]]:
            try:
                found = ox.features_from_bbox((region.west, region.south, region.east, region.north), {"highway": "stop"})
            except ox._errors.InsufficientResponseError as exc:
                if "No matching features" in str(exc):
                    return []
                raise  # a server that is busy or broken gives the same kind of error
            facing = found["direction"] if "direction" in found.columns else [None] * len(found)
            return [
                (float(p.y), float(p.x), d if d in ("forward", "backward") else "")
                for p, d in zip(found.geometry, facing)
                if p.geom_type == "Point"
            ]

        try:
            signs = self._run_with_overpass_mirrors(download)
        except MapDownloadError:
            return []
        write_json_cache(path, signs)
        return signs

    def ensure_graph(self, region: RegionSpec, force_download: bool = False) -> nx.MultiDiGraph:
        """Load cached GraphML for a region, downloading from OpenStreetMap if absent."""
        if "__injected__" in self._graphs:
            return self._graphs["__injected__"]
        if region.name in self._graphs and not force_download:
            return self._graphs[region.name]

        import osmnx as ox

        path = self.graph_path(region)
        G = None
        if path.exists() and not force_download:
            try:
                G = ox.load_graphml(path)
            except Exception as exc:
                # A street-graph file cut short by an interrupted download would fail on every later run
                warnings.warn(
                    f"The cached street graph {path} could not be read ({type(exc).__name__}); downloading it again.",
                    UserWarning,
                    stacklevel=2,
                )
                path.unlink(missing_ok=True)
        if G is None:
            if self._is_corridor_region(region):
                G = self._download_corridor_graph(region)
            else:
                # OSMnx v2 bbox convention: (left/west, bottom/south, right/east, top/north)
                bbox = (region.west, region.south, region.east, region.north)
                G = self._run_with_overpass_mirrors(
                    lambda o: o.graph_from_bbox(bbox=bbox, network_type="drive", simplify=True)
                )
            G = self._enrich_graph_speeds(_largest_connected_part(G))
            # Saved under a temporary name first: the file gets its real name only once it is complete
            part_path = path.with_name(path.name + ".part")
            ox.save_graphml(G, part_path)
            os.replace(part_path, path)

        # Not only before saving: street graphs cached by earlier versions were not trimmed
        G = _largest_connected_part(G)
        if not self._has_travel_times(G):
            G = self._enrich_graph_speeds(G)
        if not self._is_corridor_region(region):  # a corridor's graph has the main roads only
            _place_stop_signs(G, self._stop_signs(region, force_download))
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
    ) -> tuple[dict[Any, tuple[float, float, bool]], dict[Any, list[tuple[Any, float, str, float, float, bool]]]]:
        """Pre-index node attributes and outgoing edges for fast turn- & signal-penalized A*."""
        gid = id(G)
        if gid in self._adj_cache:
            return self._adj_cache[gid]

        nodes_info: dict[Any, tuple[float, float, bool]] = {}
        for n, d in G.nodes(data=True):
            hw_node = str(d.get("highway", "")).lower()
            nodes_info[n] = (
                float(d["y"]),
                float(d["x"]),
                "traffic_signals" in hw_node,
            )

        adj: dict[Any, list[tuple[Any, float, str, float, float, bool]]] = {}
        vmax = 0.0
        bonus = min(1.0, max(0.05, float(self.cost_config.freeway_bonus_factor)))
        for u in G.nodes:
            lat_u, lon_u, _ = nodes_info[u]
            out_list: list[tuple[Any, float, str, float, float, bool]] = []
            for v, edge_dict in G[u].items():
                best_edge = min(edge_dict.values(), key=lambda d: float(d.get("travel_time", d.get("length", 1e9))))
                tt = float(best_edge.get("travel_time", 0.0))
                hw = normalize_highway_type(best_edge.get("highway"))
                if tt <= 0.0:
                    spd = float(best_edge.get("speed_mps") or parse_maxspeed_mps(best_edge.get("maxspeed"), hw))
                    tt = max(1.0, float(best_edge.get("length", 10.0))) / max(spd, 1.0)
                lat_v, lon_v, _ = nodes_info[v]
                b_in, b_out = _edge_entry_exit_bearings(lat_u, lon_u, lat_v, lon_v, best_edge.get("geometry"))
                out_list.append((v, tt, hw, b_in, b_out, _ends_at_stop_sign(best_edge, G.nodes[v].get("highway"))))
                # Fastest way the search can cover ground on this edge (the freeway bonus shortens its cost)
                vmax = max(vmax, _haversine_m(lat_u, lon_u, lat_v, lon_v) / max(tt * (bonus if hw == "motorway" else 1.0), 1e-6))
            adj[u] = out_list

        self._vmax_cache[gid] = vmax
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
        dest_lat, dest_lon, _ = nodes_info[dest_node]
        cos_ref = math.cos(math.radians(dest_lat))
        # The straight-line heuristic must never overestimate: divide by the fastest edge of this graph
        # (at least 38 m/s), not by a fixed 38 m/s that a 160 km/h road exceeds
        inv_vmax = 1.0 / max(38.0, self._vmax_cache.get(id(G), 38.0))
        cfg = self.cost_config

        def h_sec(n: Any) -> float:
            la, lo, _ = nodes_info[n]
            dy = (la - dest_lat) * 111_132.0
            dx = (lo - dest_lon) * 111_320.0 * cos_ref
            return math.hypot(dx, dy) * inv_vmax

        pen_cache: dict[tuple[Any, Any, Any], tuple[float, float]] = {}

        start_state = (None, orig_node)
        g_score: dict[tuple[Any, Any], float] = {start_state: 0.0}
        parent: dict[tuple[Any, Any], tuple[Any, Any] | None] = {start_state: None}
        tie = 0
        pq: list[tuple[float, int, float, Any, Any, float, str, bool]] = [
            (h_sec(orig_node), tie, 0.0, None, orig_node, 0.0, "", False)
        ]

        goal_state: tuple[Any, Any] | None = None
        while pq:
            _, _, g_cur, prev_n, u, prev_exit_brg, prev_hw, u_stop = heapq.heappop(pq)
            state = (prev_n, u)
            if g_cur > g_score.get(state, float("inf")) + 1e-9:
                continue
            if u == dest_node:
                goal_state = state
                break

            _, _, u_sig = nodes_info[u]
            for v, tt, hw, b_in, b_out, v_stop in adj.get(u, ()):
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
                    heapq.heappush(pq, (ng + h_sec(v), tie, ng, u, v, b_out, hw, v_stop))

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
        cache_key: tuple[str, str, str, str, str, str] | None = None
        if rng is None or not use_stochastic:
            cache_key = (
                region.name,
                origin.id,
                f"{origin.lat:.5f},{origin.lon:.5f}",
                destination.id,
                f"{destination.lat:.5f},{destination.lon:.5f}",
                f"{weight}|pen={self.use_turn_and_signal_penalties}|st={self.cost_config.stochastic}",
            )
            if cache_key in self._route_cache:
                return self._route_cache[cache_key]

        if weight not in _ROUTE_WEIGHTS:
            # networkx treats an unknown weight as 1 per edge and quietly returns the route with fewest edges
            raise ValueError(f"Unknown routing weight {weight!r}; expected one of {', '.join(_ROUTE_WEIGHTS)}.")
        G = self.ensure_graph(region)
        orig_node = self._nearest_node(G, origin.lat, origin.lon)
        dest_node = self._nearest_node(G, destination.lat, destination.lon)
        for role, pt, node in (("Origin", origin, orig_node), ("Destination", destination, dest_node)):
            snap_m = _haversine_m(pt.lat, pt.lon, float(G.nodes[node]["y"]), float(G.nodes[node]["x"]))
            if snap_m > _MAX_SNAP_DISTANCE_M:
                raise NoRouteError(
                    f"{role} {pt.name or pt.id!r} ({pt.lat:.4f}, {pt.lon:.4f}) is {snap_m / 1000.0:.0f} km from the "
                    f"nearest road of the {region.display_name} street network: it lies outside this region."
                )
        if orig_node == dest_node:
            raise ValueError(f"Origin {origin.id!r} and destination {destination.id!r} snapped to the same node.")

        pen_cache: dict[tuple[Any, Any, Any], tuple[float, float]] = {}
        route_rng: np.random.Generator | None = None
        if self.use_turn_and_signal_penalties and weight == "travel_time":
            if self.cost_config.stochastic:
                if rng is not None:
                    route_seed = int(rng.integers(0, 2**31 - 1))
                else:
                    h = hashlib.sha256(
                        f"{region.name}|{origin.id}|{origin.lat:.5f},{origin.lon:.5f}|{destination.id}|{destination.lat:.5f},{destination.lon:.5f}".encode()
                    ).digest()
                    route_seed = int.from_bytes(h[:4], "little")
                route_rng = np.random.default_rng(route_seed)
        try:
            if self.use_turn_and_signal_penalties and weight == "travel_time":
                node_path, pen_cache = self._shortest_path_with_penalties(G, orig_node, dest_node, route_rng=route_rng)
            else:
                node_path = nx.shortest_path(G, orig_node, dest_node, weight=weight)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            raise NoRouteError(
                f"No drivable route from {origin.name or origin.id!r} ({origin.lat:.4f}, {origin.lon:.4f}) to "
                f"{destination.name or destination.id!r} ({destination.lat:.4f}, {destination.lon:.4f}) in the "
                f"{region.display_name} street network: the roads nearest to the two points are not connected."
            ) from None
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

        node_elevs, elev_substitute = _route_elevations(self.elevation_provider, coords, region)
        tunnel_flags: list[bool] = []
        bridge_flags: list[bool] = []
        struct_flags: list[bool] = []
        for idx, e in enumerate(raw_edges):
            name_tun, name_brg = _structure_from_road_name(e.get("name", ""))
            is_tun = _is_osm_flag(e.get("tunnel")) or name_tun
            is_brg = _is_osm_flag(e.get("bridge")) or name_brg
            tunnel_flags.append(is_tun)
            bridge_flags.append(is_brg)
            struct_flags.append(is_tun or (is_brg and lengths[idx] >= 25.0))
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
            has_stop_sign = _ends_at_stop_sign(data, end_node_hw)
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
                if self.use_turn_and_signal_penalties:
                    est_time += sig_pen_s + turn_pen_s
                else:
                    # Penalties are switched off: they are neither routed with nor counted in the estimate
                    sig_pen_s, turn_pen_s = 0.0, 0.0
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
                    is_bridge=bridge_flags[i],
                    is_tunnel=tunnel_flags[i],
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
            elevation_substitute=elev_substitute,
        )
        if cache_key is not None and route.elevation_substitute is None:
            # A route on stand-in terrain is not kept: the next run asks for the real elevation again
            self._route_cache[cache_key] = route
        return route


def _is_expressway_step(step: dict[str, Any], avg_speed_mps: float) -> bool:
    """Whether nothing but ramps meets the road of an OSRM step: an expressway, whatever its number.

    The public routing service gives no road classes, so only an "I-nn" was known for an expressway, and US 101 in
    Los Angeles, Toronto's 401 and every motorway in Europe passed for ordinary roads. But it lists each junction
    with the bearings of its roads, and ramps leave and join at a shallow angle. On 80 fast roads looked at, the
    expressways had nearly nothing but ramps, and the ordinary highways mostly side roads at a right angle.

    Service and emergency accesses meet a motorway at a right angle too: up to a third of the junctions on stretches of
    the M25, against 0.8 and more on ordinary highways. City rings (Paris A 86, Madrid M-30) are driven at 15 to 20 m/s,
    where the rule is stricter, as many streets are as fast. A stretch between two interchanges may have no ramp at all:
    it counts when it was reached by merging or at a fork.
    """
    ramps = crossings = 0
    for inter in (step.get("intersections") or [])[1:]:
        bearings, way_in, way_out = inter.get("bearings") or [], inter.get("in"), inter.get("out")
        if way_in is None or way_out is None or len(bearings) < 3:
            continue
        for k, b in enumerate(bearings):
            if k not in (way_in, way_out):
                angle = abs((float(b) - float(bearings[way_out]) + 180.0) % 360.0 - 180.0)
                if 50.0 < angle < 130.0:
                    crossings += 1
                else:
                    ramps += 1
    km = float(step.get("distance") or 0.0) / 1000.0
    if avg_speed_mps < 19.5:
        return avg_speed_mps >= 15.0 and ramps >= 3 and crossings <= min(0.1 * ramps, 0.1 * km)
    if crossings > min(0.5 * ramps, 0.2 * km):
        return False
    by_ramp = str((step.get("maneuver") or {}).get("type", "")) in ("merge", "fork") and bool(step.get("ref"))
    return ramps >= 2 or (by_ramp and km >= 1.0)


def _infer_osrm_highway_type(
    classes: set[str],
    ref: str,
    maneuver_type: str,
    avg_speed_mps: float,
    distance_m: float | None = None,
    expressway: bool = False,
) -> str:
    """Infer OSM-equivalent road class from OSRM step classes, route ref, and free-flow speed.

    A step is the road driven AFTER its maneuver. "on ramp" / "off ramp" steps are the ramp itself, but a
    "merge" step is the road merged onto (the freeway), and a "fork" step is whichever branch was taken,
    which is a ramp only when it is short, slow, and carries no route number. OSRM also folds a ramp into the
    freeway it leads to when both carry the same name: an "on ramp" step can be I-80 for the next 600 miles.
    """
    ref_u = (ref or "").upper()
    is_ramp = maneuver_type in ("on ramp", "off ramp") and (
        distance_m is None or distance_m < 5000.0 or (distance_m < 10_000.0 and avg_speed_mps < 23.0)
    )
    if maneuver_type == "fork" and not ref_u.strip():
        is_ramp = avg_speed_mps < 24.6 and (distance_m is None or distance_m < 5000.0)
    if "motorway" in classes or _is_interstate(ref_u) or expressway:
        return "motorway_link" if is_ramp else "motorway"
    # A US route is a trunk road where it is driven like one. Through a town centre at 25-40 mph it is a
    # primary street: classing every "US nn" as trunk gave Main Street a 50 mph limit.
    us_route = bool(re.search(r"\bUS[-\s]?\d+", ref_u))
    if avg_speed_mps >= 23.5 or (us_route and avg_speed_mps >= 20.0):
        return "trunk_link" if is_ramp else "trunk"
    if avg_speed_mps >= 16.5 or (us_route and avg_speed_mps >= 11.0):
        return "primary"
    if avg_speed_mps >= 12.0:
        return "secondary"
    if avg_speed_mps >= 9.0:
        return "tertiary"
    return "residential"


_INTERSTATE_RE = re.compile(r"I[-\s]?H?[-\s]?\d")
_BUSINESS_RE = re.compile(r"\b(?:BUS|BUSINESS|BL|BS|BR|LOOP|SPUR)\b")


def _is_interstate(ref: str) -> bool:
    """Whether a road number is an Interstate's. A business loop ("I 70 BUS") carries one too, but is a city street."""
    return any(_INTERSTATE_RE.match(r.strip()) and not _BUSINESS_RE.search(r) for r in (ref or "").upper().split(";"))


# The routing service drives each road at 80% of its posted limit, or of a usual speed for its class where the map has
# no limit. So its speed on each short piece of road gives the limit: on 30 test routes around the Great Lakes and in
# Colorado it matched the street map's limit on 99% of 1,470 freeway miles, and on 80 to 100% of the other roads.
_OSRM_SPEED_SHARE = 0.8
# Changing the limit costs as much as being 5 mph off for 100 m: rounding noise on pieces a few metres long is ignored
_LIMIT_CHANGE_COST = 5.0 * MPH_TO_MPS * 100.0
_LIMIT_MIN_RUN_M = 150.0


def _limit_choices(in_mph: bool, freeway: bool, lat: float, lon: float) -> np.ndarray:
    """The limits (m/s) a sign can show here."""
    if in_mph:
        # An unmarked residential street is driven at 25 km/h by the service: that is a 25 mph street in the US
        lowest = 40 if freeway else 20 if bool(in_europe(np.asarray([lat]), np.asarray([lon]))[0]) else 25
        return np.arange(lowest, 86, 5) * MPH_TO_MPS
    highest = 140
    if in_countries(["germany"], np.asarray([lat]), np.asarray([lon]))[0]:
        highest = 130  # 140 stands for "no limit" there; 130 is the speed advised
    return np.arange(50 if freeway else 30, highest + 1, 10) * KPH_TO_MPS


def _posted_limits(dist_m: np.ndarray, speed_mps: np.ndarray, choices: np.ndarray) -> np.ndarray:
    """The posted limit (m/s) on each short piece of one road, given the routing service's speed on it.

    The speeds of very short pieces are off by up to 10%, as the service rounds times to 0.1 s. So this looks for the
    sequence of limits that fits best while changing seldom.
    """
    misfit = np.abs(speed_mps[:, None] / _OSRM_SPEED_SHARE - choices[None, :]) * dist_m[:, None]
    n, k = misfit.shape
    came_from = np.zeros((n, k), dtype=np.int16)
    cost = misfit[0].copy()
    stay = np.arange(k)
    for i in range(1, n):
        best = int(cost.argmin())
        change = cost[best] + _LIMIT_CHANGE_COST
        switch = cost > change
        came_from[i] = np.where(switch, best, stay)
        cost = np.where(switch, change, cost) + misfit[i]
    pick = np.empty(n, dtype=int)
    pick[-1] = int(cost.argmin())
    for i in range(n - 1, 0, -1):
        pick[i - 1] = came_from[i, pick[i]]
    # A stretch too short for a sign of its own takes the limit of the neighbour closest to it
    while True:
        starts = np.concatenate(([0], np.flatnonzero(np.diff(pick)) + 1))
        if len(starts) == 1:
            break
        lengths = np.add.reduceat(dist_m, starts)
        j = int(lengths.argmin())
        if lengths[j] >= _LIMIT_MIN_RUN_M:
            break
        ends = np.append(starts[1:], n)
        near = [pick[starts[m]] for m in (j - 1, j + 1) if 0 <= m < len(starts)]
        pick[starts[j] : ends[j]] = min(near, key=lambda p: abs(int(p) - int(pick[starts[j]])))
    return choices[pick]


def _mph_signs(dist_m: np.ndarray, speed_mps: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> Callable[[float, float], bool]:
    """Tells whether the signs between two positions (m) on a route are in mph rather than km/h.

    Away from the borders of the US and Great Britain the place tells. Near them, and outside North America and Europe,
    the limits themselves show it, within 10 km either side: 65 mph is no round number in km/h, nor 100 km/h in mph.
    """
    # Over stretches of 400 m, as the speed on a single short piece is too rough for this
    pos = np.concatenate(([0.0], np.cumsum(dist_m)))
    stretch = (0.5 * (pos[:-1] + pos[1:]) // 400.0).astype(int)
    known = speed_mps > 0.0
    length = np.bincount(stretch, weights=np.where(known, dist_m, 0.0))
    time_s = np.bincount(stretch, weights=np.where(known, dist_m / np.maximum(speed_mps, 0.1), 0.0))
    limit = length / np.maximum(time_s, 1e-9) / _OSRM_SPEED_SHARE

    def off(step_mps: float) -> np.ndarray:
        return np.abs(limit - np.round(limit / step_mps) * step_mps)

    votes = np.where(length >= 200.0, (off(10.0 * KPH_TO_MPS) - off(5.0 * MPH_TO_MPS)) * length, 0.0)
    total = np.concatenate(([0.0], np.cumsum(votes)))
    europe = in_europe(lat, lon)
    british_isles = (lat > 49.8) & (lat < 61.0) & (lon > -10.7) & (lon < 1.8)
    britain = british_isles & (lat > 50.2) & (lon > -5.9) & (lon < 1.4)
    north_america = covers("ev_l2", lat, lon) & ~europe  # without Mexico
    vancouver_island = (lat > 48.25) & (lon < -123.0)
    us = north_america & ((lat < 41.6) | ((lon < -84.9) & (lat < 46.4)) | ((lon < -95.2) & (lat < 49.0) & ~vancouver_island))
    canada = north_america & (lat > 49.0) & (lon > -130.0)
    sure = 1e12
    lean = np.select([britain | us, (europe & ~british_isles) | canada, north_america], [sure, -sure, 100.0], -100.0)

    def in_mph(start_m: float, end_m: float) -> bool:
        a, b = np.clip([(start_m - 10_000.0) // 400.0, (end_m + 10_000.0) // 400.0 + 1.0], 0, len(votes)).astype(int)
        here = int(np.clip(np.searchsorted(pos, start_m, side="right") - 1, 0, len(lean) - 1))
        return bool(total[b] - total[a] + lean[here] > 0.0)

    return in_mph


def _infer_osrm_speed_limit_mps(hw: str, avg_speed_mps: float) -> float:
    """One posted limit (m/s) for a whole step, from the routing service's average speed on it.

    For ramps, and for a server that does not give its speed on each piece of road (see `_posted_limits`).
    """
    if hw == "ferry":
        # Not a road: the "limit" is the boat's own speed, so the crossing takes the time OSRM gives it
        return float(np.clip(avg_speed_mps, 2.0, 15.0))
    if avg_speed_mps <= 1.0:
        return DEFAULT_SPEED_MPH.get(hw, 35.0) * MPH_TO_MPS
    avg_mph = avg_speed_mps / MPH_TO_MPS
    if hw in ("motorway_link", "trunk_link"):
        lo, hi = (40.0, 55.0) if hw == "motorway_link" else (35.0, 50.0)
        return round(float(np.clip(1.05 * avg_mph, lo, hi)) / 5.0) * 5.0 * MPH_TO_MPS
    lo, hi = (45.0, 80.0) if hw == "motorway" else (25.0, 70.0)
    return round(float(np.clip(avg_mph / _OSRM_SPEED_SHARE, lo, hi)) / 5.0) * 5.0 * MPH_TO_MPS


# Traffic lights along a street on an online route. The routing service names a street once, from one turn to
# the next, however many cross streets it passes, so a street used to get one light at most, at its end: 0.35
# lights per km on the streets around Detroit, where the street map has 1.9 per km tagged. The lights in
# between are placed at the crossroads the service lists (four or more roads meeting), at a share of them that
# grows with how close together they lie: about half on a suburban arterial, nearly all in a downtown grid.
_LIGHT_MIN_GAP_M = 110.0
# A street is classed by how fast the service drives it, so in a city with a 25 mph limit every main street
# looks residential. One the route follows this far is a through street all the same: a route leaves a truly
# residential street at the first corner. (42nd Street in Manhattan, 1.8 km and 8 avenues, had no light.)
_THROUGH_STREET_M = 700.0


def _crossroads_light_share(hw: str, crossroads_per_km: float, street_m: float = 0.0) -> float:
    """The share of the crossroads along a street of class `hw`, followed for `street_m`, that have a traffic light."""
    if hw in ("motorway", "motorway_link", "trunk_link", "ferry"):
        return 0.0
    if hw == "residential" and street_m < _THROUGH_STREET_M:
        # Slow streets: a quiet neighbourhood (about 3 crossroads per km, hardly a light) or a city centre
        return float(np.clip(0.08 + 0.20 * (crossroads_per_km - 3.5), 0.05, 0.90))
    share = float(np.clip(0.50 + 0.07 * (crossroads_per_km - 3.0), 0.45, 0.95))
    return 0.6 * share if hw == "trunk" else share


def _lights_along_step(
    step: dict[str, Any], latlon: list[tuple[float, float]], hw: str, crossroads_per_km: float
) -> list[int]:
    """Indices into `latlon` of the crossroads along one routed street that get a traffic light.

    Which crossroads have one is fixed by where they are, so a street has the same lights on every trip.
    """
    inters = (step.get("intersections") or [])[1:]
    cross = [it for it in inters if len(it.get("bearings") or []) >= 4 and len(it.get("location") or []) >= 2]
    if not cross or len(latlon) < 3:
        return []
    cum = [0.0]
    for a, b in zip(latlon[:-1], latlon[1:]):
        cum.append(cum[-1] + _haversine_m(a[0], a[1], b[0], b[1]))
    share = _crossroads_light_share(hw, crossroads_per_km, street_m=cum[-1])
    if share <= 0.0:
        return []
    picked: list[int] = []
    last_m = 0.0
    for it in cross:
        lon, lat = float(it["location"][0]), float(it["location"][1])
        if zlib.crc32(f"{lat:.5f},{lon:.5f}".encode()) / 2**32 >= share:
            continue
        k = min(range(len(latlon)), key=lambda j: (latlon[j][0] - lat) ** 2 + (latlon[j][1] - lon) ** 2)
        if _haversine_m(latlon[k][0], latlon[k][1], lat, lon) > 25.0:
            continue
        if cum[k] - last_m < _LIGHT_MIN_GAP_M or cum[-1] - cum[k] < _LIGHT_MIN_GAP_M:
            continue  # too close to the light before it, or to the turn at the end of the street
        picked.append(k)
        last_m = cum[k]
    return picked


def _has_piece_speeds(payload: dict[str, Any]) -> bool:
    legs = (payload.get("routes") or [{}])[0].get("legs") or []
    return bool(legs) and all((leg.get("annotation") or {}).get("speed") for leg in legs)


def _step_piece_speeds(leg: dict[str, Any]) -> list[np.ndarray | None]:
    """For each step of a leg, the routing service's speed (m/s) between each two of its points; None where not given."""
    steps = leg.get("steps") or []
    speeds = np.asarray((leg.get("annotation") or {}).get("speed") or [], dtype=float)
    pieces = [
        0 if (s.get("maneuver") or {}).get("type") == "arrive" else max(len((s.get("geometry") or {}).get("coordinates") or []) - 1, 0)
        for s in steps
    ]
    if not len(speeds) or sum(pieces) != len(speeds):
        return [None] * len(steps)
    ends = np.cumsum(pieces)
    return [speeds[e - n : e] if n and (speeds[e - n : e] > 0.0).all() else None for e, n in zip(ends, pieces)]


def _piece_lengths_m(lonlat: np.ndarray) -> np.ndarray:
    lon, lat = np.radians(lonlat[:, 0]), np.radians(lonlat[:, 1])
    dx = np.diff(lon) * np.cos(0.5 * (lat[:-1] + lat[1:]))
    return np.maximum(6_371_000.0 * np.hypot(dx, np.diff(lat)), 0.01)


def _with_limit_changes(lights: list[int], limits: np.ndarray | None, piece_m: np.ndarray | None) -> list[int]:
    """Where to cut a street: at its lights and where the limit changes, moved to a light within 60 m of the change."""
    if limits is None or piece_m is None:
        return lights
    pos = np.concatenate(([0.0], np.cumsum(piece_m)))
    changes = [int(k) + 1 for k in np.flatnonzero(np.diff(limits))]
    apart = [k for k in changes if all(abs(pos[k] - pos[light]) > 60.0 for light in lights)]
    return sorted({*lights, *apart})


def _main_limit(limits: np.ndarray, piece_m: np.ndarray, start: int, end: int) -> float:
    """The limit that holds for most of the way between two points."""
    values, at = np.unique(limits[start:end], return_inverse=True)
    return float(values[np.bincount(at, weights=piece_m[start:end]).argmax()])


def _split_polyline_chunks(
    latlon: list[tuple[float, float]],
    max_chunk_m: float = 4000.0,
) -> list[tuple[list[tuple[float, float]], float]]:
    """Split a long road polyline into ~max_chunk_m sub-polylines for crisp elevation/traffic granularity."""
    if len(latlon) < 2:
        return []
    chunks: list[tuple[list[tuple[float, float]], float]] = []
    cur_pts: list[tuple[float, float]] = [latlon[0]]
    cur_len = 0.0
    for pt in latlon[1:]:
        d = _haversine_m(cur_pts[-1][0], cur_pts[-1][1], pt[0], pt[1])
        cur_pts.append(pt)
        cur_len += d
        if cur_len >= max_chunk_m:
            chunks.append((cur_pts, max(cur_len, 1.0)))
            cur_pts = [pt]
            cur_len = 0.0
    if len(cur_pts) >= 2 and cur_len >= 1.0:
        chunks.append((cur_pts, cur_len))
    elif not chunks and len(latlon) >= 2:
        d = max(1.0, _haversine_m(latlon[0][0], latlon[0][1], latlon[-1][0], latlon[-1][1]))
        chunks.append((latlon, d))
    return chunks


class OSRMRouteProvider(RouteProvider):
    """Lightweight cached OSRM routing engine for arbitrary cross-country & global routes.

    Fetches real turn-by-turn OpenStreetMap road geometry, road classes, and speeds via
    OSRM's HTTP API (defaulting to the open-source `router.project-osrm.org` service) with
    persistent local JSON caching under `<cache_dir>/osrm/`, then enriches elevation/grade
    with `OpenTopoDataProvider` (USGS 3DEP / SRTM) and stochastic signal/turn penalties.
    """

    provider_name: str = "osrm"

    def __init__(
        self,
        cache_dir: Path | str = "cache",
        elevation_provider: ElevationProvider | None = None,
        base_url: str | None = None,
        timeout_s: float = 25.0,
        cost_config: RoutingCostConfig | None = None,
        retry_delays_s: tuple[float, ...] = (1.5, 4.0),
    ) -> None:
        self.retry_delays_s = tuple(float(d) for d in retry_delays_s)
        self.cache_dir = Path(cache_dir) / "osrm"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.elevation_provider = elevation_provider or MetroDetroitTerrainProvider()
        resolved_url = base_url or os.environ.get("DRIVECYCLE_OSRM_URL") or "https://router.project-osrm.org"
        self.base_url = resolved_url.rstrip("/")
        self.timeout_s = timeout_s
        self.cost_config = cost_config or RoutingCostConfig()
        self._route_cache: dict[tuple[str, ...], Route] = {}

    def _fetch_osrm_json(self, waypoints: list[GeoPoint]) -> dict[str, Any]:
        check_active_cancelled()
        coord_str = ";".join(f"{p.lon:.5f},{p.lat:.5f}" for p in waypoints)
        key = hashlib.sha256(f"{self.base_url}|{coord_str}".encode()).hexdigest()[:20]
        cache_file = self.cache_dir / f"osrm_{key}.json"
        cached = read_json_cache(cache_file)
        kept = cached if isinstance(cached, dict) and cached.get("routes") else None
        if kept is not None and (kept.get("asked_for_speeds") or _has_piece_speeds(kept)):
            return kept
        # A route kept by an earlier version has no speeds per piece of road. It is asked for again, and serves as it
        # is when there is no answer.
        try:
            payload = self._request_osrm_json(coord_str, waypoints)
        except (requests.RequestException, RuntimeError, NoRouteError):
            if kept is None:
                raise
            return kept
        payload["asked_for_speeds"] = True
        try:
            write_json_cache(cache_file, payload)
        except OSError:
            pass
        return payload

    def _request_osrm_json(self, coord_str: str, waypoints: list[GeoPoint]) -> dict[str, Any]:
        url = f"{self.base_url}/route/v1/driving/{coord_str}"
        params = {
            "overview": "full",
            "geometries": "geojson",
            "steps": "true",
            "annotations": "speed",
        }
        attempt = 0
        while True:
            check_active_cancelled()
            resp = requests.get(url, params=params, timeout=(6.0, self.timeout_s))
            status = int(getattr(resp, "status_code", 200))
            # A busy server (rate limit, gateway errors) is worth another try; an offline machine is not, and
            # a connection error is left to the caller straight away.
            if status not in (429, 502, 503, 504) or attempt >= len(self.retry_delays_s):
                break
            delay_s = self.retry_delays_s[attempt]
            try:
                delay_s = max(delay_s, min(float((getattr(resp, "headers", None) or {}).get("Retry-After", "")), 20.0))
            except (TypeError, ValueError):
                pass
            sleep_or_cancel(delay_s)
            attempt += 1

        # OSRM reports "no route" as HTTP 400 with a JSON body, so read the body before judging the status
        try:
            payload = resp.json()
        except ValueError:
            payload = None
        if not isinstance(payload, dict):
            raise RuntimeError(
                f"OSRM routing failed: {self.base_url} answered HTTP {status} without a route "
                f"({'rate limited' if status == 429 else 'not a JSON response'}). Try again in a moment."
            )
        code = str(payload.get("code") or "")
        if code in ("NoRoute", "NoSegment"):
            first, last = waypoints[0], waypoints[-1]
            raise NoRouteError(
                f"No drivable route from {first.name or first.id!r} ({first.lat:.4f}, {first.lon:.4f}) to "
                f"{last.name or last.id!r} ({last.lat:.4f}, {last.lon:.4f}): "
                f"{payload.get('message') or 'the points are not joined by road'} (OSRM {code})."
            )
        if status >= 400 or code != "Ok" or not payload.get("routes"):
            raise RuntimeError(
                f"OSRM routing failed (HTTP {status}, {code or 'no code'}): {payload.get('message', 'no route')}"
            )
        return payload

    def _build_route_from_osrm(
        self,
        waypoints: list[GeoPoint],
        region: RegionSpec,
        payload: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> Route:
        osrm_route = payload["routes"][0]
        raw_steps: list[dict[str, Any]] = []
        piece_speeds: list[np.ndarray | None] = []  # for each step, the service's speed between its points
        for leg in osrm_route.get("legs", []):
            raw_steps.extend(leg.get("steps", []))
            piece_speeds.extend(_step_piece_speeds(leg))

        # Average speed of each step. OSRM rounds durations to 0.1 s, so the speed of a step a few metres
        # long says nothing (11 m at 30 m/s came out as a 25 mph side street): such a step takes the speed
        # of the nearest step long enough to measure.
        step_speeds: list[float] = []
        measured: list[bool] = []
        for step in raw_steps:
            dist = float(step.get("distance", 0.0))
            dur = float(step.get("duration", 0.0))
            ok = dur >= 2.0 and dist >= 30.0
            measured.append(ok)
            step_speeds.append(dist / dur if ok else dist / max(dur, 1.0))
        for k, ok in enumerate(measured):
            if ok:
                continue
            near = next((j for d in range(1, len(raw_steps)) for j in (k - d, k + d) if 0 <= j < len(raw_steps) and measured[j]), None)
            if near is not None:
                step_speeds[k] = step_speeds[near]

        # How built-up each stretch is: crossroads per km of route within 750 m either side. A freeway
        # through a city has none of its own and thins the count out, as it should.
        cross_pos: list[float] = []
        step_start_m: list[float] = []
        route_m = 0.0
        for step in raw_steps:
            step_start_m.append(route_m)
            d_step = float(step.get("distance", 0.0))
            n_cross = sum(1 for it in (step.get("intersections") or []) if len(it.get("bearings") or []) >= 4)
            cross_pos.extend(route_m + d_step * (j + 0.5) / n_cross for j in range(n_cross))
            route_m += d_step
        cross_arr = np.asarray(cross_pos, dtype=float)

        def _crossroads_per_km(pos_m: float) -> float:
            lo, hi = max(0.0, pos_m - 750.0), min(route_m, pos_m + 750.0)
            n_in = int(np.searchsorted(cross_arr, hi, side="right") - np.searchsorted(cross_arr, lo, side="left"))
            return n_in / max(0.5, (hi - lo) / 1000.0)

        # The lengths and speeds of all pieces with a speed, to tell mph signs from km/h signs
        piece_m: list[np.ndarray | None] = [None] * len(raw_steps)
        parts: list[np.ndarray] = []
        for s_idx, speeds in enumerate(piece_speeds):
            if speeds is not None:
                pts = np.asarray(raw_steps[s_idx]["geometry"]["coordinates"], dtype=float)[:, :2]
                lengths = _piece_lengths_m(pts)
                lengths *= max(float(raw_steps[s_idx].get("distance") or 0.0), 0.01) / lengths.sum()
                piece_m[s_idx] = lengths
                parts.append(np.column_stack([lengths, speeds, pts[:-1, 1], pts[:-1, 0]]))
            else:
                # Keeps the positions along the route right; no speed, no vote
                parts.append(np.array([[float(raw_steps[s_idx].get("distance") or 0.0), 0.0, 0.0, 0.0]]))
        in_mph = _mph_signs(*np.concatenate(parts).T) if any(p is not None for p in piece_speeds) else None

        # Flatten OSRM steps into ~4 km max sub-segments with exact geometry, road class, and maneuvers
        sub_records: list[dict[str, Any]] = []
        for s_idx, step in enumerate(raw_steps):
            geom_coords = (step.get("geometry") or {}).get("coordinates") or []
            if len(geom_coords) < 2:
                continue
            latlon = [(round(float(c[1]), 6), round(float(c[0]), 6)) for c in geom_coords]
            step_dist = float(step.get("distance", 0.0))
            step_dur = float(step.get("duration", 0.0))
            if step_dist < 1.0:
                continue

            maneuver = step.get("maneuver") or {}
            man_type = str(maneuver.get("type", ""))
            classes: set[str] = set()
            for inter in step.get("intersections") or []:
                for cls in inter.get("classes") or []:
                    classes.add(str(cls))
            ref = str(step.get("ref") or "")
            name = str(step.get("name") or ref or "")
            avg_spd = step_speeds[s_idx]
            expressway = False
            if str(step.get("mode") or "") == "ferry" or "ferry" in classes:
                hw = "ferry"
            else:
                expressway = not _is_interstate(ref) and _is_expressway_step(step, avg_spd)
                hw = _infer_osrm_highway_type(classes, ref, man_type, avg_spd, distance_m=step_dist, expressway=expressway)
            speeds = piece_speeds[s_idx]
            if hw in ("motorway_link", "trunk_link") and speeds is not None and step_dist >= 2000.0:
                # A ramp that is mostly the road it leads to: 8 km of the Dutch A1 came as one
                if float(piece_m[s_idx][speeds >= 45.0 * MPH_TO_MPS * _OSRM_SPEED_SHARE].sum()) > 0.5 * step_dist:
                    hw = hw.removesuffix("_link")
            spd_limit = _infer_osrm_speed_limit_mps(hw, avg_spd)
            name_tunnel, name_bridge = _structure_from_road_name(name)
            is_tunnel = ("tunnel" in classes) or name_tunnel
            is_bridge = ("bridge" in classes) or name_bridge
            is_struct = is_tunnel or is_bridge

            next_step = raw_steps[s_idx + 1] if (s_idx + 1) < len(raw_steps) else None
            next_man = (next_step.get("maneuver") or {}) if next_step else {}
            b_before = float(next_man.get("bearing_before", 0.0))
            b_after = float(next_man.get("bearing_after", b_before))
            if next_step is not None and str(next_man.get("type", "")) == "arrive":
                # OSRM reports bearing_after=0 on "arrive" (and bearing_before=0 on "depart"): those are
                # placeholders, not headings. At a via-point the real heading change is from the arrival
                # bearing to the next leg's departure bearing; at the final destination there is no turn.
                after_step = raw_steps[s_idx + 2] if (s_idx + 2) < len(raw_steps) else None
                after_man = (after_step.get("maneuver") or {}) if after_step else {}
                if after_step is not None and str(after_man.get("type", "")) == "depart":
                    b_after = float(after_man.get("bearing_after", b_before))
                else:
                    next_step = None
            end_signed_turn = _signed_turn_deg(b_before, b_after) if next_step else 0.0
            end_has_stop = (
                next_step is not None
                and hw in ("residential", "tertiary")
                and abs(end_signed_turn) >= 45.0
                and str(next_man.get("type", "")) != "roundabout"
            )
            end_has_signal = (
                next_step is not None
                and not end_has_stop
                and hw not in ("motorway", "motorway_link", "residential", "ferry")
                and (
                    str(next_man.get("type", "")) in ("turn", "end of road", "continue", "roundabout")
                    or abs(end_signed_turn) >= 35.0
                )
            )

            # The posted limit between each two points. A ramp keeps the usual one: its signs only advise a speed.
            limits: np.ndarray | None = None
            if speeds is not None and in_mph is not None and hw not in ("motorway_link", "trunk_link", "ferry"):
                mph_here = in_mph(step_start_m[s_idx], step_start_m[s_idx] + step_dist)
                limits = _posted_limits(piece_m[s_idx], speeds, _limit_choices(mph_here, hw == "motorway", *latlon[0]))

            # The street is cut at each traffic light along it and where the limit changes, then into pieces of 4 km at most
            surface = hw not in ("motorway", "motorway_link", "trunk_link", "ferry")
            step_density = _crossroads_per_km(step_start_m[s_idx] + 0.5 * step_dist) if surface else 0.0
            lights = _lights_along_step(step, latlon, hw, step_density)
            cuts = [0, *_with_limit_changes(lights, limits, piece_m[s_idx]), len(latlon) - 1]
            done_m = 0.0
            for part_i in range(len(cuts) - 1):
                is_last_part = part_i == len(cuts) - 2
                part_limit = None if limits is None else _main_limit(limits, piece_m[s_idx], cuts[part_i], cuts[part_i + 1])
                chunks = _split_polyline_chunks(latlon[cuts[part_i] : cuts[part_i + 1] + 1], max_chunk_m=4000.0)
                for c_i, (c_pts, c_len) in enumerate(chunks):
                    is_last_chunk = c_i == len(chunks) - 1
                    at_step_end = is_last_part and is_last_chunk
                    at_light = is_last_chunk and not is_last_part and cuts[part_i + 1] in lights
                    done_m += c_len
                    sub_records.append(
                        {
                            "pts": c_pts,
                            "length_m": c_len,
                            "density": _crossroads_per_km(step_start_m[s_idx] + done_m - 0.5 * c_len) if surface else 0.0,
                            "hw": hw,
                            "spd": spd_limit if part_limit is None else part_limit,
                            "name": name,
                            "is_struct": is_struct,
                            "is_bridge": is_bridge,
                            "is_tunnel": is_tunnel,
                            "has_signal": end_has_signal if at_step_end else at_light,
                            "has_stop": end_has_stop if at_step_end else False,
                            "signed_turn": end_signed_turn if at_step_end else 0.0,
                        }
                    )

        if not sub_records:
            first = waypoints[0]
            if all(_haversine_m(first.lat, first.lon, w.lat, w.lon) < 50.0 for w in waypoints[1:]):
                # Two stops at one spot (a night beside a fast charger, and a charge there in the morning):
                # the same answer as the street-map router gives, which callers take as "nothing to drive"
                raise ValueError(f"All waypoints between {first.id!r} and {waypoints[-1].id!r} snapped to the same node.")
            raise RuntimeError(f"OSRM returned zero traversable segments between {waypoints[0].id} and {waypoints[-1].id}")

        node_coords: list[tuple[float, float]] = [sub_records[0]["pts"][0]]
        for rec in sub_records:
            node_coords.append(rec["pts"][-1])
        seg_lengths = np.asarray([rec["length_m"] for rec in sub_records], dtype=float)
        struct_flags = [bool(rec["is_struct"]) for rec in sub_records]
        hw_types = [str(rec["hw"]) for rec in sub_records]

        raw_elevs, elev_substitute = _route_elevations(self.elevation_provider, node_coords, region)
        smooth_elevs, grades_pct = compute_smoothed_grades(
            seg_lengths,
            raw_elevs,
            structure_flags=struct_flags,
            highway_types=hw_types,
        )

        segments: list[RouteSegment] = []
        total_dist = 0.0
        est_time = 0.0
        for i, rec in enumerate(sub_records):
            pts = rec["pts"]
            length_m = float(rec["length_m"])
            spd = float(rec["spd"])
            hw = str(rec["hw"])
            signed_turn = float(rec["signed_turn"])
            next_hw = str(sub_records[i + 1]["hw"]) if (i + 1) < len(sub_records) else hw
            sig_pen_s, turn_pen_s = _turn_and_signal_penalty_components(
                signed_turn,
                bool(rec["has_signal"]),
                bool(rec["has_stop"]),
                hw,
                next_hw,
                self.cost_config,
                rng=rng,
            )
            total_dist += length_m
            est_time += (length_m / spd) + sig_pen_s + turn_pen_s
            segments.append(
                RouteSegment(
                    length_m=round(length_m, 2),
                    speed_limit_mps=spd,
                    highway_type=hw,
                    grade_pct=float(grades_pct[i]),
                    start_elevation_m=float(smooth_elevs[i]),
                    end_elevation_m=float(smooth_elevs[i + 1]),
                    has_signal=bool(rec["has_signal"]),
                    has_stop_sign=bool(rec["has_stop"]),
                    turn_angle_deg=round(abs(signed_turn), 2),
                    signed_turn_deg=round(signed_turn, 2),
                    routing_signal_penalty_s=round(sig_pen_s, 2),
                    routing_turn_penalty_s=round(turn_pen_s, 2),
                    road_name=str(rec["name"]),
                    crossroads_per_km=round(float(rec.get("density", 0.0)), 2),
                    is_bridge=bool(rec.get("is_bridge", False)),
                    is_tunnel=bool(rec.get("is_tunnel", False)),
                    start_lat=pts[0][0],
                    start_lon=pts[0][1],
                    end_lat=pts[-1][0],
                    end_lon=pts[-1][1],
                    geometry=pts,
                )
            )

        return Route(
            origin_id=waypoints[0].id,
            destination_id=waypoints[-1].id,
            region=region.name,
            provider=self.provider_name,
            total_distance_m=round(total_dist, 2),
            estimated_duration_s=round(est_time, 2),
            segments=segments,
            elevation_substitute=elev_substitute,
        )

    def route(
        self,
        origin: GeoPoint,
        destination: GeoPoint,
        region: RegionSpec,
        weight: str = "travel_time",
        rng: np.random.Generator | None = None,
    ) -> Route:
        return self.route_through([origin, destination], region, weight=weight, rng=rng)

    def route_through(
        self,
        waypoints: list[GeoPoint],
        region: RegionSpec,
        weight: str = "travel_time",
        rng: np.random.Generator | None = None,
    ) -> Route:
        if len(waypoints) < 2:
            raise ValueError("OSRMRouteProvider.route_through requires at least 2 waypoints")
        cache_key = (region.name, *(f"{p.lat:.5f},{p.lon:.5f}" for p in waypoints)) if rng is None else None
        if cache_key is not None and cache_key in self._route_cache:
            hit = self._route_cache[cache_key]
            if (hit.origin_id, hit.destination_id) != (waypoints[0].id, waypoints[-1].id):
                # Same coordinates asked for under other names: same road, but this request's ids
                hit = hit.model_copy(update={"origin_id": waypoints[0].id, "destination_id": waypoints[-1].id})
            return hit
        payload = self._fetch_osrm_json(waypoints)
        route = self._build_route_from_osrm(waypoints, region, payload, rng=rng)
        if cache_key is not None and route.elevation_substitute is None:
            # A route on stand-in terrain is not kept: the next run asks for the real elevation again
            self._route_cache[cache_key] = route
        return route


def waypoints_span_km(waypoints: list[GeoPoint]) -> float:
    """Maximum straight-line haversine span (km) across a sequence of waypoints."""
    if len(waypoints) < 2:
        return 0.0
    lats = [p.lat for p in waypoints]
    lons = _unwrap_lons([p.lon for p in waypoints])
    return _haversine_m(min(lats), min(lons), max(lats), max(lons)) / 1000.0


def _unwrap_lons(lons: list[float]) -> list[float]:
    """Longitudes of points that straddle the antimeridian (Fiji, the Aleutians), measured the short way round.

    The returned values may run past +/-180 on one side; their middle stays in range.
    """
    if not lons or max(lons) - min(lons) <= 180.0:
        return list(lons)
    out = [lo + 360.0 if lo < 0.0 else lo for lo in lons]
    if 0.5 * (min(out) + max(out)) > 180.0:
        out = [lo - 360.0 for lo in out]
    return out


_BBOX_GRID_DEG = 0.05


def region_crosses_antimeridian(region: RegionSpec) -> bool:
    """True when a region's box runs past +/-180 degrees (see `build_dynamic_bbox_region`)."""
    return region.east > 180.0 or region.west < -180.0


def build_dynamic_bbox_region(
    waypoints: list[GeoPoint],
    pad_deg: float = 0.035,
    bottleneck_pool: list[Any] | None = None,
) -> RegionSpec:
    """Create a deterministic dynamic RegionSpec wrapping arbitrary map waypoints.

    Used by Option B hybrid routing both for global OSRM routes and for on-demand
    high-detail OSMnx local street-graph downloads (< 50 km span).
    """
    lats = [p.lat for p in waypoints]
    # Across the antimeridian the box is measured the short way round, not 360 degrees wide
    lons = _unwrap_lons([p.lon for p in waypoints])
    # Edges are moved outward to a 0.05 degree grid. Rounded to 0.001 degree, the box (and with it the name
    # of the cached street graph) changed whenever a pin moved 100 m, and every trip downloaded a new graph.
    grid = _BBOX_GRID_DEG
    south = round(max(-90.0, math.floor((min(lats) - pad_deg) / grid) * grid), 3)
    north = round(min(90.0, math.ceil((max(lats) + pad_deg) / grid) * grid), 3)
    west = round(math.floor((min(lons) - pad_deg * 1.25) / grid) * grid, 3)
    east = round(math.ceil((max(lons) + pad_deg * 1.25) / grid) * grid, 3)
    bbox_key = hashlib.sha256(f"{south:.3f},{north:.3f},{west:.3f},{east:.3f}".encode()).hexdigest()[:10]

    # Collect any curated bottlenecks that intersect the route's bounding box
    matched_bns = []
    seen_ids: set[str] = set()
    for bn in (bottleneck_pool or []):
        if bn.id in seen_ids:
            continue
        if (south - 0.05) <= bn.lat <= (north + 0.05) and (west - 0.05) <= bn.lon <= (east + 0.05):
            matched_bns.append(bn)
            seen_ids.add(bn.id)

    anchors = {p.id: p for p in waypoints}
    return RegionSpec(
        name=f"custom_bbox_{bbox_key}",
        display_name="Custom Map Route",
        north=north,
        south=south,
        east=east,
        west=west,
        default_season="detroit_spring",
        reference_elevation_m=climate_reference_elevation_m(0.5 * (south + north), 0.5 * (west + east)),
        bottlenecks=matched_bns,
        anchors=anchors,
    )
