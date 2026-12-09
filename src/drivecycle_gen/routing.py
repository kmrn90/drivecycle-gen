"""Pluggable routing backends (OSMnx v0 + Valhalla v1 interface)."""

from __future__ import annotations

import hashlib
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
from drivecycle_gen.models import GeoPoint, RegionSpec, Route, RouteSegment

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
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.elevation_provider = elevation_provider or MetroDetroitTerrainProvider()
        self._graphs: dict[str, nx.MultiDiGraph] = {}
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

    def route(
        self,
        origin: GeoPoint,
        destination: GeoPoint,
        region: RegionSpec,
        weight: str = "travel_time",
    ) -> Route:
        key = (region.name, origin.id, destination.id, weight)
        if key in self._route_cache:
            return self._route_cache[key]

        G = self.ensure_graph(region)
        orig_node = self._nearest_node(G, origin.lat, origin.lon)
        dest_node = self._nearest_node(G, destination.lat, destination.lon)
        if orig_node == dest_node:
            raise ValueError(f"Origin {origin.id!r} and destination {destination.id!r} snapped to the same node.")

        node_path = nx.shortest_path(G, orig_node, dest_node, weight=weight)
        coords = [(float(G.nodes[n]["y"]), float(G.nodes[n]["x"])) for n in node_path]

        raw_edges: list[dict[str, Any]] = []
        lengths: list[float] = []
        bearings: list[float] = []

        for u, v in zip(node_path[:-1], node_path[1:]):
            edge_dict = G.get_edge_data(u, v)
            best_edge = min(edge_dict.values(), key=lambda d: float(d.get(weight, d.get("length", 1e9))))
            length_m = max(1.0, float(best_edge.get("length", 10.0)))
            lat_u, lon_u = float(G.nodes[u]["y"]), float(G.nodes[u]["x"])
            lat_v, lon_v = float(G.nodes[v]["y"]), float(G.nodes[v]["x"])
            raw_edges.append(best_edge)
            lengths.append(length_m)
            bearings.append(_bearing_deg(lat_u, lon_u, lat_v, lon_v))

        node_elevs = self.elevation_provider.get_elevations(coords)
        smooth_elevs, grades_pct = compute_smoothed_grades(np.asarray(lengths, dtype=float), node_elevs)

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
            turn_angle = _angle_diff_deg(bearings[i], bearings[i + 1]) if i + 1 < len(bearings) else 0.0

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
        self._route_cache[key] = route
        return route


class ValhallaRouteProvider(RouteProvider):
    """Valhalla HTTP routing client (MIT) for multi-state commutes and road trips.

    Calls a local or remote Valhalla instance (`/route` + `/height`) and translates
    maneuvers/shape into the exact same `Route` model used by `OSMnxRouteProvider`.
    """

    provider_name: str = "valhalla"

    def __init__(self, base_url: str = "http://localhost:8002", cache_dir: Path | str = "cache") -> None:
        self.base_url = base_url.rstrip("/")
        self.cache_dir = Path(cache_dir) / "valhalla"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def route(
        self,
        origin: GeoPoint,
        destination: GeoPoint,
        region: RegionSpec,
        weight: str = "travel_time",
    ) -> Route:
        key = hashlib.sha256(
            f"{origin.lat:.5f},{origin.lon:.5f}->{destination.lat:.5f},{destination.lon:.5f}".encode()
        ).hexdigest()[:16]
        cache_file = self.cache_dir / f"route_{key}.json"
        if cache_file.exists():
            return Route.model_validate_json(cache_file.read_text())

        req = {
            "locations": [
                {"lat": origin.lat, "lon": origin.lon},
                {"lat": destination.lat, "lon": destination.lon},
            ],
            "costing": "auto",
            "units": "kilometers",
            "directions_options": {"units": "kilometers"},
        }
        resp = requests.post(f"{self.base_url}/route", json=req, timeout=20.0)
        resp.raise_for_status()
        trip = resp.json()["trip"]
        leg = trip["legs"][0]
        maneuvers = leg["maneuvers"]

        segments: list[RouteSegment] = []
        total_dist = 0.0
        total_time = 0.0
        for m in maneuvers:
            length_m = max(1.0, float(m.get("length", 0.0)) * 1000.0)
            dur_s = max(1.0, float(m.get("time", 1.0)))
            spd = min(36.0, max(3.0, length_m / dur_s))
            total_dist += length_m
            total_time += dur_s
            segments.append(
                RouteSegment(
                    length_m=length_m,
                    speed_limit_mps=spd,
                    highway_type="motorway" if spd >= 24.0 else "primary",
                    road_name=", ".join(m.get("street_names", [])),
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
        return route
