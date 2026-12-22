"""Real fuel stations and fast chargers along a whole route, for planning stops ahead.

In North America and Europe they come from the lists in the package (see `station_lists`), without any request.
Elsewhere they are looked up in OpenStreetMap, through Overpass and Photon, and the answers are cached under `cache/stations/`.
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import requests

from drivecycle_gen.cachefile import read_json_cache, write_json_cache
from drivecycle_gen.models import StationRecord
from drivecycle_gen.progress import check_active_cancelled, sleep_or_cancel
from drivecycle_gen.station_lists import covers, has_gaps, stations_near
from drivecycle_gen.stations import CLIENT_HEADERS, OVERPASS_URLS, StationFinder, _matches_kind

CorridorKind = Literal["fuel", "ev_dc_fast", "ev_l2"]

PHOTON_REVERSE_URL = "https://photon.komoot.io/reverse"
# How far from the route stations are collected. Planning prefers the ones right beside it.
CORRIDOR_RADIUS_KM: dict[str, float] = {"ev_dc_fast": 8.0, "fuel": 4.0, "ev_l2": 5.0}
_OVERPASS_CHUNK_KM = 200.0
_PHOTON_STEP_KM = 10.0
_OUTAGE_COOLDOWN_S = 300.0
_EARTH_M = 6_371_000.0
_DC_SOCKETS = "type1_combo|type2_combo|nacs|chademo|tesla_supercharger|tesla_supercharger_ccs|ccs"
_DC_NETWORKS = "supercharger|electrify|evgo|ionna|francis|fast charg|ionity|fastned|gridserve"


@dataclass(frozen=True)
class RouteStation:
    """A station and where the route passes it."""

    record: StationRecord
    pos_m: float
    offset_km: float


def _xy_m(lat: np.ndarray, lon: np.ndarray, lat0: float) -> tuple[np.ndarray, np.ndarray]:
    k = math.pi / 180.0 * _EARTH_M
    return np.asarray(lon, dtype=float) * k * math.cos(math.radians(lat0)), np.asarray(lat, dtype=float) * k


def _simplify(lat: np.ndarray, lon: np.ndarray, tol_m: float = 800.0) -> np.ndarray:
    """Indices of the points that keep the line within `tol_m` of the original (Douglas-Peucker)."""
    x, y = _xy_m(lat, lon, float(np.mean(lat)))
    keep, stack = {0, len(lat) - 1}, [(0, len(lat) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        dx, dy = x[b] - x[a], y[b] - y[a]
        px, py = x[a + 1 : b] - x[a], y[a + 1 : b] - y[a]
        t = np.clip((px * dx + py * dy) / max(dx * dx + dy * dy, 1e-9), 0.0, 1.0)
        off = np.hypot(px - t * dx, py - t * dy)
        k = int(np.argmax(off))
        if off[k] > tol_m:
            keep.add(a + 1 + k)
            stack += [(a, a + 1 + k), (a + 1 + k, b)]
    return np.array(sorted(keep), dtype=int)


def place_on_route(
    records: list[StationRecord], lat: np.ndarray, lon: np.ndarray, cum_m: np.ndarray, radius_km: float
) -> list[RouteStation]:
    """Where the route passes each station, in route order. A route that comes by twice gives two entries."""
    out: list[RouteStation] = []
    if len(lat) < 2:
        return out
    for rec in records:
        x, y = _xy_m(lat, lon, rec.lat)
        sx, sy = (float(v) for v in _xy_m(np.array(rec.lat), np.array(rec.lon), rec.lat))
        dx, dy = np.diff(x), np.diff(y)
        t = np.clip(((sx - x[:-1]) * dx + (sy - y[:-1]) * dy) / np.maximum(dx * dx + dy * dy, 1e-9), 0.0, 1.0)
        off = np.hypot(x[:-1] + t * dx - sx, y[:-1] + t * dy - sy)
        pos = cum_m[:-1] + t * np.diff(cum_m)
        near = np.flatnonzero(off <= radius_km * 1000.0)
        if len(near) == 0:
            continue
        for group in np.split(near, np.flatnonzero(np.diff(pos[near]) > 40_000.0) + 1):
            k = int(group[np.argmin(off[group])])
            out.append(RouteStation(record=rec, pos_m=float(pos[k]), offset_km=round(float(off[k]) / 1000.0, 2)))
    return sorted(out, key=lambda s: s.pos_m)


class CorridorStations:
    """Looks up the real stations along a route, and remembers what it has already fetched."""

    def __init__(self, cache_dir: Path | str = "cache") -> None:
        self.cache_dir = Path(cache_dir) / "stations"
        self._records: dict[str, dict[str, StationRecord]] = {"fuel": {}, "ev_dc_fast": {}, "ev_l2": {}}
        # (points, whether the answer is complete) of the line pieces looked up so far
        self._covered: dict[str, list[tuple[np.ndarray, np.ndarray, bool]]] = {"fuel": [], "ev_dc_fast": [], "ev_l2": []}
        self._down_until: dict[str, float] = {}
        # What the results should say about the search: an answer was missing or partial, and how often the
        # planner found no charger in reach
        self.incomplete = False
        self.gaps = 0
        # Fast chargers were looked up where the list in the package is known to lack many
        self.partial_list = False

    def along(
        self,
        lat: np.ndarray,
        lon: np.ndarray,
        cum_m: np.ndarray,
        kind: CorridorKind,
        lo_m: float = 0.0,
        hi_m: float = math.inf,
        radius_km: float | None = None,
    ) -> tuple[list[RouteStation], bool]:
        """Stations between `lo_m` and `hi_m` along the route, and whether that list can be trusted to be complete.

        `radius_km` looks further from the route than usual, for a driver with no charger beside it. Only the
        lists in the package reach that far; a live search keeps to its own width.
        """
        lo_m, hi_m = max(0.0, lo_m), min(float(cum_m[-1]), hi_m)
        if hi_m <= lo_m or len(lat) < 2:
            return [], True
        # Even spacing: a straight stretch may have no route point for many km
        at = np.unique(np.concatenate([np.arange(lo_m, hi_m, 1000.0), [hi_m]]))
        p_lat, p_lon = np.interp(at, cum_m, lat), np.interp(at, cum_m, lon)
        usual_km = CORRIDOR_RADIUS_KM[kind]
        radius_km = usual_km if radius_km is None else max(radius_km, usual_km)
        complete = self._fetch_missing(p_lat, p_lon, kind, radius_km)
        self.incomplete |= not complete and kind != "ev_l2"
        self.partial_list |= kind == "ev_dc_fast" and bool(has_gaps(kind, p_lat, p_lon).any())
        pad = max(0.2, 1.2 * radius_km / 111.0)
        box = (p_lat.min() - pad, p_lat.max() + pad, p_lon.min() - 2 * pad, p_lon.max() + 2 * pad)
        records = [r for r in self._records[kind].values() if box[0] <= r.lat <= box[1] and box[2] <= r.lon <= box[3]]
        inside = (cum_m > lo_m) & (cum_m < hi_m)
        w_cum = np.concatenate([[lo_m], cum_m[inside], [hi_m]])
        return place_on_route(records, np.interp(w_cum, cum_m, lat), np.interp(w_cum, cum_m, lon), w_cum, radius_km), complete

    def _fetch_missing(self, lat: np.ndarray, lon: np.ndarray, kind: CorridorKind, radius_km: float | None = None) -> bool:
        """Fetch the parts of the line not looked up yet; True when the whole line has a complete answer."""
        bundled, complete = covers(kind, lat, lon), True
        if bundled.any():
            # The points are 1 km apart, so half a km more finds everything within the radius of the line
            found = stations_near(kind, lat[bundled], lon[bundled], (radius_km or CORRIDOR_RADIUS_KM[kind]) + 0.5)
            self._records[kind].update({r.id: r for r in found})
        if kind == "ev_l2":
            return bool(bundled.all())  # only from the list: an overnight stop can do without
        todo = ~bundled
        for c_lat, c_lon, ok in self._covered[kind]:
            hit = self._near_line(lat, lon, c_lat, c_lon) & todo
            if hit.any():
                todo &= ~hit
                complete &= ok
        for run in np.split(np.arange(len(lat)), np.flatnonzero(np.diff(todo.astype(int))) + 1):
            if not todo[run[0]]:
                continue
            records, ok = self._fetch(lat[run], lon[run], kind)
            self._records[kind].update({r.id: r for r in records})
            self._covered[kind].append((lat[run], lon[run], ok))
            complete &= ok
        return complete

    @staticmethod
    def _near_line(lat: np.ndarray, lon: np.ndarray, c_lat: np.ndarray, c_lon: np.ndarray) -> np.ndarray:
        """Which points lie on the (1 km spaced) line already covered, give or take a small detour."""
        out = np.zeros(len(lat), dtype=bool)
        for lo in range(0, len(lat), 400):
            sl = slice(lo, lo + 400)
            mid = float(np.mean(lat[sl]))
            x, y = _xy_m(lat[sl], lon[sl], mid)
            cx, cy = _xy_m(c_lat, c_lon, mid)
            out[sl] = np.min(np.hypot(x[:, None] - cx[None, :], y[:, None] - cy[None, :]), axis=1) <= 2500.0
        return out

    def _fetch(self, lat: np.ndarray, lon: np.ndarray, kind: CorridorKind) -> tuple[list[StationRecord], bool]:
        records: list[StationRecord] = []
        complete = True
        chunk = max(2, int(_OVERPASS_CHUNK_KM))
        for lo in range(0, len(lat), chunk):
            check_active_cancelled()
            c_lat, c_lon = lat[lo : lo + chunk + 1], lon[lo : lo + chunk + 1]
            # Photon answers in half a second and knows every fuel station, but not a charger's power or plugs
            order = (("photon", self._ask_photon), ("overpass", self._ask_overpass))
            for name, ask in order if kind == "fuel" else order[::-1]:
                found = self._cached(name, c_lat, c_lon, kind, ask)
                if found is not None:
                    records += found
                    complete &= kind == "fuel" or name == "overpass"
                    break
            else:
                complete = False
        return records, complete

    def _cached(self, source: str, lat: np.ndarray, lon: np.ndarray, kind: CorridorKind, ask: Any) -> list[StationRecord] | None:
        """Stations along the line from `source`: from disk, or asked for now. None when there is no answer."""
        keep = _simplify(lat, lon)
        line = [(round(float(a), 4), round(float(o), 4)) for a, o in zip(lat[keep], lon[keep])]
        key = hashlib.sha256(f"{kind}|{CORRIDOR_RADIUS_KM[kind]}|{line}".encode()).hexdigest()[:20]
        path = self.cache_dir / f"route_{source}_{key}.json"
        raw = read_json_cache(path)
        if isinstance(raw, list):
            try:
                return [StationRecord(**item) for item in raw]
            except (TypeError, ValueError):
                pass
        if time.monotonic() < self._down_until.get(source, 0.0):
            return None
        check_active_cancelled()
        try:
            records = ask(line, kind)
        except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError):
            records = None
        if records is None:
            self._down_until[source] = time.monotonic() + _OUTAGE_COOLDOWN_S
            return None
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            write_json_cache(path, [r.model_dump() for r in records])
        except OSError:
            pass
        return records

    def _ask_overpass(self, line: list[tuple[float, float]], kind: CorridorKind) -> list[StationRecord] | None:
        near = f"(around:{CORRIDOR_RADIUS_KM[kind] * 1000.0:.0f}," + ",".join(f"{lat},{lon}" for lat, lon in line) + ")"
        if kind == "fuel":
            body = f'nwr["amenity"="fuel"]{near};'
        else:
            station = 'nwr["amenity"="charging_station"]'
            body = (
                f'{station}[~"^socket:({_DC_SOCKETS})$"~"."]{near};'
                f'{station}[~"^(name|brand|network|operator)$"~"{_DC_NETWORKS}",i]{near};'
            )
        query = f"[out:json][timeout:25];({body});out center;"
        for url in OVERPASS_URLS:
            check_active_cancelled()
            try:
                resp = requests.post(url, data={"data": query}, headers=CLIENT_HEADERS, timeout=(5.0, 30.0))
                resp.raise_for_status()
                payload = resp.json()
            except (requests.RequestException, ValueError):
                continue
            if payload.get("remark"):  # ran out of time or memory: the list is cut short
                continue
            elements = [
                el for el in payload.get("elements", [])
                if (el.get("tags") or {}).get("access") not in ("private", "no") and (el.get("tags") or {}).get("hgv") != "only"
            ]
            lat0, lon0 = line[0]
            return [r for r in StationFinder._records_from_elements(elements, lat0, lon0) if _matches_kind(r, kind)]
        return None

    def _ask_photon(self, line: list[tuple[float, float]], kind: CorridorKind) -> list[StationRecord] | None:
        lat, lon = (np.array(v, dtype=float) for v in zip(*line))
        x, y = _xy_m(lat, lon, float(np.mean(lat)))
        cum = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
        n = max(1, math.ceil(cum[-1] / (_PHOTON_STEP_KM * 1000.0)))
        at = (np.arange(n) + 0.5) * cum[-1] / n
        found: dict[str, StationRecord] = {}
        for k, (p_lat, p_lon) in enumerate(zip(np.interp(at, cum, lat), np.interp(at, cum, lon))):
            if k:
                sleep_or_cancel(0.2)
            for rec in ask_photon_near(float(p_lat), float(p_lon), kind, CORRIDOR_RADIUS_KM[kind] + 3.0):
                found[rec.id] = rec
        return [r for r in found.values() if _matches_kind(r, kind)]


def ask_photon_near(lat: float, lon: float, kind: str, radius_km: float) -> list[StationRecord]:
    """Up to 50 fuel or charging stations around a point. Raises when the service does not answer."""
    amenity = "fuel" if kind == "fuel" else "charging_station"
    resp = requests.get(
        PHOTON_REVERSE_URL,
        params={"lat": f"{lat:.4f}", "lon": f"{lon:.4f}", "radius": f"{radius_km:g}", "osm_tag": f"amenity:{amenity}", "limit": "50"},
        headers=CLIENT_HEADERS,
        timeout=(4.0, 12.0),
    )
    resp.raise_for_status()
    elements = []
    for f in resp.json()["features"]:
        props, (f_lon, f_lat) = f["properties"], f["geometry"]["coordinates"][:2]
        kind_name = {"N": "node", "W": "way", "R": "relation"}.get(str(props.get("osm_type")), "node")
        tags = {"amenity": amenity, **({"name": props["name"]} if props.get("name") else {})}
        elements.append({"type": kind_name, "id": props.get("osm_id", 0), "lat": f_lat, "lon": f_lon, "tags": tags})
    return [r.model_copy(update={"source": "photon"}) for r in StationFinder._records_from_elements(elements, lat, lon)]
