"""Any-city fleet region & real-POI (offices, stores, neighborhoods) discovery via cached OSM Photon + Overpass."""

from __future__ import annotations

import hashlib
import math
import time
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Literal, NamedTuple

import numpy as np
import requests

from drivecycle_gen.cachefile import read_json_cache, write_json_cache
from drivecycle_gen.geocoding import reverse_geocode
from drivecycle_gen.models import GeoPoint, RegionSpec
from drivecycle_gen.personas import FLEET_ARCHETYPES, sample_weighted_key
from drivecycle_gen.progress import check_active_cancelled, get_active_progress, sleep_or_cancel
from drivecycle_gen.regions import REGIONS
from drivecycle_gen.stations import OVERPASS_URLS, StationFinder
from drivecycle_gen.weather import climate_reference_elevation_m

_EARTH_KM = 6371.0
_USER_AGENT = "drivecycle-gen/0.1 (https://github.com/kmrn90/drivecycle-gen; MIT)"
WORKPLACE_CHARGER_PROB = 0.20  # Workplace L2 chargers are rare (~20% of offices/campuses)


def _workplace_charger_kw(
    lat: float,
    lon: float,
    rng: np.random.Generator,
    *,
    check_real: bool = False,
    cache_dir: Path | str = "cache",
) -> float:
    """Return workplace L2 charger power (7.2 kW) only if the workplace actually has chargers (~20% rare)."""
    if check_real:
        try:
            finder = StationFinder(cache_dir=cache_dir, use_overpass=True)
            st = finder.find_nearest(lat, lon, kind="ev_l2", max_radius_km=0.6)
            if st is None:
                st = finder.find_nearest(lat, lon, kind="ev_dc_fast", max_radius_km=0.6)
            if st is not None:
                return 7.2
            # "No charger here" only counts when the station service answered. While it is down the lookup
            # finds nothing anywhere, and that used to leave every checked workplace without a charger.
            if time.monotonic() >= finder._outage_until:
                return 0.0
        except Exception:
            pass
    return 7.2 if float(rng.random()) < WORKPLACE_CHARGER_PROB else 0.0


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * _EARTH_KM * math.asin(min(1.0, math.sqrt(a)))


def _offset_latlon(lat: float, lon: float, dist_km: float, bearing_rad: float) -> tuple[float, float]:
    dlat = (dist_km * math.cos(bearing_rad)) / 111.32
    cos_lat = max(0.15, math.cos(math.radians(lat)))
    dlon = (dist_km * math.sin(bearing_rad)) / (111.32 * cos_lat)
    return round(lat + dlat, 5), round(lon + dlon, 5)


_NON_RESIDENTIAL_ROAD_RE = re.compile(
    r"(?i)\b(i-\d+|us-?\d+|sr-?\d+|il-?\d+|mi-?\d+|co-?\d+|tx-?\d+|"
    r"interstate|freeway|expressway|tollway|turnpike|parkway|motorway|"
    r"beltway|bypass|skyway|causeway|lake shore|lakeshore|highway|hwy)\b"
)


def _check_road_feasibility_osrm(
    lat: float,
    lon: float,
    role: Literal["home", "work", "store", "excursion"] = "home",
    max_snap_m: float | None = None,
    timeout_s: float = 3.5,
) -> tuple[bool, float, float, float, str]:
    """Verify `(lat, lon)` sits on drivable land (not water, open field, or impassable terrain) via OSRM /nearest.

    Returns `(feasible, snap_lat, snap_lon, snap_dist_m, road_name)`.
    If OSRM is unreachable, returns `(True, round(lat, 5), round(lon, 5), -1.0, "")` so offline flows degrade safely.
    """
    limit_m = max_snap_m if max_snap_m is not None else (260.0 if role == "home" else (380.0 if role in ("work", "store") else 650.0))
    base = (os.environ.get("DRIVECYCLE_OSRM_URL") or "https://router.project-osrm.org").rstrip("/")
    try:
        resp = requests.get(
            f"{base}/nearest/v1/driving/{lon:.5f},{lat:.5f}",
            params={"number": "1"},
            timeout=(2.5, timeout_s),
        )
        if resp.ok:
            wps = resp.json().get("waypoints") or []
            if wps and wps[0].get("location"):
                s_lon, s_lat = wps[0]["location"]
                dist_m = float(wps[0].get("distance", 99999.0))
                road_name = str(wps[0].get("name") or "").strip()
                if dist_m > limit_m:
                    return False, round(float(s_lat), 5), round(float(s_lon), 5), dist_m, road_name
                if role == "home" and road_name and _NON_RESIDENTIAL_ROAD_RE.search(road_name):
                    return False, round(float(s_lat), 5), round(float(s_lon), 5), dist_m, road_name
                return True, round(float(s_lat), 5), round(float(s_lon), 5), dist_m, road_name
    except Exception:
        pass
    return True, round(lat, 5), round(lon, 5), -1.0, ""


def _is_land_use_compatible(
    lat: float,
    lon: float,
    role: Literal["home", "work", "store"],
    workplaces: list[dict[str, Any]] | None = None,
    stores: list[dict[str, Any]] | None = None,
    shared_workplace: dict[str, Any] | None = None,
    existing_same: list[tuple[float, float]] | None = None,
) -> bool:
    """Enforce land-use separation: residential homes stay clear of workplace/office zones and retail cores."""
    if role == "home":
        if shared_workplace is not None:
            if _haversine_km(lat, lon, float(shared_workplace["lat"]), float(shared_workplace["lon"])) < 1.8:
                return False
        for wp in (workplaces or []):
            if _haversine_km(lat, lon, float(wp["lat"]), float(wp["lon"])) < 0.60:
                return False
        for st in (stores or []):
            if _haversine_km(lat, lon, float(st["lat"]), float(st["lon"])) < 0.22:
                return False
        for ela, elo in (existing_same or []):
            if _haversine_km(lat, lon, ela, elo) < 0.35:
                return False
    elif role == "work":
        for ela, elo in (existing_same or []):
            if _haversine_km(lat, lon, ela, elo) < 0.45:
                return False
    elif role == "store":
        for ela, elo in (existing_same or []):
            if _haversine_km(lat, lon, ela, elo) < 0.35:
                return False
    return True


def _sample_feasible_land_point(
    center_lat: float,
    center_lon: float,
    rad_km: float,
    role: Literal["home", "work", "store"],
    rng: np.random.Generator,
    land_seeds: list[tuple[float, float]],
    workplaces: list[dict[str, Any]] | None = None,
    stores: list[dict[str, Any]] | None = None,
    shared_workplace: dict[str, Any] | None = None,
    existing_same: list[tuple[float, float]] | None = None,
    use_osrm: bool = True,
    near_known_land: bool = False,
    max_attempts: int = 10,
) -> tuple[float, float, str]:
    """Sample a geographically feasible point on drivable land respecting land-use separation.

    When real land POIs (`land_seeds`) exist, candidates stay anchored to known land sectors rather than
    sampling blindly in a 360-degree circle (which shoots into lakes/oceans for coastal cities like Chicago).

    `near_known_land` says the seeds are real places: a point that gets no road check (`use_osrm=False`, past
    the per-fleet limit on road lookups) is then placed beside one of them, or it could end up in a lake. A
    fully offline fleet has only made-up seeds, so it keeps spreading over the whole circle.
    """
    best_pt: tuple[float, float, str] | None = None
    best_dist_m = 1e9
    # (a cross-country region's seeds span the continent: only the ones around this centre count)
    local_seeds = [s for s in land_seeds if _haversine_km(center_lat, center_lon, s[0], s[1]) <= 1.5 * rad_km]
    unchecked_near_land = near_known_land and not use_osrm and bool(local_seeds)
    for attempt in range(max_attempts):
        use_seed = unchecked_near_land or (len(local_seeds) >= 6 and (attempt % 3 == 2))
        if use_seed:
            s_lat, s_lon = local_seeds[int(rng.integers(0, len(local_seeds)))]
            if unchecked_near_land:
                # A little wider each try, to get clear of the workplace the seed may be
                jitter_km = float(rng.uniform(0.4, 1.2 + 0.25 * attempt))
            else:
                jitter_km = float(rng.uniform(1.5, min(6.5, rad_km * 0.30))) if role == "home" else float(rng.uniform(1.2, min(5.0, rad_km * 0.25)))
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            cand_lat, cand_lon = _offset_latlon(s_lat, s_lon, jitter_km, ang)
        else:
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            dist = float(rng.uniform(0.14 * rad_km, 0.82 * rad_km))
            cand_lat, cand_lon = _offset_latlon(center_lat, center_lon, dist, ang)

        if not _is_land_use_compatible(
            cand_lat, cand_lon, role,
            workplaces=workplaces, stores=stores,
            shared_workplace=shared_workplace, existing_same=existing_same,
        ):
            continue

        if use_osrm:
            ok, slat, slon, d_m, rname = _check_road_feasibility_osrm(cand_lat, cand_lon, role=role)
            if ok and _is_land_use_compatible(
                slat, slon, role,
                workplaces=workplaces, stores=stores,
                shared_workplace=shared_workplace, existing_same=existing_same,
            ):
                return slat, slon, rname
            # A home is never left on a road it was turned away from for being a freeway or highway
            on_highway = role == "home" and bool(rname) and bool(_NON_RESIDENTIAL_ROAD_RE.search(rname))
            if d_m >= 0 and not on_highway and d_m < best_dist_m and _is_land_use_compatible(
                slat, slon, role,
                workplaces=workplaces, stores=stores,
                shared_workplace=shared_workplace, existing_same=None,
            ):
                best_dist_m = d_m
                best_pt = (slat, slon, rname)
        else:
            return cand_lat, cand_lon, ""

    if best_pt is not None:
        return best_pt
    if local_seeds:
        s_lat, s_lon = local_seeds[int(rng.integers(0, len(local_seeds)))]
        cand_lat, cand_lon = _offset_latlon(s_lat, s_lon, 0.85, float(rng.uniform(0.0, 2.0 * math.pi)))
        return cand_lat, cand_lon, ""
    ang = float(rng.uniform(0.0, 2.0 * math.pi))
    cand_lat, cand_lon = _offset_latlon(center_lat, center_lon, rad_km * 0.35, ang)
    return cand_lat, cand_lon, ""


# Most points the public OSRM table service takes in one request
_TABLE_MAX_POINTS = 100


class _RoadLeg(NamedTuple):
    """The drive to a point: whether it is sensible for the distance, its length, and the road at its end."""

    ok: bool
    km: float
    lat: float
    lon: float
    road: str


def _road_legs(
    sources: list[tuple[float, float]],
    destinations: list[tuple[float, float]],
    cache_dir: Path | str,
    max_snap_m: float = 650.0,
) -> list[list[_RoadLeg]] | None:
    """Drives from every source to every destination, by road; None when the routing service does not answer.

    A drive is not `ok` when there is no road, when the point is farther than `max_snap_m` from one, or when the
    way is far too long or slow for the straight-line distance: across a bay with no bridge, or by ferry.
    """
    out: list[list[_RoadLeg]] = [[] for _ in sources]
    if not sources or not destinations:
        return out
    base = (os.environ.get("DRIVECYCLE_OSRM_URL") or "https://router.project-osrm.org").rstrip("/")
    n_src = len(sources)
    step = max(1, _TABLE_MAX_POINTS - n_src)
    for lo in range(0, len(destinations), step):
        check_active_cancelled()
        part = destinations[lo : lo + step]
        coords = ";".join(f"{lon:.5f},{lat:.5f}" for lat, lon in [*sources, *part])
        key = hashlib.sha256(f"{base}|{n_src}|{coords}".encode()).hexdigest()[:20]
        cache_file = Path(cache_dir) / "osrm" / f"table_{key}.json"
        table = read_json_cache(cache_file)
        if not isinstance(table, dict):
            params = {
                "annotations": "duration,distance",
                "sources": ";".join(str(i) for i in range(n_src)),
                "destinations": ";".join(str(n_src + i) for i in range(len(part))),
            }
            for wait_s in (0.0, 2.0):
                try:
                    if wait_s:
                        sleep_or_cancel(wait_s)
                    resp = requests.get(f"{base}/table/v1/driving/{coords}", params=params, timeout=(3.0, 15.0))
                    table = resp.json() if resp.ok else None
                except (requests.RequestException, ValueError):
                    return None
                if resp.status_code not in (429, 502, 503, 504):
                    break
            if not (
                isinstance(table, dict)
                and table.get("code") == "Ok"
                and all(len(table.get(k) or []) == n_src for k in ("distances", "durations"))
                and len(table.get("destinations") or []) == len(part)
            ):
                return None
            try:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                write_json_cache(cache_file, table)
            except OSError:
                pass
        for i, (s_lat, s_lon) in enumerate(sources):
            for k, (d_lat, d_lon) in enumerate(part):
                metres, seconds, wp = table["distances"][i][k], table["durations"][i][k], table["destinations"][k]
                line_km = _haversine_km(s_lat, s_lon, d_lat, d_lon)
                km = math.inf if metres is None or seconds is None else float(metres) / 1000.0
                ok = (
                    km <= 2.0 * line_km + 8.0
                    and float(seconds) / 60.0 <= 1.8 * line_km + 12.0
                    and float(wp.get("distance") or 0.0) <= max_snap_m
                )
                w_lon, w_lat = wp.get("location") or (d_lon, d_lat)
                out[i].append(_RoadLeg(ok, km, round(float(w_lat), 5), round(float(w_lon), 5), str(wp.get("name") or "").strip()))
    return out


def _reachable(
    refs: list[tuple[float, float]], pts: list[tuple[float, float]], cache_dir: Path | str, max_snap_m: float = 650.0
) -> list[_RoadLeg] | None:
    """One leg per point, `ok` only when the drive to it is sensible from every reference point."""
    legs = _road_legs(refs, pts, cache_dir, max_snap_m=max_snap_m)
    if legs is None:
        return None
    return [legs[0][k]._replace(ok=all(row[k].ok for row in legs)) for k in range(len(pts))]


def _drop_unreachable(centre: tuple[float, float], places: list[dict[str, Any]], cache_dir: Path | str) -> list[dict[str, Any]]:
    """The places with a sensible drive from the city centre (all of them when that cannot be told)."""
    legs = _reachable([centre], [(float(p["lat"]), float(p["lon"])) for p in places], cache_dir)
    return [p for p, leg in zip(places, legs or []) if leg.ok] or places


def _move_to_reachable_land(
    refs: list[tuple[float, float]],
    rad_km: float,
    role: Literal["home", "work", "store"],
    rng: np.random.Generator,
    places: list[dict[str, Any]],
    good_land: list[tuple[float, float]],
    cache_dir: Path | str,
    **land_use: Any,
) -> None:
    """Put made-up `places` on the road nearest them, and move those with no sensible drive from `refs`.

    A point beside a road is not enough: that road can be on the far side of a bay, hours away by land.
    New spots are tried over the whole area first, then beside land known to be reachable (`good_land`).
    """
    movable = [p for p in places if p.get("invented")]
    legs = _reachable(refs, [(p["lat"], p["lon"]) for p in movable], cache_dir)
    if legs is None:
        return
    placed = [(float(p["lat"]), float(p["lon"])) for p in places if not p.get("invented")]

    def _settle(p: dict[str, Any], leg: _RoadLeg) -> bool:
        on_highway = role == "home" and bool(_NON_RESIDENTIAL_ROAD_RE.search(leg.road))
        if not leg.ok or on_highway or not _is_land_use_compatible(leg.lat, leg.lon, role, existing_same=placed, **land_use):
            return False
        p.update({"lat": leg.lat, "lon": leg.lon, "road": leg.road})
        placed.append((leg.lat, leg.lon))
        return True

    bad = [p for p, leg in zip(movable, legs) if not _settle(p, leg)]
    seeds = [*good_land, *placed] or [refs[0]]
    for attempt in range(5):
        if not bad:
            return
        spots_each = max(1, min(4, (_TABLE_MAX_POINTS - len(refs)) // len(bad)))
        spots = [
            _sample_feasible_land_point(
                refs[0][0], refs[0][1], rad_km, role, rng,
                land_seeds=seeds, existing_same=placed, use_osrm=False, near_known_land=attempt >= 2, **land_use,
            )[:2]
            for _ in range(spots_each * len(bad))
        ]
        legs = _reachable(refs, spots, cache_dir)
        if legs is None:
            return
        still_bad = []
        for k, p in enumerate(bad):
            if not any(_settle(p, leg) for leg in legs[k * spots_each : (k + 1) * spots_each]):
                still_bad.append(p)
        bad = still_bad


def _reachable_excursion(
    centre: tuple[float, float],
    spot: tuple[float, float],
    bearing: float,
    rng: np.random.Generator,
    cache_dir: Path | str,
    fallback: tuple[float, float],
) -> tuple[float, float]:
    """`spot` on its nearest road, or another day-trip destination when there is no sensible drive to it.

    `fallback` is used where no road leads far out of town, as in Juneau.
    """
    legs = _reachable([centre], [spot], cache_dir, max_snap_m=3000.0)
    for attempt in range(6):
        if legs is None:
            return spot
        good = next((leg for leg in legs if leg.ok), None)
        if good is not None:
            return good.lat, good.lon
        # Look to the same side first, then all around and closer in (an island may be smaller than a day trip)
        spread = 0.7 if attempt < 2 else math.pi
        shrink = 0.8 ** max(0, attempt - 1)
        spots = [
            _offset_latlon(
                *centre, float(rng.uniform(62.0, 92.0)) * shrink, bearing + float(rng.uniform(-spread, spread))
            )
            for _ in range(16)
        ]
        legs = _reachable([centre], spots, cache_dir, max_snap_m=3000.0)
    good = next((leg for leg in legs or [] if leg.ok), None)
    return (good.lat, good.lon) if good is not None else fallback


def _snap_to_road_osrm(lat: float, lon: float, timeout_s: float = 4.0) -> tuple[float, float]:
    """Snap a coordinate to the nearest drivable road via public OSRM /nearest (best-effort)."""
    _, slat, slon, _, _ = _check_road_feasibility_osrm(lat, lon, role="excursion", max_snap_m=1e6, timeout_s=timeout_s)
    return slat, slon


def _dedupe_pois(items: list[dict[str, Any]], min_sep_km: float = 0.45, limit: int = 40) -> list[dict[str, Any]]:
    seen_names: set[str] = set()
    out: list[dict[str, Any]] = []
    for it in items:
        nm = str(it.get("name") or "").strip()
        if len(nm) < 2 or len(nm) > 64:
            continue
        norm = nm.lower()
        if norm in seen_names:
            continue
        lat, lon = float(it["lat"]), float(it["lon"])
        if any(_haversine_km(lat, lon, float(o["lat"]), float(o["lon"])) < min_sep_km for o in out):
            continue
        seen_names.add(norm)
        out.append({"name": nm, "lat": round(lat, 5), "lon": round(lon, 5), "category": str(it.get("category", ""))})
        if len(out) >= limit:
            break
    return out


def _photon_bbox_query(
    q: str,
    bbox_lonlat: str,
    osm_tag: str,
    limit: int = 12,
    timeout_s: float = 5.0,
) -> list[dict[str, Any]] | None:
    """Query Photon OSM search index bounded to `bbox_lonlat` (minLon,minLat,maxLon,maxLat) and `osm_tag`.

    Returns None when the service did not answer, which is not the same as answering with no places.
    """
    try:
        resp = requests.get(
            "https://photon.komoot.io/api",
            params={"q": q, "bbox": bbox_lonlat, "osm_tag": osm_tag, "limit": limit, "lang": "en"},
            headers={"User-Agent": _USER_AGENT},
            timeout=(3.0, timeout_s),
        )
        if not resp.ok:
            return None
        out: list[dict[str, Any]] = []
        for f in resp.json().get("features") or []:
            coords = (f.get("geometry") or {}).get("coordinates") or []
            props = f.get("properties") or {}
            name = str(props.get("name") or "").strip()
            if len(coords) < 2 or not name:
                continue
            out.append({
                "name": name,
                "lat": float(coords[1]),
                "lon": float(coords[0]),
                "category": str(props.get("osm_value") or osm_tag),
            })
        return out
    except Exception:
        return None


def _has_pois(pois: Any) -> bool:
    """A POI set worth using: the same test decides what is written to the cache and what is read back."""
    return isinstance(pois, dict) and bool(pois.get("workplaces") or pois.get("stores"))


def _pois_within(pois: dict[str, Any], lat: float, lon: float, radius_km: float) -> dict[str, Any] | None:
    """The part of a POI set cached for another centre that lies inside the area asked for now."""

    def near(rows: Any) -> list[dict[str, Any]]:
        kept = []
        for row in rows or []:
            try:
                if _haversine_km(lat, lon, float(row["lat"]), float(row["lon"])) <= radius_km:
                    kept.append(row)
            except (KeyError, TypeError, ValueError):
                continue
        return kept

    trimmed = {
        **pois,
        "center_lat": lat,
        "center_lon": lon,
        "radius_km": radius_km,
        "workplaces": near(pois.get("workplaces")),
        "stores": near(pois.get("stores")),
        "neighborhoods": near(pois.get("neighborhoods")),
    }
    return trimmed if _has_pois(trimmed) else None


def discover_city_pois(
    center_lat: float,
    center_lon: float,
    radius_km: float = 25.0,
    city_name: str = "",
    cache_dir: Path | str = "cache",
    use_overpass: bool = True,
    timeout_s: float = 10.0,
) -> dict[str, Any]:
    """Query and cache real named workplaces, stores, and neighborhoods within `radius_km`.

    Uses fast parallel OSM Photon `bbox` + `osm_tag` queries first (~0.8s, reliable globally),
    falling back to `node`-only OSM Overpass mirrors if needed.
    """
    check_active_cancelled()
    cdir = Path(cache_dir) / "city_pois"
    cdir.mkdir(parents=True, exist_ok=True)
    lat_r = round(float(center_lat), 3)
    lon_r = round(float(center_lon), 3)
    rad_r = int(round(max(8.0, min(60.0, float(radius_km)))))
    key = hashlib.sha256(f"pois_v3|{lat_r}|{lon_r}|{rad_r}".encode()).hexdigest()[:16]
    cache_file = cdir / f"pois_{key}.json"
    # Whatever was good enough to write is good enough to read: a city where only workplaces (or only
    # stores) were found used to be stored and then queried again, all 29 requests, on every call
    cached = read_json_cache(cache_file)
    if _has_pois(cached):
        return cached
    # Also remember any legacy v2 or nearby cached POI file as an instant fallback if Photon/Overpass is down
    nearby_fallback: dict[str, Any] | None = None
    key_v2 = hashlib.sha256(f"pois_v2|{lat_r}|{lon_r}|{rad_r}".encode()).hexdigest()[:16]
    cand_v2 = read_json_cache(cdir / f"pois_{key_v2}.json")
    if _has_pois(cand_v2):
        nearby_fallback = cand_v2
    if nearby_fallback is None:
        # A file cached for a nearby centre covers a different area (and maybe a larger radius): only the
        # places inside the area asked for now may be used, or a workplace turns up 75 km away
        best_d = 25.0
        for p in sorted(cdir.glob("pois_*.json")):
            try:
                cand = read_json_cache(p)
                if not _has_pois(cand):
                    continue
                d_km = _haversine_km(lat_r, lon_r, float(cand.get("center_lat", 999.0)), float(cand.get("center_lon", 999.0)))
                if d_km >= best_d:
                    continue
                trimmed = _pois_within(cand, lat_r, lon_r, float(rad_r))
                if trimmed is not None:
                    best_d = d_km
                    nearby_fallback = trimmed
            except Exception:
                continue

    workplaces: list[dict[str, Any]] = []
    stores: list[dict[str, Any]] = []
    neighborhoods: list[dict[str, Any]] = []
    source = "synthetic"
    photon_unanswered = 0
    photon_jobs = 0

    if use_overpass:
        dlat = min(rad_r, 40) / 111.32
        dlon = min(rad_r, 40) / (111.32 * max(0.15, math.cos(math.radians(lat_r))))
        bbox_ph = f"{lon_r - dlon:.4f},{lat_r - dlat:.4f},{lon_r + dlon:.4f},{lat_r + dlat:.4f}"
        city_tok = (city_name.split(",")[0].strip() if city_name else "") or "center"

        # 1. Fast parallel Photon OSM bbox+tag queries (~1.2s total, cached on disk)
        jobs: list[tuple[str, str, str, int]] = [
            ("work", city_tok, "office", 15),
            ("work", "center", "office", 15),
            ("work", "plaza", "office", 12),
            ("work", "tower", "office", 12),
            ("work", "group", "office", 12),
            ("work", "medical", "amenity:hospital", 12),
            ("work", "university", "amenity:university", 10),
            ("work", "tech", "office", 12),
            ("store", "market", "shop:supermarket", 15),
            ("store", "grocery", "shop:supermarket", 12),
            ("store", "store", "shop:department_store", 12),
            ("store", "center", "shop:mall", 12),
            ("store", "foods", "shop:supermarket", 10),
            ("store", "depot", "shop:doityourself", 10),
            ("hood", "north", "place:neighbourhood", 12),
            ("hood", "south", "place:neighbourhood", 12),
            ("hood", "east", "place:neighbourhood", 12),
            ("hood", "west", "place:neighbourhood", 12),
            ("hood", "park", "place:neighbourhood", 12),
            ("hood", "hills", "place:suburb", 12),
            ("hood", "heights", "place:neighbourhood", 12),
            ("hood", "creek", "place:neighbourhood", 12),
            ("hood", "ridge", "place:neighbourhood", 12),
            ("hood", "oak", "highway:residential", 12),
            ("hood", "maple", "highway:residential", 12),
            ("hood", "ave", "highway:residential", 12),
            ("hood", "dr", "highway:residential", 12),
            ("hood", "ln", "highway:residential", 12),
            ("hood", "lake", "place:suburb", 12),
        ]

        photon_jobs = len(jobs)
        answers: list[list[dict[str, Any]] | None] = [None] * len(jobs)
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = {
                pool.submit(_photon_bbox_query, q, bbox_ph, tag, lim, 5.0): job_idx
                for job_idx, (_kind, q, tag, lim) in enumerate(jobs)
            }
            for fut in as_completed(futs):
                check_active_cancelled()
                try:
                    answers[futs[fut]] = fut.result()
                except Exception:
                    answers[futs[fut]] = None
        # Merged in the order the queries are listed, not the order the answers arrived in: the lists are
        # cut to a limit below, so arrival order used to decide which places a fleet was built from
        for (kind, _q, _tag, _lim), rows in zip(jobs, answers):
            if rows is None:
                photon_unanswered += 1
                continue
            if kind == "work":
                workplaces.extend(rows)
            elif kind == "store":
                stores.extend(rows)
            else:
                neighborhoods.extend(rows)

        workplaces = _dedupe_pois(workplaces, min_sep_km=0.55, limit=48)
        stores = _dedupe_pois(stores, min_sep_km=0.55, limit=36)
        neighborhoods = _dedupe_pois(neighborhoods, min_sep_km=0.9, limit=56)
        if workplaces or stores:
            source = "osm_photon"

        # 2. Optional lightweight node-only Overpass supplement if Photon returned too few POIs
        if len(workplaces) < 4 or len(stores) < 4:
            bbox_op = f"{lat_r - dlat:.4f},{lon_r - dlon:.4f},{lat_r + dlat:.4f},{lon_r + dlon:.4f}"
            ql = (
                f"[out:json][timeout:10][bbox:{bbox_op}];("
                f'node["office"]["name"];'
                f'node["amenity"~"^(hospital|university|college)$"]["name"];'
                f'node["shop"~"^(supermarket|mall|department_store|doityourself|hardware)$"]["name"];'
                f'node["place"~"^(suburb|neighbourhood|quarter|town)$"]["name"];'
                f");out 160;"
            )
            elements: list[dict[str, Any]] = []
            for url in OVERPASS_URLS:
                check_active_cancelled()
                try:
                    resp = requests.post(
                        url,
                        data={"data": ql},
                        headers={"User-Agent": _USER_AGENT},
                        timeout=(4.0, timeout_s),
                    )
                    if not resp.ok:
                        continue
                    data_op = resp.json()
                    if data_op.get("elements"):
                        elements = data_op["elements"]
                        source = "osm_overpass" if source == "synthetic" else "osm_photon+overpass"
                        break
                except Exception:
                    continue

            for el in elements:
                tags = el.get("tags") or {}
                name = str(tags.get("name") or "").strip()
                lat_e, lon_e = el.get("lat"), el.get("lon")
                if not name or lat_e is None or lon_e is None:
                    continue
                rec = {"name": name, "lat": float(lat_e), "lon": float(lon_e)}
                if tags.get("place") in ("suburb", "neighbourhood", "quarter", "town"):
                    neighborhoods.append({**rec, "category": str(tags.get("place"))})
                elif tags.get("shop"):
                    stores.append({**rec, "category": str(tags.get("shop"))})
                else:
                    workplaces.append({**rec, "category": str(tags.get("office") or tags.get("amenity") or "office")})

            workplaces = _dedupe_pois(workplaces, min_sep_km=0.6, limit=30)
            stores = _dedupe_pois(stores, min_sep_km=0.6, limit=30)
            neighborhoods = _dedupe_pois(neighborhoods, min_sep_km=1.2, limit=35)

    if not workplaces and not stores and nearby_fallback is not None:
        return nearby_fallback

    result = {
        "center_lat": lat_r,
        "center_lon": lon_r,
        "radius_km": rad_r,
        "source": source,
        "workplaces": workplaces,
        "stores": stores,
        "neighborhoods": neighborhoods,
    }
    # A set built while a good part of the queries went unanswered is used for this run but not kept, so
    # one bad minute at the search service does not become the city's permanent place list
    mostly_answered = photon_unanswered * 4 <= photon_jobs
    if source != "synthetic" and _has_pois(result) and mostly_answered:
        try:
            write_json_cache(cache_file, result)
        except Exception:
            pass
    return result


def build_city_fleet_region(
    center_lat: float,
    center_lon: float,
    city_name: str,
    radius_km: float = 28.0,
    n_drivers: int = 6,
    dispersion: int = 5,
    dispersion_mode: Literal["both", "residential_only"] = "both",
    shared_workplace: dict[str, Any] | None = None,
    archetype_mix: dict[str, float] | None = None,
    rng: np.random.Generator | None = None,
    cache_dir: Path | str = "cache",
    use_overpass: bool = True,
    check_roads: bool | None = None,
) -> tuple[RegionSpec, list[dict[str, Any]], dict[str, Any]]:
    """Build a dynamic `RegionSpec` with real named offices, stores, and homes for any city on Earth.

    `dispersion` (1..10) controls how many distinct residential areas and offices/stores are sampled
    across `radius_km`. Setting `dispersion_mode="residential_only"` disperses homes across the metro
    area while assigning commuters to a single shared workplace.

    `check_roads` asks the routing service for the drives between places, so that nobody is given a home, an
    office or a store on the far side of water with no bridge. It follows `use_overpass` unless set.
    """
    if check_roads is None:
        check_roads = use_overpass
    rng = rng or np.random.default_rng(42)
    disp = int(np.clip(int(dispersion), 1, 10))
    disp_mode: Literal["both", "residential_only"] = (
        "residential_only" if dispersion_mode == "residential_only" else "both"
    )
    prog = get_active_progress()
    if prog is not None:
        prog.report(2.0, f"Discovering offices, stores & neighborhoods near {city_name}…", force=True)

    rad_km = float(np.clip(radius_km, 10.0, 60.0))
    pois = discover_city_pois(
        center_lat=center_lat,
        center_lon=center_lon,
        radius_km=rad_km,
        city_name=city_name,
        cache_dir=cache_dir,
        use_overpass=use_overpass,
    )

    workplaces = list(pois.get("workplaces") or [])
    stores = list(pois.get("stores") or [])
    neighborhoods = list(pois.get("neighborhoods") or [])
    centre = (float(center_lat), float(center_lon))
    check_roads = check_roads and _road_legs([centre], [centre], cache_dir) is not None
    # Made-up points are checked all together further down. Without that they are looked up one by one.
    check_singly = use_overpass and not check_roads
    if check_roads:
        if disp_mode == "residential_only" and isinstance(shared_workplace, dict) and None not in (
            shared_workplace.get("lat"), shared_workplace.get("lon")
        ):
            # A workplace the user picked across the water from the city centre: its staff live on its side
            picked = (float(shared_workplace["lat"]), float(shared_workplace["lon"]))
            leg = _reachable([centre], [picked], cache_dir, max_snap_m=3000.0)
            if leg is not None and not leg[0].ok:
                centre = picked
        if prog is not None:
            prog.report(60.0, f"Checking the roads between places in {city_name}…", force=True)
        workplaces, stores, neighborhoods = (_drop_unreachable(centre, g, cache_dir) for g in (workplaces, stores, neighborhoods))

    # Shuffle deterministically with rng so repeated seeds reproduce exact assignments
    if workplaces:
        workplaces = [workplaces[i] for i in rng.permutation(len(workplaces))]
    if stores:
        stores = [stores[i] for i in rng.permutation(len(stores))]
    if neighborhoods:
        neighborhoods = [neighborhoods[i] for i in rng.permutation(len(neighborhoods))]

    target_works = 1 if disp_mode == "residential_only" else max(2, int(round(disp * 2.5)))
    target_stores = max(4, int(round(6 + disp * 1.4)))
    n_home_hubs = min(n_drivers, max(2, disp * 4))

    # Collect verified land seeds (real OSM offices, stores, and neighborhoods) so fallbacks never shoot into lakes/oceans
    land_seeds: list[tuple[float, float]] = [
        (float(p["lat"]), float(p["lon"]))
        for p in (workplaces + stores + neighborhoods)
        if p.get("lat") is not None and p.get("lon") is not None
    ]

    # Guarantee enough workplaces and stores even in sparse or offline areas (masked to drivable land)
    short_city = city_name.split(",")[0].strip() or "Metro"
    dir_labels = ["Central", "North", "East", "South", "West", "Midtown", "Heights", "Parkway", "Uptown", "Westside", "Eastside", "Commons"]
    while len(workplaces) < target_works:
        idx_w = len(workplaces)
        existing_w = [(float(w["lat"]), float(w["lon"])) for w in workplaces]
        wlat, wlon, _ = _sample_feasible_land_point(
            center_lat, center_lon, rad_km, "work", rng,
            land_seeds=land_seeds, existing_same=existing_w,
            use_osrm=(check_singly and idx_w < 14), near_known_land=check_singly,
        )
        workplaces.append({
            "name": f"{short_city} {dir_labels[idx_w % len(dir_labels)]} Business Park",
            "invented": True,
            "lat": wlat,
            "lon": wlon,
            "category": "office",
        })
        land_seeds.append((wlat, wlon))

    store_fallbacks = ["Market Plaza", "Town Center Retail", "Crossing Shopping Center", "Commons Grocery", "Square Shops", "Promenade Retail", "Station Market", "Village Plaza"]
    while len(stores) < target_stores:
        idx_s = len(stores)
        existing_s = [(float(s["lat"]), float(s["lon"])) for s in stores]
        slat, slon, _ = _sample_feasible_land_point(
            center_lat, center_lon, rad_km, "store", rng,
            land_seeds=land_seeds, existing_same=existing_s,
            use_osrm=(check_singly and idx_s < 14), near_known_land=check_singly,
        )
        stores.append({
            "name": f"{short_city} {store_fallbacks[idx_s % len(store_fallbacks)]}",
            "invented": True,
            "lat": slat,
            "lon": slon,
            "category": "retail",
        })
        land_seeds.append((slat, slon))

    if disp_mode == "residential_only":
        if isinstance(shared_workplace, dict) and shared_workplace.get("lat") is not None and shared_workplace.get("lon") is not None:
            sw_lat = float(shared_workplace["lat"])
            sw_lon = float(shared_workplace["lon"])
            sw_name = str(shared_workplace.get("name") or f"Shared Workplace ({sw_lat:.4f}, {sw_lon:.4f})").strip()
            work_hubs = [{"name": sw_name, "lat": sw_lat, "lon": sw_lon, "category": "office"}]
            land_seeds.append((sw_lat, sw_lon))
        else:
            # Pick 1 flagship workplace nearest to the metro core so all commuters converge on a shared campus/office
            workplaces.sort(key=lambda w: _haversine_km(center_lat, center_lon, float(w["lat"]), float(w["lon"])))
            work_hubs = workplaces[:1]
    else:
        work_hubs = workplaces[: min(target_works, len(workplaces))]
    store_hubs = stores[: min(target_stores, len(stores))]

    home_refs = [centre]
    if check_roads:
        real_land = [(float(p["lat"]), float(p["lon"])) for p in (workplaces + stores + neighborhoods) if not p.get("invented")]
        for role, hubs in (("work", work_hubs), ("store", store_hubs)):
            _move_to_reachable_land([centre], rad_km, role, rng, hubs, real_land, cache_dir)  # type: ignore[arg-type]
        land_seeds = [*real_land, *((float(p["lat"]), float(p["lon"])) for p in (*work_hubs, *store_hubs))]
        if disp_mode == "residential_only" and work_hubs:
            # Homes must also reach the shared workplace, unless that itself is cut off from the city centre
            shared_pt = (float(work_hubs[0]["lat"]), float(work_hubs[0]["lon"]))
            leg = _reachable([centre], [shared_pt], cache_dir)
            if leg is not None and leg[0].ok:
                home_refs.append(shared_pt)

    anchors: dict[str, GeoPoint] = {}
    work_ids: list[str] = []
    for i, wp in enumerate(work_hubs, start=1):
        wid = f"work_{i:02d}"
        work_ids.append(wid)
        wlat, wlon = float(wp["lat"]), float(wp["lon"])
        is_locked_shared = bool(disp_mode == "residential_only" and shared_workplace is not None and i == 1)
        w_chg_kw = _workplace_charger_kw(
            wlat, wlon, rng,
            check_real=(is_locked_shared and use_overpass),
            cache_dir=cache_dir,
        )
        anchors[wid] = GeoPoint(
            id=wid,
            name=str(wp["name"]),
            lat=wlat,
            lon=wlon,
            location_type="work",
            charger_kw=w_chg_kw,
        )

    store_ids: list[str] = []
    for i, st in enumerate(store_hubs, start=1):
        sid = f"store_{i:02d}"
        store_ids.append(sid)
        anchors[sid] = GeoPoint(
            id=sid,
            name=str(st["name"]),
            lat=float(st["lat"]),
            lon=float(st["lon"]),
            location_type="errand",
            charger_kw=0.0,
        )

    # Create 2 regional weekend excursion anchors (~65-95 km out) with real reverse-geocoded town names when online
    excursion_ids: list[str] = []
    far_place = max(
        ((anchors[pid].lat, anchors[pid].lon) for pid in [*store_ids, *work_ids]), key=lambda q: _haversine_km(*centre, *q)
    )
    base_bearings = [float(rng.uniform(0.0, math.pi)), float(rng.uniform(math.pi, 2.0 * math.pi))]
    for i, brg in enumerate(base_bearings, start=1):
        check_active_cancelled()
        elat, elon = _offset_latlon(center_lat, center_lon, float(rng.uniform(62.0, 92.0)), brg)
        ename = f"{short_city} Regional Excursion {i}"
        if use_overpass:
            elat, elon = _snap_to_road_osrm(elat, elon)
        if check_roads:
            elat, elon = _reachable_excursion(centre, (elat, elon), brg, rng, cache_dir, fallback=far_place)
        if use_overpass:
            try:
                rev = reverse_geocode(elat, elon, cache_dir=cache_dir, timeout_s=3.5)
                if rev and rev.get("short_name"):
                    ename = f"{rev['short_name']} (Weekend Trip)"
            except Exception:
                pass
        eid = f"excursion_{i:02d}"
        excursion_ids.append(eid)
        anchors[eid] = GeoPoint(
            id=eid,
            name=ename,
            lat=elat,
            lon=elon,
            location_type="other",
            charger_kw=150.0,
        )

    # Create `n_home_hubs` distinct residential areas scaled by `dispersion` (up to 40 hubs),
    # masked strictly to drivable residential land and excluded from workplace/office zones.
    shared_wp_dict = {"lat": anchors[work_ids[0]].lat, "lon": anchors[work_ids[0]].lon} if (disp_mode == "residential_only" and work_ids) else None
    wp_dicts = [{"lat": anchors[wid].lat, "lon": anchors[wid].lon} for wid in work_ids]
    st_dicts = [{"lat": anchors[sid].lat, "lon": anchors[sid].lon} for sid in store_ids]
    placed_homes: list[tuple[float, float]] = []
    # Filter real OSM neighborhoods to exclude any overlapping a workplace/office zone
    valid_hoods = [
        nb for nb in neighborhoods
        if _is_land_use_compatible(
            float(nb["lat"]), float(nb["lon"]), "home",
            workplaces=wp_dicts, stores=st_dicts, shared_workplace=shared_wp_dict,
        )
    ]
    home_hub_ids: list[str] = []
    homes: list[dict[str, Any]] = []
    for h_i in range(n_home_hubs):
        check_active_cancelled()
        hid = f"home_{h_i + 1:02d}"
        hlat, hlon, hname = 0.0, 0.0, ""
        if valid_hoods and h_i < len(valid_hoods):
            nb = valid_hoods[h_i]
            # Keep tight offset (<= 0.35 km) around verified residential POI so it stays on residential land
            hlat, hlon = float(nb["lat"]), float(nb["lon"])
            for _ in range(4):
                cand_la, cand_lo = _offset_latlon(float(nb["lat"]), float(nb["lon"]), float(rng.uniform(0.10, 0.35)), float(rng.uniform(0.0, 2.0 * math.pi)))
                if _is_land_use_compatible(cand_la, cand_lo, "home", workplaces=wp_dicts, stores=st_dicts, shared_workplace=shared_wp_dict):
                    hlat, hlon = cand_la, cand_lo
                    break
            hname = f"Home ({nb['name']})"
            made_up = False
        else:
            made_up = True
            hlat, hlon, road_nm = _sample_feasible_land_point(
                center_lat, center_lon, rad_km, "home", rng,
                land_seeds=land_seeds, workplaces=wp_dicts, stores=st_dicts,
                shared_workplace=shared_wp_dict, existing_same=placed_homes,
                use_osrm=(check_singly and h_i < 24), near_known_land=check_singly,
            )
            if road_nm and any(ch.isalpha() for ch in road_nm):
                hname = f"Home ({road_nm})"
            else:
                hname = f"Home ({short_city} {dir_labels[h_i % len(dir_labels)]} #{h_i + 1})"
                if check_singly and h_i < 8:
                    try:
                        rev = reverse_geocode(hlat, hlon, cache_dir=cache_dir, timeout_s=2.5)
                        sn = str((rev or {}).get("short_name") or "").strip()
                        if sn and any(ch.isalpha() for ch in sn):
                            hname = f"Home ({sn})"
                    except Exception:
                        pass
        placed_homes.append((hlat, hlon))
        homes.append({"id": hid, "name": hname, "lat": hlat, "lon": hlon, "invented": made_up})

    if check_roads:
        _move_to_reachable_land(
            home_refs, rad_km, "home", rng, homes, land_seeds, cache_dir,
            workplaces=wp_dicts, stores=st_dicts, shared_workplace=shared_wp_dict,
        )
    for h_i, hm in enumerate(homes):
        if hm.get("road"):
            hm["name"] = f"Home ({hm['road']})"
        anchors[hm["id"]] = GeoPoint(
            id=hm["id"],
            name=hm["name"],
            lat=round(hm["lat"], 5),
            lon=round(hm["lon"], 5),
            location_type="home",
            charger_kw=7.2,
        )
        home_hub_ids.append(hm["id"])

    # The drive from each home to each office, store and excursion, when the routing service can tell
    legs_by_pair: dict[tuple[str, str], _RoadLeg] = {}
    if check_roads:
        place_ids = [*work_ids, *store_ids, *excursion_ids]
        legs = _road_legs(
            [(anchors[h].lat, anchors[h].lon) for h in home_hub_ids],
            [(anchors[p].lat, anchors[p].lon) for p in place_ids],
            cache_dir,
        )
        for hid, row in zip(home_hub_ids, legs or []):
            legs_by_pair.update({(hid, pid): leg for pid, leg in zip(place_ids, row)})

    def _nearest_first(hid: str, ids: list[str]) -> list[str]:
        """Places by driving distance from a home, without those that have no sensible drive (if any has one)."""
        if not legs_by_pair:
            h = anchors[hid]
            return sorted(ids, key=lambda pid: _haversine_km(h.lat, h.lon, anchors[pid].lat, anchors[pid].lon))
        by_road = sorted(ids, key=lambda pid: legs_by_pair[(hid, pid)].km)
        return [pid for pid in by_road if legs_by_pair[(hid, pid)].ok] or by_road

    arch_defaults = {k: float(v["default_pct"]) for k, v in FLEET_ARCHETYPES.items()}
    driver_anchors: list[dict[str, Any]] = []
    home_pois_out: list[dict[str, Any]] = []

    for idx in range(n_drivers):
        check_active_cancelled()
        arch = sample_weighted_key(archetype_mix, arch_defaults, rng)
        hid = home_hub_ids[idx % n_home_hubs]
        hub_pt = anchors[hid]
        if idx < n_home_hubs:
            disp_lat, disp_lon = hub_pt.lat, hub_pt.lon
        else:
            disp_lat, disp_lon = hub_pt.lat, hub_pt.lon
            for _ in range(4):
                cla, clo = _offset_latlon(hub_pt.lat, hub_pt.lon, float(rng.uniform(0.08, 0.25)), float(rng.uniform(0.0, 2.0 * math.pi)))
                if _is_land_use_compatible(cla, clo, "home", workplaces=wp_dicts, stores=st_dicts, shared_workplace=shared_wp_dict):
                    disp_lat, disp_lon = cla, clo
                    break
        home_pois_out.append({
            "id": f"drv_home_{idx + 1:03d}",
            "name": hub_pt.name,
            "lat": disp_lat,
            "lon": disp_lon,
            "kind": "home",
            "driver_id": f"driver_{idx + 1:03d}",
        })
        hlat, hlon = hub_pt.lat, hub_pt.lon

        # Sort workplaces by distance from this driver's home
        w_by_dist = _nearest_first(hid, work_ids)
        if arch == "long_commuter" and len(w_by_dist) >= 2:
            chosen_work = str(rng.choice(w_by_dist[-max(2, len(w_by_dist) // 2) :]))
        else:
            # Avoid degenerate < 2 km commutes if farther offices exist
            non_trivial = [w for w in w_by_dist if _haversine_km(hlat, hlon, anchors[w].lat, anchors[w].lon) >= 2.5]
            pool_w = non_trivial[: max(3, len(non_trivial) // 2)] if non_trivial else w_by_dist
            chosen_work = str(rng.choice(pool_w))

        shift_work = next((w for w in reversed(w_by_dist) if w != chosen_work), chosen_work)

        # Pick 3 nearest real stores for errands
        s_by_dist = _nearest_first(hid, store_ids)
        chosen_stores = s_by_dist[:3]
        day_trips = [e for e in excursion_ids if (hid, e) not in legs_by_pair or legs_by_pair[(hid, e)].ok] or excursion_ids

        driver_anchors.append(
            {
                "archetype": arch,
                "home_id": hid,
                "work_id": chosen_work,
                "shift_work_id": shift_work,
                "errand_ids": chosen_stores,
                "road_trip_legs": [day_trips[idx % len(day_trips)]],
            }
        )

    lats = [p.lat for p in anchors.values()]
    lons = [p.lon for p in anchors.values()]
    all_bns = [bn for reg in REGIONS.values() for bn in reg.bottlenecks]
    west, south = min(lons) - 0.08, min(lats) - 0.06
    east, north = max(lons) + 0.08, max(lats) + 0.06
    matching_bns = [bn for bn in all_bns if south <= bn.lat <= north and west <= bn.lon <= east]

    slug = hashlib.sha256(f"{center_lat:.3f},{center_lon:.3f},{rad_km:.0f}".encode()).hexdigest()[:8]
    region = RegionSpec(
        name=f"city_fleet_{slug}",
        display_name=f"{short_city} Metro Fleet ({rad_km:.0f} km)",
        north=round(north, 5),
        south=round(south, 5),
        east=round(east, 5),
        west=round(west, 5),
        reference_elevation_m=climate_reference_elevation_m(float(center_lat), float(center_lon)),
        anchors=anchors,
        bottlenecks=matching_bns,
    )

    poi_summary: dict[str, Any] = {
        "city_name": city_name,
        "center_lat": round(float(center_lat), 5),
        "center_lon": round(float(center_lon), 5),
        "radius_km": round(rad_km, 1),
        "poi_source": pois.get("source", "synthetic"),
        "dispersion": disp,
        "dispersion_mode": disp_mode,
        "n_home_hubs": len(home_hub_ids),
        "n_work_hubs": len(work_ids),
        # Offices and stores made up to fill the fleet where map data had too few, or did not answer
        "n_invented_places": sum(1 for p in (*work_hubs, *store_hubs) if p.get("invented")),
        "n_places": len(work_ids) + len(store_ids),
        "shared_workplace": anchors[work_ids[0]].name if (disp_mode == "residential_only" and work_ids) else None,
        "homes": home_pois_out,
        "workplaces": [
            {"id": wid, "name": anchors[wid].name, "lat": anchors[wid].lat, "lon": anchors[wid].lon, "kind": "work", "has_charger": anchors[wid].charger_kw > 0.0}
            for wid in work_ids
        ],
        "stores": [
            {"id": sid, "name": anchors[sid].name, "lat": anchors[sid].lat, "lon": anchors[sid].lon, "kind": "store"}
            for sid in store_ids
        ],
        "excursions": [
            {"id": eid, "name": anchors[eid].name, "lat": anchors[eid].lat, "lon": anchors[eid].lon, "kind": "excursion"}
            for eid in excursion_ids
        ],
    }
    return region, driver_anchors, poi_summary


# Curated home/work/errand anchors farther than this from the fleet centre belong to another city
_METRO_ANCHOR_KM = 100.0
# Farthest out-of-town destination (straight line, one way) a fleet driver takes as a weekend excursion
_MAX_EXCURSION_KM = 300.0


def expand_curated_fleet_region(
    base_region: RegionSpec,
    n_drivers: int,
    dispersion: int = 5,
    dispersion_mode: Literal["both", "residential_only"] = "both",
    shared_workplace: dict[str, Any] | None = None,
    archetype_mix: dict[str, float] | None = None,
    rng: np.random.Generator | None = None,
    cache_dir: Path | str = "cache",
    use_overpass: bool = True,
) -> tuple[RegionSpec, list[dict[str, Any]], dict[str, Any]]:
    """Expand a curated region (Metro Detroit / Colorado I-70) with dispersed real residential & office hubs."""
    rng = rng or np.random.default_rng(42)
    disp = int(np.clip(int(dispersion), 1, 10))
    disp_mode: Literal["both", "residential_only"] = (
        "residential_only" if dispersion_mode == "residential_only" else "both"
    )

    # Metro core centers & radii inside each curated region's cached OSMnx graph
    if base_region.name == "colorado_i70_corridor":
        c_lat, c_lon, rad_km, city_label = 39.72, -105.00, 22.0, "Denver, CO"
    elif base_region.name == "metro_detroit_north":
        c_lat, c_lon, rad_km, city_label = 42.50, -83.14, 18.0, "Troy, MI"
    else:
        # A corridor or cross-country region spans states; its fleet lives where its home anchors are,
        # not at the middle of the bounding box (Kansas, for the cross-country region: 1,800 km commutes)
        core = [a for a in base_region.anchors.values() if a.location_type == "home"] or [
            a for a in base_region.anchors.values() if a.location_type in ("work", "errand")
        ]
        if core:
            # One metro only: the cross-country region has homes in Detroit and in Denver, and the middle of
            # all of them moves from one to the other with how many homes each has
            core = [a for a in core if _haversine_km(core[0].lat, core[0].lon, a.lat, a.lon) <= _METRO_ANCHOR_KM]
            c_lat = float(np.median([a.lat for a in core]))
            c_lon = float(np.median([a.lon for a in core]))
        else:
            c_lat = 0.5 * (base_region.north + base_region.south)
            c_lon = 0.5 * (base_region.east + base_region.west)
        rad_km = 20.0
        city_label = base_region.display_name

    pois = discover_city_pois(
        center_lat=c_lat,
        center_lon=c_lon,
        radius_km=rad_km,
        city_name=city_label,
        cache_dir=cache_dir,
        use_overpass=use_overpass,
    )

    def _in_bbox(la: float, lo: float) -> bool:
        return (base_region.south + 0.01) <= la <= (base_region.north - 0.01) and (base_region.west + 0.01) <= lo <= (base_region.east - 0.01)

    anchors: dict[str, GeoPoint] = dict(base_region.anchors)

    # Base curated work, store, home, and excursion IDs
    # Only the anchors of the fleet's own metro area: the cross-country region also has homes and offices in
    # Denver, and pairing a Detroit home with a Denver office is a 1,850 km commute
    def _metro(kind: str) -> list[GeoPoint]:
        return [
            a for a in base_region.anchors.values()
            if a.location_type == kind and _haversine_km(c_lat, c_lon, a.lat, a.lon) <= _METRO_ANCHOR_KM
        ]

    base_works = _metro("work")
    base_stores = _metro("errand")
    base_homes = _metro("home")
    # Curated regions mark their out-of-town destinations "highway_dest". A weekend excursion is a day trip,
    # so only the ones within reach of the fleet's home area qualify.
    base_excursions = [
        a for a in base_region.anchors.values()
        if a.location_type in ("highway_dest", "other", "charger")
        and _haversine_km(c_lat, c_lon, a.lat, a.lon) <= _MAX_EXCURSION_KM
    ]

    target_works = 1 if disp_mode == "residential_only" else max(len(base_works), int(round(disp * 2.2)))
    target_stores = max(len(base_stores), int(round(5 + disp * 1.2)))
    n_home_hubs = min(n_drivers, max(len(base_homes) or 2, disp * 4))

    # Build workplace pool: curated first, then real OSM offices inside bbox
    work_ids: list[str] = [a.id for a in base_works]
    w_fb = 0  # offices invented because too few are known
    if disp_mode == "residential_only":
        if isinstance(shared_workplace, dict) and shared_workplace.get("lat") is not None and shared_workplace.get("lon") is not None:
            sw_lat = float(shared_workplace["lat"])
            sw_lon = float(shared_workplace["lon"])
            sw_name = str(shared_workplace.get("name") or f"Shared Workplace ({sw_lat:.4f}, {sw_lon:.4f})").strip()
            sw_chg_kw = _workplace_charger_kw(
                sw_lat, sw_lon, rng,
                check_real=use_overpass,
                cache_dir=cache_dir,
            )
            anchors["shared_work_01"] = GeoPoint(
                id="shared_work_01",
                name=sw_name,
                lat=round(sw_lat, 5),
                lon=round(sw_lon, 5),
                location_type="work",
                charger_kw=sw_chg_kw,
            )
            work_ids = ["shared_work_01"]
        else:
            work_ids = work_ids[:1] if work_ids else []
    else:
        extra_works = [w for w in (pois.get("workplaces") or []) if _in_bbox(float(w["lat"]), float(w["lon"]))]
        if extra_works:
            extra_works = [extra_works[i] for i in rng.permutation(len(extra_works))]
        for wp in extra_works:
            if len(work_ids) >= target_works:
                break
            wid = f"disp_work_{len(work_ids) + 1:02d}"
            wlat, wlon = float(wp["lat"]), float(wp["lon"])
            anchors[wid] = GeoPoint(
                id=wid,
                name=str(wp["name"]),
                lat=wlat,
                lon=wlon,
                location_type="work",
                charger_kw=_workplace_charger_kw(wlat, wlon, rng),
            )
            work_ids.append(wid)
        # Ensure high dispersion still generates distinct office zones inside the region even if offline
        office_labels = ["North", "South", "East", "West", "Midtown", "Tech Park", "Commerce", "Plaza", "Corporate", "Center"]
        short_lbl = city_label.split(",")[0].strip() or "Metro"
        while len(work_ids) < target_works:
            wid = f"disp_work_{len(work_ids) + 1:02d}"
            ang = (w_fb / max(1, target_works)) * 2.0 * math.pi + float(rng.uniform(-0.25, 0.25))
            wlat, wlon = _offset_latlon(c_lat, c_lon, rad_km * float(rng.uniform(0.12, 0.72)), ang)
            wlat = float(np.clip(wlat, base_region.south + 0.015, base_region.north - 0.015))
            wlon = float(np.clip(wlon, base_region.west + 0.015, base_region.east - 0.015))
            anchors[wid] = GeoPoint(
                id=wid,
                name=f"{short_lbl} {office_labels[w_fb % len(office_labels)]} Office #{w_fb + 1}",
                lat=round(wlat, 5),
                lon=round(wlon, 5),
                location_type="work",
                charger_kw=_workplace_charger_kw(wlat, wlon, rng),
            )
            work_ids.append(wid)
            w_fb += 1
    if not work_ids:
        first_any = next(iter(base_region.anchors.values()))
        work_ids = [first_any.id]

    # Build store pool
    store_ids: list[str] = [a.id for a in base_stores]
    extra_stores = [s for s in (pois.get("stores") or []) if _in_bbox(float(s["lat"]), float(s["lon"]))]
    if extra_stores:
        extra_stores = [extra_stores[i] for i in rng.permutation(len(extra_stores))]
    for st in extra_stores:
        if len(store_ids) >= target_stores:
            break
        sid = f"disp_store_{len(store_ids) + 1:02d}"
        anchors[sid] = GeoPoint(
            id=sid,
            name=str(st["name"]),
            lat=float(st["lat"]),
            lon=float(st["lon"]),
            location_type="errand",
            charger_kw=0.0,
        )
        store_ids.append(sid)
    if not store_ids:
        store_ids = list(work_ids)

    # Build dispersed residential home hubs inside the curated region's metro core (masked clear of workplaces/water)
    home_hub_ids: list[str] = [a.id for a in base_homes]
    wp_dicts_c = [{"lat": anchors[wid].lat, "lon": anchors[wid].lon} for wid in work_ids]
    st_dicts_c = [{"lat": anchors[sid].lat, "lon": anchors[sid].lon} for sid in store_ids]
    shared_wp_c = {"lat": anchors[work_ids[0]].lat, "lon": anchors[work_ids[0]].lon} if (disp_mode == "residential_only" and work_ids) else None
    placed_homes_c: list[tuple[float, float]] = [(anchors[hid].lat, anchors[hid].lon) for hid in home_hub_ids]
    land_seeds_c: list[tuple[float, float]] = [(a.lat, a.lon) for a in anchors.values()]

    extra_hoods = [
        n for n in (pois.get("neighborhoods") or [])
        if _in_bbox(float(n["lat"]), float(n["lon"]))
        and _is_land_use_compatible(float(n["lat"]), float(n["lon"]), "home", workplaces=wp_dicts_c, stores=st_dicts_c, shared_workplace=shared_wp_c)
    ]
    if extra_hoods:
        extra_hoods = [extra_hoods[i] for i in rng.permutation(len(extra_hoods))]
    dir_labels = ["North", "South", "East", "West", "Central", "Heights", "Hills", "Park", "Valley", "Ridge"]
    h_idx = 0
    while len(home_hub_ids) < n_home_hubs:
        hid = f"disp_home_{len(home_hub_ids) + 1:02d}"
        if extra_hoods and h_idx < len(extra_hoods):
            nb = extra_hoods[h_idx]
            hlat, hlon = float(nb["lat"]), float(nb["lon"])
            for _ in range(4):
                cla, clo = _offset_latlon(float(nb["lat"]), float(nb["lon"]), float(rng.uniform(0.10, 0.35)), float(rng.uniform(0.0, 2.0 * math.pi)))
                if _in_bbox(cla, clo) and _is_land_use_compatible(cla, clo, "home", workplaces=wp_dicts_c, stores=st_dicts_c, shared_workplace=shared_wp_c):
                    hlat, hlon = cla, clo
                    break
            hname = f"Home ({nb['name']})"
        else:
            hlat, hlon, road_nm = _sample_feasible_land_point(
                c_lat, c_lon, rad_km, "home", rng,
                land_seeds=land_seeds_c, workplaces=wp_dicts_c, stores=st_dicts_c,
                shared_workplace=shared_wp_c, existing_same=placed_homes_c,
                use_osrm=(use_overpass and h_idx < 16), near_known_land=use_overpass,
            )
            hlat = float(np.clip(hlat, base_region.south + 0.015, base_region.north - 0.015))
            hlon = float(np.clip(hlon, base_region.west + 0.015, base_region.east - 0.015))
            hname = f"Home ({road_nm})" if (road_nm and any(ch.isalpha() for ch in road_nm)) else f"Home ({city_label.split(',')[0]} {dir_labels[h_idx % len(dir_labels)]} #{h_idx + 1})"
        placed_homes_c.append((hlat, hlon))
        anchors[hid] = GeoPoint(
            id=hid,
            name=hname,
            lat=round(hlat, 5),
            lon=round(hlon, 5),
            location_type="home",
            charger_kw=7.2,
        )
        home_hub_ids.append(hid)
        h_idx += 1

    excursion_ids = [a.id for a in base_excursions] or work_ids[:1]
    arch_defaults = {k: float(v["default_pct"]) for k, v in FLEET_ARCHETYPES.items()}
    driver_anchors: list[dict[str, Any]] = []
    home_pois_out: list[dict[str, Any]] = []

    for idx in range(n_drivers):
        arch = sample_weighted_key(archetype_mix, arch_defaults, rng)
        hid = home_hub_ids[idx % len(home_hub_ids)]
        hub_pt = anchors[hid]
        if idx < len(home_hub_ids):
            d_lat, d_lon = hub_pt.lat, hub_pt.lon
        else:
            d_lat, d_lon = _offset_latlon(hub_pt.lat, hub_pt.lon, float(rng.uniform(0.25, 1.3)), float(rng.uniform(0.0, 2.0 * math.pi)))
        home_pois_out.append({
            "id": f"drv_home_{idx + 1:03d}",
            "name": hub_pt.name,
            "lat": d_lat,
            "lon": d_lon,
            "kind": "home",
            "driver_id": f"driver_{idx + 1:03d}",
        })

        w_by_dist = sorted(
            work_ids,
            key=lambda wid: _haversine_km(hub_pt.lat, hub_pt.lon, anchors[wid].lat, anchors[wid].lon),
        )
        if disp_mode == "residential_only" or len(w_by_dist) == 1:
            chosen_work = w_by_dist[0]
        elif arch == "long_commuter":
            chosen_work = str(rng.choice(w_by_dist[-max(2, len(w_by_dist) // 2) :]))
        else:
            non_triv = [w for w in w_by_dist if _haversine_km(hub_pt.lat, hub_pt.lon, anchors[w].lat, anchors[w].lon) >= 2.0]
            pool_w = non_triv[: max(3, len(non_triv) // 2)] if non_triv else w_by_dist
            chosen_work = str(rng.choice(pool_w))

        shift_work = next((w for w in reversed(w_by_dist) if w != chosen_work), chosen_work)
        s_by_dist = sorted(
            store_ids,
            key=lambda sid: _haversine_km(hub_pt.lat, hub_pt.lon, anchors[sid].lat, anchors[sid].lon),
        )
        driver_anchors.append({
            "archetype": arch,
            "home_id": hid,
            "work_id": chosen_work,
            "shift_work_id": shift_work,
            "errand_ids": s_by_dist[:3],
            "road_trip_legs": [excursion_ids[idx % len(excursion_ids)]],
        })

    expanded_reg = base_region.model_copy(update={"anchors": anchors})
    poi_summary: dict[str, Any] = {
        "city_name": base_region.display_name,
        "center_lat": round(c_lat, 5),
        "center_lon": round(c_lon, 5),
        "radius_km": 0.0,
        "poi_source": f"curated+{pois.get('source', 'synthetic')}",
        "dispersion": disp,
        "dispersion_mode": disp_mode,
        "n_home_hubs": len(home_hub_ids),
        "n_work_hubs": len(work_ids),
        # Offices and stores made up to fill the fleet where map data had too few, or did not answer
        "n_invented_places": w_fb,
        "n_places": len(work_ids) + len(store_ids),
        "shared_workplace": anchors[work_ids[0]].name if (disp_mode == "residential_only" and work_ids) else None,
        "homes": home_pois_out,
        "workplaces": [
            {"id": wid, "name": anchors[wid].name, "lat": anchors[wid].lat, "lon": anchors[wid].lon, "kind": "work", "has_charger": anchors[wid].charger_kw > 0.0}
            for wid in work_ids
        ],
        "stores": [
            {"id": sid, "name": anchors[sid].name, "lat": anchors[sid].lat, "lon": anchors[sid].lon, "kind": "store"}
            for sid in store_ids
        ],
        "excursions": [
            {"id": eid, "name": anchors[eid].name, "lat": anchors[eid].lat, "lon": anchors[eid].lon, "kind": "excursion"}
            for eid in excursion_ids
        ],
    }
    return expanded_reg, driver_anchors, poi_summary
