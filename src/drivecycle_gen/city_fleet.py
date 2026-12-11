"""Any-city fleet region & real-POI (offices, stores, neighborhoods) discovery via cached OSM Photon + Overpass."""

from __future__ import annotations

import hashlib
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import requests

from drivecycle_gen.geocoding import reverse_geocode
from drivecycle_gen.models import GeoPoint, RegionSpec
from drivecycle_gen.personas import FLEET_ARCHETYPES, sample_weighted_key
from drivecycle_gen.progress import check_active_cancelled, get_active_progress
from drivecycle_gen.regions import REGIONS
from drivecycle_gen.stations import OVERPASS_URLS

_EARTH_KM = 6371.0
_USER_AGENT = "drivecycle-gen/0.1 (https://github.com/kmrn90/drivecycle-gen; MIT)"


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


def _snap_to_road_osrm(lat: float, lon: float, timeout_s: float = 4.0) -> tuple[float, float]:
    """Snap a coordinate to the nearest drivable road via public OSRM /nearest (best-effort)."""
    base = (os.environ.get("DRIVECYCLE_OSRM_URL") or "https://router.project-osrm.org").rstrip("/")
    try:
        resp = requests.get(
            f"{base}/nearest/v1/driving/{lon:.5f},{lat:.5f}",
            params={"number": "1"},
            timeout=(3.0, timeout_s),
        )
        if resp.ok:
            wps = resp.json().get("waypoints") or []
            if wps and wps[0].get("location"):
                s_lon, s_lat = wps[0]["location"]
                return round(float(s_lat), 5), round(float(s_lon), 5)
    except Exception:
        pass
    return round(lat, 5), round(lon, 5)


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
) -> list[dict[str, Any]]:
    """Query Photon OSM search index bounded to `bbox_lonlat` (minLon,minLat,maxLon,maxLat) and `osm_tag`."""
    try:
        resp = requests.get(
            "https://photon.komoot.io/api",
            params={"q": q, "bbox": bbox_lonlat, "osm_tag": osm_tag, "limit": limit, "lang": "en"},
            headers={"User-Agent": _USER_AGENT},
            timeout=(3.0, timeout_s),
        )
        if not resp.ok:
            return []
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
        return []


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
    key = hashlib.sha256(f"pois_v2|{lat_r}|{lon_r}|{rad_r}".encode()).hexdigest()[:16]
    cache_file = cdir / f"pois_{key}.json"
    if cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text())
            if cached.get("workplaces") and cached.get("stores"):
                return cached
        except Exception:
            pass

    workplaces: list[dict[str, Any]] = []
    stores: list[dict[str, Any]] = []
    neighborhoods: list[dict[str, Any]] = []
    source = "synthetic"

    if use_overpass:
        dlat = min(rad_r, 32) / 111.32
        dlon = min(rad_r, 32) / (111.32 * max(0.15, math.cos(math.radians(lat_r))))
        bbox_ph = f"{lon_r - dlon:.4f},{lat_r - dlat:.4f},{lon_r + dlon:.4f},{lat_r + dlat:.4f}"
        city_tok = (city_name.split(",")[0].strip() if city_name else "") or "center"

        # 1. Fast parallel Photon OSM bbox+tag queries (~0.8s total)
        jobs: list[tuple[str, str, str, int]] = [
            ("work", city_tok, "office", 15),
            ("work", "center", "office", 15),
            ("work", "medical", "amenity:hospital", 12),
            ("work", "university", "amenity:university", 10),
            ("work", "tech", "office", 10),
            ("store", "market", "shop:supermarket", 15),
            ("store", "grocery", "shop:supermarket", 12),
            ("store", "store", "shop:department_store", 12),
            ("store", "center", "shop:mall", 10),
            ("store", "foods", "shop:supermarket", 10),
            ("store", "depot", "shop:doityourself", 8),
            ("hood", "north", "place:neighbourhood", 12),
            ("hood", "south", "place:neighbourhood", 12),
            ("hood", "east", "place:neighbourhood", 12),
            ("hood", "west", "place:neighbourhood", 12),
            ("hood", "park", "place:neighbourhood", 12),
            ("hood", "hills", "place:suburb", 12),
        ]

        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = {
                pool.submit(_photon_bbox_query, q, bbox_ph, tag, lim, 5.0): kind
                for kind, q, tag, lim in jobs
            }
            for fut in as_completed(futs):
                check_active_cancelled()
                kind = futs[fut]
                try:
                    rows = fut.result()
                except Exception:
                    rows = []
                if kind == "work":
                    workplaces.extend(rows)
                elif kind == "store":
                    stores.extend(rows)
                else:
                    neighborhoods.extend(rows)

        workplaces = _dedupe_pois(workplaces, min_sep_km=0.6, limit=30)
        stores = _dedupe_pois(stores, min_sep_km=0.6, limit=30)
        neighborhoods = _dedupe_pois(neighborhoods, min_sep_km=1.2, limit=35)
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

    result = {
        "center_lat": lat_r,
        "center_lon": lon_r,
        "radius_km": rad_r,
        "source": source,
        "workplaces": workplaces,
        "stores": stores,
        "neighborhoods": neighborhoods,
    }
    if source != "synthetic" and (workplaces or stores):
        try:
            cache_file.write_text(json.dumps(result))
        except Exception:
            pass
    return result


def build_city_fleet_region(
    center_lat: float,
    center_lon: float,
    city_name: str,
    radius_km: float = 28.0,
    n_drivers: int = 6,
    archetype_mix: dict[str, float] | None = None,
    rng: np.random.Generator | None = None,
    cache_dir: Path | str = "cache",
    use_overpass: bool = True,
) -> tuple[RegionSpec, list[dict[str, Any]], dict[str, Any]]:
    """Build a dynamic `RegionSpec` with real named offices, stores, and homes for any city on Earth."""
    rng = rng or np.random.default_rng(42)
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

    # Shuffle deterministically with rng so repeated seeds reproduce exact assignments
    if workplaces:
        workplaces = [workplaces[i] for i in rng.permutation(len(workplaces))]
    if stores:
        stores = [stores[i] for i in rng.permutation(len(stores))]
    if neighborhoods:
        neighborhoods = [neighborhoods[i] for i in rng.permutation(len(neighborhoods))]

    # Guarantee enough workplaces (6) and stores (8) even in sparse or offline areas
    short_city = city_name.split(",")[0].strip() or "Metro"
    dir_labels = ["Central", "North", "East", "South", "West", "Midtown", "Heights", "Parkway"]
    while len(workplaces) < 6:
        idx_w = len(workplaces)
        ang = (idx_w / 6.0) * 2.0 * math.pi + float(rng.uniform(-0.25, 0.25))
        dist = float(rng.uniform(0.08 * rad_km, 0.55 * rad_km))
        wlat, wlon = _offset_latlon(center_lat, center_lon, dist, ang)
        if use_overpass:
            wlat, wlon = _snap_to_road_osrm(wlat, wlon)
        workplaces.append({
            "name": f"{short_city} {dir_labels[idx_w % len(dir_labels)]} Business Park",
            "lat": wlat,
            "lon": wlon,
            "category": "office",
        })

    store_fallbacks = ["Market Plaza", "Town Center Retail", "Crossing Shopping Center", "Commons Grocery", "Square Shops", "Promenade Retail", "Station Market", "Village Plaza"]
    while len(stores) < 8:
        idx_s = len(stores)
        ang = (idx_s / 8.0) * 2.0 * math.pi + float(rng.uniform(-0.2, 0.2))
        dist = float(rng.uniform(0.15 * rad_km, 0.72 * rad_km))
        slat, slon = _offset_latlon(center_lat, center_lon, dist, ang)
        if use_overpass:
            slat, slon = _snap_to_road_osrm(slat, slon)
        stores.append({
            "name": f"{short_city} {store_fallbacks[idx_s % len(store_fallbacks)]}",
            "lat": slat,
            "lon": slon,
            "category": "retail",
        })

    # Keep compact shared hubs (up to 8 workplaces + 10 stores) so multi-day route caching stays fast
    work_hubs = workplaces[: min(8, len(workplaces))]
    store_hubs = stores[: min(10, len(stores))]

    anchors: dict[str, GeoPoint] = {}
    work_ids: list[str] = []
    for i, wp in enumerate(work_hubs, start=1):
        wid = f"work_{i:02d}"
        work_ids.append(wid)
        anchors[wid] = GeoPoint(
            id=wid,
            name=str(wp["name"]),
            lat=float(wp["lat"]),
            lon=float(wp["lon"]),
            location_type="work",
            charger_kw=7.2,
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
    base_bearings = [float(rng.uniform(0.0, math.pi)), float(rng.uniform(math.pi, 2.0 * math.pi))]
    for i, brg in enumerate(base_bearings, start=1):
        check_active_cancelled()
        elat, elon = _offset_latlon(center_lat, center_lon, float(rng.uniform(62.0, 92.0)), brg)
        ename = f"{short_city} Regional Excursion {i}"
        if use_overpass:
            elat, elon = _snap_to_road_osrm(elat, elon)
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

    # Create residential home routing hubs (capped at 16 for fast OSRM cache reuse at 50-200 driver scale)
    # while still giving every driver a unique residential coordinate for the fleet Home Heatmap.
    n_home_hubs = min(n_drivers, 16)
    home_hub_ids: list[str] = []
    for h_i in range(n_home_hubs):
        check_active_cancelled()
        hid = f"home_{h_i + 1:02d}"
        if neighborhoods and h_i < len(neighborhoods):
            nb = neighborhoods[h_i]
            hlat, hlon = _offset_latlon(float(nb["lat"]), float(nb["lon"]), float(rng.uniform(0.3, 1.2)), float(rng.uniform(0.0, 2.0 * math.pi)))
            hname = f"Home ({nb['name']})"
        elif neighborhoods:
            nb = neighborhoods[h_i % len(neighborhoods)]
            hlat, hlon = _offset_latlon(float(nb["lat"]), float(nb["lon"]), float(rng.uniform(0.8, 2.2)), float(rng.uniform(0.0, 2.0 * math.pi)))
            hname = f"Home ({nb['name']} #{h_i + 1})"
        else:
            ang = (h_i / max(1, n_home_hubs)) * 2.0 * math.pi + float(rng.uniform(-0.25, 0.25))
            dist_frac = rng.uniform(0.25, 0.85)
            hlat, hlon = _offset_latlon(center_lat, center_lon, rad_km * float(dist_frac), ang)
            hname = f"Home ({short_city} {dir_labels[h_i % len(dir_labels)]})"
            if use_overpass and h_i < 8:
                try:
                    rev = reverse_geocode(hlat, hlon, cache_dir=cache_dir, timeout_s=2.5)
                    if rev and rev.get("short_name"):
                        hname = f"Home ({rev['short_name']})"
                except Exception:
                    pass
        if use_overpass:
            hlat, hlon = _snap_to_road_osrm(hlat, hlon)
        anchors[hid] = GeoPoint(
            id=hid,
            name=hname,
            lat=hlat,
            lon=hlon,
            location_type="home",
            charger_kw=7.2,
        )
        home_hub_ids.append(hid)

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
            disp_lat, disp_lon = _offset_latlon(hub_pt.lat, hub_pt.lon, float(rng.uniform(0.3, 1.8)), float(rng.uniform(0.0, 2.0 * math.pi)))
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
        w_by_dist = sorted(
            work_ids,
            key=lambda wid: _haversine_km(hlat, hlon, anchors[wid].lat, anchors[wid].lon),
        )
        if arch == "long_commuter" and len(w_by_dist) >= 2:
            chosen_work = str(rng.choice(w_by_dist[-max(2, len(w_by_dist) // 2) :]))
        else:
            # Avoid degenerate < 2 km commutes if farther offices exist
            non_trivial = [w for w in w_by_dist if _haversine_km(hlat, hlon, anchors[w].lat, anchors[w].lon) >= 2.5]
            pool_w = non_trivial[: max(3, len(non_trivial) // 2)] if non_trivial else w_by_dist
            chosen_work = str(rng.choice(pool_w))

        shift_work = next((w for w in reversed(w_by_dist) if w != chosen_work), chosen_work)

        # Pick 3 nearest real stores for errands
        s_by_dist = sorted(
            store_ids,
            key=lambda sid: _haversine_km(hlat, hlon, anchors[sid].lat, anchors[sid].lon),
        )
        chosen_stores = s_by_dist[:3]

        driver_anchors.append(
            {
                "archetype": arch,
                "home_id": hid,
                "work_id": chosen_work,
                "shift_work_id": shift_work,
                "errand_ids": chosen_stores,
                "road_trip_legs": [excursion_ids[idx % len(excursion_ids)]],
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
        reference_elevation_m=220.0,
        anchors=anchors,
        bottlenecks=matching_bns,
    )

    poi_summary: dict[str, Any] = {
        "city_name": city_name,
        "center_lat": round(float(center_lat), 5),
        "center_lon": round(float(center_lon), 5),
        "radius_km": round(rad_km, 1),
        "poi_source": pois.get("source", "synthetic"),
        "homes": home_pois_out,
        "workplaces": [
            {"id": wid, "name": anchors[wid].name, "lat": anchors[wid].lat, "lon": anchors[wid].lon, "kind": "work"}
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
