"""Cached OSM-based place search (geocoding) and reverse geocoding for DriveCycle Studio.

Uses Photon (photon.komoot.io, MIT/Apache, OSM data) as the fast typeahead primary and
Nominatim (nominatim.openstreetmap.org, OSM data) as a fallback, with persistent disk
caching under `<cache_dir>/geocoder/` to respect fair-use limits and work offline on
repeat queries. Zero API keys required.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import requests

from drivecycle_gen.cachefile import read_json_cache, write_json_cache
from drivecycle_gen.regions import REGIONS

_USER_AGENT = "drivecycle-gen/0.1 (+https://github.com/kmrn90/drivecycle-gen)"
_COORD_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*$")


def _format_photon_feature(feat: dict[str, Any]) -> dict[str, Any] | None:
    geom = feat.get("geometry") or {}
    coords = geom.get("coordinates") or []
    if len(coords) < 2:
        return None
    lon, lat = float(coords[0]), float(coords[1])
    props = feat.get("properties") or {}
    name = str(props.get("name") or "").strip()
    street = str(props.get("street") or "").strip()
    housenumber = str(props.get("housenumber") or "").strip()
    city = str(props.get("city") or props.get("town") or props.get("village") or props.get("county") or "").strip()
    state = str(props.get("state") or "").strip()
    country = str(props.get("country") or "").strip()

    street_part = f"{housenumber} {street}".strip() if street else ""
    primary = name or street_part or city or f"{lat:.4f}, {lon:.4f}"
    parts: list[str] = [primary]
    if street_part and street_part.lower() != primary.lower():
        parts.append(street_part)
    if city and city.lower() != primary.lower():
        parts.append(city)
    if state and state.lower() != primary.lower():
        parts.append(state)
    if country and country not in ("United States", "United States of America", "USA") and country.lower() != primary.lower():
        parts.append(country)

    label = ", ".join(p for p in parts if p)
    short_parts = [primary]
    if city and city.lower() != primary.lower():
        short_parts.append(city)
    elif state and state.lower() != primary.lower():
        short_parts.append(state)
    return {
        "label": label,
        "short_name": ", ".join(short_parts),
        "lat": round(lat, 5),
        "lon": round(lon, 5),
        "city": city,
        "state": state,
        "country": country,
        "source": "photon",
    }


def _format_nominatim_item(item: dict[str, Any]) -> dict[str, Any] | None:
    try:
        lat = float(item["lat"])
        lon = float(item["lon"])
    except (KeyError, TypeError, ValueError):
        return None
    addr = item.get("address") or {}
    display = str(item.get("display_name") or "").strip()
    name = str(item.get("name") or "").strip()
    road = str(addr.get("road") or "").strip()
    hnum = str(addr.get("house_number") or "").strip()
    city = str(addr.get("city") or addr.get("town") or addr.get("village") or addr.get("municipality") or "").strip()
    state = str(addr.get("state") or "").strip()
    country = str(addr.get("country") or "").strip()

    street_part = f"{hnum} {road}".strip() if road else ""
    primary = name or street_part or city or (display.split(",")[0].strip() if display else f"{lat:.4f}, {lon:.4f}")
    short_parts = [primary]
    if city and city.lower() != primary.lower():
        short_parts.append(city)
    elif state and state.lower() != primary.lower():
        short_parts.append(state)
    compact_label = ", ".join(p for p in [primary, city if city.lower() != primary.lower() else "", state] if p) or display
    return {
        "label": compact_label,
        "short_name": ", ".join(short_parts),
        "lat": round(lat, 5),
        "lon": round(lon, 5),
        "city": city,
        "state": state,
        "country": country,
        "source": "nominatim",
    }


def _match_builtin_anchors(query: str, limit: int = 3) -> list[dict[str, Any]]:
    q = query.strip().lower()
    if len(q) < 2:
        return []
    seen: set[str] = set()
    matches: list[dict[str, Any]] = []
    for reg in REGIONS.values():
        for a in reg.anchors.values():
            if a.id in seen:
                continue
            hay = f"{a.id} {a.name}".lower()
            if q in hay:
                seen.add(a.id)
                matches.append(
                    {
                        "label": a.name,
                        "short_name": a.name.split("(")[0].strip(),
                        "lat": round(a.lat, 5),
                        "lon": round(a.lon, 5),
                        "city": "",
                        "state": "",
                        "country": "USA",
                        "anchor_id": a.id,
                        "source": "anchor",
                    }
                )
                if len(matches) >= limit:
                    return matches
    return matches


def geocode_search(
    query: str,
    cache_dir: Path | str = "cache",
    limit: int = 6,
    bias_lat: float | None = None,
    bias_lon: float | None = None,
    timeout_s: float = 6.0,
) -> list[dict[str, Any]]:
    """Search places/addresses via Photon (with Nominatim fallback) and persistent disk cache."""
    q = query.strip()
    if not q:
        return []
    # A limit of 0 or below used to cut the list from the wrong end (`results[:-1]`)
    limit = max(1, min(50, int(limit)))

    # Direct lat,lon coordinates
    m = _COORD_RE.match(q)
    if m:
        lat, lon = float(m.group(1)), float(m.group(2))
        if -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:
            lbl = f"{lat:.4f}, {lon:.4f}"
            return [
                {
                    "label": lbl,
                    "short_name": lbl,
                    "lat": round(lat, 5),
                    "lon": round(lon, 5),
                    "city": "",
                    "state": "",
                    "country": "",
                    "source": "coords",
                }
            ]

    cdir = Path(cache_dir) / "geocoder"
    cdir.mkdir(parents=True, exist_ok=True)
    b_key = f"{bias_lat:.1f},{bias_lon:.1f}" if (bias_lat is not None and bias_lon is not None) else "none"
    cache_hash = hashlib.sha256(f"{q.lower()}|{limit}|{b_key}".encode()).hexdigest()[:16]
    cache_file = cdir / f"search_{cache_hash}.json"
    cached = read_json_cache(cache_file)
    if isinstance(cached, list) and cached:
        return cached

    results: list[dict[str, Any]] = []
    answered = False  # did a search service answer at all (even with nothing)?
    # 1. Try Photon (fast OSM autocomplete)
    try:
        params: dict[str, Any] = {"q": q, "limit": limit, "lang": "en"}
        if bias_lat is not None and bias_lon is not None:
            params["lat"] = round(bias_lat, 3)
            params["lon"] = round(bias_lon, 3)
        resp = requests.get(
            "https://photon.komoot.io/api",
            params=params,
            headers={"User-Agent": _USER_AGENT},
            timeout=timeout_s,
        )
        if resp.ok:
            data = resp.json()
            answered = True
            for feat in data.get("features") or []:
                try:
                    item = _format_photon_feature(feat)
                except Exception:
                    continue  # one unreadable result does not cost the rest of the list
                if item:
                    results.append(item)
    except Exception:
        pass

    # 2. Fallback to Nominatim if Photon returned nothing
    if not results:
        try:
            resp = requests.get(
                "https://nominatim.openstreetmap.org/search",
                params={"q": q, "format": "jsonv2", "addressdetails": 1, "limit": limit},
                headers={"User-Agent": _USER_AGENT},
                timeout=timeout_s,
            )
            if resp.ok:
                rows = resp.json()
                answered = True
                for raw in rows:
                    try:
                        item = _format_nominatim_item(raw)
                    except Exception:
                        continue
                    if item:
                        results.append(item)
        except Exception:
            pass

    # Merge built-in anchor matches if network returned few results (or offline)
    if len(results) < limit:
        existing = {(round(r["lat"], 3), round(r["lon"], 3)) for r in results}
        for anc in _match_builtin_anchors(q, limit=max(1, limit - len(results))):
            key = (round(anc["lat"], 3), round(anc["lon"], 3))
            if key not in existing:
                results.append(anc)
                existing.add(key)

    results = results[:limit]
    # Built-in anchors offered while offline are an answer for now, not for ever: stored, they would keep
    # hiding the real search results once the network is back
    if results and answered:
        try:
            write_json_cache(cache_file, results)
        except Exception:
            pass
    return results


def reverse_geocode(
    lat: float,
    lon: float,
    cache_dir: Path | str = "cache",
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Reverse-geocode a clicked/dragged map coordinate into a clean street/place label."""
    lat_r = round(float(lat), 4)
    lon_r = round(float(lon), 4)
    cdir = Path(cache_dir) / "geocoder"
    cdir.mkdir(parents=True, exist_ok=True)
    cache_file = cdir / f"rev_{lat_r:.4f}_{lon_r:.4f}.json"
    cached = read_json_cache(cache_file)
    if isinstance(cached, dict) and cached.get("label"):
        return cached

    result: dict[str, Any] | None = None
    try:
        resp = requests.get(
            "https://photon.komoot.io/reverse",
            params={"lat": lat_r, "lon": lon_r, "lang": "en"},
            headers={"User-Agent": _USER_AGENT},
            timeout=timeout_s,
        )
        if resp.ok:
            feats = resp.json().get("features") or []
            if feats:
                result = _format_photon_feature(feats[0])
    except Exception:
        pass

    if result is None:
        try:
            resp = requests.get(
                "https://nominatim.openstreetmap.org/reverse",
                params={"lat": lat_r, "lon": lon_r, "format": "jsonv2", "addressdetails": 1},
                headers={"User-Agent": _USER_AGENT},
                timeout=timeout_s,
            )
            if resp.ok:
                result = _format_nominatim_item(resp.json())
        except Exception:
            pass

    if result is None:
        lbl = f"{lat_r:.4f}, {lon_r:.4f}"
        result = {
            "label": lbl,
            "short_name": lbl,
            "lat": round(float(lat), 5),
            "lon": round(float(lon), 5),
            "city": "",
            "state": "",
            "country": "",
            "source": "coords",
        }
    else:
        # Preserve exact clicked coordinate alongside human label
        result["lat"] = round(float(lat), 5)
        result["lon"] = round(float(lon), 5)
        try:
            write_json_cache(cache_file, result)
        except Exception:
            pass

    return result
