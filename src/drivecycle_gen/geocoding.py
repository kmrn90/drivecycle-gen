"""Cached OSM-based place search (geocoding) and reverse geocoding for DriveCycle Studio.

Uses Photon (photon.komoot.io, MIT/Apache, OSM data) as the fast typeahead primary and
Nominatim (nominatim.openstreetmap.org, OSM data) as a fallback, with persistent disk
caching under `<cache_dir>/geocoder/` to respect fair-use limits and work offline on
repeat queries. Zero API keys required.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from pathlib import Path
from typing import Any

import requests

from drivecycle_gen.cachefile import read_json_cache, write_json_cache
from drivecycle_gen.regions import REGIONS

_USER_AGENT = "drivecycle-gen/0.1 (+https://github.com/kmrn90/drivecycle-gen)"
_COORD_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*$")


_US_NAMES = ("United States", "United States of America", "USA")
# What a result is: a town to drive to, or a whole county, state or country that only shares its name
_AREA_KINDS = {"county": "county", "state": "state", "province": "province", "country": "country"}
_AREA_KINDS.update({k: "region" for k in ("region", "state_district")})
_PLACE_KINDS = {"city", "town", "village", "hamlet", "municipality", "borough", "suburb", "locality"}


def _fold(text: str) -> str:
    """A name without case, accents or the words that set a county or city council apart from the town."""
    plain = "".join(ch for ch in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(ch))
    plain = re.sub(r"\b(county|parish|province|city of|town of|village of|ciudad de)\b", " ", plain)
    return " ".join(plain.split())


def _same_place_name(a: str, b: str) -> bool:
    fa, fb = _fold(a), _fold(b)
    return bool(fa) and fa == fb


def _labels(primary: str, street_part: str, city: str, state: str, country: str, kind: str) -> tuple[str, str]:
    """The full and the short label of a result: "Duluth, Minnesota", "Mendoza, Mendoza, Argentina".

    A part that only repeats the name is left out ("Niagara Falls, City of Niagara Falls"), and the country is
    named outside the United States, so that the Guadalajara in Spain and the one in Mexico can be told apart.
    """
    parts: list[str] = [primary]
    for part in (street_part, city, state):
        if part and not any(_same_place_name(part, p) for p in parts):
            parts.append(part)
    abroad = bool(country) and country not in _US_NAMES
    if abroad and not any(_same_place_name(country, p) for p in parts):
        parts.append(country)
    short = [primary]
    is_poi = kind not in _AREA_KINDS and kind not in _PLACE_KINDS
    for part in ((city, state, country) if is_poi else (state, country if abroad else "")):
        if part and not _same_place_name(part, primary):
            short.append(part)
            break
    return ", ".join(parts), ", ".join(short)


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
    # The county is not the town: used as one, it turned Duluth, Minnesota into "Duluth, Saint Louis"
    city = str(props.get("city") or props.get("town") or props.get("village") or "").strip()
    state = str(props.get("state") or "").strip()
    country = str(props.get("country") or "").strip()
    kind = str(props.get("type") or props.get("osm_value") or "").strip().lower()

    street_part = f"{housenumber} {street}".strip() if street else ""
    primary = name or street_part or city or f"{lat:.4f}, {lon:.4f}"
    label, short_name = _labels(primary, street_part if street_part != primary else "", city, state, country, kind)
    return {
        "label": label,
        "short_name": short_name,
        "lat": round(lat, 5),
        "lon": round(lon, 5),
        "city": city,
        "state": state,
        "country": country,
        "kind": kind,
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
    kind = str(item.get("addresstype") or item.get("type") or "").strip().lower()

    street_part = f"{hnum} {road}".strip() if road else ""
    primary = name or street_part or city or (display.split(",")[0].strip() if display else f"{lat:.4f}, {lon:.4f}")
    label, short_name = _labels(primary, "", city, state, country, kind)
    return {
        "label": label or display,
        "short_name": short_name,
        "lat": round(lat, 5),
        "lon": round(lon, 5),
        "city": city,
        "state": state,
        "country": country,
        "kind": kind,
        "source": "nominatim",
    }


def _km_between(a: dict[str, Any], b: dict[str, Any]) -> float:
    la1, lo1, la2, lo2 = (math.radians(float(x)) for x in (a["lat"], a["lon"], b["lat"], b["lon"]))
    h = math.sin((la2 - la1) / 2.0) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2.0) ** 2
    return 2.0 * 6371.0 * math.asin(min(1.0, math.sqrt(h)))


def _towns_before_their_regions(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Put a town ahead of the county, state or province of the same name, say which is which, drop repeats.

    The search services rank an area above the town it is named after: "Monterey, CA" gave the middle of
    Monterey County, 62 km from Monterey, and "Mendoza, Argentina" the middle of the province, 190 km away.
    Someone planning a drive means the town. The area stays in the list, just after it, marked as what it is.
    """
    def name_of(r: dict[str, Any]) -> str:
        return str(r.get("label") or "").split(",")[0]

    order: list[tuple[float, int]] = []
    out = [dict(r) for r in results]
    for i, r in enumerate(out):
        key = float(i)
        area = _AREA_KINDS.get(str(r.get("kind") or ""))
        if area:
            towns = [
                j
                for j, t in enumerate(out)
                if str(t.get("kind") or "") in _PLACE_KINDS and _same_place_name(name_of(t), name_of(r)) and _km_between(r, t) <= 400.0
            ]
            if towns:
                key = max(key, towns[0] + 0.5)
                first, _, rest = str(r["label"]).partition(",")
                if area not in _fold(first).split() and f"({area})" not in first and area not in first.lower():
                    r["label"] = f"{first} ({area}){',' if rest else ''}{rest}"
                    s_first, _, s_rest = str(r.get("short_name") or first).partition(",")
                    r["short_name"] = f"{s_first} ({area}){',' if s_rest else ''}{s_rest}"
        order.append((key, i))
    ranked = [out[i] for _, i in sorted(order)]
    kept: list[dict[str, Any]] = []
    for r in ranked:
        if any(k["label"] == r["label"] and _km_between(k, r) <= 30.0 for k in kept):
            continue  # the same town twice: its centre point and its boundary
        kept.append(r)
    return kept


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
                        "kind": "anchor",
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
                    "kind": "coords",
                    "source": "coords",
                }
            ]

    cdir = Path(cache_dir) / "geocoder"
    cdir.mkdir(parents=True, exist_ok=True)
    b_key = f"{bias_lat:.1f},{bias_lon:.1f}" if (bias_lat is not None and bias_lon is not None) else "none"
    # "v2": answers stored before towns were put ahead of their counties are not read back
    cache_hash = hashlib.sha256(f"v2|{q.lower()}|{limit}|{b_key}".encode()).hexdigest()[:16]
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
                params={"q": q, "format": "jsonv2", "addressdetails": 1, "limit": limit, "accept-language": "en"},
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

    results = _towns_before_their_regions(results)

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
                params={"lat": lat_r, "lon": lon_r, "format": "jsonv2", "addressdetails": 1, "accept-language": "en"},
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
            "kind": "coords",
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
