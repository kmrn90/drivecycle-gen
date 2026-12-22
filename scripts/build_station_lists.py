"""Download the bundled station lists again (see `src/drivecycle_gen/data/README.md`).

    python scripts/build_station_lists.py             # everything
    python scripts/build_station_lists.py europe      # or only these: chargers, fuel (both North America), europe, registers
    python scripts/build_station_lists.py registers --germany de.csv      # from files already here

One request for fuel, two for chargers, four for Europe. The three European charger registers are files of about 60 MB
(Germany), 130 MB (France) and 20 MB (Switzerland); those not given are downloaded. The US charger database refuses when its daily limit for keyless use is reached; a free key from
https://developer.nlr.gov/signup/ in the environment variable DRIVECYCLE_NLR_API_KEY lifts that.
After a refresh, rebuild the demo data too: the stations decide where trips stop.
"""

from __future__ import annotations

import argparse
import csv
import html
import io
import json
import os
import re
import sys
import tempfile
from collections import defaultdict
from datetime import date
from pathlib import Path
from statistics import median

import numpy as np
import requests
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drivecycle_gen.station_lists import (  # noqa: E402
    DATA_DIR, LIST_FILES, REGISTER_AREA_FILE, REGISTERS, StationList, in_europe, write_list, write_outlines)
from drivecycle_gen.stations import CLIENT_HEADERS, _power_value_kw, _present_sockets  # noqa: E402

AFDC_URL = "https://developer.nlr.gov/api/alt-fuel-stations/v1.json"
AFDC_KEY_ENV = "DRIVECYCLE_NLR_API_KEY"
QLEVER_URL = "https://qlever.dev/api/osm-planet"
FUEL_QUERY = """
PREFIX osmkey: <https://www.openstreetmap.org/wiki/Key:>
PREFIX geo: <http://www.opengis.net/ont/geosparql#>
PREFIX geof: <http://www.opengis.net/def/function/geosparql/>
SELECT ?s ?lat ?lon ?name ?brand ?operator ?access WHERE {
  ?s osmkey:amenity "fuel" . ?s geo:hasGeometry/geo:asWKT ?g .
  BIND(geof:centroid(?g) AS ?c) BIND(geof:latitude(?c) AS ?lat) BIND(geof:longitude(?c) AS ?lon)
  FILTER(?lat > 14.5 && ?lon > -180 && ?lon < -52)
  OPTIONAL { ?s osmkey:name ?name } OPTIONAL { ?s osmkey:brand ?brand }
  OPTIONAL { ?s osmkey:operator ?operator } OPTIONAL { ?s osmkey:access ?access }
}
"""
# Fast-charging plugs US and Canadian cars use, with an adapter where needed. CHAdeMO alone is no use to them.
AFDC_PLUGS_L2 = {"J1772": "J1772", "TESLA": "NACS"}
LODGING = {"HOTEL", "INN", "B_AND_B", "CAMPGROUND", "RV_PARK"}
# Most stations carry no facility type, so the name counts too
_LODGING_NAME = re.compile(
    r"\b(hotel|hôtel|motel|inn|suites?|resort|lodge|hostel|auberge|bed (?:and|&) breakfast|campground|rv park|koa"
    r"|marriott|hilton|hyatt|hampton|courtyard|best western|fairfield|sheraton|westin|doubletree|la quinta|ramada"
    r"|wyndham|radisson|springhill|towneplace|homewood|home2|staybridge|candlewood|drury|aloft|four seasons|ritz|super 8)\b",
    re.IGNORECASE,
)
_NOT_LODGING_NAME = re.compile(r"h[oô]tel de ville|(elks|moose|masonic) lodge", re.IGNORECASE)  # a town hall, a club


def at_lodging(name: str, facility_type: str | None = None) -> bool:
    """Whether a charger is at a place to spend the night."""
    return facility_type in LODGING or bool(_LODGING_NAME.search(name) and not _NOT_LODGING_NAME.search(name))
AFDC_PLUGS = {"J1772COMBO": "CCS1", "TESLA": "NACS", "CHADEMO": "CHAdeMO"}


def fuel_rows(csv_text: str) -> list[dict]:
    rows = {}
    for r in csv.DictReader(io.StringIO(csv_text)):
        if r["access"] not in ("private", "no", "members", "permit"):
            rows[r["s"]] = {"lat": float(r["lat"]), "lon": float(r["lon"]), "name": r["name"] or r["brand"] or r["operator"]}
    return [rows[k] for k in sorted(rows)]


def charger_rows(stations: list[dict], fast: bool = True) -> list[dict]:
    rows, known = [], AFDC_PLUGS if fast else AFDC_PLUGS_L2
    for st in stations:
        if st.get("restricted_access") is True:
            continue
        power, plugs = 0.0, set()
        for unit in st.get("ev_charging_units") or []:
            for name, info in (unit.get("connectors") or {}).items():
                if name in known and int((info or {}).get("port_count") or 0) > 0:
                    if name == "TESLA" and (float(info.get("power_kw") or 0.0) < 24.0) == fast and info.get("power_kw"):
                        continue  # the same plug serves both levels; this unit is the other kind
                    plugs.add(known[name])
                    if name != "CHADEMO":
                        power = max(power, float(info.get("power_kw") or 0.0))
        if not plugs:
            plugs = {known[c] for c in st.get("ev_connector_types") or [] if c in known}
        network = str(st.get("ev_network") or "").replace(" Network", "").replace("_", " ").strip()
        if not fast:  # Level 2 goes up to 19.2 kW; most give 6 to 8, which stands in where no power is given
            power = power if 3.0 <= power <= 19.5 else 7.2
        elif power < 20.0:  # not given: Superchargers are 150 kW or more, other old units mostly 50 kW
            power = 150.0 if "tesla" in network.lower() else 50.0
        rows.append({
            "id": int(st["id"]), "lat": float(st["latitude"]), "lon": float(st["longitude"]),
            "name": st.get("station_name") or "", "brand": "" if network.lower() == "non-networked" else network,
            "power_kw": min(400.0, power), "ports": int(st.get("ev_dc_fast_num" if fast else "ev_level2_evse_num") or 0),
            "plugs": sorted(plugs), **({} if fast else {"lodging": at_lodging(st.get("station_name") or "", st.get("facility_type"))}),
        })
    return sorted(rows, key=lambda r: r["id"])


# --- Europe, all from OpenStreetMap ---

_EU_PREFIXES = """
PREFIX osmkey: <https://www.openstreetmap.org/wiki/Key:>
PREFIX geo: <http://www.opengis.net/ont/geosparql#>
PREFIX geof: <http://www.opengis.net/def/function/geosparql/>
"""
# A little more than `in_europe`, so that a road along its edge has the stations on both sides
_EU_PLACE = """?s geo:hasGeometry/geo:asWKT ?g .
  BIND(geof:centroid(?g) AS ?c) BIND(geof:latitude(?c) AS ?lat) BIND(geof:longitude(?c) AS ?lon)
  FILTER(?lat > 27 && ?lat < 72 && ?lon > -33 && ?lon < 46)"""
_EU_MARGIN_DEG = 0.5
_TAG_SEP = "\x1f"


def _eu_tags_query(which: str) -> str:
    """Every tag of each matching element, in one column."""
    return _EU_PREFIXES + f"""SELECT ?s ?lat ?lon (GROUP_CONCAT(?kv; separator="\\u001F") AS ?tags) WHERE {{
  ?s {which} . {_EU_PLACE}
  ?s ?p ?o . FILTER(STRSTARTS(STR(?p), "https://www.openstreetmap.org/wiki/Key:"))
  BIND(CONCAT(STRAFTER(STR(?p), "wiki/Key:"), "=", STR(?o)) AS ?kv)
}} GROUP BY ?s ?lat ?lon"""


EU_QUERIES = {
    "stations": _eu_tags_query('osmkey:amenity "charging_station"'),
    "points": _eu_tags_query('osmkey:man_made "charge_point"'),
    "lodging": _EU_PREFIXES + f"""SELECT ?s ?lat ?lon WHERE {{
  VALUES ?t {{ "hotel" "motel" "guest_house" "hostel" "camp_site" "caravan_site" }} ?s osmkey:tourism ?t . {_EU_PLACE}
}}""",
    "fuel": _EU_PREFIXES + f"""SELECT ?s ?lat ?lon ?name ?brand ?operator ?access WHERE {{
  ?s osmkey:amenity "fuel" . {_EU_PLACE}
  OPTIONAL {{ ?s osmkey:name ?name }} OPTIONAL {{ ?s osmkey:brand ?brand }}
  OPTIONAL {{ ?s osmkey:operator ?operator }} OPTIONAL {{ ?s osmkey:access ?access }}
}}""",
}
_OPEN_ACCESS = {"", "yes", "public", "customers", "permissive", "destination", "designated", "visitors", "unknown"}
_TESLA_DC, _CCS2 = {"tesla_supercharger", "tesla_supercharger_ccs"}, {"type2_combo", "ccs"}
_TYPE2, _TESLA_AC = {"type2", "type2_cable"}, {"tesla_destination", "tesla_standard"}
_CAR_SOCKETS = _TESLA_DC | _CCS2 | _TYPE2 | _TESLA_AC | {"chademo"}
_AC_MOST_KW = 22.0  # the simulator takes anything above for a DC charger; hardly a car draws more from an AC one
UNKNOWN_FAST_KW, UNKNOWN_TESLA_KW, UNKNOWN_AC_KW = 50.0, 150.0, 11.0
_KNOWN_NETWORK = 10  # so many sites of a network must give a power (or their plugs) to speak for its others
_POINT_REACH_M, _LODGING_REACH_M = 40.0, 75.0
_SAME_SITE_M = {"fast": 100.0, "level2": 50.0}


def _ground_xyz(lat: list[float], lon: list[float]) -> np.ndarray:
    la, lo = np.radians(np.array(lat, dtype=float)), np.radians(np.array(lon, dtype=float))
    return 6_371_000.0 * np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)


def tagged_elements(csv_text: str) -> list[dict]:
    """The answer to a query of `_eu_tags_query`: position and tags of each element, in a fixed order."""
    out = {}
    for r in csv.DictReader(io.StringIO(csv_text)):
        tags = dict(kv.partition("=")[::2] for kv in r["tags"].split(_TAG_SEP))
        out[r["s"]] = {"lat": float(r["lat"]), "lon": float(r["lon"]), "tags": tags}
    return [out[k] for k in sorted(out)]


def _output_kw(tags: dict[str, str], sockets: set[str]) -> float:
    """Highest power given for any of the sockets."""
    return max((_power_value_kw(tags.get(f"socket:{s}:output", ""), 1000.0) for s in sockets), default=0.0)


def _site_kw(tags: dict[str, str]) -> float:
    return max(_power_value_kw(tags.get(k, ""), 1000.0) for k in ("charging_station:output", "maxpower"))


def _count(tags: dict[str, str], sockets: set[str]) -> int:
    """How many of these sockets there are, 0 when not given."""
    return max((_whole(tags.get(f"socket:{s}", "")) for s in sockets), default=0)


def _whole(text: str) -> int:
    """A number of plugs; 0 when it is none, or more than any site has (some give the power there)."""
    return int(text) if text.isdecimal() and int(text) <= 100 else 0


def _network(tags: dict[str, str]) -> str:
    return tags.get("brand") or tags.get("network") or tags.get("operator") or ""


def _is_tesla(tags: dict[str, str]) -> bool:
    return any(re.search(r"\btesla\b", tags.get(k, ""), re.IGNORECASE) for k in ("brand", "network", "operator", "name"))


def _tesla_only(tags: dict[str, str]) -> bool:
    """Whether a Tesla site is said to be for Teslas alone.

    Not by `access=customers`: 16 of the 17 such sites in central Germany are in the register of chargers open to all.
    """
    return "tesla" in tags.get("access:conditional", "").lower() or tags.get("access") == "permit"


def _open_to_cars(tags: dict[str, str]) -> bool:
    access = tags.get("access", "").split(";")[0].strip().lower()
    if access not in _OPEN_ACCESS and not (access == "permit" and _is_tesla(tags)):
        return False
    if tags.get("motorcar") in ("no", "private", "permit") or "only" in (tags.get("hgv"), tags.get("bicycle")):
        return False
    sockets = _present_sockets(tags)
    if sockets:
        return bool(sockets & _CAR_SOCKETS)  # not one for bicycles, buses or household plugs alone
    for_others = any(tags.get(k) in ("yes", "designated") for k in ("bicycle", "scooter", "bus", "boat", "hgv"))
    return not for_others or tags.get("motorcar") in ("yes", "designated")


def _with_points(stations: list[dict], points: list[dict]) -> list[dict]:
    """The stations, each with the sockets and powers of the single charge points mapped beside it, where it has none itself."""
    if not stations or not points:
        return stations
    tree = cKDTree(_ground_xyz([s["lat"] for s in stations], [s["lon"] for s in stations]))
    dist, at = tree.query(_ground_xyz([p["lat"] for p in points], [p["lon"] for p in points]), distance_upper_bound=_POINT_REACH_M)
    beside: dict[int, list[dict]] = defaultdict(list)
    for p, d, k in zip(points, dist, at):
        if np.isfinite(d):
            beside[int(k)].append(p["tags"])
    out = list(stations)
    for k, tag_sets in beside.items():
        tags = dict(stations[k]["tags"])
        own = _present_sockets(tags) & _CAR_SOCKETS
        for s in sorted(set().union(*(_present_sockets(t) for t in tag_sets)) & _CAR_SOCKETS):
            if own and s not in own:
                continue
            having = [t for t in tag_sets if s in _present_sockets(t)]
            if s not in own:
                tags[f"socket:{s}"] = str(sum(max(1, _count(t, {s})) for t in having))
            if not _output_kw(tags, {s}):
                kw = max(_output_kw(t, {s}) for t in having)
                if kw:
                    tags[f"socket:{s}:output"] = f"{kw:g} kW"
        out[k] = {**stations[k], "tags": tags}
    return out


def _merge_sites(rows: list[dict], reach_m: float, any_network_m: float = 0.0) -> list[dict]:
    """One row for each site: rows of one network within `reach_m` of its strongest charger are the same site.

    So are those of any network within `any_network_m`. They do not add to the number of plugs: they are mostly the same
    chargers again, reported by the owner and by the operator.
    """
    if not rows:
        return rows
    order = sorted(range(len(rows)), key=lambda k: (-rows[k]["power_kw"], -rows[k]["ports"], rows[k]["lat"], rows[k]["lon"]))
    near = cKDTree(_ground_xyz([r["lat"] for r in rows], [r["lon"] for r in rows]))
    beside = near.query_ball_point(near.data, reach_m)
    taken, out = np.zeros(len(rows), dtype=bool), []
    for k in order:
        if taken[k]:
            continue
        own = [j for j in beside[k] if not taken[j] and rows[j]["brand"].lower() == rows[k]["brand"].lower()]
        group = own
        if any_network_m:
            close = [j for j in beside[k] if not taken[j] and np.linalg.norm(near.data[j] - near.data[k]) <= any_network_m]
            group = sorted({*own, *close})
        taken[group] = True
        counts = [rows[j]["ports"] for j in own]
        site = {**rows[k], "plugs": sorted(set().union(*(rows[j]["plugs"] for j in group)))}
        site["ports"] = sum(max(1, n) for n in counts) if any(counts) else 0
        if "lodging" in site:
            site["lodging"] = any(rows[j]["lodging"] for j in group)
        out.append(site)
    return out


def european_charger_rows(stations: list[dict], points: list[dict], lodging: list[tuple[float, float]]) -> tuple[list[dict], list[dict], dict]:
    """Fast and Level 2 sites from OpenStreetMap elements, and counts of what had to be assumed.

    Many elements give no plug or no power. In this order: the charge points mapped beside the station, what the
    network's other sites have, and else a cautious guess (50 kW for a fast charger, 150 kW for a Tesla one, 11 kW for AC).
    """
    stations = _with_points([s for s in stations if _open_to_cars(s["tags"])], points)
    known: dict[str, list[bool]] = defaultdict(list)
    powers: dict[str, list[float]] = defaultdict(list)
    for s in stations:
        sockets, net = _present_sockets(s["tags"]), _network(s["tags"]).lower()
        if sockets & _CAR_SOCKETS:
            is_fast = bool(sockets & (_CCS2 | _TESLA_DC))
            known[net].append(is_fast)
            if is_fast and (kw := _output_kw(s["tags"], sockets & (_CCS2 | _TESLA_DC))) >= 20.0:
                powers[net].append(min(400.0, kw))
    usual_kw = {n: median(v) for n, v in powers.items() if n and len(v) >= _KNOWN_NETWORK}
    fast_only = {n for n, v in known.items() if n and len(v) >= _KNOWN_NETWORK and sum(v) >= 0.9 * len(v)}

    fast: list[dict] = []
    slow: list[dict] = []
    for s in stations:
        tags, sockets = s["tags"], _present_sockets(s["tags"]) & _CAR_SOCKETS
        net, tesla = _network(tags), _is_tesla(tags)
        base = {"lat": s["lat"], "lon": s["lon"], "name": tags.get("name") or net, "brand": net}
        dc, ac = sockets & (_CCS2 | _TESLA_DC), sockets & (_TYPE2 | _TESLA_AC)
        guessed_plug = not sockets and (_site_kw(tags) >= 50.0 or net.lower() in fast_only)
        if dc or guessed_plug:
            plugs = {"CCS2"} if dc & _CCS2 or not (dc or tesla) else set()
            if tesla or dc & _TESLA_DC:
                plugs = {"Tesla"} | (set() if _tesla_only(tags) else plugs)
            if "chademo" in sockets:
                plugs.add("CHAdeMO")
            kw, how = _output_kw(tags, dc), "given"
            if kw < 20.0 and _site_kw(tags) >= 20.0 and (not ac or _site_kw(tags) >= 50.0):
                kw = _site_kw(tags)
            if kw < 20.0:
                kw, how = (usual_kw[net.lower()], "network") if net.lower() in usual_kw else (UNKNOWN_TESLA_KW if tesla else UNKNOWN_FAST_KW, "assumed")
            ports = _count(tags, dc) or (_whole(tags.get("capacity", "")) if not ac else 0)
            fast.append({**base, "power_kw": min(400.0, kw), "ports": ports, "plugs": sorted(plugs), "how": how, "plug_given": bool(dc)})
        if ac or not (sockets or guessed_plug):
            kw = _output_kw(tags, ac) or (0.0 if dc else _site_kw(tags))
            plugs = {"Type 2"} if ac & _TYPE2 else ({"Tesla"} if ac or tesla else set())
            ports = _count(tags, ac) or (_whole(tags.get("capacity", "")) if not dc else 0)
            slow.append({**base, "power_kw": min(_AC_MOST_KW, kw) if kw >= 2.0 else UNKNOWN_AC_KW, "ports": ports, "plugs": sorted(plugs),
                         "how": "given" if kw >= 2.0 else "assumed", "plug_given": bool(ac), "lodging": at_lodging(base["name"])})
    if slow and lodging:
        tree = cKDTree(_ground_xyz([p[0] for p in lodging], [p[1] for p in lodging]))
        dist, _ = tree.query(_ground_xyz([r["lat"] for r in slow], [r["lon"] for r in slow]), distance_upper_bound=_LODGING_REACH_M)
        for r, d in zip(slow, dist):
            r["lodging"] = r["lodging"] or bool(np.isfinite(d))
    fast, slow = _merge_sites(fast, _SAME_SITE_M["fast"]), _merge_sites(slow, _SAME_SITE_M["level2"])
    about = {}
    for label, rows in (("fast", fast), ("level2", slow)):
        about[label] = {"sites": len(rows), "plug not given": sum(not r["plug_given"] for r in rows)}
        about[label].update({f"power {how}": sum(r["how"] == how for r in rows) for how in ("given", "network", "assumed")})
    return fast, slow, about


# --- The charger registers of Germany, France and Switzerland ---

BNETZA_PAGE = "https://www.bundesnetzagentur.de/DE/Fachthemen/ElektrizitaetundGas/E-Mobilitaet/start.html"
IRVE_URL = "https://proxy.transport.data.gouv.fr/resource/consolidation-transport-irve-statique"
BFE_URL = "https://data.geo.admin.ch/ch.bfe.ladestellen-elektromobilitaet/data/ch.bfe.ladestellen-elektromobilitaet_en.json"
OUTLINE_URL = "https://nominatim.openstreetmap.org/lookup"
OUTLINE_IDS = {"germany": "R51477", "france": "R1403916", "switzerland": "R51701"}  # France without its overseas parts
_BORDER_MARGIN_M = 2000.0  # the outlines are simplified, to about 1 km
_ANY_NETWORK_M = 10.0
_LEGAL_FORM = re.compile(
    r"[,\s]+(?:g?mbh\s*(?:&|und|u\.)\s*co\.?\s*(?:kg|ohg)(?:aa)?|(?:ag|se)\s*(?:&|und)\s*co\.?\s*kg|g?mbh|aktiengesellschaft"
    r"|ag|se|kg|ohg|e\.\s?v\.|e\.?\s?g\.|s\.?a\.?s\.?|s\.?a\.?|sàrl|sarl)\s*$", re.IGNORECASE)
# Lodging in the languages of the three countries, on top of `at_lodging`
_LODGING_NAME_EU = re.compile(r"\b(\w*hotel|gasthof|gasthaus|pension|camping|campingplatz|jugendherberge|g[iî]tes?|chambres? d'h[oô]tes?)\b", re.IGNORECASE)
_NOT_LODGING_NAME_EU = re.compile(r"h[oô]tel[ -](de|du|des|d')[ -]?(la |l')?(ville|d[ée]partement|r[ée]gion|police|imp[oô]ts|agglom|m[ée]tropole|communaut)", re.IGNORECASE)


def _number(text: str | None) -> float:
    try:
        return float(str(text or "").replace(",", ".").strip())
    except ValueError:
        return 0.0


def _company(text: str) -> str:
    """The name of an operator without its legal form."""
    text = " ".join(text.split())
    while (shorter := _LEGAL_FORM.sub("", text)) and shorter != text:
        text = shorter
    return re.sub(r"^(\w+) (?:GmbH|SAS|SA) (?=\1\b)", "", text)  # "IONITY GmbH IONITY Langres"


def _register_row(lat: float, lon: float, kw: float, fast: bool, operator: str, town: str, about: str = "", chademo: bool = False) -> dict:
    brand = _company(operator)
    town = town.title() if town.isupper() else town
    if town.lower() in brand.lower() or town.lower() == "france":
        town = ""
    plugs = {"CCS2" if fast else "Type 2"} | ({"CHAdeMO"} if chademo else set())
    if re.search(r"\btesla\b", brand, re.IGNORECASE):
        plugs.add("Tesla")
    text = f"{operator} {about}"
    stay = at_lodging(text) or bool(_LODGING_NAME_EU.search(text))
    return {
        "lat": lat, "lon": lon, "power_kw": kw, "ports": 1, "brand": brand, "name": ", ".join(x for x in (brand, town) if x),
        "plugs": sorted(plugs), **({} if fast else {"lodging": stay and not _NOT_LODGING_NAME_EU.search(text)}),
    }


def germany(path: Path) -> tuple[list[dict], list[dict], str]:
    """Each charging point of the German register that a car can use, fast (CCS2) and Level 2 (Type 2), and its date."""
    lines = path.read_text(encoding="utf-8-sig").splitlines(keepends=True)
    head = next(k for k, line in enumerate(lines) if line.startswith("Ladeeinrichtungs-ID"))
    day, month, year = re.search(r"Aktualisierung vom: (\d\d)\.(\d\d)\.(\d{4})", "".join(lines[:head])).groups()  # type: ignore[union-attr]
    fast, slow = [], []
    for r in csv.DictReader(lines[head:], delimiter=";"):
        operator = r["Anzeigename (Karte)"] or r["Betreiber"]
        place = (_number(r["Breitengrad"]), _number(r["Längengrad"]))
        for k in range(1, 7):
            plugs = [p.strip() for p in (r[f"Steckertypen{k}"] or "").split(";") if p.strip()]
            powers = [_number(p) for p in (r[f"Nennleistung Stecker{k}"] or "").split(";")]
            if len(powers) != len(plugs):  # one power for all of them
                powers = [max(powers)] * len(plugs)
            dc = [kw for plug, kw in zip(plugs, powers) if "Combo 2" in plug]
            ac = [kw for plug, kw in zip(plugs, powers) if "Typ 2" in plug]
            if dc or ac:
                row = _register_row(*place, max(dc or ac), bool(dc), operator, r["Ort"], f"{r['Betreiber']} {r['Standortbezeichnung']}",
                                    bool(dc) and any("CHAdeMO" in p for p in plugs))
                (fast if dc else slow).append(row)
    return fast, slow, f"{year}-{month}-{day}"


def france(path: Path) -> tuple[list[dict], list[dict], str]:
    """The same for the French register.

    Points marked "Accès réservé" are taken as well: among them are public car parks and motorway sites, and OpenStreetMap
    has the fast ones of them more often (61%) than the others (41%).
    """
    fast, slow, as_of = [], [], ""
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            who = f"{r['nom_enseigne']} {r['nom_operateur']} {r['nom_station']}"
            if r["station_deux_roues"].lower() in ("true", "1") or re.search(r"\b(milence|poids[ -]lourds?)\b", who, re.IGNORECASE):
                continue  # for two-wheelers or lorries
            as_of = max(as_of, r["datagouv_last_modified"][:10])
            kw = _number(r["puissance_nominale"])
            kw = kw / 1000.0 if kw > 1000.0 else kw
            ccs, type2 = (r[c].lower() in ("true", "1") for c in ("prise_type_combo_ccs", "prise_type_2"))
            is_fast = ccs and not (type2 and 0.0 < kw <= _AC_MOST_KW)
            if ccs or type2:
                town = re.search(r"\b\d{5}[ ,]+([^,\d]+)", r["adresse_station"]) or re.match(r"([^,\d]+), France\b", r["nom_station"])
                row = _register_row(
                    _number(r["consolidated_latitude"]), _number(r["consolidated_longitude"]), kw, is_fast, r["nom_enseigne"] or r["nom_operateur"],
                    town.group(1).strip() if town else "", r["nom_station"], is_fast and r["prise_type_chademo"].lower() in ("true", "1"))
                (fast if is_fast else slow).append(row)
    return fast, slow, as_of


def switzerland(path: Path) -> tuple[list[dict], list[dict], str]:
    """The same for the Swiss one."""
    data = json.loads(path.read_text(encoding="utf-8"))
    fast, slow = [], []
    for f in data["features"]:
        lon, lat = f["geometry"]["coordinates"][:2]
        text = f["properties"]["description"]
        about = {k: html.unescape(re.sub(r"<[^>]+>", "", v)).strip() for k, v in re.findall(r'<td class="cell-left">([^<]*)</td><td>(.*?)</td>', text)}
        operator = about.get("Operator", "")
        if operator in ("", "Not specified"):
            operator = {"CH*ECU": "eCarUp", "CH*AVI": "AVIA VOLT Suisse"}.get(f["id"][:6], "")
        town = re.search(r"\b\d{4} ([^,\d]+)$", about.get("Location", ""))
        plugs = re.findall(r"<td>Socket ([^<]*)<br/>([\d.]+) ?kW", text)
        for plug, kw in plugs:
            if plug in ("CCS", "Type 2"):
                row = _register_row(lat, lon, float(kw), plug == "CCS", operator.split(" | ")[0], town.group(1).strip() if town else "",
                                    f"{about.get('Infrastructure', '')} {about.get('Location', '')}", plug == "CCS" and any(p == "CHAdeMO" for p, _ in plugs))
                (fast if plug == "CCS" else slow).append(row)
    return fast, slow, data["generated_at"][:10]


READ_REGISTER = {"germany": germany, "france": france, "switzerland": switzerland}


def _near_country(rows: list[dict], rings: list[np.ndarray]) -> list[dict]:
    """The rows in the country or just outside its simplified outline; the others have a wrong position."""
    lat, lon = np.array([r["lat"] for r in rows]), np.array([r["lon"] for r in rows])
    inside = np.zeros(len(rows), dtype=bool)
    edge = []
    for ring in rings:
        (x0, y0), (x1, y1) = ring[:-1].T, ring[1:].T
        for part in np.array_split(np.arange(len(rows)), len(rows) // 5000 + 1):
            crosses = (y0 > lat[part, None]) != (y1 > lat[part, None])
            with np.errstate(divide="ignore", invalid="ignore"):
                crosses &= lon[part, None] < x0 + (x1 - x0) * (lat[part, None] - y0) / (y1 - y0)
            inside[part] ^= crosses.sum(axis=1) % 2 == 1
        for (ax, ay), (bx, by) in zip(ring[:-1], ring[1:]):  # points along the outline, 500 m apart at most
            n = int(np.hypot(bx - ax, by - ay) / 0.004) + 1
            edge.append(np.column_stack([np.linspace(ay, by, n, endpoint=False), np.linspace(ax, bx, n, endpoint=False)]))
    line = np.concatenate(edge)
    dist, _ = cKDTree(_ground_xyz(line[:, 0], line[:, 1])).query(_ground_xyz(lat, lon), distance_upper_bound=_BORDER_MARGIN_M)
    return [r for r, ok in zip(rows, inside | np.isfinite(dist)) if ok]


def register_sites(points: list[dict], fast: bool) -> tuple[list[dict], dict]:
    """The sites of a register's charging points, and counts of what had to be assumed (as for OpenStreetMap)."""
    powers: dict[str, list[float]] = defaultdict(list)
    for p in points:
        if p["power_kw"] >= 20.0:
            powers[p["brand"].lower()].append(min(400.0, p["power_kw"]))
    rows = []
    for p in points:
        kw, how = p["power_kw"], "given"
        if fast and kw < 20.0:
            others = powers[p["brand"].lower()]
            kw, how = (median(others), "network") if len(others) >= _KNOWN_NETWORK else (UNKNOWN_TESLA_KW if "Tesla" in p["plugs"] else UNKNOWN_FAST_KW, "assumed")
        elif not fast and kw < 2.0:
            kw, how = UNKNOWN_AC_KW, "assumed"
        rows.append({**p, "power_kw": min(400.0 if fast else _AC_MOST_KW, kw), "how": how})
    sites = _merge_sites(rows, _SAME_SITE_M["fast" if fast else "level2"], _ANY_NETWORK_M)
    return sites, {"sites": len(sites), "points": len(points), **{f"power {how}": sum(s["how"] == how for s in sites) for how in ("given", "network", "assumed")}}


def _download(url: str, to: Path) -> Path:
    print(f"downloading {url}")
    with requests.get(url, headers=CLIENT_HEADERS, stream=True, timeout=(10.0, 300.0)) as resp:
        resp.raise_for_status()
        with open(to, "wb") as f:
            for block in resp.iter_content(1 << 20):
                f.write(block)
    return to


def _register_url(area: str) -> str:
    if area != "germany":
        return {"france": IRVE_URL, "switzerland": BFE_URL}[area]
    page = requests.get(BNETZA_PAGE, headers=CLIENT_HEADERS, timeout=60.0)  # the file has its date in its name
    page.raise_for_status()
    found = re.search(r'https://data\.bundesnetzagentur\.de/[^"]*Ladesaeulenregister[^"]*\.csv', page.text)
    if not found:
        raise SystemExit(f"No register file is linked on {BNETZA_PAGE} any more.")
    return found.group(0)


def download_outlines() -> dict[str, list[np.ndarray]]:
    resp = requests.get(OUTLINE_URL, headers=CLIENT_HEADERS, timeout=60.0, params={
        "osm_ids": ",".join(OUTLINE_IDS.values()), "polygon_geojson": 1, "polygon_threshold": 0.01, "format": "json"})
    resp.raise_for_status()
    return read_outlines(resp.json())


def read_outlines(answer: list[dict]) -> dict[str, list[np.ndarray]]:
    """The outer rings and holes of each country, from the address service's answer."""
    shapes = {f"R{r['osm_id']}": r["geojson"] for r in answer}
    out = {}
    for area, osm_id in OUTLINE_IDS.items():
        shape = shapes[osm_id]
        out[area] = [np.array(ring, dtype=float) for part in ([shape["coordinates"]] if shape["type"] == "Polygon" else shape["coordinates"]) for ring in part]
    return out


def build_registers(files: dict[str, Path], outlines: dict[str, list[np.ndarray]]) -> None:
    write_outlines(DATA_DIR / REGISTER_AREA_FILE, outlines)
    with tempfile.TemporaryDirectory() as folder:
        for area in REGISTERS:
            path = files.get(area) or _download(_register_url(area), Path(folder) / area)
            fast, slow, as_of = READ_REGISTER[area](path)
            for kind, points in (("ev_dc_fast", fast), ("ev_l2", slow)):
                sites, about = register_sites(_near_country(points, outlines[area]), kind == "ev_dc_fast")
                print(f"{area.title()}, {kind}: " + ", ".join(f"{n} {what}" for what, n in about.items()))
                _save(area, kind, sites, as_of)


def _ask_qlever(query: str) -> str:
    resp = requests.post(QLEVER_URL, data={"query": query}, headers={**CLIENT_HEADERS, "Accept": "text/csv"}, timeout=(10.0, 300.0))
    if resp.status_code == 429:
        raise SystemExit("The OpenStreetMap query service is busy (its hourly allowance is used up). Try again in an hour.")
    resp.raise_for_status()
    return resp.content.decode("utf-8")


def _qlever_date() -> str:
    about = requests.get(QLEVER_URL, params={"cmd": "stats"}, headers=CLIENT_HEADERS, timeout=60.0).json()["name-index"]
    found = re.search(r"updates until (\d{4}-\d\d-\d\d)", about)
    return found.group(1) if found else date.today().isoformat()


def download_europe() -> tuple[dict[str, list[dict]], str]:
    answers = {name: _ask_qlever(query) for name, query in EU_QUERIES.items()}
    stays = [(float(r["lat"]), float(r["lon"])) for r in csv.DictReader(io.StringIO(answers["lodging"]))]
    fast, slow, about = european_charger_rows(tagged_elements(answers["stations"]), tagged_elements(answers["points"]), stays)
    for label, counts in about.items():
        print(f"Europe, {label}: " + ", ".join(f"{n} {what}" for what, n in counts.items()))
    rows = {"fuel": fuel_rows(answers["fuel"]), "ev_dc_fast": fast, "ev_l2": slow}
    return {kind: [r for r in v if in_europe(r["lat"], r["lon"], _EU_MARGIN_DEG)] for kind, v in rows.items()}, _qlever_date()


def download_fuel() -> tuple[list[dict], str]:
    return fuel_rows(_ask_qlever(FUEL_QUERY)), _qlever_date()


def download_chargers(fast: bool = True) -> tuple[list[dict], str]:
    resp = requests.get(
        AFDC_URL,
        params={"fuel_type": "ELEC", "ev_charging_level": "dc_fast" if fast else "2", "status": "E", "access": "public", "country": "all", "limit": "all"},
        headers={**CLIENT_HEADERS, "X-Api-Key": os.environ.get(AFDC_KEY_ENV) or "DEMO_KEY"},
        timeout=(10.0, 900.0),
    )
    if resp.status_code == 429:
        hours = int(resp.headers.get("Retry-After") or 0) / 3600.0
        raise SystemExit(f"The charger database's limit is reached; it opens again in {hours:.1f} hours. A free key lifts it: see the top of this file.")
    resp.raise_for_status()
    return charger_rows(resp.json()["fuel_stations"], fast), date.today().isoformat()


def _save(area: str, kind: str, rows: list[dict], as_of: str) -> None:
    path = DATA_DIR / LIST_FILES[area][kind]
    before = len(StationList(path, area)) if path.exists() else 0
    if len(rows) < max(500 if area in REGISTERS else 1000, 0.8 * before):
        raise SystemExit(f"{path.name}: only {len(rows)} stations came back, against {before} now. The file was not changed.")
    write_list(path, rows, as_of)
    print(f"{path.name}: {len(rows)} stations as of {as_of} (before: {before}), {path.stat().st_size / 1e6:.2f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the bundled station lists again.")
    parser.add_argument("which", nargs="?", choices=["fuel", "chargers", "europe", "registers"], help="only these (default: all)")
    for area in REGISTERS:
        parser.add_argument(f"--{area}", type=Path, help=f"the register file of {area.title()}, instead of a download")
    args = parser.parse_args()
    which = args.which
    jobs = (("fuel", "fuel", download_fuel), ("chargers", "ev_dc_fast", download_chargers), ("chargers", "ev_l2", lambda: download_chargers(False)))
    for name, kind, download in jobs:
        if which in (None, name):
            _save("north_america", kind, *download())
    if which in (None, "europe"):
        lists, as_of = download_europe()
        for kind, rows in lists.items():
            _save("europe", kind, rows, as_of)
    if which in (None, "registers"):
        build_registers({area: getattr(args, area) for area in REGISTERS if getattr(args, area)}, download_outlines())


if __name__ == "__main__":
    main()
