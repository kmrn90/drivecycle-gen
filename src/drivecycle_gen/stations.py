"""Real-world refueling and EV charging station discovery and corridor snapping.

Queries OpenStreetMap's Overpass API (with local JSON caching under `cache/stations/`)
for real `amenity=fuel` and `amenity=charging_station` locations near any route point,
with a built-in curated catalog of real-world corridor stations across Metro Detroit,
the Great Lakes I-75/I-94 corridors, and the Colorado I-70 mountain corridor for fast,
deterministic offline operation.
"""

from __future__ import annotations

import math
import re
import time
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
import requests

from drivecycle_gen.cachefile import read_json_cache, write_json_cache
from drivecycle_gen.models import GeoPoint, Route, StationRecord
from drivecycle_gen.station_lists import covers, stations_near

StationKind = Literal["any", "fuel", "ev_dc_fast", "ev_l2", "both"]

OVERPASS_URLS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
)

# Overpass servers turn away requests that do not say what program is asking
CLIENT_HEADERS = {"User-Agent": "drive-cycle-simulator/0.1"}


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp * 0.5) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl * 0.5) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


# Largest output a charging point is taken to have; anything above is a tagging mistake
_MAX_CHARGER_KW = 400.0
_POWER_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(mw|kw|kva|w|va)?(?![a-z])")
_POWER_UNIT_KW = {"mw": 1000.0, "kw": 1.0, "kva": 1.0, "w": 0.001, "va": 0.001}
_COUNT_PREFIX_RE = re.compile(r"\d+\s*[x×*]\s*")
_SOCKET_ABSENT = {"no", "0", "none", "false", ""}


def _power_value_kw(raw: object, most_kw: float = _MAX_CHARGER_KW) -> float:
    """Largest charging power (kW) named in one OSM tag value, 0.0 when there is none.

    Handles "150 kW", "2 x 150 kW" (two points of 150 kW, not 2 kW), "50 kW;150 kW", "11000 W" and bare
    numbers, which OSM gives in watts when they are large ("22000") and in kW when small ("7.4").
    """
    best = 0.0
    for part in re.split(r"[;,/|]", str(raw).lower()):
        part = _COUNT_PREFIX_RE.sub("", part.strip())  # "2 x 150 kw" -> "150 kw"
        for m in _POWER_RE.finditer(part):
            val = float(m.group(1))
            unit = m.group(2)
            if unit:
                kw = val * _POWER_UNIT_KW[unit]
            else:
                kw = val / 1000.0 if val > 1000.0 else val
            if 0.0 < kw <= most_kw:
                best = max(best, kw)
    return best


def _present_sockets(tags: dict[str, str]) -> set[str]:
    """Socket types the station is tagged as having: `socket:chademo=no` (or 0) means it has none."""
    named: set[str] = set()
    absent: set[str] = set()
    for key, value in tags.items():
        parts = str(key).lower().split(":")
        if len(parts) < 2 or parts[0] != "socket" or not parts[1]:
            continue
        named.add(parts[1])  # "socket:nacs" and "socket:nacs:output" both name the type
        if len(parts) == 2 and str(value).strip().lower() in _SOCKET_ABSENT:
            absent.add(parts[1])
    return named - absent


def _parse_power_kw(tags: dict[str, str]) -> float:
    """Extract peak charger output power (kW) from OSM charging_station tags."""
    best = 0.0
    for k, v in tags.items():
        if "output" not in k and k != "maxpower":
            continue
        best = max(best, _power_value_kw(v))
    if best > 0.0:
        return round(best, 1)
    # Infer DC fast from well-known fast-charging networks when output tag is omitted
    text = f"{tags.get('name', '')} {tags.get('brand', '')} {tags.get('operator', '')} {tags.get('network', '')}".lower()
    if "supercharger" in text:
        return 250.0
    if any(k in text for k in ("electrify america", "evgo", "ionna", "francis energy", "fast charger", "dc fast")):
        return 150.0
    if any(k in sock for sock in _present_sockets(tags) for k in ("chademo", "type1_combo", "type2_combo", "ccs", "nacs", "tesla_supercharger")):
        return 150.0
    return 7.2


def _parse_plugs(tags: dict[str, str], is_fuel: bool) -> list[str]:
    if is_fuel:
        return ["Gasoline", "Diesel"]
    plugs: list[str] = []
    # Tags that say a socket type is absent do not count; names and brands still do ("Tesla Supercharger")
    counted = {k: v for k, v in tags.items() if not str(k).lower().startswith("socket:")}
    joined = " ".join(_present_sockets(tags)) + " " + " ".join(counted.keys()).lower() + " " + " ".join(str(v) for v in counted.values()).lower()
    if "supercharger" in joined or "nacs" in joined or "tesla" in joined:
        plugs.append("NACS")
    if "type2_combo" in joined:
        plugs.append("CCS2")
    if "type1_combo" in joined or ("ccs" in joined and "CCS2" not in plugs):
        plugs.append("CCS1")
    if "chademo" in joined:
        plugs.append("CHAdeMO")
    if "type1" in joined or "j1772" in joined:
        plugs.append("J1772")
    return plugs or ["CCS1"]


# Curated real-world highway service plazas, gas stations, and DC fast chargers
# across Metro Detroit, Great Lakes (I-75 / I-94), and Denver / Colorado I-70.
CURATED_STATIONS: list[StationRecord] = [
    # --- Colorado Front Range & I-70 Mountain Corridor ---
    StationRecord(
        id="st_co_denver_ea",
        name="Electrify America · Denver Union",
        brand="Electrify America",
        station_type="ev_dc_fast",
        lat=39.7529,
        lon=-105.0012,
        power_kw=350.0,
        plugs=["CCS1", "CHAdeMO"],
    ),
    StationRecord(
        id="st_co_golden_conoco",
        name="Conoco & Travel Center · Golden I-70",
        brand="Conoco",
        station_type="combo",
        lat=39.7262,
        lon=-105.1995,
        power_kw=150.0,
        plugs=["Gasoline", "CCS1"],
    ),
    StationRecord(
        id="st_co_idaho_springs_sc",
        name="Tesla Supercharger & Kum & Go · Idaho Springs",
        brand="Tesla / Kum & Go",
        station_type="combo",
        lat=39.7420,
        lon=-105.5125,
        power_kw=250.0,
        plugs=["NACS", "CCS1", "Gasoline"],
    ),
    StationRecord(
        id="st_co_georgetown_fuel",
        name="Conoco Mountain Fuel · Georgetown Exit 228",
        brand="Conoco",
        station_type="fuel",
        lat=39.7145,
        lon=-105.6968,
        power_kw=0.0,
        plugs=["Gasoline", "Diesel"],
    ),
    StationRecord(
        id="st_co_silverthorne_sc",
        name="Silverthorne Outlets Supercharger & Conoco",
        brand="Tesla / Conoco",
        station_type="combo",
        lat=39.6311,
        lon=-106.0734,
        power_kw=250.0,
        plugs=["NACS", "CCS1", "Gasoline"],
    ),
    StationRecord(
        id="st_co_frisco_ea",
        name="Electrify America · Frisco Basecamp",
        brand="Electrify America",
        station_type="ev_dc_fast",
        lat=39.5882,
        lon=-106.0968,
        power_kw=350.0,
        plugs=["CCS1", "NACS"],
    ),
    StationRecord(
        id="st_co_frisco_maverik",
        name="Maverik Adventure's First Stop · Frisco",
        brand="Maverik",
        station_type="fuel",
        lat=39.5898,
        lon=-106.0985,
        power_kw=0.0,
        plugs=["Gasoline", "Diesel"],
    ),
    StationRecord(
        id="st_co_vail_west",
        name="West Vail Shell & Fast Charge · Exit 173",
        brand="Shell / ChargePoint",
        station_type="combo",
        lat=39.6285,
        lon=-106.4120,
        power_kw=150.0,
        plugs=["Gasoline", "CCS1"],
    ),
    StationRecord(
        id="st_co_boulder_sc",
        name="Tesla Supercharger · Boulder Twenty Ninth St",
        brand="Tesla",
        station_type="ev_dc_fast",
        lat=40.0176,
        lon=-105.2555,
        power_kw=250.0,
        plugs=["NACS", "CCS1"],
    ),
    StationRecord(
        id="st_co_dtc_fuel",
        name="Shell · Denver Tech Center I-25",
        brand="Shell",
        station_type="fuel",
        lat=39.6105,
        lon=-104.8895,
        power_kw=0.0,
        plugs=["Gasoline", "Diesel"],
    ),
    # --- Great Lakes Corridor (I-75 North & I-94 West) ---
    StationRecord(
        id="st_mi_birchrun_sc",
        name="Birch Run Supercharger & Meijer Fuel · I-75",
        brand="Tesla / Meijer",
        station_type="combo",
        lat=43.2498,
        lon=-83.7765,
        power_kw=250.0,
        plugs=["NACS", "CCS1", "Gasoline"],
    ),
    StationRecord(
        id="st_mi_baycity_ea",
        name="Electrify America & Shell · Bay City I-75",
        brand="Electrify America / Shell",
        station_type="combo",
        lat=43.6210,
        lon=-83.9380,
        power_kw=150.0,
        plugs=["CCS1", "Gasoline"],
    ),
    StationRecord(
        id="st_mi_clare_combo",
        name="Clare Supercharger & Marathon Plaza · US-127",
        brand="Tesla / Marathon",
        station_type="combo",
        lat=43.8205,
        lon=-84.7695,
        power_kw=250.0,
        plugs=["NACS", "CCS1", "Gasoline"],
    ),
    StationRecord(
        id="st_mi_grayling_combo",
        name="Grayling I-75 Travel Center & Fast Charge",
        brand="Shell / ChargePoint",
        station_type="combo",
        lat=44.6618,
        lon=-84.7145,
        power_kw=150.0,
        plugs=["Gasoline", "CCS1"],
    ),
    StationRecord(
        id="st_mi_annarbor_combo",
        name="Ann Arbor Meijer · Electrify America & Fuel",
        brand="Electrify America / Meijer",
        station_type="combo",
        lat=42.2315,
        lon=-83.7392,
        power_kw=350.0,
        plugs=["CCS1", "Gasoline"],
    ),
    StationRecord(
        id="st_mi_jackson_fuel",
        name="Pilot Travel Center · Jackson I-94",
        brand="Pilot",
        station_type="fuel",
        lat=42.2852,
        lon=-84.4021,
        power_kw=0.0,
        plugs=["Gasoline", "Diesel"],
    ),
    StationRecord(
        id="st_mi_kalamazoo_combo",
        name="Kalamazoo I-94 Supercharger & Pilot Travel Center",
        brand="Tesla / Pilot",
        station_type="combo",
        lat=42.2448,
        lon=-85.5882,
        power_kw=250.0,
        plugs=["NACS", "CCS1", "Gasoline", "Diesel"],
    ),
    StationRecord(
        id="st_mi_bentonharbor_combo",
        name="Benton Harbor Love's & Tesla Supercharger · I-94",
        brand="Love's / Tesla",
        station_type="combo",
        lat=42.0842,
        lon=-86.4328,
        power_kw=250.0,
        plugs=["NACS", "Gasoline", "Diesel"],
    ),
    StationRecord(
        id="st_in_michigancity_ea",
        name="Electrify America & Travel Plaza · Michigan City I-94",
        brand="Electrify America",
        station_type="combo",
        lat=41.6820,
        lon=-86.8935,
        power_kw=350.0,
        plugs=["CCS1", "Gasoline"],
    ),
    # --- Metro Detroit ---
    StationRecord(
        id="st_det_troy_sc",
        name="Somerset Collection Supercharger · Troy",
        brand="Tesla",
        station_type="ev_dc_fast",
        lat=42.5618,
        lon=-83.1852,
        power_kw=250.0,
        plugs=["NACS", "CCS1"],
    ),
    StationRecord(
        id="st_det_royaloak_fuel",
        name="Mobil Service Station · Woodward Ave Royal Oak",
        brand="Mobil",
        station_type="fuel",
        lat=42.4978,
        lon=-83.1640,
        power_kw=0.0,
        plugs=["Gasoline", "Diesel"],
    ),
    StationRecord(
        id="st_det_auburnhills_ea",
        name="Great Lakes Crossing Electrify America & Meijer Fuel",
        brand="Electrify America / Meijer",
        station_type="combo",
        lat=42.6995,
        lon=-83.3025,
        power_kw=350.0,
        plugs=["CCS1", "Gasoline"],
    ),
    StationRecord(
        id="st_det_novi_combo",
        name="Novi Twelve Oaks Supercharger & Costco Fuel",
        brand="Tesla / Costco",
        station_type="combo",
        lat=42.4910,
        lon=-83.4718,
        power_kw=250.0,
        plugs=["NACS", "Gasoline"],
    ),
    StationRecord(
        id="st_det_downtown_fuel",
        name="Shell Service Center · Downtown Detroit I-75",
        brand="Shell",
        station_type="fuel",
        lat=42.3395,
        lon=-83.0535,
        power_kw=0.0,
        plugs=["Gasoline", "Diesel"],
    ),
    # --- U.S. Cross-Country Interstate Corridor Plazas (I-80 / I-70 / I-15 / I-40) ---
    StationRecord(
        id="st_us_davenport_i80",
        name="Iowa 80 Truckstop & Supercharger · Walcott I-80",
        brand="Iowa 80 / Tesla",
        station_type="combo",
        lat=41.6176,
        lon=-90.7810,
        power_kw=250.0,
        plugs=["NACS", "CCS1", "Gasoline", "Diesel"],
    ),
    StationRecord(
        id="st_us_desmoines_i80",
        name="Altoona Travel Plaza & Electrify America · I-80",
        brand="Pilot / Electrify America",
        station_type="combo",
        lat=41.6531,
        lon=-93.4650,
        power_kw=350.0,
        plugs=["CCS1", "NACS", "Gasoline", "Diesel"],
    ),
    StationRecord(
        id="st_us_omaha_i80",
        name="Omaha Council Bluffs Supercharger & Love's · I-80",
        brand="Tesla / Love's",
        station_type="combo",
        lat=41.2215,
        lon=-95.8470,
        power_kw=250.0,
        plugs=["NACS", "CCS1", "Gasoline", "Diesel"],
    ),
    StationRecord(
        id="st_us_kearney_i80",
        name="Kearney I-80 Travel Center & Supercharger",
        brand="Tesla / Pilot",
        station_type="combo",
        lat=40.6730,
        lon=-99.0815,
        power_kw=250.0,
        plugs=["NACS", "CCS1", "Gasoline"],
    ),
    StationRecord(
        id="st_us_ogallala_i80",
        name="Ogallala Sapp Bros & Electrify America · I-80",
        brand="Sapp Bros / EA",
        station_type="combo",
        lat=41.1160,
        lon=-101.7195,
        power_kw=350.0,
        plugs=["CCS1", "NACS", "Gasoline"],
    ),
    StationRecord(
        id="st_us_cheyenne_i80",
        name="Cheyenne I-80 Supercharger & Flying J",
        brand="Tesla / Flying J",
        station_type="combo",
        lat=41.1180,
        lon=-104.8350,
        power_kw=250.0,
        plugs=["NACS", "CCS1", "Gasoline", "Diesel"],
    ),
    StationRecord(
        id="st_us_rawlin_i80",
        name="Rawlins WY Love's & Supercharger · I-80",
        brand="Love's / Tesla",
        station_type="combo",
        lat=41.7872,
        lon=-107.2390,
        power_kw=250.0,
        plugs=["NACS", "Gasoline", "Diesel"],
    ),
    StationRecord(
        id="st_us_rocksprings_i80",
        name="Rock Springs WY Pilot & EA · I-80",
        brand="Pilot / Electrify America",
        station_type="combo",
        lat=41.5920,
        lon=-109.2360,
        power_kw=350.0,
        plugs=["CCS1", "NACS", "Gasoline"],
    ),
    StationRecord(
        id="st_us_grandjunction_i70",
        name="Grand Junction CO Maverik & Supercharger · I-70",
        brand="Maverik / Tesla",
        station_type="combo",
        lat=39.0920,
        lon=-108.5506,
        power_kw=250.0,
        plugs=["NACS", "CCS1", "Gasoline"],
    ),
    StationRecord(
        id="st_us_greenriver_i70",
        name="Green River UT Love's & Electrify America · I-70",
        brand="Love's / EA",
        station_type="combo",
        lat=38.9950,
        lon=-110.1618,
        power_kw=350.0,
        plugs=["CCS1", "NACS", "Gasoline"],
    ),
    StationRecord(
        id="st_us_richfield_i70",
        name="Richfield UT Flying J & Supercharger · I-70",
        brand="Flying J / Tesla",
        station_type="combo",
        lat=38.7650,
        lon=-112.0840,
        power_kw=250.0,
        plugs=["NACS", "CCS1", "Gasoline"],
    ),
    StationRecord(
        id="st_us_stgeorge_i15",
        name="St. George UT Maverik & Supercharger · I-15",
        brand="Maverik / Tesla",
        station_type="combo",
        lat=37.1041,
        lon=-113.5680,
        power_kw=250.0,
        plugs=["NACS", "CCS1", "Gasoline"],
    ),
    StationRecord(
        id="st_us_lasvegas_i15",
        name="Las Vegas Jean / South I-15 Supercharger & Terrible's",
        brand="Tesla / Chevron",
        station_type="combo",
        lat=36.0460,
        lon=-115.1720,
        power_kw=250.0,
        plugs=["NACS", "CCS1", "Gasoline"],
    ),
    StationRecord(
        id="st_us_barstow_i15",
        name="Barstow CA Outlets Supercharger & Pilot · I-15",
        brand="Tesla / Pilot",
        station_type="combo",
        lat=34.8560,
        lon=-117.0810,
        power_kw=250.0,
        plugs=["NACS", "CCS1", "Gasoline", "Diesel"],
    ),
    StationRecord(
        id="st_us_toledo_i80",
        name="Toledo / Perrysburg Ohio Turnpike Plaza & Supercharger · I-80",
        brand="Tesla / Sunoco",
        station_type="combo",
        lat=41.5520,
        lon=-83.6270,
        power_kw=250.0,
        plugs=["NACS", "CCS1", "Gasoline"],
    ),
    StationRecord(
        id="st_us_clearfield_i80",
        name="Clearfield PA Sapp Bros & Supercharger · I-80",
        brand="Sapp Bros / Tesla",
        station_type="combo",
        lat=41.0375,
        lon=-78.4040,
        power_kw=250.0,
        plugs=["NACS", "CCS1", "Gasoline"],
    ),
    StationRecord(
        id="st_us_wendover_i80",
        name="Wendover UT/NV Pilot & Supercharger · I-80",
        brand="Pilot / Tesla",
        station_type="combo",
        lat=40.7372,
        lon=-114.0390,
        power_kw=250.0,
        plugs=["NACS", "CCS1", "Gasoline"],
    ),
    StationRecord(
        id="st_us_reno_i80",
        name="Sparks / Reno NV Love's & Supercharger · I-80",
        brand="Love's / Tesla",
        station_type="combo",
        lat=39.5349,
        lon=-119.7200,
        power_kw=250.0,
        plugs=["NACS", "CCS1", "Gasoline"],
    ),
]


def _matches_kind(st: StationRecord, kind: StationKind) -> bool:
    if kind == "any":
        return True
    if kind == "fuel":
        return st.station_type in ("fuel", "combo")
    if kind == "ev_dc_fast":
        return st.station_type in ("ev_dc_fast", "combo") and st.power_kw >= 50.0
    if kind == "ev_l2":
        return st.station_type in ("ev_l2", "ev_dc_fast", "combo")
    if kind == "both":
        return st.station_type == "combo"
    return False


# Elements asked for in the first, wide Overpass query, and the ring that is fetched without a limit when that
# query comes back full (see StationFinder._query_overpass)
_OVERPASS_WIDE_LIMIT = 250
_OVERPASS_NEAR_RADIUS_M = 3000
# Widest search the station lookup sends to Overpass. Callers ask for up to 35 km (the corridor planner's
# last resort); a larger radius is searched at this size.
_MAX_SEARCH_RADIUS_KM = 40.0
# Lookups share one cached answer per 0.01-degree cell. The query is centred on the cell and widened by this
# much, so the answer covers the asked radius around every point of the cell (its corners are ~0.75 km out).
_CELL_MARGIN_M = 800
# After no Overpass server answered, wait this long before asking again
_OUTAGE_COOLDOWN_S = 60.0


class StationFinder:
    """Discovers real-world gas stations & EV fast chargers via OSM Overpass + curated fallback."""

    def __init__(
        self,
        cache_dir: Path | str = "cache",
        use_overpass: bool = True,
        timeout_s: float = 8.0,
    ) -> None:
        self.cache_dir = Path(cache_dir) / "stations"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.use_overpass = use_overpass
        self.timeout_s = timeout_s
        self._mem_cache: dict[str, list[StationRecord]] = {}
        self._outage_until = 0.0
        self._photon_down_until = 0.0

    def _query_overpass(self, lat: float, lon: float, radius_m: int, kind: StationKind) -> list[StationRecord]:
        """Stations of `kind` within `radius_m` of any point in the 0.01-degree cell that holds `(lat, lon)`.

        The records' `detour_km` is measured from the cell centre; callers measure from their own point.
        """
        # "ov3": the list is fetched around the cell centre. "ov2" lists were fetched around whichever point
        # asked first and then served to every other point of the cell; older "ov_" lists were cut to 30.
        cache_key = f"ov3_{lat:.2f}_{lon:.2f}_{kind}_{radius_m}"
        if cache_key in self._mem_cache:
            return self._mem_cache[cache_key]

        cache_file = self.cache_dir / f"{cache_key}.json"
        raw = read_json_cache(cache_file)
        if isinstance(raw, list):
            try:
                recs = [StationRecord(**item) for item in raw]
                self._mem_cache[cache_key] = recs
                return recs
            except Exception:
                pass

        if not self.use_overpass or time.monotonic() < self._outage_until:
            return []
        lat, lon = round(lat, 2), round(lon, 2)
        radius_m = int(radius_m) + _CELL_MARGIN_M

        # Overpass returns elements in ID order, not by distance, so a result cut off at a limit can leave out
        # the station next door. Ask wide with a limit first (enough outside cities); when that comes back
        # full, fetch the ring around the point without a limit so the nearest stations are always present.
        complete = True
        elements = self._fetch_overpass(lat, lon, radius_m, kind, limit=_OVERPASS_WIDE_LIMIT)
        if elements is None:
            elements, complete = [], False
        elif len(elements) >= _OVERPASS_WIDE_LIMIT:
            near_radius_m = min(radius_m, _OVERPASS_NEAR_RADIUS_M + _CELL_MARGIN_M)
            near = self._fetch_overpass(lat, lon, near_radius_m, kind, limit=None)
            near_has_match = near is not None and any(
                _matches_kind(rec, kind) for rec in self._records_from_elements(near, lat, lon)
            )
            if near_has_match or kind == "both":  # Overpass has no combined plazas, so 'both' never matches here
                seen = {(el.get("type"), el.get("id")) for el in near or []}
                elements = list(near or []) + [el for el in elements if (el.get("type"), el.get("id")) not in seen]
                complete = near is not None
            else:
                # Nothing of this kind close by: the nearest one is somewhere in the wide ring, so fetch all of it
                everything = self._fetch_overpass(lat, lon, radius_m, kind, limit=None)
                if everything is not None:
                    elements = everything
                else:
                    complete = False

        records = self._records_from_elements(elements, lat, lon)
        # A list that may be missing the nearest station is used for this run but never written to disk
        if records and complete:
            try:
                write_json_cache(cache_file, [r.model_dump() for r in records], indent=2)
            except Exception:
                pass
        if not complete and not records:
            # No server answered. Do not remember "no stations here" for the life of this finder: hold off
            # for a moment (each failed lookup costs a timeout per mirror), then ask again.
            self._outage_until = time.monotonic() + _OUTAGE_COOLDOWN_S
            return records
        self._mem_cache[cache_key] = records
        return records

    def _fetch_overpass(self, lat: float, lon: float, radius_m: int, kind: StationKind, limit: int | None) -> list[dict] | None:
        """Raw Overpass elements of `kind` within `radius_m`, at most `limit` of them; None when no server answered."""
        filters: list[str] = []
        if kind in ("fuel", "any", "both"):
            filters.append(f'node["amenity"="fuel"](around:{radius_m},{lat:.5f},{lon:.5f});')
            filters.append(f'way["amenity"="fuel"](around:{radius_m},{lat:.5f},{lon:.5f});')
        if kind in ("ev_dc_fast", "ev_l2", "any", "both"):
            filters.append(f'node["amenity"="charging_station"](around:{radius_m},{lat:.5f},{lon:.5f});')
            filters.append(f'way["amenity"="charging_station"](around:{radius_m},{lat:.5f},{lon:.5f});')
        if not filters:
            return []
        out_stmt = f"out center {int(limit)};" if limit else "out center;"
        ql = f"[out:json][timeout:8];({''.join(filters)});{out_stmt}"
        from drivecycle_gen.progress import SimulationCancelled, check_active_cancelled

        for url in OVERPASS_URLS:
            check_active_cancelled()
            try:
                resp = requests.post(url, data={"data": ql}, headers=CLIENT_HEADERS, timeout=(4.0, self.timeout_s))
                resp.raise_for_status()
                payload = resp.json()
                if payload.get("remark"):  # ran out of time or memory: the list is cut short
                    continue
                return list(payload.get("elements", []))
            except SimulationCancelled:
                raise
            except Exception:
                continue
        return None

    @staticmethod
    def _records_from_elements(elements: list[dict], lat: float, lon: float) -> list[StationRecord]:
        """Turn Overpass elements into station records, with `detour_km` measured from `(lat, lon)`."""
        records: list[StationRecord] = []
        for el in elements:
            tags = el.get("tags") or {}
            el_lat = el.get("lat") or (el.get("center") or {}).get("lat")
            el_lon = el.get("lon") or (el.get("center") or {}).get("lon")
            if el_lat is None or el_lon is None:
                continue
            amenity = tags.get("amenity", "")
            is_fuel = amenity == "fuel"
            power_kw = 0.0 if is_fuel else _parse_power_kw(tags)
            st_type: Literal["fuel", "ev_dc_fast", "ev_l2", "combo"]
            if is_fuel:
                st_type = "fuel"
            elif power_kw >= 50.0:
                st_type = "ev_dc_fast"
            else:
                st_type = "ev_l2"

            brand = tags.get("brand") or tags.get("operator") or tags.get("network") or ""
            name = tags.get("name") or (f"{brand} {'Fuel' if is_fuel else 'Charging'}" if brand else ("Gas Station" if is_fuel else "EV Charger"))
            records.append(
                StationRecord(
                    id=f"osm_{el.get('type', 'n')[0]}{el.get('id', 0)}",
                    name=name,
                    brand=brand,
                    station_type=st_type,
                    lat=round(float(el_lat), 6),
                    lon=round(float(el_lon), 6),
                    power_kw=power_kw,
                    plugs=_parse_plugs(tags, is_fuel=is_fuel),
                    source="overpass",
                    detour_km=round(_haversine_km(lat, lon, float(el_lat), float(el_lon)), 2),
                )
            )

        return records

    def _query_photon(self, lat: float, lon: float, radius_km: float, kind: StationKind) -> list[StationRecord]:
        """Stations from the Photon place search, for when no Overpass server answers."""
        from drivecycle_gen.corridor import ask_photon_near

        key = f"ph_{lat:.3f}_{lon:.3f}_{kind}_{radius_km:g}"
        if key not in self._mem_cache and time.monotonic() >= self._photon_down_until:
            try:
                self._mem_cache[key] = ask_photon_near(lat, lon, kind, radius_km)
            except (requests.RequestException, ValueError, KeyError, TypeError):
                self._photon_down_until = time.monotonic() + _OUTAGE_COOLDOWN_S
        return self._mem_cache.get(key, [])

    def find_nearest(
        self,
        lat: float,
        lon: float,
        kind: StationKind = "any",
        max_radius_km: float = 12.0,
        usable: Callable[[StationRecord], bool] = lambda st: True,
    ) -> StationRecord | None:
        """Find the nearest real refueling or EV fast-charging station around `(lat, lon)`.

        `usable` says whether the car can charge at a station. It only counts where the search is for a charger:
        a search for fuel, or for any station at all, does not ask it.
        """
        if kind in ("fuel", "any"):
            usable = lambda st: True  # noqa: E731
        radius_m = int(min(max(max_radius_km, 1.0), _MAX_SEARCH_RADIUS_KM) * 1000.0)
        candidates: list[StationRecord] = []

        # In North America and Europe the lists in the package are used, and no service is asked
        kinds = [k for k in (("fuel", "ev_dc_fast") if kind == "any" else (kind,)) if self.use_overpass and bool(covers(k, lat, lon))]
        if kinds and (kind != "any" or len(kinds) == 2):
            for k in kinds:
                for rec in stations_near(k, lat, lon, max_radius_km):  # type: ignore[arg-type]
                    d_km = _haversine_km(lat, lon, rec.lat, rec.lon)
                    if usable(rec):
                        candidates.append(rec.model_copy(update={"detour_km": round(d_km, 2)}))
            return min(candidates, key=lambda r: r.detour_km - (min(1.5, r.power_kw / 250.0) if kind == "ev_dc_fast" else 0.0), default=None)

        # 1. Try live/cached Overpass OSM stations first
        ov = self._query_overpass(lat, lon, radius_m=radius_m, kind=kind)
        for rec in ov:
            d_km = _haversine_km(lat, lon, rec.lat, rec.lon)
            if d_km <= max_radius_km and _matches_kind(rec, kind) and usable(rec):
                candidates.append(rec.model_copy(update={"detour_km": round(d_km, 2)}))
        if not ov and self.use_overpass and time.monotonic() < self._outage_until and kind in ("fuel", "ev_dc_fast"):
            found = self._query_photon(lat, lon, max_radius_km, kind)
            candidates += [r for r in found if r.detour_km <= max_radius_km and _matches_kind(r, kind) and usable(r)]

        # 2. Always include curated corridor stations within radius (ensures DC fast + combo quality & offline resilience)
        for rec in CURATED_STATIONS:
            d_km = _haversine_km(lat, lon, rec.lat, rec.lon)
            if d_km <= max_radius_km and _matches_kind(rec, kind) and usable(rec):
                candidates.append(rec.model_copy(update={"detour_km": round(d_km, 2)}))

        if not candidates and kind == "both":
            # Prefer a combo plaza slightly further along the corridor before relaxing to single-mode stations
            for rec in CURATED_STATIONS:
                d_km = _haversine_km(lat, lon, rec.lat, rec.lon)
                if d_km <= max(max_radius_km * 2.2, 32.0) and rec.station_type == "combo" and usable(rec):
                    candidates.append(rec.model_copy(update={"detour_km": round(d_km, 2)}))
            if not candidates:
                return self.find_nearest(lat, lon, kind="ev_dc_fast", max_radius_km=max_radius_km, usable=usable) or self.find_nearest(
                    lat, lon, kind="fuel", max_radius_km=max_radius_km
                )

        if not candidates:
            return None

        # Prefer closest station, with a small tie-breaker bonus for high-power DC fast / combo plazas
        def _score(st: StationRecord) -> float:
            power_bonus = min(1.5, st.power_kw / 250.0) if kind in ("ev_dc_fast", "both") else 0.0
            combo_bonus = 0.8 if (kind == "both" and st.station_type == "combo") else 0.0
            return st.detour_km - power_bonus - combo_bonus

        candidates.sort(key=_score)
        return candidates[0]

    def snap_waypoint(
        self,
        pt: GeoPoint,
        kind: StationKind = "any",
        max_radius_km: float = 12.0,
        usable: Callable[[StationRecord], bool] = lambda st: True,
    ) -> tuple[GeoPoint, StationRecord | None]:
        """Snap an anchor/waypoint GeoPoint to the nearest real refueling station, or charging station the car can use."""
        st = self.find_nearest(pt.lat, pt.lon, kind=kind, max_radius_km=max_radius_km, usable=usable)
        if st is None:
            return pt, None
        return st.to_geopoint(), st

    def plan_corridor_stops(
        self,
        route: Route,
        stop_interval_km: float = 180.0,
        kind: StationKind = "ev_dc_fast",
        max_detour_km: float = 15.0,
        corridor: Any = None,
        usable: Callable[[StationRecord], bool] = lambda st: True,
    ) -> list[StationRecord]:
        """Evenly spaced charging/refueling stops along `route`.

        With `corridor` (a `CorridorStations`), the stations right beside the route are looked up first.

        Real stations where one is known near the target point, otherwise a generic highway stop on the route
        itself: leaving the stop out would send the vehicle past it without charging or refueling.
        """
        total_km = route.total_distance_m / 1000.0
        if stop_interval_km <= 0.0 or total_km < stop_interval_km * 1.15:
            return []

        n_stops = max(1, int(math.floor(total_km / stop_interval_km)))
        target_kms = [total_km * (i / (n_stops + 1)) for i in range(1, n_stops + 1)]

        # Build cumulative distance polyline from route segments
        cum_km: list[float] = [0.0]
        pts: list[tuple[float, float]] = [(route.segments[0].start_lat, route.segments[0].start_lon)]
        acc = 0.0
        for seg in route.segments:
            acc += seg.length_m / 1000.0
            cum_km.append(acc)
            pts.append((seg.end_lat, seg.end_lon))

        tr_lat, tr_lon = (np.array(v, dtype=float) for v in zip(*pts))
        tr_cum = np.array(cum_km, dtype=float) * 1000.0
        stops: list[StationRecord] = []
        seen_ids: set[str] = set()
        for tk in target_kms:
            # Find segment endpoint closest to target km
            best_idx = min(range(len(cum_km)), key=lambda i: abs(cum_km[i] - tk))
            lat_t, lon_t = pts[best_idx]
            st = None
            if corridor is not None and kind in ("ev_dc_fast", "fuel"):
                found, _ = corridor.along(tr_lat, tr_lon, tr_cum, kind, (tk - 15.0) * 1000.0, (tk + 15.0) * 1000.0)
                near = [c for c in found if usable(c.record) and c.record.id not in seen_ids]
                best = min(near, key=lambda c: 3.0 * c.offset_km + 0.2 * abs(c.pos_m / 1000.0 - tk), default=None)
                st = best.record if best is not None else None
            st = st or self.find_nearest(lat_t, lon_t, kind=kind, max_radius_km=max_detour_km, usable=usable)
            if st is None and max_detour_km < 35.0:
                st = self.find_nearest(lat_t, lon_t, kind=kind, max_radius_km=35.0, usable=usable)
            if st is None or st.id in seen_ids:
                if not 0 < best_idx < len(pts) - 1:
                    continue  # no route node between the ends to stop at
                label = {"ev_dc_fast": "DC Fast", "fuel": "Fuel"}.get(kind, "Service")
                n = len(stops) + 1
                st = StationRecord(
                    id=f"corridor_interval_{n}",
                    name=f"Highway {label} Stop {n}",
                    lat=lat_t,
                    lon=lon_t,
                    station_type=("fuel" if kind == "fuel" else "ev_dc_fast"),
                    power_kw=(0.0 if kind == "fuel" else 150.0),
                    source="generic",
                )
            seen_ids.add(st.id)
            stops.append(st)
        return stops
