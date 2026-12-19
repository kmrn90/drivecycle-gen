"""Download the bundled station lists again (see `src/drivecycle_gen/data/README.md`).

    python scripts/build_station_lists.py             # everything
    python scripts/build_station_lists.py chargers    # or only these: chargers, fuel

One request for fuel, two for chargers. The charger database refuses when its daily limit for keyless use is reached; a free key from
https://developer.nlr.gov/signup/ in the environment variable DRIVECYCLE_NLR_API_KEY lifts that.
After a refresh, rebuild the demo data too: the stations decide where trips stop.
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import re
import sys
from datetime import date
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drivecycle_gen.station_lists import DATA_DIR, LIST_FILES, StationList, write_list  # noqa: E402
from drivecycle_gen.stations import CLIENT_HEADERS  # noqa: E402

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


def download_fuel() -> tuple[list[dict], str]:
    resp = requests.post(QLEVER_URL, data={"query": FUEL_QUERY}, headers={**CLIENT_HEADERS, "Accept": "text/csv"}, timeout=(10.0, 300.0))
    if resp.status_code == 429:
        raise SystemExit("The OpenStreetMap query service is busy (its hourly allowance is used up). Try again in an hour.")
    resp.raise_for_status()
    about = requests.get(QLEVER_URL, params={"cmd": "stats"}, headers=CLIENT_HEADERS, timeout=60.0).json()["name-index"]
    found = re.search(r"updates until (\d{4}-\d\d-\d\d)", about)
    return fuel_rows(resp.content.decode("utf-8")), found.group(1) if found else date.today().isoformat()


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the bundled station lists again.")
    parser.add_argument("which", nargs="?", choices=["fuel", "chargers"], help="only these (default: all)")
    which = parser.parse_args().which
    jobs = (("fuel", "fuel", download_fuel), ("chargers", "ev_dc_fast", download_chargers), ("chargers", "ev_l2", lambda: download_chargers(False)))
    for name, kind, download in jobs:
        if which not in (None, name):
            continue
        rows, as_of = download()
        path = DATA_DIR / LIST_FILES[kind]
        before = len(StationList(path)) if path.exists() else 0
        if len(rows) < max(1000, 0.8 * before):
            raise SystemExit(f"{path.name}: only {len(rows)} stations came back, against {before} now. Nothing was changed.")
        write_list(path, rows, as_of)
        print(f"{path.name}: {len(rows)} stations as of {as_of} (before: {before}), {path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
