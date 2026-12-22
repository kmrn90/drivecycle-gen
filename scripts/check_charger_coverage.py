"""Compare the bundled European charger lists with national registers (results in `src/drivecycle_gen/data/README.md`).

    python scripts/check_charger_coverage.py --germany de.csv --france fr.csv --switzerland ch.json

Any one of the three will do. They are the files `scripts/build_station_lists.py registers` is built from, so the lists
as a whole have to have nearly all of their places: that only shows that nothing is lost on the way. What tells how
complete the lists are is how much of OpenStreetMap a register has, and the other way round.

A register's chargers within 100 m of each other are one place. A place counts as listed when the list has a site
within 200 m, as many registers give the position of the street address and not of the charger.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_station_lists import READ_REGISTER, _ground_xyz, _merge_sites  # noqa: E402
from drivecycle_gen.station_lists import REGISTERS, _in_both, in_countries, station_list  # noqa: E402

SAME_PLACE_M, LISTED_M, NEARBY_M = 100.0, 200.0, 2000.0


def _share(found: np.ndarray, places: np.ndarray, within_m: float) -> float:
    dist, _ = cKDTree(found).query(places)
    return float((dist <= within_m).mean())


def compare(points: list[dict], kind: str, area: str) -> dict:
    """How much of the register's places OpenStreetMap has, how much the bundled lists have, and how much of
    OpenStreetMap the register has."""
    inside = in_countries([area], np.array([p["lat"] for p in points]), np.array([p["lon"] for p in points]))
    places = _merge_sites([{**p, "brand": ""} for p, ok in zip(points, inside) if ok], SAME_PLACE_M)
    theirs, kw = _ground_xyz([p["lat"] for p in places], [p["lon"] for p in places]), np.array([p["power_kw"] for p in places])
    osm = station_list(kind, "europe")  # type: ignore[arg-type]
    ours = _ground_xyz(osm.lat, osm.lon)
    bundled = np.concatenate([ours[~_in_both(kind)[0]]] + [_ground_xyz(r.lat, r.lon) for r in (station_list(kind, a) for a in REGISTERS)])  # type: ignore[arg-type]
    here = in_countries([area], osm.lat, osm.lon)
    out: dict = {"places in the register": len(places)}
    for label, sites in (("OpenStreetMap", ours), ("both", bundled)):
        out[f"{label}: listed"] = _share(sites, theirs, LISTED_M)
        if kind == "ev_dc_fast":
            out[f"{label}: listed from 150 kW"] = _share(sites, theirs[kw >= 150.0], LISTED_M)
        out[f"{label}: one within 2 km"] = _share(sites, theirs, NEARBY_M)
    in_register = _share(theirs, ours[here], LISTED_M)
    out |= {"sites in OpenStreetMap": int(here.sum()), "of them in the register": in_register}
    # If being in one had nothing to do with being in the other, this is what the two together would have
    out["estimate for both together"] = 1.0 - (1.0 - in_register) * (1.0 - out["OpenStreetMap: listed"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the bundled European charger lists with national registers.")
    for area in REGISTERS:
        parser.add_argument(f"--{area}", type=Path, help=f"the register file of {area.title()}")
    args = parser.parse_args()
    chosen = {area: getattr(args, area) for area in REGISTERS if getattr(args, area)}
    if not chosen:
        parser.error("give at least one register file")
    for area, path in chosen.items():
        fast, slow, as_of = READ_REGISTER[area](path)
        for label, kind, points in (("fast (CCS2)", "ev_dc_fast", fast), ("Level 2 (Type 2)", "ev_l2", slow)):
            result = compare(points, kind, area)
            print(f"{area.title()}, {as_of}, {label}: " + ", ".join(f"{k} {v:.1%}" if isinstance(v, float) else f"{k} {v}" for k, v in result.items()))


if __name__ == "__main__":
    main()
