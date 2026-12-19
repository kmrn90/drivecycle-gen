"""The fuel stations and fast chargers that come with the package, for North America.

Three lists under `data/`, so that planning a trip there needs no request to a station service:

* `fuel_stations.npz`: fuel stations in the US, Canada and Mexico, from OpenStreetMap.
* `fast_chargers.npz`: public fast chargers in the US and Canada, from the Alternative Fuel Stations
  database of the US Department of Energy.
* `level2_chargers.npz`: public Level 2 chargers there, from the same database, with a mark for hotels.

`scripts/build_station_lists.py` downloads them again. `data/README.md` has the sources and licences.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.spatial import cKDTree

from drivecycle_gen.models import StationRecord

ListKind = Literal["fuel", "ev_dc_fast", "ev_l2"]

DATA_DIR = Path(__file__).resolve().parent / "data"
LIST_FILES: dict[str, str] = {"fuel": "fuel_stations.npz", "ev_dc_fast": "fast_chargers.npz", "ev_l2": "level2_chargers.npz"}
PLUG_BITS = {"CCS1": 1, "NACS": 2, "CHAdeMO": 4, "J1772": 8}
_DEG = 1e4  # positions are stored in steps of 0.0001 degrees, about 11 m
_EARTH_KM = 6371.0
# Latitude of the Mexican border by longitude. South of it the US and Canadian database has nothing to say.
# Every charger in the lists lies north of this line (a test holds it to that), and the Mexican border towns south of it.
_BORDER = [
    (-117.20, 32.53), (-114.84, 32.70), (-114.82, 32.48), (-111.07, 31.33), (-108.21, 31.33), (-108.20, 31.78),
    (-106.53, 31.78), (-106.52, 31.75), (-106.45, 31.74), (-106.37, 31.72), (-106.29, 31.59), (-106.20, 31.45), (-105.95, 31.35),
    (-105.60, 31.07), (-105.00, 30.67), (-104.70, 30.20), (-104.40, 29.55), (-103.75, 29.24), (-103.10, 28.97),
    (-102.87, 29.20), (-102.40, 29.76), (-101.40, 29.76), (-100.95, 29.36), (-100.50, 28.66), (-100.30, 28.25),
    (-99.51, 27.49), (-99.45, 27.00), (-99.10, 26.42), (-98.80, 26.33), (-98.30, 26.07), (-97.90, 26.04),
    (-97.50, 25.86), (-97.14, 25.95),
]
_BORDER_LON, _BORDER_LAT = [p[0] for p in _BORDER], [p[1] for p in _BORDER]


def covers(kind: str, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Which points lie where the bundled list is complete."""
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    if kind == "fuel":
        return (lat > 14.6) & (lat < 84.0) & (lon > -179.9) & (lon < -52.1)
    if kind not in ("ev_dc_fast", "ev_l2"):
        return np.zeros(lat.shape, dtype=bool)
    mainland = (lon > -170.0) & (lon < -52.0) & (lat > 24.4) & (lat < 72.0)
    mexico = (lon < -97.14) & (lat < np.interp(lon, _BORDER_LON, _BORDER_LAT))
    islands = ((lat < 28.0) & (lon > -79.6)) | ((lat < 35.0) & (lon > -75.0))  # the Bahamas, Bermuda
    hawaii = (lon > -161.0) & (lon < -154.0) & (lat > 18.5) & (lat < 22.5)
    puerto_rico = (lon > -67.5) & (lon < -64.5) & (lat > 17.6) & (lat < 18.6)  # with the US Virgin Islands
    return (mainland & ~mexico & ~islands) | hawaii | puerto_rico


def _unit_vectors(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    la, lo = np.radians(np.asarray(lat, dtype=float)), np.radians(np.asarray(lon, dtype=float))
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)


class StationList:
    """One bundled list, searchable by position."""

    def __init__(self, path: Path) -> None:
        with np.load(path, allow_pickle=False) as z:
            cols = {k: z[k] for k in z.files}
        self.as_of = cols["as_of"].tobytes().decode()
        self._names = cols["names"].tobytes().decode("utf-8").split("\n")
        self._cols = cols
        self.lat = np.cumsum(cols["d_lat"], dtype=np.int64) / _DEG
        self.lon = np.cumsum(cols["d_lon"], dtype=np.int64) / _DEG
        self._tree = cKDTree(_unit_vectors(self.lat, self.lon))

    def __len__(self) -> int:
        return len(self.lat)

    def near(self, lat: np.ndarray | float, lon: np.ndarray | float, radius_km: float) -> list[StationRecord]:
        """Every station within `radius_km` of any of the points."""
        pts = _unit_vectors(np.atleast_1d(lat), np.atleast_1d(lon))
        hits = self._tree.query_ball_point(pts, 2.0 * math.sin(radius_km / _EARTH_KM / 2.0))
        return [self._record(int(i)) for i in sorted(set().union(*hits))]

    def _record(self, i: int) -> StationRecord:
        c = self._cols
        lat, lon, name = round(float(self.lat[i]), 4), round(float(self.lon[i]), 4), self._names[c["name"][i]]
        if "power_kw" not in c:
            return StationRecord(
                id=f"fuel_{lat:.4f}_{lon:.4f}", name=name or "Gas station", lat=lat, lon=lon, station_type="fuel", source="osm_list"
            )
        fast = "lodging" not in c
        return StationRecord(
            id=f"afdc_{'' if fast else 'l2_'}{int(c['id'][i])}", name=name or ("Fast charger" if fast else "Level 2 charger"),
            brand=self._names[c["brand"][i]], lat=lat, lon=lon,
            station_type="ev_dc_fast" if fast else "ev_l2", lodging=not fast and bool(c["lodging"][i]), power_kw=round(float(c["power_kw"][i]) / 10.0, 1), ports=int(c["ports"][i]),
            plugs=sorted(p for p, bit in PLUG_BITS.items() if int(c["plugs"][i]) & bit), source="afdc",
        )


@lru_cache(maxsize=3)
def station_list(kind: ListKind) -> StationList:
    return StationList(DATA_DIR / LIST_FILES[kind])


def list_dates() -> dict[str, str]:
    """The day each list was taken from its source, by the `source` of its stations."""
    return {"osm_list": station_list("fuel").as_of, "afdc": station_list("ev_dc_fast").as_of}


def write_list(path: Path, rows: list[dict], as_of: str) -> None:
    """Write `rows` (lat, lon, name, for chargers id, brand, power_kw, ports, plugs, and for Level 2 lodging) as a compact list."""
    la = np.array([round(r["lat"] * _DEG) for r in rows], dtype=np.int64)
    lo = np.array([round(r["lon"] * _DEG) for r in rows], dtype=np.int64)
    order = np.lexsort((la, lo, la // 2500))  # in bands of 0.25 degrees, so that neighbours follow each other
    rows, la, lo = [rows[k] for k in order], la[order], lo[order]
    is_charger = bool(rows) and "power_kw" in rows[0]
    clean = lambda s: " ".join(str(s or "").split())  # noqa: E731
    texts = [clean(r["name"]) for r in rows] + ([clean(r["brand"]) for r in rows] if is_charger else [])
    names = sorted(set(texts) | {""})
    at = {n: k for k, n in enumerate(names)}
    cols = {
        "as_of": np.frombuffer(as_of.encode(), dtype=np.uint8),
        "names": np.frombuffer("\n".join(names).encode("utf-8"), dtype=np.uint8),
        "name": np.array([at[t] for t in texts[: len(rows)]], dtype=np.uint32 if len(names) > 65535 else np.uint16),
        "d_lat": np.diff(la, prepend=0).astype(np.int32),
        "d_lon": np.diff(lo, prepend=0).astype(np.int32),
    }
    if is_charger:
        cols["id"] = np.array([r["id"] for r in rows], dtype=np.int32)
        cols["brand"] = np.array([at[t] for t in texts[len(rows) :]], dtype=cols["name"].dtype)
        cols["power_kw"] = np.array([round(10 * r["power_kw"]) for r in rows], dtype=np.uint16)
        cols["ports"] = np.array([min(999, r["ports"]) for r in rows], dtype=np.uint16)
        cols["plugs"] = np.array([sum(PLUG_BITS[p] for p in r["plugs"]) for r in rows], dtype=np.uint8)
        if "lodging" in rows[0]:
            cols["lodging"] = np.array([r["lodging"] for r in rows], dtype=np.uint8)
    np.savez_compressed(path, **cols)
