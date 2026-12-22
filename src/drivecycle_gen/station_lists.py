"""The fuel stations and chargers that come with the package, for North America and Europe.

Lists under `data/`, so that planning a trip there needs no request to a station service:

* `fuel_stations.npz`: fuel stations in the US, Canada and Mexico, from OpenStreetMap.
* `fast_chargers.npz`: public fast chargers in the US and Canada, from the Alternative Fuel Stations
  database of the US Department of Energy.
* `level2_chargers.npz`: public Level 2 chargers there, from the same database, with a mark for hotels.
* `fuel_stations_eu.npz`, `fast_chargers_eu.npz`, `level2_chargers_eu.npz`: the same three for Europe, all
  from OpenStreetMap.
* `fast_chargers_de.npz`, `level2_chargers_de.npz` and the same with `fr` and `ch`: the chargers in the official
  registers of Germany, France and Switzerland. They add to the European lists; a site in both counts once.
* `register_area.npz`: the outlines of these three countries, from OpenStreetMap.

Each file holds the data of one source only, as their licences differ. What belongs together is put together in
memory, and any of the register files may be deleted: the package then works without it.

`scripts/build_station_lists.py` downloads them again. `data/README.md` has the sources and licences.
"""

from __future__ import annotations

import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.spatial import cKDTree

from drivecycle_gen.models import StationRecord

ListKind = Literal["fuel", "ev_dc_fast", "ev_l2"]
Area = Literal["north_america", "europe", "germany", "france", "switzerland"]

DATA_DIR = Path(__file__).resolve().parent / "data"
LIST_FILES: dict[str, dict[str, str]] = {
    "north_america": {"fuel": "fuel_stations.npz", "ev_dc_fast": "fast_chargers.npz", "ev_l2": "level2_chargers.npz"},
    "europe": {"fuel": "fuel_stations_eu.npz", "ev_dc_fast": "fast_chargers_eu.npz", "ev_l2": "level2_chargers_eu.npz"},
    "germany": {"ev_dc_fast": "fast_chargers_de.npz", "ev_l2": "level2_chargers_de.npz"},
    "france": {"ev_dc_fast": "fast_chargers_fr.npz", "ev_l2": "level2_chargers_fr.npz"},
    "switzerland": {"ev_dc_fast": "fast_chargers_ch.npz", "ev_l2": "level2_chargers_ch.npz"},
}
# The official charger registers, with the `source` of their stations
REGISTERS: dict[str, str] = {"germany": "bnetza", "france": "irve", "switzerland": "bfe"}
REGISTER_AREA_FILE = "register_area.npz"
# Where register and OpenStreetMap together have nearly every fast charger. Not Switzerland: some of its largest
# networks are missing from the register (`data/README.md` has the figures).
_NEARLY_COMPLETE = ("germany", "france")
# A site of OpenStreetMap this close to one in a register is the same place. Many registers give the street address.
_SAME_PLACE_KM = {"ev_dc_fast": 0.15, "ev_l2": 0.1}
# "Tesla" is a European Tesla site: a Supercharger, or a Tesla wall connector at a hotel. One that other cars can use
# as well has the standard plug beside it (CCS2, Type 2).
PLUG_BITS = {"CCS1": 1, "NACS": 2, "CHAdeMO": 4, "J1772": 8, "CCS2": 16, "Type 2": 32, "Tesla": 64}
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
# Europe as (south, north, west, east): the mainland with Iceland, Turkey and Russia up to 45 degrees east, and the
# Azores, Madeira and the Canary Islands. The corner of North Africa and the Middle East inside is listed as well.
EUROPE_BOXES = ((34.5, 71.5, -25.0, 45.0), (27.5, 40.0, -31.5, -13.0))


def in_europe(lat: np.ndarray, lon: np.ndarray, margin_deg: float = 0.0) -> np.ndarray:
    """Which points lie in the area of the European lists, or up to `margin_deg` outside (twice that east and west)."""
    lat, lon, m = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float), margin_deg
    out = np.zeros(np.broadcast(lat, lon).shape, dtype=bool)
    for south, north, west, east in EUROPE_BOXES:
        out |= (lat >= south - m) & (lat <= north + m) & (lon >= west - 2 * m) & (lon <= east + 2 * m)
    return out


def covers(kind: str, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Which points lie where there is a bundled list to use instead of a live search."""
    if kind not in ("fuel", "ev_dc_fast", "ev_l2"):
        return np.zeros(np.asarray(lat, dtype=float).shape, dtype=bool)
    return _in_north_america(kind, lat, lon) | in_europe(lat, lon)


def has_gaps(kind: str, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Where the bundled list is known to lack many stations: the chargers of Europe outside Germany and France."""
    if kind == "fuel":
        return np.zeros(np.asarray(lat, dtype=float).shape, dtype=bool)
    complete = [area for area in _NEARLY_COMPLETE if area in _registers(kind)]
    return in_europe(lat, lon) & ~in_countries(complete, lat, lon)


@lru_cache(maxsize=1)
def _outlines() -> dict[str, list[np.ndarray]]:
    """The rings around each register's country, as (lon, lat) in degrees."""
    with np.load(DATA_DIR / REGISTER_AREA_FILE, allow_pickle=False) as z:
        return {area: np.split(z[area] / _DEG, z[f"{area}_starts"][1:]) for area in REGISTERS}


def in_countries(areas: list[str], lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Which points lie in any of these countries (names of `REGISTERS`), to about 1 km."""
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    y, x = lat.ravel(), lon.ravel()
    out = np.zeros(y.shape, dtype=bool)
    for area in areas:
        for ring in _outlines()[area]:
            (west, south), (east, north) = ring.min(axis=0), ring.max(axis=0)
            at = np.flatnonzero((y >= south) & (y <= north) & (x >= west) & (x <= east))
            x0, y0, x1, y1 = *ring[:-1].T, *ring[1:].T
            for part in np.array_split(at, len(at) // 5000 + 1):
                py, px = y[part, None], x[part, None]
                k, m = np.nonzero((y0 > py) != (y1 > py))  # edges that a line eastward from the point may cross
                crosses = px[k, 0] < x0[m] + (x1[m] - x0[m]) * (py[k, 0] - y0[m]) / (y1[m] - y0[m])
                out[part] |= np.bincount(k[crosses], minlength=len(part)) % 2 == 1
    return out.reshape(lat.shape)


def _in_north_america(kind: str, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    if kind == "fuel":
        return (lat > 14.6) & (lat < 84.0) & (lon > -179.9) & (lon < -52.1)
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

    def __init__(self, path: Path, area: str = "north_america") -> None:
        self._european = area != "north_america"
        self._charger_source = "afdc" if area == "north_america" else REGISTERS.get(area, "osm_eu")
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
        return [self.record(i) for i in self.indices_near(lat, lon, radius_km)]

    def indices_near(self, lat: np.ndarray | float, lon: np.ndarray | float, radius_km: float) -> list[int]:
        pts = _unit_vectors(np.atleast_1d(lat), np.atleast_1d(lon))
        hits = self._tree.query_ball_point(pts, 2.0 * math.sin(radius_km / _EARTH_KM / 2.0))
        return [int(i) for i in sorted(set().union(*hits))]

    def nearest_within(self, lat: np.ndarray, lon: np.ndarray, radius_km: float, among: np.ndarray) -> np.ndarray:
        """For each point the index of the nearest station of those in `among`, or -1 where none is within `radius_km`."""
        if not len(among) or not len(lat):
            return np.full(len(lat), -1)
        tree = cKDTree(self._tree.data[among])
        dist, at = tree.query(_unit_vectors(lat, lon), distance_upper_bound=2.0 * math.sin(radius_km / _EARTH_KM / 2.0))
        return np.where(np.isfinite(dist), among[np.minimum(at, len(among) - 1)], -1)

    def is_tesla(self) -> np.ndarray:
        """Which chargers are Tesla sites."""
        return (self._cols["plugs"] & (PLUG_BITS["Tesla"] | PLUG_BITS["NACS"])) > 0

    def at_lodging(self) -> np.ndarray:
        """Which Level 2 chargers are at a place to spend the night."""
        return self._cols["lodging"] > 0 if "lodging" in self._cols else np.zeros(len(self), dtype=bool)

    def record(self, i: int, lodging: bool = False) -> StationRecord:
        """The station at index `i`; `lodging` marks it as a place to spend the night even if the list does not."""
        c = self._cols
        lat, lon, name = round(float(self.lat[i]), 4), round(float(self.lon[i]), 4), self._names[c["name"][i]]
        if "power_kw" not in c:
            return StationRecord(
                id=f"fuel_{lat:.4f}_{lon:.4f}", name=name or ("Fuel station" if self._european else "Gas station"), lat=lat, lon=lon,
                station_type="fuel", source="osm_eu" if self._european else "osm_list",
            )
        fast = "lodging" not in c
        by_place = f"{self._charger_source.removesuffix('_eu')}_{'dc' if fast else 'l2'}_{lat:.4f}_{lon:.4f}"
        own_id = by_place if self._european else f"afdc_{'' if fast else 'l2_'}{int(c['id'][i])}"
        return StationRecord(
            id=own_id, name=name or ("Fast charger" if fast else "Level 2 charger"),
            brand=self._names[c["brand"][i]], lat=lat, lon=lon,
            station_type="ev_dc_fast" if fast else "ev_l2", lodging=not fast and (lodging or bool(c["lodging"][i])), power_kw=round(float(c["power_kw"][i]) / 10.0, 1), ports=int(c["ports"][i]),
            plugs=sorted(p for p, bit in PLUG_BITS.items() if int(c["plugs"][i]) & bit),
            source=self._charger_source,  # type: ignore[arg-type]
        )


@lru_cache(maxsize=None)
def station_list(kind: ListKind, area: Area = "north_america") -> StationList:
    return StationList(DATA_DIR / LIST_FILES[area][kind], area)


def _registers(kind: str) -> list[str]:
    """The countries whose register is here for this kind of station."""
    return [area for area in REGISTERS if kind in LIST_FILES[area] and (DATA_DIR / LIST_FILES[area][kind]).exists()]


@lru_cache(maxsize=None)
def _in_both(kind: ListKind) -> tuple[np.ndarray, dict[str, frozenset[int]]]:
    """Which sites of the European OpenStreetMap list a register has too, and which sites of each register are at a
    place to spend the night by OpenStreetMap alone. A Tesla site is only ever the same as another Tesla site."""
    osm = station_list(kind, "europe")
    twice, lodging = np.zeros(len(osm), dtype=bool), {}
    for area in _registers(kind):
        register, stays = station_list(kind, area), set()  # type: ignore[arg-type]
        for tesla in (False, True):
            mine = np.flatnonzero(osm.is_tesla() == tesla)
            same = register.nearest_within(osm.lat[mine], osm.lon[mine], _SAME_PLACE_KM[kind], np.flatnonzero(register.is_tesla() == tesla))
            twice[mine[same >= 0]] = True
            stays.update(same[(same >= 0) & osm.at_lodging()[mine]].tolist())
        lodging[area] = frozenset(stays)
    return twice, lodging


def stations_near(kind: ListKind, lat: np.ndarray | float, lon: np.ndarray | float, radius_km: float) -> list[StationRecord]:
    """Every bundled station within `radius_km` of any of the points, from the lists of each point's own area.

    A European charger in both OpenStreetMap and a register is given once, as the register has it.
    """
    lat, lon = np.atleast_1d(np.asarray(lat, dtype=float)), np.atleast_1d(np.asarray(lon, dtype=float))
    out: list[StationRecord] = []
    here = _in_north_america(kind, lat, lon)
    if here.any():
        out += station_list(kind).near(lat[here], lon[here], radius_km)
    here = in_europe(lat, lon)
    if here.any():
        osm, registers = station_list(kind, "europe"), _registers(kind)
        found = osm.indices_near(lat[here], lon[here], radius_km)
        twice, lodging = _in_both(kind) if registers else (np.zeros(len(osm), dtype=bool), {})
        out += [osm.record(i) for i in found if not twice[i]]
        for area in registers:
            register = station_list(kind, area)  # type: ignore[arg-type]
            out += [register.record(i, i in lodging[area]) for i in register.indices_near(lat[here], lon[here], radius_km)]
    return out


@lru_cache(maxsize=1)
def _list_dates() -> tuple[tuple[str, str], ...]:
    def as_of(area: str, kind: str) -> str:
        with np.load(DATA_DIR / LIST_FILES[area][kind], allow_pickle=False) as z:
            return z["as_of"].tobytes().decode()  # without loading the stations

    return ("osm_list", as_of("north_america", "fuel")), ("afdc", as_of("north_america", "ev_dc_fast")), ("osm_eu", as_of("europe", "ev_dc_fast")), *(
        (REGISTERS[area], as_of(area, "ev_dc_fast")) for area in _registers("ev_dc_fast"))


def list_dates() -> dict[str, str]:
    """The day each list was taken from its source, by the `source` of its stations."""
    return dict(_list_dates())


def write_list(path: Path, rows: list[dict], as_of: str) -> None:
    """Write `rows` as a compact list: lat, lon, name; for chargers brand, power_kw, ports, plugs and, where the source
    has one, id; for Level 2 lodging."""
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
        if "id" in rows[0]:
            cols["id"] = np.array([r["id"] for r in rows], dtype=np.int32)
        cols["brand"] = np.array([at[t] for t in texts[len(rows) :]], dtype=cols["name"].dtype)
        cols["power_kw"] = np.array([round(10 * r["power_kw"]) for r in rows], dtype=np.uint16)
        cols["ports"] = np.array([min(999, r["ports"]) for r in rows], dtype=np.uint16)
        cols["plugs"] = np.array([sum(PLUG_BITS[p] for p in r["plugs"]) for r in rows], dtype=np.uint8)
        if "lodging" in rows[0]:
            cols["lodging"] = np.array([r["lodging"] for r in rows], dtype=np.uint8)
    _write_columns(path, cols)


def write_outlines(path: Path, rings: dict[str, list[np.ndarray]]) -> None:
    """Write the outline of each register's country: closed rings of (lon, lat) in degrees."""
    cols = {}
    for area, parts in rings.items():
        cols[area] = np.round(np.concatenate(parts) * _DEG).astype(np.int32)
        cols[f"{area}_starts"] = np.cumsum([0] + [len(p) for p in parts[:-1]]).astype(np.int32)
    _write_columns(path, cols)


def _write_columns(path: Path, cols: dict[str, np.ndarray]) -> None:
    # The drive the lists are on may drop out half way through: never leave half a list behind
    part = path.with_name(path.name + ".part")
    with open(part, "wb") as f:
        np.savez_compressed(f, **cols)
    os.replace(part, path)
