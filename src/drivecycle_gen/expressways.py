"""Traffic on expressways: regular congestion by place and hour, crashes and breakdowns, and roadworks.

Regular congestion is the delay that is there on every such day. It needs three things:

* How bad a city's traffic is. `data/city_congestion.csv` has the Travel Time Index of 101 urban areas (2025 Urban
  Mobility Report, Texas A&M Transportation Institute): how much longer a trip takes in the peak than on a clear
  road. Elsewhere the number of fuel stations within 30 km stands in for the size of the place, fitted to those
  101 cities. It explains only a quarter of the differences between them, so an unlisted city gets a middling value.
  In Europe the same estimate is raised to the level measured on English motorways.
* When it happens. The same report gives the share of freeway delay and of traffic volume in each hour.
* Where along the road. Queues come back at the same places: a fixed pattern spreads the delay as unevenly as the
  report measured it (40% of peak travel has 64% of the delay). Which places those are is made up.

Crashes, breakdowns and roadworks ("disruptions") are drawn at typical rates; none of them is a real event. The
delay behind one follows from how much traffic wants through and how many lanes are left.
"""

from __future__ import annotations

import csv
import hashlib
import math
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Literal, get_args

import numpy as np
from scipy.special import ndtri

from drivecycle_gen.models import TrafficProfile
from drivecycle_gen.station_lists import StationList, _unit_vectors, covers, in_europe, station_list

DisruptionLevel = Literal["typical", "none"]
DISRUPTION_LEVELS: tuple[str, ...] = get_args(DisruptionLevel)

EXPRESSWAY_CLASSES = ("motorway", "motorway_link")
_MPH = 0.44704
_EARTH_KM = 6371.0

# Share of a day's freeway delay, and of its traffic, in each hour from midnight (report: Exhibits 7 and 9;
# appendix: Exhibits A-3 and A-4, the two directions together). Read off the charts.
_DELAY_WEEKDAY = (0.4, 0.3, 0.25, 0.25, 0.5, 1.5, 4.6, 8.5, 7.6, 4.7, 3.8, 3.9, 4.2, 4.8, 6.7, 10.1, 12.8, 11.2, 5.7, 2.8, 1.9, 1.6, 1.2, 0.8)
_DELAY_WEEKEND = (1.5, 1.0, 0.7, 0.5, 0.55, 0.95, 1.6, 2.3, 3.0, 4.1, 5.4, 6.9, 8.1, 8.4, 8.5, 8.6, 8.3, 7.6, 6.0, 4.6, 3.7, 3.0, 2.4, 1.9)
_VOLUME_WEEKDAY = (0.84, 0.58, 0.44, 0.5, 1.1, 3.3, 6.2, 7.0, 6.2, 5.4, 5.3, 5.5, 5.6, 5.95, 6.5, 7.0, 7.1, 6.5, 5.2, 4.0, 3.4, 2.9, 2.2, 1.45)
_VOLUME_WEEKEND = (1.8, 1.25, 0.87, 0.68, 0.86, 1.5, 2.5, 3.4, 4.3, 5.25, 6.1, 6.75, 7.1, 7.1, 7.2, 7.24, 7.1, 6.6, 5.7, 4.75, 4.05, 3.55, 2.95, 2.4)
# Monday first: share of the week's delay (Exhibit 15) and traffic against an average day (Exhibit A-7)
_DELAY_BY_DAY = (0.143, 0.167, 0.173, 0.178, 0.175, 0.095, 0.069)
_VOLUME_BY_DAY = (0.99, 1.025, 1.045, 1.06, 1.09, 0.945, 0.845)
_PEAK_HOURS = (6, 7, 8, 9, 15, 16, 17, 18)

# The delay per mile never falls below this share of the peak's, even at 3 am when no road is full. That part is put
# down to crashes, breakdowns and roadworks; FHWA gives them 35% of all delay. The rest is regular congestion.
DISRUPTION_SHARE = 0.35


def _week_tables() -> tuple[np.ndarray, np.ndarray]:
    """For each hour of the week from Monday 0:00: delay per mile against the weekday peak, traffic against the busiest hour."""
    delay, volume = np.empty((7, 24)), np.empty((7, 24))
    for day in range(7):
        d, v = (_DELAY_WEEKDAY, _VOLUME_WEEKDAY) if day < 5 else (_DELAY_WEEKEND, _VOLUME_WEEKEND)
        delay[day] = np.array(d) / sum(d) * _DELAY_BY_DAY[day]
        volume[day] = np.array(v) / sum(v) * _VOLUME_BY_DAY[day]
    peak = np.ix_(range(5), _PEAK_HOURS)
    rate = (delay / volume) / (delay[peak].sum() / volume[peak].sum())
    return rate.ravel(), (volume / volume.max()).ravel()


_WEEK_DELAY, _WEEK_VOLUME = _week_tables()


def _hour_of_week(start: datetime, eta_s: np.ndarray) -> np.ndarray:
    h0 = start.weekday() * 24.0 + start.hour + start.minute / 60.0 + start.second / 3600.0
    return (h0 + np.asarray(eta_s, dtype=float) / 3600.0) % 168.0


def _at_hour(table: np.ndarray, hour_of_week: np.ndarray) -> np.ndarray:
    return np.interp(hour_of_week, np.arange(168) + 0.5, table, period=168.0)


@dataclass(frozen=True)
class _City:
    name: str
    lat: float
    lon: float
    delay: float  # Travel Time Index less 1
    reach_km: float


@lru_cache(maxsize=1)
def _cities() -> list[_City]:
    path = Path(__file__).resolve().parent / "data" / "city_congestion.csv"
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    n30 = _stations_within(np.array([float(r["lat"]) for r in rows]), np.array([float(r["lon"]) for r in rows]), 30.0)
    return [
        _City(r["city"], float(r["lat"]), float(r["lon"]), float(r["travel_time_index"]) - 1.0, 12.0 + 18.0 * float(np.clip(math.log10(max(n, 1) / 100.0), 0.0, 1.0)))
        for r, n in zip(rows, n30)
    ]


def _stations_within(lat: np.ndarray, lon: np.ndarray, radius_km: float) -> np.ndarray:
    tree = station_list("fuel")._tree
    return tree.query_ball_point(_unit_vectors(lat, lon), 2.0 * math.sin(radius_km / _EARTH_KM / 2.0), return_length=True)


def _km_to(lat: float, lon: float, cities: list[_City]) -> np.ndarray:
    dy = np.array([c.lat - lat for c in cities]) * 111.2
    dx = (np.array([c.lon - lon for c in cities]) + 180.0) % 360.0 - 180.0
    return np.hypot(dy, dx * 111.2 * math.cos(math.radians(lat)))


def nearest_city(lat: float, lon: float, within_km: float = 40.0) -> str | None:
    """The nearest of the listed cities, for saying roughly where something was."""
    cities = _cities()
    d = _km_to(lat, lon, cities)
    k = int(np.argmin(d))
    return cities[k].name if d[k] <= within_km else None


# Where no station list says how built-up a place is, every expressway counts as one near a small town.
UNKNOWN_PLACE_DELAY = 0.15
# Europe against the estimate from American cities. On 24 English motorways the delay measured in 2025 (Department for
# Transport, table CGN0405e) is 2.8 s per mile, which even the emptiest have, plus 1.5 times that estimate. Drawing
# the motorways again at random gives 0.75 to 1.95 in 8 of 10 cases, so this is a level for Europe, not for one city.
EUROPE_DELAY_FACTOR = 1.5


def _fuel_stations_around(lat: float, lon: float) -> tuple[StationList, float] | None:
    """The fuel stations that show how built-up a place is, and the factor for its part of the world."""
    at = np.array([lat]), np.array([lon])
    if bool(in_europe(*at)[0]):
        return station_list("fuel", "europe"), EUROPE_DELAY_FACTOR
    return (station_list("fuel"), 1.0) if bool(covers("fuel", *at)[0]) else None


@lru_cache(maxsize=200_000)
def _place(i: int, j: int) -> tuple[float, float, float]:
    """Around the 0.02 degree node (i, j): peak delay per free-flow time, and the way to the middle of the built-up area in km (east, north)."""
    lat, lon = i * 0.02, j * 0.02
    around = _fuel_stations_around(lat, lon)
    if around is None:
        return UNKNOWN_PLACE_DELAY, 0.0, 0.0
    stations, factor = around
    hits = np.asarray(stations._tree.query_ball_point(_unit_vectors(np.array([lat]), np.array([lon]))[0], 2.0 * math.sin(30.0 / _EARTH_KM / 2.0)), dtype=int)
    if len(hits) < 8:
        return 0.0, 0.0, 0.0
    east = (stations.lon[hits] - lon) * 111.2 * math.cos(math.radians(lat))
    north = (stations.lat[hits] - lat) * 111.2
    # Open country has 1 to 15 stations within 10 km of the road, an urban area 40 and more
    built_up = float(np.clip((np.count_nonzero(np.hypot(east, north) <= 10.0) - 8.0) / 32.0, 0.0, 1.0))
    if built_up <= 0.0:
        return 0.0, 0.0, 0.0
    log_delay = [-3.71 + 0.373 * math.log(len(hits))]
    weight = [0.1]
    cities = _cities()
    for c, d in zip(cities, _km_to(lat, lon, cities)):
        if d < 3.5 * c.reach_km:
            weight.append(math.exp(-0.5 * (d / c.reach_km) ** 2))
            log_delay.append(math.log(c.delay))
    return factor * built_up * math.exp(float(np.average(log_delay, weights=weight))), float(east.mean()), float(north.mean())


def _hash01(*keys: np.ndarray | int) -> np.ndarray:
    """A fixed random number in (0, 1) for each combination of whole numbers."""
    x = np.zeros(np.broadcast_shapes(*(np.shape(k) for k in keys)), dtype=np.uint64)
    with np.errstate(over="ignore"):
        for k in keys:
            x = x ^ np.asarray(k, dtype=np.int64).astype(np.uint64)
            x = (x + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF)
            x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            x = x ^ (x >> np.uint64(31))
    return ((x >> np.uint64(11)).astype(float) + 0.5) / 2.0**53


def _smooth_field(lat: np.ndarray, lon: np.ndarray, salt: int) -> np.ndarray:
    """Standard normal noise that changes over about 4 km and is always the same at the same place."""
    y, x = lat / 0.036, lon / 0.045
    i, j = np.floor(y).astype(int), np.floor(x).astype(int)
    fy, fx = y - i, x - j
    fy, fx = fy * fy * (3.0 - 2.0 * fy), fx * fx * (3.0 - 2.0 * fx)
    total, squares = np.zeros(len(y)), np.zeros(len(y))
    for di, wy in ((0, 1.0 - fy), (1, fy)):
        for dj, wx in ((0, 1.0 - fx), (1, fx)):
            total += wy * wx * ndtri(_hash01(i + di, j + dj, salt))
            squares += (wy * wx) ** 2
    return total / np.sqrt(squares)


QUEUE_SPREAD = 0.60  # with the two directions differing by up to 30%, this gives the report's 40% of travel with 64% of delay


@dataclass
class ExpresswayTraffic:
    """What an expressway drive meets, on a coarse grid along the route (`at`, metres from the start)."""

    at: np.ndarray
    on: np.ndarray  # which of them are on an expressway
    peak_delay: np.ndarray  # how bad the place is: delay per free-flow time in an average peak, 0 in open country
    delay: np.ndarray  # regular delay per free-flow time at the hour the car is there
    demand: np.ndarray  # traffic against what the road can carry


def expressway_traffic(
    s_grid: np.ndarray,
    lat_grid: np.ndarray,
    lon_grid: np.ndarray,
    hw_grid: list[str],
    start: datetime,
    eta_s_grid: np.ndarray,
    traffic: TrafficProfile | None = None,
    traffic_weights: tuple[float, float, float] | None = None,
) -> ExpresswayTraffic | None:
    """Regular congestion along the route, or None when it uses no expressway.

    With a forced `traffic` regime, `traffic_weights` (its am, pm and midday weights) replace the hour.
    """
    n = len(s_grid)
    step = max(1, int(round(500.0 / max(float(s_grid[1] - s_grid[0]), 0.1))))
    idx = np.arange(0, n, step)
    if idx[-1] != n - 1:
        idx = np.append(idx, n - 1)
    on = np.array([hw_grid[k] in EXPRESSWAY_CLASSES for k in idx])
    if not bool(on.any()):
        return None
    lat, lon = np.asarray(lat_grid)[idx], np.asarray(lon_grid)[idx]
    peak_delay, east, north = np.zeros(len(idx)), np.zeros(len(idx)), np.zeros(len(idx))
    for k in np.flatnonzero(on):
        peak_delay[k], east[k], north[k] = _place(int(round(lat[k] / 0.02)), int(round(lon[k] / 0.02)))

    hour = _hour_of_week(start, np.asarray(eta_s_grid)[idx])
    if traffic is None or traffic_weights is None:
        by_hour = np.maximum(0.0, _at_hour(_WEEK_DELAY, hour) - DISRUPTION_SHARE)
    else:
        am, pm, mid = traffic_weights
        by_hour = np.full(len(idx), 0.0 if traffic.name == "free_flow" else (1.0 - DISRUPTION_SHARE) * (1.25 * max(am, pm) + 0.45 * mid))

    # Heading, and how far it points to the middle of the city: that way is the busy one on a weekday morning,
    # the other way in the afternoon
    ahead = np.minimum(idx + max(1, step // 2), n - 1)
    behind = np.maximum(ahead - step, 0)
    dn = np.asarray(lat_grid)[ahead] - np.asarray(lat_grid)[behind]
    de = (np.asarray(lon_grid)[ahead] - np.asarray(lon_grid)[behind]) * np.cos(np.radians(lat))
    size = np.maximum(np.hypot(dn, de), 1e-9)
    dn, de = dn / size, de / size
    h = hour % 24.0
    commute = np.where(hour < 120.0, np.exp(-0.5 * ((h - 7.5) / 1.5) ** 2) - np.exp(-0.5 * ((h - 16.5) / 1.8) ** 2), 0.0)
    inbound = np.clip((east * de + north * dn) / 8.0, -1.0, 1.0)

    z = 0.75 * _smooth_field(lat, lon, 1) + 0.66 * (_smooth_field(lat, lon, 2) * de + _smooth_field(lat, lon, 3) * dn)
    uneven = np.exp(QUEUE_SPREAD * z - 0.5 * QUEUE_SPREAD**2)

    # A listed city near the top of the table fills its roads at the busiest hour; the open country uses 40% of them
    share_used = 0.4 + 0.6 * np.sqrt(np.clip(peak_delay / 0.4, 0.0, 1.0))
    return ExpresswayTraffic(
        at=np.asarray(s_grid, dtype=float)[idx],
        on=on,
        peak_delay=peak_delay,
        delay=np.where(on, peak_delay * by_hour * (1.0 + 0.3 * commute * inbound) * uneven, 0.0),
        demand=np.where(on, share_used * _at_hour(_WEEK_VOLUME, hour), 0.0),
    )


# Traffic flows this much over the limit when the road is clear; delay is counted from there
_CLEAR_SPEED_RATIO = 1.07
# Up to this delay a driver simply goes with a slower flow; above it, they follow the car in front
LIGHT_DELAY = 0.24


def congestion_from_speed(ratio: np.ndarray | float) -> np.ndarray:
    """The congestion at which traffic moves at `ratio` of the limit (the inverse of the traffic stream's speed)."""
    return np.clip((1.0 - np.asarray(ratio, dtype=float)) / 1.08, 0.0, 0.92) ** (1.0 / 1.45)


def congestion_from_delay(delay: np.ndarray) -> np.ndarray:
    return congestion_from_speed(_CLEAR_SPEED_RATIO / (1.0 + np.asarray(delay, dtype=float)))


# ---- Crashes, breakdowns and roadworks ----------------------------------------------------------------------

# Incidents of every kind per vehicle mile. The mix (5 incidents to a crash, 3 in 4 on the shoulder) and the capacity
# left are the defaults of the Highway Capacity Manual and FHWA. The number itself is an assumption (about 1.2
# crashes per million vehicle miles), held to FHWA's shares: incidents 25 of delay for every 40 of regular congestion.
INCIDENTS_PER_VEHICLE_MILE = 5.9e-6
_LANE_FLOW = 2100.0  # vehicles per hour and lane at capacity
_DIVERSION = 0.8  # some of the traffic that would queue goes another way
WORKS_PER_MILE = 1.0 / 200.0  # one lane closure per 200 miles driven (FHWA, 2001)
_WORKS_MILES = 6.0  # of expressway in a cell, so that WORKS_PER_MILE comes out
_WORKS_DAYS = 125  # how long one stays, on average (FHWA)
_WORKS_CELL = (0.12, 0.16)  # degrees; the expressway inside one cell is one work zone, 6 to 7 miles on average (FHWA: 6.8)


@dataclass
class Disruption:
    kind: str  # "crash", "breakdown" or "roadworks"
    from_m: float
    to_m: float
    lat: float
    lon: float
    wait_s: float  # planned, on top of the regular traffic there


@dataclass
class Disruptions:
    """The disruptions on a route and what they do to its 5 m grid."""

    items: list[Disruption] = field(default_factory=list)
    congestion: np.ndarray | None = None
    limit: np.ndarray | None = None


def side_rng(rng: np.random.Generator) -> np.random.Generator:
    """A generator that follows from where `rng` stands, without moving it.

    So a drive with disruptions and one without use the same numbers for everything else.
    """
    digest = hashlib.blake2b(repr(rng.bit_generator.state).encode(), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(digest, "big"))


def _capacity_left(lanes: int, blocked: int, crash: bool) -> float:
    if blocked == 0:
        return 0.83 if crash else 0.95
    return {2: (0.35, 0.10), 3: (0.49, 0.17), 4: (0.58, 0.25)}[lanes][min(blocked, 2) - 1]


def _queue(wait_s: float, capacity_left: float, regular_mph: float) -> tuple[float, float]:
    """Speed (mph) in a queue that lets `capacity_left` of the road's traffic through, and its length in metres for a wait
    of `wait_s` more than at the regular speed there."""
    flow = capacity_left * _LANE_FLOW
    mph = float(np.clip(flow / max(190.0 - flow / 12.0, 1.0), 6.0, min(35.0, 0.6 * regular_mph)))
    miles = (wait_s / 3600.0) / (1.0 / mph - 1.0 / regular_mph)
    return mph, min(miles, 12.0) * 1609.34


def _works_limit(limit_mps: np.ndarray) -> np.ndarray:
    """The limit through roadworks: 10 mph lower, or 20 km/h where limits are in km/h, but not below 45 mph."""
    mph = limit_mps / _MPH
    in_mph = np.abs(mph / 5.0 - np.round(mph / 5.0)) < 0.05
    return np.minimum(limit_mps, np.maximum(45.0 * _MPH, limit_mps - np.where(in_mph, 10.0 * _MPH, 20.0 / 3.6)))


def plan_disruptions(
    road: ExpresswayTraffic,
    s_grid: np.ndarray,
    lat_grid: np.ndarray,
    lon_grid: np.ndarray,
    limit_grid: np.ndarray,
    start: datetime,
    eta_s_grid: np.ndarray,
    rng: np.random.Generator,
) -> Disruptions:
    """Draw the crashes and breakdowns this drive meets, and look up the roadworks on its way.

    Roadworks depend only on the place and the date, so every driver and the way back meet the same ones.
    """
    out = Disruptions(congestion=np.zeros(len(s_grid)), limit=np.array(limit_grid, dtype=float))
    on_grid = np.interp(s_grid, road.at, road.on.astype(float)) >= 0.5

    def add_queue(end_m: float, wait_s: float, capacity_left: float) -> float:
        """Put a queue on the expressway up to `end_m`; returns where it starts."""
        regular_mph = 65.0 / (1.0 + float(np.interp(end_m, road.at, road.delay)))
        mph, length = _queue(wait_s, capacity_left, regular_mph)
        a, b = np.searchsorted(s_grid, (end_m - length, end_m))
        gap = np.flatnonzero(~on_grid[a:b])
        a = a + int(gap[-1]) + 1 if len(gap) else a  # it does not reach back past the last way on
        if b - a < 10:
            return end_m
        c = congestion_from_speed(mph * _MPH / np.maximum(out.limit[a:b], 1.0))
        ramp = np.clip((s_grid[a:b] - s_grid[a]) / 200.0, 0.0, 1.0)
        out.congestion[a:b] = np.maximum(out.congestion[a:b], c * ramp)
        return float(s_grid[a])

    def place_at(s_m: float) -> tuple[float, float]:
        return float(np.interp(s_m, s_grid, lat_grid)), float(np.interp(s_m, s_grid, lon_grid))

    # Roadworks
    ci, cj = np.floor(np.asarray(lat_grid) / _WORKS_CELL[0]).astype(int), np.floor(np.asarray(lon_grid) / _WORKS_CELL[1]).astype(int)
    edges = np.flatnonzero((np.diff(ci) != 0) | (np.diff(cj) != 0) | (np.diff(on_grid.astype(int)) != 0)) + 1
    for a, b in zip(np.r_[0, edges], np.r_[edges, len(s_grid)]):
        length = float(s_grid[b - 1] - s_grid[a])
        if not on_grid[a] or length < 800.0:
            continue
        key = (int(ci[a]), int(cj[a]))
        when = start.toordinal() + float(eta_s_grid[a]) / 86400.0
        period = int((when + _WORKS_DAYS * float(_hash01(*key, 11))) // _WORKS_DAYS)
        summer = 1.0 + math.cos(2.0 * math.pi * (start.timetuple().tm_yday - 200) / 365.0) / 3.0  # twice as many as in winter
        if float(_hash01(*key, period, 12)) >= WORKS_PER_MILE * _WORKS_MILES * summer:
            continue
        out.limit[a:b] = _works_limit(out.limit[a:b])
        demand = float(np.interp(s_grid[a], road.at, road.demand))
        hour = float(_hour_of_week(start, np.array([eta_s_grid[a]]))[0]) % 24.0
        in_city = float(np.max(road.peak_delay[(road.at >= s_grid[a]) & (road.at <= s_grid[b - 1])], initial=0.0)) > 0.0
        # Narrow lanes everywhere; in 2 of 5 one is closed, which most works in a city do at night only. Open country
        # is not all alike: some of its roads carry twice the traffic of others.
        closure = float(_hash01(*key, period, 13))
        lane_closed = closure < 0.4 and (not in_city or closure < 0.15 or hour >= 21.0 or hour < 5.0)
        left = (0.62 if in_city else 0.38) if lane_closed else 0.88
        if not in_city:
            demand *= math.exp(0.35 * float(ndtri(_hash01(*key, 14))))
        wait_s = 60.0 * min(15.0, 25.0 * max(0.0, _DIVERSION * (demand / left - 1.0)))
        from_m = add_queue(float(s_grid[a]), wait_s, left) if wait_s >= 45.0 else float(s_grid[a])
        out.items.append(Disruption("roadworks", from_m, float(s_grid[b - 1]), *place_at(float(s_grid[a])), wait_s))

    # Crashes and breakdowns: as many as are there at one time along the way, each at some moment of its course
    miles = np.gradient(road.at) / 1609.34 if len(road.at) > 1 else np.zeros(1)
    lanes_at = np.where(road.demand > 0.0, 2.0 + 1.5 * np.sqrt(np.clip(road.peak_delay / 0.4, 0.0, 1.0)), 2.0)
    per_step = np.where(road.on, INCIDENTS_PER_VEHICLE_MILE * miles * road.demand * _LANE_FLOW * lanes_at, 0.0)  # per hour
    mean_hours, course = 36.0 / 60.0, 1.6  # a queue takes a while to clear after the lane is open again
    total = float(per_step.sum())
    for _ in range(int(rng.poisson(total * mean_hours * course)) if total > 0.0 else 0):
        k = int(rng.choice(len(per_step), p=per_step / total))
        crash = bool(rng.random() < 0.17)
        blocked = 0
        if rng.random() < (0.50 if crash else 0.20):
            blocked = 2 if crash and rng.random() < 0.15 else 1
        lanes = int(np.clip(round(float(lanes_at[k]) + rng.uniform(-0.5, 0.5)), 2, 4))
        left = _capacity_left(lanes, blocked, crash)
        minutes = (54.0 if blocked == 2 else 34.0) * float(rng.lognormal(-0.18, 0.6))
        since = float(rng.uniform(0.0, course)) * minutes
        end_m = float(np.clip(road.at[k] + rng.uniform(-250.0, 250.0), 0.0, s_grid[-1]))
        grows = _DIVERSION * (float(road.demand[k]) / left - 1.0)
        wait_min = max(0.0, grows) * (since if since <= minutes else minutes * (course - since / minutes) / (course - 1.0))
        if wait_min < 0.75:
            continue  # on the shoulder of a road with room to spare: nobody slows down much
        wait_s = 60.0 * min(wait_min, 60.0)
        from_m = add_queue(end_m, wait_s, left)
        if from_m < end_m:
            out.items.append(Disruption("crash" if crash else "breakdown", from_m, end_m, *place_at(end_m), wait_s))
    out.items.sort(key=lambda d: d.to_m)
    return out
