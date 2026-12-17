"""Elevation and smoothed road-grade providers."""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
import warnings
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import requests
from scipy.signal import savgol_filter

from drivecycle_gen.cachefile import read_json_cache, write_json_cache
from drivecycle_gen.progress import SimulationCancelled, check_active_cancelled, sleep_or_cancel


class ElevationProvider(ABC):
    """Interface for querying elevation (meters) along a sequence of (lat, lon) points."""

    @abstractmethod
    def get_elevations(self, coords: list[tuple[float, float]]) -> np.ndarray:
        """Return elevation in meters for each (lat, lon) coordinate."""


class MetroDetroitTerrainProvider(ElevationProvider):
    """Fast offline analytic terrain approximation for Metro Detroit -> Auburn Hills.

    Captures the real ~105 m gradual glacial-moraine climb from the Detroit River
    (~180 m at lat 42.33) up through Royal Oak/Troy (~200-225 m) to Auburn Hills /
    Rochester Hills (~280-295 m), plus gentle local undulations (<= ~1.5% grade).
    Useful when running fully offline without external DEM tiles.

    The model only describes Metro Detroit. For a route with points outside it, `get_elevations` warns and
    returns flat terrain at `reference_elevation_m` (the region's altitude) when one is given; the formula
    is never applied to somewhere else as if it were that place's terrain.
    """

    def get_elevations(self, coords: list[tuple[float, float]], reference_elevation_m: float | None = None) -> np.ndarray:
        lat_min, lat_max, lon_min, lon_max = _METRO_DETROIT_BOUNDS
        if reference_elevation_m is not None and not all(
            lat_min <= lat <= lat_max and lon_min <= lon <= lon_max for lat, lon in coords
        ):
            _LAST_LOOKUP.substitute = "flat"
            if not getattr(self, "_warned_outside", False):
                self._warned_outside = True  # once per provider, i.e. per run
                warnings.warn(
                    "The analytic elevation model only covers Metro Detroit; this route lies outside it, so flat "
                    f"terrain at {float(reference_elevation_m):.0f} m is used (road grades are zero). "
                    "Use the 'auto' or 'opentopodata' elevation source for real terrain.",
                    ElevationFallbackWarning,
                    stacklevel=3,
                )
            return np.full(len(coords), float(reference_elevation_m), dtype=float)
        elevs = np.empty(len(coords), dtype=float)
        for i, (lat, lon) in enumerate(coords):
            # Northward rise from Detroit River (~42.32) to Oakland County moraine (~42.71)
            north_frac = max(0.0, min(1.5, (lat - 42.32) / 0.39))
            west_frac = max(-0.5, min(1.5, (-83.03 - lon) / 0.30))
            base = 178.0 + 95.0 * (north_frac**1.35) + 18.0 * west_frac
            # Gentle multi-wavelength rolling topography (amplitudes kept realistic for SE Michigan)
            roll = (
                4.5 * math.sin(lat * 110.0 + lon * 45.0)
                + 2.5 * math.cos(lat * 230.0 - lon * 170.0)
            )
            elevs[i] = base + roll
        return elevs


# What this thread's latest elevation lookup used in place of real data, or None (see `Route.elevation_substitute`)
_LAST_LOOKUP = threading.local()


def reset_lookup_substitute() -> None:
    """Forget this thread's previous elevation lookup."""
    _LAST_LOOKUP.substitute = None


def lookup_substitute() -> str | None:
    """Stand-in terrain used since `reset_lookup_substitute()`: "flat", "detroit", "explicit", or None."""
    return getattr(_LAST_LOOKUP, "substitute", None)


class ElevationFallbackWarning(UserWarning):
    """Real elevation data could not be fetched and substitute terrain was used instead."""


class FlatTerrainProvider(ElevationProvider):
    """Constant-elevation terrain: zero grade everywhere, at a known altitude."""

    def __init__(self, elevation_m: float) -> None:
        self.elevation_m = float(elevation_m)

    def get_elevations(self, coords: list[tuple[float, float]]) -> np.ndarray:
        return np.full(len(coords), self.elevation_m, dtype=float)


class _NoCoverage(Exception):
    """The dataset answered but has no data for these points (try the next dataset)."""


class _ServiceUnavailable(Exception):
    """The elevation service is rate-limiting, failing, or unreachable (other datasets will not help)."""


# One request slot per host at a time: the public OpenTopoData API allows 1 request/second per client, and
# fleet pre-routing queries it from several threads at once.
_REQUEST_SLOT_LOCK = threading.Lock()
_NEXT_REQUEST_SLOT: dict[str, float] = {}

# Rough extent over which the analytic Metro Detroit terrain model is meaningful
_METRO_DETROIT_BOUNDS = (41.9, 43.1, -84.1, -82.4)  # lat_min, lat_max, lon_min, lon_max


# Most points one elevation lookup sends to the service; longer routes are sampled along their length
_MAX_QUERY_POINTS = 380
# Largest share of points a dataset may leave empty and still be used (the gaps are interpolated)
_MAX_MISSING_SHARE = 0.10


class OpenTopoDataProvider(ElevationProvider):
    """SRTM/NED elevation queries via OpenTopoData with local JSON disk caching.

    Rate limits and server errors are retried with backoff; if the service stays unavailable the provider backs
    off for `unavailable_cooldown_s` and returns substitute terrain WITHOUT caching it, emits an
    `ElevationFallbackWarning`, and counts it in `lookup_stats`. The substitute is the explicit `fallback` if one
    was given, the analytic Metro Detroit model for points in that area, and otherwise flat terrain at the
    caller's `reference_elevation_m`: Detroit terrain is never used for somewhere else.
    """

    def __init__(
        self,
        cache_dir: Path | str,
        dataset: str = "ned10m",
        base_url: str = "https://api.opentopodata.org/v1",
        timeout_s: float = 15.0,
        fallback: ElevationProvider | None = None,
        min_request_interval_s: float | None = None,
        retry_delays_s: tuple[float, ...] = (2.0, 5.0),
        unavailable_cooldown_s: float = 60.0,
    ) -> None:
        self.cache_dir = Path(cache_dir) / "elevation"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.dataset = dataset
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.fallback = fallback
        if min_request_interval_s is None:
            min_request_interval_s = 1.05 if "opentopodata.org" in self.base_url else 0.0
        self.min_request_interval_s = float(min_request_interval_s)
        self.retry_delays_s = tuple(float(d) for d in retry_delays_s)
        self.unavailable_cooldown_s = float(unavailable_cooldown_s)
        self._unavailable_until = 0.0
        self._state_lock = threading.Lock()
        self._warned: set[str] = set()
        # How each lookup was answered: disk cache, the requested dataset, another dataset (no coverage in the
        # requested one), or substitute terrain because the service was unavailable.
        self.lookup_stats: dict[str, int] = {"cached": 0, "primary": 0, "other_dataset": 0, "fallback": 0}
        self.last_failure: str = ""

    def _cache_key(self, coords: list[tuple[float, float]]) -> str:
        rounded = [(round(lat, 5), round(lon, 5)) for lat, lon in coords]
        key: dict[str, object] = {"dataset": self.dataset, "coords": rounded}
        if len(coords) > _MAX_QUERY_POINTS:
            # Long routes are sampled; files written when sampling went by node count are not reused
            key["sampling"] = "distance"
        payload = json.dumps(key, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()[:20]

    def _count(self, kind: str) -> None:
        with self._state_lock:
            self.lookup_stats[kind] = self.lookup_stats.get(kind, 0) + 1

    def _wait_for_request_slot(self) -> None:
        if self.min_request_interval_s <= 0.0:
            return
        with _REQUEST_SLOT_LOCK:
            now = time.monotonic()
            slot = max(now, _NEXT_REQUEST_SLOT.get(self.base_url, 0.0))
            _NEXT_REQUEST_SLOT[self.base_url] = slot + self.min_request_interval_s
        if slot > now:
            sleep_or_cancel(slot - now)

    def _request_batch(self, ds: str, chunk: list[tuple[float, float]]) -> list[float]:
        """Fetch one batch, retrying rate limits / server errors / network errors with backoff.

        Points without data are returned as NaN.
        """
        url = f"{self.base_url}/{ds}"
        locations = "|".join(f"{lat:.5f},{lon:.5f}" for lat, lon in chunk)
        attempt = 0
        while True:
            check_active_cancelled()
            self._wait_for_request_slot()
            reason = ""
            retry_after_s: float | None = None
            try:
                resp = requests.post(url, json={"locations": locations}, timeout=(5.0, self.timeout_s))
                if resp.status_code == 405:
                    resp = requests.get(url, params={"locations": locations}, timeout=(5.0, self.timeout_s))
                status = int(resp.status_code)
                if status == 429 or status >= 500:
                    reason = f"HTTP {status} from {ds}"
                    try:
                        retry_after_s = float((getattr(resp, "headers", None) or {}).get("Retry-After", ""))
                    except (TypeError, ValueError):
                        retry_after_s = None
                elif status >= 400:
                    raise _NoCoverage(f"HTTP {status} from {ds}")
                else:
                    raw = [r.get("elevation") for r in resp.json().get("results", [])]
                    if len(raw) != len(chunk):
                        raise _NoCoverage(f"incomplete elevation response from {ds}")
                    # A point the dataset has no value for comes back as null; the caller decides whether
                    # the gaps are few enough to fill from the neighbouring points
                    return [math.nan if v is None else float(v) for v in raw]
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as exc:
                reason = f"{type(exc).__name__} from {ds}"
            if attempt >= len(self.retry_delays_s):
                raise _ServiceUnavailable(reason)
            delay_s = self.retry_delays_s[attempt]
            if retry_after_s is not None and retry_after_s > 0.0:
                delay_s = max(delay_s, min(retry_after_s, 30.0))
            attempt += 1
            if delay_s > 0.0:
                sleep_or_cancel(delay_s)

    def _substitute_terrain(self, coords: list[tuple[float, float]], reference_elevation_m: float | None) -> np.ndarray:
        """Terrain to use when no real elevation data could be fetched (never cached)."""
        if self.fallback is not None:
            kind, described = "explicit", f"the configured fallback ({type(self.fallback).__name__})"
            elevs = self.fallback.get_elevations(coords)
        else:
            lat_min, lat_max, lon_min, lon_max = _METRO_DETROIT_BOUNDS
            if all(lat_min <= lat <= lat_max and lon_min <= lon <= lon_max for lat, lon in coords):
                kind, described = "detroit", "the built-in Metro Detroit terrain model"
                elevs = MetroDetroitTerrainProvider().get_elevations(coords)
            elif reference_elevation_m is not None:
                kind = "flat"
                described = f"flat terrain at {float(reference_elevation_m):.0f} m (road grades are zero)"
                elevs = FlatTerrainProvider(float(reference_elevation_m)).get_elevations(coords)
            else:
                raise RuntimeError(
                    f"OpenTopoData elevation lookup failed ({self.last_failure or 'service unavailable'}) and no "
                    "substitute terrain applies outside Metro Detroit; retry later, pass a fallback provider, "
                    "or give a reference elevation."
                )
        _LAST_LOOKUP.substitute = kind
        self._count("fallback")
        with self._state_lock:
            first = kind not in self._warned
            self._warned.add(kind)
        if first:
            warnings.warn(
                f"Elevation service unavailable ({self.last_failure or 'cooling down after a failure'}); "
                f"using {described}. Results are not cached and will be fetched again on a later run.",
                ElevationFallbackWarning,
                stacklevel=3,
            )
        return np.asarray(elevs, dtype=float)

    def get_elevations(
        self,
        coords: list[tuple[float, float]],
        reference_elevation_m: float | None = None,
    ) -> np.ndarray:
        if not coords:
            return np.zeros(0, dtype=float)

        cache_file = self.cache_dir / f"{self.dataset}_{self._cache_key(coords)}.json"
        data = read_json_cache(cache_file)
        if isinstance(data, dict) and isinstance(data.get("elevations"), list) and len(data["elevations"]) == len(coords):
            self._count("cached")
            return np.asarray(data["elevations"], dtype=float)

        if time.monotonic() < self._unavailable_until:
            return self._substitute_terrain(coords, reference_elevation_m)

        # OpenTopoData allows up to 100 locations/request (1 req/s public limit).
        # Sample up to 380 points across at most 4 chunked batches for crisp mountain DEM resolution.
        # Distance along the route, so a long route is sampled evenly along the road (not every k-th node,
        # which bunches the samples where nodes are dense) and the gaps are filled in by distance.
        lat_arr = np.radians(np.asarray([c[0] for c in coords], dtype=float))
        lon_arr = np.radians(np.asarray([c[1] for c in coords], dtype=float))
        step_m = 6_371_000.0 * np.hypot(np.diff(lat_arr), np.diff(lon_arr) * np.cos(0.5 * (lat_arr[1:] + lat_arr[:-1])))
        dist_m = np.concatenate([[0.0], np.cumsum(step_m)])
        if len(coords) > _MAX_QUERY_POINTS and dist_m[-1] > 0.0:
            targets = np.linspace(0.0, dist_m[-1], _MAX_QUERY_POINTS)
            right = np.clip(np.searchsorted(dist_m, targets), 1, len(coords) - 1)
            nearest = np.where(targets - dist_m[right - 1] <= dist_m[right] - targets, right - 1, right)
            idx = np.unique(np.concatenate([[0], nearest, [len(coords) - 1]]))
            query_coords = [coords[i] for i in idx]
        else:
            idx = np.arange(len(coords))
            query_coords = coords
        # Positions to interpolate over: distance where the points are spread out, node order otherwise
        # (a list of repeated points has no distance to go by)
        pos = dist_m if dist_m[-1] > 0.0 and np.all(np.diff(dist_m[idx]) > 0.0) else np.arange(len(coords), dtype=float)

        max_lat = max(abs(lat) for lat, _ in query_coords)
        datasets_to_try = [self.dataset]
        if self.dataset == "ned10m":
            # Fall back to SRTM 90m (<= 60 deg lat), then ASTER 30m (<= 83 deg, covers Canada/Yukon/Alaska), then ETOPO1
            if max_lat <= 59.5:
                datasets_to_try.append("srtm90m")
            datasets_to_try.extend(["aster30m", "etopo1"])

        batch_size = 95
        for ds in datasets_to_try:
            check_active_cancelled()
            queried_all: list[float] = []
            try:
                for b_start in range(0, len(query_coords), batch_size):
                    queried_all.extend(self._request_batch(ds, query_coords[b_start : b_start + batch_size]))
            except SimulationCancelled:
                raise
            except _ServiceUnavailable as exc:
                # Rate limit / outage: the other datasets live on the same server, and a coarser dataset must
                # not be stored in place of the one that was asked for. Back off and use substitute terrain.
                self.last_failure = str(exc)
                self._unavailable_until = time.monotonic() + self.unavailable_cooldown_s
                break
            except _NoCoverage as exc:
                # This dataset has no data here (e.g. NED outside the US): a permanent answer, try the next one
                self.last_failure = str(exc)
                continue
            except Exception as exc:
                self.last_failure = f"{type(exc).__name__} from {ds}"
                continue
            queried = np.asarray(queried_all, dtype=float)
            known = np.isfinite(queried)
            if known.sum() < max(1, math.ceil((1.0 - _MAX_MISSING_SHARE) * len(queried))):
                # Mostly empty: this dataset does not cover the route, try the next one
                self.last_failure = f"{int((~known).sum())} of {len(queried)} points have no elevation in {ds}"
                continue
            # A few gaps (a void in the DEM, a point just off the coast) are filled from the points around
            # them rather than throwing away the whole dataset for a coarser one
            elevs = np.interp(pos, pos[idx][known], queried[known])
            try:
                write_json_cache(cache_file, {"elevations": elevs.tolist(), "dataset": ds})
            except OSError:
                pass
            self._count("primary" if ds == self.dataset else "other_dataset")
            return elevs
        return self._substitute_terrain(coords, reference_elevation_m)


_MOTORWAY_CLASSES = {"motorway"}
_MAJOR_HWY_CLASSES = {"motorway_link", "trunk", "trunk_link", "primary", "primary_link"}


def compute_smoothed_grades(
    segment_lengths_m: np.ndarray,
    node_elevations_m: np.ndarray,
    max_grade_pct: float = 12.0,
    structure_flags: list[bool] | None = None,
    highway_types: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth node elevations along cumulative distance and compute per-segment grade (%).

    When `structure_flags` marks tunnel or long bridge/viaduct segments, road elevations
    across those segments are interpolated linearly between portal endpoints so surface
    DEM readings of mountain ridges above tunnels (e.g. Eisenhower Tunnel) or canyon floors
    below bridges never inject artificial grade spikes.

    Per-class AASHTO-informed grade caps (7.5% on Interstate motorways, 9.5% on trunks/ramps,
    12.0% on local roads) suppress canyon-wall DEM bleed while preserving true 6-7% passes.

    Returns (smoothed_node_elevations_m, segment_grade_pct).
    """
    n_seg = len(segment_lengths_m)
    if n_seg == 0:
        return node_elevations_m.copy(), np.zeros(0, dtype=float)

    elev = np.asarray(node_elevations_m, dtype=float).copy()
    cum_s = np.concatenate([[0.0], np.cumsum(segment_lengths_m)])
    # A missing reading must not spread: every later step (and the smoothing window) would turn NaN
    bad = ~np.isfinite(elev)
    if bad.any():
        elev = np.interp(cum_s, cum_s[~bad], elev[~bad]) if (~bad).any() else np.zeros_like(elev)

    seg_caps = np.full(n_seg, max_grade_pct, dtype=float)
    if highway_types is not None and len(highway_types) == n_seg:
        for k, hw in enumerate(highway_types):
            if hw in _MOTORWAY_CLASSES:
                seg_caps[k] = min(max_grade_pct, 7.5)
            elif hw in _MAJOR_HWY_CLASSES:
                seg_caps[k] = min(max_grade_pct, 9.5)

    # 1. Interpolate straight across tagged tunnels, bridges, and overpasses (>= 25 m)
    if structure_flags is not None and len(structure_flags) == n_seg:
        i = 0
        while i < n_seg:
            if not structure_flags[i]:
                i += 1
                continue
            j = i
            while j < n_seg and structure_flags[j]:
                j += 1
            # Contiguous structure spans segments [i..j-1], nodes [i..j]
            struct_len = float(cum_s[j] - cum_s[i])
            if struct_len >= 25.0:
                # Step outside abutment/portal cliff bleed if DEM drops/spikes steeply right at endpoints
                a_idx = i
                b_idx = j
                max_step_m = 350.0 if struct_len >= 400.0 else 90.0
                bleed_slope = 0.085 if struct_len >= 400.0 else 0.075
                while a_idx > 0 and (cum_s[i] - cum_s[a_idx - 1]) <= max_step_m:
                    seg_g = abs(elev[a_idx] - elev[a_idx - 1]) / max(float(cum_s[a_idx] - cum_s[a_idx - 1]), 1.0)
                    if seg_g > bleed_slope:
                        a_idx -= 1
                    else:
                        break
                while b_idx < n_seg and (cum_s[b_idx + 1] - cum_s[j]) <= max_step_m:
                    seg_g = abs(elev[b_idx + 1] - elev[b_idx]) / max(float(cum_s[b_idx + 1] - cum_s[b_idx]), 1.0)
                    if seg_g > bleed_slope:
                        b_idx += 1
                    else:
                        break
                s_span = max(float(cum_s[b_idx] - cum_s[a_idx]), 1.0)
                e_a, e_b = float(elev[a_idx]), float(elev[b_idx])
                for k in range(a_idx + 1, b_idx):
                    frac = (float(cum_s[k]) - float(cum_s[a_idx])) / s_span
                    elev[k] = e_a + frac * (e_b - e_a)
            i = j

    # 1b. Suppress untagged overpass/bridge DEM V-dips and short tunnel/cut DEM humps on major roads
    # Public OSRM often omits `bridge=yes` on highway overpasses and river crossings; a localized
    # steep dip-and-climb (or ridge spike-and-drop) within <= 650 m is bridged cleanly onto its chord.
    if n_seg >= 3 and highway_types is not None and len(highway_types) == n_seg:
        k_start = 0
        while k_start < n_seg - 2:
            hw0 = highway_types[k_start]
            if hw0 not in _MOTORWAY_CLASSES and hw0 not in _MAJOR_HWY_CLASSES:
                k_start += 1
                continue
            slope_thresh = 0.055 if hw0 in _MOTORWAY_CLASSES else 0.070
            g0 = (elev[k_start + 1] - elev[k_start]) / max(float(segment_lengths_m[k_start]), 1.0)
            if abs(g0) <= slope_thresh:
                k_start += 1
                continue
            # Look ahead up to 650 m for an opposing steep recovery returning near the entry chord
            sign0 = 1.0 if g0 > 0 else -1.0
            bridged_to = -1
            for k_end in range(k_start + 2, n_seg + 1):
                span_m = float(cum_s[k_end] - cum_s[k_start])
                if span_m > 650.0:
                    break
                e_a, e_b = float(elev[k_start]), float(elev[k_end])
                chord_slope = abs(e_b - e_a) / max(span_m, 1.0)
                if chord_slope > 0.045:
                    continue
                # Check peak interior deviation in the direction of initial anomaly
                max_dev = 0.0
                for m in range(k_start + 1, k_end):
                    frac = (float(cum_s[m]) - float(cum_s[k_start])) / max(span_m, 1.0)
                    dev = (float(elev[m]) - (e_a + frac * (e_b - e_a))) * sign0
                    if dev > max_dev:
                        max_dev = dev
                if max_dev >= 6.0:
                    bridged_to = k_end
                    break
            if bridged_to > k_start + 1:
                span_m = max(float(cum_s[bridged_to] - cum_s[k_start]), 1.0)
                e_a, e_b = float(elev[k_start]), float(elev[bridged_to])
                for m in range(k_start + 1, bridged_to):
                    frac = (float(cum_s[m]) - float(cum_s[k_start])) / span_m
                    elev[m] = e_a + frac * (e_b - e_a)
                k_start = bridged_to
            else:
                k_start += 1

    # 2. Clamp single-edge DEM canyon-wall outliers to per-road-class physical caps before smoothing
    for k in range(n_seg):
        max_de = (float(seg_caps[k]) / 100.0) * max(float(segment_lengths_m[k]), 1.0)
        de_k = elev[k + 1] - elev[k]
        if abs(de_k) > max_de:
            elev[k + 1] = elev[k] + math.copysign(max_de, de_k)

    # 3. Resample to uniform 50 m spacing, smooth with Savitzky-Golay, and map back to nodes
    total_s = float(cum_s[-1])
    if total_s >= 300.0:
        # About 50 m apart, and evenly spaced from the first node to the last. A fixed 50 m step stopped
        # up to 25 m short of the end, where the profile was then held flat: a 5% ramp finished at 2.5%.
        s_grid = np.linspace(0.0, total_s, max(2, int(round(total_s / 50.0)) + 1))
        e_grid = np.interp(s_grid, cum_s, elev)
        win = min(9, len(e_grid) if len(e_grid) % 2 == 1 else len(e_grid) - 1)
        if win >= 5:
            e_grid = savgol_filter(e_grid, window_length=win, polyorder=2)
            elev = np.interp(cum_s, s_grid, e_grid)

    de = np.diff(elev)
    safe_len = np.maximum(segment_lengths_m, 1.0)
    grade_pct = np.clip((de / safe_len) * 100.0, -seg_caps, seg_caps)
    # Where a grade was capped, the elevations are rebuilt from the capped grades, so the two always agree
    if np.any(np.abs(grade_pct - (de / safe_len) * 100.0) > 1e-9):
        elev = np.concatenate([[elev[0]], elev[0] + np.cumsum(grade_pct / 100.0 * safe_len)])
    return elev, grade_pct
