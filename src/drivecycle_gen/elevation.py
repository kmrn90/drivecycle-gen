"""Elevation and smoothed road-grade providers."""

from __future__ import annotations

import hashlib
import json
import math
import time
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import requests
from scipy.signal import savgol_filter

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
    """

    def get_elevations(self, coords: list[tuple[float, float]]) -> np.ndarray:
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


class OpenTopoDataProvider(ElevationProvider):
    """SRTM/NED elevation queries via OpenTopoData with local JSON disk caching."""

    def __init__(
        self,
        cache_dir: Path | str,
        dataset: str = "ned10m",
        base_url: str = "https://api.opentopodata.org/v1",
        timeout_s: float = 15.0,
        fallback: ElevationProvider | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir) / "elevation"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.dataset = dataset
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.fallback = fallback or MetroDetroitTerrainProvider()

    def _cache_key(self, coords: list[tuple[float, float]]) -> str:
        rounded = [(round(lat, 5), round(lon, 5)) for lat, lon in coords]
        payload = json.dumps({"dataset": self.dataset, "coords": rounded}, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()[:20]

    def get_elevations(self, coords: list[tuple[float, float]]) -> np.ndarray:
        if not coords:
            return np.zeros(0, dtype=float)

        cache_file = self.cache_dir / f"{self.dataset}_{self._cache_key(coords)}.json"
        if cache_file.exists():
            data = json.loads(cache_file.read_text())
            return np.asarray(data["elevations"], dtype=float)

        # OpenTopoData allows up to 100 locations/request (1 req/s public limit).
        # Sample up to 380 points across at most 4 chunked batches for crisp mountain DEM resolution.
        max_pts = 380
        if len(coords) > max_pts:
            idx = np.linspace(0, len(coords) - 1, max_pts).round().astype(int)
            idx = np.unique(idx)
            query_coords = [coords[i] for i in idx]
        else:
            idx = np.arange(len(coords))
            query_coords = coords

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
            url = f"{self.base_url}/{ds}"
            queried_all: list[float] = []
            try:
                for b_start in range(0, len(query_coords), batch_size):
                    check_active_cancelled()
                    if b_start > 0:
                        sleep_or_cancel(1.05)
                    chunk = query_coords[b_start : b_start + batch_size]
                    locations = "|".join(f"{lat:.5f},{lon:.5f}" for lat, lon in chunk)
                    resp = requests.post(url, json={"locations": locations}, timeout=(5.0, self.timeout_s))
                    if resp.status_code == 405:
                        resp = requests.get(url, params={"locations": locations}, timeout=(5.0, self.timeout_s))
                    resp.raise_for_status()
                    payload = resp.json()
                    raw = [r.get("elevation") for r in payload.get("results", [])]
                    if len(raw) != len(chunk) or any(v is None for v in raw):
                        raise ValueError(f"Incomplete elevation response from OpenTopoData ({ds})")
                    queried_all.extend(float(v) for v in raw)
                queried = np.asarray(queried_all, dtype=float)
                elevs = np.interp(np.arange(len(coords)), idx, queried)
                cache_file.write_text(json.dumps({"elevations": elevs.tolist()}))
                return elevs
            except SimulationCancelled:
                raise
            except Exception:
                continue
        return self.fallback.get_elevations(coords)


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
        step = 50.0
        s_grid = np.arange(0.0, total_s + step * 0.5, step)
        e_grid = np.interp(s_grid, cum_s, elev)
        win = min(9, len(e_grid) if len(e_grid) % 2 == 1 else len(e_grid) - 1)
        if win >= 5:
            e_grid = savgol_filter(e_grid, window_length=win, polyorder=2)
            elev = np.interp(cum_s, s_grid, e_grid)

    de = np.diff(elev)
    safe_len = np.maximum(segment_lengths_m, 1.0)
    grade_pct = np.clip((de / safe_len) * 100.0, -seg_caps, seg_caps)
    return elev, grade_pct
