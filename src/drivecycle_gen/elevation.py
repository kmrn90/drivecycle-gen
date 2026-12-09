"""Elevation and smoothed road-grade providers."""

from __future__ import annotations

import hashlib
import json
import math
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import requests
from scipy.signal import savgol_filter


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

        # Subsample if route has many points (OpenTopoData allows up to 100 locations/request)
        max_pts = 95
        if len(coords) > max_pts:
            idx = np.linspace(0, len(coords) - 1, max_pts).round().astype(int)
            idx = np.unique(idx)
            query_coords = [coords[i] for i in idx]
        else:
            idx = np.arange(len(coords))
            query_coords = coords

        locations = "|".join(f"{lat:.5f},{lon:.5f}" for lat, lon in query_coords)
        url = f"{self.base_url}/{self.dataset}"
        try:
            resp = requests.get(url, params={"locations": locations}, timeout=self.timeout_s)
            resp.raise_for_status()
            payload = resp.json()
            raw = [r.get("elevation") for r in payload.get("results", [])]
            if len(raw) != len(query_coords) or any(v is None for v in raw):
                raise ValueError("Incomplete elevation response from OpenTopoData")
            queried = np.asarray(raw, dtype=float)
            elevs = np.interp(np.arange(len(coords)), idx, queried)
            cache_file.write_text(json.dumps({"elevations": elevs.tolist()}))
            return elevs
        except Exception:
            return self.fallback.get_elevations(coords)


def compute_smoothed_grades(
    segment_lengths_m: np.ndarray,
    node_elevations_m: np.ndarray,
    max_grade_pct: float = 12.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth node elevations along cumulative distance and compute per-segment grade (%).

    Returns (smoothed_node_elevations_m, segment_grade_pct).
    """
    n_seg = len(segment_lengths_m)
    if n_seg == 0:
        return node_elevations_m.copy(), np.zeros(0, dtype=float)

    elev = np.asarray(node_elevations_m, dtype=float).copy()
    cum_s = np.concatenate([[0.0], np.cumsum(segment_lengths_m)])

    # Resample to uniform 50 m spacing, smooth with Savitzky-Golay, and map back to nodes
    total_s = float(cum_s[-1])
    if total_s >= 300.0:
        step = 50.0
        s_grid = np.arange(0.0, total_s + step * 0.5, step)
        e_grid = np.interp(s_grid, cum_s, elev)
        win = min(11, len(e_grid) if len(e_grid) % 2 == 1 else len(e_grid) - 1)
        if win >= 5:
            e_grid = savgol_filter(e_grid, window_length=win, polyorder=2)
            elev = np.interp(cum_s, s_grid, e_grid)

    de = np.diff(elev)
    safe_len = np.maximum(segment_lengths_m, 1.0)
    grade_pct = np.clip((de / safe_len) * 100.0, -max_grade_pct, max_grade_pct)
    return elev, grade_pct
