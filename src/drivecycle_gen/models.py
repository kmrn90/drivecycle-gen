"""Data models for map-based drive cycle and multi-day commute generation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field, model_validator

_TRAPZ = getattr(np, "trapezoid", None) or getattr(np, "trapz")


class GeoPoint(BaseModel):
    """A real-world geographic anchor point."""

    id: str
    name: str
    lat: float
    lon: float
    location_type: Literal["home", "work", "errand", "highway_dest", "charger", "other"] = "other"
    charger_kw: float = 0.0


StopMode = Literal["auto", "pass_through", "park", "charge", "refuel", "charge_and_refuel", "hotel"]


class WaypointStop(BaseModel):
    """An intermediate route waypoint with optional per-stop dwell duration and stop mode.

    - `dwell_min == 0.0` (or `mode == "pass_through"`): acts as a seamless via-point merged
      into a single continuous drive leg with zero parked gap.
    - `dwell_min > 0.0`: inserts a parked/charging/refueling/hotel soak event between legs.
    """

    point: GeoPoint
    dwell_min: float | None = Field(default=None, ge=0.0)
    mode: StopMode = "auto"
    charger_kw: float | None = Field(default=None, ge=0.0)
    # Set by the stop planner where the next charger is far and this one is slow: the share of the battery
    # the car waits for here, beyond the usual hour at most
    charge_until: float | None = Field(default=None, ge=0.0, le=1.0)


class BottleneckZone(BaseModel):
    """A real-world traffic pinch point (interchange, merge, or dense corridor)."""

    id: str
    name: str
    lat: float
    lon: float
    radius_m: float = Field(default=1500.0, gt=0.0)
    road_classes: list[str] = Field(default_factory=lambda: ["motorway", "motorway_link", "trunk", "primary"])
    am_severity: float = Field(default=0.75, ge=0.0, le=1.0)
    pm_severity: float = Field(default=0.80, ge=0.0, le=1.0)
    midday_severity: float = Field(default=0.25, ge=0.0, le=1.0)
    # Compass bearing (deg, 0=N, 180=S) of peak AM congestion flow; PM flips +180 deg.
    # None indicates bidirectional congestion (e.g. major interchange).
    am_peak_bearing_deg: float | None = None


class RegionSpec(BaseModel):
    """Geographic region definition, anchor locations, and traffic bottlenecks."""

    name: str
    display_name: str
    north: float
    south: float
    east: float
    west: float
    anchors: dict[str, GeoPoint]
    bottlenecks: list[BottleneckZone] = Field(default_factory=list)
    default_season: str = "detroit_spring"
    reference_elevation_m: float = 190.0


class RoutingCostConfig(BaseModel):
    """Stochastic intersection signal delay and turn-penalty impedance parameters for routing.

    When `stochastic=True`, each signalized intersection and turn draws its penalty from a
    right-skewed lognormal distribution anchored to the configured mean and coefficient of
    variation (`cv`), rather than applying an identical constant penalty to every turn.
    """

    signal_delay_s: float = Field(default=15.0, ge=0.0)
    signal_left_extra_s: float = Field(default=7.0, ge=0.0)
    stop_sign_delay_s: float = Field(default=9.0, ge=0.0)
    right_turn_penalty_s: float = Field(default=5.0, ge=0.0)
    left_turn_penalty_s: float = Field(default=14.0, ge=0.0)
    uturn_penalty_s: float = Field(default=25.0, ge=0.0)
    freeway_bonus_factor: float = Field(default=0.96, gt=0.5, le=1.2)
    signal_delay_cv: float = Field(default=0.45, ge=0.0, le=1.5)
    turn_penalty_cv: float = Field(default=0.40, ge=0.0, le=1.5)
    stochastic: bool = True


class RouteSegment(BaseModel):
    """One road edge along a routed path."""

    length_m: float = Field(gt=0.0)
    speed_limit_mps: float = Field(gt=0.0)
    highway_type: str = "unclassified"
    grade_pct: float = 0.0
    start_elevation_m: float = 0.0
    end_elevation_m: float = 0.0
    has_signal: bool = False
    has_stop_sign: bool = False
    turn_angle_deg: float = 0.0
    # Signed turn angle at segment end in (-180, +180]: negative = left turn, positive = right turn
    signed_turn_deg: float = 0.0
    # Sampled routing impedance penalties at the end of this segment (seconds)
    routing_signal_penalty_s: float = 0.0
    routing_turn_penalty_s: float = 0.0
    road_name: str = ""
    # Crossroads (four or more roads meeting) per km of the route around this segment: about 3 in a suburb,
    # 5-12 in a city-centre grid. 0 where the router does not say (street-map routes carry real signal tags).
    crossroads_per_km: float = 0.0
    is_bridge: bool = False
    is_tunnel: bool = False
    start_lat: float = 0.0
    start_lon: float = 0.0
    end_lat: float = 0.0
    end_lon: float = 0.0
    # True curved polyline [(lat, lon), ...] from OSM edge geometry
    geometry: list[tuple[float, float]] = Field(default_factory=list)


class Route(BaseModel):
    """An ordered sequence of road segments between two anchors."""

    origin_id: str
    destination_id: str
    region: str
    provider: str
    total_distance_m: float
    estimated_duration_s: float
    segments: list[RouteSegment]
    # Set when the elevation service did not answer and stand-in terrain was used instead of real data:
    # "flat", "detroit" (the built-in Metro Detroit model) or "explicit" (a configured fallback provider)
    elevation_substitute: str | None = None


class DrivingStyle(BaseModel):
    """Longitudinal driving style parameters with road-class additive speed offsets."""

    name: str
    tier: Literal["calm", "moderate", "aggressive"] = "moderate"
    aggressiveness_z: float = 0.0
    # Additive free-flow speed offsets over posted limits (m/s) by road class
    freeway_offset_mps: float = 3.2   # ~+7 mph over 70 mph limit
    arterial_offset_mps: float = 2.7  # ~+6 mph over 45 mph limit
    local_offset_mps: float = 1.6     # ~+3.5 mph over 25-30 mph limit
    # The user's own cruising speed over the limit holds at any limit; a style's shrinks where the limit is high
    same_offset_at_any_limit: bool = False
    max_accel_mps2: float = 3.2
    nominal_accel_mps2: float = 2.1       # From a standstill; it falls as the car speeds up
    max_decel_mps2: float = 3.6
    nominal_decel_mps2: float = 2.25
    max_jerk_mps3: float = 2.8
    max_lat_accel_mps2: float = 2.6
    cruise_noise_std_mps: float = 0.45
    cruise_noise_tau_s: float = 8.0
    # Intelligent Driver Model (IDM) car-following parameters
    idm_headway_s: float = 1.30       # Desired time gap to lead vehicle (s)
    idm_min_gap_m: float = 2.2        # Minimum bumper-to-bumper jam spacing (m)
    # Highway overtaking / surge bursts (rate per km, speed increment m/s)
    passing_burst_prob_per_km: float = 0.10
    passing_burst_delta_mps: float = 3.6  # ~+8 mph
    # Traffic lights in the daytime: the share that stops the driver going straight on, and the wait (s) at one that does
    signal_stop_prob: float = 0.36
    stop_dwell_mean_s: float = 31.0
    stop_dwell_std_s: float = 29.5


class TrafficProfile(BaseModel):
    """Time-of-day traffic speed and congestion modifiers."""

    name: str
    arterial_speed_factor: float = 1.0
    highway_speed_factor: float = 1.0
    signal_stop_prob_mult: float = 1.0
    congestion_wave_prob: float = 0.0
    congestion_min_speed_mps: float = 6.0


class WeatherCondition(BaseModel):
    """Road-surface weather, tire-road friction, visibility speed, and traffic impact parameters."""

    name: str
    road_friction_mu: float = Field(default=0.85, gt=0.05, le=1.2)
    highway_speed_factor: float = Field(default=1.0, gt=0.3, le=1.05)
    arterial_speed_factor: float = Field(default=1.0, gt=0.3, le=1.05)
    accel_scale: float = Field(default=1.0, gt=0.2, le=1.05)
    decel_scale: float = Field(default=1.0, gt=0.2, le=1.05)
    lat_accel_scale: float = Field(default=1.0, gt=0.2, le=1.05)
    headway_mult: float = Field(default=1.0, ge=1.0, le=2.5)
    congestion_boost: float = Field(default=0.0, ge=0.0, le=0.6)
    signal_dwell_mult: float = Field(default=1.0, ge=1.0, le=1.8)
    passing_burst_scale: float = Field(default=1.0, ge=0.0, le=1.0)
    grade_traction_penalty_mps_per_pct: float = Field(default=0.0, ge=0.0, le=3.0)


VehicleSegment = Literal[
    "compact_car",
    "midsize_car",
    "large_car",
    "compact_suv",
    "midsize_suv",
    "three_row_suv",
    "minivan",
    "large_suv",
    "light_duty_truck",
]
VehicleType = Literal["bev", "phev", "hybrid", "ice"]
PlugInCadence = Literal["every_day", "every_other_day", "every_3_days", "workplace", "never"]
TrailerType = Literal["auto", "flatbed", "boat_utility", "enclosed_camper", "tall_rv"]


class VehicleSpec(BaseModel):
    """Simplified EPA road-load vehicle & energy-storage specification for range and stop planning."""

    segment: VehicleSegment = "midsize_suv"
    vehicle_type: VehicleType = "bev"
    etw_lbs: float = Field(default=4750.0, gt=1500.0, le=12000.0)
    road_load_a_lbf: float = Field(default=37.16, gt=1.0)
    road_load_b_lbf_per_mph: float = Field(default=0.2099)
    road_load_c_lbf_per_mph2: float = Field(default=0.02416, gt=0.002)
    ev_range_mi: float = Field(default=280.0, ge=0.0)
    fuel_range_mi: float = Field(default=0.0, ge=0.0)
    usable_ev_kwh: float = Field(default=0.0, ge=0.0)
    usable_fuel_gal: float = Field(default=0.0, ge=0.0)
    regen_efficiency: float = Field(default=0.78, ge=0.0, le=0.98)
    regen_power_cap_kw: float = Field(default=150.0, ge=0.0)
    regen_rolling_60s_kwh_cap: float = Field(default=0.0, ge=0.0)
    regen_soc_cutoff: float = Field(default=0.90, gt=0.0, le=1.01)
    plug_in_cadence: PlugInCadence = "every_day"
    home_charger_kw: float = Field(default=7.2, ge=0.0)
    daily_charge_target_frac: float = Field(default=0.90, gt=0.2, le=1.0)
    # Highest power the car takes at a fast charger; 0 derives it from the pack size
    max_dc_charge_kw: float = Field(default=0.0, ge=0.0, le=500.0)
    # Fast-charging plugs the car can use. "any": its own plug and an adapter, which covers CCS and NACS. In Europe
    # "ccs" is a CCS2 car that is no Tesla, and "nacs" a Tesla, which has a CCS2 socket there and can use both
    dc_plug: Literal["any", "ccs", "nacs"] = "any"
    long_trip_ev_buffer_min_mi: float = Field(default=20.0, ge=5.0)
    long_trip_ev_buffer_max_mi: float = Field(default=50.0, ge=10.0)
    long_trip_fuel_min_mi: float = Field(default=200.0, ge=50.0)
    long_trip_fuel_max_mi: float = Field(default=300.0, ge=80.0)
    # User-configurable cold & hot thermal behavior
    cold_idle_warmup_enabled: bool = True
    cold_idle_max_s: float = Field(default=120.0, ge=0.0, le=300.0)
    cold_road_load_scale: float = Field(default=1.0, ge=0.0, le=2.0)
    aux_cold_scale: float = Field(default=1.0, ge=0.0, le=40.0)
    aux_hot_scale: float = Field(default=1.0, ge=0.0, le=15.0)

    @model_validator(mode="after")
    def _populate_default_capacities(self) -> "VehicleSpec":
        """Ensure bare VehicleSpec() defaults have non-zero pack/tank capacities matching rated range."""
        if self.vehicle_type in ("bev", "phev") and self.ev_range_mi > 0.0 and self.usable_ev_kwh <= 0.0:
            # Estimate usable pack kWh from EPA road-load coefficients at 55 mph composite speed
            v_mph = 55.0
            f_n = (self.road_load_a_lbf + self.road_load_b_lbf_per_mph * v_mph + self.road_load_c_lbf_per_mph2 * v_mph * v_mph) * 4.4482216
            wh_per_mi = max(210.0, (f_n * 1609.344 / 3600.0) / 0.83 + 22.0)
            self.usable_ev_kwh = round((self.ev_range_mi * wh_per_mi) / 1000.0, 2)
        if self.vehicle_type in ("ice", "hybrid", "phev") and self.fuel_range_mi > 0.0 and self.usable_fuel_gal <= 0.0:
            eff_mpg = 38.0 if self.vehicle_type in ("hybrid", "phev") else 29.0
            self.usable_fuel_gal = round(self.fuel_range_mi / eff_mpg, 2)
        return self

    @property
    def dc_charge_limit_kw(self) -> float:
        """Power the car accepts at a fast charger: as given, or about twice the pack size per hour (50-250 kW)."""
        return self.max_dc_charge_kw or min(250.0, max(50.0, 2.0 * self.usable_ev_kwh))


class StationRecord(BaseModel):
    """A real-world refueling or EV charging station discovered along a route or corridor."""

    id: str
    name: str
    brand: str = ""
    station_type: Literal["fuel", "ev_dc_fast", "ev_l2", "combo"] = "fuel"
    lat: float
    lon: float
    power_kw: float = 0.0
    plugs: list[str] = Field(default_factory=list)
    ports: int = 0  # charging ports, 0 when not known
    lodging: bool = False  # at a hotel, inn or campground: somewhere to stay while the car charges
    # "generic" is a made-up stop, placed on the route where no real station could be looked up
    source: Literal["overpass", "curated", "generic", "afdc", "photon", "osm_list", "osm_eu", "bnetza", "irve", "bfe"] = "curated"
    detour_km: float = 0.0

    def to_geopoint(self) -> GeoPoint:
        """Convert this station into a routable GeoPoint waypoint."""
        return GeoPoint(
            id=self.id,
            name=self.name,
            lat=self.lat,
            lon=self.lon,
            location_type="charger" if self.station_type in ("ev_dc_fast", "ev_l2", "combo") else "highway_dest",
            charger_kw=self.power_kw,
        )


@dataclass
class DriveCycle:
    """Aligned drive-cycle time series ready for simulation and analysis."""

    trip_id: str
    time_s: np.ndarray
    vel_mps: np.ndarray
    accel_mps2: np.ndarray
    grade_pct: np.ndarray
    ambient_temp_c: np.ndarray
    dt_s: float
    metadata: dict[str, Any] = field(default_factory=dict)
    lat: np.ndarray | None = None
    lon: np.ndarray | None = None
    speed_limit_mps: np.ndarray | None = None
    elevation_m: np.ndarray | None = None
    plugged_in: np.ndarray | None = None
    charger_kw: np.ndarray | None = None
    refueling: np.ndarray | None = None
    wheel_power_kw: np.ndarray | None = None
    aux_power_kw: np.ndarray | None = None
    battery_temp_c: np.ndarray | None = None
    headwind_mps: np.ndarray | None = None
    crosswind_mps: np.ndarray | None = None
    est_range_mi: np.ndarray | None = None
    ev_range_rem_mi: np.ndarray | None = None
    fuel_range_rem_mi: np.ndarray | None = None
    energy_pct: np.ndarray | None = None
    route_segments_summary: list[dict[str, Any]] = field(default_factory=list)
    # 1 while the car is carried on a ferry: it moves, parked on deck and switched off, and uses no energy.
    # None on a trip with no crossing.
    on_ferry: np.ndarray | None = None

    @property
    def duration_s(self) -> float:
        return float(self.time_s[-1] - self.time_s[0]) if len(self.time_s) > 1 else 0.0

    @property
    def distance_m(self) -> float:
        if len(self.time_s) < 2:
            return 0.0
        return float(_TRAPZ(self.vel_mps, self.time_s))

    def resample(self, dt_s: float = 0.05) -> "DriveCycle":
        """Resample onto a uniform fixed time step (e.g. 0.05 s / 20 Hz) with smooth C1 PCHIP velocity upsampling."""
        if not math.isfinite(dt_s) or dt_s <= 0.0:
            raise ValueError(f"dt_s must be finite and > 0, got {dt_s!r}")
        if abs(dt_s - self.dt_s) < 1e-9:
            return self
        t0, t1 = float(self.time_s[0]), float(self.time_s[-1])
        n = int(np.floor((t1 - t0) / dt_s + 1e-9)) + 1
        t_new = t0 + np.arange(n, dtype=float) * dt_s
        if dt_s < self.dt_s - 1e-9 and len(self.time_s) >= 4 and bool(np.all(np.diff(self.time_s) > 0.0)):
            from scipy.interpolate import PchipInterpolator

            pchip_v = PchipInterpolator(self.time_s, self.vel_mps)
            v_new = np.maximum(0.0, pchip_v(t_new))
            # Preserve exact standstill zeros cleanly at start/end/dwells
            v_new = np.where(v_new < 1e-4, 0.0, v_new)
        else:
            v_new = np.maximum(0.0, np.interp(t_new, self.time_s, self.vel_mps))
        g_new = np.interp(t_new, self.time_s, self.grade_pct)
        temp_new = np.interp(t_new, self.time_s, self.ambient_temp_c)
        a_new = np.gradient(v_new, dt_s) if n > 1 else np.zeros(n, dtype=float)
        lat_new = np.interp(t_new, self.time_s, self.lat) if self.lat is not None else None
        lon_new = np.interp(t_new, self.time_s, self.lon) if self.lon is not None else None
        sl_new = np.interp(t_new, self.time_s, self.speed_limit_mps) if self.speed_limit_mps is not None else None
        elev_new = np.interp(t_new, self.time_s, self.elevation_m) if self.elevation_m is not None else None
        plug_new = np.round(np.interp(t_new, self.time_s, self.plugged_in)) if self.plugged_in is not None else None
        chg_new = np.interp(t_new, self.time_s, self.charger_kw) if self.charger_kw is not None else None
        ref_new = np.round(np.interp(t_new, self.time_s, self.refueling)) if self.refueling is not None else None
        wp_new = np.interp(t_new, self.time_s, self.wheel_power_kw) if self.wheel_power_kw is not None else None
        aux_new = np.interp(t_new, self.time_s, self.aux_power_kw) if self.aux_power_kw is not None else None
        batt_new = np.interp(t_new, self.time_s, self.battery_temp_c) if self.battery_temp_c is not None else None
        hw_new = np.interp(t_new, self.time_s, self.headwind_mps) if self.headwind_mps is not None else None
        cw_new = np.interp(t_new, self.time_s, self.crosswind_mps) if self.crosswind_mps is not None else None
        rng_new = np.interp(t_new, self.time_s, self.est_range_mi) if self.est_range_mi is not None else None
        ev_rng_new = np.interp(t_new, self.time_s, self.ev_range_rem_mi) if self.ev_range_rem_mi is not None else None
        fl_rng_new = np.interp(t_new, self.time_s, self.fuel_range_rem_mi) if self.fuel_range_rem_mi is not None else None
        en_new = np.interp(t_new, self.time_s, self.energy_pct) if self.energy_pct is not None else None
        ferry_new = np.round(np.interp(t_new, self.time_s, self.on_ferry)) if self.on_ferry is not None else None
        meta = dict(self.metadata)
        meta["resampled_from_dt_s"] = self.dt_s
        return DriveCycle(
            trip_id=self.trip_id,
            time_s=t_new,
            vel_mps=v_new,
            accel_mps2=a_new,
            grade_pct=g_new,
            ambient_temp_c=temp_new,
            dt_s=dt_s,
            metadata=meta,
            lat=lat_new,
            lon=lon_new,
            speed_limit_mps=sl_new,
            elevation_m=elev_new,
            plugged_in=plug_new,
            charger_kw=chg_new,
            refueling=ref_new,
            wheel_power_kw=wp_new,
            aux_power_kw=aux_new,
            battery_temp_c=batt_new,
            headwind_mps=hw_new,
            crosswind_mps=cw_new,
            est_range_mi=rng_new,
            ev_range_rem_mi=ev_rng_new,
            fuel_range_rem_mi=fl_rng_new,
            energy_pct=en_new,
            route_segments_summary=list(self.route_segments_summary),
            on_ferry=ferry_new,
        )

    def ferry_km_and_min(self) -> tuple[float, float]:
        """How far and how long the car is carried by ferry on this trip: (km, minutes)."""
        if self.on_ferry is None or len(self.time_s) < 2:
            return 0.0, 0.0
        aboard = self.on_ferry >= 0.5
        steps = np.diff(self.time_s)
        both = aboard[1:] & aboard[:-1]
        km = float(np.sum(0.5 * (self.vel_mps[1:] + self.vel_mps[:-1]) * steps * both)) / 1000.0
        return km, float(np.sum(steps * both)) / 60.0

    def summary_metrics(self) -> dict[str, float]:
        """Compute standard physical and drive-cycle validation metrics."""
        v = self.vel_mps
        a = self.accel_mps2
        g = self.grade_pct
        dt = self.dt_s
        dist_m = self.distance_m
        dist_km = dist_m / 1000.0
        dur_s = self.duration_s

        stopped = v < 0.25
        # Count transitions from moving to stopped
        stop_entries = int(np.sum((~stopped[:-1]) & stopped[1:])) if len(v) > 1 else 0
        # A stitched cycle steps 0.05 s while driving and 60 s while parked. Its averages are weighted by the
        # time each sample stands for; counting samples would make a week that is 98% parked look 30% idle.
        steps = np.diff(self.time_s) if len(v) > 1 else np.zeros(0)
        time_weighted = len(v) > 2 and (
            bool(self.metadata.get("variable_step")) or float(np.ptp(steps)) > 1e-6 * max(1.0, float(np.max(steps)))
        )
        if time_weighted:
            w = np.zeros(len(v), dtype=float)
            w[:-1] += 0.5 * steps
            w[1:] += 0.5 * steps
            w_sum = float(np.sum(w))

            def _mean(x: np.ndarray) -> float:
                return float(np.sum(w * x) / w_sum) if w_sum > 0.0 else 0.0

        else:

            def _mean(x: np.ndarray) -> float:
                return float(np.mean(x)) if len(x) else 0.0

        idle_share = _mean(stopped.astype(float))

        # Positive Kinetic Energy (PKE): sum(max(0, v_{i+1}^2 - v_i^2)) / distance
        if len(v) > 1 and dist_m > 1.0:
            dv2 = np.diff(v * v)
            pke = float(np.sum(np.maximum(0.0, dv2)) / dist_m)
        else:
            pke = 0.0

        # Relative Positive Acceleration (RPA): int(v * max(0, a) dt) / distance
        if len(v) > 1 and dist_m > 1.0:
            rpa = float(_TRAPZ(v * np.maximum(0.0, a), self.time_s) / dist_m)
        else:
            rpa = 0.0

        if time_weighted:
            jerk = np.diff(a) / steps
        else:
            jerk = np.diff(a) / dt if len(a) > 1 else np.zeros(1)
        return {
            "duration_s": round(dur_s, 2),
            "distance_km": round(dist_km, 3),
            "mean_speed_kph": round((dist_m / dur_s * 3.6) if dur_s > 0 else 0.0, 2),
            "max_speed_kph": round(float(np.max(v) * 3.6) if len(v) else 0.0, 2),
            "stop_count": float(stop_entries),
            "stops_per_km": round(stop_entries / dist_km if dist_km > 0.05 else 0.0, 3),
            "idle_share": round(idle_share, 4),
            "a_rms_mps2": round(float(np.sqrt(_mean(a * a))) if len(a) else 0.0, 3),
            "a_max_mps2": round(float(np.max(a)) if len(a) else 0.0, 3),
            "a_min_mps2": round(float(np.min(a)) if len(a) else 0.0, 3),
            "jerk_p99_mps3": round(float(np.percentile(np.abs(jerk), 99)) if len(jerk) else 0.0, 3),
            "pke_mps2": round(pke, 4),
            "rpa_mps2": round(rpa, 4),
            "grade_min_pct": round(float(np.min(g)) if len(g) else 0.0, 3),
            "grade_max_pct": round(float(np.max(g)) if len(g) else 0.0, 3),
            "amb_temp_mean_c": round(_mean(self.ambient_temp_c) if len(v) else 0.0, 2),
        }

    def validate(
        self,
        max_speed_mps: float = 45.0,
        max_accel_mps2: float = 6.0,
        max_decel_mps2: float = 8.0,
        max_grade_pct: float = 18.0,
        max_jerk_p99_mps3: float = 8.0,
        max_jerk_peak_mps3: float = 25.0,
        max_kinematic_err_mps: float | None = None,
    ) -> list[str]:
        """Return a list of physical validity violations (empty means valid).

        `max_kinematic_err_mps` bounds how far the integral of `accel_mps2` may drift from `vel_mps`.
        Left as None it scales with the sampling step (0.15 m/s at 20 Hz up to 4 m/s at a 2 s step),
        because a sampled acceleration reproduces velocity only to within the step.
        """
        errors: list[str] = []
        if not math.isfinite(self.dt_s) or self.dt_s <= 0.0:
            errors.append(f"dt_s must be finite and > 0, got {self.dt_s!r}")

        n = len(self.time_s)
        if not np.all(np.isfinite(self.time_s)):
            errors.append("time_s contains NaN or Inf")

        core_len_ok = True
        core_finite_ok = bool(np.all(np.isfinite(self.time_s)))
        for name, arr in [
            ("vel_mps", self.vel_mps),
            ("accel_mps2", self.accel_mps2),
            ("grade_pct", self.grade_pct),
            ("ambient_temp_c", self.ambient_temp_c),
        ]:
            if len(arr) != n:
                errors.append(f"{name} length {len(arr)} != time_s length {n}")
                core_len_ok = False
            if not np.all(np.isfinite(arr)):
                errors.append(f"{name} contains NaN or Inf")
                core_finite_ok = False

        # Validate all populated optional channels for matching length and finiteness
        for name in (
            "lat",
            "lon",
            "speed_limit_mps",
            "elevation_m",
            "plugged_in",
            "charger_kw",
            "refueling",
            "wheel_power_kw",
            "aux_power_kw",
            "battery_temp_c",
            "headwind_mps",
            "crosswind_mps",
            "est_range_mi",
            "ev_range_rem_mi",
            "fuel_range_rem_mi",
            "energy_pct",
            "on_ferry",
        ):
            opt_arr = getattr(self, name)
            if opt_arr is not None:
                if len(opt_arr) != n:
                    errors.append(f"{name} length {len(opt_arr)} != time_s length {n}")
                if not np.all(np.isfinite(opt_arr)):
                    errors.append(f"{name} contains NaN or Inf")

        if self.metadata.get("truncated"):
            errors.append("cycle was truncated before reaching destination")

        if n < 2:
            errors.append("cycle has fewer than 2 samples")
            return errors
        if not core_len_ok or not core_finite_ok:
            return errors

        dt_diffs = np.diff(self.time_s)
        if np.any(dt_diffs <= 0.0):
            errors.append("time_s is not strictly increasing")
            return errors

        if not self.metadata.get("variable_step") and math.isfinite(self.dt_s) and self.dt_s > 0.0:
            max_dt_err = float(np.max(np.abs(dt_diffs - self.dt_s)))
            if max_dt_err > max(1e-3, 0.05 * self.dt_s):
                errors.append(f"non-uniform time_s or dt_s mismatch: max |diff(time_s) - dt_s| = {max_dt_err:.4f} s")

        if float(np.min(self.vel_mps)) < -1e-6:
            errors.append(f"negative velocity detected: {float(np.min(self.vel_mps)):.3f} m/s")
        if float(np.max(self.vel_mps)) > max_speed_mps:
            errors.append(f"velocity exceeds {max_speed_mps} m/s: {float(np.max(self.vel_mps)):.2f}")
        if float(np.max(self.accel_mps2)) > max_accel_mps2:
            errors.append(f"accel exceeds {max_accel_mps2} m/s^2: {float(np.max(self.accel_mps2)):.2f}")
        if float(np.min(self.accel_mps2)) < -max_decel_mps2:
            errors.append(f"decel exceeds -{max_decel_mps2} m/s^2: {float(np.min(self.accel_mps2)):.2f}")
        if float(np.max(np.abs(self.grade_pct))) > max_grade_pct:
            errors.append(f"grade exceeds +/-{max_grade_pct}%: {float(np.max(np.abs(self.grade_pct))):.2f}%")

        # Bounded jerk check (p99 and peak)
        if n >= 3:
            jerk = np.diff(self.accel_mps2) / dt_diffs
            jerk_p99 = float(np.percentile(np.abs(jerk), 99))
            jerk_peak = float(np.max(np.abs(jerk)))
            if jerk_p99 > max_jerk_p99_mps3:
                errors.append(f"p99 jerk exceeds {max_jerk_p99_mps3} m/s^3: {jerk_p99:.2f}")
            if jerk_peak > max_jerk_peak_mps3:
                errors.append(f"peak jerk exceeds {max_jerk_peak_mps3} m/s^3: {jerk_peak:.2f}")

        # Kinematic consistency check: compare integral of accel to velocity delta
        v_from_a = self.vel_mps[0] + np.cumsum(0.5 * (self.accel_mps2[:-1] + self.accel_mps2[1:]) * dt_diffs)
        max_v_err = float(np.max(np.abs(v_from_a - self.vel_mps[1:])))
        if max_kinematic_err_mps is None:
            # Generated cycles drift by up to 1.25 m/s per second of step (measured over 3,400 fleet trips at
            # 0.1-2 s steps; it does not grow with the length of the trip). A fixed 1.5 m/s was far too loose
            # at 20 Hz and rejected valid cycles at a 2 s step; 1.2 per second rejected 1 trip in 800 at 1 s.
            max_kinematic_err_mps = min(4.0, max(0.15, 2.0 * float(np.median(dt_diffs))))
        if max_v_err > max_kinematic_err_mps:
            errors.append(
                f"kinematic mismatch between vel and accel: max error {max_v_err:.2f} m/s "
                f"(limit {max_kinematic_err_mps:.2f} m/s at this time step)"
            )
        return errors


class TripEventRecord(BaseModel):
    """Serializable trip entry in a multi-day schedule."""

    event_type: Literal["trip"] = "trip"
    event_index: int
    day_index: int
    trip_id: str
    start_time: datetime
    end_time: datetime
    duration_s: float
    distance_km: float
    cycle_files: dict[str, str] = Field(default_factory=dict)
    summary_metrics: dict[str, float] = Field(default_factory=dict)
    # Scenario ground-truth metadata (kept separate from observable time-series signals)
    ground_truth: dict[str, Any] = Field(default_factory=dict)


class SoakEventRecord(BaseModel):
    """Serializable parked, charging, or refueling stop entry in a multi-day schedule."""

    event_type: Literal["soak"] = "soak"
    event_index: int
    day_index: int
    start_time: datetime
    end_time: datetime
    duration_s: float
    stop_type: Literal["park", "charge", "refuel", "charge_and_refuel", "hotel"] = "park"
    plugged_in: bool
    charger_kw: float
    refueled: bool = False
    ambient_temp_start_c: float
    ambient_temp_end_c: float
    # Scenario ground-truth metadata (kept separate from observable time-series signals)
    ground_truth: dict[str, Any] = Field(default_factory=dict)


class ScheduleManifest(BaseModel):
    """Top-level chronological schedule manifest separating observable vs ground-truth data."""

    schema_version: str = "0.1.0"
    region: str
    seed: int
    days: int
    start_time: datetime
    dt_s: float
    grade_unit: Literal["percent", "fraction"] = "percent"
    events: list[TripEventRecord | SoakEventRecord]
    ground_truth: dict[str, Any] = Field(default_factory=dict)
