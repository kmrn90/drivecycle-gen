"""EPA road-load vehicle segments and simplified speed/grade/HVAC energy consumption model.

Road-load target coefficients (A, B, C) and Equivalent Test Weights (ETW) are derived
directly from the public-domain U.S. EPA Model Year 2026 Test Car List Data (1,530 unique
certified vehicle configurations grouped into 9 vehicle segments).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from drivecycle_gen.models import DriveCycle, PlugInCadence, TrailerType, VehicleSegment, VehicleSpec, VehicleType

LBF_TO_N = 4.4482216
LB_TO_KG = 0.45359237
MPS_TO_MPH = 2.23693629
M_TO_MI = 1.0 / 1609.344
GASOLINE_KWH_PER_GAL = 33.7

BASE_AUX_KW = 0.30
# Minimum baseline accessory power floor (kW) per powertrain
MIN_AUX_POWER_KW: dict[VehicleType, float] = {
    "bev": 0.30,
    "ice": 0.30,
    "hybrid": 0.70,
    "phev": 0.70,
}
# Nominal peak total HVAC + accessory draw (kW) at extreme cold (-30 C) and extreme heat (+40 C)
DEFAULT_AUX_COLD_PEAK_KW: dict[VehicleType, float] = {
    "bev": 7.2,
    "phev": 5.8,
    "hybrid": 3.2,
    "ice": 0.75,
}
DEFAULT_AUX_HOT_PEAK_KW: dict[VehicleType, float] = {
    "bev": 4.2,
    "phev": 4.2,
    "hybrid": 3.8,
    "ice": 3.4,
}


def trailer_lbs_to_load_factor(trailer_weight_lbs: float, vehicle_etw_lbs: float = 4750.0) -> float:
    """Convert a physical trailer weight (lb, up to 12,000 lb) into total mass ratio relative to vehicle ETW."""
    t_lbs = max(0.0, min(12000.0, float(trailer_weight_lbs)))
    etw = max(2000.0, float(vehicle_etw_lbs))
    return round(min(3.6, 1.0 + t_lbs / etw), 3)


# SAE J2807 Table 1 standard trailer frontal area (sq ft) vs trailer weight (lb)
_SAE_J2807_WEIGHT_KNOTS_LBS = np.array([0.0, 2000.0, 5000.0, 10000.0, 12000.0], dtype=float)
_SAE_J2807_AREA_KNOTS_SQFT = np.array([0.0, 20.0, 40.0, 60.0, 75.0], dtype=float)

# Empirical aerodynamic drag-area multipliers by trailer profile relative to SAE J2807 standard box/camper
TRAILER_AERO_PROFILE_MULT: dict[TrailerType, float] = {
    "auto": 1.00,
    "flatbed": 0.50,
    "boat_utility": 0.78,
    "enclosed_camper": 1.08,
    "tall_rv": 1.28,
}


def sae_j2807_trailer_frontal_area_sqft(trailer_weight_lbs: float) -> float:
    """Return SAE J2807 Table 1 standard trailer frontal area (sq ft) for a given trailer weight (lb)."""
    w = max(0.0, min(12000.0, float(trailer_weight_lbs)))
    return round(float(np.interp(w, _SAE_J2807_WEIGHT_KNOTS_LBS, _SAE_J2807_AREA_KNOTS_SQFT)), 2)


def towing_road_load_coeffs(
    vehicle: VehicleSpec,
    trailer_weight_lbs: float = 0.0,
    trailer_type: TrailerType = "auto",
) -> dict[str, float]:
    """Compute effective EPA coastdown coefficients (A, B, C), yaw sensitivity, and 70 mph road-load ratio.

    Grounded in SAE J2807 Table 1 frontal areas and trailer tire rolling resistance (C_rr ~ 0.009):
    - Delta A (lbf) = 0.009 * trailer_weight_lbs
    - B_eff = B * (1 + 0.45 * trailer_weight_lbs / ETW)
    - Delta C (lbf/mph^2) = 0.00085 * SAE_J2807_frontal_area_sqft * trailer_profile_mult
    """
    w_t = max(0.0, min(12000.0, float(trailer_weight_lbs)))
    prof_mult = TRAILER_AERO_PROFILE_MULT.get(trailer_type, 1.00)
    base_a = float(vehicle.road_load_a_lbf)
    base_b = float(vehicle.road_load_b_lbf_per_mph)
    base_c = float(vehicle.road_load_c_lbf_per_mph2)
    base_f70 = max(1.0, base_a + base_b * 70.0 + base_c * 4900.0)

    if w_t <= 1.0:
        return {
            "a_lbf": base_a,
            "b_lbf_per_mph": base_b,
            "c_lbf_per_mph2": base_c,
            "k_yaw": 0.35,
            "frontal_area_sqft": 0.0,
            "road_load_mult_70mph": 1.0,
        }

    mass_ratio = w_t / max(2000.0, float(vehicle.etw_lbs))
    area_sqft = sae_j2807_trailer_frontal_area_sqft(w_t)
    a_eff = base_a + 0.009 * w_t
    b_eff = base_b * (1.0 + 0.45 * mass_ratio)
    c_eff = base_c + 0.00085 * area_sqft * prof_mult
    # Taller / enclosed trailers expose large lateral area to crosswinds (higher yaw drag sensitivity)
    k_yaw = 0.35 + 0.60 * min(1.3, (area_sqft / 60.0) * prof_mult)
    f70 = a_eff + b_eff * 70.0 + c_eff * 4900.0
    return {
        "a_lbf": round(a_eff, 3),
        "b_lbf_per_mph": round(b_eff, 5),
        "c_lbf_per_mph2": round(c_eff, 6),
        "k_yaw": round(k_yaw, 3),
        "frontal_area_sqft": area_sqft,
        "road_load_mult_70mph": round(f70 / base_f70, 3),
    }


@dataclass(frozen=True)
class GasolineEngineCalibration:
    """How a segment's gasoline engines differ from the base efficiency curve."""

    efficiency_scale: float  # multiplies the efficiency curve
    idle_fuel_kw: float  # fuel burned standing still, fading out with speed


# Fitted so that the gasoline cars of each segment, weighted by US sales, burn on average what EPA measured on the city
# and highway tests (scripts/validate_epa_cycles.py --sales). Idle burn mostly follows engine size.
GASOLINE_ENGINE_CALIBRATION: dict[VehicleSegment, GasolineEngineCalibration] = {
    "compact_car": GasolineEngineCalibration(1.124, 3.8),
    "midsize_car": GasolineEngineCalibration(1.051, 8.8),
    "large_car": GasolineEngineCalibration(1.107, 4.7),
    "compact_suv": GasolineEngineCalibration(1.143, 3.3),
    "midsize_suv": GasolineEngineCalibration(1.133, 9.9),
    "three_row_suv": GasolineEngineCalibration(1.107, 10.3),
    "minivan": GasolineEngineCalibration(1.067, 14.9),
    "large_suv": GasolineEngineCalibration(1.094, 17.7),
    "light_duty_truck": GasolineEngineCalibration(1.121, 16.7),
}


@dataclass(frozen=True)
class HybridCalibration:
    """How a segment's hybrids (and plug-in hybrids once their charge is used) differ from the base efficiency curve."""

    city_efficiency_scale: float  # up to 40 km/h
    highway_efficiency_scale: float  # from 90 km/h; blended in between


# Fitted like the gasoline engines, on the hybrids of each segment. Truck-based hybrids (Tundra, Sequoia, F-150) save far
# less in the city than car-based ones, which is why the larger segments have a low city figure.
HYBRID_CALIBRATION: dict[VehicleSegment, HybridCalibration] = {
    "compact_car": HybridCalibration(1.049, 1.076),
    "midsize_car": HybridCalibration(1.018, 1.076),
    "large_car": HybridCalibration(0.938, 1.033),
    "compact_suv": HybridCalibration(0.974, 1.045),
    "midsize_suv": HybridCalibration(0.790, 1.067),
    "three_row_suv": HybridCalibration(0.845, 1.052),
    "minivan": HybridCalibration(0.905, 1.098),
    "large_suv": HybridCalibration(0.650, 1.056),
    "light_duty_truck": HybridCalibration(0.729, 1.057),
}

# Truck-based hybrids have one small motor next to a large engine, so they recover far less braking energy (taken as 35%)
# than car-based ones (68%). By sales, trucks are a mix: the car-based Maverick is 40% of the segment's hybrids. An
# assumption: EPA's tests do not separate braking energy from low-speed engine efficiency.
HYBRID_REGEN_EFFICIENCY: dict[VehicleSegment, float] = {"large_suv": 0.35, "light_duty_truck": 0.48}


@dataclass(frozen=True)
class EPASegmentStats:
    """Certified MY2026 EPA road-load & test-weight summary for one vehicle segment."""

    segment: VehicleSegment
    display_name: str
    sample_count: int
    etw_lbs_median: float
    etw_lbs_std: float
    a_lbf_median: float
    a_lbf_std: float
    b_lbf_per_mph_median: float
    b_lbf_per_mph_std: float
    c_lbf_per_mph2_median: float
    c_lbf_per_mph2_std: float
    default_bev_range_mi: float
    default_phev_ev_range_mi: float
    default_fuel_range_mi: float


# Aggregated from U.S. EPA Model Year 2026 Test Car List (epa.gov, public domain)
EPA_VEHICLE_SEGMENTS: dict[VehicleSegment, EPASegmentStats] = {
    "compact_car": EPASegmentStats(
        segment="compact_car",
        display_name="Compact Car",
        sample_count=91,
        etw_lbs_median=3375.0,
        etw_lbs_std=168.0,
        a_lbf_median=29.10,
        a_lbf_std=7.21,
        b_lbf_per_mph_median=0.1069,
        b_lbf_per_mph_std=0.2235,
        c_lbf_per_mph2_median=0.01960,
        c_lbf_per_mph2_std=0.00303,
        default_bev_range_mi=270.0,
        default_phev_ev_range_mi=42.0,
        default_fuel_range_mi=380.0,
    ),
    "midsize_car": EPASegmentStats(
        segment="midsize_car",
        display_name="Midsize Car",
        sample_count=189,
        etw_lbs_median=4000.0,
        etw_lbs_std=220.0,
        a_lbf_median=39.36,
        a_lbf_std=9.61,
        b_lbf_per_mph_median=0.2284,
        b_lbf_per_mph_std=0.3006,
        c_lbf_per_mph2_median=0.01937,
        c_lbf_per_mph2_std=0.00353,
        default_bev_range_mi=310.0,
        default_phev_ev_range_mi=45.0,
        default_fuel_range_mi=420.0,
    ),
    "large_car": EPASegmentStats(
        segment="large_car",
        display_name="Large Car",
        sample_count=270,
        etw_lbs_median=5000.0,
        etw_lbs_std=542.0,
        a_lbf_median=40.66,
        a_lbf_std=12.63,
        b_lbf_per_mph_median=0.2486,
        b_lbf_per_mph_std=0.2227,
        c_lbf_per_mph2_median=0.01880,
        c_lbf_per_mph2_std=0.00394,
        default_bev_range_mi=325.0,
        default_phev_ev_range_mi=45.0,
        default_fuel_range_mi=430.0,
    ),
    "compact_suv": EPASegmentStats(
        segment="compact_suv",
        display_name="Compact SUV",
        sample_count=225,
        etw_lbs_median=3875.0,
        etw_lbs_std=423.0,
        a_lbf_median=32.11,
        a_lbf_std=7.79,
        b_lbf_per_mph_median=0.1073,
        b_lbf_per_mph_std=0.1841,
        c_lbf_per_mph2_median=0.02287,
        c_lbf_per_mph2_std=0.00364,
        default_bev_range_mi=285.0,
        default_phev_ev_range_mi=42.0,
        default_fuel_range_mi=400.0,
    ),
    "midsize_suv": EPASegmentStats(
        segment="midsize_suv",
        display_name="Midsize SUV",
        sample_count=207,
        etw_lbs_median=4750.0,
        etw_lbs_std=391.0,
        a_lbf_median=37.16,
        a_lbf_std=10.68,
        b_lbf_per_mph_median=0.2099,
        b_lbf_per_mph_std=0.2181,
        c_lbf_per_mph2_median=0.02416,
        c_lbf_per_mph2_std=0.00507,
        default_bev_range_mi=290.0,
        default_phev_ev_range_mi=40.0,
        default_fuel_range_mi=400.0,
    ),
    "three_row_suv": EPASegmentStats(
        segment="three_row_suv",
        display_name="3-Row SUV",
        sample_count=161,
        etw_lbs_median=5000.0,
        etw_lbs_std=735.0,
        a_lbf_median=38.83,
        a_lbf_std=8.22,
        b_lbf_per_mph_median=0.1922,
        b_lbf_per_mph_std=0.2100,
        c_lbf_per_mph2_median=0.02715,
        c_lbf_per_mph2_std=0.00404,
        default_bev_range_mi=285.0,
        default_phev_ev_range_mi=38.0,
        default_fuel_range_mi=410.0,
    ),
    "minivan": EPASegmentStats(
        segment="minivan",
        display_name="Minivan",
        sample_count=18,
        etw_lbs_median=5125.0,
        etw_lbs_std=475.0,
        a_lbf_median=36.95,
        a_lbf_std=4.84,
        b_lbf_per_mph_median=0.2770,
        b_lbf_per_mph_std=0.1673,
        c_lbf_per_mph2_median=0.02491,
        c_lbf_per_mph2_std=0.00205,
        default_bev_range_mi=250.0,
        default_phev_ev_range_mi=33.0,
        default_fuel_range_mi=480.0,
    ),
    "large_suv": EPASegmentStats(
        segment="large_suv",
        display_name="Large SUV",
        sample_count=229,
        etw_lbs_median=6000.0,
        etw_lbs_std=380.0,
        a_lbf_median=46.74,
        a_lbf_std=10.96,
        b_lbf_per_mph_median=0.2536,
        b_lbf_per_mph_std=0.2656,
        c_lbf_per_mph2_median=0.02956,
        c_lbf_per_mph2_std=0.00788,
        default_bev_range_mi=300.0,
        default_phev_ev_range_mi=35.0,
        default_fuel_range_mi=430.0,
    ),
    "light_duty_truck": EPASegmentStats(
        segment="light_duty_truck",
        display_name="Light-Duty Truck",
        sample_count=140,
        etw_lbs_median=5500.0,
        etw_lbs_std=906.0,
        a_lbf_median=36.21,
        a_lbf_std=10.85,
        b_lbf_per_mph_median=0.5140,
        b_lbf_per_mph_std=0.3034,
        c_lbf_per_mph2_median=0.03405,
        c_lbf_per_mph2_std=0.00591,
        default_bev_range_mi=300.0,
        default_phev_ev_range_mi=45.0,
        default_fuel_range_mi=450.0,
    ),
}


def _nominal_wh_per_mi(a_lbf: float, b_lbf_mph: float, c_lbf_mph2: float, eff: float) -> float:
    """Reference EPA 5-cycle combined (55 mph equiv + accel/HVAC) intensity (Wh/mi) for sizing storage from rated range."""
    v_mph = 55.0
    f_n = (a_lbf + b_lbf_mph * v_mph + c_lbf_mph2 * (v_mph ** 2)) * LBF_TO_N
    # Add ~18% 5-cycle urban accel/HVAC/accessory overhead above steady 55 mph flat road load
    wheel_wh_per_mi = (f_n * 1609.344 / 3600.0) * 1.18
    return wheel_wh_per_mi / max(eff, 0.15)


# A user may give the figures of one particular car instead of its segment's average. The limits lie a little beyond the
# extremes of the 1,515 cars in EPA's 2026 list: 2,750-9,000 lb, A 16-92, B -0.71-1.05, C 0.010-0.058, and 64-235 lbf at 50 mph.
TEST_WEIGHT_LBS_RANGE = (2000.0, 10000.0)
ROAD_LOAD_RANGES = {  # lowest, highest, unit, and the same in newtons and km/h
    "A": (10.0, 120.0, "lbf", 4.44822, "N"),
    "B": (-1.0, 1.5, "lbf/mph", 2.76400, "N per km/h"),
    "C": (0.005, 0.08, "lbf/mph^2", 1.71747, "N per (km/h)^2"),
}
ROAD_LOAD_AT_50_MPH_LBF_RANGE = (45.0, 300.0)
BATTERY_KWH_RANGE = (1.0, 250.0)
RATED_WH_PER_MI_RANGE = (120.0, 900.0)
PHEV_MAX_EV_RANGE_MI = 150.0


def _check_own_figures(
    test_weight_lbs: float | None, road_load_lbf: tuple[float, float, float] | None, battery_kwh: float | None
) -> None:
    """Refuse figures no car has, in words that help to find the slip (most often a wrong unit)."""

    def check(name: str, val: float, lo: float, hi: float, unit: str, si: float = 0.0, si_unit: str = "") -> None:
        if not math.isfinite(val) or not lo <= val <= hi:
            in_si, got_si = (f" ({lo * si:.4g} to {hi * si:.4g} {si_unit})", f" ({val * si:.4g} {si_unit})") if si else ("", "")
            raise ValueError(f"The {name} must be between {lo:g} and {hi:g} {unit}{in_si}, got {val:g} {unit}{got_si}.")

    if test_weight_lbs is not None:
        check("test weight", float(test_weight_lbs), *TEST_WEIGHT_LBS_RANGE, "lb", LB_TO_KG, "kg")
    if battery_kwh is not None:
        check("battery size", float(battery_kwh), *BATTERY_KWH_RANGE, "kWh")
    if road_load_lbf is None:
        return
    if len(road_load_lbf) != 3:
        raise ValueError("Road load takes three figures: A, B and C.")
    for (name, limits), val in zip(ROAD_LOAD_RANGES.items(), road_load_lbf):
        check(f"road-load figure {name}", float(val), *limits)
    a, b, c = (float(x) for x in road_load_lbf)
    at_50 = a + b * 50.0 + c * 2500.0
    lo, hi = ROAD_LOAD_AT_50_MPH_LBF_RANGE
    if not lo <= at_50 <= hi or min(a + b * v + c * v * v for v in range(0, 101, 5)) <= 0.0:
        raise ValueError(
            f"The road-load figures {a:g}, {b:g} and {c:g} make a drag of {at_50:.0f} lbf at 50 mph; cars have {lo:g} to {hi:g}. "
            "Check that all three belong to the same car and are in the right unit."
        )


def build_vehicle_spec(
    segment: VehicleSegment = "midsize_suv",
    vehicle_type: VehicleType = "bev",
    ev_range_mi: float | None = None,
    fuel_range_mi: float | None = None,
    plug_in_cadence: PlugInCadence | None = None,
    home_charger_kw: float = 7.2,
    regen_efficiency: float | None = None,
    rng: np.random.Generator | None = None,
    sample_spread: bool = False,
    cold_idle_warmup_enabled: bool = True,
    cold_idle_max_s: float = 120.0,
    cold_road_load_scale: float = 1.0,
    aux_cold_scale: float = 1.0,
    aux_hot_scale: float = 1.0,
    dc_plug: Literal["any", "ccs", "nacs"] = "any",
    test_weight_lbs: float | None = None,
    road_load_lbf: tuple[float, float, float] | None = None,
    battery_kwh: float | None = None,
) -> VehicleSpec:
    """Create a VehicleSpec backed by MY2026 EPA segment road-load & test-weight statistics.

    `test_weight_lbs`, `road_load_lbf` (EPA's target coefficients A, B and C) and `battery_kwh` (usable) replace the
    segment's average with the figures of one car. The segment still decides how efficient an engine is. A battery
    without a range gives the range, and a range without a battery the battery.
    """
    if segment not in EPA_VEHICLE_SEGMENTS:
        raise KeyError(f"Unknown vehicle segment {segment!r}. Available: {sorted(EPA_VEHICLE_SEGMENTS)}")
    st = EPA_VEHICLE_SEGMENTS[segment]

    if sample_spread:
        if rng is None:
            raise ValueError(
                "build_vehicle_spec(sample_spread=True) requires an explicit rng (np.random.Generator)."
            )
        etw = float(np.clip(rng.normal(st.etw_lbs_median, st.etw_lbs_std * 0.6), 2500.0, 9000.0))
        a = float(np.clip(rng.normal(st.a_lbf_median, st.a_lbf_std * 0.5), 14.0, 85.0))
        b = float(np.clip(rng.normal(st.b_lbf_per_mph_median, st.b_lbf_per_mph_std * 0.4), -0.2, 1.2))
        c = float(np.clip(rng.normal(st.c_lbf_per_mph2_median, st.c_lbf_per_mph2_std * 0.5), 0.011, 0.055))
    else:
        etw = st.etw_lbs_median
        a = st.a_lbf_median
        b = st.b_lbf_per_mph_median
        c = st.c_lbf_per_mph2_median

    _check_own_figures(test_weight_lbs, road_load_lbf, battery_kwh)
    if test_weight_lbs is not None:
        etw = float(test_weight_lbs)
    if road_load_lbf is not None:
        a, b, c = (float(x) for x in road_load_lbf)
    own_battery_kwh = float(battery_kwh) if battery_kwh is not None and vehicle_type in ("bev", "phev") else None
    if own_battery_kwh is not None:
        if ev_range_mi is None:
            ev_range_mi = own_battery_kwh * 1000.0 / _nominal_wh_per_mi(a, b, c, eff=0.83)
            if vehicle_type == "phev" and ev_range_mi > PHEV_MAX_EV_RANGE_MI:
                raise ValueError(
                    f"A battery of {own_battery_kwh:g} kWh would take this plug-in hybrid {ev_range_mi:.0f} miles; they go at most "
                    f"{PHEV_MAX_EV_RANGE_MI:g} miles on the battery. Enter its own battery size, or choose Battery EV."
                )
        wh_per_mi = own_battery_kwh * 1000.0 / max(float(ev_range_mi), 1e-6)
        lo, hi = RATED_WH_PER_MI_RANGE
        if not lo <= wh_per_mi <= hi:
            raise ValueError(
                f"A battery of {own_battery_kwh:g} kWh and a range of {float(ev_range_mi):.0f} miles do not fit together: that is "
                f"{wh_per_mi:.0f} Wh per mile, and electric cars use {lo:g} to {hi:g}. Leave one of the two empty."
            )

    if vehicle_type == "bev":
        ev_rng = st.default_bev_range_mi if ev_range_mi is None else float(ev_range_mi)
        fl_rng = 0.0
        cad = plug_in_cadence or "every_day"
        reg_eff = 0.78 if regen_efficiency is None else float(regen_efficiency)
        reg_cap_kw = 150.0
        reg_60s_kwh = 0.0
        reg_soc_cut = 0.90
    elif vehicle_type == "phev":
        ev_rng = st.default_phev_ev_range_mi if ev_range_mi is None else float(ev_range_mi)
        fl_rng = st.default_fuel_range_mi if fuel_range_mi is None else float(fuel_range_mi)
        cad = plug_in_cadence or "every_day"
        # Same regen efficiency as BEV + top-of-charge cutoff at >= 90% EV range
        reg_eff = 0.78 if regen_efficiency is None else float(regen_efficiency)
        reg_cap_kw = 100.0
        reg_60s_kwh = 0.0
        reg_soc_cut = 0.90
    elif vehicle_type == "hybrid":
        ev_rng = 0.0
        fl_rng = st.default_fuel_range_mi if fuel_range_mi is None else float(fuel_range_mi)
        cad = "never"
        reg_eff = HYBRID_REGEN_EFFICIENCY.get(segment, 0.68) if regen_efficiency is None else float(regen_efficiency)
        reg_cap_kw = 45.0
        reg_60s_kwh = 0.50  # Top-of-charge protection: disable regen once rolling 60 s capture hits 0.5 kWh
        reg_soc_cut = 1.01
    else:  # conventional ice
        ev_rng = 0.0
        fl_rng = st.default_fuel_range_mi if fuel_range_mi is None else float(fuel_range_mi)
        cad = "never"
        reg_eff = 0.0
        reg_cap_kw = 0.0
        reg_60s_kwh = 0.0
        reg_soc_cut = 1.01

    usable_ev_kwh = round((ev_rng * _nominal_wh_per_mi(a, b, c, eff=0.83)) / 1000.0, 2) if ev_rng > 0.0 else 0.0
    if own_battery_kwh is not None:
        usable_ev_kwh = round(own_battery_kwh, 2)
    # The tank follows from the rated range, so it uses the same engine calibration as the fuel burn
    if vehicle_type in ("hybrid", "phev"):
        # In mixed city/highway driving about 47% of the fuel is burned at city speeds
        hybrid = HYBRID_CALIBRATION[segment]
        fuel_wh_per_mi = _nominal_wh_per_mi(a, b, c, eff=0.33) * (
            0.47 / hybrid.city_efficiency_scale + 0.53 / hybrid.highway_efficiency_scale
        )
    else:
        # 0.23 already covers a 7.1 kW idle burn; in mixed city/highway driving each further kW costs 8.3 Wh/mi.
        engine = GASOLINE_ENGINE_CALIBRATION[segment]
        fuel_wh_per_mi = _nominal_wh_per_mi(a, b, c, eff=0.23 * engine.efficiency_scale) + 8.3 * (engine.idle_fuel_kw - 7.1)
    usable_fuel_gal = round((fl_rng * fuel_wh_per_mi) / (1000.0 * GASOLINE_KWH_PER_GAL), 2) if fl_rng > 0.0 else 0.0

    return VehicleSpec(
        segment=segment,
        vehicle_type=vehicle_type,
        etw_lbs=round(etw, 1),
        road_load_a_lbf=round(a, 2 if road_load_lbf is None else 4),  # a user's own figures keep their decimals
        road_load_b_lbf_per_mph=round(b, 4 if road_load_lbf is None else 6),
        road_load_c_lbf_per_mph2=round(c, 5 if road_load_lbf is None else 7),
        ev_range_mi=round(ev_rng, 1),
        fuel_range_mi=round(fl_rng, 1),
        usable_ev_kwh=usable_ev_kwh,
        usable_fuel_gal=usable_fuel_gal,
        regen_efficiency=round(reg_eff, 3),
        regen_power_cap_kw=reg_cap_kw,
        regen_rolling_60s_kwh_cap=reg_60s_kwh,
        regen_soc_cutoff=reg_soc_cut,
        plug_in_cadence=cad,
        home_charger_kw=home_charger_kw,
        # A PHEV's small pack is charged full every time; a BEV keeps the usual 90% daily limit
        daily_charge_target_frac=1.0 if vehicle_type == "phev" else 0.90,
        cold_idle_warmup_enabled=bool(cold_idle_warmup_enabled),
        cold_idle_max_s=float(np.clip(cold_idle_max_s, 0.0, 300.0)),
        cold_road_load_scale=float(np.clip(cold_road_load_scale, 0.0, 2.0)),
        aux_cold_scale=float(np.clip(aux_cold_scale, 0.0, 40.0)),
        aux_hot_scale=float(np.clip(aux_hot_scale, 0.0, 15.0)),
        dc_plug=dc_plug,
    )


def propulsion_efficiency_vs_speed(v_mps: np.ndarray, mode: VehicleType, segment: VehicleSegment = "midsize_suv") -> np.ndarray:
    """Speed-dependent drive efficiency curve for BEV/EV, Hybrid, and Conventional ICE (the last two calibrated per `segment`)."""
    v_kph = np.clip(v_mps * 3.6, 0.0, 150.0)
    if mode == "bev":
        # Electric traction: ~76% at low creep, ~86% peak 50-100 kph, ~83% at 130+ kph
        knots_v = np.array([0.0, 10.0, 35.0, 75.0, 110.0, 145.0])
        knots_e = np.array([0.75, 0.80, 0.85, 0.86, 0.84, 0.82])
        return np.interp(v_kph, knots_v, knots_e)
    if mode in ("hybrid", "phev"):
        # Atkinson hybrid: strong city/suburban (~34-37%), slight dip at high highway speeds (~30%)
        knots_v = np.array([0.0, 15.0, 45.0, 80.0, 115.0, 145.0])
        knots_e = np.array([0.30, 0.34, 0.36, 0.35, 0.32, 0.29])
        cal = HYBRID_CALIBRATION[segment]
        fuel_scale = np.interp(v_kph, [40.0, 90.0], [1.0 / cal.city_efficiency_scale, 1.0 / cal.highway_efficiency_scale])
        return np.interp(v_kph, knots_v, knots_e) / fuel_scale
    # Conventional ICE: low city efficiency (~14-25%), best at steady highway cruise (~30-32%)
    knots_v = np.array([0.0, 15.0, 40.0, 75.0, 105.0, 145.0])
    knots_e = np.array([0.13, 0.17, 0.22, 0.27, 0.29, 0.25])
    return GASOLINE_ENGINE_CALIBRATION[segment].efficiency_scale * np.interp(v_kph, knots_v, knots_e)


def cold_road_load_multiplier(
    ambient_temp_c: np.ndarray | float,
    cold_road_load_scale: float = 1.0,
) -> np.ndarray:
    """EPA cold-temperature road-load curve anchored at +10% at -7 degC and +25% max at -30 degC.

    Follows EPA 40 CFR 1066.710 cold-FTP coastdown scaling relative to 20 degC nominal,
    clamping ambient temperature at >= -30 degC.
    """
    t_eff = np.maximum(-30.0, np.asarray(ambient_temp_c, dtype=float))
    dt_cold = np.clip(20.0 - t_eff, 0.0, 50.0)
    extra = 0.00222 * dt_cold + 0.0000556 * (dt_cold ** 2)
    return 1.0 + extra * max(0.0, float(cold_road_load_scale))


_COLD_REGEN_TEMP_KNOTS = np.array([-20.0, -10.0, 0.0, 5.0, 10.0, 15.0], dtype=float)
_COLD_REGEN_SCALE_KNOTS = np.array([0.02, 0.10, 0.35, 0.65, 0.88, 1.00], dtype=float)

_COLD_DISCH_TEMP_KNOTS = np.array([-25.0, -15.0, -5.0, 5.0, 15.0], dtype=float)
_COLD_DISCH_EFF_KNOTS = np.array([0.88, 0.91, 0.95, 0.985, 1.00], dtype=float)


def cold_regen_power_scale(pack_temp_c: float) -> float:
    """Lithium-ion cold-pack regenerative braking acceptance factor in [0.02, 1.0].

    Protects cold-soaked cells against lithium plating below ~15 degC:
    100% at >= 15 C, 65% at 5 C, 35% at 0 C, 10% at -10 C, and 2% at <= -20 C.
    """
    return float(np.interp(float(pack_temp_c), _COLD_REGEN_TEMP_KNOTS, _COLD_REGEN_SCALE_KNOTS))


def cold_pack_discharge_eff_factor(pack_temp_c: float) -> float:
    """Cold-battery internal resistance discharge efficiency factor in [0.88, 1.0]."""
    return float(np.interp(float(pack_temp_c), _COLD_DISCH_TEMP_KNOTS, _COLD_DISCH_EFF_KNOTS))


# Thermal time constant (minutes) of a parked pack relaxing toward ambient, by powertrain
PACK_SOAK_TAU_MIN: dict[str, float] = {"bev": 390.0, "phev": 240.0, "hybrid": 120.0, "ice": 60.0}

# While driving: heat capacity (kJ/K), and heat lost to the air at rest (kW/K) and per m/s of speed
_PACK_HEAT_CAPACITY = {"bev": 340.0, "phev": 125.0, "hybrid": 48.0, "ice": 30.0}
_PACK_LOSS_BASE = {"bev": 0.015, "phev": 0.009, "hybrid": 0.007, "ice": 0.008}
_PACK_LOSS_PER_MPS = {"bev": 0.00045, "phev": 0.00030, "hybrid": 0.00025, "ice": 0.00025}


def pack_cooling_per_s(vel_mps: np.ndarray, vehicle_type: VehicleType) -> np.ndarray:
    """How fast (1/s) a difference in battery temperature fades while driving at a speed."""
    loss = _PACK_LOSS_BASE[vehicle_type] + _PACK_LOSS_PER_MPS[vehicle_type] * np.asarray(vel_mps, dtype=float)
    return loss / _PACK_HEAT_CAPACITY[vehicle_type]


def soak_battery_pack_temp_c(
    prev_pack_temp_c: float | None,
    ambient_temp_c: float,
    soak_min: float,
    vehicle_type: VehicleType,
    *,
    plugged_in: bool = False,
    charger_kw: float = 0.0,
) -> float:
    """Evolve lumped battery pack temperature (degC) across a parked or charging soak.

    - Unplugged soaks decay exponentially toward `ambient_temp_c` using a powertrain-sized
      thermal time constant (~6.5 hr BEV, ~4.0 hr PHEV, ~2.0 hr HEV).
    - Plugged-in L2 / DCFC sessions warm cold packs via grid preconditioning and charge
      self-heating, preserving regen acceptance on winter departures.
    """
    t_amb = max(-30.0, float(ambient_temp_c))
    s_min = max(0.0, float(soak_min))
    tau_min = PACK_SOAK_TAU_MIN.get(vehicle_type, 240.0)
    t0 = t_amb if prev_pack_temp_c is None else float(prev_pack_temp_c)

    if s_min <= 0.0:
        return round(t0, 2)

    if vehicle_type == "ice":
        return round(t_amb + (t0 - t_amb) * math.exp(-s_min / tau_min), 2)

    t_unplug = t_amb + (t0 - t_amb) * math.exp(-s_min / tau_min)
    if plugged_in and vehicle_type in ("bev", "phev"):
        if charger_kw >= 30.0:
            # DC fast charging warms pack actively toward ~26 C (capped at 36 C in hot climates)
            target = min(36.0, max(26.0, t_amb + 4.0))
            warm_tau = 22.0
            t_chg = target + (t0 - target) * math.exp(-s_min / warm_tau)
            return round(max(t_unplug, t_chg) if t_amb < target else min(max(38.0, t_amb + 2.0), t_chg), 2)
        if t_amb < 12.0:
            # Overnight / L2 grid preconditioning & charge self-heating keeps pack near 12-16 C
            target = 15.0 if charger_kw >= 6.0 else 11.0
            warm_tau = 75.0
            t_pre = target + (t_unplug - target) * math.exp(-s_min / warm_tau)
            return round(max(t_unplug, t_pre), 2)
    return round(t_unplug, 2)


def hvac_aux_power_kw(
    ambient_temp_c: np.ndarray,
    electric_cabin_heat: bool | None = None,
    *,
    vehicle_type: VehicleType | None = None,
    elapsed_s: np.ndarray | None = None,
    soak_cold_frac: float = 1.0,
    solar_w_m2: float = 0.0,
    grade_load_factor: float = 1.0,
    cold_scale: float = 1.0,
    hot_scale: float = 1.0,
) -> np.ndarray:
    """Time-varying cabin HVAC & thermal-management accessory power (kW).

    - Cold (<= 5 degC active heating, clamped >= -30 degC): starts high after a cold soak and decays
      over several minutes to a lower steady-state draw, ordered Conv (ICE) < HEV < PHEV < BEV while heating.
      In mild temperatures (> 5 degC), draw tapers smoothly down to each powertrain's minimum aux floor
      (0.7 kW for HEV/PHEV vs 0.3 kW for ICE/BEV), so between about 5 and 12 degC that order does not
      hold: a hybrid's floor can sit above a BEV's tapering heater.
    - Moderate hot (24-35 degC): initial pull-down levels out to a moderate steady AC draw.
    - Extreme heat (> 35 degC): AC compressor, fans, pumps, and battery chiller stay continuously high.
    """
    t_eff = np.maximum(-30.0, np.asarray(ambient_temp_c, dtype=float))
    if elapsed_s is None:
        el_s = np.full_like(t_eff, 600.0, dtype=float)
    else:
        el_s = np.maximum(0.0, np.asarray(elapsed_s, dtype=float))

    if vehicle_type is None:
        vtype: VehicleType = "ice" if electric_cabin_heat is False else "bev"
    else:
        vtype = vehicle_type

    min_kw = MIN_AUX_POWER_KW.get(vtype, BASE_AUX_KW)
    base_kw = np.full_like(t_eff, min_kw, dtype=float)
    soak_f = float(np.clip(soak_cold_frac, 0.0, 1.0))

    # --- Cold cabin heating & battery/drivetrain thermal conditioning ---
    # Strictly ordered: ice < hybrid < phev < bev (both peak and steady-state)
    cold_sev = np.clip((12.0 - t_eff) / 42.0, 0.0, 1.0)
    cold_ramp = np.clip((12.0 - t_eff) / 7.0, 0.0, 1.0)
    if vtype == "bev":
        peak_c = 2.90 + 4.00 * cold_sev    # ~4.3 kW @ 0 C, ~5.0 kW @ -7 C, ~7.2 kW total @ -30 C
        steady_c = 1.05 + 1.25 * cold_sev  # ~1.7 kW total @ 0 C, ~2.6 kW total @ -30 C
        tau_c = 270.0
    elif vtype == "phev":
        peak_c = 2.00 + 3.10 * cold_sev    # ~3.6 kW total @ 0 C, ~5.8 kW total @ -30 C
        steady_c = 0.45 + 0.90 * cold_sev  # ~1.4 kW total @ 0 C, ~2.05 kW total @ -30 C
        tau_c = 240.0
    elif vtype == "hybrid":
        peak_c = 0.90 + 1.60 * cold_sev    # ~2.05 kW total @ 0 C, ~3.2 kW total @ -30 C
        steady_c = 0.20 + 0.50 * cold_sev  # ~1.04 kW total @ 0 C, ~1.40 kW total @ -30 C
        tau_c = 180.0
    else:  # conventional ice: waste heat warms cabin; minimal electrical blower/defrost load
        peak_c = 0.15 + 0.30 * cold_sev    # ~0.54 kW total @ 0 C, ~0.75 kW total @ -30 C
        steady_c = 0.05 + 0.20 * cold_sev  # ~0.41 kW total @ 0 C, ~0.55 kW total @ -30 C
        tau_c = 120.0

    decay_c = np.exp(-el_s / tau_c) * soak_f
    heat_kw = cold_ramp * (steady_c + (peak_c - steady_c) * decay_c) * max(0.0, float(cold_scale))

    # --- Hot climate A/C compressor, condenser fans, coolant pumps & battery chiller ---
    sol_boost = 1.0 + 0.20 * float(np.clip(solar_w_m2 / 900.0, 0.0, 1.0))
    mod_hot = np.clip((t_eff - 24.0) / 11.0, 0.0, 1.0)    # 24..35 C: pull-down then levels out
    ext_hot = np.clip((t_eff - 35.0) / 10.0, 0.0, 1.0)    # > 35 C: sustained high cooling load
    hot_ramp = np.clip((t_eff - 23.0) / 4.0, 0.0, 1.0)

    peak_h = (1.65 * mod_hot + 1.85 * ext_hot + 0.85 * hot_ramp) * sol_boost
    steady_h = (1.15 * mod_hot + 2.05 * ext_hot + 0.20 * hot_ramp) * sol_boost
    # Moderate hot (28-35 C) decays in ~5 min and levels out; extreme heat (> 35 C) decays very slowly & stays high
    tau_h = 300.0 + 1200.0 * ext_hot
    decay_h = np.exp(-el_s / tau_h) * soak_f
    tow_excess = max(0.0, float(grade_load_factor) - 1.0)
    tow_fan_kw = 0.85 * min(1.0, tow_excess) * np.clip((t_eff - 26.0) / 12.0, 0.0, 1.0)
    pt_hot_mult = 1.0 if vtype in ("bev", "phev") else (0.90 if vtype == "hybrid" else 0.80)
    ac_kw = (steady_h + np.maximum(0.0, peak_h - steady_h) * decay_h + tow_fan_kw) * pt_hot_mult * max(0.0, float(hot_scale))

    return np.round(np.maximum(min_kw, base_kw + heat_kw + ac_kw), 3)


def estimate_cycle_energy(
    cycle: DriveCycle,
    vehicle: VehicleSpec,
    init_ev_frac: float = 1.0,
    init_fuel_frac: float = 1.0,
    grade_load_factor: float = 1.0,
    soak_cold_frac: float = 1.0,
    solar_w_m2: float = 0.0,
    trailer_weight_lbs: float | None = None,
    trailer_type: TrailerType = "auto",
    init_pack_temp_c: float | None = None,
    prior_plugged_in: bool = False,
) -> dict[str, Any]:
    """Compute instantaneous road-load power, dynamic HVAC/aux power, regen, and remaining range along `cycle`.

    - Uses MY2026 EPA coastdown road-load coefficients (A, B, C) & ETW with EPA cold-temp scaling
      (+10% at -7 degC up to +25% at -30 degC), altitude air density, SAE J2807 trailer scaling,
      and headwind / tailwind / crosswind yaw aerodynamics.
    - BEV & PHEV share identical regen efficiency and disable regen when `ev_frac >= 0.90` (top-of-charge).
    - Hybrid applies both a regen power cap (45 kW) and a rolling 60-second regen energy cap (0.5 kWh).
    - Conventional ICE gets zero regenerative braking and includes idle fuel burn when stopped.
    - On a ferry (`cycle.on_ferry`) the car is carried, parked on deck and switched off: no energy is used,
      and the crossing does not count as distance driven in Wh/mi or mpg.
    """
    t = cycle.time_s
    v = cycle.vel_mps
    a = cycle.accel_mps2
    ferry = (cycle.on_ferry >= 0.5) if cycle.on_ferry is not None else None
    if ferry is not None and not bool(np.any(ferry)):
        ferry = None
    if ferry is not None:
        # To the energy model the car stands still for the crossing: the boat does the moving
        v = np.where(ferry, 0.0, v)
        a = np.where(ferry, 0.0, a)
    g_pct = cycle.grade_pct
    amb_c = np.maximum(-30.0, cycle.ambient_temp_c)
    elev_m = cycle.elevation_m if cycle.elevation_m is not None else np.full_like(t, 200.0)
    hw_mps = cycle.headwind_mps if cycle.headwind_mps is not None else np.zeros_like(t)
    cw_mps = cycle.crosswind_mps if cycle.crosswind_mps is not None else np.zeros_like(t)
    n = len(t)
    dt_arr = np.diff(t, prepend=t[0])
    if n > 1:
        dt_arr[0] = dt_arr[1]
    elapsed_s = t - t[0] if n else np.zeros(0, dtype=float)

    explicit_tow_lbs = max(0.0, float(trailer_weight_lbs)) if trailer_weight_lbs is not None else 0.0
    lf_tow_lbs = max(0.0, (max(1.0, float(grade_load_factor)) - 1.0) * float(vehicle.etw_lbs))
    eff_trailer_lbs = min(12000.0, max(explicit_tow_lbs, lf_tow_lbs))
    eff_load_factor = max(1.0, float(grade_load_factor), 1.0 + eff_trailer_lbs / max(2000.0, float(vehicle.etw_lbs)))
    rl_coeffs = towing_road_load_coeffs(vehicle, trailer_weight_lbs=eff_trailer_lbs, trailer_type=trailer_type)
    # Rotational inertia factor (1.04) applies to linear acceleration only, not gravity
    mass_kg = (vehicle.etw_lbs + eff_trailer_lbs) * LB_TO_KG
    a_lbf = rl_coeffs["a_lbf"]
    b_lbf_mph = rl_coeffs["b_lbf_per_mph"]
    c_lbf_mph2 = rl_coeffs["c_lbf_per_mph2"]
    k_yaw = rl_coeffs["k_yaw"]

    # EPA cold road-load multiplier (+10% at -7 C, +25% max at -30 C) + altitude air-density factor
    cold_rl_mult = cold_road_load_multiplier(amb_c, cold_road_load_scale=vehicle.cold_road_load_scale)
    alt_rho_ratio = np.exp(-np.maximum(0.0, elev_m) / 8500.0) * (293.15 / np.maximum(293.15, amb_c + 273.15))

    # Relative airspeed (headwind > 0 opposes motion, tailwind < 0 assists) + crosswind yaw drag penalty
    v_mph = v * MPS_TO_MPH
    v_air_along_mps = v + hw_mps
    v_rel_mps = np.hypot(v_air_along_mps, cw_mps)
    sin2_beta = np.where(v_rel_mps > 0.5, (cw_mps / np.maximum(v_rel_mps, 0.5)) ** 2, 0.0)
    yaw_mult = 1.0 + k_yaw * sin2_beta
    v_rel_mph = v_rel_mps * MPS_TO_MPH
    v_along_mph = v_air_along_mps * MPS_TO_MPH

    moving = v > 0.05
    f_roll_lbf = np.where(moving, (a_lbf + b_lbf_mph * v_mph) * cold_rl_mult, 0.0)
    f_aero_lbf = np.where(moving, c_lbf_mph2 * alt_rho_ratio * v_rel_mph * v_along_mph * yaw_mult * cold_rl_mult, 0.0)
    f_road_lbf = f_roll_lbf + f_aero_lbf
    f_road_n = f_road_lbf * LBF_TO_N
    sin_theta = np.sin(np.arctan(g_pct / 100.0))
    f_wheel_n = f_road_n + mass_kg * (9.81 * sin_theta + 1.04 * a)
    p_wheel_kw = (f_wheel_n * v) / 1000.0

    # Precompute efficiency and dynamic powertrain-specific HVAC / accessory power arrays
    ev_eff_arr = propulsion_efficiency_vs_speed(v, "bev")
    hyb_eff_arr = propulsion_efficiency_vs_speed(v, "hybrid", vehicle.segment)
    ice_eff_arr = propulsion_efficiency_vs_speed(v, "ice", vehicle.segment)
    ice_idle_kw = GASOLINE_ENGINE_CALIBRATION[vehicle.segment].idle_fuel_kw
    aux_kw_arr = hvac_aux_power_kw(
        amb_c,
        vehicle_type=vehicle.vehicle_type,
        elapsed_s=elapsed_s,
        soak_cold_frac=soak_cold_frac,
        solar_w_m2=solar_w_m2,
        grade_load_factor=eff_load_factor,
        cold_scale=vehicle.aux_cold_scale,
        hot_scale=vehicle.aux_hot_scale,
    )

    # Integrate energy state chronologically (fast step loop at ~1 s stride or native dt)
    ev_cap_kwh = max(0.0, vehicle.usable_ev_kwh)
    fuel_cap_kwh = max(0.0, vehicle.usable_fuel_gal * GASOLINE_KWH_PER_GAL)
    ev_rem_kwh = ev_cap_kwh * float(np.clip(init_ev_frac, 0.0, 1.0))
    fuel_rem_kwh = fuel_cap_kwh * float(np.clip(init_fuel_frac, 0.0, 1.0))

    ev_frac_arr = np.zeros(n, dtype=float)
    fuel_frac_arr = np.zeros(n, dtype=float)
    ev_range_arr = np.zeros(n, dtype=float)
    fuel_range_arr = np.zeros(n, dtype=float)
    est_range_arr = np.zeros(n, dtype=float)
    pack_temp_arr = np.zeros(n, dtype=float)

    # Rolling 60-second regen energy buffer for Hybrid top-of-charge protection (exact window at any dt)
    dt_med = float(np.median(dt_arr[1:])) if n > 1 else max(float(cycle.dt_s), 1e-4)
    win_steps = max(1, int(round(60.0 / max(dt_med, 1e-4))))
    regen_hist = np.zeros(win_steps, dtype=float)
    hist_ptr = 0
    rolling_60s_kwh = 0.0
    hybrid_buf_kwh = 0.0  # Net recovered energy available to offset hybrid fuel propulsion

    total_ev_used_kwh = 0.0
    total_fuel_used_kwh = 0.0
    total_regen_kwh = 0.0
    ev_regen_kwh = 0.0
    regen_capped_s = 0.0
    cold_regen_derated_s = 0.0
    ev_dist_m = 0.0
    fuel_dist_m = 0.0
    energy_depleted = False
    depleted_idx: int | None = None
    depleted_dist_m = 0.0
    depleted_time_s = 0.0
    shortfall_ev_kwh = 0.0
    shortfall_fuel_kwh = 0.0

    nom_ev_wh_mi = (ev_cap_kwh * 1000.0 / vehicle.ev_range_mi) if (ev_cap_kwh > 0.0 and vehicle.ev_range_mi > 0.0) else 320.0
    nom_fl_wh_mi = (fuel_cap_kwh * 1000.0 / vehicle.fuel_range_mi) if (fuel_cap_kwh > 0.0 and vehicle.fuel_range_mi > 0.0) else 1050.0

    vtype = vehicle.vehicle_type
    reg_eff = vehicle.regen_efficiency
    reg_cap_kw = vehicle.regen_power_cap_kw
    if ferry is not None:
        aux_kw_arr = np.where(ferry, 0.0, aux_kw_arr)  # heating, cooling and electronics are off on deck
    reg_60s_cap = vehicle.regen_rolling_60s_kwh_cap
    reg_soc_cut = vehicle.regen_soc_cutoff
    min_aux_kw = MIN_AUX_POWER_KW.get(vtype, BASE_AUX_KW)

    # Lumped battery pack thermal state (tracks cold soak, plugged-in preconditioning, and in-drive self-heating)
    t_amb0 = float(amb_c[0]) if n else 20.0
    if init_pack_temp_c is not None:
        pack_t = float(init_pack_temp_c)
    else:
        est_soak_min = max(15.0, float(soak_cold_frac) * 480.0)
        pack_t = soak_battery_pack_temp_c(
            None,
            t_amb0,
            soak_min=est_soak_min,
            vehicle_type=vtype,
            plugged_in=prior_plugged_in,
            charger_kw=vehicle.home_charger_kw if prior_plugged_in else 0.0,
        )
    pack_temp_start = pack_t
    c_th_kj_k = _PACK_HEAT_CAPACITY[vtype]
    ua_base_kw_k = _PACK_LOSS_BASE[vtype]
    ua_v_kw_k = _PACK_LOSS_PER_MPS[vtype]

    for i in range(n):
        dt_i = float(dt_arr[i])
        dt_h = dt_i / 3600.0
        vi = float(v[i])
        pw = float(p_wheel_kw[i])
        amb_i = float(amb_c[i])
        aux_i = float(aux_kw_arr[i])
        pack_temp_arr[i] = pack_t

        ev_frac = (ev_rem_kwh / ev_cap_kwh) if ev_cap_kwh > 1e-6 else 0.0
        fl_frac = (fuel_rem_kwh / fuel_cap_kwh) if fuel_cap_kwh > 1e-6 else 0.0

        # Cold-battery regen power derating & internal-resistance discharge efficiency factor
        cold_reg_scale = cold_regen_power_scale(pack_t) if vtype in ("bev", "phev", "hybrid") else 1.0
        cold_dis_eff = cold_pack_discharge_eff_factor(pack_t) if vtype in ("bev", "phev") else 1.0
        eff_reg_cap_kw = reg_cap_kw * cold_reg_scale

        # Compute regen credit at this step
        regen_kwh_step = 0.0
        batt_kw_step = 0.0
        if pw < -0.2 and vi > 1.4 and reg_eff > 0.0:
            uncapped_reg_kw = min((-pw) * reg_eff, reg_cap_kw)
            raw_regen_kw = min(uncapped_reg_kw, eff_reg_cap_kw)
            if cold_reg_scale < 0.99 and uncapped_reg_kw > eff_reg_cap_kw + 0.2:
                cold_regen_derated_s += dt_i
            if vtype in ("bev", "phev") and ev_cap_kwh > 0.0:
                # BEV & PHEV share full HV pack regen acceptance (even if PHEV started CS at 0% EV);
                # top-of-charge protection disables regen when >= 90% full.
                if ev_frac >= reg_soc_cut:
                    regen_capped_s += dt_i
                else:
                    regen_kwh_step = min(raw_regen_kw * dt_h, max(0.0, ev_cap_kwh - ev_rem_kwh))
                    ev_rem_kwh = min(ev_cap_kwh, ev_rem_kwh + regen_kwh_step)
                    ev_regen_kwh += regen_kwh_step
                    total_regen_kwh += regen_kwh_step
                    batt_kw_step = raw_regen_kw
            elif vtype == "hybrid":
                # Hybrid rolling 60-second 0.5 kWh regen energy cap + 0.75 kWh hybrid buffer ceiling
                if (reg_60s_cap > 0.0 and rolling_60s_kwh >= reg_60s_cap) or hybrid_buf_kwh >= 0.75 - 1e-9:
                    regen_capped_s += dt_i
                else:
                    cand_kwh = raw_regen_kw * dt_h
                    if reg_60s_cap > 0.0:
                        cand_kwh = min(cand_kwh, max(0.0, reg_60s_cap - rolling_60s_kwh))
                    actual_buf_add = min(cand_kwh, max(0.0, 0.75 - hybrid_buf_kwh))
                    if actual_buf_add < cand_kwh - 1e-9:
                        regen_capped_s += dt_i
                    regen_kwh_step = actual_buf_add
                    hybrid_buf_kwh += actual_buf_add
                    total_regen_kwh += actual_buf_add
                    batt_kw_step = raw_regen_kw if actual_buf_add > 0.0 else 0.0

        # Update rolling 60 s regen energy window
        if reg_60s_cap > 0.0:
            rolling_60s_kwh += regen_kwh_step - regen_hist[hist_ptr]
            if rolling_60s_kwh < 0.0:
                rolling_60s_kwh = 0.0
            regen_hist[hist_ptr] = regen_kwh_step
            hist_ptr = (hist_ptr + 1) % win_steps

        # Propulsion + auxiliary draw (bounded by available energy; tracks depletion shortfall explicitly)
        step_dist_m = vi * dt_i
        if vtype == "bev" or (vtype == "phev" and ev_rem_kwh > 0.0):
            eff_ev_i = max(0.55, float(ev_eff_arr[i]) * cold_dis_eff)
            prop_kw = (max(0.0, pw) / eff_ev_i) + aux_i
            step_kwh = prop_kw * dt_h
            actual_ev_kwh = min(ev_rem_kwh, step_kwh)
            ev_rem_kwh = max(0.0, ev_rem_kwh - actual_ev_kwh)
            total_ev_used_kwh += actual_ev_kwh
            ev_dist_m += step_dist_m
            batt_kw_step = max(batt_kw_step, prop_kw if actual_ev_kwh > 0.0 else 0.0)
            if vtype == "bev" and ev_cap_kwh > 0.0 and (step_kwh > actual_ev_kwh + 1e-9 or (ev_rem_kwh <= 1e-9 and step_kwh > 0.0)):
                shortfall_ev_kwh += max(0.0, step_kwh - actual_ev_kwh)
                if not energy_depleted:
                    energy_depleted = True
                    depleted_idx = i
                depleted_dist_m += step_dist_m
                depleted_time_s += dt_i
        elif vtype in ("hybrid", "phev"):
            # Hybrid / PHEV-CS propulsion draws from regen buffer first before burning fuel
            wheel_kwh = max(0.0, pw) * dt_h
            if hybrid_buf_kwh > 0.0 and wheel_kwh > 0.0:
                assist = min(hybrid_buf_kwh * 0.85, wheel_kwh)
                hybrid_buf_kwh = max(0.0, hybrid_buf_kwh - assist / 0.85)
                wheel_kwh -= assist
                batt_kw_step = max(batt_kw_step, assist / max(dt_h, 1e-6))
            fuel_kwh = (wheel_kwh / float(hyb_eff_arr[i])) + (aux_i / float(hyb_eff_arr[i])) * dt_h
            actual_fuel_kwh = min(fuel_rem_kwh, fuel_kwh)
            fuel_rem_kwh = max(0.0, fuel_rem_kwh - actual_fuel_kwh)
            total_fuel_used_kwh += actual_fuel_kwh
            fuel_dist_m += step_dist_m
            if fuel_cap_kwh > 0.0 and (fuel_kwh > actual_fuel_kwh + 1e-9 or (fuel_rem_kwh <= 1e-9 and fuel_kwh > 0.0)):
                shortfall_fuel_kwh += max(0.0, fuel_kwh - actual_fuel_kwh)
                if not energy_depleted:
                    energy_depleted = True
                    depleted_idx = i
                depleted_dist_m += step_dist_m
                depleted_time_s += dt_i
        else:
            # Conventional ICE: smooth low-speed idle/parasitic fuel burn (full at standstill, fading smoothly over creep)
            idle_kw = 0.0 if (ferry is not None and ferry[i]) else ice_idle_kw * math.exp(-vi / 3.5)
            prop_kw = (max(0.0, pw) / float(ice_eff_arr[i])) + (aux_i / max(0.20, float(ice_eff_arr[i]))) + idle_kw
            fuel_kwh = prop_kw * dt_h
            actual_fuel_kwh = min(fuel_rem_kwh, fuel_kwh)
            fuel_rem_kwh = max(0.0, fuel_rem_kwh - actual_fuel_kwh)
            total_fuel_used_kwh += actual_fuel_kwh
            fuel_dist_m += step_dist_m
            if fuel_cap_kwh > 0.0 and (fuel_kwh > actual_fuel_kwh + 1e-9 or (fuel_rem_kwh <= 1e-9 and fuel_kwh > 0.0)):
                shortfall_fuel_kwh += max(0.0, fuel_kwh - actual_fuel_kwh)
                if not energy_depleted:
                    energy_depleted = True
                    depleted_idx = i
                depleted_dist_m += step_dist_m
                depleted_time_s += dt_i

        # Advance lumped battery pack temperature (ohmic I^2R + cold pack heater - ambient loss - hot chiller)
        if vtype in ("bev", "phev", "hybrid"):
            r_cold_mult = 1.0 + 0.032 * max(0.0, 20.0 - pack_t)
            q_ohmic_kw = min(6.5, 0.045 * batt_kw_step * r_cold_mult)
            q_heater_kw = 0.0
            if vtype in ("bev", "phev") and pack_t < 12.0 and amb_i < 12.0:
                q_heater_kw = min(3.2, 0.42 * max(0.0, aux_i - min_aux_kw) * min(1.0, (12.0 - pack_t) / 8.0))
            elif vtype == "hybrid" and pack_t < 12.0 and amb_i < 12.0:
                # Cabin return air warms the compact hybrid pack gradually
                q_heater_kw = min(0.8, 0.35 * max(0.0, 12.0 - pack_t) / 12.0)
            q_loss_kw = (ua_base_kw_k + ua_v_kw_k * vi) * (pack_t - amb_i)
            q_chill_kw = max(0.0, (pack_t - 33.0) * 0.45) if pack_t > 33.0 else 0.0
            pack_hi = max(45.0, amb_i + 6.0)
            pack_t = float(np.clip(pack_t + ((q_ohmic_kw + q_heater_kw - q_loss_kw - q_chill_kw) / c_th_kj_k) * dt_i, -30.0, pack_hi))
        else:
            pack_t = amb_i

        ev_frac_new = (ev_rem_kwh / ev_cap_kwh) if ev_cap_kwh > 1e-6 else 0.0
        fl_frac_new = (fuel_rem_kwh / fuel_cap_kwh) if fuel_cap_kwh > 1e-6 else 0.0
        ev_frac_arr[i] = ev_frac_new
        fuel_frac_arr[i] = fl_frac_new

        # True rated-equivalent range remaining (proportional directly to stored energy, no guess-o-meter swings)
        ev_mi_left = (ev_rem_kwh * 1000.0 / max(nom_ev_wh_mi, 100.0)) if ev_cap_kwh > 1e-6 else 0.0
        fl_mi_left = (fuel_rem_kwh * 1000.0 / max(nom_fl_wh_mi, 250.0)) if fuel_cap_kwh > 1e-6 else 0.0
        ev_range_arr[i] = ev_mi_left
        fuel_range_arr[i] = fl_mi_left
        est_range_arr[i] = ev_mi_left + fl_mi_left

    total_dist_mi = (cycle.distance_m if ferry is None else float(np.sum(0.5 * (v[1:] + v[:-1]) * np.diff(t)))) * M_TO_MI
    ev_dist_mi = ev_dist_m * M_TO_MI
    fuel_dist_mi = fuel_dist_m * M_TO_MI
    net_ev_kwh = max(0.0, total_ev_used_kwh - ev_regen_kwh)
    fuel_gal_used = total_fuel_used_kwh / GASOLINE_KWH_PER_GAL
    if vtype == "phev":
        wh_per_mi = (net_ev_kwh * 1000.0 / ev_dist_mi) if (ev_dist_mi > 0.05 and net_ev_kwh > 0.0) else 0.0
        mpg = (fuel_dist_mi / fuel_gal_used) if (fuel_gal_used > 1e-4 and fuel_dist_mi > 0.05) else 0.0
        total_rated_mi = max(1e-6, vehicle.ev_range_mi + vehicle.fuel_range_mi)
        energy_pct = np.clip((ev_range_arr + fuel_range_arr) / total_rated_mi, 0.0, 1.0) * 100.0
    else:
        wh_per_mi = (net_ev_kwh * 1000.0 / total_dist_mi) if (total_dist_mi > 0.05 and net_ev_kwh > 0.0) else 0.0
        mpg = (total_dist_mi / fuel_gal_used) if (fuel_gal_used > 1e-4 and total_dist_mi > 0.05) else 0.0
        energy_pct = (ev_frac_arr if vtype == "bev" else fuel_frac_arr) * 100.0

    return {
        "wheel_power_kw": p_wheel_kw,
        "aux_power_kw": aux_kw_arr,
        "battery_temp_c": pack_temp_arr,
        "pack_temp_start_c": round(float(pack_temp_start), 1),
        "pack_temp_end_c": round(float(pack_t), 1),
        "cold_regen_derated_s": round(cold_regen_derated_s, 1),
        "aux_power_mean_kw": round(float(np.mean(aux_kw_arr)), 2) if n else 0.0,
        "aux_power_peak_kw": round(float(np.max(aux_kw_arr)), 2) if n else 0.0,
        "cold_road_load_mean_mult": round(float(np.mean(cold_rl_mult)), 3) if n else 1.0,
        "trailer_weight_lbs": round(eff_trailer_lbs, 0),
        "trailer_type": trailer_type,
        "trailer_frontal_area_sqft": rl_coeffs["frontal_area_sqft"],
        "road_load_mult_70mph": rl_coeffs["road_load_mult_70mph"],
        "mean_headwind_mps": round(float(np.mean(hw_mps[moving])), 2) if np.any(moving) else 0.0,
        "max_headwind_mps": round(float(np.max(hw_mps[moving])), 2) if np.any(moving) else 0.0,
        "ev_frac": ev_frac_arr,
        "fuel_frac": fuel_frac_arr,
        "energy_pct": energy_pct,
        "est_range_mi": est_range_arr,
        "ev_range_rem_mi": ev_range_arr,
        "fuel_range_rem_mi": fuel_range_arr,
        "end_ev_frac": float(ev_frac_arr[-1]) if n else init_ev_frac,
        "end_fuel_frac": float(fuel_frac_arr[-1]) if n else init_fuel_frac,
        "end_range_mi": float(est_range_arr[-1]) if n else 0.0,
        "trip_ev_kwh": round(net_ev_kwh, 3),
        "trip_fuel_gal": round(fuel_gal_used, 3),
        "trip_regen_kwh": round(total_regen_kwh, 3),
        "trip_regen_capped_s": round(regen_capped_s, 1),
        "wh_per_mi": round(wh_per_mi, 1),
        "mpg": round(mpg, 1),
        "ev_mode_distance_mi": round(ev_dist_mi, 2),
        "fuel_mode_distance_mi": round(fuel_dist_mi, 2),
        "energy_depleted": bool(energy_depleted),
        "depleted_idx": depleted_idx,
        "depleted_distance_mi": round(depleted_dist_m * M_TO_MI, 2),
        "depleted_time_s": round(depleted_time_s, 1),
        "energy_shortfall_kwh": round(shortfall_ev_kwh, 3),
        "fuel_shortfall_gal": round(shortfall_fuel_kwh / GASOLINE_KWH_PER_GAL, 3),
    }


def apply_vehicle_energy_to_cycle(
    cycle: DriveCycle,
    vehicle: VehicleSpec,
    init_ev_frac: float = 1.0,
    init_fuel_frac: float = 1.0,
    grade_load_factor: float = 1.0,
    soak_cold_frac: float = 1.0,
    solar_w_m2: float = 0.0,
    trailer_weight_lbs: float | None = None,
    trailer_type: TrailerType = "auto",
    init_pack_temp_c: float | None = None,
    prior_plugged_in: bool = False,
) -> dict[str, Any]:
    """Attach wheel_power_kw, aux_power_kw, battery_temp_c, est_range_mi, energy_pct, and zeroed plug/refuel channels."""
    res = estimate_cycle_energy(
        cycle,
        vehicle,
        init_ev_frac=init_ev_frac,
        init_fuel_frac=init_fuel_frac,
        grade_load_factor=grade_load_factor,
        soak_cold_frac=soak_cold_frac,
        solar_w_m2=solar_w_m2,
        trailer_weight_lbs=trailer_weight_lbs,
        trailer_type=trailer_type,
        init_pack_temp_c=init_pack_temp_c,
        prior_plugged_in=prior_plugged_in,
    )
    n = len(cycle.time_s)
    cycle.wheel_power_kw = res["wheel_power_kw"]
    cycle.aux_power_kw = res["aux_power_kw"]
    cycle.battery_temp_c = res["battery_temp_c"]
    cycle.est_range_mi = res["est_range_mi"]
    cycle.ev_range_rem_mi = res["ev_range_rem_mi"]
    cycle.fuel_range_rem_mi = res["fuel_range_rem_mi"]
    cycle.energy_pct = res["energy_pct"]
    cycle.plugged_in = np.zeros(n, dtype=float)
    cycle.charger_kw = np.zeros(n, dtype=float)
    cycle.refueling = np.zeros(n, dtype=float)
    cycle.metadata.update(
        {
            "vehicle_segment": vehicle.segment,
            "vehicle_type": vehicle.vehicle_type,
            "etw_lbs": vehicle.etw_lbs,
            "aux_power_mean_kw": res["aux_power_mean_kw"],
            "aux_power_peak_kw": res["aux_power_peak_kw"],
            "pack_temp_start_c": res["pack_temp_start_c"],
            "pack_temp_end_c": res["pack_temp_end_c"],
            "cold_regen_derated_s": res["cold_regen_derated_s"],
            "cold_road_load_mean_mult": res["cold_road_load_mean_mult"],
            "trailer_weight_lbs": res["trailer_weight_lbs"],
            "trailer_type": res["trailer_type"],
            "trailer_frontal_area_sqft": res["trailer_frontal_area_sqft"],
            "road_load_mult_70mph": res["road_load_mult_70mph"],
            "mean_headwind_mps": res["mean_headwind_mps"],
            "max_headwind_mps": res["max_headwind_mps"],
            "trip_ev_kwh": res["trip_ev_kwh"],
            "trip_fuel_gal": res["trip_fuel_gal"],
            "trip_regen_kwh": res["trip_regen_kwh"],
            "trip_regen_capped_s": res["trip_regen_capped_s"],
            "wh_per_mi": res["wh_per_mi"],
            "mpg": res["mpg"],
            "ev_mode_distance_mi": res["ev_mode_distance_mi"],
            "fuel_mode_distance_mi": res["fuel_mode_distance_mi"],
            "end_ev_frac": round(res["end_ev_frac"], 4),
            "end_fuel_frac": round(res["end_fuel_frac"], 4),
            "end_range_mi": round(res["end_range_mi"], 1),
            "energy_depleted": res["energy_depleted"],
            "depleted_distance_mi": res["depleted_distance_mi"],
            "depleted_time_s": res["depleted_time_s"],
            "energy_shortfall_kwh": res["energy_shortfall_kwh"],
            "fuel_shortfall_gal": res["fuel_shortfall_gal"],
        }
    )
    return res


def stop_cycle_on_depletion(
    cycle: DriveCycle,
    depletion_result: dict[str, Any],
    vehicle: VehicleSpec,
    init_ev_frac: float = 1.0,
    init_fuel_frac: float = 1.0,
    grade_load_factor: float = 1.0,
    soak_cold_frac: float = 1.0,
    solar_w_m2: float = 0.0,
    trailer_weight_lbs: float | None = None,
    trailer_type: TrailerType = "auto",
    init_pack_temp_c: float | None = None,
    prior_plugged_in: bool = False,
) -> DriveCycle:
    """Bring a drive cycle smoothly to a halt at the point where stored energy reaches empty."""
    dep_idx = depletion_result.get("depleted_idx")
    if dep_idx is None or not depletion_result.get("energy_depleted"):
        return cycle

    n_orig = len(cycle.time_s)
    idx = max(1, min(n_orig - 1, int(dep_idx)))
    dt_s = float(cycle.dt_s)
    v_at_empty = float(cycle.vel_mps[idx])

    # Build a jerk-limited coast-and-brake pull-over tail from v_at_empty -> 0.0 m/s + 2.0 s standstill.
    # Start from the acceleration the vehicle had when it ran dry (it may have been pulling away hard) and
    # blend into a gentle shoulder decel, then ease the decel out as speed approaches zero, so the splice
    # never produces an acceleration step.
    dec_rate = 1.25  # Gentle shoulder pull-over decel (m/s^2)
    jerk_in = 4.0  # Limit on how fast accel may change (m/s^3)
    jerk_out = 2.0  # Ease-out rate as speed approaches zero (m/s^3)
    coast_v: list[float] = []
    v_cur = v_at_empty
    a_cur = float(np.clip(cycle.accel_mps2[idx], -3.0, 3.0))
    max_tail_steps = int(600.0 / dt_s) + 1
    while v_cur > 0.01 and len(coast_v) < max_tail_steps:
        a_target = -min(dec_rate, math.sqrt(2.0 * jerk_out * v_cur))
        a_cur += float(np.clip(a_target - a_cur, -jerk_in * dt_s, jerk_in * dt_s))
        v_cur = v_cur + a_cur * dt_s
        if v_cur <= 0.01:
            v_cur = 0.0
        coast_v.append(v_cur)
    if not coast_v or coast_v[-1] > 0.0:
        coast_v.append(0.0)
    n_dwell = max(1, int(round(2.0 / dt_s)))
    coast_v.extend([0.0] * n_dwell)
    n_tail = len(coast_v)

    t_prefix = cycle.time_s[: idx + 1]
    t_tail = t_prefix[-1] + np.arange(1, n_tail + 1, dtype=float) * dt_s
    t_new = np.concatenate([t_prefix, t_tail])
    tail_v = np.asarray(coast_v, dtype=float)
    v_new = np.concatenate([cycle.vel_mps[: idx + 1], tail_v])
    a_new = np.gradient(v_new, dt_s) if len(v_new) > 1 else np.zeros_like(v_new)

    # The vehicle keeps rolling along the planned route while it coasts down, so sample position-dependent
    # channels (lat/lon, grade, elevation, speed limit, temperature) at the distance actually covered.
    d_orig = np.concatenate([[0.0], np.cumsum(0.5 * (cycle.vel_mps[1:] + cycle.vel_mps[:-1]) * np.diff(cycle.time_s))])
    tail_prev_v = np.concatenate([[v_at_empty], tail_v[:-1]])
    d_tail = d_orig[idx] + np.cumsum(0.5 * (tail_prev_v + tail_v) * dt_s)
    tail_src_idx = np.clip(idx + np.searchsorted(d_orig[idx:], d_tail, side="left"), idx, n_orig - 1)

    def _extend(arr: np.ndarray | None, tail_val: float | None = None) -> np.ndarray | None:
        if arr is None:
            return None
        tail = np.asarray(arr, dtype=float)[tail_src_idx] if tail_val is None else np.full(n_tail, tail_val, dtype=float)
        return np.concatenate([arr[: idx + 1], tail])

    stopped = DriveCycle(
        trip_id=cycle.trip_id,
        time_s=t_new,
        vel_mps=v_new,
        accel_mps2=a_new,
        grade_pct=_extend(cycle.grade_pct),  # type: ignore[arg-type]
        ambient_temp_c=_extend(cycle.ambient_temp_c),  # type: ignore[arg-type]
        dt_s=dt_s,
        metadata=dict(cycle.metadata),
        lat=_extend(cycle.lat),
        lon=_extend(cycle.lon),
        speed_limit_mps=_extend(cycle.speed_limit_mps),
        elevation_m=_extend(cycle.elevation_m),
        headwind_mps=_extend(cycle.headwind_mps, tail_val=0.0),
        crosswind_mps=_extend(cycle.crosswind_mps, tail_val=0.0),
        route_segments_summary=list(cycle.route_segments_summary),
        on_ferry=_extend(cycle.on_ferry),
    )
    apply_vehicle_energy_to_cycle(
        stopped,
        vehicle=vehicle,
        init_ev_frac=init_ev_frac,
        init_fuel_frac=init_fuel_frac,
        grade_load_factor=grade_load_factor,
        soak_cold_frac=soak_cold_frac,
        solar_w_m2=solar_w_m2,
        trailer_weight_lbs=trailer_weight_lbs,
        trailer_type=trailer_type,
        init_pack_temp_c=init_pack_temp_c,
        prior_plugged_in=prior_plugged_in,
    )
    # Preserve full-route depletion shortfall metadata on the stopped cycle
    stopped.metadata.update(
        {
            "energy_depleted": True,
            "stopped_on_empty": True,
            "depleted_distance_mi": depletion_result["depleted_distance_mi"],
            "depleted_time_s": depletion_result["depleted_time_s"],
            "energy_shortfall_kwh": depletion_result["energy_shortfall_kwh"],
            "fuel_shortfall_gal": depletion_result["fuel_shortfall_gal"],
        }
    )
    if stopped.elevation_m is not None and len(stopped.elevation_m):
        # The climb that was driven, not the climb of the whole planned route
        climb = np.diff(stopped.elevation_m)
        stopped.metadata.update(
            {
                "elev_min_m": round(float(np.min(stopped.elevation_m)), 1),
                "elev_max_m": round(float(np.max(stopped.elevation_m)), 1),
                "elevation_gain_m": round(float(np.sum(np.maximum(0.0, climb))), 1),
                "elevation_loss_m": round(float(np.sum(np.maximum(0.0, -climb))), 1),
            }
        )
    return stopped
