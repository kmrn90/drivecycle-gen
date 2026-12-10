"""EPA road-load vehicle segments and simplified speed/grade/HVAC energy consumption model.

Road-load target coefficients (A, B, C) and Equivalent Test Weights (ETW) are derived
directly from the public-domain U.S. EPA Model Year 2026 Test Car List Data (1,530 unique
certified vehicle configurations grouped into 9 vehicle segments).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from drivecycle_gen.models import DriveCycle, PlugInCadence, VehicleSegment, VehicleSpec, VehicleType

LBF_TO_N = 4.4482216
LB_TO_KG = 0.45359237
MPS_TO_MPH = 2.23693629
M_TO_MI = 1.0 / 1609.344
GASOLINE_KWH_PER_GAL = 33.7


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
) -> VehicleSpec:
    """Create a VehicleSpec backed by MY2026 EPA segment road-load & test-weight statistics."""
    if segment not in EPA_VEHICLE_SEGMENTS:
        raise KeyError(f"Unknown vehicle segment {segment!r}. Available: {sorted(EPA_VEHICLE_SEGMENTS)}")
    st = EPA_VEHICLE_SEGMENTS[segment]

    if sample_spread and rng is not None:
        etw = float(np.clip(rng.normal(st.etw_lbs_median, st.etw_lbs_std * 0.6), 2500.0, 9000.0))
        a = float(np.clip(rng.normal(st.a_lbf_median, st.a_lbf_std * 0.5), 14.0, 85.0))
        b = float(np.clip(rng.normal(st.b_lbf_per_mph_median, st.b_lbf_per_mph_std * 0.4), -0.2, 1.2))
        c = float(np.clip(rng.normal(st.c_lbf_per_mph2_median, st.c_lbf_per_mph2_std * 0.5), 0.011, 0.055))
    else:
        etw = st.etw_lbs_median
        a = st.a_lbf_median
        b = st.b_lbf_per_mph_median
        c = st.c_lbf_per_mph2_median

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
        reg_eff = 0.68 if regen_efficiency is None else float(regen_efficiency)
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
    fuel_eff = 0.33 if vehicle_type in ("hybrid", "phev") else 0.23
    usable_fuel_gal = round((fl_rng * _nominal_wh_per_mi(a, b, c, eff=fuel_eff)) / (1000.0 * GASOLINE_KWH_PER_GAL), 2) if fl_rng > 0.0 else 0.0

    return VehicleSpec(
        segment=segment,
        vehicle_type=vehicle_type,
        etw_lbs=round(etw, 1),
        road_load_a_lbf=round(a, 2),
        road_load_b_lbf_per_mph=round(b, 4),
        road_load_c_lbf_per_mph2=round(c, 5),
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
    )


def propulsion_efficiency_vs_speed(v_mps: np.ndarray, mode: VehicleType) -> np.ndarray:
    """Speed-dependent drive efficiency curve for BEV/EV, Hybrid, and Conventional ICE."""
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
        return np.interp(v_kph, knots_v, knots_e)
    # Conventional ICE: low city efficiency (~14-19%), best at steady highway cruise (~28-30%)
    knots_v = np.array([0.0, 15.0, 40.0, 75.0, 105.0, 145.0])
    knots_e = np.array([0.13, 0.17, 0.22, 0.27, 0.29, 0.25])
    return np.interp(v_kph, knots_v, knots_e)


def hvac_aux_power_kw(ambient_temp_c: np.ndarray, electric_cabin_heat: bool) -> np.ndarray:
    """Ambient-temperature cabin HVAC & auxiliary electrical/mechanical load (kW)."""
    t_c = np.asarray(ambient_temp_c, dtype=float)
    base_kw = np.full_like(t_c, 0.35, dtype=float)
    # Summer A/C load ramps above 23 C up to ~2.2 kW at 40 C
    ac_kw = np.clip((t_c - 23.0) / 17.0, 0.0, 1.2) * 2.1
    if electric_cabin_heat:
        # Winter cabin heating (heat-pump/PTC) ramps below 12 C up to ~3.6 kW at -12 C
        heat_kw = np.clip((12.0 - t_c) / 24.0, 0.0, 1.35) * 3.5
    else:
        # Engine waste heat warms cabin; only blower & small cold-start friction overhead
        heat_kw = np.clip((10.0 - t_c) / 25.0, 0.0, 1.0) * 0.30
    return base_kw + ac_kw + heat_kw


def estimate_cycle_energy(
    cycle: DriveCycle,
    vehicle: VehicleSpec,
    init_ev_frac: float = 1.0,
    init_fuel_frac: float = 1.0,
    grade_load_factor: float = 1.0,
) -> dict[str, Any]:
    """Compute instantaneous road-load power, regen capture, and remaining EV/fuel energy along `cycle`.

    - Uses MY2026 EPA coastdown road-load coefficients (A, B, C) & ETW with altitude/temp air density,
      cold-tire rolling resistance, and trailer mass/aero scaling when `grade_load_factor > 1.0`.
    - BEV & PHEV share identical regen efficiency and disable regen when `ev_frac >= 0.90` (top-of-charge).
    - Hybrid applies both a regen power cap (40 kW) and a rolling 60-second regen energy cap (0.5 kWh).
    - Conventional ICE gets zero regenerative braking and includes idle fuel burn when stopped.
    """
    t = cycle.time_s
    v = cycle.vel_mps
    a = cycle.accel_mps2
    g_pct = cycle.grade_pct
    amb_c = cycle.ambient_temp_c
    elev_m = cycle.elevation_m if cycle.elevation_m is not None else np.full_like(t, 200.0)
    n = len(t)
    dt_arr = np.diff(t, prepend=t[0])
    if n > 1:
        dt_arr[0] = dt_arr[1]

    tow_excess = max(0.0, float(grade_load_factor) - 1.0)
    mass_kg = vehicle.etw_lbs * LB_TO_KG * max(1.0, float(grade_load_factor)) * 1.04
    a_lbf = vehicle.road_load_a_lbf * (1.0 + 0.70 * tow_excess)
    b_lbf_mph = vehicle.road_load_b_lbf_per_mph * (1.0 + 0.40 * tow_excess)
    c_lbf_mph2 = vehicle.road_load_c_lbf_per_mph2 * (1.0 + 0.85 * tow_excess)

    # Air density ratio rho(h, T) / rho_0 and cold-tire rolling resistance factor
    rho_ratio = np.exp(-np.maximum(0.0, elev_m) / 8500.0) * (293.15 / np.maximum(220.0, amb_c + 273.15))
    cold_roll = 1.0 + 0.008 * np.maximum(0.0, 15.0 - amb_c)

    v_mph = v * MPS_TO_MPH
    f_road_lbf = np.maximum(0.0, a_lbf * cold_roll + b_lbf_mph * v_mph + c_lbf_mph2 * rho_ratio * (v_mph ** 2))
    f_road_n = f_road_lbf * LBF_TO_N
    sin_theta = np.sin(np.arctan(g_pct / 100.0))
    f_wheel_n = f_road_n + mass_kg * (9.81 * sin_theta + a)
    p_wheel_kw = (f_wheel_n * v) / 1000.0

    # Precompute efficiency and HVAC arrays
    ev_eff_arr = propulsion_efficiency_vs_speed(v, "bev")
    hyb_eff_arr = propulsion_efficiency_vs_speed(v, "hybrid")
    ice_eff_arr = propulsion_efficiency_vs_speed(v, "ice")
    aux_ev_kw = hvac_aux_power_kw(amb_c, electric_cabin_heat=True)
    aux_ice_kw = hvac_aux_power_kw(amb_c, electric_cabin_heat=False)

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

    # Rolling 60-second regen energy buffer for Hybrid top-of-charge protection
    win_steps = max(1, int(round(60.0 / max(float(cycle.dt_s), 0.05))))
    regen_hist = np.zeros(win_steps, dtype=float)
    hist_ptr = 0
    rolling_60s_kwh = 0.0
    hybrid_buf_kwh = 0.0  # Net recovered energy available to offset hybrid fuel propulsion

    total_ev_used_kwh = 0.0
    total_fuel_used_kwh = 0.0
    total_regen_kwh = 0.0
    regen_capped_s = 0.0

    nom_ev_wh_mi = (ev_cap_kwh * 1000.0 / vehicle.ev_range_mi) if (ev_cap_kwh > 0.0 and vehicle.ev_range_mi > 0.0) else 320.0
    nom_fl_wh_mi = (fuel_cap_kwh * 1000.0 / vehicle.fuel_range_mi) if (fuel_cap_kwh > 0.0 and vehicle.fuel_range_mi > 0.0) else 1050.0
    # Running smoothed consumption intensity (Wh/mi) for realistic real-time range-to-empty readout
    ema_ev_wh_mi = nom_ev_wh_mi
    ema_fl_wh_mi = nom_fl_wh_mi

    vtype = vehicle.vehicle_type
    reg_eff = vehicle.regen_efficiency
    reg_cap_kw = vehicle.regen_power_cap_kw
    reg_60s_cap = vehicle.regen_rolling_60s_kwh_cap
    reg_soc_cut = vehicle.regen_soc_cutoff

    for i in range(n):
        dt_i = float(dt_arr[i])
        dt_h = dt_i / 3600.0
        ema_alpha = min(0.02, dt_i / 600.0)  # dt-invariant ~10-min rolling window for realistic range readout
        vi = float(v[i])
        pw = float(p_wheel_kw[i])
        d_mi = (vi * dt_i) * M_TO_MI

        ev_frac = (ev_rem_kwh / ev_cap_kwh) if ev_cap_kwh > 1e-6 else 0.0
        fl_frac = (fuel_rem_kwh / fuel_cap_kwh) if fuel_cap_kwh > 1e-6 else 0.0

        # Compute regen credit at this step
        regen_kwh_step = 0.0
        if pw < -0.2 and vi > 1.4 and reg_eff > 0.0:
            raw_regen_kw = min((-pw) * reg_eff, reg_cap_kw)
            if vtype in ("bev", "phev") and ev_cap_kwh > 0.0 and (vtype == "bev" or ev_rem_kwh > 0.0):
                # BEV & PHEV top-of-charge protection: disable regen when >= 90% full
                if ev_frac >= reg_soc_cut:
                    regen_capped_s += float(dt_arr[i])
                else:
                    regen_kwh_step = raw_regen_kw * dt_h
                    ev_rem_kwh = min(ev_cap_kwh, ev_rem_kwh + regen_kwh_step)
                    total_regen_kwh += regen_kwh_step
            elif vtype == "hybrid" or (vtype == "phev" and ev_rem_kwh <= 0.0):
                # Hybrid rolling 60-second 0.5 kWh regen energy cap
                if reg_60s_cap > 0.0 and rolling_60s_kwh >= reg_60s_cap:
                    regen_capped_s += float(dt_arr[i])
                else:
                    cand_kwh = raw_regen_kw * dt_h
                    if reg_60s_cap > 0.0:
                        cand_kwh = min(cand_kwh, max(0.0, reg_60s_cap - rolling_60s_kwh))
                    regen_kwh_step = cand_kwh
                    hybrid_buf_kwh = min(0.75, hybrid_buf_kwh + regen_kwh_step)
                    total_regen_kwh += regen_kwh_step

        # Update rolling 60 s regen energy window
        if reg_60s_cap > 0.0:
            rolling_60s_kwh += regen_kwh_step - regen_hist[hist_ptr]
            if rolling_60s_kwh < 0.0:
                rolling_60s_kwh = 0.0
            regen_hist[hist_ptr] = regen_kwh_step
            hist_ptr = (hist_ptr + 1) % win_steps

        # Propulsion + auxiliary draw
        if vtype == "bev" or (vtype == "phev" and ev_rem_kwh > 0.0):
            prop_kw = (max(0.0, pw) / float(ev_eff_arr[i])) + float(aux_ev_kw[i])
            step_kwh = prop_kw * dt_h
            ev_rem_kwh = max(0.0, ev_rem_kwh - step_kwh)
            total_ev_used_kwh += step_kwh
            if d_mi > 1e-5:
                inst_wh_mi = ((step_kwh - regen_kwh_step) * 1000.0) / d_mi
                ema_ev_wh_mi = float(np.clip((1.0 - ema_alpha) * ema_ev_wh_mi + ema_alpha * float(np.clip(inst_wh_mi, 80.0, 1200.0)), 0.65 * nom_ev_wh_mi, 1.85 * nom_ev_wh_mi))
        elif vtype in ("hybrid", "phev"):
            # Hybrid propulsion draws from regen buffer first before burning fuel
            wheel_kwh = max(0.0, pw) * dt_h
            if hybrid_buf_kwh > 0.0 and wheel_kwh > 0.0:
                assist = min(hybrid_buf_kwh * 0.85, wheel_kwh)
                hybrid_buf_kwh = max(0.0, hybrid_buf_kwh - assist / 0.85)
                wheel_kwh -= assist
            fuel_kwh = (wheel_kwh / float(hyb_eff_arr[i])) + (float(aux_ice_kw[i]) / float(hyb_eff_arr[i])) * dt_h
            fuel_rem_kwh = max(0.0, fuel_rem_kwh - fuel_kwh)
            total_fuel_used_kwh += fuel_kwh
            if d_mi > 1e-5:
                inst_wh_mi = (fuel_kwh * 1000.0) / d_mi
                ema_fl_wh_mi = float(np.clip((1.0 - ema_alpha) * ema_fl_wh_mi + ema_alpha * float(np.clip(inst_wh_mi, 300.0, 3500.0)), 0.65 * nom_fl_wh_mi, 1.85 * nom_fl_wh_mi))
        else:
            # Conventional ICE: speed-dependent efficiency + ~0.8 L/hr (~7.1 kW fuel) idle burn when stopped
            idle_kw = 7.1 if vi < 0.3 else 0.0
            prop_kw = (max(0.0, pw) / float(ice_eff_arr[i])) + (float(aux_ice_kw[i]) / max(0.20, float(ice_eff_arr[i]))) + idle_kw
            fuel_kwh = prop_kw * dt_h
            fuel_rem_kwh = max(0.0, fuel_rem_kwh - fuel_kwh)
            total_fuel_used_kwh += fuel_kwh
            if d_mi > 1e-5:
                inst_wh_mi = (fuel_kwh * 1000.0) / d_mi
                ema_fl_wh_mi = float(np.clip((1.0 - ema_alpha) * ema_fl_wh_mi + ema_alpha * float(np.clip(inst_wh_mi, 400.0, 4500.0)), 0.65 * nom_fl_wh_mi, 1.85 * nom_fl_wh_mi))

        ev_frac_new = (ev_rem_kwh / ev_cap_kwh) if ev_cap_kwh > 1e-6 else 0.0
        fl_frac_new = (fuel_rem_kwh / fuel_cap_kwh) if fuel_cap_kwh > 1e-6 else 0.0
        ev_frac_arr[i] = ev_frac_new
        fuel_frac_arr[i] = fl_frac_new

        # Blended remaining range (miles)
        ev_mi_left = (ev_rem_kwh * 1000.0 / max(ema_ev_wh_mi, 100.0)) if ev_cap_kwh > 1e-6 else 0.0
        fl_mi_left = (fuel_rem_kwh * 1000.0 / max(ema_fl_wh_mi, 250.0)) if fuel_cap_kwh > 1e-6 else 0.0
        ev_range_arr[i] = ev_mi_left
        fuel_range_arr[i] = fl_mi_left
        est_range_arr[i] = ev_mi_left + fl_mi_left

    total_dist_mi = cycle.distance_m * M_TO_MI
    net_ev_kwh = max(0.0, total_ev_used_kwh - (total_regen_kwh if vtype in ("bev", "phev") else 0.0))
    fuel_gal_used = total_fuel_used_kwh / GASOLINE_KWH_PER_GAL
    wh_per_mi = (net_ev_kwh * 1000.0 / total_dist_mi) if (total_dist_mi > 0.05 and net_ev_kwh > 0.0) else 0.0
    mpg = (total_dist_mi / fuel_gal_used) if (fuel_gal_used > 1e-4 and total_dist_mi > 0.05) else 0.0
    energy_pct = (ev_frac_arr if vtype == "bev" else (0.5 * (ev_frac_arr + fuel_frac_arr) if vtype == "phev" else fuel_frac_arr)) * 100.0

    return {
        "wheel_power_kw": p_wheel_kw,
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
    }


def apply_vehicle_energy_to_cycle(
    cycle: DriveCycle,
    vehicle: VehicleSpec,
    init_ev_frac: float = 1.0,
    init_fuel_frac: float = 1.0,
    grade_load_factor: float = 1.0,
) -> dict[str, Any]:
    """Attach wheel_power_kw, est_range_mi, energy_pct, and zeroed plug/refuel channels to `cycle`."""
    res = estimate_cycle_energy(
        cycle,
        vehicle,
        init_ev_frac=init_ev_frac,
        init_fuel_frac=init_fuel_frac,
        grade_load_factor=grade_load_factor,
    )
    n = len(cycle.time_s)
    cycle.wheel_power_kw = res["wheel_power_kw"]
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
            "trip_ev_kwh": res["trip_ev_kwh"],
            "trip_fuel_gal": res["trip_fuel_gal"],
            "trip_regen_kwh": res["trip_regen_kwh"],
            "trip_regen_capped_s": res["trip_regen_capped_s"],
            "wh_per_mi": res["wh_per_mi"],
            "mpg": res["mpg"],
            "end_ev_frac": round(res["end_ev_frac"], 4),
            "end_fuel_frac": round(res["end_fuel_frac"], 4),
            "end_range_mi": round(res["end_range_mi"], 1),
        }
    )
    return res
