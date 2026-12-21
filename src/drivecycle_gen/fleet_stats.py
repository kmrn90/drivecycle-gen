"""Fleet-scale statistical aggregation and corridor volume density mapping for 100s of drivers."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from drivecycle_gen.models import RegionSpec, SoakEventRecord, TripEventRecord
from drivecycle_gen.scheduler import GeneratedFleet

MPS_TO_MPH = 2.23693629
M_TO_MI = 0.000621371
KPH_TO_MPH = 0.621371


def _quantize_pt(lat: float, lon: float, step: float = 0.0008) -> tuple[float, float]:
    """Snap coordinates onto an ~85 m spatial grid to merge shared corridor segments cleanly."""
    return (round(round(lat / step) * step, 5), round(round(lon / step) * step, 5))


def _percentile_from_hist(edges: np.ndarray, weights: np.ndarray, q: float) -> float:
    total = float(np.sum(weights))
    if total <= 0.0:
        return 0.0
    cdf = np.cumsum(weights) / total
    idx = int(np.searchsorted(cdf, q / 100.0))
    idx = min(max(idx, 0), len(weights) - 1)
    lo = float(edges[idx])
    hi = float(edges[idx + 1])
    prev_cdf = float(cdf[idx - 1]) if idx > 0 else 0.0
    bin_frac = float(cdf[idx] - prev_cdf)
    t = ((q / 100.0) - prev_cdf) / bin_frac if bin_frac > 1e-9 else 0.5
    return lo + max(0.0, min(1.0, t)) * (hi - lo)


def compute_fleet_analytics(
    fleet: GeneratedFleet,
    region: RegionSpec,
    *,
    max_corridor_segs: int = 1200,
) -> dict[str, Any]:
    """Aggregate fleet-wide distributions, 24-hr driving/charging profiles, and road volume corridors."""
    n_drivers = max(0, int(fleet.fleet_manifest.get("n_drivers", len(fleet.schedules))))
    days = max(1, int(fleet.fleet_manifest.get("days", 7)))
    drv_meta_by_id = {
        str(d["driver_id"]): d
        for d in (fleet.fleet_manifest.get("drivers") or [])  # type: ignore[union-attr]
    }

    # 1. Speed histogram: bin 0 = Idle (<1 mph), then 5-mph bins up to 90+ mph (20 bins total)
    # Edges in mph: [0, 1, 5, 10, 15, ..., 85, 90, 120]
    spd_edges_mph = np.array([0.0, 1.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0, 60.0, 65.0, 70.0, 75.0, 80.0, 85.0, 90.0, 120.0])
    n_spd_bins = len(spd_edges_mph) - 1
    spd_time_s = {
        "all": np.zeros(n_spd_bins, dtype=float),
        "calm": np.zeros(n_spd_bins, dtype=float),
        "moderate": np.zeros(n_spd_bins, dtype=float),
        "aggressive": np.zeros(n_spd_bins, dtype=float),
    }

    # 2. Acceleration histogram: -4.0 to +4.0 m/s^2 in 0.4 m/s^2 bins (20 bins)
    acc_edges = np.linspace(-4.0, 4.0, 21)
    acc_time_s = np.zeros(len(acc_edges) - 1, dtype=float)
    acc_sq_sum = 0.0
    acc_total_s = 0.0

    # 3. 24-hour diurnal profile in 48 x 30-min bins (00:00 .. 23:30)
    n_tod = 48
    tod_drive_s = np.zeros(n_tod, dtype=float)
    tod_spd_samples: list[list[float]] = [[] for _ in range(n_tod)]
    tod_chg_kw_s = np.zeros(n_tod, dtype=float)
    tod_plug_s = np.zeros(n_tod, dtype=float)

    # 4. Daily distance per driver-day (in km) and by routine archetype
    daily_dist_km_all: list[float] = []
    arch_daily_km: dict[str, list[float]] = {}

    # 5. Corridor traversal aggregation (undirected quantized edges -> trip counts)
    edge_counts: dict[tuple[tuple[float, float], tuple[float, float]], int] = {}
    edge_coords_sample: dict[tuple[tuple[float, float], tuple[float, float]], list[float]] = {}
    poi_visits: dict[str, int] = {}

    total_drive_time_s = 0.0
    total_idle_time_s = 0.0

    for drv_id, sched in fleet.schedules.items():
        dm = drv_meta_by_id.get(drv_id, {})
        tier = str(dm.get("driving_tier", "moderate")).lower()
        if tier not in ("calm", "moderate", "aggressive"):
            tier = "moderate"
        arch = str(dm.get("archetype") or dm.get("persona") or "standard_commuter")

        per_day_km = np.zeros(days, dtype=float)

        for ev in sched.manifest.events:
            if isinstance(ev, TripEventRecord):
                d_idx = min(days - 1, max(0, int(ev.day_index)))
                per_day_km[d_idx] += float(ev.distance_km)

                # Track POI visits (destination & origin)
                for key_id in ("origin_id", "destination_id"):
                    aid = str(ev.ground_truth.get(key_id, ""))
                    if aid:
                        poi_visits[aid] = poi_visits.get(aid, 0) + 1

                cyc = sched.cycles.get(ev.trip_id)
                if cyc is None or len(cyc.time_s) < 2:
                    continue

                # Subsample dense cycles to <= 1.0 s stride for fast fleet aggregation
                stride = max(1, int(round(1.0 / max(float(cyc.dt_s), 0.05))))
                t_arr = cyc.time_s[::stride]
                v_mps = cyc.vel_mps[::stride]
                a_mps2 = cyc.accel_mps2[::stride]
                dt_eff = float(cyc.dt_s) * stride

                v_mph = v_mps * MPS_TO_MPH
                h_spd, _ = np.histogram(np.clip(v_mph, 0.0, 119.9), bins=spd_edges_mph)
                w_spd = h_spd.astype(float) * dt_eff
                spd_time_s["all"] += w_spd
                spd_time_s[tier] += w_spd

                total_drive_time_s += float(len(v_mph)) * dt_eff
                total_idle_time_s += float(np.sum(v_mph < 1.0)) * dt_eff

                # Moving + braking acceleration distribution (exclude long pure-idle zeros)
                moving_mask = (v_mps > 0.5) | (np.abs(a_mps2) > 0.15)
                if np.any(moving_mask):
                    a_act = a_mps2[moving_mask]
                    h_acc, _ = np.histogram(np.clip(a_act, -3.99, 3.99), bins=acc_edges)
                    acc_time_s += h_acc.astype(float) * dt_eff
                    acc_sq_sum += float(np.sum(a_act * a_act)) * dt_eff
                    acc_total_s += float(len(a_act)) * dt_eff

                # 24-hr diurnal driving activity & speed envelope
                start_sec_of_day = (
                    ev.start_time.hour * 3600.0
                    + ev.start_time.minute * 60.0
                    + ev.start_time.second
                )
                bin_indices = ((start_sec_of_day + t_arr) % 86400.0 / 1800.0).astype(int) % n_tod
                uniq_bins, counts = np.unique(bin_indices, return_counts=True)
                for b_i, cnt in zip(uniq_bins, counts):
                    tod_drive_s[int(b_i)] += float(cnt) * dt_eff
                    # Keep bounded speed samples per bin for exact P10/P50/P90 speed band
                    if len(tod_spd_samples[int(b_i)]) < 3500:
                        b_v = v_mps[bin_indices == b_i] * 3.6
                        # Sample up to 6 points per trip-bin
                        step_s = max(1, len(b_v) // 6)
                        tod_spd_samples[int(b_i)].extend(float(x) for x in b_v[::step_s])

                # Corridor traversal aggregation from route_segments_summary
                for seg in cyc.route_segments_summary:
                    coords = seg.get("coords") or []
                    if len(coords) < 2:
                        continue
                    # Step along segment polyline vertices
                    step_v = max(1, len(coords) // 4)
                    pts = [coords[k] for k in range(0, len(coords), step_v)]
                    if pts[-1] != coords[-1]:
                        pts.append(coords[-1])
                    for p0, p1 in zip(pts[:-1], pts[1:]):
                        q0 = _quantize_pt(float(p0[0]), float(p0[1]))
                        q1 = _quantize_pt(float(p1[0]), float(p1[1]))
                        if q0 == q1:
                            continue
                        ekey = (q0, q1) if q0 < q1 else (q1, q0)
                        edge_counts[ekey] = edge_counts.get(ekey, 0) + 1
                        if ekey not in edge_coords_sample:
                            edge_coords_sample[ekey] = [
                                round(float(p0[0]), 5),
                                round(float(p0[1]), 5),
                                round(float(p1[0]), 5),
                                round(float(p1[1]), 5),
                            ]

            elif isinstance(ev, SoakEventRecord):
                if ev.plugged_in and ev.duration_s > 0.0:
                    start_s = (
                        ev.start_time.hour * 3600.0
                        + ev.start_time.minute * 60.0
                        + ev.start_time.second
                    )
                    dur = float(ev.duration_s)
                    # Active charging may finish earlier than full overnight plug-in soak;
                    # distinguish explicit 0.0 (already full) from missing metadata.
                    raw_ca = ev.ground_truth.get("charge_active_s")
                    if raw_ca is None:
                        chg_active = min(dur, 4.0 * 3600.0) if ev.charger_kw > 0.0 else 0.0
                    else:
                        chg_active = max(0.0, float(raw_ca))
                    # A fast charge draws less than the charger's rating: the car's own curve decides
                    chg_kw = float(ev.ground_truth.get("charge_avg_kw") or ev.charger_kw)  # type: ignore[arg-type]

                    # Distribute plug-in and active charging seconds across 30-min bins
                    rem = dur
                    rem_chg = min(dur, chg_active)
                    cur_s = start_s
                    while rem > 1.0:
                        b_i = int((cur_s % 86400.0) // 1800.0) % n_tod
                        to_bin_end = 1800.0 - (cur_s % 1800.0)
                        chunk = min(rem, to_bin_end)
                        tod_plug_s[b_i] += chunk
                        if rem_chg > 0.0 and chg_kw > 0.0:
                            c_chunk = min(chunk, rem_chg)
                            tod_chg_kw_s[b_i] += c_chunk * chg_kw
                            rem_chg -= c_chunk
                        cur_s += chunk
                        rem -= chunk

        daily_dist_km_all.extend(float(x) for x in per_day_km)
        arch_daily_km.setdefault(arch, []).extend(float(x) for x in per_day_km)

    # Finalize speed percentiles (moving speeds >= 1 mph + overall idle %)
    moving_w = spd_time_s["all"].copy()
    moving_w[0] = 0.0
    spd_p50_mph = _percentile_from_hist(spd_edges_mph, moving_w, 50.0)
    spd_p85_mph = _percentile_from_hist(spd_edges_mph, moving_w, 85.0)
    spd_p95_mph = _percentile_from_hist(spd_edges_mph, moving_w, 95.0)
    idle_pct = (100.0 * total_idle_time_s / max(total_drive_time_s, 1e-6))

    tot_spd_s = max(float(np.sum(spd_time_s["all"])), 1e-6)
    speed_hist = {
        "edges_mph": [round(float(x), 1) for x in spd_edges_mph],
        "labels_mph": ["Idle", "1-5", "5-10", "10-15", "15-20", "20-25", "25-30", "30-35", "35-40", "40-45", "45-50", "50-55", "55-60", "60-65", "65-70", "70-75", "75-80", "80-85", "85-90", "90+"],
        "all_pct": [round(100.0 * float(x) / tot_spd_s, 2) for x in spd_time_s["all"]],
        "calm_pct": [round(100.0 * float(x) / tot_spd_s, 2) for x in spd_time_s["calm"]],
        "moderate_pct": [round(100.0 * float(x) / tot_spd_s, 2) for x in spd_time_s["moderate"]],
        "aggressive_pct": [round(100.0 * float(x) / tot_spd_s, 2) for x in spd_time_s["aggressive"]],
        "p50_kph": round(spd_p50_mph / KPH_TO_MPH, 1),
        "p85_kph": round(spd_p85_mph / KPH_TO_MPH, 1),
        "p95_kph": round(spd_p95_mph / KPH_TO_MPH, 1),
        "idle_pct": round(idle_pct, 1),
    }

    tot_acc_s = max(float(np.sum(acc_time_s)), 1e-6)
    accel_hist = {
        "edges_mps2": [round(float(x), 2) for x in acc_edges],
        "pct": [round(100.0 * float(x) / tot_acc_s, 2) for x in acc_time_s],
        "rms_mps2": round(math.sqrt(acc_sq_sum / max(acc_total_s, 1e-6)), 3),
        "p05_mps2": round(_percentile_from_hist(acc_edges, acc_time_s, 5.0), 2),
        "p95_mps2": round(_percentile_from_hist(acc_edges, acc_time_s, 95.0), 2),
    }

    # Finalize 24-hour diurnal profile (averaged across all driver-days)
    bin_capacity_s = float(n_drivers * days) * 1800.0
    day_capacity_s = float(days) * 1800.0
    diurnal_hours = [round(i * 0.5, 1) for i in range(n_tod)]
    pct_driving = [round(min(100.0, 100.0 * float(tod_drive_s[i]) / max(bin_capacity_s, 1.0)), 1) for i in range(n_tod)]
    pct_plugged = [round(min(100.0, 100.0 * float(tod_plug_s[i]) / max(bin_capacity_s, 1.0)), 1) for i in range(n_tod)]
    chg_kw_total = [round(float(tod_chg_kw_s[i]) / max(day_capacity_s, 1.0), 1) for i in range(n_tod)]
    chg_kw_per_veh = [round(float(tod_chg_kw_s[i]) / max(bin_capacity_s, 1.0), 2) for i in range(n_tod)]

    spd_mean_tod: list[float] = []
    spd_p10_tod: list[float] = []
    spd_p90_tod: list[float] = []
    for i in range(n_tod):
        samps = tod_spd_samples[i]
        if len(samps) >= 3:
            arr = np.asarray(samps, dtype=float)
            spd_mean_tod.append(round(float(np.mean(arr)), 1))
            spd_p10_tod.append(round(float(np.percentile(arr, 10)), 1))
            spd_p90_tod.append(round(float(np.percentile(arr, 90)), 1))
        else:
            spd_mean_tod.append(0.0)
            spd_p10_tod.append(0.0)
            spd_p90_tod.append(0.0)

    diurnal = {
        "hours": diurnal_hours,
        "pct_driving": pct_driving,
        "pct_plugged_in": pct_plugged,
        "charging_kw_total": chg_kw_total,
        "charging_kw_per_veh": chg_kw_per_veh,
        "peak_charging_kw": round(max(chg_kw_total) if chg_kw_total else 0.0, 1),
        "speed_mean_kph": spd_mean_tod,
        "speed_p10_kph": spd_p10_tod,
        "speed_p90_kph": spd_p90_tod,
    }

    # Finalize Daily Distance Distribution (in miles & km; edges in km corresponding to ~0,10,20..120+ mi)
    # An empty fleet has no driver-days at all (it used to report one, parked)
    dd_arr_km = np.asarray(daily_dist_km_all, dtype=float)
    has_days = dd_arr_km.size > 0
    dd_arr_mi = dd_arr_km * KPH_TO_MPH
    dd_edges_mi = np.array([0.0, 0.5, 10.0, 20.0, 30.0, 40.0, 50.0, 65.0, 80.0, 100.0, 125.0, 160.0, 500.0])
    dd_hist, _ = np.histogram(np.clip(dd_arr_mi, 0.0, 499.9), bins=dd_edges_mi)
    dd_total = max(int(np.sum(dd_hist)), 1)
    daily_distance = {
        "edges_mi": [round(float(x), 1) for x in dd_edges_mi],
        "labels_mi": ["0 (Parked)", "1-10", "10-20", "20-30", "30-40", "40-50", "50-65", "65-80", "80-100", "100-125", "125-160", "160+"],
        "pct": [round(100.0 * float(c) / dd_total, 2) for c in dd_hist],
        "counts": [int(c) for c in dd_hist],
        "mean_km": round(float(np.mean(dd_arr_km)), 1) if has_days else 0.0,
        "p50_km": round(float(np.percentile(dd_arr_km, 50)), 1) if has_days else 0.0,
        "p90_km": round(float(np.percentile(dd_arr_km, 90)), 1) if has_days else 0.0,
        "p95_km": round(float(np.percentile(dd_arr_km, 95)), 1) if has_days else 0.0,
        "by_archetype_mean_km": {
            k: round(float(np.mean(v)), 1) for k, v in sorted(arch_daily_km.items()) if v
        },
    }

    # Finalize Volume-Only Corridor Map (no traffic color; pure fleet traversal volume)
    sorted_edges = sorted(edge_counts.items(), key=lambda kv: kv[1], reverse=True)[:max_corridor_segs]
    max_edge_cnt = sorted_edges[0][1] if sorted_edges else 1
    corridors: list[list[Any]] = []
    # Format per entry: [ [lat0, lon0, lat1, lon1], count, log_norm_weight_0_to_1 ]
    log_denom = math.log1p(max_edge_cnt) if max_edge_cnt > 0 else 1.0
    for ekey, cnt in sorted_edges:
        flat = edge_coords_sample.get(ekey)
        if not flat:
            continue
        w = round(math.log1p(cnt) / log_denom, 3)
        corridors.append([flat, int(cnt), w])

    return {
        "speed_hist": speed_hist,
        "accel_hist": accel_hist,
        "diurnal": diurnal,
        "daily_distance": daily_distance,
        "corridors": corridors,
        "max_corridor_count": int(max_edge_cnt),
        "poi_visits": poi_visits,
    }
