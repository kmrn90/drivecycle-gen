"""Compare the vehicle energy model with EPA laboratory fuel-economy tests.

EPA's Test Car List gives, for every certified car, the fuel economy measured on each dynamometer cycle next to
the test weight and road-load coefficients the dynamometer was set to. These are laboratory results, before the
adjustment that turns them into window-sticker numbers. This script drives the simulator's own energy model
(`estimate_cycle_energy`) over the same speed traces with each car's own weight and road load, and reports how
far the predicted consumption is from the measured one.

It needs four public files from epa.gov, which it does not download:

    26-testcar.xlsx                         the Test Car List ("Data on Cars used for Testing Fuel Economy")
    uddscol.txt, hwycol.txt, us06col.txt    speed traces ("Dynamometer Drive Schedules")

    python scripts/validate_epa_cycles.py --test-cars cache/epa/26-testcar.xlsx --traces cache/epa [--csv out.csv]

With `--sales` it also weights the gasoline and hybrid cars by US sales, so a car counts for as much as it is bought, and
prints the calibration that makes each segment match the laboratory on average (`GASOLINE_ENGINE_CALIBRATION` and
`HYBRID_CALIBRATION` in `drivecycle_gen/vehicle.py`). The file is a CSV with the columns `nameplate,units`, using the names in
`us_nameplates.py`. It is not part of the repository; the calibration in use came from January-September 2026 sales by
model as listed by goodcarbadcar.net.

What is compared, and what is not:

* Conventional and hybrid gasoline cars on the city test (FTP), the highway test (HWFET) and US06. The city test
  starts with a cold engine, which the model does not represent in mild weather.
* The list does not say which cars are hybrids. A full hybrid does about as well in the city as on the highway and
  a conventional car far worse, so the measured city/highway ratio separates them; the few in between are left out.
  Truck-based hybrids look conventional by that measure, so known hybrids are also recognised by name.
* Plug-in hybrids are tested here with their charge used up. They are not part of the sales-weighted fit.
* Gasoline and hybrid cars listed in `us_nameplates.py`. The rest are mostly exotics sold in tiny numbers.
* Electric cars with separate city and highway tests. Their result is energy from the wall, so the model's battery
  energy is divided by a charging efficiency. Multi-cycle (MCT) results are left out: the list does not say how the
  cycles in it are weighted.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from drivecycle_gen.models import DriveCycle, VehicleSpec, VehicleType
from drivecycle_gen.vehicle import (
    GASOLINE_ENGINE_CALIBRATION,
    GASOLINE_KWH_PER_GAL,
    HYBRID_CALIBRATION,
    HybridCalibration,
    LB_TO_KG,
    LBF_TO_N,
    MPS_TO_MPH,
    build_vehicle_spec,
    estimate_cycle_energy,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from us_nameplates import KNOWN_HYBRID, NAMEPLATES, PLUG_IN  # noqa: E402

TRACE_FILES = {"city": "uddscol.txt", "highway": "hwycol.txt", "us06": "us06col.txt"}
FUEL_TEST_CYCLE = {"FTP": "city", "HWY": "highway", "US06": "us06"}
ELECTRIC_TEST_CYCLE = {"Charge Depleting UDDS": "city", "Charge Depleting Highway": "highway"}
TIER2_GASOLINE = "61"
# Measured city / highway fuel economy: conventional cars sit at 0.55-0.80, full hybrids at 0.95-1.15
CONVENTIONAL_MAX_RATIO = 0.80
HYBRID_MIN_RATIO = 0.90
LAB_TEMP_C = 20.0  # EPA road-load coefficients are referenced to 20 degC
AC_CHARGING_EFFICIENCY = 0.90  # the simulator's own figure for home charging
EPA_COMBINED_MIX = {"city": 0.55, "highway": 0.45}


def read_xlsx_rows(path: Path) -> list[dict[str, str]]:
    """Rows of a workbook's first sheet as {column title: text}, without needing a spreadsheet package."""
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with zipfile.ZipFile(path) as z:
        shared = [
            "".join(t.text or "" for t in si.iter(ns + "t"))
            for si in ET.fromstring(z.read("xl/sharedStrings.xml"))
        ]
        rows: list[dict[str, str]] = []
        for row in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).iter(ns + "row"):
            cells: dict[str, str] = {}
            for c in row:
                value = c.find(ns + "v")
                col = re.match(r"[A-Z]+", c.get("r", ""))
                if value is not None and value.text is not None and col:
                    cells[col[0]] = shared[int(value.text)] if c.get("t") == "s" else value.text
            rows.append(cells)
    titles = rows[0]
    return [{titles[k]: v for k, v in r.items() if k in titles} for r in rows[1:]]


def load_trace(path: Path, dt_s: float) -> DriveCycle:
    """An EPA 1 Hz speed trace as a flat, windless, sea-level `DriveCycle` at the laboratory temperature."""
    points = []
    for line in path.read_text(errors="replace").splitlines():
        m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s*", line)
        if m:
            points.append((float(m[1]), float(m[2]) / MPS_TO_MPH))
    t_raw, v_raw = np.array(points).T
    # Speed is linear between the 1 s points. Mid-step samples pair each speed with the acceleration of its step.
    n = int(round((t_raw[-1] - t_raw[0]) / dt_s))
    edges = t_raw[0] + dt_s * np.arange(n + 1)
    v_edges = np.interp(edges, t_raw, v_raw)
    t = 0.5 * (edges[1:] + edges[:-1])
    return DriveCycle(
        trip_id=path.stem,
        time_s=t,
        vel_mps=0.5 * (v_edges[1:] + v_edges[:-1]),
        accel_mps2=np.diff(v_edges) / dt_s,
        grade_pct=np.zeros(n),
        ambient_temp_c=np.full(n, LAB_TEMP_C),
        dt_s=dt_s,
        elevation_m=np.zeros(n),
    )


def wheel_energy_kwh_per_mi(cycle: DriveCycle, etw_lbs: float, a: float, b: float, c: float) -> float:
    """Positive energy at the wheels per mile: what any powertrain has to deliver to follow the trace."""
    mph = cycle.vel_mps * MPS_TO_MPH
    force_n = (a + b * mph + c * mph**2) * LBF_TO_N + 1.04 * etw_lbs * LB_TO_KG * cycle.accel_mps2
    joules = float(np.sum(np.maximum(0.0, force_n * cycle.vel_mps)) * cycle.dt_s)
    return joules / 3.6e6 / (float(np.sum(cycle.vel_mps)) * cycle.dt_s / 1609.344)


def _num(row: dict[str, str], key: str) -> float | None:
    try:
        return float(row[key])
    except (KeyError, ValueError):
        return None


def collect_tests(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    """One record per car, configuration and cycle: measured kWh/mi with the weight and road load it was tested at."""
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        fe = _num(r, "RND_ADJ_FE")
        etw = _num(r, "Equivalent Test Weight (lbs.)")
        coefs = [_num(r, f"Target Coef {x}") for x in ("A (lbf)", "B (lbf/mph)", "C (lbf/mph**2)")]
        # Analytically derived results are calculated, not measured; 999 marks a missing electric result
        if not fe or fe >= 999 or not etw or None in coefs or not coefs[2] or r.get("Analytically Derived FE?") == "Yes":
            continue
        if r.get("Test Fuel Type Cd") == TIER2_GASOLINE and r.get("Test Category") in FUEL_TEST_CYCLE:
            kind, cycle = "fuel", FUEL_TEST_CYCLE[r["Test Category"]]
            kwh_per_mi = GASOLINE_KWH_PER_GAL / fe
        elif r.get("Test Procedure Description") in ELECTRIC_TEST_CYCLE:
            kind, cycle = "electric", ELECTRIC_TEST_CYCLE[r["Test Procedure Description"]]
            # The unit column says MPG for every row, but some makers report MPGe and others kWh/100 mi. No road
            # car is near 70 in either: above it is MPGe, below it kWh/100 mi.
            kwh_per_mi = GASOLINE_KWH_PER_GAL / fe if fe > 70.0 else fe / 100.0
        else:
            continue
        car = f"{r.get('Represented Test Veh Make', '')} {r.get('Represented Test Veh Model', '')}".strip()
        key = (kind, r["Test Vehicle ID"], r.get("Test Veh Configuration #", ""), str(etw), *map(str, coefs))
        groups[key].append({"car": car, "cycle": cycle, "kwh_per_mi": kwh_per_mi, "etw": etw, "coefs": coefs,
                            "hp": _num(r, "Rated Horsepower"), "litres": _num(r, "Test Veh Displacement (L)")})

    tests: list[dict[str, Any]] = []
    for (kind, *_), items in groups.items():
        measured: dict[str, float] = {}
        for cyc in TRACE_FILES:
            vals = [i["kwh_per_mi"] for i in items if i["cycle"] == cyc]
            if vals:
                measured[cyc] = float(np.mean(vals))
        if not {"city", "highway"} <= measured.keys():
            continue
        powertrain: VehicleType = "bev"
        if kind == "fuel":
            ratio = measured["highway"] / measured["city"]  # consumption, so inverted: city MPG / highway MPG
            if ratio >= HYBRID_MIN_RATIO or re.search(KNOWN_HYBRID, items[0]["car"], re.I):
                powertrain = "hybrid"
            elif ratio <= CONVENTIONAL_MAX_RATIO:
                powertrain = "ice"
            else:
                continue
        for cyc, val in measured.items():
            tests.append({**items[0], "cycle": cyc, "powertrain": powertrain, "measured": val})
    return tests


def predict_kwh_per_mi(cycle: DriveCycle, spec: VehicleSpec) -> float:
    """Consumption the simulator predicts: fuel energy, or battery energy taken from the wall."""
    # 80% charge keeps clear of the model's regen cut-off near full; a warm pack matches a 20 degC test cell
    res = estimate_cycle_energy(cycle, spec, init_ev_frac=0.8, soak_cold_frac=0.0, init_pack_temp_c=LAB_TEMP_C)
    miles = cycle.distance_m / 1609.344
    if spec.vehicle_type == "bev":
        return float(res["trip_ev_kwh"]) / miles / AC_CHARGING_EFFICIENCY
    return float(res["trip_fuel_gal"]) * GASOLINE_KWH_PER_GAL / miles


def nameplate_segment(car: str, powertrain: str) -> str | None:
    """Simulator segment of a tested gasoline or hybrid car, or None if this comparison does not cover it."""
    column = 2 if powertrain == "ice" else 3
    if powertrain == "ice" and re.search(PLUG_IN, car, re.I):
        return None
    return next((n[1] for n in NAMEPLATES if n[column] and re.search(n[column], car, re.I)), None)


def hybrid_fuel_by_speed(cycle: DriveCycle, spec: VehicleSpec) -> tuple[float, float]:
    """Fuel (kWh/mi) split into the parts that the city and the highway efficiency scale divide."""
    in_use = HYBRID_CALIBRATION[spec.segment]
    try:
        fuel = []
        for city_scale in (1.0, 0.5):
            HYBRID_CALIBRATION[spec.segment] = HybridCalibration(city_scale, 1.0)
            fuel.append(predict_kwh_per_mi(cycle, spec))
    finally:
        HYBRID_CALIBRATION[spec.segment] = in_use
    low = fuel[1] - fuel[0]
    return low, fuel[0] - low


def run(test_cars: Path, traces: Path, dt_s: float) -> list[dict[str, Any]]:
    cycles = {name: load_trace(traces / fname, dt_s) for name, fname in TRACE_FILES.items()}
    tests = collect_tests(read_xlsx_rows(test_cars))
    for t in tests:
        t["segment"] = "midsize_suv" if t["powertrain"] == "bev" else nameplate_segment(t["car"], t["powertrain"])
    tests = [t for t in tests if t["segment"]]
    for t in tests:
        a, b, c = t.pop("coefs")
        spec = build_vehicle_spec(t["segment"], t["powertrain"]).model_copy(
            update={
                "etw_lbs": t["etw"],
                "road_load_a_lbf": a,
                "road_load_b_lbf_per_mph": b,
                "road_load_c_lbf_per_mph2": c,
            }
        )
        cyc = cycles[t["cycle"]]
        t["predicted"] = predict_kwh_per_mi(cyc, spec)
        if t["powertrain"] == "hybrid":
            t["low_speed"], t["high_speed"] = hybrid_fuel_by_speed(cyc, spec)
        t["wheel"] = wheel_energy_kwh_per_mi(cyc, t["etw"], a, b, c)
        t["error_pct"] = 100.0 * (t["predicted"] / t["measured"] - 1.0)
    return tests


def print_report(tests: list[dict[str, Any]]) -> None:
    print("Consumption predicted by the model against the EPA laboratory result (+ = model uses more)\n")
    print(f"{'powertrain':<11}{'cycle':<9}{'cars':>5}{'median':>9}{'middle 80% of cars':>22}{'within 10%':>12}{'correlation':>13}")
    for pt in ("ice", "hybrid", "bev"):
        for cyc in TRACE_FILES:
            sel = [t for t in tests if t["powertrain"] == pt and t["cycle"] == cyc]
            if len(sel) < 3:
                continue
            err = np.array([t["error_pct"] for t in sel])
            lo, mid, hi = np.percentile(err, [10, 50, 90])
            corr = np.corrcoef([t["predicted"] for t in sel], [t["measured"] for t in sel])[0, 1]
            print(
                f"{pt:<11}{cyc:<9}{len(sel):>5}{mid:>+8.1f}%{f'{lo:+.1f}% to {hi:+.1f}%':>22}"
                f"{100 * np.mean(np.abs(err) <= 10):>11.0f}%{corr:>13.2f}"
            )


def nameplate_results(tests: list[dict[str, Any]], units: dict[str, float], powertrain: str = "ice") -> list[dict[str, Any]]:
    """Typical (median) tested version of each gasoline or hybrid nameplate with its sales weight."""
    out: list[dict[str, Any]] = []
    for name, segment, gas, hybrid, hybrid_share, heavy_duty_share in NAMEPLATES:
        pattern = gas if powertrain == "ice" else hybrid
        if not pattern or name not in units:
            continue
        cars = [t for t in tests if t["powertrain"] == powertrain and re.search(pattern, t["car"], re.I)]
        if powertrain == "hybrid":
            cars = [t for t in cars if not re.search(PLUG_IN, t["car"], re.I)]
        if not cars:
            continue
        share = hybrid_share if powertrain == "hybrid" else 1.0 - hybrid_share - heavy_duty_share
        rec: dict[str, Any] = {"nameplate": name, "segment": segment, "weight": units[name] * share}
        for cyc in TRACE_FILES:
            sel = [t for t in cars if t["cycle"] == cyc]
            if sel:
                measured = float(np.median([t["measured"] for t in sel]))
                rec[cyc] = (measured, *(
                    measured * float(np.median([t[k] / t["measured"] for t in sel]))
                    for k in ("predicted", "low_speed", "high_speed") if k in sel[0]
                ))
        out.append(rec)
    return out


def fit_engine(results: list[dict[str, Any]], segment: str, idle_per_kw: dict[str, float]) -> tuple[float, float]:
    """Efficiency scale and idle burn (kW) that make a segment's sales-weighted city and highway fuel use match."""
    now = GASOLINE_ENGINE_CALIBRATION[segment]  # type: ignore[index]
    rows, target = [], []
    for cyc in EPA_COMBINED_MIX:
        measured, predicted = np.average([r[cyc] for r in results], axis=0, weights=[r["weight"] for r in results])
        rows.append([(predicted - now.idle_fuel_kw * idle_per_kw[cyc]) * now.efficiency_scale, idle_per_kw[cyc]])
        target.append(measured)
    inverse_scale, idle_kw = np.linalg.solve(np.array(rows), np.array(target))
    return float(1.0 / inverse_scale), float(idle_kw)


def fit_hybrid(results: list[dict[str, Any]]) -> tuple[float, float]:
    """City and highway efficiency scales that make a segment's sales-weighted hybrid fuel use match."""
    avg = [np.average([r[cyc] for r in results], axis=0, weights=[r["weight"] for r in results]) for cyc in EPA_COMBINED_MIX]
    city, highway = np.linalg.solve(np.array([[a[2], a[3]] for a in avg]), np.array([a[0] for a in avg]))
    return float(1.0 / city), float(1.0 / highway)


def print_sales_report(tests: list[dict[str, Any]], sales: Path, traces: Path, dt_s: float) -> None:
    with sales.open(newline="") as fh:
        units = {r["nameplate"]: float(r["units"]) for r in csv.DictReader(fh)}
    idle_per_kw = {}  # kWh of fuel per mile that each kW of idle burn adds (same speed fade as the model)
    for cyc in EPA_COMBINED_MIX:
        trace = load_trace(traces / TRACE_FILES[cyc], dt_s)
        idle_per_kw[cyc] = float(np.sum(np.exp(-trace.vel_mps / 3.5))) * dt_s / 3600.0 / (trace.distance_m / 1609.344)

    for powertrain, title, columns in (
        ("ice", "Gasoline cars", "scale, idle"), ("hybrid", "Hybrids", "city, highway"),
    ):
        results = nameplate_results(tests, units, powertrain)
        print(f"\n{title} weighted by US sales: error of the average, and share of sales within 10%\n")
        print(f"{'segment':<18}{'nameplates':>10}{'city':>15}{'highway':>15}{'us06':>15}{'in use: ' + columns:>23}{'refit: ' + columns:>22}")
        for segment in [*GASOLINE_ENGINE_CALIBRATION, "all"]:
            sel = [r for r in results if segment in ("all", r["segment"])]
            if not sel:
                continue
            line = f"{segment:<18}{len(sel):>10}"
            for cyc in TRACE_FILES:
                have = [r for r in sel if cyc in r]
                if not have:
                    line += f"{'-':>15}"
                    continue
                w = [r["weight"] for r in have]
                measured, predicted = np.average([r[cyc][:2] for r in have], axis=0, weights=w)
                near = np.average([abs(r[cyc][1] / r[cyc][0] - 1) <= 0.10 for r in have], weights=w)
                line += f"{f'{100 * (predicted / measured - 1):+.1f}% {100 * near:.0f}%':>15}"
            if segment != "all" and powertrain == "ice":
                now = GASOLINE_ENGINE_CALIBRATION[segment]  # type: ignore[index]
                scale, idle_kw = fit_engine(sel, segment, idle_per_kw)
                line += f"{f'{now.efficiency_scale:.3f}, {now.idle_fuel_kw:.1f} kW':>23}{f'{scale:.3f}, {idle_kw:.1f} kW':>22}"
            elif segment != "all":
                hyb = HYBRID_CALIBRATION[segment]  # type: ignore[index]
                city, highway = fit_hybrid(sel)
                line += f"{f'{hyb.city_efficiency_scale:.3f}, {hyb.highway_efficiency_scale:.3f}':>23}{f'{city:.3f}, {highway:.3f}':>22}"
            print(line)


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare the vehicle energy model with EPA laboratory tests.")
    ap.add_argument("--test-cars", type=Path, default=Path("cache/epa/26-testcar.xlsx"), help="EPA Test Car List (.xlsx).")
    ap.add_argument("--traces", type=Path, default=Path("cache/epa"), help="Folder with the EPA speed trace files.")
    ap.add_argument("--dt", type=float, default=0.5, help="Simulation step in seconds (default 0.5).")
    ap.add_argument("--csv", type=Path, default=None, help="Also write every car's result to this file.")
    ap.add_argument("--sales", type=Path, default=None, help="CSV of US sales (nameplate,units): weight gasoline and hybrid cars by sales.")
    args = ap.parse_args()
    missing = [p for p in (args.test_cars, *(args.traces / f for f in TRACE_FILES.values()), *([args.sales] if args.sales else [])) if not p.is_file()]
    if missing:
        print("Missing file(s): " + ", ".join(map(str, missing)) + "\nSee the top of this script for where they come from.", file=sys.stderr)
        return 2
    tests = run(args.test_cars, args.traces, args.dt)
    print_report(tests)
    if args.sales:
        print_sales_report(tests, args.sales, args.traces, args.dt)
    if args.csv:
        with args.csv.open("w", newline="") as fh:
            w = csv.DictWriter(fh, ["car", "powertrain", "segment", "cycle", "etw", "hp", "litres", "measured", "predicted", "wheel", "error_pct"], extrasaction="ignore")
            w.writeheader()
            w.writerows(tests)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
