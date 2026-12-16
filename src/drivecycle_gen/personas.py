"""Built-in weekly driver personas for multi-day commute and road-trip generation."""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import BaseModel, Field


class PersonaSpec(BaseModel):
    """Defines a driver's weekly routine, anchor locations, charging habit, and style."""

    name: str
    description: str
    home_id: str
    work_id: str
    errand_ids: list[str]
    road_trip_legs: list[str] = Field(default_factory=list)
    archetype: str = "standard_commuter"
    driving_style: str = "moderate"
    home_plug_prob: float = 0.0
    home_charger_kw: float = 7.2
    work_plug_prob: float = 0.0
    work_charger_kw: float = 7.2
    weekday_commute_prob: float = 1.0
    weekday_depart_hour: float = 7.75
    weekday_return_hour: float = 17.25
    depart_jitter_min: float = 15.0
    weekday_errand_prob: float = 0.30
    weekend_errand_prob: float = 0.80
    weekend_road_trip_day: int | None = None  # 5 = Saturday, 6 = Sunday
    # Optional habit-shift window [start_day, end_day_exclusive) for A -> B -> A studies
    shift_start_day: int | None = None
    shift_end_day: int | None = None
    shift_driving_style: str | None = None
    shift_home_plug_prob: float | None = None
    shift_work_plug_prob: float | None = None
    shift_work_id: str | None = None


FLEET_ARCHETYPES: dict[str, dict[str, Any]] = {
    "standard_commuter": {
        "label": "Standard Commuter",
        "default_pct": 35,
        "description": "M-F commute (10-35 km) with occasional weekday and weekend errands.",
    },
    "long_commuter": {
        "label": "Long Highway Commuter",
        "default_pct": 15,
        "description": "Outer-suburb M-F freeway commute (30-65 km) with early departure.",
    },
    "remote_errand": {
        "label": "Remote / Errand",
        "default_pct": 15,
        "description": "Works mostly from home; midday local errands and weekend trips.",
    },
    "weekend_tripper": {
        "label": "Weekend Road-Tripper",
        "default_pct": 15,
        "description": "Weekday commuter with a Saturday regional highway excursion.",
    },
    "shift_high_mileage": {
        "label": "Shift / High-Mileage",
        "default_pct": 12,
        "description": "Off-peak shift hours with frequent multi-stop weekday errands.",
    },
    "habit_shift": {
        "label": "Habit-Shift (A -> B -> A)",
        "default_pct": 8,
        "description": "Mid-schedule shift in routine, driving style, and plug-in behavior.",
    },
}

DEFAULT_PLUG_IN_MIX: dict[str, float] = {
    "every_day": 45.0,
    "every_other_day": 20.0,
    "every_3_days": 15.0,
    "workplace": 10.0,
    "never": 10.0,
}


def sample_weighted_key(
    weights: dict[str, float] | None,
    defaults: dict[str, float],
    rng: np.random.Generator,
) -> str:
    """Sample a key proportionally from positive weights, falling back to `defaults`."""
    src = weights if weights else defaults
    keys = [k for k in defaults if float(src.get(k, 0.0)) > 0.0]
    if not keys:
        keys = list(defaults.keys())
        probs = np.array([float(defaults[k]) for k in keys], dtype=float)
    else:
        probs = np.array([max(0.0, float(src.get(k, 0.0))) for k in keys], dtype=float)
    total = float(np.sum(probs))
    if total <= 0.0:
        probs = np.ones(len(keys), dtype=float) / len(keys)
    else:
        probs = probs / total
    idx = int(rng.choice(len(keys), p=probs))
    return keys[idx]


def build_archetype_persona(
    archetype: str,
    home_id: str,
    work_id: str,
    errand_ids: list[str],
    road_trip_legs: list[str],
    rng: np.random.Generator,
    shift_work_id: str | None = None,
) -> PersonaSpec:
    """Construct a location-agnostic PersonaSpec from a routine archetype and real anchor IDs."""
    arch = archetype if archetype in FLEET_ARCHETYPES else "standard_commuter"
    if arch == "long_commuter":
        return PersonaSpec(
            name=arch,
            archetype=arch,
            description="Outer-suburb M-F highway commuter.",
            home_id=home_id,
            work_id=work_id,
            errand_ids=errand_ids,
            weekday_commute_prob=0.96,
            weekday_depart_hour=float(rng.uniform(6.75, 7.6)),
            weekday_return_hour=float(rng.uniform(16.75, 18.0)),
            depart_jitter_min=14.0,
            weekday_errand_prob=0.28,
            weekend_errand_prob=0.75,
            home_plug_prob=0.90,
            home_charger_kw=7.2,
            work_charger_kw=6.6,
        )
    if arch == "remote_errand":
        return PersonaSpec(
            name=arch,
            archetype=arch,
            description="Remote worker with midday local store errands and weekend outings.",
            home_id=home_id,
            work_id=work_id,
            errand_ids=errand_ids,
            road_trip_legs=road_trip_legs[:1],
            weekday_commute_prob=0.15,
            weekday_depart_hour=float(rng.uniform(9.5, 11.5)),
            weekday_return_hour=float(rng.uniform(15.0, 17.0)),
            depart_jitter_min=25.0,
            weekday_errand_prob=0.75,
            weekend_errand_prob=0.85,
            weekend_road_trip_day=6 if (road_trip_legs and rng.random() < 0.35) else None,
            home_plug_prob=0.85,
            home_charger_kw=7.2,
            work_charger_kw=6.6,
        )
    if arch == "weekend_tripper":
        return PersonaSpec(
            name=arch,
            archetype=arch,
            description="Weekday commuter with a weekend regional road trip.",
            home_id=home_id,
            work_id=work_id,
            errand_ids=errand_ids,
            road_trip_legs=road_trip_legs,
            weekday_commute_prob=0.95,
            weekday_depart_hour=float(rng.uniform(7.25, 8.25)),
            weekday_return_hour=float(rng.uniform(16.75, 17.75)),
            depart_jitter_min=15.0,
            weekday_errand_prob=0.30,
            weekend_errand_prob=0.70,
            weekend_road_trip_day=5 if rng.random() < 0.7 else 6,
            home_plug_prob=0.88,
            home_charger_kw=7.2,
            work_charger_kw=6.6,
        )
    if arch == "shift_high_mileage":
        early_shift = bool(rng.random() < 0.55)
        return PersonaSpec(
            name=arch,
            archetype=arch,
            description="Off-peak shift commuter with frequent weekday multi-stop errands.",
            home_id=home_id,
            work_id=work_id,
            errand_ids=errand_ids,
            weekday_commute_prob=0.98,
            weekday_depart_hour=float(rng.uniform(5.25, 6.25) if early_shift else rng.uniform(13.25, 14.5)),
            weekday_return_hour=float(rng.uniform(14.0, 15.25) if early_shift else rng.uniform(21.5, 22.75)),
            depart_jitter_min=12.0,
            weekday_errand_prob=0.68,
            weekend_errand_prob=0.85,
            home_plug_prob=0.85,
            home_charger_kw=7.2,
            work_charger_kw=6.6,
        )
    if arch == "habit_shift":
        return PersonaSpec(
            name=arch,
            archetype=arch,
            description="A -> B -> A driver whose commute and charging habit shift mid-schedule.",
            home_id=home_id,
            work_id=work_id,
            errand_ids=errand_ids,
            weekday_commute_prob=0.95,
            weekday_depart_hour=float(rng.uniform(7.4, 8.2)),
            weekday_return_hour=float(rng.uniform(17.0, 17.8)),
            depart_jitter_min=15.0,
            weekday_errand_prob=0.35,
            weekend_errand_prob=0.80,
            home_plug_prob=0.95,
            home_charger_kw=7.2,
            work_charger_kw=6.6,
            shift_start_day=3,
            shift_end_day=6,
            shift_driving_style="aggressive",
            shift_home_plug_prob=0.0,
            shift_work_plug_prob=0.0,
            shift_work_id=shift_work_id,
        )
    # standard_commuter
    return PersonaSpec(
        name="standard_commuter",
        archetype="standard_commuter",
        description="Standard M-F commuter with weekday and weekend local errands.",
        home_id=home_id,
        work_id=work_id,
        errand_ids=errand_ids,
        weekday_commute_prob=0.95,
        weekday_depart_hour=float(rng.uniform(7.25, 8.35)),
        weekday_return_hour=float(rng.uniform(16.75, 18.0)),
        depart_jitter_min=16.0,
        weekday_errand_prob=0.35,
        weekend_errand_prob=0.80,
        home_plug_prob=0.90,
        home_charger_kw=7.2,
        work_charger_kw=6.6,
    )


PERSONAS: dict[str, PersonaSpec] = {
    "nightly_commuter": PersonaSpec(
        name="nightly_commuter",
        description="M-F Royal Oak <-> Auburn Hills commuter who plugs into L2 at home every night.",
        home_id="royal_oak_home",
        work_id="auburn_hills_office",
        errand_ids=["royal_oak_errands", "troy_somerset", "birmingham_errands"],
        driving_style="moderate",
        home_plug_prob=0.98,
        home_charger_kw=7.2,
        work_plug_prob=0.0,
        weekday_depart_hour=7.75,
        weekday_return_hour=17.25,
    ),
    "non_plugger": PersonaSpec(
        name="non_plugger",
        description="Midtown Detroit <-> Troy commuter with no home or workplace charging.",
        home_id="midtown_detroit",
        work_id="troy_office",
        errand_ids=["royal_oak_errands", "troy_somerset", "downtown_detroit"],
        driving_style="moderate",
        home_plug_prob=0.0,
        home_charger_kw=0.0,
        work_plug_prob=0.0,
        work_charger_kw=0.0,
        weekday_depart_hour=8.0,
        weekday_return_hour=17.5,
    ),
    "workplace_plugger": PersonaSpec(
        name="workplace_plugger",
        description="Ferndale <-> Auburn Hills calm commuter charging primarily at work (L2).",
        home_id="ferndale_home",
        work_id="auburn_hills_office",
        errand_ids=["royal_oak_errands", "birmingham_errands", "rochester_hills_errands"],
        driving_style="calm",
        home_plug_prob=0.0,
        home_charger_kw=0.0,
        work_plug_prob=0.92,
        work_charger_kw=7.2,
        weekday_depart_hour=7.5,
        weekday_return_hour=16.75,
    ),
    "commuter_with_road_trip": PersonaSpec(
        name="commuter_with_road_trip",
        description="Ferndale <-> Troy nightly plugger with a longer Saturday highway excursion.",
        home_id="ferndale_home",
        work_id="troy_office",
        errand_ids=["royal_oak_errands", "troy_somerset", "birmingham_errands"],
        road_trip_legs=["downtown_detroit", "great_lakes_crossing", "rochester_hills_errands"],
        driving_style="moderate",
        home_plug_prob=0.95,
        home_charger_kw=7.2,
        work_plug_prob=0.0,
        weekend_road_trip_day=5,  # Saturday
    ),
    "habit_shift": PersonaSpec(
        name="habit_shift",
        description="A -> B -> A persona: nightly calm commuter -> unplugged aggressive week -> back to normal.",
        home_id="royal_oak_home",
        work_id="auburn_hills_office",
        errand_ids=["royal_oak_errands", "troy_somerset", "great_lakes_crossing"],
        driving_style="calm",
        home_plug_prob=0.98,
        home_charger_kw=7.2,
        work_plug_prob=0.0,
        shift_start_day=5,
        shift_end_day=10,
        shift_driving_style="aggressive",
        shift_home_plug_prob=0.0,
        shift_work_plug_prob=0.0,
        shift_work_id="downtown_detroit",
    ),
    "denver_commuter": PersonaSpec(
        name="denver_commuter",
        description="M-F Lakewood <-> Downtown Denver commuter with nightly home L2 charging and errands.",
        home_id="lakewood_home",
        work_id="denver_downtown",
        errand_ids=["golden_gateway", "denver_tech_center"],
        driving_style="moderate",
        home_plug_prob=0.95,
        home_charger_kw=7.2,
        work_plug_prob=0.0,
        weekday_depart_hour=7.5,
        weekday_return_hour=17.0,
    ),
    "denver_mountain_weekender": PersonaSpec(
        name="denver_mountain_weekender",
        description="Lakewood <-> Denver Tech Center weekday commuter with a Saturday I-70 mountain trip over Eisenhower Tunnel to Silverthorne.",
        home_id="lakewood_home",
        work_id="denver_tech_center",
        errand_ids=["golden_gateway", "denver_downtown"],
        road_trip_legs=["idaho_springs", "silverthorne_base"],
        driving_style="moderate",
        home_plug_prob=0.85,
        home_charger_kw=7.2,
        work_plug_prob=0.0,
        weekend_road_trip_day=5,  # Saturday I-70 ski/mountain excursion
    ),
    "denver_arvada_commuter": PersonaSpec(
        name="denver_arvada_commuter",
        description="Arvada <-> Downtown Denver commuter with nightly home L2 charging and northwest-side errands.",
        home_id="arvada_home",
        work_id="denver_downtown",
        errand_ids=["arvada_errands", "belmar_errands"],
        driving_style="moderate",
        home_plug_prob=0.95,
        home_charger_kw=7.2,
        work_plug_prob=0.0,
        weekday_depart_hour=7.5,
        weekday_return_hour=17.0,
    ),
    "denver_broomfield_commuter": PersonaSpec(
        name="denver_broomfield_commuter",
        description="Broomfield <-> Boulder reverse commuter with nightly home L2 charging and US-36 errands.",
        home_id="broomfield_home",
        work_id="boulder_office",
        errand_ids=["flatiron_errands", "orchard_errands"],
        driving_style="moderate",
        home_plug_prob=0.95,
        home_charger_kw=7.2,
        work_plug_prob=0.0,
        weekday_depart_hour=7.75,
        weekday_return_hour=17.25,
    ),
    "denver_thornton_commuter": PersonaSpec(
        name="denver_thornton_commuter",
        description="Thornton <-> Downtown Denver I-25 commuter with nightly home L2 charging and north-side errands.",
        home_id="thornton_home",
        work_id="denver_downtown",
        errand_ids=["orchard_errands", "arvada_errands"],
        driving_style="moderate",
        home_plug_prob=0.95,
        home_charger_kw=7.2,
        work_plug_prob=0.0,
        weekday_depart_hour=7.25,
        weekday_return_hour=16.75,
    ),
    "denver_aurora_commuter": PersonaSpec(
        name="denver_aurora_commuter",
        description="Aurora <-> Denver Tech Center commuter with nightly home L2 charging and east-side errands.",
        home_id="aurora_home",
        work_id="denver_tech_center",
        errand_ids=["aurora_errands", "park_meadows_errands"],
        driving_style="moderate",
        home_plug_prob=0.95,
        home_charger_kw=7.2,
        work_plug_prob=0.0,
        weekday_depart_hour=7.75,
        weekday_return_hour=17.25,
    ),
    "denver_highlands_ranch_commuter": PersonaSpec(
        name="denver_highlands_ranch_commuter",
        description="Highlands Ranch <-> Denver Tech Center commuter with nightly home L2 charging and south-side errands.",
        home_id="highlands_ranch_home",
        work_id="denver_tech_center",
        errand_ids=["park_meadows_errands", "aurora_errands"],
        driving_style="moderate",
        home_plug_prob=0.95,
        home_charger_kw=7.2,
        work_plug_prob=0.0,
        weekday_depart_hour=8.0,
        weekday_return_hour=17.5,
    ),
}


def get_persona(name: str) -> PersonaSpec:
    if name not in PERSONAS:
        raise KeyError(f"Unknown persona {name!r}. Available: {sorted(PERSONAS)}")
    return PERSONAS[name]
