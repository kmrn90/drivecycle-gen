"""Built-in weekly driver personas for multi-day commute and road-trip generation."""

from __future__ import annotations

from pydantic import BaseModel, Field


class PersonaSpec(BaseModel):
    """Defines a driver's weekly routine, anchor locations, charging habit, and style."""

    name: str
    description: str
    home_id: str
    work_id: str
    errand_ids: list[str]
    road_trip_legs: list[str] = Field(default_factory=list)
    driving_style: str = "moderate"
    home_plug_prob: float = 0.0
    home_charger_kw: float = 7.2
    work_plug_prob: float = 0.0
    work_charger_kw: float = 7.2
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
}


def get_persona(name: str) -> PersonaSpec:
    if name not in PERSONAS:
        raise KeyError(f"Unknown persona {name!r}. Available: {sorted(PERSONAS)}")
    return PERSONAS[name]
