"""How fast a battery charges: AC at a steady rate, DC fast charging by battery level and temperature.

A fast charger gives what the car asks for, up to its own rating. The car asks for its full power only with a
fairly empty and warm battery: less from about 30% on, less than half at 80%, and little above 90%. A cold
battery takes a fraction of that until charging has warmed it.

The shape of the curve is the typical one among measured cars, as a share of each car's peak power:

- Six EVs measured by the US national laboratories, figure 1 of "EVs@Scale NextGen Profiles: Station Impact
  Analysis 2025" (NREL, November 2025, osti.gov/servlets/purl/3013242).
- Road tests at public chargers of the BMW iX3, VW ID.3 and ID.4, Peugeot e-208 and Audi e-tron GT.

The factor for a cold battery is fitted to the cold-soaked sessions of the same laboratory report. From 10 to
80% it makes a cold-soaked truck 1.31 times as slow (an F-150 Lightning took 1.26 times as long), and the first
20% of a cold-soaked car 2.7 times as slow (an Ioniq 5: 2.65). A car that cannot heat its battery slows down
more: a 2012 Leaf gained about 45% less in half an hour at 0 C than at 25 C (Motoaki et al., Energy Policy 122,
2018).
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

from drivecycle_gen.models import VehicleSpec
from drivecycle_gen.vehicle import soak_battery_pack_temp_c

AC_MAX_KW = 22.0  # above this a charger is a DC one
AC_EFFICIENCY = 0.90  # share of the energy drawn that reaches the battery
DC_EFFICIENCY = 0.95
DC_CHARGER_SHARE = 0.90  # what a charger gives of its rating: "50 kW" is some 45 kW at a car's battery voltage

_LEVELS = (0.0, 0.10, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 1.0)
_SHARES = (0.85, 0.97, 0.97, 0.88, 0.77, 0.67, 0.56, 0.43, 0.28, 0.19, 0.11, 0.04)
_TEMPS_C = (-20.0, -10.0, 0.0, 10.0, 20.0)
_TEMP_SHARES = (0.05, 0.15, 0.35, 0.70, 1.0)

WARM_PACK_C = 25.0
_STEP_S = 30.0
_MAX_SESSION_S = 24.0 * 3600.0
_PROFILE_STEP_S = 60.0


def _interp(x: float, xs: Sequence[float], ys: Sequence[float]) -> float:
    """`numpy.interp` for one number, which numpy does far more slowly."""
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    k = bisect_right(xs, x)
    return ys[k - 1] + (ys[k] - ys[k - 1]) * (x - xs[k - 1]) / (xs[k] - xs[k - 1])


def dc_level_share(frac: float) -> float:
    """Share of its peak charging power that a car takes at a battery level (0 to 1)."""
    return _interp(frac, _LEVELS, _SHARES)


def dc_temperature_share(pack_temp_c: float) -> float:
    """Share of the warm battery's charging power that a battery takes at a temperature."""
    return _interp(pack_temp_c, _TEMPS_C, _TEMP_SHARES)


@dataclass(frozen=True)
class ChargeSession:
    """A charge from one battery level to another: time since plugging in, battery level and power drawn."""

    time_s: tuple[float, ...]
    frac: tuple[float, ...]
    power_kw: tuple[float, ...]

    def seconds_to(self, frac: float) -> float:
        """Time until the battery is this full; the length of the session when it does not get there."""
        return _interp(frac, self.frac, self.time_s) if len(self.time_s) > 1 else 0.0

    def frac_at(self, seconds: float) -> float:
        return _interp(seconds, self.time_s, self.frac)

    def power_at(self, seconds: float) -> float:
        return _interp(seconds, self.time_s, self.power_kw)


@lru_cache(maxsize=8192)
def _dc_session(
    limit_kw: float, usable_kwh: float, charger_kw: float, start: float, target: float, pack_temp_c: float, ambient_c: float
) -> ChargeSession:
    most_kw = charger_kw * DC_CHARGER_SHARE
    per_kw_s = DC_EFFICIENCY / 3600.0 / usable_kwh

    def warmth(t_s: float) -> float:
        pack = soak_battery_pack_temp_c(pack_temp_c, ambient_c, t_s / 60.0, "bev", plugged_in=True, charger_kw=charger_kw)
        return dc_temperature_share(pack)

    # A battery that is warm on arrival stays so: charging keeps it above the temperature that matters
    always_warm = pack_temp_c >= _TEMPS_C[-1] and charger_kw >= 30.0

    def power(level: float, warm: float) -> float:
        return min(most_kw, limit_kw * warm * _interp(level, _LEVELS, _SHARES))

    t, level = 0.0, start
    warm = 1.0 if always_warm else warmth(0.0)
    kw = power(level, warm)
    times, levels, powers = [t], [level], [kw]
    while level < target - 1e-9 and t < _MAX_SESSION_S:
        warm_next = 1.0 if always_warm else warmth(t + _STEP_S)
        mid = power(level + 0.5 * _STEP_S * kw * per_kw_s, 0.5 * (warm + warm_next))
        gain = mid * per_kw_s * _STEP_S
        step = _STEP_S
        if level + gain > target:  # the last step ends when the battery is there
            step *= (target - level) / gain
            gain = target - level
        t += step
        level += gain
        warm = warm_next
        kw = power(level, warm)
        times.append(t)
        levels.append(level)
        powers.append(kw)
    return ChargeSession(tuple(times), tuple(levels), tuple(powers))


def dc_session(
    vehicle: VehicleSpec,
    start: float,
    charger_kw: float,
    target: float,
    pack_temp_c: float | None = None,
    ambient_c: float | None = None,
) -> ChargeSession:
    """Fast charge from `start` to `target` (0 to 1), at the power the car, the charger and the battery allow.

    `pack_temp_c` is the battery's temperature on plugging in. Without it the battery is taken as warm.
    """
    pack = WARM_PACK_C if pack_temp_c is None else float(pack_temp_c)
    return _dc_session(
        float(vehicle.dc_charge_limit_kw), float(vehicle.usable_ev_kwh), float(charger_kw), float(start), float(target),
        pack, pack if ambient_c is None else float(ambient_c),
    )  # fmt: skip


def charge_seconds(
    vehicle: VehicleSpec,
    start: float,
    charger_kw: float,
    target: float,
    pack_temp_c: float | None = None,
    ambient_c: float | None = None,
) -> float:
    """Time to charge from `start` to `target` (0 to 1) at an AC or a DC charger."""
    if target <= start or charger_kw <= 0.0:
        return 0.0
    if charger_kw <= AC_MAX_KW:
        return (target - start) * vehicle.usable_ev_kwh / (charger_kw * AC_EFFICIENCY) * 3600.0
    return dc_session(vehicle, start, charger_kw, target, pack_temp_c, ambient_c).time_s[-1]


def session_profile(session: ChargeSession, until_s: float) -> tuple[list[float], list[float], list[float]]:
    """A session up to `until_s`, thinned to about one point a minute: seconds, kW, and battery level (0 to 1).

    The area under the thinned power line is the energy drawn; the battery took `DC_EFFICIENCY` of it.
    """
    n = max(2, min(120, int(until_s / _PROFILE_STEP_S) + 1))
    times = [until_s * k / n for k in range(n + 1)]
    return times, [session.power_at(t) for t in times], [session.frac_at(t) for t in times]
