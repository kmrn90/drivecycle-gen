"""Cooperative progress reporting and cancellation support for long-running simulations."""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from typing import Callable, Iterator


class SimulationCancelled(Exception):
    """Raised cooperatively when a running simulation job is cancelled."""


_tls = threading.local()


class ProgressReporter:
    """Thread-safe 0..100% progress tracker with cooperative cancellation."""

    def __init__(
        self,
        cancel_event: threading.Event | None = None,
        on_update: Callable[[float, str], None] | None = None,
    ) -> None:
        self.cancel_event: threading.Event = cancel_event or threading.Event()
        self._on_update = on_update
        self._lock = threading.Lock()
        # Updates are handed to `on_update` one at a time and in the order they were accepted. Re-entrant,
        # so a callback may itself report.
        self._emit_lock = threading.RLock()
        self._seq = 0
        self._emitted_seq = 0
        self._pct: float = 0.0
        self._stage: str = "Starting…"
        self._last_emit_ts: float = 0.0

    @property
    def is_cancelled(self) -> bool:
        return self.cancel_event.is_set()

    @property
    def progress_pct(self) -> float:
        with self._lock:
            return self._pct

    @property
    def stage(self) -> str:
        with self._lock:
            return self._stage

    def cancel(self) -> None:
        self.cancel_event.set()

    def check_cancelled(self) -> None:
        if self.cancel_event.is_set():
            raise SimulationCancelled("Simulation cancelled by user.")

    def wait_or_cancel(self, seconds: float) -> None:
        """Sleep for `seconds`, aborting immediately if cancelled."""
        if seconds <= 0.0:
            self.check_cancelled()
            return
        if self.cancel_event.wait(timeout=seconds):
            raise SimulationCancelled("Simulation cancelled by user.")

    def report(self, pct: float, stage: str | None = None, *, force: bool = False) -> None:
        """Update overall percentage (0..100) and optional human-readable stage label."""
        self.check_cancelled()
        clamped = max(0.0, min(100.0, float(pct)))
        now = time.monotonic()
        with self._lock:
            new_pct = max(self._pct, clamped)
            new_stage = stage if stage is not None else self._stage
            changed_stage = new_stage != self._stage
            # Throttle noisy inner-loop updates to ~15 Hz unless stage changed or forced
            if not force and not changed_stage and (new_pct - self._pct) < 0.8 and (now - self._last_emit_ts) < 0.06:
                return
            self._pct = new_pct
            self._stage = new_stage
            self._last_emit_ts = now
            cb = self._on_update
            self._seq += 1
            seq = self._seq
        if cb is None:
            return
        with self._emit_lock:
            # Another thread may have accepted a later update and delivered it already: this one is stale,
            # and delivering it now would make the percentage step backwards
            if seq < self._emitted_seq:
                return
            self._emitted_seq = seq
            cb(new_pct, new_stage)

    def subrange(self, lo: float, hi: float) -> "_SubProgressReporter":
        """Return a view mapping local 0..100% progress into parent [lo, hi]."""
        return _SubProgressReporter(self, lo, hi)


class _SubProgressReporter:
    """Scoped child reporter mapping [0, 100] onto a parent slice [lo, hi]."""

    def __init__(self, parent: ProgressReporter | "_SubProgressReporter", lo: float, hi: float) -> None:
        self._parent = parent
        self._lo = float(lo)
        self._hi = max(float(lo), float(hi))
        self.cancel_event = parent.cancel_event

    @property
    def is_cancelled(self) -> bool:
        return self._parent.is_cancelled

    def cancel(self) -> None:
        self._parent.cancel()

    def check_cancelled(self) -> None:
        self._parent.check_cancelled()

    def wait_or_cancel(self, seconds: float) -> None:
        self._parent.wait_or_cancel(seconds)

    def report(self, pct: float, stage: str | None = None, *, force: bool = False) -> None:
        frac = max(0.0, min(1.0, float(pct) / 100.0))
        mapped = self._lo + frac * (self._hi - self._lo)
        self._parent.report(mapped, stage, force=force)

    def subrange(self, lo: float, hi: float) -> "_SubProgressReporter":
        return _SubProgressReporter(self, lo, hi)


def get_active_progress() -> ProgressReporter | _SubProgressReporter | None:
    """Return the thread-local active ProgressReporter, if any."""
    return getattr(_tls, "reporter", None)


def check_active_cancelled() -> None:
    """Abort immediately if the current thread has an active cancelled reporter."""
    rep = get_active_progress()
    if rep is not None:
        rep.check_cancelled()


def sleep_or_cancel(seconds: float) -> None:
    """Sleep `seconds`, waking immediately with SimulationCancelled if thread job is cancelled."""
    rep = get_active_progress()
    if rep is not None:
        rep.wait_or_cancel(seconds)
    else:
        time.sleep(seconds)


@contextmanager
def activate_progress(reporter: ProgressReporter | _SubProgressReporter | None) -> Iterator[None]:
    """Bind `reporter` as the active thread-local progress/cancel context."""
    prev = getattr(_tls, "reporter", None)
    _tls.reporter = reporter
    try:
        yield
    finally:
        _tls.reporter = prev
