"""Measure wall time, CPU time and memory of a block of code.

Memory is reported two ways, both from the standard library (no extra dependency):

- ``rss_high_water_mb``: the process's peak resident memory so far (``getrusage``). It is a
  high-water mark for the whole process, so it can only grow; it bounds the memory a stage
  needed but cannot isolate a block that used less than an earlier one.
- ``python_peak_mb`` (optional): peak memory allocated through Python's allocator during the
  block (``tracemalloc``), which includes NumPy and pandas buffers but not native libraries
  such as LightGBM's C++ allocations. It slows code noticeably, so it is off by default and
  timing should be taken from runs with it off.

This replaces the "sampled every 0.2 s" design in the spec, which would have needed psutil.
"""

from __future__ import annotations

import platform
import resource
import sys
import time
import tracemalloc
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any

_BYTES_PER_MB = 1024 * 1024


def _rss_high_water_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux reports kilobytes.
    return peak / _BYTES_PER_MB if sys.platform == "darwin" else peak / 1024


def machine_info() -> dict[str, str]:
    """Hardware and interpreter details logged with every benchmark."""
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "python": platform.python_version(),
    }


@dataclass
class Profile:
    """Measurements filled in when the ``profile`` block exits."""

    name: str
    wall_s: float = 0.0
    cpu_s: float = 0.0
    rss_high_water_mb: float = 0.0
    python_peak_mb: float | None = None
    machine: dict[str, str] = field(default_factory=machine_info)

    def as_metrics(self, prefix: str = "") -> dict[str, float]:
        """Numeric fields as a flat dict for MLflow ``log_metrics``."""
        metrics = {
            f"{prefix}wall_s": self.wall_s,
            f"{prefix}cpu_s": self.cpu_s,
            f"{prefix}rss_high_water_mb": self.rss_high_water_mb,
        }
        if self.python_peak_mb is not None:
            metrics[f"{prefix}python_peak_mb"] = self.python_peak_mb
        return metrics

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@contextmanager
def profile(name: str, *, track_python_memory: bool = False) -> Iterator[Profile]:
    """Context manager: ``with profile("fit") as p: ...`` then read ``p.wall_s`` etc."""
    result = Profile(name=name)
    if track_python_memory:
        tracemalloc.start()
    wall0, cpu0 = time.perf_counter(), time.process_time()
    try:
        yield result
    finally:
        result.wall_s = time.perf_counter() - wall0
        result.cpu_s = time.process_time() - cpu0
        result.rss_high_water_mb = _rss_high_water_mb()
        if track_python_memory:
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            result.python_peak_mb = peak / _BYTES_PER_MB
