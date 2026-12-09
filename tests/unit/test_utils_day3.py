from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from opticast.utils.cache import FrameCache, cache_key, code_version
from opticast.utils.profiling import profile
from opticast.utils.seeds import seed_everything


def test_profile_records_time_and_memory() -> None:
    with profile("block", track_python_memory=True) as prof:
        _ = np.ones(1_000_000).sum()
    assert prof.wall_s > 0 and prof.rss_high_water_mb > 0
    assert prof.python_peak_mb is not None and prof.python_peak_mb >= 7.0  # 8 MB array
    assert set(prof.as_metrics("x_")) >= {"x_wall_s", "x_cpu_s", "x_rss_high_water_mb"}


def test_cache_computes_once(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    cache = FrameCache(tmp_path)
    calls = []

    def compute() -> pd.DataFrame:
        calls.append(1)
        return pd.DataFrame({"a": [1, 2]})

    key = cache_key("stage", data_hash="d", config={"x": 1}, code="c")
    first, hit1 = cache.get_or_compute("stage", key, compute)
    second, hit2 = cache.get_or_compute("stage", key, compute)
    assert (hit1, hit2) == (False, True) and len(calls) == 1
    pd.testing.assert_frame_equal(first, second)


def test_cache_key_changes_with_any_input() -> None:
    base = cache_key("s", data_hash="d", config={"x": 1}, code="c")
    assert base != cache_key("s", data_hash="d2", config={"x": 1}, code="c")
    assert base != cache_key("s", data_hash="d", config={"x": 2}, code="c")
    assert base != cache_key("s", data_hash="d", config={"x": 1}, code="c2")
    assert len(code_version()) == 64


def test_seed_everything_is_reproducible() -> None:
    a = seed_everything(5).integers(0, 1000, 5).tolist(), random.random()
    b = seed_everything(5).integers(0, 1000, 5).tolist(), random.random()
    assert a == b
