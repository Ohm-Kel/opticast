"""Seed every random number generator the project uses."""

from __future__ import annotations

import os
import random

import numpy as np

DEFAULT_SEED = 42


def seed_everything(seed: int = DEFAULT_SEED) -> np.random.Generator:
    """Seed Python's and NumPy's global generators and return a fresh NumPy Generator.

    Prefer passing the returned Generator explicitly over relying on global state.
    ``PYTHONHASHSEED`` only takes effect for new interpreter processes, so it is set here for
    subprocesses (for example joblib workers) rather than for the current one.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)  # legacy global state, for third-party code that uses it
    return np.random.default_rng(seed)
