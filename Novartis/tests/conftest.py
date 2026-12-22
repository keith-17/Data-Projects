"""Shared pytest fixtures for Novartis survival analysis unit tests."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import EVENT_COL, TIME_COL, scaled_feature_prefix


@pytest.fixture
def synthetic_survival_dataset() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministic survival dataset where f0 strongly drives earlier progression."""
    generator = np.random.default_rng(42)
    n_rows = 100
    index = pd.Index([f"PAT_{idx:03d}" for idx in range(n_rows)], name="USUBJID")
    features = generator.normal(size=(n_rows, 8))
    columns = [f"{scaled_feature_prefix}f{col_idx}" for col_idx in range(8)]
    feature_frame = pd.DataFrame(features, index=index, columns=columns)

    latent_risk = 2.0 * features[:, 0] - 0.8 * features[:, 1]
    event_times = np.clip(500.0 * np.exp(-0.5 * latent_risk) + generator.normal(0.0, 20.0, size=n_rows), 105.0, 1500.0)
    event_flags = (generator.random(n_rows) < 0.70).astype(int)
    survival_frame = pd.DataFrame({TIME_COL: event_times, EVENT_COL: event_flags}, index=index)
    return feature_frame, survival_frame


@pytest.fixture
def all_censored_survival_frame(synthetic_survival_dataset) -> pd.DataFrame:
    """Survival target frame where every patient is right-censored (event == 0)."""
    _, survival_frame = synthetic_survival_dataset
    censored = survival_frame.copy()
    censored[EVENT_COL] = 0
    return censored
