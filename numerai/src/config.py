"""config.py — Centralized mathematical, staking, payout-regime, and sanity-check constants."""

from __future__ import annotations

import pandas as pd

# Staking & wallet mechanics (Numerai Classic weekly overlapping rounds)
CLASSIC_CONCURRENT_ROUNDS: int = 12
CLASSIC_SETTLEMENT_ROUNDS: int = 12
DEFAULT_START_CAPITAL_GBP: float = 1000.0
DEFAULT_PAYOUT_FACTOR: float = 1.0
LIVE_PAYOUT_FACTOR: float = 0.5

# Numerai Classic payout-regime boundaries
R1393_START_ERA: int = 1393
R1399_START_ERA: int = 1399
R1393_START_DATE: pd.Timestamp = pd.Timestamp("2026-11-06")
R1399_START_DATE: pd.Timestamp = pd.Timestamp("2026-11-14")

# Pre-1393 vs R1393+ payout weights and clip bounds
PRE_1393_CORR_WEIGHT: float = 3.0
PRE_1393_MMC_WEIGHT: float = 15.0
PRE_1393_CLIP_MIN: float = -1.0
PRE_1393_CLIP_MAX: float = 1.0

R1393_CORR_WEIGHT: float = 8.0
R1393_MMC_WEIGHT: float = 32.0
R1393_CLIP_MIN: float = -1.0
R1393_CLIP_MAX: float = 2.0

# Evaluation & diagnostic sanity thresholds
CORR_SANITY_LOW_THRESHOLD: float = 0.005
CORR_SANITY_HIGH_THRESHOLD: float = 0.040
SHARPE_OFFICIAL_CEILING: float = 2.50
