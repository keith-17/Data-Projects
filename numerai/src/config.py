"""config.py — Centralized mathematical, staking, payout-regime, and sanity-check constants."""

from __future__ import annotations

from dataclasses import dataclass
import pandas as pd

# Staking & wallet mechanics (Numerai Classic weekly overlapping rounds)
CLASSIC_CONCURRENT_ROUNDS: int = 12
CLASSIC_SETTLEMENT_ROUNDS: int = 12
DEFAULT_START_CAPITAL_GBP: float = 1000.0
DEFAULT_PAYOUT_FACTOR: float = 1.0
LIVE_PAYOUT_FACTOR: float = 0.5


@dataclass(frozen=True)
class StakingBasis:
    """Single source of truth for staking P&L simulation settings and report labels."""

    payout_rule: str = "r1393"
    payout_factor: float = LIVE_PAYOUT_FACTOR
    mmc_haircut: float = 1.0
    use_mmc: bool = True
    concurrent_rounds: int = CLASSIC_CONCURRENT_ROUNDS
    settlement_rounds: int = CLASSIC_SETTLEMENT_ROUNDS
    staking_mode: str = "compound"
    label: str = "Conservative R1393 (PF=0.5, single haircut)"


STAKING_BASIS_CONSERVATIVE = StakingBasis(
    payout_rule="r1393",
    payout_factor=LIVE_PAYOUT_FACTOR,
    mmc_haircut=1.0,
    use_mmc=True,
    label="Conservative R1393 (PF=0.5, 1.0x MMC)",
)
STAKING_BASIS_TEXTBOOK = StakingBasis(
    payout_rule="r1393",
    payout_factor=DEFAULT_PAYOUT_FACTOR,
    mmc_haircut=1.0,
    use_mmc=True,
    label="Textbook R1393 (PF=1.0, 1.0x MMC)",
)
STAKING_BASIS_SCORE_ONLY = StakingBasis(
    payout_rule="r1393",
    payout_factor=LIVE_PAYOUT_FACTOR,
    mmc_haircut=0.0,
    use_mmc=False,
    label="Score-Only R1393 (CORR only, PF=0.5)",
)
STAKING_BASIS_PRE_1393 = StakingBasis(
    payout_rule="pre_1393",
    payout_factor=LIVE_PAYOUT_FACTOR,
    mmc_haircut=1.0,
    use_mmc=True,
    label="Pre-1393 Sensitivity (PF=0.5, 1.0x MMC)",
)
DEFAULT_HEADLINE_STAKING_BASIS = STAKING_BASIS_CONSERVATIVE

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
