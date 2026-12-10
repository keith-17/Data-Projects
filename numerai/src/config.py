"""config.py — Centralized mathematical, staking, payout-regime, and sanity-check constants."""

from __future__ import annotations

from dataclasses import dataclass
import pandas as pd

# Staking & wallet mechanics (Numerai Classic overlapping rounds)
# Official Classic V3 runs 64 concurrent daily rounds (5 trading days/week -> 64 / 5 = 12.8 weekly-equivalent rounds).
CLASSIC_CONCURRENT_ROUNDS: int = 12
CLASSIC_DAILY_CONCURRENT_ROUNDS: int = 64
CLASSIC_TRADING_DAYS_PER_WEEK: float = 5.0
CLASSIC_WEEKLY_EFFECTIVE_ROUNDS: float = float(CLASSIC_DAILY_CONCURRENT_ROUNDS) / CLASSIC_TRADING_DAYS_PER_WEEK
CLASSIC_SETTLEMENT_ROUNDS: int = 12
DEFAULT_START_CAPITAL_GBP: float = 1000.0
DEFAULT_PAYOUT_FACTOR: float = 1.0
OFFICIAL_V3_CONTRACT_PAYOUT_FACTOR: float = 1.0
LIVE_PAYOUT_FACTOR: float = 0.5
STRESS_LOW_PAYOUT_FACTOR: float = 0.30
REALISTIC_BMC_PROXY_HAIRCUT: float = 0.25
DEFAULT_ROUND_TRIP_FRICTION_PCT: float = 2.0
DEFAULT_RISK_FREE_RATE_ANNUAL: float = 0.04
UNREALISTIC_CAGR_WARNING_PCT: float = 40.0


@dataclass(frozen=True)
class StakingBasis:
    """Single source of truth for staking P&L simulation settings and report labels."""

    payout_rule: str = "r1399"
    payout_factor: float = LIVE_PAYOUT_FACTOR
    mmc_haircut: float = REALISTIC_BMC_PROXY_HAIRCUT
    use_mmc: bool = True
    concurrent_rounds: float = CLASSIC_WEEKLY_EFFECTIVE_ROUNDS
    settlement_rounds: int = CLASSIC_SETTLEMENT_ROUNDS
    staking_mode: str = "compound"
    round_trip_friction_pct: float = 0.0
    use_fnc_as_ncorr: bool = True
    apply_haircut_to_proxy_only: bool = True
    risk_free_rate_annual: float = DEFAULT_RISK_FREE_RATE_ANNUAL
    simulation_contract: str = (
        "Weekly-era counterfactual scenario (1 era/wk ~= 5 daily Classic rounds, "
        "R_eff=12.8 ~= 64 daily V3 positions, GBP cash-equivalent constant FX unless FX series supplied)"
    )
    label: str = "Realistic Live R1399 (PF=0.5, 0.25x BMC proxy, R=12.8)"


STAKING_BASIS_REALISTIC_LIVE = StakingBasis(
    payout_rule="r1399",
    payout_factor=LIVE_PAYOUT_FACTOR,
    mmc_haircut=REALISTIC_BMC_PROXY_HAIRCUT,
    use_mmc=True,
    concurrent_rounds=CLASSIC_WEEKLY_EFFECTIVE_ROUNDS,
    settlement_rounds=CLASSIC_SETTLEMENT_ROUNDS,
    round_trip_friction_pct=0.0,
    use_fnc_as_ncorr=True,
    apply_haircut_to_proxy_only=True,
    risk_free_rate_annual=DEFAULT_RISK_FREE_RATE_ANNUAL,
    simulation_contract=(
        "Conservative weekly-era counterfactual scenario: R1399 rules, PF=0.50 stress haircut "
        "(vs live V3 contract PF=1.0), 0.25x single-benchmark BMC proxy haircut, R_eff=12.8 "
        "(velocity-matched to 64 daily V3 rounds), measured 5-submission churn when supplied"
    ),
    label="Realistic Live R1399 (PF=0.5, 0.25x BMC proxy, R=12.8)",
)

STAKING_BASIS_V3_CONTRACT = StakingBasis(
    payout_rule="r1399",
    payout_factor=OFFICIAL_V3_CONTRACT_PAYOUT_FACTOR,
    mmc_haircut=1.0,
    use_mmc=True,
    concurrent_rounds=CLASSIC_WEEKLY_EFFECTIVE_ROUNDS,
    settlement_rounds=CLASSIC_SETTLEMENT_ROUNDS,
    round_trip_friction_pct=0.0,
    use_fnc_as_ncorr=True,
    apply_haircut_to_proxy_only=False,
    risk_free_rate_annual=DEFAULT_RISK_FREE_RATE_ANNUAL,
    simulation_contract=(
        "Official Numerai Classic V3 contract formula reference: R1399 rules, PF=1.0 contract factor, "
        "8x NCORR + 32x NMMC (or proxy when unavailable), R_eff=12.8 velocity-matched to 64 daily rounds"
    ),
    label="V3 Contract R1399 (PF=1.0, 1.0x MMC, R=12.8)",
)
STAKING_BASIS_TEXTBOOK = StakingBasis(
    payout_rule="r1393",
    payout_factor=DEFAULT_PAYOUT_FACTOR,
    mmc_haircut=1.0,
    use_mmc=True,
    concurrent_rounds=CLASSIC_WEEKLY_EFFECTIVE_ROUNDS,
    settlement_rounds=CLASSIC_SETTLEMENT_ROUNDS,
    round_trip_friction_pct=0.0,
    use_fnc_as_ncorr=False,
    apply_haircut_to_proxy_only=False,
    risk_free_rate_annual=DEFAULT_RISK_FREE_RATE_ANNUAL,
    simulation_contract=(
        "Textbook R1393 upper reference: PF=1.0, 1.0x un-haircutted contribution, R_eff=12.8, zero churn/friction"
    ),
    label="Textbook R1393 (PF=1.0, 1.0x MMC, R=12.8)",
)
STAKING_BASIS_SCORE_ONLY = StakingBasis(
    payout_rule="r1399",
    payout_factor=LIVE_PAYOUT_FACTOR,
    mmc_haircut=0.0,
    use_mmc=False,
    concurrent_rounds=CLASSIC_WEEKLY_EFFECTIVE_ROUNDS,
    settlement_rounds=CLASSIC_SETTLEMENT_ROUNDS,
    round_trip_friction_pct=0.0,
    use_fnc_as_ncorr=True,
    apply_haircut_to_proxy_only=False,
    risk_free_rate_annual=DEFAULT_RISK_FREE_RATE_ANNUAL,
    simulation_contract=(
        "Score-Only floor: R1399 CORR/FNC only (0x MMC/BMC), PF=0.50 haircut, R_eff=12.8"
    ),
    label="Score-Only R1399 (CORR/FNC only, PF=0.5, R=12.8)",
)
STAKING_BASIS_PRE_1393 = StakingBasis(
    payout_rule="pre_1393",
    payout_factor=LIVE_PAYOUT_FACTOR,
    mmc_haircut=REALISTIC_BMC_PROXY_HAIRCUT,
    use_mmc=True,
    concurrent_rounds=CLASSIC_CONCURRENT_ROUNDS,
    settlement_rounds=CLASSIC_SETTLEMENT_ROUNDS,
    round_trip_friction_pct=0.0,
    use_fnc_as_ncorr=False,
    apply_haircut_to_proxy_only=True,
    risk_free_rate_annual=DEFAULT_RISK_FREE_RATE_ANNUAL,
    simulation_contract="Legacy Pre-1393 sensitivity (3x CORR + 15x MMC, clip [-100%, +100%], PF=0.50, R=12)",
    label="Pre-1393 Sensitivity (PF=0.5, 0.25x BMC proxy, R=12)",
)
DEFAULT_HEADLINE_STAKING_BASIS = STAKING_BASIS_REALISTIC_LIVE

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
