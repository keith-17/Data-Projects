"""risk_utils.py — Plain-English stat-arb stress testing, fat-tail risk, Kelly stake sizing,
rare-event importance sampling, and P&L sensitivity levers for Numerai Classic v6.0.

Designed for data scientists and portfolio reviewers: every statistical diagnostic is paired
with concrete £1,000 wallet business metrics and jargon-free interpretations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import optimize, stats

try:
    from config import (
        CLASSIC_CONCURRENT_ROUNDS,
        CLASSIC_SETTLEMENT_ROUNDS,
        DEFAULT_HEADLINE_STAKING_BASIS,
        DEFAULT_START_CAPITAL_GBP,
        StakingBasis,
    )
except ImportError:
    from .config import (
        CLASSIC_CONCURRENT_ROUNDS,
        CLASSIC_SETTLEMENT_ROUNDS,
        DEFAULT_HEADLINE_STAKING_BASIS,
        DEFAULT_START_CAPITAL_GBP,
        StakingBasis,
    )


# ---------------------------------------------------------------------------
# Internal Helpers (top-level, single-purpose, zero lambdas / zero nested defs)
# ---------------------------------------------------------------------------

def _import_staking_utils() -> Any:
    """Import `utils` lazily to avoid circular imports when `utils` re-exports `risk_utils`."""
    try:
        import utils as staking_utils
    except ImportError:
        from . import utils as staking_utils
    return staking_utils


def _clean_era_series(values: Any) -> pd.Series:
    """Coerce an era-indexed score or return input into a sorted, finite float64 Series."""
    if values is None:
        return pd.Series(dtype=np.float64)
    series = pd.Series(values, dtype=np.float64)
    series = series.replace([np.inf, -np.inf], np.nan).dropna()
    return series.sort_index()


def _annualized_cagr_pct(start_cap: float, end_cap: float, n_eras: int, periods_per_year: float = 52.0) -> float:
    """Compute annualized geometric growth rate (CAGR %) over `n_eras` weekly eras."""
    if start_cap <= 1e-12 or n_eras <= 0:
        return 0.0
    if end_cap <= 1e-12:
        return -100.0
    years = max(float(n_eras) / max(1.0, float(periods_per_year)), 1.0 / max(1.0, float(periods_per_year)))
    ratio = float(end_cap) / float(start_cap)
    return float(((ratio ** (1.0 / years)) - 1.0) * 100.0)


def _compute_parametric_var_cvar(
    returns_pct: np.ndarray,
    *,
    confidence: float = 0.98,
    total_capital: float = DEFAULT_START_CAPITAL_GBP,
) -> Dict[str, float]:
    """Compare Gaussian (bell-curve), Student-t (fat-tail), and empirical VaR / Expected Shortfall (CVaR)."""
    arr = np.asarray(returns_pct, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    alpha = float(np.clip(1.0 - float(confidence), 1e-4, 0.25))
    if len(arr) < 5 or float(np.std(arr)) <= 1e-12:
        return {
            "confidence_pct": round(float(confidence) * 100.0, 1),
            "normal_var_pct": 0.0,
            "normal_var_gbp": 0.0,
            "normal_cvar_pct": 0.0,
            "normal_cvar_gbp": 0.0,
            "student_t_df": float(np.inf),
            "student_t_var_pct": 0.0,
            "student_t_var_gbp": 0.0,
            "student_t_cvar_pct": 0.0,
            "student_t_cvar_gbp": 0.0,
            "empirical_var_pct": 0.0,
            "empirical_var_gbp": 0.0,
            "empirical_cvar_pct": 0.0,
            "empirical_cvar_gbp": 0.0,
            "fat_tail_ratio": 1.0,
        }

    mu = float(np.mean(arr))
    sigma = float(np.std(arr, ddof=1))
    z_a = float(stats.norm.ppf(alpha))
    phi_z = float(stats.norm.pdf(z_a))
    norm_var_pct = float(mu + sigma * z_a)
    norm_cvar_pct = float(mu - sigma * (phi_z / alpha))

    # Empirical historical left tail
    emp_var_pct = float(np.quantile(arr, alpha))
    tail_slice = arr[arr <= emp_var_pct]
    emp_cvar_pct = float(np.mean(tail_slice)) if len(tail_slice) > 0 else emp_var_pct

    # Fat-tail Student-t fit (clamped df >= 2.05 so variance & CVaR remain finite and well-behaved)
    try:
        df_fit, loc_fit, scale_fit = stats.t.fit(arr)
        df_val = float(np.clip(df_fit, 2.05, 100.0))
        scale_val = max(float(scale_fit), 1e-9)
        loc_val = float(loc_fit)
        t_q = float(stats.t.ppf(alpha, df_val))
        t_pdf = float(stats.t.pdf(t_q, df_val))
        t_var_pct = float(loc_val + scale_val * t_q)
        # Closed-form Expected Shortfall for Student-t (df > 1)
        t_cvar_pct = float(loc_val - scale_val * ((df_val + t_q * t_q) / (df_val - 1.0)) * (t_pdf / alpha))
    except Exception:
        df_val = 30.0
        t_var_pct = norm_var_pct
        t_cvar_pct = norm_cvar_pct

    # Guard against numerical inversions where Student-t reports milder tail than Gaussian
    cap_scale = float(total_capital) / 100.0
    norm_loss = max(0.0, -norm_var_pct)
    t_loss = max(0.0, -t_var_pct)
    fat_ratio = (t_loss / norm_loss) if norm_loss > 1e-6 else 1.0

    return {
        "confidence_pct": round(float(confidence) * 100.0, 1),
        "normal_var_pct": round(norm_var_pct, 3),
        "normal_var_gbp": round(norm_var_pct * cap_scale, 2),
        "normal_cvar_pct": round(norm_cvar_pct, 3),
        "normal_cvar_gbp": round(norm_cvar_pct * cap_scale, 2),
        "student_t_df": round(df_val, 2),
        "student_t_var_pct": round(t_var_pct, 3),
        "student_t_var_gbp": round(t_var_pct * cap_scale, 2),
        "student_t_cvar_pct": round(t_cvar_pct, 3),
        "student_t_cvar_gbp": round(t_cvar_pct * cap_scale, 2),
        "empirical_var_pct": round(emp_var_pct, 3),
        "empirical_var_gbp": round(emp_var_pct * cap_scale, 2),
        "empirical_cvar_pct": round(emp_cvar_pct, 3),
        "empirical_cvar_gbp": round(emp_cvar_pct * cap_scale, 2),
        "fat_tail_ratio": round(float(fat_ratio), 2),
    }


def _evaluate_stake_fraction_negative_cagr(
    fraction: float,
    *,
    per_era_corr: pd.Series,
    per_era_mmc: Optional[pd.Series],
    mmc_is_proxy: bool,
    basis: StakingBasis,
    total_capital: float,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]],
    neutral_churn: Optional[Union[float, pd.Series]],
) -> float:
    """Objective helper for `scipy.optimize.minimize_scalar`: returns negative CAGR (%) at `fraction`."""
    su = _import_staking_utils()
    f_val = float(np.clip(fraction, 0.05, 1.0))
    pnl = su.simulate_variant_pnl(
        per_era_corr,
        basis=basis,
        per_era_mmc=per_era_mmc,
        mmc_is_proxy=mmc_is_proxy,
        total_capital=total_capital,
        era_dates=era_dates,
        neutral_churn=neutral_churn,
        stake_fraction=f_val,
    )
    n_eras = max(1, len(pnl["round_returns"]))
    return -_annualized_cagr_pct(total_capital, float(pnl["end_capital"]), n_eras)


def _format_era_label(era_val: Any, era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]]) -> str:
    """Format an era index with its calendar date when available."""
    if era_val is None:
        return "N/A"
    if era_dates is not None:
        date_map = era_dates.to_dict() if isinstance(era_dates, pd.Series) else dict(era_dates)
        raw_dt = date_map.get(era_val)
        if raw_dt is not None and pd.notna(raw_dt):
            ts = pd.to_datetime(raw_dt, errors="coerce")
            if pd.notna(ts):
                return f"Era {era_val} ({ts.strftime('%Y-%m')})"
    return f"Era {era_val}"


def _build_stress_verdict(
    *,
    combined_end_gbp: float,
    total_capital: float,
    fat_tail_ratio: float,
    worst_streak_gbp: float,
) -> Tuple[str, str]:
    """Classify overall stress resilience into a simple traffic-light status + plain-English note."""
    surv_pct = (combined_end_gbp / max(total_capital, 1e-9)) * 100.0
    if surv_pct >= 55.0 and abs(worst_streak_gbp) < 0.15 * total_capital and fat_tail_ratio <= 1.6:
        status = "RESILIENT"
    elif surv_pct >= 40.0 and abs(worst_streak_gbp) < 0.30 * total_capital:
        status = "CAUTION"
    else:
        status = "FRAGILE"
    note = (
        f"Combined liquidity drought leaves £{combined_end_gbp:,.2f} ({surv_pct:.1f}% of £{total_capital:,.0f}), "
        f"worst losing streak burned £{worst_streak_gbp:,.2f}, and fat-tail 98% loss is {fat_tail_ratio:.2f}x "
        f"the normal bell-curve estimate."
    )
    return status, note


# ---------------------------------------------------------------------------
# 1. Prediction Turnover (Neutral Churn) & Kadane Worst Burn Streak
# ---------------------------------------------------------------------------

def compute_per_era_prediction_churn(
    predictions: Any,
    eras: Any,
    tickers: Optional[Any] = None,
) -> pd.Series:
    """Compute consecutive-era prediction turnover `1 - rank_corr(pred_t, pred_{t-1})` across shared tickers.

    Returns a per-era `pd.Series` in `[0.0, 1.0]` suitable for `neutral_churn` in R1399+ staking
    simulations. If `tickers` is omitted or has no overlap between adjacent eras, returns an empty Series.
    """
    preds_arr = np.asarray(predictions, dtype=np.float64).ravel()
    eras_arr = np.asarray(eras).ravel()
    if tickers is None or len(preds_arr) == 0 or len(preds_arr) != len(eras_arr):
        return pd.Series(dtype=np.float64, name="neutral_churn")
    tk_arr = np.asarray(tickers).ravel()
    if len(tk_arr) != len(preds_arr):
        return pd.Series(dtype=np.float64, name="neutral_churn")

    frame = pd.DataFrame({"era": eras_arr, "ticker": tk_arr, "pred": preds_arr})
    frame = frame.dropna(subset=["era", "ticker", "pred"])
    if frame.empty:
        return pd.Series(dtype=np.float64, name="neutral_churn")

    churn_by_era: Dict[Any, float] = {}
    prev_ranks: Optional[pd.Series] = None
    for era_key, grp in frame.groupby("era", sort=True):
        cur_s = grp.groupby("ticker", sort=False)["pred"].mean()
        if len(cur_s) < 3:
            churn_by_era[era_key] = 0.0
            prev_ranks = None
            continue
        cur_ranks = cur_s.rank(pct=True)
        if prev_ranks is None:
            churn_by_era[era_key] = 0.0
        else:
            common = cur_ranks.index.intersection(prev_ranks.index)
            if len(common) < 3:
                churn_by_era[era_key] = 0.0
            else:
                a = cur_ranks.loc[common].to_numpy(dtype=np.float64)
                b = prev_ranks.loc[common].to_numpy(dtype=np.float64)
                sa = float(np.std(a))
                sb = float(np.std(b))
                if sa <= 1e-12 or sb <= 1e-12:
                    corr_val = 1.0
                else:
                    corr_val = float(np.corrcoef(a, b)[0, 1])
                    if not np.isfinite(corr_val):
                        corr_val = 1.0
                churn_by_era[era_key] = float(np.clip(1.0 - corr_val, 0.0, 1.0))
        prev_ranks = cur_ranks

    return pd.Series(churn_by_era, dtype=np.float64, name="neutral_churn").sort_index()


def compute_worst_burn_streak_kadane(
    era_values: Any,
    *,
    is_currency: bool = False,
) -> Dict[str, Any]:
    """Find the worst contiguous losing streak in O(T) time via Kadane's algorithm (Joshi Q5.10).

    Works on either per-era CORR (`is_currency=False`) or per-era wallet P&L in £ (`is_currency=True`).
    Returns exact start/end eras, duration, cumulative loss (negative number), and a plain-English summary.
    """
    series = _clean_era_series(era_values)
    if series.empty:
        return {
            "has_losing_streak": False,
            "streak_len_eras": 0,
            "start_era": None,
            "end_era": None,
            "cumulative_loss": 0.0,
            "avg_loss_per_era": 0.0,
            "plain_english_summary": "No losing streak observed (empty series).",
        }

    vals = series.to_numpy(dtype=np.float64)
    idx_list = series.index.tolist()
    # Maximize negated values -> finds contiguous subarray with largest total burn
    neg_vals = -vals

    best_burn = 0.0
    best_start = -1
    best_end = -1
    cur_burn = 0.0
    cur_start = 0

    for pos, burn_val in enumerate(neg_vals):
        if cur_burn + burn_val > burn_val:
            cur_burn = cur_burn + burn_val
        else:
            cur_burn = float(burn_val)
            cur_start = pos
        if cur_burn > best_burn:
            best_burn = cur_burn
            best_start = cur_start
            best_end = pos

    if best_start < 0 or best_burn <= 1e-12:
        return {
            "has_losing_streak": False,
            "streak_len_eras": 0,
            "start_era": None,
            "end_era": None,
            "cumulative_loss": 0.0,
            "avg_loss_per_era": 0.0,
            "plain_english_summary": "Zero losing streaks — every era was flat or profitable.",
        }

    streak_len = int(best_end - best_start + 1)
    cum_loss = -float(best_burn)
    avg_loss = cum_loss / float(streak_len)
    start_era = idx_list[best_start]
    end_era = idx_list[best_end]

    if is_currency:
        summary = (
            f"Worst losing streak: {streak_len} consecutive era(s) (Eras {start_era}–{end_era}), "
            f"burning £{abs(cum_loss):,.2f} (avg £{avg_loss:,.2f}/era)."
        )
    else:
        summary = (
            f"Worst CORR losing streak: {streak_len} consecutive era(s) (Eras {start_era}–{end_era}), "
            f"cumulative CORR {cum_loss:+.4f} (avg {avg_loss:+.4f}/era)."
        )

    return {
        "has_losing_streak": True,
        "streak_len_eras": streak_len,
        "start_era": start_era,
        "end_era": end_era,
        "cumulative_loss": round(cum_loss, 2 if is_currency else 5),
        "avg_loss_per_era": round(avg_loss, 2 if is_currency else 5),
        "plain_english_summary": summary,
    }


# ---------------------------------------------------------------------------
# 2. Turbulence / Market-Stress Regime Slicing (Joshi Q2.49)
# ---------------------------------------------------------------------------

def compute_turbulence_regime_analysis(
    era_corrs_by_variant: Mapping[str, Any],
    *,
    primary_variant: Optional[str] = None,
    benchmark_era_corrs: Optional[Any] = None,
    mmc_by_variant: Optional[Mapping[str, Any]] = None,
    basis: StakingBasis = DEFAULT_HEADLINE_STAKING_BASIS,
    total_capital: float = DEFAULT_START_CAPITAL_GBP,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    neutral_churn_by_variant: Optional[Mapping[str, Any]] = None,
    stress_quantile: float = 0.20,
    calm_quantile: float = 0.80,
) -> Dict[str, Any]:
    """Slice validation performance & £1,000 wallet impact into Stress, Normal, and Calm market regimes.

    Uses `benchmark_era_corrs` (e.g. Numerai v6 Benchmark Ceiling) as an external market-health indicator
    when provided; otherwise uses the primary variant's own era distribution as a self-stress fallback.
    """
    su = _import_staking_utils()
    clean_map: Dict[str, pd.Series] = {}
    for v_name, raw_s in era_corrs_by_variant.items():
        cs = _clean_era_series(raw_s)
        if len(cs) >= 5:
            clean_map[str(v_name)] = cs

    if not clean_map:
        return {
            "regime_df": pd.DataFrame(),
            "regime_source": "none",
            "regime_labels": pd.Series(dtype=object),
            "primary_variant": primary_variant,
            "verdict_status": "CAUTION",
            "plain_english_summary": "Insufficient eras to evaluate market turbulence regimes.",
        }

    target_primary = str(primary_variant) if (primary_variant and str(primary_variant) in clean_map) else next(iter(clean_map))

    bench_s = _clean_era_series(benchmark_era_corrs)
    if len(bench_s) >= 5:
        thermometer = bench_s
        regime_source = "Numerai v6 Benchmark Era CORR (external market health)"
    else:
        thermometer = clean_map[target_primary]
        regime_source = f"{target_primary} Era CORR (internal self-stress fallback)"

    q_lo = float(np.clip(stress_quantile, 0.05, 0.40))
    q_hi = float(np.clip(calm_quantile, 0.60, 0.95))
    lo_cut = float(np.quantile(thermometer.to_numpy(dtype=np.float64), q_lo))
    hi_cut = float(np.quantile(thermometer.to_numpy(dtype=np.float64), q_hi))

    stress_label = f"Market Stress (Worst {int(round(q_lo * 100))}%)"
    normal_label = f"Normal Market (Mid {int(round((q_hi - q_lo) * 100))}%)"
    calm_label = f"Calm / Tailwind (Top {int(round((1.0 - q_hi) * 100))}%)"
    ordered_regimes = (stress_label, normal_label, calm_label)

    therm_vals = thermometer.to_numpy(dtype=np.float64)
    label_arr = np.where(therm_vals <= lo_cut, stress_label, np.where(therm_vals >= hi_cut, calm_label, normal_label))
    regime_labels = pd.Series(label_arr, index=thermometer.index, name="market_regime")

    mmc_map = mmc_by_variant or {}
    churn_map = neutral_churn_by_variant or {}
    rows: List[Dict[str, Any]] = []

    for v_name, corr_s in clean_map.items():
        v_mmc = mmc_map.get(v_name)
        v_churn = churn_map.get(v_name)
        pnl_res = su.simulate_variant_pnl(
            corr_s,
            basis=basis,
            per_era_mmc=v_mmc,
            mmc_is_proxy=True,
            total_capital=total_capital,
            era_dates=era_dates,
            neutral_churn=v_churn,
        )
        round_pnls = pd.Series(pnl_res["round_pnls_gbp"], dtype=np.float64)
        round_rets = pd.Series(pnl_res["round_returns"], dtype=np.float64)
        common_idx = corr_s.index.intersection(regime_labels.index)
        if len(common_idx) == 0:
            continue
        aligned_reg = regime_labels.loc[common_idx]
        aligned_corr = corr_s.loc[common_idx]
        aligned_gbp = round_pnls.reindex(common_idx).fillna(0.0)
        aligned_ret = round_rets.reindex(common_idx).fillna(0.0)
        aligned_mmc = (
            _clean_era_series(v_mmc).reindex(common_idx)
            if v_mmc is not None and len(_clean_era_series(v_mmc)) > 0
            else pd.Series(np.nan, index=common_idx, dtype=np.float64)
        )

        for reg_name in ordered_regimes:
            mask = (aligned_reg == reg_name).to_numpy()
            n_e = int(np.sum(mask))
            if n_e == 0:
                continue
            c_sub = aligned_corr.to_numpy(dtype=np.float64)[mask]
            g_sub = aligned_gbp.to_numpy(dtype=np.float64)[mask]
            r_sub = aligned_ret.to_numpy(dtype=np.float64)[mask]
            m_sub = aligned_mmc.to_numpy(dtype=np.float64)[mask]
            m_fin = m_sub[np.isfinite(m_sub)]
            std_c = float(np.std(c_sub, ddof=1)) if n_e >= 2 else 0.0
            sr_c = float(np.mean(c_sub) / std_c) if std_c > 1e-12 else 0.0
            rows.append({
                "variant": v_name,
                "regime": reg_name,
                "n_eras": n_e,
                "mean_corr": round(float(np.mean(c_sub)), 4),
                "positive_era_pct": round(float(np.mean(c_sub > 0.0) * 100.0), 1),
                "sharpe": round(sr_c, 3),
                "mean_mmc": round(float(np.mean(m_fin)), 4) if len(m_fin) > 0 else float(np.nan),
                "avg_round_return_pct": round(float(np.mean(r_sub) * 100.0), 2),
                "avg_gbp_per_era": round(float(np.mean(g_sub)), 2),
                "cumulative_gbp_impact": round(float(np.sum(g_sub)), 2),
                "worst_era_gbp": round(float(np.min(g_sub)), 2),
            })

    regime_df = pd.DataFrame(rows)
    verdict_status = "CAUTION"
    summary = "Insufficient stress-regime observations for verdict."
    if not regime_df.empty:
        p_stress = regime_df.loc[
            (regime_df["variant"] == target_primary) & (regime_df["regime"] == stress_label)
        ]
        p_normal = regime_df.loc[
            (regime_df["variant"] == target_primary) & (regime_df["regime"] == normal_label)
        ]
        if not p_stress.empty:
            s_corr = float(p_stress["mean_corr"].to_numpy()[0])
            s_gbp = float(p_stress["cumulative_gbp_impact"].to_numpy()[0])
            s_hit = float(p_stress["positive_era_pct"].to_numpy()[0])
            n_gbp = float(p_normal["cumulative_gbp_impact"].to_numpy()[0]) if not p_normal.empty else 0.0
            if s_corr > 0.002 and s_gbp >= 0.0:
                verdict_status = "RESILIENT"
                summary = (
                    f"{target_primary} holds up during Market Stress: mean CORR {s_corr:+.4f} "
                    f"({s_hit:.0f}% winning eras), earning £{s_gbp:+,.2f} during the worst 20% market eras "
                    f"(vs. £{n_gbp:+,.2f} in normal eras)."
                )
            elif s_corr >= -0.002 and s_gbp > -0.05 * total_capital:
                verdict_status = "CAUTION"
                summary = (
                    f"{target_primary} softens during Market Stress: mean CORR {s_corr:+.4f} "
                    f"({s_hit:.0f}% winning eras), P&L impact £{s_gbp:+,.2f} across the worst 20% market eras "
                    f"(most profits come from normal/calm periods: £{n_gbp:+,.2f} in normal eras)."
                )
            else:
                verdict_status = "FRAGILE"
                summary = (
                    f"{target_primary} struggles in Market Stress: mean CORR {s_corr:+.4f} "
                    f"({s_hit:.0f}% winning eras), burning £{s_gbp:+,.2f} during the worst 20% market eras."
                )

    return {
        "regime_df": regime_df,
        "regime_source": regime_source,
        "regime_labels": regime_labels,
        "ordered_regimes": ordered_regimes,
        "stress_cutoff": round(lo_cut, 5),
        "calm_cutoff": round(hi_cut, 5),
        "primary_variant": target_primary,
        "verdict_status": verdict_status,
        "plain_english_summary": summary,
    }


def plot_turbulence_regime_dashboard(
    regime_result: Mapping[str, Any],
    *,
    primary_variant: Optional[str] = None,
    max_variants: int = 4,
    title_prefix: str = "",
    save_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Plot a 2-panel digestible dashboard: Model Skill (CORR) & Business Impact (£) across Market Weather."""
    import matplotlib.pyplot as plt

    regime_df = regime_result.get("regime_df")
    if regime_df is None or len(regime_df) == 0:
        return dict(regime_result)

    ordered_regimes = list(regime_result.get("ordered_regimes", regime_df["regime"].unique().tolist()))
    target_primary = str(primary_variant or regime_result.get("primary_variant", ""))
    all_variants = regime_df["variant"].drop_duplicates().tolist()
    selected_variants: List[str] = []
    if target_primary in all_variants:
        selected_variants.append(target_primary)
    for v_name in all_variants:
        if v_name not in selected_variants and len(selected_variants) < max(1, int(max_variants)):
            selected_variants.append(v_name)

    sub_df = regime_df.loc[regime_df["variant"].isin(selected_variants)].copy()
    palette = ["#0f766e", "#2563eb", "#d97706", "#64748b", "#7c3aed"]
    short_labels = ["Market Stress\n(Worst 20%)", "Normal Market\n(Mid 60%)", "Calm / Tailwind\n(Top 20%)"]
    x_pos = np.arange(len(ordered_regimes), dtype=np.float64)
    n_v = max(1, len(selected_variants))
    bar_w = min(0.24, 0.72 / float(n_v))

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.8))
    status = str(regime_result.get("verdict_status", "CAUTION"))
    status_color = {"RESILIENT": "#15803d", "CAUTION": "#b45309", "FRAGILE": "#b91c1c"}.get(status, "#334155")

    for v_idx, v_name in enumerate(selected_variants):
        offset = (v_idx - 0.5 * (n_v - 1)) * bar_w
        v_sub = sub_df.loc[sub_df["variant"] == v_name].set_index("regime")
        corr_vals = [float(v_sub.loc[r, "mean_corr"]) if r in v_sub.index else 0.0 for r in ordered_regimes]
        gbp_vals = [float(v_sub.loc[r, "cumulative_gbp_impact"]) if r in v_sub.index else 0.0 for r in ordered_regimes]
        hit_vals = [float(v_sub.loc[r, "positive_era_pct"]) if r in v_sub.index else 0.0 for r in ordered_regimes]
        color = palette[v_idx % len(palette)]
        lbl = f"{v_name} (Winner)" if v_name == target_primary else v_name

        bars_l = axes[0].bar(x_pos + offset, corr_vals, width=bar_w * 0.92, color=color, alpha=0.90, label=lbl)
        bars_r = axes[1].bar(x_pos + offset, gbp_vals, width=bar_w * 0.92, color=color, alpha=0.90, label=lbl)

        if v_name == target_primary:
            for b_rect, c_v, h_v in zip(bars_l, corr_vals, hit_vals):
                va = "bottom" if c_v >= 0.0 else "top"
                axes[0].text(
                    b_rect.get_x() + b_rect.get_width() / 2.0,
                    c_v,
                    f"{c_v:+.4f}\n({h_v:.0f}% win)",
                    ha="center",
                    va=va,
                    fontsize=8.5,
                    fontweight="bold",
                    color="#0f172a",
                )
            for b_rect, g_v in zip(bars_r, gbp_vals):
                va = "bottom" if g_v >= 0.0 else "top"
                axes[1].text(
                    b_rect.get_x() + b_rect.get_width() / 2.0,
                    g_v,
                    f"£{g_v:+,.1f}",
                    ha="center",
                    va=va,
                    fontsize=8.5,
                    fontweight="bold",
                    color="#0f172a",
                )

    axes[0].axhline(0.0, color="#334155", linewidth=1.0, linestyle="--")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(short_labels[: len(ordered_regimes)], fontsize=9.5)
    axes[0].set_ylabel("Mean Validation CORR", fontsize=10)
    axes[0].set_title("Model Skill Across Market Weather (CORR & Win Rate)", fontsize=11, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8.5, frameon=True)

    axes[1].axhline(0.0, color="#334155", linewidth=1.0, linestyle="--")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(short_labels[: len(ordered_regimes)], fontsize=9.5)
    axes[1].set_ylabel("Cumulative Staking Impact (£ on £1,000 Wallet)", fontsize=10)
    axes[1].set_title("Business Impact Across Market Weather (£)", fontsize=11, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8.5, frameon=True)

    prefix = f"{title_prefix} — " if title_prefix else ""
    fig.suptitle(
        f"{prefix}Market Turbulence & Weather-Regime Stress Check  [{status}]\n"
        f"Regime Source: {regime_result.get('regime_source', '')}",
        fontsize=12,
        fontweight="bold",
        color=status_color,
        y=1.02,
    )
    fig.text(
        0.5,
        -0.04,
        str(regime_result.get("plain_english_summary", "")),
        ha="center",
        fontsize=9.5,
        color="#1e293b",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#f8fafc", "edgecolor": status_color, "linewidth": 1.2},
    )
    fig.tight_layout()
    if save_path is not None:
        out_p = Path(save_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    return dict(regime_result)


# ---------------------------------------------------------------------------
# 3. Fat-Tail VaR / CVaR, Kadane Burn Streak & Liquidity-Drought Stress Suite
# ---------------------------------------------------------------------------

def compute_tail_risk_and_stress_suite(
    per_era_corr: pd.Series,
    *,
    per_era_mmc: Optional[pd.Series] = None,
    mmc_is_proxy: bool = False,
    basis: StakingBasis = DEFAULT_HEADLINE_STAKING_BASIS,
    total_capital: float = DEFAULT_START_CAPITAL_GBP,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    neutral_churn: Optional[Union[float, pd.Series]] = None,
    nmr_crash_pct: float = -50.0,
    pf_collapse_factor: float = 0.25,
    friction_pct: float = 2.0,
) -> Dict[str, Any]:
    """Compute Gaussian vs. Student-t fat-tail VaR/CVaR, Kadane burn streak, and liquidity-drought shocks.

    Translates Joshi Q2.29 (VaR & fat tails), Q2.49 (transaction friction & LTCM liquidity drought), and
    Q5.10 (Kadane worst contiguous losing streak) into plain-English £1,000 Numerai staking metrics.
    """
    su = _import_staking_utils()
    corr_s = _clean_era_series(per_era_corr)
    cap = max(1.0, float(total_capital))
    if corr_s.empty:
        return {
            "tail_risk_df": pd.DataFrame(),
            "stress_scenarios_df": pd.DataFrame(),
            "kadane_corr": compute_worst_burn_streak_kadane(corr_s, is_currency=False),
            "kadane_gbp": compute_worst_burn_streak_kadane(corr_s, is_currency=True),
            "baseline_pnl": {},
            "weekly_pnl_gbp": pd.Series(dtype=np.float64),
            "student_t_df": float(np.inf),
            "fat_tail_ratio_98": 1.0,
            "verdict_status": "CAUTION",
            "plain_english_summary": "No validation eras available for tail-risk stress testing.",
        }

    # 1. Baseline Realistic Live simulation (matching headline StakingBasis)
    base_pnl = su.simulate_variant_pnl(
        corr_s,
        basis=basis,
        per_era_mmc=per_era_mmc,
        mmc_is_proxy=mmc_is_proxy,
        total_capital=cap,
        era_dates=era_dates,
        neutral_churn=None,
    )
    weekly_gbp = pd.Series(base_pnl["round_pnls_gbp"], dtype=np.float64)
    weekly_ret_pct = (weekly_gbp / cap) * 100.0

    # 2. Fat-tail VaR & Expected Shortfall (CVaR) at 98% (1-in-50 weeks) and 99% (1-in-100 weeks)
    tail_98 = _compute_parametric_var_cvar(weekly_ret_pct.to_numpy(dtype=np.float64), confidence=0.98, total_capital=cap)
    tail_99 = _compute_parametric_var_cvar(weekly_ret_pct.to_numpy(dtype=np.float64), confidence=0.99, total_capital=cap)
    tail_risk_df = pd.DataFrame([tail_98, tail_99])

    # 3. Kadane worst contiguous burn streak (in both CORR and £)
    kadane_corr = compute_worst_burn_streak_kadane(corr_s, is_currency=False)
    kadane_gbp = compute_worst_burn_streak_kadane(weekly_gbp, is_currency=True)

    # 4. Liquidity-Drought & Real-World Friction Stress Scenarios (12-week lockup reality check)
    eff_churn_input = neutral_churn
    if eff_churn_input is None:
        eff_churn_label = "No measured churn (assumed 0.15 stress turnover)"
        stress_churn_val: Union[float, pd.Series] = 0.15
    else:
        if isinstance(eff_churn_input, pd.Series) and len(eff_churn_input.dropna()) > 0:
            mean_ch = float(eff_churn_input.dropna().mean())
            eff_churn_label = f"Measured prediction churn (avg {mean_ch:.3f})"
            stress_churn_val = eff_churn_input
        else:
            stress_churn_val = float(eff_churn_input)
            eff_churn_label = f"Provided churn ({stress_churn_val:.3f})"

    # Apply R1399 churn rule counterfactually across all eras in the friction scenario so its cost is visible
    churn_basis = StakingBasis(
        payout_rule="r1399",
        payout_factor=float(basis.payout_factor),
        mmc_haircut=float(basis.mmc_haircut),
        use_mmc=bool(basis.use_mmc),
        concurrent_rounds=int(basis.concurrent_rounds),
        settlement_rounds=int(basis.settlement_rounds),
        staking_mode=str(basis.staking_mode),
        label=f"Churn + {friction_pct:g}% FX Spread",
    )
    pnl_churn = su.simulate_variant_pnl(
        corr_s,
        basis=churn_basis,
        per_era_mmc=per_era_mmc,
        mmc_is_proxy=mmc_is_proxy,
        total_capital=cap,
        era_dates=era_dates,
        neutral_churn=stress_churn_val,
        round_trip_friction_pct=float(friction_pct),
    )

    pf_low = min(float(pf_collapse_factor), float(basis.payout_factor))
    pf_basis = StakingBasis(
        payout_rule=str(basis.payout_rule),
        payout_factor=pf_low,
        mmc_haircut=float(basis.mmc_haircut),
        use_mmc=bool(basis.use_mmc),
        concurrent_rounds=int(basis.concurrent_rounds),
        settlement_rounds=int(basis.settlement_rounds),
        staking_mode=str(basis.staking_mode),
        label=f"Pool Crowding (PF={pf_low:g})",
    )
    pnl_pf = su.simulate_variant_pnl(
        corr_s,
        basis=pf_basis,
        per_era_mmc=per_era_mmc,
        mmc_is_proxy=mmc_is_proxy,
        total_capital=cap,
        era_dates=era_dates,
        neutral_churn=None,
    )

    # Synthetic NMR/GBP crash curve: starts at £10/NMR and crashes smoothly into the worst burn window
    n_e = len(corr_s)
    crash_mult = max(0.10, 1.0 + float(nmr_crash_pct) / 100.0)
    fx_path = np.full(n_e, 10.0, dtype=np.float64)
    crash_start = max(0, n_e // 2)
    crash_span = max(1, min(12, n_e - crash_start))
    fx_path[crash_start : crash_start + crash_span] = np.linspace(10.0, 10.0 * crash_mult, crash_span)
    if crash_start + crash_span < n_e:
        fx_path[crash_start + crash_span :] = 10.0 * crash_mult
    fx_series = pd.Series(fx_path, index=corr_s.index, dtype=np.float64)

    pnl_fx = su.simulate_variant_pnl(
        corr_s,
        basis=basis,
        per_era_mmc=per_era_mmc,
        mmc_is_proxy=mmc_is_proxy,
        total_capital=cap,
        era_dates=era_dates,
        nmr_gbp_prices=fx_series,
    )

    combined_basis = StakingBasis(
        payout_rule="r1399",
        payout_factor=pf_low,
        mmc_haircut=float(basis.mmc_haircut),
        use_mmc=bool(basis.use_mmc),
        concurrent_rounds=int(basis.concurrent_rounds),
        settlement_rounds=int(basis.settlement_rounds),
        staking_mode=str(basis.staking_mode),
        label="Combined Liquidity Drought",
    )
    pnl_combined = su.simulate_variant_pnl(
        corr_s,
        basis=combined_basis,
        per_era_mmc=per_era_mmc,
        mmc_is_proxy=mmc_is_proxy,
        total_capital=cap,
        era_dates=era_dates,
        neutral_churn=stress_churn_val,
        nmr_gbp_prices=fx_series,
        round_trip_friction_pct=float(friction_pct),
    )

    scenario_specs = [
        ("1. Baseline Realistic Live", "Headline PF & MMC rules (no extra FX/spread shock)", base_pnl),
        (f"2. Churn + {friction_pct:g}% Spread Friction", f"{eff_churn_label} + {friction_pct:g}% NMR buy/sell spread", pnl_churn),
        (f"3. Pool Crowding (PF={pf_low:g})", "Numerai stake pool doubles -> payout factor cut", pnl_pf),
        (f"4. NMR Crash ({nmr_crash_pct:+.0f}% GBP)", "NMR token halves in GBP while capital is locked 12w", pnl_fx),
        ("5. Combined Liquidity Drought", f"Churn + {friction_pct:g}% spread + PF={pf_low:g} + NMR {nmr_crash_pct:+.0f}%", pnl_combined),
    ]
    scenario_rows: List[Dict[str, Any]] = []
    for s_name, s_desc, s_pnl in scenario_specs:
        end_gbp = float(s_pnl["end_capital"])
        ret_pct = ((end_gbp - cap) / cap) * 100.0
        scenario_rows.append({
            "scenario": s_name,
            "what_happens": s_desc,
            "end_capital_gbp": round(end_gbp, 2),
            "net_profit_gbp": round(end_gbp - cap, 2),
            "total_return_pct": round(ret_pct, 2),
            "worst_dip_pct": round(float(s_pnl["money_drawdown_pct"]), 2),
        })
    stress_df = pd.DataFrame(scenario_rows)

    verdict_status, verdict_note = _build_stress_verdict(
        combined_end_gbp=float(pnl_combined["end_capital"]),
        total_capital=cap,
        fat_tail_ratio=float(tail_98["fat_tail_ratio"]),
        worst_streak_gbp=float(kadane_gbp["cumulative_loss"]),
    )

    return {
        "tail_risk_df": tail_risk_df,
        "stress_scenarios_df": stress_df,
        "kadane_corr": kadane_corr,
        "kadane_gbp": kadane_gbp,
        "baseline_pnl": base_pnl,
        "weekly_pnl_gbp": weekly_gbp,
        "student_t_df": float(tail_98["student_t_df"]),
        "fat_tail_ratio_98": float(tail_98["fat_tail_ratio"]),
        "verdict_status": verdict_status,
        "plain_english_summary": verdict_note,
    }


def plot_tail_risk_and_stress_dashboard(
    stress_result: Mapping[str, Any],
    *,
    variant_name: str = "Winner",
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    title_prefix: str = "",
    save_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Plot a 2x2 digestible dashboard: Fat-Tail VaR/CVaR, Kadane Losing Streak, Liquidity-Drought Waterfall & Verdict."""
    import matplotlib.pyplot as plt

    tail_df = stress_result.get("tail_risk_df")
    stress_df = stress_result.get("stress_scenarios_df")
    weekly_gbp = stress_result.get("weekly_pnl_gbp")
    base_pnl = stress_result.get("baseline_pnl", {})
    kadane_gbp = stress_result.get("kadane_gbp", {})

    if tail_df is None or len(tail_df) == 0 or stress_df is None or len(stress_df) == 0:
        return dict(stress_result)

    status = str(stress_result.get("verdict_status", "CAUTION"))
    status_color = {"RESILIENT": "#15803d", "CAUTION": "#b45309", "FRAGILE": "#b91c1c"}.get(status, "#334155")
    t98 = tail_df.loc[tail_df["confidence_pct"] == 98.0]
    row98 = t98.to_dict(orient="records")[0] if not t98.empty else tail_df.to_dict(orient="records")[0]
    t99 = tail_df.loc[tail_df["confidence_pct"] == 99.0]
    row99 = t99.to_dict(orient="records")[0] if not t99.empty else row98

    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5))

    # --- Panel 1 (Top-Left): Weekly Wallet P&L Distribution + Bell Curve vs Fat-Tail Fit ---
    ax0 = axes[0, 0]
    w_vals = np.asarray(weekly_gbp, dtype=np.float64)
    w_vals = w_vals[np.isfinite(w_vals)]
    if len(w_vals) >= 5 and float(np.std(w_vals)) > 1e-12:
        ax0.hist(w_vals, bins=min(30, max(10, len(w_vals) // 6)), density=True, color="#93c5fd", alpha=0.55, edgecolor="#1d4ed8", label="Actual Weekly P&L (£)")
        x_grid = np.linspace(float(np.min(w_vals)) * 1.25, float(np.max(w_vals)) * 1.15, 250)
        mu_g, sig_g = float(np.mean(w_vals)), float(np.std(w_vals, ddof=1))
        ax0.plot(x_grid, stats.norm.pdf(x_grid, loc=mu_g, scale=sig_g), color="#475569", linestyle="--", linewidth=1.8, label="Bell-Curve (Normal) Fit")
        try:
            df_t, loc_t, scale_t = stats.t.fit(w_vals)
            df_t = float(np.clip(df_t, 2.05, 100.0))
            ax0.plot(x_grid, stats.t.pdf(x_grid, df_t, loc=loc_t, scale=max(float(scale_t), 1e-9)), color="#dc2626", linewidth=2.2, label=f"Fat-Tail Fit (Student-t, df={df_t:.1f})")
        except Exception:
            pass
        ax0.axvline(float(row98["normal_var_gbp"]), color="#475569", linestyle=":", linewidth=1.6, label=f"98% VaR Bell-Curve: £{row98['normal_var_gbp']:+.2f}")
        ax0.axvline(float(row98["student_t_var_gbp"]), color="#dc2626", linestyle="-.", linewidth=1.8, label=f"98% VaR Fat-Tail: £{row98['student_t_var_gbp']:+.2f}")
        ax0.axvline(float(row98["student_t_cvar_gbp"]), color="#7f1d1d", linestyle="-", linewidth=1.8, label=f"98% Tail Avg (CVaR): £{row98['student_t_cvar_gbp']:+.2f}")
    ax0.set_title("Weekly P&L Tail Risk: Bell Curve vs. Real Fat Tails (1-in-50 Week)", fontsize=10.5, fontweight="bold")
    ax0.set_xlabel("Single-Round Realized P&L (£ on £1,000 Wallet)")
    ax0.set_ylabel("Density")
    ax0.grid(alpha=0.25)
    ax0.legend(fontsize=8.0, loc="upper right", frameon=True)

    # --- Panel 2 (Top-Right): Worst Contiguous Losing Streak (Kadane Spotlight) ---
    ax1 = axes[0, 1]
    eq_curve = pd.Series(base_pnl.get("equity_curve", pd.Series(dtype=np.float64)), dtype=np.float64)
    start_cap = float(base_pnl.get("start_capital", DEFAULT_START_CAPITAL_GBP))
    if not eq_curve.empty:
        x_idx = np.arange(len(eq_curve))
        ax1.plot(x_idx, eq_curve.to_numpy(dtype=np.float64), color="#0f766e", linewidth=2.0, label="Wallet Equity (£)")
        ax1.axhline(start_cap, color="#64748b", linestyle="--", linewidth=1.0, label=f"Start (£{start_cap:,.0f})")
        if bool(kadane_gbp.get("has_losing_streak", False)):
            idx_list = eq_curve.index.tolist()
            s_era = kadane_gbp.get("start_era")
            e_era = kadane_gbp.get("end_era")
            if s_era in idx_list and e_era in idx_list:
                s_pos = idx_list.index(s_era)
                e_pos = idx_list.index(e_era)
                ax1.axvspan(s_pos, max(e_pos, s_pos + 0.6), color="#ef4444", alpha=0.22, label=f"Worst Losing Streak ({kadane_gbp['streak_len_eras']}e)")
                ax1.annotate(
                    f"Worst Burn Streak:\n{kadane_gbp['streak_len_eras']} eras | £{kadane_gbp['cumulative_loss']:+,.2f}",
                    xy=((s_pos + e_pos) / 2.0, float(eq_curve.to_numpy(dtype=np.float64)[e_pos])),
                    xytext=(0.04, 0.86),
                    textcoords="axes fraction",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#991b1b",
                    bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fef2f2", "edgecolor": "#dc2626"},
                    arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.2},
                )
        tick_step = max(1, len(eq_curve) // 6)
        tick_pos = list(range(0, len(eq_curve), tick_step))
        ax1.set_xticks(tick_pos)
        ax1.set_xticklabels([str(eq_curve.index[p]) for p in tick_pos], fontsize=8.5)
    ax1.set_title("Worst Contiguous Losing Streak Spotlight (Kadane Window)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Validation Era")
    ax1.set_ylabel("Wallet Value (£)")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8.5, loc="lower right", frameon=True)

    # --- Panel 3 (Bottom-Left): Liquidity-Drought & Friction Stress Waterfall ---
    ax2 = axes[1, 0]
    scen_names = stress_df["scenario"].tolist()[::-1]
    scen_caps = stress_df["end_capital_gbp"].to_numpy(dtype=np.float64)[::-1]
    scen_rets = stress_df["total_return_pct"].to_numpy(dtype=np.float64)[::-1]
    bar_colors = ["#15803d" if val >= start_cap else ("#d97706" if val >= 0.65 * start_cap else "#dc2626") for val in scen_caps]
    y_pos = np.arange(len(scen_names))
    ax2.barh(y_pos, scen_caps, color=bar_colors, alpha=0.88, height=0.62)
    ax2.axvline(start_cap, color="#1e293b", linestyle="--", linewidth=1.3, label=f"Break-Even (£{start_cap:,.0f})")
    for y_i, cap_v, ret_v in zip(y_pos, scen_caps, scen_rets):
        ax2.text(
            cap_v + max(start_cap * 0.015, 12.0),
            y_i,
            f"£{cap_v:,.0f} ({ret_v:+.1f}%)",
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="bold",
            color="#0f172a",
        )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(scen_names, fontsize=8.8)
    ax2.set_xlim(0.0, max(float(np.max(scen_caps)) * 1.24, start_cap * 1.25))
    ax2.set_xlabel("Ending Wallet Value (£ from £1,000 Start)")
    ax2.set_title("12-Week Lockup Liquidity-Drought & Friction Stress Test", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="x", alpha=0.25)
    ax2.legend(fontsize=8.5, loc="lower right", frameon=True)

    # --- Panel 4 (Bottom-Right): Digestible Plain-English Verdict Card ---
    ax3 = axes[1, 1]
    ax3.axis("off")
    comb_row = stress_df.to_dict(orient="records")[-1]
    base_row = stress_df.to_dict(orient="records")[0]
    fric_row = stress_df.to_dict(orient="records")[1]
    start_lbl = _format_era_label(kadane_gbp.get("start_era"), era_dates)
    end_lbl = _format_era_label(kadane_gbp.get("end_era"), era_dates)

    card_lines = [
        f"STRESS VERDICT: {status}",
        "",
        f"1. 1-in-50 Bad Week (98% Tail Risk):",
        f"   • Normal Bell-Curve VaR:  £{row98['normal_var_gbp']:+.2f}/wk",
        f"   • Fat-Tail (Student-t) VaR: £{row98['student_t_var_gbp']:+.2f}/wk  ({row98['fat_tail_ratio']:.2f}x normal)",
        f"   • Avg Loss in Worst 2% Weeks (CVaR): £{row98['student_t_cvar_gbp']:+.2f}/wk",
        f"   • 1-in-100 Extreme Week (99% Fat-Tail): £{row99['student_t_var_gbp']:+.2f}/wk",
        "",
        f"2. Worst Consecutive Losing Streak (Kadane):",
        f"   • {kadane_gbp.get('streak_len_eras', 0)} consecutive eras ({start_lbl} -> {end_lbl})",
        f"   • Cumulative Burn: £{kadane_gbp.get('cumulative_loss', 0.0):+,.2f} on £{start_cap:,.0f} wallet",
        "",
        f"3. Real-World Friction & Liquidity Lockup:",
        f"   • Baseline Realistic Live: £{base_row['end_capital_gbp']:,.2f} ({base_row['total_return_pct']:+.1f}%)",
        f"   • After Turnover Churn + Spread: £{fric_row['end_capital_gbp']:,.2f} ({fric_row['total_return_pct']:+.1f}%)",
        f"   • Combined Drought (Lockup Crash): £{comb_row['end_capital_gbp']:,.2f} ({comb_row['total_return_pct']:+.1f}%)",
    ]
    ax3.text(
        0.04,
        0.96,
        "\n".join(card_lines),
        va="top",
        ha="left",
        fontsize=9.3,
        family="monospace",
        color="#0f172a",
        bbox={"boxstyle": "round,pad=0.65", "facecolor": "#f8fafc", "edgecolor": status_color, "linewidth": 2.0},
    )

    prefix = f"{title_prefix} — " if title_prefix else ""
    fig.suptitle(
        f"{prefix}Tail-Risk, Burn-Streak & Liquidity-Drought Dashboard — {variant_name}",
        fontsize=12.5,
        fontweight="bold",
        color="#0f172a",
        y=0.995,
    )
    fig.tight_layout()
    if save_path is not None:
        out_p = Path(save_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    return dict(stress_result)


# ---------------------------------------------------------------------------
# 4. Stake Sizing (Kelly Buffer), Importance-Sampled Rare Crashes & P&L Levers
#    (Written explicitly in clear Data Science & business language)
# ---------------------------------------------------------------------------

def optimize_stake_fraction(
    per_era_corr: pd.Series,
    *,
    per_era_mmc: Optional[pd.Series] = None,
    mmc_is_proxy: bool = False,
    basis: StakingBasis = DEFAULT_HEADLINE_STAKING_BASIS,
    total_capital: float = DEFAULT_START_CAPITAL_GBP,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    neutral_churn: Optional[Union[float, pd.Series]] = None,
    max_drawdown_cap_pct: float = -10.0,
    fractions: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Find how much of your £1,000 wallet to deploy vs. keep as a cash safety buffer (Fractional Kelly).

    Plain-English concept: when returns fluctuate, a big loss hurts more than an equal percentage gain helps
    (a -50% drop needs +100% just to break even). This helper sweeps wallet deployment from 10% to 100% to
    compare annualized compounded growth (CAGR) against worst peak-to-trough dips.
    """
    su = _import_staking_utils()
    corr_s = _clean_era_series(per_era_corr)
    cap = max(1.0, float(total_capital))
    grid = list(fractions) if fractions is not None else [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
    if corr_s.empty:
        return {
            "sizing_grid_df": pd.DataFrame(),
            "full_kelly_fraction": 0.0,
            "half_kelly_fraction": 0.0,
            "recommended_fraction": 0.0,
            "recommended_row": {},
            "full_deployment_row": {},
            "plain_english_summary": "No validation eras available to optimize stake deployment.",
        }

    rows: List[Dict[str, Any]] = []
    for f_raw in grid:
        f_val = float(np.clip(f_raw, 0.05, 1.0))
        pnl = su.simulate_variant_pnl(
            corr_s,
            basis=basis,
            per_era_mmc=per_era_mmc,
            mmc_is_proxy=mmc_is_proxy,
            total_capital=cap,
            era_dates=era_dates,
            neutral_churn=neutral_churn,
            stake_fraction=f_val,
        )
        n_e = max(1, len(pnl["round_returns"]))
        end_gbp = float(pnl["end_capital"])
        cagr_pct = _annualized_cagr_pct(cap, end_gbp, n_e)
        # Arithmetic annualized rate (ignores compounding volatility drag — shown for contrast!)
        weekly_simple = pd.Series(pnl["round_pnls_gbp"], dtype=np.float64).to_numpy(dtype=np.float64) / cap
        arith_ann_pct = float(np.mean(weekly_simple) * 52.0 * 100.0) if len(weekly_simple) > 0 else 0.0
        dd_pct = float(pnl["money_drawdown_pct"])
        rows.append({
            "wallet_deployed_pct": round(f_val * 100.0, 1),
            "cash_buffer_pct": round((1.0 - f_val) * 100.0, 1),
            "stake_fraction": round(f_val, 3),
            "end_capital_gbp": round(end_gbp, 2),
            "total_return_pct": round(float(pnl["total_return_pct"]), 2),
            "compounded_cagr_pct": round(cagr_pct, 2),
            "arithmetic_annual_pct": round(arith_ann_pct, 2),
            "volatility_drag_pct": round(max(0.0, arith_ann_pct - cagr_pct), 2),
            "worst_dip_pct": round(dd_pct, 2),
        })

    sizing_df = pd.DataFrame(rows)

    # Continuous optimization via SciPy for exact Full-Kelly fraction in [0.05, 1.0]
    opt = optimize.minimize_scalar(
        _evaluate_stake_fraction_negative_cagr_bound,
        bounds=(0.05, 1.0),
        method="bounded",
        args=(corr_s, per_era_mmc, mmc_is_proxy, basis, cap, era_dates, neutral_churn),
        options={"xatol": 1e-2},
    )
    full_kelly = float(np.clip(opt.x, 0.05, 1.0)) if getattr(opt, "success", False) else 1.0
    max_cagr = -float(opt.fun) if getattr(opt, "success", False) else float(sizing_df["compounded_cagr_pct"].max())
    if max_cagr <= 0.0:
        full_kelly = 0.0
        half_kelly = 0.0
    else:
        half_kelly = round(0.5 * full_kelly, 3)

    # Drawdown-capped recommendation: highest CAGR among fractions respecting `max_drawdown_cap_pct`
    dd_cap = -abs(float(max_drawdown_cap_pct))
    safe_rows = sizing_df.loc[sizing_df["worst_dip_pct"] >= dd_cap]
    if not safe_rows.empty and float(safe_rows["compounded_cagr_pct"].max()) > 0.0:
        best_idx = safe_rows["compounded_cagr_pct"].idxmax()
        rec_row = safe_rows.loc[best_idx].to_dict()
        rec_frac = float(rec_row["stake_fraction"])
    elif full_kelly <= 0.0:
        rec_frac = 0.0
        rec_row = sizing_df.to_dict(orient="records")[0]
    else:
        # Closest grid row to Half-Kelly
        diffs = np.abs(sizing_df["stake_fraction"].to_numpy(dtype=np.float64) - half_kelly)
        rec_row = sizing_df.to_dict(orient="records")[int(np.argmin(diffs))]
        rec_frac = float(rec_row["stake_fraction"])

    full_row = sizing_df.to_dict(orient="records")[-1]
    if full_kelly <= 0.0:
        summary = (
            "Negative expected compounding growth across all deployment levels — keep 100% in cash "
            "(0% deployed) until validation edge improves."
        )
    else:
        summary = (
            f"Recommended deployment: {rec_frac * 100.0:.0f}% of wallet ({(1.0 - rec_frac) * 100.0:.0f}% cash buffer) "
            f"gives {rec_row['compounded_cagr_pct']:+.2f}%/yr compounded growth (£{rec_row['end_capital_gbp']:,.2f} end) "
            f"with a {rec_row['worst_dip_pct']:.2f}% worst dip (Full-Kelly optimum: {full_kelly * 100.0:.0f}%, "
            f"Half-Kelly safety rule: {half_kelly * 100.0:.0f}%)."
        )

    return {
        "sizing_grid_df": sizing_df,
        "full_kelly_fraction": round(full_kelly, 3),
        "half_kelly_fraction": round(half_kelly, 3),
        "recommended_fraction": round(rec_frac, 3),
        "recommended_row": rec_row,
        "full_deployment_row": full_row,
        "max_drawdown_cap_pct": dd_cap,
        "plain_english_summary": summary,
    }


def _evaluate_stake_fraction_negative_cagr_bound(
    fraction: float,
    per_era_corr: pd.Series,
    per_era_mmc: Optional[pd.Series],
    mmc_is_proxy: bool,
    basis: StakingBasis,
    total_capital: float,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]],
    neutral_churn: Optional[Union[float, pd.Series]],
) -> float:
    """Positional-argument adapter for `scipy.optimize.minimize_scalar` (no lambdas)."""
    return _evaluate_stake_fraction_negative_cagr(
        fraction,
        per_era_corr=per_era_corr,
        per_era_mmc=per_era_mmc,
        mmc_is_proxy=mmc_is_proxy,
        basis=basis,
        total_capital=total_capital,
        era_dates=era_dates,
        neutral_churn=neutral_churn,
    )


def estimate_rare_drawdown_importance_sampling(
    per_era_corr: pd.Series,
    *,
    per_era_mmc: Optional[pd.Series] = None,
    mmc_is_proxy: bool = False,
    basis: StakingBasis = DEFAULT_HEADLINE_STAKING_BASIS,
    total_capital: float = DEFAULT_START_CAPITAL_GBP,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    neutral_churn: Optional[Union[float, pd.Series]] = None,
    drawdown_thresholds_pct: Sequence[float] = (-5.0, -10.0, -20.0),
    n_sims: int = 1000,
    block_size: int = 12,
    tilt_strength: Optional[float] = None,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Estimate rare drawdown odds via exponential-tilting importance sampling vs. standard Monte Carlo.

    Data-science intuition: just like oversampling a rare class in classification and reweighting by
    inverse class frequency so predictions stay unbiased, this deliberately samples more losing 12-week
    blocks so rare crashes actually happen, then multiplies each path by its exact probability ratio.
    """
    su = _import_staking_utils()
    corr_s = _clean_era_series(per_era_corr)
    cap = max(1.0, float(total_capital))
    thresholds = [-abs(float(t)) for t in drawdown_thresholds_pct]

    if corr_s.empty or len(corr_s) < 6:
        return {
            "tail_comparison_df": pd.DataFrame(),
            "tilt_lambda": 0.0,
            "effective_sample_size": 0.0,
            "ess_ratio_pct": 0.0,
            "n_sims": 0,
            "plain_english_summary": "Insufficient eras for rare-event importance sampling.",
        }

    eff_mmc: Optional[pd.Series] = None
    if basis.use_mmc and per_era_mmc is not None:
        raw_m = _clean_era_series(per_era_mmc)
        if len(raw_m) > 0:
            eff_mmc = raw_m * float(basis.mmc_haircut)

    era_returns, _ = su._compute_clipped_era_returns(
        corr_s,
        per_era_mmc=eff_mmc,
        mmc_is_proxy=mmc_is_proxy,
        payout_factor=float(basis.payout_factor),
        payout_rule=str(basis.payout_rule),
        neutral_churn=neutral_churn,
        era_dates=era_dates,
    )
    ret_arr = era_returns.to_numpy(dtype=np.float64)
    n_t = len(ret_arr)
    n_s = max(50, int(n_sims))
    b_size = min(max(1, int(block_size)), n_t)
    n_blocks = int(np.ceil(float(n_t) / float(b_size)))

    # Precompute circular block-return sums S_b for all n_t possible block starts
    offsets = np.arange(b_size, dtype=np.int64)
    block_matrix = ret_arr[(np.arange(n_t, dtype=np.int64)[:, None] + offsets[None, :]) % n_t]
    block_sums = block_matrix.sum(axis=1)
    block_std = float(np.std(block_sums))

    # Choose a moderate exponential tilt so losing blocks are oversampled without collapsing ESS
    if tilt_strength is not None:
        lam = max(0.0, float(tilt_strength))
    elif block_std > 1e-9:
        lam = float(np.clip(0.55 / (block_std * np.sqrt(float(max(1, n_blocks)))), 0.05, 8.0))
    else:
        lam = 0.0

    # Uniform base block probabilities p_b = 1/n_t vs tilted probabilities q_b proportional to exp(-lam * S_b)
    log_q_unnorm = -lam * block_sums
    log_q_unnorm -= float(np.max(log_q_unnorm))
    q_weights = np.exp(log_q_unnorm)
    q_probs = q_weights / float(np.sum(q_weights))
    log_p = -np.log(float(n_t))
    log_q = np.log(np.maximum(q_probs, 1e-300))

    rng_std = np.random.default_rng(int(random_state))
    rng_is = np.random.default_rng(int(random_state) + 7919)

    # 1. Standard (unweighted) circular block bootstrap
    std_starts = rng_std.integers(0, n_t, size=(n_s, n_blocks))
    std_dds = np.empty(n_s, dtype=np.float64)
    for s_idx in range(n_s):
        path_rets = block_matrix[std_starts[s_idx]].ravel()[:n_t]
        _, _, dd_pct, _, _, _ = su._simulate_single_wallet_path(
            path_rets,
            cap,
            staking_mode=str(basis.staking_mode),
            concurrent_rounds=int(basis.concurrent_rounds),
            settlement_rounds=int(basis.settlement_rounds),
        )
        std_dds[s_idx] = float(dd_pct)

    # 2. Importance-sampled (tilted) block bootstrap with exact likelihood-ratio weights w = prod(p/q)
    is_starts = rng_is.choice(n_t, size=(n_s, n_blocks), replace=True, p=q_probs)
    log_lr = np.sum(log_p - log_q[is_starts], axis=1)
    lr_weights = np.exp(np.clip(log_lr, -500.0, 50.0))
    is_dds = np.empty(n_s, dtype=np.float64)
    for s_idx in range(n_s):
        path_rets = block_matrix[is_starts[s_idx]].ravel()[:n_t]
        _, _, dd_pct, _, _, _ = su._simulate_single_wallet_path(
            path_rets,
            cap,
            staking_mode=str(basis.staking_mode),
            concurrent_rounds=int(basis.concurrent_rounds),
            settlement_rounds=int(basis.settlement_rounds),
        )
        is_dds[s_idx] = float(dd_pct)

    w_sum = float(np.sum(lr_weights))
    w_sq_sum = float(np.sum(lr_weights * lr_weights))
    ess = (w_sum * w_sum / w_sq_sum) if w_sq_sum > 1e-24 else 0.0
    ess_ratio_pct = (ess / float(n_s)) * 100.0

    rows: List[Dict[str, Any]] = []
    for thr in thresholds:
        hit_std = (std_dds <= thr).astype(np.float64)
        p_std = float(np.mean(hit_std))
        se_std = float(np.sqrt(p_std * (1.0 - p_std) / float(n_s)))

        hit_is = (is_dds <= thr).astype(np.float64)
        z_is = hit_is * lr_weights
        p_is = float(np.clip(np.mean(z_is), 0.0, 1.0))
        se_is = float(np.std(z_is, ddof=1) / np.sqrt(float(n_s))) if n_s > 1 else 0.0
        raw_hits_is = int(np.sum(hit_is > 0.5))
        raw_hits_std = int(np.sum(hit_std > 0.5))

        rows.append({
            "crash_threshold": f"Dip >= {abs(thr):.0f}% (<= £{cap * (1.0 + thr / 100.0):,.0f})",
            "threshold_pct": round(thr, 1),
            "standard_mc_prob_pct": round(p_std * 100.0, 3),
            "standard_mc_se_pct": round(se_std * 100.0, 3),
            "standard_mc_hits": raw_hits_std,
            "reweighted_is_prob_pct": round(p_is * 100.0, 3),
            "reweighted_is_se_pct": round(se_is * 100.0, 3),
            "reweighted_is_hits": raw_hits_is,
        })

    tail_df = pd.DataFrame(rows)
    mid_row = rows[1] if len(rows) > 1 else rows[0]
    summary = (
        f"For a {mid_row['crash_threshold']}: standard {n_s:,}-run MC observed {mid_row['standard_mc_hits']} hit(s) "
        f"({mid_row['standard_mc_prob_pct']:.2f}% ± {mid_row['standard_mc_se_pct']:.2f}%), while rare-event "
        f"reweighted simulation observed {mid_row['reweighted_is_hits']} hit(s) "
        f"({mid_row['reweighted_is_prob_pct']:.2f}% ± {mid_row['reweighted_is_se_pct']:.2f}%, ESS={ess:.0f}/{n_s})."
    )
    return {
        "tail_comparison_df": tail_df,
        "tilt_lambda": round(lam, 4),
        "effective_sample_size": round(ess, 1),
        "ess_ratio_pct": round(ess_ratio_pct, 1),
        "n_sims": n_s,
        "plain_english_summary": summary,
    }


def compute_staking_sensitivities(
    per_era_corr: pd.Series,
    *,
    per_era_mmc: Optional[pd.Series] = None,
    mmc_is_proxy: bool = False,
    basis: StakingBasis = DEFAULT_HEADLINE_STAKING_BASIS,
    total_capital: float = DEFAULT_START_CAPITAL_GBP,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    neutral_churn: Optional[Union[float, pd.Series]] = None,
) -> Dict[str, Any]:
    """Measure how much each modeling & business lever moves your £1,000 wallet (central finite differences).

    Jargon-free version of Joshi Q2.43 (finite-difference sensitivities) & Q2.48 (comparing model impact
    against estimation uncertainty so you know which improvements are real vs. sampling noise).
    """
    su = _import_staking_utils()
    corr_s = _clean_era_series(per_era_corr)
    cap = max(1.0, float(total_capital))
    if corr_s.empty or len(corr_s) < 3:
        return {
            "sensitivities_df": pd.DataFrame(),
            "top_lever_name": "N/A",
            "signal_vs_noise_note": "Insufficient eras for sensitivity analysis.",
            "plain_english_summary": "Insufficient eras to measure P&L levers.",
        }

    n_eras = len(corr_s)
    base_pnl = su.simulate_variant_pnl(
        corr_s,
        basis=basis,
        per_era_mmc=per_era_mmc,
        mmc_is_proxy=mmc_is_proxy,
        total_capital=cap,
        era_dates=era_dates,
        neutral_churn=neutral_churn,
    )
    base_end = float(base_pnl["end_capital"])
    base_cagr = _annualized_cagr_pct(cap, base_end, n_eras)
    base_dd = float(base_pnl["money_drawdown_pct"])

    corr_arr = corr_s.to_numpy(dtype=np.float64)
    corr_mu = float(np.mean(corr_arr))
    corr_std = float(np.std(corr_arr, ddof=1)) if n_eras >= 2 else 0.0
    corr_se = corr_std / float(np.sqrt(float(n_eras))) if n_eras >= 2 else 0.0

    # Helper results list: each row perturbs one lever by ±h via central difference
    rows: List[Dict[str, Any]] = []

    # 1. Prediction Skill: +0.001 Mean CORR
    h_corr = 0.001
    p_up = su.simulate_variant_pnl(corr_s + h_corr, basis=basis, per_era_mmc=per_era_mmc, mmc_is_proxy=mmc_is_proxy, total_capital=cap, era_dates=era_dates, neutral_churn=neutral_churn)
    p_dn = su.simulate_variant_pnl(corr_s - h_corr, basis=basis, per_era_mmc=per_era_mmc, mmc_is_proxy=mmc_is_proxy, total_capital=cap, era_dates=era_dates, neutral_churn=neutral_churn)
    d_gbp_corr = 0.5 * (float(p_up["end_capital"]) - float(p_dn["end_capital"]))
    d_cagr_corr = 0.5 * (_annualized_cagr_pct(cap, float(p_up["end_capital"]), n_eras) - _annualized_cagr_pct(cap, float(p_dn["end_capital"]), n_eras))
    d_dd_corr = 0.5 * (float(p_up["money_drawdown_pct"]) - float(p_dn["money_drawdown_pct"]))
    noise_band_gbp_corr = abs(d_gbp_corr) * (corr_se / h_corr)
    rows.append({
        "lever": "Prediction Skill (+0.001 CORR)",
        "quant_alias": "CORR Drift Sensitivity",
        "step_tested": "+0.0010 CORR",
        "end_wallet_impact_gbp": round(d_gbp_corr, 2),
        "cagr_impact_pct": round(d_cagr_corr, 2),
        "drawdown_impact_pct": round(d_dd_corr, 2),
        "estimation_noise_gbp": round(noise_band_gbp_corr, 2),
        "plain_english_meaning": f"+0.001 better CORR adds ~£{d_gbp_corr:+,.2f} (1-SE sampling noise ≈ ±£{noise_band_gbp_corr:,.1f})",
    })

    # 2. Model Uniqueness: +0.001 Mean MMC (active when basis uses MMC; still measured cleanly if proxy exists)
    h_mmc = 0.001
    mmc_base = _clean_era_series(per_era_mmc).reindex(corr_s.index).fillna(0.0) if per_era_mmc is not None else pd.Series(0.0, index=corr_s.index, dtype=np.float64)
    mmc_std = float(np.std(mmc_base.to_numpy(dtype=np.float64), ddof=1)) if n_eras >= 2 else 0.0
    mmc_se = mmc_std / float(np.sqrt(float(n_eras))) if n_eras >= 2 else 0.0
    p_up = su.simulate_variant_pnl(corr_s, basis=basis, per_era_mmc=mmc_base + h_mmc, mmc_is_proxy=mmc_is_proxy, total_capital=cap, era_dates=era_dates, neutral_churn=neutral_churn)
    p_dn = su.simulate_variant_pnl(corr_s, basis=basis, per_era_mmc=mmc_base - h_mmc, mmc_is_proxy=mmc_is_proxy, total_capital=cap, era_dates=era_dates, neutral_churn=neutral_churn)
    d_gbp_mmc = 0.5 * (float(p_up["end_capital"]) - float(p_dn["end_capital"]))
    d_cagr_mmc = 0.5 * (_annualized_cagr_pct(cap, float(p_up["end_capital"]), n_eras) - _annualized_cagr_pct(cap, float(p_dn["end_capital"]), n_eras))
    d_dd_mmc = 0.5 * (float(p_up["money_drawdown_pct"]) - float(p_dn["money_drawdown_pct"]))
    noise_band_gbp_mmc = abs(d_gbp_mmc) * (mmc_se / h_mmc) if mmc_se > 0.0 else 0.0
    rows.append({
        "lever": "Model Uniqueness (+0.001 MMC)",
        "quant_alias": "MMC Drift Sensitivity",
        "step_tested": "+0.0010 MMC",
        "end_wallet_impact_gbp": round(d_gbp_mmc, 2),
        "cagr_impact_pct": round(d_cagr_mmc, 2),
        "drawdown_impact_pct": round(d_dd_mmc, 2),
        "estimation_noise_gbp": round(noise_band_gbp_mmc, 2),
        "plain_english_meaning": f"+0.001 better unique signal (MMC) adds ~£{d_gbp_mmc:+,.2f} (4x CORR weight under R1393)",
    })

    # 3. Score Consistency / Volatility Drag: +0.005 wider era-CORR standard deviation (preserving mean!)
    h_vol = 0.005
    if corr_std > 1e-9:
        scale_up = (corr_std + h_vol) / corr_std
        scale_dn = max(0.1, (corr_std - h_vol) / corr_std)
        corr_vol_up = pd.Series(corr_mu + (corr_arr - corr_mu) * scale_up, index=corr_s.index, dtype=np.float64)
        corr_vol_dn = pd.Series(corr_mu + (corr_arr - corr_mu) * scale_dn, index=corr_s.index, dtype=np.float64)
        p_up = su.simulate_variant_pnl(corr_vol_up, basis=basis, per_era_mmc=per_era_mmc, mmc_is_proxy=mmc_is_proxy, total_capital=cap, era_dates=era_dates, neutral_churn=neutral_churn)
        p_dn = su.simulate_variant_pnl(corr_vol_dn, basis=basis, per_era_mmc=per_era_mmc, mmc_is_proxy=mmc_is_proxy, total_capital=cap, era_dates=era_dates, neutral_churn=neutral_churn)
        denom_scale = (scale_up - scale_dn) * corr_std
        step_factor = h_vol / max(denom_scale, 1e-9)
        d_gbp_vol = (float(p_up["end_capital"]) - float(p_dn["end_capital"])) * step_factor
        d_cagr_vol = (_annualized_cagr_pct(cap, float(p_up["end_capital"]), n_eras) - _annualized_cagr_pct(cap, float(p_dn["end_capital"]), n_eras)) * step_factor
        d_dd_vol = (float(p_up["money_drawdown_pct"]) - float(p_dn["money_drawdown_pct"])) * step_factor
    else:
        d_gbp_vol, d_cagr_vol, d_dd_vol = 0.0, 0.0, 0.0
    vol_se = corr_std / float(np.sqrt(2.0 * max(1, n_eras - 1)))
    noise_band_gbp_vol = abs(d_gbp_vol) * (vol_se / h_vol)
    rows.append({
        "lever": "Choppier Scoring (+0.005 CORR Std)",
        "quant_alias": "Volatility Drag (Staking Vega)",
        "step_tested": "+0.0050 Era Std",
        "end_wallet_impact_gbp": round(d_gbp_vol, 2),
        "cagr_impact_pct": round(d_cagr_vol, 2),
        "drawdown_impact_pct": round(d_dd_vol, 2),
        "estimation_noise_gbp": round(noise_band_gbp_vol, 2),
        "plain_english_meaning": f"Higher week-to-week score swings shift ending wallet by £{d_gbp_vol:+,.2f} & dip by {d_dd_vol:+.2f}%",
    })

    # 4. Numerai Pool Crowding: +0.10 Payout Factor
    h_pf = 0.10
    pf_up = min(1.0, float(basis.payout_factor) + h_pf)
    pf_dn = max(0.05, float(basis.payout_factor) - h_pf)
    b_up = StakingBasis(payout_rule=basis.payout_rule, payout_factor=pf_up, mmc_haircut=basis.mmc_haircut, use_mmc=basis.use_mmc, concurrent_rounds=basis.concurrent_rounds, settlement_rounds=basis.settlement_rounds, staking_mode=basis.staking_mode, label="pf_up")
    b_dn = StakingBasis(payout_rule=basis.payout_rule, payout_factor=pf_dn, mmc_haircut=basis.mmc_haircut, use_mmc=basis.use_mmc, concurrent_rounds=basis.concurrent_rounds, settlement_rounds=basis.settlement_rounds, staking_mode=basis.staking_mode, label="pf_dn")
    p_up = su.simulate_variant_pnl(corr_s, basis=b_up, per_era_mmc=per_era_mmc, mmc_is_proxy=mmc_is_proxy, total_capital=cap, era_dates=era_dates, neutral_churn=neutral_churn)
    p_dn = su.simulate_variant_pnl(corr_s, basis=b_dn, per_era_mmc=per_era_mmc, mmc_is_proxy=mmc_is_proxy, total_capital=cap, era_dates=era_dates, neutral_churn=neutral_churn)
    pf_scale = h_pf / max(pf_up - pf_dn, 1e-9)
    d_gbp_pf = (float(p_up["end_capital"]) - float(p_dn["end_capital"])) * pf_scale
    d_cagr_pf = (_annualized_cagr_pct(cap, float(p_up["end_capital"]), n_eras) - _annualized_cagr_pct(cap, float(p_dn["end_capital"]), n_eras)) * pf_scale
    d_dd_pf = (float(p_up["money_drawdown_pct"]) - float(p_dn["money_drawdown_pct"])) * pf_scale
    rows.append({
        "lever": "Pool Multiplier (+0.10 Payout Factor)",
        "quant_alias": "Payout Factor Sensitivity",
        "step_tested": "+0.10 PF",
        "end_wallet_impact_gbp": round(d_gbp_pf, 2),
        "cagr_impact_pct": round(d_cagr_pf, 2),
        "drawdown_impact_pct": round(d_dd_pf, 2),
        "estimation_noise_gbp": 0.0,
        "plain_english_meaning": f"Each +0.10 shift in Numerai's global payout factor moves wallet by £{d_gbp_pf:+,.2f}",
    })

    # 5. Weekly Prediction Turnover (+0.05 churn above the R1399 0.10 penalty cliff)
    r1399_basis = StakingBasis(
        payout_rule="r1399",
        payout_factor=basis.payout_factor,
        mmc_haircut=basis.mmc_haircut,
        use_mmc=basis.use_mmc,
        concurrent_rounds=basis.concurrent_rounds,
        settlement_rounds=basis.settlement_rounds,
        staking_mode=basis.staking_mode,
        label="r1399_churn_probe",
    )
    p_ch_lo = su.simulate_variant_pnl(corr_s, basis=r1399_basis, per_era_mmc=per_era_mmc, mmc_is_proxy=mmc_is_proxy, total_capital=cap, era_dates=era_dates, neutral_churn=0.10)
    p_ch_hi = su.simulate_variant_pnl(corr_s, basis=r1399_basis, per_era_mmc=per_era_mmc, mmc_is_proxy=mmc_is_proxy, total_capital=cap, era_dates=era_dates, neutral_churn=0.15)
    d_gbp_ch = float(p_ch_hi["end_capital"]) - float(p_ch_lo["end_capital"])
    d_cagr_ch = _annualized_cagr_pct(cap, float(p_ch_hi["end_capital"]), n_eras) - _annualized_cagr_pct(cap, float(p_ch_lo["end_capital"]), n_eras)
    d_dd_ch = float(p_ch_hi["money_drawdown_pct"]) - float(p_ch_lo["money_drawdown_pct"])
    rows.append({
        "lever": "Prediction Turnover (+0.05 Churn > 0.10)",
        "quant_alias": "R1399 Churn Cliff Sensitivity",
        "step_tested": "0.10 -> 0.15 churn",
        "end_wallet_impact_gbp": round(d_gbp_ch, 2),
        "cagr_impact_pct": round(d_cagr_ch, 2),
        "drawdown_impact_pct": round(d_dd_ch, 2),
        "estimation_noise_gbp": 0.0,
        "plain_english_meaning": f"Letting weekly turnover climb from 0.10 to 0.15 costs £{abs(d_gbp_ch):,.2f} in R1399 retention penalties",
    })

    sens_df = pd.DataFrame(rows)
    abs_impacts = np.abs(sens_df["end_wallet_impact_gbp"].to_numpy(dtype=np.float64))
    top_idx = int(np.argmax(abs_impacts)) if len(abs_impacts) > 0 else 0
    top_lever = str(sens_df["lever"].to_numpy()[top_idx]) if len(sens_df) > 0 else "N/A"
    top_gbp = float(sens_df["end_wallet_impact_gbp"].to_numpy()[top_idx]) if len(sens_df) > 0 else 0.0

    signal_note = (
        f"Validation CORR sampling error is ±{corr_se:.4f} (~±£{noise_band_gbp_corr:,.1f} wallet uncertainty): "
        f"ignore hyperparameter tweaks smaller than ~{corr_se:.4f} CORR unless they also improve consistency or MMC."
    )
    summary = (
        f"Biggest £1,000 wallet lever: {top_lever} (£{top_gbp:+,.2f} per step; baseline end=£{base_end:,.2f}, "
        f"CAGR={base_cagr:+.2f}%, worst dip={base_dd:.2f}%). {signal_note}"
    )

    return {
        "sensitivities_df": sens_df,
        "baseline_end_gbp": round(base_end, 2),
        "baseline_cagr_pct": round(base_cagr, 2),
        "baseline_drawdown_pct": round(base_dd, 2),
        "corr_standard_error": round(corr_se, 5),
        "top_lever_name": top_lever,
        "signal_vs_noise_note": signal_note,
        "plain_english_summary": summary,
    }


def plot_staking_sizing_and_sensitivity_dashboard(
    sizing_result: Mapping[str, Any],
    rare_tail_result: Mapping[str, Any],
    sensitivity_result: Mapping[str, Any],
    *,
    variant_name: str = "Winner",
    mc_result: Optional[Mapping[str, Any]] = None,
    title_prefix: str = "",
    save_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Plot a 2x2 Data-Scientist-Friendly Dashboard: Stake Buffer, Rare Crash Odds, P&L Levers & Playbook."""
    import matplotlib.pyplot as plt

    sizing_df = sizing_result.get("sizing_grid_df")
    tail_df = rare_tail_result.get("tail_comparison_df")
    sens_df = sensitivity_result.get("sensitivities_df")

    if sizing_df is None or len(sizing_df) == 0 or sens_df is None or len(sens_df) == 0:
        return {"sizing": sizing_result, "rare_tail": rare_tail_result, "sensitivity": sensitivity_result}

    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5))

    # --- Panel 1 (Top-Left): Stake Sizing (Cash Buffer vs Growth & Dip Trade-Off) ---
    ax0 = axes[0, 0]
    x_dep = sizing_df["wallet_deployed_pct"].to_numpy(dtype=np.float64)
    y_cagr = sizing_df["compounded_cagr_pct"].to_numpy(dtype=np.float64)
    y_arith = sizing_df["arithmetic_annual_pct"].to_numpy(dtype=np.float64)
    y_dd = np.abs(sizing_df["worst_dip_pct"].to_numpy(dtype=np.float64))

    ln1 = ax0.plot(x_dep, y_cagr, color="#0f766e", marker="o", linewidth=2.3, label="Compounded Growth (CAGR %)")
    ln2 = ax0.plot(x_dep, y_arith, color="#64748b", linestyle=":", linewidth=1.6, label="Naive Average Return (ignores vol drag)")
    ax0.set_xlabel("% of £1,000 Wallet Deployed (Remainder Held as Cash Buffer)")
    ax0.set_ylabel("Annualized Return (%)", color="#0f766e")
    ax0.tick_params(axis="y", labelcolor="#0f766e")
    ax0.grid(alpha=0.25)

    ax0_r = ax0.twinx()
    ln3 = ax0_r.plot(x_dep, y_dd, color="#dc2626", marker="s", linestyle="--", linewidth=1.9, label="Worst Peak-to-Trough Dip (%)")
    ax0_r.set_ylabel("Worst Historical Dip (% magnitude)", color="#dc2626")
    ax0_r.tick_params(axis="y", labelcolor="#dc2626")

    rec_pct = float(sizing_result.get("recommended_fraction", 0.0)) * 100.0
    hk_pct = float(sizing_result.get("half_kelly_fraction", 0.0)) * 100.0
    if rec_pct > 0.0:
        ax0.axvline(rec_pct, color="#2563eb", linestyle="-.", linewidth=1.6, label=f"Recommended: {rec_pct:.0f}% deployed")
    if hk_pct > 0.0 and abs(hk_pct - rec_pct) >= 5.0:
        ax0.axvline(hk_pct, color="#d97706", linestyle=":", linewidth=1.5, label=f"Half-Kelly safety: {hk_pct:.0f}%")

    lines = ln1 + ln2 + ln3
    labels = [l.get_label() for l in lines]
    ax0.legend(lines, labels, fontsize=8.0, loc="upper left", frameon=True)
    ax0.set_title("Stake Sizing Trade-Off: Growth vs. Safety Cash Buffer", fontsize=10.5, fontweight="bold")

    # --- Panel 2 (Top-Right): Rare Crash Risk — Standard vs Reweighted Simulation ---
    ax1 = axes[0, 1]
    if tail_df is not None and len(tail_df) > 0:
        x_t = np.arange(len(tail_df), dtype=np.float64)
        bw = 0.34
        p_std = tail_df["standard_mc_prob_pct"].to_numpy(dtype=np.float64)
        se_std = tail_df["standard_mc_se_pct"].to_numpy(dtype=np.float64)
        p_is = tail_df["reweighted_is_prob_pct"].to_numpy(dtype=np.float64)
        se_is = tail_df["reweighted_is_se_pct"].to_numpy(dtype=np.float64)

        b1 = ax1.bar(x_t - bw / 2.0, p_std, yerr=se_std, width=bw, capsize=4, color="#94a3b8", alpha=0.90, label="Standard Simulation (Unweighted)")
        b2 = ax1.bar(x_t + bw / 2.0, p_is, yerr=se_is, width=bw, capsize=4, color="#dc2626", alpha=0.88, label="Rare-Event Reweighted (Importance Sampling)")
        for rect, p_v in zip(b1, p_std):
            ax1.text(rect.get_x() + rect.get_width() / 2.0, p_v + 0.15, f"{p_v:.2f}%", ha="center", va="bottom", fontsize=8.2, color="#334155")
        for rect, p_v in zip(b2, p_is):
            ax1.text(rect.get_x() + rect.get_width() / 2.0, p_v + 0.15, f"{p_v:.2f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#991b1b")
        ax1.set_xticks(x_t)
        ax1.set_xticklabels([f"Dip >= {abs(v):.0f}%" for v in tail_df["threshold_pct"].to_numpy()], fontsize=9.2)
    ax1.set_ylabel("Estimated Probability (%) ± 1 SE")
    ax1.set_title("Rare Drawdown Risk: Standard vs. Oversampled-Reweighted MC", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=8.2, frameon=True)

    # --- Panel 3 (Bottom-Left): What Moves Your £1,000 Wallet Most? (Tornado / Lever Chart) ---
    ax2 = axes[1, 0]
    order_idx = np.argsort(np.abs(sens_df["end_wallet_impact_gbp"].to_numpy(dtype=np.float64)))
    ordered_sens = sens_df.loc[sens_df.index[order_idx]]
    lever_labels = ordered_sens["lever"].tolist()
    lever_gbp = ordered_sens["end_wallet_impact_gbp"].to_numpy(dtype=np.float64)
    lever_colors = ["#15803d" if val >= 0.0 else "#dc2626" for val in lever_gbp]
    y_l = np.arange(len(lever_labels))
    ax2.barh(y_l, lever_gbp, color=lever_colors, alpha=0.88, height=0.60)
    ax2.axvline(0.0, color="#1e293b", linewidth=1.2)
    max_abs = max(float(np.max(np.abs(lever_gbp))) if len(lever_gbp) else 10.0, 10.0)
    for y_i, g_v in zip(y_l, lever_gbp):
        ha_align = "left" if g_v >= 0.0 else "right"
        pad = max_abs * 0.03 if g_v >= 0.0 else -max_abs * 0.03
        ax2.text(g_v + pad, y_i, f"£{g_v:+,.2f}", va="center", ha=ha_align, fontsize=8.8, fontweight="bold", color="#0f172a")
    ax2.set_yticks(y_l)
    ax2.set_yticklabels(lever_labels, fontsize=8.8)
    ax2.set_xlim(-max_abs * 1.32, max_abs * 1.32)
    ax2.set_xlabel("Ending Wallet Impact (£ per Practical Step Change)")
    ax2.set_title("What Moves Your £1,000 Wallet Most? (Sensitivity Levers)", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="x", alpha=0.25)

    # --- Panel 4 (Bottom-Right): Data Scientist's Plain-English Playbook ---
    ax3 = axes[1, 1]
    ax3.axis("off")
    mc_prec_line = "MC Precision: run simulate_stake_pnl_monte_carlo() to inspect ±SE."
    if mc_result is not None and "mc_prob_profit_se_pct" in mc_result:
        mc_prec_line = (
            f"MC Precision ({mc_result.get('n_sims', 0):,} runs, {mc_result.get('sampling_method', 'standard')}): "
            f"P(Profit) = {mc_result.get('mc_prob_profit_pct', 0.0):.1f}% ± {mc_result.get('mc_prob_profit_se_pct', 0.0):.1f}% | "
            f"Mean SE = ±£{mc_result.get('mc_mean_se_gbp', 0.0):,.2f}"
        )

    rec_row = sizing_result.get("recommended_row", {})
    top_lever = str(sensitivity_result.get("top_lever_name", "N/A"))
    ess_val = float(rare_tail_result.get("effective_sample_size", 0.0))
    n_is = int(rare_tail_result.get("n_sims", 0))
    playbook_lines = [
        "DATA SCIENTIST'S PLAIN-ENGLISH PLAYBOOK",
        "",
        "1. How much of £1,000 should you deploy?",
        f"   • Recommended: {rec_pct:.0f}% deployed ({100.0 - rec_pct:.0f}% cash buffer)",
        f"   • Expected Growth: {float(rec_row.get('compounded_cagr_pct', 0.0)):+.2f}%/yr | Worst Dip: {float(rec_row.get('worst_dip_pct', 0.0)):.2f}%",
        f"   • Half-Kelly Safety Rule: {hk_pct:.0f}% deployed (reduces volatility drag)",
        "",
        "2. Where should you spend ML engineering time next?",
        f"   • Highest-leverage knob: {top_lever}",
        f"   • Noise floor check: validation CORR SE ≈ ±{float(sensitivity_result.get('corr_standard_error', 0.0)):.4f}",
        "     (don't chase tuning gains smaller than this sampling error!)",
        "",
        "3. How trustworthy is the Monte Carlo risk estimate?",
        f"   • {mc_prec_line}",
        f"   • Rare-crash reweighting (ESS={ess_val:.0f}/{n_is}) avoids false '0.0%'",
        "     blind spots by oversampling bad streaks & reweighting cleanly.",
    ]
    ax3.text(
        0.04,
        0.96,
        "\n".join(playbook_lines),
        va="top",
        ha="left",
        fontsize=9.1,
        family="monospace",
        color="#0f172a",
        bbox={"boxstyle": "round,pad=0.65", "facecolor": "#f8fafc", "edgecolor": "#2563eb", "linewidth": 1.8},
    )

    prefix = f"{title_prefix} — " if title_prefix else ""
    fig.suptitle(
        f"{prefix}Stake Sizing, Rare-Crash Risk & P&L Levers — {variant_name}",
        fontsize=12.5,
        fontweight="bold",
        color="#0f172a",
        y=0.995,
    )
    fig.tight_layout()
    if save_path is not None:
        out_p = Path(save_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    return {"sizing": sizing_result, "rare_tail": rare_tail_result, "sensitivity": sensitivity_result}
