"""visual_utils.py — Unified publication-quality visualization & dashboard module for Numerai Unity."""

from __future__ import annotations

import gc
import importlib
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.ticker import FuncFormatter, NullFormatter
import numpy as np
import pandas as pd
from scipy import stats

try:
    from config import (
        CLASSIC_SETTLEMENT_ROUNDS,
        CORR_SANITY_LOW_THRESHOLD,
        DEFAULT_HEADLINE_STAKING_BASIS,
        DEFAULT_RISK_FREE_RATE_ANNUAL,
        DEFAULT_START_CAPITAL_GBP,
        StakingBasis,
    )
    from quant_utils import _format_era_label, compute_drawdown_and_tuw
except ImportError:
    from .config import (
        CLASSIC_SETTLEMENT_ROUNDS,
        CORR_SANITY_LOW_THRESHOLD,
        DEFAULT_HEADLINE_STAKING_BASIS,
        DEFAULT_RISK_FREE_RATE_ANNUAL,
        DEFAULT_START_CAPITAL_GBP,
        StakingBasis,
    )
    from .quant_utils import _format_era_label, compute_drawdown_and_tuw

TIER_COLORS: Dict[str, str] = {
    "Baseline": "#64748b",
    "Best Before": "#7c3aed",
    "Current Winner": "#1d4ed8",
    "Numerai Live / Bench": "#0d9488",
    "Risk-Free Cash": "#b45309",
}


def get_utils_module() -> Any:
    """Resolve `utils` lazily via `importlib` so `utils` can import `visual_utils` cleanly at module load."""
    try:
        return importlib.import_module("utils")
    except ImportError:
        return importlib.import_module(".utils", package=__package__)


OVERVIEW_COLUMNS: Tuple[str, ...] = ("tier", "label", "validation_corr", "cagr_pct", "end_capital")
COMPARISON_MASTER_COLUMNS: Tuple[str, ...] = (
    "variant",
    "validation_corr",
    "end_capital",
    "start_capital",
    "cagr_pct",
    "n_validation_eras",
)


def finalize_and_save_figure(fig: Any, save_path: Optional[Any], *, dpi: int = 140, tight: bool = True) -> None:
    """Apply tight layout (optional), save to `save_path` if given, display, and release figure memory."""
    if tight:
        fig.tight_layout()
    if save_path is not None:
        output_path = Path(save_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    gc.collect()


def prepare_comparison_master_df(
    comparison_df: pd.DataFrame,
    *,
    default_years: float = 399.0 / 52.0,
) -> pd.DataFrame:
    """Pure DataFrame transform normalizing `comparison_df` into a typed master table with filled CAGR."""
    if comparison_df is None or comparison_df.empty:
        return pd.DataFrame(columns=COMPARISON_MASTER_COLUMNS)
    aligned = comparison_df.reindex(columns=COMPARISON_MASTER_COLUMNS).copy()
    end_capital = pd.to_numeric(aligned["end_capital"], errors="coerce")
    start_capital = pd.to_numeric(aligned["start_capital"], errors="coerce")
    start_capital = start_capital.where(start_capital > 0.0, 1000.0)
    n_eras = pd.to_numeric(aligned["n_validation_eras"], errors="coerce")
    years = pd.Series(np.where(n_eras > 0.0, n_eras / 52.0, float(default_years)), index=aligned.index)
    computed_cagr = np.where(
        end_capital <= 0.0,
        -100.0,
        ((end_capital / start_capital) ** (1.0 / np.maximum(years, 1.0 / 52.0)) - 1.0) * 100.0,
    )
    computed_cagr_series = pd.Series(np.where(end_capital.notna(), computed_cagr, np.nan), index=aligned.index)
    cagr_pct = pd.to_numeric(aligned["cagr_pct"], errors="coerce").combine_first(computed_cagr_series)
    return aligned.assign(
        variant=aligned["variant"].fillna("").astype(str),
        validation_corr=pd.to_numeric(aligned["validation_corr"], errors="coerce"),
        end_capital=end_capital,
        start_capital=start_capital,
        cagr_pct=cagr_pct,
        n_validation_eras=n_eras,
    )


def extract_baseline_overview_df(master_df: pd.DataFrame, best_variant_name: str) -> pd.DataFrame:
    """Pure DataFrame slice extracting the Noise Floor and untuned `[Default]` rows for Baseline tier."""
    if master_df.empty:
        return pd.DataFrame(columns=OVERVIEW_COLUMNS)
    frames: List[pd.DataFrame] = []
    noise_slice = master_df.loc[master_df["variant"] == "RandomShuffle [Noise Floor]"].head(1)
    if not noise_slice.empty:
        frames.append(noise_slice.assign(tier="Baseline", label="Baseline: RandomShuffle [Noise]")[list(OVERVIEW_COLUMNS)])
    variant_lower = master_df["variant"].str.lower()
    default_mask = (
        variant_lower.str.contains("[default]", regex=False)
        & (master_df["variant"] != str(best_variant_name))
        & (~variant_lower.str.contains("oracle", regex=False))
    )
    default_slice = master_df.loc[default_mask].head(1)
    if not default_slice.empty:
        frames.append(default_slice.assign(tier="Baseline", label="Run Default: " + default_slice["variant"].str.slice(0, 26))[list(OVERVIEW_COLUMNS)])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=OVERVIEW_COLUMNS)


def extract_prior_overview_df(prior_df: pd.DataFrame, model_tag: str) -> pd.DataFrame:
    """Pure DataFrame transform formatting archived prior baseline and Best Model Before rows."""
    if prior_df is None or prior_df.empty:
        return pd.DataFrame(columns=OVERVIEW_COLUMNS)
    frames: List[pd.DataFrame] = []
    legacy_suffix = pd.Series(np.where(prior_df["is_legacy_basis"].fillna(False).astype(bool), " *", ""), index=prior_df.index)
    if str(model_tag).lower() != "baselines":
        prior_base = prior_df.loc[prior_df["model_tag"] == "baselines"].head(1)
        if not prior_base.empty:
            frames.append(
                prior_base.assign(
                    tier="Baseline",
                    label="Prior Baseline: " + prior_base["variant"].astype(str).str.slice(0, 22) + legacy_suffix.loc[prior_base.index],
                )[list(OVERVIEW_COLUMNS)]
            )
    non_baseline = prior_df.loc[prior_df["model_tag"] != "baselines"].head(3)
    if not non_baseline.empty:
        rank_prefix = pd.Series(np.where(np.arange(len(non_baseline)) == 0, "Best Before", "Prior"), index=non_baseline.index)
        frames.append(
            non_baseline.assign(
                tier="Best Before",
                label=(
                    rank_prefix
                    + " (" + non_baseline["model_tag"].astype(str) + "): "
                    + non_baseline["variant"].astype(str).str.slice(0, 18)
                    + legacy_suffix.loc[non_baseline.index]
                ),
            )[list(OVERVIEW_COLUMNS)]
        )
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=OVERVIEW_COLUMNS)


def extract_winner_overview_df(master_df: pd.DataFrame, best_variant_name: str) -> pd.DataFrame:
    """Pure DataFrame slice selecting the Current Winner row from `master_df`."""
    if master_df.empty:
        return pd.DataFrame(columns=OVERVIEW_COLUMNS)
    exact_match = master_df.loc[master_df["variant"] == str(best_variant_name)].head(1)
    winner_slice = exact_match if not exact_match.empty else master_df.head(1)
    return winner_slice.assign(
        tier="Current Winner",
        label=f"CURRENT WINNER: {str(best_variant_name)[:24]}",
    )[list(OVERVIEW_COLUMNS)]


def extract_live_and_cash_overview_df(
    master_df: pd.DataFrame,
    live_leaderboard: Mapping[str, Any],
    *,
    risk_free_cagr_pct: float,
    risk_free_end_capital_gbp: float,
) -> pd.DataFrame:
    """Pure DataFrame builder combining v6 Benchmark Ceiling, Live Leaderboard Median, and Risk-Free Cash."""
    frames: List[pd.DataFrame] = []
    benchmark_names = ("v6 Benchmark Ceiling [Empirical]", "SOTA Benchmark Ceiling [Upper Bound]")
    benchmark_slice = master_df.loc[master_df["variant"].isin(benchmark_names)].head(1)
    if not benchmark_slice.empty:
        frames.append(benchmark_slice.assign(tier="Numerai Live / Bench", label="Numerai v6 Benchmark [lgbm_jupiter_60]")[list(OVERVIEW_COLUMNS)])
    leaderboard_series = pd.Series(dict(live_leaderboard), dtype=object).reindex(["source", "n_models", "median_corr60", "median_theo_return_52w_pct"])
    median_corr60 = float(pd.to_numeric(leaderboard_series.loc["median_corr60"], errors="coerce"))
    if str(leaderboard_series.loc["source"]) == "numerapi_live" and np.isfinite(median_corr60):
        n_models = int(pd.to_numeric(leaderboard_series.loc["n_models"], errors="coerce")) if pd.notna(leaderboard_series.loc["n_models"]) else 500
        frames.append(pd.DataFrame([{
            "tier": "Numerai Live / Bench",
            "label": f"Numerai Live Top-{n_models} Median",
            "validation_corr": median_corr60,
            "cagr_pct": float(pd.to_numeric(leaderboard_series.loc["median_theo_return_52w_pct"], errors="coerce")),
            "end_capital": np.nan,
        }]))
    frames.append(pd.DataFrame([{
        "tier": "Risk-Free Cash",
        "label": f"Risk-Free Cash Hurdle ({risk_free_cagr_pct:.1f}%/yr)",
        "validation_corr": 0.0,
        "cagr_pct": float(risk_free_cagr_pct),
        "end_capital": float(risk_free_end_capital_gbp),
    }]))
    return pd.concat(frames, ignore_index=True)


def add_overview_plot_styles(overview_df: pd.DataFrame) -> pd.DataFrame:
    """Pure DataFrame transform adding vectorized bar colors, edge styling, and finite plot values."""
    if overview_df.empty:
        return overview_df.copy()
    is_winner = overview_df["tier"] == "Current Winner"
    return overview_df.assign(
        bar_color=overview_df["tier"].map(TIER_COLORS).fillna("#334155"),
        edge_color=np.where(is_winner, "#0f172a", "none"),
        linewidth=np.where(is_winner, 2.0, 0.0),
        corr_bar_value=pd.to_numeric(overview_df["validation_corr"], errors="coerce").fillna(0.0),
        cagr_bar_value=pd.to_numeric(overview_df["cagr_pct"], errors="coerce").fillna(0.0),
    )


def build_executive_overview_df(
    comparison_df: pd.DataFrame,
    *,
    best_variant_name: str,
    model_tag: str = "model",
    prior_df: Optional[pd.DataFrame] = None,
    live_leaderboard: Optional[Mapping[str, Any]] = None,
    risk_free_rate_annual: float = DEFAULT_RISK_FREE_RATE_ANNUAL,
) -> pd.DataFrame:
    """Pure controller assembling the styled master Executive Overview DataFrame."""
    master_df = prepare_comparison_master_df(comparison_df)
    if master_df.empty:
        return pd.DataFrame(columns=OVERVIEW_COLUMNS)
    winner_slice = extract_winner_overview_df(master_df, best_variant_name)
    winner_eras = master_df.loc[master_df["variant"] == str(best_variant_name), "n_validation_eras"].dropna()
    n_eras = float(winner_eras.to_numpy()[0]) if len(winner_eras) else 399.0
    validation_years = (n_eras / 52.0) if (np.isfinite(n_eras) and n_eras > 0.0) else (399.0 / 52.0)
    parts = [
        extract_baseline_overview_df(master_df, best_variant_name),
        extract_prior_overview_df(prior_df if prior_df is not None else pd.DataFrame(), model_tag),
        winner_slice,
        extract_live_and_cash_overview_df(
            master_df,
            live_leaderboard or {},
            risk_free_cagr_pct=risk_free_rate_annual * 100.0,
            risk_free_end_capital_gbp=1000.0 * ((1.0 + risk_free_rate_annual) ** validation_years),
        ),
    ]
    non_empty = [frame for frame in parts if not frame.empty]
    return pd.concat(non_empty, ignore_index=True).pipe(add_overview_plot_styles)


def draw_overview_corr_panel(axis: Any, overview_df: pd.DataFrame) -> None:
    """Draw Panel A (Mean Validation CORR / Live 60D CORR) directly from styled `overview_df`."""
    plot_df = overview_df.loc[overview_df.index[::-1]]
    y_positions = np.arange(len(plot_df), dtype=np.float64)
    bar_values = plot_df["corr_bar_value"].to_numpy(dtype=np.float64)
    axis.barh(
        y_positions,
        bar_values,
        color=plot_df["bar_color"].tolist(),
        alpha=0.90,
        height=0.62,
        edgecolor=plot_df["edge_color"].tolist(),
        linewidth=plot_df["linewidth"].to_numpy(dtype=np.float64),
    )
    axis.axvline(0.0, color="#0f172a", linewidth=1.1)
    axis.axvline(CORR_SANITY_LOW_THRESHOLD, color="#64748b", linestyle="--", linewidth=1.2, label="Min Floor (0.005)")
    max_abs_corr = max(float(np.nanmax(np.abs(bar_values))) if len(bar_values) else 0.02, 0.015)
    for y_pos, corr_value, tier_name in zip(y_positions, plot_df["validation_corr"].to_numpy(dtype=np.float64), plot_df["tier"].tolist()):
        label_text = "N/A (Cash)" if tier_name == "Risk-Free Cash" else (f"{corr_value:+.4f}" if np.isfinite(corr_value) else "")
        if label_text:
            offset = max_abs_corr * 0.025 if (tier_name == "Risk-Free Cash" or corr_value >= 0.0) else -max_abs_corr * 0.025
            anchor_x = 0.0 if tier_name == "Risk-Free Cash" else corr_value
            axis.text(anchor_x + offset, y_pos, label_text, va="center", ha="left" if offset >= 0 else "right", fontsize=8.6, fontweight="bold" if tier_name == "Current Winner" else "normal")
    axis.set_xlim(min(-0.003, float(np.nanmin(bar_values)) - max_abs_corr * 0.20), float(np.nanmax(bar_values)) + max_abs_corr * 0.30)
    axis.set_yticks(y_positions)
    axis.set_yticklabels(plot_df["label"].tolist(), fontsize=9.0, fontweight="bold")
    axis.set_xlabel("Mean Validation CORR (Live 60D CORR for Leaderboard)")
    axis.set_title("A. Predictive Skill (CORR): Baseline vs. Prior Best vs. Current vs. Live", fontsize=11.0, fontweight="bold")
    axis.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="white")


def draw_overview_cagr_panel(axis: Any, overview_df: pd.DataFrame, risk_free_cagr_pct: float, basis_label: str) -> None:
    """Draw Panel B (Annualized CAGR % & Ending £ vs. Risk-Free Cash) directly from styled `overview_df`."""
    plot_df = overview_df.loc[overview_df.index[::-1]]
    y_positions = np.arange(len(plot_df), dtype=np.float64)
    bar_values = plot_df["cagr_bar_value"].to_numpy(dtype=np.float64)
    axis.barh(
        y_positions,
        bar_values,
        color=plot_df["bar_color"].tolist(),
        alpha=0.90,
        height=0.62,
        edgecolor=plot_df["edge_color"].tolist(),
        linewidth=plot_df["linewidth"].to_numpy(dtype=np.float64),
    )
    axis.axvline(0.0, color="#0f172a", linewidth=1.1)
    axis.axvline(risk_free_cagr_pct, color="#b45309", linestyle="--", linewidth=1.8)
    max_abs_cagr = max(float(np.nanmax(np.abs(bar_values))) if len(bar_values) else 15.0, 10.0)
    for y_pos, cagr_value, end_capital_value, tier_name in zip(
        y_positions,
        plot_df["cagr_pct"].to_numpy(dtype=np.float64),
        plot_df["end_capital"].to_numpy(dtype=np.float64),
        plot_df["tier"].tolist(),
    ):
        if np.isfinite(cagr_value):
            offset = max_abs_cagr * 0.025 if cagr_value >= 0.0 else -max_abs_cagr * 0.025
            capital_tag = f" (£{end_capital_value:,.0f})" if np.isfinite(end_capital_value) else " (1Y Live)"
            axis.text(cagr_value + offset, y_pos, f"{cagr_value:+.1f}%/yr{capital_tag}", va="center", ha="left" if offset >= 0 else "right", fontsize=8.5, fontweight="bold" if tier_name == "Current Winner" else "normal")
    axis.set_xlim(min(-5.0, float(np.nanmin(bar_values)) - max_abs_cagr * 0.25), float(np.nanmax(bar_values)) + max_abs_cagr * 0.42)
    axis.set_xlabel("Annualized Compounded Return (CAGR %/yr) & Ending Wallet £")
    axis.set_title(f"B. Money Return vs. Cash Hurdle ({basis_label})", fontsize=11.0, fontweight="bold")
    legend_handles = [Patch(facecolor=TIER_COLORS[key], label=key) for key in ("Baseline", "Best Before", "Current Winner", "Numerai Live / Bench", "Risk-Free Cash")]
    axis.legend(handles=legend_handles, loc="lower right", fontsize=8.0, frameon=True, facecolor="white")


def plot_executive_overview_comparison(
    comparison_df: pd.DataFrame,
    *,
    best_variant_name: str,
    model_tag: str = "model",
    results_root: Optional[Union[str, Path]] = None,
    current_output_dir: Optional[Union[str, Path]] = None,
    headline_basis: StakingBasis = DEFAULT_HEADLINE_STAKING_BASIS,
    live_round_config: Optional[Mapping[str, Any]] = None,
    live_leaderboard_snapshot: Optional[Mapping[str, Any]] = None,
    allow_network: bool = True,
    title: Optional[str] = None,
    save_path: Optional[Any] = None,
) -> pd.DataFrame:
    """Controller rendering the top-of-Analysis Executive Summary Overview comparison figure."""
    if comparison_df is None or comparison_df.empty:
        return pd.DataFrame()
    utils_mod = get_utils_module()
    live_config = dict(live_round_config) if live_round_config is not None else utils_mod.fetch_live_numerai_round_config(allow_network=allow_network)
    live_leaderboard = dict(live_leaderboard_snapshot) if live_leaderboard_snapshot is not None else utils_mod.fetch_live_numerai_leaderboard_snapshot(allow_network=allow_network)
    resolved_results_root = Path(results_root) if results_root is not None else None
    resolved_current_output_dir = Path(current_output_dir) if current_output_dir is not None else None
    prior_df = (
        utils_mod.load_prior_benchmark_summaries(
            resolved_results_root,
            exclude_dir=resolved_current_output_dir,
            current_model_tag=model_tag,
        )
        if resolved_results_root is not None
        else pd.DataFrame()
    )
    risk_free_rate = float(getattr(headline_basis, "risk_free_rate_annual", DEFAULT_RISK_FREE_RATE_ANNUAL))
    overview_df = build_executive_overview_df(
        comparison_df,
        best_variant_name=best_variant_name,
        model_tag=model_tag,
        prior_df=prior_df,
        live_leaderboard=live_leaderboard,
        risk_free_rate_annual=risk_free_rate,
    )
    fig, (corr_axis, return_axis) = plt.subplots(1, 2, figsize=(18.0, max(5.0, 0.56 * len(overview_df) + 2.0)), sharey=True, facecolor="white")
    for axis in (corr_axis, return_axis):
        axis.set_facecolor("white")
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.grid(axis="x", color="#e2e8f0", linewidth=0.8)
    draw_overview_corr_panel(corr_axis, overview_df)
    draw_overview_cagr_panel(return_axis, overview_df, risk_free_rate * 100.0, str(headline_basis.label))
    has_legacy = bool(overview_df["label"].str.contains(" *", regex=False).any())
    banner_text = str(live_config["summary_banner"]) if "summary_banner" in live_config else ""
    footer_text = banner_text + (" | * Prior run used legacy staking basis." if has_legacy else "")
    fig.suptitle(title or "Executive Summary Overview — Baseline vs. Best Model Before vs. Current Winner vs. Numerai Live", fontsize=12.8, fontweight="bold", y=0.99)
    fig.text(0.5, 0.008, footer_text, ha="center", va="bottom", fontsize=8.2, color="#475569")
    fig.tight_layout(rect=(0.0, 0.035, 1.0, 0.955))
    finalize_and_save_figure(fig, save_path, dpi=160, tight=False)
    return overview_df[list(OVERVIEW_COLUMNS)].copy()



# ---------------------------------------------------------------------------
# Oracle-Aware Validation CORR & Staking Wallet Overlays (Single & Paired 1x2)
# ---------------------------------------------------------------------------

def resolve_reference_ladder_style(name: str, *, best_variant_name: str) -> Tuple[str, str, float, int]:
    """Return `(color, linestyle, linewidth, zorder)` for reference-ladder & per-era wallet curves."""
    low = str(name).lower()
    if name == best_variant_name:
        return ("#1d4ed8", "-", 2.6, 6)
    if "anti-oracle" in low:
        return ("#991b1b", ":", 2.0, 4)
    if "oracle" in low:
        return ("#d97706", ":", 2.0, 4)
    if "v6 benchmark ceiling" in low or "sota benchmark" in low:
        return ("#0d9488", ":", 2.1, 5)
    if "randomshuffle" in low:
        return ("#64748b", "--", 1.8, 3)
    if "calibrated slow-bleed" in low:
        return ("#ea580c", "--", 2.0, 4)
    if "v6 regime-inverted" in low:
        return ("#dc2626", ":", 2.0, 4)
    return ("#7c3aed", "-", 1.6, 3)


def is_noisy_or_floor_variant(name: str) -> bool:
    """Return True for noise-floor, slow-bleed, regime-inverted, or extreme bound variants."""
    if get_utils_module().is_extreme_unit_test_bound(name):
        return True
    low = str(name).lower()
    return any(token in low for token in ("noise floor", "slow-bleed", "regime-inverted", "randomshuffle", "v6 benchmark ceiling [empirical]"))


def extract_clean_per_era_return_series(pnl: Mapping[str, Any]) -> Optional[pd.Series]:
    """Return compounding-accurate per-era wallet return % (free of initial flatline & terminal unwind cliff)."""
    clean_return = pnl.get("per_era_wallet_return_pct")
    if clean_return is not None and len(clean_return) > 0:
        return pd.Series(clean_return, dtype=np.float64)
    equity_curve = pnl.get("equity_curve")
    if equity_curve is None or len(equity_curve) == 0:
        return None
    start_capital = float(pnl.get("start_capital", 1000.0))
    equity_series = pd.Series(equity_curve, dtype=np.float64)
    previous_equity = equity_series.shift(1).fillna(start_capital)
    return_pct = np.where(previous_equity.to_numpy() > 0.0, ((equity_series.to_numpy() / previous_equity.to_numpy()) - 1.0) * 100.0, 0.0)
    return pd.Series(return_pct, index=equity_series.index, dtype=np.float64)


def collect_cumulative_corr_frame(
    results_by_variant: Mapping[str, Mapping[str, Any]],
    *,
    include_oracles: bool,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Build sorted cumulative CORR DataFrame and per-variant Sharpe lookup map."""
    utils_mod = get_utils_module()
    cumulative_columns: Dict[str, pd.Series] = {}
    sharpe_map: Dict[str, float] = {}
    for variant_name, entry in results_by_variant.items():
        if (not include_oracles) and utils_mod.is_extreme_unit_test_bound(str(variant_name)):
            continue
        era_series = utils_mod._extract_variant_era_corrs(entry)
        if len(era_series) == 0:
            continue
        cumulative_columns[str(variant_name)] = era_series.cumsum()
        if isinstance(entry, Mapping) and "validation_sharpe" in entry and np.isfinite(float(entry["validation_sharpe"])):
            sharpe_map[str(variant_name)] = float(entry["validation_sharpe"])
        else:
            sharpe_map[str(variant_name)] = float(utils_mod.sharpe_ratio(era_series))
    if not cumulative_columns:
        return pd.DataFrame(), sharpe_map
    return pd.DataFrame(cumulative_columns).sort_index(), sharpe_map


def draw_cumulative_corr_panel(
    axis: Any,
    cumulative_df: pd.DataFrame,
    sharpe_map: Mapping[str, float],
    *,
    best_variant_name: Optional[str],
    title: str,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]],
    use_symlog: bool = False,
) -> None:
    """Render one Cumulative Validation CORR panel onto `axis` (symlog With-Oracles or linear zoom)."""
    utils_mod = get_utils_module()
    x_positions = np.arange(len(cumulative_df), dtype=np.int64)
    era_labels = cumulative_df.index.astype(str).to_numpy()
    tick_step = max(1, len(x_positions) // 10)
    model_colors = utils_mod.get_distinct_model_colors(list(cumulative_df.columns), winner_name=best_variant_name)
    model_styles = utils_mod.get_distinct_model_styles(list(cumulative_df.columns), winner_name=best_variant_name)
    axis.set_facecolor("white")
    axis.axhline(0.0, color="#0f172a", linestyle="--", linewidth=1.2, alpha=0.85, zorder=2)

    non_oracle_max = 1.0
    for variant_name in cumulative_df.columns:
        is_winner = best_variant_name is not None and str(variant_name) == str(best_variant_name)
        is_bound = utils_mod.is_extreme_unit_test_bound(str(variant_name))
        if is_bound:
            color = "#d97706" if "anti-oracle" not in str(variant_name).lower() else "#991b1b"
            linestyle, linewidth = ":", 2.0
        else:
            color, linestyle, linewidth = model_colors[variant_name], model_styles[variant_name], (2.6 if is_winner else 1.8)
        y_values = cumulative_df[variant_name].to_numpy(dtype=np.float64)
        if not is_bound and len(y_values) > 0:
            non_oracle_max = max(non_oracle_max, float(np.nanmax(np.abs(y_values))))
        final_value = float(y_values[-1]) if len(y_values) else 0.0
        prefix = "[WINNER] " if is_winner else ""
        axis.plot(x_positions, y_values, color=color, linestyle=linestyle, linewidth=linewidth, alpha=1.0 if is_winner else 0.85, zorder=5 if is_winner else 3, label=f"{prefix}{variant_name} (SR {sharpe_map[variant_name]:.2f}, End {final_value:+.2f})")
        if is_winner and len(x_positions) > 0:
            axis.scatter([x_positions[-1]], [final_value], color=color, edgecolors="white", s=55, zorder=6)

    if use_symlog:
        axis.set_yscale("symlog", linthresh=max(1.5, min(non_oracle_max * 1.2, 15.0)))
    axis.set_xticks(x_positions[::tick_step])
    axis.set_xticklabels(era_labels[::tick_step], rotation=40, ha="right", fontsize=8.2)
    axis.set_xlabel("Validation Era")
    axis.set_ylabel("Cumulative Numerai CORR" + (" (symlog)" if use_symlog else ""))
    axis.set_title(title, fontsize=11.3, fontweight="bold", pad=8)
    utils_mod._shade_financial_quarters(axis, x_positions, era_dates=era_dates, era_ids=cumulative_df.index.to_numpy())
    axis.grid(axis="y", color="#e2e8f0", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)


def plot_cumulative_validation_corr(
    results_by_variant: Mapping[str, Mapping[str, Any]],
    *,
    best_variant_name: Optional[str] = None,
    title: str = "Cumulative Validation CORR Across Variants",
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    include_oracles: bool = True,
    paired_oracles: bool = False,
    save_path: Optional[Any] = None,
) -> pd.DataFrame:
    """Controller plotting Cumulative Validation CORR (single panel or paired 1x2 With/Without Oracles)."""
    if not results_by_variant:
        raise ValueError("results_by_variant must contain at least one variant.")
    utils_mod = get_utils_module()
    cumulative_df, sharpe_map = collect_cumulative_corr_frame(results_by_variant, include_oracles=bool(include_oracles or paired_oracles))
    if cumulative_df.empty:
        return pd.DataFrame()
    has_oracles = any(utils_mod.is_extreme_unit_test_bound(str(col)) for col in cumulative_df.columns)
    if paired_oracles:
        model_columns = [col for col in cumulative_df.columns if not utils_mod.is_extreme_unit_test_bound(str(col))]
        zoom_df = cumulative_df[model_columns] if model_columns else cumulative_df
        fig, axes = plt.subplots(1, 2, figsize=(18.5, 5.6), facecolor="white")
        draw_cumulative_corr_panel(axes[0], cumulative_df, sharpe_map, best_variant_name=best_variant_name, title=f"{title} — WITH Oracles & Bounds (Full Bracket)", era_dates=era_dates, use_symlog=has_oracles)
        draw_cumulative_corr_panel(axes[1], zoom_df, sharpe_map, best_variant_name=best_variant_name, title=f"{title} — WITHOUT Extreme Oracles (Model Zoom)", era_dates=era_dates, use_symlog=False)
    else:
        fig, axis = plt.subplots(figsize=(14.5, 5.2), facecolor="white")
        draw_cumulative_corr_panel(axis, cumulative_df, sharpe_map, best_variant_name=best_variant_name, title=title, era_dates=era_dates, use_symlog=bool(include_oracles and has_oracles))
    finalize_and_save_figure(fig, save_path, dpi=140)
    return cumulative_df


def draw_rolling_corr_panel(
    axis: Any,
    rolling_series: pd.Series,
    *,
    effective_window: int,
    min_periods: int,
    overall_mean: float,
    comparison_map: Mapping[str, pd.Series],
    panel_title: str,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]],
    show_oracle_bounds: bool,
    annotate_trough: bool = False,
) -> None:
    """Draw one Rolling Validation CORR panel onto `axis` with optional comparison & oracle overlays."""
    utils_mod = get_utils_module()
    x_positions = np.arange(len(rolling_series), dtype=np.int64)
    y_values = rolling_series.to_numpy(dtype=np.float64)
    era_labels = rolling_series.index.astype(str).to_numpy()
    tick_step = max(1, len(x_positions) // 10)
    axis.set_facecolor("white")
    plotted_arrays: List[np.ndarray] = [y_values]
    comparison_names = list(comparison_map.keys())
    colors = utils_mod.get_distinct_model_colors(comparison_names)
    styles = utils_mod.get_distinct_model_styles(comparison_names)
    for variant_name, raw_series in comparison_map.items():
        clean_series = pd.Series(raw_series, dtype=np.float64).dropna().sort_index()
        if len(clean_series) == 0:
            continue
        rolled = clean_series.rolling(window=effective_window, min_periods=min_periods).mean().reindex(rolling_series.index)
        if rolled.notna().any():
            values = rolled.to_numpy(dtype=np.float64)
            plotted_arrays.append(values[np.isfinite(values)])
            if utils_mod.is_extreme_unit_test_bound(variant_name):
                color = "#d97706" if "anti-oracle" not in variant_name.lower() else "#991b1b"
                linestyle = ":"
            else:
                color = colors[variant_name]
                linestyle = styles[variant_name] if styles[variant_name] != "-" else "--"
            axis.plot(x_positions, values, color=color, linestyle=linestyle, linewidth=1.4, alpha=0.80, zorder=2, label=str(variant_name))
    axis.axhline(0.0, color="#0f172a", linestyle="--", linewidth=1.4, zorder=3, label="Zero Edge (0.0)")
    axis.axhline(overall_mean, color="#475569", linestyle=":", linewidth=1.2, zorder=3, label=f"Winner Mean ({overall_mean:+.4f})")
    axis.fill_between(x_positions, 0.0, y_values, where=(y_values >= 0.0), interpolate=True, color="#10b981", alpha=0.26, zorder=2)
    axis.fill_between(x_positions, 0.0, y_values, where=(y_values < 0.0), interpolate=True, color="#ef4444", alpha=0.26, zorder=2)
    axis.plot(x_positions, y_values, color="#1d4ed8", linewidth=2.2, zorder=4, label=f"Winner Rolling {effective_window}-Era CORR")
    if annotate_trough and len(y_values) > 0:
        trough_idx = int(np.argmin(y_values))
        trough_val = float(y_values[trough_idx])
        offset_x = 10 if trough_idx < 0.70 * len(x_positions) else -10
        axis.scatter([trough_idx], [trough_val], color="#b91c1c", edgecolors="white", s=65, zorder=6)
        axis.annotate(f"Trough: {trough_val:+.4f} @ Era {era_labels[trough_idx]}", xy=(trough_idx, trough_val), xytext=(offset_x, -18), textcoords="offset points", ha="left" if offset_x > 0 else "right", va="top", fontsize=8.2, fontweight="bold", color="#991b1b", bbox={"boxstyle": "round,pad=0.25", "facecolor": "#fef2f2", "edgecolor": "#dc2626", "alpha": 0.94}, arrowprops={"arrowstyle": "->", "color": "#b91c1c", "linewidth": 1.1}, zorder=7)
    if show_oracle_bounds and any(utils_mod.is_extreme_unit_test_bound(name) for name in comparison_map):
        axis.set_ylim(-1.08, 1.08)
    else:
        combined = np.concatenate([arr for arr in plotted_arrays if len(arr) > 0])
        y_low, y_high = min(float(np.min(combined)), 0.0), max(float(np.max(combined)), 0.0)
        y_span = max(y_high - y_low, 0.02)
        axis.set_ylim(y_low - 0.24 * y_span, y_high + 0.18 * y_span)
    axis.set_xticks(x_positions[::tick_step])
    axis.set_xticklabels(era_labels[::tick_step], rotation=40, ha="right", fontsize=8.3)
    axis.set_xlabel("Validation Era")
    axis.set_ylabel(f"Rolling {effective_window}-Era Mean CORR")
    if panel_title:
        axis.set_title(panel_title, fontsize=11.3, fontweight="bold", pad=8)
    utils_mod._shade_financial_quarters(axis, x_positions, era_dates=era_dates, era_ids=rolling_series.index.to_numpy())
    axis.grid(axis="y", color="#e2e8f0", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.legend(loc="upper left" if not annotate_trough else "upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)


def plot_rolling_validation_corr(
    per_era_corr: pd.Series,
    *,
    window: int = 20,
    comparison_corrs: Optional[Mapping[str, pd.Series]] = None,
    oracle_corrs: Optional[Mapping[str, pd.Series]] = None,
    title: str = "Rolling 20-Era Validation CORR",
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    paired_oracles: bool = False,
    save_path: Optional[Any] = None,
) -> pd.Series:
    """Controller plotting Rolling Validation CORR (single chart or paired 1x2 With/Without Oracle bounds)."""
    clean_corr = pd.Series(per_era_corr, dtype=np.float64).dropna().sort_index()
    if len(clean_corr) == 0:
        return pd.Series(dtype=np.float64)
    requested_window = max(2, int(window))
    effective_window = min(requested_window, len(clean_corr))
    min_periods = effective_window if len(clean_corr) >= requested_window else max(1, effective_window // 2)
    rolling_series = clean_corr.rolling(window=effective_window, min_periods=min_periods).mean().dropna()
    if len(rolling_series) == 0:
        rolling_series = clean_corr.expanding(min_periods=1).mean()

    overall_mean = float(clean_corr.mean())
    full_comparisons = {str(name): series for name, series in (comparison_corrs or {}).items()}
    full_comparisons.update({str(name): series for name, series in (oracle_corrs or {}).items()})
    utils_mod = get_utils_module()
    if paired_oracles:
        zoom_comparisons = {name: series for name, series in full_comparisons.items() if not utils_mod.is_extreme_unit_test_bound(name)}
        fig, axes = plt.subplots(1, 2, figsize=(18.5, 5.4), facecolor="white")
        draw_rolling_corr_panel(axes[0], rolling_series, effective_window=effective_window, min_periods=min_periods, overall_mean=overall_mean, comparison_map=full_comparisons, panel_title=f"{title} — WITH Oracle (+1) & Anti-Oracle (-1)", era_dates=era_dates, show_oracle_bounds=True)
        draw_rolling_corr_panel(axes[1], rolling_series, effective_window=effective_window, min_periods=min_periods, overall_mean=overall_mean, comparison_map=zoom_comparisons, panel_title=f"{title} — WITHOUT Extreme Oracles (Model Zoom)", era_dates=era_dates, show_oracle_bounds=False, annotate_trough=True)
    else:
        fig, axis = plt.subplots(figsize=(14.5, 5.4), facecolor="white")
        draw_rolling_corr_panel(axis, rolling_series, effective_window=effective_window, min_periods=min_periods, overall_mean=overall_mean, comparison_map=full_comparisons, panel_title=title, era_dates=era_dates, show_oracle_bounds=bool(oracle_corrs), annotate_trough=True)
    finalize_and_save_figure(fig, save_path, dpi=140)
    return rolling_series


def draw_reference_ladder_pnl_panel(
    axis: Any,
    equity_df: pd.DataFrame,
    *,
    best_variant_name: str,
    start_capital: float,
    risk_free_rate_annual: float,
    title: str,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]],
    log_scale: bool = False,
    log_floor_gbp: float = 1.0,
) -> None:
    """Render one staking wallet equity comparison panel onto `axis` (including 4%/yr Risk-Free Cash reference)."""
    utils_mod = get_utils_module()
    x_positions = np.arange(len(equity_df), dtype=np.int64)
    era_labels = equity_df.index.astype(str).to_numpy()
    tick_step = max(1, len(x_positions) // 10)
    axis.set_facecolor("white")
    axis.axhline(start_capital, color="#0f172a", linestyle=":", linewidth=1.1, alpha=0.7, zorder=2)

    risk_free_rate = max(0.0, float(risk_free_rate_annual))
    risk_free_curve = start_capital * ((1.0 + risk_free_rate) ** (np.arange(len(x_positions), dtype=np.float64) / 52.0))
    axis.plot(x_positions, risk_free_curve, color="#b45309", linestyle="--", linewidth=1.7, alpha=0.88, zorder=3, label=f"Risk-Free Cash ({risk_free_rate * 100:.0f}%/yr: £{float(risk_free_curve[-1]):,.0f})")

    floor_clip = max(float(log_floor_gbp), 1e-6)
    for variant_name in equity_df.columns:
        color, linestyle, linewidth, zorder = resolve_reference_ladder_style(variant_name, best_variant_name=best_variant_name)
        y_values = equity_df[variant_name].to_numpy(dtype=np.float64)
        end_value = float(y_values[-1]) if len(y_values) else start_capital
        return_pct = ((end_value / max(start_capital, 1e-9)) - 1.0) * 100.0
        plotted_y = np.minimum(np.maximum(y_values, floor_clip), 1e9) if log_scale else y_values
        prefix = "[MODEL] " if variant_name == best_variant_name else ""
        end_text = f"£{end_value:.2e}" if end_value >= 1e7 else f"£{end_value:,.0f}"
        return_text = f"{return_pct:+.1f}%" if abs(return_pct) < 1e6 else f"{return_pct:+.1e}%"
        axis.plot(x_positions, plotted_y, color=color, linestyle=linestyle, linewidth=linewidth, alpha=0.95 if variant_name == best_variant_name else 0.88, zorder=zorder, label=f"{prefix}{variant_name} ({end_text}, {return_text})")
        if variant_name == best_variant_name and len(x_positions) > 0:
            axis.scatter([x_positions[-1]], [float(plotted_y[-1])], color=color, edgecolors="white", s=55, zorder=7)

    axis.set_xticks(x_positions[::tick_step])
    axis.set_xticklabels(era_labels[::tick_step], rotation=40, ha="right", fontsize=8.2)
    if log_scale:
        axis.set_yscale("log")
        axis.set_ylim(bottom=max(floor_clip * 0.8, 0.5))
        axis.yaxis.set_minor_formatter(NullFormatter())
    axis.yaxis.set_major_formatter(FuncFormatter(utils_mod._format_gbp_tick))
    axis.set_xlabel("Validation Era")
    axis.set_ylabel("Wallet Equity (£)" + (" [log]" if log_scale else ""))
    axis.set_title(title, fontsize=11.3, fontweight="bold", pad=8)
    utils_mod._shade_financial_quarters(axis, x_positions, era_dates=era_dates, era_ids=equity_df.index.to_numpy())
    axis.grid(axis="y", color="#e2e8f0", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.93, fontsize=7.6)


def plot_reference_ladder_pnl_overlay(
    stake_pnl_by_variant: Mapping[str, Mapping[str, Any]],
    *,
    best_variant_name: str,
    title: str = "5-Rung Reference Ladder — Staking P&L (£1,000 Start, Realistic Live)",
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    save_path: Optional[Any] = None,
    include_variants: Optional[Sequence[str]] = None,
    include_oracles: bool = False,
    paired_oracles: bool = False,
    log_scale: bool = False,
    log_floor_gbp: float = 1.0,
    risk_free_rate_annual: float = DEFAULT_RISK_FREE_RATE_ANNUAL,
) -> pd.DataFrame:
    """Controller plotting £ staking equity overlay (single panel or paired 1x2 With/Without Oracle bounds)."""
    if not stake_pnl_by_variant:
        raise ValueError("stake_pnl_by_variant must contain at least one variant.")
    utils_mod = get_utils_module()
    candidate_names = include_variants if include_variants is not None else list(stake_pnl_by_variant.keys())
    keep_oracles = bool(include_oracles or paired_oracles)
    ordered_names = [name for name in candidate_names if name in stake_pnl_by_variant and (keep_oracles or not utils_mod.is_extreme_unit_test_bound(name))]
    equity_columns = {
        name: pd.Series(stake_pnl_by_variant[name]["equity_curve"], dtype=np.float64)
        for name in ordered_names
        if stake_pnl_by_variant[name].get("equity_curve") is not None and len(stake_pnl_by_variant[name]["equity_curve"]) > 0
    }
    if not equity_columns:
        return pd.DataFrame()
    equity_df = pd.DataFrame(equity_columns)
    first_column = next(iter(equity_df.columns))
    start_capital = float(stake_pnl_by_variant[first_column].get("start_capital", 1000.0))
    if paired_oracles:
        model_columns = [col for col in equity_df.columns if not utils_mod.is_extreme_unit_test_bound(str(col))]
        zoom_df = equity_df[model_columns] if model_columns else equity_df
        fig, axes = plt.subplots(1, 2, figsize=(18.5, 5.8), facecolor="white")
        draw_reference_ladder_pnl_panel(axes[0], equity_df, best_variant_name=best_variant_name, start_capital=start_capital, risk_free_rate_annual=risk_free_rate_annual, title=f"{title} — WITH Oracle & Anti-Oracle (Log Sanity Bracket)", era_dates=era_dates, log_scale=True, log_floor_gbp=log_floor_gbp)
        draw_reference_ladder_pnl_panel(axes[1], zoom_df, best_variant_name=best_variant_name, start_capital=start_capital, risk_free_rate_annual=risk_free_rate_annual, title=f"{title} — WITHOUT Extreme Oracles (Zoomed Linear + Cash)", era_dates=era_dates, log_scale=False, log_floor_gbp=log_floor_gbp)
    else:
        use_log = bool(log_scale or (include_oracles and any(utils_mod.is_extreme_unit_test_bound(col) for col in equity_df.columns)))
        fig, axis = plt.subplots(figsize=(14.5, 5.6), facecolor="white")
        draw_reference_ladder_pnl_panel(axis, equity_df, best_variant_name=best_variant_name, start_capital=start_capital, risk_free_rate_annual=risk_free_rate_annual, title=title, era_dates=era_dates, log_scale=use_log, log_floor_gbp=log_floor_gbp)
    finalize_and_save_figure(fig, save_path, dpi=180)
    return equity_df


def draw_per_era_returns_panel(
    axis: Any,
    returns_df: pd.DataFrame,
    *,
    best_variant_name: str,
    title: str,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]],
    null_band: Optional[Tuple[float, float]] = None,
) -> None:
    """Render one Per-Era Wallet Return (%) panel onto `axis`."""
    axis.set_facecolor("white")
    x_positions = np.arange(len(returns_df), dtype=np.int64)
    era_labels = returns_df.index.astype(str).to_numpy()
    tick_step = max(1, len(x_positions) // 10)
    axis.axhline(0.0, color="#0f172a", linestyle=":", linewidth=1.0, alpha=0.75, zorder=2)
    if null_band is not None and len(null_band) == 2 and all(np.isfinite(val) for val in null_band):
        band_low, band_high = float(min(null_band)), float(max(null_band))
        axis.axhspan(band_low, band_high, color="#cbd5e1", alpha=0.35, zorder=1, label=f"Permutation Null 5–95% ({band_low:+.3f}%..{band_high:+.3f}%)")
    for variant_name in returns_df.columns:
        color, linestyle, linewidth, zorder = resolve_reference_ladder_style(variant_name, best_variant_name=best_variant_name)
        y_values = returns_df[variant_name].to_numpy(dtype=np.float64)
        mean_return = float(np.nanmean(y_values)) if len(y_values) else 0.0
        prefix = "[MODEL] " if variant_name == best_variant_name else ""
        axis.plot(x_positions, y_values, color=color, linestyle=linestyle, linewidth=max(1.2, linewidth * 0.85), alpha=0.92 if variant_name == best_variant_name else 0.76, zorder=zorder, label=f"{prefix}{variant_name} (mean {mean_return:+.3f}%/era)")
    axis.set_xticks(x_positions[::tick_step])
    axis.set_xticklabels(era_labels[::tick_step], rotation=40, ha="right", fontsize=8.2)
    axis.set_xlabel("Validation Era")
    axis.set_ylabel("Per-Era Wallet Return (%)")
    axis.set_title(title, fontsize=11.3, fontweight="bold", pad=8)
    get_utils_module()._shade_financial_quarters(axis, x_positions, era_dates=era_dates, era_ids=returns_df.index.to_numpy())
    axis.grid(axis="y", color="#e2e8f0", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.93, fontsize=7.6)


def plot_per_era_returns_overlay(
    stake_pnl_by_variant: Mapping[str, Mapping[str, Any]],
    *,
    best_variant_name: str,
    title: str = "Per-Era Wallet Returns (%) — Models & Benchmarks (Excl. Noise/Floors)",
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    save_path: Optional[Any] = None,
    include_variants: Optional[Sequence[str]] = None,
    include_oracles: bool = False,
    paired_oracles: bool = False,
    null_band: Optional[Tuple[float, float]] = None,
) -> pd.DataFrame:
    """Controller plotting clean open-era wallet returns % (single chart or paired 1x2 With/Without Oracles)."""
    if not stake_pnl_by_variant:
        raise ValueError("stake_pnl_by_variant must contain at least one variant.")
    utils_mod = get_utils_module()
    candidate_names = include_variants if include_variants is not None else list(stake_pnl_by_variant.keys())
    keep_all = bool(include_oracles or paired_oracles)
    ordered_names = [name for name in candidate_names if name in stake_pnl_by_variant and (keep_all or not is_noisy_or_floor_variant(name))]
    return_columns: Dict[str, pd.Series] = {}
    for variant_name in ordered_names:
        series = extract_clean_per_era_return_series(stake_pnl_by_variant[variant_name])
        if series is not None and len(series) > 0:
            return_columns[variant_name] = series
    if not return_columns:
        return pd.DataFrame()
    returns_df = pd.DataFrame(return_columns)
    if paired_oracles:
        zoom_columns = [col for col in returns_df.columns if not is_noisy_or_floor_variant(str(col))]
        if not zoom_columns:
            zoom_columns = [col for col in returns_df.columns if not utils_mod.is_extreme_unit_test_bound(str(col))]
        zoom_df = returns_df[zoom_columns] if zoom_columns else returns_df
        fig, axes = plt.subplots(1, 2, figsize=(18.5, 5.2), facecolor="white")
        draw_per_era_returns_panel(axes[0], returns_df, best_variant_name=best_variant_name, title=f"{title} — WITH Oracles & Bounds (Clip/Floor Verification)", era_dates=era_dates, null_band=null_band)
        draw_per_era_returns_panel(axes[1], zoom_df, best_variant_name=best_variant_name, title=f"{title} — WITHOUT Extreme Oracles (Model Zoom)", era_dates=era_dates, null_band=null_band)
    else:
        fig, axis = plt.subplots(figsize=(14.5, 5.0), facecolor="white")
        draw_per_era_returns_panel(axis, returns_df, best_variant_name=best_variant_name, title=title, era_dates=era_dates, null_band=null_band)
    finalize_and_save_figure(fig, save_path, dpi=180)
    return returns_df


# ---------------------------------------------------------------------------
# 7. AFML Backtest Visual Story (2x2 Dashboard) & Compact Reference Table
# ---------------------------------------------------------------------------

def _find_longest_underwater_span(dd_series: pd.Series) -> Tuple[Optional[int], Optional[int], int]:
    """Return `(start_pos, end_pos, duration)` for the longest contiguous underwater episode (`dd > 1e-12`)."""
    vals = np.asarray(dd_series.to_numpy(dtype=np.float64), dtype=np.float64)
    if len(vals) == 0:
        return None, None, 0
    underwater = vals > 1e-12
    best_start: Optional[int] = None
    best_end: Optional[int] = None
    best_len = 0
    cur_start: Optional[int] = None
    for pos, is_uw in enumerate(underwater):
        if is_uw:
            if cur_start is None:
                cur_start = pos
        elif cur_start is not None:
            cur_len = pos - cur_start
            if cur_len > best_len:
                best_len = cur_len
                best_start = cur_start
                best_end = pos - 1
            cur_start = None
    if cur_start is not None:
        cur_len = len(vals) - cur_start
        if cur_len > best_len:
            best_len = cur_len
            best_start = cur_start
            best_end = len(vals) - 1
    return best_start, best_end, best_len


def _afml_confidence_color(
    value: float,
    *,
    pass_threshold: float = 0.95,
    borderline_threshold: float = 0.80,
) -> Tuple[str, str]:
    """Map a probability/confidence metric in `[0, 1]` to `(hex_color, verdict_tag)`."""
    if not np.isfinite(value):
        return "#64748b", "N/A"
    if value >= pass_threshold:
        return "#059669", "PASS"
    if value >= borderline_threshold:
        return "#d97706", "BORDERLINE"
    return "#dc2626", "FAIL"


def _afml_hhi_color(hhi_val: float) -> Tuple[str, str]:
    """Map an HHI concentration score in `[0, 1]` to `(hex_color, interpretation_label)`."""
    if not np.isfinite(hhi_val):
        return "#64748b", "N/A"
    if hhi_val <= 0.15:
        return "#059669", "Even"
    if hhi_val <= 0.30:
        return "#d97706", "Moderate"
    return "#dc2626", "Concentrated"


def _resolve_regime_badge_specs(
    afml_summary: Mapping[str, Any],
    regime_stats: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, str]]:
    """Build status-badge specifications for ADF, Ljung-Box, ARCH-LM, and PBO (CSCV)."""
    stats_src = regime_stats if regime_stats is not None else {}

    def_adf = stats_src.get("adf_pvalue", afml_summary.get("adf_pvalue", np.nan))
    adf_p = float(def_adf) if def_adf is not None else float(np.nan)
    if np.isfinite(adf_p):
        if adf_p < 0.05:
            adf_spec = {"title": "ADF Stationarity", "value": f"p = {adf_p:.3f}", "status": "PASS (Stationary)", "color": "#065f46", "bg": "#ecfdf5", "edge": "#10b981"}
        else:
            adf_spec = {"title": "ADF Stationarity", "value": f"p = {adf_p:.3f}", "status": "FAIL (Drift Risk)", "color": "#991b1b", "bg": "#fef2f2", "edge": "#ef4444"}
    else:
        adf_spec = {"title": "ADF Stationarity", "value": "p = N/A", "status": "N/A", "color": "#475569", "bg": "#f8fafc", "edge": "#cbd5e1"}

    def_lb = stats_src.get("ljung_box_pvalue", afml_summary.get("ljung_box_pvalue", np.nan))
    lb_p = float(def_lb) if def_lb is not None else float(np.nan)
    if np.isfinite(lb_p):
        if lb_p >= 0.05:
            lb_spec = {"title": "Ljung-Box Autocorr", "value": f"p = {lb_p:.3f}", "status": "PASS (No Autocorr)", "color": "#065f46", "bg": "#ecfdf5", "edge": "#10b981"}
        else:
            lb_spec = {"title": "Ljung-Box Autocorr", "value": f"p = {lb_p:.3f}", "status": "WARN (Serial Corr)", "color": "#92400e", "bg": "#fffbeb", "edge": "#f59e0b"}
    else:
        lb_spec = {"title": "Ljung-Box Autocorr", "value": "p = N/A", "status": "N/A", "color": "#475569", "bg": "#f8fafc", "edge": "#cbd5e1"}

    def_arch = stats_src.get("arch_lm_pvalue", afml_summary.get("arch_lm_pvalue", np.nan))
    arch_p = float(def_arch) if def_arch is not None else float(np.nan)
    if np.isfinite(arch_p):
        if arch_p >= 0.05:
            arch_spec = {"title": "ARCH-LM Vol Cluster", "value": f"p = {arch_p:.3f}", "status": "PASS (Stable Vol)", "color": "#065f46", "bg": "#ecfdf5", "edge": "#10b981"}
        else:
            arch_spec = {"title": "ARCH-LM Vol Cluster", "value": f"p = {arch_p:.3f}", "status": "WARN (Vol Cluster)", "color": "#92400e", "bg": "#fffbeb", "edge": "#f59e0b"}
    else:
        arch_spec = {"title": "ARCH-LM Vol Cluster", "value": "p = N/A", "status": "N/A", "color": "#475569", "bg": "#f8fafc", "edge": "#cbd5e1"}

    def_pbo = afml_summary.get("pbo_cscv", stats_src.get("pbo_cscv", np.nan))
    pbo_v = float(def_pbo) if def_pbo is not None else float(np.nan)
    if np.isfinite(pbo_v):
        if pbo_v < 0.25:
            pbo_spec = {"title": "PBO (CSCV Overfit)", "value": f"{pbo_v * 100.0:.1f}%", "status": "PASS (Low Overfit)", "color": "#065f46", "bg": "#ecfdf5", "edge": "#10b981"}
        elif pbo_v <= 0.50:
            pbo_spec = {"title": "PBO (CSCV Overfit)", "value": f"{pbo_v * 100.0:.1f}%", "status": "BORDERLINE", "color": "#92400e", "bg": "#fffbeb", "edge": "#f59e0b"}
        else:
            pbo_spec = {"title": "PBO (CSCV Overfit)", "value": f"{pbo_v * 100.0:.1f}%", "status": "FAIL (High Overfit)", "color": "#991b1b", "bg": "#fef2f2", "edge": "#ef4444"}
    else:
        pbo_spec = {"title": "PBO (CSCV Overfit)", "value": "N/A", "status": "N/A (Need >=2 Trials)", "color": "#475569", "bg": "#f8fafc", "edge": "#cbd5e1"}

    return [adf_spec, lb_spec, arch_spec, pbo_spec]


def _draw_afml_status_badge(
    ax: Any,
    x: float,
    y: float,
    width: float,
    height: float,
    spec: Mapping[str, str],
) -> None:
    """Render one rounded regime-health status card inside normalized axes coordinates `[0, 1]`."""
    card = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.015,rounding_size=0.04",
        facecolor=spec["bg"],
        edgecolor=spec["edge"],
        linewidth=1.5,
        transform=ax.transAxes,
    )
    ax.add_patch(card)
    cx = x + 0.5 * width
    ax.text(
        cx,
        y + 0.76 * height,
        spec["title"],
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color="#1e293b",
    )
    ax.text(
        cx,
        y + 0.45 * height,
        spec["value"],
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=9.4,
        fontweight="bold",
        color=spec["color"],
    )
    ax.text(
        cx,
        y + 0.18 * height,
        spec["status"],
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=7.9,
        fontweight="bold",
        color=spec["color"],
    )


def _plot_afml_statistical_edge_panel(
    ax: Any,
    afml_summary: Mapping[str, Any],
    confidence: float,
) -> Dict[str, Any]:
    """Render Panel 1: Horizontal progress bars comparing PSR and DSR against the 95% threshold."""
    psr_val = float(afml_summary.get("psr", np.nan))
    dsr_val = float(afml_summary.get("dsr", np.nan))
    thresh_pct = float(confidence) * 100.0

    labels = ["DSR\n(Multi-Trial)", "PSR\n(SR > 0)"]
    raw_vals = [dsr_val, psr_val]
    pct_vals = [float(np.clip(v, 0.0, 1.0) * 100.0) if np.isfinite(v) else 0.0 for v in raw_vals]
    colors_and_tags = [_afml_confidence_color(v, pass_threshold=confidence) for v in raw_vals]
    y_pos = np.arange(len(labels), dtype=np.float64)

    ax.set_facecolor("white")
    ax.barh(y_pos, [100.0, 100.0], height=0.46, color="#f1f5f9", edgecolor="#e2e8f0", linewidth=1.0, zorder=1)
    ax.barh(
        y_pos,
        pct_vals,
        height=0.46,
        color=[c for c, _ in colors_and_tags],
        alpha=0.88,
        edgecolor="white",
        linewidth=1.0,
        zorder=2,
    )
    ax.axvline(thresh_pct, color="#0f172a", linestyle="--", linewidth=1.6, zorder=4)
    ax.text(
        thresh_pct - 1.5,
        1.48,
        f"{thresh_pct:.0f}% Threshold",
        ha="right",
        va="bottom",
        fontsize=8.3,
        fontweight="bold",
        color="#0f172a",
    )

    for idx, (val_pct, (color, tag), raw_v) in enumerate(zip(pct_vals, colors_and_tags, raw_vals)):
        lbl_str = f"{val_pct:.1f}%  {tag}" if np.isfinite(raw_v) else "N/A"
        ax.text(
            min(101.5, max(val_pct + 2.0, 3.0)) if val_pct < 78.0 else 101.5,
            y_pos[idx],
            lbl_str,
            va="center",
            ha="left",
            fontsize=9.0,
            fontweight="bold",
            color=color,
        )

    sr_raw = float(afml_summary.get("numerai_sharpe", np.nan))
    sr_lo = float(afml_summary.get("lo_adjusted_sharpe", np.nan))
    eff_k = float(afml_summary.get("effective_n_trials_onc", np.nan))
    note_parts: List[str] = []
    if np.isfinite(sr_raw):
        note_parts.append(f"Sharpe: {sr_raw:.2f}")
    if np.isfinite(sr_lo):
        note_parts.append(f"Lo-Adj SR: {sr_lo:.2f}")
    if np.isfinite(eff_k):
        note_parts.append(f"ONC E[K]: {eff_k:.1f}")
    if note_parts:
        ax.text(
            0.02,
            0.96,
            "  |  ".join(note_parts),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.2,
            fontweight="bold",
            color="#334155",
            bbox={"boxstyle": "round,pad=0.24", "facecolor": "#f8fafc", "edgecolor": "#e2e8f0"},
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.5, fontweight="bold")
    ax.set_xlim(0.0, 140.0)
    ax.set_ylim(-0.55, 1.72)
    ax.set_xlabel("Confidence (%)")
    ax.set_title("1. Statistical Edge (PSR & DSR)", fontsize=11.5, fontweight="bold", pad=10, loc="left")
    ax.grid(axis="x", color="#e2e8f0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return {"psr_status": colors_and_tags[1][1], "dsr_status": colors_and_tags[0][1]}


def _plot_afml_track_record_panel(
    ax: Any,
    afml_summary: Mapping[str, Any],
    confidence: float,
    periods_per_year: float,
) -> Dict[str, Any]:
    """Render Panel 2: Observed validation eras vs MinTRL with years-needed or Sufficient annotation."""
    ppy = max(1.0, float(periods_per_year))
    obs_eras = max(0, int(afml_summary.get("n_eras", 0)))
    obs_years = float(obs_eras) / ppy
    min_trl_raw = float(afml_summary.get("min_trl_eras", np.inf))
    is_finite_trl = bool(np.isfinite(min_trl_raw) and min_trl_raw > 0.0)
    is_sufficient = bool(is_finite_trl and float(obs_eras) >= min_trl_raw)

    ax.set_facecolor("white")
    y_pos = np.array([0.0, 1.0], dtype=np.float64)
    labels = [f"MinTRL\n({int(round(confidence * 100))}% Conf.)", "Observed\nVal Eras"]

    cap_val = max(float(obs_eras) * 3.2, 60.0)
    if is_sufficient:
        trl_plot = min_trl_raw
        trl_color = "#64748b"
        obs_color = "#059669"
        trl_label = f"{min_trl_raw:,.0f} eras ({min_trl_raw / ppy:.1f} yr)"
        surplus_yrs = (float(obs_eras) - min_trl_raw) / ppy
        badge_text = f"SUFFICIENT — Exceeds {int(round(confidence * 100))}% MinTRL by +{surplus_yrs:.1f} yrs"
        badge_fg, badge_bg, badge_edge = "#065f46", "#ecfdf5", "#10b981"
        x_max = max(float(obs_eras), trl_plot, 10.0) * 1.48
        more_years = 0.0
    elif is_finite_trl:
        capped = min_trl_raw > cap_val
        trl_plot = cap_val if capped else min_trl_raw
        trl_color = "#d97706" if (min_trl_raw - float(obs_eras)) / ppy <= 5.0 else "#dc2626"
        obs_color = "#2563eb"
        cap_suffix = " [capped]" if capped else ""
        trl_label = f"{min_trl_raw:,.0f}e ({min_trl_raw / ppy:.1f} yr){cap_suffix}"
        more_eras = max(0.0, min_trl_raw - float(obs_eras))
        more_years = more_eras / ppy
        badge_text = f"NEED +{more_years:.1f} MORE YRS ({more_eras:,.0f} eras) for {int(round(confidence * 100))}% confidence"
        badge_fg, badge_bg, badge_edge = (
            ("#92400e", "#fffbeb", "#f59e0b") if more_years <= 5.0 else ("#991b1b", "#fef2f2", "#ef4444")
        )
        x_max = max(float(obs_eras), trl_plot, 10.0) * 1.68
    else:
        trl_plot = cap_val
        trl_color = "#dc2626"
        obs_color = "#2563eb"
        trl_label = "∞ eras (SR ≤ 0)"
        badge_text = "INSUFFICIENT — Non-positive Sharpe (cannot reach 95% confidence)"
        badge_fg, badge_bg, badge_edge = "#991b1b", "#fef2f2", "#ef4444"
        x_max = max(float(obs_eras), trl_plot, 10.0) * 1.62
        more_years = float(np.inf)

    ax.barh(y_pos, [trl_plot, float(obs_eras)], height=0.46, color=[trl_color, obs_color], alpha=0.88, edgecolor="white", zorder=2)
    ax.text(
        trl_plot + 0.02 * x_max,
        y_pos[0],
        trl_label,
        va="center",
        ha="left",
        fontsize=8.6,
        fontweight="bold",
        color=trl_color,
    )
    ax.text(
        float(obs_eras) + 0.02 * x_max,
        y_pos[1],
        f"{obs_eras:,} eras ({obs_years:.1f} yr)",
        va="center",
        ha="left",
        fontsize=8.8,
        fontweight="bold",
        color=obs_color,
    )
    ax.text(
        0.5,
        0.92,
        badge_text,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8.5,
        fontweight="bold",
        color=badge_fg,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": badge_bg, "edgecolor": badge_edge, "linewidth": 1.2},
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.5, fontweight="bold")
    ax.set_xlim(0.0, x_max)
    ax.set_ylim(-0.55, 1.85)
    ax.set_xlabel("Track Record Length (Validation Eras)")
    ax.set_title("2. Track Record Sufficiency (Actual vs. MinTRL)", fontsize=11.5, fontweight="bold", pad=10, loc="left")
    ax.grid(axis="x", color="#e2e8f0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return {"sufficient": is_sufficient, "more_years_needed": more_years}


def _plot_afml_underwater_tuw_panel(
    ax: Any,
    corr_series: pd.Series,
    periods_per_year: float,
) -> Dict[str, Any]:
    """Render Panel 3: Shaded underwater drawdown curve annotating Max Drawdown and Longest TuW span."""
    dd_info = compute_drawdown_and_tuw(corr_series, is_returns=True, periods_per_year=periods_per_year)
    dd_s = dd_info["drawdown_series"]
    ax.set_facecolor("white")

    if len(dd_s) == 0:
        ax.text(0.5, 0.5, "No validation eras available", transform=ax.transAxes, ha="center", va="center", color="#64748b")
        ax.set_title("3. Underwater / Time-Underwater (TuW) Curve", fontsize=11.5, fontweight="bold", pad=10, loc="left")
        return dd_info

    x_pos = np.arange(len(dd_s), dtype=np.int64)
    uw_vals = -dd_s.to_numpy(dtype=np.float64)
    era_labels = dd_s.index.astype(str).to_numpy()
    max_dd = float(dd_info["max_drawdown"])
    tuw_eras = int(dd_info["tuw_max_eras"])
    tuw_years = float(dd_info["tuw_max_years"])

    ax.axhline(0.0, color="#0f172a", linewidth=1.2, zorder=3)
    ax.fill_between(x_pos, 0.0, uw_vals, color="#ef4444", alpha=0.28, zorder=2)
    ax.plot(x_pos, uw_vals, color="#b91c1c", linewidth=1.6, zorder=4, label="Underwater Drawdown (Cum. CORR)")

    span_start, span_end, span_len = _find_longest_underwater_span(dd_s)
    if span_start is not None and span_end is not None and span_len > 0:
        ax.axvspan(
            span_start,
            max(span_end, span_start + 0.5),
            color="#f59e0b",
            alpha=0.16,
            zorder=1,
            label=f"Longest TuW: {tuw_eras} eras ({tuw_years:.2f} yr)",
        )
        mid_x = 0.5 * (span_start + span_end)
        top_anchor = -0.08 * max(max_dd, 0.01)
        ha_span = "left" if mid_x < 0.25 * len(x_pos) else ("right" if mid_x > 0.75 * len(x_pos) else "center")
        ax.text(
            mid_x,
            top_anchor,
            f"Longest TuW: {tuw_eras} eras ({tuw_years:.2f} yr)",
            ha=ha_span,
            va="top",
            fontsize=8.2,
            fontweight="bold",
            color="#92400e",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#fffbeb", "edgecolor": "#f59e0b", "alpha": 0.94},
            zorder=6,
        )

    if max_dd > 1e-12:
        trough_pos = int(np.argmin(uw_vals))
        trough_val = float(uw_vals[trough_pos])
        trough_era = era_labels[trough_pos]
        ax.scatter([trough_pos], [trough_val], color="#991b1b", edgecolor="white", marker="v", s=80, zorder=6)
        x_offset = 10 if trough_pos < 0.65 * len(x_pos) else -10
        ha_dd = "left" if x_offset > 0 else "right"
        ax.annotate(
            f"Max DD: -{max_dd:.4f} pts\n@ Era {trough_era}",
            xy=(trough_pos, trough_val),
            xytext=(x_offset, -8),
            textcoords="offset points",
            ha=ha_dd,
            va="top",
            fontsize=8.2,
            fontweight="bold",
            color="#991b1b",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#fef2f2", "edgecolor": "#dc2626", "alpha": 0.95},
            arrowprops={"arrowstyle": "->", "color": "#991b1b", "linewidth": 1.1},
            zorder=7,
        )
        ax.set_ylim(-max_dd * 1.38, max_dd * 0.14)
    else:
        ax.text(
            0.5,
            0.45,
            "Zero Drawdown — Cumulative CORR stayed at High-Water Mark",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=8.8,
            fontweight="bold",
            color="#065f46",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#ecfdf5", "edgecolor": "#10b981"},
        )
        ax.set_ylim(-0.05, 0.02)

    tick_step = max(1, len(x_pos) // 8)
    ax.set_xticks(x_pos[::tick_step])
    ax.set_xticklabels(era_labels[::tick_step], rotation=35, ha="right", fontsize=8.0)
    ax.set_xlabel("Validation Era")
    ax.set_ylabel("Cum. CORR Below Peak (pts)")
    ax.set_title("3. Underwater / Time-Underwater (TuW) Curve", fontsize=11.5, fontweight="bold", pad=10, loc="left")
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.0)
    ax.grid(axis="y", color="#e2e8f0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return dd_info


def _plot_afml_concentration_regime_panel(
    fig: Any,
    subplot_spec: Any,
    afml_summary: Mapping[str, Any],
    regime_stats: Optional[Mapping[str, Any]],
) -> List[Dict[str, str]]:
    """Render Panel 4: HHI (+)/(-) concentration bars above ADF / Ljung-Box / ARCH-LM / PBO status badges."""
    sub_gs = subplot_spec.subgridspec(2, 1, height_ratios=[1.05, 1.25], hspace=0.45)
    ax_hhi = fig.add_subplot(sub_gs[0])
    ax_badges = fig.add_subplot(sub_gs[1])

    hhi_pos = float(afml_summary.get("hhi_pos", np.nan))
    hhi_neg = float(afml_summary.get("hhi_neg", np.nan))
    hhi_vals = [hhi_neg if np.isfinite(hhi_neg) else 0.0, hhi_pos if np.isfinite(hhi_pos) else 0.0]
    hhi_meta = [_afml_hhi_color(hhi_neg), _afml_hhi_color(hhi_pos)]
    y_pos = np.array([0.0, 1.0], dtype=np.float64)

    ax_hhi.set_facecolor("white")
    ax_hhi.barh(y_pos, [1.0, 1.0], height=0.48, color="#f1f5f9", edgecolor="#e2e8f0", linewidth=0.9, zorder=1)
    ax_hhi.barh(y_pos, hhi_vals, height=0.48, color=[c for c, _ in hhi_meta], alpha=0.88, edgecolor="white", zorder=2)
    ax_hhi.axvline(0.15, color="#059669", linestyle=":", linewidth=1.2, zorder=3)
    ax_hhi.axvline(0.30, color="#dc2626", linestyle="--", linewidth=1.2, zorder=3)
    ax_hhi.text(0.15, 1.44, "Even ≤0.15", ha="center", va="bottom", fontsize=7.6, color="#065f46")
    ax_hhi.text(0.30, 1.44, "Conc. >0.30", ha="left", va="bottom", fontsize=7.6, color="#991b1b")

    for idx, (val, (col, tag), raw_v) in enumerate(zip(hhi_vals, hhi_meta, [hhi_neg, hhi_pos])):
        txt = f"{val:.3f} ({tag})" if np.isfinite(raw_v) else "N/A"
        ax_hhi.text(
            min(val + 0.03, 0.72),
            y_pos[idx],
            txt,
            va="center",
            ha="left",
            fontsize=8.4,
            fontweight="bold",
            color=col,
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.88},
            zorder=5,
        )

    ax_hhi.set_yticks(y_pos)
    ax_hhi.set_yticklabels(["HHI (−) Losses", "HHI (+) Gains"], fontsize=9.0, fontweight="bold")
    ax_hhi.set_xlim(0.0, 1.15)
    ax_hhi.set_ylim(-0.5, 1.75)
    ax_hhi.set_xlabel("Concentration Index (0 = Even, 1 = Single Era)", fontsize=8.5)
    ax_hhi.set_title("4. Concentration & Regime Health", fontsize=11.5, fontweight="bold", pad=10, loc="left")
    ax_hhi.grid(axis="x", color="#e2e8f0", linewidth=0.7)
    ax_hhi.set_axisbelow(True)
    ax_hhi.spines["top"].set_visible(False)
    ax_hhi.spines["right"].set_visible(False)

    ax_badges.set_facecolor("white")
    ax_badges.set_axis_off()
    badge_specs = _resolve_regime_badge_specs(afml_summary, regime_stats=regime_stats)
    positions = (
        (0.01, 0.53, 0.46, 0.42),
        (0.52, 0.53, 0.46, 0.42),
        (0.01, 0.03, 0.46, 0.42),
        (0.52, 0.03, 0.46, 0.42),
    )
    for (bx, by, bw, bh), spec in zip(positions, badge_specs):
        _draw_afml_status_badge(ax_badges, bx, by, bw, bh, spec)
    return badge_specs


def plot_afml_backtest_story(
    era_corrs: Any,
    afml_summary: Mapping[str, Any],
    *,
    regime_stats: Optional[Mapping[str, Any]] = None,
    title: str = "Train-CV-Locked Winner",
    confidence: float = 0.95,
    periods_per_year: float = 52.0,
    save_path: Optional[Any] = None,
) -> Dict[str, Any]:
    """Plot a 2x2 AFML statistical credibility visual story for the Train-CV-Locked Winner.

    Panels:
      1. Statistical Edge (PSR & DSR vs 95% confidence threshold).
      2. Track Record Sufficiency (Observed Validation Eras vs MinTRL).
      3. Underwater / Time-Underwater (TuW) Curve with Max Drawdown & Longest TuW annotations.
      4. Concentration (HHI + / -) & Regime Health status badges (ADF, Ljung-Box, ARCH-LM, PBO).
    """
    corr_s = pd.Series(era_corrs, dtype=np.float64).dropna().sort_index()
    summary_dict = dict(afml_summary)
    if "n_eras" not in summary_dict or not summary_dict.get("n_eras"):
        summary_dict["n_eras"] = int(len(corr_s))

    fig = plt.figure(figsize=(16.5, 10.6), facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.26)

    ax_edge = fig.add_subplot(gs[0, 0])
    ax_trl = fig.add_subplot(gs[0, 1])
    ax_uw = fig.add_subplot(gs[1, 0])

    edge_meta = _plot_afml_statistical_edge_panel(ax_edge, summary_dict, confidence=confidence)
    trl_meta = _plot_afml_track_record_panel(ax_trl, summary_dict, confidence=confidence, periods_per_year=periods_per_year)
    dd_meta = _plot_afml_underwater_tuw_panel(ax_uw, corr_s, periods_per_year=periods_per_year)
    badges_meta = _plot_afml_concentration_regime_panel(fig, gs[1, 1], summary_dict, regime_stats=regime_stats)

    fig.suptitle(
        f"AFML Backtest Statistical Credibility Story — {title}",
        fontsize=14.5,
        fontweight="bold",
        color="#0f172a",
        y=0.975,
    )
    fig.subplots_adjust(left=0.08, right=0.97, top=0.90, bottom=0.08)

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=140)
    plt.show()
    plt.close(fig)
    del fig
    gc.collect()

    return {
        "title": str(title),
        "psr_status": edge_meta["psr_status"],
        "dsr_status": edge_meta["dsr_status"],
        "track_record_sufficient": trl_meta["sufficient"],
        "more_years_needed": trl_meta["more_years_needed"],
        "max_drawdown": float(dd_meta.get("max_drawdown", 0.0)),
        "tuw_max_eras": int(dd_meta.get("tuw_max_eras", 0)),
        "tuw_max_years": float(dd_meta.get("tuw_max_years", 0.0)),
        "regime_badges": badges_meta,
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

def select_tail_risk_series(tail_df: pd.DataFrame, confidence_pct: float) -> pd.Series:
    """Select one confidence row from `tail_df` using native pandas index lookup."""
    indexed = tail_df.drop_duplicates(subset=["confidence_pct"], keep="first").set_index("confidence_pct")
    target_key = float(confidence_pct) if float(confidence_pct) in indexed.index else indexed.index[0]
    return indexed.loc[target_key]


def add_stress_scenario_colors(stress_df: pd.DataFrame, start_capital: float) -> pd.DataFrame:
    """Pure DataFrame transform adding vectorized stress bar colors via `np.select`."""
    end_capitals = pd.to_numeric(stress_df["end_capital_gbp"], errors="coerce")
    colors = np.select(
        [end_capitals >= float(start_capital), end_capitals >= 0.65 * float(start_capital)],
        ["#15803d", "#d97706"],
        default="#dc2626",
    )
    return stress_df.assign(bar_color=colors)


def plot_tail_risk_and_stress_dashboard(
    stress_result: Mapping[str, Any],
    *,
    variant_name: str = "Winner",
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    title_prefix: str = "",
    save_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Plot a 2x2 digestible dashboard: Fat-Tail VaR/CVaR, Kadane Losing Streak, Liquidity-Drought Waterfall & Verdict."""
    tail_df = stress_result["tail_risk_df"] if "tail_risk_df" in stress_result else None
    stress_df = stress_result["stress_scenarios_df"] if "stress_scenarios_df" in stress_result else None
    weekly_gbp = stress_result["weekly_pnl_gbp"] if "weekly_pnl_gbp" in stress_result else None
    base_pnl = stress_result["baseline_pnl"] if "baseline_pnl" in stress_result else {}
    kadane_gbp = stress_result["kadane_gbp"] if "kadane_gbp" in stress_result else {}

    if tail_df is None or len(tail_df) == 0 or stress_df is None or len(stress_df) == 0:
        return dict(stress_result)

    status = str(stress_result["verdict_status"]) if "verdict_status" in stress_result else "CAUTION"
    status_palette = pd.Series({"RESILIENT": "#15803d", "CAUTION": "#b45309", "FRAGILE": "#b91c1c"})
    status_color = str(status_palette.loc[status]) if status in status_palette.index else "#334155"
    tail_98_series = select_tail_risk_series(tail_df, 98.0)
    tail_99_series = select_tail_risk_series(tail_df, 99.0)

    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5))

    # --- Panel 1 (Top-Left): Weekly Wallet Return Distribution (Normalized to £1,000) + Bell Curve vs Fat-Tail Fit ---
    ax0 = axes[0, 0]
    w_plot = stress_result.get("weekly_pnl_normalized_gbp", weekly_gbp)
    w_vals = np.asarray(w_plot, dtype=np.float64)
    w_vals = w_vals[np.isfinite(w_vals)]
    if len(w_vals) >= 5 and float(np.std(w_vals)) > 1e-12:
        ax0.hist(w_vals, bins=min(30, max(10, len(w_vals) // 6)), density=True, color="#93c5fd", alpha=0.55, edgecolor="#1d4ed8", label="Compounding-Adjusted Weekly P&L (£/£1k)")
        x_grid = np.linspace(float(np.min(w_vals)) * 1.25, float(np.max(w_vals)) * 1.15, 250)
        mu_g, sig_g = float(np.mean(w_vals)), float(np.std(w_vals, ddof=1))
        ax0.plot(x_grid, stats.norm.pdf(x_grid, loc=mu_g, scale=sig_g), color="#475569", linestyle="--", linewidth=1.8, label="Bell-Curve (Normal) Fit")
        try:
            df_t, loc_t, scale_t = stats.t.fit(w_vals)
            df_t = float(np.clip(df_t, 2.05, 100.0))
            ax0.plot(x_grid, stats.t.pdf(x_grid, df_t, loc=loc_t, scale=max(float(scale_t), 1e-9)), color="#dc2626", linewidth=2.2, label=f"Fat-Tail Fit (Student-t, df={df_t:.1f})")
        except Exception:
            pass
        ax0.axvline(float(tail_98_series.loc["normal_var_gbp"]), color="#475569", linestyle=":", linewidth=1.6, label=f"98% VaR Bell-Curve: £{tail_98_series.loc['normal_var_gbp']:+.2f}")
        ax0.axvline(float(tail_98_series.loc["student_t_var_gbp"]), color="#dc2626", linestyle="-.", linewidth=1.8, label=f"98% VaR Fat-Tail: £{tail_98_series.loc['student_t_var_gbp']:+.2f}")
        ax0.axvline(float(tail_98_series.loc["student_t_cvar_gbp"]), color="#7f1d1d", linestyle="-", linewidth=1.8, label=f"98% Tail Avg (CVaR): £{tail_98_series.loc['student_t_cvar_gbp']:+.2f}")
    ax0.set_title("Weekly Return Tail Risk: Bell Curve vs. Fat Tails (1-in-50 Week)", fontsize=10.5, fontweight="bold")
    ax0.set_xlabel("Compounding-Adjusted Weekly Return (£ Equivalent per £1,000 Equity)")
    ax0.set_ylabel("Density")
    ax0.grid(alpha=0.25)
    ax0.legend(fontsize=8.0, loc="upper right", frameon=True)

    # --- Panel 2 (Top-Right): Worst Contiguous Losing Streak (Open-Era & Settled Equity Pain Alignment) ---
    ax1 = axes[0, 1]
    eq_curve = pd.Series(base_pnl.get("equity_curve", pd.Series(dtype=np.float64)), dtype=np.float64)
    start_cap = float(base_pnl.get("start_capital", DEFAULT_START_CAPITAL_GBP))
    settle_lag = max(1, int(kadane_gbp.get("settlement_rounds", base_pnl.get("settlement_rounds", CLASSIC_SETTLEMENT_ROUNDS))))
    if not eq_curve.empty:
        x_idx = np.arange(len(eq_curve))
        eq_arr = eq_curve.to_numpy(dtype=np.float64)
        ax1.plot(x_idx, eq_arr, color="#0f766e", linewidth=2.0, label="Wallet Equity (£)")
        ax1.axhline(start_cap, color="#64748b", linestyle="--", linewidth=1.0, label=f"Start (£{start_cap:,.0f})")
        if bool(kadane_gbp.get("has_losing_streak", False)):
            idx_list = eq_curve.index.tolist()
            s_era = kadane_gbp.get("start_era")
            e_era = kadane_gbp.get("end_era")
            if s_era in idx_list and e_era in idx_list:
                s_pos = idx_list.index(s_era)
                e_pos = idx_list.index(e_era)
                s_settle = min(len(eq_arr) - 1, s_pos + settle_lag)
                e_settle = min(len(eq_arr) - 1, e_pos + settle_lag)
                ax1.axvspan(s_pos, max(e_pos, s_pos + 0.6), color="#f59e0b", alpha=0.16, label=f"Open-Era Burn Streak ({kadane_gbp['streak_len_eras']}e)")
                ax1.axvspan(s_settle, max(e_settle, s_settle + 0.6), color="#ef4444", alpha=0.24, label=f"Settled Equity Pain (+{settle_lag}e lag)")
                ax1.annotate(
                    f"Worst Burn Streak ({kadane_gbp['streak_len_eras']}e):\n"
                    f"Burn £{kadane_gbp['cumulative_loss']:+,.2f} | settles +{settle_lag}e later",
                    xy=((s_settle + e_settle) / 2.0, float(eq_arr[e_settle])),
                    xytext=(0.04, 0.86),
                    textcoords="axes fraction",
                    fontsize=8.3,
                    fontweight="bold",
                    color="#991b1b",
                    bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fef2f2", "edgecolor": "#dc2626"},
                    arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.2},
                )
        tick_step = max(1, len(eq_curve) // 6)
        tick_pos = list(range(0, len(eq_curve), tick_step))
        ax1.set_xticks(tick_pos)
        ax1.set_xticklabels([str(eq_curve.index[p]) for p in tick_pos], fontsize=8.5)
    ax1.set_title("Worst Contiguous Losing Streak: Open-Era vs. Settled Equity Pain", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Validation Era")
    ax1.set_ylabel("Wallet Value (£)")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8.0, loc="lower right", frameon=True)

    # --- Panel 3 (Bottom-Left): Liquidity-Drought & Friction Stress Waterfall ---
    ax2 = axes[1, 0]
    styled_stress_df = add_stress_scenario_colors(stress_df, start_cap)
    reversed_stress_df = styled_stress_df.loc[styled_stress_df.index[::-1]]
    scen_names = reversed_stress_df["scenario"].tolist()
    scen_caps = reversed_stress_df["end_capital_gbp"].to_numpy(dtype=np.float64)
    scen_rets = reversed_stress_df["total_return_pct"].to_numpy(dtype=np.float64)
    bar_colors = reversed_stress_df["bar_color"].tolist()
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
    base_row = styled_stress_df.loc[styled_stress_df.index[0]]
    fric_row = styled_stress_df.loc[styled_stress_df.index[min(1, len(styled_stress_df) - 1)]]
    comb_row = styled_stress_df.loc[styled_stress_df.index[-1]]
    start_lbl = _format_era_label(kadane_gbp["start_era"] if "start_era" in kadane_gbp else None, era_dates)
    end_lbl = _format_era_label(kadane_gbp["end_era"] if "end_era" in kadane_gbp else None, era_dates)

    rec_yrs = float(tail_98_series.loc["gaussian_implied_recurrence_years"]) if "gaussian_implied_recurrence_years" in tail_98_series.index else 0.0
    obs_yrs = float(tail_98_series.loc["observed_years"]) if "observed_years" in tail_98_series.index else 0.0
    exc_k = float(tail_98_series.loc["excess_kurtosis"]) if "excess_kurtosis" in tail_98_series.index else 0.0
    card_lines = [
        f"STRESS VERDICT: {status}",
        "",
        f"1. 1-in-50 Bad Week (98% Compounding-Adjusted Tail Risk):",
        f"   • Normal Bell-Curve VaR:    £{tail_98_series.loc['normal_var_gbp']:+.2f}/wk per £1k",
        f"   • Fat-Tail (Student-t) VaR: £{tail_98_series.loc['student_t_var_gbp']:+.2f}/wk  ({tail_98_series.loc['fat_tail_ratio']:.2f}x normal)",
        f"   • Avg Loss in Worst 2% (CVaR): £{tail_98_series.loc['student_t_cvar_gbp']:+.2f}/wk | Kurtosis={exc_k:+.2f}",
        f"   • Normal claims worst wk = 1-in-{rec_yrs:,.1f} yrs (observed in {obs_yrs:.1f} yrs!)",
        f"   • 1-in-100 Extreme Week (99% Fat-Tail): £{tail_99_series.loc['student_t_var_gbp']:+.2f}/wk",
        "",
        f"2. Worst Consecutive Losing Streak (Kadane):",
        f"   • {kadane_gbp['streak_len_eras'] if 'streak_len_eras' in kadane_gbp else 0} consecutive eras ({start_lbl} -> {end_lbl})",
        f"   • Cumulative Burn: £{kadane_gbp['cumulative_loss'] if 'cumulative_loss' in kadane_gbp else 0.0:+,.2f} (hits equity +{settle_lag}e later)",
        "",
        f"3. Real-World Friction & Liquidity Lockup:",
        f"   • Baseline Realistic Live: £{base_row.loc['end_capital_gbp']:,.2f} ({base_row.loc['total_return_pct']:+.1f}%)",
        f"   • After Turnover Churn + Spread: £{fric_row.loc['end_capital_gbp']:,.2f} ({fric_row.loc['total_return_pct']:+.1f}%)",
        f"   • Combined Drought (Lockup Crash): £{comb_row.loc['end_capital_gbp']:,.2f} ({comb_row.loc['total_return_pct']:+.1f}%)",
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
    hk_pct = float(sizing_result.get("half_cagr_max_fraction", 0.0)) * 100.0
    if rec_pct > 0.0:
        ax0.axvline(rec_pct, color="#2563eb", linestyle="-.", linewidth=1.6, label=f"Recommended: {rec_pct:.0f}% deployed")
    if hk_pct > 0.0 and abs(hk_pct - rec_pct) >= 5.0:
        ax0.axvline(hk_pct, color="#d97706", linestyle=":", linewidth=1.5, label=f"Half-CAGR-Max safety: {hk_pct:.0f}%")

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
        f"   • Half-Historical-CAGR Safety Rule: {hk_pct:.0f}% deployed (NOT robust forward Kelly)",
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


# ---------------------------------------------------------------------------
# Quant Signal Quality 2x2 Dashboard (Markov, Alpha-Beta, Diversification, Kalman Edge)
# ---------------------------------------------------------------------------

def draw_markov_heatmap_panel(fig: Any, axis: Any, markov_result: Mapping[str, Any]) -> None:
    """Draw Panel 1: 3x3 Markov 1-step regime transition heatmap."""
    transition_df = markov_result.get("transition_matrix_df")
    if not isinstance(transition_df, pd.DataFrame) or transition_df.empty:
        axis.text(0.5, 0.5, "Markov transition matrix unavailable", ha="center", va="center", transform=axis.transAxes)
        axis.set_title("Markov Regime Transitions P", fontsize=10.5, fontweight="bold")
        return
    matrix = transition_df.to_numpy(dtype=np.float64)
    image = axis.imshow(matrix, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
    labels = [str(col) for col in transition_df.columns]
    axis.set_xticks(np.arange(len(labels)))
    axis.set_yticks(np.arange(len(labels)))
    axis.set_xticklabels(labels, fontsize=8.8)
    axis.set_yticklabels(labels, fontsize=8.8)
    for row_idx in range(matrix.shape[0]):
        for col_idx in range(matrix.shape[1]):
            prob_value = float(matrix[row_idx, col_idx])
            axis.text(col_idx, row_idx, f"{prob_value * 100:.1f}%", ha="center", va="center", fontsize=9.5, fontweight="bold", color="white" if prob_value > 0.52 else "#0f172a")
    axis.set_xlabel("Next-Era Regime (t+1)")
    axis.set_ylabel("Current Regime (t)")
    expected_duration = markov_result.get("expected_stress_duration_eras", np.nan)
    axis.set_title(f"Markov 1-Step Regime Transitions P (E[Stress Run]={expected_duration:.1f}e)", fontsize=10.5, fontweight="bold")
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)


def draw_alpha_beta_scatter_panel(axis: Any, alpha_beta_result: Mapping[str, Any], variant_name: str) -> None:
    """Draw Panel 2: Benchmark Alpha-Beta scatter plot with `statsmodels` OLS regression line."""
    aligned_df = alpha_beta_result.get("aligned_df")
    if isinstance(aligned_df, pd.DataFrame) and len(aligned_df) >= 5:
        benchmark_x = aligned_df["bench"].to_numpy(dtype=np.float64)
        model_y = aligned_df["model"].to_numpy(dtype=np.float64)
        alpha_val = float(alpha_beta_result.get("alpha", 0.0))
        beta_val = float(alpha_beta_result.get("beta", 0.0))
        r_squared = float(alpha_beta_result.get("r_squared", 0.0))
        p_value = float(alpha_beta_result.get("alpha_p_value", 1.0))
        axis.scatter(benchmark_x, model_y, color="#2563eb", alpha=0.45, s=22, label="Validation Eras")
        line_grid = np.linspace(float(np.min(benchmark_x)), float(np.max(benchmark_x)), 80)
        axis.plot(line_grid, alpha_val + beta_val * line_grid, color="#dc2626", linewidth=2.2, label=f"OLS: α={alpha_val:+.4f} (p={p_value:.3f}), β={beta_val:.2f}, R²={r_squared:.2f}")
        axis.axhline(0.0, color="#64748b", linestyle=":", linewidth=1.0)
        axis.axvline(0.0, color="#64748b", linestyle=":", linewidth=1.0)
        axis.legend(fontsize=8.5, loc="upper left", frameon=True)
    else:
        axis.text(0.5, 0.5, "Benchmark series unavailable for Alpha–Beta", ha="center", va="center", transform=axis.transAxes)
    axis.set_xlabel("v6 Benchmark Era CORR")
    axis.set_ylabel(f"{variant_name} Era CORR")
    axis.set_title(f"Benchmark Alpha–Beta Decomposition [{alpha_beta_result.get('verdict', 'N/A')}]", fontsize=10.5, fontweight="bold")
    axis.grid(alpha=0.25)


def draw_cross_variant_corr_panel(fig: Any, axis: Any, diversification_result: Mapping[str, Any]) -> None:
    """Draw Panel 3: Cross-variant correlation heatmap with Top-2 blend Sharpe lift."""
    corr_matrix = diversification_result.get("all_era_corr_matrix")
    if not isinstance(corr_matrix, pd.DataFrame) or corr_matrix.empty:
        axis.text(0.5, 0.5, "Need >=2 models for cross-variant diversification", ha="center", va="center", transform=axis.transAxes)
        axis.set_title("Cross-Variant Diversification", fontsize=10.5, fontweight="bold")
        return
    matrix = corr_matrix.to_numpy(dtype=np.float64)
    image = axis.imshow(matrix, cmap="RdYlBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    short_names = [str(col)[:18] for col in corr_matrix.columns]
    axis.set_xticks(np.arange(len(short_names)))
    axis.set_yticks(np.arange(len(short_names)))
    axis.set_xticklabels(short_names, rotation=35, ha="right", fontsize=8.0)
    axis.set_yticklabels(short_names, fontsize=8.0)
    for row_idx in range(matrix.shape[0]):
        for col_idx in range(matrix.shape[1]):
            corr_value = float(matrix[row_idx, col_idx])
            axis.text(col_idx, row_idx, f"{corr_value:.2f}", ha="center", va="center", fontsize=8.0, color="white" if abs(corr_value) > 0.6 else "#0f172a")
    blend_summary = diversification_result.get("blend_summary") or {}
    sharpe_lift = float(blend_summary.get("sharpe_uplift_vs_best_single", 0.0))
    axis.set_title(f"Cross-Variant Correlation (Top-2 Blend Sharpe Lift: {sharpe_lift:+.3f})", fontsize=10.5, fontweight="bold")
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)


def draw_kalman_edge_panel(axis: Any, stability_result: Mapping[str, Any]) -> None:
    """Draw Panel 4: Fast vs. Slow EWM causal Kalman edge trajectory."""
    kalman_fast = stability_result.get("kalman_fast_series")
    kalman_slow = stability_result.get("kalman_slow_series")
    if isinstance(kalman_fast, pd.Series) and len(kalman_fast) > 0 and isinstance(kalman_slow, pd.Series):
        x_positions = np.arange(len(kalman_fast))
        fast_values = kalman_fast.to_numpy(dtype=np.float64)
        slow_values = kalman_slow.to_numpy(dtype=np.float64)
        axis.plot(x_positions, fast_values, color="#f59e0b", linewidth=1.4, alpha=0.82, label=f"Fast Causal Kalman (latest={float(fast_values[-1]):+.4f})")
        axis.plot(x_positions, slow_values, color="#0f766e", linewidth=2.3, label=f"Slow Causal Kalman (latest={float(slow_values[-1]):+.4f})")
        axis.axhline(0.0, color="#1e293b", linestyle="--", linewidth=1.1)
        axis.axvline(len(kalman_fast) // 2, color="#64748b", linestyle=":", linewidth=1.2, label="Early / Late Val Split")
        tick_step = max(1, len(kalman_fast) // 6)
        ticks = list(range(0, len(kalman_fast), tick_step))
        axis.set_xticks(ticks)
        axis.set_xticklabels([str(kalman_fast.index[pos]) for pos in ticks], fontsize=8.3)
        axis.legend(fontsize=8.3, loc="best", frameon=True)
    else:
        axis.text(0.5, 0.5, "Insufficient eras for Kalman edge monitor", ha="center", va="center", transform=axis.transAxes)
    axis.set_xlabel("Validation Era")
    axis.set_ylabel("Filtered Per-Era CORR")
    axis.set_title(f"Forward Stability & Causal Kalman Edge [{stability_result.get('verdict', 'N/A')}]", fontsize=10.5, fontweight="bold")
    axis.grid(alpha=0.25)


def plot_quant_alpha_regime_stability_dashboard(
    *,
    markov_result: Mapping[str, Any],
    alpha_beta_result: Mapping[str, Any],
    diversification_result: Mapping[str, Any],
    stability_result: Mapping[str, Any],
    variant_name: str = "Winner",
    title_prefix: str = "",
    save_path: Optional[Union[str, Path]] = None,
) -> None:
    """Controller rendering the 2x2 Quant Signal Quality Dashboard."""
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.2), facecolor="white")
    draw_markov_heatmap_panel(fig, axes[0, 0], markov_result)
    draw_alpha_beta_scatter_panel(axes[0, 1], alpha_beta_result, variant_name)
    draw_cross_variant_corr_panel(fig, axes[1, 0], diversification_result)
    draw_kalman_edge_panel(axes[1, 1], stability_result)
    prefix = f"{title_prefix} — " if title_prefix else ""
    fig.suptitle(f"{prefix}Markov Regimes, Benchmark Alpha–Beta, Diversification & Forward Stability — {variant_name}", fontsize=12.5, fontweight="bold", y=0.995)
    finalize_and_save_figure(fig, save_path, dpi=150)


def _apply_clean_story_axes(ax: Any, *, grid_axis: str = "x") -> None:
    """Apply clean Storytelling-with-Data styling: no top/right spines and subtle gridlines."""
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#334155")
    ax.grid(axis=grid_axis, color="#e2e8f0", linewidth=0.75, zorder=0)
    ax.set_axisbelow(True)


def _draw_structural_break_top_panel(
    ax: Any,
    break_result: Mapping[str, Any],
    *,
    era_arr: np.ndarray,
    gap_vals: np.ndarray,
    roll_vals: np.ndarray,
    regime1_label: str,
    regime2_label: str,
) -> Tuple[float, float, float]:
    """Draw the shaded dual-regime gap series, trailing average, regime means, and latest callout."""
    r1_bg, r1_fg, r1_raw = "#fdf7f0", "#7c5a36", "#b89672"
    r2_bg, r2_fg, r2_raw = "#f0f7f9", "#1e5b68", "#7aa6b1"
    break_era = float(break_result["break_era"])
    split_pos = int(break_result["break_index"])
    r1_mean = float(break_result["regime1_mean"])
    r2_mean = float(break_result["regime2_mean"])
    has_bench = bool(break_result.get("has_benchmark", False))
    roll_win = int(break_result.get("rolling_window", 20))
    x_min, x_max = float(era_arr[0]), float(era_arr[-1])
    x_pad = max(1.0, (x_max - x_min) * 0.025)

    ax.axvspan(x_min - x_pad, break_era, color=r1_bg, alpha=0.85, zorder=0)
    ax.axvspan(break_era, x_max + x_pad, color=r2_bg, alpha=0.85, zorder=0)
    ax.axvline(break_era, color="#1e5b68", linewidth=1.3, zorder=3)
    ax.axhline(0.0, color="#94a3b8", linewidth=0.9, zorder=1)
    ax.plot(era_arr[:split_pos], gap_vals[:split_pos], color=r1_raw, linewidth=0.9, alpha=0.82, zorder=2, label="Per-era gap" if has_bench else "Per-era CORR")
    ax.plot(era_arr[split_pos:], gap_vals[split_pos:], color=r2_raw, linewidth=0.9, alpha=0.82, zorder=2)
    ax.plot(era_arr[:split_pos], roll_vals[:split_pos], color=r1_fg, linewidth=2.4, zorder=4, label=f"{roll_win}-era trailing average")
    ax.plot(era_arr[split_pos:], roll_vals[split_pos:], color=r2_fg, linewidth=2.4, zorder=4)
    ax.hlines(r1_mean, x_min, break_era, colors=r1_fg, linestyles="--", linewidth=1.5, zorder=3, label="Regime average")
    ax.hlines(r2_mean, break_era, x_max, colors=r2_fg, linestyles="--", linewidth=1.5, zorder=3)

    fin_roll = np.flatnonzero(np.isfinite(roll_vals))
    if len(fin_roll) > 0:
        last_i = int(fin_roll[-1])
        ax.scatter([era_arr[last_i]], [roll_vals[last_i]], s=48, facecolor="white", edgecolor=r2_fg, linewidth=2.0, zorder=5)
        ax.annotate(
            f"Latest {roll_win}-era\n{roll_vals[last_i]:+.4f}",
            xy=(era_arr[last_i], roll_vals[last_i]),
            xytext=(-58, 18),
            textcoords="offset points",
            fontsize=8.6,
            fontweight="bold",
            color=r2_fg,
            ha="center",
            arrowprops={"arrowstyle": "-", "color": r2_fg, "lw": 0.9},
        )

    y_lo, y_hi = ax.get_ylim()
    y_span = max(y_hi - y_lo, 0.01)
    ax.set_ylim(y_lo - 0.06 * y_span, y_hi + 0.22 * y_span)
    y_top_lim = ax.get_ylim()[1]
    r1_range = f"Era {int(break_result['regime1_start_era'])}–{int(break_result['regime1_end_era'])}"
    r2_range = f"Era {int(break_result['regime2_start_era'])}–{int(break_result['regime2_end_era'])}"
    ax.text(x_min + 0.02 * (x_max - x_min), y_top_lim - 0.055 * y_span, regime1_label, fontsize=11.0, fontweight="bold", color=r1_fg, va="top")
    ax.text(x_min + 0.02 * (x_max - x_min), y_top_lim - 0.135 * y_span, f"Average ({r1_range}): {r1_mean:+.4f}", fontsize=9.2, color="#334155", va="top")
    ax.text(break_era + 0.02 * (x_max - x_min), y_top_lim - 0.055 * y_span, regime2_label, fontsize=11.0, fontweight="bold", color=r2_fg, va="top")
    ax.text(break_era + 0.02 * (x_max - x_min), y_top_lim - 0.135 * y_span, f"Average ({r2_range}): {r2_mean:+.4f}", fontsize=9.2, color="#334155", va="top")
    ax.set_xlim(x_min - x_pad, x_max + x_pad)
    ax.set_ylabel("Alpha Gap (CORR)" if has_bench else "Per-Era CORR", fontsize=9.5, color="#334155")
    ax.grid(axis="y", color="#cbd5e1", linewidth=0.65, alpha=0.7)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.13), ncol=3, frameon=False, fontsize=8.8)
    return x_min, x_max, x_pad


def _draw_structural_break_checkpoint_panel(
    ax: Any,
    break_result: Mapping[str, Any],
    *,
    x_min: float,
    x_max: float,
    x_pad: float,
    bottom_title: Optional[str],
) -> None:
    """Draw the synced lower checkpoint panel (Model % of Benchmark or cumulative CORR)."""
    r1_bg, r1_fg = "#fdf7f0", "#7c5a36"
    r2_bg, r2_fg = "#f0f7f9", "#1e5b68"
    break_era = float(break_result["break_era"])
    has_bench = bool(break_result.get("has_benchmark", False))
    ax.axvspan(x_min - x_pad, break_era, color=r1_bg, alpha=0.85, zorder=0)
    ax.axvspan(break_era, x_max + x_pad, color=r2_bg, alpha=0.85, zorder=0)
    ax.axvline(break_era, color="#1e5b68", linewidth=1.3, zorder=3)

    cp_df = break_result.get("checkpoints_df")
    if isinstance(cp_df, pd.DataFrame) and not cp_df.empty:
        cp_x = cp_df["checkpoint_era"].to_numpy(dtype=np.float64)
        use_rel = has_bench and cp_df["relative_pct"].notna().sum() >= 3
        cp_y = cp_df["relative_pct"].to_numpy(dtype=np.float64) if use_rel else cp_df["cumulative_gap"].to_numpy(dtype=np.float64)
        cp_lbls = cp_df["label"].astype(str).tolist()
        if np.any(cp_x < break_era):
            ax.plot(cp_x[cp_x < break_era], cp_y[cp_x < break_era], color=r1_fg, marker="o", markersize=4.5, linewidth=1.6, zorder=4)
        if np.any(cp_x >= break_era):
            ax.plot(cp_x[cp_x >= break_era], cp_y[cp_x >= break_era], color=r2_fg, marker="o", markersize=4.5, linewidth=1.6, zorder=4)
        ax.axhline(100.0 if use_rel else 0.0, color="#94a3b8", linestyle=":", linewidth=0.9, zorder=1)
        fin_cp = np.flatnonzero(np.isfinite(cp_y))
        if len(fin_cp) > 0:
            key_indices = sorted({int(fin_cp[0]), int(fin_cp[np.argmin(cp_y[fin_cp])]), int(fin_cp[np.argmax(cp_y[fin_cp])]), int(fin_cp[-1])})
            for k_i in key_indices:
                val_txt = f"{cp_lbls[k_i]}  {cp_y[k_i]:.1f}%" if use_rel else f"{cp_lbls[k_i]}  {cp_y[k_i]:+.2f}"
                c_col = r1_fg if cp_x[k_i] < break_era else r2_fg
                y_off = 9 if cp_y[k_i] >= float(np.nanmedian(cp_y)) else -14
                ax.annotate(val_txt, xy=(cp_x[k_i], cp_y[k_i]), xytext=(0, y_off), textcoords="offset points", ha="center", fontsize=8.3, fontweight="bold", color=c_col)
        b_title = bottom_title or ("Model as % of v6 Benchmark Ceiling by period" if use_rel else "Cumulative per-era CORR across checkpoints")
        ax.set_title(b_title, loc="left", fontsize=10.2, fontweight="bold", color="#1e293b", pad=6)
        ax.set_ylabel("% of Bench" if use_rel else "Cum. CORR", fontsize=9.0, color="#334155")
    ax.set_xlabel(f"Validation Era (vertical line = Era {int(break_era)} structural break)", fontsize=9.2, color="#334155")
    ax.grid(axis="y", color="#cbd5e1", linewidth=0.65, alpha=0.7)


def plot_regime_structural_break(
    break_result: Mapping[str, Any],
    *,
    title: str = "Model Relative Performance Across Regimes",
    subtitle: Optional[str] = None,
    regime1_label: str = "Regime 1 · Early Eras",
    regime2_label: str = "Regime 2 · Recent Eras",
    bottom_title: Optional[str] = None,
    save_path: Optional[Union[str, Path]] = None,
) -> None:
    """Controller rendering the dual-regime structural break chart with synced checkpoints and HAC break-test footer."""
    gap_s = break_result.get("gap_series")
    if not isinstance(gap_s, pd.Series) or len(gap_s) < 8 or break_result.get("break_era") is None:
        return
    era_arr = gap_s.index.to_numpy(dtype=np.float64)
    gap_vals = gap_s.to_numpy(dtype=np.float64)
    roll_s = break_result.get("rolling_gap_series", pd.Series(dtype=np.float64))
    roll_vals = roll_s.to_numpy(dtype=np.float64) if isinstance(roll_s, pd.Series) and len(roll_s) == len(gap_s) else np.full(len(gap_s), np.nan)

    fig = plt.figure(figsize=(14.5, 8.2), facecolor="white")
    gs = fig.add_gridspec(2, 1, height_ratios=[2.35, 1.0], hspace=0.34)
    ax_top = fig.add_subplot(gs[0])
    ax_bot = fig.add_subplot(gs[1], sharex=ax_top)

    x_min, x_max, x_pad = _draw_structural_break_top_panel(
        ax_top, break_result, era_arr=era_arr, gap_vals=gap_vals, roll_vals=roll_vals,
        regime1_label=regime1_label, regime2_label=regime2_label,
    )
    _draw_structural_break_checkpoint_panel(ax_bot, break_result, x_min=x_min, x_max=x_max, x_pad=x_pad, bottom_title=bottom_title)

    has_bench = bool(break_result.get("has_benchmark", False))
    sub_text = subtitle or ("Per-era model CORR minus benchmark CORR across detected regimes" if has_bench else "Per-era validation CORR across detected regimes")
    fig.suptitle(title, x=0.06, ha="left", fontsize=14.5, fontweight="bold", color="#0f172a", y=0.985)
    fig.text(0.06, 0.945, sub_text, ha="left", fontsize=9.8, color="#475569")

    delta = float(break_result["delta_mean"])
    delta_color = "#1e5b68" if delta >= 0.0 else "#b91c1c"
    footer_left = f"Era {int(break_result['break_era'])} break test ({break_result.get('break_mode', 'auto')})   |   Full sample (N={int(break_result['n_eras'])} eras)"
    footer_right = f"Δ = {delta:+.4f}   |   HAC 95% CI: {float(break_result['ci_low']):+.4f} to {float(break_result['ci_high']):+.4f}   |   p = {float(break_result['p_value']):.3f}"
    fig.text(0.06, 0.015, footer_left, ha="left", fontsize=9.4, fontweight="bold", color="#1e293b")
    fig.text(0.94, 0.015, footer_right, ha="right", fontsize=9.8, fontweight="bold", color=delta_color)
    fig.subplots_adjust(left=0.07, right=0.96, top=0.86, bottom=0.10)
    finalize_and_save_figure(fig, save_path, dpi=150, tight=False)


def plot_hyperparam_correlation_bars(
    numeric_df: pd.DataFrame,
    *,
    model_name: Optional[str] = None,
    top_n: int = 10,
    min_abs_rho: float = 0.20,
    title: Optional[str] = None,
    save_path: Optional[Union[str, Path]] = None,
) -> None:
    """Plot Storytelling-with-Data diverging Spearman rho bars for numeric searched hyperparameters."""
    if numeric_df is None or numeric_df.empty:
        return
    df = numeric_df.copy()
    if model_name is not None and "model" in df.columns:
        df = df.loc[df["model"].astype(str) == str(model_name)].copy()
    df = df.loc[df["score_spearman_rho"].notna()].copy()
    if df.empty:
        return
    df["abs_rho"] = df["score_spearman_rho"].abs()
    filtered = df.loc[df["abs_rho"] >= float(min_abs_rho)].copy()
    if filtered.empty:
        filtered = df.copy()
    filtered = filtered.sort_values("abs_rho", ascending=False).head(int(top_n))
    filtered = filtered.sort_values("score_spearman_rho", ascending=True).reset_index(drop=True)

    n_cand = int(filtered["n_candidates"].max()) if "n_candidates" in filtered.columns else 0
    labels = filtered["display_name"].astype(str).tolist()
    rhos = filtered["score_spearman_rho"].to_numpy(dtype=np.float64)
    colors = ["#2574a9" if r >= 0.0 else "#c0392b" for r in rhos]

    fig_h = max(3.0, 0.48 * len(labels) + 1.35)
    fig, ax = plt.subplots(figsize=(10.5, fig_h), facecolor="white")
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, rhos, height=0.62, color=colors, edgecolor="none", zorder=3)
    ax.axvline(0.0, color="#1e293b", linewidth=1.1, zorder=4)
    for y_i, rho_val in zip(y_pos, rhos):
        x_off = 0.025 if rho_val >= 0.0 else -0.025
        ha = "left" if rho_val >= 0.0 else "right"
        ax.text(rho_val + x_off, y_i, f"{rho_val:+.2f}", va="center", ha=ha, fontsize=9.0, color="#334155")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.4, color="#1e293b")
    ax.set_xlim(-1.08, 1.08)
    ax.set_xlabel("Rank correlation with CV score across candidates: right helped as it rose, left hurt as it rose", fontsize=9.2, color="#334155")
    caveat = f", {n_cand} candidates (anecdotes only)" if 0 < n_cand < 10 else (f" ({n_cand} candidates)" if n_cand >= 10 else "")
    default_title = f"{model_name or 'Search'}: hyperparameter rank correlation with CV score{caveat}"
    ax.set_title(title or default_title, loc="left", fontsize=11.5, fontweight="bold", color="#1e293b", pad=10)
    _apply_clean_story_axes(ax, grid_axis="x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    finalize_and_save_figure(fig, save_path, dpi=150)


def plot_categorical_knob_dumbbell(
    categorical_df: pd.DataFrame,
    *,
    model_name: Optional[str] = None,
    top_n: int = 12,
    use_percentile: bool = False,
    title: Optional[str] = None,
    save_path: Optional[Union[str, Path]] = None,
) -> None:
    """Plot a Storytelling-with-Data red-to-blue dumbbell chart of worst vs best levels for categorical/extractor knobs."""
    if categorical_df is None or categorical_df.empty:
        return
    df = categorical_df.copy()
    if model_name is not None and "model" in df.columns:
        df = df.loc[df["model"].astype(str) == str(model_name)].copy()
    lo_col = "worst_pct" if use_percentile else "worst_mean_score"
    hi_col = "best_pct" if use_percentile else "best_mean_score"
    df = df.loc[df[lo_col].notna() & df[hi_col].notna()].copy()
    if df.empty:
        return
    df["plot_spread"] = (df[hi_col] - df[lo_col]).abs()
    df = df.sort_values("plot_spread", ascending=False).head(int(top_n))
    df = df.sort_values("plot_spread", ascending=True).reset_index(drop=True)

    labels = df["display_name"].astype(str).tolist()
    lo_vals = df[lo_col].to_numpy(dtype=np.float64)
    hi_vals = df[hi_col].to_numpy(dtype=np.float64)
    worst_lbls = df["worst_value"].astype(str).tolist()
    best_lbls = df["best_value"].astype(str).tolist()
    y_pos = np.arange(len(labels))

    fig_h = max(3.6, 0.44 * len(labels) + 1.5)
    fig, ax = plt.subplots(figsize=(11.2, fig_h), facecolor="white")
    for y_i in range(len(labels)):
        ax.hlines(y_i, lo_vals[y_i], hi_vals[y_i], color="#cbd5e1", linewidth=5.5, zorder=2)
    ax.scatter(lo_vals, y_pos, color="#c0392b", s=68, zorder=4, label="Worst level")
    ax.scatter(hi_vals, y_pos, color="#2574a9", s=68, zorder=4, label="Best level")

    med_ref = 0.50 if use_percentile else float(np.nanmedian(np.concatenate([lo_vals, hi_vals])))
    ax.axvline(med_ref, color="#475569", linestyle=":", linewidth=1.2, zorder=1)
    span = max(float(np.nanmax(hi_vals) - np.nanmin(lo_vals)), 1e-4)
    pad = span * 0.035
    for y_i in range(len(labels)):
        w_txt = worst_lbls[y_i][:22]
        b_txt = best_lbls[y_i][:22]
        ax.text(lo_vals[y_i] - pad, y_i, w_txt, va="center", ha="right", fontsize=8.4, color="#475569")
        ax.text(hi_vals[y_i] + pad, y_i, b_txt, va="center", ha="left", fontsize=8.4, color="#1e293b")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.2, color="#1e293b")
    ax.set_xlim(float(np.nanmin(lo_vals)) - span * 0.32, float(np.nanmax(hi_vals)) + span * 0.34)
    x_label = "Mean score percentile within family: right is better" if use_percentile else "Mean CV CORR by knob level (red = worst, blue = best): right is better"
    ax.set_xlabel(x_label, fontsize=9.2, color="#334155")
    default_title = f"{model_name or 'Extractor & Model Knobs'}: which categorical choices moved CV score"
    ax.set_title(title or default_title, loc="left", fontsize=11.5, fontweight="bold", color="#1e293b", pad=10)
    _apply_clean_story_axes(ax, grid_axis="x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    finalize_and_save_figure(fig, save_path, dpi=150)


def plot_candidate_quality_vs_time_and_spread(
    candidates_df: pd.DataFrame,
    *,
    title: Optional[str] = None,
    save_path: Optional[Union[str, Path]] = None,
) -> None:
    """Plot a 2-panel search diagnostics chart: CV score vs fit time scatter (left) and min-median-best spread (right)."""
    if candidates_df is None or candidates_df.empty or "score" not in candidates_df.columns:
        return
    df = candidates_df.loc[candidates_df["score"].notna()].copy()
    if df.empty:
        return

    models = df["model"].astype(str).unique().tolist()
    palette = ["#2563eb", "#ea580c", "#0d9488", "#7c3aed", "#ca8a04", "#dc2626", "#475569"]
    fig, (ax_sc, ax_sp) = plt.subplots(1, 2, figsize=(14.2, max(4.2, 0.72 * len(models) + 2.4)), facecolor="white", gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Left panel: Score vs Fit Time scatter
    has_time = "fit_time_s" in df.columns and df["fit_time_s"].notna().any()
    for idx, m_name in enumerate(models):
        sub = df.loc[df["model"].astype(str) == m_name]
        col = palette[idx % len(palette)]
        if has_time:
            sub_t = sub.loc[sub["fit_time_s"].notna()]
            if not sub_t.empty:
                ax_sc.scatter(sub_t["fit_time_s"].to_numpy(dtype=np.float64), sub_t["score"].to_numpy(dtype=np.float64), s=52, color=col, alpha=0.88, edgecolor="white", linewidth=0.5, label=m_name, zorder=3)
        else:
            ax_sc.scatter(np.arange(len(sub)), sub["score"].to_numpy(dtype=np.float64), s=52, color=col, alpha=0.88, label=m_name, zorder=3)
    ax_sc.axhline(0.0, color="#1e293b", linewidth=1.0, zorder=2)
    ax_sc.set_xlabel("Candidate fit time, seconds" if has_time else "Candidate index", fontsize=9.4, color="#334155")
    ax_sc.set_ylabel("CV Score (CORR)", fontsize=9.4, color="#334155")
    ax_sc.set_title("Quality vs Fit Time (each dot = 1 search candidate)", loc="left", fontsize=10.8, fontweight="bold", color="#1e293b", pad=8)
    _apply_clean_story_axes(ax_sc, grid_axis="both")
    if len(models) > 1:
        ax_sc.legend(loc="best", frameon=False, fontsize=8.6)

    # Right panel: Search spread (min -> best bar + median dot)
    y_pos = np.arange(len(models))
    y_labels: List[str] = []
    all_mins: List[float] = []
    all_maxs: List[float] = []
    for idx, m_name in enumerate(models):
        scores_m = df.loc[df["model"].astype(str) == m_name, "score"].to_numpy(dtype=np.float64)
        lo_m, med_m, hi_m = float(np.min(scores_m)), float(np.median(scores_m)), float(np.max(scores_m))
        all_mins.append(lo_m)
        all_maxs.append(hi_m)
        ax_sp.hlines(idx, lo_m, hi_m, color="#cbd5e1", linewidth=6.5, zorder=2)
        ax_sp.scatter([med_m], [idx], color="#2574a9", s=76, zorder=4)
        y_labels.append(f"{m_name}\n{len(scores_m)} candidates")
    span = max(float(max(all_maxs) - min(all_mins)), 0.005)
    for idx, (lo_m, hi_m) in enumerate(zip(all_mins, all_maxs)):
        ax_sp.text(lo_m - span * 0.04, idx, f"{lo_m:.4f}", va="center", ha="right", fontsize=8.5, color="#475569")
        ax_sp.text(hi_m + span * 0.04, idx, f"best {hi_m:.4f}", va="center", ha="left", fontsize=8.6, fontweight="bold", color="#1e293b")
    ax_sp.axvline(0.0, color="#1e293b", linewidth=1.0, zorder=1)
    ax_sp.set_yticks(y_pos)
    ax_sp.set_yticklabels(y_labels, fontsize=9.0, color="#1e293b")
    ax_sp.set_xlim(min(min(all_mins), 0.0) - span * 0.28, max(max(all_maxs), 0.0) + span * 0.36)
    ax_sp.set_xlabel("Cross-validation score across candidates (dot = median)", fontsize=9.2, color="#334155")
    ax_sp.set_title("Search Spread by Model", loc="left", fontsize=10.8, fontweight="bold", color="#1e293b", pad=8)
    _apply_clean_story_axes(ax_sp, grid_axis="x")
    ax_sp.spines["left"].set_visible(False)
    ax_sp.tick_params(axis="y", length=0)

    if title:
        fig.suptitle(title, x=0.04, ha="left", fontsize=12.5, fontweight="bold", color="#0f172a", y=0.995)
    finalize_and_save_figure(fig, save_path, dpi=150)


def _resolve_ladder_bar_color(label: str) -> str:
    """Return the semantic accent color for a variant label on the reference ladder."""
    low = str(label).lower()
    if "anti-oracle" in low:
        return "#b91c1c"
    if "oracle" in low:
        return "#d97706"
    if "slow-bleed" in low or "bleed" in low:
        return "#ea580c"
    if "benchmark" in low or "sota" in low:
        return "#0d9488"
    if "random" in low or "shuffle" in low:
        return "#64748b"
    if "ridge" in low:
        return "#7c3aed"
    return "#1d4ed8"


def plot_reference_ladder_bars(
    comparison_df: pd.DataFrame,
    *,
    value_col: str = "validation_corr",
    variant_col: str = "variant",
    title: str = "Reference Ladder: Every Readout Between Noise Floor and Benchmark Ceiling",
    off_scale_threshold: float = 0.25,
    save_path: Optional[Union[str, Path]] = None,
) -> None:
    """Plot a Storytelling-with-Data horizontal reference ladder with off-scale arrows for Oracle / Anti-Oracle."""
    if comparison_df is None or comparison_df.empty:
        return
    col = value_col if value_col in comparison_df.columns else ("val_numerai_corr" if "val_numerai_corr" in comparison_df.columns else None)
    if col is None or variant_col not in comparison_df.columns:
        return
    df = comparison_df[[variant_col, col]].copy()
    df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=[col]).sort_values(col, ascending=True).reset_index(drop=True)
    if df.empty:
        return

    vals = df[col].to_numpy(dtype=np.float64)
    labels = df[variant_col].astype(str).tolist()
    in_scale = vals[np.abs(vals) < float(off_scale_threshold)]
    hi_lim = max(float(np.max(in_scale)) * 1.38 if len(in_scale) > 0 else 0.05, 0.03)
    lo_lim = min(float(np.min(in_scale)) * 1.45 if len(in_scale) > 0 else -0.02, -0.015)

    fig, ax = plt.subplots(figsize=(11.5, max(4.0, 0.48 * len(labels) + 1.4)), facecolor="white")
    y_pos = np.arange(len(labels))
    for y_i, (lbl, val) in enumerate(zip(labels, vals)):
        bar_color = _resolve_ladder_bar_color(lbl)
        if abs(val) >= float(off_scale_threshold):
            arrow_end = hi_lim * 0.88 if val > 0.0 else lo_lim * 0.88
            ax.annotate("", xy=(arrow_end, y_i), xytext=(0.0, y_i), arrowprops={"arrowstyle": "-|>", "color": bar_color, "lw": 2.2})
            ax.text(arrow_end + (hi_lim * 0.02 if val > 0.0 else lo_lim * 0.02), y_i, f"{val:+.4f} off scale", va="center", ha="left" if val > 0.0 else "right", fontsize=8.8, fontweight="bold", color=bar_color)
        else:
            ax.barh(y_i, val, height=0.58, color=bar_color, zorder=3)
            x_off = (hi_lim - lo_lim) * 0.014 * (1.0 if val >= 0.0 else -1.0)
            ax.text(val + x_off, y_i, f"{val:+.4f}", va="center", ha="left" if val >= 0.0 else "right", fontsize=8.8, color="#1e293b")

    ax.axvline(0.0, color="#1e293b", linewidth=1.1, zorder=4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.1, color="#1e293b")
    ax.set_xlim(lo_lim * 1.18, hi_lim * 1.18)
    ax.set_xlabel("Mean Validation CORR", fontsize=9.4, color="#334155")
    ax.set_title(title, loc="left", fontsize=11.8, fontweight="bold", color="#1e293b", pad=10)
    _apply_clean_story_axes(ax, grid_axis="x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    finalize_and_save_figure(fig, save_path, dpi=150)


