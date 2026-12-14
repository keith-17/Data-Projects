"""report_utils.py — Cross-experiment comparison analytics & Storytelling-with-Data charts."""

from __future__ import annotations

import json
from operator import itemgetter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from visual_utils import _apply_clean_story_axes, finalize_and_save_figure


def load_experiment_run_artifacts(
    results_dirs: Sequence[Union[str, Path]],
) -> Dict[str, Any]:
    """Load `summary_*.json` and `cv_results*.csv` artifacts from completed experiment run directories."""
    summaries: List[Dict[str, Any]] = []
    cv_by_run: Dict[str, pd.DataFrame] = {}
    for raw_dir in results_dirs:
        run_dir = Path(raw_dir)
        if not run_dir.is_dir():
            continue
        run_label = run_dir.name
        for summary_path in sorted(run_dir.glob("summary_*.json")):
            try:
                payload = json.loads(summary_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(payload, dict):
                record = dict(payload)
                record.setdefault("run_label", run_label)
                record.setdefault("summary_file", summary_path.name)
                summaries.append(record)
        cv_frames: List[pd.DataFrame] = []
        for cv_path in sorted(run_dir.glob("*cv_results*.csv")):
            try:
                frame = pd.read_csv(cv_path)
            except (OSError, pd.errors.EmptyDataError):
                continue
            if not frame.empty:
                frame["source_file"] = cv_path.name
                cv_frames.append(frame)
        if cv_frames:
            cv_by_run[run_label] = pd.concat(cv_frames, ignore_index=True)
    return {
        "summaries_df": pd.DataFrame(summaries),
        "cv_by_run": cv_by_run,
    }


def plot_cross_family_walk_forward_bars(
    family_scores_df: pd.DataFrame,
    *,
    benchmark_ceiling: Optional[float] = None,
    noise_floor: Optional[float] = None,
    highlight_control: str = "Ridge",
    title: str = "Walk-forward is the readout that counts across model families",
    ylabel: str = "Mean Validation CORR",
    save_path: Optional[Union[str, Path]] = None,
) -> None:
    """Plot Default / Tuned / Tuned Walk-Forward grouped bars across model families with benchmark ceiling."""
    if family_scores_df is None or family_scores_df.empty or "family" not in family_scores_df.columns:
        return
    df = family_scores_df.copy().reset_index(drop=True)
    families = df["family"].astype(str).tolist()
    stages = [c for c in ("default", "tuned", "tuned_walk_forward") if c in df.columns]
    if not stages:
        return

    stage_labels = {"default": "Default", "tuned": "Tuned", "tuned_walk_forward": "Tuned Walk-Forward"}
    stage_colors = {"default": "#bdbdbd", "tuned": "#7fb3d5", "tuned_walk_forward": "#2574a9"}
    x_pos = np.arange(len(families), dtype=np.float64)
    width = 0.25 if len(stages) == 3 else 0.34

    fig, ax = plt.subplots(figsize=(max(10.5, 1.25 * len(families)), 5.4), facecolor="white")
    for s_idx, col in enumerate(stages):
        offset = (s_idx - (len(stages) - 1) / 2.0) * width
        vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
        bar_colors: List[str] = []
        for f_name in families:
            if col == "tuned_walk_forward" and highlight_control and highlight_control.lower() in f_name.lower():
                bar_colors.append("#e67e22")
            elif col == "tuned_walk_forward" and "random" in f_name.lower():
                bar_colors.append("#64748b")
            else:
                bar_colors.append(stage_colors[col])
        bars = ax.bar(x_pos + offset, np.nan_to_num(vals, nan=0.0), width=width, color=bar_colors, label=stage_labels[col], zorder=3)
        for bar, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(bar.get_x() + bar.get_width() / 2.0, max(v, 0.0) + 0.0006, f"{v:.3f}", ha="center", va="bottom", fontsize=8.0, color="#1e293b")

    if benchmark_ceiling is not None and np.isfinite(benchmark_ceiling):
        ax.axhline(float(benchmark_ceiling), color="#b91c1c", linestyle="--", linewidth=1.35, zorder=2)
        ax.text(0.05, float(benchmark_ceiling) + 0.001, f"v6 Benchmark ceiling {float(benchmark_ceiling):.4f}", fontsize=9.0, color="#b91c1c", fontweight="bold")
    if noise_floor is not None and np.isfinite(noise_floor):
        ax.axhline(float(noise_floor), color="#475569", linestyle=":", linewidth=1.1, zorder=2)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(families, fontsize=9.2, color="#1e293b")
    ax.set_ylabel(ylabel, fontsize=9.6, color="#334155")
    ax.set_title(title, loc="left", fontsize=11.8, fontweight="bold", color="#1e293b", pad=12)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.10), ncol=len(stages), frameon=False, fontsize=9.0)
    _apply_clean_story_axes(ax, grid_axis="y")
    ax.spines["left"].set_visible(False)
    finalize_and_save_figure(fig, save_path, dpi=150)


def plot_cross_family_knob_interaction(
    candidates_by_family: Mapping[str, pd.DataFrame],
    *,
    param_col: str,
    score_col: str = "mean_test_score",
    title: Optional[str] = None,
    save_path: Optional[Union[str, Path]] = None,
) -> None:
    """Compare how the same hyperparameter affects mean CV score across different model families."""
    bar_labels: List[str] = []
    bar_vals: List[float] = []
    bar_colors: List[str] = []
    for fam_name, cv_df in candidates_by_family.items():
        if cv_df is None or cv_df.empty or param_col not in cv_df.columns or score_col not in cv_df.columns:
            continue
        scores = pd.to_numeric(cv_df[score_col], errors="coerce")
        raw_vals = cv_df[param_col].tolist()
        clean_levels = ["None" if (v is None or (isinstance(v, float) and np.isnan(v))) else str(v) for v in raw_vals]
        level_means: List[Tuple[str, float]] = []
        for lvl in sorted(set(clean_levels)):
            mask = np.asarray([c == lvl for c in clean_levels], dtype=bool)
            sc = scores.to_numpy(dtype=np.float64)[mask]
            sc = sc[np.isfinite(sc)]
            if len(sc) > 0:
                level_means.append((lvl, float(np.mean(sc))))
        if not level_means:
            continue
        best_val = max(val for _, val in level_means)
        worst_val = min(val for _, val in level_means)
        for lvl, m_val in level_means:
            bar_labels.append(f"{fam_name}\n{lvl}")
            bar_vals.append(m_val)
            if abs(m_val - best_val) < 1e-12:
                bar_colors.append("#2574a9")
            elif abs(m_val - worst_val) < 1e-12 and len(level_means) > 1:
                bar_colors.append("#c0392b")
            else:
                bar_colors.append("#94a3b8")

    if not bar_labels:
        return
    fig, ax = plt.subplots(figsize=(max(8.5, 1.5 * len(bar_labels)), 4.6), facecolor="white")
    x_pos = np.arange(len(bar_labels))
    bars = ax.bar(x_pos, bar_vals, width=0.56, color=bar_colors, zorder=3)
    for bar, val in zip(bars, bar_vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0, max(val, 0.0) + 0.0004, f"{val:.4f}", ha="center", va="bottom", fontsize=8.8, color="#1e293b")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(bar_labels, fontsize=9.0, color="#1e293b")
    ax.set_ylabel("Mean CV CORR of candidates", fontsize=9.4, color="#334155")
    ax.set_title(title or f"Cross-family effect of `{param_col}` on CV score", loc="left", fontsize=11.5, fontweight="bold", color="#1e293b", pad=10)
    _apply_clean_story_axes(ax, grid_axis="y")
    ax.spines["left"].set_visible(False)
    finalize_and_save_figure(fig, save_path, dpi=150)


def plot_pooled_extractor_percentile_dumbbell(
    candidates_by_family: Mapping[str, pd.DataFrame],
    *,
    score_col: str = "mean_test_score",
    top_n: int = 13,
    title: str = "Extractor as a whole: within-family score percentile pooled across families",
    save_path: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Pool extractor knobs across families using within-family score percentiles and plot a red-to-blue dumbbell."""
    pooled_frames: List[pd.DataFrame] = []
    for fam_name, cv_df in candidates_by_family.items():
        if cv_df is None or cv_df.empty or score_col not in cv_df.columns:
            continue
        sub = cv_df.copy()
        scores = pd.to_numeric(sub[score_col], errors="coerce")
        sub = sub.loc[scores.notna()].copy()
        if sub.empty:
            continue
        sub["_within_pct"] = pd.to_numeric(sub[score_col], errors="coerce").rank(pct=True)
        sub["_family"] = str(fam_name)
        pooled_frames.append(sub)
    if not pooled_frames:
        return pd.DataFrame()
    pooled = pd.concat(pooled_frames, ignore_index=True)
    ext_cols = [c for c in pooled.columns if "extractor__" in str(c)]
    rows: List[Dict[str, Any]] = []
    for col in ext_cols:
        pcts = pooled["_within_pct"].to_numpy(dtype=np.float64)
        raw_vals = pooled[col].tolist()
        labels = ["None" if (v is None or (isinstance(v, float) and np.isnan(v))) else str(v) for v in raw_vals]
        uniq = sorted(set(labels))
        if len(uniq) < 2 or len(uniq) > 10:
            continue
        stats_list: List[Tuple[str, float]] = []
        for lvl in uniq:
            mask = np.asarray([x == lvl for x in labels], dtype=bool)
            if int(np.sum(mask)) > 0:
                stats_list.append((lvl, float(np.mean(pcts[mask]))))
        stats_list.sort(key=itemgetter(1))
        w_lbl, w_pct = stats_list[0]
        b_lbl, b_pct = stats_list[-1]
        short_name = str(col).split("extractor__", 1)[-1]
        rows.append({
            "display_name": short_name,
            "worst_value": w_lbl,
            "worst_pct": round(w_pct, 4),
            "best_value": b_lbl,
            "best_pct": round(b_pct, 4),
            "spread": round(b_pct - w_pct, 4),
        })
    res_df = pd.DataFrame(rows)
    if res_df.empty:
        return res_df
    res_df = res_df.sort_values("spread", ascending=False).head(int(top_n)).sort_values("spread", ascending=True).reset_index(drop=True)

    y_pos = np.arange(len(res_df))
    fig, ax = plt.subplots(figsize=(11.4, max(4.0, 0.44 * len(res_df) + 1.5)), facecolor="white")
    lo_vals = res_df["worst_pct"].to_numpy(dtype=np.float64)
    hi_vals = res_df["best_pct"].to_numpy(dtype=np.float64)
    for y_i in range(len(res_df)):
        ax.hlines(y_i, lo_vals[y_i], hi_vals[y_i], color="#cbd5e1", linewidth=5.5, zorder=2)
    ax.scatter(lo_vals, y_pos, color="#c0392b", s=68, zorder=4)
    ax.scatter(hi_vals, y_pos, color="#2574a9", s=68, zorder=4)
    ax.axvline(0.50, color="#475569", linestyle=":", linewidth=1.2, zorder=1)
    for y_i in range(len(res_df)):
        ax.text(lo_vals[y_i] - 0.02, y_i, str(res_df.loc[y_i, "worst_value"])[:22], va="center", ha="right", fontsize=8.4, color="#475569")
        ax.text(hi_vals[y_i] + 0.02, y_i, str(res_df.loc[y_i, "best_value"])[:22], va="center", ha="left", fontsize=8.4, color="#1e293b")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(res_df["display_name"].astype(str).tolist(), fontsize=9.2, color="#1e293b")
    ax.set_xlim(0.15, 1.12)
    ax.set_xlabel(f"Mean score percentile within family, pooled across {len(pooled)} candidates: right is better", fontsize=9.2, color="#334155")
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color="#1e293b", pad=10)
    _apply_clean_story_axes(ax, grid_axis="x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    finalize_and_save_figure(fig, save_path, dpi=150)
    return res_df


def plot_baseline_control_zoo(
    baseline_df: pd.DataFrame,
    *,
    name_col: str = "baseline",
    value_col: str = "walk_forward_corr",
    benchmark_ceiling: Optional[float] = None,
    title: str = "The control zoo: Ridge sets the bar among baseline controls",
    save_path: Optional[Union[str, Path]] = None,
) -> None:
    """Plot a vertical bar chart of baseline walk-forward controls with Ridge highlighted in orange."""
    if baseline_df is None or baseline_df.empty or name_col not in baseline_df.columns or value_col not in baseline_df.columns:
        return
    df = baseline_df[[name_col, value_col]].copy()
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df = df.dropna(subset=[value_col]).sort_values(value_col, ascending=False).reset_index(drop=True)
    if df.empty:
        return
    names = df[name_col].astype(str).tolist()
    vals = df[value_col].to_numpy(dtype=np.float64)
    colors: List[str] = []
    for n_str in names:
        low = n_str.lower()
        if "ridge" in low:
            colors.append("#e67e22")
        elif "random" in low or "global" in low:
            colors.append("#cbd5e1")
        else:
            colors.append("#2574a9")

    fig, ax = plt.subplots(figsize=(max(9.0, 1.35 * len(names)), 4.8), facecolor="white")
    x_pos = np.arange(len(names))
    bars = ax.bar(x_pos, vals, width=0.58, color=colors, zorder=3)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0, max(val, 0.0) + 0.0005, f"{val:.4f}", ha="center", va="bottom", fontsize=8.8, color="#1e293b")
    if benchmark_ceiling is not None and np.isfinite(benchmark_ceiling):
        ax.axhline(float(benchmark_ceiling), color="#b91c1c", linestyle="--", linewidth=1.3, zorder=2)
        ax.text(len(names) - 0.5, float(benchmark_ceiling) + 0.0008, f"Benchmark ceiling {float(benchmark_ceiling):.4f}", ha="right", fontsize=8.8, color="#b91c1c", fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(names, fontsize=9.0, color="#1e293b")
    ax.set_ylabel("Tuned Walk-Forward CORR", fontsize=9.4, color="#334155")
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color="#1e293b", pad=10)
    _apply_clean_story_axes(ax, grid_axis="y")
    ax.spines["left"].set_visible(False)
    finalize_and_save_figure(fig, save_path, dpi=150)


def plot_cross_family_fit_times(
    fit_time_df: pd.DataFrame,
    *,
    family_col: str = "family",
    median_col: str = "median_fit_s",
    max_col: str = "max_fit_s",
    title: str = "Iteration cost: median vs slowest candidate fit time (log scale)",
    save_path: Optional[Union[str, Path]] = None,
) -> None:
    """Plot log-scale horizontal bars comparing median and slowest candidate fit times across families."""
    if fit_time_df is None or fit_time_df.empty or family_col not in fit_time_df.columns or median_col not in fit_time_df.columns:
        return
    df = fit_time_df.copy()
    df[median_col] = pd.to_numeric(df[median_col], errors="coerce")
    df = df.loc[df[median_col].notna() & (df[median_col] > 0.0)].sort_values(median_col, ascending=True).reset_index(drop=True)
    if df.empty:
        return
    y_pos = np.arange(len(df))
    meds = df[median_col].to_numpy(dtype=np.float64)
    has_max = max_col in df.columns
    maxs = pd.to_numeric(df[max_col], errors="coerce").to_numpy(dtype=np.float64) if has_max else meds

    fig, ax = plt.subplots(figsize=(10.5, max(3.6, 0.72 * len(df) + 1.4)), facecolor="white")
    if has_max:
        ax.barh(y_pos, np.maximum(maxs, meds), height=0.52, color="#d9d9d9", label="Slowest candidate", zorder=2)
    ax.barh(y_pos, meds, height=0.52, color="#6c8fa3", label="Median candidate fit", zorder=3)
    for y_i, med_v in enumerate(meds):
        lbl = f"{med_v:.1f}s" if med_v < 10.0 else f"{med_v:.0f}s"
        ax.text(med_v * 1.15, y_i, lbl, va="center", ha="left", fontsize=9.0, color="#1e293b")
    ax.set_xscale("log")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df[family_col].astype(str).tolist(), fontsize=9.4, color="#1e293b")
    ax.set_xlabel("Candidate fit time, seconds (log scale)", fontsize=9.4, color="#334155")
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color="#1e293b", pad=10)
    ax.legend(loc="lower right", frameon=False, fontsize=9.0)
    _apply_clean_story_axes(ax, grid_axis="x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    finalize_and_save_figure(fig, save_path, dpi=150)
