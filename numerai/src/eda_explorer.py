"""eda_explorer.py — Two-tier interactive ipywidgets + Plotly explorer (Tier 1 Micro-Slice & Tier 2 Macro Big-Data) for Numerai v6.0 Unity."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from IPython.display import clear_output, display
import ipywidgets as widgets

try:
    from eda_data_utils import (
        ComputeProfile,
        NumeraiMacroRunner,
        NumeraiParquetStore,
        compute_feature_group_collinearity_and_drift,
        compute_feature_signal_diagnostics,
        compute_multi_target_and_benchmark_diagnostics,
        compute_slice_hygiene_summary,
        compute_ticker_trajectory_and_extraction,
        detect_compute_profile,
        prepare_clustering_matrix,
    )
    from eda_plots import (
        AnalysisBase,
        build_default_unsupervised_analyses,
        build_feature_signal_figure,
        build_group_collinearity_drift_figure,
        build_hygiene_overview_figure,
        build_macro_feature_stability_figure,
        build_macro_regimes_and_drift_figure,
        build_macro_universe_figure,
        build_multi_target_figure,
        build_ticker_extraction_figure,
        export_macro_html_report,
    )
except ImportError:
    from .eda_data_utils import (
        ComputeProfile,
        NumeraiMacroRunner,
        NumeraiParquetStore,
        compute_feature_group_collinearity_and_drift,
        compute_feature_signal_diagnostics,
        compute_multi_target_and_benchmark_diagnostics,
        compute_slice_hygiene_summary,
        compute_ticker_trajectory_and_extraction,
        detect_compute_profile,
        prepare_clustering_matrix,
    )
    from .eda_plots import (
        AnalysisBase,
        build_default_unsupervised_analyses,
        build_feature_signal_figure,
        build_group_collinearity_drift_figure,
        build_hygiene_overview_figure,
        build_macro_feature_stability_figure,
        build_macro_regimes_and_drift_figure,
        build_macro_universe_figure,
        build_multi_target_figure,
        build_ticker_extraction_figure,
        export_macro_html_report,
    )


TAB_TITLES_TIER1: Tuple[str, ...] = (
    "1. Overview & Hygiene",
    "2. Feature-Target Signal",
    "3. Multi-Target & Bench",
    "4. Ticker & Extraction",
    "5. Groups, ONC & Drift",
    "6. Unsupervised Suite",
)

TAB_TITLES_TIER2: Tuple[str, ...] = (
    "1. Universe & Turnover",
    "2. Feature Stability & Decay",
    "3. Regimes, Drift & 24-Targets",
    "4. Feature Leaderboard Table",
)


def _build_card_panel(title: str, children: Sequence[widgets.Widget], *, scroll: bool = False, width: str = "auto") -> widgets.VBox:
    """Wrap widgets into a clean bordered card panel (top-level helper, zero nested defs)."""
    layout_kwargs: Dict[str, Any] = {
        "border": "1px solid #cbd5e1",
        "padding": "10px",
        "margin": "4px",
        "width": width,
    }
    if scroll:
        layout_kwargs["max_height"] = "330px"
        layout_kwargs["overflow_y"] = "auto"
    header = widgets.HTML(f"<b style='font-size:13px;color:#0f172a'>{title}</b>")
    return widgets.VBox([header] + list(children), layout=widgets.Layout(**layout_kwargs))


def _budget_color_hex(est_mb: float, free_ram_gb: Optional[float]) -> str:
    """Choose green/amber/red status color for the live slice budget banner."""
    if free_ram_gb is not None and free_ram_gb > 0:
        pct_of_free = (est_mb / 1024.0) / free_ram_gb
        if pct_of_free >= 0.25 or est_mb >= 600.0:
            return "#dc2626"
        if pct_of_free >= 0.08 or est_mb >= 200.0:
            return "#d97706"
        return "#16a34a"
    if est_mb >= 500.0:
        return "#dc2626"
    if est_mb >= 150.0:
        return "#d97706"
    return "#16a34a"


def _format_budget_banner_html(
    budget: Mapping[str, Any],
    profile: ComputeProfile,
    era_to_date: Mapping[int, str],
    *,
    catalogue_features_count: int = 0,
    catalogue_tickers_count: int = 0,
) -> str:
    """Format the live color-coded HTML micro-slice counter banner."""
    est_mb = float(budget.get("est_mb", 0.0))
    free_gb = budget.get("free_ram_gb")
    color = _budget_color_hex(est_mb, free_gb)
    sel_eras = budget.get("selected_eras", [])
    if sel_eras:
        d_start = era_to_date.get(int(sel_eras[0]), str(sel_eras[0]))
        d_end = era_to_date.get(int(sel_eras[-1]), str(sel_eras[-1]))
        span_txt = f"Eras {sel_eras[0]}..{sel_eras[-1]} ({d_start} → {d_end})"
    else:
        span_txt = "No eras selected"
    free_txt = f"{free_gb:.1f} GB" if free_gb is not None else "n/a"
    gpu_badge = "GPU" if profile.has_gpu else f"{profile.cpu_count} CPU"
    return (
        f"<div style='border:2px solid #cbd5e1;border-radius:8px;padding:10px 14px;"
        f"background:#f8fafc;font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:12.5px;'>"
        f"<b>📊 ROWS:</b> <b style='color:{color};'>{budget.get('est_rows', 0):,}</b> / "
        f"{budget.get('total_rows', 0):,} ({budget.get('row_pct', 0.0):.2f}%) &nbsp;|&nbsp; "
        f"<b>📅 ERAS:</b> <b style='color:{color};'>{budget.get('n_selected_eras', 0)}</b> / "
        f"{budget.get('total_eras', 0)} &nbsp;|&nbsp; "
        f"<b>🧩 FEATS:</b> <b>{budget.get('n_features', 0)}</b> / {budget.get('total_features', 0)} &nbsp;|&nbsp; "
        f"<b>💾 EST SLICE:</b> <b style='color:{color};'>{est_mb:.1f} MB</b> "
        f"(Free RAM: {free_txt}) &nbsp;|&nbsp; "
        f"<b>⚙️ PROFILE:</b> {profile.mode.upper()} ({gpu_badge})<br>"
        f"<span style='color:#475569;font-size:11.5px;'>{span_txt} &nbsp;|&nbsp; "
        f"Catalogue: {catalogue_features_count} feature(s), {catalogue_tickers_count} ticker(s)</span>"
        f"</div>"
    )


def _format_progress_bar_html(status: Mapping[str, Any]) -> str:
    """Format a live HTML progress bar for the Tier 2 secondary macro runner."""
    state = str(status.get("state", "idle"))
    pct = float(np.clip(float(status.get("progress_pct", 0.0)), 0.0, 100.0))
    msg = str(status.get("message", ""))
    bar_color = {
        "idle": "#64748b",
        "running": "#2563eb",
        "completed": "#16a34a",
        "cancelled": "#d97706",
        "failed": "#dc2626",
    }.get(state, "#2563eb")
    return (
        f"<div style='border:1px solid #cbd5e1;border-radius:8px;padding:10px;background:#f8fafc;font-family:monospace;font-size:12.5px;'>"
        f"<div style='display:flex;justify-content:space-between;margin-bottom:6px;'>"
        f"<span><b>Tier 2 Macro Status:</b> <span style='color:{bar_color};font-weight:bold;'>{state.upper()}</span> — {msg}</span>"
        f"<span><b>{pct:.1f}%</b></span></div>"
        f"<div style='width:100%;height:12px;background:#e2e8f0;border-radius:6px;overflow:hidden;'>"
        f"<div style='width:{pct:.1f}%;height:100%;background:{bar_color};transition:width 0.25s;'></div>"
        f"</div></div>"
    )


# ---------------------------------------------------------------------------
# 1. Tier 1 Micro-Slice Interactive Explorer (Small, Snappy, Auto-Refreshing)
# ---------------------------------------------------------------------------

class NumeraiUnityExplorer:
    """Tier 1 interactive micro-slice explorer over Numerai v6.0 Unity with lazy Polars loading and refreshing Plotly tabs."""

    def __init__(
        self,
        store: NumeraiParquetStore,
        *,
        profile: Optional[ComputeProfile] = None,
        analyses: Optional[List[AnalysisBase]] = None,
        random_state: int = 42,
    ):
        self.store = store
        self.profile = profile if profile is not None else detect_compute_profile(mode="auto")
        self.analyses = analyses if analyses is not None else build_default_unsupervised_analyses()
        self.random_state = int(random_state)

        self.catalogue_features: List[str] = []
        self.catalogue_tickers: List[str] = []
        self.last_slice_df: pd.DataFrame = pd.DataFrame()
        self.last_exported_config: Dict[str, Any] = {}
        self._suppress_auto_refresh = False

        self._build_widgets()
        self._bind_events()
        self._update_budget_banner()

    def _default_era_window(self, split: str) -> Tuple[int, int]:
        """Choose a sensible small default window (most recent `micro_default_eras`) for the selected split."""
        eras = self.store.available_eras_for_split(split)
        if not eras:
            return (1, 1)
        lo_idx = max(0, len(eras) - int(self.profile.micro_default_eras))
        return (int(eras[lo_idx]), int(eras[-1]))

    def _build_widgets(self) -> None:
        """Instantiate all Tier 1 ipywidgets controls without running heavy computations."""
        default_split = "validation" if self.store.val_eras else "train"
        all_split_eras = self.store.available_eras_for_split(default_split)
        e_min = int(all_split_eras[0]) if all_split_eras else 1
        e_max = int(all_split_eras[-1]) if all_split_eras else 1
        init_window = self._default_era_window(default_split)

        self.split_dd = widgets.Dropdown(
            options=["validation", "train", "both"],
            value=default_split,
            description="Split:",
            layout=widgets.Layout(width="220px"),
        )
        self.era_range_slider = widgets.IntRangeSlider(
            value=init_window,
            min=e_min,
            max=max(e_min + 1, e_max),
            step=1,
            description="Era range:",
            continuous_update=False,
            layout=widgets.Layout(width="340px"),
        )
        self.era_stride_dd = widgets.Dropdown(
            options=[1, 2, 4, 8, 12],
            value=1,
            description="Era stride:",
            layout=widgets.Layout(width="220px"),
        )
        self.max_rows_slider = widgets.IntSlider(
            value=self.profile.micro_max_rows,
            min=2_000,
            max=max(self.profile.micro_max_rows * 2, 150_000),
            step=2_000,
            description="Max rows:",
            continuous_update=False,
            layout=widgets.Layout(width="340px"),
        )

        country_opts = ["(all)"] + list(self.store.countries[:50])
        self.country_select = widgets.SelectMultiple(
            options=country_opts,
            value=("(all)",),
            description="Countries:",
            rows=5,
            layout=widgets.Layout(width="220px"),
        )

        fset_opts = list(self.store.feature_sets.keys())
        default_fset = self.profile.micro_default_feature_set if self.profile.micro_default_feature_set in fset_opts else fset_opts[0]
        self.feature_set_dd = widgets.Dropdown(
            options=fset_opts,
            value=default_fset,
            description="Feature set:",
            layout=widgets.Layout(width="230px"),
        )
        grp_opts = ["(all)"] + list(self.store.feature_groups.keys())
        self.feature_group_select = widgets.SelectMultiple(
            options=grp_opts,
            value=("(all)",),
            description="Groups:",
            rows=5,
            layout=widgets.Layout(width="230px"),
        )
        self.max_features_slider = widgets.IntSlider(
            value=min(self.profile.micro_max_features, len(self.store.feature_sets.get(default_fset, []))),
            min=5,
            max=max(20, min(300, len(self.store.all_numeric_features))),
            step=5,
            description="Max feats:",
            continuous_update=False,
            layout=widgets.Layout(width="280px"),
        )

        self.target_dd = widgets.Dropdown(
            options=list(self.store.available_targets),
            value=self.store.primary_target,
            description="Target:",
            layout=widgets.Layout(width="270px"),
        )
        self.corr_method_dd = widgets.Dropdown(
            options=["pearson", "numerai"],
            value="pearson",
            description="Corr metric:",
            layout=widgets.Layout(width="230px"),
        )
        self.top_n_slider = widgets.IntSlider(
            value=12,
            min=5,
            max=30,
            step=1,
            description="Top-N feats:",
            continuous_update=False,
            layout=widgets.Layout(width="260px"),
        )
        self.rolling_win_slider = widgets.IntSlider(
            value=6,
            min=2,
            max=24,
            step=1,
            description="Roll eras:",
            continuous_update=False,
            layout=widgets.Layout(width="260px"),
        )

        # Ticker & Catalogue widgets
        ticker_opts = self.store.top_tickers[:200] if self.store.top_tickers else ["(none)"]
        self.ticker_dd = widgets.Dropdown(
            options=ticker_opts,
            value=ticker_opts[0],
            description="Ticker:",
            layout=widgets.Layout(width="250px"),
        )
        self.ticker_search = widgets.Text(
            value="",
            placeholder="Exact numerai_ticker (optional)",
            description="or ID:",
            layout=widgets.Layout(width="250px"),
        )
        self.add_ticker_btn = widgets.Button(description="+ Add Ticker", button_style="info", layout=widgets.Layout(width="125px"))
        self.add_top_feats_btn = widgets.Button(description="+ Add Top Feats", button_style="info", layout=widgets.Layout(width="135px"))
        self.clear_cat_btn = widgets.Button(description="Clear Catalogue", button_style="warning", layout=widgets.Layout(width="125px"))
        self.catalogue_html = widgets.HTML(value="<i>Catalogue empty — add tickers or top features as you explore.</i>")

        # Shared NumeraiExtractions Accordion widgets (production transformer params)
        self.ext_missing_dd = widgets.Dropdown(options=[2.0, "median", "era_median", "era_mean"], value=2.0, description="Impute:")
        self.ext_corr_dd = widgets.Dropdown(options=["pandas_mean", "pearson", "spearman", "none"], value="pandas_mean", description="Rank corr:")
        self.ext_top_k_int = widgets.BoundedIntText(value=20, min=4, max=200, description="Extractor top_k:")
        self.ext_group_stats_dd = widgets.Dropdown(
            options=[None, "mean", "std", "mean|std", "mean|std|skew"],
            value="mean|std",
            description="Group stats:",
        )
        self.ext_disp_dd = widgets.Dropdown(
            options=[None, "mean", "std", "mean|std", "mean|std|extreme_frac"],
            value="mean|std",
            description="Era disp:",
        )
        self.ext_fourier_dd = widgets.Dropdown(options=[None, 1, 2, 3], value=None, description="Fourier ord:")
        self.ext_roll_era_cb = widgets.Checkbox(value=True, description="include_rolling_era")
        self.ext_lag_diff_cb = widgets.Checkbox(value=False, description="include_lag_diff")
        self.ext_ticker_ts_dd = widgets.Dropdown(
            options=[None, "rolling_mean", "momentum_diff", "rolling_mean|momentum_diff", "raw_lags"],
            value="rolling_mean|momentum_diff",
            description="Ticker TS:",
        )
        self.ext_qscope_dd = widgets.Dropdown(options=["era", "train_fit", "global"], value="era", description="Quant scope:")

        # Unsupervised Suite controls
        self.cluster_unit_dd = widgets.Dropdown(
            options=["features", "eras", "rows"],
            value="features",
            description="Cluster unit:",
            layout=widgets.Layout(width="220px"),
        )
        self.cluster_color_dd = widgets.Dropdown(
            options=["cluster", "group", "mean_corr", "split", "era", "country", "target"],
            value="cluster",
            description="Color by:",
            layout=widgets.Layout(width="220px"),
        )
        self.cluster_max_samples = widgets.IntSlider(
            value=800,
            min=100,
            max=3_000,
            step=100,
            description="Max pts:",
            continuous_update=False,
            layout=widgets.Layout(width="260px"),
        )

        # Action bar & live outputs
        self.auto_refresh_cb = widgets.Checkbox(value=True, description="Auto-refresh plots on change", indent=False)
        self.refresh_btn = widgets.Button(description="▶ REFRESH ACTIVE TAB", button_style="success", layout=widgets.Layout(width="195px"))
        self.reset_btn = widgets.Button(description="🔄 RESET FILTERS", button_style="warning", layout=widgets.Layout(width="150px"))
        self.send_tier2_btn = widgets.Button(description="🚀 EXPORT CONFIG → TIER 2", button_style="primary", layout=widgets.Layout(width="215px"))
        self.budget_banner = widgets.HTML()
        self.action_status = widgets.HTML(value="")

        self.tab_outputs: List[widgets.Output] = [widgets.Output() for _ in TAB_TITLES_TIER1]
        self.tabs = widgets.Tab(children=self._build_tab_bodies())
        for idx_t, title in enumerate(TAB_TITLES_TIER1):
            self.tabs.set_title(idx_t, title)

    def _build_tab_bodies(self) -> List[widgets.VBox]:
        """Assemble the 6 interactive tab panels with their tab-specific controls and Output areas."""
        analysis_cards: List[widgets.Widget] = []
        for analysis_obj in self.analyses:
            items: List[widgets.Widget] = [analysis_obj.toggle]
            opts_box = analysis_obj.build_options_box()
            if opts_box is not None:
                items.append(opts_box)
            analysis_cards.append(
                widgets.VBox(
                    items,
                    layout=widgets.Layout(border="1px solid #e2e8f0", padding="6px", margin="3px"),
                )
            )

        return [
            widgets.VBox([self.tab_outputs[0]]),
            widgets.VBox([widgets.HBox([self.corr_method_dd, self.top_n_slider, self.rolling_win_slider]), self.tab_outputs[1]]),
            widgets.VBox([self.tab_outputs[2]]),
            widgets.VBox([widgets.HBox([self.ticker_dd, self.ticker_search, self.add_ticker_btn]), self.tab_outputs[3]]),
            widgets.VBox([self.tab_outputs[4]]),
            widgets.VBox([
                widgets.HBox([self.cluster_unit_dd, self.cluster_color_dd, self.cluster_max_samples]),
                widgets.HBox(analysis_cards, layout=widgets.Layout(flex_flow="row wrap")),
                self.tab_outputs[5],
            ]),
        ]

    def _bind_events(self) -> None:
        """Wire widget observers and button callbacks."""
        self.split_dd.observe(self._on_split_change, names="value")
        self.feature_set_dd.observe(self._on_feature_set_change, names="value")

        slice_widgets = (
            self.era_range_slider,
            self.era_stride_dd,
            self.max_rows_slider,
            self.country_select,
            self.feature_group_select,
            self.max_features_slider,
            self.target_dd,
        )
        for w_obj in slice_widgets:
            w_obj.observe(self._on_slice_control_change, names="value")

        tab_specific_widgets = (
            self.corr_method_dd,
            self.top_n_slider,
            self.rolling_win_slider,
            self.ticker_dd,
            self.cluster_unit_dd,
            self.cluster_color_dd,
            self.cluster_max_samples,
            self.ext_missing_dd,
            self.ext_corr_dd,
            self.ext_top_k_int,
            self.ext_group_stats_dd,
            self.ext_disp_dd,
            self.ext_fourier_dd,
            self.ext_roll_era_cb,
            self.ext_lag_diff_cb,
            self.ext_ticker_ts_dd,
            self.ext_qscope_dd,
        )
        for w_obj in tab_specific_widgets:
            w_obj.observe(self._on_tab_option_change, names="value")

        self.tabs.observe(self._on_tab_selected, names="selected_index")
        self.refresh_btn.on_click(self._on_refresh_click)
        self.reset_btn.on_click(self._on_reset_click)
        self.send_tier2_btn.on_click(self._on_export_tier2_click)
        self.add_ticker_btn.on_click(self._on_add_ticker)
        self.add_top_feats_btn.on_click(self._on_add_top_features)
        self.clear_cat_btn.on_click(self._on_clear_catalogue)

    # ── State & Config Extraction ─────────────────────────────────────────────
    def _selected_countries(self) -> Optional[List[str]]:
        vals = [str(v) for v in self.country_select.value if str(v) != "(all)"]
        return vals or None

    def _selected_feature_groups(self) -> Optional[List[str]]:
        vals = [str(v) for v in self.feature_group_select.value if str(v) != "(all)"]
        return vals or None

    def _resolved_feature_cols(self) -> List[str]:
        cols = self.store.resolve_feature_columns(
            feature_set=str(self.feature_set_dd.value),
            feature_groups=self._selected_feature_groups(),
            max_features=int(self.max_features_slider.value),
        )
        for cat_f in self.catalogue_features:
            if cat_f in self.store.all_numeric_features and cat_f not in cols:
                cols.append(cat_f)
        return cols

    def _resolved_ticker(self) -> str:
        typed = str(self.ticker_search.value or "").strip()
        if typed:
            return typed
        val = str(self.ticker_dd.value or "")
        return "" if val == "(none)" else val

    def current_extractor_params(self) -> Dict[str, Any]:
        """Build exact kwargs dictionary for the repo's real `utils.NumeraiExtractions` transformer."""
        corr_val = None if self.ext_corr_dd.value == "none" else str(self.ext_corr_dd.value)
        return {
            "era_col": "era",
            "target_col": str(self.target_dd.value),
            "ticker_col": "numerai_ticker",
            "missing_fill_value": self.ext_missing_dd.value,
            "correlation_method": corr_val,
            "abs_corr": True,
            "top_k": int(self.ext_top_k_int.value),
            "basic_group_stats": self.ext_group_stats_dd.value,
            "era_dispersion_features": self.ext_disp_dd.value,
            "fourier_order": self.ext_fourier_dd.value,
            "include_rolling_era": bool(self.ext_roll_era_cb.value),
            "include_lag_diff": bool(self.ext_lag_diff_cb.value),
            "ticker_features": self.ext_ticker_ts_dd.value,
            "quantize_scope": str(self.ext_qscope_dd.value),
        }

    def export_slice_config(self) -> Dict[str, Any]:
        """Snapshot the active Tier 1 slice & extractor settings for passing into Tier 2 Macro Explorer."""
        cfg = {
            "split": str(self.split_dd.value),
            "era_range": tuple(int(x) for x in self.era_range_slider.value),
            "era_stride": int(self.era_stride_dd.value),
            "countries": self._selected_countries(),
            "feature_set": str(self.feature_set_dd.value),
            "feature_groups": self._selected_feature_groups(),
            "primary_target": str(self.target_dd.value),
            "corr_method": str(self.corr_method_dd.value),
            "catalogue_features": list(self.catalogue_features),
            "catalogue_tickers": list(self.catalogue_tickers),
            "extractor_params": self.current_extractor_params(),
        }
        self.last_exported_config = cfg
        return cfg

    def _update_budget_banner(self) -> Dict[str, Any]:
        """Recompute and display the live slice row/era/RAM budget counter."""
        feat_cols = self._resolved_feature_cols()
        budget = self.store.preview_slice_budget(
            split=str(self.split_dd.value),
            era_range=tuple(int(x) for x in self.era_range_slider.value),
            era_stride=int(self.era_stride_dd.value),
            countries=self._selected_countries(),
            feature_cols=feat_cols,
            target_cols=[str(self.target_dd.value)],
            max_rows=int(self.max_rows_slider.value),
        )
        self.budget_banner.value = _format_budget_banner_html(
            budget,
            self.profile,
            self.store.era_to_date,
            catalogue_features_count=len(self.catalogue_features),
            catalogue_tickers_count=len(self.catalogue_tickers),
        )
        return budget

    def _update_catalogue_label(self) -> None:
        feat_preview = ", ".join(self.catalogue_features[:6]) or "none"
        tick_preview = ", ".join(self.catalogue_tickers[:6]) or "none"
        self.catalogue_html.value = (
            f"<span style='font-size:12px;color:#334155;'>"
            f"<b>Catalogue Feats ({len(self.catalogue_features)}):</b> {feat_preview} &nbsp;|&nbsp; "
            f"<b>Tickers ({len(self.catalogue_tickers)}):</b> {tick_preview}</span>"
        )
        self._update_budget_banner()

    def load_active_slice(self, *, include_all_targets: bool = False) -> Tuple[pd.DataFrame, List[str]]:
        """Materialize the active Tier 1 micro-slice via the LRU-cached Polars store."""
        feat_cols = self._resolved_feature_cols()
        target_cols = list(self.store.available_targets) if include_all_targets else [str(self.target_dd.value)]
        df = self.store.load_micro_slice(
            split=str(self.split_dd.value),
            era_range=tuple(int(x) for x in self.era_range_slider.value),
            era_stride=int(self.era_stride_dd.value),
            countries=self._selected_countries(),
            feature_cols=feat_cols,
            target_cols=target_cols,
            max_rows=int(self.max_rows_slider.value),
            include_benchmark=True,
            random_state=self.random_state,
        )
        self.last_slice_df = df
        return df, feat_cols

    # ── Non-Interactive Programmatic Render Methods (Callable Headlessly!) ───
    def render_hygiene_overview(self, *, show_fig: bool = False) -> Tuple[Any, Dict[str, Any]]:
        """Tab 1: Era sizes, group missingness, 0..4 bin balance, country & target distribution."""
        df, feat_cols = self.load_active_slice(include_all_targets=False)
        hygiene = compute_slice_hygiene_summary(
            df,
            feat_cols,
            self.store.feature_groups,
            target_col=str(self.target_dd.value),
        )
        fig = build_hygiene_overview_figure(hygiene, boundary_era=self.store.train_val_boundary_era)
        if show_fig:
            fig.show()
        return fig, hygiene

    def render_feature_signal(self, *, show_fig: bool = False) -> Tuple[Any, Dict[str, Any]]:
        """Tab 2: Feature-to-target per-era CORR, Sharpe, Lo-Sharpe, cumulative CORR, and regime flips."""
        df, feat_cols = self.load_active_slice(include_all_targets=False)
        diag = compute_feature_signal_diagnostics(
            df,
            feat_cols,
            self.store.feature_groups,
            target_col=str(self.target_dd.value),
            method=str(self.corr_method_dd.value),
        )
        fig = build_feature_signal_figure(
            diag,
            highlighted_features=self.catalogue_features,
            top_n=int(self.top_n_slider.value),
            rolling_window=int(self.rolling_win_slider.value),
        )
        if show_fig:
            fig.show()
        return fig, diag

    def render_multi_target(self, *, show_fig: bool = False) -> Tuple[Any, Dict[str, Any]]:
        """Tab 3: Cross-target correlation heatmap across all 24 targets + validation benchmark diagnostics."""
        df, feat_cols = self.load_active_slice(include_all_targets=True)
        mt_diag = compute_multi_target_and_benchmark_diagnostics(
            df,
            self.store.available_targets,
            feat_cols,
            primary_target=str(self.target_dd.value),
        )
        fig = build_multi_target_figure(mt_diag)
        if show_fig:
            fig.show()
        return fig, mt_diag

    def render_ticker_extraction(self, *, show_fig: bool = False) -> Tuple[Any, Dict[str, Any]]:
        """Tab 4: Single-ticker feature trajectory, production `NumeraiExtractions` preview, and ACF/PACF."""
        df, feat_cols = self.load_active_slice(include_all_targets=False)
        ticker = self._resolved_ticker()
        if ticker and "numerai_ticker" in df.columns and not (df["numerai_ticker"].astype(str) == ticker).any():
            # Pick the most frequent ticker inside the current slice so the plot is always informative
            top_in_slice = df["numerai_ticker"].astype(str).value_counts()
            if not top_in_slice.empty:
                ticker = str(top_in_slice.index[0])

        active_set = set(feat_cols)
        fg_tuple = tuple(
            sorted(
                (g_name, tuple(c for c in cols if c in active_set))
                for g_name, cols in self.store.feature_groups.items()
                if sum(1 for c in cols if c in active_set) >= 2
            )
        ) or None

        ticker_res = compute_ticker_trajectory_and_extraction(
            df,
            ticker,
            feat_cols,
            target_col=str(self.target_dd.value),
            extractor_params=self.current_extractor_params(),
            feature_groups_tuple=fg_tuple,
        )
        fig = build_ticker_extraction_figure(
            ticker_res,
            ticker=ticker,
            raw_features=self.catalogue_features or feat_cols[:5],
            target_col=str(self.target_dd.value),
        )
        if show_fig:
            fig.show()
        return fig, ticker_res

    def render_group_drift(self, *, show_fig: bool = False) -> Tuple[Any, Dict[str, Any]]:
        """Tab 5: Feature group signal/Sharpe, ONC-ordered collinearity heatmap, and KS/Wasserstein drift."""
        df, feat_cols = self.load_active_slice(include_all_targets=False)
        grp_diag = compute_feature_group_collinearity_and_drift(
            df,
            feat_cols,
            self.store.feature_groups,
            target_col=str(self.target_dd.value),
            max_corr_features=min(35, len(feat_cols)),
            use_onc=True,
        )
        fig = build_group_collinearity_drift_figure(grp_diag)
        if show_fig:
            fig.show()
        return fig, grp_diag

    def render_unsupervised(self, *, show_fig: bool = False) -> List[Tuple[str, Any, str]]:
        """Tab 6: Execute all toggled `AnalysisBase` blocks on the selected clustering unit (`features`/`eras`/`rows`)."""
        df, feat_cols = self.load_active_slice(include_all_targets=False)
        data, dim_names, meta_df = prepare_clustering_matrix(
            df,
            feat_cols,
            self.store.feature_groups,
            target_col=str(self.target_dd.value),
            unit=str(self.cluster_unit_dd.value),
            max_samples=int(self.cluster_max_samples.value),
            random_state=self.random_state,
        )
        active_blocks = [a for a in self.analyses if a.is_enabled()]
        if not active_blocks:
            active_blocks = self.analyses[:1]
        outputs: List[Tuple[str, Any, str]] = []
        for analysis_obj in active_blocks:
            fig, summary_txt = analysis_obj.run(
                data,
                dim_names,
                analysis_obj.option_values(),
                entity_meta_df=meta_df,
                color_by=str(self.cluster_color_dd.value),
            )
            if show_fig:
                fig.show()
            outputs.append((analysis_obj.name, fig, summary_txt))
        return outputs

    # ── Widget Callbacks ──────────────────────────────────────────────────────
    def _render_active_tab(self) -> None:
        """Render the currently selected tab into its dedicated `widgets.Output()`."""
        tab_idx = int(self.tabs.selected_index or 0)
        out_widget = self.tab_outputs[tab_idx]
        with out_widget:
            clear_output(wait=True)
            try:
                if tab_idx == 0:
                    fig, hygiene = self.render_hygiene_overview(show_fig=False)
                    fig.show()
                    display(pd.DataFrame([hygiene["headline"]]))
                elif tab_idx == 1:
                    fig, diag = self.render_feature_signal(show_fig=False)
                    fig.show()
                    if not diag["summary_df"].empty:
                        display(diag["summary_df"].head(12))
                elif tab_idx == 2:
                    fig, mt_diag = self.render_multi_target(show_fig=False)
                    fig.show()
                    if not mt_diag["benchmark_summary_df"].empty:
                        display(mt_diag["benchmark_summary_df"])
                elif tab_idx == 3:
                    fig, ticker_res = self.render_ticker_extraction(show_fig=False)
                    fig.show()
                    print(f"NumeraiExtractions summary: {ticker_res['extractor_summary']}")
                elif tab_idx == 4:
                    fig, grp_diag = self.render_group_drift(show_fig=False)
                    fig.show()
                    if not grp_diag["group_summary_df"].empty:
                        display(grp_diag["group_summary_df"])
                elif tab_idx == 5:
                    results = self.render_unsupervised(show_fig=False)
                    for name, fig, summary_txt in results:
                        print(f"▶ {name}: {summary_txt}")
                        fig.show()
            except Exception as exc:
                print(f"⚠️ Render error on tab {tab_idx + 1}: {exc}")

    def _on_split_change(self, change: Mapping[str, Any]) -> None:
        new_split = str(change["new"])
        eras = self.store.available_eras_for_split(new_split)
        if not eras:
            return
        self._suppress_auto_refresh = True
        try:
            self.era_range_slider.min = int(eras[0])
            self.era_range_slider.max = max(int(eras[0]) + 1, int(eras[-1]))
            self.era_range_slider.value = self._default_era_window(new_split)
        finally:
            self._suppress_auto_refresh = False
        self._update_budget_banner()
        if self.auto_refresh_cb.value:
            self._render_active_tab()

    def _on_feature_set_change(self, change: Mapping[str, Any]) -> None:
        fset = str(change["new"])
        n_avail = len(self.store.feature_sets.get(fset, []))
        self._suppress_auto_refresh = True
        try:
            self.max_features_slider.max = max(5, min(300, n_avail))
            self.max_features_slider.value = min(int(self.max_features_slider.value), self.max_features_slider.max)
        finally:
            self._suppress_auto_refresh = False
        self._update_budget_banner()
        if self.auto_refresh_cb.value:
            self._render_active_tab()

    def _on_slice_control_change(self, _change: Mapping[str, Any]) -> None:
        if self._suppress_auto_refresh:
            return
        self._update_budget_banner()
        if self.auto_refresh_cb.value:
            self._render_active_tab()

    def _on_tab_option_change(self, _change: Mapping[str, Any]) -> None:
        if self._suppress_auto_refresh:
            return
        if self.auto_refresh_cb.value:
            self._render_active_tab()

    def _on_tab_selected(self, _change: Mapping[str, Any]) -> None:
        self._render_active_tab()

    def _on_refresh_click(self, _btn: Any) -> None:
        self._update_budget_banner()
        self._render_active_tab()

    def _on_reset_click(self, _btn: Any) -> None:
        self._suppress_auto_refresh = True
        try:
            default_split = "validation" if self.store.val_eras else "train"
            self.split_dd.value = default_split
            eras = self.store.available_eras_for_split(default_split)
            if eras:
                self.era_range_slider.min = int(eras[0])
                self.era_range_slider.max = max(int(eras[0]) + 1, int(eras[-1]))
                self.era_range_slider.value = self._default_era_window(default_split)
            self.era_stride_dd.value = 1
            self.max_rows_slider.value = self.profile.micro_max_rows
            self.country_select.value = ("(all)",)
            self.feature_group_select.value = ("(all)",)
            self.target_dd.value = self.store.primary_target
        finally:
            self._suppress_auto_refresh = False
        self._update_budget_banner()
        self.action_status.value = "<span style='color:#16a34a'>✅ Filters reset to safe profile defaults.</span>"
        self._render_active_tab()

    def _on_export_tier2_click(self, _btn: Any) -> None:
        cfg = self.export_slice_config()
        self.action_status.value = (
            f"<span style='color:#2563eb'>🚀 Exported slice config (split={cfg['split']}, "
            f"target={cfg['primary_target']}, feature_set={cfg['feature_set']}) — pull it in Tier 2 below!</span>"
        )

    def _on_add_ticker(self, _btn: Any) -> None:
        tk = self._resolved_ticker()
        if tk and tk not in self.catalogue_tickers:
            self.catalogue_tickers.append(tk)
            self._update_catalogue_label()

    def _on_add_top_features(self, _btn: Any) -> None:
        df, feat_cols = self.load_active_slice(include_all_targets=False)
        diag = compute_feature_signal_diagnostics(
            df,
            feat_cols,
            self.store.feature_groups,
            target_col=str(self.target_dd.value),
            method="pearson",
            adf_top_n=5,
        )
        if not diag["summary_df"].empty:
            for f_name in diag["summary_df"]["feature"].head(5).tolist():
                if f_name not in self.catalogue_features:
                    self.catalogue_features.append(str(f_name))
            self._update_catalogue_label()

    def _on_clear_catalogue(self, _btn: Any) -> None:
        self.catalogue_features = []
        self.catalogue_tickers = []
        self._update_catalogue_label()

    # ── Layout Display ────────────────────────────────────────────────────────
    def build_dashboard(self) -> widgets.VBox:
        """Assemble the full Tier 1 interactive widget container without rendering yet."""
        slice_card = _build_card_panel(
            "📅 Temporal & Row Budget",
            [self.split_dd, self.era_range_slider, self.era_stride_dd, self.max_rows_slider],
        )
        feature_card = _build_card_panel(
            "🧩 Features & Target",
            [self.feature_set_dd, self.max_features_slider, self.target_dd],
        )
        filter_card = _build_card_panel(
            "🌍 Country & Group Filters",
            [widgets.HBox([self.country_select, self.feature_group_select])],
        )
        catalogue_card = _build_card_panel(
            "📌 Working Catalogue",
            [widgets.HBox([self.add_ticker_btn, self.add_top_feats_btn, self.clear_cat_btn]), self.catalogue_html],
        )

        extractor_accordion = widgets.Accordion(
            children=[
                widgets.HBox([self.ext_missing_dd, self.ext_corr_dd, self.ext_top_k_int, self.ext_qscope_dd], layout=widgets.Layout(flex_flow="row wrap")),
                widgets.HBox([self.ext_group_stats_dd, self.ext_disp_dd, self.ext_fourier_dd], layout=widgets.Layout(flex_flow="row wrap")),
                widgets.HBox([self.ext_roll_era_cb, self.ext_lag_diff_cb, self.ext_ticker_ts_dd], layout=widgets.Layout(flex_flow="row wrap")),
            ]
        )
        extractor_accordion.set_title(0, "NumeraiExtractions — Selection & Imputation")
        extractor_accordion.set_title(1, "NumeraiExtractions — Group Stats, Dispersion & Fourier")
        extractor_accordion.set_title(2, "NumeraiExtractions — Rolling Era & Per-Ticker Time-Series")
        extractor_accordion.selected_index = None  # collapsed by default to keep screen uncluttered

        top_controls = widgets.HBox(
            [slice_card, feature_card, filter_card],
            layout=widgets.Layout(flex_flow="row wrap"),
        )
        action_bar = widgets.HBox(
            [self.refresh_btn, self.reset_btn, self.send_tier2_btn, self.auto_refresh_cb],
            layout=widgets.Layout(margin="6px 0", align_items="center"),
        )

        return widgets.VBox([
            widgets.HTML("<h2 style='margin:6px 0;color:#0f172a'>🔬 Tier 1 — Numerai v6.0 Unity Micro-Slice Explorer</h2>"),
            self.budget_banner,
            top_controls,
            catalogue_card,
            extractor_accordion,
            action_bar,
            self.action_status,
            self.tabs,
        ])

    def show(self, *, render_initial: bool = True) -> None:
        """Display the Tier 1 explorer and optionally render the first active tab immediately."""
        display(self.build_dashboard())
        if render_initial:
            self._render_active_tab()


# ---------------------------------------------------------------------------
# 2. Tier 2 Secondary Big-Data Macro Explorer (Kaggle Compute Workbench)
# ---------------------------------------------------------------------------

class NumeraiMacroExplorer:
    """Tier 2 secondary notebook cell workbench for full-dataset macro EDA & background execution."""

    def __init__(
        self,
        store: NumeraiParquetStore,
        *,
        profile: Optional[ComputeProfile] = None,
        output_dir: Optional[Union[str, Path]] = None,
        tier1_explorer: Optional[NumeraiUnityExplorer] = None,
    ):
        self.store = store
        self.profile = profile if profile is not None else detect_compute_profile(mode="auto")
        self.runner = NumeraiMacroRunner(store, profile=self.profile, output_dir=output_dir)
        self.tier1_explorer = tier1_explorer
        self._build_widgets()
        self._bind_events()

    def _build_widgets(self) -> None:
        fset_opts = list(self.store.feature_sets.keys())
        default_fset = (
            self.profile.macro_default_feature_set
            if self.profile.macro_default_feature_set in fset_opts
            else fset_opts[-1]
        )
        self.split_dd = widgets.Dropdown(options=["both", "train", "validation"], value="both", description="Splits:", layout=widgets.Layout(width="210px"))
        self.feature_set_dd = widgets.Dropdown(options=fset_opts, value=default_fset, description="Feature set:", layout=widgets.Layout(width="220px"))
        self.era_stride_dd = widgets.Dropdown(options=[1, 2, 4, 8, 12], value=self.profile.macro_default_era_stride, description="Era stride:", layout=widgets.Layout(width="200px"))
        self.batch_size_int = widgets.BoundedIntText(value=self.profile.macro_era_batch_size, min=4, max=200, description="Era batch:", layout=widgets.Layout(width="195px"))
        self.workers_int = widgets.BoundedIntText(value=self.profile.macro_max_workers, min=1, max=max(2, self.profile.cpu_count), description="Workers:", layout=widgets.Layout(width="185px"))
        self.target_dd = widgets.Dropdown(options=list(self.store.available_targets), value=self.store.primary_target, description="Primary target:", layout=widgets.Layout(width="270px"))
        self.corr_method_dd = widgets.Dropdown(options=["pearson", "numerai"], value="pearson", description="Corr metric:", layout=widgets.Layout(width="210px"))
        self.regimes_int = widgets.BoundedIntText(value=4, min=2, max=10, description="Regimes K:", layout=widgets.Layout(width="180px"))
        self.all_targets_cb = widgets.Checkbox(value=True, description="All 24 targets", indent=False)

        # Macro viewer filter controls (instant refresh on precomputed Parquet!)
        grp_opts = ["(all)"] + list(self.store.feature_groups.keys())
        self.viewer_group_select = widgets.SelectMultiple(options=grp_opts, value=("(all)",), description="View groups:", rows=4, layout=widgets.Layout(width="220px"))
        self.viewer_top_n = widgets.IntSlider(value=20, min=5, max=50, step=5, description="Top-N:", continuous_update=False, layout=widgets.Layout(width="250px"))

        # Buttons
        self.run_blocking_btn = widgets.Button(description="▶ RUN MACRO SCAN", button_style="success", layout=widgets.Layout(width="180px"))
        self.run_bg_btn = widgets.Button(description="⚡ RUN IN BACKGROUND", button_style="primary", layout=widgets.Layout(width="190px"))
        self.cancel_btn = widgets.Button(description="⏹ CANCEL", button_style="danger", layout=widgets.Layout(width="115px"))
        self.poll_refresh_btn = widgets.Button(description="🔄 CHECK / REFRESH PLOTS", button_style="info", layout=widgets.Layout(width="210px"))
        self.load_cache_btn = widgets.Button(description="📂 LOAD SAVED CACHE", button_style="", layout=widgets.Layout(width="175px"))
        self.pull_t1_btn = widgets.Button(description="📥 PULL TIER 1 CONFIG", button_style="", layout=widgets.Layout(width="180px"))
        self.export_html_btn = widgets.Button(description="📄 EXPORT HTML WINDOW", button_style="warning", layout=widgets.Layout(width="200px"))

        self.progress_html = widgets.HTML(value=_format_progress_bar_html(self.runner.get_status()))
        self.note_html = widgets.HTML(value="")

        self.tab_outputs: List[widgets.Output] = [widgets.Output() for _ in TAB_TITLES_TIER2]
        self.tabs = widgets.Tab(children=[widgets.VBox([out]) for out in self.tab_outputs])
        for idx_t, title in enumerate(TAB_TITLES_TIER2):
            self.tabs.set_title(idx_t, title)

    def _bind_events(self) -> None:
        self.run_blocking_btn.on_click(self._on_run_blocking)
        self.run_bg_btn.on_click(self._on_run_background)
        self.cancel_btn.on_click(self._on_cancel)
        self.poll_refresh_btn.on_click(self._on_poll_refresh)
        self.load_cache_btn.on_click(self._on_load_cache)
        self.pull_t1_btn.on_click(self._on_pull_tier1)
        self.export_html_btn.on_click(self._on_export_html)
        self.viewer_group_select.observe(self._on_viewer_filter_change, names="value")
        self.viewer_top_n.observe(self._on_viewer_filter_change, names="value")
        self.tabs.observe(self._on_tab_change, names="selected_index")

    def _scan_kwargs(self) -> Dict[str, Any]:
        return {
            "split": str(self.split_dd.value),
            "feature_set": str(self.feature_set_dd.value),
            "era_stride": int(self.era_stride_dd.value),
            "batch_size": int(self.batch_size_int.value),
            "max_workers": int(self.workers_int.value),
            "primary_target": str(self.target_dd.value),
            "include_all_targets": bool(self.all_targets_cb.value),
            "corr_method": str(self.corr_method_dd.value),
            "n_regimes": int(self.regimes_int.value),
            "save_artifacts": True,
            "progress_callback": self._on_progress_update,
        }

    def _on_progress_update(self, status: Dict[str, Any]) -> None:
        self.progress_html.value = _format_progress_bar_html(status)

    def _selected_viewer_groups(self) -> Optional[List[str]]:
        vals = [str(v) for v in self.viewer_group_select.value if str(v) != "(all)"]
        return vals or None

    def render_macro_tab(self, tab_idx: Optional[int] = None) -> None:
        """Render the selected Tier 2 Macro Viewer tab from `self.runner.last_results`."""
        idx = int(self.tabs.selected_index or 0) if tab_idx is None else int(tab_idx)
        results = self.runner.last_results
        out = self.tab_outputs[idx]
        with out:
            clear_output(wait=True)
            if results is None:
                print("No macro results loaded yet. Click '▶ RUN MACRO SCAN', '⚡ RUN IN BACKGROUND', or '📂 LOAD SAVED CACHE'.")
                return
            if idx == 0:
                build_macro_universe_figure(results).show()
            elif idx == 1:
                build_macro_feature_stability_figure(
                    results,
                    selected_groups=self._selected_viewer_groups(),
                    top_n=int(self.viewer_top_n.value),
                ).show()
            elif idx == 2:
                build_macro_regimes_and_drift_figure(results).show()
            elif idx == 3:
                lb = results.get("feature_leaderboard_df", pd.DataFrame())
                groups = self._selected_viewer_groups()
                if groups and not lb.empty:
                    lb = lb.loc[lb["group"].isin(groups)]
                if lb.empty:
                    print("Feature leaderboard is empty.")
                else:
                    print(f"Showing top {int(self.viewer_top_n.value)} of {len(lb):,} features:")
                    display(lb.head(int(self.viewer_top_n.value)))

    def _on_run_blocking(self, _btn: Any) -> None:
        self.note_html.value = "<span style='color:#2563eb'>Running chunked macro scan synchronously...</span>"
        try:
            self.runner.run_macro_scan(**self._scan_kwargs())
            self.note_html.value = f"<span style='color:#16a34a'>✅ Macro artifacts saved to <code>{self.runner.output_dir}</code></span>"
            self.render_macro_tab()
        except Exception as exc:
            self.note_html.value = f"<span style='color:#dc2626'>❌ Macro scan failed: {exc}</span>"

    def _on_run_background(self, _btn: Any) -> None:
        try:
            self.runner.start_background_scan(**self._scan_kwargs())
            self.note_html.value = (
                "<span style='color:#2563eb'>⚡ Background worker launched! You can keep using Tier 1 above; "
                "click '🔄 CHECK / REFRESH PLOTS' to inspect progress or display completed charts.</span>"
            )
        except RuntimeError as exc:
            self.note_html.value = f"<span style='color:#d97706'>⚠️ {exc}</span>"

    def _on_cancel(self, _btn: Any) -> None:
        self.runner.cancel()
        self.progress_html.value = _format_progress_bar_html(self.runner.get_status())

    def _on_poll_refresh(self, _btn: Any) -> None:
        status = self.runner.get_status()
        self.progress_html.value = _format_progress_bar_html(status)
        if self.runner.last_results is not None:
            self.render_macro_tab()

    def _on_load_cache(self, _btn: Any) -> None:
        loaded = self.runner.load_saved_results()
        if loaded is None:
            self.note_html.value = f"<span style='color:#d97706'>⚠️ No saved cache found in <code>{self.runner.output_dir}</code>.</span>"
            return
        manifest = loaded.get("manifest", {})
        self.progress_html.value = _format_progress_bar_html({
            "state": "completed",
            "progress_pct": 100.0,
            "message": f"Loaded cached macro scan ({manifest.get('n_rows_processed', 0):,} rows · {manifest.get('n_eras_processed', 0)} eras)",
        })
        self.note_html.value = f"<span style='color:#16a34a'>📂 Loaded saved macro cache from <code>{self.runner.output_dir}</code></span>"
        self.render_macro_tab()

    def _on_pull_tier1(self, _btn: Any) -> None:
        if self.tier1_explorer is None:
            self.note_html.value = "<span style='color:#d97706'>⚠️ No Tier 1 explorer linked.</span>"
            return
        cfg = self.tier1_explorer.export_slice_config()
        if cfg["primary_target"] in self.target_dd.options:
            self.target_dd.value = cfg["primary_target"]
        if cfg["corr_method"] in self.corr_method_dd.options:
            self.corr_method_dd.value = cfg["corr_method"]
        if cfg["feature_groups"]:
            valid_g = tuple(g for g in cfg["feature_groups"] if g in self.viewer_group_select.options)
            if valid_g:
                self.viewer_group_select.value = valid_g
        self.note_html.value = (
            f"<span style='color:#2563eb'>📥 Pulled Tier 1 target={cfg['primary_target']}, "
            f"corr={cfg['corr_method']} (keeping Tier 2 big-scale split/feature_set).</span>"
        )

    def _on_export_html(self, _btn: Any) -> None:
        if self.runner.last_results is None:
            self.note_html.value = "<span style='color:#d97706'>⚠️ Run or load a macro scan before exporting HTML.</span>"
            return
        html_path = export_macro_html_report(self.runner.last_results, self.runner.output_dir / "eda_macro_report.html")
        self.note_html.value = (
            f"<span style='color:#16a34a'>📄 Standalone interactive dashboard written to <code>{html_path}</code> "
            "(open it in a secondary browser tab or Kaggle Output viewer!).</span>"
        )

    def _on_viewer_filter_change(self, _change: Mapping[str, Any]) -> None:
        if self.runner.last_results is not None:
            self.render_macro_tab()

    def _on_tab_change(self, _change: Mapping[str, Any]) -> None:
        if self.runner.last_results is not None:
            self.render_macro_tab()

    def build_dashboard(self) -> widgets.VBox:
        """Assemble the Tier 2 secondary big-data workbench UI."""
        compute_card = _build_card_panel(
            f"🚀 Big-Data Macro Scan Settings (Profile: {self.profile.mode.upper()}, {self.profile.cpu_count} CPUs)",
            [
                widgets.HBox([self.split_dd, self.feature_set_dd, self.era_stride_dd, self.batch_size_int, self.workers_int], layout=widgets.Layout(flex_flow="row wrap")),
                widgets.HBox([self.target_dd, self.corr_method_dd, self.regimes_int, self.all_targets_cb], layout=widgets.Layout(flex_flow="row wrap")),
            ],
        )
        viewer_card = _build_card_panel(
            "🔎 Macro Viewer Slice Filters (instant on cached Parquet)",
            [widgets.HBox([self.viewer_group_select, self.viewer_top_n])],
        )
        btn_row = widgets.HBox(
            [self.run_blocking_btn, self.run_bg_btn, self.cancel_btn, self.poll_refresh_btn, self.load_cache_btn, self.pull_t1_btn, self.export_html_btn],
            layout=widgets.Layout(flex_flow="row wrap", margin="6px 0"),
        )
        return widgets.VBox([
            widgets.HTML("<h2 style='margin:6px 0;color:#0f172a'>🌐 Tier 2 — Secondary Big-Data Macro Explorer (Full-History / Kaggle Compute)</h2>"),
            self.progress_html,
            widgets.HBox([compute_card, viewer_card], layout=widgets.Layout(flex_flow="row wrap")),
            btn_row,
            self.note_html,
            self.tabs,
        ])

    def show(self, *, auto_load_cache: bool = True) -> None:
        """Display the Tier 2 macro explorer and optionally reload existing cached artifacts."""
        display(self.build_dashboard())
        if auto_load_cache:
            loaded = self.runner.load_saved_results()
            if loaded is not None:
                manifest = loaded.get("manifest", {})
                self.progress_html.value = _format_progress_bar_html({
                    "state": "completed",
                    "progress_pct": 100.0,
                    "message": f"Loaded cached macro scan ({manifest.get('n_rows_processed', 0):,} rows · {manifest.get('n_eras_processed', 0)} eras)",
                })
                self.render_macro_tab(0)
