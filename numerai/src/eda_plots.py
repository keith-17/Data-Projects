"""eda_plots.py — Interactive Plotly figure builders, pluggable AnalysisBase clustering suite, and HTML report export for Numerai Unity EDA."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_samples, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

try:
    from sklearn.cluster import HDBSCAN
    HDBSCAN_AVAILABLE = True
except ImportError:
    HDBSCAN = None  # type: ignore[assignment]
    HDBSCAN_AVAILABLE = False

try:
    import ipywidgets as widgets
    IPYWIDGETS_AVAILABLE = True
except ImportError:
    widgets = None  # type: ignore[assignment]
    IPYWIDGETS_AVAILABLE = False

try:
    from quant_utils import compute_drawdown_and_tuw
except ImportError:
    from .quant_utils import compute_drawdown_and_tuw


PALETTE: List[str] = list(px.colors.qualitative.Plotly)
PLOT_TEMPLATE: str = "plotly_white"


def _palette_color(index_val: int) -> str:
    """Return a deterministic Plotly palette hex color for an integer cluster or series index."""
    return PALETTE[int(index_val) % len(PALETTE)]


def _build_empty_figure(title: str, message: str, *, height: int = 380) -> go.Figure:
    """Return a clean placeholder Plotly figure when a slice has insufficient data."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font={"size": 14, "color": "#475569"},
    )
    fig.update_layout(
        title=title,
        height=height,
        template=PLOT_TEMPLATE,
        xaxis={"visible": False},
        yaxis={"visible": False},
    )
    return fig


def _safe_pca_projection(data: np.ndarray, n_components: int = 2) -> np.ndarray:
    """Compute a 2D or 3D PCA projection cleanly even when `data` has few columns."""
    n_comp = max(1, min(int(n_components), data.shape[0], data.shape[1]))
    proj = PCA(n_components=n_comp, random_state=42).fit_transform(data)
    if proj.shape[1] < int(n_components):
        pad = np.zeros((proj.shape[0], int(n_components) - proj.shape[1]), dtype=np.float64)
        proj = np.hstack([proj, pad])
    return proj


def _format_hover_labels(entity_meta_df: Optional[pd.DataFrame], n_rows: int) -> List[str]:
    """Build informative hover text strings from `entity_meta_df` for scatter points."""
    if entity_meta_df is None or entity_meta_df.empty or len(entity_meta_df) != n_rows:
        return [f"Sample {i}" for i in range(n_rows)]
    cols = list(entity_meta_df.columns)[:4]
    records = entity_meta_df[cols].to_dict(orient="records")
    return [
        " | ".join(f"{k}={v}" for k, v in rec.items())
        for rec in records
    ]


# ---------------------------------------------------------------------------
# 1. Pluggable Unsupervised AnalysisBase Suite (2D/3D Plotly + Option Widgets)
# ---------------------------------------------------------------------------

class AnalysisBase(ABC):
    """Abstract base class for pluggable unsupervised analysis blocks with inline option widgets."""

    name: str = "Analysis"

    def __init__(self, *, default_enabled: bool = False):
        self.default_enabled = bool(default_enabled)
        self.toggle = (
            widgets.Checkbox(value=self.default_enabled, description=self.name, indent=False)
            if IPYWIDGETS_AVAILABLE
            else None
        )
        self.option_widgets: Dict[str, Any] = {}

    def build_options_box(self) -> Any:
        """Return an indented VBox holding this analysis block's inline ipywidgets controls."""
        if not IPYWIDGETS_AVAILABLE or not self.option_widgets:
            return None
        return widgets.VBox(
            list(self.option_widgets.values()),
            layout=widgets.Layout(margin="0 0 0 18px"),
        )

    def option_values(self) -> Dict[str, Any]:
        """Extract current option values from widgets (or fallback defaults when headless)."""
        if not self.option_widgets:
            return {}
        return {k: (w.value if hasattr(w, "value") else w) for k, w in self.option_widgets.items()}

    def is_enabled(self) -> bool:
        """Return True when this analysis block is toggled on."""
        if self.toggle is not None:
            return bool(self.toggle.value)
        return self.default_enabled

    @abstractmethod
    def run(
        self,
        data: np.ndarray,
        feature_names: Sequence[str],
        options: Mapping[str, Any],
        *,
        entity_meta_df: Optional[pd.DataFrame] = None,
        color_by: str = "cluster",
    ) -> Tuple[go.Figure, str]:
        """Execute analysis and return `(plotly_figure, summary_text)`."""

    @staticmethod
    def _guard(data: np.ndarray, min_samples: int = 4, min_features: int = 2) -> Optional[str]:
        if data.ndim != 2 or data.shape[0] < min_samples or data.shape[1] < min_features:
            return f"Need at least {min_samples} samples and {min_features} features (got shape {data.shape})."
        return None

    @staticmethod
    def _scatter_spec(use_3d: bool) -> Dict[str, str]:
        return {"type": "scatter3d"} if use_3d else {"type": "scatter"}

    @staticmethod
    def _add_grouped_scatter(
        fig: go.Figure,
        proj: np.ndarray,
        labels: np.ndarray,
        *,
        row: int,
        col: int,
        use_3d: bool,
        hover_text: Sequence[str],
        entity_meta_df: Optional[pd.DataFrame] = None,
        color_by: str = "cluster",
    ) -> None:
        """Add 2D or 3D Plotly scatter traces colored by cluster ID or a metadata column."""
        if color_by != "cluster" and entity_meta_df is not None and color_by in entity_meta_df.columns:
            col_series = entity_meta_df[color_by]
            if pd.api.types.is_numeric_dtype(col_series):
                c_vals = pd.to_numeric(col_series, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                marker_cfg: Dict[str, Any] = {
                    "size": 4 if use_3d else 6,
                    "color": c_vals,
                    "colorscale": "Viridis",
                    "opacity": 0.82,
                    "showscale": True,
                    "colorbar": {"title": color_by, "len": 0.7},
                }
                if use_3d:
                    fig.add_trace(
                        go.Scatter3d(
                            x=proj[:, 0],
                            y=proj[:, 1],
                            z=proj[:, 2],
                            mode="markers",
                            name=color_by,
                            text=list(hover_text),
                            hoverinfo="text",
                            marker=marker_cfg,
                        ),
                        row=row,
                        col=col,
                    )
                else:
                    fig.add_trace(
                        go.Scatter(
                            x=proj[:, 0],
                            y=proj[:, 1],
                            mode="markers",
                            name=color_by,
                            text=list(hover_text),
                            hoverinfo="text",
                            marker=marker_cfg,
                        ),
                        row=row,
                        col=col,
                    )
                return

            cat_vals = col_series.fillna("UNKNOWN").astype(str).to_numpy()
            unique_cats = sorted(set(cat_vals.tolist()))
            for idx_c, cat_name in enumerate(unique_cats[:20]):
                mask = cat_vals == cat_name
                color_hex = _palette_color(idx_c)
                sub_hover = [hover_text[i] for i in np.flatnonzero(mask)]
                if use_3d:
                    fig.add_trace(
                        go.Scatter3d(
                            x=proj[mask, 0],
                            y=proj[mask, 1],
                            z=proj[mask, 2],
                            mode="markers",
                            name=str(cat_name),
                            text=sub_hover,
                            hoverinfo="text",
                            marker={"size": 4, "color": color_hex, "opacity": 0.82},
                        ),
                        row=row,
                        col=col,
                    )
                else:
                    fig.add_trace(
                        go.Scatter(
                            x=proj[mask, 0],
                            y=proj[mask, 1],
                            mode="markers",
                            name=str(cat_name),
                            text=sub_hover,
                            hoverinfo="text",
                            marker={"size": 6, "color": color_hex, "opacity": 0.82},
                        ),
                        row=row,
                        col=col,
                    )
            return

        for cid in sorted(set(int(x) for x in labels.tolist())):
            mask = labels == cid
            nm = "Noise" if cid == -1 else f"Cluster {cid}"
            color_hex = "#cbd5e1" if cid == -1 else _palette_color(cid)
            sub_hover = [hover_text[i] for i in np.flatnonzero(mask)]
            if use_3d:
                fig.add_trace(
                    go.Scatter3d(
                        x=proj[mask, 0],
                        y=proj[mask, 1],
                        z=proj[mask, 2],
                        mode="markers",
                        name=nm,
                        text=sub_hover,
                        hoverinfo="text",
                        marker={"size": 4, "color": color_hex, "opacity": 0.82},
                    ),
                    row=row,
                    col=col,
                )
            else:
                fig.add_trace(
                    go.Scatter(
                        x=proj[mask, 0],
                        y=proj[mask, 1],
                        mode="markers",
                        name=nm,
                        text=sub_hover,
                        hoverinfo="text",
                        marker={"size": 6, "color": color_hex, "opacity": 0.82},
                    ),
                    row=row,
                    col=col,
                )


class KMeansAnalysis(AnalysisBase):
    """K-Means elbow + silhouette scan + 2D/3D PCA cluster projection."""

    name = "K-Means Clustering"

    def __init__(self, *, default_enabled: bool = True):
        super().__init__(default_enabled=default_enabled)
        if IPYWIDGETS_AVAILABLE:
            self.option_widgets = {
                "max_k": widgets.BoundedIntText(value=8, min=2, max=25, description="Max K:", layout={"width": "155px"}),
                "scatter_dim": widgets.ToggleButtons(
                    options=["2D", "3D"],
                    value="2D",
                    description="Scatter:",
                    style={"description_width": "initial"},
                ),
            }
        else:
            self.option_widgets = {"max_k": 8, "scatter_dim": "2D"}

    def run(
        self,
        data: np.ndarray,
        feature_names: Sequence[str],
        options: Mapping[str, Any],
        *,
        entity_meta_df: Optional[pd.DataFrame] = None,
        color_by: str = "cluster",
    ) -> Tuple[go.Figure, str]:
        guard_msg = self._guard(data, min_samples=4, min_features=2)
        if guard_msg:
            return _build_empty_figure(self.name, guard_msg), guard_msg

        max_k = min(int(options.get("max_k", 8)), data.shape[0] - 1)
        if max_k < 2:
            msg = "Not enough samples for K-Means (need at least 3)."
            return _build_empty_figure(self.name, msg), msg

        k_range = list(range(2, max_k + 1))
        inertias: List[float] = []
        sils: List[float] = []
        fitted_labels: Dict[int, np.ndarray] = {}
        for k in k_range:
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            labs = km.fit_predict(data)
            fitted_labels[k] = labs
            inertias.append(float(km.inertia_))
            sils.append(float(silhouette_score(data, labs)) if len(set(labs.tolist())) > 1 else 0.0)

        best_idx = int(np.argmax(sils))
        optimal_k = k_range[best_idx]
        labels = fitted_labels[optimal_k]
        best_sil = sils[best_idx]

        use_3d = str(options.get("scatter_dim", "2D")).upper() == "3D"
        proj = _safe_pca_projection(data, 3 if use_3d else 2)
        hover_text = _format_hover_labels(entity_meta_df, len(data))

        fig = make_subplots(
            rows=1,
            cols=3,
            subplot_titles=(
                "Inertia vs. K",
                "Silhouette vs. K",
                f"Clusters (PCA {'3D' if use_3d else '2D'}, color={color_by})",
            ),
            specs=[[{"type": "scatter"}, {"type": "scatter"}, self._scatter_spec(use_3d)]],
        )
        fig.add_trace(
            go.Scatter(x=k_range, y=inertias, mode="lines+markers", name="Inertia", line={"color": "#2563eb"}),
            row=1,
            col=1,
        )
        fig.add_vline(x=optimal_k, line_dash="dash", line_color="#dc2626", row=1, col=1)
        fig.update_xaxes(title_text="K", row=1, col=1)
        fig.update_yaxes(title_text="Inertia", row=1, col=1)

        fig.add_trace(
            go.Scatter(x=k_range, y=sils, mode="lines+markers", name="Silhouette", line={"color": "#ea580c"}),
            row=1,
            col=2,
        )
        fig.add_vline(x=optimal_k, line_dash="dash", line_color="#dc2626", row=1, col=2)
        fig.update_xaxes(title_text="K", row=1, col=2)
        fig.update_yaxes(title_text="Silhouette", row=1, col=2)

        self._add_grouped_scatter(
            fig,
            proj,
            labels,
            row=1,
            col=3,
            use_3d=use_3d,
            hover_text=hover_text,
            entity_meta_df=entity_meta_df,
            color_by=color_by,
        )
        fig.update_layout(height=460, title_text=f"K-Means Clustering (optimal K={optimal_k}, silhouette={best_sil:.3f})", template=PLOT_TEMPLATE)
        return fig, f"K-Means optimal K={optimal_k} | silhouette={best_sil:.3f} | samples={len(data)}"


class PCAAnalysis(AnalysisBase):
    """PCA scree plot + top loading contributions heatmap + 2D/3D projection."""

    name = "PCA"

    def __init__(self, *, default_enabled: bool = True):
        super().__init__(default_enabled=default_enabled)
        if IPYWIDGETS_AVAILABLE:
            self.option_widgets = {
                "scatter_dim": widgets.ToggleButtons(
                    options=["2D", "3D"],
                    value="2D",
                    description="Scatter:",
                    style={"description_width": "initial"},
                ),
                "n_top_features": widgets.BoundedIntText(
                    value=12,
                    min=2,
                    max=40,
                    description="Top dims:",
                    layout={"width": "165px"},
                ),
            }
        else:
            self.option_widgets = {"scatter_dim": "2D", "n_top_features": 12}

    def run(
        self,
        data: np.ndarray,
        feature_names: Sequence[str],
        options: Mapping[str, Any],
        *,
        entity_meta_df: Optional[pd.DataFrame] = None,
        color_by: str = "cluster",
    ) -> Tuple[go.Figure, str]:
        guard_msg = self._guard(data, min_samples=3, min_features=2)
        if guard_msg:
            return _build_empty_figure(self.name, guard_msg), guard_msg

        n_comp = min(10, data.shape[0], data.shape[1])
        pca = PCA(n_components=n_comp, random_state=42).fit(data)
        proj = pca.transform(data)
        ev = pca.explained_variance_ratio_
        cum = np.cumsum(ev)

        n_top = min(int(options.get("n_top_features", 12)), data.shape[1])
        n_pcs_heat = min(5, pca.components_.shape[0])
        top_dim_idx = np.argsort(-np.sum(np.abs(pca.components_[:n_pcs_heat]), axis=0))[:n_top]
        contrib = pca.components_[:n_pcs_heat, top_dim_idx]
        heat_labels = [
            str(feature_names[int(i)]) if int(i) < len(feature_names) else f"d{int(i)}"
            for i in top_dim_idx
        ]

        use_3d = str(options.get("scatter_dim", "2D")).upper() == "3D"
        proj_padded = _safe_pca_projection(data, 3 if use_3d else 2)
        hover_text = _format_hover_labels(entity_meta_df, len(data))

        fig = make_subplots(
            rows=1,
            cols=3,
            subplot_titles=(
                "Scree Plot",
                f"Top {n_top} Loading Contributions",
                f"PCA Projection ({'3D' if use_3d else '2D'})",
            ),
            specs=[[{"type": "bar"}, {"type": "heatmap"}, self._scatter_spec(use_3d)]],
        )
        pc_x = list(range(1, len(ev) + 1))
        fig.add_trace(go.Bar(x=pc_x, y=ev, name="Explained Var", marker_color="#2563eb"), row=1, col=1)
        fig.add_trace(
            go.Scatter(x=pc_x, y=cum, mode="lines+markers", name="Cumulative", line={"color": "#dc2626", "dash": "dot"}),
            row=1,
            col=1,
        )
        fig.update_xaxes(title_text="PC", row=1, col=1)
        fig.update_yaxes(title_text="Variance Ratio", row=1, col=1)

        fig.add_trace(
            go.Heatmap(
                z=contrib,
                x=heat_labels,
                y=[f"PC{i + 1}" for i in range(n_pcs_heat)],
                colorscale="RdBu",
                zmid=0.0,
                showscale=True,
                colorbar={"len": 0.7, "x": 0.64},
            ),
            row=1,
            col=2,
        )

        if color_by != "cluster" and entity_meta_df is not None and color_by in entity_meta_df.columns:
            self._add_grouped_scatter(
                fig,
                proj_padded,
                np.zeros(len(data), dtype=int),
                row=1,
                col=3,
                use_3d=use_3d,
                hover_text=hover_text,
                entity_meta_df=entity_meta_df,
                color_by=color_by,
            )
        else:
            marker_cfg = {
                "size": 4 if use_3d else 6,
                "color": proj[:, 0],
                "colorscale": "Viridis",
                "opacity": 0.82,
                "showscale": True,
                "colorbar": {"title": "PC1", "len": 0.7},
            }
            if use_3d:
                fig.add_trace(
                    go.Scatter3d(
                        x=proj_padded[:, 0],
                        y=proj_padded[:, 1],
                        z=proj_padded[:, 2],
                        mode="markers",
                        name="PC1 score",
                        text=hover_text,
                        hoverinfo="text",
                        marker=marker_cfg,
                    ),
                    row=1,
                    col=3,
                )
            else:
                fig.add_trace(
                    go.Scatter(
                        x=proj_padded[:, 0],
                        y=proj_padded[:, 1],
                        mode="markers",
                        name="PC1 score",
                        text=hover_text,
                        hoverinfo="text",
                        marker=marker_cfg,
                    ),
                    row=1,
                    col=3,
                )
                fig.update_xaxes(title_text=f"PC1 ({ev[0]:.1%})", row=1, col=3)
                if len(ev) > 1:
                    fig.update_yaxes(title_text=f"PC2 ({ev[1]:.1%})", row=1, col=3)

        top2_cum = float(cum[min(1, len(cum) - 1)]) * 100.0
        top3_cum = float(cum[min(2, len(cum) - 1)]) * 100.0
        cev_warning = top2_cum < 50.0
        title_suffix = f" [CEV Warning: PC1–2={top2_cum:.1f}% < 50%]" if cev_warning else ""
        if cev_warning:
            fig.add_annotation(
                text=f"CEV Warning: PC1+PC2={top2_cum:.1f}% < 50% — 2D PCA may distort structure; prefer t-SNE",
                xref="paper",
                yref="paper",
                x=0.84,
                y=1.08,
                showarrow=False,
                font={"size": 11, "color": "#b45309"},
                bgcolor="#fef3c7",
                bordercolor="#f59e0b",
                borderwidth=1,
            )
        fig.update_layout(
            height=460,
            title_text=f"Principal Component Analysis (PC1–2: {top2_cum:.1f}%, PC1–3: {top3_cum:.1f}%){title_suffix}",
            template=PLOT_TEMPLATE,
        )
        summary = f"PCA PC1={ev[0] * 100:.1f}% | cumulative(2)={top2_cum:.1f}% | cumulative(3)={top3_cum:.1f}%"
        if cev_warning:
            summary += " | CEV<50% warning (prefer t-SNE for 2D visual inspection)"
        return fig, summary


class DBSCANAnalysis(AnalysisBase):
    """DBSCAN k-distance elbow + 2D/3D cluster scatter + sorted reachability plot."""

    name = "DBSCAN"

    def __init__(self, *, default_enabled: bool = False):
        super().__init__(default_enabled=default_enabled)
        if IPYWIDGETS_AVAILABLE:
            self.option_widgets = {
                "eps": widgets.FloatText(value=1.5, description="eps:", layout={"width": "145px"}),
                "min_samples": widgets.BoundedIntText(value=5, min=2, max=50, description="min_samples:", layout={"width": "165px"}),
                "scatter_dim": widgets.ToggleButtons(
                    options=["2D", "3D"],
                    value="2D",
                    description="Scatter:",
                    style={"description_width": "initial"},
                ),
            }
        else:
            self.option_widgets = {"eps": 1.5, "min_samples": 5, "scatter_dim": "2D"}

    def run(
        self,
        data: np.ndarray,
        feature_names: Sequence[str],
        options: Mapping[str, Any],
        *,
        entity_meta_df: Optional[pd.DataFrame] = None,
        color_by: str = "cluster",
    ) -> Tuple[go.Figure, str]:
        guard_msg = self._guard(data, min_samples=4, min_features=2)
        if guard_msg:
            return _build_empty_figure(self.name, guard_msg), guard_msg

        eps = max(0.05, float(options.get("eps", 1.5)))
        min_samples = min(max(2, int(options.get("min_samples", 5))), data.shape[0] - 1)
        k_nn = max(1, min_samples - 1)
        dists, _ = NearestNeighbors(n_neighbors=k_nn).fit(data).kneighbors(data)
        k_dists_raw = dists[:, -1]
        sort_idx = np.argsort(-k_dists_raw)
        k_dists_sorted = k_dists_raw[sort_idx]

        labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(data)
        n_clusters = len(set(labels.tolist()) - {-1})
        n_noise = int(np.sum(labels == -1))

        use_3d = str(options.get("scatter_dim", "2D")).upper() == "3D"
        proj = _safe_pca_projection(data, 3 if use_3d else 2)
        hover_text = _format_hover_labels(entity_meta_df, len(data))

        fig = make_subplots(
            rows=1,
            cols=3,
            subplot_titles=(f"k-Dist Elbow (k={k_nn})", f"Clusters (PCA {'3D' if use_3d else '2D'})", "Reachability"),
            specs=[[{"type": "scatter"}, self._scatter_spec(use_3d), {"type": "bar"}]],
        )
        fig.add_trace(
            go.Scatter(x=list(range(len(k_dists_sorted))), y=k_dists_sorted, mode="lines", name="k-dist", line={"color": "#2563eb"}),
            row=1,
            col=1,
        )
        fig.add_hline(y=eps, line_dash="dash", line_color="#dc2626", row=1, col=1)
        fig.update_xaxes(title_text="Sorted points", row=1, col=1)
        fig.update_yaxes(title_text="k-NN distance", row=1, col=1)

        self._add_grouped_scatter(
            fig,
            proj,
            labels,
            row=1,
            col=2,
            use_3d=use_3d,
            hover_text=hover_text,
            entity_meta_df=entity_meta_df,
            color_by=color_by,
        )

        reach_labels = labels[sort_idx]
        for cid in sorted(set(int(x) for x in labels.tolist())):
            m = reach_labels == cid
            idxs = np.flatnonzero(m)
            nm = "Noise" if cid == -1 else f"Cluster {cid}"
            col_hex = "#cbd5e1" if cid == -1 else _palette_color(cid)
            fig.add_trace(
                go.Bar(x=idxs.tolist(), y=k_dists_sorted[idxs].tolist(), name=nm, marker_color=col_hex, showlegend=False),
                row=1,
                col=3,
            )
        fig.update_xaxes(title_text="Sample order", row=1, col=3)
        fig.update_yaxes(title_text="k-NN distance", row=1, col=3)
        fig.update_layout(height=460, title_text=f"DBSCAN (eps={eps:g}, min_samples={min_samples} -> {n_clusters} clusters, {n_noise} noise)", barmode="overlay", template=PLOT_TEMPLATE)
        return fig, f"DBSCAN eps={eps:g}, min_samples={min_samples} -> {n_clusters} clusters, {n_noise} noise points"


class HDBSCANAnalysis(AnalysisBase):
    """Density-adaptive HDBSCAN clustering (no manual eps) + membership probabilities + 2D/3D cluster scatter."""

    name = "HDBSCAN"

    def __init__(self, *, default_enabled: bool = False):
        super().__init__(default_enabled=default_enabled)
        if IPYWIDGETS_AVAILABLE:
            self.option_widgets = {
                "min_cluster_size": widgets.BoundedIntText(value=8, min=2, max=200, description="min_cluster:", layout={"width": "175px"}),
                "min_samples": widgets.BoundedIntText(value=5, min=1, max=100, description="min_samples:", layout={"width": "175px"}),
                "scatter_dim": widgets.ToggleButtons(
                    options=["2D", "3D"],
                    value="2D",
                    description="Scatter:",
                    style={"description_width": "initial"},
                ),
            }
        else:
            self.option_widgets = {"min_cluster_size": 8, "min_samples": 5, "scatter_dim": "2D"}

    def run(
        self,
        data: np.ndarray,
        feature_names: Sequence[str],
        options: Mapping[str, Any],
        *,
        entity_meta_df: Optional[pd.DataFrame] = None,
        color_by: str = "cluster",
    ) -> Tuple[go.Figure, str]:
        guard_msg = self._guard(data, min_samples=6, min_features=2)
        if guard_msg:
            return _build_empty_figure(self.name, guard_msg), guard_msg
        if not HDBSCAN_AVAILABLE or HDBSCAN is None:
            msg = "sklearn.cluster.HDBSCAN is unavailable (requires scikit-learn >= 1.3)."
            return _build_empty_figure(self.name, msg), msg

        min_cluster_size = min(max(2, int(options.get("min_cluster_size", 8))), max(2, data.shape[0] // 2))
        min_samples = min(max(1, int(options.get("min_samples", 5))), min_cluster_size)
        fit_data = _safe_pca_projection(data, min(15, data.shape[1])) if data.shape[1] > 20 else data
        clusterer = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples)
        labels = np.asarray(clusterer.fit_predict(fit_data), dtype=int)
        probs = np.asarray(getattr(clusterer, "probabilities_", np.ones(len(labels), dtype=np.float64)), dtype=np.float64)
        n_clusters = len(set(labels.tolist()) - {-1})
        n_noise = int(np.sum(labels == -1))

        use_3d = str(options.get("scatter_dim", "2D")).upper() == "3D"
        proj = _safe_pca_projection(data, 3 if use_3d else 2)
        hover_text = _format_hover_labels(entity_meta_df, len(data))

        fig = make_subplots(
            rows=1,
            cols=3,
            subplot_titles=("Membership Probabilities", f"HDBSCAN Clusters (PCA {'3D' if use_3d else '2D'})", "Cluster Sizes"),
            specs=[[{"type": "histogram"}, self._scatter_spec(use_3d), {"type": "bar"}]],
        )
        fig.add_trace(
            go.Histogram(x=probs.tolist(), nbinsx=20, name="Probability", marker_color="#2563eb"),
            row=1,
            col=1,
        )
        fig.update_xaxes(title_text="Cluster membership prob", row=1, col=1)
        fig.update_yaxes(title_text="Count", row=1, col=1)

        self._add_grouped_scatter(
            fig,
            proj,
            labels,
            row=1,
            col=2,
            use_3d=use_3d,
            hover_text=hover_text,
            entity_meta_df=entity_meta_df,
            color_by=color_by,
        )

        cids = sorted(set(int(x) for x in labels.tolist()))
        c_names = ["Noise (-1)" if cid == -1 else f"Cluster {cid}" for cid in cids]
        c_counts = [int(np.sum(labels == cid)) for cid in cids]
        c_colors = ["#cbd5e1" if cid == -1 else _palette_color(cid) for cid in cids]
        fig.add_trace(
            go.Bar(x=c_names, y=c_counts, marker_color=c_colors, showlegend=False),
            row=1,
            col=3,
        )
        fig.update_xaxes(title_text="Cluster", row=1, col=3)
        fig.update_yaxes(title_text="Samples", row=1, col=3)
        noise_pct = 100.0 * n_noise / max(1, len(labels))
        fig.update_layout(
            height=460,
            title_text=(
                f"HDBSCAN (min_cluster={min_cluster_size}, min_samples={min_samples} "
                f"-> {n_clusters} clusters, {n_noise} noise [{noise_pct:.1f}%])"
            ),
            template=PLOT_TEMPLATE,
        )
        return fig, f"HDBSCAN min_cluster_size={min_cluster_size}, min_samples={min_samples} -> {n_clusters} clusters, {n_noise} noise ({noise_pct:.1f}%)"


class GMMAnalysis(AnalysisBase):
    """Gaussian Mixture Model BIC/AIC scan + 2D confidence ellipsoids + probability density map."""

    name = "Gaussian Mixture Model"

    def __init__(self, *, default_enabled: bool = False):
        super().__init__(default_enabled=default_enabled)
        if IPYWIDGETS_AVAILABLE:
            self.option_widgets = {
                "max_components": widgets.BoundedIntText(value=6, min=2, max=15, description="Max comps:", layout={"width": "175px"}),
                "covariance_type": widgets.Dropdown(options=["diag", "full", "tied", "spherical"], value="diag", description="Cov type:", layout={"width": "185px"}),
            }
        else:
            self.option_widgets = {"max_components": 6, "covariance_type": "diag"}

    def run(
        self,
        data: np.ndarray,
        feature_names: Sequence[str],
        options: Mapping[str, Any],
        *,
        entity_meta_df: Optional[pd.DataFrame] = None,
        color_by: str = "cluster",
    ) -> Tuple[go.Figure, str]:
        guard_msg = self._guard(data, min_samples=4, min_features=2)
        if guard_msg:
            return _build_empty_figure(self.name, guard_msg), guard_msg

        max_c = min(int(options.get("max_components", 6)), data.shape[0] - 1)
        cov = str(options.get("covariance_type", "diag"))
        # Fit on top PCA dims when wide so GMM stays fast and well-conditioned
        fit_data = _safe_pca_projection(data, min(10, data.shape[1])) if data.shape[1] > 12 else data
        comp_range = list(range(1, max(2, max_c) + 1))
        bics: List[float] = []
        aics: List[float] = []
        for n_c in comp_range:
            gm = GaussianMixture(n_components=n_c, covariance_type=cov, reg_covar=1e-4, random_state=42, n_init=2).fit(fit_data)
            bics.append(float(gm.bic(fit_data)))
            aics.append(float(gm.aic(fit_data)))

        best_n = comp_range[int(np.argmin(bics))]
        gmm = GaussianMixture(n_components=best_n, covariance_type=cov, reg_covar=1e-4, random_state=42, n_init=2).fit(fit_data)
        labels = gmm.predict(fit_data)

        proj = _safe_pca_projection(fit_data, 2)
        hover_text = _format_hover_labels(entity_meta_df, len(data))

        fig = make_subplots(
            rows=1,
            cols=3,
            subplot_titles=("BIC / AIC vs. Components", "2D Components & 2σ Ellipses", "Probability Density Map"),
            specs=[[{"type": "scatter"}, {"type": "scatter"}, {"type": "heatmap"}]],
        )
        fig.add_trace(go.Scatter(x=comp_range, y=bics, mode="lines+markers", name="BIC", line={"color": "#2563eb"}), row=1, col=1)
        fig.add_trace(go.Scatter(x=comp_range, y=aics, mode="lines+markers", name="AIC", line={"color": "#ea580c"}), row=1, col=1)
        fig.add_vline(x=best_n, line_dash="dash", line_color="#16a34a", row=1, col=1)
        fig.update_xaxes(title_text="Components", row=1, col=1)

        self._add_grouped_scatter(
            fig,
            proj,
            labels,
            row=1,
            col=2,
            use_3d=False,
            hover_text=hover_text,
            entity_meta_df=entity_meta_df,
            color_by=color_by,
        )

        # 2D density & confidence ellipses fitted directly on the 2D projection
        gmm2 = GaussianMixture(n_components=best_n, covariance_type="full", reg_covar=1e-4, random_state=42).fit(proj)
        t_grid = np.linspace(0.0, 2.0 * np.pi, 80)
        for cid in range(best_n):
            vals, vecs = np.linalg.eigh(gmm2.covariances_[cid])
            order = np.argsort(-vals)
            vals, vecs = np.maximum(vals[order], 1e-6), vecs[:, order]
            radii = 2.0 * np.sqrt(vals)
            xe = gmm2.means_[cid, 0] + radii[0] * np.cos(t_grid) * vecs[0, 0] + radii[1] * np.sin(t_grid) * vecs[0, 1]
            ye = gmm2.means_[cid, 1] + radii[0] * np.cos(t_grid) * vecs[1, 0] + radii[1] * np.sin(t_grid) * vecs[1, 1]
            fig.add_trace(
                go.Scatter(
                    x=xe,
                    y=ye,
                    mode="lines",
                    line={"color": _palette_color(cid), "width": 2, "dash": "dot"},
                    showlegend=False,
                ),
                row=1,
                col=2,
            )

        x0, x1 = float(proj[:, 0].min()) - 0.5, float(proj[:, 0].max()) + 0.5
        y0, y1 = float(proj[:, 1].min()) - 0.5, float(proj[:, 1].max()) + 0.5
        xs = np.linspace(x0, x1, 45)
        ys = np.linspace(y0, y1, 45)
        gx, gy = np.meshgrid(xs, ys)
        density = np.exp(gmm2.score_samples(np.c_[gx.ravel(), gy.ravel()])).reshape(gx.shape)
        fig.add_trace(go.Heatmap(x=xs, y=ys, z=density, colorscale="Viridis", showscale=True, name="Density"), row=1, col=3)
        fig.add_trace(
            go.Scatter(x=proj[:, 0], y=proj[:, 1], mode="markers", marker={"size": 4, "color": "white", "opacity": 0.45}, showlegend=False),
            row=1,
            col=3,
        )
        fig.update_layout(height=460, title_text=f"Gaussian Mixture Model (best K={best_n} via BIC, cov={cov})", template=PLOT_TEMPLATE)
        return fig, f"GMM best_n={best_n} (BIC={min(bics):.1f}, cov={cov})"


class HierarchicalAnalysis(AnalysisBase):
    """Agglomerative dendrogram + cluster profile heatmap + horizontal silhouette plot."""

    name = "Hierarchical Clustering"

    def __init__(self, *, default_enabled: bool = False):
        super().__init__(default_enabled=default_enabled)
        if IPYWIDGETS_AVAILABLE:
            self.option_widgets = {
                "n_clusters": widgets.BoundedIntText(value=4, min=2, max=20, description="n clusters:", layout={"width": "165px"}),
                "linkage_method": widgets.Dropdown(options=["ward", "complete", "average", "single"], value="ward", description="Linkage:", layout={"width": "185px"}),
                "max_dendrogram_leaves": widgets.BoundedIntText(value=50, min=10, max=150, description="Dendro leaves:", layout={"width": "185px"}),
            }
        else:
            self.option_widgets = {"n_clusters": 4, "linkage_method": "ward", "max_dendrogram_leaves": 50}

    def run(
        self,
        data: np.ndarray,
        feature_names: Sequence[str],
        options: Mapping[str, Any],
        *,
        entity_meta_df: Optional[pd.DataFrame] = None,
        color_by: str = "cluster",
    ) -> Tuple[go.Figure, str]:
        guard_msg = self._guard(data, min_samples=4, min_features=2)
        if guard_msg:
            return _build_empty_figure(self.name, guard_msg), guard_msg

        method = str(options.get("linkage_method", "ward"))
        n_clusters = min(max(2, int(options.get("n_clusters", 4))), data.shape[0] - 1)
        max_leaves = max(10, int(options.get("max_dendrogram_leaves", 50)))

        labels = AgglomerativeClustering(n_clusters=n_clusters, linkage=method).fit_predict(data)
        sil_vals = silhouette_samples(data, labels) if len(set(labels.tolist())) > 1 else np.zeros(len(data))
        overall_sil = float(silhouette_score(data, labels)) if len(set(labels.tolist())) > 1 else 0.0

        fig = make_subplots(
            rows=1,
            cols=3,
            subplot_titles=(f"Dendrogram ({method})", "Cluster Mean Profile (top 20 dims)", "Silhouette Plot"),
            specs=[[{"type": "scatter"}, {"type": "heatmap"}, {"type": "bar"}]],
        )

        sub = (
            data
            if len(data) <= max_leaves
            else data[np.random.default_rng(42).choice(len(data), max_leaves, replace=False)]
        )
        dend = dendrogram(linkage(sub, method=method), no_plot=True)
        for xs, ys in zip(dend["icoord"], dend["dcoord"]):
            fig.add_trace(
                go.Scatter(x=xs, y=ys, mode="lines", line={"color": "#2563eb", "width": 1.1}, showlegend=False),
                row=1,
                col=1,
            )
        fig.update_xaxes(title_text="Leaves", showticklabels=False, row=1, col=1)
        fig.update_yaxes(title_text="Distance", row=1, col=1)

        safe_names = [str(feature_names[i]) if i < len(feature_names) else f"d{i}" for i in range(data.shape[1])]
        df_tmp = pd.DataFrame(data, columns=safe_names)
        df_tmp["_cluster"] = labels
        keep_cols = safe_names[:20]
        cm = df_tmp.groupby("_cluster", sort=True)[keep_cols].mean()
        fig.add_trace(
            go.Heatmap(
                z=cm.to_numpy(dtype=np.float64),
                x=list(cm.columns),
                y=[f"Cluster {i}" for i in cm.index.tolist()],
                colorscale="RdBu",
                zmid=0.0,
                showscale=True,
                colorbar={"len": 0.7, "x": 0.64},
            ),
            row=1,
            col=2,
        )

        y_lower = 0
        for cid in sorted(set(int(x) for x in labels.tolist())):
            sil_cid = np.sort(sil_vals[labels == cid])
            size = len(sil_cid)
            fig.add_trace(
                go.Bar(
                    x=sil_cid.tolist(),
                    y=list(range(y_lower, y_lower + size)),
                    orientation="h",
                    name=f"Cluster {cid}",
                    marker_color=_palette_color(cid),
                ),
                row=1,
                col=3,
            )
            y_lower += size + 2
        fig.add_vline(x=overall_sil, line_dash="dash", line_color="#dc2626", row=1, col=3)
        fig.update_xaxes(title_text="Silhouette coeff", row=1, col=3)
        fig.update_layout(height=460, title_text=f"Hierarchical Clustering (n={n_clusters}, {method}, sil={overall_sil:.3f})", barmode="overlay", template=PLOT_TEMPLATE)
        return fig, f"Hierarchical n={n_clusters}, linkage={method}, silhouette={overall_sil:.3f}"


class TSNEAnalysis(AnalysisBase):
    """Non-linear t-SNE 2D manifold projection colored by K-Means cluster or metadata."""

    name = "t-SNE Manifold"

    def __init__(self, *, default_enabled: bool = False):
        super().__init__(default_enabled=default_enabled)
        if IPYWIDGETS_AVAILABLE:
            self.option_widgets = {
                "perplexity": widgets.BoundedIntText(value=20, min=3, max=50, description="Perplexity:", layout={"width": "170px"}),
                "n_clusters": widgets.BoundedIntText(value=4, min=2, max=15, description="K overlay:", layout={"width": "165px"}),
            }
        else:
            self.option_widgets = {"perplexity": 20, "n_clusters": 4}

    def run(
        self,
        data: np.ndarray,
        feature_names: Sequence[str],
        options: Mapping[str, Any],
        *,
        entity_meta_df: Optional[pd.DataFrame] = None,
        color_by: str = "cluster",
    ) -> Tuple[go.Figure, str]:
        guard_msg = self._guard(data, min_samples=6, min_features=2)
        if guard_msg:
            return _build_empty_figure(self.name, guard_msg), guard_msg

        perp = min(max(2, int(options.get("perplexity", 20))), max(2, len(data) - 2))
        n_clusters = min(max(2, int(options.get("n_clusters", 4))), len(data) - 1)
        pre_data = _safe_pca_projection(data, min(20, data.shape[1])) if data.shape[1] > 25 else data
        emb = TSNE(n_components=2, perplexity=perp, random_state=42, init="pca", learning_rate="auto").fit_transform(pre_data)
        labels = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit_predict(pre_data)
        hover_text = _format_hover_labels(entity_meta_df, len(data))

        fig = make_subplots(rows=1, cols=1, subplot_titles=(f"t-SNE 2D Projection (perplexity={perp}, color={color_by})",))
        self._add_grouped_scatter(
            fig,
            emb,
            labels,
            row=1,
            col=1,
            use_3d=False,
            hover_text=hover_text,
            entity_meta_df=entity_meta_df,
            color_by=color_by,
        )
        fig.update_xaxes(title_text="t-SNE 1")
        fig.update_yaxes(title_text="t-SNE 2")
        fig.update_layout(height=460, title_text=f"t-SNE Non-Linear Manifold (n={len(data)})", template=PLOT_TEMPLATE)
        return fig, f"t-SNE perplexity={perp}, samples={len(data)}"


def build_default_unsupervised_analyses() -> List[AnalysisBase]:
    """Instantiate the default pluggable unsupervised analysis suite."""
    return [
        KMeansAnalysis(default_enabled=True),
        PCAAnalysis(default_enabled=True),
        DBSCANAnalysis(default_enabled=False),
        HDBSCANAnalysis(default_enabled=False),
        GMMAnalysis(default_enabled=False),
        HierarchicalAnalysis(default_enabled=False),
        TSNEAnalysis(default_enabled=False),
    ]


# ---------------------------------------------------------------------------
# 2. Tier 1 Micro-Slice Plotly Figure Builders (Numerai Forum & Kaggle EDA)
# ---------------------------------------------------------------------------

def build_hygiene_overview_figure(
    hygiene: Mapping[str, Any],
    *,
    boundary_era: Optional[int] = None,
) -> go.Figure:
    """Build a 2x2 interactive Plotly dashboard for Era Sizes, Group Missingness, 0..4 Bins, and Target/Country Balance."""
    era_sizes_df = hygiene.get("era_sizes_df", pd.DataFrame())
    missing_df = hygiene.get("missing_by_era_group_df", pd.DataFrame())
    bin_df = hygiene.get("bin_distribution_df", pd.DataFrame())
    target_df = hygiene.get("target_distribution_df", pd.DataFrame())
    country_df = hygiene.get("country_distribution_df", pd.DataFrame())
    headline = hygiene.get("headline", {})

    if era_sizes_df is None or era_sizes_df.empty:
        return _build_empty_figure("Overview & Data Hygiene", "No rows match the current micro-slice filters.")

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Era Sizes Over Time (Rows per Era)",
            "Missingness (%) by Era × Feature Group",
            "Classic Feature Bin Balance (0..4) & Target Distribution",
            "Top Countries in Slice (feature_country)",
        ),
        vertical_spacing=0.16,
        horizontal_spacing=0.10,
    )

    if "split" in era_sizes_df.columns:
        split_colors = {"train": "#2563eb", "validation": "#10b981"}
        for s_name, grp in era_sizes_df.groupby("split", sort=True):
            fig.add_trace(
                go.Scatter(
                    x=grp["era"].tolist(),
                    y=grp["rows"].tolist(),
                    mode="lines+markers",
                    name=f"{s_name} rows/era",
                    text=grp["date"].tolist() if "date" in grp.columns else None,
                    line={"color": split_colors.get(str(s_name), "#6366f1"), "width": 2},
                    marker={"size": 4},
                ),
                row=1,
                col=1,
            )
    else:
        fig.add_trace(
            go.Scatter(
                x=era_sizes_df["era"].tolist(),
                y=era_sizes_df["rows"].tolist(),
                mode="lines+markers",
                name="rows/era",
                line={"color": "#2563eb", "width": 2},
            ),
            row=1,
            col=1,
        )
    if boundary_era is not None and era_sizes_df["era"].min() < boundary_era <= era_sizes_df["era"].max():
        fig.add_vline(x=boundary_era, line_dash="dash", line_color="#dc2626", row=1, col=1)
    fig.update_xaxes(title_text="Era", row=1, col=1)
    fig.update_yaxes(title_text="Rows", row=1, col=1)

    if missing_df is not None and not missing_df.empty:
        fig.add_trace(
            go.Heatmap(
                z=missing_df.T.to_numpy(dtype=np.float64),
                x=missing_df.index.astype(str).tolist(),
                y=list(missing_df.columns),
                colorscale="YlOrRd",
                zmin=0.0,
                zmax=max(5.0, float(np.nanmax(missing_df.to_numpy(dtype=np.float64)))),
                colorbar={"title": "Missing %", "len": 0.42, "y": 0.80},
            ),
            row=1,
            col=2,
        )
    fig.update_xaxes(title_text="Era", row=1, col=2)

    if bin_df is not None and not bin_df.empty and int(bin_df["count"].sum()) > 0:
        fig.add_trace(
            go.Bar(
                x=[f"Bin {b}" for b in bin_df["bin"].tolist()],
                y=bin_df["pct"].tolist(),
                name="Feature Bins %",
                marker_color="#3b82f6",
                opacity=0.85,
            ),
            row=2,
            col=1,
        )
    if target_df is not None and not target_df.empty:
        fig.add_trace(
            go.Bar(
                x=[f"T={v:g}" for v in target_df["target_value"].tolist()],
                y=target_df["pct"].tolist(),
                name="Target Values %",
                marker_color="#10b981",
                opacity=0.85,
            ),
            row=2,
            col=1,
        )
    fig.update_yaxes(title_text="Share (%)", row=2, col=1)

    if country_df is not None and not country_df.empty:
        top_c = country_df.head(15)
        fig.add_trace(
            go.Bar(
                x=top_c["country"].tolist(),
                y=top_c["pct"].tolist(),
                name="Country Share %",
                marker_color="#7c3aed",
                text=[f"{v:.1f}%" for v in top_c["pct"].tolist()],
                textposition="outside",
            ),
            row=2,
            col=2,
        )
    fig.update_xaxes(title_text="Country", row=2, col=2)
    fig.update_yaxes(title_text="Share (%)", row=2, col=2)

    subtitle = (
        f"Overview & Hygiene — {headline.get('n_rows', 0):,} rows · {headline.get('n_eras', 0)} eras · "
        f"{headline.get('n_features', 0)} feats ({headline.get('n_int8_features', 0)} int8 / "
        f"{headline.get('n_float_features', 0)} float) · feat missing={headline.get('feature_missing_pct', 0):.2f}%"
    )
    fig.update_layout(height=700, title_text=subtitle, template=PLOT_TEMPLATE, showlegend=True)
    return fig


def build_feature_signal_figure(
    signal_diag: Mapping[str, Any],
    *,
    highlighted_features: Optional[Sequence[str]] = None,
    top_n: int = 12,
    rolling_window: int = 8,
) -> go.Figure:
    """Build a 2x2 Numerai feature-target diagnostic: Top +/- CORR, Mean vs Sharpe quadrant, Cumulative CORR, and Drawdown."""
    summary_df = signal_diag.get("summary_df", pd.DataFrame())
    per_era_df = signal_diag.get("per_era_corr_df", pd.DataFrame())
    if summary_df is None or summary_df.empty or per_era_df is None or per_era_df.empty:
        return _build_empty_figure("Feature-Target Signal & Regimes", "Insufficient rows or non-null targets for correlation diagnostics.")

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            f"Top {top_n} Features by |Mean Per-Era CORR|",
            "Signal Quality: Mean CORR vs. Era Sharpe (color=Group)",
            "Cumulative Per-Era CORR (Selected / Top Features)",
            f"Rolling {rolling_window}-Era CORR & Regime Flips",
        ),
        vertical_spacing=0.16,
        horizontal_spacing=0.10,
    )

    top_df = summary_df.head(max(3, int(top_n))).sort_values("mean_corr", ascending=True, kind="stable")
    bar_colors = ["#10b981" if v >= 0.0 else "#ef4444" for v in top_df["mean_corr"].tolist()]
    fig.add_trace(
        go.Bar(
            x=top_df["mean_corr"].tolist(),
            y=top_df["feature"].tolist(),
            orientation="h",
            marker_color=bar_colors,
            name="Mean CORR",
            text=[f"{v:+.4f} (SR {sr:.2f})" for v, sr in zip(top_df["mean_corr"].tolist(), top_df["sharpe"].tolist())],
            textposition="auto",
        ),
        row=1,
        col=1,
    )
    fig.add_vline(x=0.0, line_color="#0f172a", line_width=1, row=1, col=1)
    fig.update_xaxes(title_text="Mean Per-Era CORR", row=1, col=1)

    for idx_g, (grp_name, grp_df) in enumerate(summary_df.groupby("group", sort=True)):
        fig.add_trace(
            go.Scatter(
                x=grp_df["mean_corr"].tolist(),
                y=grp_df["sharpe"].tolist(),
                mode="markers",
                name=str(grp_name),
                text=[
                    f"{f} | group={g} | mean={mc:+.4f} | SR={sr:.2f} | LoSR={lsr:.2f} | DD={dd:.3f}"
                    for f, g, mc, sr, lsr, dd in zip(
                        grp_df["feature"].tolist(),
                        grp_df["group"].tolist(),
                        grp_df["mean_corr"].tolist(),
                        grp_df["sharpe"].tolist(),
                        grp_df["lo_sharpe"].tolist(),
                        grp_df["max_drawdown"].tolist(),
                    )
                ],
                hoverinfo="text",
                marker={"size": 8, "color": _palette_color(idx_g), "opacity": 0.85},
            ),
            row=1,
            col=2,
        )
    fig.add_hline(y=0.0, line_dash="dot", line_color="#64748b", row=1, col=2)
    fig.add_vline(x=0.0, line_dash="dot", line_color="#64748b", row=1, col=2)
    fig.update_xaxes(title_text="Mean Per-Era CORR", row=1, col=2)
    fig.update_yaxes(title_text="Era CORR Sharpe", row=1, col=2)

    # Choose tracked features: catalogue/highlighted features first, else top 5 by |mean_corr|
    chosen_track = [f for f in (highlighted_features or ()) if f in per_era_df.columns]
    if not chosen_track:
        chosen_track = summary_df["feature"].head(5).tolist()
    chosen_track = chosen_track[:6]

    era_x = per_era_df.index.tolist()
    eff_win = max(2, min(int(rolling_window), max(2, len(era_x) // 2)))
    for idx_f, feat_name in enumerate(chosen_track):
        s = per_era_df[feat_name].fillna(0.0)
        cum_s = s.cumsum()
        roll_s = s.rolling(window=eff_win, min_periods=1).mean()
        col_hex = _palette_color(idx_f)
        fig.add_trace(
            go.Scatter(x=era_x, y=cum_s.tolist(), mode="lines", name=f"Cum: {feat_name}", line={"color": col_hex, "width": 2}),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(x=era_x, y=roll_s.tolist(), mode="lines", name=f"Roll: {feat_name}", line={"color": col_hex, "width": 1.8}, showlegend=False),
            row=2,
            col=2,
        )
    fig.add_hline(y=0.0, line_dash="dash", line_color="#0f172a", row=2, col=1)
    fig.add_hline(y=0.0, line_dash="dash", line_color="#0f172a", row=2, col=2)
    fig.update_xaxes(title_text="Era", row=2, col=1)
    fig.update_yaxes(title_text="Cumulative CORR", row=2, col=1)
    fig.update_xaxes(title_text="Era", row=2, col=2)
    fig.update_yaxes(title_text=f"Rolling {eff_win}-Era CORR", row=2, col=2)

    fig.update_layout(height=740, title_text="Feature-Target Signal Stability, Sharpe & Regime Flips", template=PLOT_TEMPLATE)
    return fig


def build_multi_target_figure(mt_diag: Mapping[str, Any]) -> go.Figure:
    """Build multi-target correlation heatmap, target nullness by era, and benchmark cumulative CORR & drawdown."""
    corr_mat = mt_diag.get("target_corr_matrix", pd.DataFrame())
    null_by_era = mt_diag.get("target_null_by_era", pd.DataFrame())
    bench_era = mt_diag.get("benchmark_era_corrs", pd.DataFrame())

    if corr_mat is None or corr_mat.empty:
        return _build_empty_figure("Multi-Target & Benchmark Analysis", "No target columns available in current slice.")

    has_bench = bench_era is not None and not bench_era.empty
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Cross-Target Correlation Matrix",
            "Target Nullness (%) Across Eras",
            "Benchmark Cumulative CORR (Validation)" if has_bench else "Target Mean Correlation with Primary Target",
            "Benchmark Per-Era Drawdown (Validation)" if has_bench else "Target Availability Summary",
        ),
        vertical_spacing=0.18,
        horizontal_spacing=0.12,
    )

    fig.add_trace(
        go.Heatmap(
            z=corr_mat.to_numpy(dtype=np.float64),
            x=list(corr_mat.columns),
            y=list(corr_mat.index),
            colorscale="RdBu",
            zmid=0.0,
            zmin=-1.0,
            zmax=1.0,
            colorbar={"title": "Corr", "len": 0.42, "y": 0.80, "x": 0.45},
        ),
        row=1,
        col=1,
    )

    if null_by_era is not None and not null_by_era.empty:
        fig.add_trace(
            go.Heatmap(
                z=null_by_era.T.to_numpy(dtype=np.float64),
                x=null_by_era.index.astype(str).tolist(),
                y=list(null_by_era.columns),
                colorscale="YlOrRd",
                zmin=0.0,
                zmax=100.0,
                colorbar={"title": "Null %", "len": 0.42, "y": 0.80},
            ),
            row=1,
            col=2,
        )

    if has_bench:
        era_x = bench_era.index.tolist()
        for idx_b, col_b in enumerate(bench_era.columns):
            s = bench_era[col_b].fillna(0.0)
            cum_s = s.cumsum()
            dd = compute_drawdown_and_tuw(s, is_returns=True)["drawdown_series"]
            label = str(col_b).replace("benchmark_", "")
            c_hex = _palette_color(idx_b)
            fig.add_trace(
                go.Scatter(x=era_x, y=cum_s.tolist(), mode="lines", name=f"{label} Cum CORR", line={"color": c_hex, "width": 2.2}),
                row=2,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=era_x,
                    y=(-dd).tolist(),
                    mode="lines",
                    fill="tozeroy",
                    name=f"{label} Drawdown",
                    line={"color": c_hex, "width": 1.6},
                ),
                row=2,
                col=2,
            )
        fig.update_xaxes(title_text="Validation Era", row=2, col=1)
        fig.update_yaxes(title_text="Cumulative CORR", row=2, col=1)
        fig.update_xaxes(title_text="Validation Era", row=2, col=2)
        fig.update_yaxes(title_text="Drawdown (CORR pts)", row=2, col=2)
    else:
        primary_col = corr_mat.columns[0]
        p_corrs = corr_mat[primary_col].sort_values(ascending=True)
        fig.add_trace(
            go.Bar(x=p_corrs.to_numpy(dtype=np.float64), y=list(p_corrs.index), orientation="h", marker_color="#2563eb", name="Corr w/ Primary"),
            row=2,
            col=1,
        )
        if null_by_era is not None and not null_by_era.empty:
            non_null_pct = (100.0 - null_by_era.mean(axis=0)).sort_values(ascending=True)
            fig.add_trace(
                go.Bar(x=non_null_pct.to_numpy(dtype=np.float64), y=list(non_null_pct.index), orientation="h", marker_color="#10b981", name="Coverage %"),
                row=2,
                col=2,
            )

    fig.update_layout(height=760, title_text="Unity v6.0 Multi-Target Structure & Benchmark Overlay", template=PLOT_TEMPLATE)
    return fig


def build_ticker_extraction_figure(
    ticker_res: Mapping[str, Any],
    *,
    ticker: str,
    raw_features: Sequence[str],
    target_col: str = "target",
    era_col: str = "era",
) -> go.Figure:
    """Build Before vs. After `NumeraiExtractions` plots + Lag-k ACF/PACF for a single or catalogued ticker."""
    raw_df = ticker_res.get("ticker_raw_df", pd.DataFrame())
    ext_df = ticker_res.get("ticker_extracted_df", pd.DataFrame())
    derived_cols = list(ticker_res.get("derived_cols", ()))
    acf_df = ticker_res.get("acf_df", pd.DataFrame())
    summary = ticker_res.get("extractor_summary", {})

    if raw_df is None or raw_df.empty:
        return _build_empty_figure("Ticker & Extraction Inspector", f"No observations found for ticker {ticker!r} in the current slice.")

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            f"Raw Features Over Eras — {ticker or 'Slice Mean'}",
            "After Production `NumeraiExtractions` (Derived Features)",
            f"Target Trajectory (`{target_col}`)",
            "Temporal Autocorrelation (ACF & PACF across Eras)",
        ),
        vertical_spacing=0.16,
        horizontal_spacing=0.10,
    )

    eras_x = raw_df[era_col].tolist() if era_col in raw_df.columns else list(range(len(raw_df)))
    for idx_f, col in enumerate([c for c in raw_features if c in raw_df.columns][:5]):
        fig.add_trace(
            go.Scatter(x=eras_x, y=raw_df[col].tolist(), mode="lines+markers", name=col, line={"color": _palette_color(idx_f), "width": 1.8}, marker={"size": 4}),
            row=1,
            col=1,
        )
    fig.update_xaxes(title_text="Era", row=1, col=1)
    fig.update_yaxes(title_text="Raw Value", row=1, col=1)

    ext_eras_x = ext_df[era_col].tolist() if (ext_df is not None and era_col in ext_df.columns) else eras_x
    plot_derived = [c for c in derived_cols if ext_df is not None and c in ext_df.columns][:6]
    if not plot_derived and ext_df is not None:
        plot_derived = [c for c in ext_df.columns if c != era_col][:5]
    for idx_d, col in enumerate(plot_derived):
        fig.add_trace(
            go.Scatter(x=ext_eras_x, y=ext_df[col].tolist(), mode="lines+markers", name=col, line={"color": _palette_color(idx_d + 2), "width": 1.8}, marker={"size": 4}),
            row=1,
            col=2,
        )
    fig.update_xaxes(title_text="Era", row=1, col=2)
    fig.update_yaxes(title_text="Extracted Value (0..4 bins)", row=1, col=2)

    if target_col in raw_df.columns:
        t_vals = pd.to_numeric(raw_df[target_col], errors="coerce").to_numpy(dtype=np.float64)
        fig.add_trace(
            go.Scatter(x=eras_x, y=t_vals.tolist(), mode="lines+markers", name=target_col, line={"color": "#0f766e", "width": 2.0}),
            row=2,
            col=1,
        )
        fig.add_hline(y=0.5, line_dash="dash", line_color="#64748b", row=2, col=1)
    fig.update_xaxes(title_text="Era", row=2, col=1)
    fig.update_yaxes(title_text="Target", row=2, col=1)

    if acf_df is not None and not acf_df.empty:
        for idx_s, (s_name, grp) in enumerate(acf_df.groupby("series", sort=True)):
            c_hex = _palette_color(idx_s)
            fig.add_trace(
                go.Bar(x=grp["lag"].tolist(), y=grp["acf"].tolist(), name=f"{s_name} ACF", marker_color=c_hex, opacity=0.75),
                row=2,
                col=2,
            )
            fig.add_trace(
                go.Scatter(x=grp["lag"].tolist(), y=grp["pacf"].tolist(), mode="lines+markers", name=f"{s_name} PACF", line={"color": c_hex, "dash": "dot"}),
                row=2,
                col=2,
            )
    fig.add_hline(y=0.0, line_color="#0f172a", line_width=1, row=2, col=2)
    fig.update_xaxes(title_text="Lag (Eras)", row=2, col=2)
    fig.update_yaxes(title_text="ACF / PACF", row=2, col=2)

    title_txt = (
        f"Ticker & `NumeraiExtractions` Live Preview — {ticker or 'Aggregate'} "
        f"(in={summary.get('n_input_features', 0)} -> out={summary.get('n_output_features', 0)}, "
        f"derived={summary.get('n_derived_features', 0)})"
    )
    fig.update_layout(height=720, title_text=title_txt, template=PLOT_TEMPLATE)
    return fig


def build_group_collinearity_drift_figure(group_diag: Mapping[str, Any]) -> go.Figure:
    """Build Feature-Group Signal Bar, ONC-Ordered Collinearity Heatmap, and Distribution Drift Volcano Plot."""
    group_df = group_diag.get("group_summary_df", pd.DataFrame())
    corr_mat = group_diag.get("corr_matrix_df", pd.DataFrame())
    drift_df = group_diag.get("drift_df", pd.DataFrame())
    drift_label = str(group_diag.get("drift_label", "Early vs. Late"))

    if (group_df is None or group_df.empty) and (corr_mat is None or corr_mat.empty):
        return _build_empty_figure("Feature Groups, Collinearity & Drift", "Not enough features in the slice.")

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Feature Group Signal: Mean |CORR| & Mean |Sharpe|",
            "Feature-to-Feature Collinearity (ONC-Clustered Order)",
            f"Distribution Drift ({drift_label}): KS Stat vs. Std Ratio",
            f"Top Drifting Features ({drift_label} — KS Statistic)",
        ),
        vertical_spacing=0.18,
        horizontal_spacing=0.12,
    )

    if group_df is not None and not group_df.empty:
        fig.add_trace(
            go.Bar(x=group_df["group"].tolist(), y=group_df["mean_abs_corr"].tolist(), name="Mean |CORR|", marker_color="#2563eb"),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Bar(x=group_df["group"].tolist(), y=(group_df["mean_abs_sharpe"] * 0.05).tolist(), name="Mean |Sharpe| ×0.05", marker_color="#10b981"),
            row=1,
            col=1,
        )
    fig.update_xaxes(title_text="Feature Group", row=1, col=1)

    if corr_mat is not None and not corr_mat.empty:
        fig.add_trace(
            go.Heatmap(
                z=corr_mat.to_numpy(dtype=np.float64),
                x=list(corr_mat.columns),
                y=list(corr_mat.index),
                colorscale="RdBu",
                zmid=0.0,
                zmin=-1.0,
                zmax=1.0,
                colorbar={"title": "r", "len": 0.42, "y": 0.80},
            ),
            row=1,
            col=2,
        )

    if drift_df is not None and not drift_df.empty:
        for idx_g, (g_name, grp) in enumerate(drift_df.groupby("group", sort=True)):
            fig.add_trace(
                go.Scatter(
                    x=grp["std_ratio"].tolist(),
                    y=grp["ks_stat"].tolist(),
                    mode="markers",
                    name=str(g_name),
                    text=[
                        f"{f} ({g}) | KS={ks:.4f} | W={w:.4f} | std_ratio={sr:.3f} | Δmiss={dm:+.2f}%"
                        for f, g, ks, w, sr, dm in zip(
                            grp["feature"].tolist(),
                            grp["group"].tolist(),
                            grp["ks_stat"].tolist(),
                            grp["wasserstein"].tolist(),
                            grp["std_ratio"].tolist(),
                            grp["missing_delta_pct"].tolist(),
                        )
                    ],
                    hoverinfo="text",
                    marker={"size": 7, "color": _palette_color(idx_g), "opacity": 0.82},
                ),
                row=2,
                col=1,
            )
        fig.add_vline(x=1.0, line_dash="dash", line_color="#64748b", row=2, col=1)
        fig.update_xaxes(title_text="Std Ratio (Late / Early)", row=2, col=1)
        fig.update_yaxes(title_text="KS Statistic", row=2, col=1)

        top_drift = drift_df.head(15).sort_values("ks_stat", ascending=True, kind="stable")
        fig.add_trace(
            go.Bar(
                x=top_drift["ks_stat"].tolist(),
                y=top_drift["feature"].tolist(),
                orientation="h",
                marker_color="#f59e0b",
                name="Top KS Drift",
                showlegend=False,
            ),
            row=2,
            col=2,
        )
        fig.update_xaxes(title_text="KS Statistic", row=2, col=2)

    fig.update_layout(height=760, title_text=f"Feature Groups, ONC Collinearity & Non-Stationarity ({drift_label})", template=PLOT_TEMPLATE)
    return fig


# ---------------------------------------------------------------------------
# 3. Tier 2 Macro-Scale Dashboard Figures & Standalone HTML Export
# ---------------------------------------------------------------------------

def build_macro_universe_figure(macro_results: Mapping[str, Any]) -> go.Figure:
    """Plot full-history universe scale: Rows/Era, Ticker Turnover, Country HHI Concentration, and Missingness."""
    era_df = macro_results.get("era_summary_df", pd.DataFrame())
    if era_df is None or era_df.empty:
        return _build_empty_figure("Macro Universe Evolution", "Run Tier 2 Macro Scan to populate full-history universe plots.")

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Full History: Rows per Era (Train vs. Validation)",
            "Era-to-Era Ticker Turnover (Jaccard Churn)",
            "Geographic Concentration (Country HHI — lower = more global)",
            "Feature Missingness (%) Across All Eras",
        ),
        vertical_spacing=0.16,
        horizontal_spacing=0.10,
    )
    split_colors = {"train": "#2563eb", "validation": "#10b981"}
    for s_name, grp in era_df.groupby("split", sort=True):
        c_hex = split_colors.get(str(s_name), "#6366f1")
        x_vals = grp["era"].tolist()
        dates = grp["date"].tolist() if "date" in grp.columns else None
        fig.add_trace(
            go.Scatter(x=x_vals, y=grp["rows"].tolist(), mode="lines", name=f"{s_name} rows", text=dates, line={"color": c_hex, "width": 2}),
            row=1,
            col=1,
        )
        if "ticker_turnover" in grp.columns:
            fig.add_trace(
                go.Scatter(x=x_vals, y=grp["ticker_turnover"].tolist(), mode="lines", name=f"{s_name} turnover", line={"color": c_hex, "width": 1.6}, showlegend=False),
                row=1,
                col=2,
            )
        if "country_hhi" in grp.columns:
            fig.add_trace(
                go.Scatter(x=x_vals, y=grp["country_hhi"].tolist(), mode="lines", name=f"{s_name} HHI", line={"color": c_hex, "width": 1.8}, showlegend=False),
                row=2,
                col=1,
            )
        if "feature_missing_pct" in grp.columns:
            fig.add_trace(
                go.Scatter(x=x_vals, y=grp["feature_missing_pct"].tolist(), mode="lines", name=f"{s_name} missing%", line={"color": c_hex, "width": 1.8}, showlegend=False),
                row=2,
                col=2,
            )

    fig.update_layout(height=680, title_text="Tier 2 Macro — Full-History Universe, Turnover & Sparsity", template=PLOT_TEMPLATE)
    return fig


def build_macro_feature_stability_figure(
    macro_results: Mapping[str, Any],
    *,
    selected_groups: Optional[Sequence[str]] = None,
    top_n: int = 15,
) -> go.Figure:
    """Plot Train vs. Validation CORR Stability Quadrant (regime-flip detector) + Top Consistent Features."""
    lb_df = macro_results.get("feature_leaderboard_df", pd.DataFrame())
    corr_df = macro_results.get("era_feature_corrs_df", pd.DataFrame())
    if lb_df is None or lb_df.empty:
        return _build_empty_figure("Macro Feature Stability", "Run Tier 2 Macro Scan to inspect full-feature Train vs. Validation stability.")

    plot_df = lb_df.copy()
    if selected_groups:
        plot_df = plot_df.loc[plot_df["group"].isin(list(selected_groups))].copy()
    if plot_df.empty:
        return _build_empty_figure("Macro Feature Stability", "No features match the selected group filter.")

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Train Mean CORR vs. Validation Mean CORR (Sign-Flip Detector)",
            f"Top {top_n} Features by |Lo-Adjusted Sharpe|",
            "Group-Level Consistency: Train vs. Val |CORR|",
            "Cumulative Per-Era CORR of Top 5 Most Consistent Features",
        ),
        vertical_spacing=0.17,
        horizontal_spacing=0.11,
    )

    has_both = plot_df["train_mean_corr"].notna().any() and plot_df["val_mean_corr"].notna().any()
    for idx_g, (g_name, grp) in enumerate(plot_df.groupby("group", sort=True)):
        x_col = "train_mean_corr" if has_both else "mean_corr"
        y_col = "val_mean_corr" if has_both else "lo_sharpe"
        fig.add_trace(
            go.Scatter(
                x=grp[x_col].tolist(),
                y=grp[y_col].tolist(),
                mode="markers",
                name=str(g_name),
                text=[
                    f"{f} ({g}) | Tr={tr:+.4f} | Va={va:+.4f} | LoSR={lsr:.2f} | flipped={fl}"
                    for f, g, tr, va, lsr, fl in zip(
                        grp["feature"].tolist(),
                        grp["group"].tolist(),
                        grp["train_mean_corr"].fillna(0.0).tolist(),
                        grp["val_mean_corr"].fillna(0.0).tolist(),
                        grp["lo_sharpe"].fillna(0.0).tolist(),
                        grp["sign_flipped"].tolist(),
                    )
                ],
                hoverinfo="text",
                marker={"size": 7, "color": _palette_color(idx_g), "opacity": 0.78},
            ),
            row=1,
            col=1,
        )
    fig.add_hline(y=0.0, line_dash="dash", line_color="#64748b", row=1, col=1)
    fig.add_vline(x=0.0, line_dash="dash", line_color="#64748b", row=1, col=1)
    fig.update_xaxes(title_text="Train Mean CORR" if has_both else "Mean CORR", row=1, col=1)
    fig.update_yaxes(title_text="Validation Mean CORR" if has_both else "Lo-Adjusted Sharpe", row=1, col=1)

    top_lo = (
        plot_df.assign(_abs_lo=plot_df["lo_sharpe"].abs())
        .sort_values("_abs_lo", ascending=False, kind="stable")
        .head(max(3, int(top_n)))
        .sort_values("lo_sharpe", ascending=True, kind="stable")
    )
    bar_cols = ["#10b981" if v >= 0.0 else "#ef4444" for v in top_lo["lo_sharpe"].tolist()]
    fig.add_trace(
        go.Bar(x=top_lo["lo_sharpe"].tolist(), y=top_lo["feature"].tolist(), orientation="h", marker_color=bar_cols, showlegend=False),
        row=1,
        col=2,
    )
    fig.update_xaxes(title_text="Lo (2002) Autocorrelation-Adjusted Sharpe", row=1, col=2)

    grp_agg = plot_df.groupby("group", sort=True).agg(
        train_abs=("train_mean_corr", _mean_abs_series),
        val_abs=("val_mean_corr", _mean_abs_series),
        all_abs=("abs_mean_corr", "mean"),
    ).reset_index()
    if has_both:
        fig.add_trace(go.Bar(x=grp_agg["group"].tolist(), y=grp_agg["train_abs"].tolist(), name="Train |CORR|", marker_color="#2563eb"), row=2, col=1)
        fig.add_trace(go.Bar(x=grp_agg["group"].tolist(), y=grp_agg["val_abs"].tolist(), name="Val |CORR|", marker_color="#10b981"), row=2, col=1)
    else:
        fig.add_trace(go.Bar(x=grp_agg["group"].tolist(), y=grp_agg["all_abs"].tolist(), name="Mean |CORR|", marker_color="#2563eb"), row=2, col=1)

    if corr_df is not None and not corr_df.empty:
        top5 = top_lo.tail(5)["feature"].tolist()
        for idx_f, f_name in enumerate(top5):
            if f_name in corr_df.columns:
                cum_vals = corr_df[f_name].fillna(0.0).cumsum()
                fig.add_trace(
                    go.Scatter(x=corr_df.index.tolist(), y=cum_vals.tolist(), mode="lines", name=f_name, line={"color": _palette_color(idx_f), "width": 2}),
                    row=2,
                    col=2,
                )
    fig.update_xaxes(title_text="Era", row=2, col=2)
    fig.update_yaxes(title_text="Cumulative CORR", row=2, col=2)
    fig.update_layout(height=760, title_text="Tier 2 Macro — Full-Feature Stability, Lo-Sharpe & Regime Decay", template=PLOT_TEMPLATE)
    return fig


def _mean_abs_series(series: pd.Series) -> float:
    """Top-level aggregation helper computing mean absolute finite value of a Series."""
    clean = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=np.float64)
    return float(np.mean(np.abs(clean))) if len(clean) else 0.0


def build_macro_regimes_and_drift_figure(macro_results: Mapping[str, Any]) -> go.Figure:
    """Plot full-history Market Regimes (PCA + Turbulence), Benchmark Regime Attribution, and Feature Drift Volcano."""
    reg_df = macro_results.get("era_regimes_df", pd.DataFrame())
    drift_df = macro_results.get("feature_drift_df", pd.DataFrame())
    target_mat = macro_results.get("target_corr_matrix_df", pd.DataFrame())

    if (reg_df is None or reg_df.empty) and (drift_df is None or drift_df.empty):
        return _build_empty_figure("Macro Regimes & Feature Drift", "Run Tier 2 Macro Scan to compute full-history regimes and drift.")

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Full-History Market Regimes (Era PC1 colored by Regime Cluster)",
            "Cross-Feature Turbulence Over Time",
            "Train vs. Validation Feature Drift Volcano (Cohen's d vs. Std Ratio)",
            "Full-Dataset Cross-Target Correlation Matrix",
        ),
        vertical_spacing=0.18,
        horizontal_spacing=0.12,
    )

    if reg_df is not None and not reg_df.empty and "regime_id" in reg_df.columns:
        for r_id, grp in reg_df.groupby("regime_id", sort=True):
            fig.add_trace(
                go.Scatter(
                    x=grp["era"].tolist(),
                    y=grp["pc1"].tolist(),
                    mode="markers",
                    name=f"Regime {int(r_id)}",
                    text=grp["date"].tolist() if "date" in grp.columns else None,
                    marker={"size": 6, "color": _palette_color(int(r_id)), "opacity": 0.85},
                ),
                row=1,
                col=1,
            )
        fig.add_trace(
            go.Scatter(
                x=reg_df["era"].tolist(),
                y=reg_df["feature_turbulence"].tolist(),
                mode="lines",
                name="Turbulence",
                line={"color": "#dc2626", "width": 1.8},
            ),
            row=1,
            col=2,
        )
        fig.update_xaxes(title_text="Era", row=1, col=1)
        fig.update_yaxes(title_text="Era Feature PC1", row=1, col=1)
        fig.update_xaxes(title_text="Era", row=1, col=2)
        fig.update_yaxes(title_text="Turbulence (RMS Z-norm)", row=1, col=2)

    if drift_df is not None and not drift_df.empty and drift_df["cohens_d"].notna().any():
        for idx_g, (g_name, grp) in enumerate(drift_df.groupby("group", sort=True)):
            fig.add_trace(
                go.Scatter(
                    x=grp["std_ratio"].tolist(),
                    y=grp["abs_cohens_d"].tolist(),
                    mode="markers",
                    name=f"Drift: {g_name}",
                    text=[
                        f"{f} ({g}) | d={d:+.3f} | std_ratio={sr:.3f} | Δmiss={dm:+.2f}%"
                        for f, g, d, sr, dm in zip(
                            grp["feature"].tolist(),
                            grp["group"].tolist(),
                            grp["cohens_d"].fillna(0.0).tolist(),
                            grp["std_ratio"].fillna(1.0).tolist(),
                            grp["missing_delta_pct"].fillna(0.0).tolist(),
                        )
                    ],
                    hoverinfo="text",
                    marker={"size": 6, "color": _palette_color(idx_g), "opacity": 0.78},
                    showlegend=False,
                ),
                row=2,
                col=1,
            )
        fig.add_vline(x=1.0, line_dash="dash", line_color="#64748b", row=2, col=1)
        fig.update_xaxes(title_text="Val / Train Std Ratio", row=2, col=1)
        fig.update_yaxes(title_text="|Cohen's d| Mean Shift", row=2, col=1)

    if target_mat is not None and not target_mat.empty:
        fig.add_trace(
            go.Heatmap(
                z=target_mat.to_numpy(dtype=np.float64),
                x=list(target_mat.columns),
                y=list(target_mat.index),
                colorscale="RdBu",
                zmid=0.0,
                zmin=-1.0,
                zmax=1.0,
                colorbar={"title": "r", "len": 0.40, "y": 0.20},
            ),
            row=2,
            col=2,
        )

    fig.update_layout(height=760, title_text="Tier 2 Macro — Market Regimes, Drift Volcano & 24-Target Matrix", template=PLOT_TEMPLATE)
    return fig


def export_macro_html_report(
    macro_results: Mapping[str, Any],
    output_path: Union[str, Path],
) -> Path:
    """Export all Tier 2 macro Plotly figures into one self-contained HTML dashboard for viewing in a secondary browser window."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    manifest = macro_results.get("manifest", {})
    figs = [
        ("1. Universe Evolution, Turnover & Sparsity", build_macro_universe_figure(macro_results)),
        ("2. Full-Feature Stability, Lo-Sharpe & Regime Decay", build_macro_feature_stability_figure(macro_results)),
        ("3. Market Regimes, Drift Volcano & Multi-Target Matrix", build_macro_regimes_and_drift_figure(macro_results)),
    ]

    sections_html: List[str] = []
    for idx_s, (heading, fig) in enumerate(figs):
        include_js = "cdn" if idx_s == 0 else False
        chart_html = fig.to_html(full_html=False, include_plotlyjs=include_js)
        sections_html.append(f"<section class='card'><h2>{heading}</h2>{chart_html}</section>")

    summary_line = (
        f"Profile: <b>{manifest.get('profile', {}).get('mode', 'auto')}</b> | "
        f"Split: <b>{manifest.get('split', 'both')}</b> | "
        f"Feature Set: <b>{manifest.get('feature_set', 'all')}</b> | "
        f"Rows: <b>{manifest.get('n_rows_processed', 0):,}</b> | "
        f"Eras: <b>{manifest.get('n_eras_processed', 0)}</b> | "
        f"Features: <b>{manifest.get('n_features_processed', 0)}</b> | "
        f"Elapsed: <b>{manifest.get('elapsed_s', 0)}s</b>"
    )

    page = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<title>Numerai v6.0 Unity — Tier 2 Macro EDA Dashboard</title>"
        "<style>"
        "body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#f8fafc;color:#0f172a;margin:0;padding:24px;}"
        ".header{background:#0f172a;color:#f8fafc;padding:20px 24px;border-radius:10px;margin-bottom:20px;}"
        ".card{background:#ffffff;border:1px solid #e2e8f0;border-radius:10px;padding:18px;margin-bottom:20px;box-shadow:0 1px 3px rgba(15,23,42,0.06);}"
        "h1{margin:0 0 8px 0;font-size:22px;} h2{margin:0 0 12px 0;font-size:17px;color:#1e293b;}"
        "</style></head><body>"
        f"<div class='header'><h1>Numerai v6.0 Unity — Tier 2 Macro EDA Dashboard</h1><div>{summary_line}</div></div>"
        + "\n".join(sections_html)
        + "</body></html>"
    )
    out_file.write_text(page, encoding="utf-8")
    return out_file


def build_adversarial_drift_figure(
    drift_payload: Mapping[str, Any],
    *,
    top_n: int = 15,
) -> go.Figure:
    """Build a 2-panel Plotly diagnostic for Adversarial Proxy-Labeling Drift (top features + era P(val) trajectory)."""
    top_df = drift_payload.get("top_drifting_features_df", pd.DataFrame())
    era_df = drift_payload.get("era_shift_df", pd.DataFrame())
    auc_val = float(drift_payload.get("adversarial_auc", float("nan")))
    severity = str(drift_payload.get("severity", "unknown"))

    if top_df is None or top_df.empty:
        return _build_empty_figure("Adversarial Proxy-Labeling Drift", "No adversarial drift data available.")

    plot_df = top_df.head(max(1, int(top_n))).sort_values("drift_importance", ascending=True, kind="stable")
    has_era = era_df is not None and not era_df.empty

    fig = make_subplots(
        rows=1,
        cols=2 if has_era else 1,
        subplot_titles=(
            (f"Top {len(plot_df)} Drifting Features (Importance %)", "Per-Era Mean P(Validation Regime)")
            if has_era
            else (f"Top {len(plot_df)} Drifting Features (Importance %)",)
        ),
    )
    bar_colors = ["#dc2626" if float(v) >= 0 else "#2563eb" for v in plot_df["mean_shift"].tolist()]
    fig.add_trace(
        go.Bar(
            x=plot_df["importance_share_pct"].tolist(),
            y=plot_df["feature"].astype(str).tolist(),
            orientation="h",
            marker_color=bar_colors,
            name="Drift Share %",
            text=[f"{v:.1f}%" for v in plot_df["importance_share_pct"].tolist()],
            textposition="outside",
        ),
        row=1,
        col=1,
    )
    fig.update_xaxes(title_text="Classifier Importance Share (%)", row=1, col=1)

    if has_era:
        for split_name, color_hex in (("train", "#2563eb"), ("validation", "#ea580c")):
            sub = era_df.loc[era_df["split"] == split_name]
            if not sub.empty:
                fig.add_trace(
                    go.Scatter(
                        x=sub["era"].tolist(),
                        y=sub["prob_val_regime"].tolist(),
                        mode="lines+markers",
                        name=split_name.title(),
                        line={"color": color_hex, "width": 2},
                        marker={"size": 4},
                    ),
                    row=1,
                    col=2,
                )
        fig.add_hline(y=0.5, line_dash="dash", line_color="#64748b", row=1, col=2)
        fig.update_xaxes(title_text="Era", row=1, col=2)
        fig.update_yaxes(title_text="Mean P(Validation)", range=[0.0, 1.0], row=1, col=2)

    auc_txt = f"{auc_val:.4f}" if np.isfinite(auc_val) else "n/a"
    fig.update_layout(
        height=460,
        title_text=f"Adversarial Proxy-Labeling Drift (ROC-AUC={auc_txt} | {severity})",
        template=PLOT_TEMPLATE,
    )
    return fig


def build_size_encoded_corr_heatmap(
    corr_df: pd.DataFrame,
    *,
    title: str = "Size-Encoded Correlation Matrix",
    max_size: float = 28.0,
) -> go.Figure:
    """Build a size-encoded correlation bubble heatmap that visually shrinks near-zero correlations."""
    if corr_df is None or corr_df.empty:
        return _build_empty_figure(title, "Empty correlation matrix.")

    labels_x = [str(c) for c in corr_df.columns]
    labels_y = [str(r) for r in corr_df.index]
    mat = corr_df.to_numpy(dtype=np.float64)

    xs: List[str] = []
    ys: List[str] = []
    vals: List[float] = []
    sizes: List[float] = []
    hover: List[str] = []
    scale = max(8.0, float(max_size))
    for r_idx, y_lbl in enumerate(labels_y):
        for c_idx, x_lbl in enumerate(labels_x):
            v = float(mat[r_idx, c_idx])
            if not np.isfinite(v):
                v = 0.0
            xs.append(x_lbl)
            ys.append(y_lbl)
            vals.append(v)
            sizes.append(max(2.0, abs(v) * scale))
            hover.append(f"{y_lbl} vs {x_lbl}: r={v:+.3f}")

    fig = go.Figure(
        data=[
            go.Scatter(
                x=xs,
                y=ys,
                mode="markers",
                text=hover,
                hoverinfo="text",
                marker={
                    "size": sizes,
                    "color": vals,
                    "colorscale": "RdBu",
                    "cmin": -1.0,
                    "cmax": 1.0,
                    "showscale": True,
                    "colorbar": {"title": "Corr (r)"},
                    "line": {"width": 0.5, "color": "#475569"},
                },
            )
        ]
    )
    fig.update_layout(
        title_text=title,
        height=max(420, 26 * len(labels_y) + 140),
        template=PLOT_TEMPLATE,
        xaxis={"tickangle": -45},
        yaxis={"autorange": "reversed"},
    )
    return fig
