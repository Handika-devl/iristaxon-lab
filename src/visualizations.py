"""
Interactive Plotly (dark transparent theme), Matplotlib (dark #0F172A, 150 DPI),
and dynamic Iris flower SVG generator for IrisTaxon Lab.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from matplotlib.colors import ListedColormap
from scipy.stats import norm
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree

from src.data_loader import (
    FEATURE_LABELS,
    OVERLAP_BOUNDS,
    SPECIES_COLORS,
    SPECIES_ORDER,
    SPECIES_SHORT,
)
from src.modeling import get_label_encoder

PLOTLY_FONT = dict(family="Plus Jakarta Sans, sans-serif", color="#E5E7EB", size=12)
GRID_COLOR = "rgba(255,255,255,0.08)"


def _apply_dark_plotly_layout(fig: go.Figure, height: int = 440, title: str = "") -> go.Figure:
    """Apply consistent Dark Botanical-Tech styling to any Plotly figure."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=PLOTLY_FONT,
        height=height,
        title=dict(text=title, font=dict(size=15, color="#F9FAFB")) if title else None,
        margin=dict(l=24, r=24, t=48 if title else 24, b=24),
        legend=dict(
            bgcolor="rgba(17, 24, 39, 0.65)",
            bordercolor="rgba(139, 92, 246, 0.25)",
            borderwidth=1,
        ),
    )
    fig.update_xaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    fig.update_yaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    return fig


def plot_3d_scatter(df: pd.DataFrame) -> go.Figure:
    """Interactive 3D scatter plot of petal_length, petal_width, and sepal_length."""
    fig = px.scatter_3d(
        df,
        x="petal_length",
        y="petal_width",
        z="sepal_length",
        color="species",
        color_discrete_map=SPECIES_COLORS,
        category_orders={"species": SPECIES_ORDER},
        hover_data=["sepal_width"],
        labels={
            "petal_length": "Petal Length (cm)",
            "petal_width": "Petal Width (cm)",
            "sepal_length": "Sepal Length (cm)",
            "sepal_width": "Sepal Width (cm)",
            "species": "Spesies",
        },
        opacity=0.88,
    )
    fig.update_traces(marker=dict(size=5.5, line=dict(width=0.6, color="#0B0F19")))
    _apply_dark_plotly_layout(fig, height=520, title="Eksplorasi Ruang Morfometrik 3D")
    fig.update_layout(
        scene=dict(
            xaxis=dict(backgroundcolor="rgba(15,23,42,0.45)", gridcolor=GRID_COLOR),
            yaxis=dict(backgroundcolor="rgba(15,23,42,0.45)", gridcolor=GRID_COLOR),
            zaxis=dict(backgroundcolor="rgba(15,23,42,0.45)", gridcolor=GRID_COLOR),
        )
    )
    return fig


def plot_correlation_heatmap(df: pd.DataFrame, cols: List[str]) -> go.Figure:
    """Pearson correlation heatmap highlighting extreme collinearity."""
    corr = df[cols].corr(method="pearson").round(4)
    labels = [FEATURE_LABELS.get(c, c).replace(" (cm)", "") for c in cols]
    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=labels,
            y=labels,
            colorscale=[[0.0, "#0F172A"], [0.5, "#312E81"], [1.0, "#8B5CF6"]],
            zmin=-1,
            zmax=1,
            text=np.round(corr.values, 3),
            texttemplate="%{text}",
            textfont=dict(size=11, color="#F9FAFB"),
            hovertemplate="%{x} vs %{y}<br>r = %{z:.4f}<extra></extra>",
        )
    )
    _apply_dark_plotly_layout(fig, height=460, title="Matriks Korelasi Pearson")
    return fig


def plot_violin_box(df: pd.DataFrame, feature: str) -> go.Figure:
    """Violin + inner Box plot comparing species distributions for a feature."""
    fig = px.violin(
        df,
        x="species",
        y=feature,
        color="species",
        box=True,
        points="all",
        color_discrete_map=SPECIES_COLORS,
        category_orders={"species": SPECIES_ORDER},
        labels={
            "species": "Spesies",
            feature: FEATURE_LABELS.get(feature, feature),
        },
    )
    fig.update_traces(meanline_visible=True, jitter=0.25, pointpos=-1.6, marker=dict(size=4.5, opacity=0.75))
    _apply_dark_plotly_layout(fig, height=440, title=f"Distribusi {FEATURE_LABELS.get(feature, feature)}")
    return fig


def plot_overlap_zone_scatter(df: pd.DataFrame) -> go.Figure:
    """2D scatter highlighting the Versicolor–Virginica overlap zone."""
    fig = px.scatter(
        df,
        x="petal_length",
        y="petal_width",
        color="species",
        color_discrete_map=SPECIES_COLORS,
        category_orders={"species": SPECIES_ORDER},
        hover_data=["sepal_length", "sepal_width"],
        labels={
            "petal_length": "Petal Length (cm)",
            "petal_width": "Petal Width (cm)",
            "species": "Spesies",
        },
    )
    fig.update_traces(marker=dict(size=9, line=dict(width=0.8, color="#0B0F19"), opacity=0.9))

    # Highlight Overlap Zone Box
    fig.add_shape(
        type="rect",
        x0=OVERLAP_BOUNDS["petal_length_min"],
        x1=OVERLAP_BOUNDS["petal_length_max"],
        y0=OVERLAP_BOUNDS["petal_width_min"],
        y1=OVERLAP_BOUNDS["petal_width_max"],
        line=dict(color="#F59E0B", width=2.2, dash="dash"),
        fillcolor="rgba(245, 158, 11, 0.10)",
    )
    fig.add_annotation(
        x=4.80,
        y=1.86,
        text="Zona Tumpang Tindih (4.50–5.10 × 1.40–1.80 cm)",
        showarrow=False,
        font=dict(color="#FBBF24", size=11, family="Plus Jakarta Sans"),
        bgcolor="rgba(17, 24, 39, 0.85)",
        bordercolor="rgba(245, 158, 11, 0.5)",
        borderpad=4,
    )
    _apply_dark_plotly_layout(fig, height=480, title="Peta Zona Tumpang Tindih Versicolor–Virginica")
    return fig


def plot_scenario_comparison(
    df: pd.DataFrame, x_col: str, group_col: str, metric_col: str, title: str
) -> go.Figure:
    """Grouped bar chart for Scenario 1 & Scenario 2 comparisons."""
    palette = ["#8B5CF6", "#10B981", "#F59E0B", "#06B6D4"]
    fig = px.bar(
        df,
        x=x_col,
        y=metric_col,
        color=group_col,
        barmode="group",
        text_auto=".2%",
        color_discrete_sequence=palette,
    )
    fig.update_traces(textposition="outside", textfont=dict(size=10))
    y_min = max(0.75, float(df[metric_col].min()) - 0.05)
    fig.update_yaxes(range=[y_min, 1.02], tickformat=".0%")
    _apply_dark_plotly_layout(fig, height=430, title=title)
    return fig


def plot_validation_curve(df_curve: pd.DataFrame, title: str) -> go.Figure:
    """Plot Train vs CV Accuracy validation curve."""
    fig = go.Figure()
    x_vals = df_curve["Param"].astype(str)
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=df_curve["Train Accuracy"],
            mode="lines+markers",
            name="Train Accuracy",
            line=dict(color="#06B6D4", width=2.5, dash="dot"),
            marker=dict(size=7),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=df_curve["CV Accuracy"],
            mode="lines+markers",
            name="10-Fold CV Accuracy",
            line=dict(color="#8B5CF6", width=3),
            marker=dict(size=8),
        )
    )
    fig.update_yaxes(tickformat=".1%", range=[0.85, 1.02])
    _apply_dark_plotly_layout(fig, height=360, title=title)
    return fig


def plot_confusion_matrix_plotly(cm: np.ndarray, title: str) -> go.Figure:
    """Plot 3x3 Confusion Matrix in dark Plotly style."""
    labels = [SPECIES_SHORT[s] for s in SPECIES_ORDER]
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=labels,
            y=labels,
            colorscale=[[0.0, "#0F172A"], [0.5, "#4C1D95"], [1.0, "#10B981"]],
            text=cm,
            texttemplate="%{text}",
            textfont=dict(size=14, color="#FFFFFF"),
            showscale=False,
            hovertemplate="Aktual: %{y}<br>Prediksi: %{x}<br>Jumlah: %{z}<extra></extra>",
        )
    )
    fig.update_xaxes(title="Prediksi")
    fig.update_yaxes(title="Aktual", autorange="reversed")
    _apply_dark_plotly_layout(fig, height=300, title=title)
    return fig


def plot_roc_curves_plotly(
    roc_data: Dict[str, Dict[int, tuple]], algo_name: str
) -> go.Figure:
    """Plot Multi-Class ROC-AUC (OvR) curves for a selected algorithm."""
    fig = go.Figure()
    class_rocs = roc_data[algo_name]
    for cls_idx, sp in enumerate(SPECIES_ORDER):
        fpr, tpr, auc_val = class_rocs[cls_idx]
        fig.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"{SPECIES_SHORT[sp]} (AUC = {auc_val:.4f})",
                line=dict(color=SPECIES_COLORS[sp], width=2.8),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Guess",
            line=dict(color="rgba(255,255,255,0.25)", width=1.5, dash="dash"),
        )
    )
    fig.update_xaxes(title="False Positive Rate")
    fig.update_yaxes(title="True Positive Rate")
    _apply_dark_plotly_layout(fig, height=380, title=f"Kurva ROC-AUC (OvR) — {algo_name}")
    return fig


def plot_latency_comparison(leaderboard_df: pd.DataFrame) -> go.Figure:
    """Compare Training Time vs Inference Time (ms)."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=leaderboard_df["Algoritma"],
            y=leaderboard_df["Train Time (ms)"],
            name="Training Time (ms)",
            marker_color="#8B5CF6",
            text=leaderboard_df["Train Time (ms)"].round(2),
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            x=leaderboard_df["Algoritma"],
            y=leaderboard_df["Inference Time (ms)"],
            name="Inference Time (ms)",
            marker_color="#10B981",
            text=leaderboard_df["Inference Time (ms)"].round(2),
            textposition="outside",
        )
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(title="Waktu (ms)")
    _apply_dark_plotly_layout(fig, height=380, title="Profiling Latensi: Training vs Inferensi (ms)")
    return fig


def plot_decision_tree_dark(dt_pipeline: Pipeline, feature_names: List[str]) -> plt.Figure:
    """Render a crisp dark-themed Decision Tree diagram (Matplotlib #0F172A, 150 DPI)."""
    dt_model = dt_pipeline.named_steps["clf"]
    fig, ax = plt.subplots(figsize=(14, 7), dpi=150, facecolor="#0F172A")
    ax.set_facecolor("#0F172A")

    annotations = plot_tree(
        dt_model,
        feature_names=feature_names,
        class_names=[SPECIES_SHORT[s] for s in SPECIES_ORDER],
        filled=True,
        rounded=True,
        impurity=True,
        proportion=False,
        fontsize=9,
        ax=ax,
    )

    # Restyle boxes for dark theme legibility
    for ann in annotations:
        txt = ann.get_text()
        if "class = Setosa" in txt:
            bg = "#064E3B"
            edge = "#10B981"
        elif "class = Versicolor" in txt:
            bg = "#78350F"
            edge = "#F59E0B"
        elif "class = Virginica" in txt:
            bg = "#4C1D95"
            edge = "#8B5CF6"
        else:
            bg = "#1E293B"
            edge = "#64748B"
        ann.set_color("#F9FAFB")
        bbox = ann.get_bbox_patch()
        if bbox is not None:
            bbox.set_facecolor(bg)
            bbox.set_edgecolor(edge)
            bbox.set_linewidth(1.4)

    for line in ax.get_children():
        if hasattr(line, "set_color") and type(line).__name__ == "FancyArrowPatch":
            line.set_color("#94A3B8")

    ax.set_title(
        "Struktur Pohon Keputusan (CART) — Tema Gelap",
        color="#F9FAFB",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    plt.tight_layout()
    return fig


def plot_decision_boundaries_2d(df_clean: pd.DataFrame) -> plt.Figure:
    """
    Plot 2x2 side-by-side 2D Decision Boundaries (petal_length vs petal_width)
    for KNN, Decision Tree, Gaussian NB, and Random Forest on dark #0F172A canvas.
    """
    le = get_label_encoder()
    X = df_clean[["petal_length", "petal_width"]].values
    y = le.transform(df_clean["species"])

    models = [
        ("KNN (k=5)", Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=5))])),
        ("Decision Tree (depth=4)", Pipeline([("scaler", StandardScaler()), ("clf", DecisionTreeClassifier(max_depth=4, random_state=42))])),
        ("Gaussian Naïve Bayes", Pipeline([("scaler", StandardScaler()), ("clf", GaussianNB())])),
        ("Random Forest (100 trees)", Pipeline([("scaler", StandardScaler()), ("clf", RandomForestClassifier(n_estimators=100, max_depth=4, random_state=42))])),
    ]

    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.3, X[:, 1].max() + 0.3
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 220), np.linspace(y_min, y_max, 220))
    grid = np.c_[xx.ravel(), yy.ravel()]

    cmap_bg = ListedColormap(["#064E3B", "#78350F", "#4C1D95"])
    point_colors = [SPECIES_COLORS[SPECIES_ORDER[idx]] for idx in y]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=150, facecolor="#0F172A")
    axes = axes.ravel()

    for ax, (title, pipe) in zip(axes, models):
        ax.set_facecolor("#0F172A")
        m = clone(pipe)
        m.fit(X, y)
        Z = m.predict(grid).reshape(xx.shape)
        ax.contourf(xx, yy, Z, cmap=cmap_bg, alpha=0.55)
        ax.scatter(
            X[:, 0],
            X[:, 1],
            c=point_colors,
            edgecolors="#0B0F19",
            linewidth=0.7,
            s=38,
            alpha=0.95,
        )
        ax.set_title(title, color="#F9FAFB", fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("Petal Length (cm)", color="#CBD5E1", fontsize=9)
        ax.set_ylabel("Petal Width (cm)", color="#CBD5E1", fontsize=9)
        ax.tick_params(colors="#9CA3AF", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#334155")

    plt.tight_layout(pad=1.6)
    return fig


def plot_feature_importance(
    dt_pipeline: Pipeline, rf_pipeline: Pipeline, feature_names: List[str]
) -> go.Figure:
    """Compare Feature Importance between Decision Tree and Random Forest."""
    dt_imp = dt_pipeline.named_steps["clf"].feature_importances_
    rf_imp = rf_pipeline.named_steps["clf"].feature_importances_
    labels = [FEATURE_LABELS.get(f, f) for f in feature_names]

    df_imp = pd.DataFrame(
        {"Fitur": labels, "Decision Tree": dt_imp, "Random Forest": rf_imp}
    ).sort_values("Random Forest", ascending=True)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=df_imp["Fitur"],
            x=df_imp["Decision Tree"],
            name="Decision Tree",
            orientation="h",
            marker_color="#F59E0B",
        )
    )
    fig.add_trace(
        go.Bar(
            y=df_imp["Fitur"],
            x=df_imp["Random Forest"],
            name="Random Forest",
            orientation="h",
            marker_color="#8B5CF6",
        )
    )
    fig.update_layout(barmode="group")
    fig.update_xaxes(title="Gini / Entropy Importance", tickformat=".0%")
    _apply_dark_plotly_layout(fig, height=380, title="Perbandingan Feature Importance")
    return fig


def plot_gnb_density_curves(df_clean: pd.DataFrame, feature: str) -> go.Figure:
    """Plot Gaussian Naïve Bayes normal distribution PDF per species."""
    fig = go.Figure()
    vals = df_clean[feature].values
    x_grid = np.linspace(vals.min() - 0.8, vals.max() + 0.8, 300)

    for sp in SPECIES_ORDER:
        sub = df_clean[df_clean["species"] == sp][feature].values
        mu, sigma = float(np.mean(sub)), float(np.std(sub)) + 1e-6
        pdf = norm.pdf(x_grid, mu, sigma)
        fig.add_trace(
            go.Scatter(
                x=x_grid,
                y=pdf,
                mode="lines",
                name=f"{SPECIES_SHORT[sp]} (μ={mu:.2f}, σ={sigma:.2f})",
                line=dict(color=SPECIES_COLORS[sp], width=2.6),
                fill="tozeroy",
                opacity=0.35,
            )
        )
    fig.update_xaxes(title=FEATURE_LABELS.get(feature, feature))
    fig.update_yaxes(title="Density P(x | Kelas)")
    _apply_dark_plotly_layout(fig, height=380, title=f"Kurva Densitas Gaussian NB — {FEATURE_LABELS.get(feature, feature)}")
    return fig


def plot_prediction_probabilities(probs: Dict[str, float]) -> go.Figure:
    """Horizontal bar chart of class probabilities."""
    species_list = list(probs.keys())
    values = [probs[s] for s in species_list]
    colors = [SPECIES_COLORS.get(s, "#8B5CF6") for s in species_list]

    fig = go.Figure(
        go.Bar(
            y=species_list,
            x=values,
            orientation="h",
            marker_color=colors,
            text=[f"{v*100:.1f}%" for v in values],
            textposition="auto",
            textfont=dict(color="#FFFFFF", size=12),
        )
    )
    fig.update_xaxes(range=[0, 1.05], tickformat=".0%", title="Probabilitas Kepercayaan")
    fig.update_yaxes(autorange="reversed")
    _apply_dark_plotly_layout(fig, height=230, title="Distribusi Probabilitas Spesies")
    return fig


def plot_user_specimen_scatter(
    df_clean: pd.DataFrame, user_pl: float, user_pw: float, pred_species: str
) -> go.Figure:
    """Scatter plot showing user's specimen as a glowing star among original data."""
    fig = plot_overlap_zone_scatter(df_clean)
    fig.add_trace(
        go.Scatter(
            x=[user_pl],
            y=[user_pw],
            mode="markers+text",
            name=f"Spesimen Anda ({SPECIES_SHORT.get(pred_species, pred_species)})",
            text=["★ Anda"],
            textposition="top center",
            textfont=dict(color="#FFFFFF", size=12),
            marker=dict(
                symbol="star",
                size=20,
                color="#06B6D4",
                line=dict(color="#FFFFFF", width=1.8),
            ),
        )
    )
    fig.update_layout(height=410, title="Posisi Spesimen Anda di Ruang Morfologi")
    return fig


def generate_iris_svg(
    sl: float, sw: float, pl: float, pw: float, predicted_species: Optional[str] = None
) -> str:
    """
    Generate a dynamic SVG diagram of an Iris flower whose sepal & petal
    proportions scale in real time according to the user's slider values.
    """
    accent = SPECIES_COLORS.get(predicted_species or "Iris-virginica", "#8B5CF6")
    # Normalize dimensions into SVG pixel offsets
    sepal_rx = 18 + (sw / 4.5) * 26
    sepal_ry = 28 + (sl / 8.0) * 44
    petal_rx = 10 + (pw / 2.6) * 26
    petal_ry = 16 + (pl / 7.0) * 52

    svg = f"""
    <div style="background:rgba(15,23,42,0.75);border:1px solid rgba(139,92,246,0.28);border-radius:16px;padding:0.9rem;text-align:center;">
      <div style="font-size:0.74rem;text-transform:uppercase;letter-spacing:0.08em;color:#9CA3AF;font-weight:700;margin-bottom:0.4rem;">
        Simulasi Morfologi Real-Time
      </div>
      <svg viewBox="0 0 260 220" width="100%" height="205" xmlns="http://www.w3.org/2000/svg">
        <defs>
          <radialGradient id="glowBg" cx="50%" cy="48%" r="50%">
            <stop offset="0%" stop-color="{accent}" stop-opacity="0.28"/>
            <stop offset="100%" stop-color="#0B0F19" stop-opacity="0"/>
          </radialGradient>
        </defs>
        <circle cx="130" cy="105" r="95" fill="url(#glowBg)"/>
        <!-- Stem -->
        <path d="M130 125 L130 208" stroke="#10B981" stroke-width="4" stroke-linecap="round"/>
        <!-- Sepals (Left, Right, Bottom) -->
        <ellipse cx="92" cy="120" rx="{sepal_rx:.1f}" ry="{sepal_ry*0.55:.1f}" transform="rotate(-32 92 120)"
                 fill="#10B981" fill-opacity="0.28" stroke="#10B981" stroke-width="1.6"/>
        <ellipse cx="168" cy="120" rx="{sepal_rx:.1f}" ry="{sepal_ry*0.55:.1f}" transform="rotate(32 168 120)"
                 fill="#10B981" fill-opacity="0.28" stroke="#10B981" stroke-width="1.6"/>
        <ellipse cx="130" cy="136" rx="{sepal_rx*0.85:.1f}" ry="{sepal_ry*0.52:.1f}"
                 fill="#10B981" fill-opacity="0.22" stroke="#10B981" stroke-width="1.4"/>
        <!-- Petals (Center Upright & Side Falls) -->
        <ellipse cx="105" cy="86" rx="{petal_rx:.1f}" ry="{petal_ry*0.85:.1f}" transform="rotate(-22 105 86)"
                 fill="{accent}" fill-opacity="0.45" stroke="{accent}" stroke-width="1.8"/>
        <ellipse cx="155" cy="86" rx="{petal_rx:.1f}" ry="{petal_ry*0.85:.1f}" transform="rotate(22 155 86)"
                 fill="{accent}" fill-opacity="0.45" stroke="{accent}" stroke-width="1.8"/>
        <ellipse cx="130" cy="74" rx="{petal_rx*0.95:.1f}" ry="{petal_ry:.1f}"
                 fill="{accent}" fill-opacity="0.68" stroke="#F9FAFB" stroke-opacity="0.6" stroke-width="1.6"/>
        <!-- Center Stamen -->
        <circle cx="130" cy="108" r="6.5" fill="#F59E0B" stroke="#FEF3C7" stroke-width="1.5"/>
        <!-- Labels -->
        <text x="14" y="20" fill="#9CA3AF" font-size="10" font-family="JetBrains Mono, monospace">
          Sepal: {sl:.1f}×{sw:.1f} cm
        </text>
        <text x="14" y="34" fill="{accent}" font-size="10" font-family="JetBrains Mono, monospace">
          Petal: {pl:.1f}×{pw:.1f} cm
        </text>
      </svg>
    </div>
    """
    return svg
