"""Visualization suite covering all exploratory, diagnostic, and model-comparison charts."""

from __future__ import annotations

from typing import Any
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

sns.set_theme(style="whitegrid", context="notebook")


def plot_time_series_control(
    df: pd.DataFrame,
    date_col: str = "InvoiceDate",
    value_col: str = "AbsTotal",
    window: int = 7,
    sigma: float = 2.0,
    title: str = "Daily Transaction Volume with Rolling Mean & Control Limits",
) -> plt.Figure:
    """Line plot of daily aggregated values with rolling mean and +/- sigma control limits."""
    work = df[[date_col, value_col]].copy()
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work = work.dropna(subset=[date_col])
    daily = work.set_index(date_col)[value_col].resample("D").sum()

    rolling_mean = daily.rolling(window=window, min_periods=1).mean()
    rolling_std = daily.rolling(window=window, min_periods=1).std().fillna(0.0)
    upper = rolling_mean + sigma * rolling_std
    lower = (rolling_mean - sigma * rolling_std).clip(lower=0.0)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(daily.index, daily.values, label="Daily Total", color="#1f77b4", linewidth=1.8, marker="o", markersize=3)
    ax.plot(rolling_mean.index, rolling_mean.values, label=f"{window}-Day Rolling Mean", color="#ff7f0e", linewidth=2.2)
    ax.fill_between(daily.index, lower.values, upper.values, color="#ff7f0e", alpha=0.18, label=f"Control Band (±{sigma}σ)")
    ax.plot(upper.index, upper.values, linestyle="--", color="#d62728", linewidth=1.1, alpha=0.8)
    ax.plot(lower.index, lower.values, linestyle="--", color="#2ca02c", linewidth=1.1, alpha=0.8)

    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel(value_col)
    ax.legend(loc="best")
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def plot_top_categories_bar(
    series: pd.Series,
    top_n: int = 10,
    title: str = "Top 10 Categories",
    xlabel: str = "Count",
    horizontal: bool = True,
) -> plt.Figure:
    """Bar chart of top-N frequent categories or class counts."""
    counts = series.value_counts().head(top_n)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    if horizontal:
        counts = counts.iloc[::-1]
        ax.barh(counts.index.astype(str), counts.values, color=sns.color_palette("viridis", len(counts)))
        ax.set_xlabel(xlabel)
    else:
        ax.bar(counts.index.astype(str), counts.values, color=sns.color_palette("viridis", len(counts)))
        ax.set_ylabel(xlabel)
        ax.tick_params(axis="x", rotation=25)
    ax.set_title(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_histogram_and_qq(
    series: pd.Series,
    feature_name: str,
    bins: int = 40,
    log_transform: bool = False,
) -> plt.Figure:
    """Side-by-side histogram and Q-Q plot for assessing numeric distribution and skewness."""
    vals = pd.to_numeric(series, errors="coerce").dropna()
    if log_transform:
        vals = np.log1p(vals.clip(lower=0))
        label = f"log1p({feature_name})"
    else:
        label = feature_name

    # Cap extreme display tail at 99.5th percentile for readable histogram if needed
    hist_vals = vals[vals <= vals.quantile(0.995)] if len(vals) > 100 and not log_transform else vals

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    sns.histplot(hist_vals, bins=bins, kde=True, ax=axes[0], color="#2a9d8f")
    axes[0].set_title(f"Distribution of {label}", fontsize=11, fontweight="bold")
    axes[0].set_xlabel(label)
    axes[0].set_ylabel("Frequency")

    sample_vals = vals.sample(min(len(vals), 5000), random_state=42) if len(vals) > 5000 else vals
    stats.probplot(sample_vals, dist="norm", plot=axes[1])
    axes[1].set_title(f"Q-Q Plot of {label}", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_class_pie(
    series: pd.Series,
    labels_map: dict[Any, str] | None = None,
    title: str = "Class Distribution Share",
) -> plt.Figure:
    """Pie chart showing percentage share of classes or top categories."""
    counts = series.value_counts()
    if len(counts) > 6:
        top5 = counts.head(5)
        other = pd.Series({"Other": counts.iloc[5:].sum()})
        counts = pd.concat([top5, other])

    labels = [labels_map.get(idx, str(idx)) if labels_map else str(idx) for idx in counts.index]
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    ax.pie(
        counts.values,
        labels=labels,
        autopct="%1.1f%%",
        startangle=140,
        colors=sns.color_palette("Set2", len(counts)),
        pctdistance=0.8,
    )
    ax.set_title(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_boxplots_before_after(
    before_series: pd.Series,
    after_series: pd.Series,
    feature_name: str,
) -> plt.Figure:
    """Box plots comparing a key numeric feature before vs. after data cleaning."""
    b_vals = pd.to_numeric(before_series, errors="coerce").dropna()
    a_vals = pd.to_numeric(after_series, errors="coerce").dropna()

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    sns.boxplot(y=b_vals, ax=axes[0], color="#e76f51")
    axes[0].set_title(f"{feature_name} — Before Cleaning", fontsize=11, fontweight="bold")
    axes[0].set_ylabel(feature_name)

    sns.boxplot(y=a_vals, ax=axes[1], color="#2a9d8f")
    axes[1].set_title(f"{feature_name} — After Cleaning", fontsize=11, fontweight="bold")
    axes[1].set_ylabel(feature_name)
    fig.tight_layout()
    return fig


def plot_scatter_bubble(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: str,
    size_col: str | None = None,
    max_points: int = 4000,
    title: str = "2D Feature Scatter Colored by Label",
) -> plt.Figure:
    """2D scatter or bubble plot colored by class/anomaly/cluster label."""
    cols = [x_col, y_col, color_col] + ([size_col] if size_col and size_col not in {x_col, y_col, color_col} else [])
    sub = df[cols].dropna().copy()
    if len(sub) > max_points:
        sub = sub.sample(max_points, random_state=42)

    fig, ax = plt.subplots(figsize=(8.5, 5))
    if size_col:
        sizes_raw = pd.to_numeric(sub[size_col], errors="coerce").fillna(1.0).clip(lower=0)
        sizes = 25 + 220 * (sizes_raw / max(sizes_raw.quantile(0.95), 1e-6)).clip(upper=1.5)
        scatter = ax.scatter(
            sub[x_col],
            sub[y_col],
            c=pd.Categorical(sub[color_col]).codes,
            s=sizes,
            alpha=0.65,
            cmap="coolwarm",
            edgecolors="w",
            linewidths=0.4,
        )
        handles, _ = scatter.legend_elements()
        cats = list(pd.Categorical(sub[color_col]).categories)
        if len(handles) == len(cats):
            ax.legend(handles, [str(c) for c in cats], title=color_col)
    else:
        sns.scatterplot(
            data=sub,
            x=x_col,
            y=y_col,
            hue=color_col,
            palette="coolwarm",
            alpha=0.7,
            ax=ax,
        )

    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    fig.tight_layout()
    return fig


def plot_anomaly_score_histogram(
    scores: np.ndarray,
    threshold: float,
    method_name: str = "Anomaly Score",
    bins: int = 50,
) -> plt.Figure:
    """Histogram of anomaly scores with the decision threshold drawn as a vertical line."""
    arr = np.asarray(scores, dtype=float)
    upper_clip = float(np.quantile(arr, 0.995)) if len(arr) > 50 else float(np.max(arr))
    upper_clip = max(upper_clip, threshold * 1.25, 1e-6)
    clipped = np.clip(arr, a_min=None, a_max=upper_clip)

    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    ax.hist(clipped, bins=bins, color="#457b9d", alpha=0.82, edgecolor="white")
    ax.axvline(threshold, color="#d62728", linestyle="--", linewidth=2.2, label=f"Threshold = {threshold:.2f}")
    ax.set_title(f"{method_name} Distribution with Threshold Line", fontsize=12, fontweight="bold")
    ax.set_xlabel(f"{method_name} (clipped at 99.5th pct for display)")
    ax.set_ylabel("Count")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str] | None = None, title: str = "Confusion Matrix") -> plt.Figure:
    """Annotated confusion matrix heatmap."""
    labels = class_names or [str(i) for i in range(cm.shape[0])]
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    fig.tight_layout()
    return fig


def plot_roc_curves_comparison(
    eval_results: dict[str, dict[str, Any]],
    title: str = "ROC Curve Comparison Across Methods",
) -> plt.Figure:
    """Plot ROC curves for multiple classifiers/detectors on the same axes."""
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    for name, res in eval_results.items():
        if res.get("roc_curve") is None:
            continue
        fpr, tpr, _ = res["roc_curve"]
        auc_val = res.get("roc_auc", 0.0)
        ax.plot(fpr, tpr, linewidth=2.0, label=f"{name} (AUC = {auc_val:.3f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Baseline")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def plot_pr_curves_comparison(
    eval_results: dict[str, dict[str, Any]],
    title: str = "Precision–Recall Curve Comparison (Imbalanced Target)",
) -> plt.Figure:
    """Plot Precision–Recall curves for multiple models on the same axes."""
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    for name, res in eval_results.items():
        if res.get("pr_curve") is None:
            continue
        prec, rec, _ = res["pr_curve"]
        pr_auc = res.get("pr_auc", 0.0)
        ax.plot(rec, prec, linewidth=2.0, label=f"{name} (AP = {pr_auc:.3f})")

    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def plot_metrics_comparison_bar(
    comparison_df: pd.DataFrame,
    metrics: list[str] | None = None,
    title: str = "Model Performance Comparison",
) -> plt.Figure:
    """Grouped bar chart of Precision, Recall, F1-Score, and ROC-AUC across methods."""
    cols = metrics or ["Precision", "Recall", "F1-Score", "ROC-AUC"]
    valid_cols = [c for c in cols if c in comparison_df.columns]
    melted = comparison_df.melt(id_vars="Method", value_vars=valid_cols, var_name="Metric", value_name="Score")

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    sns.barplot(data=melted, x="Method", y="Score", hue="Metric", ax=ax, palette="Set2")
    ax.set_ylim(0, 1.08)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", rotation=18)
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def plot_top_rules_bar(
    rules_df: pd.DataFrame,
    metric: str = "lift",
    top_n: int = 10,
    title: str = "Top Association Rules",
) -> plt.Figure:
    """Horizontal bar chart of top association rules ordered by Lift or Confidence."""
    if rules_df.empty:
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.text(0.5, 0.5, "No association rules met the thresholds.", ha="center", va="center")
        ax.axis("off")
        return fig

    top = rules_df.sort_values(metric, ascending=False).head(top_n).iloc[::-1]
    raw_labels = top["rule_label"] if "rule_label" in top.columns else top.index.astype(str)
    labels = [lbl if len(lbl) <= 48 else lbl[:45] + "..." for lbl in raw_labels]

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    y_pos = np.arange(len(top))
    bars = ax.barh(y_pos, top[metric].values, color=sns.color_palette("mako", len(top)))
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel(metric.capitalize())
    ax.set_xlim(0, float(top[metric].max()) * 1.15)
    for bar, val in zip(bars, top[metric]):
        ax.text(val + float(top[metric].max()) * 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", fontsize=8.5)
    fig.suptitle(f"{title} (Ordered by {metric.capitalize()})", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return fig


def plot_clustering_elbow(elbow_df: pd.DataFrame, title: str = "K-Means Elbow Curve (SSE vs k)") -> plt.Figure:
    """Line plot of SSE (inertia) versus number of clusters k."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(elbow_df["k"], elbow_df["sse"], marker="o", linewidth=2.2, color="#264653")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Sum of Squared Errors (SSE)")
    ax.set_xticks(elbow_df["k"])
    fig.tight_layout()
    return fig
