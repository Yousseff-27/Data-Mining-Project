"""Generate and structure notebooks/data_mining_analysis.ipynb covering Parts 1-5."""

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / "notebooks" / "data_mining_analysis.ipynb"
NB_PATH.parent.mkdir(parents=True, exist_ok=True)


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(src: str):
    return nbf.v4.new_code_cell(src.strip())


cells = [
    md(
        """
# Retail Transaction Anomaly Detection, Customer Segmentation & Market Basket Analysis
## Part 1: Problem Domain, Business Objectives & Selected Techniques

- **Dataset**: Real **UCI Online Retail** dataset (`541,909` transaction line items, Dec 2010 – Dec 2011, UK-based online giftware retailer).
- **Problem Domain**: E-commerce & Retail Analytics (Operational Anomaly / Cancellation Detection, Customer Segmentation, and Market Basket Cross-Selling).
- **Business Objectives**:
  1. **Anomaly & Cancellation Risk Detection**: Identify unusual transactions and high-risk order cancellations (`IsCancelled`) to reduce reverse-logistics costs and flag pricing/quantity anomalies early.
  2. **Customer Segmentation**: Group customers by Recency, Frequency, Monetary (RFM) behavior using unsupervised clustering to support targeted retention campaigns.
  3. **Cross-Selling Recommendations**: Discover frequently co-purchased product bundles via Association Rule Mining (Apriori) for checkout recommendations and bundle promotions.
- **Chosen Techniques**:
  - **Outlier Detection**: Standard Deviation, IQR, Z-Score, Mahalanobis Distance, and Isolation Forest.
  - **Supervised Classification**: Logistic Regression, Decision Tree, Random Forest, and K-Nearest Neighbors (comparing unscaled vs. `StandardScaler` vs. `MinMaxScaler`).
  - **Clustering**: K-Means (with Elbow SSE selection) and Hierarchical Agglomerative Clustering.
  - **Association Rules**: Apriori evaluated by Support, Confidence, and Lift.
"""
    ),
    code(
        """
import sys
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path("..").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from src.data_loader import load_default_dataset, detect_schema
from src.preprocessing import (
    missingness_report,
    clean_retail_dataset,
    build_feature_matrices,
    build_customer_rfm,
    build_transaction_basket,
)
from src.models.outlier_detection import (
    std_dev_outliers,
    iqr_outliers,
    zscore_outliers,
    mahalanobis_outliers,
    isolation_forest_outliers,
)
from src.models.supervised import train_classifier
from src.models.clustering import run_kmeans, compute_kmeans_elbow, run_hierarchical
from src.models.association_rules import run_apriori
from src.evaluation import evaluate_classification, build_comparison_table
from src import visualization as viz

FIG_DIR = PROJECT_ROOT / "report" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR = PROJECT_ROOT / "report"
OUT_DIR.mkdir(parents=True, exist_ok=True)

raw_df = load_default_dataset(full=True)
schema = detect_schema(raw_df)
print(f"Loaded UCI Online Retail dataset: {raw_df.shape[0]:,} rows x {raw_df.shape[1]} columns")
schema
"""
    ),
    md(
        """
## Part 2: Data Cleaning & Preprocessing

We inspect missingness (`isnull().sum()` and percentages), remove duplicates (`duplicated()`), strip whitespace and unify categorical labels, separate clear data errors (`UnitPrice <= 0` and non-cancellation `Quantity <= 0`) from valid extreme anomalies, demonstrate `SimpleImputer` on `CustomerID`, drop ID-like columns, and prepare unscaled vs. scaled feature matrices plus a one-hot basket matrix for Apriori.
"""
    ),
    code(
        """
print("=== Missingness Report (Raw Data) ===")
miss_df = missingness_report(raw_df)
display(miss_df)
print("Exact duplicate rows:", int(raw_df.duplicated().sum()))

clean_df, audit = clean_retail_dataset(raw_df, customer_impute_strategy="median", keep_invoice_col=False)
print("\\n=== Cleaning Audit Summary ===")
for k, v in audit.to_dict().items():
    print(f"  {k}: {v}")

print("\\nCleaned dataset shape:", clean_df.shape)
print("Target distribution (IsCancelled):")
print(clean_df["IsCancelled"].value_counts().rename({0: "Normal (0)", 1: "Cancelled/Anomaly (1)"}))
clean_df.head(5)
"""
    ),
    code(
        """
# Prepare modeling sample (stratified 50,000 rows for fast reproducible comparison across all models & scalers)
MODEL_FEATURES = [
    "AbsQuantity",
    "UnitPrice",
    "AbsTotal",
    "HasCustomerID",
    "IsSpecialCode",
    "Hour",
    "DayOfWeek",
    "Month",
    "DescLength",
    "CountryGroup",
]

model_df, _ = train_test_split(
    clean_df,
    train_size=min(50000, len(clean_df)),
    stratify=clean_df["IsCancelled"],
    random_state=42,
)

# Create Unscaled, StandardScaler, and MinMaxScaler versions via ColumnTransformer
data_none = build_feature_matrices(model_df, MODEL_FEATURES, target_col="IsCancelled", scaling="none")
data_std = build_feature_matrices(model_df, MODEL_FEATURES, target_col="IsCancelled", scaling="standard")
data_minmax = build_feature_matrices(model_df, MODEL_FEATURES, target_col="IsCancelled", scaling="minmax")

print("Feature matrix dimensions (Unscaled / Standard / MinMax):",
      data_none["X_train"].shape, data_std["X_train"].shape, data_minmax["X_train"].shape)
print("Encoded feature names:", data_std["feature_names"])
"""
    ),
    md(
        """
## Part 3: Exploratory & Diagnostic Visualizations

All required charts (line plot with rolling control limits, top-10 products bar chart, class bar/pie chart, histogram + Q-Q plot, before/after box plots, 2D scatter/bubble plot, and anomaly score histogram with threshold line) are generated and saved to `report/figures/`.
"""
    ),
    code(
        """
# 1. Time Series Line Plot with Rolling Mean & Control Limits
fig1 = viz.plot_time_series_control(
    clean_df[clean_df["IsCancelled"] == 0],
    date_col="InvoiceDate",
    value_col="AbsTotal",
    window=7,
    sigma=2.0,
    title="Figure 1: Daily Sales Revenue with 7-Day Rolling Mean & ±2σ Control Limits",
)
fig1.savefig(FIG_DIR / "01_timeseries_control.png", dpi=160)
plt.show()

# 2. Bar Chart: Top 10 Products Purchased
fig2 = viz.plot_top_categories_bar(
    clean_df[clean_df["IsCancelled"] == 0]["Description"],
    top_n=10,
    title="Figure 2: Top 10 Most Frequently Purchased Products",
    xlabel="Transaction Line Count",
)
fig2.savefig(FIG_DIR / "02_top10_products_bar.png", dpi=160)
plt.show()

# 3. Class Share Pie Chart & Class Count Bar Chart
fig3 = viz.plot_class_pie(
    clean_df["IsCancelled"],
    labels_map={0: "Normal Sale (0)", 1: "Cancelled / Anomaly (1)"},
    title="Figure 3: Transaction Class Share (Normal vs. Cancelled)",
)
fig3.savefig(FIG_DIR / "03_class_pie.png", dpi=160)
plt.show()
"""
    ),
    code(
        """
# 4. Histogram & Q-Q Plot for UnitPrice (log-transformed to visualize heavy-tailed skew)
fig4 = viz.plot_histogram_and_qq(
    clean_df["UnitPrice"],
    feature_name="UnitPrice",
    log_transform=True,
)
fig4.savefig(FIG_DIR / "04_hist_qq_unitprice.png", dpi=160)
plt.show()

# 5. Box Plots Before vs After Cleaning (UnitPrice clipped view for legible comparison)
raw_price_view = raw_df["UnitPrice"].clip(lower=-100, upper=250)
clean_price_view = clean_df["UnitPrice"].clip(upper=250)
fig5 = viz.plot_boxplots_before_after(raw_price_view, clean_price_view, "UnitPrice (clipped to [-100, 250] for scale)")
fig5.savefig(FIG_DIR / "05_boxplots_before_after.png", dpi=160)
plt.show()

# 6. 2D Scatter / Bubble Plot colored by Anomaly Label
scatter_sample = model_df[model_df["UnitPrice"] <= 100].copy()
scatter_sample = scatter_sample[scatter_sample["AbsQuantity"] <= 300]
fig6 = viz.plot_scatter_bubble(
    scatter_sample,
    x_col="AbsQuantity",
    y_col="UnitPrice",
    color_col="IsCancelled",
    size_col="AbsTotal",
    title="Figure 6: Quantity vs. UnitPrice (Bubble Size = AbsTotal, Color = IsCancelled)",
)
fig6.savefig(FIG_DIR / "06_scatter_bubble.png", dpi=160)
plt.show()
"""
    ),
    md(
        """
## Part 4: Modeling & Evaluation

### 4.1 & 4.2 Outlier Detection (Standard Deviation, IQR, Z-Score, Mahalanobis, Isolation Forest)
"""
    ),
    code(
        """
std_res = std_dev_outliers(model_df["AbsTotal"], n_std=3.0)
iqr_res = iqr_outliers(model_df["AbsTotal"], factor=1.5)
z_res = zscore_outliers(model_df["AbsTotal"], threshold=3.0)
maha_res = mahalanobis_outliers(data_std["X_train"][["AbsQuantity", "UnitPrice", "AbsTotal"]], threshold=3.5)
iso_res = isolation_forest_outliers(data_std["X_train"][["AbsQuantity", "UnitPrice", "AbsTotal"]], contamination=0.02)

outlier_summary = pd.DataFrame([
    {"Method": r["method"], "Threshold": r["threshold"], "Flagged Outliers": r["n_outliers"], "Outlier %": round(r["outlier_pct"], 2)}
    for r in [std_res, iqr_res, z_res, maha_res, iso_res]
])
display(outlier_summary)
outlier_summary.to_csv(OUT_DIR / "outlier_summary.csv", index=False)

# Score plot with threshold vertical line (Z-Score |z|)
fig7 = viz.plot_anomaly_score_histogram(
    z_res["scores"],
    threshold=z_res["threshold"],
    method_name="Z-Score |z| (AbsTotal)",
)
fig7.savefig(FIG_DIR / "07_anomaly_score_threshold.png", dpi=160)
plt.show()
"""
    ),
    md(
        """
### 4.3 Supervised Classification & Scaling Comparison (Unscaled vs. StandardScaler vs. MinMaxScaler)
"""
    ),
    code(
        """
classifiers = ["Logistic Regression", "Decision Tree", "Random Forest", "K-Nearest Neighbors"]

# Evaluate all 4 classifiers on StandardScaler features
std_eval_results = {}
for clf_name in classifiers:
    out = train_classifier(
        clf_name,
        data_std["X_train"],
        data_std["y_train"],
        data_std["X_test"],
        threshold=0.5,
    )
    std_eval_results[clf_name] = evaluate_classification(
        data_std["y_test"], out["y_pred"], out["y_score"]
    )

# Also sweep Mahalanobis anomaly score on X_test for ROC/PR comparison
maha_test = mahalanobis_outliers(data_std["X_test"][["AbsQuantity", "UnitPrice", "AbsTotal"]], threshold=3.5)
std_eval_results["Mahalanobis (Unsupervised)"] = evaluate_classification(
    data_std["y_test"], maha_test["flags"], maha_test["scores"]
)

std_comparison_df = build_comparison_table(std_eval_results)
print("=== Model Performance (StandardScaler) ===")
display(std_comparison_df)
std_comparison_df.to_csv(OUT_DIR / "classification_comparison.csv", index=False)

# Compare scaling regimes across Logistic Regression & KNN (scale-sensitive) + Random Forest
scaling_rows = []
for scale_label, bundle in [("Unscaled", data_none), ("StandardScaler", data_std), ("MinMaxScaler", data_minmax)]:
    for clf_name in ["Logistic Regression", "K-Nearest Neighbors", "Random Forest"]:
        out = train_classifier(clf_name, bundle["X_train"], bundle["y_train"], bundle["X_test"])
        ev = evaluate_classification(bundle["y_test"], out["y_pred"], out["y_score"])
        scaling_rows.append({
            "Scaling": scale_label,
            "Method": clf_name,
            "Accuracy": round(ev["accuracy"], 4),
            "Precision": round(ev["precision"], 4),
            "Recall": round(ev["recall"], 4),
            "F1-Score": round(ev["f1"], 4),
            "ROC-AUC": round(ev["roc_auc"], 4),
        })

scaling_df = pd.DataFrame(scaling_rows)
print("\\n=== Effect of Feature Scaling Across Methods ===")
display(scaling_df)
scaling_df.to_csv(OUT_DIR / "scaling_comparison.csv", index=False)
"""
    ),
    md(
        """
### 4.4 Unsupervised Clustering (K-Means & Hierarchical on Customer RFM) and Association Rules (Apriori)
"""
    ),
    code(
        """
# Customer-level RFM clustering
rfm_df = build_customer_rfm(raw_df)
rfm_features = ["Recency", "Frequency", "Monetary", "TotalItems", "UniqueProducts"]
rfm_scaled = build_feature_matrices(rfm_df, rfm_features, target_col=None, scaling="standard")

elbow_df = compute_kmeans_elbow(rfm_scaled["X"], k_values=list(range(2, 10)))
km_res = run_kmeans(rfm_scaled["X"], n_clusters=4)
hier_res = run_hierarchical(rfm_scaled["X"], n_clusters=4, linkage="ward", max_samples=3000)

cluster_summary = pd.DataFrame([
    {
        "Method": km_res["method"],
        "k": 4,
        "SSE": round(km_res["metrics"]["sse"], 2),
        "Silhouette": round(km_res["metrics"]["silhouette"], 4),
        "Samples": len(rfm_df),
    },
    {
        "Method": hier_res["method"],
        "k": 4,
        "SSE": round(hier_res["metrics"]["sse"], 2),
        "Silhouette": round(hier_res["metrics"]["silhouette"], 4),
        "Samples": hier_res["metrics"]["n_samples_fitted"],
    },
])
print("=== Customer RFM Clustering Summary ===")
display(cluster_summary)
cluster_summary.to_csv(OUT_DIR / "clustering_summary.csv", index=False)

# Association Rules (Apriori) on one-hot transaction basket
basket = build_transaction_basket(raw_df, top_n_items=80, max_invoices=4000)
apriori_res = run_apriori(basket, min_support=0.02, min_confidence=0.4, min_lift=1.2)
print(f"Basket shape: {basket.shape} | Frequent itemsets: {apriori_res['n_itemsets']} | Rules: {apriori_res['n_rules']}")
top_rules = apriori_res["rules"][["antecedents_str", "consequents_str", "support", "confidence", "lift"]].head(10)
display(top_rules)
top_rules.to_csv(OUT_DIR / "top_association_rules.csv", index=False)
"""
    ),
    md(
        """
## Part 5: Results Visualization & Comparison
"""
    ),
    code(
        """
# Overlaid ROC curves
fig8 = viz.plot_roc_curves_comparison(std_eval_results, title="Figure 8: ROC Curves Across Classification & Anomaly Methods")
fig8.savefig(FIG_DIR / "08_roc_curves_comparison.png", dpi=160)
plt.show()

# Precision-Recall curves (critical for imbalanced 1.7% cancellation target)
fig9 = viz.plot_pr_curves_comparison(std_eval_results, title="Figure 9: Precision–Recall Curves (Imbalanced Cancellation Target)")
fig9.savefig(FIG_DIR / "09_pr_curves_comparison.png", dpi=160)
plt.show()

# Bar chart of Precision / Recall / F1 / ROC-AUC per method
fig10 = viz.plot_metrics_comparison_bar(std_comparison_df, title="Figure 10: Classification Performance Metrics by Method")
fig10.savefig(FIG_DIR / "10_metrics_bar_comparison.png", dpi=160)
plt.show()

# Confusion matrix of best F1/AUC classifier (Random Forest)
fig_cm = viz.plot_confusion_matrix(
    std_eval_results["Random Forest"]["confusion_matrix"],
    class_names=["Normal (0)", "Cancelled (1)"],
    title="Figure 11: Random Forest Confusion Matrix (Test Set)",
)
fig_cm.savefig(FIG_DIR / "11_confusion_matrix_rf.png", dpi=160)
plt.show()

# K-Means Elbow SSE curve + RFM cluster scatter
fig12 = viz.plot_clustering_elbow(elbow_df, title="Figure 12: K-Means Elbow Curve (Customer RFM SSE vs. k)")
fig12.savefig(FIG_DIR / "12_clustering_elbow.png", dpi=160)
plt.show()

rfm_plot = rfm_df.copy()
rfm_plot["Cluster"] = km_res["labels"]
rfm_plot = rfm_plot[rfm_plot["Monetary"] <= rfm_plot["Monetary"].quantile(0.98)]
fig13 = viz.plot_scatter_bubble(
    rfm_plot,
    x_col="Recency",
    y_col="Monetary",
    color_col="Cluster",
    size_col="Frequency",
    title="Figure 13: Customer RFM Segments (K-Means, k=4)",
)
fig13.savefig(FIG_DIR / "13_rfm_clusters.png", dpi=160)
plt.show()

# Top Association Rules bar chart ordered by Lift
fig14 = viz.plot_top_rules_bar(apriori_res["rules"], metric="lift", top_n=10, title="Figure 14: Top 10 Association Rules")
fig14.savefig(FIG_DIR / "14_top_rules_lift.png", dpi=160)
plt.show()

print("All visualizations and summary tables exported cleanly.")
"""
    ),
]

nb = nbf.v4.new_notebook(cells=cells)
nb["metadata"]["kernelspec"] = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3",
}
with open(NB_PATH, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("Generated notebook:", NB_PATH)
