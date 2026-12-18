"""Streamlit GUI for the Retail Data Mining & Anomaly Detection Platform."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from src.data_loader import (
    FULL_DATASET_PATH,
    DataValidationError,
    detect_schema,
    is_retail_dataset,
    load_csv,
    load_default_dataset,
)
from src.evaluation import evaluate_classification, evaluate_regression
from src.models.association_rules import run_apriori
from src.models.clustering import compute_kmeans_elbow, run_hierarchical, run_kmeans
from src.models.outlier_detection import (
    iqr_outliers,
    isolation_forest_outliers,
    mahalanobis_outliers,
    std_dev_outliers,
    zscore_outliers,
)
from src.models.supervised import (
    CLASSIFIER_REGISTRY,
    REGRESSOR_REGISTRY,
    train_classifier,
    train_regressor,
)
from src.preprocessing import (
    build_customer_rfm,
    build_feature_matrices,
    build_transaction_basket,
    clean_generic_dataset,
    clean_retail_dataset,
    missingness_report,
)
from src import visualization as viz

st.set_page_config(
    page_title="Data Mining Workbench — UCI Online Retail",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Data Mining & Anomaly Detection Workbench")
st.caption(
    "Interactive platform supporting Outlier Detection, Supervised Classification/Regression, "
    "Clustering (K-Means & Hierarchical), and Association Rules (Apriori)."
)

# ---------------------------------------------------------------------------
# Sidebar: 1. Data Loading
# ---------------------------------------------------------------------------
st.sidebar.header("1. Load Dataset")
data_source = st.sidebar.radio(
    "Choose data source",
    ["Default Real Dataset (UCI Online Retail)", "Upload Custom CSV"],
)

if "raw_df" not in st.session_state:
    st.session_state.raw_df = None
    st.session_state.dataset_label = None

if data_source == "Default Real Dataset (UCI Online Retail)":
    has_full_csv = FULL_DATASET_PATH.exists()
    if has_full_csv:
        use_full = st.sidebar.checkbox("Use full 541k dataset (slower)", value=False)
    else:
        use_full = False
        st.sidebar.caption(
            "Using bundled Nov 2011 real slice (84,711 rows). "
            "Run `python scripts/download_data.py` to download the full 541k dataset."
        )
    if st.sidebar.button("Load Default Dataset", width="stretch") or st.session_state.raw_df is None:
        try:
            st.session_state.raw_df = load_default_dataset(full=use_full)
            st.session_state.dataset_label = (
                "UCI Online Retail (Full — 541,909 rows)"
                if (use_full and has_full_csv)
                else "UCI Online Retail (Nov 2011 Real Slice — 84,711 rows)"
            )
        except Exception as exc:
            st.sidebar.error(f"Failed to load default dataset: {exc}")
else:
    uploaded = st.sidebar.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded is not None:
        try:
            st.session_state.raw_df = load_csv(uploaded)
            st.session_state.dataset_label = f"Uploaded: {uploaded.name}"
        except (DataValidationError, Exception) as exc:
            st.sidebar.error(f"Invalid CSV file: {exc}")

raw_df: pd.DataFrame | None = st.session_state.raw_df
if raw_df is None:
    st.info("Load the default dataset or upload a CSV file from the sidebar to begin.")
    st.stop()

retail_mode = is_retail_dataset(raw_df)

# Data Overview Expander
with st.expander(f"📁 Dataset Overview — {st.session_state.dataset_label} ({raw_df.shape[0]:,} rows × {raw_df.shape[1]} cols)", expanded=False):
    col_a, col_b = st.columns([1.3, 1])
    with col_a:
        st.subheader("Sample Rows (Raw)")
        st.dataframe(raw_df.head(10), width="stretch")
    with col_b:
        st.subheader("Missingness & Schema Report")
        st.dataframe(missingness_report(raw_df), width="stretch")

# ---------------------------------------------------------------------------
# Sidebar: 2. Method & Parameter Selection
# ---------------------------------------------------------------------------
st.sidebar.header("2. Method & Parameters")
family = st.sidebar.selectbox(
    "Analysis Family",
    ["Outlier Detection", "Classification", "Regression", "Clustering", "Association Rules (Apriori)"],
)

scaling_label = st.sidebar.selectbox(
    "Feature Scaling",
    ["StandardScaler", "MinMaxScaler", "None (Unscaled)"],
)
scaling_key = {"StandardScaler": "standard", "MinMaxScaler": "minmax", "None (Unscaled)": "none"}[scaling_label]

# Clean dataset according to schema
if retail_mode:
    clean_df, audit = clean_retail_dataset(raw_df, keep_invoice_col=False)
    default_features = [
        "AbsQuantity", "UnitPrice", "AbsTotal", "HasCustomerID",
        "IsSpecialCode", "Hour", "DayOfWeek", "Month", "DescLength", "CountryGroup",
    ]
    default_target = "IsCancelled"
else:
    clean_df, audit = clean_generic_dataset(raw_df)
    schema = detect_schema(clean_df)
    default_features = [c for c in clean_df.columns if c != clean_df.columns[-1]]
    default_target = clean_df.columns[-1]

# Family-specific controls
params: dict[str, object] = {}
if family == "Outlier Detection":
    method = st.sidebar.selectbox(
        "Outlier Method",
        ["Z-Score", "Standard Deviation", "IQR", "Mahalanobis Distance", "Isolation Forest"],
    )
    num_cols = clean_df.select_dtypes(include=["number"]).columns.tolist()
    if not num_cols:
        st.error("No numeric columns available for outlier detection.")
        st.stop()
    if method in {"Z-Score", "Standard Deviation", "IQR"}:
        default_col = "AbsTotal" if "AbsTotal" in num_cols else num_cols[0]
        params["feature_col"] = st.sidebar.selectbox("Numeric Feature", num_cols, index=num_cols.index(default_col))
        if method == "IQR":
            params["threshold"] = st.sidebar.slider("IQR Factor (k)", 0.5, 4.0, 1.5, 0.1)
        else:
            params["threshold"] = st.sidebar.slider("Std / Z Threshold", 1.5, 5.0, 3.0, 0.1)
    else:
        default_multi = [c for c in ["AbsQuantity", "UnitPrice", "AbsTotal"] if c in num_cols] or num_cols[: min(3, len(num_cols))]
        params["feature_cols"] = st.sidebar.multiselect("Multivariate Numeric Features", num_cols, default=default_multi)
        if method == "Mahalanobis Distance":
            params["threshold"] = st.sidebar.slider("Mahalanobis Threshold", 2.0, 8.0, 3.5, 0.1)
        else:
            params["contamination"] = st.sidebar.slider("Contamination Rate", 0.005, 0.15, 0.02, 0.005)
    params["scatter_x"] = st.sidebar.selectbox("Scatter X-axis", num_cols, index=0)
    params["scatter_y"] = st.sidebar.selectbox("Scatter Y-axis", num_cols, index=min(1, len(num_cols) - 1))

elif family == "Classification":
    method = st.sidebar.selectbox("Classifier", list(CLASSIFIER_REGISTRY.keys()))
    all_cols = clean_df.columns.tolist()
    target_idx = all_cols.index(default_target) if default_target in all_cols else len(all_cols) - 1
    params["target_col"] = st.sidebar.selectbox("Target Column", all_cols, index=target_idx)
    avail_feats = [c for c in all_cols if c != params["target_col"] and not pd.api.types.is_datetime64_any_dtype(clean_df[c])]
    default_sel = [c for c in default_features if c in avail_feats] or avail_feats[: min(8, len(avail_feats))]
    params["feature_cols"] = st.sidebar.multiselect("Input Features", avail_feats, default=default_sel)
    params["test_size"] = st.sidebar.slider("Test Split Size", 0.1, 0.4, 0.2, 0.05)
    params["threshold"] = st.sidebar.slider("Decision Threshold (Binary)", 0.1, 0.9, 0.5, 0.05)
    if method == "Random Forest":
        params["n_estimators"] = st.sidebar.slider("Number of Trees", 30, 250, 100, 10)
        params["max_depth"] = st.sidebar.slider("Max Depth", 3, 25, 12, 1)
    elif method == "Decision Tree":
        params["max_depth"] = st.sidebar.slider("Max Depth", 2, 20, 8, 1)
    elif method == "K-Nearest Neighbors":
        params["n_neighbors"] = st.sidebar.slider("Neighbors (k)", 3, 25, 7, 2)
    elif method == "Logistic Regression":
        params["C"] = st.sidebar.slider("Regularization C", 0.1, 5.0, 1.0, 0.1)

elif family == "Regression":
    method = st.sidebar.selectbox("Regressor", list(REGRESSOR_REGISTRY.keys()))
    num_cols = clean_df.select_dtypes(include=["number"]).columns.tolist()
    if len(num_cols) < 2:
        st.error("Regression requires at least 2 numeric columns.")
        st.stop()
    default_reg_target = "AbsTotal" if "AbsTotal" in num_cols else num_cols[-1]
    params["target_col"] = st.sidebar.selectbox("Numeric Target", num_cols, index=num_cols.index(default_reg_target))
    avail_feats = [c for c in clean_df.columns if c != params["target_col"] and not pd.api.types.is_datetime64_any_dtype(clean_df[c])]
    default_sel = [c for c in avail_feats if c not in {"SignedTotal", "AbsQuantity"}][:6] or avail_feats[:4]
    params["feature_cols"] = st.sidebar.multiselect("Input Features", avail_feats, default=default_sel)
    params["test_size"] = st.sidebar.slider("Test Split Size", 0.1, 0.4, 0.2, 0.05)

elif family == "Clustering":
    method = st.sidebar.selectbox("Clustering Method", ["K-Means", "Hierarchical"])
    if retail_mode:
        use_rfm = st.sidebar.checkbox("Aggregate to Customer RFM Features (Recommended)", value=True)
        params["use_rfm"] = use_rfm
    else:
        params["use_rfm"] = False
    params["n_clusters"] = st.sidebar.slider("Number of Clusters (k)", 2, 10, 4, 1)
    if method == "Hierarchical":
        params["linkage"] = st.sidebar.selectbox("Linkage Criterion", ["ward", "complete", "average"])

else:  # Association Rules
    method = "Apriori"
    params["min_support"] = st.sidebar.slider("Minimum Support", 0.005, 0.20, 0.02, 0.005)
    params["min_confidence"] = st.sidebar.slider("Minimum Confidence", 0.10, 0.95, 0.40, 0.05)
    params["min_lift"] = st.sidebar.slider("Minimum Lift", 1.0, 5.0, 1.2, 0.1)
    params["top_n_items"] = st.sidebar.slider("Top Frequent Items in Basket", 20, 150, 80, 10)
    params["sort_metric"] = st.sidebar.selectbox("Rank Rules By", ["lift", "confidence", "support"])

run_clicked = st.sidebar.button("▶ Run Analysis", type="primary", width="stretch")

# ---------------------------------------------------------------------------
# 3. Execution & Results Display
# ---------------------------------------------------------------------------
if not run_clicked:
    st.info("Configure your method and parameters in the sidebar, then click **Run Analysis**.")
    st.stop()

try:
    if family == "Outlier Detection":
        st.header(f"Outlier Detection Results — {method}")
        sample_df = clean_df.sample(min(len(clean_df), 40000), random_state=42).reset_index(drop=True)
        if method == "Z-Score":
            res = zscore_outliers(sample_df[params["feature_col"]], threshold=float(params["threshold"]))
        elif method == "Standard Deviation":
            res = std_dev_outliers(sample_df[params["feature_col"]], n_std=float(params["threshold"]))
        elif method == "IQR":
            res = iqr_outliers(sample_df[params["feature_col"]], factor=float(params["threshold"]))
        elif method == "Mahalanobis Distance":
            if not params["feature_cols"]:
                raise ValueError("Select at least one numeric feature for Mahalanobis Distance.")
            mat = build_feature_matrices(sample_df, params["feature_cols"], scaling=scaling_key)["X"]
            res = mahalanobis_outliers(mat, threshold=float(params["threshold"]))
        else:
            if not params["feature_cols"]:
                raise ValueError("Select at least one numeric feature for Isolation Forest.")
            mat = build_feature_matrices(sample_df, params["feature_cols"], scaling=scaling_key)["X"]
            res = isolation_forest_outliers(mat, contamination=float(params["contamination"]))

        m1, m2, m3 = st.columns(3)
        m1.metric("Records Evaluated", f"{len(sample_df):,}")
        m2.metric("Outliers Flagged", f"{res['n_outliers']:,}")
        m3.metric("Outlier Rate", f"{res['outlier_pct']:.2f}%")

        out_table = sample_df.copy()
        out_table["AnomalyScore"] = np.round(res["scores"], 4)
        out_table["IsOutlier"] = res["flags"]
        st.subheader("Top Flagged Anomalies")
        st.dataframe(out_table.sort_values("AnomalyScore", ascending=False).head(50), width="stretch")

        c1, c2 = st.columns(2)
        with c1:
            fig_score = viz.plot_anomaly_score_histogram(res["scores"], res["threshold"], method_name=method)
            st.pyplot(fig_score)
        with c2:
            fig_sc = viz.plot_scatter_bubble(
                out_table,
                x_col=str(params["scatter_x"]),
                y_col=str(params["scatter_y"]),
                color_col="IsOutlier",
                title=f"2D Scatter Colored by {method} Outlier Flag",
            )
            st.pyplot(fig_sc)

    elif family == "Classification":
        st.header(f"Classification Results — {method} ({scaling_label})")
        if not params["feature_cols"]:
            raise ValueError("Select at least one input feature.")
        work_df = clean_df
        if len(work_df) > 40000:
            work_df = work_df.sample(40000, random_state=42)
        bundle = build_feature_matrices(
            work_df,
            feature_cols=list(params["feature_cols"]),
            target_col=str(params["target_col"]),
            scaling=scaling_key,
            test_size=float(params["test_size"]),
        )
        res = train_classifier(
            method,
            bundle["X_train"],
            bundle["y_train"],
            bundle["X_test"],
            threshold=float(params["threshold"]),
            n_estimators=params.get("n_estimators", 120),
            max_depth=params.get("max_depth", 10),
            n_neighbors=params.get("n_neighbors", 7),
            C=params.get("C", 1.0),
        )
        ev = evaluate_classification(bundle["y_test"], res["y_pred"], res["y_score"])

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Accuracy", f"{ev['accuracy']:.4f}")
        c2.metric("Precision", f"{ev['precision']:.4f}")
        c3.metric("Recall", f"{ev['recall']:.4f}")
        c4.metric("F1-Score", f"{ev['f1']:.4f}")
        c5.metric("ROC-AUC", f"{ev['roc_auc']:.4f}" if ev["roc_auc"] is not None else "N/A")

        pred_df = pd.DataFrame({
            "TrueLabel": bundle["y_test"].values,
            "PredictedLabel": res["y_pred"],
        })
        if res["y_score"] is not None and np.ndim(res["y_score"]) == 1:
            pred_df["PositiveProbability"] = np.round(res["y_score"], 4)
        st.subheader("Prediction Sample (Test Set)")
        st.dataframe(pred_df.head(50), width="stretch")

        p1, p2 = st.columns(2)
        with p1:
            st.pyplot(viz.plot_confusion_matrix(ev["confusion_matrix"], title=f"{method} Confusion Matrix"))
        with p2:
            if ev["roc_curve"] is not None:
                st.pyplot(viz.plot_roc_curves_comparison({method: ev}, title=f"{method} ROC Curve"))
            else:
                plot_df = bundle["X_test"].iloc[:, :2].copy()
                plot_df["PredictedLabel"] = res["y_pred"]
                st.pyplot(viz.plot_scatter_bubble(plot_df, plot_df.columns[0], plot_df.columns[1], "PredictedLabel"))

    elif family == "Regression":
        st.header(f"Regression Results — {method} ({scaling_label})")
        if not params["feature_cols"]:
            raise ValueError("Select at least one input feature.")
        work_df = clean_df.sample(min(len(clean_df), 40000), random_state=42)
        bundle = build_feature_matrices(
            work_df,
            feature_cols=list(params["feature_cols"]),
            target_col=str(params["target_col"]),
            scaling=scaling_key,
            test_size=float(params["test_size"]),
        )
        res = train_regressor(method, bundle["X_train"], bundle["y_train"], bundle["X_test"])
        ev = evaluate_regression(bundle["y_test"], res["y_pred"])

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("RMSE", f"{ev['rmse']:.4f}")
        c2.metric("MAE", f"{ev['mae']:.4f}")
        c3.metric("R² Score", f"{ev['r2']:.4f}")
        c4.metric("SSE", f"{ev['sse']:,.2f}")

        pred_df = pd.DataFrame({
            "Actual": np.round(bundle["y_test"].values, 4),
            "Predicted": np.round(res["y_pred"], 4),
            "Residual": np.round(bundle["y_test"].values - res["y_pred"], 4),
        })
        st.dataframe(pred_df.head(50), width="stretch")

        p1, p2 = st.columns(2)
        with p1:
            fig_act, ax = plt.subplots(figsize=(6.5, 4.5))
            sub = pred_df.sample(min(len(pred_df), 2500), random_state=42)
            ax.scatter(sub["Actual"], sub["Predicted"], alpha=0.5, color="#1f77b4")
            lims = [min(sub["Actual"].min(), sub["Predicted"].min()), max(sub["Actual"].max(), sub["Predicted"].max())]
            ax.plot(lims, lims, "r--")
            ax.set_title("Actual vs. Predicted")
            ax.set_xlabel("Actual")
            ax.set_ylabel("Predicted")
            st.pyplot(fig_act)
        with p2:
            fig_res, ax2 = plt.subplots(figsize=(6.5, 4.5))
            sns.histplot(pred_df["Residual"], bins=40, kde=True, ax=ax2, color="#e76f51")
            ax2.set_title("Residual Error Distribution")
            st.pyplot(fig_res)

    elif family == "Clustering":
        st.header(f"Clustering Results — {method} (k={params['n_clusters']}, {scaling_label})")
        if params.get("use_rfm"):
            cluster_df = build_customer_rfm(raw_df)
            feat_cols = ["Recency", "Frequency", "Monetary", "TotalItems", "UniqueProducts"]
        else:
            cluster_df = clean_df.sample(min(len(clean_df), 5000), random_state=42).reset_index(drop=True)
            feat_cols = cluster_df.select_dtypes(include=["number"]).columns.tolist()[:6]

        if len(feat_cols) < 2:
            raise ValueError("Clustering requires at least 2 numeric features.")

        mat_bundle = build_feature_matrices(cluster_df, feat_cols, target_col=None, scaling=scaling_key)
        X_mat = mat_bundle["X"]

        if method == "K-Means":
            res = run_kmeans(X_mat, n_clusters=int(params["n_clusters"]))
            elbow_df = compute_kmeans_elbow(X_mat, k_values=list(range(2, 10)))
            assigned_df = cluster_df.copy()
        else:
            res = run_hierarchical(X_mat, n_clusters=int(params["n_clusters"]), linkage=str(params["linkage"]), max_samples=2500)
            idx = res["sampled_indices"]
            assigned_df = cluster_df.iloc[idx].copy() if idx is not None else cluster_df.copy()
            elbow_df = None

        assigned_df["Cluster"] = res["labels"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Sum of Squared Errors (SSE)", f"{res['metrics']['sse']:,.2f}")
        sil = res["metrics"].get("silhouette")
        m2.metric("Silhouette Score", f"{sil:.4f}" if sil is not None else "N/A")
        m3.metric("Clusters", str(res["metrics"]["n_clusters"]))

        st.subheader("Cluster Assignments (Preview)")
        st.dataframe(assigned_df.head(50), width="stretch")

        p1, p2 = st.columns(2)
        with p1:
            if elbow_df is not None:
                st.pyplot(viz.plot_clustering_elbow(elbow_df))
            else:
                st.pyplot(viz.plot_top_categories_bar(assigned_df["Cluster"], top_n=10, title="Cluster Size Distribution", horizontal=False))
        with p2:
            x_c, y_c = feat_cols[0], feat_cols[1]
            st.pyplot(viz.plot_scatter_bubble(assigned_df, x_col=x_c, y_col=y_c, color_col="Cluster", title=f"{method}: {x_c} vs. {y_c}"))

    else:  # Association Rules (Apriori)
        st.header("Association Rule Mining — Apriori")
        if retail_mode:
            basket = build_transaction_basket(raw_df, top_n_items=int(params["top_n_items"]), max_invoices=4000)
        else:
            # Support custom basket CSV (boolean/0-1 columns) or invoice/item pairs
            if {"InvoiceNo", "Description"}.issubset(raw_df.columns):
                basket = build_transaction_basket(raw_df, top_n_items=int(params["top_n_items"]))
            else:
                num_bool = raw_df.select_dtypes(include=["number", "bool"]).copy()
                if num_bool.empty:
                    raise ValueError("For custom Apriori CSVs, provide either InvoiceNo/Description columns or binary item columns.")
                basket = (num_bool > 0)

        res = run_apriori(
            basket,
            min_support=float(params["min_support"]),
            min_confidence=float(params["min_confidence"]),
            min_lift=float(params["min_lift"]),
        )
        rules_df = res["rules"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Basket Transactions", f"{basket.shape[0]:,}")
        c2.metric("Frequent Itemsets", f"{res['n_itemsets']:,}")
        c3.metric("Association Rules", f"{res['n_rules']:,}")

        if rules_df.empty:
            st.warning("No rules met the current support/confidence/lift thresholds. Try lowering Minimum Support or Confidence.")
        else:
            display_cols = ["antecedents_str", "consequents_str", "support", "confidence", "lift"]
            st.subheader("Discovered Association Rules")
            st.dataframe(rules_df[display_cols].head(50), width="stretch")

            p1, p2 = st.columns(2)
            with p1:
                st.pyplot(viz.plot_top_rules_bar(rules_df, metric=str(params["sort_metric"]), top_n=10))
            with p2:
                fig_sc, ax = plt.subplots(figsize=(7, 4.8))
                sc = ax.scatter(rules_df["support"], rules_df["confidence"], c=rules_df["lift"], cmap="viridis", alpha=0.8, s=60)
                fig_sc.colorbar(sc, ax=ax, label="Lift")
                ax.set_title("Rule Support vs. Confidence (Colored by Lift)", fontweight="bold")
                ax.set_xlabel("Support")
                ax.set_ylabel("Confidence")
                st.pyplot(fig_sc)

except Exception as exc:
    st.error(f"Analysis failed: {exc}")
