# Retail Data Mining, Anomaly Detection & Market Basket Workbench

A complete end-to-end university Data Mining project built on the real **UCI Online Retail** dataset (`541,909` transactions from a UK-based online retailer, Dec 2010 – Dec 2011), covering **Data Cleaning & Preprocessing**, **Exploratory Visualizations**, **Outlier Detection**, **Supervised Classification & Regression**, **Customer RFM Clustering**, **Apriori Association Rule Mining**, a **Streamlit GUI**, a **Jupyter Notebook**, automated **pytest** tests, and a **4-Section PDF Report**.

## Team Members (Benha National University — BNU)

| Student Name | Student ID |
| :--- | :--- |
| **Youssef Khaled Hamdy** | `23030226` |
| **Amr Mahmoud Fathy** | `23030137` |
| **Menna Emam Hassan** | `23030194` |
| **Yasmin Reda Mohamed** | `23030214` |

---

## Project Architecture & Folder Structure

```text
mining_final/
├── app.py                              # Interactive Streamlit GUI application
├── requirements.txt                    # Python dependencies
├── README.md                           # Setup, architecture, run & test instructions
├── data/
│   └── raw/
│       ├── Online_Retail.xlsx          # Original UCI Online Retail workbook (541,909 rows)
│       ├── online_retail.csv           # Fast CSV export of full UCI Online Retail dataset
│       └── online_retail_nov2011.csv   # Real November 2011 slice (84,711 rows) for fast GUI default
├── notebooks/
│   └── data_mining_analysis.ipynb      # Executed Parts 1–5 analysis notebook
├── src/
│   ├── __init__.py
│   ├── data_loader.py                  # CSV loading, encoding fallback, and schema validation
│   ├── preprocessing.py                # Missingness, duplicates, cleaning, scaling, encoding, RFM & baskets
│   ├── evaluation.py                   # Confusion matrix, Precision/Recall/F1/ROC-AUC/PR-AUC, SSE, R²/RMSE
│   ├── visualization.py                # Time-series control, Q-Q, box plots, scatter/bubble, ROC/PR, rules
│   └── models/
│       ├── __init__.py
│       ├── outlier_detection.py        # Standard Deviation, IQR, Z-Score, Mahalanobis, Isolation Forest
│       ├── supervised.py               # Logistic Regression, Decision Tree, Random Forest, KNN (+ Regressors)
│       ├── clustering.py               # K-Means (with Elbow SSE) and Hierarchical Clustering
│       └── association_rules.py        # Apriori frequent itemsets & rules (Support, Confidence, Lift)
├── scripts/
│   ├── generate_notebook.py            # Reproducible notebook generator
│   ├── build_report.py                 # Generates 4-section PDF report & submission ZIP
│   └── download_data.py                # Downloads UCI Online Retail dataset if missing
├── report/
│   ├── figures/                        # High-resolution PNG snapshots exported by the notebook
│   ├── *.csv                           # Exported model comparison, scaling, clustering & rule tables
│   └── Project_Report.pdf              # Final 4-section project report
└── tests/
    └── test_pipeline.py                # Unit and integration tests (pytest)
```

### Component Design
- **Shared Core (`src/`)**: Both the Jupyter notebook and the Streamlit GUI call the exact same `src/` modules to avoid duplicated logic.
- **Data Cleaning (`src/preprocessing.py`)**: Reports missing counts/percentages (`isnull().sum()`), strips whitespace and normalizes categories, removes exact duplicates (`duplicated()`), drops clear errors (`UnitPrice <= 0` and non-cancellation `Quantity <= 0`) while keeping valid extreme anomalies and cancellations (`IsCancelled`), demonstrates `SimpleImputer`, drops ID columns, and prepares Unscaled / `StandardScaler` / `MinMaxScaler` matrices via `ColumnTransformer`, plus Customer RFM and one-hot transaction baskets.
- **Modeling (`src/models/`)**:
  - *Outlier Detection*: Standard Deviation, IQR, Z-Score, Mahalanobis Distance, and Isolation Forest.
  - *Supervised Learning*: Logistic Regression, Decision Tree, Random Forest, K-Nearest Neighbors (plus Regression equivalents for custom CSVs).
  - *Clustering*: K-Means (with Elbow SSE curve) and Hierarchical Agglomerative Clustering (`ward`, `complete`, `average`).
  - *Association Rules*: Apriori via `mlxtend`.

---

## Installation

1. Create and activate a Python 3.10+ virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
3. *(Optional)* If `data/raw/online_retail.csv` is not present, run:
   ```powershell
   python scripts\download_data.py
   ```

---

## Running the Project

### 1. Launch the Interactive GUI (Streamlit)
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```
In the GUI you can:
- Load the bundled **UCI Online Retail** dataset with one click or upload any custom `.csv` file.
- Select **Outlier Detection**, **Classification**, **Regression**, **Clustering**, or **Association Rules (Apriori)**.
- Adjust thresholds, scaling (`StandardScaler`, `MinMaxScaler`, `None`), `k`, `min_support`, `min_confidence`, `test_size`, etc.
- Click **Run Analysis** to inspect output tables, multiple interactive charts, and full evaluation metrics.

### 2. Re-run the Jupyter Notebook (Parts 1–5)
```powershell
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks\data_mining_analysis.ipynb
```

### 3. Run Automated Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### 4. Rebuild the 4-Section PDF Report & Submission Archive
```powershell
.\.venv\Scripts\python.exe scripts\build_report.py
```
