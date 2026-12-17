"""Generate the 4-section Project_Report.pdf and package the submission archive."""

from __future__ import annotations

from pathlib import Path
import zipfile
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = ROOT / "report"
FIG_DIR = REPORT_DIR / "figures"
PDF_PATH = REPORT_DIR / "Project_Report.pdf"
SUBMISSION_DIR = ROOT / "submission"
ZIP_PATH = SUBMISSION_DIR / "Data_Mining_Project_Submission.zip"


def csv_to_table(csv_path: Path, max_col_width: float = 1.3 * inch) -> Table:
    df = pd.read_csv(csv_path)
    # Truncate very long strings for clean PDF table wrapping
    data = [list(df.columns)]
    for _, row in df.iterrows():
        formatted_row = []
        for val in row:
            if isinstance(val, float):
                formatted_row.append(f"{val:.4f}" if abs(val) < 100 else f"{val:,.2f}")
            else:
                s = str(val)
                formatted_row.append(s if len(s) <= 34 else s[:31] + "...")
        data.append(formatted_row)

    n_cols = len(df.columns)
    avail_w = 6.7 * inch
    col_w = [avail_w / n_cols] * n_cols
    tbl = Table(data, colWidths=col_w, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1d3557")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f9")]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def add_code_block(story: list, title: str, file_path: Path, styles: dict, max_lines: int = 95) -> None:
    story.append(Paragraph(escape(title), styles["Heading3"]))
    text = file_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    if len(lines) > max_lines:
        lines = lines[:max_lines] + [f"# ... ({len(lines) - max_lines} additional lines in {file_path.name}) ..."]
    wrapped_lines = []
    for line in lines:
        while len(line) > 96:
            wrapped_lines.append(line[:96])
            line = "    " + line[96:]
        wrapped_lines.append(line)
    story.append(Preformatted("\n".join(wrapped_lines), styles["CodeSmall"]))
    story.append(Spacer(1, 0.14 * inch))


def build_pdf() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=A4,
        rightMargin=0.7 * inch,
        leftMargin=0.7 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
        title="Data Mining Project Report",
    )

    base = getSampleStyleSheet()
    styles = {
        "Title": ParagraphStyle("CustomTitle", parent=base["Title"], fontSize=20, spaceAfter=12, textColor=colors.HexColor("#1d3557")),
        "Heading1": ParagraphStyle("H1", parent=base["Heading1"], fontSize=14, spaceBefore=10, spaceAfter=6, textColor=colors.HexColor("#1d3557")),
        "Heading2": ParagraphStyle("H2", parent=base["Heading2"], fontSize=11.5, spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#2a6f97")),
        "Heading3": ParagraphStyle("H3", parent=base["Heading3"], fontSize=10, spaceBefore=6, spaceAfter=3, textColor=colors.HexColor("#334155")),
        "Body": ParagraphStyle("Body", parent=base["Normal"], fontSize=9.5, leading=13.5, spaceAfter=6),
        "Caption": ParagraphStyle("Caption", parent=base["Normal"], fontSize=8.5, italic=True, alignment=1, textColor=colors.HexColor("#475569"), spaceAfter=10),
        "CodeSmall": ParagraphStyle("CodeSmall", parent=base["Code"], fontSize=6.8, leading=8.5, backColor=colors.HexColor("#f8fafc")),
    }

    story: list = []
    story.append(Paragraph("Retail Data Mining, Anomaly Detection & Market Basket Analysis", styles["Title"]))
    story.append(Paragraph("University Data Mining Project Report — Real UCI Online Retail Dataset", styles["Body"]))
    story.append(Spacer(1, 0.15 * inch))

    # -----------------------------------------------------------------------
    # Section 1: Problem Domain & Objectives
    # -----------------------------------------------------------------------
    story.append(Paragraph("Section 1: Problem Domain and Objectives", styles["Heading1"]))
    story.append(
        Paragraph(
            "<b>Problem Domain:</b> E-Commerce &amp; Retail Analytics. This project analyzes the real "
            "<b>UCI Online Retail</b> dataset (541,909 transaction line items across 38 countries, "
            "recorded between December 2010 and December 2011 for a UK-based online giftware retailer).",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Business / Real-World Objectives:</b><br/>"
            "1. <b>Operational Anomaly &amp; Cancellation Detection:</b> Cancelled orders (1.73% of valid lines) "
            "and extreme bulk transactions create revenue volatility and reverse-logistics overhead. Detecting "
            "anomalous orders supports automated order review.<br/>"
            "2. <b>Customer Segmentation:</b> Grouping active customers by Recency, Frequency, and Monetary (RFM) "
            "metrics enables targeted retention and VIP marketing.<br/>"
            "3. <b>Market Basket Cross-Selling:</b> Discovering high-lift product associations supports bundle "
            "recommendations and checkout cross-selling.",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Selected Techniques &amp; Fit:</b> We combine all four data-mining families: "
            "(i) <i>Outlier Detection</i> (Standard Deviation, IQR, Z-Score, Mahalanobis Distance, Isolation Forest) "
            "for heavy-tailed transaction values; (ii) <i>Classification</i> (Logistic Regression, Decision Tree, "
            "Random Forest, K-Nearest Neighbors) on leak-free features for imbalanced cancellation prediction; "
            "(iii) <i>Clustering</i> (K-Means &amp; Hierarchical Agglomerative) on customer RFM profiles; and "
            "(iv) <i>Association Rules</i> (Apriori) on one-hot transaction baskets.",
            styles["Body"],
        )
    )

    # -----------------------------------------------------------------------
    # Section 2: Project Steps Summary
    # -----------------------------------------------------------------------
    story.append(Paragraph("Section 2: Project Steps Summary", styles["Heading1"]))
    story.append(
        Paragraph(
            "<b>Data Cleaning &amp; Preprocessing:</b> Raw inspection revealed 541,909 rows, 1,454 missing "
            "Descriptions (0.27%), 135,080 missing CustomerIDs (24.93%), and 5,268 exact duplicate rows. "
            "Preprocessing stripped string whitespace, harmonized country labels (e.g., EIRE to Ireland), "
            "extracted the leak-free target <i>IsCancelled</i> from InvoiceNo before dropping ID-like columns, "
            "dropped missing Descriptions and duplicates, demonstrated <i>SimpleImputer(strategy='median')</i> on "
            "CustomerID alongside a binary <i>HasCustomerID</i> indicator, removed clear data errors "
            "(UnitPrice &lt;= 0 and non-cancellation Quantity &lt;= 0), and retained legitimate extreme bulk "
            "orders and cancellations (534,129 cleaned rows). Categorical variables were encoded with "
            "<i>OneHotEncoder</i> via <i>ColumnTransformer</i>, and parallel unscaled, <i>StandardScaler</i>, and "
            "<i>MinMaxScaler</i> feature matrices were built to compare scaling effects across distance-based "
            "and tree-based models.",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Modeling &amp; Evaluation Protocol:</b> Supervised models were evaluated using a stratified 80/20 "
            "train/test split with Confusion Matrix, Accuracy, Precision, Recall, F1-Score, ROC-AUC, and "
            "Precision–Recall AUC (essential under the 1.73% positive rate). Clustering models were evaluated "
            "via Sum of Squared Errors (SSE) and Silhouette Score across 4,338 customer RFM profiles. "
            "Apriori rules were mined on 4,000 transaction baskets (top 80 products) and evaluated via "
            "Support, Confidence, and Lift.",
            styles["Body"],
        )
    )

    # -----------------------------------------------------------------------
    # Section 3: Source Code
    # -----------------------------------------------------------------------
    story.append(PageBreak())
    story.append(Paragraph("Section 3: Cleaned Source Code Overview", styles["Heading1"]))
    story.append(
        Paragraph(
            "The codebase separates reusable core logic in <i>src/</i> from the Streamlit GUI (<i>app.py</i>) "
            "and Jupyter Notebook (<i>notebooks/data_mining_analysis.ipynb</i>). Key module excerpts follow:",
            styles["Body"],
        )
    )
    for title, path in [
        ("3.1 Data Cleaning & Feature Engineering (src/preprocessing.py)", ROOT / "src" / "preprocessing.py"),
        ("3.2 Outlier Detection Algorithms (src/models/outlier_detection.py)", ROOT / "src" / "models" / "outlier_detection.py"),
        ("3.3 Supervised Models & Clustering (src/models/supervised.py)", ROOT / "src" / "models" / "supervised.py"),
        ("3.4 Association Rules — Apriori (src/models/association_rules.py)", ROOT / "src" / "models" / "association_rules.py"),
        ("3.5 Streamlit GUI Application (app.py)", ROOT / "app.py"),
    ]:
        if path.exists():
            add_code_block(story, title, path, styles, max_lines=75)

    # -----------------------------------------------------------------------
    # Section 4: Visualizations & Comparison Tables
    # -----------------------------------------------------------------------
    story.append(PageBreak())
    story.append(Paragraph("Section 4: Key Visualizations and Comparison Tables", styles["Heading1"]))

    tables_spec = [
        ("Table 4.1: Outlier Detection Summary", REPORT_DIR / "outlier_summary.csv"),
        ("Table 4.2: Classification & Anomaly Detector Comparison (StandardScaler)", REPORT_DIR / "classification_comparison.csv"),
        ("Table 4.3: Effect of Feature Scaling (Unscaled vs. StandardScaler vs. MinMaxScaler)", REPORT_DIR / "scaling_comparison.csv"),
        ("Table 4.4: Customer RFM Clustering Evaluation (SSE & Silhouette)", REPORT_DIR / "clustering_summary.csv"),
        ("Table 4.5: Top 10 Apriori Association Rules Ordered by Lift", REPORT_DIR / "top_association_rules.csv"),
    ]
    for title, csv_path in tables_spec:
        if csv_path.exists():
            story.append(Paragraph(title, styles["Heading2"]))
            story.append(csv_to_table(csv_path))
            story.append(Spacer(1, 0.14 * inch))

    captions = {
        "01_timeseries_control.png": "Snapshot 1: Daily sales revenue line plot with 7-day rolling mean and +/- 2 sigma control limits.",
        "02_top10_products_bar.png": "Snapshot 2: Top 10 most frequently purchased retail products.",
        "03_class_pie.png": "Snapshot 3: Class share pie chart (Normal vs. Cancelled/Anomaly transactions).",
        "04_hist_qq_unitprice.png": "Snapshot 4: Histogram and Q-Q plot of log-transformed UnitPrice.",
        "05_boxplots_before_after.png": "Snapshot 5: Box plots of UnitPrice before and after removing negative/zero pricing errors.",
        "06_scatter_bubble.png": "Snapshot 6: 2D scatter/bubble plot of Quantity vs. UnitPrice colored by cancellation status.",
        "07_anomaly_score_threshold.png": "Snapshot 7: Z-Score |z| anomaly score distribution with decision threshold line.",
        "08_roc_curves_comparison.png": "Snapshot 8: Overlaid ROC curves comparing classifiers and unsupervised Mahalanobis score.",
        "09_pr_curves_comparison.png": "Snapshot 9: Precision–Recall curves highlighting performance under 1.73% class imbalance.",
        "10_metrics_bar_comparison.png": "Snapshot 10: Grouped bar chart of Precision, Recall, F1-Score, and ROC-AUC.",
        "11_confusion_matrix_rf.png": "Snapshot 11: Random Forest confusion matrix on the stratified test set.",
        "12_clustering_elbow.png": "Snapshot 12: K-Means Elbow curve plotting SSE across k = 2..9.",
        "13_rfm_clusters.png": "Snapshot 13: Customer RFM segments (K-Means, k = 4) plotted as Recency vs. Monetary.",
        "14_top_rules_lift.png": "Snapshot 14: Top 10 Apriori association rules ordered by Lift.",
    }
    for fname, caption in captions.items():
        fpath = FIG_DIR / fname
        if fpath.exists():
            img = Image(str(fpath), width=6.3 * inch, height=3.3 * inch, kind="proportional")
            story.append(img)
            story.append(Paragraph(caption, styles["Caption"]))

    doc.build(story)
    print(f"Built PDF report: {PDF_PATH} ({PDF_PATH.stat().st_size:,} bytes)")


def build_submission_zip() -> None:
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    include_items = [
        PDF_PATH,
        ROOT / "app.py",
        ROOT / "README.md",
        ROOT / "requirements.txt",
        ROOT / "data" / "raw" / "online_retail_nov2011.csv",
        ROOT / "notebooks" / "data_mining_analysis.ipynb",
    ]
    include_dirs = [
        ROOT / "src",
        ROOT / "scripts",
        ROOT / "tests",
        ROOT / "report" / "figures",
    ]

    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in include_items:
            if item.exists():
                zf.write(item, arcname=str(item.relative_to(ROOT)))
        for d in include_dirs:
            if not d.exists():
                continue
            for p in d.rglob("*"):
                if p.is_file() and "__pycache__" not in p.parts:
                    zf.write(p, arcname=str(p.relative_to(ROOT)))
        for csv_file in REPORT_DIR.glob("*.csv"):
            zf.write(csv_file, arcname=str(csv_file.relative_to(ROOT)))

    print(f"Built submission archive: {ZIP_PATH} ({ZIP_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_pdf()
    build_submission_zip()
