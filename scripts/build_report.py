"""Generate the 4-section Project_Report.pdf and package the submission archive."""

from __future__ import annotations

from pathlib import Path
import zipfile
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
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

TEAM_MEMBERS = [
    ("Youssef Khaled Hamdy", "23030226"),
    ("Amr Mahmoud Fathy", "23030137"),
    ("Menna Emam Hassan", "23030194"),
    ("Yasmin Reda Mohamed", "23030214"),
]

HEADER_RENAMES = {
    "antecedents_str": "Antecedents (IF)",
    "consequents_str": "Consequents (THEN)",
    "support": "Support",
    "confidence": "Confidence",
    "lift": "Lift",
}


def sanitize_code_text(text: str) -> str:
    """Replace emojis and non-ASCII symbols so Courier renders cleanly without black boxes."""
    replacements = {
        "📊": "[Dashboard]",
        "📁": "[Dataset]",
        "▶": "[Run]",
        "—": "--",
        "–": "-",
        "±": "+/-",
        "²": "^2",
        "×": "x",
        "σ": "sigma",
        "’": "'",
        "“": '"',
        "”": '"',
    }
    for src_ch, dst_ch in replacements.items():
        text = text.replace(src_ch, dst_ch)
    return text.encode("ascii", errors="replace").decode("ascii")


def draw_page_chrome(canvas, doc) -> None:
    """Draw subtle header and page number footer on content pages (page 2+)."""
    if doc.page <= 1:
        return
    canvas.saveState()
    page_w, page_h = A4
    canvas.setStrokeColor(colors.HexColor("#cbd5e1"))
    canvas.setLineWidth(0.5)
    canvas.line(0.65 * inch, page_h - 0.52 * inch, page_w - 0.65 * inch, page_h - 0.52 * inch)
    canvas.line(0.65 * inch, 0.52 * inch, page_w - 0.65 * inch, 0.52 * inch)

    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#64748b"))
    canvas.drawString(0.65 * inch, page_h - 0.44 * inch, "Benha National University (BNU) — Data Mining Project Report")
    canvas.drawRightString(page_w - 0.65 * inch, 0.36 * inch, f"Page {doc.page}")
    canvas.restoreState()


def compute_column_widths(df: pd.DataFrame, total_width: float = 6.95 * inch) -> list[float]:
    """Allocate wider columns to text fields and compact columns to numeric metrics."""
    weights: list[float] = []
    for col in df.columns:
        is_num = pd.api.types.is_numeric_dtype(df[col])
        if col in {"antecedents_str", "consequents_str"}:
            weights.append(3.1)
        elif not is_num:
            max_len = max([len(str(col))] + [len(str(v)) for v in df[col].head(20)])
            weights.append(max(1.5, min(2.6, max_len / 11.0)))
        else:
            weights.append(1.0)
    total_weight = sum(weights)
    return [total_width * (w / total_weight) for w in weights]


def csv_to_table(csv_path: Path, styles: dict) -> Table:
    """Render a CSV file as a clean, word-wrapped ReportLab Table with zero text overlap."""
    df = pd.read_csv(csv_path)
    col_widths = compute_column_widths(df)

    header_row = [
        Paragraph(escape(HEADER_RENAMES.get(str(col), str(col))), styles["TableHeader"])
        for col in df.columns
    ]
    data: list[list[Paragraph]] = [header_row]

    is_numeric_col = [pd.api.types.is_numeric_dtype(df[c]) for c in df.columns]

    for _, row in df.iterrows():
        formatted_row: list[Paragraph] = []
        for idx, val in enumerate(row):
            if isinstance(val, float) and is_numeric_col[idx]:
                if float(val).is_integer() and abs(val) >= 10:
                    txt = f"{int(round(val)):,}"
                elif abs(val) < 100:
                    txt = f"{abs(val) if abs(val) < 1e-9 else val:.4f}"
                else:
                    txt = f"{val:,.2f}"
                cell_style = styles["TableCellCenter"]
            elif is_numeric_col[idx]:
                txt = f"{int(val):,}" if isinstance(val, (int,)) else str(val)
                cell_style = styles["TableCellCenter"]
            else:
                txt = str(val)
                cell_style = (
                    styles["TableCellLeft"]
                    if len(txt) > 18 or df.columns[idx] in {"antecedents_str", "consequents_str", "Method"}
                    else styles["TableCellCenter"]
                )
            formatted_row.append(Paragraph(escape(txt), cell_style))
        data.append(formatted_row)

    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1d3557")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f9")]),
                ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return tbl


def add_code_block(story: list, title: str, file_path: Path, styles: dict) -> None:
    """Append a complete, cleanly wrapped, ASCII-safe source module to Section 3."""
    story.append(Paragraph(escape(title), styles["Heading2"]))
    raw_text = file_path.read_text(encoding="utf-8")
    clean_text = sanitize_code_text(raw_text)

    wrapped_lines: list[str] = []
    for idx, line in enumerate(clean_text.splitlines(), start=1):
        numbered = f"{idx:03d} | {line}"
        while len(numbered) > 100:
            wrapped_lines.append(numbered[:100])
            numbered = "    |     " + numbered[100:]
        wrapped_lines.append(numbered)

    # Chunk into ~55-line blocks so ReportLab paginates smoothly without huge single flowables
    chunk_size = 55
    for start in range(0, len(wrapped_lines), chunk_size):
        chunk = "\n".join(wrapped_lines[start : start + chunk_size])
        story.append(Preformatted(chunk, styles["CodeSmall"]))
    story.append(Spacer(1, 0.14 * inch))


def build_cover_page(story: list, styles: dict) -> None:
    """Add an academic cover page featuring BNU header, project title, and team members."""
    story.append(Spacer(1, 0.45 * inch))
    story.append(Paragraph("BENHA NATIONAL UNIVERSITY (BNU)", styles["UniversityBanner"]))
    story.append(Paragraph("Data Mining Course — Final Project Report", styles["CourseSubBanner"]))
    story.append(Spacer(1, 0.22 * inch))
    story.append(HRFlowable(width="100%", thickness=1.8, color=colors.HexColor("#1d3557"), spaceAfter=18))

    story.append(
        Paragraph(
            "Retail Data Mining, Anomaly Detection &amp; Market Basket Analysis",
            styles["CoverTitle"],
        )
    )
    story.append(
        Paragraph(
            "End-to-End Preprocessing, Outlier Detection, Supervised Classification &amp; Regression, "
            "Customer RFM Clustering, Apriori Association Rules, and Interactive Streamlit GUI "
            "on the Real UCI Online Retail Dataset",
            styles["CoverSubtitle"],
        )
    )
    story.append(Spacer(1, 0.35 * inch))

    # Team Members Table
    story.append(Paragraph("Submitted By — Project Team", styles["CoverSectionTitle"]))
    team_rows = [
        [
            Paragraph("#", styles["TableHeader"]),
            Paragraph("Student Name", styles["TableHeader"]),
            Paragraph("Student ID", styles["TableHeader"]),
        ]
    ]
    for i, (name, sid) in enumerate(TEAM_MEMBERS, start=1):
        team_rows.append(
            [
                Paragraph(str(i), styles["TeamCellCenter"]),
                Paragraph(f"<b>{escape(name)}</b>", styles["TeamCellLeft"]),
                Paragraph(f"<b>{escape(sid)}</b>", styles["TeamCellCenter"]),
            ]
        )

    team_tbl = Table(team_rows, colWidths=[0.6 * inch, 3.8 * inch, 1.8 * inch])
    team_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1d3557")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f9")]),
                ("GRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    story.append(team_tbl)
    story.append(Spacer(1, 0.35 * inch))

    # Deliverables & Report Structure Overview Box
    story.append(Paragraph("Report Structure &amp; Deliverables Checklist", styles["CoverSectionTitle"]))
    checklist_rows = [
        [
            Paragraph("Section / Deliverable", styles["TableHeader"]),
            Paragraph("Contents Included", styles["TableHeader"]),
        ],
        [
            Paragraph("<b>Section 1</b>", styles["TableCellCenter"]),
            Paragraph("Problem domain, real UCI Online Retail dataset overview, business objectives, and rationale for all 4 selected data-mining families.", styles["TableCellLeft"]),
        ],
        [
            Paragraph("<b>Section 2</b>", styles["TableCellCenter"]),
            Paragraph("Complete 8-step data cleaning &amp; preprocessing summary, feature scaling variants, and stratified / unsupervised evaluation protocols.", styles["TableCellLeft"]),
        ],
        [
            Paragraph("<b>Section 3</b>", styles["TableCellCenter"]),
            Paragraph("Complete, cleaned, and commented Python source code covering data loading, preprocessing, outlier detection, classification/regression, clustering, Apriori, evaluation, and Streamlit GUI.", styles["TableCellLeft"]),
        ],
        [
            Paragraph("<b>Section 4</b>", styles["TableCellCenter"]),
            Paragraph("5 quantitative comparison tables and 14 high-resolution visualization snapshots exported from the executed analysis notebook.", styles["TableCellLeft"]),
        ],
        [
            Paragraph("<b>GUI Application</b>", styles["TableCellCenter"]),
            Paragraph("Interactive Streamlit workbench (<i>app.py</i>) supporting one-click dataset loading, custom CSV uploads, parameter controls, tables, charts, and full metrics.", styles["TableCellLeft"]),
        ],
    ]
    chk_tbl = Table(checklist_rows, colWidths=[1.55 * inch, 5.4 * inch])
    chk_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2a6f97")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(chk_tbl)
    story.append(PageBreak())


def build_pdf() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=A4,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.68 * inch,
        bottomMargin=0.68 * inch,
        title="Data Mining Project Report — BNU",
        author=", ".join(name for name, _ in TEAM_MEMBERS),
    )

    base = getSampleStyleSheet()
    styles = {
        "UniversityBanner": ParagraphStyle(
            "UniversityBanner",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=16,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#2a6f97"),
            spaceAfter=4,
        ),
        "CourseSubBanner": ParagraphStyle(
            "CourseSubBanner",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10.5,
            leading=14,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#475569"),
        ),
        "CoverTitle": ParagraphStyle(
            "CoverTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=21,
            leading=26,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#1d3557"),
            spaceAfter=10,
        ),
        "CoverSubtitle": ParagraphStyle(
            "CoverSubtitle",
            parent=base["Normal"],
            fontSize=10.5,
            leading=15,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#334155"),
            spaceAfter=12,
        ),
        "CoverSectionTitle": ParagraphStyle(
            "CoverSectionTitle",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#1d3557"),
            spaceBefore=6,
            spaceAfter=8,
        ),
        "Heading1": ParagraphStyle(
            "H1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=14.5,
            leading=18,
            spaceBefore=10,
            spaceAfter=6,
            textColor=colors.HexColor("#1d3557"),
        ),
        "Heading2": ParagraphStyle(
            "H2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=14,
            spaceBefore=9,
            spaceAfter=4,
            textColor=colors.HexColor("#2a6f97"),
        ),
        "Body": ParagraphStyle(
            "Body",
            parent=base["Normal"],
            fontSize=9.5,
            leading=13.8,
            spaceAfter=6,
            textColor=colors.HexColor("#0f172a"),
        ),
        "BulletItem": ParagraphStyle(
            "BulletItem",
            parent=base["Normal"],
            fontSize=9.3,
            leading=13.4,
            leftIndent=14,
            spaceAfter=4,
            textColor=colors.HexColor("#0f172a"),
        ),
        "Caption": ParagraphStyle(
            "Caption",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8.5,
            leading=11.5,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#475569"),
            spaceBefore=3,
            spaceAfter=12,
        ),
        "CodeSmall": ParagraphStyle(
            "CodeSmall",
            parent=base["Code"],
            fontName="Courier",
            fontSize=6.6,
            leading=8.3,
            leftIndent=4,
            rightIndent=4,
            backColor=colors.HexColor("#f8fafc"),
            textColor=colors.HexColor("#0f172a"),
        ),
        "TableHeader": ParagraphStyle(
            "TableHeader",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8,
            leading=10,
            alignment=TA_CENTER,
            textColor=colors.white,
        ),
        "TableCellCenter": ParagraphStyle(
            "TableCellCenter",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=7.8,
            leading=10,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#0f172a"),
        ),
        "TableCellLeft": ParagraphStyle(
            "TableCellLeft",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=7.6,
            leading=9.8,
            alignment=TA_LEFT,
            textColor=colors.HexColor("#0f172a"),
        ),
        "TeamCellCenter": ParagraphStyle(
            "TeamCellCenter",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10,
            leading=13,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#0f172a"),
        ),
        "TeamCellLeft": ParagraphStyle(
            "TeamCellLeft",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10,
            leading=13,
            alignment=TA_LEFT,
            textColor=colors.HexColor("#0f172a"),
        ),
    }

    story: list = []

    # Cover Page
    build_cover_page(story, styles)

    # -----------------------------------------------------------------------
    # Section 1: Problem Domain & Objectives
    # -----------------------------------------------------------------------
    story.append(Paragraph("Section 1: Problem Domain and Objectives", styles["Heading1"]))
    story.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor("#cbd5e1"), spaceAfter=8))
    story.append(
        Paragraph(
            "<b>Problem Domain:</b> E-Commerce &amp; Retail Transaction Analytics. This project investigates the real "
            "<b>UCI Online Retail</b> dataset (UCI Machine Learning Repository ID 352), comprising <b>541,909</b> "
            "invoice line items across <b>38 countries</b> recorded between December 2010 and December 2011 for a "
            "UK-based non-store online giftware retailer.",
            styles["Body"],
        )
    )
    story.append(Paragraph("<b>Business / Real-World Objectives &amp; Decision Support:</b>", styles["Body"]))
    for obj in [
        "<b>1. Operational Anomaly &amp; Order Cancellation Detection:</b> Cancelled orders (invoices prefixed with 'C', representing 1.73% of valid lines) and extreme wholesale quantities introduce revenue volatility and reverse-logistics costs. Flagging high-risk transactions supports automated pre-shipment order review.",
        "<b>2. Customer Value Segmentation (RFM):</b> Segmenting active customers by Recency, Frequency, and Monetary spend supports VIP retention, churn prevention, and differentiated marketing budgets.",
        "<b>3. Market Basket Cross-Selling:</b> Mining co-purchased itemsets discovers high-lift product bundles for checkout recommendation widgets and promotional packaging.",
    ]:
        story.append(Paragraph(obj, styles["BulletItem"]))

    story.append(
        Paragraph(
            "<b>Selected Data-Mining Techniques &amp; Why They Fit the Data:</b> Rather than restricting the study "
            "to a single task, our pipeline integrates all four course families on the same dataset:<br/>"
            "&bull; <b>Outlier Detection</b> (<i>Standard Deviation, IQR, Z-Score, Mahalanobis Distance, Isolation Forest</i>): "
            "Retail quantities and monetary totals exhibit heavy right-skew where parametric fences (Std/Z-Score) and "
            "non-parametric/multivariate detectors (IQR, Mahalanobis, Isolation Forest) reveal complementary anomaly regimes.<br/>"
            "&bull; <b>Supervised Classification &amp; Regression</b> (<i>Logistic Regression, Decision Tree, Random Forest, "
            "K-Nearest Neighbors</i> + Regression counterparts): Leak-free transaction features predict binary order cancellation "
            "(<i>IsCancelled</i>) under severe class imbalance (1.73%), while regression models estimate transaction spend.<br/>"
            "&bull; <b>Clustering</b> (<i>K-Means &amp; Hierarchical Agglomerative Clustering</i>): Customer-level RFM profiles "
            "are unlabeled continuous behavioral vectors well suited to centroid and linkage clustering.<br/>"
            "&bull; <b>Association Rules</b> (<i>Apriori</i>): Multi-item retail invoices map naturally to a binary one-hot "
            "transaction basket for frequent itemset and rule discovery.",
            styles["Body"],
        )
    )

    # -----------------------------------------------------------------------
    # Section 2: Project Steps Summary
    # -----------------------------------------------------------------------
    story.append(Spacer(1, 0.1 * inch))
    story.append(Paragraph("Section 2: Project Steps Summary", styles["Heading1"]))
    story.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor("#cbd5e1"), spaceAfter=8))
    story.append(Paragraph("<b>2.1 Data Cleaning &amp; Preprocessing Pipeline (8 Required Steps):</b>", styles["Body"]))

    cleaning_steps = [
        "<b>1. Missing Value Inspection &amp; Imputation:</b> Computed per-column missing counts and percentages via <i>isnull().sum()</i> on all 541,909 raw rows, finding 1,454 missing <i>Description</i> values (0.27%) and 135,080 missing <i>CustomerID</i> values (24.93%). Rows lacking <i>Description</i> were dropped; missing <i>CustomerID</i> was captured via a binary <i>HasCustomerID</i> indicator and imputed with <i>SimpleImputer(strategy='median')</i> (and <i>most_frequent</i> for generic categorical columns).",
        "<b>2. Irrelevant &amp; ID-Like Variable Removal:</b> After deriving the target label <i>IsCancelled</i> and behavioral indicators, high-cardinality identifiers (<i>InvoiceNo</i>, <i>StockCode</i>, <i>CustomerID</i>) and any constant columns were dropped so models learn generalizable patterns.",
        "<b>3. Duplicate Detection &amp; Removal:</b> Detected and removed <b>5,268</b> exact duplicate transaction rows using <i>duplicated()</i> / <i>drop_duplicates()</i>.",
        "<b>4. Outlier Inspection &amp; Error Treatment:</b> Plotted before/after box plots and removed only clear data errors (<i>UnitPrice &lt;= 0</i> bad-debt adjustments and non-cancellation negative inventory adjustments), while preserving all legitimate extreme bulk orders and cancellations (retaining <b>534,129</b> cleaned rows).",
        "<b>5. Scaling &amp; Normalization Regimes:</b> Built three parallel feature matrices—<i>Unscaled</i>, <i>StandardScaler</i>, and <i>MinMaxScaler</i>—to quantify scaling sensitivity across linear, distance-based (KNN), and tree-based models.",
        "<b>6. Whitespace &amp; Category Harmonization:</b> Stripped leading/trailing whitespace, collapsed repeated spaces, and unified inconsistent country names (e.g., <i>EIRE -&gt; Ireland</i>, <i>RSA -&gt; South Africa</i>, <i>Unspecified -&gt; Unknown</i>).",
        "<b>7. Logical Tabular Arrangement:</b> Enforced clean row-per-sample, column-per-feature DataFrames with reset sequential indices and leak-free engineered features (<i>AbsQuantity, UnitPrice, AbsTotal, HasCustomerID, IsSpecialCode, Hour, DayOfWeek, Month, DescLength, CountryGroup</i>).",
        "<b>8. Categorical Encoding &amp; Basket Transformation:</b> Applied <i>OneHotEncoder</i> via scikit-learn's <i>ColumnTransformer</i> (plus <i>LabelEncoder</i> support) for tabular modeling, and pivoted invoice-item pairs into a boolean one-hot basket matrix (4,000 invoices &times; top 80 items) for Apriori.",
    ]
    for step_txt in cleaning_steps:
        story.append(Paragraph(step_txt, styles["BulletItem"]))

    story.append(Spacer(1, 0.06 * inch))
    story.append(
        Paragraph(
            "<b>2.2 Modeling &amp; Evaluation Protocol:</b><br/>"
            "&bull; <b>Outlier Detection:</b> Applied Standard Deviation (mean &plusmn; 3 std), IQR (1.5 &times; IQR), "
            "Z-Score (|z| &gt; 3.0), multivariate Mahalanobis Distance, and Isolation Forest (2% contamination).<br/>"
            "&bull; <b>Classification:</b> Evaluated 4 classifiers (Logistic Regression, Decision Tree, Random Forest, KNN) "
            "on a stratified 80/20 train/test split using Confusion Matrix, Accuracy, Precision, Recall, F1-Score, ROC Curve / AUC, "
            "and Precision–Recall Curve / Average Precision.<br/>"
            "&bull; <b>Clustering:</b> Applied K-Means (with Elbow SSE sweep across k = 2..9) and Hierarchical Agglomerative "
            "Clustering (Ward linkage) on 4,338 standardized customer RFM profiles, evaluated via <b>Sum of Squared Errors (SSE)</b> "
            "and Silhouette Score.<br/>"
            "&bull; <b>Association Rules:</b> Ran Apriori (min_support = 0.02, min_confidence = 0.40, min_lift = 1.20), "
            "discovering 270 frequent itemsets and 123 high-lift cross-selling rules evaluated by Support, Confidence, and Lift.",
            styles["Body"],
        )
    )

    # -----------------------------------------------------------------------
    # Section 3: Source Code (Complete & Commented)
    # -----------------------------------------------------------------------
    story.append(PageBreak())
    story.append(Paragraph("Section 3: Cleaned Source Code", styles["Heading1"]))
    story.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor("#cbd5e1"), spaceAfter=8))
    story.append(
        Paragraph(
            "The project follows a modular architecture in which both the executed Jupyter Notebook "
            "(<i>notebooks/data_mining_analysis.ipynb</i>) and the Streamlit GUI (<i>app.py</i>) invoke the same "
            "tested core modules under <i>src/</i>. Complete, cleaned, and commented source listings are provided below:",
            styles["Body"],
        )
    )

    code_modules = [
        ("3.1 Data Loading & Schema Validation (src/data_loader.py)", ROOT / "src" / "data_loader.py"),
        ("3.2 Data Cleaning, Imputation, Scaling, RFM & Baskets (src/preprocessing.py)", ROOT / "src" / "preprocessing.py"),
        ("3.3 Outlier Detection: Std Dev, IQR, Z-Score, Mahalanobis & Isolation Forest (src/models/outlier_detection.py)", ROOT / "src" / "models" / "outlier_detection.py"),
        ("3.4 Supervised Classification & Regression Models (src/models/supervised.py)", ROOT / "src" / "models" / "supervised.py"),
        ("3.5 Unsupervised Clustering: K-Means & Hierarchical with SSE (src/models/clustering.py)", ROOT / "src" / "models" / "clustering.py"),
        ("3.6 Association Rule Mining — Apriori (src/models/association_rules.py)", ROOT / "src" / "models" / "association_rules.py"),
        ("3.7 Evaluation Metrics: Confusion Matrix, ROC/PR-AUC & SSE (src/evaluation.py)", ROOT / "src" / "evaluation.py"),
        ("3.8 Interactive Streamlit GUI Application (app.py)", ROOT / "app.py"),
    ]
    for title, path in code_modules:
        if path.exists():
            add_code_block(story, title, path, styles)

    # -----------------------------------------------------------------------
    # Section 4: Visualizations & Comparison Tables
    # -----------------------------------------------------------------------
    story.append(PageBreak())
    story.append(Paragraph("Section 4: Snapshots of Key Visualizations and Comparison Tables", styles["Heading1"]))
    story.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor("#cbd5e1"), spaceAfter=8))
    story.append(
        Paragraph(
            "The tables and high-resolution figure snapshots below summarize empirical results across all four "
            "data-mining families, feature-scaling experiments, and exploratory diagnostics on the UCI Online Retail dataset.",
            styles["Body"],
        )
    )

    tables_spec = [
        ("Table 4.1: Outlier Detection Summary Across Parametric & Non-Parametric Methods", REPORT_DIR / "outlier_summary.csv"),
        ("Table 4.2: Classification & Unsupervised Anomaly Score Comparison (StandardScaler, Stratified Test Set)", REPORT_DIR / "classification_comparison.csv"),
        ("Table 4.3: Effect of Feature Scaling (Unscaled vs. StandardScaler vs. MinMaxScaler)", REPORT_DIR / "scaling_comparison.csv"),
        ("Table 4.4: Customer RFM Clustering Evaluation (Sum of Squared Errors — SSE & Silhouette)", REPORT_DIR / "clustering_summary.csv"),
        ("Table 4.5: Top 10 Apriori Association Rules Ordered by Lift", REPORT_DIR / "top_association_rules.csv"),
    ]
    for title, csv_path in tables_spec:
        if csv_path.exists():
            story.append(
                KeepTogether(
                    [
                        Paragraph(escape(title), styles["Heading2"]),
                        csv_to_table(csv_path, styles),
                        Spacer(1, 0.16 * inch),
                    ]
                )
            )

    captions = [
        ("01_timeseries_control.png", "Snapshot 1: Daily sales revenue line plot with 7-day rolling mean and +/- 2 sigma control limits."),
        ("02_top10_products_bar.png", "Snapshot 2: Bar chart of the top 10 most frequently purchased retail products."),
        ("03_class_pie.png", "Snapshot 3: Transaction class share pie chart (Normal Sale 98.3% vs. Cancelled / Anomaly 1.7%)."),
        ("04_hist_qq_unitprice.png", "Snapshot 4: Histogram and Q-Q plot of log-transformed UnitPrice illustrating right-tail skewness."),
        ("05_boxplots_before_after.png", "Snapshot 5: Box plots of UnitPrice before and after removing negative/zero pricing errors."),
        ("06_scatter_bubble.png", "Snapshot 6: 2D scatter/bubble plot of Quantity vs. UnitPrice colored by cancellation anomaly label."),
        ("07_anomaly_score_threshold.png", "Snapshot 7: Z-Score |z| anomaly score distribution with vertical decision threshold line (z = 3.0)."),
        ("08_roc_curves_comparison.png", "Snapshot 8: Overlaid ROC curves comparing supervised classifiers and Mahalanobis anomaly score on the same axes."),
        ("09_pr_curves_comparison.png", "Snapshot 9: Precision-Recall curves comparing methods under the highly imbalanced 1.73% positive rate."),
        ("10_metrics_bar_comparison.png", "Snapshot 10: Grouped bar chart comparing Precision, Recall, F1-Score, and ROC-AUC across methods."),
        ("11_confusion_matrix_rf.png", "Snapshot 11: Random Forest confusion matrix on the stratified 20% test set."),
        ("12_clustering_elbow.png", "Snapshot 12: K-Means Elbow curve plotting Sum of Squared Errors (SSE) across k = 2..9."),
        ("13_rfm_clusters.png", "Snapshot 13: Customer RFM segments (K-Means, k = 4) plotted as Recency vs. Monetary spend."),
        ("14_top_rules_lift.png", "Snapshot 14: Horizontal bar chart of the top 10 Apriori association rules ranked by Lift."),
    ]
    for fname, caption in captions:
        fpath = FIG_DIR / fname
        if fpath.exists():
            img = Image(str(fpath), width=6.35 * inch, height=3.35 * inch, kind="proportional")
            story.append(
                KeepTogether(
                    [
                        img,
                        Paragraph(escape(caption), styles["Caption"]),
                    ]
                )
            )

    doc.build(story, onFirstPage=draw_page_chrome, onLaterPages=draw_page_chrome)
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
            for p in sorted(d.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:
                    zf.write(p, arcname=str(p.relative_to(ROOT)))
        for csv_file in sorted(REPORT_DIR.glob("*.csv")):
            zf.write(csv_file, arcname=str(csv_file.relative_to(ROOT)))

    print(f"Built submission archive: {ZIP_PATH} ({ZIP_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_pdf()
    build_submission_zip()
