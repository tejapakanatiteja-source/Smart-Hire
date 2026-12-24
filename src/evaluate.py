"""Evaluation metrics aggregation and figure generation for reports and Streamlit."""

from pathlib import Path  # Import Path for filesystem output paths.
from typing import Any, Dict, List, Optional, Sequence, Tuple  # Import type annotations used across plotting functions.

import pymupdf  # Import PyMuPDF to rasterize vector ReportLab PDF drawings into PNGs.
import numpy as np  # Import NumPy for confusion matrix normalization math.
import pandas as pd  # Import pandas for DataFrame sampling and series iteration.
from reportlab.graphics.shapes import Circle, Drawing, Line, Polygon, Rect, String  # Import vector drawing primitives.
from reportlab.lib import colors  # Import ReportLab color helpers.

from src.config import FIGURES_DIR, ensure_project_dirs  # Import figures directory path and dir creation helper.


def _save_drawing_as_png(drawing: Drawing, out_path: Path, scale: float = 2.0) -> Path:  # Rasterize Drawing to PNG.
    """Render a ReportLab vector Drawing to a crisp PNG via PyMuPDF."""
    pdf_bytes = drawing.asString("pdf")  # Render the vector drawing to in-memory PDF bytes.
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")  # Open PDF byte stream with PyMuPDF.
    page = doc[0]  # Select the single rendered page containing the chart.
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)  # Rasterize page at given scale without alpha channel.
    pix.save(str(out_path))  # Write the rendered PNG image to disk.
    doc.close()  # Release PyMuPDF document resources.
    return out_path  # Return the saved PNG file path.


def plot_horizontal_bars(  # Render a reusable horizontal bar chart and save as PNG.
    title: str,  # Chart heading displayed at the top.
    labels: Sequence[str],  # Category labels listed along the y-axis.
    values: Sequence[float],  # Numeric bar lengths corresponding to labels.
    out_path: Path,  # Destination PNG path.
    bar_color: colors.Color = colors.HexColor("#1f5a99"),  # Default fill color for bars.
    value_fmt: str = "{:.0f}",  # Format string for numeric value labels beside bars.
) -> Path:  # Return path to the generated PNG image.
    """Create a horizontal bar chart PNG."""
    n = max(len(labels), 1)  # Ensure at least 1 row height even for empty inputs.
    width = 760  # Total canvas width in points.
    row_h = 24  # Vertical height allocated per bar row.
    top_pad = 54  # Top margin reserved for title.
    bottom_pad = 36  # Bottom margin below the last bar.
    left_pad = 220  # Left margin reserved for text labels.
    right_pad = 75  # Right margin reserved for value annotations.
    height = top_pad + n * row_h + bottom_pad  # Compute total canvas height dynamically.

    d = Drawing(width, height)  # Create ReportLab vector drawing canvas.
    d.add(Rect(0, 0, width, height, fillColor=colors.white, strokeColor=None))  # Fill white chart background.
    d.add(String(24, height - 30, title, fontName="Helvetica-Bold", fontSize=14, fillColor=colors.HexColor("#0f172a")))  # Draw chart title.

    max_val = max(values) if values else 1.0  # Find maximum value for scaling bars.
    max_val = max(max_val, 1e-6)  # Guard against division by zero when all values are 0.
    plot_w = width - left_pad - right_pad  # Compute available horizontal bar width.

    for i, (lbl, val) in enumerate(zip(labels, values)):  # Draw each row's label, bar, and value text.
        y = height - top_pad - (i + 1) * row_h + 5  # Compute vertical baseline coordinate (top to bottom).
        short_lbl = (str(lbl)[:28] + "...") if len(str(lbl)) > 31 else str(lbl)  # Truncate long labels with ellipsis.
        d.add(String(18, y + 4, short_lbl, fontName="Helvetica", fontSize=9.5, fillColor=colors.HexColor("#334155")))  # Draw row label.
        bar_w = max(2.0, (float(val) / max_val) * plot_w)  # Scale bar width proportionally with 2pt minimum visibility.
        d.add(Rect(left_pad, y, bar_w, 14, fillColor=bar_color, strokeColor=None))  # Draw filled horizontal bar.
        d.add(  # Add numeric value label directly to the right of the bar.
            String(  # Create text graphic showing formatted bar value.
                left_pad + bar_w + 8,  # Position label 8pt past right edge of bar.
                y + 4,  # Vertically center label relative to the bar.
                value_fmt.format(val),  # Format numeric value using value_fmt.
                fontName="Helvetica-Bold",  # Use bold Helvetica font.
                fontSize=9,  # Set font size to 9pt.
                fillColor=colors.HexColor("#0f172a"),  # Use dark slate text color.
            )
        )

    return _save_drawing_as_png(d, out_path)  # Rasterize and save the completed bar chart PNG.


def plot_confusion_matrix(  # Render a row-normalized confusion matrix heatmap as PNG.
    cm: List[List[int]],  # Raw integer confusion matrix counts.
    classes: Sequence[str],  # Ordered class label names matching rows/columns.
    title: str,  # Title rendered at the top of the heatmap.
    out_path: Path,  # Destination PNG file path.
) -> Path:  # Return path to the generated PNG image.
    """Render a normalized confusion matrix heatmap as PNG."""
    mat = np.asarray(cm, dtype=float)  # Convert nested count list to float NumPy matrix.
    row_sums = mat.sum(axis=1, keepdims=True)  # Compute per-class true totals for row normalization.
    norm_mat = np.divide(mat, np.where(row_sums == 0, 1.0, row_sums))  # Normalize rows safely without zero division.
    n = len(classes)  # Number of classes along each axis.

    cell = 20 if n > 12 else 65  # Use compact cells for many classes, larger cells otherwise.
    left_pad = 155 if n > 12 else 110  # Reserve left space for row class names.
    bottom_pad = 140 if n > 12 else 70  # Reserve bottom space for column class names.
    top_pad = 50  # Top padding for title.
    right_pad = 30  # Right margin padding.
    width = left_pad + n * cell + right_pad  # Compute total figure width.
    height = top_pad + n * cell + bottom_pad  # Compute total figure height.

    d = Drawing(width, height)  # Initialize ReportLab drawing canvas.
    d.add(Rect(0, 0, width, height, fillColor=colors.white, strokeColor=None))  # Fill canvas with white background.
    d.add(String(20, height - 30, title, fontName="Helvetica-Bold", fontSize=13, fillColor=colors.HexColor("#0f172a")))  # Draw chart title.

    for r in range(n):  # Iterate over true-class rows.
        y = height - top_pad - (r + 1) * cell  # Compute bottom y-coordinate for row r.
        lbl = str(classes[r])[:20]  # Truncate row label to 20 characters for alignment.
        d.add(String(12, y + cell * 0.35, lbl, fontName="Helvetica", fontSize=7.5 if n > 12 else 10, fillColor=colors.HexColor("#1e293b")))  # Draw row label.
        for c in range(n):  # Iterate over predicted-class columns.
            x = left_pad + c * cell  # Compute left x-coordinate for column c.
            v = float(norm_mat[r, c])  # Fetch row-normalized intensity in [0, 1].
            # Interpolate from #f1f5f9 to #1d4ed8
            red = int(241 - v * (241 - 29))  # Compute interpolated red channel.
            green = int(245 - v * (245 - 78))  # Compute interpolated green channel.
            blue = int(249 - v * (249 - 216))  # Compute interpolated blue channel.
            fill = colors.Color(red / 255.0, green / 255.0, blue / 255.0)  # Build normalized ReportLab RGB color.
            d.add(Rect(x, y, cell, cell, fillColor=fill, strokeColor=colors.HexColor("#cbd5e1"), strokeWidth=0.4))  # Draw heatmap cell rectangle.
            if n <= 12 or mat[r, c] > 0:  # Display raw count for small matrices or nonzero cells.
                txt_col = colors.white if v > 0.5 else colors.HexColor("#0f172a")  # Pick high-contrast text color.
                d.add(  # Add cell count annotation.
                    String(  # Create text element centered inside the cell.
                        x + cell * 0.28,  # Horizontal offset inside cell.
                        y + cell * 0.32,  # Vertical offset inside cell.
                        str(int(mat[r, c])),  # Format integer count text.
                        fontName="Helvetica-Bold",  # Bold font for readability.
                        fontSize=6.5 if n > 12 else 10,  # Scale font to fit compact or wide cells.
                        fillColor=txt_col,  # Apply contrasting foreground color.
                    )
                )

    # Column labels along bottom
    for c in range(n):  # Draw predicted-class labels beneath each column.
        x = left_pad + c * cell + 3  # Position label near left edge of column c.
        lbl = str(classes[c])[:12]  # Truncate column label to 12 characters.
        d.add(String(x, bottom_pad - 18 - (c % 2) * 11, lbl, fontName="Helvetica", fontSize=6.5 if n > 12 else 9.5, fillColor=colors.HexColor("#334155")))  # Stagger odd/even labels vertically to avoid overlap.

    return _save_drawing_as_png(d, out_path)  # Render confusion matrix canvas to PNG.


def plot_elbow_and_silhouette(k_eval: List[Dict[str, Any]], out_path: Path) -> Path:  # Plot K-Means selection curves.
    """Plot Elbow (Inertia) and Silhouette Score side-by-side."""
    width, height = 820, 340  # Define fixed landscape canvas dimensions.
    d = Drawing(width, height)  # Create ReportLab drawing canvas.
    d.add(Rect(0, 0, width, height, fillColor=colors.white, strokeColor=None))  # Fill white background.
    d.add(String(24, height - 28, "K-Means Cluster Selection: Elbow Method & Silhouette Score", fontName="Helvetica-Bold", fontSize=13, fillColor=colors.HexColor("#0f172a")))  # Draw figure title.

    ks = [item["k"] for item in k_eval]  # Extract evaluated cluster counts k.
    inertias = [item["inertia"] for item in k_eval]  # Extract K-Means inertia values per k.
    sils = [item["silhouette"] for item in k_eval]  # Extract silhouette scores per k.

    panels = [  # Configure left (Inertia) and right (Silhouette) chart panels.
        ("Inertia (Lower = Tighter)", inertias, 55, 375, colors.HexColor("#2563eb"), "{:.0f}"),  # Left panel config.
        ("Silhouette Score (Higher = Better)", sils, 455, 780, colors.HexColor("#059669"), "{:.3f}"),  # Right panel config.
    ]

    for panel_title, vals, x0, x1, col, fmt in panels:  # Render each line chart panel.
        y0, y1 = 55, 275  # Vertical bounds of the plotting area.
        d.add(String(x0, y1 + 14, panel_title, fontName="Helvetica-Bold", fontSize=11, fillColor=colors.HexColor("#334155")))  # Draw panel title.
        d.add(Line(x0, y0, x1, y0, strokeColor=colors.HexColor("#94a3b8"), strokeWidth=1))  # Draw horizontal x-axis.
        d.add(Line(x0, y0, x0, y1, strokeColor=colors.HexColor("#94a3b8"), strokeWidth=1))  # Draw vertical y-axis.

        vmin, vmax = min(vals), max(vals)  # Find y-axis data bounds.
        span = max(vmax - vmin, 1e-6)  # Avoid division by zero for constant curves.
        pts: List[Tuple[float, float]] = []  # Collector for computed (px, py) screen coordinates.
        for idx, (k, val) in enumerate(zip(ks, vals)):  # Map each (k, metric) point to canvas coordinates.
            px = x0 + 25 + (idx / max(len(ks) - 1, 1)) * (x1 - x0 - 50)  # Evenly space x-coordinates inside panel.
            py = y0 + 18 + ((val - vmin) / span) * (y1 - y0 - 36)  # Scale y-coordinate linearly inside panel.
            pts.append((px, py))  # Save plotted coordinate pair.
            d.add(String(px - 6, y0 - 15, f"k={k}", fontName="Helvetica", fontSize=8.5, fillColor=colors.HexColor("#475569")))  # Draw x-axis k tick label.

        for i in range(len(pts) - 1):  # Connect consecutive points with line segments.
            d.add(Line(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], strokeColor=col, strokeWidth=2.0))  # Draw curve segment.
        for (px, py), val in zip(pts, vals):  # Overlay markers and value labels at each data point.
            d.add(Circle(px, py, 4, fillColor=col, strokeColor=colors.white, strokeWidth=1))  # Draw point marker circle.
            d.add(String(px - 12, py + 8, fmt.format(val), fontName="Helvetica-Bold", fontSize=8, fillColor=colors.HexColor("#0f172a")))  # Draw numeric annotation.

    return _save_drawing_as_png(d, out_path)  # Rasterize and save the side-by-side plot PNG.


def plot_cluster_scatter(jobs_df: pd.DataFrame, out_path: Path, sample_n: int = 2500) -> Path:  # Plot 2D cluster scatter.
    """Plot 2D SVD/PCA projection of job clusters."""
    width, height = 820, 460  # Define canvas dimensions allowing space for right-side legend.
    d = Drawing(width, height)  # Create ReportLab vector drawing.
    d.add(Rect(0, 0, width, height, fillColor=colors.white, strokeColor=None))  # Fill white background.
    d.add(String(24, height - 28, "2D SVD/PCA Projection of Job Families (K-Means Clusters)", fontName="Helvetica-Bold", fontSize=13, fillColor=colors.HexColor("#0f172a")))  # Draw title.

    sub = jobs_df.sample(n=min(sample_n, len(jobs_df)), random_state=42)  # Deterministically sample jobs to keep plot crisp.
    xs = sub["pca_x"].values  # Extract projected x-coordinates.
    ys = sub["pca_y"].values  # Extract projected y-coordinates.
    cids = sub["cluster_id"].values  # Extract integer cluster IDs for coloring.

    palette = [  # Define 16 distinct hex colors cycling across cluster IDs.
        "#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed", "#db2777",  # First 6 cluster colors.
        "#0891b2", "#65a30d", "#ea580c", "#4f46e5", "#0d9488", "#9333ea",  # Next 6 cluster colors.
        "#b91c1c", "#1d4ed8", "#15803d", "#a16207",  # Final 4 cluster colors.
    ]

    x0, x1 = 55, 585  # Horizontal bounds of scatter plot frame.
    y0, y1 = 45, height - 55  # Vertical bounds of scatter plot frame.
    d.add(Rect(x0, y0, x1 - x0, y1 - y0, fillColor=colors.HexColor("#f8fafc"), strokeColor=colors.HexColor("#cbd5e1")))  # Draw plot box background and border.

    xmin, xmax = float(xs.min()), float(xs.max())  # Compute x-axis data bounds.
    ymin, ymax = float(ys.min()), float(ys.max())  # Compute y-axis data bounds.
    xspan = max(xmax - xmin, 1e-6)  # Guard against zero x-range.
    yspan = max(ymax - ymin, 1e-6)  # Guard against zero y-range.

    for x, y, cid in zip(xs, ys, cids):  # Plot each sampled job posting as a colored dot.
        px = x0 + 12 + ((float(x) - xmin) / xspan) * (x1 - x0 - 24)  # Map data x into plot box x.
        py = y0 + 12 + ((float(y) - ymin) / yspan) * (y1 - y0 - 24)  # Map data y into plot box y.
        col = colors.HexColor(palette[int(cid) % len(palette)])  # Look up cluster color by modulo index.
        d.add(Circle(px, py, 2.2, fillColor=col, strokeColor=None))  # Draw scatter marker dot.

    # Legend on the right
    unique_clusters = sorted(jobs_df[["cluster_id", "cluster_label"]].drop_duplicates().values.tolist())  # Collect sorted unique (id, label) pairs.
    lx = 602  # Left x-coordinate for legend column.
    d.add(String(lx, height - 56, "Job Family Clusters", fontName="Helvetica-Bold", fontSize=10.5, fillColor=colors.HexColor("#0f172a")))  # Draw legend heading.
    for idx, (cid, lbl) in enumerate(unique_clusters[:16]):  # Render up to 16 legend entries.
        ly = height - 78 - idx * 21  # Compute vertical baseline for entry idx.
        col = colors.HexColor(palette[int(cid) % len(palette)])  # Match legend dot color to scatter dots.
        d.add(Circle(lx + 5, ly + 4, 4, fillColor=col, strokeColor=None))  # Draw legend color swatch circle.
        d.add(String(lx + 15, ly + 1, str(lbl)[:30], fontName="Helvetica", fontSize=8.5, fillColor=colors.HexColor("#334155")))  # Draw truncated cluster label text.

    return _save_drawing_as_png(d, out_path)  # Render scatter plot drawing to PNG file.


def _draw_arch_box(
    d: Drawing,
    x: float,
    y: float,
    w: float,
    h: float,
    header_color: colors.Color,
    title: str,
    lines: Sequence[str],
    fill_color: colors.Color = colors.white,
    border_color: colors.Color = colors.HexColor("#cbd5e1"),
) -> None:
    """Draw a rounded-style architecture card with a colored header strip and body text."""
    header_h = 22
    d.add(Rect(x, y, w, h, rx=6, ry=6, fillColor=fill_color, strokeColor=border_color, strokeWidth=1.0))
    d.add(Rect(x, y + h - header_h, w, header_h, rx=4, ry=4, fillColor=header_color, strokeColor=None))
    d.add(Rect(x, y + h - header_h, w, 6, fillColor=header_color, strokeColor=None))
    d.add(String(x + 10, y + h - 15, title, fontName="Helvetica-Bold", fontSize=8.8, fillColor=colors.white))

    body_top = y + h - header_h - 14
    line_step = 13.5 if len(lines) <= 3 else 12.2
    for idx, line in enumerate(lines):
        d.add(
            String(
                x + 10,
                body_top - idx * line_step,
                line,
                fontName="Helvetica",
                fontSize=8.0,
                fillColor=colors.HexColor("#1e293b"),
            )
        )


def _draw_arrow(
    d: Drawing,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: colors.Color = colors.HexColor("#475569"),
    stroke_width: float = 1.4,
    bidirectional: bool = False,
) -> None:
    """Draw a straight connector line with an arrowhead at (x2, y2) and optionally at (x1, y1)."""
    d.add(Line(x1, y1, x2, y2, strokeColor=color, strokeWidth=stroke_width))
    dx = x2 - x1
    dy = y2 - y1
    length = max((dx * dx + dy * dy) ** 0.5, 1e-6)
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    head_len, head_half = 6.5, 3.2

    def _add_head(tx: float, ty: float, dir_x: float, dir_y: float) -> None:
        bx, by = tx - dir_x * head_len, ty - dir_y * head_len
        pts = [tx, ty, bx + px * head_half, by + py * head_half, bx - px * head_half, by - py * head_half]
        d.add(Polygon(pts, fillColor=color, strokeColor=None))

    _add_head(x2, y2, ux, uy)
    if bidirectional:
        _add_head(x1, y1, -ux, -uy)


def plot_system_architecture(out_path: Optional[Path] = None) -> Path:
    """Render SmartHire's 5-layer classical ML & web system architecture diagram as PNG."""
    ensure_project_dirs()
    target = out_path or (FIGURES_DIR / "08_system_architecture.png")
    width, height = 1120, 780

    d = Drawing(width, height)
    d.add(Rect(0, 0, width, height, fillColor=colors.HexColor("#f8fafc"), strokeColor=None))

    # Top Title Banner
    d.add(Rect(0, height - 62, width, 62, fillColor=colors.HexColor("#0f172a"), strokeColor=None))
    d.add(
        String(
            28,
            height - 30,
            "SmartHire - End-to-End System Architecture (Zero-LLM Classical ML)",
            fontName="Helvetica-Bold",
            fontSize=15.5,
            fillColor=colors.white,
        )
    )
    d.add(
        String(
            28,
            height - 48,
            "Layered Architecture: Showcase & Web UI, Auth & Guardrails, Real-Time 5-Stage Inference, Persisted Artifacts & Offline Pipeline",
            fontName="Helvetica",
            fontSize=9.5,
            fillColor=colors.HexColor("#cbd5e1"),
        )
    )

    # Layer Band Helper
    def _add_layer_band(y: float, h: float, label: str, bg: str, border: str, label_color: str) -> None:
        d.add(Rect(22, y, width - 44, h, rx=8, ry=8, fillColor=colors.HexColor(bg), strokeColor=colors.HexColor(border), strokeWidth=1.0))
        d.add(String(36, y + h - 16, label, fontName="Helvetica-Bold", fontSize=8.5, fillColor=colors.HexColor(label_color)))

    # 1. Presentation & API Layer
    _add_layer_band(592, 108, "1. PRESENTATION & API INTERFACES", "#eff6ff", "#bfdbfe", "#1e3a8a")
    _draw_arch_box(
        d, 38, 602, 336, 76, colors.HexColor("#0f766e"),
        "Static Landing & Auth Demo (landing/)",
        [
            "index.html, login.html, styles.css, content.js",
            "app.js, motion.js, login.js (Interactive Demo)",
            "Employer/Candidate Pathways & Featured Roles",
        ],
    )
    _draw_arch_box(
        d, 392, 602, 336, 76, colors.HexColor("#1d4ed8"),
        "Streamlit Web Portal (app/streamlit_app.py)",
        [
            "6 Pages: Dashboard, Analyzer, Job Recs, Skill Gap,",
            "Learning Roadmap, Model & Architecture Info",
            "What-If Simulator, Career Mentor & .md Export",
        ],
    )
    _draw_arch_box(
        d, 746, 602, 336, 76, colors.HexColor("#4338ca"),
        "FastAPI REST Service (api/main.py)",
        [
            "GET /health | POST /api/v1/analyze (JSON CV)",
            "POST /api/v1/upload (PDF/DOCX/TXT Multipart)",
            "POST /api/v1/simulate-skills | POST /api/v1/mentor",
        ],
    )

    # 2. Security, Parsing & Validation Layer
    _add_layer_band(454, 112, "2. AUTHENTICATION, PARSING & DOCUMENT GUARDRAILS", "#f5f3ff", "#ddd6fe", "#5b21b6")
    _draw_arch_box(
        d, 38, 464, 508, 80, colors.HexColor("#7c3aed"),
        "Authentication & User Store (src/auth/auth_service.py)",
        [
            "SQLite DB: data/smarthire_users.db (users, otp_tokens tables)",
            "PBKDF2-HMAC-SHA256 (120k iter) + Constant-Time Digest Verify",
            "6-Digit OTP (SMTP SSL/TLS or Local Preview) + Google/GitHub OAuth 2.0",
        ],
    )
    _draw_arch_box(
        d, 574, 464, 508, 80, colors.HexColor("#0284c7"),
        "Document Parsing & Resume Flow Validator (src/parsing/resume_parser.py)",
        [
            "PDF (pypdf + PyMuPDF scorer), DOCX (+OOXML textboxes), UTF-8 TXT",
            "validate_resume_document(): 6 Flow Checks + 10 Non-Resume Rejection Rules",
            "Extracts Tech/Soft Skills, Exp Years, Edu Level, Name, Mobile & Email",
        ],
    )

    # 3. Real-Time 5-Stage Classical ML Engine
    _add_layer_band(286, 142, "3. REAL-TIME IN-MEMORY ML ENGINE (src/realtime_engine.py — SmartHireRealtimeEngine)", "#ecfeff", "#a5f3fc", "#155e75")
    stage_specs = [
        (38, "#0284c7", "Stage 1: Profile & Clean", ["clean_text() keeps", "C++, C#, .NET tokens", "parse_resume_profile()", "Auto Intern/Senior Cue"]),
        (250, "#2563eb", "Stage 2: Model A (Clf)", ["TF-IDF (25k, 1-2gram)", "LinearSVC_Calibrated", "24 Career Tracks", "ROC-AUC: 0.9771"]),
        (462, "#0d9488", "Stage 3: Clustering", ["TruncatedSVD(50) + L2", "K-Means (k=16)", "Silhouette: 0.1654", "NMF (10 Skill Topics)"]),
        (674, "#059669", "Stage 4: Recommender", ["TF-IDF (30k) + Cosine", "Intern Boundary Mask", "55/25/20 Blend Rank", "P@5: 0.3367 | Dedup"]),
        (886, "#d97706", "Stage 5: Model B & Gap", ["XGBoost (12 Features)", "Fit ROC-AUC: 0.9915", "Skill-Gap + 7-Pt Check", "What-If + Rule Mentor"]),
    ]
    for sx, col_hex, stitle, slines in stage_specs:
        _draw_arch_box(d, sx, 298, 196, 108, colors.HexColor(col_hex), stitle, slines)

    # Horizontal arrows between stages 1 -> 2 -> 3 -> 4 -> 5
    for sx in [234, 446, 658, 870]:
        _draw_arrow(d, sx + 1, 352, sx + 15, 352, color=colors.HexColor("#0f766e"), stroke_width=1.6)

    # 4. Persisted Artifacts & Processed Corpus Store
    _add_layer_band(154, 106, "4. PERSISTED ML ARTIFACTS & PROCESSED DATA STORE", "#f1f5f9", "#cbd5e1", "#334155")
    _draw_arch_box(
        d, 38, 164, 508, 76, colors.HexColor("#334155"),
        "Serialized Model Bundles (models/)",
        [
            "classifier.pkl (14.8 MB)  |  tfidf_vectorizer.pkl (1.2 MB)",
            "recommender_bundle.pkl (37.6 MB)  |  clustering_bundle.pkl (12.2 MB)",
            "fit_predictor.pkl (0.3 MB) — Loaded Once at Startup into RAM",
        ],
    )
    _draw_arch_box(
        d, 574, 164, 508, 76, colors.HexColor("#334155"),
        "Processed Corpora & Pair Store (data/processed/)",
        [
            "jobs_corpus.csv: 24,918 jobs (skills, exp, cluster, PCA, topic)",
            "resumes_processed.csv: 2,481 cleaned resumes (24 categories)",
            "fit_training_pairs.csv: 5,305 pairs (12 match features, GroupSplit)",
        ],
    )

    # 5. Offline ETL, Training & Reporting Pipeline
    _add_layer_band(20, 108, "5. OFFLINE ETL, TRAINING, EVALUATION & REPORTING PIPELINE (src/train_pipeline.py)", "#f8fafc", "#cbd5e1", "#475569")
    _draw_arch_box(
        d, 38, 30, 336, 78, colors.HexColor("#475569"),
        "Raw Kaggle Datasets (data/raw/)",
        [
            "Resume.csv (2,484 raw -> 2,481 deduplicated)",
            "Naukri (22,000) + Structured JD (1,038)",
            "Kaggle JD Stream-Dedup (1,880 unique roles)",
        ],
    )
    _draw_arch_box(
        d, 392, 30, 336, 78, colors.HexColor("#475569"),
        "ETL & 6-Stage Trainer (src/data/, src/models/)",
        [
            "load_data.py + preprocess.py -> data/interim/",
            "match_features.py (12 pairwise match features)",
            "Stratified 80/20 (Model A) & GroupSplit (Model B)",
        ],
    )
    _draw_arch_box(
        d, 746, 30, 336, 78, colors.HexColor("#475569"),
        "Evaluation & Reporting (reports/)",
        [
            "evaluate.py -> 8 PNG Plots (reports/figures/)",
            "metrics_summary.json (Observed Benchmarks)",
            "generate_report.py -> final_report.pdf",
        ],
    )
    _draw_arrow(d, 374 + 1, 69, 392 - 1, 69, color=colors.HexColor("#475569"), stroke_width=1.5)
    _draw_arrow(d, 728 + 1, 69, 746 - 1, 69, color=colors.HexColor("#475569"), stroke_width=1.5)

    # Inter-layer vertical data-flow arrows
    # Layer 1 -> Layer 2
    _draw_arrow(d, 460, 602, 380, 544, color=colors.HexColor("#6d28d9"), stroke_width=1.5, bidirectional=True)
    _draw_arrow(d, 635, 602, 700, 544, color=colors.HexColor("#0284c7"), stroke_width=1.5)
    _draw_arrow(d, 914, 602, 914, 544, color=colors.HexColor("#4338ca"), stroke_width=1.5)
    # Layer 2 -> Layer 3
    _draw_arrow(d, 828, 464, 828, 428, color=colors.HexColor("#0284c7"), stroke_width=1.6)
    _draw_arrow(d, 560, 602, 560, 428, color=colors.HexColor("#1d4ed8"), stroke_width=1.4, bidirectional=True)
    # Layer 4 -> Layer 3 (Engine loads persisted models and corpus)
    _draw_arrow(d, 340, 240, 340, 286, color=colors.HexColor("#334155"), stroke_width=1.6)
    _draw_arrow(d, 780, 240, 780, 286, color=colors.HexColor("#334155"), stroke_width=1.6)
    # Layer 5 -> Layer 4 (Offline pipeline writes models & processed data)
    _draw_arrow(d, 480, 108, 360, 164, color=colors.HexColor("#475569"), stroke_width=1.5)
    _draw_arrow(d, 620, 108, 720, 164, color=colors.HexColor("#475569"), stroke_width=1.5)

    return _save_drawing_as_png(d, target, scale=2.0)


def generate_all_figures(  # Orchestrate generation of all 8 report/portal figures.
    resumes_df: pd.DataFrame,  # Processed resumes DataFrame.
    jobs_df: pd.DataFrame,  # Processed and clustered jobs DataFrame.
    clf_metrics: Dict[str, Any],  # Resume classifier evaluation metrics dict.
    clustering_bundle: Dict[str, Any],  # Clustering artifacts including k_eval list.
    fit_metrics: Dict[str, Any],  # Fit predictor evaluation metrics dict.
) -> Dict[str, str]:  # Return dictionary mapping figure keys to saved PNG paths.
    """Generate all report visualizations into reports/figures/."""
    ensure_project_dirs()  # Ensure reports/figures directory exists.
    generated: Dict[str, str] = {}  # Initialize mapping of generated figure paths.

    # 1. Resume category distribution
    cat_counts = resumes_df["Category"].value_counts()  # Count resumes per domain category.
    p1 = FIGURES_DIR / "01_resume_categories.png"  # Output path for category distribution chart.
    plot_horizontal_bars(  # Render horizontal bar chart of resume category counts.
        "Resume Dataset Distribution Across 24 Job Categories",  # Chart title.
        cat_counts.index.tolist(),  # Category label list.
        cat_counts.values.astype(float).tolist(),  # Category count values as floats.
        p1,  # Output file path.
        bar_color=colors.HexColor("#1d4ed8"),  # Blue bar color.
    )
    generated["resume_categories"] = str(p1)  # Record generated path in summary dictionary.

    # 2. Top extracted job skills
    from collections import Counter  # Import Counter locally for skill frequency tallying.
    from src.features.match_features import parse_semicolon_skills  # Import skill splitter locally.

    sk_counter: Counter = Counter()  # Initialize frequency counter for job skills.
    for s in jobs_df["extracted_skills"].fillna(""):  # Iterate through each job's extracted skills string.
        for tok in parse_semicolon_skills(s):  # Split semicolon-delimited skills into clean tokens.
            sk_counter[tok] += 1  # Increment frequency count for skill token.
    top_sk = sk_counter.most_common(15)  # Select top 15 most frequent skills.
    p2 = FIGURES_DIR / "02_top_job_skills.png"  # Output path for top job skills chart.
    plot_horizontal_bars(  # Render horizontal bar chart of top 15 job skills.
        "Top 15 In-Demand Skills Extracted Across Job Corpus",  # Chart title.
        [k for k, _ in top_sk],  # Skill name labels.
        [float(v) for _, v in top_sk],  # Skill occurrence counts as floats.
        p2,  # Output file path.
        bar_color=colors.HexColor("#0d9488"),  # Teal bar color.
    )
    generated["top_job_skills"] = str(p2)  # Record saved path.

    # 3. Classifier model comparison
    comp = clf_metrics.get("comparison", [])  # Extract classifier model comparison table.
    p3 = FIGURES_DIR / "03_classifier_comparison.png"  # Output path for classifier comparison chart.
    plot_horizontal_bars(  # Render Macro F1 comparison across classifiers.
        "Resume Classifier Comparison (Macro F1 Score)",  # Chart title.
        [c["model"] for c in comp],  # Model name labels.
        [float(c["macro_f1"]) for c in comp],  # Macro F1 scores as floats.
        p3,  # Output file path.
        bar_color=colors.HexColor("#7c3aed"),  # Violet bar color.
        value_fmt="{:.4f}",  # Format F1 scores to 4 decimal places.
    )
    generated["classifier_comparison"] = str(p3)  # Record saved path.

    # 4. Classifier confusion matrix
    p4 = FIGURES_DIR / "04_classifier_confusion_matrix.png"  # Output path for confusion matrix heatmap.
    plot_confusion_matrix(  # Render normalized confusion matrix for the winning classifier.
        clf_metrics["confusion_matrix"],  # Raw confusion matrix counts.
        clf_metrics["classes"],  # Ordered category class labels.
        f"Confusion Matrix — {clf_metrics['best_model_name']}",  # Title naming best classifier.
        p4,  # Output file path.
    )
    generated["classifier_confusion_matrix"] = str(p4)  # Record saved path.

    # 5. Elbow & Silhouette plot
    p5 = FIGURES_DIR / "05_clustering_elbow_silhouette.png"  # Output path for clustering evaluation chart.
    plot_elbow_and_silhouette(clustering_bundle["k_eval"], p5)  # Plot inertia and silhouette across candidate k values.
    generated["clustering_elbow_silhouette"] = str(p5)  # Record saved path.

    # 6. Cluster 2D PCA/SVD projection
    p6 = FIGURES_DIR / "06_job_clusters_pca.png"  # Output path for 2D cluster scatter plot.
    plot_cluster_scatter(jobs_df, p6)  # Render sampled 2D SVD/PCA projection colored by cluster.
    generated["job_clusters_pca"] = str(p6)  # Record saved path.

    # 7. Fit predictor comparison & feature importance
    fit_comp = fit_metrics.get("comparison", [])  # Extract fit predictor model comparison rows.
    p7 = FIGURES_DIR / "07_fit_predictor_comparison.png"  # Output path for fit predictor comparison chart.
    plot_horizontal_bars(  # Render ROC-AUC comparison across fit predictor models.
        "Shortlisting Fit Predictor Comparison (ROC-AUC)",  # Chart title.
        [c["model"] for c in fit_comp],  # Model name labels.
        [float(c["roc_auc"]) for c in fit_comp],  # ROC-AUC scores as floats.
        p7,  # Output file path.
        bar_color=colors.HexColor("#ea580c"),  # Orange bar color.
        value_fmt="{:.4f}",  # Format ROC-AUC scores to 4 decimal places.
    )
    generated["fit_predictor_comparison"] = str(p7)  # Record saved path.

    # 8. End-to-end system architecture diagram
    p8 = FIGURES_DIR / "08_system_architecture.png"  # Output path for system architecture diagram.
    plot_system_architecture(p8)  # Render layered architecture diagram PNG.
    generated["system_architecture"] = str(p8)  # Record saved path.

    return generated  # Return dictionary of all generated figure file paths.
