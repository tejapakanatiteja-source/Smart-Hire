"""Build the final written project report (reports/final_report.pdf) from observed metrics and figures."""

import json  # Import JSON loader for reading saved pipeline metrics.
from pathlib import Path  # Import Path for file existence checks and return typing.
from typing import List  # Import List type hint for table rows and flowable lists.

from reportlab.lib import colors  # Import ReportLab color palette helpers.
from reportlab.lib.pagesizes import A4  # Import A4 page size constants.
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # Import PDF typography style helpers.
from reportlab.lib.units import cm  # Import centimeter measurement unit multiplier.
from reportlab.platypus import (  # Import high-level ReportLab document layout elements.
    Image,  # Flowable for embedding raster chart images.
    PageBreak,  # Flowable inserting an explicit page break.
    Paragraph,  # Flowable for formatted text blocks.
    SimpleDocTemplate,  # PDF document builder handling pagination and margins.
    Spacer,  # Flowable adding vertical whitespace.
    Table,  # Flowable rendering tabular data grids.
    TableStyle,  # Style specification applied to ReportLab tables.
)

from src.config import FIGURES_DIR, FINAL_REPORT_PATH, METRICS_SUMMARY_PATH  # Import figures dir, metrics JSON, and output PDF paths.


def _table(data: List[List[str]], col_widths=None) -> Table:  # Build a consistently styled ReportLab table.
    tbl = Table(data, colWidths=col_widths, repeatRows=1)  # Create table repeating header row across page breaks.
    tbl.setStyle(  # Apply visual theme styling to the table.
        TableStyle([  # Define list of ReportLab table styling directives.
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),  # Dark blue fill on header row.
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),  # White text color on header row.
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),  # Bold header font.
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),  # Uniform 8.5pt font size across all cells.
            ("ALIGN", (0, 0), (-1, -1), "LEFT"),  # Left-align all cell contents.
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),  # Light slate thin borders around cells.
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),  # Alternating white/pale zebra rows.
            ("TOPPADDING", (0, 0), (-1, -1), 5),  # 5pt top padding inside every cell.
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),  # 5pt bottom padding inside every cell.
        ])
    )
    return tbl  # Return the styled Table flowable.


def _image_if_exists(path_str: str, width_cm: float = 16.5) -> List:  # Load image flowable scaled to fit page bounds.
    p = Path(path_str)  # Convert string path to Path object.
    if not p.exists():  # Skip image gracefully if the figure file is missing.
        return []  # Return empty list of flowables.
    from PIL import Image as PILImage  # Import Pillow lazily to inspect image pixel dimensions.

    with PILImage.open(p) as im:  # Open image header to read width and height without full decode.
        w_px, h_px = im.size  # Unpack pixel dimensions (width, height).
    aspect = h_px / max(w_px, 1)  # Compute height-to-width aspect ratio safely.
    w = width_cm * cm  # Convert target width in cm to ReportLab points.
    h = w * aspect  # Compute proportional height in points.
    if h > 11.5 * cm:  # Clamp overly tall figures to keep pages balanced.
        h = 11.5 * cm  # Cap height at 11.5 cm.
        w = h / max(aspect, 1e-4)  # Adjust width proportionally to preserve aspect ratio.
    return [Image(str(p), width=w, height=h), Spacer(1, 0.35 * cm)]  # Return scaled Image followed by spacing.


def build_final_report() -> Path:  # Compile complete PDF report from observed pipeline artifacts.
    """Compile reports/final_report.pdf using real metrics and figures."""
    with open(METRICS_SUMMARY_PATH, "r", encoding="utf-8") as f:  # Open saved metrics JSON file for reading.
        metrics = json.load(f)  # Parse JSON metrics dictionary into memory.

    FINAL_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)  # Ensure reports/ output directory exists.
    doc = SimpleDocTemplate(  # Configure PDF document layout, margins, and metadata.
        str(FINAL_REPORT_PATH),  # Output file path string.
        pagesize=A4,  # Use standard A4 page dimensions.
        leftMargin=1.8 * cm,  # Set left margin to 1.8 cm.
        rightMargin=1.8 * cm,  # Set right margin to 1.8 cm.
        topMargin=1.8 * cm,  # Set top margin to 1.8 cm.
        bottomMargin=1.8 * cm,  # Set bottom margin to 1.8 cm.
        title="SmartHire — Resume-to-Job Matching & Career Guidance Engine",  # Set PDF metadata title.
    )

    styles = getSampleStyleSheet()  # Load ReportLab's built-in base stylesheet.
    title_style = ParagraphStyle(  # Define custom title paragraph style.
        "ReportTitle",  # Style name identifier.
        parent=styles["Title"],  # Inherit defaults from Title style.
        fontSize=20,  # Set title font size to 20pt.
        leading=24,  # Set line height to 24pt.
        textColor=colors.HexColor("#0f172a"),  # Use dark slate ink color.
        spaceAfter=8,  # Add 8pt gap below title.
    )
    h1_style = ParagraphStyle(  # Define custom section heading style.
        "SectionH1",  # Style name identifier.
        parent=styles["Heading1"],  # Inherit from Heading1 base style.
        fontSize=13.5,  # Set heading font size to 13.5pt.
        leading=17,  # Set line height to 17pt.
        textColor=colors.HexColor("#1e3a8a"),  # Use deep blue accent color.
        spaceBefore=12,  # Add 12pt spacing above section headers.
        spaceAfter=6,  # Add 6pt spacing below section headers.
    )
    body_style = ParagraphStyle(  # Define custom body text style.
        "Body",  # Style name identifier.
        parent=styles["BodyText"],  # Inherit from BodyText base style.
        fontSize=9.5,  # Set readable 9.5pt body text size.
        leading=13.5,  # Set 13.5pt line spacing.
        textColor=colors.HexColor("#1e293b"),  # Use slate charcoal body ink.
        spaceAfter=6,  # Add 6pt margin after paragraphs.
    )

    story = []  # Initialize ordered list of ReportLab flowables composing the PDF.

    # Cover / Header
    story.append(Paragraph("SmartHire — Resume-to-Job Matching & Career Guidance Engine", title_style))  # Add report title.
    story.append(  # Add report subtitle paragraph.
        Paragraph(  # Format subtitle describing classical ML scope.
            "Classical Machine Learning Industrial Project Report (Supervised + Unsupervised ML, No LLMs)",  # Subtitle text.
            body_style,  # Apply body text styling.
        )
    )
    story.append(Spacer(1, 0.3 * cm))  # Add small vertical spacer after header.

    # 1. Executive Summary
    ds = metrics["dataset"]  # Extract dataset summary counts.
    clf = metrics["classifier"]  # Extract resume classifier evaluation results.
    rec = metrics["recommender"]  # Extract recommender evaluation results.
    clu = metrics["clustering"]  # Extract clustering and topic modeling summary.
    fit = metrics["fit_predictor"]  # Extract fit predictor evaluation results.
    best_clf_row = next(r for r in clf["comparison"] if r["model"] == clf["best_model"])  # Locate winning classifier row.
    best_fit_row = next(r for r in fit["comparison"] if r["model"] == fit["best_model"])  # Locate winning fit predictor row.

    story.append(Paragraph("1. Executive Summary & System Architecture", h1_style))  # Add Section 1 heading.
    story.append(  # Add Executive Summary body paragraph populated with live metrics.
        Paragraph(  # Build formatted HTML-subset paragraph string.
            f"SmartHire is an end-to-end classical machine learning portal built with Python, scikit-learn, XGBoost, and Streamlit. "  # Overview line.
            f"From an uploaded CV (PDF, DOCX, or TXT), the system extracts text, skills, experience, and education, then executes four ML modules: "  # Parsing line.
            f"(1) a supervised Resume Category Classifier ({clf['best_model']}, Accuracy {best_clf_row['accuracy']:.2%}, Macro F1 {best_clf_row['macro_f1']:.4f}), "  # Classifier metric summary.
            f"(2) an unsupervised TF-IDF + Cosine Similarity Job Recommender across {ds['clean_jobs']:,} postings "  # Recommender size summary.
            f"(P@5={rec['precision_at_k'].get('P@5', 0):.4f}, P@10={rec['precision_at_k'].get('P@10', 0):.4f}), "  # Recommender precision summary.
            f"(3) a K-Means (k={clu['chosen_k']}, Silhouette={clu['final_silhouette']:.4f}) and NMF Topic Modeling Skill-Gap Engine, and "  # Clustering summary.
            f"(4) a supervised Shortlisting Fit Predictor ({fit['best_model']}, ROC-AUC {best_fit_row['roc_auc']:.4f}).",  # Fit predictor summary.
            body_style,  # Apply body text style.
        )
    )

    summary_tbl = _table(  # Construct component summary table with winning algorithms and metrics.
        [  # Table rows starting with header row.
            ["Component", "Type", "Best Algorithm", "Primary Metric", "Result"],  # Header row labels.
            ["Resume Category Classifier", "Supervised", clf["best_model"], "Accuracy / Macro F1", f"{best_clf_row['accuracy']:.4f} / {best_clf_row['macro_f1']:.4f}"],  # Classifier row.
            ["Job Recommender", "Unsupervised", "TF-IDF + Cosine Sim", "Precision@5 / P@10", f"{rec['precision_at_k'].get('P@5', 0):.4f} / {rec['precision_at_k'].get('P@10', 0):.4f}"],  # Recommender row.
            ["Job Family Clustering", "Unsupervised", f"SVD-50 + K-Means (k={clu['chosen_k']})", "Silhouette Score", f"{clu['final_silhouette']:.4f}"],  # Clustering row.
            ["Shortlisting Fit Predictor", "Supervised", fit["best_model"], "ROC-AUC / F1", f"{best_fit_row['roc_auc']:.4f} / {best_fit_row['f1_score']:.4f}"],  # Fit predictor row.
        ],
        col_widths=[4.2 * cm, 2.5 * cm, 4.0 * cm, 3.3 * cm, 3.0 * cm],  # Column widths totaling 17.0 cm.
    )
    story.append(summary_tbl)  # Append executive summary table.
    story.append(Spacer(1, 0.3 * cm))  # Add vertical space below table.
    arch_fig = metrics.get("figures", {}).get("system_architecture") or str(FIGURES_DIR / "08_system_architecture.png")
    story.extend(_image_if_exists(arch_fig, width_cm=17.0))  # Embed 5-layer system architecture diagram if present.

    # 2. Datasets & Preprocessing
    story.append(Paragraph("2. Datasets, Cleaning & Corpus Construction", h1_style))  # Add Section 2 heading.
    source_summary = " + ".join(f"{cnt:,} {src}" for src, cnt in ds["sources"].items())  # Format source breakdown dynamically.
    story.append(  # Add dataset description paragraph populated from metrics.
        Paragraph(  # Format dataset composition narrative.
            f"The corpus combines {ds['clean_resumes']:,} deduplicated resumes labeled across {ds['resume_categories']} job categories "  # Resume counts.
            f"with a merged job database of {ds['clean_jobs']:,} listings "  # Total job counts.
            f"({source_summary}). "  # Dynamic source breakdown across all integrated job corpora.
            f"Because Naukri's raw 'skills' column stores broad functional tags (45 unique values), our preprocessing pipeline applies boundary-aware "  # Motivation for extraction.
            f"skill extraction over job titles, responsibilities, and keywords so every posting carries granular technical/domain skills.",  # Preprocessing solution.
            body_style,  # Apply body text style.
        )
    )
    story.extend(_image_if_exists(metrics["figures"]["resume_categories"]))  # Embed resume categories chart if present.
    story.extend(_image_if_exists(metrics["figures"]["top_job_skills"]))  # Embed top job skills chart if present.

    story.append(PageBreak())  # Start Section 3 on a fresh page.

    # 3. Supervised Model A: Resume Category Classifier
    story.append(Paragraph("3. Supervised Model A: Resume Category Classifier", h1_style))  # Add Section 3 heading.
    story.append(  # Add classifier training split and model narrative.
        Paragraph(  # Format classifier overview text.
            f"Stratified 80/20 split ({clf['train_size']} train / {clf['test_size']} test) using TF-IDF (unigrams + bigrams, max 25,000 features, "  # Split and TF-IDF config.
            f"sublinear TF). Random Forest outperformed Logistic Regression and Calibrated LinearSVC across accuracy and Macro F1.",  # Model comparison takeaway.
            body_style,  # Apply body text style.
        )
    )
    clf_rows = [["Model", "Accuracy", "Macro Prec", "Macro Rec", "Macro F1", "Weighted F1", "ROC-AUC"]]  # Initialize classifier table header.
    for row in clf["comparison"]:  # Append formatted metrics row for each evaluated classifier.
        clf_rows.append([  # Build row strings formatted to 4 decimals.
            row["model"],  # Classifier algorithm name.
            f"{row['accuracy']:.4f}",  # Overall accuracy score.
            f"{row['macro_precision']:.4f}",  # Macro-averaged precision.
            f"{row['macro_recall']:.4f}",  # Macro-averaged recall.
            f"{row['macro_f1']:.4f}",  # Macro-averaged F1 score.
            f"{row['weighted_f1']:.4f}",  # Support-weighted F1 score.
            f"{row['weighted_roc_auc']:.4f}",  # Support-weighted ROC-AUC score.
        ])
    story.append(_table(clf_rows, col_widths=[3.8 * cm, 2.0 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 2.3 * cm, 2.3 * cm]))  # Add classifier table.
    story.append(Spacer(1, 0.3 * cm))  # Add vertical space after table.
    story.extend(_image_if_exists(metrics["figures"]["classifier_comparison"], width_cm=15.0))  # Embed classifier comparison bar chart.
    story.extend(_image_if_exists(metrics["figures"]["classifier_confusion_matrix"], width_cm=15.5))  # Embed confusion matrix heatmap.

    story.append(PageBreak())  # Start Section 4 on a fresh page.

    # 4. Unsupervised Recommender, Clustering & Topic Modeling
    story.append(Paragraph("4. Unsupervised Recommender, Job Clustering & Skill-Gap Engine", h1_style))  # Add Section 4 heading.
    story.append(  # Add narrative describing recommender, clustering, and NMF topics.
        Paragraph(  # Format unsupervised modeling summary.
            f"All {ds['clean_jobs']:,} job postings are vectorized into a 30,000-dimensional TF-IDF space. Cosine similarity ranks top-N jobs "  # Vector space description.
            f"and blends semantic similarity (70%) with exact skill coverage (30%). For role discovery, TruncatedSVD (50 components) + L2 normalization "  # Blending & SVD description.
            f"feeds K-Means evaluated over k in [6..16]; k={clu['chosen_k']} achieved the highest silhouette score ({clu['final_silhouette']:.4f}). "  # K-Means result.
            f"NMF (10 topics) extracts coherent skill themes across IT, Teaching, Sales, BPO, Manufacturing, Finance, HR, and Marketing.",  # NMF topic summary.
            body_style,  # Apply body text style.
        )
    )
    story.extend(_image_if_exists(metrics["figures"]["clustering_elbow_silhouette"], width_cm=16.5))  # Embed elbow/silhouette figure.
    story.extend(_image_if_exists(metrics["figures"]["job_clusters_pca"], width_cm=16.5))  # Embed 2D cluster scatter figure.

    # 5. Supervised Model B: Shortlisting Fit Predictor
    story.append(Paragraph("5. Supervised Model B: Shortlisting / Fit Predictor", h1_style))  # Add Section 5 heading.
    story.append(  # Add fit predictor dataset and feature summary paragraph.
        Paragraph(  # Format Model B overview.
            f"Trained on {fit['total_pairs']:,} weakly-supervised (resume, job) pairs (positive rate {fit['positive_rate']:.2%}) using GroupShuffleSplit "  # Pair count and split method.
            f"by resume ID ({fit['train_size']} train / {fit['test_size']} test) across 12 engineered matching features (TF-IDF cosine similarity, "  # Feature engineering overview.
            f"skill coverage, Jaccard similarity, experience match, education match, title token overlap). XGBoost achieved the highest ROC-AUC ({best_fit_row['roc_auc']:.4f}).",  # Winning metric.
            body_style,  # Apply body text style.
        )
    )
    fit_rows = [["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]]  # Initialize fit predictor comparison header.
    for row in fit["comparison"]:  # Add row for each candidate fit predictor model.
        fit_rows.append([  # Format model metrics to 4 decimals.
            row["model"],  # Model algorithm name.
            f"{row['accuracy']:.4f}",  # Accuracy score.
            f"{row['precision']:.4f}",  # Precision score.
            f"{row['recall']:.4f}",  # Recall score.
            f"{row['f1_score']:.4f}",  # F1 score.
            f"{row['roc_auc']:.4f}",  # ROC-AUC score.
        ])
    story.append(_table(fit_rows, col_widths=[4.2 * cm, 2.5 * cm, 2.5 * cm, 2.5 * cm, 2.5 * cm, 2.8 * cm]))  # Add fit predictor table.
    story.append(Spacer(1, 0.3 * cm))  # Add vertical space below table.
    story.extend(_image_if_exists(metrics["figures"]["fit_predictor_comparison"], width_cm=15.0))  # Embed fit predictor comparison chart.

    # 6. Limitations & Future Work
    story.append(Paragraph("6. Limitations & Future Improvements", h1_style))  # Add Section 6 heading.
    story.append(  # Add numbered limitations and future roadmap paragraph.
        Paragraph(  # Format limitations with explicit HTML line breaks.
            "1. Weakly-Supervised Fit Labels: Public Kaggle datasets lack real recruiter shortlist outcomes; Model B learns from domain/qualification alignment proxies rather than historical ATS decisions.<br/>"  # Limitation 1.
            "2. Vocabulary Coverage: Regex skill extraction covers curated technical/domain skills and structured JD tags, so niche proprietary tools may require taxonomy expansion.<br/>"  # Limitation 2.
            "3. Naukri Dataset Age & Granularity: Naukri postings (~2016 sample) include broad functional area labels, mitigated here by extracting granular skills directly from description text.<br/>"  # Limitation 3.
            "4. Future Work: Incorporate sentence-transformer embeddings for semantic synonym matching (e.g., 'PyTorch' vs 'deep learning') and learning-to-rank models once click/apply logs are collected.",  # Future work item 4.
            body_style,  # Apply body text style.
        )
    )

    doc.build(story)  # Compile flowables and write the final PDF file.
    return FINAL_REPORT_PATH  # Return path to the generated PDF report.


if __name__ == "__main__":  # Allow standalone CLI execution of report generation.
    out = build_final_report()  # Build PDF report and capture output path.
    print("Generated final report:", out)  # Print confirmation message with output path.
