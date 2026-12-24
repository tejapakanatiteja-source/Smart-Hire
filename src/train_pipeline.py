"""End-to-end SmartHire classical ML training, evaluation, and artifact generation pipeline."""

import json  # Import JSON module to persist the aggregated metrics summary.

from src.config import METRICS_SUMMARY_PATH, PROCESSED_JOBS_PATH, ensure_project_dirs  # Import output paths and directory setup helper.
from src.data.preprocess import prepare_jobs_corpus, prepare_resumes_dataset  # Import resume and job preprocessing functions.
from src.evaluate import generate_all_figures  # Import report/dashboard chart generation orchestrator.
from src.models.classifier import train_and_evaluate_classifier  # Import supervised resume classifier trainer (Model A).
from src.models.clustering import fit_job_clustering_and_topics  # Import SVD + K-Means + NMF job clustering trainer.
from src.models.fit_predictor import (  # Import training-pair generator and fit predictor trainer (Model B).
    generate_fit_training_pairs,  # Builds weakly-supervised (resume, job) matching pair dataset.
    train_and_evaluate_fit_predictor,  # Trains and compares shortlisting fit prediction models.
)
from src.models.recommender import (  # Import TF-IDF recommender fitting, loading, and evaluation helpers.
    evaluate_recommender_precision_at_k,  # Evaluates ranking quality via Precision@K metrics.
    fit_recommender,  # Fits and persists TF-IDF job corpus vectorizer and matrix.
    load_recommender_bundle,  # Loads serialized recommender artifacts from disk.
)


def run_full_pipeline() -> dict:  # Run all 6 stages of training, evaluation, and artifact export.
    """Execute preprocessing, model training, evaluation, and figure generation."""
    ensure_project_dirs()  # Create required data, model, report, and figure directories.

    print("[1/6] Preparing resumes and merged job corpus...")  # Log start of Stage 1: data preprocessing.
    resumes_df = prepare_resumes_dataset()  # Clean, deduplicate, enrich, and save resumes CSV.
    jobs_df = prepare_jobs_corpus(save=False)  # Build enriched jobs corpus (saved after clustering adds columns).
    print(f"      Resumes: {len(resumes_df)} | Jobs: {len(jobs_df)}")  # Log cleaned dataset row counts.

    print("[2/6] Training & comparing Resume Category Classifiers (Model A)...")  # Log start of Stage 2: classification.
    clf_metrics = train_and_evaluate_classifier(resumes_df)  # Train/compare classifiers and persist winning artifact.
    print(f"      Best Classifier: {clf_metrics['best_model_name']} | Comparison: {clf_metrics['comparison']}")  # Log classifier results.

    print("[3/6] Fitting TF-IDF Job Recommender & evaluating Precision@K...")  # Log start of Stage 3: recommender.
    rec_info = fit_recommender(jobs_df)  # Fit TF-IDF matrix across jobs corpus and save bundle.
    rec_bundle = load_recommender_bundle()  # Reload saved recommender bundle for evaluation and downstream steps.
    rec_eval = evaluate_recommender_precision_at_k(resumes_df, jobs_df, bundle=rec_bundle)  # Compute Precision@K ranking scores.
    print(f"      Recommender: {rec_info['n_jobs']} jobs, {rec_info['n_features']} features | {rec_eval['precision_at_k']}")  # Log recommender stats.

    print("[4/6] Running K-Means Clustering & NMF Topic Modeling...")  # Log start of Stage 4: clustering and topics.
    jobs_df, clustering_bundle = fit_job_clustering_and_topics(jobs_df, recommender_bundle=rec_bundle)  # Assign clusters, PCA coords, and topics.
    jobs_df.to_csv(PROCESSED_JOBS_PATH, index=False)  # Persist final jobs corpus enriched with cluster columns.
    print(f"      Chosen k={clustering_bundle['chosen_k']} | Silhouette={clustering_bundle['final_silhouette']}")  # Log optimal k and silhouette.

    print("[5/6] Generating (resume, job) pairs & training Shortlisting Fit Predictor (Model B)...")  # Log start of Stage 5: fit prediction.
    pairs_df = generate_fit_training_pairs(resumes_df, jobs_df, recommender_bundle=rec_bundle)  # Build pairwise feature dataset.
    fit_metrics = train_and_evaluate_fit_predictor(pairs_df)  # Train/compare fit predictors and save best model.
    print(f"      Best Fit Predictor: {fit_metrics['best_model_name']} | Comparison: {fit_metrics['comparison']}")  # Log fit predictor results.

    print("[6/6] Generating evaluation figures & saving metrics summary...")  # Log start of Stage 6: visualizations and summary.
    figures = generate_all_figures(resumes_df, jobs_df, clf_metrics, clustering_bundle, fit_metrics)  # Render all 7 report PNG charts.

    summary = {  # Assemble structured JSON summary consumed by the PDF report and UI.
        "dataset": {  # Record dataset sizes and source distribution.
            "clean_resumes": int(len(resumes_df)),  # Total deduplicated resume records.
            "resume_categories": int(resumes_df["Category"].nunique()),  # Number of unique resume category labels.
            "clean_jobs": int(len(jobs_df)),  # Total processed job listings.
            "sources": jobs_df["Source"].value_counts().to_dict(),  # Count of jobs grouped by source dataset.
        },
        "classifier": {  # Record Model A (resume classifier) metrics.
            "best_model": clf_metrics["best_model_name"],  # Winning classifier algorithm name.
            "train_size": clf_metrics["train_size"],  # Number of resumes in training split.
            "test_size": clf_metrics["test_size"],  # Number of resumes in holdout test split.
            "comparison": clf_metrics["comparison"],  # Metrics table for all evaluated classifiers.
        },
        "recommender": {  # Record TF-IDF recommender index metadata and Precision@K metrics.
            **rec_info,  # Unpack corpus size and feature count metadata.
            **rec_eval,  # Unpack Precision@K evaluation metrics.
        },
        "clustering": {  # Record K-Means and NMF topic modeling summaries.
            "chosen_k": clustering_bundle["chosen_k"],  # Selected optimal cluster count k.
            "final_silhouette": clustering_bundle["final_silhouette"],  # Silhouette score at chosen k.
            "k_eval": clustering_bundle["k_eval"],  # Inertia/silhouette evaluation history across k range.
            "topics": clustering_bundle["topics"],  # Extracted NMF topic keyword lists.
        },
        "fit_predictor": {  # Record Model B (fit predictor) metrics and importances.
            "best_model": fit_metrics["best_model_name"],  # Winning fit predictor algorithm name.
            "total_pairs": fit_metrics["total_pairs"],  # Total generated (resume, job) training pairs.
            "positive_rate": fit_metrics["positive_rate"],  # Proportion of positive-fit labeled pairs.
            "train_size": fit_metrics["train_size"],  # Number of pairs in training split.
            "test_size": fit_metrics["test_size"],  # Number of pairs in holdout test split.
            "comparison": fit_metrics["comparison"],  # Comparison metrics across candidate fit models.
            "feature_importances": fit_metrics["feature_importances"],  # Learned feature importance ranking.
        },
        "figures": figures,  # Record generated PNG figure paths by logical key.
    }

    with open(METRICS_SUMMARY_PATH, "w", encoding="utf-8") as f:  # Open metrics JSON file for writing UTF-8 output.
        json.dump(summary, f, indent=2)  # Serialize summary dictionary with readable indentation.

    print("Pipeline complete! Metrics saved to:", METRICS_SUMMARY_PATH)  # Log completion message and summary path.
    return summary  # Return complete summary dict to callers.


if __name__ == "__main__":  # Execute full pipeline only when invoked directly as a script.
    run_full_pipeline()  # Run end-to-end SmartHire training and artifact generation.
