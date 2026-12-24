"""Model B: Supervised Shortlisting / Fit Predictor (Logistic Regression vs Random Forest vs XGBoost)."""

from pathlib import Path  # Import Path for filesystem artifact paths
from typing import Any, Dict, List, Optional, Tuple  # Import type annotation helpers

import joblib  # Import joblib to serialize and load trained fit predictors
import numpy as np  # Import NumPy for array conversion, sampling, and vector ops
import pandas as pd  # Import pandas for DataFrame creation and iteration
from sklearn.ensemble import RandomForestClassifier  # Import Random Forest candidate classifier
from sklearn.linear_model import LogisticRegression  # Import Logistic Regression candidate classifier
from sklearn.metrics import (  # Import binary classification evaluation metrics
    accuracy_score,  # Overall fraction of correct fit predictions
    confusion_matrix,  # True-vs-predicted binary count matrix
    f1_score,  # Harmonic mean of precision and recall
    precision_score,  # Positive predictive value metric
    recall_score,  # True positive rate metric
    roc_auc_score,  # Area under the ROC curve metric
)  # End of metrics import block
from sklearn.metrics.pairwise import cosine_similarity  # Import sparse cosine similarity helper
from sklearn.model_selection import GroupShuffleSplit  # Import group-aware splitter preventing resume leakage
from sklearn.pipeline import Pipeline  # Import Pipeline to chain scaling and logistic regression
from sklearn.preprocessing import StandardScaler  # Import z-score scaler for linear classifier features
from xgboost import XGBClassifier  # Import gradient-boosted trees classifier candidate

from src.config import (  # Import project configuration constants and helper
    FIT_PAIRS_PATH,  # Output CSV path for generated weakly-supervised training pairs
    FIT_PREDICTOR_MODEL_PATH,  # Default output path for persisted fit predictor bundle
    RANDOM_STATE,  # Deterministic random seed for reproducibility
    TEST_SIZE,  # Fraction of resume groups held out for testing
    ensure_project_dirs,  # Helper ensuring output directories exist
)  # End of config import block
from src.features.match_features import (  # Import pairwise feature engineering helpers
    PAIR_FEATURE_COLUMNS,  # Canonical ordered list of model input feature names
    build_pair_feature_vector,  # Computes engineered feature dict for one (resume, job) pair
    compute_experience_match,  # Computes candidate-vs-job experience compatibility score
    compute_skill_overlap,  # Computes matched/missing skills, coverage, and Jaccard score
    compute_title_token_overlap,  # Computes overlap ratio between resume text and job title tokens
    features_dict_to_array,  # Converts list of feature dicts into ordered 2D NumPy array
    parse_semicolon_skills,  # Parses semicolon-delimited skill strings into lists
)  # End of match_features import block
from src.models.recommender import load_recommender_bundle  # Import loader for TF-IDF vectorizer and job matrix


def generate_fit_training_pairs(  # Define function to build weakly-supervised (resume, job) training pairs
    resumes_df: pd.DataFrame,  # Processed resumes DataFrame
    jobs_df: pd.DataFrame,  # Processed jobs DataFrame
    recommender_bundle: Optional[Dict[str, Any]] = None,  # Optional preloaded TF-IDF recommender bundle
    n_resumes: int = 800,  # Maximum number of resumes to sample for pair generation
    pos_per_resume: int = 4,  # Target number of positive fit=1 pairs per resume
    neg_per_resume: int = 4,  # Target number of negative fit=0 pairs per resume
) -> pd.DataFrame:  # Return DataFrame of pairwise features and fit_label targets
    """
    Construct weakly-supervised (resume, job) pairs for shortlisting prediction.

    Positive (fit=1): Same domain category + adequate experience match + >=1 shared skill or semantic relevance.
    Negative (fit=0): Cross-domain mismatch OR severe skill/experience mismatch within same domain.
    """
    ensure_project_dirs()  # Ensure data/artifact output directories exist
    art = recommender_bundle or load_recommender_bundle()  # Reuse passed recommender bundle or load from disk
    vectorizer = art["vectorizer"]  # Unpack fitted TF-IDF vectorizer
    job_matrix = art["job_matrix"]  # Unpack sparse job TF-IDF matrix

    rng = np.random.RandomState(RANDOM_STATE)  # Create seeded RNG for reproducible pair sampling

    valid_domains = set(jobs_df["domain_hint"].unique()) - {"OTHER"}  # Collect job domains excluding generic OTHER
    res_pool = resumes_df[resumes_df["Category"].isin(valid_domains)].copy()  # Filter resumes matching valid job domains
    if len(res_pool) > n_resumes:  # Downsample resume pool when larger than requested cap
        res_pool = res_pool.sample(n=n_resumes, random_state=RANDOM_STATE)  # Deterministically sample n_resumes rows
    res_pool = res_pool.reset_index(drop=True)  # Reset integer row indices on resume pool

    # Index jobs by domain for fast stratified pair sampling
    domain_to_indices: Dict[str, np.ndarray] = {  # Map each domain label to array of matching job indices
        dom: jobs_df.index[jobs_df["domain_hint"] == dom].to_numpy()  # Extract NumPy array of indices for dom
        for dom in valid_domains  # Repeat for every valid domain
    }  # End of domain_to_indices dict comprehension
    all_job_indices = jobs_df.index.to_numpy()  # Array of all job row indices for cross-domain sampling

    res_vecs = vectorizer.transform(res_pool["clean_text"].fillna("").astype(str).tolist())  # Batch-vectorize pooled resumes in TF-IDF space

    rows: List[Dict[str, Any]] = []  # Accumulate labeled pair feature dictionaries
    for r_idx, res_row in res_pool.iterrows():  # Iterate over each sampled resume row
        cat = str(res_row["Category"])  # Read resume domain category string
        r_skills = parse_semicolon_skills(res_row.get("extracted_skills", ""))  # Parse resume skill list
        r_years = float(res_row.get("years_experience", 0.0))  # Read candidate experience years
        r_edu = int(res_row.get("education_level", 0))  # Read encoded candidate education level
        r_clean = str(res_row.get("clean_text", ""))  # Read cleaned resume text string
        r_wc = len(r_clean.split())  # Count words in cleaned resume text

        same_dom_idx = domain_to_indices.get(cat, np.array([], dtype=int))  # Fetch indices of same-domain jobs
        if len(same_dom_idx) == 0:  # Skip resume if no jobs share its domain
            continue  # Move to next resume

        # Compute cosine sim against a sampled pool of same-domain + cross-domain jobs
        sample_same = rng.choice(same_dom_idx, size=min(40, len(same_dom_idx)), replace=False)  # Sample up to 40 same-domain jobs
        other_pool = all_job_indices[jobs_df["domain_hint"].astype(str).to_numpy() != cat]  # Indices of all cross-domain jobs
        sample_other = rng.choice(other_pool, size=min(40, len(other_pool)), replace=False)  # Sample up to 40 cross-domain jobs

        candidate_idx = np.concatenate([sample_same, sample_other])  # Combine same-domain and cross-domain candidates
        sims = cosine_similarity(res_vecs[r_idx], job_matrix[candidate_idx]).ravel()  # Compute TF-IDF cosine similarity for all candidates

        pos_count = 0  # Counter of positive pairs collected for this resume
        neg_count = 0  # Counter of negative pairs collected for this resume

        # Order same-domain candidates so high-alignment pairs become positives, low-alignment become hard negatives
        same_pairs = list(zip(sample_same, sims[: len(sample_same)]))  # Pair same-domain job indices with similarity scores
        same_pairs.sort(key=lambda x: x[1], reverse=True)  # Sort same-domain candidates descending by similarity

        for j_idx, sim in same_pairs:  # Inspect sorted same-domain candidate jobs
            j_row = jobs_df.iloc[j_idx]  # Retrieve job row Series
            j_skills = parse_semicolon_skills(j_row.get("extracted_skills", ""))  # Parse job skill list
            _, _, cov, _ = compute_skill_overlap(r_skills, j_skills)  # Compute skill coverage ratio for this pair
            exp_m = compute_experience_match(  # Compute experience compatibility score in [0, 1]
                r_years, float(j_row["exp_min_years"]), float(j_row["exp_max_years"])  # Pass resume years and job range
            )  # End of compute_experience_match call
            is_fit = (cov >= 0.15 or sim >= 0.12) and exp_m >= 0.45  # Weak-supervision rule defining positive fit

            if is_fit and pos_count < pos_per_resume:  # Record positive pair if rule passes and quota not full
                feat = build_pair_feature_vector(  # Compute pairwise ML feature vector dict
                    resume_skills=r_skills,  # Candidate skills
                    resume_years=r_years,  # Candidate experience years
                    resume_edu_level=r_edu,  # Candidate education level
                    resume_word_count=r_wc,  # Candidate resume word count
                    job_skills=j_skills,  # Job skills
                    job_min_years=float(j_row["exp_min_years"]),  # Job min required years
                    job_max_years=float(j_row["exp_max_years"]),  # Job max required years
                    job_edu_level=int(j_row["education_level"]),  # Job education requirement
                    tfidf_cosine_sim=float(sim),  # Precomputed TF-IDF cosine similarity
                    title_overlap_ratio=compute_title_token_overlap(r_clean, str(j_row["Title"])),  # Title token overlap ratio
                )  # End of build_pair_feature_vector call
                feat["resume_id"] = res_row["ID"]  # Attach resume group ID for leakage-free splitting
                feat["job_id"] = j_row["JobID"]  # Attach job ID metadata
                feat["fit_label"] = 1  # Assign positive shortlisting label
                rows.append(feat)  # Append positive example to dataset
                pos_count += 1  # Increment positive counter
            elif not is_fit and neg_count < max(1, neg_per_resume // 2):  # Collect hard negatives from mismatched same-domain jobs
                feat = build_pair_feature_vector(  # Compute pairwise ML feature vector dict
                    resume_skills=r_skills,  # Candidate skills
                    resume_years=r_years,  # Candidate experience years
                    resume_edu_level=r_edu,  # Candidate education level
                    resume_word_count=r_wc,  # Candidate resume word count
                    job_skills=j_skills,  # Job skills
                    job_min_years=float(j_row["exp_min_years"]),  # Job min required years
                    job_max_years=float(j_row["exp_max_years"]),  # Job max required years
                    job_edu_level=int(j_row["education_level"]),  # Job education requirement
                    tfidf_cosine_sim=float(sim),  # Precomputed TF-IDF cosine similarity
                    title_overlap_ratio=compute_title_token_overlap(r_clean, str(j_row["Title"])),  # Title token overlap ratio
                )  # End of build_pair_feature_vector call
                feat["resume_id"] = res_row["ID"]  # Attach resume group ID
                feat["job_id"] = j_row["JobID"]  # Attach job ID metadata
                feat["fit_label"] = 0  # Assign negative shortlisting label
                rows.append(feat)  # Append hard-negative example to dataset
                neg_count += 1  # Increment negative counter

        # Cross-domain negatives
        other_pairs = list(zip(sample_other, sims[len(sample_same) :]))  # Pair cross-domain job indices with similarity scores
        for j_idx, sim in other_pairs:  # Fill remaining negative quota with cross-domain pairs
            if neg_count >= neg_per_resume:  # Stop once negative quota is satisfied
                break  # Exit cross-domain loop
            j_row = jobs_df.iloc[j_idx]  # Retrieve cross-domain job row
            j_skills = parse_semicolon_skills(j_row.get("extracted_skills", ""))  # Parse job skill list
            feat = build_pair_feature_vector(  # Compute pairwise ML feature vector dict
                resume_skills=r_skills,  # Candidate skills
                resume_years=r_years,  # Candidate experience years
                resume_edu_level=r_edu,  # Candidate education level
                resume_word_count=r_wc,  # Candidate resume word count
                job_skills=j_skills,  # Job skills
                job_min_years=float(j_row["exp_min_years"]),  # Job min required years
                job_max_years=float(j_row["exp_max_years"]),  # Job max required years
                job_edu_level=int(j_row["education_level"]),  # Job education requirement
                tfidf_cosine_sim=float(sim),  # Precomputed TF-IDF cosine similarity
                title_overlap_ratio=compute_title_token_overlap(r_clean, str(j_row["Title"])),  # Title token overlap ratio
            )  # End of build_pair_feature_vector call
            feat["resume_id"] = res_row["ID"]  # Attach resume group ID
            feat["job_id"] = j_row["JobID"]  # Attach job ID metadata
            feat["fit_label"] = 0  # Assign negative shortlisting label
            rows.append(feat)  # Append cross-domain negative example
            neg_count += 1  # Increment negative counter

    pairs_df = pd.DataFrame(rows)  # Convert accumulated pair records into DataFrame
    pairs_df.to_csv(FIT_PAIRS_PATH, index=False)  # Persist generated training pairs CSV to disk
    return pairs_df  # Return pairs DataFrame


def train_and_evaluate_fit_predictor(  # Define trainer comparing 3 supervised fit predictors
    pairs_df: pd.DataFrame,  # Labeled pairwise feature DataFrame
    save_path: Optional[Path] = None,  # Optional custom destination path for winning artifact
) -> Dict[str, Any]:  # Return dictionary of evaluation metrics, matrix, and feature importances
    """Train Logistic Regression, Random Forest, and XGBoost on (resume, job) pairs; save best."""
    ensure_project_dirs()  # Ensure artifact output directories exist
    X = pairs_df[PAIR_FEATURE_COLUMNS].to_numpy(dtype=np.float32)  # Extract feature matrix as float32 NumPy array
    y = pairs_df["fit_label"].to_numpy(dtype=int)  # Extract binary fit labels as integer array
    groups = pairs_df["resume_id"].to_numpy()  # Extract resume IDs to group train/test splits

    # Group split prevents the same resume from appearing in both train and test folds
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)  # Create single grouped train/test splitter
    train_idx, test_idx = next(gss.split(X, y, groups=groups))  # Generate non-overlapping resume-grouped indices
    X_train, X_test = X[train_idx], X[test_idx]  # Slice feature matrix into train and test folds
    y_train, y_test = y[train_idx], y[test_idx]  # Slice target labels into train and test folds

    candidates = {  # Map candidate model names to unfitted estimators/pipelines
        "LogisticRegression": Pipeline([  # Scaled linear probabilistic baseline
            ("scaler", StandardScaler()),  # Standardize numerical features to zero mean and unit variance
            ("clf", LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)),  # Balanced L2 logistic regression
        ]),  # End of LogisticRegression pipeline
        "RandomForest": RandomForestClassifier(  # Bagged decision-tree ensemble
            n_estimators=200,  # Train 200 trees
            max_depth=10,  # Cap tree depth to reduce overfitting
            class_weight="balanced",  # Adjust weights inversely to class frequency
            random_state=RANDOM_STATE,  # Fix random seed for reproducibility
            n_jobs=-1,  # Use all CPU cores
        ),  # End of RandomForestClassifier
        "XGBoost": XGBClassifier(  # Gradient boosted decision trees classifier
            n_estimators=200,  # Build 200 boosting rounds
            max_depth=5,  # Limit individual tree depth
            learning_rate=0.08,  # Step-size shrinkage per boosting iteration
            subsample=0.85,  # Sample 85% of rows per tree
            colsample_bytree=0.85,  # Sample 85% of features per tree
            eval_metric="logloss",  # Optimize binary log-loss objective
            random_state=RANDOM_STATE,  # Fix random seed
            n_jobs=-1,  # Parallelize across all CPU cores
        ),  # End of XGBClassifier
    }  # End of candidates dictionary

    comparison: List[Dict[str, Any]] = []  # Accumulate benchmark metrics per model
    best_name = ""  # Track name of best-performing model
    best_auc = -1.0  # Track highest test ROC-AUC achieved
    best_model = None  # Store best fitted estimator object
    best_cm = None  # Store confusion matrix of best model

    for name, model in candidates.items():  # Train and evaluate each candidate model
        model.fit(X_train, y_train)  # Fit model on grouped training split
        y_pred = model.predict(X_test)  # Predict binary fit labels on test split
        y_prob = model.predict_proba(X_test)[:, 1]  # Extract predicted probability of positive class fit=1

        acc = float(accuracy_score(y_test, y_pred))  # Compute classification accuracy
        prec = float(precision_score(y_test, y_pred, zero_division=0))  # Compute binary precision
        rec = float(recall_score(y_test, y_pred, zero_division=0))  # Compute binary recall
        f1 = float(f1_score(y_test, y_pred, zero_division=0))  # Compute binary F1 score
        roc = float(roc_auc_score(y_test, y_prob))  # Compute ROC-AUC using positive-class probabilities
        cm = confusion_matrix(y_test, y_pred).tolist()  # Compute confusion matrix as nested Python lists

        comparison.append({  # Record rounded metrics for this model
            "model": name,  # Candidate model identifier
            "accuracy": round(acc, 4),  # Accuracy rounded to 4 decimals
            "precision": round(prec, 4),  # Precision rounded to 4 decimals
            "recall": round(rec, 4),  # Recall rounded to 4 decimals
            "f1_score": round(f1, 4),  # F1 score rounded to 4 decimals
            "roc_auc": round(roc, 4),  # ROC-AUC rounded to 4 decimals
        })  # End of metrics entry dict

        if roc > best_auc:  # Check if current model beats best ROC-AUC so far
            best_auc = roc  # Update best ROC-AUC
            best_name = name  # Update winning model name
            best_model = model  # Save winning fitted model
            best_cm = cm  # Save winning confusion matrix

    # Extract feature importances if available
    feature_importances: Dict[str, float] = {}  # Map feature column name to normalized importance score
    if hasattr(best_model, "feature_importances_"):  # Handle tree-based models exposing feature_importances_
        for col, imp in zip(PAIR_FEATURE_COLUMNS, best_model.feature_importances_):  # Pair column names with importances
            feature_importances[col] = round(float(imp), 4)  # Store rounded importance float
    elif hasattr(best_model, "named_steps") and "clf" in best_model.named_steps:  # Handle scaled logistic regression pipeline
        coefs = np.abs(best_model.named_steps["clf"].coef_[0])  # Take absolute values of learned linear coefficients
        coefs = coefs / (coefs.sum() + 1e-9)  # Normalize coefficients to sum to 1 (avoiding divide-by-zero)
        for col, imp in zip(PAIR_FEATURE_COLUMNS, coefs):  # Pair column names with normalized weights
            feature_importances[col] = round(float(imp), 4)  # Store rounded normalized coefficient weight

    out_path = save_path or FIT_PREDICTOR_MODEL_PATH  # Choose custom save path or default configured path
    joblib.dump({"model": best_model, "feature_columns": PAIR_FEATURE_COLUMNS}, out_path)  # Persist model and ordered feature schema

    return {  # Return structured training and evaluation summary
        "best_model_name": best_name,  # Name of winning fit predictor
        "total_pairs": int(len(pairs_df)),  # Total labeled pairs used
        "positive_rate": round(float(y.mean()), 4),  # Proportion of positive fit=1 examples
        "train_size": int(len(X_train)),  # Number of training pairs
        "test_size": int(len(X_test)),  # Number of test pairs
        "comparison": comparison,  # Metrics comparison list across candidates
        "confusion_matrix": best_cm,  # Confusion matrix of winning model
        "feature_importances": feature_importances,  # Normalized feature importance dict
        "model_path": str(out_path),  # String path where model artifact was saved
    }  # End of returned summary dictionary


def load_fit_predictor(path: Optional[Path] = None) -> Dict[str, Any]:  # Define loader for saved fit predictor bundle
    """Load the persisted shortlisting/fit predictor artifact."""
    resolved = path or FIT_PREDICTOR_MODEL_PATH  # Choose custom path or default configured path
    return joblib.load(resolved)  # Deserialize and return predictor artifact dict


def predict_job_fit_scores(  # Define inference helper scoring shortlisting fit for recommended jobs
    resume_profile: Dict[str, Any],  # Parsed candidate resume profile dict
    resume_clean_text: str,  # Cleaned resume text string for title overlap calculation
    recommended_jobs_df: pd.DataFrame,  # Candidate recommended jobs DataFrame
    fit_artifact: Optional[Dict[str, Any]] = None,  # Optional preloaded fit predictor artifact
) -> pd.DataFrame:  # Return copy of DataFrame augmented with fit probability, percentage, and verdict
    """Predict shortlisting probability (0-100%) for each recommended job row."""
    if recommended_jobs_df.empty:  # Skip scoring when no recommendations exist
        return recommended_jobs_df  # Return empty DataFrame unchanged

    art = fit_artifact or load_fit_predictor()  # Reuse passed artifact or load from disk
    model = art["model"]  # Unpack trained fit predictor estimator

    feature_dicts: List[Dict[str, float]] = []  # Collect engineered pairwise feature dicts
    for _, row in recommended_jobs_df.iterrows():  # Build feature dict for each recommended job
        feat = build_pair_feature_vector(  # Compute pairwise features matching training schema
            resume_skills=resume_profile.get("technical_skills", []),  # Candidate technical skills list
            resume_years=float(resume_profile.get("years_experience", 0.0)),  # Candidate experience years
            resume_edu_level=int(resume_profile.get("education_level", 0)),  # Candidate encoded education level
            resume_word_count=int(resume_profile.get("word_count", 250)),  # Candidate word count (250 fallback)
            job_skills=row.get("job_skills", []),  # Job required skills list
            job_min_years=float(row.get("exp_min_years", 0.0)),  # Job minimum years required
            job_max_years=float(row.get("exp_max_years", 2.0)),  # Job maximum years required
            job_edu_level=int(row.get("education_level", 0)),  # Job education level
            tfidf_cosine_sim=float(row.get("cosine_similarity", 0.0)),  # Precomputed TF-IDF cosine similarity
            title_overlap_ratio=compute_title_token_overlap(  # Compute fraction of job title tokens present in resume
                resume_clean_text, str(row.get("Title", ""))  # Cleaned resume text and job title string
            ),  # End of title overlap call
        )  # End of build_pair_feature_vector call
        feature_dicts.append(feat)  # Append computed feature dict

    X = features_dict_to_array(feature_dicts)  # Convert feature dicts into ordered 2D array
    probs = model.predict_proba(X)[:, 1]  # Predict positive-class shortlisting probabilities
    out = recommended_jobs_df.copy()  # Copy DataFrame to avoid mutating caller input
    probs_f64 = np.asarray(probs, dtype=np.float64)  # Cast probabilities to float64 for clean rounding
    out["fit_probability"] = np.round(probs_f64, 4)  # Store raw probability rounded to 4 decimals
    out["fit_score_pct"] = np.round(probs_f64 * 100.0, 1)  # Store percentage score (0-100) rounded to 1 decimal
    out["fit_verdict"] = np.where(  # Assign categorical fit verdict based on probability thresholds
        probs_f64 >= 0.70,  # Threshold for strong fit
        "Strong Fit",  # Label when probability >= 0.70
        np.where(probs_f64 >= 0.45, "Moderate Fit", "Upskill Needed"),  # Label 0.45-0.69 as Moderate Fit else Upskill Needed
    )  # End of np.where assignment
    return out  # Return enriched recommendations DataFrame
