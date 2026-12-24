"""Model A: Supervised Resume Category Classifier (TF-IDF + classical classifiers)."""

from pathlib import Path  # Import Path for filesystem path handling
from typing import Any, Dict, List, Optional, Tuple  # Import type annotation helpers

import joblib  # Import joblib to serialize and deserialize trained pipelines
import numpy as np  # Import NumPy for array sorting and indexing
import pandas as pd  # Import pandas for DataFrame input handling
from sklearn.calibration import CalibratedClassifierCV  # Import probability calibrator for LinearSVC
from sklearn.ensemble import RandomForestClassifier  # Import Random Forest classifier candidate
from sklearn.linear_model import LogisticRegression  # Import Logistic Regression classifier candidate
from sklearn.metrics import (  # Import classification evaluation metric functions
    accuracy_score,  # Overall fraction of correct predictions
    classification_report,  # Per-class precision, recall, and F1 report
    confusion_matrix,  # True-vs-predicted class count matrix
    f1_score,  # Harmonic mean of precision and recall
    precision_score,  # Positive predictive value metric
    recall_score,  # Sensitivity / true positive rate metric
    roc_auc_score,  # Multi-class area under the ROC curve metric
)  # End of metrics import block
from sklearn.model_selection import train_test_split  # Import stratified train/test splitter
from sklearn.pipeline import Pipeline  # Import Pipeline to chain vectorizer and classifier
from sklearn.svm import LinearSVC  # Import linear Support Vector Machine classifier

from src.config import (  # Import shared project configuration constants and helper
    CLASSIFIER_MODEL_PATH,  # Default output path for the saved classifier model
    RANDOM_STATE,  # Deterministic random seed for reproducibility
    TEST_SIZE,  # Fraction of data reserved for the test split
    ensure_project_dirs,  # Helper that creates required project directories
)  # End of config import block
from src.data.preprocess import clean_text  # Import text normalization helper for inference
from src.features.text_features import build_classifier_vectorizer  # Import TF-IDF vectorizer factory for classification


def train_and_evaluate_classifier(  # Define function to train, compare, and persist resume classifiers
    resumes_df: pd.DataFrame,  # Input DataFrame containing cleaned resume text and categories
    save_path: Optional[Path] = None,  # Optional override path for saving the best pipeline
) -> Dict[str, Any]:  # Return dictionary summarizing evaluation metrics and artifact location
    """Train Logistic Regression, Linear SVM, and Random Forest; persist the best model."""
    ensure_project_dirs()  # Ensure artifact and output directories exist before saving
    df = resumes_df.dropna(subset=["clean_text", "Category"]).copy()  # Drop rows missing text or label and copy DataFrame
    df = df[df["clean_text"].str.len() > 10].reset_index(drop=True)  # Filter out trivially short texts and reset row indices

    X = df["clean_text"].astype(str).tolist()  # Extract feature texts as a list of strings
    y = df["Category"].astype(str).tolist()  # Extract target category labels as a list of strings

    X_train, X_test, y_train, y_test = train_test_split(  # Split dataset into stratified training and test sets
        X,  # Input resume text list
        y,  # Target category label list
        test_size=TEST_SIZE,  # Hold out configured fraction for testing
        random_state=RANDOM_STATE,  # Fix random seed for repeatable splits
        stratify=y,  # Preserve class distribution across train and test sets
    )  # End of train_test_split call

    candidates = {  # Map candidate model names to unfitted scikit-learn pipelines
        "LogisticRegression": Pipeline([  # Linear probabilistic baseline pipeline
            ("tfidf", build_classifier_vectorizer()),  # Transform raw text into TF-IDF features
            ("clf", LogisticRegression(C=3.0, class_weight="balanced", max_iter=1500, random_state=RANDOM_STATE)),  # Balanced L2 logistic classifier with higher C
        ]),  # End of LogisticRegression pipeline
        "LinearSVC_Calibrated": Pipeline([  # Margin-based SVM pipeline wrapped for probabilities
            ("tfidf", build_classifier_vectorizer()),  # Transform raw text into TF-IDF features
            ("clf", CalibratedClassifierCV(  # Wrap LinearSVC with Platt scaling via CV to expose predict_proba
                LinearSVC(C=1.0, class_weight="balanced", random_state=RANDOM_STATE),  # Balanced linear SVM base estimator
                cv=3,  # Use 3-fold cross-validation for probability calibration
            )),  # End of CalibratedClassifierCV
        ]),  # End of LinearSVC_Calibrated pipeline
        "RandomForest": Pipeline([  # Ensemble decision-tree pipeline
            ("tfidf", build_classifier_vectorizer()),  # Transform raw text into TF-IDF features
            ("clf", RandomForestClassifier(  # Configure Random Forest estimator
                n_estimators=250,  # Train 250 decision trees
                class_weight="balanced_subsample",  # Rebalance class weights per bootstrap sample
                random_state=RANDOM_STATE,  # Fix random seed for tree building
                n_jobs=-1,  # Parallelize training across all available CPU cores
            )),  # End of RandomForestClassifier
        ]),  # End of RandomForest pipeline
    }  # End of candidates dictionary

    comparison: List[Dict[str, Any]] = []  # Accumulate evaluation metrics for each candidate model
    best_name = ""  # Track name of the top-scoring model
    best_score = -1.0  # Track highest weighted ROC-AUC score seen so far
    best_pipeline = None  # Store the best fitted pipeline object
    best_y_pred = None  # Store test predictions from the best pipeline
    best_y_proba = None  # Store predicted probabilities from the best pipeline

    for name, pipeline in candidates.items():  # Iterate over each candidate name and pipeline
        pipeline.fit(X_train, y_train)  # Fit TF-IDF vectorizer and classifier on training split
        y_pred = pipeline.predict(X_test)  # Predict discrete category labels on test split
        y_proba = pipeline.predict_proba(X_test)  # Predict per-class probability distributions on test split
        classes = pipeline.classes_  # Retrieve ordered list of class labels learned by the pipeline

        acc = float(accuracy_score(y_test, y_pred))  # Compute overall classification accuracy
        prec = float(precision_score(y_test, y_pred, average="macro", zero_division=0))  # Compute unweighted macro precision
        rec = float(recall_score(y_test, y_pred, average="macro", zero_division=0))  # Compute unweighted macro recall
        macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))  # Compute unweighted macro F1 score
        weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))  # Compute support-weighted F1 score
        try:  # Attempt multi-class ROC-AUC computation
            roc_auc = float(roc_auc_score(y_test, y_proba, multi_class="ovr", average="weighted", labels=classes))  # Compute weighted one-vs-rest ROC-AUC
        except Exception:  # Fall back cleanly if ROC-AUC cannot be computed for a split
            roc_auc = 0.0  # Default ROC-AUC to 0.0 on error

        comparison.append({  # Record rounded metrics for this candidate model
            "model": name,  # Candidate model identifier
            "accuracy": round(acc, 4),  # Accuracy rounded to 4 decimals
            "macro_precision": round(prec, 4),  # Macro precision rounded to 4 decimals
            "macro_recall": round(rec, 4),  # Macro recall rounded to 4 decimals
            "macro_f1": round(macro_f1, 4),  # Macro F1 rounded to 4 decimals
            "weighted_f1": round(weighted_f1, 4),  # Weighted F1 rounded to 4 decimals
            "weighted_roc_auc": round(roc_auc, 4),  # Weighted ROC-AUC rounded to 4 decimals
        })  # End of metrics entry dict

        if roc_auc > best_score:  # Check if current model beats the best ROC-AUC so far
            best_score = roc_auc  # Update best ROC-AUC score
            best_name = name  # Update best model name
            best_pipeline = pipeline  # Save best fitted pipeline
            best_y_pred = y_pred  # Save best test label predictions
            best_y_proba = y_proba  # Save best test probability matrix

    classes = best_pipeline.classes_.tolist()  # Convert winning model's class array to Python list
    cm = confusion_matrix(y_test, best_y_pred, labels=classes)  # Compute confusion matrix aligned to class order
    report_dict = classification_report(y_test, best_y_pred, output_dict=True, zero_division=0)  # Build per-class metrics dictionary

    out_path = save_path or CLASSIFIER_MODEL_PATH  # Choose custom save path or default configured path
    joblib.dump(best_pipeline, out_path)  # Serialize winning pipeline to disk with joblib

    return {  # Return structured training and evaluation summary
        "best_model_name": best_name,  # Name of the selected winning classifier
        "train_size": int(len(X_train)),  # Number of training samples
        "test_size": int(len(X_test)),  # Number of test samples
        "n_classes": len(classes),  # Total count of target categories
        "classes": classes,  # Ordered list of category names
        "comparison": comparison,  # Metrics table for all candidate models
        "classification_report": report_dict,  # Per-class precision/recall/F1 dict for best model
        "confusion_matrix": cm.tolist(),  # Confusion matrix serialized as nested Python lists
        "model_path": str(out_path),  # String path where the model artifact was saved
    }  # End of returned summary dictionary


def load_classifier(path: Optional[Path] = None) -> Pipeline:  # Define helper to load saved classifier pipeline
    """Load the persisted resume category classifier pipeline."""
    resolved = path or CLASSIFIER_MODEL_PATH  # Use provided path or fall back to default constant
    return joblib.load(resolved)  # Deserialize and return the saved pipeline


def predict_resume_category(  # Define inference helper returning primary label and top-K probabilities
    resume_text: str,  # Raw resume text to classify
    model: Optional[Pipeline] = None,  # Optional preloaded classifier pipeline
    top_k: int = 3,  # Number of highest-probability categories to return
) -> Tuple[str, List[Tuple[str, float]]]:  # Return (top_label, [(label, probability), ...])
    """Predict primary resume category and top-K class probabilities."""
    clf = model or load_classifier()  # Reuse supplied pipeline or load from disk
    cleaned = clean_text(resume_text)  # Normalize raw resume text using training preprocessing
    if not cleaned:  # Handle empty or whitespace-only cleaned text
        return "UNKNOWN", []  # Return sentinel label with no probability entries
    proba = clf.predict_proba([cleaned])[0]  # Compute probability vector for the single resume
    classes = clf.classes_  # Retrieve ordered category labels matching probability indices
    order = np.argsort(proba)[::-1][:top_k]  # Get indices of the top-K classes sorted descending by probability
    top_predictions = [(str(classes[idx]), float(proba[idx])) for idx in order]  # Pair each top class name with its float probability
    return top_predictions[0][0], top_predictions  # Return top predicted label alongside full top-K list
