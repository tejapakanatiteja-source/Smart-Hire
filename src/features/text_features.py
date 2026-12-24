"""TF-IDF vectorization utilities for resume classification and job recommendation."""

from typing import Iterable, Tuple  # Import typing helpers for text iterables and return tuples.

from scipy.sparse import csr_matrix  # Import sparse matrix type returned by TfidfVectorizer.
from sklearn.feature_extraction.text import TfidfVectorizer  # Import scikit-learn TF-IDF vectorizer.

from src.config import CLASSIFIER_TFIDF_PARAMS, JOB_TFIDF_PARAMS  # Import tuned TF-IDF parameter dicts.


def build_classifier_vectorizer() -> TfidfVectorizer:  # Factory for resume classifier TF-IDF vectorizer.
    """Create a configured TF-IDF vectorizer for resume domain classification."""
    return TfidfVectorizer(**CLASSIFIER_TFIDF_PARAMS)  # Instantiate vectorizer unpacked with classifier settings.


def build_job_vectorizer() -> TfidfVectorizer:  # Factory for job corpus TF-IDF vectorizer.
    """Create a configured TF-IDF vectorizer for the job corpus & similarity engine."""
    return TfidfVectorizer(**JOB_TFIDF_PARAMS)  # Instantiate vectorizer unpacked with job-corpus settings.


def fit_transform_corpus(  # Fit a vectorizer on a corpus and return both the vectorizer and sparse matrix.
    texts: Iterable[str],  # Iterable of cleaned document strings to vectorize.
    vectorizer: TfidfVectorizer | None = None,  # Optional preconfigured vectorizer; defaults to job vectorizer.
) -> Tuple[TfidfVectorizer, csr_matrix]:  # Return fitted vectorizer and its CSR TF-IDF matrix.
    """Fit a TF-IDF vectorizer on texts and return (vectorizer, sparse matrix)."""
    vec = vectorizer or build_job_vectorizer()  # Reuse supplied vectorizer or create default job vectorizer.
    matrix = vec.fit_transform(texts)  # Learn vocabulary/IDF weights and transform texts to sparse matrix.
    return vec, matrix  # Return fitted vectorizer alongside computed feature matrix.
