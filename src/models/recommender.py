"""Unsupervised Job Recommendation Engine (TF-IDF + Cosine Similarity)."""

from pathlib import Path  # Import Path for artifact file paths
import re  # Import regex for recommendation title normalization
from typing import Any, Dict, List, Optional, Sequence, Tuple  # Import type annotation helpers

import joblib  # Import joblib to persist and load TF-IDF bundle artifacts
import numpy as np  # Import NumPy for boolean masks, sorting, and numeric ops
import pandas as pd  # Import pandas for job and resume DataFrame operations
from sklearn.metrics.pairwise import cosine_similarity  # Import cosine similarity computation for sparse vectors

from src.config import (  # Import project-wide configuration constants and directory helper
    RECOMMENDER_BUNDLE_PATH,  # Default path for saved vectorizer + sparse job matrix bundle
    TFIDF_VECTORIZER_PATH,  # Default path for standalone saved TF-IDF vectorizer
    TOP_N_RECOMMENDATIONS,  # Default number of top jobs to return
    ensure_project_dirs,  # Helper to ensure output directories exist
)  # End of config import block
from src.data.preprocess import clean_text  # Import text normalization helper
from src.features.match_features import (  # Import matching and skill parsing helpers
    compute_experience_match,  # Computes numeric compatibility between candidate and job experience
    compute_skill_overlap,  # Computes matched/missing skills, coverage, and Jaccard similarity
    parse_semicolon_skills,  # Parses semicolon-delimited skill strings into lists
)  # End of match_features import block
from src.features.text_features import build_job_vectorizer, fit_transform_corpus  # Import job TF-IDF builder and fit helper
from src.parsing.resume_parser import extract_job_skills_for_row  # Import canonical job skill extractor/normalizer
from src.salary_utils import format_salary_display  # Format real dataset salary strings cleanly


def fit_recommender(  # Define function to fit and persist the TF-IDF job recommender
    jobs_df: pd.DataFrame,  # Merged jobs corpus DataFrame
    vectorizer_path: Optional[Path] = None,  # Optional override path for the vectorizer pickle
    bundle_path: Optional[Path] = None,  # Optional override path for the compressed bundle pickle
) -> Dict[str, Any]:  # Return dictionary summarizing corpus size and output paths
    """Fit TF-IDF vectorizer over the merged job corpus and persist artifacts."""
    ensure_project_dirs()  # Ensure target artifact directories exist
    df = jobs_df.copy().reset_index(drop=True)  # Copy jobs DataFrame and normalize integer indices
    texts = df["clean_text"].fillna("").astype(str).tolist()  # Extract non-null cleaned job descriptions as strings
    vectorizer, job_matrix = fit_transform_corpus(texts, build_job_vectorizer())  # Fit TF-IDF vectorizer and build sparse job matrix

    vec_out = vectorizer_path or TFIDF_VECTORIZER_PATH  # Resolve vectorizer destination path
    bundle_out = bundle_path or RECOMMENDER_BUNDLE_PATH  # Resolve bundle destination path

    joblib.dump(vectorizer, vec_out)  # Persist fitted TF-IDF vectorizer separately
    joblib.dump({"vectorizer": vectorizer, "job_matrix": job_matrix}, bundle_out, compress=3)  # Persist compressed vectorizer + matrix bundle

    return {  # Return metadata describing the fitted recommender
        "n_jobs": int(job_matrix.shape[0]),  # Total number of indexed job postings
        "n_features": int(job_matrix.shape[1]),  # TF-IDF vocabulary feature count
        "vectorizer_path": str(vec_out),  # String path to saved vectorizer artifact
        "bundle_path": str(bundle_out),  # String path to saved recommender bundle
    }  # End of return metadata dict


def load_recommender_bundle(bundle_path: Optional[Path] = None) -> Dict[str, Any]:  # Define loader for saved recommender bundle
    """Load persisted TF-IDF vectorizer and sparse job matrix."""
    resolved = bundle_path or RECOMMENDER_BUNDLE_PATH  # Choose custom path or default configured bundle path
    return joblib.load(resolved)  # Deserialize and return bundle dictionary


_INTERN_TITLE_REGEX = (  # Regex matching internship, trainee, and entry-level job title tokens
    r"\b(?:intern|internship|trainee|apprentice|fresher|junior|graduate|entry[\s\-]*level)\b"  # Word-bounded entry-level keywords
)  # End of _INTERN_TITLE_REGEX definition
_SENIOR_TITLE_REGEX = (  # Regex matching senior and leadership job title tokens
    r"\b(?:senior|sr\.?|lead|manager|director|vp|head|principal|architect|gm)\b"  # Word-bounded senior keywords
)  # End of _SENIOR_TITLE_REGEX definition


def build_intern_fresher_mask(  # Define function producing boolean mask for entry-level roles
    jobs_df: pd.DataFrame,  # Jobs DataFrame containing Title and experience columns
    strict_title_only: bool = False,  # When True, require entry-level keywords in Title only
) -> np.ndarray:  # Return 1D boolean NumPy array aligned with jobs_df rows
    """Return boolean mask identifying genuine internship, trainee, and entry-level roles."""
    titles = jobs_df["Title"].astype(str)  # Cast job titles column to string series
    intern_title = titles.str.contains(_INTERN_TITLE_REGEX, case=False, na=False, regex=True)  # Flag titles with intern/fresher keywords
    senior_title = titles.str.contains(_SENIOR_TITLE_REGEX, case=False, na=False, regex=True)  # Flag titles with senior/leadership keywords

    if strict_title_only:  # Check whether to restrict strictly to explicit entry-level titles
        return (intern_title & (~senior_title)).to_numpy()  # Require intern keyword and exclude senior titles

    exp_min = pd.to_numeric(jobs_df.get("exp_min_years", 0.0), errors="coerce").fillna(0.0)  # Parse minimum years safely with 0.0 fallback
    exp_max = pd.to_numeric(jobs_df.get("exp_max_years", 2.0), errors="coerce").fillna(2.0)  # Parse maximum years safely with 2.0 fallback
    entry_exp = (exp_min <= 1.0) & (exp_max <= 2.0) & (~senior_title)  # Mark non-senior roles requiring <=1 min and <=2 max years
    return (intern_title | entry_exp).to_numpy()  # Return mask matching explicit intern titles or entry-level experience


_WORK_TYPE_SUFFIX_RE = re.compile(r"\s*\((?:part-time|contract|temporary|full-time)\)\s*$", re.IGNORECASE)  # Strip trailing work-type suffix for diversity dedup.


def _deduplicate_recommendation_rows(rows: List[Dict[str, Any]], top_n: int) -> List[Dict[str, Any]]:  # Keep diverse top-N roles without identical template repeats.
    """Prefer distinct (base_title, responsibilities_prefix) roles when building top-N results."""
    unique_rows: List[Dict[str, Any]] = []
    overflow_rows: List[Dict[str, Any]] = []
    seen_sigs = set()
    for rec in rows:
        base_title = _WORK_TYPE_SUFFIX_RE.sub("", str(rec.get("Title", ""))).strip().lower()
        resp_prefix = str(rec.get("Responsibilities", ""))[:160].strip().lower()
        sig = (base_title, resp_prefix)
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            unique_rows.append(rec)
        else:
            overflow_rows.append(rec)
    return (unique_rows + overflow_rows)[:top_n]


def _apply_experience_filter(jobs_df: pd.DataFrame, experience_filter: str) -> np.ndarray:  # Define helper for experience bucket filtering
    """Filter jobs by named experience bucket or ExperienceLevel substring."""
    flt = experience_filter.strip().lower()  # Normalize filter label for matching
    exp_min = pd.to_numeric(jobs_df.get("exp_min_years", 0.0), errors="coerce").fillna(0.0)  # Parse minimum required years safely
    exp_max = pd.to_numeric(jobs_df.get("exp_max_years", 2.0), errors="coerce").fillna(2.0)  # Parse maximum required years safely
    exp_lvl = jobs_df["ExperienceLevel"].astype(str)  # Cast textual ExperienceLevel column to strings
    titles = jobs_df["Title"].astype(str)  # Cast job Title column to strings

    if flt in {"fresher", "entry", "entry-level", "0 - 1", "0-1"}:  # Handle fresher / 0-1 year bucket
        return build_intern_fresher_mask(jobs_df, strict_title_only=False)  # Reuse inclusive intern/fresher mask
    if flt in {"1 - 3", "1-3"}:  # Handle 1-3 years experience bucket
        return ((exp_max >= 1.0) & (exp_min <= 3.0)).to_numpy()  # Keep jobs whose range overlaps 1-3 years
    if flt in {"2 - 5", "2-5", "3 - 5", "3-5"}:  # Handle 2-5 / 3-5 years experience bucket
        return ((exp_max >= 2.0) & (exp_min <= 5.0)).to_numpy()  # Keep jobs whose range overlaps 2-5 years
    if flt in {"mid-senior (3+ yrs)", "3+ yrs", "3+"}:  # Handle mid-senior 3+ years bucket
        intern_title = titles.str.contains(_INTERN_TITLE_REGEX, case=False, na=False, regex=True)  # Identify intern/fresher titles to exclude
        return ((exp_min >= 2.5) & (~intern_title)).to_numpy()  # Keep non-intern roles needing at least 2.5 years
    if flt in {"senior", "senior (5+ yrs)", "5+ yrs", "5+"}:  # Handle senior 5+ years bucket
        senior_title = titles.str.contains(_SENIOR_TITLE_REGEX, case=False, na=False, regex=True)  # Match senior/lead title tokens
        senior_lvl = exp_lvl.str.contains(r"\b(?:senior|experienced)\b", case=False, na=False, regex=True)  # Match senior/experienced level labels
        return ((exp_min >= 4.0) | senior_lvl | (senior_title & (exp_max >= 3.0))).to_numpy()  # Combine years, level text, and title cues

    return exp_lvl.str.contains(experience_filter, case=False, na=False).values  # Fallback substring match against ExperienceLevel


def score_job_indices(  # Score and format a sequence of job row positions against a resume
    jobs_df: pd.DataFrame,  # Jobs corpus DataFrame
    job_indices: Sequence[int],  # Positional row indices into jobs_df
    sims: np.ndarray,  # 1D cosine similarity array aligned with jobs_df rows
    resume_skills: Sequence[str],  # Candidate skill list
    resume_years: Optional[float] = None,  # Optional candidate experience years
    top_n: Optional[int] = None,  # Optional cutoff after sorting/deduplicating
    deduplicate: bool = True,  # Whether to deduplicate identical role templates
) -> pd.DataFrame:  # Return scored recommendations DataFrame
    """Compute skill overlap, experience match, and blended scores for candidate job indices."""
    rows: List[Dict[str, Any]] = []  # Collect structured recommendation records
    for idx in job_indices:  # Loop over candidate job indices
        pos = int(idx)
        row = jobs_df.iloc[pos]  # Fetch full job row Series
        job_skills = extract_job_skills_for_row(row)  # Extract canonicalized, deduplicated skills for this job row
        matched, missing, coverage, _ = compute_skill_overlap(resume_skills, job_skills)  # Compute skill overlap metrics
        sim_score = float(sims[pos])  # Convert job cosine similarity to Python float
        exp_min = float(row.get("exp_min_years", 0.0))  # Extract minimum required years as float
        exp_max = float(row.get("exp_max_years", 2.0))  # Extract maximum required years as float
        if resume_years is not None:  # Compute 3-factor blended score when experience is provided
            exp_compat = compute_experience_match(float(resume_years), exp_min, exp_max)  # Score experience compatibility in [0, 1]
            blended_pct = round(  # Weighted blend: 55% scaled cosine sim + 25% skill coverage + 20% experience
                (0.55 * min(sim_score * 2.2, 1.0) + 0.25 * coverage + 0.20 * exp_compat) * 100.0,
                2,
            )
        else:  # Compute 2-factor blended score when experience is omitted
            blended_pct = round((0.70 * min(sim_score * 2.2, 1.0) + 0.30 * coverage) * 100.0, 2)
        rows.append({  # Append recommendation record dictionary
            "job_index": pos,  # Positional row index in jobs_df
            "JobID": row.get("JobID", ""),  # Unique job identifier
            "Title": row.get("Title", ""),  # Job title
            "Company": row.get("Company", ""),  # Hiring company name
            "Location": row.get("Location", ""),  # Job location string
            "ExperienceLevel": row.get("ExperienceLevel", ""),  # Raw experience level label
            "Salary": str(row.get("Salary", "") or ""),  # Raw salary string from real dataset
            "salary_display": format_salary_display(row.get("Salary", ""), source=str(row.get("Source", "") or "")),  # Formatted salary badge
            "Source": row.get("Source", ""),  # Dataset source name
            "domain_hint": row.get("domain_hint", "OTHER"),  # Inferred job domain category
            "cluster_id": int(row.get("cluster_id", -1)) if "cluster_id" in row else -1,  # Assigned cluster ID or -1 if unavailable
            "cluster_label": row.get("cluster_label", "") if "cluster_label" in row else "",  # Human-readable cluster label
            "cosine_similarity": round(sim_score, 4),  # Raw TF-IDF cosine similarity rounded to 4 decimals
            "skill_coverage_pct": round(coverage * 100.0, 1),  # Percentage of job skills matched
            "match_score_pct": blended_pct,  # Overall blended recommendation score percentage
            "matched_skills": matched,  # List of overlapping skills
            "missing_skills": missing,  # List of job skills missing from resume
            "job_skills": job_skills,  # Full parsed list of job skills
            "exp_min_years": exp_min,  # Minimum experience required in years
            "exp_max_years": exp_max,  # Maximum experience required in years
            "education_level": int(row.get("education_level", 0)),  # Encoded education requirement level
            "Responsibilities": str(row.get("Responsibilities", ""))[:500],  # Truncated responsibilities preview (first 500 chars)
        })

    if resume_years is not None:  # Re-sort when experience-aware pooling was used
        rows.sort(key=lambda r: (r["match_score_pct"], r["cosine_similarity"]), reverse=True)
    limit = top_n if top_n is not None else len(rows)
    if deduplicate:
        rows = _deduplicate_recommendation_rows(rows, top_n=limit)
    elif top_n is not None:
        rows = rows[:limit]
    return pd.DataFrame(rows)


def recommend_jobs(  # Define main job recommendation and re-ranking function
    resume_text: str,  # Raw resume text to match against jobs
    resume_skills: List[str],  # Extracted candidate skill list
    jobs_df: pd.DataFrame,  # Jobs corpus DataFrame
    bundle: Optional[Dict[str, Any]] = None,  # Optional preloaded recommender bundle
    top_n: int = TOP_N_RECOMMENDATIONS,  # Maximum number of recommendations to return
    source_filter: Optional[str] = None,  # Optional job source filter string
    experience_filter: Optional[str] = None,  # Optional experience bucket filter string
    location_query: Optional[str] = None,  # Optional case-insensitive location substring filter
    title_query: Optional[str] = None,  # Optional case-insensitive title substring filter
    intern_fresher_only: bool = False,  # When True, restrict to intern/fresher/entry roles
    strict_intern_only: bool = False,  # When True, restrict strictly to intern/trainee titles
    resume_years: Optional[float] = None,  # Optional candidate years of experience for re-ranking
) -> pd.DataFrame:  # Return ranked DataFrame of recommended jobs
    """Rank jobs by TF-IDF cosine similarity, skill overlap, and experience compatibility."""
    art = bundle or load_recommender_bundle()  # Reuse provided bundle or load from disk
    vectorizer = art["vectorizer"]  # Unpack fitted TF-IDF vectorizer
    job_matrix = art["job_matrix"]  # Unpack sparse job TF-IDF matrix

    cleaned = clean_text(resume_text)  # Clean resume text using shared preprocessing
    if not cleaned:  # Guard against empty cleaned text
        return pd.DataFrame()  # Return empty DataFrame when no usable text exists

    resume_vec = vectorizer.transform([cleaned])  # Project resume text into the job TF-IDF vector space
    sims = cosine_similarity(resume_vec, job_matrix).ravel()  # Compute cosine similarity against all jobs as 1D array

    mask = np.ones(len(jobs_df), dtype=bool)  # Start with all job rows enabled
    if source_filter and source_filter != "All":  # Apply source filter when specified
        mask &= jobs_df["Source"].astype(str).eq(source_filter).values  # Keep rows matching exact source name
    if experience_filter and experience_filter != "All":  # Apply experience bucket filter when specified
        mask &= _apply_experience_filter(jobs_df, experience_filter)  # Intersect with experience mask
    if location_query and location_query.strip():  # Apply location keyword filter when non-empty
        mask &= jobs_df["Location"].astype(str).str.contains(  # Filter rows whose Location contains query
            location_query.strip(), case=False, na=False, regex=False  # Literal case-insensitive match
        ).values  # Convert Series mask to NumPy array and intersect
    if title_query and title_query.strip():  # Apply title keyword filter when non-empty
        mask &= jobs_df["Title"].astype(str).str.contains(  # Filter rows whose Title contains query
            title_query.strip(), case=False, na=False, regex=False  # Literal case-insensitive match
        ).values  # Convert Series mask to NumPy array and intersect
    if strict_intern_only:  # Enforce strict intern/trainee title filter if requested
        mask &= build_intern_fresher_mask(jobs_df, strict_title_only=True)  # Keep only explicit entry-level titles
    elif intern_fresher_only:  # Enforce inclusive intern/fresher filter if requested
        mask &= build_intern_fresher_mask(jobs_df, strict_title_only=False)  # Keep intern titles and <=2 yr non-senior roles
    elif resume_years is not None and resume_years >= 3.0 and (not experience_filter or experience_filter == "All"):  # Auto-hide intern roles for 3+ yr candidates with no explicit filter
        # For experienced/senior candidates, exclude intern/fresher-only postings when experienced roles exist
        titles = jobs_df["Title"].astype(str)  # Cast titles to strings for regex checks
        intern_title = titles.str.contains(_INTERN_TITLE_REGEX, case=False, na=False, regex=True)  # Identify intern/fresher titles
        senior_title = titles.str.contains(_SENIOR_TITLE_REGEX, case=False, na=False, regex=True)  # Identify senior titles
        exp_max = pd.to_numeric(jobs_df.get("exp_max_years", 2.0), errors="coerce").fillna(2.0)  # Parse max required years safely
        fresher_only = (intern_title & (~senior_title)) | ((exp_max <= 1.0) & (~senior_title))  # Mark postings strictly aimed at freshers/interns
        filtered_mask = mask & (~fresher_only).to_numpy()  # Compute candidate mask excluding fresher-only postings
        if np.any(filtered_mask):  # Only apply exclusion if at least one role remains
            mask = filtered_mask  # Replace mask with experienced-only filtered mask

    candidate_indices = np.where(mask)[0]  # Extract integer positions of all surviving candidate jobs
    if len(candidate_indices) == 0:  # Stop early if filters eliminated all jobs
        return pd.DataFrame()  # Return empty DataFrame

    candidate_sims = sims[candidate_indices]  # Slice cosine similarity scores for filtered candidates
    # Retrieve a wider pool by TF-IDF, then diversify and re-rank with skill coverage and experience compatibility
    pool_size = min(len(candidate_indices), max(top_n * 6, 60))  # Pick wider candidate pool for re-ranking and diversity deduplication
    top_local = np.argsort(candidate_sims)[::-1][:pool_size]  # Indices into candidate_indices ordered by descending similarity
    pool_indices = candidate_indices[top_local]  # Map local top positions back to global jobs_df indices

    return score_job_indices(  # Score, re-rank, and diversify pooled candidate jobs
        jobs_df=jobs_df,
        job_indices=pool_indices,
        sims=sims,
        resume_skills=resume_skills,
        resume_years=resume_years,
        top_n=top_n,
        deduplicate=True,
    )


def evaluate_recommender_precision_at_k(  # Define offline Precision@K evaluation function
    resumes_df: pd.DataFrame,  # Resumes DataFrame with Category and clean_text
    jobs_df: pd.DataFrame,  # Jobs DataFrame with domain_hint labels
    bundle: Optional[Dict[str, Any]] = None,  # Optional preloaded recommender bundle
    k_values: Tuple[int, ...] = (5, 10),  # Cutoff values K to evaluate
    sample_size: int = 120,  # Maximum number of resumes sampled for evaluation
) -> Dict[str, Any]:  # Return dict with evaluated count and P@K scores
    """Evaluate Precision@K using domain-aligned jobs as relevance proxy."""
    art = bundle or load_recommender_bundle()  # Reuse supplied bundle or load from disk
    vectorizer = art["vectorizer"]  # Unpack TF-IDF vectorizer
    job_matrix = art["job_matrix"]  # Unpack sparse job matrix

    # Sample up to sample_size resumes stratified across categories that also appear in domain_hint
    available_domains = set(jobs_df["domain_hint"].unique()) - {"OTHER"}  # Find job domains excluding generic OTHER
    eval_pool = resumes_df[resumes_df["Category"].isin(available_domains)].copy()  # Filter resumes whose category exists in job domains
    if len(eval_pool) == 0:  # Guard against empty evaluation pool
        return {"evaluated_resumes": 0, "precision_at_k": {}}  # Return empty evaluation result

    sample_df = eval_pool.sample(  # Draw deterministic evaluation sample of resumes
        n=min(sample_size, len(eval_pool)), random_state=42  # Cap sample at pool size with fixed seed 42
    ).reset_index(drop=True)  # Reset integer row indices on sample

    resume_vecs = vectorizer.transform(sample_df["clean_text"].fillna("").astype(str).tolist())  # Vectorize sampled resumes into TF-IDF space
    sim_matrix = cosine_similarity(resume_vecs, job_matrix)  # Compute full resume-by-job similarity matrix
    job_domains = jobs_df["domain_hint"].astype(str).to_numpy()  # Extract job domain hints as NumPy string array

    max_k = max(k_values)  # Determine largest cutoff needed when sorting results
    precision_scores: Dict[int, List[float]] = {k: [] for k in k_values}  # Initialize per-K list of precision values

    for i, cat in enumerate(sample_df["Category"].astype(str).tolist()):  # Iterate over each sampled resume index and category
        top_idx = np.argsort(sim_matrix[i])[::-1][:max_k]  # Find indices of top max_k most similar jobs
        top_domains = job_domains[top_idx]  # Look up domain labels of those top jobs
        for k in k_values:  # Compute precision at each requested cutoff K
            hits = np.sum(top_domains[:k] == cat)  # Count top-K jobs sharing the resume's domain
            precision_scores[k].append(float(hits) / float(k))  # Record fraction of domain-aligned hits

    return {  # Return aggregated mean Precision@K metrics
        "evaluated_resumes": int(len(sample_df)),  # Number of resumes scored
        "precision_at_k": {  # Map formatted metric names to mean scores
            f"P@{k}": round(float(np.mean(vals)), 4) for k, vals in precision_scores.items()  # Compute rounded mean precision for each K
        },  # End of precision_at_k dict
    }  # End of returned evaluation dict
