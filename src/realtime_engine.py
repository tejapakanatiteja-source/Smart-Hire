"""Unified real-time classical ML inference and skill-simulation engine for SmartHire."""

from collections import Counter  # Import Counter for case-insensitive role skill demand tallying
from dataclasses import dataclass  # Import dataclass decorator for the engine container
import re  # Import regex module for senior resume title cues and boundary matching
import time  # Import time module for high-resolution per-stage latency measurements
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple  # Import type annotation helpers
import json

import numpy as np  # Import NumPy for boolean masks and vectorized similarity slicing
import pandas as pd  # Import pandas for job corpus and recommendation DataFrames
from sklearn.metrics.pairwise import cosine_similarity  # Import sparse cosine similarity helper

from src.config import (  # Import processed corpus path, skill taxonomies, and default top-N constant
    METRICS_SUMMARY_PATH,
    SOFT_SKILLS,
    TECHNICAL_SKILLS,
    TOP_N_RECOMMENDATIONS,
    resolve_jobs_corpus_path,
)
from src.data.preprocess import clean_text  # Import shared text cleaning function
from src.features.match_features import compute_skill_overlap, normalize_skill_list  # Import skill matching and normalization helpers
from src.models.classifier import load_classifier, predict_resume_category  # Import Model A loader and predictor
from src.models.clustering import (  # Import clustering, skill-gap, and mentor functions
    assign_resume_to_cluster,  # Projects resume into SVD space and assigns nearest job cluster
    generate_skill_gap_report,  # Builds matched/missing skill report against cluster and jobs
    load_clustering_bundle,  # Loads saved SVD, K-Means, NMF, and profile artifacts
    rule_based_career_mentor,  # Deterministic non-LLM Q&A mentor backed by ML outputs
)  # End of clustering import block
from src.models.fit_predictor import load_fit_predictor, predict_job_fit_scores  # Import Model B loader and scoring helper
from src.models.recommender import (  # Import recommender bundle loader, mask helper, and scorer
    _apply_experience_filter,
    build_intern_fresher_mask,  # Identifies internship/trainee/entry-level job rows
    load_recommender_bundle,  # Loads fitted TF-IDF vectorizer and sparse job matrix
    recommend_jobs,  # Ranks jobs via cosine similarity, skill overlap, and experience match
    score_job_indices,  # Shared scorer for arbitrary job index slices
)  # End of recommender import block
from src.parsing.resume_parser import (  # Import document text extraction, profiling, and validation helpers
    extract_job_skills_for_row,  # Extracts canonicalized, deduplicated skills for a job row
    extract_text_from_bytes,  # Extracts plain text from uploaded PDF/DOCX/TXT bytes
    parse_resume_profile,  # Extracts structured skills, experience, education, and word count
    validate_resume_document,  # Checks whether a document matches standard resume structure
)  # End of resume_parser import block
from src.salary_utils import compute_role_salary_benchmark  # Compute real-time INR/USD role salary benchmarks from corpus
from src.skill_guide import clean_family_label, lookup_learning_guide


class InvalidResumeError(ValueError):  # Custom exception raised for invalid or non-resume documents
    """Raised when an uploaded or submitted document fails resume structure validation."""

    def __init__(self, validation: Dict[str, Any], message: Optional[str] = None) -> None:  # Initialize with validation metadata and optional custom message
        self.validation = validation  # Store validation report dict on the exception instance
        doc_type = validation.get("document_type_guess", "Non-Resume Document")  # Read guessed document type or fallback label
        mistakes = validation.get("mistakes", [])  # Read list of detected structural issues
        detail = "; ".join(mistakes[:3]) if mistakes else "Missing standard resume structure."  # Summarize up to 3 issues or use default message
        super().__init__(message or f"This document is not a valid resume ({doc_type}): {detail}")  # Forward custom or formatted error message to ValueError


_SENIOR_CV_CUE_RE = re.compile(  # Precompiled regex detecting senior/leadership keywords in resumes
    r"\b(?:senior|sr\.?|staff|principal|lead|architect|manager|director|vp|head\s+of)\b",  # Word-bounded seniority indicators
    re.IGNORECASE,  # Match regardless of letter casing
)  # End of _SENIOR_CV_CUE_RE compilation

_CANONICAL_TECH_MAP: Dict[str, str] = {s.lower(): s for s in TECHNICAL_SKILLS}  # Map lowercase technical skills to canonical casing
_TECH_ORDER_RANK: Dict[str, int] = {s.lower(): idx for idx, s in enumerate(TECHNICAL_SKILLS)}  # Tie-break priority matching taxonomy order
_NON_TECH_ROADMAP_NOISE = {s.lower() for s in SOFT_SKILLS} | {  # Soft-skill and boilerplate phrases excluded from technical role benchmarks
    "communication skills", "problem-solving", "attention to detail",
    "team leadership", "interpersonal skills", "research skills",
}
_GENERIC_ROLE_WORDS = {  # Generic title words that should not trigger unrelated skill/semantic fallbacks alone
    "developer", "engineer", "programmer", "architect", "analyst", "scientist",
    "specialist", "manager", "lead", "senior", "sr", "junior", "jr", "intern",
    "internship", "trainee", "fresher", "associate", "consultant", "executive",
    "officer", "coordinator", "administrator", "admin", "designer", "technician",
    "assistant", "head", "director", "vp", "role", "jobs", "job", "staff", "principal",
}
_ROLE_STOP_WORDS = {"and", "or", "for", "the", "of", "in", "to", "with", "a", "an", "on", "at", "by"}
_PRESERVED_SLASH_TOKENS = {s.lower() for s in TECHNICAL_SKILLS if "/" in s}  # Keep tokens like UI/UX and CI/CD intact


def _boundary_pattern(phrase: str) -> str:  # Build boundary-safe regex preventing C->C++, Java->JavaScript, React->Reaction, ML->XML
    """Return a non-alphanumeric/+/# boundary regex pattern for a role or skill phrase."""
    return rf"(?<![a-z0-9+#\.]){re.escape(phrase)}(?![a-z0-9+#])"


def _tokenize_role_query(role_query: str) -> List[str]:  # Split role query cleanly while preserving slash-skills like UI/UX
    """Split a custom role query into meaningful tokens, preserving canonical slash skills."""
    tokens: List[str] = []
    for chunk in re.split(r"[\s,]+", role_query.strip()):
        tok = chunk.strip()
        if not tok:
            continue
        low = tok.lower()
        if "/" in tok and low not in _PRESERVED_SLASH_TOKENS:
            for sub in tok.split("/"):
                sub_clean = sub.strip()
                if sub_clean and sub_clean.lower() not in _ROLE_STOP_WORDS:
                    tokens.append(sub_clean)
        elif low not in _ROLE_STOP_WORDS:
            tokens.append(tok)
    return tokens


def _is_clean_roadmap_skill(skill: str) -> bool:  # Filter out soft-skill phrases and malformed trailing conjunctions
    """Return True if a skill token is a clean technical/domain competency for roadmaps."""
    cleaned = str(skill or "").strip()
    if not cleaned:
        return False
    low = cleaned.lower()
    if low in _NON_TECH_ROADMAP_NOISE:
        return False
    if re.search(r"\s+(?:and|or|with|to|of|for)$", low):
        return False
    return True


def _aggregate_role_skill_demand(  # Count clean skills case-insensitively across role jobs
    jobs_slice: pd.DataFrame,
    role_query: str = "",
) -> Tuple[Dict[str, int], List[str]]:
    """Aggregate clean technical/domain skill frequencies across a DataFrame of role postings."""
    counts: Counter = Counter()
    keyword_hits: Counter = Counter()
    casing_counts: Dict[str, Counter] = {}
    for _, row in jobs_slice.iterrows():
        row_skills = extract_job_skills_for_row(row)
        title_kw_text = f"{row.get('Title', '')} {row.get('Keywords', '')}".lower()
        seen_in_row = set()
        for sk in row_skills:
            if not _is_clean_roadmap_skill(sk):
                continue
            low = sk.strip().lower()
            if low in seen_in_row:
                continue
            seen_in_row.add(low)
            counts[low] += 1
            casing_counts.setdefault(low, Counter())[sk.strip()] += 1
            if low in title_kw_text:
                keyword_hits[low] += 1

    query_tokens = [
        t.lower() for t in _tokenize_role_query(role_query)
        if len(t) >= 2 and t.lower() not in _GENERIC_ROLE_WORDS
    ]

    def _sort_key(low_skill: str) -> Tuple[int, int, int, int]:
        cnt = counts[low_skill]
        q_hit = sum(1 for tok in query_tokens if tok in low_skill)
        kw_cnt = keyword_hits.get(low_skill, 0)
        tech_rank = _TECH_ORDER_RANK.get(low_skill, len(_TECH_ORDER_RANK))
        return (-cnt, -q_hit, -kw_cnt, tech_rank)

    demand_counts: Dict[str, int] = {}
    ordered_skills: List[str] = []
    for low in sorted(counts.keys(), key=_sort_key):
        display = _CANONICAL_TECH_MAP.get(low) or casing_counts[low].most_common(1)[0][0]
        demand_counts[display] = int(counts[low])
        ordered_skills.append(display)
    return demand_counts, ordered_skills


def _prepare_resume_profile(  # Shared resume parser + optional simulated skill injector
    resume_text: str,
    extra_skills: Optional[Sequence[str]] = None,
) -> Tuple[str, Dict[str, Any], str]:
    """Parse resume profile and optionally append simulated skills deterministically."""
    effective_text = resume_text or ""
    if extra_skills:
        cleaned_extra = [s.strip() for s in extra_skills if s and s.strip()]
        if cleaned_extra:
            effective_text = f"{effective_text}\nADDITIONAL SIMULATED SKILLS: {', '.join(cleaned_extra)}"
    profile = parse_resume_profile(effective_text)
    if extra_skills:
        existing_lower = {s.lower() for s in profile["technical_skills"]}
        for sk in extra_skills:
            sk_clean = sk.strip()
            if sk_clean and sk_clean.lower() not in existing_lower:
                profile["technical_skills"].append(sk_clean)
                existing_lower.add(sk_clean.lower())
    return effective_text, profile, clean_text(effective_text)


def _compute_intern_readiness(  # Define deterministic CV readiness checklist scorer
    profile: Dict[str, Any],  # Parsed candidate resume profile dictionary
    skill_gap: Dict[str, Any],  # Generated cluster skill-gap report
    rec_df: pd.DataFrame,  # Scored recommended jobs DataFrame
    resume_text: str,  # Effective resume text used for keyword checks
    is_experienced: bool = False,  # Adjust wording and length cap for experienced candidates
) -> Dict[str, Any]:  # Return readiness score summary and per-item checklist
    """Compute a deterministic CV readiness checklist and score breakdown."""
    tech_count = len(profile.get("technical_skills", []))  # Count detected technical skills
    soft_count = len(profile.get("soft_skills", []))  # Count detected soft/leadership skills
    word_count = int(profile.get("word_count", 0))  # Read resume word count
    readiness_pct = float(skill_gap.get("readiness_pct", 0.0))  # Read cluster benchmark skill coverage percentage
    top_fit = float(rec_df["fit_score_pct"].max()) if not rec_df.empty else 0.0  # Compute maximum predicted fit score across matches
    avg_fit = float(rec_df["fit_score_pct"].mean()) if not rec_df.empty else 0.0  # Compute mean predicted fit score across matches

    lower_text = resume_text.lower()  # Lowercase text once for case-insensitive keyword checks
    has_projects = any(  # Check for presence of hands-on project or delivery action keywords
        k in lower_text  # Test substring membership
        for k in ["project", "built", "developed", "deployed", "architected", "led", "designed", "github"]  # Accepted project/delivery cues
    )  # End of has_projects check
    has_quantified = any(ch.isdigit() for ch in resume_text) and any(  # Require both digits and metric/impact terms
        u in lower_text  # Test metric cue membership
        for u in ["%", "accuracy", "users", "ms", "hours", "reduced", "improved", "tps", "rps", "million", "k+"]  # Accepted quantifiable impact cues
    )  # End of has_quantified check
    has_education = int(profile.get("education_level", 0)) >= 2  # Pass if bachelor's-level or higher education detected
    max_words = 1600 if is_experienced else 800  # Allow longer CVs for experienced candidates

    checks = [  # Build list of 7 pass/fail CV readiness checklist items
        {"item": "Core technical skills (>= 5 detected)", "passed": tech_count >= 5, "detail": f"{tech_count} found"},  # Check >=5 technical skills
        {"item": "Soft / leadership skills (>= 2 detected)" if is_experienced else "Soft / collaboration skills (>= 2 detected)", "passed": soft_count >= 2, "detail": f"{soft_count} found"},  # Check >=2 soft/leadership skills
        {"item": "Architecture / delivery evidence" if is_experienced else "Project / GitHub hands-on evidence", "passed": has_projects, "detail": "Detected" if has_projects else "Missing delivery/project keywords"},  # Check project/delivery evidence
        {"item": "Quantified impact / metrics in bullets", "passed": has_quantified, "detail": "Detected" if has_quantified else "Add numbers/metrics (%, accuracy, latency)"},  # Check numeric impact statements
        {"item": "Degree / coursework listed", "passed": has_education, "detail": profile.get("education_label", "Not specified")},  # Check education/degree presence
        {"item": "Cluster skill readiness >= 40%", "passed": readiness_pct >= 40.0, "detail": f"{readiness_pct:.1f}%"},  # Check cluster skill overlap threshold
        {"item": f"CV length within optimal range (120-{max_words} words)", "passed": 120 <= word_count <= max_words, "detail": f"{word_count} words"},  # Check CV word count range
    ]  # End of checks list
    passed_count = sum(1 for c in checks if c["passed"])  # Tally number of passed checks
    score = round((passed_count / len(checks)) * 100.0, 1)  # Convert pass ratio into percentage score
    return {  # Return readiness breakdown dictionary
        "checklist_score_pct": score,  # Overall checklist completion percentage
        "passed_checks": passed_count,  # Count of satisfied checks
        "total_checks": len(checks),  # Total number of checklist items
        "top_job_fit_pct": round(top_fit, 1),  # Highest predicted job fit percentage
        "avg_job_fit_pct": round(avg_fit, 1),  # Average predicted job fit percentage
        "checks": checks,  # Individual check entries with details
    }  # End of readiness return dict


@dataclass  # Auto-generate __init__ and repr for engine state holder
class SmartHireRealtimeEngine:  # Container holding loaded corpus and all ML artifacts in memory
    """In-memory classical ML pipeline loaded once for low-latency real-time scoring."""

    jobs_df: pd.DataFrame  # Processed merged job postings corpus
    classifier_model: Any  # Loaded Model A resume category classifier pipeline
    recommender_bundle: Dict[str, Any]  # Loaded TF-IDF vectorizer and sparse job matrix
    clustering_bundle: Dict[str, Any]  # Loaded SVD, K-Means, NMF, and cluster profiles bundle
    fit_artifact: Dict[str, Any]  # Loaded Model B shortlisting/fit predictor artifact
    intern_role_count: int  # Precomputed count of inclusive intern/fresher/entry roles
    strict_intern_count: int  # Precomputed count of strict intern/trainee-titled roles

    @classmethod  # Alternative constructor loading all artifacts from disk
    def load(cls) -> "SmartHireRealtimeEngine":  # Return fully initialized engine instance
        """Load persisted processed corpus and all trained classical ML artifacts."""
        jobs_df = pd.read_csv(resolve_jobs_corpus_path())  # Load processed jobs CSV or gzipped deploy copy into memory
        intern_count = int(build_intern_fresher_mask(jobs_df, strict_title_only=False).sum())  # Count inclusive intern/entry-level roles
        strict_count = int(build_intern_fresher_mask(jobs_df, strict_title_only=True).sum())  # Count strict title-only internship roles
        return cls(  # Instantiate SmartHireRealtimeEngine with loaded artifacts
            jobs_df=jobs_df,  # Attach jobs DataFrame
            classifier_model=load_classifier(),  # Load persisted classifier pipeline
            recommender_bundle=load_recommender_bundle(),  # Load persisted TF-IDF recommender bundle
            clustering_bundle=load_clustering_bundle(),  # Load persisted clustering & NMF bundle
            fit_artifact=load_fit_predictor(),  # Load persisted fit predictor artifact
            intern_role_count=intern_count,  # Store inclusive intern role count
            strict_intern_count=strict_count,  # Store strict intern role count
        )  # End of cls(...) constructor call

    def analyze_resume(  # Main end-to-end real-time inference method
        self,  # Engine instance holding loaded models
        resume_text: str,  # Raw input resume text
        top_n: int = TOP_N_RECOMMENDATIONS,  # Number of top job matches to return
        source_filter: Optional[str] = "All",  # Optional job source filter
        experience_filter: Optional[str] = "All",  # Optional experience bucket filter
        location_query: Optional[str] = None,  # Optional location keyword filter
        title_query: Optional[str] = None,  # Optional job title keyword filter
        intern_fresher_only: Optional[bool] = None,  # Optional override for intern/fresher mode (None = auto)
        strict_intern_only: bool = False,  # Restrict strictly to intern/trainee titles when True
        extra_skills: Optional[Sequence[str]] = None,  # Optional simulated skills for what-if boosting
        on_step: Optional[Callable[[int, str, float], None]] = None,  # Optional progress callback (step, label, ms)
        reject_non_resume: bool = False,  # Raise InvalidResumeError when document fails validation
    ) -> Dict[str, Any]:  # Return comprehensive analysis dictionary with latency metrics
        """Run end-to-end real-time classical ML inference on a resume."""
        t0 = time.perf_counter()  # Start total end-to-end timer

        raw_text = resume_text or ""  # Guard against None input by defaulting to empty string
        resume_validation = validate_resume_document(raw_text)  # Validate resume structure and content cues
        if reject_non_resume and not resume_validation["is_resume"]:  # Enforce strict validation when requested
            raise InvalidResumeError(resume_validation)  # Abort inference with detailed error

        t_parse_start = time.perf_counter()  # Start Stage 1 parsing timer
        effective_text, profile, cleaned_cv = _prepare_resume_profile(raw_text, extra_skills=extra_skills)
        parse_ms = (time.perf_counter() - t_parse_start) * 1000.0  # Compute Stage 1 elapsed milliseconds
        if on_step:  # Notify optional progress callback
            on_step(1, "Resume Flow & Skill Extraction", parse_ms)  # Report Stage 1 completion

        is_experienced = float(profile.get("years_experience", 0.0)) >= 2.0 or bool(_SENIOR_CV_CUE_RE.search(effective_text))  # Detect experienced/senior candidate from years or title cues
        if intern_fresher_only is None:  # Auto-select intern/fresher filter when caller leaves it unspecified
            effective_intern_only = not is_experienced  # Default to intern mode for <2 yr non-senior CVs
        else:  # Honor caller's explicit boolean setting
            effective_intern_only = bool(intern_fresher_only)  # Coerce override flag to bool

        t_clf_start = time.perf_counter()  # Start Stage 2 classifier timer
        predicted_cat, top_cats = predict_resume_category(  # Predict primary domain category and top 5 probabilities
            effective_text, model=self.classifier_model, top_k=5  # Use preloaded Model A pipeline
        )  # End of predict_resume_category call
        classifier_ms = (time.perf_counter() - t_clf_start) * 1000.0  # Compute Stage 2 elapsed milliseconds
        if on_step:  # Notify optional progress callback
            on_step(2, "Domain Classification (Model A)", classifier_ms)  # Report Stage 2 completion

        t_clu_start = time.perf_counter()  # Start Stage 3 clustering timer
        cluster_id, cluster_profile, pca_coords = assign_resume_to_cluster(  # Assign resume to nearest K-Means job cluster
            effective_text, self.recommender_bundle, self.clustering_bundle  # Pass text and preloaded bundles
        )  # End of assign_resume_to_cluster call
        clustering_ms = (time.perf_counter() - t_clu_start) * 1000.0  # Compute Stage 3 elapsed milliseconds
        if on_step:  # Notify optional progress callback
            on_step(3, "Job Family Clustering (SVD + K-Means)", clustering_ms)  # Report Stage 3 completion

        t_rec_start = time.perf_counter()  # Start Stage 4 recommender timer
        rec_df = recommend_jobs(  # Retrieve and rank top-N job recommendations
            resume_text=effective_text,  # Effective resume text
            resume_skills=profile["technical_skills"],  # Extracted/simulated technical skills
            jobs_df=self.jobs_df,  # Full jobs corpus
            bundle=self.recommender_bundle,  # Preloaded TF-IDF bundle
            top_n=top_n,  # Desired result count
            source_filter=source_filter,  # Dataset source filter
            experience_filter=experience_filter,  # Experience bucket filter
            location_query=location_query,  # Location substring filter
            title_query=title_query,  # Title substring filter
            intern_fresher_only=effective_intern_only,  # Resolved intern/fresher mode flag
            strict_intern_only=strict_intern_only,  # Strict title-only intern flag
            resume_years=float(profile.get("years_experience", 0.0)),  # Candidate experience years for re-ranking
        )  # End of recommend_jobs call
        recommender_ms = (time.perf_counter() - t_rec_start) * 1000.0  # Compute Stage 4 elapsed milliseconds
        if on_step:  # Notify optional progress callback
            on_step(4, "Cosine Similarity Job Search", recommender_ms)  # Report Stage 4 completion

        t_fit_start = time.perf_counter()  # Start Stage 5a fit predictor timer
        if not rec_df.empty:  # Only run Model B when recommendations were found
            rec_df = predict_job_fit_scores(  # Augment recommendations with shortlisting probability and verdict
                profile, cleaned_cv, rec_df, fit_artifact=self.fit_artifact  # Pass profile, text, jobs, and Model B
            )  # End of predict_job_fit_scores call
        fit_ms = (time.perf_counter() - t_fit_start) * 1000.0  # Compute Stage 5a elapsed milliseconds

        t_gap_start = time.perf_counter()  # Start Stage 5b skill-gap timer
        skill_gap = generate_skill_gap_report(  # Compare resume skills against cluster and top matched jobs
            resume_skills=profile["technical_skills"],  # Candidate technical skills
            target_cluster_profile=cluster_profile,  # Assigned job family profile
            top_matched_jobs=rec_df if not rec_df.empty else None,  # Top jobs or None when empty
        )  # End of generate_skill_gap_report call

        # Reconcile low-confidence legacy Model A predictions (e.g. modern React/Next.js/ML CVs)
        # using dominant domain_hint from the candidate's actual matched job postings.
        if top_cats and float(top_cats[0][1]) < 0.30 and not rec_df.empty and "domain_hint" in rec_df.columns:
            valid_domains = [
                str(d) for d in rec_df["domain_hint"].head(10).tolist()
                if d and str(d).strip().upper() not in {"OTHER", "NAN", "NONE"}
            ]
            if valid_domains:
                top_dom, top_dom_cnt = Counter(valid_domains).most_common(1)[0]
                if top_dom_cnt >= max(2, len(valid_domains) // 2) and top_dom != predicted_cat:
                    predicted_cat = top_dom
                    reconciled_prob = max(float(top_cats[0][1]), round(top_dom_cnt / max(len(valid_domains), 1), 4))
                    top_cats = [(top_dom, reconciled_prob)] + [(c, p) for c, p in top_cats if c != top_dom][:4]

        intern_readiness = _compute_intern_readiness(  # Compute 7-point CV readiness checklist
            profile, skill_gap, rec_df, effective_text, is_experienced=is_experienced  # Pass context and experience flag
        )  # End of _compute_intern_readiness call
        salary_benchmark = compute_role_salary_benchmark(  # Real-time dataset salary range for target role + experience
            self.jobs_df,
            role_query=skill_gap.get("target_role_label") or skill_gap.get("cluster_label", ""),
            exp_years=float(profile.get("years_experience", 0.0)),
        )
        skill_gap_ms = (time.perf_counter() - t_gap_start) * 1000.0  # Compute Stage 5b elapsed milliseconds
        if on_step:  # Notify optional progress callback
            on_step(5, "XGBoost Fit & Skill-Gap Report", fit_ms + skill_gap_ms)  # Report combined Stage 5 completion

        total_ms = (time.perf_counter() - t0) * 1000.0  # Compute total end-to-end latency in milliseconds

        return {  # Return full structured inference result payload
            "profile": profile,  # Structured resume profile dict
            "resume_validation": resume_validation,  # Document validation report
            "cleaned_cv": cleaned_cv,  # Normalized cleaned resume text
            "effective_intern_fresher_only": effective_intern_only,  # Effective intern/fresher filter state used
            "predicted_category": predicted_cat,  # Top predicted domain category label
            "top_categories": [  # Formatted top-K domain probabilities
                {"category": cat, "probability": round(prob, 4), "confidence_pct": round(prob * 100.0, 1)}  # Rounded prob and pct per class
                for cat, prob in top_cats  # Iterate over (category, probability) tuples
            ],  # End of top_categories list comprehension
            "cluster": {  # Assigned job family cluster summary
                "cluster_id": int(cluster_id),  # Numeric cluster ID
                "cluster_label": cluster_profile.get("label", ""),  # Human-readable cluster label
                "pca_x": round(float(pca_coords[0]), 4),  # 2D visualization X coordinate
                "pca_y": round(float(pca_coords[1]), 4),  # 2D visualization Y coordinate
            },  # End of cluster dict
            "recommendations_df": rec_df,  # Ranked recommendations as pandas DataFrame
            "recommendations": rec_df.to_dict(orient="records") if not rec_df.empty else [],  # JSON-friendly list of recommendation dicts
            "skill_gap": skill_gap,  # Skill-gap report dict
            "salary_benchmark": salary_benchmark,  # Real-time INR/USD salary benchmark from corpus postings
            "intern_readiness": intern_readiness,  # Readiness checklist breakdown dict
            "latency_ms": {  # Per-stage timing breakdown in milliseconds
                "parse_ms": round(parse_ms, 2),  # Stage 1 parse time
                "classifier_ms": round(classifier_ms, 2),  # Stage 2 classification time
                "clustering_ms": round(clustering_ms, 2),  # Stage 3 clustering time
                "recommender_ms": round(recommender_ms, 2),  # Stage 4 recommendation time
                "fit_predictor_ms": round(fit_ms, 2),  # Stage 5a fit scoring time
                "skill_gap_ms": round(skill_gap_ms, 2),  # Stage 5b skill-gap & readiness time
                "total_ms": round(total_ms, 2),  # Total end-to-end latency
            },  # End of latency_ms dict
        }  # End of returned analysis dict

    def analyze_uploaded_bytes(  # Convenience wrapper for raw uploaded file bytes
        self,  # Engine instance
        filename: str,  # Uploaded filename (used to detect PDF/DOCX/TXT format)
        raw_bytes: bytes,  # Raw binary file contents
        reject_non_resume: bool = True,  # Reject non-resume uploads by default
        **kwargs: Any,  # Additional filter/option arguments forwarded to analyze_resume
    ) -> Dict[str, Any]:  # Return analysis dict augmented with extracted_text
        """Extract text from uploaded PDF/DOCX/TXT bytes, validate resume flow, and run analysis."""
        text = extract_text_from_bytes(filename, raw_bytes)  # Parse raw file bytes into plain text
        validation = validate_resume_document(text, filename=filename)  # Validate extracted text and filename cues
        if not text.strip() or (reject_non_resume and not validation["is_resume"]):  # Reject empty or invalid documents
            raise InvalidResumeError(validation)  # Raise structured validation exception
        result = self.analyze_resume(text, reject_non_resume=False, **kwargs)  # Run full pipeline (already validated above)
        result["extracted_text"] = text  # Attach raw extracted text for UI display/reuse
        return result  # Return complete analysis payload

    @staticmethod
    def _compute_boost_deltas(  # Shared helper computing before/after readiness, fit, and match deltas
        base_readiness: float,
        sim_readiness: float,
        base_df: pd.DataFrame,
        sim_df: pd.DataFrame,
    ) -> Dict[str, float]:
        """Compute rounded before/after metrics and deltas across readiness, fit, and match."""
        def _avg_col(df: pd.DataFrame, col: str) -> float:
            return round(float(df[col].mean()), 2) if not df.empty and col in df.columns else 0.0

        def _max_col(df: pd.DataFrame, col: str) -> float:
            return round(float(df[col].max()), 2) if not df.empty and col in df.columns else 0.0

        base_avg_fit = _avg_col(base_df, "fit_score_pct")
        sim_avg_fit = _avg_col(sim_df, "fit_score_pct")
        base_top_fit = _max_col(base_df, "fit_score_pct")
        sim_top_fit = _max_col(sim_df, "fit_score_pct")
        base_avg_match = _avg_col(base_df, "match_score_pct")
        sim_avg_match = _avg_col(sim_df, "match_score_pct")
        return {
            "readiness_pct_before": round(float(base_readiness), 1),
            "readiness_pct_after": round(float(sim_readiness), 1),
            "readiness_delta": round(float(sim_readiness) - float(base_readiness), 1),
            "avg_fit_pct_before": base_avg_fit,
            "avg_fit_pct_after": sim_avg_fit,
            "avg_fit_delta": round(sim_avg_fit - base_avg_fit, 2),
            "top_fit_pct_before": base_top_fit,
            "top_fit_pct_after": sim_top_fit,
            "top_fit_delta": round(sim_top_fit - base_top_fit, 2),
            "avg_match_pct_before": base_avg_match,
            "avg_match_pct_after": sim_avg_match,
            "avg_match_delta": round(sim_avg_match - base_avg_match, 2),
        }

    def _score_job_subset(  # Score a specific set of jobs_df row indices against a candidate profile
        self,
        profile: Dict[str, Any],
        cleaned_cv: str,
        job_indices: Sequence[int],
        top_n: Optional[int] = None,
        deduplicate: bool = True,
    ) -> pd.DataFrame:
        """Compute similarity, skill overlap, blended match, and Model B fit for job_indices."""
        idx_list = [int(i) for i in job_indices if 0 <= int(i) < len(self.jobs_df)]
        if not idx_list or not cleaned_cv:
            return pd.DataFrame()
        vectorizer = self.recommender_bundle["vectorizer"]
        job_matrix = self.recommender_bundle["job_matrix"]
        resume_vec = vectorizer.transform([cleaned_cv])
        sub_sims = cosine_similarity(resume_vec, job_matrix[idx_list]).ravel()
        sims = np.zeros(len(self.jobs_df), dtype=np.float32)
        sims[idx_list] = sub_sims
        rec_df = score_job_indices(
            jobs_df=self.jobs_df,
            job_indices=idx_list,
            sims=sims,
            resume_skills=profile.get("technical_skills", []),
            resume_years=float(profile.get("years_experience", 0.0)),
            top_n=top_n,
            deduplicate=deduplicate,
        )
        if not rec_df.empty:
            rec_df = predict_job_fit_scores(
                profile, cleaned_cv, rec_df, fit_artifact=self.fit_artifact
            )
        return rec_df

    def _match_custom_role_indices(self, role_query: str) -> Tuple[np.ndarray, np.ndarray]:  # Match target-role postings cleanly without resume bias
        """Return (ordered_job_indices, role_tfidf_sims) matching a custom target role query."""
        q = (role_query or "").strip()
        if not q:
            return np.array([], dtype=int), np.zeros(len(self.jobs_df), dtype=np.float32)

        titles = self.jobs_df["Title"].astype(str)
        skills_col = self.jobs_df["extracted_skills"].astype(str)

        m1 = titles.str.contains(_boundary_pattern(q), case=False, na=False, regex=True).to_numpy(dtype=bool, copy=True)
        tokens = _tokenize_role_query(q)
        m2 = np.zeros(len(self.jobs_df), dtype=bool)
        if len(tokens) >= 2:
            joined_flex = r"[\s\-]*".join(re.escape(tok) for tok in tokens)
            flex_pat = rf"(?<![a-z0-9+#\.]){joined_flex}(?![a-z0-9+#])"
            m2 = titles.str.contains(flex_pat, case=False, na=False, regex=True).to_numpy(dtype=bool, copy=True)
            m_all_tok = np.ones(len(self.jobs_df), dtype=bool)
            for tok in tokens:
                m_all_tok = m_all_tok & titles.str.contains(_boundary_pattern(tok), case=False, na=False, regex=True).to_numpy(dtype=bool)
            m2 = m2 | m_all_tok

        m_collapsed = np.zeros(len(self.jobs_df), dtype=bool)
        q_nospace = re.sub(r"[\s\-]+", "", q).lower()
        if len(tokens) == 1 and len(q_nospace) >= 8:  # Match compound terms like 'Fullstack' -> 'Full Stack' safely at word boundaries
            def _has_compound_pair(title_text: str) -> bool:
                words = re.findall(r"[a-z0-9]+", str(title_text).lower())
                return any(
                    words[i] + words[i + 1] == q_nospace
                    for i in range(len(words) - 1)
                )

            m_collapsed = titles.map(_has_compound_pair).to_numpy(dtype=bool, copy=True)
        elif len(tokens) >= 2 and any(len(t) >= 8 for t in tokens):
            # Support queries like 'Fullstack Developer' matching 'Full Stack Developer'
            long_toks = [re.sub(r"[\s\-]+", "", t).lower() for t in tokens if len(t) >= 8]
            other_toks = [t for t in tokens if len(t) < 8]

            def _matches_split_compound(title_text: str) -> bool:
                words = re.findall(r"[a-z0-9]+", str(title_text).lower())
                pairs = {words[i] + words[i + 1] for i in range(len(words) - 1)}
                return all(lt in pairs or lt in words for lt in long_toks)

            m_split = titles.map(_matches_split_compound).to_numpy(dtype=bool, copy=True)
            for ot in other_toks:
                m_split = m_split & titles.str.contains(_boundary_pattern(ot), case=False, na=False, regex=True).to_numpy(dtype=bool)
            m_collapsed = m_split

        title_mask = m1 | m2 | m_collapsed
        specific_tokens = [t for t in tokens if t.lower() not in _GENERIC_ROLE_WORDS]

        vectorizer = self.recommender_bundle["vectorizer"]
        job_matrix = self.recommender_bundle["job_matrix"]
        q_clean = clean_text(q)
        q_sims = (
            cosine_similarity(vectorizer.transform([q_clean]), job_matrix).ravel()
            if q_clean
            else np.zeros(len(self.jobs_df), dtype=np.float32)
        )

        if int(m1.sum()) >= 5:
            combined_mask = m1
            skill_mask = np.zeros(len(self.jobs_df), dtype=bool)
        elif int(title_mask.sum()) >= 5:
            combined_mask = title_mask
            skill_mask = np.zeros(len(self.jobs_df), dtype=bool)
        else:
            skill_mask = np.zeros(len(self.jobs_df), dtype=bool)
            if specific_tokens:
                comb_text = titles + " | " + skills_col
                spec_phrase = " ".join(specific_tokens)
                m_sp = comb_text.str.contains(_boundary_pattern(spec_phrase), case=False, na=False, regex=True).to_numpy()
                if int(m_sp.sum()) >= 3:
                    skill_mask = m_sp
                else:
                    m_all = np.ones(len(self.jobs_df), dtype=bool)
                    for tok in specific_tokens:
                        m_all = m_all & comb_text.str.contains(_boundary_pattern(tok), case=False, na=False, regex=True).to_numpy(dtype=bool)
                    skill_mask = m_all
            combined_mask = np.array(title_mask | skill_mask, dtype=bool, copy=True)

            if int(combined_mask.sum()) < 5 and q_clean:
                vocab = vectorizer.vocabulary_
                all_spec_in_vocab = all(t.lower() in vocab for t in specific_tokens) if specific_tokens else True
                if all_spec_in_vocab:
                    sem_idx = np.where(q_sims >= 0.22)[0]
                    if len(sem_idx) > 0:
                        combined_mask[sem_idx] = True

        idx = np.where(combined_mask)[0]
        if len(idx) == 0:
            return idx, q_sims

        # Rank purely by role relevance (exact title > multi-token title > skill match > role TF-IDF sim)
        tier_boost = np.where(m1[idx], 3.0, np.where(title_mask[idx], 2.0, np.where(skill_mask[idx], 1.0, 0.0)))
        order = np.argsort(tier_boost + q_sims[idx])[::-1]
        return idx[order], q_sims

    def get_cluster_sample_jobs(
        self,
        cluster_id: int,
        resume_text: Optional[str] = None,
        max_jobs: int = 25,
    ) -> pd.DataFrame:
        """Return diverse representative postings belonging to a target K-Means job cluster."""
        if "cluster_id" not in self.jobs_df.columns:
            return pd.DataFrame()
        cluster_idx = np.where(self.jobs_df["cluster_id"].to_numpy() == int(cluster_id))[0]
        if len(cluster_idx) == 0:
            return pd.DataFrame()
        text_for_score = (resume_text or "").strip() or self.clustering_bundle.get("cluster_profiles", {}).get(int(cluster_id), {}).get("label", "role")
        _, profile, cleaned_cv = _prepare_resume_profile(text_for_score)
        pool_limit = min(len(cluster_idx), max(max_jobs * 4, 80))
        vectorizer = self.recommender_bundle["vectorizer"]
        job_matrix = self.recommender_bundle["job_matrix"]
        resume_vec = vectorizer.transform([cleaned_cv]) if cleaned_cv else None
        if resume_vec is not None:
            sub_sims = cosine_similarity(resume_vec, job_matrix[cluster_idx]).ravel()
            top_local = np.argsort(sub_sims)[::-1][:pool_limit]
            pool_idx = cluster_idx[top_local]
        else:
            pool_idx = cluster_idx[:pool_limit]
        return self._score_job_subset(profile, cleaned_cv, pool_idx, top_n=max_jobs, deduplicate=True)

    def analyze_custom_role(
        self,
        resume_text: str,
        role_query: str,
        max_skill_jobs: int = 400,
        fit_sample_n: int = 25,
    ) -> Dict[str, Any]:
        """Build an unbiased skill-gap and roadmap benchmark for an arbitrary target role query."""
        raw_text = resume_text or ""
        _, profile, cleaned_cv = _prepare_resume_profile(raw_text)
        query = (role_query or "").strip()
        matched_idx, _ = self._match_custom_role_indices(query)

        if len(matched_idx) == 0:
            return {
                "role_query": query,
                "matched_jobs_count": 0,
                "demand_total_jobs": 0,
                "target_cluster": {"cluster_id": -1, "label": "No Matching Role Family"},
                "benchmark_skills": [],
                "skill_demand_counts": {},
                "skill_gap": {
                    "cluster_id": -1,
                    "cluster_label": "No Matching Role Family",
                    "benchmark_skills": [],
                    "matched_skills": [],
                    "missing_skills": [],
                    "readiness_pct": 0.0,
                    "recommendations": [],
                },
                "recommendations_df": pd.DataFrame(),
                "recommendations": [],
                "profile": profile,
            }

        skill_slice = self.jobs_df.iloc[matched_idx[:max_skill_jobs]]
        demand_counts, ordered_role_skills = _aggregate_role_skill_demand(skill_slice, role_query=query)

        # Infer target role family from the matched postings (never from the user's current resume)
        cluster_profiles = self.clustering_bundle.get("cluster_profiles", {})
        target_cluster: Dict[str, Any] = {}
        if "cluster_id" in skill_slice.columns and not skill_slice["cluster_id"].dropna().empty:
            top_cid = int(skill_slice["cluster_id"].value_counts().index[0])
            target_cluster = dict(cluster_profiles.get(top_cid, {}))
        if not target_cluster:
            role_ctx = f"{query} {' '.join(skill_slice['Title'].astype(str).head(5).tolist())}"
            _, assigned_profile, _ = assign_resume_to_cluster(role_ctx, self.recommender_bundle, self.clustering_bundle)
            target_cluster = dict(assigned_profile)

        benchmark_skills = ordered_role_skills[:15]
        if len(benchmark_skills) < 8:
            seen_bench = {s.lower() for s in benchmark_skills}
            for raw_sk in target_cluster.get("top_skills", []):
                for sk in normalize_skill_list([raw_sk]):
                    if _is_clean_roadmap_skill(sk) and sk.lower() not in seen_bench:
                        benchmark_skills.append(sk)
                        seen_bench.add(sk.lower())
                    if len(benchmark_skills) >= 12:
                        break
                if len(benchmark_skills) >= 12:
                    break

        matched, missing_bench, coverage, _ = compute_skill_overlap(profile["technical_skills"], benchmark_skills)
        ordered_missing = sorted(
            missing_bench,
            key=lambda s: (-demand_counts.get(s, 0), benchmark_skills.index(s) if s in benchmark_skills else 999),
        )

        # Score diverse representative target-role postings for fit/match projections
        fit_pool = matched_idx[: max(fit_sample_n * 4, 80)]
        rec_df = self._score_job_subset(
            profile=profile,
            cleaned_cv=cleaned_cv,
            job_indices=fit_pool,
            top_n=fit_sample_n,
            deduplicate=True,
        )

        skill_gap = {
            "cluster_id": target_cluster.get("cluster_id", -1),
            "cluster_label": target_cluster.get("label", ""),
            "benchmark_skills": benchmark_skills,
            "matched_skills": matched,
            "missing_skills": ordered_missing,
            "readiness_pct": round(coverage * 100.0, 1),
            "recommendations": [],
        }
        salary_benchmark = compute_role_salary_benchmark(
            self.jobs_df,
            role_query=query,
            exp_years=float(profile.get("years_experience", 0.0)),
        )
        return {
            "role_query": query,
            "matched_jobs_count": int(len(matched_idx)),
            "demand_total_jobs": int(len(skill_slice)),
            "target_cluster": target_cluster,
            "benchmark_skills": benchmark_skills,
            "skill_demand_counts": demand_counts,
            "skill_gap": skill_gap,
            "salary_benchmark": salary_benchmark,
            "recommendations_df": rec_df,
            "recommendations": rec_df.to_dict(orient="records") if not rec_df.empty else [],
            "profile": profile,
        }

    def simulate_target_skill_boost(
        self,
        resume_text: str,
        added_skills: Sequence[str],
        benchmark_skills: Sequence[str],
        target_jobs_df: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """Simulate readiness, fit, and match lift anchored to fixed target benchmark & jobs."""
        raw_text = resume_text or ""
        _, base_profile, base_clean = _prepare_resume_profile(raw_text)
        _, sim_profile, sim_clean = _prepare_resume_profile(raw_text, extra_skills=added_skills)

        bench = [s for s in benchmark_skills if str(s).strip()]
        _, _, base_cov, _ = compute_skill_overlap(base_profile["technical_skills"], bench)
        _, _, sim_cov, _ = compute_skill_overlap(sim_profile["technical_skills"], bench)
        base_readiness = round(base_cov * 100.0, 1)
        sim_readiness = round(sim_cov * 100.0, 1)

        if target_jobs_df is not None and not target_jobs_df.empty and "job_index" in target_jobs_df.columns:
            target_indices = [int(i) for i in target_jobs_df["job_index"].tolist()]
            base_df = self._score_job_subset(base_profile, base_clean, target_indices, deduplicate=False)
            sim_df = self._score_job_subset(sim_profile, sim_clean, target_indices, deduplicate=False)
        else:
            base_df = pd.DataFrame()
            sim_df = pd.DataFrame()

        return {
            "added_skills": [s.strip() for s in added_skills if s and s.strip()],
            "deltas": self._compute_boost_deltas(base_readiness, sim_readiness, base_df, sim_df),
        }

    def simulate_skill_boost(  # Define what-if simulator quantifying score gains from added skills
        self,  # Engine instance
        resume_text: str,  # Baseline resume text
        added_skills: Sequence[str],  # Skills to simulate adding to the resume
        top_n: int = TOP_N_RECOMMENDATIONS,  # Number of top recommendations evaluated
        source_filter: Optional[str] = "All",  # Optional job source filter
        experience_filter: Optional[str] = "All",  # Optional experience bucket filter
        location_query: Optional[str] = None,  # Optional location keyword filter
        title_query: Optional[str] = None,  # Optional title keyword filter
        intern_fresher_only: Optional[bool] = None,  # Optional intern/fresher mode override
        strict_intern_only: bool = False,  # Strict title-only intern flag
    ) -> Dict[str, Any]:  # Return baseline, simulated results, and metric deltas
        """Measure real-time score lift when adding target missing skills to a resume."""
        filter_kwargs = {  # Share identical filtering options across baseline and simulated runs
            "top_n": top_n,  # Top-N cutoff
            "source_filter": source_filter,  # Source filter
            "experience_filter": experience_filter,  # Experience filter
            "location_query": location_query,  # Location filter
            "title_query": title_query,  # Title filter
            "intern_fresher_only": intern_fresher_only,  # Intern/fresher toggle
            "strict_intern_only": strict_intern_only,  # Strict intern toggle
        }  # End of filter_kwargs dict
        baseline = self.analyze_resume(resume_text, **filter_kwargs)  # Run baseline inference without extra skills
        simulated = self.analyze_resume(resume_text, extra_skills=added_skills, **filter_kwargs)  # Re-run inference with simulated skills added

        base_df = baseline["recommendations_df"]  # Extract baseline recommendations DataFrame
        sim_df = simulated["recommendations_df"]  # Extract simulated recommendations DataFrame

        base_readiness = float(baseline["skill_gap"]["readiness_pct"])  # Baseline skill-gap readiness percentage
        sim_readiness = float(simulated["skill_gap"]["readiness_pct"])  # Simulated skill-gap readiness percentage

        return {  # Return before/after comparison payload
            "added_skills": [s.strip() for s in added_skills if s and s.strip()],  # Cleaned list of simulated skills applied
            "baseline": baseline,  # Full baseline analysis dict
            "simulated": simulated,  # Full simulated analysis dict
            "deltas": self._compute_boost_deltas(base_readiness, sim_readiness, base_df, sim_df),  # Metric deltas
        }  # End of simulate_skill_boost return dict

    def ask_mentor(  # Convenience wrapper invoking rule-based mentor using analysis output
        self,  # Engine instance
        question: str,  # User's career or skill-gap question
        analysis_result: Dict[str, Any],  # Prior output dictionary from analyze_resume
    ) -> str:  # Return deterministic markdown mentor reply
        """Answer a candidate's career/skill question deterministically from ML outputs."""
        return rule_based_career_mentor(  # Delegate to non-LLM rule-based mentor function
            question=question,  # Forward user question
            predicted_category=analysis_result["predicted_category"],  # Forward predicted domain category
            skill_gap=analysis_result["skill_gap"],  # Forward skill-gap report
            top_jobs_df=analysis_result.get("recommendations_df"),  # Forward top recommended jobs DataFrame
            jobs_df=self.jobs_df,  # Forward full corpus for role-specific queries
            resume_skills=analysis_result.get("profile", {}).get("technical_skills"),  # Forward full resume technical skills
        )  # End of rule_based_career_mentor call

    def get_job_facets(self) -> Dict[str, Any]:
        """Return available filter facets (categories, clusters, experience options) for job discovery."""
        categories = sorted(
            {
                str(c).strip()
                for c in self.jobs_df.get("domain_hint", pd.Series(dtype=str)).dropna().tolist()
                if str(c).strip() and str(c).strip() != "OTHER"
            }
        )
        cluster_profiles = self.clustering_bundle.get("cluster_profiles", {})
        clusters = [
            {
                "cluster_id": int(cid),
                "label": clean_family_label(prof.get("label", "")),
                "raw_label": prof.get("label", ""),
                "size": int(prof.get("size", 0)),
            }
            for cid, prof in sorted(cluster_profiles.items(), key=lambda kv: int(kv[0]))
        ]
        return {
            "total_jobs": int(len(self.jobs_df)),
            "categories": categories,
            "clusters": clusters,
            "experience_options": ["All", "Fresher", "0 - 1", "1 - 3", "2 - 5", "Senior (5+ yrs)"],
        }

    def browse_jobs(
        self,
        q: Optional[str] = None,
        title: Optional[str] = None,
        location: Optional[str] = None,
        experience: Optional[str] = None,
        category: Optional[str] = None,
        cluster_id: Optional[int] = None,
        intern_fresher_only: Optional[bool] = None,
        resume_text: Optional[str] = None,
        limit: int = 36,
        offset: int = 0,
    ) -> Dict[str, Any]:
        """Filter the full jobs corpus and optionally rank matches by resume TF-IDF cosine + Model B fit."""
        df = self.jobs_df
        mask = np.ones(len(df), dtype=bool)

        if q and q.strip():
            needle = q.strip()
            q_mask = (
                df["Title"].astype(str).str.contains(needle, case=False, na=False, regex=False)
                | df["Company"].astype(str).str.contains(needle, case=False, na=False, regex=False)
                | df["extracted_skills"].astype(str).str.contains(needle, case=False, na=False, regex=False)
                | df["Responsibilities"].astype(str).str.contains(needle, case=False, na=False, regex=False)
            ).to_numpy(dtype=bool)
            mask &= q_mask
        if title and title.strip():
            mask &= df["Title"].astype(str).str.contains(title.strip(), case=False, na=False, regex=False).to_numpy(dtype=bool)
        if location and location.strip():
            mask &= df["Location"].astype(str).str.contains(location.strip(), case=False, na=False, regex=False).to_numpy(dtype=bool)
        if experience and experience.strip() and experience.strip() != "All":
            mask &= _apply_experience_filter(df, experience.strip())
        if category and category.strip() and category.strip() != "All":
            cat_val = category.strip()
            mask &= df["domain_hint"].astype(str).str.casefold().eq(cat_val.casefold()).to_numpy(dtype=bool)
        if cluster_id is not None and cluster_id >= 0 and "cluster_id" in df.columns:
            mask &= (df["cluster_id"].to_numpy() == int(cluster_id))
        if intern_fresher_only is True:
            mask &= build_intern_fresher_mask(df, strict_title_only=False)

        matched_indices = np.where(mask)[0]
        total_matched = int(len(matched_indices))
        safe_limit = max(1, min(int(limit), 100))
        safe_offset = max(0, int(offset))

        resume_clean = (resume_text or "").strip()
        if resume_clean and total_matched > 0:
            _, profile, cleaned_cv = _prepare_resume_profile(resume_clean)
            if cleaned_cv:
                vectorizer = self.recommender_bundle["vectorizer"]
                job_matrix = self.recommender_bundle["job_matrix"]
                resume_vec = vectorizer.transform([cleaned_cv])
                sub_sims = cosine_similarity(resume_vec, job_matrix[matched_indices]).ravel()

                # Rank top pool cleanly and slice paginated window
                pool_cap = min(total_matched, max(safe_offset + safe_limit * 2, 160))
                top_local = np.argsort(sub_sims)[::-1][:pool_cap]
                pool_indices = matched_indices[top_local]

                sims = np.zeros(len(df), dtype=np.float32)
                sims[pool_indices] = sub_sims[top_local]
                scored_df = score_job_indices(
                    jobs_df=df,
                    job_indices=pool_indices,
                    sims=sims,
                    resume_skills=profile["technical_skills"],
                    resume_years=float(profile.get("years_experience", 0.0)),
                    top_n=None,
                    deduplicate=True,
                )
                if not scored_df.empty:
                    scored_df = predict_job_fit_scores(profile, cleaned_cv, scored_df, fit_artifact=self.fit_artifact)
                page_df = scored_df.iloc[safe_offset : safe_offset + safe_limit]
                jobs_list = page_df.to_dict(orient="records") if not page_df.empty else []
                return {
                    "ranked": True,
                    "total_jobs": int(len(df)),
                    "total_matched": total_matched,
                    "offset": safe_offset,
                    "limit": safe_limit,
                    "jobs": jobs_list,
                }

        page_indices = matched_indices[safe_offset : safe_offset + safe_limit]
        jobs_list: List[Dict[str, Any]] = []
        for pos in page_indices:
            row = df.iloc[int(pos)]
            job_skills = extract_job_skills_for_row(row)
            jobs_list.append({
                "job_index": int(pos),
                "JobID": str(row.get("JobID", "")),
                "Title": str(row.get("Title", "")),
                "Company": str(row.get("Company", "")),
                "Location": str(row.get("Location", "")),
                "ExperienceLevel": str(row.get("ExperienceLevel", "")),
                "Source": str(row.get("Source", "")),
                "domain_hint": str(row.get("domain_hint", "OTHER")),
                "cluster_id": int(row.get("cluster_id", -1)) if "cluster_id" in row else -1,
                "cluster_label": str(row.get("cluster_label", "")),
                "cosine_similarity": None,
                "skill_coverage_pct": None,
                "match_score_pct": None,
                "fit_score_pct": None,
                "fit_verdict": None,
                "matched_skills": [],
                "missing_skills": [],
                "job_skills": job_skills,
                "Responsibilities": str(row.get("Responsibilities", ""))[:500],
            })
        return {
            "ranked": False,
            "total_jobs": int(len(df)),
            "total_matched": total_matched,
            "offset": safe_offset,
            "limit": safe_limit,
            "jobs": jobs_list,
        }

    def analyze_skill_gap_interactive(
        self,
        skills: Sequence[str],
        mode: str = "category",
        target: str = "Data Science",
        job_index: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Compute priority-weighted skill coverage, frequency bars, and learning priorities."""
        user_skills = normalize_skill_list(skills)
        user_lower = {s.lower() for s in user_skills}

        # Curated popular category / role targets paired with cluster profiles
        cluster_profiles = self.clustering_bundle.get("cluster_profiles", {})
        popular_roles = [
            "Data Science", "Python Developer", "Java Developer", "Business Analyst",
            "Frontend Developer", "DevOps Engineer", "Testing", "HR", "Sales",
            "Full Stack Developer", "UI/UX Designer", "Network Security Engineer",
            "Operations Manager", "Accountant", "Digital Marketing", "Prompt Engineer",
        ]

        if mode == "job" and job_index is not None and 0 <= int(job_index) < len(self.jobs_df):
            row = self.jobs_df.iloc[int(job_index)]
            job_skills = extract_job_skills_for_row(row)
            benchmark = job_skills[:16]
            demand_counts = {sk: 1 for sk in benchmark}
            total_postings = 1
            target_label = f"{row.get('Title', 'Role')} — {row.get('Company', '')}"
            source_note = f"Compared against specific posting ({row.get('Location', 'Remote')})"
        else:
            target_query = (target or "Data Science").strip()
            matched_idx, _ = self._match_custom_role_indices(target_query)
            if len(matched_idx) == 0 and "domain_hint" in self.jobs_df.columns:
                dom_mask = self.jobs_df["domain_hint"].astype(str).str.casefold().eq(target_query.casefold()).to_numpy()
                matched_idx = np.where(dom_mask)[0]
            if len(matched_idx) == 0 and cluster_profiles:
                # Fallback to cluster label substring match
                for cid, prof in cluster_profiles.items():
                    if target_query.lower() in clean_family_label(prof.get("label", "")).lower():
                        matched_idx = np.where(self.jobs_df["cluster_id"].to_numpy() == int(cid))[0]
                        break

            sample_slice = self.jobs_df.iloc[matched_idx[:150]] if len(matched_idx) > 0 else self.jobs_df.iloc[:120]
            total_postings = max(int(len(sample_slice)), 1)
            demand_counts, ordered_skills = _aggregate_role_skill_demand(sample_slice, role_query=target_query)
            benchmark = ordered_skills[:14]
            target_label = target_query
            source_note = f'Aggregated from {total_postings} real job postings ("{target_query}")'

        matched_items: List[Dict[str, Any]] = []
        missing_items: List[Dict[str, Any]] = []
        comparison_bars: List[Dict[str, Any]] = []
        weighted_total = 0
        weighted_matched = 0

        for sk in benchmark:
            cnt = int(demand_counts.get(sk, 0))
            pct = round((cnt / total_postings) * 100.0, 1)
            if total_postings == 1 or pct >= 35.0:
                priority = "High"
                weight = 3
            elif pct >= 18.0:
                priority = "Medium"
                weight = 2
            else:
                priority = "Low"
                weight = 1

            is_matched = sk.lower() in user_lower
            weighted_total += weight
            if is_matched:
                weighted_matched += weight

            track, milestone = lookup_learning_guide(sk)
            entry = {
                "skill": sk,
                "count": cnt,
                "total": total_postings,
                "pct": pct,
                "priority": priority,
                "have": is_matched,
                "track": track,
                "milestone": milestone,
            }
            comparison_bars.append(entry)
            if is_matched:
                matched_items.append(entry)
            else:
                missing_items.append(entry)

        coverage_pct = round((weighted_matched / weighted_total) * 100.0, 1) if weighted_total > 0 else 0.0
        learning_priorities = [
            {"rank": idx + 1, **item}
            for idx, item in enumerate(missing_items)
        ]

        # Build quick-add suggestions (prioritize top missing benchmark skills + helpful neighbors)
        quick_add = [item["skill"] for item in missing_items[:10]]

        return {
            "mode": mode,
            "target_label": target_label,
            "source_note": source_note,
            "total_postings": total_postings,
            "coverage_pct": coverage_pct,
            "required_count": len(benchmark),
            "matched_count": len(matched_items),
            "missing_count": len(missing_items),
            "user_skills": user_skills,
            "matched_skills": matched_items,
            "missing_skills": missing_items,
            "quick_add_skills": quick_add,
            "comparison_bars": comparison_bars,
            "learning_priorities": learning_priorities,
            "available_targets": popular_roles,
        }

    def get_cluster_map_summary(self, sample_per_cluster: int = 65) -> Dict[str, Any]:
        """Return live K-Means cluster cards, 2D TruncatedSVD projection points, and silhouette metrics."""
        metrics = {}
        if METRICS_SUMMARY_PATH.exists():
            try:
                metrics = json.loads(METRICS_SUMMARY_PATH.read_text(encoding="utf-8"))
            except Exception:
                metrics = {}

        cluster_profiles = self.clustering_bundle.get("cluster_profiles", {})
        chosen_k = int(self.clustering_bundle.get("chosen_k", len(cluster_profiles) or 16))
        final_sil = float(self.clustering_bundle.get("final_silhouette", 0.0))
        k_eval = self.clustering_bundle.get("k_eval", [])

        clusters_list: List[Dict[str, Any]] = []
        for cid, prof in sorted(cluster_profiles.items(), key=lambda kv: int(kv[0])):
            raw_label = str(prof.get("label", f"Cluster {cid}"))
            clean_lbl = clean_family_label(raw_label)
            top_titles = [str(t) for t in prof.get("top_titles", []) if str(t).strip()]
            top_domains = [str(d) for d in prof.get("top_domains", []) if str(d).strip()]
            top_skills = normalize_skill_list(prof.get("top_skills", []))[:8]
            keywords = []
            for t in top_titles[:3]:
                for tok in re.findall(r"[A-Za-z0-9\+\#\.]{2,}", t.lower()):
                    if tok not in keywords and tok not in {"and", "for", "with", "the"}:
                        keywords.append(tok)
                    if len(keywords) >= 6:
                        break
                if len(keywords) >= 6:
                    break
            clusters_list.append({
                "cluster_id": int(cid),
                "label": clean_lbl,
                "raw_label": raw_label,
                "subtitle": ", ".join(top_titles[:2]) if top_titles else ", ".join(top_domains[:2]),
                "size": int(prof.get("size", 0)),
                "keywords": keywords,
                "top_skills": top_skills,
            })

        # Deterministic stratified 2D TruncatedSVD sample for client-side interactive scatter visualization
        scatter_points: List[Dict[str, Any]] = []
        if {"cluster_id", "pca_x", "pca_y"}.issubset(self.jobs_df.columns):
            rng = np.random.RandomState(42)
            for cid in sorted(cluster_profiles.keys()):
                sub = self.jobs_df[self.jobs_df["cluster_id"] == int(cid)]
                if sub.empty:
                    continue
                take = min(sample_per_cluster, len(sub))
                chosen_idx = rng.choice(sub.index.to_numpy(), size=take, replace=False)
                for row_idx in chosen_idx:
                    r = self.jobs_df.loc[row_idx]
                    scatter_points.append({
                        "x": round(float(r["pca_x"]), 4),
                        "y": round(float(r["pca_y"]), 4),
                        "cluster_id": int(cid),
                        "title": str(r.get("Title", ""))[:48],
                    })

        return {
            "chosen_k": chosen_k,
            "final_silhouette": round(final_sil, 4),
            "total_jobs": int(len(self.jobs_df)),
            "tfidf_features": int(metrics.get("recommender", {}).get("n_features", 30000)),
            "k_eval": k_eval,
            "clusters": clusters_list,
            "scatter_points": scatter_points,
            "metrics_summary": metrics,
        }
