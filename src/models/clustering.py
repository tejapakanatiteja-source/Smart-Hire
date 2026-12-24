"""Unsupervised Job Clustering (K-Means + SVD/PCA), NMF Topic Modeling, Skill-Gap & Rule-Based Mentor."""

from collections import Counter  # Import Counter for frequency counts of skills, titles, and domains
from pathlib import Path  # Import Path for filesystem artifact paths
import re  # Import regex module for role extraction in rule-based mentor
from typing import Any, Dict, List, Optional, Sequence, Tuple  # Import type annotation helpers

import joblib  # Import joblib to persist and load clustering bundles
import numpy as np  # Import NumPy for RNG sampling, sorting, rounding, and argmax
import pandas as pd  # Import pandas for DataFrame manipulation
from sklearn.cluster import KMeans  # Import K-Means clustering algorithm
from sklearn.decomposition import NMF, TruncatedSVD  # Import NMF topic model and TruncatedSVD reducer
from sklearn.metrics import silhouette_score  # Import silhouette score for evaluating cluster separation
from sklearn.preprocessing import normalize  # Import L2 normalization helper for SVD vectors

from src.config import (  # Import clustering configuration constants and directory helper
    CLUSTER_K_RANGE,  # Candidate cluster counts evaluated via silhouette score
    CLUSTERING_BUNDLE_PATH,  # Default output path for saved clustering bundle
    DEFAULT_N_CLUSTERS,  # Default fallback cluster count K
    DEFAULT_N_TOPICS,  # Default number of NMF topics to extract
    RANDOM_STATE,  # Deterministic random seed for reproducibility
    SOFT_SKILLS,  # Soft skill vocabulary excluded from technical role benchmarks
    TECHNICAL_SKILLS,  # Canonical technical skill casing lookup
    ensure_project_dirs,  # Helper that creates required project directories
)  # End of config import block
from src.features.match_features import (  # Import skill normalization, parsing, and overlap helpers
    compute_skill_overlap,
    expand_and_normalize_skill,
    normalize_skill_list,
    parse_semicolon_skills,
)  # End of match_features import block
from src.models.recommender import load_recommender_bundle  # Import loader for TF-IDF vectorizer and sparse job matrix
from src.parsing.resume_parser import extract_job_skills_for_row  # Import canonical job skill extractor/normalizer


def fit_job_clustering_and_topics(  # Define function to fit SVD, K-Means clusters, and NMF topics on jobs
    jobs_df: pd.DataFrame,  # Merged jobs corpus DataFrame
    recommender_bundle: Optional[Dict[str, Any]] = None,  # Optional preloaded recommender bundle
    k_range: Sequence[int] = CLUSTER_K_RANGE,  # Candidate values of K to benchmark
    chosen_k: Optional[int] = None,  # Optional explicit K overriding best silhouette score
    n_topics: int = DEFAULT_N_TOPICS,  # Number of latent NMF topics to discover
    save_path: Optional[Path] = None,  # Optional custom destination path for bundle pickle
) -> Tuple[pd.DataFrame, Dict[str, Any]]:  # Return enriched jobs DataFrame and clustering bundle dict
    """Cluster job postings via TruncatedSVD + KMeans and extract NMF skill topics."""
    ensure_project_dirs()  # Ensure artifact output directories exist
    art = recommender_bundle or load_recommender_bundle()  # Reuse passed recommender bundle or load from disk
    vectorizer = art["vectorizer"]  # Unpack fitted TF-IDF vectorizer
    job_matrix = art["job_matrix"]  # Unpack sparse job TF-IDF matrix

    # Reduce high-dimensional TF-IDF to 50 latent semantic components for stable K-Means
    svd_50 = TruncatedSVD(n_components=50, random_state=RANDOM_STATE)  # Configure 50-component truncated SVD reducer
    reduced_50 = normalize(svd_50.fit_transform(job_matrix))  # Fit SVD on job matrix and L2-normalize vectors for cosine-like K-Means

    # 2D projection for visualization
    svd_2d = TruncatedSVD(n_components=2, random_state=RANDOM_STATE)  # Configure 2-component SVD for scatter plots
    coords_2d = svd_2d.fit_transform(job_matrix)  # Project sparse job matrix into 2D coordinates

    # Evaluate elbow inertia & silhouette score across candidate k values on a deterministic sample
    rng = np.random.RandomState(RANDOM_STATE)  # Create seeded random generator for deterministic sampling
    sil_sample_size = min(4000, reduced_50.shape[0])  # Cap silhouette sample at 4,000 rows for speed
    sil_idx = rng.choice(reduced_50.shape[0], size=sil_sample_size, replace=False)  # Sample unique row indices without replacement
    reduced_sample = reduced_50[sil_idx]  # Subset normalized 50D embeddings for silhouette evaluation

    k_eval: List[Dict[str, Any]] = []  # Store inertia and silhouette metrics for each candidate K
    best_k_by_sil = DEFAULT_N_CLUSTERS  # Initialize best K fallback to configured default
    best_sil = -1.0  # Initialize best silhouette score below valid range [-1, 1]

    for k in k_range:  # Evaluate every candidate cluster count K
        km_tmp = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)  # Instantiate temporary K-Means model with 10 restarts
        labels_full = km_tmp.fit_predict(reduced_50)  # Fit K-Means on full 50D corpus and assign labels
        sil = float(silhouette_score(reduced_sample, labels_full[sil_idx]))  # Compute silhouette score on deterministic sample
        k_eval.append({  # Record evaluation entry for current K
            "k": int(k),  # Candidate cluster count
            "inertia": round(float(km_tmp.inertia_), 2),  # Sum of squared distances to centroids (elbow curve)
            "silhouette": round(sil, 4),  # Sampled silhouette score rounded to 4 decimals
        })  # End of k_eval entry dict
        if sil > best_sil:  # Check if current K achieves a higher silhouette score
            best_sil = sil  # Update best silhouette score
            best_k_by_sil = int(k)  # Update optimal K selection

    final_k = int(chosen_k) if chosen_k is not None else best_k_by_sil  # Use explicit K override if provided else best silhouette K
    kmeans = KMeans(n_clusters=final_k, random_state=RANDOM_STATE, n_init=15)  # Instantiate final K-Means with 15 centroid initializations
    cluster_ids = kmeans.fit_predict(reduced_50)  # Fit final clustering model and get job cluster assignments
    final_silhouette = float(silhouette_score(reduced_sample, cluster_ids[sil_idx]))  # Compute final model's sampled silhouette score

    # NMF Topic Modeling on job TF-IDF matrix
    nmf = NMF(n_components=n_topics, random_state=RANDOM_STATE, max_iter=300, init="nndsvda")  # Configure NMF with NNDSVDA initialization
    doc_topic = nmf.fit_transform(job_matrix)  # Factorize job matrix into document-topic weights
    feature_names = vectorizer.get_feature_names_out()  # Fetch vocabulary terms matching TF-IDF columns
    topics_info: List[Dict[str, Any]] = []  # Collect top keywords per latent topic
    for topic_idx, comp in enumerate(nmf.components_):  # Iterate over each topic's term-weight vector
        top_term_idx = np.argsort(comp)[::-1][:10]  # Select indices of the 10 highest-weight terms
        top_terms = [str(feature_names[i]) for i in top_term_idx]  # Map top term indices back to vocabulary strings
        topics_info.append({  # Store topic ID and its representative keywords
            "topic_id": topic_idx,  # Zero-based topic index
            "top_terms": top_terms,  # Top 10 descriptive terms for this topic
        })  # End of topic info entry dict

    # Build human-readable cluster profiles and top skills per cluster
    df = jobs_df.copy().reset_index(drop=True)  # Copy jobs DataFrame and normalize row index
    df["cluster_id"] = cluster_ids  # Attach assigned K-Means cluster ID column
    df["pca_x"] = np.round(coords_2d[:, 0], 5)  # Attach rounded 2D projection X coordinate
    df["pca_y"] = np.round(coords_2d[:, 1], 5)  # Attach rounded 2D projection Y coordinate
    df["dominant_topic"] = np.argmax(doc_topic, axis=1)  # Attach highest-weight NMF topic ID per job

    cluster_profiles: Dict[int, Dict[str, Any]] = {}  # Store summary metadata for each cluster
    cluster_label_map: Dict[int, str] = {}  # Map numeric cluster ID to human-readable label

    for cid in range(final_k):  # Build profile for each cluster ID
        sub = df[df["cluster_id"] == cid]  # Filter jobs belonging to cluster cid
        skill_counter: Counter = Counter()  # Initialize skill frequency counter for this cluster
        for sk_str in sub["extracted_skills"]:  # Iterate over semicolon-delimited skill strings in cluster
            for sk in parse_semicolon_skills(sk_str):  # Split string into individual skill tokens
                skill_counter[sk] += 1  # Increment occurrence count for this skill

        top_skills = [sk for sk, _ in skill_counter.most_common(15)]  # Extract top 15 skill names
        top_titles = [t for t, _ in Counter(sub["Title"]).most_common(5)]  # Extract 5 most common job titles
        top_domains = [d for d, _ in Counter(sub["domain_hint"]).most_common(3) if d != "OTHER"]  # Extract top 3 non-OTHER domain hints

        # Create concise descriptive label from top titles / domain
        if top_titles:  # Prefer the most frequent job title as label base
            label_base = top_titles[0][:36]  # Truncate top title to 36 characters
        elif top_domains:  # Fall back to top domain hint if titles are absent
            label_base = top_domains[0]  # Use dominant domain label
        else:  # Final fallback when neither titles nor domains exist
            label_base = f"Cluster {cid}"  # Use generic numbered label
        label = f"C{cid}: {label_base}"  # Prefix label with cluster ID badge
        cluster_label_map[cid] = label  # Record mapping from ID to label

        cluster_profiles[cid] = {  # Save detailed cluster summary profile
            "cluster_id": cid,  # Numeric cluster identifier
            "label": label,  # Concise human-readable label
            "size": int(len(sub)),  # Number of job postings in this cluster
            "top_skills": top_skills,  # Ordered list of top 15 skills
            "top_skill_counts": skill_counter.most_common(15),  # Top 15 (skill, count) tuples
            "top_titles": top_titles,  # Top 5 job titles in cluster
            "top_domains": top_domains,  # Top 3 domain hints excluding OTHER
        }  # End of cluster_profiles entry dict

    df["cluster_label"] = df["cluster_id"].map(cluster_label_map)  # Map cluster IDs to display labels on DataFrame

    bundle = {  # Package fitted unsupervised models and summaries into serializable bundle
        "svd_50": svd_50,  # Fitted 50D TruncatedSVD reducer
        "svd_2d": svd_2d,  # Fitted 2D TruncatedSVD visualization reducer
        "kmeans": kmeans,  # Fitted final K-Means clustering model
        "nmf": nmf,  # Fitted NMF topic modeling estimator
        "topics": topics_info,  # Extracted top terms per NMF topic
        "k_eval": k_eval,  # Elbow inertia and silhouette scores across k_range
        "chosen_k": final_k,  # Selected number of clusters
        "final_silhouette": round(final_silhouette, 4),  # Sampled silhouette score of final clustering
        "cluster_profiles": cluster_profiles,  # Per-cluster profile metadata dictionary
    }  # End of clustering bundle dict

    out_path = save_path or CLUSTERING_BUNDLE_PATH  # Choose custom save path or default configured path
    joblib.dump(bundle, out_path, compress=3)  # Persist compressed clustering bundle to disk

    return df, bundle  # Return cluster-annotated jobs DataFrame and fitted bundle


def load_clustering_bundle(path: Optional[Path] = None) -> Dict[str, Any]:  # Define loader for saved clustering bundle
    """Load persisted clustering & topic modeling bundle."""
    resolved = path or CLUSTERING_BUNDLE_PATH  # Resolve custom or default bundle path
    return joblib.load(resolved)  # Deserialize and return clustering bundle


def assign_resume_to_cluster(  # Define function mapping a resume to its closest job cluster
    resume_text: str,  # Raw resume text
    recommender_bundle: Dict[str, Any],  # Loaded recommender bundle containing TF-IDF vectorizer
    clustering_bundle: Dict[str, Any],  # Loaded clustering bundle with SVD, K-Means, and profiles
) -> Tuple[int, Dict[str, Any], Tuple[float, float]]:  # Return (cluster_id, profile, (pca_x, pca_y))
    """Project a resume into the job SVD space and find its closest job family cluster."""
    from src.data.preprocess import clean_text  # Local import avoids circular dependency during module load

    cleaned = clean_text(resume_text)  # Clean resume text to match training preprocessing
    vec = recommender_bundle["vectorizer"].transform([cleaned])  # Transform resume text to sparse TF-IDF vector
    reduced = normalize(clustering_bundle["svd_50"].transform(vec))  # Project into 50D SVD space and L2-normalize
    cid = int(clustering_bundle["kmeans"].predict(reduced)[0])  # Predict nearest K-Means cluster ID
    coords = clustering_bundle["svd_2d"].transform(vec)[0]  # Project into 2D visualization coordinates
    profile = clustering_bundle["cluster_profiles"][cid]  # Retrieve metadata profile for assigned cluster
    return cid, profile, (float(coords[0]), float(coords[1]))  # Return cluster ID, profile dict, and 2D coordinates


_CANONICAL_TECH_MAP: Dict[str, str] = {s.lower(): s for s in TECHNICAL_SKILLS}  # Map lowercase technical skills to canonical casing
_SOFT_SKILLS_LOWER = {s.lower() for s in SOFT_SKILLS} | {"problem-solving", "communication skills"}


def _normalize_skill_counts(skill_lists: Sequence[Sequence[str]]) -> List[Tuple[str, int]]:  # Count skills case-insensitively with canonical display labels
    """Aggregate skill frequencies case-insensitively, preferring canonical casing."""
    counts: Counter = Counter()  # Track lowercase token frequencies
    casing_counts: Dict[str, Counter] = {}  # Track observed casing variants per lowercase token
    for items in skill_lists:  # Iterate over per-job skill sequences
        seen_in_item = set()  # Count at most once per job entry
        for raw in items:  # Inspect each skill string
            for cleaned in expand_and_normalize_skill(raw):
                low = cleaned.lower()  # Normalize key for case-insensitive counting
                if not cleaned or low in seen_in_item or low in _SOFT_SKILLS_LOWER:  # Skip empty, duplicate, or soft-skill entries
                    continue
                seen_in_item.add(low)
                counts[low] += 1  # Increment job-level frequency
                casing_counts.setdefault(low, Counter())[cleaned] += 1  # Record observed casing
    ranked: List[Tuple[str, int]] = []  # Build ordered (display_name, count) list
    for low, cnt in counts.most_common():  # Order descending by frequency
        display = _CANONICAL_TECH_MAP.get(low) or casing_counts[low].most_common(1)[0][0]  # Prefer canonical or most frequent casing
        ranked.append((display, int(cnt)))
    return ranked


def infer_best_fit_role_label(
    top_matched_jobs: Optional[pd.DataFrame],
    fallback_cluster_label: str = "",
) -> str:
    """Derive an accurate target role label from the candidate's actual top matched jobs.

    Prevents catch-all clusters (e.g. C11 labeled 'Project Manager') from mislabeling
    Embedded Testers, QA Engineers, Data Scientists, or Backend Developers.
    """
    if top_matched_jobs is not None and not top_matched_jobs.empty and "Title" in top_matched_jobs.columns:
        titles_text = " | ".join(top_matched_jobs["Title"].astype(str).head(10).tolist()).lower()
        role_rules: List[Tuple[str, str, int]] = [
            ("Embedded & QA Systems Testing", r"\b(embedded|autosar|canoe|v&\s*v|hil)\b", 2),
            ("QA & Software Testing", r"\b(qa|quality assurance|test engineer|testing engineer|tester|selenium|manual testing|automation test|system test)\b", 3),
            ("Data Science & ML Engineering", r"\b(data scientist|machine learning|ml engineer|deep learning|nlp|ai engineer|prompt engineer)\b", 2),
            ("Data Analytics & BI", r"\b(data analyst|business analyst|bi analyst|power bi|tableau|analytics)\b", 2),
            ("Data Engineering", r"\b(data engineer|etl|big data|spark|pyspark|snowflake|databricks)\b", 2),
            ("DevOps & Cloud Engineering", r"\b(devops|sre|site reliability|cloud engineer|kubernetes|terraform)\b", 2),
            ("Frontend Web Development", r"\b(frontend|front[\s\-]end|react|angular|vue|ui developer)\b", 2),
            ("Full-Stack / Web Development", r"\b(web developer|full[\s\-]?stack|mern|mean stack)\b", 2),
            ("Backend / Full-Stack Development", r"\b(java developer|python developer|backend|back[\s\-]end|full[\s\-]?stack|software developer|software engineer)\b", 2),
            ("Mobile App Development", r"\b(android developer|ios developer|flutter|react native|mobile developer)\b", 2),
            ("Cybersecurity & Network Engineering", r"\b(security|cyber|soc analyst|penetration|network engineer|network admin)\b", 2),
            ("HR & Talent Acquisition", r"\b(recruiter|hr |human resource|talent acquisition|payroll)\b", 2),
            ("Finance & Accounting", r"\b(accountant|accounting|finance|auditor|tax|gst|tally)\b", 2),
            ("Digital Marketing & Content", r"\b(seo|sem|digital marketing|content writer|social media)\b", 2),
            ("Sales & Business Development", r"\b(sales|business development|bde|bdm|account manager)\b", 2),
            ("UI/UX & Graphic Design", r"\b(ui/ux|ux designer|ui designer|graphic designer|figma|photoshop)\b", 2),
            ("Project & Delivery Management", r"\b(project manager|scrum master|program manager|pmo|delivery manager)\b", 2),
        ]
        scores: List[Tuple[int, str]] = []
        for label, pat, min_hits in role_rules:
            hits = len(re.findall(pat, titles_text))
            if hits >= min_hits:
                scores.append((hits, label))
        if scores:
            # Prefer specialized Embedded & QA Testing if both Embedded and QA match strongly
            labels_matched = {lbl for _, lbl in scores}
            if "Embedded & QA Systems Testing" in labels_matched and "QA & Software Testing" in labels_matched:
                return "Embedded & QA Systems Testing"
            scores.sort(key=lambda x: -x[0])
            return scores[0][1]

        # Fall back to the top matched job title cleanly if no rule fired
        top_title = str(top_matched_jobs.iloc[0]["Title"]).strip()
        if top_title:
            return top_title

    cleaned = str(fallback_cluster_label or "").strip()
    if ": " in cleaned and cleaned.split(": ", 1)[0].startswith("C"):
        return cleaned.split(": ", 1)[1].strip()
    return cleaned or "General Career Track"


def generate_skill_gap_report(  # Define function generating candidate skill-gap analysis
    resume_skills: Sequence[str],  # Skills extracted from the candidate's resume
    target_cluster_profile: Dict[str, Any],  # Profile dict of the assigned target job cluster
    top_matched_jobs: Optional[pd.DataFrame] = None,  # Optional DataFrame of top recommended jobs
    prefer_job_benchmark: bool = False,  # When True, prioritize top-15 job skills before cluster fallback
) -> Dict[str, Any]:  # Return structured skill-gap report dictionary
    """Compare candidate skills against target cluster & top matched jobs to build a skill-gap report."""
    cluster_top_skills = normalize_skill_list(target_cluster_profile.get("top_skills", []))  # Copy & normalize top benchmark skills from cluster profile

    # Aggregate high-frequency required & missing skills case-insensitively from top matched jobs if available
    req_lists: List[Sequence[str]] = []  # Collect per-job required skill lists
    miss_lists: List[Sequence[str]] = []  # Collect per-job missing skill lists
    if top_matched_jobs is not None and not top_matched_jobs.empty:  # Check if recommended jobs were provided
        for _, row in top_matched_jobs.iterrows():  # Iterate through each matched job row
            req_lists.append(row.get("job_skills", []))  # Collect required skills for this job
            miss_lists.append(row.get("missing_skills", []))  # Collect missing skills for this job

    ranked_required = _normalize_skill_counts(req_lists)  # Rank required skills case-insensitively
    ranked_missing = _normalize_skill_counts(miss_lists)  # Rank missing skills case-insensitively

    target_role_label = infer_best_fit_role_label(
        top_matched_jobs=top_matched_jobs,
        fallback_cluster_label=target_cluster_profile.get("label", ""),
    )
    # When we have strong matched-job data, anchor benchmark primarily to those real roles
    # so unrelated catch-all cluster skills (e.g. 'Project Management') don't pollute QA/Embedded gaps.
    use_job_first = prefer_job_benchmark or (
        top_matched_jobs is not None and len(top_matched_jobs) >= 3 and len(ranked_required) >= 6
    )

    # Combine job-demanded skills + cluster benchmark skills
    benchmark_skills: List[str] = []  # Build deduplicated ordered benchmark skill list
    seen = set()  # Track lowercase skill names already added
    job_cap = 15 if use_job_first else 12  # Allow full 15 job-derived benchmark skills when matched jobs are strong
    for sk, _ in ranked_required[:job_cap]:  # Include highest-demand skills from matched jobs
        if sk.lower() not in seen:  # Skip case-insensitive duplicates
            benchmark_skills.append(sk)  # Append job-demanded benchmark skill
            seen.add(sk.lower())  # Record lowercase skill as seen
    if len(benchmark_skills) < 15:
        for sk in cluster_top_skills:  # Fill remaining slots with cluster benchmark skills
            if sk.lower() not in seen:  # Skip case-insensitive duplicates
                benchmark_skills.append(sk)  # Append cluster benchmark skill
                seen.add(sk.lower())  # Record lowercase skill as seen

    matched, missing, coverage, _ = compute_skill_overlap(resume_skills, benchmark_skills[:15])  # Compare resume skills to top 15 benchmark skills

    missing_lower = {s.lower() for s in missing}  # Track missing benchmark skills case-insensitively
    priority_missing: List[str] = []  # Build ordered priority list aligned with benchmark skills
    for sk, _ in ranked_missing[:8]:  # First take top missing skills demanded in matched jobs
        if sk.lower() in missing_lower or not use_job_first:  # Keep job-gap skills aligned with benchmark when job-first
            if sk.lower() not in {p.lower() for p in priority_missing}:  # Avoid duplicates
                priority_missing.append(sk)  # Add high-demand missing skill
    for sk in missing:  # Append remaining missing benchmark skills in benchmark order
        if sk.lower() not in {p.lower() for p in priority_missing}:  # Avoid duplicates
            priority_missing.append(sk)  # Add benchmark-missing skill to priority list

    recommendations: List[str] = []  # Collect actionable textual guidance bullets
    if priority_missing:  # Add skill-building recommendation when gaps exist
        recommendations.append(  # Append targeted project/certification tip
            f"Prioritize adding hands-on projects or certifications covering: {', '.join(priority_missing[:5])}."  # List top 5 missing skills
        )  # End of append call
    if coverage < 0.40:  # Tailor guidance for low benchmark overlap (<40%)
        recommendations.append(  # Append low-coverage advice
            "Your current skill overlap with the target role is below 40%. Tailor your CV summary and skills section using exact terminology from target job descriptions."  # Low-overlap message
        )  # End of append call
    elif coverage < 0.70:  # Tailor guidance for moderate benchmark overlap (40%-69%)
        recommendations.append(  # Append moderate-coverage advice
            "Solid foundation! Closing 3-4 high-frequency missing skills above can noticeably lift your shortlisting fit score."  # Moderate-overlap message
        )  # End of append call
    else:  # Tailor guidance for strong benchmark overlap (>=70%)
        recommendations.append(  # Append strong-coverage advice
            "Strong skill alignment with this target role. Focus on quantifying measurable project outcomes and impact."  # High-overlap message
        )  # End of append call

    return {  # Return compiled skill-gap report dictionary
        "cluster_id": target_cluster_profile.get("cluster_id", -1),  # Target cluster ID or -1 fallback
        "cluster_label": target_cluster_profile.get("label", ""),  # Target cluster display label
        "target_role_label": target_role_label,  # Accurate human-readable target role derived from matched jobs
        "benchmark_skills": benchmark_skills[:15],  # Top 15 combined benchmark skills
        "matched_skills": matched,  # Skills already present on the resume
        "missing_skills": priority_missing[:10],  # Top 10 prioritized missing skills
        "readiness_pct": round(coverage * 100.0, 1),  # Benchmark skill coverage percentage
        "recommendations": recommendations,  # List of actionable guidance strings
    }  # End of returned report dict


def rule_based_career_mentor(  # Define deterministic mentor responding to user questions from ML outputs
    question: str,  # User's natural-language question
    predicted_category: str,  # Predicted domain category from Model A
    skill_gap: Dict[str, Any],  # Skill-gap report dictionary
    top_jobs_df: Optional[pd.DataFrame] = None,  # Optional top recommended jobs DataFrame
    jobs_df: Optional[pd.DataFrame] = None,  # Optional full jobs corpus DataFrame for role lookups
    resume_skills: Optional[Sequence[str]] = None,  # Optional full candidate skill list
) -> str:  # Return formatted markdown answer string
    """Deterministic, non-LLM rule-based mentor answering CV & skill-gap queries from ML outputs."""
    q = (question or "").strip().lower()  # Normalize user question text for keyword matching
    if not q:  # Handle blank or empty input prompt
        return "Ask me a question such as: 'What skills am I missing?', 'Which job family fits me best?', or 'What skills are needed for Data Analyst?'"  # Return example prompts

    # Role-specific lookup in job corpus (e.g. "What skills am I missing for Data Analyst?")
    role_match = re.search(r"(?:for|as a|become a|target)\s+([a-z0-9\s\./\+\-#]{3,40})\??$", q)  # Extract target role phrase after cue words
    if role_match and jobs_df is not None and not jobs_df.empty:  # Check if a role was mentioned and corpus is available
        role_query = role_match.group(1).strip(" ?.!")  # Clean trailing punctuation from extracted role phrase
        sub = jobs_df[jobs_df["Title"].str.contains(role_query, case=False, na=False, regex=False)]  # Filter corpus jobs matching role substring
        if not sub.empty:  # Proceed if at least one matching job posting was found
            counter: Counter = Counter()  # Tally skill frequency across matching role postings
            for _, row in sub.head(200).iterrows():  # Inspect up to 200 matching job rows for speed
                for sk in extract_job_skills_for_row(row):  # Extract canonicalized job skills
                    if sk.lower() not in _SOFT_SKILLS_LOWER:
                        counter[sk] += 1  # Increment occurrence count for each technical skill
            top_role_skills = [sk for sk, _ in counter.most_common(10)]  # Select top 10 demanded skills for that role
            user_skills = list(resume_skills) if resume_skills is not None else skill_gap.get("matched_skills", [])  # Use full resume skills or fallback to matched skills
            matched, missing, cov, _ = compute_skill_overlap(user_skills, top_role_skills)  # Compute overlap against role benchmark skills
            return (  # Return markdown role-specific skill breakdown
                f"**Role Analysis for '{role_query.title()}'** (based on {len(sub)} matching postings in the corpus):\n"  # Header with matched job count
                f"- **Top demanded skills:** {', '.join(top_role_skills[:8]) or 'N/A'}\n"  # Up to 8 top role skills
                f"- **Skills you already match:** {', '.join(matched) or 'None detected from this set'}\n"  # Overlapping skills
                f"- **Priority skills to add:** {', '.join(missing[:6]) or 'None — great match!'}\n"  # Up to 6 missing skills
                f"- **Estimated role skill coverage:** {round(cov * 100, 1)}%"  # Percentage coverage summary
            )  # End of role-analysis response

    if any(w in q for w in ["missing", "gap", "learn", "improve", "lack", "weak"]):  # Handle skill-gap / learning questions
        missing = skill_gap.get("missing_skills", [])  # Fetch prioritized missing skills list
        recs = skill_gap.get("recommendations", [])  # Fetch guidance recommendation bullets
        role_display = skill_gap.get("target_role_label") or skill_gap.get("cluster_label", predicted_category)
        return (  # Return formatted skill-gap diagnosis
            f"**Skill-Gap Diagnosis ({role_display}):**\n"  # Header with target role/category
            f"- **Missing high-demand skills:** {', '.join(missing[:8]) if missing else 'No critical gaps detected!'}\n"  # Top 8 missing skills
            f"- **Readiness score:** {skill_gap.get('readiness_pct', 0)}%\n"  # Readiness percentage
            f"- **Guidance:** {' '.join(recs)}"  # Joined recommendation text
        )  # End of skill-gap response

    if any(w in q for w in ["fit", "score", "shortlist", "chance", "ready"]):  # Handle fit score / shortlisting chance questions
        top_line = ""  # Optional sentence highlighting best matched job
        if top_jobs_df is not None and not top_jobs_df.empty:  # Check if ranked recommendations exist
            best = top_jobs_df.iloc[0]  # Select highest-ranked job recommendation
            top_line = f" Your top match is **{best['Title']}** at **{best.get('Company', 'N/A')}** ({best['match_score_pct']}% match)."  # Format top job summary
        role_display = skill_gap.get("target_role_label") or skill_gap.get("cluster_label", "N/A")
        return (  # Return overall fit and readiness summary
            f"Your resume aligns with the **{predicted_category}** domain and target role **{role_display}** "  # Domain and role summary
            f"with **{skill_gap.get('readiness_pct', 0)}%** benchmark skill coverage.{top_line}"  # Coverage percent and optional top job line
        )  # End of fit response

    if any(w in q for w in ["cluster", "family", "role", "recommend", "job"]):  # Handle job family / recommendation questions
        titles = []  # Initialize list of top recommended job titles
        if top_jobs_df is not None and not top_jobs_df.empty:  # Check if recommendations DataFrame is populated
            titles = top_jobs_df["Title"].head(5).tolist()  # Collect top 5 recommended job titles
        role_display = skill_gap.get("target_role_label") or skill_gap.get("cluster_label", "N/A")
        return (  # Return cluster and recommended role summary
            f"Your resume aligns with **{role_display}** "  # Accurate best-fit role label
            f"(career track: **{predicted_category}**).\n"  # Predicted career track
            f"- **Top recommended titles:** {', '.join(titles) if titles else 'Upload a resume to see ranked roles.'}"  # Comma-separated top titles or prompt
        )  # End of cluster/role response

    role_display = skill_gap.get("target_role_label") or skill_gap.get("cluster_label", "N/A")
    return (  # Default fallback summary when no specific intent keyword matches
        f"Your recommended career track is **{predicted_category}** "  # Predicted domain track
        f"(best-fit role **{role_display}**, readiness **{skill_gap.get('readiness_pct', 0)}%**). "  # Role and readiness info
        f"Top missing skills to focus on: {', '.join(skill_gap.get('missing_skills', [])[:5]) or 'None'}."  # Up to 5 missing skills
    )  # End of fallback mentor response
