"""Feature engineering for (resume, job) matching and shortlisting prediction."""

import re  # Import regex for proficiency-qualifier stripping and compound token normalization.
from typing import Dict, Iterable, List, Sequence, Set, Tuple  # Import typing helpers for signatures and annotations.

import numpy as np  # Import NumPy for converting feature dictionaries to float32 matrices.
import pandas as pd  # Import pandas for NaN checking via pd.isna.

from src.config import TECHNICAL_SKILLS  # Import canonical technical skill vocabulary for casing and deduplication.

_CANONICAL_TECH_MAP: Dict[str, str] = {s.lower(): s for s in TECHNICAL_SKILLS}  # Map lowercase technical skills to canonical casing.
_SKILL_ALIAS_MAP: Dict[str, str] = {  # Map common phrasing/abbreviation variants to canonical display names.
    "natural language processing": "NLP",
    "llms": "LLM",
    "large language model": "LLM",
    "large language models": "LLM",
    "gpt": "LLM",
    "chatgpt": "LLM",
    "genai": "Generative AI",
    "generative ai": "Generative AI",
    "hugging face transformers": "Hugging Face",
    "huggingface": "Hugging Face",
    "huggingface transformers": "Hugging Face",
    "openai": "OpenAI API",
    "openai api": "OpenAI API",
    "openai gpt": "OpenAI API",
    "azure cognitive services": "Azure",
    "azure openai": "Azure",
    "microsoft azure": "Azure",
    "prompt writing": "Prompt Engineering",
    "prompt writing fundamentals": "Prompt Engineering",
    "prompt crafting": "Prompt Engineering",
    "prompt design": "Prompt Engineering",
    "prompt optimization techniques": "Prompt Optimization",
    "iterative prompt optimization": "Prompt Optimization",
    "iterative prompt design": "Prompt Optimization",
    "prompt iterative optimization": "Prompt Optimization",
    "prompt design optimization": "Prompt Optimization",
    "prompt tuning": "Prompt Optimization",
    "chain-of-thought": "Chain-of-Thought Prompting",
    "chain-of-thought prompting": "Chain-of-Thought Prompting",
    "chain-of-thought prompts": "Chain-of-Thought Prompting",
    "prompt chain-of-thought": "Chain-of-Thought Prompting",
    "model fine-tuning": "LLM Fine-Tuning",
    "llm tuning": "LLM Fine-Tuning",
    "api integration": "API Integration",
    "apache spark": "Spark",
    "vue.js": "Vue",
    "vuejs": "Vue",
    "react.js": "React",
    "reactjs": "React",
    "angular.js": "Angular",
    "angularjs": "Angular",
    "nodejs": "Node.js",
    "node js": "Node.js",
    "expressjs": "Express.js",
    "express js": "Express.js",
    "nextjs": "Next.js",
    "next js": "Next.js",
    "nestjs": "NestJS",
    "js": "JavaScript",
    "ts": "TypeScript",
    "tailwind": "Tailwind CSS",
    "html5": "HTML",
    "css3": "CSS",
    "postgres": "PostgreSQL",
    "sklearn": "Scikit-learn",
    "scikit learn": "Scikit-learn",
    "k8s": "Kubernetes",
    "golang": "Go",
    "linux/unix": "Linux",
    "problem-solving": "Problem Solving",
    "problem solving skills": "Problem Solving",
    "rest api": "REST API",
    "rest apis": "REST API",
    "restful api": "REST API",
    "restful apis": "REST API",
    "selenium webdriver": "Selenium",
    "rest assured": "RestAssured",
    "redux toolkit": "Redux",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "amazon web services": "AWS",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "ms office": "Microsoft Office",
    "ms word": "Microsoft Word",
    "ms powerpoint": "PowerPoint",
    "microsoft powerpoint": "PowerPoint",
    "microsoft word": "Microsoft Word",
    "wandb": "Weights & Biases",
    "w&b": "Weights & Biases",
    "weights and biases": "Weights & Biases",
    "vector databases": "Vector Database",
    "vector db": "Vector Database",
    "pg vector": "pgvector",
    "material-ui": "Material UI",
    "mui": "Material UI",
    "socket io": "Socket.io",
    "tailwindcss": "Tailwind CSS",
    "sveltekit": "Svelte",
    "nuxtjs": "Nuxt.js",
    "apache airflow": "Airflow",
    "apache kafka": "Kafka",
    "apache flink": "Flink",
    "apache hadoop": "Hadoop",
    "google data studio": "Looker Studio",
    "powerbi": "Power BI",
    "es6": "JavaScript",
    "es6+": "JavaScript",
    "ui/ux design": "UI/UX",
    "user interface design": "UI/UX",
    "team collaboration": "Collaboration",
    "team leadership": "Leadership",
    "communication skills": "Communication",
    "supply chain management": "Supply Chain",
    "seo optimization": "SEO",
    "capl": "CAPL Scripting",
    "capl scripting": "CAPL Scripting",
    "uds services": "UDS",
    "can fd": "CAN-FD",
    "can tp": "CAN-TP",
    "can": "CAN Protocol",
    "vt system": "Vector VT System",
    "vector vt system": "Vector VT System",
    "rca": "Root Cause Analysis",
    "dtc validation": "DTC",
    "did validation": "DID",
    "rid validation": "RID",
    "smoke": "Smoke Testing",
    "sanity": "Sanity Testing",
    "exploratory": "Exploratory Testing",
    "defect reporting and tracking": "Defect Tracking",
    "bug tracking and reporting": "Defect Tracking",
    "test case design and execution": "Test Case Design",
    "test case development": "Test Case Design",
    "ci/cd pipelines": "CI/CD",
    "python scripting": "Python",
}

_OVERLAP_EQUIV_MAP: Dict[str, str] = {
    "qa": "quality assurance",
}

_LEADING_QUAL_RE = re.compile(
    r"^(?:intro(?:ductory)?\s+(?:to\s+)?|basic(?:s\s+of)?\s+|advanced\s+|deep\s+)",
    re.IGNORECASE,
)
_TRAILING_QUAL_RE = re.compile(
    r"(?:\s+(?:basics?|intro(?:duction)?|introductory|fundamentals?|exposure|advanced|expertise|techniques?|frameworks?|models?\s+(?:intro|exposure|basics?)))+$",
    re.IGNORECASE,
)


def _resolve_single_skill(token: str) -> Tuple[str, bool]:
    """Resolve one skill token to (canonical_label, matched_catalog_or_stripped)."""
    cleaned = re.sub(r"\s+", " ", str(token or "")).strip(" .;-*\t")
    if not cleaned:
        return "", False
    low = cleaned.lower()
    if low in _SKILL_ALIAS_MAP:
        return _SKILL_ALIAS_MAP[low], True
    if low in _CANONICAL_TECH_MAP:
        return _CANONICAL_TECH_MAP[low], True

    stripped = _TRAILING_QUAL_RE.sub("", _LEADING_QUAL_RE.sub("", cleaned)).strip(" .;-*\t")
    if stripped:
        s_low = stripped.lower()
        if s_low in _SKILL_ALIAS_MAP:
            return _SKILL_ALIAS_MAP[s_low], True
        if s_low in _CANONICAL_TECH_MAP:
            return _CANONICAL_TECH_MAP[s_low], True
        if stripped != cleaned:
            return stripped, True
    return cleaned, False


def expand_and_normalize_skill(raw_skill: object) -> List[str]:
    """Normalize a skill string and expand compound slash/parenthetical skill tags cleanly."""
    if raw_skill is None or (isinstance(raw_skill, float) and pd.isna(raw_skill)):
        return []
    cleaned = re.sub(r"\s+", " ", str(raw_skill)).strip()
    if not cleaned:
        return []

    low = cleaned.lower()
    if low in _SKILL_ALIAS_MAP:
        return [_SKILL_ALIAS_MAP[low]]
    if low in _CANONICAL_TECH_MAP:
        return [_CANONICAL_TECH_MAP[low]]

    # Strip proficiency qualifiers first so 'HTML/CSS basics' becomes 'HTML/CSS' before splitting
    stripped = _TRAILING_QUAL_RE.sub("", _LEADING_QUAL_RE.sub("", cleaned)).strip(" .;-*\t")
    s_low = stripped.lower()
    if s_low in _SKILL_ALIAS_MAP:
        return [_SKILL_ALIAS_MAP[s_low]]
    if s_low in _CANONICAL_TECH_MAP:
        return [_CANONICAL_TECH_MAP[s_low]]

    # Expand compound tags like 'API integration (OpenAI/Azure)' or 'HTML/CSS' when parts resolve cleanly
    candidate_text = stripped or cleaned
    if any(sep in candidate_text for sep in ("(", "/", ",")):
        parts = [p.strip() for p in re.split(r"[(),/]+", candidate_text) if p.strip()]
        if len(parts) > 1:
            resolved_parts: List[str] = []
            for part in parts:
                res, known = _resolve_single_skill(part)
                if known and (res.lower() in _CANONICAL_TECH_MAP or res in _SKILL_ALIAS_MAP.values()):
                    resolved_parts.append(res)
            if resolved_parts:
                return resolved_parts

    resolved, _ = _resolve_single_skill(cleaned)
    return [resolved] if resolved else []


def normalize_skill_token(raw_skill: object) -> str:
    """Return the primary normalized skill name for a raw skill token."""
    expanded = expand_and_normalize_skill(raw_skill)
    return expanded[0] if expanded else ""


def normalize_skill_list(skills: Iterable[object]) -> List[str]:
    """Expand, normalize, and case-insensitively deduplicate a sequence of skill strings."""
    out: List[str] = []
    seen: Set[str] = set()
    for sk in skills:
        for norm in expand_and_normalize_skill(sk):
            low = norm.lower()
            if norm and low not in seen:
                out.append(norm)
                seen.add(low)
    return out


def parse_semicolon_skills(skill_str: object) -> List[str]:  # Split semicolon- or comma-delimited skill string.
    """Parse semicolon- or comma-separated skill strings into clean tokens."""
    if skill_str is None or (isinstance(skill_str, float) and pd.isna(skill_str)):  # Guard against None or float NaN.
        return []  # Return empty list when no skills are present.
    raw = str(skill_str).strip()  # Convert input to stripped string.
    if not raw:  # Return early for blank strings.
        return []  # Return empty list for empty input.
    sep = ";" if ";" in raw else ","  # Prefer semicolon delimiter when present, else fall back to comma.
    tokens: List[str] = []  # Collector for deduplicated skill tokens preserving original casing.
    seen: Set[str] = set()  # Set tracking lowercase tokens already seen.
    for part in raw.split(sep):  # Split string by chosen delimiter and inspect each token.
        cleaned = part.strip()  # Remove leading/trailing whitespace.
        lower = cleaned.lower()  # Lowercase token for case-insensitive deduplication.
        if cleaned and lower not in seen:  # Keep only non-empty, previously unseen skills.
            tokens.append(cleaned)  # Append original-case skill token.
            seen.add(lower)  # Mark lowercase skill token as seen.
    return tokens  # Return clean deduplicated skill token list.


def compute_skill_overlap(  # Compare resume skills against required job skills.
    resume_skills: Sequence[str],  # Sequence of skills extracted from the candidate resume.
    job_skills: Sequence[str],  # Sequence of skills required/extracted for the job posting.
) -> Tuple[List[str], List[str], float, float]:  # Return matched list, missing list, coverage ratio, and Jaccard score.
    """Return (matched, missing, job_coverage_ratio, jaccard_similarity)."""
    resume_norm = normalize_skill_list(resume_skills)  # Normalize and expand resume skills for alias-aware matching.
    resume_map: Dict[str, str] = {s.lower(): s for s in resume_norm}  # Map normalized lowercase resume skills to labels.
    # Add symmetric overlap equivalences (e.g. 'Quality Assurance' satisfies 'QA' without renaming either chip)
    for k, v in _OVERLAP_EQUIV_MAP.items():
        if k in resume_map and v not in resume_map:
            resume_map[v] = resume_map[k]
        elif v in resume_map and k not in resume_map:
            resume_map[k] = resume_map[v]

    job_clean = normalize_skill_list(job_skills)  # Normalize and deduplicate required job skills.
    job_low_set = {s.lower() for s in job_clean}
    # Drop bare ML 'Regression' from job requirements when 'Regression Testing' is already present
    if "regression testing" in job_low_set and "regression" in job_low_set:
        job_clean = [s for s in job_clean if s.lower() != "regression"]
        job_low_set.discard("regression")

    if not job_clean:  # Handle jobs with no extracted skills.
        return [], [], 0.0, 0.0  # Return empty lists and zero overlap ratios.

    matched: List[str] = []  # Collector for job skills present in the resume.
    missing: List[str] = []  # Collector for job skills absent from the resume.
    seen_job: Set[str] = set()  # Set tracking unique normalized lowercase job skills processed.

    for js in job_clean:  # Iterate over each normalized job skill.
        jl = js.lower()  # Normalize job skill to lowercase for matching.
        if jl in seen_job:  # Skip duplicate job skill entries.
            continue  # Move to the next job skill.
        # Collapse equivalent job tags like 'QA' + 'Quality Assurance' inside the same job row
        equiv = _OVERLAP_EQUIV_MAP.get(jl)
        if equiv and equiv in seen_job:
            continue
        if jl in _OVERLAP_EQUIV_MAP.values():
            rev_keys = [k for k, v in _OVERLAP_EQUIV_MAP.items() if v == jl]
            if any(rk in seen_job for rk in rev_keys):
                continue
        seen_job.add(jl)  # Record unique job skill.
        if jl in resume_map:  # Check if candidate resume contains this job skill.
            matched.append(js)  # Add skill to matched list.
        else:  # Skill is not found in the candidate resume.
            missing.append(js)  # Add skill to missing skill-gap list.

    coverage = len(matched) / len(seen_job) if seen_job else 0.0  # Fraction of unique job skills satisfied by candidate.
    union_size = len(set(resume_map.keys()) | seen_job)  # Total unique skills across resume and job combined.
    jaccard = len(matched) / union_size if union_size else 0.0  # Intersection-over-union similarity between skill sets.
    return matched, missing, coverage, jaccard  # Return overlap lists and similarity scores.


def compute_experience_match(  # Score candidate experience against job min/max requirements.
    resume_years: float,  # Estimated candidate years of experience.
    job_min_years: float,  # Job posting minimum required years.
    job_max_years: float,  # Job posting maximum preferred years.
) -> float:  # Return normalized compatibility score in [0.0, 1.0].
    """Compute experience compatibility score in [0.0, 1.0]."""
    if job_max_years <= 0 and job_min_years <= 0:  # Treat roles with no numeric requirement as open to all.
        return 1.0  # Full experience match when no experience constraint is specified.
    if resume_years >= job_min_years:  # Candidate meets or exceeds minimum required years.
        if resume_years <= job_max_years + 2.0:  # Allow up to 2 years above max with no penalty.
            return 1.0  # Perfect compatibility score within or near target range.
        # Slight penalty for significant overqualification
        over = resume_years - (job_max_years + 2.0)  # Compute years exceeding the grace band.
        return max(0.5, 1.0 - 0.05 * over)  # Decay linearly by 0.05 per excess year, floored at 0.5.
    # Candidate has fewer years than minimum requested
    gap = job_min_years - resume_years  # Compute shortfall below minimum required years.
    return max(0.0, round(1.0 - (gap / max(job_min_years, 1.0)), 4))  # Scale shortfall proportionally, floored at 0.0.


def compute_education_match(resume_edu_level: int, job_edu_level: int) -> float:  # Score ordinal education alignment.
    """Compute education compatibility score in [0.0, 1.0]."""
    if job_edu_level <= 0:  # Return full score when the job specifies no education requirement.
        return 1.0  # Perfect match if education is unspecified by employer.
    if resume_edu_level <= 0:  # Assign neutral partial score when resume education could not be parsed.
        return 0.5  # Unknown candidate education receives 0.5.
    if resume_edu_level >= job_edu_level:  # Candidate meets or exceeds required degree tier.
        return 1.0  # Full compatibility score.
    return max(0.25, round(resume_edu_level / job_edu_level, 4))  # Ratio score floored at 0.25 when degree is lower.


def build_pair_feature_vector(  # Assemble the 12-feature dict for one (resume, job) pair.
    resume_skills: Sequence[str],  # Candidate extracted technical skills.
    resume_years: float,  # Candidate years of experience.
    resume_edu_level: int,  # Candidate ordinal education level.
    resume_word_count: int,  # Resume word count used to compute normalized length.
    job_skills: Sequence[str],  # Job posting extracted skills.
    job_min_years: float,  # Job minimum required experience years.
    job_max_years: float,  # Job maximum preferred experience years.
    job_edu_level: int,  # Job ordinal education requirement.
    tfidf_cosine_sim: float,  # Precomputed TF-IDF cosine similarity between resume and job.
    title_overlap_ratio: float = 0.0,  # Fraction of job-title keywords appearing in the resume.
) -> Dict[str, float]:  # Return dictionary mapping feature names to float values.
    """Construct the numeric feature dictionary for a single (resume, job) pair."""
    matched, missing, coverage, jaccard = compute_skill_overlap(resume_skills, job_skills)  # Compute skill overlap metrics.
    exp_match = compute_experience_match(resume_years, job_min_years, job_max_years)  # Compute experience fit score.
    edu_match = compute_education_match(resume_edu_level, job_edu_level)  # Compute education fit score.
    return {  # Build ordered dictionary matching PAIR_FEATURE_COLUMNS.
        "tfidf_cosine_sim": float(tfidf_cosine_sim),  # Semantic text similarity from TF-IDF vectors.
        "skill_coverage": float(coverage),  # Proportion of required job skills matched.
        "skill_jaccard": float(jaccard),  # Jaccard similarity of resume and job skill sets.
        "matched_skill_count": float(len(matched)),  # Raw count of matched skills.
        "missing_skill_count": float(len(missing)),  # Raw count of missing skills.
        "resume_skill_count": float(len(resume_skills)),  # Total number of skills listed on resume.
        "job_skill_count": float(len(job_skills)),  # Total number of skills requested by job.
        "experience_match": float(exp_match),  # Experience compatibility score in [0, 1].
        "experience_diff": float(resume_years - job_min_years),  # Signed years above/below job minimum.
        "education_match": float(edu_match),  # Education compatibility score in [0, 1].
        "title_token_overlap": float(title_overlap_ratio),  # Overlap ratio with meaningful job-title words.
        "resume_length_norm": float(min(resume_word_count / 1000.0, 2.0)),  # Resume length scaled by 1000 words, capped at 2.0.
    }


def compute_title_token_overlap(resume_text_clean: str, job_title: str) -> float:  # Compute title-word overlap ratio.
    """Fraction of meaningful job-title words appearing in the resume text."""
    stop = {"and", "or", "for", "the", "in", "of", "to", "with", "a", "an", "sr", "jr"}  # Common stopwords/prefixes to ignore.
    title_tokens = {  # Build set of meaningful lowercase title tokens longer than 1 character.
        tok.lower() for tok in str(job_title).split() if len(tok) > 1 and tok.lower() not in stop  # Filter short and stop tokens.
    }
    if not title_tokens:  # Avoid division by zero when title has no meaningful tokens.
        return 0.0  # Return zero overlap for empty token set.
    resume_tokens = set(str(resume_text_clean).lower().split())  # Tokenize cleaned resume text into unique lowercase words.
    return len(title_tokens & resume_tokens) / len(title_tokens)  # Return fraction of title tokens found in resume.


PAIR_FEATURE_COLUMNS: List[str] = [  # Canonical column ordering expected by fit-prediction ML models.
    "tfidf_cosine_sim",  # Feature 1: TF-IDF cosine similarity.
    "skill_coverage",  # Feature 2: Job skill coverage ratio.
    "skill_jaccard",  # Feature 3: Resume-job skill Jaccard similarity.
    "matched_skill_count",  # Feature 4: Count of matched skills.
    "missing_skill_count",  # Feature 5: Count of missing skills.
    "resume_skill_count",  # Feature 6: Count of resume skills.
    "job_skill_count",  # Feature 7: Count of job skills.
    "experience_match",  # Feature 8: Normalized experience match score.
    "experience_diff",  # Feature 9: Candidate years minus job minimum years.
    "education_match",  # Feature 10: Normalized education match score.
    "title_token_overlap",  # Feature 11: Job-title keyword overlap ratio.
    "resume_length_norm",  # Feature 12: Normalized resume length.
]


def features_dict_to_array(feature_dicts: Iterable[Dict[str, float]]) -> np.ndarray:  # Convert feature dicts to 2D float32 array.
    """Convert an iterable of feature dictionaries into a 2D numpy float array."""
    rows = [[d.get(col, 0.0) for col in PAIR_FEATURE_COLUMNS] for d in feature_dicts]  # Extract columns in canonical order with 0.0 fallback.
    return np.asarray(rows, dtype=np.float32)  # Return compact 2D float32 NumPy array for scikit-learn/XGBoost.
