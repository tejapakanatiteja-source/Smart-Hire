"""Text cleaning, standardization, and corpus construction for resumes and jobs."""

import argparse  # Import argparse for CLI import of external raw datasets.
import json  # Import json to parse structured Company Profile metadata in Kaggle JDs.
import re  # Import regular expressions for text normalization and experience parsing.
from pathlib import Path  # Import Path for filesystem path arguments.
from typing import List, Optional, Tuple  # Import typing annotations for lists, optionals, and tuples.

import pandas as pd  # Import pandas for DataFrame manipulation and CSV I/O.

from src.config import (  # Import taxonomy mappings, directory paths, and directory setup helper.
    CATEGORY_JOB_KEYWORDS,  # Resume-category-to-keyword mapping used for job domain inference.
    INTERIM_DATA_DIR,  # Directory for saving intermediate standardized CSV datasets.
    PROCESSED_JOBS_PATH,  # Output path for the final processed jobs corpus CSV.
    PROCESSED_RESUMES_PATH,  # Output path for the final processed resumes CSV.
    ensure_project_dirs,  # Helper ensuring required project directories exist.
)
from src.data.load_data import (  # Import raw/interim dataset loading helpers.
    curate_kaggle_job_descriptions,  # Deduplicates and persists raw Kaggle job_descriptions.csv into data/raw.
    is_kaggle_jd_schema,  # Detects the 23-column Kaggle job_descriptions.csv schema.
    load_job_descriptions,  # Loader for the structured job descriptions CSV.
    load_kaggle_job_descriptions,  # Loader for curated or raw Kaggle job descriptions CSV.
    load_master_jobs,  # Loader for the fallback pre-merged job corpus CSV.
    load_naukri_jobs,  # Loader for the Naukri job listings CSV.
    load_resumes,  # Loader for the labeled resumes CSV.
)
from src.features.match_features import normalize_skill_list  # Import canonical skill normalizer/deduplicator.
from src.parsing.resume_parser import (  # Import regex/rule-based extractors shared between resumes and jobs.
    extract_education_level,  # Extracts ordinal education level and label from text.
    extract_skills,  # Extracts technical and soft skills matching project vocabularies.
    extract_years_of_experience,  # Estimates candidate years of experience from resume text.
)

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)  # Compiled regex matching HTTP(S) and www URLs.
_EMAIL_RE = re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w+\b")  # Compiled regex matching email addresses.
_PHONE_RE = re.compile(r"(?:\+?\d[\d\-\s]{7,}\d)")  # Compiled regex matching phone number patterns.
_HTML_RE = re.compile(r"<[^>]+>")  # Compiled regex matching HTML tags.
_NON_ALNUM_RE = re.compile(r"[^a-zA-Z0-9\+\#\.\s/\-]")  # Regex stripping noise chars while keeping +, #, ., /, -.
_WHITESPACE_RE = re.compile(r"\s+")  # Compiled regex matching runs of whitespace.


def clean_text(text: object) -> str:  # Normalize raw resume or job text for TF-IDF and classical NLP.
    """Normalize text for classical NLP/TF-IDF while preserving key tech tokens (C++, C#, .NET)."""
    if text is None or (isinstance(text, float) and pd.isna(text)):  # Return empty string for None or NaN values.
        return ""  # Represent missing text as an empty string.
    s = str(text)  # Cast arbitrary input value to string.
    s = _HTML_RE.sub(" ", s)  # Replace HTML tags with spaces.
    s = _URL_RE.sub(" ", s)  # Remove URLs so domains/paths do not pollute TF-IDF features.
    s = _EMAIL_RE.sub(" ", s)  # Remove email addresses for privacy and cleaner tokens.
    s = _PHONE_RE.sub(" ", s)  # Remove phone numbers to eliminate numeric noise.
    s = s.replace("\xa0", " ").replace("Job Description", " ")  # Replace non-breaking spaces and boilerplate header text.
    s = _NON_ALNUM_RE.sub(" ", s)  # Drop unsupported punctuation while retaining tech token symbols.
    s = _WHITESPACE_RE.sub(" ", s).strip().lower()  # Collapse whitespace, trim ends, and lowercase text.
    return s  # Return the normalized text string.


def parse_experience_range(exp_text: object) -> Tuple[float, float, float]:  # Parse experience text into (min, max, mid).
    """Parse experience strings such as '2 - 5 yrs', '0-1', or 'Fresher' into (min, max, mid)."""
    if exp_text is None or (isinstance(exp_text, float) and pd.isna(exp_text)):  # Handle missing/NaN experience values.
        return 0.0, 2.0, 1.0  # Default missing experience to an entry-level 0–2 year range.
    text = str(exp_text).strip().lower()  # Normalize input string for keyword and regex checks.
    if not text or "not mentioned" in text or "any" in text:  # Handle empty or unspecified experience labels.
        return 0.0, 3.0, 1.5  # Default unspecified experience to 0–3 years.
    if "fresher" in text or "entry" in text:  # Recognize explicit fresher or entry-level wording.
        return 0.0, 1.0, 0.5  # Map fresher/entry roles to 0–1 years (midpoint 0.5).

    range_match = re.search(r"(\d{1,2})\s*(?:-|to)\s*(\d{1,2})", text)  # Search for explicit numeric ranges like '2 - 5'.
    if range_match:  # Parse lower and upper bounds if a range pattern matched.
        low = float(range_match.group(1))  # Extract minimum years as float.
        high = float(range_match.group(2))  # Extract maximum years as float.
        if low <= high:  # Verify parsed bounds are logically ordered.
            return low, high, round((low + high) / 2.0, 2)  # Return (min, max, rounded midpoint).

    single_match = re.search(r"(\d{1,2})\s*\+?", text)  # Fall back to matching a single numeric value like '3+'.
    if single_match:  # Build a 2-year window around a single matched experience number.
        val = float(single_match.group(1))  # Convert matched integer string to float.
        return val, val + 2.0, val + 1.0  # Return (val, val+2, val+1).

    return 0.0, 2.0, 1.0  # Default to 0–2 years if no numeric pattern is found.


def infer_job_domain(title: str, keywords: str, skills: str) -> str:  # Infer closest resume category for a job posting.
    """Map a job posting to its closest resume domain category via keyword scoring."""
    combined = f" {title} {keywords} {skills} ".lower()  # Combine searchable job fields into one lowercase string.
    best_cat = "OTHER"  # Initialize best category fallback label.
    best_score = 0  # Initialize highest keyword score seen so far.
    for category, kw_list in CATEGORY_JOB_KEYWORDS.items():  # Score each resume category against job text.
        score = 0  # Reset score for the current category.
        for kw in kw_list:  # Test each domain keyword belonging to this category.
            if kw in combined:  # Check whether the keyword appears in title, keywords, or skills.
                # Title hits are stronger indicators than broad industry tags
                score += 2 if kw in title.lower() else 1  # Weight title matches double compared to other fields.
        if score > best_score:  # Update winner if current category beats previous best score.
            best_score = score  # Store new highest score.
            best_cat = category  # Store new best-matching category name.
    return best_cat if best_score >= 2 else "OTHER"  # Require minimum score of 2 to avoid weak misclassifications.


def _extract_job_skill_list(title: str, raw_skills: str, responsibilities: str, keywords: str) -> List[str]:  # Merge job skills.
    """Combine explicit structured skills with vocabulary extraction from job description text."""
    extracted_tech, _ = extract_skills(f"{title} {raw_skills} {responsibilities} {keywords}")  # Extract curated vocab skills.
    skills_out = list(extracted_tech)  # Initialize output list with extracted technical skills.
    seen = {s.lower() for s in skills_out}  # Track lowercase skills already added to prevent duplicates.

    # Include semicolon-delimited skills from structured Job Description dataset
    if raw_skills and ";" in str(raw_skills):  # Check if raw_skills uses semicolon-delimited structured format.
        for token in str(raw_skills).split(";"):  # Iterate over each semicolon-separated skill entry.
            tok = token.strip()  # Trim surrounding whitespace from the skill token.
            if tok and tok.lower() not in seen and len(tok) <= 45:  # Keep unique, non-empty, reasonably short tokens.
                skills_out.append(tok)  # Append structured skill token to output list.
                seen.add(tok.lower())  # Record lowercase form to deduplicate later tokens.

    return normalize_skill_list(skills_out)  # Return normalized, deduplicated skill list for the job posting.


def prepare_resumes_dataset(df: Optional[pd.DataFrame] = None) -> pd.DataFrame:  # Clean, enrich, and save resumes CSV.
    """Clean and enrich the labeled resume dataset."""
    ensure_project_dirs()  # Ensure data/processed and other required directories exist.
    resumes = df.copy() if df is not None else load_resumes()  # Copy supplied DataFrame or load default resumes CSV.
    resumes = resumes.dropna(subset=["Resume_str", "Category"]).copy()  # Drop rows missing text or target label.
    resumes["Resume_str"] = resumes["Resume_str"].astype(str).str.strip()  # Ensure resume text is trimmed string type.
    resumes = resumes[resumes["Resume_str"].str.len() > 20]  # Filter out overly short/empty resume entries.
    resumes["clean_text"] = resumes["Resume_str"].map(clean_text)  # Generate normalized text column for TF-IDF.
    resumes = resumes.drop_duplicates(subset=["clean_text"]).reset_index(drop=True)  # Deduplicate by normalized text.

    tech_list: List[str] = []  # Collector for semicolon-joined technical skills per resume.
    soft_list: List[str] = []  # Collector for semicolon-joined soft skills per resume.
    years_list: List[float] = []  # Collector for estimated years of experience per resume.
    edu_levels: List[int] = []  # Collector for ordinal education levels per resume.

    for raw in resumes["Resume_str"]:  # Extract structured attributes from each raw resume string.
        tech, soft = extract_skills(raw)  # Extract technical and soft skills lists.
        tech_list.append("; ".join(tech))  # Serialize technical skills as a semicolon-delimited string.
        soft_list.append("; ".join(soft))  # Serialize soft skills as a semicolon-delimited string.
        years_list.append(extract_years_of_experience(raw))  # Estimate total years of experience from resume text.
        edu_lvl, _ = extract_education_level(raw)  # Extract numeric education level (ignoring label string).
        edu_levels.append(edu_lvl)  # Append extracted education level.

    resumes["extracted_skills"] = tech_list  # Store extracted technical skills column.
    resumes["extracted_soft_skills"] = soft_list  # Store extracted soft skills column.
    resumes["years_experience"] = years_list  # Store estimated years of experience column.
    resumes["education_level"] = edu_levels  # Store ordinal education level column.

    resumes.to_csv(PROCESSED_RESUMES_PATH, index=False)  # Persist processed resumes dataset to CSV.
    return resumes  # Return enriched resumes DataFrame.


def _extract_parenthetical_skill_examples(raw_skills: str) -> List[str]:  # Parse '(e.g., A, B, C)' tool examples safely.
    """Extract clean short tool/skill tokens inside parenthetical '(e.g., ...)' lists."""
    examples: List[str] = []  # Collector for short example tokens.
    seen = set()  # Track lowercase tokens to preserve insertion order cleanly.
    for match in re.finditer(r"\(\s*(?:e\.g\.|such as|including)\s*,?\s*([^)]+)\)", str(raw_skills), re.IGNORECASE):
        for part in match.group(1).split(","):  # Split comma-delimited examples inside parentheses.
            tok = part.strip(" .;-*\t")  # Trim surrounding punctuation/whitespace.
            if not tok or len(tok) < 2 or len(tok) > 30 or len(tok.split()) > 3:  # Reject blanks and sentence-like phrases.
                continue
            low = tok.lower()  # Normalize casing for deduplication.
            if low not in seen and any(ch.isalpha() for ch in tok):  # Keep unique tokens containing letters.
                examples.append(tok)
                seen.add(low)
    return examples


def _parse_kaggle_skill_phrases(raw_skills: object) -> List[str]:  # Split Kaggle title-cased skill phrases cleanly.
    """Extract clean skill phrases and '(e.g., ...)' tool examples from Kaggle skills text."""
    raw = str(raw_skills or "").strip()
    if not raw or raw.lower() == "nan":
        return []
    examples = _extract_parenthetical_skill_examples(raw)
    cleaned = re.sub(r"\([^)]*\)", " ", raw)  # Remove parenthetical notes before boundary splitting.
    parts = re.split(r"[,;]+|(?<=[a-z0-9\)])\s+(?=[A-Z])", cleaned)  # Split commas or lowercase-to-uppercase phrase starts.
    tokens: List[str] = []
    seen = set()
    for part in parts + examples:
        tok = re.sub(r"\s+", " ", part).strip(" .;-*\t")
        if not tok or len(tok) < 2 or len(tok) > 40 or len(tok.split()) > 5:  # Keep concise phrases only.
            continue
        low = tok.lower()
        if low not in seen and any(ch.isalpha() for ch in tok):
            tokens.append(tok)
            seen.add(low)
    return tokens[:12]  # Cap structured tag count per job for clean UI chips and balanced overlap scoring.


def _parse_kaggle_company_tags(profile_raw: object) -> str:  # Extract Sector and Industry from Kaggle Company Profile JSON.
    """Safely extract Sector and Industry metadata from a Company Profile JSON string."""
    if profile_raw is None or (isinstance(profile_raw, float) and pd.isna(profile_raw)):  # Guard missing values.
        return ""
    raw = str(profile_raw).strip()
    if not raw.startswith("{"):  # Skip non-JSON strings safely.
        return ""
    try:
        parsed = json.loads(raw)  # Parse JSON object containing company Sector/Industry.
    except Exception:
        return ""
    tags = [str(parsed.get(k, "")).strip() for k in ("Sector", "Industry") if parsed.get(k)]
    return "; ".join(t for t in tags if t)


def standardize_kaggle_job_descriptions(kaggle_df: pd.DataFrame) -> pd.DataFrame:  # Map 23-column Kaggle JD schema onto unified SmartHire schema.
    """Standardize the Kaggle job_descriptions.csv DataFrame into the unified job corpus schema."""
    df = kaggle_df.copy()
    if "Work Type" in df.columns and "Job Title" in df.columns and "Role" in df.columns:  # Deduplicate repeated templates if raw CSV was supplied.
        df["_wt_norm"] = df["Work Type"].fillna("").astype(str).str.strip()
        df["_jt_norm"] = df["Job Title"].fillna("").astype(str).str.strip()
        df["_role_norm"] = df["Role"].fillna("").astype(str).str.strip()
        df = df.drop_duplicates(subset=["_jt_norm", "_role_norm", "_wt_norm"], keep="first").copy()

    rows = []
    for _, row in df.iterrows():
        job_id = str(row.get("Job Id", "")).strip()
        job_title = str(row.get("Job Title", "") or "").strip()
        role = str(row.get("Role", "") or "").strip() or job_title or "Unknown Role"
        work_type = str(row.get("Work Type", "") or "").strip()
        exp_raw = str(row.get("Experience", "") or "Not Specified").strip()
        raw_skills = str(row.get("skills", "") or "").strip()
        job_desc = str(row.get("Job Description", "") or "").strip()
        resp = str(row.get("Responsibilities", "") or "").strip()
        company = str(row.get("Company", "") or "Confidential").strip()
        loc_city = str(row.get("location", "") or "").strip()
        loc_country = str(row.get("Country", "") or "").strip()
        qual = str(row.get("Qualifications", "") or "").strip()
        salary = str(row.get("Salary Range", "") or "").strip()
        profile_tags = _parse_kaggle_company_tags(row.get("Company Profile"))

        wt_low = work_type.lower()
        if wt_low == "intern":  # Normalize synthetic Kaggle Intern rows to true entry-level title and 0-1 yr range.
            title = role if "intern" in role.lower() else f"{role} Intern"
            exp_level = "Intern"
            years_exp = "0-1"
        elif wt_low in {"part-time", "contract", "temporary"}:  # Tag non-full-time work types visibly in title/experience.
            title = f"{role} ({work_type})"
            exp_level = f"{work_type} ({exp_raw})"
            years_exp = exp_raw
        else:
            title = role
            exp_level = f"Full-Time ({exp_raw})" if work_type else exp_raw
            years_exp = exp_raw

        location = ", ".join(part for part in (loc_city, loc_country) if part) or "Global"
        edu_norm = "Bachelor of Arts (BA)" if qual.upper() == "BA" else qual  # Ensure 'BA' matches Bachelor-level rules.
        kw_parts = [p for p in (job_title, work_type, profile_tags) if p]
        keywords = "; ".join(kw_parts)
        combined_resp = " ".join(p for p in (job_desc, resp) if p).strip()
        if raw_skills:  # Include raw skills phrase inside Responsibilities so TF-IDF preserves every phrase cleanly.
            combined_resp = f"{combined_resp} Required skills: {raw_skills}".strip()

        extracted_tech, _ = extract_skills(f"{title} {job_title} {raw_skills} {combined_resp}")
        clean_skills = list(extracted_tech)
        seen_sk = {s.lower() for s in clean_skills}
        for tok in _parse_kaggle_skill_phrases(raw_skills):
            if tok.lower() not in seen_sk and len(clean_skills) < 12:
                clean_skills.append(tok)
                seen_sk.add(tok.lower())

        rows.append({
            "JobID": f"KJD-{job_id}" if job_id else f"KJD-{len(rows)}",
            "Title": title,
            "ExperienceLevel": exp_level,
            "YearsOfExperience": years_exp,
            "Skills": "; ".join(clean_skills),
            "Responsibilities": combined_resp,
            "Keywords": keywords,
            "Company": company,
            "Location": location,
            "Education": edu_norm,
            "Salary": salary,
            "Source": "Kaggle Job Descriptions",
        })

    return pd.DataFrame(rows)


def prepare_jobs_corpus(save: bool = True) -> pd.DataFrame:  # Standardize, merge, deduplicate, and enrich job listings.
    """Standardize, deduplicate, and enrich the merged job corpus."""
    ensure_project_dirs()  # Ensure interim and processed data directories exist.

    # Prefer building directly from clean Naukri + clean JD (+ Kaggle JD if present); otherwise load master
    try:  # Attempt to construct the unified corpus from source datasets.
        naukri = load_naukri_jobs()  # Load Naukri job postings dataset.
        jd = load_job_descriptions()  # Load curated Job Descriptions dataset.
        naukri.to_csv(INTERIM_DATA_DIR / "naukri_interim.csv", index=False)  # Save interim copy of Naukri data.
        jd.to_csv(INTERIM_DATA_DIR / "job_descriptions_interim.csv", index=False)  # Save interim copy of JD data.

        naukri_std = pd.DataFrame({  # Map Naukri columns onto the unified job schema.
            "JobID": naukri["uniq_id"].astype(str),  # Cast unique job ID to string.
            "Title": naukri["jobtitle"].fillna("Unknown Role").astype(str),  # Fill missing job titles with placeholder.
            "ExperienceLevel": naukri["experience"].fillna("Not Specified").astype(str),  # Standardize experience level text.
            "YearsOfExperience": naukri["experience"].fillna("Not Specified").astype(str),  # Mirror experience string for parsing.
            "Skills": naukri["skills"].fillna("").astype(str),  # Fill missing raw skills with empty string.
            "Responsibilities": naukri["jobdescription"].fillna("").astype(str),  # Use job description as responsibilities text.
            "Keywords": naukri["industry"].fillna("").astype(str),  # Store industry tag as keywords.
            "Company": naukri["company"].fillna("Confidential").astype(str),  # Fill missing company name.
            "Location": naukri["joblocation_address"].fillna("India").astype(str),  # Fill missing location with India.
            "Education": naukri["education"].fillna("").astype(str),  # Fill missing education requirements.
            "Salary": naukri.get("payrate", pd.Series([""] * len(naukri))).fillna("").astype(str),  # Copy payrate if present.
            "Source": "Naukri",  # Tag origin dataset as Naukri.
        })

        tables = [naukri_std]
        if is_kaggle_jd_schema(jd.columns):  # Handle case where primary JD fallback loaded Kaggle schema directly.
            tables.append(standardize_kaggle_job_descriptions(jd))
        else:
            jd_dedup = jd.drop_duplicates(subset=["JobID"], keep="first").copy()  # Deduplicate curated JD rows by JobID.
            jd_std = pd.DataFrame({  # Map curated JD columns onto the unified job schema.
                "JobID": jd_dedup["JobID"].astype(str),  # Cast JD JobID to string.
                "Title": jd_dedup["Title"].fillna("Unknown Role").astype(str),  # Fill missing titles.
                "ExperienceLevel": jd_dedup["ExperienceLevel"].fillna("Not Specified").astype(str),  # Fill missing experience level.
                "YearsOfExperience": jd_dedup["YearsOfExperience"].fillna("Not Specified").astype(str),  # Fill missing experience range.
                "Skills": jd_dedup["Skills"].fillna("").astype(str),  # Fill missing structured skills.
                "Responsibilities": jd_dedup["Responsibilities"].fillna("").astype(str),  # Fill missing responsibilities.
                "Keywords": jd_dedup["Keywords"].fillna("").astype(str),  # Fill missing keywords.
                "Company": "Curated JD Benchmark",  # Assign synthetic company label for benchmark JDs.
                "Location": "Flexible / Pan-India",  # Assign default location for benchmark JDs.
                "Education": "Bachelor's / Graduate",  # Assign default education label for benchmark JDs.
                "Salary": "",  # Leave salary blank because curated JD dataset lacks pay data.
                "Source": "Job Description Dataset",  # Tag origin dataset as Job Description Dataset.
            })
            tables.append(jd_std)

        kaggle_jd = load_kaggle_job_descriptions()  # Load integrated Kaggle job descriptions CSV when present.
        if kaggle_jd is not None and not kaggle_jd.empty and not is_kaggle_jd_schema(jd.columns):
            kaggle_jd.to_csv(INTERIM_DATA_DIR / "kaggle_job_descriptions_interim.csv", index=False)
            tables.append(standardize_kaggle_job_descriptions(kaggle_jd))

        jobs = pd.concat(tables, ignore_index=True)  # Vertically concatenate standardized job tables.
    except FileNotFoundError:  # Fall back to pre-merged master corpus when raw pair is unavailable.
        jobs = load_master_jobs().copy()  # Load merged master jobs CSV into a mutable copy.
        if "Salary" not in jobs.columns:  # Ensure Salary column exists in unified schema.
            jobs["Salary"] = ""  # Add empty Salary column if absent.

    jobs = jobs.drop_duplicates(subset=["JobID"], keep="first").reset_index(drop=True)  # Deduplicate combined jobs by JobID.
    for col in ["Title", "ExperienceLevel", "YearsOfExperience", "Skills", "Responsibilities", "Keywords", "Company", "Location", "Education", "Source"]:  # Normalize core text columns.
        jobs[col] = jobs[col].fillna("").astype(str)  # Replace NaNs with empty strings and enforce string dtype.

    # Parse structured experience bounds
    exp_parsed = jobs["YearsOfExperience"].map(parse_experience_range)  # Parse each row into (min, max, mid) tuple.
    jobs["exp_min_years"] = [p[0] for p in exp_parsed]  # Store minimum required years column.
    jobs["exp_max_years"] = [p[1] for p in exp_parsed]  # Store maximum required years column.
    jobs["exp_mid_years"] = [p[2] for p in exp_parsed]  # Store midpoint required years column.

    # Parse ordinal education requirement
    jobs["education_level"] = [  # Compute ordinal education level for every job listing.
        extract_education_level(f"{edu} {resp}")[0]  # Extract numeric education level from Education + Responsibilities.
        for edu, resp in zip(jobs["Education"], jobs["Responsibilities"])  # Iterate row-wise over paired columns.
    ]

    # Extract granular skills & clean combined text for TF-IDF / clustering
    extracted_skills_col: List[str] = []  # Collector for semicolon-joined extracted job skills.
    domain_hints: List[str] = []  # Collector for keyword-inferred job domain categories.
    clean_job_texts: List[str] = []  # Collector for normalized combined text used by TF-IDF.

    for title, skills, resp, kw in zip(  # Iterate over key text fields of each job row.
        jobs["Title"], jobs["Skills"], jobs["Responsibilities"], jobs["Keywords"]  # Pair title, skills, description, and keywords.
    ):
        skill_list = _extract_job_skill_list(title, skills, resp, kw)  # Extract granular deduplicated skill list.
        extracted_skills_col.append("; ".join(skill_list))  # Serialize skill list with semicolons.
        domain_hints.append(infer_job_domain(title, kw, skills))  # Infer domain category via keyword scoring.
        # Repeat title twice to emphasize role title in vector space representation
        raw_combo = f"{title} {title} {skills} {kw} {resp}"  # Build weighted combined text with duplicated title.
        clean_job_texts.append(clean_text(raw_combo))  # Clean and store combined text for vectorization.

    jobs["extracted_skills"] = extracted_skills_col  # Attach extracted skills column to jobs DataFrame.
    jobs["domain_hint"] = domain_hints  # Attach inferred domain category column.
    jobs["clean_text"] = clean_job_texts  # Attach cleaned TF-IDF text column.

    if save:  # Optionally persist interim and processed job corpus CSVs.
        jobs.to_csv(INTERIM_DATA_DIR / "combined_jobs_interim.csv", index=False)  # Write interim snapshot CSV.
        jobs.to_csv(PROCESSED_JOBS_PATH, index=False)  # Write final processed jobs corpus CSV.

    return jobs  # Return the enriched jobs corpus DataFrame.


if __name__ == "__main__":  # Allow standalone CLI import of raw Kaggle job_descriptions.csv.
    parser = argparse.ArgumentParser(description="Preprocess SmartHire datasets or import Kaggle job_descriptions.csv.")
    parser.add_argument("--import-kaggle", type=Path, help="Path to raw Kaggle job_descriptions.csv to deduplicate into data/raw/.")
    args = parser.parse_args()
    if args.import_kaggle:
        curated = curate_kaggle_job_descriptions(args.import_kaggle)
        print(f"Curated {len(curated)} unique Kaggle job rows into data/raw/kaggle_job_descriptions.csv")
