"""Dataset loading helpers for resumes and job corpora."""

import csv  # Import csv for memory-safe streaming deduplication of large raw CSV files.
from pathlib import Path  # Import Path for filesystem path checks and pandas reading.
from typing import Dict, Iterable, Optional, Tuple  # Import typing helpers for candidate lists and optional paths.

import pandas as pd  # Import pandas for loading CSV datasets into DataFrames.

from src.config import (  # Import ordered candidate path lists from central configuration.
    KAGGLE_JD_CURATED_PATH,  # Output path for curated deduplicated Kaggle job descriptions CSV.
    MASTER_JOBS_CANDIDATES,  # Candidate locations for the pre-merged jobs corpus CSV.
    RAW_JD_CANDIDATES,  # Candidate locations for the structured job descriptions CSV.
    RAW_KAGGLE_JD_CANDIDATES,  # Candidate locations for the Kaggle job_descriptions.csv dataset.
    RAW_NAUKRI_CANDIDATES,  # Candidate locations for the Naukri job sample CSV.
    RAW_RESUMES_CANDIDATES,  # Candidate locations for the labeled resume CSV.
)


def _resolve_existing_path(candidates: Iterable[Path]) -> Optional[Path]:  # Return the first existing path from candidates.
    for path in candidates:  # Check each candidate path in priority order.
        if path.exists():  # Test whether the file exists on disk.
            return path  # Return the first matching existing path immediately.
    return None  # Return None when none of the candidate files exist.


def load_resumes(path: Optional[Path] = None) -> pd.DataFrame:  # Define loader for the labeled resume CSV dataset.
    """Load the labeled resume dataset."""
    resolved = path or _resolve_existing_path(RAW_RESUMES_CANDIDATES)  # Use explicit path if provided, else search defaults.
    if resolved is None:  # Fail loudly if no resume dataset file can be located.
        raise FileNotFoundError(  # Raise FileNotFoundError with expected search locations.
            "Resume dataset not found in data/raw/ or project root."  # Describe where the resume CSV should be placed.
        )
    return pd.read_csv(resolved)  # Read the resolved resume CSV into a pandas DataFrame.


def load_naukri_jobs(path: Optional[Path] = None) -> pd.DataFrame:  # Define loader for the Naukri job listings CSV.
    """Load the Naukri job listings dataset."""
    resolved = path or _resolve_existing_path(RAW_NAUKRI_CANDIDATES)  # Use explicit path if given, else resolve default candidates.
    if resolved is None:  # Guard against missing Naukri dataset file.
        raise FileNotFoundError(  # Raise FileNotFoundError when no candidate exists.
            "Naukri dataset not found in data/raw/ or project root."  # Explain where the Naukri CSV is expected.
        )
    return pd.read_csv(resolved)  # Load and return the Naukri CSV as a DataFrame.


def load_job_descriptions(path: Optional[Path] = None) -> pd.DataFrame:  # Define loader for the structured job descriptions CSV.
    """Load the structured job descriptions dataset."""
    resolved = path or _resolve_existing_path(RAW_JD_CANDIDATES)  # Use provided path or locate first existing default path.
    if resolved is None:  # Check if no job descriptions CSV was found.
        raise FileNotFoundError(  # Raise FileNotFoundError for missing input data.
            "Job descriptions dataset not found in data/raw/ or project root."  # State expected directories for the file.
        )
    return pd.read_csv(resolved)  # Read and return the job descriptions CSV DataFrame.


def _kaggle_exp_rank(exp_text: str) -> Tuple[int, int]:  # Parse 'X to Y Years' into a sortable tuple preferring low-experience rows.
    parts = [int(tok) for tok in str(exp_text).split() if tok.isdigit()]  # Extract integer tokens from experience range string.
    if len(parts) >= 2:  # Return (min_years, max_years) when two numeric bounds are found.
        return parts[0], parts[1]
    if len(parts) == 1:  # Return single numeric bound paired with itself when only one number exists.
        return parts[0], parts[0]
    return 99, 99  # Sort unparseable or missing experience values last.


def is_kaggle_jd_schema(columns: Iterable[str]) -> bool:  # Detect the 23-column Kaggle job_descriptions.csv schema.
    """Return True when columns match the raw Kaggle job_descriptions.csv schema."""
    col_set = set(columns)  # Convert column names to a set for O(1) membership checks.
    return {"Job Id", "Job Title", "Role", "Work Type"}.issubset(col_set)  # Check required Kaggle schema markers.


def stream_deduplicate_kaggle_jd(csv_path: Path) -> pd.DataFrame:  # Stream-read and deduplicate large Kaggle job_descriptions.csv files.
    """Stream-read Kaggle job_descriptions.csv keeping one representative row per (Job Title, Role, Work Type)."""
    selected: Dict[Tuple[str, str, str], Dict[str, str]] = {}  # Map (title, role, work_type) to best representative row dict.
    with open(csv_path, "r", encoding="utf-8", errors="replace", newline="") as fh:  # Open CSV safely without loading 1.7GB into RAM.
        reader = csv.DictReader(fh)  # Stream CSV rows as header-keyed dictionaries.
        if not reader.fieldnames or not is_kaggle_jd_schema(reader.fieldnames):  # Validate expected Kaggle header columns.
            raise ValueError(f"Unsupported Kaggle job descriptions schema in {csv_path}")  # Fail loudly on incompatible CSV headers.
        for row in reader:  # Iterate over every row in the CSV stream.
            job_title = (row.get("Job Title") or "").strip()  # Extract broad job title.
            role = (row.get("Role") or "").strip()  # Extract specific role title.
            work_type = (row.get("Work Type") or "").strip()  # Extract employment work type.
            if not (job_title or role) or not (row.get("Job Description") or row.get("Responsibilities")):  # Skip empty/corrupt rows.
                continue
            key = (job_title, role, work_type)  # Build deduplication key across role template and work type.
            if key not in selected:  # Record first encountered row for each unique key.
                selected[key] = row
            elif work_type.lower() == "intern":  # For Intern rows, prefer representatives with lower raw experience bounds.
                if _kaggle_exp_rank(row.get("Experience", "")) < _kaggle_exp_rank(selected[key].get("Experience", "")):
                    selected[key] = row
    return pd.DataFrame(list(selected.values()))  # Convert deduplicated rows into a compact pandas DataFrame.


def curate_kaggle_job_descriptions(  # Import and save a deduplicated Kaggle job descriptions CSV inside data/raw.
    source_csv: Path,  # Source path to raw Kaggle job_descriptions.csv.
    dest_csv: Optional[Path] = None,  # Destination path inside data/raw (defaults to KAGGLE_JD_CURATED_PATH).
) -> pd.DataFrame:  # Return the curated DataFrame that was persisted.
    """Deduplicate raw Kaggle job_descriptions.csv and persist a compact copy in data/raw/."""
    out_path = dest_csv or KAGGLE_JD_CURATED_PATH  # Resolve output path.
    out_path.parent.mkdir(parents=True, exist_ok=True)  # Ensure data/raw directory exists.
    df = stream_deduplicate_kaggle_jd(Path(source_csv))  # Stream-deduplicate source CSV cleanly.
    df.to_csv(out_path, index=False)  # Write compact curated CSV to workspace.
    return df  # Return curated DataFrame.


def load_kaggle_job_descriptions(path: Optional[Path] = None) -> Optional[pd.DataFrame]:  # Load curated or raw Kaggle JD dataset if present.
    """Load the Kaggle job descriptions dataset (deduplicating large raw files on the fly)."""
    resolved = path or _resolve_existing_path(RAW_KAGGLE_JD_CANDIDATES)  # Use explicit path or resolve configured Kaggle JD candidates.
    if resolved is None:  # Return None gracefully when no Kaggle JD file has been added yet.
        return None
    if resolved.stat().st_size > 50 * 1024 * 1024:  # Stream-deduplicate large (>50MB) raw files instead of loading 1.6M rows into RAM.
        return stream_deduplicate_kaggle_jd(resolved)
    df = pd.read_csv(resolved)  # Read compact curated CSV directly.
    return df if is_kaggle_jd_schema(df.columns) else None  # Guard against non-Kaggle schema files.


def load_master_jobs(path: Optional[Path] = None) -> pd.DataFrame:  # Define loader for the merged master job corpus CSV.
    """Load the merged job corpus if available."""
    resolved = path or _resolve_existing_path(MASTER_JOBS_CANDIDATES)  # Use explicit path or search merged-corpus candidates.
    if resolved is None:  # Guard when no merged job corpus file exists.
        raise FileNotFoundError(  # Raise FileNotFoundError describing searched paths.
            "Merged job corpus not found in data/processed/, data/interim/, or project root."  # List expected locations.
        )
    return pd.read_csv(resolved)  # Load and return the merged job corpus DataFrame.
