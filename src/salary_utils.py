"""Real-time dataset-backed salary parsing and role benchmark utilities for SmartHire.

Computes all salary ranges strictly from disclosed postings inside the project's
real job corpus (Naukri INR postings + Kaggle Global USD postings). Zero hardcoded
or fabricated salary estimates.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

_USD_RANGE_RE = re.compile(
    r"\$\s*(\d{1,4}(?:\.\d+)?)\s*(k)?\s*(?:-|–|—|to)\s*\$?\s*(\d{1,4}(?:\.\d+)?)\s*(k)?",
    re.IGNORECASE,
)
_INR_RANGE_RE = re.compile(
    r"(\d[\d,]{3,10})\s*(?:-|–|—|to)\s*(\d[\d,]{3,10})",
)
_NOT_DISCLOSED_RE = re.compile(
    r"(?:not\s+disclosed|not\s+mentioned|as\s+per\s+industry|negotiable|^n/?a$|^none$|^nil$|^$)",
    re.IGNORECASE,
)
_ROLE_STOP_TOKENS = {
    "and", "or", "for", "the", "of", "in", "to", "with", "a", "an", "&", "/", "-",
    "systems", "system", "development", "engineering", "management", "delivery", "operations",
}

# Map human-readable best-fit role labels to clean title search keywords for salary lookup
_ROLE_LABEL_KEYWORDS: Dict[str, List[str]] = {
    "Embedded & QA Systems Testing": ["embedded", "test engineer", "testing engineer", "qa", "quality assurance", "v&v", "autosar"],
    "QA & Software Testing": ["qa", "quality assurance", "test engineer", "testing engineer", "tester", "selenium"],
    "Data Science & ML Engineering": ["data scientist", "machine learning", "ml engineer", "ai engineer", "nlp", "deep learning"],
    "Data Analytics & BI": ["data analyst", "business analyst", "bi analyst", "power bi", "tableau", "analytics"],
    "Data Engineering": ["data engineer", "etl", "big data", "spark", "pyspark", "snowflake"],
    "DevOps & Cloud Engineering": ["devops", "cloud engineer", "sre", "kubernetes", "aws"],
    "Frontend Web Development": ["frontend", "front end", "react", "angular", "vue", "ui developer"],
    "Full-Stack / Web Development": ["web developer", "full stack", "fullstack", "mern", "react"],
    "Backend / Full-Stack Development": ["java developer", "python developer", "backend", "software developer", "software engineer"],
    "Mobile App Development": ["android", "ios", "flutter", "react native", "mobile developer"],
    "Cybersecurity & Network Engineering": ["security", "cyber", "network engineer", "soc"],
    "HR & Talent Acquisition": ["hr", "recruiter", "talent acquisition", "human resource", "payroll"],
    "Finance & Accounting": ["accountant", "accounting", "finance", "auditor", "tax", "chartered accountant"],
    "Digital Marketing & Content": ["digital marketing", "seo", "sem", "content writer", "social media"],
    "Sales & Business Development": ["sales", "business development", "bde", "bdm", "account manager"],
    "UI/UX & Graphic Design": ["ui/ux", "ux designer", "ui designer", "graphic designer"],
    "Project & Delivery Management": ["project manager", "program manager", "scrum master", "delivery manager"],
}


def format_inr_lpa(amount_inr: float) -> str:
    """Format annual INR amount into compact Lakhs Per Annum (e.g. ₹4.5L)."""
    lpa = amount_inr / 100000.0
    if lpa >= 100.0:
        return f"₹{lpa / 100.0:.2f}Cr"
    return f"₹{lpa:.1f}L"


def format_usd_k(amount_usd: float) -> str:
    """Format annual USD amount into compact thousands (e.g. $82K)."""
    return f"${round(amount_usd / 1000.0)}K"


def parse_salary_value(raw_salary: Any, source: str = "") -> Dict[str, Any]:
    """Parse a raw job salary string into structured (currency, min, max, mid, display)."""
    raw = "" if raw_salary is None or (isinstance(raw_salary, float) and pd.isna(raw_salary)) else str(raw_salary).strip()
    if not raw or _NOT_DISCLOSED_RE.search(raw):
        return {"disclosed": False, "currency": "", "min": 0.0, "max": 0.0, "mid": 0.0, "display": "Not Disclosed"}

    # USD range (e.g. "$57K-$96K")
    um = _USD_RANGE_RE.search(raw)
    if um:
        lo = float(um.group(1))
        hi = float(um.group(3))
        if um.group(2) or um.group(4) or hi < 1000:
            if um.group(2) or hi < 1000:
                lo *= 1000.0
            if um.group(4) or hi < 1000:
                hi *= 1000.0
        if 10000 <= lo <= hi <= 500000:
            mid = (lo + hi) / 2.0
            return {
                "disclosed": True,
                "currency": "USD",
                "min": lo,
                "max": hi,
                "mid": mid,
                "display": f"{format_usd_k(lo)} – {format_usd_k(hi)} / yr",
            }

    # INR annual range (e.g. "3,00,000 - 6,50,000 P.A")
    im = _INR_RANGE_RE.search(raw)
    if im or "naukri" in str(source).lower():
        if im:
            lo = float(im.group(1).replace(",", ""))
            hi = float(im.group(2).replace(",", ""))
            # Guard plausible annual INR range (₹60K to ₹2Cr P.A.)
            if 60000 <= lo <= hi <= 20000000:
                mid = (lo + hi) / 2.0
                return {
                    "disclosed": True,
                    "currency": "INR",
                    "min": lo,
                    "max": hi,
                    "mid": mid,
                    "display": f"{format_inr_lpa(lo)} – {format_inr_lpa(hi)} / yr",
                }

    return {"disclosed": False, "currency": "", "min": 0.0, "max": 0.0, "mid": 0.0, "display": "Not Disclosed"}


def format_salary_display(raw_salary: Any, source: str = "") -> str:
    """Return clean display string for a single job row's salary."""
    return parse_salary_value(raw_salary, source=source)["display"]


def _build_role_mask(titles: pd.Series, role_query: str) -> np.ndarray:
    """Match job titles relevant to a target role label or free-text role query."""
    q = (role_query or "").strip()
    if not q:
        return np.ones(len(titles), dtype=bool)
    kws = _ROLE_LABEL_KEYWORDS.get(q)
    if not kws:
        tokens = [t.lower() for t in re.split(r"[\s,]+", q) if len(t) >= 2 and t.lower() not in _ROLE_STOP_TOKENS]
        kws = [q.lower()] + tokens if len(tokens) > 1 else [q.lower()]
    pattern = "|".join(re.escape(k) for k in kws if k)
    if not pattern:
        return np.ones(len(titles), dtype=bool)
    return titles.str.contains(pattern, case=False, na=False, regex=True).to_numpy(dtype=bool)


def _summarize_currency(vals_min: List[float], vals_mid: List[float], vals_max: List[float], currency: str) -> Optional[Dict[str, Any]]:
    if not vals_mid:
        return None
    p25 = float(np.percentile(vals_min, 25))
    med = float(np.median(vals_mid))
    p75 = float(np.percentile(vals_max, 75))
    if currency == "INR":
        fmt_range = f"{format_inr_lpa(p25)} – {format_inr_lpa(p75)} / yr"
        fmt_med = f"{format_inr_lpa(med)} / yr"
    else:
        fmt_range = f"{format_usd_k(p25)} – {format_usd_k(p75)} / yr"
        fmt_med = f"{format_usd_k(med)} / yr"
    return {
        "currency": currency,
        "sample_count": len(vals_mid),
        "p25": round(p25, 0),
        "median": round(med, 0),
        "p75": round(p75, 0),
        "range_display": fmt_range,
        "median_display": fmt_med,
    }


def compute_role_salary_benchmark(
    jobs_df: pd.DataFrame,
    role_query: str = "",
    exp_years: Optional[float] = None,
    parsed_cache: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute real-time INR (India) and USD (Global) salary ranges strictly from jobs_df."""
    if jobs_df is None or jobs_df.empty or "Salary" not in jobs_df.columns:
        return {"role": role_query, "exp_scope": "All Experience", "inr": None, "usd": None, "total_disclosed": 0}

    titles = jobs_df["Title"].astype(str)
    role_mask = _build_role_mask(titles, role_query)
    subset = jobs_df[role_mask]
    exp_scope = "All Experience"

    # Prefer postings overlapping candidate's experience band when enough disclosed salaries exist
    if exp_years is not None and not subset.empty and "exp_min_years" in subset.columns and "exp_max_years" in subset.columns:
        ey = max(0.0, float(exp_years))
        lo_band = max(0.0, ey - 2.0)
        hi_band = ey + 2.5
        exp_min = pd.to_numeric(subset["exp_min_years"], errors="coerce").fillna(0.0)
        exp_max = pd.to_numeric(subset["exp_max_years"], errors="coerce").fillna(2.0)
        exp_mask = (exp_max >= lo_band) & (exp_min <= hi_band)
        exp_sub = subset[exp_mask]
        if len(exp_sub) >= 15:
            # Verify there are at least 5 disclosed salaries inside the experience slice
            tmp_sal = exp_sub["Salary"].fillna("").astype(str)
            tmp_cnt = int((tmp_sal.str.len() > 2).sum())
            if tmp_cnt >= 5:
                subset = exp_sub
                exp_scope = f"{max(0.0, ey - 1.5):.0f}–{ey + 2.0:.0f} yrs"

    inr_min: List[float] = []
    inr_mid: List[float] = []
    inr_max: List[float] = []
    usd_min: List[float] = []
    usd_mid: List[float] = []
    usd_max: List[float] = []

    sal_series = subset["Salary"].fillna("").astype(str)
    src_series = subset["Source"].fillna("").astype(str) if "Source" in subset.columns else pd.Series([""] * len(subset))
    for raw_sal, src in zip(sal_series, src_series):
        if not raw_sal or len(raw_sal) < 3:
            continue
        parsed = parse_salary_value(raw_sal, source=src)
        if not parsed["disclosed"]:
            continue
        if parsed["currency"] == "INR":
            inr_min.append(parsed["min"])
            inr_mid.append(parsed["mid"])
            inr_max.append(parsed["max"])
        elif parsed["currency"] == "USD":
            usd_min.append(parsed["min"])
            usd_mid.append(parsed["mid"])
            usd_max.append(parsed["max"])

    # If the filtered experience slice yielded <3 disclosed INR salaries, widen to all experience levels for this role
    if exp_scope != "All Experience" and len(inr_mid) < 3 and len(usd_mid) < 3:
        return compute_role_salary_benchmark(jobs_df, role_query=role_query, exp_years=None)

    inr_stats = _summarize_currency(inr_min, inr_mid, inr_max, "INR")
    usd_stats = _summarize_currency(usd_min, usd_mid, usd_max, "USD")

    return {
        "role": role_query or "All Roles",
        "exp_scope": exp_scope,
        "inr": inr_stats,
        "usd": usd_stats,
        "total_disclosed": len(inr_mid) + len(usd_mid),
    }
