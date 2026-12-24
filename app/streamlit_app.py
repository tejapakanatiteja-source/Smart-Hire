"""SmartHire — Classical ML Career & Job Matching Portal (Light Violet/Slate Theme, No Login Gate)."""

import hashlib
import html
import json
from pathlib import Path
import sys
import time

# Ensure project root is on sys.path when executed via `streamlit run app/streamlit_app.py`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import altair as alt
import pandas as pd
import streamlit as st

from src.config import FIGURES_DIR, METRICS_SUMMARY_PATH, resolve_jobs_corpus_path
from src.features.match_features import compute_skill_overlap, normalize_skill_list
from src.parsing.resume_parser import extract_resume_text, validate_resume_document
from src.realtime_engine import SmartHireRealtimeEngine
from src.skill_guide import SKILL_LEARNING_GUIDE, clean_family_label, lookup_learning_guide

NAV_PAGES = [
    "Dashboard",
    "Resume Analyzer",
    "Job Recommendations",
    "Skill Gap Analysis",
    "Learning Roadmap",
    "Model Information",
]

NAV_DISPLAY_LABELS = {
    "Dashboard": "Home",
    "Resume Analyzer": "Resume Analyzer",
    "Job Recommendations": "Find Jobs",
    "Skill Gap Analysis": "Skill Gap Analysis",
    "Learning Roadmap": "Roadmap",
    "Model Information": "About",
}

SAMPLE_RESUMES = {
    "ML / Data Science Intern (Fresher)": (
        "Aarav Mehta | +91-9876543210 | aarav.mehta@example.edu\n"
        "OBJECTIVE\n"
        "Final-year Computer Science student seeking a Machine Learning or Data Science Internship.\n"
        "TECHNICAL SKILLS\n"
        "Python, SQL, Pandas, NumPy, Scikit-learn, Machine Learning, Data Analysis, Data Cleaning, "
        "Data Visualization, Git, GitHub, Streamlit, Classification, Regression.\n"
        "ACADEMIC PROJECTS\n"
        "Student Placement Predictor — Built a TF-IDF and Logistic Regression classifier in Python "
        "achieving 89% accuracy on 1,200 student records; deployed interactive Streamlit dashboard.\n"
        "EDUCATION\n"
        "B.Tech in Computer Science & Engineering (2023 - 2027).\n"
        "SOFT SKILLS: Communication, Problem Solving, Analytical Thinking, Teamwork."
    ),
    "Data Science / IT Graduate (1 yr)": (
        "Ananya Iyer | +91-9820145678 | ananya.iyer@example.edu\n"
        "SUMMARY\n"
        "Information Technology and Data Science graduate with 1 year internship experience building machine learning "
        "models, SQL data pipelines, and interactive analytics dashboards.\n"
        "TECHNICAL SKILLS\n"
        "Python, SQL, Pandas, NumPy, Scikit-learn, Machine Learning, Data Analysis, Data Cleaning, "
        "Data Visualization, Power BI, Git, GitHub, Flask, Streamlit, Classification, Regression.\n"
        "EXPERIENCE\n"
        "Data Analyst Intern — Automated ETL reporting in Python and SQL, reduced manual Excel reporting by 40%, "
        "and deployed a customer churn prediction web app.\n"
        "EDUCATION\n"
        "B.Tech in Information Technology & Computer Science.\n"
        "SOFT SKILLS: Communication, Problem Solving, Analytical Thinking, Teamwork."
    ),
    "Software / Java Backend Developer (3 yrs)": (
        "Rohan Kulkarni | +91-9911223344 | rohan.kulkarni@example.edu\n"
        "SUMMARY\n"
        "Information Technology Software Engineer with 3 years of experience designing backend web services, "
        "database schemas, and cloud-hosted enterprise applications.\n"
        "TECHNICAL SKILLS\n"
        "Java, Spring Boot, REST API, SQL, MySQL, MongoDB, Microservices, Docker, Git, Unit Testing, "
        "Linux, Agile, Scrum, AWS, HTML, CSS, JavaScript.\n"
        "EXPERIENCE\n"
        "Software Developer — Built high-throughput Java Spring Boot APIs, optimized SQL queries, and maintained CI/CD pipelines.\n"
        "EDUCATION\n"
        "B.E. in Information Technology.\n"
        "SOFT SKILLS: Teamwork, Leadership, Collaboration."
    ),
    "HR & Talent Acquisition Specialist (4 yrs)": (
        "Neha Kapoor | +91-9765432109 | neha.kapoor@example.edu\n"
        "SUMMARY\n"
        "HR Specialist with 4+ years experience in end-to-end Recruitment, Talent Acquisition, Onboarding, "
        "Payroll, HRIS, Employee Relations, and Performance Management.\n"
        "SKILLS\n"
        "Recruitment, Talent Acquisition, Onboarding, Payroll, HRIS, Employee Relations, Excel, "
        "Communication, Negotiation, Stakeholder Management.\n"
        "EDUCATION\n"
        "MBA in Human Resources Management."
    ),
}

PIPELINE_STEPS = [
    ("01", "📄", "Reading Resume", "Extracting skills & background"),
    ("02", "🧭", "Career Track", "Identifying best-fit domain"),
    ("03", "🧩", "Role Grouping", "Matching career families"),
    ("04", "🔍", "Finding Roles", "Ranking internships & jobs"),
    ("05", "⚡", "Fit & Skill Plan", "Building readiness report"),
]

ROLE_SCOPE_OPTIONS = [
    "Auto (Detect from Resume / CV)",
    "Internships & Entry-Level (0–1 yr)",
    "Intern / Trainee Roles Only",
    "Mid / Senior Roles (3+ yrs)",
    "All Experience Levels",
]

_UPPER_ROLE_TOKENS = {"hr", "ui/ux", "ai", "ml", "qa", "sql", "bi", "seo", "sem", "erp", "sap", "crm", "sdet", "it", "nlp", "api", "ios", "aws", "gcp"}

_PAGE_ICON_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'>"
    "<defs><linearGradient id='g' x1='0' y1='0' x2='1' y2='1'>"
    "<stop offset='0%' stop-color='#6366F1'/><stop offset='100%' stop-color='#7C3AED'/>"
    "</linearGradient></defs>"
    "<rect width='32' height='32' rx='9' fill='url(#g)'/>"
    "<path d='M16 7L18.4 13.6L25 16L18.4 18.4L16 25L13.6 18.4L7 16L13.6 13.6L16 7Z' fill='#FFFFFF'/>"
    "</svg>"
)


def _lookup_learning_guide(skill: str) -> tuple[str, str]:
    """Compatibility wrapper forwarding to shared src.skill_guide.lookup_learning_guide."""
    return lookup_learning_guide(skill)


def _clean_family_label(label: str) -> str:
    """Compatibility wrapper forwarding to shared src.skill_guide.clean_family_label."""
    return clean_family_label(label)


def _format_role_title(raw_query: str) -> str:
    """Format a user role query for display without mangling acronyms like HR, UI/UX, or DevOps."""
    special = {
        "devops": "DevOps", "mlops": "MLOps", "ai/ml": "AI/ML", "ui/ux": "UI/UX",
        "ci/cd": "CI/CD", "node.js": "Node.js", "fastapi": "FastAPI",
        "postgresql": "PostgreSQL", "mysql": "MySQL", "mongodb": "MongoDB",
        "pytorch": "PyTorch", "tensorflow": "TensorFlow", "javascript": "JavaScript",
        "typescript": "TypeScript", "fullstack": "Full Stack",
    }
    parts = []
    for tok in raw_query.strip().split():
        low = tok.lower()
        if low in special:
            parts.append(special[low])
        elif low in _UPPER_ROLE_TOKENS:
            parts.append(low.upper())
        else:
            parts.append(tok.capitalize())
    return " ".join(parts) if parts else raw_query.strip()


def _format_category_display(raw: str) -> str:
    s = str(raw or "").strip()
    if not s:
        return "General"
    if s == s.upper() and "-" in s:
        return " ".join(w if len(w) <= 2 else w.capitalize() for w in s.split("-"))
    return s


def _inject_custom_css() -> None:
    """Inject crisp Light Slate (#F8FAFC / #FFFFFF) + Violet (#7C3AED) + Navy (#0F172A) CSS."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

        @keyframes pulseViolet {
            0%, 100% { box-shadow: 0 0 0 0 rgba(124, 58, 237, 0.35); }
            50% { box-shadow: 0 0 0 8px rgba(124, 58, 237, 0); }
        }
        @keyframes shimmerMove {
            0% { background-position: -200% 0; }
            100% { background-position: 200% 0; }
        }
        @keyframes spinDot {
            to { transform: rotate(360deg); }
        }
        @keyframes shGridDrift {
            0% { transform: translate3d(0, 0, 0); }
            100% { transform: translate3d(40px, 40px, 0); }
        }
        @keyframes shAuroraFloat {
            0% { transform: translate3d(0, 0, 0) scale(1); opacity: 0.55; }
            50% { transform: translate3d(60px, 45px, 0) scale(1.1); opacity: 0.8; }
            100% { transform: translate3d(-40px, 80px, 0) scale(0.96); opacity: 0.5; }
        }
        @keyframes shFadeUp {
            0% { opacity: 0; transform: translate3d(0, 14px, 0); }
            100% { opacity: 1; transform: translate3d(0, 0, 0); }
        }
        @keyframes shFadeDown {
            0% { opacity: 0; transform: translate3d(0, -10px, 0); }
            100% { opacity: 1; transform: translate3d(0, 0, 0); }
        }
        @keyframes shHeroReveal {
            0% { opacity: 0; transform: translate3d(0, 18px, 0) scale(0.985); }
            100% { opacity: 1; transform: translate3d(0, 0, 0) scale(1); }
        }
        @keyframes shBrandPulse {
            0%, 100% { box-shadow: 0 6px 14px -4px rgba(124, 58, 237, 0.55), 0 0 0 0 rgba(139, 92, 246, 0.35); }
            50% { box-shadow: 0 8px 22px -2px rgba(139, 92, 246, 0.8), 0 0 0 7px rgba(139, 92, 246, 0); }
        }
        @keyframes shSparkleTwinkle {
            0%, 100% { opacity: 0.65; transform: scale(1) rotate(0deg); }
            50% { opacity: 1; transform: scale(1.22) rotate(18deg); }
        }
        @keyframes shGradientFlow {
            0% { background-position: 0% 50%; }
            50% { background-position: 100% 50%; }
            100% { background-position: 0% 50%; }
        }
        @keyframes shDividerGlow {
            0% { background-position: -120% 0; }
            100% { background-position: 220% 0; }
        }
        @keyframes shPillFloat {
            0%, 100% { transform: translateY(0); }
            50% { transform: translateY(-2.5px); }
        }
        @keyframes shSheenSweep {
            0% { transform: translateX(-140%) skewX(-20deg); }
            100% { transform: translateX(260%) skewX(-20deg); }
        }
        @keyframes shIconFloat {
            0%, 100% { transform: translateY(0); }
            50% { transform: translateY(-4px); }
        }

        html, body, .stApp {
            background-color: #000000 !important;
            color: #f8fafc !important;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
            overflow-x: hidden;
        }
        .stApp::before {
            content: "";
            position: fixed;
            inset: -12%;
            z-index: 0;
            pointer-events: none;
            background:
                radial-gradient(circle at 18% 20%, rgba(124, 58, 237, 0.34) 0%, rgba(124, 58, 237, 0) 40%),
                radial-gradient(circle at 82% 78%, rgba(79, 70, 229, 0.28) 0%, rgba(79, 70, 229, 0) 42%),
                radial-gradient(circle at 68% 22%, rgba(16, 185, 129, 0.16) 0%, rgba(16, 185, 129, 0) 36%);
            filter: blur(42px);
            animation: shAuroraFloat 18s ease-in-out infinite alternate;
        }
        .stApp::after {
            content: "";
            position: fixed;
            inset: -40px;
            z-index: 0;
            pointer-events: none;
            background-image:
                linear-gradient(to right, rgba(255, 255, 255, 0.045) 1px, transparent 1px),
                linear-gradient(to bottom, rgba(255, 255, 255, 0.045) 1px, transparent 1px);
            background-size: 40px 40px;
            mask-image: radial-gradient(ellipse 85% 75% at 50% 35%, #000 35%, transparent 100%);
            -webkit-mask-image: radial-gradient(ellipse 85% 75% at 50% 35%, #000 35%, transparent 100%);
            animation: shGridDrift 22s linear infinite;
        }
        .stApp > div,
        .block-container {
            position: relative;
            z-index: 1;
        }
        .sh-page-header {
            background-color: rgba(8, 8, 12, 0.58) !important;
            backdrop-filter: blur(10px) !important;
        }
        @media (prefers-reduced-motion: reduce) {
            .stApp::before,
            .stApp::after,
            .sh-topbar-row,
            .sh-topbar-quote-pill,
            .sh-topbar-quote-icon,
            .sh-brand-badge,
            .sh-nav-divider::after,
            .sh-quote-banner,
            .sh-quote-kicker-icon,
            .sh-quote-item,
            .sh-home-hero,
            .sh-home-hero::before,
            .sh-gradient-text,
            .sh-eyebrow-dot,
            .sh-icon-tile,
            .stButton > button[kind="primary"]::after,
            button[data-testid="stBaseButton-primary"]::after {
                animation: none !important;
            }
        }
        h1, h2, h3, h4 {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
            color: #ffffff !important;
            letter-spacing: -0.025em;
        }

        /* Remove the top black bar completely; keep only the top-right Deploy button clickable */
        section[data-testid="stSidebar"],
        div[data-testid="collapsedControl"],
        div[data-testid="stDecoration"] {
            display: none !important;
        }
        header[data-testid="stHeader"] {
            background: transparent !important;
            backdrop-filter: none !important;
            -webkit-backdrop-filter: none !important;
            border: none !important;
            box-shadow: none !important;
            display: flex !important;
            visibility: visible !important;
            height: 2.8rem !important;
            pointer-events: none !important;
            z-index: 999 !important;
        }
        div[data-testid="stToolbar"],
        div[data-testid="stAppDeployButton"] {
            display: flex !important;
            visibility: visible !important;
            opacity: 1 !important;
            pointer-events: auto !important;
            background: transparent !important;
        }
        div[data-testid="stAppDeployButton"] button {
            color: #ffffff !important;
            background: rgba(124, 58, 237, 0.24) !important;
            border: 1px solid rgba(167, 139, 250, 0.45) !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
        }
        div[data-testid="stAppDeployButton"] button:hover {
            background: #7c3aed !important;
            border-color: #a78bfa !important;
        }
        /* Collapse zero-height cursor-script iframe cleanly while keeping script active */
        div[data-testid="stElementContainer"]:has(iframe[title="streamlit_components.v1.html"]),
        div[data-testid="stElementContainer"]:has(iframe[height="0"]) {
            position: fixed !important;
            width: 0 !important;
            height: 0 !important;
            margin: 0 !important;
            padding: 0 !important;
            overflow: hidden !important;
            opacity: 0 !important;
            pointer-events: none !important;
        }
        .block-container {
            max-width: 1280px !important;
            padding-top: 1.8rem !important;
            padding-left: 1.5rem !important;
            padding-right: 1.5rem !important;
            padding-bottom: 2.5rem !important;
        }
        /* Attractive Quotes Banner above Get Started Box */
        @keyframes shQuoteFade {
            0% { opacity: 0; transform: translateY(6px); }
            12%, 88% { opacity: 1; transform: translateY(0); }
            100% { opacity: 0; transform: translateY(-6px); }
        }
        .sh-quote-banner {
            max-width: 860px;
            margin: 0.6rem auto 0.85rem auto;
            padding: 0.9rem 1.35rem;
            border-radius: 14px;
            background: rgba(18, 16, 32, 0.72);
            border: 1px solid rgba(167, 139, 250, 0.28);
            border-left: 3.5px solid #8b5cf6;
            backdrop-filter: blur(10px);
            display: flex;
            flex-direction: column;
            gap: 0.35rem;
            position: relative;
            overflow: hidden;
            box-shadow: 0 12px 32px -18px rgba(124, 58, 237, 0.45);
            animation: shFadeUp 0.55s cubic-bezier(0.22, 1, 0.36, 1) 0.08s both;
        }
        .sh-quote-kicker {
            font-size: 0.68rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: #a78bfa;
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
        }
        .sh-quote-kicker-icon {
            display: inline-block;
            color: #c4b5fd;
            animation: shSparkleTwinkle 2.8s ease-in-out infinite;
        }
        .sh-quote-text {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 0.98rem;
            font-style: italic;
            font-weight: 600;
            color: #f1f5f9;
            line-height: 1.45;
        }
        .sh-quote-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.75rem;
            margin-top: 0.3rem;
        }
        @media (max-width: 820px) {
            .sh-quote-grid { grid-template-columns: 1fr; }
        }
        .sh-quote-item {
            padding: 0.55rem 0.75rem;
            border-radius: 10px;
            background: rgba(255, 255, 255, 0.035);
            border: 1px solid rgba(255, 255, 255, 0.07);
            font-size: 0.82rem;
            font-style: italic;
            color: #e2e8f0;
            line-height: 1.4;
            transition: transform 200ms cubic-bezier(0.22, 1, 0.36, 1), border-color 200ms ease, background 200ms ease, box-shadow 200ms ease;
            animation: shFadeUp 0.5s cubic-bezier(0.22, 1, 0.36, 1) both;
        }
        .sh-quote-item:nth-child(1) { animation-delay: 0.16s; }
        .sh-quote-item:nth-child(2) { animation-delay: 0.26s; }
        .sh-quote-item:nth-child(3) { animation-delay: 0.36s; }
        .sh-quote-item:hover {
            transform: translateY(-3px);
            background: rgba(139, 92, 246, 0.1);
            border-color: rgba(167, 139, 250, 0.45);
            box-shadow: 0 8px 20px -10px rgba(124, 58, 237, 0.55);
        }
        .sh-quote-item span {
            color: #a78bfa;
            font-style: normal;
            font-weight: 800;
            margin-right: 4px;
        }

        /* Top Navbar */
        .sh-topbar-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1.5rem;
            width: 100%;
            min-height: 46px;
            animation: shFadeDown 0.5s cubic-bezier(0.22, 1, 0.36, 1) both;
        }
        .sh-topbar-brand {
            display: inline-flex;
            align-items: center;
            gap: 10px;
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-weight: 800;
            font-size: 1.24rem;
            letter-spacing: -0.025em;
            padding-top: 0.2rem;
            white-space: nowrap;
            flex-shrink: 0;
        }
        .sh-topbar-brand:hover .sh-brand-badge {
            transform: scale(1.08) rotate(-6deg);
        }
        .sh-topbar-quotes {
            display: flex;
            align-items: center;
            justify-content: flex-end;
            gap: 0.65rem;
            flex: 1;
            flex-wrap: wrap;
        }
        .sh-topbar-quote-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.38rem;
            padding: 0.42rem 0.85rem;
            border-radius: 999px;
            background: linear-gradient(135deg, rgba(139, 92, 246, 0.14) 0%, rgba(18, 16, 32, 0.78) 100%);
            border: 1px solid rgba(167, 139, 250, 0.32);
            backdrop-filter: blur(10px);
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 0.79rem;
            font-weight: 600;
            font-style: italic;
            color: #f1f5f9;
            line-height: 1.25;
            white-space: nowrap;
            box-shadow: 0 4px 14px -6px rgba(124, 58, 237, 0.45);
            transition: transform 200ms cubic-bezier(0.22, 1, 0.36, 1), border-color 200ms ease, box-shadow 200ms ease, background 200ms ease;
            animation: shFadeUp 0.52s cubic-bezier(0.22, 1, 0.36, 1) both, shPillFloat 5.2s ease-in-out infinite;
        }
        .sh-topbar-quote-pill:nth-child(1) { animation-delay: 0.08s, 0s; }
        .sh-topbar-quote-pill:nth-child(2) { animation-delay: 0.18s, 1.1s; }
        .sh-topbar-quote-pill:nth-child(3) { animation-delay: 0.28s, 2.2s; }
        .sh-topbar-quote-pill:hover {
            transform: translateY(-3px) scale(1.02);
            background: linear-gradient(135deg, rgba(139, 92, 246, 0.26) 0%, rgba(30, 24, 56, 0.88) 100%);
            border-color: rgba(196, 181, 253, 0.8);
            box-shadow: 0 8px 22px -4px rgba(139, 92, 246, 0.65);
        }
        .sh-topbar-quote-icon {
            display: inline-block;
            color: #a78bfa;
            font-style: normal;
            font-size: 0.78rem;
            line-height: 1;
            animation: shSparkleTwinkle 3.2s ease-in-out infinite;
        }
        .sh-topbar-quote-pill:nth-child(2) .sh-topbar-quote-icon { animation-delay: 0.9s; }
        .sh-topbar-quote-pill:nth-child(3) .sh-topbar-quote-icon { animation-delay: 1.8s; }
        .sh-topbar-quote-mark {
            color: #c4b5fd;
            font-style: normal;
            font-weight: 800;
        }
        @media (max-width: 1080px) {
            .sh-topbar-row {
                flex-direction: column;
                align-items: flex-start;
                gap: 0.75rem;
            }
            .sh-topbar-quotes {
                justify-content: flex-start;
            }
            .sh-topbar-quote-pill {
                white-space: normal;
            }
        }
        .sh-brand-badge {
            width: 34px;
            height: 34px;
            border-radius: 50%;
            background: linear-gradient(135deg, #6366f1 0%, #7c3aed 100%);
            display: inline-flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 6px 14px -4px rgba(124, 58, 237, 0.55);
            flex-shrink: 0;
            transition: transform 220ms cubic-bezier(0.22, 1, 0.36, 1);
            animation: shBrandPulse 3.6s ease-in-out infinite;
        }
        .sh-brand-smart { color: #ffffff !important; }
        .sh-brand-hire { color: #a78bfa !important; }
        .sh-nav-divider {
            position: relative;
            height: 1px;
            background: #1e1e2a;
            margin: 0.65rem 0 1.4rem 0;
            overflow: hidden;
        }
        .sh-nav-divider::after {
            content: "";
            position: absolute;
            inset: 0;
            background: linear-gradient(90deg, transparent 0%, rgba(167, 139, 250, 0.85) 50%, transparent 100%);
            background-size: 38% 100%;
            background-repeat: no-repeat;
            animation: shDividerGlow 4.8s ease-in-out infinite;
        }

        /* Buttons (target both legacy kind= and modern data-testid= selectors) */
        .stButton > button,
        button[data-testid^="stBaseButton-"] {
            opacity: 1 !important;
            visibility: visible !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
            font-size: 0.84rem !important;
            padding: 0.45rem 0.65rem !important;
            min-height: 2.35rem !important;
            white-space: nowrap !important;
        }
        .stButton > button[kind="primary"],
        button[data-testid="stBaseButton-primary"] {
            position: relative !important;
            overflow: hidden !important;
            background: linear-gradient(135deg, #8b5cf6 0%, #7c3aed 55%, #6d28d9 100%) !important;
            border: 1px solid rgba(167, 139, 250, 0.35) !important;
            color: #ffffff !important;
            box-shadow: 0 6px 20px -4px rgba(124, 58, 237, 0.55) !important;
            transition: filter 180ms ease, transform 180ms cubic-bezier(0.22, 1, 0.36, 1), box-shadow 200ms ease !important;
        }
        .stButton > button[kind="primary"]::after,
        button[data-testid="stBaseButton-primary"]::after {
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            width: 45%;
            height: 100%;
            background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.28), transparent);
            transform: translateX(-140%) skewX(-20deg);
            animation: shSheenSweep 4.2s ease-in-out infinite;
            pointer-events: none;
        }
        .stButton > button[kind="primary"] p,
        .stButton > button[kind="primary"] span,
        .stButton > button[kind="primary"] div,
        button[data-testid="stBaseButton-primary"] p,
        button[data-testid="stBaseButton-primary"] span {
            color: #ffffff !important;
        }
        .stButton > button[kind="primary"]:hover,
        button[data-testid="stBaseButton-primary"]:hover {
            filter: brightness(1.1);
            transform: translateY(-2px);
            box-shadow: 0 12px 28px -4px rgba(139, 92, 246, 0.72) !important;
        }
        .stButton > button[kind="primary"]:active,
        button[data-testid="stBaseButton-primary"]:active {
            transform: translateY(0) scale(0.985);
        }
        .stButton > button[kind="secondary"],
        button[data-testid="stBaseButton-secondary"] {
            background: #111118 !important;
            border: 1px solid #2e2e40 !important;
            color: #f8fafc !important;
            transition: border-color 150ms ease, background 150ms ease !important;
        }
        .stButton > button[kind="secondary"] p,
        .stButton > button[kind="secondary"] span,
        .stButton > button[kind="secondary"] div,
        button[data-testid="stBaseButton-secondary"] p,
        button[data-testid="stBaseButton-secondary"] span {
            color: #f8fafc !important;
        }
        .stButton > button[kind="secondary"]:hover,
        button[data-testid="stBaseButton-secondary"]:hover {
            background: rgba(124, 58, 237, 0.22) !important;
            border-color: rgba(167, 139, 250, 0.55) !important;
            color: #ffffff !important;
        }
        .stDownloadButton > button {
            background: #13131b !important;
            color: #ffffff !important;
            border: 1px solid #2e2e40 !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
        }

        /* Inputs & Containers */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: #0b0b10 !important;
            border: 1px solid #1e1e2a !important;
            border-radius: 16px !important;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.5) !important;
        }
        div[data-testid="stTextInput"] input,
        div[data-testid="stTextArea"] textarea {
            background: #0f0f17 !important;
            color: #f8fafc !important;
            border: 1px solid #2e2e40 !important;
            border-radius: 10px !important;
        }
        div[data-testid="stMetric"] {
            background: #0b0b10;
            border: 1px solid #1e1e2a;
            border-radius: 14px;
            padding: 0.85rem 1rem;
        }
        div[data-testid="stMetric"] label p {
            color: #94a3b8 !important;
            font-weight: 600 !important;
            font-size: 0.8rem !important;
        }
        div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
            color: #ffffff !important;
            font-weight: 800 !important;
        }

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.4rem;
            background: #0f0f17;
            border: 1px solid #1e1e2a;
            border-radius: 11px;
            padding: 0.28rem;
            border-bottom: none;
            margin-bottom: 0.9rem;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px;
            padding: 0.45rem 0.9rem;
            font-weight: 600;
            font-size: 0.86rem;
            color: #94a3b8;
            border-bottom: none !important;
        }
        .stTabs [aria-selected="true"] {
            background: rgba(124, 58, 237, 0.22) !important;
            color: #ddd6fe !important;
        }

        /* Page Header Eyebrow & Hero (Pure Black + Subtle White Grid) */
        .sh-page-header {
            margin: -0.4rem -1.5rem 1.75rem -1.5rem;
            padding: 2.2rem 1.5rem 2rem 1.5rem;
            background-color: #000000;
            background-image:
                linear-gradient(to right, rgba(255, 255, 255, 0.055) 1px, transparent 1px),
                linear-gradient(to bottom, rgba(255, 255, 255, 0.055) 1px, transparent 1px);
            background-size: 40px 40px;
            border-bottom: 1px solid #1e1e2a;
        }
        .sh-home-hero {
            position: relative;
            overflow: hidden;
            animation: shHeroReveal 0.65s cubic-bezier(0.22, 1, 0.36, 1) 0.14s both;
            box-shadow: 0 24px 60px -28px rgba(124, 58, 237, 0.45);
            transition: border-color 240ms ease, box-shadow 240ms ease;
        }
        .sh-home-hero:hover {
            border-color: rgba(167, 139, 250, 0.45) !important;
            box-shadow: 0 26px 68px -24px rgba(139, 92, 246, 0.58);
        }
        .sh-home-hero::before {
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 2px;
            background: linear-gradient(90deg, transparent 0%, #8b5cf6 35%, #c4b5fd 50%, #34d399 65%, transparent 100%);
            background-size: 200% 100%;
            animation: shGradientFlow 6s ease-in-out infinite;
            pointer-events: none;
        }
        .sh-gradient-text {
            background: linear-gradient(110deg, #ffffff 0%, #c4b5fd 35%, #8b5cf6 60%, #6ee7b7 85%, #ffffff 100%);
            background-size: 240% 100%;
            -webkit-background-clip: text;
            background-clip: text;
            -webkit-text-fill-color: transparent;
            color: transparent;
            animation: shGradientFlow 6.5s ease-in-out infinite;
        }
        /* Clean Dashed Upload Dropzone & Empty State Cards */
        section[data-testid="stFileUploaderDropzone"] {
            background: #0b0b10 !important;
            border: 1.5px dashed #2e2e40 !important;
            border-radius: 16px !important;
            padding: 2.2rem 1.25rem !important;
            text-align: center !important;
        }
        section[data-testid="stFileUploaderDropzone"]:hover {
            border-color: #7c3aed !important;
            background: rgba(124, 58, 237, 0.12) !important;
        }
        .sh-upload-head h3 {
            margin: 0 !important;
            font-size: 1.08rem !important;
            font-weight: 700 !important;
            color: #ffffff !important;
        }
        .sh-upload-head p {
            margin: 0.2rem 0 0.9rem 0 !important;
            font-size: 0.84rem !important;
            color: #94a3b8 !important;
        }
        .sh-drop-banner {
            display: flex;
            flex-direction: column;
            align-items: center;
            text-align: center;
            padding: 1.6rem 1rem 0.6rem 1rem;
            background: #0f0f17;
            border: 1.5px dashed #2e2e40;
            border-bottom: none;
            border-radius: 16px 16px 0 0;
        }
        .sh-icon-tile {
            width: 52px;
            height: 52px;
            border-radius: 14px;
            background: #13131b;
            border: 1px solid #2e2e40;
            color: #a78bfa;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.5);
            margin-bottom: 0.75rem;
            transition: transform 220ms ease, border-color 220ms ease;
            animation: shIconFloat 3.8s ease-in-out infinite;
        }
        .sh-drop-banner:hover .sh-icon-tile {
            border-color: rgba(167, 139, 250, 0.65);
            transform: scale(1.06);
        }
        .sh-results-heading {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.08rem;
            font-weight: 700;
            color: #ffffff;
            margin: 0 0 0.75rem 0;
        }
        .sh-empty-results-card {
            background: #0b0b10;
            border: 1px solid #1e1e2a;
            border-radius: 20px;
            padding: 4rem 2rem;
            text-align: center;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            min-height: 360px;
        }
        .sh-empty-results-card h4 {
            margin: 0 0 0.45rem 0 !important;
            font-size: 1.08rem !important;
            font-weight: 700 !important;
            color: #ffffff !important;
        }
        .sh-empty-results-card p {
            margin: 0 !important;
            font-size: 0.88rem !important;
            color: #94a3b8 !important;
            max-width: 420px;
        }
        .sh-format-row {
            display: flex;
            gap: 0.4rem;
            justify-content: center;
            margin-top: 0.5rem;
        }
        .sh-format-chip {
            font-size: 0.7rem;
            font-weight: 700;
            color: #cbd5e1;
            background: #13131b;
            border: 1px solid #2e2e40;
            border-radius: 6px;
            padding: 0.16rem 0.55rem;
        }
        .sh-eyebrow-pill {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 6px 14px;
            border-radius: 999px;
            background: rgba(124, 58, 237, 0.16);
            border: 1px solid rgba(167, 139, 250, 0.36);
            color: #c4b5fd;
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 1rem;
        }
        .sh-eyebrow-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #a78bfa;
            display: inline-block;
            animation: pulseViolet 2.2s ease-in-out infinite;
        }
        .sh-page-title {
            font-size: 2.35rem;
            font-weight: 800;
            color: #ffffff;
            margin: 0 0 0.65rem 0;
            line-height: 1.12;
        }
        .sh-page-sub {
            font-size: 1.02rem;
            color: #cbd5e1;
            max-width: 680px;
            line-height: 1.6;
            margin: 0;
        }

        /* Dark Navy Prediction Card (Matches Video) */
        .dark-prediction-card {
            background: linear-gradient(145deg, #0f172a 0%, #172554 145%);
            border-radius: 16px;
            padding: 1.35rem 1.5rem;
            color: #ffffff;
            margin-bottom: 1rem;
            box-shadow: 0 14px 32px -12px rgba(15, 23, 42, 0.32);
        }
        .dark-pred-top {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            gap: 1rem;
        }
        .dark-pred-kicker {
            font-size: 0.7rem;
            font-weight: 700;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: #94a3b8;
            margin-bottom: 0.35rem;
        }
        .dark-pred-title {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.65rem;
            font-weight: 800;
            color: #ffffff !important;
            margin: 0;
        }
        .dark-pred-conf {
            text-align: right;
        }
        .dark-pred-conf strong {
            display: block;
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.85rem;
            font-weight: 800;
            color: #ffffff;
            line-height: 1.05;
        }
        .dark-pred-conf span {
            font-size: 0.74rem;
            color: #94a3b8;
        }
        .dark-pred-sub {
            margin-top: 0.6rem;
            font-size: 0.85rem;
            color: #cbd5e1;
        }

        /* Candidate Details Card */
        .candidate-details-card {
            border-radius: 16px;
            padding: 1.05rem 1.25rem;
            border: 1px solid #e2e8f0;
            background: #ffffff;
            margin: 0.75rem 0 1rem 0;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .candidate-details-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-bottom: 0.75rem;
        }
        .candidate-details-title {
            font-size: 0.96rem;
            font-weight: 700;
            color: #0f172a;
        }
        .candidate-details-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
            gap: 0.65rem;
        }
        .candidate-detail-item {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 0.6rem 0.78rem;
        }
        .candidate-detail-label {
            font-size: 0.7rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #64748b;
            margin-bottom: 0.2rem;
        }
        .candidate-detail-value {
            font-size: 0.9rem;
            font-weight: 600;
            color: #0f172a;
            word-break: break-word;
        }
        .candidate-detail-missing {
            color: #94a3b8;
            font-weight: 500;
        }

        /* Skill Chips */
        .chip-wrap {
            display: flex;
            flex-wrap: wrap;
            gap: 0.42rem;
            margin: 0.35rem 0 0.75rem 0;
        }
        .skill-chip {
            display: inline-block;
            padding: 0.26rem 0.72rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            border: 1px solid transparent;
        }
        .chip-tech {
            background: #f5f3ff;
            color: #6d28d9;
            border-color: #ddd6fe;
        }
        .chip-soft {
            background: #f1f5f9;
            color: #334155;
            border-color: #e2e8f0;
        }
        .chip-matched {
            background: #ecfdf5;
            color: #065f46;
            border-color: #a7f3d0;
        }
        .chip-missing {
            background: #fffbeb;
            color: #92400e;
            border-color: #fde68a;
        }

        /* Job Cards & Spotlight */
        .spotlight-card {
            border-radius: 16px;
            padding: 1.1rem 1.3rem;
            border: 1px solid #ddd6fe;
            background: #ffffff;
            margin-bottom: 0.95rem;
            box-shadow: 0 2px 10px -3px rgba(124, 58, 237, 0.12);
        }
        .job-card-sh {
            background: #11111a !important;
            border: 1px solid #32324d !important;
            border-radius: 16px;
            padding: 1.15rem 1.25rem;
            margin-bottom: 0.9rem;
            color: #f8fafc !important;
            box-shadow: 0 8px 24px -10px rgba(0, 0, 0, 0.72), 0 0 0 1px rgba(139, 92, 246, 0.08);
            transition: transform 160ms ease, border-color 160ms ease, box-shadow 180ms ease;
        }
        .job-card-sh:hover {
            transform: translateY(-2px);
            border-color: rgba(167, 139, 250, 0.78) !important;
            box-shadow: 0 14px 32px -12px rgba(124, 58, 237, 0.48) !important;
        }
        .job-match-pill {
            display: inline-block;
            background: linear-gradient(135deg, rgba(124, 58, 237, 0.36) 0%, rgba(79, 70, 229, 0.3) 100%) !important;
            border: 1.5px solid rgba(196, 181, 253, 0.75) !important;
            color: #ffffff !important;
            padding: 0.28rem 0.74rem;
            border-radius: 10px;
            font-weight: 800;
            font-size: 0.84rem;
            white-space: nowrap;
            box-shadow: 0 0 14px -4px rgba(139, 92, 246, 0.6);
        }
        /* Highlight the "Find Jobs" top navbar button so it stands out brightly */
        @keyframes shFindJobsGlow {
            0%, 100% {
                box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.45), 0 0 18px -2px rgba(139, 92, 246, 0.65);
            }
            50% {
                box-shadow: 0 0 0 5px rgba(52, 211, 153, 0), 0 0 26px 2px rgba(139, 92, 246, 0.88);
            }
        }
        div[data-testid="stElementContainer"]:has(.sh-find-jobs-marker) {
            position: absolute !important;
            width: 0 !important;
            height: 0 !important;
            margin: 0 !important;
            padding: 0 !important;
            overflow: hidden !important;
        }
        div[data-testid="stColumn"]:has(.sh-find-jobs-marker) .stButton > button,
        div[data-testid="stColumn"]:has(.sh-find-jobs-marker) button[data-testid^="stBaseButton-"] {
            background: linear-gradient(135deg, rgba(124, 58, 237, 0.42) 0%, rgba(16, 185, 129, 0.26) 100%) !important;
            border: 1.5px solid rgba(196, 181, 253, 0.82) !important;
            color: #ffffff !important;
            font-weight: 700 !important;
            border-radius: 999px !important;
            box-shadow: 0 0 18px -2px rgba(139, 92, 246, 0.65) !important;
            animation: shFindJobsGlow 3s ease-in-out infinite !important;
        }
        div[data-testid="stColumn"]:has(.sh-find-jobs-marker) .stButton > button p,
        div[data-testid="stColumn"]:has(.sh-find-jobs-marker) .stButton > button span,
        div[data-testid="stColumn"]:has(.sh-find-jobs-marker) button[data-testid^="stBaseButton-"] p,
        div[data-testid="stColumn"]:has(.sh-find-jobs-marker) button[data-testid^="stBaseButton-"] span {
            color: #ffffff !important;
            font-weight: 700 !important;
        }
        div[data-testid="stColumn"]:has(.sh-find-jobs-marker) .stButton > button:hover,
        div[data-testid="stColumn"]:has(.sh-find-jobs-marker) button[data-testid^="stBaseButton-"]:hover {
            background: linear-gradient(135deg, #8b5cf6 0%, #6d28d9 60%, #10b981 135%) !important;
            border-color: #ffffff !important;
            transform: translateY(-1px) !important;
            box-shadow: 0 0 26px rgba(139, 92, 246, 0.9) !important;
        }

        /* Coverage Hero & Roadmap Cards */
        .coverage-hero-box {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 16px;
            padding: 1.2rem 1.35rem;
            margin-bottom: 1rem;
        }
        .purple-bar-track {
            width: 100%;
            height: 9px;
            border-radius: 999px;
            background: #f1f5f9;
            overflow: hidden;
            margin: 0.65rem 0 0.85rem 0;
        }
        .purple-bar-fill {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #6366f1 0%, #7c3aed 65%, #9333ea 100%);
        }
        .roadmap-card {
            border-radius: 14px;
            padding: 1rem 1.15rem;
            border: 1px solid #e2e8f0;
            background: #ffffff;
            margin-bottom: 0.7rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }
        .roadmap-badge {
            display: inline-block;
            padding: 0.16rem 0.62rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 700;
            background: #f5f3ff;
            color: #6d28d9;
            border: 1px solid #ddd6fe;
        }

        /* 5-Step Analysis Progress Tracker */
        .pipeline-shell {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 16px;
            padding: 0.95rem 1.1rem;
            margin-bottom: 1rem;
        }
        .pipeline-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.6rem;
            font-size: 0.88rem;
            font-weight: 700;
            color: #0f172a;
        }
        .pipeline-bar-track {
            width: 100%;
            height: 8px;
            border-radius: 999px;
            background: #f1f5f9;
            overflow: hidden;
            margin-bottom: 0.8rem;
        }
        .pipeline-bar-fill {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #6366f1, #7c3aed, #9333ea, #6366f1);
            background-size: 200% 100%;
            transition: width 0.32s ease;
            animation: shimmerMove 2.2s linear infinite;
        }
        .pipeline-grid {
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 0.65rem;
        }
        @media (max-width: 900px) {
            .pipeline-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
        .step-card {
            border-radius: 12px;
            padding: 0.65rem 0.75rem;
            border: 1px solid #e2e8f0;
            background: #f8fafc;
        }
        .step-card.pending { opacity: 0.58; }
        .step-card.running {
            border-color: #7c3aed;
            background: #f5f3ff;
            animation: pulseViolet 1.3s infinite;
            opacity: 1;
        }
        .step-card.done {
            border-color: #ddd6fe;
            background: #faf5ff;
            opacity: 1;
        }
        .step-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 0.74rem;
            font-weight: 700;
            color: #6d28d9;
            margin-bottom: 0.22rem;
        }
        .step-title { font-size: 0.83rem; font-weight: 700; color: #0f172a; }
        .step-sub { font-size: 0.72rem; color: #64748b; margin-top: 0.14rem; }
        .step-pill { padding: 0.12rem 0.48rem; border-radius: 999px; font-size: 0.68rem; font-weight: 700; }
        .pill-pending { background: #e2e8f0; color: #64748b; }
        .pill-running { background: #ede9fe; color: #6d28d9; }
        .pill-done { background: #ecfdf5; color: #065f46; }
        .spinner-ring {
            display: inline-block;
            width: 10px;
            height: 10px;
            border: 2px solid #ddd6fe;
            border-top-color: #7c3aed;
            border-radius: 50%;
            animation: spinDot 0.7s linear infinite;
            vertical-align: middle;
            margin-right: 4px;
        }

        /* Cluster & Footer */
        .cluster-mini-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 14px;
            padding: 0.9rem 1rem;
            margin-bottom: 0.7rem;
        }
        /* Home Resume-to-Role Hero, 3 Upload Categories & 2-Category Skills */
        .sh-home-hero-card {
            background: linear-gradient(145deg, #0f172a 0%, #172554 145%);
            border-radius: 18px;
            padding: 1.45rem 1.55rem;
            color: #ffffff;
            box-shadow: 0 16px 36px -14px rgba(15, 23, 42, 0.34);
        }
        .sh-home-fmt-row {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.45rem;
            margin: 0.85rem 0 0.9rem 0;
        }
        .sh-home-fmt-pill {
            font-size: 0.72rem;
            font-weight: 700;
            color: #e2e8f0;
            background: rgba(255, 255, 255, 0.1);
            border: 1px solid rgba(255, 255, 255, 0.18);
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
        }
        .sh-preview-skill-box {
            padding: 0.72rem 0.88rem;
            border-radius: 12px;
            background: rgba(124, 58, 237, 0.18);
            border: 1px solid rgba(167, 139, 250, 0.32);
            margin-bottom: 0.55rem;
        }
        .sh-preview-skill-box.is-soft {
            background: rgba(16, 185, 129, 0.14);
            border-color: rgba(52, 211, 153, 0.32);
            margin-bottom: 0;
        }
        .sh-preview-skill-kicker {
            font-size: 0.68rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #e2e8f0;
            margin-bottom: 0.4rem;
        }
        .sh-preview-chip {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 600;
            color: #ffffff;
            background: rgba(255, 255, 255, 0.14);
            padding: 0.16rem 0.58rem;
            border-radius: 999px;
            margin: 0 0.28rem 0.28rem 0;
        }
        .sh-fmt-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 16px;
            padding: 1.05rem 1.15rem;
            min-height: 128px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .sh-fmt-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.55rem;
        }
        .sh-fmt-num {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 26px;
            height: 26px;
            border-radius: 8px;
            background: linear-gradient(135deg, #6366f1 0%, #7c3aed 100%);
            color: #ffffff;
            font-size: 0.78rem;
            font-weight: 800;
        }
        .sh-fmt-ext {
            font-size: 0.68rem;
            font-weight: 800;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            background: #f5f3ff;
            color: #6d28d9;
            border: 1px solid #ddd6fe;
        }
        .sh-skill-cat-card {
            border-radius: 14px;
            padding: 0.95rem 1.05rem;
            border: 1px solid #e2e8f0;
            background: #ffffff;
            margin-bottom: 0.75rem;
        }
        .sh-skill-cat-tech {
            border-color: #ddd6fe;
            background: linear-gradient(180deg, #faf5ff 0%, #ffffff 42%);
        }
        .sh-skill-cat-soft {
            border-color: #a7f3d0;
            background: linear-gradient(180deg, #ecfdf5 0%, #ffffff 42%);
        }
        .sh-skill-cat-head {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.6rem;
            margin-bottom: 0.65rem;
        }
        .sh-skill-cat-title {
            display: flex;
            align-items: center;
            gap: 0.55rem;
            font-size: 0.9rem;
            font-weight: 700;
            color: #0f172a;
        }
        .sh-skill-cat-num {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 22px;
            height: 22px;
            border-radius: 7px;
            background: #7c3aed;
            color: #ffffff;
            font-size: 0.74rem;
            font-weight: 800;
        }
        .sh-skill-cat-num.is-soft {
            background: #059669;
        }
        .sh-skill-cat-count {
            font-size: 0.73rem;
            font-weight: 700;
            padding: 0.14rem 0.58rem;
            border-radius: 999px;
            background: #ede9fe;
            color: #6d28d9;
        }
        .sh-skill-cat-count.is-soft {
            background: #d1fae5;
            color: #065f46;
        }
        .sh-ready-results-card {
            background: #f8fafc;
            border: 1.5px solid #c4b5fd;
            border-radius: 18px;
            padding: 2.3rem 1.8rem;
            text-align: center;
            min-height: 290px;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
        }
        .sh-ready-results-card h4 {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.08rem;
            font-weight: 700;
            color: #0f172a;
            margin: 0.75rem 0 0.35rem 0;
        }
        .sh-ready-results-card p {
            font-size: 0.88rem;
            color: #475569;
            max-width: 440px;
            margin: 0;
        }
        .sh-or-divider {
            text-align: center;
            font-size: 0.68rem;
            font-weight: 700;
            letter-spacing: 0.09em;
            color: #64748b;
            margin: 0.55rem 0 0.45rem 0;
        }
        .sh-footer {
            margin-top: 2.5rem;
            padding-top: 1.4rem;
            border-top: 1px solid #1e1e2a;
            display: flex;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 1rem;
            font-size: 0.82rem;
            color: #94a3b8;
        }
        /* Pure-Black Card Overrides for Secondary Components */
        .candidate-details-card,
        .spotlight-card,
        .coverage-hero-box,
        .roadmap-card,
        .pipeline-shell,
        .cluster-mini-card,
        .sh-fmt-card {
            background: #0b0b10 !important;
            border-color: #1e1e2a !important;
            color: #f8fafc !important;
        }
        .job-card-sh {
            background: #11111a !important;
            border-color: #32324d !important;
            color: #f8fafc !important;
        }
        .candidate-detail-item,
        .step-card {
            background: #13131b !important;
            border-color: #242433 !important;
        }
        .candidate-details-title,
        .candidate-detail-value,
        .pipeline-header,
        .step-title {
            color: #ffffff !important;
        }
        .candidate-detail-label,
        .step-sub {
            color: #94a3b8 !important;
        }
        .sh-skill-cat-card {
            background: #0b0b10 !important;
            border-color: #1e1e2a !important;
        }
        .sh-skill-cat-tech {
            border-color: rgba(167, 139, 250, 0.38) !important;
            background: linear-gradient(180deg, rgba(124, 58, 237, 0.16) 0%, #0b0b10 55%) !important;
        }
        .sh-skill-cat-soft {
            border-color: rgba(52, 211, 153, 0.36) !important;
            background: linear-gradient(180deg, rgba(16, 185, 129, 0.14) 0%, #0b0b10 55%) !important;
        }
        .sh-skill-cat-projects {
            border-color: rgba(56, 189, 248, 0.42) !important;
            background: linear-gradient(180deg, rgba(14, 165, 233, 0.14) 0%, #0b0b10 60%) !important;
        }
        .sh-skill-cat-num.is-projects {
            background: #0284c7 !important;
        }
        .sh-skill-cat-count.is-projects {
            background: rgba(14, 165, 233, 0.22) !important;
            color: #7dd3fc !important;
        }
        .chip-project {
            background: rgba(14, 165, 233, 0.16) !important;
            border-color: rgba(56, 189, 248, 0.42) !important;
            color: #bae6fd !important;
        }
        .sh-skill-cat-title { color: #ffffff !important; }
        .sh-skill-cat-count {
            background: rgba(124, 58, 237, 0.22) !important;
            color: #ddd6fe !important;
        }
        .sh-skill-cat-count.is-soft {
            background: rgba(16, 185, 129, 0.2) !important;
            color: #6ee7b7 !important;
        }
        .chip-tech {
            background: rgba(124, 58, 237, 0.2) !important;
            border-color: rgba(167, 139, 250, 0.38) !important;
            color: #ddd6fe !important;
        }
        .chip-soft {
            background: #13131b !important;
            border-color: #2e2e40 !important;
            color: #cbd5e1 !important;
        }
        .chip-matched {
            background: rgba(16, 185, 129, 0.16) !important;
            border-color: rgba(52, 211, 153, 0.36) !important;
            color: #6ee7b7 !important;
        }
        .chip-missing {
            background: rgba(245, 158, 11, 0.16) !important;
            border-color: rgba(251, 191, 36, 0.35) !important;
            color: #fcd34d !important;
        }
        .sh-ready-results-card {
            background: #0b0b10 !important;
            border: 1.5px solid rgba(167, 139, 250, 0.45) !important;
        }
        .sh-ready-results-card h4 { color: #ffffff !important; }
        .sh-ready-results-card p { color: #cbd5e1 !important; }
        .dark-prediction-card {
            background: linear-gradient(145deg, #0b0b12 0%, #171230 140%) !important;
            border: 1px solid rgba(167, 139, 250, 0.28) !important;
        }
        .purple-bar-track, .pipeline-bar-track { background: #1e1e2a !important; }
        .sh-home-minimal-note {
            color: #94a3b8;
            font-size: 0.9rem;
            padding-top: 0.45rem;
        }
        .sh-drop-banner div { color: #f8fafc; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_top_navbar() -> str:
    """Render clean top navigation bar; hide nav buttons until Get Started is clicked."""
    current = st.session_state.get("nav_page", "Dashboard")
    if current not in NAV_PAGES:
        current = "Dashboard"

    started = bool(st.session_state.get("workspace_started", False))
    if not started and current != "Dashboard":
        started = True
        st.session_state["workspace_started"] = True

    brand_html = (
        '<div class="sh-topbar-brand">'
        '<span class="sh-brand-badge" aria-hidden="true">'
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round">'
        '<polyline points="20 6 9 17 4 12"/>'
        '</svg>'
        '</span>'
        '<span><span class="sh-brand-smart">Smart</span><span class="sh-brand-hire">Hire</span></span>'
        '</div>'
    )

    # On Home before clicking Get Started: show brand logo + attractive quote strip in the top bar
    if not started:
        topbar_html = (
            '<div class="sh-topbar-row">'
            f"{brand_html}"
            '<div class="sh-topbar-quotes" aria-label="Motivational career quotations">'
            '<div class="sh-topbar-quote-pill">'
            '<span class="sh-topbar-quote-icon">&#10022;</span>'
            '<span><span class="sh-topbar-quote-mark">&ldquo;</span>Dream big. Match smart. Grow faster.<span class="sh-topbar-quote-mark">&rdquo;</span></span>'
            '</div>'
            '<div class="sh-topbar-quote-pill">'
            '<span class="sh-topbar-quote-icon">&#10022;</span>'
            '<span><span class="sh-topbar-quote-mark">&ldquo;</span>One resume. Clear direction. Zero guesswork.<span class="sh-topbar-quote-mark">&rdquo;</span></span>'
            '</div>'
            '<div class="sh-topbar-quote-pill">'
            '<span class="sh-topbar-quote-icon">&#10022;</span>'
            '<span><span class="sh-topbar-quote-mark">&ldquo;</span>Your next big role starts with clarity.<span class="sh-topbar-quote-mark">&rdquo;</span></span>'
            '</div>'
            '</div>'
            '</div>'
        )
        st.markdown(topbar_html, unsafe_allow_html=True)
        st.markdown('<div class="sh-nav-divider"></div>', unsafe_allow_html=True)
        return current

    cols = st.columns([1.4, 0.72, 1.32, 0.94, 1.36, 0.9, 0.78, 1.18], vertical_alignment="center")
    with cols[0]:
        st.markdown(brand_html, unsafe_allow_html=True)

    for idx, page in enumerate(NAV_PAGES):
        with cols[idx + 1]:
            is_active = current == page
            if page == "Job Recommendations":
                st.markdown('<span class="sh-find-jobs-marker"></span>', unsafe_allow_html=True)
            if st.button(
                NAV_DISPLAY_LABELS[page],
                key=f"nav_top_{page}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                _navigate_to(page)
                st.rerun()

    with cols[-1]:
        if st.button("Get Started →", key="nav_get_started", type="primary", use_container_width=True):
            _navigate_to("Resume Analyzer")
            st.rerun()

    st.markdown('<div class="sh-nav-divider"></div>', unsafe_allow_html=True)
    return st.session_state.get("nav_page", "Dashboard")


def _render_page_header(eyebrow: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="sh-page-header">
            <div class="sh-eyebrow-pill">
                <span class="sh-eyebrow-dot"></span>
                <span>{html.escape(eyebrow)}</span>
            </div>
            <h1 class="sh-page-title">{html.escape(title)}</h1>
            <p class="sh-page-sub">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_pipeline_html(active_step: int, completed_steps: set, completed: bool) -> str:
    pct = 100 if completed else max(8, int((len(completed_steps) / len(PIPELINE_STEPS)) * 100) + 8)
    status_label = (
        "✓ Career Analysis Ready"
        if completed
        else f"<span class='spinner-ring'></span> Analyzing Step {active_step} of {len(PIPELINE_STEPS)}..."
    )
    cards_html = []
    for idx, (num, icon, title, desc) in enumerate(PIPELINE_STEPS, start=1):
        if completed or idx in completed_steps:
            state_cls = "done"
            pill = "<span class='step-pill pill-done'>✓ Done</span>"
        elif idx == active_step:
            state_cls = "running"
            pill = "<span class='step-pill pill-running'><span class='spinner-ring'></span>Working</span>"
        else:
            state_cls = "pending"
            pill = "<span class='step-pill pill-pending'>Waiting</span>"
        cards_html.append(
            f"<div class='step-card {state_cls}'>"
            f"<div class='step-top'><span>{icon} {num}</span>{pill}</div>"
            f"<div class='step-title'>{html.escape(title)}</div>"
            f"<div class='step-sub'>{html.escape(desc)}</div>"
            f"</div>"
        )
    return (
        "<div class='pipeline-shell'>"
        f"<div class='pipeline-header'><span>SmartHire Classical ML Pipeline</span><span>{status_label}</span></div>"
        f"<div class='pipeline-bar-track'><div class='pipeline-bar-fill' style='width: {pct}%;'></div></div>"
        f"<div class='pipeline-grid'>{''.join(cards_html)}</div>"
        "</div>"
    )


def _render_skill_chips(skills: list, variant: str = "tech", empty_text: str = "None detected") -> None:
    if not skills:
        st.caption(empty_text)
        return
    cls_map = {
        "tech": "chip-tech",
        "soft": "chip-soft",
        "matched": "chip-matched",
        "missing": "chip-missing",
    }
    css_cls = cls_map.get(variant, "chip-tech")
    chips = "".join(f"<span class='skill-chip {css_cls}'>{html.escape(str(sk))}</span>" for sk in skills)
    st.markdown(f"<div class='chip-wrap'>{chips}</div>", unsafe_allow_html=True)


def _render_salary_benchmark_banner(salary_bm: dict | None, role_label: str = "") -> None:
    """Render a transparent, real-dataset salary benchmark banner (India INR & Global USD)."""
    if not salary_bm or not salary_bm.get("total_disclosed"):
        return
    inr = salary_bm.get("inr")
    usd = salary_bm.get("usd")
    exp_scope = str(salary_bm.get("exp_scope", "All Experience"))
    shown_role = str(role_label or salary_bm.get("role", "Target Role"))

    boxes = []
    if inr:
        boxes.append(
            "<div style='flex:1;min-width:220px;background:#0d1a16;border:1px solid rgba(52,211,153,0.38);"
            "border-radius:12px;padding:0.75rem 0.95rem;'>"
            "<div style='font-size:0.68rem;font-weight:700;letter-spacing:0.06em;color:#6ee7b7;'>"
            f"🇮🇳 INDIA MARKET (INR) &middot; {inr['sample_count']} REAL POSTINGS</div>"
            f"<div style='font-size:1.18rem;font-weight:800;color:#ffffff;margin-top:0.2rem;'>{html.escape(inr['range_display'])}</div>"
            f"<div style='font-size:0.78rem;color:#cbd5e1;margin-top:0.12rem;'>Median: <b style='color:#6ee7b7;'>{html.escape(inr['median_display'])}</b> &middot; P25–P75</div>"
            "</div>"
        )
    if usd:
        boxes.append(
            "<div style='flex:1;min-width:220px;background:#111427;border:1px solid rgba(167,139,250,0.4);"
            "border-radius:12px;padding:0.75rem 0.95rem;'>"
            "<div style='font-size:0.68rem;font-weight:700;letter-spacing:0.06em;color:#c4b5fd;'>"
            f"🌍 GLOBAL MARKET (USD) &middot; {usd['sample_count']} REAL POSTINGS</div>"
            f"<div style='font-size:1.18rem;font-weight:800;color:#ffffff;margin-top:0.2rem;'>{html.escape(usd['range_display'])}</div>"
            f"<div style='font-size:0.78rem;color:#cbd5e1;margin-top:0.12rem;'>Median: <b style='color:#c4b5fd;'>{html.escape(usd['median_display'])}</b> &middot; P25–P75</div>"
            "</div>"
        )
    if not boxes:
        return

    st.markdown(
        f"""
        <div style="background:#0b0b12;border:1px solid #2e2e48;border-radius:14px;
                    padding:0.85rem 1rem;margin:0.65rem 0 1rem 0;">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;margin-bottom:0.55rem;">
                <span style="font-size:0.82rem;font-weight:700;color:#ffffff;">💰 Real-Time Salary Benchmark — {html.escape(shown_role)}</span>
                <span style="font-size:0.72rem;color:#94a3b8;">Experience window: <b style="color:#e2e8f0;">{html.escape(exp_scope)}</b> &middot; Naukri + Kaggle corpus</span>
            </div>
            <div style="display:flex;flex-wrap:wrap;gap:0.7rem;">
                {''.join(boxes)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_candidate_details_card(profile: dict) -> None:
    """Display candidate Name, Mobile Number, Email, Education, and Experience for SmartHire screening."""
    fields = [
        ("Candidate Name", profile.get("candidate_name", ""), "Not provided"),
        ("Mobile Number", profile.get("mobile_number", ""), "Not provided"),
        ("Email", profile.get("email", ""), "Not provided"),
        ("Education", profile.get("education_label", ""), "Not Specified"),
        ("Experience", f"{profile.get('years_experience', 0.0)} yrs", "0.0 yrs"),
    ]
    cards = []
    for label, raw_val, fallback in fields:
        text_val = str(raw_val or "").strip()
        is_missing = not text_val or text_val in {"Not provided", "Not Specified"}
        shown = text_val if text_val else fallback
        val_cls = "candidate-detail-value candidate-detail-missing" if is_missing else "candidate-detail-value"
        cards.append(
            f"<div class='candidate-detail-item'>"
            f"<div class='candidate-detail-label'>{html.escape(label)}</div>"
            f"<div class='{val_cls}'>{html.escape(shown)}</div>"
            f"</div>"
        )
    st.markdown(
        f"""
        <div class="candidate-details-card">
            <div class="candidate-details-header">
                <div class="candidate-details-title">Candidate Screening Details</div>
                <span class="roadmap-badge">SmartHire Screening Essentials</span>
            </div>
            <div class="candidate-details-grid">
                {''.join(cards)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading SmartHire ML models and job corpus...")
def load_engine() -> SmartHireRealtimeEngine:
    return SmartHireRealtimeEngine.load()


@st.cache_data
def _load_metrics_summary() -> dict:
    if not METRICS_SUMMARY_PATH.exists():
        return {}
    return json.loads(METRICS_SUMMARY_PATH.read_text(encoding="utf-8"))


def _build_markdown_report(resume_label: str, analysis: dict, role_scope: str) -> str:
    profile = analysis["profile"]
    gap = analysis["skill_gap"]
    readiness = analysis["intern_readiness"]
    recs = analysis["recommendations"][:5]
    lines = [
        f"# SmartHire Career & Skill-Gap Report — {resume_label}",
        "",
        f"- **Candidate Name:** {profile.get('candidate_name') or 'Not provided'}",
        f"- **Mobile Number:** {profile.get('mobile_number') or 'Not provided'}",
        f"- **Email:** {profile.get('email') or 'Not provided'}",
        f"- **Education:** {profile.get('education_label') or 'Not Specified'}",
        f"- **Target Scope:** {role_scope}",
        f"- **Recommended Career Track:** {analysis['predicted_category']}",
        f"- **Best-Fit Role:** {gap.get('target_role_label') or _clean_family_label(gap['cluster_label'])}",
        f"- **Role Cluster:** {_clean_family_label(gap['cluster_label'])}",
        f"- **Role Skill Readiness:** {gap['readiness_pct']}%",
        f"- **CV Readiness Score:** {readiness['checklist_score_pct']}% ({readiness['passed_checks']}/{readiness['total_checks']})",
        "",
        "## Detected Skills",
        f"- **Technical:** {', '.join(profile['technical_skills']) or 'None'}",
        f"- **Soft:** {', '.join(profile['soft_skills']) or 'None'}",
        "",
        "## Extracted Projects",
    ]
    _proj_details = profile.get("project_details", [])
    if _proj_details:
        for _pi, _pd in enumerate(_proj_details, start=1):
            _meta_bits = []
            if _pd.get("domain"):
                _meta_bits.append(f"Domain: {_pd['domain']}")
            if _pd.get("duration"):
                _meta_bits.append(f"Duration: {_pd['duration']}")
            if _pd.get("client"):
                _meta_bits.append(f"Client: {_pd['client']}")
            lines.append(f"### {_pi}. {_pd.get('title', 'Project')}")
            if _meta_bits:
                lines.append(f"- {' | '.join(_meta_bits)}")
            if _pd.get("skills"):
                lines.append(f"- **Verified Skills:** {', '.join(_pd['skills'])}")
            if _pd.get("metrics"):
                lines.append(f"- **Metrics:** {', '.join(_pd['metrics'])}")
            if _pd.get("highlights"):
                lines.append("- **Key Responsibilities:**")
                for _hl in _pd["highlights"]:
                    lines.append(f"  - {_hl}")
    else:
        lines.append(f"- {'; '.join(profile.get('projects', [])) or 'No dedicated projects section detected.'}")
    lines.extend([
        "",
        "## Priority Missing Skills",
        f"- {', '.join(gap['missing_skills']) or 'No critical gaps detected'}",
        "",
        "## Top Recommended Roles",
    ])
    for i, r in enumerate(recs, start=1):
        sal_str = r.get("salary_display") or "Not Disclosed"
        lines.append(
            f"{i}. **{r['Title']}** — {r['Company']} ({r['Location']}) | "
            f"Salary: {sal_str} | Match: {r['match_score_pct']}% | Fit: {r['fit_score_pct']}% ({r['fit_verdict']})"
        )
    _sal_bm = analysis.get("salary_benchmark") or {}
    if _sal_bm.get("total_disclosed"):
        lines.extend(["", "## Real-Time Salary Benchmark"])
        if _sal_bm.get("inr"):
            lines.append(f"- **India (INR):** {_sal_bm['inr']['range_display']} (Median: {_sal_bm['inr']['median_display']}, n={_sal_bm['inr']['sample_count']})")
        if _sal_bm.get("usd"):
            lines.append(f"- **Global (USD):** {_sal_bm['usd']['range_display']} (Median: {_sal_bm['usd']['median_display']}, n={_sal_bm['usd']['sample_count']})")
    lines.extend(["", "## Actionable Recommendations"])
    for item in gap["recommendations"]:
        lines.append(f"- {item}")
    return "\n".join(lines)


def _compute_run_signature(
    resume_text: str,
    top_n: int,
    exp_filter: str,
    location_query: str,
    title_query: str,
    intern_fresher_only: bool | None,
    strict_intern_only: bool,
) -> str:
    raw = json.dumps(
        [resume_text, top_n, exp_filter, location_query, title_query, intern_fresher_only, strict_intern_only],
        sort_keys=True,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _init_workspace_defaults() -> None:
    default_sample = list(SAMPLE_RESUMES.keys())[0]
    st.session_state.setdefault("nav_page", "Dashboard")
    st.session_state.setdefault("workspace_started", False)
    st.session_state.setdefault("ra_upload_category", "pdf")
    st.session_state.setdefault("ra_has_analyzed", False)
    st.session_state.setdefault("ra_analyzed_sig", "")
    st.session_state.setdefault("resume_input_mode", "Use Sample Resume")
    st.session_state.setdefault("sample_resume_choice", default_sample)
    st.session_state.setdefault("pasted_resume_text", "")
    st.session_state.setdefault("active_resume_text", SAMPLE_RESUMES[default_sample])
    st.session_state.setdefault("active_resume_label", default_sample)
    st.session_state.setdefault("role_scope", ROLE_SCOPE_OPTIONS[0])
    st.session_state.setdefault("exp_filter", "All")
    st.session_state.setdefault("location_query", "")
    st.session_state.setdefault("title_query", "")
    st.session_state.setdefault("top_n", 10)
    st.session_state.setdefault("animate_steps", True)


def _get_active_filters() -> dict:
    role_scope = st.session_state.get("role_scope", ROLE_SCOPE_OPTIONS[0])
    exp_filter = st.session_state.get("exp_filter", "All")
    if role_scope == "Auto (Detect from Resume / CV)":
        intern_fresher_only = None
    elif role_scope == "Internships & Entry-Level (0–1 yr)":
        intern_fresher_only = True
    else:
        intern_fresher_only = False

    if role_scope == "Mid / Senior Roles (3+ yrs)" and exp_filter == "All":
        exp_filter = "Mid-Senior (3+ yrs)"

    return {
        "role_scope": role_scope,
        "intern_fresher_only": intern_fresher_only,
        "strict_intern_only": role_scope == "Intern / Trainee Roles Only",
        "exp_filter": exp_filter,
        "location_query": st.session_state.get("location_query", ""),
        "title_query": st.session_state.get("title_query", ""),
        "top_n": int(st.session_state.get("top_n", 10)),
    }


def _ensure_analysis(engine: SmartHireRealtimeEngine, animate_placeholder=None, force_animate: bool = False) -> dict | None:
    resume_text = st.session_state.get("active_resume_text", "").strip()
    if not resume_text:
        return None

    flt = _get_active_filters()
    run_sig = _compute_run_signature(
        resume_text,
        flt["top_n"],
        flt["exp_filter"],
        flt["location_query"],
        flt["title_query"],
        flt["intern_fresher_only"],
        flt["strict_intern_only"],
    )

    should_run = force_animate or st.session_state.get("last_run_sig") != run_sig
    animate_steps = bool(st.session_state.get("animate_steps", True)) and (
        force_animate or (animate_placeholder is not None and st.session_state.get("last_run_sig") != run_sig)
    )

    if should_run:
        completed_steps = set()
        if animate_steps and animate_placeholder is not None:
            animate_placeholder.markdown(
                _render_pipeline_html(active_step=1, completed_steps=completed_steps, completed=False),
                unsafe_allow_html=True,
            )

        def _on_step(step_idx: int, _name: str, _stage_ms: float) -> None:
            completed_steps.add(step_idx)
            if animate_steps and animate_placeholder is not None:
                next_active = min(step_idx + 1, len(PIPELINE_STEPS))
                animate_placeholder.markdown(
                    _render_pipeline_html(
                        active_step=next_active,
                        completed_steps=completed_steps,
                        completed=(step_idx == len(PIPELINE_STEPS)),
                    ),
                    unsafe_allow_html=True,
                )
                time.sleep(0.12)

        analysis = engine.analyze_resume(
            resume_text=resume_text,
            top_n=flt["top_n"],
            source_filter="All",
            experience_filter=flt["exp_filter"],
            location_query=flt["location_query"],
            title_query=flt["title_query"],
            intern_fresher_only=flt["intern_fresher_only"],
            strict_intern_only=flt["strict_intern_only"],
            on_step=_on_step,
        )
        st.session_state["last_run_sig"] = run_sig
        st.session_state["cached_analysis"] = analysis
    else:
        analysis = st.session_state["cached_analysis"]

    if animate_placeholder is not None:
        animate_placeholder.markdown(
            _render_pipeline_html(active_step=len(PIPELINE_STEPS), completed_steps={1, 2, 3, 4, 5}, completed=True),
            unsafe_allow_html=True,
        )
    return analysis


def _reset_resume_dependent_state() -> None:
    """Clear downstream widget/cache state when a different resume is analyzed so data never leaks."""
    for key in [
        "cached_analysis",
        "last_run_sig",
        "jr_inspect_select",
        "sg_role_mode",
        "sg_job_select",
        "sg_custom_role_kw",
        "sg_boost_multiselect",
        "sg_mentor_input",
        "lr_role_mode",
        "lr_job_select",
        "lr_cluster_select",
        "lr_custom_role_kw",
    ]:
        st.session_state.pop(key, None)
    for k in list(st.session_state.keys()):
        if str(k).startswith("roadmap_chk_"):
            st.session_state.pop(k, None)


def _navigate_to(page_name: str) -> None:
    st.session_state["nav_page"] = page_name


def _render_dark_prediction_card(analysis: dict, resume_label: str) -> None:
    predicted_cat = _format_category_display(analysis["predicted_category"])
    top_cats = analysis.get("top_categories", [])
    top_conf = top_cats[0]["confidence_pct"] if top_cats else 0.0
    clean_fam = _clean_family_label(analysis["cluster"]["cluster_label"])
    st.markdown(
        f"""
        <div class="dark-prediction-card">
            <div class="dark-pred-top">
                <div>
                    <div class="dark-pred-kicker">PREDICTED RESUME CATEGORY</div>
                    <h2 class="dark-pred-title">{html.escape(predicted_cat)}</h2>
                </div>
                <div class="dark-pred-conf">
                    <strong>{top_conf:.1f}%</strong>
                    <span>LinearSVC proba (calibrated)</span>
                </div>
            </div>
            <div class="dark-pred-sub">
                Active Profile: <b>{html.escape(resume_label)}</b> &nbsp;&middot;&nbsp;
                Closest K-Means Cluster: <b>{html.escape(clean_fam)}</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_dashboard_page(engine: SmartHireRealtimeEngine) -> None:
    """Minimal, focused Home hero with inspiring quotes above the Get Started box."""
    del engine  # Unused on the minimal Home landing view
    st.markdown(
        """
        <div class="sh-quote-banner">
            <div class="sh-quote-kicker"><span class="sh-quote-kicker-icon">&#10022;</span> Career Inspiration</div>
            <div class="sh-quote-grid">
                <div class="sh-quote-item"><span>&ldquo;</span>Your resume is your story &mdash; let data show where it belongs.<span>&rdquo;</span></div>
                <div class="sh-quote-item"><span>&ldquo;</span>Don&rsquo;t apply everywhere. Apply where your skills truly fit.<span>&rdquo;</span></div>
                <div class="sh-quote-item"><span>&ldquo;</span>Every great career move starts with knowing your strengths.<span>&rdquo;</span></div>
            </div>
        </div>
        <div class="sh-page-header sh-home-hero" style="max-width:860px;margin:0.4rem auto 1.4rem auto;padding:2.6rem 2.6rem 2.2rem 2.6rem;border:1px solid #1e1e2a;border-radius:20px;">
            <div class="sh-eyebrow-pill">
                <span class="sh-eyebrow-dot"></span>
                <span>SMART_HIRE &middot; RESUME TO ROLE DISCOVERY</span>
            </div>
            <h1 class="sh-page-title" style="font-size:3rem;line-height:1.08;margin-bottom:1.1rem;">
                Upload Your Resume.<br/>
                Discover Your Exact Job<br/>
                <span class="sh-gradient-text">Category &amp; Role.</span>
            </h1>
            <p class="sh-page-sub" style="font-size:1.06rem;max-width:650px;">
                Click <b style="color:#ffffff;">Get Started</b> to enter the upload section, choose
                <b style="color:#ffffff;">1. PDF</b>, <b style="color:#ffffff;">2. Word</b>, or
                <b style="color:#ffffff;">3. Text</b>, and click <b style="color:#ffffff;">Analyze Resume</b>
                when ready to view your job category plus skills organized into
                <b style="color:#ffffff;">Technical &amp; Domain Skills</b> and <b style="color:#ffffff;">Soft Skills</b>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _, mid_col, _ = st.columns([0.52, 4.0, 0.52])
    with mid_col:
        cta_btn, cta_note = st.columns([1.15, 2.0], vertical_alignment="center")
        with cta_btn:
            if st.button(
                "Get Started →",
                type="primary",
                use_container_width=True,
                key="home_get_started_btn",
            ):
                st.session_state["workspace_started"] = True
                _navigate_to("Resume Analyzer")
                st.rerun()
        with cta_note:
            st.markdown(
                '<div class="sh-home-minimal-note">3 Formats: PDF &middot; Word &middot; Text &nbsp;|&nbsp; 2 Skill Categories &nbsp;|&nbsp; In-Memory &amp; Private</div>',
                unsafe_allow_html=True,
            )


def _render_resume_validation_panel(validation: dict, source_label: str) -> None:
    is_resume = bool(validation.get("is_resume", False))
    doc_type = validation.get("document_type_guess", "Unknown Document")
    flow_status = validation.get("flow_status", "Unknown")
    flow_score = validation.get("flow_score_pct", 0.0)
    mistakes = validation.get("mistakes", [])
    flow_checks = validation.get("flow_checks", [])

    if not is_resume:
        st.error(
            f"❌ **Not a Resume / CV:** `{source_label}` does not look like a valid resume or CV "
            f"(Detected: **{doc_type}**). Please upload an actual resume or CV."
        )
        if mistakes:
            st.markdown("#### Mistakes & Issues Detected")
            for err in mistakes:
                st.markdown(f"- ⚠️ {err}")
    else:
        if flow_status == "Well-Structured":
            st.success(f"✓ **Verified {doc_type}** (`{source_label}`) — Flow Score: **{flow_score:.0f}%** ({flow_status})")
        else:
            st.warning(f"⚠️ **Verified {doc_type} (Needs Flow Improvements)** (`{source_label}`) — Flow Score: **{flow_score:.0f}%**")
        if mistakes:
            with st.expander(f"Resume Mistakes & Improvement Checks ({len(mistakes)} found)", expanded=(flow_status != "Well-Structured")):
                for item in mistakes:
                    st.markdown(f"- ⚠️ {item}")

    if flow_checks:
        flow_df = pd.DataFrame(flow_checks)
        status_map = {"Pass": "✅ Pass", "Missing": "❌ Missing", "Needs Review": "⚠️ Review", "Failed": "❌ Failed"}
        flow_df["Status"] = flow_df["status"].map(lambda s: status_map.get(s, s))
        with st.expander("Resume Flow & Section Order Check", expanded=not is_resume):
            st.dataframe(
                flow_df[["Status", "stage", "detail"]].rename(columns={"stage": "Resume Flow Stage", "detail": "Check Detail"}),
                width="stretch",
                hide_index=True,
            )


def _render_resume_analyzer_page(engine: SmartHireRealtimeEngine) -> None:
    _render_page_header(
        eyebrow="RESUME ANALYZER",
        title="Upload Your Resume to Find Your Job Category & Role",
        subtitle=(
            "Step 1: Choose PDF, Word, or Text. Step 2: Upload or enter your resume. "
            "Step 3: Click Analyze Resume to reveal your job category and 2 skill categories."
        ),
    )

    blocked_validation = None
    replay_clicked = False
    pending_text = ""
    pending_label = ""
    cat = st.session_state.get("ra_upload_category", "pdf")

    up_col, res_col = st.columns([0.96, 1.32], gap="large")
    with up_col:
        with st.container(border=True):
            st.markdown(
                """
                <div class="sh-upload-head">
                    <h3>Upload resume</h3>
                    <p>Select one of the 3 resume categories below</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # 3 Upload Category Selector Buttons
            cc1, cc2, cc3 = st.columns(3)
            with cc1:
                if st.button(
                    "1. PDF\n(.pdf)",
                    key="ra_cat_pdf",
                    type="primary" if cat == "pdf" else "secondary",
                    use_container_width=True,
                ):
                    cat = "pdf"
                    st.session_state["ra_upload_category"] = "pdf"
                    st.rerun()
            with cc2:
                if st.button(
                    "2. Word\n(.docx)",
                    key="ra_cat_word",
                    type="primary" if cat == "word" else "secondary",
                    use_container_width=True,
                ):
                    cat = "word"
                    st.session_state["ra_upload_category"] = "word"
                    st.rerun()
            with cc3:
                if st.button(
                    "3. Text\n(.txt / Paste)",
                    key="ra_cat_text",
                    type="primary" if cat == "text" else "secondary",
                    use_container_width=True,
                ):
                    cat = "text"
                    st.session_state["ra_upload_category"] = "text"
                    st.rerun()

            if cat == "pdf":
                st.markdown(
                    """
                    <div class="sh-drop-banner">
                        <div class="sh-icon-tile" aria-hidden="true">
                            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
                                <path d="M16 16l-4-4-4 4"/><path d="M12 12v9"/><path d="M20.39 18.39A5 5 0 0 0 18 9h-1.26A8 8 0 1 0 3 16.3"/>
                            </svg>
                        </div>
                        <div style="font-weight:700;color:#ffffff;font-size:0.93rem;">Drop your PDF resume here</div>
                        <div style="color:#cbd5e1;font-size:0.8rem;margin-top:0.15rem;">Accepts Adobe PDF (.pdf) &middot; up to 5 MB</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                uploaded_pdf = st.file_uploader(
                    "Upload PDF resume",
                    type=["pdf"],
                    key="ra_file_uploader_pdf",
                    label_visibility="collapsed",
                )
                if uploaded_pdf is not None:
                    pending_text = extract_resume_text(uploaded_pdf)
                    pending_label = uploaded_pdf.name
                    st.success(f"Loaded PDF: `{uploaded_pdf.name}` — click **Analyze Resume** below.")
            elif cat == "word":
                st.markdown(
                    """
                    <div class="sh-drop-banner">
                        <div class="sh-icon-tile" aria-hidden="true">
                            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
                                <path d="M16 16l-4-4-4 4"/><path d="M12 12v9"/><path d="M20.39 18.39A5 5 0 0 0 18 9h-1.26A8 8 0 1 0 3 16.3"/>
                            </svg>
                        </div>
                        <div style="font-weight:700;color:#ffffff;font-size:0.93rem;">Drop your Word resume here</div>
                        <div style="color:#cbd5e1;font-size:0.8rem;margin-top:0.15rem;">Accepts Microsoft Word (.docx) &middot; up to 5 MB</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                uploaded_docx = st.file_uploader(
                    "Upload Word resume",
                    type=["docx"],
                    key="ra_file_uploader_word",
                    label_visibility="collapsed",
                )
                if uploaded_docx is not None:
                    pending_text = extract_resume_text(uploaded_docx)
                    pending_label = uploaded_docx.name
                    st.success(f"Loaded Word file: `{uploaded_docx.name}` — click **Analyze Resume** below.")
            else:
                st.markdown(
                    """
                    <div class="sh-drop-banner">
                        <div class="sh-icon-tile" aria-hidden="true">
                            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
                                <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/>
                            </svg>
                        </div>
                        <div style="font-weight:700;color:#ffffff;font-size:0.93rem;">Upload a .txt file or paste resume text</div>
                        <div style="color:#cbd5e1;font-size:0.8rem;margin-top:0.15rem;">Plain Text (.txt) supported</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                uploaded_txt = st.file_uploader(
                    "Upload TXT resume",
                    type=["txt"],
                    key="ra_file_uploader_txt",
                    label_visibility="collapsed",
                )
                st.markdown('<div class="sh-or-divider">OR PASTE RESUME TEXT</div>', unsafe_allow_html=True)
                pasted = st.text_area(
                    "Paste your resume text",
                    value=st.session_state.get("pasted_resume_text", ""),
                    height=135,
                    placeholder="Paste your CV text here (skills, projects, experience, education)...",
                    key="ra_pasted_area",
                )
                st.session_state["pasted_resume_text"] = pasted
                if uploaded_txt is not None:
                    pending_text = extract_resume_text(uploaded_txt)
                    pending_label = uploaded_txt.name
                    st.success(f"Loaded TXT: `{uploaded_txt.name}` — click **Analyze Resume** below.")
                elif pasted.strip():
                    pending_text = pasted
                    pending_label = "Pasted Resume (Text)"

            # Optional Sample Resume & Options (Collapsed by default)
            with st.expander("Or use Sample Resume & Options", expanded=False):
                sample_keys = list(SAMPLE_RESUMES.keys())
                cur_choice = st.session_state.get("sample_resume_choice", sample_keys[0])
                choice = st.selectbox(
                    "Choose a sample profile",
                    sample_keys,
                    index=sample_keys.index(cur_choice) if cur_choice in sample_keys else 0,
                    key="ra_sample_select",
                )
                if choice != cur_choice:
                    st.session_state["sample_resume_choice"] = choice
                    st.session_state["active_resume_text"] = SAMPLE_RESUMES[choice]
                    st.session_state["active_resume_label"] = choice
                if not pending_text:
                    pending_text = SAMPLE_RESUMES[choice]
                    pending_label = choice

                scope_options = ROLE_SCOPE_OPTIONS
                cur_scope = st.session_state.get("role_scope", scope_options[0])
                st.session_state["role_scope"] = st.selectbox(
                    "Target Career Stage",
                    scope_options,
                    index=scope_options.index(cur_scope) if cur_scope in scope_options else 0,
                    key="ra_role_scope",
                )
                st.session_state["animate_steps"] = st.toggle(
                    "Step-by-step analysis animation",
                    value=st.session_state.get("animate_steps", True),
                    key="ra_animate_toggle",
                )

            pending_sig = hashlib.sha256(f"{cat}|{pending_label}|{pending_text}".encode("utf-8")).hexdigest() if pending_text.strip() else ""

            # Strictly wait until the user clicks Analyze Resume!
            if st.button(
                "Analyze Resume",
                type="primary",
                use_container_width=True,
                key="ra_replay_btn",
                disabled=not bool(pending_text.strip()),
            ):
                replay_clicked = True
                if pending_text.strip():
                    validation = validate_resume_document(pending_text, filename=pending_label or "Resume")
                    if not validation["is_resume"]:
                        blocked_validation = (pending_label or "Resume", validation)
                    else:
                        prev_sig = st.session_state.get("ra_analyzed_sig", "")
                        if pending_sig != prev_sig:
                            _reset_resume_dependent_state()
                        st.session_state["active_resume_text"] = pending_text
                        st.session_state["active_resume_label"] = pending_label or "Uploaded Resume"
                        st.session_state["ra_has_analyzed"] = True
                        st.session_state["ra_analyzed_sig"] = pending_sig

            st.caption("Analysis runs **only after you click Analyze Resume**. Processed strictly in memory.")

    with res_col:
        st.markdown('<div class="sh-results-heading">Analysis results</div>', unsafe_allow_html=True)

        if blocked_validation is not None:
            bad_label, bad_validation = blocked_validation
            _render_resume_validation_panel(bad_validation, bad_label)
            return

        is_ready_and_analyzed = (
            bool(st.session_state.get("ra_has_analyzed", False))
            and bool(pending_sig)
            and st.session_state.get("ra_analyzed_sig") == pending_sig
        )

        if not is_ready_and_analyzed:
            if pending_text.strip() and (
                st.session_state.get("ra_file_uploader_pdf") is not None
                or st.session_state.get("ra_file_uploader_word") is not None
                or st.session_state.get("ra_file_uploader_txt") is not None
                or (cat == "text" and st.session_state.get("pasted_resume_text", "").strip())
            ):
                st.markdown(
                    f"""
                    <div class="sh-ready-results-card">
                        <div class="sh-icon-tile" aria-hidden="true">
                            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                                <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>
                            </svg>
                        </div>
                        <h4>Ready to analyze: {html.escape(pending_label or 'Resume')}</h4>
                        <p>Your resume is loaded and waiting. Click <b>Analyze Resume</b> on the left to reveal your predicted job category &amp; role, <b>Technical &amp; Domain Skills</b>, and <b>Soft Skills</b>.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    """
                    <div class="sh-empty-results-card">
                        <div class="sh-icon-tile" aria-hidden="true">
                            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
                                <path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/><path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/><circle cx="11" cy="11" r="3"/><path d="M16 16l-2.5-2.5"/>
                            </svg>
                        </div>
                        <h4>No resume uploaded yet</h4>
                        <p>Choose <b>1. PDF</b>, <b>2. Word</b>, or <b>3. Text</b> on the left, upload or enter your resume, and click <b>Analyze Resume</b> to view your job category and 2 skill categories.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            return

        pipeline_placeholder = st.empty()
        analysis = _ensure_analysis(engine, animate_placeholder=pipeline_placeholder, force_animate=replay_clicked)
        if analysis is None:
            st.info("Upload a resume (PDF, Word, or Text) on the left and click Analyze Resume.")
            return

        profile = analysis["profile"]
        predicted_cat = analysis["predicted_category"]
        top_cats = analysis["top_categories"]
        intern_readiness = analysis["intern_readiness"]
        active_label = st.session_state.get("active_resume_label", "Active Resume")
        resume_validation = analysis.get("resume_validation") or validate_resume_document(
            st.session_state.get("active_resume_text", ""),
            filename=active_label,
        )

        _render_resume_validation_panel(resume_validation, active_label)
        _render_dark_prediction_card(analysis, active_label)

        # Single-source-of-truth Data Flow Strip showing how every tab stays synced to this resume
        _sg_flow = analysis.get("skill_gap", {})
        _flow_role = _sg_flow.get("target_role_label") or _clean_family_label(_sg_flow.get("cluster_label", ""))
        _n_tech = len(profile.get("technical_skills", []))
        _n_soft = len(profile.get("soft_skills", []))
        _n_proj = len(profile.get("projects", []))
        _n_recs = len(analysis.get("recommendations", []))
        _ready_pct = _sg_flow.get("readiness_pct", 0.0)
        st.markdown(
            f"""
            <div style="display:flex;flex-wrap:wrap;align-items:center;gap:0.45rem;
                        background:#0f0f18;border:1px solid #2e2e48;border-radius:12px;
                        padding:0.7rem 0.95rem;margin:0.75rem 0 0.95rem 0;font-size:0.78rem;color:#e2e8f0;">
                <span style="font-weight:700;color:#a78bfa;letter-spacing:0.05em;margin-right:0.2rem;">DATA FLOW</span>
                <span style="background:#171726;border:1px solid #32324d;border-radius:999px;padding:0.2rem 0.65rem;">1. <b>{_n_tech}</b> tech &middot; <b>{_n_soft}</b> soft &middot; <b>{_n_proj}</b> projects</span>
                <span style="color:#64748b;">&rarr;</span>
                <span style="background:#171726;border:1px solid #32324d;border-radius:999px;padding:0.2rem 0.65rem;">2. Track: <b>{html.escape(str(predicted_cat))}</b></span>
                <span style="color:#64748b;">&rarr;</span>
                <span style="background:rgba(124,58,237,0.22);border:1px solid rgba(196,181,253,0.45);border-radius:999px;padding:0.2rem 0.65rem;color:#ede9fe;">3. Best-Fit: <b>{html.escape(str(_flow_role))}</b></span>
                <span style="color:#64748b;">&rarr;</span>
                <span style="background:#171726;border:1px solid #32324d;border-radius:999px;padding:0.2rem 0.65rem;">4. <b>{_n_recs}</b> matched jobs</span>
                <span style="color:#64748b;">&rarr;</span>
                <span style="background:rgba(16,185,129,0.16);border:1px solid rgba(52,211,153,0.4);border-radius:999px;padding:0.2rem 0.65rem;color:#6ee7b7;">5. Readiness: <b>{_ready_pct:.1f}%</b></span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Two-Category Skills Breakdown (Immediately after Predicted Category)
        sk_col1, sk_col2 = st.columns(2, gap="medium")
        with sk_col1:
            tech_list = profile.get("technical_skills", [])
            chips_tech = "".join(
                f"<span class='skill-chip chip-tech'>{html.escape(str(s))}</span>" for s in tech_list
            ) or "<span style='font-size:0.8rem;color:#94a3b8;'>No technical or domain skills detected.</span>"
            st.markdown(
                f"""
                <div class="sh-skill-cat-card sh-skill-cat-tech">
                    <div class="sh-skill-cat-head">
                        <div class="sh-skill-cat-title">
                            <span class="sh-skill-cat-num">1</span>
                            <span>Technical Skills &amp; Domain Skills</span>
                        </div>
                        <span class="sh-skill-cat-count">{len(tech_list)}</span>
                    </div>
                    <div class="chip-wrap" style="margin:0;">{chips_tech}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with sk_col2:
            soft_list = profile.get("soft_skills", [])
            chips_soft = "".join(
                f"<span class='skill-chip chip-matched'>{html.escape(str(s))}</span>" for s in soft_list
            ) or "<span style='font-size:0.8rem;color:#94a3b8;'>No soft skills explicitly detected.</span>"
            st.markdown(
                f"""
                <div class="sh-skill-cat-card sh-skill-cat-soft">
                    <div class="sh-skill-cat-head">
                        <div class="sh-skill-cat-title">
                            <span class="sh-skill-cat-num is-soft">2</span>
                            <span>Soft Skills</span>
                        </div>
                        <span class="sh-skill-cat-count is-soft">{len(soft_list)}</span>
                    </div>
                    <div class="chip-wrap" style="margin:0;">{chips_soft}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Category 3: Rich Structured Projects Extracted (portfolio-ready cards)
        project_details = profile.get("project_details", [])
        projects_list = profile.get("projects", [])
        proj_cards_html = ""
        portfolio_rows_html = ""
        if project_details:
            card_chunks = []
            summary_chunks = []
            for p_idx, p in enumerate(project_details, start=1):
                p_title = html.escape(str(p.get("title", "Project")))
                p_domain = html.escape(str(p.get("domain", "Software / Engineering")))
                p_dur = str(p.get("duration", "") or "").strip()
                p_client = str(p.get("client", "") or "").strip()
                p_summary = html.escape(str(p.get("summary", "") or ""))
                p_skills = p.get("skills", []) or []
                p_metrics = p.get("metrics", []) or []
                p_highlights = p.get("highlights", []) or []
                p_resp_cnt = int(p.get("responsibility_count", len(p_highlights)))

                meta_items = []
                if p_dur:
                    meta_items.append(f"⏳ {html.escape(p_dur)}")
                if p_client:
                    meta_items.append(f"🏢 Client: <b style='color:#e2e8f0;'>{html.escape(p_client)}</b>")
                if p_resp_cnt:
                    meta_items.append(f"📋 {p_resp_cnt} {'highlight' if p_resp_cnt == 1 else 'highlights'}")
                if p_metrics:
                    meta_items.append(f"📊 <b style='color:#6ee7b7;'>{html.escape(', '.join(p_metrics))}</b>")
                meta_html = " &nbsp;&middot;&nbsp; ".join(meta_items)

                skill_chips = "".join(
                    f"<span class='skill-chip chip-project' style='font-size:0.72rem;padding:0.16rem 0.52rem;'>{html.escape(str(s))}</span>"
                    for s in p_skills[:14]
                )
                extra_sk_note = (
                    f"<span style='font-size:0.72rem;color:#7dd3fc;align-self:center;'>+{len(p_skills) - 14} more</span>"
                    if len(p_skills) > 14
                    else ""
                )
                bullets_li = "".join(
                    f"<li style='margin:0.22rem 0;color:#cbd5e1;font-size:0.8rem;line-height:1.45;'>{html.escape(str(b))}</li>"
                    for b in p_highlights
                )
                bullets_block = (
                    f"<details style='margin-top:0.55rem;' {'open' if p_idx == 1 and len(p_highlights) <= 10 else ''}>"
                    f"<summary style='cursor:pointer;color:#7dd3fc;font-size:0.78rem;font-weight:600;'>"
                    f"Key Responsibilities &amp; Details ({p_resp_cnt})</summary>"
                    f"<ul style='margin:0.45rem 0 0.1rem 1.1rem;padding:0;'>{bullets_li}</ul>"
                    f"</details>"
                    if bullets_li
                    else ""
                )
                card_chunks.append(
                    f"<div style='background:#0f1420;border:1px solid rgba(56,189,248,0.28);border-radius:12px;"
                    f"padding:0.85rem 1rem;margin-top:0.6rem;'>"
                    f"<div style='display:flex;justify-content:space-between;align-items:flex-start;gap:0.6rem;flex-wrap:wrap;'>"
                    f"<div style='font-size:0.95rem;font-weight:700;color:#ffffff;'>"
                    f"<span style='color:#38bdf8;margin-right:0.35rem;'>#{p_idx}</span>{p_title}</div>"
                    f"<span style='background:rgba(14,165,233,0.2);border:1px solid rgba(56,189,248,0.45);"
                    f"color:#bae6fd;border-radius:999px;padding:0.12rem 0.6rem;font-size:0.72rem;font-weight:700;'>"
                    f"{p_domain}</span></div>"
                    + (f"<div style='font-size:0.76rem;color:#94a3b8;margin-top:0.3rem;'>{meta_html}</div>" if meta_html else "")
                    + f"<div style='font-size:0.8rem;color:#cbd5e1;margin-top:0.4rem;line-height:1.45;'>{p_summary}</div>"
                    + (f"<div class='chip-wrap' style='margin:0.5rem 0 0 0;gap:0.32rem;'>{skill_chips}{extra_sk_note}</div>" if skill_chips else "")
                    + bullets_block
                    + "</div>"
                )
                top5_txt = " &middot; ".join(html.escape(str(s)) for s in p_skills[:6])
                summary_chunks.append(
                    f"<div style='font-size:0.77rem;color:#e2e8f0;margin-top:0.22rem;'>"
                    f"<b style='color:#7dd3fc;'>{p_title}</b> &mdash; {p_domain}"
                    + (f" <span style='color:#94a3b8;'>({top5_txt})</span>" if top5_txt else "")
                    + "</div>"
                )
            proj_cards_html = "".join(card_chunks)
            portfolio_rows_html = (
                "<div style='margin-top:0.75rem;padding:0.65rem 0.85rem;border-radius:10px;"
                "background:rgba(15,23,42,0.75);border:1px dashed rgba(56,189,248,0.38);'>"
                "<div style='font-size:0.7rem;font-weight:700;letter-spacing:0.06em;color:#38bdf8;'>"
                "PORTFOLIO SUMMARY (VERIFIED SKILLS ONLY &mdash; ZERO HALLUCINATION)</div>"
                + "".join(summary_chunks)
                + "</div>"
            )
        elif projects_list:
            proj_cards_html = "<div class='chip-wrap' style='margin:0;'>" + "".join(
                f"<span class='skill-chip chip-project'>📁 {html.escape(str(p))}</span>" for p in projects_list
            ) + "</div>"
        else:
            proj_cards_html = "<span style='font-size:0.8rem;color:#94a3b8;'>No dedicated projects section detected in this resume.</span>"

        st.markdown(
            f"""
            <div class="sh-skill-cat-card sh-skill-cat-projects" style="margin-top:0.75rem;">
                <div class="sh-skill-cat-head">
                    <div class="sh-skill-cat-title">
                        <span class="sh-skill-cat-num is-projects">3</span>
                        <span>Projects Extracted</span>
                    </div>
                    <span class="sh-skill-cat-count is-projects">{len(project_details) or len(projects_list)}</span>
                </div>
                {proj_cards_html}
                {portfolio_rows_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

        _render_candidate_details_card(profile)
        _render_salary_benchmark_banner(analysis.get("salary_benchmark"), role_label=_flow_role)

    if blocked_validation is not None or not is_ready_and_analyzed:
        return

    is_experienced = float(profile.get("years_experience", 0.0)) >= 2.0
    readiness_label = "CV Readiness" if is_experienced else "Intern CV Readiness"
    doc_format_label = resume_validation.get("document_type_guess", "Resume")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Career Track", predicted_cat, doc_format_label)
    c2.metric("Technical & Domain Skills", len(profile["technical_skills"]))
    c3.metric("Soft Skills", len(profile["soft_skills"]))
    c4.metric(readiness_label, f"{intern_readiness['checklist_score_pct']}%")

    col_a, col_b = st.columns([1.15, 1.0], gap="large")
    with col_a:
        st.markdown(f"#### {readiness_label} Checklist")
        checklist_df = pd.DataFrame(intern_readiness["checks"])
        checklist_df["Status"] = checklist_df["passed"].map({True: "✅ Pass", False: "⚠️ Improve"})
        st.dataframe(
            checklist_df[["Status", "item", "detail"]].rename(columns={"item": "Criterion", "detail": "Status Detail"}),
            width="stretch",
            hide_index=True,
        )

    with col_b:
        with st.container(border=True):
            st.markdown("#### Top-5 Matching Career Tracks")
            prob_df = pd.DataFrame(top_cats)
            chart = (
                alt.Chart(prob_df)
                .mark_bar(color="#7c3aed", cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
                .encode(
                    x=alt.X("confidence_pct:Q", title="Match %", scale=alt.Scale(domain=[0, 100])),
                    y=alt.Y("category:N", title="Career Track", sort="-x"),
                    tooltip=[alt.Tooltip("category:N", title="Career Track"), alt.Tooltip("confidence_pct:Q", title="Match %")],
                )
                .properties(height=250, background="transparent")
                .configure_axis(labelColor="#cbd5e1", titleColor="#e2e8f0", gridColor="#242433")
                .configure_view(strokeWidth=0)
            )
            st.altair_chart(chart, width="stretch")

        with st.expander("View Resume Text"):
            st.text_area(
                "Resume Content",
                st.session_state.get("active_resume_text", ""),
                height=220,
                label_visibility="collapsed",
                key="ra_preview_text",
            )

        report_md = _build_markdown_report(active_label, analysis, st.session_state["role_scope"])
        st.download_button(
            label="📥 Download Career & Skill-Gap Report (.md)",
            data=report_md,
            file_name="smarthire_intern_report.md",
            mime="text/markdown",
            use_container_width=True,
        )


def _render_job_recommendations_page(engine: SmartHireRealtimeEngine) -> None:
    _render_page_header(
        eyebrow="FIND JOBS",
        title="Discover roles that fit your profile",
        subtitle="Search by keyword or title, then narrow listings by location, experience and job category.",
    )

    with st.container(border=True):
        f1, f2, f3, f4, f5 = st.columns([1.4, 0.9, 1.0, 1.0, 1.0])
        scope_options = ROLE_SCOPE_OPTIONS
        cur_scope = st.session_state.get("role_scope", scope_options[0])
        st.session_state["role_scope"] = f1.selectbox(
            "Career Stage",
            scope_options,
            index=scope_options.index(cur_scope) if cur_scope in scope_options else 0,
            key="jr_role_scope",
        )
        exp_options = ["All", "Fresher", "0 - 1", "1 - 3", "2 - 5", "Senior (5+ yrs)"]
        cur_exp = st.session_state.get("exp_filter", "All")
        st.session_state["exp_filter"] = f2.selectbox(
            "Experience",
            exp_options,
            index=exp_options.index(cur_exp) if cur_exp in exp_options else 0,
            key="jr_exp_filter",
        )
        st.session_state["location_query"] = f3.text_input(
            "Location",
            value=st.session_state.get("location_query", ""),
            placeholder="e.g., Bengaluru",
            key="jr_location",
        )
        st.session_state["title_query"] = f4.text_input(
            "Role Keyword",
            value=st.session_state.get("title_query", ""),
            placeholder="e.g., Python, Data",
            key="jr_keyword",
        )
        st.session_state["top_n"] = f5.slider(
            "Top Results",
            min_value=5,
            max_value=25,
            value=int(st.session_state.get("top_n", 10)),
            step=1,
            key="jr_top_n",
        )

    analysis = _ensure_analysis(engine)
    if analysis is None:
        st.info("Select or upload a resume in Resume Analyzer first.")
        return

    rec_df = analysis["recommendations_df"]
    role_scope = st.session_state["role_scope"]
    top_n = st.session_state["top_n"]
    _jr_role = analysis.get("skill_gap", {}).get("target_role_label") or ""
    _render_salary_benchmark_banner(analysis.get("salary_benchmark"), role_label=_jr_role)

    st.subheader(f"Top {top_n} Recommended Roles — {role_scope}")
    if rec_df.empty:
        st.warning("No roles matched your active filters. Try broadening Location, Keyword, or Career Stage.")
        return

    # 2-Column Match Cards Grid (matching video layout)
    rows = rec_df.to_dict(orient="records")
    for i in range(0, len(rows), 2):
        c_left, c_right = st.columns(2, gap="medium")
        for col, job in zip((c_left, c_right), rows[i : i + 2]):
            skills = job.get("job_skills", [])[:5]
            chips_html = "".join(f"<span class='skill-chip chip-tech'>{html.escape(str(s))}</span>" for s in skills)
            sal_disp = str(job.get("salary_display") or "Not Disclosed")
            sal_is_disclosed = sal_disp != "Not Disclosed"
            sal_style = (
                "background:rgba(16,185,129,0.18);border:1px solid rgba(52,211,153,0.45);color:#6ee7b7;"
                if sal_is_disclosed
                else "background:#171724;border:1px solid #2e2e44;color:#94a3b8;"
            )
            with col:
                st.markdown(
                    f"""
                    <div class="job-card-sh">
                        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:0.75rem;">
                            <div>
                                <div style="font-size:1.05rem;font-weight:700;color:#ffffff;">{html.escape(str(job['Title']))}</div>
                                <div style="font-size:0.86rem;color:#c4b5fd;font-weight:500;margin-top:0.15rem;">{html.escape(str(job['Company']))}</div>
                            </div>
                            <span class="job-match-pill">{round(float(job['match_score_pct']))}% MATCH</span>
                        </div>
                        <div style="font-size:0.82rem;color:#e2e8f0;margin:0.55rem 0;">
                            📍 {html.escape(str(job['Location']))} &nbsp;&middot;&nbsp;
                            ⏳ {html.escape(str(job['ExperienceLevel']))} &nbsp;&middot;&nbsp;
                            ⚡ Fit: <b style="color:#6ee7b7;">{job['fit_score_pct']}% ({html.escape(str(job['fit_verdict']))})</b>
                        </div>
                        <div style="margin:0.35rem 0 0.55rem 0;">
                            <span style="{sal_style}display:inline-block;padding:0.18rem 0.62rem;border-radius:999px;font-size:0.76rem;font-weight:700;">
                                💰 {html.escape(sal_disp)}
                            </span>
                        </div>
                        <div style="font-size:0.84rem;color:#cbd5e1;margin-bottom:0.6rem;line-height:1.45;">
                            {html.escape(str(job.get('Responsibilities', ''))[:140])}...
                        </div>
                        <div class="chip-wrap">{chips_html}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with st.expander("Full Ranked Table & Role Inspector", expanded=False):
        _tbl_cols = [
            "Title", "Company", "Location", "ExperienceLevel",
        ]
        if "salary_display" in rec_df.columns:
            _tbl_cols.append("salary_display")
        _tbl_cols += ["match_score_pct", "fit_score_pct", "fit_verdict", "skill_coverage_pct"]
        display_df = rec_df[_tbl_cols].rename(columns={
            "ExperienceLevel": "Experience",
            "salary_display": "Salary",
            "match_score_pct": "Match %",
            "fit_score_pct": "Fit Score %",
            "fit_verdict": "Shortlist Verdict",
            "skill_coverage_pct": "Skill Coverage %",
        })
        st.dataframe(display_df, width="stretch", hide_index=True)

        selected_idx = st.selectbox(
            "Select a recommended role to inspect",
            options=list(range(len(rec_df))),
            format_func=lambda i: f"{rec_df.iloc[i]['Title']} — {rec_df.iloc[i]['Company']} ({rec_df.iloc[i]['fit_score_pct']}% Fit)",
            key="jr_inspect_select",
        )
        sel = rec_df.iloc[selected_idx]
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Shortlist Fit Score", f"{sel['fit_score_pct']}%", sel["fit_verdict"])
        m2.metric("Overall Match", f"{sel['match_score_pct']}%")
        m3.metric("Skill Coverage", f"{sel['skill_coverage_pct']}%")
        m4.metric("Required Exp", str(sel["ExperienceLevel"]))
        m5.metric("Salary", str(sel.get("salary_display") or "Not Disclosed"))

        sc1, sc2 = st.columns(2)
        with sc1:
            st.markdown("**Matched Skills**")
            _render_skill_chips(sel["matched_skills"], variant="matched", empty_text="None matched")
        with sc2:
            st.markdown("**Skills to Add for This Role**")
            _render_skill_chips(sel["missing_skills"], variant="missing", empty_text="None — great match!")
        st.write(sel["Responsibilities"])


def _set_mentor_question(question: str) -> None:
    st.session_state["sg_mentor_input"] = question


def _render_skill_gap_page(engine: SmartHireRealtimeEngine) -> None:
    _render_page_header(
        eyebrow="SKILL GAP ANALYSIS",
        title="See exactly what stands between you and your next role",
        subtitle="Compare your skills against real job requirements, inspect priority gaps, and ask the Career Mentor.",
    )

    analysis = _ensure_analysis(engine)
    if analysis is None:
        st.info("Select or upload a resume in Resume Analyzer first.")
        return

    skill_gap = analysis["skill_gap"]
    intern_readiness = analysis["intern_readiness"]
    recs = analysis.get("recommendations", [])
    best_fit_role = skill_gap.get("target_role_label") or _clean_family_label(skill_gap["cluster_label"])
    resume_text = st.session_state.get("active_resume_text", "")
    flt = _get_active_filters()

    # Let users switch Skill Gap Analysis between Auto (best-fit from matched jobs), a recommended job, or a custom role
    with st.container(border=True):
        sg_c1, sg_c2 = st.columns([1.0, 1.35], gap="large")
        sg_mode = sg_c1.selectbox(
            "Target Role Mode",
            ["Auto (Best-Fit from Resume)", "By Recommended Job", "Search Custom Role"],
            key="sg_role_mode",
        )
        active_gap = skill_gap
        display_role = best_fit_role
        if sg_mode == "Auto (Best-Fit from Resume)":
            sg_c2.caption("Anchored to your top matching job postings — switch modes to compare against any other role.")
            sg_c2.markdown(f"**Best-Fit Role:** `{best_fit_role}`")
        elif sg_mode == "By Recommended Job" and recs:
            sg_jidx = sg_c2.selectbox(
                "Choose a Recommended Role",
                options=list(range(len(recs))),
                format_func=lambda i: f"{recs[i]['Title']} — {recs[i]['Company']} ({recs[i]['fit_score_pct']}% Fit)",
                key="sg_job_select",
            )
            sel_job = recs[sg_jidx]
            display_role = str(sel_job["Title"])
            active_gap = {
                "cluster_label": display_role,
                "target_role_label": display_role,
                "benchmark_skills": list(sel_job.get("job_skills", [])),
                "matched_skills": list(sel_job.get("matched_skills", [])),
                "missing_skills": list(sel_job.get("missing_skills", [])),
                "readiness_pct": float(sel_job.get("skill_coverage_pct", 0.0)),
                "recommendations": [
                    f"Focus on closing {', '.join(sel_job.get('missing_skills', [])[:5])} to strengthen your match for {display_role}."
                ] if sel_job.get("missing_skills") else [f"Strong match! You already cover all listed skills for {display_role}."],
            }
        elif sg_mode == "Search Custom Role":
            st.session_state.setdefault("sg_custom_role_kw", "Embedded Test Engineer")
            custom_role = sg_c2.text_input(
                "Enter Target Role Keyword",
                placeholder="e.g., Embedded Test Engineer, QA Engineer, Data Analyst",
                key="sg_custom_role_kw",
            ).strip()
            if custom_role:
                custom_res = engine.analyze_custom_role(resume_text=resume_text, role_query=custom_role)
                if custom_res["matched_jobs_count"] > 0:
                    display_role = _format_role_title(custom_role)
                    active_gap = custom_res["skill_gap"]
                    sg_c2.caption(f"Compared against **{custom_res['matched_jobs_count']}** matching job postings.")
                else:
                    sg_c2.warning(f"No matching jobs found for '{custom_role}'. Showing your best-fit role instead.")

    cov_pct = float(active_gap["readiness_pct"])
    req_cnt = len(active_gap.get("benchmark_skills", []))
    matched_cnt = len(active_gap.get("matched_skills", []))
    missing_cnt = len(active_gap.get("missing_skills", []))

    st.markdown(
        f"""
        <div class="coverage-hero-box">
            <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:0.6rem;">
                <div>
                    <div style="font-size:0.7rem;font-weight:700;letter-spacing:0.08em;color:#a78bfa;">SKILL COVERAGE</div>
                    <div style="font-size:1.3rem;font-weight:800;color:#ffffff;">{html.escape(display_role)}</div>
                </div>
                <span class="roadmap-badge">● REAL JOB SKILLS</span>
            </div>
            <div style="margin-top:0.5rem;display:flex;align-items:baseline;gap:0.6rem;">
                <span style="font-size:2.2rem;font-weight:800;color:#ffffff;">{cov_pct:.0f}%</span>
                <span style="font-size:0.86rem;color:#cbd5e1;">Role skill benchmark coverage</span>
            </div>
            <div class="purple-bar-track"><div class="purple-bar-fill" style="width:{min(100, max(4, cov_pct))}%;"></div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    g1, g2, g3, g4 = st.columns(4)
    g1.metric("Benchmark Skills", req_cnt)
    g2.metric("Matched", matched_cnt)
    g3.metric("Missing", missing_cnt)
    g4.metric("Top Role Fit Score", f"{intern_readiness['top_job_fit_pct']}%")

    from src.salary_utils import compute_role_salary_benchmark
    _sg_sal_bm = analysis.get("salary_benchmark") if display_role == best_fit_role else compute_role_salary_benchmark(
        engine.jobs_df, role_query=display_role, exp_years=float(analysis.get("profile", {}).get("years_experience", 0.0))
    )
    _render_salary_benchmark_banner(_sg_sal_bm, role_label=display_role)

    col_m, col_miss = st.columns(2, gap="large")
    with col_m:
        with st.container(border=True):
            st.markdown(f"#### 🟢 Matched Skills ({matched_cnt})")
            _render_skill_chips(active_gap["matched_skills"], variant="matched", empty_text="None detected yet.")
    with col_miss:
        with st.container(border=True):
            st.markdown(f"#### 🟡 Missing Skills ({missing_cnt})")
            _render_skill_chips(active_gap["missing_skills"], variant="missing", empty_text="No major gaps detected!")

    with st.container(border=True):
        st.markdown("#### ⚡ What-If Skill Booster")
        st.caption("Select skills you plan to learn or add to your CV to preview how your readiness and fit scores improve.")
        suggested_missing = active_gap.get("missing_skills", [])
        extra_suggestions = ["Docker", "AWS", "Power BI", "Flask", "FastAPI", "React", "Git", "SQL", "Tableau"]
        candidate_options = list(dict.fromkeys(suggested_missing + extra_suggestions))

        selected_boost_skills = st.multiselect(
            "Preview adding skills:",
            options=candidate_options,
            default=suggested_missing[:2] if suggested_missing else [],
            key="sg_boost_multiselect",
        )
        if selected_boost_skills:
            sim = engine.simulate_skill_boost(
                resume_text=resume_text,
                added_skills=selected_boost_skills,
                top_n=flt["top_n"],
                source_filter="All",
                experience_filter=flt["exp_filter"],
                location_query=flt["location_query"],
                title_query=flt["title_query"],
                intern_fresher_only=flt["intern_fresher_only"],
                strict_intern_only=flt["strict_intern_only"],
            )
            deltas = sim["deltas"]
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Projected Readiness", f"{deltas['readiness_pct_after']}%", f"{deltas['readiness_delta']:+.1f}%")
            s2.metric("Projected Top Fit", f"{deltas['top_fit_pct_after']}%", f"{deltas['top_fit_delta']:+.1f}%")
            s3.metric("Projected Avg Fit", f"{deltas['avg_fit_pct_after']}%", f"{deltas['avg_fit_delta']:+.1f}%")
            s4.metric("Projected Avg Match", f"{deltas['avg_match_pct_after']}%", f"{deltas['avg_match_delta']:+.1f}%")

    st.markdown("#### Actionable Recommendations")
    for rec in active_gap.get("recommendations", []):
        st.write(f"- {rec}")

    st.divider()
    st.subheader("💬 Career Mentor")
    st.caption("Ask questions about missing skills, role readiness, or target career paths.")
    st.session_state.setdefault("sg_mentor_input", "")
    q_col1, q_col2, q_col3 = st.columns(3)
    q_col1.button("What skills am I missing?", use_container_width=True, key="sg_q1", on_click=_set_mentor_question, args=("What skills am I missing?",))
    q_col2.button("Which job family fits me best?", use_container_width=True, key="sg_q2", on_click=_set_mentor_question, args=("Which job family fits me best?",))
    q_col3.button("Missing skills for Data Analyst?", use_container_width=True, key="sg_q3", on_click=_set_mentor_question, args=("What skills am I missing for Data Analyst?",))

    user_q = st.text_input("Ask a question", placeholder="e.g., What skills am I missing for Python Developer?", key="sg_mentor_input")
    if user_q.strip():
        st.markdown(engine.ask_mentor(user_q, analysis))


def _render_learning_roadmap_page(engine: SmartHireRealtimeEngine) -> None:
    _render_page_header(
        eyebrow="LEARNING ROADMAP",
        title="Prioritized upskilling milestones",
        subtitle="A structured learning plan anchored to your missing skills and real job market demand.",
    )

    analysis = _ensure_analysis(engine)
    if analysis is None:
        st.info("Select or upload a resume in Resume Analyzer first.")
        return

    profile = analysis["profile"]
    skill_gap = analysis["skill_gap"]
    recs = analysis["recommendations"]
    clean_family = skill_gap.get("target_role_label") or _clean_family_label(skill_gap["cluster_label"])
    flt = _get_active_filters()
    resume_text = st.session_state.get("active_resume_text", "")

    with st.container(border=True):
        rc1, rc2 = st.columns([1.0, 1.35], gap="large")
        role_mode = rc1.selectbox(
            "Target Role Mode",
            ["Auto (Best-Fit from Resume)", "By Job Family", "By Recommended Job", "Search Custom Role"],
            key="lr_role_mode",
        )

        target_label = clean_family
        target_scope_key = "auto"
        active_readiness = float(skill_gap["readiness_pct"])
        active_missing = list(skill_gap.get("missing_skills", []))
        active_recs = recs
        benchmark_skills = list(skill_gap.get("benchmark_skills", []))
        target_jobs_df = pd.DataFrame()
        demand_counts: dict[str, int] = {}
        demand_total = max(len(recs), 1)
        use_anchored_sim = False

        if role_mode == "Auto (Best-Fit from Resume)":
            rc2.caption("Automatically targeting your resume's best-fit role family. Switch modes on the left to target any other role.")
            rc2.markdown(f"**Current Target:** `{clean_family}`")
        elif role_mode == "By Job Family":
            cluster_profiles = engine.clustering_bundle.get("cluster_profiles", {})
            cluster_ids = sorted(cluster_profiles.keys())
            sel_cid = rc2.selectbox(
                "Choose Target Job Family",
                options=cluster_ids,
                format_func=lambda cid: f"{_clean_family_label(cluster_profiles[cid].get('label', ''))} (Track #{cid + 1})",
                key="lr_cluster_select",
            )
            chosen_cluster = cluster_profiles[sel_cid]
            benchmark_skills = normalize_skill_list(chosen_cluster.get("top_skills", []))[:15]
            _, missing_bench, cov, _ = compute_skill_overlap(profile["technical_skills"], benchmark_skills)
            target_label = _clean_family_label(chosen_cluster.get("label", ""))
            target_scope_key = f"family_{sel_cid}"
            active_readiness = round(cov * 100.0, 1)
            active_missing = list(missing_bench)
            target_jobs_df = engine.get_cluster_sample_jobs(sel_cid, resume_text=resume_text, max_jobs=25)
            active_recs = target_jobs_df.to_dict(orient="records") if not target_jobs_df.empty else []
            demand_total = max(len(active_recs), 1)
            use_anchored_sim = True
        elif role_mode == "By Recommended Job":
            if recs:
                sel_job_idx = rc2.selectbox(
                    "Choose a Recommended Role",
                    options=list(range(len(recs))),
                    format_func=lambda i: f"{recs[i]['Title']} — {recs[i]['Company']} ({recs[i]['fit_score_pct']}% Fit)",
                    key="lr_job_select",
                )
                sel_job = recs[sel_job_idx]
                target_label = str(sel_job["Title"])
                target_scope_key = f"job_{sel_job.get('JobID', sel_job_idx)}_{sel_job_idx}"
                benchmark_skills = list(sel_job.get("job_skills", []))
                active_readiness = float(sel_job.get("skill_coverage_pct", 0.0))
                active_missing = list(sel_job.get("missing_skills", []))
                active_recs = [sel_job]
                target_jobs_df = pd.DataFrame([sel_job])
                demand_total = 1
                use_anchored_sim = True
            else:
                rc2.warning("No recommended jobs available under current filters.")
                st.info("Adjust filters in Find Jobs or pick another Target Role Mode to generate a roadmap.")
                return
        else:
            st.session_state.setdefault("lr_custom_role_kw", "Data Analyst")
            custom_kw = rc2.text_input(
                "Enter Target Role Keyword",
                placeholder="e.g., Data Analyst, Prompt Engineer, Python Developer, Java, DevOps, UI/UX",
                key="lr_custom_role_kw",
            ).strip()
            if not custom_kw:
                rc2.info("Enter a target role keyword above to build your custom roadmap.")
                return
            custom_res = engine.analyze_custom_role(resume_text=resume_text, role_query=custom_kw)
            if custom_res["matched_jobs_count"] == 0:
                rc2.warning(
                    f"No matching jobs found for '{custom_kw}'. Try a standard role keyword like "
                    "Data Analyst, Python Developer, Java Developer, Frontend Developer, DevOps, or HR."
                )
                return
            target_label = _format_role_title(custom_kw)
            target_scope_key = f"custom_{custom_kw.lower()}"
            clean_target_family = _clean_family_label(custom_res["target_cluster"].get("label", ""))
            rc2.caption(
                f"Matched **{custom_res['matched_jobs_count']:,}** postings for **{target_label}** · "
                f"Closest role family: **{clean_target_family}**"
            )
            role_gap = custom_res["skill_gap"]
            benchmark_skills = list(custom_res["benchmark_skills"])
            active_readiness = float(role_gap["readiness_pct"])
            active_missing = list(role_gap.get("missing_skills", []))
            demand_counts = dict(custom_res["skill_demand_counts"])
            demand_total = max(int(custom_res["demand_total_jobs"]), 1)
            target_jobs_df = custom_res["recommendations_df"]
            active_recs = custom_res["recommendations"]
            use_anchored_sim = True

    if not demand_counts:
        for job in active_recs:
            seen_job_sk = set()
            for sk in job.get("missing_skills", []):
                low = str(sk).strip().lower()
                if not low or low in seen_job_sk:
                    continue
                seen_job_sk.add(low)
                demand_counts[sk] = demand_counts.get(sk, 0) + 1

    demand_counts_lower = {k.strip().lower(): v for k, v in demand_counts.items()}
    skill_pool = list(active_missing) if use_anchored_sim else list(dict.fromkeys(active_missing + list(demand_counts.keys())))
    ordered_skills = sorted(
        skill_pool,
        key=lambda s: (
            -demand_counts_lower.get(s.strip().lower(), 0),
            active_missing.index(s) if s in active_missing else 999,
        ),
    )

    r1, r2, r3 = st.columns(3)
    r1.metric("Target Role", target_label)
    r2.metric("Skills to Close", len(ordered_skills))
    r3.metric("Current Readiness", f"{active_readiness}%")

    if not ordered_skills:
        st.success(f"Your profile already covers the required skills for {target_label}! Focus on portfolio projects and mock interviews.")
        return

    st.markdown("### Interactive Roadmap Progress")
    st.caption("Check off skills as you learn them to preview your projected readiness & shortlist fit score.")

    learned_skills = []
    phase_1 = ordered_skills[:3]
    phase_2 = ordered_skills[3:7]
    phase_3 = ordered_skills[7:]

    phases = [
        ("Phase 1 · Weeks 1–2: High-Impact Core Gaps", phase_1),
        ("Phase 2 · Weeks 3–5: Stack & Tooling Depth", phase_2),
        ("Phase 3 · Weeks 6+: Differentiators & Specialization", phase_3),
    ]

    for phase_title, skills_in_phase in phases:
        if not skills_in_phase:
            continue
        st.markdown(f"#### {phase_title}")
        for idx, sk in enumerate(skills_in_phase):
            track, deliverable = _lookup_learning_guide(sk)
            demand = demand_counts_lower.get(sk.strip().lower(), 0)
            demand_label = f"Requested in {demand}/{demand_total} matched jobs" if demand else "Role benchmark skill"

            c_chk, c_card = st.columns([0.1, 0.9])
            with c_chk:
                checked = st.checkbox(
                    sk,
                    value=False,
                    key=f"roadmap_chk_{role_mode}_{target_scope_key}_{sk}_{idx}",
                    label_visibility="collapsed",
                )
                if checked:
                    learned_skills.append(sk)
            with c_card:
                st.markdown(
                    f"""
                    <div class="roadmap-card">
                        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;">
                            <div style="font-size:0.98rem;font-weight:700;color:#ffffff;">{html.escape(sk)}</div>
                            <div>
                                <span class="roadmap-badge">{html.escape(track)}</span>
                                <span class="roadmap-badge" style="margin-left:0.35rem;">{html.escape(demand_label)}</span>
                            </div>
                        </div>
                        <div style="font-size:0.86rem;color:#cbd5e1;margin-top:0.45rem;">
                            <b>Hands-on Milestone:</b> {html.escape(deliverable)}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    preview_skills = learned_skills if learned_skills else phase_1
    if use_anchored_sim:
        sim = engine.simulate_target_skill_boost(
            resume_text=resume_text,
            added_skills=preview_skills,
            benchmark_skills=benchmark_skills,
            target_jobs_df=target_jobs_df,
        )
    else:
        sim = engine.simulate_skill_boost(
            resume_text=resume_text,
            added_skills=preview_skills,
            top_n=flt["top_n"],
            source_filter="All",
            experience_filter=flt["exp_filter"],
            location_query=flt["location_query"],
            title_query=flt["title_query"],
            intern_fresher_only=flt["intern_fresher_only"],
            strict_intern_only=flt["strict_intern_only"],
        )
    deltas = sim["deltas"]
    label_note = (
        f"Completed skills selected ({len(learned_skills)}): {', '.join(learned_skills)}"
        if learned_skills
        else f"Previewing completion of Phase 1 ({', '.join(phase_1)})"
    )
    st.info(label_note)
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Projected Readiness", f"{deltas['readiness_pct_after']}%", f"{deltas['readiness_delta']:+.1f}%")
    p2.metric("Projected Top Fit", f"{deltas['top_fit_pct_after']}%", f"{deltas['top_fit_delta']:+.1f}%")
    p3.metric("Projected Avg Fit", f"{deltas['avg_fit_pct_after']}%", f"{deltas['avg_fit_delta']:+.1f}%")
    p4.metric("Projected Avg Match", f"{deltas['avg_match_pct_after']}%", f"{deltas['avg_match_delta']:+.1f}%")


def _render_model_information_page(engine: SmartHireRealtimeEngine) -> None:
    _render_page_header(
        eyebrow="ABOUT SMARTHIRE",
        title="Making Career Discovery Smarter",
        subtitle=(
            "SmartHire helps job seekers understand where their resume fits today and what to do next — "
            "using transparent, traditional machine learning rather than generative AI."
        ),
    )

    metrics = _load_metrics_summary()
    analysis = _ensure_analysis(engine)
    cluster_summary = engine.get_cluster_map_summary(sample_per_cluster=45)

    dataset_info = metrics.get("dataset", {})
    clf_info = metrics.get("classifier", {})
    rec_info = metrics.get("recommender", {})
    clu_info = metrics.get("clustering", {})
    fit_info = metrics.get("fit_predictor", {})

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Selected K (Clusters)", str(cluster_summary.get("chosen_k", 16)))
    k2.metric("Silhouette Score", f"{cluster_summary.get('final_silhouette', 0.1654):.4f}")
    k3.metric("Jobs Clustered", f"{len(engine.jobs_df):,}", f"{engine.intern_role_count:,} intern/entry")
    k4.metric("TF-IDF Features", f"{rec_info.get('n_features', 30000):,}", str(fit_info.get("best_model", "XGBoost")))

    tab_clusters, tab_arch, tab_bench, tab_feat, tab_latency, tab_figs = st.tabs([
        "Job Market Cluster Map",
        "System Architecture",
        "Model Benchmarks",
        "Fit Feature Importance",
        "Live Inference Latency",
        "Evaluation Plots",
    ])

    with tab_clusters:
        c_scat, c_sil = st.columns(2, gap="large")
        with c_scat:
            st.markdown("#### 2D TruncatedSVD Projection")
            pts_df = pd.DataFrame(cluster_summary.get("scatter_points", []))
            if not pts_df.empty:
                pts_df["Cluster"] = pts_df["cluster_id"].map(lambda c: f"Cluster {c}")
                scatter = (
                    alt.Chart(pts_df)
                    .mark_circle(size=36, opacity=0.78)
                    .encode(
                        x=alt.X("x:Q", title="SVD Dim 1"),
                        y=alt.Y("y:Q", title="SVD Dim 2"),
                        color=alt.Color("Cluster:N", legend=None),
                        tooltip=["Cluster:N", "title:N"],
                    )
                    .properties(height=280, background="transparent")
                    .configure_axis(labelColor="#475569", titleColor="#64748b", gridColor="#e2e8f0")
                    .configure_view(strokeWidth=0)
                )
                st.altair_chart(scatter, width="stretch")
        with c_sil:
            st.markdown("#### Silhouette Score by Cluster Count (k)")
            keval_df = pd.DataFrame(cluster_summary.get("k_eval", []))
            if not keval_df.empty:
                keval_df["k_label"] = keval_df["k"].map(lambda k: f"k={k}")
                keval_df["is_best"] = keval_df["k"] == cluster_summary.get("chosen_k", 16)
                sil_chart = (
                    alt.Chart(keval_df)
                    .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
                    .encode(
                        x=alt.X("silhouette:Q", title="Silhouette Score"),
                        y=alt.Y("k_label:N", title="k", sort=None),
                        color=alt.condition(alt.datum.is_best, alt.value("#7c3aed"), alt.value("#cbd5e1")),
                        tooltip=["k_label:N", alt.Tooltip("silhouette:Q", format=".4f")],
                    )
                    .properties(height=280, background="transparent")
                    .configure_axis(labelColor="#475569", titleColor="#64748b", gridColor="#e2e8f0")
                    .configure_view(strokeWidth=0)
                )
                st.altair_chart(sil_chart, width="stretch")

        st.markdown("#### Discovered K-Means Job Clusters")
        clusters = cluster_summary.get("clusters", [])
        for i in range(0, len(clusters), 3):
            cols = st.columns(3, gap="medium")
            for col, cl in zip(cols, clusters[i : i + 3]):
                with col:
                    st.markdown(
                        f"""
                        <div class="cluster-mini-card">
                            <div style="display:flex;justify-content:space-between;font-size:0.72rem;font-weight:700;color:#a78bfa;">
                                <span>CLUSTER {cl['cluster_id']}</span>
                                <span>{cl['size']:,} jobs</span>
                            </div>
                            <div style="font-size:0.95rem;font-weight:700;color:#ffffff;margin:0.3rem 0;">{html.escape(cl['label'])}</div>
                            <div style="font-size:0.78rem;color:#cbd5e1;"><b>Top skills:</b> {html.escape(', '.join(cl.get('top_skills', [])[:5]))}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    with tab_arch:
        st.markdown("#### End-to-End Classical ML System Architecture")
        st.caption(
            "Dual-surface architecture (Streamlit Web Portal + FastAPI REST API) backed by a singleton in-memory ML engine, "
            "strict resume flow validation, and a 6-stage offline training pipeline."
        )
        arch_fig = FIGURES_DIR / "08_system_architecture.png"
        if arch_fig.exists():
            st.image(str(arch_fig), caption="SmartHire 5-Layer Architecture — Zero-LLM Classical ML Pipeline", use_container_width=True)

        arch_c1, arch_c2 = st.columns(2, gap="large")
        with arch_c1:
            st.markdown("##### 5-Layer Subsystem Map")
            layers_df = pd.DataFrame([
                {"Layer": "1. Presentation & API", "Modules": "landing/, app/streamlit_app.py, api/main.py", "Role": "Violet/Slate Web App, Streamlit Portal & REST API"},
                {"Layer": "2. Parsing & Guardrails", "Modules": "src/parsing/resume_parser.py", "Role": "PDF/DOCX/TXT extraction & 10-rule non-resume validator"},
                {"Layer": "3. Real-Time Engine", "Modules": "src/realtime_engine.py, src/models/*.py", "Role": "5-stage scoring, What-If simulator & rule-based mentor"},
                {"Layer": "4. Persisted Store", "Modules": "models/*.pkl, data/processed/*.csv", "Role": "Serialized models & 24,918-job corpus"},
                {"Layer": "5. Offline Pipeline", "Modules": "src/train_pipeline.py, evaluate.py, generate_report.py", "Role": "ETL merge, model training, 8 plots & PDF report"},
            ])
            st.dataframe(layers_df, width="stretch", hide_index=True)
        with arch_c2:
            st.markdown("##### Real-Time FastAPI Service Endpoints")
            api_df = pd.DataFrame([
                {"Endpoint": "GET /health", "Purpose": "Corpus counts, intern/entry totals & engine readiness"},
                {"Endpoint": "POST /api/v1/analyze", "Purpose": "Full 5-stage JSON CV analysis & HTTP 400 validation"},
                {"Endpoint": "POST /api/v1/upload", "Purpose": "Multipart PDF/DOCX/TXT upload extraction & scoring"},
                {"Endpoint": "GET /api/v1/jobs & POST /rank", "Purpose": "Corpus search & resume TF-IDF cosine ranking"},
                {"Endpoint": "POST /api/v1/skill-gap", "Purpose": "Priority-weighted real job skill coverage & gaps"},
                {"Endpoint": "GET /api/v1/clusters", "Purpose": "Live K-Means cluster map & 2D TruncatedSVD points"},
            ])
            st.dataframe(api_df, width="stretch", hide_index=True)

    with tab_bench:
        c_left, c_right = st.columns(2, gap="large")
        with c_left:
            st.markdown("#### Model A — Resume Category Classifier")
            clf_df = pd.DataFrame(clf_info.get("comparison", []))
            if not clf_df.empty:
                st.dataframe(clf_df, width="stretch", hide_index=True)
            p_at_k = rec_info.get("precision_at_k", {})
            st.caption(
                f"Recommender: {rec_info.get('n_features', 30000):,}-feature TF-IDF + Cosine Similarity "
                f"| P@5 = {p_at_k.get('P@5', 'N/A')} | P@10 = {p_at_k.get('P@10', 'N/A')} "
                f"| Clustering k = {clu_info.get('chosen_k', 16)} (Silhouette {clu_info.get('final_silhouette', 'N/A')})"
            )
        with c_right:
            st.markdown("#### Model B — Shortlisting Fit Predictor")
            fit_df = pd.DataFrame(fit_info.get("comparison", []))
            if not fit_df.empty:
                st.dataframe(fit_df, width="stretch", hide_index=True)
            st.caption(
                f"Evaluated on {fit_info.get('total_pairs', 0):,} (resume, job) pairs "
                f"(train: {fit_info.get('train_size', 0):,}, test: {fit_info.get('test_size', 0):,})."
            )

    with tab_feat:
        st.markdown("#### Shortlisting Fit Feature Importances")
        fi = fit_info.get("feature_importances", {})
        if fi:
            fi_df = pd.DataFrame([{"Feature": k, "Importance": v} for k, v in fi.items()])
            fi_chart = (
                alt.Chart(fi_df)
                .mark_bar(color="#7c3aed", cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
                .encode(
                    x=alt.X("Importance:Q", title="Relative Importance"),
                    y=alt.Y("Feature:N", title="Feature", sort="-x"),
                    tooltip=["Feature:N", alt.Tooltip("Importance:Q", format=".4f")],
                )
                .properties(height=340, background="transparent")
                .configure_axis(labelColor="#cbd5e1", titleColor="#e2e8f0", gridColor="#242433")
                .configure_view(strokeWidth=0)
            )
            st.altair_chart(fi_chart, width="stretch")
        else:
            st.info("Feature importance data not found in metrics summary.")

    with tab_latency:
        st.markdown("#### Live Real-Time Pipeline Latency (Latest Run)")
        if analysis and "latency_ms" in analysis:
            lat = analysis["latency_ms"]
            l1, l2, l3, l4, l5, l6 = st.columns(6)
            l1.metric("Parse", f"{lat['parse_ms']:.1f} ms")
            l2.metric("Classifier", f"{lat['classifier_ms']:.1f} ms")
            l3.metric("Clustering", f"{lat['clustering_ms']:.1f} ms")
            l4.metric("Recommender", f"{lat['recommender_ms']:.1f} ms")
            l5.metric("Fit + Gap", f"{lat['fit_predictor_ms'] + lat['skill_gap_ms']:.1f} ms")
            l6.metric("Total", f"{lat['total_ms']:.1f} ms")
        else:
            st.info("Run a resume analysis to view real-time stage timings.")

    with tab_figs:
        st.markdown("#### Saved Training & Evaluation Figures")
        fig_files = sorted(FIGURES_DIR.glob("*.png")) if FIGURES_DIR.exists() else []
        if not fig_files:
            st.info("No saved evaluation plots found in reports/figures.")
        else:
            cols = st.columns(2)
            for idx, fig_path in enumerate(fig_files):
                with cols[idx % 2]:
                    st.image(str(fig_path), caption=fig_path.stem.replace("_", " ").title(), use_container_width=True)


def _render_footer() -> None:
    st.markdown(
        """
        <footer class="sh-footer">
            <span><strong>SmartHire</strong> &mdash; Classical ML Career Platform (TF-IDF, LinearSVC, XGBoost, Cosine Similarity, K-Means)</span>
            <span>Built for resume classification, job matching and skill gap analysis.</span>
        </footer>
        """,
        unsafe_allow_html=True,
    )


def _inject_cursor_animation() -> None:
    """Attach smooth cursor-follow glow, trailing ring, and spark particles on parent document."""
    import streamlit.components.v1 as components

    components.html(
        """
        <script>
        (function () {
          const doc = window.parent && window.parent.document;
          if (!doc || window.parent.__shCursorInit) return;
          if (window.parent.matchMedia && window.parent.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
          if (window.parent.matchMedia && window.parent.matchMedia('(pointer: coarse)').matches) return;
          window.parent.__shCursorInit = true;

          const style = doc.createElement('style');
          style.id = 'sh-cursor-fx-style';
          style.textContent = `
            #sh-cursor-glow {
              position: fixed;
              top: 0; left: 0;
              width: 340px; height: 340px;
              margin: -170px 0 0 -170px;
              border-radius: 50%;
              pointer-events: none;
              z-index: 2;
              opacity: 0;
              background: radial-gradient(circle, rgba(139, 92, 246, 0.28) 0%, rgba(99, 102, 241, 0.14) 35%, rgba(16, 185, 129, 0.06) 58%, transparent 72%);
              transition: opacity 0.35s ease;
              will-change: transform;
            }
            #sh-cursor-ring {
              position: fixed;
              top: 0; left: 0;
              width: 28px; height: 28px;
              margin: -14px 0 0 -14px;
              border-radius: 50%;
              border: 1.5px solid rgba(196, 181, 253, 0.72);
              box-shadow: 0 0 18px rgba(124, 58, 237, 0.45);
              pointer-events: none;
              z-index: 99999;
              opacity: 0;
              transition: width 0.2s ease, height 0.2s ease, margin 0.2s ease, border-color 0.2s ease, opacity 0.25s ease;
              will-change: transform;
            }
            #sh-cursor-ring.is-hover {
              width: 44px; height: 44px;
              margin: -22px 0 0 -22px;
              border-color: rgba(110, 231, 183, 0.85);
            }
            .sh-cursor-spark {
              position: fixed;
              top: 0; left: 0;
              width: 6px; height: 6px;
              margin: -3px 0 0 -3px;
              border-radius: 50%;
              pointer-events: none;
              z-index: 99998;
              animation: shSparkFade 0.65s ease-out forwards;
            }
            @keyframes shSparkFade {
              0% { transform: translate(0, 0) scale(1); opacity: 0.9; }
              100% { transform: translate(var(--dx, 0px), var(--dy, -14px)) scale(0.1); opacity: 0; }
            }
          `;
          doc.head.appendChild(style);

          const glow = doc.createElement('div');
          glow.id = 'sh-cursor-glow';
          const ring = doc.createElement('div');
          ring.id = 'sh-cursor-ring';
          doc.body.appendChild(glow);
          doc.body.appendChild(ring);

          let mx = -200, my = -200, gx = -200, gy = -200, rx = -200, ry = -200;
          let lastSpark = 0;
          const colors = ['#a78bfa', '#818cf8', '#34d399', '#c4b5fd'];

          doc.addEventListener('pointermove', (e) => {
            mx = e.clientX;
            my = e.clientY;
            glow.style.opacity = '1';
            ring.style.opacity = '1';
            const overInteractive = e.target && e.target.closest && e.target.closest('button, a, input, textarea, select, [role="button"]');
            ring.classList.toggle('is-hover', Boolean(overInteractive));

            const now = performance.now();
            if (now - lastSpark > 42) {
              lastSpark = now;
              const dot = doc.createElement('div');
              dot.className = 'sh-cursor-spark';
              dot.style.left = mx + 'px';
              dot.style.top = my + 'px';
              dot.style.background = colors[Math.floor(Math.random() * colors.length)];
              dot.style.setProperty('--dx', ((Math.random() - 0.5) * 28).toFixed(1) + 'px');
              dot.style.setProperty('--dy', ((Math.random() - 0.5) * 28).toFixed(1) + 'px');
              doc.body.appendChild(dot);
              setTimeout(() => dot.remove(), 660);
            }
          }, { passive: true });

          doc.addEventListener('pointerleave', () => {
            glow.style.opacity = '0';
            ring.style.opacity = '0';
          });

          function tick() {
            gx += (mx - gx) * 0.1;
            gy += (my - gy) * 0.1;
            rx += (mx - rx) * 0.24;
            ry += (my - ry) * 0.24;
            glow.style.transform = `translate3d(${gx.toFixed(1)}px, ${gy.toFixed(1)}px, 0)`;
            ring.style.transform = `translate3d(${rx.toFixed(1)}px, ${ry.toFixed(1)}px, 0)`;
            window.parent.requestAnimationFrame(tick);
          }
          tick();
        })();
        </script>
        """,
        height=0,
    )


def main():
    st.set_page_config(
        page_title="SmartHire — Classical ML Resume Analyzer & Job Matching",
        page_icon=_PAGE_ICON_SVG,
        layout="wide",
    )

    if not resolve_jobs_corpus_path().exists():
        st.error("Job database is not ready yet. Please contact the administrator.")
        return

    _inject_custom_css()
    _inject_cursor_animation()
    _init_workspace_defaults()

    engine = load_engine()
    active_page = _render_top_navbar()

    if active_page == "Dashboard":
        _render_dashboard_page(engine)
    elif active_page == "Resume Analyzer":
        _render_resume_analyzer_page(engine)
    elif active_page == "Job Recommendations":
        _render_job_recommendations_page(engine)
    elif active_page == "Skill Gap Analysis":
        _render_skill_gap_page(engine)
    elif active_page == "Learning Roadmap":
        _render_learning_roadmap_page(engine)
    elif active_page == "Model Information":
        _render_model_information_page(engine)

    _render_footer()


if __name__ == "__main__":
    main()
