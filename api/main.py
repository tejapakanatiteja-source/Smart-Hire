"""FastAPI real-time classical ML inference API & web frontend host for SmartHire."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.realtime_engine import InvalidResumeError, SmartHireRealtimeEngine

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_FRONTEND_DIR = _PROJECT_ROOT / "landing"
_ENGINE: Optional[SmartHireRealtimeEngine] = None

SAMPLE_PROFILES: Dict[str, str] = {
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
    "QA & Embedded Testing Engineer (3 yrs)": (
        "Hareendra Kumar | +91-9845012345 | hareendra.qa@example.edu\n"
        "SUMMARY\n"
        "QA & Embedded Testing Engineer with 3 years of experience in Manual Testing, Functional Testing, "
        "Regression Testing, JIRA, CANoe, CAPL, HIL Testing, and Python automation.\n"
        "TECHNICAL SKILLS\n"
        "Manual Testing, QA, Jira, Communication, Embedded Systems, CANoe, CANalyzer, CAPL, "
        "CAN Protocol, UDS, AUTOSAR, ISO 26262, HIL Testing, Regression Testing, Functional Testing, "
        "Python, Git, Linux.\n"
        "EXPERIENCE\n"
        "Test Engineer — Executed HIL and functional verification suites, triaged defects in Jira, and automated regression checks.\n"
        "EDUCATION\n"
        "B.Tech in Electronics & Communication Engineering."
    ),
}


def get_engine() -> SmartHireRealtimeEngine:
    """Return cached SmartHireRealtimeEngine, loading on demand if needed."""
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = SmartHireRealtimeEngine.load()
    return _ENGINE


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_engine()
    yield


app = FastAPI(
    title="SmartHire Real-Time Classical ML API",
    description=(
        "Real-time resume-to-job matching, internship/fresher filtering, XGBoost fit prediction, "
        "K-Means skill-gap analysis, and deterministic career mentor (100% classical ML, zero LLMs)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeRequest(BaseModel):
    resume_text: str = Field(..., min_length=10, description="Plain text resume / CV content")
    top_n: int = Field(default=10, ge=1, le=25)
    source_filter: str = Field(default="All")
    experience_filter: str = Field(default="All")
    location_query: Optional[str] = Field(default=None)
    title_query: Optional[str] = Field(default=None)
    intern_fresher_only: Optional[bool] = Field(default=None)
    strict_intern_only: bool = Field(default=False)


class SimulateSkillsRequest(AnalyzeRequest):
    added_skills: List[str] = Field(..., min_length=1, description="Skills to simulate adding")


class MentorRequest(BaseModel):
    resume_text: str = Field(..., min_length=10)
    question: str = Field(..., min_length=2)
    intern_fresher_only: Optional[bool] = Field(default=None)


class JobRankRequest(BaseModel):
    resume_text: Optional[str] = Field(default=None)
    q: Optional[str] = Field(default=None)
    title: Optional[str] = Field(default=None)
    location: Optional[str] = Field(default=None)
    experience: Optional[str] = Field(default=None)
    category: Optional[str] = Field(default=None)
    cluster_id: Optional[int] = Field(default=None)
    intern_fresher_only: Optional[bool] = Field(default=None)
    limit: int = Field(default=36, ge=1, le=100)
    offset: int = Field(default=0, ge=0)


class SkillGapRequest(BaseModel):
    skills: List[str] = Field(default_factory=list)
    mode: str = Field(default="category")
    target: str = Field(default="Data Science")
    job_index: Optional[int] = Field(default=None)


def _serialize_analysis(res: Dict[str, Any]) -> Dict[str, Any]:
    """Strip internal DataFrame objects for clean JSON serialization."""
    return {
        "profile": res["profile"],
        "resume_validation": res.get("resume_validation"),
        "predicted_category": res["predicted_category"],
        "top_categories": res["top_categories"],
        "cluster": res["cluster"],
        "recommendations": res["recommendations"],
        "skill_gap": res["skill_gap"],
        "salary_benchmark": res.get("salary_benchmark"),
        "intern_readiness": res["intern_readiness"],
        "latency_ms": res["latency_ms"],
    }


def _raise_invalid_resume(exc: InvalidResumeError) -> None:
    raise HTTPException(
        status_code=400,
        detail={
            "message": str(exc),
            "is_resume": False,
            "document_type": exc.validation.get("document_type_guess"),
            "mistakes": exc.validation.get("mistakes", []),
            "flow_checks": exc.validation.get("flow_checks", []),
        },
    ) from exc


@app.get("/health")
def health_check() -> Dict[str, Any]:
    engine = get_engine()
    return {
        "status": "ok",
        "mode": "classical-ml-realtime",
        "total_jobs": int(len(engine.jobs_df)),
        "intern_and_entry_jobs": engine.intern_role_count,
        "strict_intern_trainee_jobs": engine.strict_intern_count,
    }


@app.get("/api/v1/samples")
def get_sample_resumes() -> Dict[str, Any]:
    return {"samples": [{"label": k, "text": v} for k, v in SAMPLE_PROFILES.items()]}


@app.post("/api/v1/analyze")
def analyze_resume(req: AnalyzeRequest) -> Dict[str, Any]:
    engine = get_engine()
    try:
        res = engine.analyze_resume(
            resume_text=req.resume_text,
            top_n=req.top_n,
            source_filter=req.source_filter,
            experience_filter=req.experience_filter,
            location_query=req.location_query,
            title_query=req.title_query,
            intern_fresher_only=req.intern_fresher_only,
            strict_intern_only=req.strict_intern_only,
            reject_non_resume=True,
        )
    except InvalidResumeError as exc:
        _raise_invalid_resume(exc)
    payload = _serialize_analysis(res)
    payload["extracted_text"] = req.resume_text
    return payload


@app.post("/api/v1/upload")
async def upload_and_analyze(
    file: UploadFile = File(...),
    top_n: int = Form(10),
    intern_fresher_only: Optional[bool] = Form(None),
    strict_intern_only: bool = Form(False),
    location_query: Optional[str] = Form(None),
    title_query: Optional[str] = Form(None),
) -> Dict[str, Any]:
    raw_bytes = await file.read()
    filename = file.filename or "resume.txt"
    engine = get_engine()
    try:
        res = engine.analyze_uploaded_bytes(
            filename=filename,
            raw_bytes=raw_bytes,
            reject_non_resume=True,
            top_n=top_n,
            intern_fresher_only=intern_fresher_only,
            strict_intern_only=strict_intern_only,
            location_query=location_query,
            title_query=title_query,
        )
    except InvalidResumeError as exc:
        _raise_invalid_resume(exc)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    payload = _serialize_analysis(res)
    payload["filename"] = filename
    payload["extracted_text"] = res.get("extracted_text", "")
    return payload


@app.post("/api/v1/simulate-skills")
def simulate_skills(req: SimulateSkillsRequest) -> Dict[str, Any]:
    engine = get_engine()
    sim = engine.simulate_skill_boost(
        resume_text=req.resume_text,
        added_skills=req.added_skills,
        top_n=req.top_n,
        source_filter=req.source_filter,
        experience_filter=req.experience_filter,
        location_query=req.location_query,
        title_query=req.title_query,
        intern_fresher_only=req.intern_fresher_only,
        strict_intern_only=req.strict_intern_only,
    )
    return {
        "added_skills": sim["added_skills"],
        "deltas": sim["deltas"],
        "baseline_summary": {
            "readiness_pct": sim["baseline"]["skill_gap"]["readiness_pct"],
            "latency_ms": sim["baseline"]["latency_ms"]["total_ms"],
        },
        "simulated": _serialize_analysis(sim["simulated"]),
    }


@app.post("/api/v1/mentor")
def ask_career_mentor(req: MentorRequest) -> Dict[str, Any]:
    engine = get_engine()
    analysis = engine.analyze_resume(
        resume_text=req.resume_text,
        top_n=10,
        intern_fresher_only=req.intern_fresher_only,
    )
    answer = engine.ask_mentor(req.question, analysis)
    return {
        "question": req.question,
        "predicted_category": analysis["predicted_category"],
        "cluster_label": analysis["cluster"]["cluster_label"],
        "answer": answer,
        "latency_ms": analysis["latency_ms"]["total_ms"],
    }


@app.get("/api/v1/jobs/facets")
def get_job_facets() -> Dict[str, Any]:
    return get_engine().get_job_facets()


@app.get("/api/v1/jobs")
def browse_jobs_get(
    q: Optional[str] = Query(default=None),
    title: Optional[str] = Query(default=None),
    location: Optional[str] = Query(default=None),
    experience: Optional[str] = Query(default=None),
    category: Optional[str] = Query(default=None),
    cluster_id: Optional[int] = Query(default=None),
    intern_fresher_only: Optional[bool] = Query(default=None),
    limit: int = Query(default=36, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> Dict[str, Any]:
    return get_engine().browse_jobs(
        q=q,
        title=title,
        location=location,
        experience=experience,
        category=category,
        cluster_id=cluster_id,
        intern_fresher_only=intern_fresher_only,
        limit=limit,
        offset=offset,
    )


@app.post("/api/v1/jobs/rank")
def rank_jobs_post(req: JobRankRequest) -> Dict[str, Any]:
    return get_engine().browse_jobs(
        q=req.q,
        title=req.title,
        location=req.location,
        experience=req.experience,
        category=req.category,
        cluster_id=req.cluster_id,
        intern_fresher_only=req.intern_fresher_only,
        resume_text=req.resume_text,
        limit=req.limit,
        offset=req.offset,
    )


@app.post("/api/v1/skill-gap")
def compute_skill_gap(req: SkillGapRequest) -> Dict[str, Any]:
    return get_engine().analyze_skill_gap_interactive(
        skills=req.skills,
        mode=req.mode,
        target=req.target,
        job_index=req.job_index,
    )


@app.get("/api/v1/clusters")
def get_cluster_map(sample_per_cluster: int = Query(default=65, ge=10, le=150)) -> Dict[str, Any]:
    return get_engine().get_cluster_map_summary(sample_per_cluster=sample_per_cluster)


def _serve_frontend_file(filename: str) -> FileResponse:
    path = _FRONTEND_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Frontend asset not found")
    return FileResponse(path)


@app.get("/styles.css", include_in_schema=False)
def frontend_styles():
    return _serve_frontend_file("styles.css")


@app.get("/app.js", include_in_schema=False)
def frontend_script():
    return _serve_frontend_file("app.js")


@app.get("/content.js", include_in_schema=False)
def frontend_content():
    return _serve_frontend_file("content.js")


@app.get("/", include_in_schema=False)
@app.get("/analyzer", include_in_schema=False)
@app.get("/jobs", include_in_schema=False)
@app.get("/skill-gap", include_in_schema=False)
@app.get("/about", include_in_schema=False)
def frontend_spa():
    return _serve_frontend_file("index.html")
