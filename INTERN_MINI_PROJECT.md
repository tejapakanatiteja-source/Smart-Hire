# SmartHire — Real-Time Intern Mini-Project Guide

This mini-project turns the **SmartHire** classical Machine Learning pipeline (zero LLMs or generative AI) into a **real-time web portal and REST inference service** tailored for students, freshers, and interns.

## What Makes It a Real-Time Intern Mini-Project

1. **In-Memory Real-Time ML Engine (`src/realtime_engine.py`)**
   - Loads the trained TF-IDF vectorizer, LinearSVC domain classifier, K-Means + NMF clustering bundle, XGBoost fit predictor, and 24,918-job corpus once into memory.
   - Scores uploaded PDF/DOCX/TXT resumes or pasted text in milliseconds and reports per-stage latency (`parse_ms`, `classifier_ms`, `recommender_ms`, `fit_predictor_ms`, `total_ms`).
2. **Word-Boundary Intern & Entry-Level Filtering (`src/models/recommender.py`)**
   - Uses `build_intern_fresher_mask()` with word-boundary regex (`\b(?:intern|internship|trainee|apprentice|fresher|junior|graduate|entry[\s\-]*level)\b`) and experience bounds (`exp_min_years <= 1.0`, `exp_max_years <= 2.0`), avoiding false substring matches like `"International BPO"`.
3. **Live "What-If" Skill Booster Simulator**
   - Lets an intern toggle missing high-demand skills (e.g., `Docker`, `Power BI`, `AWS`, `FastAPI`) and immediately computes the delta in **Cluster Readiness %**, **Top Fit Score %**, **Average Fit Score %**, and **Match %**.
4. **Intern CV Readiness Checklist + Exportable Report**
   - Checks 7 concrete student-CV criteria (technical skill count, soft skills, project/GitHub keywords, quantified impact metrics, degree detection, cluster readiness, and optimal CV length) and exports a `.md` Career & Skill-Gap Report.
5. **FastAPI Real-Time REST Service (`api/main.py`)**
   - `GET /health` — model readiness & intern corpus counts
   - `POST /api/v1/analyze` — real-time JSON CV analysis
   - `POST /api/v1/upload` — real-time PDF/DOCX/TXT file upload analysis
   - `POST /api/v1/simulate-skills` — real-time "What-If" skill booster
   - `POST /api/v1/mentor` — deterministic rule-based career mentor

---

## Quick Start

### 1. Run the Automated Test Suite
```bash
python -m pytest -v
```

### 2. Launch the Real-Time Streamlit Web Portal
```bash
streamlit run app/streamlit_app.py
```

### 3. Launch the Full-Stack FastAPI Web App & REST API
```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```
Open `http://127.0.0.1:8000/` for the full SmartHire web interface (`Home`, `Resume Analyzer`, `Find Jobs`, `Skill Gap Analysis`, `About`) with zero login required, or `http://127.0.0.1:8000/docs` for Swagger UI.

### 4. Sample Real-Time API Call (PowerShell)
```powershell
$body = @{
    resume_text = "B.Tech CS student with Python, SQL, Pandas, Scikit-learn, Git, and Streamlit project experience."
    top_n = 5
    intern_fresher_only = $true
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/v1/analyze" -Method Post -ContentType "application/json" -Body $body
```

