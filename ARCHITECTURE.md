# SmartHire — System Architecture Specification

> **100% Classical Machine Learning & Deterministic NLP Architecture** (Zero LLMs or Generative AI)

SmartHire is an end-to-end, low-latency career intelligence platform that ingests candidate resumes (`PDF`, `DOCX`, `TXT`, or raw text), validates document structure, predicts career tracks, discovers job families, recommends ranked internships and full-time roles across `24,918` unified job postings, scores shortlisting fit probability, diagnoses skill gaps, and simulates upskilling roadmaps in real time.

![SmartHire End-to-End System Architecture](reports/figures/08_system_architecture.png)

---

## 1. Architectural Principles & Design Decisions

1. **Zero-LLM Classical ML Core**: Every prediction, similarity ranking, skill-gap benchmark, readiness checklist, and career mentor reply is produced deterministically by scikit-learn, XGBoost, SciPy sparse linear algebra, and boundary-guarded regex extractors. Inference costs zero external API tokens and requires no GPU.
2. **Dual Serving Surfaces, Single Engine**: Both the interactive 6-page Streamlit portal (`app/streamlit_app.py`) and the production-style FastAPI REST service (`api/main.py`) delegate to a single in-memory `SmartHireRealtimeEngine` (`src/realtime_engine.py`), guaranteeing identical scoring logic and schema outputs.
3. **Strict Input Guardrails Before Scoring**: `validate_resume_document()` (`src/parsing/resume_parser.py`) blocks non-resume uploads (invoices, job postings, cover letters, exams, bank statements, source code, etc.) with structured diagnostics and HTTP `400` responses before running any ML stage.
4. **Leakage-Free Model Evaluation**:
   - **Model A (Resume Classifier)** uses an 80/20 stratified split (`1,984` train / `497` test) across `24` categories.
   - **Model B (Shortlisting Fit Predictor)** uses `GroupShuffleSplit` grouped by `resume_id` (`4,235` train / `1,070` test across `5,305` pairs) so no candidate resume leaks across train and test folds.
5. **Unbiased Target-Role Roadmaps**: When a user explores an arbitrary career target via `analyze_custom_role()` or `By Job Family`, SmartHire anchors skill demand, benchmarks, and "What-If" readiness simulations to the target role's postings rather than the candidate's current resume cluster.

---

## 2. Layered System Topology

```mermaid
flowchart TB
    subgraph L1["1. Presentation & API Interfaces"]
        LP["Web Frontend (Light Violet/Slate UI)<br/>landing/index.html · styles.css<br/>content.js · app.js (Zero Login)"]
        ST["Streamlit Web Portal<br/>app/streamlit_app.py (6 Pages)<br/>app.py compatibility entrypoint"]
        FA["FastAPI REST Service<br/>api/main.py<br/>/health · /analyze · /upload · /jobs<br/>/skill-gap · /clusters · /mentor"]
    end

    subgraph L2["2. Authentication, Parsing & Guardrails"]
        AUTH["AuthService<br/>src/auth/auth_service.py<br/>PBKDF2-SHA256 · 6-Digit OTP<br/>SMTP SSL/TLS · Google & GitHub OAuth 2.0"]
        DB[("SQLite User Store<br/>data/smarthire_users.db<br/>users · otp_tokens")]
        PARSE["Resume Parser & Validator<br/>src/parsing/resume_parser.py<br/>pypdf + PyMuPDF · python-docx (+OOXML)<br/>6 Flow Checks · 10 Non-Resume Rules"]
    end

    subgraph L3["3. Real-Time In-Memory ML Engine (src/realtime_engine.py)"]
        S1["Stage 1: Profile & Clean<br/>clean_text() · parse_resume_profile()<br/>Auto Intern vs Experienced Detection"]
        S2["Stage 2: Model A Classifier<br/>TF-IDF (25k) + LinearSVC_Calibrated<br/>24 Tracks · ROC-AUC 0.9771"]
        S3["Stage 3: Clustering & Topics<br/>TruncatedSVD(50) + L2 + KMeans(k=16)<br/>NMF (10 Topics) · 2D PCA Coords"]
        S4["Stage 4: Job Recommender<br/>TF-IDF (30k) + Cosine Similarity<br/>Intern Boundary Mask · 55/25/20 Blend"]
        S5["Stage 5: Model B & Career Plan<br/>XGBoost (12 Features · ROC-AUC 0.9915)<br/>Skill-Gap · 7-Pt Readiness · What-If · Mentor"]
        S1 --> S2 --> S3 --> S4 --> S5
    end

    subgraph L4["4. Persisted ML Artifacts & Processed Store"]
        PKL[("Serialized Models (models/)<br/>classifier.pkl · tfidf_vectorizer.pkl<br/>recommender_bundle.pkl<br/>clustering_bundle.pkl · fit_predictor.pkl")]
        PROC[("Processed Data (data/processed/)<br/>jobs_corpus.csv (24,918 rows)<br/>resumes_processed.csv (2,481 rows)<br/>fit_training_pairs.csv (5,305 pairs)")]
    end

    subgraph L5["5. Offline ETL, Training & Reporting (src/train_pipeline.py)"]
        RAW["Raw Datasets (data/raw/)<br/>Resume.csv · Naukri · Curated JD<br/>Kaggle JD Stream-Deduplication"]
        ETL["ETL & 6-Stage Training<br/>load_data.py · preprocess.py<br/>classifier · recommender · clustering · fit_predictor"]
        RPT["Evaluation & PDF Reporting<br/>evaluate.py (8 PNG Figures)<br/>metrics_summary.json · final_report.pdf"]
        RAW --> ETL --> RPT
    end

    ST <--> AUTH
    AUTH <--> DB
    ST --> PARSE
    FA --> PARSE
    PARSE --> S1
    ST <--> S1
    FA <--> S1
    PKL --> S1
    PROC --> S1
    ETL --> PKL
    ETL --> PROC
```

---

## 3. Real-Time Inference & Request Lifecycle

When a user uploads a resume in Streamlit (`app/streamlit_app.py`) or sends a request to FastAPI (`POST /api/v1/analyze` or `POST /api/v1/upload`), execution follows a deterministic 5-stage pipeline tracked with millisecond stage telemetry (`latency_ms`):

```mermaid
sequenceDiagram
    autonumber
    actor User as Candidate / API Client
    participant UI as Streamlit / FastAPI
    participant Parser as resume_parser.py
    participant Engine as SmartHireRealtimeEngine
    participant Models as In-Memory Models & Corpus

    User->>UI: Submit PDF/DOCX/TXT or Resume Text + Filters
    UI->>Parser: extract_text_from_bytes() + validate_resume_document()
    alt Invalid / Non-Resume Document
        Parser-->>UI: is_resume=False (mistakes, document_type_guess, flow_checks)
        UI-->>User: HTTP 400 / UI Rejection Diagnostics
    else Valid Resume / CV
        Parser-->>UI: Extracted plain text + 6-stage flow score
        UI->>Engine: analyze_resume(text, filters, extra_skills)
        Engine->>Parser: Stage 1: parse_resume_profile() + clean_text()
        Engine->>Models: Stage 2: Model A LinearSVC_Calibrated -> Top-K categories
        Engine->>Models: Stage 3: SVD-50 + KMeans(k=16) -> Cluster ID & 2D coords
        Engine->>Models: Stage 4: TF-IDF Cosine + Intern Mask + 55/25/20 Re-ranking
        Engine->>Models: Stage 5a: Build 12 Pair Features -> XGBoost Fit Score & Verdict
        Engine->>Engine: Stage 5b: generate_skill_gap_report() + 7-pt readiness
        Engine-->>UI: Analysis payload + per-stage latency_ms
        UI-->>User: Ranked Jobs, Fit Scores, Skill Gaps, Readiness & Mentor Context
    end
```

### Stage-by-Stage Scoring & Ranking Formulas

1. **Stage 1 — Parsing & Career Stage Auto-Detection**:
   - Extracts candidate identity (`candidate_name`, `mobile_number`, `email`), curated `TECHNICAL_SKILLS` + `SOFT_SKILLS` (plus section-listed tools and context-guarded `C`, `R`, `Go`), date-merged `years_experience`, ordinal `education_level` (`0`–`4`), and `word_count`.
   - Sets `is_experienced = (years_experience >= 2.0) or bool(_SENIOR_CV_CUE_RE.search(text))`. When `intern_fresher_only=None`, junior profiles automatically enable intern/entry-level filtering.
2. **Stage 2 — Model A Domain Classification (`src/models/classifier.py`)**:
   - `25,000`-feature TF-IDF (`ngram_range=(1, 2)`, `sublinear_tf=True`) feeding calibrated `LinearSVC` (`CalibratedClassifierCV(cv=3)`), returning primary category and top-K probability confidences across `24` career tracks.
3. **Stage 3 — Job Family Discovery (`src/models/clustering.py`)**:
   - Projects the resume's `30,000`-feature TF-IDF vector through `TruncatedSVD(50)` + L2 normalization into `KMeans(k=16)` to identify the closest job family (`cluster_id`, `cluster_label`) and `TruncatedSVD(2)` coordinates `(pca_x, pca_y)`.
4. **Stage 4 — Unsupervised Job Recommender (`src/models/recommender.py`)**:
   - Filters `jobs_corpus.csv` (`24,918` rows) by `Source`, `ExperienceLevel` bucket, `Location`, `Title`, and word-boundary intern/fresher mask (`build_intern_fresher_mask()` preventing false matches like `"International"`).
   - Computes sparse cosine similarity, takes a pool of `max(top_n * 6, 60)` candidates, computes 3-factor blended score:
     $$\text{Match \%} = \left(0.55 \cdot \min(2.2 \cdot \text{sim}_{\text{cosine}}, 1.0) + 0.25 \cdot \text{skill\_coverage} + 0.20 \cdot \text{exp\_match}\right) \times 100$$
   - Applies template diversity deduplication across `(base_title, responsibilities_prefix)`.
5. **Stage 5 — Model B Shortlisting Fit & Readiness (`src/models/fit_predictor.py` & `src/realtime_engine.py`)**:
   - Computes `12` pairwise features (`PAIR_FEATURE_COLUMNS` in `src/features/match_features.py`) for every pooled job and scores shortlisting probability (`0–100%`) via `XGBClassifier`:
     - `>= 70%`: **Strong Fit**
     - `45% – 69.9%`: **Moderate Fit**
     - `< 45%`: **Upskill Needed**
   - Generates cluster/job skill gaps (`generate_skill_gap_report`), a 7-point CV readiness checklist (`_compute_intern_readiness`), deterministic career Q&A (`rule_based_career_mentor`), and live "What-If" skill deltas (`simulate_skill_boost`, `simulate_target_skill_boost`).

---

## 4. Offline ETL, Training & Reporting Pipeline

Running `python -m src.train_pipeline` executes 6 sequential offline stages:

| Stage | Module / Function | Inputs | Outputs |
| :--- | :--- | :--- | :--- |
| **[1/6] Data Prep & Merge** | `src/data/load_data.py`, `src/data/preprocess.py` | `Resume.csv` / `clean_resumes.csv`, `naukri_com-job_sample.csv`, `clean_job_descriptions.csv`, `kaggle_job_descriptions.csv` | `data/interim/*.csv`, `data/processed/resumes_processed.csv` (`2,481` rows), unified jobs corpus (`24,918` rows) |
| **[2/6] Model A Training** | `src/models/classifier.py` (`train_and_evaluate_classifier`) | `resumes_processed.csv` (80/20 stratified split) | Compares LR, `LinearSVC_Calibrated`, RF; saves `models/classifier.pkl` (`14.77 MB`) |
| **[3/6] Recommender Fit** | `src/models/recommender.py` (`fit_recommender`, `evaluate_recommender_precision_at_k`) | Merged jobs corpus (`30,000` TF-IDF features) | `models/tfidf_vectorizer.pkl` (`1.23 MB`), `models/recommender_bundle.pkl` (`37.64 MB`), `P@5` & `P@10` |
| **[4/6] Clustering & Topics** | `src/models/clustering.py` (`fit_job_clustering_and_topics`) | Sparse job matrix (`SVD-50`, `SVD-2`, `KMeans` `k=6..16`, `NMF(10)`) | `models/clustering_bundle.pkl` (`12.15 MB`), `data/processed/jobs_corpus.csv` (`98.99 MB`, `24` columns) |
| **[5/6] Fit Predictor (Model B)** | `src/models/fit_predictor.py` (`generate_fit_training_pairs`, `train_and_evaluate_fit_predictor`) | `800` sampled resumes × candidate jobs -> `5,305` pairs (`GroupShuffleSplit`) | `data/processed/fit_training_pairs.csv` (`0.63 MB`), `models/fit_predictor.pkl` (`0.32 MB`) |
| **[6/6] Figures & Reports** | `src/evaluate.py`, `src/generate_report.py` | Aggregated training & evaluation metrics | `reports/figures/01_*.png` .. `08_system_architecture.png`, `reports/metrics_summary.json`, `reports/final_report.pdf` |

> **Streaming Large Kaggle Imports**: `stream_deduplicate_kaggle_jd()` (`src/data/load_data.py`) streams raw `>50 MB` `job_descriptions.csv` files row-by-row via `csv.DictReader`, retaining one representative per `(Job Title, Role, Work Type)` while prioritizing lowest-experience `Intern` rows.

---

## 5. Feature Engineering & Persisted Schema Details

### 5.1 Model B Pairwise Feature Vector (`PAIR_FEATURE_COLUMNS`)

| # | Feature Name | Computation (`src/features/match_features.py`) | XGBoost Importance |
| :---: | :--- | :--- | :---: |
| 1 | `skill_coverage` | `len(matched_skills) / len(unique_job_skills)` | `0.4277` |
| 2 | `experience_match` | Normalized compatibility in `[0.0, 1.0]` vs `(exp_min, exp_max)` | `0.3099` |
| 3 | `tfidf_cosine_sim` | Sparse TF-IDF cosine similarity between CV and job | `0.0746` |
| 4 | `skill_jaccard` | `len(matched) / len(resume_skills ∪ job_skills)` | `0.0589` |
| 5 | `experience_diff` | `resume_years - job_min_years` | `0.0363` |
| 6 | `missing_skill_count` | Count of job skills absent from resume | `0.0163` |
| 7 | `matched_skill_count` | Count of overlapping skills | `0.0140` |
| 8 | `resume_skill_count` | Total extracted candidate technical skills | `0.0136` |
| 9 | `resume_length_norm` | `min(word_count / 1000.0, 2.0)` | `0.0136` |
| 10 | `title_token_overlap` | Fraction of job title keywords present in cleaned resume | `0.0131` |
| 11 | `education_match` | Ordinal degree alignment (`0` Unspecified to `4` PhD) | `0.0114` |
| 12 | `job_skill_count` | Total extracted required job skills | `0.0106` |

### 5.2 Authentication & SQLite Database (`data/smarthire_users.db`)

Managed by `AuthService` (`src/auth/auth_service.py`):
- **`users` table**: `id`, `full_name`, `email` (unique), `password_hash` (`salt$pbkdf2_hmac_sha256` with 16-byte random hex salt & `120,000` iterations), `provider` (`email`, `email_otp`, `google`, `github`), `is_verified`, `created_at`.
- **`otp_tokens` table**: `id`, `email`, `purpose` (`verify_email`, `reset_password`, `login_otp`), `code` (cryptographic 6-digit `secrets.randbelow`), `expires_at` (`600s` TTL), `consumed`.
- **Delivery & OAuth Modes**: Automatically sends real SSL/TLS emails when `SMARTHIRE_SMTP_USER` / `SMARTHIRE_SMTP_PASS` are configured and live OAuth 2.0 redirects when `GOOGLE_CLIENT_ID`/`SECRET` or `GITHUB_CLIENT_ID`/`SECRET` are set; otherwise provides instant **Local Mail Inbox Preview** and **Demo OAuth** modes.

---

## 6. API, Web Portal & Static Frontend Architecture

### 6.1 FastAPI REST Endpoints (`api/main.py`)

Preloads `SmartHireRealtimeEngine` once via FastAPI `@asynccontextmanager` `lifespan`:
- `GET /health` — Engine readiness, total corpus size (`24,918`), inclusive intern/entry count, and strict intern count.
- `POST /api/v1/analyze` — Validates plain-text CV (`reject_non_resume=True`, HTTP `400` on rejection) and returns profile, validation, category, cluster, ranked recommendations, skill gap, readiness, and latency.
- `POST /api/v1/upload` — Accepts multipart `PDF`/`DOCX`/`TXT` upload + form filters.
- `POST /api/v1/simulate-skills` — Computes before/after deltas for hypothetical added skills.
- `POST /api/v1/mentor` — Runs CV analysis and generates deterministic `rule_based_career_mentor()` response.

### 6.2 Streamlit 6-Page Portal (`app/streamlit_app.py`)

- **Direct Un-Gated Workspace (Zero Login)**: Clean light-mode Violet/Slate top navigation bar (`Home`, `Resume Analyzer`, `Find Jobs`, `Skill Gap Analysis`, `Roadmap`, `About`) with SHA-256 request caching (`_compute_run_signature`) across 6 pages:
  1. `Dashboard`: Dark predicted category hero card, KPI summary, Candidate Details card, Top-5 career track chart, Priority Missing Skills, #1 Opportunity Spotlight, quick navigation.
  2. `Resume Analyzer`: Sample/Upload/Paste modes, 5-step pipeline animation, validation flow diagnostics, skill chips, 7-point readiness checklist, downloadable `.md` report.
  3. `Job Recommendations`: Multi-facet filtering (`Career Stage`, `Experience`, `Location`, `Role Keyword`, `Top Results` slider), 2-column match cards + per-job fit & skill breakdown inspector.
  4. `Skill Gap Analysis`: Coverage hero bar, matched/missing skills, live **What-If Skill Booster**, and interactive **Career Mentor**.
  5. `Learning Roadmap`: 4 target modes (`Auto`, `By Job Family`, `By Recommended Job`, `Search Custom Role`), 3-phase milestones (`Weeks 1–2`, `3–5`, `6+`), interactive completion checkboxes with anchored readiness/fit projections.
  6. `Model Information`: **Job Market Cluster Map** (`2D TruncatedSVD` scatter + Silhouette sweep + 16 cluster cards), **System Architecture** view, Model Benchmarks, Fit Feature Importance chart, Live Inference Latency telemetry, and Evaluation Plots.

### 6.3 Full-Stack Violet/Slate Web UI (`landing/` served by `api/main.py`)

Multi-view SPA (`index.html`, `styles.css`, `content.js`, `app.js`) served directly from FastAPI (`/`, `/analyzer`, `/jobs`, `/skill-gap`, `/about`) with zero login page, wired live to `/api/v1/upload`, `/api/v1/analyze`, `/api/v1/jobs`, `/api/v1/jobs/rank`, `/api/v1/skill-gap`, `/api/v1/clusters`, and `/api/v1/mentor`.

---

## 7. Observed Benchmarks & Verification

| Component | Algorithm / Configuration | Observed Metrics (`reports/metrics_summary.json`) |
| :--- | :--- | :--- |
| **Model A (Classifier)** | `LinearSVC_Calibrated` (25k TF-IDF, selected by ROC-AUC) | Accuracy `0.7042` · Macro F1 `0.6624` · Weighted F1 `0.6961` · Weighted ROC-AUC `0.9771` *(RF Acc `0.7384`, Macro F1 `0.6842`)* |
| **Job Recommender** | `30,000`-feature TF-IDF + Cosine + 55/25/20 Blend | `P@5 = 0.3367` · `P@10 = 0.3233` across `24,918` jobs (`120` evaluated resumes) |
| **Job Clustering & Topics** | `TruncatedSVD(50)` + `KMeans(k=16)` + `NMF(10)` | Silhouette `0.1654` (`4,000`-row deterministic sample) · `10` latent skill topics |
| **Model B (Fit Predictor)** | `XGBoost` (`12` pairwise features, `GroupShuffleSplit`) | Accuracy `0.9598` · Precision `0.9348` · Recall `0.9674` · F1 `0.9509` · ROC-AUC `0.9915` |
| **Automated Test Suite** | `python -m pytest -v` (`tests/test_features.py`, `tests/test_realtime_intern.py`) | `18` unit, integration, FastAPI `TestClient`, Auth, Parser & Streamlit `AppTest` tests |
