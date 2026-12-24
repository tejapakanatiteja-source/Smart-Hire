# SmartHire — Resume-to-Job Matching & Career Guidance Engine

An end-to-end **classical machine learning** portal (zero LLMs or generative AI) that analyzes uploaded resumes (PDF/DOCX/TXT), classifies candidate domains, recommends top matching jobs from a unified corpus, predicts shortlisting fit scores, and generates actionable skill-gap reports with a rule-based career mentor.

## Project Structure

```text
smart_hire___project/
├── README.md
├── ARCHITECTURE.md                 # End-to-end system architecture, data flows & schemas
├── requirements.txt
├── .gitignore
├── app.py                          # Root compatibility entrypoint
├── app/
│   └── streamlit_app.py            # Interactive Streamlit web portal
├── data/
│   ├── raw/                        # Original Kaggle CSVs (untouched)
│   ├── interim/                    # Standardized intermediate tables
│   └── processed/                  # Model-ready resumes, jobs_corpus & fit pairs
├── notebooks/
│   ├── 01_eda.ipynb                # Dataset & skill exploratory analysis
│   ├── 02_resume_classifier.ipynb  # Supervised Model A evaluation
│   ├── 03_recommender.ipynb        # Unsupervised TF-IDF recommender & P@K
│   ├── 04_clustering_topics.ipynb  # K-Means clustering, PCA/SVD & NMF topics
│   └── 05_fit_predictor.ipynb      # Supervised Model B (LR vs RF vs XGBoost)
├── src/
│   ├── config.py                   # Paths, parameters, skill taxonomies
│   ├── data/
│   │   ├── load_data.py            # Dataset loaders
│   │   └── preprocess.py           # Text cleaning, skill extraction, corpus merge
│   ├── features/
│   │   ├── text_features.py        # TF-IDF vectorizers
│   │   └── match_features.py       # Skill overlap, experience & education match
│   ├── models/
│   │   ├── classifier.py           # Model A: Resume Category Classifier
│   │   ├── recommender.py          # Unsupervised TF-IDF Cosine Recommender
│   │   ├── clustering.py           # K-Means + NMF + Skill-Gap + Rule-Based Mentor
│   │   └── fit_predictor.py        # Model B: Shortlisting Fit Predictor
│   ├── parsing/
│   │   └── resume_parser.py        # PDF/DOCX/TXT text & profile extraction
│   ├── evaluate.py                 # Evaluation plots & metric aggregation
│   ├── generate_report.py          # Generates reports/final_report.pdf
│   ├── realtime_engine.py          # Low-latency real-time inference & skill simulator
│   └── train_pipeline.py           # End-to-end training & evaluation runner
├── api/
│   └── main.py                     # Real-time FastAPI REST inference service
├── models/                         # Saved .pkl models & vectorizer bundles
├── reports/
│   ├── figures/                    # Confusion matrices, elbow/silhouette, PCA & architecture plots
│   ├── metrics_summary.json        # Observed metrics from training pipeline
│   └── final_report.pdf            # Written industrial project report
└── tests/
    ├── test_features.py            # Core ML, parsing & preprocessing pytest suite
    └── test_realtime_intern.py     # Real-time engine, FastAPI, Auth & Streamlit AppTest suite
```

## Implemented ML Modules & Observed Benchmarks

- **Dataset Corpus**: `2,481` deduplicated resumes across `24` categories + `24,918` merged job postings (`22,000` Naukri + `1,038` Job Description Dataset + `1,880` curated Kaggle Job Descriptions).
- **Model A — Resume Category Classifier** (80/20 stratified split):
  - Logistic Regression: Accuracy `0.6720`, Macro F1 `0.6235`, Weighted ROC-AUC `0.9650`
  - **LinearSVC (Calibrated, Selected by Weighted ROC-AUC)**: Accuracy `0.7042`, Macro F1 `0.6624`, Weighted F1 `0.6961`, Weighted ROC-AUC `0.9771`
  - Random Forest: Accuracy `0.7384`, Macro F1 `0.6842`, Weighted F1 `0.7214`, Weighted ROC-AUC `0.9767`
- **Unsupervised Job Recommender**: `30,000`-feature TF-IDF + cosine similarity (`P@5 = 0.3367`, `P@10 = 0.3233`).
- **Job Clustering & Topic Modeling**: `TruncatedSVD(50)` + K-Means (`k = 16`, Silhouette `0.1654`) + NMF (`10` topics).
- **Model B — Shortlisting Fit Predictor** (`5,305` `(resume, job)` pairs, GroupShuffleSplit):
  - Logistic Regression: Accuracy `0.8879`, F1 `0.8670`, ROC-AUC `0.9466`
  - Random Forest: Accuracy `0.9561`, F1 `0.9475`, ROC-AUC `0.9872`
  - **XGBoost (Selected)**: Accuracy `0.9598`, F1 `0.9509`, ROC-AUC `0.9915`

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full ML training, evaluation & figure generation pipeline
python -m src.train_pipeline

# 3. Generate the PDF report
python -m src.generate_report

# 4. Run unit & real-time API tests
python -m pytest -v

# 5. Launch the Streamlit real-time web portal
streamlit run app/streamlit_app.py

# 6. Launch the FastAPI real-time REST service (Swagger UI at /docs)
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full 5-layer system architecture, Mermaid sequence/component diagrams, database schema, and data-flow specifications, and [INTERN_MINI_PROJECT.md](INTERN_MINI_PROJECT.md) for the real-time intern mode, "What-If" skill simulator, and API usage guide.
