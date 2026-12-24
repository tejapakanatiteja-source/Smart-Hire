SMARTHIRE DATA PREPARATION REPORT
========================================

Raw rows: 2,484 resumes; 22,000 Naukri jobs; 1,068 job descriptions.
Clean rows: 2,482 resumes; 22,000 Naukri jobs; 1,038 job descriptions.
Combined job master: 23,033 rows.

Removed duplicates: 2 resume text duplicates; 0 Naukri ID duplicates; 30 repeated JobIDs.

RESUME CATEGORY MODEL
Algorithm: TF-IDF + Logistic Regression
Train rows: 1985
Test rows: 497
Accuracy: 0.6680
Macro F1: 0.6208
Weighted F1: 0.6515

IMPORTANT LIMITATIONS
- Naukri 'skills' column has only 45 unique values and appears to contain broad functional-area labels (e.g. ITES, Marketing), not detailed skill lists.
- The Job Description dataset has repeated JobID values; kept the first record for each JobID.
- Resume category classifier predicts one of the 24 labels in the supplied Resume dataset; it does not directly predict job fit.
- The two job datasets have different schemas; combined_jobs_master.csv standardizes common fields and retains source provenance.
- The classifier is a baseline model; evaluate on fresh, representative resumes before deployment.

Files:
- clean_resumes.csv
- clean_naukri_jobs.csv
- clean_job_descriptions.csv
- combined_jobs_master.csv
- resume_category_model.pkl
- analysis_report.json
