"""Unit and integration tests for SmartHire parsing, features, and ML modules."""

from pathlib import Path  # Import Path for filesystem path handling.
import pandas as pd  # Import pandas for reading job corpus CSV files and Series checks.

from src.config import (  # Import persisted model and report artifact paths from config.
    CLASSIFIER_MODEL_PATH,  # Path to the trained resume classifier artifact.
    CLUSTERING_BUNDLE_PATH,  # Path to the saved clustering bundle artifact.
    FINAL_REPORT_PATH,  # Path to the generated final evaluation report file.
    FIT_PREDICTOR_MODEL_PATH,  # Path to the trained job fit predictor artifact.
    RECOMMENDER_BUNDLE_PATH,  # Path to the saved job recommender bundle artifact.
)
from src.data.preprocess import clean_text, infer_job_domain, parse_experience_range  # Import text cleaning and job metadata helpers.
from src.features.match_features import (  # Import pair feature builder and matching metric helpers.
    PAIR_FEATURE_COLUMNS,  # List of required feature column names for job-resume pairs.
    build_pair_feature_vector,  # Function that builds the feature dictionary for a resume-job pair.
    compute_education_match,  # Function that scores education level compatibility.
    compute_experience_match,  # Function that scores experience range compatibility.
    compute_skill_overlap,  # Function that computes matched/missing skills, coverage, and Jaccard score.
)
from src.models.classifier import load_classifier, predict_resume_category  # Import resume classifier loader and predictor.
from src.models.clustering import (  # Import clustering assignment, skill gap, and mentor utilities.
    assign_resume_to_cluster,  # Function that maps a resume to a job cluster profile.
    generate_skill_gap_report,  # Function that identifies missing skills relative to cluster/jobs.
    load_clustering_bundle,  # Function that loads the persisted clustering bundle.
    rule_based_career_mentor,  # Function that generates rule-based career guidance answers.
)
from src.models.fit_predictor import load_fit_predictor, predict_job_fit_scores  # Import fit predictor loader and scorer.
from src.models.recommender import load_recommender_bundle, recommend_jobs  # Import recommender loader and job ranking helper.
from src.parsing.resume_parser import extract_skills, extract_text_from_bytes, parse_resume_profile  # Import resume parsing helpers.


def test_clean_text_preserves_tech_tokens():  # Test that clean_text keeps tech symbols and strips URLs/emails.
    raw = "Senior C++ / C# & .NET Engineer! Visit https://example.com or email dev@test.com"  # Define sample input with tech tokens, URL, and email.
    cleaned = clean_text(raw)  # Run text preprocessing on the sample string.
    assert "c++" in cleaned  # Verify the C++ token is preserved in lowercase.
    assert "c#" in cleaned  # Verify the C# token is preserved in lowercase.
    assert ".net" in cleaned  # Verify the .NET token is preserved in lowercase.
    assert "https" not in cleaned  # Verify URL protocol text is removed.
    assert "dev@test.com" not in cleaned  # Verify email address is removed.


def test_skill_extraction_and_profile_parsing():  # Test structured resume profile extraction on a sample bio.
    sample = (  # Define a sample Data Scientist resume snippet.
        "Data Scientist with 3+ years experience. Master's degree (M.Tech). "  # Include experience and degree cues.
        "Proficient in Python, SQL, Scikit-learn, Machine Learning, Communication, and Problem-Solving."  # Include technical and soft skills.
    )
    profile = parse_resume_profile(sample)  # Parse the sample text into a structured profile dictionary.
    assert "Python" in profile["technical_skills"]  # Verify Python is extracted as a technical skill.
    assert "SQL" in profile["technical_skills"]  # Verify SQL is extracted as a technical skill.
    assert "Scikit-learn" in profile["technical_skills"]  # Verify Scikit-learn is extracted as a technical skill.
    assert "Communication" in profile["soft_skills"]  # Verify Communication is extracted as a soft skill.
    assert "Problem Solving" in profile["soft_skills"]  # Verify hyphenated Problem-Solving normalizes to Problem Solving.
    assert profile["years_experience"] >= 3.0  # Verify extracted experience is at least 3.0 years.
    assert profile["education_level"] == 3  # Verify Master's / M.Tech maps to education level 3.


def test_txt_bytes_extraction():  # Test UTF-8 text extraction from raw .txt file bytes.
    text = extract_text_from_bytes("cv.txt", b"Python Developer with SQL and Docker.")  # Decode sample TXT bytes.
    assert "Python Developer" in text  # Verify expected phrase appears in extracted text.


def test_parse_experience_and_domain():  # Test experience range parsing and job domain inference.
    assert parse_experience_range("2 - 5 yrs") == (2.0, 5.0, 3.5)  # Verify numeric range returns min, max, and midpoint.
    assert parse_experience_range("Fresher") == (0.0, 1.0, 0.5)  # Verify Fresher parses to entry-level tuple.
    assert infer_job_domain("Python Backend Developer", "IT-Software", "Python; SQL") == "INFORMATION-TECHNOLOGY"  # Verify IT job infers INFORMATION-TECHNOLOGY domain.


def test_match_features_and_overlap():  # Test skill overlap, experience/education scoring, and pair feature vector.
    matched, missing, cov, jaccard = compute_skill_overlap(  # Compute overlap metrics between resume and job skills.
        ["Python", "SQL", "Git"],  # Pass candidate skill list.
        ["Python", "SQL", "Docker", "Kubernetes"],  # Pass job required skill list.
    )
    assert matched == ["Python", "SQL"]  # Verify matched skills are Python and SQL.
    assert missing == ["Docker", "Kubernetes"]  # Verify missing skills are Docker and Kubernetes.
    assert cov == 0.5  # Verify coverage is 2/4 = 0.5.
    assert 0.0 < jaccard < 1.0  # Verify Jaccard similarity falls strictly between 0 and 1.
    assert compute_experience_match(3.0, 2.0, 5.0) == 1.0  # Verify experience within range yields perfect score 1.0.
    assert compute_experience_match(0.5, 4.0, 6.0) < 0.5  # Verify under-experienced candidate scores below 0.5.
    assert compute_education_match(3, 2) == 1.0  # Verify higher education than required scores 1.0.

    vec = build_pair_feature_vector(  # Build full resume-job pair feature dictionary.
        resume_skills=["Python", "SQL"],  # Candidate technical skills list.
        resume_years=3.0,  # Candidate years of experience.
        resume_edu_level=2,  # Candidate ordinal education level.
        resume_word_count=300,  # Candidate resume word count.
        job_skills=["Python", "SQL", "Docker"],  # Required job skills list.
        job_min_years=2.0,  # Minimum job experience years.
        job_max_years=4.0,  # Maximum job experience years.
        job_edu_level=2,  # Required job ordinal education level.
        tfidf_cosine_sim=0.45,  # Mock TF-IDF cosine similarity score.
        title_overlap_ratio=0.5,  # Mock title token overlap ratio.
    )
    assert set(PAIR_FEATURE_COLUMNS).issubset(vec.keys())  # Verify all expected feature column keys are present.


def test_persisted_models_inference_end_to_end():  # Test end-to-end inference across all persisted ML artifacts.
    assert CLASSIFIER_MODEL_PATH.exists()  # Verify classifier model file exists on disk.
    assert RECOMMENDER_BUNDLE_PATH.exists()  # Verify recommender bundle file exists on disk.
    assert CLUSTERING_BUNDLE_PATH.exists()  # Verify clustering bundle file exists on disk.
    assert FIT_PREDICTOR_MODEL_PATH.exists()  # Verify fit predictor model file exists on disk.
    assert FINAL_REPORT_PATH.exists()  # Verify final evaluation report file exists on disk.

    sample_cv = (  # Define a sample ML Engineer resume text.
        "Machine Learning Engineer with 2 years experience in Python, Pandas, NumPy, "  # Include role, experience, and core data libraries.
        "Scikit-learn, SQL, Flask, Docker, and Git. B.Tech in Computer Science."  # Include additional tools and degree.
    )
    clf = load_classifier()  # Load the trained resume category classifier.
    cat, top3 = predict_resume_category(sample_cv, model=clf, top_k=3)  # Predict top category and top 3 probabilities.
    assert isinstance(cat, str) and len(cat) > 0  # Verify predicted category is a non-empty string.
    assert len(top3) == 3  # Verify three candidate category predictions are returned.

    rec_bundle = load_recommender_bundle()  # Load the saved job recommender bundle.
    clu_bundle = load_clustering_bundle()  # Load the saved clustering bundle.
    fit_art = load_fit_predictor()  # Load the saved job fit predictor artifact.

    jobs_df = pd.read_csv(Path("data/processed/jobs_corpus.csv"), nrows=500)  # Load a 500-row slice of the jobs corpus for mentor context.
    # Build quick test slice with recommender bundle indices matching full corpus if needed
    full_jobs = pd.read_csv(Path("data/processed/jobs_corpus.csv"))  # Load the full jobs corpus to align with recommender indices.
    tech, _ = extract_skills(sample_cv)  # Extract technical skills from the sample resume.
    recs = recommend_jobs(sample_cv, tech, full_jobs, bundle=rec_bundle, top_n=5)  # Retrieve top 5 recommended jobs.
    assert len(recs) == 5  # Verify exactly 5 recommendations are returned.

    profile = parse_resume_profile(sample_cv)  # Parse structured profile from sample resume.
    scored = predict_job_fit_scores(profile, clean_text(sample_cv), recs, fit_artifact=fit_art)  # Predict fit scores for recommended jobs.
    assert "fit_score_pct" in scored.columns  # Verify fit_score_pct column is added to results.
    assert (scored["fit_score_pct"] >= 0).all() and (scored["fit_score_pct"] <= 100).all()  # Verify all fit scores lie within [0, 100].

    _, c_profile, _ = assign_resume_to_cluster(sample_cv, rec_bundle, clu_bundle)  # Assign the sample resume to its nearest job cluster.
    gap = generate_skill_gap_report(tech, c_profile, top_matched_jobs=scored)  # Generate skill gap report against cluster and matched jobs.
    assert "missing_skills" in gap  # Verify missing_skills key exists in the skill gap report.
    mentor_reply = rule_based_career_mentor(  # Query the rule-based career mentor about missing skills.
        "What skills am I missing?", cat, gap, top_jobs_df=scored, jobs_df=jobs_df  # Pass question, category, gap report, and job tables.
    )
    assert "Skill-Gap" in mentor_reply or "missing" in mentor_reply.lower()  # Verify mentor response addresses skill gaps.


def test_kaggle_jd_schema_curating_and_standardization(tmp_path):  # Test streaming dedup and schema mapping for Kaggle job_descriptions.csv.
    from src.data.load_data import is_kaggle_jd_schema, stream_deduplicate_kaggle_jd
    from src.data.preprocess import standardize_kaggle_job_descriptions

    sample_csv = tmp_path / "job_descriptions.csv"
    sample_df = pd.DataFrame([
        {
            "Job Id": "101",
            "Experience": "5 to 15 Years",
            "Qualifications": "B.Tech",
            "Salary Range": "$60K-$90K",
            "location": "Bengaluru",
            "Country": "India",
            "Work Type": "Intern",
            "Job Title": "Web Developer",
            "Role": "Frontend Web Developer",
            "Job Description": "Build responsive web interfaces.",
            "skills": "HTML, CSS, JavaScript Frontend frameworks (e.g., React, Angular)",
            "Responsibilities": "Develop reusable UI components.",
            "Company": "Acme Tech",
            "Company Profile": '{"Sector":"Technology","Industry":"Software"}',
        },
        {
            "Job Id": "102",
            "Experience": "0 to 8 Years",
            "Qualifications": "BCA",
            "Salary Range": "$55K-$85K",
            "location": "Pune",
            "Country": "India",
            "Work Type": "Intern",
            "Job Title": "Web Developer",
            "Role": "Frontend Web Developer",
            "Job Description": "Build responsive web interfaces.",
            "skills": "HTML, CSS, JavaScript Frontend frameworks (e.g., React, Angular)",
            "Responsibilities": "Develop reusable UI components.",
            "Company": "Beta Labs",
            "Company Profile": '{"Sector":"Technology","Industry":"Software"}',
        },
        {
            "Job Id": "103",
            "Experience": "3 to 10 Years",
            "Qualifications": "BA",
            "Salary Range": "$70K-$110K",
            "location": "Austin",
            "Country": "USA",
            "Work Type": "Full-Time",
            "Job Title": "Web Developer",
            "Role": "Frontend Web Developer",
            "Job Description": "Build responsive web interfaces.",
            "skills": "HTML, CSS, JavaScript Frontend frameworks (e.g., React, Angular)",
            "Responsibilities": "Develop reusable UI components.",
            "Company": "Gamma Corp",
            "Company Profile": '{"Sector":"Technology","Industry":"Software"}',
        },
    ])
    sample_df.to_csv(sample_csv, index=False)

    assert is_kaggle_jd_schema(sample_df.columns) is True
    dedup = stream_deduplicate_kaggle_jd(sample_csv)
    assert len(dedup) == 2  # Two distinct (Job Title, Role, Work Type) pairs; Intern keeps 0-to-8 representative.
    intern_row = dedup[dedup["Work Type"] == "Intern"].iloc[0]
    assert intern_row["Job Id"] == "102"

    std = standardize_kaggle_job_descriptions(dedup)
    assert len(std) == 2
    intern_std = std[std["ExperienceLevel"] == "Intern"].iloc[0]
    assert intern_std["Title"] == "Frontend Web Developer Intern"
    assert intern_std["YearsOfExperience"] == "0-1"
    assert intern_std["Source"] == "Kaggle Job Descriptions"
    assert "React" in intern_std["Skills"]
    assert "Frontend frameworks" in intern_std["Skills"]
    ft_std = std[std["Title"] == "Frontend Web Developer"].iloc[0]
    assert "Bachelor of Arts" in ft_std["Education"]


def test_processed_corpus_includes_kaggle_and_diversifies_recommendations():  # Verify processed corpus includes Kaggle JDs and recommender avoids duplicate templates.
    full_jobs = pd.read_csv(Path("data/processed/jobs_corpus.csv"))
    assert "Kaggle Job Descriptions" in set(full_jobs["Source"].astype(str))
    assert (full_jobs["Source"] == "Kaggle Job Descriptions").sum() == 1880

    rec_bundle = load_recommender_bundle()
    recs = recommend_jobs(
        "Frontend Web Developer with HTML, CSS, JavaScript, React, Angular, UI/UX skills.",
        ["HTML", "CSS", "JavaScript", "React", "Angular"],
        full_jobs,
        bundle=rec_bundle,
        top_n=5,
        source_filter="Kaggle Job Descriptions",
        intern_fresher_only=False,
    )
    assert len(recs) == 5
    assert recs["Title"].nunique() == 5


def test_system_architecture_docs_and_diagram(tmp_path):  # Verify ARCHITECTURE.md and system architecture PNG generation.
    from src.evaluate import plot_system_architecture

    arch_doc = Path("ARCHITECTURE.md")
    assert arch_doc.exists()
    doc_text = arch_doc.read_text(encoding="utf-8")
    assert "SmartHireRealtimeEngine" in doc_text
    assert "LinearSVC_Calibrated" in doc_text
    assert "XGBoost" in doc_text

    out_png = tmp_path / "08_system_architecture.png"
    generated = plot_system_architecture(out_png)
    assert generated.exists() and generated.stat().st_size > 10_000
    assert Path("reports/figures/08_system_architecture.png").exists()
