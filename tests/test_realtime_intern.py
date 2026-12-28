"""Unit and API tests for SmartHire real-time intern matching, skill simulation, and FastAPI."""

from fastapi.testclient import TestClient  # Import FastAPI test client for HTTP endpoint assertions.
import pandas as pd  # Import pandas for constructing test DataFrames.

from api.main import app  # Import the FastAPI application instance.
from src.models.recommender import build_intern_fresher_mask  # Import mask builder for intern/fresher filtering.
from src.realtime_engine import SmartHireRealtimeEngine  # Import real-time resume analysis engine.

SAMPLE_INTERN_CV = (  # Define reusable sample student resume text for tests.
    "Final-year B.Tech Computer Science student seeking a Machine Learning or Data Science Internship. "  # Career objective and degree line.
    "Skills: Python, SQL, Pandas, NumPy, Scikit-learn, Machine Learning, Git, GitHub, Streamlit. "  # Technical skills line.
    "Built a student placement prediction project achieving 89% accuracy. "  # Project description with quantified metric.
    "Soft Skills: Communication, Problem Solving, Teamwork."  # Soft skills line.
)


def test_intern_fresher_mask_excludes_false_positives():  # Test that intern/fresher mask rejects words like 'International'.
    df = pd.DataFrame([  # Construct a small synthetic jobs DataFrame.
        {"Title": "Data Science Intern", "exp_min_years": 0.0, "exp_max_years": 1.0},  # True intern role.
        {"Title": "Trainee/intern", "exp_min_years": 0.0, "exp_max_years": 0.0},  # True trainee/intern role.
        {"Title": "International Voice Process Executive", "exp_min_years": 0.0, "exp_max_years": 5.0},  # False-positive substring trap.
        {"Title": "Senior Python Lead", "exp_min_years": 5.0, "exp_max_years": 9.0},  # Senior experienced role.
        {"Title": "Software Developer", "exp_min_years": 0.0, "exp_max_years": 1.0},  # Generic entry-level role without intern in title.
    ])

    strict_mask = build_intern_fresher_mask(df, strict_title_only=True)  # Build strict mask matching only explicit intern/fresher titles.
    assert strict_mask.tolist() == [True, True, False, False, False]  # Verify only the first two rows pass strict filtering.

    broad_mask = build_intern_fresher_mask(df, strict_title_only=False)  # Build broad mask including 0-1 yr entry-level roles.
    assert broad_mask.tolist() == [True, True, False, False, True]  # Verify the entry-level Software Developer row is also included.


def test_realtime_engine_and_skill_simulator():  # Test end-to-end real-time engine analysis and skill-boost simulation.
    engine = SmartHireRealtimeEngine.load()  # Load the real-time engine with persisted artifacts.
    seen_steps = []  # Initialize list to capture progress callback invocations.
    res = engine.analyze_resume(  # Run full analysis on the sample intern resume.
        SAMPLE_INTERN_CV,  # Pass sample intern CV text.
        top_n=5,  # Request top 5 job recommendations.
        intern_fresher_only=True,  # Restrict matches to intern/fresher roles.
        on_step=lambda idx, name, ms: seen_steps.append((idx, name, ms)),  # Record each step index, name, and duration.
    )
    assert [idx for idx, _, _ in seen_steps] == [1, 2, 3, 4, 5]  # Verify all 5 pipeline stages fired in order.
    assert res["predicted_category"]  # Verify a non-empty predicted job category is returned.
    assert len(res["recommendations"]) == 5  # Verify exactly 5 recommendations are returned.
    assert res["latency_ms"]["total_ms"] > 0.0  # Verify total latency timing is positive.
    assert res["intern_readiness"]["total_checks"] == 7  # Verify intern readiness checklist reports 7 checks.

    missing = res["skill_gap"]["missing_skills"]  # Extract missing skills from the skill-gap report.
    boost_skills = missing[:2] if missing else ["Docker", "AWS"]  # Pick up to two missing skills, or defaults if none.
    sim = engine.simulate_skill_boost(  # Simulate adding those skills to the resume.
        SAMPLE_INTERN_CV,  # Base resume text for simulation.
        added_skills=boost_skills,  # Skills to add hypothetically.
        top_n=5,  # Request top 5 simulated recommendations.
        intern_fresher_only=True,  # Keep intern/fresher filter enabled.
    )
    assert sim["deltas"]["readiness_pct_after"] >= sim["deltas"]["readiness_pct_before"]  # Verify readiness does not decrease after adding skills.


def test_fastapi_realtime_endpoints():  # Test FastAPI health, analyze, upload, simulate-skills, and mentor endpoints.
    with TestClient(app) as client:  # Open a managed TestClient session against the FastAPI app.
        health = client.get("/health")  # Send GET request to the health endpoint.
        assert health.status_code == 200  # Verify HTTP 200 OK status.
        h_data = health.json()  # Parse JSON response payload.
        assert h_data["status"] == "ok"  # Verify reported service status is 'ok'.
        assert h_data["total_jobs"] > 0  # Verify corpus contains at least one job.
        assert h_data["intern_and_entry_jobs"] > 0  # Verify intern/entry-level job count is positive.

        analyze = client.post(  # Send POST request to analyze raw resume text.
            "/api/v1/analyze",  # Analyze endpoint URL path.
            json={  # JSON request body.
                "resume_text": SAMPLE_INTERN_CV,  # Sample resume text payload.
                "top_n": 5,  # Number of recommendations requested.
                "intern_fresher_only": True,  # Filter to intern/fresher postings.
            },
        )
        assert analyze.status_code == 200  # Verify HTTP 200 OK status.
        a_data = analyze.json()  # Parse JSON analysis response.
        assert len(a_data["recommendations"]) == 5  # Verify 5 job recommendations are returned.
        assert "latency_ms" in a_data  # Verify latency breakdown is included.
        assert "intern_readiness" in a_data  # Verify intern readiness metrics are included.

        upload = client.post(  # Send multipart file upload request.
            "/api/v1/upload",  # Upload endpoint URL path.
            files={"file": ("intern_cv.txt", SAMPLE_INTERN_CV.encode("utf-8"), "text/plain")},  # Attach UTF-8 encoded TXT resume.
            data={"top_n": "3", "intern_fresher_only": "true"},  # Pass form parameters for top_n and intern filter.
        )
        assert upload.status_code == 200  # Verify HTTP 200 OK status.
        assert len(upload.json()["recommendations"]) == 3  # Verify 3 job recommendations are returned.

        sim = client.post(  # Send POST request to simulate adding skills.
            "/api/v1/simulate-skills",  # Skill simulation endpoint URL path.
            json={  # JSON request body.
                "resume_text": SAMPLE_INTERN_CV,  # Base resume text.
                "added_skills": ["Docker", "Power BI"],  # Hypothetical skills to add.
                "top_n": 5,  # Number of recommendations requested.
                "intern_fresher_only": True,  # Keep intern/fresher filter enabled.
            },
        )
        assert sim.status_code == 200  # Verify HTTP 200 OK status.
        assert "deltas" in sim.json()  # Verify delta metrics are returned.

        mentor = client.post(  # Send POST request to the career mentor endpoint.
            "/api/v1/mentor",  # Mentor endpoint URL path.
            json={  # JSON request body.
                "resume_text": SAMPLE_INTERN_CV,  # Candidate resume text.
                "question": "What skills am I missing for Data Analyst?",  # Target role question.
                "intern_fresher_only": True,  # Keep intern/fresher filter enabled.
            },
        )
        assert mentor.status_code == 200  # Verify HTTP 200 OK status.
        assert "answer" in mentor.json()  # Verify mentor response includes an answer field.

        # Web frontend SPA routes & assets load directly with zero login page
        for route in ["/", "/analyzer", "/jobs", "/skill-gap", "/about"]:
            page = client.get(route)
            assert page.status_code == 200
            assert "Smart" in page.text and "Hire" in page.text
            assert "login.html" not in page.text
            assert "Sign In" not in page.text

        assert client.get("/styles.css").status_code == 200
        assert client.get("/app.js").status_code == 200
        assert client.get("/content.js").status_code == 200
        assert client.get("/api/v1/samples").status_code == 200

        facets = client.get("/api/v1/jobs/facets")
        assert facets.status_code == 200
        assert len(facets.json()["clusters"]) > 0

        jobs_browse = client.get("/api/v1/jobs", params={"q": "Python", "limit": 5})
        assert jobs_browse.status_code == 200
        assert len(jobs_browse.json()["jobs"]) > 0

        jobs_rank = client.post(
            "/api/v1/jobs/rank",
            json={"resume_text": SAMPLE_INTERN_CV, "limit": 5},
        )
        assert jobs_rank.status_code == 200
        rj = jobs_rank.json()
        assert rj["ranked"] is True
        assert len(rj["jobs"]) == 5
        assert rj["jobs"][0]["match_score_pct"] is not None

        sg = client.post(
            "/api/v1/skill-gap",
            json={"skills": ["Python", "SQL"], "mode": "category", "target": "Data Science"},
        )
        assert sg.status_code == 200
        sg_data = sg.json()
        assert "coverage_pct" in sg_data
        assert len(sg_data["comparison_bars"]) > 0

        clusters = client.get("/api/v1/clusters")
        assert clusters.status_code == 200
        cl_data = clusters.json()
        assert cl_data["chosen_k"] > 0
        assert len(cl_data["clusters"]) == cl_data["chosen_k"]
        assert len(cl_data["scatter_points"]) > 0


def test_streamlit_direct_access_navigation_and_no_login():  # Test direct un-gated Streamlit access, top navigation, and widgets.
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    app_file = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"
    at = AppTest.from_file(app_file, default_timeout=40)
    at.run()
    assert not at.exception
    button_labels = [b.label for b in at.button]
    assert "Login" not in button_labels
    assert "Logout" not in button_labels
    assert "Sign In" not in button_labels

    # Top navigation buttons stay hidden on Home until Get Started is clicked
    expected_pages = [
        "Dashboard",
        "Resume Analyzer",
        "Job Recommendations",
        "Skill Gap Analysis",
        "Learning Roadmap",
        "Model Information",
    ]
    for page in expected_pages:
        assert not any(b.key == f"nav_top_{page}" for b in at.button)

    # Clicking Get Started reveals all 6 top navigation buttons & opens 3-category Analyzer
    at.button(key="home_get_started_btn").click().run()
    assert not at.exception
    for page in expected_pages:
        assert any(b.key == f"nav_top_{page}" for b in at.button)
    for cat_key in ["ra_cat_pdf", "ra_cat_word", "ra_cat_text"]:
        assert any(b.key == cat_key for b in at.button)

    # Visit every section via top navbar and verify zero exceptions
    for page in expected_pages:
        at.button(key=f"nav_top_{page}").click().run()
        assert not at.exception

    # Skill Gap Analysis Career Mentor preset buttons populate input & display mentor answer
    at.button(key="nav_top_Skill Gap Analysis").click().run()
    for btn_key, expected_q, expected_snippet in [
        ("sg_q1", "What skills am I missing?", "Skill-Gap Diagnosis"),
        ("sg_q2", "Which job family fits me best?", "Your resume aligns with"),
        ("sg_q3", "What skills am I missing for Data Analyst?", "Role Analysis for 'Data Analyst'"),
    ]:
        at.button(key=btn_key).click().run()
        assert not at.exception
        assert at.text_input(key="sg_mentor_input").value == expected_q
        assert any(expected_snippet in md.value for md in at.markdown)

    # Learning Roadmap allows changing target role modes cleanly
    at.button(key="nav_top_Learning Roadmap").click().run()
    for mode in ["By Job Family", "By Recommended Job", "Search Custom Role"]:
        at.selectbox(key="lr_role_mode").set_value(mode).run()
        assert not at.exception


def test_auth_service_signup_verify_reset_and_oauth(tmp_path):  # Test AuthService registration, OTP verification, reset, magic login, and OAuth.
    from src.auth.auth_service import AuthService  # Import AuthService locally for isolated DB test.

    db_file = tmp_path / "test_users.db"  # Place temporary SQLite DB inside pytest's tmp_path.
    auth = AuthService(db_path=db_file)  # Initialize AuthService backed by the temporary DB.

    # Seeded users work by email or username, while wrong credentials fail
    demo_login = auth.login_with_password("intern@smarthire.edu", "smarthire123")  # Log in seeded demo user by email.
    assert demo_login["ok"] is True  # Verify seeded email login succeeds.
    named_login = auth.login_with_password("janakiram", "smarthire123")  # Log in seeded user by username.
    assert named_login["ok"] is True  # Verify seeded username login succeeds.
    bad_pw = auth.login_with_password("janakiram", "wrong123")  # Attempt login with wrong password.
    assert bad_pw["ok"] is False  # Verify wrong password is rejected.
    assert "Incorrect username or password" in bad_pw["message"]  # Verify standard error message is returned.
    bad_user = auth.login_with_password("unknown_user", "smarthire123")  # Attempt login with unknown username.
    assert bad_user["ok"] is False  # Verify unknown user is rejected.
    assert "Incorrect username or password" in bad_user["message"]  # Verify standard error message is returned.

    # Register new user -> receives 6-digit verification OTP in mail preview (when SMTP unset)
    reg = auth.register_user("Asha Student", "asha@college.edu", "secret123")  # Register a new student account.
    assert reg["ok"] is True  # Verify registration succeeds.
    otp_code = reg["mail"]["code"]  # Extract the generated 6-digit email verification OTP.
    assert otp_code and len(otp_code) == 6  # Verify OTP is present and 6 characters long.

    # Cannot sign in before verifying email
    blocked = auth.login_with_password("asha@college.edu", "secret123")  # Attempt login before email verification.
    assert blocked["ok"] is False  # Verify login is blocked.
    assert blocked["needs_verification"] is True  # Verify response flags verification requirement.

    # Verify email OTP -> account activated
    verified = auth.verify_email_otp("asha@college.edu", otp_code)  # Submit the OTP to verify the email.
    assert verified["ok"] is True  # Verify OTP verification succeeds.
    assert verified["user"]["email"] == "asha@college.edu"  # Verify returned user record matches email.

    # Forgot password flow -> request OTP -> reset password -> login with new password
    fp = auth.request_password_reset("asha@college.edu")  # Request a password reset OTP.
    assert fp["ok"] is True  # Verify reset request succeeds.
    reset_code = fp["mail"]["code"]  # Read the reset OTP from the mail preview.
    reset_res = auth.reset_password_with_otp("asha@college.edu", reset_code, "newpass456")  # Reset password using OTP.
    assert reset_res["ok"] is True  # Verify password reset succeeds.

    assert auth.login_with_password("asha@college.edu", "secret123")["ok"] is False  # Verify old password no longer works.
    assert auth.login_with_password("asha@college.edu", "newpass456")["ok"] is True  # Verify new password succeeds.

    # Passwordless Email Magic OTP flow
    magic_req = auth.request_login_otp("magic@college.edu")  # Request passwordless login OTP.
    assert magic_req["ok"] is True  # Verify magic OTP request succeeds.
    magic_res = auth.login_with_otp("magic@college.edu", magic_req["mail"]["code"])  # Log in with the magic OTP.
    assert magic_res["ok"] is True  # Verify passwordless login succeeds.

    # OAuth user upsert (Google / GitHub)
    gh_user = auth.upsert_oauth_user("github", "Dev Intern", "dev@github.local")  # Create or update a GitHub OAuth user.
    assert gh_user["provider"] == "github"  # Verify stored auth provider is 'github'.


def test_accurate_skill_extraction_and_resume_flow_validation():  # Test ambiguous skill filtering, document validation, and 400 API rejections.
    from src.parsing.resume_parser import extract_skills, validate_resume_document  # Import skill extractor and document validator.

    # Ambiguous English words & URLs must NOT trigger false-positive skills
    noisy_prose = (  # Define prose containing ambiguous words ('go', 'C', 'R', 'excel') and a '.net' URL.
        "We are ready to go ahead with Option C in our R & D review. "  # Ambiguous words in natural English context.
        "Students who excel in teamwork can visit https://example.net for details."  # 'excel in' and '.net' domain trap.
    )
    tech_noisy, _ = extract_skills(noisy_prose)  # Extract technical skills from the noisy text.
    assert "Go" not in tech_noisy  # Verify verb 'go' is not misread as Go language.
    assert "C" not in tech_noisy  # Verify 'Option C' is not misread as C language.
    assert "R" not in tech_noisy  # Verify 'R & D' is not misread as R language.
    assert "Excel" not in tech_noisy  # Verify verb 'excel in' is not misread as Excel.
    assert ".NET" not in tech_noisy  # Verify URL suffix '.net' is not misread as .NET.

    # Genuine skill listings MUST be extracted accurately
    real_skills_line = "Technical Skills: Python, C, C++, R, Go, .NET, MS Excel, Postgres, Scikit-learn"  # Define explicit skills listing.
    tech_real, _ = extract_skills(real_skills_line)  # Extract technical skills from explicit listing.
    for expected in ["Python", "C", "C++", "R", "Go", ".NET", "Excel", "PostgreSQL", "Scikit-learn"]:  # Iterate over expected canonical skills.
        assert expected in tech_real  # Verify each genuine skill is extracted accurately.

    # Well-structured resume passes flow check
    structured_cv = (  # Define a complete, well-ordered student resume.
        "Asha Verma | asha@college.edu | +91-9876543210 | github.com/ashaverma\n"  # Contact header line.
        "OBJECTIVE\n"  # Objective heading.
        "Final-year Computer Science student seeking a Data Science Internship.\n"  # Objective body.
        "TECHNICAL SKILLS\n"  # Skills heading.
        "Python, SQL, Pandas, Scikit-learn, Git, Docker, Communication\n"  # Skills body.
        "PROJECTS\n"  # Projects heading.
        "Built a placement classifier achieving 91% accuracy across 1,500 records.\n"  # Quantified project line.
        "EDUCATION\n"  # Education heading.
        "B.Tech in Computer Science (2023 - 2027)."  # Degree line with future graduation span.
    )
    valid_res = validate_resume_document(structured_cv, filename="asha_cv.pdf")  # Validate the structured resume.
    assert valid_res["is_resume"] is True  # Verify document is accepted as a resume.
    assert valid_res["flow_status"] == "Well-Structured"  # Verify flow status is Well-Structured.
    assert len(valid_res["flow_checks"]) == 6  # Verify all 6 flow checks are returned.

    # Non-resume invoice document is rejected with explicit mistakes
    invoice_text = (  # Define a sample tax invoice document.
        "TAX INVOICE #INV-2026-441\n"  # Invoice header line.
        "Bill To: Acme Pvt Ltd | GSTIN: 29ABCDE1234F1Z5\n"  # Billing and GSTIN line.
        "Item: Office Monitor Qty 2 Subtotal: $400.00 Grand Total: $472.00 Amount Due: $472.00"  # Invoice totals line.
    )
    inv_res = validate_resume_document(invoice_text, filename="invoice.pdf")  # Validate the invoice document.
    assert inv_res["is_resume"] is False  # Verify invoice is rejected as non-resume.
    assert inv_res["document_type_guess"] == "Invoice / Receipt"  # Verify document type guess is Invoice / Receipt.
    assert len(inv_res["mistakes"]) >= 2  # Verify at least 2 explanatory mistake messages are listed.

    # FastAPI endpoints reject non-resumes with 400 and mistake details
    with TestClient(app) as client:  # Open a managed TestClient session.
        bad_upload = client.post(  # Upload the invoice text file to /api/v1/upload.
            "/api/v1/upload",  # Upload endpoint URL path.
            files={"file": ("invoice.txt", invoice_text.encode("utf-8"), "text/plain")},  # Attach encoded invoice text.
            data={"top_n": "5"},  # Pass top_n form field.
        )
        assert bad_upload.status_code == 400  # Verify endpoint rejects non-resume with HTTP 400.
        detail = bad_upload.json()["detail"]  # Extract error detail payload.
        assert detail["is_resume"] is False  # Verify detail confirms document is not a resume.
        assert detail["document_type"] == "Invoice / Receipt"  # Verify detected non-resume type matches.
        assert len(detail["mistakes"]) >= 2  # Verify detailed mistake reasons are returned.

        bad_analyze = client.post(  # Submit non-resume prose to /api/v1/analyze.
            "/api/v1/analyze",  # Analyze endpoint URL path.
            json={"resume_text": "Hello world, I like pizza and movies on weekends."},  # Non-resume text body.
        )
        assert bad_analyze.status_code == 400  # Verify endpoint rejects text with HTTP 400.
        assert bad_analyze.json()["detail"]["is_resume"] is False  # Verify detail confirms non-resume classification.


def test_senior_cv_skills_experience_and_resume_vs_cv_validation():  # Test senior CV parsing, auto career-stage routing, and Resume vs CV distinction.
    from src.parsing.resume_parser import extract_skills, extract_years_of_experience, validate_resume_document  # Import parser utilities locally.

    senior_cv = (  # Define a senior backend/cloud architect resume fixture.
        "RAHUL SHARMA\n"  # Candidate name.
        "rahul@example.com | +91-9876543210 | linkedin.com/in/rahulsharma\n"  # Contact line.
        "PROFESSIONAL SUMMARY\n"  # Summary heading.
        "Senior Staff Backend & Cloud Architect designing distributed systems and cloud-native APIs.\n"  # Senior summary line.
        "TECHNICAL SKILLS\n"  # Skills heading.
        "Languages: Python, Go, Java, C++, TypeScript, SQL\n"  # Programming languages line.
        "Frameworks & APIs: FastAPI, Spring Boot, Express.js, GraphQL, gRPC, REST APIs\n"  # Frameworks and APIs line.
        "Cloud & DevOps: AWS, EKS, Lambda, Kubernetes, Docker, Terraform, GitHub Actions, Prometheus, Grafana, Kong, Istio\n"  # Cloud and DevOps tools line.
        "Data & Testing: PostgreSQL, Redis, Elasticsearch, Snowflake, Kafka, Pytest, System Design\n"  # Data and testing tools line.
        "WORK EXPERIENCE\n"  # Experience heading.
        "Principal Engineer | FinTech Corp (Jan 2021 - Present)\n"  # Current role date range.
        "- Scaled payment microservices to 50k TPS with 99.99% uptime.\n"  # Quantified impact bullet.
        "Senior Software Engineer | CloudScale (2017 - 2020)\n"  # Prior role date range.
        "- Built Python and Kubernetes pipelines on AWS.\n"  # Prior role bullet.
        "EDUCATION\n"  # Education heading.
        "B.Tech in Computer Science (2012 - 2016)\n"  # Education line (must be excluded from work years).
    )

    tech, _ = extract_skills(senior_cv)  # Extract technical skills from the senior CV.
    for expected in [  # Iterate over all expected technical skills including custom section-listed tools.
        "Python", "Go", "Java", "C++", "TypeScript", "SQL",  # Core languages.
        "FastAPI", "Spring Boot", "Express.js", "GraphQL", "gRPC", "REST API",  # Frameworks and APIs.
        "AWS", "EKS", "Kubernetes", "Docker", "Terraform", "GitHub Actions",  # Cloud and orchestration tools.
        "Prometheus", "Grafana", "PostgreSQL", "Redis", "Elasticsearch",  # Observability and databases.
        "Snowflake", "Kafka", "Pytest", "System Design", "Kong", "Istio",  # Data, testing, design, and mesh/gateway tools.
    ]:
        assert expected in tech, f"Missing expected skill: {expected}"  # Assert each expected skill was extracted.
    assert "C" not in tech  # C++ alone must not falsely trigger C

    years = extract_years_of_experience(senior_cv)  # Estimate total experience from work history ranges.
    assert years >= 8.0  # Verify work span sums to at least 8.0 years.

    # Auto-detect career stage on senior CV should NOT return fresher/intern jobs
    engine = SmartHireRealtimeEngine.load()  # Load the real-time analysis engine.
    res = engine.analyze_resume(senior_cv, top_n=5, intern_fresher_only=None)  # Analyze with auto-detected career stage.
    assert res["effective_intern_fresher_only"] is False  # Verify senior CV disables intern/fresher restriction.
    for rec in res["recommendations"]:  # Inspect each returned recommendation.
        title_low = rec["Title"].lower()  # Lowercase job title for substring check.
        assert "fresher" not in title_low and "intern" not in title_low  # Verify no fresher or intern roles are recommended.

    # Senior (5+ yrs) experience filter returns real 5+ yr roles from numeric Naukri ranges
    senior_res = engine.analyze_resume(  # Run analysis with explicit Senior (5+ yrs) filter.
        senior_cv,  # Pass senior CV text.
        top_n=5,  # Request top 5 matches.
        experience_filter="Senior (5+ yrs)",  # Filter to senior-level roles.
        intern_fresher_only=False,  # Ensure intern/fresher filter is off.
    )
    assert len(senior_res["recommendations"]) == 5  # Verify 5 recommendations are returned.
    assert any(r["exp_min_years"] >= 4.0 for r in senior_res["recommendations"])  # Verify at least one role requires 4+ years.

    # Resume vs CV vs Non-Resume distinction
    concise_resume = (  # Define a concise industry Resume fixture.
        "Asha Verma | asha@college.edu | +91-9876543210\n"  # Contact line.
        "SUMMARY\nSoftware developer with 2 years experience in Python and React.\n"  # Summary section.
        "SKILLS\nPython, React, SQL, Docker, Git\n"  # Skills section.
        "EXPERIENCE\nBackend Developer (2024 - Present) - Built REST APIs improving latency by 30%.\n"  # Experience section.
        "EDUCATION\nB.Tech in Computer Science\n"  # Education section.
    )
    res_check = validate_resume_document(concise_resume, filename="asha_resume.pdf")  # Validate concise resume.
    assert res_check["is_resume"] is True  # Verify it is recognized as a valid resume.
    assert res_check["document_format"] == "Resume"  # Verify format is classified as Resume.

    academic_cv = (  # Define an academic Curriculum Vitae fixture.
        "CURRICULUM VITAE\n"  # Explicit CV header.
        "Dr. Priya Nair | priya.nair@uni.edu | +91-9876543210\n"  # Contact line.
        "RESEARCH INTERESTS\nMachine Learning, Natural Language Processing\n"  # Academic research section.
        "TEACHING EXPERIENCE\nAssistant Professor (2019 - Present)\n"  # Academic teaching section.
        "PUBLICATIONS\nNair, P., et al. (2024). Efficient Transformers. doi: 10.1145/12345\n"  # Publications with et al. and DOI.
        "SKILLS\nPython, PyTorch, TensorFlow, R, SQL\n"  # Skills section.
        "EDUCATION\nPh.D. in Computer Science\n"  # Doctorate education line.
    )
    cv_check = validate_resume_document(academic_cv, filename="priya_cv.pdf")  # Validate academic CV.
    assert cv_check["is_resume"] is True  # Verify it is accepted as a valid resume/CV.
    assert cv_check["document_format"] == "CV"  # Verify format is classified as CV.
    assert cv_check["document_type_guess"] == "Curriculum Vitae (CV)"  # Verify document type guess is Curriculum Vitae (CV).

    job_posting = (  # Define a job description / posting fixture.
        "Job Title: Senior Python Engineer\n"  # Job posting title line.
        "Job Description: We are looking for a Senior Python Engineer.\n"  # Job posting description line.
        "Key Responsibilities: Design backend services with Python, FastAPI, AWS, Docker.\n"  # Responsibilities line.
        "Required Qualifications: B.Tech in Computer Science, 5+ years experience.\n"  # Requirements line.
        "Skills: Python, FastAPI, AWS, Docker, PostgreSQL\n"  # Skills list in posting.
        "Apply now: hr@company.com\n"  # Call-to-action line.
    )
    jd_check = validate_resume_document(job_posting)  # Validate the job posting text.
    assert jd_check["is_resume"] is False  # Verify job posting is rejected as non-resume.
    assert jd_check["document_type_guess"] == "Job Description / Posting"  # Verify detected type is Job Description / Posting.

    cover_letter = (  # Define a cover letter fixture.
        "Dear Hiring Manager,\n"  # Salutation line.
        "I am writing to apply for the Senior Engineer position.\n"  # Cover letter opening sentence.
        "Please find my attached resume detailing my Python, AWS, and Kubernetes experience.\n"  # Attachment reference line.
        "Yours sincerely,\nRahul Sharma | rahul@mail.com\n"  # Closing signature line.
    )
    cl_check = validate_resume_document(cover_letter)  # Validate the cover letter text.
    assert cl_check["is_resume"] is False  # Verify cover letter is rejected as non-resume.
    assert cl_check["document_type_guess"] == "Cover Letter"  # Verify detected type is Cover Letter.


def test_custom_role_roadmap_unbiased_and_anchored_simulation():  # Verify custom role analysis & anchored boost ignore old-resume cluster bias.
    engine = SmartHireRealtimeEngine.load()
    hr_cv = (
        "SUMMARY\nHR Specialist with 4+ years experience in Recruitment, Talent Acquisition, "
        "Onboarding, Payroll, HRIS, Employee Relations, and Performance Management.\n"
        "SKILLS\nRecruitment, Talent Acquisition, Onboarding, Payroll, HRIS, Excel, Communication\n"
        "EDUCATION\nMBA in Human Resources Management."
    )

    # HR resume targeting Data Analyst must get Data Analyst skills, NOT IT Recruiter/HR skills
    da_res = engine.analyze_custom_role(hr_cv, "Data Analyst")
    assert da_res["matched_jobs_count"] > 0
    da_bench = da_res["benchmark_skills"]
    assert "SQL" in da_bench
    assert "Python" in da_bench
    assert "Recruitment" not in da_bench
    assert "Talent Acquisition" not in da_bench
    assert da_res["target_cluster"].get("cluster_id") != 4  # Must not stay stuck on HR/IT Recruiter cluster

    # Anchored simulation must start at skill_gap readiness and reach 100% when all gaps are closed
    missing = da_res["skill_gap"]["missing_skills"]
    assert len(missing) >= 3
    sim_p1 = engine.simulate_target_skill_boost(hr_cv, missing[:3], da_bench, da_res["recommendations_df"])
    assert sim_p1["deltas"]["readiness_pct_before"] == da_res["skill_gap"]["readiness_pct"]
    assert sim_p1["deltas"]["readiness_pct_after"] > sim_p1["deltas"]["readiness_pct_before"]
    sim_all = engine.simulate_target_skill_boost(hr_cv, missing, da_bench, da_res["recommendations_df"])
    assert sim_all["deltas"]["readiness_pct_after"] == 100.0

    # ML Intern targeting Java Developer, React Developer, and UI/UX Designer gets role-specific skills
    java_res = engine.analyze_custom_role(SAMPLE_INTERN_CV, "Java Developer")
    assert "Java" in java_res["benchmark_skills"]
    assert "Spring" in java_res["benchmark_skills"]

    react_res = engine.analyze_custom_role(SAMPLE_INTERN_CV, "React Developer")
    assert react_res["matched_jobs_count"] > 0
    assert "React" in react_res["benchmark_skills"]
    assert "JavaScript" in react_res["benchmark_skills"]

    uiux_res = engine.analyze_custom_role(SAMPLE_INTERN_CV, "UI/UX Designer")
    assert "UI/UX" in uiux_res["benchmark_skills"]

    # Word-boundary precision: ML Engineer must not match XML Engineer, and unknown roles return 0 matches
    ml_res = engine.analyze_custom_role(SAMPLE_INTERN_CV, "ML Engineer")
    assert all("xml" not in t.lower() for t in ml_res["recommendations_df"]["Title"].tolist())
    empty_res = engine.analyze_custom_role(SAMPLE_INTERN_CV, "Astronaut")
    assert empty_res["matched_jobs_count"] == 0
    assert empty_res["benchmark_skills"] == []

    # Prompt Engineer role benchmark must deduplicate 'basics'/NLP aliases and prioritize Prompt/LLM skills
    pe_res = engine.analyze_custom_role(SAMPLE_INTERN_CV, "Prompt Engineer")
    pe_bench = pe_res["benchmark_skills"]
    assert pe_res["matched_jobs_count"] == 20
    assert "Prompt Engineering" in pe_bench
    assert "LLM" in pe_bench
    assert "Hugging Face" in pe_bench
    assert "OpenAI API" in pe_bench
    assert "Natural Language Processing" not in pe_bench
    assert not any("basics" in s.lower() for s in pe_bench)
    assert pe_bench[:3] == ["Prompt Engineering", "Python", "NLP"]
    pe_missing = pe_res["skill_gap"]["missing_skills"]
    pe_sim = engine.simulate_target_skill_boost(SAMPLE_INTERN_CV, pe_missing, pe_bench, pe_res["recommendations_df"])
    assert pe_sim["deltas"]["readiness_pct_after"] == 100.0


def test_streamlit_learning_roadmap_custom_role_settings():  # Verify Learning Roadmap UI across custom role modes & checkboxes.
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    app_file = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"
    at = AppTest.from_file(app_file, default_timeout=40)
    at.run()
    assert not at.exception

    # Switch to HR sample resume on Resume Analyzer to test cross-domain custom role roadmaps
    at.button(key="home_get_started_btn").click().run()
    at.selectbox(key="ra_sample_select").set_value("HR & Talent Acquisition Specialist (4 yrs)").run()
    assert not at.exception

    # Open Learning Roadmap -> Search Custom Role -> Data Analyst
    at.button(key="nav_top_Learning Roadmap").click().run()
    at.selectbox(key="lr_role_mode").set_value("Search Custom Role").run()
    at.text_input(key="lr_custom_role_kw").input("Data Analyst").run()
    assert not at.exception

    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Target Role"] == "Data Analyst"
    cur_ready = float(metrics["Current Readiness"].rstrip("%"))
    proj_ready = float(metrics["Projected Readiness"].rstrip("%"))
    assert proj_ready > cur_ready

    # Check off first roadmap skill checkbox and verify live projected readiness stays strictly above current
    first_chk = [c for c in at.checkbox if (c.key or "").startswith("roadmap_chk_Search Custom Role_")][0]
    first_chk.check().run()
    assert not at.exception
    assert any("Completed skills selected (1):" in info.value for info in at.info)

    # Prompt Engineer custom role renders clean, tailored milestones without generic fallbacks or 'basics' noise
    at.text_input(key="lr_custom_role_kw").input("Prompt Engineer").run()
    assert not at.exception
    pe_metrics = {m.label: m.value for m in at.metric}
    assert pe_metrics["Target Role"] == "Prompt Engineer"
    pe_cards = "\n".join(md.value for md in at.markdown if 'class="roadmap-card"' in md.value)
    assert "Prompt Engineering" in pe_cards
    assert "LLM &amp; Prompt Engineering" in pe_cards or "LLM & Prompt Engineering" in pe_cards
    assert "Python basics" not in pe_cards
    assert "SpaCy basics" not in pe_cards
    assert "demonstrating Hugging Face in a real workflow" not in pe_cards
    assert "demonstrating LLM in a real workflow" not in pe_cards

    # Unknown custom role displays clean warning without crashing or falling back to HR roadmap
    at.text_input(key="lr_custom_role_kw").input("Astronaut").run()
    assert not at.exception
    assert any("No matching jobs found for 'Astronaut'" in w.value for w in at.warning)

    # By Job Family anchors simulation to the selected family (Graphic Designer = cluster 6)
    at.selectbox(key="lr_role_mode").set_value("By Job Family").run()
    at.selectbox(key="lr_cluster_select").set_value(6).run()
    assert not at.exception
    fam_metrics = {m.label: m.value for m in at.metric}
    assert float(fam_metrics["Projected Readiness"].rstrip("%")) > float(fam_metrics["Current Readiness"].rstrip("%"))

    # By Recommended Job renders cleanly (including 100%-covered role or roles with skill gaps)
    at.selectbox(key="lr_role_mode").set_value("By Recommended Job").run()
    assert not at.exception
    job_metrics = {m.label: m.value for m in at.metric}
    assert "Current Readiness" in job_metrics

    # Switch back to ML Intern resume and verify By Recommended Job anchored simulation with gaps
    at.button(key="nav_top_Resume Analyzer").click().run()
    at.selectbox(key="ra_sample_select").set_value("ML / Data Science Intern (Fresher)").run()
    at.button(key="nav_top_Learning Roadmap").click().run()
    at.selectbox(key="lr_role_mode").set_value("By Recommended Job").run()
    assert not at.exception
    # Pick the first recommended role that has missing skills (or verify Projected Readiness when present)
    job_opts = at.selectbox(key="lr_job_select").options
    found_gap_job = False
    for opt in job_opts:
        at.selectbox(key="lr_job_select").set_value(opt).run()
        assert not at.exception
        jm = {m.label: m.value for m in at.metric}
        if int(jm["Skills to Close"]) > 0:
            found_gap_job = True
            assert float(jm["Projected Readiness"].rstrip("%")) > float(jm["Current Readiness"].rstrip("%"))
            job_chk = [c for c in at.checkbox if (c.key or "").startswith("roadmap_chk_By Recommended Job_")][0]
            job_chk.check().run()
            assert not at.exception
            assert any("Completed skills selected (1):" in info.value for info in at.info)
            break
    assert found_gap_job


def test_candidate_details_extraction_and_ui_card():  # Verify Name, Mobile Number, Email extraction & separate UI display.
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    from src.parsing.resume_parser import extract_candidate_details, parse_resume_profile

    cv_labeled = (
        "RESUME\n"
        "Candidate Name: Karthik Rao\n"
        "Mobile: +91 9988776655\n"
        "Email: karthik.rao@example.com\n"
        "Date of Birth: 12/05/1999\n"
        "Permanent Address: 42 MG Road, Bengaluru\n"
        "Marital Status: Single\n"
        "SKILLS: Python, SQL, Pandas, Scikit-learn, Git\n"
        "EXPERIENCE\n"
        "Data Analyst Intern (2024 - Present) — Built dashboards reducing manual reporting by 30%.\n"
        "EDUCATION\n"
        "B.Tech in Computer Science (2020 - 2024)\n"
    )
    details = extract_candidate_details(cv_labeled)
    assert details["candidate_name"] == "Karthik Rao"
    assert details["mobile_number"] == "+91 9988776655"
    assert details["email"] == "karthik.rao@example.com"

    profile = parse_resume_profile(cv_labeled)
    assert profile["candidate_name"] == "Karthik Rao"
    assert profile["mobile_number"] == "+91 9988776655"
    assert profile["email"] == "karthik.rao@example.com"

    # Year ranges like 2023 - 2027 and section headers like OBJECTIVE must NOT be misread as phone/name
    no_contact_cv = (
        "OBJECTIVE\nFinal-year student seeking Data Science internship.\n"
        "SKILLS\nPython, SQL, Pandas, Scikit-learn\n"
        "EDUCATION\nB.Tech in Computer Science (2023 - 2027)\n"
    )
    empty_details = extract_candidate_details(no_contact_cv)
    assert empty_details["candidate_name"] == ""
    assert empty_details["mobile_number"] == ""
    assert empty_details["email"] == ""

    # FastAPI returns candidate identity fields inside profile
    with TestClient(app) as client:
        resp = client.post("/api/v1/analyze", json={"resume_text": cv_labeled, "top_n": 3})
        assert resp.status_code == 200
        api_profile = resp.json()["profile"]
        assert api_profile["candidate_name"] == "Karthik Rao"
        assert api_profile["mobile_number"] == "+91 9988776655"
        assert api_profile["email"] == "karthik.rao@example.com"

    # Streamlit opens directly to focused Home page (no login, no results card until Get Started -> Analyze)
    app_file = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"
    at = AppTest.from_file(app_file, default_timeout=40)
    at.run()
    assert not at.exception
    assert any(b.key == "home_get_started_btn" for b in at.button)
    assert len([md.value for md in at.markdown if 'class="candidate-details-card"' in md.value]) == 0

    # Click Get Started -> select Category 3 (Text) -> paste resume -> must WAIT until Analyze Resume is clicked
    at.button(key="home_get_started_btn").click().run()
    at.button(key="ra_cat_text").click().run()
    at.text_area(key="ra_pasted_area").input(cv_labeled).run()
    assert not at.exception
    assert len([md.value for md in at.markdown if 'class="candidate-details-card"' in md.value]) == 0
    assert any("Ready to analyze" in md.value for md in at.markdown)

    # Click Analyze Resume -> shows both Skill Categories + Candidate Details card (no DOB/Address/Marital Status)
    at.button(key="ra_replay_btn").click().run()
    assert not at.exception
    all_md = "\n".join(md.value for md in at.markdown)
    assert "Technical Skills &amp; Domain Skills" in all_md or "Technical Skills & Domain Skills" in all_md
    assert "Soft Skills" in all_md
    ra_cards = [md.value for md in at.markdown if 'class="candidate-details-card"' in md.value]
    assert len(ra_cards) == 1
    assert "Karthik Rao" in ra_cards[0]
    assert "+91 9988776655" in ra_cards[0]
    assert "karthik.rao@example.com" in ra_cards[0]
    assert "12/05/1999" not in ra_cards[0]
    assert "Permanent Address" not in ra_cards[0]
    assert "Marital Status" not in ra_cards[0]


def test_skill_normalization_and_prompt_skill_extraction():  # Verify alias deduplication, qualifier stripping, and prompt-skill extraction.
    from src.features.match_features import compute_skill_overlap, normalize_skill_list
    from src.parsing.resume_parser import extract_skills

    raw_tokens = [
        "Python", "Python basics", "Advanced Python",
        "NLP", "Natural Language Processing", "Intro to NLP",
        "SpaCy basics", "NLTK basics",
        "Hugging Face Transformers basics", "Hugging Face",
        "OpenAI GPT models intro", "GPT model exposure",
        "Prompt writing fundamentals", "Chain-of-thought prompting", "Iterative prompt optimization",
    ]
    normalized = normalize_skill_list(raw_tokens)
    assert normalized == [
        "Python",
        "NLP",
        "spaCy",
        "NLTK",
        "Hugging Face",
        "OpenAI API",
        "LLM",
        "Prompt Engineering",
        "Chain-of-Thought Prompting",
        "Prompt Optimization",
    ]

    # Overlap matching treats normalized aliases equivalently
    matched, missing, cov, _ = compute_skill_overlap(
        ["Natural Language Processing", "Python basics"],
        ["NLP", "Python", "Prompt Engineering"],
    )
    assert matched == ["NLP", "Python"]
    assert missing == ["Prompt Engineering"]
    assert cov == round(2 / 3, 15) or abs(cov - (2 / 3)) < 1e-6

    prompt_cv = (
        "SKILLS\n"
        "Prompt Engineering, LLM, Natural Language Processing, OpenAI API, "
        "Chain-of-Thought Prompting, Iterative Prompt Optimization, Hugging Face, Python\n"
    )
    tech, _ = extract_skills(prompt_cv)
    for expected in [
        "Prompt Engineering", "LLM", "NLP", "OpenAI API",
        "Chain-of-Thought Prompting", "Prompt Optimization", "Hugging Face", "Python",
    ]:
        assert expected in tech
    assert "Natural Language Processing" not in tech


def test_senior_qa_full_skill_extraction_and_false_positive_guards():
    """Verify high-recall exact skill extraction across domains with zero homograph/negation false positives."""
    from src.parsing.resume_parser import extract_skills

    # 1. AI/ML & GenAI resume
    ai_cv = (
        "Priya Sharma | priya@example.com | +91-9876543210\n"
        "SUMMARY\n"
        "ML & GenAI Engineer specializing in Python, PyTorch, TensorFlow, LangGraph, LlamaIndex, "
        "Pinecone, ChromaDB, FAISS, Weaviate, vLLM, LoRA, QLoRA, PEFT, TF-IDF, Logistic Regression, "
        "Random Forest, Gradient Boosting, CatBoost, LightGBM, XGBoost, Reinforcement Learning, "
        "Computer Vision, YOLO, OpenCV, Stable Diffusion, Ollama, Anthropic Claude, Gemini API, "
        "Vertex AI, Bedrock, SageMaker, Weights & Biases.\n"
        "TOOLS & PLATFORMS\n"
        "FastAPI, Docker, Kubernetes, Helm, MLflow, DVC, Ray, Airflow, Prefect, Kafka, Redis, "
        "PostgreSQL, pgvector, Supabase, MongoDB, AWS, GCP, Azure, Terraform, Prometheus, Grafana.\n"
        "EXPERIENCE\n"
        "Fine-tuned LLMs using LoRA and deployed RAG pipelines with vector databases.\n"
    )
    ai_tech, _ = extract_skills(ai_cv)
    ai_low = {s.lower() for s in ai_tech}
    for expected in [
        "Python", "PyTorch", "TensorFlow", "LangGraph", "LlamaIndex", "Pinecone", "ChromaDB",
        "FAISS", "Weaviate", "vLLM", "LoRA", "QLoRA", "PEFT", "TF-IDF", "Logistic Regression",
        "Random Forest", "Gradient Boosting", "CatBoost", "LightGBM", "XGBoost",
        "Reinforcement Learning", "Computer Vision", "YOLO", "OpenCV", "Stable Diffusion",
        "Ollama", "Anthropic Claude", "Gemini API", "Vertex AI", "Bedrock", "SageMaker",
        "Weights & Biases", "FastAPI", "Docker", "Kubernetes", "Helm", "MLflow", "DVC",
        "Ray", "Airflow", "Prefect", "Kafka", "Redis", "PostgreSQL", "pgvector", "Supabase",
        "MongoDB", "AWS", "GCP", "Azure", "Terraform", "Prometheus", "Grafana",
        "RAG", "LLM Fine-Tuning", "Vector Database",
    ]:
        assert expected.lower() in ai_low, f"Missing AI/ML skill: {expected}"
    assert "regression" not in ai_low  # Must not emit bare ML Regression from Logistic Regression

    # 2. QA & Embedded Automotive prose (outside any Skills header)
    qa_cv = (
        "Rahul Kumar | rahul@example.com\n"
        "SUMMARY\n"
        "QA & Embedded Testing Engineer experienced in Manual Testing, Functional Testing, "
        "Regression Testing, Integration Testing, System Testing, API Testing, Performance Testing, "
        "Automation Testing, Smoke Testing, Sanity Testing, UAT, Load Testing, JMeter, LoadRunner, "
        "Selenium WebDriver, Appium, TestRail, Zephyr, Bugzilla, Cucumber, BDD, Robot Framework, "
        "CANoe, CANalyzer, CAPL, CAN Protocol, LIN, FlexRay, UDS, AUTOSAR, ISO 26262, HIL Testing, "
        "SIL Testing, Jenkins, Docker, Postman, JIRA, SQL, Python, Pytest, RestAssured, Bitbucket.\n"
    )
    qa_tech, _ = extract_skills(qa_cv)
    qa_low = {s.lower() for s in qa_tech}
    for expected in [
        "QA", "Manual Testing", "Functional Testing", "Regression Testing", "Integration Testing",
        "System Testing", "API Testing", "Performance Testing", "Automation Testing",
        "Smoke Testing", "Sanity Testing", "UAT", "Load Testing", "JMeter", "LoadRunner",
        "Selenium", "Appium", "TestRail", "Zephyr", "Bugzilla", "Cucumber", "BDD",
        "Robot Framework", "CANoe", "CANalyzer", "CAPL Scripting", "CAN Protocol", "LIN", "FlexRay",
        "UDS", "AUTOSAR", "ISO 26262", "HIL Testing", "SIL Testing", "Jenkins", "Docker",
        "Postman", "JIRA", "SQL", "Python", "Pytest", "RestAssured", "Bitbucket",
    ]:
        assert expected.lower() in qa_low, f"Missing QA/Embedded skill: {expected}"
    assert "regression" not in qa_low  # Regression Testing must NOT emit ML Regression

    # 3. Full-stack AWS parenthetical & Data Analyst prose
    fs_cv = (
        "Built with TypeScript, React.js, Next.js, Tailwind CSS, Node.js, Prisma, GraphQL, "
        "Apache Airflow, Supabase, Firebase, Vitest, AWS (S3, Lambda, EC2, CloudFront).\n"
    )
    fs_tech, _ = extract_skills(fs_cv)
    fs_low = {s.lower() for s in fs_tech}
    for expected in [
        "TypeScript", "React", "Next.js", "Tailwind CSS", "Node.js", "Prisma", "GraphQL",
        "Airflow", "Supabase", "Firebase", "Vitest", "AWS", "S3", "AWS Lambda", "EC2", "CloudFront",
    ]:
        assert expected.lower() in fs_low, f"Missing Full-Stack skill: {expected}"
    assert "apache" not in fs_low  # 'Apache Airflow' must NOT emit Apache HTTP server

    # 4. Homograph, negation, and soft-vs-tech routing guards
    edge_cv = (
        "John Doe | john@example.com\n"
        "SUMMARY\n"
        "We work in R & D and want to go fast with a swift response. We excel in teamwork and plan "
        "to rest during spring break. We write less boilerplate and keep a lean schedule. "
        "Used JavaScript (not Java), C# and .NET Core (not C or C++). "
        "Visited https://github.com/john/python-docker.\n"
        "SKILLS: Regression Testing, Active Listening, Adaptability, MS Office, MS Word, MS PowerPoint\n"
    )
    edge_tech, edge_soft = extract_skills(edge_cv)
    edge_tech_low = {s.lower() for s in edge_tech}
    edge_soft_low = {s.lower() for s in edge_soft}
    for forbidden in ["regression", "r", "go", "swift", "spring", "less", "lean", "java", "c", "c++", "excel", "python", "docker", "active listening"]:
        assert forbidden not in edge_tech_low, f"False positive in tech skills: {forbidden}"
    for must_tech in ["Regression Testing", "JavaScript", "C#", ".NET Core", "Microsoft Office", "Microsoft Word", "PowerPoint"]:
        assert must_tech.lower() in edge_tech_low, f"Missing tech skill: {must_tech}"
    for must_soft in ["Active Listening", "Teamwork", "Adaptability"]:
        assert must_soft.lower() in edge_soft_low, f"Missing soft skill: {must_soft}"

    # 5. Embedded Tester role inference must NOT fall back to "Project Manager"
    engine = SmartHireRealtimeEngine.load()
    emb_cv = (
        "HAREENDRA | Pune | 8639518438 | hareendra1231@gmail.com\n"
        "SUMMARY\n"
        "Automotive Embedded System Testing Engineer with 4.2 years experience in Infotainment and ADAS validation "
        "using Vector CANoe, CANalyzer, CAPL scripting, CAN-FD, CAN-TP, UDS, AUTOSAR, ISO 26262, HIL Testing.\n"
        "TECHNICAL SKILLS\n"
        "Testing Tools: CANoe, CANalyzer\n"
        "Communication Protocols: CAN, CAN-TP, CAN-FD, LIN, Ethernet, UDS\n"
        "Standards: ISO 14229, ISO 15765, ISO 26262\n"
        "EXPERIENCE\n"
        "System Testing Engineer (4.2 years) - Smoke, Sanity, Functional, Exploratory, Regression, Retesting, Stress, and Thermal testing.\n"
        "EDUCATION\n"
        "B.Tech - Mechanical Engineering\n"
    )
    emb_res = engine.analyze_resume(emb_cv, top_n=10)
    assert emb_res["skill_gap"]["target_role_label"] == "Embedded & QA Systems Testing"
    assert "Project Manager" not in emb_res["cluster"]["cluster_label"]
    emb_tech = {s.lower() for s in emb_res["profile"]["technical_skills"]}
    assert "regression" not in emb_tech
    assert "regression testing" in emb_tech
    assert "functional testing" in emb_tech
    assert "smoke testing" in emb_tech
    assert not any(":" in s for s in emb_res["profile"]["technical_skills"])
    assert "communication" not in {s.lower() for s in emb_res["profile"]["soft_skills"]}


def test_docx_template_extraction_and_error_handling():
    """Verify DOCX extraction handles SDTs, header tables, 2-column/nested tables, text boxes, and invalid files."""
    import io
    import docx
    import pytest
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls
    from src.parsing.resume_parser import extract_skills, extract_text_from_bytes, validate_resume_document

    # 1. Word Resume template with SDT content control + header table + nested table + 2-column layout table
    doc = docx.Document()
    ht = doc.sections[0].header.add_table(rows=1, cols=2, width=docx.shared.Inches(6))
    ht.cell(0, 0).text = "PRIYA NAIR"
    ht.cell(0, 1).text = "priya.nair@example.com | +91 9876543210"

    sdt_xml = (
        f'<w:sdt {nsdecls("w")}><w:sdtContent>'
        "<w:p><w:r><w:t>TECHNICAL SKILLS</w:t></w:r></w:p>"
        "<w:p><w:r><w:t>Python, JS, TS, React, Tailwind, Docker, AWS</w:t></w:r></w:p>"
        "</w:sdtContent></w:sdt>"
    )
    doc.element.body.append(parse_xml(sdt_xml))

    outer = doc.add_table(rows=1, cols=2)
    outer.cell(0, 0).text = "SUMMARY\nFull-stack engineer with 3 years experience."
    inner = outer.cell(0, 1).add_table(rows=1, cols=1)
    inner.cell(0, 0).text = "EXPERIENCE\nSoftware Engineer at Acme\nJan 2022 - Present\nBuilt APIs with Kubernetes."
    doc.add_paragraph("EDUCATION\nB.Tech in Computer Science (2018 - 2022)")

    ac_xml = (
        f'<w:p {nsdecls("w")} xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" '
        'xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape" '
        'xmlns:v="urn:schemas-microsoft-com:vml"><w:r><mc:AlternateContent>'
        '<mc:Choice Requires="wps"><w:txbxContent><w:p><w:r><w:t>FastAPI, PyTorch</w:t></w:r></w:p></w:txbxContent></mc:Choice>'
        '<mc:Fallback><w:txbxContent><w:p><w:r><w:t>FastAPI, PyTorch</w:t></w:r></w:p></w:txbxContent></mc:Fallback>'
        "</mc:AlternateContent></w:r></w:p>"
    )
    doc.element.body.append(parse_xml(ac_xml))

    buf = io.BytesIO()
    doc.save(buf)
    raw_docx = buf.getvalue()

    text = extract_text_from_bytes("priya_resume.docx", raw_docx)
    assert "PRIYA NAIR" in text
    assert "priya.nair@example.com" in text
    assert "TECHNICAL SKILLS" in text
    assert "Kubernetes" in text
    assert text.count("FastAPI, PyTorch") == 1  # No mc:Choice/mc:Fallback duplication

    tech, _ = extract_skills(text)
    for expected in ["Python", "JavaScript", "TypeScript", "React", "Tailwind CSS", "Docker", "AWS", "Kubernetes", "FastAPI", "PyTorch"]:
        assert expected in tech, f"Missing expected DOCX skill: {expected}"
    assert "Built APIs with Kubernetes." not in tech
    assert validate_resume_document(text, "priya_resume.docx")["is_resume"] is True

    # 2. Invalid/corrupted DOCX and legacy binary .doc raise ValueError and return HTTP 400
    with pytest.raises(ValueError, match="corrupted|not a valid"):
        extract_text_from_bytes("broken.docx", b"not a zip file")
    with pytest.raises(ValueError, match="Legacy binary \\.doc"):
        extract_text_from_bytes("old_resume.doc", b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1payload")

    with TestClient(app) as client:
        ok_resp = client.post(
            "/api/v1/upload",
            files={"file": ("priya_resume.docx", raw_docx, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
            data={"top_n": "3"},
        )
        assert ok_resp.status_code == 200
        ok_skills = ok_resp.json()["profile"]["technical_skills"]
        assert "JavaScript" in ok_skills and "TypeScript" in ok_skills and "Kubernetes" in ok_skills

        bad_resp = client.post(
            "/api/v1/upload",
            files={"file": ("broken.docx", b"not a zip file", "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
        )
        assert bad_resp.status_code == 400
        assert "not a valid" in bad_resp.json()["detail"].lower()

        doc_resp = client.post(
            "/api/v1/upload",
            files={"file": ("old.doc", b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1payload", "application/msword")},
        )
        assert doc_resp.status_code == 400
        assert ".docx" in doc_resp.json()["detail"].lower()


def test_skills_section_boundaries_and_noise_filtering():
    """Verify Skills section stops at common headings, strips bulleted labels, and skips spoken languages/prose."""
    from src.parsing.resume_parser import extract_skills

    noisy_resume = (
        "RAHUL VERMA | rahul@gmail.com | +91 9876543210\n"
        "OBJECTIVE\n"
        "CS student eager to spark innovation and spark growth.\n"
        "TECHNICAL SKILLS\n"
        "• Programming Languages: Python, C and C++, Java, R\n"
        "• Web Technologies: HTML5, CSS3, JS, TS, React.js, Node.js, Tailwind\n"
        "• AI / ML: Machine Learning, Deep Learning, NLP, PyTorch, Scikit-learn\n"
        "• Core Concepts: OOP, DSA, Microservices\n"
        "• Proficient in Agile/Scrum methodologies, debugging, and code reviews\n"
        "• Soft Skills: Communication, Teamwork, Time Management, Leadership\n"
        "Languages Known: English, Hindi, Telugu\n"
        "RELEVANT COURSEWORK\n"
        "DBMS, Operating Systems\n"
        "EXTRACURRICULAR\n"
        "Coding Club Coordinator, Hackathon Winner\n"
    )
    tech, soft = extract_skills(noisy_resume)
    tech_low = {s.lower() for s in tech}
    for expected in [
        "Python", "C", "C++", "Java", "R", "HTML", "CSS", "JavaScript", "TypeScript",
        "React", "Node.js", "Tailwind CSS", "Machine Learning", "Deep Learning", "NLP",
        "PyTorch", "Scikit-learn", "OOP", "DSA", "Microservices",
    ]:
        assert expected.lower() in tech_low, f"Missing skill: {expected}"
    for forbidden in [
        "spark", "c and c++", "web technologies: html5", "soft skills: communication",
        "english", "hindi", "telugu", "relevant coursework", "extracurricular",
        "coding club coordinator", "hackathon winner", "debugging", "code reviews",
    ]:
        assert forbidden not in tech_low, f"Unexpected junk skill: {forbidden}"
    for expected_soft in ["Communication", "Teamwork", "Time Management", "Leadership"]:
        assert expected_soft in soft







