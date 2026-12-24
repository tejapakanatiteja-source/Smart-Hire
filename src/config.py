"""Central configuration for paths, parameters, and domain taxonomies."""

from pathlib import Path  # Import Path for portable filesystem path construction.

# Base paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent  # Resolve project root two levels above src/config.py.
DATA_DIR = PROJECT_ROOT / "data"  # Root directory holding raw, interim, and processed datasets.
RAW_DATA_DIR = DATA_DIR / "raw"  # Directory for original input CSV files.
INTERIM_DATA_DIR = DATA_DIR / "interim"  # Directory for intermediate standardized datasets.
PROCESSED_DATA_DIR = DATA_DIR / "processed"  # Directory for final ML-ready processed datasets.

MODELS_DIR = PROJECT_ROOT / "models"  # Directory where serialized model artifacts are saved.
REPORTS_DIR = PROJECT_ROOT / "reports"  # Directory for evaluation summaries and PDF reports.
FIGURES_DIR = REPORTS_DIR / "figures"  # Directory for generated chart PNG images.

# Input dataset paths (fallback to workspace root pre-cleaned CSVs if raw/interim absent)
RAW_RESUMES_CANDIDATES = [  # Ordered search paths for the labeled resume CSV dataset.
    RAW_DATA_DIR / "Resume.csv",  # Primary raw Kaggle Resume.csv path.
    RAW_DATA_DIR / "clean_resumes.csv",  # Pre-cleaned resumes fallback in data/raw.
    PROJECT_ROOT / "clean_resumes.csv",  # Pre-cleaned resumes fallback at project root.
]
RAW_NAUKRI_CANDIDATES = [  # Ordered search paths for the Naukri job listings CSV dataset.
    RAW_DATA_DIR / "naukri_com-job_sample.csv",  # Primary raw Naukri sample CSV path.
    RAW_DATA_DIR / "clean_naukri_jobs.csv",  # Pre-cleaned Naukri fallback in data/raw.
    PROJECT_ROOT / "clean_naukri_jobs.csv",  # Pre-cleaned Naukri fallback at project root.
]
RAW_JD_CANDIDATES = [  # Ordered search paths for the structured job descriptions CSV dataset.
    RAW_DATA_DIR / "clean_job_descriptions.csv",  # Pre-cleaned JD dataset in data/raw.
    PROJECT_ROOT / "clean_job_descriptions.csv",  # Pre-cleaned JD dataset at project root.
    RAW_DATA_DIR / "job_descriptions.csv",  # Fallback raw job descriptions CSV path if pre-cleaned is absent.
]
KAGGLE_JD_CURATED_PATH = RAW_DATA_DIR / "kaggle_job_descriptions.csv"  # Deduplicated Kaggle job descriptions output path.
RAW_KAGGLE_JD_CANDIDATES = [  # Ordered search paths for the multi-column Kaggle Job Descriptions dataset.
    KAGGLE_JD_CURATED_PATH,  # Curated/deduplicated Kaggle JD CSV in data/raw.
    RAW_DATA_DIR / "job_descriptions.csv",  # Full raw Kaggle job_descriptions.csv if placed directly in data/raw.
]
MASTER_JOBS_CANDIDATES = [  # Ordered search paths for the pre-merged jobs corpus CSV.
    PROCESSED_DATA_DIR / "jobs_corpus.csv",  # Processed jobs corpus in data/processed.
    INTERIM_DATA_DIR / "combined_jobs_master.csv",  # Merged interim master jobs CSV.
    PROJECT_ROOT / "combined_jobs_master.csv",  # Merged master jobs fallback at project root.
]

# Processed artifacts
PROCESSED_RESUMES_PATH = PROCESSED_DATA_DIR / "resumes_processed.csv"  # Output path for cleaned/enriched resumes CSV.
PROCESSED_JOBS_PATH = PROCESSED_DATA_DIR / "jobs_corpus.csv"  # Output path for processed/clustered jobs corpus CSV.
PROCESSED_JOBS_GZ_PATH = PROCESSED_DATA_DIR / "jobs_corpus.csv.gz"  # Compressed corpus for GitHub/Streamlit Cloud deploy.
FIT_PAIRS_PATH = PROCESSED_DATA_DIR / "fit_training_pairs.csv"  # Output path for labeled (resume, job) training pairs CSV.
METRICS_SUMMARY_PATH = REPORTS_DIR / "metrics_summary.json"  # Output path for aggregated pipeline metrics JSON.
FINAL_REPORT_PATH = REPORTS_DIR / "final_report.pdf"  # Output path for compiled final PDF project report.


def resolve_jobs_corpus_path() -> Path:
    """Return the jobs corpus path, falling back to the gzipped deploy copy when raw CSV is absent."""
    if PROCESSED_JOBS_PATH.exists():
        return PROCESSED_JOBS_PATH
    if PROCESSED_JOBS_GZ_PATH.exists():
        return PROCESSED_JOBS_GZ_PATH
    return PROCESSED_JOBS_PATH

# Saved ML models
CLASSIFIER_MODEL_PATH = MODELS_DIR / "classifier.pkl"  # Serialized best resume category classifier path.
TFIDF_VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.pkl"  # Serialized classifier TF-IDF vectorizer path.
FIT_PREDICTOR_MODEL_PATH = MODELS_DIR / "fit_predictor.pkl"  # Serialized best shortlisting fit predictor path.
RECOMMENDER_BUNDLE_PATH = MODELS_DIR / "recommender_bundle.pkl"  # Serialized TF-IDF job recommender bundle path.
CLUSTERING_BUNDLE_PATH = MODELS_DIR / "clustering_bundle.pkl"  # Serialized SVD/K-Means/NMF clustering bundle path.

# Reproducibility & model hyperparameters
RANDOM_STATE = 42  # Global random seed for reproducible splits and model training.
TEST_SIZE = 0.20  # Holdout test fraction (20%) for train/test splits.

CLASSIFIER_TFIDF_PARAMS = {  # TF-IDF hyperparameters for the resume domain classifier.
    "max_features": 25000,  # Cap vocabulary size to top 25,000 terms/n-grams.
    "min_df": 2,  # Ignore terms appearing in fewer than 2 resumes.
    "max_df": 0.90,  # Ignore terms appearing in more than 90% of resumes.
    "ngram_range": (1, 2),  # Extract both unigrams and bigrams.
    "stop_words": "english",  # Remove standard English stop words.
    "sublinear_tf": True,  # Apply logarithmic scaling (1 + log(tf)) to term frequencies.
}

JOB_TFIDF_PARAMS = {  # TF-IDF hyperparameters for job corpus indexing and similarity.
    "max_features": 30000,  # Cap job corpus vocabulary at 30,000 features.
    "min_df": 2,  # Ignore rare terms occurring in only 1 job posting.
    "max_df": 0.85,  # Ignore overly common boilerplate terms (>85% of jobs).
    "ngram_range": (1, 2),  # Extract both unigrams and bigrams.
    "stop_words": "english",  # Remove standard English stop words.
    "sublinear_tf": True,  # Apply sublinear TF scaling to dampen repeated words.
}

CLUSTER_K_RANGE = [6, 8, 10, 12, 14, 16]  # Candidate cluster counts evaluated with elbow/silhouette metrics.
DEFAULT_N_CLUSTERS = 12  # Fallback number of K-Means job-family clusters.
DEFAULT_N_TOPICS = 10  # Number of NMF latent skill topics to extract.
TOP_N_RECOMMENDATIONS = 10  # Default number of top job recommendations to return.

# Curated technical, domain, and tool skills vocabulary
TECHNICAL_SKILLS = [  # Canonical list of technical and domain skills matched by regex extraction.
    # Programming & Web
    "Python", "Java", "C", "C++", "C#", ".NET", ".NET Core", "ASP.NET", "Entity Framework",  # Core languages and .NET ecosystem skills.
    "JavaScript", "TypeScript", "HTML", "CSS", "Sass", "LESS", "React", "Next.js", "Angular", "Vue",  # Core frontend languages and frameworks.
    "Svelte", "Nuxt.js", "Remix", "Astro", "Redux", "Zustand", "Tailwind CSS", "Bootstrap",  # Modern frontend frameworks and state management.
    "Material UI", "Chakra UI", "Shadcn", "jQuery", "Webpack", "Vite", "Storybook",  # UI libraries and frontend build tools.
    "Node.js", "Express.js", "NestJS", "Fastify", "Prisma", "Drizzle", "tRPC", "Socket.io",  # JavaScript backend, ORM, and RPC frameworks.
    "PHP", "Laravel", "Ruby", "Ruby on Rails", "Go", "Rust", "Kotlin", "Swift", "Dart",  # Additional server-side and mobile languages.
    "Flutter", "React Native", "Android", "iOS", "R", "MATLAB", "Simulink", "Scala", "Perl",  # Mobile, statistical, and simulation languages.
    "Bash", "PowerShell", "Shell Scripting", "Pydantic", "SQLAlchemy", "Alembic",  # Scripting and Python backend ecosystem tools.
    # Data, ML & Analytics
    "Prompt Engineering", "LLM", "Generative AI", "OpenAI API", "RAG", "LangChain", "LangGraph",  # Prompt engineering, LLMs, and agent frameworks.
    "LlamaIndex", "Prompt Optimization", "Chain-of-Thought Prompting", "Hugging Face", "Transformers",  # RAG frameworks, prompt tuning, and Hugging Face.
    "LLM Fine-Tuning", "LoRA", "QLoRA", "PEFT", "vLLM", "Ollama", "Vector Database",  # Fine-tuning, quantization, serving, and vector DB concepts.
    "Pinecone", "ChromaDB", "FAISS", "Weaviate", "Qdrant", "pgvector", "Weights & Biases",  # Vector databases and ML experiment tracking.
    "Anthropic Claude", "Gemini API", "Vertex AI", "Bedrock", "SageMaker", "Stable Diffusion",  # Cloud GenAI platforms and diffusion models.
    "API Integration", "Artificial Intelligence", "Machine Learning",  # API integration and core ML/AI.
    "Deep Learning", "Reinforcement Learning", "NLP", "Natural Language Processing",  # Deep learning, RL, and NLP disciplines.
    "TF-IDF", "Data Science", "Data Analysis", "Data Analytics", "Data Modeling", "Data Governance",  # Data science, modeling, and governance skills.
    "Computer Vision", "OpenCV", "YOLO",  # Computer vision disciplines and object detection frameworks.
    "Pandas", "NumPy", "Polars", "Dask", "Scikit-learn", "SciPy", "TensorFlow", "PyTorch",  # Python data manipulation and ML/DL libraries.
    "Keras", "XGBoost", "LightGBM", "CatBoost", "Statsmodels", "NLTK", "spaCy", "Matplotlib", "Seaborn",  # Boosting, statistical, NLP, and plotting libraries.
    "Plotly", "Supervised Learning", "Unsupervised Learning", "Classification", "Regression",  # Visualization and core ML modeling paradigms.
    "Logistic Regression", "Linear Regression", "Decision Trees", "Random Forest", "Gradient Boosting",  # Core classical ML algorithms.
    "Clustering", "Feature Engineering", "Time Series", "A/B Testing", "Hypothesis Testing", "Statistics",  # ML techniques, experimentation, and stats.
    "Data Cleaning", "Data Preprocessing", "Data Visualization", "Dashboarding", "ETL", "Data Warehousing",  # Data preparation, visualization, and engineering.
    "dbt", "MLOps", "MLflow", "Kubeflow", "DVC", "Ray", "Prefect", "Airbyte", "Fivetran",  # Modern analytics engineering, MLOps, and pipelines.
    "Great Expectations", "Big Data", "Hadoop", "Spark", "PySpark", "Delta Lake", "Apache Iceberg",  # Data quality, big data, and lakehouse formats.
    "Hive", "Presto", "Trino", "Flink", "Kafka", "RabbitMQ", "Celery", "Airflow",  # Distributed query, streaming, queueing, and orchestration tools.
    "SSIS", "SSRS", "SSAS", "Talend", "Informatica", "Alteryx", "KNIME",  # Enterprise ETL and BI engineering tools.
    # BI & Databases
    "SQL", "MySQL", "PostgreSQL", "Oracle", "SQL Server", "MariaDB", "PL/SQL", "T-SQL",  # Relational database languages and engines.
    "MongoDB", "Redis", "DynamoDB", "Cassandra", "Elasticsearch", "Neo4j", "Snowflake",  # NoSQL, search, graph, and cloud warehouse databases.
    "Databricks", "BigQuery", "Redshift", "NoSQL", "SQLite", "Firebase", "Supabase",  # Cloud analytics platforms and BaaS databases.
    "Power BI", "DAX", "Power Query", "Tableau", "Looker", "Looker Studio", "QlikView",  # BI reporting and semantic layer tools.
    "Excel", "Advanced Excel", "Pivot Tables", "VLOOKUP", "XLOOKUP", "Google Sheets", "VBA",  # Spreadsheet and formula automation skills.
    "SAS", "SPSS", "Google Analytics", "Mixpanel", "Amplitude",  # Statistical suites and product analytics tools.
    # Frameworks, DevOps, Architecture & Cloud
    "Flask", "Django", "FastAPI", "Spring", "Spring Boot", "Hibernate", "Maven", "Gradle",  # Python/Java web frameworks and build tools.
    "REST API", "GraphQL", "gRPC", "WebSockets", "OAuth", "JWT", "Streamlit",  # API protocols, auth standards, and Streamlit UI.
    "Git", "GitHub", "GitLab", "Bitbucket", "GitHub Actions", "CircleCI", "Docker", "Kubernetes",  # Version control, CI, and containers.
    "Helm", "ArgoCD", "GitOps", "OpenShift", "Jenkins", "CI/CD", "Terraform", "Ansible",  # Orchestration, GitOps, CI/CD, and IaC tools.
    "CloudFormation", "IaC", "Linux", "Nginx", "Apache", "AWS", "EC2", "S3", "EKS", "ECS", "RDS",  # OS, web servers, and AWS core services.
    "AWS Lambda", "CloudFront", "SQS", "SNS", "CloudWatch", "Serverless", "Vercel", "Netlify",  # Serverless AWS services and frontend hosting.
    "Azure", "Azure DevOps", "Azure Functions", "GCP", "Google Cloud", "Prometheus", "Grafana",  # Cloud providers and observability tooling.
    "Datadog", "Sentry", "OpenTelemetry", "VMware", "Hyper-V", "Windows Server",  # Monitoring, tracing, and virtualization platforms.
    "System Design", "Distributed Systems", "Event-Driven Architecture", "Microservices",  # Architecture and distributed systems skills.
    # QA, Testing & Automation
    "Unit Testing", "Manual Testing", "Functional Testing", "Regression Testing", "Integration Testing",  # Core software testing disciplines.
    "System Testing", "API Testing", "Performance Testing", "Automation Testing", "Smoke Testing",  # Specialized testing methodologies.
    "Sanity Testing", "UAT", "Load Testing", "Security Testing", "End-to-End Testing", "QA",  # Acceptance, load, and security QA disciplines.
    "Pytest", "JUnit", "TestNG", "Jest", "Vitest", "Cypress", "Playwright", "Selenium",  # Unit, integration, and browser test frameworks.
    "Appium", "JMeter", "LoadRunner", "TestRail", "Zephyr", "Bugzilla", "Cucumber", "BDD",  # Mobile, load, test management, and BDD tools.
    "Robot Framework", "RestAssured", "Karate", "Katalon", "Postman", "Swagger", "OpenAPI", "TDD",  # API/automation testing and docs tools.
    "JIRA", "ServiceNow", "Remedy", "ITIL", "Agile", "Scrum", "Kanban",  # Issue tracking, ITSM, and agile delivery frameworks.
    # Security, Networking & IT Support
    "Cybersecurity", "Information Security", "Network Security", "Penetration Testing", "Vulnerability Assessment",  # InfoSec and AppSec disciplines.
    "OWASP", "IAM", "SSO", "SIEM", "Splunk", "Wireshark", "Nmap", "Metasploit", "Burp Suite",  # Security tooling and protocols.
    "Networking", "Active Directory", "TCP/IP", "DNS", "DHCP", "VPN", "Firewall", "Cisco",  # Core networking and enterprise directory skills.
    "VLAN", "BGP", "OSPF", "Help Desk", "Technical Support", "Troubleshooting",  # Routing, switching, and IT support skills.
    # Embedded, Automotive, Hardware & Core Engineering
    "Embedded Systems", "CANoe", "CANalyzer", "CAPL", "CAPL Scripting", "CAN Protocol", "CAN-FD", "CAN-TP", "LIN", "FlexRay", "UDS",  # Automotive bus, diagnostics, and Vector tools.
    "AUTOSAR", "ASPICE", "J1939", "ISO 26262", "ISO 14229", "ISO 15765",  # Automotive standards and functional safety.
    "ADAS", "Infotainment", "Android Auto", "Apple CarPlay", "Bluetooth",  # Automotive cockpit and ADAS domains.
    "ECU Testing", "ECU Flashing", "USB Flashing", "UDS Flashing", "Vector VT System",  # ECU validation and HIL hardware.
    "HIL Testing", "SIL Testing", "DTC", "DID", "RID", "NRC", "ADB", "Fastboot",  # HIL/SIL, diagnostics, and flashing tools.
    "IBM Rational DOORS", "Tera Term", "DLT Viewer", "Dyna Panel", "Dyna 4",  # Automotive requirements/logging/HIL tools.
    "V-Model", "SDLC", "STLC", "Black-Box Testing", "Exploratory Testing", "Retesting",  # Testing lifecycle and methodologies.
    "Stress Testing", "Thermal Testing", "Fault Injection Testing", "Fault Management",  # Robustness and fault testing.
    "Test Case Design", "Requirements Analysis", "Requirements Traceability", "Defect Tracking",  # QA process skills.
    "Root Cause Analysis", "Use Case Analysis", "Boundary Value Analysis", "Equivalence Partitioning",  # Test design techniques.
    "RTOS", "STM32", "SPI", "I2C", "UART",  # Automotive safety, simulation, and firmware protocols.
    "Verilog", "VHDL", "FPGA", "PCB Design", "VLSI", "LabVIEW", "PLC", "SCADA",  # Electronics, FPGA, and industrial automation tools.
    "AutoCAD", "SolidWorks", "Revit", "CATIA", "ANSYS", "CNC",  # Mechanical, civil, and manufacturing CAD/CAE tools.
    # Office & Productivity
    "Microsoft Office", "Microsoft Word", "PowerPoint", "Google Workspace", "Confluence", "Notion",  # Core office and documentation tools.
    # Business, Finance, HR, Sales, Marketing, Design & Operations
    "Financial Modeling", "Financial Planning", "FP&A", "Budgeting", "Forecasting", "Accounting",  # Financial planning and accounting skills.
    "Accounts Payable", "Accounts Receivable", "Bookkeeping", "QuickBooks", "Xero", "GAAP", "IFRS",  # Accounting operations and standards.
    "Tally", "GST", "Taxation", "Auditing", "Financial Analysis", "Risk Management", "Risk Assessment",  # Tax, audit, and risk management skills.
    "Banking", "Investment Banking", "Regulatory Compliance", "Legal Research", "Contract Negotiation",  # Banking, compliance, and legal skills.
    "Litigation", "Recruitment", "Talent Acquisition", "Payroll", "HRIS", "Employee Relations",  # Legal practice and core HR skills.
    "Performance Management", "Onboarding", "Training and Development",  # People operations and L&D skills.
    "Sales", "B2B Sales", "B2C Sales", "Business Development", "Lead Generation", "Account Management",  # Sales and account growth skills.
    "Cold Calling", "CRM", "Salesforce", "HubSpot", "Zendesk",  # CRM and customer engagement platforms.
    "Digital Marketing", "SEO", "SEM", "PPC", "Google Ads", "Meta Ads", "Email Marketing",  # Performance and digital marketing skills.
    "Content Writing", "Copywriting", "Content Creation", "Content Strategy", "Content Marketing",  # Content disciplines.
    "Social Media Marketing", "Market Research", "Brand Management", "Public Relations",  # Marketing, research, and PR skills.
    "Supply Chain", "Inventory Management", "Logistics", "Procurement", "Vendor Management",  # Supply chain and sourcing skills.
    "Operations Management", "Project Management", "PMP", "SAP", "ERP", "Customer Service",  # Management, ERP, and support skills.
    "Medical Coding", "Clinical Research", "Quality Assurance", "Quality Control", "Six Sigma", "Lean",  # Healthcare and quality skills.
    "Kaizen", "UI/UX", "Wireframing", "Prototyping", "User Research", "Responsive Design",  # Process improvement and UX design skills.
    "Figma", "Adobe XD", "Sketch", "Photoshop", "Illustrator", "InDesign", "After Effects",  # Creative and UI design software.
    "Premiere Pro", "Canva", "Typography", "Color Theory", "Graphic Design", "Web Design",  # Visual, motion, and web design skills.
]

SOFT_SKILLS = [  # Curated list of workplace soft skills extracted from resumes.
    "Communication",  # Verbal and written communication skill.
    "Written Communication",  # Clear written reporting and documentation.
    "Verbal Communication",  # Effective spoken communication.
    "Active Listening",  # Attentive comprehension in conversations.
    "Teamwork",  # Ability to work effectively in a team.
    "Leadership",  # Team leadership and initiative skill.
    "Team Management",  # Coordinating and guiding a team.
    "Problem Solving",  # Structured issue resolution skill.
    "Analytical Thinking",  # Logical analysis and reasoning skill.
    "Collaboration",  # Cross-functional cooperation skill.
    "Cross-Functional Collaboration",  # Working across engineering, product, and business teams.
    "Adaptability",  # Flexibility in changing environments.
    "Time Management",  # Prioritization and deadline management skill.
    "Critical Thinking",  # Objective evaluation and judgment skill.
    "Creativity",  # Original idea generation skill.
    "Decision Making",  # Sound judgment under uncertainty.
    "Interpersonal Skills",  # Relationship-building and empathy skill.
    "Relationship Building",  # Sustaining strong stakeholder/client relationships.
    "Emotional Intelligence",  # Self-awareness and empathy in teamwork.
    "Empathy",  # Understanding others' perspectives.
    "Presentation Skills",  # Delivering clear talks and demos.
    "Public Speaking",  # Presenting confidently to audiences.
    "Negotiation",  # Reaching mutually beneficial agreements.
    "Stakeholder Management",  # Aligning internal and external stakeholders.
    "Conflict Resolution",  # Resolving disagreements constructively.
    "Attention to Detail",  # Accuracy and thoroughness in execution.
    "Mentoring",  # Coaching and developing junior teammates.
    "Coaching",  # Guiding individual growth and skill building.
    "Strategic Planning",  # Long-term prioritization and planning.
    "Organizational Skills",  # Structuring tasks and workflows cleanly.
    "Multitasking",  # Handling competing priorities effectively.
    "Self-Motivation",  # Driving results proactively without oversight.
    "Work Ethic",  # Dependability and dedication to delivery.
    "Customer Focus",  # Prioritizing end-user and client outcomes.
    "Storytelling",  # Explaining complex insights clearly.
]

# Mapping from Resume Category -> representative job search/alignment keywords
CATEGORY_JOB_KEYWORDS = {  # Dictionary mapping each of the 24 resume categories to job-matching keywords.
    "INFORMATION-TECHNOLOGY": [  # Keywords indicating IT and software roles.
        "software", "developer", "engineer", "python", "java", "sql", "it ", "data",  # Core software and data job keywords.
        "cloud", "devops", "network", "database", "testing", "qa", "web", "android",  # Infrastructure, QA, web, and mobile keywords.
        "system administrator", "tech", "programmer", "analyst", "full stack",  # Admin, analyst, and full-stack role terms.
    ],
    "BUSINESS-DEVELOPMENT": [  # Keywords indicating business development roles.
        "business development", "bde", "bdm", "client acquisition", "partnerships",  # Core BD titles and partnership terms.
        "revenue", "account manager", "b2b", "sales", "lead generation",  # Growth, account, and lead-gen terms.
    ],
    "SALES": [  # Keywords indicating sales roles.
        "sales", "field sales", "inside sales", "retail", "key account", "territory",  # Core sales channels and roles.
        "target", "business development", "merchandising",  # Quota, BD, and retail merchandising terms.
    ],
    "HR": [  # Keywords indicating human resources roles.
        "hr", "human resource", "recruiter", "recruitment", "talent acquisition",  # Core HR and recruiting terms.
        "payroll", "staffing", "employee relations", "hrbp",  # Payroll, staffing, and HRBP terms.
    ],
    "ACCOUNTANT": [  # Keywords indicating accounting roles.
        "accountant", "accounting", "accounts", "tally", "gst", "tax", "audit",  # Core accounting, tax, and audit terms.
        "bookkeeping", "chartered accountant", "payable", "receivable",  # Bookkeeping, CA, AP/AR terms.
    ],
    "FINANCE": [  # Keywords indicating finance roles.
        "finance", "financial", "equity", "investment", "treasury", "credit",  # Core finance and markets terms.
        "portfolio", "valuation", "fp&a", "cfa",  # Portfolio, FP&A, and CFA terms.
    ],
    "BANKING": [  # Keywords indicating banking and insurance roles.
        "bank", "banking", "loan", "mortgage", "wealth", "branch", "retail banking",  # Core retail and lending terms.
        "insurance", "broking", "credit",  # Insurance, broking, and credit terms.
    ],
    "ENGINEERING": [  # Keywords indicating core non-IT engineering roles.
        "mechanical", "electrical", "electronics", "civil", "production", "manufacturing",  # Core engineering disciplines.
        "autocad", "maintenance", "plant", "instrumentation", "embedded", "quality",  # Plant, CAD, embedded, and quality terms.
    ],
    "DESIGNER": [  # Keywords indicating design roles.
        "designer", "graphic", "ui", "ux", "photoshop", "illustrator", "figma",  # Digital and graphic design terms.
        "creative", "web design", "interior", "fashion", "cad",  # Creative, interior, fashion, and CAD terms.
    ],
    "DIGITAL-MEDIA": [  # Keywords indicating digital marketing and media roles.
        "digital marketing", "seo", "sem", "social media", "content", "media",  # Search, social, and content marketing terms.
        "marketing", "copywriter", "campaign", "brand",  # Copywriting, campaign, and brand terms.
    ],
    "TEACHER": [  # Keywords indicating education and training roles.
        "teacher", "teaching", "faculty", "professor", "lecturer", "tutor",  # Core academic teaching terms.
        "trainer", "academic", "education", "counselor",  # Training, education, and counseling terms.
    ],
    "HEALTHCARE": [  # Keywords indicating healthcare and life-science roles.
        "healthcare", "medical", "hospital", "nurse", "doctor", "pharma",  # Clinical and pharma terms.
        "clinical", "biotech", "patient", "diagnostic", "medical coding",  # Biotech, diagnostics, and coding terms.
    ],
    "CONSTRUCTION": [  # Keywords indicating construction and civil infrastructure roles.
        "construction", "site engineer", "civil", "real estate", "architect",  # Site, real estate, and architecture terms.
        "structural", "quantity surveyor", "infrastructure", "project engineer",  # Structural, QS, and infrastructure terms.
    ],
    "AUTOMOBILE": [  # Keywords indicating automotive industry roles.
        "automobile", "automotive", "vehicle", "service advisor", "auto", "dealer",  # Automotive service and dealership terms.
    ],
    "BPO": [  # Keywords indicating BPO and customer support roles.
        "bpo", "ites", "call centre", "customer support", "customer service",  # Call-center and customer support terms.
        "voice process", "non voice", "telecaller", "data entry",  # Voice, telecalling, and back-office terms.
    ],
    "CONSULTANT": [  # Keywords indicating consulting and advisory roles.
        "consultant", "consulting", "advisory", "strategy", "management consulting",  # Strategy and advisory terms.
        "business analyst", "sap consultant",  # Business analyst and SAP consulting terms.
    ],
    "PUBLIC-RELATIONS": [  # Keywords indicating PR and communications roles.
        "public relations", "pr ", "corporate communication", "events", "media relations",  # PR, events, and comms terms.
        "advertising",  # Advertising-related PR keyword.
    ],
    "CHEF": [  # Keywords indicating culinary and hospitality roles.
        "chef", "cook", "culinary", "kitchen", "hotel", "hospitality", "f&b",  # Core culinary and hotel terms.
        "restaurant", "bakery", "catering",  # Restaurant, bakery, and catering terms.
    ],
    "AVIATION": [  # Keywords indicating aviation and airline roles.
        "aviation", "airline", "airport", "flight", "aircraft", "cabin crew",  # Airline and flight operations terms.
        "aerospace", "cargo",  # Aerospace and air-cargo terms.
    ],
    "ARTS": [  # Keywords indicating arts and multimedia roles.
        "arts", "artist", "animation", "video editor", "photography", "fine arts",  # Visual arts, animation, and photo terms.
        "multimedia", "illustrator",  # Multimedia and illustration terms.
    ],
    "APPAREL": [  # Keywords indicating apparel and textile roles.
        "apparel", "garment", "textile", "fashion", "merchandiser", "tailor",  # Fashion, garment, and textile terms.
    ],
    "AGRICULTURE": [  # Keywords indicating agriculture and allied domain roles.
        "agriculture", "agri", "farm", "crop", "agronomy", "dairy", "horticulture",  # Farming, agronomy, and dairy terms.
    ],
    "ADVOCATE": [  # Keywords indicating legal and compliance roles.
        "legal", "lawyer", "advocate", "compliance", "contract", "attorney", "law",  # Core legal practice and compliance terms.
    ],
    "FITNESS": [  # Keywords indicating fitness and wellness roles.
        "fitness", "gym", "trainer", "yoga", "nutrition", "wellness", "sports",  # Fitness, nutrition, and sports terms.
    ],
}


def ensure_project_dirs() -> None:  # Define helper to create required workspace directories safely.
    """Create standard data, model, and report directories if missing."""
    for directory in [  # Iterate over every standard output directory path.
        RAW_DATA_DIR,  # Ensure data/raw exists.
        INTERIM_DATA_DIR,  # Ensure data/interim exists.
        PROCESSED_DATA_DIR,  # Ensure data/processed exists.
        MODELS_DIR,  # Ensure models/ exists.
        REPORTS_DIR,  # Ensure reports/ exists.
        FIGURES_DIR,  # Ensure reports/figures exists.
    ]:
        directory.mkdir(parents=True, exist_ok=True)  # Create directory and missing parents without failing if present.
