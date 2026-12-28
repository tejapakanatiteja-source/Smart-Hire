"""Resume document parsing (PDF, DOCX, TXT) and structured attribute extraction."""

import datetime  # Import datetime to read today's date for ongoing employment spans.
import io  # Import io for wrapping raw file bytes in BytesIO streams.
import re  # Import re for regular expression matching and text scrubbing.
from pathlib import Path  # Import Path for filesystem path and filename stem operations.
from typing import Any, Dict, List, Mapping, Set, Tuple, Union  # Import typing annotations for function signatures and collections.
import xml.etree.ElementTree as ET  # Import ElementTree to parse DOCX XML for text boxes.
import zipfile  # Import zipfile to safely parse OOXML parts inside DOCX archives.

from src.config import SOFT_SKILLS, TECHNICAL_SKILLS  # Import canonical soft and technical skill lists.
from src.features.match_features import normalize_skill_list, parse_semicolon_skills  # Import skill normalizer and parser.

# Ambiguous short/homograph tokens require programming/skills context so normal English words
# ("go", "Option C", "R & D", "excel in", "swift response", "spring break", "Regression Testing")
# are not falsely extracted as technical skills.
_AMBIGUOUS_SHORT_TECH = {
    "c", "r", "go", "excel", "spring", "swift", "ray", "lin", "lean", "less", "regression", "spark",
}
_ALIAS_ONLY_TECH = {"natural language processing", "google cloud", "capl"}  # Aliased phrases mapped directly to canonical tokens.
_TECH_CANONICAL_MAP: Dict[str, str] = {s.lower(): s for s in TECHNICAL_SKILLS}  # Map lowercase technical skill names to canonical casing.
_SOFT_CANONICAL_MAP: Dict[str, str] = {s.lower(): s for s in SOFT_SKILLS}  # Map lowercase soft skill names to canonical casing.

_TECH_SORTED = sorted(  # Sort non-ambiguous technical skills longest-first so multi-word skills match before substrings.
    [s for s in TECHNICAL_SKILLS if s.lower() not in (_AMBIGUOUS_SHORT_TECH | _ALIAS_ONLY_TECH)],  # Filter out ambiguous short and alias-only tokens.
    key=len,  # Order skills by character length.
    reverse=True,  # Place longest skill names first.
)
_SOFT_SORTED = sorted(SOFT_SKILLS, key=len, reverse=True)  # Sort soft skills longest-first for greedy alternation matching.

_TECH_COMBINED_RE = re.compile(  # Compile single alternation regex for all non-ambiguous technical skills.
    r"(?<![a-z0-9])(" + "|".join(re.escape(s) for s in _TECH_SORTED) + r")(?![a-z0-9])",  # Enforce non-alphanumeric boundaries around escaped skills.
    re.IGNORECASE,  # Match skill names case-insensitively.
)
_SOFT_COMBINED_RE = re.compile(  # Compile single alternation regex for all canonical soft skills.
    r"(?<![a-z0-9])(" + "|".join(re.escape(s) for s in _SOFT_SORTED) + r")(?![a-z0-9])",  # Enforce non-alphanumeric boundaries around escaped skills.
    re.IGNORECASE,  # Match soft skill names case-insensitively.
)

# Aliases that map common resume phrasing, plurals, and abbreviations to canonical skills
_SKILL_ALIASES: Dict[str, re.Pattern] = {  # Dictionary mapping canonical skill names to alias regex patterns.
    "Problem Solving": re.compile(r"problem[\s\-]+solving", re.IGNORECASE),  # Match spaced or hyphenated 'problem solving'.
    "Cross-Functional Collaboration": re.compile(r"\bcross[\s\-]+functional\s+(?:collaboration|teams?)\b", re.IGNORECASE),
    "Team Management": re.compile(r"\bteam\s+management\b", re.IGNORECASE),
    "Communication": re.compile(
        r"\bcommunication\s+skills?\b|\b(?:strong|excellent|good|effective|verbal|written|interpersonal|client|stakeholder)\s+communication\b",
        re.IGNORECASE,
    ),
    "Leadership": re.compile(r"\b(?:team\s+)?leadership\b", re.IGNORECASE),
    "Collaboration": re.compile(r"\b(?:team\s+)?collaboration\b", re.IGNORECASE),
    "Active Listening": re.compile(r"\bactive\s+listening\b", re.IGNORECASE),
    "Scikit-learn": re.compile(r"scikit[\s\-]*learn|sklearn", re.IGNORECASE),  # Match scikit-learn variants and 'sklearn'.
    "NLP": re.compile(r"natural\s+language\s+processing|\bnlp\b", re.IGNORECASE),  # Unify 'Natural Language Processing' and 'NLP' to 'NLP'.
    "Prompt Engineering": re.compile(
        r"\bprompt\s+(?:engineering|writing(?:\s+fundamentals)?|design(?:\s+optimization)?|crafting(?:\s+basics)?)\b"
        r"|\b(?:design(?:ing)?|optimiz(?:e|ing)|writ(?:e|ing)|refin(?:e|ing))\s+(?:and\s+(?:test|optimize)\s+)?(?:basic\s+)?prompts?\b",
        re.IGNORECASE,
    ),
    "Prompt Optimization": re.compile(
        r"\b(?:iterative\s+)?prompt\s+(?:design\s+)?optimization\b|\bprompt\s+iterative\s+optimization\b"
        r"|\biterative\s+prompt\s+design\b|\bprompt\s+tuning\b",
        re.IGNORECASE,
    ),
    "Chain-of-Thought Prompting": re.compile(
        r"\bchain[\s\-]+of[\s\-]+thought(?:\s+prompt(?:ing|s)?)?\b|\bprompt\s+chain[\s\-]+of[\s\-]+thought\b",
        re.IGNORECASE,
    ),
    "OpenAI API": re.compile(
        r"\bopenai(?:\s+(?:api|gpt))?\b|\bapi\s+integration\s*\(\s*openai\b",
        re.IGNORECASE,
    ),
    "LLM Fine-Tuning": re.compile(
        r"\b(?:model|llm)\s+fine[\s\-]?tun(?:e|ed|ing)\b|\bllm\s+tuning\b|\bfine[\s\-]?tun(?:e|ed|ing)\s+(?:the\s+|custom\s+)?(?:llms?|models?|gpt|bert|transformers?)\b",
        re.IGNORECASE,
    ),
    "Weights & Biases": re.compile(r"\bweights\s*(?:&|and)\s*biases\b|\bwandb\b|\bw&b\b", re.IGNORECASE),
    "Vector Database": re.compile(r"\bvector\s+(?:data\s*)?bas(?:e|es)\b|\bvector\s+db\b", re.IGNORECASE),
    "API Integration": re.compile(r"\bapi\s+integrations?\b", re.IGNORECASE),
    "Hugging Face": re.compile(r"\bhugging\s*face(?:\s+transformers?)?\b", re.IGNORECASE),
    "Azure": re.compile(r"\b(?:microsoft\s+)?azure(?:\s+(?:cognitive\s+services|openai|ml|ai|app\s+service|functions))?\b", re.IGNORECASE),
    "Spark": re.compile(
        r"\bapache\s+spark\b|\bspark\s+(?:sql|streaming|mllib|ml|core|dataframes?|cluster|jobs?)\b"
        r"|(?:^|[,;/|•\n])\s*Spark\s*(?=[,;/|•)\n]|$)"
        r"|\bSpark\b(?!\s+(?:interest|curiosity|innovation|creativity|ideas?|growth|change|discussion|conversation|new|a|an|the|my|our|their|your)\b)",
        re.MULTILINE,
    ),
    "Node.js": re.compile(r"\bnode\.?js\b", re.IGNORECASE),  # Match 'Node.js' or 'Nodejs'.
    "Express.js": re.compile(r"\bexpress\.?js\b|\bnode\.?js\s*/\s*express\b", re.IGNORECASE),  # Match 'Express.js', 'Expressjs', or 'Node.js/Express'.
    "Next.js": re.compile(r"\bnext\.?js\b", re.IGNORECASE),  # Match 'Next.js' or 'Nextjs'.
    "Nuxt.js": re.compile(r"\bnuxt\.?js\b", re.IGNORECASE),
    "NestJS": re.compile(r"\bnest\.?js\b", re.IGNORECASE),  # Match 'NestJS' or 'Nest.js'.
    "React": re.compile(r"\breact(?:\.?js)?\b", re.IGNORECASE),  # Match 'React', 'ReactJS', or 'React.js'.
    "Vue": re.compile(r"\bvue(?:\.?js)?\b", re.IGNORECASE),  # Match 'Vue', 'VueJS', or 'Vue.js'.
    "Angular": re.compile(r"\bangular(?:\.?js)?\b", re.IGNORECASE),  # Match 'Angular', 'AngularJS', or 'Angular.js'.
    "Svelte": re.compile(r"\bsvelte(?:kit)?\b", re.IGNORECASE),
    "Material UI": re.compile(r"\bmaterial[\s\-]?ui\b|\bmui\b", re.IGNORECASE),
    "Redux": re.compile(r"\bredux(?:\s+toolkit)?\b", re.IGNORECASE),
    "Socket.io": re.compile(r"\bsocket\.?\s?io\b", re.IGNORECASE),
    "CI/CD": re.compile(r"\bci\s*/\s*cd\b|continuous\s+integration", re.IGNORECASE),  # Match 'CI/CD' or 'continuous integration'.
    "UI/UX": re.compile(r"\bui\s*/\s*ux\b|\buser\s+interface\s+design\b", re.IGNORECASE),  # Match 'UI/UX' or 'user interface design'.
    "Power BI": re.compile(r"\bpower\s*bi\b", re.IGNORECASE),  # Match 'Power BI' or 'PowerBI'.
    "Looker Studio": re.compile(r"\blooker\s+studio\b|\bgoogle\s+data\s+studio\b", re.IGNORECASE),
    "PostgreSQL": re.compile(r"\bpostgres(?:ql)?\b", re.IGNORECASE),  # Match 'Postgres' or 'PostgreSQL'.
    "REST API": re.compile(r"\brest(?:ful)?\s*apis?\b", re.IGNORECASE),  # Match 'REST API', 'RESTful APIs', etc.
    "Microservices": re.compile(r"\bmicro[\s\-]?services?\b", re.IGNORECASE),  # Match singular/plural 'microservice(s)' variants.
    "Unit Testing": re.compile(r"\bunit\s+test(?:s|ing)?\b", re.IGNORECASE),  # Match 'unit test', 'unit tests', or 'unit testing'.
    "Regression Testing": re.compile(r"\bregression\s+test(?:s|ing)?\b", re.IGNORECASE),
    "Manual Testing": re.compile(r"\bmanual\s+test(?:s|ing)?\b", re.IGNORECASE),
    "Functional Testing": re.compile(r"\bfunctional\s+test(?:s|ing)?\b", re.IGNORECASE),
    "Integration Testing": re.compile(r"\bintegration\s+test(?:s|ing)?\b", re.IGNORECASE),
    "System Testing": re.compile(r"\bsystem\s+test(?:s|ing)?\b", re.IGNORECASE),
    "API Testing": re.compile(r"\bapi\s+test(?:s|ing)?\b", re.IGNORECASE),
    "Performance Testing": re.compile(r"\bperformance\s+test(?:s|ing)?\b", re.IGNORECASE),
    "Automation Testing": re.compile(r"\bautomation\s+test(?:s|ing)?\b|\bautomated\s+test(?:s|ing)?\b", re.IGNORECASE),
    "Smoke Testing": re.compile(r"\bsmoke\s+test(?:s|ing)?\b", re.IGNORECASE),
    "Sanity Testing": re.compile(r"\bsanity\s+test(?:s|ing)?\b", re.IGNORECASE),
    "Load Testing": re.compile(r"\bload\s+test(?:s|ing)?\b", re.IGNORECASE),
    "HIL Testing": re.compile(r"\bhil(?:\s+test(?:s|ing)?)?\b", re.IGNORECASE),
    "SIL Testing": re.compile(r"\bsil(?:\s+test(?:s|ing)?)?\b", re.IGNORECASE),
    "Selenium": re.compile(r"\bselenium(?:\s+webdriver)?\b", re.IGNORECASE),
    "RestAssured": re.compile(r"\brest\s*assured\b", re.IGNORECASE),
    "CAN Protocol": re.compile(r"\bcan\s+(?:protocol|bus|fd)\b", re.IGNORECASE),
    "CAPL Scripting": re.compile(r"\bcapl(?:\s+scripting)?\b", re.IGNORECASE),
    "Android Auto": re.compile(r"\bandroid\s+auto\b", re.IGNORECASE),
    "Apple CarPlay": re.compile(r"\bapple\s+carplay\b|\bcarplay\b", re.IGNORECASE),
    "Requirements Analysis": re.compile(r"\brequirements?\s+analysis\b", re.IGNORECASE),
    "Equivalence Partitioning": re.compile(r"\bequivalence\s+partitioning\b", re.IGNORECASE),
    "Root Cause Analysis": re.compile(r"\broot\s+cause\s+analysis\b|\brca\b", re.IGNORECASE),
    "Shell Scripting": re.compile(r"\bshell\s+script(?:ing|s)?\b", re.IGNORECASE),  # Match 'shell script', 'scripts', or 'scripting'.
    "AWS": re.compile(r"\b(?:aws|amazon\s+web\s+services)\b", re.IGNORECASE),  # Match 'AWS' or 'Amazon Web Services'.
    "AWS Lambda": re.compile(r"\baws\s+lambda\b|\baws\s*\([^)]*\blambda\b[^)]*\)", re.IGNORECASE),
    "GCP": re.compile(r"\b(?:gcp|google\s+cloud(?:\s+platform)?)\b", re.IGNORECASE),  # Match 'GCP', 'Google Cloud', or 'Google Cloud Platform'.
    "Kubernetes": re.compile(r"\b(?:kubernetes|k8s)\b", re.IGNORECASE),  # Match 'Kubernetes' or 'k8s'.
    "Docker": re.compile(r"\bdocker(?:file|ize)?\b", re.IGNORECASE),  # Match 'Docker', 'Dockerfile', or 'Dockerize'.
    "GitHub Actions": re.compile(r"\bgithub\s+actions\b", re.IGNORECASE),  # Match 'GitHub Actions'.
    "LLM": re.compile(r"\bllms?\b|large\s+language\s+models?|\b(?:openai\s+)?gpt(?:\s+models?)?\b|\bchatgpt\b", re.IGNORECASE),  # Match 'LLM(s)', 'GPT', or 'ChatGPT'.
    "Generative AI": re.compile(r"\bgen(?:erative)?\s*ai\b", re.IGNORECASE),  # Match 'GenAI' or 'Generative AI'.
    "HTML": re.compile(r"\bhtml5?\b", re.IGNORECASE),  # Match 'HTML' or 'HTML5'.
    "CSS": re.compile(r"\bcss3?\b", re.IGNORECASE),  # Match 'CSS' or 'CSS3'.
    "Excel": re.compile(  # Match 'Excel' optionally preceded by MS/Microsoft/Advanced, excluding verb 'excel in/at'.
        r"\b(?:ms\s+|microsoft\s+|advanced\s+)?excel\b(?!\s+(?:in|at)\b)",  # Negative lookahead skips 'excel in' / 'excel at'.
        re.IGNORECASE,  # Match case-insensitively.
    ),
    "Microsoft Office": re.compile(r"\b(?:ms|microsoft)\s+office\b", re.IGNORECASE),
    "Microsoft Word": re.compile(r"\b(?:ms|microsoft)\s+word\b", re.IGNORECASE),
    "PowerPoint": re.compile(r"\b(?:ms|microsoft)\s+power\s*point\b|\bpowerpoint\b", re.IGNORECASE),
    "Supply Chain": re.compile(r"\bsupply\s+chain(?:\s+management)?\b", re.IGNORECASE),
    "Go": re.compile(r"\bgolang\b", re.IGNORECASE),  # Match unambiguous alias 'golang'.
    "Logistic Regression": re.compile(r"\blogistic\s+regression\b", re.IGNORECASE),
    "Linear Regression": re.compile(r"\blinear\s+regression\b", re.IGNORECASE),
}

_URL_EMAIL_RE = re.compile(  # Compile regex matching URLs, profile links, and email addresses for scrubbing.
    r"https?://\S+|www\.\S+"  # Match http(s) and www URLs.
    r"|\b(?:github|linkedin|gitlab|bitbucket|leetcode|kaggle)\.(?:com|io|org)/\S*"  # Match bare profile URLs without scheme.
    r"|\b[\w.+-]+@[\w-]+\.[\w.-]+\b",  # Match standard email addresses.
    re.IGNORECASE,  # Match URLs and emails case-insensitively.
)
# Scrub explicit short negations like "not Java", "not C or C++" so excluded skills aren't falsely extracted
_NEGATED_SKILL_RE = re.compile(
    r"\bnot\s+(?!only\b)(?:using\s+|with\s+|in\s+|for\s+|like\s+)?"
    r"[A-Za-z0-9+#.]+(?:\s+(?:or|and|nor|/)\s+[A-Za-z0-9+#.]+)?(?=$|[\s,.;:!?()\]])",
    re.IGNORECASE,
)
# Strip "Apache <Ecosystem Tool>" when checking for standalone Apache HTTP server
_APACHE_ECOSYSTEM_RE = re.compile(
    r"\bapache\s+(?=airflow|kafka|spark|flink|hadoop|hive|iceberg|druid|beam|superset|camel|maven|cassandra|jmeter|pulsar|solr|zookeeper|thrift|avro|parquet|arrow)\b",
    re.IGNORECASE,
)

# Guard C against matching inside standalone C++ / C# while still matching "C, C++", "C and C++", or line-end "C"
_CONTEXT_C_RE = re.compile(  # Compile context-guarded pattern for standalone 'C' language mentions.
    r"(?:^|[\s,;/|(:•])C(?=\s*(?:[,;/|)\n]|$|(?:and|&)\s+C(?:\+\+|#)|programming\b|language\b))",  # Require list delimiters, end-of-line, or 'programming'/'language' after 'C'.
    re.MULTILINE,
)
_CONTEXT_R_RE = re.compile(  # Compile context-guarded pattern for 'R' language and RStudio mentions.
    r"(?:(?:^|[,;/|:•])\s*R\s*(?=[,;/|)\n]|$)|\bR\s+(?:programming|language|studio)\b|\bRStudio\b)",  # Require delimiter-bounded R or R context words.
    re.MULTILINE,
)
_CONTEXT_GO_RE = re.compile(  # Compile context-guarded pattern for 'Go' language mentions.
    r"(?:(?:^|[,;/|•])\s*Go\s*(?=[,;/|.)]|$)|\bGo\s+(?:programming|language)\b)",  # Require list delimiters or 'programming'/'language'.
    re.MULTILINE,  # Allow ^ and $ to anchor at line boundaries.
)
_CONTEXT_SWIFT_RE = re.compile(  # Require iOS/programming/list context so 'swift response' isn't extracted.
    r"(?:\bSwift\s*(?:UI|language|programming|developer|engineer|iOS)\b|(?:^|[,;/|•])\s*Swift\s*(?=[,;/|)]|$))",
    re.MULTILINE,
)
_CONTEXT_SPRING_RE = re.compile(  # Require framework/list context so 'spring break/season' isn't extracted.
    r"(?:\bSpring\s+(?:Boot|Framework|MVC|Security|Data|Cloud|Batch|Integration|Web|Core)\b|(?:^|[,;/|•])\s*Spring\s*(?=[,;/|)]|$))",
    re.MULTILINE,
)
_CONTEXT_RAY_RE = re.compile(  # Require distributed ML context so names like 'Ray Sharma' / 'X-ray' aren't extracted.
    r"(?:\bRay\s+(?:framework|cluster|tune|serve|train|data|core|rl|library)\b|(?:^|[,;/|•])\s*Ray\s*(?=[,;/|)]|$))",
    re.MULTILINE,
)
_CONTEXT_LIN_RE = re.compile(  # Require uppercase automotive LIN bus or list context.
    r"(?:\bLIN\s+(?:bus|protocol|network|communication|driver|frame)\b|(?:^|[,;/|•])\s*LIN\s*(?=[,;/|)]|$))",
    re.MULTILINE,
)
_CONTEXT_LESS_RE = re.compile(  # Require uppercase CSS preprocessor LESS context so English 'less' isn't extracted.
    r"(?:\b(?:Sass|SCSS|CSS)\s*[,/&]\s*LESS\b|\bLESS\s+(?:CSS|preprocessor)\b|(?:^|[,;/|•])\s*LESS\s*(?=[,;/|)]|$))",
    re.MULTILINE,
)
_CONTEXT_LEAN_RE = re.compile(  # Require methodology context so English 'lean team' isn't extracted.
    r"(?:\bLean\s+(?:Six\s+Sigma|Manufacturing|Methodology|Management|Startup|Principles|Operations)\b|\bSix\s+Sigma\s*[,/&]\s*Lean\b)",
    re.IGNORECASE,
)
_TECH_COMM_NOISE_RE = re.compile(
    r"\bcommunication\s+(?:protocols?|bus|channels?|networks?|interfaces?|issues?|errors?|failures?|modules?|links?|drivers?|hardware|layer|stack|port|lines?|cables?|and\s+hardware)\b",
    re.IGNORECASE,
)
_TESTING_LIST_KEYWORD_MAP = {
    "smoke": "Smoke Testing",
    "sanity": "Sanity Testing",
    "functional": "Functional Testing",
    "exploratory": "Exploratory Testing",
    "regression": "Regression Testing",
    "retesting": "Retesting",
    "stress": "Stress Testing",
    "thermal": "Thermal Testing",
    "manual": "Manual Testing",
    "integration": "Integration Testing",
    "system": "System Testing",
    "performance": "Performance Testing",
    "automation": "Automation Testing",
    "automated": "Automation Testing",
    "load": "Load Testing",
    "security": "Security Testing",
}
_TESTING_LIST_RE = re.compile(
    r"\b((?:(?:smoke|sanity|functional|exploratory|regression|retesting|stress|thermal|manual|integration|system|performance|automation|automated|load|security|kpi|black[\s\-]?box)(?:\s*,\s*(?:and\s+)?|\s+and\s+|\s*/\s*|\s+)){2,})test(?:ing|s|ed|ing\s+methodologies)?\b",
    re.IGNORECASE,
)
_CONTEXT_REGRESSION_RE = re.compile(  # Match ML 'Regression' only when NOT 'Regression Testing', list-form testing, or '<Algo> Regression'.
    r"(?<!logistic\s)(?<!linear\s)(?<!ridge\s)(?<!lasso\s)(?<!polynomial\s)(?<!multivariate\s)(?<!poisson\s)(?<!cox\s)(?<!quantile\s)"
    r"\bregression\b(?!\s*(?:test(?:s|ing|ed)?|suite|bugs?|defects?|analysis\s+test|,\s*retesting|,\s*smoke|,\s*sanity))",
    re.IGNORECASE,
)

# Resume section & validation patterns
_EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")  # Compile pattern detecting email addresses.
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s\-.\u00a0]?)?(?:\(\d{2,5}\)[\s\-.\u00a0]?)?\d(?:[\d\s\-.\u00a0()]{5,16})\d(?!\d)")  # Compile pattern detecting phone numbers while avoiding short fragments.
_PROFILE_LINK_RE = re.compile(r"(?:linkedin\.com|github\.com|portfolio|leetcode|kaggle)", re.IGNORECASE)  # Compile pattern detecting portfolio/profile links.
_YEAR_RANGE_LOOKALIKE_RE = re.compile(r"^(?:19|20)\d{2}\s*[-–—/]\s*(?:19|20)\d{2}$")  # Reject 4-digit year spans mistaken for numbers.
_CANDIDATE_NAME_LABEL_RE = re.compile(r"^\s*(?:candidate\s+name|full\s+name|name)\s*[:\-]\s*(.+)$", re.IGNORECASE)
_NON_NAME_WORDS = {  # Title, role, degree, and header tokens that must not be parsed as a candidate name.
    "resume", "cv", "curriculum", "vitae", "profile", "bio", "biodata", "objective",
    "summary", "skills", "technical", "education", "experience", "projects", "contact",
    "details", "information", "personal", "seeking", "student", "developer", "engineer",
    "scientist", "analyst", "intern", "internship", "specialist", "manager", "architect",
    "consultant", "recruiter", "trainer", "associate", "executive", "director", "years",
    "yrs", "fresher", "graduate", "undergraduate", "btech", "mtech", "mba", "bca", "mca",
    "phd", "computer", "science", "engineering", "technology", "university", "college",
    "institute", "school", "academy", "street", "road", "india", "usa", "email", "phone",
    "mobile", "tel", "linkedin", "github", "portfolio", "final", "year",
}

_BULLET_PREFIX = r"[•▪▸►◆◇●○\-\*\u2022\u25aa\u25b8\u25ba]"  # Character class matching common bullet symbols.
_OPT_LEAD = rf"(?:{_BULLET_PREFIX}\s*|\d{{1,2}}[.)]\s*)?"  # Optional leading bullet symbol or numbered heading prefix.

_SECTION_PATTERNS: List[Tuple[str, re.Pattern]] = [  # List of (canonical section name, compiled heading regex) pairs.
    (
        "Summary / Objective",  # Section label for summary/objective headings.
        re.compile(  # Compile heading regex for Summary/Objective variants.
            rf"(?im)^\s*{_OPT_LEAD}(?:career\s+)?(?:objective|summary|professional\s+summary|executive\s+summary|profile|about\s+me)\b[:\-]?",  # Case-insensitive multiline heading match.
        ),
    ),
    (
        "Education",  # Section label for education headings.
        re.compile(  # Compile heading regex for Education variants.
            rf"(?im)^\s*{_OPT_LEAD}(?:education(?:al)?(?:\s+qualifications?)?|academic\s+(?:background|qualifications?|profile)|academics|qualifications?)\b[:\-]?",  # Case-insensitive multiline heading match.
        ),
    ),
    (
        "Skills",  # Section label for skills headings.
        re.compile(  # Compile heading regex for Skills/Competencies/Tech Stack variants.
            rf"(?im)^\s*{_OPT_LEAD}(?:technical\s+skills|core\s+competencies|areas\s+of\s+expertise|key\s+skills|core\s+skills|skills(?:\s*&\s*tools)?|technologies|tech\s+stack|technical\s+proficiencies|soft\s+skills)\b[:\-]?",  # Case-insensitive multiline heading match.
        ),
    ),
    (
        "Experience / Projects",  # Section label for experience and project headings.
        re.compile(  # Compile heading regex for Experience/Internships/Projects variants.
            rf"(?im)^\s*{_OPT_LEAD}(?:(?:work|professional|relevant|teaching|research|industry|internship)\s+experience|experience|work\s+history|career\s+history|employment(?:\s+history)?|internships?|academic\s+projects|key\s+projects|projects)\b[:\-]?",  # Case-insensitive multiline heading match.
        ),
    ),
]

_CV_HEADER_RE = re.compile(  # Compile regex detecting explicit Curriculum Vitae / CV title headers.
    rf"(?im)^\s*{_OPT_LEAD}(?:curriculum\s+vitae|c\.?\s*v\.?)\b",  # Match line-leading 'Curriculum Vitae' or 'CV'.
)
_CV_ACADEMIC_SECTIONS_RE = re.compile(  # Compile regex detecting academic CV section headings.
    rf"(?im)^\s*{_OPT_LEAD}(?:publications?|research\s+(?:interests?|experience)|teaching\s+experience|grants?|fellowships?|conferences?|patents?|presentations?)\b[:\-]?",  # Match academic headings.
)

_NON_RESUME_RULES: List[Tuple[str, re.Pattern]] = [  # List of (document label, indicator regex) rules for rejecting non-resumes.
    (
        "Job Description / Posting",  # Label for job posting documents.
        re.compile(  # Compile indicator regex for job descriptions.
            r"\b(job\s+title\s*:|job\s+description\s*:|key\s+responsibilities\s*:|required\s+qualifications\s*:|preferred\s+qualifications\s*:|apply\s+now|equal\s+opportunity\s+employer|we\s+are\s+(?:looking|hiring|seeking)\s+(?:for\s+)?(?:a|an)\b|what\s+you(?:'ll|\s+will)\s+do|who\s+you\s+are|about\s+the\s+(?:role|company))\b",  # Common job ad phrases.
            re.IGNORECASE,  # Match case-insensitively.
        ),
    ),
    (
        "Cover Letter",  # Label for cover letter documents.
        re.compile(  # Compile indicator regex for cover letters.
            r"\b(dear\s+(?:hiring\s+manager|sir|madam|recruiter|talent\s+team|selection\s+committee)|i\s+am\s+writing\s+to\s+apply|please\s+find\s+(?:my\s+)?attached\s+(?:resume|cv)|yours\s+(?:sincerely|faithfully)|thank\s+you\s+for\s+your\s+time\s+and\s+consideration)\b",  # Common cover letter salutations and closings.
            re.IGNORECASE,  # Match case-insensitively.
        ),
    ),
    (
        "Certificate / Award",  # Label for certificate or award documents.
        re.compile(  # Compile indicator regex for certificates.
            r"\b(certificate\s+of\s+(?:completion|achievement|participation|appreciation)|this\s+is\s+to\s+certify\s+that|has\s+successfully\s+completed\s+the\s+(?:course|program))\b",  # Typical certificate wording.
            re.IGNORECASE,  # Match case-insensitively.
        ),
    ),
    (
        "Offer / Appointment Letter",  # Label for employment offer letters.
        re.compile(  # Compile indicator regex for offer letters.
            r"\b(offer\s+of\s+employment|pleased\s+to\s+offer\s+you\s+the\s+position|date\s+of\s+joining|terms\s+of\s+employment)\b",  # Typical offer letter wording.
            re.IGNORECASE,  # Match case-insensitively.
        ),
    ),
    (
        "Invoice / Receipt",  # Label for billing invoices and receipts.
        re.compile(  # Compile indicator regex for invoices/receipts.
            r"\b(tax\s+invoice|invoice\s*(?:no|number|#)|bill\s+to|ship\s+to|subtotal|grand\s+total|amount\s+due|payment\s+due|gstin|receipt\s*(?:no|#))\b",  # Common billing field labels.
            re.IGNORECASE,  # Match case-insensitively.
        ),
    ),
    (
        "Bank / Financial Statement",  # Label for bank/financial statements.
        re.compile(  # Compile indicator regex for financial statements.
            r"\b(account\s+statement|opening\s+balance|closing\s+balance|ifsc\s+code|transaction\s+date|cheque\s+no)\b",  # Common banking statement fields.
            re.IGNORECASE,  # Match case-insensitively.
        ),
    ),
    (
        "Exam / Question Paper",  # Label for exam or question papers.
        re.compile(  # Compile indicator regex for exams.
            r"\b(question\s+paper|answer\s+any\s+\d+|max(?:imum)?\s+marks|time\s+allowed|hall\s+ticket|roll\s+no\.?|multiple\s+choice\s+questions)\b",  # Common exam header terms.
            re.IGNORECASE,  # Match case-insensitively.
        ),
    ),
    (
        "Legal Contract / Policy",  # Label for legal contracts or policy documents.
        re.compile(  # Compile indicator regex for legal text.
            r"\b(hereinafter\s+referred|witnesseth|terms\s+and\s+conditions|privacy\s+policy|governing\s+law|party\s+of\s+the\s+first\s+part)\b",  # Common legal phrasing.
            re.IGNORECASE,  # Match case-insensitively.
        ),
    ),
    (
        "Academic Paper / Book Excerpt",  # Label for academic papers or book excerpts.
        re.compile(  # Compile indicator regex for scholarly/book text.
            r"\b(bibliography|et\s+al\.|doi:\s*10\.|table\s+of\s+contents|chapter\s+\d+)\b",  # Common citation and chapter markers.
            re.IGNORECASE,  # Match case-insensitively.
        ),
    ),
    (
        "Recipe / Non-Career Text",  # Label for recipes or fiction snippets.
        re.compile(  # Compile indicator regex for unrelated prose.
            r"\b(preheat\s+oven|tablespoons?|teaspoons?|ingredients\s*:|once\s+upon\s+a\s+time)\b",  # Common recipe and story keywords.
            re.IGNORECASE,  # Match case-insensitively.
        ),
    ),
]

_EDUCATION_RULES: List[Tuple[int, str, re.Pattern]] = [  # Ordered list of (level, label, regex) rules from highest to lowest degree.
    (4, "Doctorate / PhD", re.compile(r"\b(ph\.?d|doctorate|d\.phil)\b", re.IGNORECASE)),  # Level 4 rule for doctoral degrees.
    (
        3,  # Ordinal level for postgraduate degrees.
        "Master's / Postgraduate",  # Label for postgraduate degrees.
        re.compile(  # Compile regex matching Master's degree keywords.
            r"\b(m\.?tech|m\.?e\.?|m\.?sc|m\.?s\.?|mba|mca|m\.com|master'?s|post[\s\-]?graduate|pgdm)\b",  # Common postgraduate degree abbreviations.
            re.IGNORECASE,  # Match case-insensitively.
        ),
    ),
    (
        2,  # Ordinal level for undergraduate degrees.
        "Bachelor's / Graduate",  # Label for undergraduate degrees.
        re.compile(  # Compile regex matching Bachelor's degree keywords.
            r"\b(b\.?tech|b\.?e\.?|b\.?sc|b\.?s\.?|bca|b\.com|bba|bachelor'?s|graduate|undergraduate)\b",  # Common undergraduate degree abbreviations.
            re.IGNORECASE,  # Match case-insensitively.
        ),
    ),
    (
        1,  # Ordinal level for diploma/secondary education.
        "Diploma / High School",  # Label for diploma or high school level.
        re.compile(r"\b(diploma|associate|12th|10th|high school|hsc|ssc)\b", re.IGNORECASE),  # Match diploma and school-level tokens.
    ),
]


def _score_extracted_pdf_text(text: str) -> float:  # Define readability heuristic comparing PDF text extractors.
    """Heuristic readability score so we pick the cleaner PDF text extractor."""
    if not text or not text.strip():  # Return penalty score if text is empty or whitespace.
        return -1.0  # Sentinel lowest score for unusable text.
    words = re.findall(r"\b\w+\b", text)  # Tokenize extracted text into alphanumeric words.
    if not words:  # Return penalty score if no word tokens were extracted.
        return -1.0  # Sentinel lowest score when text has no words.
    long_glued = sum(1 for w in words if len(w) >= 26)  # Count overly long tokens indicating merged/missing spaces.
    alpha_words = sum(1 for w in words if any(ch.isalpha() for ch in w))  # Count words containing at least one letter.
    section_hits = sum(1 for _, sec_re in _SECTION_PATTERNS if sec_re.search(text))  # Count recognized resume section headings.
    return float(alpha_words) + (section_hits * 40.0) - (long_glued * 15.0)  # Combine counts rewarding sections and penalizing glued tokens.


def _normalize_extracted_text(text: str) -> str:
    """Clean PDF ligatures and non-breaking spaces without losing line structure."""
    if not text:
        return ""
    replacements = {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\u00a0": " ",
        "\u200b": "",
    }
    out = text
    for bad, good in replacements.items():
        if bad in out:
            out = out.replace(bad, good)
    return out


_DOCX_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_DOCX_A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
_DOCX_MC_NS = "http://schemas.openxmlformats.org/markup-compatibility/2006"
_DOCX_OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"


def _local_tag(tag: str) -> str:
    """Strip XML namespace prefix from an ElementTree tag."""
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _collect_docx_xml_lines(element: ET.Element, out: List[str], seen: Set[str]) -> None:
    """Walk an OOXML element tree in document order, preserving paragraphs, SDTs, nested tables, and text boxes."""
    tag = _local_tag(element.tag)

    # Skip mc:Fallback when a sibling mc:Choice already exists to prevent duplicate text-box lines.
    if tag == "AlternateContent":
        choice = element.find(f"{{{_DOCX_MC_NS}}}Choice")
        target = choice if choice is not None else element.find(f"{{{_DOCX_MC_NS}}}Fallback")
        if target is not None:
            for child in target:
                _collect_docx_xml_lines(child, out, seen)
        return

    if tag == "p":
        # Collect text from this paragraph ONLY (skipping nested txbxContent so they aren't merged into the parent line).
        chunks: List[str] = []
        nested_txbx: List[ET.Element] = []

        def _walk_p(node: ET.Element) -> None:
            node_tag = _local_tag(node.tag)
            if node_tag == "AlternateContent":
                choice = node.find(f"{{{_DOCX_MC_NS}}}Choice")
                target = choice if choice is not None else node.find(f"{{{_DOCX_MC_NS}}}Fallback")
                if target is not None:
                    for ch in target:
                        _walk_p(ch)
                return
            if node_tag == "txbxContent":
                nested_txbx.append(node)
                return
            if node_tag == "t" and node.text:
                chunks.append(node.text)
                return
            if node_tag == "tab":
                chunks.append("\t")
                return
            if node_tag in {"br", "cr"}:
                chunks.append("\n")
                return
            for ch in node:
                _walk_p(ch)

        _walk_p(element)
        joined = "".join(chunks)
        for sub_line in joined.splitlines():
            cleaned = re.sub(r"[ \t]+", " ", sub_line).strip()
            if cleaned and cleaned not in seen:
                out.append(cleaned)
                seen.add(cleaned)
        for txbx in nested_txbx:
            _collect_docx_xml_lines(txbx, out, seen)
        return

    if tag == "tbl":
        # Emit each cell's lines independently so multi-column resume layout tables keep headings on their own lines.
        for tr in element:
            if _local_tag(tr.tag) != "tr":
                continue
            for tc in tr:
                if _local_tag(tc.tag) != "tc":
                    continue
                _collect_docx_xml_lines(tc, out, seen)
        return

    for child in element:
        _collect_docx_xml_lines(child, out, seen)


def _extract_docx_ooxml_text(raw_bytes: bytes) -> str:
    """Extract ordered text from a DOCX zip archive covering headers, footers, SDTs, nested tables, text boxes, and SmartArt."""
    if not raw_bytes:
        return ""
    if raw_bytes.startswith(_DOCX_OLE_MAGIC):
        raise ValueError(
            "Legacy binary .doc files are not supported. Please save your resume as .docx or .pdf and upload again."
        )
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw_bytes))
    except zipfile.BadZipFile as exc:
        raise ValueError(
            "The uploaded .docx file is corrupted or not a valid Word (.docx) document. "
            "Please re-save it as .docx or .pdf and try again."
        ) from exc

    parts_out: List[str] = []
    seen_lines: Set[str] = set()

    with zf:
        names = set(zf.namelist())
        if not any(n.startswith("word/") for n in names):
            raise ValueError(
                "The uploaded .docx file does not contain valid Word document content. "
                "Please re-save it as .docx or .pdf and try again."
            )
        header_parts = sorted(n for n in names if re.fullmatch(r"word/header\d*\.xml", n))
        body_parts = ["word/document.xml"] if "word/document.xml" in names else []
        extra_parts = sorted(
            n for n in names
            if re.fullmatch(r"word/(?:footnotes|endnotes|comments)\d*\.xml", n)
        )
        diagram_parts = sorted(n for n in names if re.fullmatch(r"word/diagrams/data\d*\.xml", n))
        footer_parts = sorted(n for n in names if re.fullmatch(r"word/footer\d*\.xml", n))

        for part_name in header_parts + body_parts + extra_parts + footer_parts:
            try:
                xml_bytes = zf.read(part_name)
                root = ET.fromstring(xml_bytes)
                _collect_docx_xml_lines(root, parts_out, seen_lines)
            except Exception:
                continue

        for diag_name in diagram_parts:
            try:
                xml_bytes = zf.read(diag_name)
                root = ET.fromstring(xml_bytes)
                for t_el in root.findall(f".//{{{_DOCX_A_NS}}}t"):
                    if t_el.text:
                        cleaned = t_el.text.strip()
                        if cleaned and cleaned not in seen_lines:
                            parts_out.append(cleaned)
                            seen_lines.add(cleaned)
            except Exception:
                continue

    return _normalize_extracted_text("\n".join(parts_out).strip())


def extract_text_from_bytes(filename: str, raw_bytes: bytes) -> str:  # Define byte-level text extractor for PDF, DOCX, and TXT files.
    """Extract text from uploaded PDF, DOCX, or TXT file bytes."""
    lower = filename.lower()  # Lowercase filename for extension checks.
    if lower.endswith(".doc"):
        raise ValueError(
            "Legacy binary .doc files are not supported. Please save your resume as .docx or .pdf and upload again."
        )
    if lower.endswith(".pdf"):  # Handle PDF uploads using pypdf and PyMuPDF.
        pypdf_text = ""  # Initialize pypdf output string.
        try:  # Attempt extraction via pypdf.
            from pypdf import PdfReader  # Lazily import PdfReader to reduce module load overhead.

            reader = PdfReader(io.BytesIO(raw_bytes))  # Open PDF stream from raw bytes.
            parts = [page.extract_text() or "" for page in reader.pages]  # Extract text from each PDF page.
            pypdf_text = _normalize_extracted_text("\n".join(p for p in parts if p).strip())  # Join non-empty page texts with newlines.
        except Exception:  # Ignore pypdf errors so PyMuPDF fallback can still run.
            pypdf_text = ""  # Reset pypdf result to empty on failure.

        fitz_text = ""  # Initialize PyMuPDF output string.
        try:  # Attempt extraction via PyMuPDF (fitz).
            import pymupdf  # Lazily import pymupdf library.

            doc = pymupdf.open(stream=raw_bytes, filetype="pdf")  # Open PDF document from byte stream.
            fitz_parts = [page.get_text("text") or "" for page in doc]  # Extract plain text from every page.
            fitz_text = _normalize_extracted_text("\n".join(p for p in fitz_parts if p).strip())  # Join non-empty page texts with newlines.
        except Exception:  # Ignore PyMuPDF errors and fall back to pypdf result if any.
            fitz_text = ""  # Reset PyMuPDF result to empty on failure.

        if fitz_text and pypdf_text:  # Compare readability when both extractors returned text.
            return fitz_text if _score_extracted_pdf_text(fitz_text) > _score_extracted_pdf_text(pypdf_text) else pypdf_text  # Return higher-scoring extraction.
        return fitz_text or pypdf_text  # Return whichever extractor succeeded, or empty string.

    if lower.endswith(".docx"):  # Handle Word DOCX files cleanly via OOXML traversal + python-docx fallback.
        if not raw_bytes:
            raise ValueError("The uploaded .docx file is empty.")
        ooxml_text = _extract_docx_ooxml_text(raw_bytes)
        if ooxml_text.strip():
            return ooxml_text

        # Secondary fallback via python-docx if direct OOXML yielded empty text.
        try:
            from docx import Document

            doc = Document(io.BytesIO(raw_bytes))
            parts: List[str] = []
            seen_lines: Set[str] = set()

            def _add_line(val: str) -> None:
                for sub in str(val).splitlines():
                    cleaned = sub.strip()
                    if cleaned and cleaned not in seen_lines:
                        parts.append(cleaned)
                        seen_lines.add(cleaned)

            for section in doc.sections:
                for hdr_para in section.header.paragraphs:
                    _add_line(hdr_para.text)
                for tbl in section.header.tables:
                    for row in tbl.rows:
                        for cell in row.cells:
                            _add_line(cell.text)
            for p in doc.paragraphs:
                _add_line(p.text)
            for table in doc.tables:
                for row in table.rows:
                    for cell in row.cells:
                        _add_line(cell.text)
            for section in doc.sections:
                for ftr_para in section.footer.paragraphs:
                    _add_line(ftr_para.text)
            return _normalize_extracted_text("\n".join(parts).strip())
        except Exception:
            return ooxml_text

    if lower.endswith(".txt"):  # Handle plain text files.
        return _normalize_extracted_text(raw_bytes.decode("utf-8", errors="ignore").strip())  # Decode UTF-8 ignoring invalid bytes and strip whitespace.

    return ""  # Return empty string for unsupported file extensions.


def extract_resume_text(file_or_path: Union[Path, str, Any]) -> str:  # Define text extraction entry point for paths or file-like objects.
    """Extract plain text from a Streamlit UploadedFile, file-like object, or filesystem path."""
    if isinstance(file_or_path, (str, Path)):  # Check if caller supplied a filesystem path.
        path = Path(file_or_path)  # Normalize string or Path input to a Path object.
        return extract_text_from_bytes(path.name, path.read_bytes())  # Read file bytes and dispatch by filename.

    filename = getattr(file_or_path, "name", "resume.txt")  # Read filename attribute, defaulting to 'resume.txt'.
    if hasattr(file_or_path, "getvalue"):  # Check for Streamlit UploadedFile / BytesIO getvalue() API.
        raw_bytes = file_or_path.getvalue()  # Retrieve raw buffer contents without advancing cursor.
    else:  # Fall back to standard file-like read() method.
        raw_bytes = file_or_path.read()  # Read file-like object contents.
    if isinstance(raw_bytes, str):  # Handle text-mode file-like objects returning str.
        raw_bytes = raw_bytes.encode("utf-8", errors="ignore")  # Encode string to UTF-8 bytes.
    return extract_text_from_bytes(filename, raw_bytes)  # Extract text based on filename extension and bytes.


_ANY_SECTION_HEADER_RE = re.compile(  # Compile regex matching any standalone resume/CV section heading.
    rf"(?im)^\s*{_OPT_LEAD}(?:"  # Case-insensitive multiline start with optional bullet/number lead.
    r"(?:career\s+)?(?:objective|summary|professional\s+summary|executive\s+summary|profile(?:\s+summary)?|about\s+me|career\s+summary|career\s+highlights)"  # Summary/Objective headings.
    r"|education(?:al)?(?:\s+(?:qualifications?|background|details?|training))?|academic\s+(?:background|qualifications?|profile|details?|credentials)|academics|qualifications?"  # Education headings.
    r"|(?:work|professional|relevant|teaching|research|industry|internship|employment)\s+experience|experience(?:\s+summary)?|work\s+history|career\s+history|employment(?:\s+history)?|internships?"  # Experience headings.
    r"|(?:academic|key|technical|personal|major|mini|selected|recent|capstone|side)\s+projects?|projects?"  # Project headings.
    r"|certifications?(?:\s*(?:&|and)\s*(?:courses?|licenses?|training|awards?))?|licenses?(?:\s*(?:&|and)\s*certifications?)?"  # Certification headings.
    r"|courses?(?:\s*(?:&|and)\s*certifications?)?|(?:relevant\s+)?coursework|training(?:\s*(?:&|and)\s*workshops?)?|workshops?(?:\s*(?:&|and)\s*seminars?)?|seminars?"  # Coursework & training headings.
    r"|achievements?(?:\s*(?:&|and)\s*(?:awards?|honors?|activities))?|awards?(?:\s*(?:&|and)\s*(?:honors?|achievements?|recognition))?|honors?(?:\s*(?:&|and)\s*awards?)?"  # Achievements/awards headings.
    r"|extracurricular(?:\s+activities)?|co[\s\-]?curricular(?:\s+activities)?|activities|volunteer(?:ing|\s+experience)?|positions?\s+of\s+responsibility"  # Activities/volunteering headings.
    r"|hobbies(?:\s*(?:&|and)\s*interests)?|interests|strengths|personal\s+(?:details?|information|profile)|declaration|contact(?:\s+(?:details?|information))?|social\s+links"  # Misc personal/footer headings.
    r"|publications?|patents?|presentations?|references?|languages?(?:\s+known)?|spoken\s+languages?"  # Academic/reference/language headings.
    r"|(?:technical\s+skills|technical\s+expertise|technical\s+proficiencies|core\s+competencies|areas\s+of\s+expertise|key\s+(?:skills|expertise|competencies)|core\s+skills(?:\s*(?:&|and)\s*tools)?|skills\s+summary|software\s+skills|computer\s+skills|skills(?:\s*(?:&|and)\s*(?:tools|technologies))?|tools\s*(?:&|and)\s*(?:technologies|platforms)|core\s+tools|technologies|tech\s+stack|soft\s+skills)"  # Skills headings.
    r")\b[:\-]?\s*$"  # Require end-of-line after optional colon or dash.
)
_INLINE_NON_SKILLS_HEADER_RE = re.compile(  # Detect non-skills headings even when followed by inline values (e.g. 'Languages Known: English, Hindi').
    rf"(?im)^\s*{_OPT_LEAD}(?:"
    r"languages?\s+known|spoken\s+languages?|soft\s+skills|hobbies|interests|strengths|"
    r"personal\s+(?:details?|information)|declaration|contact(?:\s+(?:details?|information))?|"
    r"relevant\s+coursework|coursework|certifications?|achievements?|awards?|extracurricular|"
    r"volunteering|education|experience|projects?|summary|objective|references?"
    r")\s*:\s*",
)
_SKILLS_HEADER_RE = re.compile(  # Compile regex detecting the start of a Skills / Tech Stack section without matching prose sentences.
    rf"(?im)^\s*{_OPT_LEAD}(?:"
    r"technical\s+skills|technical\s+expertise|technical\s+proficiencies|core\s+competencies|"
    r"areas\s+of\s+expertise|key\s+(?:skills|expertise|competencies)|core\s+skills(?:\s*(?:&|and)\s*tools)?|"
    r"skills\s+summary|software\s+skills|computer\s+skills|skills(?:\s*(?:&|and)\s*(?:tools|technologies))?|"
    r"tools\s*(?:&|and)\s*(?:technologies|platforms)|core\s+tools|technologies|tech\s+stack|proficiencies"
    r")\s*(?::\s*.*|[-–—]?\s*)$",
)
_CATEGORY_LABEL_RE = re.compile(  # Compile regex stripping subcategory prefixes inside Skills lines.
    r"^(?:programming(?:\s+languages?)?|languages?|web\s+(?:development|technologies|tech)|"
    r"front[\s\-]?end(?:\s+technologies)?|back[\s\-]?end(?:\s+technologies)?|full[\s\-]?stack|"
    r"mobile(?:\s+(?:development|app\s+development|technologies))?|frameworks?(?:\s*(?:&|and)\s*(?:apis?|libraries|tools))?|"
    r"libraries(?:\s*(?:&|and)\s*frameworks?)?|"
    r"(?:testing|bug\s+tracking|flashing|automation|build|dev|design|bi|analysis|validation)\s+tools?|"
    r"tools?(?:\s*(?:&|and)\s*(?:platforms?|technologies))?|"
    r"log\s+analysis|communication\s+protocols?|protocols?|"
    r"configuration\s+management|diagnostics?|hil\s+bench|standards?|certifications?|"
    r"technologies|tech\s+stack|cloud(?:\s*(?:&|and)\s*devops|\s+platforms?)?|devops(?:\s*(?:&|and)\s*cloud)?|"
    r"version\s+control|databases?(?:\s*(?:&|and)\s*(?:storage|caches?))?|data(?:\s*(?:&|and)\s*(?:messaging|analytics|engineering|visualization))?|"
    r"data\s+science(?:\s*(?:&|and)\s*(?:ml|analytics))?|ai\s*/?\s*ml|machine\s+learning|deep\s+learning|nlp|"
    r"big\s+data|bi\s*(?:&|and)\s*analytics|analytics|visualization|operating\s+systems?|"
    r"testing(?:\s*(?:&|and)\s*qa)?|qa(?:\s*(?:&|and)\s*testing)?|automation|"
    r"architecture(?:\s*(?:&|and)\s*testing)?|core\s+(?:concepts?|skills?|subjects?|cs)|cs\s+fundamentals|"
    r"platforms?|monitoring|observability|security|networking|embedded|scripting|ides?|"
    r"build\s+tools?|ci\s*/\s*cd|design(?:\s+tools?)?|ui\s*/\s*ux|methodologies|project\s+management|"
    r"coursework|concepts?|other(?:\s+skills|\s+tools)?|skills?|soft\s+skills?)\s*:\s*",
    re.IGNORECASE,
)
_SOFT_SKILLS_LINE_RE = re.compile(r"^\s*(?:soft|interpersonal|behavioral|people)\s+skills?\s*:", re.IGNORECASE)
_SOFT_PHRASE_FILTER_RE = re.compile(
    r"\b(?:team\s+player|self[\s\-]?directed|results[\s\-]?oriented|fast\s+learner|quick\s+learner|"
    r"hard[\s\-]?working|detail[\s\-]?oriented|active\s+listening|strong\s+communication|"
    r"excellent\s+communication|good\s+communication|interpersonal|problem[\s\-]?solving|"
    r"time\s+management|critical\s+thinking|adaptability|collaboration|leadership|teamwork)\b",
    re.IGNORECASE,
)
_SPOKEN_LANGUAGES = {
    "english", "hindi", "telugu", "tamil", "malayalam", "kannada", "marathi", "bengali",
    "gujarati", "punjabi", "urdu", "odia", "assamese", "french", "german", "spanish",
    "italian", "portuguese", "mandarin", "chinese", "japanese", "korean", "arabic", "russian",
}
_PROSE_BULLET_START_RE = re.compile(
    r"^(?:proficient|experienced|familiar|skilled|strong|good|basic|advanced|working|hands[\s\-]?on|"
    r"knowledge|understanding|ability|expertise|exposure|experience|built|developed|implemented|"
    r"created|designed|managed|maintained|worked|used|using|led|coordinated|organized|participated|"
    r"achieved|awarded|certified|completed|responsible|assisted|supported|improved|reduced|optimized)\b",
    re.IGNORECASE,
)
_NON_TECH_TOKEN_STOP = {  # Stopword set filtering descriptive filler tokens found inside Skills lists.
    "and", "or", "with", "etc", "more", "proficient", "familiar", "basic", "advanced",  # Conjunctions and proficiency adjectives.
    "intermediate", "expert", "beginner", "tools", "skills", "technologies", "soft skills",  # Level words and generic category names.
    "languages", "frameworks", "libraries", "databases", "platforms", "experience", "years", "none",  # Additional generic non-skill nouns.
    "concepts", "fundamentals", "methodologies", "debugging", "coding", "programming", "development",
    "testing", "analysis", "design", "architecture", "workflows", "solutions", "applications",
    "projects", "systems", "services", "data", "code", "web", "mobile", "cloud", "good", "strong",
    "hands", "knowledge", "understanding", "working", "using", "also", "plus", "other", "various",
    "multiple", "including", "like", "such", "basics", "overview", "exposure", "level", "well",
    "code reviews", "problem solving", "soft", "hard", "core", "stack", "tech", "software", "hardware",
}
_INLINE_ALIAS_TOKEN_MAP = {
    "js": "JavaScript",
    "ts": "TypeScript",
    "tailwind": "Tailwind CSS",
    "html5": "HTML",
    "css3": "CSS",
    "nextjs": "Next.js",
    "nodejs": "Node.js",
    "reactjs": "React",
    "vuejs": "Vue",
    "angularjs": "Angular",
    "postgres": "PostgreSQL",
    "k8s": "Kubernetes",
    "sklearn": "Scikit-learn",
    "rest api": "REST API",
    "rest apis": "REST API",
    "restful api": "REST API",
    "restful apis": "REST API",
}


def _strip_leading_bullet(line: str) -> str:
    """Remove leading bullet glyphs or list numbers from a single line."""
    return re.sub(rf"^\s*(?:{_BULLET_PREFIX}\s*|\d{{1,2}}[.)]\s*)+", "", line).strip()


def _extract_section_listed_skills(scrubbed_text: str, already_seen_lower: Set[str]) -> List[str]:  # Define extractor for extra tools listed in a Skills section.
    """Capture additional tools/technologies explicitly listed inside a Skills section."""
    if not scrubbed_text:  # Return empty list if input text is empty.
        return []  # No skills to extract.
    lines = scrubbed_text.splitlines()  # Split scrubbed text into individual lines.
    in_skills_block = False  # Track whether scanner is currently inside a Skills section.
    extra: List[str] = []  # Collect newly discovered non-catalog skills.
    seen = set(already_seen_lower)  # Clone seen lowercase skill set to avoid duplicates.

    for raw_line in lines:  # Scan each line sequentially.
        line = _strip_leading_bullet(raw_line.strip())  # Trim whitespace and leading bullet symbols first.
        if not line:  # Skip blank lines.
            continue  # Proceed to next line.

        if _SKILLS_HEADER_RE.match(raw_line.strip()):  # Enter skills block upon hitting a Skills header.
            in_skills_block = True  # Activate skills block state.
            if _SOFT_SKILLS_LINE_RE.match(line):  # Do not emit soft skills into technical skills.
                continue
            # Handle inline "Technical Skills: Python, FastAPI, Kong"
            after_colon = line.split(":", 1)[1].strip() if ":" in line else ""  # Extract inline skills following header colon.
            if not after_colon:  # Move to next line if heading has no inline items.
                continue  # Continue scanning inside the skills block.
            line = after_colon  # Process inline skill items on this line.
        elif in_skills_block and (_ANY_SECTION_HEADER_RE.match(raw_line.strip()) or _INLINE_NON_SKILLS_HEADER_RE.match(raw_line.strip())):
            in_skills_block = False  # Deactivate skills block state when another section starts.
            continue  # Skip the next section's header line.

        if not in_skills_block:  # Ignore lines outside any Skills section.
            continue  # Proceed to next line.

        # Skip inline "Soft Skills: Communication, Leadership" inside a Skills block.
        if _SOFT_SKILLS_LINE_RE.match(line):
            continue

        # Strip subcategory labels like "Cloud & DevOps: ..." (even after bullets).
        line = _CATEGORY_LABEL_RE.sub("", line).strip()
        if not line:
            continue

        # Skip generic prose sentences ("Proficient in Agile/Scrum methodologies...").
        if _PROSE_BULLET_START_RE.match(line) and ":" not in line:
            continue

        # If an uncatalogued short label precedes a colon (e.g. "API Gateway: Kong, Envoy"), keep only the right side.
        if ":" in line:
            left_part, right_part = line.split(":", 1)
            if len(left_part.split()) <= 3 and right_part.strip():
                line = right_part.strip()

        # Protect known ampersand skills before splitting on '&' or ' and '.
        line_split_safe = re.sub(r"\bweights\s*&\s*biases\b", "Weights_AND_Biases", line, flags=re.IGNORECASE)
        cleaned_line = re.sub(r"[()]", ",", line_split_safe)
        chunks = re.split(r"[,;|•▪▸►/&]+|\s+\band\b\s+", cleaned_line)
        for chunk in chunks:
            tok = chunk.replace("Weights_AND_Biases", "Weights & Biases").strip(" .:-*\t")
            if not tok or len(tok) < 2 or len(tok) > 34:  # Filter empty, single-char, or overly long tokens.
                continue
            words = tok.split()
            if len(words) > 3:  # Reject phrase chunks longer than three words.
                continue
            low = tok.lower()
            # Map common shorthand tokens inside Skills lists (e.g. JS, TS, Tailwind) to canonical labels.
            if low in _INLINE_ALIAS_TOKEN_MAP:
                canon = _INLINE_ALIAS_TOKEN_MAP[low]
                canon_low = canon.lower()
                if canon_low not in seen:
                    extra.append(canon)
                    seen.add(canon_low)
                continue
            if low in seen or low in _NON_TECH_TOKEN_STOP or low in _AMBIGUOUS_SHORT_TECH or low in _SPOKEN_LANGUAGES:
                continue
            if low in _SOFT_CANONICAL_MAP or _SOFT_PHRASE_FILTER_RE.search(tok):
                continue
            if _TECH_COMBINED_RE.fullmatch(tok) or _SOFT_COMBINED_RE.fullmatch(tok):
                continue
            if any(pat.fullmatch(tok) for pat in _SKILL_ALIASES.values()):
                continue
            if low in {"lambda"} and re.search(r"\baws\b", line, re.IGNORECASE):
                continue
            if ":" in tok:  # Reject leftover colon-glued label fragments.
                continue
            if not any(ch.isalpha() for ch in tok):  # Reject numeric-only or symbol-only tokens.
                continue
            if len(words) >= 2 and tok == low and not any(ch in tok for ch in ".+#-/"):  # Reject lowercase multi-word prose fragments.
                continue
            extra.append(tok)
            seen.add(low)

    return extra  # Return list of additional skills discovered in Skills sections.


def _scrub_for_tech_matching(text: str) -> str:
    """Remove URLs, emails, and short explicit negations ('not Java') before skill scanning."""
    scrubbed = _URL_EMAIL_RE.sub(" ", _normalize_extracted_text(text))
    scrubbed = _NEGATED_SKILL_RE.sub(" ", scrubbed)
    return scrubbed


def extract_canonical_tech_skills(text: str) -> List[str]:  # Extract canonical catalog technical skills without section heuristics.
    """Extract canonical technical skills from text using catalog regexes, aliases, and context guards."""
    if not text:
        return []

    scrubbed = _scrub_for_tech_matching(text)
    # Remove "Apache " prefix before ecosystem tools (Airflow, Kafka, Spark, etc.) so standalone Apache isn't falsely emitted
    scrubbed_no_apache_prefix = _APACHE_ECOSYSTEM_RE.sub("", scrubbed)
    # Remove line-wrapped "Android Auto" before matching bare "Android"
    scrubbed_no_apache_prefix = re.sub(r"\bandroid\s+auto\b", " ", scrubbed_no_apache_prefix, flags=re.IGNORECASE)

    found_tech: List[str] = []
    seen_tech: Set[str] = set()
    for match in _TECH_COMBINED_RE.findall(scrubbed_no_apache_prefix):
        canonical = _TECH_CANONICAL_MAP.get(match.lower())
        if canonical and canonical.lower() not in seen_tech:
            found_tech.append(canonical)
            seen_tech.add(canonical.lower())

    for skill, pattern in _SKILL_ALIASES.items():
        if skill in TECHNICAL_SKILLS and skill.lower() not in seen_tech and pattern.search(scrubbed):
            found_tech.append(skill)
            seen_tech.add(skill.lower())

    # Capture list-form testing methodologies (e.g. "Smoke, Sanity, Functional, Regression, Retesting, Stress, and Thermal testing")
    scrubbed_for_regression = scrubbed
    for list_match in _TESTING_LIST_RE.finditer(scrubbed):
        phrase = list_match.group(1)
        scrubbed_for_regression = scrubbed_for_regression.replace(list_match.group(0), " ")
        for kw, canonical_label in _TESTING_LIST_KEYWORD_MAP.items():
            if re.search(rf"\b{re.escape(kw)}\b", phrase, re.IGNORECASE) and canonical_label.lower() not in seen_tech:
                found_tech.append(canonical_label)
                seen_tech.add(canonical_label.lower())

    # Context-guarded extraction for short/ambiguous tokens
    context_checks: List[Tuple[str, re.Pattern]] = [
        ("C", _CONTEXT_C_RE),
        ("R", _CONTEXT_R_RE),
        ("Go", _CONTEXT_GO_RE),
        ("Swift", _CONTEXT_SWIFT_RE),
        ("Spring", _CONTEXT_SPRING_RE),
        ("Spark", _SKILL_ALIASES["Spark"]),
        ("Ray", _CONTEXT_RAY_RE),
        ("LIN", _CONTEXT_LIN_RE),
        ("LESS", _CONTEXT_LESS_RE),
        ("Lean", _CONTEXT_LEAN_RE),
    ]
    for label, pat in context_checks:
        if label.lower() not in seen_tech and pat.search(scrubbed):
            found_tech.append(label)
            seen_tech.add(label.lower())
    if "regression" not in seen_tech and _CONTEXT_REGRESSION_RE.search(scrubbed_for_regression):
        found_tech.append("Regression")
        seen_tech.add("regression")

    return found_tech


def extract_skills(text: str) -> Tuple[List[str], List[str]]:  # Define main technical and soft skill extraction function.
    """Extract canonical technical/domain skills and soft skills accurately from text."""
    if not text:  # Return empty lists immediately for empty input.
        return [], []  # No technical or soft skills found.

    # Strip URLs/emails and explicit negations so domain suffixes or 'not Java' aren't misread
    scrubbed = _scrub_for_tech_matching(text)

    found_tech = extract_canonical_tech_skills(scrubbed)  # Extract catalog and alias technical skills.
    seen_tech: Set[str] = {s.lower() for s in found_tech}  # Track lowercase technical skills to prevent duplicates.

    found_soft: List[str] = []  # Initialize ordered list of extracted soft skills.
    seen_soft: Set[str] = set()  # Track lowercase soft skills to prevent duplicates.
    scrubbed_soft = _TECH_COMM_NOISE_RE.sub(" ", scrubbed)  # Exclude 'Communication Protocols/issues/hardware' from soft skills.
    for match in _SOFT_COMBINED_RE.findall(scrubbed_soft):  # Scan scrubbed text for canonical soft skills.
        canonical = _SOFT_CANONICAL_MAP.get(match.lower())  # Resolve matched string to canonical casing.
        if canonical and canonical.lower() not in seen_soft:  # Record canonical soft skill if unseen.
            found_soft.append(canonical)  # Append canonical soft skill.
            seen_soft.add(canonical.lower())  # Mark soft skill as seen.

    for skill, pattern in _SKILL_ALIASES.items():  # Check alias patterns for soft skills.
        if skill in SOFT_SKILLS and skill.lower() not in seen_soft and pattern.search(scrubbed_soft):  # Match unseen soft skill aliases.
            found_soft.append(skill)  # Append canonical soft skill name.
            seen_soft.add(skill.lower())  # Mark soft skill as seen.

    # Extract any additional tools explicitly listed under a Skills / Tech Stack section
    for extra_skill in _extract_section_listed_skills(scrubbed, seen_tech | seen_soft):  # Scan Skills section for non-catalog tools.
        found_tech.append(extra_skill)  # Append discovered extra tool to technical skills.
        seen_tech.add(extra_skill.lower())  # Mark extra skill as seen.

    # Final guard: ensure known soft skills never leak into technical_skills
    soft_set_final = {s.lower() for s in found_soft} | set(_SOFT_CANONICAL_MAP.keys())
    clean_tech = [s for s in normalize_skill_list(found_tech) if s.lower() not in soft_set_final]
    return clean_tech, found_soft  # Return normalized technical skills and soft skills.


def extract_job_skills_for_row(row: Mapping[str, Any]) -> List[str]:  # Re-extract canonical skills and normalize stored job skills.
    """Return deduplicated, canonicalized skills for a job row without mutating persisted corpora."""
    title = str(row.get("Title", "") or "")
    raw_skills = str(row.get("Skills", "") or "")
    keywords = str(row.get("Keywords", "") or "")
    responsibilities = str(row.get("Responsibilities", "") or "")
    canonical = extract_canonical_tech_skills(f"{title} {raw_skills} {keywords} {responsibilities}")
    stored = parse_semicolon_skills(row.get("extracted_skills", ""))
    if not stored:
        stored = parse_semicolon_skills(raw_skills)
    return normalize_skill_list(canonical + stored)


_MONTH_MAP = {  # Map abbreviated and full lowercase month names to month numbers (1-12).
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,  # Q1 month name mappings.
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6,  # Q2 month name mappings.
    "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,  # Q3 month name mappings.
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,  # Q4 month name mappings.
}
_EDU_LINE_CUE_RE = re.compile(  # Compile regex identifying lines describing education rather than employment.
    r"\b(b\.?tech|b\.?e\.?|b\.?sc|m\.?tech|m\.?sc|mba|mca|ph\.?d|bachelor|master|university|college|institute|school|cgpa|gpa|diploma)\b",  # Degree and institution keywords.
    re.IGNORECASE,  # Match education cues case-insensitively.
)
_DATE_RANGE_RE = re.compile(  # Compile regex matching employment date ranges like 'Jan 2021 - Present' or '2017 - 2020'.
    r"(?:(?P<sm>[A-Za-z]{3,9}|0?[1-9]|1[0-2])\s*[/\-,\s]\s*)?(?P<sy>(?:19|20)\d{2})\s*"  # Optional start month and required 4-digit start year.
    r"(?:-|–|—|to)\s*"  # Range separator hyphen, en-dash, em-dash, or 'to'.
    r"(?:(?P<present>present|current|now|till\s+date|date)|"  # End marker indicating an ongoing role.
    r"(?:(?P<em>[A-Za-z]{3,9}|0?[1-9]|1[0-2])\s*[/\-,\s]\s*)?(?P<ey>(?:19|20)\d{2}))",  # Or optional end month and required 4-digit end year.
    re.IGNORECASE,  # Match month names and 'present' case-insensitively.
)


def _to_month_index(year_s: str, month_s: Any) -> int:  # Convert a year and optional month string to a linear month count.
    year = int(year_s)  # Parse 4-digit year string as integer.
    month = 1  # Default month to January when omitted.
    if month_s:  # Parse explicit month value when supplied.
        ms = str(month_s).strip().lower()  # Normalize month string.
        if ms.isdigit():  # Handle numeric month strings ('01'..'12').
            month = max(1, min(12, int(ms)))  # Clamp numeric month into [1, 12].
        else:  # Handle textual month names.
            month = _MONTH_MAP.get(ms, 1)  # Look up month number, defaulting to 1 if unknown.
    return year * 12 + (month - 1)  # Return zero-based month index for easy subtraction.


def _estimate_work_history_years(text: str) -> float:  # Define helper summing non-overlapping employment intervals in years.
    """Sum non-overlapping employment date ranges outside Education sections."""
    if not text:  # Return 0.0 when input text is empty.
        return 0.0  # No work history duration.

    now = datetime.date.today()  # Read current date to bound ongoing or future ranges.
    now_idx = now.year * 12 + (now.month - 1)  # Convert current month to linear month index.
    intervals: List[Tuple[int, int]] = []  # Collect (start_idx, end_idx) employment intervals.
    in_education = False  # Track whether scanner is inside an Education section.

    for raw_line in text.splitlines():  # Inspect each line of resume text.
        line = raw_line.strip()  # Trim surrounding whitespace.
        if not line:  # Skip blank lines.
            continue  # Proceed to next line.
        if re.match(rf"^\s*{_OPT_LEAD}(?:education|academic\s+(?:background|qualifications?)|academics)\b", line, re.IGNORECASE):  # Detect start of Education section.
            in_education = True  # Flag Education block to skip degree date ranges.
            continue  # Skip the Education header itself.
        if _ANY_SECTION_HEADER_RE.match(line):  # Detect transition into any other section.
            in_education = False  # Clear Education flag.
        if in_education or _EDU_LINE_CUE_RE.search(line):  # Ignore lines inside Education or mentioning degree/school terms.
            continue  # Skip academic date ranges.

        for m in _DATE_RANGE_RE.finditer(line):  # Find all date range matches on the line.
            start_idx = _to_month_index(m.group("sy"), m.group("sm"))  # Compute interval start month index.
            if m.group("present"):  # Handle ongoing employment ending at present date.
                end_idx = now_idx  # Set interval end to current month index.
            else:  # Handle completed employment range with explicit end year.
                ey = int(m.group("ey"))  # Parse end year integer.
                # Skip future graduation ranges like 2023 - 2027
                if ey > now.year:  # Ignore ranges ending in a future calendar year.
                    continue  # Skip future date range.
                em = m.group("em") or "12"  # Default omitted end month to December.
                end_idx = _to_month_index(str(ey), em)  # Compute interval end month index.
            if 0 <= end_idx - start_idx <= 40 * 12:  # Keep plausible non-negative spans up to 40 years.
                intervals.append((start_idx, max(start_idx + 1, end_idx)))  # Store interval with minimum length of 1 month.

    if not intervals:  # Return 0.0 if no valid employment intervals were found.
        return 0.0  # No work history detected.

    intervals.sort()  # Sort intervals chronologically by start then end month.
    merged: List[List[int]] = [[intervals[0][0], intervals[0][1]]]  # Seed merged list with earliest interval.
    for s, e in intervals[1:]:  # Iterate over remaining sorted intervals.
        if s <= merged[-1][1]:  # Merge overlapping or contiguous interval into last merged entry.
            merged[-1][1] = max(merged[-1][1], e)  # Extend end month to the later bound.
        else:  # Start a new disjoint interval.
            merged.append([s, e])  # Append non-overlapping interval.
    total_months = sum(e - s for s, e in merged)  # Sum durations of merged employment intervals.
    return round(min(total_months / 12.0, 35.0), 1)  # Convert to years capped at 35.0 and rounded to 1 decimal.


def extract_years_of_experience(text: str) -> float:  # Define heuristic estimator for total years of experience.
    """Heuristically estimate years of experience mentioned in resume or job text."""
    if not text:  # Return 0.0 for empty input text.
        return 0.0  # No experience detected.

    # Strip degree durations like "4-year B.Tech" so academic program lengths aren't counted
    scrubbed = re.sub(  # Remove academic program duration phrases before regex scanning.
        r"\b\d{1,2}\s*-?\s*years?\s+(?:b\.?tech|b\.?e|bachelor|master|degree|diploma|program|course)\b",  # Pattern for degree durations.
        " ",  # Replace matched phrase with a space.
        text,  # Input resume or job text.
        flags=re.IGNORECASE,  # Match case-insensitively.
    )

    # Check explicit 'X+ years' or 'X - Y years' patterns
    range_matches = re.findall(  # Find explicit numeric experience ranges like '2-5 years'.
        r"(\d{1,2})\s*(?:-|to)\s*(\d{1,2})\s*(?:\+?\s*)?(?:years?|yrs?)\b",  # Capture low and high year numbers.
        scrubbed,  # Text with degree durations removed.
        flags=re.IGNORECASE,  # Match case-insensitively.
    )
    candidates: List[float] = []  # Collect plausible candidate experience values.
    for low_s, high_s in range_matches:  # Iterate over captured (low, high) range pairs.
        low, high = int(low_s), int(high_s)  # Parse bounds as integers.
        if 0 <= low <= high <= 40:  # Keep valid ordered ranges up to 40 years.
            candidates.append((low + high) / 2.0)  # Record midpoint of range as candidate.

    single_matches = re.findall(  # Find standalone explicit year counts like '3+ years' or '5 yrs'.
        r"(?:over|more than|around|approx\.?|experience\s*(?:of|:)?\s*)?(\d{1,2}(?:\.\d)?)\s*\+?\s*(?:years?|yrs?)\b",  # Capture integer or single-decimal year value.
        scrubbed,  # Text with degree durations removed.
        flags=re.IGNORECASE,  # Match case-insensitively.
    )
    for m in single_matches:  # Iterate over captured single year values.
        val = float(m)  # Convert matched string to float.
        if 0.0 <= val <= 40.0:  # Accept plausible values between 0 and 40 years.
            candidates.append(val)  # Append valid year count to candidates.

    work_span = _estimate_work_history_years(text)  # Compute merged work history duration from date ranges.
    if work_span > 0.0:  # Include positive date-derived span in candidate pool.
        candidates.append(work_span)  # Append work history span.

    if candidates:  # Select best estimate when any numeric candidates were found.
        plausible = [c for c in candidates if c <= 30.0]  # Prefer realistic values at or below 30 years.
        return round(max(plausible) if plausible else min(candidates), 1)  # Return highest plausible value (or lowest outlier), rounded to 1 decimal.

    if re.search(r"\b(fresher|entry[\s\-]?level|recent graduate|intern)\b", text, re.IGNORECASE):  # Check for entry-level cues when no numeric years exist.
        return 0.5  # Assign nominal 0.5 years for freshers/interns.

    return 0.0  # Default to 0.0 when no experience indicators are present.


def extract_education_level(text: str) -> Tuple[int, str]:  # Define highest education level extractor returning (ordinal, label).
    """Return ordinal education level (0-4) and human-readable label."""
    if not text:  # Return unspecified default for empty input.
        return 0, "Not Specified"  # Level 0 sentinel tuple.
    for level, label, pattern in _EDUCATION_RULES:  # Evaluate rules ordered from PhD down to Diploma/High School.
        if pattern.search(text):  # Return first (highest) matching education rule.
            return level, label  # Return ordinal rank and human-readable label.
    return 0, "Not Specified"  # Return level 0 when no degree keyword matches.


def extract_email(text: str) -> str:  # Extract primary candidate email address from resume text.
    """Extract the first valid candidate email address from text, or empty string if absent."""
    if not text:
        return ""
    match = _EMAIL_RE.search(text)
    return match.group(0).strip() if match else ""


def extract_mobile_number(text: str) -> str:  # Extract primary mobile/phone number without false-matching year ranges.
    """Extract the candidate's primary mobile/phone number from resume text, or empty string."""
    if not text:
        return ""

    def _scan_lines(lines_to_scan: List[str]) -> str:
        for line in lines_to_scan:
            for match in _PHONE_RE.finditer(line):
                raw_num = match.group(0).strip(" .,-")
                if not raw_num or "/" in raw_num or _YEAR_RANGE_LOOKALIKE_RE.match(raw_num):
                    continue
                # Skip trailing/leading date slash or percentage/currency context
                start_idx, end_idx = match.start(), match.end()
                before_ch = line[start_idx - 1] if start_idx > 0 else " "
                after_ch = line[end_idx] if end_idx < len(line) else " "
                if before_ch in "/$₹" or after_ch in "/%":
                    continue
                digits = re.sub(r"\D", "", raw_num)
                if 10 <= len(digits) <= 15 and len(set(digits)) > 1:
                    return re.sub(r"\s+", " ", raw_num)
        return ""

    all_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    labeled_lines = [
        ln for ln in all_lines[:20]
        if re.search(r"\b(?:mobile|mob|phone|ph|tel|contact|cell|whatsapp)\b", ln, re.IGNORECASE)
    ]
    return _scan_lines(labeled_lines) or _scan_lines(all_lines[:15]) or _scan_lines(all_lines)


def _format_extracted_name(raw_name: str) -> str:  # Normalize ALL-CAPS names while preserving mixed case.
    words = raw_name.split()
    if raw_name.isupper():
        return " ".join(w.capitalize() if not w.endswith(".") else w[:-1].capitalize() + "." for w in words)
    return " ".join(words)


def _is_plausible_person_name(segment: str, email: str = "") -> bool:  # Validate a candidate name line/segment.
    cleaned = segment.strip(" |•▪▸►◆◇●○-*:\t")
    if not cleaned or len(cleaned) < 3 or len(cleaned) > 48:
        return False
    if any(ch.isdigit() for ch in cleaned):
        return False
    if "@" in cleaned or "/" in cleaned or "\\" in cleaned:
        return False
    if re.search(r"(?:https?://|www\.|\.com\b|\.edu\b|\.org\b|\.in\b|\.io\b|github|linkedin)", cleaned, re.IGNORECASE):
        return False
    if _ANY_SECTION_HEADER_RE.match(cleaned) or _CV_HEADER_RE.match(cleaned):
        return False

    words = cleaned.split()
    if len(words) == 1:
        local = email.split("@", 1)[0].lower() if "@" in email else ""
        w = words[0]
        return bool(
            local
            and len(w) >= 3
            and re.fullmatch(r"[A-Za-z][A-Za-z'.-]*", w)
            and w[0].isupper()
            and w.lower() not in _NON_NAME_WORDS
            and w.lower() in local
        )
    if not (2 <= len(words) <= 4):
        return False

    upper_starts = 0
    for w in words:
        if not re.fullmatch(r"(?:Dr|Mr|Ms|Mrs)\.?|[A-Za-z][A-Za-z'.-]{0,24}", w):
            return False
        token_norm = re.sub(r"[^a-z]", "", w.lower())
        if token_norm in _NON_NAME_WORDS:
            return False
        if w[0].isupper():
            upper_starts += 1
    return upper_starts >= 2


def extract_candidate_name(text: str, email: str = "") -> str:  # Extract candidate full name from header/explicit Name line.
    """Extract the candidate's name from resume header lines or explicit Name field."""
    if not text:
        return ""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()][:12]

    for ln in lines:
        lbl = _CANDIDATE_NAME_LABEL_RE.match(ln)
        if lbl:
            raw_val = re.split(r"[|•\t]", lbl.group(1), maxsplit=1)[0]
            raw_val = _URL_EMAIL_RE.sub("", raw_val)
            raw_val = _PHONE_RE.sub("", raw_val).strip(" ,;-:")
            if _is_plausible_person_name(raw_val, email=email):
                return _format_extracted_name(raw_val)

    for ln in lines[:8]:
        if _ANY_SECTION_HEADER_RE.match(ln) or _CV_HEADER_RE.match(ln):
            continue
        segments = re.split(r"\s*[|•\t]\s*|\s{2,}", ln)
        for seg in segments[:2]:
            candidate = _URL_EMAIL_RE.sub("", seg)
            candidate = _PHONE_RE.sub("", candidate)
            candidate = re.sub(r"^\s*(?:contact|profile)\s*[:\-]\s*", "", candidate, flags=re.IGNORECASE)
            candidate = candidate.strip(" ,;-:")
            if _is_plausible_person_name(candidate, email=email):
                return _format_extracted_name(candidate)
    return ""


def extract_candidate_details(text: str) -> Dict[str, str]:  # Extract essential SmartHire candidate contact identity fields.
    """Extract candidate name, mobile number, and email relevant for SmartHire screening."""
    email = extract_email(text)
    mobile_number = extract_mobile_number(text)
    candidate_name = extract_candidate_name(text, email=email)
    return {
        "candidate_name": candidate_name,
        "mobile_number": mobile_number,
        "email": email,
    }


_PROJECTS_HEADER_RE = re.compile(
    rf"(?im)^\s*(?:[^\w\s]\s*)*{_OPT_LEAD}(?:(?:academic|key|personal|major|mini|capstone|notable|selected|professional|live|industry|freelance|final\s+year|college|research)\s+)*"
    r"projects?(?:\s+(?:work|experience|summary|details|highlights|undertaken|handled|done|completed|list|portfolio))?"
    r"(?:\s*(?:&|and|/)\s*(?:internships?|achievements?|certifications?|publications?|experience|activities|workshops?))?\b\s*[:\-–—]?(.*)$",
)
_PROJECTS_STOP_HEADER_RE = re.compile(
    rf"(?im)^\s*(?:[^\w\s]\s*)*{_OPT_LEAD}(?:"
    r"(?:career\s+)?(?:objective|summary|professional\s+summary|executive\s+summary|profile|about\s+me)"
    r"|education(?:al)?(?:\s+qualifications?)?|academic\s+(?:background|qualifications?|profile)|academics|qualifications?"
    r"|(?:work|professional|relevant|teaching|research|industry|internship)\s+experience|experience|work\s+history|career\s+history|employment(?:\s+history)?|internships?"
    r"|certifications?|licenses?|achievements?|awards?|publications?|references?|languages?|declaration|hobbies|interests|strengths|activities|personal\s+details"
    r"|(?:technical\s+skills|core\s+competencies|areas\s+of\s+expertise|key\s+skills|core\s+skills|skills(?:\s*&\s*tools)?|technologies|tech\s+stack|technical\s+proficiencies|soft\s+skills)"
    r")\b[:\-]?\s*$",
)
_PROJECT_LABELED_RE = re.compile(
    r"^\s*(?:(?:major|mini|capstone|final\s+year|academic|personal|key|live)\s+)?project"
    r"(?:\s+title|\s+name)?(?:\s*(?:[-–—#]?\s*\d{1,2}|[ivx]{1,4}))?\s*[:\-–—]\s*(.+)$",
    re.IGNORECASE,
)
_PROJECT_META_LINE_RE = re.compile(
    r"^(?:description|tech\s*stack|technologies|tools(?:\s+used)?|role|duration|environment|client|team\s+size|"
    r"outcome|result|impact|responsibilities|objective|summary|overview|github|link|url|demo|languages?|"
    r"frameworks?|database|platform|domain|methodology)\s*:",
    re.IGNORECASE,
)
_NUMBERED_PREFIX_RE = re.compile(r"^\s*\d{1,2}\s*[.)]\s+")
_ACTION_VERB_START_RE = re.compile(
    r"^(?:built|developed|designed|created|implemented|engineered|verified|validated|performed|tested|"
    r"analyzed|applied|identified|logged|used|worked|prepared|automated|deployed|integrated|led|managed|"
    r"achieved|reduced|improved|optimized|maintained|collaborated|supported|executed|conducted|trained|"
    r"solved|constructed|architected|configured|migrated|documented|monitored)\b",
    re.IGNORECASE,
)
_BULLET_LINE_RE = re.compile(r"^\s*[•▪▸►◆◇●○\-\*\u2022\u25aa\u25b8\u25ba]\s+")


_PROJECT_DURATION_RE = re.compile(
    r"\(\s*((?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+)?(?:19|20)\d{2}\s*(?:-|–|—|to)\s*(?:present|current|now|ongoing|(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+)?(?:19|20)\d{2}))\s*\)",
    re.IGNORECASE,
)
_PROJECT_CLIENT_RE = re.compile(r"\b(?:client|company|organization|org)\s*:\s*([^|•\n]+)", re.IGNORECASE)
_PROJECT_METRIC_RE = re.compile(
    r"(?<!\w)(\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*(?:%|x\b|k\b\+?|ms\b|rps\b|tps\b|records\b|users\b|requests\b|accuracy\b|uptime\b|latency\b|hours\b|days\b))",
    re.IGNORECASE,
)
_PROJECT_EXTRA_TAGS: List[Tuple[str, re.Pattern]] = [
    ("AVRCP", re.compile(r"\bavrcp\b", re.IGNORECASE)),
    ("A2DP", re.compile(r"\ba2dp\b", re.IGNORECASE)),
    ("HFP", re.compile(r"\bhfp\b", re.IGNORECASE)),
    ("PBAP", re.compile(r"\bpbap\b", re.IGNORECASE)),
    ("MAP", re.compile(r"\bmap\s+profiles?\b|\b,\s*map\b", re.IGNORECASE)),
    ("GAP", re.compile(r"\bgap\b")),
    ("Wi-Fi", re.compile(r"\bwi[\s\-]?fi\b", re.IGNORECASE)),
    ("USB", re.compile(r"\busb\b", re.IGNORECASE)),
    ("FM/AM", re.compile(r"\bfm\s*/\s*am\b", re.IGNORECASE)),
    ("Navigation", re.compile(r"\bnavigation\b", re.IGNORECASE)),
    ("Voice Recognition", re.compile(r"\bvoice\s+recognition\b", re.IGNORECASE)),
    ("Telltale Indicators", re.compile(r"\btelltale\s+indicators?\b", re.IGNORECASE)),
    ("TSR", re.compile(r"\btsr\b|traffic\s+sign\s+recognition", re.IGNORECASE)),
    ("RVC", re.compile(r"\brvc\b|rear[\s\-]?view\s+camera", re.IGNORECASE)),
    ("Gateway Module", re.compile(r"\bgateway\s+module\b", re.IGNORECASE)),
    ("Project Loader", re.compile(r"\bproject\s+loader\b", re.IGNORECASE)),
    ("Collision Control", re.compile(r"\bcollision\s+control\b", re.IGNORECASE)),
    ("Radar & Sensors", re.compile(r"\bradar\b.*\bsensors?\b", re.IGNORECASE)),
    ("CAN-to-Ethernet", re.compile(r"\bcan\s+(?:messages?\s+)?to\s+ethernet\b", re.IGNORECASE)),
]
_PROJECT_DOMAIN_RULES: List[Tuple[str, re.Pattern]] = [
    ("ADAS Testing", re.compile(r"\b(?:adas|tsr|traffic\s+sign\s+recognition|rvc|rear[\s\-]?view\s+camera|collision\s+control|radar)\b", re.IGNORECASE)),
    ("Infotainment Testing", re.compile(r"\b(?:infotainment|bluetooth|android\s+auto|carplay|navigation|fm/am|avrcp|a2dp)\b", re.IGNORECASE)),
    ("Automotive Embedded", re.compile(r"\b(?:canoe|canalyzer|capl|autosar|uds|dtc|did|ecu|hil\s+bench|iso\s*26262|j1939)\b", re.IGNORECASE)),
    ("AI / Machine Learning", re.compile(r"\b(?:machine\s+learning|deep\s+learning|tf-idf|classifier|llm|rag|nlp|pytorch|tensorflow|scikit-learn|yolo|opencv|neural)\b", re.IGNORECASE)),
    ("Data & Analytics", re.compile(r"\b(?:dashboard|power\s*bi|tableau|etl|analytics|data\s+pipeline|warehouse|snowflake|bigquery)\b", re.IGNORECASE)),
    ("Cloud & DevOps", re.compile(r"\b(?:kubernetes|docker|terraform|ci/cd|jenkins|aws|azure|gcp|helm|ansible)\b", re.IGNORECASE)),
    ("Mobile App", re.compile(r"\b(?:flutter|react\s+native|ios|android\s+app|kotlin|swiftui)\b", re.IGNORECASE)),
    ("Full-Stack Web", re.compile(r"\b(?:react|next\.js|angular|vue|django|node\.js|e[\s\-]?commerce|portfolio|website|web\s+app)\b", re.IGNORECASE)),
    ("Backend API", re.compile(r"\b(?:rest\s*api|fastapi|flask|spring\s+boot|graphql|microservices?|checkout\s+api)\b", re.IGNORECASE)),
    ("QA & Testing", re.compile(r"\b(?:testing|test\s+case|defect|jira|selenium|pytest|appium|regression|qa)\b", re.IGNORECASE)),
    ("IoT / Hardware", re.compile(r"\b(?:arduino|esp32|raspberry\s+pi|iot|sensor|pcb|fpga|verilog|stm32)\b", re.IGNORECASE)),
    ("Cybersecurity", re.compile(r"\b(?:security|penetration|owasp|siem|vulnerability|firewall|encryption)\b", re.IGNORECASE)),
]


def _infer_project_domain(title: str, body: str) -> str:
    combined = f"{title} {body}"
    for label, pat in _PROJECT_DOMAIN_RULES:
        if pat.search(combined):
            return label
    return "Software / Engineering"


def _extract_project_skills(full_text: str) -> List[str]:
    """Extract strictly verified skills/technologies mentioned inside THIS project's text only."""
    tech = extract_canonical_tech_skills(full_text)
    # Remove bare ML 'Regression' if project only mentions 'Regression Testing' or 'retesting'
    tech_low = {s.lower() for s in tech}
    if "regression" in tech_low and ("retesting" in tech_low or "regression testing" in tech_low):
        tech = [s for s in tech if s.lower() != "regression"]
        tech_low.discard("regression")
    # Remove bare 'Android' if only 'Android Auto' is present
    if "android" in tech_low and "android auto" in tech_low and not re.search(r"\bandroid\s+(?:app|sdk|studio|dev)", full_text, re.IGNORECASE):
        tech = [s for s in tech if s.lower() != "android"]
        tech_low.discard("android")
    # Remove duplicate 'GAP' false matches only if paired with Bluetooth profiles or keep clean
    for label, pat in _PROJECT_EXTRA_TAGS:
        if label.lower() not in tech_low and pat.search(full_text):
            tech.append(label)
            tech_low.add(label.lower())
    return tech[:22]


def _unwrap_project_bullets(lines: List[str]) -> List[str]:
    """Join PDF-wrapped bullet lines into complete readable sentences."""
    bullets: List[str] = []
    for raw_ln in lines:
        stripped = raw_ln.strip()
        if not stripped:
            continue
        if _BULLET_LINE_RE.match(raw_ln):
            body = _BULLET_LINE_RE.sub("", raw_ln).strip()
            if body:
                bullets.append(re.sub(r"\s+", " ", body))
        elif bullets and not _PROJECT_META_LINE_RE.match(stripped):
            # Continuation line of previous PDF-wrapped bullet
            bullets[-1] = f"{bullets[-1]} {re.sub(r'\\s+', ' ', stripped)}"
        else:
            bullets.append(re.sub(r"\s+", " ", stripped))
    return bullets


def _parse_project_header(raw_header: str) -> Dict[str, str]:
    """Split a raw project heading into clean title, duration, client, and inline description."""
    text = re.sub(r"\s+", " ", raw_header).strip(" \t•▪▸►-*")
    text = _NUMBERED_PREFIX_RE.sub("", text).strip()
    text = re.sub(r"^\d{1,2}\s*[:\-–—]\s*", "", text).strip()

    duration = ""
    dm = _PROJECT_DURATION_RE.search(text)
    if dm:
        duration = dm.group(1).strip()
        text = (text[:dm.start()] + text[dm.end():]).strip()

    client = ""
    cm = _PROJECT_CLIENT_RE.search(text)
    if cm:
        client = cm.group(1).strip(" |•;-")
        text = re.sub(r"\|\s*(?:client|company|organization|org)\s*:\s*[^|\n]+", "", text, flags=re.IGNORECASE).strip()
        text = re.sub(r"\b(?:client|company|organization|org)\s*:\s*[^|\n]+", "", text, flags=re.IGNORECASE).strip()

    inline_desc = ""
    parts = re.split(r"\s+[—–-]\s+|\s*:\s+", text, maxsplit=1)
    if len(parts) == 2 and parts[0].strip() and _ACTION_VERB_START_RE.search(parts[1].strip()):
        text = parts[0].strip()
        inline_desc = parts[1].strip()

    title = re.sub(r"\s*\|\s*$", "", text).strip(" |,-–—:.;")
    if len(title) > 110:
        title = title[:107].rstrip() + "..."

    meta_parts = [title]
    if duration:
        meta_parts.append(f"({duration})")
    title_display = " ".join(meta_parts)
    if client:
        title_display = f"{title_display} | Client: {client}"

    return {
        "title": title,
        "duration": duration,
        "client": client,
        "inline_desc": inline_desc,
        "title_display": title_display,
    }


def extract_structured_projects(text: str) -> List[Dict[str, Any]]:
    """Extract rich structured project cards (title, duration, client, domain, summary, highlights, skills, metrics)."""
    if not text:
        return []
    raw_lines = [_normalize_extracted_text(ln).rstrip() for ln in text.splitlines()]
    entries: List[Tuple[str, List[str]]] = []
    seen_titles: Set[str] = set()

    def _start_entry(header_text: str) -> None:
        parsed = _parse_project_header(header_text)
        t = parsed["title"]
        if not t or len(t) < 3:
            return
        if _PROJECT_META_LINE_RE.match(t) or _PROJECTS_STOP_HEADER_RE.match(t):
            return
        low = t.lower()
        if low in seen_titles or low in {"none", "n/a", "nil", "declaration", "projects", "project"}:
            return
        if _ACTION_VERB_START_RE.match(t) and "|" not in header_text and ":" not in header_text:
            return
        initial_body = [parsed["inline_desc"]] if parsed["inline_desc"] else []
        entries.append((header_text, initial_body))
        seen_titles.add(low)

    in_projects = False
    for raw_ln in raw_lines:
        line = raw_ln.strip()
        if not line:
            continue
        hdr_match = _PROJECTS_HEADER_RE.match(line)
        if hdr_match and not _PROJECT_LABELED_RE.match(line):
            trailing = (hdr_match.group(1) or "").strip()
            if not trailing or line.rstrip().endswith(":") or ":" in line:
                in_projects = True
                if trailing and ":" in line:
                    for item in re.split(r"[,;|]+", trailing):
                        if item.strip():
                            _start_entry(item)
                continue
        if in_projects and _PROJECTS_STOP_HEADER_RE.match(line):
            in_projects = False
            continue
        if not in_projects:
            continue

        # Rule A: Explicit "Project 1: ..." / "Project - 1: ..." / "Project Title: ..."
        labeled = _PROJECT_LABELED_RE.match(line)
        if labeled:
            _start_entry(labeled.group(1))
            continue

        # Check metadata lines like "Description: ..." or "Client: ..."
        if _PROJECT_META_LINE_RE.match(line):
            if entries:
                entries[-1][1].append(raw_ln)
            continue

        # Rule B: Bulleted line
        is_bullet = bool(_BULLET_LINE_RE.match(raw_ln))
        if is_bullet:
            body = _BULLET_LINE_RE.sub("", raw_ln).strip()
            if _PROJECT_META_LINE_RE.match(body):
                if entries:
                    entries[-1][1].append(body)
                continue
            sep_parts = re.split(r"\s+[—–-]\s+|\s*:\s+", body, maxsplit=1)
            if len(sep_parts) == 2 and _ACTION_VERB_START_RE.search(sep_parts[1].strip()) and 3 <= len(sep_parts[0].strip()) <= 85:
                _start_entry(body)
            elif entries:
                entries[-1][1].append(raw_ln)
            continue

        # Rule C: Numbered project line like "1. SmartHire (Python, Streamlit)"
        if _NUMBERED_PREFIX_RE.match(line):
            _start_entry(line)
            continue

        # Check if this is a wrapped continuation of a bullet inside the active project
        prev_body_open = bool(
            entries
            and entries[-1][1]
            and not entries[-1][1][-1].rstrip().endswith((".", "!", "?"))
        )
        if entries and entries[-1][1] and (
            prev_body_open
            or line[0].islower()
            or (line.endswith(".") and not re.search(r"[|—–:]", line))
            or (len(line.split()) > 10 and not re.search(r"[|—–]", line))
        ):
            entries[-1][1].append(raw_ln)
            continue

        # Rule D: Standalone project heading line
        sep_parts = re.split(r"\s+[—–-]\s+|\s*:\s+", line, maxsplit=1)
        has_inline_desc = len(sep_parts) == 2 and bool(_ACTION_VERB_START_RE.search(sep_parts[1].strip()))
        is_concise_title = len(line.split()) <= 8 and not _ACTION_VERB_START_RE.match(line)
        if line[0].isupper() and 4 <= len(line) <= 220:
            if has_inline_desc or any(sep in line for sep in ("|", "—", "–", ":")) or (is_concise_title and not line.endswith(",")):
                _start_entry(line)
                continue

        if entries:
            entries[-1][1].append(raw_ln)

    # Fallback 1: scan entire resume for explicit labeled project lines
    if not entries:
        for raw_ln in raw_lines:
            labeled = _PROJECT_LABELED_RE.match(raw_ln.strip())
            if labeled:
                _start_entry(labeled.group(1))

    # Fallback 2: single-line PDF extraction where "PROJECTS Project 1: ..." appears inline
    if not entries:
        flat = re.sub(r"\s+", " ", _normalize_extracted_text(text))
        for m in re.finditer(
            r"\b(?:(?:major|mini|capstone|final\s+year)\s+)?project\s*(?:#?\d{1,2})?\s*[:\-–—]\s*([^•;\n]{4,120}?)(?=\s+(?:project\s*(?:#?\d{1,2})?\s*[:\-–—]|declaration\b|education\b|skills\b|experience\b|verified\b|performed\b|developed\b|built\b|designed\b|$))",
            flat,
            re.IGNORECASE,
        ):
            _start_entry(m.group(1))

    structured: List[Dict[str, Any]] = []
    for raw_hdr, body_lines in entries[:12]:
        meta = _parse_project_header(raw_hdr)
        highlights = _unwrap_project_bullets(body_lines)
        # Pull Duration / Client / Description from body metadata lines if absent from header
        clean_highlights: List[str] = []
        desc_override = ""
        for h in highlights:
            cm_body = re.match(r"^(?:client|company|organization|org)\s*:\s*(.+)$", h, re.IGNORECASE)
            dm_body = re.match(r"^duration\s*:\s*(.+)$", h, re.IGNORECASE)
            desc_body = re.match(r"^(?:project\s+)?(?:description|overview|summary)\s*:\s*(.+)$", h, re.IGNORECASE)
            if cm_body and not meta["client"]:
                meta["client"] = cm_body.group(1).strip()
            elif dm_body and not meta["duration"]:
                meta["duration"] = dm_body.group(1).strip()
            elif desc_body:
                desc_override = desc_body.group(1).strip()
            elif not re.match(r"^(?:tech\s*stack|technologies|tools(?:\s+used)?)\s*:", h, re.IGNORECASE):
                clean_highlights.append(h)

        body_text = " ".join([desc_override] + highlights)
        full_proj_text = f"{raw_hdr} {body_text}"
        domain = _infer_project_domain(meta["title"], body_text)
        skills = _extract_project_skills(full_proj_text)
        metrics = list(dict.fromkeys(m.strip() for m in _PROJECT_METRIC_RE.findall(full_proj_text)))[:5]
        summary = desc_override or (clean_highlights[0] if clean_highlights else f"{domain} project: {meta['title']}")
        if len(summary) > 190:
            summary = summary[:187].rstrip() + "..."

        structured.append({
            "title": meta["title"],
            "title_display": meta["title_display"],
            "duration": meta["duration"],
            "client": meta["client"],
            "domain": domain,
            "summary": summary,
            "highlights": clean_highlights[:12],
            "responsibility_count": len(clean_highlights),
            "skills": skills,
            "metrics": metrics,
        })

    return structured


def extract_projects(text: str) -> List[str]:
    """Extract concise, deduplicated project title strings from any resume/CV format."""
    return [p["title_display"] for p in extract_structured_projects(text)]


def parse_resume_profile(text: str) -> Dict[str, Any]:  # Define structured resume profile aggregator.
    """Extract structured resume profile (candidate identity, skills, projects, experience, education, stats)."""
    details = extract_candidate_details(text)  # Extract candidate name, mobile number, and email.
    tech_skills, soft_skills = extract_skills(text)  # Extract technical and soft skill lists.
    project_details = extract_structured_projects(text)  # Extract rich structured project cards.
    projects = [p["title_display"] for p in project_details]  # Concise backwards-compatible project title list.
    years_exp = extract_years_of_experience(text)  # Estimate total years of experience.
    edu_level, edu_label = extract_education_level(text)  # Detect highest ordinal education level and label.
    word_count = len(re.findall(r"\b\w+\b", text or ""))  # Count alphanumeric words in raw text.
    return {  # Return structured profile dictionary.
        "candidate_name": details["candidate_name"],  # Extracted candidate name (empty if absent).
        "mobile_number": details["mobile_number"],  # Extracted mobile/phone number (empty if absent).
        "email": details["email"],  # Extracted email address (empty if absent).
        "technical_skills": tech_skills,  # List of detected technical/domain skills.
        "soft_skills": soft_skills,  # List of detected soft skills.
        "projects": projects,  # List of concise project titles.
        "project_details": project_details,  # Structured project cards (title, duration, client, domain, summary, highlights, skills, metrics).
        "all_skills": tech_skills + [s for s in soft_skills if s not in tech_skills],  # Deduplicated combined skill list.
        "years_experience": years_exp,  # Estimated years of experience.
        "education_level": edu_level,  # Ordinal education level (0-4).
        "education_label": edu_label,  # Human-readable degree category label.
        "word_count": word_count,  # Total word count of the resume text.
    }


def _detect_section_positions(raw: str) -> Dict[str, int]:  # Locate character offsets of standard resume/CV headings.
    """Detect resume/CV section headings, including bulleted or column-merged headings."""
    section_positions: Dict[str, int] = {}  # Map canonical section name to its first character offset.
    for sec_name, sec_re in _SECTION_PATTERNS:  # Scan for standalone line-anchored section headings.
        m = sec_re.search(raw)  # Search raw text for the section heading regex.
        if m:  # Record starting offset when found.
            section_positions[sec_name] = m.start()  # Save heading position.

    # Inline fallback when multi-column PDF extraction merges sections onto one line
    inline_patterns = {  # Map section names to uppercase inline heading fallback regexes.
        "Summary / Objective": r"(?:^|\s{2,}|\|\s*)(?:PROFESSIONAL\s+SUMMARY|CAREER\s+OBJECTIVE|EXECUTIVE\s+SUMMARY|SUMMARY|PROFILE|OBJECTIVE)\b[:\-]?",  # Inline summary headings.
        "Education": r"(?:^|\s{2,}|\|\s*)(?:EDUCATION(?:AL)?(?:\s+QUALIFICATIONS?)?|ACADEMIC\s+QUALIFICATIONS?)\b[:\-]?",  # Inline education headings.
        "Skills": r"(?:^|\s{2,}|\|\s*)(?:TECHNICAL\s+SKILLS|CORE\s+(?:SKILLS|COMPETENCIES)|TECH\s+STACK|SKILLS)\b[:\-]?",  # Inline skills headings.
        "Experience / Projects": r"(?:^|\s{2,}|\|\s*)(?:(?:WORK|PROFESSIONAL)\s+EXPERIENCE|WORK\s+HISTORY|EXPERIENCE|PROJECTS)\b[:\-]?",  # Inline experience/project headings.
    }
    for sec_name, pat in inline_patterns.items():  # Try inline fallback for any section not yet detected.
        if sec_name not in section_positions:  # Avoid overwriting already-found line-anchored positions.
            m = re.search(pat, raw)  # Search case-sensitively for uppercase inline heading.
            if m:  # Record position if inline heading matched.
                section_positions[sec_name] = m.start()  # Save fallback heading offset.
    return section_positions  # Return dictionary of detected section names and offsets.


def validate_resume_document(text: str, filename: str = "") -> Dict[str, Any]:  # Define validator classifying Resume, CV, or Non-Resume documents.
    """Validate whether an uploaded/pasted document is a Resume, CV, or Non-Resume."""
    raw = (text or "").strip()  # Normalize None to empty string and trim whitespace.
    words = re.findall(r"\b\w+\b", raw)  # Tokenize text into alphanumeric words.
    word_count = len(words)  # Count total words in document.

    if not raw:  # Immediately fail empty or unreadable documents.
        return {  # Return structured rejection payload for empty text.
            "is_resume": False,  # Flag document as not a resume.
            "document_format": "Non-Resume",  # Classify format as Non-Resume.
            "confidence_pct": 0.0,  # Zero confidence score.
            "document_type_guess": "Empty or Unreadable Document",  # Explain empty/unreadable state.
            "flow_status": "Not a Resume",  # Set flow status to Not a Resume.
            "flow_score_pct": 0.0,  # Zero structural flow score.
            "detected_sections": [],  # No sections detected.
            "flow_checks": [  # Report failed readability check.
                {"stage": "1. Readable Document Content", "status": "Failed", "detail": "No readable text found"},  # Single failed stage entry.
            ],
            "mistakes": [  # Provide actionable error message referencing filename if given.
                f"No readable text could be extracted{f' from {filename}' if filename else ''}. "  # First half of error string.
                "The file may be empty, corrupted, or a scanned image without embedded text."  # Second half explaining possible causes.
            ],
            "warnings": [],  # No separate warnings list entries.
            "word_count": 0,  # Report zero words.
        }

    # Check if text is mostly non-alphabetic / garbled symbols
    alpha_chars = sum(1 for ch in raw if ch.isalpha())  # Count alphabetic characters in raw text.
    alpha_ratio = alpha_chars / max(len(raw), 1)  # Compute fraction of alphabetic characters, avoiding division by zero.
    if word_count < 15 or alpha_ratio < 0.35:  # Reject very short or symbol-heavy garbled inputs.
        mistakes = []  # Collect specific failure reasons.
        if word_count < 15:  # Add short-document error when under 15 words.
            mistakes.append(  # Append minimum-length explanation.
                f"Document is far too short ({word_count} words) to be a resume or CV. "  # Word count diagnostic.
                "A valid resume/CV should include Summary/Objective, Skills, Education, and Experience/Projects."  # Required section reminder.
            )
        if alpha_ratio < 0.35:  # Add encoding/symbol error when alphabetic ratio is low.
            mistakes.append("Text contains excessive symbols/numbers or garbled encoding rather than readable CV sentences.")  # Garbled text explanation.
        return {  # Return structured rejection payload.
            "is_resume": False,  # Flag as non-resume.
            "document_format": "Non-Resume",  # Set format label.
            "confidence_pct": 5.0,  # Very low confidence score.
            "document_type_guess": "Insufficient / Non-Resume Text",  # Describe document guess.
            "flow_status": "Not a Resume",  # Set flow status.
            "flow_score_pct": 0.0,  # Zero flow score.
            "detected_sections": [],  # No sections detected.
            "flow_checks": [  # Report failed readability check with stats.
                {"stage": "1. Readable Document Content", "status": "Failed", "detail": f"{word_count} words, {alpha_ratio:.0%} text"},  # Readability metrics detail.
            ],
            "mistakes": mistakes,  # Return collected error messages.
            "warnings": [],  # No separate warnings.
            "word_count": word_count,  # Include measured word count.
        }

    section_positions = _detect_section_positions(raw)  # Locate standard resume section headings.
    has_cv_header = bool(_CV_HEADER_RE.search(raw))  # Check for explicit 'Curriculum Vitae' / 'CV' header.
    has_cv_academic = bool(_CV_ACADEMIC_SECTIONS_RE.search(raw))  # Check for academic CV section headings.

    # Inline section cues (for compact resumes without standalone line headings)
    has_email = bool(extract_email(raw))  # Check presence of an email address.
    has_phone = bool(extract_mobile_number(raw))  # Check presence of a valid phone number.
    has_profile_link = bool(_PROFILE_LINK_RE.search(raw))  # Check presence of LinkedIn/GitHub/portfolio link.
    has_contact = has_email or has_phone or has_profile_link  # True if any contact indicator is present.

    tech_skills, soft_skills = extract_skills(raw)  # Extract technical and soft skills from raw text.
    total_skills = len(tech_skills) + len(soft_skills)  # Compute combined count of recognized skills.
    edu_level, edu_label = extract_education_level(raw)  # Detect highest education level and label.
    years_exp = extract_years_of_experience(raw)  # Estimate years of experience.

    has_summary_cue = "Summary / Objective" in section_positions or bool(  # True if Summary heading or opening career-intent wording exists.
        re.search(r"\b(seeking\s+(?:a|an)\b|career\s+objective|years?\+?\s+(?:of\s+)?experience|final[\s\-]year)\b", raw, re.IGNORECASE)  # Inline summary cues.
    )
    has_skills_cue = "Skills" in section_positions or total_skills >= 3 or bool(  # True if Skills heading, 3+ skills, or inline 'skills:' label exists.
        re.search(r"\b(?:technical\s+)?skills\s*:", raw, re.IGNORECASE)  # Inline skills label cue.
    )
    has_exp_or_proj_cue = "Experience / Projects" in section_positions or has_cv_academic or bool(  # True if Experience/Projects heading, academic sections, or cues exist.
        re.search(r"\b(internship|intern\b|projects?|built\s+a|developed\s+a|work\s+experience|work\s+history)\b", raw, re.IGNORECASE)  # Inline experience/project cues.
    )
    has_edu_cue = "Education" in section_positions or edu_level > 0 or bool(  # True if Education heading, degree level, or school keywords exist.
        re.search(r"\b(university|college|institute|cgpa|gpa|coursework)\b", raw, re.IGNORECASE)  # Inline education cues.
    )

    # Check non-resume document patterns
    non_resume_matches: List[Tuple[str, List[str]]] = []  # Collect (non-resume label, unique indicator hits) pairs.
    for doc_label, nr_re in _NON_RESUME_RULES:  # Evaluate each non-resume indicator rule.
        # Academic CVs legitimately include "et al." / "doi:" in their Publications section
        if doc_label == "Academic Paper / Book Excerpt" and (has_cv_header or has_cv_academic or len(section_positions) >= 2):  # Skip academic-paper rule for likely CVs/resumes.
            continue  # Do not penalize legitimate CV publications.
        hits = nr_re.findall(raw)  # Search for non-resume phrases.
        if hits:  # Record rule label and up to 4 unique matched indicators.
            unique_hits = list(dict.fromkeys(str(h).strip() for h in hits))[:4]  # Deduplicate while preserving match order and cap at 4.
            non_resume_matches.append((doc_label, unique_hits))  # Append matched non-resume rule.

    # Source-code density check (many braces/semicolons/code keywords without resume headers)
    code_hits = len(re.findall(r"\b(?:def\s+\w+|class\s+\w+|import\s+\w+|function\s+\w+|console\.log|#include)\b", raw))  # Count programming syntax keywords.
    if code_hits >= 3 and len(section_positions) < 2:  # Flag text resembling source code without resume structure.
        non_resume_matches.append(("Source Code / Script", ["code definitions/imports"]))  # Add source-code non-resume match.

    # Compute deterministic resume confidence score
    score = 0  # Initialize heuristic confidence score.
    if has_contact:  # Reward contact details presence.
        score += 2  # Add 2 points for contact info.
    if len(section_positions) >= 2:  # Reward multiple standard headings.
        score += 3  # Add 3 points for 2+ headings.
    elif len(section_positions) == 1:  # Give smaller reward for a single heading.
        score += 1  # Add 1 point for 1 heading.
    if has_cv_header or has_cv_academic:  # Reward explicit CV or academic section cues.
        score += 2  # Add 2 points for CV markers.
    if has_summary_cue:  # Reward summary/objective cue.
        score += 1  # Add 1 point for summary cue.
    if has_edu_cue:  # Reward education details.
        score += 2  # Add 2 points for education cue.
    if has_exp_or_proj_cue:  # Reward experience/project details.
        score += 2  # Add 2 points for experience/project cue.
    if total_skills >= 3:  # Reward 3 or more recognized skills.
        score += 2  # Add 2 points for rich skills list.
    elif total_skills >= 1:  # Give smaller reward for 1-2 skills.
        score += 1  # Add 1 point for sparse skills list.

    strong_non_resume_labels = {  # Set of document classes that strongly contradict being a resume.
        "Job Description / Posting",  # Job ad label.
        "Cover Letter",  # Cover letter label.
        "Certificate / Award",  # Certificate label.
        "Offer / Appointment Letter",  # Offer letter label.
        "Invoice / Receipt",  # Invoice label.
        "Bank / Financial Statement",  # Bank statement label.
        "Exam / Question Paper",  # Exam paper label.
    }
    has_strong_non_resume = any(lbl in strong_non_resume_labels for lbl, _ in non_resume_matches)  # True if any strong non-resume rule matched.
    non_resume_hit_count = sum(len(h) for _, h in non_resume_matches)  # Sum unique indicator hits across matched non-resume rules.

    if has_strong_non_resume and not has_cv_header:  # Heavily penalize strong non-resume hits unless explicitly titled CV.
        score -= min(8, non_resume_hit_count * 3)  # Subtract 3 points per hit, capped at 8.
    elif non_resume_matches and len(section_positions) < 2:  # Moderately penalize weaker non-resume hits lacking resume headings.
        score -= min(6, non_resume_hit_count * 2)  # Subtract 2 points per hit, capped at 6.

    is_resume = (  # Decide final boolean resume classification combining score and veto rules.
        score >= 4  # Require minimum composite score of 4.
        and not (has_strong_non_resume and not has_cv_header and non_resume_hit_count >= 2)  # Reject documents with 2+ strong non-resume hits.
        and not (non_resume_matches and len(section_positions) < 2 and non_resume_hit_count >= 2)  # Reject weak non-resume hits lacking structure.
    )
    confidence_pct = round(max(0.0, min(100.0, (score / 11.0) * 100.0)), 1)  # Scale score relative to 11, clamp to [0, 100], round to 1 decimal.

    # Verify ordered resume section flow
    ordered_detected = [  # List detected section names in order of appearance.
        name for name, _ in sorted(section_positions.items(), key=lambda kv: kv[1])  # Sort headings by character offset ascending.
    ]
    order_issues: List[str] = []  # Track section ordering warnings.
    if "Summary / Objective" in section_positions:  # Check whether Summary/Objective appears near the top.
        sum_pos = section_positions["Summary / Objective"]  # Character offset of Summary heading.
        later_body = [  # Find core body sections appearing before Summary/Objective.
            (k, v) for k, v in section_positions.items()  # Iterate through detected sections.
            if k in {"Education", "Skills", "Experience / Projects"} and v < sum_pos  # Filter body sections located earlier.
        ]
        if later_body:  # Record flow issue if body sections precede Summary.
            order_issues.append(  # Append human-readable ordering message.
                "Summary / Objective appears after " + ", ".join(k for k, _ in later_body) + " instead of near the top."  # Describe misplaced section names.
            )

    if is_resume and not has_contact:  # Set contact status when resume lacks contact info.
        contact_status = "Missing"  # Mark check as Missing.
        contact_detail = "No email, phone, or LinkedIn/GitHub link detected"  # Explain missing contact info.
    elif has_contact:  # Summarize detected contact methods.
        contact_parts = []  # Collect present contact channel labels.
        if has_email:  # Include Email when detected.
            contact_parts.append("Email")  # Add Email label.
        if has_phone:  # Include Phone when detected.
            contact_parts.append("Phone")  # Add Phone label.
        if has_profile_link:  # Include Profile link when detected.
            contact_parts.append("Profile link")  # Add Profile link label.
        contact_status = "Pass"  # Mark contact check as passed.
        contact_detail = ", ".join(contact_parts)  # Join detected channels for display.
    else:  # Non-resume with no contact information.
        contact_status = "Missing"  # Mark check as Missing.
        contact_detail = "No candidate contact details found"  # Explain missing contact details.

    flow_checks = [  # Build 6-stage resume flow audit checklist.
        {"stage": "1. Contact & Identity Header", "status": contact_status, "detail": contact_detail},  # Stage 1: contact header check.
        {
            "stage": "2. Summary / Career Objective",  # Stage 2 label.
            "status": "Pass" if has_summary_cue else "Missing",  # Pass if summary heading or cue found.
            "detail": "Section present" if "Summary / Objective" in section_positions else ("Opening career intent found" if has_summary_cue else "Add an Objective or Summary at the top"),  # Status detail string.
        },
        {
            "stage": "3. Skills Section & Extraction",  # Stage 3 label.
            "status": "Pass" if has_skills_cue else "Missing",  # Pass if skills heading, 3+ skills, or cue found.
            "detail": f"{len(tech_skills)} technical, {len(soft_skills)} soft skill(s) detected" if total_skills else "No recognizable skills found",  # Counts of extracted skills.
        },
        {
            "stage": "4. Experience / Projects Flow",  # Stage 4 label.
            "status": "Pass" if has_exp_or_proj_cue else "Missing",  # Pass if experience/project heading or cue found.
            "detail": "Section present" if "Experience / Projects" in section_positions else ("Project/experience cues found" if has_exp_or_proj_cue else "Add internships, jobs, or hands-on projects"),  # Status detail string.
        },
        {
            "stage": "5. Education & Qualifications",  # Stage 5 label.
            "status": "Pass" if has_edu_cue else "Missing",  # Pass if education heading, degree, or cue found.
            "detail": edu_label if edu_level > 0 else ("Education cues found" if has_edu_cue else "Add degree, institution, and graduation year"),  # Education level or prompt.
        },
        {
            "stage": "6. Logical Section Ordering",  # Stage 6 label.
            "status": "Pass" if (not order_issues and len(section_positions) >= 2) else ("Needs Review" if is_resume else "Failed"),  # Pass with 2+ well-ordered headings.
            "detail": " -> ".join(ordered_detected) if ordered_detected else "No clear section headings detected",  # Render detected heading sequence.
        },
    ]

    passed_stages = sum(1 for c in flow_checks if c["status"] == "Pass")  # Count stages with status 'Pass'.
    flow_score_pct = round((passed_stages / len(flow_checks)) * 100.0, 1)  # Compute percentage of passed flow checks.

    mistakes: List[str] = []  # Initialize blocking issues / feedback list.
    warnings: List[str] = []  # Initialize non-blocking improvement warnings list.

    if not is_resume:  # Populate explicit rejection reasons for non-resume documents.
        doc_format = "Non-Resume"  # Set document format label.
        doc_guess = non_resume_matches[0][0] if non_resume_matches else "Non-Resume Document"  # Choose top non-resume rule as document type guess.
        if non_resume_matches:  # Report every matched non-resume indicator group.
            for nr_label, nr_hits in non_resume_matches:  # Iterate over (label, hits) tuples.
                mistakes.append(  # Append specific non-resume indicator explanation.
                    f"Document contains {nr_label} indicators ({', '.join(nr_hits)}) instead of resume/CV content."  # Detail matched phrases.
                )
        if len(section_positions) == 0:  # Note absence of standard headings.
            mistakes.append(  # Append missing-headings mistake.
                "Missing standard resume/CV headings (Summary/Objective, Skills, Experience/Projects, Education)."  # Expected heading list.
            )
        if not has_contact:  # Note missing contact info.
            mistakes.append("No candidate contact information (email, phone, LinkedIn, or GitHub) found.")  # Missing contact mistake.
        if total_skills == 0:  # Note zero extracted skills.
            mistakes.append("No recognizable technical or professional skills were detected.")  # Missing skills mistake.
        if not has_edu_cue:  # Note missing education cues.
            mistakes.append("No academic degree or education section found.")  # Missing education mistake.
        if not has_exp_or_proj_cue:  # Note missing experience/project cues.
            mistakes.append("No work experience, internship, or project history found.")  # Missing experience mistake.
        flow_status = "Not a Resume"  # Set overall flow status for rejected documents.
    else:  # Classify valid document as Resume vs CV and gather coaching warnings.
        is_cv = (  # Determine whether document fits Curriculum Vitae (CV) criteria.
            has_cv_header  # Explicit CV/Curriculum Vitae title.
            or has_cv_academic  # Contains academic sections like Publications/Grants.
            or edu_level == 4  # Doctorate / PhD candidate.
            or (word_count >= 500 and (years_exp >= 5.0 or len(section_positions) >= 4))  # Long, detailed multi-section career document.
            or "cv" in Path(filename).stem.lower().split("_")  # Filename contains '_cv_' token.
            or "cv" in Path(filename).stem.lower().split("-")  # Filename contains '-cv-' token.
        )
        doc_format = "CV" if is_cv else "Resume"  # Assign short format label.
        doc_guess = "Curriculum Vitae (CV)" if is_cv else "Resume"  # Assign descriptive document type label.

        if not has_contact:  # Warn if contact header is missing.
            warnings.append("Missing contact header: add an email address, phone number, or LinkedIn/GitHub profile.")  # Contact warning.
        if "Summary / Objective" not in section_positions and not has_summary_cue:  # Warn if summary/objective is absent.
            warnings.append("Missing Objective / Summary section at the top of the document.")  # Summary warning.
        if "Skills" not in section_positions:  # Warn if no dedicated Skills heading was detected.
            warnings.append("No dedicated 'Skills' heading detected — group skills under a clear Skills section.")  # Skills heading warning.
        if not has_exp_or_proj_cue:  # Warn if experience or project details are missing.
            warnings.append("No Experience, Internship, or Project section detected.")  # Experience warning.
        if not has_edu_cue:  # Warn if education details are missing.
            warnings.append("No Education / Degree details detected.")  # Education warning.
        for issue in order_issues:  # Surface any detected section ordering issues.
            warnings.append(f"Section flow issue: {issue}")  # Prefix ordering warning.
        has_quantified = bool(re.search(r"\d+\s*(?:%|x\b|users|records|ms\b|hours|days|projects|accuracy|tps\b|rps\b|million|k\b)", raw, re.IGNORECASE))  # Check for numeric impact metrics.
        if not has_quantified:  # Warn when resume lacks measurable achievements.
            warnings.append("No quantified impact metrics found (e.g., %, accuracy, users, time saved).")  # Quantified-metrics warning.
        if word_count < 80:  # Warn if resume text is unusually brief.
            warnings.append(f"Document is quite brief ({word_count} words); expand project outcomes and responsibilities.")  # Brevity warning.
        elif not is_cv and word_count > 1200:  # Warn if a non-CV resume exceeds typical concise length.
            warnings.append(f"Resume is very long ({word_count} words); keep a resume concise (1–2 pages) or format as a full CV.")  # Length warning.
        mistakes = list(warnings)  # Mirror warnings into mistakes list for uniform UI consumption.
        flow_status = "Well-Structured" if (passed_stages >= 5 and not order_issues) else "Needs Flow Improvements"  # Set overall flow status rating.

    return {  # Return full validation report dictionary.
        "is_resume": is_resume,  # Boolean indicating valid Resume/CV acceptance.
        "document_format": doc_format,  # Classified format: 'Resume', 'CV', or 'Non-Resume'.
        "confidence_pct": confidence_pct,  # Resume confidence percentage (0-100).
        "document_type_guess": doc_guess,  # Human-readable detected document type.
        "flow_status": flow_status,  # Overall flow evaluation label.
        "flow_score_pct": flow_score_pct,  # Percentage of flow stages passed.
        "detected_sections": ordered_detected,  # Headings ordered by appearance in document.
        "flow_checks": flow_checks,  # Per-stage flow checklist entries.
        "mistakes": mistakes,  # Rejection reasons or improvement items.
        "warnings": warnings,  # Non-blocking resume coaching warnings.
        "word_count": word_count,  # Total extracted word count.
    }
