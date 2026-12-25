"""NLP preprocessing, skill extraction, and candidate metadata parser.

Fairness note:
    Protected personal characteristics (e.g., gender, age, date of birth,
    marital status, nationality, religion, race, ethnicity, pronouns) are
    explicitly stripped before generating `cleaned_text` for TF-IDF scoring
    so that ranking depends exclusively on job-relevant qualifications.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

# ---------------------------------------------------------------------------
# Comprehensive, categorized skill taxonomy (canonical name -> alias list)
# ---------------------------------------------------------------------------
SKILL_CATEGORIES: dict[str, dict[str, list[str]]] = {
    "Programming Languages": {
        "Python": ["python", "python3"],
        "Java": ["java"],
        "JavaScript": ["javascript", "es6", "ecmascript"],
        "TypeScript": ["typescript"],
        "C++": ["c++", "cpp"],
        "C#": ["c#", "csharp", "c-sharp"],
        "C": ["c"],  # Handled with strict case-sensitive rule
        "Go": ["golang", "go"],  # Handled with strict rule
        "Rust": ["rust", "rustlang"],
        "Ruby": ["ruby"],
        "PHP": ["php"],
        "Swift": ["swift"],
        "Kotlin": ["kotlin"],
        "Scala": ["scala"],
        "R": ["r", "r programming", "r language", "rstudio"],  # Handled with strict rule
        "MATLAB": ["matlab"],
        "Bash": ["bash", "shell scripting", "shell script"],
        "PowerShell": ["powershell"],
        "SQL": ["sql", "pl/sql", "tsql", "t-sql"],
        "HTML": ["html", "html5"],
        "CSS": ["css", "css3"],
    },
    "Web & Frontend": {
        "Bootstrap": ["bootstrap", "bootstrap 5", "bootstrap5"],
        "Tailwind CSS": ["tailwind", "tailwind css", "tailwindcss"],
        "React": ["react", "react.js", "reactjs"],
        "Angular": ["angular", "angularjs"],
        "Vue.js": ["vue.js", "vuejs", "vue"],
        "Next.js": ["next.js", "nextjs"],
        "Svelte": ["svelte", "sveltekit"],
        "jQuery": ["jquery"],
        "Redux": ["redux", "redux toolkit"],
        "Sass": ["sass", "scss"],
        "Chart.js": ["chart.js", "chartjs"],
        "D3.js": ["d3.js", "d3js"],
        "WebSockets": ["websockets", "websocket", "socket.io"],
        "Responsive Design": ["responsive design", "responsive web design"],
        "Webpack": ["webpack"],
        "Vite": ["vite"],
        "UI/UX": ["ui/ux", "ui ux", "user experience", "user interface"],
        "Figma": ["figma"],
    },
    "Backend & APIs": {
        "Flask": ["flask"],
        "Django": ["django", "django rest framework", "drf"],
        "FastAPI": ["fastapi", "fast api"],
        "Node.js": ["node.js", "nodejs", "node js"],
        "Express.js": ["express.js", "expressjs"],
        "Spring Boot": ["spring boot", "springboot"],
        "Spring": ["spring framework", "spring mvc"],
        ".NET": [".net", "dotnet", ".net core"],
        "ASP.NET": ["asp.net", "asp.net core"],
        "Ruby on Rails": ["ruby on rails", "rails"],
        "Laravel": ["laravel"],
        "GraphQL": ["graphql"],
        "REST API": ["rest api", "rest apis", "restful api", "restful apis", "restful", "rest services"],
        "gRPC": ["grpc"],
        "Microservices": ["microservices", "microservice architecture"],
        "Celery": ["celery"],
        "SQLAlchemy": ["sqlalchemy"],
        "OAuth": ["oauth", "oauth2", "oauth 2.0"],
        "JWT": ["jwt", "json web token", "json web tokens"],
        "OpenAPI": ["openapi", "swagger"],
    },
    "AI, ML & Data Science": {
        "Machine Learning": ["machine learning"],
        "Deep Learning": ["deep learning"],
        "NLP": ["nlp", "natural language processing"],
        "Computer Vision": ["computer vision"],
        "Scikit-learn": ["scikit-learn", "scikit learn", "sklearn"],
        "TensorFlow": ["tensorflow", "tensor flow"],
        "PyTorch": ["pytorch", "torch"],
        "Keras": ["keras"],
        "XGBoost": ["xgboost"],
        "LightGBM": ["lightgbm"],
        "CatBoost": ["catboost"],
        "Pandas": ["pandas"],
        "NumPy": ["numpy"],
        "SciPy": ["scipy"],
        "Matplotlib": ["matplotlib"],
        "Seaborn": ["seaborn"],
        "Plotly": ["plotly"],
        "TF-IDF": ["tf-idf", "tfidf", "tf idf"],
        "Cosine Similarity": ["cosine similarity"],
        "Hugging Face": ["hugging face", "huggingface", "transformers"],
        "LLMs": ["llms", "llm", "large language models", "large language model"],
        "LangChain": ["langchain"],
        "RAG": ["retrieval augmented generation", "rag pipeline", "rag"],
        "Prompt Engineering": ["prompt engineering"],
        "OpenCV": ["opencv", "cv2"],
        "NLTK": ["nltk"],
        "spaCy": ["spacy"],
        "PyMuPDF": ["pymupdf", "fitz"],
        "Feature Engineering": ["feature engineering"],
        "Statistical Modeling": ["statistical modeling", "statistical analysis", "statistics"],
        "A/B Testing": ["a/b testing", "ab testing"],
        "Data Visualization": ["data visualization", "data viz"],
        "Data Analysis": ["data analysis", "data analytics"],
        "Data Engineering": ["data engineering", "data pipelines", "data pipeline"],
        "Time Series": ["time series", "forecasting"],
        "Apache Spark": ["apache spark", "spark", "pyspark"],
        "Hadoop": ["hadoop"],
        "Apache Airflow": ["apache airflow", "airflow"],
        "Kafka": ["apache kafka", "kafka"],
        "ETL": ["etl", "elt"],
        "Power BI": ["power bi", "powerbi"],
        "Tableau": ["tableau"],
        "Excel": ["microsoft excel", "excel"],
        "Jupyter": ["jupyter", "jupyter notebook", "jupyterlab"],
        "MLOps": ["mlops"],
        "Streamlit": ["streamlit"],
        "Reinforcement Learning": ["reinforcement learning"],
        "Recommendation Systems": ["recommendation system", "recommendation systems", "recommender systems"],
    },
    "Databases": {
        "PostgreSQL": ["postgresql", "postgres"],
        "MySQL": ["mysql"],
        "SQLite": ["sqlite", "sqlite3"],
        "MongoDB": ["mongodb", "mongo"],
        "Redis": ["redis"],
        "Elasticsearch": ["elasticsearch", "elastic search"],
        "Oracle": ["oracle db", "oracle database", "oracle"],
        "SQL Server": ["sql server", "ms sql", "mssql"],
        "DynamoDB": ["dynamodb", "dynamo db"],
        "Cassandra": ["cassandra"],
        "Firebase": ["firebase", "firestore"],
        "Supabase": ["supabase"],
        "Snowflake": ["snowflake"],
        "BigQuery": ["bigquery", "big query"],
        "Redshift": ["redshift"],
        "Vector Database": ["vector database", "chromadb", "pinecone", "faiss", "weaviate"],
    },
    "Cloud & DevOps": {
        "AWS": ["aws", "amazon web services"],
        "Azure": ["azure", "microsoft azure"],
        "GCP": ["gcp", "google cloud", "google cloud platform"],
        "Docker": ["docker", "dockerfile", "docker compose"],
        "Kubernetes": ["kubernetes", "k8s"],
        "Terraform": ["terraform"],
        "Ansible": ["ansible"],
        "Jenkins": ["jenkins"],
        "GitHub Actions": ["github actions"],
        "GitLab CI": ["gitlab ci", "gitlab ci/cd"],
        "CI/CD": ["ci/cd", "cicd", "continuous integration", "continuous delivery", "continuous deployment"],
        "Linux": ["linux", "ubuntu", "centos", "debian"],
        "Nginx": ["nginx"],
        "Apache": ["apache http", "apache server"],
        "Prometheus": ["prometheus"],
        "Grafana": ["grafana"],
        "Helm": ["helm"],
        "Serverless": ["serverless", "aws lambda", "cloud functions"],
        "CloudFormation": ["cloudformation"],
        "S3": ["aws s3", "amazon s3", "s3 bucket"],
        "EC2": ["aws ec2", "ec2"],
        "RDS": ["aws rds", "rds"],
        "DevOps": ["devops"],
    },
    "Software Engineering & Testing": {
        "Git": ["git"],
        "GitHub": ["github"],
        "GitLab": ["gitlab"],
        "Bitbucket": ["bitbucket"],
        "Agile": ["agile", "agile methodology"],
        "Scrum": ["scrum"],
        "Kanban": ["kanban"],
        "Jira": ["jira"],
        "TDD": ["tdd", "test driven development", "test-driven development"],
        "Unit Testing": ["unit testing", "unit tests"],
        "Pytest": ["pytest"],
        "Selenium": ["selenium"],
        "Playwright": ["playwright"],
        "Cypress": ["cypress"],
        "Jest": ["jest"],
        "Postman": ["postman"],
        "System Design": ["system design"],
        "OOP": ["oop", "object oriented programming", "object-oriented programming"],
        "Data Structures": ["data structures", "dsa"],
        "Algorithms": ["algorithms", "algorithmic"],
        "Design Patterns": ["design patterns"],
        "Web Security": ["owasp", "cybersecurity", "application security", "encryption"],
        "API Design": ["api design", "api development"],
        "Documentation": ["technical documentation", "api documentation"],
    },
    "Mobile": {
        "React Native": ["react native"],
        "Flutter": ["flutter", "dart"],
        "Android": ["android", "android studio"],
        "iOS": ["ios", "xcode"],
        "SwiftUI": ["swiftui"],
    },
    "Core Professional Skills": {
        "Project Management": ["project management"],
        "Stakeholder Management": ["stakeholder management"],
        "Cross-functional Collaboration": ["cross-functional", "collaboration", "teamwork"],
        "Communication": ["communication skills", "communication"],
        "Leadership": ["leadership", "mentoring", "team lead"],
        "Problem Solving": ["problem solving", "problem-solving", "analytical thinking"],
        "Critical Thinking": ["critical thinking"],
        "Product Management": ["product management"],
        "SEO": ["seo", "search engine optimization"],
    },
}

# Flatten canonical lookup maps
SKILL_TO_CATEGORY: dict[str, str] = {}
CANONICAL_LOWER_MAP: dict[str, str] = {}
ALIAS_TO_CANONICAL: dict[str, str] = {}

for _category, _skills in SKILL_CATEGORIES.items():
    for _canonical, _aliases in _skills.items():
        SKILL_TO_CATEGORY[_canonical] = _category
        CANONICAL_LOWER_MAP[_canonical.lower()] = _canonical
        ALIAS_TO_CANONICAL[_canonical.lower()] = _canonical
        for _alias in _aliases:
            ALIAS_TO_CANONICAL[_alias.lower()] = _canonical


def _compile_skill_patterns() -> list[tuple[str, re.Pattern[str]]]:
    """Compile boundary-safe regex patterns for each canonical skill."""
    patterns: list[tuple[str, re.Pattern[str]]] = []

    for _category, skills in SKILL_CATEGORIES.items():
        for canonical, aliases in skills.items():
            # Special disambiguation for single-letter/ambiguous languages
            if canonical == "C":
                pat = re.compile(
                    r"(?<![A-Za-z0-9_+.#])C(?![A-Za-z0-9_+.#])"
                    r"(?=\s*(?:,|/|;|\)|\||\band\b|programming|language|developer|engineer|embedded))",
                )
            elif canonical == "R":
                pat = re.compile(
                    r"(?:(?i:\br\s+(?:programming|language|studio)\b|\brstudio\b)|"
                    r"(?<![A-Za-z0-9_])R(?=\s*(?:,|/|;|\)|\||\band\b|\bPython\b|\bSQL\b|\bSAS\b|\bSPSS\b)))",
                )
            elif canonical == "Go":
                pat = re.compile(
                    r"(?:(?i:\bgolang\b|\bgo\s+(?:programming|language|lang|developer|engineer|backend|services|apis?|microservices)\b)|"
                    r"(?:[,/|;(]\s*)Go(?=\s*[,/|;)]))",
                )
            elif canonical == "C++":
                pat = re.compile(r"(?<![A-Za-z0-9_])(?:c\+\+|cpp)(?![A-Za-z0-9_+])", re.IGNORECASE)
            elif canonical == "C#":
                pat = re.compile(r"(?<![A-Za-z0-9_])(?:c#|csharp|c-sharp)(?![A-Za-z0-9_#])", re.IGNORECASE)
            elif canonical == ".NET":
                pat = re.compile(r"(?<![A-Za-z0-9_])(?:\.net(?:\s+core)?|dotnet)(?![A-Za-z0-9_])", re.IGNORECASE)
            elif canonical == "ASP.NET":
                pat = re.compile(r"(?<![A-Za-z0-9_])asp\.net(?:\s+core)?(?![A-Za-z0-9_])", re.IGNORECASE)
            elif canonical == "CI/CD":
                pat = re.compile(
                    r"(?<![A-Za-z0-9_])(?:ci\s*/\s*cd|cicd|continuous\s+(?:integration|delivery|deployment))(?![A-Za-z0-9_])",
                    re.IGNORECASE,
                )
            else:
                sorted_aliases = sorted(set(aliases), key=len, reverse=True)
                escaped = "|".join(re.escape(a) for a in sorted_aliases)
                pat = re.compile(rf"(?<![A-Za-z0-9_])(?:{escaped})(?![A-Za-z0-9_])", re.IGNORECASE)

            patterns.append((canonical, pat))

    return patterns


SKILL_PATTERNS = _compile_skill_patterns()

# ---------------------------------------------------------------------------
# Technical token normalization so TF-IDF preserves special-character skills
# ---------------------------------------------------------------------------
TECH_TOKEN_REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?<![A-Za-z0-9_])c\+\+(?![A-Za-z0-9_])", re.IGNORECASE), " tok_cpp "),
    (re.compile(r"(?<![A-Za-z0-9_])c#(?![A-Za-z0-9_])", re.IGNORECASE), " tok_csharp "),
    (re.compile(r"(?<![A-Za-z0-9_])asp\.net(?![A-Za-z0-9_])", re.IGNORECASE), " tok_aspnet "),
    (re.compile(r"(?<![A-Za-z0-9_])\.net(?![A-Za-z0-9_])", re.IGNORECASE), " tok_dotnet "),
    (re.compile(r"(?<![A-Za-z0-9_])node\.?js(?![A-Za-z0-9_])", re.IGNORECASE), " tok_nodejs "),
    (re.compile(r"(?<![A-Za-z0-9_])next\.?js(?![A-Za-z0-9_])", re.IGNORECASE), " tok_nextjs "),
    (re.compile(r"(?<![A-Za-z0-9_])vue\.?js(?![A-Za-z0-9_])", re.IGNORECASE), " tok_vuejs "),
    (re.compile(r"(?<![A-Za-z0-9_])react\.?js(?![A-Za-z0-9_])", re.IGNORECASE), " tok_reactjs "),
    (re.compile(r"(?<![A-Za-z0-9_])express\.?js(?![A-Za-z0-9_])", re.IGNORECASE), " tok_expressjs "),
    (re.compile(r"(?<![A-Za-z0-9_])chart\.?js(?![A-Za-z0-9_])", re.IGNORECASE), " tok_chartjs "),
    (re.compile(r"(?<![A-Za-z0-9_])d3\.?js(?![A-Za-z0-9_])", re.IGNORECASE), " tok_d3js "),
    (re.compile(r"(?<![A-Za-z0-9_])ci\s*/\s*cd(?![A-Za-z0-9_])", re.IGNORECASE), " tok_cicd "),
    (re.compile(r"(?<![A-Za-z0-9_])tf-idf(?![A-Za-z0-9_])", re.IGNORECASE), " tok_tfidf "),
    (re.compile(r"(?<![A-Za-z0-9_])scikit-learn(?![A-Za-z0-9_])", re.IGNORECASE), " tok_scikitlearn "),
    (re.compile(r"(?<![A-Za-z0-9_])sklearn(?![A-Za-z0-9_])", re.IGNORECASE), " tok_scikitlearn "),
    (re.compile(r"(?<![A-Za-z0-9_])a/b\s+testing(?![A-Za-z0-9_])", re.IGNORECASE), " tok_abtesting "),
    (re.compile(r"(?<![A-Za-z0-9_])ui/ux(?![A-Za-z0-9_])", re.IGNORECASE), " tok_uiux "),
    (re.compile(r"(?<![A-Za-z0-9_])pl/sql(?![A-Za-z0-9_])", re.IGNORECASE), " tok_plsql "),
]

DISPLAY_TOKEN_MAP: dict[str, str] = {
    "tok_cpp": "C++",
    "tok_csharp": "C#",
    "tok_aspnet": "ASP.NET",
    "tok_dotnet": ".NET",
    "tok_nodejs": "Node.js",
    "tok_nextjs": "Next.js",
    "tok_vuejs": "Vue.js",
    "tok_reactjs": "React.js",
    "tok_expressjs": "Express.js",
    "tok_chartjs": "Chart.js",
    "tok_d3js": "D3.js",
    "tok_cicd": "CI/CD",
    "tok_tfidf": "TF-IDF",
    "tok_scikitlearn": "Scikit-learn",
    "tok_abtesting": "A/B Testing",
    "tok_uiux": "UI/UX",
    "tok_plsql": "PL/SQL",
}

# Protected attribute lines / terms excluded before scoring for bias mitigation
PROTECTED_LINE_PATTERNS = re.compile(
    r"^\s*(?:gender|sex|date\s+of\s+birth|d\.?o\.?b\.?|birth\s*date|age|marital\s+status|"
    r"nationality|citizenship|religion|race|ethnicity|caste|passport|ssn|national\s+id|"
    r"father'?s?\s+name|mother'?s?\s+name|languages?\s+spoken|disability)\s*[:\-].*$",
    re.IGNORECASE | re.MULTILINE,
)

# Built-in English + resume-boilerplate stopwords (avoids external NLTK downloads)
STOP_WORDS: frozenset[str] = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
        "any", "are", "aren", "as", "at", "be", "because", "been", "before", "being",
        "below", "between", "both", "but", "by", "can", "could", "did", "do", "does",
        "doing", "don", "down", "during", "each", "few", "for", "from", "further",
        "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him",
        "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself",
        "just", "me", "more", "most", "my", "myself", "no", "nor", "not", "now", "of",
        "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves", "out",
        "over", "own", "s", "same", "she", "should", "so", "some", "such", "t", "than",
        "that", "the", "their", "theirs", "them", "themselves", "then", "there", "these",
        "they", "this", "those", "through", "to", "too", "under", "until", "up", "very",
        "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom",
        "why", "will", "with", "would", "you", "your", "yours", "yourself", "yourselves",
        # Protected personal / demographic descriptors
        "male", "female", "man", "woman", "mr", "mrs", "ms", "miss", "married", "single",
        "unmarried", "divorced", "gender", "nationality", "religion", "ethnicity", "race",
        "age", "dob", "birth",
        # Generic resume/JD filler words
        "resume", "cv", "curriculum", "vitae", "page", "references", "available", "upon",
        "request", "etc", "also", "using", "used", "use", "work", "worked", "working",
        "plus", "including", "include", "strong", "ability", "able", "must", "well",
        "looking", "seeking", "role", "position", "candidate", "company", "team",
        "years", "year", "months", "month", "present", "current", "responsibilities",
        "responsible", "experience", "experienced", "summary", "objective", "profile",
        "education", "skills", "projects", "project", "contact", "email", "phone",
        "address", "linkedin", "github", "portfolio", "website", "http", "https", "www",
        "com", "org", "net",
    }
)

# Common resume headers/words that should NOT be mistaken for a candidate name
NON_NAME_WORDS: frozenset[str] = frozenset(
    {
        "resume", "cv", "curriculum", "vitae", "profile", "summary", "objective",
        "professional", "software", "engineer", "developer", "data", "scientist",
        "analyst", "manager", "senior", "junior", "full", "stack", "frontend",
        "backend", "devops", "machine", "learning", "contact", "details", "personal",
        "information", "skills", "experience", "education", "projects", "certification",
        "certifications", "achievements", "about", "me", "page", "portfolio", "github",
        "linkedin", "email", "phone", "mobile", "address", "location", "india", "usa",
        "remote", "intern", "specialist", "architect", "consultant", "lead", "designer",
    }
)

EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
URL_REGEX = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
PHONE_REGEX = re.compile(r"(?:\+?\d{1,3}[\s.\-]?)?(?:\(?\d{2,4}\)?[\s.\-]?)?\d{3,5}[\s.\-]?\d{4,6}")


def normalize_unicode(text: str) -> str:
    """Normalize unicode characters, ligatures, bullets, and line endings."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Convert common bullet glyphs into spaces/newlines
    text = re.sub(r"[\u2022\u2023\u25e6\u2043\u2219\u25aa\u25cf\u25cb\uf0b7\u2013\u2014]", " ", text)
    return text


def clean_text_for_nlp(text: str) -> str:
    """Clean and preprocess text for TF-IDF vectorization & cosine similarity.

    Steps:
      1. Normalize unicode and strip line noise.
      2. Remove protected-attribute labeled lines (fairness safeguard).
      3. Remove emails, URLs, and phone numbers so contact info does not bias scoring.
      4. Preserve key technical tokens containing punctuation (C++, C#, .NET, CI/CD, etc.).
      5. Lowercase, strip remaining punctuation/digits, tokenize, and filter stopwords.
    """
    if not text:
        return ""

    cleaned = normalize_unicode(text)
    cleaned = PROTECTED_LINE_PATTERNS.sub(" ", cleaned)
    cleaned = EMAIL_REGEX.sub(" ", cleaned)
    cleaned = URL_REGEX.sub(" ", cleaned)
    cleaned = PHONE_REGEX.sub(" ", cleaned)

    # Preserve special-character tech tokens
    for pattern, token in TECH_TOKEN_REPLACEMENTS:
        cleaned = pattern.sub(token, cleaned)

    cleaned = cleaned.lower()
    # Keep letters, underscores (for tok_*), and spaces
    cleaned = re.sub(r"[^a-z_\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    tokens: list[str] = []
    for tok in cleaned.split():
        if tok in STOP_WORDS:
            continue
        if len(tok) <= 1 and tok not in {"c", "r"}:
            continue
        # Remove isolated leading/trailing underscores
        tok = tok.strip("_")
        if not tok:
            continue
        tokens.append(tok)

    return " ".join(tokens)


def pretty_term(term: str) -> str:
    """Convert normalized TF-IDF tokens back into readable labels."""
    parts = []
    for word in term.split():
        parts.append(DISPLAY_TOKEN_MAP.get(word, word))
    return " ".join(parts)


def extract_skills(text: str, extra_candidates: list[str] | None = None) -> list[str]:
    """Extract canonical technical and professional skills from raw text.

    Args:
        text: Unfiltered raw text (resume or job description).
        extra_candidates: Optional list of custom job-required skills to also check.

    Returns:
        Sorted, deduplicated list of detected canonical skill names.
    """
    if not text:
        return []

    normalized = normalize_unicode(text)
    found: dict[str, str] = {}  # lower -> canonical

    for canonical, pattern in SKILL_PATTERNS:
        if pattern.search(normalized):
            found[canonical.lower()] = canonical

    # Also match any custom skills manually specified in a Job Description
    if extra_candidates:
        for custom in extra_candidates:
            clean_custom = custom.strip()
            if not clean_custom:
                continue
            low = clean_custom.lower()
            if low in found:
                continue
            # Check alias match first
            canonical_alias = ALIAS_TO_CANONICAL.get(low)
            if canonical_alias and canonical_alias.lower() in found:
                found[low] = canonical_alias
                continue
            # Otherwise direct case-insensitive boundary match
            pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(clean_custom)}(?![A-Za-z0-9_])", re.IGNORECASE)
            if pat.search(normalized):
                found[low] = canonical_alias or clean_custom

    return sorted(set(found.values()), key=lambda s: s.lower())


def normalize_skill_list(skills: list[str]) -> list[str]:
    """Deduplicate and canonicalize a list of skill strings."""
    seen: set[str] = set()
    result: list[str] = []
    for raw in skills:
        cleaned = raw.strip()
        if not cleaned:
            continue
        canonical = ALIAS_TO_CANONICAL.get(cleaned.lower(), cleaned)
        key = canonical.lower()
        if key not in seen:
            seen.add(key)
            result.append(canonical)
    return result


def get_skill_category(skill: str) -> str:
    """Return the category name for a canonical skill, or 'Custom'."""
    canonical = ALIAS_TO_CANONICAL.get(skill.lower(), skill)
    return SKILL_TO_CATEGORY.get(canonical, "Custom")


def extract_email(text: str) -> str:
    """Extract the primary email address from resume text."""
    if not text:
        return "Not detected"
    matches = EMAIL_REGEX.findall(normalize_unicode(text))
    if not matches:
        return "Not detected"
    # Prefer non-example/placeholder domains when multiple exist
    for match in matches:
        domain = match.split("@", 1)[1].lower()
        if domain not in {"example.com", "domain.com", "email.com"}:
            return match.lower()
    return matches[0].lower()


def _name_from_filename(filename: str) -> str:
    """Derive a clean fallback candidate name from the PDF filename."""
    stem = Path(filename).stem
    stem = re.sub(r"[_\-\.]+", " ", stem)
    # Remove common suffixes and numbers
    stem = re.sub(
        r"\b(?:resume|cv|curriculum|vitae|final|updated|latest|draft|copy|v\d+|\d{2,4})\b",
        " ",
        stem,
        flags=re.IGNORECASE,
    )
    stem = re.sub(r"\s+", " ", stem).strip()
    if stem and len(stem) >= 2:
        return stem.title()
    return "Unknown Candidate"


def extract_candidate_name(text: str, filename: str = "resume.pdf") -> str:
    """Extract candidate full name from the header section of a resume PDF."""
    if text:
        normalized = normalize_unicode(text)
        lines = [line.strip() for line in normalized.split("\n") if line.strip()]

        for line in lines[:12]:
            # Skip lines containing contact markers or digits
            if "@" in line or "http" in line.lower() or "www." in line.lower():
                continue
            if re.search(r"\d", line):
                continue
            if "|" in line or "•" in line or ":" in line:
                # Try first segment before separator if it looks like a name
                candidate_part = re.split(r"[|,:;•]", line)[0].strip()
            else:
                candidate_part = line

            # Keep only letters, spaces, apostrophes, hyphens, and dots (initials)
            if not re.match(r"^[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ\s'\-\.]{1,50}$", candidate_part):
                continue

            words = [w.strip(".") for w in candidate_part.split() if w.strip(".")]
            if not (2 <= len(words) <= 4):
                continue

            lower_words = {w.lower() for w in words}
            if lower_words & NON_NAME_WORDS:
                continue

            # Reject lines that are likely skill lists (e.g., "Python Django")
            if any(w.lower() in ALIAS_TO_CANONICAL and len(w) > 2 for w in words):
                continue

            # Properly title-case ALL-CAPS names while preserving mixed case
            if candidate_part.isupper():
                return " ".join(w.capitalize() for w in candidate_part.split())
            return re.sub(r"\s+", " ", candidate_part).strip()

    return _name_from_filename(filename)


def categorize_skills(skills: list[str]) -> dict[str, list[str]]:
    """Group a list of skills by their taxonomy category."""
    grouped: dict[str, list[str]] = {}
    for skill in skills:
        cat = get_skill_category(skill)
        grouped.setdefault(cat, []).append(skill)
    return dict(sorted(grouped.items()))
