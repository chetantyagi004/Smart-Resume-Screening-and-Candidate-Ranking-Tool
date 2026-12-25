"""Utility script to generate realistic sample PDF resumes for HireSmart AI testing."""

from __future__ import annotations

from pathlib import Path

try:
    import pymupdf
except ImportError:  # pragma: no cover
    import fitz as pymupdf


SAMPLE_PROFILES: list[tuple[str, str]] = [
    (
        "Aarav_Mehta_Resume.pdf",
        """Aarav Mehta
aarav.mehta@techmail.io | +1-555-234-8910

PROFESSIONAL SUMMARY
Senior Full-Stack Python Developer with 6 years of experience designing scalable web
applications, REST APIs, and intelligent NLP platforms using Python, Flask, Django,
PostgreSQL, SQLite, HTML, CSS, JavaScript, and Bootstrap.

TECHNICAL SKILLS
Languages: Python, JavaScript, SQL, HTML5, CSS3, Bash
Frameworks & Web: Flask, Django, FastAPI, Bootstrap, Chart.js, REST API, SQLAlchemy
Data & AI: Scikit-learn, Pandas, NumPy, TF-IDF, NLP, Cosine Similarity, PyMuPDF
Databases: PostgreSQL, SQLite, Redis
Cloud & DevOps: AWS, Docker, Git, GitHub Actions, CI/CD, Linux, Nginx, Pytest

EXPERIENCE
Lead Full-Stack Developer — Northstar SaaS (2022 - Present)
- Architected Flask and PostgreSQL web applications serving 120K monthly active users.
- Built automated resume screening and document parsing services using PyMuPDF, Scikit-learn, and TF-IDF.
- Automated Docker deployments and CI/CD pipelines on AWS with 92% Pytest unit test coverage.
- Crafted responsive frontend dashboards using HTML, CSS, JavaScript, Bootstrap, and Chart.js.

Software Engineer — CloudBridge Labs (2019 - 2022)
- Developed Django REST APIs, background tasks, and SQL analytics views.
- Maintained Git workflows, Linux servers, and automated unit testing suites.

EDUCATION
B.Tech in Computer Science and Engineering (2019)
""",
    ),
    (
        "Priya_Nair_Resume.pdf",
        """Priya Nair
priya.nair@devmail.io | +1-555-842-1190

PROFILE
Full-Stack Developer focused on Python web backends, clean UI architecture, and SQL databases.
Passionate about building accessible dashboards, REST APIs, and reliable CI/CD automation.

SKILLS
Python, Flask, HTML, CSS, JavaScript, Bootstrap, SQL, PostgreSQL, SQLite, Git, Docker,
REST API, Unit Testing, Pytest, Agile, Scrum, Linux, Jira

EXPERIENCE
Software Developer — BrightLeaf Technologies (2021 - Present)
- Built customer-facing web portals using Python Flask, HTML5, CSS3, JavaScript, and Bootstrap.
- Designed relational schemas and optimized SQL queries across PostgreSQL and SQLite databases.
- Implemented REST API endpoints, JWT authentication, and automated Pytest integration tests.
- Containerized microservices using Docker and collaborated in Agile Scrum sprints.

Junior Developer — Vertex Digital (2019 - 2021)
- Created responsive frontend components and integrated backend Python services.
- Managed Git repositories and streamlined bug tracking with Jira.

EDUCATION
B.Sc. in Information Technology (2019)
""",
    ),
    (
        "Daniel_Kim_Resume.pdf",
        """Daniel Kim
daniel.kim@mlmail.io | +1-555-391-7704

SUMMARY
Machine Learning and Python Engineer specializing in NLP pipelines, data analysis,
predictive modeling, and FastAPI microservices.

CORE SKILLS
Python, Scikit-learn, Pandas, NumPy, TensorFlow, PyTorch, NLP, TF-IDF, Machine Learning,
Deep Learning, SQL, PostgreSQL, FastAPI, Docker, Git, Jupyter, Feature Engineering,
Statistical Modeling, AWS

EXPERIENCE
ML Engineer — SignalPeak AI (2021 - Present)
- Built document classification and ranking models in Python with Scikit-learn, Pandas, and NumPy.
- Deployed inference REST APIs with FastAPI and Docker on AWS cloud infrastructure.
- Applied TF-IDF, feature engineering, and statistical evaluation to improve precision by 18%.

Data Scientist — CoreMetrics (2019 - 2021)
- Automated SQL data extraction and built predictive analytics notebooks in Jupyter.
- Partnered with product teams to run A/B testing and communicate model insights.

EDUCATION
M.S. in Data Science (2019)
""",
    ),
    (
        "Sofia_Rodriguez_Resume.pdf",
        """Sofia Rodriguez
sofia.rodriguez@frontend.io | +1-555-672-4402

OBJECTIVE
Creative Frontend Developer experienced with React, TypeScript, JavaScript, HTML5, CSS3,
Tailwind CSS, Bootstrap, and responsive UI/UX design.

TECHNICAL SKILLS
JavaScript, TypeScript, React, Next.js, HTML5, CSS3, Bootstrap, Tailwind CSS, Sass,
Figma, Git, Jest, Responsive Design, REST API, UI/UX

EXPERIENCE
Frontend Engineer — PixelCraft Studio (2020 - Present)
- Built SaaS analytics dashboards with React, TypeScript, HTML, CSS, and Bootstrap.
- Integrated REST API endpoints and improved mobile responsiveness across modern browsers.
- Collaborated with designers in Figma and maintained component tests using Jest and Git.

Web Designer — Studio Nova (2018 - 2020)
- Designed responsive marketing websites using HTML5, CSS3, and JavaScript.

EDUCATION
B.A. in Interactive Media & Web Design (2018)
""",
    ),
    (
        "Marcus_Patel_Resume.pdf",
        """Marcus Patel
marcus.patel@opsmail.io | +1-555-908-3315

Gender: Male
Date of Birth: 14 May 1994
Marital Status: Married
Nationality: Canadian

SUMMARY
Dedicated Supply Chain and Operations Coordinator with experience in vendor scheduling,
inventory forecasting, Excel reporting, warehouse safety compliance, and stakeholder communication.

SKILLS
Microsoft Excel, Project Management, Stakeholder Management, Communication, Leadership,
Problem Solving, SQL, Tableau, Power BI

EXPERIENCE
Operations Coordinator — Harborline Logistics (2020 - Present)
- Managed weekly vendor shipments and maintained inventory dashboards in Excel and Tableau.
- Coordinated cross-functional logistics teams and reduced fulfillment delays by 14%.
- Prepared executive KPI reports using Power BI and basic SQL queries.

Logistics Associate — MetroFreight Inc. (2018 - 2020)
- Tracked warehouse stock levels, purchase orders, and supplier SLA compliance.

EDUCATION
Bachelor of Business Administration (2018)
""",
    ),
]


def _write_text_pdf(output_path: Path, text: str) -> None:
    """Render clean multi-line text onto a standard US Letter PDF via PyMuPDF."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)  # Letter size
    rect = pymupdf.Rect(50, 50, 562, 742)
    page.insert_textbox(
        rect,
        text.strip(),
        fontsize=10.5,
        fontname="helv",
        color=(0.08, 0.14, 0.11),
        align=0,
    )
    doc.save(str(output_path))
    doc.close()


def generate_sample_resumes(output_dir: Path | str | None = None) -> list[Path]:
    """Create the 5 sample resume PDFs inside `sample_resumes/` and return their paths."""
    target_dir = Path(output_dir) if output_dir else Path(__file__).resolve().parent.parent / "sample_resumes"
    target_dir.mkdir(parents=True, exist_ok=True)

    paths: list[Path] = []
    for filename, content in SAMPLE_PROFILES:
        pdf_path = target_dir / filename
        _write_text_pdf(pdf_path, content)
        paths.append(pdf_path)
    return paths


if __name__ == "__main__":
    created = generate_sample_resumes()
    print(f"Generated {len(created)} sample PDF resume(s):")
    for p in created:
        print(f"  - {p}")
