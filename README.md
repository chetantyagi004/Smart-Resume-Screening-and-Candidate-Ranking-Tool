# HireSmart AI – Smart Resume Screening & Candidate Ranking System

**HireSmart AI** is a full-stack Python web application built with **Flask**, **Scikit-learn**, **PyMuPDF**, **SQLite**, **Bootstrap 5**, and **Chart.js** that helps HR teams screen multiple PDF resumes transparently, extract technical skills automatically, and rank candidates using an explainable, fairness-aware AI scoring formula.

---

## Features & Modules

1. **HR Analytics Dashboard (`/`)**
   - KPI overview: total resumes uploaded, total candidates analyzed, rejected/invalid uploads, average matching score, and top score.
   - Interactive **Chart.js** visualizations: score distribution histogram, match tier doughnut chart, and average score by job role.
   - Top-ranked candidates leaderboard and recent upload activity feed.

2. **Job Description Studio (`/jobs`)**
   - Enter job title, department, and full job description.
   - Real-time automatic required skill extraction (`/api/extract-skills`) covering 160+ curated technical & professional skills (including special tokens like `C++`, `C#`, `.NET`, `Node.js`, `CI/CD`, `Scikit-learn`).
   - Add custom skills manually or remove auto-detected chips.
   - Built-in quick-start job templates and full edit/delete/re-screen support.

3. **Multi-PDF Resume Upload (`/upload`)**
   - Drag-and-drop batch PDF upload zone with live file queue management.
   - Strict validation: `.pdf` extension check, PDF magic header verification, 10 MB per-file size limit, password-protected PDF detection, and empty/scanned PDF rejection.
   - Automatic candidate name, email, and text extraction via **PyMuPDF**.
   - Detailed batch processing summary highlighting succeeded and skipped files.

4. **Explainable AI Resume Analysis & Fairness**
   - Unicode normalization, noise removal, stopword filtering, and special technical token preservation.
   - **Bias Mitigation:** Protected personal characteristics (gender, date of birth, age, marital status, nationality, religion, race, ethnicity, pronouns) as well as emails, URLs, and phone numbers are stripped **before** TF-IDF vectorization and scoring.
   - Shared-cohort **TF-IDF (unigrams + bigrams, sublinear TF)** + **Cosine Similarity** so every candidate for the same role is evaluated fairly on an identical vector space.

5. **Candidate Ranking & Individual Profiles (`/rankings`, `/candidates/<id>`)**
   - Descending ranking leaderboard with search, job filter, match tier filter, and sort controls.
   - Progress bars, matched skill pills, and "not detected" skill badges.
   - Individual candidate profile featuring:
     - Transparent formula breakdown (`60% Text Similarity + 40% Required Skill Coverage = Final Score`)
     - Weighted contribution Chart.js chart
     - Categorized matched skills, missing skills, and extra detected skills
     - Top overlapping TF-IDF terms driving similarity
     - Recruiter review stage & objective notes (does not alter AI score)
     - Safe PDF view/download and raw vs. NLP-cleaned text preview

6. **Reports, Comparison & CSV Export (`/reports`)**
   - Ranking statistics: count, mean, median, highest, lowest, and standard deviation.
   - Grouped skill gap analysis chart (matched vs. not detected) and pipeline status doughnut chart.
   - Interactive **side-by-side comparison** of 2–4 candidates with Chart.js bar chart.
   - One-click CSV export (`/reports/export`) protected against spreadsheet formula injection.

---

## Explainable Scoring Methodology

```text
Final Match Score = (0.60 × Text Similarity %) + (0.40 × Required Skill Coverage %)
```

- **Text Similarity (60%)**: Computed via `TfidfVectorizer` (unigrams & bigrams, L2-normalized, sublinear TF) and `cosine_similarity` between the cleaned job description and every candidate's cleaned resume for that role.
- **Required Skill Coverage (40%)**: `(Number of Matched Required Skills / Total Required Skills) × 100`.

### Match Tiers
| Tier | Score Range |
| --- | --- |
| **Strong Match** | 75% – 100% |
| **Good Match** | 50% – 74.99% |
| **Fair Match** | 30% – 49.99% |
| **Low Match** | 0% – 29.99% |

---

## Project Structure

```text
Smart-Resume-Screening-and-Candidate-Ranking-Tool/
├── app.py                     # Flask app factory, routes, API endpoints, CSV export
├── config.py                  # App configuration, paths, limits, scoring weights
├── requirements.txt           # Python dependencies
├── README.md                  # Documentation & setup guide
├── database/
│   ├── __init__.py
│   └── db.py                  # SQLite schema & CRUD helpers
├── services/
│   ├── __init__.py
│   ├── pdf_parser.py          # PyMuPDF text extraction & strict PDF validation
│   ├── nlp_processor.py       # Text cleaning, fairness stripping, skill/name/email parser
│   └── scorer.py              # Explainable TF-IDF + Cosine Similarity + skill coverage engine
├── static/
│   ├── css/
│   │   └── style.css          # Green & white SaaS design system
│   └── js/
│       └── main.js            # Interactive helpers, toasts, demo loader, Chart.js defaults
├── templates/
│   ├── base.html              # Responsive sidebar layout shell
│   ├── dashboard.html         # HR analytics dashboard
│   ├── jobs.html              # Job description studio
│   ├── upload.html            # Batch PDF upload page
│   ├── rankings.html          # Candidate ranking leaderboard
│   ├── candidate_detail.html  # Individual candidate profile & score breakdown
│   ├── reports.html           # Statistics, comparison & CSV export
│   └── error.html             # Custom 404/500 error pages
├── scripts/
│   └── generate_samples.py    # Generates 5 realistic sample PDF resumes
├── sample_resumes/            # Output folder for sample PDFs
├── uploads/                   # Runtime storage for uploaded PDFs (gitignored)
└── tests/
    └── test_app.py            # Automated unit & end-to-end integration tests
```

---

## Installation & Setup

### 1. Prerequisites
- Python **3.10+** (tested on Python 3.14)
- `pip`

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

*(Optional — recommended virtual environment setup)*
```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. (Optional) Generate Sample PDF Resumes
You can generate 5 realistic sample resumes directly from the CLI, or click **"Load Demo Resumes"** inside the web app:
```bash
python scripts/generate_samples.py
```

### 4. Run the Application
```bash
python app.py
```

Then open your browser at:
```text
http://127.0.0.1:5000
```

---

## Running Automated Tests

```bash
python -m unittest discover -s tests -v
```

The test suite verifies:
- Skill extraction (including `C++`, `C#`, `.NET`, `Node.js`, `CI/CD`, `Scikit-learn`, `R`)
- Protected personal attribute removal for fairness
- Candidate name & email extraction + filename fallback
- Exact `60% / 40%` scoring formula math and tier classification
- PDF validation (non-PDF, corrupted header, empty PDF rejection)
- Full Flask end-to-end workflow (dashboard → job creation → multi-PDF upload → rankings → candidate profile → review update → PDF download → comparison API → CSV export → delete)
- CSV formula-injection mitigation
- Demo data loader idempotency

---

## Environment Variables (Optional)

| Variable | Default | Description |
| --- | --- | --- |
| `HIRESMART_SECRET_KEY` | dev key | Flask session/flash secret key (override in production) |
| `HIRESMART_DB_PATH` | `instance/hiresmart.db` | Custom SQLite database path |
| `HIRESMART_UPLOAD_DIR` | `uploads/` | Custom PDF upload storage directory |
| `HIRESMART_HOST` | `127.0.0.1` | Server bind host |
| `HIRESMART_PORT` | `5000` | Server bind port |
| `HIRESMART_DEBUG` | `true` | Enable/disable Flask debug mode |
