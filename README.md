# HireSmart AI – Smart Resume Screening & Candidate Ranking System

A Flask web app that screens multiple PDF resumes against a job description, extracts skills automatically, and ranks candidates using an explainable AI score.

---

## What It Does

- **HR Dashboard:** View total resumes uploaded, candidates analyzed, average score, top candidates, and interactive charts.
- **Job Descriptions:** Add a job title and description to auto-extract required skills (with quick templates and manual skill editing).
- **Multi-PDF Upload:** Drag and drop multiple PDF resumes with automatic validation (rejects non-PDF, corrupt, encrypted, and empty files).
- **Candidate Ranking:** Ranks candidates from highest to lowest with matched skills, missing skills, search, filters, and detailed profiles.
- **Reports & Export:** Shows ranking statistics, skill gap charts, side-by-side comparison (2–4 candidates), and CSV export.
- **Theme Switcher:** Toggle between **Light**, **Dark**, and **System** themes anytime.

---

## How Scoring Works

```text
Final Match Score = 60% Text Similarity + 40% Required Skill Coverage
```

- **Text Similarity (60%):** Uses TF-IDF and cosine similarity between the cleaned job description and each resume.
- **Required Skill Coverage (40%):** Percentage of job-required skills found in the resume.
- **Fairness:** Emails, URLs, phone numbers, and protected personal details (gender, age, DOB, nationality, marital status, etc.) are removed before scoring.

---

## Tech Stack

- **Backend:** Python, Flask, SQLite
- **AI / NLP:** Scikit-learn (TF-IDF, Cosine Similarity), PyMuPDF
- **Frontend:** HTML, CSS, JavaScript, Bootstrap 5, Chart.js

---

## Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the app:**
   ```bash
   python app.py
   ```

3. **Open in browser:**
   ```text
   http://127.0.0.1:5000
   ```

> **Tip:** Click **Load Demo Resumes** inside the app to test immediately with 5 built-in sample PDFs.

---

## Tests & Sample Resumes

Generate sample PDFs manually:
```bash
python scripts/generate_samples.py
```

Run automated tests:
```bash
python -m unittest discover -s tests -v
```

---

## Project Structure

```text
├── app.py                  # Flask routes & APIs
├── config.py               # App settings & scoring weights
├── database/db.py          # SQLite database helper
├── services/
│   ├── pdf_parser.py       # PDF validation & text extraction
│   ├── nlp_processor.py    # Text cleaning & skill/name/email extraction
│   └── scorer.py           # TF-IDF & skill coverage scoring
├── templates/              # HTML pages
├── static/                 # CSS & JavaScript (with theme switcher)
├── scripts/                # Sample PDF generator
└── tests/                  # Automated test suite
```
