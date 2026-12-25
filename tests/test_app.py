"""Comprehensive automated test suite for HireSmart AI."""

from __future__ import annotations

import io
import sys
import tempfile
import unittest
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import pymupdf
except ImportError:  # pragma: no cover
    import fitz as pymupdf

from app import create_app
from database import db
from services.nlp_processor import (
    clean_text_for_nlp,
    extract_candidate_name,
    extract_email,
    extract_skills,
)
from services.pdf_parser import PDFProcessingError, extract_text_from_pdf, validate_pdf_stream
from services.scorer import (
    classify_ats_grade,
    classify_match_tier,
    compute_ats_score,
    compute_profile_breakdown,
    score_candidates_against_job,
)


def make_pdf_bytes(text: str) -> bytes:
    """Helper to generate a valid in-memory PDF containing the given text."""
    doc = pymupdf.open()
    page = doc.new_page()
    if text:
        page.insert_textbox(pymupdf.Rect(40, 40, 550, 750), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


class HireSmartNLPAndScorerTests(unittest.TestCase):
    """Unit tests for NLP preprocessing, fairness stripping, skills, and scoring."""

    def test_skill_extraction_handles_special_chars_and_aliases(self):
        text = (
            "Experienced with Python, Flask, C++, C#, .NET Core, Node.js, CI/CD, "
            "sklearn, Postgres, Kubernetes (k8s), and R programming."
        )
        skills = extract_skills(text)
        for expected in [
            "Python", "Flask", "C++", "C#", ".NET", "Node.js",
            "CI/CD", "Scikit-learn", "PostgreSQL", "Kubernetes", "R",
        ]:
            self.assertIn(expected, skills, f"Expected skill '{expected}' in {skills}")

    def test_fairness_strips_protected_fields(self):
        resume_text = (
            "Alex Jordan\n"
            "alex.jordan@mail.io\n"
            "Gender: Female\n"
            "Date of Birth: 01 Jan 1995\n"
            "Marital Status: Married\n"
            "Nationality: Indian\n"
            "Skills: Python, Flask, SQL, Docker"
        )
        cleaned = clean_text_for_nlp(resume_text)
        for forbidden in ["female", "married", "nationality", "indian", "birth", "gender"]:
            self.assertNotIn(forbidden, cleaned.split())
        self.assertIn("python", cleaned)
        self.assertIn("flask", cleaned)

    def test_name_and_email_extraction(self):
        sample = "Aarav Mehta\naarav.mehta@techmail.io | +1-555-222-1111\nSoftware Engineer"
        self.assertEqual(extract_candidate_name(sample, "file.pdf"), "Aarav Mehta")
        self.assertEqual(extract_email(sample), "aarav.mehta@techmail.io")

    def test_name_fallback_from_filename(self):
        self.assertEqual(extract_candidate_name("12345 @@@\npython sql", "john_doe_resume_2026.pdf"), "John Doe")

    def test_explainable_scoring_formula(self):
        jd = "We need a Python Flask developer with SQL, Docker, and Git experience."
        req_skills = ["Python", "Flask", "SQL", "Docker", "Git"]
        resumes = [
            {"raw_text": "Python Flask developer skilled in SQL, Docker, Git, REST APIs, and unit testing."},
            {"raw_text": "Graphic designer working on print magazines, typography, and branding campaigns."},
        ]
        results = score_candidates_against_job(jd, req_skills, resumes)
        self.assertEqual(len(results), 2)

        strong, weak = results
        self.assertGreater(strong["match_score"], weak["match_score"])
        self.assertEqual(strong["skill_coverage"], 100.0)
        self.assertEqual(strong["missing_skills"], [])

        # Verify exact 60/40 formula math
        expected_final = round(0.60 * strong["text_similarity"] + 0.40 * strong["skill_coverage"], 2)
        self.assertAlmostEqual(strong["match_score"], expected_final, places=2)
        self.assertEqual(classify_match_tier(80.0), "Strong Match")
        self.assertEqual(classify_match_tier(60.0), "Good Match")
        self.assertEqual(classify_match_tier(40.0), "Fair Match")
        self.assertEqual(classify_match_tier(15.0), "Low Match")

        # Verify ATS score & Technical/Communication/Experience pillar breakdown
        self.assertIn("ats_score", strong)
        self.assertGreater(strong["ats_score"], weak["ats_score"])
        self.assertGreaterEqual(strong["ats_score"], 0.0)
        self.assertLessEqual(strong["ats_score"], 100.0)
        pb = strong["profile_breakdown"]
        self.assertIn("technical_pct", pb)
        self.assertIn("communication_pct", pb)
        self.assertIn("experience_pct", pb)
        self.assertAlmostEqual(
            pb["technical_pct"] + pb["communication_pct"] + pb["experience_pct"],
            100.0,
            delta=0.2,
        )

    def test_ats_score_and_pillar_details(self):
        rich_resume = (
            "Aarav Mehta\naarav@techmail.io | +1-555-234-8910 | linkedin.com/in/aarav\n"
            "SUMMARY\nSenior developer with 6 years of experience.\n"
            "SKILLS\nPython, Flask, Docker, SQL, Communication, Leadership, Agile\n"
            "EXPERIENCE\n2020 - Present\n- Built REST APIs improving speed by 40%.\n"
            "- Collaborated with stakeholders and mentored junior engineers.\n"
            "PROJECTS\nSmart Resume Screener\nEDUCATION\nB.Tech Computer Science\n"
        )
        ats = compute_ats_score(rich_resume, text_similarity=65.0, skill_coverage=85.0)
        self.assertGreaterEqual(ats["ats_score"], 75.0)
        self.assertEqual(classify_ats_grade(85.0), "ATS Ready")
        self.assertEqual(len(ats["found_sections"]), 5)
        pb = compute_profile_breakdown(
            rich_resume,
            ["Python", "Flask", "Docker", "SQL", "Communication", "Leadership", "Agile"],
            [],
            85.0,
        )
        self.assertGreater(pb["technical"], 0)
        self.assertGreater(pb["communication"], 0)
        self.assertGreater(pb["experience"], 0)
        self.assertGreaterEqual(pb["estimated_years"], 5.0)


class HireSmartPDFParserTests(unittest.TestCase):
    """Unit tests for PDF validation and empty/invalid file handling."""

    def test_rejects_non_pdf_extension(self):
        with self.assertRaises(PDFProcessingError):
            validate_pdf_stream(io.BytesIO(b"%PDF-1.4 fake"), "resume.docx")

    def test_rejects_fake_pdf_header(self):
        with self.assertRaises(PDFProcessingError):
            validate_pdf_stream(io.BytesIO(b"not really a pdf"), "fake.pdf")

    def test_rejects_empty_pdf(self):
        blank_pdf = make_pdf_bytes("")
        with self.assertRaises(PDFProcessingError):
            extract_text_from_pdf(blank_pdf, "blank.pdf")

    def test_extracts_valid_pdf_text(self):
        valid_pdf = make_pdf_bytes("Priya Nair\npriya@example.io\nExperienced Python Flask SQL Docker developer building web apps.")
        parsed = extract_text_from_pdf(valid_pdf, "priya.pdf", min_words=5)
        self.assertGreaterEqual(parsed.word_count, 5)
        self.assertIn("Python", parsed.text)


class HireSmartEndToEndTests(unittest.TestCase):
    """End-to-end integration tests for Flask routes, DB, uploads, rankings, and CSV."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        tmp_path = Path(self.tmpdir.name)
        self.app = create_app(
            {
                "TESTING": True,
                "DATABASE_PATH": tmp_path / "test.db",
                "UPLOAD_FOLDER": tmp_path / "uploads",
                "SAMPLE_RESUMES_DIR": tmp_path / "sample_resumes",
                "SECRET_KEY": "test-secret",
            }
        )
        self.client = self.app.test_client()

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_full_workflow_job_upload_ranking_detail_compare_export(self):
        # 1. Dashboard loads cleanly on empty DB
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"HireSmart AI", res.data)

        # 2. Extract skills API
        res = self.client.post(
            "/api/extract-skills",
            json={"description": "Looking for Python, Flask, Scikit-learn, SQLite, and Bootstrap skills."},
        )
        self.assertEqual(res.status_code, 200)
        skills_data = res.get_json()
        self.assertIn("Python", skills_data["skills"])
        self.assertIn("Flask", skills_data["skills"])
        self.assertIn("Scikit-learn", skills_data["skills"])

        # 3. Create Job Description
        res = self.client.post(
            "/jobs/create",
            data={
                "title": "Python AI Engineer",
                "department": "Engineering",
                "description": (
                    "Seeking a Python AI Engineer skilled in Flask, Scikit-learn, TF-IDF, "
                    "SQLite, Bootstrap, HTML, CSS, JavaScript, and Docker."
                ),
                "required_skills": "Python, Flask, Scikit-learn, TF-IDF, SQLite, Bootstrap, Docker",
            },
            follow_redirects=False,
        )
        self.assertEqual(res.status_code, 302)

        jobs = db.list_jobs(self.app.config["DATABASE_PATH"])
        self.assertEqual(len(jobs), 1)
        job_id = jobs[0]["id"]

        # 4. Multi-file upload including 2 valid PDFs + 1 blank PDF + 1 non-PDF
        strong_pdf = make_pdf_bytes(
            "Aarav Mehta\naarav@techmail.io\n"
            "Senior Engineer proficient in Python, Flask, Scikit-learn, TF-IDF, SQLite, "
            "Bootstrap, HTML, CSS, JavaScript, Docker, and machine learning web systems."
        )
        weak_pdf = make_pdf_bytes(
            "Jordan Lee\njordan@designmail.io\n"
            "Graphic Designer experienced in Adobe Photoshop, branding, print layouts, "
            "editorial illustration, marketing brochures, and photography direction."
        )
        blank_pdf = make_pdf_bytes("")

        res = self.client.post(
            "/upload",
            data={
                "job_id": str(job_id),
                "resumes": [
                    (io.BytesIO(strong_pdf), "aarav_mehta.pdf"),
                    (io.BytesIO(weak_pdf), "jordan_lee.pdf"),
                    (io.BytesIO(blank_pdf), "blank.pdf"),
                    (io.BytesIO(b"hello world"), "notes.txt"),
                ],
            },
            content_type="multipart/form-data",
            headers={"X-Requested-With": "XMLHttpRequest", "Accept": "application/json"},
        )
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        self.assertTrue(payload["ok"])
        self.assertEqual(len(payload["processed"]), 2)
        self.assertEqual(len(payload["errors"]), 2)

        # Highest-ranked candidate must be Aarav Mehta
        top = payload["processed"][0]
        bottom = payload["processed"][1]
        self.assertEqual(top["name"], "Aarav Mehta")
        self.assertGreater(top["match_score"], bottom["match_score"])

        # 5. Rankings page
        res = self.client.get(f"/rankings?job_id={job_id}")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Aarav Mehta", res.data)
        self.assertIn(b"Jordan Lee", res.data)

        # 6. Individual Candidate Profile + Review Update
        res = self.client.get(f"/candidates/{top['id']}")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Explainable Scoring Formula Breakdown", res.data)
        self.assertIn(b"Candidate Score Flow Chart", res.data)
        self.assertIn(b"ATS Readiness Score Breakdown", res.data)
        self.assertIn(b"candidatePillarPie", res.data)

        res = self.client.post(
            f"/candidates/{top['id']}/review",
            data={"status": "Shortlisted", "notes": "Strong technical fit."},
            follow_redirects=True,
        )
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Shortlisted", res.data)

        # 7. Safe PDF download
        res = self.client.get(f"/candidates/{top['id']}/resume?download=1")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.mimetype, "application/pdf")
        res.close()

        # 8. Reports page & Compare API
        res = self.client.get(f"/reports?job_id={job_id}")
        self.assertEqual(res.status_code, 200)

        res = self.client.get(f"/api/compare?ids={top['id']},{bottom['id']}")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(len(res.get_json()["candidates"]), 2)

        # 9. CSV Export
        res = self.client.get(f"/reports/export?job_id={job_id}")
        self.assertEqual(res.status_code, 200)
        self.assertIn("text/csv", res.mimetype)
        csv_text = res.data.decode("utf-8")
        self.assertIn("Candidate ID", csv_text)
        self.assertIn("Aarav Mehta", csv_text)
        self.assertIn("Final Match Score (%)", csv_text)
        self.assertIn("ATS Score (%)", csv_text)
        self.assertIn("Technical Score", csv_text)

        # 10. Dashboard KPIs reflect 4 uploaded (2 valid + 2 rejected) and 2 analyzed
        metrics = db.get_dashboard_metrics(self.app.config["DATABASE_PATH"])
        self.assertEqual(metrics["total_uploaded"], 4)
        self.assertEqual(metrics["total_analyzed"], 2)
        self.assertEqual(metrics["failed_uploads"], 2)

        # 11. Delete candidate & check 404
        res = self.client.post(f"/candidates/{bottom['id']}/delete", follow_redirects=False)
        self.assertEqual(res.status_code, 302)
        self.assertEqual(self.client.get(f"/candidates/{bottom['id']}").status_code, 404)

    def test_load_demo_data_endpoint(self):
        res = self.client.post("/api/load-demo-data")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["added"], 5)

        # Calling a second time is idempotent
        res2 = self.client.post("/api/load-demo-data")
        self.assertEqual(res2.status_code, 200)
        self.assertEqual(res2.get_json()["added"], 0)

    def test_csv_formula_injection_mitigation(self):
        from app import _sanitize_csv_cell
        self.assertEqual(_sanitize_csv_cell("=CMD|' /C calc'!A0"), "'=CMD|' /C calc'!A0")
        self.assertEqual(_sanitize_csv_cell("+1234"), "'+1234")
        self.assertEqual(_sanitize_csv_cell("Safe Name"), "Safe Name")


if __name__ == "__main__":
    unittest.main(verbosity=2)
