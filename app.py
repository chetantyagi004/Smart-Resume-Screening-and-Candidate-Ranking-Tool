"""HireSmart AI – Smart Resume Screening and Candidate Ranking System.

Main Flask application entry point.
Run locally with:
    python app.py
"""

from __future__ import annotations

import csv
import io
import statistics
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

from flask import (
    Flask,
    Response,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    url_for,
)
from werkzeug.utils import secure_filename

from config import Config
from database import db
from services.nlp_processor import (
    categorize_skills,
    clean_text_for_nlp,
    extract_candidate_name,
    extract_email,
    extract_skills,
    normalize_skill_list,
)
from services.pdf_parser import (
    PDFProcessingError,
    extract_text_from_pdf,
    validate_pdf_stream,
)
from services.scorer import (
    classify_ats_grade,
    compute_ats_score,
    compute_profile_breakdown,
    score_candidates_against_job,
)

# Built-in sample Job Description templates for one-click HR setup
JOB_TEMPLATES: list[dict[str, Any]] = [
    {
        "title": "Full-Stack Python Developer",
        "department": "Engineering",
        "description": (
            "We are seeking a Full-Stack Python Developer to design, build, and maintain "
            "scalable web applications and REST APIs. The ideal candidate has strong hands-on "
            "experience with Python, Flask or Django, HTML, CSS, JavaScript, Bootstrap, and SQL "
            "databases such as PostgreSQL or SQLite. Familiarity with Git, Docker, CI/CD pipelines, "
            "unit testing with Pytest, and cloud deployment on AWS is highly valued. Experience "
            "integrating machine learning or NLP features using Scikit-learn and Pandas is a plus."
        ),
    },
    {
        "title": "Machine Learning Engineer",
        "department": "AI & Data Science",
        "description": (
            "Join our AI team to build production NLP, ranking, and predictive modeling systems. "
            "Required expertise includes Python, Scikit-learn, TF-IDF, Cosine Similarity, Pandas, "
            "NumPy, SQL, and strong foundations in Machine Learning, Deep Learning, Feature Engineering, "
            "and Statistical Modeling. Experience with PyTorch or TensorFlow, FastAPI, Docker, Git, "
            "and MLOps deployment workflows is strongly preferred. Strong communication and problem "
            "solving skills are essential for cross-functional collaboration."
        ),
    },
    {
        "title": "Cloud & DevOps Engineer",
        "department": "Platform & Infrastructure",
        "description": (
            "We are looking for a Cloud & DevOps Engineer to automate infrastructure, CI/CD pipelines, "
            "and production reliability. Core requirements include AWS or Azure, Docker, Kubernetes, "
            "Terraform, Linux, Bash, GitHub Actions, CI/CD, Prometheus, and Grafana. Experience with "
            "Python scripting, Nginx, PostgreSQL, Redis, and Agile methodologies is a strong advantage."
        ),
    },
    {
        "title": "Data Analyst & BI Specialist",
        "department": "Analytics",
        "description": (
            "We are hiring a Data Analyst to transform raw datasets into actionable business insights. "
            "You will work with SQL, Python, Pandas, Excel, Tableau or Power BI, A/B Testing, "
            "Data Visualization, Statistical Modeling, and ETL workflows. Experience with PostgreSQL, "
            "BigQuery, Jupyter, and stakeholder management will help you succeed in this role."
        ),
    },
]

VALID_REVIEW_STATUSES = ["New", "Shortlisted", "Interview", "On Hold", "Rejected"]


def _sanitize_csv_cell(value: Any) -> str:
    """Protect CSV exports against spreadsheet formula injection (CWE-1236)."""
    text = "" if value is None else str(value)
    if text and text[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + text
    return text


def _parse_skills_input(raw_skills: str, description: str) -> list[str]:
    """Combine manually edited comma-separated skills with auto-extracted skills."""
    manual_items = [s.strip() for s in raw_skills.replace("\n", ",").split(",") if s.strip()]
    if manual_items:
        return normalize_skill_list(manual_items)
    return extract_skills(description)


def _rescore_job_cohort(app: Flask, job_id: int) -> int:
    """Recompute TF-IDF cosine similarity & skill coverage for all candidates of a job.

    Evaluating all resumes for a job inside a shared TF-IDF vector space guarantees
    apples-to-apples, mathematically consistent scores whenever candidates are added
    or the job description is edited.
    """
    db_path = app.config["DATABASE_PATH"]
    job = db.get_job(db_path, job_id)
    if not job:
        return 0

    candidates = db.list_candidates(db_path, job_id=job_id, sort_by="score_desc")
    if not candidates:
        return 0

    resumes_payload = [
        {
            "raw_text": c.get("extracted_text", ""),
            "cleaned_text": c.get("cleaned_text", ""),
        }
        for c in candidates
    ]

    scores = score_candidates_against_job(
        job_description=job["description"],
        required_skills=job["required_skills"],
        resumes=resumes_payload,
        similarity_weight=Config.TEXT_SIMILARITY_WEIGHT,
        skill_weight=Config.SKILL_COVERAGE_WEIGHT,
    )

    for candidate, score_data in zip(candidates, scores):
        db.update_candidate_scores(db_path, candidate["id"], score_data)

    return len(candidates)


def _backfill_missing_ats_and_pillars(app: Flask) -> None:
    """Populate ATS & pillar metrics for legacy candidate rows saved before schema upgrade."""
    db_path = app.config["DATABASE_PATH"]
    candidates = db.list_candidates(db_path)
    for c in candidates:
        if c.get("ats_breakdown") and c.get("profile_breakdown"):
            continue
        raw_text = c.get("extracted_text", "")
        sim = float(c.get("text_similarity", 0.0))
        cov = float(c.get("skill_coverage", 0.0))
        ats_info = compute_ats_score(raw_text, sim, cov, word_count=c.get("word_count"))
        pillar_info = compute_profile_breakdown(
            raw_text,
            c.get("matched_skills", []),
            c.get("extra_skills", []),
            cov,
        )
        db.update_candidate_scores(
            db_path,
            c["id"],
            {
                "match_score": c["match_score"],
                "text_similarity": sim,
                "skill_coverage": cov,
                "ats_score": ats_info["ats_score"],
                "ats_breakdown": ats_info,
                "profile_breakdown": pillar_info,
                "matched_skills": c.get("matched_skills", []),
                "missing_skills": c.get("missing_skills", []),
                "extra_skills": c.get("extra_skills", []),
                "top_matching_terms": c.get("top_matching_terms", []),
                "match_tier": c.get("match_tier", "Low Match"),
            },
        )


def _build_report_stats(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute descriptive statistics and skill gap aggregations for the Reports view."""
    if not candidates:
        return {
            "count": 0,
            "mean": 0.0,
            "median": 0.0,
            "min": 0.0,
            "max": 0.0,
            "std_dev": 0.0,
            "avg_ats": 0.0,
            "avg_similarity": 0.0,
            "avg_skill_coverage": 0.0,
            "pillar_summary": {
                "technical": 0.0,
                "communication": 0.0,
                "experience": 0.0,
                "technical_pct": 0.0,
                "communication_pct": 0.0,
                "experience_pct": 0.0,
            },
            "tier_counts": {
                "Strong Match": 0,
                "Good Match": 0,
                "Fair Match": 0,
                "Low Match": 0,
            },
            "status_counts": {s: 0 for s in VALID_REVIEW_STATUSES},
            "top_matched_skills": {"labels": [], "counts": []},
            "top_missing_skills": {"labels": [], "counts": []},
            "skill_gap_chart": {"labels": [], "matched": [], "missing": []},
        }

    scores = [float(c["match_score"]) for c in candidates]
    ats_scores = [float(c.get("ats_score", 0.0)) for c in candidates]
    sims = [float(c["text_similarity"]) for c in candidates]
    covs = [float(c["skill_coverage"]) for c in candidates]

    tech_vals, comm_vals, exp_vals = [], [], []
    for c in candidates:
        pd = c.get("profile_breakdown") or {}
        if pd:
            tech_vals.append(float(pd.get("technical", 0.0)))
            comm_vals.append(float(pd.get("communication", 0.0)))
            exp_vals.append(float(pd.get("experience", 0.0)))
    avg_tech = round(statistics.mean(tech_vals), 1) if tech_vals else 0.0
    avg_comm = round(statistics.mean(comm_vals), 1) if comm_vals else 0.0
    avg_exp = round(statistics.mean(exp_vals), 1) if exp_vals else 0.0
    ptotal = avg_tech + avg_comm + avg_exp
    if ptotal > 0:
        t_pct = round((avg_tech / ptotal) * 100.0, 1)
        c_pct = round((avg_comm / ptotal) * 100.0, 1)
        e_pct = round(max(0.0, 100.0 - t_pct - c_pct), 1)
    else:
        t_pct = c_pct = e_pct = 0.0

    tier_counts = {
        "Strong Match": 0,
        "Good Match": 0,
        "Fair Match": 0,
        "Low Match": 0,
    }
    status_counts = {s: 0 for s in VALID_REVIEW_STATUSES}
    matched_counter: Counter[str] = Counter()
    missing_counter: Counter[str] = Counter()

    for c in candidates:
        tier = c.get("match_tier", "Low Match")
        if tier in tier_counts:
            tier_counts[tier] += 1
        st = c.get("status", "New")
        status_counts[st] = status_counts.get(st, 0) + 1
        for sk in c.get("matched_skills", []):
            matched_counter[sk] += 1
        for sk in c.get("missing_skills", []):
            missing_counter[sk] += 1

    # Combine top skills across matched + missing for the grouped gap chart
    all_skill_totals: Counter[str] = matched_counter + missing_counter
    top_gap_skills = [sk for sk, _ in all_skill_totals.most_common(10)]

    return {
        "count": len(candidates),
        "mean": round(statistics.mean(scores), 2),
        "median": round(statistics.median(scores), 2),
        "min": round(min(scores), 2),
        "max": round(max(scores), 2),
        "std_dev": round(statistics.stdev(scores), 2) if len(scores) > 1 else 0.0,
        "avg_ats": round(statistics.mean(ats_scores), 2),
        "avg_similarity": round(statistics.mean(sims), 2),
        "avg_skill_coverage": round(statistics.mean(covs), 2),
        "pillar_summary": {
            "technical": avg_tech,
            "communication": avg_comm,
            "experience": avg_exp,
            "technical_pct": t_pct,
            "communication_pct": c_pct,
            "experience_pct": e_pct,
        },
        "tier_counts": tier_counts,
        "status_counts": status_counts,
        "top_matched_skills": {
            "labels": [k for k, _ in matched_counter.most_common(8)],
            "counts": [v for _, v in matched_counter.most_common(8)],
        },
        "top_missing_skills": {
            "labels": [k for k, _ in missing_counter.most_common(8)],
            "counts": [v for _, v in missing_counter.most_common(8)],
        },
        "skill_gap_chart": {
            "labels": top_gap_skills,
            "matched": [matched_counter[sk] for sk in top_gap_skills],
            "missing": [missing_counter[sk] for sk in top_gap_skills],
        },
    }


def _tier_badge_class(tier: str) -> str:
    """Map match tier to Bootstrap/theme badge CSS class."""
    return {
        "Strong Match": "badge-tier-strong",
        "Good Match": "badge-tier-good",
        "Fair Match": "badge-tier-fair",
        "Low Match": "badge-tier-low",
    }.get(tier, "badge-tier-low")


def _status_badge_class(status: str) -> str:
    """Map review status to subtle badge CSS class."""
    return {
        "New": "badge-status-new",
        "Shortlisted": "badge-status-shortlisted",
        "Interview": "badge-status-interview",
        "On Hold": "badge-status-hold",
        "Rejected": "badge-status-rejected",
    }.get(status, "badge-status-new")


def create_app(test_config: dict[str, Any] | None = None) -> Flask:
    """Application factory for HireSmart AI."""
    app = Flask(__name__)
    app.config.from_object(Config)

    if test_config:
        app.config.update(test_config)

    # Ensure required directories and SQLite schema exist
    Path(app.config["DATABASE_PATH"]).parent.mkdir(parents=True, exist_ok=True)
    Path(app.config["UPLOAD_FOLDER"]).mkdir(parents=True, exist_ok=True)
    db.init_db(app.config["DATABASE_PATH"])
    _backfill_missing_ats_and_pillars(app)

    # Make helpers available across all Jinja templates
    @app.context_processor
    def inject_globals() -> dict[str, Any]:
        jobs = db.list_jobs(app.config["DATABASE_PATH"])
        return {
            "app_name": app.config["APP_NAME"],
            "app_subtitle": app.config["APP_SUBTITLE"],
            "similarity_weight_pct": int(Config.TEXT_SIMILARITY_WEIGHT * 100),
            "skill_weight_pct": int(Config.SKILL_COVERAGE_WEIGHT * 100),
            "nav_job_count": len(jobs),
            "tier_badge_class": _tier_badge_class,
            "status_badge_class": _status_badge_class,
            "classify_ats_grade": classify_ats_grade,
            "review_statuses": VALID_REVIEW_STATUSES,
        }

    # ------------------------------------------------------------------
    # Module 1: HR Dashboard
    # ------------------------------------------------------------------
    @app.route("/")
    def dashboard():
        db_path = app.config["DATABASE_PATH"]
        metrics = db.get_dashboard_metrics(db_path)
        top_candidates = db.list_candidates(db_path, sort_by="score_desc")[:8]
        recent_events = db.get_recent_upload_events(db_path, limit=6)
        jobs = db.list_jobs(db_path)[:5]
        return render_template(
            "dashboard.html",
            metrics=metrics,
            top_candidates=top_candidates,
            recent_events=recent_events,
            jobs=jobs,
            active_page="dashboard",
        )

    # ------------------------------------------------------------------
    # Module 2: Job Description Studio
    # ------------------------------------------------------------------
    @app.route("/jobs")
    def jobs_page():
        db_path = app.config["DATABASE_PATH"]
        jobs = db.list_jobs(db_path)
        edit_id = request.args.get("edit", type=int)
        editing_job = db.get_job(db_path, edit_id) if edit_id else None
        return render_template(
            "jobs.html",
            jobs=jobs,
            editing_job=editing_job,
            job_templates=JOB_TEMPLATES,
            active_page="jobs",
        )

    @app.route("/jobs/create", methods=["POST"])
    def create_job_route():
        title = request.form.get("title", "").strip()
        department = request.form.get("department", "").strip()
        description = request.form.get("description", "").strip()
        raw_skills = request.form.get("required_skills", "").strip()

        if not title:
            flash("Please provide a job title.", "danger")
            return redirect(url_for("jobs_page"))
        if len(description) < 20:
            flash("Please enter a complete job description (at least 20 characters).", "danger")
            return redirect(url_for("jobs_page"))

        skills = _parse_skills_input(raw_skills, description)
        job_id = db.create_job(app.config["DATABASE_PATH"], title, description, skills, department)

        if skills:
            flash(
                f"Job '{title}' saved with {len(skills)} extracted required skills.",
                "success",
            )
        else:
            flash(
                f"Job '{title}' saved, but no standard skills were auto-detected. "
                "You can edit the job to add custom skills manually.",
                "warning",
            )

        return redirect(url_for("upload_page", job_id=job_id))

    @app.route("/jobs/<int:job_id>/update", methods=["POST"])
    def update_job_route(job_id: int):
        db_path = app.config["DATABASE_PATH"]
        if not db.get_job(db_path, job_id):
            abort(404)

        title = request.form.get("title", "").strip()
        department = request.form.get("department", "").strip()
        description = request.form.get("description", "").strip()
        raw_skills = request.form.get("required_skills", "").strip()

        if not title or len(description) < 20:
            flash("Job title and a detailed description (20+ chars) are required.", "danger")
            return redirect(url_for("jobs_page", edit=job_id))

        skills = _parse_skills_input(raw_skills, description)
        db.update_job(db_path, job_id, title, description, skills, department)
        rescored = _rescore_job_cohort(app, job_id)

        msg = f"Updated '{title}' with {len(skills)} required skills."
        if rescored:
            msg += f" Re-scored {rescored} candidate(s) automatically."
        flash(msg, "success")
        return redirect(url_for("jobs_page"))

    @app.route("/jobs/<int:job_id>/rescreen", methods=["POST"])
    def rescreen_job_route(job_id: int):
        db_path = app.config["DATABASE_PATH"]
        job = db.get_job(db_path, job_id)
        if not job:
            abort(404)
        count = _rescore_job_cohort(app, job_id)
        flash(f"Re-screened {count} candidate(s) against '{job['title']}'.", "success")
        return redirect(url_for("rankings_page", job_id=job_id))

    @app.route("/jobs/<int:job_id>/delete", methods=["POST"])
    def delete_job_route(job_id: int):
        db_path = app.config["DATABASE_PATH"]
        job = db.get_job(db_path, job_id)
        if not job:
            abort(404)
        delete_candidates = request.form.get("delete_candidates") == "1"
        if delete_candidates:
            linked = db.list_candidates(db_path, job_id=job_id)
            upload_dir = Path(app.config["UPLOAD_FOLDER"]).resolve()
            for cand in linked:
                stored = cand.get("stored_filename", "")
                if stored:
                    target = (upload_dir / stored).resolve()
                    if target.parent == upload_dir and target.exists():
                        target.unlink(missing_ok=True)
        db.delete_job(db_path, job_id, delete_candidates=delete_candidates)
        flash(f"Deleted job '{job['title']}'.", "info")
        return redirect(url_for("jobs_page"))

    # ------------------------------------------------------------------
    # Module 3 & 4: Resume Upload & AI Analysis Pipeline
    # ------------------------------------------------------------------
    @app.route("/upload", methods=["GET", "POST"])
    def upload_page():
        db_path = app.config["DATABASE_PATH"]
        jobs = db.list_jobs(db_path)

        if request.method == "GET":
            selected_job_id = request.args.get("job_id", type=int)
            if selected_job_id is None and jobs:
                selected_job_id = jobs[0]["id"]
            recent_events = db.get_recent_upload_events(db_path, limit=10)
            return render_template(
                "upload.html",
                jobs=jobs,
                selected_job_id=selected_job_id,
                recent_events=recent_events,
                max_file_mb=int(app.config["MAX_FILE_SIZE_BYTES"] / (1024 * 1024)),
                active_page="upload",
            )

        # POST: Handle single or multiple PDF uploads
        wants_json = (
            request.headers.get("X-Requested-With") == "XMLHttpRequest"
            or "application/json" in request.headers.get("Accept", "")
        )

        job_id = request.form.get("job_id", type=int)
        job = db.get_job(db_path, job_id) if job_id else None
        if not job:
            err_msg = "Please select or create a Job Description before uploading resumes."
            if wants_json:
                return jsonify({"ok": False, "error": err_msg}), 400
            flash(err_msg, "danger")
            return redirect(url_for("upload_page"))

        files = [f for f in request.files.getlist("resumes") if f and f.filename]
        if not files:
            err_msg = "Please select at least one PDF resume to upload."
            if wants_json:
                return jsonify({"ok": False, "error": err_msg}), 400
            flash(err_msg, "danger")
            return redirect(url_for("upload_page", job_id=job_id))

        upload_dir = Path(app.config["UPLOAD_FOLDER"])
        upload_dir.mkdir(parents=True, exist_ok=True)
        max_bytes = int(app.config["MAX_FILE_SIZE_BYTES"])
        min_words = int(app.config["MIN_RESUME_WORDS"])

        processed: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []
        created_ids: list[int] = []

        for file_storage in files:
            original_name = secure_filename(file_storage.filename) or file_storage.filename
            try:
                raw_bytes = validate_pdf_stream(file_storage.stream, original_name, max_bytes)
                extracted = extract_text_from_pdf(raw_bytes, original_name, min_words=min_words)

                # Save validated PDF on disk using UUID name to prevent collisions/traversal
                stored_name = f"{uuid.uuid4().hex}.pdf"
                save_path = upload_dir / stored_name
                save_path.write_bytes(raw_bytes)

                candidate_name = extract_candidate_name(extracted.text, original_name)
                candidate_email = extract_email(extracted.text)
                cleaned_text = clean_text_for_nlp(extracted.text)

                candidate_id = db.create_candidate(
                    db_path,
                    {
                        "name": candidate_name,
                        "email": candidate_email,
                        "resume_filename": original_name,
                        "stored_filename": stored_name,
                        "job_id": job["id"],
                        "job_title": job["title"],
                        "extracted_text": extracted.text,
                        "cleaned_text": cleaned_text,
                        "word_count": extracted.word_count,
                    },
                )
                created_ids.append(candidate_id)
                db.log_upload_event(
                    db_path,
                    filename=original_name,
                    status="success",
                    message=f"Extracted {extracted.word_count} words ({extracted.page_count} page(s)).",
                    job_id=job["id"],
                    job_title=job["title"],
                )
            except PDFProcessingError as exc:
                errors.append({"filename": original_name, "error": str(exc)})
                db.log_upload_event(
                    db_path,
                    filename=original_name,
                    status="error",
                    message=str(exc),
                    job_id=job["id"],
                    job_title=job["title"],
                )
            except Exception as exc:
                msg = f"Unexpected error processing '{original_name}': {exc}"
                errors.append({"filename": original_name, "error": msg})
                db.log_upload_event(
                    db_path,
                    filename=original_name,
                    status="error",
                    message=msg,
                    job_id=job["id"],
                    job_title=job["title"],
                )

        # Re-score the full job cohort so TF-IDF cosine similarity is consistent across all candidates
        if created_ids:
            _rescore_job_cohort(app, job["id"])
            for cid in created_ids:
                cand = db.get_candidate(db_path, cid)
                if cand:
                    processed.append(
                        {
                            "id": cand["id"],
                            "name": cand["name"],
                            "email": cand["email"],
                            "filename": cand["resume_filename"],
                            "match_score": cand["match_score"],
                            "ats_score": cand.get("ats_score", 0.0),
                            "text_similarity": cand["text_similarity"],
                            "skill_coverage": cand["skill_coverage"],
                            "match_tier": cand["match_tier"],
                            "matched_count": len(cand["matched_skills"]),
                            "missing_count": len(cand["missing_skills"]),
                            "profile_url": url_for("candidate_detail", candidate_id=cand["id"]),
                        }
                    )
            processed.sort(key=lambda item: item["match_score"], reverse=True)

        if wants_json:
            return jsonify(
                {
                    "ok": len(processed) > 0,
                    "job_id": job["id"],
                    "job_title": job["title"],
                    "processed": processed,
                    "errors": errors,
                    "rankings_url": url_for("rankings_page", job_id=job["id"]),
                }
            ), (200 if processed or not errors else 400)

        if processed:
            flash(
                f"Successfully analyzed {len(processed)} resume(s) for '{job['title']}'.",
                "success",
            )
        if errors:
            for err in errors:
                flash(f"Skipped: {err['error']}", "warning")

        if processed:
            return redirect(url_for("rankings_page", job_id=job["id"]))
        return redirect(url_for("upload_page", job_id=job["id"]))

    # ------------------------------------------------------------------
    # Module 5: Candidate Ranking & Individual Profile
    # ------------------------------------------------------------------
    @app.route("/rankings")
    def rankings_page():
        db_path = app.config["DATABASE_PATH"]
        jobs = db.list_jobs(db_path)

        job_id = request.args.get("job_id", type=int)
        search = request.args.get("q", "").strip()
        tier = request.args.get("tier", "").strip()
        status = request.args.get("status", "").strip()
        sort_by = request.args.get("sort", "score_desc").strip()

        candidates = db.list_candidates(
            db_path,
            job_id=job_id,
            search=search,
            tier=tier,
            status=status,
            sort_by=sort_by,
        )

        # Assign display rank numbers based on true descending score order per view
        for idx, cand in enumerate(candidates, start=1):
            cand["rank"] = idx

        selected_job = db.get_job(db_path, job_id) if job_id else None

        return render_template(
            "rankings.html",
            candidates=candidates,
            jobs=jobs,
            selected_job=selected_job,
            filters={
                "job_id": job_id,
                "q": search,
                "tier": tier,
                "status": status,
                "sort": sort_by,
            },
            active_page="rankings",
        )

    @app.route("/candidates/<int:candidate_id>")
    def candidate_detail(candidate_id: int):
        db_path = app.config["DATABASE_PATH"]
        candidate = db.get_candidate(db_path, candidate_id)
        if not candidate:
            abort(404)

        job = db.get_job(db_path, candidate["job_id"]) if candidate.get("job_id") else None

        # Determine candidate rank within their job cohort
        cohort = db.list_candidates(db_path, job_id=candidate["job_id"], sort_by="score_desc")
        rank = 1
        for idx, item in enumerate(cohort, start=1):
            if item["id"] == candidate_id:
                rank = idx
                break

        sim_weighted = round(Config.TEXT_SIMILARITY_WEIGHT * float(candidate["text_similarity"]), 2)
        skill_weighted = round(Config.SKILL_COVERAGE_WEIGHT * float(candidate["skill_coverage"]), 2)
        ats_breakdown = candidate.get("ats_breakdown") or compute_ats_score(
            candidate.get("extracted_text", ""),
            float(candidate["text_similarity"]),
            float(candidate["skill_coverage"]),
            word_count=candidate.get("word_count"),
        )
        profile_breakdown = candidate.get("profile_breakdown") or compute_profile_breakdown(
            candidate.get("extracted_text", ""),
            candidate.get("matched_skills", []),
            candidate.get("extra_skills", []),
            float(candidate["skill_coverage"]),
        )

        return render_template(
            "candidate_detail.html",
            candidate=candidate,
            job=job,
            rank=rank,
            cohort_size=len(cohort),
            sim_weighted=sim_weighted,
            skill_weighted=skill_weighted,
            ats_breakdown=ats_breakdown,
            profile_breakdown=profile_breakdown,
            matched_categorized=categorize_skills(candidate["matched_skills"]),
            extra_categorized=categorize_skills(candidate["extra_skills"]),
            active_page="rankings",
        )

    @app.route("/candidates/<int:candidate_id>/review", methods=["POST"])
    def update_candidate_review_route(candidate_id: int):
        db_path = app.config["DATABASE_PATH"]
        if not db.get_candidate(db_path, candidate_id):
            abort(404)
        status = request.form.get("status", "New").strip()
        if status not in VALID_REVIEW_STATUSES:
            status = "New"
        notes = request.form.get("notes", "").strip()
        db.update_candidate_review(db_path, candidate_id, status, notes)
        flash("Candidate review status and notes saved.", "success")
        return redirect(url_for("candidate_detail", candidate_id=candidate_id))

    @app.route("/candidates/<int:candidate_id>/delete", methods=["POST"])
    def delete_candidate_route(candidate_id: int):
        db_path = app.config["DATABASE_PATH"]
        removed = db.delete_candidate(db_path, candidate_id)
        if not removed:
            abort(404)
        stored = removed.get("stored_filename", "")
        if stored:
            upload_dir = Path(app.config["UPLOAD_FOLDER"]).resolve()
            target = (upload_dir / stored).resolve()
            if target.parent == upload_dir and target.exists():
                target.unlink(missing_ok=True)
        # Re-score remaining candidates in the same job cohort
        if removed.get("job_id"):
            _rescore_job_cohort(app, removed["job_id"])
        flash(f"Removed candidate '{removed['name']}'.", "info")
        next_job_id = request.form.get("redirect_job_id", type=int) or removed.get("job_id")
        return redirect(url_for("rankings_page", job_id=next_job_id) if next_job_id else url_for("rankings_page"))

    @app.route("/candidates/<int:candidate_id>/resume")
    def download_candidate_resume(candidate_id: int):
        db_path = app.config["DATABASE_PATH"]
        candidate = db.get_candidate(db_path, candidate_id)
        if not candidate:
            abort(404)

        stored = candidate.get("stored_filename", "")
        upload_dir = Path(app.config["UPLOAD_FOLDER"]).resolve()
        target = (upload_dir / stored).resolve()
        if not stored or target.parent != upload_dir or not target.exists():
            flash("Original PDF file is no longer available on disk.", "warning")
            return redirect(url_for("candidate_detail", candidate_id=candidate_id))

        as_attachment = request.args.get("download") == "1"
        return send_from_directory(
            str(upload_dir),
            stored,
            mimetype="application/pdf",
            as_attachment=as_attachment,
            download_name=candidate["resume_filename"],
        )

    # ------------------------------------------------------------------
    # Module 6: Reports, Analytics & CSV Export
    # ------------------------------------------------------------------
    @app.route("/reports")
    def reports_page():
        db_path = app.config["DATABASE_PATH"]
        jobs = db.list_jobs(db_path)
        job_id = request.args.get("job_id", type=int)
        selected_job = db.get_job(db_path, job_id) if job_id else None

        candidates = db.list_candidates(db_path, job_id=job_id, sort_by="score_desc")
        for idx, cand in enumerate(candidates, start=1):
            cand["rank"] = idx

        stats = _build_report_stats(candidates)

        # Pre-select top 2 (or up to 3) candidates for instant comparison preview
        default_compare_ids = [c["id"] for c in candidates[:3]]

        return render_template(
            "reports.html",
            jobs=jobs,
            selected_job=selected_job,
            candidates=candidates,
            stats=stats,
            default_compare_ids=default_compare_ids,
            active_page="reports",
        )

    @app.route("/reports/export")
    def export_csv():
        db_path = app.config["DATABASE_PATH"]
        job_id = request.args.get("job_id", type=int)
        tier = request.args.get("tier", "").strip()
        search = request.args.get("q", "").strip()

        candidates = db.list_candidates(
            db_path,
            job_id=job_id,
            tier=tier,
            search=search,
            sort_by="score_desc",
        )

        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(
            [
                "Rank",
                "Candidate ID",
                "Candidate Name",
                "Email",
                "Resume Filename",
                "Job Title",
                "Final Match Score (%)",
                "ATS Score (%)",
                "Text Similarity (%)",
                "Skill Coverage (%)",
                "Technical Score",
                "Communication Score",
                "Experience Score",
                "Match Tier",
                "Matched Skills",
                "Missing Skills",
                "Review Status",
                "Upload Date (UTC)",
            ]
        )

        for idx, c in enumerate(candidates, start=1):
            pb = c.get("profile_breakdown") or {}
            writer.writerow(
                [
                    idx,
                    c["id"],
                    _sanitize_csv_cell(c["name"]),
                    _sanitize_csv_cell(c["email"]),
                    _sanitize_csv_cell(c["resume_filename"]),
                    _sanitize_csv_cell(c["job_title"]),
                    f"{float(c['match_score']):.2f}",
                    f"{float(c.get('ats_score', 0.0)):.2f}",
                    f"{float(c['text_similarity']):.2f}",
                    f"{float(c['skill_coverage']):.2f}",
                    f"{float(pb.get('technical', 0.0)):.1f}",
                    f"{float(pb.get('communication', 0.0)):.1f}",
                    f"{float(pb.get('experience', 0.0)):.1f}",
                    _sanitize_csv_cell(c["match_tier"]),
                    _sanitize_csv_cell(", ".join(c["matched_skills"])),
                    _sanitize_csv_cell(", ".join(c["missing_skills"])),
                    _sanitize_csv_cell(c["status"]),
                    _sanitize_csv_cell(c["upload_date"]),
                ]
            )

        suffix = f"job_{job_id}" if job_id else "all_candidates"
        filename = f"hiresmart_ai_report_{suffix}.csv"

        return Response(
            output.getvalue(),
            mimetype="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    # ------------------------------------------------------------------
    # JSON APIs (Interactive UI helpers)
    # ------------------------------------------------------------------
    @app.route("/api/extract-skills", methods=["POST"])
    def api_extract_skills():
        payload = request.get_json(silent=True) or {}
        text = str(payload.get("description", ""))
        skills = extract_skills(text)
        return jsonify(
            {
                "skills": skills,
                "categorized": categorize_skills(skills),
                "count": len(skills),
            }
        )

    @app.route("/api/dashboard-stats")
    def api_dashboard_stats():
        metrics = db.get_dashboard_metrics(app.config["DATABASE_PATH"])
        return jsonify(metrics)

    @app.route("/api/candidates")
    def api_candidates():
        job_id = request.args.get("job_id", type=int)
        candidates = db.list_candidates(app.config["DATABASE_PATH"], job_id=job_id)
        for idx, cand in enumerate(candidates, start=1):
            cand["rank"] = idx
            # Keep API payload compact by omitting full raw text
            cand.pop("extracted_text", None)
            cand.pop("cleaned_text", None)
        return jsonify({"candidates": candidates, "count": len(candidates)})

    @app.route("/api/compare")
    def api_compare():
        raw_ids = request.args.get("ids", "")
        ids: list[int] = []
        for token in raw_ids.split(","):
            token = token.strip()
            if token.isdigit():
                val = int(token)
                if val not in ids:
                    ids.append(val)
        ids = ids[:4]  # Compare up to 4 candidates at once

        candidates = db.get_candidates_by_ids(app.config["DATABASE_PATH"], ids)
        payload = []
        for c in candidates:
            payload.append(
                {
                    "id": c["id"],
                    "name": c["name"],
                    "email": c["email"],
                    "job_title": c["job_title"],
                    "resume_filename": c["resume_filename"],
                    "match_score": c["match_score"],
                    "ats_score": c.get("ats_score", 0.0),
                    "ats_grade": classify_ats_grade(float(c.get("ats_score", 0.0))),
                    "text_similarity": c["text_similarity"],
                    "skill_coverage": c["skill_coverage"],
                    "profile_breakdown": c.get("profile_breakdown", {}),
                    "similarity_weighted": round(Config.TEXT_SIMILARITY_WEIGHT * float(c["text_similarity"]), 2),
                    "skill_weighted": round(Config.SKILL_COVERAGE_WEIGHT * float(c["skill_coverage"]), 2),
                    "matched_skills": c["matched_skills"],
                    "missing_skills": c["missing_skills"],
                    "extra_skills": c["extra_skills"],
                    "word_count": c["word_count"],
                    "match_tier": c["match_tier"],
                    "status": c["status"],
                    "profile_url": url_for("candidate_detail", candidate_id=c["id"]),
                }
            )
        return jsonify({"candidates": payload})

    @app.route("/api/job-templates")
    def api_job_templates():
        return jsonify({"templates": JOB_TEMPLATES})

    @app.route("/api/load-demo-data", methods=["POST"])
    def api_load_demo_data():
        """Generate realistic sample PDFs (if missing) and run the full AI pipeline."""
        from scripts.generate_samples import generate_sample_resumes

        sample_dir = Path(app.config["SAMPLE_RESUMES_DIR"])
        pdf_paths = generate_sample_resumes(sample_dir)

        db_path = app.config["DATABASE_PATH"]
        template = JOB_TEMPLATES[0]  # Full-Stack Python Developer

        # Reuse existing demo job if already present
        existing_jobs = db.list_jobs(db_path)
        job = next((j for j in existing_jobs if j["title"] == template["title"]), None)
        if not job:
            skills = extract_skills(template["description"])
            job_id = db.create_job(
                db_path,
                template["title"],
                template["description"],
                skills,
                template["department"],
            )
            job = db.get_job(db_path, job_id)

        upload_dir = Path(app.config["UPLOAD_FOLDER"])
        upload_dir.mkdir(parents=True, exist_ok=True)

        existing_filenames = {
            c["resume_filename"] for c in db.list_candidates(db_path, job_id=job["id"])
        }

        added = 0
        for pdf_path in pdf_paths:
            if pdf_path.name in existing_filenames:
                continue
            raw_bytes = pdf_path.read_bytes()
            extracted = extract_text_from_pdf(raw_bytes, pdf_path.name, min_words=5)
            stored_name = f"{uuid.uuid4().hex}.pdf"
            (upload_dir / stored_name).write_bytes(raw_bytes)

            db.create_candidate(
                db_path,
                {
                    "name": extract_candidate_name(extracted.text, pdf_path.name),
                    "email": extract_email(extracted.text),
                    "resume_filename": pdf_path.name,
                    "stored_filename": stored_name,
                    "job_id": job["id"],
                    "job_title": job["title"],
                    "extracted_text": extracted.text,
                    "cleaned_text": clean_text_for_nlp(extracted.text),
                    "word_count": extracted.word_count,
                },
            )
            db.log_upload_event(
                db_path,
                filename=pdf_path.name,
                status="success",
                message=f"Demo resume analyzed ({extracted.word_count} words).",
                job_id=job["id"],
                job_title=job["title"],
            )
            added += 1

        if added:
            _rescore_job_cohort(app, job["id"])

        return jsonify(
            {
                "ok": True,
                "job_id": job["id"],
                "added": added,
                "message": (
                    f"Loaded {added} sample candidate(s) for '{job['title']}'."
                    if added
                    else f"Sample candidates for '{job['title']}' are already loaded."
                ),
            }
        )

    # ------------------------------------------------------------------
    # Error Handlers
    # ------------------------------------------------------------------
    @app.errorhandler(404)
    def handle_404(error):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Resource not found."}), 404
        return (
            render_template(
                "error.html",
                code=404,
                title="Page Not Found",
                message="The page or candidate record you requested could not be found.",
                active_page="",
            ),
            404,
        )

    @app.errorhandler(413)
    def handle_413(error):
        msg = "Total upload size exceeds the 50 MB request limit. Please upload fewer or smaller PDFs."
        if request.path.startswith("/api/") or request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return jsonify({"ok": False, "error": msg}), 413
        flash(msg, "danger")
        return redirect(url_for("upload_page"))

    @app.errorhandler(500)
    def handle_500(error):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Internal server error."}), 500
        return (
            render_template(
                "error.html",
                code=500,
                title="Something Went Wrong",
                message="An unexpected error occurred while processing your request. Please try again.",
                active_page="",
            ),
            500,
        )

    return app


app = create_app()

if __name__ == "__main__":
    print(f"\n  {Config.APP_NAME} — {Config.APP_SUBTITLE}")
    print(f"  Running on http://{Config.HOST}:{Config.PORT}\n")
    app.run(host=Config.HOST, port=Config.PORT, debug=Config.DEBUG)
