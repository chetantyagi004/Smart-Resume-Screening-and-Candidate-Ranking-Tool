"""SQLite database initialization and data-access layer for HireSmart AI."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def _utc_now_iso() -> str:
    """Return current UTC timestamp formatted for display and sorting."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


@contextmanager
def get_connection(db_path: Path | str) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection with row dict access, foreign keys, and guaranteed close."""
    conn = sqlite3.connect(str(db_path), timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
    finally:
        conn.close()


def init_db(db_path: Path | str) -> None:
    """Create application tables and indexes if they do not already exist."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                department TEXT DEFAULT '',
                description TEXT NOT NULL,
                required_skills TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 1
            );

            CREATE TABLE IF NOT EXISTS candidates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL DEFAULT 'Not detected',
                resume_filename TEXT NOT NULL,
                stored_filename TEXT NOT NULL,
                job_id INTEGER,
                job_title TEXT NOT NULL,
                match_score REAL NOT NULL DEFAULT 0.0,
                text_similarity REAL NOT NULL DEFAULT 0.0,
                skill_coverage REAL NOT NULL DEFAULT 0.0,
                ats_score REAL NOT NULL DEFAULT 0.0,
                ats_breakdown TEXT NOT NULL DEFAULT '{}',
                profile_breakdown TEXT NOT NULL DEFAULT '{}',
                matched_skills TEXT NOT NULL DEFAULT '[]',
                missing_skills TEXT NOT NULL DEFAULT '[]',
                extra_skills TEXT NOT NULL DEFAULT '[]',
                top_matching_terms TEXT NOT NULL DEFAULT '[]',
                extracted_text TEXT NOT NULL DEFAULT '',
                cleaned_text TEXT NOT NULL DEFAULT '',
                word_count INTEGER NOT NULL DEFAULT 0,
                match_tier TEXT NOT NULL DEFAULT 'Low Match',
                status TEXT NOT NULL DEFAULT 'New',
                notes TEXT NOT NULL DEFAULT '',
                upload_date TEXT NOT NULL,
                FOREIGN KEY (job_id) REFERENCES jobs(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS upload_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                job_id INTEGER,
                job_title TEXT DEFAULT '',
                status TEXT NOT NULL,
                message TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_candidates_job_id
                ON candidates(job_id);
            CREATE INDEX IF NOT EXISTS idx_candidates_match_score
                ON candidates(match_score DESC);
            CREATE INDEX IF NOT EXISTS idx_upload_events_status
                ON upload_events(status);
            """
        )
        # Lightweight forward-compatible schema migration for existing DB files
        existing_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(candidates)").fetchall()
        }
        if "ats_score" not in existing_cols:
            conn.execute("ALTER TABLE candidates ADD COLUMN ats_score REAL NOT NULL DEFAULT 0.0")
        if "ats_breakdown" not in existing_cols:
            conn.execute("ALTER TABLE candidates ADD COLUMN ats_breakdown TEXT NOT NULL DEFAULT '{}'")
        if "profile_breakdown" not in existing_cols:
            conn.execute("ALTER TABLE candidates ADD COLUMN profile_breakdown TEXT NOT NULL DEFAULT '{}'")
        conn.commit()


def _safe_json_loads(raw: str | None) -> list[Any]:
    """Decode JSON list safely, returning an empty list on invalid data."""
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, list) else []
    except (TypeError, json.JSONDecodeError):
        return []


def _safe_json_dict(raw: str | None) -> dict[str, Any]:
    """Decode JSON dict safely, returning an empty dict on invalid data."""
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except (TypeError, json.JSONDecodeError):
        return {}


def _deserialize_job(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    data = dict(row)
    data["required_skills"] = _safe_json_loads(data.get("required_skills"))
    data["is_active"] = bool(data.get("is_active", 1))
    return data


def _deserialize_candidate(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    data = dict(row)
    data["matched_skills"] = _safe_json_loads(data.get("matched_skills"))
    data["missing_skills"] = _safe_json_loads(data.get("missing_skills"))
    data["extra_skills"] = _safe_json_loads(data.get("extra_skills"))
    data["top_matching_terms"] = _safe_json_loads(data.get("top_matching_terms"))
    data["ats_breakdown"] = _safe_json_dict(data.get("ats_breakdown"))
    data["profile_breakdown"] = _safe_json_dict(data.get("profile_breakdown"))
    return data


# ---------------------------------------------------------------------------
# Jobs CRUD
# ---------------------------------------------------------------------------

def create_job(
    db_path: Path | str,
    title: str,
    description: str,
    required_skills: list[str],
    department: str = "",
) -> int:
    """Insert a new job description and return its ID."""
    now = _utc_now_iso()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO jobs (title, department, description, required_skills, created_at, updated_at, is_active)
            VALUES (?, ?, ?, ?, ?, ?, 1)
            """,
            (title.strip(), department.strip(), description.strip(), json.dumps(required_skills), now, now),
        )
        conn.commit()
        return int(cursor.lastrowid)


def update_job(
    db_path: Path | str,
    job_id: int,
    title: str,
    description: str,
    required_skills: list[str],
    department: str = "",
) -> bool:
    """Update an existing job description."""
    now = _utc_now_iso()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            UPDATE jobs
            SET title = ?, department = ?, description = ?, required_skills = ?, updated_at = ?
            WHERE id = ?
            """,
            (title.strip(), department.strip(), description.strip(), json.dumps(required_skills), now, job_id),
        )
        conn.execute(
            "UPDATE candidates SET job_title = ? WHERE job_id = ?",
            (title.strip(), job_id),
        )
        conn.commit()
        return cursor.rowcount > 0


def delete_job(db_path: Path | str, job_id: int, delete_candidates: bool = False) -> bool:
    """Delete a job description (optionally deleting its linked candidates)."""
    with get_connection(db_path) as conn:
        if delete_candidates:
            conn.execute("DELETE FROM candidates WHERE job_id = ?", (job_id,))
        cursor = conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
        conn.commit()
        return cursor.rowcount > 0


def get_job(db_path: Path | str, job_id: int) -> dict[str, Any] | None:
    """Fetch a single job by ID."""
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return _deserialize_job(row)


def list_jobs(db_path: Path | str) -> list[dict[str, Any]]:
    """List all jobs with candidate counts and average scores."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                j.*,
                COUNT(c.id) AS candidate_count,
                COALESCE(ROUND(AVG(c.match_score), 2), 0.0) AS avg_score,
                COALESCE(ROUND(MAX(c.match_score), 2), 0.0) AS top_score
            FROM jobs j
            LEFT JOIN candidates c ON c.job_id = j.id
            GROUP BY j.id
            ORDER BY j.updated_at DESC, j.id DESC
            """
        ).fetchall()
        results = []
        for row in rows:
            item = _deserialize_job(row)
            if item:
                results.append(item)
        return results


# ---------------------------------------------------------------------------
# Candidates CRUD
# ---------------------------------------------------------------------------

def create_candidate(db_path: Path | str, payload: dict[str, Any]) -> int:
    """Insert a screened candidate record and return its ID."""
    now = payload.get("upload_date") or _utc_now_iso()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO candidates (
                name, email, resume_filename, stored_filename, job_id, job_title,
                match_score, text_similarity, skill_coverage,
                ats_score, ats_breakdown, profile_breakdown,
                matched_skills, missing_skills, extra_skills, top_matching_terms,
                extracted_text, cleaned_text, word_count, match_tier,
                status, notes, upload_date
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                payload["name"],
                payload.get("email", "Not detected"),
                payload["resume_filename"],
                payload["stored_filename"],
                payload.get("job_id"),
                payload["job_title"],
                round(float(payload.get("match_score", 0.0)), 2),
                round(float(payload.get("text_similarity", 0.0)), 2),
                round(float(payload.get("skill_coverage", 0.0)), 2),
                round(float(payload.get("ats_score", 0.0)), 2),
                json.dumps(payload.get("ats_breakdown", {})),
                json.dumps(payload.get("profile_breakdown", {})),
                json.dumps(payload.get("matched_skills", [])),
                json.dumps(payload.get("missing_skills", [])),
                json.dumps(payload.get("extra_skills", [])),
                json.dumps(payload.get("top_matching_terms", [])),
                payload.get("extracted_text", ""),
                payload.get("cleaned_text", ""),
                int(payload.get("word_count", 0)),
                payload.get("match_tier", "Low Match"),
                payload.get("status", "New"),
                payload.get("notes", ""),
                now,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def update_candidate_scores(
    db_path: Path | str,
    candidate_id: int,
    score_data: dict[str, Any],
) -> bool:
    """Update a candidate's scoring columns (used when re-screening a job cohort)."""
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            UPDATE candidates
            SET match_score = ?,
                text_similarity = ?,
                skill_coverage = ?,
                ats_score = ?,
                ats_breakdown = ?,
                profile_breakdown = ?,
                matched_skills = ?,
                missing_skills = ?,
                extra_skills = ?,
                top_matching_terms = ?,
                match_tier = ?
            WHERE id = ?
            """,
            (
                round(float(score_data["match_score"]), 2),
                round(float(score_data["text_similarity"]), 2),
                round(float(score_data["skill_coverage"]), 2),
                round(float(score_data.get("ats_score", 0.0)), 2),
                json.dumps(score_data.get("ats_breakdown", {})),
                json.dumps(score_data.get("profile_breakdown", {})),
                json.dumps(score_data.get("matched_skills", [])),
                json.dumps(score_data.get("missing_skills", [])),
                json.dumps(score_data.get("extra_skills", [])),
                json.dumps(score_data.get("top_matching_terms", [])),
                score_data["match_tier"],
                candidate_id,
            ),
        )
        conn.commit()
        return cursor.rowcount > 0


def update_candidate_review(
    db_path: Path | str,
    candidate_id: int,
    status: str,
    notes: str,
) -> bool:
    """Update recruiter review status and notes (does not alter AI score)."""
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            "UPDATE candidates SET status = ?, notes = ? WHERE id = ?",
            (status.strip(), notes.strip(), candidate_id),
        )
        conn.commit()
        return cursor.rowcount > 0


def delete_candidate(db_path: Path | str, candidate_id: int) -> dict[str, Any] | None:
    """Delete a candidate record and return the removed record (for disk cleanup)."""
    existing = get_candidate(db_path, candidate_id)
    if existing is None:
        return None
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM candidates WHERE id = ?", (candidate_id,))
        conn.commit()
    return existing


def get_candidate(db_path: Path | str, candidate_id: int) -> dict[str, Any] | None:
    """Fetch a single candidate by ID."""
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM candidates WHERE id = ?", (candidate_id,)).fetchone()
        return _deserialize_candidate(row)


def list_candidates(
    db_path: Path | str,
    job_id: int | None = None,
    search: str = "",
    tier: str = "",
    status: str = "",
    sort_by: str = "score_desc",
) -> list[dict[str, Any]]:
    """Query candidates with optional filtering and sorting."""
    clauses: list[str] = []
    params: list[Any] = []

    if job_id is not None:
        clauses.append("job_id = ?")
        params.append(job_id)

    if tier:
        clauses.append("match_tier = ?")
        params.append(tier)

    if status:
        clauses.append("status = ?")
        params.append(status)

    if search.strip():
        like = f"%{search.strip()}%"
        clauses.append(
            "(name LIKE ? OR email LIKE ? OR job_title LIKE ? OR resume_filename LIKE ? "
            "OR matched_skills LIKE ? OR missing_skills LIKE ?)"
        )
        params.extend([like, like, like, like, like, like])

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    order_map = {
        "score_desc": "match_score DESC, skill_coverage DESC, text_similarity DESC, id ASC",
        "score_asc": "match_score ASC, skill_coverage ASC, id ASC",
        "ats_desc": "ats_score DESC, match_score DESC, id ASC",
        "skill_desc": "skill_coverage DESC, match_score DESC, id ASC",
        "similarity_desc": "text_similarity DESC, match_score DESC, id ASC",
        "newest": "upload_date DESC, id DESC",
        "name_asc": "LOWER(name) ASC, match_score DESC",
    }
    order_sql = order_map.get(sort_by, order_map["score_desc"])

    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"SELECT * FROM candidates {where_sql} ORDER BY {order_sql}",
            params,
        ).fetchall()
        results = []
        for row in rows:
            item = _deserialize_candidate(row)
            if item:
                results.append(item)
        return results


def get_candidates_by_ids(db_path: Path | str, candidate_ids: list[int]) -> list[dict[str, Any]]:
    """Fetch multiple candidates by ID list for side-by-side comparison."""
    if not candidate_ids:
        return []
    placeholders = ",".join("?" for _ in candidate_ids)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"SELECT * FROM candidates WHERE id IN ({placeholders}) ORDER BY match_score DESC",
            candidate_ids,
        ).fetchall()
        return [item for row in rows if (item := _deserialize_candidate(row)) is not None]


# ---------------------------------------------------------------------------
# Upload Event Log & Dashboard Aggregations
# ---------------------------------------------------------------------------

def log_upload_event(
    db_path: Path | str,
    filename: str,
    status: str,
    message: str = "",
    job_id: int | None = None,
    job_title: str = "",
) -> None:
    """Record a resume upload attempt (success or rejected)."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO upload_events (filename, job_id, job_title, status, message, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (filename, job_id, job_title, status, message, _utc_now_iso()),
        )
        conn.commit()


def get_recent_upload_events(db_path: Path | str, limit: int = 8) -> list[dict[str, Any]]:
    """Fetch recent upload activity log entries."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM upload_events ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_dashboard_metrics(db_path: Path | str) -> dict[str, Any]:
    """Compute core KPI metrics and chart datasets for the HR Dashboard."""
    with get_connection(db_path) as conn:
        total_events = conn.execute("SELECT COUNT(*) FROM upload_events").fetchone()[0]
        failed_uploads = conn.execute(
            "SELECT COUNT(*) FROM upload_events WHERE status = 'error'"
        ).fetchone()[0]

        agg = conn.execute(
            """
            SELECT
                COUNT(*) AS total_candidates,
                COALESCE(ROUND(AVG(match_score), 1), 0.0) AS avg_score,
                COALESCE(ROUND(MAX(match_score), 1), 0.0) AS max_score,
                COALESCE(ROUND(AVG(ats_score), 1), 0.0) AS avg_ats_score,
                COALESCE(ROUND(AVG(text_similarity), 1), 0.0) AS avg_similarity,
                COALESCE(ROUND(AVG(skill_coverage), 1), 0.0) AS avg_skill_coverage
            FROM candidates
            """
        ).fetchone()

        # Aggregate Technical / Communication / Experience pillar averages for pie chart
        pillar_rows = conn.execute("SELECT profile_breakdown FROM candidates").fetchall()
        tech_vals, comm_vals, exp_vals = [], [], []
        for pr in pillar_rows:
            pd = _safe_json_dict(pr["profile_breakdown"])
            if pd:
                tech_vals.append(float(pd.get("technical", 0.0)))
                comm_vals.append(float(pd.get("communication", 0.0)))
                exp_vals.append(float(pd.get("experience", 0.0)))

        avg_tech = round(sum(tech_vals) / len(tech_vals), 1) if tech_vals else 0.0
        avg_comm = round(sum(comm_vals) / len(comm_vals), 1) if comm_vals else 0.0
        avg_exp = round(sum(exp_vals) / len(exp_vals), 1) if exp_vals else 0.0
        pillar_total = avg_tech + avg_comm + avg_exp
        if pillar_total > 0:
            tech_share = round((avg_tech / pillar_total) * 100.0, 1)
            comm_share = round((avg_comm / pillar_total) * 100.0, 1)
            exp_share = round(max(0.0, 100.0 - tech_share - comm_share), 1)
        else:
            tech_share = comm_share = exp_share = 0.0

        pillar_summary = {
            "technical": avg_tech,
            "communication": avg_comm,
            "experience": avg_exp,
            "technical_pct": tech_share,
            "communication_pct": comm_share,
            "experience_pct": exp_share,
        }

        total_jobs = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]

        total_candidates = int(agg["total_candidates"])
        total_uploaded = max(int(total_events), total_candidates)

        # Tier distribution
        tier_rows = conn.execute(
            "SELECT match_tier, COUNT(*) AS cnt FROM candidates GROUP BY match_tier"
        ).fetchall()
        tier_counts = {
            "Strong Match": 0,
            "Good Match": 0,
            "Fair Match": 0,
            "Low Match": 0,
        }
        for row in tier_rows:
            if row["match_tier"] in tier_counts:
                tier_counts[row["match_tier"]] = int(row["cnt"])

        # Score histogram buckets (0-20, 20-40, 40-60, 60-80, 80-100)
        score_rows = conn.execute("SELECT match_score FROM candidates").fetchall()
        buckets = [0, 0, 0, 0, 0]
        for row in score_rows:
            val = float(row["match_score"])
            if val < 20:
                buckets[0] += 1
            elif val < 40:
                buckets[1] += 1
            elif val < 60:
                buckets[2] += 1
            elif val < 80:
                buckets[3] += 1
            else:
                buckets[4] += 1

        # Average score per job
        job_stats_rows = conn.execute(
            """
            SELECT
                job_title,
                COUNT(*) AS cnt,
                ROUND(AVG(match_score), 1) AS avg_score
            FROM candidates
            GROUP BY job_title
            ORDER BY avg_score DESC
            LIMIT 6
            """
        ).fetchall()

        job_chart = {
            "labels": [r["job_title"] for r in job_stats_rows],
            "avg_scores": [float(r["avg_score"]) for r in job_stats_rows],
            "counts": [int(r["cnt"]) for r in job_stats_rows],
        }

        return {
            "total_uploaded": total_uploaded,
            "total_analyzed": total_candidates,
            "failed_uploads": int(failed_uploads),
            "total_jobs": int(total_jobs),
            "avg_score": float(agg["avg_score"]),
            "max_score": float(agg["max_score"]),
            "avg_ats_score": float(agg["avg_ats_score"]),
            "avg_similarity": float(agg["avg_similarity"]),
            "avg_skill_coverage": float(agg["avg_skill_coverage"]),
            "pillar_summary": pillar_summary,
            "tier_counts": tier_counts,
            "score_buckets": buckets,
            "job_chart": job_chart,
        }
