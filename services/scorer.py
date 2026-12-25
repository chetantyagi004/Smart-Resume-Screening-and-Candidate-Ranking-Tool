"""Explainable AI resume scoring, ATS readiness, and pillar analytics engine.

Scoring Formula (strictly job-related, no protected characteristics):
    Final Match Score = (0.60 × Text Similarity %) + (0.40 × Required Skill Coverage %)

ATS Readiness Score (100-point transparent rubric):
    - Standard Resume Sections Present : up to 25 pts
    - Contact Parseability             : up to 15 pts (email, phone, profile link)
    - Impact Metrics & Optimal Length  : up to 15 pts (quantified results, 150–1200 words)
    - Job Skill & Keyword Alignment    : up to 45 pts (27 pts skills + 18 pts TF-IDF sim)

Profile Pillar Breakdown (Technical / Communication / Experience):
    Computed from objective resume signals and normalized to 100% for pie chart display.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import Config
from services.nlp_processor import (
    ALIAS_TO_CANONICAL,
    SKILL_TO_CATEGORY,
    clean_text_for_nlp,
    extract_email,
    extract_skills,
    normalize_skill_list,
    normalize_unicode,
    pretty_term,
)

# Regex patterns for objective ATS & pillar signals (no protected attributes)
_PHONE_DETECT_RE = re.compile(r"(?:\+?\d{1,3}[\s.\-]?)?(?:\(?\d{2,4}\)?[\s.\-]?)?\d{3,4}[\s.\-]?\d{4}")
_PROFILE_LINK_RE = re.compile(r"(?:linkedin\.com|github\.com|gitlab\.com|portfolio|behance\.net|kaggle\.com)", re.IGNORECASE)
_QUANT_METRIC_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:%|x|k\b|m\b|\+)|\$\s*\d+", re.IGNORECASE)
_YEARS_EXP_RE = re.compile(r"\b(\d{1,2})\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:experience|exp|working|building|developing|leading|managing)?", re.IGNORECASE)
_DATE_RANGE_RE = re.compile(r"\b(20\d{2}|19\d{2})\s*[-–—to]+\s*(20\d{2}|19\d{2}|present|current|now)\b", re.IGNORECASE)
_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*•▪●◦]|\d+[.)])\s+", re.MULTILINE)

_SECTION_PATTERNS: dict[str, re.Pattern[str]] = {
    "Summary": re.compile(r"\b(?:summary|objective|profile|about\s+me)\b", re.IGNORECASE),
    "Skills": re.compile(r"\b(?:skills|technologies|tech\s+stack|competencies|tools)\b", re.IGNORECASE),
    "Experience": re.compile(r"\b(?:experience|employment|work\s+history|career|internships?)\b", re.IGNORECASE),
    "Education": re.compile(r"\b(?:education|academic|b\.?tech|b\.?sc|m\.?sc|m\.?tech|bachelor|master|degree|university|college)\b", re.IGNORECASE),
    "Projects / Certs": re.compile(r"\b(?:projects?|certifications?|certificates?|achievements?|publications?)\b", re.IGNORECASE),
}

_TECH_ACTION_WORDS = (
    "architected", "built", "developed", "deployed", "implemented", "designed",
    "engineered", "automated", "optimized", "configured", "integrated", "debugged",
    "refactored", "migrated", "containerized", "scripted", "trained", "modeled",
    "analyzed", "tested", "pipeline", "api", "database", "algorithm", "backend", "frontend",
)

_COMM_KEYWORDS = (
    "communication", "communicate", "communicated", "collaboration", "collaborated",
    "cross-functional", "teamwork", "stakeholder", "stakeholders", "presentation",
    "presented", "leadership", "led", "mentored", "mentoring", "coordinated",
    "negotiated", "partnered", "client", "clients", "documentation", "documented",
    "agile", "scrum", "kanban", "workshop", "executive", "report", "reporting",
    "explained", "facilitated", "aligned",
)

_EXP_IMPACT_WORDS = (
    "reduced", "increased", "improved", "delivered", "launched", "scaled",
    "managed", "owned", "spearheaded", "achieved", "streamlined", "accelerated",
    "saved", "generated", "grew", "established", "maintained",
)


def classify_match_tier(score: float) -> str:
    """Assign a transparent human-readable match tier from a percentage score."""
    if score >= Config.TIER_STRONG:
        return "Strong Match"
    if score >= Config.TIER_GOOD:
        return "Good Match"
    if score >= Config.TIER_FAIR:
        return "Fair Match"
    return "Low Match"


def classify_ats_grade(ats_score: float) -> str:
    """Assign a concise ATS readiness label."""
    if ats_score >= 80:
        return "ATS Ready"
    if ats_score >= 60:
        return "Good ATS Fit"
    if ats_score >= 40:
        return "Needs Tuning"
    return "Low ATS Fit"


def _estimate_years_experience(text: str) -> float:
    """Estimate years of work experience from explicit mentions or date ranges."""
    explicit_years = [int(m.group(1)) for m in _YEARS_EXP_RE.finditer(text) if int(m.group(1)) <= 40]
    best_explicit = float(max(explicit_years)) if explicit_years else 0.0

    current_year = datetime.now(timezone.utc).year
    spans: list[tuple[int, int]] = []
    for match in _DATE_RANGE_RE.finditer(text):
        start_yr = int(match.group(1))
        end_raw = match.group(2).lower()
        end_yr = current_year if end_raw in {"present", "current", "now"} else int(end_raw)
        if 1970 <= start_yr <= current_year and start_yr <= end_yr <= current_year + 1:
            spans.append((start_yr, min(end_yr, current_year)))

    range_years = 0.0
    if spans:
        # Merge overlapping spans so parallel roles aren't double-counted
        spans.sort()
        merged: list[list[int]] = [[spans[0][0], spans[0][1]]]
        for s, e in spans[1:]:
            if s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        range_years = float(sum(max(1, e - s) for s, e in merged))

    return min(25.0, max(best_explicit, range_years))


def compute_ats_score(
    raw_text: str,
    text_similarity: float,
    skill_coverage: float,
    word_count: int | None = None,
) -> dict[str, Any]:
    """Compute a transparent 0–100 ATS Readiness Score with check-by-check breakdown."""
    normalized = normalize_unicode(raw_text or "")
    wc = word_count if word_count is not None else len(normalized.split())

    # 1. Standard Resume Sections (25 pts)
    found_sections = [name for name, pat in _SECTION_PATTERNS.items() if pat.search(normalized)]
    missing_sections = [name for name in _SECTION_PATTERNS if name not in found_sections]
    sections_pts = min(25.0, len(found_sections) * 5.0)

    # 2. Contact Parseability (15 pts)
    has_email = extract_email(normalized) != "Not detected"
    has_phone = bool(_PHONE_DETECT_RE.search(normalized))
    has_link = bool(_PROFILE_LINK_RE.search(normalized))
    contact_pts = (8.0 if has_email else 0.0) + (4.0 if has_phone else 0.0) + (3.0 if has_link else 0.0)

    # 3. Impact Metrics & Length (15 pts)
    metric_hits = len(_QUANT_METRIC_RE.findall(normalized))
    metrics_pts = min(8.0, metric_hits * 2.0)
    if 150 <= wc <= 1200:
        length_pts = 7.0
    elif 80 <= wc < 150:
        length_pts = 4.5
    elif wc > 1200:
        length_pts = 5.0
    else:
        length_pts = round((wc / 80.0) * 4.5, 1) if wc > 0 else 0.0
    content_pts = round(min(15.0, metrics_pts + length_pts), 2)

    # 4. JD Skill & Keyword Alignment (45 pts)
    skill_pts = round(0.27 * max(0.0, min(100.0, skill_coverage)), 2)
    sim_pts = round(0.18 * max(0.0, min(100.0, text_similarity)), 2)
    alignment_pts = round(min(45.0, skill_pts + sim_pts), 2)

    total = round(max(0.0, min(100.0, sections_pts + contact_pts + content_pts + alignment_pts)), 2)

    checks = [
        {"label": "Standard Sections", "score": round(sections_pts, 1), "max": 25, "detail": f"{len(found_sections)}/5 detected"},
        {"label": "Contact Info", "score": round(contact_pts, 1), "max": 15, "detail": ", ".join([x for x, ok in [("Email", has_email), ("Phone", has_phone), ("Link", has_link)] if ok]) or "Missing"},
        {"label": "Metrics & Length", "score": round(content_pts, 1), "max": 15, "detail": f"{metric_hits} metric(s), {wc} words"},
        {"label": "JD Alignment", "score": round(alignment_pts, 1), "max": 45, "detail": f"Skills {skill_pts:.1f} + Sim {sim_pts:.1f}"},
    ]

    return {
        "ats_score": total,
        "ats_grade": classify_ats_grade(total),
        "found_sections": found_sections,
        "missing_sections": missing_sections,
        "metric_count": metric_hits,
        "has_email": has_email,
        "has_phone": has_phone,
        "has_link": has_link,
        "checks": checks,
    }


def compute_profile_breakdown(
    raw_text: str,
    matched_skills: list[str],
    extra_skills: list[str],
    skill_coverage: float,
) -> dict[str, Any]:
    """Compute Technical, Communication, and Experience pillar scores and pie shares."""
    normalized = normalize_unicode(raw_text or "")
    low = normalized.lower()

    all_detected_skills = list(dict.fromkeys(matched_skills + extra_skills))
    tech_skills = [
        s for s in all_detected_skills
        if SKILL_TO_CATEGORY.get(ALIAS_TO_CANONICAL.get(s.lower(), s), "Custom") != "Core Professional Skills"
    ]
    comm_skills = [
        s for s in all_detected_skills
        if SKILL_TO_CATEGORY.get(ALIAS_TO_CANONICAL.get(s.lower(), s), "Custom") == "Core Professional Skills"
    ]

    # Technical strength (0–100)
    tech_action_hits = sum(
        1 for w in _TECH_ACTION_WORDS if re.search(rf"\b{re.escape(w)}\b", low)
    )
    tech_raw = (
        min(45.0, len(tech_skills) * 3.5)
        + (0.35 * max(0.0, min(100.0, skill_coverage)))
        + min(20.0, tech_action_hits * 2.5)
    )
    tech_score = round(max(0.0, min(100.0, tech_raw)), 1)

    # Communication strength (0–100)
    comm_keyword_hits = sum(
        1 for w in _COMM_KEYWORDS if re.search(rf"\b{re.escape(w)}\b", low)
    )
    has_summary = bool(_SECTION_PATTERNS["Summary"].search(normalized))
    has_bullets = len(_BULLET_LINE_RE.findall(normalized)) >= 2
    comm_raw = (
        min(32.0, len(comm_skills) * 10.0)
        + min(48.0, comm_keyword_hits * 6.0)
        + (10.0 if has_summary else 0.0)
        + (10.0 if has_bullets else 0.0)
    )
    comm_score = round(max(0.0, min(100.0, comm_raw)), 1)

    # Experience strength (0–100)
    est_years = _estimate_years_experience(normalized)
    has_exp_section = bool(_SECTION_PATTERNS["Experience"].search(normalized))
    impact_hits = sum(
        1 for w in _EXP_IMPACT_WORDS if re.search(rf"\b{re.escape(w)}\b", low)
    )
    metric_hits = len(_QUANT_METRIC_RE.findall(normalized))
    exp_raw = (
        min(45.0, est_years * 7.5)
        + (20.0 if has_exp_section else 0.0)
        + min(20.0, impact_hits * 4.0)
        + min(15.0, metric_hits * 3.0)
    )
    exp_score = round(max(0.0, min(100.0, exp_raw)), 1)

    total_raw = tech_score + comm_score + exp_score
    if total_raw > 0:
        tech_pct = round((tech_score / total_raw) * 100.0, 1)
        comm_pct = round((comm_score / total_raw) * 100.0, 1)
        exp_pct = round(max(0.0, 100.0 - tech_pct - comm_pct), 1)
    else:
        tech_pct = comm_pct = exp_pct = 0.0

    return {
        "technical": tech_score,
        "communication": comm_score,
        "experience": exp_score,
        "technical_pct": tech_pct,
        "communication_pct": comm_pct,
        "experience_pct": exp_pct,
        "estimated_years": round(est_years, 1),
    }


def compute_skill_coverage(
    required_skills: list[str],
    resume_raw_text: str,
) -> dict[str, Any]:
    """Compare job-required skills against skills extracted from a resume."""
    req_normalized = normalize_skill_list(required_skills)
    resume_skills = extract_skills(resume_raw_text, extra_candidates=req_normalized)

    resume_skill_keys = {ALIAS_TO_CANONICAL.get(s.lower(), s).lower() for s in resume_skills}
    req_skill_keys = {ALIAS_TO_CANONICAL.get(s.lower(), s).lower() for s in req_normalized}

    matched: list[str] = []
    missing: list[str] = []

    for req_skill in req_normalized:
        key = ALIAS_TO_CANONICAL.get(req_skill.lower(), req_skill).lower()
        if key in resume_skill_keys:
            matched.append(req_skill)
        else:
            missing.append(req_skill)

    extra = [s for s in resume_skills if ALIAS_TO_CANONICAL.get(s.lower(), s).lower() not in req_skill_keys]

    if len(req_normalized) > 0:
        coverage_pct = (len(matched) / len(req_normalized)) * 100.0
    else:
        coverage_pct = 0.0

    return {
        "matched_skills": matched,
        "missing_skills": missing,
        "extra_skills": extra,
        "skill_coverage": round(coverage_pct, 2),
        "required_count": len(req_normalized),
        "matched_count": len(matched),
    }


def _extract_top_matching_terms(
    feature_names: np.ndarray,
    jd_vec: np.ndarray,
    resume_vec: np.ndarray,
    top_n: int = 12,
) -> list[dict[str, Any]]:
    """Identify the highest-contributing overlapping TF-IDF terms for explainability."""
    contribution = jd_vec * resume_vec
    if not np.any(contribution > 0):
        return []

    total = float(np.sum(contribution))
    top_indices = np.argsort(contribution)[::-1]

    terms: list[dict[str, Any]] = []
    seen: set[str] = set()
    for idx in top_indices:
        weight = float(contribution[idx])
        if weight <= 0:
            break
        raw_term = str(feature_names[idx])
        label = pretty_term(raw_term)
        if label.lower() in seen:
            continue
        seen.add(label.lower())
        terms.append(
            {
                "term": label,
                "contribution": round((weight / total) * 100.0, 1) if total > 0 else 0.0,
            }
        )
        if len(terms) >= top_n:
            break

    return terms


def score_candidates_against_job(
    job_description: str,
    required_skills: list[str],
    resumes: list[dict[str, str]],
    similarity_weight: float = Config.TEXT_SIMILARITY_WEIGHT,
    skill_weight: float = Config.SKILL_COVERAGE_WEIGHT,
) -> list[dict[str, Any]]:
    """Score one or more resumes against a single Job Description on a shared TF-IDF space."""
    if not resumes:
        return []

    jd_clean = clean_text_for_nlp(job_description)
    resume_cleaned_list = [
        r.get("cleaned_text") or clean_text_for_nlp(r.get("raw_text", ""))
        for r in resumes
    ]

    similarities: list[float] = [0.0] * len(resumes)
    top_terms_per_resume: list[list[dict[str, Any]]] = [[] for _ in resumes]

    if jd_clean.strip():
        corpus = [jd_clean] + resume_cleaned_list
        try:
            vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                sublinear_tf=True,
                norm="l2",
                token_pattern=r"(?u)\b[a-zA-Z_][a-zA-Z0-9_]*\b",
                min_df=1,
            )
            tfidf_matrix = vectorizer.fit_transform(corpus)
            jd_vector = tfidf_matrix[0:1]
            resume_vectors = tfidf_matrix[1:]

            sim_scores = cosine_similarity(jd_vector, resume_vectors).flatten()
            feature_names = vectorizer.get_feature_names_out()
            jd_dense = jd_vector.toarray().flatten()

            for i, raw_sim in enumerate(sim_scores):
                clamped = max(0.0, min(1.0, float(raw_sim))) if np.isfinite(raw_sim) else 0.0
                similarities[i] = round(clamped * 100.0, 2)
                resume_dense = resume_vectors[i].toarray().flatten()
                top_terms_per_resume[i] = _extract_top_matching_terms(
                    feature_names, jd_dense, resume_dense, top_n=12
                )
        except ValueError:
            pass

    results: list[dict[str, Any]] = []
    for i, resume in enumerate(resumes):
        raw_text = resume.get("raw_text", "")
        skill_info = compute_skill_coverage(required_skills, raw_text)
        text_sim = similarities[i]
        skill_cov = skill_info["skill_coverage"]

        final_score = round((similarity_weight * text_sim) + (skill_weight * skill_cov), 2)
        final_score = max(0.0, min(100.0, final_score))

        ats_info = compute_ats_score(raw_text, text_sim, skill_cov)
        pillar_info = compute_profile_breakdown(
            raw_text,
            skill_info["matched_skills"],
            skill_info["extra_skills"],
            skill_cov,
        )

        results.append(
            {
                "match_score": final_score,
                "text_similarity": text_sim,
                "skill_coverage": skill_cov,
                "similarity_weighted": round(similarity_weight * text_sim, 2),
                "skill_weighted": round(skill_weight * skill_cov, 2),
                "ats_score": ats_info["ats_score"],
                "ats_breakdown": ats_info,
                "profile_breakdown": pillar_info,
                "matched_skills": skill_info["matched_skills"],
                "missing_skills": skill_info["missing_skills"],
                "extra_skills": skill_info["extra_skills"],
                "top_matching_terms": top_terms_per_resume[i],
                "cleaned_text": resume_cleaned_list[i],
                "match_tier": classify_match_tier(final_score),
            }
        )

    return results
