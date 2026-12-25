"""Explainable AI resume scoring and ranking engine.

Scoring Formula (strictly job-related, no protected characteristics):
    Final Match Score = (0.60 × Text Similarity %) + (0.40 × Required Skill Coverage %)

Where:
    - Text Similarity % uses TF-IDF vectorization (unigrams + bigrams)
      followed by Cosine Similarity between the cleaned Job Description
      and each cleaned Resume.
    - Required Skill Coverage % is the proportion of job-required skills
      detected in the candidate's resume.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import Config
from services.nlp_processor import (
    ALIAS_TO_CANONICAL,
    clean_text_for_nlp,
    extract_skills,
    normalize_skill_list,
    pretty_term,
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
    """Score one or more resumes against a single Job Description on a shared TF-IDF space.

    Args:
        job_description: Raw job description text.
        required_skills: Canonical list of job-required skills.
        resumes: List of dicts containing at least `raw_text` (and optionally `cleaned_text`).
        similarity_weight: Weight for TF-IDF cosine similarity (default 0.60).
        skill_weight: Weight for required skill coverage (default 0.40).

    Returns:
        List of score dictionaries aligned with `resumes`.
    """
    if not resumes:
        return []

    jd_clean = clean_text_for_nlp(job_description)
    resume_cleaned_list = [
        r.get("cleaned_text") or clean_text_for_nlp(r.get("raw_text", ""))
        for r in resumes
    ]

    # Build a shared TF-IDF vector space across JD + all resumes for fair comparison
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
                # Guard against NaN/numerical noise
                clamped = max(0.0, min(1.0, float(raw_sim))) if np.isfinite(raw_sim) else 0.0
                similarities[i] = round(clamped * 100.0, 2)
                resume_dense = resume_vectors[i].toarray().flatten()
                top_terms_per_resume[i] = _extract_top_matching_terms(
                    feature_names, jd_dense, resume_dense, top_n=12
                )
        except ValueError:
            # Empty vocabulary edge case (e.g., all stopwords)
            pass

    results: list[dict[str, Any]] = []
    for i, resume in enumerate(resumes):
        skill_info = compute_skill_coverage(required_skills, resume.get("raw_text", ""))
        text_sim = similarities[i]
        skill_cov = skill_info["skill_coverage"]

        final_score = round((similarity_weight * text_sim) + (skill_weight * skill_cov), 2)
        final_score = max(0.0, min(100.0, final_score))

        results.append(
            {
                "match_score": final_score,
                "text_similarity": text_sim,
                "skill_coverage": skill_cov,
                "similarity_weighted": round(similarity_weight * text_sim, 2),
                "skill_weighted": round(skill_weight * skill_cov, 2),
                "matched_skills": skill_info["matched_skills"],
                "missing_skills": skill_info["missing_skills"],
                "extra_skills": skill_info["extra_skills"],
                "top_matching_terms": top_terms_per_resume[i],
                "cleaned_text": resume_cleaned_list[i],
                "match_tier": classify_match_tier(final_score),
            }
        )

    return results
