"""Configuration settings for HireSmart AI."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


class Config:
    """Base application configuration."""

    APP_NAME = "HireSmart AI"
    APP_SUBTITLE = "Smart Resume Screening & Candidate Ranking System"

    # Security key (override with environment variable in production)
    SECRET_KEY = os.environ.get("HIRESMART_SECRET_KEY", "hiresmart-ai-dev-secret-key-change-me")

    # Storage paths
    DATA_DIR = BASE_DIR / "instance"
    DATABASE_PATH = Path(os.environ.get("HIRESMART_DB_PATH", str(DATA_DIR / "hiresmart.db")))
    UPLOAD_FOLDER = Path(os.environ.get("HIRESMART_UPLOAD_DIR", str(BASE_DIR / "uploads")))
    SAMPLE_RESUMES_DIR = BASE_DIR / "sample_resumes"

    # Upload validation limits
    ALLOWED_EXTENSIONS = {"pdf"}
    MAX_CONTENT_LENGTH = 50 * 1024 * 1024  # 50 MB total request cap
    MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB per PDF file
    MIN_RESUME_WORDS = 10  # Threshold to flag empty or near-empty PDFs

    # Explainable AI Scoring Weights (must sum to 1.0)
    TEXT_SIMILARITY_WEIGHT = 0.60
    SKILL_COVERAGE_WEIGHT = 0.40

    # Match tier thresholds (percentage)
    TIER_STRONG = 75.0
    TIER_GOOD = 50.0
    TIER_FAIR = 30.0

    # Server defaults
    HOST = os.environ.get("HIRESMART_HOST", "127.0.0.1")
    PORT = int(os.environ.get("HIRESMART_PORT", "5000"))
    DEBUG = os.environ.get("HIRESMART_DEBUG", "true").lower() == "true"

    @classmethod
    def ensure_directories(cls) -> None:
        """Create required runtime directories if they do not exist."""
        cls.DATA_DIR.mkdir(parents=True, exist_ok=True)
        cls.UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
        cls.DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
