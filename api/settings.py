"""Environment-driven settings for the Airfare Price Estimation FastAPI service."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from config import BASE_DIR, PHASE5_REPORTS_DIR, TUNED_MODEL_METADATA_PATH, TUNED_MODEL_PATH

DEFAULT_ALLOWED_ORIGINS = (
    "http://127.0.0.1:5500,"
    "http://localhost:5500,"
    "http://127.0.0.1:3000,"
    "http://localhost:3000,"
    "http://127.0.0.1:8000,"
    "http://localhost:8000,"
    "http://127.0.0.1:5173,"
    "http://localhost:5173"
)


def _load_dotenv_if_present(dotenv_path: Path) -> None:
    """Populate unset environment variables from a local .env file if present."""
    if not dotenv_path.exists():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(frozen=True)
class APISettings:
    """Configuration values loaded from environment variables."""

    app_name: str
    app_version: str
    model_version: str
    allowed_origins: list[str]
    max_batch_size: int
    log_level: str
    model_path: Path
    metadata_path: Path
    phase5_reports_dir: Path


def get_api_settings() -> APISettings:
    """Load API configuration cleanly from environment variables and optional .env."""
    _load_dotenv_if_present(BASE_DIR / ".env")

    raw_origins = os.getenv("ALLOWED_ORIGINS", DEFAULT_ALLOWED_ORIGINS)
    allowed_origins = [
        origin.strip()
        for origin in raw_origins.split(",")
        if origin.strip() and origin.strip() != "*"
    ]
    if not allowed_origins:
        allowed_origins = [o.strip() for o in DEFAULT_ALLOWED_ORIGINS.split(",")]

    max_batch_raw = os.getenv("MAX_BATCH_SIZE", "100")
    try:
        max_batch_size = max(1, int(max_batch_raw))
    except ValueError:
        max_batch_size = 100

    return APISettings(
        app_name=os.getenv("APP_NAME", "Airfare Price Estimation API"),
        app_version=os.getenv("APP_VERSION", "1.0.0"),
        model_version=os.getenv("MODEL_VERSION", "phase4-tuned-rf-v1"),
        allowed_origins=allowed_origins,
        max_batch_size=max_batch_size,
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        model_path=Path(os.getenv("MODEL_PATH", str(TUNED_MODEL_PATH))),
        metadata_path=Path(os.getenv("METADATA_PATH", str(TUNED_MODEL_METADATA_PATH))),
        phase5_reports_dir=Path(os.getenv("PHASE5_REPORTS_DIR", str(PHASE5_REPORTS_DIR))),
    )
