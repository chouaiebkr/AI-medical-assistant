# =============================================================================
# MedeX - Celery Application
# =============================================================================
"""
Celery app configuration. Uses Redis as both broker and result backend.

Local dev: reads MEDEX_REDIS_HOST/MEDEX_REDIS_PORT (defaults to
localhost:6379, matching a locally-run `docker compose up redis`).
In docker-compose, the `worker` and `api` services override these to
point at the `redis` service by container name.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# The worker is a separate process from the API - it needs its own .env
# load for LLM provider keys (HF_TOKEN, OPENROUTER_API_KEY, etc.).
load_dotenv(Path(__file__).resolve().parents[3] / ".env")

from celery import Celery  # noqa: E402

REDIS_HOST = os.getenv("MEDEX_REDIS_HOST", "localhost")
REDIS_PORT = os.getenv("MEDEX_REDIS_PORT", "6379")
REDIS_URL = f"redis://{REDIS_HOST}:{REDIS_PORT}/0"

celery_app = Celery(
    "medex",
    broker=REDIS_URL,
    backend=REDIS_URL,
    include=["medex.worker.tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    result_expires=3600,
    task_track_started=True,
)
