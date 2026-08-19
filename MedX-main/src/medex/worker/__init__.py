# =============================================================================
# MedeX - Async Worker Package
# =============================================================================
"""
Celery-based async task processing and Kafka event publishing for MedeX.

This package is additive: the existing synchronous `/api/triage/turn`
endpoint in run_api.py is untouched and keeps working without Redis, Kafka,
or a running worker. This package only backs the new async endpoints
(`/api/triage/turn/async`, `/api/triage/turn/status/{task_id}`).
"""

from medex.worker.celery_app import celery_app
from medex.worker.kafka_events import publish_event

__all__ = ["celery_app", "publish_event"]
