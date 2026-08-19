# =============================================================================
# MedeX - Kafka Event Publisher
# =============================================================================
"""
Lightweight Kafka event publisher for the async Triage/LLM turn pipeline.

Events published (topic: medex.triage.events):
- triage.turn.completed   - every processed turn (async or sync via worker)
- triage.anomaly.detected - once per anomaly found in a turn
- triage.risk.escalated   - when risk.level is urgent/critical

Degrades gracefully: if Kafka is unreachable (not running, e.g. in local
dev without `docker compose up kafka`), publish_event() logs a warning
and returns rather than raising - it must never break the request/task
path it's called from.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

KAFKA_BOOTSTRAP_SERVERS = os.getenv("MEDEX_KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
TRIAGE_EVENTS_TOPIC = "medex.triage.events"

_producer: Any = None
_producer_init_failed = False


def _get_producer() -> Any:
    """Lazily create and cache a KafkaProducer. Returns None if unavailable."""
    global _producer, _producer_init_failed

    if _producer is not None:
        return _producer
    if _producer_init_failed:
        return None

    try:
        from kafka import KafkaProducer

        _producer = KafkaProducer(
            bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
            request_timeout_ms=3000,
            bootstrap_timeout_ms=3000,
        )
        return _producer
    except Exception as exc:  # noqa: BLE001
        # Covers kafka.errors.KafkaError (broker unreachable) and any
        # import/version incompatibility - Kafka must never break the
        # request/task path that calls publish_event().
        logger.warning(
            "Kafka producer unavailable at %s: %s", KAFKA_BOOTSTRAP_SERVERS, exc
        )
        _producer_init_failed = True
        return None


def publish_event(event_type: str, payload: dict[str, Any]) -> bool:
    """
    Publish an event to the Triage events topic.

    Args:
        event_type: e.g. "triage.turn.completed"
        payload: JSON-serializable event body

    Returns:
        True if the event was sent, False if Kafka is unavailable.
    """
    producer = _get_producer()
    if producer is None:
        return False

    try:
        producer.send(
            TRIAGE_EVENTS_TOPIC,
            value={"event_type": event_type, **payload},
        )
        producer.flush(timeout=3)
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to publish Kafka event %s: %s", event_type, exc)
        return False
