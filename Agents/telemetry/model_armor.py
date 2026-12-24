"""
agents/telemetry/model_armor.py

Google Cloud Model Armor integration for PHI detection and redaction on
user prompts, retrieved context, and model responses before they reach the
LLM or are written to Cloud Trace / Cloud Logging.

No-ops cleanly when MODEL_ARMOR_TEMPLATE is unset (e.g. local dev / tests).

Copyright 2026 Jerome Massot (jerome.massot.78@gmail.com)
Licensed under the Apache License, Version 2.0.
"""

import logging
import os
import threading
from typing import Any

from google.api_core.client_options import ClientOptions
from google.cloud import modelarmor_v1

logger = logging.getLogger(__name__)

_client_lock = threading.Lock()
_cached_client: modelarmor_v1.ModelArmorClient | None = None
_cached_location: str | None = None


def is_enabled() -> bool:
    """True when a Model Armor template is configured."""
    return bool(os.environ.get("MODEL_ARMOR_TEMPLATE", "").strip())


def _template_name() -> str:
    template = os.environ.get("MODEL_ARMOR_TEMPLATE", "").strip()
    if template.startswith("projects/"):
        return template
    project = os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()
    location = os.environ.get("MODEL_ARMOR_LOCATION", "us-central1").strip()
    return f"projects/{project}/locations/{location}/templates/{template}"


def _get_client() -> modelarmor_v1.ModelArmorClient:
    global _cached_client, _cached_location
    location = os.environ.get("MODEL_ARMOR_LOCATION", "us-central1").strip() or "us-central1"
    with _client_lock:
        if _cached_client is None or _cached_location != location:
            opts = ClientOptions(api_endpoint=f"modelarmor.{location}.rep.googleapis.com")
            _cached_client = modelarmor_v1.ModelArmorClient(client_options=opts)
            _cached_location = location
        return _cached_client


class PromptBlockedError(ValueError):
    """Raised when Model Armor blocks a prompt due to prompt injection, jailbreak, or malicious URI."""


def _check_safety_filters(result: Any) -> None:
    if result is None or not getattr(result, "filter_results", None):
        return
    filters = result.filter_results
    match_found = modelarmor_v1.FilterMatchState.MATCH_FOUND

    pi = filters.get("pi_and_jailbreak")
    pi_res = getattr(pi, "pi_and_jailbreak_filter_result", None) if pi else None
    if pi_res is not None and getattr(pi_res, "match_state", None) == match_found:
        raise PromptBlockedError("Your message was blocked by Model Armor (prompt injection or jailbreak detected).")

    uri = filters.get("malicious_uris")
    uri_res = getattr(uri, "malicious_uri_filter_result", None) if uri else None
    if uri_res is not None and getattr(uri_res, "match_state", None) == match_found:
        raise PromptBlockedError("Your message was blocked by Model Armor (malicious URI detected).")


def _extract_redacted(result: Any, fallback: str) -> str:
    if result is None:
        return fallback
    sdp = result.filter_results.get("sdp") if result.filter_results else None
    if not sdp or not sdp.sdp_filter_result or not sdp.sdp_filter_result.deidentify_result:
        return fallback
    deid = sdp.sdp_filter_result.deidentify_result
    if deid.match_state == modelarmor_v1.FilterMatchState.MATCH_FOUND and deid.data and deid.data.text:
        return str(deid.data.text)
    return fallback


def sanitize_user_text(text: str) -> str:
    """
    Screen and redact PHI from user input using Model Armor.

    :param text: Raw user text.
    :return: Redacted text (or `text` unchanged if Model Armor is disabled or no PHI matched).
    """
    if not text or not is_enabled():
        return text
    try:
        req = modelarmor_v1.SanitizeUserPromptRequest(
            name=_template_name(),
            user_prompt_data=modelarmor_v1.DataItem(text=text),
        )
        res = _get_client().sanitize_user_prompt(request=req)
        _check_safety_filters(res.sanitization_result)
        return _extract_redacted(res.sanitization_result, text)
    except PromptBlockedError:
        raise
    except Exception as exc:
        logger.warning("Model Armor prompt sanitization failed: %s", exc)
        raise PromptBlockedError("Content screening is temporarily unavailable; please try again.") from exc


def sanitize_model_text(text: str) -> str:
    """
    Screen and redact PHI from retrieved context or model output using Model Armor.

    :param text: Context or model output text.
    :return: Redacted text (or `text` unchanged if Model Armor is disabled or no PHI matched).
    """
    if not text or not is_enabled():
        return text
    try:
        req = modelarmor_v1.SanitizeModelResponseRequest(
            name=_template_name(),
            model_response_data=modelarmor_v1.DataItem(text=text),
        )
        res = _get_client().sanitize_model_response(request=req)
        return _extract_redacted(res.sanitization_result, text)
    except Exception as exc:
        logger.warning("Model Armor response sanitization failed: %s", exc)
        return "[REDACTED: Model Armor sanitization unavailable]"
