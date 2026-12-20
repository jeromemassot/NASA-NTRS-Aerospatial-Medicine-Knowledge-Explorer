"""
Copyright 2026 Jerome Massot (jerome.massot.78@gmail.com)

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

"""
agents/local_models.py

Local LLM endpoint (LM Studio's OpenAI-compatible server, config.LMSTUDIO_BASE_URL)
as an alternative to the Vertex AI Gemini models.

- fetch_local_models() asks the server which chat models are currently loaded
  (LM Studio's GET /api/v0/models, which unlike /v1/models reports load state
  and model type), so GET /api/config can offer them in the frontend's model
  selector by their real name.
- build_local_llm() wraps one of them in ADK's LiteLlm for sub_agents.build_agents().

Selector ids carry config.LOCAL_MODEL_PREFIX ("lmstudio/<model id>") so a local
model can never be mistaken for a Gemini model name.
"""

import logging

import httpx

from .config import LMSTUDIO_API_KEY, LMSTUDIO_BASE_URL, LOCAL_MODEL_PREFIX

logger = logging.getLogger(__name__)

# /api/config must stay fast when LM Studio isn't running.
DISCOVERY_TIMEOUT_SECONDS = 2.0

# LiteLLM's OpenAI client requires some key; LM Studio ignores it unless auth is on.
_PLACEHOLDER_API_KEY = "lm-studio"

# LM Studio model types that can chat (embedding models are "embeddings").
_CHAT_MODEL_TYPES = {"llm", "vlm"}


def is_local_model(model: str) -> bool:
    """True if `model` is a selector id for the local LM Studio endpoint."""
    return model.startswith(LOCAL_MODEL_PREFIX)


def _auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {LMSTUDIO_API_KEY}"} if LMSTUDIO_API_KEY else {}


async def fetch_local_models(client: httpx.AsyncClient | None = None) -> list[tuple[str, str]]:
    """
    List the chat models currently loaded in LM Studio.

    :param client: Optional HTTP client (tests inject a mock transport).
    :return: (selector id, display name) pairs, e.g.
        ("lmstudio/qwen3-8b", "qwen3-8b (LM Studio)"). Embedding and
        not-loaded models are skipped. Empty if the server is unreachable or
        rejects the request — the selector then offers the Gemini models only.
    """
    owns_client = client is None
    client = client or httpx.AsyncClient(timeout=DISCOVERY_TIMEOUT_SECONDS)
    try:
        response = await client.get(f"{LMSTUDIO_BASE_URL}/api/v0/models", headers=_auth_headers())
        response.raise_for_status()
        model_ids = [
            entry["id"]
            for entry in response.json().get("data", [])
            if entry.get("type") in _CHAT_MODEL_TYPES and entry.get("state") == "loaded"
        ]
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as error:
        logger.info("Local model endpoint %s unavailable: %s", LMSTUDIO_BASE_URL, error)
        return []
    finally:
        if owns_client:
            await client.aclose()

    return [(f"{LOCAL_MODEL_PREFIX}{model_id}", f"{model_id} (LM Studio)") for model_id in model_ids]


def build_local_llm(model: str):
    """
    ADK model for a local selector id, talking to LM Studio's OpenAI-compatible API.

    LiteLlm is imported lazily so the Gemini-only path works without `litellm`
    installed (pip install litellm — see agents/requirements.txt).

    :param model: Selector id, e.g. "lmstudio/qwen3-8b".
    :return: google.adk.models.lite_llm.LiteLlm instance.
    """
    from google.adk.models.lite_llm import LiteLlm

    model_id = model.removeprefix(LOCAL_MODEL_PREFIX)
    return LiteLlm(
        model=f"openai/{model_id}",
        api_base=f"{LMSTUDIO_BASE_URL}/v1",
        api_key=LMSTUDIO_API_KEY or _PLACEHOLDER_API_KEY,
    )
