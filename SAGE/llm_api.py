#!/usr/bin/env python3
"""OpenAI-compatible API adapter for SAGE evaluation (no credentials embedded).

Two roles are configured in api_config.json:
  - simulator: LLM that plays the user / computes emotion changes
  - npc:       the model under test

Each role can also be overridden with environment variables:
  SAGE_SIM_BASE_URL / SAGE_SIM_API_KEY / SAGE_SIM_MODEL / SAGE_SIM_TEMPERATURE
  SAGE_NPC_BASE_URL / SAGE_NPC_API_KEY / SAGE_NPC_MODEL / SAGE_NPC_TEMPERATURE
"""
import os
import requests


def make_caller(section, prefix):
    """Return (call_fn, model_name). call_fn accepts a prompt string or messages list."""
    base_url = os.environ.get("SAGE_{}_BASE_URL".format(prefix)) or section.get("base_url", "")
    api_key = os.environ.get("SAGE_{}_API_KEY".format(prefix)) or section.get("api_key", "")
    model = os.environ.get("SAGE_{}_MODEL".format(prefix)) or section.get("model", "model")
    temperature = float(os.environ.get("SAGE_{}_TEMPERATURE".format(prefix))
                        or section.get("temperature", 0.5))

    def call(payload):
        if not base_url or not api_key or api_key.startswith("YOUR_"):
            raise RuntimeError(
                "{} API is not configured. Fill api_config.json or set SAGE_{}_* env vars."
                .format(prefix, prefix))
        messages = payload if isinstance(payload, list) else [
            {"role": "user", "content": payload}
        ]
        url = base_url.rstrip("/") + "/chat/completions"
        headers = {
            "Authorization": "Bearer {}".format(api_key),
            "Content-Type": "application/json",
        }
        body = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
        }
        response = requests.post(url, json=body, headers=headers, timeout=180)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

    return call, model
