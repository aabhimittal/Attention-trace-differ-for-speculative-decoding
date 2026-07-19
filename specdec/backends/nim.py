"""Optional NVIDIA NIM cross-check: what does a much larger model think?

Uses the OpenAI-compatible endpoint at integrate.api.nvidia.com with
`logprobs` to fetch a greedy continuation of the same prompt from a large
reference model, with per-token confidence. Enabled only when the
NVIDIA_API_KEY environment variable is set (Space secret / local export) —
the key is never stored in the repo.
"""
import math
import os

import requests

NIM_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
DEFAULT_MODEL = "meta/llama-3.1-70b-instruct"


def available() -> bool:
    return bool(os.environ.get("NVIDIA_API_KEY"))


def cross_check(prompt: str, max_tokens: int = 48,
                model: str = DEFAULT_MODEL, timeout: int = 60) -> dict:
    """Greedy continuation + per-token logprobs from the reference model.

    Returns {model, text, tokens: [{token, logprob, prob}], mean_prob}
    or {error} on failure.
    """
    key = os.environ.get("NVIDIA_API_KEY")
    if not key:
        return {"error": "NVIDIA_API_KEY not configured"}
    try:
        resp = requests.post(
            NIM_URL,
            headers={"Authorization": f"Bearer {key}",
                     "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [{
                    "role": "user",
                    "content": ("Continue this text naturally, no preamble:\n\n"
                                + prompt),
                }],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "logprobs": True,
                "top_logprobs": 1,
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        choice = data["choices"][0]
        content = choice["message"]["content"]
        entries = (choice.get("logprobs") or {}).get("content") or []
        tokens = [
            {"token": e["token"], "logprob": e["logprob"],
             "prob": math.exp(e["logprob"])}
            for e in entries
        ]
        mean_prob = (sum(t["prob"] for t in tokens) / len(tokens)) if tokens else 0.0
        return {"model": model, "text": content,
                "tokens": tokens, "mean_prob": mean_prob}
    except requests.RequestException as e:
        return {"error": str(e)}
    except (KeyError, IndexError, ValueError) as e:
        return {"error": f"unexpected response shape: {e}"}
