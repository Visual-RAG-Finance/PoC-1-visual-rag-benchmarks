"""Local Ollama HTTP client and request payload builder."""

from __future__ import annotations

import json
import urllib.request
from typing import Any

from src.core.config import OLLAMA_CHAT_URL


def post_ollama_chat(
    payload: dict[str, Any],
    url: str = OLLAMA_CHAT_URL,
    timeout: int = 300,
) -> dict[str, Any]:
    """Call local Ollama /api/chat bypassing system HTTP(S) proxy env vars."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with opener.open(request, timeout=timeout) as response:
        return json.load(response)


def build_chat_payload(
    *,
    model: str,
    prompt: str,
    response_format: dict[str, Any],
    keep_alive: int | str = 0,
    num_ctx: int = 4096,
    images: list[str] | None = None,
    think: bool | None = None,
) -> dict[str, Any]:
    """Build a deterministic JSON-mode Ollama /api/chat payload."""
    message: dict[str, Any] = {"role": "user", "content": prompt}
    if images is not None:
        message["images"] = images
    payload: dict[str, Any] = {
        "model": model,
        "messages": [message],
        "format": response_format,
        "stream": False,
        "keep_alive": keep_alive,
        "options": {"temperature": 0, "num_ctx": num_ctx},
    }
    if think is not None:
        payload["think"] = think
    return payload
