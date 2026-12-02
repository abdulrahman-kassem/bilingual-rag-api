"""Optional answer generation through an OpenAI-compatible chat endpoint.

The service works with no key at all; this module is only used when
LLM_API_KEY is set. Any HTTP or parsing problem raises LLMError and the caller
falls back to the extractive answerer, so a bad key never breaks /ask.
"""

from __future__ import annotations

import httpx

from .config import Settings
from .store import Chunk

SYSTEM_PROMPT = (
    "You answer questions using only the numbered context passages provided. "
    "Cite the passages you use as [1], [2] and so on. "
    "If the passages do not contain the answer, reply with exactly: "
    "I don't know based on the provided documents. "
    "Answer in the same language as the question, in at most three sentences."
)

NOT_FOUND_MARKER = "i don't know based on the provided documents"


class LLMError(RuntimeError):
    """Raised when the configured model endpoint cannot answer."""


def _build_context(hits: list[tuple[Chunk, float]]) -> str:
    blocks = []
    for position, (chunk, _score) in enumerate(hits, start=1):
        blocks.append(f"[{position}] {chunk.title} (chunk {chunk.chunk_id})\n{chunk.text}")
    return "\n\n".join(blocks)


def answer_with_llm(
    question: str, hits: list[tuple[Chunk, float]], settings: Settings
) -> tuple[str, bool]:
    """Return (answer, found). Raises LLMError on any failure."""
    if not hits:
        return "", False

    payload = {
        "model": settings.llm_model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context passages:\n\n{_build_context(hits)}\n\nQuestion: {question}",
            },
        ],
    }
    headers = {
        "Authorization": f"Bearer {settings.llm_api_key}",
        "Content-Type": "application/json",
    }
    try:
        response = httpx.post(
            f"{settings.llm_base_url}/chat/completions",
            json=payload,
            headers=headers,
            timeout=settings.llm_timeout,
        )
        response.raise_for_status()
        data = response.json()
        text = data["choices"][0]["message"]["content"].strip()
    except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
        raise LLMError(type(exc).__name__) from exc

    if not text:
        raise LLMError("empty completion")
    found = NOT_FOUND_MARKER not in text.lower()
    return text, found
