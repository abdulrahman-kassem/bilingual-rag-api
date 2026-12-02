"""Answer construction: a local extractive fallback plus optional LLM."""

from __future__ import annotations

import math

from .config import Settings
from .llm import LLMError, answer_with_llm
from .store import Chunk
from .text import detect_language, split_sentences, tokenize

NO_ANSWER = {
    "ar": "لا تحتوي المستندات المفهرسة على إجابة لهذا السؤال.",
    "en": "The indexed documents do not contain an answer to this question.",
}


def extractive_answer(
    question: str,
    hits: list[tuple[Chunk, float]],
    max_sentences: int = 3,
    max_chars: int = 600,
) -> tuple[str, bool]:
    """Pick the sentences of the best-matching chunk that share terms with the question.

    This is the no-LLM path: it never paraphrases, so the answer is always text
    that exists in the corpus. Only the highest-ranked chunk is used - a sentence
    from a weaker document would otherwise be spliced into the answer, which
    reads as a non-sequitur. Returns ("", False) when nothing overlaps.
    """
    question_terms = set(tokenize(question))
    if not question_terms or not hits:
        return "", False

    for chunk, _score in hits[:3]:
        candidates: list[tuple[float, int, str]] = []
        for position, sentence in enumerate(split_sentences(chunk.text)):
            terms = tokenize(sentence)
            if not terms:
                continue
            overlap = len(question_terms & set(terms))
            if not overlap:
                continue
            # Normalise by sentence length so long sentences do not win by size.
            candidates.append((overlap / math.sqrt(len(terms)), position, sentence.strip()))
        if not candidates:
            continue

        candidates.sort(key=lambda item: item[0], reverse=True)
        picked: list[tuple[int, str]] = []
        total = 0
        for _weight, position, sentence in candidates:
            if len(picked) >= max_sentences:
                break
            if total + len(sentence) > max_chars and picked:
                break
            picked.append((position, sentence))
            total += len(sentence) + 1
        # Keep the document's own order so the answer reads as prose.
        picked.sort(key=lambda item: item[0])
        return " ".join(sentence for _position, sentence in picked), True

    return "", False


def generate_answer(
    question: str,
    hits: list[tuple[Chunk, float]],
    mode: str,
    settings: Settings,
) -> tuple[str, bool, str, str | None]:
    """Return (answer, answer_found, used_mode, notice)."""
    use_llm = mode == "llm" or (mode == "auto" and settings.llm_enabled)
    notice: str | None = None

    if use_llm:
        try:
            text, found = answer_with_llm(question, hits, settings)
            if found:
                return text, True, "llm", None
            # The model said the context has no answer; report it without a
            # second guess from the extractive path.
            return text, False, "llm", None
        except LLMError as exc:
            notice = (
                f"LLM request failed ({exc}); answered with the local extractive fallback."
            )

    answer, found = extractive_answer(question, hits)
    if not found:
        lang = detect_language(question)
        return NO_ANSWER.get(lang, NO_ANSWER["en"]), False, "extractive", notice
    return answer, True, "extractive", notice
