"""Arabic/English text normalisation, tokenisation and chunking.

The retriever compares tokens, never raw strings, so every document and every
question passes through ``normalize()`` first. Doing the Arabic work here (and
only here) is what lets a single index answer Arabic and English questions
with the same code path.
"""

from __future__ import annotations

import re
import unicodedata

# Harakat / tanween / shadda and the Quranic annotation marks.
_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_TATWEEL = "\u0640"
_ARABIC_INDIC = {ord(a): ord(b) for a, b in zip("٠١٢٣٤٥٦٧٨٩", "0123456789")}
_EXTENDED_ARABIC_INDIC = {ord(a): ord(b) for a, b in zip("۰۱۲۳۴۵۶۷۸۹", "0123456789")}

# Letter variants that Arabic writers use interchangeably.
_LETTER_FOLD = {
    "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",
    "ى": "ي", "ئ": "ي", "ؤ": "و",
    "ة": "ه",
}

_TOKEN_RE = re.compile(r"[0-9a-z\u0621-\u064a]+")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?؟])\s+|\n+")

_RAW_STOPWORDS = {
    # English
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "of", "to", "in",
    "on", "for", "and", "or", "with", "at", "by", "from", "as", "that", "this",
    "it", "its", "if", "do", "does", "did", "can", "could", "should", "would",
    "i", "we", "you", "he", "she", "they", "my", "our", "your", "their", "what",
    "which", "who", "how", "when", "where", "why", "there", "any", "all", "not",
    # Arabic
    "في", "من", "على", "الى", "إلى", "عن", "مع", "هذا", "هذه", "ذلك", "التي",
    "الذي", "هل", "ما", "ماذا", "متى", "كيف", "اين", "أين", "هو", "هي", "هم",
    "كان", "كانت", "يكون", "او", "أو", "و", "ثم", "كل", "بعض", "بعد", "قبل",
    "عند", "لدى", "لا", "نعم", "اي", "أي", "اذا", "إذا", "قد", "لقد", "كما",
}

_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال", "و", "ب", "ل", "ك", "ف")
_SUFFIXES = ("ات", "ون", "ين", "ها", "هم", "هن", "كم", "نا", "ية", "ي", "ه")


def normalize(text: str) -> str:
    """Fold a string into the canonical form used for indexing."""
    text = unicodedata.normalize("NFKC", text)
    text = _DIACRITICS.sub("", text)
    text = text.replace(_TATWEEL, "")
    text = text.translate(_ARABIC_INDIC).translate(_EXTENDED_ARABIC_INDIC)
    text = "".join(_LETTER_FOLD.get(ch, ch) for ch in text)
    return text.lower()


# Stopwords are stored in normalised form, because matching happens after
# normalisation ("إلى" becomes "الي", so a raw spelling would never match).
STOPWORDS = {normalize(word) for word in _RAW_STOPWORDS}


def stem(token: str) -> str:
    """Very light Arabic stemmer: strip one prefix and one suffix.

    It is deliberately conservative - it never shortens a token below three
    characters - because over-stemming hurts precision more than under-stemming
    hurts recall at this scale.
    """
    if token.isdigit() or len(token) <= 3:
        return token
    for prefix in _PREFIXES:
        if token.startswith(prefix) and len(token) - len(prefix) >= 3:
            token = token[len(prefix):]
            break
    for suffix in _SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            token = token[: -len(suffix)]
            break
    return token


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    """Normalise, split into tokens, drop stopwords, then stem."""
    tokens = _TOKEN_RE.findall(normalize(text))
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return [stem(t) for t in tokens]


def split_sentences(text: str) -> list[str]:
    """Split on sentence punctuation and newlines; keeps the punctuation."""
    return [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]


def _paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def _tail_words(text: str, max_chars: int) -> str:
    """Last whole words of ``text`` that fit in ``max_chars`` (for overlap)."""
    if max_chars <= 0:
        return ""
    words = text.split()
    tail: list[str] = []
    length = 0
    for word in reversed(words):
        if length + len(word) + 1 > max_chars:
            break
        tail.append(word)
        length += len(word) + 1
    return " ".join(reversed(tail))


def chunk_text(text: str, max_chars: int = 700, overlap: int = 120) -> list[str]:
    """Split a document into overlapping chunks of at most ``max_chars``.

    Paragraphs are kept whole when they fit; a paragraph longer than the limit
    is broken on sentence boundaries first, so a chunk rarely cuts mid-sentence.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")

    units: list[str] = []
    for paragraph in _paragraphs(text):
        if len(paragraph) <= max_chars:
            units.append(paragraph)
            continue
        buffer = ""
        for sentence in split_sentences(paragraph):
            if not buffer:
                buffer = sentence
            elif len(buffer) + 1 + len(sentence) <= max_chars:
                buffer = f"{buffer} {sentence}"
            else:
                units.append(buffer)
                buffer = sentence
        if buffer:
            units.append(buffer)

    chunks: list[str] = []
    current = ""
    for unit in units:
        if not current:
            current = unit
        elif len(current) + 2 + len(unit) <= max_chars:
            current = f"{current}\n\n{unit}"
        else:
            chunks.append(current)
            tail = _tail_words(current, overlap)
            if tail and len(tail) + 2 + len(unit) <= max_chars:
                current = f"{tail}\n\n{unit}"
            else:
                current = unit
    if current:
        chunks.append(current)
    return chunks


def detect_language(text: str) -> str:
    """Rough language tag for display purposes: ``ar``, ``en`` or ``mixed``."""
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return "en"
    arabic = sum(1 for ch in letters if "\u0600" <= ch <= "\u06FF")
    ratio = arabic / len(letters)
    if ratio > 0.6:
        return "ar"
    if ratio < 0.1:
        return "en"
    return "mixed"
