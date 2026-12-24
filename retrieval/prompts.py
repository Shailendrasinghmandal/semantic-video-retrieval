"""Lightweight, query-independent caption prompt ensemble."""
import re
from .encoder import normalize

_INSTRUCTION = re.compile(r"^\s*(?:find|show|locate|identify)(?:\s+me)?\s+", re.I)


def caption_text(text: str) -> str:
    """Remove only an instruction prefix, preserving the actual description."""
    return _INSTRUCTION.sub("", text).strip() or text


def encode_query(encoder, text: str, mode="ensemble"):
    if mode == "raw":
        return encoder.encode_text([text])[0]
    if mode != "ensemble":
        raise ValueError("Unknown query prompt mode")
    caption = caption_text(text)
    if caption == text:
        return encoder.encode_text([text])[0]
    original, descriptive = encoder.encode_text([text, caption])
    # Keep both variants; never discard appearance, relations or event clauses.
    return normalize(0.5 * original + 0.5 * descriptive)
