import re
from dstpr.profiles import DomainProfile

INLINE_SPLIT_RE = re.compile(r'(?:[\•\·\■\*]|\(\d+\)|\b\d+\)|\;\s+(?=[A-Z]))')

def normalize_raw_document(text: str, profile: DomainProfile) -> str:
    """
    Lightweight CPU cleaning prior to SaT segmentation.
    Strips raw noise, metadata lines, and standardizes spacing.
    """
    if not text or not isinstance(text, str):
        return ""

    if profile._raw_noise_re:
        text = profile._raw_noise_re.sub(' ', text)

    text = INLINE_SPLIT_RE.sub('\n', text)

    lines = [line.strip() for line in text.split("\n") if line.strip()]
    meta_matcher = profile._meta_line_re

    cleaned_lines = []
    for line in lines:
        if meta_matcher and meta_matcher.search(line):
            continue
        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


def filter_clean_sentences(sentences: list[str], profile: DomainProfile, min_length: int = 15) -> list[str]:
    """Filters out sub-length fragments and stop phrases after SaT splitting."""
    clean_sentences = []
    for s in sentences:
        s_clean = s.strip()
        if len(s_clean) < min_length:
            continue
        if profile._stop_phrases_re and profile._stop_phrases_re.search(s_clean):
            continue
        clean_sentences.append(s_clean)
    return clean_sentences