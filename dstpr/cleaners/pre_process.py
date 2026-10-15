import re
import nltk
from dstpr.profiles import DomainProfile

INLINE_SPLIT_RE = re.compile(r'(?:[\•\·\■\*]|\(\d+\)|\b\d+\)|\;\s+(?=[A-Z]))')

def clean_and_split_chunks(text: str, profile: DomainProfile, min_length: int = 15) -> list[str]:
    if not text or not isinstance(text, str):
        return []

    if profile._raw_noise_re:
        text = profile._raw_noise_re.sub(' ', text)

    text = INLINE_SPLIT_RE.sub('\n', text)
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    meta_matcher = profile._meta_line_re
        
    normalized_chunks = []
    for line in lines:
        if meta_matcher and meta_matcher.search(line):
            continue

        if not line.endswith(('.', '!', '?', ';', ':')):
            # If it's short (< 6 words) and lacks punctuation, it's a header line, do not append
            if len(line.split()) < 6:
                continue
            line = line + "."
        normalized_chunks.append(line)
        
    normalized_text = " ".join(normalized_chunks)
    normalized_text = re.sub(r'([a-z])\.([A-Z])', r'\1. \2', normalized_text)
    
    sentences = nltk.sent_tokenize(normalized_text)
    
    clean_sentences = []
    for sentence in sentences:
        sentence_clean = sentence.strip()
        if len(sentence_clean) < min_length:
            continue
        if profile._stop_phrases_re and profile._stop_phrases_re.search(sentence_clean):
            continue
            
        clean_sentences.append(sentence_clean)
        
    return clean_sentences