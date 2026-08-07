import re
import nltk
from dstpr.profiles import DomainProfile

def clean_and_split_chunks(text: str, profile: DomainProfile, min_length: int = 15) -> list[str]:
    if not text or not isinstance(text, str):
        return []

    if profile.raw_noise_regex:
        text = re.sub(profile.raw_noise_regex, '', text, flags=re.IGNORECASE)
    lines = [line.strip() for line in text.split("\n") if line.strip()]

    meta_matcher = re.compile(profile.metadata_line_regex, re.IGNORECASE) if profile.metadata_line_regex else None
    
    normalized_chunks = []
    for line in lines:
        if meta_matcher and meta_matcher.search(line):
            continue

        if not line.endswith(('.', '!', '?', ';', ':')):
            # If it's short (< 6 words) and lacks punctuation, it's a header line, do not append
            if len(line.split()) < 6:
                line = line + ":"
            else:
                line = line + "."
        normalized_chunks.append(line)
        
    normalized_text = " ".join(normalized_chunks)
    normalized_text = re.sub(r'([a-z])\.([A-Z])', r'\1. \2', normalized_text)
    
    sentences = nltk.sent_tokenize(normalized_text)
    
    clean_sentences = []
    for sentence in sentences:
        sentence_clean = sentence.strip()
        sentence_lower = sentence_clean.lower()
        
        if len(sentence_clean) < min_length:
            continue
        if profile.global_stop_phrases and any(phrase in sentence_lower for phrase in profile.global_stop_phrases):
            continue
            
        clean_sentences.append(sentence_clean)
        
    return clean_sentences