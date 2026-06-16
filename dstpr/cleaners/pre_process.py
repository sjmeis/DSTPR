import re
#import pysbd
import nltk

def clean_and_split_chunks(text: str, min_length: int = 15) -> list[str]:
    # pad common bullet characters with a period/space (removed for now)
    #text = re.sub(r'([a-z0-9])([•\*■\-\d+\.])', r'\1. \2', text)
    
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    
    normalized_chunks = []
    for line in lines:
        if not line.endswith(('.', '!', '?', ';', ':')):
            line += "."
        normalized_chunks.append(line)
        
    normalized_text = " ".join(normalized_chunks)

    normalized_text = re.sub(r'([a-z])\.([A-Z])', r'\1. \2', normalized_text)
    
    sentences = nltk.sent_tokenize(normalized_text)
    
    clean_sentences = []
    stop_phrases = {"apply online", "click here", "equal opportunity employer", "visa sponsorship"} ## need to add more!
    
    for sentence in sentences:
        sentence_clean = sentence.strip()
        sentence_lower = sentence_clean.lower()
        
        if len(sentence_clean) < min_length:
            continue
        if any(phrase in sentence_lower for phrase in stop_phrases):
            continue
            
        clean_sentences.append(sentence_clean)
        
    return clean_sentences