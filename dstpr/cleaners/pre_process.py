import re
import pysbd
import nltk

def clean_and_split_chunks(text: str, min_length: int = 15) -> list[str]:
    # pad common bullet characters with a period/space (removed for now)
    #text = re.sub(r'([a-z0-9])([•\*■\-\d+\.])', r'\1. \2', text)
    
    # address newlines
    text = ". ".join(text.split("\n"))

    # fix spacing
    text = re.sub(r'([a-z])\.([A-Z])', r'\1. \2', text)
    
    #segmenter = pysbd.Segmenter(language="en", clean=True)
    #sentences = segmenter.segment(text)
    sentences = nltk.sent_tokenize(text)
    
    clean_sentences = []
    stop_phrases = {"apply online", "click here", "equal opportunity employer", "visa sponsorship"} # for starters -- need to add more!
    for sentence in sentences:
        sentence_lower = sentence.lower()
        if len(sentence) < min_length:
            continue
        if any(phrase in sentence_lower for phrase in stop_phrases):
            continue
        clean_sentences.append(sentence.strip())
        
    return clean_sentences