import re
from dstpr.profiles import DomainProfile

LEADING_JUNK_RE = re.compile(r'^[\s\-\d\.\,\*•■\:\>]+')
TRAILING_NUM_RE = re.compile(r'\b\d+[\.,]\d+$|\b\d+$')
MULTI_DOT_SPACE_RE = re.compile(r'\s*\.+\s*')

def sanitize_outputs(sentences: list[str], profile: DomainProfile, min_length: int = 20) -> str:
    if not sentences:
        return ""
        
    seen = set()
    cleaned_pool = []
    
    junk_matcher = profile._junk_line_re
    
    for sentence in sentences:
        sent = sentence.strip()
        
        if sent.lower() in seen:
            continue
        seen.add(sent.lower())
        
        if junk_matcher and junk_matcher.search(sent):
            continue
        
        sent = LEADING_JUNK_RE.sub('', sent)
        
        if sent:
            sent = sent[0].upper() + sent[1:]
            sent = MULTI_DOT_SPACE_RE.sub('. ', sent).strip()
            if not sent.endswith('.'):
                sent += '.'
            
        if len(sent) < min_length:
            continue
            
        if TRAILING_NUM_RE.search(sent):
            continue
            
        cleaned_pool.append(sent)
        
    final_text = " ".join(cleaned_pool)
    final_text = re.sub(r'\s+', ' ', final_text)
    final_text = re.sub(r'\s*\.\s*', '. ', final_text)
    final_text = re.sub(r'\.+', '.', final_text)
    
    return final_text.strip()