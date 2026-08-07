import re
from dstpr.profiles import DomainProfile

def sanitize_outputs(sentences: list[str], profile: DomainProfile, min_length: int = 35) -> str:
    if not sentences:
        return ""
        
    seen = set()
    cleaned_pool = []
    
    leading_junk_pattern = re.compile(r'^[\s\-\d\.\,\*•■\:\>]+', re.IGNORECASE)
    junk_matcher = re.compile(profile.junk_line_regex, re.IGNORECASE) if profile.junk_line_regex else None
    
    for sentence in sentences:
        sent = sentence.strip()
        
        if sent.lower() in seen:
            continue
        seen.add(sent.lower())
        
        if junk_matcher and junk_matcher.search(sent):
            continue
        
        sent = leading_junk_pattern.sub('', sent)
        
        if sent:
            sent = sent[0].upper() + sent[1:]
            sent = re.sub(r'\s*\.+\s*', '. ', sent).strip()
            if not sent.endswith('.'):
                sent += '.'
            
        if len(sent) < min_length:
            continue
            
        if re.search(r'\b\d+[\.,]\d+$|\b\d+$', sent):
            continue
            
        cleaned_pool.append(sent)
        
    final_text = " ".join(cleaned_pool)
    final_text = re.sub(r'\s+', ' ', final_text)
    final_text = re.sub(r'\s*\.\s*', '. ', final_text)
    final_text = re.sub(r'\.+', '.', final_text)
    final_text = re.sub(r'\.+', '.', final_text)
    
    return final_text.strip()