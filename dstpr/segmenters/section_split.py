import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from dstpr.profiles import DomainProfile

class SemanticSectionRouter:
    def __init__(self, profile: DomainProfile, model: SentenceTransformer):
        self.profile = profile
        self.model = model
        
        self.anchor_embeddings = {
            key: self.model.encode(value).reshape(1, -1) 
            for key, value in self.profile.anchors.items()
        }

    def route_sentences(self, sentences: list[str]) -> dict[str, list[str]]:
        bucketed_text = {key: [] for key in self.profile.anchors.keys()}
        if not sentences:
            return bucketed_text
            
        window_texts = []
        for i in range(len(sentences)):
            context_chunk = " ".join(sentences[i:i+3])
            window_texts.append(context_chunk)
            
        window_embeddings = self.model.encode(window_texts)
        
        for idx, sentence in enumerate(sentences):
            clean_sentence = sentence.strip()
            if not clean_sentence:
                continue
                
            current_embedding = window_embeddings[idx].reshape(1, -1)
            
            best_score = -1
            best_section = self.profile.default_section  # Fallback default
            
            for section_key, anchor_emb in self.anchor_embeddings.items():
                score = cosine_similarity(current_embedding, anchor_emb)[0][0]
                if score > best_score:
                    best_score = score
                    best_section = section_key
                    
            bucketed_text[best_section].append(clean_sentence)
            
        return bucketed_text