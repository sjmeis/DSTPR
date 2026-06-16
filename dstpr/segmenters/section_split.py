import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from dstpr.profiles import DomainProfile

class SemanticSectionRouter:
    def __init__(self, profile: DomainProfile, model_name: str = "all-MiniLM-L6-v2"):
        self.profile = profile
        self.model = SentenceTransformer(model_name)
        
        # semantic anchors
        self.anchor_embeddings = {
            key: self.model.encode(value) for key, value in self.profile.anchors.items()
        }
        
    def _is_potential_header(self, sentence: str) -> bool:
        words = sentence.split()
        return len(words) <= 7

    def _predict_section(self, header_sentence: str, threshold: float = 0.4) -> str | None:
        header_embedding = self.model.encode(header_sentence).reshape(1, -1)
        
        best_score = -1
        best_section = None
        for section, anchor_emb in self.anchor_embeddings.items():
            score = cosine_similarity(header_embedding, anchor_emb.reshape(1, -1))[0][0]
            if score > best_score:
                best_score = score
                best_section = section
                
        return best_section if best_score >= threshold else None

    def route_sentences(self, sentences: list[str]) -> dict[str, list[str]]:
        current_context = self.profile.default_section
        bucketed_text = {key: [] for key in self.profile.section_anchors.keys()}
        
        for sentence in sentences:
            if self._is_potential_header(sentence):
                detected_context = self._predict_section(sentence)
                if detected_context:
                    current_context = detected_context
                    continue
                    
            bucketed_text[current_context].append(sentence)
            
        return bucketed_text