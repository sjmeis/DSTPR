import numpy as np
import re
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from dstpr.profiles import DomainProfile

class HybridTaskRanker:
    def __init__(self, profile: DomainProfile, model: SentenceTransformer = None, semantic_weight: float = 0.7):
        self.profile = profile
        self.model = model if model else SentenceTransformer("all-MiniLM-L6-v2")
        self.semantic_weight = semantic_weight
        self.lexical_weight = 1.0 - semantic_weight
        
        self.anchor_embedding = self.model.encode(self.profile.target_semantic_anchor).reshape(1, -1)

        self.task_start_pattern = re.compile(
            rf"{self.profile.syntax_start_pattern}{self.profile.action_keywords_regex}", 
            re.IGNORECASE
        )

    def _calculate_lexical_score(self, sentence: str) -> float:
        clean_sentence = sentence.strip()

        if self.task_start_pattern.match(clean_sentence):
            return 1.0
        
        first_few_words = " ".join(clean_sentence.split()[:6])
        if re.search(self.profile.action_keywords_regex, first_few_words, re.IGNORECASE):
            return 0.6
            
        return 0.2

    def rank_and_filter(self, sentences: list[str], threshold: float = 0.40) -> list[str]:
        if not sentences:
            return []
            
        sentence_embeddings = self.model.encode(sentences)
        semantic_scores = cosine_similarity(sentence_embeddings, self.anchor_embedding).flatten()
        
        hybrid_results = []
        for sentence, sem_score in zip(sentences, semantic_scores):
            lex_score = self._calculate_lexical_score(sentence)
            
            hybrid_score = (sem_score * self.semantic_weight) + (lex_score * self.lexical_weight)
            
            if hybrid_score >= threshold:
                hybrid_results.append((sentence, hybrid_score))
        
        hybrid_results.sort(key=lambda x: x[1], reverse=True)
        
        return [item[0] for item in hybrid_results]