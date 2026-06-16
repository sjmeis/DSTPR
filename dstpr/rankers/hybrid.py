import numpy as np
import re
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.metrics.pairwise import cosine_similarity
from dstpr.profiles import DomainProfile
import spacy

class HybridRanker:
    def __init__(self, profile: DomainProfile, model: SentenceTransformer = None, cross_encoder_model: CrossEncoder = None, semantic_weight: float = 0.7):
        self.profile = profile
        self.model = model if model else SentenceTransformer("all-MiniLM-L6-v2")
        self.semantic_weight = semantic_weight
        remainder = 1.0 - semantic_weight
        self.lexical_weight = remainder / 2
        self.pos_weight = remainder / 2
        
        self.anchor_embedding = self.model.encode(self.profile.target_semantic_anchor).reshape(1, -1)

        model_name = "en_core_web_sm"
        self.nlp = spacy.load(model_name, disable=["ner", "lemmatizer"])

        self.task_start_pattern = re.compile(
            rf"{self.profile.syntax_start_pattern}{self.profile.action_keywords_regex}", 
            re.IGNORECASE
        )

        self.cross_encoder = cross_encoder_model if cross_encoder_model else CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    def _calculate_lexical_score(self, sentence: str) -> float:
        clean_sentence = sentence.strip()

        if self.task_start_pattern.match(clean_sentence):
            return 1.0
        
        first_few_words = " ".join(clean_sentence.split()[:6])
        if re.search(self.profile.action_keywords_regex, first_few_words, re.IGNORECASE):
            return 0.6
            
        return 0.2
    
    def _calculate_grammatical_score(self, sentence: str) -> float:
        doc = self.nlp(sentence.strip())
        if not doc:
            return 0.2
            
        first_token = doc[0]
        if first_token.pos_ == "VERB" and first_token.tag_ == "VB":
            return 1.0
            
        for token in doc[:6]:
            if token.pos_ == "VERB" and token.tag_ in ["VB", "VBD", "VBG", "VBP"]:
                return 0.7
                
        return 0.2

    def rank_and_filter(self, sentences: list[str], bi_cutoff_pct: float = 0.75, final_threshold: float = 0.40) -> list[str]:
        if not sentences:
            return []
            
        sentence_embeddings = self.model.encode(sentences)
        sem_scores = cosine_similarity(sentence_embeddings, self.anchor_embedding).flatten()
        
        lex_scores = np.array([self._calculate_lexical_score(s) for s in sentences], dtype=float)
        pos_scores = np.array([self._calculate_grammatical_score(s) for s in sentences], dtype=float)
        
        def normalize_array(arr: np.ndarray) -> np.ndarray:
            arr_min, arr_max = arr.min(), arr.max()
            denom = arr_max - arr_min
            if denom < 1e-6:
                return np.ones_like(arr) if arr_max > 0.5 else np.zeros_like(arr)
            return (arr - arr_min) / denom

        sem_norm = normalize_array(sem_scores)
        lex_norm = normalize_array(lex_scores)
        pos_norm = normalize_array(pos_scores)
        
        hybrid_scores = (
            (sem_norm * self.semantic_weight) + 
            (lex_norm * self.lexical_weight) + 
            (pos_norm * self.pos_weight)
        )
        
        hybrid_pool = sorted(zip(sentences, hybrid_scores), key=lambda x: x[1], reverse=True)
        
        keep_k = max(3, int(len(sentences) * bi_cutoff_pct))
        candidate_pool = [item[0] for item in hybrid_pool[:keep_k]]
        
        if not candidate_pool:
            return []
        
        cross_inputs = [[self.profile.target_semantic_anchor, sent] for sent in candidate_pool]
        cross_scores = np.array(self.cross_encoder.predict(cross_inputs), dtype=float)
        
        cross_norm = normalize_array(cross_scores)
        
        final_results = []
        for sentence, norm_score in zip(candidate_pool, cross_norm):
            if norm_score >= final_threshold:
                final_results.append((sentence, norm_score))
                
        final_results.sort(key=lambda x: x[1], reverse=True)
        
        return [item[0] for item in final_results]