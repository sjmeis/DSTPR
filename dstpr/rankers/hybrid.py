import re
import numpy as np
import spacy
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.metrics.pairwise import cosine_similarity
from dstpr.profiles import DomainProfile

class HybridRanker:
    def __init__(
        self,
        profile: DomainProfile,
        model: SentenceTransformer = None,
        cross_encoder_model: CrossEncoder = None,
    ):
        self.profile = profile
        self.model = model if model else SentenceTransformer("all-MiniLM-L6-v2")
        self.cross_encoder = (
            cross_encoder_model
            if cross_encoder_model
            else CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        )

        pos_raw = self.model.encode(self.profile.positive_semantic_anchors)
        self.pos_anchors = pos_raw / np.linalg.norm(pos_raw, axis=1, keepdims=True)

        if self.profile.negative_semantic_anchors:
            neg_raw = self.model.encode(self.profile.negative_semantic_anchors)
            self.neg_anchors = neg_raw / np.linalg.norm(neg_raw, axis=1, keepdims=True)
        else:
            self.neg_anchors = None

    def _calculate_structural_weight(self, sentence: str) -> float:
        char_len = len(sentence.strip())
        if char_len < 20:
            return 0.3
        if char_len > 350:
            return 0.5
        return 1.0

    def rank_and_filter(
        self,
        sentences: list[str],
        high_certainty_threshold: float = 0.70,
        low_certainty_threshold: float = 0.30,
        final_threshold: float = 0.40,
    ) -> list[str]:
        if not sentences:
            return []

        unique_sentences = list(set(sentences))
        sentence_embeddings = self.model.encode(unique_sentences, convert_to_numpy=True).astype(np.float32)

        norms = np.linalg.norm(sentence_embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normalized_embs = sentence_embeddings / norms
        
        emb_map = dict(zip(unique_sentences, normalized_embs))
        sentence_embeddings = np.array([emb_map[s] for s in sentences])

        pos_sim = np.dot(sentence_embeddings, self.pos_anchors.T)
        max_pos = np.max(pos_sim, axis=1)

        if self.neg_anchors is not None:
            neg_sim = np.dot(sentence_embeddings, self.neg_anchors.T)
            max_neg = np.max(neg_sim, axis=1)
            net_scores = max_pos - (0.5 * max_neg)
        else:
            net_scores = max_pos

        score_min, score_max = net_scores.min(), net_scores.max()
        if score_max - score_min > 1e-6:
            norm_scores = (net_scores - score_min) / (score_max - score_min)
        else:
            norm_scores = net_scores

        auto_accepted = []
        needs_cross_encoding = []

        for sent, score in zip(sentences, norm_scores):
            if score >= high_certainty_threshold:
                auto_accepted.append(sent) 
            elif score >= low_certainty_threshold:
                needs_cross_encoding.append(sent)

        if not needs_cross_encoding:
            return auto_accepted

        primary_anchor = self.profile.positive_semantic_anchors[0]
        cross_inputs = [[primary_anchor, sent] for sent in needs_cross_encoding]
        
        cross_scores = np.array(self.cross_encoder.predict(cross_inputs), dtype=float)
        cross_probs = 1 / (1 + np.exp(-cross_scores))
        
        cross_accepted = [
            sent for sent, score in zip(needs_cross_encoding, cross_probs)
            if score >= final_threshold
        ]

        surviving_set = set(auto_accepted + cross_accepted)
        return [s for s in sentences if s in surviving_set]