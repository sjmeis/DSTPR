import torch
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

        with torch.inference_mode():
            pos_raw = self.model.encode(
                self.profile.positive_semantic_anchors,
                convert_to_tensor=True,
                show_progress_bar=False
            )
            self.pos_anchors = torch.nn.functional.normalize(pos_raw, p=2, dim=1)

            if self.profile.negative_semantic_anchors:
                neg_raw = self.model.encode(
                    self.profile.negative_semantic_anchors,
                    convert_to_tensor=True,
                    show_progress_bar=False
                )
                self.neg_anchors = torch.nn.functional.normalize(neg_raw, p=2, dim=1)
            else:
                self.neg_anchors = None

    def rank_and_filter(
        self,
        sentences: list[str],
        high_certainty_threshold: float = 0.60,
        low_certainty_threshold: float = 0.30,
        final_threshold: float = 0.40,
        batch_size: int = 512
    ) -> list[str]:
        if not sentences:
            return []

        unique_sentences = list(dict.fromkeys(sentences))

        with torch.inference_mode():
            raw_embs = self.model.encode(
                unique_sentences,
                batch_size=batch_size,
                convert_to_tensor=True,
                show_progress_bar=False
            )
            norm_unique = torch.nn.functional.normalize(raw_embs, p=2, dim=1)

            if len(unique_sentences) == len(sentences):
                sentence_embeddings = norm_unique
            else:
                emb_map = {s: norm_unique[i] for i, s in enumerate(unique_sentences)}
                sentence_embeddings = torch.stack([emb_map[s] for s in sentences])

            pos_sim = torch.matmul(sentence_embeddings, self.pos_anchors.T)
            max_pos, _ = torch.max(pos_sim, dim=1)

            if self.neg_anchors is not None:
                neg_sim = torch.matmul(sentence_embeddings, self.neg_anchors.T)
                max_neg, _ = torch.max(neg_sim, dim=1)
                net_scores = max_pos - (0.5 * max_neg)
            else:
                net_scores = max_pos

            score_min, score_max = net_scores.min(), net_scores.max()
            if (score_max - score_min) > 1e-6:
                norm_scores = (net_scores - score_min) / (score_max - score_min)
            else:
                norm_scores = net_scores

            # Filter masks
            auto_mask = norm_scores >= high_certainty_threshold
            cross_mask = (norm_scores >= low_certainty_threshold) & (~auto_mask)

            auto_accepted = [s for s, flag in zip(sentences, auto_mask.tolist()) if flag]
            needs_cross = [s for s, flag in zip(sentences, cross_mask.tolist()) if flag]

        if not needs_cross:
            return auto_accepted

        primary_anchor = self.profile.positive_semantic_anchors[0]
        cross_inputs = [[primary_anchor, sent] for sent in needs_cross]

        cross_scores = self.cross_encoder.predict(
            cross_inputs,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_tensor=True
        )

        with torch.inference_mode():
            cross_probs = torch.sigmoid(cross_scores)
            survived_cross_flags = (cross_probs >= final_threshold).tolist()

        cross_accepted = [
            sent for sent, keep in zip(needs_cross, survived_cross_flags) if keep
        ]

        surviving_set = set(auto_accepted + cross_accepted)
        return [s for s in sentences if s in surviving_set]