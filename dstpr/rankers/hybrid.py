import torch
from sentence_transformers import SentenceTransformer, CrossEncoder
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
            else CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")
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

    def _encode_sorted(self, texts: list[str], batch_size: int) -> torch.Tensor:
        if not texts:
            return torch.empty(0, device=self.pos_anchors.device)

        sorted_indices = sorted(range(len(texts)), key=lambda idx: len(texts[idx]))
        sorted_texts = [texts[idx] for idx in sorted_indices]

        with torch.inference_mode():
            sorted_embs = self.model.encode(
                sorted_texts,
                batch_size=batch_size,
                convert_to_tensor=True,
                show_progress_bar=False,
            )
            sorted_embs = torch.nn.functional.normalize(sorted_embs, p=2, dim=1)

            device = sorted_embs.device
            reverse_indices = torch.empty(len(texts), dtype=torch.long, device=device)
            reverse_indices[sorted_indices] = torch.arange(len(texts), device=device)
            return sorted_embs[reverse_indices]

    def rank_and_filter(
        self,
        flat_candidates: list[str],
        flat_cand_embs: torch.Tensor,
        doc_cand_counts: list[int],
        high_certainty_threshold: float = 0.40,
        low_certainty_threshold: float = 0.20,
        cross_prob_threshold: float = 0.30,
        min_fallback_sentences: int = 3,
        batch_size: int = 512
    ) -> list[list[str]]:
        if not flat_candidates:
            return [[] for _ in doc_cand_counts]

        action_re = self.profile._action_kw_re
        if action_re:
            lexical_boost = torch.tensor(
                [0.06 if action_re.search(s) else 0.0 for s in flat_candidates],
                dtype=flat_cand_embs.dtype,
                device=flat_cand_embs.device
            )
        else:
            lexical_boost = 0.0

        with torch.inference_mode():
            pos_sim = torch.matmul(flat_cand_embs, self.pos_anchors.T)
            max_pos, _ = torch.max(pos_sim, dim=1)

            if self.neg_anchors is not None:
                neg_sim = torch.matmul(flat_cand_embs, self.neg_anchors.T)
                max_neg, _ = torch.max(neg_sim, dim=1)
                # Only penalize when negative similarity is genuinely high (> 0.30)
                neg_penalty = torch.clamp(max_neg - 0.30, min=0.0) * 0.6
                net_scores = max_pos - neg_penalty + lexical_boost
            else:
                net_scores = max_pos + lexical_boost

            auto_mask = (net_scores >= high_certainty_threshold).cpu().tolist()
            cross_mask = ((net_scores >= low_certainty_threshold) & (net_scores < high_certainty_threshold)).cpu().tolist()
            net_scores_cpu = net_scores.cpu().tolist()

        needs_cross = list(dict.fromkeys([s for s, flag in zip(flat_candidates, cross_mask) if flag]))
        cross_keep_set = set()
        if needs_cross:
            needs_cross_sorted = sorted(needs_cross, key=len)
            primary_anchor = self.profile.positive_semantic_anchors[0]
            cross_inputs = [[primary_anchor, sent] for sent in needs_cross_sorted]

            cross_scores = self.cross_encoder.predict(
                cross_inputs,
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_tensor=True
            )

            with torch.inference_mode():
                cross_probs = torch.sigmoid(cross_scores)
                survived_flags = (cross_probs >= cross_prob_threshold).cpu().tolist()

            cross_keep_set = {sent for sent, keep in zip(needs_cross, survived_flags) if keep}

        surviving_mask = [
            is_auto or (is_cross and (flat_candidates[idx] in cross_keep_set))
            for idx, (is_auto, is_cross) in enumerate(zip(auto_mask, cross_mask))
        ]

        filtered_docs = []
        c_offset = 0
        for c_count in doc_cand_counts:
            if c_count == 0:
                filtered_docs.append([])
                continue

            doc_pool = flat_candidates[c_offset : c_offset + c_count]
            doc_mask = surviving_mask[c_offset : c_offset + c_count]
            kept = [sent for sent, keep in zip(doc_pool, doc_mask) if keep]

            if not kept and min_fallback_sentences > 0:
                doc_scores = net_scores_cpu[c_offset : c_offset + c_count]
                # Rank indices by score descending, keep top K that have at least > 0.10 score
                ranked_local_idxs = sorted(
                    range(c_count), key=lambda i: doc_scores[i], reverse=True
                )
                rescued_idxs = sorted([
                    i for i in ranked_local_idxs[:min_fallback_sentences]
                    if doc_scores[i] > 0.10
                ])
                kept = [doc_pool[i] for i in rescued_idxs]

            filtered_docs.append(kept)
            c_offset += c_count

        return filtered_docs