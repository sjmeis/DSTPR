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
        sentences: list[list[str]],
        high_certainty_threshold: float = 0.60,
        low_certainty_threshold: float = 0.20,
        batch_size: int = 512
    ) -> list[list[str]]:
        flat_candidates = []
        doc_cand_counts = []
        for c_list in sentences:
            doc_cand_counts.append(len(c_list))
            flat_candidates.extend(c_list)

        if not flat_candidates:
            return [[] for _ in sentences]

        unique_candidates = list(dict.fromkeys(flat_candidates))
        norm_unique = self._encode_sorted(unique_candidates, batch_size=batch_size)

        with torch.inference_mode():
            emb_map = {s: norm_unique[i] for i, s in enumerate(unique_candidates)}
            flat_cand_embs = torch.stack([emb_map[s] for s in flat_candidates])

            pos_sim = torch.matmul(flat_cand_embs, self.pos_anchors.T)
            max_pos, _ = torch.max(pos_sim, dim=1)

            if self.neg_anchors is not None:
                neg_sim = torch.matmul(flat_cand_embs, self.neg_anchors.T)
                max_neg, _ = torch.max(neg_sim, dim=1)
                net_scores = max_pos - (0.5 * max_neg)
            else:
                net_scores = max_pos

            score_min, score_max = net_scores.min().item(), net_scores.max().item()
            if (score_max - score_min) > 1e-6:
                norm_scores = (net_scores - score_min) / (score_max - score_min)
            else:
                norm_scores = net_scores

            auto_mask = (norm_scores >= high_certainty_threshold).cpu().tolist()
            cross_mask = (
                (norm_scores >= low_certainty_threshold)
                & (norm_scores < high_certainty_threshold)
            ).cpu().tolist()
            needs_cross = list(
                dict.fromkeys(
                    [s for s, flag in zip(flat_candidates, cross_mask) if flag]
                )
            )

        cross_keep_set = set()
        if needs_cross:
            primary_anchor = self.profile.positive_semantic_anchors[0]
            cross_inputs = [[primary_anchor, sent] for sent in needs_cross]

            cross_scores = self.cross_encoder.predict(
                cross_inputs,
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_tensor=True,
            )

            with torch.inference_mode():
                survived_flags = (cross_scores >= 0.0).cpu().tolist()

            cross_keep_set = set(
                [sent for sent, keep in zip(needs_cross, survived_flags) if keep]
            )

        surviving_mask = [False] * len(flat_candidates)
        for idx, is_auto in enumerate(auto_mask):
            if is_auto:
                surviving_mask[idx] = True
            elif cross_mask[idx] and (flat_candidates[idx] in cross_keep_set):
                surviving_mask[idx] = True

        filtered_docs = []
        c_offset = 0
        for c_count in doc_cand_counts:
            if c_count == 0:
                filtered_docs.append([])
                continue

            doc_pool = flat_candidates[c_offset : c_offset + c_count]
            doc_mask = surviving_mask[c_offset : c_offset + c_count]
            filtered_docs.append([sent for sent, keep in zip(doc_pool, doc_mask) if keep])
            c_offset += c_count

        return filtered_docs