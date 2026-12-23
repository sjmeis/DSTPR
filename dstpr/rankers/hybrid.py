# Copyright 2026 Stephen Meisenbacher
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
from sentence_transformers import SentenceTransformer, CrossEncoder
from dstpr.profiles import DomainProfile

class HybridRanker:
    def __init__(
        self,
        profile: DomainProfile,
        model: SentenceTransformer,
        cross_encoder_model: CrossEncoder = None,
    ):
        self.profile = profile
        self.model = model
        self.cross_encoder = cross_encoder_model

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
        flat_sentences: list[str],
        flat_embs: torch.Tensor,
        doc_sentence_counts: list[int],
        margin_auto_threshold: float = 0.08,
        margin_cross_threshold: float = -0.05,
        pos_absolute_floor: float = 0.30,
        action_boost_margin: float = 0.06,
        cross_prob_threshold: float = 0.30,
        min_doc_sentences: int = 3,
        batch_size: int = 512
    ) -> list[list[str]]:
        if not flat_sentences:
            return [[] for _ in doc_sentence_counts]

        action_re = self.profile._action_kw_re
        syntax_re = self.profile._syntax_start_re

        has_lexical_signal = [
            bool((action_re and action_re.search(s)) or (syntax_re and syntax_re.search(s)))
            for s in flat_sentences
        ]

        with torch.inference_mode():
            pos_sim = torch.matmul(flat_embs, self.pos_anchors.T)
            max_pos, _ = torch.max(pos_sim, dim=1)

            if self.neg_anchors is not None:
                neg_sim = torch.matmul(flat_embs, self.neg_anchors.T)
                max_neg, _ = torch.max(neg_sim, dim=1)
            else:
                max_neg = torch.zeros_like(max_pos)

            contrast_margin = max_pos - max_neg

            if any(has_lexical_signal):
                lexical_mask = torch.tensor(
                    has_lexical_signal, dtype=torch.bool, device=flat_embs.device
                )
                contrast_margin = torch.where(
                    lexical_mask,
                    contrast_margin + action_boost_margin,
                    contrast_margin,
                )

            auto_mask = (contrast_margin >= margin_auto_threshold) & (max_pos >= pos_absolute_floor)
            cross_mask = (
                (~auto_mask)
                & (
                    (contrast_margin >= margin_cross_threshold)
                    | (max_pos >= (pos_absolute_floor + 0.05))
                )
                & (max_pos >= 0.25)
            )
            auto_mask_list = auto_mask.cpu().tolist()
            cross_mask_list = cross_mask.cpu().tolist()
            contrast_margin_list = contrast_margin.cpu().tolist()
            max_pos_list = max_pos.cpu().tolist()

        cross_pair_map = {}
        for s, is_cross in zip(flat_sentences, cross_mask_list):
            if is_cross and s not in cross_pair_map:
                cross_pair_map[s] = self.profile.positive_semantic_anchors[0]

        cross_keep_set = set()
        if cross_pair_map:
            needs_cross_sorted = sorted(cross_pair_map.keys(), key=len)
            cross_inputs = [[cross_pair_map[sent], sent] for sent in needs_cross_sorted]

            cross_scores = self.cross_encoder.predict(
                cross_inputs,
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_tensor=True,
            )

            with torch.inference_mode():
                cross_probs = torch.sigmoid(cross_scores)
                survived_flags = (cross_probs >= cross_prob_threshold).cpu().tolist()

            cross_keep_set = {
                sent for sent, keep in zip(needs_cross_sorted, survived_flags) if keep
            }

        surviving_mask = [
            is_auto or (is_cross and (flat_sentences[idx] in cross_keep_set))
            for idx, (is_auto, is_cross) in enumerate(zip(auto_mask_list, cross_mask_list))
        ]

        filtered_docs = []
        c_offset = 0

        for count in doc_sentence_counts:
            if count == 0:
                filtered_docs.append([])
                continue

            doc_sents = flat_sentences[c_offset : c_offset + count]
            doc_mask = surviving_mask[c_offset : c_offset + count]
            kept = [s for s, keep in zip(doc_sents, doc_mask) if keep]

            if len(kept) < min(min_doc_sentences, count):
                doc_margins = contrast_margin_list[c_offset : c_offset + count]
                doc_pos = max_pos_list[c_offset : c_offset + count]

                # Combined quality score: positive similarity + contrastive margin
                doc_scores = [p + m for p, m in zip(doc_pos, doc_margins)]

                ranked_indices = sorted(range(count), key=lambda i: doc_scores[i], reverse=True)

                rescued_indices = set()
                for idx in ranked_indices:
                    if len(rescued_indices) >= min_doc_sentences:
                        break
                    if doc_margins[idx] >= -0.02 or has_lexical_signal[c_offset + idx]:
                        rescued_indices.add(idx)

                # if there is a sharp drop in scores, stop taking more
                if len(ranked_indices) >= 4:
                    top_score = doc_scores[ranked_indices[0]]
                    for idx in ranked_indices[len(rescued_indices):]:
                        if doc_scores[idx] < (0.60 * top_score) or doc_margins[idx] < -0.05:
                            break
                        rescued_indices.add(idx)

                current_kept_indices = {i for i, keep in enumerate(doc_mask) if keep}
                final_indices = sorted(current_kept_indices | rescued_indices)
                kept = [doc_sents[i] for i in final_indices]

            filtered_docs.append(kept)
            c_offset += count

        return filtered_docs