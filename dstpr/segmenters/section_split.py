import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from dstpr.profiles import DomainProfile

class SemanticSectionRouter:
    def __init__(self, profile: DomainProfile, model: SentenceTransformer):
        self.profile = profile
        self.model = model

        self.section_keys = list(self.profile.anchors.keys())
        self.default_idx = (
            self.section_keys.index(self.profile.default_section)
            if self.profile.default_section in self.section_keys else 0
        )
        
        anchor_texts = [self.profile.anchors[k] for k in self.section_keys]
        with torch.inference_mode():
            raw_anchors = self.model.encode(
                anchor_texts,
                convert_to_tensor=True,
                show_progress_bar=False
            )
            self.anchor_embeddings = torch.nn.functional.normalize(raw_anchors, p=2, dim=1)

    def _encode_sorted(self, texts: list[str], batch_size: int = 512) -> torch.Tensor:
        if not texts:
            return torch.empty(0, device=self.anchor_embeddings.device)

        sorted_indices = sorted(range(len(texts)), key=lambda idx: len(texts[idx]))
        sorted_texts = [texts[idx] for idx in sorted_indices]

        sorted_embs = self.model.encode(
            sorted_texts,
            batch_size=batch_size,
            convert_to_tensor=True,
            show_progress_bar=False
        )
        sorted_embs = torch.nn.functional.normalize(sorted_embs, p=2, dim=1)

        device = sorted_embs.device
        reverse_indices = torch.empty(len(texts), dtype=torch.long, device=device)
        reverse_indices[sorted_indices] = torch.arange(len(texts), device=device)
        return sorted_embs[reverse_indices]

    def route_sentences(
            self, 
            sentences: list[str], 
            windows: list[str],
            doc_sentence_counts: list[int],
            min_confidence: float = 0.20,
            batch_size: int = 512
        ) -> dict[str, list[str]]:
        if not sentences:
            return [[] for _ in doc_sentence_counts]

        window_embs = self._encode_sorted(windows, batch_size=batch_size) 

        with torch.inference_mode():
            sim_sections = torch.matmul(window_embs, self.anchor_embeddings.T)
            best_scores, best_indices = torch.max(sim_sections, dim=1)

            confident_mask = best_scores >= min_confidence
            fallback_tensor = torch.full_like(best_indices, self.default_idx)
            routed_indices = torch.where(
                confident_mask, best_indices, fallback_tensor
            ).cpu().tolist()

        target_section_set = set(self.profile.target_sections)
        doc_candidates = []
        curr_offset = 0

        for count in doc_sentence_counts:
            if count == 0:
                doc_candidates.append([])
                continue

            doc_sents = sentences[curr_offset : curr_offset + count]
            doc_secs = [
                self.section_keys[idx]
                for idx in routed_indices[curr_offset : curr_offset + count]
            ]

            targets = [s for s, sec in zip(doc_sents, doc_secs) if sec in target_section_set]

            if not targets:
                targets = doc_sents

            doc_candidates.append(targets)
            curr_offset += count

        return doc_candidates