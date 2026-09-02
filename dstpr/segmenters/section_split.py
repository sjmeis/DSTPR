import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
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
        raw_anchors = self.model.encode(
            anchor_texts,
            convert_to_tensor=True,
            show_progress_bar=False
        )
        self.anchor_embeddings = torch.nn.functional.normalize(raw_anchors, p=2, dim=1)

    def route_sentences(self, sentences: list[str]) -> dict[str, list[str]]:
        bucketed_text = {key: [] for key in self.section_keys}
        if not sentences:
            return bucketed_text
            
        window_texts = [" ".join(sentences[i : i + 3]) for i in range(len(sentences))]    

        with torch.inference_mode():
            window_embs = self.model.encode(
                window_texts,
                batch_size=256,
                convert_to_tensor=True,
                show_progress_bar=False
            )
            window_embs = torch.nn.functional.normalize(window_embs, p=2, dim=1)
            similarity_matrix = torch.matmul(window_embs, self.anchor_embeddings.T)
            best_section_indices = torch.argmax(similarity_matrix, dim=1).cpu().tolist()

        for idx, sentence in enumerate(sentences):
            clean_sentence = sentence.strip()
            if clean_sentence:
                sec_key = self.section_keys[best_section_indices[idx]]
                bucketed_text[sec_key].append(clean_sentence)

        return bucketed_text