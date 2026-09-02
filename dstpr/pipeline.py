import os
import torch
from tqdm.auto import tqdm
from datasets import Dataset
from sentence_transformers import SentenceTransformer, CrossEncoder
from dstpr.cleaners.pre_process import clean_and_split_chunks
from dstpr.cleaners.post_process import sanitize_outputs
from dstpr.segmenters.section_split import SemanticSectionRouter
from dstpr.rankers.hybrid import HybridRanker
from dstpr.profiles import DomainProfile

def get_optimal_gpu_batch_size(target_vram_ratio: float = 0.75) -> int:
    if not torch.cuda.is_available():
        return 64
    device = torch.cuda.current_device()
    free_bytes, _ = torch.cuda.mem_get_info(device)
    free_mb = free_bytes / (1024 ** 2)
    # Estimate ~1.2MB memory per sample in FP16
    ideal = int((free_mb * target_vram_ratio) / 1.2)
    if ideal <= 128:
        return 128
    power_of_two = 1 << (ideal.bit_length() - 1)
    return min(max(power_of_two, 128), 4096)

class ParallelPreprocessingPipeline:
    def __init__(self, profile: DomainProfile, doc_chunk_size: int = 100, embedding_model: str = "all-MiniLM-L6-v2", use_gpu: bool = False,):
        self.profile = profile
        self.doc_chunk_size = doc_chunk_size
        self.embedding_model = embedding_model
        self.use_gpu = use_gpu and torch.cuda.is_available()
        
        self.bi_encoder = None
        self.cross_encoder = None
        self.pos_anchors = None
        self.neg_anchors = None
        self.section_anchors = None
        self.section_keys = list(self.profile.anchors.keys())
        self.inference_batch_size = 512
        self._is_initialized = False

    def _lazy_init_resources(self):
        if not self._is_initialized:
            torch.set_grad_enabled(False)
            device = "cuda" if self.use_gpu else "cpu"

            if self.use_gpu:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
                self.inference_batch_size = get_optimal_gpu_batch_size()
                print(f"GPU Auto-Calibrated Tensor Batch Size: {self.inference_batch_size}")

                self.bi_encoder = SentenceTransformer(self.embedding_model, device=device).half()
                self.cross_encoder = CrossEncoder(
                    "cross-encoder/ms-marco-MiniLM-L-6-v2",
                    device=device,
                    model_kwargs={"dtype": torch.float16}
                )
            else:
                self.inference_batch_size = 256
                self.bi_encoder = SentenceTransformer(self.embedding_model, device=device)
                self.cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device=device)

            with torch.inference_mode():
                sec_raw = self.bi_encoder.encode(
                    [self.profile.anchors[k] for k in self.section_keys],
                    convert_to_tensor=True,
                    show_progress_bar=False
                )
                self.section_anchors = torch.nn.functional.normalize(sec_raw, p=2, dim=1)

                pos_raw = self.bi_encoder.encode(
                    self.profile.positive_semantic_anchors,
                    convert_to_tensor=True,
                    show_progress_bar=False
                )
                self.pos_anchors = torch.nn.functional.normalize(pos_raw, p=2, dim=1)

                if self.profile.negative_semantic_anchors:
                    neg_raw = self.bi_encoder.encode(
                        self.profile.negative_semantic_anchors,
                        convert_to_tensor=True,
                        show_progress_bar=False
                    )
                    self.neg_anchors = torch.nn.functional.normalize(neg_raw, p=2, dim=1)
                else:
                    self.neg_anchors = None

            self._is_initialized = True

    def process(self, texts: list[str], threshold: float = 0.40) -> list[str]:
        if not texts:
            return []

        self._lazy_init_resources()
        all_cleaned_documents = []

        for chunk_idx in tqdm(range(0, len(texts), self.doc_chunk_size), desc="GPU Batches"):
            raw_docs = texts[chunk_idx : chunk_idx + self.doc_chunk_size]


            doc_sentence_counts = []
            flat_sentences = []
            flat_windows = []

            for raw_text in raw_docs:
                if not raw_text or not isinstance(raw_text, str):
                    doc_sentence_counts.append(0)
                    continue

                sents = clean_and_split_chunks(raw_text, self.profile)
                doc_sentence_counts.append(len(sents))
                flat_sentences.extend(sents)

                for i in range(len(sents)):
                    flat_windows.append(" ".join(sents[i : i + 3]))

            if not flat_sentences:
                all_cleaned_documents.extend([""] * len(raw_docs))
                continue


            with torch.inference_mode():
                window_embs = self.bi_encoder.encode(
                    flat_windows,
                    batch_size=self.inference_batch_size,
                    convert_to_tensor=True,
                    show_progress_bar=False
                )
                window_embs = torch.nn.functional.normalize(window_embs, p=2, dim=1)

                sim_sections = torch.matmul(window_embs, self.section_anchors.T)
                best_sec_indices = torch.argmax(sim_sections, dim=1).cpu().tolist()

            target_section_set = set(self.profile.target_sections)
            
            doc_candidate_sentences = []
            curr_offset = 0
            for count in doc_sentence_counts:
                if count == 0:
                    doc_candidate_sentences.append([])
                    continue

                doc_sents = flat_sentences[curr_offset : curr_offset + count]
                doc_secs = [self.section_keys[idx] for idx in best_sec_indices[curr_offset : curr_offset + count]]

                targets = [s for s, sec in zip(doc_sents, doc_secs) if sec in target_section_set]
                if not targets:
                    targets = doc_sents

                doc_candidate_sentences.append(targets)
                curr_offset += count

            flat_candidates = []
            doc_cand_counts = []
            for c_list in doc_candidate_sentences:
                doc_cand_counts.append(len(c_list))
                flat_candidates.extend(c_list)

            if not flat_candidates:
                all_cleaned_documents.extend([""] * len(raw_docs))
                continue

            unique_candidates = list(dict.fromkeys(flat_candidates))

            with torch.inference_mode():
                raw_unique_embs = self.bi_encoder.encode(
                    unique_candidates,
                    batch_size=self.inference_batch_size,
                    convert_to_tensor=True,
                    show_progress_bar=False
                )
                norm_unique = torch.nn.functional.normalize(raw_unique_embs, p=2, dim=1)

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

            auto_mask = (norm_scores >= 0.60).cpu().tolist()
            cross_mask = ((norm_scores >= 0.30) & (norm_scores < 0.60)).cpu().tolist()

            auto_accepted_global = set([s for s, flag in zip(flat_candidates, auto_mask) if flag])
            needs_cross_global = list(dict.fromkeys([s for s, flag in zip(flat_candidates, cross_mask) if flag]))


            cross_accepted_global = set()
            if needs_cross_global:
                primary_anchor = self.profile.positive_semantic_anchors[0]
                cross_inputs = [[primary_anchor, sent] for sent in needs_cross_global]

                cross_scores = self.cross_encoder.predict(
                    cross_inputs,
                    batch_size=self.inference_batch_size,
                    show_progress_bar=False,
                    convert_to_tensor=True
                )

                with torch.inference_mode():
                    cross_probs = torch.sigmoid(cross_scores)
                    survived_flags = (cross_probs >= threshold).cpu().tolist()

                cross_accepted_global = set([
                    sent for sent, keep in zip(needs_cross_global, survived_flags) if keep
                ])

            all_surviving_sentences = auto_accepted_global | cross_accepted_global
            
            c_offset = 0
            for c_count in doc_cand_counts:
                if c_count == 0:
                    all_cleaned_documents.append("")
                    continue

                doc_pool = flat_candidates[c_offset : c_offset + c_count]
                filtered = [s for s in doc_pool if s in all_surviving_sentences]
                sanitized_doc = sanitize_outputs(filtered, self.profile)
                all_cleaned_documents.append(sanitized_doc)
                c_offset += c_count

        return all_cleaned_documents