import os
import torch
from tqdm.auto import tqdm
from concurrent.futures import ThreadPoolExecutor
from datasets import Dataset
from sentence_transformers import SentenceTransformer, CrossEncoder
from dstpr.cleaners.pre_process import clean_and_split_chunks
from dstpr.cleaners.post_process import sanitize_outputs
from dstpr.segmenters.section_split import SemanticSectionRouter
from dstpr.rankers.hybrid import HybridRanker
from dstpr.profiles import DomainProfile

def get_optimal_gpu_batch_size(target_vram_ratio: float = 0.75) -> int:
    if not torch.cuda.is_available():
        return 64, 32
    device = torch.cuda.current_device()
    free_bytes, _ = torch.cuda.mem_get_info(device)
    free_mb = free_bytes / (1024 ** 2)
    usable_mb = free_mb * target_vram_ratio

    # Single-sentence Bi-Encoder: ~1.2 MB peak per sample (L <= 40)
    ideal_bi = int(usable_mb / 1.2)
    # Paired-input Cross-Encoder: ~4.5 MB peak per sample (L <= 128)
    ideal_cross = int(usable_mb / 4.5)

    def snap_pow2(val: int, min_val: int, max_val: int) -> int:
        if val <= min_val:
            return min_val
        val = min(val, max_val)
        return 1 << (val.bit_length() - 1)

    bi_batch = snap_pow2(ideal_bi, min_val=128, max_val=2048)
    cross_batch = snap_pow2(ideal_cross, min_val=64, max_val=512)

    return bi_batch, cross_batch

class ParallelPreprocessingPipeline:
    def __init__(self, profile: DomainProfile, doc_chunk_size: int = 100, 
                 embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2", 
                 cross_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", 
                 use_gpu: bool = False
        ):
        self.profile = profile
        self.doc_chunk_size = doc_chunk_size
        self.embedding_model = embedding_model
        self.cross_model = cross_model
        self.use_gpu = use_gpu and torch.cuda.is_available()
        
        self.router = None
        self.ranker = None
        self.bi_batch_size = 512
        self.cross_batch_size = 256
        self._is_initialized = False

    def _lazy_init_resources(self):
        if not self._is_initialized:
            torch.set_grad_enabled(False)
            device = "cuda" if self.use_gpu else "cpu"

            if self.use_gpu:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True

                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                self.bi_encoder = SentenceTransformer(
                    self.embedding_model,
                    device="cuda",
                    model_kwargs={"dtype": dtype}
                )

                self.cross_encoder = CrossEncoder(
                    self.cross_model,
                    device="cuda",
                    model_kwargs={"dtype": dtype}
                )
            else:
                self.bi_encoder = SentenceTransformer(self.embedding_model, device=device)
                self.cross_encoder = CrossEncoder(self.cross_model, device=device)

            self.bi_batch_size, self.cross_batch_size = get_optimal_gpu_batch_size()
            print(f"Auto-Calibrated Batch Size: Bi | {self.bi_batch_size}, Cross | {self.cross_batch_size}")

            self.ranker = HybridRanker(
                profile=self.profile,
                model=self.bi_encoder,
                cross_encoder_model=self.cross_encoder,
            )
            self._is_initialized = True

    def _cpu_preprocess_chunk(self, raw_docs: list[str]) -> dict:
        doc_sentence_counts = []
        flat_sentences = []

        for raw_text in raw_docs:
            if not raw_text or not isinstance(raw_text, str):
                doc_sentence_counts.append(0)
                continue

            sents = clean_and_split_chunks(raw_text, self.profile)
            doc_sentence_counts.append(len(sents))
            flat_sentences.extend(sents)

        return {
            "doc_sentence_counts": doc_sentence_counts,
            "flat_sentences": flat_sentences,
            "raw_docs_count": len(raw_docs)
        }

    def _gpu_execution_pass(self, prep_data: dict, threshold: float) -> list[str]:
        flat_sentences = prep_data["flat_sentences"]
        doc_sentence_counts = prep_data["doc_sentence_counts"]
        raw_docs_count = prep_data["raw_docs_count"]

        if not flat_sentences:
            return [""] * raw_docs_count

        unique_sents = list(dict.fromkeys(flat_sentences))
        norm_unique = self.ranker._encode_sorted(unique_sents, batch_size=self.bi_batch_size)

        with torch.inference_mode():
            emb_map = {s: norm_unique[i] for i, s in enumerate(unique_sents)}
            all_sent_embs = torch.stack([emb_map[s] for s in flat_sentences])

        filtered_doc_sentences = self.ranker.rank_and_filter(
            flat_candidates=flat_sentences,
            flat_cand_embs=all_sent_embs,
            doc_cand_counts=doc_sentence_counts,
            cross_prob_threshold=threshold,
            batch_size=self.cross_batch_size
        )

        return [sanitize_outputs(sents, self.profile) for sents in filtered_doc_sentences]

    def process(self, texts: list[str], threshold: float = 0.40) -> list[str]:
        if not texts:
            return []

        self._lazy_init_resources()
        all_cleaned_documents = []
        num_docs = len(texts)

        with ThreadPoolExecutor(max_workers=2) as executor:
            # Prefetch and start preprocessing on the first chunk
            first_chunk = texts[0 : self.doc_chunk_size]
            future_prep = executor.submit(self._cpu_preprocess_chunk, first_chunk)

            total_chunks = (num_docs + self.doc_chunk_size - 1) // self.doc_chunk_size
            pbar = tqdm(total=total_chunks, desc="Batch Processing")

            for chunk_idx in range(0, num_docs, self.doc_chunk_size):
                current_prep_data = future_prep.result()

                next_start = chunk_idx + self.doc_chunk_size
                if next_start < num_docs:
                    next_chunk = texts[next_start : next_start + self.doc_chunk_size]
                    future_prep = executor.submit(self._cpu_preprocess_chunk, next_chunk)

                chunk_results = self._gpu_execution_pass(current_prep_data, threshold)
                all_cleaned_documents.extend(chunk_results)
                pbar.update(1)

            pbar.close()

        return all_cleaned_documents