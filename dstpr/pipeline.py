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
    def __init__(self, profile: DomainProfile, doc_chunk_size: int = 100, embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2", use_gpu: bool = False,):
        self.profile = profile
        self.doc_chunk_size = doc_chunk_size
        self.embedding_model = embedding_model
        self.use_gpu = use_gpu and torch.cuda.is_available()
        
        self.router = None
        self.ranker = None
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
                print(f"GPU Auto-Calibrated Batch Size: {self.inference_batch_size}")

                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                bi_encoder = SentenceTransformer(
                    self.embedding_model,
                    device="cuda",
                    model_kwargs={"dtype": dtype}
                )

                cross_encoder = CrossEncoder(
                    "cross-encoder/ms-marco-MiniLM-L-6-v2",
                    device="cuda",
                    model_kwargs={"dtype": dtype}
                )
            else:
                self.inference_batch_size = 256
                self.bi_encoder = SentenceTransformer(self.embedding_model, device=device)
                self.cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device=device)

            self.router = SemanticSectionRouter(profile=self.profile, model=bi_encoder)
            self.ranker = HybridRanker(
                profile=self.profile,
                model=bi_encoder,
                cross_encoder_model=cross_encoder,
            )
            self._is_initialized = True

    def _cpu_preprocess_chunk(self, raw_docs: list[str]) -> dict:
        doc_sentence_counts = []
        flat_sentences = []
        flat_windows = []

        for raw_text in raw_docs:
            if not raw_text or not isinstance(raw_text, str):
                doc_sentence_counts.append(0)
                continue

            sents = clean_and_split_chunks(raw_text, self.profile)
            n_sents = len(sents)
            doc_sentence_counts.append(len(sents))
            flat_sentences.extend(sents)

            for i in range(n_sents):
                window = " ".join(sents[max(0, i - 1) : min(n_sents, i + 2)])
                flat_windows.append(window)

        return {
            "doc_sentence_counts": doc_sentence_counts,
            "flat_sentences": flat_sentences,
            "flat_windows": flat_windows,
            "raw_docs_count": len(raw_docs)
        }

    def _gpu_execution_pass(self, prep_data: dict, threshold: float) -> list[str]:
        flat_sentences = prep_data["flat_sentences"]
        flat_windows = prep_data["flat_windows"]
        doc_sentence_counts = prep_data["doc_sentence_counts"]
        raw_docs_count = prep_data["raw_docs_count"]

        if not flat_sentences:
            return [""] * raw_docs_count

        doc_candidates = self.router.route_sentences(
            sentences=flat_sentences,
            windows=flat_windows,
            doc_sentence_counts=doc_sentence_counts,
            batch_size=self.inference_batch_size,
        )

        filtered_doc_sentences = self.ranker.rank_and_filter(
            sentences=doc_candidates,
            batch_size=self.inference_batch_size,
            final_threshold=threshold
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