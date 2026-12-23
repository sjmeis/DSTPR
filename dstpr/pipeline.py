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
from tqdm.auto import tqdm
from concurrent.futures import ThreadPoolExecutor
from sentence_transformers import SentenceTransformer, CrossEncoder
from dstpr.cleaners.pre_process import normalize_raw_document
from dstpr.cleaners.post_process import sanitize_outputs
from dstpr.cleaners.sat_splitter import BatchedSaTSplitter
from dstpr.rankers.hybrid import HybridRanker
from dstpr.profiles import DomainProfile

def get_optimal_gpu_batch_size(target_vram_ratio: float = 0.75) -> tuple[int, int]:
    if not torch.cuda.is_available():
        return 64, 16
    device = torch.cuda.current_device()
    free_bytes, _ = torch.cuda.mem_get_info(device)
    free_mb = free_bytes / (1024 ** 2)
    usable_mb = free_mb * target_vram_ratio

    # BAAI/bge-small-en-v1.5 (33M params, L <= 64): ~1.5 MB peak per sample in FP16
    ideal_bi = int(usable_mb / 1.5)

    # BAAI/bge-reranker-base (110M params, L <= 128 paired): ~16 MB peak per sample in FP16
    ideal_cross = int(usable_mb / 16.0)

    def snap_pow2(val: int, min_val: int, max_val: int) -> int:
        if val <= min_val:
            return min_val
        val = min(val, max_val)
        return 1 << (val.bit_length() - 1)

    bi_batch = snap_pow2(ideal_bi, min_val=128, max_val=2048)
    cross_batch = snap_pow2(ideal_cross, min_val=32, max_val=256)

    return bi_batch, cross_batch

class ParallelPreprocessingPipeline:
    def __init__(self, profile: DomainProfile, doc_chunk_size: int = 100, 
                 embedding_model: str = "BAAI/bge-small-en-v1.5", 
                 cross_model: str = "BAAI/bge-reranker-base", 
                 use_gpu: bool = False
        ):
        self.profile = profile
        self.doc_chunk_size = doc_chunk_size
        self.embedding_model = embedding_model
        self.cross_model = cross_model
        self.use_gpu = use_gpu and torch.cuda.is_available()

        self.sat_splitter = None
        self.ranker = None
        self.bi_batch_size = 512
        self.cross_batch_size = 128
        self._is_initialized = False

    def _lazy_init_resources(self):
        if not self._is_initialized:
            torch.set_grad_enabled(False)
            device = "cuda" if self.use_gpu else "cpu"

            self.sat_splitter = BatchedSaTSplitter(
                model_name="sat-3l-sm", 
                device="cuda" if self.use_gpu else "cpu"
            )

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

    def _cpu_preprocess_chunk(self, raw_docs: list[str]) -> list[str]:
        return [normalize_raw_document(doc, self.profile) for doc in raw_docs]

    def _gpu_execution_pass(self, normalized_docs: list[str], threshold: float) -> list[str]:
        if not any(normalized_docs):
            return [""] * len(normalized_docs)

        doc_sentence_lists = self.sat_splitter.split_two_pass(
            cleaned_docs=normalized_docs,
            profile=self.profile,
            batch_size=self.bi_batch_size,
            min_length=15
        )

        flat_sentences = []
        doc_sentence_counts = []
        for sents in doc_sentence_lists:
            doc_sentence_counts.append(len(sents))
            flat_sentences.extend(sents)

        if not flat_sentences:
            return [""] * len(normalized_docs)

        unique_sents = list(dict.fromkeys(flat_sentences))
        norm_unique = self.ranker._encode_sorted(unique_sents, batch_size=self.bi_batch_size)

        with torch.inference_mode():
            emb_map = {s: norm_unique[i] for i, s in enumerate(unique_sents)}
            flat_embs = torch.stack([emb_map[s] for s in flat_sentences])

        filtered_doc_sentences = self.ranker.rank_and_filter(
            flat_sentences=flat_sentences,
            flat_embs=flat_embs,
            doc_sentence_counts=doc_sentence_counts,
            cross_prob_threshold=threshold,
            batch_size=self.cross_batch_size,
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