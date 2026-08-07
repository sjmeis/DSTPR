import os
import torch
import datasets
from datasets import Dataset
from sentence_transformers import SentenceTransformer, CrossEncoder
from dstpr.cleaners.pre_process import clean_and_split_chunks
from dstpr.cleaners.post_process import sanitize_outputs
from dstpr.segmenters.section_split import SemanticSectionRouter
from dstpr.rankers.hybrid import HybridRanker
from dstpr.profiles import DomainProfile

class ParallelPreprocessingPipeline:
    def __init__(self, profile: DomainProfile, batch_size: int = 2048, embedding_model: str = "all-MiniLM-L6-v2", use_gpu: bool = False,):
        self.profile = profile
        self.batch_size = batch_size
        self.embedding_model = embedding_model
        self.use_gpu = use_gpu and torch.cuda.is_available()
        
        self.router = None
        self.ranker = None
        self._is_initialized = False

    def _lazy_init_local_resources(self):
        if not self._is_initialized:
            torch.set_num_threads(1)
            torch.set_grad_enabled(False)
            
            if self.use_gpu:
                device = "cuda"
                bi_encoder = SentenceTransformer(self.embedding_model, device=device)
                bi_encoder.half()  # Convert weights to FP16 for GPU throughput
                cross_encoder = CrossEncoder(
                    "cross-encoder/ms-marco-MiniLM-L-6-v2", device=device
                )
            else:
                device = "cpu"
                bi_encoder = SentenceTransformer(self.embedding_model, device=device)
                cross_encoder = CrossEncoder(
                    "cross-encoder/ms-marco-MiniLM-L-6-v2", device=device
                )

            self.router = SemanticSectionRouter(profile=self.profile, model=bi_encoder)
            self.ranker = HybridRanker(
                profile=self.profile, 
                model=bi_encoder, 
                cross_encoder_model=cross_encoder
            )
            self._is_initialized = True

    def _process_batch(self, batch: dict, threshold: float) -> dict:
        self._lazy_init_local_resources()
        
        cleaned_documents = []
        for raw_text in batch["raw_text"]:
            if not raw_text or not isinstance(raw_text, str):
                cleaned_documents.append("")
                continue
                
            sentences = clean_and_split_chunks(raw_text)
            buckets = self.router.route_sentences(sentences)
            
            target_sentences = []
            for section_key in self.router.profile.target_sections:
                target_sentences.extend(buckets.get(section_key, []))
                
            if not target_sentences:
                for sec_content in buckets.values():
                    target_sentences.extend(sec_content)
            
            filtered_tasks = self.ranker.rank_and_filter(target_sentences, final_threshold=threshold)
            pp_outputs = sanitize_outputs(filtered_tasks)
            cleaned_documents.append(pp_outputs)
            
        return {"cleaned_text": cleaned_documents}

    def process(self, texts: list[str], num_workers: int = None, threshold: float = 0.50) -> list[str]:
        if not texts:
            return []

        os.environ["TOKENIZERS_PARALLELISM"] = "false"

        if num_workers is None:
            num_workers = max(1, os.cpu_count() - 1)

        if self.use_gpu:
            print("Processing sequentially on GPU...")
            simulated_batch = {"raw_text": texts}
            result_dict = self._process_batch(simulated_batch, threshold=threshold)
            return result_dict["cleaned_text"]

        if num_workers <= 1:
            print("Running pipeline sequentially on CPU...")
            simulated_batch = {"raw_text": texts}
            result_dict = self._process_batch(simulated_batch, threshold=threshold)
            return result_dict["cleaned_text"]
        
        if num_workers <= 1:
            print(f"Running pipeline sequentially on main thread...")
            simulated_batch = {"raw_text": texts}
            result_dict = self._process_batch(simulated_batch, threshold=threshold)
            return result_dict["cleaned_text"]
            
        print(f"Creating Dataset for {len(texts)} documents...")
        dataset = Dataset.from_dict({"raw_text": texts})
        
        print(f"Running pipeline using {num_workers} parallel worker(s)...")
        
        processed_dataset = dataset.map(
            self._process_batch,
            batched=True,
            batch_size=self.batch_size,
            num_proc=num_workers,
            fn_kwargs={"threshold": threshold},
            desc="Filtering Documents"
        )
        
        return processed_dataset["cleaned_text"]