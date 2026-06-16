import os
from datasets import Dataset
from sentence_transformers import SentenceTransformer
from dstpr.cleaners.heuristics import clean_and_split_chunks
from dstpr.segmenters.section_split import SemanticSectionRouter
from dstpr.rankers.hybrid import HybridTaskRanker
from dstpr.profiles import DomainProfile

class ParallelPreprocessingPipeline:
    def __init__(self, profile: DomainProfile, batch_size: int = 256, threshold: float = 0.45, embedding_model: str = "all-MiniLM-L6-v2"):
        self.profile = profile
        self.batch_size = batch_size
        self.threshold = threshold
        
        self.model = SentenceTransformer(embedding_model)
        
        self.router = SemanticSectionRouter(profile=self.profile, model=self.model)
        self.ranker = HybridTaskRanker(profile=self.profile, model=self.model)

    def _process_batch(self, batch: dict) -> dict:
        cleaned_documents = []
        
        for raw_text in batch["raw_text"]:
            if not raw_text or not isinstance(raw_text, str):
                cleaned_documents.append("")
                continue
                
            sentences = clean_and_split_chunks(raw_text)
            
            buckets = self.router.route_sentences(sentences)
            
            target_sentences = buckets['CORE'] + buckets['REQUIREMENTS']
            
            filtered_tasks = self.ranker.rank_and_filter(
                target_sentences, 
                threshold=self.threshold
            )
            
            cleaned_documents.append(" ".join(filtered_tasks))
            
        return {"cleaned_text": cleaned_documents}

    def process(self, texts: list[str], num_workers: int = None) -> list[str]:
        if num_workers is None:
            num_workers = max(1, os.cpu_count() - 1)
            
        print(f"Creating Dataset for {len(texts)} documents...")
        dataset = Dataset.from_dict({"raw_text": texts})
        
        print(f"Running pipeline using {num_workers} parallel workers...")
        processed_dataset = dataset.map(
            self._process_batch,
            batched=True,
            batch_size=self.batch_size,
            num_proc=num_workers,
            desc="Filtering Documents"
        )
        
        return processed_dataset["cleaned_text"]