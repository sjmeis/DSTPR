# DSTPR: Domain-specific Text Pre-processing and Ranking

[![PyPI version](https://img.shields.io/pypi/v/dstpr.svg)](https://pypi.org/project/dstpr/)

A high-throughput text preprocessing pipeline designed to filter, segment, and rank core sentences from noisy, plaintext documents. 

This package strips away boilerplate, disclaimers, and application instructions *before* moving this data onto to heavier processing pipelines.

---

## Pipeline Architecture

Instead of running heavy models over every sentence in a document, `DSTPR` processes documents through a multi-stage pipeline:

1. **Heuristic Cleansing and Two-Pass Segmentation:** Normalizes raw text, splits inline bullets and run-on paragraphs, applies pre-compiled stop-phrase regexes, and runs two-pass sentence segmentation via `SaT` (`sat-3l-sm`).
2. **Length-Sorted Bi-Encoder and Contrastive Margin Ranking:** Deduplicates and embeds unique sentences with `BAAI/bge-small-en-v1.5`, then computes relative margin scores ($\text{max\_pos} - \text{max\_neg}$) with optional lexical keyword boosts.
3. **Cross-Encoder Verification:** Routes only borderline sentences through `BAAI/bge-reranker-base` paired with profile-defined anchors to reduce false negatives.
4. **Document-Level Adaptive Rescue:** Prevents empty document outputs by rescuing the highest-scoring contrastive sentences in their original document order.
5. **Parallel Execution:** Overlaps CPU normalization of chunk $N+1$ with GPU compute on chunk $N$ via background thread pools.

---

## Installation

To install the package, simply run

```bash
pip install dstpr
```

To initialize models and download required linguistic resource dependencies:

```python
from dstpr.utils.setup import setup_resources
setup_resources()
```


## Usage

### High-Throughput Batch Processing

This is the recommended approach for large-scale data pipelines. 

```python
from dstpr import ParallelPreprocessingPipeline, JOB_POSTING_PROFILE

pipeline = ParallelPreprocessingPipeline(
    profile=JOB_POSTING_PROFILE,
    doc_chunk_size=100,
    use_gpu=True
)

raw_documents = [
    "DOC 1",
    "DOC 2",
    "..."
]

cleaned_documents = pipeline.process(raw_documents, threshold=0.25)
```

### Parameter Tuning

- `use_gpu` (`ParallelPreprocessingPipeline`, default: `False`): Enables GPU acceleration with TF32, FP16/BF16 precision, and auto-calibrated batch sizes.
- `doc_chunk_size` (`ParallelPreprocessingPipeline`, default: `100`): Number of documents staged per GPU execution cycle.
- `threshold` (`pipeline.process()`, default: `0.40`): Controls how aggressively borderline sentences are discarded by the Cross-Encoder. Raising it toward `0.6` keeps only stronger matches; lowering it toward `0.3` casts a wider net.

## Creating Custom Domain Profiles (via the provided wizard)

A `DomainProfile` is required to use `DSTPR` (see the usage example). Out of the box, `dstpr` ships with `JOB_POSTING_PROFILE`, tuned for job postings. You can generate a domain-specific profile for **any domain** using the built-in interactive wizard:

```bash
python -m dstpr.utils.cli
```

All profiles generated via the terminal wizard are automatically validated and written out as JSON to a local cache: `~/.config/dstpr/profiles/`
