# DSTPR: Domain-specific Text Pre-processing and Ranking

[![PyPI version](https://img.shields.io/pypi/v/dstpr.svg)](https://pypi.org/project/dstpr/)

A high-throughput text preprocessing pipeline designed to filter, segment, and rank core sentences from noisy, plaintext documents. 

This package strips away boilerplate, disclaimers, and application instructions *before* moving this data onto to heavier processing pipelines.

---

## Pipeline Architecture

Instead of running heavy transformer models over every sentence in a document, `DSTPR` pipes documents through progressively stricter layers:

1. **Heuristic Cleansing & Tokenization:** Breaks unformatted text, inline bullets, and run-on paragraphs into clean lines. Also applies pre-compiled regex stop phrase searches.
2. **Contrastive Margin Ranking:** Computes relative margin scores combined with syntactic keyword augmentation.
3. **Cross-Encoder Ranking:** Routes only borderline sentences through a cross-encoder supported by profile-defined anchors, avoiding false negatives.
4. **Document-Level Adaptive Rescue:** Prevents empty document outputs by adaptively rescuing the highest-scoring contrastive sentences in their original document.
5. **Parallel Execution:** Overlaps CPU tokenization with GPU compute via background execution pools.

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

To adjust the trade-off between strict filtering and execution speed, consider tweaking these variables in `ParallelPreprocessingPipeline`:
 - `threshold` (Default: `0.4`): Controls how aggressively sentences are discarded. Raising this value toward `0.6`, for example, ensures only stronger matching sentences are passed through. Lowering it toward `0.3`, on the other hand, acts as a wider net.

## Creating Custom Domain Profiles (via the provided wizard)

A `DomainProfile` is required to use `DSTPR` (see the usage example). Out of the box, `dstpr` ships with pre-configured configurations for job postings (`JOB_POSTINGS_PROFILE`). However, you can easily generate an domain-specific pipeline for **any specific domain** using our built-in interactive configuration wizard.

To spin up the profile creation walkthrough, simply open your terminal and run:

```bash
python -m dstpr.utils.cli
```

All profiles generated via the terminal wizard are automatically validated and written out as JSON to a local cache: `~/.config/dstpr/profiles/`
