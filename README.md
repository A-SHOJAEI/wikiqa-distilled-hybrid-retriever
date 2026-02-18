# Distilled Hybrid Retrieval for WikiQA Answer Selection

This repository implements and evaluates a hybrid retriever for answer sentence selection on the WikiQA benchmark: BM25 + dense bi-encoder retrieval, with optional cross-encoder distillation and hard-negative curriculum.

## Problem Statement

Given a natural-language question from WikiQA, retrieve the most relevant answer sentences from a corpus of Wikipedia passages. The research question is whether adding knowledge distillation from a cross-encoder teacher and BM25-mined hard negatives improves retrieval quality over strong sparse-only and dense-only baselines.

## Dataset

- **WikiQA** (Yang et al., 2015) via HuggingFace `datasets.load_dataset("wiki_qa")`
- Corpus: 26,262 unique Wikipedia answer sentences
- Train: 873 questions with at least one positive answer
- Dev: 126 questions (used for evaluation below)
- Test: 243 questions

WikiQA is a sentence-level answer selection dataset where each question is paired with candidate answer sentences from Wikipedia, labeled as relevant (1) or irrelevant (0).

## Methodology

- **Dense retriever**: Transformer bi-encoder (`sentence-transformers/all-MiniLM-L6-v2`) with mean pooling + L2 normalization, fine-tuned on WikiQA training pairs.
- **Training objective** (`src/wikiqa_hybrid/training/pipeline.py`):
  - In-batch contrastive cross-entropy over positive passages
  - Explicit sampled negative per query
  - Optional KL distillation from `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Negatives**:
  - Random negatives sampled from the WikiQA candidate pool
  - Optional BM25-mined hard negatives (`hard_negative_k=8`)
  - Curriculum gate: hard negatives introduced from epoch 2 onward
- **Retrieval** (`src/wikiqa_hybrid/evaluation.py`):
  - BM25 (`rank-bm25`) and FAISS dense index
  - Optional score fusion: min-max normalize each retriever score list, then weighted blend with `fusion_alpha=0.6`
- **Reader**: Lexical heuristic sentence selector with token-overlap scoring, truncated to 12 tokens (not a trained extractive reader).
- **Reproducibility**: Fixed seed (42), deterministic PyTorch, config and git commit hash captured in `artifacts/results.json`.

## Baselines and Ablation

| Name | Description |
| --- | --- |
| `baseline_bm25_only` | Sparse-only BM25 retrieval |
| `baseline_dense_vanilla` | Dense bi-encoder, no distillation, no hard negatives, no fusion |
| `full_hybrid` | Dense + distillation + hard negatives + sparse/dense fusion |
| `ablation_no_distillation` | Same as full hybrid but distillation removed |

## Results (WikiQA Dev Set, 126 Queries)

### Retrieval

| Experiment | Recall@20 | Recall@100 | MRR@10 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| baseline_bm25_only | 0.8413 | 0.8968 | 0.5095 | 0.5706 |
| baseline_dense_vanilla | 0.9683 | 1.0000 | 0.7618 | 0.8045 |
| full_hybrid | 0.9762 | 0.9841 | 0.7208 | 0.7775 |
| ablation_no_distillation | 0.9762 | 0.9921 | 0.7256 | 0.7808 |

### QA (Lexical Reader)

| Experiment | EM | F1 |
| --- | ---: | ---: |
| baseline_bm25_only | 0.0159 | 0.1523 |
| baseline_dense_vanilla | 0.0159 | 0.2473 |
| full_hybrid | 0.0159 | 0.1857 |
| ablation_no_distillation | 0.0159 | 0.1922 |

### Systems

| Experiment | Latency p50 (ms) | Latency p95 (ms) | Index Footprint (MB) |
| --- | ---: | ---: | ---: |
| baseline_bm25_only | 28.77 | 55.79 | 9.22 |
| baseline_dense_vanilla | 41.56 | 66.85 | 47.88 |
| full_hybrid | 42.56 | 72.09 | 47.88 |
| ablation_no_distillation | 38.47 | 65.13 | 47.88 |

### Key Findings

1. **Dense vs. Sparse**: The dense bi-encoder dramatically outperforms BM25 across all retrieval metrics (+0.2523 MRR@10, +0.1270 Recall@20), confirming that semantic matching is valuable for WikiQA's short-passage retrieval task.

2. **Hybrid Fusion**: Adding BM25 fusion to dense retrieval improves Recall@20 slightly (+0.0079) but degrades MRR@10 (-0.0410), suggesting that lexical signal introduces noise for this dataset where questions and answers often share few exact tokens.

3. **Distillation Effect**: Cross-encoder distillation shows marginal negative impact compared to the no-distillation ablation (-0.0048 MRR@10), likely because the MS MARCO-trained teacher's score distribution does not transfer well to WikiQA's domain.

4. **QA Reader**: The lexical heuristic reader achieves low EM/F1 across all conditions, confirming that a trained extractive reader would be needed to properly evaluate retrieval-to-answer coupling.

## Reproducibility Instructions

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Full Pipeline

```bash
PYTHONPATH=src python -m wikiqa_hybrid.cli_data --config configs/full.yaml
PYTHONPATH=src python -m wikiqa_hybrid.cli_train --config configs/full.yaml
PYTHONPATH=src python -m wikiqa_hybrid.cli_eval --config configs/full.yaml
PYTHONPATH=src python -m wikiqa_hybrid.cli_report --config configs/full.yaml
```

Or with `make`:

```bash
make all CONFIG=configs/full.yaml
```

### 3. Outputs

- Metrics JSON: `artifacts/results.json`
- Markdown report: `artifacts/report.md`
- Training summary: `artifacts/training_summary.json`
- Indexes: `artifacts/indexes/`
- Model checkpoints: `artifacts/models/`

## Limitations

- WikiQA is a relatively small benchmark (126 dev queries); results may not generalize to larger-scale open-domain QA.
- QA reader is a lexical heuristic, not an extractive/generative reader; EM/F1 are not informative of retrieval quality.
- No confidence intervals, multi-seed variance, or statistical significance tests are reported.
- The cross-encoder teacher was trained on MS MARCO, creating a domain mismatch with WikiQA.
- Reported latency is end-to-end Python retrieval time, not production serving latency.

## References

- Yang, Y., Yih, W., & Meek, C. (2015). WikiQA: A Challenge Dataset for Open-Domain Question Answering. EMNLP.
- Karpukhin, V. et al. (2020). Dense Passage Retrieval for Open-Domain Question Answering. EMNLP.
- Hofstatter, S. et al. (2021). Improving Efficient Neural Ranking Models with Cross-Architecture Knowledge Distillation. ECIR.
