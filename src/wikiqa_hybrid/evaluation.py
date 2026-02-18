from __future__ import annotations

import logging
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from wikiqa_hybrid.config import AppConfig, ExperimentSpec
from wikiqa_hybrid.model.bi_encoder import BiEncoder
from wikiqa_hybrid.retrieval.bm25 import BM25Retriever
from wikiqa_hybrid.retrieval.dense import DenseRetriever
from wikiqa_hybrid.utils.io import maybe_git_commit, read_jsonl, utc_now_iso, write_json
from wikiqa_hybrid.utils.metrics import exact_match, mrr_at_k, ndcg_at_k, recall_at_k, token_f1, tokenize

LOGGER = logging.getLogger(__name__)


def run_evaluation(config: AppConfig) -> dict[str, Any]:
    corpus_rows = read_jsonl(Path(config.data.processed_dir) / "corpus.jsonl")
    dev_rows = read_jsonl(Path(config.data.processed_dir) / "dev.jsonl")

    passages_by_id = {row["id"]: row for row in corpus_rows}
    passage_ids = [row["id"] for row in corpus_rows]
    passage_texts = [f"{row.get('title', '')} {row.get('text', '')}".strip() for row in corpus_rows]

    index_dir = Path(config.project.artifact_dir) / "indexes"
    index_dir.mkdir(parents=True, exist_ok=True)

    bm25 = BM25Retriever(
        passage_ids=passage_ids,
        passage_texts=passage_texts,
        k1=config.evaluation.bm25_k1,
        b=config.evaluation.bm25_b,
    )
    bm25_index_path = index_dir / "bm25.pkl"
    bm25.save(bm25_index_path)

    results: dict[str, Any] = {}

    dense_cache: dict[str, DenseRetriever] = {}
    for name, spec in config.experiments.items():
        if spec.type == "dense":
            dense_cache[name] = _build_dense_retriever(config, name, corpus_rows)

    for name, spec in config.experiments.items():
        LOGGER.info("Evaluating %s", name)
        variant_result = _evaluate_variant(
            config=config,
            experiment_name=name,
            spec=spec,
            dev_rows=dev_rows,
            passages_by_id=passages_by_id,
            bm25=bm25,
            dense=dense_cache.get(name),
            index_dir=index_dir,
        )
        results[name] = variant_result

    payload = {
        "metadata": {
            "generated_at_utc": utc_now_iso(),
            "config": str(config.config_path),
            "seed": config.project.seed,
            "deterministic": config.project.deterministic,
            "git_commit": maybe_git_commit(),
            "title": config.project.title,
            "baseline_definition": "BM25-only and vanilla dense bi-encoder without distillation/hard-negative curriculum.",
            "ablation_definition": "No distillation (contrastive-only training).",
        },
        "experiments": results,
        "comparisons": _build_comparisons(results),
    }

    write_json(Path(config.project.artifact_dir) / "results.json", payload)
    return payload


def _build_dense_retriever(config: AppConfig, experiment_name: str, corpus_rows: list[dict[str, str]]) -> DenseRetriever:
    model_dir = Path(config.training.save_dir) / experiment_name
    if not model_dir.exists():
        raise FileNotFoundError(
            f"Missing model checkpoint for {experiment_name}: {model_dir}. Run `make train` first."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BiEncoder.load(model_dir, device=device)
    retriever = DenseRetriever(model, device=device)
    retriever.build(
        passages=corpus_rows,
        batch_size=config.model.batch_size,
        max_length=config.model.passage_max_length,
    )
    return retriever


def _evaluate_variant(
    config: AppConfig,
    experiment_name: str,
    spec: ExperimentSpec,
    dev_rows: list[dict[str, Any]],
    passages_by_id: dict[str, dict[str, str]],
    bm25: BM25Retriever,
    dense: DenseRetriever | None,
    index_dir: Path,
) -> dict[str, Any]:
    top_k = config.evaluation.top_k

    if dense is not None:
        dense_path = index_dir / f"dense_{experiment_name}.faiss"
        dense.save(dense_path)
        dense_index_size = dense_path.stat().st_size + dense_path.with_suffix(dense_path.suffix + ".meta").stat().st_size
    else:
        dense_index_size = 0

    bm25_size = (index_dir / "bm25.pkl").stat().st_size

    latency_samples_ms: list[float] = []
    recall20: list[float] = []
    recall100: list[float] = []
    mrr10: list[float] = []
    ndcg10: list[float] = []
    em_scores: list[float] = []
    f1_scores: list[float] = []

    warmup_n = min(config.evaluation.latency_warmup, len(dev_rows))
    for row in dev_rows[:warmup_n]:
        _rank_query(config, spec, row["question"], bm25, dense, top_k)

    for row in tqdm(dev_rows, desc=f"eval:{experiment_name}", leave=False):
        t0 = time.perf_counter()
        ranked_ids = _rank_query(config, spec, row["question"], bm25, dense, top_k)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latency_samples_ms.append(elapsed_ms)

        relevant = set(row.get("positives", []))
        recall20.append(recall_at_k(ranked_ids, relevant, 20))
        recall100.append(recall_at_k(ranked_ids, relevant, 100))
        mrr10.append(mrr_at_k(ranked_ids, relevant, 10))
        ndcg10.append(ndcg_at_k(ranked_ids, relevant, 10))

        top_passages = [passages_by_id[pid] for pid in ranked_ids[: config.evaluation.reader_top_k] if pid in passages_by_id]
        prediction = _lexical_reader(row["question"], top_passages)
        answers = row.get("answers", [])
        em_scores.append(exact_match(prediction, answers))
        f1_scores.append(token_f1(prediction, answers))

    retrieval = {
        "Recall@20": float(np.mean(recall20) if recall20 else 0.0),
        "Recall@100": float(np.mean(recall100) if recall100 else 0.0),
        "MRR@10": float(np.mean(mrr10) if mrr10 else 0.0),
        "nDCG@10": float(np.mean(ndcg10) if ndcg10 else 0.0),
    }
    qa = {
        "EM": float(np.mean(em_scores) if em_scores else 0.0),
        "F1": float(np.mean(f1_scores) if f1_scores else 0.0),
    }
    systems = {
        "latency_ms_p50": float(statistics.median(latency_samples_ms) if latency_samples_ms else 0.0),
        "latency_ms_p95": float(np.percentile(latency_samples_ms, 95) if latency_samples_ms else 0.0),
        "index_footprint_mb": float((bm25_size + dense_index_size) / (1024.0 * 1024.0)),
    }

    return {
        "type": spec.type,
        "settings": {
            "use_distillation": spec.use_distillation,
            "use_hard_negatives": spec.use_hard_negatives,
            "use_fusion": spec.use_fusion,
        },
        "retrieval": retrieval,
        "qa": qa,
        "systems": systems,
    }


def _rank_query(
    config: AppConfig,
    spec: ExperimentSpec,
    question: str,
    bm25: BM25Retriever,
    dense: DenseRetriever | None,
    top_k: int,
) -> list[str]:
    bm25_ids, bm25_scores = bm25.search(question, top_k=top_k)
    if spec.type == "bm25_only" or dense is None:
        return bm25_ids

    dense_ids, dense_scores = dense.search(question, top_k=top_k, max_length=config.model.query_max_length)
    if not spec.use_fusion:
        return dense_ids

    alpha = config.evaluation.fusion_alpha
    return _fuse_rankings(alpha, bm25_ids, bm25_scores, dense_ids, dense_scores, top_k)


def _normalize_scores(scores: list[float]) -> list[float]:
    if not scores:
        return []
    arr = np.asarray(scores, dtype=np.float32)
    smin = float(arr.min())
    smax = float(arr.max())
    if smax - smin < 1e-8:
        return [1.0 for _ in scores]
    return ((arr - smin) / (smax - smin)).tolist()


def _fuse_rankings(
    alpha: float,
    bm25_ids: list[str],
    bm25_scores: list[float],
    dense_ids: list[str],
    dense_scores: list[float],
    top_k: int,
) -> list[str]:
    dense_norm = dict(zip(dense_ids, _normalize_scores(dense_scores)))
    bm25_norm = dict(zip(bm25_ids, _normalize_scores(bm25_scores)))

    merged = set(bm25_ids) | set(dense_ids)
    scored = []
    for pid in merged:
        score = alpha * dense_norm.get(pid, 0.0) + (1.0 - alpha) * bm25_norm.get(pid, 0.0)
        scored.append((score, pid))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [pid for _, pid in scored[:top_k]]


def _lexical_reader(question: str, passages: list[dict[str, str]]) -> str:
    q_tokens = set(tokenize(question))
    best_text = ""
    best_score = -1.0

    for passage in passages:
        text = passage.get("text", "")
        for segment in _split_segments(text):
            seg_tokens = tokenize(segment)
            if not seg_tokens:
                continue
            overlap = len(q_tokens.intersection(seg_tokens))
            novelty = len(set(seg_tokens))
            score = overlap / max(novelty, 1)
            if score > best_score:
                best_score = score
                best_text = segment.strip()

    if not best_text and passages:
        best_text = passages[0].get("text", "").strip()

    words = best_text.split()
    return " ".join(words[:12]).strip()


def _split_segments(text: str) -> list[str]:
    text = text.replace("?", ".").replace("!", ".")
    parts = [part.strip() for part in text.split(".")]
    return [part for part in parts if part]


def _build_comparisons(results: dict[str, Any]) -> dict[str, Any]:
    comparisons: dict[str, Any] = {}

    full = results.get("full_hybrid")
    vanilla = results.get("baseline_dense_vanilla")
    ablation = results.get("ablation_no_distillation")

    if full and vanilla:
        comparisons["full_minus_dense_vanilla"] = _delta(full, vanilla)
    if full and ablation:
        comparisons["ablation_no_distillation_minus_full"] = _delta(ablation, full)

    return comparisons


def _delta(lhs: dict[str, Any], rhs: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for section in ["retrieval", "qa", "systems"]:
        for key, value in lhs[section].items():
            out[f"{section}.{key}"] = float(value - rhs[section][key])
    return out
