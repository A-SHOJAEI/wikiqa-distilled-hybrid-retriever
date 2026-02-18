"""Data pipeline: download WikiQA from HuggingFace and convert to corpus/train/dev JSONL."""

from __future__ import annotations

import logging
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from datasets import load_dataset

from wikiqa_hybrid.config import AppConfig
from wikiqa_hybrid.utils.io import write_json, write_jsonl

LOGGER = logging.getLogger(__name__)


def run_data_pipeline(config: AppConfig) -> None:
    """Load WikiQA, build corpus, train, and dev JSONL files."""
    processed_dir = Path(config.data.processed_dir)
    manifest_path = processed_dir / "manifest.json"

    if manifest_path.exists():
        LOGGER.info("Processed data already exists at %s; skipping.", processed_dir)
        return

    processed_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Loading WikiQA dataset from HuggingFace...")
    ds = load_dataset("wiki_qa")

    train_split = ds["train"]
    dev_split = ds["validation"]
    test_split = ds["test"]

    # Build a global corpus of unique passages.
    # Each passage is identified by a stable ID derived from its content.
    corpus: dict[str, dict[str, str]] = {}
    passage_counter = 0

    def _add_passage(title: str, text: str) -> str:
        nonlocal passage_counter
        key = f"{title}|||{text}"
        for pid, row in corpus.items():
            if f"{row['title']}|||{row['text']}" == key:
                return pid
        passage_counter += 1
        pid = f"p{passage_counter}"
        corpus[pid] = {"id": pid, "title": title, "text": text}
        return pid

    def _build_queries(split: Any) -> list[dict[str, Any]]:
        """Group rows by question_id, collect positives/negatives."""
        groups: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"question": "", "title": "", "positives": [], "negatives": []}
        )

        for row in split:
            qid = row["question_id"]
            groups[qid]["question"] = row["question"]
            groups[qid]["title"] = row["document_title"]

            pid = _add_passage(row["document_title"], row["answer"])
            if row["label"] == 1:
                groups[qid]["positives"].append(pid)
            else:
                groups[qid]["negatives"].append(pid)

        queries: list[dict[str, Any]] = []
        for qid, group in groups.items():
            if not group["positives"]:
                # Skip questions with no positive answer
                continue
            # For answer text used in QA evaluation, pick the first positive passage text
            first_pos_id = group["positives"][0]
            answer_text = corpus[first_pos_id]["text"]
            queries.append({
                "id": qid,
                "question": group["question"],
                "positives": group["positives"],
                "random_negatives": group["negatives"],
                "hard_negatives": [],
                "answers": [answer_text],
            })
        return queries

    LOGGER.info("Building train queries...")
    train_queries = _build_queries(train_split)

    LOGGER.info("Building dev queries...")
    dev_queries = _build_queries(dev_split)

    LOGGER.info("Building test queries...")
    test_queries = _build_queries(test_split)

    # Apply limits from config
    if config.data.max_train_queries is not None:
        random.seed(config.project.seed)
        random.shuffle(train_queries)
        train_queries = train_queries[: config.data.max_train_queries]

    if config.data.max_dev_queries is not None:
        random.seed(config.project.seed)
        random.shuffle(dev_queries)
        dev_queries = dev_queries[: config.data.max_dev_queries]

    # Write corpus
    corpus_rows = list(corpus.values())
    if config.data.max_passages is not None:
        # Keep only passages referenced by train/dev queries, up to limit
        referenced = set()
        for q in train_queries + dev_queries + test_queries:
            referenced.update(q["positives"])
            referenced.update(q.get("random_negatives", []))
        corpus_rows = [r for r in corpus_rows if r["id"] in referenced]
        if len(corpus_rows) > config.data.max_passages:
            corpus_rows = corpus_rows[: config.data.max_passages]

    LOGGER.info(
        "Dataset stats: corpus=%d, train=%d, dev=%d, test=%d",
        len(corpus_rows),
        len(train_queries),
        len(dev_queries),
        len(test_queries),
    )

    write_jsonl(processed_dir / "corpus.jsonl", corpus_rows)
    write_jsonl(processed_dir / "train.jsonl", train_queries)
    write_jsonl(processed_dir / "dev.jsonl", dev_queries)
    write_jsonl(processed_dir / "test.jsonl", test_queries)

    manifest = {
        "dataset": "wiki_qa",
        "source": "HuggingFace datasets",
        "corpus_size": len(corpus_rows),
        "train_queries": len(train_queries),
        "dev_queries": len(dev_queries),
        "test_queries": len(test_queries),
        "seed": config.project.seed,
    }
    write_json(manifest_path, manifest)
    LOGGER.info("Data pipeline complete. Manifest: %s", manifest_path)
