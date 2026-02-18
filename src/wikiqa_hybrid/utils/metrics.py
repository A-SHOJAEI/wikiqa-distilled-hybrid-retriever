from __future__ import annotations

import math
import re
from collections import Counter
from typing import Sequence


_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def normalize_text(text: str) -> str:
    return " ".join(_TOKEN_PATTERN.findall(text.lower()))


def tokenize(text: str) -> list[str]:
    return normalize_text(text).split()


def recall_at_k(ranked_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    top = set(ranked_ids[:k])
    return 1.0 if top.intersection(relevant_ids) else 0.0


def mrr_at_k(ranked_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    for i, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id in relevant_ids:
            return 1.0 / float(i)
    return 0.0


def ndcg_at_k(ranked_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    dcg = 0.0
    for i, doc_id in enumerate(ranked_ids[:k], start=1):
        rel = 1.0 if doc_id in relevant_ids else 0.0
        if rel > 0.0:
            dcg += rel / math.log2(i + 1.0)

    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(i + 1.0) for i in range(1, ideal_hits + 1))
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def exact_match(prediction: str, gold_answers: Sequence[str]) -> float:
    norm_pred = normalize_text(prediction)
    if not norm_pred:
        return 0.0
    for answer in gold_answers:
        if norm_pred == normalize_text(answer):
            return 1.0
    return 0.0


def token_f1(prediction: str, gold_answers: Sequence[str]) -> float:
    pred_tokens = tokenize(prediction)
    if not pred_tokens:
        return 0.0

    best = 0.0
    pred_counter = Counter(pred_tokens)
    for answer in gold_answers:
        gold_tokens = tokenize(answer)
        if not gold_tokens:
            continue
        gold_counter = Counter(gold_tokens)
        overlap = sum((pred_counter & gold_counter).values())
        if overlap == 0:
            continue
        precision = overlap / len(pred_tokens)
        recall = overlap / len(gold_tokens)
        f1 = 2 * precision * recall / (precision + recall)
        best = max(best, f1)
    return best
