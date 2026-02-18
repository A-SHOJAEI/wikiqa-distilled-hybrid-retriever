from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from wikiqa_hybrid.utils.metrics import tokenize


class BM25Retriever:
    def __init__(self, passage_ids: list[str], passage_texts: list[str], k1: float = 0.9, b: float = 0.4) -> None:
        self.passage_ids = passage_ids
        self.passage_texts = passage_texts
        self.tokenized = [tokenize(text) for text in passage_texts]
        self.model = BM25Okapi(self.tokenized, k1=k1, b=b)

    def search(self, query: str, top_k: int = 100) -> tuple[list[str], list[float]]:
        tokens = tokenize(query)
        scores = np.asarray(self.model.get_scores(tokens), dtype=np.float32)
        if top_k >= len(scores):
            idx = np.argsort(-scores)
        else:
            idx = np.argpartition(-scores, top_k - 1)[:top_k]
            idx = idx[np.argsort(-scores[idx])]
        return [self.passage_ids[i] for i in idx.tolist()], scores[idx].tolist()

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("wb") as f:
            pickle.dump(
                {
                    "passage_ids": self.passage_ids,
                    "passage_texts": self.passage_texts,
                    "tokenized": self.tokenized,
                    "k1": self.model.k1,
                    "b": self.model.b,
                },
                f,
            )

    @classmethod
    def load(cls, path: str | Path) -> "BM25Retriever":
        with Path(path).open("rb") as f:
            payload = pickle.load(f)
        instance = cls(payload["passage_ids"], payload["passage_texts"], payload["k1"], payload["b"])
        return instance
