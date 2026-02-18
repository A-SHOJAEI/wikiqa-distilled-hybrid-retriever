from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np
import torch
from tqdm import tqdm

from wikiqa_hybrid.model.bi_encoder import BiEncoder


class DenseRetriever:
    def __init__(self, encoder: BiEncoder, device: torch.device) -> None:
        self.encoder = encoder
        self.device = device
        self.index: faiss.IndexFlatIP | None = None
        self.passage_ids: list[str] = []

    def build(
        self,
        passages: list[dict[str, str]],
        batch_size: int,
        max_length: int,
    ) -> None:
        self.encoder.eval()
        vectors: list[np.ndarray] = []
        self.passage_ids = [row["id"] for row in passages]

        with torch.no_grad():
            for i in tqdm(range(0, len(passages), batch_size), desc="encode_passages", leave=False):
                batch = passages[i : i + batch_size]
                texts = [f"{row.get('title', '')} {row.get('text', '')}".strip() for row in batch]
                emb = self.encoder.encode_passages(texts, max_length=max_length)
                emb = emb.detach().cpu().numpy().astype(np.float32)
                faiss.normalize_L2(emb)
                vectors.append(emb)

        if not vectors:
            raise ValueError("No passage vectors were created")

        matrix = np.concatenate(vectors, axis=0)
        dim = matrix.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(matrix)

    def search(self, query: str, top_k: int, max_length: int) -> tuple[list[str], list[float]]:
        if self.index is None:
            raise RuntimeError("Dense index is not built")

        self.encoder.eval()
        with torch.no_grad():
            q = self.encoder.encode_queries([query], max_length=max_length)
            q = q.detach().cpu().numpy().astype(np.float32)
            faiss.normalize_L2(q)
            scores, idx = self.index.search(q, top_k)

        indices = idx[0].tolist()
        scores_list = scores[0].tolist()
        return [self.passage_ids[i] for i in indices], scores_list

    def save(self, path: str | Path) -> None:
        if self.index is None:
            raise RuntimeError("Dense index is not built")
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(p))
        meta = p.with_suffix(p.suffix + ".meta")
        with meta.open("w", encoding="utf-8") as f:
            for pid in self.passage_ids:
                f.write(pid + "\n")

    def load(self, path: str | Path) -> None:
        p = Path(path)
        self.index = faiss.read_index(str(p))
        meta = p.with_suffix(p.suffix + ".meta")
        with meta.open("r", encoding="utf-8") as f:
            self.passage_ids = [line.strip() for line in f if line.strip()]
