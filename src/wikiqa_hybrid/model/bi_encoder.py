from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


class BiEncoder(torch.nn.Module):
    def __init__(self, model_name: str, device: torch.device) -> None:
        super().__init__()
        self.model_name = model_name
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name)
        self.encoder.to(device)

    def mean_pool(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask = mask.unsqueeze(-1).expand(hidden.size()).float()
        masked = hidden * mask
        summed = masked.sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1e-6)
        return summed / denom

    def _encode(self, texts: list[str], max_length: int) -> torch.Tensor:
        batch = self.tokenizer(
            texts,
            max_length=max_length,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        batch = {k: v.to(self.device) for k, v in batch.items()}
        out = self.encoder(**batch)
        pooled = self.mean_pool(out.last_hidden_state, batch["attention_mask"])
        return F.normalize(pooled, p=2, dim=1)

    def encode_queries(self, texts: list[str], max_length: int) -> torch.Tensor:
        return self._encode(texts, max_length=max_length)

    def encode_passages(self, texts: list[str], max_length: int) -> torch.Tensor:
        return self._encode(texts, max_length=max_length)

    def forward(
        self,
        queries: list[str],
        positives: list[str],
        negatives: list[str],
        query_max_length: int,
        passage_max_length: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q = self.encode_queries(queries, max_length=query_max_length)
        p = self.encode_passages(positives, max_length=passage_max_length)
        n = self.encode_passages(negatives, max_length=passage_max_length)
        return q, p, n

    def save(self, output_dir: str | Path) -> None:
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        self.encoder.save_pretrained(path)
        self.tokenizer.save_pretrained(path)

    @classmethod
    def load(cls, model_dir: str | Path, device: torch.device) -> "BiEncoder":
        model_dir = Path(model_dir)
        instance = cls.__new__(cls)
        torch.nn.Module.__init__(instance)
        instance.model_name = str(model_dir)
        instance.device = device
        instance.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        instance.encoder = AutoModel.from_pretrained(model_dir)
        instance.encoder.to(device)
        return instance
