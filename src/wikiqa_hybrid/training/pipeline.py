from __future__ import annotations

import json
import logging
import random
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from sentence_transformers import CrossEncoder
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from wikiqa_hybrid.config import AppConfig, ExperimentSpec
from wikiqa_hybrid.model.bi_encoder import BiEncoder
from wikiqa_hybrid.retrieval.bm25 import BM25Retriever
from wikiqa_hybrid.utils.io import read_jsonl, write_json

LOGGER = logging.getLogger(__name__)


@dataclass
class QASample:
    qid: str
    question: str
    positives: list[str]
    random_negatives: list[str]
    hard_negatives: list[str]


class TrainDataset(Dataset[QASample]):
    def __init__(self, samples: list[QASample]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> QASample:
        return self.samples[index]


def _build_text(row: dict[str, str]) -> str:
    return f"{row.get('title', '')} {row.get('text', '')}".strip()


def _choose_negative(
    sample: QASample,
    use_hard_negatives: bool,
    epoch: int,
    curriculum_start_epoch: int,
    corpus_ids: list[str],
) -> str:
    use_hard = use_hard_negatives and epoch >= curriculum_start_epoch
    candidate_pool = sample.hard_negatives if use_hard and sample.hard_negatives else sample.random_negatives

    if candidate_pool:
        return random.choice(candidate_pool)

    positives = set(sample.positives)
    fallback = [pid for pid in corpus_ids if pid not in positives]
    if not fallback:
        raise ValueError("Could not find fallback negatives")
    return random.choice(fallback)


def _mine_hard_negatives(samples: list[QASample], bm25: BM25Retriever, k: int) -> None:
    for sample in tqdm(samples, desc="mine_hard_negatives", leave=False):
        if sample.hard_negatives:
            continue
        ranked_ids, _ = bm25.search(sample.question, top_k=max(k + len(sample.positives), 10))
        positives = set(sample.positives)
        mined = [pid for pid in ranked_ids if pid not in positives][:k]
        sample.hard_negatives = mined


def _build_samples(rows: list[dict[str, Any]]) -> list[QASample]:
    samples: list[QASample] = []
    for row in rows:
        positives = [str(pid) for pid in row.get("positives", [])]
        if not positives:
            continue
        samples.append(
            QASample(
                qid=str(row["id"]),
                question=str(row["question"]),
                positives=positives,
                random_negatives=[str(pid) for pid in row.get("random_negatives", [])],
                hard_negatives=[str(pid) for pid in row.get("hard_negatives", [])],
            )
        )
    return samples


def _teacher_scores(
    teacher: CrossEncoder,
    questions: list[str],
    positives: list[str],
    negatives: list[str],
) -> torch.Tensor:
    pairs_pos = list(zip(questions, positives))
    pairs_neg = list(zip(questions, negatives))
    pos_scores = teacher.predict(pairs_pos, convert_to_numpy=True)
    neg_scores = teacher.predict(pairs_neg, convert_to_numpy=True)
    matrix = torch.tensor(list(zip(pos_scores.tolist(), neg_scores.tolist())), dtype=torch.float32)
    return matrix


def train_all_dense_variants(config: AppConfig) -> dict[str, dict[str, float]]:
    corpus_rows = read_jsonl(Path(config.data.processed_dir) / "corpus.jsonl")
    train_rows = read_jsonl(Path(config.data.processed_dir) / "train.jsonl")

    corpus_by_id = {row["id"]: _build_text(row) for row in corpus_rows}
    corpus_ids = list(corpus_by_id.keys())

    samples = _build_samples(train_rows)
    passage_ids = list(corpus_by_id.keys())
    passage_texts = [corpus_by_id[pid] for pid in passage_ids]
    bm25 = BM25Retriever(passage_ids, passage_texts)

    results: dict[str, dict[str, float]] = {}
    for name, spec in config.experiments.items():
        if spec.type != "dense":
            continue
        LOGGER.info("Training variant: %s", name)
        metrics = train_single_variant(
            config=config,
            experiment_name=name,
            experiment=spec,
            samples=[_clone_sample(sample) for sample in samples],
            corpus_by_id=corpus_by_id,
            corpus_ids=corpus_ids,
            bm25=bm25,
        )
        results[name] = metrics

    return results


def _clone_sample(sample: QASample) -> QASample:
    return QASample(
        qid=sample.qid,
        question=sample.question,
        positives=list(sample.positives),
        random_negatives=list(sample.random_negatives),
        hard_negatives=list(sample.hard_negatives),
    )


def train_single_variant(
    config: AppConfig,
    experiment_name: str,
    experiment: ExperimentSpec,
    samples: list[QASample],
    corpus_by_id: dict[str, str],
    corpus_ids: list[str],
    bm25: BM25Retriever,
) -> dict[str, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BiEncoder(config.model.dense_encoder_name, device=device)

    if experiment.use_hard_negatives:
        _mine_hard_negatives(samples, bm25, config.training.hard_negative_k)

    train_dataset = TrainDataset(samples)
    generator = torch.Generator()
    generator.manual_seed(config.project.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.model.batch_size,
        shuffle=True,
        num_workers=config.training.num_workers,
        generator=generator,
        collate_fn=lambda batch: batch,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.model.learning_rate,
        weight_decay=config.model.weight_decay,
    )
    use_amp = config.training.use_amp and device.type == "cuda"
    scaler = GradScaler(device=device.type, enabled=use_amp)

    teacher = None
    if experiment.use_distillation:
        teacher = CrossEncoder(config.model.teacher_model_name, device=str(device))

    step_count = 0
    running_loss = 0.0
    running_contrastive = 0.0
    running_distill = 0.0

    for epoch in range(1, config.model.epochs + 1):
        model.train()
        progress = tqdm(train_loader, desc=f"{experiment_name}:epoch{epoch}", leave=False)
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(progress, start=1):
            queries: list[str] = []
            positive_texts: list[str] = []
            negative_texts: list[str] = []

            for sample in batch:
                pos_id = random.choice(sample.positives)
                neg_id = _choose_negative(
                    sample=sample,
                    use_hard_negatives=experiment.use_hard_negatives,
                    epoch=epoch,
                    curriculum_start_epoch=config.training.curriculum_start_epoch,
                    corpus_ids=corpus_ids,
                )
                queries.append(sample.question)
                positive_texts.append(corpus_by_id[pos_id])
                negative_texts.append(corpus_by_id[neg_id])

            amp_context = autocast(device_type=device.type, enabled=True) if use_amp else nullcontext()
            with amp_context:
                q_emb, p_emb, n_emb = model(
                    queries=queries,
                    positives=positive_texts,
                    negatives=negative_texts,
                    query_max_length=config.model.query_max_length,
                    passage_max_length=config.model.passage_max_length,
                )

                in_batch_logits = torch.matmul(q_emb, p_emb.t()) / config.model.temperature
                neg_scores = torch.sum(q_emb * n_emb, dim=1, keepdim=True) / config.model.temperature
                logits = torch.cat([in_batch_logits, neg_scores], dim=1)
                labels = torch.arange(q_emb.size(0), device=q_emb.device)

                contrastive_loss = F.cross_entropy(logits, labels)
                loss = contrastive_loss

                distill_loss = torch.tensor(0.0, device=q_emb.device)
                if teacher is not None:
                    with torch.no_grad():
                        teacher_logits = _teacher_scores(teacher, queries, positive_texts, negative_texts).to(q_emb.device)
                    student_pair = torch.stack(
                        [torch.sum(q_emb * p_emb, dim=1), torch.sum(q_emb * n_emb, dim=1)],
                        dim=1,
                    )
                    distill_loss = F.kl_div(
                        F.log_softmax(student_pair, dim=1),
                        F.softmax(teacher_logits, dim=1),
                        reduction="batchmean",
                    )
                    loss = loss + config.model.distillation_weight * distill_loss

                loss = loss / config.training.gradient_accumulation_steps

            scaler.scale(loss).backward()

            if step % config.training.gradient_accumulation_steps == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            step_count += 1
            running_loss += float(loss.item()) * config.training.gradient_accumulation_steps
            running_contrastive += float(contrastive_loss.item())
            running_distill += float(distill_loss.item())
            progress.set_postfix(loss=f"{running_loss / step_count:.4f}")

        if len(train_loader) % config.training.gradient_accumulation_steps != 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

    out_dir = Path(config.training.save_dir) / experiment_name
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save(out_dir)

    metrics = {
        "train_steps": float(step_count),
        "avg_train_loss": running_loss / max(step_count, 1),
        "avg_contrastive_loss": running_contrastive / max(step_count, 1),
        "avg_distill_loss": running_distill / max(step_count, 1),
    }

    with (out_dir / "train_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=True)

    return metrics


def write_training_summary(config: AppConfig, summary: dict[str, dict[str, float]]) -> None:
    write_json(Path(config.project.artifact_dir) / "training_summary.json", summary)
