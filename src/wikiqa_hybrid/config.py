from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ProjectConfig:
    name: str
    title: str
    seed: int
    deterministic: bool
    artifact_dir: str


@dataclass(frozen=True)
class DownloadSpec:
    name: str
    url: str
    sha256: str | None


@dataclass(frozen=True)
class DataConfig:
    mode: str
    root_dir: str
    raw_dir: str
    processed_dir: str
    cache_dir: str
    downloads: list[DownloadSpec]
    checksum_manifest: str
    max_train_queries: int | None
    max_dev_queries: int | None
    max_passages: int | None


@dataclass(frozen=True)
class ModelConfig:
    dense_encoder_name: str
    teacher_model_name: str
    reader_type: str
    query_max_length: int
    passage_max_length: int
    temperature: float
    distillation_weight: float
    learning_rate: float
    weight_decay: float
    batch_size: int
    epochs: int


@dataclass(frozen=True)
class TrainingConfig:
    num_workers: int
    gradient_accumulation_steps: int
    use_amp: bool
    hard_negative_k: int
    random_negative_k: int
    curriculum_start_epoch: int
    save_dir: str


@dataclass(frozen=True)
class ExperimentSpec:
    type: str
    use_distillation: bool
    use_hard_negatives: bool
    use_fusion: bool


@dataclass(frozen=True)
class EvaluationConfig:
    top_k: int
    reader_top_k: int
    bm25_k1: float
    bm25_b: float
    fusion_alpha: float
    latency_warmup: int


@dataclass(frozen=True)
class AppConfig:
    config_path: Path
    project: ProjectConfig
    data: DataConfig
    model: ModelConfig
    training: TrainingConfig
    experiments: dict[str, ExperimentSpec]
    evaluation: EvaluationConfig


def _as_download_specs(items: list[dict[str, Any]]) -> list[DownloadSpec]:
    return [DownloadSpec(name=item["name"], url=item["url"], sha256=item.get("sha256")) for item in items]


def _as_experiments(items: dict[str, dict[str, Any]]) -> dict[str, ExperimentSpec]:
    return {
        name: ExperimentSpec(
            type=spec["type"],
            use_distillation=bool(spec["use_distillation"]),
            use_hard_negatives=bool(spec["use_hard_negatives"]),
            use_fusion=bool(spec["use_fusion"]),
        )
        for name, spec in items.items()
    }


def load_config(path: str | Path) -> AppConfig:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    project = ProjectConfig(**raw["project"])
    data = DataConfig(downloads=_as_download_specs(raw["data"]["downloads"]), **{k: v for k, v in raw["data"].items() if k != "downloads"})
    model = ModelConfig(**raw["model"])
    training = TrainingConfig(**raw["training"])
    experiments = _as_experiments(raw["experiments"])
    evaluation = EvaluationConfig(**raw["evaluation"])

    return AppConfig(
        config_path=config_path,
        project=project,
        data=data,
        model=model,
        training=training,
        experiments=experiments,
        evaluation=evaluation,
    )


def ensure_directories(config: AppConfig) -> None:
    paths = [
        Path(config.project.artifact_dir),
        Path(config.data.root_dir),
        Path(config.data.raw_dir),
        Path(config.data.processed_dir),
        Path(config.data.cache_dir),
        Path(config.training.save_dir),
    ]
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)
