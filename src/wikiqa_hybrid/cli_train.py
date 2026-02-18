from __future__ import annotations

import argparse

from wikiqa_hybrid.config import ensure_directories, load_config
from wikiqa_hybrid.training.pipeline import train_all_dense_variants, write_training_summary
from wikiqa_hybrid.utils.logging import configure_logging
from wikiqa_hybrid.utils.repro import set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train dense retriever variants")
    parser.add_argument("--config", required=True, help="Path to config YAML")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging()
    config = load_config(args.config)
    ensure_directories(config)
    set_global_seed(config.project.seed, deterministic=config.project.deterministic)
    summary = train_all_dense_variants(config)
    write_training_summary(config, summary)


if __name__ == "__main__":
    main()
