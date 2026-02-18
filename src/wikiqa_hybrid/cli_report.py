from __future__ import annotations

import argparse

from wikiqa_hybrid.config import ensure_directories, load_config
from wikiqa_hybrid.reporting import write_report
from wikiqa_hybrid.utils.logging import configure_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate markdown report from results.json")
    parser.add_argument("--config", required=True, help="Path to config YAML")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging()
    config = load_config(args.config)
    ensure_directories(config)
    write_report(config)


if __name__ == "__main__":
    main()
