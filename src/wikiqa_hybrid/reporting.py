from __future__ import annotations

from pathlib import Path
from typing import Any

from wikiqa_hybrid.config import AppConfig
from wikiqa_hybrid.utils.io import read_json


def write_report(config: AppConfig) -> Path:
    results_path = Path(config.project.artifact_dir) / "results.json"
    payload = read_json(results_path)

    lines: list[str] = []
    lines.append(f"# {config.project.title}")
    lines.append("")
    lines.append("## Experiment Metadata")
    lines.append("")
    meta = payload["metadata"]
    lines.append(f"- Generated at (UTC): {meta['generated_at_utc']}")
    lines.append(f"- Config: `{meta['config']}`")
    lines.append(f"- Seed: {meta['seed']}")
    lines.append(f"- Deterministic mode: {meta['deterministic']}")
    lines.append(f"- Git commit: {meta.get('git_commit') or 'N/A'}")
    lines.append("")

    lines.append("## Retrieval Metrics")
    lines.append("")
    lines.append("| Experiment | Recall@20 | Recall@100 | MRR@10 | nDCG@10 |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for name, res in payload["experiments"].items():
        r = res["retrieval"]
        lines.append(
            f"| {name} | {r['Recall@20']:.4f} | {r['Recall@100']:.4f} | {r['MRR@10']:.4f} | {r['nDCG@10']:.4f} |"
        )
    lines.append("")

    lines.append("## QA Metrics")
    lines.append("")
    lines.append("| Experiment | EM | F1 |")
    lines.append("| --- | ---: | ---: |")
    for name, res in payload["experiments"].items():
        q = res["qa"]
        lines.append(f"| {name} | {q['EM']:.4f} | {q['F1']:.4f} |")
    lines.append("")

    lines.append("## Systems Metrics")
    lines.append("")
    lines.append("| Experiment | Latency p50 (ms) | Latency p95 (ms) | Index Footprint (MB) |")
    lines.append("| --- | ---: | ---: | ---: |")
    for name, res in payload["experiments"].items():
        s = res["systems"]
        lines.append(
            f"| {name} | {s['latency_ms_p50']:.2f} | {s['latency_ms_p95']:.2f} | {s['index_footprint_mb']:.2f} |"
        )
    lines.append("")

    lines.append("## Baseline and Ablation")
    lines.append("")
    lines.append(f"- Baseline: {meta['baseline_definition']}")
    lines.append(f"- Ablation: {meta['ablation_definition']}")
    lines.append("")

    comparisons: dict[str, Any] = payload.get("comparisons", {})
    if comparisons:
        lines.append("## Deltas")
        lines.append("")
        for name, vals in comparisons.items():
            lines.append(f"### {name}")
            lines.append("")
            for metric, value in vals.items():
                lines.append(f"- {metric}: {value:+.4f}")
            lines.append("")

    report_path = Path(config.project.artifact_dir) / "report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    return report_path
