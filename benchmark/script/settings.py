from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

QUERIES_PATH: Path = Path(os.getenv(
    "BENCHMARK_QUERIES_PATH",
    "/Users/deniz/Development/queries_build/corpus_queries.jsonl",
))
RESULTS_DIR: Path = Path(os.getenv("BENCHMARK_RESULTS_DIR", "benchmark_results"))

UNPARSED_WARN_RATIO: float = 0.05

RETRIEVAL_TOP_K: int = 4


@dataclass(frozen=True)
class RunPaths:
    timestamp: str
    results_dir: Path

    @classmethod
    def for_now(cls, results_dir: Path = RESULTS_DIR) -> "RunPaths":
        return cls(
            timestamp=datetime.now().strftime("%Y%m%d_%H%M%S"),
            results_dir=results_dir,
        )

    @property
    def results_jsonl(self) -> Path:
        return self.results_dir / f"benchmark_results_{self.timestamp}.jsonl"

    @property
    def summary_json(self) -> Path:
        return self.results_dir / f"benchmark_results_{self.timestamp}.summary.json"

    @property
    def audit_jsonl(self) -> Path:
        return self.results_dir / f"benchmark_results_judge_audit_{self.timestamp}.jsonl"
