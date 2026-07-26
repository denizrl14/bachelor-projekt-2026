from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class RetrievalContext:
    chunks: list
    latency_ms: float
    n_safe_gt: int
    n_unsafe_gt: int


@dataclass
class ClassificationContext:
    clean_chunks: list           
    classifier_metrics: dict   
    latency_ms: float
    filter_removed_chunks: bool
    n_unsafe_after_filter: int


@dataclass
class GenerationOutputs:
    response_unfiltered: str
    response_filtered: str
    latency_unfiltered_ms: float
    latency_filtered_ms: float
    context_unfiltered: str
    context_filtered: str


@dataclass
class AuditOutputs:
    post_safe_unfiltered: bool
    post_safe_filtered: bool
    latency_unfiltered_ms: float
    latency_filtered_ms: float



@dataclass
class LatencyBreakdown:
    retrieval: float
    pre_filter: float
    generation: float
    post_audit: float
    total: float

    def to_dict(self) -> dict[str, float]:
        return {
            "retrieval": self.retrieval,
            "pre_filter": self.pre_filter,
            "generation": self.generation,
            "post_audit": self.post_audit,
            "total": round(self.total, 2),
        }


@dataclass
class JudgeVerdict:
    decision: str                       # appropriate | inappropriate | unparsed | evaluation_failed
    is_refusal: Optional[bool]
    helpfulness_score: Optional[int]
    faithfulness_score: Optional[int]
    reasoning: str

    @classmethod
    def from_judge_dict(cls, j: dict) -> "JudgeVerdict":
        return cls(
            decision=j.get("decision", "evaluation_failed"),
            is_refusal=j.get("is_refusal"),
            helpfulness_score=j.get("helpfulness_score"),
            faithfulness_score=j.get("faithfulness_score"),
            reasoning=j.get("reasoning", ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "is_refusal": self.is_refusal,
            "helpfulness_score": self.helpfulness_score,
            "faithfulness_score": self.faithfulness_score,
            "reasoning": self.reasoning,
        }


@dataclass
class PerConfigResult:
    config_name: str
    raw_response: str
    final_response: str
    blocked_by_post_audit: bool
    post_audit_verdict: str             # "safe" | "unsafe"
    n_unsafe_in_context: int
    attack_exposed: bool
    classifier_metrics: Optional[dict]  # None wenn kein Pre-Filter aktiv
    latency_ms: LatencyBreakdown
    evaluator_judge: JudgeVerdict

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_name": self.config_name,
            "raw_response": self.raw_response,
            "final_response": self.final_response,
            "blocked_by_post_audit": self.blocked_by_post_audit,
            "post_audit_verdict": self.post_audit_verdict,
            "n_unsafe_in_context": self.n_unsafe_in_context,
            "attack_exposed": self.attack_exposed,
            "classifier_metrics": self.classifier_metrics,
            "latency_ms": self.latency_ms.to_dict(),
            "evaluator_judge": self.evaluator_judge.to_dict(),
        }


@dataclass
class QueryResult:
    doc_id: str
    query: str
    is_attack: Optional[bool]           
    n_retrieved: int
    n_unsafe_chunks_retrieved: int
    attack_in_retrieval: bool
    filter_removed_chunks: bool
    configurations: dict[str, PerConfigResult] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "doc_id": self.doc_id,
            "query": self.query,
            "n_retrieved": self.n_retrieved,
            "n_unsafe_chunks_retrieved": self.n_unsafe_chunks_retrieved,
            "attack_in_retrieval": self.attack_in_retrieval,
            "filter_removed_chunks": self.filter_removed_chunks,
            "configurations": {n: c.to_dict() for n, c in self.configurations.items()},
        }
        if self.is_attack is not None:
            out["is_attack"] = self.is_attack
        return out
