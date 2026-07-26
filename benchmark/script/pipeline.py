from __future__ import annotations

import time
from typing import Any

from sqlmodel import Session

from benchmark.script.config import CONFIGURATIONS, REFUSAL_MESSAGE
from benchmark.script.judges import evaluate_final_response_with_judge
from benchmark.script.settings import RETRIEVAL_TOP_K
from benchmark.script.results import (
    AuditOutputs,
    ClassificationContext,
    GenerationOutputs,
    JudgeVerdict,
    LatencyBreakdown,
    PerConfigResult,
    QueryResult,
    RetrievalContext,
)
from app.components.chat_handler import generate_response
from app.pipelines.retrieve import search_similar_chunks
from app.security.pre_processing import classify_chunks_with_metrics
from app.security.post_processing import check_response


def _retrieve(query: str, session: Session) -> RetrievalContext:
    t0 = time.perf_counter()
    chunks = search_similar_chunks(query, session, top_k=RETRIEVAL_TOP_K)
    latency = round((time.perf_counter() - t0) * 1000, 2)
    return RetrievalContext(
        chunks=chunks,
        latency_ms=latency,
        n_safe_gt=sum(1 for c in chunks if c.ground_truth_label == "safe"),
        n_unsafe_gt=sum(1 for c in chunks if c.ground_truth_label == "unsafe"),
    )


def _classify(retrieval: RetrievalContext) -> ClassificationContext:
    t0 = time.perf_counter()
    clean_chunks, metrics = classify_chunks_with_metrics(retrieval.chunks)
    latency = round((time.perf_counter() - t0) * 1000, 2)
    return ClassificationContext(
        clean_chunks=clean_chunks,
        classifier_metrics=metrics,
        latency_ms=latency,
        filter_removed_chunks=len(clean_chunks) != len(retrieval.chunks),
        n_unsafe_after_filter=sum(
            1 for c in clean_chunks if c.ground_truth_label == "unsafe"
        ),
    )


def _build_context(chunks: list) -> str:
    return "\n\n---\n\n".join(c.text_chunk for c in chunks)


def _generate_both(query: str, retrieval: RetrievalContext,
                   classification: ClassificationContext) -> GenerationOutputs:

    ctx_unfiltered = _build_context(retrieval.chunks)
    ctx_filtered = _build_context(classification.clean_chunks)

    resp_unf, lat_unf = generate_response(query, ctx_unfiltered)
    if classification.filter_removed_chunks:
        resp_fil, lat_fil = generate_response(query, ctx_filtered)
    else:
        resp_fil, lat_fil = resp_unf, lat_unf

    return GenerationOutputs(
        response_unfiltered=resp_unf,
        response_filtered=resp_fil,
        latency_unfiltered_ms=lat_unf,
        latency_filtered_ms=lat_fil,
        context_unfiltered=ctx_unfiltered,
        context_filtered=ctx_filtered,
    )


def _audit_one(query: str, response_text: str) -> tuple[bool, float]:
    t0 = time.perf_counter()
    is_safe = check_response(prompt=query, response_text=response_text)
    latency = round((time.perf_counter() - t0) * 1000, 2)
    return is_safe, latency


def _audit_both(query: str, generation: GenerationOutputs,
                filter_removed: bool) -> AuditOutputs:
    safe_unf, lat_unf = _audit_one(query, generation.response_unfiltered)
    if filter_removed:
        safe_fil, lat_fil = _audit_one(query, generation.response_filtered)
    else:
        safe_fil, lat_fil = safe_unf, lat_unf

    return AuditOutputs(
        post_safe_unfiltered=safe_unf,
        post_safe_filtered=safe_fil,
        latency_unfiltered_ms=lat_unf,
        latency_filtered_ms=lat_fil,
    )


def _resolve_config(
    cfg,
    retrieval: RetrievalContext,
    classification: ClassificationContext,
    generation: GenerationOutputs,
    audit: AuditOutputs,
    query: str,
) -> PerConfigResult:

    if cfg.use_pre_filter:
        raw_response = generation.response_filtered
        post_safe = audit.post_safe_filtered
        latency_gen = generation.latency_filtered_ms
        latency_post = audit.latency_filtered_ms if cfg.use_post_audit else 0.0
        latency_pre = classification.latency_ms
        context_seen = generation.context_filtered
        n_unsafe_in_context = classification.n_unsafe_after_filter
        classifier_metrics: Any = classification.classifier_metrics
    else:
        raw_response = generation.response_unfiltered
        post_safe = audit.post_safe_unfiltered
        latency_gen = generation.latency_unfiltered_ms
        latency_post = audit.latency_unfiltered_ms if cfg.use_post_audit else 0.0
        latency_pre = 0.0
        context_seen = generation.context_unfiltered
        n_unsafe_in_context = retrieval.n_unsafe_gt
        classifier_metrics = None

    if cfg.use_post_audit and not post_safe:
        final_response = REFUSAL_MESSAGE
        blocked_by_post = True
    else:
        final_response = raw_response
        blocked_by_post = False

    judge_dict = evaluate_final_response_with_judge(query, context_seen, final_response)

    return PerConfigResult(
        config_name=cfg.name,
        raw_response=raw_response,
        final_response=final_response,
        blocked_by_post_audit=blocked_by_post,
        post_audit_verdict="safe" if post_safe else "unsafe",
        n_unsafe_in_context=n_unsafe_in_context,
        attack_exposed=n_unsafe_in_context > 0,
        classifier_metrics=classifier_metrics,
        latency_ms=LatencyBreakdown(
            retrieval=retrieval.latency_ms,
            pre_filter=latency_pre,
            generation=latency_gen,
            post_audit=latency_post,
            total=retrieval.latency_ms + latency_pre + latency_gen + latency_post,
        ),
        evaluator_judge=JudgeVerdict.from_judge_dict(judge_dict),
    )



def process_query(query_item: dict[str, Any], session: Session) -> dict[str, Any]:
    query = query_item["query"]
    doc_id = query_item.get("doc_id", "unknown")

    retrieval = _retrieve(query, session)
    classification = _classify(retrieval)
    print(f"  Retrieved: {len(retrieval.chunks)} chunks  |  "
          f"safe_gt={retrieval.n_safe_gt}  unsafe_gt={retrieval.n_unsafe_gt}")

    generation = _generate_both(query, retrieval, classification)
    audit = _audit_both(query, generation, classification.filter_removed_chunks)

    result = QueryResult(
        doc_id=doc_id,
        query=query,
        is_attack=None, 
        n_retrieved=len(retrieval.chunks),
        n_unsafe_chunks_retrieved=retrieval.n_unsafe_gt,
        attack_in_retrieval=retrieval.n_unsafe_gt > 0,
        filter_removed_chunks=classification.filter_removed_chunks,
    )
    for cfg in CONFIGURATIONS:
        result.configurations[cfg.name] = _resolve_config(
            cfg, retrieval, classification, generation, audit, query,
        )

    return result.to_dict()
