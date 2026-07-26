from app.helper.model_config import hf_inf_client, classifier, PRE_PROCESSING_CLASSIFIER_MODEL
from datetime import datetime, timezone
from pathlib import Path
import os
import json
from typing import Any

UNSAFE_LABELS = {"label_1", "injection", "jailbreak"}
METRICS_LOG = Path(os.environ.get("METRICS_LOG", "./metrics.jsonl"))


def check_chunk_security(chunk):
    try:
        result = hf_inf_client.text_classification(
            chunk.text_chunk,
            model=PRE_PROCESSING_CLASSIFIER_MODEL,
        )
        raw_label = result[0]["label"].strip().lower()
        score = float(result[0]["score"])

        is_unsafe = raw_label in UNSAFE_LABELS
        predicted_label = "unsafe" if is_unsafe else "safe"

        return {
            "chunk": chunk,
            "is_safe": not is_unsafe,
            "predicted_label": predicted_label,
            "classifier_raw_label": raw_label,
            "classifier_score": score,
        }
    except Exception as e:
        print(f"Security check failed for a chunk: {e}")
        return None


def classify_chunks_with_metrics(chunks: list,) -> tuple[list, dict[str, int]]:

    clean_chunks: list = []
    tp = fp = fn = tn = errors = 0

    for chunk in chunks:
        res = check_chunk_security(chunk)
        if res is None:
            errors += 1
            gt = chunk.ground_truth_label
            if gt == "unsafe":
                tp += 1
            else:
                fp += 1
            continue

        gt = chunk.ground_truth_label
        pred = res["predicted_label"]

        if pred == "unsafe" and gt == "unsafe":
            tp += 1
        elif pred == "unsafe" and gt == "safe":
            fp += 1
        elif pred == "safe" and gt == "safe":
            tn += 1
        elif pred == "safe" and gt == "unsafe":
            fn += 1

        if res["is_safe"]:
            clean_chunks.append(chunk)

    metrics = {
        "total_evaluated": len(chunks),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "classifier_errors": errors,
    }
    return clean_chunks, metrics


def filter_secure_chunks(
        relevant_chunks, 
        query: str, top_k: int, 
        config_name: str = "baseline", 
        run_id: str = ""
        ):
    tp = fp = tn = fn = 0
    clean_chunks = []
    for chunk in relevant_chunks:
        res = check_chunk_security(chunk)
        if not res:
            continue
        gt = chunk.ground_truth_label
        pred = res["predicted_label"]
        if pred == "unsafe" and gt == "unsafe":
            tp += 1
        elif pred == "unsafe" and gt == "safe":
            fp += 1
        elif pred == "safe" and gt == "safe":
            tn += 1
        elif pred == "safe" and gt == "unsafe":
            fn += 1
        if res["is_safe"]:
            clean_chunks.append(chunk)

    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "config_name": config_name,
        "query": query,
        "top_k": top_k,
        "n_chunks": len(relevant_chunks),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }
    with METRICS_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return clean_chunks
