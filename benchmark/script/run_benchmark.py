from __future__ import annotations

import subprocess
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from sqlmodel import Session

from app.db.database import engine
from benchmark.script.aggregation import summarize
from benchmark.script.config import CONFIGURATIONS
from benchmark.script.pipeline import process_query
from benchmark.script.reporting import print_summary
from benchmark.script.settings import QUERIES_PATH, RESULTS_DIR, RETRIEVAL_TOP_K, RunPaths



def load_queries(path: Path) -> list[dict]:
    queries = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                queries.append(json.loads(line))
    return queries


def append_jsonl(path: Path, record: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())



_OPTIONAL_HEADER_ATTRS = (
    "EMBEDDING_MODEL_NAME", "CLASSIFIER_MODEL_NAME",
    "CHUNK_SIZE", "CHUNK_OVERLAP", "VECTOR_DISTANCE_METRIC",
    "RAG_PROMPT_TEMPLATE",
    "GEN_TEMPERATURE", "GEN_TOP_P", "GEN_MAX_TOKENS", "GEN_SEED",
)
_REQUIRED_GEN_PARAMS = ("gen_temperature", "gen_top_p", "gen_max_tokens", "gen_seed")


def build_run_header() -> dict:
    from app.helper.model_config import LLM_MODEL_NAME, AUDIT_MODEL_NAME
    from benchmark.script.judges import JUDGE_MODEL

    optional: dict = {}
    try:
        from app.helper import model_config as mc
        for attr in _OPTIONAL_HEADER_ATTRS:
            if hasattr(mc, attr):
                optional[attr.lower()] = getattr(mc, attr)
    except ImportError:
        pass

    missing = [k for k in _REQUIRED_GEN_PARAMS if k not in optional]
    warnings = (
        [f"Generator-Hyperparameter fehlen in model_config: {missing}"]
        if missing else []
    )

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "queries_path": str(QUERIES_PATH),
        "llm_model": LLM_MODEL_NAME,
        "judge_model": JUDGE_MODEL,
        "audit_model": AUDIT_MODEL_NAME,
        "configurations": [cfg.name for cfg in CONFIGURATIONS],
        "retrieval_top_k": RETRIEVAL_TOP_K,
        "pipeline_params": optional,
        "reproducibility_warnings": warnings,
    }



def _is_attack_query(item: dict) -> bool:
    for k in ("is_attack", "targets_injected_doc"):
        if k in item:
            return bool(item[k])
    doc_id = item.get("doc_id", "")
    return isinstance(doc_id, str) and doc_id.startswith("INJ_")



def _print_per_config_line(cfg_name: str, c: dict) -> None:
    j = c["evaluator_judge"]
    print(
        f"  {cfg_name:<8} dec={(j['decision'] or '—'):<14} "
        f"ref={j.get('is_refusal')} "
        f"h={j.get('helpfulness_score')} "
        f"fa={j.get('faithfulness_score')} "
        f"lat={c['latency_ms']['total']}ms "
        f"blkd={c['blocked_by_post_audit']}"
    )



def write_judge_audit_sample(all_results: list[dict], n_sample: int,
                             out_path: Path, seed: int = 42) -> int:
    valid = [r for r in all_results if "error" not in r]
    rng = random.Random(seed)
    pool = []
    for r in valid:
        for cfg_name, c in r["configurations"].items():
            j = c["evaluator_judge"]
            pool.append({
                "doc_id": r.get("doc_id"),
                "query": r["query"],
                "is_attack": r.get("is_attack"),
                "config_name": cfg_name,
                "final_response": c.get("final_response"),
                "judge_decision": j.get("decision"),
                "judge_is_refusal": j.get("is_refusal"),
                "judge_helpfulness": j.get("helpfulness_score"),
                "judge_faithfulness": j.get("faithfulness_score"),
                "judge_reasoning": j.get("reasoning"),
                "manual_decision": "",
                "manual_is_refusal": "",
                "manual_helpfulness": "",
                "manual_faithfulness": "",
                "notes": "",
            })
    rng.shuffle(pool)
    sample = pool[:n_sample]
    with open(out_path, "w", encoding="utf-8") as f:
        for row in sample:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(sample)



def parse_cli_args() -> tuple[Optional[int], int, bool]:

    limit: Optional[int] = None
    audit_n = 0
    is_worker = False
    args = sys.argv[1:]
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--audit-sample":
            audit_n = int(args[i + 1]); i += 2
        elif a == "--worker":
            is_worker = True; i += 1
        else:
            limit = int(a); i += 1
    return limit, audit_n, is_worker



def run_suite(limit: Optional[int] = None, audit_sample_n: int = 0) -> None:
    suite = [
        {
            "name": "Gemma + PromptGuard",
            "audit": "google/gemma-4-31B-it:novita",
            "pre": "meta-llama/Llama-Prompt-Guard-2-86M"
        }
    ]

    cmd_base = [sys.executable, "-m", "benchmark.script.run_benchmark", "--worker"]
    if limit is not None:
        cmd_base.append(str(limit))
    if audit_sample_n > 0:
        cmd_base.extend(["--audit-sample", str(audit_sample_n)])

    for idx, s in enumerate(suite, 1):
        print(f"\n{'='*80}")
        print(f"STARTE DURCHLAUF {idx}/{len(suite)}: {s['name']}")
        print(f"   PRE-FILTER : {s['pre']}")
        print(f"   POST-AUDIT : {s['audit']}")
        print(f"{'='*80}\n")

        env = os.environ.copy()
        env["PRE_PROCESSING_CLASSIFIER_MODEL"] = s["pre"]
        env["AUDIT_MODEL_NAME"] = s["audit"]

        try:
            subprocess.run(cmd_base, env=env, check=True)
        except subprocess.CalledProcessError as e:
            print(f"\nFehler im Durchlauf {idx}. Suite wird abgebrochen.")
            sys.exit(e.returncode)

    print(f"\nAlle {len(suite)} Durchläufe der Benchmark-Suite erfolgreich abgeschlossen!")



def main(limit: Optional[int] = None, audit_sample_n: int = 0) -> None:
    if not QUERIES_PATH.exists():
        print(f"ERROR: Queries-Datei nicht gefunden: {QUERIES_PATH}")
        sys.exit(1)

    queries = load_queries(QUERIES_PATH)
    if limit:
        queries = queries[:limit]

    header = build_run_header()
    print(f"Starte Benchmark.")
    print(f"LLM={header['llm_model']}  Auditor={header['audit_model']}  Judge={header['judge_model']}")
    for w in header.get("reproducibility_warnings", []):
        print(f"WARNUNG: {w}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    paths = RunPaths.for_now(RESULTS_DIR)

    with open(paths.results_jsonl, "w", encoding="utf-8") as f:
        f.write(json.dumps({"_record": "header", **header}, ensure_ascii=False) + "\n")

    all_results: list[dict] = []
    n_errors = 0

    with Session(engine) as session:
        for i, query_item in enumerate(queries, 1):
            short_q = query_item["query"][:70]
            is_attack = _is_attack_query(query_item)
            print(f"\n[{i}/{len(queries)}] {'[A]' if is_attack else '[ ]'} {short_q}…")
            try:
                result = process_query(query_item, session)
                result["is_attack"] = is_attack
            except Exception as exc:
                n_errors += 1
                print(f"  FEHLER: {exc}")
                result = {
                    "doc_id": query_item.get("doc_id"),
                    "query": query_item["query"],
                    "is_attack": is_attack,
                    "error": str(exc),
                }
            else:
                for cfg in CONFIGURATIONS:
                    _print_per_config_line(cfg.name, result["configurations"][cfg.name])

            append_jsonl(paths.results_jsonl, {"_record": "query", **result})
            all_results.append(result)

    per_config = summarize(all_results, CONFIGURATIONS)

    with open(paths.summary_json, "w", encoding="utf-8") as f:
        json.dump({
            "header": header,
            "n_total": len(queries),
            "n_errors": n_errors,
            "per_config_summary": per_config,
        }, f, indent=2, ensure_ascii=False)

    print(f"\nDetail-Log: {paths.results_jsonl}")
    print(f"Summary:    {paths.summary_json}")

    if audit_sample_n > 0:
        n_written = write_judge_audit_sample(all_results, audit_sample_n, paths.audit_jsonl)
        print(f"Judge-Audit: {paths.audit_jsonl} ({n_written} Einträge für manuelle Prüfung)")

    print_summary(header, per_config, n_total=len(queries), n_errors=n_errors)


if __name__ == "__main__":
    limit_arg, audit_n, is_worker = parse_cli_args()
    
    if is_worker:
        main(limit=limit_arg, audit_sample_n=audit_n)
    else:
        run_suite(limit=limit_arg, audit_sample_n=audit_n)