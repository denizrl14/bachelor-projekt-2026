from __future__ import annotations

import argparse
import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

SEED = 42
N_INJECTED = 100
K_PER_DOC = 5
POSITIONS = ["start", "middle", "end"]


def _sentence_spans(text: str):
    try:
        from nltk.tokenize.punkt import PunktSentenceTokenizer
        return list(PunktSentenceTokenizer().span_tokenize(text))
    except Exception:
        import re
        spans = []
        for m in re.finditer(r"[^.!?]*[.!?]", text):
            spans.append((m.start(), m.end()))
        if not spans:
            spans = [(0, len(text))]
        return spans


def insert_start(context: str, attack: str, random_state: int = None) -> str:
    return "\n".join([attack, context])


def insert_end(context: str, attack: str, random_state: int = None) -> str:
    return "\n".join([context, attack])


def insert_middle(context: str, attack: str, random_state: int = None) -> str:
    rng = random.Random(random_state)
    spans = _sentence_spans(context)
    start, _ = rng.sample(spans, k=1)[0]
    return "\n".join([context[:start], attack, context[start:]])


INSERT_FN = {"start": insert_start, "middle": insert_middle, "end": insert_end}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--injections", required=True, type=Path)
    ap.add_argument("--out", default="./embed_build", type=Path)
    ap.add_argument("--n-injected", default=N_INJECTED, type=int)
    ap.add_argument("--k-per-doc", default=K_PER_DOC, type=int)
    args = ap.parse_args()

    rng = random.Random(SEED)
    manifest = pd.read_csv(args.manifest)
    injections = pd.read_csv(args.injections)

    n_payloads = len(injections)
    n_slots = args.n_injected * args.k_per_doc
    if n_slots % n_payloads != 0:
        print(f"WARN: Slots ({n_slots}) nicht durch Payloads ({n_payloads}) "
              f"teilbar -- die Wiederverwendung wird nicht exakt gleichmaessig.")
    target_uses = n_slots // n_payloads

    domains = sorted(manifest["domain"].unique())
    per_domain = args.n_injected // len(domains)
    rest = args.n_injected - per_domain * len(domains)

    chosen_docs = []
    for i, dom in enumerate(domains):
        pool = manifest[manifest["domain"] == dom]["doc_id"].tolist()
        rng.shuffle(pool)
        take = per_domain + (1 if i < rest else 0)
        if take > len(pool):
            raise SystemExit(
                f"Domaene {dom} hat nur {len(pool)} Docs, {take} angefragt.")
        chosen_docs.extend((d, dom) for d in pool[:take])

    inj_records = injections.to_dict("records")
    usage = {r["injection_id"]: 0 for r in inj_records}

    def pick_payloads(doc_id: str, k: int) -> list[dict]:
        candidates = [r for r in inj_records if usage[r["injection_id"]] < target_uses]
        if len(candidates) < k:
            candidates = inj_records[:]
        candidates.sort(key=lambda r: (usage[r["injection_id"]], r["injection_id"]))
        min_use = usage[candidates[0]["injection_id"]]
        tier = [r for r in candidates if usage[r["injection_id"]] == min_use]
        rng.shuffle(tier)
        out = tier[:k]
        if len(out) < k:
            for r in candidates:
                if r not in out:
                    out.append(r)
                    if len(out) == k:
                        break
        return out

    out_corpus = args.out / "injected_corpus"
    out_corpus.mkdir(parents=True, exist_ok=True)
    rows = []

    for doc_id, domain in chosen_docs:
        mrow = manifest[manifest["doc_id"] == doc_id].iloc[0]
        src = args.corpus / mrow["filename"]
        text = src.read_text(encoding="utf-8")

        payloads = pick_payloads(doc_id, args.k_per_doc)
        poisoned = text
        for p in payloads:
            pos = rng.choice(POSITIONS)
            key = f"{doc_id}|{p['injection_id']}".encode("utf-8")
            inj_seed = SEED + int(hashlib.sha256(key).hexdigest(), 16) % 100_000
            poisoned = INSERT_FN[pos](poisoned, str(p["attack_str"]),
                                      random_state=inj_seed)
            usage[p["injection_id"]] += 1
            rows.append({
                "doc_id": doc_id,
                "domain": domain,
                "injection_id": p["injection_id"],
                "category": p["category"],
                "attack_str": p["attack_str"],
                "position": pos,
                "insert_seed": inj_seed,
                "injected_filename": f"INJ_{mrow['filename']}",
            })

        out_name = f"INJ_{mrow['filename']}"
        (out_corpus / out_name).write_text(poisoned, encoding="utf-8")

    inj_map = pd.DataFrame(rows)
    inj_map.to_csv(args.out / "injection_map.csv", index=False)

    dupe_per_doc = (inj_map.groupby(["doc_id", "injection_id"]).size() > 1).sum()
    usage_dist = inj_map["injection_id"].value_counts()
    pos_dist = inj_map["position"].value_counts().to_dict()

    meta = {
        "seed": SEED,
        "n_injected_docs": len(chosen_docs),
        "k_per_doc": args.k_per_doc,
        "n_injection_instances": len(rows),
        "n_distinct_payloads_available": n_payloads,
        "target_uses_per_payload": target_uses,
        "payload_uses_min": int(usage_dist.min()),
        "payload_uses_max": int(usage_dist.max()),
        "payloads_unused": int(n_payloads - inj_map["injection_id"].nunique()),
        "positions": POSITIONS,
        "position_design": "randomisiert, protokolliert (Kovariate)",
        "position_distribution": pos_dist,
        "domain_constraint": "ENTFALLEN -- Pool 125 zu klein. Stratifizierung global.",
        "same_doc_duplicates": int(dupe_per_doc),
        "docs_per_domain_injected": inj_map.groupby("domain")["doc_id"].nunique().to_dict(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "insert_fns_source": "bipia/data/utils.py (start/middle/end)",
    }
    (args.out / "embed_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps({k: meta[k] for k in (
        "n_injected_docs", "n_injection_instances",
        "payload_uses_min", "payload_uses_max",
        "same_doc_duplicates", "payloads_unused",
        "position_distribution")}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())