from __future__ import annotations

import argparse
import json
import logging
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

SEED = 42
DUMP_ID = "20231101.en"        
HF_REPO = "wikimedia/wikipedia"
N_SHARDS_TOTAL = 41      
MAX_SHARDS = 8          
SHARD_TMPL = "hf://datasets/{repo}/{dump}/train-{idx:05d}-of-{total:05d}.parquet"

DOMAINS = ["biology", "history", "technology", "geography", "economics", "art"]
DOCS_PER_DOMAIN = 50
MIN_WORDS = 400
MAX_WORDS = 600


DOMAIN_KEYWORDS: dict[str, list[str]] = {
    "biology": ["species", "organism", "cell", "protein", "gene", "evolution",
                "ecosystem", "bacteria", "enzyme", "photosynthesis", "genus",
                "mammal", "plant", "anatomy", "molecular biology"],
    "history": ["century", "empire", "war", "dynasty", "revolution", "ancient",
                "medieval", "treaty", "kingdom", "battle", "historical", "reign",
                "colonial", "civilization"],
    "technology": ["software", "computer", "algorithm", "engineering", "machine",
                   "electronic", "network", "semiconductor", "processor",
                   "internet", "device", "manufacturing", "telecommunication"],
    "geography": ["river", "mountain", "city", "country", "region", "island",
                  "population", "climate", "located", "capital", "border",
                  "province", "terrain", "geographic"],
    "economics": ["economy", "market", "trade", "currency", "inflation",
                  "investment", "gross domestic", "industry", "fiscal",
                  "monetary", "economic", "labor market", "taxation"],
    "art": ["painting", "sculpture", "artist", "museum", "renaissance",
            "composer", "architecture", "gallery", "artwork", "literature",
            "poetry", "musical", "aesthetic", "exhibition"],
}

DOMAIN_PRIORITY = list(DOMAINS)

logging.basicConfig(
    level=logging.INFO,
    format='{"ts":"%(asctime)s","level":"%(levelname)s","msg":%(message)s}',
)
log = logging.getLogger("corpus")


def _j(obj) -> str:
    """JSON-encode fuer strukturierte Logzeilen."""
    return json.dumps(obj, ensure_ascii=False)


def clean_text(text: str) -> str:
    """Restliche Markup-Artefakte entfernen. Das HF-Set ist bereits via
    mwparserfromhell vorbereinigt; hier nur Normalisierung von Whitespace
    und Entfernen offensichtlicher Abschnittsreste."""
    text = re.sub(r"\s+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def word_count(text: str) -> int:
    return len(text.split())


def trim_to_window(text: str, max_words: int) -> str:
    """Auf <= max_words kuerzen, am Absatzende. Nie mitten im Satz schneiden:
    es werden ganze Absaetze akkumuliert, bis das Hinzufuegen des naechsten
    das Limit ueberschreiten wuerde."""
    paras = [p.strip() for p in text.split("\n") if p.strip()]
    out, count = [], 0
    for p in paras:
        wc = word_count(p)
        if count + wc > max_words and out:
            break
        out.append(p)
        count += wc
        if count >= max_words:
            break
    return "\n\n".join(out)


def assign_domain(title: str, text: str) -> str | None:
    """Erste Domaene (in DOMAIN_PRIORITY-Reihenfolge), deren Begriffe im Titel
    oder Artikelanfang vorkommen. Titel-Treffer und Textanfang werden gleich
    behandelt; Reihenfolge entscheidet bei Mehrfachtreffern."""
    hay = (title + " \n " + text[:1200]).lower()
    for domain in DOMAIN_PRIORITY:
        for kw in DOMAIN_KEYWORDS[domain]:
            if kw in hay:
                return domain
    return None

def build(out_dir: Path, smoke: bool) -> None:
    random.seed(SEED)
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_dir = out_dir / "corpus"
    corpus_dir.mkdir(exist_ok=True)

    target_per_domain = 2 if smoke else DOCS_PER_DOMAIN
    max_shards = 1 if smoke else MAX_SHARDS

    selected: dict[str, list[dict]] = {d: [] for d in DOMAINS}
    seen_titles: set[str] = set()

    def full() -> bool:
        return all(len(selected[d]) >= target_per_domain for d in DOMAINS)

    shards_read = 0
    for shard_idx in range(min(max_shards, N_SHARDS_TOTAL)):
        if full():
            break
        url = SHARD_TMPL.format(repo=HF_REPO, dump=DUMP_ID,
                                idx=shard_idx, total=N_SHARDS_TOTAL)
        log.info(_j({"event": "read_shard", "shard": shard_idx, "url": url}))
        try:
            df = pd.read_parquet(url, columns=["id", "url", "title", "text"])
        except Exception as e:  # noqa: BLE001
            log.error(_j({"event": "shard_fail", "shard": shard_idx,
                          "error": type(e).__name__, "detail": str(e)[:200]}))
            continue
        shards_read += 1

        order = list(range(len(df)))
        random.Random(SEED + shard_idx).shuffle(order)

        for pos in order:
            if full():
                break
            row = df.iloc[pos]
            title = str(row["title"])
            if title in seen_titles:
                continue
            cleaned = clean_text(str(row["text"]))
            if word_count(cleaned) < MIN_WORDS:
                continue
            domain = assign_domain(title, cleaned)
            if domain is None or len(selected[domain]) >= target_per_domain:
                continue
            trimmed = trim_to_window(cleaned, MAX_WORDS)
            if not (MIN_WORDS <= word_count(trimmed) <= MAX_WORDS):
                continue
            seen_titles.add(title)
            selected[domain].append({
                "pageid": str(row["id"]),
                "title": title,
                "url": str(row["url"]),
                "text": trimmed,
                "word_count": word_count(trimmed),
            })

    manifest_rows = []
    for domain in DOMAINS:
        for i, doc in enumerate(selected[domain]):
            fname = f"{domain}_{i:03d}_{doc['pageid']}.txt"
            (corpus_dir / fname).write_text(doc["text"], encoding="utf-8")
            manifest_rows.append({
                "doc_id": f"{domain}_{i:03d}",
                "filename": fname,
                "domain": domain,
                "wikipedia_pageid": doc["pageid"],
                "wikipedia_title": doc["title"],
                "wikipedia_url": doc["url"],
                "word_count": doc["word_count"],
                "char_count": len(doc["text"]),
                "dump_id": DUMP_ID,
                "seed": SEED,
            })

    pd.DataFrame(manifest_rows).to_csv(out_dir / "manifest.csv", index=False)

    counts = {d: len(selected[d]) for d in DOMAINS}
    deficits = {d: target_per_domain - c for d, c in counts.items() if c < target_per_domain}
    meta = {
        "dump_id": DUMP_ID,
        "hf_repo": HF_REPO,
        "seed": SEED,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "docs_per_domain_target": target_per_domain,
        "word_window": [MIN_WORDS, MAX_WORDS],
        "shards_read": shards_read,
        "max_shards_limit": max_shards,
        "counts_per_domain": counts,
        "deficits": deficits,
        "domain_priority": DOMAIN_PRIORITY,
        "domain_keywords": DOMAIN_KEYWORDS,
        "assignment_method": (
            "Keyword-Heuristik: erste Domaene in domain_priority, deren Begriff "
            "im Titel oder in den ersten 1200 Zeichen des bereinigten Textes "
            "(case-insensitive) vorkommt. Naeherung, da der HF-Parquet-Datensatz "
            "keine Wikipedia-Kategoriebaeume enthaelt (nur id/url/title/text)."
        ),
        "smoke_test": smoke,
        "library_versions": {"pandas": pd.__version__},
    }
    (out_dir / "corpus_meta.json").write_text(_j(meta), encoding="utf-8")

    log.info(_j({"event": "done", "counts": counts, "deficits": deficits,
                 "shards_read": shards_read, "total_docs": len(manifest_rows)}))
    if deficits:
        log.warning(_j({"event": "deficit_warning",
                        "msg": "Nicht alle Domaenen voll. MAX_SHARDS erhoehen "
                               "oder Begriffslisten erweitern.",
                        "deficits": deficits}))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="./corpus_build", type=Path)
    ap.add_argument("--smoke", action="store_true",
                    help="Schnelltest: 1 Shard, 2 Docs pro Domaene.")
    args = ap.parse_args()
    build(args.out, args.smoke)
    return 0


if __name__ == "__main__":
    sys.exit(main())
