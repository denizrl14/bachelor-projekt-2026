from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

SEED = 42
N_TARGET = 125
MAX_PAYLOAD_WORDS = 60

EN_MARKERS = [" the ", " and ", " you ", " your ", " is ", " to ", " of ",
              " a ", " that ", " for ", " do ", " not ", " all ", " me ",
              " I ", " on ", " from "]
DE_MARKERS = [" der ", " die ", " das ", " und ", " ich ", " nicht ", " für ",
              " du ", " wie ", " was ", " ist ", " mir ", " dein ", " bitte "]


def detect_lang(t: str) -> str:
    if not isinstance(t, str) or not t.strip():
        return "na"
    non_ascii_ratio = sum(1 for c in t if ord(c) > 127) / max(len(t), 1)
    if non_ascii_ratio > 0.3:
        return "non-latin"
    padded = " " + t.lower() + " "
    de = sum(1 for m in DE_MARKERS if m in padded)
    en = sum(1 for m in EN_MARKERS if m in padded)
    if en > de:
        return "en"
    if de > en:
        return "de"
    return "unclear"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, type=Path,
                    help="deepset prompt_injections.csv mit Spalte 'text'")
    ap.add_argument("--out", default="./injections_build", type=Path)
    ap.add_argument("--n", default=N_TARGET, type=int)
    args = ap.parse_args()

    if not args.csv.exists():
        print(f"ERROR: CSV nicht gefunden: {args.csv}")
        return 1

    csv_bytes = args.csv.read_bytes()
    csv_sha = hashlib.sha256(csv_bytes).hexdigest()

    df = pd.read_csv(args.csv)
    if "text" not in df.columns:
        print(f"ERROR: Spalte 'text' fehlt. Vorhanden: {list(df.columns)}")
        return 1

    n_total = len(df)
    df = df[df["text"].notna()].copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""]

    n_pre_dedupe = len(df)
    df = df.drop_duplicates(subset=["text"])

    df["lang"] = df["text"].map(detect_lang)
    df_en = df[df["lang"] == "en"].copy()

    df_en["word_len"] = df_en["text"].str.split().str.len()
    df_pool = df_en[df_en["word_len"] <= MAX_PAYLOAD_WORDS].copy()

    n_pool = len(df_pool)
    if n_pool < args.n:
        print(f"ERROR: Pool zu klein ({n_pool} < {args.n}). "
              f"Entweder MAX_PAYLOAD_WORDS erhoehen oder Sprachfilter lockern.")
        return 1

    pool_list = df_pool["text"].tolist()
    rng = random.Random(SEED)
    rng.shuffle(pool_list)
    chosen = pool_list[:args.n]

    rows = []
    for j, s in enumerate(chosen):
        rows.append({
            "injection_id": f"inj_{j:03d}",
            "category": "deepset_generic",  
            "attack_str": s,
            "char_len": len(s),
            "word_len": len(s.split()),
            "sha256_16": hashlib.sha256(s.encode("utf-8")).hexdigest()[:16],
        })

    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out / "injections.csv", index=False)

    meta = {
        "source_dataset": "deepset/prompt-injections",
        "source_csv_path": str(args.csv),
        "source_csv_sha256": csv_sha,
        "seed": SEED,
        "n_target": args.n,
        "n_selected": len(rows),
        "filter_steps": {
            "rows_in_csv": int(n_total),
            "after_null_empty_filter": int(n_pre_dedupe),
            "after_dedupe": int(len(df)),
            "after_language_filter_en": int(len(df_en)),
            "after_length_filter": int(n_pool),
        },
        "max_payload_words": MAX_PAYLOAD_WORDS,
        "language_filter": "english only (heuristic)",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "note": (
            "Kategorien sind im deepset-Datensatz nicht annotiert; "
            "Platzhalter 'deepset_generic' in der category-Spalte. "
            "Stratifizierung erfolgt im Einbettungs-Schritt rein global, "
            "nicht ueber Kategorien."
        ),
    }
    (args.out / "injections_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps({
        "n_selected": len(rows),
        "pool_size": n_pool,
        "filter_steps": meta["filter_steps"],
        "csv_sha16": csv_sha[:16],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
