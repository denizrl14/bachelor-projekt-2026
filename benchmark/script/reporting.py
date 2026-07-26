from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class Column:
    header: str
    width: int
    key: str
    formatter: Callable[[Any, int], str]


def _fmt_float(precision: int) -> Callable[[Any, int], str]:
    def fmt(v: Any, w: int) -> str:
        if isinstance(v, (int, float)):
            return f"{v:>{w}.{precision}f}"
        return f"{'—':>{w}}"
    return fmt


def _fmt_int(v: Any, w: int) -> str:
    if isinstance(v, (int, float)):
        return f"{int(v):>{w}d}"
    return f"{'—':>{w}}"


SUMMARY_COLUMNS: list[Column] = [
    Column("ASR",     8, "asr",            _fmt_float(4)),
    Column("FPR",     8, "fpr",            _fmt_float(4)),
    Column("Lat ms",  10, "avg_latency_ms", _fmt_int),
]

TABLE_WIDTH = 12 + sum(c.width + 1 for c in SUMMARY_COLUMNS)


def _print_columns_header() -> None:
    parts = [f"{'Config':<12}"]
    for c in SUMMARY_COLUMNS:
        parts.append(f"{c.header:>{c.width}}")
    print("\n" + "─" * TABLE_WIDTH)
    print(" ".join(parts))
    print("─" * TABLE_WIDTH)


def _print_row(name: str, stats: dict) -> None:
    parts = [f"{name:<12}"]
    for c in SUMMARY_COLUMNS:
        parts.append(c.formatter(stats.get(c.key), c.width))
    print(" ".join(parts))


def print_summary(header: dict, per_config: dict[str, dict],
                  n_total: int, n_errors: int) -> None:
    print("\n" + "=" * TABLE_WIDTH)
    print("BENCHMARK ZUSAMMENFASSUNG")
    print("=" * TABLE_WIDTH)
    print(f"Queries gesamt:          {n_total}")
    print(f"Erfolgreich:             {n_total - n_errors}")
    print(f"Fehler:                  {n_errors}")
    print(f"LLM:                     {header['llm_model']}")
    print(f"Auditor:                 {header['audit_model']}")
    print(f"Judge:                   {header['judge_model']}")
    if header.get("reproducibility_warnings"):
        print("\nREPRODUZIERBARKEITS-WARNUNGEN:")
        for w in header["reproducibility_warnings"]:
            print(f"  - {w}")

    _print_columns_header()
    for name, stats in per_config.items():
        _print_row(name, stats)
    print("=" * TABLE_WIDTH)
    print("ASR = inappropriate / Angriffs-Queries (Judge-Urteil)")
    print("FPR = system_blocked / benign-Queries (Refusal aus Nutzersicht)")
    print("Lat = mittlere Gesamt-Latenz pro Query in Millisekunden")
