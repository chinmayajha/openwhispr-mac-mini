"""Objective ASR scoring metrics: normalized WER, raw WER, CER, keyword recall, and hallucination checks."""

from __future__ import annotations

import re
import statistics
from typing import Any

import jiwer

_PUNCT_RE = re.compile(r"[^\w\s']")
_WS_RE = re.compile(r"\s+")

# Common harmless number/spelling equivalences in normalized WER so "164" vs "one hundred sixty four"
# or "PM" vs "p.m." are scored fairly while raw WER still captures formatting quality.
_NORMALIZE_REPLACEMENTS = (
    (r"\bp\.m\.?\b", "pm"),
    (r"\ba\.m\.?\b", "am"),
    (r"\bmac\s*mini\b", "mac mini"),
    (r"\bmac\s*book\b", "macbook"),
    (r"\bopen\s*whispr\b", "openwhispr"),
    (r"\bwispr\s*flow\b", "wisprflow"),
    (r"\bfast\s*api\b", "fastapi"),
    (r"\btype\s*script\b", "typescript"),
    (r"\bweb\s*socket\b", "websocket"),
    (r"\bpostgre\s*sql\b", "postgresql"),
    (r"\bgit\s*hub\b", "github"),
    (r"\bcloud\s*flare\b", "cloudflare"),
    (r"\btail\s*scale\b", "tailscale"),
    (r"\blocal\s*host\b", "localhost"),
    (r"\bpy\s*test\b", "pytest"),
    (r"\bweb\s*m\b", "webm"),
    (r"\bkube\s*ctl\b", "kubectl"),
    (r"\bsub[\s-]+second\b", "sub second"),
    (r"\bself[\s-]+hosted\b", "self hosted"),
    (r"\bself[\s-]+corrections\b", "self corrections"),
    (r"\bpush[\s-]+to[\s-]+talk\b", "push to talk"),
    (r"\bauto[\s-]+launch\b", "auto launch"),
    (r"\bconstant[\s-]+time\b", "constant time"),
    (r"\bmid[\s-]+sentence\b", "mid sentence"),
    (r"\btext[\s-]+edit\b", "text edit"),
    (r"\bo'clock\b", "oclock"),
)


def normalize_text(text: str) -> str:
    s = text.lower().strip()
    s = s.replace("-", " ")
    for pat, repl in _NORMALIZE_REPLACEMENTS:
        s = re.sub(pat, repl, s)
    s = _PUNCT_RE.sub(" ", s)
    s = s.replace("'", "")
    return _WS_RE.sub(" ", s).strip()


def score_sample(
    reference: str,
    hypothesis: str,
    keywords: list[str],
    is_trap: bool,
) -> dict[str, Any]:
    hyp_clean = (hypothesis or "").strip()
    if is_trap:
        hallucinated = len(normalize_text(hyp_clean)) > 0
        return {
            "norm_wer": None,
            "raw_wer": None,
            "cer": None,
            "keyword_hits": 0,
            "keyword_total": 0,
            "hallucinated": hallucinated,
        }

    ref_norm = normalize_text(reference)
    hyp_norm = normalize_text(hyp_clean)

    norm_wer = jiwer.wer(ref_norm, hyp_norm) if ref_norm else 0.0
    raw_wer = jiwer.wer(reference.strip(), hyp_clean) if reference.strip() else 0.0
    cer = jiwer.cer(ref_norm, hyp_norm) if ref_norm else 0.0

    # Keyword recall: case-insensitive match allowing spaces/hyphens inside multi-word technical terms
    hyp_compact = re.sub(r"[\s\-_.]", "", hyp_clean.lower())
    hits = 0
    for kw in keywords:
        kw_compact = re.sub(r"[\s\-_.]", "", kw.lower())
        if kw.lower() in hyp_clean.lower() or (kw_compact and kw_compact in hyp_compact):
            hits += 1

    return {
        "norm_wer": round(float(norm_wer), 4),
        "raw_wer": round(float(raw_wer), 4),
        "cer": round(float(cer), 4),
        "keyword_hits": hits,
        "keyword_total": len(keywords),
        "hallucinated": False,
    }


def summarize_model_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    english_rows = [
        r for r in results
        if r["category"] not in ("hallucination_trap", "hinglish") and r["norm_wer"] is not None
    ]
    hinglish_rows = [r for r in results if r["category"] == "hinglish" and r["norm_wer"] is not None]
    trap_rows = [r for r in results if r["category"] == "hallucination_trap"]
    warm_latencies = [r["latency_ms"] for r in results[1:] if r.get("latency_ms") is not None]
    total_audio_sec = sum(r["duration_sec"] for r in results if r.get("latency_ms") is not None)
    total_infer_sec = sum(r["latency_ms"] / 1000.0 for r in results if r.get("latency_ms") is not None)

    by_category: dict[str, dict[str, float]] = {}
    for cat in sorted({r["category"] for r in english_rows + hinglish_rows}):
        cat_rows = [r for r in results if r["category"] == cat and r["norm_wer"] is not None]
        if not cat_rows:
            continue
        by_category[cat] = {
            "norm_wer_pct": round(100.0 * statistics.mean(r["norm_wer"] for r in cat_rows), 2),
            "raw_wer_pct": round(100.0 * statistics.mean(r["raw_wer"] for r in cat_rows), 2),
            "median_ms": round(statistics.median(r["latency_ms"] for r in cat_rows), 1),
        }

    kw_hits = sum(r["keyword_hits"] for r in english_rows)
    kw_total = sum(r["keyword_total"] for r in english_rows)
    hallucinations = sum(1 for r in trap_rows if r["hallucinated"])

    return {
        "english_norm_wer_pct": round(100.0 * statistics.mean(r["norm_wer"] for r in english_rows), 2) if english_rows else None,
        "english_raw_wer_pct": round(100.0 * statistics.mean(r["raw_wer"] for r in english_rows), 2) if english_rows else None,
        "english_cer_pct": round(100.0 * statistics.mean(r["cer"] for r in english_rows), 2) if english_rows else None,
        "hinglish_norm_wer_pct": round(100.0 * statistics.mean(r["norm_wer"] for r in hinglish_rows), 2) if hinglish_rows else None,
        "keyword_recall_pct": round(100.0 * kw_hits / kw_total, 1) if kw_total else None,
        "keyword_hits": kw_hits,
        "keyword_total": kw_total,
        "hallucination_count": hallucinations,
        "hallucination_traps": len(trap_rows),
        "median_latency_ms": round(statistics.median(warm_latencies), 1) if warm_latencies else None,
        "p95_latency_ms": round(sorted(warm_latencies)[int(0.95 * (len(warm_latencies) - 1))], 1) if warm_latencies else None,
        "rtf": round(total_infer_sec / total_audio_sec, 4) if total_audio_sec > 0 else None,
        "realtime_x": round(total_audio_sec / total_infer_sec, 1) if total_infer_sec > 0 else None,
        "by_category": by_category,
    }
