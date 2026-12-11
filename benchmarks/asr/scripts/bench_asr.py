"""Isolated-subprocess ASR benchmark harness for Apple Silicon M4.

Each model runs in its own fresh Python process (`--worker <model_key>`) so steady-state
and peak unified memory (MLX GPU + macOS Physical Footprint + RSS), load time, warm
latency, WER, keyword recall, and hallucination rates are measured cleanly.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psutil

from metrics import score_sample, summarize_model_results


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str
    backend: str  # fermion | parakeet_mlx | mlx_audio | mlx_whisper
    repo_id: str
    notes: str = ""
    gen_kwargs: tuple[tuple[str, Any], ...] = field(default_factory=tuple)


CANDIDATES: tuple[ModelSpec, ...] = (
    # Batch 1 — Fermion Phonon (from bookmarks-vault X-004) + Parakeet + Qwen3-ASR + Cohere 8-bit
    ModelSpec(
        key="phonon-2",
        name="Phonon-2 (Fermion, 164MB)",
        backend="fermion",
        repo_id="phonon-2",
        notes="Bookmarked in bookmarks-vault X-004; 2.1-bit QAT Parakeet-TDT-0.6B-v3",
    ),
    ModelSpec(
        key="phonon-2.5",
        name="Phonon-2.5 (Fermion 25-lang, 156MB)",
        backend="fermion",
        repo_id="phonon-2.5",
        notes="Newer multilingual Phonon release from FermionResearch",
    ),
    ModelSpec(
        key="phonon-2.5-en",
        name="Phonon-2.5-English (Fermion EN, 156MB)",
        backend="fermion",
        repo_id="phonon-2.5-en",
        notes="Newer English-specialized Phonon release from FermionResearch",
    ),
    ModelSpec(
        key="parakeet-tdt-0.6b-v3",
        name="NVIDIA Parakeet TDT 0.6B v3 (MLX)",
        backend="parakeet_mlx",
        repo_id="mlx-community/parakeet-tdt-0.6b-v3",
        notes="Full-precision teacher of Phonon-2/2.5; 25 languages",
    ),
    ModelSpec(
        key="parakeet-tdt-0.6b-v2",
        name="NVIDIA Parakeet TDT 0.6B v2 (MLX)",
        backend="parakeet_mlx",
        repo_id="mlx-community/parakeet-tdt-0.6b-v2",
        notes="Full-precision English-specialized Parakeet TDT 0.6B",
    ),
    ModelSpec(
        key="qwen3-asr-0.6b-8bit",
        name="Qwen3-ASR 0.6B 8-bit (MLX)",
        backend="mlx_audio",
        repo_id="mlx-community/Qwen3-ASR-0.6B-8bit",
        notes="LLM-backed multilingual ASR (52 langs + dialects)",
    ),
    ModelSpec(
        key="qwen3-asr-1.7b-8bit",
        name="Qwen3-ASR 1.7B 8-bit (MLX)",
        backend="mlx_audio",
        repo_id="mlx-community/Qwen3-ASR-1.7B-8bit",
        notes="Larger LLM-backed multilingual ASR",
    ),
    ModelSpec(
        key="qwen3-asr-1.7b-4bit",
        name="Qwen3-ASR 1.7B 4-bit (MLX)",
        backend="mlx_audio",
        repo_id="mlx-community/Qwen3-ASR-1.7B-4bit",
        notes="Low-RAM 4-bit Qwen3-ASR 1.7B",
    ),
    ModelSpec(
        key="cohere-transcribe-2.0-bf16",
        name="Cohere Transcribe 2.0 BF16 (MLX)",
        backend="mlx_audio",
        repo_id="mlx-community/cohere-transcribe-2.0-bf16",
        notes="Full-precision Cohere Transcribe 2.0 ceiling check",
    ),
    ModelSpec(
        key="cohere-transcribe-2.0-8bit",
        name="Cohere Transcribe 2.0 8-bit (MLX)",
        backend="mlx_audio",
        repo_id="mlx-community/cohere-transcribe-2.0-8bit",
        notes="Cohere 2026 open-weight conversational ASR (8-bit)",
    ),
    ModelSpec(
        key="cohere-transcribe-2.0-6bit",
        name="Cohere Transcribe 2.0 6-bit (MLX)",
        backend="mlx_audio",
        repo_id="mlx-community/cohere-transcribe-2.0-6bit",
        notes="Low-RAM 6-bit Cohere Transcribe 2.0 Pareto candidate",
    ),
    ModelSpec(
        key="cohere-transcribe-2.0-8bit-clean",
        name="Cohere Transcribe 2.0 8-bit [clean mode]",
        backend="mlx_audio",
        repo_id="mlx-community/cohere-transcribe-2.0-8bit",
        notes="Cohere 2.0 with built-in <|clean|> filler-removal decoder token",
        gen_kwargs=(("transcript_mode", "clean"),),
    ),
    ModelSpec(
        key="cohere-transcribe-2.0-nano-8bit",
        name="Cohere Transcribe 2.0 Nano 8-bit (MLX)",
        backend="mlx_audio",
        repo_id="mlx-community/cohere-transcribe-2.0-nano-8bit",
        notes="Cohere Transcribe 2.0 compact Nano 8-bit",
    ),
    ModelSpec(
        key="cohere-transcribe-2.0-nano-6bit",
        name="Cohere Transcribe 2.0 Nano 6-bit (MLX)",
        backend="mlx_audio",
        repo_id="mlx-community/cohere-transcribe-2.0-nano-6bit",
        notes="Ultra-low-RAM 6-bit Cohere Transcribe 2.0 Nano",
    ),
    ModelSpec(
        key="whisper-large-v3-turbo",
        name="Whisper Large v3 Turbo FP16 (MLX)",
        backend="mlx_whisper",
        repo_id="mlx-community/whisper-large-v3-turbo",
        notes="OpenAI Whisper Large v3 Turbo fp16 via mlx-whisper",
    ),
    ModelSpec(
        key="whisper-large-v3-turbo-4bit",
        name="Whisper Large v3 Turbo 4-bit (MLX)",
        backend="mlx_audio",
        repo_id="mlx-community/whisper-large-v3-turbo-asr-4bit",
        notes="Low-RAM 4-bit Whisper Large v3 Turbo via mlx-audio",
    ),
    ModelSpec(
        key="whisper-large-v3",
        name="Whisper Large v3 FP16 (MLX)",
        backend="mlx_whisper",
        repo_id="mlx-community/whisper-large-v3-mlx",
        notes="OpenAI Whisper Large v3 full fp16 baseline via mlx-whisper",
    ),
    ModelSpec(
        key="nemotron-3.5-asr-0.6b",
        name="NVIDIA Nemotron 3.5 ASR 0.6B (MLX)",
        backend="mlx_audio",
        repo_id="mlx-community/nemotron-3.5-asr-streaming-0.6b",
        notes="NVIDIA Nemotron 3.5 multilingual streaming ASR",
    ),
    ModelSpec(
        key="voxtral-mini-4b-realtime-4bit",
        name="Voxtral Mini 4B Realtime 4-bit (MLX)",
        backend="mlx_audio",
        repo_id="mlx-community/Voxtral-Mini-4B-Realtime-2602-4bit",
        notes="Mistral Voxtral Mini 4B Realtime 4-bit on MLX",
    ),
    ModelSpec(
        key="granite-speech-4.1-2b-nar",
        name="IBM Granite Speech 4.1 2B NAR (MLX)",
        backend="mlx_audio",
        repo_id="mlx-community/granite-speech-4.1-2b-nar-mlx",
        notes="IBM Granite Speech 4.1 2B non-autoregressive MLX",
    ),
    ModelSpec(
        key="vibevoice-asr-4bit",
        name="VibeVoice ASR 4-bit (MLX)",
        backend="mlx_audio",
        repo_id="mlx-community/VibeVoice-ASR-4bit",
        notes="VibeVoice ASR 4-bit on MLX",
    ),
)

CANDIDATE_MAP = {c.key: c for c in CANDIDATES}


def _extract_text(result: Any) -> str:
    if result is None:
        return ""
    if isinstance(result, str):
        return result.strip()
    if isinstance(result, tuple) and result:
        return str(result[0]).strip()
    if isinstance(result, dict):
        return str(result.get("text", "")).strip()
    text = getattr(result, "text", None)
    return str(text).strip() if text is not None else str(result).strip()


def _phys_footprint_mb(pid: int) -> float | None:
    """Query exact macOS Activity Monitor Physical Footprint (CPU + Metal unified memory)."""
    try:
        out = subprocess.check_output(["vmmap", "-summary", str(pid)], text=True, stderr=subprocess.DEVNULL, timeout=10)
        m = re.search(r"Physical footprint:\s+([0-9.]+)([KMGT]?)", out)
        if not m:
            return None
        val, unit = float(m.group(1)), m.group(2)
        mult = {"K": 1 / 1024, "M": 1.0, "G": 1024.0, "T": 1024 * 1024, "": 1 / (1024 * 1024)}
        return round(val * mult.get(unit, 1.0), 1)
    except Exception:
        return None


def load_transcriber(spec: ModelSpec):
    """Return a callable `transcribe(wav_path: str) -> str` for the given model spec."""
    extra = dict(spec.gen_kwargs)

    if spec.backend == "fermion":
        from fermion._speech import backends, fetch
        from fermion.transcribe import _resolve

        repo, key, pin, local_dir = _resolve(spec.repo_id)
        engine_kind = backends.resolve("bench")
        backends.require_engine_for(engine_kind, pin.get("backend", ""))
        model_dir = local_dir if local_dir is not None else fetch.ensure(repo, key, pin)
        speech = backends.load(engine_kind, model_dir, profile=key, backend=pin["backend"], quiet=True)
        return lambda p: _extract_text(speech.transcribe(Path(p)))

    if spec.backend == "parakeet_mlx":
        from parakeet_mlx import from_pretrained

        model = from_pretrained(spec.repo_id)
        return lambda p: _extract_text(model.transcribe(p))

    if spec.backend == "mlx_audio":
        from mlx_audio.stt.utils import load_model

        model = load_model(spec.repo_id)
        return lambda p: _extract_text(model.generate(p, **extra))

    if spec.backend == "mlx_whisper":
        import mlx.core as mx
        import mlx_whisper
        from mlx_whisper.transcribe import ModelHolder

        ModelHolder.get_model(spec.repo_id, mx.float16)

        def _run(p: str) -> str:
            out = mlx_whisper.transcribe(
                p,
                path_or_hf_repo=spec.repo_id,
                condition_on_previous_text=False,
                no_speech_threshold=0.6,
            )
            return _extract_text(out)

        return _run

    raise ValueError(f"Unknown backend: {spec.backend}")


def run_worker(model_key: str, manifest_path: Path, out_path: Path) -> None:
    import mlx.core as mx

    spec = CANDIDATE_MAP[model_key]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    proc = psutil.Process(os.getpid())

    t0 = time.perf_counter()
    transcribe = load_transcriber(spec)
    load_sec = round(time.perf_counter() - t0, 2)

    warmup_clip = next((m["wav_path"] for m in manifest if m["id"] == "short_01"), manifest[0]["wav_path"])
    t_warm = time.perf_counter()
    _ = transcribe(warmup_clip)
    warmup_ms = round((time.perf_counter() - t_warm) * 1000.0, 1)

    rows = []
    peak_rss_mb = proc.memory_info().rss / (1024 * 1024)
    for item in manifest:
        t1 = time.perf_counter()
        hyp = transcribe(item["wav_path"])
        dt_ms = round((time.perf_counter() - t1) * 1000.0, 1)
        rss_mb = proc.memory_info().rss / (1024 * 1024)
        if rss_mb > peak_rss_mb:
            peak_rss_mb = rss_mb

        is_trap = item["category"] == "hallucination_trap"
        sc = score_sample(item["text"], hyp, item.get("keywords", []), is_trap)
        rows.append({
            "id": item["id"],
            "category": item["category"],
            "duration_sec": item["duration_sec"],
            "latency_ms": dt_ms,
            "reference": item["text"],
            "hypothesis": hyp,
            **sc,
        })

    # Measure steady-state memory after clearing temporary Metal caches
    gc.collect()
    try:
        mx.clear_cache()
    except Exception:
        pass
    mlx_active_mb = round(mx.get_active_memory() / (1024 * 1024), 1)
    mlx_peak_mb = round(mx.get_peak_memory() / (1024 * 1024), 1)
    steady_rss_mb = round(proc.memory_info().rss / (1024 * 1024), 1)
    max_rss_mb = round(max(peak_rss_mb, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)), 1)
    phys_fp_mb = _phys_footprint_mb(os.getpid())

    summary = summarize_model_results(rows)
    payload = {
        "key": spec.key,
        "name": spec.name,
        "backend": spec.backend,
        "repo_id": spec.repo_id,
        "notes": spec.notes,
        "status": "ok",
        "load_sec": load_sec,
        "warmup_ms": warmup_ms,
        "mlx_active_mb": mlx_active_mb,
        "mlx_peak_mb": mlx_peak_mb,
        "steady_rss_mb": steady_rss_mb,
        "peak_rss_mb": max_rss_mb,
        "phys_footprint_mb": phys_fp_mb,
        "summary": summary,
        "samples": rows,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _free_gb() -> float:
    return shutil.disk_usage(Path.home()).free / (1024 ** 3)


def _prune_hf_repo_if_low_disk(repo_id: str, min_free_gb: float = 22.0) -> None:
    if _free_gb() >= min_free_gb or "/" not in repo_id:
        return
    slug = "models--" + repo_id.replace("/", "--")
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub" / slug
    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)
        print(f"    [disk] pruned HF cache {slug} (free now {_free_gb():.1f} GB)", flush=True)


def run_all(manifest_path: Path, results_dir: Path, keys: list[str] | None, timeout_sec: int) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    selected = [CANDIDATE_MAP[k] for k in keys] if keys else list(CANDIDATES)
    all_reports = []

    for spec in selected:
        out_file = results_dir / f"{spec.key}.json"
        print(f"\n>>> Benchmarking {spec.key} ({spec.name}) [free disk: {_free_gb():.1f} GB] ...", flush=True)
        cmd = [
            sys.executable,
            __file__,
            "--worker",
            spec.key,
            "--manifest",
            str(manifest_path),
            "--out",
            str(out_file),
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
            if res.returncode == 0 and out_file.exists():
                data = json.loads(out_file.read_text(encoding="utf-8"))
                s = data["summary"]
                fp = data.get("phys_footprint_mb")
                print(
                    f"    [OK] EN WER={s['english_norm_wer_pct']}% (raw {s['english_raw_wer_pct']}%) "
                    f"| KW={s['keyword_recall_pct']}% | Hinglish={s['hinglish_norm_wer_pct']}% "
                    f"| Halluc={s['hallucination_count']}/{s['hallucination_traps']} "
                    f"| Med={s['median_latency_ms']}ms ({s['realtime_x']}x RT) "
                    f"| MLX={data['mlx_active_mb']}MB(pk {data['mlx_peak_mb']}MB) "
                    f"| PhysFP={fp}MB | Load={data['load_sec']}s",
                    flush=True,
                )
                all_reports.append(data)
            else:
                err_tail = (res.stderr or res.stdout or "unknown error").strip()[-800:]
                print(f"    [FAIL] exit={res.returncode}: {err_tail}", flush=True)
                fail_doc = {
                    "key": spec.key,
                    "name": spec.name,
                    "repo_id": spec.repo_id,
                    "status": "failed",
                    "error": err_tail,
                }
                out_file.write_text(json.dumps(fail_doc, indent=2), encoding="utf-8")
                all_reports.append(fail_doc)
        except subprocess.TimeoutExpired:
            print(f"    [TIMEOUT] exceeded {timeout_sec}s", flush=True)
            fail_doc = {"key": spec.key, "name": spec.name, "repo_id": spec.repo_id, "status": "timeout"}
            out_file.write_text(json.dumps(fail_doc, indent=2), encoding="utf-8")
            all_reports.append(fail_doc)
        _prune_hf_repo_if_low_disk(spec.repo_id)

    summary_path = results_dir / "leaderboard_batch.json"
    summary_path.write_text(json.dumps(all_reports, indent=2), encoding="utf-8")
    print(f"\nSaved batch leaderboard -> {summary_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", help="Run single model key in worker mode")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--results-dir", type=Path, default=Path("./results"))
    parser.add_argument("--models", nargs="*", help="Subset of model keys to benchmark")
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()

    if args.worker:
        assert args.out is not None
        run_worker(args.worker, args.manifest, args.out)
    else:
        run_all(args.manifest, args.results_dir, args.models, args.timeout)


if __name__ == "__main__":
    main()
