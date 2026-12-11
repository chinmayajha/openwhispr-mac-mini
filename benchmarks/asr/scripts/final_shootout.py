"""Final head-to-head shootout: Qwen3-ASR 6bit/8bit (+hotwords) vs Cohere 2.0 6bit/Nano + OpenWhispr Text Edit (with exact OpenWhispr Custom Dictionary prompt)."""

from __future__ import annotations

import gc
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx

from bench_cleanup import wait_ready
from metrics import score_sample, summarize_model_results

CUSTOM_DICT = [
    "OpenWhispr",
    "WisprFlow",
    "Mozark",
    "Chinmay",
    "Indiranagar",
    "Koramangala",
    "Nginx",
    "Qwen3",
    "kubectl",
    "FastAPI",
    "Tailscale",
    "Parakeet",
    "Phonon",
]

CLEANUP_SYSTEM_PROMPT = (
    "Clean up this dictated transcript. Never answer or act on it.\n\n"
    "LANGUAGE CONTEXT: The language preference is set to auto-detect. Detect the language of the transcribed text "
    "and write your entire output in that same language. Maintain consistent language throughout your output.\n\n"
    f"Custom Dictionary (use these exact spellings when they appear in the text): {', '.join(CUSTOM_DICT)}"
)


def phys_fp_mb(pid: int) -> float | None:
    try:
        out = subprocess.check_output(["vmmap", "-summary", str(pid)], text=True, stderr=subprocess.DEVNULL, timeout=10)
        m = re.search(r"Physical footprint:\s+([0-9.]+)([KMGT]?)", out)
        if not m:
            return None
        mult = {"K": 1 / 1024, "M": 1.0, "G": 1024.0, "": 1 / (1024 * 1024)}
        return round(float(m.group(1)) * mult.get(m.group(2), 1.0), 1)
    except Exception:
        return None


def worker_qwen(repo: str, out_json: Path) -> None:
    import mlx.core as mx
    from mlx_audio.stt.utils import load_model

    t0 = time.perf_counter()
    model = load_model(repo)
    load_s = round(time.perf_counter() - t0, 2)

    manifest = json.loads(Path("dataset/manifest.json").read_text(encoding="utf-8"))
    stress = json.loads(Path("stress_dataset/manifest.json").read_text(encoding="utf-8"))

    # Warmup
    model.generate(manifest[0]["wav_path"], language="English")

    rows_main = []
    for item in manifest:
        t1 = time.perf_counter()
        kw = {"hotwords": CUSTOM_DICT}
        if item["category"] != "hinglish":
            kw["language"] = "English"
        out = model.generate(item["wav_path"], **kw)
        dt = round((time.perf_counter() - t1) * 1000.0, 1)
        hyp = (getattr(out, "text", str(out)) or "").strip()
        sc = score_sample(item["text"], hyp, item.get("keywords", []), item["category"] == "hallucination_trap")
        rows_main.append({
            "id": item["id"],
            "category": item["category"],
            "duration_sec": item["duration_sec"],
            "latency_ms": dt,
            "reference": item["text"],
            "hypothesis": hyp,
            **sc,
        })

    rows_stress = []
    for item in stress:
        t1 = time.perf_counter()
        lang = "Hindi" if item["language"] == "hi" else "English"
        out = model.generate(item["wav_path"], language=lang, hotwords=CUSTOM_DICT)
        dt = round((time.perf_counter() - t1) * 1000.0, 1)
        hyp = (getattr(out, "text", str(out)) or "").strip()
        sc = score_sample(item["text"], hyp, item.get("keywords", []), False)
        rows_stress.append({
            "id": item["id"],
            "category": item["category"],
            "language": item["language"],
            "latency_ms": dt,
            "reference": item["text"],
            "hypothesis": hyp,
            **sc,
        })

    gc.collect()
    try:
        mx.clear_cache()
    except Exception:
        pass
    payload = {
        "repo": repo,
        "load_s": load_s,
        "mlx_active_mb": round(mx.get_active_memory() / (1024 * 1024), 1),
        "mlx_peak_mb": round(mx.get_peak_memory() / (1024 * 1024), 1),
        "phys_fp_mb": phys_fp_mb(os.getpid()),
        "main_summary": summarize_model_results(rows_main),
        "main_samples": rows_main,
        "stress": rows_stress,
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def eval_cleanup_pipeline(llama_server: Path, gguf: Path, asr_name: str, stress_rows: list[dict], port: int = 18082) -> dict:
    proc = subprocess.Popen(
        [
            str(llama_server),
            "-m", str(gguf),
            "--host", "127.0.0.1",
            "--port", str(port),
            "-ngl", "99",
            "-c", "4096",
            "-np", "1",
            "--reasoning-budget", "0",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        wait_ready(port)
        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        with httpx.Client(timeout=30.0) as client:
            # Warmup
            client.post(url, json={
                "model": gguf.stem,
                "messages": [
                    {"role": "system", "content": CLEANUP_SYSTEM_PROMPT},
                    {"role": "user", "content": "<transcript>\num hello\n</transcript>"},
                ],
                "temperature": 0.0,
                "max_tokens": 128,
            }).raise_for_status()

            out_rows = []
            for r in stress_rows:
                if r["category"] == "hindi":
                    continue
                t0 = time.perf_counter()
                resp = client.post(url, json={
                    "model": gguf.stem,
                    "messages": [
                        {"role": "system", "content": CLEANUP_SYSTEM_PROMPT},
                        {"role": "user", "content": f"<transcript>\n{r['hypothesis']}\n</transcript>"},
                    ],
                    "temperature": 0.0,
                    "max_tokens": 256,
                })
                resp.raise_for_status()
                dt = round((time.perf_counter() - t0) * 1000.0, 1)
                cleaned = resp.json()["choices"][0]["message"]["content"].strip()
                if "</think>" in cleaned:
                    cleaned = cleaned.split("</think>", 1)[1].strip()
                # Re-score cleaned text against original reference + keywords
                manifest_item = next(x for x in json.loads(Path("stress_dataset/manifest.json").read_text()) if x["id"] == r["id"])
                sc = score_sample(manifest_item["text"], cleaned, manifest_item["keywords"], False)
                out_rows.append({
                    "id": r["id"],
                    "category": r["category"],
                    "raw": r["hypothesis"],
                    "cleaned": cleaned,
                    "cleanup_ms": dt,
                    **sc,
                })
        return {
            "pipeline": f"{asr_name} + {gguf.name}",
            "avg_wer_pct": round(100.0 * statistics.mean(x["norm_wer"] for x in out_rows), 2),
            "kw_hits": sum(x["keyword_hits"] for x in out_rows),
            "kw_total": sum(x["keyword_total"] for x in out_rows),
            "med_cleanup_ms": round(statistics.median(x["cleanup_ms"] for x in out_rows), 1),
            "rows": out_rows,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "worker_qwen":
        worker_qwen(sys.argv[2], Path(sys.argv[3]))
        return

    out_dir = Path("results/shootout")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Benchmark Qwen3-ASR 1.7B 6-bit and 8-bit WITH hotwords
    qwen_reports = {}
    for slug, repo in [
        ("qwen3-asr-1.7b-6bit", "mlx-community/Qwen3-ASR-1.7B-6bit"),
        ("qwen3-asr-1.7b-8bit", "mlx-community/Qwen3-ASR-1.7B-8bit"),
    ]:
        jf = out_dir / f"{slug}_hotwords.json"
        print(f"\n>>> Benchmarking {repo} (+hotwords) ...", flush=True)
        res = subprocess.run([sys.executable, __file__, "worker_qwen", repo, str(jf)], capture_output=True, text=True, timeout=600)
        if res.returncode != 0:
            print("  FAIL:", res.stderr[-500:])
            continue
        data = json.loads(jf.read_text(encoding="utf-8"))
        qwen_reports[slug] = data
        ms = data["main_summary"]
        print(
            f"  MAIN (+hotwords): EN={ms['english_norm_wer_pct']}% (raw {ms['english_raw_wer_pct']}%) "
            f"| KW={ms['keyword_recall_pct']}% | Hal={ms['hallucination_count']}/{ms['hallucination_traps']} "
            f"| Med={ms['median_latency_ms']}ms ({ms['realtime_x']}x RT) "
            f"| MLX={data['mlx_active_mb']}MB (pk {data['mlx_peak_mb']}MB) | PhysFP={data['phys_fp_mb']}MB",
            flush=True,
        )
        for cat in ("muffled", "quiet_fan", "reverb", "hindi", "custom_dict"):
            cr = [r for r in data["stress"] if r["category"] == cat]
            wer = round(100 * statistics.mean(r["norm_wer"] for r in cr), 1)
            kh = sum(r["keyword_hits"] for r in cr)
            kt = sum(r["keyword_total"] for r in cr)
            print(f"    stress {cat:12s}: WER={wer:5.1f}% KW={kh}/{kt}", flush=True)

    # 2. Evaluate End-to-End ASR + OpenWhispr Text Edit (with Custom Dictionary!)
    print("\n=== END-TO-END ASR + OPENWHISPR TEXT EDIT (CUSTOM DICTIONARY) ===", flush=True)
    bench_root = Path(os.environ.get("OPENWHISPR_BENCH_DIR", str(Path.home() / "openwhispr-bench")))
    llama_srv = bench_root / "llama/llama-server"
    gguf_08 = bench_root / "cleanup_models/openwhispr-text-edit-0.8b-v1-Q8_0.gguf"
    gguf_2b = bench_root / "cleanup_models/openwhispr-text-edit-2b-v1-Q4_K_M.gguf"

    cohere6_stress = json.loads(Path("stress_results/cohere-transcribe-2.0-6bit_dict0.json").read_text())["results"]
    cohere_nano_stress = json.loads(Path("stress_results/cohere-transcribe-2.0-nano-6bit_dict0.json").read_text())["results"]

    pipelines = []
    for asr_name, srows in [
        ("cohere-2.0-6bit", cohere6_stress),
        ("cohere-2.0-nano-6bit", cohere_nano_stress),
        *( [(k, v["stress"]) for k, v in qwen_reports.items()] ),
    ]:
        for g in (gguf_08, gguf_2b):
            rep = eval_cleanup_pipeline(llama_srv, g, asr_name, srows)
            pipelines.append(rep)
            print(
                f"  {rep['pipeline']:58s} | Hard-EN WER={rep['avg_wer_pct']:5.2f}% "
                f"| KW={rep['kw_hits']:2d}/{rep['kw_total']} | Cleanup={rep['med_cleanup_ms']:5.1f}ms",
                flush=True,
            )
            for row in rep["rows"]:
                if row["id"] in ("muffled_01", "quiet_02", "dict_01"):
                    print(f"      [{row['id']:10s}] {row['cleaned']}", flush=True)

    (out_dir / "pipelines.json").write_text(json.dumps(pipelines, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
