"""Benchmark 16 local GGUF SLMs/LLMs sequentially on M4 Mac mini for meeting & unstructured-notes summarization."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

UA = "OpenAI File Downloader, XaiImageApiFetch/1.0"

SYSTEM_PROMPT = """You are a precise meeting and notes assistant. Convert the provided transcript or unstructured notes into clean, well-structured Markdown.

Output ONLY these sections in this exact order (no preamble, no closing remarks, no internal reasoning):

## Summary
2-4 concise sentences summarizing the overall purpose, outcome, and key takeaways.

## People Mentioned
- **<Exact Name>** — brief role or involvement mentioned in the transcript (note if absent/on PTO). If no people are named, write `- None mentioned.`

## Key Topics
- Concise bullet points grouping the main subjects discussed, preserving exact technical terms, metrics, and numbers.

## Decisions
- Concrete decisions or agreements reached. Never list rejected proposals or hypothetical suggestions as decisions. If none, write `- None.`

## Action Items
- [ ] **<Owner>** — <specific task> *(deadline if stated)*
Only include real commitments or assignments. If someone was reassigned or explicitly declined a task, do not assign it to them. If none, write `- None.`

## Open Questions
- Unresolved questions or follow-ups explicitly raised. If none, write `- None.`

Rules:
- Resolve self-corrections (use only the final corrected person, number, date, or decision).
- Understand English and Hinglish accurately; write the final structured summary in clear English while preserving exact Indian/proper names and technical terms.
- Never invent people, facts, or deadlines not present in the source text."""

CANDIDATES: list[dict[str, Any]] = [
    {"id": "lfm2.5-1.2b-q4", "repo": "bartowski/LiquidAI_LFM2.5-1.2B-Instruct-GGUF", "file": "LiquidAI_LFM2.5-1.2B-Instruct-Q4_K_M.gguf", "tier": "edge"},
    {"id": "qwen3.5-2b-q4", "repo": "unsloth/Qwen3.5-2B-GGUF", "file": "Qwen3.5-2B-Q4_K_M.gguf", "tier": "edge"},
    {"id": "lfm2.5-2.6b-q4", "repo": "LiquidAI/LFM2.5-2.6B-GGUF", "file": "LFM2.5-2.6B-Q4_K_M.gguf", "tier": "edge"},
    {"id": "smollm3-3b-q4", "repo": "ggml-org/SmolLM3-3B-GGUF", "file": "SmolLM3-Q4_K_M.gguf", "tier": "3b"},
    {"id": "qwen2.5-3b-q4", "repo": "bartowski/Qwen2.5-3B-Instruct-GGUF", "file": "Qwen2.5-3B-Instruct-Q4_K_M.gguf", "tier": "3b"},
    {"id": "llama3.2-3b-q4", "repo": "bartowski/Llama-3.2-3B-Instruct-GGUF", "file": "Llama-3.2-3B-Instruct-Q4_K_M.gguf", "tier": "3b"},
    {"id": "granite4-micro-q4", "repo": "ibm-granite/granite-4.0-micro-GGUF", "file": "granite-4.0-micro-Q4_K_M.gguf", "tier": "3b"},
    {"id": "ministral3-3b-q4", "repo": "unsloth/Ministral-3-3B-Instruct-2512-GGUF", "file": "Ministral-3-3B-Instruct-2512-Q4_K_M.gguf", "tier": "3b"},
    {"id": "phi4-mini-q4", "repo": "bartowski/microsoft_Phi-4-mini-instruct-GGUF", "file": "microsoft_Phi-4-mini-instruct-Q4_K_M.gguf", "tier": "4b"},
    {"id": "gemma3-4b-q4", "repo": "bartowski/google_gemma-3-4b-it-GGUF", "file": "google_gemma-3-4b-it-Q4_K_M.gguf", "tier": "4b"},
    {"id": "qwen3-4b-2507-q4", "repo": "unsloth/Qwen3-4B-Instruct-2507-GGUF", "file": "Qwen3-4B-Instruct-2507-Q4_K_M.gguf", "tier": "4b"},
    {"id": "qwen3.5-4b-q4", "repo": "unsloth/Qwen3.5-4B-GGUF", "file": "Qwen3.5-4B-Q4_K_M.gguf", "tier": "4b"},
    {"id": "gemma4-e2b-q4", "repo": "unsloth/gemma-4-E2B-it-GGUF", "file": "gemma-4-E2B-it-Q4_K_M.gguf", "tier": "4b"},
    {"id": "qwen2.5-7b-q4", "repo": "bartowski/Qwen2.5-7B-Instruct-GGUF", "file": "Qwen2.5-7B-Instruct-Q4_K_M.gguf", "tier": "7b-9b"},
    {"id": "gemma4-e4b-q4", "repo": "unsloth/gemma-4-E4B-it-GGUF", "file": "gemma-4-E4B-it-Q4_K_M.gguf", "tier": "7b-9b"},
    {"id": "qwen3.5-9b-q4", "repo": "unsloth/Qwen3.5-9B-GGUF", "file": "Qwen3.5-9B-Q4_K_M.gguf", "tier": "7b-9b"},
]

REQUIRED_HEADINGS = ["## Summary", "## People Mentioned", "## Key Topics", "## Decisions", "## Action Items", "## Open Questions"]


def physical_footprint_mb(pid: int) -> float:
    """Measure true Apple Silicon CPU+Metal unified memory via vmmap -summary."""
    try:
        out = subprocess.check_output(["vmmap", "-summary", str(pid)], text=True, stderr=subprocess.DEVNULL, timeout=10)
        m = re.search(r"Physical footprint:\s+([0-9.]+)([KMG])", out)
        if m:
            val, unit = float(m.group(1)), m.group(2)
            return round(val * {"K": 1 / 1024, "M": 1.0, "G": 1024.0}[unit], 1)
    except Exception:
        pass
    try:
        rss_kb = int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip())
        return round(rss_kb / 1024.0, 1)
    except Exception:
        return 0.0


def extract_section(md: str, heading: str) -> str:
    pat = re.compile(rf"^##\s+{re.escape(heading.removeprefix('## '))}\s*$(.*?)(?=^##\s+|\Z)", re.MULTILINE | re.DOTALL | re.IGNORECASE)
    m = pat.search(md)
    return m.group(1).strip() if m else ""


def score_case(case: dict[str, Any], output: str) -> dict[str, Any]:
    text = (output or "").strip()
    low = text.lower()

    # 1. Structure compliance (0..1)
    found_headings = sum(1 for h in REQUIRED_HEADINGS if re.search(rf"^#+\s+{re.escape(h.removeprefix('## '))}", text, re.MULTILINE | re.IGNORECASE))
    has_think_leak = "<think>" in low or "</think>" in low
    is_degenerate = len(text) < 120 or len(text) > 12000
    # Check repetition loop (same 40-char line repeated 5+ times)
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) > 25]
    rep_loop = any(lines.count(ln) >= 5 for ln in set(lines))
    struct_score = (found_headings / len(REQUIRED_HEADINGS)) * (0.0 if (is_degenerate or rep_loop) else (0.7 if has_think_leak else 1.0))

    # 2. People recall (0..1)
    exp_people = case.get("expected_people", [])
    people_hits = sum(1 for p in exp_people if re.search(rf"\b{re.escape(p)}\b", text, re.IGNORECASE))
    people_score = (people_hits / len(exp_people)) if exp_people else 1.0

    # 3. Facts & numbers recall (0..1)
    exp_facts = case.get("expected_facts", [])
    fact_hits = sum(1 for f in exp_facts if f.lower() in low)
    fact_score = (fact_hits / len(exp_facts)) if exp_facts else 1.0

    # 4. Action items & owners (0..1)
    actions_sec = extract_section(text, "## Action Items") or text
    action_lines = [ln.lower() for ln in actions_sec.splitlines() if ln.strip()]
    exp_actions = case.get("expected_actions", [])
    action_hits = 0.0
    for act in exp_actions:
        owner = act["owner"].lower()
        kws = [k.lower() for k in act["keywords"]]
        deadline = act.get("deadline", "").lower()
        matched_line = next((ln for ln in action_lines if owner in ln and any(k in ln for k in kws)), None)
        if matched_line:
            action_hits += 1.0 if (not deadline or deadline in matched_line or deadline in low) else 0.7
        elif owner in actions_sec.lower() and any(k in actions_sec.lower() for k in kws):
            action_hits += 0.5
    action_score = (action_hits / len(exp_actions)) if exp_actions else 1.0

    # 5. Negative / rejection traps (0..1)
    traps = case.get("negative_traps", [])
    dec_sec = extract_section(text, "## Decisions").lower()
    act_sec = actions_sec.lower()
    trap_hits = 0
    for trap in traps:
        passed = True
        if "forbidden_in_decisions_or_actions" in trap:
            for bad in trap["forbidden_in_decisions_or_actions"]:
                if bad.lower() in dec_sec or bad.lower() in act_sec:
                    # Allow explicit negation like "rejected AWS S3" or "not migrate to AWS Lambda"
                    if not any(neg in (dec_sec + " " + act_sec) for neg in ("reject", "not ", "decline", "instead of", "no aws")):
                        passed = False
        if "forbidden_in_actions" in trap:
            owner_b, kw_b = trap["forbidden_in_actions"][0].lower(), trap["forbidden_in_actions"][1].lower()
            for ln in action_lines:
                if owner_b in ln and kw_b in ln and not any(neg in ln for neg in ("not ", "no ", "do not", "won't", "will not", "reassigned", "instead")):
                    passed = False
        if "expected_context" in trap:
            if not all(w.lower() in low for w in trap["expected_context"]):
                passed = False
        if "must_contain" in trap:
            if trap["must_contain"].lower() not in low:
                passed = False
        if passed:
            trap_hits += 1
    trap_score = (trap_hits / len(traps)) if traps else 1.0

    return {
        "struct": round(struct_score, 3),
        "people": round(people_score, 3),
        "facts": round(fact_score, 3),
        "actions": round(action_score, 3),
        "traps": round(trap_score, 3),
        "headings": found_headings,
        "think_leak": has_think_leak,
        "rep_loop": rep_loop,
        "out_chars": len(text),
    }


def download_gguf(repo: str, filename: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 10_000_000:
        return
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    tmp = dest.with_suffix(".part")
    subprocess.run(
        ["curl", "-fL", "--retry", "3", "-A", UA, "-o", str(tmp), url],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    tmp.replace(dest)


def call_chat(port: int, title: str, text: str, timeout_sec: float = 240.0) -> dict[str, Any]:
    payload = json.dumps({
        "model": "local",
        "temperature": 0.1,
        "max_tokens": 1400,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Title: {title}\n\nSource transcript / notes:\n\n{text}"},
        ],
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json", "User-Agent": UA},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_sec) as r:
        data = json.loads(r.read().decode("utf-8"))
    wall_s = round(time.perf_counter() - t0, 2)
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    timings = data.get("timings", {})
    return {
        "content": content,
        "wall_s": wall_s,
        "prompt_tokens": timings.get("prompt_n", 0),
        "gen_tokens": timings.get("predicted_n", 0),
        "prompt_tps": round(timings.get("prompt_per_second", 0.0), 1),
        "gen_tps": round(timings.get("predicted_per_second", 0.0), 1),
    }


def start_llama(llama_bin: Path, model_path: Path, port: int, ctx_size: int = 24576) -> subprocess.Popen[Any]:
    cmd = [
        str(llama_bin),
        "-m", str(model_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", str(ctx_size),
        "-ngl", "99",
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "--reasoning", "off",
        "--jinja",
        "--no-warmup",
        "--parallel", "1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    deadline = time.monotonic() + 90.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            err = (proc.stderr.read() if proc.stderr else "")[-600:]
            raise RuntimeError(f"llama-server exited ({proc.returncode}): {err}")
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{port}/health", headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=2) as r:
                if r.status == 200:
                    return proc
        except Exception:
            time.sleep(0.5)
    proc.kill()
    raise RuntimeError("llama-server startup timeout")


def aggregate_score(case_results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    scored_ids = [cid for cid in case_results if cid.startswith(("case1", "case2", "case3", "case4", "case5"))]
    if not scored_ids:
        return {"total_100": 0.0}
    avg = lambda k: sum(case_results[c]["scores"][k] for c in scored_ids) / len(scored_ids)
    # Long meeting needle recall check (case5)
    c5 = case_results.get("case5_long_meeting_11k", {}).get("scores", {})
    struct = avg("struct")
    people = avg("people")
    actions = avg("actions")
    facts = avg("facts")
    traps = avg("traps")
    total = round(struct * 15 + people * 25 + actions * 25 + facts * 20 + traps * 15, 1)
    return {
        "total_100": total,
        "struct_pct": round(struct * 100, 1),
        "people_pct": round(people * 100, 1),
        "actions_pct": round(actions * 100, 1),
        "facts_pct": round(facts * 100, 1),
        "traps_pct": round(traps * 100, 1),
        "long11k_people_pct": round(c5.get("people", 0) * 100, 1),
        "long11k_actions_pct": round(c5.get("actions", 0) * 100, 1),
    }


def main() -> None:
    bench_dir = Path(sys.argv[1])
    dataset = json.loads((bench_dir / "dataset.json").read_text(encoding="utf-8"))
    llama_bin = Path.home() / "openwhispr-server/bin/llama-server"
    models_dir = bench_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    out_dir = bench_dir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    results_file = bench_dir / "results.jsonl"
    port = 8799

    done_ids: set[str] = set()
    if results_file.exists():
        for ln in results_file.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done_ids.add(json.loads(ln)["id"])

    filter_ids = set(sys.argv[2:]) if len(sys.argv) > 2 else None
    for cand in CANDIDATES:
        cid = cand["id"]
        if filter_ids and cid not in filter_ids:
            continue
        if cid in done_ids:
            print(f"[SKIP] {cid} already benchmarked", flush=True)
            continue

        gguf = models_dir / cand["file"]
        print(f"\n=== [{cid}] Downloading {cand['repo']}/{cand['file']} ===", flush=True)
        t_dl = time.perf_counter()
        proc = None
        record: dict[str, Any] = {"id": cid, "repo": cand["repo"], "file": cand["file"], "tier": cand["tier"]}
        try:
            download_gguf(cand["repo"], cand["file"], gguf)
            record["file_gb"] = round(gguf.stat().st_size / 1e9, 2)
            print(f"[{cid}] Downloaded {record['file_gb']} GB in {time.perf_counter()-t_dl:.1f}s. Starting llama-server...", flush=True)
            t_load = time.perf_counter()
            proc = start_llama(llama_bin, gguf, port, ctx_size=24576)
            record["load_s"] = round(time.perf_counter() - t_load, 2)
            record["idle_ram_mb"] = physical_footprint_mb(proc.pid)
            peak_ram = record["idle_ram_mb"]
            print(f"[{cid}] Loaded in {record['load_s']}s | idle PhysFP={record['idle_ram_mb']} MB", flush=True)

            case_results: dict[str, Any] = {}
            saved_outputs: dict[str, str] = {}
            for case in dataset:
                case_id = case["id"]
                try:
                    res = call_chat(port, case["title"], case["text"])
                    ram_now = physical_footprint_mb(proc.pid)
                    peak_ram = max(peak_ram, ram_now)
                    sc = score_case(case, res["content"])
                    case_results[case_id] = {
                        "wall_s": res["wall_s"],
                        "prompt_tokens": res["prompt_tokens"],
                        "gen_tokens": res["gen_tokens"],
                        "prompt_tps": res["prompt_tps"],
                        "gen_tps": res["gen_tps"],
                        "ram_mb": ram_now,
                        "scores": sc,
                    }
                    saved_outputs[case_id] = res["content"]
                    print(
                        f"  {case_id:24s} | {res['wall_s']:5.1f}s | {res['prompt_tps']:6.1f} p/s | {res['gen_tps']:5.1f} g/s | "
                        f"RAM={ram_now:6.1f}MB | ppl={sc['people']:.2f} act={sc['actions']:.2f} fct={sc['facts']:.2f} trp={sc['traps']:.2f} str={sc['struct']:.2f}",
                        flush=True,
                    )
                except Exception as exc:
                    case_results[case_id] = {"error": str(exc), "scores": {"struct": 0, "people": 0, "facts": 0, "actions": 0, "traps": 0}}
                    print(f"  {case_id:24s} | ERROR: {exc}", flush=True)

            record["peak_ram_mb"] = peak_ram
            record["cases"] = case_results
            record["summary"] = aggregate_score(case_results)
            # Track real 57KB meeting latency & gen speed
            c6b = case_results.get("case6b_real_teams_57kb", {})
            record["real_57kb_wall_s"] = c6b.get("wall_s")
            record["real_57kb_gen_tps"] = c6b.get("gen_tps")
            record["real_57kb_ok"] = "error" not in c6b and c6b.get("scores", {}).get("struct", 0) >= 0.65
            (out_dir / f"{cid}.json").write_text(json.dumps(saved_outputs, indent=2, ensure_ascii=False), encoding="utf-8")
            print(
                f">>> [{cid}] SCORE={record['summary']['total_100']}/100 | peak_RAM={peak_ram} MB | "
                f"real57KB={record['real_57kb_wall_s']}s ({record['real_57kb_gen_tps']} tok/s, ok={record['real_57kb_ok']})",
                flush=True,
            )
        except Exception as exc:
            record["error"] = str(exc)
            print(f"!!! [{cid}] FAILED: {exc}", flush=True)
        finally:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=8)
                except Exception:
                    proc.kill()
            if gguf.exists():
                gguf.unlink()
            with results_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
