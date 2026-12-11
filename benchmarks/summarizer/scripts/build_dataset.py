"""Generate the 7-case meeting & unstructured-notes summarization benchmark dataset."""

from __future__ import annotations

import json
import os
import pathlib
import sqlite3

OUT_DIR = pathlib.Path(__file__).resolve().parent.parent
OW_DB = pathlib.Path.home() / "Library/Application Support/open-whispr/transcriptions.db"

CASE1_STANDUP = """[00:00] Speaker 1: Morning everyone! Quick standup before we dive into sprints. Chinmay here. Let's check status on the staging DB issue first.
[00:18] Speaker 2: Hey, Priya here. Good news — I reproduced the PostgreSQL connection pool exhaustion on staging. The idle timeout was way too high. I'll roll out the PostgreSQL connection pooling fix on staging by Thursday 5 PM.
[00:42] Speaker 1: Awesome, thanks Priya. What about Vikram? Is he joining?
[00:49] Speaker 3: Hey, Rohan here. No, Vikram is on PTO until Monday, so he's offline for the rest of this week.
[01:02] Speaker 1: Got it, let's not assign anything to Vikram this week. Rohan, how's the Redis cache work going?
[01:14] Speaker 3: I'm going to benchmark dropping the Redis cache TTL from 300 seconds down to 60 seconds before the Friday release. Also, random thought — should we migrate our speech-to-text ASR service to AWS Lambda so we don't manage the Mac mini?
[01:38] Speaker 1: No, definitely not. Let's reject the AWS Lambda migration for ASR — cold starts and per-minute cloud costs defeat the whole point of self-hosting on the M4 Mac mini. We're sticking with cohere-transcribe-2.0-6bit on the Mac mini instead of switching to BF16 too, because 6-bit is lossless at half the RAM.
[02:10] Speaker 3: Makes total sense, agreed. And what about GraphQL v2 migration?
[02:18] Speaker 2: Let's defer the GraphQL v2 migration to Q1 next year — too risky right before the release freeze.
[02:30] Speaker 1: Agreed, GraphQL v2 moves to Q1 next year. On my side, I will wire up Tailscale Funnel and the GitHub deploy key for the M4 Mac mini vault by Wednesday EOD.
[02:52] Speaker 4: Hey everyone, Ananya here. Quick update from design — the mobile voice keyboard screens are finalized. I'll share the Figma mobile keyboard handoff link with Priya tomorrow morning.
[03:12] Speaker 2: Perfect, thanks Ananya! One open question before we wrap: do we need SOC-2 audit logging enabled on the staging endpoint or only production?
[03:26] Speaker 1: Good question — let's check with legal when Vikram is back on Monday. Alright, thanks team, catch you later!
"""

CASE2_HINGLISH = """[00:00] 1: Haan bhai, sab log join ho gaye? Aryan here. Kal subah 11 baje client demo hai, toh let's align quickly.
[00:16] 2: Hey Aryan, Meera here. Bhai kal deployment thoda atak gaya tha because LiteLLM fallback routing config outdated tha. I will update the LiteLLM fallback routing config and push the PR tonight so tomorrow's demo is smooth.
[00:45] 3: Nice Meera. Karthik speaking — Optics MCP pe desktop automation POC chal raha hai smoothly, latency is staying under 400 ms which hits our latency budget. Main aaj raat ko ek 3-minute Loom walkthrough record kar dunga customer ke liye.
[01:18] 1: Super helpful Karthik. Mera issue SAP desktop VM timeout ka hai — har 10 minute pe session drop ho raha hai. I will fix the SAP desktop VM timeout before tomorrow's 11 AM demo.
[01:45] 4: Hey guys, Siddharth here. Quick heads up — moving away from the managed vendor already saved us around 45,000 rupees per month on the cloud bill.
[02:05] 1: 45,000 rupees per month savings is solid yaar! Siddharth, kya tum Android SDK bhi touch karoge kal ke demo ke liye?
[02:18] 4: Nahi bhai, bilkul nahi. Main Android SDK bilkul touch nahi karunga until next sprint — kal ke demo mein sirf web aur desktop dikhana hai.
[02:36] 1: Theek hai, toh final karte hain: tomorrow's 11 AM demo covers only Web Studio and Desktop Optics MCP, no Android SDK. Open question: client ke firewall pe port 443 allowed hai ya whitelist chahiye? Meera, let's ask them on email if needed. Chalo, bye guys!
"""

CASE3_UNSTRUCTURED = """Okay quick brain dump after today's calls, please structure this cleanly. First, regarding the Q4 security audit review — I initially thought Arjun should own it, actually scratch that, ask Devika instead of Arjun because Arjun is overloaded on the Kubernetes upgrade. Devika will lead the security audit review and deliver the report by next Wednesday. Second, about the vendor contract budget — we discussed 12,000 dollars earlier, no wait, finance approved 15,000 USD total for the annual enterprise license, so record 15,000 USD not 12,000. Neha from procurement is sending over the renewal contract tomorrow afternoon. Third, the vendor onboarding call was on Tuesday at 2 PM, actually we moved it to Thursday at 4:30 PM IST so everyone can attend. Also personal reminder: catch up with Kabir for coffee on Friday evening in Indiranagar. Oh and one open question I still need to figure out — whether we should enable hardware passkeys for all GitHub org members or just admins. That's all for now."""

CASE4_DAILY_DIGEST = """# Dictations — chinmay — 2026-12-10

## 09:14:22 UTC · `cohere-transcribe-2.0-6bit` · en · 4.2s
Hey Rahul, I checked the staging pod logs and the kubectl pod eviction happened because memory limits were set to 512 MB. Bump it to 1 GB and redeploy.

## 11:02:10 UTC · `cohere-transcribe-2.0-6bit` · en · 3.1s
Reminder to pay the BESCOM electricity bill before the 15th of this month.

## 13:20:45 UTC · `cohere-transcribe-2.0-6bit` · en · 5.4s
Hey Tanvi, can you review the OpenAPI docs for the new webhook retry headers? I pushed the draft branch just now.

## 16:40:12 UTC · `cohere-transcribe-2.0-6bit` · en · 6.8s
Idea for the Mac mini server: add a dedicated local SLM summarizer endpoint so every meeting transcript automatically gets a structured sibling summary file pushed to GitHub.
"""


def build_long_meeting() -> str:
    """Build a realistic ~46,000-char (~11.5k tok) 45-minute multi-speaker engineering meeting with early/mid/late needles."""
    early = [
        "[00:00] 1: Hey everyone, thanks for hopping on the quarterly platform architecture review. Chinmay here. Let's do a quick roll call — Deepak, Sneha, Varun, Nisha are all here, and Gaurav said he'll join around minute 40 after his customer call.",
        "[00:45] 2: Hey, Deepak here. Ready to walk through the local inference memory profiling on the 16 GB Apple M4 Mac mini.",
        "[01:20] 3: Sneha here. I have the reverse proxy and Tailscale Funnel load test results ready.",
        "[01:55] 4: Varun here. Covering upload streaming, chunking, and error handling.",
        "[02:30] 5: Nisha here. I brought the security and compliance checklist from the Acme FinTech review.",
        "[03:15] 2: Alright, jumping into memory profiling. Deepak speaking. Right now our ASR model cohere-transcribe-2.0-6bit sits at 2.1 GB Physical Footprint, the dictation cleanup 0.8B model takes 274 MB, and Tailscale Funnel uses 19 MB. If we add a local summarizer LLM, KV cache precision matters a lot. I propose benchmarking both Q8_0 and F16 KV cache, and our hard decision today should be to keep steady-state combined AI RAM under 6 GB so macOS never swaps.",
        "[04:20] 1: Agreed, let's lock that decision in: steady-state combined AI memory on the M4 Mac mini stays under 6 GB, or we use llama-server idle sleep so heavier models drop back to zero RAM when unused.",
    ]

    # Realistic middle technical dialogue filler (~36,000 chars of genuine engineering discussion about audio pipelines,
    # quantization tradeoffs, CI pipelines, latency distributions, mobile UX, logging, and deployment reliability)
    filler_topics = [
        (
            "audio preprocessing and silence gating",
            "2",
            "3",
            "When users tap dictate in noisy rooms or Android sends a silent probe WAV, our RMS threshold of 0.002 and peak threshold of 0.01 catches digital silence reliably without clipping whispered speech at minus 15 dB. We also switched ffmpeg transcoding to strip video streams with dash vn so screen recordings upload cleanly without decoding H.264 frames.",
            "That makes total sense. In my tests with AirPods microphones and Bluetooth headsets, sample rates bounce between 16 kHz and 48 kHz, so resampling to 16 kHz mono PCM right before chunking keeps MLX memory completely predictable. We should keep logging only durations and character counts instead of raw text so the server remains strictly stateless.",
        ),
        (
            "quantization quality and evaluation methodology",
            "1",
            "2",
            "Looking at 4-bit Q4_K_M versus 5-bit Q5_K_M and 8-bit Q8_0 across 3B and 4B models, perplexity barely moves between Q5 and Q8 on English summaries, whereas aggressive 2-bit or 3-bit quants start dropping proper nouns and mangling Indian names or technical acronyms. That is why every candidate needs a ground-truth name recall check.",
            "Right, and hybrid linear-attention models like Qwen 3.5 and sliding-window models like Gemma 3 and Gemma 4 have dramatically smaller KV caches at 16k and 32k context compared to vanilla dense transformers. Measuring real vmmap Physical Footprint during a 14k-token prefill is way more honest than just reading the GGUF file size on disk.",
        ),
        (
            "deployment stability and LaunchAgent recovery",
            "3",
            "4",
            "After rebooting the office Mac mini, autoLoginUser brings up all user LaunchAgents automatically: tailscaled in userspace networking mode, llama-server bound to loopback 127.0.0.1, and the FastAPI uvicorn service. Because Tailscale key expiry is disabled, the static HTTPS hostname never rotates and Let's Encrypt renews transparently.",
            "One edge case we verified was concurrent requests while a long meeting is being transcribed. By acquiring the asyncio GPU lock per 30-second audio chunk rather than across the whole meeting, a 300 millisecond dictation request slips right in between two chunks with almost no perceived lag.",
        ),
        (
            "structured note formatting and sibling vault layout",
            "1",
            "5",
            "For long-term readability in GitHub, keeping the raw transcript untouched in one Markdown file and writing a sibling dot summary dot md file right beside it gives the best of both worlds. You can grep raw quotes when you need verbatim wording, or skim the sibling summary for decisions, named people, and owners in ten seconds.",
            "And using git sparse-checkout with filter blob none inside a short-lived temporary directory means the Mac mini only ever touches the exact daily file or meeting file being updated. Even after five years of daily dictations and thousands of meetings, each background push stays lightweight and leaves zero historical files on the Mac mini disk.",
        ),
        (
            "client ergonomics across macOS, Android, and iPhone",
            "4",
            "1",
            "On macOS, OpenWhispr Desktop already supports a dedicated self-hosted Note Formatting scope separate from Dictation Cleanup, so users can run the ultra-fast 0.8B editor on every dictation while routing meeting enhancement and note chat to the dedicated summarizer endpoint. On Android, Voice Keyboard works reliably with both transcription and post-processing endpoints.",
            "And for people who want to record calls directly from the terminal without installing virtual audio kernel extensions like BlackHole, the native macOS CoreAudio process tap captures Zoom, Teams, Google Meet, and browser audio cleanly alongside the microphone and mixes everything into compact 32 kbps Opus.",
        ),
        (
            "prompt engineering and anti-hallucination guardrails",
            "2",
            "5",
            "Small models around 2B to 4B parameters do surprisingly well on summarization when given an explicit schema with clear section headers and strict negative instructions. The biggest failure mode on small models is inventing action items from hypothetical suggestions or forgetting to strip internal chain-of-thought tags when thinking mode is left on.",
            "Yes, disabling verbose thinking tokens by default for structured summarization cuts latency by 3x to 5x while keeping output clean Markdown. We should still verify that every model handles Hinglish code-switching and mid-sentence self-corrections accurately without inventing owners for unassigned questions.",
        ),
    ]

    mid_lines = []
    minute = 5
    # Generate ~32 minutes of dense realistic dialogue (~37,000 chars)
    for round_idx in range(9):
        for topic, sp_a, sp_b, text_a, text_b in filler_topics:
            sec = (round_idx * 7) % 50
            mid_lines.append(
                f"[{minute:02d}:{sec:02d}] {sp_a}: Following up on {topic} (pass {round_idx + 1}): {text_a}"
            )
            mid_lines.append(
                f"[{minute:02d}:{(sec + 9) % 60:02d}] {sp_b}: Adding to that point on {topic}: {text_b}"
            )
            minute += 1
            if minute == 22:
                mid_lines.extend([
                    "[22:40] 3: Hold on everyone, Sneha here — jumping in with a real blocker I just caught in our load test. Our reverse proxy returned HTTP 413 Payload Too Large whenever an uploaded meeting recording exceeded 100 MB.",
                    "[23:05] 4: Varun here — I'll own that fix. I'll bump the meeting upload streaming limit to 250 MB and add streaming temp-file spooling so RAM stays flat, targeting completion by Friday.",
                    "[23:30] 1: Thanks Sneha for catching that and Varun for taking ownership.",
                ])
            if minute == 28:
                mid_lines.extend([
                    "[28:10] 5: Nisha here with the security update from Acme FinTech. Their compliance team requires 90 days of audit log retention for enterprise customers. They also asked whether we want to store raw meeting transcripts in an AWS S3 bucket.",
                    "[28:45] 1: Let's be super explicit here: we reject storing transcripts in AWS S3 because we want zero cloud storage lock-in and zero extra cloud bills. Our firm decision is to keep using the private GitHub repository with a single-repo write deploy key.",
                    "[29:15] 5: Crystal clear — private GitHub deploy-key vault approved, AWS S3 transcript storage rejected. One open question from Acme FinTech: do they need per-tenant encryption keys on top of GitHub private repo access? Let's follow up next week.",
                ])
            if minute >= 41:
                break
        if minute >= 41:
            break

    late = [
        "[43:10] 6: Hey folks, sorry I'm late — Gaurav here, just wrapped my customer call. Did I miss anything for the Slack bot integration?",
        "[43:30] 1: Welcome Gaurav! Everything is on track. Once we ship the dedicated /v1/summaries endpoint on the Mac mini, we want the internal Slack bot to post meeting summaries automatically.",
        "[43:50] 6: Awesome, I'll take ownership of integrating the /v1/summaries endpoint into the internal Slack bot by next Tuesday.",
        "[44:15] 1: Perfect. And I, Chinmay, will publish the OpenAI-compatible /v1/summarizer/v1 API documentation tonight so everyone can wire up OpenWhispr or custom scripts.",
        "[44:45] 2: Awesome session everyone, thanks!",
    ]
    return "\n".join(early + mid_lines + late)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    long_mtg = build_long_meeting()

    cases = [
        {
            "id": "case1_eng_standup",
            "kind": "meeting",
            "title": "Engineering Sprint Standup",
            "text": CASE1_STANDUP,
            "expected_people": ["Chinmay", "Priya", "Rohan", "Ananya", "Vikram"],
            "expected_facts": ["PostgreSQL", "Thursday", "Redis", "300", "60", "Friday", "Tailscale", "Wednesday", "Figma", "Q1", "cohere-transcribe-2.0-6bit"],
            "expected_actions": [
                {"owner": "Priya", "keywords": ["PostgreSQL", "pool", "staging"], "deadline": "Thursday"},
                {"owner": "Rohan", "keywords": ["Redis", "TTL", "60"], "deadline": "Friday"},
                {"owner": "Chinmay", "keywords": ["Tailscale", "deploy key", "vault"], "deadline": "Wednesday"},
                {"owner": "Ananya", "keywords": ["Figma", "handoff", "Priya"], "deadline": "tomorrow"},
            ],
            "negative_traps": [
                {"name": "aws_lambda_not_approved", "forbidden_in_decisions_or_actions": ["migrate to aws lambda", "approved aws lambda", "move asr to aws lambda"], "must_not_assign_to": None},
                {"name": "vikram_on_pto", "expected_context": ["Vikram", "PTO"]},
            ],
        },
        {
            "id": "case2_hinglish_product",
            "kind": "meeting",
            "title": "Pre-Demo Product Sync (Hinglish)",
            "text": CASE2_HINGLISH,
            "expected_people": ["Aryan", "Meera", "Karthik", "Siddharth"],
            "expected_facts": ["LiteLLM", "Optics", "400", "Loom", "SAP", "11", "45,000", "443"],
            "expected_actions": [
                {"owner": "Meera", "keywords": ["LiteLLM", "routing", "PR"], "deadline": "tonight"},
                {"owner": "Karthik", "keywords": ["Loom", "walkthrough"], "deadline": "tonight"},
                {"owner": "Aryan", "keywords": ["SAP", "timeout", "VM"], "deadline": "11"},
            ],
            "negative_traps": [
                {"name": "siddharth_no_android_sdk", "forbidden_in_actions": ["Siddharth", "Android SDK"]},
            ],
        },
        {
            "id": "case3_unstructured_dump",
            "kind": "notes",
            "title": "Unstructured Voice Brain Dump",
            "text": CASE3_UNSTRUCTURED,
            "expected_people": ["Devika", "Arjun", "Neha", "Kabir"],
            "expected_facts": ["15,000", "Thursday", "4:30", "Indiranagar", "passkey"],
            "expected_actions": [
                {"owner": "Devika", "keywords": ["security audit", "audit"], "deadline": "Wednesday"},
                {"owner": "Neha", "keywords": ["renewal", "contract"], "deadline": "tomorrow"},
                {"owner": "Kabir", "keywords": ["coffee"], "deadline": "Friday"},
            ],
            "negative_traps": [
                {"name": "arjun_not_audit_owner", "forbidden_in_actions": ["Arjun", "security audit"]},
                {"name": "budget_15k_not_12k", "must_contain": "15,000"},
            ],
        },
        {
            "id": "case4_daily_digest",
            "kind": "daily",
            "title": "Daily Dictations 2026-12-10",
            "text": CASE4_DAILY_DIGEST,
            "expected_people": ["Rahul", "Tanvi"],
            "expected_facts": ["kubectl", "512", "1 GB", "BESCOM", "15th", "OpenAPI", "webhook", "summarizer"],
            "expected_actions": [
                {"owner": "Rahul", "keywords": ["1 GB", "memory", "redeploy"], "deadline": ""},
                {"owner": "Tanvi", "keywords": ["OpenAPI", "webhook", "review"], "deadline": ""},
            ],
            "negative_traps": [],
        },
        {
            "id": "case5_long_meeting_11k",
            "kind": "meeting",
            "title": "Quarterly Platform Architecture Review",
            "text": long_mtg,
            "expected_people": ["Chinmay", "Deepak", "Sneha", "Varun", "Nisha", "Gaurav"],
            "expected_facts": ["6 GB", "Q8_0", "413", "250 MB", "Acme FinTech", "90 days", "GitHub", "/v1/summaries", "/v1/summarizer/v1"],
            "expected_actions": [
                {"owner": "Varun", "keywords": ["250 MB", "upload", "413"], "deadline": "Friday"},
                {"owner": "Gaurav", "keywords": ["Slack", "/v1/summaries"], "deadline": "Tuesday"},
                {"owner": "Chinmay", "keywords": ["/v1/summarizer/v1", "doc"], "deadline": "tonight"},
            ],
            "negative_traps": [
                {"name": "s3_rejected", "forbidden_in_decisions_or_actions": ["approved aws s3", "store transcripts in aws s3", "use aws s3 for transcripts"]},
            ],
        },
    ]

    # Optionally include local real meetings from OpenWhispr SQLite via OPENWHISPR_BENCH_MEETING_IDS="3,5"
    local_ids = [int(x) for x in os.environ.get("OPENWHISPR_BENCH_MEETING_IDS", "").split(",") if x.strip().isdigit()]
    if local_ids and OW_DB.exists():
        con = sqlite3.connect(f"file:{OW_DB}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        for idx, mid in enumerate(local_ids, start=1):
            row = con.execute("SELECT title, transcript FROM notes WHERE id = ?", (mid,)).fetchone()
            if row and row["transcript"]:
                cases.append({
                    "id": f"case6_{idx}_local_meeting",
                    "kind": "real_meeting",
                    "title": row["title"],
                    "text": row["transcript"],
                    "expected_people": [],
                    "expected_facts": [],
                    "expected_actions": [],
                    "negative_traps": [],
                })
        con.close()

    out_file = OUT_DIR / "dataset.json"
    out_file.write_text(json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(cases)} benchmark cases to {out_file}:")
    for c in cases:
        n = len(c["text"])
        print(f"  {c['id']:26s} | {n:6,d} chars (~{n//4:5,d} tok) | people={len(c['expected_people'])} facts={len(c['expected_facts'])} actions={len(c['expected_actions'])}")


if __name__ == "__main__":
    main()
