# OpenWhispr Mac Mini — Self-Hosted Dictation, Meeting Transcription, Summarizer & Audio Archival Stack

A complete, zero-subscription, privacy-first **Wispr Flow + Hex replacement** running on a **16 GB Apple M4 Mac mini** and exposed globally over permanent HTTPS via **Tailscale Funnel** — with empirical benchmarks across **40 local ML models** (21 ASR + 3 Dictation Cleanup + 16 Summarizers), stateless private GitHub archival (`.md` + `.summary.md` + 24 kbps Opus `.ogg`), and a 226 KB native macOS Swift menu-bar meeting recorder (`OWMeetingBar.app`).

---

## Why This Exists

Cloud voice dictation and meeting apps (Wispr Flow, Hex, Granola, etc.) either charge recurring subscriptions, lock transcripts behind paywalls, drain laptop batteries running local models on thin clients, or scatter data across proprietary silos.

This project offloads **100% of inference** onto a dedicated **16 GB Apple M4 Mac mini** while keeping the Mac mini **completely stateless on disk**:

- **Live Dictation (~0.6s E2E):** Spoken audio → MLX ASR (`cohere-transcribe-2.0-6bit`, 319 ms) → Metal LLM cleanup (`openwhispr-text-edit-0.8b-Q8_0`, 306 ms) → pasted into any app on macOS, Windows, Linux, Android, or iOS.
- **Automatic Hindi & Muffled-Mic Support (0 GB idle RAM):** Sending `language=hi` dynamically swaps the single MLX GPU slot to `qwen3-asr-1.7b-6bit` (`1.7–4.7%` Hindi Devanagari WER, `0.0%` muffled WER, `9/9` custom dictionary) and swaps back cleanly.
- **Dedicated Local Summarizer Endpoint (`gemma-4-e4b-it-q4`):** OpenAI-compatible (`/v1/summarizer/v1`) and structured (`/v1/summaries`) endpoints usable from OpenWhispr Desktop, CLI, or any script/app on any machine — auto-sleeping after 5 min idle (`359 MB` idle PhysFP).
- **Stateless GitHub Vault Archival (Transcript + Summary + Audio):** Every dictation and meeting asynchronously pushes **Markdown transcript (`.md`) + structured sibling summary (`.summary.md`) + 16 kHz mono 24 kbps Opus audio (`.ogg`)** into a private GitHub repository segregated by per-account API keys (`accounts/<account>/...`) via a single-repo SSH Deploy Key. Zero transcripts or audio ever remain on the Mac mini.
- **Zero-ML MacBook Meeting Recorder (`OWMeetingBar.app`):** Native 226 KB Swift menu-bar app toggled by **double-tapping Right Option (`⌥⌥`)** — captures macOS system audio via CoreAudio Process Tap (`ow-audio-tap`, zero virtual drivers) + default mic, compresses to 24 kbps Opus, retains locally in `~/.cache/ow-meetings/` until HTTP 200, then inserts into OpenWhispr Desktop's Notes tab and cleans up.

---

## Architecture

```mermaid
flowchart LR
    MB["MacBook Pro\nOpenWhispr Desktop v1.12.5\n+ OWMeetingBar.app (⌥⌥)"] -->|HTTPS + Account Key| TS["Tailscale Funnel\nPermanent TLS Edge\n(No VPN on clients)"]
    DEV["Android Voice Keyboard\niOS / Other Macs / CLI / SDK"] -->|HTTPS + Account Key| TS
    TS -->|"127.0.0.1:8765\n(~24 MB PhysFP)"| API["openwhispr_server (FastAPI)\nMulti-Account Auth + Rate Limit\n+ Silence Gate + Opus 24k Encoder"]
    API -->|"Single-Slot MLX GPU\n~2.1 GB PhysFP"| ASR["Default: cohere-transcribe-2.0-6bit\nAuto Hindi: qwen3-asr-1.7b-6bit\nLow-RAM: cohere-transcribe-2.0-nano-6bit"]
    API -->|"127.0.0.1:8766\n~294 MB PhysFP"| CLN["llama-server (Metal)\nopenwhispr-text-edit-0.8b-Q8_0"]
    API -->|"127.0.0.1:8767\n359 MB idle / 996 MB peak\n--sleep-idle-seconds 300"| SUM["llama-server (Metal)\ngemma-4-E4B-it-Q4_K_M\n(24k ctx, Q8_0 KV)"]
    API -.->|"Async Sparse Push (0 ms latency)\nSingle-Repo SSH Deploy Key\nEphemeral Temp Files Deleted"| GH["Private GitHub Vault\naccounts/<acct>/\n.md + .summary.md + .ogg"]
```

---

## Benchmark Winners (40 Models Tested on 16 GB M4 Mac Mini)

Full methodology, per-category breakdowns, stress tests, memory mechanics (`mmap` vs macOS `vmmap` Physical Footprint), and raw JSON metrics are documented in **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** and stored under [`benchmarks/`](benchmarks/).

| Component | Models Tested | Selected Production Winner | Key Empirical Metrics | True Idle / Peak PhysFP |
| :--- | :---: | :--- | :--- | ---: |
| **Default ASR (EN + Hinglish)** | 21 | **`cohere-transcribe-2.0-6bit`** | **6.29% EN WER** (lossless vs 4.3 GB BF16), **4.3% tech jargon**, **9.0% Hinglish**, `0/2` hallucinations, **319 ms** (`28.3×` RT) | 2,150 MB |
| **Auto Hindi / Muffled ASR** | 10 stress runs | **`qwen3-asr-1.7b-6bit`** *(auto-swap)* | **0.0% muffled WER**, **3.1% quiet+fan**, **1.7–4.7% pure Hindi Devanagari**, **9/9 custom dict**, **2.78% avg WER** w/ cleanup | 0 MB idle / 2,355 MB active |
| **Ultra-Low-RAM ASR Option** | 21 | `cohere-transcribe-2.0-nano-6bit` | **7.15% EN WER**, **109 ms** (`79.0×` RT), `24/26` hard keywords w/ cleanup | 0 MB idle / 721 MB active |
| **Dictation Cleanup LLM** | 3 | **`openwhispr-text-edit-0.8b-v1-Q8_0`** | **6/6** suite (self-corrections, lists, prompt-injection guard, custom dict), **306 ms** median | 294 MB |
| **Meeting & Notes Summarizer** | 16 | **`gemma-4-e4b-it-q4`** *(runner-up: `gemma-4-e2b-q4`)* | **95.3/100** (100% People/Traps/Struct), zero speaker-role mix-ups, **4.2× less KV RAM** than Qwen3-4B, **12s** daily / **79s** 1-hr call | 359 MB idle / 996 MB peak *(+4.98 GB mmap)* |
| **Audio Archival Codec** | — | **16 kHz mono 24 kbps Opus (`.ogg`)** | **43–44× compression** vs 16 kHz WAV (480 MB 62.5m call → **11.02 MB**; 68 MB 8.9m call → **1.55 MB**); <= 45 MB GitHub guard | 0 MB on disk (ephemeral) |
| **Combined 4-Service Stack** | — | `api` + `cleanup` + `summarizer` + `tailscaled` | **~2.78 GB steady-state idle PhysFP** (`60–65%` RAM free on 16 GB M4), **0 swap growth**, **3s** LaunchAgent restart recovery | ~2.78 GB idle |

### Key Technical Findings Worth Remembering

1. **6-bit MLX quantization on Cohere Transcribe 2.0 is mathematically lossless:** `6-bit`, `8-bit`, and `BF16` produced **identical** `6.29%` EN WER, `4.01%` CER, `84.9%` tech keyword recall, and `9.03%` Hinglish WER while cutting unified memory in half (`2.15 GB` vs `4.30 GB`) and running faster (`319 ms` vs `365 ms`).
2. **Silence pre-gating is mandatory for hotword-enabled ASR:** `qwen3-asr-1.7b` echoed custom-dictionary hotwords on digital silence (`2/2` traps). A calibrated RMS/peak pre-gate (`rms < 0.002 && peak < 0.01`, ~10× below quiet `-15 dB` speech) eliminated hallucinations completely with `<1 ms` overhead.
3. **Architecture dominates KV-cache RAM at 14.4k tokens:** On a real 57 KB (~14.4k token) 1-hour meeting, dense 4B models (`qwen3-4b-2507-q4`, `phi4-mini-q4`) ballooned to **3.5–4.2 GB dirty PhysFP** (KV + Metal scratch), whereas **Gemma 4's KV-cache sharing + sliding window** kept dirty PhysFP to **516 MB (`E2B`)** and **996 MB (`E4B`)** while running **2–4.6× faster** (`34.5s` / `79s` vs `158.5s`).
4. **Qualitative audits catch what regex benchmarks miss:** On synthetic + regex scoring, `gemma4-e2b-q4` (`96.9/100`) edged `gemma4-e4b-q4` (`95.3/100`), while `qwen3.5-9b-q4` tied at `96.9/100`. Reading actual 50–57 KB meeting outputs revealed that `qwen3.5` leaked anonymous transcript speaker labels (`Them`) into `## People Mentioned` and `gemma4-e2b` swapped interviewer/candidate attribution — whereas **`gemma4-e4b-q4`** nailed role attribution, zero label leaks, and 100% Markdown structure across all 7 cases.
5. **macOS `vmmap -summary` Physical Footprint ≠ RSS ≠ `mmap`:** Always report `GGUF file size (evictable mmap)` alongside `vmmap Physical Footprint (non-evictable KV + Metal scratch)` when budgeting Apple Silicon unified memory, and pair `llama-server` with `--sleep-idle-seconds 300` so heavier summarizers drop to ~350 MB when idle.

---

## Live API Surface

| Endpoint | Purpose |
| :--- | :--- |
| `GET /health` | Unauthenticated liveness probe (`{"status":"ok"}`) |
| `GET /v1/whoami` | Returns `{"account": "<account>"}` for the presented API key |
| `GET /v1/models` | Lists available ASR, cleanup, and summarizer model IDs |
| `POST /v1/audio/transcriptions` | OpenAI-compatible dictation ASR + async vault push (`.md` + `.summary.md` + `audio/YYYY-MM-DD/HHMMSS.ogg`) |
| `POST /v1/meetings/transcribe` | Chunked pause-aligned meeting ASR (up to `250 MB`) + async vault push (`meetings/<slug>.{md,summary.md,ogg}`) |
| `POST /v1/chat/completions` | Dictation cleanup (`openwhispr-text-edit-0.8b`) or summarizer (routed by `model` ID); SSE streaming supported |
| `POST /v1/summaries` *(alias `/v1/summarize`)* | Structured Markdown summary + extracted `people[]` array + optional `save_to_vault: true` |
| `GET /v1/summarizer/v1/models` & `POST /v1/summarizer/v1/chat/completions` | Dedicated OpenAI-compatible summarizer endpoint for OpenWhispr Note Formatting / Chat Intelligence & any OpenAI SDK |

---

## Repository Structure

```text
├── README.md                           # Overview, architecture, benchmark summary
├── docs/
│   ├── BENCHMARKS.md                   # Complete 40-model benchmark report & deep-dive findings
│   ├── ARCHITECTURE.md                 # Design decisions, locking, sparse git sink, Opus archival, OWMeetingBar
│   └── SETUP.md                        # Step-by-step Mac mini, Desktop, OWMeetingBar, Android, iOS & API guide
├── server/                             # FastAPI OpenAI-compatible server + 36 behavior tests
│   ├── pyproject.toml
│   ├── openwhispr_server/              # app.py, audio.py, auth.py, backends.py, cli.py, sink.py, summarizer.py
│   └── tests/                          # pytest + crapper (< 10) + dryer (0 duplicates) verified
├── client/
│   ├── OWMeetingBar/                   # Native Swift menu-bar recorder (double-tap Right ⌥) + Swift unit tests
│   ├── mac_audio_tap.swift             # macOS 14.2+ CoreAudio Process Tap helper (zero virtual drivers)
│   ├── ow_meeting.py                   # CLI meeting recorder, uploader & summarizer
│   ├── configure_openwhispr_mac.py     # Native Electron IPC configurator for OpenWhispr Desktop
│   ├── migrate_history.py              # Wispr Flow / Hex SQLite migration utility
│   ├── seed_github_vault.py            # Bulk vault export helper
│   └── update-endpoint.sh              # Helper to refresh OpenWhispr Desktop endpoint
├── deploy/
│   ├── secrets.env.example             # Documented environment variable template
│   ├── launchagents/                   # Reboot-persistent LaunchAgent .plist templates (4 services)
│   ├── run_api.sh / run_cleanup.sh / run_summarizer.sh / run_tailscaled.sh
│   ├── add-account.sh                  # Mint / list / revoke per-account API keys
│   ├── switch-model.sh                 # Swap hot default ASR model
│   └── status.sh                       # Live LaunchAgents, Funnel, health & vmmap unified memory report
└── benchmarks/
    ├── asr/                            # Synthetic TTS dataset generator, 21-model ASR + stress + cleanup harnesses & raw JSONs
    └── summarizer/                     # 16-model summarizer harness, synthetic dataset (cases 1-5), full numeric results.jsonl & synthetic outputs
```

---

## Quick Verification (Run Tests Locally)

```bash
# 1. Server behavior tests (36 tests — real ffmpeg Opus encoding, silence gate, bare git sparse-checkout, auth, summarizer)
cd server
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
pytest -v

# 2. OWMeetingBar Right Option double-tap state machine tests (macOS Swift)
swiftc -O client/OWMeetingBar/DoubleTapDetector.swift client/OWMeetingBar/test_double_tap.swift -o /tmp/ow_dt_test && /tmp/ow_dt_test
```

See **[`docs/SETUP.md`](docs/SETUP.md)** for full Mac mini deployment and multi-device configuration instructions.

## License

MIT — see [`LICENSE`](LICENSE).
