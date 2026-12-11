# System Architecture & Engineering Decisions

## 1. Concurrency & Latency Isolation

A core constraint on a single 16 GB Apple M4 Mac mini is preventing a 60–80 second meeting summarization from stalling 300 ms live dictations.

- **Two independent asyncio locks in `server/openwhispr_server/app.py`:**
  - `gpu_lock` serializes MLX ASR (`/v1/audio/transcriptions`, per-chunk `/v1/meetings/transcribe`) and fast dictation cleanup (`/v1/chat/completions`).
  - `summarizer_lock` independently serializes calls to the dedicated `:8767` `llama-server` summarizer (`/v1/summaries`, `/v1/summarizer/v1/chat/completions`, and background GitHub vault sibling summarization).
- **Per-chunk locking for meetings:** `POST /v1/meetings/transcribe` slices long audio into pause-aligned 30-second chunks (`split_wav_chunks`) and acquires `gpu_lock` **per chunk**, so live dictations interleave smoothly within <1 second even while a 1-hour meeting is transcribing.

## 2. Single-Slot MLX ASR Swapping

Holding both `cohere-transcribe-2.0-6bit` (`2.15 GB`) and `qwen3-asr-1.7b-6bit` (`2.35 GB`) hot simultaneously wastes 2.35 GB for occasional Hindi or muffled-mic requests.

- `SingleSlotMlxAsrBackend` keeps only **one** MLX ASR model resident in unified memory (`OPENWHISPR_ASR_MODEL_ID`, default `cohere-transcribe-2.0-6bit`).
- When a request specifies `language=hi` (or explicitly requests `qwen3-asr-1.7b-6bit`), it unloads the active model, clears the MLX Metal cache (`mx.clear_cache()`), loads `qwen3-asr-1.7b-6bit`, runs inference, and swaps back cleanly on the next English request.

## 3. Calibrated Digital Silence Pre-Gate

- Before invoking ASR, `analyze_wav_silence` measures `duration`, `rms`, and `peak` on the 16 kHz mono PCM WAV.
- Clips with `duration < 0.08s` or (`rms < 0.002` and `peak < 0.01`) short-circuit immediately with HTTP 200 `{"text": ""}` without invoking the GPU or archiving audio.
- This sits ~10× below quiet `-15 dB` speech (preserving whisper-quiet dictation) while completely eliminating Whisper / Qwen3-ASR silence hallucinations and answering Android `Voice Keyboard`'s silent key-verification probe in `<10 ms`.

## 4. Stateless Private GitHub Vault Sink (`.md` + `.summary.md` + `.ogg`)

The Mac mini intentionally stores **zero** transcript history, **zero** audio history, and **zero** full-account GitHub OAuth tokens:

1. **Coalescing Queue (`AsyncTranscriptSink`):**
   - `POST /v1/audio/transcriptions` enqueues a `TranscriptEntry` with a 5-second coalesce window plus an ephemeral 24 kbps Opus `.ogg` temp file (`encode_wav_to_opus_file`, guarded at `<= 45 MiB`).
   - When OpenWhispr sends the follow-up `POST /v1/chat/completions` cleanup request ~500 ms later with `<transcript>...</transcript>`, `record_cleanup` attaches `cleaned_text` to the pending entry and sets its flush deadline to `0.0` (immediate flush).
   - Meetings (`MeetingEntry`) and standalone notes (`NoteEntry`) flush immediately.
2. **Sparse-Checkout Stateless Push (`GitHubDeployKeyFlusher`):**
   - Clones only touched paths into a `tempfile.TemporaryDirectory` using `git clone --depth=1 --sparse --filter=blob:none` with a **single-repo SSH Deploy Key** (`IdentitiesOnly=yes`).
   - Pre-computes exact target paths (`.md`, `.summary.md`, and new `.ogg` audio files) and passes them to `git sparse-checkout set --no-cone`, ensuring historical `.ogg` blobs are **never** downloaded during future pushes.
   - Generates sibling `.summary.md` via the local summarizer (non-fatal on error so raw transcripts never fail to persist), commits atomically, pushes with pull-rebase retry, and deletes both the temp clone directory and all ephemeral `.ogg` files inside `finally:` blocks (including on push error or queue eviction).
3. **Vault Directory Layout:**
   ```text
   accounts/<account>/
   ├── YYYY-MM-DD.md                         # Daily dictations linking ./audio/YYYY-MM-DD/HHMMSS.ogg
   ├── YYYY-MM-DD.summary.md                 # Structured daily sibling summary
   ├── audio/YYYY-MM-DD/HHMMSS.ogg           # 16 kHz mono 24 kbps Opus clip (ASR fine-tuning archive)
   ├── meetings/YYYY-MM-DD-HHMM-<slug>.md    # Timestamped meeting transcript linking sibling .ogg
   ├── meetings/YYYY-MM-DD-HHMM-<slug>.summary.md
   ├── meetings/YYYY-MM-DD-HHMM-<slug>.ogg   # <= 45 MiB 24 kbps Opus audio
   └── notes/YYYY-MM-DD-HHMM-<slug>.{md,summary.md}
   ```

## 5. Long-Context Safety (24k Single-Pass + Auto Map-Reduce)

- `gemma-4-e4b-it-q4` runs with `-c 24576 -fa on -ctk q8_0 -ctv q8_0 --sleep-idle-seconds 300`, comfortably covering 1-hour meetings (~58 KB / ~14.4k tokens) in a **single pass**.
- If a multi-hour meeting exceeds `64,000` characters (~16k tokens), `OpenAiProxySummarizerBackend.summarize` automatically splits on paragraph boundaries (`split_text_for_summary`), summarizes each chunk, and runs a final synthesis pass — preventing context-window truncation.

## 6. `OWMeetingBar.app` (Zero-ML Native MacBook Meeting Recorder)

OpenWhispr Desktop `v1.12.5` blocks self-hosted HTTP endpoints for live meeting recording (`unsupportedSelfHosted`), whereas its Note Formatting and Chat Intelligence scopes natively support self-hosted endpoints.

To eliminate heavy local recording apps (Hex, Wispr Flow) on the MacBook:

- **`client/mac_audio_tap.swift` (`ow-audio-tap`):** Uses macOS 14.2+ `AudioHardwareCreateProcessTap` (`CATapDescription(stereoGlobalTapButExcludeProcesses: [])`) + private aggregate device to capture system audio with **zero virtual audio drivers** (no BlackHole/Loopback).
- **`client/OWMeetingBar/`:** 226 KB Swift AppKit menu-bar agent (`LSUIElement=true`, auto-start LaunchAgent) combining:
  - `RightOptionDoubleTapDetector`: pure, unit-tested state machine matching clean double-taps of Right Option (`keyCode 61`), canceling on any other key/modifier or hold `> 0.35s` to avoid conflicts with OpenWhispr's dictation key and normal Option shortcuts.
  - `MeetingPipeline`: captures system audio (`ow-audio-tap`) + system default mic (`ffmpeg -f avfoundation -i :default`), mixes to 16 kHz mono 24 kbps Opus in `~/.cache/ow-meetings/<stamp>.ogg` with a `.json` title sidecar, immediately deletes raw `.wav` files, and invokes `ow-meeting upload --delete-on-success --json`.
  - **Cache-until-200 guarantee:** Local `.ogg` + `.json` files are deleted **only** after the Mac mini returns HTTP 200 and `ow-meeting` inserts the note into OpenWhispr Desktop's SQLite `notes` table. Offline/failed uploads remain cached with a menu-bar **Retry Pending Upload** action.

## 7. Permanent Free HTTPS Edge & Reboot Persistence

- **Tailscale Funnel** (`com.openwhispr.tailscaled` in userspace mode) terminates auto-renewed Let's Encrypt TLS on a permanent static hostname (`https://<node>.ts.net`) and proxies `/` → `http://127.0.0.1:8765`, requiring **zero VPN software** on Android, iOS, or other client machines.
- Disabling Tailscale key expiry + enabling macOS `autoLoginUser` starts all 4 LaunchAgents (`tailscaled`, `cleanup`, `summarizer`, `api`) automatically on reboot with zero manual intervention.
