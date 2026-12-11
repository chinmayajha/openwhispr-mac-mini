# Comprehensive Benchmark Report — 40 Local AI Models on 16 GB Apple M4 Mac Mini

Every model decision in this stack was backed by reproducible, sequential, single-slot empirical benchmarks on an **Apple M4 Mac mini (10-core CPU/GPU, 16 GB Unified Memory, macOS)**. All raw JSON metrics and synthetic benchmark suites are committed under [`benchmarks/`](../benchmarks/).

---

## 1. Measurement Methodology (Important on Apple Silicon)

1. **True Unified Memory (`vmmap -summary` Physical Footprint):**
   - Standard POSIX `RSS` dramatically misreports MLX and `llama.cpp` memory on Apple Silicon because Metal GPU buffers and file-backed `mmap` pages are accounted differently.
   - All runs measured macOS **`vmmap -summary` Physical Footprint** (the exact number shown in Activity Monitor — non-evictable CPU + Metal GPU unified RAM) alongside `mlx.core.get_active_memory()` for MLX models and GGUF file size for `llama-server`.
   - For `llama-server` (`mmap` enabled by default):
     - **`GGUF Size`** = file-backed evictable weights on disk / page cache.
     - **`Peak PhysFP`** = dirty, non-evictable RAM (KV cache + Metal compute scratch buffers).
     - **`Est. Active`** = `GGUF Size + Peak PhysFP` (upper bound when all weights are resident in RAM).
2. **Sequential 1-at-a-Time Isolation & Zero Disk Bloat:**
   - Every model ran in its own isolated server/process, was measured at idle and peak, and temporary `.gguf` weights were deleted immediately after scoring (`250+ GiB` free disk maintained throughout, **zero swap growth** — `vm.swapusage` stayed flat at `457 MB` across the entire 2-hour 16-model summarizer sweep).

---

## 2. Suite 1 — 21-Model Speech-to-Text (ASR) Benchmark

- **Dataset:** 35 synthetic multi-accent clips (**339.2 seconds** total) generated with neural voices (`en-IN-PrabhatNeural`, `en-IN-NeerjaNeural`, `en-US-AndrewNeural`, `en-US-AriaNeural`, `en-GB-RyanNeural`) spanning 11 categories: conversational dictation, Indian English, software/AI tech jargon (`FastAPI`, `Nginx`, `kubectl`, `PostgreSQL`, `Tailscale`, `OpenWhispr`), numbers/currency/dates, +35% fast speech, office pink noise, phone-mic bandpass, disfluent dictation, Romanized Hinglish, 68-second continuous long-form, short commands, and 2 silence/ambient-noise hallucination traps.
- **Raw results:** [`benchmarks/asr/results/results/`](../benchmarks/asr/results/results/)

### 2.1 Full 21-Model ASR Leaderboard

| Rank | Model | EN Norm WER | EN Raw WER | EN CER | Tech KW Recall | Hinglish (Latin) | Silence Halluc. | Median Latency | P95 Latency | Speed | MLX Active | **True RAM (PhysFP)** |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **1** | **`cohere-transcribe-2.0-6bit` (Default Winner)** | **6.29%** | **12.63%** | **4.01%** | **84.9%** | **9.03%** | **0/2** | **318.9 ms** | **388.6 ms** | **28.3×** | **2,010 MB** | **2,150 MB** |
| 2 | `cohere-transcribe-2.0-8bit` | 6.29% | 12.63% | 4.01% | 84.9% | 9.03% | 0/2 | 321.2 ms | 404.7 ms | 27.5× | 2,460 MB | 2,560 MB |
| 3 | `cohere-transcribe-2.0-bf16` | 6.29% | 12.63% | 4.01% | 84.9% | 9.03% | 0/2 | 364.6 ms | 479.2 ms | 23.7× | 4,137 MB | 4,301 MB |
| 4 | `cohere-transcribe-2.0-8bit-clean`\* | 6.89% | 13.60% | 4.41% | 84.9% | 9.03% | 0/2 | 321.1 ms | 400.6 ms | 27.7× | 2,460 MB | 2,662 MB |
| **5** | **`cohere-transcribe-2.0-nano-6bit` (Low-RAM Pick)** | **7.15%** | **13.64%** | **4.17%** | **83.6%** | **17.71%** | **0/2** | **109.0 ms** | **143.7 ms** | **79.0×** | **449 MB** | **721 MB** |
| 6 | `cohere-transcribe-2.0-nano-8bit` | 7.15% | 13.66% | 4.17% | 83.6% | 17.71% | 0/2 | 113.3 ms | 149.9 ms | 74.6× | 544 MB | 910 MB |
| **7** | **`qwen3-asr-1.7b-6bit` (+hotwords, Hindi Pick)** | **7.44%** | **15.07%** | — | **87.7%** | *(Devanagari)* | 2/2\*\* | 743.1 ms | — | 11.0× | 1,945 MB | **2,355 MB** |
| 8 | `qwen3-asr-1.7b-8bit` (+hotwords) | 7.65% | 15.71% | — | 84.9% | *(Devanagari)* | 2/2\*\* | 851.3 ms | — | 9.3× | 2,355 MB | 2,765 MB |
| 9 | `qwen3-asr-1.7b-8bit` (no hotwords) | 7.93% | 15.96% | 4.57% | 82.2% | *(Devanagari)* | 0/2 | 861.5 ms | 1,801.7 ms | 9.8× | ~2,355 MB | ~2,765 MB |
| 10 | `whisper-large-v3` (FP16) | 8.14% | 17.16% | 4.85% | 84.9% | *(Devanagari)* | 2/2 | 2,611.4 ms | 3,005.6 ms | 3.5× | 2,945 MB | 4,198 MB |
| 11 | `qwen3-asr-1.7b-4bit` | 8.26% | 15.56% | 4.36% | 79.5% | *(Devanagari)* | 1/2 | 569.7 ms | 1,093.0 ms | 14.7× | 1,535 MB | 1,946 MB |
| 12 | `parakeet-tdt-0.6b-v3` | 8.79% | 14.94% | 4.62% | 79.5% | 32.29% | 0/2 | 295.8 ms | 360.3 ms | 30.1× | 1,236 MB | 1,536 MB |
| 13 | `granite-speech-4.1-2b-nar` | 8.91% | 26.41% | 5.55% | 75.3% | 53.12% | 0/2 | 351.7 ms | 470.6 ms | 25.8× | 4,303 MB | 4,608 MB |
| 14 | `whisper-large-v3-turbo` (FP16) | 8.92% | 15.41% | 4.71% | 83.6% | *(Devanagari)* | 2/2 | 1,758.5 ms | 1,836.3 ms | 5.3× | 1,543 MB | 2,765 MB |
| 15 | `whisper-large-v3-turbo-4bit` | 8.93% | 14.98% | 4.65% | 79.5% | *(Devanagari)* | 2/2 | 1,711.2 ms | 1,746.9 ms | 5.4× | 452 MB | 948 MB |
| 16 | `phonon-2.5` (156 MB, Fermion) | 9.39% | 16.49% | 4.29% | 74.0% | 50.00% | 0/2 | 123.8 ms | 157.7 ms | 71.8× | — | 1,126 MB |
| 17 | `phonon-2.5-en` (156 MB, Fermion) | 9.64% | 16.88% | 4.31% | 71.2% | 41.32% | 0/2 | 110.6 ms | 148.0 ms | 78.7× | — | ~1,100 MB |
| 18 | `parakeet-tdt-0.6b-v2` | 11.92% | 18.03% | 7.11% | 71.2% | 37.84% | 0/2 | 276.2 ms | 339.2 ms | 32.3× | — | ~1,500 MB |
| 19 | `qwen3-asr-0.6b-8bit` | 12.20% | 20.60% | 7.77% | 65.8% | *(Devanagari)* | 0/2 | 361.1 ms | 550.6 ms | 24.0× | — | ~2,200 MB |
| 20 | `phonon-2` (164 MB, 2.1-bit QAT) | 13.46% | 21.26% | 7.74% | 56.2% | 41.32% | 0/2 | 120.5 ms | 160.2 ms | 72.4× | — | ~1,100 MB |
| 21 | `nemotron-3.5-asr-0.6b` | 67.50% | 46.76% | 29.85% | 37.0% | 204.86% | 0/2 | 1,229.5 ms | 2,239.7 ms | 7.0× | 1,256 MB | 1,331 MB |
| — | `voxtral-mini-4b-realtime-4bit` | *timeout* | — | — | — | — | — | >17s/clip | — | — | — | — |

*\*`cohere-transcribe-2.0-8bit-clean` strips filler words (`um`/`uh`) natively, causing higher diff against verbatim disfluency references (`11.3%` vs `5.1%`).*  
*\*\*`qwen3-asr` echoed custom-dictionary hotwords on pure silence when un-gated; our server's calibrated RMS/peak silence gate (`rms < 0.002 && peak < 0.01`) drops silence hallucinations to `0/2`.*

### 2.2 Per-Category Normalized WER Breakdown (Top 10 ASR Models)

| Model | Conv. | Indian EN | Tech Jargon | Numbers | Fast (+35%) | Noisy | Disfluent | Hinglish | Long (68s) | Short |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`cohere-transcribe-2.0-6bit`** | 2.1% | 12.4% | **4.3%** | 19.8% | **1.5%** | **6.9%** | **5.1%** | **9.0%** | 4.3% | **0.0%** |
| `cohere-transcribe-2.0-8bit` | 2.1% | 12.4% | **4.3%** | 19.8% | **1.5%** | **6.9%** | **5.1%** | **9.0%** | 4.3% | **0.0%** |
| `cohere-transcribe-2.0-bf16` | 2.1% | 12.4% | **4.3%** | 19.8% | **1.5%** | **6.9%** | **5.1%** | **9.0%** | 4.3% | **0.0%** |
| `cohere-transcribe-2.0-nano-6bit` | 2.1% | 12.4% | 6.8% | 18.2% | **1.5%** | 10.8% | **5.1%** | 17.7% | 5.0% | **0.0%** |
| `qwen3-asr-1.7b-8bit` | **0.0%** | **8.2%** | 14.0% | **14.8%** | 4.5% | 9.6% | 9.1% | *(Devanagari)* | 5.0% | **0.0%** |
| `whisper-large-v3` | 2.1% | 15.0% | 9.6% | 18.0% | **1.5%** | 12.1% | **5.1%** | *(Devanagari)* | **3.6%** | **0.0%** |
| `qwen3-asr-1.7b-4bit` | **0.0%** | 11.0% | 16.7% | **14.8%** | 3.0% | 9.6% | **5.1%** | *(Devanagari)* | 5.0% | **0.0%** |
| `parakeet-tdt-0.6b-v3` | 1.1% | 13.9% | 14.7% | 19.8% | **1.5%** | 10.4% | **5.1%** | 32.3% | **3.6%** | **0.0%** |

---

## 3. Suite 2 — Acoustic Stress Tests, Pure Hindi & End-to-End ASR+Cleanup Shootout

- **Raw results:** [`benchmarks/asr/results/stress_results/`](../benchmarks/asr/results/stress_results/) and [`benchmarks/asr/results/results/shootout/`](../benchmarks/asr/results/results/shootout/)

### 3.1 Acoustic Degradation, Pure Hindi & Custom Dictionary Stress Matrix

| Model & Mode | Muffled (1500 Hz LP, -10 dB) | Quiet (-15 dB) + Fan | Room Reverb | Pure Hindi (`hi-IN` Devanagari) | Custom Dict (9 hard words) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`qwen3-asr-1.7b-6bit` (+hotwords)** | **0.0% (7/7)** | **3.1% (6/7)** | **16.7% (2/3)** | **4.7% (3/4)** | **0.0% (9/9)** |
| `qwen3-asr-1.7b-8bit` (+hotwords) | **0.0% (7/7)** | **3.1% (6/7)** | **16.7% (2/3)** | **1.7% (4/4)** | 5.9% (8/9) |
| `qwen3-asr-1.7b-4bit` (+hotwords) | **0.0% (7/7)** | **3.1% (6/7)** | **16.7% (2/3)** | 4.7% (3/4) | 41.2% (6/9) |
| `cohere-transcribe-2.0-6bit` (raw ASR) | 5.6% (5/7) | 15.6% (4/7) | 27.8% (1/3) | *(Romanized)* | 47.1% (4/9) → **88.5% w/ cleanup** |
| `cohere-transcribe-2.0-nano-6bit` (raw) | 5.6% (5/7) | 15.6% (4/7) | 33.3% (2/3) | *(Romanized)* | 47.1% (4/9) → **92.3% w/ cleanup** |
| `whisper-large-v3-turbo-4bit` (+prompt) | 8.3% (6/7) | 6.1% (5/7) | 16.7% (2/3) | 15.5% (3/4) | 5.9% (8/9) |
| `whisper-large-v3-turbo` (+prompt) | 8.3% (6/7) | 9.0% (5/7) | 16.7% (2/3) | 13.9% (3/4) | 5.9% (8/9) |
| `parakeet-tdt-0.6b-v3` | 22.2% (4/7) | 18.4% (3/7) | 33.3% (1/3) | unsupported | 41.2% (4/9) |
| `phonon-2.5` | 16.7% (3/7) | 27.4% (2/7) | 33.3% (0/3) | unsupported | 47.1% (4/9) |

### 3.2 End-to-End ASR + Cleanup Pipeline Shootout (Stress + Custom Dictionary Clips)

| Pipeline (`ASR + Dictation Cleanup LLM`) | Avg Norm WER | Hard Keywords Hit | Median Cleanup Latency |
| :--- | ---: | :---: | ---: |
| **`qwen3-asr-1.7b-6bit + openwhispr-text-edit-0.8b-v1-Q8_0`** | **2.78%** | **25/26 (96.2%)** | **371.5 ms** |
| `qwen3-asr-1.7b-6bit + openwhispr-text-edit-2b-v1-Q4_K_M` | 2.78% | 25/26 (96.2%) | 603.8 ms |
| `qwen3-asr-1.7b-8bit + openwhispr-text-edit-0.8b-v1-Q8_0` | 2.78% | 25/26 (96.2%) | 371.6 ms |
| `cohere-2.0-nano-6bit + openwhispr-text-edit-2b-v1-Q4_K_M` | 4.68% | 24/26 (92.3%) | 611.8 ms |
| `cohere-2.0-6bit + openwhispr-text-edit-2b-v1-Q4_K_M` | 5.61% | 23/26 (88.5%) | 604.5 ms |
| **`cohere-2.0-6bit + openwhispr-text-edit-0.8b-v1-Q8_0` (Default)** | **6.59%** | **23/26 (88.5%)** | **379.8 ms** |
| `cohere-2.0-nano-6bit + openwhispr-text-edit-0.8b-v1-Q8_0` | 7.51% | 24/26 (92.3%) | 382.9 ms |

---

## 4. Suite 3 — 3-Model Dictation Cleanup LLM Benchmark

Evaluated on a 6-case behavioral suite (mid-sentence self-corrections, numbered list formatting, prompt-injection resistance, spoken URL paths, Indian tech names, Hinglish preservation) using OpenWhispr's `<transcript>` system prompt (`llama-server`, M4 Metal):

| Cleanup GGUF | Suite Pass | Median Latency | File Size | Load Time | PhysFP |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `openwhispr-text-edit-0.8b-v1-Q4_K_M.gguf` | **6/6** | 265.7 ms | 504.8 MB | 11.22 s | 561.7 MB |
| **`openwhispr-text-edit-0.8b-v1-Q8_0.gguf` (Selected)** | **6/6** | **306.5 ms** | **774.2 MB** | **0.93 s** | **294–562 MB** |
| `openwhispr-text-edit-2b-v1-Q4_K_M.gguf` | **6/6** | 483.5 ms | 1,215.4 MB | 0.94 s | 560–1,200 MB |

**Takeaway:** `0.8B Q8_0` matched the 2B model (`6/6`, identical `2.78%` WER on Qwen3-ASR shootout) while cutting cleanup latency nearly in half (`306 ms` vs `484 ms`) and holding steady-state PhysFP at **294 MB**.

---

## 5. Suite 4 — 16-Model Local Summarizer Benchmark (up to 14.4k Tokens)

- **Configuration:** `llama-server` (`build 13141`), `-c 24576 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 --reasoning off --jinja --no-warmup --parallel 1`, `temperature=0.1`, `max_tokens=1600`.
- **7-Case Evaluation Suite:**
  1. `case1_eng_standup` (2.1 KB) — 5 named speakers via anonymous Speaker tags, 4 actions + deadlines, PTO status, AWS Lambda rejection trap.
  2. `case2_hinglish_product` (1.5 KB) — Hinglish + English sync, 4 Indian names, metrics, Android SDK negative trap.
  3. `case3_unstructured_dump` (1.0 KB) — messy voice dump with 3 mid-sentence self-corrections (person, budget, time).
  4. `case4_daily_digest` (0.8 KB) — accumulated daily dictations (`kubectl`, `BESCOM`, `OpenAPI`, personal reminders).
  5. `case5_long_meeting_11k` (33.4 KB / ~8.3k tok) — 45-min architecture review with early/mid/late needles + AWS S3 rejection trap.
  6. `case6a` (50.2 KB / ~12.5k tok) — real long technical interview transcript *(private text withheld from public repo; numeric scores included)*.
  7. `case6b` (57.7 KB / ~14.4k tok) — real unstructured 1-hour engineering Teams call *(private text withheld from public repo; numeric scores included)*.
- **Raw metrics & synthetic outputs:** [`benchmarks/summarizer/results/`](../benchmarks/summarizer/results/)

### 5.1 Complete 16-Model Summarizer Leaderboard

| Rank | Model (`Q4_K_M`) | Score (/100) | People | Actions | Facts | Traps | Struct | GGUF | Idle PhysFP | Peak PhysFP | Est. Active | 57 KB Time | Gen tok/s | 57 KB OK |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | `qwen3-4b-2507-q4` | **97.0** | 100.0% | 93.3% | 93.5% | 100% | 100.0% | 2.50 GB | 1,946 MB | 4,198 MB | 6.60 GB | 158.5 s | 19.2 | Yes |
| 2 | `gemma4-e2b-q4` *(Fast Runner-Up)* | **96.9** | 100.0% | 93.3% | 93.1% | 100% | 100.0% | 3.11 GB | **255 MB** | **516 MB** | **3.61 GB** | **34.5 s** | **36.5** | Yes |
| 3 | `qwen3.5-9b-q4` | 96.9 | 100.0% | 93.3% | 93.1% | 100% | 100.0% | 5.68 GB | 620 MB | 2,355 MB | 7.98 GB | 203.6 s | 15.9 | Yes |
| **4** | **`gemma4-e4b-q4` (Deployed Winner)** | **95.3** | **100.0%** | **88.3%** | **91.3%** | **100%** | **100.0%** | **4.98 GB** | **406 MB** | **996 MB** | **5.95 GB** | **79.0 s** | **22.6** | **Yes** |
| 5 | `qwen3.5-4b-q4` | 94.9 | 100.0% | 83.3% | 95.3% | 100% | 100.0% | 2.74 GB | 621 MB | 2,355 MB | 5.04 GB | 114.0 s | 25.7 | Yes |
| 6 | `ministral3-3b-q4` | 91.2 | 95.0% | 76.7% | 91.3% | 100% | 100.0% | 2.15 GB | 1,434 MB | 3,072 MB | 5.15 GB | 131.9 s | 23.9 | Yes |
| 7 | `gemma3-4b-q4` | 90.9 | 100.0% | 78.0% | 84.3% | 100% | 96.7% | 2.49 GB | 502 MB | 1,843 MB | 4.29 GB | 73.3 s | 29.9 | Yes |
| 8 | `granite4-micro-q4` | 88.5 | 96.0% | 73.0% | 81.1% | 100% | 100.0% | 2.10 GB | 1,126 MB | 2,355 MB | 4.40 GB | 93.5 s | 25.0 | Yes |
| 9 | `llama3.2-3b-q4` | 86.6 | 96.0% | 69.7% | 78.2% | 100% | 96.7% | 2.02 GB | 1,075 MB | 3,174 MB | 5.12 GB | 109.1 s | 27.6 | No |
| 10 | `qwen2.5-7b-q4` | 85.7 | 100.0% | 76.8% | 57.3% | 100% | 100.0% | 4.68 GB | 839 MB | 1,741 MB | 6.38 GB | 144.6 s | 15.7 | Yes |
| 11 | `lfm2.5-2.6b-q4` | 84.9 | 90.0% | 74.0% | 87.1% | 100% | 76.7% | 1.67 GB | 459 MB | 682 MB | 2.34 GB | 65.7 s | 45.2 | Yes |
| 12 | `qwen3.5-2b-q4` | 83.3 | 96.0% | 53.0% | 92.8% | 100% | 83.3% | 1.28 GB | 619 MB | 1,024 MB | 2.28 GB | 46.6 s | 55.1 | Yes |
| 13 | `smollm3-3b-q4` | 83.2 | 91.0% | 54.8% | 83.6% | 100% | 100.0% | 1.92 GB | 917 MB | 2,150 MB | 4.02 GB | 69.4 s | 30.0 | Yes |
| 14 | `phi4-mini-q4` | 82.6 | 100.0% | 54.2% | 70.2% | 100% | 100.0% | 2.49 GB | 1,331 MB | 3,584 MB | 5.99 GB | 126.9 s | 23.0 | No |
| 15 | `qwen2.5-3b-q4` | 80.5 | 100.0% | 46.3% | 69.6% | 100% | 100.0% | 1.93 GB | 618 MB | 1,126 MB | 3.03 GB | 110.9 s | 29.6 | No |
| 16 | `lfm2.5-1.2b-q4` | 79.0 | 87.7% | 63.2% | 71.5% | 80.0% | 100.0% | 0.73 GB | 253 MB | 505 MB | 1.22 GB | 17.9 s | 91.9 | No |

### 5.2 Latency Scaling Across Document Sizes (Top 8 Summarizers)

| Model | Attention Architecture | Daily Notes (`0.8 KB`) | 45m Synthetic (`33 KB`) | Real 50 KB (`12.5k tok`) | Real 57 KB (`14.4k tok`) | Peak PhysFP |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `gemma4-e2b-q4` | Sliding Window + KV Sharing | **5.8 s** | **28.1 s** | **22.6 s** | **34.5 s** | **516 MB** |
| **`gemma4-e4b-q4` (Winner)** | Sliding Window + KV Sharing | **12.2 s** | **51.0 s** | **52.4 s** | **79.0 s** | **996 MB** |
| `gemma3-4b-q4` | 5:1 Local/Global Sliding Window | 6.5 s | 31.4 s | 53.2 s | 73.3 s | 1,843 MB |
| `granite4-micro-q4` | Hybrid Mamba2/Transformer | 7.6 s | 36.1 s | 62.5 s | 93.5 s | 2,355 MB |
| `qwen3.5-4b-q4` | Hybrid Gated DeltaNet | 11.5 s | 47.0 s | 72.6 s | 114.0 s | 2,355 MB |
| `ministral3-3b-q4` | Dense Attention | 8.7 s | 60.3 s | 74.5 s | 131.9 s | 3,072 MB |
| `qwen3-4b-2507-q4` | Dense 36-Layer Attention | 11.8 s | 59.7 s | 98.1 s | 158.5 s | 4,198 MB |
| `qwen3.5-9b-q4` | Hybrid Gated DeltaNet | 20.1 s | 75.9 s | 121.8 s | 203.6 s | 2,355 MB |

### 5.3 Qualitative Findings (Why `gemma-4-e4b-it-q4` Beat Higher-Scoring Dense Models)

1. **Architecture > Parameter Count for Long-Context Local RAM:** Older dense 7B (`qwen2.5-7b-q4`, `85.7/100`) lost badly to modern 2B–4B models, while dense `qwen3-4b-2507-q4` required **4.2× more dirty KV/scratch RAM** (`4,198 MB` vs `996 MB`) and **2× longer latency** (`158.5s` vs `79.0s`) than `gemma4-e4b-q4`.
2. **Real-World Role Precision (`E4B` vs `E2B`):** On the 50 KB technical interview, `gemma4-e2b-q4` occasionally confused interviewer vs candidate project attribution, omitted `## Open Questions`, and emitted unbolded `- Name —` bullets. `gemma4-e4b-q4` cleanly separated roles, preserved deliverable details, scored higher long-context needle recall (`89%` / `80%` vs `78%` / `60%`), and achieved `100%` Markdown structure on every case.
3. **Anonymous Speaker Tag Filtering (`Gemma 4` vs `Qwen 3.5`):** Both `qwen3.5-4b-q4` and `qwen3.5-9b-q4` leaked generic diarization markers (`- **Them** — Facilitator`) into `## People Mentioned` on the 57 KB call. `gemma4-e4b-q4` ignored generic labels and extracted only real named participants.

---

## 6. Production Systems & Archival Metrics

Measured live on the 16 GB M4 Mac mini running all 4 LaunchAgents simultaneously:

| Metric | Measured Production Value |
| :--- | :--- |
| `com.openwhispr.api` (`:8765`, `cohere-transcribe-2.0-6bit`) | `2.10 GB` PhysFP |
| `com.openwhispr.summarizer` (`:8767`, `gemma-4-e4b-it-q4`, `--sleep-idle-seconds 300`) | `358.3 MB` idle PhysFP / `995.5 MB` peak PhysFP |
| `com.openwhispr.cleanup` (`:8766`, `openwhispr-text-edit-0.8b-Q8_0`) | `294.0 MB` PhysFP |
| `com.openwhispr.tailscaled` (userspace WireGuard + Funnel) | `24.3 MB` PhysFP |
| **Combined Idle Footprint** | **`~2.78 GB` PhysFP** (`60–65%` system RAM free on 16 GB M4) |
| **Swap Delta Across 2-Hour 16-Model Sweep** | **0 MB** (`457.56 MB` before → `441.56 MB` after) |
| **LaunchAgent Cold Restart Recovery (`kickstart -k`)** | **3 seconds** to `{"status":"ok"}` on both `:8765` and `:8767` |
| **Opus 24 kbps Archival Compression (62.5-min meeting)** | `480 MB` dual 16 kHz WAVs → **`11.02 MB` `.ogg`** (**43.6× smaller**) |
| **Opus 24 kbps Archival Compression (8.9-min meeting)** | `68 MB` dual 16 kHz WAVs → **`1.55 MB` `.ogg`** (**43.9× smaller**) |
| **Opus 24 kbps Dictation Clip (~4s speech)** | **`13.7 KB` `.ogg`** (valid `OggS` Opus) |
| **Leftover Temp Files on Mac Mini Post-Push** | **`0`** (`find /tmp $TMPDIR -name "ow_*"`) |
| **Server Code Quality Gates (`code-discipline`)** | `pytest`: **36/36 passed** · `crapper`: **all < 10 (max 9.0)** · `dryer`: **0 duplicates** · Swift unit tests: **5/5 passed** |
