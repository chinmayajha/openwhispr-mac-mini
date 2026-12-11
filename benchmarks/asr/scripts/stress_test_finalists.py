"""Finalist stress-test: muffled/quiet/reverb audio, pure Hindi + Hinglish, and OpenWhispr Custom Dictionary."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import edge_tts

from bench_asr import CANDIDATE_MAP, _extract_text, load_transcriber
from metrics import score_sample

CUSTOM_DICTIONARY = (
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
)


@dataclass(frozen=True)
class StressSample:
    id: str
    category: str  # muffled | quiet_fan | reverb | hindi | custom_dict
    voice: str
    text: str
    language: str
    effect: str
    keywords: tuple[str, ...] = ()


STRESS_SAMPLES: tuple[StressSample, ...] = (
    # 1. Muffled / obscured microphone (low-pass 1600Hz + muffled EQ)
    StressSample(
        id="muffled_01",
        category="muffled",
        voice="en-IN-PrabhatNeural",
        language="en",
        effect="muffled",
        text="Chinmay, can you check why the Nginx reverse proxy is returning 502 errors on the Mozark staging cluster?",
        keywords=("Chinmay", "Nginx", "502", "Mozark"),
    ),
    StressSample(
        id="muffled_02",
        category="muffled",
        voice="en-US-AndrewNeural",
        language="en",
        effect="muffled",
        text="I'm speaking softly into my laptop mic from bed, testing whether OpenWhispr still transcribes FastAPI and Tailscale cleanly.",
        keywords=("OpenWhispr", "FastAPI", "Tailscale"),
    ),
    # 2. Quiet / whispered voice + fan/AC hum
    StressSample(
        id="quiet_01",
        category="quiet_fan",
        voice="en-IN-NeerjaNeural",
        language="en",
        effect="quiet_fan",
        text="Please merge the pull request after kubectl shows all Kubernetes pods are healthy and passing readiness checks.",
        keywords=("kubectl", "Kubernetes"),
    ),
    StressSample(
        id="quiet_02",
        category="quiet_fan",
        voice="en-US-AriaNeural",
        language="en",
        effect="quiet_fan",
        text="We replaced WisprFlow with OpenWhispr backed by an Apple Silicon Mac mini running Parakeet and Qwen3.",
        keywords=("WisprFlow", "OpenWhispr", "Apple Silicon", "Parakeet", "Qwen3"),
    ),
    # 3. Distant room-reverb mic
    StressSample(
        id="reverb_01",
        category="reverb",
        voice="en-IN-PrabhatNeural",
        language="en",
        effect="reverb",
        text="Let's sync tomorrow around 11 AM IST near Indiranagar to finalize the Phonon benchmark report and mobile setup.",
        keywords=("IST", "Indiranagar", "Phonon"),
    ),
    # 4. Pure Hindi (Devanagari reference + Romanized keywords)
    StressSample(
        id="hindi_01",
        category="hindi",
        voice="hi-IN-MadhurNeural",
        language="hi",
        effect="clean",
        text="नमस्ते चिन्मय, आज शाम को सर्वर का अपडेट पूरा करके मुझे बता देना।",
        keywords=("चिन्मय", "सर्वर"),
    ),
    StressSample(
        id="hindi_02",
        category="hindi",
        voice="hi-IN-SwaraNeural",
        language="hi",
        effect="clean",
        text="क्या कल सुबह दस बजे मीटिंग रखना ठीक रहेगा या दोपहर में करें?",
        keywords=("मीटिंग",),
    ),
    StressSample(
        id="hindi_03",
        category="hindi",
        voice="hi-IN-MadhurNeural",
        language="hi",
        effect="muffled",
        text="यह नया स्पीच मॉडल बहुत तेज़ और सटीक काम कर रहा है।",
        keywords=("मॉडल",),
    ),
    # 5. Custom Dictionary heavy clip (tests prompt/hotwords + dictionary cleanup)
    StressSample(
        id="dict_01",
        category="custom_dict",
        voice="en-IN-PrabhatNeural",
        language="en",
        effect="clean",
        text="OpenWhispr beats WisprFlow when Mozark runs Qwen3 and Parakeet behind Nginx with Tailscale for Chinmay in Koramangala.",
        keywords=("OpenWhispr", "WisprFlow", "Mozark", "Qwen3", "Parakeet", "Nginx", "Tailscale", "Chinmay", "Koramangala"),
    ),
)


def _ffmpeg(args: list[str]) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)


async def generate_stress_dataset(out_dir: Path) -> Path:
    audio_dir = out_dir / "audio"
    raw_dir = out_dir / "raw"
    audio_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for s in STRESS_SAMPLES:
        raw_mp3 = raw_dir / f"{s.id}.mp3"
        wav = audio_dir / f"{s.id}.wav"
        if not wav.exists():
            for attempt in range(4):
                try:
                    comm = edge_tts.Communicate(s.text, voice=s.voice)
                    await comm.save(str(raw_mp3))
                    break
                except Exception:
                    if attempt == 3:
                        raise
                    await asyncio.sleep(2 * (attempt + 1))
            if s.effect == "clean":
                _ffmpeg(["-i", str(raw_mp3), "-ar", "16000", "-ac", "1", "-acodec", "pcm_s16le", str(wav)])
            elif s.effect == "muffled":
                # Hand-over-mic / pillow / heavy low-pass 1500 Hz + -10dB attenuation + soft noise
                _ffmpeg([
                    "-i", str(raw_mp3),
                    "-f", "lavfi", "-i", "anoisesrc=color=brown:amplitude=0.015:r=16000",
                    "-filter_complex", "[0:a]aresample=16000,aformat=channel_layouts=mono,lowpass=f=1500,lowpass=f=1800,volume=-10dB[s];[s][1:a]amix=inputs=2:duration=first:normalize=0",
                    "-ar", "16000", "-ac", "1", "-acodec", "pcm_s16le", str(wav),
                ])
            elif s.effect == "quiet_fan":
                # Quiet voice (-15dB) over laptop fan / AC brown+pink hum
                _ffmpeg([
                    "-i", str(raw_mp3),
                    "-f", "lavfi", "-i", "anoisesrc=color=brown:amplitude=0.025:r=16000",
                    "-filter_complex", "[0:a]aresample=16000,aformat=channel_layouts=mono,volume=-15dB[s];[s][1:a]amix=inputs=2:duration=first:normalize=0",
                    "-ar", "16000", "-ac", "1", "-acodec", "pcm_s16le", str(wav),
                ])
            elif s.effect == "reverb":
                # Distant laptop mic in echoing room
                _ffmpeg([
                    "-i", str(raw_mp3),
                    "-filter_complex", "[0:a]aresample=16000,aformat=channel_layouts=mono,highpass=f=180,lowpass=f=3200,aecho=0.8:0.75:40|85:0.4|0.25,volume=-6dB",
                    "-ar", "16000", "-ac", "1", "-acodec", "pcm_s16le", str(wav),
                ])
        entry = asdict(s)
        entry["wav_path"] = str(wav)
        rows.append(entry)
    mpath = out_dir / "manifest.json"
    mpath.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return mpath


def run_worker(model_key: str, manifest_path: Path, out_path: Path, use_dict: bool) -> None:
    spec = CANDIDATE_MAP[model_key]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dict_prompt = ", ".join(CUSTOM_DICTIONARY)

    # Load model directly so we can pass language & hotwords/prompt when supported
    if spec.backend == "mlx_audio":
        import inspect
        from mlx_audio.stt.utils import load_model

        model = load_model(spec.repo_id)
        params = set(inspect.signature(model.generate).parameters)
        extra_base = dict(spec.gen_kwargs)

        def call(wav: str, lang: str) -> str:
            kw = dict(extra_base)
            if "language" in params:
                # Cohere v2 rejects 'hi'; pass 'auto' or 'en' gracefully
                if "cohere" in spec.key:
                    kw["language"] = "auto" if lang == "hi" else "en"
                elif "qwen3-asr" in spec.key:
                    kw["language"] = "Hindi" if lang == "hi" else "English"
            if use_dict:
                if "hotwords" in params:
                    kw["hotwords"] = list(CUSTOM_DICTIONARY)
                elif "context" in params:
                    kw["context"] = dict_prompt
            return _extract_text(model.generate(wav, **kw))
    elif spec.backend == "mlx_whisper":
        import mlx.core as mx
        import mlx_whisper
        from mlx_whisper.transcribe import ModelHolder

        ModelHolder.get_model(spec.repo_id, mx.float16)

        def call(wav: str, lang: str) -> str:
            kw = {
                "path_or_hf_repo": spec.repo_id,
                "condition_on_previous_text": False,
                "no_speech_threshold": 0.6,
                "language": lang,
            }
            if use_dict:
                kw["initial_prompt"] = dict_prompt
            return _extract_text(mlx_whisper.transcribe(wav, **kw))
    else:
        fn = load_transcriber(spec)
        call = lambda wav, _lang: fn(wav)

    # Warmup
    call(manifest[0]["wav_path"], "en")

    results = []
    for item in manifest:
        t0 = time.perf_counter()
        hyp = call(item["wav_path"], item["language"])
        dt = round((time.perf_counter() - t0) * 1000.0, 1)
        sc = score_sample(item["text"], hyp, item["keywords"], False)
        results.append({
            "id": item["id"],
            "category": item["category"],
            "language": item["language"],
            "latency_ms": dt,
            "reference": item["text"],
            "hypothesis": hyp,
            **sc,
        })
    out_path.write_text(json.dumps({"model": model_key, "use_dict": use_dict, "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "generate":
        p = asyncio.run(generate_stress_dataset(Path(sys.argv[2])))
        print("Generated stress dataset:", p)
    elif sys.argv[1] == "worker":
        run_worker(sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5] == "1")
