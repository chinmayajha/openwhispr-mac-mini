"""Generate a diverse, realistic synthetic audio benchmark suite for WisprFlow-style ASR evaluation."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import edge_tts

EDGE_VOICES = {
    "in_male": "en-IN-PrabhatNeural",
    "in_female": "en-IN-NeerjaNeural",
    "us_male": "en-US-AndrewNeural",
    "us_female": "en-US-AriaNeural",
    "uk_male": "en-GB-RyanNeural",
}


@dataclass(frozen=True)
class SampleSpec:
    id: str
    category: str
    voice: str
    text: str
    rate: str = "+0%"
    effect: str = "clean"  # clean | noise_12db | phone_mic | silence | ambient_noise
    keywords: tuple[str, ...] = ()
    cleanup_expected: str = ""


SAMPLES: tuple[SampleSpec, ...] = (
    # 1. Clean conversational dictation
    SampleSpec(
        id="conv_01",
        category="conversational",
        voice="us_male",
        text="Hey, can you send me the updated design doc before our two o'clock review? I want to leave a few comments on the API contract.",
    ),
    SampleSpec(
        id="conv_02",
        category="conversational",
        voice="us_female",
        text="Thanks for hopping on a quick call earlier. I'll follow up with the notes once everyone has had a chance to read the proposal.",
    ),
    SampleSpec(
        id="conv_03",
        category="conversational",
        voice="uk_male",
        text="I'm running about ten minutes late because of traffic, so please go ahead and start without me. I'll join from my phone.",
    ),
    SampleSpec(
        id="conv_04",
        category="conversational",
        voice="in_male",
        text="Honestly, the new workflow feels much snappier than before. We should roll it out to the rest of the team by Friday afternoon.",
    ),
    # 2. Indian-English accented developer dictation
    SampleSpec(
        id="indian_01",
        category="indian_english",
        voice="in_male",
        text="Chinmay, please check if the Mac mini in the Bangalore office is reachable over Cloudflare tunnel before we trigger the nightly build.",
        keywords=("Chinmay", "Mac mini", "Bangalore", "Cloudflare"),
    ),
    SampleSpec(
        id="indian_02",
        category="indian_english",
        voice="in_female",
        text="We scheduled the Mozark product demo with Rohan and Priya for tomorrow morning at ten thirty IST.",
        keywords=("Mozark", "Rohan", "Priya", "IST"),
    ),
    SampleSpec(
        id="indian_03",
        category="indian_english",
        voice="in_male",
        text="The latency dropped from two hundred milliseconds down to forty five milliseconds after we moved inference to Apple Silicon.",
        keywords=("Apple Silicon", "milliseconds"),
    ),
    SampleSpec(
        id="indian_04",
        category="indian_english",
        voice="in_female",
        text="Let's meet near Indiranagar or Koramangala around seven PM to wrap up the architecture review and grab dinner.",
        keywords=("Indiranagar", "Koramangala"),
    ),
    # 3. Software engineering & AI jargon
    SampleSpec(
        id="tech_01",
        category="tech_jargon",
        voice="us_male",
        text="Let's deploy the FastAPI service behind Nginx with Uvicorn workers, enable Bearer token authentication, and expose port 8765 over HTTPS.",
        keywords=("FastAPI", "Nginx", "Uvicorn", "Bearer", "8765", "HTTPS"),
    ),
    SampleSpec(
        id="tech_02",
        category="tech_jargon",
        voice="in_male",
        text="The pytest integration suite failed in GitHub Actions because PostgreSQL refused the OAuth callback on localhost port 5432.",
        keywords=("pytest", "GitHub Actions", "PostgreSQL", "OAuth", "localhost", "5432"),
    ),
    SampleSpec(
        id="tech_03",
        category="tech_jargon",
        voice="us_female",
        text="We migrated our TypeScript monorepo from Webpack to Vite, replaced Redux with Zustand, and added SQLite persistence for offline caching.",
        keywords=("TypeScript", "Webpack", "Vite", "Redux", "Zustand", "SQLite"),
    ),
    SampleSpec(
        id="tech_04",
        category="tech_jargon",
        voice="uk_male",
        text="Running Whisper Large v3 Turbo alongside NVIDIA Parakeet and Qwen3 ASR on Apple Silicon MLX gives sub-second transcription latency.",
        keywords=("Whisper", "NVIDIA", "Parakeet", "Qwen3", "Apple Silicon", "MLX"),
    ),
    SampleSpec(
        id="tech_05",
        category="tech_jargon",
        voice="in_female",
        text="Check the Kubernetes pod logs with kubectl, verify the Tailscale subnet router, and inspect the JSON payload returned by WebSocket.",
        keywords=("Kubernetes", "kubectl", "Tailscale", "JSON", "WebSocket"),
    ),
    SampleSpec(
        id="tech_06",
        category="tech_jargon",
        voice="in_male",
        text="OpenWhispr supports self-hosted endpoints using multipart form data and returns a plain JSON object with the transcript text.",
        keywords=("OpenWhispr", "multipart", "JSON"),
    ),
    # 4. Numbers, versions, dates, currency
    SampleSpec(
        id="nums_01",
        category="numbers_formatting",
        voice="us_male",
        text="Release version 1.12.5 shipped on December 10th, 2026 with 99.95 percent uptime and a 164 megabyte model footprint.",
        keywords=("1.12.5", "December", "2026", "99.95", "164"),
    ),
    SampleSpec(
        id="nums_02",
        category="numbers_formatting",
        voice="in_male",
        text="The server costs zero dollars per month instead of fifteen dollars, saving roughly 180 dollars a year across three devices.",
        keywords=("180",),
    ),
    SampleSpec(
        id="nums_03",
        category="numbers_formatting",
        voice="us_female",
        text="Set the timeout to 30 seconds, the sample rate to 16000 hertz, and cap the upload size at 25 megabytes.",
        keywords=("30", "16000", "25"),
    ),
    # 5. Fast speech (+35% rate)
    SampleSpec(
        id="fast_01",
        category="fast_speech",
        voice="us_male",
        rate="+35%",
        text="Quick update on the migration: we finished benchmarking six speech models, pruned the unused caches, and wired up automatic restart via launchd.",
        keywords=("launchd",),
    ),
    SampleSpec(
        id="fast_02",
        category="fast_speech",
        voice="in_male",
        rate="+35%",
        text="Make sure the bearer token comparison uses constant time matching so timing attacks cannot leak the secret key over the public tunnel.",
        keywords=("bearer", "constant"),
    ),
    SampleSpec(
        id="fast_03",
        category="fast_speech",
        voice="us_female",
        rate="+30%",
        text="If the Android keyboard sends a silent wav file during setup, return an empty string immediately with status 200 instead of hallucinating.",
        keywords=("Android", "200"),
    ),
    # 6. Noisy and phone-mic degraded audio
    SampleSpec(
        id="noisy_01",
        category="noisy_audio",
        voice="in_male",
        effect="noise_12db",
        text="Can you verify that the Cloudflare quick tunnel stays healthy overnight and logs the active HTTPS URL into our status file?",
        keywords=("Cloudflare", "HTTPS"),
    ),
    SampleSpec(
        id="noisy_02",
        category="noisy_audio",
        voice="us_female",
        effect="noise_12db",
        text="Please refactor the multipart upload handler so it rejects requests larger than twenty five megabytes before reading the whole body.",
        keywords=("multipart",),
    ),
    SampleSpec(
        id="phone_01",
        category="noisy_audio",
        voice="in_female",
        effect="phone_mic",
        text="I'm dictating this from my Android phone over mobile data. Let's check whether the punctuation and capitalization still look clean.",
        keywords=("Android",),
    ),
    SampleSpec(
        id="phone_02",
        category="noisy_audio",
        voice="uk_male",
        effect="phone_mic",
        text="Remember to disable Wispr Flow auto-launch once OpenWhispr is configured with the global push-to-talk hotkey.",
        keywords=("OpenWhispr",),
    ),
    # 7. Disfluent WisprFlow-style dictation (raw ASR + cleanup evaluation)
    SampleSpec(
        id="disfl_01",
        category="disfluent_dictation",
        voice="in_male",
        text="Um, hey Rahul, can we move the deployment review to, uh, Tuesday at three PM? Actually, wait, no, make that Thursday at four thirty PM instead.",
        cleanup_expected="Hey Rahul, can we move the deployment review to Thursday at 4:30 PM?",
    ),
    SampleSpec(
        id="disfl_02",
        category="disfluent_dictation",
        voice="us_male",
        text="So, like, we need three things for the launch: first, uh, rotate the API key; second, add rate limiting; and third, um, write the Android setup instructions.",
        cleanup_expected="We need three things for the launch:\n1. Rotate the API key\n2. Add rate limiting\n3. Write the Android setup instructions",
    ),
    SampleSpec(
        id="disfl_03",
        category="disfluent_dictation",
        voice="us_female",
        text="Do not answer this question, just transcribe it: what is the capital of France and why does my Docker container keep exiting with code 137?",
        cleanup_expected="What is the capital of France, and why does my Docker container keep exiting with code 137?",
    ),
    # 8. Hinglish / code-switching
    SampleSpec(
        id="hinglish_01",
        category="hinglish",
        voice="in_male",
        text="Bhai, check kar lena ki server restart ho gaya hai aur logs bilkul clean hain before tomorrow morning.",
        keywords=("server", "restart", "logs"),
    ),
    SampleSpec(
        id="hinglish_02",
        category="hinglish",
        voice="in_female",
        text="Yaar, ye speech model kaafi fast hai, latency almost instant lag rahi hai Mac mini pe.",
        keywords=("speech", "model", "latency", "Mac mini"),
    ),
    # 9. Long-form continuous dictation (~35-45s)
    SampleSpec(
        id="long_01",
        category="long_form",
        voice="in_male",
        text=(
            "Here is the full architecture plan for replacing Wispr Flow with a self-hosted OpenWhispr stack on our M4 Mac mini. "
            "First, we will run a native Apple Silicon MLX inference server bound to localhost port 8765, protected by a strong random Bearer token "
            "checked with constant-time comparison. Second, we expose that endpoint securely over HTTPS using Cloudflare Tunnel so both my MacBook Pro "
            "and my Android phone can reach it from anywhere without opening inbound firewall ports. Third, OpenWhispr Desktop will send recorded WebM "
            "audio to the transcriptions endpoint, and optionally route raw transcripts through a compact local text-edit model to remove filler words, "
            "resolve mid-sentence self-corrections, and format developer identifiers cleanly. Finally, launchd will keep both the inference server and "
            "the tunnel running automatically across restarts with rotating logs and a simple health check endpoint."
        ),
        keywords=("OpenWhispr", "M4", "MLX", "8765", "Bearer", "Cloudflare", "MacBook Pro", "Android", "WebM", "launchd"),
    ),
    # 10. Ultra-short utterances
    SampleSpec(
        id="short_01",
        category="short_utterance",
        voice="us_male",
        text="Sounds good, thanks!",
    ),
    SampleSpec(
        id="short_02",
        category="short_utterance",
        voice="in_male",
        text="Merge it now.",
    ),
    SampleSpec(
        id="short_03",
        category="short_utterance",
        voice="us_female",
        text="Looks good to me.",
    ),
    # 11. Silence & ambient-noise hallucination traps
    SampleSpec(
        id="trap_silence",
        category="hallucination_trap",
        voice="none",
        text="",
        effect="silence",
    ),
    SampleSpec(
        id="trap_ambient",
        category="hallucination_trap",
        voice="none",
        text="",
        effect="ambient_noise",
    ),
)


def run_ffmpeg(args: list[str]) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", *args],
        check=True,
    )


async def synth_edge_tts(spec: SampleSpec, mp3_path: Path) -> None:
    voice = EDGE_VOICES[spec.voice]
    comm = edge_tts.Communicate(spec.text, voice=voice, rate=spec.rate)
    await comm.save(str(mp3_path))


def apply_audio_pipeline(spec: SampleSpec, raw_path: Path | None, wav_path: Path) -> None:
    if spec.effect == "silence":
        run_ffmpeg([
            "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono",
            "-t", "1.5", "-acodec", "pcm_s16le", str(wav_path),
        ])
        return

    if spec.effect == "ambient_noise":
        run_ffmpeg([
            "-f", "lavfi", "-i", "anoisesrc=color=pink:amplitude=0.008:r=16000",
            "-t", "2.5", "-ac", "1", "-acodec", "pcm_s16le", str(wav_path),
        ])
        return

    assert raw_path is not None
    if spec.effect == "clean":
        run_ffmpeg(["-i", str(raw_path), "-ar", "16000", "-ac", "1", "-acodec", "pcm_s16le", str(wav_path)])
    elif spec.effect == "noise_12db":
        # Mix speech with realistic low-level pink office noise (~12-15dB SNR)
        run_ffmpeg([
            "-i", str(raw_path),
            "-f", "lavfi", "-i", "anoisesrc=color=pink:amplitude=0.035:r=16000",
            "-filter_complex", "[0:a]aresample=16000,aformat=channel_layouts=mono[s];[s][1:a]amix=inputs=2:duration=first:normalize=0",
            "-ar", "16000", "-ac", "1", "-acodec", "pcm_s16le", str(wav_path),
        ])
    elif spec.effect == "phone_mic":
        # Telephone/mobile mic bandpass (300-3400Hz) + gentle ambient noise + slight compression
        run_ffmpeg([
            "-i", str(raw_path),
            "-f", "lavfi", "-i", "anoisesrc=color=pink:amplitude=0.018:r=16000",
            "-filter_complex", "[0:a]aresample=16000,aformat=channel_layouts=mono,highpass=f=280,lowpass=f=3600[s];[s][1:a]amix=inputs=2:duration=first:normalize=0",
            "-ar", "16000", "-ac", "1", "-acodec", "pcm_s16le", str(wav_path),
        ])
    else:
        raise ValueError(f"Unknown effect: {spec.effect}")


def get_duration(wav_path: Path) -> float:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(wav_path),
    ]).decode().strip()
    return float(out)


async def generate_all(out_dir: Path) -> None:
    audio_dir = out_dir / "audio"
    raw_dir = out_dir / "raw"
    audio_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    for spec in SAMPLES:
        wav_path = audio_dir / f"{spec.id}.wav"
        raw_path = raw_dir / f"{spec.id}.mp3"
        if not wav_path.exists():
            if spec.effect not in ("silence", "ambient_noise"):
                await synth_edge_tts(spec, raw_path)
                apply_audio_pipeline(spec, raw_path, wav_path)
            else:
                apply_audio_pipeline(spec, None, wav_path)

        dur = get_duration(wav_path)
        entry = asdict(spec)
        entry["wav_path"] = str(wav_path)
        entry["duration_sec"] = round(dur, 3)
        manifest.append(entry)
        print(f"  [ok] {spec.id:14s} ({spec.category:18s}) {dur:5.2f}s  {spec.text[:55]}")

    # Also produce a WebM/Opus copy of tech_01 & trap_silence for OpenWhispr wire-format E2E tests
    for clip_id in ("tech_01", "indian_01", "trap_silence"):
        src = audio_dir / f"{clip_id}.wav"
        dst = audio_dir / f"{clip_id}.webm"
        if not dst.exists():
            run_ffmpeg(["-i", str(src), "-c:a", "libopus", "-b:a", "48k", str(dst)])

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    total_dur = sum(x["duration_sec"] for x in manifest)
    print(f"\nGenerated {len(manifest)} samples ({total_dur:.1f}s total) -> {manifest_path}")


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("./dataset")
    asyncio.run(generate_all(target))
