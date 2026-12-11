"""Audio transcoding to 16 kHz mono PCM WAV and digital-silence pre-gating."""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
from dataclasses import dataclass

import numpy as np
import soundfile as sf

logger = logging.getLogger("openwhispr_server.audio")

MAX_ARCHIVE_AUDIO_BYTES = 45 * 1024 * 1024


@dataclass(frozen=True)
class AudioAnalysis:
    duration_sec: float
    rms: float
    peak: float
    is_silent: bool


@dataclass(frozen=True)
class WavChunk:
    path: str
    start_sec: float
    end_sec: float


def _analyze_samples(
    data: np.ndarray,
    sample_rate: int,
    rms_threshold: float = 0.002,
    peak_threshold: float = 0.01,
) -> AudioAnalysis:
    if data.size == 0 or sample_rate <= 0:
        return AudioAnalysis(duration_sec=0.0, rms=0.0, peak=0.0, is_silent=True)
    mono = data.mean(axis=1) if data.ndim > 1 else data
    duration = float(len(mono)) / float(sample_rate)
    rms = float(np.sqrt(np.mean(np.square(mono))))
    peak = float(np.max(np.abs(mono)))
    is_silent = duration < 0.08 or (rms < rms_threshold and peak < peak_threshold)
    return AudioAnalysis(duration_sec=round(duration, 3), rms=rms, peak=peak, is_silent=is_silent)


def analyze_wav_silence(
    wav_path: str,
    *,
    rms_threshold: float = 0.002,
    peak_threshold: float = 0.01,
) -> AudioAnalysis:
    """Measure duration, RMS, and peak amplitude to detect silent/empty recordings."""
    data, sample_rate = sf.read(wav_path, dtype="float32", always_2d=False)
    return _analyze_samples(data, sample_rate, rms_threshold, peak_threshold)


def _run_ffmpeg_to_temp(in_path: str, prefix: str, suffix: str, codec_args: list[str]) -> str:
    out_fd, out_path = tempfile.mkstemp(prefix=prefix, suffix=suffix)
    os.close(out_fd)
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", in_path, "-vn", *codec_args, out_path],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        return out_path
    except Exception:
        if os.path.exists(out_path):
            os.remove(out_path)
        raise


def transcode_file_to_wav_16k(in_path: str) -> str:
    """Transcode an existing audio/video file on disk to 16 kHz mono PCM WAV."""
    return _run_ffmpeg_to_temp(
        in_path, "ow_wav_", ".wav", ["-ar", "16000", "-ac", "1", "-acodec", "pcm_s16le"]
    )


def encode_wav_to_opus_file(
    wav_path: str,
    *,
    bitrate: str = "24k",
    max_bytes: int = MAX_ARCHIVE_AUDIO_BYTES,
) -> str | None:
    """Encode 16 kHz mono WAV to compact 24 kbps Opus .ogg; return None if over `max_bytes`."""
    out_path = _run_ffmpeg_to_temp(
        wav_path,
        "ow_opus_",
        ".ogg",
        ["-ar", "16000", "-ac", "1", "-c:a", "libopus", "-b:a", bitrate, "-vbr", "on", "-application", "voip"],
    )
    size = os.path.getsize(out_path)
    if size == 0 or size > max_bytes:
        os.remove(out_path)
        logger.warning("Skipping Opus archive (%d bytes; max=%d)", size, max_bytes)
        return None
    return out_path


def transcode_to_wav_16k(input_bytes: bytes, suffix: str = ".webm") -> str:
    """Write uploaded bytes to a temp file, transcode to 16 kHz mono PCM WAV, and return its path.

    Caller is responsible for removing the returned WAV file. The raw upload temp file is
    always removed before returning.
    """
    safe_suffix = suffix if suffix.startswith(".") and len(suffix) <= 10 else ".bin"
    in_fd, in_path = tempfile.mkstemp(prefix="ow_in_", suffix=safe_suffix)
    try:
        with os.fdopen(in_fd, "wb") as handle:
            handle.write(input_bytes)
        return transcode_file_to_wav_16k(in_path)
    finally:
        if os.path.exists(in_path):
            os.remove(in_path)


def _find_quiet_split(block: np.ndarray, sr: int) -> int:
    """Cut at the quietest 200ms dip in the last 25% of `block` if a pause exists."""
    win = max(1, int(sr * 0.2))
    start = int(len(block) * 0.75)
    if len(block) - start < win:
        return len(block)
    tail = np.square(block[start:])
    n_wins = len(tail) // win
    energies = tail[: n_wins * win].reshape(n_wins, win).mean(axis=1)
    best = int(np.argmin(energies))
    if float(energies[best]) >= float(np.mean(np.square(block))) * 0.25:
        return len(block)
    return start + best * win + win // 2


def split_wav_chunks(
    wav_path: str,
    chunk_dir: str,
    *,
    chunk_sec: float = 30.0,
) -> tuple[float, int, list[WavChunk]]:
    """Stream-slice a 16 kHz mono WAV into pause-aligned chunks, skipping pure silence."""
    spoken: list[WavChunk] = []
    total_chunks = 0
    with sf.SoundFile(wav_path, "r") as reader:
        sr = reader.samplerate
        total_duration = round(float(len(reader)) / float(sr), 3) if sr > 0 else 0.0
        chunk_frames = max(sr, int(round(sr * chunk_sec)))
        offset, carry = 0, np.empty(0, dtype="float32")
        while True:
            need = chunk_frames - len(carry)
            fresh = reader.read(need, dtype="float32", always_2d=False)
            block = np.concatenate([carry, fresh]) if len(carry) else fresh
            if block.size == 0:
                break
            eof = len(fresh) < need
            cut = len(block) if eof else _find_quiet_split(block, sr)
            piece, carry = block[:cut], block[cut:]
            total_chunks += 1
            start_sec = round(offset / float(sr), 2)
            end_sec = round((offset + len(piece)) / float(sr), 2)
            offset += len(piece)
            if not _analyze_samples(piece, sr).is_silent:
                chunk_path = os.path.join(chunk_dir, f"chunk_{total_chunks:05d}.wav")
                sf.write(chunk_path, piece, sr, subtype="PCM_16")
                spoken.append(WavChunk(path=chunk_path, start_sec=start_sec, end_sec=end_sec))
            if eof and carry.size == 0:
                break
    return total_duration, total_chunks, spoken
