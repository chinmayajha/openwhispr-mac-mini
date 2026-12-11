"""Behavior tests for chunked meeting transcription and GitHub vault meeting sync."""

from __future__ import annotations

import subprocess
from pathlib import Path
from fastapi.testclient import TestClient

from openwhispr_server.app import ServerConfig, create_app
from openwhispr_server.audio import split_wav_chunks
from openwhispr_server.sink import (
    AsyncTranscriptSink,
    GitHubDeployKeyFlusher,
    MeetingEntry,
    format_duration,
    format_meeting_markdown,
    meeting_rel_path,
)
from test_server import FakeAsrBackend, make_wav_bytes
from test_sink_and_accounts import _init_bare_repo_with_seed


def test_split_wav_chunks_skips_silence_and_slices_long_audio(tmp_path: Path):
    # Build a 2.5s WAV: 1.0s tone, 1.0s silence, 0.5s tone -> with 1.0s chunks, middle chunk is skipped
    import io
    import wave

    part1 = make_wav_bytes(1.0, freq_hz=440.0, amplitude=0.3)
    part2 = make_wav_bytes(1.0, freq_hz=440.0, amplitude=0.0)
    part3 = make_wav_bytes(0.5, freq_hz=660.0, amplitude=0.3)

    def raw_frames(wav_bytes: bytes) -> bytes:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            return wf.readframes(wf.getnframes())

    combined = tmp_path / "meeting.wav"
    with wave.open(str(combined), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(raw_frames(part1) + raw_frames(part2) + raw_frames(part3))

    chunk_dir = tmp_path / "chunks"
    chunk_dir.mkdir()
    duration, total_chunks, spoken = split_wav_chunks(str(combined), str(chunk_dir), chunk_sec=1.0)
    assert round(duration, 1) == 2.5
    assert total_chunks == 3
    assert len(spoken) == 2
    assert spoken[0].start_sec == 0.0 and spoken[0].end_sec == 1.0
    assert spoken[1].start_sec == 2.0 and spoken[1].end_sec == 2.5

    # Verify pause-aligned split chooses the quiet dip in the last 25% of a chunk
    # 3.1s tone + 0.4s silence (at 3.1..3.5s) + 1.5s tone -> with 4.0s chunk, cuts inside 3.1..3.5s pause!
    pause_wav = tmp_path / "pause_meeting.wav"
    with wave.open(str(pause_wav), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(
            raw_frames(make_wav_bytes(3.1, amplitude=0.3))
            + raw_frames(make_wav_bytes(0.4, amplitude=0.0))
            + raw_frames(make_wav_bytes(1.5, amplitude=0.3))
        )
    pdir = tmp_path / "pchunks"
    pdir.mkdir()
    _, _, pspoken = split_wav_chunks(str(pause_wav), str(pdir), chunk_sec=4.0)
    assert len(pspoken) == 2
    assert 3.0 <= pspoken[0].end_sec <= 3.6
    assert pspoken[1].start_sec == pspoken[0].end_sec


def test_meeting_markdown_formatting_and_github_flusher(tmp_path: Path):
    assert format_duration(65.0) == "01:05"
    assert format_duration(3665.0) == "1:01:05"

    entry = MeetingEntry(
        account="chinmay",
        timestamp_utc="2026-12-10 14:30:00",
        title="Q4 Architecture Sync!",
        transcript="[00:00] Welcome everyone.\n\n[00:30] Let's ship the Mac mini server.",
        model="cohere-transcribe-2.0-6bit",
        language="en",
        duration_sec=125.0,
        source="macbook-meeting-cli",
    )
    rel = meeting_rel_path(entry)
    assert rel == "accounts/chinmay/meetings/2026-12-10-1430-q4-architecture-sync.md"
    md = format_meeting_markdown(entry)
    assert "# Q4 Architecture Sync!" in md
    assert "- **Duration:** `02:05`" in md
    assert "[00:30] Let's ship the Mac mini server." in md

    bare = _init_bare_repo_with_seed(tmp_path)
    flusher = GitHubDeployKeyFlusher(str(bare), deploy_key_path="")
    flusher([entry])

    verify = tmp_path / "verify_mtg"
    subprocess.run(["git", "clone", str(bare), str(verify)], check=True, capture_output=True)
    # Existing files preserved AND meeting file created
    assert (verify / "README.md").exists()
    assert (verify / "accounts/chinmay/2026-12-09.md").exists()
    saved = (verify / rel).read_text(encoding="utf-8")
    assert "# Q4 Architecture Sync!" in saved
    assert "[00:30] Let's ship the Mac mini server." in saved


def test_meetings_transcribe_endpoint_chunks_and_records_to_sink():
    recorded_meetings: list[MeetingEntry] = []

    class FakeSink:
        def record_transcription(self, *args, **kwargs):
            pass

        def record_cleanup(self, *args, **kwargs):
            pass

        def record_meeting(self, entry: MeetingEntry) -> None:
            if entry.audio_path and Path(entry.audio_path).exists():
                Path(entry.audio_path).unlink()
            recorded_meetings.append(entry)

        def close(self) -> None:
            pass

    asr = FakeAsrBackend(reply="Chunk transcript text.")
    cfg = ServerConfig(
        api_keys={"owk_chinmay": "chinmay"},
        asr_model_id="cohere-transcribe-2.0-6bit",
        max_meeting_upload_bytes=1024 * 1024,
    )
    client = TestClient(create_app(cfg, asr_backend=asr, cleanup_backend=None, transcript_sink=FakeSink()))

    wav = make_wav_bytes(1.2, freq_hz=440.0, amplitude=0.3)
    # Unauthenticated rejected
    assert client.post("/v1/meetings/transcribe", files={"file": ("sync.wav", wav, "audio/wav")}).status_code == 401

    resp = client.post(
        "/v1/meetings/transcribe",
        headers={"Authorization": "Bearer owk_chinmay"},
        files={"file": ("design_review.wav", wav, "audio/wav")},
        data={"title": "Design Review", "language": "en", "chunk_sec": "10"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "meeting.transcription"
    assert body["account"] == "chinmay"
    assert body["title"] == "Design Review"
    assert body["spoken_chunks"] == 1
    assert "[00:00] Chunk transcript text." in body["transcript"]
    assert body["vault_path"].startswith("accounts/chinmay/meetings/")
    assert len(recorded_meetings) == 1
    assert recorded_meetings[0].title == "Design Review"

    # save_to_vault=false skips sink recording
    r_nosave = client.post(
        "/meetings/transcribe",
        headers={"Authorization": "Bearer owk_chinmay"},
        files={"file": ("quick.wav", wav, "audio/wav")},
        data={"save_to_vault": "false"},
    )
    assert r_nosave.status_code == 200
    assert r_nosave.json()["vault_path"] is None
    assert len(recorded_meetings) == 1

    # Empty & oversized meeting upload bounds
    assert client.post(
        "/v1/meetings/transcribe",
        headers={"Authorization": "Bearer owk_chinmay"},
        files={"file": ("empty.wav", b"", "audio/wav")},
    ).status_code == 400
    assert client.post(
        "/v1/meetings/transcribe",
        headers={"Authorization": "Bearer owk_chinmay"},
        files={"file": ("big.wav", b"\x00" * (1024 * 1024 + 50), "audio/wav")},
    ).status_code == 413


def test_async_sink_flushes_meeting_immediately():
    flushed = []
    sink = AsyncTranscriptSink(flush_fn=lambda batch: flushed.extend(batch), coalesce_sec=5.0)
    try:
        sink.record_meeting(MeetingEntry("chinmay", "2026-12-10 15:00:00", "Blank", "   ", "cohere", "en", 0.0))
        sink.record_meeting(
            MeetingEntry("chinmay", "2026-12-10 15:00:00", "Standup", "[00:00] All green.", "cohere", "en", 30.0)
        )
    finally:
        sink.close()
    assert len(flushed) == 1
    assert isinstance(flushed[0], MeetingEntry)
