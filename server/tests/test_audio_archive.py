"""Behavior tests for 24 kbps Opus audio archival alongside transcripts and sibling summaries."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

from fastapi.testclient import TestClient

from openwhispr_server.app import ServerConfig, create_app
from openwhispr_server.audio import MAX_ARCHIVE_AUDIO_BYTES, encode_wav_to_opus_file
from openwhispr_server.sink import (
    AsyncTranscriptSink,
    GitHubDeployKeyFlusher,
    MeetingEntry,
    TranscriptEntry,
    dictation_audio_rel_path,
    sibling_audio_path,
)
from test_server import FakeAsrBackend, make_wav_bytes
from test_sink_and_accounts import _init_bare_repo_with_seed
from test_summarizer import FakeSummarizerBackend


def test_encode_wav_to_opus_file_compacts_and_enforces_size_guard(tmp_path: Path):
    wav_path = tmp_path / "speech.wav"
    wav_path.write_bytes(make_wav_bytes(1.5, freq_hz=440.0, amplitude=0.3))

    ogg_path = encode_wav_to_opus_file(str(wav_path))
    assert ogg_path is not None
    try:
        data = Path(ogg_path).read_bytes()
        assert data.startswith(b"OggS")
        assert len(data) < wav_path.stat().st_size
    finally:
        if os.path.exists(ogg_path):
            os.remove(ogg_path)

    # Guard <= max_bytes: tiny cap rejects file and leaves zero temp files behind
    assert MAX_ARCHIVE_AUDIO_BYTES == 45 * 1024 * 1024
    too_big = encode_wav_to_opus_file(str(wav_path), max_bytes=128)
    assert too_big is None


def test_github_flusher_archives_dictation_and_meeting_opus_audio_and_cleans_temp_files(tmp_path: Path):
    assert sibling_audio_path("accounts/chinmay/meetings/2026-12-10-1430-sync.md") == (
        "accounts/chinmay/meetings/2026-12-10-1430-sync.ogg"
    )
    assert dictation_audio_rel_path("chinmay", "2026-12-10 14:30:05") == (
        "accounts/chinmay/audio/2026-12-10/143005.ogg"
    )

    bare = _init_bare_repo_with_seed(tmp_path)
    wav = tmp_path / "clip.wav"
    wav.write_bytes(make_wav_bytes(0.8, amplitude=0.3))
    ogg1 = encode_wav_to_opus_file(str(wav))
    ogg2 = encode_wav_to_opus_file(str(wav))
    ogg_mtg = encode_wav_to_opus_file(str(wav))
    assert ogg1 and ogg2 and ogg_mtg

    summarizer = FakeSummarizerBackend()
    flusher = GitHubDeployKeyFlusher(str(bare), deploy_key_path="", summarizer_fn=summarizer.summarize)
    flusher([
        TranscriptEntry("chinmay", "2026-12-10 14:30:05", "First clip.", None, "cohere", "en", 0.8, audio_path=ogg1),
        TranscriptEntry("chinmay", "2026-12-10 14:30:05", "Same second clip.", None, "cohere", "en", 0.8, audio_path=ogg2),
        MeetingEntry(
            "chinmay",
            "2026-12-10 14:35:00",
            "Sprint Sync",
            "[00:00] Chinmay and Priya synced.",
            "cohere",
            "en",
            60.0,
            audio_path=ogg_mtg,
        ),
    ])

    # Ephemeral audio temp files must be deleted immediately after push
    assert not os.path.exists(ogg1)
    assert not os.path.exists(ogg2)
    assert not os.path.exists(ogg_mtg)

    verify = tmp_path / "verify_audio"
    subprocess.run(["git", "clone", str(bare), str(verify)], check=True, capture_output=True)

    # Dictations: both .ogg files + links in YYYY-MM-DD.md + sibling YYYY-MM-DD.summary.md
    a1 = verify / "accounts/chinmay/audio/2026-12-10/143005.ogg"
    a2 = verify / "accounts/chinmay/audio/2026-12-10/143005-2.ogg"
    assert a1.exists() and a1.read_bytes().startswith(b"OggS")
    assert a2.exists() and a2.read_bytes().startswith(b"OggS")
    day_md = (verify / "accounts/chinmay/2026-12-10.md").read_text(encoding="utf-8")
    assert "[audio](./audio/2026-12-10/143005.ogg)" in day_md
    assert "[audio](./audio/2026-12-10/143005-2.ogg)" in day_md
    assert (verify / "accounts/chinmay/2026-12-10.summary.md").exists()

    # Meeting: sibling .ogg + link in .md + sibling .summary.md
    mtg_ogg = verify / "accounts/chinmay/meetings/2026-12-10-1435-sprint-sync.ogg"
    assert mtg_ogg.exists() and mtg_ogg.read_bytes().startswith(b"OggS")
    mtg_md = (verify / "accounts/chinmay/meetings/2026-12-10-1435-sprint-sync.md").read_text(encoding="utf-8")
    assert "[`2026-12-10-1435-sprint-sync.ogg`](./2026-12-10-1435-sprint-sync.ogg)" in mtg_md
    assert (verify / "accounts/chinmay/meetings/2026-12-10-1435-sprint-sync.summary.md").exists()


def test_async_sink_cleans_ephemeral_audio_on_error_eviction_and_blank_entries(tmp_path: Path):
    def make_temp(name: str) -> str:
        p = tmp_path / name
        p.write_bytes(b"OggS-fake")
        return str(p)

    f_blank = make_temp("blank.ogg")
    f_blank_mtg = make_temp("blank_mtg.ogg")
    f_evict = make_temp("evict.ogg")
    f_fail = make_temp("fail.ogg")

    def always_fail(_batch):
        raise RuntimeError("offline")

    sink = AsyncTranscriptSink(flush_fn=always_fail, coalesce_sec=0.02, max_pending=1)
    try:
        sink.record_transcription("chinmay", "   ", "cohere", "en", 1.0, audio_path=f_blank)
        sink.record_meeting(MeetingEntry("chinmay", "2026-12-10 15:00:00", "Empty", "  ", audio_path=f_blank_mtg))
        assert not os.path.exists(f_blank)
        assert not os.path.exists(f_blank_mtg)

        sink.record_transcription("chinmay", "first", "cohere", "en", 1.0, audio_path=f_evict)
        sink.record_transcription("chinmay", "second", "cohere", "en", 1.0, audio_path=f_fail)
        time.sleep(0.08)
    finally:
        sink.close()

    assert not os.path.exists(f_evict)
    assert not os.path.exists(f_fail)


def test_api_endpoints_archive_opus_audio_and_respect_max_size_guard():
    seen_asr: list[str | None] = []
    seen_meetings: list[MeetingEntry] = []

    class CaptureSink:
        def record_transcription(self, account, text, model, language, duration_sec, *, audio_path=None):
            seen_asr.append(audio_path)

        def record_cleanup(self, account, raw_text, cleaned_text):
            pass

        def record_meeting(self, entry: MeetingEntry) -> None:
            seen_meetings.append(entry)

        def record_note(self, entry) -> None:
            pass

        def close(self) -> None:
            pass

    cfg = ServerConfig(
        api_keys={"owk_chinmay": "chinmay"},
        asr_model_id="cohere-transcribe-2.0-6bit",
        summarizer_model_id="gemma3-4b-q4",
    )
    client = TestClient(
        create_app(
            cfg,
            asr_backend=FakeAsrBackend(reply="Hello world from dictation."),
            summarizer_backend=FakeSummarizerBackend(),
            transcript_sink=CaptureSink(),
        )
    )
    headers = {"Authorization": "Bearer owk_chinmay"}
    wav = make_wav_bytes(1.0, amplitude=0.3)

    # 1. Small dictation archives compact Opus .ogg
    r_asr = client.post("/v1/audio/transcriptions", headers=headers, files={"file": ("d.wav", wav, "audio/wav")})
    assert r_asr.status_code == 200
    assert len(seen_asr) == 1 and seen_asr[0] is not None
    try:
        assert Path(seen_asr[0]).read_bytes().startswith(b"OggS")
    finally:
        os.remove(seen_asr[0])

    # 2. Meeting archives sibling .ogg and returns vault_audio_path
    r_mtg = client.post(
        "/v1/meetings/transcribe",
        headers=headers,
        files={"file": ("sync.wav", wav, "audio/wav")},
        data={"title": "Weekly Sync"},
    )
    assert r_mtg.status_code == 200
    body = r_mtg.json()
    assert body["vault_audio_path"] == sibling_audio_path(body["vault_path"])
    assert len(seen_meetings) == 1 and seen_meetings[0].audio_path is not None
    try:
        assert Path(seen_meetings[0].audio_path).read_bytes().startswith(b"OggS")
    finally:
        os.remove(seen_meetings[0].audio_path)

    # 3. Size guard exceeded -> transcription still returns 200, vault_audio_path is None
    tiny_cfg = ServerConfig(
        api_keys={"owk_chinmay": "chinmay"},
        asr_model_id="cohere-transcribe-2.0-6bit",
        max_archive_audio_bytes=64,
    )
    seen_meetings.clear()
    tiny_client = TestClient(create_app(tiny_cfg, asr_backend=FakeAsrBackend(reply="Long call."), transcript_sink=CaptureSink()))
    r_guard = tiny_client.post(
        "/v1/meetings/transcribe",
        headers=headers,
        files={"file": ("big.wav", wav, "audio/wav")},
        data={"title": "Huge Call"},
    )
    assert r_guard.status_code == 200
    assert r_guard.json()["vault_audio_path"] is None
    assert len(seen_meetings) == 1 and seen_meetings[0].audio_path is None
