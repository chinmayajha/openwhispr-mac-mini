"""Behavior tests for multi-account auth, path-traversal defense, and async transcript coalescing sink."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from fastapi.testclient import TestClient

from openwhispr_server.app import ServerConfig, _build_sink_from_env, config_from_env, create_app
from openwhispr_server.auth import authenticate_account, parse_api_keys, sanitize_account_name
from openwhispr_server.sink import (
    AsyncTranscriptSink,
    GitHubDeployKeyFlusher,
    TranscriptEntry,
    extract_transcript_tag,
    format_markdown_entry,
)
from test_server import FakeAsrBackend, FakeCleanupBackend, make_wav_bytes


def test_parse_api_keys_supports_multi_account_and_rejects_traversal():
    keys = parse_api_keys("owk_legacy", "work:owk_work, ../../evil:owk_bad, android:owk_and", default_account="chinmay")
    assert keys["owk_legacy"] == "chinmay"
    assert keys["owk_work"] == "work"
    assert keys["owk_and"] == "android"
    assert sanitize_account_name("../../evil") == "evil"
    assert sanitize_account_name("!!!") == "default"
    assert authenticate_account(keys, "Bearer owk_work", None) == "work"
    assert authenticate_account(keys, "Bearer wrong", None) is None


def test_extract_transcript_tag_and_markdown_formatting():
    msgs = [
        {"role": "system", "content": "Clean up."},
        {"role": "user", "content": "<transcript>\num hello world\n</transcript>"},
    ]
    assert extract_transcript_tag(msgs) == "um hello world"
    assert extract_transcript_tag([{"role": "user", "content": "plain chat"}]) is None

    entry = TranscriptEntry(
        account="chinmay",
        timestamp_utc="2026-12-10 13:00:00",
        raw_text="um hello world",
        cleaned_text="Hello world.",
        model="cohere-transcribe-2.0-6bit",
        language="en",
        duration_sec=2.4,
    )
    md = format_markdown_entry(entry)
    assert "## 13:00:00 UTC" in md
    assert "Hello world." in md
    assert "> _Raw ASR:_ um hello world" in md


def test_async_sink_coalesces_transcription_and_cleanup_per_account():
    flushed: list[list[TranscriptEntry]] = []

    def fake_flush(batch: list[TranscriptEntry]) -> None:
        flushed.append(list(batch))

    sink = AsyncTranscriptSink(flush_fn=fake_flush, coalesce_sec=0.05)
    try:
        sink.record_transcription("chinmay", "um move to tuesday no thursday", "cohere-6bit", "en", 3.1)
        sink.record_cleanup("chinmay", "um move to tuesday no thursday", "Move to Thursday.")
        sink.record_transcription("work", "Deploy the staging branch.", "cohere-6bit", "en", 1.8)
        time.sleep(0.25)
    finally:
        sink.close()

    flat = [e for batch in flushed for e in batch]
    assert len(flat) == 2
    by_acct = {e.account: e for e in flat}
    assert by_acct["chinmay"].cleaned_text == "Move to Thursday."
    assert by_acct["chinmay"].raw_text == "um move to tuesday no thursday"
    assert by_acct["work"].cleaned_text is None
    assert by_acct["work"].raw_text == "Deploy the staging branch."


def test_multi_account_server_routes_whoami_and_records_segregated_entries():
    recorded: list[tuple[str, str, str | None]] = []

    class FakeSink:
        def record_transcription(self, account, text, model, language, duration_sec, *, audio_path=None):
            if audio_path and Path(audio_path).exists():
                Path(audio_path).unlink()
            recorded.append(("asr", account, text))

        def record_cleanup(self, account, raw_text, cleaned_text):
            recorded.append(("cleanup", account, cleaned_text))

    asr = FakeAsrBackend(reply="um hello from android")
    cleanup = FakeCleanupBackend(reply="Hello from Android.")
    cfg = ServerConfig(
        api_key="",
        api_keys={"owk_chinmay": "chinmay", "owk_android": "android"},
        asr_model_id="cohere-transcribe-2.0-6bit",
        cleanup_model_id="openwhispr-text-edit-0.8b",
    )
    client = TestClient(create_app(cfg, asr_backend=asr, cleanup_backend=cleanup, transcript_sink=FakeSink()))

    assert client.get("/v1/whoami", headers={"Authorization": "Bearer owk_android"}).json() == {"account": "android"}
    assert client.get("/v1/whoami", headers={"Authorization": "Bearer owk_chinmay"}).json() == {"account": "chinmay"}

    wav = make_wav_bytes(0.4, amplitude=0.3)
    r1 = client.post(
        "/v1/audio/transcriptions",
        headers={"Authorization": "Bearer owk_android"},
        files={"file": ("a.wav", wav, "audio/wav")},
    )
    assert r1.status_code == 200

    r2 = client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer owk_android"},
        json={
            "model": "openwhispr-text-edit-0.8b",
            "messages": [{"role": "user", "content": "<transcript>\num hello from android\n</transcript>"}],
        },
    )
    assert r2.status_code == 200
    assert recorded == [
        ("asr", "android", "um hello from android"),
        ("cleanup", "android", "Hello from Android."),
    ]


def _init_bare_repo_with_seed(tmp_path: Path) -> Path:
    bare = tmp_path / "vault.git"
    subprocess.run(["git", "init", "--bare", "-b", "main", str(bare)], check=True, capture_output=True)
    seed = tmp_path / "seed"
    subprocess.run(["git", "clone", str(bare), str(seed)], check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=seed, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=seed, check=True)
    (seed / "README.md").write_text("# Vault\n", encoding="utf-8")
    old_day = seed / "accounts" / "chinmay" / "2026-12-09.md"
    old_day.parent.mkdir(parents=True, exist_ok=True)
    old_day.write_text("# Dictations — chinmay — 2026-12-09\n\nEarlier entry.\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=seed, check=True)
    subprocess.run(["git", "commit", "-m", "seed"], cwd=seed, check=True, capture_output=True)
    subprocess.run(["git", "push", "-u", "origin", "main"], cwd=seed, check=True, capture_output=True)
    return bare


def test_github_deploy_key_flusher_preserves_existing_files_and_appends(tmp_path: Path):
    bare = _init_bare_repo_with_seed(tmp_path)
    flusher = GitHubDeployKeyFlusher(str(bare), deploy_key_path="")
    flusher([])  # empty batch is a clean no-op

    # Batch 1: new day for chinmay + new account android
    flusher([
        TranscriptEntry("chinmay", "2026-12-10 10:00:00", "um first one", "First one.", "cohere-6bit", "en", 1.5),
        TranscriptEntry("android", "2026-12-10 10:01:00", "From phone.", None, "cohere-6bit", "en", 1.0),
    ])
    # Batch 2: append to chinmay's existing 2026-12-10 file
    flusher([
        TranscriptEntry("chinmay", "2026-12-10 10:05:00", "Second one.", None, "cohere-6bit", "en", 2.0),
    ])

    verify = tmp_path / "verify"
    subprocess.run(["git", "clone", str(bare), str(verify)], check=True, capture_output=True)
    assert (verify / "README.md").read_text(encoding="utf-8") == "# Vault\n"
    assert "Earlier entry." in (verify / "accounts/chinmay/2026-12-09.md").read_text(encoding="utf-8")
    day10 = (verify / "accounts/chinmay/2026-12-10.md").read_text(encoding="utf-8")
    assert "First one." in day10
    assert "> _Raw ASR:_ um first one" in day10
    assert "Second one." in day10
    assert "From phone." in (verify / "accounts/android/2026-12-10.md").read_text(encoding="utf-8")

    # Verify deploy key env wiring
    ssh_env = GitHubDeployKeyFlusher("git@github.com:x/y.git", deploy_key_path="/tmp/my key")._git_env()
    assert "IdentitiesOnly=yes" in ssh_env["GIT_SSH_COMMAND"]
    assert "'/tmp/my key'" in ssh_env["GIT_SSH_COMMAND"]


def test_async_sink_handles_errors_standalone_cleanup_and_env_builder():
    seen: list[str] = []
    attempts = 0

    def flaky_flush(batch: list[TranscriptEntry]) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("transient network error")
        seen.extend(e.cleaned_text or e.raw_text for e in batch)

    sink = AsyncTranscriptSink(flush_fn=flaky_flush, coalesce_sec=0.02, max_pending=2)
    try:
        sink.record_transcription("chinmay", "   ", "m", "en", 0.5)  # blank ignored
        sink.record_cleanup("chinmay", "raw", "   ")  # blank ignored
        sink.record_cleanup("chinmay", "dropped", "First fails")
        time.sleep(0.08)
        sink.record_transcription("chinmay", "evicted1", "m", "en", 0.5)
        sink.record_transcription("chinmay", "kept2", "m", "en", 0.5)
        sink.record_transcription("chinmay", "kept3", "m", "en", 0.5)
        time.sleep(0.08)
    finally:
        sink.close()

    assert attempts >= 2
    assert "kept3" in seen

    assert _build_sink_from_env({}) is None
    env_sink = _build_sink_from_env({"OPENWHISPR_GITHUB_VAULT_REPO": "git@github.com:u/r.git"})
    assert env_sink is not None
    env_sink.close()

    cfg, _, _ = config_from_env({"OPENWHISPR_API_KEYS": "alice:owk_a,bob:owk_b"})
    assert cfg.api_keys == {"owk_a": "alice", "owk_b": "bob"}

