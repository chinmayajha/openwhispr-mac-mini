"""Behavior tests pinning the OpenWhispr Desktop + Android Voice Keyboard API contract."""

from __future__ import annotations

import io
import json
import math
import struct
import wave
from dataclasses import dataclass

import httpx
import pytest
from fastapi.testclient import TestClient

from openwhispr_server.app import ServerConfig, config_from_env, create_app, flatten_content
from openwhispr_server.audio import AudioAnalysis, analyze_wav_silence, transcode_to_wav_16k
from openwhispr_server.auth import SlidingWindowRateLimiter, verify_api_token
from openwhispr_server.backends import (
    DEFAULT_ASR_CATALOG,
    OpenAiProxyCleanupBackend,
    SingleSlotMlxAsrBackend,
    build_generate_kwargs,
    extract_text,
    is_hindi_language,
    parse_hotwords,
    strip_think_tags,
)


def make_wav_bytes(duration_sec: float = 0.5, freq_hz: float = 440.0, amplitude: float = 0.25) -> bytes:
    sr = 16000
    n = int(sr * duration_sec)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n):
            sample = int(32767 * amplitude * math.sin(2.0 * math.pi * freq_hz * i / sr))
            frames += struct.pack("<h", sample)
        wf.writeframes(bytes(frames))
    return buf.getvalue()


@dataclass
class FakeAsrBackend:
    calls: list[dict] = None  # type: ignore[assignment]
    reply: str = "Hello from Apple Silicon MLX."

    def __post_init__(self) -> None:
        self.calls = []

    def list_model_ids(self) -> list[str]:
        return ["cohere-transcribe-2.0-6bit", "whisper-1", "qwen3-asr-1.7b-6bit"]

    def transcribe(
        self,
        wav_path: str,
        *,
        model: str | None = None,
        language: str | None = None,
        prompt: str | None = None,
    ) -> str:
        self.calls.append({"wav_path": wav_path, "model": model, "language": language, "prompt": prompt})
        return self.reply


@dataclass
class FakeCleanupBackend:
    model_id: str = "openwhispr-text-edit-0.8b"
    calls: list[dict] = None  # type: ignore[assignment]
    reply: str = "Cleaned dictation text."

    def __post_init__(self) -> None:
        self.calls = []

    def complete(
        self,
        messages: list[dict],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> str:
        self.calls.append({"messages": messages, "temperature": temperature, "max_tokens": max_tokens})
        return self.reply


@pytest.fixture
def fake_stack():
    asr = FakeAsrBackend()
    cleanup = FakeCleanupBackend()
    cfg = ServerConfig(
        api_key="owk_super_secret_test_key",
        asr_model_id="cohere-transcribe-2.0-6bit",
        cleanup_model_id="openwhispr-text-edit-0.8b",
        max_upload_bytes=1024 * 1024,
        rate_limit_rpm=30,
    )
    app = create_app(cfg, asr_backend=asr, cleanup_backend=cleanup)
    return TestClient(app), asr, cleanup, cfg


AUTH = {"Authorization": "Bearer owk_super_secret_test_key"}


def test_health_is_public_and_minimal(fake_stack):
    client, *_ = fake_stack
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


@pytest.mark.parametrize("path", ["/v1/models", "/models"])
def test_models_requires_auth_and_lists_aliases(fake_stack, path):
    client, *_ = fake_stack
    assert client.get(path).status_code == 401
    assert client.get(path, headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert verify_api_token("", "Bearer x", None) is False

    resp = client.get(path, headers=AUTH, follow_redirects=False)
    assert resp.status_code == 200
    ids = {m["id"] for m in resp.json()["data"]}
    assert {"cohere-transcribe-2.0-6bit", "whisper-1", "qwen3-asr-1.7b-6bit", "openwhispr-text-edit-0.8b", "dictation-cleanup"}.issubset(ids)


def test_x_api_key_header_and_forwarded_client_key(fake_stack):
    client, *_ = fake_stack
    resp = client.get(
        "/v1/models",
        headers={"x-api-key": "owk_super_secret_test_key", "cf-connecting-ip": "203.0.113.5"},
    )
    assert resp.status_code == 200


@pytest.mark.parametrize("path", ["/v1/audio/transcriptions", "/audio/transcriptions"])
def test_transcribe_speech_wav_returns_openai_json(fake_stack, path):
    client, asr, _, _ = fake_stack
    wav = make_wav_bytes(0.4, freq_hz=440.0, amplitude=0.3)
    resp = client.post(
        path,
        headers=AUTH,
        files={"file": ("audio.wav", wav, "audio/wav")},
        data={"model": "cohere-transcribe-2.0-6bit", "language": "en", "prompt": "OpenWhispr, Mozark"},
        follow_redirects=False,
    )
    assert resp.status_code == 200
    assert resp.json()["text"] == "Hello from Apple Silicon MLX."
    assert len(asr.calls) == 1
    assert asr.calls[0]["model"] == "cohere-transcribe-2.0-6bit"
    assert asr.calls[0]["language"] == "en"
    assert asr.calls[0]["prompt"] == "OpenWhispr, Mozark"


def test_transcribe_formats_and_error_bounds(fake_stack):
    client, *_ = fake_stack
    wav = make_wav_bytes(0.4, freq_hz=440.0, amplitude=0.3)

    r_text = client.post(
        "/v1/audio/transcriptions",
        headers=AUTH,
        files={"file": ("clip.wav", wav, "audio/wav")},
        data={"response_format": "text"},
    )
    assert r_text.status_code == 200
    assert r_text.text.strip() == "Hello from Apple Silicon MLX."

    r_verb = client.post(
        "/v1/audio/transcriptions",
        headers=AUTH,
        files={"file": ("clip.wav", wav, "audio/wav")},
        data={"response_format": "verbose_json", "language": "en"},
    )
    assert r_verb.status_code == 200
    assert r_verb.json()["duration"] >= 0.3

    r_empty = client.post("/v1/audio/transcriptions", headers=AUTH, files={"file": ("empty.wav", b"", "audio/wav")})
    assert r_empty.status_code == 400


def test_silent_wav_short_circuits_without_calling_model(fake_stack):
    client, asr, _, _ = fake_stack
    silent = make_wav_bytes(1.0, freq_hz=440.0, amplitude=0.0)
    resp = client.post(
        "/v1/audio/transcriptions",
        headers=AUTH,
        files={"file": ("silent.wav", silent, "audio/wav")},
    )
    assert resp.status_code == 200
    assert resp.json()["text"] == ""
    assert len(asr.calls) == 0


def test_transcribe_rejects_unauthenticated_and_oversized_upload(fake_stack):
    client, *_ = fake_stack
    wav = make_wav_bytes(0.2, amplitude=0.2)
    assert client.post("/v1/audio/transcriptions", files={"file": ("a.wav", wav, "audio/wav")}).status_code == 401

    huge = b"\x00" * (1024 * 1024 + 10)
    resp = client.post(
        "/v1/audio/transcriptions",
        headers=AUTH,
        files={"file": ("huge.wav", huge, "audio/wav")},
    )
    assert resp.status_code == 413


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/chat/completions"])
def test_chat_completions_non_streaming_and_streaming(fake_stack, path):
    client, _, cleanup, _ = fake_stack
    body = {
        "model": "openwhispr-text-edit-0.8b",
        "messages": [
            {"role": "system", "content": "Clean up this dictated transcript."},
            {"role": "user", "content": [{"type": "text", "text": "<transcript>um hello</transcript>"}]},
        ],
        "temperature": 0.0,
    }
    assert client.post(path, json=body).status_code == 401

    resp = client.post(path, headers=AUTH, json=body, follow_redirects=False)
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "Cleaned dictation text."

    stream_resp = client.post(path, headers=AUTH, json={**body, "stream": True})
    assert stream_resp.status_code == 200
    assert "text/event-stream" in stream_resp.headers["content-type"]
    lines = [ln for ln in stream_resp.text.splitlines() if ln.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    assert json.loads(lines[0].removeprefix("data: "))["choices"][0]["delta"]["content"] == "Cleaned dictation text."
    assert len(cleanup.calls) == 2


def test_chat_completions_returns_501_when_cleanup_disabled():
    asr = FakeAsrBackend()
    cfg = ServerConfig(api_key="k", cleanup_model_id=None)
    client = TestClient(create_app(cfg, asr_backend=asr, cleanup_backend=None))
    resp = client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer k"},
        json={"model": "openwhispr-text-edit-0.8b", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 501


def test_rate_limiter_sliding_window_and_unlimited():
    lim = SlidingWindowRateLimiter(max_requests=2, window_sec=10.0)
    assert lim.allow("ip1", now=0.0) is True
    assert lim.allow("ip1", now=1.0) is True
    assert lim.allow("ip1", now=2.0) is False
    assert lim.allow("ip1", now=11.0) is True
    assert SlidingWindowRateLimiter(max_requests=0).allow("ip1") is True

    asr = FakeAsrBackend()
    cfg = ServerConfig(api_key="k", rate_limit_rpm=1)
    client = TestClient(create_app(cfg, asr_backend=asr, cleanup_backend=None))
    assert client.get("/v1/models", headers={"Authorization": "Bearer k"}).status_code == 200
    assert client.get("/v1/models", headers={"Authorization": "Bearer k"}).status_code == 429


def test_audio_silence_and_invalid_transcode(tmp_path):
    s_path = tmp_path / "silent.wav"
    t_path = tmp_path / "tone.wav"
    s_path.write_bytes(make_wav_bytes(0.5, amplitude=0.0))
    t_path.write_bytes(make_wav_bytes(0.5, amplitude=0.2))

    s_info: AudioAnalysis = analyze_wav_silence(str(s_path))
    t_info: AudioAnalysis = analyze_wav_silence(str(t_path))
    assert s_info.is_silent is True
    assert t_info.is_silent is False

    with pytest.raises(Exception):
        transcode_to_wav_16k(b"not-valid-audio-data", ".webm")


def test_single_slot_asr_swaps_on_hindi_and_model_choice():
    loaded_repos: list[str] = []

    class FakeModel:
        def __init__(self, repo: str) -> None:
            self.repo = repo
            self.last_kwargs: dict = {}

        def generate(self, audio, language=None, transcript_mode="verbatim", hotwords=None):
            self.last_kwargs = {"language": language, "transcript_mode": transcript_mode, "hotwords": hotwords}
            return type("Out", (), {"text": f"{self.repo}:{language}:{hotwords}"})()

    def fake_loader(repo: str):
        loaded_repos.append(repo)
        return FakeModel(repo)

    backend = SingleSlotMlxAsrBackend(loader=fake_loader, preload=True)
    assert loaded_repos == ["mlx-community/cohere-transcribe-2.0-6bit"]

    # English uses preloaded Cohere without reloading
    out_en = backend.transcribe("a.wav", language="en")
    assert "cohere-transcribe-2.0-6bit:en" in out_en
    assert len(loaded_repos) == 1

    # Hindi automatically swaps single slot to Qwen3-ASR + forwards hotwords
    out_hi = backend.transcribe("b.wav", language="hi", prompt="Chinmay, Mozark")
    assert "Qwen3-ASR-1.7B-6bit:Hindi:['Chinmay', 'Mozark']" in out_hi
    assert loaded_repos == [
        "mlx-community/cohere-transcribe-2.0-6bit",
        "mlx-community/Qwen3-ASR-1.7B-6bit",
    ]

    # Explicit nano model swaps slot cleanly
    out_nano = backend.transcribe("c.wav", model="cohere-transcribe-2.0-nano-6bit", language="en-IN")
    assert "cohere-transcribe-2.0-nano-6bit:en" in out_nano
    assert "cohere-transcribe-2.0-nano-6bit" in backend.list_model_ids()

    with pytest.raises(ValueError):
        SingleSlotMlxAsrBackend(default_model_id="nonexistent", loader=fake_loader)


def test_backend_helpers_and_proxy_cleanup(monkeypatch):
    assert extract_text(None) == ""
    assert extract_text(" hi ") == "hi"
    assert extract_text({"text": " ok "}) == "ok"
    assert extract_text(type("R", (), {"text": " obj "})()) == "obj"
    assert parse_hotwords(None) is None
    assert parse_hotwords("OpenWhispr, Mozark\nNginx") == ["OpenWhispr", "Mozark", "Nginx"]
    assert strip_think_tags("<think>plan</think>\nFinal text") == "Final text"
    assert is_hindi_language("hi-IN") is True
    assert is_hindi_language("en") is False
    assert flatten_content(42) == "42"

    kw = build_generate_kwargs(DEFAULT_ASR_CATALOG["cohere-transcribe-2.0-6bit-clean"], {"transcript_mode"}, "xx", None)
    assert kw == {"language": "auto", "transcript_mode": "clean"}

    def fake_post(self, url, json=None):
        req = httpx.Request("POST", url)
        return httpx.Response(
            200,
            request=req,
            json={"choices": [{"message": {"content": "<think>x</think>Cleaned!"}}]},
        )

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    proxy = OpenAiProxyCleanupBackend("openwhispr-text-edit-0.8b", "http://127.0.0.1:8766")
    assert proxy.complete([{"role": "user", "content": "hi"}]) == "Cleaned!"


def test_config_from_env_validates_key():
    with pytest.raises(RuntimeError):
        config_from_env({})
    cfg, asr_id, url = config_from_env({
        "OPENWHISPR_API_KEY": "owk_123",
        "OPENWHISPR_CLEANUP_URL": "http://127.0.0.1:8766",
    })
    assert cfg.api_key == "owk_123"
    assert asr_id == "cohere-transcribe-2.0-6bit"
    assert url == "http://127.0.0.1:8766"
