"""Behavior tests for local summarizer backend, /v1/summaries, /v1/summarizer/v1, and sibling .summary.md vault sync."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from fastapi.testclient import TestClient

from openwhispr_server.app import ServerConfig, create_app
from openwhispr_server.sink import (
    GitHubDeployKeyFlusher,
    MeetingEntry,
    NoteEntry,
    TranscriptEntry,
    sibling_summary_path,
)
from openwhispr_server.summarizer import (
    OpenAiProxySummarizerBackend,
    extract_people_from_summary,
    split_text_for_summary,
)
from test_server import FakeAsrBackend, FakeCleanupBackend
from test_sink_and_accounts import _init_bare_repo_with_seed


SAMPLE_SUMMARY = """## Summary
Team reviewed the Q4 rollout and agreed to stay on the M4 Mac mini.

## People Mentioned
- **Chinmay** — leading Mac mini deployment
- **Priya** — owning PostgreSQL connection pooling fix

## Key Topics
- Staging PostgreSQL pooling fix and Tailscale Funnel setup.

## Decisions
- Stay on cohere-transcribe-2.0-6bit.

## Action Items
- [ ] **Priya** — deploy pooling fix *(Thursday 5 PM)*

## Open Questions
- Whether SOC-2 logging is needed on staging."""


@dataclass
class FakeSummarizerBackend:
    model_id: str = "qwen3.5-4b-q4"
    reply: str = SAMPLE_SUMMARY
    calls: list[dict] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.calls = []

    def complete(self, messages: list[dict], *, temperature: float = 0.1, max_tokens: int = 1600) -> str:
        self.calls.append({"kind": "complete", "messages": messages, "temperature": temperature, "max_tokens": max_tokens})
        return self.reply

    def summarize(self, text: str, *, title: str = "", participants: list[str] | None = None) -> str:
        self.calls.append({"kind": "summarize", "text": text, "title": title, "participants": participants})
        return self.reply


def test_sibling_path_and_people_extraction_and_long_text_splitting():
    assert sibling_summary_path("accounts/chinmay/2026-12-10.md") == "accounts/chinmay/2026-12-10.summary.md"
    assert sibling_summary_path("accounts/chinmay/meetings/2026-12-10-1430-sync.md") == "accounts/chinmay/meetings/2026-12-10-1430-sync.summary.md"
    assert extract_people_from_summary(SAMPLE_SUMMARY) == ["Chinmay", "Priya"]
    assert extract_people_from_summary("## People Mentioned\n- Chinmay — host\n- Priya: backend\n") == ["Chinmay", "Priya"]
    assert extract_people_from_summary("## People Mentioned\n- None mentioned.\n") == []

    # Long text splits cleanly on line/paragraph boundaries under max_chars
    big = "\n\n".join(f"Paragraph {i}: " + ("word " * 80) for i in range(40))
    chunks = split_text_for_summary(big, max_chars=4000)
    assert len(chunks) >= 3
    assert all(len(c) <= 4500 for c in chunks)


def test_github_flusher_pushes_sibling_summaries_for_dictations_meetings_and_notes(tmp_path: Path):
    bare = _init_bare_repo_with_seed(tmp_path)
    summarizer = FakeSummarizerBackend()
    flusher = GitHubDeployKeyFlusher(str(bare), deploy_key_path="", summarizer_fn=summarizer.summarize)

    flusher([
        TranscriptEntry("chinmay", "2026-12-10 10:00:00", "Priya will ship the Postgres fix Thursday.", None, "cohere", "en", 2.0),
        MeetingEntry("chinmay", "2026-12-10 14:30:00", "Sprint Standup", "[00:00] Priya and Chinmay synced.", "cohere", "en", 65.0),
        NoteEntry("chinmay", "2026-12-10 15:00:00", "Brain Dump", "Raw messy notes about Priya.", SAMPLE_SUMMARY, "qwen3.5-4b-q4", "api"),
    ])

    verify = tmp_path / "verify_siblings"
    subprocess.run(["git", "clone", str(bare), str(verify)], check=True, capture_output=True)
    # 1. Existing files untouched
    assert (verify / "README.md").exists()
    assert (verify / "accounts/chinmay/2026-12-09.md").exists()
    # 2. Daily dictation + sibling summary
    assert (verify / "accounts/chinmay/2026-12-10.md").exists()
    day_sum = (verify / "accounts/chinmay/2026-12-10.summary.md").read_text(encoding="utf-8")
    assert "## People Mentioned" in day_sum
    assert "Priya" in day_sum
    # 3. Meeting + sibling summary
    assert (verify / "accounts/chinmay/meetings/2026-12-10-1430-sprint-standup.md").exists()
    mtg_sum = (verify / "accounts/chinmay/meetings/2026-12-10-1430-sprint-standup.summary.md").read_text(encoding="utf-8")
    assert "Sprint Standup" in mtg_sum
    assert "Priya" in mtg_sum
    # 4. Standalone unstructured note + sibling summary
    assert (verify / "accounts/chinmay/notes/2026-12-10-1500-brain-dump.md").exists()
    note_sum = (verify / "accounts/chinmay/notes/2026-12-10-1500-brain-dump.summary.md").read_text(encoding="utf-8")
    assert "Brain Dump" in note_sum
    assert "Priya" in note_sum


def test_summaries_and_dedicated_openai_summarizer_endpoints():
    recorded_notes: list[NoteEntry] = []

    class FakeSink:
        def record_transcription(self, *a, **kw): pass
        def record_cleanup(self, *a, **kw): pass
        def record_meeting(self, *a, **kw): pass
        def record_note(self, entry: NoteEntry) -> None:
            recorded_notes.append(entry)
        def close(self) -> None: pass

    asr = FakeAsrBackend()
    cleanup = FakeCleanupBackend(reply="Dictation cleaned.")
    summarizer = FakeSummarizerBackend(model_id="qwen3.5-4b-q4")
    cfg = ServerConfig(
        api_keys={"owk_chinmay": "chinmay", "owk_work": "work"},
        asr_model_id="cohere-transcribe-2.0-6bit",
        cleanup_model_id="openwhispr-text-edit-0.8b",
        summarizer_model_id="qwen3.5-4b-q4",
    )
    client = TestClient(
        create_app(cfg, asr_backend=asr, cleanup_backend=cleanup, summarizer_backend=summarizer, transcript_sink=FakeSink())
    )
    headers = {"Authorization": "Bearer owk_work"}

    # 1. Auth required
    assert client.post("/v1/summaries", json={"text": "hi"}).status_code == 401
    assert client.get("/v1/summarizer/v1/models").status_code == 401

    # 2. Dedicated OpenAI-compatible summarizer endpoint lists summarizer model + routes chat
    models_resp = client.get("/v1/summarizer/v1/models", headers=headers)
    assert models_resp.status_code == 200
    mids = [m["id"] for m in models_resp.json()["data"]]
    assert "qwen3.5-4b-q4" in mids and "meeting-summarizer" in mids
    assert "openwhispr-text-edit-0.8b" not in mids

    chat_resp = client.post(
        "/v1/summarizer/v1/chat/completions",
        headers=headers,
        json={"model": "qwen3.5-4b-q4", "messages": [{"role": "user", "content": "Summarize this."}]},
    )
    assert chat_resp.status_code == 200
    assert "Priya" in chat_resp.json()["choices"][0]["message"]["content"]

    # 3. Main /v1/chat/completions routes cleanup vs summarizer by model ID
    r_clean = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={"model": "openwhispr-text-edit-0.8b", "messages": [{"role": "user", "content": "clean"}]},
    )
    assert r_clean.json()["choices"][0]["message"]["content"] == "Dictation cleaned."
    r_sum_via_main = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={"model": "meeting-summarizer", "messages": [{"role": "user", "content": "summarize"}]},
    )
    assert "Priya" in r_sum_via_main.json()["choices"][0]["message"]["content"]

    # 4. Structured POST /v1/summaries with save_to_vault=true
    s_resp = client.post(
        "/v1/summaries",
        headers=headers,
        json={
            "title": "Vendor Sync",
            "text": "Chinmay and Priya agreed to ship Thursday.",
            "participants": ["Chinmay", "Priya"],
            "save_to_vault": True,
        },
    )
    assert s_resp.status_code == 200
    body = s_resp.json()
    assert body["object"] == "summary"
    assert body["account"] == "work"
    assert body["people"] == ["Chinmay", "Priya"]
    assert body["vault_raw_path"].startswith("accounts/work/notes/")
    assert body["vault_summary_path"].endswith(".summary.md")
    assert len(recorded_notes) == 1


def test_proxy_summarizer_handles_map_reduce_and_think_tags(monkeypatch):
    import httpx

    calls = []

    def fake_post(self, url, json=None):
        calls.append(json)
        req = httpx.Request("POST", url)
        return httpx.Response(
            200,
            request=req,
            json={"choices": [{"message": {"content": "<think>internal</think>\n" + SAMPLE_SUMMARY}}]},
        )

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    backend = OpenAiProxySummarizerBackend("qwen3.5-4b-q4", "http://127.0.0.1:8767", max_single_pass_chars=200)
    out = backend.summarize("A" * 150 + "\n\n" + "B" * 150, title="Long Call")
    assert "<think>" not in out
    assert "Priya" in out
    assert len(calls) == 3  # 2 map chunks + 1 reduce synthesis


def test_summarizer_streaming_501_note_sink_and_env_builder(monkeypatch):
    from openwhispr_server import app as app_mod
    from openwhispr_server.sink import AsyncTranscriptSink

    # 501 when summarizer not configured
    client_none = TestClient(create_app(ServerConfig(api_key="k"), asr_backend=FakeAsrBackend()))
    assert client_none.post("/v1/summaries", headers={"Authorization": "Bearer k"}, json={"text": "x"}).status_code == 501
    assert client_none.post("/v1/summarizer/v1/chat/completions", headers={"Authorization": "Bearer k"}, json={"messages": [{"role": "user", "content": "x"}]}).status_code == 501

    # Streaming SSE on /v1/summarizer/v1/chat/completions
    client_s = TestClient(
        create_app(
            ServerConfig(api_key="k", summarizer_model_id="qwen3.5-4b-q4"),
            asr_backend=FakeAsrBackend(),
            summarizer_backend=FakeSummarizerBackend(),
        )
    )
    s = client_s.post(
        "/v1/summarizer/v1/chat/completions",
        headers={"Authorization": "Bearer k"},
        json={"model": "qwen3.5-4b-q4", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
    )
    assert s.status_code == 200 and "data: [DONE]" in s.text

    # AsyncTranscriptSink.record_note flushes cleanly
    flushed = []
    sink = AsyncTranscriptSink(flush_fn=lambda b: flushed.extend(b), coalesce_sec=5.0)
    try:
        sink.record_note(NoteEntry("chinmay", "2026-12-10 15:00:00", "Empty", "  ", "  "))
        sink.record_note(NoteEntry("chinmay", "2026-12-10 15:00:00", "Idea", "Raw", SAMPLE_SUMMARY))
    finally:
        sink.close()
    assert len(flushed) == 1

    # build_app_from_env wires optional summarizer + cleanup cleanly
    monkeypatch.setenv("OPENWHISPR_API_KEY", "owk_env")
    monkeypatch.setenv("OPENWHISPR_CLEANUP_URL", "http://127.0.0.1:8766")
    monkeypatch.setenv("OPENWHISPR_SUMMARIZER_URL", "http://127.0.0.1:8767")
    monkeypatch.setenv("OPENWHISPR_SUMMARIZER_MODEL_ID", "qwen3.5-4b-q4")
    monkeypatch.delenv("OPENWHISPR_GITHUB_VAULT_REPO", raising=False)
    monkeypatch.setattr(app_mod, "SingleSlotMlxAsrBackend", lambda **kw: FakeAsrBackend())
    built = app_mod.build_app_from_env()
    assert built is not None

