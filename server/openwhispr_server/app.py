"""FastAPI OpenAI-compatible server for OpenWhispr Desktop and Android Voice Keyboard."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from openwhispr_server.audio import (
    MAX_ARCHIVE_AUDIO_BYTES,
    WavChunk,
    analyze_wav_silence,
    encode_wav_to_opus_file,
    split_wav_chunks,
    transcode_file_to_wav_16k,
    transcode_to_wav_16k,
)
from openwhispr_server.auth import (
    SlidingWindowRateLimiter,
    authenticate_account,
    parse_api_keys,
    sanitize_account_name,
)
from openwhispr_server.backends import (
    AsrBackend,
    CleanupBackend,
    OpenAiProxyCleanupBackend,
    SingleSlotMlxAsrBackend,
)
from openwhispr_server.sink import (
    AsyncTranscriptSink,
    GitHubDeployKeyFlusher,
    MeetingEntry,
    NoteEntry,
    TranscriptSink,
    extract_transcript_tag,
    format_duration,
    meeting_rel_path,
    note_rel_path,
    sibling_audio_path,
    sibling_summary_path,
    utc_now,
)
from openwhispr_server.summarizer import (
    OpenAiProxySummarizerBackend,
    SummarizerBackend,
    extract_people_from_summary,
)

logger = logging.getLogger("openwhispr_server")


@dataclass(frozen=True)
class ServerConfig:
    api_key: str = ""
    api_keys: dict[str, str] | None = None
    default_account: str = "chinmay"
    asr_model_id: str = "cohere-transcribe-2.0-6bit"
    cleanup_model_id: str | None = "openwhispr-text-edit-0.8b"
    cleanup_aliases: tuple[str, ...] = ("dictation-cleanup",)
    summarizer_model_id: str | None = None
    summarizer_aliases: tuple[str, ...] = ("meeting-summarizer", "summarizer")
    max_upload_bytes: int = 25 * 1024 * 1024
    max_meeting_upload_bytes: int = 250 * 1024 * 1024
    max_archive_audio_bytes: int = MAX_ARCHIVE_AUDIO_BYTES
    rate_limit_rpm: int = 120


def _resolve_api_keys(config: ServerConfig) -> dict[str, str]:
    keys: dict[str, str] = {}
    if config.api_key:
        keys[config.api_key] = sanitize_account_name(config.default_account)
    if config.api_keys:
        keys.update({k: sanitize_account_name(v) for k, v in config.api_keys.items() if k})
    return keys


class ChatMessage(BaseModel):
    role: str
    content: Any


class ChatCompletionRequest(BaseModel):
    model: str = "openwhispr-text-edit-0.8b"
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float = 0.0
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    stream: bool = False


class SummaryRequest(BaseModel):
    text: str = Field(min_length=1)
    title: str = ""
    participants: list[str] | None = None
    save_to_vault: bool = False
    source: str = "api"


def _client_key(request: Request) -> str:
    forwarded = request.headers.get("cf-connecting-ip") or request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _models_list_response(ids: list[str]) -> dict[str, Any]:
    now = int(time.time())
    unique_ids = list(dict.fromkeys(i for i in ids if i))
    return {
        "object": "list",
        "data": [
            {"id": mid, "object": "model", "created": now, "owned_by": "self-hosted"}
            for mid in unique_ids
        ],
    }


def _summarizer_model_ids(config: ServerConfig) -> list[str]:
    if not config.summarizer_model_id:
        return []
    return [config.summarizer_model_id, *config.summarizer_aliases]


def _build_models_payload(
    config: ServerConfig, asr_backend: AsrBackend, has_cleanup: bool, has_summarizer: bool = False
) -> dict[str, Any]:
    ids = list(asr_backend.list_model_ids())
    if has_cleanup and config.cleanup_model_id:
        ids.extend([config.cleanup_model_id, *config.cleanup_aliases])
    if has_summarizer:
        ids.extend(_summarizer_model_ids(config))
    return _models_list_response(ids)


def _format_transcription(text: str, response_format: str, duration: float, language: str | None):
    fmt = (response_format or "json").lower().strip()
    if fmt == "text":
        return PlainTextResponse(text)
    if fmt == "verbose_json":
        return JSONResponse({
            "task": "transcribe",
            "language": language or "en",
            "duration": duration,
            "text": text,
        })
    return JSONResponse({"text": text, "object": "transcription"})


def _build_chat_response(model_id: str, text: str) -> dict[str, Any]:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_id,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


def _stream_chat_sse(model_id: str, text: str):
    cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
    created = int(time.time())
    chunk_data = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_id,
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}],
    }
    stop_chunk = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_id,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    yield f"data: {json.dumps(chunk_data)}\n\n"
    yield f"data: {json.dumps(stop_chunk)}\n\n"
    yield "data: [DONE]\n\n"


def flatten_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
        return "\n".join(parts)
    return str(content)


async def _read_bounded_upload(file: UploadFile, max_bytes: int) -> bytes:
    raw = await file.read(max_bytes + 1)
    if not raw:
        raise HTTPException(status_code=400, detail="Empty audio upload")
    if len(raw) > max_bytes:
        raise HTTPException(status_code=413, detail="Audio file exceeds upload size limit")
    return raw


def _remove_if_exists(path: str | None) -> None:
    if path and os.path.exists(path):
        os.remove(path)


def _try_encode_opus(wav_path: str, max_bytes: int) -> str | None:
    try:
        return encode_wav_to_opus_file(wav_path, max_bytes=max_bytes)
    except Exception as exc:  # noqa: BLE001 — audio archival never breaks transcription
        logger.warning("Opus archival encoding failed: %s", exc)
        return None


async def _spool_bounded_upload(file: UploadFile, max_bytes: int, suffix: str) -> str:
    safe_suffix = suffix if suffix.startswith(".") and len(suffix) <= 10 else ".bin"
    fd, path = tempfile.mkstemp(prefix="ow_mtg_in_", suffix=safe_suffix)
    written = 0
    try:
        with os.fdopen(fd, "wb") as handle:
            while chunk := await file.read(1024 * 1024):
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(status_code=413, detail="Meeting audio exceeds upload size limit")
                handle.write(chunk)
        if written == 0:
            raise HTTPException(status_code=400, detail="Empty audio upload")
        return path
    except Exception:
        _remove_if_exists(path)
        raise


def _format_segments(segments: list[dict[str, Any]]) -> str:
    return "\n\n".join(f"[{format_duration(seg['start'])}] {seg['text']}" for seg in segments)


def _meeting_response(
    entry: MeetingEntry,
    *,
    total_chunks: int,
    spoken_chunks: int,
    vault_path: str | None,
    has_summarizer: bool,
    has_audio: bool,
    segments: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "object": "meeting.transcription",
        "account": entry.account,
        "title": entry.title,
        "duration": entry.duration_sec,
        "chunks": total_chunks,
        "spoken_chunks": spoken_chunks,
        "model": entry.model,
        "vault_path": vault_path,
        "vault_summary_path": sibling_summary_path(vault_path) if (vault_path and has_summarizer) else None,
        "vault_audio_path": sibling_audio_path(vault_path) if (vault_path and has_audio) else None,
        "transcript": entry.transcript,
        "segments": segments,
    }


class _ApiRuntime:
    def __init__(
        self,
        config: ServerConfig,
        asr_backend: AsrBackend,
        cleanup_backend: CleanupBackend | None,
        summarizer_backend: SummarizerBackend | None = None,
        transcript_sink: TranscriptSink | None = None,
    ) -> None:
        self.config = config
        self.api_keys = _resolve_api_keys(config)
        self.asr = asr_backend
        self.cleanup = cleanup_backend
        self.summarizer = summarizer_backend
        self.sink = transcript_sink
        self.limiter = SlidingWindowRateLimiter(config.rate_limit_rpm, window_sec=60.0)
        self.gpu_lock = asyncio.Lock()
        self.summarizer_lock = asyncio.Lock()

    def _is_summarizer_model(self, model: str) -> bool:
        return self.summarizer is not None and model in set(_summarizer_model_ids(self.config))

    def guard(self, request: Request, authorization: str | None, x_api_key: str | None) -> str:
        account = authenticate_account(self.api_keys, authorization, x_api_key)
        if account is None:
            raise HTTPException(
                status_code=401,
                detail="Invalid or missing API key",
                headers={"WWW-Authenticate": "Bearer"},
            )
        if not self.limiter.allow(_client_key(request)):
            raise HTTPException(status_code=429, detail="Rate limit exceeded")
        return account

    async def health(self) -> dict[str, str]:
        return {"status": "ok"}

    async def whoami(
        self,
        request: Request,
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None, alias="x-api-key"),
    ) -> dict[str, str]:
        return {"account": self.guard(request, authorization, x_api_key)}

    async def list_models(
        self,
        request: Request,
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None, alias="x-api-key"),
    ) -> dict[str, Any]:
        self.guard(request, authorization, x_api_key)
        return _build_models_payload(self.config, self.asr, self.cleanup is not None, self.summarizer is not None)

    async def list_summarizer_models(
        self,
        request: Request,
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None, alias="x-api-key"),
    ) -> dict[str, Any]:
        self.guard(request, authorization, x_api_key)
        ids = _summarizer_model_ids(self.config) if self.summarizer is not None else []
        return _models_list_response(ids)

    async def _run_asr(self, wav_path: str, model: str, language: str | None, prompt: str | None) -> str:
        async with self.gpu_lock:
            return await asyncio.to_thread(
                self.asr.transcribe,
                wav_path,
                model=model or None,
                language=language,
                prompt=prompt,
            )

    def _record_asr(
        self,
        account: str,
        text: str,
        model: str,
        language: str | None,
        duration: float,
        audio_path: str | None = None,
    ) -> bool:
        if self.sink is not None and text.strip():
            self.sink.record_transcription(
                account, text, model or self.config.asr_model_id, language, duration, audio_path=audio_path
            )
            return True
        return False

    def _record_cleanup(self, account: str, messages: list[dict[str, Any]], cleaned: str) -> None:
        if self.sink is None or not cleaned.strip():
            return
        raw_tag = extract_transcript_tag(messages)
        if raw_tag:
            self.sink.record_cleanup(account, raw_tag, cleaned)

    async def _maybe_archive_opus(self, wav_path: str, enabled: bool) -> str | None:
        if not enabled or self.sink is None:
            return None
        return await asyncio.to_thread(_try_encode_opus, wav_path, self.config.max_archive_audio_bytes)

    async def transcribe_audio(
        self,
        request: Request,
        file: UploadFile = File(...),
        model: str = Form(default=""),
        language: str | None = Form(default=None),
        prompt: str | None = Form(default=None),
        response_format: str = Form(default="json"),
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None, alias="x-api-key"),
    ):
        account = self.guard(request, authorization, x_api_key)
        raw = await _read_bounded_upload(file, self.config.max_upload_bytes)
        suffix = os.path.splitext(file.filename or "audio.webm")[1] or ".webm"
        t0 = time.perf_counter()
        wav_path: str | None = None
        opus_path: str | None = None
        transferred = False
        try:
            wav_path = await asyncio.to_thread(transcode_to_wav_16k, raw, suffix)
            analysis = await asyncio.to_thread(analyze_wav_silence, wav_path)
            text = "" if analysis.is_silent else await self._run_asr(wav_path, model, language, prompt)
            opus_path = await self._maybe_archive_opus(wav_path, bool(text.strip()))
            transferred = self._record_asr(account, text, model, language, analysis.duration_sec, audio_path=opus_path)
            ms = (time.perf_counter() - t0) * 1000.0
            logger.info(
                "transcribe acct=%s status=200 silent=%s dur=%.2fs chars=%d ms=%.1f",
                account, analysis.is_silent, analysis.duration_sec, len(text), ms,
            )
            return _format_transcription(text, response_format, analysis.duration_sec, language)
        finally:
            _remove_if_exists(wav_path)
            if not transferred:
                _remove_if_exists(opus_path)

    async def _transcribe_chunks(
        self, chunks: list[WavChunk], model: str, language: str | None, prompt: str | None
    ) -> list[dict[str, Any]]:
        segments: list[dict[str, Any]] = []
        for chunk in chunks:
            text = (await self._run_asr(chunk.path, model, language, prompt)).strip()
            if text:
                segments.append({"start": chunk.start_sec, "end": chunk.end_sec, "text": text})
        return segments

    def _record_meeting(self, entry: MeetingEntry, save_to_vault: bool) -> tuple[str | None, bool]:
        if not save_to_vault or not entry.transcript:
            return None, False
        if self.sink is not None:
            self.sink.record_meeting(entry)
            return meeting_rel_path(entry), True
        return meeting_rel_path(entry), False

    async def transcribe_meeting(
        self,
        request: Request,
        file: UploadFile = File(...),
        title: str = Form(default=""),
        model: str = Form(default=""),
        language: str | None = Form(default=None),
        prompt: str | None = Form(default=None),
        chunk_sec: float = Form(default=30.0),
        source: str = Form(default="mac-mini-meeting"),
        save_to_vault: bool = Form(default=True),
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None, alias="x-api-key"),
    ) -> dict[str, Any]:
        account = self.guard(request, authorization, x_api_key)
        suffix = os.path.splitext(file.filename or "meeting.ogg")[1] or ".ogg"
        clamped_chunk = max(10.0, min(60.0, float(chunk_sec)))
        t0 = time.perf_counter()
        in_path = await _spool_bounded_upload(file, self.config.max_meeting_upload_bytes, suffix)
        wav_path: str | None = None
        opus_path: str | None = None
        transferred = False
        try:
            wav_path = await asyncio.to_thread(transcode_file_to_wav_16k, in_path)
            with tempfile.TemporaryDirectory(prefix="ow_mtg_chunks_") as chunk_dir:
                duration, total_chunks, spoken = await asyncio.to_thread(
                    split_wav_chunks, wav_path, chunk_dir, chunk_sec=clamped_chunk
                )
                segments = await self._transcribe_chunks(spoken, model, language, prompt)
            transcript = _format_segments(segments)
            used_model = model or self.config.asr_model_id
            resolved_title = title.strip() or os.path.splitext(file.filename or "")[0] or "Meeting"
            opus_path = await self._maybe_archive_opus(wav_path, bool(save_to_vault and transcript))
            entry = MeetingEntry(
                account=account,
                timestamp_utc=utc_now(),
                title=resolved_title,
                transcript=transcript,
                model=used_model,
                language=language,
                duration_sec=duration,
                source=source,
                audio_path=opus_path,
            )
            vault_path, transferred = self._record_meeting(entry, save_to_vault)
            logger.info(
                "meeting acct=%s status=200 dur=%.1fs chunks=%d/%d chars=%d ms=%.1f",
                account, duration, len(spoken), total_chunks, len(transcript), (time.perf_counter() - t0) * 1000.0,
            )
            return _meeting_response(
                entry,
                total_chunks=total_chunks,
                spoken_chunks=len(spoken),
                vault_path=vault_path,
                has_summarizer=self.summarizer is not None,
                has_audio=opus_path is not None,
                segments=segments,
            )
        finally:
            _remove_if_exists(in_path)
            _remove_if_exists(wav_path)
            if not transferred:
                _remove_if_exists(opus_path)

    async def _complete_chat_response(
        self,
        *,
        account: str,
        label: str,
        backend: CleanupBackend | SummarizerBackend | None,
        missing_detail: str,
        lock: asyncio.Lock,
        body: ChatCompletionRequest,
        configured_model: str | None,
        default_max_tokens: int,
        record_cleanup: bool = False,
    ):
        if backend is None:
            raise HTTPException(status_code=501, detail=missing_detail)
        messages = [{"role": m.role, "content": flatten_content(m.content)} for m in body.messages]
        max_tok = body.max_completion_tokens or body.max_tokens or default_max_tokens
        t0 = time.perf_counter()
        async with lock:
            text = await asyncio.to_thread(backend.complete, messages, temperature=body.temperature, max_tokens=max_tok)
        if record_cleanup:
            self._record_cleanup(account, messages, text)
        logger.info("%s acct=%s status=200 out_chars=%d ms=%.1f stream=%s", label, account, len(text), (time.perf_counter() - t0) * 1000.0, body.stream)
        used_model = configured_model or body.model
        if body.stream:
            return StreamingResponse(_stream_chat_sse(used_model, text), media_type="text/event-stream")
        return JSONResponse(_build_chat_response(used_model, text))

    async def chat_completions(
        self,
        body: ChatCompletionRequest,
        request: Request,
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None, alias="x-api-key"),
    ):
        if self._is_summarizer_model(body.model):
            return await self.summarizer_chat_completions(body, request, authorization, x_api_key)
        account = self.guard(request, authorization, x_api_key)
        return await self._complete_chat_response(
            account=account,
            label="chat",
            backend=self.cleanup,
            missing_detail="Cleanup model is not configured on this server",
            lock=self.gpu_lock,
            body=body,
            configured_model=self.config.cleanup_model_id,
            default_max_tokens=1024,
            record_cleanup=True,
        )

    async def summarizer_chat_completions(
        self,
        body: ChatCompletionRequest,
        request: Request,
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None, alias="x-api-key"),
    ):
        account = self.guard(request, authorization, x_api_key)
        return await self._complete_chat_response(
            account=account,
            label="summarizer_chat",
            backend=self.summarizer,
            missing_detail="Summarizer model is not configured on this server",
            lock=self.summarizer_lock,
            body=body,
            configured_model=self.config.summarizer_model_id,
            default_max_tokens=1600,
        )

    def _record_note(self, entry: NoteEntry, save_to_vault: bool) -> tuple[str | None, str | None]:
        if not save_to_vault:
            return None, None
        raw_path = note_rel_path(entry)
        if self.sink is not None:
            self.sink.record_note(entry)
        return raw_path, sibling_summary_path(raw_path)

    async def create_summary(
        self,
        body: SummaryRequest,
        request: Request,
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None, alias="x-api-key"),
    ) -> dict[str, Any]:
        account = self.guard(request, authorization, x_api_key)
        if self.summarizer is None:
            raise HTTPException(status_code=501, detail="Summarizer model is not configured on this server")
        title = body.title.strip() or "Structured Notes"
        t0 = time.perf_counter()
        async with self.summarizer_lock:
            summary_md = await asyncio.to_thread(
                self.summarizer.summarize, body.text, title=title, participants=body.participants
            )
        used_model = self.config.summarizer_model_id or self.summarizer.model_id
        entry = NoteEntry(
            account=account,
            timestamp_utc=utc_now(),
            title=title,
            raw_text=body.text,
            summary=summary_md,
            model=used_model,
            source=body.source,
        )
        raw_path, sum_path = self._record_note(entry, body.save_to_vault)
        logger.info(
            "summary acct=%s status=200 in_chars=%d out_chars=%d ms=%.1f",
            account, len(body.text), len(summary_md), (time.perf_counter() - t0) * 1000.0,
        )
        return {
            "object": "summary",
            "account": account,
            "title": title,
            "model": used_model,
            "summary": summary_md,
            "people": extract_people_from_summary(summary_md),
            "vault_raw_path": raw_path,
            "vault_summary_path": sum_path,
        }


def create_app(
    config: ServerConfig,
    *,
    asr_backend: AsrBackend,
    cleanup_backend: CleanupBackend | None = None,
    summarizer_backend: SummarizerBackend | None = None,
    transcript_sink: TranscriptSink | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        try:
            yield
        finally:
            if transcript_sink is not None and hasattr(transcript_sink, "close"):
                transcript_sink.close()

    app = FastAPI(title="OpenWhispr Mac Mini API", docs_url=None, redoc_url=None, openapi_url=None, lifespan=_lifespan)
    rt = _ApiRuntime(config, asr_backend, cleanup_backend, summarizer_backend, transcript_sink)
    app.add_api_route("/health", rt.health, methods=["GET"])
    app.add_api_route("/v1/whoami", rt.whoami, methods=["GET"])
    app.add_api_route("/whoami", rt.whoami, methods=["GET"])
    app.add_api_route("/v1/models", rt.list_models, methods=["GET"])
    app.add_api_route("/models", rt.list_models, methods=["GET"])
    app.add_api_route("/v1/audio/transcriptions", rt.transcribe_audio, methods=["POST"])
    app.add_api_route("/audio/transcriptions", rt.transcribe_audio, methods=["POST"])
    app.add_api_route("/v1/meetings/transcribe", rt.transcribe_meeting, methods=["POST"])
    app.add_api_route("/meetings/transcribe", rt.transcribe_meeting, methods=["POST"])
    app.add_api_route("/v1/chat/completions", rt.chat_completions, methods=["POST"])
    app.add_api_route("/chat/completions", rt.chat_completions, methods=["POST"])
    app.add_api_route("/v1/summaries", rt.create_summary, methods=["POST"])
    app.add_api_route("/summaries", rt.create_summary, methods=["POST"])
    app.add_api_route("/v1/summarize", rt.create_summary, methods=["POST"])
    app.add_api_route("/v1/summarizer/v1/models", rt.list_summarizer_models, methods=["GET"])
    app.add_api_route("/summarizer/v1/models", rt.list_summarizer_models, methods=["GET"])
    app.add_api_route("/v1/summarizer/v1/chat/completions", rt.summarizer_chat_completions, methods=["POST"])
    app.add_api_route("/summarizer/v1/chat/completions", rt.summarizer_chat_completions, methods=["POST"])
    return app


def config_from_env(env: dict[str, str] | None = None) -> tuple[ServerConfig, str, str]:
    src = os.environ if env is None else env
    default_account = src.get("OPENWHISPR_DEFAULT_ACCOUNT", "chinmay").strip() or "chinmay"
    api_key = src.get("OPENWHISPR_API_KEY", "").strip()
    api_keys = parse_api_keys(api_key, src.get("OPENWHISPR_API_KEYS", ""), default_account=default_account)
    if not api_keys:
        raise RuntimeError("OPENWHISPR_API_KEY or OPENWHISPR_API_KEYS must be set")
    asr_model_id = src.get("OPENWHISPR_ASR_MODEL_ID", "cohere-transcribe-2.0-6bit").strip()
    cleanup_url = src.get("OPENWHISPR_CLEANUP_URL", "").strip()
    cleanup_model_id = src.get("OPENWHISPR_CLEANUP_MODEL_ID", "openwhispr-text-edit-0.8b").strip() or None
    sum_url = src.get("OPENWHISPR_SUMMARIZER_URL", "").strip()
    sum_model_id = src.get("OPENWHISPR_SUMMARIZER_MODEL_ID", "").strip() or None
    cfg = ServerConfig(
        api_key=api_key,
        api_keys=api_keys,
        default_account=default_account,
        asr_model_id=asr_model_id,
        cleanup_model_id=cleanup_model_id if cleanup_url else None,
        summarizer_model_id=sum_model_id if sum_url else None,
        max_meeting_upload_bytes=int(src.get("OPENWHISPR_MAX_MEETING_UPLOAD_BYTES", str(250 * 1024 * 1024))),
        max_archive_audio_bytes=int(src.get("OPENWHISPR_MAX_ARCHIVE_AUDIO_BYTES", str(MAX_ARCHIVE_AUDIO_BYTES))),
        rate_limit_rpm=int(src.get("OPENWHISPR_RATE_LIMIT_RPM", "120")),
    )
    return cfg, asr_model_id, cleanup_url


def _build_sink_from_env(
    env: dict[str, str] | None = None,
    *,
    summarizer_backend: SummarizerBackend | None = None,
) -> AsyncTranscriptSink | None:
    src = os.environ if env is None else env
    vault_repo = src.get("OPENWHISPR_GITHUB_VAULT_REPO", "").strip()
    if not vault_repo:
        return None
    deploy_key = src.get("OPENWHISPR_GITHUB_DEPLOY_KEY", "").strip()
    branch = src.get("OPENWHISPR_GITHUB_VAULT_BRANCH", "main").strip() or "main"
    coalesce = float(src.get("OPENWHISPR_VAULT_COALESCE_SEC", "5.0"))
    git_timeout = float(src.get("OPENWHISPR_VAULT_GIT_TIMEOUT_SEC", "120.0"))
    flusher = GitHubDeployKeyFlusher(
        vault_repo,
        deploy_key,
        branch=branch,
        timeout_sec=git_timeout,
        summarizer_fn=summarizer_backend.summarize if summarizer_backend else None,
        summarizer_model=summarizer_backend.model_id if summarizer_backend else "",
    )
    return AsyncTranscriptSink(flush_fn=flusher, coalesce_sec=coalesce)


def _build_optional_backends(
    cfg: ServerConfig, cleanup_url: str, src: dict[str, str]
) -> tuple[CleanupBackend | None, SummarizerBackend | None]:
    cleanup_backend = (
        OpenAiProxyCleanupBackend(cfg.cleanup_model_id or "openwhispr-text-edit-0.8b", cleanup_url)
        if cleanup_url
        else None
    )
    sum_url = src.get("OPENWHISPR_SUMMARIZER_URL", "").strip()
    summarizer_backend = (
        OpenAiProxySummarizerBackend(cfg.summarizer_model_id or "meeting-summarizer", sum_url)
        if sum_url
        else None
    )
    return cleanup_backend, summarizer_backend


def build_app_from_env() -> FastAPI:
    cfg, asr_model_id, cleanup_url = config_from_env()
    hindi_model_id = os.environ.get("OPENWHISPR_HINDI_MODEL_ID", "qwen3-asr-1.7b-6bit").strip()
    asr_backend = SingleSlotMlxAsrBackend(
        default_model_id=asr_model_id,
        hindi_model_id=hindi_model_id,
        preload=True,
    )
    cleanup_backend, summarizer_backend = _build_optional_backends(cfg, cleanup_url, dict(os.environ))
    return create_app(
        cfg,
        asr_backend=asr_backend,
        cleanup_backend=cleanup_backend,
        summarizer_backend=summarizer_backend,
        transcript_sink=_build_sink_from_env(summarizer_backend=summarizer_backend),
    )
