"""Single-slot MLX-Audio ASR manager and local llama-server cleanup proxy."""

from __future__ import annotations

import gc
import inspect
import logging
from dataclasses import dataclass
from typing import Any, Callable, Protocol

import httpx

logger = logging.getLogger("openwhispr_server")


class AsrBackend(Protocol):
    def list_model_ids(self) -> list[str]: ...

    def transcribe(
        self,
        wav_path: str,
        *,
        model: str | None = None,
        language: str | None = None,
        prompt: str | None = None,
    ) -> str: ...


class CleanupBackend(Protocol):
    model_id: str

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> str: ...


@dataclass(frozen=True)
class AsrModelEntry:
    model_id: str
    repo_id: str
    family: str  # "cohere" | "qwen3"
    transcript_mode: str = "verbatim"


COHERE_SUPPORTED_LANGS = frozenset({
    "auto", "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
})

DEFAULT_ASR_CATALOG: dict[str, AsrModelEntry] = {
    "cohere-transcribe-2.0-6bit": AsrModelEntry(
        model_id="cohere-transcribe-2.0-6bit",
        repo_id="mlx-community/cohere-transcribe-2.0-6bit",
        family="cohere",
        transcript_mode="verbatim",
    ),
    "cohere-transcribe-2.0-6bit-clean": AsrModelEntry(
        model_id="cohere-transcribe-2.0-6bit-clean",
        repo_id="mlx-community/cohere-transcribe-2.0-6bit",
        family="cohere",
        transcript_mode="clean",
    ),
    "cohere-transcribe-2.0-nano-6bit": AsrModelEntry(
        model_id="cohere-transcribe-2.0-nano-6bit",
        repo_id="mlx-community/cohere-transcribe-2.0-nano-6bit",
        family="cohere",
        transcript_mode="verbatim",
    ),
    "qwen3-asr-1.7b-6bit": AsrModelEntry(
        model_id="qwen3-asr-1.7b-6bit",
        repo_id="mlx-community/Qwen3-ASR-1.7B-6bit",
        family="qwen3",
    ),
}


def extract_text(result: Any) -> str:
    if result is None:
        return ""
    if isinstance(result, str):
        return result.strip()
    if isinstance(result, dict):
        return str(result.get("text", "")).strip()
    text = getattr(result, "text", None)
    return str(text).strip() if text is not None else str(result).strip()


def parse_hotwords(prompt: str | None) -> list[str] | None:
    if not prompt:
        return None
    words = [w.strip() for w in prompt.replace("\n", ",").split(",") if w.strip()]
    return words[:64] or None


def strip_think_tags(text: str) -> str:
    cleaned = text.strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1].strip()
    return cleaned


def is_hindi_language(language: str | None) -> bool:
    if not language:
        return False
    low = language.strip().lower()
    return low in ("hi", "hin", "hindi") or low.startswith("hi-")


def _cohere_kwargs(entry: AsrModelEntry, gen_params: set[str], language: str | None) -> dict[str, Any]:
    lang = (language or "en").strip().lower().split("-")[0]
    kwargs: dict[str, Any] = {"language": lang if lang in COHERE_SUPPORTED_LANGS else "auto"}
    if "transcript_mode" in gen_params:
        kwargs["transcript_mode"] = entry.transcript_mode
    return kwargs


def _qwen3_kwargs(gen_params: set[str], language: str | None, prompt: str | None) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if is_hindi_language(language):
        kwargs["language"] = "Hindi"
    elif language and language.strip().lower() in ("en", "eng", "english"):
        kwargs["language"] = "English"
    hotwords = parse_hotwords(prompt)
    if hotwords and "hotwords" in gen_params:
        kwargs["hotwords"] = hotwords
    return kwargs


def build_generate_kwargs(
    entry: AsrModelEntry,
    gen_params: set[str],
    language: str | None,
    prompt: str | None,
) -> dict[str, Any]:
    if entry.family == "cohere":
        return _cohere_kwargs(entry, gen_params, language)
    if entry.family == "qwen3":
        return _qwen3_kwargs(gen_params, language, prompt)
    return {}


def _default_mlx_loader(repo_id: str) -> Any:
    from mlx_audio.stt.utils import load_model

    return load_model(repo_id)


def _clear_mlx_cache() -> None:
    gc.collect()
    try:
        import mlx.core as mx

        mx.clear_cache()
    except Exception:
        pass


class SingleSlotMlxAsrBackend:
    """Keeps at most one MLX ASR model resident in Apple Silicon unified memory."""

    def __init__(
        self,
        default_model_id: str = "cohere-transcribe-2.0-6bit",
        hindi_model_id: str = "qwen3-asr-1.7b-6bit",
        aliases: tuple[str, ...] = ("whisper-1",),
        catalog: dict[str, AsrModelEntry] | None = None,
        loader: Callable[[str], Any] = _default_mlx_loader,
        preload: bool = True,
    ) -> None:
        self._catalog = dict(catalog or DEFAULT_ASR_CATALOG)
        if default_model_id not in self._catalog:
            raise ValueError(f"Unknown default ASR model: {default_model_id}")
        self._default_id = default_model_id
        self._hindi_id = hindi_model_id if hindi_model_id in self._catalog else default_model_id
        self._aliases = aliases
        self._loader = loader
        self._loaded_repo: str | None = None
        self._model: Any = None
        self._gen_params: set[str] = set()
        if preload:
            self._ensure_loaded(self._catalog[self._default_id].repo_id)

    def list_model_ids(self) -> list[str]:
        ordered = [self._default_id, *self._aliases, *self._catalog.keys()]
        return list(dict.fromkeys(ordered))

    def resolve_entry(self, requested_model: str | None, language: str | None) -> AsrModelEntry:
        req = (requested_model or "").strip()
        if req in self._catalog:
            entry = self._catalog[req]
        else:
            entry = self._catalog[self._default_id]
        if is_hindi_language(language) and entry.family == "cohere":
            return self._catalog[self._hindi_id]
        return entry

    def _ensure_loaded(self, repo_id: str) -> Any:
        if self._loaded_repo == repo_id and self._model is not None:
            return self._model
        if self._model is not None:
            logger.info("Unloading ASR repo=%s before loading repo=%s", self._loaded_repo, repo_id)
            self._model = None
            self._loaded_repo = None
            _clear_mlx_cache()
        logger.info("Loading MLX ASR model repo=%s", repo_id)
        model = self._loader(repo_id)
        self._model = model
        self._loaded_repo = repo_id
        self._gen_params = set(inspect.signature(model.generate).parameters)
        return model

    def transcribe(
        self,
        wav_path: str,
        *,
        model: str | None = None,
        language: str | None = None,
        prompt: str | None = None,
    ) -> str:
        entry = self.resolve_entry(model, language)
        loaded = self._ensure_loaded(entry.repo_id)
        kwargs = build_generate_kwargs(entry, self._gen_params, language, prompt)
        return extract_text(loaded.generate(wav_path, **kwargs))


class OpenAiProxyCleanupBackend:
    """Proxy OpenAI chat completions to local loopback llama-server (OpenWhispr Text Edit)."""

    def __init__(self, model_id: str, base_url: str, timeout_sec: float = 30.0) -> None:
        self.model_id = model_id
        self._url = base_url.rstrip("/") + "/v1/chat/completions"
        self._timeout = timeout_sec

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> str:
        payload = {
            "model": self.model_id,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        with httpx.Client(timeout=self._timeout) as client:
            resp = client.post(self._url, json=payload)
            resp.raise_for_status()
            data = resp.json()
        return strip_think_tags(data["choices"][0]["message"]["content"])
