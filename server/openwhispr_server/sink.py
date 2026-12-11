"""Stateless async transcript coalescing sink that pushes per-account Markdown to a private GitHub repo."""

from __future__ import annotations

import logging
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol

from openwhispr_server.auth import sanitize_account_name

logger = logging.getLogger("openwhispr_server.sink")

_TRANSCRIPT_TAG_RE = re.compile(r"<transcript>(.*?)</transcript>", re.DOTALL | re.IGNORECASE)
_SLUG_BAD_CHARS = re.compile(r"[^a-zA-Z0-9]+")


@dataclass
class TranscriptEntry:
    account: str
    timestamp_utc: str
    raw_text: str
    cleaned_text: str | None = None
    model: str = ""
    language: str | None = None
    duration_sec: float = 0.0
    audio_path: str | None = None
    audio_rel_path: str | None = None


@dataclass
class MeetingEntry:
    account: str
    timestamp_utc: str
    title: str
    transcript: str
    model: str = ""
    language: str | None = None
    duration_sec: float = 0.0
    source: str = "mac-mini-meeting"
    summary: str | None = None
    audio_path: str | None = None
    audio_rel_path: str | None = None


@dataclass
class NoteEntry:
    account: str
    timestamp_utc: str
    title: str
    raw_text: str
    summary: str = ""
    model: str = ""
    source: str = "api"


VaultEntry = TranscriptEntry | MeetingEntry | NoteEntry


class TranscriptSink(Protocol):
    def record_transcription(
        self,
        account: str,
        text: str,
        model: str,
        language: str | None,
        duration_sec: float,
        *,
        audio_path: str | None = None,
    ) -> None: ...

    def record_cleanup(self, account: str, raw_text: str, cleaned_text: str) -> None: ...

    def record_meeting(self, entry: MeetingEntry) -> None: ...

    def record_note(self, entry: NoteEntry) -> None: ...

    def close(self) -> None: ...


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def slugify_title(title: str) -> str:
    return _SLUG_BAD_CHARS.sub("-", (title or "").lower()).strip("-")[:60] or "meeting"


def format_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    return f"{hrs}:{mins:02d}:{secs:02d}" if hrs else f"{mins:02d}:{secs:02d}"


def _sibling_path(rel_path: str, ext: str) -> str:
    base = rel_path[:-3] if rel_path.endswith(".md") else rel_path
    return f"{base}{ext}"


def sibling_summary_path(rel_path: str) -> str:
    """Return the sibling `.summary.md` path for any `.md` transcript or note file."""
    return _sibling_path(rel_path, ".summary.md")


def sibling_audio_path(rel_path: str) -> str:
    """Return the sibling `.ogg` audio archive path for a meeting Markdown file."""
    return _sibling_path(rel_path, ".ogg")


def dictation_audio_rel_path(account: str, timestamp_utc: str, suffix: str = "") -> str:
    acct = sanitize_account_name(account)
    day = (timestamp_utc or "unknown")[:10]
    hhmmss = timestamp_utc[11:19].replace(":", "") if len(timestamp_utc) >= 19 else "000000"
    return f"accounts/{acct}/audio/{day}/{hhmmss}{suffix}.ogg"


def _remove_audio_file(path: str | None) -> None:
    if path:
        try:
            os.remove(path)
        except OSError:
            pass


def _cleanup_entry_audio(entry: VaultEntry) -> None:
    if isinstance(entry, (TranscriptEntry, MeetingEntry)) and entry.audio_path:
        _remove_audio_file(entry.audio_path)
        entry.audio_path = None


def _dated_slug_path(account: str, folder: str, timestamp_utc: str, title: str) -> str:
    acct = sanitize_account_name(account)
    day = (timestamp_utc or "unknown")[:10]
    hhmm = timestamp_utc[11:16].replace(":", "") if len(timestamp_utc) >= 16 else "0000"
    return f"accounts/{acct}/{folder}/{day}-{hhmm}-{slugify_title(title)}.md"


def meeting_rel_path(entry: MeetingEntry) -> str:
    return _dated_slug_path(entry.account, "meetings", entry.timestamp_utc, entry.title)


def note_rel_path(entry: NoteEntry) -> str:
    return _dated_slug_path(entry.account, "notes", entry.timestamp_utc, entry.title)


def format_note_markdown(entry: NoteEntry) -> str:
    title = (entry.title or "Notes").strip()
    return "\n".join([
        f"# {title}",
        "",
        f"- **Date (UTC):** {entry.timestamp_utc}",
        f"- **Account:** `{sanitize_account_name(entry.account)}`",
        f"- **Source:** `{entry.source or 'api'}`",
        "",
        "## Raw Notes",
        "",
        entry.raw_text.strip(),
        "",
    ])


def format_summary_document(
    title: str,
    raw_rel_path: str,
    timestamp_utc: str,
    account: str,
    summary_body: str,
    model: str = "",
) -> str:
    """Format a structured sibling `.summary.md` linking back to its raw transcript."""
    raw_name = Path(raw_rel_path).name
    meta = [
        f"# {title.strip() or 'Summary'} — Structured Summary",
        "",
        f"- **Source Transcript:** [`{raw_name}`](./{raw_name})",
        f"- **Updated (UTC):** {timestamp_utc}",
        f"- **Account:** `{sanitize_account_name(account)}`",
    ]
    if model:
        meta.append(f"- **Summarizer Model:** `{model}`")
    meta.extend(["", summary_body.strip(), ""])
    return "\n".join(meta)


def format_meeting_markdown(entry: MeetingEntry) -> str:
    """Format a transcribed meeting as a standalone Markdown file matching the vault archive layout."""
    title = (entry.title or "Meeting").strip()
    lines = [
        f"# {title}",
        "",
        f"- **Date (UTC):** {entry.timestamp_utc}",
        f"- **Account:** `{sanitize_account_name(entry.account)}`",
        f"- **Model:** `{entry.model or 'asr'}`",
        f"- **Duration:** `{format_duration(entry.duration_sec)}`",
        f"- **Source:** `{entry.source or 'mac-mini-meeting'}`",
    ]
    if entry.audio_rel_path:
        audio_name = Path(entry.audio_rel_path).name
        lines.append(f"- **Audio:** [`{audio_name}`](./{audio_name})")
    lines.extend([
        "",
        "## Transcript",
        "",
        entry.transcript.strip(),
        "",
    ])
    return "\n".join(lines)


def extract_transcript_tag(messages: list[dict[str, Any]]) -> str | None:
    """Return raw transcript inside `<transcript>...</transcript>` if present in chat messages."""
    for msg in reversed(messages):
        content = msg.get("content")
        match = _TRANSCRIPT_TAG_RE.search(content if isinstance(content, str) else "")
        if match and match.group(1).strip():
            return match.group(1).strip()
    return None


def _entry_header(entry: TranscriptEntry) -> str:
    ts = entry.timestamp_utc[11:19] if len(entry.timestamp_utc) >= 19 else "00:00:00"
    parts = [f"## {ts} UTC", f"`{entry.model or 'dictation'}`"]
    if entry.language:
        parts.append(entry.language)
    if entry.duration_sec > 0:
        parts.append(f"{entry.duration_sec:.1f}s")
    if entry.audio_rel_path:
        rel_inside_acct = entry.audio_rel_path.split("/", 2)[-1]
        parts.append(f"[audio](./{rel_inside_acct})")
    return " · ".join(parts)


def format_markdown_entry(entry: TranscriptEntry) -> str:
    """Format a single dictation as a Markdown section matching the vault archive layout."""
    raw = entry.raw_text.strip()
    body = (entry.cleaned_text or raw).strip()
    lines = [_entry_header(entry), "", body]
    if raw and raw != body:
        lines.extend(["", f"> _Raw ASR:_ {raw}"])
    return "\n".join(lines) + "\n\n"


class AsyncTranscriptSink:
    """In-memory coalescing queue that batches ASR + cleanup and meetings into vault commits."""

    def __init__(
        self,
        flush_fn: Callable[[list[VaultEntry]], None],
        *,
        coalesce_sec: float = 5.0,
        max_pending: int = 500,
    ) -> None:
        self._flush_fn = flush_fn
        self._coalesce_sec = coalesce_sec
        self._max_pending = max_pending
        self._pending: list[tuple[float, VaultEntry]] = []
        self._cond = threading.Condition()
        self._closed = False
        self._worker = threading.Thread(target=self._run, name="openwhispr-vault-sink", daemon=True)
        self._worker.start()

    def _enqueue_locked(self, deadline: float, entry: VaultEntry) -> None:
        if len(self._pending) >= self._max_pending:
            _, dropped = self._pending.pop(0)
            _cleanup_entry_audio(dropped)
        self._pending.append((deadline, entry))
        self._cond.notify_all()

    def record_transcription(
        self,
        account: str,
        text: str,
        model: str,
        language: str | None,
        duration_sec: float,
        *,
        audio_path: str | None = None,
    ) -> None:
        raw = text.strip()
        if not raw:
            _remove_audio_file(audio_path)
            return
        entry = TranscriptEntry(
            account=sanitize_account_name(account),
            timestamp_utc=utc_now(),
            raw_text=raw,
            model=model,
            language=language,
            duration_sec=duration_sec,
            audio_path=audio_path,
        )
        with self._cond:
            self._enqueue_locked(time.monotonic() + self._coalesce_sec, entry)

    def _attach_cleanup_locked(self, account: str, raw: str, cleaned: str) -> bool:
        for idx in range(len(self._pending) - 1, -1, -1):
            _, entry = self._pending[idx]
            if isinstance(entry, TranscriptEntry) and entry.account == account and entry.cleaned_text is None and entry.raw_text == raw:
                entry.cleaned_text = cleaned
                self._pending[idx] = (0.0, entry)
                self._cond.notify_all()
                return True
        return False

    def record_cleanup(self, account: str, raw_text: str, cleaned_text: str) -> None:
        raw, cleaned = raw_text.strip(), cleaned_text.strip()
        if not cleaned:
            return
        acct = sanitize_account_name(account)
        with self._cond:
            if not self._attach_cleanup_locked(acct, raw, cleaned):
                entry = TranscriptEntry(
                    account=acct,
                    timestamp_utc=utc_now(),
                    raw_text=raw or cleaned,
                    cleaned_text=cleaned,
                    model="cleanup",
                )
                self._enqueue_locked(0.0, entry)

    def record_meeting(self, entry: MeetingEntry) -> None:
        if not entry.transcript.strip():
            _cleanup_entry_audio(entry)
            return
        with self._cond:
            self._enqueue_locked(0.0, entry)

    def record_note(self, entry: NoteEntry) -> None:
        if not entry.raw_text.strip() and not entry.summary.strip():
            return
        with self._cond:
            self._enqueue_locked(0.0, entry)

    def _pop_ready_locked(self, now: float, force: bool) -> list[VaultEntry]:
        ready: list[VaultEntry] = []
        keep: list[tuple[float, VaultEntry]] = []
        for deadline, entry in self._pending:
            (ready.append(entry) if (force or deadline <= now) else keep.append((deadline, entry)))
        self._pending = keep
        return ready

    def _next_wait_locked(self, now: float) -> float | None:
        if not self._pending:
            return None
        return max(0.0, min(d for d, _ in self._pending) - now)

    def _flush_batch(self, batch: list[VaultEntry]) -> None:
        try:
            self._flush_fn(batch)
        except Exception as exc:  # noqa: BLE001 — keep background sink alive across network blips
            logger.warning("Transcript vault flush failed for %d entry(s): %s", len(batch), exc)
        finally:
            for entry in batch:
                _cleanup_entry_audio(entry)

    def _run(self) -> None:
        while True:
            with self._cond:
                batch = self._pop_ready_locked(time.monotonic(), force=self._closed)
                if not batch:
                    if self._closed:
                        return
                    self._cond.wait(timeout=self._next_wait_locked(time.monotonic()))
                    continue
            self._flush_batch(batch)

    def close(self, timeout: float = 10.0) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        self._worker.join(timeout=timeout)


def _split_batch(
    batch: list[VaultEntry],
) -> tuple[dict[str, list[TranscriptEntry]], dict[str, MeetingEntry], dict[str, NoteEntry]]:
    dictations: dict[str, list[TranscriptEntry]] = defaultdict(list)
    meetings: dict[str, MeetingEntry] = {}
    notes: dict[str, NoteEntry] = {}
    for entry in batch:
        if isinstance(entry, MeetingEntry):
            meetings[meeting_rel_path(entry)] = entry
        elif isinstance(entry, NoteEntry):
            notes[note_rel_path(entry)] = entry
        else:
            acct = sanitize_account_name(entry.account)
            day = (entry.timestamp_utc or "unknown")[:10]
            dictations[f"accounts/{acct}/{day}.md"].append(entry)
    return dict(dictations), meetings, notes


def _claim_unique_audio_path(entry: TranscriptEntry, claimed: set[str]) -> str:
    candidate = dictation_audio_rel_path(entry.account, entry.timestamp_utc)
    counter = 2
    while candidate in claimed:
        candidate = dictation_audio_rel_path(entry.account, entry.timestamp_utc, suffix=f"-{counter}")
        counter += 1
    claimed.add(candidate)
    return candidate


def _assign_audio_rel_paths(
    dictations: dict[str, list[TranscriptEntry]],
    meetings: dict[str, MeetingEntry],
) -> list[str]:
    claimed: set[str] = set()
    for entries in dictations.values():
        for entry in entries:
            if entry.audio_path and os.path.exists(entry.audio_path):
                entry.audio_rel_path = _claim_unique_audio_path(entry, claimed)
    for rel, entry in meetings.items():
        if entry.audio_path and os.path.exists(entry.audio_path):
            entry.audio_rel_path = sibling_audio_path(rel)
            claimed.add(entry.audio_rel_path)
    return sorted(claimed)


def _copy_audio_file(repo_dir: Path, entry: TranscriptEntry | MeetingEntry) -> str | None:
    if not entry.audio_path or not entry.audio_rel_path or not os.path.exists(entry.audio_path):
        return None
    target = repo_dir / entry.audio_rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(entry.audio_path, target)
    return entry.audio_rel_path


def _append_group_files(
    repo_dir: Path, grouped: dict[str, list[TranscriptEntry]]
) -> tuple[dict[str, tuple[str, str, str, str]], list[str]]:
    """Append daily dictations, copy attached Opus clips, and return updated Markdown info + audio paths."""
    updated: dict[str, tuple[str, str, str, str]] = {}
    audio_written: list[str] = []
    for rel_path, entries in grouped.items():
        for e in entries:
            copied = _copy_audio_file(repo_dir, e)
            if copied:
                audio_written.append(copied)
        target = repo_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        existing = target.read_text(encoding="utf-8") if target.exists() else ""
        acct = sanitize_account_name(entries[0].account)
        day = (entries[0].timestamp_utc or "unknown")[:10]
        if not existing:
            existing = f"# Dictations — {acct} — {day}\n\n"
        addition = "".join(format_markdown_entry(e) for e in entries)
        full_text = existing.rstrip() + "\n\n" + addition
        target.write_text(full_text, encoding="utf-8")
        updated[rel_path] = (f"Daily Notes ({day})", full_text, entries[-1].timestamp_utc, acct)
    return updated, audio_written


def _write_file(repo_dir: Path, rel_path: str, content: str) -> None:
    target = repo_dir / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")


def _safe_summarize(summarizer_fn: Callable[..., str] | None, text: str, title: str) -> str:
    if summarizer_fn is None or not text.strip():
        return ""
    try:
        return (summarizer_fn(text, title=title) or "").strip()
    except Exception as exc:  # noqa: BLE001 — never block raw transcript persistence
        logger.warning("Sibling summary generation failed for '%s': %s", title, exc)
        return ""


class GitHubDeployKeyFlusher:
    """Stateless git flusher: sparse-clones into a temp dir, writes transcripts + sibling summaries, pushes, deletes dir."""

    def __init__(
        self,
        repo_url: str,
        deploy_key_path: str = "",
        *,
        branch: str = "main",
        timeout_sec: float = 120.0,
        summarizer_fn: Callable[..., str] | None = None,
        summarizer_model: str = "",
    ) -> None:
        self._repo_url = repo_url
        self._deploy_key_path = deploy_key_path
        self._branch = branch
        self._timeout_sec = timeout_sec
        self._summarizer_fn = summarizer_fn
        self._summarizer_model = summarizer_model

    def _git_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["GIT_TERMINAL_PROMPT"] = "0"
        if self._deploy_key_path:
            key = shlex.quote(self._deploy_key_path)
            env["GIT_SSH_COMMAND"] = (
                f"ssh -i {key} -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes"
            )
        return env

    def _git(self, args: list[str], cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=self._timeout_sec,
            check=True,
        )

    def _push_with_retry(self, repo_dir: Path, env: dict[str, str]) -> None:
        push_args = ["push", "origin", f"HEAD:{self._branch}"]
        try:
            self._git(push_args, repo_dir, env)
        except subprocess.CalledProcessError:
            self._git(["pull", "--rebase", "--depth=1", "origin", self._branch], repo_dir, env)
            self._git(push_args, repo_dir, env)

    def _write_sibling(
        self,
        repo_dir: Path,
        raw_rel: str,
        *,
        title: str,
        source_text: str,
        timestamp_utc: str,
        account: str,
        precomputed: str | None = None,
        model: str = "",
    ) -> str | None:
        body = (precomputed or "").strip() or _safe_summarize(self._summarizer_fn, source_text, title)
        if not body:
            return None
        sib_rel = sibling_summary_path(raw_rel)
        doc = format_summary_document(title, raw_rel, timestamp_utc, account, body, model or self._summarizer_model)
        _write_file(repo_dir, sib_rel, doc)
        return sib_rel

    def _materialize_batch(
        self,
        repo_dir: Path,
        dictations: dict[str, list[TranscriptEntry]],
        meetings: dict[str, MeetingEntry],
        notes: dict[str, NoteEntry],
    ) -> list[str]:
        updated_dictations, audio_written = _append_group_files(repo_dir, dictations)
        written: list[str] = list(audio_written)
        for rel, (title, full_text, ts, acct) in updated_dictations.items():
            written.append(rel)
            sib = self._write_sibling(repo_dir, rel, title=title, source_text=full_text, timestamp_utc=ts, account=acct)
            if sib:
                written.append(sib)
        for rel, entry in meetings.items():
            copied = _copy_audio_file(repo_dir, entry)
            if copied:
                written.append(copied)
            _write_file(repo_dir, rel, format_meeting_markdown(entry))
            written.append(rel)
            sib = self._write_sibling(repo_dir, rel, title=entry.title, source_text=entry.transcript, timestamp_utc=entry.timestamp_utc, account=entry.account, precomputed=entry.summary)
            if sib:
                written.append(sib)
        for rel, entry in notes.items():
            _write_file(repo_dir, rel, format_note_markdown(entry))
            written.append(rel)
            sib = self._write_sibling(repo_dir, rel, title=entry.title, source_text=entry.raw_text, timestamp_utc=entry.timestamp_utc, account=entry.account, precomputed=entry.summary, model=entry.model)
            if sib:
                written.append(sib)
        return sorted(set(written))

    def __call__(self, batch: list[VaultEntry]) -> None:
        if not batch:
            return
        try:
            dictations, meetings, notes = _split_batch(batch)
            audio_paths = _assign_audio_rel_paths(dictations, meetings)
            raw_paths = sorted([*dictations.keys(), *meetings.keys(), *notes.keys()])
            sparse_paths = sorted({*raw_paths, *(sibling_summary_path(p) for p in raw_paths), *audio_paths})
            env = self._git_env()
            with tempfile.TemporaryDirectory(prefix="ow_vault_") as tmp:
                repo_dir = Path(tmp) / "repo"
                clone_args = ["clone", "--depth=1", "--sparse", "--branch", self._branch]
                if self._deploy_key_path:
                    clone_args.append("--filter=blob:none")
                self._git([*clone_args, self._repo_url, str(repo_dir)], Path(tmp), env)
                self._git(["config", "user.name", "OpenWhispr Vault"], repo_dir, env)
                self._git(["config", "user.email", "openwhispr-vault@users.noreply.github.com"], repo_dir, env)
                self._git(["sparse-checkout", "set", "--no-cone", *(f"/{p}" for p in sparse_paths)], repo_dir, env)
                written_paths = self._materialize_batch(repo_dir, dictations, meetings, notes)
                self._git(["add", "--", *written_paths], repo_dir, env)
                accounts = ",".join(sorted({sanitize_account_name(e.account) for e in batch}))
                self._git(["commit", "-m", f"chore(vault): sync {len(written_paths)} file(s) [{accounts}]"], repo_dir, env)
                self._push_with_retry(repo_dir, env)
                logger.info("vault flush ok files=%d accounts=%s", len(written_paths), accounts)
        finally:
            for entry in batch:
                _cleanup_entry_audio(entry)
