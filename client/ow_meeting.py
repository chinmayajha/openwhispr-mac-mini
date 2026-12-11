#!/usr/bin/env python3
"""Lightweight meeting recorder & uploader backed by the M4 Mac mini OpenWhispr API + private GitHub vault."""

from __future__ import annotations

import argparse
import json
import os
import select
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

USER_AGENT = "OpenAI File Downloader, XaiImageApiFetch/1.0"
DEFAULT_CREDS = Path.home() / ".config/openwhispr-client/credentials.env"
OW_DIR = Path.home() / "Library/Application Support/open-whispr"
TAP_BIN = Path.home() / ".local/bin/ow-audio-tap"
VAULT_WEB_BASE = os.environ.get("OPENWHISPR_VAULT_WEB_BASE", "https://github.com/<your-username>/openwhispr-vault/blob/main").rstrip("/")


def load_credentials(creds_path: Path = DEFAULT_CREDS) -> dict[str, str]:
    values: dict[str, str] = {}
    if creds_path.exists():
        for line in creds_path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                values[k.strip()] = v.strip().strip("'\"")
    return values


def resolve_endpoint(args: argparse.Namespace) -> tuple[str, str]:
    creds = load_credentials()
    base = (args.url or os.environ.get("OPENWHISPR_HTTPS_URL") or creds.get("OPENWHISPR_HTTPS_URL") or "").rstrip("/")
    key = args.api_key or os.environ.get("OPENWHISPR_API_KEY") or creds.get("OPENWHISPR_API_KEY") or ""
    if not base or not key:
        raise SystemExit("Missing API URL or key. Check ~/.config/openwhispr-client/credentials.env or pass --url and --api-key.")
    if base.endswith("/v1"):
        base = base[:-3]
    return base, key


def upload_meeting_file(
    file_path: Path,
    *,
    base_url: str,
    api_key: str,
    title: str,
    model: str,
    language: str,
    prompt: str,
    chunk_sec: float,
    source: str,
    save_to_vault: bool,
) -> dict[str, Any]:
    cmd = [
        "curl", "-fsS",
        "-A", USER_AGENT,
        "-H", f"Authorization: Bearer {api_key}",
        "-F", f"file=@{file_path}",
        "-F", f"title={title}",
        "-F", f"chunk_sec={chunk_sec}",
        "-F", f"source={source}",
        "-F", f"save_to_vault={'true' if save_to_vault else 'false'}",
    ]
    if model:
        cmd.extend(["-F", f"model={model}"])
    if language:
        cmd.extend(["-F", f"language={language}"])
    if prompt:
        cmd.extend(["-F", f"prompt={prompt}"])
    cmd.append(f"{base_url}/v1/meetings/transcribe")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"Upload/transcription failed (curl exit {proc.returncode}): {proc.stderr.strip()}")
    return json.loads(proc.stdout)


def _load_openwhispr_account_id() -> str | None:
    binding = OW_DIR / "account-scope-binding.json"
    if not binding.exists():
        return None
    try:
        return json.loads(binding.read_text(encoding="utf-8")).get("accountId")
    except Exception:
        return None


def insert_openwhispr_note(title: str, transcript: str, duration_sec: float, source: str) -> int | None:
    db_path = OW_DIR / "transcriptions.db"
    if not db_path.exists() or not transcript.strip():
        return None
    acct_id = _load_openwhispr_account_id()
    con = sqlite3.connect(str(db_path), timeout=10.0)
    try:
        row = con.execute("SELECT id FROM spaces WHERE account_id = ? ORDER BY id ASC LIMIT 1", (acct_id,)).fetchone() if acct_id else None
        space_id = row[0] if row else None
        cur = con.execute(
            "INSERT INTO notes (title, content, transcript, note_type, source_file, audio_duration_seconds, "
            "client_note_id, sync_status, space_id, account_id, owner_user_id, created_by_user_id) "
            "VALUES (?, ?, ?, 'meeting', ?, ?, ?, 'local', ?, ?, ?, ?)",
            (title, transcript, transcript, source, duration_sec, str(uuid.uuid4()), space_id, acct_id, acct_id, acct_id),
        )
        con.commit()
        return int(cur.lastrowid)
    finally:
        con.close()


def _start_system_tap(out_wav: Path) -> subprocess.Popen[str] | None:
    if not TAP_BIN.exists():
        return None
    proc = subprocess.Popen([str(TAP_BIN), str(out_wav)], stderr=subprocess.PIPE, text=True)
    deadline = time.monotonic() + 2.5
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            err = (proc.stderr.read() if proc.stderr else "").strip()
            print(f"[warn] System audio tap unavailable ({err or 'exit ' + str(proc.returncode)}). Continuing with mic only.", file=sys.stderr)
            return None
        if proc.stderr and select.select([proc.stderr], [], [], 0.1)[0]:
            line = proc.stderr.readline().strip()
            if line == "READY":
                return proc
    return proc


def _stop_proc(proc: subprocess.Popen[Any] | None, *, send_q: bool = False) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        if send_q and proc.stdin:
            proc.stdin.write(b"q")
            proc.stdin.flush()
        else:
            proc.send_signal(signal.SIGINT)
        proc.wait(timeout=5.0)
    except Exception:
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except Exception:
            proc.kill()


def _mix_to_opus(sys_wav: Path, mic_wav: Path, out_ogg: Path) -> None:
    has_sys = sys_wav.exists() and sys_wav.stat().st_size > 1024
    has_mic = mic_wav.exists() and mic_wav.stat().st_size > 1024
    if not has_sys and not has_mic:
        raise SystemExit("No audio was captured. Check macOS Microphone / System Audio Recording permissions.")
    opus_args = ["-c:a", "libopus", "-b:a", "24k", "-vbr", "on", "-application", "voip", str(out_ogg)]
    if has_sys and has_mic:
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(sys_wav), "-i", str(mic_wav),
            "-filter_complex", "[0:a]aresample=16000,aformat=channel_layouts=mono[s];[1:a]aresample=16000,aformat=channel_layouts=mono[m];[s][m]amix=inputs=2:duration=longest:normalize=0[out]",
            "-map", "[out]", *opus_args,
        ]
    else:
        src = sys_wav if has_sys else mic_wav
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-ar", "16000", "-ac", "1", *opus_args]
    subprocess.run(cmd, check=True)


def _print_result(result: dict[str, Any], note_id: int | None, out_path: str) -> None:
    print(f"\n=== Meeting Transcribed on Mac Mini ({result['model']}) ===")
    print(f"Title:    {result['title']}")
    print(f"Account:  {result['account']}")
    print(f"Duration: {result['duration']:.1f}s ({result['spoken_chunks']}/{result['chunks']} spoken chunks)")
    if result.get("vault_path"):
        print(f"GitHub:   {VAULT_WEB_BASE}/{result['vault_path']}  (pushing async)")
    if result.get("vault_summary_path"):
        print(f"Summary:  {VAULT_WEB_BASE}/{result['vault_summary_path']}  (sibling summary pushing async)")
    if result.get("vault_audio_path"):
        print(f"Audio:    {VAULT_WEB_BASE}/{result['vault_audio_path']}  (24 kbps Opus pushing async)")
    if note_id is not None:
        print(f"Desktop:  Saved to OpenWhispr Notes (id={note_id})")
    if out_path:
        Path(out_path).write_text(f"# {result['title']}\n\n{result['transcript']}\n", encoding="utf-8")
        print(f"Saved MD: {out_path}")
    print("\n--- Transcript ---\n")
    print(result["transcript"] or "(no speech detected)")


def cmd_upload(args: argparse.Namespace) -> None:
    file_path = Path(args.file).expanduser().resolve()
    if not file_path.exists():
        raise SystemExit(f"File not found: {file_path}")
    base_url, api_key = resolve_endpoint(args)
    title = args.title or file_path.stem.replace("_", " ").replace("-", " ").strip() or "Meeting"
    if not args.json_output:
        print(f"Uploading {file_path.name} ({file_path.stat().st_size / 1e6:.1f} MB) to Mac mini for chunked transcription...")
    res = upload_meeting_file(
        file_path,
        base_url=base_url,
        api_key=api_key,
        title=title,
        model=args.model,
        language=args.lang,
        prompt=args.prompt,
        chunk_sec=args.chunk_sec,
        source=args.source,
        save_to_vault=not args.no_vault,
    )
    note_id = None if args.no_local else insert_openwhispr_note(res["title"], res["transcript"], res["duration"], args.source)
    if args.delete_on_success:
        file_path.unlink(missing_ok=True)
        file_path.with_suffix(".json").unlink(missing_ok=True)
    if args.json_output:
        out = dict(res)
        out["local_note_id"] = note_id
        out["vault_web_url"] = f"{VAULT_WEB_BASE}/{res['vault_path']}" if res.get("vault_path") else None
        out["summary_web_url"] = f"{VAULT_WEB_BASE}/{res['vault_summary_path']}" if res.get("vault_summary_path") else None
        print(json.dumps(out))
        return
    _print_result(res, note_id, args.out)


def cmd_record(args: argparse.Namespace) -> None:
    base_url, api_key = resolve_endpoint(args)
    title = args.title or f"Meeting {datetime.now().strftime('%Y-%m-%d %H:%M')}"
    with tempfile.TemporaryDirectory(prefix="ow_rec_") as tmp:
        sys_wav, mic_wav, out_ogg = Path(tmp) / "sys.wav", Path(tmp) / "mic.wav", Path(tmp) / "meeting.ogg"
        tap_proc = None if args.mic_only else _start_system_tap(sys_wav)
        mic_proc = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "avfoundation", "-i", f":{args.mic_index}", "-ar", "16000", "-ac", "1", str(mic_wav)],
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        mode = "system + mic" if tap_proc else "mic only"
        print(f'Recording "{title}" [{mode}] — press ENTER (or Ctrl+C) to stop & transcribe on Mac mini...')
        t0 = time.monotonic()
        try:
            input()
        except (KeyboardInterrupt, EOFError):
            pass
        elapsed = time.monotonic() - t0
        print(f"\nStopping capture ({elapsed:.1f}s recorded) & mixing audio...")
        _stop_proc(tap_proc)
        _stop_proc(mic_proc, send_q=True)
        _mix_to_opus(sys_wav, mic_wav, out_ogg)
        if args.keep_audio:
            shutil.copy2(out_ogg, Path(args.keep_audio).expanduser())
            print(f"Kept compressed audio at {args.keep_audio}")
        print(f"Sending {out_ogg.stat().st_size / 1e6:.2f} MB Opus audio to Mac mini...")
        res = upload_meeting_file(
            out_ogg,
            base_url=base_url,
            api_key=api_key,
            title=title,
            model=args.model,
            language=args.lang,
            prompt=args.prompt,
            chunk_sec=args.chunk_sec,
            source="macbook-meeting-cli",
            save_to_vault=not args.no_vault,
        )
    note_id = None if args.no_local else insert_openwhispr_note(res["title"], res["transcript"], res["duration"], "macbook-meeting-cli")
    _print_result(res, note_id, args.out)


def cmd_summarize(args: argparse.Namespace) -> None:
    base_url, api_key = resolve_endpoint(args)
    if args.file == "-":
        raw_text = sys.stdin.read()
        default_title = f"Notes {datetime.now().strftime('%Y-%m-%d %H:%M')}"
    else:
        p = Path(args.file).expanduser().resolve()
        if not p.exists():
            raise SystemExit(f"File not found: {p}")
        raw_text = p.read_text(encoding="utf-8")
        default_title = p.stem.replace("_", " ").replace("-", " ").strip() or "Structured Notes"
    title = args.title or default_title
    participants = [x.strip() for x in args.participants.split(",") if x.strip()] if args.participants else None
    payload = json.dumps({
        "title": title,
        "text": raw_text,
        "participants": participants,
        "save_to_vault": args.save_vault,
        "source": "macbook-cli",
    })
    proc = subprocess.run(
        [
            "curl", "-fsS",
            "-A", USER_AGENT,
            "-H", f"Authorization: Bearer {api_key}",
            "-H", "Content-Type: application/json",
            "-d", payload,
            f"{base_url}/v1/summaries",
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise SystemExit(f"Summarization failed (curl exit {proc.returncode}): {proc.stderr.strip()}")
    res = json.loads(proc.stdout)
    print(f"\n=== Structured Summary ({res['model']}) ===")
    print(f"Title:   {res['title']}")
    print(f"People:  {', '.join(res['people']) if res.get('people') else '(none)'}")
    if res.get("vault_summary_path"):
        print(f"Raw:     {VAULT_WEB_BASE}/{res['vault_raw_path']}")
        print(f"Summary: {VAULT_WEB_BASE}/{res['vault_summary_path']}")
    if args.out:
        Path(args.out).write_text(f"# {res['title']} — Summary\n\n{res['summary']}\n", encoding="utf-8")
        print(f"Saved:   {args.out}")
    print("\n" + res["summary"])


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--url", default="", help="Override server URL (default: credentials.env)")
    common.add_argument("--api-key", default="", help="Override API key (default: credentials.env)")
    common.add_argument("--model", default="", help="ASR model ID (default: cohere-transcribe-2.0-6bit; use qwen3-asr-1.7b-6bit for Hindi)")
    common.add_argument("--lang", default="", help="Language hint (e.g. en, hi)")
    common.add_argument("--prompt", default="", help="Custom dictionary / names / acronyms")
    common.add_argument("--chunk-sec", type=float, default=30.0, help="Chunk length in seconds (10-60, default 30)")
    common.add_argument("--no-vault", action="store_true", help="Do not push transcript to private GitHub vault")
    common.add_argument("--no-local", action="store_true", help="Do not insert note into local OpenWhispr SQLite")
    common.add_argument("--out", default="", help="Optional path to also write Markdown locally")

    parser = argparse.ArgumentParser(prog="ow-meeting", description="Record, upload, or summarize meetings via your M4 Mac mini & GitHub vault.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    rec = sub.add_parser("record", parents=[common], help="Record system audio + mic, then transcribe on Mac mini")
    rec.add_argument("title", nargs="?", default="", help="Meeting title (e.g. 'Design Sync')")
    rec.add_argument("--mic-only", action="store_true", help="Record microphone only (skip macOS system audio tap)")
    rec.add_argument("--mic-index", type=int, default=0, help="AVFoundation mic index (default 0)")
    rec.add_argument("--keep-audio", default="", help="Optional path to keep the mixed Opus recording")
    rec.set_defaults(func=cmd_record)

    up = sub.add_parser("upload", parents=[common], help="Upload an existing audio/video recording to Mac mini")
    up.add_argument("file", help="Path to audio or video file (.m4a, .wav, .mp3, .ogg, .mp4, .mov, .webm)")
    up.add_argument("--title", default="", help="Meeting title (defaults to filename)")
    up.add_argument("--source", default="meeting-upload", help="Source label stored in vault metadata")
    up.add_argument("--delete-on-success", action="store_true", help="Delete uploaded audio + sidecar .json after HTTP 200")
    up.add_argument("--json", dest="json_output", action="store_true", help="Emit JSON result to stdout")
    up.set_defaults(func=cmd_upload)

    sm = sub.add_parser("summarize", help="Summarize any transcript or unstructured notes file (or '-' for stdin)")
    sm.add_argument("file", help="Path to transcript/notes file, or '-' to read stdin")
    sm.add_argument("--title", default="", help="Document title")
    sm.add_argument("--participants", default="", help="Optional comma-separated participant names")
    sm.add_argument("--save-vault", action="store_true", help="Also push raw notes + sibling .summary.md to private GitHub vault")
    sm.add_argument("--out", default="", help="Optional local path to save the structured summary Markdown")
    sm.add_argument("--url", default="", help="Override server URL")
    sm.add_argument("--api-key", default="", help="Override API key")
    sm.set_defaults(func=cmd_summarize)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
