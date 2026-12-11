"""Idempotent migration of Wispr Flow (flow.sqlite + meetings) and Hex (history.json + meetings) into OpenWhispr SQLite."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

WF_DIR = Path(os.path.expanduser("~/Library/Application Support/Wispr Flow"))
WF_DB = WF_DIR / "flow.sqlite"
HEX_DIR = Path(os.path.expanduser("~/Library/Application Support/hex"))
HEX_DOCS = Path(os.path.expanduser("~/Documents/Hex Meetings"))
OW_DIR = Path(os.path.expanduser("~/Library/Application Support/open-whispr"))
OW_DB = OW_DIR / "transcriptions.db"
ACCT_FILE = OW_DIR / "account-scope-binding.json"


def normalize_utc_ts(raw: str | None) -> str:
    if not raw:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    s = raw.strip().replace(" +00:00", "+00:00").replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is not None:
            dt = dt.astimezone(timezone.utc)
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        return raw[:19].replace("T", " ")


def load_account_id() -> str | None:
    if not ACCT_FILE.exists():
        return None
    data = json.loads(ACCT_FILE.read_text(encoding="utf-8"))
    return data.get("accountId") or None


def resolve_personal_space_id(cur: sqlite3.Cursor, account_id: str | None) -> int | None:
    if account_id:
        row = cur.execute(
            "SELECT id FROM spaces WHERE kind='private' AND account_id=? ORDER BY id LIMIT 1",
            (account_id,),
        ).fetchone()
        if row:
            return int(row[0])
    row = cur.execute("SELECT id FROM spaces WHERE kind='private' ORDER BY id LIMIT 1").fetchone()
    return int(row[0]) if row else None


def read_wf_meeting_transcript(meeting_id: str) -> str:
    for fname in ("refined.ndjson", "live.ndjson"):
        p = WF_DIR / "meetings" / meeting_id / fname
        if not p.exists():
            continue
        lines: list[str] = []
        for raw_line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                obj = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            text = (obj.get("text") or "").strip()
            if not text:
                continue
            spk = obj.get("speaker") or {}
            label = spk.get("name") or spk.get("label") or spk.get("id") or ""
            lines.append(f"{label}: {text}" if label else text)
        if lines:
            return "\n".join(lines)
    return ""


def migrate_wispr_flow(ow_cur: sqlite3.Cursor, account_id: str | None, space_id: int | None) -> dict[str, int]:
    stats = {"transcriptions": 0, "dictionary": 0, "snippets": 0, "meetings": 0}
    if not WF_DB.exists():
        return stats

    wf_con = sqlite3.connect(f"file:{WF_DB}?mode=ro", uri=True)
    wf_con.row_factory = sqlite3.Row
    wf_cur = wf_con.cursor()

    # 1. Dictation History -> transcriptions
    for row in wf_cur.execute(
        "SELECT transcriptEntityId, editedText, formattedText, asrText, timestamp, duration, isArchived FROM History ORDER BY timestamp ASC"
    ):
        if row["isArchived"]:
            continue
        text = (row["editedText"] or row["formattedText"] or row["asrText"] or "").strip()
        if not text:
            continue
        raw_text = (row["asrText"] or "").strip() or None
        ts = normalize_utc_ts(row["timestamp"])
        dur_ms = int(round(float(row["duration"]) * 1000)) if row["duration"] is not None else None
        cid = f"wf-{row['transcriptEntityId']}"
        res = ow_cur.execute(
            """
            INSERT OR IGNORE INTO transcriptions
              (text, raw_text, timestamp, created_at, has_audio, audio_duration_ms,
               provider, model, status, route_kind, client_transcription_id, sync_status, account_id)
            VALUES (?, ?, ?, ?, 0, ?, 'wispr-flow-import', 'wispr-flow', 'completed', 'imported', ?, 'pending', ?)
            """,
            (text, raw_text, ts, ts, dur_ms, cid, account_id),
        )
        stats["transcriptions"] += res.rowcount

    # 2. Dictionary & Snippets -> custom_dictionary / snippets
    existing_words = {
        r[0].lower()
        for r in ow_cur.execute(
            "SELECT word FROM custom_dictionary WHERE deleted_at IS NULL AND COALESCE(account_id,'') = COALESCE(?,'')",
            (account_id,),
        ).fetchall()
    }
    existing_triggers = {
        r[0].lower()
        for r in ow_cur.execute(
            "SELECT trigger FROM snippets WHERE deleted_at IS NULL AND COALESCE(account_id,'') = COALESCE(?,'')",
            (account_id,),
        ).fetchall()
    }

    for row in wf_cur.execute("SELECT id, phrase, replacement, isSnippet, createdAt FROM Dictionary WHERE isDeleted=0"):
        phrase = (row["phrase"] or "").strip()
        replacement = (row["replacement"] or "").strip()
        ts = normalize_utc_ts(row["createdAt"])
        if row["isSnippet"] and phrase and replacement:
            if phrase.lower() not in existing_triggers:
                ow_cur.execute(
                    """
                    INSERT OR IGNORE INTO snippets
                      (trigger, replacement, client_snippet_id, sync_status, created_at, updated_at, account_id)
                    VALUES (?, ?, ?, 'pending', ?, ?, ?)
                    """,
                    (phrase, replacement, f"wf-snip-{row['id']}", ts, ts, account_id),
                )
                existing_triggers.add(phrase.lower())
                stats["snippets"] += 1
        else:
            word = replacement or phrase
            if word and word.lower() not in existing_words:
                ow_cur.execute(
                    """
                    INSERT OR IGNORE INTO custom_dictionary
                      (word, created_at, client_dict_id, source, sync_status, updated_at, account_id)
                    VALUES (?, ?, ?, 'manual', 'pending', ?, ?)
                    """,
                    (word, ts, f"wf-dict-{row['id']}", ts, account_id),
                )
                existing_words.add(word.lower())
                stats["dictionary"] += 1

    # 3. Meetings -> notes (note_type='meeting')
    for row in wf_cur.execute(
        "SELECT id, title, createdAt, modifiedAt, notes, summary, deliveredSummary, recordedMs FROM Meetings WHERE isDeleted=0 AND COALESCE(isTourDemo,0)=0"
    ):
        transcript = read_wf_meeting_transcript(row["id"])
        summary = (row["deliveredSummary"] or row["summary"] or "").strip()
        user_notes = (row["notes"] or "").strip()
        if not (transcript or summary or user_notes):
            continue
        title = (row["title"] or "Wispr Flow Meeting").strip()
        created = normalize_utc_ts(row["createdAt"])
        updated = normalize_utc_ts(row["modifiedAt"] or row["createdAt"])
        dur_sec = round(float(row["recordedMs"]) / 1000.0, 1) if row["recordedMs"] else None
        res = ow_cur.execute(
            """
            INSERT OR IGNORE INTO notes
              (title, content, enhanced_content, transcript, note_type, source_file,
               audio_duration_seconds, created_at, updated_at, client_note_id, sync_status, space_id, account_id)
            VALUES (?, ?, ?, ?, 'meeting', 'wispr-flow', ?, ?, ?, ?, 'pending', ?, ?)
            """,
            (
                title,
                user_notes or summary,
                summary or None,
                transcript or None,
                dur_sec,
                created,
                updated,
                f"wf-mtg-{row['id']}",
                space_id,
                account_id,
            ),
        )
        stats["meetings"] += res.rowcount

    wf_con.close()
    return stats


def migrate_hex(ow_cur: sqlite3.Cursor, account_id: str | None, space_id: int | None) -> dict[str, int]:
    stats = {"transcriptions": 0, "meetings": 0}

    # 1. Hex dictation history.json
    hist_file = HEX_DIR / "history.json"
    if hist_file.exists():
        data = json.loads(hist_file.read_text(encoding="utf-8"))
        entries = data.get("entries", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
        for idx, item in enumerate(entries):
            if not isinstance(item, dict):
                continue
            text = (item.get("text") or item.get("transcript") or "").strip()
            if not text:
                continue
            ts = normalize_utc_ts(item.get("timestamp") or item.get("created_at"))
            cid = f"hex-{item.get('id', idx)}"
            res = ow_cur.execute(
                """
                INSERT OR IGNORE INTO transcriptions
                  (text, timestamp, created_at, has_audio, provider, model, status, route_kind,
                   client_transcription_id, sync_status, account_id)
                VALUES (?, ?, ?, 0, 'hex-import', 'hex', 'completed', 'imported', ?, 'pending', ?)
                """,
                (text, ts, ts, cid, account_id),
            )
            stats["transcriptions"] += res.rowcount

    # 2. Hex meetings (Documents/Hex Meetings/*.md + Application Support/hex/meetings/*)
    imported_titles: set[str] = set()
    if HEX_DOCS.exists():
        for md in sorted(HEX_DOCS.glob("*.md")):
            body = md.read_text(encoding="utf-8", errors="replace").strip()
            if not body:
                continue
            title = md.stem
            imported_titles.add(title.lower())
            ts = datetime.fromtimestamp(md.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            res = ow_cur.execute(
                """
                INSERT OR IGNORE INTO notes
                  (title, content, transcript, note_type, source_file, created_at, updated_at,
                   client_note_id, sync_status, space_id, account_id)
                VALUES (?, ?, ?, 'meeting', 'hex', ?, ?, ?, 'pending', ?, ?)
                """,
                (title, body, body, ts, ts, f"hex-doc-{md.stem}", space_id, account_id),
            )
            stats["meetings"] += res.rowcount

    hex_mtgs = HEX_DIR / "meetings"
    if hex_mtgs.exists():
        for mdir in sorted(hex_mtgs.iterdir()):
            if not mdir.is_dir():
                continue
            tmd = mdir / "transcript.md"
            if not tmd.exists():
                continue
            body = tmd.read_text(encoding="utf-8", errors="replace").strip()
            if not body:
                continue
            title = f"Hex Meeting {mdir.name}"
            manifest = mdir / "manifest.json"
            if manifest.exists():
                try:
                    m = json.loads(manifest.read_text(encoding="utf-8"))
                    title = (m.get("title") or m.get("name") or title).strip()
                except Exception:
                    pass
            if any(title.lower() in t for t in imported_titles):
                continue
            ts = datetime.fromtimestamp(tmd.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            res = ow_cur.execute(
                """
                INSERT OR IGNORE INTO notes
                  (title, content, transcript, note_type, source_file, created_at, updated_at,
                   client_note_id, sync_status, space_id, account_id)
                VALUES (?, ?, ?, 'meeting', 'hex', ?, ?, ?, 'pending', ?, ?)
                """,
                (title, body, body, ts, ts, f"hex-mtg-{mdir.name}", space_id, account_id),
            )
            stats["meetings"] += res.rowcount

    return stats


def main() -> None:
    if not OW_DB.exists():
        raise SystemExit(f"OpenWhispr DB not found at {OW_DB}")

    backup = OW_DIR / "transcriptions.db.pre-migration.bak"
    if not backup.exists():
        shutil.copy2(OW_DB, backup)
        print(f"Backed up OpenWhispr DB -> {backup}")

    account_id = load_account_id()
    con = sqlite3.connect(OW_DB)
    cur = con.cursor()
    space_id = resolve_personal_space_id(cur, account_id)
    print(f"Target OpenWhispr account_id={account_id} personal space_id={space_id}")

    wf_stats = migrate_wispr_flow(cur, account_id, space_id)
    hex_stats = migrate_hex(cur, account_id, space_id)
    con.commit()

    totals = {
        "transcriptions": cur.execute("SELECT COUNT(*) FROM transcriptions WHERE deleted_at IS NULL").fetchone()[0],
        "notes": cur.execute("SELECT COUNT(*) FROM notes WHERE deleted_at IS NULL").fetchone()[0],
        "custom_dictionary": cur.execute("SELECT COUNT(*) FROM custom_dictionary WHERE deleted_at IS NULL").fetchone()[0],
        "snippets": cur.execute("SELECT COUNT(*) FROM snippets WHERE deleted_at IS NULL").fetchone()[0],
    }
    con.close()

    print("Wispr Flow imported:", wf_stats)
    print("Hex imported:       ", hex_stats)
    print("OpenWhispr totals:  ", totals)


if __name__ == "__main__":
    main()
