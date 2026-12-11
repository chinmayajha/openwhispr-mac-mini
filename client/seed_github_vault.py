"""Export OpenWhispr SQLite history (Wispr Flow + Hex migrated records) to private GitHub vault <your-username>/openwhispr-vault."""

from __future__ import annotations

import os
import re
import sqlite3
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

OW_DB = Path(os.path.expanduser("~/Library/Application Support/open-whispr/transcriptions.db"))
REPO = os.environ.get("OPENWHISPR_GITHUB_VAULT_REPO", "<your-username>/openwhispr-vault")
ACCOUNT = "chinmay"


def slugify(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")
    return s[:64] or "meeting"


def build_repo_files(root: Path) -> dict[str, int]:
    con = sqlite3.connect(f"file:{OW_DB}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    cur = con.cursor()

    acct_dir = root / "accounts" / ACCOUNT
    mtg_dir = acct_dir / "meetings"
    mtg_dir.mkdir(parents=True, exist_ok=True)

    # 1. Daily dictation logs: accounts/chinmay/YYYY-MM-DD.md
    by_day: dict[str, list[sqlite3.Row]] = defaultdict(list)
    for row in cur.execute(
        "SELECT text, raw_text, timestamp, audio_duration_ms, provider, model FROM transcriptions "
        "WHERE deleted_at IS NULL ORDER BY timestamp ASC"
    ):
        day = (row["timestamp"] or "unknown")[:10]
        by_day[day].append(row)

    total_dictations = 0
    for day, rows in sorted(by_day.items()):
        lines = [f"# Dictations — {ACCOUNT} — {day}\n"]
        for r in rows:
            ts = (r["timestamp"] or "")[11:19] or "00:00:00"
            dur = f" · {r['audio_duration_ms']/1000:.1f}s" if r["audio_duration_ms"] else ""
            src = r["model"] or r["provider"] or "dictation"
            lines.append(f"## {ts} UTC · `{src}`{dur}\n")
            lines.append(f"{r['text'].strip()}\n")
            raw = (r["raw_text"] or "").strip()
            if raw and raw != r["text"].strip():
                lines.append(f"> _Raw ASR:_ {raw}\n")
            lines.append("")
            total_dictations += 1
        (acct_dir / f"{day}.md").write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")

    # 2. Meeting notes & transcripts: accounts/chinmay/meetings/YYYY-MM-DD-<slug>.md
    total_meetings = 0
    for row in cur.execute(
        "SELECT title, content, enhanced_content, transcript, source_file, created_at FROM notes "
        "WHERE deleted_at IS NULL ORDER BY created_at ASC"
    ):
        day = (row["created_at"] or "unknown")[:10]
        title = (row["title"] or "Meeting").strip()
        fname = f"{day}-{slugify(title)}.md"
        parts = [f"# {title}\n", f"- **Date (UTC):** {row['created_at']}", f"- **Source:** `{row['source_file'] or 'openwhispr'}`\n"]
        summary = (row["enhanced_content"] or "").strip()
        content = (row["content"] or "").strip()
        transcript = (row["transcript"] or "").strip()
        if summary:
            parts.append("## Summary\n\n" + summary + "\n")
        elif content and content != transcript:
            parts.append("## Notes\n\n" + content + "\n")
        if transcript:
            parts.append("## Transcript\n\n" + transcript + "\n")
        (mtg_dir / fname).write_text("\n".join(parts).rstrip() + "\n", encoding="utf-8")
        total_meetings += 1

    # 3. Dictionary & snippets
    words = [r[0] for r in cur.execute("SELECT word FROM custom_dictionary WHERE deleted_at IS NULL ORDER BY lower(word)").fetchall()]
    snips = cur.execute("SELECT trigger, replacement FROM snippets WHERE deleted_at IS NULL ORDER BY lower(trigger)").fetchall()
    dlines = [f"# Custom Dictionary & Snippets — {ACCOUNT}\n", "## Custom Dictionary\n"]
    dlines.extend(f"- `{w}`" for w in words)
    dlines.append("\n## Snippets\n")
    for s in snips:
        dlines.append(f"- **`{s['trigger']}`** → {s['replacement']}")
    (acct_dir / "dictionary-and-snippets.md").write_text("\n".join(dlines).rstrip() + "\n", encoding="utf-8")

    # 4. Top-level README
    (root / "README.md").write_text(
        "# OpenWhispr Private Transcript Vault\n\n"
        "Private, centralized transcript storage populated automatically by the stateless M4 Mac mini OpenWhispr server.\n\n"
        "## Layout\n"
        "- `accounts/<account>/YYYY-MM-DD.md` — Daily dictations segregated by API-key account (from macOS, Android, iOS, Linux, Windows, CLI)\n"
        "- `accounts/<account>/meetings/` — Imported & recorded meeting transcripts\n"
        "- `accounts/<account>/dictionary-and-snippets.md` — Custom vocabulary & snippets\n",
        encoding="utf-8",
    )

    con.close()
    return {
        "days": len(by_day),
        "dictations": total_dictations,
        "meetings": total_meetings,
        "dictionary": len(words),
        "snippets": len(snips),
    }


def main() -> None:
    token = subprocess.check_output(["gh", "auth", "token"], text=True).strip()
    remote = f"https://x-access-token:{token}@github.com/{REPO}.git"
    with tempfile.TemporaryDirectory(prefix="ow_vault_seed_") as tmp:
        root = Path(tmp)
        stats = build_repo_files(root)
        subprocess.run(["git", "init", "-b", "main"], cwd=root, check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["git", "config", "user.name", "OpenWhispr Vault"], cwd=root, check=True)
        subprocess.run(["git", "config", "user.email", "openwhispr-vault@users.noreply.github.com"], cwd=root, check=True)
        subprocess.run(["git", "add", "."], cwd=root, check=True)
        subprocess.run(["git", "commit", "-m", "chore: seed migrated Wispr Flow and Hex transcript archive"], cwd=root, check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["git", "remote", "add", "origin", remote], cwd=root, check=True)
        subprocess.run(["git", "push", "-u", "origin", "main"], cwd=root, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    print("Seeded private GitHub vault:", REPO, stats)


if __name__ == "__main__":
    main()
