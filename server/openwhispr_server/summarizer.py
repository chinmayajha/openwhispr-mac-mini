"""Local SLM/LLM transcript and unstructured-notes summarization backend with map-reduce long-context safety."""

from __future__ import annotations

import re
from typing import Any, Protocol

import httpx

from openwhispr_server.backends import strip_think_tags

USER_AGENT = "OpenAI File Downloader, XaiImageApiFetch/1.0"

SUMMARY_SYSTEM_PROMPT = """You are a precise meeting and notes assistant. Convert the provided transcript or unstructured notes into clean, well-structured Markdown.

Output ONLY these sections in this exact order (no preamble, no closing remarks, no internal reasoning):

## Summary
2-4 concise sentences summarizing the overall purpose, outcome, and key takeaways.

## People Mentioned
- **<Exact Name>** — brief role or involvement mentioned in the transcript (note if absent/on PTO). If no people are named, write `- None mentioned.`

## Key Topics
- Concise bullet points grouping the main subjects discussed, preserving exact technical terms, metrics, and numbers.

## Decisions
- Concrete decisions or agreements reached. Never list rejected proposals or hypothetical suggestions as decisions. If none, write `- None.`

## Action Items
- [ ] **<Owner>** — <specific task> *(deadline if stated)*
Only include real commitments or assignments. If someone was reassigned or explicitly declined a task, do not assign it to them. If none, write `- None.`

## Open Questions
- Unresolved questions or follow-ups explicitly raised. If none, write `- None.`

Rules:
- Resolve self-corrections (use only the final corrected person, number, date, or decision).
- Understand English and Hinglish accurately; write the final structured summary in clear English while preserving exact Indian/proper names and technical terms.
- Never invent people, facts, or deadlines not present in the source text."""

_PEOPLE_SEC_RE = re.compile(r"^##\s+People Mentioned\s*$(.*?)(?=^##\s+|\Z)", re.MULTILINE | re.DOTALL | re.IGNORECASE)
_BOLD_NAME_RE = re.compile(r"^\s*[-*]\s+\*\*([^*]+)\*\*")
_PLAIN_NAME_RE = re.compile(r"^\s*[-*]\s+([^:\n—–-]+?)\s*(?:—|–|-|:)")


class SummarizerBackend(Protocol):
    model_id: str

    def complete(self, messages: list[dict[str, Any]], *, temperature: float = 0.1, max_tokens: int = 1600) -> str: ...

    def summarize(self, text: str, *, title: str = "", participants: list[str] | None = None) -> str: ...


def extract_people_from_summary(summary_md: str) -> list[str]:
    """Extract person names from the `## People Mentioned` Markdown section."""
    match = _PEOPLE_SEC_RE.search(summary_md or "")
    if not match:
        return []
    names: list[str] = []
    for line in match.group(1).splitlines():
        found = _BOLD_NAME_RE.match(line) or _PLAIN_NAME_RE.match(line)
        if found:
            name = found.group(1).strip().rstrip(":—-")
            if name and name.lower() not in {"none", "none mentioned", "n/a"}:
                names.append(name)
    return list(dict.fromkeys(names))


def split_text_for_summary(text: str, max_chars: int = 60_000) -> list[str]:
    """Split a very long transcript on paragraph/line boundaries so every piece fits inside context."""
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return [cleaned] if cleaned else []
    chunks: list[str] = []
    current: list[str] = []
    cur_len = 0
    for para in cleaned.split("\n\n"):
        if cur_len and cur_len + len(para) + 2 > max_chars:
            chunks.append("\n\n".join(current))
            current, cur_len = [para], len(para)
        else:
            current.append(para)
            cur_len += len(para) + 2
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def _build_user_prompt(text: str, title: str, participants: list[str] | None) -> str:
    header: list[str] = []
    if title.strip():
        header.append(f"Title: {title.strip()}")
    if participants:
        header.append("Known participants: " + ", ".join(p.strip() for p in participants if p.strip()))
    prefix = ("\n".join(header) + "\n\n") if header else ""
    return f"{prefix}Source transcript / notes:\n\n{text.strip()}"


class OpenAiProxySummarizerBackend:
    """OpenAI-compatible client targeting the dedicated local llama-server summarizer instance."""

    def __init__(
        self,
        model_id: str,
        base_url: str,
        *,
        timeout_sec: float = 300.0,
        max_single_pass_chars: int = 64_000,
    ) -> None:
        self.model_id = model_id
        self._url = f"{base_url.rstrip('/')}/v1/chat/completions"
        self._client = httpx.Client(timeout=timeout_sec, headers={"User-Agent": USER_AGENT})
        self._max_single_pass_chars = max_single_pass_chars

    def complete(self, messages: list[dict[str, Any]], *, temperature: float = 0.1, max_tokens: int = 1600) -> str:
        payload = {
            "model": self.model_id,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        resp = self._client.post(self._url, json=payload)
        resp.raise_for_status()
        raw = resp.json()["choices"][0]["message"]["content"] or ""
        return strip_think_tags(raw)

    def _summarize_once(self, text: str, title: str, participants: list[str] | None) -> str:
        messages = [
            {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
            {"role": "user", "content": _build_user_prompt(text, title, participants)},
        ]
        return self.complete(messages, temperature=0.1, max_tokens=1600)

    def summarize(self, text: str, *, title: str = "", participants: list[str] | None = None) -> str:
        pieces = split_text_for_summary(text, max_chars=self._max_single_pass_chars)
        if not pieces:
            return ""
        if len(pieces) == 1:
            return self._summarize_once(pieces[0], title, participants)
        partials = [
            f"### Part {idx + 1}/{len(pieces)}\n\n{self._summarize_once(piece, f'{title} (Part {idx + 1})', participants)}"
            for idx, piece in enumerate(pieces)
        ]
        combined = "Combine these partial summaries from one long session into a single unified summary without duplicates:\n\n" + "\n\n".join(partials)
        return self._summarize_once(combined, title, participants)
