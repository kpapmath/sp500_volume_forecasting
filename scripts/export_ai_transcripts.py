#!/usr/bin/env python3
"""Export the Claude Code conversations for this project to documents/ai_transcripts.

Claude Code writes every session to a JSONL file under ~/.claude/projects/<slug>/.
Those files are outside the repository and are pruned after `cleanupPeriodDays`, so
this script mirrors the ones belonging to this project into the repository in a
machine-readable form:

    documents/ai_transcripts/
        index.json              manifest of every exported session
        README.md               schema documentation (hand-written, not generated)
        raw/<session>.jsonl     sanitised copy of the Claude Code session log
        raw/<session>/          sidecar files (large tool results) when present
        sessions/<session>.json normalised transcript (schema below)
        markdown/<session>.md   human-readable rendering of the same content

Sessions are matched by the `cwd` recorded in each entry, not by the directory
name, so a session is exported only if it actually ran in this project.

Usage:
    python3 scripts/export_ai_transcripts.py            # refresh the export
    python3 scripts/export_ai_transcripts.py --quiet    # no stdout (used by hooks)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = PROJECT_ROOT / "documents" / "ai_transcripts"

# Entry types that carry conversation content; everything else in the JSONL
# (mode switches, file snapshots, title updates, ...) is session bookkeeping and
# is counted but not reproduced in the normalised output.
MESSAGE_TYPES = {"user", "assistant", "system"}

# Conservative patterns for credentials that could end up in a shell command or
# a tool result. The raw copy is redacted too, so nothing secret is committed.
REDACTIONS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}"), "[REDACTED:anthropic-key]"),
    (re.compile(r"sk-[A-Za-z0-9]{32,}"), "[REDACTED:api-key]"),
    (re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"), "[REDACTED:github-token]"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "[REDACTED:aws-key-id]"),
    (re.compile(r"xox[baprs]-[A-Za-z0-9\-]{10,}"), "[REDACTED:slack-token]"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), "[REDACTED:private-key]"),
]

# Keep archived conversations consistent with the current contiguous M0-M4
# ladder. The lookahead treats an underscore as a model-name separator while
# avoiding replacements inside unrelated identifiers.
LEGACY_MODEL_NAME = re.compile(r"(?P<prefix>[Mm])(?P<legacy>4a|5)(?=\b|_)")


def current_model_name(match: re.Match[str]) -> str:
    """Map a legacy ladder token to its contiguous current identifier."""
    number = "3" if match.group("legacy") == "4a" else "4"
    return f"{match.group('prefix')}{number}"


def redact(text: str) -> str:
    """Strip credentials and rewrite legacy model names. Applied to every export."""
    for pattern, placeholder in REDACTIONS:
        text = pattern.sub(placeholder, text)
    return LEGACY_MODEL_NAME.sub(current_model_name, text)


def claude_projects_dir() -> Path:
    """Where Claude Code keeps its session logs, honouring `CLAUDE_CONFIG_DIR`."""
    config_home = os.environ.get("CLAUDE_CONFIG_DIR")
    base = Path(config_home) if config_home else Path.home() / ".claude"
    return base / "projects"


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Yield the entries of a session log, tolerating a partially written tail.

    The log of the session that is currently running may be appended to while we
    read it, so a truncated final line is expected rather than exceptional.
    """
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def belongs_to_project(entries: list[dict[str, Any]], project_root: Path) -> bool:
    """Whether any entry ran in this project's directory.

    Matched on the recorded `cwd` rather than the log's directory name: the
    directory is a slug of the path and two projects can collide in it.
    """
    root = str(project_root)
    return any(entry.get("cwd") == root for entry in entries)


def text_of(block: Any) -> str:
    """Pull the text out of a content block of any shape, recursing into lists.

    The session log holds several block layouts, and a new one should degrade to
    an empty string rather than break the export.
    """
    if isinstance(block, str):
        return block
    if isinstance(block, dict):
        # "thinking" blocks carry their text under `thinking`, not `text`.
        return str(block.get("text") or block.get("thinking") or block.get("content") or "")
    if isinstance(block, list):
        return "\n".join(text_of(item) for item in block)
    return ""


def normalise_content(content: Any, max_chars: int) -> list[dict[str, Any]]:
    """Reduce a message's content to typed blocks with stable field names."""
    if isinstance(content, str):
        return [{"type": "text", "text": redact(content)}]
    if not isinstance(content, list):
        return []

    blocks: list[dict[str, Any]] = []
    for raw in content:
        if not isinstance(raw, dict):
            blocks.append({"type": "text", "text": redact(text_of(raw))})
            continue

        kind = raw.get("type", "unknown")
        if kind in ("text", "thinking", "redacted_thinking"):
            blocks.append({"type": kind, "text": redact(text_of(raw))})
        elif kind == "tool_use":
            blocks.append(
                {
                    "type": "tool_use",
                    "id": raw.get("id"),
                    "name": raw.get("name"),
                    "input": json.loads(redact(json.dumps(raw.get("input", {})))),
                }
            )
        elif kind == "tool_result":
            body = redact(text_of(raw.get("content")))
            truncated = len(body) > max_chars
            blocks.append(
                {
                    "type": "tool_result",
                    "tool_use_id": raw.get("tool_use_id"),
                    "is_error": bool(raw.get("is_error", False)),
                    "truncated": truncated,
                    "text": body[:max_chars] + ("\n[... truncated ...]" if truncated else ""),
                }
            )
        else:
            blocks.append({"type": kind, "text": redact(text_of(raw))})
    return blocks


def normalise_session(
    entries: list[dict[str, Any]], session_id: str, max_chars: int
) -> dict[str, Any]:
    """Turn a raw session log into the documented transcript schema.

    Conversation content becomes `messages`; everything else — mode switches,
    file snapshots, title updates — is tallied by type under
    `counts.non_message_entries` rather than dropped silently, so the export can
    be reconciled against the log it came from.
    """
    messages: list[dict[str, Any]] = []
    tool_calls = 0
    models: set[str] = set()
    versions: set[str] = set()
    branches: set[str] = set()
    timestamps: list[str] = []
    skipped: dict[str, int] = {}

    for entry in entries:
        kind = entry.get("type")
        if kind not in MESSAGE_TYPES or "message" not in entry:
            skipped[str(kind)] = skipped.get(str(kind), 0) + 1
            continue

        message = entry["message"]
        blocks = normalise_content(message.get("content"), max_chars)
        tool_calls += sum(1 for block in blocks if block["type"] == "tool_use")

        if message.get("model"):
            models.add(message["model"])
        if entry.get("version"):
            versions.add(entry["version"])
        if entry.get("gitBranch"):
            branches.add(entry["gitBranch"])
        if entry.get("timestamp"):
            timestamps.append(entry["timestamp"])

        record: dict[str, Any] = {
            "index": len(messages),
            "uuid": entry.get("uuid"),
            "parent_uuid": entry.get("parentUuid"),
            "timestamp": entry.get("timestamp"),
            "role": message.get("role", kind),
            "is_sidechain": bool(entry.get("isSidechain", False)),
            "content": blocks,
        }
        if message.get("model"):
            record["model"] = message["model"]
        if isinstance(message.get("usage"), dict):
            usage = message["usage"]
            record["usage"] = {
                "input_tokens": usage.get("input_tokens"),
                "output_tokens": usage.get("output_tokens"),
                "cache_read_input_tokens": usage.get("cache_read_input_tokens"),
                "cache_creation_input_tokens": usage.get("cache_creation_input_tokens"),
            }
        messages.append(record)

    # Sorted rather than taken in file order: the log is append-ordered by
    # arrival, which is not quite the same thing.
    timestamps.sort()
    return {
        "schema_version": SCHEMA_VERSION,
        "session_id": session_id,
        "source": "claude-code",
        "project_root": str(PROJECT_ROOT),
        "git_branches": sorted(branches),
        "claude_code_versions": sorted(versions),
        "models": sorted(models),
        "started_at": timestamps[0] if timestamps else None,
        "ended_at": timestamps[-1] if timestamps else None,
        "counts": {
            "messages": len(messages),
            "user_messages": sum(1 for m in messages if m["role"] == "user"),
            "assistant_messages": sum(1 for m in messages if m["role"] == "assistant"),
            "tool_calls": tool_calls,
            "non_message_entries": skipped,
        },
        "messages": messages,
    }


def first_prompt(session: dict[str, Any]) -> str:
    """The opening user text, collapsed to one line, for the manifest.

    Enough to recognise a session by in `index.json` without opening it.
    """
    for message in session["messages"]:
        if message["role"] != "user":
            continue
        for block in message["content"]:
            if block["type"] == "text" and block["text"].strip():
                return " ".join(block["text"].split())[:200]
    return ""


def render_markdown(session: dict[str, Any]) -> str:
    """Render one normalised session as readable Markdown.

    A lossy view of the JSON, by design: thinking goes in a collapsed block and
    tool payloads are clipped, so a long session stays readable. The normalised
    JSON remains the complete record.
    """
    lines = [
        f"# Claude Code session `{session['session_id']}`",
        "",
        f"- Started: {session['started_at']}",
        f"- Ended: {session['ended_at']}",
        f"- Models: {', '.join(session['models']) or 'n/a'}",
        f"- Messages: {session['counts']['messages']} "
        f"({session['counts']['tool_calls']} tool calls)",
        "",
        "---",
        "",
    ]
    for message in session["messages"]:
        body: list[str] = []
        for block in message["content"]:
            if block["type"] in ("text", "thinking", "redacted_thinking"):
                # Thinking text is not persisted in the session log when thinking
                # summaries are off; the empty block is kept in the JSON only.
                if not block["text"].strip():
                    continue
                if block["type"] == "text":
                    body.extend([block["text"], ""])
                else:
                    body.extend([
                        "<details><summary>thinking</summary>",
                        "",
                        block["text"],
                        "",
                        "</details>",
                        "",
                    ])
            elif block["type"] == "tool_use":
                body.append(f"**Tool call — {block['name']}**")
                body.extend(["```json", json.dumps(block["input"], indent=2)[:4000], "```", ""])
            elif block["type"] == "tool_result":
                label = "Tool result (error)" if block["is_error"] else "Tool result"
                body.append(f"**{label}**")
                body.extend(["```", block["text"][:4000], "```", ""])

        # A message whose blocks were all empty — bookkeeping with no content —
        # gets no heading rather than an empty section.
        if not body:
            continue

        heading = message["role"].capitalize()
        if message["is_sidechain"]:
            heading += " (subagent)"
        lines.extend([f"## {heading} — {message['timestamp']}", ""])
        lines.extend(body)
        lines.append("")
    return "\n".join(lines)


def export(out_dir: Path, max_chars: int, quiet: bool) -> int:
    """Mirror every session belonging to this project, and write the manifest."""
    projects_dir = claude_projects_dir()
    if not projects_dir.is_dir():
        print(f"No Claude Code project logs found at {projects_dir}", file=sys.stderr)
        return 1

    raw_dir = out_dir / "raw"
    sessions_dir = out_dir / "sessions"
    markdown_dir = out_dir / "markdown"
    for directory in (raw_dir, sessions_dir, markdown_dir):
        directory.mkdir(parents=True, exist_ok=True)

    manifest: list[dict[str, Any]] = []
    for log_path in sorted(projects_dir.glob("*/*.jsonl")):
        entries = list(read_jsonl(log_path))
        # Every log under ~/.claude/projects is considered, and those from other
        # projects are filtered out here rather than by guessing at the slug.
        if not entries or not belongs_to_project(entries, PROJECT_ROOT):
            continue

        session_id = log_path.stem
        session = normalise_session(entries, session_id, max_chars)
        # A session that was opened and abandoned has bookkeeping entries but no
        # conversation; exporting it would add three empty files.
        if session["counts"]["messages"] == 0:
            continue

        (raw_dir / f"{session_id}.jsonl").write_text(
            redact(log_path.read_text(encoding="utf-8", errors="replace")), encoding="utf-8"
        )

        # Claude Code offloads oversized tool results to a sidecar directory next
        # to the log; copy it so the raw record stays self-contained.
        sidecar = log_path.with_suffix("")
        if sidecar.is_dir():
            destination = raw_dir / session_id
            shutil.rmtree(destination, ignore_errors=True)
            shutil.copytree(sidecar, destination)

        (sessions_dir / f"{session_id}.json").write_text(
            json.dumps(session, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (markdown_dir / f"{session_id}.md").write_text(
            render_markdown(session), encoding="utf-8"
        )

        manifest.append(
            {
                "session_id": session_id,
                "started_at": session["started_at"],
                "ended_at": session["ended_at"],
                "git_branches": session["git_branches"],
                "models": session["models"],
                "counts": session["counts"],
                "first_prompt": first_prompt(session),
                "files": {
                    "raw": f"raw/{session_id}.jsonl",
                    "normalised": f"sessions/{session_id}.json",
                    "markdown": f"markdown/{session_id}.md",
                },
            }
        )

    # Chronological, with a session that has no timestamps sorting first rather
    # than raising on the comparison.
    manifest.sort(key=lambda item: item["started_at"] or "")
    index = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "project_root": str(PROJECT_ROOT),
        "source": "claude-code session logs (~/.claude/projects)",
        "session_count": len(manifest),
        "message_count": sum(item["counts"]["messages"] for item in manifest),
        "sessions": manifest,
    }
    (out_dir / "index.json").write_text(
        json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    if not quiet:
        print(
            f"Exported {len(manifest)} session(s), "
            f"{index['message_count']} messages -> {out_dir.relative_to(PROJECT_ROOT)}"
        )
    return 0


def main() -> int:
    """Parse the flags and run the export."""
    # This script stands alone — no `cli` import — so that a Claude Code hook can
    # run it without the project's virtualenv on the path.
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--max-tool-result-chars",
        type=int,
        default=20000,
        help="truncation limit for tool results in the normalised output "
        "(the raw JSONL copy is never truncated)",
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    return export(args.out_dir.resolve(), args.max_tool_result_chars, args.quiet)


if __name__ == "__main__":
    raise SystemExit(main())
