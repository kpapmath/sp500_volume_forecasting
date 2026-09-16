# AI agent transcripts

Full, machine-readable record of the Claude Code conversations used to build this
project, produced by `scripts/export_ai_transcripts.py`.

Claude Code logs every session as JSONL under `~/.claude/projects/<slug>/`. That
location is outside the repository and is pruned automatically, so the exporter
mirrors the sessions belonging to this project into this directory. Sessions are
selected by the working directory recorded in each log entry, so only work done in
this project folder is included.

## Layout

| Path | Contents |
| --- | --- |
| `index.json` | Manifest of every exported session (ids, times, models, counts, opening prompt). |
| `raw/<session>.jsonl` | Sanitised copy of the Claude Code session log — one JSON object per line. |
| `raw/<session>/` | Sidecar files for oversized tool results, when Claude Code offloaded them. |
| `sessions/<session>.json` | Normalised transcript with a stable schema (below). |
| `markdown/<session>.md` | Human-readable rendering of the same conversation. |

## `sessions/<session>.json` schema (`schema_version` 1.0)

```
session_id              string    Claude Code session UUID
source                  string    always "claude-code"
project_root            string    absolute path the session ran in
git_branches            [string]  branches seen during the session
claude_code_versions    [string]  CLI versions seen during the session
models                  [string]  model ids used
started_at / ended_at   string    ISO-8601 UTC timestamps
counts                  object    messages, user_messages, assistant_messages,
                                  tool_calls, and non_message_entries (session
                                  bookkeeping records kept only in the raw copy)
messages                [object]  ordered conversation, each:
  index                 int       position in the session
  uuid / parent_uuid    string    Claude Code message identity and reply linkage
  timestamp             string    ISO-8601 UTC
  role                  string    "user" | "assistant" | "system"
  is_sidechain          bool      true for subagent conversations
  model                 string    assistant messages only
  usage                 object    token counts, assistant messages only
  content               [object]  typed blocks:
    {type: "text" | "thinking", text}
    {type: "tool_use", id, name, input}
    {type: "tool_result", tool_use_id, is_error, truncated, text}
```

Tool results in the normalised files are truncated at 20 000 characters
(`truncated: true` marks it); the `raw/` copies are never truncated.

## Regenerating

```
make transcripts          # or: python3 scripts/export_ai_transcripts.py
```

The export also refreshes automatically: `.claude/settings.json` registers `Stop`
and `SessionEnd` hooks that run the exporter after every Claude Code response and
at the end of each session. The export is idempotent — rerunning it rewrites the
same files from the current session logs.

## Sanitisation

The exporter replaces common credential patterns (API keys, GitHub/Slack tokens,
AWS key ids, private-key headers) with `[REDACTED:...]` markers in both the raw
and normalised outputs. It also normalises legacy model labels to the current
contiguous M0-M4 ladder, so archived commands and output do not reintroduce stale
identifiers. No credentials were used in this project; the credential filter is
a safeguard, not a cleanup of known secrets.
