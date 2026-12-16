# mini-agent

A small personal assistant that runs in your terminal and on Telegram, powered
by Ollama Cloud. One shared session across both channels, nine tools, streamed
replies, context summarisation and image understanding.

The assistant's name and personality come from `IDENTITY.md`, `SOUL.md` and
`USER.md`. Nothing about them is hardcoded.

## Requirements

- Python 3.11 or newer (the project uses [uv](https://docs.astral.sh/uv/))
- An Ollama Cloud API key: <https://ollama.com/settings/keys>
- Optional: a Telegram bot token from [BotFather](https://t.me/BotFather)

## Setup

```sh
uv sync
```

`.env` in this folder:

```sh
OLLAMA_HOST=https://ollama.com
OLLAMA_API_KEY=...
OLLAMA_MODEL=deepseek-v4.1-flash
TELEGRAM_BOT_TOKEN=...          # optional; Telegram is off when empty
TELEGRAM_ALLOW_FROM=123456789   # numeric Telegram user IDs, comma separated
```

`TELEGRAM_ALLOW_FROM` accepts more than one ID. To find yours, send `/start` in a
private chat; an unknown sender gets their own ID back and nothing else.

The project `.env` is authoritative: it overrides `OLLAMA_*` values that may be
set in your shell (a local Ollama install often sets `OLLAMA_HOST`).

Run it:

```sh
uv run mini-agent
```

## Files the assistant reads

| Path | Role |
|---|---|
| `IDENTITY.md`, `SOUL.md`, `USER.md` | Required. Read on every turn, never written by the assistant. |
| `workspace/MEMORY.md` | Long-term memory. Created from a template if missing; the assistant updates it. |
| `skills/<name>/SKILL.md` | Skills. Listed in the prompt by name, `when:` trigger and description; the assistant reads the full file when a task matches. Never written by the framework. |
| `OllamaResearch.md` | Reference notes. Not read by the assistant. |

## Skills

A skill is a folder under `skills/` containing a `SKILL.md`. The body is not
injected: the prompt carries an index, and the assistant reads the file (and any
`references/`, `scripts/` or `assets/` beside it) when a task matches.

```markdown
---
name: ffmpeg-video-editor
description: >
  A complete FFmpeg-powered video editing agent: trimming, transcoding,
  concatenating, subtitles, color grading, audio normalisation, hardware
  acceleration and social-media exports.
when: >
  Use whenever the user wants anything with video or audio, including "convert
  this video", "make it smaller" or "add my logo"; also for codec questions.
---

# FFmpeg Video Editor

...
```

| Field | Use |
|---|---|
| `name` | Skill identifier. Defaults to the folder name. |
| `description` | Human-facing summary. Indexed up to 1,200 characters, cut on a word boundary and ending with `…` when shortened. Without frontmatter, the first paragraph of the body is used. |
| `when` | Optional trigger sentence. Indexed verbatim, never truncated. When present, the index shows `- name — when: <when>` and the description on the following indented line. |

Keep the trigger in `when:`. A long description is capped, so the sentence that
decides relevance must not be buried at the end of it. If a description is
shortened, `skill_description_truncated` is appended to `.runtime/log.jsonl`
with the skill name and the original length.

Personal skills are ignored by git (`skills/*` in `.gitignore`). Shipped system
skills are whitelisted one by one; currently that is `skills/planning/`.

## Commands

Both channels: `/new` (clear the conversation), `/stop` (stop the running turn),
`/status`, `/help`, and `/plan` (show the current step plan; `/plan clear`
removes it). Terminal only: `/exit` and `/paste`. In the terminal, `Ctrl+C`
stops a running turn. `/stop` also kills a shell command that is already
running; the process tree is terminated within about a second.

Messages from both channels share one session: a Telegram turn is shown in the
terminal, and both write to the same history. Only one turn runs at a time.
Telegram messages wait in a queue (at most 64; when full, the message is
dropped with a reply). A terminal message waits for the running turn with a
notice; `Ctrl+C` or `/stop` cancels that turn and the typed message then runs.
`/stop` and `/new` also clear the Telegram queue and say how many messages were
dropped.

## Terminal input

- Paste multi-line text directly, then press Enter. Bracketed paste keeps the
  whole block in the editor and sends it as one message.
- `Alt+Enter` inserts a newline while composing.
- On terminals without bracketed paste, type `/paste`, paste, then finish with a
  line containing only `.`.
- Up and down browse this session's input history.
- A multi-line block is always treated as a message, even if its first line
  starts with `/`.

## Tools

| Tool | What it does |
|---|---|
| `read_file` | Read a text file with numbered lines; `offset` / `limit` for large files |
| `write_file` | Create a file, or overwrite one that was read first |
| `edit_file` | Exact-string replace; unique match unless `replace_all`; creates a missing file |
| `list_directory` | Folder tree, skipping caches and dependency folders |
| `grep` | Regex content search; uses `rg` when installed, otherwise pure Python |
| `bash` | One fresh process per call, in the working folder; timeout and output caps; `/stop` kills a running command |
| `web_search` | Ollama hosted web search (up to 10 results) |
| `read_url` | Fetch a page through Ollama, or download and strip HTML directly |
| `plan` | Create or update the step checklist shown in the prompt and terminal |

## Folders

- `workspace/` — the working folder. Shell commands start here, relative tool
  paths resolve here, and new files belong here. Received images are saved to
  `workspace/inbox/`.
- `.runtime/` — `session.json` (the conversation), `telegram.json` (the Telegram
  update offset) and `log.jsonl` (one line per tool call and turn, rotated at 5 MB).
- `.venv/`, `.env` — as usual for a Python project. Both are git-ignored.

The file tools refuse to create or edit files inside this project folder outside
`workspace/`, so the code, the identity files, `skills/` and `.runtime/` stay
untouched. Set `MINI_AGENT_RESTRICT_PROJECT_WRITES=false` to lift that boundary.
Elsewhere on disk the assistant may write when a task needs it.
Shell commands are not sandboxed: a command with an absolute path can still
write anywhere. The prompt forbids it and every call is logged.

## How a turn works

1. The user message (plus any images) is appended to the session.
2. Before a turn, if the estimated prompt exceeds `compact_at_tokens` (default
   150,000), older user turns are replaced by a model-written summary. The cut
   always falls on a user turn, so tool calls never lose their results.
3. Before every model call inside a turn, if the prompt would exceed the budget,
   the oldest tool results are shortened to a head and tail with a note to re-run
   the tool. The newest results are kept intact. If the API still reports a
   context overflow, the trim is repeated once and the request retried.
4. Each round sends the full system prompt, the current plan, the summary and
   the history, with the nine tool definitions, and streams the reply.
5. Tool calls are executed in order and their results appended, then the model
   is called again. After 40 rounds a final answer is requested without tools.
6. The session is written at most once per second while it changes, and flushed
   at the end of every turn, on cancel, on `/new`, on compaction and at
   shutdown. A hard crash can lose the last second of history; the session is
   repaired on load.

The system prompt is rebuilt on every turn from the identity files, memory, a
skills index, runtime facts (platform, shell, date, folders) and the operating
rules. Edits to those files take effect on the next message without a restart.

## Planning

The `plan` tool holds a Markdown checklist (`- [x] done`, `- [>] in progress`,
`- [ ] pending`). The harness saves it with the session, renders it in the
terminal whenever it changes, and re-injects it into the system prompt before
every model call, so it survives trimming, compaction and a restart. Only one
step can be in progress. When every step is done the plan is cleared
automatically. `/plan` shows it on both channels.

The planning skill (`skills/planning/SKILL.md`) supplies the method: scope,
explore, write 3–10 verifiable steps, work one at a time, replan when you learn
something, verify at the end. It also tells the agent to write plans that are
deliverables to `workspace/plans/<name>.md`.

The prompt rules cover tasks where the skill is not consulted: three or more
steps, or several files, should get a plan.

## Terminal formatting

Replies are rendered as Markdown with a fixed dark palette, live while they
stream:

- headings in lavender, left aligned
- bullets and numbers in amber, with bold lead-ins in amber
- inline code, paths and commands in bright green, with no backticks
- fenced code blocks on a slate background with syntax highlighting
- tables with box-drawing borders, lavender headers, wrapped to the terminal width
- body text in a light grey; Markdown syntax characters never appear literally

The renderer is `mini_agent/render.py` (rich). When stdout is redirected the same
layout is printed without colours. Telegram replies stay plain text.

## Telegram

- Private chats only, and only user IDs listed in `TELEGRAM_ALLOW_FROM`.
- Text, photos and image files. Albums are combined into one message (up to four
  images); a caption becomes the message text.
- Replies are plain text, split below 4000 characters without breaking code
  fences. While tools run, a temporary status message is created and edited with
  the current activity, for example "Working… · Searching files: API_KEY". It is
  deleted just before the final answer is sent; the answer is sent whole rather
  than streamed as a draft. The native typing indicator is shown while the turn
  starts.
- Images are downloaded, resized to at most 2048 px on the long side and saved
  in `workspace/inbox/`. They are sent to the model as image input, and the
  saved path is included in the message so the assistant can process the file
  with its tools. The eight most recent images stay in context.
- The update offset is saved to `.runtime/telegram.json` before a message is
  handled. Delivery is at-most-once: after a crash, a message that was being
  handled is dropped rather than replayed, because replaying a turn could repeat
  file writes. On a clean shutdown, queued messages get a "please resend" note.
- No image generation.

## Images and privacy

Images are analysed by Ollama Cloud, the same as text.

Secrets:

- Shell commands inherit an environment with anything named `KEY`, `TOKEN`,
  `SECRET`, `PASSWORD`, `PASSWD` or `CREDENTIAL` removed. Variables whose value
  contains a configured secret are removed too, so a credential copied into a
  harmless-looking name does not leak.
- `read_file` and `grep` refuse `.env` and `.env.*`; `write_file` and
  `edit_file` refuse to change them; shell commands that name `.env` as a path
  are blocked. This is a tripwire, not a sandbox: an obfuscated command or a
  script can still read files on disk. Keep the API key scoped and rotate it if
  it is ever exposed.

## Running without a terminal (Linux service)

Use `--headless` so the process stays alive without a TTY:

```ini
[Unit]
Description=mini-agent
After=network-online.target

[Service]
WorkingDirectory=/opt/mini-agent
Environment=MINI_AGENT_HOME=/opt/mini-agent
ExecStart=/opt/mini-agent/.venv/bin/python -m mini_agent --headless
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

`--headless` is implied when stdin is not a terminal and Telegram is configured.

## Testing

```sh
uv run pytest                       # offline tests, no network
uv run python -m mini_agent --once "hello"
```

`--once` runs one turn, prints the reply and exits. Use `--no-telegram` if you
want to be sure the bot is not polled.

## Limits

- Windows uses PowerShell for the `bash` tool (a fresh `pwsh` or `powershell`
  process per call). Linux uses `bash`. On Windows, `.sh` scripts in skills are
  not directly runnable; the model works with PowerShell commands instead.
- There are no approval prompts. Every tool call is logged; the allowlist and
  private-chat check are the boundary for Telegram.
- `read_url`'s direct fallback only fetches public addresses. Localhost, private
  ranges and link-local metadata addresses (`169.254.169.254`) are blocked, and
  every redirect is checked. Set `MINI_AGENT_ALLOW_PRIVATE_URLS=true` to read a
  local dev server. DNS rebinding (the name resolving differently at connect
  time) is not fully prevented. The hosted fetch runs on Ollama's side.
- Shell commands are not sandboxed. The `.env` block is a tripwire, not a
  boundary.
- One process = one session. Do not run two copies against the same folder.
- The Linux code path is written but was not executed on the development
  machine (Windows).

## Settings

Every positive integer setting on `Config` can be overridden with
`MINI_AGENT_<NAME>` in the environment (or `.env`); the value is validated at
startup. The most useful ones:

| Variable | Default | Meaning |
|---|---|---|
| `MINI_AGENT_MAX_ROUNDS` | 40 | Tool rounds per user message |
| `MINI_AGENT_BASH_TIMEOUT` / `_MAX_TIMEOUT` | 120 / 600 | Default and maximum shell timeout, seconds |
| `MINI_AGENT_COMPACT_AT_TOKENS` | 150,000 | Prompt budget before summarising and trimming |
| `MINI_AGENT_COMPACT_KEEP_TURNS` | 8 | Recent user turns kept verbatim |
| `MINI_AGENT_TOOL_OUTPUT_LIMIT` | 30,000 | Characters kept per tool result |
| `MINI_AGENT_READ_LIMIT` / `_READ_MAX_BYTES` | 60,000 / 2,000,000 | Read file output and size caps |
| `MINI_AGENT_GREP_MAX_HITS` | 200 | Match cap for `grep` |
| `MINI_AGENT_WEB_SEARCH_RESULTS` | 5 | Default result count (max 10) |
| `MINI_AGENT_READ_URL_LIMIT` | 50,000 | Characters returned by `read_url` |
| `MINI_AGENT_IMAGE_MAX_SIDE` / `_MAX_COUNT` / `_CONTEXT_COUNT` / `_MAX_BYTES` | 2048 / 4 / 8 / 20 MB | Image limits |
| `MINI_AGENT_ALLOW_PRIVATE_URLS` | false | Allow `read_url` to fetch private addresses |
| `MINI_AGENT_RESTRICT_PROJECT_WRITES` | true | Refuse `write_file` / `edit_file` inside the project folder outside `workspace/` |
| `MINI_AGENT_THINK` | model default | `true`, `false`, or `low` / `high` / `max` |
| `MINI_AGENT_HOME` | package folder | Project folder to use |
