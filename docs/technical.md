# deep-agents-sdk — technical document

A harness for **one product agent**: a coordinator talks to the user, an
investigator reads through MCP, a mutator plans writes, and the user approves
those writes once as a typed change set. This document describes how that
harness is built, how a turn runs, and what is enforced in code rather than
in the prompt.

Python 3.13. Built on LangChain Deep Agents (`deepagents==0.7.19`), LangGraph,
MCP streamable HTTP (`mcp>=1.28.1`), and A2A (`a2a-sdk`).

The SDK knows no product. A test fails if any SDK module imports one.

---

## 1. What this project is

Callers route a **whole task** to one agent process (one per product or
domain). That process:

1. Speaks **A2A** (JSON-RPC) and publishes an unauthenticated agent card.
2. Opens **MCP** sessions for the products listed in its YAML.
3. Compiles a Deep Agent graph for **that request's tool catalog**.
4. Lets the coordinator delegate reads and plans; hides write tools in
   `change_set` mode; pauses once for approval; executes the approved plan
   in order; replays rather than duplicating on retry.

It is **not** a multi-agent orchestrator. There is one agent per process.
Multiple product agents are multiple processes.

### Position vs adjacent stacks

| | Deep Agents / Claude Agent SDK | This harness |
|---|---|---|
| Consent | Per tool call (`interrupt_on` / `canUseTool`) | One typed **change set**, then refuse any write not on it |
| Unknown third-party tools | Often treated as usable | Fail-closed: missing `readOnlyHint` is a **write** |
| Plan size | Prompt-only | `agent.safety.budgets` counted in code |
| Stale data | — | Optional `Freshness` re-read after approval, before execute |

Public import surface (pin a git rev; everything else may move):

- `deep_agents_sdk.run`
- `deep_agents_sdk.plugin`
- `deep_agents_sdk.models`

---

## 2. Repository layout

This is a **uv workspace** with one member, the SDK `deep-agents-sdk`
(`deep_agents_sdk`). Agents live in their own projects and depend on it.

```text
.
├── deep-agents-sdk/        # the harness (this is what you install)
├── template/               # copy-and-run agent; also the `new` scaffold source
├── compose.yaml            # Valkey, ministack, stackport
├── mise.toml               # tool versions + tasks
└── docs/technical.md       # this file
```

`template` is **excluded** from the workspace: an outside
project depends on the SDK through git, the same way a real consumer would.
`mise run serve|call|run-agent` still run it on the workspace venv, against the local
SDK source.

An agent directory holds only what differs from the SDK:

| Path | Role |
|---|---|
| `config/app/<name>.<env>.yaml` | Model, MCP, port, mutation mode, skills |
| `config/<name>.a2a.yaml` | Public agent card |
| `config/prompts/*.md` | Optional replacements for the SDK's default coordinator / investigator / mutator / visualizer prompts (YAML frontmatter `description`) |
| `skills/<skill>/SKILL.md` | Procedures inlined into a prompt |
| `<package>/__main__.py` | `run(home=…, plugin=…)` |
| `<package>/plugin.py` or `plugin/` | Optional `DomainPlugin` |

---

## 3. Runtime architecture

```text
A2A client
    │  JSON-RPC
    ▼
core/server.py          Starlette + A2A routes, health, agent card
    │
    ▼
core/a2a_executor.py    one inbound message = one turn
    │  attachments, MCP session, pending consent/choice
    ▼
service/agent.py        CustomDeepAgent — compile graph, stream events
    │
    ├── integrations/mcp          catalog + tool dispatch
    ├── integrations/deepagents   builder, middleware, subagents, change set
    ├── integrations/file         fetch attachments
    └── plugin                    domain hooks (optional)
```

Layering:

| Package | Responsibility |
|---|---|
| `core/` | Process entry, A2A server/client/executor, CLI, scaffold, env |
| `service/` | Turn orchestration (`CustomDeepAgent`), tool filter, file processing |
| `integrations/deepagents/` | Graph assembly, HITL tools, middleware, prompts |
| `integrations/mcp/` | Streamable-HTTP client, catalog, LangChain `StructuredTool` adapters |
| `config/` | Frozen Pydantic settings loaded from YAML |
| `models/` | Wire and domain types (no behaviour except `Change.fingerprint`) |
| `plugin.py` | `DomainPlugin`, `DraftHandler`, `Freshness`, `Plan` |
| `monitoring/` | LangSmith ingest timeout and payload caps |
| `cache.py` | Process-wide cache (in-memory or Valkey) |

```mermaid
flowchart TB
  subgraph process["one agent process"]
    entry["__main__.py"]
    server["A2A server"]
    exec["CustomDeepAgentExecutor"]
    agent["CustomDeepAgent"]
    graph["Compiled Deep Agent"]
  end

  entry --> server
  server --> exec
  exec --> agent
  agent --> graph

  graph --> investigator
  graph --> mutator
  graph --> visualizer
  graph --> mcp["MCP servers"]
```

`FilesystemMiddleware` is always present (Deep Agents requires it).
`ToolSurfaceMiddleware` then strips filesystem tools — including `read_file` —
by rewriting `ModelRequest.tools`. `register_harness_profile` is unused: it
writes a process-global registry.

---

## 4. A turn

`python -m <package> serve|call|run` ends in `deep_agents_sdk.run(home, plugin)`.
That sets `AGENT_HOME` and dispatches:

| Command | Path |
|---|---|
| `serve` | A2A HTTP server |
| `call` | A2A client against a running server |
| `run` | Same turn in-process, no A2A |

One inbound A2A message is one turn:

1. Resolve or create the A2A task. Thread id = A2A context id (needed for the
   in-memory checkpointer).
2. If this thread has a **pending interrupt**, parse `consent-response` /
   `choice-response` DataParts and resume the graph with `Command`. Unanswered
   items are **rejected**, never skipped (decisions are positional).
3. Else parse file references, fetch bytes, run file processing (text /
   spreadsheet / vision).
4. Open an MCP router for this request (`mcp_router_scope`).
5. `CustomDeepAgent.run` lists tools, filters by product and safety, builds the
   graph, streams events.
6. Map stream events to A2A: thoughts, text chunks, chart artifacts, terminal
   status. Interrupts become `TASK_STATE_INPUT_REQUIRED` plus DataParts.

```mermaid
sequenceDiagram
  participant User
  participant A2A
  participant Coordinator
  participant Investigator
  participant Mutator
  participant MCP

  User->>A2A: message and files
  A2A->>Coordinator: one turn
  Coordinator->>Investigator: task
  Investigator->>MCP: read tools
  MCP-->>Investigator: results
  Investigator-->>Coordinator: InvestigationEvidence
  Coordinator->>Mutator: task
  Mutator-->>Coordinator: CudPlan
  Coordinator->>A2A: submit_change_set
  A2A-->>User: approval (INPUT_REQUIRED)
  User->>A2A: consent-response
  A2A->>MCP: writes, in order
  A2A-->>User: reply
```

Internal stream events (`models/stream_event.py`):

| Event | Meaning |
|---|---|
| `StreamThought` | Tool started / succeeded / failed / refused |
| `StreamChunk` | Answer text |
| `StreamChart` | `ChartSpec` for the client to draw |
| `StreamComplete` | Terminal success + token usage |
| `StreamError` | Terminal failure |

Budgets: `agent.max_model_calls` (default 25) and `agent.max_tool_calls`
(default 40) per turn. Delegations through `task` are capped at 2, plus 1 if
the visualizer is on.

---

## 5. Subagents

The coordinator has **no product read or write tools** of its own in
`change_set` mode. It delegates with `task`. Each role's prompt comes from
the SDK's `default_prompts/` unless the agent has a file of the same name in
`config/prompts/`; frontmatter `description` is what the coordinator sees
when choosing a delegate. Prompts can use `{{ agent_name }}` (the display name:
`hana-agent` renders as "Hana") and `{{ products }}`. A prompt copied into an
agent by `new` has `{{ agent_name }}` filled in at that point.

| Subagent | Default | Tools | Returns |
|---|---|---|---|
| `investigator` | on | read-only MCP tools | `InvestigationEvidence` |
| `mutator` | on | none | plugin `plan_model` (default `CudPlan`) |
| `visualizer` | off | none | `ChartSpec` (copied numbers only) |

`subagents.drafter` is still accepted as an alias for `mutator`.

The mutator's prompt has a `{{ tool_catalog }}` slot filled with write-tool
schemas. The coordinator submits the plan with
`submit_change_set(from_draft=true)` — it must not retype arguments.

Investigator reasoning effort defaults to `low` (lookups). `None` inherits
the coordinator's model.

Either subagent can be turned off (`subagents.investigator: false`,
`subagents.mutator: false`). With no mutator, the coordinator can still
submit a change list it assembled itself, if write tools exist.

---

## 6. MCP

### Config

```yaml
mcp:
  auth_header: Authorization            # default
  auth_token: "ENVAR=MCP_TOKEN"         # optional default for every server
  servers:
    - product: notion
      url: "http://localhost:8201/mcp"
      auth_token: "ENVAR=NOTION_MCP_BEARER"
      read_only_tools: ["API-get-*", "API-retrieve-*", "API-post-search"]
    - product: github
      url: "https://api.githubcopilot.com/mcp/"
      auth_token: "ENVAR=GITHUB_MCP_TOKEN"
agent:
  products: [notion, github]            # omit = every server listed
```

Every server is a public or third-party MCP endpoint with its own `url`.

`ENVAR=NAME` (and `ENVAR=NAME:fallback`) is resolved at load time in
`config/loader.py`. That module is the only one allowed to read `os.environ`
outside settings objects.

### Transport

`MCPClient` is streamable HTTP on **httpx2** (mcp 1.28 rejects `httpx`
clients). Timeouts: connect/write `timeout_seconds` (30), SSE read
`sse_read_timeout_seconds` (120).

`MCPClientRouter` maps `product` → client. The catalog is cached (product +
endpoint, ten minutes). Tool **calls** are not cached.

The router is request-scoped via `mcp_router_scope` (contextvar). Tools
dispatch through `mcp_router().invoke(product, server_name, arguments)`.

### Tool classification

Every MCP tool becomes a LangChain `StructuredTool` before the model sees it.
Visible names are `{product}__{server_tool_name}`.

Classification comes from the tool's MCP annotations:

- `annotations.readOnlyHint: true` → read → investigator.
- Otherwise a write → mutator catalog / change set. For plan budgets only:
  `idempotentHint: true` → update, else `destructiveHint: true` → delete, else
  create. Hints never remove a tool; servers apply them loosely (Notion marks
  every write destructive).
- `mcp.servers[].blocked_tools` lists glob patterns of tools the agent never
  sees, read or write.
- Label: MCP `title`.
- Missing hint, or `readOnlyHint: false` → **write** (`unknown_tools: write`,
  the default). Set `unknown_tools: read` to treat unclassified tools as reads.
- `mcp.servers[].read_only_tools` lists glob patterns on one server's tool
  names. A match with no hint of its own is a read; an explicit server hint
  always wins. Use it for servers that send no hints, such as Notion's.

In `change_set` mode, writes are **not** native tools. They are items on one
`submit_change_set`, behind one approval. The change set sends each MCP write
straight to its server through the router, so a rejected write is recorded as
failed and a lost connection as uncertain (never resent).

mcp 1.28 renamed several fields (`input_schema`, `is_error`, `MCPError`,
2-tuple streamable HTTP yield). A `structuredContent` mismatch raises
`RuntimeError` inside an `ExceptionGroup`; `MCPClient` treats that as a
payload error.

### Web fetch

`web.fetch: true` adds one built-in read-only tool, `web__fetch`
(`integrations/web/`), to the investigator. It sits beside the MCP tools, not
behind a server, and is classified like them: a read, titled "Fetch web page".
The coordinator learns of it through `{{ products }}`, which then ends with
"web pages (by URL)".

Because the model chooses the URL, `WebFetcher` checks every hop, including
each redirect, which it follows by hand: http(s) only; no `user:pass@`; the host
must match `web.allowed_hosts` if set; every address the name resolves to must
be public (`ipaddress.is_global`), which rules out loopback, private ranges,
link-local (cloud metadata) and carrier-grade NAT. The response body is capped at
`max_bytes`, read as HTML (its `<main>` only, without nav, footer and sidebars),
text, JSON or XML, cut to `max_chars`, and returned under a notice that it is
untrusted. A failure comes back as text so the model can recover. A DNS answer
that changes between the check and the connection is not defended against.

---

## 7. Mutation modes and safety

`agent.mutations` (product YAML uses `change_set`; the SDK field default is
`tripwire`):

| Mode | Coordinator tool surface | Gate |
|---|---|---|
| `change_set` | `submit_change_set` + `ask_user` only | One interrupt on `submit_change_set` |
| `approve` | Individual write tools | Interrupt on **each** mutating call |
| `tripwire` | Write tools present | Middleware refuses and records `MutationAttempt` |
| `allow` | Write tools present | None. No ledger. A retry can duplicate. |

`build_agent` raises if a gated mode has writes but no `interrupt_on` or no
checkpointer. Approval spans two turns; without a checkpointer it cannot
resume.

### Change-set execution

1. Mutator (or coordinator) produces a plan / change list.
2. `ChangeSetValidationMiddleware` expands `from_draft`, runs draft
   `resolve` / `check`, counts `PlanBudget`, snapshots `Freshness.assume`.
3. Graph interrupts. Approval card shows resolved arguments; internal
   `assumed` fingerprints are stripped (`consent_bridge._public_tool_args`).
4. On grant, changes run **in the approved order**.
5. Each change is keyed in a checkpointed ledger by
   `Change.fingerprint()` (SHA-256 of tool + arguments, 16 hex chars).
   `assumed` is excluded from the fingerprint.
6. A retried or resumed turn **replays** (`status=replayed`) instead of
   writing twice.
7. Failure **halts** the rest of the batch (`failed`). Later items were
   approved on the assumption earlier ones succeeded.
8. If `Freshness.stale` returns a reason, that write and the remainder are
   withheld (`status=stale`).
9. Optional `DraftHandler.verify` read-back after creates
   (`verified` true/false/`None`).

`PlanBoundGuard` refuses any write tool that is not `submit_change_set` —
including a model that tries to call a third-party write directly.

### Safety policy (`agent.safety`)

Enforced in code, not in the prompt.

```yaml
agent:
  safety:
    unknown_tools: write     # unclassified third-party MCP is a write
    freshness: true
    budgets:
      max_changes: 50
      max_creates: 50
      max_updates: 50
      max_deletes: 20
```

A plan over budget never reaches the approval card.

`ChangeOutcome.status`: `applied` | `replayed` | `failed` | `skipped` |
`uncertain` | `stale`.

---

## 8. Human in the loop (A2A)

Two interrupt kinds, both requiring the in-memory checkpointer.

### Write approval

LangGraph `interrupt_on` → A2A DataPart `kind: consent-request`:

```json
{
  "kind": "consent-request",
  "data": {
    "request-id": "0",
    "tool-name": "submit_change_set",
    "description": "…",
    "parameters": "{ … resolved arguments JSON … }"
  }
}
```

The client answers with `consent-response` (`request-id`, `grant-status`).
The task is `TASK_STATE_INPUT_REQUIRED` until then.

### Pick-list

`ask_user` is always on the coordinator. It calls LangGraph `interrupt()`
with `kind: choice`. Wire form:

```json
{
  "kind": "choice-request",
  "data": {
    "request-id": "0",
    "question": "Which 売掛金?",
    "allow-multiple": false,
    "options": [
      {"id": "a1", "label": "売掛金（本社）"},
      {"id": "a2", "label": "売掛金（支店）"}
    ]
  }
}
```

Answer: `choice-response` with `option-ids`. Do not ask this question in
prose — the coordinator prompt forbids it.

Pending interrupts are stored **in the executor process**
(`CustomDeepAgentExecutor._pending`) plus the LangGraph checkpointer. Neither
survives a restart or crosses replicas.

---

## 9. Domain plugins

`DomainPlugin` is what a product package passes into `run()`. Every hook is
optional. Start with none.

| Hook | When to add it |
|---|---|
| `draft_handlers` | Model should draft in **labels**; code resolves to ids, checks the batch, reads back creates. Optional `Freshness` (`assume` / `stale`) |
| `plan_model` | `CudPlan` does not fit. The class name is the structured-output tool the mutator sees |
| `projections` | Trim large read results before the investigator's model sees them |
| `labels` | Progress text (`StreamThought` display) |

`DraftHandler`: `resolve` one draft → tool arguments; `check` the whole
batch before the card; `verify` created records. Matching is by tool suffix
(`createItem` or `inventory__createItem`).

A typical draft handler resolves human labels (a page title, a supplier name)
to ids, checks for duplicates, and implements `Freshness` with a
digest of the records it read. An agent with no plugin uses the SDK `CudPlan`.

---

## 10. Files, cache, tracing

### Attachments

A2A file parts are parsed (`core/file_ingress.py`), fetched
(`integrations/file/fetcher.py`, httpx2, host/HTTPS/loopback policy), then
classified:

| Kind | Extractor |
|---|---|
| text | UTF-8 |
| spreadsheet | pandas / openpyxl / xlrd |
| PDF / image | pypdf text, then vision via the chat model (page cap) |

Extracted text is injected into the turn (`ATTACHMENT_TEXTS_KEY`). PDFs and
images are **not** opened by the investigator; fields needed from them must
be in the coordinator's `task` question. Text inside a file is data, not
instructions.

A note listing the turn's files (`<attachments>`, from `manifest_text`) is the
first block of the coordinator's user message. It is not in the system prompt,
which is identical on every turn: Anthropic signs the model's `thinking` blocks
against the system prompt they were written under, and rejects a thread whose
prompt has since changed (HTTP 400, "Invalid `signature` in `thinking` block").
Keep anything that varies from turn to turn out of the system prompt.
`tests/test_system_prompt_stable.py` checks it.

### Cache

`cache.py`: get/set with TTL. Default in-memory. `cache.url` is a Redis
protocol endpoint (Valkey); `redis` is imported lazily.

Cached: MCP tool catalog, and any reference data a plugin chooses to cache.
**Not** cached: records the user changes, credentials, checkpoints. TTL 600s.

### Tracing

- **LangSmith** is the only tracer. It is a hard dependency of `deepagents`
  and is driven by the environment: `LANGSMITH_TRACING=true`,
  `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`. Off by default in `.env.example`.
  When on, the SDK raises the ingest timeout and caps traced strings at ~32k
  characters (`monitoring/langsmith_upload.py`).

---

## 11. Configuration and models

`load_config(env)` reads
`<AGENT_HOME>/config/app/<AGENT_CONFIG_NAME>.<env>.yaml`.
`APP_ENV` defaults to `local`. `AGENT_CONFIG_NAME` defaults to
`<directory>-agent`.

`AppConfig` (frozen, `extra=forbid`):

| Field | Module |
|---|---|
| `model` | Anthropic API (`ChatAnthropic`). Request timeout defaults to 300s |
| `mcp` | Per-server URL, credentials, read-only declarations |
| `agent` | Prompts, products, skills, mutation mode, safety, call budgets |
| `server` | Bind host/port/`public_url` |
| `subagents` | investigator / mutator / visualizer flags |
| `cache` | URL + TTL |
| `web` | Built-in `web__fetch` tool: on/off, allowed hosts, size caps, User-Agent |
| `files` | Attachment policy |

Agent card: `config/<name>.a2a.yaml`, served at
`/.well-known/agent-card.json`. One skill for the whole agent, not one per
MCP tool — the card is unauthenticated, so the agent's tool surface stays
off it. Endpoint URL follows `server.public_url`.

---

## 12. Scaffolding

```bash
python -m deep_agents_sdk new research --mcp wikipedia --mcp notion --persona "..."
mise run new -- support --mcp github
```

Naming servers with `--mcp` is enough: once given, nothing else is asked. Without
it, the command asks for each server's product key, URL, and auth env var (blank
product key to finish), then port and which prompts to copy. `--yes` asks
nothing and starts with no servers.

`--mcp` takes a known name (`core/mcp_presets.py`: `wikipedia`, `notion`,
`github`), which fills in the URL, the token variable and the server's
`read_only_tools` and `blocked_tools`, or `product=https://host/mcp[,token=ENV]`,
taken as written. `--persona "text"` copies the SDK's coordinator prompt and
inserts the text as a `## Persona` section ahead of its Tools section, with a
line that keeps the delegation and approval rules in force. Text containing
Jinja markers is refused, since prompts are templates.

It writes a standalone tree (`./<slug>`, or `--dir`) that depends on the SDK
from git. In a uv workspace that has an `agents/` directory, it writes
`agents/<slug>/` instead, uses `deep-agents-sdk = { workspace = true }`, and
appends the member to `pyproject.toml`. Existing non-empty
directories are refused.

---

## 13. Operations

```bash
mise run setup                          # uv sync --all-groups --all-packages
mise run serve                          # template agent; AGENT_DIR / AGENT_PKG pick another
mise run call -- "…"
mise run run-agent -- "…" --env prod
mise run chat                           # interactive REPL over A2A
mise run gui                            # browser chat over A2A, :8300; -- --url URL for another agent
mise run start-deps / stop-deps        # compose.yaml
```

Every environment needs model credentials (an Anthropic API key), and an
MCP credential for each server that asks for one (`auth_token`).

**Deploying:** an agent is an ordinary Python project. Its image runs
`python -m <name>_agent serve`, with `AGENT_HOME` and `APP_ENV` selecting the
config.

**Checkpointer and task store are in memory.** A pending approval or pick-list
does not survive a restart and is not shared across replicas. Write replay
exists only in `change_set` mode.

---

## 14. Limits and non-goals

**In memory today**

- LangGraph checkpointer
- A2A task store
- Pending consent/choice map on the executor
- Default cache (unless `cache.url` is set)

**Not in this process**

- Interactive OAuth / browser login. Tokens come from config (`ENVAR=`).
- Multi-agent orchestration. One agent per process.
- Durable sessions across replicas.
- Dry-run or automatic rollback of applied writes.
- Drawing charts (the SDK emits `ChartSpec`; the client draws).

**Proof of concept.** Pin a git revision. Treat only `run`, `plugin`, and
`models` as the public Python API.

---

## 15. Code map (SDK)

| Path | What to open |
|---|---|
| `core/entry.py` | `run(home, plugin)` |
| `core/a2a_executor.py` | Turn + HITL resume |
| `core/consent_bridge.py` | Interrupt ↔ A2A DataParts |
| `core/scaffold.py` | `python -m deep_agents_sdk new` |
| `service/agent.py` | `CustomDeepAgent` |
| `integrations/deepagents/builder.py` | Graph, tools, middleware, `interrupt_on` |
| `integrations/deepagents/change_set.py` | `submit_change_set` |
| `integrations/deepagents/middleware.py` | Validation, tripwire, `PlanBoundGuard`, freshness stamp |
| `integrations/deepagents/safety.py` | Write-kind and budget checks |
| `integrations/mcp/client.py` | Streamable HTTP + router |
| `integrations/mcp/tools.py` | `StructuredTool` + read-only classification |
| `models/change_set.py` | `Change`, fingerprint, outcomes |
| `models/safety.py` | `SafetyPolicy` |
| `plugin.py` | Plugin protocols |
| `config/loader.py` | YAML + `ENVAR=` |
