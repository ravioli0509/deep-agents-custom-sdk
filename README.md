# deep-agents-sdk

`deep-agents-sdk`: a harness for building **one agent**. A **coordinator**
talks to the user. An **investigator** reads your product through MCP and
returns evidence. A **mutator** plans the writes. The user approves them once,
as a single change set. Point the agent at your MCP server URL. It is built on the
[LangChain Deep Agents](https://docs.langchain.com/oss/python/deepagents/overview)
harness (`deepagents==0.7.19`).

| Path | What |
|---|---|
| [`deep-agents-sdk`](deep-agents-sdk/README.md) | The SDK. Start with its README. |
| [`docs/technical.md`](docs/technical.md) | Architecture, turn lifecycle, MCP, safety, A2A, plugins |
| [`template`](template) | A complete agent to copy, rename, and point at your MCP server |

To build your own, scaffold one with `mise run new -- <name>` (or copy the
template) and follow the [SDK README](deep-agents-sdk/README.md). The rest of
this file describes how the harness behaves.

```bash
mise run setup                              # venv with the SDK and dev tools
mise run test
mise run lint
mise run serve                                   # the template agent on :8110
mise run chat                                    # interactive REPL over A2A
```

## Subagents

The coordinator reaches these through `task`. The SDK ships a default
markdown prompt for each role. An agent replaces one by adding a file of the
same name to its `config/prompts/`; the template uses the defaults as they
are. YAML frontmatter holds the `description` the coordinator sees
when it decides whether to delegate.

| Subagent | Tools | Returns |
|---|---|---|
| `investigator` | read-only MCP tools | `InvestigationEvidence` |
| `mutator` | none | `CudPlan` |

The mutator writes the plan from the user's message and files. The coordinator
submits it with `submit_change_set(from_draft=true)`. Validation expands that
into the change list, and a plugin's draft handlers resolve labels to ids and
check the batch before the approval card. `subagents.investigator` and
`subagents.mutator` turn each one on; both flags can be off. `subagents.drafter`
is still read as an alias for `mutator`.

## Mutations

`agent.mutations` selects the gate:

| Mode | Behaviour |
|---|---|
| `tripwire` | Refuse and record the attempt. Keeps a milestone read-only while making a premature write a measurable event. |
| `approve` | Pause before *each* mutating call. Per call, so on a multi-write turn the user sees change 2 only after change 1 committed. |
| `change_set` | Hide the write tools; expose one `submit_change_set` gated by a single pause. The user sees **every** intended change before any runs. **Default.** |
| `allow` | Dispatch with no gate. No approval record, no write ledger — a retry can duplicate a write. |

Approval spans two A2A turns: the graph interrupts mid-tool, the task goes
`TASK_STATE_INPUT_REQUIRED`, and the next turn resumes it with the decisions.
That needs a checkpointer, which is in-memory today — a pending approval does
not survive a restart and is not shared across replicas.

Decisions are consumed positionally by the graph, so a request the user did
not answer is **rejected**, never skipped: dropping one would shift every
later decision onto the wrong tool call.

In `change_set` mode an approved batch executes deterministically in the order
proposed, and each change is recorded in a checkpointed ledger keyed by a
fingerprint of its resolved arguments — a retried or resumed turn replays
instead of writing twice. A failure halts the batch rather than pressing on,
because later changes were approved on the assumption the earlier ones
succeeded. Third-party writes are items on that same plan, not side-channel
tools. `agent.safety.budgets` caps how many creates, updates, or deletes a
plan may contain; the cap is checked in code before the approval card. After
approval, a `Freshness` handler re-reads the records the plan assumed; if they
changed, the write is withheld and the rest of the batch does not run.

`build_agent` raises if a gated mode has no interrupt config or no checkpointer.

The checkpointer and the task store are in memory. A pending approval does not
survive a restart and is not shared across replicas. Write replay exists only
in `change_set` mode.

## A2A

The agent speaks A2A over JSON-RPC and publishes an agent card at
`/.well-known/agent-card.json`. Declare one skill per kind of task the agent
takes, not one per MCP tool — callers route a whole task to it, and the card is
served unauthenticated, so the agent's tool surface stays off it.

```bash
mise run serve                                   # template agent, :8110
mise run call -- "what can you see?"         # A2A client, resolves the card first
mise run run-agent -- "what can you see?"         # same turn, in-process, no A2A
mise run chat                                    # interactive REPL; /agents lists every running agent
mise run gui                                     # the same chat in a browser, http://localhost:8300
AGENT_DIR=../support AGENT_PKG=support_agent mise run serve   # any other agent
```

`call` goes over A2A. `run` does the same turn in-process. `chat` keeps a
conversation open and can switch agents (see the
[SDK README](deep-agents-sdk/README.md#chat-with-an-agent)).

The model needs credentials (`ANTHROPIC_API_KEY`). Set
`mcp.auth_token` (and `mcp.auth_header` if it is not `Authorization`) when
the MCP server needs a credential.

## Agent SDK and agents

Every agent runs on one harness, `deep-agents-sdk` (`deep_agents_sdk`):
the A2A server, the MCP client, the coordinator with its investigator and
mutator, the change set behind one approval, file processing, and progress
streaming. It knows no product. An agent is a directory holding only what
differs (the shape of [`template`](template)):

- `config/app/<name>.<env>.yaml` — MCP product and version, port, skills.
- `config/<name>.a2a.yaml` — the agent card.
- `config/prompts/` — optional replacements for the SDK's default prompts.
- `skills/` — skill procedures inlined into the prompts, when it has any.
- `<name>_agent/` — its package: `__main__.py` (the entry point) and,
  optionally, `plugin.py` with its code for each harness hook.

To start a new agent:

```bash
mise run new -- support --dir ../support
# or
uv run python -m deep_agents_sdk new support --dir ../support
```

It copies the template, asks for each MCP server to connect (product key,
URL, token env var), and writes a standalone project that depends
on the SDK from git. Non-interactive:

```bash
uv run python -m deep_agents_sdk new support --dir ../support \
  --yes \
  --mcp notion=http://localhost:8201/mcp,token=NOTION_MCP_BEARER \
  --mcp github=https://api.githubcopilot.com/mcp/,token=GITHUB_MCP_TOKEN
```

Each agent is its own package and process. Its `__main__.py` declares where
it lives and what it adds, and hands both to the SDK:

```python
HOME = Path(__file__).resolve().parents[1]  # the agent directory
PLUGIN = None                               # or its DomainPlugin

if __name__ == "__main__":
    raise SystemExit(run(home=HOME, plugin=PLUGIN))
```

`python -m support_agent serve|call|chat|run` runs that agent;
`AGENT_HOME` in the environment overrides `HOME` (a deployed image). The
config name defaults to `<directory>-agent`.

### Plugins

Domain code plugs in through a `DomainPlugin` (`deep_agents_sdk/plugin.py`),
passed by the agent's entry module:

- **Draft handlers** — a write the model drafts in labels rather than ids. The
  handler owns the draft schema, resolves a draft to the tool's arguments,
  checks the batch before approval (duplicates), and reads created records
  back afterwards.
- **Plan model** — the mutator's structured reply. The SDK's `CudPlan` carries
  tool-argument changes; a plugin can return its own. Its class name is the
  structured-output tool the model sees.
- **Projections** — middleware that trims large read results.
- **Progress labels** — what the user sees while the agent works.

An agent with no plugin uses the SDK plan and plain tool arguments.

## How a turn runs

`__main__` calls `run(home, plugin)`. `serve` loads that agent's config and
builds the A2A app. One message is one turn: the executor fetches attachments,
opens the MCP session on that request, and `CustomDeepAgent` compiles the graph
from the catalog it returns.

The coordinator delegates reads to the investigator and the plan to the
mutator. `submit_change_set` pauses for approval. The next message on the same
thread resumes it, and the writes run in the order that was approved.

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
  A2A-->>User: approval
  User->>A2A: decision
  A2A->>MCP: writes, in order
  A2A-->>User: reply
```

```mermaid
flowchart TB
  subgraph product["your agent"]
    main["__main__.py"]
    plugin["plugin/"]
    prompts["config/ · prompts/ · skills/"]
  end

  subgraph sdk["deep-agents-sdk"]
    core["core/ — server, executor"]
    service["service/ — CustomDeepAgent"]
    deep["integrations/deepagents"]
    mcp["integrations/mcp"]
    base["config/ · models/"]
  end

  main --> core
  plugin --> deep
  prompts --> service
  core --> service
  service --> deep
  service --> mcp
  deep --> base
  mcp --> base
```

`core` wires the app, `service` runs the turn, and `integrations` talks to MCP
and Deep Agents. Agents depend on the SDK; the SDK never imports an agent.

## MCP SDK

This repo uses `mcp>=1.28.1`. It differs from older releases, and the mismatch
is silent at import time:

| Old | New |
|---|---|
| `Tool.inputSchema` | `Tool.input_schema` (wire alias unchanged) |
| `CallToolResult.isError` | `CallToolResult.is_error` |
| `mcp.shared.exceptions.McpError` | `MCPError` |
| `streamable_http_client` yields `(read, write, get_session_id)` | yields `(read, write)`; the transport owns `mcp-session-id` |
| built on `httpx` | built on **`httpx2`** — it rejects `httpx.AsyncClient` |

A `structuredContent` mismatch raises `RuntimeError`, wrapped in `ExceptionGroup`.
`MCPClient` treats that as a payload error.

`FilesystemMiddleware` cannot be removed. `ToolSurfaceMiddleware` strips its
tools, including `read_file`, by rewriting `ModelRequest.tools`.
`register_harness_profile` is not used: it writes a process-global registry.

## Cache

`deep_agents_sdk/cache.py` caches data that's safe to re-fetch: the MCP
tool catalog (keyed by product and version), and whatever reference data a
plugin chooses to cache (keyed by the MCP endpoint the agent talks to). Ten
minutes by default. Never records the user changes, credentials, or
checkpoints — those still hit the product's own data or need to survive a
restart, which this doesn't.

No `cache.url` runs in-memory, which is what tests, `mise run run-agent`, and the demo
get without any extra service. A `cache.url` pointing at Valkey shares the
cache across replicas; `redis-py` speaks its protocol and isn't a dependency
yet, added only once something actually points `cache.url` somewhere.

## Local dependency services

`compose.yaml` defines the shared local infra. `mise run start-deps` starts every
service in that file; `mise run stop-deps` stops them.

| Service | What |
|---|---|
| `valkey` | Cache backend (`cache.url`) |
| `ministack` | S3-compatible storage. There's no literal "minio" upstream; this is the closest thing |
| `stackport` | Browser UI for ministack's buckets, at `:8080` |

Traces go to LangSmith (https://smith.langchain.com), not to a local service.
Set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, and `LANGSMITH_PROJECT` in
`.env`, then restart the agent: it reads them only at start.

