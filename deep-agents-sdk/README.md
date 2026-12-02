# deep-agents-sdk

A harness for building **one agent** on your own product. You bring an
MCP server URL, prompts, and config. The SDK brings the rest: the
coordinator, investigator, and mutator are on by default.

- an **A2A server** and client, with a public agent card;
- an **MCP client** that turns your server's tools into the agent's tools;
- a **coordinator** that talks to the user and never touches data itself;
- an **investigator** that reads (read-only tools) and returns structured
  evidence;
- a **mutator** that plans the writes (no tools) and returns a change set;
- **`submit_change_set`**: the whole batch behind one approval, executed in
  order, and replayed rather than repeated if a turn is retried. Writes that
  are not on that plan do not run — including third-party MCP tools.
- **`ask_user`**: a pick-list when a label matches more than one record;
- **`agent.safety`**: fail-closed unknown third-party tools, optional delete
  tools, and plan budgets enforced in code;
- file attachments, progress streaming, LangSmith tracing, and a cache.

Claude Agent SDK (`canUseTool`) and Deep Agents (`interrupt_on`) consent per
call. This harness consents to a typed change set, then refuses any write
that is not on it.

The SDK knows no product. A test fails if any SDK module imports one.

```text
user ──► coordinator ──task──► investigator ──► MCP read tools
                │                   └─ InvestigationEvidence
                ├────task──► mutator ──► CudPlan (creates, updates, deletes)
                ├─ ask_user ──► pick-list ──► resume with the chosen label(s)
                └─ submit_change_set ──► one approval ──► MCP write tools, in order
```

## Install

From git. Pin a tag or commit.

```bash
uv add "deep-agents-sdk @ git+https://github.com/ravioli0509/deep-agents-custom-sdk@<rev>#subdirectory=deep-agents-sdk"
# or
pip install "deep-agents-sdk @ git+https://github.com/ravioli0509/deep-agents-custom-sdk@<rev>#subdirectory=deep-agents-sdk"
```

Python 3.13 or newer.

## Start from the template

Name the MCP servers the agent should call, and optionally who it is:

```bash
uv run python -m deep_agents_sdk new research --mcp wikipedia --mcp notion \
  --persona "A calm, precise research secretary. Speaks polite Japanese."
```

Once `--mcp` is given, nothing else is asked: the port, prompts and persona take
their defaults unless a flag sets them. Without `--mcp`, it asks for each
server (product key, URL, token variable) and then which SDK prompts to copy
for editing. `--yes` skips every question and starts with no servers.

`--mcp` takes a known name or an address:

| Form | Example |
|---|---|
| Known name | `--mcp notion` (also `wikipedia`, `github`) fills in the URL, the token variable and, for Notion, its read-only and blocked tool lists |
| Address | `--mcp name=https://host/mcp,token=ENV_VAR`, taken exactly as written |

Notion needs its list: its server sends no `readOnlyHint`, so without
`read_only_tools` every tool counts as a write and the investigator cannot
search. The known name carries it.

`--persona "..."` writes your text into the coordinator prompt as a `## Persona`
section, with a line saying the persona changes only how the agent speaks and
that every read and write is still delegated and approved. The text is a
prompt, so it cannot contain `{{`, `{%` or `{#`. `--prompts coordinator,mutator`
copies other defaults for editing.

That writes `./research` (or `--dir`) as a standalone project. In a uv
workspace with an `agents/` directory it writes `agents/research` instead. [`../template`](../template)
is the tree it copies; you can still copy that by hand:

```bash
cp -R template ~/my-agent && cd ~/my-agent
# rename my_agent/ and "my-agent" (config file names, plugin name) to yours
cp .env.example .env            # add ANTHROPIC_API_KEY
uv sync
uv run python -m my_agent serve # A2A on :8110, card at /.well-known/agent-card.json
uv run python -m my_agent call --url http://localhost:8110 "what can you see?"  # over A2A
uv run python -m my_agent run "what can you see?"   # same turn, in-process
uv run python -m my_agent chat  # interactive, over A2A
```

A copy of the template is a standalone project. Its `pyproject.toml` already
points `deep-agents-sdk` at git.

## Chat with an agent

`chat` opens an interactive session with any running A2A agent. You can switch
agents while it runs.

```bash
uv run python -m deep_agents_sdk chat                    # agents found in this workspace
uv run python -m deep_agents_sdk chat --url http://localhost:8110
uv run python -m my_agent chat                           # this agent first
DEEP_AGENTS_URLS="acc=http://localhost:8099,ap=http://localhost:8104" \
  uv run python -m deep_agents_sdk chat
```

The agent list comes from `--agent [name=]url` (repeatable), then
`$DEEP_AGENTS_URLS`, then the `server.public_url` in every
`config/app/*.local.yaml` in the workspace. The first agent connects at start.
`/agent <url>` reaches any other agent.

| Command | What |
|---|---|
| `/agents` | list known agents, with whether each is up |
| `/agent [n\|name\|url]` | show the active agent's card, or switch |
| `/new` | new conversation (a new A2A `context_id`) |
| `/sessions`, `/resume [id]` | saved sessions; no id resumes the latest |
| `/history`, `/export [path]` | replay or write the transcript as Markdown |
| `/decide` | answer an approval or question you put off |
| `/clear`, `/quit` | |

A reply streams into a panel. Esc or Ctrl-C stops waiting for it; the agent may
still finish the turn. When the agent pauses for approval, `y` or Enter approves
and `n` rejects. Esc puts the decision off until `/decide`. A pick-list takes
option numbers (`1` or `1,3`). Charts print as tables.

To attach a file, drag it onto the prompt (or type its path), add your
question, and press Enter. The terminal pastes the path quoted, escaped, as a
`file://` URI, or as a Windows path (mapped to `/mnt/<drive>/` under WSL); each
form works. The path is removed from the message and the file's bytes travel
inside it as an A2A raw part, so the agent needs no file host or allowlist.
Files over 32 MB are not sent. The agent reads PDFs and images with the vision
model and spreadsheets and text directly, as for any attachment.

Each session is one A2A `context_id`, saved under `.chat/sessions/`, or under
`$DEEP_AGENTS_CHAT_DIR` if set. Resuming a session restores the transcript and
keeps the same `context_id`. The agent keeps its own memory only while that
process is running.

## What an agent is

A directory with these files, and nothing else the SDK needs:

| File | What it holds |
|---|---|
| `config/app/<name>.<env>.yaml` | model, MCP server, port, mutation mode |
| `config/<name>.a2a.yaml` | the agent card, served unauthenticated |
| `config/prompts/<name>.md` | optional: replaces one of the SDK's default prompts (see below) |
| `skills/<skill>/SKILL.md` | optional procedures inlined into the coordinator or investigator |
| `<package>/__main__.py` | the entry point |
| `<package>/plugin.py` | optional domain code |

### Prompts

The SDK ships a default prompt for each role: `coordinator`, `investigator`,
`mutator`, and `visualizer`. An agent uses them as they are unless it adds a
file of the same name to `config/prompts/`, which replaces that one prompt
only. To start from a default, copy it in when you create the agent:

```bash
uv run python -m deep_agents_sdk new persona --prompts coordinator
uv run python -m deep_agents_sdk new persona --prompts all
```

| Prompt | Role |
|---|---|
| `coordinator` | talks to the user and delegates |
| `investigator` | reads. Frontmatter `description` is what the coordinator sees |
| `mutator` | plans writes. Its `{{ tool_catalog }}` slot is filled with your write tools |
| `visualizer` | turns gathered data into one chart |

Every prompt can use `{{ agent_name }}` (the agent's name as you would say it: `hana-agent` is "Hana") and `{{ products }}`
(the products this turn can reach, comma-separated). The defaults use them in
place of product names, so they fit any agent. When `new --prompts` or `--persona`
copies a default into the agent, `{{ agent_name }}` is filled in there: the copy
belongs to one agent and reads as a plain sentence. `{{ products }}` stays, since
it follows the config.

The entry point declares where the agent lives and what code it adds:

```python
HOME = Path(__file__).resolve().parents[1]  # holds config/ and skills/
PLUGIN = plugin  # or None for the defaults
os.environ.setdefault("AGENT_CONFIG_NAME", "my-agent")

if __name__ == "__main__":
    raise SystemExit(run(home=HOME, plugin=PLUGIN))
```

`python -m <package> serve | call | chat | run`. `AGENT_HOME`, `AGENT_CONFIG_NAME`,
and `APP_ENV` override the directory, the config file name, and the
environment.

## Point it at your product

Your tools come from public or third-party MCP servers, each at its own
streamable-HTTP URL. In the app config:

```yaml
mcp:
  # auth_header / auth_token apply to every server that does not override them.
  servers:
    - product: notion
      url: "http://localhost:8201/mcp"
      auth_token: "ENVAR=NOTION_MCP_BEARER"
    - product: github
      url: "https://api.githubcopilot.com/mcp/"
      auth_token: "ENVAR=GITHUB_MCP_TOKEN"
agent:
  products: [notion, github]   # omit to use every server listed above
  mutations: change_set
```

Every tool becomes a LangChain `StructuredTool` named `product__tool` (the
shape Deep Agents takes from `langchain.mcp`). Its MCP annotations decide what
it is:

| Annotations | Kind | Where it goes |
|---|---|---|
| `readOnlyHint: true` | read | the investigator |
| otherwise `idempotentHint: true` | update | the change set |
| otherwise `destructiveHint: true` | delete | the change set |
| any other write, or no hint | create | the change set |

A missing `readOnlyHint` is a **write** (`agent.safety.unknown_tools: write`,
the default). In `change_set` mode writes are not native tools: they are items
on `submit_change_set`, behind one approval. The kinds only feed the plan
budgets (`max_creates`, `max_updates`, `max_deletes`); servers apply the hints
loosely (Notion marks every write destructive), so they never remove a tool.
To keep a tool away from the agent entirely, list it in the server's
`blocked_tools`, for example `blocked_tools: ["API-delete-a-block"]`. The label
shown to the user is the tool's MCP `title`.

Some servers send no hints at all; Notion's official server is one. Then every
tool is a write, and the investigator cannot even search. List the tools that
only read on that server, as glob patterns on its own tool names:

```yaml
mcp:
  servers:
    - product: notion
      url: "http://localhost:8201/mcp"
      read_only_tools: ["API-get-*", "API-retrieve-*", "API-post-search"]
```

A listed tool counts as a read only when the server gave no hint itself, and
every unlisted tool stays a write. Prefer this to
`agent.safety.unknown_tools: read`, which turns every unclassified tool on every
server into a read, writes included.

## Optional: reading web pages

Turn on a built-in `web__fetch` tool and the investigator can read a URL, from
the user or from a search result:

```yaml
web:
  fetch: true
  allowed_hosts: ["*.wikipedia.org"]   # optional; empty allows any public host
  user_agent: "my-project/1.0 (+https://example.com/contact)"
```

It is a read, so it needs no approval, and it returns the page as text with
headings, lists and links kept, headed by a notice that the content is data
from a third party. The model picks the URL and a page can try to pick another,
so every hop is checked: http(s) only, no credentials in the URL, hosts must
match `allowed_hosts` when set, and every address a name resolves to must be
public. Private, loopback and link-local addresses are unreachable whatever
`allowed_hosts` says, including through a redirect or a name like `localtest.me`.
Responses are capped (`max_bytes`, `max_chars`) and only web pages, text, JSON
and XML are read. One gap: a name is resolved here and again when the connection
opens, so a hostile DNS server could answer differently the second time.

Name your project in `user_agent`. Sites throttle anonymous and shared agents;
Wikipedia answers them with HTTP 429 and a 30-second `Retry-After`.

## Optional: a chart subagent

Off by default. Turn it on in the agent's app config:

```yaml
subagents:
  visualizer: true
```

The coordinator can then delegate to a **visualizer** after the investigator.
It has no tools: it only reshapes evidence or attached spreadsheet data into a
`ChartSpec` (title, kind, series of points, caption), and every number is
copied, never estimated. The SDK does not draw anything. The client does.

A chart goes out as its own A2A artifact named `chart`, with one data part:
`{"kind": "chart", "chart": {"title", "kind", "x_label", "y_label", "series", "caption"}}`.
The SDK ships a default prompt. Add `config/prompts/visualizer.md` to your
agent to replace it.

## Mutation modes

`agent.mutations` sets the gate on writes.

| Mode | Behaviour |
|---|---|
| `change_set` | One `submit_change_set` behind one approval, executed in the order proposed. Individual write tools, including third-party ones, do not run. **Use this for real data.** |
| `approve` | Pause before each write call |
| `tripwire` | Refuse and record the attempt. A read-only milestone |
| `allow` | No gate. No approval record, and a retry can write twice |

`agent.safety` is enforced in code, not in the prompt:

```yaml
agent:
  mutations: change_set
  safety:
    unknown_tools: write   # default: unclassified third-party MCP is a write
    budgets:
      max_changes: 50
      max_creates: 50
      max_updates: 50
      max_deletes: 20
```

A plan that exceeds a budget never reaches the approval card. After approval,
only the change set runs; a write the model tries to call directly is refused.
When a `DraftHandler` implements `Freshness`, the harness snapshots the records
each write assumed (before the approval card) and re-reads them immediately
before execute. If they moved — another user, a webhook — that write and the
rest of the plan are withheld so the agent can re-investigate. Set
`agent.safety.freshness: false` to skip the re-read.

Approval and pick-lists span two A2A turns, so they need a checkpointer.
It is in memory today: a pending pause does not survive a restart or cross
replicas. A choice is an A2A DataPart `choice-request`; the client answers
with `choice-response` (`option-ids`). Do not ask that question in prose.

The change-set model is create, update, delete (`CudPlan`). The mutator can be
turned off with `subagents.mutator: false`, and so can `investigator`.

## Extension points

Start with none. Add a `DomainPlugin` hook when the model gets something wrong
that code can get right.

| Hook | Use it when |
|---|---|
| `draft_handlers` | The mutator should draft in labels (a name, a category) and code should resolve them to ids, check the batch before approval, and read back what was created. Optional `Freshness` (`assume` / `stale`) re-reads those records after approval, before each write |
| `plan_model` | `CudPlan` does not fit your records. Your model's class name is the structured-output tool the mutator sees |
| `projections` | A read returns more than the investigator needs. Trim it before the model sees it |
| `labels` | The progress text the user sees |

`DraftHandler` and `Plan` are protocols in `deep_agents_sdk.plugin`.
[`template`](../template) is the layout with an empty plugin.

## Stability

This is a proof of concept. Treat the module paths you import as the public
surface: `deep_agents_sdk.run`, `deep_agents_sdk.plugin`, and
`deep_agents_sdk.models`. Everything else can move between revisions, which is
why you pin one.
