"""Scaffold a new agent from the SDK template."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from deep_agents_sdk.core.mcp_presets import MCP_PRESETS
from deep_agents_sdk.integrations.deepagents.prompts import DEFAULT_PROMPTS_DIR
from deep_agents_sdk.repl import add_chat_arguments, add_gui_arguments, chat_main, gui_main


class _LineReader(Protocol):
    """Something with ``readline``, such as ``sys.stdin``."""

    def readline(self) -> str:
        """Return one line, including a trailing newline."""
        ...


_SKIP_DIR_NAMES = frozenset({".venv", "__pycache__", ".ruff_cache", ".pytest_cache", ".git"})
_DEFAULT_PORT = 8110

_WORKSPACE_PYPROJECT = """\
[project]
name = "{config}"
version = "0.1.0"
description = "{title} agent, on the agent SDK"
requires-python = ">=3.13"
dependencies = ["deep-agents-sdk"]

[tool.uv.sources]
deep-agents-sdk = {{ workspace = true }}

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["{package}"]
"""

_GIT_SOURCE = (
    '{{ git = "https://github.com/ravioli0509/deep-agents-custom-sdk", '
    'subdirectory = "deep-agents-sdk" }}'
)
_STANDALONE_PYPROJECT = f"""\
[project]
name = "{{config}}"
version = "0.1.0"
description = "{{title}} agent, on the agent SDK"
requires-python = ">=3.13"
dependencies = ["deep-agents-sdk"]

# Outside this repository, install the SDK straight from git. Pin `rev` to a
# tag or commit so a deploy never moves under you.
[tool.uv.sources]
deep-agents-sdk = {_GIT_SOURCE}

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["{{package}}"]
"""


@dataclass(frozen=True)
class AgentNames:
    """Derived names for one agent directory."""

    slug: str
    package: str
    config: str
    title: str


@dataclass(frozen=True)
class McpSpec:
    """One public or third-party MCP server to write into app config."""

    product: str
    url: str
    auth_env: str | None = None
    read_only_tools: tuple[str, ...] = ()
    blocked_tools: tuple[str, ...] = ()


@dataclass(frozen=True)
class AgentScaffold:
    """Everything ``create_agent`` needs to write a tree."""

    names: AgentNames
    dest: Path
    servers: tuple[McpSpec, ...]
    port: int
    workspace: Path | None
    prompts: tuple[str, ...] = ()
    """SDK default prompts to copy into ``config/prompts/`` for editing."""
    persona: str = ""
    """Text for the coordinator's Persona section; empty for none."""


def agent_names(raw: str) -> AgentNames:
    """Turn a human name into directory, package, and config stems."""
    slug = re.sub(r"[^a-z0-9]+", "-", raw.strip().lower()).strip("-")
    if not slug or not re.fullmatch(r"[a-z][a-z0-9-]*", slug):
        msg = f"invalid agent name {raw!r}; use something like 'research'"
        raise ValueError(msg)
    package = f"{slug.replace('-', '_')}_agent"
    title = slug.replace("-", " ").capitalize()
    return AgentNames(slug=slug, package=package, config=f"{slug}-agent", title=title)


def parse_mcp(raw: str) -> McpSpec:
    """Parse a known server's name, or ``product=https://host/mcp[,token=ENV]``.

    A bare name such as ``notion`` brings its URL, token variable and tool lists
    from :data:`MCP_PRESETS`. The explicit form is taken exactly as written.
    """
    text = raw.strip()
    if "=" not in text:
        preset = MCP_PRESETS.get(text.lower())
        if preset is None:
            known = ", ".join(sorted(MCP_PRESETS))
            msg = (
                f"unknown MCP server {raw!r}; use one of {known}, "
                "or product=https://host/mcp[,token=ENV]"
            )
            raise ValueError(msg)
        return McpSpec(
            product=text.lower(),
            url=preset.url,
            auth_env=preset.auth_env,
            read_only_tools=preset.read_only_tools,
            blocked_tools=preset.blocked_tools,
        )
    product, _sep, rest = text.partition("=")
    url, _, token = rest.partition(",token=")
    product, url = product.strip(), url.strip()
    if not product or not url:
        msg = f"invalid MCP spec {raw!r}; use product=https://host/mcp[,token=ENV]"
        raise ValueError(msg)
    return McpSpec(product=product, url=url, auth_env=token.strip() or None)


def default_prompt_names() -> tuple[str, ...]:
    """Names of the prompts the SDK ships, such as ``coordinator``."""
    return tuple(sorted(path.stem for path in DEFAULT_PROMPTS_DIR.glob("*.md")))


def parse_prompts(raw: list[str]) -> tuple[str, ...]:
    """Parse ``--prompts`` values: names, comma lists, or ``all``."""
    available = default_prompt_names()
    chosen: list[str] = []
    for item in raw:
        for name in (part.strip().lower() for part in item.split(",")):
            if not name:
                continue
            if name == "all":
                chosen.extend(available)
                continue
            if name not in available:
                msg = f"unknown prompt {name!r}; choose from {', '.join(available)} or all"
                raise ValueError(msg)
            chosen.append(name)
    return tuple(dict.fromkeys(chosen))


def template_root() -> Path:
    """Return the template directory shipped with the SDK, or next to it in git."""
    packaged = Path(__file__).resolve().parents[1] / "_template"
    if (packaged / "pyproject.toml").is_file():
        return packaged
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "template"
        if (candidate / "my_agent" / "__main__.py").is_file():
            return candidate
    msg = "agent template not found; reinstall deep-agents-sdk"
    raise FileNotFoundError(msg)


def workspace_root(start: Path) -> Path | None:
    """Return the uv workspace that contains ``agents/``, walking up from *start*."""
    for parent in [start.resolve(), *start.resolve().parents]:
        pyproject = parent / "pyproject.toml"
        if not pyproject.is_file():
            continue
        text = pyproject.read_text(encoding="utf-8")
        if "[tool.uv.workspace]" in text and (parent / "agents").is_dir():
            return parent
    return None


def create_agent(spec: AgentScaffold) -> Path:
    """Write a new agent at ``spec.dest`` and return that path."""
    dest = spec.dest.resolve()
    if dest.exists() and (dest.is_file() or any(dest.iterdir())):
        msg = f"{dest} already exists"
        raise FileExistsError(msg)
    dest.mkdir(parents=True, exist_ok=True)
    in_workspace = _is_workspace_agent(dest, spec.workspace)
    _copy_template(template_root(), dest, spec.names, include_env=not in_workspace)
    (dest / "pyproject.toml").write_text(
        _pyproject(spec.names, workspace=in_workspace), encoding="utf-8"
    )
    _patch_app_config(dest, spec)
    _copy_default_prompts(dest, spec.prompts, persona=spec.persona, agent_name=spec.names.title)
    _patch_a2a(dest, spec.names)
    if in_workspace and spec.workspace is not None:
        _register_workspace_agent(spec.workspace, spec.names.slug)
    return dest


def new_agent(
    *,
    name: str | None,
    dest: Path | None,
    mcp: list[str],
    port: int | None,
    yes: bool,
    prompts: list[str] | None = None,
    persona: str | None = None,
    stdin: _LineReader | None = None,
) -> Path:
    """Collect a spec (flags, then questions for what is missing) and write the agent.

    Naming the servers with ``--mcp`` is what the agent cannot do without, so once
    they are given nothing else is asked: the port, prompts and persona take their
    defaults unless a flag says otherwise. ``--yes`` does the same with no servers.
    """
    reader = stdin if stdin is not None else sys.stdin
    quiet = yes or bool(mcp)
    text = _clean_persona(persona)
    names = _resolve_names(name, yes=quiet, reader=reader)
    cwd = Path.cwd()
    workspace = workspace_root(cwd)
    target = dest if dest is not None else _default_dest(names, cwd, workspace)
    servers = _resolve_mcp(mcp, yes=quiet, reader=reader)
    chosen_port = port if port is not None else _resolve_port(workspace, yes=quiet, reader=reader)
    custom = _resolve_prompts(prompts, yes=quiet or bool(text), reader=reader)
    if text and "coordinator" not in custom:
        custom = ("coordinator", *custom)
    spec = AgentScaffold(
        names=names,
        dest=target,
        servers=tuple(servers),
        port=chosen_port,
        workspace=workspace,
        prompts=custom,
        persona=text,
    )
    created = create_agent(spec)
    _print_summary(spec, created)
    return created


def main(argv: list[str] | None = None) -> int:
    """Parse ``new`` and write an agent, or ``chat`` with one."""
    parser = argparse.ArgumentParser(
        prog="python -m deep_agents_sdk",
        description="Deep Agents SDK tools.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    new = sub.add_parser("new", help="Scaffold a new agent from the template.")
    new.add_argument("name", nargs="?", help="Agent name, e.g. research.")
    new.add_argument(
        "--dir",
        type=Path,
        default=None,
        help="Directory to create. Defaults to agents/<name> in this repo.",
    )
    new.add_argument(
        "--mcp",
        action="append",
        default=[],
        help=(
            f"MCP server: a known name ({', '.join(sorted(MCP_PRESETS))}) or "
            "product=https://host/mcp[,token=ENV]. Repeatable. Once given, nothing else is asked."
        ),
    )
    new.add_argument(
        "--persona",
        default=None,
        help=(
            "Who the agent is and how it speaks, in your own words. Written into the "
            "coordinator prompt as a Persona section, with a line that keeps the rules "
            "about reads, writes and approval in force."
        ),
    )
    new.add_argument("--port", type=int, default=None, help="A2A listen port.")
    new.add_argument(
        "--prompts",
        action="append",
        default=None,
        help=(
            "SDK default prompts to copy into config/prompts/ for editing: "
            "coordinator, investigator, mutator, visualizer, or all. Repeatable or "
            "comma-separated. Omit to use the SDK defaults as they are."
        ),
    )
    new.add_argument(
        "--yes",
        action="store_true",
        help="Do not prompt. With no --mcp, the agent starts with no servers.",
    )
    chat = sub.add_parser("chat", help="Chat with any running agent over A2A.")
    add_chat_arguments(chat)
    gui = sub.add_parser("gui", help="Chat with a running agent in the browser.")
    add_gui_arguments(gui)
    args = parser.parse_args(argv)
    if args.command == "chat":
        return chat_main(args)
    if args.command == "gui":
        return gui_main(args)
    if args.command != "new":
        parser.error(f"unknown command {args.command}")
    try:
        new_agent(
            name=args.name,
            dest=args.dir,
            mcp=args.mcp,
            port=args.port,
            yes=args.yes,
            prompts=args.prompts,
            persona=args.persona,
        )
    except (ValueError, FileExistsError, FileNotFoundError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def _resolve_names(name: str | None, *, yes: bool, reader: _LineReader) -> AgentNames:
    if name:
        return agent_names(name)
    if yes:
        msg = "agent name is required with --yes"
        raise ValueError(msg)
    raw = _ask("Agent name (e.g. research)", reader=reader)
    if not raw:
        msg = "agent name is required"
        raise ValueError(msg)
    return agent_names(raw)


def _resolve_prompts(flags: list[str] | None, *, yes: bool, reader: _LineReader) -> tuple[str, ...]:
    if flags is not None:
        return parse_prompts(flags)
    if yes:
        return ()
    print("The SDK ships default prompts. Copy any into config/prompts/ to customize them?")
    print(f"  {', '.join(default_prompt_names())}, or all. Blank keeps the defaults.")
    return parse_prompts([_ask("Prompts to customize", reader=reader)])


def _default_dest(names: AgentNames, cwd: Path, workspace: Path | None) -> Path:
    if workspace is not None:
        return workspace / "agents" / names.slug
    return cwd / names.slug


def _resolve_mcp(flags: list[str], *, yes: bool, reader: _LineReader) -> list[McpSpec]:
    if flags:
        return [parse_mcp(item) for item in flags]
    if yes:
        return []
    return _prompt_servers(reader=reader)


def _prompt_servers(*, reader: _LineReader) -> list[McpSpec]:
    print("Which MCP servers should this agent connect to? (public or third-party)")
    print("Leave the product key blank to skip; you can add servers in config later.")
    servers: list[McpSpec] = []
    while True:
        product = _ask("Product key (e.g. notion, github)", reader=reader)
        if not product:
            break
        url = _ask("MCP URL", reader=reader)
        if not url:
            msg = "an MCP URL is required"
            raise ValueError(msg)
        auth_env = _ask("Auth token env var (blank if none)", reader=reader) or None
        servers.append(McpSpec(product=product, url=url, auth_env=auth_env))
        if not _confirm("Add another MCP server?", default=False, reader=reader):
            break
    return servers


def _resolve_port(workspace: Path | None, *, yes: bool, reader: _LineReader) -> int:
    default = _next_port(workspace) if workspace is not None else _DEFAULT_PORT
    if yes:
        return default
    raw = _ask("A2A port", default=str(default), reader=reader)
    try:
        port = int(raw)
    except ValueError as exc:
        msg = f"invalid port {raw!r}"
        raise ValueError(msg) from exc
    if port <= 0:
        msg = f"invalid port {port}"
        raise ValueError(msg)
    return port


def _next_port(workspace: Path) -> int:
    used: list[int] = []
    for path in workspace.glob("agents/*/config/app/*.local.yaml"):
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped.startswith("port:"):
                continue
            try:
                used.append(int(stripped.split(":", 1)[1].strip()))
            except ValueError:
                continue
    if not used:
        return _DEFAULT_PORT
    return max(used) + 1


def _copy_template(src: Path, dest: Path, names: AgentNames, *, include_env: bool) -> None:
    for path in src.rglob("*"):
        if any(part in _SKIP_DIR_NAMES for part in path.parts):
            continue
        if path.relative_to(src).parts[:2] == ("config", "prompts"):
            # New agents start on the SDK's default prompts; see _copy_default_prompts.
            continue
        if path.is_dir():
            continue
        if path.name == ".env.example" and not include_env:
            continue
        rel = Path(
            str(path.relative_to(src).as_posix())
            .replace("my_agent", names.package)
            .replace("my-agent", names.config)
        )
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        text = path.read_text(encoding="utf-8")
        text = text.replace("my_agent", names.package).replace("my-agent", names.config)
        target.write_text(text, encoding="utf-8")


def _pyproject(names: AgentNames, *, workspace: bool) -> str:
    template = _WORKSPACE_PYPROJECT if workspace else _STANDALONE_PYPROJECT
    return template.format(config=names.config, title=names.title, package=names.package)


def _patch_app_config(dest: Path, spec: AgentScaffold) -> None:
    path = dest / "config" / "app" / f"{spec.names.config}.local.yaml"
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"^mcp:\n.*?(?=^server:)", _mcp_block(spec), text, count=1, flags=re.M | re.S)
    products = ", ".join(server.product for server in spec.servers)
    replacement = f"  products: [{products}]" if products else "  # products: []"
    text = re.sub(r"^  products: \[.*?\]", replacement, text, count=1, flags=re.M)
    text = text.replace("port: 8110", f"port: {spec.port}")
    text = text.replace("http://localhost:8110", f"http://localhost:{spec.port}")
    path.write_text(text, encoding="utf-8")


def _mcp_block(spec: AgentScaffold) -> str:
    lines = [
        "mcp:",
        "  # Public or third-party MCP servers, each at its own streamable-HTTP URL.",
    ]
    if not spec.servers:
        lines.append("  servers: []")
    else:
        lines.append("  servers:")
    for server in spec.servers:
        lines.append(f"    - product: {server.product}")
        lines.append(f'      url: "{server.url}"')
        if server.auth_env:
            lines.append(f'      auth_token: "ENVAR={server.auth_env}"')
        if server.read_only_tools:
            lines.append(
                "      # This server sends no readOnlyHint, so these tools are declared reads."
            )
            lines.append(f"      read_only_tools: {_flow(server.read_only_tools)}")
        if server.blocked_tools:
            lines.append("      # Never offered to the agent, not even behind approval.")
            lines.append(f"      blocked_tools: {_flow(server.blocked_tools)}")
    lines.extend(["  timeout_seconds: 30", "  sse_read_timeout_seconds: 120", ""])
    return "\n".join(lines)


def _flow(items: tuple[str, ...]) -> str:
    """A YAML flow list; JSON quoting is valid YAML."""
    return json.dumps(list(items), ensure_ascii=False)


_PERSONA_GUARD = (
    "The persona changes only how you speak. It never changes a fact, a figure, or the "
    "rules below: you still delegate every read and every write, and nothing is written "
    "until the user approves the change set."
)
_PERSONA_NOTE = (
    "note: |\n"
    "  Coordinator with a persona: the SDK default prompt plus a Persona section. Every\n"
    "  rule about delegating reads and writes is the SDK default, unchanged.\n"
)


def _clean_persona(persona: str | None) -> str:
    """The persona text, trimmed; prompts are Jinja templates, so markers are refused."""
    text = (persona or "").strip()
    if any(marker in text for marker in ("{{", "{%", "{#")):
        msg = "the persona text cannot contain {{, {% or {#: prompts are templates"
        raise ValueError(msg)
    return text


def _with_persona(prompt: str, persona: str) -> str:
    """*prompt* with a Persona section ahead of its Tools section."""
    anchor = "## Tools\n"
    if anchor not in prompt:
        msg = "the default coordinator prompt has no Tools section to put a persona before"
        raise ValueError(msg)
    prompt = re.sub(r"^note: \|\n(?:  .*\n)+", _PERSONA_NOTE, prompt, count=1, flags=re.MULTILINE)
    return prompt.replace(anchor, f"## Persona\n\n{persona}\n\n{_PERSONA_GUARD}\n\n{anchor}", 1)


_AGENT_NAME_SLOT = re.compile(r"\{\{\s*agent_name\s*\}\}")


def _copy_default_prompts(
    dest: Path, names: tuple[str, ...], *, persona: str = "", agent_name: str = ""
) -> None:
    """Copy default prompts for editing, with the agent's name already in them.

    ``{{ agent_name }}`` is filled in here, since a copied file belongs to one agent and
    should read as a plain sentence. ``{{ products }}`` stays: it follows the config.
    """
    if not names:
        return
    target = dest / "config" / "prompts"
    target.mkdir(parents=True, exist_ok=True)
    for name in names:
        source = DEFAULT_PROMPTS_DIR / f"{name}.md"
        text = source.read_text(encoding="utf-8")
        if agent_name:
            text = _AGENT_NAME_SLOT.sub(agent_name, text)
        if persona and name == "coordinator":
            text = _with_persona(text, persona)
        (target / source.name).write_text(text, encoding="utf-8")


def _patch_a2a(dest: Path, names: AgentNames) -> None:
    path = dest / "config" / f"{names.config}.a2a.yaml"
    text = path.read_text(encoding="utf-8")
    text = text.replace(
        "What this agent does, in one sentence a caller can route on.",
        f"CustomDeepAgent for {names.title}.",
    )
    path.write_text(text, encoding="utf-8")


def _is_workspace_agent(dest: Path, workspace: Path | None) -> bool:
    if workspace is None:
        return False
    try:
        dest.resolve().relative_to((workspace / "agents").resolve())
    except ValueError:
        return False
    return True


def _register_workspace_agent(workspace: Path, slug: str) -> None:
    _insert_workspace_member(workspace / "pyproject.toml", slug)
    makefile = workspace / "Makefile"
    if makefile.is_file():
        _append_makefile_agent(makefile, slug)


def _insert_workspace_member(path: Path, slug: str) -> None:
    member = f'"agents/{slug}"'
    text = path.read_text(encoding="utf-8")
    if member in text:
        return
    updated, count = re.subn(
        r"(members = \[\n(?:    \"[^\"]+\",\n)*)(\])",
        rf"\1    {member},\n\2",
        text,
        count=1,
    )
    if count != 1:
        msg = f"could not add {member} to {path} members"
        raise ValueError(msg)
    path.write_text(updated, encoding="utf-8")


def _append_makefile_agent(path: Path, slug: str) -> None:
    text = path.read_text(encoding="utf-8")
    match = re.search(r"^AGENTS := (.+)$", text, flags=re.M)
    if match is None:
        return
    agents = match.group(1).split()
    if slug in agents:
        return
    agents = f"{match.group(1)} {slug}"
    path.write_text(text[: match.start(1)] + agents + text[match.end(1) :], encoding="utf-8")


def _print_summary(spec: AgentScaffold, created: Path) -> None:
    print(f"Created {created}")
    print()
    print("Run it:")
    shown = os.path.relpath(created, Path.cwd())
    if shown.startswith(".."):
        shown = str(created)
    if (Path.cwd() / "mise.toml").is_file():
        print(f"  AGENT_DIR={shown} AGENT_PKG={spec.names.package} mise run serve")
        print("  mise run chat")
    else:
        print(f"  cd {shown} && python -m {spec.names.package} serve")
    if spec.workspace is not None and _is_workspace_agent(created, spec.workspace):
        print("  uv sync    # once, to install the new workspace member")
    if spec.servers:
        print()
        print("MCP servers (start them first):")
        for server in spec.servers:
            token = f"  token: ${server.auth_env}" if server.auth_env else ""
            print(f"  {server.product}  →  {server.url}{token}")
    print()
    if spec.persona:
        print("Persona: written into config/prompts/coordinator.md. Edit it there.")
    if spec.prompts:
        print(f"Prompts to edit in config/prompts/: {', '.join(spec.prompts)}.")
        print("The rest use the SDK defaults.")
    else:
        print("Prompts: the SDK defaults. To customize one, add config/prompts/<name>.md,")
        print('or rerun with --prompts coordinator or --persona "...".')


def _ask(prompt: str, *, default: str | None = None, reader: _LineReader) -> str:
    suffix = f" [{default}]" if default else ""
    sys.stdout.write(f"{prompt}{suffix}: ")
    sys.stdout.flush()
    raw = reader.readline().strip()
    return raw if raw else (default or "")


def _confirm(prompt: str, *, default: bool, reader: _LineReader) -> bool:
    hint = "Y/n" if default else "y/N"
    answer = _ask(f"{prompt} [{hint}]", reader=reader).lower()
    if not answer:
        return default
    return answer in {"y", "yes"}
