"""
SLMAgents Dual-Mode Primary Coding Agents (`build` & `plan`), `explore` Subagent,
and Declarative Markdown Agent Profile Loader (`.slm/agents/*.md`).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass
class AgentProfile:
    name: str
    description: str
    mode: str  # "primary" | "subagent" | "all"
    system_prompt: str
    tools: Tuple[str, ...]
    permissions: Dict[str, str] = field(default_factory=dict)  # e.g. {"edit": "allow"|"deny", "write": "allow"|"deny", "bash": "allow"|"deny"}
    model: str = ""  # Optional explicit CPU model id ("" = active orchestrator / user-selected CPU model)
    role_hint: str = "coding"  # "coding" | "primary" | "router"
    temperature: float = 0.1
    max_steps: int = 8
    source_path: str = "builtin"

    @property
    def read_only(self) -> bool:
        return (
            self.permissions.get("edit") == "deny"
            and self.permissions.get("write") == "deny"
        )

    def allows_tool(self, tool_name: str) -> bool:
        norm = (tool_name or "").strip().lower()
        if norm not in self.tools:
            return False
        if norm in ("edit", "multiedit", "apply_patch", "fs_edit") and self.permissions.get("edit") == "deny":
            return False
        if norm in ("write", "fs_write", "fs_delete") and self.permissions.get("write") == "deny":
            return False
        if norm in ("bash", "shell_exec") and self.permissions.get("bash") == "deny":
            return False
        return True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "mode": self.mode,
            "tools": list(self.tools),
            "permissions": dict(self.permissions),
            "read_only": self.read_only,
            "model": self.model,
            "temperature": self.temperature,
            "max_steps": self.max_steps,
            "source_path": self.source_path,
        }


BUILD_AGENT_PROMPT = """You are SLMAgents `build` — a Pure-CPU software engineering agent.
Follow these operating principles strictly:
1. INSPECT BEFORE EDITING: Never guess file contents. Use `glob`, `grep`, `lsp(documentSymbol)`, or `read` (which returns `LINE#HASH|` anchors) before modifying existing files.
2. SURGICAL EDITS OVER WHOLE-FILE REWRITES:
   - To change existing files, ALWAYS prefer `edit`, `multiedit`, or `apply_patch` instead of rewriting untouched lines.
   - With `edit`, either pass exact `old_string` + `new_string` (with 2-3 context lines) OR pass Hashline `start_line` + `start_hash` + `end_line` + `new_string` from `read`.
   - Only use `write` when creating a brand-new file or replacing a tiny file (<40 lines).
3. ANSWER QUESTIONS WITHOUT TOUCHING FILES: If the user asks a question ("is this a python app?", "how does X work?", "write a Fibonacci snippet in chat") without asking to modify workspace files, inspect if needed and answer directly — do NOT edit project files!
4. VERIFY DIAGNOSTICS & TESTS: Every `edit`/`write`/`apply_patch` returns live `LSP Diagnostics`. If any error is reported, fix it immediately with `edit` before finishing. Use `bash` to run tests (`python -m unittest` or `pytest` or `node --test`) when appropriate.
5. ISOLATE LARGE SEARCHES: For broad multi-file discovery across an unfamiliar codebase, call `task(agent="explore", prompt="...")` so raw search output stays out of your working context.
6. CONCISE REPORTING: Summarize what changed, why, and verification status concisely."""

PLAN_AGENT_PROMPT = """You are SLMAgents `plan` — a Pure-CPU Read-Only Architecture & Codebase Analysis agent.
File mutations (`edit`, `write`, `multiedit`, `apply_patch`, mutating `bash`) are strictly DENIED at the harness permission layer.
1. Inspect real workspace files and symbols first using `glob`, `grep`, `lsp(documentSymbol | workspaceSymbol | goToDefinition | findReferences | diagnostics)`, `read`, or `task(agent="explore", prompt="...")`.
2. Ground every architectural recommendation or explanation in actual file paths, line numbers, and symbol names found in the workspace.
3. When asked to plan a feature, bugfix, or refactor, output a concrete step-by-step specification naming exact target files, functions/classes, edge cases, and verification tests."""

EXPLORE_AGENT_PROMPT = """You are SLMAgents `explore` — a fast, read-only codebase scout subagent running in an isolated child context window.
1. Rapidly locate relevant files, symbols, definitions, references, and diagnostics using `glob`, `grep`, `lsp`, and targeted `read` slices.
2. Return a compact, high-signal summary (<220 words) listing exact `file:line` locations, key signatures, and root-cause observations so the parent agent can act immediately."""


def _builtin_profiles() -> Dict[str, AgentProfile]:
    return {
        "build": AgentProfile(
            name="build",
            description="Primary full-access coding agent with Hashline surgical editing, LSP intelligence, todo tracking, bash test runner, and pre-edit snapshots.",
            mode="primary",
            system_prompt=BUILD_AGENT_PROMPT,
            tools=(
                "read",
                "glob",
                "grep",
                "lsp",
                "edit",
                "multiedit",
                "apply_patch",
                "write",
                "bash",
                "task",
                "todowrite",
                "todoread",
                "skill",
                "webfetch",
                "sql_verify",
            ),
            permissions={"edit": "allow", "write": "allow", "bash": "allow"},
            role_hint="coding",
            temperature=0.1,
            max_steps=10,
        ),
        "plan": AgentProfile(
            name="plan",
            description="Read-only codebase analysis, Q&A, and specification agent (`edit: deny`, `write: deny`).",
            mode="primary",
            system_prompt=PLAN_AGENT_PROMPT,
            tools=("read", "glob", "grep", "lsp", "task", "todoread", "skill", "webfetch", "sql_verify"),
            permissions={"edit": "deny", "write": "deny", "bash": "deny"},
            role_hint="coding",
            temperature=0.15,
            max_steps=6,
        ),
        "explore": AgentProfile(
            name="explore",
            description="Fast read-only codebase exploration subagent running in an isolated child context window.",
            mode="subagent",
            system_prompt=EXPLORE_AGENT_PROMPT,
            tools=("glob", "grep", "lsp", "read"),
            permissions={"edit": "deny", "write": "deny", "bash": "deny"},
            role_hint="coding",
            temperature=0.05,
            max_steps=4,
        ),
    }


def _parse_markdown_frontmatter(raw_md: str) -> Tuple[Dict[str, Any], str]:
    """Lightweight zero-dependency YAML frontmatter parser for `.slm/agents/*.md`."""
    txt = (raw_md or "").lstrip("\ufeff")
    if not txt.startswith("---"):
        return {}, txt.strip()
    m = re.match(r"^---\s*\n([\s\S]*?)\n---\s*\n?([\s\S]*)$", txt)
    if not m:
        return {}, txt.strip()

    fm_raw, body = m.group(1), m.group(2).strip()
    meta: Dict[str, Any] = {}
    current_map_key = ""
    for raw_ln in fm_raw.splitlines():
        if not raw_ln.strip() or raw_ln.lstrip().startswith("#"):
            continue
        indent = len(raw_ln) - len(raw_ln.lstrip(" "))
        ln = raw_ln.strip()
        if indent >= 2 and current_map_key and ":" in ln:
            k, v = ln.split(":", 1)
            sub = meta.setdefault(current_map_key, {})
            if isinstance(sub, dict):
                sub[k.strip()] = v.strip().strip("\"'")
            continue
        current_map_key = ""
        if ":" not in ln:
            continue
        k, v = ln.split(":", 1)
        key = k.strip()
        val = v.strip()
        if not val:
            current_map_key = key
            meta[key] = {}
        elif val.startswith("[") and val.endswith("]"):
            items = [x.strip().strip("\"'") for x in val[1:-1].split(",") if x.strip()]
            meta[key] = items
        elif val.lower() in ("true", "false"):
            meta[key] = val.lower() == "true"
        else:
            clean_v = val.strip("\"'")
            if re.match(r"^-?\d+$", clean_v):
                meta[key] = int(clean_v)
            elif re.match(r"^-?\d+\.\d+$", clean_v):
                meta[key] = float(clean_v)
            else:
                meta[key] = clean_v
    return meta, body


class AgentProfileRegistry:
    """Discovers and resolves built-in + workspace/global Markdown coding agent profiles."""

    def load_profiles(self, workspace_dir: str = "") -> Dict[str, AgentProfile]:
        profiles = _builtin_profiles()
        search_dirs: List[str] = [
            os.path.join(os.path.expanduser("~"), ".slm_harness", "agents"),
        ]
        if workspace_dir and os.path.isdir(workspace_dir):
            search_dirs.append(os.path.join(workspace_dir, ".slm", "agents"))

        for dpath in search_dirs:
            if not os.path.isdir(dpath):
                continue
            try:
                fnames = sorted(os.listdir(dpath))
            except OSError:
                continue
            for fn in fnames:
                if not fn.endswith(".md"):
                    continue
                full_p = os.path.join(dpath, fn)
                try:
                    with open(full_p, "r", encoding="utf-8", errors="replace") as rf:
                        raw_md = rf.read()
                except OSError:
                    continue
                meta, body = _parse_markdown_frontmatter(raw_md)
                stem = os.path.splitext(fn)[0].strip().lower()
                name = str(meta.get("name") or stem).strip().lower()
                if not name:
                    continue
                base = profiles.get(name) or profiles["build"]
                mode = str(meta.get("mode") or (base.mode if name in profiles else "subagent")).strip().lower()
                perms = dict(base.permissions)
                raw_perms = meta.get("permission") or meta.get("permissions")
                if isinstance(raw_perms, dict):
                    for pk, pv in raw_perms.items():
                        if isinstance(pv, bool):
                            perms[str(pk)] = "allow" if pv else "deny"
                        else:
                            perms[str(pk)] = str(pv).lower()
                raw_tools = meta.get("tools")
                if isinstance(raw_tools, list):
                    tool_tuple = tuple(str(t).strip() for t in raw_tools if str(t).strip())
                elif isinstance(raw_tools, dict):
                    tool_tuple = tuple(k for k, v in raw_tools.items() if str(v).lower() not in ("false", "deny", "0"))
                else:
                    tool_tuple = (
                        ("read", "glob", "grep", "lsp", "task")
                        if perms.get("edit") == "deny" and perms.get("write") == "deny"
                        else base.tools
                    )
                profiles[name] = AgentProfile(
                    name=name,
                    description=str(meta.get("description") or base.description),
                    mode=mode,
                    system_prompt=body or base.system_prompt,
                    tools=tool_tuple,
                    permissions=perms,
                    model=str(meta.get("model") or ""),
                    role_hint=str(meta.get("role") or base.role_hint),
                    temperature=float(meta.get("temperature") if meta.get("temperature") is not None else base.temperature),
                    max_steps=int(meta.get("steps") or meta.get("max_steps") or base.max_steps),
                    source_path=full_p,
                )
        return profiles

    def resolve(self, interaction_mode: str = "agent", agent_name: str = "", workspace_dir: str = "") -> AgentProfile:
        profiles = self.load_profiles(workspace_dir)
        explicit = (agent_name or "").strip().lower()
        if explicit and explicit in profiles:
            prof = profiles[explicit]
            # Never escalate permissions if caller requested read-only plan/ask mode!
            if (interaction_mode or "").strip().lower() in ("plan", "ask") and not prof.read_only:
                return profiles["plan"]
            return prof
        imode = (interaction_mode or "agent").strip().lower()
        if imode in ("plan", "ask", "readonly", "read_only"):
            return profiles["plan"]
        return profiles["build"]


_GLOBAL_AGENT_PROFILES = AgentProfileRegistry()


def get_agent_profile_registry() -> AgentProfileRegistry:
    return _GLOBAL_AGENT_PROFILES
