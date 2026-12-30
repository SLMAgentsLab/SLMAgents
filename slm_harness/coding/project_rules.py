"""
SLMAgents Project Memory (`AGENTS.md` & `/init`), `/review` Diff Auditor,
Custom Markdown Commands (`.slm/commands/*.md`),
Granular Pattern Permissions (`allow` / `ask` / `deny`), and `@file` / `@Symbol` Pre-Attachment.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .agents import _parse_markdown_frontmatter
from .lsp import diagnose_workspace, extract_file_symbols, iter_workspace_source_files, run_lsp_query
from .tools import format_hashline_slice, is_binary_file

_INSTRUCTION_CANDIDATES = (
    "AGENTS.md",
    ".slm/rules.md",
    ".slm/AGENTS.md",
)

_AT_MENTION_RE = re.compile(
    r"(?:^|(?<=\s))@([A-Za-z0-9_./\-]+(?::\d+(?:-\d+)?)?)\b"
)
_SHELL_INJECT_RE = re.compile(r"!\`([^`\n]{1,120})\`")


# ---------------------------------------------------------------------------
# 1. `AGENTS.md` Auto-Discovery & `/init` Project Scanner
# ---------------------------------------------------------------------------


def discover_project_instructions(workspace_dir: str, max_chars: int = 1800) -> str:
    """Loads `AGENTS.md` (or `.slm/rules.md`) from `workspace_dir` automatically."""
    if not workspace_dir or not os.path.isdir(workspace_dir):
        return ""
    root = os.path.abspath(workspace_dir)
    for rel_cand in _INSTRUCTION_CANDIDATES:
        fp = os.path.join(root, rel_cand)
        if os.path.isfile(fp):
            try:
                with open(fp, "r", encoding="utf-8", errors="replace") as rf:
                    body = rf.read(max_chars + 200).strip()
                if body:
                    trimmed = body[:max_chars] + ("\n...[truncated]" if len(body) > max_chars else "")
                    return f"### Project Rules (`{rel_cand}`)\n{trimmed}"
            except OSError:
                continue
    return ""


def init_project_agents_md(workspace_dir: str, overwrite: bool = False) -> Dict[str, Any]:
    """
    Implements `/init`: inspects repository structure, tech stack, entrypoints,
    test commands, and key symbols to create or refresh `AGENTS.md`.
    """
    root = os.path.abspath(workspace_dir)
    if not os.path.isdir(root):
        return {"ok": False, "error": f"Workspace directory not found: {root}"}

    target_md = os.path.join(root, "AGENTS.md")
    existed = os.path.isfile(target_md)
    if existed and not overwrite:
        with open(target_md, "r", encoding="utf-8", errors="replace") as rf:
            existing_body = rf.read()
        if len(existing_body.strip()) >= 80:
            return {
                "ok": True,
                "created": False,
                "updated": False,
                "path": target_md,
                "content": existing_body,
                "summary": f"`AGENTS.md` already exists in `{root}` ({len(existing_body)} chars). Pass `/init --force` to regenerate.",
            }

    rel_files = iter_workspace_source_files(root, max_files=180)
    proj_name = os.path.basename(os.path.normpath(root)) or "Project"

    py_files = [f for f in rel_files if f.endswith(".py")]
    js_files = [f for f in rel_files if f.endswith((".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx"))]
    html_files = [f for f in rel_files if f.endswith((".html", ".htm"))]
    sql_files = [f for f in rel_files if f.endswith(".sql")]
    test_files = [
        f for f in rel_files
        if f.startswith("tests/") or os.path.basename(f).startswith("test_") or f.endswith((".test.js", ".spec.js", "_test.py"))
    ]

    stack_bits: List[str] = []
    if py_files:
        stack_bits.append("Python 3.11+")
    if js_files:
        stack_bits.append("JavaScript / Node.js")
    if html_files:
        stack_bits.append("HTML5 / CSS3 Web UI")
    if sql_files:
        stack_bits.append("SQLite / SQL")
    if not stack_bits:
        stack_bits.append("Polyglot Software Project")

    entrypoints = [
        ep for ep in ("server.py", "app.py", "main.py", "cli.py", "index.html", "index.js", "src/index.ts", "src/main.py")
        if os.path.isfile(os.path.join(root, ep))
    ]
    has_venv = os.path.isdir(os.path.join(root, ".venv"))
    has_pyproject = os.path.isfile(os.path.join(root, "pyproject.toml"))
    has_pkg_json = os.path.isfile(os.path.join(root, "package.json"))

    commands: List[str] = []
    py_cmd = ".venv/bin/python" if has_venv else "python3"
    if py_files:
        if any("pytest" in f for f in rel_files) or has_pyproject:
            commands.append(f"- **Run Python Tests:** `{py_cmd} -m unittest discover -s tests` (or `{py_cmd} -m pytest`)")
        else:
            commands.append(f"- **Run Python Tests:** `{py_cmd} -m unittest`")
    if js_files:
        if has_pkg_json:
            commands.append("- **Run JS Checks / Tests:** `node --check <file.js>` / `npm test`")
        else:
            commands.append("- **Run JS Syntax & Tests:** `node --check <file.js>` / `node --test`")
    for ep in entrypoints[:2]:
        if ep.endswith(".py"):
            commands.append(f"- **Run Entrypoint:** `{py_cmd} {ep}`")
        elif ep.endswith(".html"):
            commands.append(f"- **Web UI Entrypoint:** `{ep}`")

    key_symbols: List[str] = []
    for rel_f in (entrypoints + py_files[:6] + js_files[:4]):
        abs_f = os.path.join(root, rel_f)
        if not os.path.isfile(abs_f):
            continue
        try:
            with open(abs_f, "r", encoding="utf-8", errors="replace") as fh:
                syms = extract_file_symbols(fh.read(), rel_f)
            top_names = [f"`{s.name}` ({s.kind} L{s.line})" for s in syms if s.kind in ("class", "function")][:5]
            if top_names:
                key_symbols.append(f"- `{rel_f}`: {', '.join(top_names)}")
        except OSError:
            continue
        if len(key_symbols) >= 8:
            break

    md_lines = [
        f"# AGENTS.md — {proj_name}",
        "",
        "## Stack & Architecture",
        f"- **Languages / Runtime:** {', '.join(stack_bits)}",
        f"- **Tracked Source Files:** {len(rel_files)} ({len(test_files)} test file(s))",
    ]
    if entrypoints:
        md_lines.append(f"- **Primary Entrypoints:** {', '.join(f'`{e}`' for e in entrypoints)}")
    if has_venv:
        md_lines.append("- **Python Environment:** Local `.venv` present (use `.venv/bin/python`)")

    if commands:
        md_lines.extend(["", "## Build, Run & Test Commands", *commands])

    if key_symbols:
        md_lines.extend(["", "## Key Modules & Symbols", *key_symbols])

    md_lines.extend([
        "",
        "## Coding Agent Guidelines",
        "- Read target lines with `read` (`LINE#HASH|`) or `lsp(documentSymbol)` before editing.",
        "- Prefer surgical `edit`, `multiedit`, or `apply_patch` over whole-file rewrites.",
        "- Resolve any post-edit `LSP Diagnostics` and run relevant unit tests before declaring work complete.",
        "",
    ])
    content = "\n".join(md_lines)
    with open(target_md, "w", encoding="utf-8") as wf:
        wf.write(content)

    return {
        "ok": True,
        "created": not existed,
        "updated": existed,
        "path": target_md,
        "content": content,
        "summary": f"{'Updated' if existed else 'Initialized'} `AGENTS.md` in `{root}` ({len(rel_files)} source files indexed).",
    }


# ---------------------------------------------------------------------------
# 2. `/review` Read-Only Git Diff & LSP Static Code Reviewer
# ---------------------------------------------------------------------------


def build_workspace_review_report(workspace_dir: str, target: str = "") -> Dict[str, Any]:
    """
    Implements `/review`: inspects uncommitted `git diff` / `git status`
    plus full workspace LSP diagnostics and code-smell checks (100% read-only).
    """
    root = os.path.abspath(workspace_dir)
    if not os.path.isdir(root):
        return {"ok": False, "passed": False, "summary": f"Workspace not found: `{root}`", "diagnostics": []}

    git_status = ""
    git_diff_stat = ""
    changed_git_files: List[str] = []
    if os.path.isdir(os.path.join(root, ".git")):
        try:
            st_proc = subprocess.run(
                ["git", "status", "--short"],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=3.0,
            )
            if st_proc.returncode == 0:
                git_status = (st_proc.stdout or "").strip()
                for ln in git_status.splitlines():
                    parts = ln.strip().split(maxsplit=1)
                    if len(parts) == 2:
                        fp = parts[1].split(" -> ")[-1].strip().strip('"')
                        if os.path.isfile(os.path.join(root, fp)):
                            changed_git_files.append(fp)
            df_proc = subprocess.run(
                ["git", "diff", "--stat", *( [target] if target else [] )],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=3.0,
            )
            if df_proc.returncode == 0:
                git_diff_stat = (df_proc.stdout or "").strip()
        except Exception:
            pass

    diags = diagnose_workspace(root, target_path=target)
    files_to_audit = changed_git_files[:25] if changed_git_files else iter_workspace_source_files(root, max_files=30)

    security_and_quality_notes: List[str] = []
    secret_pat = re.compile(r"\b(?:sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b")
    for rel_f in files_to_audit:
        abs_f = os.path.join(root, rel_f)
        if not os.path.isfile(abs_f) or is_binary_file(abs_f):
            continue
        try:
            with open(abs_f, "r", encoding="utf-8", errors="ignore") as fh:
                for ln_no, ln in enumerate(fh, start=1):
                    if secret_pat.search(ln):
                        security_and_quality_notes.append(f"- **Potential hardcoded token/secret** at `{rel_f}:{ln_no}`")
                    if "pdb.set_trace()" in ln or "debugger;" in ln:
                        security_and_quality_notes.append(f"- **Leftover debug breakpoint** at `{rel_f}:{ln_no}`")
        except OSError:
            continue

    errors = [d for d in diags if d.severity == "error"]
    warnings = [d for d in diags if d.severity != "error"]
    passed = len(errors) == 0 and len(security_and_quality_notes) == 0

    lines = [
        f"### Code Review Report (`{os.path.basename(root) or root}`) — **{'CLEAN' if passed else 'ISSUES FOUND'}**",
        f"- **Files Audited:** `{len(files_to_audit)}` · **LSP Errors:** `{len(errors)}` · **Warnings:** `{len(warnings)}`",
    ]
    if git_status:
        lines.append(f"\n#### Uncommitted Git Changes\n```text\n{git_status[:1000]}\n```")
    if git_diff_stat:
        lines.append(f"\n#### Diff Summary\n```text\n{git_diff_stat[:800]}\n```")
    if errors or warnings:
        lines.append("\n#### Compiler / AST / DOM Diagnostics")
        for d in (errors + warnings)[:20]:
            lines.append(f"- `{d.file}:{d.line}:{d.column}` **[{d.severity.upper()}]** {d.message}")
    if security_and_quality_notes:
        lines.append("\n#### Security & Hygiene Checks")
        lines.extend(security_and_quality_notes[:12])
    if passed:
        lines.append("\nNo syntax, import, DOM handler, or secret-hygiene defects detected.")

    return {
        "ok": True,
        "passed": passed,
        "files_audited": len(files_to_audit),
        "diagnostics": [d.to_dict() for d in diags],
        "summary": "\n".join(lines),
    }


# ---------------------------------------------------------------------------
# 3. Custom Markdown Slash Commands (`.slm/commands/*.md`)
# ---------------------------------------------------------------------------


@dataclass
class CustomSlashCommand:
    name: str
    description: str
    template: str
    agent: str = ""
    model: str = ""
    subtask: bool = False
    source_path: str = ""


class CustomCommandRegistry:
    """Loads custom `/command` Markdown templates from `.slm/commands/` and `~/.slm_harness/commands/`."""

    def discover(self, workspace_dir: str = "") -> Dict[str, CustomSlashCommand]:
        cmds: Dict[str, CustomSlashCommand] = {}
        dirs = [
            os.path.join(os.path.expanduser("~"), ".slm_harness", "commands"),
        ]
        if workspace_dir and os.path.isdir(workspace_dir):
            dirs.append(os.path.join(workspace_dir, ".slm", "commands"))

        for d in dirs:
            if not os.path.isdir(d):
                continue
            try:
                fnames = sorted(os.listdir(d))
            except OSError:
                continue
            for fn in fnames:
                if not fn.endswith(".md"):
                    continue
                fp = os.path.join(d, fn)
                try:
                    with open(fp, "r", encoding="utf-8", errors="replace") as rf:
                        raw = rf.read()
                except OSError:
                    continue
                meta, body = _parse_markdown_frontmatter(raw)
                name = str(meta.get("name") or os.path.splitext(fn)[0]).strip().lstrip("/").lower()
                if not name or not body:
                    continue
                cmds[name] = CustomSlashCommand(
                    name=name,
                    description=str(meta.get("description") or f"Custom command /{name}"),
                    template=body,
                    agent=str(meta.get("agent") or ""),
                    model=str(meta.get("model") or ""),
                    subtask=bool(meta.get("subtask", False)),
                    source_path=fp,
                )
        return cmds

    def try_expand(self, raw_message: str, workspace_dir: str = "") -> Optional[Tuple[CustomSlashCommand, str]]:
        txt = (raw_message or "").strip()
        if not txt.startswith("/"):
            return None
        parts = txt.split(maxsplit=1)
        cmd_name = parts[0][1:].lower()
        arg_str = parts[1].strip() if len(parts) > 1 else ""
        cmds = self.discover(workspace_dir)
        spec = cmds.get(cmd_name)
        if spec is None:
            return None

        expanded = spec.template
        if "$ARGUMENTS" in expanded:
            expanded = expanded.replace("$ARGUMENTS", arg_str)
        elif arg_str:
            expanded = f"{expanded}\n\nArguments: {arg_str}"

        # Expand safe read-only `!`cmd`` shell snippets inside project command templates
        def _run_inline_cmd(m: re.Match) -> str:
            sh_cmd = m.group(1).strip()
            # Only allow non-destructive inspection commands in template expansion
            if re.search(r"\b(?:rm|mv|dd|mkfs|shutdown|reboot|kill|curl\s+-X\s+POST)\b|[;&|]{2}", sh_cmd):
                return f"[skipped unsafe inline command: {sh_cmd}]"
            try:
                proc = subprocess.run(
                    sh_cmd,
                    shell=True,
                    cwd=workspace_dir if (workspace_dir and os.path.isdir(workspace_dir)) else os.getcwd(),
                    capture_output=True,
                    text=True,
                    timeout=3.0,
                )
                return ((proc.stdout or "") + (proc.stderr or "")).strip()[:1800]
            except Exception as exc:
                return f"[command error: {exc}]"

        expanded = _SHELL_INJECT_RE.sub(_run_inline_cmd, expanded)
        return spec, expanded


# ---------------------------------------------------------------------------
# 4. Granular Wildcard Permission Engine (`allow` | `ask` | `deny`)
# ---------------------------------------------------------------------------


class PermissionRuleEngine:
    """
    Evaluates granular `allow` / `ask` / `deny` wildcard rules for
    `edit`/`write` file paths and `bash` command strings from `slm.json` / `.slm/permissions.json`.
    """

    DEFAULT_DENY_EDIT_PATTERNS = (
        ".env",
        ".env.*",
        "*/.env",
        "*/.env.*",
        "*.pem",
        "*.key",
        "*id_rsa*",
        ".git/*",
        "*/.git/*",
    )

    DEFAULT_DENY_BASH_PATTERNS = (
        "rm -rf /",
        "rm -rf /*",
        "rm -rf ~*",
        "mkfs*",
        "dd if=*",
        ":(){ :|:& };:",
        "git push --force*",
        "git reset --hard*",
    )

    def __init__(self, workspace_dir: str = "") -> None:
        self.workspace_dir = os.path.abspath(workspace_dir) if workspace_dir else ""
        self.custom_rules: Dict[str, Any] = self._load_config()

    def _load_config(self) -> Dict[str, Any]:
        if not self.workspace_dir or not os.path.isdir(self.workspace_dir):
            return {}
        for cand in ("slm.json", ".slm/permissions.json"):
            fp = os.path.join(self.workspace_dir, cand)
            if os.path.isfile(fp):
                try:
                    with open(fp, "r", encoding="utf-8") as rf:
                        data = json.load(rf)
                    if isinstance(data, dict):
                        perms = data.get("permission") or data.get("permissions")
                        if isinstance(perms, dict):
                            return perms
                except Exception:
                    continue
        return {}

    def check(self, tool_name: str, args: Dict[str, Any], read_only: bool = False) -> Tuple[str, str]:
        """Returns `(decision, reason)` where `decision` is `'allow'`, `'ask'`, or `'deny'`."""
        norm = (tool_name or "").strip().lower()

        if norm in ("edit", "multiedit", "apply_patch", "write", "fs_edit", "fs_write", "fs_delete"):
            if read_only:
                return "deny", f"Read-only mode denies `{norm}`."
            paths: List[str] = []
            if args.get("path") or args.get("file_path"):
                paths.append(str(args.get("path") or args.get("file_path")))
            if isinstance(args.get("edits"), list):
                for ed in args["edits"]:
                    if isinstance(ed, dict) and ed.get("path"):
                        paths.append(str(ed["path"]))
            for p in paths:
                clean_p = p.replace("\\", "/")
                while clean_p.startswith("./"):
                    clean_p = clean_p[2:]
                clean_p = clean_p.lstrip("/")
                base_p = os.path.basename(clean_p)
                for pat in self.DEFAULT_DENY_EDIT_PATTERNS:
                    if fnmatch.fnmatch(clean_p, pat) or fnmatch.fnmatch(base_p, pat):
                        return "deny", f"Protected secret/VCS file `{clean_p}` is denied by safety rules (`{pat}`)."
                edit_rules = self.custom_rules.get("edit")
                if isinstance(edit_rules, str) and edit_rules in ("allow", "ask", "deny"):
                    return edit_rules, f"Configured `edit: {edit_rules}`."
                if isinstance(edit_rules, dict):
                    for pat, action in edit_rules.items():
                        if fnmatch.fnmatch(clean_p, pat) or fnmatch.fnmatch(base_p, pat):
                            return str(action).lower(), f"Matched permission rule `edit[{pat}] = {action}`."
            return "allow", ""

        if norm in ("bash", "shell_exec"):
            cmd = str(args.get("command") or "").strip()
            for pat in self.DEFAULT_DENY_BASH_PATTERNS:
                if fnmatch.fnmatch(cmd.lower(), pat.lower()):
                    return "deny", f"Destructive command `{cmd[:80]}` denied by safety rule `{pat}`."
            bash_rules = self.custom_rules.get("bash")
            if isinstance(bash_rules, str) and bash_rules in ("allow", "ask", "deny"):
                return bash_rules, f"Configured `bash: {bash_rules}`."
            if isinstance(bash_rules, dict):
                for pat, action in bash_rules.items():
                    if fnmatch.fnmatch(cmd, pat):
                        return str(action).lower(), f"Matched permission rule `bash[{pat}] = {action}`."
            return "allow", ""

        return "allow", ""


# ---------------------------------------------------------------------------
# 5. `@file` / `@file:start-end` / `@Symbol` Inline Pre-Attachment
# ---------------------------------------------------------------------------


def expand_at_mentions(prompt: str, workspace_dir: str) -> str:
    """
    Pre-resolves `@path/to/file.py`, `@path/to/file.py:10-45`, or `@SymbolName`
    into Hashline slices / LSP symbol definitions so CPU SLMs skip an extra `read` turn!
    """
    if not prompt or "@" not in prompt or not workspace_dir or not os.path.isdir(workspace_dir):
        return ""
    root = os.path.abspath(workspace_dir)
    blocks: List[str] = []
    seen: set = set()

    for m in _AT_MENTION_RE.finditer(prompt):
        token = m.group(1).strip()
        if not token or token in seen:
            continue
        seen.add(token)

        file_part = token
        start_ln = 1
        limit_ln = 90
        if ":" in token:
            f_raw, rng = token.split(":", 1)
            file_part = f_raw
            if "-" in rng:
                s_s, e_s = rng.split("-", 1)
                start_ln = max(1, int(s_s))
                limit_ln = max(1, min(160, int(e_s) - start_ln + 1))
            else:
                start_ln = max(1, int(rng))
                limit_ln = 50

        cand_abs = os.path.abspath(os.path.join(root, file_part))
        if cand_abs.startswith(root + os.sep) and os.path.isfile(cand_abs) and not is_binary_file(cand_abs):
            try:
                with open(cand_abs, "r", encoding="utf-8", errors="replace") as rf:
                    rel_p = os.path.relpath(cand_abs, root).replace("\\", "/")
                    blocks.append(format_hashline_slice(rf.read(), rel_p, offset=start_ln, limit=limit_ln))
                continue
            except OSError:
                pass

        # Fuzzy filename fallback if user typed `@engine.py` for `src/engine.py`
        if "." in file_part:
            rel_matches = [
                r for r in iter_workspace_source_files(root, max_files=180)
                if os.path.basename(r).lower() == os.path.basename(file_part).lower()
            ]
            if len(rel_matches) == 1:
                m_abs = os.path.join(root, rel_matches[0])
                try:
                    with open(m_abs, "r", encoding="utf-8", errors="replace") as rf:
                        blocks.append(format_hashline_slice(rf.read(), rel_matches[0], offset=start_ln, limit=limit_ln))
                    continue
                except OSError:
                    pass
        elif re.match(r"^[A-Za-z_][A-Za-z0-9_]{2,48}$", file_part):
            # `@SymbolName` -> resolve via fast pure-CPU LSP `goToDefinition`
            lsp_def = run_lsp_query(root, operation="goToDefinition", query=file_part)
            if lsp_def and not lsp_def.startswith("No definition"):
                blocks.append(lsp_def)

        if len(blocks) >= 4:
            break

    if not blocks:
        return ""
    return "### Pre-Attached `@` Workspace Context\n" + "\n\n".join(blocks)


_GLOBAL_CUSTOM_COMMANDS = CustomCommandRegistry()


def get_custom_command_registry() -> CustomCommandRegistry:
    return _GLOBAL_CUSTOM_COMMANDS
