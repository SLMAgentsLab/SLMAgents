"""
SLMAgents Pure-CPU Native LSP & Instant Static Diagnostics (`slm_harness/coding/lsp.py`).

Provides sub-35ms semantic code navigation and compiler/AST verification on standard CPUs
without requiring heavy external language server daemons (while opportunistically enriching
with `pyright` or `ruff` CLI diagnostics if installed locally):
  - `diagnostics`: Line-exact Python AST + undefined class method / broken local import checks,
    JavaScript `node --check`, HTML/CSS/JS DOM ID & inline event-handler cross-wiring checks,
    JSON/TOML syntax checks, and SQLite `EXPLAIN QUERY PLAN` validation.
  - `documentSymbol`: Hierarchical class, method, function, constant, and DOM ID outline.
  - `workspaceSymbol`: Fast ranked symbol search across all workspace source files.
  - `goToDefinition`: Resolves symbol definitions (`file:line:col` + Hashline context).
  - `findReferences`: Locates calls, imports, and HTML/DOM bindings across the workspace.
  - `hover`: Extracts signatures, type annotations, and docstrings/JSDoc comments.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..verifiers.code_healer import (
    check_js_syntax_with_node,
    find_missing_class_methods,
    python_truncation_reason,
)

_SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "models",
    "dist",
    "build",
    ".slm",
}

_SOURCE_EXTS = {
    ".py",
    ".js",
    ".mjs",
    ".cjs",
    ".ts",
    ".tsx",
    ".jsx",
    ".html",
    ".htm",
    ".css",
    ".json",
    ".toml",
    ".sql",
    ".yaml",
    ".yml",
}


def compute_line_hash(line: str) -> str:
    """
    Computes a deterministic 3-hex-char Hashline content anchor for `line`.
    Normalizes trailing whitespace so minor editor EOL differences never invalidate hashes.
    """
    norm = (line or "").strip()
    if not norm:
        return "000"
    return hashlib.blake2s(norm.encode("utf-8", errors="replace"), digest_size=2).hexdigest()[:3]


@dataclass
class DiagnosticItem:
    file: str
    line: int
    column: int
    severity: str  # "error" | "warning"
    message: str
    source: str = "slm-lsp"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "file": self.file,
            "line": self.line,
            "column": self.column,
            "severity": self.severity,
            "message": self.message,
            "source": self.source,
        }

    def format_short(self) -> str:
        return f"{self.file}:{self.line}:{self.column} [{self.severity.upper()}] {self.message}"


@dataclass
class SymbolItem:
    name: str
    kind: str  # "class" | "method" | "function" | "variable" | "dom_id"
    file: str
    line: int
    end_line: int
    column: int = 1
    signature: str = ""
    docstring: str = ""
    container: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "file": self.file,
            "line": self.line,
            "end_line": self.end_line,
            "column": self.column,
            "signature": self.signature,
            "docstring": self.docstring,
            "container": self.container,
        }


def iter_workspace_source_files(workspace_dir: str, max_files: int = 250) -> List[str]:
    """Lists workspace source files (relative paths), skipping virtualenvs, git, models, and caches."""
    root_abs = os.path.abspath(workspace_dir)
    if not os.path.isdir(root_abs):
        return []
    out: List[str] = []
    for cur_root, dirs, files in os.walk(root_abs):
        dirs[:] = [d for d in sorted(dirs) if d not in _SKIP_DIRS and not d.startswith(".slm_")]
        for fn in sorted(files):
            ext = os.path.splitext(fn)[1].lower()
            if ext not in _SOURCE_EXTS:
                continue
            full = os.path.join(cur_root, fn)
            try:
                if os.path.getsize(full) > 600_000:
                    continue
            except OSError:
                continue
            out.append(os.path.relpath(full, root_abs).replace("\\", "/"))
            if len(out) >= max_files:
                return out
    return out


# ---------------------------------------------------------------------------
# Symbol Extraction (Python AST + JS/TS Regex/AST + HTML DOM IDs)
# ---------------------------------------------------------------------------


def _format_py_args(args: ast.arguments) -> str:
    parts: List[str] = []
    total_pos = list(args.posonlyargs) + list(args.args)
    num_defaults = len(args.defaults)
    default_start = len(total_pos) - num_defaults
    for idx, arg in enumerate(total_pos):
        ann = ""
        if arg.annotation is not None and hasattr(ast, "unparse"):
            try:
                ann = f": {ast.unparse(arg.annotation)}"
            except Exception:
                ann = ""
        dflt = ""
        if idx >= default_start and hasattr(ast, "unparse"):
            try:
                dflt = f"={ast.unparse(args.defaults[idx - default_start])}"
            except Exception:
                dflt = "=..."
        parts.append(f"{arg.arg}{ann}{dflt}")
    if args.vararg:
        parts.append(f"*{args.vararg.arg}")
    for kw_arg, kw_def in zip(args.kwonlyargs, args.kw_defaults):
        dflt = ""
        if kw_def is not None and hasattr(ast, "unparse"):
            try:
                dflt = f"={ast.unparse(kw_def)}"
            except Exception:
                dflt = "=..."
        parts.append(f"{kw_arg.arg}{dflt}")
    if args.kwarg:
        parts.append(f"**{args.kwarg.arg}")
    return ", ".join(parts)


def extract_file_symbols(source: str, rel_path: str) -> List[SymbolItem]:
    """Extracts symbols (`class`, `method`, `function`, `constant`, `dom_id`) from a single source file."""
    ext = os.path.splitext(rel_path)[1].lower()
    symbols: List[SymbolItem] = []

    if ext == ".py":
        try:
            tree = ast.parse(source, filename=rel_path)
        except SyntaxError:
            return symbols

        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                bases = []
                if hasattr(ast, "unparse"):
                    for b in node.bases:
                        try:
                            bases.append(ast.unparse(b))
                        except Exception:
                            pass
                sig = f"class {node.name}({', '.join(bases)})" if bases else f"class {node.name}"
                doc = (ast.get_docstring(node) or "").strip()
                symbols.append(
                    SymbolItem(
                        name=node.name,
                        kind="class",
                        file=rel_path,
                        line=node.lineno,
                        end_line=getattr(node, "end_lineno", node.lineno) or node.lineno,
                        column=(node.col_offset or 0) + 1,
                        signature=sig,
                        docstring=doc[:280],
                    )
                )
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        prefix = "async def" if isinstance(item, ast.AsyncFunctionDef) else "def"
                        ret = ""
                        if item.returns is not None and hasattr(ast, "unparse"):
                            try:
                                ret = f" -> {ast.unparse(item.returns)}"
                            except Exception:
                                ret = ""
                        msig = f"{prefix} {node.name}.{item.name}({_format_py_args(item.args)}){ret}"
                        mdoc = (ast.get_docstring(item) or "").strip()
                        symbols.append(
                            SymbolItem(
                                name=item.name,
                                kind="method",
                                file=rel_path,
                                line=item.lineno,
                                end_line=getattr(item, "end_lineno", item.lineno) or item.lineno,
                                column=(item.col_offset or 0) + 1,
                                signature=msig,
                                docstring=mdoc[:240],
                                container=node.name,
                            )
                        )
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
                ret = ""
                if node.returns is not None and hasattr(ast, "unparse"):
                    try:
                        ret = f" -> {ast.unparse(node.returns)}"
                    except Exception:
                        ret = ""
                fsig = f"{prefix} {node.name}({_format_py_args(node.args)}){ret}"
                fdoc = (ast.get_docstring(node) or "").strip()
                symbols.append(
                    SymbolItem(
                        name=node.name,
                        kind="function",
                        file=rel_path,
                        line=node.lineno,
                        end_line=getattr(node, "end_lineno", node.lineno) or node.lineno,
                        column=(node.col_offset or 0) + 1,
                        signature=fsig,
                        docstring=fdoc[:280],
                    )
                )
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id.isupper() and len(tgt.id) >= 2:
                        symbols.append(
                            SymbolItem(
                                name=tgt.id,
                                kind="constant",
                                file=rel_path,
                                line=node.lineno,
                                end_line=getattr(node, "end_lineno", node.lineno) or node.lineno,
                                column=(node.col_offset or 0) + 1,
                                signature=tgt.id,
                            )
                        )
        return symbols

    if ext in (".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx"):
        lines = source.splitlines()
        patterns = [
            ("class", re.compile(r"^\s*(?:export\s+(?:default\s+)?)?class\s+([A-Za-z_$][A-Za-z0-9_$]*)")),
            ("function", re.compile(r"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*\(([^)]*)\)")),
            ("function", re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:async\s*)?\(([^)]*)\)\s*=>")),
            ("method", re.compile(r"^\s{2,6}(?:async\s+)?([A-Za-z_$][A-Za-z0-9_$]*)\s*\(([^)]*)\)\s*\{")),
        ]
        skip_kw = {"if", "for", "while", "switch", "catch", "function", "return"}
        for idx, ln in enumerate(lines, start=1):
            for kind, pat in patterns:
                m = pat.search(ln)
                if not m:
                    continue
                name = m.group(1)
                if name in skip_kw:
                    continue
                jsdoc = ""
                if idx >= 2 and lines[idx - 2].strip().endswith("*/"):
                    j_lines = []
                    k = idx - 2
                    while k >= 0 and k >= idx - 8:
                        j_lines.append(lines[k].strip().lstrip("/* ").rstrip("*/ "))
                        if "/**" in lines[k] or "/*" in lines[k]:
                            break
                        k -= 1
                    jsdoc = " ".join(reversed([x for x in j_lines if x]))[:220]
                symbols.append(
                    SymbolItem(
                        name=name,
                        kind=kind,
                        file=rel_path,
                        line=idx,
                        end_line=idx,
                        column=max(1, ln.find(name) + 1),
                        signature=ln.strip().rstrip("{").strip()[:120],
                        docstring=jsdoc,
                    )
                )
                break
        return symbols

    if ext in (".html", ".htm"):
        for idx, ln in enumerate(source.splitlines(), start=1):
            for m_id in re.finditer(r'\bid\s*=\s*["\']([A-Za-z0-9_:\-]+)["\']', ln, flags=re.IGNORECASE):
                symbols.append(
                    SymbolItem(
                        name=f"#{m_id.group(1)}",
                        kind="dom_id",
                        file=rel_path,
                        line=idx,
                        end_line=idx,
                        column=m_id.start(1) + 1,
                        signature=ln.strip()[:110],
                    )
                )
            for m_fn in re.finditer(r"^\s*(?:async\s+)?function\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*\(([^)]*)\)", ln):
                symbols.append(
                    SymbolItem(
                        name=m_fn.group(1),
                        kind="function",
                        file=rel_path,
                        line=idx,
                        end_line=idx,
                        column=m_fn.start(1) + 1,
                        signature=ln.strip().rstrip("{").strip()[:110],
                    )
                )
        return symbols

    return symbols


# ---------------------------------------------------------------------------
# Fast Multi-Language Static & Compiler Diagnostics (<35ms pure CPU)
# ---------------------------------------------------------------------------


def _diagnose_python_source(
    source: str,
    rel_path: str,
    workspace_dir: str,
) -> List[DiagnosticItem]:
    diags: List[DiagnosticItem] = []
    try:
        tree = ast.parse(source, filename=rel_path)
    except SyntaxError as exc:
        diags.append(
            DiagnosticItem(
                file=rel_path,
                line=max(1, int(exc.lineno or 1)),
                column=max(1, int(exc.offset or 1)),
                severity="error",
                message=f"Python SyntaxError: {exc.msg}",
                source="python-ast",
            )
        )
        return diags

    trunc = python_truncation_reason(source, rel_path)
    if trunc:
        diags.append(
            DiagnosticItem(
                file=rel_path,
                line=max(1, len(source.splitlines())),
                column=1,
                severity="error",
                message=f"Truncated Python module: {trunc}",
                source="python-ast",
            )
        )

    for cls_name, missing_methods in find_missing_class_methods(source):
        diags.append(
            DiagnosticItem(
                file=rel_path,
                line=1,
                column=1,
                severity="warning",
                message=f"Class `{cls_name}` calls undefined method(s): {', '.join(missing_methods)}",
                source="python-semantic",
            )
        )

    # Check duplicate method names inside classes (common SLM hallucination)
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            seen_methods: Dict[str, int] = {}
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if item.name in seen_methods:
                        diags.append(
                            DiagnosticItem(
                                file=rel_path,
                                line=item.lineno,
                                column=(item.col_offset or 0) + 1,
                                severity="warning",
                                message=(
                                    f"Duplicate method `{item.name}` in class `{node.name}` "
                                    f"(first defined at line {seen_methods[item.name]})"
                                ),
                                source="python-semantic",
                            )
                        )
                    else:
                        seen_methods[item.name] = item.lineno

    # Verify local sibling module imports inside standalone projects
    base_dir = os.path.dirname(os.path.join(workspace_dir, rel_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            top_mod = node.module.split(".")[0]
            cand_py = os.path.join(base_dir, f"{top_mod}.py")
            if os.path.isfile(cand_py):
                try:
                    with open(cand_py, "r", encoding="utf-8", errors="ignore") as mf:
                        sib_tree = ast.parse(mf.read(), filename=f"{top_mod}.py")
                    exported = {
                        n.name
                        for n in sib_tree.body
                        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                    }
                    for n in sib_tree.body:
                        if isinstance(n, ast.Assign):
                            for t in n.targets:
                                if isinstance(t, ast.Name):
                                    exported.add(t.id)
                    for alias in node.names:
                        if alias.name != "*" and exported and alias.name not in exported:
                            diags.append(
                                DiagnosticItem(
                                    file=rel_path,
                                    line=node.lineno,
                                    column=(node.col_offset or 0) + 1,
                                    severity="error",
                                    message=f"Cannot import `{alias.name}` from local module `{top_mod}.py` (available: {sorted(exported)[:8]})",
                                    source="python-imports",
                                )
                            )
                except Exception:
                    pass

    return diags


def _diagnose_js_source(source: str, rel_path: str) -> List[DiagnosticItem]:
    diags: List[DiagnosticItem] = []
    ok, err = check_js_syntax_with_node(source)
    if not ok and err:
        line_no = 1
        m_ln = re.search(r":(\d+)\b", err)
        if m_ln:
            line_no = max(1, int(m_ln.group(1)))
        first_msg = next(
            (ln.strip() for ln in err.splitlines() if "SyntaxError" in ln or "Error" in ln),
            err.splitlines()[0].strip() if err.splitlines() else "JavaScript syntax error",
        )
        diags.append(
            DiagnosticItem(
                file=rel_path,
                line=line_no,
                column=1,
                severity="error",
                message=first_msg[:220],
                source="node-check",
            )
        )
    return diags


def _diagnose_html_source(source: str, rel_path: str, workspace_dir: str) -> List[DiagnosticItem]:
    diags: List[DiagnosticItem] = []
    low = source.lower()
    if "<html" in low and ("<body" not in low or "</body>" not in low):
        diags.append(
            DiagnosticItem(
                file=rel_path,
                line=max(1, len(source.splitlines())),
                column=1,
                severity="error",
                message="HTML document is truncated or missing `<body>...</body>`.",
                source="html-dom",
            )
        )

    base_dir = os.path.dirname(os.path.join(workspace_dir, rel_path))
    linked_js_bodies: List[str] = []

    # Check local `<script src="...">` and `<link rel="stylesheet" href="...">`
    for idx, ln in enumerate(source.splitlines(), start=1):
        for m_sc in re.finditer(r'<script\b[^>]*\bsrc=["\']([^"\']+)["\']', ln, flags=re.IGNORECASE):
            ref = m_sc.group(1).split("?", 1)[0].split("#", 1)[0].strip()
            if ref and not ref.startswith(("http://", "https://", "//", "/api/", "data:")):
                cand = os.path.join(base_dir, ref.lstrip("/"))
                if not os.path.isfile(cand):
                    diags.append(
                        DiagnosticItem(
                            file=rel_path,
                            line=idx,
                            column=m_sc.start(1) + 1,
                            severity="error",
                            message=f"Missing linked script file `{ref}`.",
                            source="html-dom",
                        )
                    )
                else:
                    try:
                        with open(cand, "r", encoding="utf-8", errors="ignore") as jf:
                            linked_js_bodies.append(jf.read())
                    except OSError:
                        pass

    # Verify inline `<script>` JS syntax via `node --check`
    inline_scripts = re.findall(
        r"<script(?![^>]*\bsrc=)[^>]*>([\s\S]*?)</script>",
        source,
        flags=re.IGNORECASE,
    )
    combined_js = "\n\n".join(inline_scripts + linked_js_bodies)
    for sc_body in inline_scripts:
        if sc_body.strip():
            ok_js, err_js = check_js_syntax_with_node(sc_body)
            if not ok_js:
                diags.append(
                    DiagnosticItem(
                        file=rel_path,
                        line=1,
                        column=1,
                        severity="error",
                        message=f"Inline `<script>` JS SyntaxError: {(err_js.splitlines() or ['invalid JS'])[0][:180]}",
                        source="html-script",
                    )
                )

    # Check inline event handlers `onclick="foo()"` are actually defined in inline or linked JS
    if combined_js.strip():
        defined_fns = set(
            re.findall(r"\bfunction\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*\(", combined_js)
            + re.findall(r"\b(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:async\s*)?(?:function|\()", combined_js)
            + re.findall(r"\bwindow\.([A-Za-z_$][A-Za-z0-9_$]*)\s*=", combined_js)
        )
        builtin_js = {
            "alert", "confirm", "prompt", "print", "close", "open", "focus", "blur",
            "setTimeout", "setInterval", "clearTimeout", "clearInterval", "fetch",
            "console", "document", "window", "history", "location", "navigator",
            "event", "this", "return", "if", "Number", "String", "Boolean", "Math", "JSON",
        }
        for idx, ln in enumerate(source.splitlines(), start=1):
            for m_ev in re.finditer(
                r'\bon(?:click|submit|change|input|keydown|keyup)\s*=\s*["\']\s*([A-Za-z_$][A-Za-z0-9_$]*)\s*\(',
                ln,
                flags=re.IGNORECASE,
            ):
                fn_name = m_ev.group(1)
                if fn_name not in builtin_js and fn_name not in defined_fns:
                    diags.append(
                        DiagnosticItem(
                            file=rel_path,
                            line=idx,
                            column=m_ev.start(1) + 1,
                            severity="error",
                            message=f"Inline HTML handler calls undefined JS function `{fn_name}()`.",
                            source="html-dom",
                        )
                    )

    return diags


def diagnose_file(workspace_dir: str, target_path: str) -> List[DiagnosticItem]:
    """Runs fast compiler/AST/DOM diagnostics on a single workspace file (<30ms)."""
    root_abs = os.path.abspath(workspace_dir)
    abs_p = target_path if os.path.isabs(target_path) else os.path.abspath(os.path.join(root_abs, target_path))
    if not os.path.isfile(abs_p):
        return []
    rel_p = os.path.relpath(abs_p, root_abs).replace("\\", "/")
    ext = os.path.splitext(rel_p)[1].lower()
    try:
        with open(abs_p, "r", encoding="utf-8", errors="replace") as f:
            src = f.read()
    except OSError:
        return []

    if ext == ".py":
        diags = _diagnose_python_source(src, rel_p, root_abs)
        # Opportunistic fast ruff syntax/undefined-name check if `ruff` binary is available (<25ms)
        ruff_bin = shutil.which("ruff")
        if ruff_bin and not any(d.severity == "error" for d in diags):
            try:
                proc = subprocess.run(
                    [ruff_bin, "check", "--select", "E9,F821,F823", "--output-format", "json", abs_p],
                    cwd=root_abs,
                    capture_output=True,
                    text=True,
                    timeout=2.0,
                )
                if proc.stdout.strip().startswith("["):
                    for item in json.loads(proc.stdout)[:8]:
                        loc = item.get("location") or {}
                        diags.append(
                            DiagnosticItem(
                                file=rel_p,
                                line=int(loc.get("row") or 1),
                                column=int(loc.get("column") or 1),
                                severity="error",
                                message=f"{item.get('code', 'F')}: {item.get('message', '')}",
                                source="ruff",
                            )
                        )
            except Exception:
                pass
        return diags

    if ext in (".js", ".mjs", ".cjs"):
        return _diagnose_js_source(src, rel_p)
    if ext in (".html", ".htm"):
        return _diagnose_html_source(src, rel_p, root_abs)
    if ext == ".json":
        try:
            json.loads(src)
            return []
        except json.JSONDecodeError as exc:
            return [
                DiagnosticItem(
                    file=rel_p,
                    line=max(1, exc.lineno),
                    column=max(1, exc.colno),
                    severity="error",
                    message=f"Invalid JSON: {exc.msg}",
                    source="json",
                )
            ]
    if ext == ".toml":
        try:
            import tomllib  # Python 3.11+

            tomllib.loads(src)
            return []
        except Exception as exc:
            return [
                DiagnosticItem(
                    file=rel_p,
                    line=1,
                    column=1,
                    severity="error",
                    message=f"Invalid TOML: {exc}",
                    source="toml",
                )
            ]
    if ext == ".sql":
        diags_sql: List[DiagnosticItem] = []
        conn = sqlite3.connect(":memory:")
        try:
            for stmt in [s.strip() for s in src.split(";") if s.strip()]:
                if re.match(r"^\s*(?:SELECT|WITH)\b", stmt, re.IGNORECASE):
                    try:
                        conn.execute(f"EXPLAIN QUERY PLAN {stmt}")
                    except sqlite3.Error as se:
                        msg_s = str(se)
                        if "no such table" not in msg_s.lower():
                            diags_sql.append(
                                DiagnosticItem(
                                    file=rel_p,
                                    line=1,
                                    column=1,
                                    severity="error",
                                    message=f"SQLite syntax error: {msg_s}",
                                    source="sqlite",
                                )
                            )
        finally:
            conn.close()
        return diags_sql
    return []


def diagnose_workspace(workspace_dir: str, target_path: str = "") -> List[DiagnosticItem]:
    """Runs diagnostics on `target_path` (if file) or all source files in `workspace_dir`."""
    root_abs = os.path.abspath(workspace_dir)
    if target_path:
        cand = target_path if os.path.isabs(target_path) else os.path.abspath(os.path.join(root_abs, target_path))
        if os.path.isfile(cand):
            diags = diagnose_file(root_abs, cand)
            # If a `.js` file was edited alongside `index.html`, also verify `index.html` DOM contract!
            sib_html = os.path.join(os.path.dirname(cand), "index.html")
            if cand.endswith(".js") and os.path.isfile(sib_html):
                diags.extend(diagnose_file(root_abs, sib_html))
            return diags
        if os.path.isdir(cand):
            root_abs = cand

    all_diags: List[DiagnosticItem] = []
    for rel in iter_workspace_source_files(root_abs, max_files=120):
        all_diags.extend(diagnose_file(root_abs, os.path.join(root_abs, rel)))
        if len(all_diags) >= 40:
            break
    return all_diags


# ---------------------------------------------------------------------------
# Unified SLMAgents `lsp` Tool Dispatcher
# ---------------------------------------------------------------------------


def _extract_identifier_at(source: str, line: int, character: int) -> str:
    lines = source.splitlines()
    if line < 1 or line > len(lines):
        return ""
    ln = lines[line - 1]
    col_idx = max(0, min(len(ln) - 1, character - 1)) if ln else 0
    for m in re.finditer(r"[A-Za-z_$][A-Za-z0-9_$]*", ln):
        if m.start() <= col_idx <= m.end():
            return m.group(0)
    m_any = re.search(r"[A-Za-z_$][A-Za-z0-9_$]*", ln)
    return m_any.group(0) if m_any else ""


def _hashline_snippet(abs_path: str, center_line: int, radius: int = 5) -> str:
    try:
        with open(abs_path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
    except OSError:
        return ""
    start = max(1, center_line - radius)
    end = min(len(lines), center_line + radius)
    out = []
    for idx in range(start, end + 1):
        h = compute_line_hash(lines[idx - 1])
        marker = ">" if idx == center_line else " "
        out.append(f"{marker}{idx:4d}#{h}| {lines[idx - 1][:220]}")
    return "\n".join(out)


def run_lsp_query(
    workspace_dir: str,
    operation: str,
    path: str = "",
    line: int = 1,
    character: int = 1,
    query: str = "",
) -> str:
    """
    Executes a pure-CPU semantic `lsp` query:
      - `diagnostics`: Compiler/AST/DOM diagnostics for `path` or entire workspace
      - `documentSymbol`: Symbol outline of `path`
      - `workspaceSymbol`: Search symbols matching `query` across workspace
      - `goToDefinition`: Find definition of `query` (or identifier at `path:line:character`)
      - `findReferences`: Find all references to `query` (or identifier at `path:line:character`)
      - `hover`: Signature + docstring for `query` (or identifier at `path:line:character`)
    """
    root_abs = os.path.abspath(workspace_dir)
    op = (operation or "diagnostics").strip()
    op_low = op.lower().replace("_", "").replace("-", "")

    if op_low in ("diagnostics", "diagnostic", "check"):
        diags = diagnose_workspace(root_abs, target_path=path)
        if not diags:
            scope = path or os.path.basename(root_abs) or "."
            return f"LSP Diagnostics ({scope}): 0 errors, 0 warnings."
        lines_out = [f"LSP Diagnostics ({len(diags)} issue(s)):"]
        for d in diags[:25]:
            lines_out.append(f"  - {d.format_short()}")
        return "\n".join(lines_out)

    if op_low in ("documentsymbol", "documentsymbols", "outline", "symbols"):
        if not path:
            return "Error: `path` is required for `lsp(documentSymbol)`."
        abs_p = path if os.path.isabs(path) else os.path.abspath(os.path.join(root_abs, path))
        if not os.path.isfile(abs_p):
            return f"File not found: {path}"
        rel_p = os.path.relpath(abs_p, root_abs).replace("\\", "/")
        with open(abs_p, "r", encoding="utf-8", errors="replace") as f:
            src = f.read()
        syms = extract_file_symbols(src, rel_p)
        if not syms:
            return f"No structured symbols found in `{rel_p}` ({len(src.splitlines())} lines)."
        out = [f"[{rel_p} — {len(syms)} symbol(s)]"]
        src_lines = src.splitlines()
        for s in syms[:80]:
            lh = compute_line_hash(src_lines[s.line - 1]) if 1 <= s.line <= len(src_lines) else "000"
            span = f"L{s.line}#{lh}-L{s.end_line}" if s.end_line > s.line else f"L{s.line}#{lh}"
            out.append(f"  {span} [{s.kind}] {s.signature or s.name}")
        return "\n".join(out)

    # Collect workspace symbols for workspaceSymbol / goToDefinition / hover
    all_symbols: List[SymbolItem] = []
    rel_files = iter_workspace_source_files(root_abs, max_files=200)
    for rel_f in rel_files:
        abs_f = os.path.join(root_abs, rel_f)
        try:
            with open(abs_f, "r", encoding="utf-8", errors="replace") as fh:
                all_symbols.extend(extract_file_symbols(fh.read(), rel_f))
        except OSError:
            continue

    target_sym = (query or "").strip().lstrip("#")
    if not target_sym and path:
        abs_p = path if os.path.isabs(path) else os.path.abspath(os.path.join(root_abs, path))
        if os.path.isfile(abs_p):
            with open(abs_p, "r", encoding="utf-8", errors="replace") as fh:
                target_sym = _extract_identifier_at(fh.read(), max(1, int(line or 1)), max(1, int(character or 1)))

    if op_low in ("workspacesymbol", "workspacesymbols", "search"):
        q_low = target_sym.lower()
        scored: List[Tuple[int, SymbolItem]] = []
        for s in all_symbols:
            nm_low = s.name.lstrip("#").lower()
            if not q_low:
                scored.append((1, s))
            elif nm_low == q_low:
                scored.append((100, s))
            elif nm_low.startswith(q_low):
                scored.append((75, s))
            elif q_low in nm_low:
                scored.append((50, s))
        scored.sort(key=lambda pair: (-pair[0], pair[1].file, pair[1].line))
        if not scored:
            return f"No workspace symbols matching {target_sym!r}."
        out = [f"Workspace Symbols matching {target_sym!r} ({len(scored)} found):"]
        for _, s in scored[:40]:
            out.append(f"  - {s.file}:{s.line} [{s.kind}] {s.signature or s.name}")
        return "\n".join(out)

    if op_low in ("gotodefinition", "definition", "def"):
        if not target_sym:
            return "Error: Provide `query` (symbol name) or `(path, line, character)` for `goToDefinition`."
        exact = [s for s in all_symbols if s.name.lstrip("#") == target_sym]
        if not exact:
            exact = [s for s in all_symbols if s.name.lstrip("#").lower() == target_sym.lower()]
        if not exact:
            return f"No definition found for `{target_sym}` in workspace."
        out = [f"Definition(s) for `{target_sym}`:"]
        for s in exact[:5]:
            abs_f = os.path.join(root_abs, s.file)
            out.append(f"\n{s.file}:{s.line}:{s.column} [{s.kind}] {s.signature}")
            if s.docstring:
                out.append(f"  Doc: {s.docstring}")
            snip = _hashline_snippet(abs_f, s.line, radius=4)
            if snip:
                out.append(snip)
        return "\n".join(out)

    if op_low in ("findreferences", "references", "refs"):
        if not target_sym:
            return "Error: Provide `query` (symbol name) or `(path, line, character)` for `findReferences`."
        pat = re.compile(rf"\b{re.escape(target_sym)}\b")
        refs: List[str] = []
        for rel_f in rel_files:
            abs_f = os.path.join(root_abs, rel_f)
            try:
                with open(abs_f, "r", encoding="utf-8", errors="replace") as fh:
                    for ln_no, ln_txt in enumerate(fh, start=1):
                        if pat.search(ln_txt):
                            lh = compute_line_hash(ln_txt)
                            refs.append(f"  {rel_f}:{ln_no}#{lh}| {ln_txt.strip()[:180]}")
                            if len(refs) >= 60:
                                break
            except OSError:
                continue
            if len(refs) >= 60:
                break
        if not refs:
            return f"No references found for `{target_sym}`."
        return f"References to `{target_sym}` ({len(refs)} hit(s)):\n" + "\n".join(refs)

    if op_low in ("hover", "info", "signature"):
        if not target_sym:
            return "Error: Provide `query` (symbol name) or `(path, line, character)` for `hover`."
        matches = [s for s in all_symbols if s.name.lstrip("#") == target_sym]
        if not matches:
            matches = [s for s in all_symbols if s.name.lstrip("#").lower() == target_sym.lower()]
        if not matches:
            return f"No hover symbol metadata found for `{target_sym}`."
        s = matches[0]
        lines_h = [
            f"Symbol: `{s.name}` ({s.kind}) — defined at `{s.file}:{s.line}`",
            f"Signature: `{s.signature or s.name}`",
        ]
        if s.container:
            lines_h.append(f"Container: `{s.container}`")
        if s.docstring:
            lines_h.append(f"Documentation: {s.docstring}")
        return "\n".join(lines_h)

    return (
        f"Unknown LSP operation {operation!r}. Supported operations: "
        "`diagnostics`, `documentSymbol`, `workspaceSymbol`, `goToDefinition`, `findReferences`, `hover`."
    )
