"""
SLMAgents Model-Aware Surgical Coding Tools (`slm_harness/coding/tools.py`).

Solves small/medium CPU SLM editing reliability and latency by eliminating whole-file rewrites:
  - `read`: Hashline content-hash-tagged line reader (`  42#a7f| def foo():`) with binary guard.
  - `edit`: 3-tier surgical editor supporting Hashline range replacement (`start_line` + `start_hash`),
    indentation-preserving `old_string -> new_string` block replacement, and unique fuzzy anchor matching,
    with automatic `<30ms` post-edit LSP/compiler diagnostics.
  - `multiedit`: Atomic transactional multi-hunk / multi-file editor (all-or-nothing rollback on conflict).
  - `apply_patch`: Multi-dialect patch applier (`*** Begin Patch` V4A format, `git diff` unified hunks,
    and `<<<<<<< SEARCH / ======= / >>>>>>> REPLACE` blocks) with fuzzy context alignment.
  - `write`: Governed file writer with automatic post-write LSP diagnostics & ShadowSnapshotVFS backup.
  - `glob` & `grep`: Sub-15ms mtime-sorted workspace file globbing & `rg`/regex content search.
  - `lsp`: Semantic code intelligence (`diagnostics`, `documentSymbol`, `workspaceSymbol`,
    `goToDefinition`, `findReferences`, `hover`).
  - `bash`: `.venv`-aware governed command & test runner.
"""

from __future__ import annotations

import difflib
import fnmatch
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..config import get_config
from ..governance.http_security import (
    is_code_execution_allowed,
    is_public_demo_mode,
    is_shell_execution_allowed,
    validate_safe_external_http_url,
)
from ..governance.policy import RiskLevel, WorkspaceJail, classify_shell_command_risk
from ..kernel.checkpoints import get_shadow_vfs
from ..kernel.events import EventType, get_event_bus
from ..memory.blackboard import get_blackboard
from ..orchestrator.skills import get_skill_registry
from ..tools.registry import ToolExecutionContext, ToolRegistry, ToolSpec
from ..verifiers.code_healer import apply_whitespace_tolerant_replace
from .lsp import DiagnosticItem, compute_line_hash, diagnose_workspace, run_lsp_query

_SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    "models",
    "dist",
    "build",
}

_HASHLINE_PREFIX_RE = re.compile(
    r"^\s*>?\s*(?:\d{1,6}(?:#[0-9a-fA-F]{3,4})?|#[0-9a-fA-F]{3,4})\s*\|\s?(.*)$"
)
_EXPLICIT_HASH_TAG_RE = re.compile(r"^\s*>?\s*(?:\d{1,6})?#[0-9a-fA-F]{3,4}\s*\|")


@dataclass
class EditOutcome:
    ok: bool
    path: str
    rel_path: str
    match_mode: str = ""
    added: int = 0
    removed: int = 0
    diff_text: str = ""
    diagnostics: List[DiagnosticItem] = field(default_factory=list)
    message: str = ""


def strip_hashline_prefixes(snippet: str) -> str:
    """
    If a CPU SLM copied `  42#a7f| code` or `#a7f| code` prefixes from `read` output into
    `old_string`, `new_string`, or `write(content)`, strips the prefixes losslessly while preserving indentation!
    """
    if not snippet:
        return snippet
    lines = snippet.splitlines()
    non_empty = [ln for ln in lines if ln.strip()]
    if not non_empty:
        return snippet
    has_explicit_hash = any(_EXPLICIT_HASH_TAG_RE.match(ln) for ln in non_empty)
    all_numbered = all(_HASHLINE_PREFIX_RE.match(ln) for ln in non_empty)
    if has_explicit_hash or all_numbered:
        cleaned = []
        for ln in lines:
            m = _HASHLINE_PREFIX_RE.match(ln) if (all_numbered or _EXPLICIT_HASH_TAG_RE.match(ln)) else None
            cleaned.append(m.group(1) if m else ln)
        return "\n".join(cleaned)
    return snippet


def is_binary_file(abs_path: str) -> bool:
    try:
        with open(abs_path, "rb") as f:
            chunk = f.read(4096)
        return b"\x00" in chunk
    except OSError:
        return False


def format_hashline_slice(
    text: str,
    rel_path: str,
    offset: int = 1,
    limit: int = 160,
) -> str:
    """Formats a slice of `text` with line numbers and 3-char blake2s Hashline anchors."""
    lines = text.splitlines()
    total = len(lines)
    if total == 0:
        return f"[{rel_path} — empty file (0 lines)]"
    start = max(1, min(total, int(offset or 1)))
    lim = max(1, min(400, int(limit or 160)))
    end = min(total, start + lim - 1)
    out = [f"[{rel_path} lines {start}-{end} of {total}]"]
    for idx in range(start, end + 1):
        raw_ln = lines[idx - 1]
        h = compute_line_hash(raw_ln)
        disp = raw_ln if len(raw_ln) <= 420 else (raw_ln[:420] + " ...[truncated]")
        out.append(f"{idx:4d}#{h}| {disp}")
    if end < total:
        out.append(f"... ({total - end} more lines — call `read(path={rel_path!r}, offset={end + 1})` to continue)")
    return "\n".join(out)


def compute_unified_diff_stats(old_text: str, new_text: str, rel_path: str) -> Tuple[str, int, int]:
    diff_lines = list(
        difflib.unified_diff(
            old_text.splitlines(),
            new_text.splitlines(),
            fromfile=f"a/{rel_path}",
            tofile=f"b/{rel_path}",
            n=2,
            lineterm="",
        )
    )
    added = sum(1 for ln in diff_lines if ln.startswith("+") and not ln.startswith("+++"))
    removed = sum(1 for ln in diff_lines if ln.startswith("-") and not ln.startswith("---"))
    return "\n".join(diff_lines[:100]), added, removed


def _reindent_replacement(matched_old_lines: Sequence[str], needle_lines: Sequence[str], repl_text: str) -> str:
    """Adjusts base indentation of `repl_text` when `needle_lines` matched at a different indentation column."""
    if not matched_old_lines or not needle_lines or not repl_text:
        return repl_text
    first_actual = next((ln for ln in matched_old_lines if ln.strip()), "")
    first_needle = next((ln for ln in needle_lines if ln.strip()), "")
    if not first_actual or not first_needle:
        return repl_text
    actual_indent = len(first_actual) - len(first_actual.lstrip(" "))
    needle_indent = len(first_needle) - len(first_needle.lstrip(" "))
    delta = actual_indent - needle_indent
    if delta == 0:
        return repl_text
    adjusted: List[str] = []
    for r_ln in repl_text.splitlines():
        if not r_ln.strip():
            adjusted.append("")
        elif delta > 0:
            adjusted.append((" " * delta) + r_ln)
        else:
            trim = min(-delta, len(r_ln) - len(r_ln.lstrip(" ")))
            adjusted.append(r_ln[trim:])
    return "\n".join(adjusted)


def _apply_edit_in_memory(
    old_text: str,
    rel_path: str,
    *,
    old_string: Optional[str] = None,
    new_string: str = "",
    start_line: Optional[int] = None,
    end_line: Optional[int] = None,
    start_hash: str = "",
    end_hash: str = "",
    replace_all: bool = False,
) -> Tuple[Optional[str], str, str]:
    """
    Applies a single surgical edit in memory using SLMAgents' 3-tier anchor strategy.
    Returns `(updated_text_or_None, match_mode, error_hint)`.
    """
    clean_new = strip_hashline_prefixes(new_string if new_string is not None else "")
    clean_old = strip_hashline_prefixes(old_string) if old_string is not None else ""
    had_trailing_nl = old_text.endswith("\n") or not old_text
    src_lines = old_text.splitlines()

    # --- Tier 1: Hashline Range Anchor (`start_line` + optional `start_hash` / `end_line` / `end_hash`) ---
    if start_line is not None and not clean_old:
        s_ln = int(start_line)
        e_ln = int(end_line if end_line is not None else s_ln)
        if s_ln < 1 or s_ln > max(1, len(src_lines)) or e_ln < s_ln or e_ln > max(1, len(src_lines)):
            ctx_slice = format_hashline_slice(old_text, rel_path, offset=max(1, min(len(src_lines), s_ln - 5)), limit=15)
            return None, "out_of_range", f"Line range {s_ln}..{e_ln} is out of bounds for `{rel_path}` ({len(src_lines)} lines).\n{ctx_slice}"

        if start_hash:
            actual_sh = compute_line_hash(src_lines[s_ln - 1])
            if actual_sh.lower() != start_hash.strip().lstrip("#").lower():
                ctx_slice = format_hashline_slice(old_text, rel_path, offset=max(1, s_ln - 4), limit=12)
                return (
                    None,
                    "stale_hash",
                    f"Hashline mismatch at `{rel_path}` line {s_ln}: expected `#{start_hash.strip().lstrip('#')}`, "
                    f"found `#{actual_sh}` (file changed or wrong line number). Fresh slice:\n{ctx_slice}",
                )
        if end_hash and e_ln <= len(src_lines):
            actual_eh = compute_line_hash(src_lines[e_ln - 1])
            if actual_eh.lower() != end_hash.strip().lstrip("#").lower():
                ctx_slice = format_hashline_slice(old_text, rel_path, offset=max(1, e_ln - 4), limit=12)
                return (
                    None,
                    "stale_hash",
                    f"Hashline mismatch at `{rel_path}` end line {e_ln}: expected `#{end_hash.strip().lstrip('#')}`, "
                    f"found `#{actual_eh}`. Fresh slice:\n{ctx_slice}",
                )

        new_lines = clean_new.splitlines() if clean_new != "" else []
        updated_lines = src_lines[: s_ln - 1] + new_lines + src_lines[e_ln:]
        joined = "\n".join(updated_lines) + ("\n" if had_trailing_nl and updated_lines else "")
        return joined, "hashline", ""

    if not clean_old:
        if not old_text.strip() and clean_new:
            return clean_new.rstrip("\n") + "\n", "create_empty", ""
        return None, "empty_old_string", "Provide non-empty `old_string` (or `start_line` + `start_hash`) to edit an existing file."

    # --- Tier 2a: Exact substring match ---
    occ = old_text.count(clean_old)
    if occ == 1 or (occ > 1 and replace_all):
        updated = old_text.replace(clean_old, clean_new) if replace_all else old_text.replace(clean_old, clean_new, 1)
        return updated, ("exact_all" if replace_all and occ > 1 else "exact"), ""
    if occ > 1 and not replace_all:
        # Disambiguate with `start_line` if provided!
        if start_line is not None:
            target_idx = max(1, int(start_line)) - 1
            needle_lines = clean_old.splitlines()
            n_len = len(needle_lines)
            best_pos: Optional[int] = None
            best_dist = 10**9
            search_from = 0
            while True:
                pos = old_text.find(clean_old, search_from)
                if pos == -1:
                    break
                ln_idx = old_text[:pos].count("\n")
                if abs(ln_idx - target_idx) < best_dist:
                    best_dist = abs(ln_idx - target_idx)
                    best_pos = pos
                search_from = pos + 1
            if best_pos is not None and best_dist <= max(15, n_len * 2):
                updated = old_text[:best_pos] + clean_new + old_text[best_pos + len(clean_old) :]
                return updated, "exact_line_anchored", ""

        hit_lines = []
        pos = 0
        while len(hit_lines) < 5:
            idx = old_text.find(clean_old, pos)
            if idx == -1:
                break
            hit_lines.append(f"L{old_text[:idx].count(chr(10)) + 1}")
            pos = idx + 1
        return (
            None,
            "ambiguous_multiple",
            f"`old_string` matched {occ} locations in `{rel_path}` ({', '.join(hit_lines)}). "
            "Include 2-3 surrounding context lines, pass `start_line`, or set `replace_all=true`.",
        )

    # --- Tier 2b: Whitespace / Indentation-Normalized Line-Block Match ---
    needle_lines = clean_old.splitlines()
    needle_stripped = [ln.strip() for ln in needle_lines]
    src_stripped = [ln.strip() for ln in src_lines]
    n_len = len(needle_stripped)
    if n_len > 0:
        block_hits = [
            i for i in range(len(src_lines) - n_len + 1)
            if src_stripped[i : i + n_len] == needle_stripped
        ]
        if len(block_hits) == 1:
            i0 = block_hits[0]
            reindented = _reindent_replacement(src_lines[i0 : i0 + n_len], needle_lines, clean_new)
            new_lns = reindented.splitlines() if reindented != "" else []
            updated_lines = src_lines[:i0] + new_lns + src_lines[i0 + n_len :]
            joined = "\n".join(updated_lines) + ("\n" if had_trailing_nl and updated_lines else "")
            return joined, "indentation_normalized", ""

    # Fallback to `code_healer.apply_whitespace_tolerant_replace` (handles blank-line drift)
    ws_updated, ws_mode = apply_whitespace_tolerant_replace(old_text, clean_old, clean_new)
    if ws_updated is not None:
        return ws_updated, ws_mode, ""

    # --- Tier 3: Unique High-Confidence Fuzzy Block Match (`>= 0.88` SequenceMatcher ratio) ---
    if 1 <= n_len <= 40 and len(src_lines) <= 1200:
        needle_norm = "\n".join(ln.strip() for ln in needle_lines if ln.strip())
        if len(needle_norm) >= 16:
            candidates: List[Tuple[float, int]] = []
            for i in range(len(src_lines) - n_len + 1):
                win_norm = "\n".join(ln.strip() for ln in src_lines[i : i + n_len] if ln.strip())
                if not win_norm:
                    continue
                # Quick length ratio pre-filter for speed on CPU
                if abs(len(win_norm) - len(needle_norm)) > max(24, int(len(needle_norm) * 0.30)):
                    continue
                ratio = difflib.SequenceMatcher(None, needle_norm, win_norm).ratio()
                if ratio >= 0.88:
                    candidates.append((ratio, i))
            candidates.sort(key=lambda x: -x[0])
            if candidates:
                top_ratio, top_idx = candidates[0]
                # Reject if there is a near-tie at a non-overlapping position
                ambiguous = any(
                    abs(idx2 - top_idx) >= max(1, n_len) and (top_ratio - r2) < 0.04
                    for r2, idx2 in candidates[1:5]
                )
                if not ambiguous:
                    reindented = _reindent_replacement(src_lines[top_idx : top_idx + n_len], needle_lines, clean_new)
                    new_lns = reindented.splitlines() if reindented != "" else []
                    updated_lines = src_lines[:top_idx] + new_lns + src_lines[top_idx + n_len :]
                    joined = "\n".join(updated_lines) + ("\n" if had_trailing_nl and updated_lines else "")
                    return joined, f"fuzzy_anchor({top_ratio:.2f})", ""

    # Build actionable closest-line hint with Hashline anchors so model succeeds immediately on retry!
    anchor_probe = next((ln.strip() for ln in needle_lines if len(ln.strip()) >= 6), "")
    hint = ""
    if anchor_probe:
        probe_tok = anchor_probe[:28].lower()
        near_idxs = [
            idx for idx, ln in enumerate(src_lines, start=1)
            if probe_tok in ln.lower()
        ]
        if near_idxs:
            hint = "\nClosest region in file:\n" + format_hashline_slice(
                old_text, rel_path, offset=max(1, near_idxs[0] - 3), limit=max(12, n_len + 6)
            )
    return (
        None,
        "not_found",
        f"`old_string` not found in `{rel_path}`. Call `read(path={rel_path!r})` first or use `start_line` + `start_hash`.{hint}",
    )


def apply_surgical_edit(
    workspace_dir: str,
    path: str,
    *,
    old_string: Optional[str] = None,
    new_string: str = "",
    start_line: Optional[int] = None,
    end_line: Optional[int] = None,
    start_hash: str = "",
    end_hash: str = "",
    replace_all: bool = False,
    session_id: str = "default",
    run_id: str = "edit_run",
) -> EditOutcome:
    """Applies a governed surgical edit to `path` inside `workspace_dir`, snapshots VFS, and runs instant LSP diagnostics."""
    jail = WorkspaceJail(workspace_dir)
    target_abs = jail.resolve_path(path, for_write=True, operation="edit")
    rel_p = os.path.relpath(target_abs, jail.workspace_real).replace("\\", "/")

    if not os.path.isfile(target_abs):
        # If old_string is empty and new_string has content, treat as new file creation seamlessly
        if not (old_string or "").strip() and new_string:
            get_shadow_vfs().record_before_write(session_id, run_id, target_abs)
            os.makedirs(os.path.dirname(target_abs), exist_ok=True)
            body = strip_hashline_prefixes(new_string).rstrip("\n") + "\n"
            with open(target_abs, "w", encoding="utf-8") as wf:
                wf.write(body)
            diff_txt, added, removed = compute_unified_diff_stats("", body, rel_p)
            diags = diagnose_workspace(jail.workspace_real, target_path=target_abs)
            return EditOutcome(
                ok=True,
                path=target_abs,
                rel_path=rel_p,
                match_mode="created_file",
                added=added,
                removed=removed,
                diff_text=diff_txt,
                diagnostics=diags,
                message=_format_edit_message(rel_p, "created_file", added, removed, diff_txt, diags),
            )
        return EditOutcome(
            ok=False,
            path=target_abs,
            rel_path=rel_p,
            message=f"File does not exist: `{rel_p}`. Use `write` to create a new file.",
        )

    with open(target_abs, "r", encoding="utf-8", errors="replace") as rf:
        old_text = rf.read()

    updated, mode, err_hint = _apply_edit_in_memory(
        old_text,
        rel_p,
        old_string=old_string,
        new_string=new_string,
        start_line=start_line,
        end_line=end_line,
        start_hash=start_hash,
        end_hash=end_hash,
        replace_all=replace_all,
    )
    if updated is None:
        return EditOutcome(ok=False, path=target_abs, rel_path=rel_p, match_mode=mode, message=err_hint)

    get_shadow_vfs().record_before_write(session_id, run_id, target_abs)
    with open(target_abs, "w", encoding="utf-8") as wf:
        wf.write(updated)
    fmt_note = auto_format_touched_file(jail.workspace_real, target_abs)
    if fmt_note:
        with open(target_abs, "r", encoding="utf-8", errors="replace") as rf2:
            updated = rf2.read()

    diff_txt, added, removed = compute_unified_diff_stats(old_text, updated, rel_p)
    diags = diagnose_workspace(jail.workspace_real, target_path=target_abs)
    return EditOutcome(
        ok=True,
        path=target_abs,
        rel_path=rel_p,
        match_mode=mode + (f"+{fmt_note}" if fmt_note else ""),
        added=added,
        removed=removed,
        diff_text=diff_txt,
        diagnostics=diags,
        message=_format_edit_message(rel_p, mode + (f"+{fmt_note}" if fmt_note else ""), added, removed, diff_txt, diags),
    )


def _format_edit_message(
    rel_p: str,
    mode: str,
    added: int,
    removed: int,
    diff_txt: str,
    diags: Sequence[DiagnosticItem],
) -> str:
    header = f"Edited `{rel_p}` (+{added} / -{removed} lines, anchor={mode})."
    diag_part = (
        "\nLSP Diagnostics: 0 errors."
        if not diags
        else ("\nLSP Diagnostics (fix before finishing):\n" + "\n".join(f"  - {d.format_short()}" for d in diags[:10]))
    )
    diff_part = f"\n```diff\n{diff_txt}\n```" if diff_txt else ""
    return f"{header}{diag_part}{diff_part}"


def apply_multiedit(
    workspace_dir: str,
    edits: Sequence[Dict[str, Any]],
    default_path: str = "",
    session_id: str = "default",
    run_id: str = "multiedit_run",
) -> Tuple[bool, str, List[str]]:
    """
    Atomically applies a sequence of edits across one or multiple files.
    Validates EVERY edit in memory first; if any edit fails, zero files are modified on disk!
    """
    if not edits:
        return False, "No edits provided to `multiedit`.", []

    jail = WorkspaceJail(workspace_dir)
    staged_originals: Dict[str, str] = {}
    staged_buffers: Dict[str, str] = {}
    rel_map: Dict[str, str] = {}

    # Group & sort purely line-anchored edits on the same file descending by `start_line`
    indexed_edits = list(enumerate(edits))

    def _sort_key(item: Tuple[int, Dict[str, Any]]) -> Tuple[int, int]:
        idx, ed = item
        if ed.get("start_line") is not None and not ed.get("old_string") and not ed.get("target"):
            return (0, -int(ed["start_line"]))
        return (1, idx)

    ordered = [ed for _, ed in sorted(indexed_edits, key=_sort_key)]

    for idx, ed in enumerate(ordered, start=1):
        if not isinstance(ed, dict):
            return False, f"Edit #{idx} must be a JSON object.", []
        raw_p = str(ed.get("path") or ed.get("file_path") or default_path or "").strip()
        if not raw_p:
            return False, f"Edit #{idx} is missing `path`.", []
        abs_p = jail.resolve_path(raw_p, for_write=True, operation="edit")
        rel_p = os.path.relpath(abs_p, jail.workspace_real).replace("\\", "/")
        rel_map[abs_p] = rel_p

        if abs_p not in staged_buffers:
            if os.path.isfile(abs_p):
                with open(abs_p, "r", encoding="utf-8", errors="replace") as rf:
                    orig = rf.read()
            else:
                orig = ""
            staged_originals[abs_p] = orig
            staged_buffers[abs_p] = orig

        old_s = ed.get("old_string") if "old_string" in ed else ed.get("target")
        new_s = ed.get("new_string") if "new_string" in ed else ed.get("replacement", "")
        updated, mode, err_hint = _apply_edit_in_memory(
            staged_buffers[abs_p],
            rel_p,
            old_string=str(old_s) if old_s is not None else None,
            new_string=str(new_s or ""),
            start_line=int(ed["start_line"]) if ed.get("start_line") is not None else None,
            end_line=int(ed["end_line"]) if ed.get("end_line") is not None else None,
            start_hash=str(ed.get("start_hash") or ""),
            end_hash=str(ed.get("end_hash") or ""),
            replace_all=bool(ed.get("replace_all")),
        )
        if updated is None:
            return False, f"Atomic `multiedit` aborted at hunk #{idx} (`{rel_p}`, {mode}): {err_hint}", []
        staged_buffers[abs_p] = updated

    # Commit all staged buffers atomically with pre-write VFS snapshots
    touched_rels: List[str] = []
    summaries: List[str] = []
    all_diags: List[DiagnosticItem] = []

    for abs_p, final_txt in staged_buffers.items():
        orig_txt = staged_originals[abs_p]
        if final_txt == orig_txt and os.path.isfile(abs_p):
            continue
        get_shadow_vfs().record_before_write(session_id, run_id, abs_p)
        os.makedirs(os.path.dirname(abs_p), exist_ok=True)
        with open(abs_p, "w", encoding="utf-8") as wf:
            wf.write(final_txt)
        rel_p = rel_map[abs_p]
        touched_rels.append(rel_p)
        diff_txt, added, removed = compute_unified_diff_stats(orig_txt, final_txt, rel_p)
        summaries.append(f"- `{rel_p}` (+{added} / -{removed} lines)\n```diff\n{diff_txt}\n```")
        all_diags.extend(diagnose_workspace(jail.workspace_real, target_path=abs_p))

    diag_summary = (
        "LSP Diagnostics: 0 errors across all edited files."
        if not all_diags
        else ("LSP Diagnostics:\n" + "\n".join(f"  - {d.format_short()}" for d in all_diags[:12]))
    )
    msg = (
        f"Applied atomic `multiedit` across {len(touched_rels)} file(s) ({len(edits)} hunk(s)).\n"
        f"{diag_summary}\n" + "\n".join(summaries)
    )
    return True, msg, touched_rels


# ---------------------------------------------------------------------------
# Multi-Dialect `apply_patch` Engine (Structured Patch + Unified Diff + SEARCH/REPLACE)
# ---------------------------------------------------------------------------


def _apply_hunk_lines_fuzzy(src_lines: List[str], hunk_lines: List[str]) -> Optional[List[str]]:
    """Applies a `@@` patch hunk (` ` context, `-` remove, `+` add) with exact + whitespace-tolerant locator."""
    old_block: List[str] = []
    new_block: List[str] = []
    for hl in hunk_lines:
        if hl.startswith("\\ No newline"):
            continue
        if hl.startswith("+"):
            new_block.append(hl[1:])
        elif hl.startswith("-"):
            old_block.append(hl[1:])
        elif hl.startswith(" "):
            old_block.append(hl[1:])
            new_block.append(hl[1:])
        else:
            old_block.append(hl)
            new_block.append(hl)

    if not old_block:
        return src_lines + new_block

    n = len(old_block)
    # 1. Exact block match
    for i in range(len(src_lines) - n + 1):
        if src_lines[i : i + n] == old_block:
            return src_lines[:i] + new_block + src_lines[i + n :]

    # 2. Stripped whitespace-tolerant block match
    old_strip = [x.strip() for x in old_block]
    src_strip = [x.strip() for x in src_lines]
    hits = [i for i in range(len(src_lines) - n + 1) if src_strip[i : i + n] == old_strip]
    if len(hits) == 1:
        i0 = hits[0]
        reindented = _reindent_replacement(src_lines[i0 : i0 + n], old_block, "\n".join(new_block)).splitlines()
        return src_lines[:i0] + reindented + src_lines[i0 + n :]

    return None


def apply_unified_patch(
    workspace_dir: str,
    patch_text: str,
    default_path: str = "",
    session_id: str = "default",
    run_id: str = "patch_run",
) -> Tuple[bool, str, List[str]]:
    """
    Applies patches in ANY of the 3 formats open-weights coding models emit:
      1. Structured File Patch (`*** Begin Patch`, `*** Add File:`, `*** Update File:`, `*** Delete File:`)
      2. Standard Git Unified Diff (`--- a/path`, `+++ b/path`, `@@ ... @@`)
      3. `<<<<<<< SEARCH ... ======= ... >>>>>>> REPLACE` (with optional `===PATCH: path===` header)
    """
    raw = (patch_text or "").strip()
    if not raw:
        return False, "Empty patch text.", []

    # Strip outer markdown ```diff / ```patch fences if wrapped
    if raw.startswith("```"):
        fenced = re.findall(r"```[A-Za-z0-9_+\-]*\s*\n([\s\S]*?)```", raw)
        if fenced:
            raw = max(fenced, key=len).strip()

    jail = WorkspaceJail(workspace_dir)
    touched: List[str] = []

    # Dialect 3: `<<<<<<< SEARCH` / `=======` / `>>>>>>> REPLACE`
    if "<<<<<<< SEARCH" in raw and ">>>>>>> REPLACE" in raw:
        edits_batch: List[Dict[str, Any]] = []
        cur_file = default_path
        pos = 0
        header_re = re.compile(r"===\s*(?:PATCH|FILE)\s*:\s*([^\n=]+?)\s*===", re.IGNORECASE)
        sr_re = re.compile(r"<{5,9}\s*SEARCH\s*\n([\s\S]*?)\n={5,9}\s*\n([\s\S]*?)\n>{5,9}\s*REPLACE")
        tokens: List[Tuple[int, str, Any]] = []
        for hm in header_re.finditer(raw):
            tokens.append((hm.start(), "hdr", hm.group(1).strip()))
        for sm in sr_re.finditer(raw):
            tokens.append((sm.start(), "sr", (sm.group(1), sm.group(2))))
        tokens.sort(key=lambda t: t[0])
        for _, kind, payload in tokens:
            if kind == "hdr":
                cur_file = payload
            elif kind == "sr":
                if not cur_file:
                    return False, "SEARCH/REPLACE patch is missing target file path.", []
                edits_batch.append({"path": cur_file, "old_string": payload[0], "new_string": payload[1]})
        return apply_multiedit(workspace_dir, edits_batch, default_path=default_path, session_id=session_id, run_id=run_id)

    # Dialect 1: Structured `*** Begin Patch` (`*** Add File:`, `*** Update File:`, `*** Delete File:`)
    if "*** Update File:" in raw or "*** Add File:" in raw or "*** Delete File:" in raw:
        lines = raw.splitlines()
        i = 0
        staged_writes: Dict[str, Optional[str]] = {}
        originals: Dict[str, str] = {}
        rels: Dict[str, str] = {}

        while i < len(lines):
            ln = lines[i]
            if ln.startswith(("*** Begin Patch", "*** End Patch")):
                i += 1
                continue
            if ln.startswith("*** Add File:"):
                rel_p = ln.split(":", 1)[1].strip()
                abs_p = jail.resolve_path(rel_p, for_write=True, operation="create")
                i += 1
                body_lns: List[str] = []
                while i < len(lines) and not lines[i].startswith("*** "):
                    body_lns.append(lines[i][1:] if lines[i].startswith("+") else lines[i])
                    i += 1
                originals[abs_p] = ""
                staged_writes[abs_p] = "\n".join(body_lns).rstrip("\n") + "\n"
                rels[abs_p] = os.path.relpath(abs_p, jail.workspace_real).replace("\\", "/")
                continue
            if ln.startswith("*** Delete File:"):
                rel_p = ln.split(":", 1)[1].strip()
                abs_p = jail.resolve_path(rel_p, for_write=True, operation="delete")
                originals[abs_p] = ""
                staged_writes[abs_p] = None
                rels[abs_p] = os.path.relpath(abs_p, jail.workspace_real).replace("\\", "/")
                i += 1
                continue
            if ln.startswith("*** Update File:"):
                rel_p = ln.split(":", 1)[1].strip()
                abs_p = jail.resolve_path(rel_p, for_write=True, operation="edit")
                if not os.path.isfile(abs_p):
                    return False, f"Cannot update missing file `{rel_p}` in patch.", []
                if abs_p not in originals:
                    with open(abs_p, "r", encoding="utf-8", errors="replace") as rf:
                        originals[abs_p] = rf.read()
                cur_lines = (staged_writes.get(abs_p) or originals[abs_p]).splitlines()
                i += 1
                if i < len(lines) and lines[i].startswith("*** Move to:"):
                    i += 1
                hunks: List[List[str]] = []
                cur_hunk: List[str] = []
                while i < len(lines) and not lines[i].startswith("*** "):
                    if lines[i].startswith("@@"):
                        if cur_hunk:
                            hunks.append(cur_hunk)
                            cur_hunk = []
                    else:
                        cur_hunk.append(lines[i])
                    i += 1
                if cur_hunk:
                    hunks.append(cur_hunk)
                for h_idx, hk in enumerate(hunks, start=1):
                    applied = _apply_hunk_lines_fuzzy(cur_lines, hk)
                    if applied is None:
                        return False, f"Patch hunk #{h_idx} failed to match context in `{rel_p}`. Read fresh lines with `read`.", []
                    cur_lines = applied
                staged_writes[abs_p] = "\n".join(cur_lines).rstrip("\n") + "\n"
                rels[abs_p] = os.path.relpath(abs_p, jail.workspace_real).replace("\\", "/")
                continue
            i += 1

        if not staged_writes:
            return False, "No file operations found inside `*** Begin Patch` block.", []

        all_diags: List[DiagnosticItem] = []
        diff_blocks: List[str] = []
        for abs_p, body in staged_writes.items():
            get_shadow_vfs().record_before_write(session_id, run_id, abs_p)
            rel_p = rels[abs_p]
            touched.append(rel_p)
            if body is None:
                if os.path.isfile(abs_p):
                    os.remove(abs_p)
                diff_blocks.append(f"- Deleted `{rel_p}`")
            else:
                os.makedirs(os.path.dirname(abs_p), exist_ok=True)
                with open(abs_p, "w", encoding="utf-8") as wf:
                    wf.write(body)
                d_txt, add_c, rem_c = compute_unified_diff_stats(originals.get(abs_p, ""), body, rel_p)
                diff_blocks.append(f"- `{rel_p}` (+{add_c} / -{rem_c} lines)\n```diff\n{d_txt}\n```")
                all_diags.extend(diagnose_workspace(jail.workspace_real, target_path=abs_p))

        diag_hdr = (
            "LSP Diagnostics: 0 errors."
            if not all_diags
            else ("LSP Diagnostics:\n" + "\n".join(f"  - {d.format_short()}" for d in all_diags[:12]))
        )
        return True, f"Applied patch across {len(touched)} file(s).\n{diag_hdr}\n" + "\n".join(diff_blocks), touched

    # Dialect 2: Standard Unified Diff (`--- a/file`, `+++ b/file`, `@@ ... @@`)
    if "@@" in raw and ("+++" in raw or default_path):
        lines = raw.splitlines()
        cur_target = default_path
        file_hunks: Dict[str, List[List[str]]] = {}
        cur_hk: List[str] = []
        for ln in lines:
            if ln.startswith("--- "):
                continue
            if ln.startswith("+++ "):
                if cur_hk and cur_target:
                    file_hunks.setdefault(cur_target, []).append(cur_hk)
                    cur_hk = []
                cand_p = ln[4:].strip().split("\t")[0]
                if cand_p.startswith(("a/", "b/")):
                    cand_p = cand_p[2:]
                cur_target = cand_p
                continue
            if ln.startswith("@@"):
                if cur_hk and cur_target:
                    file_hunks.setdefault(cur_target, []).append(cur_hk)
                    cur_hk = []
                continue
            if cur_target and (ln.startswith(("+", "-", " ")) or not ln):
                cur_hk.append(ln if ln else " ")
        if cur_hk and cur_target:
            file_hunks.setdefault(cur_target, []).append(cur_hk)

        if not file_hunks:
            return False, "Could not parse unified diff hunks. Use `edit` or `*** Begin Patch` format.", []

        staged_u: Dict[str, str] = {}
        orig_u: Dict[str, str] = {}
        rel_u: Dict[str, str] = {}
        for f_rel, hlist in file_hunks.items():
            abs_p = jail.resolve_path(f_rel, for_write=True, operation="edit")
            orig_txt = ""
            if os.path.isfile(abs_p):
                with open(abs_p, "r", encoding="utf-8", errors="replace") as rf:
                    orig_txt = rf.read()
            cur_lns = orig_txt.splitlines()
            for h_idx, hk in enumerate(hlist, start=1):
                applied = _apply_hunk_lines_fuzzy(cur_lns, hk)
                if applied is None:
                    return False, f"Unified diff hunk #{h_idx} failed to match `{f_rel}`.", []
                cur_lns = applied
            orig_u[abs_p] = orig_txt
            staged_u[abs_p] = "\n".join(cur_lns).rstrip("\n") + "\n"
            rel_u[abs_p] = os.path.relpath(abs_p, jail.workspace_real).replace("\\", "/")

        all_diags_u: List[DiagnosticItem] = []
        blocks_u: List[str] = []
        for abs_p, body in staged_u.items():
            get_shadow_vfs().record_before_write(session_id, run_id, abs_p)
            os.makedirs(os.path.dirname(abs_p), exist_ok=True)
            with open(abs_p, "w", encoding="utf-8") as wf:
                wf.write(body)
            rp = rel_u[abs_p]
            touched.append(rp)
            d_txt, add_c, rem_c = compute_unified_diff_stats(orig_u[abs_p], body, rp)
            blocks_u.append(f"- `{rp}` (+{add_c} / -{rem_c} lines)\n```diff\n{d_txt}\n```")
            all_diags_u.extend(diagnose_workspace(jail.workspace_real, target_path=abs_p))

        diag_hdr = (
            "LSP Diagnostics: 0 errors."
            if not all_diags_u
            else ("LSP Diagnostics:\n" + "\n".join(f"  - {d.format_short()}" for d in all_diags_u[:12]))
        )
        return True, f"Applied unified diff across {len(touched)} file(s).\n{diag_hdr}\n" + "\n".join(blocks_u), touched

    return False, "Unrecognized patch format. Use `*** Begin Patch` / `*** Update File: <path>` / `@@` hunks, or call `edit`.", []


def auto_format_touched_file(workspace_dir: str, abs_path: str) -> str:
    """
    SLMAgents Post-Edit Auto-Formatter Hook: runs local project formatters (`ruff format`,
    `biome format`, `prettier`, `gofmt`) when project config or `SLM_AUTO_FORMAT=1` is present.
    Returns the formatter name used, or `""` if skipped.
    """
    if not abs_path or not os.path.isfile(abs_path):
        return ""
    force_fmt = os.environ.get("SLM_AUTO_FORMAT") == "1"
    root = os.path.abspath(workspace_dir) if workspace_dir else os.path.dirname(abs_path)
    ext = os.path.splitext(abs_path)[1].lower()

    try:
        if ext == ".py":
            has_ruff_cfg = force_fmt or any(
                os.path.isfile(os.path.join(root, cf)) for cf in ("ruff.toml", ".ruff.toml")
            )
            if not has_ruff_cfg and os.path.isfile(os.path.join(root, "pyproject.toml")):
                with open(os.path.join(root, "pyproject.toml"), "r", encoding="utf-8", errors="ignore") as pf:
                    has_ruff_cfg = "[tool.ruff" in pf.read()
            ruff_bin = shutil.which("ruff")
            if has_ruff_cfg and ruff_bin:
                proc = subprocess.run([ruff_bin, "format", "--quiet", abs_path], cwd=root, capture_output=True, timeout=2.5)
                if proc.returncode == 0:
                    return "ruff-format"

        elif ext in (".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".json", ".css", ".html"):
            if os.path.isfile(os.path.join(root, "biome.json")) and shutil.which("biome"):
                proc = subprocess.run(["biome", "format", "--write", abs_path], cwd=root, capture_output=True, timeout=2.5)
                if proc.returncode == 0:
                    return "biome"
            has_prettier = force_fmt or any(
                os.path.isfile(os.path.join(root, cf))
                for cf in (".prettierrc", ".prettierrc.json", ".prettierrc.js", "prettier.config.js")
            )
            if has_prettier and shutil.which("prettier"):
                proc = subprocess.run(["prettier", "--write", "--log-level", "silent", abs_path], cwd=root, capture_output=True, timeout=3.0)
                if proc.returncode == 0:
                    return "prettier"

        elif ext == ".go" and shutil.which("gofmt"):
            proc = subprocess.run(["gofmt", "-w", abs_path], cwd=root, capture_output=True, timeout=2.0)
            if proc.returncode == 0:
                return "gofmt"
    except Exception:
        return ""
    return ""


# ---------------------------------------------------------------------------
# Fast `glob`, `grep`, and `.venv`-Aware `bash` Primitives
# ---------------------------------------------------------------------------


def run_glob_search(workspace_dir: str, pattern: str = "*", sub_path: str = ".", limit: int = 120) -> str:
    jail = WorkspaceJail(workspace_dir)
    target_dir = jail.resolve_path(sub_path or ".", for_write=False)
    if not os.path.isdir(target_dir):
        return f"Directory does not exist: {sub_path}"

    pat = (pattern or "*").strip()
    matches: List[Tuple[float, str]] = []
    for root, dirs, files in os.walk(target_dir):
        dirs[:] = [d for d in sorted(dirs) if d not in _SKIP_DIRS and not d.startswith(".slm_")]
        for fn in files:
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, jail.workspace_real).replace("\\", "/")
            if fnmatch.fnmatch(fn, pat) or fnmatch.fnmatch(rel, pat) or (pat.startswith("**/") and fnmatch.fnmatch(fn, pat[3:])):
                try:
                    mtime = os.path.getmtime(full)
                except OSError:
                    mtime = 0.0
                matches.append((mtime, rel))

    matches.sort(key=lambda pair: (-pair[0], pair[1]))
    if not matches:
        return f"No files matched glob {pat!r}."
    rels = [r for _, r in matches[:limit]]
    suffix = f"\n... ({len(matches) - limit} more files)" if len(matches) > limit else ""
    return "\n".join(rels) + suffix


def run_grep_search(
    workspace_dir: str,
    pattern: str,
    sub_path: str = ".",
    include: str = "",
    limit: int = 60,
) -> str:
    pat_raw = (pattern or "").strip()
    if not pat_raw:
        return "Empty `pattern` passed to `grep`."
    jail = WorkspaceJail(workspace_dir)
    target = jail.resolve_path(sub_path or ".", for_write=False)

    # Fast path via `rg` (ripgrep) if installed
    rg_bin = shutil.which("rg")
    if rg_bin and os.path.exists(target):
        cmd = [
            rg_bin,
            "--line-number",
            "--no-heading",
            "--color=never",
            "--smart-case",
            "--max-columns=200",
            "-g", "!.git",
            "-g", "!.venv",
            "-g", "!node_modules",
            "-g", "!__pycache__",
        ]
        if include:
            cmd.extend(["-g", include])
        cmd.extend([pat_raw, target])
        try:
            proc = subprocess.run(cmd, cwd=jail.workspace_real, capture_output=True, text=True, timeout=3.0)
            if proc.returncode in (0, 1):
                raw_lines = [ln for ln in (proc.stdout or "").splitlines() if ln.strip()]
                if not raw_lines:
                    return f"No matches found for {pat_raw!r}."
                formatted: List[str] = []
                for ln in raw_lines[:limit]:
                    # Normalize absolute path prefix to workspace-relative path
                    if ln.startswith(jail.workspace_real + os.sep):
                        ln = ln[len(jail.workspace_real) + 1 :]
                    formatted.append(ln)
                tail = f"\n... ({len(raw_lines) - limit} more matches)" if len(raw_lines) > limit else ""
                return "\n".join(formatted) + tail
        except Exception:
            pass

    # Pure-Python regex fallback
    try:
        rx = re.compile(pat_raw, re.IGNORECASE)
    except re.error:
        rx = re.compile(re.escape(pat_raw), re.IGNORECASE)

    files_to_scan: List[str] = []
    if os.path.isfile(target):
        files_to_scan.append(target)
    elif os.path.isdir(target):
        for root, dirs, files in os.walk(target):
            dirs[:] = [d for d in sorted(dirs) if d not in _SKIP_DIRS]
            for fn in sorted(files):
                if include and not fnmatch.fnmatch(fn, include):
                    continue
                full = os.path.join(root, fn)
                if not is_binary_file(full):
                    files_to_scan.append(full)

    hits: List[str] = []
    for fp in files_to_scan:
        try:
            if os.path.getsize(fp) > 500_000:
                continue
            rel = os.path.relpath(fp, jail.workspace_real).replace("\\", "/")
            with open(fp, "r", encoding="utf-8", errors="ignore") as rf:
                for ln_no, line in enumerate(rf, start=1):
                    if rx.search(line):
                        lh = compute_line_hash(line)
                        hits.append(f"{rel}:{ln_no}#{lh}: {line.strip()[:180]}")
                        if len(hits) >= limit:
                            return "\n".join(hits) + f"\n... (capped at {limit} matches)"
        except OSError:
            continue
    return "\n".join(hits) if hits else f"No matches found for {pat_raw!r}."


def run_governed_bash(
    workspace_dir: str,
    command: str,
    timeout_ms: int = 20000,
    read_only: bool = False,
) -> Tuple[bool, str]:
    """Executes a `.venv`-aware shell command inside `workspace_dir` with risk governance."""
    cmd = (command or "").strip()
    if not cmd:
        return False, "Empty command."
    if not is_shell_execution_allowed() or not is_code_execution_allowed():
        return False, "Shell execution is disabled on public hosted demo mode (`SLM_PUBLIC_DEMO=1`)."

    risk = classify_shell_command_risk(cmd)
    if int(risk) >= int(RiskLevel.L4_SYSTEM_OR_NET) and re.search(
        r"\b(?:rm\s+-rf\s+[/~*]|mkfs|dd\s+if=|shutdown|reboot)\b", cmd, re.IGNORECASE
    ):
        return False, f"Blocked destructive shell command by safety policy: `{cmd[:120]}`"
    if read_only and risk >= RiskLevel.L3_WORKSPACE_MUTATE:
        return False, f"Plan/Read-Only mode denies mutating shell command: `{cmd[:120]}`"

    cwd_abs = os.path.abspath(workspace_dir) if workspace_dir and os.path.isdir(workspace_dir) else os.getcwd()
    env = dict(os.environ)
    # Automatically prepend project `.venv/bin` (or engine `.venv/bin`) so `pytest` / `python` / `pip` hit the right venv!
    venv_bins: List[str] = []
    proj_venv_bin = os.path.join(cwd_abs, ".venv", "bin")
    if os.path.isdir(proj_venv_bin):
        venv_bins.append(proj_venv_bin)
        env["VIRTUAL_ENV"] = os.path.join(cwd_abs, ".venv")
    if venv_bins:
        env["PATH"] = os.pathsep.join(venv_bins + [env.get("PATH", "")])

    timeout_s = max(1.0, min(60.0, float(timeout_ms or 20000) / 1000.0))
    try:
        proc = subprocess.run(
            cmd,
            shell=True,
            cwd=cwd_abs,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        out = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
        trimmed = out if len(out) <= 4500 else (out[:2200] + "\n...[truncated]...\n" + out[-2000:])
        ok = proc.returncode == 0
        status_hdr = f"[exit_code={proc.returncode}]"
        return ok, f"{status_hdr}\n{trimmed}".strip()
    except subprocess.TimeoutExpired as exc:
        partial = ((exc.stdout or "") if isinstance(exc.stdout, str) else "")[:1500]
        return False, f"[timeout after {timeout_s:.1f}s] Command did not exit (do not run blocking servers without backgrounding).\n{partial}".strip()
    except Exception as exc:
        return False, f"Shell execution error: {exc}"


# ---------------------------------------------------------------------------
# Register SLMAgents Surgical Coding Toolset into `ToolRegistry`
# ---------------------------------------------------------------------------


def register_coding_tools(
    registry: ToolRegistry,
    task_runner_fn: Optional[Callable[[Dict[str, Any], ToolExecutionContext], str]] = None,
) -> None:
    """Registers SLMAgents' core coding tools (`read`, `edit`, `multiedit`, `apply_patch`, `write`, `glob`, `grep`, `lsp`, `bash`, `task`)."""

    def _ws(ctx: ToolExecutionContext) -> str:
        return (getattr(ctx, "workspace_dir", "") or "").strip() or os.getcwd()

    # 1. `read` (Hashline slice reader)
    def _oc_read(args: Dict[str, Any], ctx: ToolExecutionContext) -> str:
        jail = WorkspaceJail(_ws(ctx))
        raw_p = str(args.get("path") or args.get("file_path") or "").strip()
        target = jail.resolve_path(raw_p, for_write=False)
        if os.path.isdir(target):
            return run_glob_search(_ws(ctx), pattern="*", sub_path=raw_p)
        if not os.path.isfile(target):
            raise FileNotFoundError(f"File not found: `{raw_p}`. Call `glob` to locate the exact path.")
        if is_binary_file(target):
            sz = os.path.getsize(target)
            return f"[{raw_p} — binary file ({sz:,} bytes), skipped text decode]"
        offset = int(args.get("offset") or args.get("start_line") or 1)
        if args.get("end_line") and not args.get("limit"):
            limit = max(1, int(args["end_line"]) - offset + 1)
        else:
            limit = int(args.get("limit") or 160)
        with open(target, "r", encoding="utf-8", errors="replace") as rf:
            text = rf.read()
        rel_p = os.path.relpath(target, jail.workspace_real).replace("\\", "/")
        return format_hashline_slice(text, rel_p, offset=offset, limit=limit)

    registry.register(
        ToolSpec(
            name="read",
            description="Read file lines with `LINE#HASH|` anchors (`offset`, `limit`).",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
                "required": ["path"],
            },
            risk_level=RiskLevel.L1_WORKSPACE_READ,
            handler=_oc_read,
            tags=["read", "file", "code", "view", "inspect", "hashline"],
        )
    )

    # 2. `edit` (Hashline + surgical block editor + auto LSP diagnostics)
    def _oc_edit(args: Dict[str, Any], ctx: ToolExecutionContext) -> str:
        res = apply_surgical_edit(
            _ws(ctx),
            str(args.get("path") or args.get("file_path") or ""),
            old_string=args.get("old_string") if "old_string" in args else args.get("target"),
            new_string=str(args.get("new_string") if "new_string" in args else args.get("replacement", "")),
            start_line=int(args["start_line"]) if args.get("start_line") is not None else None,
            end_line=int(args["end_line"]) if args.get("end_line") is not None else None,
            start_hash=str(args.get("start_hash") or ""),
            end_hash=str(args.get("end_hash") or ""),
            replace_all=bool(args.get("replace_all")),
            session_id=ctx.session_id,
            run_id=ctx.run_id,
        )
        if not res.ok:
            raise ValueError(res.message)
        return res.message

    registry.register(
        ToolSpec(
            name="edit",
            description="Surgically edit a file via `old_string`+`new_string` OR Hashline `start_line`+`start_hash`+`end_line`+`new_string`; auto-runs LSP diagnostics.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                    "start_hash": {"type": "string"},
                    "end_hash": {"type": "string"},
                    "replace_all": {"type": "boolean"},
                },
                "required": ["path", "new_string"],
            },
            risk_level=RiskLevel.L3_WORKSPACE_MUTATE,
            handler=_oc_edit,
            mutates_path_arg="path",
            tags=["edit", "patch", "modify", "refactor", "fix", "hashline"],
        )
    )

    # 3. `multiedit` (Transactional multi-hunk / multi-file editor)
    def _oc_multiedit(args: Dict[str, Any], ctx: ToolExecutionContext) -> str:
        raw_edits = args.get("edits")
        if not isinstance(raw_edits, list):
            raise ValueError("`edits` must be a list of edit objects.")
        ok, msg, _ = apply_multiedit(
            _ws(ctx),
            raw_edits,
            default_path=str(args.get("path") or ""),
            session_id=ctx.session_id,
            run_id=ctx.run_id,
        )
        if not ok:
            raise ValueError(msg)
        return msg

    registry.register(
        ToolSpec(
            name="multiedit",
            description="Atomically apply multiple surgical edits to one or more files (all-or-nothing rollback on conflict).",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "edits": {"type": "array"},
                },
                "required": ["edits"],
            },
            risk_level=RiskLevel.L3_WORKSPACE_MUTATE,
            handler=_oc_multiedit,
            tags=["multiedit", "batch", "edit", "refactor"],
        )
    )

    # 4. `apply_patch` (V4A / unified diff / SEARCH-REPLACE patch applier)
    def _oc_apply_patch(args: Dict[str, Any], ctx: ToolExecutionContext) -> str:
        patch_txt = str(args.get("patch") or args.get("patch_text") or args.get("diff") or "")
        ok, msg, _ = apply_unified_patch(
            _ws(ctx),
            patch_txt,
            default_path=str(args.get("path") or ""),
            session_id=ctx.session_id,
            run_id=ctx.run_id,
        )
        if not ok:
            raise ValueError(msg)
        return msg

    registry.register(
        ToolSpec(
            name="apply_patch",
            description="Apply a unified diff or `*** Begin Patch` / `*** Update File:` multi-file patch; auto-runs LSP diagnostics.",
            parameters={
                "type": "object",
                "properties": {
                    "patch": {"type": "string"},
                    "path": {"type": "string"},
                },
                "required": ["patch"],
            },
            risk_level=RiskLevel.L3_WORKSPACE_MUTATE,
            handler=_oc_apply_patch,
            tags=["patch", "diff", "edit", "update"],
        )
    )

    # 5. `write` (Create/overwrite file + auto LSP diagnostics)
    def _oc_write(args: Dict[str, Any], ctx: ToolExecutionContext) -> str:
        jail = WorkspaceJail(_ws(ctx))
        raw_p = str(args.get("path") or args.get("file_path") or "").strip()
        target = jail.resolve_path(raw_p, for_write=True, operation="create")
        rel_p = os.path.relpath(target, jail.workspace_real).replace("\\", "/")
        old_txt = ""
        if os.path.isfile(target):
            with open(target, "r", encoding="utf-8", errors="replace") as rf:
                old_txt = rf.read()
        get_shadow_vfs().record_before_write(ctx.session_id, ctx.run_id, target)
        content = strip_hashline_prefixes(str(args.get("content") or ""))
        if content and not content.endswith("\n"):
            content += "\n"
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w", encoding="utf-8") as wf:
            wf.write(content)
        fmt_used = auto_format_touched_file(jail.workspace_real, target)
        if fmt_used:
            with open(target, "r", encoding="utf-8", errors="replace") as rf2:
                content = rf2.read()
        diff_txt, added, removed = compute_unified_diff_stats(old_txt, content, rel_p)
        diags = diagnose_workspace(jail.workspace_real, target_path=target)
        diag_str = (
            "LSP Diagnostics: 0 errors."
            if not diags
            else ("LSP Diagnostics (fix before finishing):\n" + "\n".join(f"  - {d.format_short()}" for d in diags[:10]))
        )
        fmt_tag = f" [formatted:{fmt_used}]" if fmt_used else ""
        return f"Wrote `{rel_p}` ({len(content)} chars, +{added} / -{removed} lines){fmt_tag}.\n{diag_str}"

    registry.register(
        ToolSpec(
            name="write",
            description="Create a new file or overwrite a file completely; auto-runs LSP diagnostics.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
            risk_level=RiskLevel.L3_WORKSPACE_MUTATE,
            handler=_oc_write,
            mutates_path_arg="path",
            tags=["write", "create", "file", "save"],
        )
    )

    # 6. `glob`
    def _oc_glob(args: Dict[str, Any], ctx: ToolExecutionContext) -> str:
        return run_glob_search(
            _ws(ctx),
            pattern=str(args.get("pattern") or "*"),
            sub_path=str(args.get("path") or "."),
        )

    registry.register(
        ToolSpec(
            name="glob",
            description="Find workspace files by glob pattern (e.g. `*.py`, `**/*.js`), sorted by modification time.",
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                },
            },
            risk_level=RiskLevel.L1_WORKSPACE_READ,
            handler=_oc_glob,
            tags=["glob", "list", "files", "find", "directory"],
        )
    )

    # 7. `grep`
    def _oc_grep(args: Dict[str, Any], ctx: ToolExecutionContext) -> str:
        return run_grep_search(
            _ws(ctx),
            pattern=str(args.get("pattern") or args.get("query") or ""),
            sub_path=str(args.get("path") or "."),
            include=str(args.get("include") or ""),
        )

    registry.register(
        ToolSpec(
            name="grep",
            description="Search file contents with regex (`pattern`, optional `path` and `include` glob like `*.py`).",
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                    "include": {"type": "string"},
                },
                "required": ["pattern"],
            },
            risk_level=RiskLevel.L1_WORKSPACE_READ,
            handler=_oc_grep,
            tags=["grep", "search", "regex", "find", "codebase"],
        )
    )

    # 8. `lsp`
    def _oc_lsp(args: Dict[str, Any], ctx: ToolExecutionContext) -> str:
        return run_lsp_query(
            _ws(ctx),
            operation=str(args.get("operation") or "diagnostics"),
            path=str(args.get("path") or args.get("file_path") or ""),
            line=int(args.get("line") or 1),
            character=int(args.get("character") or 1),
            query=str(args.get("query") or args.get("symbol") or ""),
        )

    registry.register(
        ToolSpec(
            name="lsp",
            description=(
                "Semantic code intelligence (`operation`: `diagnostics` | `documentSymbol` | "
                "`workspaceSymbol` | `goToDefinition` | `findReferences` | `hover`)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "operation": {"type": "string"},
                    "path": {"type": "string"},
                    "line": {"type": "integer"},
                    "character": {"type": "integer"},
                    "query": {"type": "string"},
                },
                "required": ["operation"],
            },
            risk_level=RiskLevel.L1_WORKSPACE_READ,
            handler=_oc_lsp,
            tags=["lsp", "symbols", "definition", "references", "diagnostics", "hover"],
        )
    )

    # 9. `bash`
    def _oc_bash(args: Dict[str, Any], ctx: ToolExecutionContext) -> str:
        ok, out = run_governed_bash(
            _ws(ctx),
            command=str(args.get("command") or ""),
            timeout_ms=int(args.get("timeout_ms") or 20000),
            read_only=bool(ctx.read_only),
        )
        if not ok and out.startswith(("Blocked", "Plan/Read-Only", "Shell execution is disabled")):
            raise PermissionError(out)
        return out

    registry.register(
        ToolSpec(
            name="bash",
            description="Run a shell command or test suite (`pytest`, `python -m unittest`, `node --test`) inside workspace `.venv`.",
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout_ms": {"type": "integer"},
                },
                "required": ["command"],
            },
            risk_level=RiskLevel.L2_SANDBOX_COMPUTE,
            handler=_oc_bash,
            tags=["bash", "shell", "test", "pytest", "unittest", "run"],
        )
    )

    # 10. `task` (Subagent delegation — e.g. `explore` subagent in isolated child context window)
    if task_runner_fn is not None:
        registry.register(
            ToolSpec(
                name="task",
                description="Delegate codebase exploration or isolated sub-task to a subagent (`agent`: `explore` | custom, `prompt`: task brief).",
                parameters={
                    "type": "object",
                    "properties": {
                        "agent": {"type": "string"},
                        "prompt": {"type": "string"},
                    },
                    "required": ["prompt"],
                },
                risk_level=RiskLevel.L1_WORKSPACE_READ,
                handler=task_runner_fn,
                tags=["task", "explore", "subagent", "search"],
            )
        )

    # 11. `todowrite` & `todoread` (Persistent Multi-Step Coding Checklist)
    def _oc_todowrite(args: Dict[str, Any], ctx: ToolExecutionContext) -> str:
        raw_todos = args.get("todos")
        if not isinstance(raw_todos, list):
            raise ValueError("`todos` must be a list of `{id, content, status}` items.")
        normalized: List[Dict[str, str]] = []
        for idx, item in enumerate(raw_todos[:20], start=1):
            if isinstance(item, dict):
                tid = str(item.get("id") or idx)
                content = str(item.get("content") or item.get("title") or "").strip()
                status = str(item.get("status") or "pending").strip().lower()
                if status not in ("pending", "in_progress", "completed", "cancelled"):
                    status = "pending"
                priority = str(item.get("priority") or "medium").strip().lower()
                if content:
                    normalized.append({"id": tid, "content": content, "status": status, "priority": priority})
            elif isinstance(item, str) and item.strip():
                normalized.append({"id": str(idx), "content": item.strip(), "status": "pending", "priority": "medium"})
        get_blackboard().put(ctx.session_id, "slm_todos", normalized)
        get_event_bus().emit(
            EventType.PLAN_CREATED,
            ctx.run_id,
            ctx.session_id,
            agent="slm_coding:todos",
            todos=normalized,
            steps=[
                {"node_id": f"todo_{t['id']}", "agent": "build", "instruction": f"[{t['status']}] {t['content']}", "status": t["status"]}
                for t in normalized
            ],
        )
        done_c = sum(1 for t in normalized if t["status"] == "completed")
        lines = [f"Updated Todo List ({done_c}/{len(normalized)} completed):"]
        for t in normalized:
            mark = "[x]" if t["status"] == "completed" else ("[~]" if t["status"] == "in_progress" else "[ ]")
            lines.append(f"  {mark} #{t['id']}: {t['content']} ({t['status']})")
        return "\n".join(lines)

    def _oc_todoread(_args: Dict[str, Any], ctx: ToolExecutionContext) -> str:
        todos = get_blackboard().get(ctx.session_id, "slm_todos") or []
        if not isinstance(todos, list) or not todos:
            return "(todo list is empty)"
        lines = [f"Current Todo List ({len(todos)} item(s)):"]
        for t in todos:
            mark = "[x]" if t.get("status") == "completed" else ("[~]" if t.get("status") == "in_progress" else "[ ]")
            lines.append(f"  {mark} #{t.get('id', '?')}: {t.get('content', '')} ({t.get('status', 'pending')})")
        return "\n".join(lines)

    registry.register(
        ToolSpec(
            name="todowrite",
            description="Create or update the active multi-step task checklist (`todos`: `[{id, content, status: 'pending'|'in_progress'|'completed'}]`).",
            parameters={
                "type": "object",
                "properties": {"todos": {"type": "array"}},
                "required": ["todos"],
            },
            risk_level=RiskLevel.L0_PURE,
            handler=_oc_todowrite,
            tags=["todo", "plan", "checklist", "progress", "steps"],
        )
    )
    registry.register(
        ToolSpec(
            name="todoread",
            description="Read the current session task checklist and completion status.",
            parameters={"type": "object", "properties": {}},
            risk_level=RiskLevel.L0_PURE,
            handler=_oc_todoread,
            tags=["todo", "plan", "checklist", "status"],
        )
    )

    # 12. `skill` (On-demand SKILL.md loader — avoids stuffing all skills into every prompt!)
    def _oc_skill(args: Dict[str, Any], _ctx: ToolExecutionContext) -> str:
        sreg = get_skill_registry()
        name = str(args.get("name") or "").strip()
        skills = sreg.list_skills()
        if not name:
            if not skills:
                return "No skills installed in `.slm/skills/`."
            return "Available Skills:\n" + "\n".join(f"  - `{s.name}`: {s.title} — {s.description}" for s in skills[:25])
        target_sk = next((s for s in skills if s.name.lower() == name.lower() or name.lower() in s.name.lower()), None)
        if target_sk is None:
            avail = ", ".join(s.name for s in skills[:12])
            return f"Skill {name!r} not found. Available: {avail}"
        return f"[Skill `{target_sk.name}` — {target_sk.title} (v{target_sk.version})]\n{target_sk.instructions[:3200]}"

    registry.register(
        ToolSpec(
            name="skill",
            description="Load a domain `SKILL.md` playbook on demand (`name`: skill slug, or empty to list skills).",
            parameters={"type": "object", "properties": {"name": {"type": "string"}}},
            risk_level=RiskLevel.L1_WORKSPACE_READ,
            handler=_oc_skill,
            tags=["skill", "playbook", "instructions"],
        )
    )

    # 13. `webfetch` (Governed documentation/reference URL reader)
    def _oc_webfetch(args: Dict[str, Any], _ctx: ToolExecutionContext) -> str:
        import html as html_mod
        import urllib.request

        url = str(args.get("url") or "").strip()
        if not url.startswith(("http://", "https://")):
            raise ValueError("`url` must start with `http://` or `https://`.")
        cfg = get_config()
        if cfg.offline_only or os.environ.get("SLM_OFFLINE") == "1":
            raise PermissionError("`webfetch` is disabled when `SLM_OFFLINE=1` / `offline_only=True`.")
        is_local_dev = url.startswith(("http://127.0.0.1:", "http://localhost:")) and not is_public_demo_mode()
        if not is_local_dev:
            validate_safe_external_http_url(url)
        req = urllib.request.Request(url, headers={"User-Agent": "SLMAgents-WebFetch/1.0"})
        with urllib.request.urlopen(req, timeout=6.0) as resp:
            raw = resp.read(200_000).decode("utf-8", errors="replace")
        # Strip `<script>` / `<style>` and tags to compact readable text
        cleaned = re.sub(r"<(?:script|style)\b[^>]*>[\s\S]*?</(?:script|style)>", " ", raw, flags=re.IGNORECASE)
        cleaned = re.sub(r"<[^>]+>", " ", cleaned)
        cleaned = html_mod.unescape(re.sub(r"\s+", " ", cleaned)).strip()
        max_c = max(500, min(8000, int(args.get("max_chars") or 3600)))
        return f"[Fetched {url}]\n{cleaned[:max_c]}"

    registry.register(
        ToolSpec(
            name="webfetch",
            description="Fetch an HTTP/HTTPS URL and return clean readable text.",
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "max_chars": {"type": "integer"},
                },
                "required": ["url"],
            },
            risk_level=RiskLevel.L2_SANDBOX_COMPUTE,
            handler=_oc_webfetch,
            tags=["web", "fetch", "url", "docs", "http"],
        )
    )

    # 14. `sql_verify` (`SLMAgents-Text2SQL-R1-1.5B` + SQLite `EXPLAIN QUERY PLAN`)
    def _oc_sql_verify(args: Dict[str, Any], ctx: ToolExecutionContext) -> str:
        from ..surfaces.mcp_server import ide_verify_sql

        q = str(args.get("query") or args.get("sql") or "").strip()
        schema = str(args.get("schema") or args.get("db_path") or "").strip()
        if schema and not os.path.isabs(schema) and os.path.isfile(os.path.join(_ws(ctx), schema)):
            schema = os.path.join(_ws(ctx), schema)
        res = ide_verify_sql(question_or_sql=q, schema_or_db_path=schema)
        return str(res.get("summary") or res)

    registry.register(
        ToolSpec(
            name="sql_verify",
            description="Synthesize or dry-run verify SQL via `SLMAgents-Text2SQL-R1-1.5B` + SQLite `EXPLAIN QUERY PLAN`.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "schema": {"type": "string"},
                },
                "required": ["query"],
            },
            risk_level=RiskLevel.L1_WORKSPACE_READ,
            handler=_oc_sql_verify,
            tags=["sql", "sqlite", "database", "schema", "query"],
        )
    )
