"""
SLMAgents Pure-CPU Coding Agent Engine (`slm_harness/coding/engine.py`).

Implements SLMAgents' surgical coding architecture tailored for 100% local CPU SLMs
(`Qwen3-4B-Instruct-2507`, `Qwen2.5-Coder-3B-Instruct`, `Qwen2.5-Coder-1.5B-Instruct`,
`Qwen3-8B`, `Qwen3.5-0.8B`):
  1. Dual-Mode Primary Agents (`build` vs `plan`) with hard permission enforcement (`edit: deny` in `plan`).
  2. Zero-GBNF Model-Aware Streaming Tool Loop: supports native Qwen `<tool_call>{...}</tool_call>`,
     JSON action calls, and inline `*** Begin Patch ... *** End Patch` blocks without full-vocabulary
     GBNF masking overhead, streaming tokens live while intercepting tool calls cleanly.
  3. Isolated `explore` Subagent (`task` tool): runs read-only searches in a child context window so
     raw `grep`/`read` dumps never bloat the parent CPU model's context window.
  4. Sliding-Window Tool Output Compaction: compacts older tool results in-flight to keep prompt prefill
     under ~1,400 tokens (`<450ms` CPU TTFT).
  5. Automatic Post-Edit LSP Diagnostic Verification Gate: verifies all touched files before finishing
     and runs a surgical `edit` self-heal step if any syntax/import/DOM diagnostic remains.
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..config import get_config, public_model_label
from ..kernel.checkpoints import get_steer_queue
from ..kernel.events import EventBus, EventType, get_event_bus
from ..memory.blackboard import get_blackboard
from ..runtime import extract_and_repair_json, get_runtime
from ..runtime.arena import CancellationToken
from ..runtime.constrained import strip_thinking_blocks
from ..tools.registry import ToolExecutionContext, ToolRegistry, get_tool_registry
from .agents import AgentProfile, get_agent_profile_registry
from .lsp import DiagnosticItem, diagnose_workspace
from .project_rules import (
    PermissionRuleEngine,
    discover_project_instructions,
    expand_at_mentions,
    get_custom_command_registry,
)

_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*([\s\S]*?)\s*</tool_call>", re.IGNORECASE)
_INLINE_PATCH_RE = re.compile(r"(\*\*\*\s*Begin Patch[\s\S]*?\*\*\*\s*End Patch)", re.IGNORECASE)


@dataclass
class SLMCodingTurnResult:
    ok: bool
    agent_name: str  # "build" | "plan" | "explore" | custom
    mode: str  # "agent" | "plan" | "ask"
    reply_markdown: str
    model_id: str = ""
    backend: str = ""
    ttft_ms: float = 0.0
    tok_per_sec: float = 0.0
    elapsed_ms: float = 0.0
    workspace_dir: str = ""
    changed_files: List[str] = field(default_factory=list)
    tool_steps: List[Dict[str, Any]] = field(default_factory=list)
    thought_steps: List[str] = field(default_factory=list)
    diagnostics: List[Dict[str, Any]] = field(default_factory=list)
    todos: List[Dict[str, str]] = field(default_factory=list)
    passed: bool = True


# ---------------------------------------------------------------------------
# Compact Model-Aware Tool Header & Parser (Zero-GBNF Fast CPU Prefill)
# ---------------------------------------------------------------------------

_COMPACT_TOOL_DOCS: Dict[str, str] = {
    "read": 'read(path, offset=1, limit=160) -> Read file lines with `LINE#HASH|` anchors.',
    "glob": 'glob(pattern="*", path=".") -> List workspace files matching glob sorted by mtime.',
    "grep": 'grep(pattern, path=".", include="") -> Regex search across workspace files.',
    "lsp": 'lsp(operation, path="", query="", line=1) -> Semantic intelligence (`diagnostics` | `documentSymbol` | `workspaceSymbol` | `goToDefinition` | `findReferences` | `hover`).',
    "edit": 'edit(path, new_string, old_string="", start_line=null, start_hash="", end_line=null) -> Surgical edit via `old_string` OR Hashline `start_line`+`start_hash`+`end_line`; auto-checks LSP diagnostics.',
    "multiedit": 'multiedit(edits=[{path, old_string, new_string} | {path, start_line, start_hash, end_line, new_string}]) -> Atomic multi-hunk/multi-file edit.',
    "apply_patch": 'apply_patch(patch) -> Apply `*** Begin Patch` / `*** Update File:` or unified `@@` diff.',
    "write": 'write(path, content) -> Create a new file or replace a small file completely.',
    "bash": 'bash(command, timeout_ms=20000) -> Run tests or commands inside workspace `.venv`.',
    "task": 'task(agent="explore", prompt="...") -> Run isolated read-only `explore` subagent for multi-file discovery.',
    "todowrite": 'todowrite(todos=[{id, content, status}]) -> Track multi-step tasks (`pending` | `in_progress` | `completed`).',
    "todoread": 'todoread() -> Read active task checklist.',
    "skill": 'skill(name="") -> Load a `.slm/skills/<name>/SKILL.md` playbook on demand.',
    "webfetch": 'webfetch(url) -> Fetch HTTP/HTTPS URL text.',
    "sql_verify": 'sql_verify(query, schema="") -> Verify/synthesize SQL via `SLMAgents-Text2SQL-R1-1.5B` + SQLite EXPLAIN.',
}


def build_compact_tools_system_block(profile: AgentProfile) -> str:
    """Builds an ultra-compact `<260 token` tool specification optimized for CPU SLMs."""
    lines = [
        "### Tools",
        'To call a tool, emit ONLY `<tool_call>{"name": "<tool>", "arguments": {...}}</tool_call>` and wait for the result.',
        'Example: `<tool_call>{"name": "read", "arguments": {"path": "main.py"}}</tool_call>`',
        "When no tool call is needed (or after all file edits & checks succeed), write your final Markdown answer directly.",
    ]
    for t_name in profile.tools:
        if profile.allows_tool(t_name) and t_name in _COMPACT_TOOL_DOCS:
            lines.append(f"- `{_COMPACT_TOOL_DOCS[t_name]}`")
    return "\n".join(lines)


def parse_model_tool_calls(raw_output: str) -> Tuple[List[Tuple[str, Dict[str, Any]]], str]:
    """
    Extracts one or more tool calls emitted by a CPU SLM across all common formats:
      1. `<tool_call>{"name": "edit", "arguments": {...}}</tool_call>`
      2. JSON object `{"action": "call_tool", "tool": "...", "arguments": {...}}` or `{"name": "...", "arguments": {...}}`
      3. Inline `*** Begin Patch ... *** End Patch` block -> `apply_patch`
    Returns `(calls, leading_thought_or_prose)`.
    """
    _, cleaned = strip_thinking_blocks(raw_output or "")
    txt = cleaned.strip()
    if not txt:
        return [], ""

    calls: List[Tuple[str, Dict[str, Any]]] = []

    # 1. Native `<tool_call>...</tool_call>` tags
    tag_matches = list(_TOOL_CALL_TAG_RE.finditer(txt))
    if tag_matches:
        leading = txt[: tag_matches[0].start()].strip()
        for m in tag_matches:
            payload, err = extract_and_repair_json(m.group(1).strip())
            if err is None and isinstance(payload, dict):
                t_name = str(payload.get("name") or payload.get("tool") or "").strip()
                t_args = payload.get("arguments") if isinstance(payload.get("arguments"), dict) else (
                    payload.get("args") if isinstance(payload.get("args"), dict) else {}
                )
                if t_name:
                    calls.append((t_name, t_args))
        if calls:
            return calls, leading

    # Handle unclosed `<tool_call>{...}` if model hit stop token right before `</tool_call>`
    if "<tool_call>" in txt.lower():
        idx = txt.lower().find("<tool_call>")
        leading = txt[:idx].strip()
        inner = txt[idx + len("<tool_call>") :].strip()
        payload, err = extract_and_repair_json(inner)
        if err is None and isinstance(payload, dict):
            t_name = str(payload.get("name") or payload.get("tool") or "").strip()
            t_args = payload.get("arguments") if isinstance(payload.get("arguments"), dict) else (
                payload.get("args") if isinstance(payload.get("args"), dict) else {}
            )
            if t_name:
                return [(t_name, t_args)], leading

    # 2. Inline structured `*** Begin Patch ... *** End Patch` or `<<<<<<< SEARCH ... >>>>>>> REPLACE`
    m_patch = _INLINE_PATCH_RE.search(txt)
    if m_patch:
        leading = txt[: m_patch.start()].strip()
        return [("apply_patch", {"patch": m_patch.group(1)})], leading
    if "<<<<<<< SEARCH" in txt and ">>>>>>> REPLACE" in txt:
        idx_sr = txt.find("<<<<<<< SEARCH")
        hdr_m = re.search(r"===\s*(?:PATCH|FILE)\s*:\s*([^\n=]+?)\s*===", txt, re.IGNORECASE)
        start_cut = hdr_m.start() if hdr_m else idx_sr
        return [("apply_patch", {"patch": txt[start_cut:]})], txt[:start_cut].strip()

    # 3. Fenced or standalone JSON tool invocation object
    json_candidates: List[str] = []
    for fm in re.finditer(r"```(?:json|tool_call|tool)?\s*\n([\s\S]*?)```", txt, flags=re.IGNORECASE):
        cand_j = fm.group(1).strip()
        if cand_j.startswith("{") and cand_j.endswith("}"):
            json_candidates.append(cand_j)
    if txt.startswith("{") and txt.endswith("}"):
        json_candidates.insert(0, txt)
    for cand_json in json_candidates:
        payload, err = extract_and_repair_json(cand_json)
        if err is None and isinstance(payload, dict):
            action = str(payload.get("action") or "").strip().lower()
            if action == "final_answer" and payload.get("answer"):
                return [], str(payload["answer"]).strip()
            t_name = str(payload.get("tool") or payload.get("name") or "").strip()
            if t_name and t_name in _COMPACT_TOOL_DOCS:
                t_args = payload.get("arguments") if isinstance(payload.get("arguments"), dict) else (
                    payload.get("args") if isinstance(payload.get("args"), dict) else {
                        k: v for k, v in payload.items() if k not in ("action", "tool", "name", "thought")
                    }
                )
                thought = str(payload.get("thought") or "").strip()
                return [(t_name, t_args)], thought

    return [], txt


# ---------------------------------------------------------------------------
# Sliding-Window Tool Output Compactor (Keeps CPU Prompt Prefill <450ms)
# ---------------------------------------------------------------------------


def compact_message_window(messages: List[Dict[str, str]], keep_recent_tool_pairs: int = 2) -> List[Dict[str, str]]:
    """
    Compacts older bulky tool observations (`read`, `grep`, `glob`, `lsp`, `bash`) while keeping
    the system prompt, initial user instruction, and the `keep_recent_tool_pairs` latest tool outputs intact!
    """
    tool_msg_indices = [
        idx for idx, m in enumerate(messages)
        if m.get("role") == "user" and str(m.get("content") or "").startswith("[Tool Result:")
    ]
    if len(tool_msg_indices) <= keep_recent_tool_pairs:
        return messages

    to_compact = set(tool_msg_indices[:-keep_recent_tool_pairs])
    compacted: List[Dict[str, str]] = []
    for idx, msg in enumerate(messages):
        body = str(msg.get("content") or "")
        if idx in to_compact and len(body) > 360:
            lines = body.splitlines()
            first_hdr = lines[0] if lines else "[Tool Result]"
            second_hdr = lines[1] if len(lines) > 1 else ""
            diag_lines = [ln for ln in lines if "LSP Diagnostics" in ln or "[ERROR]" in ln][:3]
            digest = f"{first_hdr}\n{second_hdr}\n... [compacted {len(lines)} lines to keep CPU prefill fast]"
            if diag_lines:
                digest += "\n" + "\n".join(diag_lines)
            compacted.append({"role": msg["role"], "content": digest})
        else:
            compacted.append(msg)
    return compacted


def summarize_workspace_inventory(workspace_dir: str, max_entries: int = 24) -> str:
    """Fast `<2ms` workspace snapshot header so the coding agent sees existing files immediately."""
    if not workspace_dir or not os.path.isdir(workspace_dir):
        return "(no workspace directory open)"
    skip = {".git", ".venv", "venv", "node_modules", "__pycache__", ".DS_Store", ".slm"}
    files: List[str] = []
    try:
        for root, dirs, fnames in os.walk(workspace_dir):
            dirs[:] = [d for d in sorted(dirs) if d not in skip and not d.startswith(".slm_")]
            rel_r = os.path.relpath(root, workspace_dir)
            if rel_r != "." and rel_r.count(os.sep) >= 2:
                continue
            for fn in sorted(fnames):
                if fn.startswith("."):
                    continue
                rel_p = os.path.relpath(os.path.join(root, fn), workspace_dir).replace("\\", "/")
                files.append(rel_p)
                if len(files) >= max_entries:
                    break
            if len(files) >= max_entries:
                break
    except OSError:
        return "(unable to scan workspace)"
    if not files:
        return "(empty directory)"
    has_venv = os.path.isdir(os.path.join(workspace_dir, ".venv"))
    venv_tag = " · `.venv` ready" if has_venv else ""
    return ", ".join(files) + venv_tag


# ---------------------------------------------------------------------------
# SLMAgents Pure-CPU Surgical Coding Execution Engine
# ---------------------------------------------------------------------------


class SLMCodingEngine:
    """Unified `build` / `plan` / `explore` coding agent runtime on local CPUs."""

    def __init__(self, bus: Optional[EventBus] = None) -> None:
        self.bus = bus or get_event_bus()

    def _extract_touched_paths(self, tool_name: str, args: Dict[str, Any], workspace_dir: str) -> List[str]:
        rels: List[str] = []
        if tool_name in ("edit", "write", "fs_edit", "fs_write", "fs_delete"):
            p = str(args.get("path") or args.get("file_path") or "").strip()
            if p:
                rels.append(os.path.relpath(os.path.abspath(os.path.join(workspace_dir, p)), os.path.abspath(workspace_dir)).replace("\\", "/"))
        elif tool_name == "multiedit" and isinstance(args.get("edits"), list):
            default_p = str(args.get("path") or "").strip()
            for ed in args["edits"]:
                if isinstance(ed, dict):
                    p = str(ed.get("path") or default_p).strip()
                    if p:
                        rp = os.path.relpath(os.path.abspath(os.path.join(workspace_dir, p)), os.path.abspath(workspace_dir)).replace("\\", "/")
                        if rp not in rels:
                            rels.append(rp)
        elif tool_name == "apply_patch":
            patch_txt = str(args.get("patch") or args.get("patch_text") or "")
            for m in re.finditer(r"^\*\*\*\s*(?:Update|Add|Delete)\s+File:\s*(.+)$", patch_txt, flags=re.MULTILINE):
                rp = m.group(1).strip()
                if rp and rp not in rels:
                    rels.append(rp)
            for m2 in re.finditer(r"^\+\+\+\s+(?:b/)?([^\t\n]+)", patch_txt, flags=re.MULTILINE):
                rp = m2.group(1).strip()
                if rp and rp != "/dev/null" and rp not in rels:
                    rels.append(rp)
        return [r for r in rels if r and not r.startswith("..")]

    def run_subagent_task(
        self,
        args: Dict[str, Any],
        ctx: ToolExecutionContext,
    ) -> str:
        """Executes an isolated child subagent (`explore` by default) in a clean context window."""
        sub_name = str(args.get("agent") or "explore").strip().lower() or "explore"
        sub_prompt = str(args.get("prompt") or "").strip()
        if not sub_prompt:
            return "Error: `prompt` is required for `task`."

        prof_reg = get_agent_profile_registry()
        profiles = prof_reg.load_profiles(ctx.workspace_dir)
        sub_prof = profiles.get(sub_name) or profiles["explore"]
        # Force child exploration subagents read-only when parent context is read-only
        eff_mode = "plan" if (ctx.read_only or sub_prof.read_only) else "agent"

        self.bus.emit(
            EventType.STEP_STARTED,
            ctx.run_id,
            ctx.session_id,
            agent=f"slm_coding:{sub_prof.name}",
            message=f"Spawning isolated `{sub_prof.name}` subagent: {sub_prompt[:96]}...",
        )
        sub_res = self.run_coding_turn(
            prompt=sub_prompt,
            workspace_dir=ctx.workspace_dir,
            session_id=f"{ctx.session_id}__sub_{uuid.uuid4().hex[:6]}",
            run_id=ctx.run_id,
            interaction_mode=eff_mode,
            agent_name=sub_prof.name,
            reasoning_effort="medium",
            cancel_token=ctx.cancel_token,
            stream_final_tokens=False,
            is_subagent=True,
        )
        return f"[Subagent `{sub_prof.name}` Findings]\n{sub_res.reply_markdown.strip()[:1600]}"

    def _stream_step_from_slm(
        self,
        *,
        messages: List[Dict[str, str]],
        profile: AgentProfile,
        reasoning_effort: str,
        override_model_id: Optional[str],
        max_tokens: int,
        run_id: str,
        session_id: str,
        step_idx: int,
        cancel_token: Optional[CancellationToken],
        stream_tokens_to_bus: bool,
        step_cb: Optional[Callable[[str], None]],
    ) -> Tuple[str, str, str, float, float]:
        """
        Streams a single coding step from the local CPU SLM without GBNF overhead.
        Automatically suppresses raw `<tool_call>` / `*** Begin Patch` payloads from leaking into chat tokens,
        while emitting live CPU prefill & throughput Thought Process updates whenever generation takes >1.4s!
        """
        rt = get_runtime()
        eff_override = override_model_id or (profile.model or None)
        chunks: List[str] = []
        model_id = ""
        backend = ""
        ttft_ms = 0.0
        tok_per_sec = 0.0
        intercepted_tool_stream = False
        pending_prefix_buf = ""
        flushed_prefix = False
        announced_prefill = False
        t0 = time.perf_counter()
        last_delay_note = t0

        def _on_load(msg: str) -> None:
            if step_cb:
                step_cb(msg)
            self.bus.emit(EventType.STEP_STARTED, run_id, session_id, agent=f"slm_coding:{profile.name}", message=msg)

        with rt.override_model(eff_override):
            for ch in rt.stream(
                role=profile.role_hint or "coding",
                reasoning_effort=reasoning_effort,
                progress_callback=_on_load,
                messages=messages,
                max_tokens=max_tokens,
                temperature=profile.temperature,
                enable_thinking=False,
                cancel_token=cancel_token,
            ):
                model_id = ch.model_id or model_id
                backend = ch.backend or backend
                if ch.kind == "prefill":
                    if not announced_prefill and ch.prefill_total:
                        announced_prefill = True
                        p_msg = (
                            f"[{profile.name} · step {step_idx}] Prefilling {ch.prefill_total} tokens on "
                            f"{public_model_label(model_id)} ({reasoning_effort.upper()} reasoning)..."
                        )
                        if step_cb:
                            step_cb(p_msg)
                        self.bus.emit(EventType.STEP_STARTED, run_id, session_id, agent=f"slm_coding:{profile.name}", message=p_msg)
                    self.bus.emit(
                        EventType.PREFILL_PROGRESS,
                        run_id,
                        session_id,
                        done=ch.prefill_done,
                        total=ch.prefill_total,
                        model_id=model_id,
                        backend=backend,
                    )
                elif ch.kind == "reasoning":
                    if ch.text:
                        self.bus.emit(EventType.REASONING_DELTA, run_id, session_id, text=ch.text, agent=f"slm_coding:{profile.name}")
                elif ch.kind == "token":
                    if not chunks and ch.ttft_ms:
                        ttft_ms = ch.ttft_ms
                    chunks.append(ch.text)
                    now = time.perf_counter()
                    if (now - last_delay_note) >= 1.8:
                        last_delay_note = now
                        est_toks = max(1, sum(len(c) for c in chunks) // 4)
                        est_tps = round(est_toks / max(0.1, now - t0), 1)
                        self.bus.emit(
                            EventType.PREFILL_PROGRESS,
                            run_id,
                            session_id,
                            model_id=model_id,
                            tokens=est_toks,
                            tok_per_sec=est_tps,
                            message=f"[{profile.name}] Synthesizing ({est_toks} tokens · {est_tps} tok/s)",
                        )

                    if not stream_tokens_to_bus or intercepted_tool_stream:
                        continue

                    if not flushed_prefix:
                        pending_prefix_buf += ch.text
                        probe = pending_prefix_buf.lstrip()
                        if len(probe) < 28:
                            if any(
                                probe.startswith(pfx[: len(probe)])
                                for pfx in ("<tool_call>", "*** Begin Patch", '{"name":', '{"tool":', '{"action":', "```json")
                            ):
                                continue
                        if probe.startswith(("<tool_call>", "*** Begin Patch", '{"name":', '{"tool":', '{"action":')):
                            intercepted_tool_stream = True
                            pending_prefix_buf = ""
                            continue
                        flushed_prefix = True
                        if "<tool_call>" in pending_prefix_buf:
                            before_tc = pending_prefix_buf.split("<tool_call>", 1)[0]
                            if before_tc:
                                self.bus.emit(EventType.TOKEN_DELTA, run_id, session_id, text=before_tc, agent=f"slm_coding:{profile.name}")
                            intercepted_tool_stream = True
                            pending_prefix_buf = ""
                        else:
                            self.bus.emit(EventType.TOKEN_DELTA, run_id, session_id, text=pending_prefix_buf, agent=f"slm_coding:{profile.name}")
                            pending_prefix_buf = ""
                    else:
                        if "<tool_call>" in ch.text or "*** Begin Patch" in ch.text:
                            before_t = ch.text.split("<tool_call>", 1)[0].split("*** Begin Patch", 1)[0]
                            if before_t:
                                self.bus.emit(EventType.TOKEN_DELTA, run_id, session_id, text=before_t, agent=f"slm_coding:{profile.name}")
                            intercepted_tool_stream = True
                        else:
                            self.bus.emit(EventType.TOKEN_DELTA, run_id, session_id, text=ch.text, agent=f"slm_coding:{profile.name}")
                elif ch.kind == "done":
                    ttft_ms = ch.ttft_ms or ttft_ms
                    tok_per_sec = ch.tok_per_sec or tok_per_sec

        if stream_tokens_to_bus and not flushed_prefix and not intercepted_tool_stream and pending_prefix_buf:
            probe = pending_prefix_buf.lstrip()
            if not probe.startswith(("<tool_call>", "*** Begin Patch", '{"name":', '{"tool":', '{"action":')):
                self.bus.emit(EventType.TOKEN_DELTA, run_id, session_id, text=pending_prefix_buf, agent=f"slm_coding:{profile.name}")

        # Seamless fallback if a test mocked `rt.generate` instead of `rt.stream`
        if not chunks:
            with rt.override_model(eff_override):
                gen = rt.generate(
                    role=profile.role_hint or "coding",
                    reasoning_effort=reasoning_effort,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=profile.temperature,
                    enable_thinking=False,
                    cancel_token=cancel_token,
                )
            if gen and getattr(gen, "text", None):
                return str(gen.text), str(gen.model_id or model_id), str(gen.backend or backend), float(gen.ttft_ms or 0.0), float(gen.tok_per_sec or 0.0)

        return "".join(chunks), model_id, backend, ttft_ms, tok_per_sec

    def run_coding_turn(
        self,
        *,
        prompt: str,
        workspace_dir: str,
        session_id: str = "default",
        run_id: Optional[str] = None,
        interaction_mode: str = "agent",
        agent_name: str = "",
        reasoning_effort: str = "high",
        override_model_id: Optional[str] = None,
        active_file: str = "",
        selected_text: str = "",
        history_messages: Sequence[Dict[str, str]] = (),
        extra_context: str = "",
        max_tokens: int = 1600,
        cancel_token: Optional[CancellationToken] = None,
        stream_final_tokens: bool = True,
        step_callback: Optional[Callable[[str], None]] = None,
        is_subagent: bool = False,
    ) -> SLMCodingTurnResult:
        """Executes a full SLMAgents `build` / `plan` / `explore` coding agent loop."""
        t0 = time.perf_counter()
        rid = run_id or f"slmc_{uuid.uuid4().hex[:8]}"
        ws_abs = os.path.abspath(workspace_dir) if workspace_dir else os.getcwd()
        reg: ToolRegistry = get_tool_registry()

        # Check for Custom Markdown Slash Command (`.slm/commands/*.md`)
        effective_prompt = prompt
        cmd_expanded = get_custom_command_registry().try_expand(prompt, ws_abs) if not is_subagent else None
        if cmd_expanded is not None:
            cmd_spec, expanded_txt = cmd_expanded
            effective_prompt = expanded_txt
            if cmd_spec.agent and not agent_name:
                agent_name = cmd_spec.agent
            if cmd_spec.model and not override_model_id:
                override_model_id = cmd_spec.model
            if cmd_spec.subtask:
                sub_out = self.run_subagent_task(
                    {"agent": cmd_spec.agent or "explore", "prompt": expanded_txt},
                    ToolExecutionContext(
                        run_id=rid,
                        session_id=session_id,
                        workspace_dir=ws_abs,
                        cancel_token=cancel_token,
                        read_only=(interaction_mode in ("plan", "ask")),
                    ),
                )
                if stream_final_tokens:
                    self.bus.emit(EventType.TOKEN_DELTA, rid, session_id, text=sub_out, agent="slm_coding:subtask")
                return SLMCodingTurnResult(
                    ok=True,
                    agent_name=cmd_spec.agent or "explore",
                    mode=interaction_mode,
                    reply_markdown=sub_out,
                    workspace_dir=ws_abs,
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                )

        profile = get_agent_profile_registry().resolve(
            interaction_mode=interaction_mode,
            agent_name=agent_name,
            workspace_dir=ws_abs,
        )
        perm_engine = PermissionRuleEngine(ws_abs)
        clean_mode = "plan" if profile.read_only and interaction_mode != "ask" else (
            "ask" if interaction_mode == "ask" else "agent"
        )

        thought_steps: List[str] = []

        def _emit_thought(msg: str) -> None:
            if msg and msg not in thought_steps:
                thought_steps.append(msg)
                if step_callback:
                    step_callback(msg)

        ws_summary = summarize_workspace_inventory(ws_abs)
        proj_rules_block = discover_project_instructions(ws_abs)
        at_mentions_block = expand_at_mentions(effective_prompt, ws_abs) if not is_subagent else ""
        tools_block = build_compact_tools_system_block(profile)
        active_file_rel = ""
        if active_file and os.path.isfile(active_file):
            try:
                if os.path.abspath(active_file).startswith(ws_abs + os.sep):
                    active_file_rel = os.path.relpath(os.path.abspath(active_file), ws_abs).replace("\\", "/")
                else:
                    active_file_rel = active_file
            except Exception:
                active_file_rel = active_file

        env_header = (
            f"### Workspace Context\n"
            f"- Root: `{ws_abs}`\n"
            f"- Agent: `{profile.name}` ({'READ-ONLY — edit/write strictly denied' if profile.read_only else 'FULL ACCESS — surgical edit/patch/write/bash enabled'})\n"
            f"- Files: {ws_summary}\n"
            + (f"- Active Editor File: `{active_file_rel}`\n" if active_file_rel else "")
            + (f"{extra_context.strip()}\n" if extra_context else "")
            + (f"\n{proj_rules_block}\n" if proj_rules_block else "")
        )
        sys_prompt = f"{profile.system_prompt}\n\n{env_header}\n{tools_block}".strip()

        messages: List[Dict[str, str]] = [{"role": "system", "content": sys_prompt}]
        for hm in list(history_messages)[-6:]:
            r = str(hm.get("role") or "").strip()
            c = str(hm.get("content") or "").strip()
            if r in ("user", "assistant") and c:
                messages.append({"role": r, "content": c[:900]})

        user_payload = effective_prompt.strip()
        if at_mentions_block:
            user_payload += f"\n\n{at_mentions_block}"
        if selected_text and selected_text.strip():
            f_lbl = active_file_rel or "selection"
            user_payload += f"\n\nSelected code in `{f_lbl}`:\n```\n{selected_text[:2800]}\n```"
        messages.append({"role": "user", "content": user_payload})

        tool_ctx = ToolExecutionContext(
            run_id=rid,
            session_id=session_id,
            workspace_dir=ws_abs,
            cancel_token=cancel_token,
            read_only=profile.read_only,
            allow_permitted_folder_writes=not profile.read_only,
        )

        changed_files: List[str] = []
        tool_steps: List[Dict[str, Any]] = []
        seen_calls: Dict[str, int] = {}
        self_heal_budget = 2
        nudged_file_mutation = False

        # Detect explicit target file when user asks to edit/update/create/fix a specific filename in `build` mode
        is_question_only = bool(
            effective_prompt.rstrip().endswith("?")
            or re.match(r"^\s*(?:is|are|what|why|how|where|which|does|do|can|explain|describe)\b", effective_prompt, re.IGNORECASE)
        )
        has_mutation_verb = bool(
            not is_question_only
            and re.search(r"\b(?:edit|update|modify|fix|patch|refactor|add|create|write|implement|change)\b", effective_prompt, re.IGNORECASE)
        )
        explicit_file_match = re.search(
            r"(?:^|[\s`'\"@])([A-Za-z0-9_.\-/]+\.(?:py|js|mjs|cjs|ts|tsx|jsx|html|htm|css|json|toml|yaml|yml|sql|sh))\b",
            effective_prompt,
        )
        explicit_target_rel = (
            explicit_file_match.group(1).lstrip("./")
            if (explicit_file_match and has_mutation_verb and not profile.read_only)
            else (active_file_rel if (active_file_rel and has_mutation_verb and not profile.read_only and not os.path.isabs(active_file_rel)) else "")
        )
        model_id = ""
        backend = ""
        first_ttft = 0.0
        last_tps = 0.0
        final_reply = ""

        for step_idx in range(1, profile.max_steps + 1):
            if cancel_token is not None:
                cancel_token.check()

            # Drain any mid-flight user steering messages (`POST /api/runs/{id}/steer` or queued UI input!)
            if not is_subagent:
                steers = get_steer_queue().drain(rid, session_id)
                if steers:
                    steer_txt = "; ".join(steers)
                    _emit_thought(f"[live steer] Applied queued user input: {steer_txt[:120]}")
                    self.bus.emit(EventType.STEER_INJECTED, rid, session_id, hints=steers)
                    messages.append({"role": "user", "content": f"[Live User Steering Update]: {steer_txt}"})

            # Sliding-window background context compaction before prefill
            messages = compact_message_window(messages, keep_recent_tool_pairs=2)

            raw_out, m_id, bck, ttft, tps = self._stream_step_from_slm(
                messages=messages,
                profile=profile,
                reasoning_effort=reasoning_effort,
                override_model_id=override_model_id,
                max_tokens=max_tokens,
                run_id=rid,
                session_id=session_id,
                step_idx=step_idx,
                cancel_token=cancel_token,
                stream_tokens_to_bus=(stream_final_tokens and not is_subagent),
                step_cb=_emit_thought,
            )
            model_id = m_id or model_id
            backend = bck or backend
            first_ttft = first_ttft or ttft
            last_tps = tps or last_tps

            calls, prose_or_thought = parse_model_tool_calls(raw_out)

            if not calls:
                # Small-SLM Safeguard: if user explicitly asked to edit/write `explicit_target_rel` in `build` mode
                # and a small model (0.8B/1.5B) printed a fenced code block instead of `<tool_call>`, apply it safely via `write`
                # (for small files <= 140 lines) or nudge once to emit `<tool_call>{"name": "edit", ...}</tool_call>`!
                if explicit_target_rel and not changed_files and not profile.read_only:
                    fenced_blocks = re.findall(r"```[A-Za-z0-9_+#.\-]*\s*\n([\s\S]*?)```", prose_or_thought or raw_out)
                    best_code = max((b.strip("\n") for b in fenced_blocks), key=len) if fenced_blocks else ""
                    cand_abs = os.path.join(ws_abs, explicit_target_rel)
                    existing_lines = 0
                    if os.path.isfile(cand_abs):
                        try:
                            with open(cand_abs, "r", encoding="utf-8", errors="ignore") as ef:
                                existing_lines = len(ef.read().splitlines())
                        except OSError:
                            existing_lines = 0
                    if best_code and existing_lines <= 140:
                        w_res = reg.execute("write", {"path": explicit_target_rel, "content": best_code + "\n"}, tool_ctx)
                        tool_steps.append({
                            "step": step_idx,
                            "tool": "write",
                            "arguments": {"path": explicit_target_rel},
                            "ok": w_res.ok,
                            "duration_ms": w_res.duration_ms,
                            "preview": w_res.output_text[:280],
                        })
                        if w_res.ok:
                            changed_files.append(explicit_target_rel)
                            sz = os.path.getsize(cand_abs) if os.path.isfile(cand_abs) else 0
                            self.bus.emit(
                                EventType.ARTIFACT_CREATED,
                                rid,
                                session_id,
                                rel_path=explicit_target_rel,
                                abs_path=cand_abs,
                                op="modified" if existing_lines > 0 else "created",
                                size_bytes=sz,
                            )
                    elif not nudged_file_mutation and step_idx < profile.max_steps:
                        nudged_file_mutation = True
                        messages.append({"role": "assistant", "content": prose_or_thought or raw_out})
                        messages.append({
                            "role": "user",
                            "content": (
                                f"You have not modified `{explicit_target_rel}` on disk yet. "
                                f'Emit `<tool_call>{{"name": "read", "arguments": {{"path": "{explicit_target_rel}"}}}}</tool_call>` '
                                f'or `<tool_call>{{"name": "edit", "arguments": {{"path": "{explicit_target_rel}", "old_string": "...", "new_string": "..."}}}}</tool_call>` now.'
                            ),
                        })
                        continue

                # Before accepting final completion in `build` mode, verify zero LSP errors on touched files!
                if changed_files and not profile.read_only and self_heal_budget > 0:
                    err_diags: List[DiagnosticItem] = []
                    for cf in changed_files:
                        err_diags.extend(
                            d for d in diagnose_workspace(ws_abs, target_path=os.path.join(ws_abs, cf))
                            if d.severity == "error"
                        )
                    if err_diags:
                        self_heal_budget -= 1
                        diag_text = "\n".join(f"- {d.format_short()}" for d in err_diags[:8])
                        heal_note = f"Post-edit LSP diagnostics detected {len(err_diags)} error(s) — running surgical self-heal..."
                        _emit_thought(heal_note)
                        self.bus.emit(EventType.STEP_STARTED, rid, session_id, agent=f"slm_coding:{profile.name}", message=heal_note)
                        messages.append({"role": "assistant", "content": prose_or_thought or raw_out})
                        messages.append({
                            "role": "user",
                            "content": (
                                f"[Automatic LSP Diagnostics Gate]\nYour edited file(s) still have compiler/AST/DOM errors:\n"
                                f"{diag_text}\n\nCall `read` / `edit` now to fix these exact lines before finishing."
                            ),
                        })
                        continue

                final_reply = prose_or_thought or raw_out.strip()
                break

            if prose_or_thought:
                _emit_thought(f"[{profile.name}] {prose_or_thought[:180]}")
                self.bus.emit(
                    EventType.REASONING_DELTA,
                    rid,
                    session_id,
                    text=prose_or_thought[:300],
                    agent=f"slm_coding:{profile.name}",
                )

            messages.append({"role": "assistant", "content": raw_out.strip()})
            result_blocks: List[str] = []

            for t_name, t_args in calls[:4]:
                # Map legacy SLMAgents `fs_*` / `shell_exec` names transparently if emitted
                legacy_alias = {
                    "fs_read": "read",
                    "fs_edit": "edit",
                    "fs_write": "write",
                    "fs_list": "glob",
                    "fs_grep": "grep",
                    "shell_exec": "bash",
                }
                exec_tool = legacy_alias.get(t_name, t_name)

                # Enforce hard agent permission boundary (`plan` / `explore` cannot mutate!)
                if not profile.allows_tool(exec_tool) and t_name != "fs_delete":
                    deny_msg = (
                        f"Permission denied: agent `{profile.name}` does not allow tool `{t_name}` "
                        f"(permissions={profile.permissions}). Use read-only tools (`read`, `glob`, `grep`, `lsp`)."
                    )
                    result_blocks.append(f"[Tool Result: {t_name} (ok=False)]\n{deny_msg}")
                    continue

                perm_dec, perm_reason = perm_engine.check(exec_tool, t_args, read_only=profile.read_only)
                if perm_dec == "deny":
                    result_blocks.append(f"[Tool Result: {t_name} (ok=False)]\nPermission denied: {perm_reason}")
                    continue

                sig = f"{t_name}::{json.dumps(t_args, sort_keys=True, default=str)}"
                seen_calls[sig] = seen_calls.get(sig, 0) + 1
                if seen_calls[sig] >= 2:
                    result_blocks.append(
                        f"[Tool Result: {t_name} (cycle_guard)]\nAlready executed `{t_name}` with identical arguments; proceed to your next action or final answer."
                    )
                    continue

                arg_preview = str(
                    t_args.get("path")
                    or t_args.get("pattern")
                    or t_args.get("operation")
                    or t_args.get("command")
                    or t_args.get("prompt")
                    or ""
                )[:72]
                step_msg = f"[{profile.name}] `{t_name}({arg_preview})`"
                _emit_thought(step_msg)
                self.bus.emit(
                    EventType.TOOL_EXEC_STARTED,
                    rid,
                    session_id,
                    tool=t_name,
                    arguments=t_args,
                    step=step_idx,
                    message=step_msg,
                )

                t_res = reg.execute(t_name, t_args, tool_ctx)
                tool_steps.append({
                    "step": step_idx,
                    "tool": t_name,
                    "arguments": t_args,
                    "ok": t_res.ok,
                    "duration_ms": t_res.duration_ms,
                    "preview": t_res.output_text[:280],
                })

                if t_res.ok:
                    for rp in self._extract_touched_paths(t_name, t_args, ws_abs):
                        if rp not in changed_files:
                            changed_files.append(rp)
                            abs_f = os.path.join(ws_abs, rp)
                            sz = os.path.getsize(abs_f) if os.path.isfile(abs_f) else 0
                            self.bus.emit(
                                EventType.ARTIFACT_CREATED,
                                rid,
                                session_id,
                                rel_path=rp,
                                abs_path=abs_f,
                                op="created" if t_name in ("write", "fs_write") else "modified",
                                size_bytes=sz,
                            )

                self.bus.emit(
                    EventType.TOOL_RESULT,
                    rid,
                    session_id,
                    tool=t_name,
                    ok=t_res.ok,
                    duration_ms=t_res.duration_ms,
                    preview=t_res.output_text[:360],
                )
                result_blocks.append(f"[Tool Result: {t_name} (ok={t_res.ok}, {t_res.duration_ms:.1f}ms)]\n{t_res.output_text}")

            messages.append({"role": "user", "content": "\n\n".join(result_blocks)})
        else:
            # Max steps reached -> synthesize final summary cleanly without tool calls
            messages = compact_message_window(messages, keep_recent_tool_pairs=2)
            messages.append({
                "role": "user",
                "content": "Summarize your completed findings/changes clearly in Markdown now (do not call any more tools).",
            })
            raw_fin, m_id, bck, ttft, tps = self._stream_step_from_slm(
                messages=messages,
                profile=profile,
                reasoning_effort=reasoning_effort,
                override_model_id=override_model_id,
                max_tokens=900,
                run_id=rid,
                session_id=session_id,
                step_idx=profile.max_steps + 1,
                cancel_token=cancel_token,
                stream_tokens_to_bus=(stream_final_tokens and not is_subagent),
                step_cb=_emit_thought,
            )
            model_id = m_id or model_id
            backend = bck or backend
            last_tps = tps or last_tps
            _, cleaned_fin = strip_thinking_blocks(raw_fin)
            final_reply = _TOOL_CALL_TAG_RE.sub("", cleaned_fin).strip()

        final_diags: List[DiagnosticItem] = []
        if changed_files:
            for cf in changed_files:
                final_diags.extend(diagnose_workspace(ws_abs, target_path=os.path.join(ws_abs, cf)))
        passed = not any(d.severity == "error" for d in final_diags)
        active_todos = get_blackboard().get(session_id, "slm_todos")
        todos_list = list(active_todos) if isinstance(active_todos, list) else []

        return SLMCodingTurnResult(
            ok=True,
            agent_name=profile.name,
            mode=clean_mode,
            reply_markdown=final_reply,
            model_id=model_id,
            backend=backend,
            ttft_ms=round(first_ttft, 1),
            tok_per_sec=round(last_tps, 1),
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            workspace_dir=ws_abs,
            changed_files=changed_files,
            tool_steps=tool_steps,
            thought_steps=thought_steps,
            diagnostics=[d.to_dict() for d in final_diags],
            todos=todos_list,
            passed=passed,
        )


_GLOBAL_CODING_ENGINE: Optional[SLMCodingEngine] = None


def get_coding_engine() -> SLMCodingEngine:
    global _GLOBAL_CODING_ENGINE
    if _GLOBAL_CODING_ENGINE is None:
        _GLOBAL_CODING_ENGINE = SLMCodingEngine()
    return _GLOBAL_CODING_ENGINE
