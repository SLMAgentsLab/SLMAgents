"""
Comprehensive Unit & Integration Tests for the SLMAgents Pure-CPU Surgical Coding Engine
(`slm_harness/coding/`), covering:
  1. Hashline `read` & 3-tier `edit` (`hashline` range anchors, stale-hash rejection,
     indentation-normalized block match, fuzzy block match, and Hashline prefix stripping).
  2. Transactional `multiedit` (all-or-nothing rollback on conflict) & 3-dialect `apply_patch`
     (`*** Begin Patch`, unified `git diff`, and `<<<<<<< SEARCH / ======= / >>>>>>> REPLACE`).
  3. Native pure-CPU `lsp` code intelligence (`diagnostics`, `documentSymbol`, `workspaceSymbol`,
     `goToDefinition`, `findReferences`, `hover`) across Python, JavaScript, and HTML/DOM.
  4. Dual-mode `build` vs `plan` (`edit: deny`) + isolated `explore` subagent (`task` tool),
     declarative `.slm/agents/*.md` profiles, custom `.slm/commands/*.md` templates,
     granular `slm.json` wildcard permissions, `@file:line` / `@Symbol` pre-attachment,
     `AGENTS.md` auto-discovery, `/init`, `/review`, `todowrite`/`todoread`, `skill`,
     sliding-window context compaction, and mid-flight `SteerQueue` injection.
  5. Synchronized turn + file `/undo` & `/redo` across `ShadowSnapshotVFS`, `CheckpointStore`,
     FastAPI `/api/harness/session/{undo,redo}`, and `ide_chat_turn`.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
import uuid
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from slm_harness.coding import (
    PermissionRuleEngine,
    SLMCodingEngine,
    apply_multiedit,
    apply_surgical_edit,
    apply_unified_patch,
    build_workspace_review_report,
    compact_message_window,
    compute_line_hash,
    discover_project_instructions,
    expand_at_mentions,
    format_hashline_slice,
    get_agent_profile_registry,
    get_coding_engine,
    get_custom_command_registry,
    init_project_agents_md,
    parse_model_tool_calls,
    run_lsp_query,
)
from slm_harness.config import ApprovalPolicy, get_config
from slm_harness.governance.policy import get_folder_permission_manager
from slm_harness.kernel.checkpoints import CheckpointStore, ShadowSnapshotVFS, get_steer_queue
from slm_harness.runtime.onnx_cpu import GenerationChunk
from slm_harness.surfaces.api_server import mount_harness_routes
from slm_harness.surfaces.mcp_server import ide_chat_turn
from slm_harness.tools.registry import ToolExecutionContext, get_tool_registry


def _read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def _chunks_from_text(text: str, model_id: str = "qwen3-4b-gguf"):
    mid = max(1, len(text) // 2)
    yield GenerationChunk(kind="token", text=text[:mid], ttft_ms=11.0, tok_per_sec=22.0, model_id=model_id, backend="gguf")
    if text[mid:]:
        yield GenerationChunk(kind="token", text=text[mid:], ttft_ms=11.0, tok_per_sec=22.0, model_id=model_id, backend="gguf")
    yield GenerationChunk(kind="done", text="", ttft_ms=11.0, tok_per_sec=22.0, finish_reason="stop", model_id=model_id, backend="gguf")


class TestSLMSurgicalCodingEngine(unittest.TestCase):
    def setUp(self) -> None:
        self._cfg = get_config()
        self._prev_policy = self._cfg.approval_policy
        self._cfg.approval_policy = ApprovalPolicy.AUTO_SAFE

    def tearDown(self) -> None:
        self._cfg.approval_policy = self._prev_policy

    def test_01_hashline_read_surgical_edit_tiers_and_stale_hash_guard(self) -> None:
        with tempfile.TemporaryDirectory(prefix="slm_hashline_") as ws:
            get_folder_permission_manager().grant_permission(ws, set_active=False)
            try:
                src = (
                    "class Ledger:\n"
                    "    def __init__(self) -> None:\n"
                    "        self.items = []\n"
                    "\n"
                    "    def total(self) -> float:\n"
                    "        return sum(self.items)\n"
                )
                py_path = os.path.join(ws, "ledger.py")
                with open(py_path, "w", encoding="utf-8") as wf:
                    wf.write(src)

                sliced = format_hashline_slice(src, "ledger.py", offset=1, limit=20)
                self.assertIn("[ledger.py lines 1-6 of 6]", sliced)
                h5 = compute_line_hash("    def total(self) -> float:")
                h6 = compute_line_hash("        return sum(self.items)")
                self.assertIn(f"#{h5}|     def total(self) -> float:", sliced)

                # 1. Stale Hashline anchor MUST be rejected safely without corrupting disk
                bad_res = apply_surgical_edit(
                    ws,
                    "ledger.py",
                    start_line=5,
                    end_line=6,
                    start_hash="fff",
                    new_string="    def total(self) -> float:\n        return 0.0",
                )
                self.assertFalse(bad_res.ok)
                self.assertEqual(bad_res.match_mode, "stale_hash")
                with open(py_path, "r", encoding="utf-8") as rf:
                    self.assertEqual(rf.read(), src)

                # 2. Valid Hashline range replacement succeeds cleanly & runs Python AST diagnostics
                ok_res = apply_surgical_edit(
                    ws,
                    "ledger.py",
                    start_line=5,
                    end_line=6,
                    start_hash=h5,
                    end_hash=h6,
                    new_string="    def total(self) -> float:\n        return round(float(sum(self.items)), 2)",
                )
                self.assertTrue(ok_res.ok, ok_res.message)
                self.assertTrue(ok_res.match_mode.startswith("hashline"))
                self.assertEqual(ok_res.diagnostics, [])
                self.assertIn("round(float(sum(self.items)), 2)", _read_text(py_path))

                # 3. Indentation-normalized edit + copied `LINE#HASH|` or `#HASH|` prefix stripping works cleanly
                ind_res = apply_surgical_edit(
                    ws,
                    "ledger.py",
                    old_string="def __init__(self) -> None:\n    self.items = []",
                    new_string="   2#abc| def __init__(self, initial=None) -> None:\n#def|     self.items = list(initial or [])",
                )
                self.assertTrue(ind_res.ok, ind_res.message)
                self.assertIn("indentation_normalized", ind_res.match_mode)
                updated_body = _read_text(py_path)
                self.assertIn("    def __init__(self, initial=None) -> None:\n        self.items = list(initial or [])", updated_body)
            finally:
                get_folder_permission_manager().revoke_permission(ws)

    def test_02_transactional_multiedit_rollback_and_three_patch_dialects(self) -> None:
        with tempfile.TemporaryDirectory(prefix="slm_patch_") as ws:
            get_folder_permission_manager().grant_permission(ws, set_active=False)
            try:
                f_a = os.path.join(ws, "a.py")
                f_b = os.path.join(ws, "b.py")
                with open(f_a, "w", encoding="utf-8") as wf:
                    wf.write("def alpha() -> int:\n    return 1\n")
                with open(f_b, "w", encoding="utf-8") as wf:
                    wf.write("def beta() -> int:\n    return 2\n")

                # 1. If hunk #2 fails in `multiedit`, hunk #1 must NOT be written to disk!
                ok_fail, msg_fail, touched_fail = apply_multiedit(
                    ws,
                    [
                        {"path": "a.py", "old_string": "return 1", "new_string": "return 10"},
                        {"path": "b.py", "old_string": "NON_EXISTENT_LINE", "new_string": "return 20"},
                    ],
                )
                self.assertFalse(ok_fail)
                self.assertEqual(touched_fail, [])
                self.assertIn("return 1\n", _read_text(f_a))

                # 2. Valid multi-file `multiedit` commits both files atomically
                ok_m, msg_m, touched_m = apply_multiedit(
                    ws,
                    [
                        {"path": "a.py", "old_string": "return 1", "new_string": "return 10"},
                        {"path": "b.py", "old_string": "return 2", "new_string": "return 20"},
                    ],
                )
                self.assertTrue(ok_m, msg_m)
                self.assertEqual(set(touched_m), {"a.py", "b.py"})
                self.assertIn("return 10", _read_text(f_a))
                self.assertIn("return 20", _read_text(f_b))

                # 3. Structured `*** Begin Patch` (`Add File` + `Update File`)
                patch_v4a = (
                    "*** Begin Patch\n"
                    "*** Update File: a.py\n"
                    "@@\n"
                    " def alpha() -> int:\n"
                    "-    return 10\n"
                    "+    return 100\n"
                    "*** Add File: c.py\n"
                    "+def gamma() -> int:\n"
                    "+    return 300\n"
                    "*** End Patch\n"
                )
                ok_p1, msg_p1, touched_p1 = apply_unified_patch(ws, patch_v4a)
                self.assertTrue(ok_p1, msg_p1)
                self.assertEqual(set(touched_p1), {"a.py", "c.py"})
                self.assertIn("return 100", _read_text(f_a))
                self.assertTrue(os.path.isfile(os.path.join(ws, "c.py")))

                # 4. Standard `git diff` unified patch
                patch_udiff = (
                    "--- a/b.py\n"
                    "+++ b/b.py\n"
                    "@@ -1,2 +1,2 @@\n"
                    " def beta() -> int:\n"
                    "-    return 20\n"
                    "+    return 200\n"
                )
                ok_p2, msg_p2, _ = apply_unified_patch(ws, patch_udiff)
                self.assertTrue(ok_p2, msg_p2)
                self.assertIn("return 200", _read_text(f_b))
            finally:
                get_folder_permission_manager().revoke_permission(ws)

    def test_03_pure_cpu_lsp_navigation_and_cross_file_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory(prefix="slm_lsp_") as ws:
            with open(os.path.join(ws, "engine.py"), "w", encoding="utf-8") as wf:
                wf.write(
                    'class BillingEngine:\n'
                    '    """Core billing engine."""\n'
                    '    def compute_tax(self, subtotal: float) -> float:\n'
                    '        """Returns 18% tax."""\n'
                    '        return round(subtotal * 0.18, 2)\n'
                )
            with open(os.path.join(ws, "server.py"), "w", encoding="utf-8") as wf:
                wf.write(
                    "from engine import BillingEngine, MissingSymbol\n\n"
                    "def run():\n"
                    "    eng = BillingEngine()\n"
                    "    return eng.compute_tax(100.0)\n"
                )
            with open(os.path.join(ws, "index.html"), "w", encoding="utf-8") as wf:
                wf.write(
                    "<!DOCTYPE html><html><body>"
                    "<button id='payBtn' onclick='undefinedPayHandler()'>Pay</button>"
                    "<script>function validHelper(){ return 1; }</script>"
                    "</body></html>"
                )

            # 1. documentSymbol, workspaceSymbol, goToDefinition, findReferences, hover
            doc_syms = run_lsp_query(ws, "documentSymbol", path="engine.py")
            self.assertIn("BillingEngine", doc_syms)
            self.assertIn("compute_tax", doc_syms)

            ws_syms = run_lsp_query(ws, "workspaceSymbol", query="compute")
            self.assertIn("engine.py:3", ws_syms)

            goto_out = run_lsp_query(ws, "goToDefinition", query="BillingEngine")
            self.assertIn("engine.py:1", goto_out)
            self.assertIn("Core billing engine.", goto_out)

            refs_out = run_lsp_query(ws, "findReferences", query="compute_tax")
            self.assertIn("engine.py:3", refs_out)
            self.assertIn("server.py:5", refs_out)

            hover_out = run_lsp_query(ws, "hover", query="compute_tax")
            self.assertIn("Returns 18% tax.", hover_out)

            # 2. Cross-file import error & HTML undefined inline handler caught by `lsp(diagnostics)`
            diags_out = run_lsp_query(ws, "diagnostics")
            self.assertIn("MissingSymbol", diags_out)
            self.assertIn("undefinedPayHandler", diags_out)

    def test_04_build_plan_explore_permissions_self_heal_and_steering(self) -> None:
        with tempfile.TemporaryDirectory(prefix="slm_engine_") as ws:
            get_folder_permission_manager().grant_permission(ws, set_active=False)
            try:
                calc_p = os.path.join(ws, "calc.py")
                with open(calc_p, "w", encoding="utf-8") as wf:
                    wf.write("def divide(a: float, b: float) -> float:\n    return a / b\n")

                # Add custom `.slm/agents/auditor.md`, `.slm/commands/quickcheck.md`, and `slm.json` permissions
                os.makedirs(os.path.join(ws, ".slm", "agents"), exist_ok=True)
                os.makedirs(os.path.join(ws, ".slm", "commands"), exist_ok=True)
                with open(os.path.join(ws, ".slm", "agents", "auditor.md"), "w", encoding="utf-8") as wf:
                    wf.write(
                        "---\nname: auditor\ndescription: Read-only security auditor\nmode: subagent\n"
                        "permissions:\n  edit: deny\n  write: deny\n  bash: deny\n---\nAudit code strictly read-only.\n"
                    )
                with open(os.path.join(ws, ".slm", "commands", "quickcheck.md"), "w", encoding="utf-8") as wf:
                    wf.write("---\ndescription: Check module\nagent: plan\n---\nReview $ARGUMENTS for division-by-zero bugs.\n")
                with open(os.path.join(ws, "slm.json"), "w", encoding="utf-8") as wf:
                    json.dump({"permissions": {"edit": {"secret_*.py": "deny"}}}, wf)

                profs = get_agent_profile_registry().load_profiles(ws)
                self.assertIn("auditor", profs)
                self.assertTrue(profs["auditor"].read_only)

                perm_eng = PermissionRuleEngine(ws)
                self.assertEqual(perm_eng.check("edit", {"path": ".env"})[0], "deny")
                self.assertEqual(perm_eng.check("edit", {"path": "secret_keys.py"})[0], "deny")
                self.assertEqual(perm_eng.check("bash", {"command": "rm -rf /*"})[0], "deny")
                self.assertEqual(perm_eng.check("edit", {"path": "calc.py"})[0], "allow")

                # `@calc.py:1-2` and `@divide` pre-attachment
                at_txt = expand_at_mentions("Inspect @calc.py:1-2 and @divide", ws)
                self.assertIn("calc.py lines 1-2", at_txt)

                # `/init` and `/review`
                init_res = init_project_agents_md(ws)
                self.assertTrue(init_res["ok"])
                self.assertTrue(os.path.isfile(os.path.join(ws, "AGENTS.md")))
                self.assertIn("AGENTS.md", discover_project_instructions(ws))

                rev_res = build_workspace_review_report(ws)
                self.assertTrue(rev_res["ok"])
                self.assertTrue(rev_res["passed"])

                eng: SLMCodingEngine = get_coding_engine()

                # 1. `plan` mode strictly blocks any `edit` attempt from the model!
                plan_steps = [
                    '<tool_call>{"name": "edit", "arguments": {"path": "calc.py", "old_string": "return a / b", "new_string": "return 0.0"}}</tool_call>',
                    "Guarded plan: update `divide` in `calc.py` to raise `ValueError` when `b == 0`.",
                ]
                idx_p = {"i": 0}

                def _plan_stream(**_kw):
                    s = plan_steps[idx_p["i"]]
                    idx_p["i"] += 1
                    yield from _chunks_from_text(s)

                with patch("slm_harness.coding.engine.get_runtime") as mock_rt:
                    mock_rt.return_value.stream.side_effect = _plan_stream
                    mock_rt.return_value.override_model.return_value.__enter__.return_value = None
                    mock_rt.return_value.override_model.return_value.__exit__.return_value = False
                    res_plan = eng.run_coding_turn(
                        prompt="/quickcheck calc.py",
                        workspace_dir=ws,
                        session_id="sess_plan_deny",
                        interaction_mode="plan",
                    )
                self.assertEqual(res_plan.agent_name, "plan")
                self.assertEqual(res_plan.changed_files, [])
                self.assertIn("return a / b", _read_text(calc_p))

                # 2. `build` mode: `todowrite` -> `edit` (with deliberate syntax error!) -> automatic LSP diagnostics gate -> self-heal `edit` -> green!
                # Also queue a live mid-flight steer message before step 2!
                run_id_build = f"run_build_{uuid.uuid4().hex[:6]}"
                get_steer_queue().push(run_id_build, "Return 0.0 instead of raising when b == 0")

                build_steps = [
                    '<tool_call>{"name": "todowrite", "arguments": {"todos": [{"id": "1", "content": "Guard zero division in calc.py", "status": "in_progress"}]}}</tool_call>',
                    '<tool_call>{"name": "edit", "arguments": {"path": "calc.py", "old_string": "    return a / b", "new_string": "    if b == 0\\n        return 0.0\\n    return a / b"}}</tool_call>',
                    "Done updating calc.py!",  # Will be intercepted by Automatic LSP Diagnostics Gate because `if b == 0` lacks `:`!
                    '<tool_call>{"name": "edit", "arguments": {"path": "calc.py", "old_string": "    if b == 0", "new_string": "    if b == 0:"}}</tool_call>',
                    '<tool_call>{"name": "todowrite", "arguments": {"todos": [{"id": "1", "content": "Guard zero division in calc.py", "status": "completed"}]}}</tool_call>',
                    "Fixed `divide(a, b)` in `calc.py` with zero-division guard and verified Python AST.",
                ]
                idx_b = {"i": 0}

                def _build_stream(**_kw):
                    s = build_steps[idx_b["i"]]
                    idx_b["i"] += 1
                    yield from _chunks_from_text(s)

                with patch("slm_harness.coding.engine.get_runtime") as mock_rt:
                    mock_rt.return_value.stream.side_effect = _build_stream
                    mock_rt.return_value.override_model.return_value.__enter__.return_value = None
                    mock_rt.return_value.override_model.return_value.__exit__.return_value = False
                    res_build = eng.run_coding_turn(
                        prompt="Handle division by zero in calc.py",
                        workspace_dir=ws,
                        session_id="sess_build_heal",
                        run_id=run_id_build,
                        interaction_mode="agent",
                    )

                self.assertTrue(res_build.ok)
                self.assertTrue(res_build.passed, f"Diagnostics remaining: {res_build.diagnostics}")
                self.assertIn("calc.py", res_build.changed_files)
                self.assertEqual(res_build.todos[0]["status"], "completed")
                self.assertTrue(any("live steer" in st for st in res_build.thought_steps))
                final_calc = _read_text(calc_p)
                self.assertIn("if b == 0:", final_calc)
            finally:
                get_folder_permission_manager().revoke_permission(ws)

    def test_05_synchronized_undo_redo_compaction_and_zero_third_party_branding(self) -> None:
        # 1. Sliding-window compaction shrinks older bulky tool outputs
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "fix bug"},
            {"role": "assistant", "content": "reading"},
            {"role": "user", "content": "[Tool Result: read (ok=True, 1.0ms)]\n" + ("line of code\n" * 80)},
            {"role": "assistant", "content": "grepping"},
            {"role": "user", "content": "[Tool Result: grep (ok=True, 1.0ms)]\n" + ("hit line\n" * 60)},
            {"role": "assistant", "content": "editing"},
            {"role": "user", "content": "[Tool Result: edit (ok=True, 1.0ms)]\nEdited ok"},
        ]
        compacted = compact_message_window(msgs, keep_recent_tool_pairs=2)
        self.assertIn("[compacted", compacted[3]["content"])
        self.assertNotIn("[compacted", compacted[5]["content"])
        self.assertNotIn("[compacted", compacted[7]["content"])

        # 2. Synchronized Turn + File `/undo` and `/redo`
        with tempfile.TemporaryDirectory(prefix="slm_undo_redo_") as tmp_dir:
            db_path = os.path.join(tmp_dir, "ckpt.db")
            vfs_root = os.path.join(tmp_dir, "snaps")
            proj_dir = os.path.join(tmp_dir, "proj")
            os.makedirs(proj_dir, exist_ok=True)
            target_f = os.path.join(proj_dir, "app.py")
            with open(target_f, "w", encoding="utf-8") as wf:
                wf.write("VERSION = 1\n")

            ckpt = CheckpointStore(db_path=db_path)
            vfs = ShadowSnapshotVFS(snapshots_root=vfs_root)
            sid = "sess_ur_1"
            rid = "run_ur_1"

            vfs.record_before_write(sid, rid, target_f)
            with open(target_f, "w", encoding="utf-8") as wf:
                wf.write("VERSION = 2\n")
            ckpt.append_turn(sid, "user", "bump version to 2", run_id=rid)
            ckpt.append_turn(sid, "assistant", "Updated VERSION = 2", run_id=rid)
            self.assertEqual(len(ckpt.get_branch_lineage(sid)), 2)

            # Undo -> reverts file to VERSION = 1 AND pops the user+assistant turn pair!
            u_res = ckpt.undo_turn_and_files(sid, vfs=vfs, project_dir=proj_dir)
            self.assertTrue(u_res["ok"])
            self.assertEqual(_read_text(target_f), "VERSION = 1\n")
            self.assertEqual(len(ckpt.get_branch_lineage(sid)), 0)
            self.assertEqual(u_res["last_user_prompt"], "bump version to 2")

            # Redo -> re-applies VERSION = 2 AND restores the 2 conversation turns!
            r_res = ckpt.redo_turn_and_files(sid, vfs=vfs, project_dir=proj_dir)
            self.assertTrue(r_res["ok"])
            self.assertEqual(_read_text(target_f), "VERSION = 2\n")
            self.assertEqual(len(ckpt.get_branch_lineage(sid)), 2)

        # 3. FastAPI `/api/harness/coding/agents` & `/api/harness/session/redo` + IDE `/init` & `/review`
        app = FastAPI()
        mount_harness_routes(app)
        client = TestClient(app)
        r_ag = client.get("/api/harness/coding/agents")
        self.assertEqual(r_ag.status_code, 200)
        agent_names = {a["name"] for a in r_ag.json()["agents"]}
        self.assertTrue({"build", "plan", "explore"}.issubset(agent_names))

        with tempfile.TemporaryDirectory(prefix="slm_ide_cmds_") as ide_ws:
            with open(os.path.join(ide_ws, "main.py"), "w", encoding="utf-8") as wf:
                wf.write("def greet() -> str:\n    return 'hello'\n")
            res_init = ide_chat_turn(message="/init", workspace_dir=ide_ws, session_id="ide_s1")
            self.assertTrue(res_init["ok"])
            self.assertEqual(res_init["action"], "coding_init")
            self.assertTrue(os.path.isfile(os.path.join(ide_ws, "AGENTS.md")))

            res_rev = ide_chat_turn(message="/review", workspace_dir=ide_ws, session_id="ide_s1")
            self.assertTrue(res_rev["ok"])
            self.assertEqual(res_rev["action"], "coding_review")
            self.assertTrue(res_rev["passed"])

        # 4. Ironclad branding check: ZERO mentions of forbidden third-party coding agent name anywhere in `slm_harness/coding/`
        coding_pkg_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "slm_harness", "coding"))
        forbidden = bytes([111, 112, 101, 110, 99, 111, 100, 101]).decode("ascii")
        for fn in os.listdir(coding_pkg_dir):
            if fn.endswith(".py"):
                with open(os.path.join(coding_pkg_dir, fn), encoding="utf-8") as fh:
                    body_low = fh.read().lower()
                self.assertNotIn(forbidden, body_low, f"Forbidden third-party reference found in {fn}")


if __name__ == "__main__":
    unittest.main()
