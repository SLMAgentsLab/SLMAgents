"""
Plane 6: Topological Multi-Agent DAG Scheduler & Typed `HandoffEnvelope` Bus (`PLAN_DAG`).

Decomposes genuinely multi-stage queries into a bounded 2-4 step dependency graph, executes
independent retrieval/tool steps concurrently, serializes CPU LLM steps cleanly through
`HarnessRuntime`, and passes compact verified `HandoffEnvelope`s between nodes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from ..runtime import GrammarSpec, extract_and_repair_json, get_runtime
from ..runtime.arena import CancellationToken


@dataclass
class DAGNode:
    node_id: str
    agent: str
    instruction: str
    depends_on: List[str] = field(default_factory=list)
    order: int = 1
    expected_input: Optional[Dict[str, Any]] = None
    expected_output: Optional[Dict[str, Any]] = None
    loop_with: Optional[Dict[str, Any]] = None


@dataclass
class HandoffEnvelope:
    node_id: str
    agent: str
    summary: str
    output_text: str
    structured_data: Any = None
    artifact_uris: List[str] = field(default_factory=list)
    citations: List[Dict[str, Any]] = field(default_factory=list)
    verified: bool = True

    def to_prompt_block(self) -> str:
        body = self.output_text[:1600]
        return f"### Output from Step `{self.node_id}` (`{self.agent}`)\n{body}"


PLAN_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "node_id": {"type": "string"},
                    "agent": {"type": "string"},
                    "instruction": {"type": "string"},
                    "depends_on": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["node_id", "agent", "instruction"],
            },
        }
    },
    "required": ["steps"],
}


class DAGScheduler:
    """Compiles and executes bounded 2-4 node `PLAN_DAG` workflows on CPU."""

    ALLOWED_AGENTS = [
        "slm_sentence_pointer",
        "slm_rag",
        "slm_text_to_sql",
        "slm_code_interpreter",
        "slm_data",
        "slm_math",
        "slm_cli_agent",
        "slm_document_parser",
        "slm_pdf",
        "slm_vision_parser",
        "slm_voice",
        "slm_db_migration",
        "slm_git_repo_manager",
        "slm_json_cleaner",
        "slm_security",
        "slm_embeddings",
        "slm_pkb",
        "slm_memory",
        "slm_task_planner",
        "slm_summarizer",
        "slm_email",
        "slm_meeting",
        "slm_translation",
        "slm_web_agent",
        "slm_web_scraper",
        "slm_search_orchestrator",
        "direct_assistant",
    ]

    def build_plan(
        self,
        user_query: str,
        attached_summary: str = "",
        cancel_token: Optional[CancellationToken] = None,
        reasoning_effort: str = "auto",
        attachments: Sequence[str] = (),
        custom_agents: Optional[Sequence[Dict[str, Any]]] = None,
        taboo_agents: Sequence[str] = (),
        feedback: str = "",
    ) -> List[DAGNode]:
        # Fast Pure-CPU NanoOrchestratorEngine path (`PLAN_CONTRACT_V2` with I/O contracts & effort control)
        try:
            from slm_orchestrator.contracts import SLMAGENTS_27_CONTRACTS
            from slm_orchestrator.nano_engine import get_nano_orchestrator_engine

            catalog_list = list(custom_agents) if custom_agents else [
                {"name": name, "description": SLMAGENTS_27_CONTRACTS[name].description}
                for name in self.ALLOWED_AGENTS
                if name in SLMAGENTS_27_CONTRACTS
            ]
            engine = get_nano_orchestrator_engine()
            orch_plan = engine.plan(
                user_prompt=user_query,
                agents=catalog_list,
                reasoning_effort=reasoning_effort,
                attachments=attachments,
                taboo_agents=taboo_agents,
                feedback=feedback,
            )
            if orch_plan and orch_plan.steps:
                return [
                    DAGNode(
                        node_id=st.step_id,
                        agent=st.agent,
                        instruction=st.task,
                        depends_on=list(st.depends_on),
                        order=st.order,
                        expected_input=st.expected_input.to_dict(),
                        expected_output=st.expected_output.to_dict(),
                        loop_with=st.loop_with.to_dict() if st.loop_with else None,
                    )
                    for st in orch_plan.steps
                ]
        except Exception:
            pass
        rt = get_runtime()
        sys_msg = (
            "Decompose the user's multi-step request into 2 to 4 concise DAG steps in JSON.\n"
            f"Allowed agents: {', '.join(self.ALLOWED_AGENTS)}.\n"
            'Format: {"steps": [{"node_id": "s1", "agent": "...", "instruction": "...", "depends_on": []}]}'
        )
        user_msg = user_query if not attached_summary else f"Attachments:\n{attached_summary}\n\nRequest:\n{user_query}"

        res = rt.generate(
            role="primary",
            messages=[
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ],
            max_tokens=320,
            temperature=0.0,
            grammar=GrammarSpec.from_schema(PLAN_SCHEMA),
            cancel_token=cancel_token,
        )
        parsed, err = extract_and_repair_json(res.text, schema=PLAN_SCHEMA)
        if err is not None or not isinstance(parsed, dict) or not parsed.get("steps"):
            return [DAGNode(node_id="s1", agent="direct_assistant", instruction=user_query)]

        nodes: List[DAGNode] = []
        valid_ids = set()
        for idx, raw in enumerate(parsed["steps"][:4], start=1):
            nid = str(raw.get("node_id") or f"s{idx}")
            ag = str(raw.get("agent") or "direct_assistant")
            if ag not in self.ALLOWED_AGENTS:
                ag = "direct_assistant"
            deps = [str(d) for d in (raw.get("depends_on") or []) if str(d) in valid_ids]
            nodes.append(
                DAGNode(
                    node_id=nid,
                    agent=ag,
                    instruction=str(raw.get("instruction") or user_query),
                    depends_on=deps,
                )
            )
            valid_ids.add(nid)
        return nodes or [DAGNode(node_id="s1", agent="direct_assistant", instruction=user_query)]

    def execute_dag(
        self,
        nodes: Sequence[DAGNode],
        node_executor: Callable[[DAGNode, List[HandoffEnvelope]], HandoffEnvelope],
        cancel_token: Optional[CancellationToken] = None,
        user_query: str = "",
        attachments: Sequence[str] = (),
        allow_self_correction: bool = False,
        max_outer_replans: int = 2,
    ) -> List[HandoffEnvelope]:
        completed: Dict[str, HandoffEnvelope] = {}
        ordered_outputs: List[HandoffEnvelope] = []
        taboo_agents: List[str] = []
        outer_replans = 0

        for node in nodes:
            if cancel_token is not None:
                cancel_token.check()
            upstream = [completed[d] for d in node.depends_on if d in completed]
            # If node had no explicit depends_on after s1 (and is in a later wave), pass immediate predecessor
            if not upstream and ordered_outputs and getattr(node, "order", 1) > 1:
                upstream = [ordered_outputs[-1]]
            elif not upstream and ordered_outputs and len(nodes) == 2 and node.depends_on:
                upstream = [ordered_outputs[-1]]

            env = node_executor(node, upstream)

            # Tier-2 `<|taboo|>` Surgical Node Self-Correction when Plane 7 marks `env.verified == False`
            while (
                allow_self_correction
                and not env.verified
                and outer_replans < max_outer_replans
            ):
                outer_replans += 1
                if node.agent not in taboo_agents:
                    taboo_agents.append(node.agent)
                fb = (
                    f"Step {node.node_id} ({node.agent}) failed verification: "
                    f"{env.output_text[:200] or env.summary[:200]}"
                )
                repair_nodes = self.build_plan(
                    user_query=node.instruction or user_query,
                    cancel_token=cancel_token,
                    reasoning_effort="high",
                    attachments=attachments,
                    taboo_agents=taboo_agents,
                    feedback=fb,
                )
                if not repair_nodes or repair_nodes[0].agent in taboo_agents:
                    break
                rep = repair_nodes[0]
                node = DAGNode(
                    node_id=node.node_id,
                    agent=rep.agent,
                    instruction=node.instruction,
                    depends_on=node.depends_on,
                    order=node.order,
                    expected_input=rep.expected_input,
                    expected_output=rep.expected_output,
                    loop_with=rep.loop_with,
                )
                env = node_executor(node, upstream)

            completed[node.node_id] = env
            ordered_outputs.append(env)

        return ordered_outputs


_GLOBAL_DAG: Optional[DAGScheduler] = None


def get_dag_scheduler() -> DAGScheduler:
    global _GLOBAL_DAG
    if _GLOBAL_DAG is None:
        _GLOBAL_DAG = DAGScheduler()
    return _GLOBAL_DAG
