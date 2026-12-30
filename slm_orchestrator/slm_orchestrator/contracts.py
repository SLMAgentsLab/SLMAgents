"""
Typed I/O Contract Registry, `PLAN_CONTRACT_V2` Schema, Deterministic DAG Type-Checker,
and Two-Tier Plane 7 Output Verifier for `SLMAgents-NanoOrchestrator`.

Covers all 27 SLMAgents specialist packages + `direct_assistant` AND dynamically infers
I/O contracts for unseen external `{name, description}` agent catalogs.
"""

from __future__ import annotations

import json
import re
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


REASONING_EFFORT_LEVELS = ("low", "medium", "high")

# Token windows for `<|think|>...<|/think|>` enforced during SFT, GRPO, and benchmark gates
EFFORT_THINK_TOKEN_WINDOWS: Dict[str, Tuple[int, int]] = {
    "low": (0, 24),
    "medium": (28, 96),
    "high": (100, 250),
}


@dataclass(frozen=True)
class AgentContract:
    """Canonical capability and I/O type signature for a specialist or custom agent."""

    name: str
    description: str
    accepts: Tuple[str, ...]
    emits: str
    default_check: str = "non_empty_text"
    negative_boundaries: str = ""
    is_cpu_fast_non_llm: bool = False
    aliases: Tuple[str, ...] = ()

    def to_prompt_line(self, include_io_hints: bool = True) -> str:
        base = f"- {self.name}: {self.description}"
        if self.negative_boundaries:
            base += f" [Not for: {self.negative_boundaries}]"
        if include_io_hints:
            acc = "|".join(self.accepts)
            base += f" (in: {acc} -> out: {self.emits})"
        return base


@dataclass
class ExpectedInput:
    source: List[str] = field(default_factory=lambda: ["user_prompt"])
    type: str = "general_prompt"
    required_fields: List[str] = field(default_factory=lambda: ["query"])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": list(self.source),
            "type": self.type,
            "required_fields": list(self.required_fields),
        }

    @classmethod
    def from_dict(cls, raw: Any) -> "ExpectedInput":
        if not isinstance(raw, dict):
            return cls()
        src = raw.get("source", ["user_prompt"])
        if isinstance(src, str):
            src = [src]
        req = raw.get("required_fields") or raw.get("required") or ["query"]
        if isinstance(req, str):
            req = [req]
        return cls(
            source=[str(s) for s in src if str(s)],
            type=str(raw.get("type") or "general_prompt"),
            required_fields=[str(r) for r in req if str(r)],
        )


@dataclass
class ExpectedOutput:
    type: str = "direct_reply"
    required_fields: List[str] = field(default_factory=lambda: ["text"])
    check: str = "non_empty_text"
    max_inner_retries: int = 2

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type,
            "required_fields": list(self.required_fields),
            "check": self.check,
            "max_inner_retries": int(self.max_inner_retries),
        }

    @classmethod
    def from_dict(cls, raw: Any) -> "ExpectedOutput":
        if not isinstance(raw, dict):
            return cls()
        req = raw.get("required_fields") or raw.get("required") or ["text"]
        if isinstance(req, str):
            req = [req]
        return cls(
            type=str(raw.get("type") or "direct_reply"),
            required_fields=[str(r) for r in req if str(r)],
            check=str(raw.get("check") or "non_empty_text"),
            max_inner_retries=max(0, min(int(raw.get("max_inner_retries", 2)), 4)),
        )


@dataclass
class LoopSpec:
    """Bounded Generator <-> Critic loop between two agents."""

    critic_agent: str
    until_check: str = "critic_approved"
    max_rounds: int = 2

    def to_dict(self) -> Dict[str, Any]:
        return {
            "critic_agent": self.critic_agent,
            "until_check": self.until_check,
            "max_rounds": int(self.max_rounds),
        }

    @classmethod
    def from_dict(cls, raw: Any) -> Optional["LoopSpec"]:
        if not isinstance(raw, dict) or not raw.get("critic_agent"):
            return None
        return cls(
            critic_agent=str(raw["critic_agent"]),
            until_check=str(raw.get("until_check") or "critic_approved"),
            max_rounds=max(1, min(int(raw.get("max_rounds", 2)), 3)),
        )


@dataclass
class PlanStep:
    step_id: str
    order: int
    agent: str
    task: str
    depends_on: List[str] = field(default_factory=list)
    expected_input: ExpectedInput = field(default_factory=ExpectedInput)
    expected_output: ExpectedOutput = field(default_factory=ExpectedOutput)
    loop_with: Optional[LoopSpec] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_id": self.step_id,
            "order": int(self.order),
            "agent": self.agent,
            "depends_on": list(self.depends_on),
            "task": self.task,
            "expected_input": self.expected_input.to_dict(),
            "expected_output": self.expected_output.to_dict(),
            "loop_with": self.loop_with.to_dict() if self.loop_with else None,
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any], fallback_idx: int = 1) -> "PlanStep":
        sid = str(raw.get("step_id") or raw.get("node_id") or f"s{fallback_idx}")
        deps = raw.get("depends_on") or []
        if isinstance(deps, str):
            deps = [deps]
        return cls(
            step_id=sid,
            order=max(1, int(raw.get("order") or fallback_idx)),
            agent=str(raw.get("agent") or "direct_assistant"),
            task=str(raw.get("task") or raw.get("instruction") or ""),
            depends_on=[str(d) for d in deps if str(d)],
            expected_input=ExpectedInput.from_dict(raw.get("expected_input")),
            expected_output=ExpectedOutput.from_dict(raw.get("expected_output")),
            loop_with=LoopSpec.from_dict(raw.get("loop_with")),
        )


@dataclass
class OrchestratorPlan:
    mode: str = "plan_dag"
    steps: List[PlanStep] = field(default_factory=list)
    reasoning_effort: str = "medium"
    thinking_trace: str = ""
    confidence_margin: float = 1.0

    def to_plan_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "steps": [s.to_dict() for s in self.steps],
        }

    def to_json(self, indent: Optional[int] = None) -> str:
        return json.dumps(self.to_plan_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_dict(
        cls,
        raw: Dict[str, Any],
        reasoning_effort: str = "medium",
        thinking_trace: str = "",
        confidence_margin: float = 1.0,
    ) -> "OrchestratorPlan":
        raw_steps = raw.get("steps") or []
        steps = [
            PlanStep.from_dict(s, fallback_idx=i)
            for i, s in enumerate(raw_steps, start=1)
            if isinstance(s, dict)
        ]
        mode = str(raw.get("mode") or ("fast_direct" if len(steps) <= 1 else "plan_dag"))
        return cls(
            mode=mode,
            steps=steps,
            reasoning_effort=reasoning_effort,
            thinking_trace=thinking_trace,
            confidence_margin=confidence_margin,
        )


# JSON Schema for GBNF (`LlamaGrammar.from_json_schema`) and deterministic RFC 8259 validation
PLAN_CONTRACT_V2_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "mode": {"type": "string", "enum": ["fast_direct", "plan_dag", "evaluator_optimizer"]},
        "steps": {
            "type": "array",
            "minItems": 1,
            "maxItems": 6,
            "items": {
                "type": "object",
                "properties": {
                    "step_id": {"type": "string"},
                    "order": {"type": "integer"},
                    "agent": {"type": "string"},
                    "depends_on": {"type": "array", "items": {"type": "string"}},
                    "task": {"type": "string"},
                    "expected_input": {
                        "type": "object",
                        "properties": {
                            "source": {"type": "array", "items": {"type": "string"}},
                            "type": {"type": "string"},
                            "required_fields": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["source", "type", "required_fields"],
                    },
                    "expected_output": {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string"},
                            "required_fields": {"type": "array", "items": {"type": "string"}},
                            "check": {"type": "string"},
                            "max_inner_retries": {"type": "integer"},
                        },
                        "required": ["type", "required_fields", "check"],
                    },
                    "loop_with": {
                        "anyOf": [
                            {"type": "null"},
                            {
                                "type": "object",
                                "properties": {
                                    "critic_agent": {"type": "string"},
                                    "until_check": {"type": "string"},
                                    "max_rounds": {"type": "integer"},
                                },
                                "required": ["critic_agent", "until_check", "max_rounds"],
                            },
                        ]
                    },
                },
                "required": [
                    "step_id",
                    "order",
                    "agent",
                    "depends_on",
                    "task",
                    "expected_input",
                    "expected_output",
                ],
            },
        },
    },
    "required": ["mode", "steps"],
}


# Complete 27-Agent SLMAgents Contract Registry (+ direct_assistant)
SLMAGENTS_27_CONTRACTS: Dict[str, AgentContract] = {
    "slm_sentence_pointer": AgentContract(
        name="slm_sentence_pointer",
        description=(
            "SLMAgents-HSPNet generation-free pointer-offset extractive RAG: pinpoints exact verbatim "
            "clauses, thresholds, numbers, and character spans in policy or enterprise documents."
        ),
        accepts=("query_and_docs", "doc_sections", "ocr_text", "raw_text"),
        emits="verbatim_span",
        default_check="hspnet_conf_ge_030",
        negative_boundaries="multi-document abstract summarization, writing code, or live internet search",
        is_cpu_fast_non_llm=True,
        aliases=("SLMSentencePointer", "slm-hspnet-sentence-pointer", "SLMAgents-HSPNet", "HSPNet"),
    ),
    "slm_rag": AgentContract(
        name="slm_rag",
        description=(
            "Hybrid BM25 + dense vector generative RAG engine: retrieves across indexed multi-chunk "
            "knowledge bases and synthesizes multi-paragraph grounded answers with [1] citations."
        ),
        accepts=("query_and_docs", "doc_sections", "raw_text"),
        emits="cited_answer",
        default_check="rag_citations_ok",
        negative_boundaries="reading/editing local source code files (.py/.js) or running SQL queries",
        aliases=("SLMRag",),
    ),
    "slm_text_to_sql": AgentContract(
        name="slm_text_to_sql",
        description=(
            "Reasoning Text-to-SQL specialist powered by SLMAgents-Text2SQL-R1-1.5B: generates complex "
            "JOIN/GROUP BY/INSERT SQL queries from relational DDL schemas and verifies via SQLite EXPLAIN."
        ),
        accepts=("sql_request", "sanitized_json", "json_object", "stats_table"),
        emits="verified_sql_result",
        default_check="sqlite_explain_ok",
        negative_boundaries="raw CSV/Excel files without SQLite schema, or Alembic schema ALTER migrations",
        aliases=("SLMTextToSQL", "SLMAgents-Text2SQL-R1-1.5B"),
    ),
    "slm_code_interpreter": AgentContract(
        name="slm_code_interpreter",
        description=(
            "Sandboxed Python/JS coding & workspace file engineer: reads, inspects, creates, edits, "
            "refactors, and executes source code files (.py, .js, .html) with AST & unit-test self-repair."
        ),
        accepts=("code_spec", "workspace_file_request", "sanitized_json", "json_object", "ocr_text", "stats_table"),
        emits="executed_code_result",
        default_check="python_ast_exec_ok",
        negative_boundaries="indexed enterprise policy RAG or pure POSIX shell administration",
        aliases=("SLMCodeInterpreter", "CODING"),
    ),
    "slm_data": AgentContract(
        name="slm_data",
        description=(
            "Tabular CSV, TSV, Excel, and Parquet statistical data analyst: runs dataframe aggregations, "
            "outlier detection, cohort summaries, and tabular schema profiling."
        ),
        accepts=("tabular_file", "json_object", "sanitized_json", "extracted_dom_json"),
        emits="stats_table",
        default_check="dataframe_non_empty",
        negative_boundaries="relational SQLite DDL SQL generation or unstructured PDF reading",
        is_cpu_fast_non_llm=True,
        aliases=("SLMDataAnalyst",),
    ),
    "slm_math": AgentContract(
        name="slm_math",
        description=(
            "Exact symbolic algebra, calculus, linear algebra, probability, and equation solver verified "
            "deterministically via SymPy."
        ),
        accepts=("math_expression", "stats_table", "json_object"),
        emits="symbolic_math_result",
        default_check="sympy_verified",
        negative_boundaries="general software engineering or CSV file ingestion",
        is_cpu_fast_non_llm=True,
        aliases=("SLMMathAgent",),
    ),
    "slm_cli_agent": AgentContract(
        name="slm_cli_agent",
        description=(
            "Safe POSIX bash/zsh command translator & runner: handles find, tar/gzip, log inspection, "
            "permissions, process management, and local server startup with destructive-command blocking."
        ),
        accepts=("shell_goal", "executed_code_result"),
        emits="safe_cli_command",
        default_check="cli_blocklist_clean",
        negative_boundaries="writing multi-function Python/JS applications or git commit authorship",
        aliases=("SLMCLIAgent", "SLMCliAgent"),
    ),
    "slm_document_parser": AgentContract(
        name="slm_document_parser",
        description=(
            "Layout-aware structured document parser: extracts key-value JSON fields, invoice line items, "
            "resume entities, and tables from DOCX, PPTX, forms, or raw OCR text."
        ),
        accepts=("office_or_doc_file", "ocr_text", "doc_sections", "raw_text"),
        emits="json_object",
        default_check="valid_json_keys",
        negative_boundaries="open-ended conversational Q&A or raw image pixel OCR without vision parser",
        is_cpu_fast_non_llm=True,
        aliases=("SLMDocumentParser",),
    ),
    "slm_pdf": AgentContract(
        name="slm_pdf",
        description=(
            "Digital PDF reader & section extractor: parses embedded text layers, headings, and page "
            "citations from attached digital PDF reports and papers."
        ),
        accepts=("pdf_file",),
        emits="doc_sections",
        default_check="non_empty_text",
        negative_boundaries="scanned image-only PNG/JPG/scanned-PDF photos (use slm_vision_parser)",
        is_cpu_fast_non_llm=True,
        aliases=("SLMPDFChat",),
    ),
    "slm_vision_parser": AgentContract(
        name="slm_vision_parser",
        description=(
            "Local RapidOCR & multimodal vision analyzer: extracts text and visual layout from screenshots, "
            "receipt photos, scanned image PDFs, UI mockups, and error traceback images."
        ),
        accepts=("image_file", "scanned_pdf_file"),
        emits="ocr_text",
        default_check="non_empty_text",
        negative_boundaries="text-only prompts with no image or visual scan artifact",
        is_cpu_fast_non_llm=True,
        aliases=("SLMVisionParser",),
    ),
    "slm_voice": AgentContract(
        name="slm_voice",
        description=(
            "Offline quantized ONNX Whisper speech-to-text pipeline: transcribes WAV, MP3, and spoken "
            "audio recordings into clean timestamped text."
        ),
        accepts=("audio_file",),
        emits="transcript_text",
        default_check="non_empty_text",
        negative_boundaries="text-only requests without audio recordings",
        is_cpu_fast_non_llm=True,
        aliases=("SLMVoiceAgent",),
    ),
    "slm_db_migration": AgentContract(
        name="slm_db_migration",
        description=(
            "Database schema diffing & migration specialist: writes upgrade/rollback ALTER TABLE DDL and "
            "Alembic/Flyway migration scripts verified against SQLite."
        ),
        accepts=("ddl_diff_request", "sql_request", "ocr_text", "raw_text"),
        emits="migration_sql",
        default_check="sqlite_ddl_ok",
        negative_boundaries="SELECT analytics queries (use slm_text_to_sql) or CSV stats",
        aliases=("SLMDBMigrator",),
    ),
    "slm_git_repo_manager": AgentContract(
        name="slm_git_repo_manager",
        description=(
            "Git version-control specialist: summarizes git diffs, writes conventional commit messages, "
            "drafts PR changelogs, and resolves branch/rebase conflicts."
        ),
        accepts=("git_diff_or_goal", "executed_code_result"),
        emits="git_action_summary",
        default_check="non_empty_text",
        negative_boundaries="explaining generic version-control theory or writing application features",
        aliases=("SLMGitRepoManager",),
    ),
    "slm_json_cleaner": AgentContract(
        name="slm_json_cleaner",
        description=(
            "Deterministic & neural malformed JSON repair specialist: fixes trailing commas, unescaped "
            "quotes, truncated brackets, and coerces noisy text into strict RFC 8259 JSON schemas."
        ),
        accepts=("malformed_json_or_text", "raw_text", "extracted_dom_json", "ocr_text"),
        emits="json_object",
        default_check="rfc8259_schema_ok",
        negative_boundaries="prompts without JSON payloads or JSON target schemas",
        is_cpu_fast_non_llm=True,
        aliases=("SLMJSONCleaner", "SLMJsonCleaner"),
    ),
    "slm_security": AgentContract(
        name="slm_security",
        description=(
            "PII/secret scrubber & OWASP security auditor: redacts Luhn payment cards, SSNs, API/HF/AWS "
            "tokens, and audits code or prompts for SQLi, XSS, and command injection."
        ),
        accepts=(
            "any_payload",
            "raw_text",
            "ocr_text",
            "json_object",
            "doc_sections",
            "executed_code_result",
            "transcript_text",
        ),
        emits="sanitized_json",
        default_check="zero_pii_leaks",
        negative_boundaries="general coding tasks without security audit or PII redaction requirement",
        is_cpu_fast_non_llm=True,
        aliases=("SLMSecurityAudit",),
    ),
    "slm_embeddings": AgentContract(
        name="slm_embeddings",
        description=(
            "Batched quantized ONNX dense vector embedding generator & pairwise cosine similarity scorer."
        ),
        accepts=("text_list", "raw_text"),
        emits="embedding_vectors",
        default_check="vector_shape_ok",
        negative_boundaries="writing prose tutorials about how vector databases work (use direct_assistant)",
        is_cpu_fast_non_llm=True,
        aliases=("SLMEmbeddingsServer",),
    ),
    "slm_pkb": AgentContract(
        name="slm_pkb",
        description=(
            "Personal Knowledge Base (Obsidian / Logseq / Markdown vault) indexer with neural semantic "
            "backlink & Zettelkasten graph discovery."
        ),
        accepts=("markdown_notes", "summary_markdown", "action_decision_table"),
        emits="pkb_backlink_graph",
        default_check="non_empty_text",
        negative_boundaries="enterprise policy span lookup or Python source repository editing",
        aliases=("SLMPKBAgent", "SLMPkbAgent"),
    ),
    "slm_memory": AgentContract(
        name="slm_memory",
        description=(
            "Isolated SQLite WAL cross-session episodic memory manager: stores and recalls user "
            "preferences, standing directives, and persistent entity facts."
        ),
        accepts=("memory_fact_or_query", "summary_markdown"),
        emits="memory_record",
        default_check="non_empty_text",
        negative_boundaries="stateless factual Q&A or PDF document extraction",
        is_cpu_fast_non_llm=True,
        aliases=("SLMMemoryManager",),
    ),
    "slm_task_planner": AgentContract(
        name="slm_task_planner",
        description=(
            "Strategic technical project architect: decomposes high-level product or engineering goals "
            "into multi-phase milestone roadmaps, deliverables, and work breakdown structures."
        ),
        accepts=("project_goal", "multi_source_digest"),
        emits="milestone_roadmap",
        default_check="non_empty_text",
        negative_boundaries="directly writing and executing code scripts (use slm_code_interpreter)",
        aliases=("SLMTaskPlanner",),
    ),
    "slm_summarizer": AgentContract(
        name="slm_summarizer",
        description=(
            "Single-pass & Map-Reduce hierarchical document summarizer: condenses long articles, reports, "
            "and RAG digests into concise executive bullet summaries."
        ),
        accepts=("long_text", "doc_sections", "multi_source_digest", "cited_answer", "transcript_text", "verbatim_span", "stats_table", "json_object"),
        emits="summary_markdown",
        default_check="non_empty_text",
        negative_boundaries="speaker-by-speaker meeting action tables (use slm_meeting) or exact number lookup",
        aliases=("SLMSummarizer",),
    ),
    "slm_email": AgentContract(
        name="slm_email",
        description=(
            "PII-aware email assistant: triages inbox threads, detects phishing, and drafts formal "
            "outbound emails, subject lines, and stakeholder updates."
        ),
        accepts=(
            "email_context",
            "sanitized_json",
            "json_object",
            "verified_sql_result",
            "summary_markdown",
            "action_decision_table",
            "stats_table",
            "translated_text",
            "symbolic_math_result",
        ),
        emits="email_draft",
        default_check="non_empty_email",
        negative_boundaries="non-email summaries or general chat responses",
        aliases=("SLMEmail", "SLMEmailAssistant"),
    ),
    "slm_meeting": AgentContract(
        name="slm_meeting",
        description=(
            "Speaker-attributed meeting transcript analyzer: extracts structured Markdown tables of "
            "action items, owners, deadlines, and key decisions."
        ),
        accepts=("speaker_transcript", "transcript_text"),
        emits="action_decision_table",
        default_check="markdown_table_ok",
        negative_boundaries="generic single-author article summarization (use slm_summarizer)",
        aliases=("SLMMeetingAssistant", "SLMMeetingSummarizer"),
    ),
    "slm_translation": AgentContract(
        name="slm_translation",
        description=(
            "Offline multilingual translator across global and Indian languages (Hindi, Tamil, Telugu, "
            "Spanish, French, German, Japanese, Chinese, Arabic)."
        ),
        accepts=("source_text", "raw_text", "summary_markdown", "email_draft", "doc_sections", "cited_answer", "sanitized_json", "json_object"),
        emits="translated_text",
        default_check="non_empty_text",
        negative_boundaries="programming language transpilation (Python to JS -> use slm_code_interpreter)",
        aliases=("SLMTranslationHub",),
    ),
    "slm_web_agent": AgentContract(
        name="slm_web_agent",
        description=(
            "Headless Playwright interactive browser agent: navigates live URLs, clicks buttons, fills "
            "forms, and executes multi-step stateful web UI workflows."
        ),
        accepts=("browser_workflow_goal",),
        emits="browser_dom_result",
        default_check="non_empty_text",
        negative_boundaries="building local HTML/JS web apps (use slm_code_interpreter) or static HTML parsing",
        aliases=("SLMWebAgent",),
    ),
    "slm_web_scraper": AgentContract(
        name="slm_web_scraper",
        description=(
            "Static HTML & DOM structured extractor: strips boilerplate markup and extracts tables, links, "
            "prices, and schema-aligned JSON from HTML or single web pages."
        ),
        accepts=("html_or_url", "browser_dom_result"),
        emits="extracted_dom_json",
        default_check="valid_json_keys",
        negative_boundaries="interactive multi-click login workflows (use slm_web_agent)",
        is_cpu_fast_non_llm=True,
        aliases=("SLMWebScraper",),
    ),
    "slm_search_orchestrator": AgentContract(
        name="slm_search_orchestrator",
        description=(
            "Multi-query live internet research orchestrator: decomposes open web research questions, "
            "queries live search sources, and synthesizes verified multi-source briefings."
        ),
        accepts=("live_research_query",),
        emits="multi_source_digest",
        default_check="non_empty_text",
        negative_boundaries="searching local codebase files (use slm_code_interpreter) or local indexed RAG docs",
        aliases=("SLMSearchOrchestrator",),
    ),
    "slm_orchestrator": AgentContract(
        name="slm_orchestrator",
        description=(
            "Meta multi-agent router & DAG workflow coordinator across specialist agents."
        ),
        accepts=("multi_agent_goal",),
        emits="orchestration_plan",
        default_check="non_empty_text",
        negative_boundaries="leaf-level domain execution when a direct specialist exists",
        aliases=("SLMOrchestrator",),
    ),
    "direct_assistant": AgentContract(
        name="direct_assistant",
        description=(
            "General conversational & conceptual assistant inside slm_harness: handles greetings, "
            "conceptual explanations, comparisons, tutorials, brainstorming, and direct answers when "
            "no external file, database, execution sandbox, or specialist tool is required."
        ),
        accepts=("general_prompt", "any_payload", "summary_markdown", "verbatim_span", "stats_table"),
        emits="direct_reply",
        default_check="non_empty_text",
        negative_boundaries="executing local code, querying SQLite files, OCR, or live web scraping",
        aliases=("SLMGeneralAssistant", "SLMAssistant", "GENERAL", "slm_harness"),
    ),
}


# Lookup index mapping every canonical name and alias (case-insensitive) -> canonical key
_ALIAS_TO_CANONICAL: Dict[str, str] = {}
for _canon_key, _contract in SLMAGENTS_27_CONTRACTS.items():
    _ALIAS_TO_CANONICAL[_canon_key.lower()] = _canon_key
    _ALIAS_TO_CANONICAL[_canon_key.lower().replace("_", "")] = _canon_key
    for _al in _contract.aliases:
        _ALIAS_TO_CANONICAL[_al.lower()] = _canon_key
        _ALIAS_TO_CANONICAL[_al.lower().replace("_", "").replace("-", "")] = _canon_key


def resolve_canonical_agent_name(name: str) -> Optional[str]:
    """Resolves an `slm_*` or PascalCase `SLM*` alias to its canonical 27-agent key if known."""
    if not name:
        return None
    key = name.strip().lower()
    if key in _ALIAS_TO_CANONICAL:
        return _ALIAS_TO_CANONICAL[key]
    compact = key.replace("_", "").replace("-", "")
    return _ALIAS_TO_CANONICAL.get(compact)


def infer_contract_from_description(
    name: str,
    description: str,
    accepts: Optional[Sequence[str]] = None,
    emits: Optional[str] = None,
    default_check: Optional[str] = None,
) -> AgentContract:
    """
    Resolves known SLMAgents contracts OR dynamically infers I/O types for unseen custom agents
    purely from `{name, description}` so custom external catalogs get full type-chain verification.
    """
    canon = resolve_canonical_agent_name(name)
    if canon and canon in SLMAGENTS_27_CONTRACTS and not accepts and not emits:
        base = SLMAGENTS_27_CONTRACTS[canon]
        return AgentContract(
            name=name,
            description=description or base.description,
            accepts=base.accepts,
            emits=base.emits,
            default_check=default_check or base.default_check,
            negative_boundaries=base.negative_boundaries,
            is_cpu_fast_non_llm=base.is_cpu_fast_non_llm,
            aliases=base.aliases,
        )

    text = f"{name} {description}".lower()
    inferred_accepts: List[str] = list(accepts) if accepts else []
    inferred_emits: str = emits or ""
    inferred_check: str = default_check or "non_empty_text"

    if not inferred_accepts:
        if any(w in text for w in ("image", "ocr", "screenshot", "photo", "png", "vision")):
            inferred_accepts.append("image_file")
        if any(w in text for w in ("audio", "voice", "speech", "wav", "mp3", "transcrib")):
            inferred_accepts.append("audio_file")
        if any(w in text for w in ("pdf", "invoice", "contract", "document", "docx")):
            inferred_accepts.extend(["pdf_file", "office_or_doc_file", "ocr_text", "raw_text"])
        if any(w in text for w in ("csv", "excel", "tabular", "spreadsheet", "dataframe", "parquet")):
            inferred_accepts.extend(["tabular_file", "json_object"])
        if any(w in text for w in ("sql", "database", "sqlite", "postgres", "table", "ddl", "ledger")):
            inferred_accepts.extend(["sql_request", "sanitized_json", "json_object"])
        if any(w in text for w in ("json", "schema", "payload", "api", "webhook")):
            inferred_accepts.extend(["json_object", "sanitized_json", "raw_text"])
        if any(w in text for w in ("email", "notify", "slack", "message", "ticket", "outreach")):
            inferred_accepts.extend(["email_context", "sanitized_json", "json_object", "summary_markdown"])
        if not inferred_accepts:
            inferred_accepts = ["general_prompt", "any_payload", "raw_text", "json_object"]

    if not inferred_emits:
        if any(w in text for w in ("redact", "scrub", "pii", "mask", "sanitize", "compliance", "audit")):
            inferred_emits = "sanitized_json"
            inferred_check = "zero_pii_leaks"
        elif any(w in text for w in ("ocr", "transcrib", "extract text")):
            inferred_emits = "ocr_text"
        elif any(w in text for w in ("sql", "query", "insert", "database")):
            inferred_emits = "verified_sql_result"
            inferred_check = "sqlite_explain_ok"
        elif any(w in text for w in ("parse", "json", "structur", "field", "clean")):
            inferred_emits = "json_object"
            inferred_check = "valid_json_keys"
        elif any(w in text for w in ("code", "python", "script", "implement", "program", "test")):
            inferred_emits = "executed_code_result"
            inferred_check = "python_ast_exec_ok"
        elif any(w in text for w in ("email", "reply", "draft", "newsletter")):
            inferred_emits = "email_draft"
            inferred_check = "non_empty_email"
        elif any(w in text for w in ("summar", "tldr", "digest", "brief")):
            inferred_emits = "summary_markdown"
        elif any(w in text for w in ("csv", "stat", "metric", "chart", "forecast", "analy")):
            inferred_emits = "stats_table"
        else:
            inferred_emits = "direct_reply"

    dedup_acc = tuple(dict.fromkeys(inferred_accepts))
    return AgentContract(
        name=name,
        description=description,
        accepts=dedup_acc,
        emits=inferred_emits,
        default_check=inferred_check,
    )


def normalize_agent_catalog(agents: Sequence[Dict[str, Any]]) -> Dict[str, AgentContract]:
    """Converts a caller-provided `agents` list into an ordered `{agent_name: AgentContract}` map."""
    catalog: Dict[str, AgentContract] = {}
    for entry in agents:
        name = str(entry.get("name", "")).strip()
        if not name:
            continue
        desc = str(entry.get("description", "")).strip()
        catalog[name] = infer_contract_from_description(
            name=name,
            description=desc,
            accepts=entry.get("accepts"),
            emits=entry.get("emits"),
            default_check=entry.get("default_check"),
        )
    return catalog


# Type-compatibility equivalence families for `<0.2 ms` I/O dataflow verification
_TEXT_COMPATIBLE_TYPES: Set[str] = {
    "raw_text",
    "ocr_text",
    "doc_sections",
    "transcript_text",
    "verbatim_span",
    "cited_answer",
    "summary_markdown",
    "multi_source_digest",
    "translated_text",
    "source_text",
    "long_text",
    "direct_reply",
    "milestone_roadmap",
    "git_action_summary",
    "browser_dom_result",
    "symbolic_math_result",
}

_JSON_STRUCTURED_TYPES: Set[str] = {
    "json_object",
    "sanitized_json",
    "extracted_dom_json",
    "stats_table",
    "verified_sql_result",
    "action_decision_table",
}


def are_io_types_compatible(emitted_type: str, consumer_contract: AgentContract, explicit_input_type: str = "") -> bool:
    """Checks whether `producer.expected_output.type` satisfies `consumer` input expectations."""
    e = (emitted_type or "").strip().lower()
    exp_in = (explicit_input_type or "").strip().lower()
    accepted = {a.lower() for a in consumer_contract.accepts}

    if "any_payload" in accepted or "general_prompt" in accepted:
        return True
    if e in accepted:
        return True
    if exp_in and exp_in == e:
        return True
    if e in _JSON_STRUCTURED_TYPES and (accepted & _JSON_STRUCTURED_TYPES or "sql_request" in accepted or "email_context" in accepted or "code_spec" in accepted):
        return True
    if e in _TEXT_COMPATIBLE_TYPES and (
        accepted & _TEXT_COMPATIBLE_TYPES
        or "query_and_docs" in accepted
        or "malformed_json_or_text" in accepted
        or "speaker_transcript" in accepted
        or "email_context" in accepted
        or "code_spec" in accepted
        or "markdown_notes" in accepted
        or "memory_fact_or_query" in accepted
    ):
        return True
    return False


def suggest_bridge_agent(
    emitted_type: str,
    consumer_contract: AgentContract,
    catalog: Dict[str, AgentContract],
) -> Optional[str]:
    """Finds a single bridge agent in `catalog` whose input accepts `emitted_type` and output feeds `consumer`."""
    for cand_name, cand in catalog.items():
        if cand_name == consumer_contract.name:
            continue
        if are_io_types_compatible(emitted_type, cand) and are_io_types_compatible(cand.emits, consumer_contract):
            return cand_name
    return None


@dataclass
class PlanVerificationResult:
    valid: bool
    errors: List[str] = field(default_factory=list)
    suggested_bridges: List[Tuple[str, str, str]] = field(default_factory=list)
    execution_waves: List[List[str]] = field(default_factory=list)


def compute_execution_waves(steps: Sequence[PlanStep]) -> Tuple[bool, List[List[str]], List[str]]:
    """
    Runs Kahn's topological sort on `steps` to verify acyclicity and group independent steps
    into concurrent execution waves (`order = 1, 2, ...`).
    """
    if not steps:
        return False, [], ["Plan contains zero steps."]

    id_to_step: Dict[str, PlanStep] = {}
    errors: List[str] = []
    for s in steps:
        if s.step_id in id_to_step:
            errors.append(f"Duplicate step_id '{s.step_id}'.")
        id_to_step[s.step_id] = s

    in_degree: Dict[str, int] = {s.step_id: 0 for s in steps}
    dependents: Dict[str, List[str]] = {s.step_id: [] for s in steps}

    for s in steps:
        for dep in s.depends_on:
            if dep not in id_to_step:
                errors.append(f"Step '{s.step_id}' depends_on unknown step '{dep}'.")
                continue
            if dep == s.step_id:
                errors.append(f"Step '{s.step_id}' has a self-dependency cycle.")
                continue
            in_degree[s.step_id] += 1
            dependents[dep].append(s.step_id)

    if errors:
        return False, [], errors

    queue = deque([sid for sid, deg in in_degree.items() if deg == 0])
    waves: List[List[str]] = []
    visited_count = 0

    while queue:
        current_wave = list(queue)
        queue.clear()
        waves.append(current_wave)
        visited_count += len(current_wave)
        for sid in current_wave:
            for child in dependents[sid]:
                in_degree[child] -= 1
                if in_degree[child] == 0:
                    queue.append(child)

    if visited_count != len(steps):
        return False, [], ["Cycle detected in step `depends_on` graph."]

    return True, waves, []


def verify_orchestrator_plan(
    plan: OrchestratorPlan,
    catalog: Dict[str, AgentContract],
    taboo_agents: Sequence[str] = (),
) -> PlanVerificationResult:
    """
    `<0.2 ms` deterministic validator checking agent membership, `<|taboo|>` compliance,
    DAG acyclicity, wave ordering, `loop_with` critic validity, and I/O type-chain compatibility.
    """
    errors: List[str] = []
    bridges: List[Tuple[str, str, str]] = []
    taboo_set = {t.strip() for t in taboo_agents if t}

    if not plan.steps:
        return PlanVerificationResult(valid=False, errors=["Empty steps array in plan."])

    for s in plan.steps:
        if s.agent not in catalog:
            errors.append(f"Step '{s.step_id}' references agent '{s.agent}' outside provided catalog.")
        if s.agent in taboo_set:
            errors.append(f"Step '{s.step_id}' selected taboo/previously-failed agent '{s.agent}'.")
        if s.loop_with is not None:
            if s.loop_with.critic_agent not in catalog:
                errors.append(
                    f"Step '{s.step_id}' loop_with references unknown critic_agent '{s.loop_with.critic_agent}'."
                )
            if s.loop_with.critic_agent == s.agent:
                errors.append(f"Step '{s.step_id}' loop_with critic_agent must differ from producer agent.")

    acyclic, waves, topo_errors = compute_execution_waves(plan.steps)
    errors.extend(topo_errors)
    if not acyclic:
        return PlanVerificationResult(valid=False, errors=errors)

    # Normalize wave order indices and verify producer -> consumer I/O type compatibility
    id_to_step = {s.step_id: s for s in plan.steps}
    step_wave_idx: Dict[str, int] = {}
    for w_idx, wave_sids in enumerate(waves, start=1):
        for sid in wave_sids:
            step_wave_idx[sid] = w_idx
            id_to_step[sid].order = w_idx

    for s in plan.steps:
        consumer_contract = catalog.get(s.agent)
        if consumer_contract is None:
            continue
        # Also verify explicit `$sX.output` references inside `expected_input.source`
        referenced_upstreams = set(s.depends_on)
        for src in s.expected_input.source:
            m = re.match(r"^\$(s\d+)\b", str(src).strip())
            if m:
                ref_id = m.group(1)
                if ref_id not in id_to_step:
                    errors.append(f"Step '{s.step_id}' expected_input references non-existent '${ref_id}'.")
                elif step_wave_idx.get(ref_id, 999) >= step_wave_idx.get(s.step_id, 0):
                    errors.append(
                        f"Step '{s.step_id}' references '${ref_id}' without listing '{ref_id}' in depends_on."
                    )
                else:
                    referenced_upstreams.add(ref_id)

        for dep_id in referenced_upstreams:
            prod_step = id_to_step.get(dep_id)
            if prod_step is None:
                continue
            emitted = prod_step.expected_output.type
            if not are_io_types_compatible(emitted, consumer_contract, s.expected_input.type):
                bridge = suggest_bridge_agent(emitted, consumer_contract, catalog)
                errors.append(
                    f"I/O type mismatch on edge {dep_id} ({prod_step.agent} -> '{emitted}') "
                    f"to {s.step_id} ({s.agent} expects {consumer_contract.accepts})."
                )
                if bridge:
                    bridges.append((dep_id, bridge, s.step_id))

    return PlanVerificationResult(
        valid=(len(errors) == 0),
        errors=errors,
        suggested_bridges=bridges,
        execution_waves=waves,
    )


# PII / Secret patterns for Plane 7 `zero_pii_leaks` contract verification
_PII_SECRET_RE = re.compile(
    r"(?:\bsk-[A-Za-z0-9]{20,}\b|\bhf_[A-Za-z0-9]{20,}\b|\bAKIA[0-9A-Z]{16}\b|"
    r"\b\d{3}-\d{2}-\d{4}\b|\b(?:\d[ -]*?){15,16}\b)"
)


@dataclass
class StepOutputCheckResult:
    passed: bool
    failure_scope: str = "none"  # "none" | "inner_retry" | "outer_replan"
    reason: str = ""


def verify_step_actual_output(step: PlanStep, actual_output: Any) -> StepOutputCheckResult:
    """
    Plane 7 deterministic step-contract evaluator.
    Classifies failures into:
      - `inner_retry`: syntax/format/schema/SQL repairable inside the same specialist (Tier 1)
      - `outer_replan`: modality mismatch, low HSPNet span confidence, or wrong specialist capability (Tier 2)
    """
    if actual_output is None:
        return StepOutputCheckResult(False, "outer_replan", "Agent returned None output.")

    # Structured error dict or explicit modality/capability rejection -> immediate outer replan
    if isinstance(actual_output, dict):
        if actual_output.get("modality_mismatch") or actual_output.get("wrong_specialist"):
            return StepOutputCheckResult(
                False,
                "outer_replan",
                str(actual_output.get("error") or "Specialist reported modality/capability mismatch."),
            )
        if step.expected_output.check == "hspnet_conf_ge_030":
            conf = float(actual_output.get("confidence", actual_output.get("span_confidence", 1.0)))
            ans = str(actual_output.get("answer", actual_output.get("text", ""))).strip()
            if conf < 0.30 or not ans:
                return StepOutputCheckResult(
                    False,
                    "outer_replan",
                    f"SLMAgents-HSPNet span confidence {conf:.2f} < 0.30 (needs multi-chunk synthesis via slm_rag).",
                )

    text = json.dumps(actual_output, ensure_ascii=False) if isinstance(actual_output, (dict, list)) else str(actual_output)
    stripped = text.strip()

    if stripped.startswith(("MODALITY_ERROR:", "UNSUPPORTED_INPUT:", "NO_TEXT_LAYER:")):
        return StepOutputCheckResult(False, "outer_replan", stripped)

    if not stripped or stripped.startswith("ERROR:"):
        return StepOutputCheckResult(False, "inner_retry", stripped or "Empty output string.")

    chk = step.expected_output.check
    if chk in ("valid_json_keys", "rfc8259_schema_ok"):
        parsed = actual_output if isinstance(actual_output, dict) else None
        if parsed is None:
            try:
                clean_s = stripped.replace("```json", "").replace("```", "").strip()
                obj = json.loads(clean_s)
                parsed = obj if isinstance(obj, dict) else {"items": obj}
            except Exception as exc:
                return StepOutputCheckResult(False, "inner_retry", f"Invalid JSON output: {exc}")
        missing = [
            k for k in step.expected_output.required_fields
            if k not in ("text", "json", "result") and k not in parsed
        ]
        if missing:
            return StepOutputCheckResult(False, "inner_retry", f"JSON output missing required keys: {missing}")

    elif chk == "zero_pii_leaks":
        if _PII_SECRET_RE.search(stripped):
            return StepOutputCheckResult(False, "inner_retry", "Unredacted PII or secret token detected in output.")

    elif chk == "sqlite_explain_ok":
        up = stripped.upper()
        if "SQLITE_ERROR" in up or "NO SUCH TABLE" in up or "SYNTAX ERROR" in up:
            scope = "outer_replan" if "NOT A DATABASE" in up or "CSV_INPUT" in up else "inner_retry"
            return StepOutputCheckResult(False, scope, f"SQLite verification failed: {stripped[:180]}")

    elif chk == "python_ast_exec_ok":
        if "SyntaxError:" in stripped or "Traceback (most recent call last):" in stripped:
            return StepOutputCheckResult(False, "inner_retry", f"Python execution traceback: {stripped[:180]}")

    elif chk == "non_empty_email":
        if len(stripped) < 15:
            return StepOutputCheckResult(False, "inner_retry", "Email draft too short.")

    elif chk == "markdown_table_ok":
        if "|" not in stripped and "action" not in stripped.lower():
            return StepOutputCheckResult(False, "inner_retry", "Expected structured action/decision table.")

    return StepOutputCheckResult(True, "none", "ok")
