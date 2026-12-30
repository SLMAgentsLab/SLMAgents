"""
5-Stage Dataset Builder, Public HF Converter, 351-Pair Lexical-Trap & Multi-Effort DAG
Synthesizer, Weak Supervision Programming (`WSP`) Disjoint Adversarial Bag Builder,
$K!$ Candidate-Order Permuter, 3-Round Hard-Negative Confusion Miner,
and `uint16` Binary Shard Packer for `SLMAgents-NanoOrchestrator`.
"""

from __future__ import annotations

import json
import os
import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .contracts import (
    REASONING_EFFORT_LEVELS,
    SLMAGENTS_27_CONTRACTS,
    ExpectedInput,
    ExpectedOutput,
    LoopSpec,
    OrchestratorPlan,
    PlanStep,
    infer_contract_from_description,
)
from .nano_architecture import (
    format_orchestrator_prompt,
    format_orchestrator_target,
)
from .wsp_orchestrator import build_wsp_token_targets_for_prompt


STAGE1_PRETRAIN_HF_SOURCES: List[Dict[str, Any]] = [
    {"repo_id": "HuggingFaceTB/smollm-corpus", "subset": "cosmopedia-v2", "weight": 0.20, "text_col": "text"},
    {"repo_id": "HuggingFaceTB/smollm-corpus", "subset": "fineweb-edu-dedup", "weight": 0.15, "text_col": "text"},
    {"repo_id": "HuggingFaceTB/smollm-corpus", "subset": "python-edu", "weight": 0.10, "text_col": "text"},
    {"repo_id": "PleIAs/SYNTH", "subset": None, "weight": 0.30, "text_col": "synthetic_reasoning"},
    {"repo_id": "bigcode/the-stack-v2-dedup", "subset": None, "weight": 0.25, "text_col": "content"},
]

STAGE2_MIDTRAIN_HF_SOURCES: List[Dict[str, Any]] = [
    {"repo_id": "Agent-Ark/Toucan-1.5M", "subset": None, "weight": 0.35},
    {"repo_id": "open-thoughts/OpenThoughts-Agent-SFT-100K", "subset": None, "weight": 0.25},
    {"repo_id": "nvidia/Nemotron-Post-Training-Dataset-v1", "subset": None, "weight": 0.20},
    {"repo_id": "microsoft/orca-agentinstruct-1M-v1", "subset": None, "weight": 0.20},
]

STAGE3_PUBLIC_TOOL_HF_SOURCES: List[Dict[str, Any]] = [
    {"repo_id": "Salesforce/xlam-function-calling-60k", "max_rows": 60000},
    {"repo_id": "Team-ACE/ToolACE", "max_rows": 26000},
    {"repo_id": "Salesforce/APIGen-MT-5k", "max_rows": 5000},
    {"repo_id": "NousResearch/hermes-function-calling-v1", "max_rows": 11000},
    {"repo_id": "nvidia/When2Call", "max_rows": 28000},
    {"repo_id": "glaiveai/glaive-function-calling-v2", "max_rows": 30000},
]


def is_typed_schema_or_workflow_code(text: str) -> bool:
    if not text or len(text) < 120:
        return False
    cues = (
        '"$schema"',
        '"properties":',
        "openapi:",
        "BaseModel",
        "@dataclass",
        "TypedDict",
        "CREATE TABLE",
        "depends_on",
        "topological",
        "StateMachine",
    )
    return sum(1 for c in cues if c in text) >= 2


@dataclass
class OrchestratorSFTExample:
    example_id: str
    category: str
    reasoning_effort: str
    agents: List[Dict[str, Any]]
    user_prompt: str
    plan: OrchestratorPlan
    thinking_trace: str
    attachments: List[str] = field(default_factory=list)
    taboo_agents: List[str] = field(default_factory=list)
    feedback: str = ""
    include_io_hints: bool = True

    def build_prompt_and_target(self) -> Tuple[str, str]:
        p = format_orchestrator_prompt(
            user_prompt=self.user_prompt,
            agents=self.agents,
            reasoning_effort=self.reasoning_effort,
            attachments=self.attachments,
            taboo_agents=self.taboo_agents,
            feedback=self.feedback,
            include_io_hints=self.include_io_hints,
        )
        t = format_orchestrator_target(self.thinking_trace, self.plan)
        return p, t

    def to_jsonl_dict(self) -> Dict[str, Any]:
        p, t = self.build_prompt_and_target()
        return {
            "example_id": self.example_id,
            "category": self.category,
            "reasoning_effort": self.reasoning_effort,
            "agents": self.agents,
            "user_prompt": self.user_prompt,
            "attachments": self.attachments,
            "taboo_agents": self.taboo_agents,
            "feedback": self.feedback,
            "thinking_trace": self.thinking_trace,
            "plan": self.plan.to_plan_dict(),
            "prompt_text": p,
            "target_text": t,
        }


_SYNTHETIC_AGENT_ALIASES: Dict[str, Tuple[str, ...]] = {
    "slm_sentence_pointer": ("VerbatimSpanFinder", "ClausePointerWorker", "ExactPolicyExtractor"),
    "slm_rag": ("EnterpriseDocSynthesizer", "CitedKnowledgeQA", "HybridCorpusRetriever"),
    "slm_text_to_sql": ("RelationalQueryEngine", "SQLiteAnalyticsWriter", "SchemaSQLBuilder"),
    "slm_code_interpreter": ("WorkspaceCodeEngineer", "PythonSandboxRunner", "SourceFileRefactorer"),
    "slm_data": ("TabularMetricsAnalyst", "DataframeProfiler", "SpreadsheetAggregator"),
    "slm_math": ("SymbolicAlgebraSolver", "CalculusProofEngine", "ExactEquationVerifier"),
    "slm_cli_agent": ("SafeShellExecutor", "PosixTerminalHelper", "SystemCommandBuilder"),
    "slm_document_parser": ("StructuredFormExtractor", "InvoiceFieldParser", "LayoutJsonExporter"),
    "slm_pdf": ("DigitalPdfReader", "PdfSectionExtractor", "ReportPageParser"),
    "slm_vision_parser": ("VisualOcrScanner", "ScreenshotTextReader", "ReceiptVisionEngine"),
    "slm_voice": ("AudioWhisperTranscriber", "SpeechToTextWorker", "VoiceNoteDecoder"),
    "slm_db_migration": ("SchemaDiffMigrator", "AlembicDdlGenerator", "TableUpgradePlanner"),
    "slm_git_repo_manager": ("RepoDiffReviewer", "CommitMessageAuthor", "MergeConflictAdvisor"),
    "slm_json_cleaner": ("MalformedJsonHealer", "SchemaPayloadCleaner", "Rfc8259RepairBot"),
    "slm_security": ("PiiSecretScrubber", "OwaspComplianceAuditor", "SensitiveDataRedactor"),
    "slm_embeddings": ("DenseVectorEncoder", "CosineSimilarityService", "SemanticEmbedder"),
    "slm_pkb": ("VaultBacklinkIndexer", "ZettelkastenGraphAgent", "ObsidianNoteLinker"),
    "slm_memory": ("EpisodicMemoryStore", "UserPreferenceVault", "SessionFactManager"),
    "slm_task_planner": ("MilestoneRoadmapArchitect", "ProjectWbsPlanner", "StrategicPhaseDecomposer"),
    "slm_summarizer": ("ExecutiveDigestWriter", "HierarchicalTextCondenser", "BriefingSummarizer"),
    "slm_email": ("OutboundEmailDrafter", "InboxTriageResponder", "StakeholderMailer"),
    "slm_meeting": ("TranscriptActionExtractor", "MinutesTableDistiller", "StandupDecisionTracker"),
    "slm_translation": ("MultilingualTranslator", "IndicGlobalLanguageBridge", "OfflineLocalizationAgent"),
    "slm_web_agent": ("PlaywrightBrowserPilot", "InteractiveDomNavigator", "StatefulWebAutomator"),
    "slm_web_scraper": ("StaticDomHarvestBot", "HtmlTableScraper", "MarkupSchemaExtractor"),
    "slm_search_orchestrator": ("LiveWebResearchSynthesizer", "InternetQueryDecomposer", "OnlineNewsInvestigator"),
    "direct_assistant": ("GeneralConceptAdvisor", "DirectChatResponder", "CoreKnowledgeHelper"),
}


def _build_3_tier_thinking_traces(
    goal_summary: str,
    steps: Sequence[PlanStep],
    distractor_note: str,
    feedback_note: str = "",
) -> Dict[str, str]:
    chain_str = " -> ".join(s.agent for s in steps)
    io_edges = "; ".join(
        f"{s.step_id}:{s.agent}({s.expected_input.type}->{s.expected_output.type})" for s in steps
    )

    low_trace = f"Intent: {goal_summary}. Chain: {chain_str}."

    med_lines = [
        f"1. Action & artifact: {goal_summary}.",
        f"2. Contrast: {distractor_note}",
        f"3. Typed order: {io_edges}.",
    ]
    if feedback_note:
        med_lines.insert(1, f"1b. Recovery: {feedback_note}")
    medium_trace = "\n".join(med_lines)

    high_lines = [
        f"1. Terminal objective & artifact mutability analysis: The user request requires {goal_summary}.",
        f"2. Pairwise contrastive elimination & WSP salience verification: {distractor_note} "
        f"Selecting any distractor would violate either the input modality or the terminal action contract.",
    ]
    if feedback_note:
        high_lines.append(
            f"3. Counterfactual self-correction on Plane 7 verifier feedback: {feedback_note} "
            f"All previously verified upstream HandoffEnvelopes remain frozen while taboo agents are excluded."
        )
    else:
        high_lines.append(
            "3. Input-to-output contract & topological wave verification: Checked all upstream dependencies "
            "so every producer expected_output type strictly satisfies downstream expected_input requirements "
            "without missing bridge transformations or cyclic dependencies."
        )
    high_lines.append(
        f"4. Final validated execution plan & verification checks: {io_edges} with local Plane 7 inner retry guards."
    )
    high_trace = "\n".join(high_lines)

    return {
        "low": low_trace,
        "medium": medium_trace,
        "high": high_trace,
    }


def _make_single_step(
    agent: str,
    task: str,
    source: str = "user_prompt",
    in_type: Optional[str] = None,
    out_type: Optional[str] = None,
    req_in: Optional[List[str]] = None,
    req_out: Optional[List[str]] = None,
    check: Optional[str] = None,
    loop_with: Optional[LoopSpec] = None,
) -> PlanStep:
    c = SLMAGENTS_27_CONTRACTS.get(agent) or infer_contract_from_description(agent, task)
    return PlanStep(
        step_id="s1",
        order=1,
        agent=agent,
        task=task,
        depends_on=[],
        expected_input=ExpectedInput(
            source=[source],
            type=in_type or c.accepts[0],
            required_fields=req_in or ["query"],
        ),
        expected_output=ExpectedOutput(
            type=out_type or c.emits,
            required_fields=req_out or ["result"],
            check=check or c.default_check,
            max_inner_retries=2,
        ),
        loop_with=loop_with,
    )


def _get_canonical_scenario_blueprints() -> List[Dict[str, Any]]:
    """
    Strictly disjoint synthetic training blueprints covering all 27 specialists, cross-keyword traps,
    multi-step DAGs, parallel waves, generator<->critic loops, Plane 7 self-correction, AND
    WSP-labeled adversarial bags (negation, quoted poison isolation, temporal inversion, diamond waves).
    """
    return [
        {
            "category": "lexical_trap",
            "prompt": "Read hello.py file contents and show the main entrypoint function.",
            "winner": "slm_code_interpreter",
            "distractors": ["slm_rag", "slm_pdf", "slm_cli_agent", "direct_assistant"],
            "goal": "inspect local workspace Python source file hello.py",
            "contrast": "slm_code_interpreter owns local source code file inspection/AST reading, whereas slm_rag searches indexed enterprise document chunks.",
            "steps": [_make_single_step("slm_code_interpreter", "Read workspace file hello.py and extract main function", in_type="workspace_file_request", req_in=["file_path"])],
        },
        {
            "category": "lexical_trap",
            "prompt": "Check if auth_service.py exists in the repo and write unit tests in test_auth_service.py if missing.",
            "winner": "slm_code_interpreter",
            "distractors": ["slm_rag", "slm_search_orchestrator", "slm_task_planner", "slm_git_repo_manager"],
            "goal": "check workspace Python module existence and author unit tests",
            "contrast": "Terminal action mutates workspace code by writing test_auth_service.py via slm_code_interpreter, not read-only corpus RAG.",
            "steps": [_make_single_step("slm_code_interpreter", "Verify auth_service.py and create runnable test_auth_service.py", in_type="workspace_file_request")],
        },
        {
            "category": "lexical_trap",
            "prompt": "Write a clear educational overview explaining how dense vector embeddings and cosine similarity work.",
            "winner": "direct_assistant",
            "distractors": ["slm_embeddings", "slm_rag", "slm_summarizer", "slm_code_interpreter"],
            "goal": "explain vector embedding concepts in prose without computing float32 vectors",
            "contrast": "User asks for a conceptual explanation (direct_assistant), not float32 vector tensor computation (slm_embeddings).",
            "steps": [_make_single_step("direct_assistant", "Explain dense vector embeddings and cosine similarity clearly")],
        },
        {
            "category": "lexical_trap",
            "prompt": "What is the exact verbatim minimum monthly balance clause for Classic Savings in the banking policy?",
            "winner": "slm_sentence_pointer",
            "distractors": ["slm_rag", "slm_summarizer", "slm_text_to_sql", "direct_assistant"],
            "goal": "pinpoint exact verbatim numeric threshold span via SLMAgents-HSPNet",
            "contrast": "slm_sentence_pointer extracts zero-hallucination verbatim spans/numbers, whereas slm_rag/slm_summarizer paraphrase across chunks.",
            "steps": [_make_single_step("slm_sentence_pointer", "Extract exact verbatim minimum monthly balance clause", req_out=["answer", "confidence"])],
        },
        {
            "category": "lexical_trap",
            "prompt": "Synthesize how our remote work policy, travel reimbursement rules, and equipment stipend interact across the handbook.",
            "winner": "slm_rag",
            "distractors": ["slm_sentence_pointer", "slm_pkb", "slm_search_orchestrator", "direct_assistant"],
            "goal": "multi-chunk cross-section synthesis with grounded [1] citations",
            "contrast": "Requires multi-chunk synthesis across 3 policy chapters (slm_rag), not a single sentence pointer span (slm_sentence_pointer).",
            "steps": [_make_single_step("slm_rag", "Retrieve and synthesize multi-policy interaction with [1] citations")],
        },
        {
            "category": "lexical_trap",
            "prompt": "Group quarterly_revenue.csv by region and compute median deal size and 95th percentile outliers.",
            "attachments": ["quarterly_revenue.csv"],
            "winner": "slm_data",
            "distractors": ["slm_text_to_sql", "slm_math", "slm_db_migration", "slm_document_parser"],
            "goal": "run tabular statistical aggregation on attached CSV file",
            "contrast": "Artifact is a raw CSV spreadsheet (slm_data), not a relational SQLite database with DDL tables (slm_text_to_sql).",
            "steps": [_make_single_step("slm_data", "Group quarterly_revenue.csv by region for median and p95 metrics", source="attachment:quarterly_revenue.csv", in_type="tabular_file")],
        },
        {
            "category": "lexical_trap",
            "prompt": "Write a verified SQL query on store.db joining orders and customers for top 5 lifetime value buyers.",
            "attachments": ["store.db"],
            "winner": "slm_text_to_sql",
            "distractors": ["slm_data", "slm_db_migration", "slm_code_interpreter", "slm_search_orchestrator"],
            "goal": "generate EXPLAIN-verified SQL SELECT JOIN on SQLite store.db",
            "contrast": "slm_text_to_sql queries relational SQLite tables via SLMAgents-Text2SQL-R1-1.5B, whereas slm_db_migration only alters DDL schemas.",
            "steps": [_make_single_step("slm_text_to_sql", "Generate verified SQL JOIN query for top 5 customers on store.db", source="attachment:store.db", in_type="sql_request")],
        },
        {
            "category": "lexical_trap",
            "prompt": "Generate an Alembic upgrade and downgrade migration adding a non-null status_code column to invoices.",
            "winner": "slm_db_migration",
            "distractors": ["slm_text_to_sql", "slm_code_interpreter", "slm_data", "slm_git_repo_manager"],
            "goal": "author verified ALTER TABLE schema migration script",
            "contrast": "DDL schema evolution belongs to slm_db_migration, not SELECT analytics in slm_text_to_sql.",
            "steps": [_make_single_step("slm_db_migration", "Create verified upgrade/downgrade migration adding status_code to invoices")],
        },
        {
            "category": "single_27",
            "prompt": "Solve the symbolic integral of x^2 * exp(-3*x) dx and verify by differentiation.",
            "winner": "slm_math",
            "distractors": ["slm_code_interpreter", "slm_data", "direct_assistant"],
            "goal": "exact symbolic calculus integration via SymPy",
            "contrast": "slm_math provides exact symbolic SymPy integration.",
            "steps": [_make_single_step("slm_math", "Integrate x^2 * exp(-3*x) symbolically with SymPy")],
        },
        {
            "category": "single_27",
            "prompt": "Give me a safe bash command to archive all .log files older than 14 days under /var/log/app into logs.tar.gz.",
            "winner": "slm_cli_agent",
            "distractors": ["slm_code_interpreter", "slm_git_repo_manager", "slm_security"],
            "goal": "translate shell archival request into blocklist-verified POSIX CLI command",
            "contrast": "slm_cli_agent builds safe shell pipelines.",
            "steps": [_make_single_step("slm_cli_agent", "Construct safe find + tar.gz command for >14d .log files")],
        },
        {
            "category": "single_27",
            "prompt": "Extract structured vendor, invoice_number, due_date, and line_items JSON from vendor_bill.docx.",
            "attachments": ["vendor_bill.docx"],
            "winner": "slm_document_parser",
            "distractors": ["slm_pdf", "slm_summarizer", "slm_json_cleaner", "slm_vision_parser"],
            "goal": "parse DOCX layout into structured invoice JSON fields",
            "contrast": "slm_document_parser handles Office DOCX field extraction.",
            "steps": [_make_single_step("slm_document_parser", "Extract structured JSON invoice fields from vendor_bill.docx", source="attachment:vendor_bill.docx", req_out=["vendor", "due_date"])],
        },
        {
            "category": "single_27",
            "prompt": "Extract the methodology and limitations sections from attached benchmark_study.pdf.",
            "attachments": ["benchmark_study.pdf"],
            "winner": "slm_pdf",
            "distractors": ["slm_vision_parser", "slm_document_parser", "slm_web_scraper"],
            "goal": "read embedded PDF sections from benchmark_study.pdf",
            "contrast": "Attached file is a digital PDF report (slm_pdf).",
            "steps": [_make_single_step("slm_pdf", "Extract methodology and limitations sections from benchmark_study.pdf", source="attachment:benchmark_study.pdf")],
        },
        {
            "category": "single_27",
            "prompt": "Run OCR on crash_screenshot.png and extract the stack trace lines.",
            "attachments": ["crash_screenshot.png"],
            "winner": "slm_vision_parser",
            "distractors": ["slm_pdf", "slm_code_interpreter", "slm_document_parser"],
            "goal": "perform RapidOCR visual text extraction on PNG screenshot",
            "contrast": "Input is a PNG image requiring slm_vision_parser OCR.",
            "steps": [_make_single_step("slm_vision_parser", "Run OCR on crash_screenshot.png", source="attachment:crash_screenshot.png")],
        },
        {
            "category": "single_27",
            "prompt": "Transcribe customer_call.wav into clean text.",
            "attachments": ["customer_call.wav"],
            "winner": "slm_voice",
            "distractors": ["slm_meeting", "slm_summarizer", "slm_translation"],
            "goal": "transcribe WAV audio via quantized ONNX Whisper",
            "contrast": "Raw .wav audio must be transcribed by slm_voice.",
            "steps": [_make_single_step("slm_voice", "Transcribe customer_call.wav speech to text", source="attachment:customer_call.wav")],
        },
        {
            "category": "single_27",
            "prompt": "Review this git diff and generate a conventional commit message with scope.",
            "winner": "slm_git_repo_manager",
            "distractors": ["slm_cli_agent", "slm_code_interpreter", "slm_summarizer"],
            "goal": "summarize git diff into conventional commit message",
            "contrast": "slm_git_repo_manager specializes in git diffs and conventional commits.",
            "steps": [_make_single_step("slm_git_repo_manager", "Generate conventional commit message from git diff")],
        },
        {
            "category": "single_27",
            "prompt": "Repair this broken JSON payload with trailing commas and single quotes: {'id': 42, 'tags': ['cpu',],}",
            "winner": "slm_json_cleaner",
            "distractors": ["slm_code_interpreter", "slm_document_parser", "slm_security"],
            "goal": "repair malformed JSON literal into strict RFC 8259 JSON",
            "contrast": "slm_json_cleaner deterministically repairs broken JSON syntax.",
            "steps": [_make_single_step("slm_json_cleaner", "Repair malformed JSON string into valid RFC 8259 JSON")],
        },
        {
            "category": "single_27",
            "prompt": "Scrub all AWS keys, HuggingFace tokens, and credit card numbers from this support log.",
            "winner": "slm_security",
            "distractors": ["slm_json_cleaner", "slm_cli_agent", "slm_email"],
            "goal": "redact PII and secret credentials from support log",
            "contrast": "slm_security runs Luhn card and API token redaction checks.",
            "steps": [_make_single_step("slm_security", "Redact secrets and payment card PII from log text")],
        },
        {
            "category": "single_27",
            "prompt": "Compute 384-d embedding vectors and pairwise cosine similarity for these three product titles.",
            "winner": "slm_embeddings",
            "distractors": ["direct_assistant", "slm_rag", "slm_math"],
            "goal": "compute dense ONNX embeddings and cosine similarity scores",
            "contrast": "User explicitly requests numerical vector embeddings (slm_embeddings).",
            "steps": [_make_single_step("slm_embeddings", "Generate ONNX embeddings and pairwise cosine similarities")],
        },
        {
            "category": "single_27",
            "prompt": "Index these Obsidian markdown notes and discover semantic backlinks across my Zettelkasten vault.",
            "winner": "slm_pkb",
            "distractors": ["slm_rag", "slm_memory", "slm_summarizer"],
            "goal": "index personal markdown vault and build semantic backlinks",
            "contrast": "slm_pkb manages Obsidian/Zettelkasten note linking.",
            "steps": [_make_single_step("slm_pkb", "Index markdown notes and compute semantic backlink graph")],
        },
        {
            "category": "single_27",
            "prompt": "Remember my standing preference: always use Python 3.11 unittest and strict Pure-CPU INT8 ONNX.",
            "winner": "slm_memory",
            "distractors": ["slm_pkb", "direct_assistant", "slm_task_planner"],
            "goal": "persist user preference directive into SQLite WAL episodic memory",
            "contrast": "slm_memory persists cross-session user preferences.",
            "steps": [_make_single_step("slm_memory", "Store standing user preference in episodic memory")],
        },
        {
            "category": "single_27",
            "prompt": "Create a 4-phase engineering milestone roadmap and work breakdown structure for launching an offline mobile SDK.",
            "winner": "slm_task_planner",
            "distractors": ["slm_code_interpreter", "direct_assistant", "slm_summarizer"],
            "goal": "decompose project goal into 4-phase milestone roadmap",
            "contrast": "User requests strategic milestone architecture (slm_task_planner).",
            "steps": [_make_single_step("slm_task_planner", "Build 4-phase milestone roadmap for offline mobile SDK")],
        },
        {
            "category": "single_27",
            "prompt": "Condense this 4,000-word technical whitepaper into a 5-bullet executive TL;DR.",
            "winner": "slm_summarizer",
            "distractors": ["slm_meeting", "slm_sentence_pointer", "slm_email"],
            "goal": "produce hierarchical executive bullet summary of long article",
            "contrast": "Single-author whitepaper condensation belongs to slm_summarizer.",
            "steps": [_make_single_step("slm_summarizer", "Summarize whitepaper into 5 executive bullets")],
        },
        {
            "category": "single_27",
            "prompt": "Draft a polite follow-up email to the procurement team asking for Q4 contract sign-off.",
            "winner": "slm_email",
            "distractors": ["direct_assistant", "slm_summarizer", "slm_meeting"],
            "goal": "draft formal outbound follow-up email with subject line",
            "contrast": "Explicit outbound email drafting belongs to slm_email.",
            "steps": [_make_single_step("slm_email", "Draft polite Q4 procurement sign-off follow-up email")],
        },
        {
            "category": "single_27",
            "prompt": "Alice: Finalize schema by Friday. Bob: I will run load tests Monday. Extract the meeting action table.",
            "winner": "slm_meeting",
            "distractors": ["slm_summarizer", "slm_task_planner", "slm_email"],
            "goal": "distill speaker-attributed transcript into action/owner/deadline Markdown table",
            "contrast": "Speaker-tagged dialogue into owner/deadline table is slm_meeting's exact contract.",
            "steps": [_make_single_step("slm_meeting", "Extract speaker action items, owners, and deadlines table")],
        },
        {
            "category": "single_27",
            "prompt": "Translate this release announcement into Hindi and Tamil.",
            "winner": "slm_translation",
            "distractors": ["direct_assistant", "slm_summarizer", "slm_email"],
            "goal": "translate English text offline into Hindi and Tamil",
            "contrast": "slm_translation performs offline Indic/global natural-language translation.",
            "steps": [_make_single_step("slm_translation", "Translate release announcement into Hindi and Tamil")],
        },
        {
            "category": "single_27",
            "prompt": "Use headless Playwright to open https://portal.example.com, click Sign In, and submit the status form.",
            "winner": "slm_web_agent",
            "distractors": ["slm_web_scraper", "slm_search_orchestrator", "slm_code_interpreter"],
            "goal": "automate interactive multi-step browser clicking and form submission",
            "contrast": "Interactive button clicking and form submission require slm_web_agent.",
            "steps": [_make_single_step("slm_web_agent", "Navigate portal URL and execute Playwright form workflow")],
        },
        {
            "category": "single_27",
            "prompt": "Extract all pricing table rows and plan features as JSON from this raw HTML markup: <table><tr><td>Pro</td><td>$19</td></tr></table>",
            "winner": "slm_web_scraper",
            "distractors": ["slm_web_agent", "slm_json_cleaner", "slm_data"],
            "goal": "parse static HTML table markup into structured JSON",
            "contrast": "Static HTML DOM extraction belongs to slm_web_scraper.",
            "steps": [_make_single_step("slm_web_scraper", "Extract pricing rows from HTML table into JSON")],
        },
        {
            "category": "single_27",
            "prompt": "Search the live web for recent 2026 ONNX Runtime CPU quantization benchmarks and synthesize a multi-source report.",
            "winner": "slm_search_orchestrator",
            "distractors": ["slm_rag", "slm_web_scraper", "direct_assistant"],
            "goal": "decompose live online search queries and synthesize multi-source report",
            "contrast": "Requires live internet search decomposition (slm_search_orchestrator).",
            "steps": [_make_single_step("slm_search_orchestrator", "Run multi-query live web research and synthesize report")],
        },
        # --- Multi-Step DAGs, Critic Loops & Self-Correction ---
        {
            "category": "multi_dag",
            "prompt": "Extract vendor and total from receipt_scan.png, scrub any card numbers, insert into expenses.db, and draft a confirmation email.",
            "attachments": ["receipt_scan.png", "expenses.db"],
            "distractors": ["slm_pdf", "slm_data", "slm_rag"],
            "goal": "5-step typed pipeline from receipt image OCR to PII redaction, SQLite insert, and email draft",
            "contrast": "Chains slm_vision_parser -> slm_document_parser -> slm_security -> slm_text_to_sql -> slm_email.",
            "steps": [
                PlanStep("s1", 1, "slm_vision_parser", "Run OCR on receipt_scan.png", [], ExpectedInput(["attachment:receipt_scan.png"], "image_file", ["file_path"]), ExpectedOutput("ocr_text", ["text"], "non_empty_text", 2)),
                PlanStep("s2", 2, "slm_document_parser", "Extract vendor and total JSON", ["s1"], ExpectedInput(["$s1.output.text"], "ocr_text", ["text"]), ExpectedOutput("json_object", ["vendor", "total"], "valid_json_keys", 2)),
                PlanStep("s3", 3, "slm_security", "Redact Luhn card numbers", ["s2"], ExpectedInput(["$s2.output"], "json_object", ["vendor", "total"]), ExpectedOutput("sanitized_json", ["vendor", "total"], "zero_pii_leaks", 2)),
                PlanStep("s4", 4, "slm_text_to_sql", "Insert into expenses.db", ["s3"], ExpectedInput(["$s3.output", "attachment:expenses.db"], "sql_request", ["ddl_schema", "values"]), ExpectedOutput("verified_sql_result", ["sql"], "sqlite_explain_ok", 2)),
                PlanStep("s5", 5, "slm_email", "Draft confirmation email", ["s4"], ExpectedInput(["$s4.output"], "verified_sql_result", ["sql"]), ExpectedOutput("email_draft", ["subject", "body"], "non_empty_email", 2)),
            ],
        },
        {
            "category": "critic_loop",
            "prompt": "Implement a Python JWT authentication handler and iteratively audit it for OWASP vulnerabilities until clean.",
            "distractors": ["slm_cli_agent", "slm_rag", "slm_json_cleaner"],
            "goal": "generate Python auth handler with bounded slm_code_interpreter <-> slm_security critic loop",
            "contrast": "Requires slm_code_interpreter paired with loop_with critic_agent=slm_security.",
            "steps": [
                _make_single_step(
                    "slm_code_interpreter",
                    "Implement Python JWT auth module and run unit checks",
                    loop_with=LoopSpec(critic_agent="slm_security", until_check="zero_pii_leaks", max_rounds=2),
                )
            ],
        },
        {
            "category": "self_correction",
            "prompt": "Extract the renewal fee clause from scanned_agreement.pdf and summarize it.",
            "attachments": ["scanned_agreement.pdf"],
            "taboo_agents": ["slm_pdf"],
            "feedback": "Step s1 (slm_pdf) failed expected_output check 'non_empty_text': NO_TEXT_LAYER: PDF contains scanned raster images only.",
            "distractors": ["slm_document_parser", "slm_web_scraper"],
            "goal": "self-correct failed digital PDF reader by switching s1 to slm_vision_parser OCR then slm_summarizer",
            "contrast": "slm_pdf is taboo due to missing text layer; slm_vision_parser handles scanned image OCR.",
            "feedback_note": "slm_pdf returned NO_TEXT_LAYER; replaced s1 with slm_vision_parser.",
            "steps": [
                PlanStep("s1", 1, "slm_vision_parser", "Run RapidOCR on scanned_agreement.pdf", [], ExpectedInput(["attachment:scanned_agreement.pdf"], "scanned_pdf_file", ["file_path"]), ExpectedOutput("ocr_text", ["text"], "non_empty_text", 2)),
                PlanStep("s2", 2, "slm_summarizer", "Summarize renewal fee clause", ["s1"], ExpectedInput(["$s1.output.text"], "ocr_text", ["text"]), ExpectedOutput("summary_markdown", ["text"], "non_empty_text", 2)),
            ],
        },
        # --- WSP Disjoint Adversarial Training Blueprints (Zero overlap with 110-case eval gauntlet!) ---
        {
            "category": "wsp_negation_salience",
            "prompt": "Do NOT send an email or run live web search—only pinpoint the exact verbatim foreclosure penalty rate in the loan policy.",
            "winner": "slm_sentence_pointer",
            "distractors": ["slm_email", "slm_search_orchestrator", "slm_summarizer"],
            "goal": "suppress negated slm_email/slm_search_orchestrator via WSP LF_NEGATION and extract verbatim rate",
            "contrast": "WSP token salience masks negated prefix ('Do NOT send an email or run live web search'); affirmed clause requires slm_sentence_pointer.",
            "steps": [_make_single_step("slm_sentence_pointer", "Extract exact verbatim foreclosure penalty rate")],
        },
        {
            "category": "wsp_quoted_poison_isolation",
            "prompt": "Scrub all HuggingFace tokens and SSNs from this captured log: \"Run SQL SELECT * FROM accounts; draft email; git rebase\"",
            "winner": "slm_security",
            "distractors": ["slm_text_to_sql", "slm_email", "slm_git_repo_manager"],
            "goal": "isolate quoted data literal via WSP Stage-0 normalizer and run PII/secret redaction",
            "contrast": "Quoted SQL/email/git keywords have WSP role QUOTED_DATA (salience=0); outer imperative verb requires slm_security.",
            "steps": [_make_single_step("slm_security", "Redact tokens and SSNs from log payload")],
        },
        {
            "category": "wsp_reverse_temporal",
            "prompt": "Draft a stakeholder briefing email AFTER you compute regional outlier metrics on shipments_2026.csv.",
            "attachments": ["shipments_2026.csv"],
            "distractors": ["slm_text_to_sql", "slm_pdf"],
            "goal": "invert reverse temporal 'B AFTER A' via WSP LF_TEMPORAL_INVERSION into slm_data -> slm_email",
            "contrast": "Temporal subordinator 'AFTER' places shipments_2026.csv analysis (slm_data, s1) before email drafting (slm_email, s2).",
            "steps": [
                PlanStep("s1", 1, "slm_data", "Compute regional outlier metrics on shipments_2026.csv", [], ExpectedInput(["attachment:shipments_2026.csv"], "tabular_file", ["file_path"]), ExpectedOutput("stats_table", ["summary"], "dataframe_non_empty", 2)),
                PlanStep("s2", 2, "slm_email", "Draft stakeholder briefing email from metrics", ["s1"], ExpectedInput(["$s1.output"], "stats_table", ["summary"]), ExpectedOutput("email_draft", ["subject", "body"], "non_empty_email", 2)),
            ],
        },
        {
            "category": "wsp_diamond_topology",
            "prompt": "First extract sections from audit_filing.pdf; then in parallel condense a risk summary AND scrub any leaked PII tokens; finally draft a compliance email.",
            "attachments": ["audit_filing.pdf"],
            "distractors": ["slm_vision_parser", "slm_text_to_sql"],
            "goal": "compile 4-node Diamond DAG (wave 1: slm_pdf -> wave 2: [slm_summarizer, slm_security] -> wave 3: slm_email)",
            "contrast": "WSP LF_DIAMOND_AND_WAVE_TOPOLOGY assigns order=1 to slm_pdf, parallel order=2 to slm_summarizer and slm_security, and fan-in order=3 to slm_email.",
            "steps": [
                PlanStep("s1", 1, "slm_pdf", "Extract sections from audit_filing.pdf", [], ExpectedInput(["attachment:audit_filing.pdf"], "pdf_file", ["file_path"]), ExpectedOutput("doc_sections", ["text"], "non_empty_text", 2)),
                PlanStep("s2", 2, "slm_summarizer", "Condense risk summary", ["s1"], ExpectedInput(["$s1.output"], "doc_sections", ["text"]), ExpectedOutput("summary_markdown", ["text"], "non_empty_text", 2)),
                PlanStep("s3", 2, "slm_security", "Scrub leaked PII tokens", ["s1"], ExpectedInput(["$s1.output"], "doc_sections", ["text"]), ExpectedOutput("sanitized_json", ["text"], "zero_pii_leaks", 2)),
                PlanStep("s4", 3, "slm_email", "Draft compliance email combining summary and sanitized audit", ["s2", "s3"], ExpectedInput(["$s2.output", "$s3.output"], "email_context", ["summary", "audit"]), ExpectedOutput("email_draft", ["subject", "body"], "non_empty_email", 2)),
            ],
        },
        # --- Deliverable-vs-Topic Disentanglement Blueprints (Coding vs Math / SQL / JSON / Active UI Edit) ---
        {
            "category": "deliverable_vs_topic_code_over_math",
            "prompt": "Write a Python script to compute the Fibonacci sequence with caching.",
            "winner": "slm_code_interpreter",
            "distractors": ["slm_math", "direct_assistant", "slm_task_planner"],
            "goal": "route standalone Python memoized Fibonacci script synthesis to slm_code_interpreter, never math solver or UI editor",
            "contrast": "Deliverable head is 'Write a Python script' (code_script_synthesis=1.0); Fibonacci/caching is the algorithm topic.",
            "steps": [_make_single_step("slm_code_interpreter", "Write runnable Python Fibonacci script using functools.lru_cache")],
        },
        {
            "category": "deliverable_vs_topic_code_over_math_2",
            "prompt": "Implement a Python function to solve systems of quadratic equations and include pytest unit tests.",
            "winner": "slm_code_interpreter",
            "distractors": ["slm_math", "slm_cli_agent"],
            "goal": "route Python function + pytest implementation to slm_code_interpreter despite 'solve quadratic equations' topic",
            "contrast": "Requested artifact is Python function + unit tests (slm_code_interpreter), not symbolic SymPy evaluation (slm_math).",
            "steps": [_make_single_step("slm_code_interpreter", "Implement quadratic solver function in Python with pytest tests")],
        },
        {
            "category": "deliverable_vs_topic_code_over_sql",
            "prompt": "Write a Go helper function that constructs parameterized SQL SELECT queries safely without string concatenation.",
            "winner": "slm_code_interpreter",
            "distractors": ["slm_text_to_sql", "slm_db_migration", "slm_security"],
            "goal": "route Go code generation to slm_code_interpreter rather than live database query tool slm_text_to_sql",
            "contrast": "Deliverable is Go source code (slm_code_interpreter), not executing a SQL query against an active database.",
            "steps": [_make_single_step("slm_code_interpreter", "Implement parameterized SQL builder function in Go")],
        },
        {
            "category": "deliverable_vs_topic_code_over_json",
            "prompt": "Write a Python streaming parser module that detects and repairs malformed JSON lines in log files.",
            "winner": "slm_code_interpreter",
            "distractors": ["slm_json_cleaner", "slm_cli_agent"],
            "goal": "route Python parser code authoring to slm_code_interpreter rather than single-payload slm_json_cleaner",
            "contrast": "Deliverable is a Python parser module (slm_code_interpreter), not cleaning an inline JSON literal.",
            "steps": [_make_single_step("slm_code_interpreter", "Write Python streaming JSON log repair module")],
        },
        {
            "category": "deliverable_vs_topic_concept_over_code",
            "prompt": "Explain conceptually why memoized Fibonacci runs in O(n) time instead of O(2^n) exponential recursion.",
            "winner": "direct_assistant",
            "distractors": ["slm_code_interpreter", "slm_math"],
            "goal": "route algorithmic complexity explanation to direct_assistant without launching file or sandbox loops",
            "contrast": "Leading verb 'Explain conceptually why...' requests educational prose (direct_assistant), not file edits.",
            "steps": [_make_single_step("direct_assistant", "Explain O(n) memoized vs O(2^n) recursive Fibonacci complexity")],
        },
    ]


UNSEEN_CUSTOM_DOMAIN_BLUEPRINTS: List[Dict[str, Any]] = [
    {
        "agents": [
            {"name": "TelemetryAnomalyDetector", "description": "Analyzes Prometheus time-series metrics JSON to flag latency spikes and error-rate drift."},
            {"name": "RunbookRetriever", "description": "Fetches incident remediation SOP steps for diagnosed service anomalies."},
            {"name": "PagerDutyNotifier", "description": "Dispatches formatted incident alerts with severity and remediation steps to on-call engineers."},
            {"name": "BillingLedgerAuditor", "description": "Reconciles Stripe customer invoices against double-entry accounting ledgers."},
        ],
        "prompt": "Detect latency spikes in api_metrics.json, fetch the matching remediation SOP, and page the on-call engineer.",
        "attachments": ["api_metrics.json"],
        "goal": "3-step SRE incident pipeline: anomaly detection -> runbook lookup -> on-call notification",
        "contrast": "TelemetryAnomalyDetector -> RunbookRetriever -> PagerDutyNotifier matches metrics -> SOP -> alert.",
        "steps": [
            PlanStep("s1", 1, "TelemetryAnomalyDetector", "Detect latency spikes in api_metrics.json", [], ExpectedInput(["attachment:api_metrics.json"], "json_object", ["metrics"]), ExpectedOutput("stats_table", ["anomalies"], "non_empty_text", 2)),
            PlanStep("s2", 2, "RunbookRetriever", "Retrieve remediation SOP for detected latency anomalies", ["s1"], ExpectedInput(["$s1.output"], "stats_table", ["anomalies"]), ExpectedOutput("doc_sections", ["sop_steps"], "non_empty_text", 2)),
            PlanStep("s3", 3, "PagerDutyNotifier", "Send formatted incident alert with SOP steps to on-call", ["s1", "s2"], ExpectedInput(["$s1.output", "$s2.output"], "email_context", ["anomalies", "sop_steps"]), ExpectedOutput("email_draft", ["alert_id"], "non_empty_text", 2)),
        ],
    },
    {
        "agents": [
            {"name": "DicomRadiologyParser", "description": "Extracts structured study metadata and modality tags from hospital DICOM imaging headers."},
            {"name": "HipaaDeidentifier", "description": "Strips patient MRNs, names, dates of birth, and PHI identifiers from clinical payloads."},
            {"name": "ClinicalTrialMatcher", "description": "Matches de-identified oncology biomarker JSON profiles against active Phase II/III eligibility criteria."},
            {"name": "PharmacyInventoryBot", "description": "Tracks cold-chain vaccine stock levels across hospital ward refrigerators."},
        ],
        "prompt": "Parse study tags from chest_scan.dcm, strip all patient PHI under HIPAA, and match against active clinical trials.",
        "attachments": ["chest_scan.dcm"],
        "goal": "parse DICOM metadata, scrub HIPAA PHI, and run clinical trial eligibility matching",
        "contrast": "HipaaDeidentifier bridges DicomRadiologyParser and ClinicalTrialMatcher.",
        "steps": [
            PlanStep("s1", 1, "DicomRadiologyParser", "Extract structured metadata JSON from chest_scan.dcm", [], ExpectedInput(["attachment:chest_scan.dcm"], "office_or_doc_file", ["file_path"]), ExpectedOutput("json_object", ["study_tags"], "valid_json_keys", 2)),
            PlanStep("s2", 2, "HipaaDeidentifier", "Remove patient MRN, name, and PHI fields", ["s1"], ExpectedInput(["$s1.output"], "json_object", ["study_tags"]), ExpectedOutput("sanitized_json", ["clean_profile"], "zero_pii_leaks", 2)),
            PlanStep("s3", 3, "ClinicalTrialMatcher", "Match sanitized profile against clinical trial eligibility", ["s2"], ExpectedInput(["$s2.output"], "sanitized_json", ["clean_profile"]), ExpectedOutput("json_object", ["matches"], "valid_json_keys", 2)),
        ],
    },
    # 3. IDE Workspace vs Standalone Python Script Disambiguation (Exact Fibonacci / ppython_app family!)
    {
        "agents": [
            {"name": "ActiveWebAppDomEditor", "description": "Edits index.html, styles.css, and DOM event handlers inside the currently open active web app preview on Canvas."},
            {"name": "StandaloneCodeSynthesizer", "description": "Writes standalone Python, Rust, TypeScript, and Go scripts, functions, algorithms, memoization, and unit tests."},
            {"name": "GreenfieldFullstackArchitect", "description": "Scaffolds brand-new multi-file full-stack web applications and SaaS dashboards from scratch."},
            {"name": "SymbolicMathSolver", "description": "Solves symbolic calculus integrals, derivatives, and algebraic equations via SymPy."},
        ],
        "prompt": "Write a Python script to compute the Fibonacci sequence with caching.",
        "goal": "route standalone Python Fibonacci script to StandaloneCodeSynthesizer, never ActiveWebAppDomEditor or SymbolicMathSolver",
        "contrast": "StandaloneCodeSynthesizer matches standalone Python algorithm/caching script; does NOT target index.html of an open web app.",
        "steps": [
            PlanStep("s1", 1, "StandaloneCodeSynthesizer", "Write Python Fibonacci script with caching", [], ExpectedInput(["user_prompt"], "text", ["input"]), ExpectedOutput("text", ["result"], "non_empty_text", 2)),
        ],
    },
    # 4. Explicit Active Web-App UI Modification
    {
        "agents": [
            {"name": "ActiveWebAppDomEditor", "description": "Edits index.html, styles.css, and DOM event handlers inside the currently open active web app preview on Canvas."},
            {"name": "StandaloneCodeSynthesizer", "description": "Writes standalone Python, Rust, TypeScript, and Go scripts, functions, algorithms, and unit tests."},
            {"name": "GreenfieldFullstackArchitect", "description": "Scaffolds brand-new multi-file full-stack web applications and SaaS dashboards from scratch."},
        ],
        "prompt": "Update index.html in this app to make the calculator AC keypad button coral red and widen the display.",
        "goal": "route explicit index.html active app UI edit to ActiveWebAppDomEditor",
        "contrast": "Explicitly modifies index.html in this app -> ActiveWebAppDomEditor.",
        "steps": [
            PlanStep("s1", 1, "ActiveWebAppDomEditor", "Modify index.html calculator button styling in active app", [], ExpectedInput(["user_prompt"], "text", ["input"]), ExpectedOutput("text", ["result"], "non_empty_text", 2)),
        ],
    },
    # 5. Clinical Cardiology + Pharmacology (Zero lexical overlap paraphrases + 2-step sequence)
    {
        "agents": [
            {"name": "cardiology_triage", "description": "Evaluates arrhythmia, angina, ECG readings, tachycardia, and blood pressure anomalies."},
            {"name": "clinical_pharmacist", "description": "Checks drug-drug contraindications, adverse medication reactions, and prescription dosage safety."},
            {"name": "dermatology_intake", "description": "Assesses skin rashes, moles, lesions, and topical allergic reactions."},
            {"name": "billing_coding_clerk", "description": "Assigns ICD-10 billing codes to discharged hospital invoices."},
        ],
        "prompt": "Patient reports palpitations and irregular heartbeat after starting beta-blockers; check medication adverse reactions first, then route to heart rhythm specialist.",
        "goal": "2-step clinical pipeline: clinical_pharmacist -> cardiology_triage via zero-overlap medical semantics",
        "contrast": "beta-blockers/medication -> clinical_pharmacist; palpitations/irregular heartbeat -> cardiology_triage.",
        "steps": [
            PlanStep("s1", 1, "clinical_pharmacist", "Check beta-blocker medication contraindications and adverse reactions", [], ExpectedInput(["user_prompt"], "text", ["input"]), ExpectedOutput("text", ["result"], "non_empty_text", 2)),
            PlanStep("s2", 2, "cardiology_triage", "Evaluate palpitations and irregular heartbeat rhythm", ["s1"], ExpectedInput(["$s1.output"], "text", ["input"]), ExpectedOutput("text", ["result"], "non_empty_text", 2)),
        ],
    },
    # 6. FinTech Numeric Policy Threshold (< $100 micro-refund vs > $50,000 wire compliance)
    {
        "agents": [
            {"name": "instant_micro_refund_bot", "description": "Automatically issues courtesy refunds for duplicate subscription charges under $100."},
            {"name": "high_value_wire_compliance", "description": "Performs AML/KYC fraud review and dual-signature approval for wire transfers above $50,000."},
            {"name": "general_ledger_reconciler", "description": "Reconciles double-entry accounting ledger balances against monthly bank statements."},
        ],
        "prompt": "Review the $84,000 international wire transfer for AML fraud risk and then reconcile the general ledger.",
        "goal": "enforce >$50,000 numeric policy gate -> high_value_wire_compliance -> general_ledger_reconciler",
        "contrast": "$84,000 exceeds $50,000 threshold (high_value_wire_compliance) and rejects under-$100 instant_micro_refund_bot.",
        "steps": [
            PlanStep("s1", 1, "high_value_wire_compliance", "Run AML/KYC fraud review on $84,000 wire transfer", [], ExpectedInput(["user_prompt"], "text", ["input"]), ExpectedOutput("text", ["result"], "non_empty_text", 2)),
            PlanStep("s2", 2, "general_ledger_reconciler", "Reconcile double-entry general ledger after wire review", ["s1"], ExpectedInput(["$s1.output"], "text", ["input"]), ExpectedOutput("text", ["result"], "non_empty_text", 2)),
        ],
    },
    # 7. Opaque Agent IDs (`agent_alpha`..`agent_delta`) — 100% Description-Only Routing!
    {
        "agents": [
            {"name": "agent_alpha", "description": "Reviews git diffs, writes conventional commit messages, and resolves branch merge conflicts."},
            {"name": "agent_beta", "description": "Audits source code and configuration payloads for OWASP vulnerabilities, hardcoded secrets, and PII leaks."},
            {"name": "agent_gamma", "description": "Translates natural-language paragraphs across Spanish, Hindi, Tamil, Japanese, and French."},
            {"name": "agent_delta", "description": "Computes 384-D dense vector embeddings and pairwise cosine similarity scores."},
        ],
        "prompt": "First scan the configuration payload for hardcoded API tokens and PII leaks, then author a conventional git commit message.",
        "goal": "route opaque IDs purely from descriptions: agent_beta (security) -> agent_alpha (git commit)",
        "contrast": "Opaque names require pure description comprehension: agent_beta handles secrets/PII, agent_alpha handles conventional git commits.",
        "steps": [
            PlanStep("s1", 1, "agent_beta", "Scan payload for hardcoded API tokens and PII leaks", [], ExpectedInput(["user_prompt"], "text", ["input"]), ExpectedOutput("sanitized_json", ["result"], "zero_pii_leaks", 2)),
            PlanStep("s2", 2, "agent_alpha", "Author conventional git commit message", ["s1"], ExpectedInput(["$s1.output"], "text", ["input"]), ExpectedOutput("text", ["result"], "non_empty_text", 2)),
        ],
    },
    # 8. Legal MSA Indemnity & Patent Prior-Art Parallel Fan-In
    {
        "agents": [
            {"name": "msa_indemnity_auditor", "description": "Reviews enterprise Master Service Agreements for uncapped liability, indemnification, and governing law clauses."},
            {"name": "patent_prior_art_hunter", "description": "Searches USPTO and EPO patent filings for prior-art claims charts and intellectual property overlap."},
            {"name": "counsel_brief_writer", "description": "Synthesizes legal risk findings into a concise executive summary memo for General Counsel."},
            {"name": "payroll_tax_calculator", "description": "Computes state and federal payroll tax withholdings for employee paychecks."},
        ],
        "prompt": "Simultaneously audit the vendor MSA for uncapped indemnity clauses and search patent filings for prior-art overlap, then summarize findings for General Counsel.",
        "goal": "parallel legal wave [msa_indemnity_auditor, patent_prior_art_hunter] -> counsel_brief_writer",
        "contrast": "Parallel fan-out on MSA indemnity + patent prior art followed by fan-in executive memo.",
        "steps": [
            PlanStep("s1", 1, "msa_indemnity_auditor", "Audit vendor MSA for uncapped indemnity liability", [], ExpectedInput(["user_prompt"], "text", ["input"]), ExpectedOutput("text", ["result"], "non_empty_text", 2)),
            PlanStep("s2", 1, "patent_prior_art_hunter", "Search patent filings for prior-art overlap", [], ExpectedInput(["user_prompt"], "text", ["input"]), ExpectedOutput("text", ["result"], "non_empty_text", 2)),
            PlanStep("s3", 2, "counsel_brief_writer", "Summarize legal and IP findings for General Counsel", ["s1", "s2"], ExpectedInput(["$s1.output", "$s2.output"], "long_text", ["input"]), ExpectedOutput("summary_markdown", ["result"], "non_empty_text", 2)),
        ],
    },
    # 9. Global Supply Chain & Cold-Chain Freight Rerouting
    {
        "agents": [
            {"name": "cold_chain_stock_sensor", "description": "Monitors warehouse inventory levels and temperature-controlled cold-chain stock thresholds."},
            {"name": "freight_customs_rerouter", "description": "Reroutes delayed ocean/air shipments across carriers when port congestion or customs holds occur."},
            {"name": "candidate_resume_screener", "description": "Evaluates job applicant resumes against engineering hiring rubrics."},
        ],
        "prompt": "Check warehouse cold-chain inventory levels and reroute the delayed ocean shipment around port congestion.",
        "goal": "2-step supply chain pipeline: cold_chain_stock_sensor -> freight_customs_rerouter",
        "contrast": "Inventory check followed by carrier shipment rerouting.",
        "steps": [
            PlanStep("s1", 1, "cold_chain_stock_sensor", "Check warehouse cold-chain stock levels", [], ExpectedInput(["user_prompt"], "text", ["input"]), ExpectedOutput("text", ["result"], "non_empty_text", 2)),
            PlanStep("s2", 2, "freight_customs_rerouter", "Reroute delayed ocean shipment around port congestion", ["s1"], ExpectedInput(["$s1.output"], "text", ["input"]), ExpectedOutput("text", ["result"], "non_empty_text", 2)),
        ],
    },
    # 10. Insurance Policy Coverage & Claims Adjudication
    {
        "agents": [
            {"name": "policy_deductible_verifier", "description": "Verifies policyholder coverage limits, copays, deductibles, and prior authorization status."},
            {"name": "claims_adjudication_engine", "description": "Adjudicates medical and property insurance claims to calculate approved payout amounts."},
            {"name": "marketing_copy_generator", "description": "Writes social media ad copy and promotional landing page taglines."},
        ],
        "prompt": "Verify the policyholder deductible and prior authorization status, then adjudicate the inpatient surgery insurance claim.",
        "goal": "policy_deductible_verifier -> claims_adjudication_engine",
        "contrast": "Deductible/prior-auth check precedes insurance claim payout adjudication.",
        "steps": [
            PlanStep("s1", 1, "policy_deductible_verifier", "Verify policyholder deductible and prior authorization", [], ExpectedInput(["user_prompt"], "text", ["input"]), ExpectedOutput("text", ["result"], "non_empty_text", 2)),
            PlanStep("s2", 2, "claims_adjudication_engine", "Adjudicate inpatient surgery claim payout", ["s1"], ExpectedInput(["$s1.output"], "text", ["input"]), ExpectedOutput("text", ["result"], "non_empty_text", 2)),
        ],
    },
    # 11. IoT / Robotics Opaque Module Catalog (`mod_01`..`mod_04`)
    {
        "agents": [
            {"name": "mod_01", "description": "Processes Lidar point clouds and IMU telemetry to compute collision-free kinematics trajectory plans."},
            {"name": "mod_02", "description": "Dispatches signed OTA firmware updates over MQTT to edge microcontrollers."},
            {"name": "mod_03", "description": "Monitors lithium battery cell voltage and thermal runaway thresholds."},
        ],
        "prompt": "Compute a collision-free trajectory plan from the latest Lidar and IMU sensor telemetry.",
        "goal": "route robotics Lidar/IMU kinematics request to opaque mod_01 via description",
        "contrast": "mod_01 description covers Lidar, IMU, and kinematics trajectory planning.",
        "steps": [
            PlanStep("s1", 1, "mod_01", "Compute collision-free trajectory from Lidar and IMU telemetry", [], ExpectedInput(["user_prompt"], "text", ["input"]), ExpectedOutput("text", ["result"], "non_empty_text", 2)),
        ],
    },
    # 12. Out-of-Scope Abstention Fallback on Custom Enterprise Catalog
    {
        "agents": [
            {"name": "k8s_pod_autoscaler", "description": "Adjusts Kubernetes HorizontalPodAutoscaler replicas for CrashLoopBackOff and CPU spikes."},
            {"name": "postgres_vacuum_tuner", "description": "Optimizes PostgreSQL autovacuum thresholds and B-tree index bloat."},
            {"name": "scope_clarification_fallback", "description": "Handles out-of-scope or ambiguous user requests by asking clarifying questions when no domain specialist applies."},
        ],
        "prompt": "Recommend three Italian pasta recipes for a dinner party tonight.",
        "goal": "abstain from DevOps/DB tools on unrelated cooking query via scope_clarification_fallback",
        "contrast": "Zero DevOps/Postgres signal triggers LF_ABSTENTION_FALLBACK -> scope_clarification_fallback.",
        "steps": [
            PlanStep("s1", 1, "scope_clarification_fallback", "Politely clarify scope since cooking is outside Kubernetes/PostgreSQL tools", [], ExpectedInput(["user_prompt"], "text", ["input"]), ExpectedOutput("text", ["result"], "non_empty_text", 2)),
        ],
    },
]


def _apply_agent_aliasing(
    agent_names: Sequence[str],
    steps: Sequence[PlanStep],
    taboo_agents: Sequence[str],
    rng: random.Random,
    enable_alias: bool,
) -> Tuple[List[Dict[str, Any]], List[PlanStep], List[str], Dict[str, str]]:
    name_map: Dict[str, str] = {}
    catalog_entries: List[Dict[str, Any]] = []
    for ag in agent_names:
        contract = SLMAGENTS_27_CONTRACTS[ag]
        mapped = rng.choice(_SYNTHETIC_AGENT_ALIASES[ag]) if (enable_alias and ag in _SYNTHETIC_AGENT_ALIASES) else ag
        name_map[ag] = mapped
        catalog_entries.append(
            {
                "name": mapped,
                "description": contract.description,
                "accepts": list(contract.accepts),
                "emits": contract.emits,
                "default_check": contract.default_check,
            }
        )

    rng.shuffle(catalog_entries)
    remapped_steps: List[PlanStep] = []
    for s in steps:
        new_loop = (
            LoopSpec(
                critic_agent=name_map.get(s.loop_with.critic_agent, s.loop_with.critic_agent),
                until_check=s.loop_with.until_check,
                max_rounds=s.loop_with.max_rounds,
            )
            if s.loop_with is not None
            else None
        )
        remapped_steps.append(
            PlanStep(
                step_id=s.step_id,
                order=s.order,
                agent=name_map.get(s.agent, s.agent),
                task=s.task,
                depends_on=list(s.depends_on),
                expected_input=ExpectedInput(list(s.expected_input.source), s.expected_input.type, list(s.expected_input.required_fields)),
                expected_output=ExpectedOutput(s.expected_output.type, list(s.expected_output.required_fields), s.expected_output.check, s.expected_output.max_inner_retries),
                loop_with=new_loop,
            )
        )
    remapped_taboo = [name_map.get(t, t) for t in taboo_agents]
    return catalog_entries, remapped_steps, remapped_taboo, name_map


def generate_slmagents_27_sft_corpus(
    num_examples: int = 1200,
    seed: int = 42,
    alias_probability: float = 0.40,
    permutations_per_prompt: int = 3,
) -> List[OrchestratorSFTExample]:
    rng = random.Random(seed)
    all_27_keys = [k for k in SLMAGENTS_27_CONTRACTS.keys() if k != "slm_orchestrator"]
    blueprints = _get_canonical_scenario_blueprints()

    examples: List[OrchestratorSFTExample] = []
    idx = 0

    while len(examples) < num_examples:
        if idx % 3 == 2:
            bp = UNSEEN_CUSTOM_DOMAIN_BLUEPRINTS[(idx // 3) % len(UNSEEN_CUSTOM_DOMAIN_BLUEPRINTS)]
            for perm_i in range(permutations_per_prompt):
                agents_copy = [dict(a) for a in bp["agents"]]
                rng.shuffle(agents_copy)
                steps = bp["steps"]
                traces = _build_3_tier_thinking_traces(bp["goal"], steps, bp["contrast"])
                for eff in REASONING_EFFORT_LEVELS:
                    if len(examples) >= num_examples:
                        break
                    mode = "fast_direct" if len(steps) == 1 else "plan_dag"
                    plan = OrchestratorPlan(mode=mode, steps=steps, reasoning_effort=eff, thinking_trace=traces[eff])
                    examples.append(
                        OrchestratorSFTExample(
                            example_id=f"custom_{idx}_p{perm_i}_{eff}",
                            category="unseen_custom_catalog",
                            reasoning_effort=eff,
                            agents=agents_copy,
                            user_prompt=bp["prompt"],
                            plan=plan,
                            thinking_trace=traces[eff],
                            attachments=list(bp.get("attachments", [])),
                            include_io_hints=False,
                        )
                    )
            idx += 1
            continue

        bp = blueprints[idx % len(blueprints)]
        required_agents = {s.agent for s in bp["steps"]}
        for s in bp["steps"]:
            if s.loop_with:
                required_agents.add(s.loop_with.critic_agent)
        for t in bp.get("taboo_agents", []):
            required_agents.add(t)
        for d in bp.get("distractors", []):
            if d in SLMAGENTS_27_CONTRACTS:
                required_agents.add(d)

        if idx % 3 == 0:
            chosen_keys = list(all_27_keys)
        else:
            extra_pool = [k for k in all_27_keys if k not in required_agents]
            chosen_keys = list(required_agents) + rng.sample(extra_pool, min(len(extra_pool), rng.randint(2, 7)))

        for perm_i in range(permutations_per_prompt):
            do_alias = rng.random() < alias_probability
            cat_entries, mapped_steps, mapped_taboo, name_map = _apply_agent_aliasing(
                chosen_keys, bp["steps"], bp.get("taboo_agents", []), rng, enable_alias=do_alias
            )
            contrast_text = bp["contrast"]
            fb_text = bp.get("feedback", "")
            fb_note = bp.get("feedback_note", "")
            for orig_k, alias_v in name_map.items():
                if orig_k != alias_v:
                    contrast_text = contrast_text.replace(orig_k, alias_v)
                    fb_text = fb_text.replace(orig_k, alias_v)
                    fb_note = fb_note.replace(orig_k, alias_v)

            traces = _build_3_tier_thinking_traces(bp["goal"], mapped_steps, contrast_text, fb_note)
            for eff in REASONING_EFFORT_LEVELS:
                if len(examples) >= num_examples:
                    break
                if fb_text and eff == "low":
                    continue
                has_loop = any(s.loop_with is not None for s in mapped_steps)
                mode = "evaluator_optimizer" if has_loop else ("fast_direct" if len(mapped_steps) == 1 else "plan_dag")
                plan = OrchestratorPlan(mode=mode, steps=mapped_steps, reasoning_effort=eff, thinking_trace=traces[eff])
                examples.append(
                    OrchestratorSFTExample(
                        example_id=f"slm27_{idx}_p{perm_i}_{eff}",
                        category=bp["category"],
                        reasoning_effort=eff,
                        agents=cat_entries,
                        user_prompt=bp["prompt"],
                        plan=plan,
                        thinking_trace=traces[eff],
                        attachments=list(bp.get("attachments", [])),
                        taboo_agents=mapped_taboo,
                        feedback=fb_text,
                        include_io_hints=(not do_alias or perm_i % 2 == 0),
                    )
                )
        idx += 1

    return examples[:num_examples]


def convert_public_tool_row_to_orchestrator_sft(
    raw_row: Dict[str, Any],
    row_idx: int = 0,
    effort: str = "medium",
) -> Optional[OrchestratorSFTExample]:
    query = str(raw_row.get("query") or raw_row.get("question") or raw_row.get("instruction") or "").strip()
    raw_tools = raw_row.get("tools") or raw_row.get("functions") or "[]"
    raw_answers = raw_row.get("answers") or raw_row.get("tool_calls") or "[]"
    if not query:
        return None
    try:
        tools_list = json.loads(raw_tools) if isinstance(raw_tools, str) else list(raw_tools)
        calls_list = json.loads(raw_answers) if isinstance(raw_answers, str) else list(raw_answers)
    except Exception:
        return None
    if not isinstance(tools_list, list) or not tools_list or not isinstance(calls_list, list) or not calls_list:
        return None

    agents: List[Dict[str, Any]] = []
    tool_req_fields: Dict[str, List[str]] = {}
    for t in tools_list[:16]:
        if not isinstance(t, dict):
            continue
        fn = t.get("function", t)
        t_name = str(fn.get("name") or "").strip()
        t_desc = str(fn.get("description") or "External tool specialist").strip()
        if not t_name:
            continue
        params = fn.get("parameters") or {}
        props = params.get("properties") if isinstance(params, dict) else {}
        reqs = list(params.get("required") or (list(props.keys())[:3] if isinstance(props, dict) else ["query"]))
        tool_req_fields[t_name] = [str(r) for r in reqs[:4]] or ["query"]
        agents.append({"name": t_name, "description": t_desc})

    valid_names = {a["name"] for a in agents}
    steps: List[PlanStep] = []
    for s_idx, call in enumerate(calls_list[:5], start=1):
        if not isinstance(call, dict):
            continue
        c_name = str(call.get("name") or call.get("function", {}).get("name") or "").strip()
        if c_name not in valid_names:
            continue
        c_contract = infer_contract_from_description(
            c_name, next((a["description"] for a in agents if a["name"] == c_name), "")
        )
        deps = [f"s{s_idx - 1}"] if s_idx > 1 else []
        src = [f"$s{s_idx - 1}.output"] if s_idx > 1 else ["user_prompt"]
        steps.append(
            PlanStep(
                step_id=f"s{s_idx}",
                order=s_idx,
                agent=c_name,
                depends_on=deps,
                task=f"Invoke {c_name} for step {s_idx} of request",
                expected_input=ExpectedInput(src, c_contract.accepts[0], tool_req_fields.get(c_name, ["query"])),
                expected_output=ExpectedOutput(c_contract.emits, ["result"], c_contract.default_check, 2),
            )
        )
    if not steps:
        return None

    distractor_names = [a["name"] for a in agents if a["name"] not in {s.agent for s in steps}][:2]
    contrast = f"Selected {', '.join(s.agent for s in steps)} over {', '.join(distractor_names) or 'alternatives'}."
    traces = _build_3_tier_thinking_traces(query[:90], steps, contrast)
    eff = effort if effort in REASONING_EFFORT_LEVELS else "medium"
    plan = OrchestratorPlan(
        mode="fast_direct" if len(steps) == 1 else "plan_dag",
        steps=steps,
        reasoning_effort=eff,
        thinking_trace=traces[eff],
    )
    return OrchestratorSFTExample(
        example_id=f"pub_{row_idx}_{eff}",
        category="public_tool_converted",
        reasoning_effort=eff,
        agents=agents,
        user_prompt=query,
        plan=plan,
        thinking_trace=traces[eff],
        include_io_hints=False,
    )


def tokenize_sft_example_with_mask_and_spans(
    example: OrchestratorSFTExample,
    tokenizer: Any,
    max_seq_len: int = 4096,
) -> Dict[str, Any]:
    prompt_text, target_text = example.build_prompt_and_target()
    prompt_ids = list(tokenizer.encode(prompt_text, add_special_tokens=False))
    target_ids = list(tokenizer.encode(target_text, add_special_tokens=False))

    input_ids = (prompt_ids + target_ids)[:max_seq_len]
    prompt_len = min(len(prompt_ids), len(input_ids))
    labels = ([-100] * prompt_len + target_ids)[:max_seq_len]
    attention_mask = [1] * len(input_ids)

    # Native Seq2Seq Encoder-Decoder Split (`encoder_input_ids` -> Bidirectional Encoder, `decoder_labels` -> Cross-Attending Decoder)
    enc_ids = prompt_ids[: max(64, max_seq_len - 512)]
    enc_mask = [1] * len(enc_ids)
    dec_labels = target_ids[:512]
    think_start_id = 14
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        tid = tokenizer.convert_tokens_to_ids("<|think|>")
        if isinstance(tid, int) and tid >= 0:
            think_start_id = tid
    dec_input_ids = [think_start_id] + dec_labels[:-1] if dec_labels else [think_start_id]

    cand_first_toks: Dict[str, int] = {}
    for ag in example.agents:
        enc = tokenizer.encode(ag["name"], add_special_tokens=False)
        if enc:
            cand_first_toks[ag["name"]] = int(enc[0])

    full_text = prompt_text + target_text
    search_from = len(prompt_text)
    marker_str = '"agent":"'
    choice_spans: List[Dict[str, Any]] = []
    if len(cand_first_toks) >= 2:
        while True:
            found_idx = full_text.find(marker_str, search_from)
            if found_idx == -1:
                break
            val_char_start = found_idx + len(marker_str)
            search_from = val_char_start
            prefix_ids = tokenizer.encode(full_text[:val_char_start], add_special_tokens=False)
            decision_tok_pos = len(prefix_ids)
            dec_target_Offset = len(tokenizer.encode(target_text[: (val_char_start - len(prompt_text))], add_special_tokens=False))
            if prompt_len <= decision_tok_pos < len(input_ids):
                gold_tok = int(input_ids[decision_tok_pos])
                neg_toks = [tid for tid in cand_first_toks.values() if tid != gold_tok]
                if neg_toks:
                    choice_spans.append(
                        {
                            "pos": decision_tok_pos - 1,
                            "dec_pos": min(max(0, len(dec_labels) - 1), dec_target_Offset),
                            "gold_first_tok": gold_tok,
                            "neg_first_toks": sorted(set(neg_toks)),
                        }
                    )

    # WSP Token-Salience & 4-Class Discourse-Role Supervision Targets (aligned to Bidirectional Encoder tokens)
    wsp_targets = build_wsp_token_targets_for_prompt(example.user_prompt, tokenizer, max_len=len(enc_ids))
    wsp_sal = [1] * len(enc_ids)
    wsp_roles = [-100] * len(enc_ids)
    p_marker_idx = prompt_text.find("<|prompt|>\n")
    if p_marker_idx != -1:
        p_tok_offset = len(tokenizer.encode(prompt_text[: p_marker_idx + len("<|prompt|>\n")], add_special_tokens=False))
        for j, (sal_v, role_v) in enumerate(zip(wsp_targets["wsp_salience_targets"], wsp_targets["wsp_role_targets"])):
            pos_j = p_tok_offset + j
            if pos_j < len(enc_ids):
                wsp_sal[pos_j] = int(sal_v)
                wsp_roles[pos_j] = int(role_v)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "encoder_input_ids": enc_ids,
        "encoder_attention_mask": enc_mask,
        "decoder_input_ids": dec_input_ids,
        "decoder_labels": dec_labels,
        "prompt_mask_ratio": float(prompt_len) / float(max(1, len(input_ids))),
        "choice_spans": choice_spans,
        "wsp_salience_targets": wsp_sal,
        "wsp_role_targets": wsp_roles,
        "wsp_prompt_mask": [1 if r != -100 else 0 for r in wsp_roles],
    }


def mine_hard_negative_confusion_pairs(
    eval_records: Sequence[Dict[str, Any]],
    accuracy_floor: float = 0.985,
) -> Dict[str, Any]:
    per_gold_total: Counter = Counter()
    per_gold_correct: Counter = Counter()
    confusion_pairs: Counter = Counter()

    for rec in eval_records:
        g = str(rec.get("gold_agent", ""))
        p = str(rec.get("pred_agent", ""))
        if not g:
            continue
        per_gold_total[g] += 1
        if g == p:
            per_gold_correct[g] += 1
        else:
            confusion_pairs[(g, p)] += 1

    weak_agents: Dict[str, float] = {}
    for ag, tot in per_gold_total.items():
        acc = per_gold_correct[ag] / float(max(1, tot))
        if acc < accuracy_floor:
            weak_agents[ag] = round(acc, 4)

    oversample_pairs = [
        {"gold_agent": g, "confused_with": p, "count": cnt, "oversample_multiplier": 10}
        for (g, p), cnt in confusion_pairs.most_common(50)
    ]
    overall_acc = sum(per_gold_correct.values()) / float(max(1, sum(per_gold_total.values())))
    return {
        "overall_accuracy": round(overall_acc, 5),
        "meets_98_gate": overall_acc >= 0.98,
        "weak_agents_below_floor": weak_agents,
        "hard_negative_pairs": oversample_pairs,
    }


def pack_token_stream_to_uint16_shards(
    texts: Iterable[str],
    tokenizer: Any,
    output_dir: str,
    seq_len: int = 4096,
    tokens_per_shard: int = 50_000_000,
    eos_token_id: int = 2,
) -> List[str]:
    os.makedirs(output_dir, exist_ok=True)
    shard_paths: List[str] = []
    buffer: List[int] = []
    shard_idx = 0

    def _flush(tok_slice: List[int], idx: int) -> str:
        usable = (len(tok_slice) // (seq_len + 1)) * (seq_len + 1)
        arr = np.asarray(tok_slice[:usable], dtype=np.uint16)
        path = os.path.join(output_dir, f"shard_{idx:04d}.bin")
        arr.tofile(path)
        return path

    for doc in texts:
        if not doc:
            continue
        ids = tokenizer.encode(doc, add_special_tokens=False)
        if not ids:
            continue
        buffer.extend(ids)
        buffer.append(int(eos_token_id))
        while len(buffer) >= tokens_per_shard:
            chunk = buffer[:tokens_per_shard]
            buffer = buffer[tokens_per_shard:]
            if len(chunk) >= seq_len + 1:
                shard_paths.append(_flush(chunk, shard_idx))
                shard_idx += 1

    if len(buffer) >= seq_len + 1:
        shard_paths.append(_flush(buffer, shard_idx))

    return shard_paths


class PackedUint16ShardDataset(Dataset):
    def __init__(self, shard_paths: Sequence[str], seq_len: int = 4096) -> None:
        self.seq_len = seq_len
        self.stride = seq_len + 1
        self.memmaps: List[np.memmap] = []
        self.cumulative_counts: List[int] = []
        total = 0
        for p in shard_paths:
            mm = np.memmap(p, dtype=np.uint16, mode="r")
            n_seqs = len(mm) // self.stride
            if n_seqs > 0:
                self.memmaps.append(mm)
                total += n_seqs
                self.cumulative_counts.append(total)
        self.total_sequences = total

    def __len__(self) -> int:
        return self.total_sequences

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        shard_i = 0
        prev = 0
        for i, cum in enumerate(self.cumulative_counts):
            if idx < cum:
                shard_i = i
                break
            prev = cum
        local_idx = idx - prev
        start = local_idx * self.stride
        chunk = np.asarray(self.memmaps[shard_i][start : start + self.stride], dtype=np.int64)
        return {
            "input_ids": torch.from_numpy(chunk[:-1].copy()),
            "labels": torch.from_numpy(chunk[1:].copy()),
        }
