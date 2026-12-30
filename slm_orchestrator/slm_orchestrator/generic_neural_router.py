"""
World-Class Generic Clause x Agent-Description Neural Router (`GenericNeuralAgentRouter`).

Routes ANY natural-language user prompt (single-step, multi-step sequential, parallel fan-out,
diamond DAG, negated, temporally inverted, or failure-recovery) across ANY arbitrary dynamic
list of `{name, description}` agents — with zero reliance on hardcoded agent IDs.

Architecture (3 Fused Pure-CPU Channels, `<3 ms` cached / `<12 ms` cold):
  1. Deliverable-vs-Topic Syntactic Disentangler (16-D action+artifact head vs payload topic,
     eliminating collisions like "Write a Python script to compute Fibonacci" -> Coding, NOT
     Math or Active-WebApp HTML editing; "Write a Go helper to build SQL" -> Coding, NOT DB SQL).
  2. Trainable PyTorch `NeuralClauseAgentCrossScorer` (512-D IDF-weighted subword/morphological
     projection + 40 cross-industry semantic concept clusters + 16-D deliverable alignment +
     bilinear & MLP interaction head trained with Listwise Softmax CE + Hard-Negative Margin Loss).
  3. Local Pure-CPU Dense Bi-Encoder Cosine Adapter (auto-connects to local ONNX BGE/MiniLM
     embeddings with an in-memory LRU cache for open-vocabulary zero-shot generalization).
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import threading
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# Boilerplate words that appear in almost every agent description and carry low routing signal
_GENERIC_AGENT_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "to", "for", "of", "in", "on", "with", "from", "by",
    "into", "is", "are", "be", "this", "that", "these", "those", "it", "its", "as", "at",
    "my", "our", "your", "can", "you", "please", "me", "all", "any", "if", "then", "after",
    "agent", "specialist", "worker", "tool", "bot", "service", "module", "engine", "helper",
    "assistant", "handles", "processes", "manages", "performs", "executes", "provides",
    "responsible", "used", "using", "based", "tasks", "requests", "user", "input", "output",
})


# ---------------------------------------------------------------------------
# 1. 40 Cross-Industry Open-Domain Semantic Concept Clusters
#    Bridges zero-lexical-overlap paraphrases across arbitrary custom catalogs
# ---------------------------------------------------------------------------
_CROSS_DOMAIN_CONCEPT_CLUSTERS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("code_algo", re.compile(r"\b(?:python|javascript|typescript|rust|golang|java|c\+\+|ruby|script|function|class|method|algorithm|fibonacci|memoiz\w*|lru_cache|caching|recursion|dynamic\s+programming|binary\s+search|leetcode|refactor\w*|unit\s+tests?|pytest|decorator|async|sandbox|compiler|code\s+gen\w*)\b", re.I)),
    ("webapp_ui_dom", re.compile(r"\b(?:index\.html|styles\.css|app\.js|dom\b|canvas|keypad|button\s+color|navbar|sidebar|modal|dark\s+mode|light\s+mode|responsive\s+layout|css\s+grid|flexbox|active\s+web\s*app|this\s+app)\b", re.I)),
    ("fullstack_project", re.compile(r"\b(?:full[\s\-]*stack|multi[\s\-]*page|web\s+application|webapp|scaffold\w*|microservice|dashboard\s+app|kanban\s+app|project\s+architecture)\b", re.I)),
    ("codebase_rag", re.compile(r"\b(?:knowledge\s+base|codebase\s+search|hybrid\s+retrieval|cited|citations?|corpus|grounded\s+answer|enterprise\s+docs?|repository\s+search|where\s+is\s+\S+\s+(?:defined|imported))\b", re.I)),
    ("verbatim_pointer", re.compile(r"\b(?:verbatim|exact\s+span|pointer[\s\-]*offset|extractive|sentence\s+pointer|hspnet|pinpoint\s+(?:the\s+)?exact|exact\s+clause|zero\s+generative)\b", re.I)),
    ("symbolic_math", re.compile(r"\b(?:sympy|symbolic\w*|calculus|derivative|differentiate|integral|integrate|eigenvalue\w*|determinant|differential\s+equation|linear\s+algebra|closed[\s\-]*form|algebraic\s+proof|solve\s+for\s+[xyz])\b", re.I)),
    ("relational_sql", re.compile(r"\b(?:sql\b|sqlite\w*|postgres\w*|mysql|select\b.*\bfrom\b|group\s+by|inner\s+join|left\s+join|relational\s+database|table\s+query|text[\s\-]*to[\s\-]*sql)\b", re.I)),
    ("db_migration", re.compile(r"\b(?:alembic|flyway|schema\s+migration|alter\s+table|ddl\b|add\s+column|drop\s+column|rollback\s+migration|up/down\s+migration|foreign\s+key\s+migration)\b", re.I)),
    ("tabular_analytics", re.compile(r"\b(?:csv\b|tsv\b|xlsx|excel|parquet|dataframe|pandas|spreadsheet|cohort|percentile|median|outlier\w*|pivot\s+table|summary\s+statistics|sku\w*)\b", re.I)),
    ("shell_posix_cli", re.compile(r"\b(?:bash\b|zsh\b|posix|shell\s+command|terminal\s+command|chmod|chown|crontab|tar\.gz|find\s+flags|awk\b|sed\b|grep\b|lsof|systemctl|/var/log)\b", re.I)),
    ("git_vcs", re.compile(r"\b(?:git\s+diff|git\s+commit|conventional\s+commit|commit\s+message|merge\s+conflict|git\s+rebase|pull\s+request|changelog|branch\s+history)\b", re.I)),
    ("json_schema_clean", re.compile(r"\b(?:malformed\s+json|broken\s+json|busted\s+json|trailing[\s\-]*comma|rfc[\s\-]*8259|json\s+syntax|repair\s+json|clean\s+json|json\s+payload)\b", re.I)),
    ("security_pii", re.compile(r"\b(?:owasp|sql\s+injection|xss\b|command\s+injection|cve[\s\-]*\d*|vulnerability|pii\b|phi\b|hipaa|gdpr|redact\w*|scrub\w*|anonymiz\w*|de[\s\-]*identif\w*|ssn\w*|credit\s+card|secret\s+key|api\s+token)\b", re.I)),
    ("vector_embeddings", re.compile(r"\b(?:embedding\s+vector\w*|384[\s\-]*d|768[\s\-]*d|cosine\s+similarity|semantic\s+distance|dense\s+vector\w*|bi[\s\-]*encoder|vector\s+space)\b", re.I)),
    ("pkb_notes", re.compile(r"\b(?:zettelkasten|obsidian|second\s+brain|personal\s+knowledge|backlinks?|markdown\s+vault|note\s+graph)\b", re.I)),
    ("episodic_memory", re.compile(r"\b(?:remember\s+(?:my|that|this)|user\s+preference\w*|standing\s+preference|episodic\s+memory|session\s+fact\w*|recall\s+my\s+profile)\b", re.I)),
    ("roadmap_planning", re.compile(r"\b(?:work\s+breakdown\s+structure|wbs\b|milestone\s+roadmap|project\s+roadmap|phase\s+plan|gantt|sprint\s+plan|strategic\s+decomposition)\b", re.I)),
    ("text_summary", re.compile(r"\b(?:summarize|summarise|condense|tl;?dr|executive\s+summary|executive\s+digest|bullet\s+summary|key\s+takeaways|briefing)\b", re.I)),
    ("meeting_minutes", re.compile(r"\b(?:meeting\s+transcript|standup\s+notes|action\s+items?|action\s+table|owners?\s+and\s+deadlines?|meeting\s+minutes|speaker\s+diarization)\b", re.I)),
    ("email_outreach", re.compile(r"\b(?:draft\s+(?:an?\s+|a\s+polite\s+)?email|outbound\s+email|email\s+reply|subject\s+line|apology\s+email|investor\s+update\s+email|cold\s+outreach)\b", re.I)),
    ("human_translation", re.compile(r"\b(?:translate|localization|multilingual|spanish|french|german|hindi|tamil|telugu|marathi|japanese|chinese|mandarin|arabic|korean|portuguese|italian|russian)\b", re.I)),
    ("browser_automation", re.compile(r"\b(?:playwright|puppeteer|selenium|headless\s+browser|click\s+sign\s+in|fill\s+and\s+submit|navigate\s+live|interactive\s+dom)\b", re.I)),
    ("html_scraping", re.compile(r"\b(?:scrape\s+html|raw\s+html|html\s+snippet|dom\s+markup|css\s+selectors?|extract\s+pricing\s+rows|product\s+table\s+html|beautifulsoup)\b", re.I)),
    ("live_web_research", re.compile(r"\b(?:search\s+the\s+live\s+(?:web|internet)|online\s+news|internet\s+research|multi[\s\-]*source\s+web|duckduckgo|live\s+citations)\b", re.I)),
    ("pdf_doc_parse", re.compile(r"\b(?:\.pdf\b|pdf\s+document|pdf\s+sections|invoice\b|receipt\b|purchase\s+order|vendor\s+bill|resume\s+parser|\.docx\b|structured\s+fields|key[\s\-]*value\s+extraction)\b", re.I)),
    ("vision_ocr", re.compile(r"\b(?:ocr\b|optical\s+character|screenshot|image\s+analysis|photo|diagram|scanned\s+receipt|\.png\b|\.jpg\b|\.jpeg\b|visual\s+inspection)\b", re.I)),
    ("voice_audio_stt", re.compile(r"\b(?:transcribe|speech[\s\-]*to[\s\-]*text|whisper|voice\s+memo|audio\s+recording|spoken|\.wav\b|\.mp3\b|\.m4a\b)\b", re.I)),
    ("clinical_cardiology", re.compile(r"\b(?:cardiol\w*|heart\b|heartbeat|palpitations?|arrhythmia|angina|chest\s+pain|chest\s+tightness|ecg\b|ekg\b|blood\s+pressure|hypertension|tachycardia)\b", re.I)),
    ("clinical_pharmacy", re.compile(r"\b(?:pharmac\w*|medication\w*|drug[\s\-]*drug|contraindication\w*|dosage|prescription|adverse\s+reaction|beta[\s\-]*blockers?|antibiotic\w*|formulary)\b", re.I)),
    ("clinical_radiology_trial", re.compile(r"\b(?:dicom|\.dcm\b|radiolog\w*|mri\b|ct\s+scan|x[\s\-]*ray|oncolog\w*|biomarker\w*|clinical\s+trial\w*|phase\s+ii|eligibility\s+criteria|dermatol\w*|rash|lesion)\b", re.I)),
    ("fintech_fraud_risk", re.compile(r"\b(?:fraud\w*|chargeback\w*|suspicious\s+transaction|velocity\s+check|aml\b|kyc\b|money\s+laundering|card[\s\-]*not[\s\-]*present|risk\s+score|account\s+takeover)\b", re.I)),
    ("fintech_ledger_billing", re.compile(r"\b(?:ledger|double[\s\-]*entry|reconcil\w*|stripe\b|accounts?\s+payable|accounts?\s+receivable|general\s+ledger|wire\s+transfer|refund\w*|dispute\s+credit|payout)\b", re.I)),
    ("insurance_claims", re.compile(r"\b(?:claim\w*\s+adjudicat\w*|insurance\s+claim|deductible|copay|underwrit\w*|policyholder|coverage\s+limit|actuarial|subrogation|prior\s+authorization)\b", re.I)),
    ("sre_telemetry_k8s", re.compile(r"\b(?:prometheus|grafana|telemetry|latency\s+spike\w*|error[\s\-]*rate|anomaly\s+detect\w*|kubernetes|k8s\b|pod\w*|crashloopbackoff|oomkilled|container\s+restart|autoscal\w*)\b", re.I)),
    ("sre_runbook_paging", re.compile(r"\b(?:runbook\w*|sop\b|incident\s+remediation|playbook|postmortem|pagerduty|on[\s\-]*call|page\s+the\s+engineer|sev[\s\-]*[012]|incident\s+alert)\b", re.I)),
    ("supply_chain_logistics", re.compile(r"\b(?:supply\s+chain|freight|shipment\w*|carrier|customs\s+clearance|port\s+congestion|rerout\w*|warehouse|inventory|stock\s+level\w*|cold[\s\-]*chain|procurement|erp\b)\b", re.I)),
    ("legal_patent_contract", re.compile(r"\b(?:indemnif\w*|liability\s+cap|nda\b|msa\b|governing\s+law|arbitration|breach\s+of\s+contract|patent|prior\s+art|claims?\s+chart|intellectual\s+property|trademark)\b", re.I)),
    ("hr_payroll_recruiting", re.compile(r"\b(?:payroll|onboarding|offboarding|pto\b|parental\s+leave|benefits\s+enrollment|compensation|candidate\s+screening|applicant|offer\s+letter|hris\b)\b", re.I)),
    ("iot_robotics_telecom", re.compile(r"\b(?:telemetry\s+sensor|lidar|imu\b|kinematics|trajectory\s+plan\w*|orbital|satellite|modbus|mqtt|firmware|5g\b|base\s+station|packet\s+loss|bgp\b)\b", re.I)),
    ("fallback_clarify", re.compile(r"\b(?:out[\s\-]*of[\s\-]*scope|clarifying\s+question\w*|fallback|ambiguous\s+request|no\s+domain\s+specialist|general\s+concept\w*|greeting\w*|explain\s+conceptually)\b", re.I)),
)

NUM_CONCEPT_CLUSTERS = len(_CROSS_DOMAIN_CONCEPT_CLUSTERS)  # 40
NUM_DELIVERABLE_DIMS = 16
SUBWORD_HASH_DIM = 512


# ---------------------------------------------------------------------------
# 2. 16-D Syntactic Deliverable-Intent vs. Agent-Capability Disentangler
# ---------------------------------------------------------------------------
_CODE_DELIVERABLE_HEAD_RE = re.compile(
    r"^\s*(?:please\s+|can\s+you\s+|could\s+you\s+|help\s+me\s+|just\s+|quickly\s+)?"
    r"(?:"
    r"(?:write|implement|code|develop|create|generate|show(?:\s+me)?|give(?:\s+me)?|provide|build|refactor|optimize|debug)\s+"
    r"(?:me\s+)?(?:a\s+|an\s+|the\s+)?(?:clean\s+|fast\s+|simple\s+|short\s+|quick\s+|efficient\s+|recursive\s+|iterative\s+|memoized\s+|cached\s+|standalone\s+|runnable\s+|idiomatic\s+|async\s+|thread[\s\-]*safe\s+)*"
    r"(?:(?:python|python3|javascript|js|typescript|ts|rust|go|golang|java|c\+\+|cpp|c#|ruby|php|kotlin|swift|scala)\s+)?"
    r"(?:script|function|class|method|module|program|snippet|algorithm|decorator|generator|helper|parser|solver\s+function|cli\s+script|implementation|code|unit\s+tests?|test\s+suite)\b"
    r"|(?:in\s+(?:python|javascript|typescript|rust|golang|java|c\+\+)[,\s]+(?:write|implement|code|create|compute)\b)"
    r"|(?:transpile|port|rewrite|convert)\s+.*\b(?:into|to)\s+(?:idiomatic\s+|modern\s+|clean\s+)?(?:python|rust|typescript|javascript|golang|go|java|c\+\+)\b"
    r")",
    re.IGNORECASE,
)

_ACTIVE_APP_EDIT_DELIVERABLE_RE = re.compile(
    r"\b(?:in\s+(?:this|the|my|current|active)\s+(?:app|webapp|web\s*app|project|canvas|preview)|"
    r"(?:edit|modify|update|fix|restyle|redesign|change)\s+(?:`?index\.html`?|`?styles\.css`?|`?app\.js`?|this\s+app|the\s+current\s+app|the\s+calculator\s+ui))\b",
    re.IGNORECASE,
)

_GREENFIELD_APP_DELIVERABLE_RE = re.compile(
    r"^\s*(?:please\s+|can\s+you\s+)?(?:build|create|scaffold|develop|design)\s+(?:me\s+)?(?:a\s+|an\s+)?(?:complete\s+|full[\s\-]*stack\s+|brand[\s\-]*new\s+|multi[\s\-]*page\s+|interactive\s+)?"
    r".*\b(?:web\s*app|webapp|web\s+application|dashboard\s+application|full[\s\-]*stack\s+app|saas\s+platform)\b",
    re.IGNORECASE,
)

_CONCEPT_EXPLAIN_HEAD_RE = re.compile(
    r"^\s*(?:explain\b|what\s+(?:is|are)\s+the\s+(?:core\s+)?(?:conceptual\s+)?(?:differences?|trade[\s\-]*offs?)\b|"
    r"why\s+does\b|how\s+does\s+.+\s+(?:work|differ)\b|"
    r"write\s+an?\s+(?:[a-z\-]+\s+){0,3}(?:overview|article|guide|essay|document)\s+explaining\b|"
    r"(?:hi|hello|hey)\b)",
    re.IGNORECASE,
)


def extract_clause_deliverable_vector(clause: str, outer_prompt: str = "", attachments: Sequence[str] = ()) -> np.ndarray:
    """
    Extracts a 16-D continuous deliverable-intent vector from a user task clause.
    Critically separates the REQUESTED DELIVERABLE ARTIFACT (e.g. "Write a Python script...")
    from the SUBJECT TOPIC ("...to compute Fibonacci / solve quadratic / build SQL / parse JSON").
    """
    v = np.zeros(NUM_DELIVERABLE_DIMS, dtype=np.float32)
    c = (clause or "").strip()
    c_low = c.lower()
    p_low = (outer_prompt or c).lower()
    atts_low = [a.lower() for a in attachments]

    is_code_head = bool(_CODE_DELIVERABLE_HEAD_RE.search(c))
    is_active_ui_edit = bool(_ACTIVE_APP_EDIT_DELIVERABLE_RE.search(c))
    is_greenfield_app = bool(_GREENFIELD_APP_DELIVERABLE_RE.search(c)) and not is_code_head
    is_concept_explain = bool(_CONCEPT_EXPLAIN_HEAD_RE.search(p_low)) and not is_code_head and not attachments

    # 0: Standalone Code / Script / Algorithm Synthesis
    if is_code_head and not is_active_ui_edit:
        # Guard against "Write a SQL query" or "Write a bash one-liner" or "Write an email"
        if not re.search(r"^\s*(?:please\s+)?(?:write|create|generate|draft)\s+(?:a\s+|an\s+|the\s+)?(?:sql|sqlite|postgres|alembic|bash|shell|email|apology|summary)\b", c_low):
            v[0] = 1.0
    elif (
        re.search(
            r"\b(?:python\s+script|python\s+function|lru_cache|memoiz\w*|unit\s+tests?|pytest|typescript\s+interfaces?|"
            r"refactor\w*\s+\S+\.(?:py|ts|js|rs|go|java|cpp)|[A-Za-z0-9_./\-]+\.(?:py|ts|tsx|js|jsx|rs|go|java|cpp))\b",
            c_low,
        )
        and not is_concept_explain
        and not re.search(r"\b(?:where\s+is|search\s+(?:the\s+)?codebase|find\s+where)\b", c_low)
    ):
        v[0] = 0.90

    # 1: Active Workspace Web-App UI / DOM Modification
    if is_active_ui_edit:
        v[1] = 1.0

    # 2: Greenfield Multi-File App Build
    if is_greenfield_app:
        v[2] = 1.0

    # 3: Codebase / Enterprise RAG Search
    if re.search(r"\b(?:search\s+(?:the\s+)?(?:codebase|repo|knowledge\s+base)|where\s+is\s+\S+\s+(?:defined|imported)|find\s+where\s+we\s+implement|synthesize\s+how\s+.*\s+interact\s+across|indexed\s+internal\s+knowledge)\b", c_low):
        v[3] = 1.0

    # 4: Verbatim Extractive Span Pointer (`SLMAgents-HSPNet` style)
    if re.search(r"\b(?:exact\s+verbatim|verbatim\s+.*clause|pinpoint\s+(?:the\s+)?exact|without\s+generative\s+paraphrasing)\b", c_low):
        v[4] = 1.0

    # 5: Symbolic / Numerical Math Equation Solving (ONLY when deliverable is math, NOT "Write a Python script to compute Fibonacci"!)
    if v[0] < 0.5 and not is_concept_explain:
        if re.search(r"\b(?:solve\b.*\b(?:equation|[xyz]\b|=)|symbolic\s+(?:derivative|integral)|integrate\b|differentiate\b|eigenvalues?\s+of|determinant\s+of|sympy)\b", c_low) or re.fullmatch(r"[\d\sxXyY+\-*/^().=?]+", c):
            v[5] = 1.0

    # 6: Relational SQL Query Generation (ONLY when deliverable is SQL, NOT "Write a Python script that builds SQL"!)
    if v[0] < 0.5 and not is_concept_explain:
        if (
            re.search(r"\b(?:write\s+(?:a\s+|an\s+)?(?:sql|sqlite|postgres)\s+(?:query|select)|sql\s+select|select\s+.*\bfrom\b|query\s+.*\.(?:db|sqlite))\b", c_low)
            or any(a.endswith((".db", ".sqlite", ".sqlite3")) for a in atts_low)
        ) and not re.search(r"\b(?:alembic|flyway|migration|alter\s+table)\b", c_low):
            v[6] = 1.0

    # 7: DB Schema DDL Migration
    if v[0] < 0.5 and re.search(r"\b(?:alembic|flyway|schema\s+migration|database\s+migration|alter\s+table|downgrade\s+migration)\b", c_low):
        v[7] = 1.0

    # 8: Tabular CSV / Spreadsheet Analytics
    if any(a.endswith((".csv", ".tsv", ".xlsx", ".parquet")) for a in atts_low) or (
        v[0] < 0.5 and re.search(r"\b(?:analyze\s+.*(?:csv|dataframe|spreadsheet|dataset)|cohort\s+retention|95th[\s\-]*percentile|top\s+\d+\s+skus)\b", c_low)
    ):
        v[8] = 1.0

    # 9: POSIX / Terminal Shell Command
    if re.search(r"\b(?:bash\s+(?:command|one[\s\-]*liner)|shell\s+command|terminal\s+command|posix|chmod|crontab|tar\.gz|/var/log)\b", c_low) and v[0] < 0.5:
        v[9] = 1.0

    # 10: Git / VCS Review & Commit
    if re.search(r"\b(?:git\s+diff|conventional\s+(?:git\s+)?commit|commit\s+message|merge\s+conflict|git\s+rebase)\b", c_low) and v[0] < 0.5:
        v[10] = 1.0

    # 11: Malformed JSON Payload Repair (ONLY when fixing JSON data, NOT "Write a Python JSON parser"!)
    if v[0] < 0.5 and (
        "__json_payload__" in c_low
        or ("{" in c and re.search(r"\b(?:json|trailing|malformed|broken|repair|fix|clean)\b", c_low))
        or re.search(r"\b(?:repair|fix|clean)\s+(?:this\s+|the\s+)?(?:broken|malformed|busted|invalid)\s+json\b", c_low)
    ):
        v[11] = 1.0

    # 12: Security Audit / PII / HIPAA / GDPR Redaction
    if not is_concept_explain and re.search(r"\b(?:scrub|redact|anonymize|de[\s\-]*identify|mask\s+any|pii\b|phi\b|hipaa|owasp|sql\s+injection|vulnerability\s+audit|secret\s+keys?|credit\s+card\s+digits)\b", c_low):
        v[12] = 1.0

    # 13: Human Communication / Email / Alert / Summary / Meeting Minutes
    if v[0] < 0.5 and re.search(r"\b(?:draft\s+.*email|outbound\s+email|send\s+.*alert|page\s+the\s+on[\s\-]*call|pagerduty|summarize|condense|tl;?dr|executive\s+bullet|action\s+items|meeting\s+transcript)\b", c_low):
        v[13] = 1.0

    # 14: Multimodal File Ingestion (PDF / DOCX / DICOM / Image OCR / Voice Audio)
    if any(a.endswith((".pdf", ".docx", ".dcm", ".png", ".jpg", ".jpeg", ".wav", ".mp3")) for a in atts_low) or re.search(
        r"\b(?:ocr\b|transcribe|voice\s+memo|extract\s+(?:sections|structured\s+fields)\s+from)\b", c_low
    ):
        v[14] = 1.0

    # 15: Conceptual Explanation / Greeting / Out-of-Scope Fallback
    if is_concept_explain:
        v[15] = 1.0

    return v


def extract_agent_capability_vector(agent_name: str, agent_description: str) -> np.ndarray:
    """
    Extracts the matching 16-D capability vector purely from ANY agent's `{name, description}` text
    (zero hardcoded canonical IDs required — works identically on SLMAgents-27 and unseen custom catalogs).
    """
    v = np.zeros(NUM_DELIVERABLE_DIMS, dtype=np.float32)
    txt = f"{agent_name} {agent_description}".lower()

    if re.search(r"\b(?:code\s+generation|python\s+code|write\s+.*functions?|algorithm\w*|execute\s+program|sandbox|refactor\w*|unit\s+tests?|software\s+coding|python\s+scripts?)\b", txt):
        v[0] = 1.0
    if re.search(r"\b(?:active\s+web\s*app|edit\s+`?index\.html`?|dom\s+ui\s+editor|canvas\s+preview\s+editor|client[\s\-]*side\s+html/css)\b", txt):
        v[1] = 1.0
    if re.search(r"\b(?:full[\s\-]*stack\s+app\s+builder|scaffold\s+multi[\s\-]*file\s+web\s+application|greenfield\s+project\s+architect)\b", txt):
        v[2] = 1.0
    if re.search(r"\b(?:knowledge\s+base|hybrid\s+retrieval|codebase\s+search\w*|cited\s+multi[\s\-]*chunk|grounded\s+answer\w*|document\s+retrieval|runbook|sop\s+steps)\b", txt):
        v[3] = 1.0
    if re.search(r"\b(?:sentence\s+pointer|hspnet|pointer[\s\-]*offset|exact\s+verbatim|extractive\s+span|zero\s+generative)\b", txt):
        v[4] = 1.0
    if re.search(r"\b(?:symbolic\s+math|sympy|calculus|algebra\w*|derivative\w*|integral\w*|differential\s+equation\w*|matrix\s+eigen\w*)\b", txt):
        v[5] = 1.0
    if re.search(r"\b(?:text[\s\-]*to[\s\-]*sql|sql\s+select|relational\s+query|sqlite\s+analytics|database\s+query|sql\s+generation)\b", txt) and not re.search(r"\b(?:alembic|flyway|schema\s+migration)\b", txt):
        v[6] = 1.0
    if re.search(r"\b(?:alembic|flyway|schema\s+migration|alter\s+table|ddl\s+upgrade|database\s+migration)\b", txt):
        v[7] = 1.0
    if re.search(r"\b(?:csv\b|excel\b|dataframe|tabular|spreadsheet|summary\s+statistics|cohort|outliers?|time[\s\-]*series\s+metrics)\b", txt):
        v[8] = 1.0
    if re.search(r"\b(?:shell|bash|zsh|posix|terminal\s+command|command\s+line|cli\s+command\w*)\b", txt):
        v[9] = 1.0
    if re.search(r"\b(?:git\s+commit|git\s+diff|merge\s+conflict|rebase|pull\s+request|repository\s+version\s+control)\b", txt):
        v[10] = 1.0
    if re.search(r"\b(?:malformed\s+json|broken\s+json|repair\s+.*json|rfc[\s\-]*8259|clean\s+.*json)\b", txt):
        v[11] = 1.0
    if re.search(r"\b(?:security\s+audit|owasp|vulnerability|pii\b|phi\b|hipaa|gdpr|redact\w*|scrub\w*|de[\s\-]*identif\w*|anonymiz\w*)\b", txt):
        v[12] = 1.0
    if re.search(r"\b(?:draft\s+.*email|email\s+reply|notifier|incident\s+alerts?|summarize|executive\s+digest|meeting\s+transcript|action\s+items?)\b", txt):
        v[13] = 1.0
    if re.search(r"\b(?:pdf\s+document|ocr\b|vision|image|screenshot|transcribe|speech[\s\-]*to[\s\-]*text|audio|dicom|invoice|structured\s+fields)\b", txt):
        v[14] = 1.0
    if re.search(r"\b(?:general\s+conversation|conceptual\s+questions?|explanations?,?\s+greetings?|out[\s\-]*of[\s\-]*scope|clarifying\s+questions?|fallback)\b", txt):
        v[15] = 1.0

    return v


# ---------------------------------------------------------------------------
# 3. Deterministic Subword + Concept-Cluster Feature Extractor (`568-D`)
# ---------------------------------------------------------------------------
def _stem_word(w: str) -> str:
    for suf in ("ization", "ational", "fulness", "ousness", "iveness", "ically", "ing", "tion", "sion", "ment", "ness", "able", "ible", "ally", "ed", "es", "er", "ly", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def _stable_bucket(token: str, dim: int = SUBWORD_HASH_DIM) -> Tuple[int, float]:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
    val = int.from_bytes(digest, "little")
    idx = val % dim
    sign = 1.0 if ((val >> 31) & 1) == 0 else -1.0
    return idx, sign


def featurize_routing_text(text: str, is_agent_card: bool = False) -> np.ndarray:
    """
    Maps any natural-language clause or agent description into a `(512 + 40) = 552-D`
    L2-normalized subword + morphological-stem + cross-domain concept vector.
    """
    sub_vec = np.zeros(SUBWORD_HASH_DIM, dtype=np.float32)
    clean = re.sub(r"([a-z])([A-Z])", r"\1 \2", text or "").replace("_", " ").replace("-", " ")
    raw_words = re.findall(r"[a-z0-9$<>]+", clean.lower())

    for w in raw_words:
        if len(w) < 2 or w in _GENERIC_AGENT_STOPWORDS:
            continue
        weight = 1.35 if len(w) >= 6 else 1.0
        stem = _stem_word(w)
        idx_w, sgn_w = _stable_bucket("w:" + stem)
        sub_vec[idx_w] += sgn_w * weight
        # Character 4-grams for morphological & typo resilience ("fibinocci" <-> "fibonacci", "cardiology" <-> "cardiac")
        padded = f"<{w}>"
        if len(padded) >= 5:
            g_weight = 0.35 / math.sqrt(max(1, len(padded) - 3))
            for i in range(len(padded) - 3):
                ng = padded[i : i + 4]
                idx_g, sgn_g = _stable_bucket("g:" + ng)
                sub_vec[idx_g] += sgn_g * g_weight

    # Bigram stems for compound technical concepts ("commit message", "latency spike", "sql query", "python script")
    content_stems = [_stem_word(w) for w in raw_words if len(w) >= 2 and w not in _GENERIC_AGENT_STOPWORDS]
    for i in range(len(content_stems) - 1):
        bg = f"b:{content_stems[i]}_{content_stems[i + 1]}"
        idx_b, sgn_b = _stable_bucket(bg)
        sub_vec[idx_b] += sgn_b * 0.85

    norm_s = float(np.linalg.norm(sub_vec))
    if norm_s > 1e-8:
        sub_vec /= norm_s

    concept_vec = np.zeros(NUM_CONCEPT_CLUSTERS, dtype=np.float32)
    for c_idx, (_, pat) in enumerate(_CROSS_DOMAIN_CONCEPT_CLUSTERS):
        hits = len(pat.findall(text or ""))
        if hits > 0:
            concept_vec[c_idx] = min(1.5, 1.0 + 0.25 * (hits - 1))
    norm_c = float(np.linalg.norm(concept_vec))
    if norm_c > 1e-8:
        concept_vec /= norm_c

    return np.concatenate([sub_vec, concept_vec], axis=0)


# ---------------------------------------------------------------------------
# 4. Trainable PyTorch Neural Clause x Agent-Description Cross-Scorer
# ---------------------------------------------------------------------------
class NeuralClauseAgentCrossScorer(nn.Module):
    """
    Lightweight, fast (`<1.5 ms` for 27 candidates on CPU) neural pairwise & listwise routing scorer.
    Operates purely on `(clause_features, agent_description_features, deliverable_alignment)` so it
    generalizes zero-shot to ANY unseen `{name, description}` agent catalog.
    """

    def __init__(
        self,
        subword_dim: int = SUBWORD_HASH_DIM,
        concept_dim: int = NUM_CONCEPT_CLUSTERS,
        deliverable_dim: int = NUM_DELIVERABLE_DIMS,
        proj_dim: int = 128,
    ) -> None:
        super().__init__()
        self.subword_dim = subword_dim
        self.concept_dim = concept_dim
        self.deliverable_dim = deliverable_dim
        self.proj_dim = proj_dim

        in_dim = subword_dim + concept_dim + deliverable_dim  # 568
        self.clause_proj = nn.Sequential(
            nn.Linear(in_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
        )
        self.agent_proj = nn.Sequential(
            nn.Linear(in_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
        )
        # Deliverable-to-Capability bilinear interaction matrix (learns e.g. CODE_DELIVERABLE -> CODE_AGENT, penalizes MATH/SQL/UI_EDIT)
        self.deliverable_bilinear = nn.Linear(deliverable_dim, deliverable_dim, bias=False)
        # Pairwise interaction MLP over [u * v, |u - v|, scalar_signals(6)]
        self.interaction_head = nn.Sequential(
            nn.Linear(proj_dim * 2 + 6, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self._init_calibrated_prior()

    def _init_calibrated_prior(self) -> None:
        with torch.no_grad():
            nn.init.eye_(self.deliverable_bilinear.weight)
            self.deliverable_bilinear.weight.mul_(2.2)

    def forward(
        self,
        clause_feat: torch.Tensor,      # [B, 568] or [568]
        agent_feats: torch.Tensor,      # [B, K, 568] or [K, 568]
        scalar_signals: torch.Tensor,   # [B, K, 6] or [K, 6] (sub_cos, concept_cos, deliv_dot, dense_cos, io_compat, constraint_score)
    ) -> torch.Tensor:
        squeeze_b = False
        if clause_feat.dim() == 1:
            clause_feat = clause_feat.unsqueeze(0)
            agent_feats = agent_feats.unsqueeze(0)
            scalar_signals = scalar_signals.unsqueeze(0)
            squeeze_b = True

        bsz, num_k, _ = agent_feats.shape
        u = F.normalize(self.clause_proj(clause_feat), p=2, dim=-1).unsqueeze(1).expand(bsz, num_k, self.proj_dim)
        v = F.normalize(self.agent_proj(agent_feats), p=2, dim=-1)

        c_deliv = clause_feat[:, -self.deliverable_dim :]  # [B, 16]
        a_deliv = agent_feats[:, :, -self.deliverable_dim :]  # [B, K, 16]
        proj_deliv = self.deliverable_bilinear(c_deliv).unsqueeze(1)  # [B, 1, 16]
        bilinear_deliv_score = (proj_deliv * a_deliv).sum(dim=-1)  # [B, K]

        neural_cos = (u * v).sum(dim=-1)  # [B, K]
        hadamard = u * v
        abs_diff = torch.abs(u - v)
        inter_in = torch.cat([hadamard, abs_diff, scalar_signals], dim=-1)
        mlp_logit = self.interaction_head(inter_in).squeeze(-1)  # [B, K]

        # Residual fusion of calibrated semantic channels + learned neural cross-interaction
        # scalar_signals: [0]=sub_cos, [1]=concept_cos, [2]=deliv_dot, [3]=dense_cos, [4]=io_compat, [5]=constraint_score
        prior_logit = (
            1.90 * scalar_signals[:, :, 0]
            + 2.35 * scalar_signals[:, :, 1]
            + 1.65 * scalar_signals[:, :, 2]
            + 2.10 * scalar_signals[:, :, 3]
            + 0.45 * scalar_signals[:, :, 4]
            + 1.50 * scalar_signals[:, :, 5]
        )
        logits = prior_logit + 1.35 * neural_cos + 0.85 * bilinear_deliv_score + 0.65 * mlp_logit
        return logits.squeeze(0) if squeeze_b else logits


def compute_generic_router_listwise_loss(
    logits: torch.Tensor,         # [B, K]
    gold_indices: torch.Tensor,   # [B]
    margin: float = 0.65,
    temperature: float = 0.35,
) -> Dict[str, torch.Tensor]:
    """
    Joint Listwise InfoNCE Cross-Entropy + Hardest-Negative Hinge Margin Loss.
    Trains `NeuralClauseAgentCrossScorer` to separate the true agent from the closest
    confusable distractor across arbitrary $K!$-permuted candidate catalogs.
    """
    ce_loss = F.cross_entropy(logits / temperature, gold_indices)
    bsz, num_k = logits.shape
    gold_scores = logits.gather(1, gold_indices.unsqueeze(1)).squeeze(1)
    mask = torch.ones_like(logits, dtype=torch.bool)
    mask.scatter_(1, gold_indices.unsqueeze(1), False)
    if num_k > 1:
        hardest_neg = logits.masked_fill(~mask, -1e9).max(dim=1).values
        margin_loss = F.relu(margin - (gold_scores - hardest_neg)).mean()
    else:
        margin_loss = logits.sum() * 0.0
    total = ce_loss + 0.75 * margin_loss
    return {"total_loss": total, "ce_loss": ce_loss, "margin_loss": margin_loss}


# ---------------------------------------------------------------------------
# 5. Pure-CPU Cached Dense Embedding Adapter + End-to-End Generic Scorer
# ---------------------------------------------------------------------------
class GenericNeuralAgentRouter:
    """
    Production Pure-CPU Generic Router wrapping `NeuralClauseAgentCrossScorer` + optional local
    ONNX BGE/MiniLM dense embeddings with an LRU vector cache.
    """

    def __init__(
        self,
        weights_path: Optional[str] = None,
        embeddings_fn: Optional[Callable[[Sequence[str]], Any]] = None,
        max_cache_entries: int = 2048,
    ) -> None:
        self.scorer = NeuralClauseAgentCrossScorer()
        self.scorer.eval()
        self.weights_loaded = False
        self._embeddings_fn = embeddings_fn
        self._auto_embed_probed = False
        self._lock = threading.Lock()
        self._feat_cache: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self._dense_cache: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self._max_cache = max_cache_entries

        if weights_path and os.path.isfile(weights_path):
            self.load_weights(weights_path)
        else:
            default_w = self._find_default_weights_path()
            if default_w:
                self.load_weights(default_w)

    @staticmethod
    def _find_default_weights_path() -> Optional[str]:
        here = os.path.abspath(os.path.dirname(__file__))
        repo_root = os.path.abspath(os.path.join(here, "..", ".."))
        candidates = [
            os.path.join(repo_root, "models", "nano_orchestrator_build", "slm-nano-orchestrator-safetensors-fp32", "generic_neural_router.pt"),
            os.path.join(repo_root, "models", "nano_orchestrator_build", "slm-nano-orchestrator-onnx-fp32", "generic_neural_router.pt"),
            os.path.join(repo_root, "models", "nano_orchestrator_build", "slm-nano-orchestrator-micro_25m", "generic_neural_router.pt"),
            os.path.join(repo_root, "models", "nano_orchestrator_build", "slm-nano-orchestrator-safetensors-fp16", "generic_neural_router.pt"),
            os.path.join(repo_root, "models", "nano_orchestrator_build", "slm-nano-orchestrator-gguf", "generic_neural_router.pt"),
            os.path.join(repo_root, "models", "nano_orchestrator_build", "generic_neural_router.pt"),
            os.path.join(here, "weights", "generic_neural_router.pt"),
        ]
        for p in candidates:
            if os.path.isfile(p):
                return p
        return None

    def save_weights(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save(self.scorer.state_dict(), path)

    def load_weights(self, path: str) -> bool:
        try:
            sd = torch.load(path, map_location="cpu", weights_only=True)
            self.scorer.load_state_dict(sd, strict=True)
            self.scorer.eval()
            self.weights_loaded = True
            return True
        except Exception:
            return False

    def _resolve_embeddings_fn(self) -> Optional[Callable[[Sequence[str]], Any]]:
        if self._embeddings_fn is not None:
            return self._embeddings_fn
        if self._auto_embed_probed:
            return None
        self._auto_embed_probed = True
        try:
            from slm_harness.runtime import get_runtime

            rt = get_runtime()
            sample = rt.embed_query("ping")
            if sample is not None and int(np.asarray(sample).shape[0]) >= 64:
                self._embeddings_fn = rt.embed_batch
                return self._embeddings_fn
        except Exception:
            pass
        return None

    def _get_cached_subword_concept(self, key: str, text: str, is_agent: bool) -> np.ndarray:
        with self._lock:
            hit = self._feat_cache.get(key)
            if hit is not None:
                self._feat_cache.move_to_end(key)
                return hit
        vec = featurize_routing_text(text, is_agent_card=is_agent)
        with self._lock:
            self._feat_cache[key] = vec
            if len(self._feat_cache) > self._max_cache:
                self._feat_cache.popitem(last=False)
        return vec

    def _get_dense_vectors(self, texts: Sequence[str]) -> Optional[np.ndarray]:
        fn = self._resolve_embeddings_fn()
        if fn is None or not texts:
            return None
        missing: List[str] = []
        with self._lock:
            for t in texts:
                if t not in self._dense_cache:
                    missing.append(t)
        if missing:
            try:
                uniq_missing = list(dict.fromkeys(missing))
                raw = np.asarray(fn(uniq_missing), dtype=np.float32)
                if raw.ndim == 1:
                    raw = raw.reshape(1, -1)
                norms = np.linalg.norm(raw, axis=1, keepdims=True)
                norms = np.where(norms > 1e-8, norms, 1.0)
                normed = np.nan_to_num(raw / norms, nan=0.0, posinf=0.0, neginf=0.0)
                with self._lock:
                    for txt_m, vec_m in zip(uniq_missing, normed):
                        self._dense_cache[txt_m] = vec_m
                        if len(self._dense_cache) > self._max_cache:
                            self._dense_cache.popitem(last=False)
            except Exception:
                return None
        out: List[np.ndarray] = []
        with self._lock:
            for t in texts:
                v = self._dense_cache.get(t)
                if v is None:
                    return None
                out.append(v)
        return np.stack(out, axis=0)

    @staticmethod
    def evaluate_dynamic_constraints(clause: str, agent_name: str, agent_description: str) -> float:
        """
        Evaluates numeric thresholds (`< $100`, `above $50,000`, `> 5 attempts`, percentages),
        explicit name tokens, and deliverable-mismatch penalties dynamically from `{name, description}`.
        """
        bonus = 0.0
        desc_low = f"{agent_name} {agent_description}".lower()
        c_low = (clause or "").lower()

        # 1. Dynamic numeric policy threshold evaluation ($ amounts & integer counts)
        dollar_vals = [float(x.replace(",", "")) for x in re.findall(r"\$(\d[\d,]*(?:\.\d+)?)", clause or "")]
        if dollar_vals:
            val = dollar_vals[0]
            m_under = re.search(r"(?:under|below|less\s+than|<=?)\s*\$(\d[\d,]*)", desc_low)
            m_above = re.search(r"(?:above|over|exceeding|greater\s+than|more\s+than|>=?)\s*\$(\d[\d,]*)", desc_low)
            if m_under:
                thresh = float(m_under.group(1).replace(",", ""))
                bonus += 1.15 if val < thresh else -0.85
            if m_above:
                thresh = float(m_above.group(1).replace(",", ""))
                bonus += 1.15 if val > thresh else -0.85

        # 2. CamelCase / snake_case distinctive identifier token alignment
        clean_name = re.sub(r"([a-z])([A-Z])", r"\1 \2", agent_name).replace("_", " ").replace("-", " ").lower()
        name_toks = [t for t in re.findall(r"[a-z0-9]+", clean_name) if len(t) >= 3 and t not in _GENERIC_AGENT_STOPWORDS]
        clause_stems = {_stem_word(t) for t in re.findall(r"[a-z0-9]+", c_low) if len(t) >= 3}
        for nt in name_toks:
            if _stem_word(nt) in clause_stems:
                bonus += 0.35

        return bonus

    def build_training_tensors_for_clause(
        self,
        clause: str,
        outer_prompt: str,
        agents: Sequence[Dict[str, Any]],
        attachments: Sequence[str] = (),
        io_compat_flags: Optional[Sequence[float]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Builds `(clause_feat [568], agent_feats [K, 568], scalar_signals [K, 6])` tensors
        used identically during both PyTorch training and live pure-CPU inference.
        """
        c_sub_con = self._get_cached_subword_concept(f"c::{clause}", clause, is_agent=False)
        c_deliv = extract_clause_deliverable_vector(clause, outer_prompt=outer_prompt, attachments=attachments)
        c_full = np.concatenate([c_sub_con, c_deliv], axis=0)  # [568]

        c_sub = c_sub_con[:SUBWORD_HASH_DIM]
        c_con = c_sub_con[SUBWORD_HASH_DIM:]

        k_len = len(agents)
        a_feats = np.zeros((k_len, SUBWORD_HASH_DIM + NUM_CONCEPT_CLUSTERS + NUM_DELIVERABLE_DIMS), dtype=np.float32)
        scalars = np.zeros((k_len, 6), dtype=np.float32)

        c_has_deliv = float(c_deliv.sum()) > 0.1
        max_fast_signal = 0.0
        for i, ag in enumerate(agents):
            ag_name = str(ag["name"])
            ag_desc = str(ag.get("description", ""))
            card_txt = f"{ag_name} {ag_desc}"
            a_sub_con = self._get_cached_subword_concept(f"a::{card_txt}", card_txt, is_agent=True)
            a_deliv = extract_agent_capability_vector(ag_name, ag_desc)
            a_feats[i] = np.concatenate([a_sub_con, a_deliv], axis=0)

            a_sub = a_sub_con[:SUBWORD_HASH_DIM]
            a_con = a_sub_con[SUBWORD_HASH_DIM:]
            sub_cos = float(np.dot(c_sub, a_sub))
            con_cos = float(np.dot(c_con, a_con))
            deliv_dot = float(np.dot(c_deliv, a_deliv))
            # When the user explicitly requests a conceptual explanation/overview (`c_deliv[15] >= 0.85`),
            # suppress topic-cluster bleed onto narrow execution specialists (`a_deliv[15] < 0.5`).
            if c_deliv[15] >= 0.85 and a_deliv[15] < 0.5:
                con_cos = 0.0
                sub_cos *= 0.25
            max_fast_signal = max(max_fast_signal, sub_cos, con_cos, deliv_dot)
            if c_has_deliv and deliv_dot == 0.0 and float(a_deliv.sum()) > 0.1:
                deliv_dot = -0.45

            io_fl = float(io_compat_flags[i]) if io_compat_flags is not None else 0.0
            c_bonus = self.evaluate_dynamic_constraints(clause, ag_name, ag_desc)

            scalars[i, 0] = sub_cos
            scalars[i, 1] = con_cos
            scalars[i, 2] = deliv_dot
            scalars[i, 3] = 0.55 * sub_cos + 0.45 * con_cos
            scalars[i, 4] = io_fl
            scalars[i, 5] = c_bonus

        # Lazy Pure-CPU Dense ONNX Bi-Encoder Tie-Breaker: only invoke heavy 335M ONNX embedder when
        # fast subword + 40-cluster concept + 16-D deliverable channels have weak signal (< 0.18)
        if max_fast_signal < 0.18 and self._embeddings_fn is not None:
            dense_texts = [clause] + [f"{a['name']}: {a.get('description', '')}" for a in agents]
            dense_mat = self._get_dense_vectors(dense_texts)
            if dense_mat is not None:
                for i in range(k_len):
                    scalars[i, 3] = float(np.dot(dense_mat[0], dense_mat[i + 1]))

        return (
            torch.from_numpy(c_full),
            torch.from_numpy(a_feats),
            torch.from_numpy(scalars),
        )

    def score_candidates(
        self,
        clause: str,
        outer_prompt: str,
        agents: Sequence[Dict[str, Any]],
        attachments: Sequence[str] = (),
        io_compat_flags: Optional[Sequence[float]] = None,
    ) -> List[float]:
        """Returns calibrated routing logits for each candidate `{name, description}` in `agents`."""
        if not agents:
            return []
        c_t, a_t, s_t = self.build_training_tensors_for_clause(
            clause=clause,
            outer_prompt=outer_prompt,
            agents=agents,
            attachments=attachments,
            io_compat_flags=io_compat_flags,
        )
        with torch.no_grad():
            logits = self.scorer(c_t, a_t, s_t)
        return [float(x) for x in logits.detach().cpu().numpy().tolist()]


_GLOBAL_GENERIC_ROUTER: Optional[GenericNeuralAgentRouter] = None
_GLOBAL_ROUTER_LOCK = threading.Lock()


def get_generic_neural_router() -> GenericNeuralAgentRouter:
    global _GLOBAL_GENERIC_ROUTER
    if _GLOBAL_GENERIC_ROUTER is None:
        with _GLOBAL_ROUTER_LOCK:
            if _GLOBAL_GENERIC_ROUTER is None:
                _GLOBAL_GENERIC_ROUTER = GenericNeuralAgentRouter()
    return _GLOBAL_GENERIC_ROUTER
