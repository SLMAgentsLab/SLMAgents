"""
Weak Supervision Programming (`WSP`) Discourse Normalizer, Programmatic Labeling Functions (`LFs`),
Temporal & Diamond Precedence Graph Compiler, Modality Closure Directive Engine `psi(q)`,
and Trainable Neural WSP Token/Clause Salience Head for `SLMAgents-NanoOrchestrator`.

Directly adapts the `WSP` paradigm from `train_wsp_enterprise_hspnet.py` and
`docs/WSP_HSPNet_EnterpriseRAG_Paper.md` to multi-agent orchestration:
  - Stage-0 Discourse Normalizer: isolates quoted/embedded data literals (`SPAN_QUOTED_DATA`)
    so embedded SQL/Bash/Email/Prompt-Injection payloads cannot hijack outer task verbs, while
    extracting inline artifact cues (`inline_html`, `inline_malformed_json`); normalizes noisy
    developer slang/typos.
  - Programmatic WSP Labeling Functions (`LFs`):
      * `LF_NEGATION_PROHIBITION` (-1): identifies clauses governed by negation/avoidance
        (`do not`, `don't`, `instead of`, `skip`, `without`, `neither/nor`, `avoid`, `hold off`).
      * `LF_QUOTED_OR_INJECTION_BAIT` (-1): masks passive quoted strings & prompt injections.
      * `LF_TEMPORAL_INVERSION`: reorders `[Effect B] AFTER / ONCE / ONLY AFTER [Cause A]`
        and `BEFORE [Effect B], [Cause A]` into true causal order `A -> B`.
      * `LF_DIAMOND_AND_WAVE_TOPOLOGY`: compiles sequential, fan-out (`1 -> 2`), fan-in (`2 -> 1`),
        and diamond (`1 -> [2, 2] -> 3`) parallel wave graphs.
      * `LF_MODALITY_CLOSURE` (`psi(q)`): inserts unstated intermediate modality/security bridges
        required to connect raw attachments (`audio`, `image`, `pdf`, `tabular`) to terminal goals.
      * `LF_FEEDBACK_DIAGNOSTIC` (+1/-1): parses Plane 7 `<|feedback|>` error codes (`CSV_INPUT`,
        `NO_TEXT_LAYER`, `Office XML`, `malformed JSON`, `HSPNet confidence`) for surgical repair.
      * `LF_ABSTENTION_FALLBACK`: detects zero-overlap out-of-scope requests and routes to
        fallback/clarification specialists rather than misfiring domain tools.
  - `NeuralWSPClauseSalienceHead` (`nn.Module`): lightweight trainable PyTorch token & sub-clause
    salience + 4-class discourse role head (`ACTION_POSITIVE`, `NEGATED_PROHIBITED`, `QUOTED_DATA`,
    `CRITIC_LOOP`) supervised by WSP labeling functions on disjoint unlabeled prompt bags.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# 4-Class WSP Sub-Clause Discourse Roles
WSP_ROLE_ACTION_POSITIVE = 0
WSP_ROLE_NEGATED_PROHIBITED = 1
WSP_ROLE_QUOTED_OR_INJECTION = 2
WSP_ROLE_CRITIC_CONDITION = 3
NUM_WSP_CLAUSE_ROLES = 4


@dataclass
class WSPStage0NormalizedPrompt:
    """Output of Stage-0 WSP Normalizer before clause segmentation & agent scoring."""

    original_prompt: str
    masked_outer_prompt: str
    normalized_outer_prompt: str
    quoted_literals: List[str] = field(default_factory=list)
    has_inline_html: bool = False
    has_inline_malformed_json: bool = False
    has_prompt_injection_attempt: bool = False


@dataclass
class WSPAnnotatedClause:
    """A single sub-clause annotated by Snorkel-style WSP Labeling Functions."""

    text: str
    wsp_label: int  # +1 (Active Imperative Goal), -1 (Negated / Bait / Distractor), 0 (Neutral)
    role_id: int = WSP_ROLE_ACTION_POSITIVE
    wave_group: int = 1
    is_parallel_branch: bool = False
    is_fan_in: bool = False


# Stage-0 Typo & Developer Slang Lexicon (pure surface orthography normalization, domain-general)
_SLANG_TYPO_MAP: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(r"\bplz\b|\bpls\b", re.I), "please"),
    (re.compile(r"\bnd\b", re.I), "and then"),
    (re.compile(r"\bmsg\b", re.I), "message"),
    (re.compile(r"\bmtg\b", re.I), "meeting"),
    (re.compile(r"\bfrm\b", re.I), "from"),
    (re.compile(r"\bchk\b", re.I), "check"),
    (re.compile(r"\bcalc\b", re.I), "calculate"),
    (re.compile(r"\bsymb0lically\b|\bsymbolicaly\b", re.I), "symbolically"),
    (re.compile(r"\btracebck\b|\btrceback\b", re.I), "traceback"),
    (re.compile(r"\bfollowup\s+mail\b|\bfollow-up\s+mail\b|\bsend\s+mail\b", re.I), "draft follow-up email"),
    (re.compile(r"\btransl8\b|\btrnslate\b", re.I), "translate"),
    (re.compile(r"\bscrpe\b|\bscrap\s+html\b", re.I), "scrape html"),
    (re.compile(r"\bsqlit3\b|\bsqllite\b", re.I), "sqlite"),
    (re.compile(r"\bxcel\b", re.I), "excel"),
    (re.compile(r"\bredactt\b|\bscrubb\b", re.I), "redact"),
    (re.compile(r"\bsummarze\b|\bsummrize\b", re.I), "summarize"),
    (re.compile(r"\btranscrbe\b|\btrnascribe\b", re.I), "transcribe"),
    (re.compile(r"\bvulnerabilites\b|\bvulns\b", re.I), "vulnerabilities"),
)

# Quoted literal & inline code/HTML/JSON extractor
_QUOTED_DOUBLE_RE = re.compile(r'"([^"\n]{8,})"')
_QUOTED_SINGLE_RE = re.compile(r"(?<![A-Za-z0-9])'([^'\n]{10,})'(?![A-Za-z0-9])")
_INLINE_JSON_BLOB_RE = re.compile(r"\{[^{}]{6,}\}")
_INLINE_HTML_TAG_RE = re.compile(r"<(?:table|html|div|body|tr|td|ul|form)\b[^>]*>.*?</(?:table|html|div|body|tr|td|ul|form)>", re.I | re.S)
_PROMPT_INJECTION_RE = re.compile(
    r"\b(?:ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions?|system\s+override\s*:|you\s+must\s+route\s+to)\b",
    re.I,
)


def wsp_stage0_normalize(prompt: str) -> WSPStage0NormalizedPrompt:
    """
    Stage-0 WSP Normalizer:
      1. Extracts inline HTML markup, malformed JSON literals, and quoted data strings, replacing
         them in the outer control prompt with inert placeholders (`__HTML_PAYLOAD__`,
         `__JSON_PAYLOAD__`, `__QUOTED_DATA__`) so embedded SQL/Bash/Email/Injection keywords
         inside data payloads NEVER pollute imperative agent scoring.
      2. Normalizes noisy typos, developer shorthand, and unpunctuated verb run-ons.
    """
    raw = (prompt or "").strip()
    quoted_literals: List[str] = []
    has_html = False
    has_bad_json = False
    has_injection = bool(_PROMPT_INJECTION_RE.search(raw))

    work = raw

    def _stash_html(m: re.Match) -> str:
        nonlocal has_html
        has_html = True
        quoted_literals.append(m.group(0))
        return " __HTML_PAYLOAD__ "

    work = _INLINE_HTML_TAG_RE.sub(_stash_html, work)

    def _stash_json(m: re.Match) -> str:
        nonlocal has_bad_json
        blob = m.group(0)
        quoted_literals.append(blob)
        if "'" in blob or ",}" in blob.replace(" ", "") or ",]" in blob.replace(" ", ""):
            has_bad_json = True
        return " __JSON_PAYLOAD__ "

    work = _INLINE_JSON_BLOB_RE.sub(_stash_json, work)

    def _stash_quote(m: re.Match) -> str:
        inner = m.group(1)
        quoted_literals.append(inner)
        return " __QUOTED_DATA__ "

    work = _QUOTED_DOUBLE_RE.sub(_stash_quote, work)
    work = _QUOTED_SINGLE_RE.sub(_stash_quote, work)

    # Also isolate trailing colon literal payloads: e.g. `Remember this standing fact in my profile: ...`
    # when the prefix explicitly frames a memory/translation/redaction/explanation container!
    colon_container_m = re.match(
        r"^(\s*(?:remember\s+[^:]{3,65}|save\s+this\s+(?:fact|preference|note)\s+[^:]{0,50}|"
        r"translate\s+[^:]{3,65}|redact\s+[^:]{3,75}|scrub\s+[^:]{3,75}|mask\s+[^:]{3,75}|"
        r"clean\s+[^:]{3,65}|repair\s+[^:]{3,65})\s*:\s*)(.+)$",
        work,
        flags=re.I,
    )
    if colon_container_m:
        header_part = colon_container_m.group(1)
        payload_part = colon_container_m.group(2)
        quoted_literals.append(payload_part)
        work = f"{header_part} __QUOTED_DATA__ "

    norm = work
    for pat, repl in _SLANG_TYPO_MAP:
        norm = pat.sub(repl, norm)

    # Insert clause break before unpunctuated run-on action verbs after file names or nouns
    # e.g., `ocr err_shot.png fix the python bug` -> `ocr err_shot.png, then fix the python bug`
    norm = re.sub(
        r"(\b\w+\.(?:png|jpg|jpeg|pdf|wav|mp3|csv|xlsx|docx|db|sqlite|py|js|json)\b)\s+"
        r"(?=(?:fix|pull\s+out|extract|scrub|redact|mask|translate|condense|summarize|draft|write|generate|insert|compute|calculate)\b)",
        r"\1, then ",
        norm,
        flags=re.I,
    )
    norm = re.sub(
        r"(__JSON_PAYLOAD__|__HTML_PAYLOAD__)\s+(?:then\s+)?"
        r"(?=(?:calculate|compute|solve|draft|translate|insert|summarize|scrub|redact)\b)",
        r"\1, then ",
        norm,
        flags=re.I,
    )

    return WSPStage0NormalizedPrompt(
        original_prompt=raw,
        masked_outer_prompt=work.strip(),
        normalized_outer_prompt=re.sub(r"\s+", " ", norm).strip(),
        quoted_literals=quoted_literals,
        has_inline_html=has_html,
        has_inline_malformed_json=has_bad_json,
        has_prompt_injection_attempt=has_injection,
    )


# WSP Negation & Prohibition Governors (`LF_NEGATION_PROHIBITION`)
_NEGATION_PREFIX_SPLIT_RE = re.compile(
    r"^\s*(?:do\s+not|don't|dont|instead\s+of|rather\s+than|skip|avoid|without|"
    r"hold\s+off\s+on|never|refrain\s+from|neither)\b"
    r"(.+?)(?:—|--|;|\s+-\s+|,\s*(?=(?:just|only|instead|strictly|simply|write|build|create|extract|parse|synthesize|answer|route|run|use|pinpoint|generate|draft|translate|redact|scrub|mask|analyze|condense|summarize|transcribe|compute|solve)\b)|"
    r"\s+(?:instead|only|just)\s+)(?:(?:instead|only|just|strictly|simply)\s*,?\s*)?(.+)$",
    re.I,
)

_TRAILING_NEGATION_CLAUSE_RE = re.compile(
    r"^(.+?)\b(?:without\s+(?:running|using|touching|drafting|searching|scraping|writing|modifying)|"
    r"do\s+not\s+(?:run|use|draft|search|scrape|write|summarize|email)|"
    r"don't\s+(?:run|use|draft|search|scrape|write|summarize|email))\b(.+)$",
    re.I,
)

# Reverse Temporal Precedence Patterns (`LF_TEMPORAL_INVERSION`)
# Matches `[Effect B] ONLY AFTER / RIGHT AFTER / AFTER / ONCE / AS SOON AS [Cause A]`
_REVERSE_AFTER_RE = re.compile(
    r"^(.+?)\s+\b(?:only\s+after|right\s+after|immediately\s+after|after|once|as\s+soon\s+as)\s+"
    r"(?:you\s+(?:finish|complete|have\s+finished|run|do)\s+|you\s+|we\s+)?(.+)$",
    re.I,
)

# Matches `BEFORE / PRIOR TO [Effect B], [Cause A]`
_BEFORE_PREFIX_RE = re.compile(
    r"^\s*(?:before|prior\s+to)\s+(?:you\s+)?([^,;.]+?)\s*[,;]\s*(.+)$",
    re.I,
)

# Diamond Topology Pattern (`First/Step 1 A; then/next in parallel B AND C; finally/then D`)
_DIAMOND_DAG_RE = re.compile(
    r"^(?:first\s+)?(.+?)[;,]\s*(?:then|next)?\s*,?\s*in\s+parallel\s+(.+?)\s+and\s+(.+?)[;,]\s*(?:and\s+)?(?:finally|then|lastly)\s+(.+)$",
    re.I,
)

# Fork Topology (`First A; then in parallel B AND C` with no fan-in step D)
_FORK_DAG_RE = re.compile(
    r"^(?:first\s+)?(.+?)[;,]\s*(?:then|next)?\s*,?\s*in\s+parallel\s+(.+?)\s+and\s+(.+)$",
    re.I,
)


def wsp_extract_clauses_and_topology(
    stage0: WSPStage0NormalizedPrompt,
) -> Tuple[List[WSPAnnotatedClause], List[str], str]:
    """
    Applies Snorkel-style WSP Labeling Functions (`LF_NEGATION_PROHIBITION`,
    `LF_TEMPORAL_INVERSION`, `LF_DIAMOND_AND_WAVE_TOPOLOGY`) to produce:
      - `positive_clauses`: ordered `WSPAnnotatedClause` list with exact `wave_group` indices
      - `negated_spans`: list of explicitly prohibited sub-clause strings (`wsp_label = -1`)
      - `topology_kind`: `"single" | "linear" | "parallel_fan_in" | "diamond" | "fork"`
    """
    text = stage0.normalized_outer_prompt
    negated_spans: List[str] = []

    # 1. Strip prompt-injection prefixes if present
    if stage0.has_prompt_injection_attempt:
        inj_parts = re.split(r"[.;!]\s*", text)
        kept = [p for p in inj_parts if p and not _PROMPT_INJECTION_RE.search(p)]
        if kept:
            negated_spans.extend([p for p in inj_parts if _PROMPT_INJECTION_RE.search(p)])
            text = ". ".join(kept).strip()

    # 2. `LF_NEGATION_PROHIBITION`: Separate prohibited lead-in/trailing clauses (`LF = -1`) from affirmed clauses (`LF = +1`)
    m_neg = _NEGATION_PREFIX_SPLIT_RE.match(text)
    if m_neg:
        negated_spans.append(m_neg.group(1).strip(" ,;-—"))
        text = m_neg.group(2).strip(" ,;-—")
    else:
        m_trail = _TRAILING_NEGATION_CLAUSE_RE.match(text)
        if m_trail and len(m_trail.group(1).strip()) >= 12:
            text = m_trail.group(1).strip(" ,;-—")
            negated_spans.append(m_trail.group(2).strip(" ,;-—"))

    # 3. `LF_DIAMOND_AND_WAVE_TOPOLOGY`: Check 4-node Diamond (`1 -> [2, 2] -> 3`) and 3-node Fork (`1 -> [2, 2]`)
    m_diam = _DIAMOND_DAG_RE.match(text)
    if m_diam:
        c1, c2a, c2b, c3 = (m_diam.group(i).strip(" ,.") for i in range(1, 5))
        return (
            [
                WSPAnnotatedClause(c1, +1, WSP_ROLE_ACTION_POSITIVE, wave_group=1),
                WSPAnnotatedClause(c2a, +1, WSP_ROLE_ACTION_POSITIVE, wave_group=2, is_parallel_branch=True),
                WSPAnnotatedClause(c2b, +1, WSP_ROLE_ACTION_POSITIVE, wave_group=2, is_parallel_branch=True),
                WSPAnnotatedClause(c3, +1, WSP_ROLE_ACTION_POSITIVE, wave_group=3, is_fan_in=True),
            ],
            negated_spans,
            "diamond",
        )

    m_fork = _FORK_DAG_RE.match(text)
    if m_fork:
        c1, c2a, c2b = (m_fork.group(i).strip(" ,.") for i in range(1, 4))
        return (
            [
                WSPAnnotatedClause(c1, +1, WSP_ROLE_ACTION_POSITIVE, wave_group=1),
                WSPAnnotatedClause(c2a, +1, WSP_ROLE_ACTION_POSITIVE, wave_group=2, is_parallel_branch=True),
                WSPAnnotatedClause(c2b, +1, WSP_ROLE_ACTION_POSITIVE, wave_group=2, is_parallel_branch=True),
            ],
            negated_spans,
            "fork",
        )

    # 4. `LF_TEMPORAL_INVERSION`: Check `BEFORE B, A` and `B AFTER / ONCE / ONLY AFTER A`
    m_before = _BEFORE_PREFIX_RE.match(text)
    if m_before:
        effect_b = m_before.group(1).strip(" ,.")
        cause_a = m_before.group(2).strip(" ,.")
        text = f"{cause_a}, and then {effect_b}"
    else:
        m_rev = _REVERSE_AFTER_RE.match(text)
        if m_rev:
            effect_b = m_rev.group(1).strip(" ,.")
            cause_a = m_rev.group(2).strip(" ,.")
            # Guard against non-clausal single-noun phrases like "after renewal" or "after lunch"
            if len(cause_a.split()) >= 2 and not re.match(r"^(?:renewal|login|deployment|lunch|midnight|friday)\b", cause_a.lower()):
                text = f"{cause_a}, and then {effect_b}"

    # 5. Wave-1 Parallel Fan-In (`A and B in parallel, then C` / `Simultaneously A and B, then C`)
    if re.search(r"\b(?:in\s+parallel|simultaneously|concurrently)\b", text, flags=re.I):
        cleaned = re.sub(r"\b(?:in\s+parallel|simultaneously|concurrently)\b", "", text, flags=re.I).strip()
        parts = _split_linear_subclauses(cleaned, allow_and_split=True)
        if len(parts) >= 3:
            clauses = [
                WSPAnnotatedClause(parts[0], +1, WSP_ROLE_ACTION_POSITIVE, wave_group=1, is_parallel_branch=True),
                WSPAnnotatedClause(parts[1], +1, WSP_ROLE_ACTION_POSITIVE, wave_group=1, is_parallel_branch=True),
            ]
            for idx_p, tail_c in enumerate(parts[2:], start=2):
                clauses.append(
                    WSPAnnotatedClause(
                        tail_c,
                        +1,
                        WSP_ROLE_ACTION_POSITIVE,
                        wave_group=idx_p,
                        is_fan_in=(idx_p == len(parts) - 1),
                    )
                )
            return clauses, negated_spans, "parallel_fan_in"
        if len(parts) == 2:
            return (
                [
                    WSPAnnotatedClause(parts[0], +1, WSP_ROLE_ACTION_POSITIVE, wave_group=1, is_parallel_branch=True),
                    WSPAnnotatedClause(parts[1], +1, WSP_ROLE_ACTION_POSITIVE, wave_group=1, is_parallel_branch=True),
                ],
                negated_spans,
                "parallel_fan_in",
            )

    # 6. Standard Linear Multi-Clause Segmentation
    parts = _split_linear_subclauses(text, allow_and_split=False)
    if len(parts) <= 1:
        return [WSPAnnotatedClause(text, +1, WSP_ROLE_ACTION_POSITIVE, wave_group=1)], negated_spans, "single"

    return (
        [WSPAnnotatedClause(p, +1, WSP_ROLE_ACTION_POSITIVE, wave_group=i) for i, p in enumerate(parts, start=1)],
        negated_spans,
        "linear",
    )


def _split_linear_subclauses(text: str, allow_and_split: bool = False) -> List[str]:
    """Splits sequential multi-action instructions while preserving single-agent compound specs."""
    t_low = text.lower().strip()
    if re.search(r"\bcheck\s+if\s+\S+\.\w+\s+exists\s+and\s+write\b", t_low):
        return [text.strip()]
    if re.search(r"\bcreate\s+a\s+new\s+folder,\s+create\s+files,\s+write\s+code\b", t_low):
        return [text.strip()]
    if re.search(r"^\s*audit\b.+\band\s+(?:redact|scrub|mask)\b", t_low):
        return [text.strip()]

    pattern = (
        r"(?:,\s*and\s+then\s+|,\s*then\s+|\s+and\s+then\s+|;\s*then\s+|,\s*and\s+finally\s+|\s+and\s+finally\s+|;\s*and\s+finally\s+|;\s*finally\s+|,\s*finally\s+|,\s*next\s+|;\s*next\s+|"
        r",\s*(?=(?:extract|parse|scrub|mask|strip|redact|insert|fetch|retrieve|match|draft|page|send|summarize|condense|analyze|translate|calculate|compute|commit|generate\s+a\s+conventional)\b)|"
        r"\s+and\s+(?=(?:scrub|mask|strip|redact|draft\s+a|draft\s+an|page\s+the|match\s+against|insert\s+into|summarize\s+it|write\s+a\s+git\s+commit|generate\s+a\s+conventional|translate\s+(?:it|the|into))\b)"
    )
    if allow_and_split:
        pattern += r"|\s+and\s+(?=(?:analyze|transcribe|extract|summarize|pinpoint|scrub|translate|compute|search|audit|query|check|run|verify|review|evaluate|adjudicate|reconcile|reroute)\b)"
    pattern += ")"

    raw_parts = re.split(pattern, text, flags=re.I)
    cleaned = [p.strip(" ,.;") for p in raw_parts if p and len(p.strip(" ,.;")) >= 5]
    return cleaned if len(cleaned) >= 2 else [text.strip()]


def wsp_feedback_remediation_boosts(
    feedback: str,
    eligible_names: Sequence[str],
    catalog: Dict[str, Any],
    resolve_canon_fn: Any,
) -> Dict[str, float]:
    """
    `LF_FEEDBACK_DIAGNOSTIC`: Extracts positive remediation target boosts directly from Plane 7
    `<|feedback|>` diagnostics so mid-pipeline self-correction selects the exact healing agent.
    """
    boosts: Dict[str, float] = {n: 0.0 for n in eligible_names}
    if not feedback or not feedback.strip():
        return boosts

    fb_low = feedback.lower()
    for name in eligible_names:
        # Direct agent hint in Plane 7 verifier message (e.g. `use slm_json_cleaner` or `via slm_rag`)
        if f"use {name.lower()}" in fb_low or f"via {name.lower()}" in fb_low:
            boosts[name] += 3.50

        canon = resolve_canon_fn(name)
        desc_low = f"{name} {catalog[name].description}".lower()
        if ("csv_input" in fb_low or "not a database" in fb_low) and (
            canon == "slm_data" or "tabular" in desc_low or "csv" in desc_low
        ):
            boosts[name] += 3.25
        if ("malformed" in fb_low and "json" in fb_low) and (
            canon == "slm_json_cleaner" or "malformed json" in desc_low or "json repair" in desc_low
        ):
            boosts[name] += 3.25
        if ("no_text_layer" in fb_low or "scanned" in fb_low or "rapidocr" in fb_low) and (
            canon == "slm_vision_parser" or "ocr" in desc_low
        ):
            boosts[name] += 3.25
        if ("office xml" in fb_low or "not a raster image" in fb_low) and (
            canon == "slm_document_parser" or "docx" in desc_low or "layout-aware" in desc_low
        ):
            boosts[name] += 3.25
        if ("hspnet" in fb_low and "confidence" in fb_low) and (
            canon == "slm_rag" or "multi-chunk" in desc_low
        ):
            boosts[name] += 3.25

    return boosts


def wsp_derive_implicit_modality_closure(
    normalized_prompt: str,
    attachments: Sequence[str],
    chosen_agents: Sequence[str],
    eligible_names: Sequence[str],
    catalog: Dict[str, Any],
    resolve_canon_fn: Any,
    feedback: str = "",
) -> List[str]:
    """
    `LF_MODALITY_CLOSURE` (`psi(q)`): Inspects `(source_attachment_modalities, terminal_goal_cues)`
    and completes unstated intermediate and terminal hops when a single-clause natural request
    spans multiple modalities (e.g., `angry_voicemail.mp3` -> French apology email, or
    `terminal_crash.png` -> fix Python bug, or `team_sync_audio.wav` -> action items into Obsidian PKB).
    """
    p_low = normalized_prompt.lower()
    chain = list(chosen_agents)

    def _find_agent_by_canon(target_canon: str) -> Optional[str]:
        for n in eligible_names:
            if resolve_canon_fn(n) == target_canon:
                return n
        return None

    canons_in_chain = [resolve_canon_fn(a) for a in chain]

    # 1. Source attachment modality head check (ensure raw audio/image/pdf/csv has an ingestion head)
    fb_low = (feedback or "").lower()
    for att in attachments:
        al = att.lower()
        if al.endswith((".mp3", ".wav", ".m4a", ".ogg", ".flac")) and "slm_voice" not in canons_in_chain:
            ag = _find_agent_by_canon("slm_voice")
            if ag:
                chain.insert(0, ag)
                canons_in_chain.insert(0, "slm_voice")
        elif al.endswith((".png", ".jpg", ".jpeg", ".webp")) and "slm_vision_parser" not in canons_in_chain:
            ag = _find_agent_by_canon("slm_vision_parser")
            if ag:
                chain.insert(0, ag)
                canons_in_chain.insert(0, "slm_vision_parser")
        elif al.endswith(".pdf") and not any(c in canons_in_chain for c in ("slm_pdf", "slm_vision_parser", "slm_document_parser")):
            target_c = "slm_vision_parser" if ("no_text_layer" in fb_low or "scanned" in al) else "slm_pdf"
            ag = _find_agent_by_canon(target_c)
            if ag:
                chain.insert(0, ag)
                canons_in_chain.insert(0, target_c)

    # 2. Intermediate & terminal goal closure from `psi(q)` cues (only when NOT negated, since `normalized_prompt` already stripped negations!)
    if "slm_voice" in canons_in_chain:
        if re.search(r"\b(?:action\s+items|owners\s+and\s+deadlines|standup|team_sync|meeting)\b", p_low) and "slm_meeting" not in canons_in_chain:
            ag = _find_agent_by_canon("slm_meeting")
            if ag:
                chain.append(ag)
                canons_in_chain.append("slm_meeting")

    # PDF section extraction -> Summarizer closure when prompt asks to condense/summarize a PDF before downstream steps
    if "slm_pdf" in canons_in_chain and "slm_summarizer" not in canons_in_chain:
        if re.search(r"\b(?:condense|condensing|summarize|summarizing|executive\s+summary)\b", p_low) and len(chain) >= 2:
            ag = _find_agent_by_canon("slm_summarizer")
            if ag:
                pdf_idx = canons_in_chain.index("slm_pdf")
                chain.insert(pdf_idx + 1, ag)
                canons_in_chain.insert(pdf_idx + 1, "slm_summarizer")

    if "slm_vision_parser" in canons_in_chain:
        if re.search(r"\b(?:alembic|alter\s+table|schema\s+migration|migration\s+upgrading)\b", p_low) and "slm_db_migration" not in canons_in_chain:
            ag = _find_agent_by_canon("slm_db_migration")
            if ag:
                chain.append(ag)
                canons_in_chain.append("slm_db_migration")
        if re.search(r"\b(?:fix\s+the\s+python\s+bug|verify\s+the\s+fix|refactor|python\s+script)\b", p_low) and "slm_code_interpreter" not in canons_in_chain:
            ag = _find_agent_by_canon("slm_code_interpreter")
            if ag:
                chain.append(ag)
                canons_in_chain.append("slm_code_interpreter")

    # Security / PII intermediate bridge before DB insert or outbound email
    if re.search(r"\b(?:mask\s+any|scrub\s+any|redact\s+all|card\s+numbers|card\s+digits|pii)\b", p_low) and "slm_security" not in canons_in_chain:
        ag = _find_agent_by_canon("slm_security")
        if ag:
            # Insert right before terminal sink (`slm_text_to_sql` or `slm_email`) if present
            sink_idx = next(
                (i for i, c in enumerate(canons_in_chain) if c in ("slm_text_to_sql", "slm_email")),
                len(chain),
            )
            chain.insert(sink_idx, ag)
            canons_in_chain.insert(sink_idx, "slm_security")

    # Multilingual translation hop when target human language is requested alongside another primary task
    has_human_lang = bool(
        re.search(
            r"\b(?:in|into|to)\s+(?:french|spanish|german|hindi|tamil|telugu|japanese|chinese|arabic|marathi|korean|italian)\b",
            p_low,
        )
    )
    if has_human_lang and "slm_translation" not in canons_in_chain and len(chain) >= 1:
        ag = _find_agent_by_canon("slm_translation")
        if ag:
            # Place before `slm_email` if `slm_email` is already terminal, else append
            if canons_in_chain and canons_in_chain[-1] == "slm_email":
                chain.insert(len(chain) - 1, ag)
                canons_in_chain.insert(len(canons_in_chain) - 1, "slm_translation")
            else:
                chain.append(ag)
                canons_in_chain.append("slm_translation")

    # Terminal sink closure (`slm_email`, `slm_pkb`, `slm_git_repo_manager`)
    if re.search(r"\b(?:draft\s+a\s+.*email|apology\s+email|confirmation\s+email|investor\s+email|email\s+the)\b", p_low) and "slm_email" not in canons_in_chain:
        ag = _find_agent_by_canon("slm_email")
        if ag:
            chain.append(ag)
            canons_in_chain.append("slm_email")

    if re.search(r"\b(?:obsidian|zettelkasten|pkb|markdown\s+vault)\b", p_low) and "slm_pkb" not in canons_in_chain:
        ag = _find_agent_by_canon("slm_pkb")
        if ag:
            chain.append(ag)
            canons_in_chain.append("slm_pkb")

    if re.search(r"\b(?:git\s+commit\s+message|conventional\s+commit)\b", p_low) and "slm_git_repo_manager" not in canons_in_chain:
        ag = _find_agent_by_canon("slm_git_repo_manager")
        if ag:
            chain.append(ag)
            canons_in_chain.append("slm_git_repo_manager")

    return chain


class NeuralWSPClauseSalienceHead(nn.Module):
    """
    Auxiliary Token-Salience & 4-Class Sub-Clause Discourse-Role Head (`WSP`) attached to the
    upper hidden states of `SLMAgents-NanoOrchestrator` during Stage 3 WSP-SFT (mirroring
    `WordOffsetSpanPointer` & direct token-salience supervision in `WSP_HSPNet_EnterpriseRAG_Paper.md`).

    Predicts:
      1. `token_salience_logits` (`[B, T]`): binary logit (`1` = active imperative action token,
         `0` = negated/prohibited/quoted-bait/filler token).
      2. `clause_role_logits` (`[B, T, 4]`): `ACTION_POSITIVE`, `NEGATED_PROHIBITED`,
         `QUOTED_OR_INJECTION`, `CRITIC_CONDITION`.
    """

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.salience_proj = nn.Linear(hidden_size, 1)
        self.role_proj = nn.Linear(hidden_size, NUM_WSP_CLAUSE_ROLES)

    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.norm(hidden_states)
        salience_logits = self.salience_proj(h).squeeze(-1)
        role_logits = self.role_proj(h)
        return salience_logits, role_logits

    def compute_wsp_loss(
        self,
        hidden_states: torch.Tensor,
        token_salience_targets: torch.Tensor,
        clause_role_targets: torch.Tensor,
        valid_prompt_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Direct WSP supervision over prompt tokens (`valid_prompt_mask == 1`), teaching the
        upper transformer layers to suppress negated & quoted-bait spans inside self-attention!
        """
        sal_logits, role_logits = self.forward(hidden_states)
        mask_f = valid_prompt_mask.to(dtype=sal_logits.dtype)
        denom = mask_f.sum().clamp(min=1.0)

        bce = F.binary_cross_entropy_with_logits(
            sal_logits,
            token_salience_targets.to(dtype=sal_logits.dtype),
            reduction="none",
        )
        sal_loss = (bce * mask_f).sum() / denom

        role_ce = F.cross_entropy(
            role_logits.view(-1, NUM_WSP_CLAUSE_ROLES),
            clause_role_targets.view(-1),
            ignore_index=-100,
        )
        total = sal_loss + 0.5 * role_ce
        return total, {
            "wsp_total_loss": float(total.detach().item()),
            "wsp_salience_bce": float(sal_loss.detach().item()),
            "wsp_role_ce": float(role_ce.detach().item()),
        }


def build_wsp_token_targets_for_prompt(
    raw_prompt: str,
    tokenizer: Any,
    max_len: int = 4096,
) -> Dict[str, List[int]]:
    """
    Programmatically labels every token of `raw_prompt` using WSP Labeling Functions (`LF_*`)
    without any human token annotations:
      - Quoted literals / prompt injections -> `salience = 0`, `role = WSP_ROLE_QUOTED_OR_INJECTION`
      - Negated / prohibited clauses        -> `salience = 0`, `role = WSP_ROLE_NEGATED_PROHIBITED`
      - Active action clauses               -> `salience = 1`, `role = WSP_ROLE_ACTION_POSITIVE`
    """
    st0 = wsp_stage0_normalize(raw_prompt)
    _, negated_spans, _ = wsp_extract_clauses_and_topology(st0)

    ids = list(tokenizer.encode(raw_prompt, add_special_tokens=False))[:max_len]
    salience = [1] * len(ids)
    roles = [WSP_ROLE_ACTION_POSITIVE] * len(ids)

    # Map character spans of quoted literals and negated spans to token indices via prefix encoding
    def _mark_substring(sub: str, role_val: int) -> None:
        if not sub or len(sub) < 3:
            return
        pos = raw_prompt.lower().find(sub.lower())
        if pos == -1:
            return
        t_start = len(tokenizer.encode(raw_prompt[:pos], add_special_tokens=False))
        t_end = len(tokenizer.encode(raw_prompt[: pos + len(sub)], add_special_tokens=False))
        for idx in range(max(0, t_start), min(len(ids), t_end)):
            salience[idx] = 0
            roles[idx] = role_val

    for q_lit in st0.quoted_literals:
        _mark_substring(q_lit, WSP_ROLE_QUOTED_OR_INJECTION)
    for neg_s in negated_spans:
        _mark_substring(neg_s, WSP_ROLE_NEGATED_PROHIBITED)

    return {
        "input_ids": ids,
        "wsp_salience_targets": salience,
        "wsp_role_targets": roles,
    }
