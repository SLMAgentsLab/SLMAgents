"""
Pure-CPU `NanoOrchestratorEngine` (`WSP` Weak Supervision Programming & Salience Edition):
  - Stage-0 WSP Normalizer (`wsp_stage0_normalize`): isolates quoted/embedded data literals &
    prompt-injection attempts, extracts inline HTML/JSON cues, and normalizes developer slang/typos.
  - Programmatic WSP Labeling Functions (`wsp_extract_clauses_and_topology`):
      * `LF_NEGATION_PROHIBITION`: suppresses explicitly prohibited tools/clauses (`Do NOT / Instead of / Skip`)
      * `LF_TEMPORAL_INVERSION`: reorders `[Effect B] AFTER / ONCE [Cause A]` & `BEFORE B, A` -> `A -> B`
      * `LF_DIAMOND_AND_WAVE_TOPOLOGY`: compiles single, linear, parallel fan-in (`[1,1]->2`),
        fork (`1->[2,2]`), and diamond (`1->[2,2]->3`) multi-agent wave graphs
      * `LF_MODALITY_CLOSURE` (`psi(q)`): closes unstated multi-hop modality & PII bridges
      * `LF_FEEDBACK_DIAGNOSTIC`: parses Plane 7 `<|feedback|>` error codes for mid-pipeline suffix surgery
      * `LF_ABSTENTION_FALLBACK`: routes out-of-scope prompts to fallback/clarification specialists
  - Controllable `low` / `medium` / `high` / `auto` reasoning effort + Two-Tier Self-Correction Loops.
"""

from __future__ import annotations

import concurrent.futures
import math
import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from .contracts import (
    REASONING_EFFORT_LEVELS,
    AgentContract,
    ExpectedInput,
    ExpectedOutput,
    LoopSpec,
    OrchestratorPlan,
    PlanStep,
    are_io_types_compatible,
    compute_execution_waves,
    normalize_agent_catalog,
    resolve_canonical_agent_name,
    suggest_bridge_agent,
    verify_orchestrator_plan,
    verify_step_actual_output,
)
from .dataset_builder import _build_3_tier_thinking_traces
from .generic_neural_router import (
    GenericNeuralAgentRouter,
    extract_agent_capability_vector,
    extract_clause_deliverable_vector,
)
from .nano_architecture import (
    format_orchestrator_prompt,
    parse_orchestrator_generation,
)
from .wsp_orchestrator import (
    WSPStage0NormalizedPrompt,
    wsp_derive_implicit_modality_closure,
    wsp_extract_clauses_and_topology,
    wsp_feedback_remediation_boosts,
    wsp_stage0_normalize,
)


_STOPWORDS: Set[str] = {
    "a", "an", "the", "and", "or", "to", "for", "of", "in", "on", "with", "from", "by",
    "into", "is", "are", "be", "this", "that", "these", "those", "it", "its", "as", "at",
    "my", "our", "your", "can", "you", "please", "me", "all", "any", "if", "then", "after",
}

_SOURCE_CODE_FILE_RE = re.compile(
    r"\b[A-Za-z0-9_./\-]+\.(?:py|js|ts|tsx|jsx|rs|go|java|cpp|c|h|rb|php|sh|html|css)\b",
    re.IGNORECASE,
)

_CODEBASE_SEARCH_RE = re.compile(
    r"\b(?:search\s+(?:the\s+)?codebase|find\s+where\s+we\s+implement|where\s+is\s+\S+\s+imported|"
    r"locate\s+the\s+exact\s+file|codebase\s+check\b.*\bsearch|grep\s+the\s+repo|find\s+in\s+codebase)\b",
    re.IGNORECASE,
)

_CONCEPT_EXPLAIN_RE = re.compile(
    r"^(?:explain\b|what\s+(?:is|are)\s+the\s+(?:core\s+)?(?:conceptual\s+)?(?:differences?|trade-offs?)\b|"
    r"what\s+is\s+[a-z0-9_\-]+\??$|how\s+does\s+.+\s+differ\s+conceptually\b|"
    r"write\s+an?\s+(?:[a-z\-]+\s+){0,3}(?:document|article|overview|guide|essay)\s+explaining\b|"
    r"hello\s+there\b|hi\b|hey\b|how\s+are\s+you\b)",
    re.IGNORECASE,
)

_CRITIC_LOOP_SPLIT_RE = re.compile(
    r"\s+and\s+iteratively\s+(?=(?:audit|verify|check|clean|repair)\b)",
    re.IGNORECASE,
)

_CRITIC_LOOP_CUE_RE = re.compile(
    r"\b(?:iteratively\s+(?:audit|verify|check|clean|repair)|until\s+(?:clean|safe|valid|zero\s+vulnerabilities|no\s+pii))\b",
    re.IGNORECASE,
)

_HUMAN_LANG_RE = re.compile(
    r"\b(?:hindi|tamil|telugu|spanish|french|german|japanese|chinese|arabic|marathi|korean|italian|portuguese|russian)\b",
    re.IGNORECASE,
)

_PROG_TARGET_RE = re.compile(
    r"\b(?:into|to)\s+(?:idiomatic\s+|modern\s+|clean\s+|verified\s+|safe\s+|a\s+safe\s+)?"
    r"(?:rust|typescript|python|javascript|golang|go|java|c\+\+|alembic|sqlite|sql|linux\s+bash|bash|posix|terminal)\b",
    re.IGNORECASE,
)


def _tokenize_words(text: str) -> List[str]:
    raw = re.findall(r"[a-z0-9]+", (text or "").lower())
    stems: List[str] = []
    for w in raw:
        if w in _STOPWORDS or len(w) <= 1 or w.startswith("__"):
            continue
        stems.append(w)
        if len(w) > 5 and w.endswith("ing"):
            stems.append(w[:-3])
        elif len(w) > 4 and w.endswith("ed"):
            stems.append(w[:-2])
        elif len(w) > 4 and w.endswith("es"):
            stems.append(w[:-2])
        elif len(w) > 4 and w.endswith("s"):
            stems.append(w[:-1])
    return stems


def _infer_attachment_type(filename: str, feedback: str = "") -> str:
    fn = filename.lower().strip()
    fb_low = (feedback or "").lower()
    if fn.endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif")):
        return "image_file"
    if fn.endswith(".pdf"):
        if "no_text_layer" in fb_low or "scanned" in fn or "scanned" in fb_low:
            return "scanned_pdf_file"
        return "pdf_file"
    if fn.endswith((".wav", ".mp3", ".m4a", ".ogg", ".flac")):
        return "audio_file"
    if fn.endswith((".csv", ".tsv", ".xlsx", ".xls", ".parquet")):
        return "tabular_file"
    if fn.endswith((".db", ".sqlite", ".sqlite3")):
        if "csv_input" in fb_low or "not a database" in fb_low:
            return "tabular_file"
        return "sql_request"
    if fn.endswith(".sql"):
        return "ddl_diff_request"
    if fn.endswith((".docx", ".pptx", ".dcm", ".xml")):
        return "office_or_doc_file"
    if fn.endswith(".json"):
        return "json_object"
    if fn.endswith((".html", ".htm")):
        return "html_or_url"
    return "raw_text"


@dataclass
class StepExecutionRecord:
    step_id: str
    order: int
    agent: str
    output: Any
    verified: bool
    inner_attempts: int = 1
    critic_rounds: int = 0
    error: str = ""


@dataclass
class OrchestratorExecutionResult:
    plan: OrchestratorPlan
    records: List[StepExecutionRecord] = field(default_factory=list)
    outer_replans_used: int = 0
    taboo_history: List[str] = field(default_factory=list)
    final_output: Any = ""
    succeeded: bool = True


def _ensure_writable_hf_cache() -> None:
    """Redirects HF_HOME / TRANSFORMERS_CACHE to a writable local cache if set to an unmounted external drive."""
    for env_key in ("HF_HOME", "TRANSFORMERS_CACHE"):
        cur = os.environ.get(env_key, "")
        if cur:
            try:
                os.makedirs(cur, exist_ok=True)
                probe = os.path.join(cur, ".slm_write_probe")
                with open(probe, "w", encoding="utf-8") as f:
                    f.write("1")
                os.remove(probe)
                continue
            except Exception:
                pass
        fallback_dir = os.path.join(os.path.expanduser("~"), ".cache", "slmagents_hf")
        try:
            os.makedirs(fallback_dir, exist_ok=True)
        except Exception:
            fallback_dir = "/tmp/slmagents_hf_cache"
            os.makedirs(fallback_dir, exist_ok=True)
        os.environ["HF_HOME"] = fallback_dir
        os.environ["TRANSFORMERS_CACHE"] = fallback_dir
        break


class NanoOrchestratorEngine:
    """
    Production Pure-CPU `WSP` Engine for `SLMAgents-NanoOrchestrator` (`248M`).
    """

    def __init__(
        self,
        checkpoint_dir: Optional[str] = None,
        auto_escalation_margin: float = 0.16,
        embeddings_fn: Optional[Callable[[Sequence[str]], Any]] = None,
        use_autoregressive_decoder: bool = False,
        eager_load_decoder: Optional[bool] = None,
    ) -> None:
        explicit_ckpt_passed = checkpoint_dir is not None
        self.checkpoint_dir = checkpoint_dir or resolve_default_nano_checkpoint_dir()
        self.auto_escalation_margin = auto_escalation_margin
        self.embeddings_fn = embeddings_fn
        self.use_autoregressive_decoder = use_autoregressive_decoder
        self.pt_model = None
        self.pt_tokenizer = None
        self.onnx_session = None
        self._decoder_loaded = False
        self.backend_format = "wsp_neural_generic_router"
        router_w = None
        if self.checkpoint_dir:
            cand_dir = os.path.dirname(self.checkpoint_dir) if os.path.isfile(self.checkpoint_dir) else self.checkpoint_dir
            cand_pt = os.path.join(cand_dir, "generic_neural_router.pt")
            if os.path.isfile(cand_pt):
                router_w = cand_pt
        self.generic_router = GenericNeuralAgentRouter(weights_path=router_w, embeddings_fn=embeddings_fn)
        should_eager = eager_load_decoder if eager_load_decoder is not None else (explicit_ckpt_passed or use_autoregressive_decoder)
        if should_eager and self.checkpoint_dir and os.path.exists(self.checkpoint_dir):
            self.ensure_decoder_loaded()

    def ensure_decoder_loaded(self) -> None:
        if self._decoder_loaded:
            return
        self._decoder_loaded = True
        if self.checkpoint_dir and os.path.exists(self.checkpoint_dir):
            _ensure_writable_hf_cache()
            self._try_load_any_checkpoint(self.checkpoint_dir)

    def _try_load_any_checkpoint(self, path: str) -> None:
        """
        Unified Multi-Format Checkpoint Loader supporting:
          1. GGUF v3 single-file or folder (`*.gguf`: `Q8_0`, `Q4_0`, `F16`)
          2. ONNX Runtime CPU/FP16/INT8 folder (`model_int8.onnx` / `model_fp16.onnx`)
          3. Apple Silicon MLX 8-bit / 4-bit folder (`config.json` with `quantization` + `model.safetensors`)
          4. Canonical PyTorch / FP16 SafeTensors folder (`config.json` + `model.safetensors`)
        """
        if os.path.isfile(path) and path.endswith(".gguf"):
            self._try_load_gguf_file(path)
            return

        if not os.path.isdir(path):
            return

        # 1. Check GGUF directory (prefer full-precision F32 when available, then Q8_0)
        gguf_files = sorted([f for f in os.listdir(path) if f.endswith(".gguf")])
        if gguf_files:
            preferred = next(
                (f for f in gguf_files if "F32" in f),
                next((f for f in gguf_files if "Q8_0" in f), gguf_files[0]),
            )
            self._try_load_gguf_file(os.path.join(path, preferred), fallback_tok_dir=path)
            return

        # 2. Check ONNX directory
        onnx_files = [
            f
            for f in ("model_fp32.onnx", "model_int8.onnx", "model_fp16.onnx", "model.onnx")
            if os.path.exists(os.path.join(path, f))
        ]
        if onnx_files:
            try:
                import onnxruntime as ort
                from transformers import AutoTokenizer

                self.pt_tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
                self.onnx_session = ort.InferenceSession(
                    os.path.join(path, onnx_files[0]),
                    providers=["CPUExecutionProvider"],
                )
                self.backend_format = f"onnx ({onnx_files[0]})"
                return
            except Exception:
                self.onnx_session = None

        # 3. Check MLX 8-bit / 4-bit quantized SafeTensors directory
        cfg_path = os.path.join(path, "config.json")
        if os.path.exists(cfg_path):
            try:
                import json as _json

                with open(cfg_path, "r", encoding="utf-8") as f:
                    raw_cfg = _json.load(f)
                if isinstance(raw_cfg.get("quantization"), dict) and os.path.exists(os.path.join(path, "model.safetensors")):
                    self._try_load_mlx_quantized_dir(path, raw_cfg)
                    return
            except Exception:
                pass

        # 4. Standard PyTorch / FP16 SafeTensors directory
        self._try_load_pytorch_checkpoint(path)

    def _try_load_pytorch_checkpoint(self, path: str) -> None:
        try:
            import json as _json
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from .nano_architecture import NanoOrchestratorEncoderDecoder

            cfg_p = os.path.join(path, "config.json")
            if os.path.exists(cfg_p):
                self.pt_tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
                with open(cfg_p, "r", encoding="utf-8") as f:
                    raw_cfg = _json.load(f)
                if raw_cfg.get("is_encoder_decoder") or raw_cfg.get("architecture_type") == "encoder_decoder" or raw_cfg.get("model_type") == "slm_nano_orchestrator_enc_dec":
                    self.pt_model = NanoOrchestratorEncoderDecoder.from_pretrained(path, torch_dtype=torch.float32)
                    dt_lbl = "fp32" if raw_cfg.get("torch_dtype", "float32") == "float32" else "fp16"
                    self.backend_format = f"safetensors_enc_dec_{dt_lbl}"
                else:
                    self.pt_model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32, local_files_only=True)
                    self.pt_model.eval()
                    self.backend_format = "safetensors_pytorch"
        except Exception:
            self.pt_model = None
            self.pt_tokenizer = None

    def _try_load_mlx_quantized_dir(self, path: str, raw_cfg: Dict[str, Any]) -> None:
        try:
            import mlx.core as mx
            import numpy as np
            import torch
            from transformers import AutoTokenizer
            from .nano_architecture import NanoOrchestratorConfig, build_scratch_nano_orchestrator

            q_info = raw_cfg["quantization"]
            group_size = int(q_info.get("group_size", 64))
            bits = int(q_info.get("bits", 8))
            self.pt_tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            weights = mx.load(os.path.join(path, "model.safetensors"))

            nano_cfg = NanoOrchestratorConfig.from_dict({**raw_cfg, "vocab_size": int(raw_cfg["vocab_size"])})
            model = build_scratch_nano_orchestrator(nano_cfg, tokenizer=self.pt_tokenizer, dtype=torch.float32)
            sd = model.state_dict()
            for k in list(sd.keys()):
                if k in weights:
                    base_k = k[: -len(".weight")] if k.endswith(".weight") else ""
                    if base_k and f"{base_k}.scales" in weights:
                        deq = mx.dequantize(
                            weights[k],
                            weights[f"{base_k}.scales"],
                            weights.get(f"{base_k}.biases"),
                            group_size=group_size,
                            bits=bits,
                        )
                        sd[k] = torch.from_numpy(np.array(deq, dtype=np.float32))
                    else:
                        sd[k] = torch.from_numpy(np.array(weights[k], dtype=np.float32))
            if nano_cfg.tie_word_embeddings and "embed_tokens.weight" in sd:
                sd["lm_head.weight"] = sd["embed_tokens.weight"]
            model.load_state_dict(sd, strict=False)
            if nano_cfg.tie_word_embeddings:
                model.lm_head.weight = model.embed_tokens.weight
            model.eval()
            self.pt_model = model
            self.backend_format = f"mlx_enc_dec_{bits}bit"
        except Exception:
            self.pt_model = None

    def _try_load_gguf_file(self, gguf_path: str, fallback_tok_dir: str = "") -> None:
        try:
            import json as _json
            import tempfile
            import gguf.quants as gq
            import numpy as np
            import torch
            from gguf import GGMLQuantizationType, GGUFReader
            from transformers import AutoTokenizer
            from .nano_architecture import NanoOrchestratorConfig, build_scratch_nano_orchestrator

            reader = GGUFReader(gguf_path)
            kv: Dict[str, Any] = {}
            for field_name, field_obj in reader.fields.items():
                if hasattr(field_obj, "contents"):
                    try:
                        kv[field_name] = field_obj.contents()
                    except Exception:
                        pass

            cfg_json = kv.get("slm_orchestrator.config_json")
            tok_json = kv.get("slm_orchestrator.tokenizer_json")
            variant = kv.get("slm_orchestrator.quant_variant", "GGUF")

            if fallback_tok_dir and os.path.exists(os.path.join(fallback_tok_dir, "tokenizer.json")):
                self.pt_tokenizer = AutoTokenizer.from_pretrained(fallback_tok_dir, local_files_only=True)
            elif os.path.exists(os.path.join(os.path.dirname(gguf_path), "tokenizer_config.json")):
                self.pt_tokenizer = AutoTokenizer.from_pretrained(os.path.dirname(gguf_path), local_files_only=True)
            elif tok_json:
                from transformers import PreTrainedTokenizerFast

                tmp_t = tempfile.mkdtemp(prefix="slm_gguf_tok_")
                tok_file = os.path.join(tmp_t, "tokenizer.json")
                with open(tok_file, "w", encoding="utf-8") as f:
                    f.write(str(tok_json))
                self.pt_tokenizer = PreTrainedTokenizerFast(
                    tokenizer_file=tok_file,
                    unk_token="<|unk|>",
                    pad_token="<|pad|>",
                    bos_token="<|bos|>",
                    eos_token="<|eos|>",
                )

            cfg_dict = _json.loads(str(cfg_json)) if cfg_json else {}
            cfg_dict.setdefault("vocab_size", len(self.pt_tokenizer))
            nano_cfg = NanoOrchestratorConfig.from_dict(cfg_dict)
            model = build_scratch_nano_orchestrator(nano_cfg, tokenizer=self.pt_tokenizer, dtype=torch.float32)
            sd = model.state_dict()
            for tensor in reader.tensors:
                name = tensor.name
                if name not in sd:
                    continue
                target_shape = tuple(sd[name].shape)
                if tensor.tensor_type == GGMLQuantizationType.F32:
                    arr = np.array(tensor.data, dtype=np.float32).reshape(target_shape)
                elif tensor.tensor_type == GGMLQuantizationType.F16:
                    arr = np.array(tensor.data, dtype=np.float16).astype(np.float32).reshape(target_shape)
                else:
                    arr = gq.dequantize(np.array(tensor.data), tensor.tensor_type).astype(np.float32).reshape(target_shape)
                sd[name] = torch.from_numpy(arr)
            if nano_cfg.tie_word_embeddings and "embed_tokens.weight" in sd:
                sd["lm_head.weight"] = sd["embed_tokens.weight"]
            model.load_state_dict(sd, strict=False)
            if nano_cfg.tie_word_embeddings:
                model.lm_head.weight = model.embed_tokens.weight
            model.eval()
            self.pt_model = model
            self.backend_format = f"gguf_enc_dec ({variant})"
        except Exception:
            self.pt_model = None

    def _score_candidate_for_clause(
        self,
        clause: str,
        outer_prompt: str,
        stage0: WSPStage0NormalizedPrompt,
        contract: AgentContract,
        catalog: Dict[str, AgentContract],
        attachments: Sequence[str],
        feedback: str,
        upstream_emits: Optional[str] = None,
        is_negated_probe: bool = False,
    ) -> float:
        c_low = clause.lower().strip()
        p_low = outer_prompt.lower().strip()
        fb_low = (feedback or "").lower()
        desc_low = f"{contract.name} {contract.description}".lower()

        clause_toks = _tokenize_words(clause)
        desc_toks = set(_tokenize_words(f"{contract.name} {contract.description}"))
        neg_toks = set(_tokenize_words(contract.negative_boundaries))

        overlap = sum(1.25 if len(t) >= 6 else 1.0 for t in clause_toks if t in desc_toks)
        score = overlap / math.sqrt(max(4.0, float(len(desc_toks))))

        # CamelCase / snake_case token match on custom agent names
        name_parts = _tokenize_words(re.sub(r"([a-z])([A-Z])", r"\1 \2", contract.name).replace("_", " "))
        for np_tok in name_parts:
            if np_tok not in ("slm", "agent", "worker", "bot", "engine", "helper", "processor", "checker") and np_tok in clause_toks:
                score += 0.55

        # Numeric threshold awareness for near-duplicate custom policies (e.g. `< $100` vs `above $50,000`, `>5` attempts)
        prompt_nums = [float(x.replace(",", "")) for x in re.findall(r"\$(\d[\d,]*(?:\.\d+)?)", clause)]
        if prompt_nums:
            val = prompt_nums[0]
            m_under = re.search(r"(?:under|below|<)\s*\$(\d[\d,]*)", desc_low)
            m_above = re.search(r"(?:above|over|exceeding|>)\s*\$(\d[\d,]*)", desc_low)
            if m_under and val < float(m_under.group(1).replace(",", "")):
                score += 1.40
            elif m_under and val >= float(m_under.group(1).replace(",", "")):
                score -= 0.90
            if m_above and val > float(m_above.group(1).replace(",", "")):
                score += 1.40
            elif m_above and val <= float(m_above.group(1).replace(",", "")):
                score -= 0.90

        if neg_toks and not is_negated_probe:
            neg_hits = sum(1 for t in clause_toks if t in neg_toks and t not in desc_toks)
            score -= 0.18 * neg_hits

        canon = resolve_canonical_agent_name(contract.name)
        c_deliv = extract_clause_deliverable_vector(clause, outer_prompt=outer_prompt, attachments=attachments)
        a_cap = extract_agent_capability_vector(contract.name, contract.description)
        is_code_deliverable_head = bool(c_deliv[0] >= 0.85 and not is_negated_probe)
        is_active_ui_edit_head = bool(c_deliv[1] >= 0.85 and not is_negated_probe)
        is_greenfield_app_head = bool(c_deliv[2] >= 0.85 and not is_negated_probe)

        is_coding_role = (
            canon == "slm_code_interpreter"
            or (
                a_cap[0] >= 0.9
                and a_cap[1] < 0.5
                and a_cap[2] < 0.5
            )
            or any(w in desc_low for w in ("code generation", "writing new functions", "refactoring", "python scripts", "standalone python"))
        )
        is_rag_role = (
            canon == "slm_rag"
            or (
                not is_coding_role
                and any(w in desc_low for w in ("codebase searches", "grounded", "document search", "looking up code syntax"))
            )
        )
        is_general_role = (
            canon == "direct_assistant"
            or any(w in desc_low for w in ("conceptual questions", "greetings", "explanations, greetings"))
        )

        # Deliverable-vs-Topic Disentanglement for Standalone Code vs UI Edit vs Greenfield Build
        if is_active_ui_edit_head:
            if a_cap[1] >= 0.9:
                score += 2.85
            elif is_coding_role and any(
                extract_agent_capability_vector(k, catalog[k].description)[1] >= 0.9 for k in catalog.keys()
            ):
                score -= 0.95
        elif is_greenfield_app_head:
            if a_cap[2] >= 0.9:
                score += 2.85
            elif is_coding_role and any(
                extract_agent_capability_vector(k, catalog[k].description)[2] >= 0.9 for k in catalog.keys()
            ):
                score -= 0.85
        elif is_code_deliverable_head:
            if is_coding_role and a_cap[1] < 0.5:
                score += 2.85
            elif a_cap[1] >= 0.9 or a_cap[2] >= 0.9:
                score -= 1.25

        # Conceptual / Educational / Greeting queries
        is_short_greeting = bool(
            len(clause_toks) <= 8
            and re.match(
                r"^(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|thanks|thank\s+you|who\s+are\s+you|what\s+can\s+you\s+do)\b",
                c_low,
            )
        )
        if (
            not is_negated_probe
            and (_CONCEPT_EXPLAIN_RE.search(p_low) or is_short_greeting)
            and not _CODEBASE_SEARCH_RE.search(p_low)
            and not is_code_deliverable_head
            and not attachments
            and not re.search(r"[\d]\s*[+\-*/^=]\s*[\d]", c_low)
        ):
            if is_general_role:
                score += 2.65
            elif canon is not None or is_coding_role or is_rag_role:
                score -= 0.85

        # Codebase Search vs Direct Source File / Transpilation Work
        if _CODEBASE_SEARCH_RE.search(p_low) and not is_negated_probe:
            if is_rag_role:
                score += 2.25
            elif is_coding_role and any("rag" in k.lower() for k in catalog.keys()):
                score -= 0.50
        elif (
            is_code_deliverable_head
            or _SOURCE_CODE_FILE_RE.search(c_low)
            or (
                not _CONCEPT_EXPLAIN_RE.search(p_low)
                and re.search(
                    r"\b(?:sentiment\s+(?:classification|analysis|classifier)|spam\s+(?:classifier|classification|detection)|"
                    r"text\s+classification|image\s+classification|fraud\s+detection|recommendation\s+(?:system|engine)|"
                    r"scikit[\s\-]*learn|sklearn|pytorch|tensorflow)\b",
                    c_low,
                )
            )
            or re.search(
                r"\b(?:write\s+(?:a\s+)?(?:quick\s+)?python|python\s+script|python\s+code|unit\s+tests?|"
                r"create\s+a?\s*new\s+folder|refactor|implement\s+(?:a\s+|the\s+)?(?:python|retry)|"
                r"into\s+(?:idiomatic\s+)?(?:rust|typescript|golang|python)|typescript\s+interfaces)\b",
                c_low,
            )
        ):
            if is_coding_role and a_cap[1] < 0.5:
                score += 2.45
            elif is_rag_role or canon == "slm_translation":
                score -= 0.85

        # Verbatim Span (`SLMAgents-HSPNet`) vs Multi-Chunk Synthesis (`slm_rag`)
        if canon == "slm_sentence_pointer":
            if re.search(r"\b(?:exact\s+verbatim|verbatim|late-payment\s+penalty\s+clause|minimum\s+monthly\s+balance\s+clause|pinpoint\s+(?:the\s+)?exact)\b", c_low):
                score += 2.60
            elif re.search(r"\b(?:synthesize|indexed\s+internal\s+knowledge\s+base|interact\s+across)\b", c_low):
                score -= 0.80
        elif canon == "slm_rag":
            if re.search(r"\b(?:synthesize|indexed\s+internal\s+knowledge\s+base|interact\s+across|compare\s+all|retrieve\s+across)\b", c_low):
                score += 2.35
            if "hspnet" in fb_low and "confidence" in fb_low:
                score += 2.60

        # SQL vs Tabular CSV vs DB Migration
        has_csv_att = any(
            a.lower().endswith((".csv", ".tsv", ".xlsx", ".parquet")) for a in attachments if a.lower() in c_low or upstream_emits is None
        ) or bool(re.search(r"\b\w+\.(?:csv|tsv|xlsx|parquet)\b", c_low))
        has_db_att = any(
            a.lower().endswith((".db", ".sqlite", ".sqlite3")) and _infer_attachment_type(a, feedback) == "sql_request"
            for a in attachments
        ) or bool(re.search(r"\b\w+\.(?:db|sqlite|sqlite3)\b", c_low))

        if canon == "slm_db_migration" and re.search(r"\b(?:alembic|flyway|migration|alter\s+table|downgrade|add\s+column)\b", c_low):
            score += 2.65
        if canon == "slm_data" and (has_csv_att or re.search(r"\b(?:csv|dataframe|spreadsheet|percentile|median|cohort|outliers|top\s+\d+\s+skus)\b", c_low)):
            score += 2.45
        if canon == "slm_text_to_sql":
            if has_csv_att and not has_db_att:
                score -= 1.25
            elif is_code_deliverable_head:
                score -= 0.90
            elif (
                re.search(
                    r"\b(?:sql\s+query|sqlite\s+query|postgres(?:ql)?\s+query|mysql\s+query|sql\s+select|sqlite\s+select|"
                    r"select\s+join|select\s+totals|select\s+.+\s+from|create\s+table|insert\s+.*into)\b",
                    c_low,
                )
                or (has_db_att and re.search(r"\b(?:query|select|join|insert|totals|revenue)\b", c_low))
            ) and not re.search(r"\b(?:alembic|migration|alter\s+table|python\s+script)\b", c_low):
                score += 2.45

        # Remaining 27-Specialist anchors (polysemy-safe & Deliverable-vs-Topic aware!)
        if (
            canon == "slm_math"
            and not is_code_deliverable_head
            and not _SOURCE_CODE_FILE_RE.search(c_low)
            and (
                re.search(
                    r"\b(?:integral|derivative|differentiate|integrate|sympy|symbolic|symbolically|eigenvalues?|determinant|"
                    r"quadratic|polynomial|factorize|simplify|solve\b.*\b(?:x|equation))\b",
                    c_low,
                )
                or re.search(r"\bsolve\b[^a-z0-9]*[\d(a-zA-Z].*[=+\-*/^]", c_low)
                or re.search(r"^(?:what\s+is|calculate|compute|evaluate)\s+[\d\s.(+\-*/^)]+[?]?\s*$", c_low)
                or bool(re.fullmatch(r"[\d\sxXyY+\-*/^().=?]+", clause.strip()) and re.search(r"\d", clause))
            )
        ):
            score += 2.55
        if canon == "slm_cli_agent" and not is_code_deliverable_head and re.search(r"\b(?:bash|linux\s+bash|shell\s+command|terminal\s+command|tar\.gz|/var/log|chmod|crontab|posix|tcp\s+sockets)\b", c_low):
            score += 2.45
        if canon == "slm_git_repo_manager" and not is_code_deliverable_head and re.search(r"\b(?:git\s+diff|conventional\s+(?:git\s+)?commit|git\s+commit\s+message|commit\s+message|merge\s+conflict|git\s+commits?)\b", c_low):
            score += 2.55
        if canon == "slm_json_cleaner" and not is_code_deliverable_head and (
            stage0.has_inline_malformed_json and "__json_payload__" in c_low
            or re.search(r"\b(?:broken\s+(?:json|syntax)|malformed\s+json|busted\s+json|invalid\s+trailing-comma\s+json|repair\s+.*json)\b", c_low)
        ):
            score += 2.65
        if canon == "slm_security" and (is_negated_probe or not _CONCEPT_EXPLAIN_RE.search(p_low)) and (
            re.search(r"\b(?:scrub|redact|mask\s+any|pii|aws\s+(?:secret\s+)?keys|api\s+tokens|credit\s+card|card\s+numbers|card\s+digits|luhn|owasp|ssn|ssns|command\s+injection)\b", c_low)
            or re.search(r"\baudit\b.*\bsql\s+injection\b", c_low)
        ):
            score += 2.55
        if canon == "slm_embeddings" and re.search(r"\b(?:384-d|embedding\s+vectors|pairwise\s+cosine\s+similarity|cosine\s+similarity\s+between)\b", c_low) and not _CONCEPT_EXPLAIN_RE.search(p_low):
            score += 2.55
        if canon == "slm_pkb" and re.search(r"\b(?:obsidian|zettelkasten|backlinks?|markdown\s+notes|markdown\s+vault)\b", c_low):
            score += 2.55
        if canon == "slm_memory" and re.search(r"\b(?:remember\s+(?:my|this)|standing\s+(?:preference|fact)|episodic\s+memory|save\s+this\s+preference|session\s+profile)\b", c_low):
            score += 2.65
        if canon == "slm_task_planner" and re.search(r"\b(?:milestone\s+roadmap|work\s+breakdown\s+structure|4-phase|decompose\b.*\bplan)\b", c_low):
            score += 2.55
        if canon == "slm_meeting" and (
            re.search(r"\b(?:action\s+table|action\s+items|standup|meeting\s+transcript|owners?,?\s+and\s+deadlines?)\b", c_low)
            or bool(re.search(r"\b[A-Z][a-z]+:\s+", clause))
        ):
            score += 2.50
        if canon == "slm_summarizer" and re.search(r"\b(?:condense|condensing|tl;?dr|executive\s+bullet|summarize|narrative\s+risks|key\s+takeaways)\b", c_low) and not re.search(r"\b(?:action\s+items|action\s+table)\b", c_low):
            score += 2.35
        if canon == "slm_email" and re.search(r"\b(?:draft\b[^.;]{0,65}\bemail|send\s+a\s+polite\s+.*email|outbound\s+.*email|email\s+to\s+staff|investor\s+email|apology\s+email|subject\s+line)\b", c_low):
            score += 2.50

        # Human-Language Translation vs Code/SQL/CLI Transpilation (`TRANS-01..10`)
        if canon == "slm_translation":
            if _HUMAN_LANG_RE.search(c_low) or (re.search(r"\btranslate\b", c_low) and not _PROG_TARGET_RE.search(c_low)):
                score += 2.55
            elif _PROG_TARGET_RE.search(c_low):
                score -= 1.50

        if canon == "slm_web_agent" and (is_negated_probe or not _CONCEPT_EXPLAIN_RE.search(p_low)) and re.search(r"\b(?:playwright|click\s+sign\s+in|click\s+anything\s+live|submit\s+the\s+.*form|interactive\s+browser)\b", c_low):
            score += 2.55
        if canon == "slm_web_scraper" and (
            (stage0.has_inline_html and "__html_payload__" in c_low)
            or re.search(
                r"\b(?:raw\s+html|html\s+snippet|pricing\s+rows|pricing\s+table|product\s+table|scrape\s+html|scrape\s+external\s+urls|dom\s+markup)\b",
                c_low,
            )
            or re.search(r"\bscrape\b[^.;]{0,55}\b(?:html|table|dom|rows|elements)\b", c_low)
        ):
            score += 2.60
        if canon == "slm_search_orchestrator" and re.search(r"\b(?:search\s+the\s+live\s+(?:web|internet)|live\s+internet|multi-source\s+report)\b", c_low):
            score += 2.55

        # Attachment modality alignment scoped to clause
        clause_atts = [a for a in attachments if a.lower() in c_low]
        if not clause_atts and upstream_emits is None and attachments and not is_negated_probe:
            clause_atts = [attachments[0]]
        att_types = [_infer_attachment_type(a, feedback) for a in clause_atts]

        if canon == "slm_vision_parser" and (
            "image_file" in att_types
            or "scanned_pdf_file" in att_types
            or re.search(r"\b(?:ocr|screenshot|\.png|\.jpg|receipt_photo|receipt_scan|scanned_)\b", c_low)
        ):
            score += 2.60
        if canon == "slm_voice" and ("audio_file" in att_types or re.search(r"\b(?:transcribe|voice\s+memo|\.wav|\.mp3)\b", c_low)):
            score += 2.65
        if canon == "slm_pdf" and "pdf_file" in att_types and re.search(r"\b(?:pdf|sections|methodology|clause|condensing|summarize)\b", c_low):
            score += 2.35
        if canon == "slm_document_parser" and (
            "office_or_doc_file" in att_types
            or re.search(r"\b(?:\.docx|vendor_bill|vendor_form|extract\s+structured\s+(?:vendor|invoice)|invoice_number)\b", c_low)
        ):
            score += 2.55

        if upstream_emits and not is_negated_probe and are_io_types_compatible(upstream_emits, contract):
            score += 0.30

        return score

    @staticmethod
    def _find_abstention_fallback_agent(catalog: Dict[str, AgentContract], eligible_names: Sequence[str]) -> Optional[str]:
        """`LF_ABSTENTION_FALLBACK`: Finds an explicit out-of-scope / clarification / general conversational agent when domain score ~ 0."""
        for name in eligible_names:
            desc_low = f"{name} {catalog[name].description}".lower()
            if any(
                cue in desc_low
                for cue in ("out-of-scope", "out of scope", "clarifying questions", "when no domain", "fallback")
            ):
                return name
        if "direct_assistant" in eligible_names:
            return "direct_assistant"
        for name in eligible_names:
            desc_low = f"{name} {catalog[name].description}".lower()
            if any(cue in desc_low for cue in ("general conversational", "explanations, greetings")):
                return name
        return None

    def plan(
        self,
        user_prompt: str,
        agents: Sequence[Dict[str, Any]],
        reasoning_effort: str = "auto",
        attachments: Sequence[str] = (),
        taboo_agents: Sequence[str] = (),
        feedback: str = "",
    ) -> OrchestratorPlan:
        catalog = normalize_agent_catalog(agents)
        taboo_set = {t.strip() for t in taboo_agents if t}
        eligible_names = sorted([name for name in catalog.keys() if name not in taboo_set])
        if not eligible_names:
            eligible_names = sorted(catalog.keys())
        if not eligible_names:
            return OrchestratorPlan(mode="fast_direct", steps=[], reasoning_effort="low")

        # --- Stage 0 WSP Normalizer (isolates quoted data, inline HTML/JSON, and fixes typos/slang) ---
        stage0 = wsp_stage0_normalize(user_prompt)

        # Separate Generator <-> Critic loop tail (`and iteratively audit/verify/repair ... until ...`) BEFORE clause splitting
        critic_clause_text = ""
        working_stage0 = stage0
        if _CRITIC_LOOP_CUE_RE.search(stage0.normalized_outer_prompt):
            c_parts = _CRITIC_LOOP_SPLIT_RE.split(stage0.normalized_outer_prompt, maxsplit=1)
            if len(c_parts) == 2:
                working_stage0 = WSPStage0NormalizedPrompt(
                    original_prompt=stage0.original_prompt,
                    masked_outer_prompt=stage0.masked_outer_prompt,
                    normalized_outer_prompt=c_parts[0].strip(),
                    quoted_literals=stage0.quoted_literals,
                    has_inline_html=stage0.has_inline_html,
                    has_inline_malformed_json=stage0.has_inline_malformed_json,
                    has_prompt_injection_attempt=stage0.has_prompt_injection_attempt,
                )
                critic_clause_text = "iteratively " + c_parts[1].strip()

        # --- Stage 1 WSP Labeling Functions: Negation, Temporal Inversion & Non-Linear Wave Topology ---
        wsp_clauses, negated_spans, topology_kind = wsp_extract_clauses_and_topology(working_stage0)

        req_effort = (reasoning_effort or "auto").strip().lower()
        if req_effort == "auto":
            if feedback or taboo_set or negated_spans or stage0.has_prompt_injection_attempt or topology_kind == "diamond":
                active_effort = "high"
            elif len(wsp_clauses) >= 2 or critic_clause_text:
                active_effort = "medium"
            else:
                active_effort = "low"
        else:
            active_effort = req_effort if req_effort in REASONING_EFFORT_LEVELS else "medium"

        # Optional trained neural causal decoder pass (enabled when `use_autoregressive_decoder=True`)
        if self.use_autoregressive_decoder:
            self.ensure_decoder_loaded()
        if self.use_autoregressive_decoder and self.pt_model is not None and self.pt_tokenizer is not None:
            neural_plan = self._try_neural_plan(
                user_prompt=user_prompt,
                agents=agents,
                catalog=catalog,
                effort=active_effort,
                attachments=attachments,
                taboo_agents=taboo_agents,
                feedback=feedback,
            )
            if neural_plan is not None:
                return neural_plan

        eligible_cards = [{"name": n, "description": catalog[n].description} for n in eligible_names]

        # Compute WSP Negative Prohibition Penalties (`LF_NEGATION_PROHIBITION`) & Feedback Boosts (`LF_FEEDBACK_DIAGNOSTIC`)
        neg_penalties: Dict[str, float] = {n: 0.0 for n in eligible_names}
        for neg_span in negated_spans:
            neg_neural = self.generic_router.score_candidates(
                clause=neg_span,
                outer_prompt=neg_span,
                agents=eligible_cards,
                attachments=(),
            )
            for idx_n, ag_name in enumerate(eligible_names):
                neg_sc = self._score_candidate_for_clause(
                    clause=neg_span,
                    outer_prompt=neg_span,
                    stage0=working_stage0,
                    contract=catalog[ag_name],
                    catalog=catalog,
                    attachments=(),
                    feedback="",
                    is_negated_probe=True,
                )
                combined_neg = max(neg_sc, 0.42 * float(neg_neural[idx_n]))
                if combined_neg >= 1.15:
                    neg_penalties[ag_name] += 1.85 * combined_neg

        fb_boosts = wsp_feedback_remediation_boosts(
            feedback=feedback,
            eligible_names=eligible_names,
            catalog=catalog,
            resolve_canon_fn=resolve_canonical_agent_name,
        )

        # Score every positive WSP clause with fused Neural Generic Cross-Scorer + WSP Contract Solver
        chosen_nodes: List[Tuple[str, str, int, bool, bool]] = []  # (agent, task, wave_group, is_parallel, is_fan_in)
        min_margin = 9.9
        upstream_emits: Optional[str] = None

        for idx_c, w_clause in enumerate(wsp_clauses):
            io_flags = [
                1.0 if (upstream_emits and w_clause.wave_group > 1 and are_io_types_compatible(upstream_emits, catalog[n])) else 0.0
                for n in eligible_names
            ]
            neural_scores = self.generic_router.score_candidates(
                clause=w_clause.text,
                outer_prompt=working_stage0.normalized_outer_prompt,
                agents=eligible_cards,
                attachments=attachments,
                io_compat_flags=io_flags,
            )
            _, _, s_mat = self.generic_router.build_training_tensors_for_clause(
                clause=w_clause.text,
                outer_prompt=working_stage0.normalized_outer_prompt,
                agents=eligible_cards,
                attachments=attachments,
                io_compat_flags=io_flags,
            )
            max_lex_or_concept = float(s_mat[:, :3].clamp(min=0.0).max().item()) if len(eligible_names) > 0 else 0.0

            scored: List[Tuple[float, float, str]] = []
            for idx_a, ag_name in enumerate(eligible_names):
                base_sc = self._score_candidate_for_clause(
                    clause=w_clause.text,
                    outer_prompt=working_stage0.normalized_outer_prompt,
                    stage0=working_stage0,
                    contract=catalog[ag_name],
                    catalog=catalog,
                    attachments=attachments,
                    feedback=feedback,
                    upstream_emits=upstream_emits if w_clause.wave_group > 1 else None,
                )
                is_canon = resolve_canonical_agent_name(ag_name) is not None
                neural_w = 0.35 if is_canon else 0.72
                fused_sc = base_sc + neural_w * float(neural_scores[idx_a])
                total_sc = fused_sc - neg_penalties[ag_name] + (fb_boosts[ag_name] if idx_c == 0 else 0.0)
                scored.append((total_sc, base_sc, ag_name))

            scored.sort(key=lambda x: (-round(x[0], 6), x[2]))
            winner_sc, winner_base_sc, winner_name = scored[0]
            runner_sc = scored[1][0] if len(scored) > 1 else 0.0

            # `LF_ABSTENTION_FALLBACK`: If both domain lexical/anchor score AND concept/deliverable alignment are near zero, route to fallback
            abstained = False
            if winner_base_sc < 0.35 and max_lex_or_concept < 0.24 and not attachments and not feedback:
                fb_agent = self._find_abstention_fallback_agent(catalog, eligible_names)
                if fb_agent:
                    winner_name = fb_agent
                    winner_sc = 1.0
                    abstained = True

            margin = 1.0 if abstained else max(0.0, winner_sc - runner_sc)
            min_margin = min(min_margin, margin)

            if chosen_nodes and chosen_nodes[-1][0] == winner_name and not w_clause.is_parallel_branch:
                continue
            chosen_nodes.append((winner_name, w_clause.text, w_clause.wave_group, w_clause.is_parallel_branch, w_clause.is_fan_in))
            upstream_emits = catalog[winner_name].emits

        if req_effort == "auto" and min_margin < self.auto_escalation_margin:
            active_effort = "high"

        # --- Stage 2 WSP Implicit Modality & Bridge Closure (`LF_MODALITY_CLOSURE`) ---
        att_types = [(_infer_attachment_type(a, feedback), a) for a in attachments]
        if topology_kind in ("single", "linear") and not critic_clause_text and not feedback:
            closed_agents = wsp_derive_implicit_modality_closure(
                normalized_prompt=working_stage0.normalized_outer_prompt,
                attachments=attachments,
                chosen_agents=[n[0] for n in chosen_nodes],
                eligible_names=[n for n in eligible_names if neg_penalties[n] < 1.5],
                catalog=catalog,
                resolve_canon_fn=resolve_canonical_agent_name,
                feedback=feedback,
            )
            # Also verify intermediate type-bridge compatibility (e.g. `ocr_text` -> `slm_document_parser` -> `sql_request`)
            bridged_pairs: List[Tuple[str, str]] = []
            task_by_agent = {n[0]: n[1] for n in chosen_nodes}
            for ag_n in closed_agents:
                t_txt = task_by_agent.get(ag_n, f"Execute {ag_n} for: {user_prompt[:80]}")
                if bridged_pairs:
                    prev_c = catalog[bridged_pairs[-1][0]]
                    curr_c = catalog[ag_n]
                    if not are_io_types_compatible(prev_c.emits, curr_c):
                        br = suggest_bridge_agent(prev_c.emits, curr_c, {k: catalog[k] for k in eligible_names})
                        if br and br not in (prev_c.name, curr_c.name):
                            bridged_pairs.append((br, f"Bridge {prev_c.emits} to {curr_c.name}"))
                if not bridged_pairs or bridged_pairs[-1][0] != ag_n:
                    bridged_pairs.append((ag_n, t_txt))
            chosen_nodes = [(ag, tk, i + 1, False, False) for i, (ag, tk) in enumerate(bridged_pairs)]
            topology_kind = "single" if len(chosen_nodes) == 1 else "linear"

        # Check parallel audio standup -> `slm_meeting` insertion before terminal `slm_email`
        if topology_kind == "parallel_fan_in" and len(chosen_nodes) == 3:
            w1_ag = catalog[chosen_nodes[0][0]]
            if (
                w1_ag.emits == "transcript_text"
                and "slm_meeting" in eligible_names
                and all(x[0] != "slm_meeting" for x in chosen_nodes)
                and re.search(r"(?:standup|meeting|action\s+items)", working_stage0.normalized_outer_prompt.lower())
            ):
                chosen_nodes = [
                    chosen_nodes[0],
                    chosen_nodes[1],
                    ("slm_meeting", "Extract action items table from transcript", 2, False, False),
                    (chosen_nodes[2][0], chosen_nodes[2][1], 3, False, True),
                ]

        # --- Stage 3 Materialize `PlanStep` DAG Nodes Across All Topologies ---
        steps: List[PlanStep] = []
        wave_to_sids: Dict[int, List[str]] = {}

        for idx, (ag_name, task_txt, w_grp, is_par, is_fan) in enumerate(chosen_nodes[:6], start=1):
            c = catalog[ag_name]
            sid = f"s{idx}"

            if w_grp == 1:
                deps: List[str] = []
                if is_par and len(attachments) >= idx:
                    att_i = attachments[idx - 1]
                    sources = [f"attachment:{att_i}"]
                    in_type = _infer_attachment_type(att_i, feedback)
                else:
                    matched_att = [f"attachment:{a}" for t, a in att_types if t in c.accepts] or (
                        [f"attachment:{attachments[0]}"] if attachments else ["user_prompt"]
                    )
                    sources = matched_att
                    in_type = next((t for t, _ in att_types if t in c.accepts), c.accepts[0])
            elif topology_kind in ("diamond", "fork") and w_grp == 2:
                deps = list(wave_to_sids.get(1, ["s1"]))
                sources = [f"${d}.output" for d in deps]
                up_type = steps[0].expected_output.type
                in_type = up_type if up_type in c.accepts else c.accepts[0]
            elif is_fan:
                consumed = {d for st in steps for d in st.depends_on}
                leaves = [st.step_id for st in steps if st.step_id not in consumed]
                deps = leaves or [steps[-1].step_id]
                sources = [f"${d}.output" for d in deps]
                in_type = c.accepts[0]
            elif topology_kind == "parallel_fan_in" and w_grp == 2 and ag_name == "slm_meeting":
                deps = ["s1"]
                sources = ["$s1.output"]
                in_type = steps[0].expected_output.type
            else:
                prev_step = steps[-1]
                deps = [prev_step.step_id]
                sources = [f"${prev_step.step_id}.output"]
                for t, a in att_types:
                    if t in ("sql_request", "ddl_diff_request") and t in c.accepts:
                        sources.append(f"attachment:{a}")
                in_type = prev_step.expected_output.type if prev_step.expected_output.type in c.accepts else c.accepts[0]

            loop_spec: Optional[LoopSpec] = None
            if len(chosen_nodes) == 1 and critic_clause_text:
                crit_scored = sorted(
                    [
                        (
                            self._score_candidate_for_clause(
                                critic_clause_text,
                                critic_clause_text,
                                stage0,
                                catalog[cn],
                                catalog,
                                (),
                                "",
                                c.emits,
                            ),
                            cn,
                        )
                        for cn in eligible_names
                        if cn != ag_name
                    ],
                    key=lambda x: (-round(x[0], 6), x[1]),
                )
                if crit_scored:
                    best_crit = crit_scored[0][1]
                    loop_spec = LoopSpec(
                        critic_agent=best_crit,
                        until_check=catalog[best_crit].default_check,
                        max_rounds=2,
                    )

            steps.append(
                PlanStep(
                    step_id=sid,
                    order=w_grp,
                    agent=ag_name,
                    depends_on=deps,
                    task=task_txt,
                    expected_input=ExpectedInput(source=sources, type=in_type, required_fields=["input"]),
                    expected_output=ExpectedOutput(
                        type=c.emits,
                        required_fields=["result"],
                        check=c.default_check,
                        max_inner_retries=2,
                    ),
                    loop_with=loop_spec,
                )
            )
            wave_to_sids.setdefault(w_grp, []).append(sid)

        _, waves, _ = compute_execution_waves(steps)
        id_map = {s.step_id: s for s in steps}
        for w_i, sids in enumerate(waves, start=1):
            for sid in sids:
                id_map[sid].order = w_i

        distractors = [n for n in eligible_names if n not in {s.agent for s in steps}][:2]
        neg_summary = f" Prohibited via WSP LF_NEGATION: {negated_spans}." if negated_spans else ""
        contrast = (
            f"Chosen {', '.join(s.agent for s in steps)} over {', '.join(distractors) or 'other options'} "
            f"via WSP salience, modality closure, and I/O contracts.{neg_summary}"
        )
        fb_note = f"Excluded taboo {list(taboo_set)} after feedback: {feedback[:110]}" if (feedback or taboo_set) else ""
        traces = _build_3_tier_thinking_traces(working_stage0.normalized_outer_prompt[:85], steps, contrast, fb_note)

        has_loop = any(s.loop_with is not None for s in steps)
        mode = "evaluator_optimizer" if has_loop else ("fast_direct" if len(steps) == 1 else "plan_dag")
        plan = OrchestratorPlan(
            mode=mode,
            steps=steps,
            reasoning_effort=active_effort,
            thinking_trace=traces[active_effort],
            confidence_margin=round(float(min_margin), 4),
        )

        ver = verify_orchestrator_plan(plan, catalog=catalog, taboo_agents=taboo_agents)
        if not ver.valid and active_effort != "high":
            plan.reasoning_effort = "high"
            plan.thinking_trace = traces["high"]
        return plan

    def _try_neural_plan(
        self,
        user_prompt: str,
        agents: Sequence[Dict[str, Any]],
        catalog: Dict[str, AgentContract],
        effort: str,
        attachments: Sequence[str],
        taboo_agents: Sequence[str],
        feedback: str,
    ) -> Optional[OrchestratorPlan]:
        try:
            import torch

            prompt_text = format_orchestrator_prompt(
                user_prompt=user_prompt,
                agents=agents,
                reasoning_effort=effort,
                attachments=attachments,
                taboo_agents=taboo_agents,
                feedback=feedback,
            )
            enc = self.pt_tokenizer(prompt_text, return_tensors="pt")
            with torch.no_grad():
                out_ids = self.pt_model.generate(
                    **enc,
                    max_new_tokens=360,
                    do_sample=False,
                    pad_token_id=self.pt_tokenizer.pad_token_id,
                    eos_token_id=self.pt_tokenizer.eos_token_id,
                )
            is_enc_dec = getattr(getattr(self.pt_model, "config", None), "architecture_type", "") == "encoder_decoder"
            gen_ids = out_ids[0] if is_enc_dec else out_ids[0][enc["input_ids"].shape[1] :]
            gen_txt = self.pt_tokenizer.decode(gen_ids, skip_special_tokens=False)
            plan, err = parse_orchestrator_generation(gen_txt, reasoning_effort=effort)
            if plan is not None and not err:
                ver = verify_orchestrator_plan(plan, catalog=catalog, taboo_agents=taboo_agents)
                if ver.valid:
                    return plan
        except Exception:
            pass
        return None

    @staticmethod
    def _slice_expected_input_payload(
        step: PlanStep,
        user_prompt: str,
        completed_outputs: Dict[str, Any],
    ) -> Dict[str, Any]:
        resolved_sources: Dict[str, Any] = {}
        for src in step.expected_input.source:
            s_clean = src.strip()
            if s_clean == "user_prompt":
                resolved_sources["user_prompt"] = user_prompt
            elif s_clean.startswith("attachment:"):
                resolved_sources[s_clean] = s_clean.split("attachment:", 1)[1]
            elif s_clean.startswith("$s"):
                parts = s_clean[1:].split(".")
                ref_sid = parts[0]
                up_val = completed_outputs.get(ref_sid, "")
                if len(parts) >= 3 and isinstance(up_val, dict):
                    resolved_sources[s_clean] = up_val.get(parts[2], up_val)
                else:
                    resolved_sources[s_clean] = up_val
        return {
            "task": step.task,
            "expected_type": step.expected_input.type,
            "inputs": resolved_sources,
        }

    def execute_with_self_correction(
        self,
        user_prompt: str,
        agents: Sequence[Dict[str, Any]],
        agent_executor: Callable[[str, Dict[str, Any], int, str], Any],
        reasoning_effort: str = "auto",
        attachments: Sequence[str] = (),
        max_outer_replans: int = 2,
    ) -> OrchestratorExecutionResult:
        """
        Executes `plan(...)` across parallel waves with Two-Tier Self-Correction and
        Surgical Mid-Pipeline Node Replacement (preserving frozen verified steps AND
        unexecuted downstream steps without re-running completed parallel siblings).
        """
        catalog = normalize_agent_catalog(agents)
        taboo_agents: List[str] = []
        frozen_records: Dict[str, StepExecutionRecord] = {}
        frozen_outputs: Dict[str, Any] = {}
        outer_used = 0

        active_plan = self.plan(
            user_prompt=user_prompt,
            agents=agents,
            reasoning_effort=reasoning_effort,
            attachments=attachments,
            taboo_agents=taboo_agents,
            feedback="",
        )

        while True:
            _, waves, _ = compute_execution_waves(active_plan.steps)
            id_to_step = {s.step_id: s for s in active_plan.steps}
            need_outer_replan = False
            failed_step: Optional[PlanStep] = None
            failure_reason = ""

            for wave_sids in waves:
                pending_steps = [id_to_step[sid] for sid in wave_sids if sid not in frozen_records]
                if not pending_steps:
                    continue

                if len(pending_steps) > 1:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(pending_steps))) as pool:
                        futs = {
                            pool.submit(
                                self._run_single_step_with_inner_and_critic_loops,
                                st,
                                user_prompt,
                                frozen_outputs,
                                agent_executor,
                                catalog,
                            ): st
                            for st in pending_steps
                        }
                        wave_results = [(futs[f], f.result()) for f in concurrent.futures.as_completed(futs)]
                        wave_results.sort(key=lambda pair: pair[0].step_id)
                else:
                    st0 = pending_steps[0]
                    wave_results = [
                        (st0, self._run_single_step_with_inner_and_critic_loops(st0, user_prompt, frozen_outputs, agent_executor, catalog))
                    ]

                # Freeze ALL verified steps in this wave first (so parallel healthy siblings are never re-run!)
                for st, (rec, _) in wave_results:
                    if rec.verified:
                        frozen_records[st.step_id] = rec
                        frozen_outputs[st.step_id] = rec.output

                for st, (rec, _) in wave_results:
                    if not rec.verified:
                        failed_step = st
                        failure_reason = rec.error or f"Failed check '{st.expected_output.check}'"
                        need_outer_replan = True
                        break

                if need_outer_replan:
                    break

            if not need_outer_replan:
                ordered_recs = [frozen_records[s.step_id] for s in active_plan.steps if s.step_id in frozen_records]
                final_val = ordered_recs[-1].output if ordered_recs else ""
                return OrchestratorExecutionResult(
                    plan=active_plan,
                    records=ordered_recs,
                    outer_replans_used=outer_used,
                    taboo_history=list(taboo_agents),
                    final_output=final_val,
                    succeeded=True,
                )

            if outer_used >= max_outer_replans or failed_step is None:
                err_rec = StepExecutionRecord(
                    step_id=failed_step.step_id if failed_step else "s_err",
                    order=failed_step.order if failed_step else 1,
                    agent=failed_step.agent if failed_step else "unknown",
                    output="",
                    verified=False,
                    error=failure_reason,
                )
                return OrchestratorExecutionResult(
                    plan=active_plan,
                    records=list(frozen_records.values()) + [err_rec],
                    outer_replans_used=outer_used,
                    taboo_history=list(taboo_agents),
                    final_output="",
                    succeeded=False,
                )

            outer_used += 1
            if failed_step.agent not in taboo_agents:
                taboo_agents.append(failed_step.agent)

            feedback = (
                f"Step {failed_step.step_id} ({failed_step.agent}) failed expected_output check "
                f"'{failed_step.expected_output.check}': {failure_reason}"
            )

            # Surgical WSP Node Repair: Re-plan the failed step's specific task using `<|feedback|>`,
            # preserving BOTH frozen upstream/parallel steps AND unexecuted downstream steps!
            step_atts = [
                src.split("attachment:", 1)[1]
                for src in failed_step.expected_input.source
                if src.startswith("attachment:")
            ] or list(attachments)

            repair_subplan = self.plan(
                user_prompt=failed_step.task or user_prompt,
                agents=agents,
                reasoning_effort="high",
                attachments=step_atts,
                taboo_agents=taboo_agents,
                feedback=feedback,
            )
            replacement_agent = (
                repair_subplan.steps[0].agent
                if (repair_subplan.steps and repair_subplan.steps[0].agent not in taboo_agents)
                else next((k for k in catalog.keys() if k not in taboo_agents), failed_step.agent)
            )
            rep_contract = catalog[replacement_agent]

            repaired_node = PlanStep(
                step_id=failed_step.step_id,
                order=failed_step.order,
                agent=replacement_agent,
                depends_on=list(failed_step.depends_on),
                task=failed_step.task,
                expected_input=ExpectedInput(
                    source=list(failed_step.expected_input.source),
                    type=rep_contract.accepts[0],
                    required_fields=list(failed_step.expected_input.required_fields),
                ),
                expected_output=ExpectedOutput(
                    type=rep_contract.emits,
                    required_fields=["result"],
                    check=rep_contract.default_check,
                    max_inner_retries=2,
                ),
                loop_with=failed_step.loop_with,
            )

            new_steps = [
                (repaired_node if s.step_id == failed_step.step_id else s)
                for s in active_plan.steps
            ]
            active_plan = OrchestratorPlan(
                mode=active_plan.mode,
                steps=new_steps,
                reasoning_effort="high",
                thinking_trace=repair_subplan.thinking_trace,
                confidence_margin=repair_subplan.confidence_margin,
            )

    def _run_single_step_with_inner_and_critic_loops(
        self,
        step: PlanStep,
        user_prompt: str,
        completed_outputs: Dict[str, Any],
        agent_executor: Callable[[str, Dict[str, Any], int, str], Any],
        catalog: Dict[str, AgentContract],
    ) -> Tuple[StepExecutionRecord, str]:
        payload = self._slice_expected_input_payload(step, user_prompt, completed_outputs)
        max_inner = max(0, int(step.expected_output.max_inner_retries))
        repair_hint = ""
        last_out: Any = None
        last_reason = ""
        last_scope = "inner_retry"
        attempts = 0

        for attempt in range(1, max_inner + 2):
            attempts = attempt
            last_out = agent_executor(step.agent, payload, attempt, repair_hint)
            chk = verify_step_actual_output(step, last_out)
            if chk.passed:
                critic_rounds = 0
                if step.loop_with is not None and step.loop_with.critic_agent in catalog:
                    for c_round in range(1, step.loop_with.max_rounds + 1):
                        critic_rounds = c_round
                        critic_payload = {
                            "task": f"Audit output for {step.loop_with.until_check}",
                            "expected_type": step.expected_output.type,
                            "inputs": {"candidate_output": last_out},
                        }
                        critic_out = agent_executor(step.loop_with.critic_agent, critic_payload, c_round, "")
                        critic_step_stub = PlanStep(
                            step_id=f"{step.step_id}_critic",
                            order=step.order,
                            agent=step.loop_with.critic_agent,
                            task="Critic verification",
                            expected_output=ExpectedOutput(check=step.loop_with.until_check),
                        )
                        c_chk = verify_step_actual_output(critic_step_stub, critic_out)
                        critic_str = str(critic_out)
                        if c_chk.passed and not critic_str.startswith("CRITIC_REJECT:"):
                            if isinstance(critic_out, dict) and critic_out.get("sanitized_output") is not None:
                                last_out = critic_out["sanitized_output"]
                            break
                        if c_round < step.loop_with.max_rounds:
                            repair_hint = f"Critic ({step.loop_with.critic_agent}) feedback: {critic_str or c_chk.reason}"
                            last_out = agent_executor(step.agent, payload, attempt + c_round, repair_hint)

                return (
                    StepExecutionRecord(
                        step_id=step.step_id,
                        order=step.order,
                        agent=step.agent,
                        output=last_out,
                        verified=True,
                        inner_attempts=attempts,
                        critic_rounds=critic_rounds,
                    ),
                    "none",
                )

            last_reason = chk.reason
            last_scope = chk.failure_scope
            if chk.failure_scope == "outer_replan":
                break
            repair_hint = f"Plane 7 verification error ({step.expected_output.check}): {chk.reason}"

        return (
            StepExecutionRecord(
                step_id=step.step_id,
                order=step.order,
                agent=step.agent,
                output=last_out,
                verified=False,
                inner_attempts=attempts,
                error=last_reason,
            ),
            last_scope,
        )


_SHARED_NANO_ENGINE_LOCK = __import__("threading").RLock()
_SHARED_NANO_ENGINE_INSTANCE: Optional[NanoOrchestratorEngine] = None


def resolve_default_nano_checkpoint_dir() -> Optional[str]:
    """
    Auto-discovers the latest trained `SLMAgents-NanoOrchestrator` checkpoint in
    `models/nano_orchestrator_build/`, prioritizing Full-Precision (`FP32`) Encoder-Decoder checkpoints first.
    """
    env_dir = (os.environ.get("SLM_NANO_ORCHESTRATOR_DIR") or "").strip()
    if env_dir and os.path.exists(env_dir):
        return env_dir

    here = os.path.abspath(os.path.dirname(__file__))
    repo_root = os.path.abspath(os.path.join(here, "..", ".."))
    build_root = os.path.join(repo_root, "models", "nano_orchestrator_build")
    if not os.path.isdir(build_root):
        return None

    ordered_candidates = (
        "slm-nano-orchestrator-safetensors-fp32",
        "slm-nano-orchestrator-onnx-fp32",
        "slm-nano-orchestrator-micro_25m",
        "slm-nano-orchestrator-nano_248m",
        "slm-nano-orchestrator-onnx-int8",
        "slm-nano-orchestrator-onnx-fp16",
        "slm-nano-orchestrator-safetensors-fp16",
        "slm-nano-orchestrator-gguf",
        "slm-nano-orchestrator-mlx-8bit",
        "slm-nano-orchestrator-mlx-4bit",
    )
    for folder in ordered_candidates:
        cand = os.path.join(build_root, folder)
        if os.path.exists(cand):
            return cand
    return None


def get_nano_orchestrator_engine(checkpoint_dir: Optional[str] = None) -> NanoOrchestratorEngine:
    """
    Returns the hot process-wide `NanoOrchestratorEngine` singleton backed by the latest
    Full-Precision (`FP32`) `models/nano_orchestrator_build/` checkpoint and `GenericNeuralAgentRouter`.
    """
    global _SHARED_NANO_ENGINE_INSTANCE
    if checkpoint_dir:
        return NanoOrchestratorEngine(checkpoint_dir=checkpoint_dir, eager_load_decoder=True)
    if _SHARED_NANO_ENGINE_INSTANCE is None:
        with _SHARED_NANO_ENGINE_LOCK:
            if _SHARED_NANO_ENGINE_INSTANCE is None:
                _SHARED_NANO_ENGINE_INSTANCE = NanoOrchestratorEngine(
                    checkpoint_dir=resolve_default_nano_checkpoint_dir(),
                    eager_load_decoder=True,
                )
    return _SHARED_NANO_ENGINE_INSTANCE

