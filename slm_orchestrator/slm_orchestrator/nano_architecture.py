"""
From-Scratch `SLMAgents-NanoOrchestrator` (`248M` Production / `176M` Compact / `25M` Dry-Run)
Architecture, Custom `32,768` BPE Tokenizer Trainer, Wire Protocol Formatter/Parser,
Composite Listwise Agent-Margin Loss, and Quantization-Aware Finetuning (QAT) Wrapper.

100% Zero-Pretrained-Weights initialization (`AutoModelForCausalLM.from_config(Qwen2Config(...))`)
so the scratch model exports natively to `onnxruntime-genai` INT8/INT4, `llama.cpp` GGUF + GBNF,
and Apple Silicon MLX with zero custom C++ kernels.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .contracts import (
    EFFORT_THINK_TOKEN_WINDOWS,
    REASONING_EFFORT_LEVELS,
    AgentContract,
    OrchestratorPlan,
    normalize_agent_catalog,
)


# Reserved single-token control headers for the custom 32,768 BPE vocabulary
SPECIAL_CONTROL_TOKENS: List[str] = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|unk|>",
    "<|effort:low|>",
    "<|effort:medium|>",
    "<|effort:high|>",
    "<|agents|>",
    "<|/agents|>",
    "<|attachments|>",
    "<|taboo|>",
    "<|prompt|>",
    "<|feedback|>",
    "<|/feedback|>",
    "<|think|>",
    "<|/think|>",
    "<|plan|>",
    "<|/plan|>",
]


@dataclass
class NanoOrchestratorConfig:
    """Configuration for 100% from-scratch GQA SwiGLU Nano Orchestrator models."""

    preset: str = "nano_248m"
    vocab_size: int = 32768
    hidden_size: int = 896
    intermediate_size: int = 2560
    num_hidden_layers: int = 28
    num_attention_heads: int = 14
    num_key_value_heads: int = 2
    max_position_embeddings: int = 8192
    rope_theta: float = 100000.0
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True
    attention_dropout: float = 0.0
    initializer_range: float = 0.02

    @classmethod
    def from_preset(cls, preset: str = "nano_248m", vocab_size: int = 32768) -> "NanoOrchestratorConfig":
        p = preset.strip().lower()
        if p == "nano_248m":
            return cls(
                preset="nano_248m",
                vocab_size=vocab_size,
                hidden_size=896,
                intermediate_size=2560,
                num_hidden_layers=28,
                num_attention_heads=14,
                num_key_value_heads=2,
            )
        if p == "nano_176m":
            return cls(
                preset="nano_176m",
                vocab_size=vocab_size,
                hidden_size=768,
                intermediate_size=2048,
                num_hidden_layers=24,
                num_attention_heads=12,
                num_key_value_heads=4,
            )
        if p in ("micro_25m", "dry_run", "smoke"):
            return cls(
                preset="micro_25m",
                vocab_size=vocab_size,
                hidden_size=384,
                intermediate_size=1024,
                num_hidden_layers=6,
                num_attention_heads=6,
                num_key_value_heads=2,
                max_position_embeddings=4096,
            )
        raise ValueError(f"Unknown NanoOrchestratorConfig preset '{preset}'. Choose nano_248m, nano_176m, or micro_25m.")

    def to_hf_qwen2_config(self, pad_token_id: int = 0, bos_token_id: int = 1, eos_token_id: int = 2):
        from transformers import Qwen2Config

        return Qwen2Config(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            hidden_act="silu",
            max_position_embeddings=self.max_position_embeddings,
            initializer_range=self.initializer_range,
            rms_norm_eps=self.rms_norm_eps,
            use_cache=True,
            tie_word_embeddings=self.tie_word_embeddings,
            rope_theta=self.rope_theta,
            attention_dropout=self.attention_dropout,
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
        )

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)


def build_scratch_nano_orchestrator(
    cfg: NanoOrchestratorConfig,
    tokenizer: Any = None,
    dtype: torch.dtype = torch.float32,
) -> nn.Module:
    """
    Instantiates a 100% FROM-SCRATCH (randomly initialized, 0 pretrained weights) causal transformer.
    """
    from transformers import AutoModelForCausalLM

    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    bos_id = int(getattr(tokenizer, "bos_token_id", 1) or 1)
    eos_id = int(getattr(tokenizer, "eos_token_id", 2) or 2)
    vocab_sz = max(cfg.vocab_size, len(tokenizer) if tokenizer is not None else cfg.vocab_size)

    hf_cfg = NanoOrchestratorConfig(
        **{**asdict(cfg), "vocab_size": vocab_sz}
    ).to_hf_qwen2_config(pad_token_id=pad_id, bos_token_id=bos_id, eos_token_id=eos_id)

    model = AutoModelForCausalLM.from_config(hf_cfg, torch_dtype=dtype)
    return model


def count_parameters(model: nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    embed = model.get_input_embeddings().weight.numel() if model.get_input_embeddings() is not None else 0
    return {
        "total": total,
        "trainable": trainable,
        "embedding_params": embed,
        "non_embedding_params": total - embed,
    }


def train_custom_orchestrator_tokenizer(
    text_iterator: Iterable[str],
    save_dir: str,
    vocab_size: int = 32768,
    min_frequency: int = 2,
):
    """
    Trains a 100% from-scratch Byte-Level BPE tokenizer (`vocab_size=32,768`) with digit splitting
    and single-ID orchestration & effort control tokens, saving an HF `PreTrainedTokenizerFast`.
    """
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
    from transformers import PreTrainedTokenizerFast

    os.makedirs(save_dir, exist_ok=True)
    tok = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Digits(individual_digits=True),
            pre_tokenizers.ByteLevel(add_prefix_space=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=list(SPECIAL_CONTROL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(text_iterator, trainer=trainer)
    tok.post_processor = processors.ByteLevel(trim_offsets=False)

    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="<|unk|>",
        pad_token="<|pad|>",
        bos_token="<|bos|>",
        eos_token="<|eos|>",
        additional_special_tokens=[
            t for t in SPECIAL_CONTROL_TOKENS if t not in ("<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>")
        ],
        clean_up_tokenization_spaces=False,
    )
    fast_tok.save_pretrained(save_dir)
    return fast_tok


def format_orchestrator_prompt(
    user_prompt: str,
    agents: Sequence[Dict[str, Any]],
    reasoning_effort: str = "medium",
    attachments: Sequence[str] = (),
    taboo_agents: Sequence[str] = (),
    feedback: str = "",
    include_io_hints: bool = True,
) -> str:
    """
    Builds the compact control-token input prompt ending at `<|think|>\n` so loss masking
    cleanly masks 100% of prompt tokens and supervises `<|think|>...<|/plan|><|eos|>`.
    """
    eff = reasoning_effort.strip().lower()
    if eff not in REASONING_EFFORT_LEVELS:
        eff = "medium"

    catalog = normalize_agent_catalog(agents)
    agent_lines = "\n".join(c.to_prompt_line(include_io_hints=include_io_hints) for c in catalog.values())

    parts: List[str] = [
        f"<|bos|><|effort:{eff}|>\n",
        f"<|agents|>\n{agent_lines}\n<|/agents|>\n",
    ]
    if attachments:
        att_str = ", ".join(str(a).strip() for a in attachments if str(a).strip())
        if att_str:
            parts.append(f"<|attachments|>{att_str}\n")
    if taboo_agents:
        tab_str = ", ".join(str(t).strip() for t in taboo_agents if str(t).strip())
        if tab_str:
            parts.append(f"<|taboo|>{tab_str}\n")

    parts.append(f"<|prompt|>\n{user_prompt.strip()}\n")
    if feedback and feedback.strip():
        parts.append(f"<|feedback|>\n{feedback.strip()}\n<|/feedback|>\n")

    parts.append("<|think|>\n")
    return "".join(parts)


def format_orchestrator_target(thinking_trace: str, plan: OrchestratorPlan) -> str:
    """Formats the assistant completion following `<|think|>\n`."""
    clean_think = (thinking_trace or "").strip()
    plan_json = json.dumps(plan.to_plan_dict(), ensure_ascii=False, separators=(",", ":"))
    return f"{clean_think}\n<|/think|>\n<|plan|>\n{plan_json}\n<|/plan|><|eos|>"


_THINK_EXTRACT_RE = re.compile(r"^(.*?)<\|/think\|>", re.DOTALL)
_PLAN_EXTRACT_RE = re.compile(r"<\|plan\|>\s*(\{.*?\})\s*<\|/plan\|>", re.DOTALL)


def parse_orchestrator_generation(
    generated_text: str,
    reasoning_effort: str = "medium",
    confidence_margin: float = 1.0,
) -> Tuple[Optional[OrchestratorPlan], str]:
    """
    Parses `<|think|>...<|/think|><|plan|>{...}<|/plan|>` output into an `OrchestratorPlan`.
    Returns `(plan_or_none, error_message)`.
    """
    text = (generated_text or "").strip()
    if text.startswith("<|think|>"):
        text = text[len("<|think|>") :].lstrip()

    thinking = ""
    tm = _THINK_EXTRACT_RE.search(text)
    if tm:
        thinking = tm.group(1).strip()
        remainder = text[tm.end() :]
    else:
        remainder = text

    pm = _PLAN_EXTRACT_RE.search(remainder)
    raw_json_str = pm.group(1).strip() if pm else ""
    if not raw_json_str:
        # Fallback: locate outer JSON object after `</think>` or `<|plan|>`
        start = remainder.find("{")
        end = remainder.rfind("}")
        if start != -1 and end != -1 and end > start:
            raw_json_str = remainder[start : end + 1]

    if not raw_json_str:
        return None, "No JSON `<|plan|>` block found in generation."

    try:
        parsed = json.loads(raw_json_str)
    except Exception:
        # Try harness RFC 8259 deterministic repair if available
        try:
            from slm_harness.runtime.constrained import extract_and_repair_json

            parsed, err = extract_and_repair_json(raw_json_str)
            if err is not None or not isinstance(parsed, dict):
                return None, f"Malformed plan JSON: {err}"
        except Exception as exc:
            return None, f"JSON parse error: {exc}"

    if not isinstance(parsed, dict) or not isinstance(parsed.get("steps"), list) or not parsed["steps"]:
        return None, "Parsed plan JSON missing non-empty 'steps' list."

    plan = OrchestratorPlan.from_dict(
        parsed,
        reasoning_effort=reasoning_effort,
        thinking_trace=thinking,
        confidence_margin=confidence_margin,
    )
    return plan, ""


def compute_composite_orchestrator_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    candidate_Choice_spans: Optional[List[Dict[str, Any]]] = None,
    margin_gamma: float = 2.5,
    margin_weight: float = 0.35,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Computes Composite SFT Cross-Entropy + Listwise Contrastive Agent-Margin Ranking Loss:
      L_total = L_ce + margin_weight * L_margin

    `candidate_Choice_spans` (optional per-batch metadata): list of dicts specifying
      `{"batch_idx": b, "pos": t, "gold_first_tok": id_pos, "neg_first_toks": [id_neg1, ...]}`
    at each `"agent":"<name>"` decision slot, enforcing a wide logit gap (>= margin_gamma)
    between the true agent and lexical-trap distractors.
    """
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()

    ce_loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
    )

    margin_loss = torch.zeros((), device=logits.device, dtype=logits.dtype)
    if candidate_Choice_spans:
        log_probs = F.log_softmax(shift_logits, dim=-1)
        penalties: List[torch.Tensor] = []
        seq_len = shift_logits.size(1)
        batch_sz = shift_logits.size(0)
        for item in candidate_Choice_spans:
            b = int(item["batch_idx"])
            pos = int(item["pos"])
            gold_tok = int(item["gold_first_tok"])
            neg_toks = [int(x) for x in item.get("neg_first_toks", []) if int(x) != gold_tok]
            if not (0 <= b < batch_sz and 0 <= pos < seq_len) or not neg_toks:
                continue
            gold_lp = log_probs[b, pos, gold_tok]
            neg_lps = log_probs[b, pos, neg_toks]
            hardest_neg_lp = torch.max(neg_lps)
            penalties.append(F.relu(margin_gamma - (gold_lp - hardest_neg_lp)))
        if penalties:
            margin_loss = torch.stack(penalties).mean()

    total_loss = ce_loss + margin_weight * margin_loss
    return total_loss, {
        "total_loss": float(total_loss.detach().item()),
        "ce_loss": float(ce_loss.detach().item()),
        "margin_loss": float(margin_loss.detach().item()),
    }


class GroupSymmetricFakeQuantLinear(nn.Module):
    """
    Straight-Through Estimator (STE) group-wise fake-quantized `nn.Linear` wrapper
    for Stage 5 Quantization-Aware Finetuning (QAT `INT8` / `INT4`, `group_size=128`)
    so Pure-CPU ONNX / GGUF export preserves `>= 98%+` routing margins.
    """

    def __init__(self, base_linear: nn.Linear, bits: int = 8, group_size: int = 128) -> None:
        super().__init__()
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.weight = base_linear.weight
        self.bias = base_linear.bias
        self.bits = bits
        self.group_size = group_size
        self.qmax = (1 << (bits - 1)) - 1

    def _fake_quant_weight(self, w: torch.Tensor) -> torch.Tensor:
        orig_shape = w.shape
        flat = w.reshape(-1)
        pad = (self.group_size - (flat.numel() % self.group_size)) % self.group_size
        if pad > 0:
            flat = F.pad(flat, (0, pad))
        grouped = flat.view(-1, self.group_size)
        amax = grouped.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = amax / float(self.qmax)
        q = torch.clamp(torch.round(grouped / scale), -self.qmax, self.qmax)
        deq = (q * scale).view(-1)
        if pad > 0:
            deq = deq[:-pad]
        deq = deq.view(orig_shape)
        # Straight-Through Estimator
        return w + (deq - w).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qw = self._fake_quant_weight(self.weight)
        return F.linear(x, qw, self.bias)


def apply_qat_fake_quant(model: nn.Module, bits: int = 4, group_size: int = 128) -> int:
    """Wraps transformer attention & MLP `nn.Linear` projections with STE fake quantization."""
    replaced = 0
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name not in ("lm_head",):
                setattr(module, child_name, GroupSymmetricFakeQuantLinear(child, bits=bits, group_size=group_size))
                replaced += 1
    return replaced


def unwrap_qat_fake_quant(model: nn.Module) -> int:
    """Restores standard `nn.Linear` modules prior to `save_pretrained` / ONNX / GGUF export."""
    restored = 0
    for module in list(model.modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, GroupSymmetricFakeQuantLinear):
                lin = nn.Linear(
                    child.in_features,
                    child.out_features,
                    bias=(child.bias is not None),
                    device=child.weight.device,
                    dtype=child.weight.dtype,
                )
                lin.weight = child.weight
                if child.bias is not None:
                    lin.bias = child.bias
                setattr(module, child_name, lin)
                restored += 1
    return restored
