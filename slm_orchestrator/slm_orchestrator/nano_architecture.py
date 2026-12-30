"""
From-Scratch Full-Precision (`FP32`) Encoder-Decoder `SLMAgents-NanoOrchestrator`
(`248M` Production / `176M` Compact / `25M` Fast Local) Architecture, Custom `32,768` BPE
Tokenizer Trainer, Seq2Seq Span-Corruption Pretraining Collator, Wire Protocol Formatter/Parser,
Composite Listwise Agent-Margin Loss, and Quantization-Aware Finetuning (QAT) Wrapper.

Why Encoder-Decoder + Full-Precision (`FP32`) Pretraining:
  1. Bidirectional Encoder (`RoPE + FP32 RMSNorm + GQA + SwiGLU`) encodes `<|agents|>...<|prompt|>...`
     with full all-to-all visibility across every candidate agent description and user clause simultaneously,
     eliminating left-to-right causal position bias (`K!` order invariance) and giving `NeuralWSPClauseSalienceHead`
     bidirectional token representations.
  2. Cross-Attending Autoregressive Decoder attends over precomputed encoder states (`O(1)` encoder pass)
     to generate `<|think|>...<|/think|><|plan|>{...}<|/plan|><|eos|>` 2-4x faster than decoder-only prefill+decode.
  3. Strict IEEE `FP32` (`torch.float32`) master weights, RMSNorm, attention softmax, and loss accumulation
     prevent small-model softmax/norm underflow and preserve crisp listwise agent-choice margins.
"""

from __future__ import annotations

import json
import math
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
    """Configuration for 100% from-scratch FP32 Encoder-Decoder GQA SwiGLU Nano Orchestrator models."""

    preset: str = "nano_248m"
    architecture_type: str = "encoder_decoder"
    training_precision: str = "fp32"
    vocab_size: int = 32768
    hidden_size: int = 896
    intermediate_size: int = 2304
    num_hidden_layers: int = 28
    num_encoder_layers: int = 16
    num_decoder_layers: int = 12
    num_attention_heads: int = 14
    num_key_value_heads: int = 2
    max_position_embeddings: int = 8192
    rope_theta: float = 100000.0
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True
    attention_dropout: float = 0.0
    initializer_range: float = 0.02
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    decoder_start_token_id: int = 14  # `<|think|>` token ID in SPECIAL_CONTROL_TOKENS

    @classmethod
    def from_preset(
        cls,
        preset: str = "nano_248m",
        vocab_size: int = 32768,
        architecture_type: str = "encoder_decoder",
    ) -> "NanoOrchestratorConfig":
        p = preset.strip().lower()
        if p == "nano_248m":
            return cls(
                preset="nano_248m",
                architecture_type=architecture_type,
                training_precision="fp32",
                vocab_size=vocab_size,
                hidden_size=896,
                intermediate_size=2304,
                num_hidden_layers=28,
                num_encoder_layers=16,
                num_decoder_layers=12,
                num_attention_heads=14,
                num_key_value_heads=2,
            )
        if p == "nano_176m":
            return cls(
                preset="nano_176m",
                architecture_type=architecture_type,
                training_precision="fp32",
                vocab_size=vocab_size,
                hidden_size=768,
                intermediate_size=1920,
                num_hidden_layers=24,
                num_encoder_layers=14,
                num_decoder_layers=10,
                num_attention_heads=12,
                num_key_value_heads=4,
            )
        if p in ("micro_25m", "dry_run", "smoke"):
            return cls(
                preset="micro_25m",
                architecture_type=architecture_type,
                training_precision="fp32",
                vocab_size=vocab_size,
                hidden_size=384,
                intermediate_size=1024,
                num_hidden_layers=6,
                num_encoder_layers=3,
                num_decoder_layers=3,
                num_attention_heads=6,
                num_key_value_heads=2,
                max_position_embeddings=4096,
            )
        raise ValueError(f"Unknown NanoOrchestratorConfig preset '{preset}'. Choose nano_248m, nano_176m, or micro_25m.")

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "NanoOrchestratorConfig":
        tot_layers = int(raw.get("num_hidden_layers", 6))
        enc_l = int(raw.get("num_encoder_layers", max(1, tot_layers // 2)))
        dec_l = int(raw.get("num_decoder_layers", max(1, tot_layers - enc_l)))
        return cls(
            preset=str(raw.get("preset", "micro_25m")),
            architecture_type=str(raw.get("architecture_type", "encoder_decoder")),
            training_precision=str(raw.get("training_precision", "fp32")),
            vocab_size=int(raw.get("vocab_size", 32768)),
            hidden_size=int(raw.get("hidden_size", 384)),
            intermediate_size=int(raw.get("intermediate_size", 1024)),
            num_hidden_layers=tot_layers,
            num_encoder_layers=enc_l,
            num_decoder_layers=dec_l,
            num_attention_heads=int(raw.get("num_attention_heads", 6)),
            num_key_value_heads=int(raw.get("num_key_value_heads", 2)),
            max_position_embeddings=int(raw.get("max_position_embeddings", 4096)),
            rope_theta=float(raw.get("rope_theta", 100000.0)),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", True)),
            attention_dropout=float(raw.get("attention_dropout", 0.0)),
            initializer_range=float(raw.get("initializer_range", 0.02)),
            pad_token_id=int(raw.get("pad_token_id", 0)),
            bos_token_id=int(raw.get("bos_token_id", 1)),
            eos_token_id=int(raw.get("eos_token_id", 2)),
            decoder_start_token_id=int(raw.get("decoder_start_token_id", 14)),
        )

    def to_config_dict(self, torch_dtype_str: str = "float32") -> Dict[str, Any]:
        return {
            **asdict(self),
            "model_type": "slm_nano_orchestrator_enc_dec",
            "architectures": ["NanoOrchestratorEncoderDecoder"],
            "is_encoder_decoder": True,
            "torch_dtype": torch_dtype_str,
        }

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_config_dict(), f, indent=2)


# ---------------------------------------------------------------------------
# Full-Precision (`FP32`) From-Scratch Encoder-Decoder Transformer Backbone
# ---------------------------------------------------------------------------
@dataclass
class NanoSeq2SeqOutput:
    loss: Optional[torch.Tensor]
    logits: torch.Tensor
    encoder_last_hidden_state: torch.Tensor
    hidden_states: Tuple[torch.Tensor, ...]


class _FP32RMSNorm(nn.Module):
    """RMSNorm computed strictly in IEEE `FP32` (`torch.float32`) to prevent variance underflow."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f32 = x.to(torch.float32)
        var = x_f32.pow(2).mean(dim=-1, keepdim=True)
        normed = x_f32 * torch.rsqrt(var + self.eps)
        return (normed * self.weight.to(torch.float32)).to(orig_dtype)


class _RotaryEmbedding(nn.Module):
    """Precomputed `FP32` Rotary Position Embeddings (ONNX-traceable pure tensor slicing)."""

    def __init__(self, head_dim: int, max_seq_len: int = 8192, theta: float = 100000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)  # [max_seq_len, head_dim]
        self.register_buffer("cos_cached", emb.cos().unsqueeze(0).unsqueeze(0), persistent=False)  # [1, 1, L, D]
        self.register_buffer("sin_cached", emb.sin().unsqueeze(0).unsqueeze(0), persistent=False)

    def forward(self, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            self.cos_cached[:, :, :seq_len, :].to(device=device, dtype=torch.float32),
            self.sin_cached[:, :, :seq_len, :].to(device=device, dtype=torch.float32),
        )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    q_f = q.to(torch.float32)
    k_f = k.to(torch.float32)
    q_out = (q_f * cos) + (_rotate_half(q_f) * sin)
    k_out = (k_f * cos) + (_rotate_half(k_f) * sin)
    return q_out.to(q.dtype), k_out.to(k.dtype)


class _GQAAttention(nn.Module):
    """
    Grouped-Query Attention supporting:
      - Bidirectional Encoder Self-Attention (`is_causal=False, is_cross=False`)
      - Causal Decoder Self-Attention (`is_causal=True, is_cross=False`)
      - Decoder-to-Encoder Cross-Attention (`is_causal=False, is_cross=True`)
    All score & softmax accumulations execute in strict `torch.float32`.
    """

    def __init__(self, cfg: NanoOrchestratorConfig, is_causal: bool = False, is_cross: bool = False) -> None:
        super().__init__()
        self.hidden_size = cfg.hidden_size
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.hidden_size // cfg.num_attention_heads
        self.num_kv_groups = max(1, self.num_heads // self.num_kv_heads)
        self.is_causal = is_causal
        self.is_cross = is_cross
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,                      # [B, T_q, H]
        kv_states: Optional[torch.Tensor] = None,         # [B, T_kv, H] (for cross-attention)
        key_padding_mask: Optional[torch.Tensor] = None,  # [B, T_kv] (1=valid, 0=pad)
        rope: Optional[_RotaryEmbedding] = None,
    ) -> torch.Tensor:
        bsz, q_len, _ = hidden_states.shape
        src = kv_states if (self.is_cross and kv_states is not None) else hidden_states
        kv_len = src.shape[1]

        q = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(src).view(bsz, kv_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(src).view(bsz, kv_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if not self.is_cross and rope is not None:
            cos, sin = rope(q_len, hidden_states.device)
            q, k = _apply_rope(q, k, cos, sin)

        if self.num_kv_groups > 1:
            k = k.unsqueeze(2).expand(bsz, self.num_kv_heads, self.num_kv_groups, kv_len, self.head_dim).reshape(
                bsz, self.num_heads, kv_len, self.head_dim
            )
            v = v.unsqueeze(2).expand(bsz, self.num_kv_heads, self.num_kv_groups, kv_len, self.head_dim).reshape(
                bsz, self.num_heads, kv_len, self.head_dim
            )

        # Full-precision FP32 attention scores
        attn_scores = torch.matmul(q.to(torch.float32), k.to(torch.float32).transpose(-2, -1)) * self.scale

        if key_padding_mask is not None:
            # key_padding_mask: [B, T_kv], 1 = keep, 0 = mask
            pad_bias = (1.0 - key_padding_mask.to(torch.float32)).unsqueeze(1).unsqueeze(2) * -1e4
            attn_scores = attn_scores + pad_bias

        if self.is_causal:
            q_idx = torch.arange(q_len, device=hidden_states.device).unsqueeze(1)
            k_idx = torch.arange(kv_len, device=hidden_states.device).unsqueeze(0)
            causal_mask = (k_idx > q_idx).to(torch.float32) * -1e4
            attn_scores = attn_scores + causal_mask.unsqueeze(0).unsqueeze(0)

        attn_probs = F.softmax(attn_scores, dim=-1, dtype=torch.float32).to(v.dtype)
        ctx = torch.matmul(attn_probs, v)  # [B, heads, T_q, head_dim]
        ctx = ctx.transpose(1, 2).contiguous().view(bsz, q_len, self.num_heads * self.head_dim)
        return self.o_proj(ctx)


class _SwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _BidirectionalEncoderLayer(nn.Module):
    """Bidirectional Encoder Layer: Pre-FP32RMSNorm + Bidirectional GQA-RoPE Self-Attention + SwiGLU."""

    def __init__(self, cfg: NanoOrchestratorConfig) -> None:
        super().__init__()
        self.input_layernorm = _FP32RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = _GQAAttention(cfg, is_causal=False, is_cross=False)
        self.post_attention_layernorm = _FP32RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = _SwiGLUMLP(cfg.hidden_size, cfg.intermediate_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        rope: _RotaryEmbedding,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(
            self.input_layernorm(hidden_states),
            key_padding_mask=attention_mask,
            rope=rope,
        )
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states


class _CrossAttendingDecoderLayer(nn.Module):
    """Decoder Layer: Causal GQA-RoPE Self-Attention + Bidirectional Encoder Cross-Attention + SwiGLU."""

    def __init__(self, cfg: NanoOrchestratorConfig) -> None:
        super().__init__()
        self.input_layernorm = _FP32RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = _GQAAttention(cfg, is_causal=True, is_cross=False)
        self.cross_attn_layernorm = _FP32RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.cross_attn = _GQAAttention(cfg, is_causal=False, is_cross=True)
        self.post_attention_layernorm = _FP32RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = _SwiGLUMLP(cfg.hidden_size, cfg.intermediate_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        decoder_attention_mask: Optional[torch.Tensor],
        encoder_attention_mask: Optional[torch.Tensor],
        rope: _RotaryEmbedding,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(
            self.input_layernorm(hidden_states),
            key_padding_mask=decoder_attention_mask,
            rope=rope,
        )
        hidden_states = hidden_states + self.cross_attn(
            self.cross_attn_layernorm(hidden_states),
            kv_states=encoder_hidden_states,
            key_padding_mask=encoder_attention_mask,
            rope=None,
        )
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states


class NanoOrchestratorEncoderDecoder(nn.Module):
    """
    100% From-Scratch Full-Precision (`FP32`) Encoder-Decoder Transformer for Multi-Agent Routing & DAG Planning.
    """

    def __init__(self, cfg: NanoOrchestratorConfig) -> None:
        super().__init__()
        self.config = cfg
        head_dim = cfg.hidden_size // cfg.num_attention_heads
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, padding_idx=cfg.pad_token_id)
        self.rope = _RotaryEmbedding(head_dim=head_dim, max_seq_len=cfg.max_position_embeddings, theta=cfg.rope_theta)

        self.encoder_layers = nn.ModuleList([_BidirectionalEncoderLayer(cfg) for _ in range(cfg.num_encoder_layers)])
        self.encoder_norm = _FP32RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

        self.decoder_layers = nn.ModuleList([_CrossAttendingDecoderLayer(cfg) for _ in range(cfg.num_decoder_layers)])
        self.decoder_norm = _FP32RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self._init_weights_fp32()
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def _init_weights_fp32(self) -> None:
        std = self.config.initializer_range
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.padding_idx is not None:
                    with torch.no_grad():
                        module.weight[module.padding_idx].zero_()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def encode(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if attention_mask is None:
            attention_mask = (input_ids != self.config.pad_token_id).to(torch.long)
        h = self.embed_tokens(input_ids)
        for layer in self.encoder_layers:
            h = layer(h, attention_mask=attention_mask, rope=self.rope)
        return self.encoder_norm(h)

    def decode(
        self,
        decoder_input_ids: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        decoder_attention_mask: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.embed_tokens(decoder_input_ids)
        for layer in self.decoder_layers:
            h = layer(
                h,
                encoder_hidden_states=encoder_hidden_states,
                decoder_attention_mask=decoder_attention_mask,
                encoder_attention_mask=encoder_attention_mask,
                rope=self.rope,
            )
        return self.decoder_norm(h)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        decoder_input_ids: Optional[torch.Tensor] = None,
        decoder_attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        output_hidden_states: bool = False,
        use_cache: bool = False,
    ) -> NanoSeq2SeqOutput:
        if attention_mask is None:
            attention_mask = (input_ids != self.config.pad_token_id).to(torch.long)

        if encoder_hidden_states is None:
            encoder_hidden_states = self.encode(input_ids=input_ids, attention_mask=attention_mask)

        # If caller did not pass explicit `decoder_input_ids` (e.g. legacy single-tensor call),
        # build right-shifted decoder inputs from `labels` or mirror `input_ids`.
        aligned_shift_mode = False
        if decoder_input_ids is None:
            if labels is not None and labels.shape == input_ids.shape:
                decoder_input_ids = input_ids
                decoder_attention_mask = attention_mask
                aligned_shift_mode = True
            elif labels is not None:
                decoder_input_ids = _shift_tokens_right(
                    labels,
                    pad_token_id=self.config.pad_token_id,
                    decoder_start_token_id=self.config.decoder_start_token_id,
                )
            else:
                decoder_input_ids = input_ids[:, : min(16, input_ids.shape[1])]

        if decoder_attention_mask is None:
            decoder_attention_mask = (decoder_input_ids != self.config.pad_token_id).to(torch.long)

        dec_hidden = self.decode(
            decoder_input_ids=decoder_input_ids,
            encoder_hidden_states=encoder_hidden_states,
            decoder_attention_mask=decoder_attention_mask,
            encoder_attention_mask=attention_mask,
        )
        # Full-precision FP32 logits & cross-entropy loss
        logits = self.lm_head(dec_hidden).to(torch.float32)

        loss: Optional[torch.Tensor] = None
        if labels is not None:
            if aligned_shift_mode:
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )
            else:
                loss = F.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    labels.view(-1),
                    ignore_index=-100,
                )

        hidden_tuple = (encoder_hidden_states, dec_hidden) if output_hidden_states else ()
        return NanoSeq2SeqOutput(
            loss=loss,
            logits=logits,
            encoder_last_hidden_state=encoder_hidden_states,
            hidden_states=hidden_tuple,
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        max_new_tokens: int = 360,
        do_sample: bool = False,
        pad_token_id: Optional[int] = None,
        eos_token_id: Optional[int] = None,
        decoder_start_token_id: Optional[int] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """
        Encodes `input_ids` ONCE with the Bidirectional Encoder, then autoregressively generates
        target plan tokens in the Cross-Attending Decoder.
        """
        if attention_mask is None:
            attention_mask = (input_ids != self.config.pad_token_id).to(torch.long)
        enc_h = self.encode(input_ids=input_ids, attention_mask=attention_mask)

        start_id = int(decoder_start_token_id if decoder_start_token_id is not None else self.config.decoder_start_token_id)
        eos_id = int(eos_token_id if eos_token_id is not None else self.config.eos_token_id)
        bsz = input_ids.shape[0]
        dec_ids = torch.full((bsz, 1), start_id, dtype=torch.long, device=input_ids.device)
        finished = torch.zeros(bsz, dtype=torch.bool, device=input_ids.device)

        for _ in range(max_new_tokens):
            dec_h = self.decode(
                decoder_input_ids=dec_ids,
                encoder_hidden_states=enc_h,
                decoder_attention_mask=None,
                encoder_attention_mask=attention_mask,
            )
            next_logits = self.lm_head(dec_h[:, -1:, :]).squeeze(1).to(torch.float32)
            next_tok = torch.argmax(next_logits, dim=-1, keepdim=True)
            dec_ids = torch.cat([dec_ids, next_tok], dim=-1)
            finished = finished | (next_tok.squeeze(-1) == eos_id)
            if bool(finished.all().item()):
                break
        return dec_ids

    def save_pretrained(self, save_directory: str, dtype: torch.dtype = torch.float32) -> None:
        from safetensors.torch import save_file

        os.makedirs(save_directory, exist_ok=True)
        sd: Dict[str, torch.Tensor] = {}
        for k, v in self.state_dict().items():
            if self.config.tie_word_embeddings and k == "lm_head.weight":
                continue
            sd[k] = v.detach().cpu().to(dtype).contiguous()
        dtype_name = "float32" if dtype == torch.float32 else "float16"
        save_file(
            sd,
            os.path.join(save_directory, "model.safetensors"),
            metadata={
                "format": "pt",
                "architecture": "NanoOrchestratorEncoderDecoder",
                "precision": dtype_name,
            },
        )
        with open(os.path.join(save_directory, "config.json"), "w", encoding="utf-8") as f:
            json.dump(self.config.to_config_dict(torch_dtype_str=dtype_name), f, indent=2)
        with open(os.path.join(save_directory, "generation_config.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "bos_token_id": self.config.bos_token_id,
                    "eos_token_id": self.config.eos_token_id,
                    "pad_token_id": self.config.pad_token_id,
                    "decoder_start_token_id": self.config.decoder_start_token_id,
                },
                f,
                indent=2,
            )

    @classmethod
    def from_pretrained(
        cls,
        pretrained_dir: str,
        torch_dtype: torch.dtype = torch.float32,
    ) -> "NanoOrchestratorEncoderDecoder":
        from safetensors.torch import load_file

        cfg_file = os.path.join(pretrained_dir, "nano_orchestrator_config.json")
        if not os.path.isfile(cfg_file):
            cfg_file = os.path.join(pretrained_dir, "config.json")
        with open(cfg_file, "r", encoding="utf-8") as f:
            raw_cfg = json.load(f)
        cfg = NanoOrchestratorConfig.from_dict(raw_cfg)
        model = cls(cfg).to(dtype=torch_dtype)
        st_path = os.path.join(pretrained_dir, "model.safetensors")
        loaded = load_file(st_path, device="cpu")
        sd = model.state_dict()
        for k, v in loaded.items():
            if k in sd and sd[k].shape == v.shape:
                sd[k] = v.to(dtype=torch_dtype)
        if cfg.tie_word_embeddings and "embed_tokens.weight" in sd:
            sd["lm_head.weight"] = sd["embed_tokens.weight"]
        model.load_state_dict(sd, strict=False)
        if cfg.tie_word_embeddings:
            model.lm_head.weight = model.embed_tokens.weight
        model.eval()
        return model


def _shift_tokens_right(input_ids: torch.Tensor, pad_token_id: int, decoder_start_token_id: int) -> torch.Tensor:
    shifted = input_ids.new_zeros(input_ids.shape)
    shifted[:, 1:] = input_ids[:, :-1].clone()
    shifted[:, 0] = decoder_start_token_id
    shifted.masked_fill_(shifted == -100, pad_token_id)
    return shifted


def build_scratch_nano_orchestrator(
    cfg: NanoOrchestratorConfig,
    tokenizer: Any = None,
    dtype: torch.dtype = torch.float32,
) -> NanoOrchestratorEncoderDecoder:
    """
    Instantiates a 100% FROM-SCRATCH (randomly initialized, 0 pretrained weights) Full-Precision (`FP32`)
    Bidirectional Encoder + Cross-Attending Decoder Nano Orchestrator (`NanoOrchestratorEncoderDecoder`).
    """
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    bos_id = int(getattr(tokenizer, "bos_token_id", 1) or 1)
    eos_id = int(getattr(tokenizer, "eos_token_id", 2) or 2)
    think_id = 14
    if tokenizer is not None and hasattr(tokenizer, "convert_tokens_to_ids"):
        tid = tokenizer.convert_tokens_to_ids("<|think|>")
        if isinstance(tid, int) and tid >= 0:
            think_id = tid
    vocab_sz = max(cfg.vocab_size, len(tokenizer) if tokenizer is not None else cfg.vocab_size)

    resolved_cfg = NanoOrchestratorConfig(
        **{
            **asdict(cfg),
            "vocab_size": vocab_sz,
            "pad_token_id": pad_id,
            "bos_token_id": bos_id,
            "eos_token_id": eos_id,
            "decoder_start_token_id": think_id,
        }
    )
    model = NanoOrchestratorEncoderDecoder(resolved_cfg).to(dtype=dtype)
    return model


def build_span_corruption_enc_dec_batch(
    raw_input_ids: torch.Tensor,  # [B, L]
    pad_token_id: int = 0,
    bos_token_id: int = 1,
    eos_token_id: int = 2,
    sentinel_token_id: int = 3,   # `<|unk|>` sentinel
    decoder_start_token_id: int = 14,
    corruption_ratio: float = 0.25,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    T5 / UL2-style Span-Corruption + Prefix-to-Target Denoising Pretraining Collator for Encoder-Decoder!
    Splits & masks spans in `raw_input_ids` so:
      - `enc_ids` (`[B, L_enc]`): Bidirectional context with corrupted span sentinel markers
      - `enc_mask` (`[B, L_enc]`): Non-pad encoder mask
      - `dec_input_ids` (`[B, L_dec]`): Right-shifted target spans + continuation starting with `decoder_start_token_id`
      - `dec_labels` (`[B, L_dec]`): Exact target tokens (`-100` on pad) supervised in Full Precision (`FP32`)
    """
    bsz, seq_len = raw_input_ids.shape
    device = raw_input_ids.device
    split_pt = max(8, int(seq_len * (1.0 - corruption_ratio)))
    mid_span_start = max(2, split_pt // 3)
    mid_span_end = min(split_pt - 2, mid_span_start + max(2, split_pt // 8))

    # Encoder sees prefix with an interior masked span replaced by `sentinel_token_id`, plus trailing context
    enc_part1 = raw_input_ids[:, :mid_span_start]
    sentinel_col = torch.full((bsz, 1), sentinel_token_id, dtype=torch.long, device=device)
    enc_part2 = raw_input_ids[:, mid_span_end:split_pt]
    enc_ids = torch.cat([enc_part1, sentinel_col, enc_part2], dim=1)
    enc_mask = (enc_ids != pad_token_id).to(torch.long)

    # Decoder reconstructs `[sentinel, interior_span, sentinel, suffix_continuation, eos]`
    interior_target = raw_input_ids[:, mid_span_start:mid_span_end]
    suffix_target = raw_input_ids[:, split_pt:]
    eos_col = torch.full((bsz, 1), eos_token_id, dtype=torch.long, device=device)
    dec_labels = torch.cat([sentinel_col, interior_target, sentinel_col, suffix_target, eos_col], dim=1)
    dec_input_ids = _shift_tokens_right(
        dec_labels,
        pad_token_id=pad_token_id,
        decoder_start_token_id=decoder_start_token_id,
    )
    dec_labels = dec_labels.masked_fill(dec_labels == pad_token_id, -100)
    return enc_ids, enc_mask, dec_input_ids, dec_labels


def count_parameters(model: nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    embed = model.get_input_embeddings().weight.numel() if model.get_input_embeddings() is not None else 0
    enc_params = sum(p.numel() for n, p in model.named_parameters() if n.startswith("encoder_"))
    dec_params = sum(p.numel() for n, p in model.named_parameters() if n.startswith("decoder_"))
    return {
        "total": total,
        "trainable": trainable,
        "embedding_params": embed,
        "non_embedding_params": total - embed,
        "encoder_params": enc_params,
        "decoder_params": dec_params,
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
    Builds the Encoder input sequence (`<|bos|><|effort:...|>...<|agents|>...<|prompt|>...`)
    encoded bidirectionally by `NanoOrchestratorEncoderDecoder.encode(...)`.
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
    """Formats the Decoder target completion following `<|think|>\n`."""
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
        start = remainder.find("{")
        end = remainder.rfind("}")
        if start != -1 and end != -1 and end > start:
            raw_json_str = remainder[start : end + 1]

    if not raw_json_str:
        return None, "No JSON `<|plan|>` block found in generation."

    try:
        parsed = json.loads(raw_json_str)
    except Exception:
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
    already_aligned: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Computes Full-Precision (`FP32`) Composite Cross-Entropy + Listwise Contrastive Agent-Margin Loss:
      L_total = L_ce + margin_weight * L_margin

    Supports both:
      - `already_aligned=True` (Encoder-Decoder Seq2Seq where `logits[b, t]` directly predicts `labels[b, t]`)
      - `already_aligned=False` (Causal right-shifted alignment where `logits[b, t]` predicts `labels[b, t+1]`)
    """
    logits_f32 = logits.to(torch.float32)
    if already_aligned:
        pred_logits = logits_f32
        gold_labels = labels
    else:
        pred_logits = logits_f32[..., :-1, :].contiguous()
        gold_labels = labels[..., 1:].contiguous()

    ce_loss = F.cross_entropy(
        pred_logits.view(-1, pred_logits.size(-1)),
        gold_labels.view(-1),
        ignore_index=-100,
    )

    margin_loss = torch.zeros((), device=logits.device, dtype=torch.float32)
    if candidate_Choice_spans:
        log_probs = F.log_softmax(pred_logits, dim=-1)
        penalties: List[torch.Tensor] = []
        seq_len = pred_logits.size(1)
        batch_sz = pred_logits.size(0)
        for item in candidate_Choice_spans:
            b = int(item["batch_idx"])
            pos = int(item["dec_pos"] if (already_aligned and "dec_pos" in item) else item["pos"])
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
    for Stage 5 Quantization-Aware Finetuning (QAT `INT8` / `INT4`, `group_size=128`).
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
        flat = w.to(torch.float32).reshape(-1)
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
        deq = deq.view(orig_shape).to(w.dtype)
        return w + (deq - w).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qw = self._fake_quant_weight(self.weight)
        return F.linear(x, qw, self.bias)


def apply_qat_fake_quant(model: nn.Module, bits: int = 4, group_size: int = 128) -> int:
    """Wraps Encoder & Decoder attention/cross-attention/MLP `nn.Linear` projections with STE fake quantization."""
    replaced = 0
    for _, module in list(model.named_modules()):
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
