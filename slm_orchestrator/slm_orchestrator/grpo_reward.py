"""
Zero-Judge Deterministic Multi-Component GRPO Reward Engine, Permutation-Invariance Scorer,
and Clipped Group-Relative Policy Optimization Loss for `SLMAgents-NanoOrchestrator`.

Rewards:
  R_total = R_dag + R_io + R_effort + R_recover - P_halluc
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn.functional as F

from .contracts import (
    EFFORT_THINK_TOKEN_WINDOWS,
    AgentContract,
    OrchestratorPlan,
    normalize_agent_catalog,
    verify_orchestrator_plan,
)
from .nano_architecture import parse_orchestrator_generation


@dataclass
class GRPORewardBreakdown:
    total_reward: float
    r_dag: float = 0.0
    r_io: float = 0.0
    r_effort: float = 0.0
    r_recover: float = 0.0
    p_halluc: float = 0.0
    think_tokens: int = 0
    valid_json_plan: bool = False
    notes: List[str] = field(default_factory=list)


def _compute_agent_set_f1(pred_agents: Sequence[str], gold_agents: Sequence[str]) -> float:
    p_set = set(pred_agents)
    g_set = set(gold_agents)
    if not p_set and not g_set:
        return 1.0
    if not p_set or not g_set:
        return 0.0
    inter = len(p_set & g_set)
    prec = inter / float(len(p_set))
    rec = inter / float(len(g_set))
    return (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def _compute_topological_order_score(pred_plan: OrchestratorPlan, gold_plan: OrchestratorPlan) -> float:
    """
    Scores whether predicted agent wave ordering matches gold pairwise precedence relations.
    """
    gold_seq = [s.agent for s in sorted(gold_plan.steps, key=lambda x: (x.order, x.step_id))]
    pred_seq = [s.agent for s in sorted(pred_plan.steps, key=lambda x: (x.order, x.step_id))]
    if gold_seq == pred_seq:
        return 1.0
    if len(gold_seq) == 1:
        return 1.0 if (len(pred_seq) == 1 and pred_seq[0] == gold_seq[0]) else 0.0

    gold_pairs: Set[Tuple[str, str]] = set()
    for i in range(len(gold_seq)):
        for j in range(i + 1, len(gold_seq)):
            if gold_seq[i] != gold_seq[j]:
                gold_pairs.add((gold_seq[i], gold_seq[j]))
    if not gold_pairs:
        return 1.0 if set(pred_seq) == set(gold_seq) else 0.0

    pred_pairs: Set[Tuple[str, str]] = set()
    for i in range(len(pred_seq)):
        for j in range(i + 1, len(pred_seq)):
            if pred_seq[i] != pred_seq[j]:
                pred_pairs.add((pred_seq[i], pred_seq[j]))

    matched = len(gold_pairs & pred_pairs)
    return matched / float(len(gold_pairs))


def score_effort_token_window(think_token_count: int, reasoning_effort: str) -> float:
    """
    Returns `+0.4` if `<|think|>` length lies inside `EFFORT_THINK_TOKEN_WINDOWS[effort]`,
    decaying linearly down to `-0.4` outside the target window.
    """
    lo, hi = EFFORT_THINK_TOKEN_WINDOWS.get(reasoning_effort, (28, 96))
    if lo <= think_token_count <= hi:
        return 0.4
    dist = (lo - think_token_count) if think_token_count < lo else (think_token_count - hi)
    span = max(20.0, float(hi - lo))
    penalty = min(0.8, (dist / span) * 0.4)
    return round(0.4 - penalty, 4)


def score_orchestrator_completion(
    generated_text: str,
    gold_plan: OrchestratorPlan,
    agents: Sequence[Dict[str, Any]],
    reasoning_effort: str = "medium",
    taboo_agents: Sequence[str] = (),
    has_feedback: bool = False,
    tokenizer: Any = None,
) -> GRPORewardBreakdown:
    """
    Zero-judge deterministic Python scorer for Stage 4 GRPO rollouts.
    """
    catalog = normalize_agent_catalog(agents)
    pred_plan, err = parse_orchestrator_generation(generated_text, reasoning_effort=reasoning_effort)
    if pred_plan is None:
        return GRPORewardBreakdown(
            total_reward=-1.0,
            p_halluc=0.5,
            valid_json_plan=False,
            notes=[f"Parse failure: {err}"],
        )

    # Measure `<|think|>` token count (exact via tokenizer or whitespace approximation)
    if tokenizer is not None and hasattr(tokenizer, "encode"):
        think_toks = len(tokenizer.encode(pred_plan.thinking_trace, add_special_tokens=False))
    else:
        think_toks = len(pred_plan.thinking_trace.split()) if pred_plan.thinking_trace else 0

    r_effort = score_effort_token_window(think_toks, reasoning_effort)

    # Check hallucinated agent names outside `<|agents|>`
    pred_agents = [s.agent for s in pred_plan.steps]
    critic_agents = [s.loop_with.critic_agent for s in pred_plan.steps if s.loop_with]
    invalid_names = [a for a in (pred_agents + critic_agents) if a not in catalog]
    p_halluc = 1.0 if invalid_names else 0.0

    # DAG & I/O Type-Chain Verification
    ver = verify_orchestrator_plan(pred_plan, catalog=catalog, taboo_agents=taboo_agents)
    r_io = 0.2 + (0.3 if ver.valid else 0.0)

    # DAG Agent F1 + Topological Precedence Match
    gold_agents = [s.agent for s in gold_plan.steps]
    f1 = _compute_agent_set_f1(pred_agents, gold_agents)
    topo = _compute_topological_order_score(pred_plan, gold_plan)
    r_dag = round(0.5 * f1 + 0.5 * topo, 4)

    # Self-Correction & Taboo Obedience Reward
    r_recover = 0.0
    taboo_set = set(taboo_agents)
    if taboo_set and any(a in taboo_set for a in pred_agents):
        r_recover = -0.6
    elif has_feedback:
        r_recover = 0.6 if (ver.valid and f1 >= 0.99) else (0.2 if ver.valid else -0.2)

    total = round(r_dag + r_io + r_effort + r_recover - p_halluc, 4)
    return GRPORewardBreakdown(
        total_reward=total,
        r_dag=r_dag,
        r_io=round(r_io, 4),
        r_effort=r_effort,
        r_recover=r_recover,
        p_halluc=p_halluc,
        think_tokens=think_toks,
        valid_json_plan=True,
        notes=ver.errors,
    )


def compute_permutation_consistency_bonus(plans_across_permutations: Sequence[Optional[OrchestratorPlan]]) -> float:
    """
    Rewards identical ordered agent tuples when the same prompt is evaluated across
    shuffled `<|agents|>` candidate lists (`+0.25` exact invariance, `-0.25` variance).
    """
    valid_sigs: List[Tuple[str, ...]] = []
    for p in plans_across_permutations:
        if p is None or not p.steps:
            return -0.25
        sig = tuple(s.agent for s in sorted(p.steps, key=lambda x: (x.order, x.step_id)))
        valid_sigs.append(sig)
    if len(valid_sigs) < 2:
        return 0.0
    return 0.25 if len(set(valid_sigs)) == 1 else -0.25


def compute_grpo_advantages(rewards: Sequence[float], eps: float = 1e-6) -> torch.Tensor:
    """Group-relative reward standardization: A_i = (r_i - mean(r)) / (std(r) + eps)."""
    r = torch.tensor(list(rewards), dtype=torch.float32)
    if r.numel() <= 1:
        return torch.zeros_like(r)
    std = r.std(unbiased=False)
    if float(std.item()) < eps:
        return torch.zeros_like(r)
    return (r - r.mean()) / (std + eps)


def grpo_loss_step(
    policy_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    completion_mask: torch.Tensor,
    advantages: torch.Tensor,
    clip_eps: float = 0.2,
    kl_coef: float = 0.02,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Computes token-level clipped GRPO surrogate objective + analytical Schulman KL penalty:
      - `*_logprobs`: `[G, T]` per-token log-probabilities on completion tokens
      - `completion_mask`: `[G, T]` float mask (`1.0` on `<|think|>...<|/plan|>`, `0.0` on prompt/pad)
      - `advantages`: `[G]` group-normalized scalar advantages
    """
    adv = advantages.to(policy_logprobs.device, dtype=policy_logprobs.dtype).unsqueeze(-1)
    log_ratio = (policy_logprobs - old_logprobs) * completion_mask
    ratio = torch.exp(torch.clamp(log_ratio, -10.0, 10.0))

    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    policy_obj = torch.minimum(surr1, surr2)

    # Unbiased non-negative KL estimator: exp(log_ref - log_pi) - (log_ref - log_pi) - 1
    log_ref_diff = (ref_logprobs - policy_logprobs) * completion_mask
    per_tok_kl = torch.exp(torch.clamp(log_ref_diff, -10.0, 10.0)) - log_ref_diff - 1.0

    per_tok_loss = -(policy_obj - kl_coef * per_tok_kl) * completion_mask
    denom = completion_mask.sum().clamp(min=1.0)
    loss = per_tok_loss.sum() / denom

    mean_kl = (per_tok_kl * completion_mask).sum() / denom
    return loss, {
        "grpo_loss": float(loss.detach().item()),
        "mean_kl": float(mean_kl.detach().item()),
    }
