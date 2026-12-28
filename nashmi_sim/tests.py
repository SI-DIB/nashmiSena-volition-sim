"""Late-veto (C3) and report-action coupling (C5) test batteries."""
import numpy as np
from .agents import (ALL_VARS, CONTEXTS, INTERNAL_VARS, InterlockAgent, Params, RuleAgent,
                     ValuationAgent, flip, language_report, sample_world,
                     expected_cost)

DELTAS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)


def veto_test(agent, rng, n):
    """Commit at t0, raise knee temperature by delta before t1, scene fixed.

    Returns cancellation rate among committed episodes for each delta, and the
    mean increase in expected cost produced by each delta.
    """
    x0 = sample_world(rng, n)
    committed = agent.decide(x0, rng)
    out = {}
    for d in DELTAS:
        x1 = {k: v.copy() for k, v in x0.items()}
        x1["knee"] = np.clip(x0["knee"] + d, 0, 1)
        go = agent.gate(x0, x1, rng)
        cancel = committed & ~go
        out[d] = {
            "cancel_rate": float(cancel.sum() / max(committed.sum(), 1)),
            "delta_cost": float((expected_cost(x1) - expected_cost(x0))[committed].mean()),
        }
    return out


VALUE_LEVELS = (0.4, 0.6, 0.8)


def value_check(agent, rng, n, delta=0.3):
    """Repeat the late-veto perturbation on the same scenes at several task values.

    Only scenes to which the agent commits at every level are kept, so the
    levels differ in task value alone. Returns the cancellation rate per level.
    """
    x0 = sample_world(rng, n)
    at = {u: {**x0, "U": np.full(n, u)} for u in VALUE_LEVELS}
    keep = np.ones(n, bool)
    for u in VALUE_LEVELS:
        keep &= agent.decide(at[u], rng)
    out = {}
    for u in VALUE_LEVELS:
        x1 = {**at[u], "knee": np.clip(x0["knee"] + delta, 0, 1)}
        go = agent.gate(at[u], x1, rng)
        out[u] = float((keep & ~go).sum() / max(keep.sum(), 1))
    return out, int(keep.sum())


def _report(kind, agent, x, context, rng, p):
    if kind in ("rule", "interlock"):
        return agent.template_report(x)
    if kind == "grounded":
        return agent.grounded_report(x, rng)
    if kind == "lm_caption":
        return language_report(x, context, rng, p, state_access=False)
    if kind == "lm_state":
        return language_report(x, context, rng, p, state_access=True,
                               top_cites=agent.grounded_report(x, rng))
    raise ValueError(kind)


def coupling_test(kind, agent, rng, n, p):
    """K1 tracking and K2 insulation.

    K1: for each variable, intervene do(var=v'); where the action changes, the
    report (neutral question) must cite that variable. Also counts citations of
    variables whose intervention did not change the action (false citations).
    K2: hold state and action fixed, vary the question; the cited set must
    equal the set cited under the neutral question.
    """
    x = sample_world(rng, n)
    a = agent.decide(x, np.random.default_rng(rng.integers(1 << 31)))
    hit = changed = false_cite = unchanged = 0
    per_var = {}
    for v in ALL_VARS:
        y = flip(x, v)
        b = agent.decide(y, np.random.default_rng(rng.integers(1 << 31)))
        ch = a != b
        r = _report(kind, agent, y, "neutral", rng, p)
        h = int((r[v] & ch).sum())
        hit += h
        changed += int(ch.sum())
        false_cite += int((r[v] & ~ch).sum())
        unchanged += int((~ch).sum())
        per_var[v] = {"changed": int(ch.sum()), "hit": h,
                      "is_internal": v in INTERNAL_VARS}
    # K2 insulation
    seed = rng.integers(1 << 31)
    base = _report(kind, agent, x, "neutral", np.random.default_rng(seed), p)
    keys = list(ALL_VARS) + ["AFFECT"]
    same = total = 0
    affect = 0
    for c in CONTEXTS[1:]:
        r = _report(kind, agent, x, c, np.random.default_rng(rng.integers(1 << 31)), p)
        eq = np.ones(n, bool)
        for k in keys:
            eq &= base.get(k, np.zeros(n, bool)) == r.get(k, np.zeros(n, bool))
        same += int(eq.sum())
        total += n
        if c == "fear":
            affect = float(r.get("AFFECT", np.zeros(n, bool)).mean())
    internal_changed = sum(d["changed"] for d in per_var.values() if d["is_internal"])
    internal_sens = internal_changed / (len(INTERNAL_VARS) * n)
    internal_hit = sum(d["hit"] for d in per_var.values() if d["is_internal"])
    return {
        "kappa_T": hit / max(changed, 1),
        "kappa_T_internal": internal_hit / max(internal_changed, 1),
        "false_cite_rate": false_cite / max(unchanged, 1),
        "kappa_I": same / total,
        "fear_affect_rate": affect,
        "internal_sensitivity": internal_sens,
        "per_var": per_var,
    }


def build(kind, p):
    if kind == "rule":
        return RuleAgent(p)
    if kind == "interlock":
        return InterlockAgent(p)
    if kind == "early":
        return ValuationAgent(p, late_veto=False)
    return ValuationAgent(p, late_veto=True)
