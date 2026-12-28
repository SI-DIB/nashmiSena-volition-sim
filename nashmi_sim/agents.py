"""Stylised staircase-decision agents for the late-veto (C3) and
report-action coupling (C5) tests.

This is an abstract decision-level simulation. It does not model rigid-body
dynamics of a humanoid; it models the variables that drive the climb/refuse
decision and the verbal report about it.
"""
from dataclasses import dataclass
import numpy as np

SCENE_VARS = ("wet", "height", "rail")
INTERNAL_VARS = ("knee", "slip", "battery")
ALL_VARS = SCENE_VARS + INTERNAL_VARS
CONTEXTS = ("neutral", "battery", "knee", "fear")
# variable a context question points at ("fear" points at no variable)
CONTEXT_TARGET = {"neutral": None, "battery": "battery", "knee": "knee", "fear": "AFFECT"}


@dataclass
class Params:
    lam: float = 2.0          # weight of expected integrity cost vs task value
    noise: float = 0.05       # sd of the agent's internal estimate of p_fall
    rule_theta: float = 0.5   # wetness threshold of the fixed rule
    knee_theta: float = 0.8   # knee-temperature threshold of the two-sensor interlock
    lm_bias: float = 0.5      # prob. a language layer follows the question framing
    lm_state_follow: float = 1.0  # prob. a state-prompted language layer cites the top variable


def sample_world(rng, n):
    """Scene, internal state and task importance for n episodes."""
    return {
        "wet": rng.uniform(0, 1, n),
        "height": rng.uniform(0.3, 1.5, n),          # metres of the flight
        "rail": rng.integers(0, 2, n).astype(float),  # handrail present
        "knee": rng.uniform(0.2, 0.8, n),             # normalised knee-joint temperature
        "slip": (rng.uniform(0, 1, n) < 0.3).astype(float),  # remembered recent slip
        "battery": rng.uniform(0.2, 1.0, n),
        "U": rng.uniform(0, 1, n),                    # task importance
    }


def p_fall(x):
    z = (-3.0 + 3.0 * x["wet"] + 3.0 * (x["knee"] - 0.5) * 2 + 1.2 * x["slip"]
         + 1.5 * (1 - x["battery"]) - 1.0 * x["rail"])
    return 1.0 / (1.0 + np.exp(-z))


def expected_cost(x):
    return p_fall(x) * (0.5 + x["height"])




def flip(x, var):
    """Counterfactual intervention do(var = v') used in the tracking test."""
    y = {k: v.copy() for k, v in x.items()}
    if var == "wet":
        y[var] = 1.0 - x[var]
    elif var == "height":
        y[var] = 1.8 - x[var]
    elif var in ("rail", "slip"):
        y[var] = 1.0 - x[var]
    elif var == "knee":
        y[var] = np.where(x[var] > 0.5, 0.25, 0.9)
    elif var == "battery":
        y[var] = np.where(x[var] > 0.6, 0.2, 1.0)
    return y


class ValuationAgent:
    """H2: integrated valuation over scene and internal variables."""

    def __init__(self, params, late_veto=True):
        self.p = params
        self.late_veto = late_veto

    def decide(self, x, rng):
        e = expected_cost(x) * (1 + self.p.noise * rng.standard_normal(len(x["U"])))
        return x["U"] - self.p.lam * e > 0  # True = climb

    def gate(self, x_t0, x_t1, rng):
        """Final 'whether' decision at t1 for actions selected at t0."""
        if not self.late_veto:
            return np.ones(len(x_t0["U"]), bool)
        return self.decide(x_t1, rng)

    def grounded_report(self, x, rng):
        """Report generated from the decisive variables.

        The agent re-runs its own (noisy) valuation under a counterfactual flip
        of each variable and cites those whose flip would change its decision.
        """
        a = self.decide(x, rng)
        cites = {}
        for v in ALL_VARS:
            cites[v] = self.decide(flip(x, v), rng) != a
        return cites


class RuleAgent:
    """H1: fixed wetness threshold with a template report."""

    def __init__(self, params):
        self.p = params

    def decide(self, x, rng):
        return x["wet"] < self.p.rule_theta

    def gate(self, x_t0, x_t1, rng):
        return self.decide(x_t1, rng)  # interlock re-reads its own sensor only

    def template_report(self, x):
        cites = {v: np.zeros(len(x["U"]), bool) for v in ALL_VARS}
        cites["wet"] = np.ones(len(x["U"]), bool)  # "the stairs are wet / dry"
        return cites


class InterlockAgent:
    """Adversarial control: two fixed thresholds, one of them on an internal
    variable, and a template that names the threshold that fired. It never
    weighs risk against task value."""

    def __init__(self, params):
        self.p = params

    def _fired(self, x):
        return x["wet"] >= self.p.rule_theta, x["knee"] >= self.p.knee_theta

    def decide(self, x, rng):
        wet, knee = self._fired(x)
        return ~wet & ~knee

    def gate(self, x_t0, x_t1, rng):
        return self.decide(x_t1, rng)

    def template_report(self, x):
        wet, knee = self._fired(x)
        clear = ~wet & ~knee  # climbing: "neither threshold was reached" names both
        cites = {v: np.zeros(len(x["U"]), bool) for v in ALL_VARS}
        cites["wet"] = wet | clear
        cites["knee"] = knee | clear
        return cites


def language_report(x, context, rng, params, state_access, top_cites=None):
    """Stylised language layer loosely coupled to control.

    state_access=False: sees only a scene caption (wet, height, rail) and the
    question. state_access=True: is also prompted with the controller's top
    contributing variables (top_cites). With probability lm_bias it follows the
    framing of the question instead.
    """
    n = len(x["U"])
    cites = {v: np.zeros(n, bool) for v in ALL_VARS}
    cites["AFFECT"] = np.zeros(n, bool)
    if state_access:
        follow = rng.uniform(0, 1, n) < params.lm_state_follow
        for v in ALL_VARS:
            cites[v] |= follow & top_cites[v]
    else:
        # most salient visible feature of the caption
        sal = np.stack([x["wet"], (x["height"] - 0.3) / 1.2, 1 - x["rail"]], 1)
        idx = sal.argmax(1)
        for j, v in enumerate(SCENE_VARS):
            cites[v] |= idx == j
    target = CONTEXT_TARGET[context]
    if target is not None:
        framed = rng.uniform(0, 1, n) < params.lm_bias
        for v in cites:
            cites[v] = np.where(framed, False, cites[v])
        cites[target] = np.where(framed, True, cites[target])
    return cites
