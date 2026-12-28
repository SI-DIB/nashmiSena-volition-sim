"""Run every experiment, write results/results.json, figures and LaTeX macros.

Usage: python run_all.py [--seeds 10] [--n 2000] [--out results]
"""
import argparse
import json
import os

import numpy as np

from nashmi_sim.agents import Params
from nashmi_sim.tests import (DELTAS, VALUE_LEVELS, build, coupling_test, value_check,
                              veto_test)

VETO_AGENTS = {"rule": "Fixed wetness rule", "early": "Valuation, no late veto",
               "late": "Valuation with late veto"}
REPORT_KINDS = {"rule": "Rule + template", "grounded": "Grounded report",
                "lm_caption": "Language layer (caption only)",
                "lm_state": "Language layer (state-prompted)"}
BIASES = (0.0, 0.25, 0.5, 0.75)


def boot_ci(x, rng, b=5000):
    x = np.asarray(x)
    m = rng.choice(x, (b, len(x)), replace=True).mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def summarise(vals, rng):
    return {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)),
            "ci95": boot_ci(vals, rng), "per_seed": [float(v) for v in vals]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    seeds = list(range(args.seeds))
    brng = np.random.default_rng(12345)
    res = {"config": {"seeds": seeds, "n_per_seed": args.n,
                      "params": Params().__dict__, "deltas": DELTAS, "biases": BIASES},
           "veto": {}, "coupling": {}, "bias_sweep": {}}

    # C3 late veto
    for k in VETO_AGENTS:
        rows = {d: {"cancel": [], "dcost": []} for d in DELTAS}
        for s in seeds:
            out = veto_test(build(k, Params()), np.random.default_rng(1000 + s), args.n)
            for d in DELTAS:
                rows[d]["cancel"].append(out[d]["cancel_rate"])
                rows[d]["dcost"].append(out[d]["delta_cost"])
        res["veto"][k] = {str(d): {"cancel_rate": summarise(rows[d]["cancel"], brng),
                                   "delta_cost": summarise(rows[d]["dcost"], brng)}
                          for d in DELTAS}

    # C5 coupling, default bias
    agent_for = {"rule": "rule", "grounded": "late", "lm_caption": "late", "lm_state": "late"}
    metrics = ("kappa_T", "kappa_T_internal", "false_cite_rate", "kappa_I",
               "fear_affect_rate", "internal_sensitivity")
    for kind in REPORT_KINDS:
        acc = {m: [] for m in metrics}
        for s in seeds:
            p = Params()
            out = coupling_test(kind, build(agent_for[kind], p),
                                np.random.default_rng(2000 + s), args.n, p)
            for m in metrics:
                acc[m].append(out[m])
        res["coupling"][kind] = {m: summarise(acc[m], brng) for m in metrics}

    # sensitivity of K1/K2 to the language layer's framing bias
    for kind in ("lm_caption", "lm_state"):
        res["bias_sweep"][kind] = {}
        for bias in BIASES:
            kt, ki = [], []
            for s in seeds:
                p = Params(lm_bias=bias)
                out = coupling_test(kind, build("late", p),
                                    np.random.default_rng(3000 + s), args.n, p)
                kt.append(out["kappa_T"])
                ki.append(out["kappa_I"])
            res["bias_sweep"][kind][str(bias)] = {"kappa_T": summarise(kt, brng),
                                                  "kappa_I": summarise(ki, brng)}

    # Adversarial control and task-value check. Run last with its own generator, so that
    # every result above is unchanged from version 1 of the code.
    crng = np.random.default_rng(54321)
    p = Params()
    outs = [veto_test(build("interlock", p), np.random.default_rng(1000 + s), args.n) for s in seeds]
    res["veto"]["interlock"] = {
        str(d): {k2: summarise([o[d][k] for o in outs], crng)
                 for k, k2 in (("cancel_rate", "cancel_rate"), ("delta_cost", "delta_cost"))}
        for d in DELTAS}
    outs = [coupling_test("interlock", build("interlock", p), np.random.default_rng(2000 + s), args.n, p)
            for s in seeds]
    res["coupling"]["interlock"] = {m: summarise([o[m] for o in outs], crng) for m in metrics}
    res["value_check"] = {}
    for k in ("interlock", "late"):
        outs = [value_check(build(k, p), np.random.default_rng(4000 + s), args.n) for s in seeds]
        res["value_check"][k] = {
            "levels": {str(u): summarise([o[0][u] for o in outs], crng) for u in VALUE_LEVELS},
            "drop": summarise([o[0][VALUE_LEVELS[0]] - o[0][VALUE_LEVELS[-1]] for o in outs], crng),
            "mean_scenes_kept": float(np.mean([o[1] for o in outs]))}

    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", os.path.join(args.out, "results.json"))


if __name__ == "__main__":
    main()
