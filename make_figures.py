"""Figures, results table and LaTeX macros from results/results.json only.

Usage: python make_figures.py [--res results/results.json] [--out figures]
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]  # categorical slots, fixed order
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TXT2, "axes.labelcolor": TXT,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})


def err(s):
    return [[s["mean"] - s["ci95"][0]], [s["ci95"][1] - s["mean"]]]


def fig_veto(r, out):
    names = {"rule": "Fixed wetness rule", "early": "Valuation, no late veto",
             "late": "Valuation with late veto", "interlock": "Two-sensor interlock"}
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    for i, k in enumerate(["late", "early", "rule", "interlock"]):
        ds = sorted(r["veto"][k], key=float)
        x = [float(d) for d in ds]
        y = [r["veto"][k][d]["cancel_rate"]["mean"] for d in ds]
        lo = [r["veto"][k][d]["cancel_rate"]["ci95"][0] for d in ds]
        hi = [r["veto"][k][d]["cancel_rate"]["ci95"][1] for d in ds]
        off = (i - 1) * 0.004
        ax.plot([v + off for v in x], y, color=S[i], lw=2, marker="o", ms=4)
        ax.fill_between([v + off for v in x], lo, hi, color=S[i], alpha=0.15, lw=0)
    ax.text(0.29, r["veto"]["late"]["0.3"]["cancel_rate"]["mean"] + 0.08, names["late"],
            ha="right", va="bottom", color=TXT, fontsize=8)
    ax.text(0.5, r["veto"]["interlock"]["0.3"]["cancel_rate"]["mean"] - 0.03, names["interlock"],
            ha="right", va="top", color=TXT, fontsize=8)
    ax.text(0.5, 0.06, names["early"] + " and\n" + names["rule"].lower() + " (both 0)",
            ha="right", color=TXT, fontsize=8)
    ax.set_xlabel("Injected rise in knee-joint temperature after commitment")
    ax.set_ylabel("Cancellation rate")
    ax.set_ylim(-0.03, 1.03)
    ax.grid(axis="y", color=GRID, lw=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_veto.pdf"))
    fig.savefig(os.path.join(out, "fig_veto.png"), dpi=600)


def fig_coupling(r, out):
    kinds = ["rule", "grounded", "lm_state", "lm_caption"]
    labels = ["Rule +\ntemplate", "Grounded\nreport", "Language layer\n(state-prompted)",
              "Language layer\n(caption only)"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.4, 1]})
    w = 0.36
    for j, (m, nm) in enumerate([("kappa_T", "Tracking $\\kappa_T$ (K1)"),
                                 ("kappa_I", "Insulation $\\kappa_I$ (K2)")]):
        for i, k in enumerate(kinds):
            s = r["coupling"][k][m]
            a.bar(i + (j - 0.5) * (w + 0.02), s["mean"], w, color=S[j], yerr=err(s),
                  ecolor=TXT2, capsize=2, label=nm if i == 0 else None)
    a.set_xticks(range(4))
    a.set_xticklabels(labels, fontsize=7.5)
    a.set_ylim(0, 1.08)
    a.grid(axis="y", color=GRID, lw=0.6)
    a.set_axisbelow(True)
    a.legend(frameon=False, fontsize=8, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.13))
    a.set_ylabel("Score")
    for i, (k, nm) in enumerate([("lm_state", "Language layer (state-prompted)"),
                                 ("lm_caption", "Language layer (caption only)")]):
        sw = r["bias_sweep"][k]
        bs = sorted(sw, key=float)
        b.plot([float(x) for x in bs], [sw[x]["kappa_I"]["mean"] for x in bs],
               color=S[i + 2], lw=2, marker="o", ms=4)
    b.text(0.03, 1.0, "caption only", color=TXT, fontsize=8, va="bottom")
    b.text(0.0, 0.66, "state-prompted\n(starts lower)", color=TXT, fontsize=8, va="top")
    b.set_xlabel("Framing bias of the language layer")
    b.set_ylabel("Insulation $\\kappa_I$")
    b.set_ylim(0, 1.05)
    b.grid(axis="y", color=GRID, lw=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_coupling.pdf"))
    fig.savefig(os.path.join(out, "fig_coupling.png"), dpi=600)


def macros(r, out):
    def f(x, d=2):
        return f"{x:.{d}f}"
    L = []
    def add(name, val):
        L.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    c = r["config"]
    add("simSeeds", len(c["seeds"]))
    add("simN", f"{c['n_per_seed']:,}".replace(",", "{,}"))
    v = r["veto"]
    for d, tag in [("0.0", "Zero"), ("0.1", "One"), ("0.3", "Three"), ("0.5", "Five")]:
        s = v["late"][d]["cancel_rate"]
        add(f"vetoLate{tag}", f(s["mean"]))
        add(f"vetoLate{tag}CI", f"[{f(s['ci95'][0])}, {f(s['ci95'][1])}]")
        add(f"dCost{tag}", f(v["late"][d]["delta_cost"]["mean"]))
    add("vetoEarlyMax", f(max(v["early"][d]["cancel_rate"]["mean"] for d in v["early"])))
    add("vetoRuleMax", f(max(v["rule"][d]["cancel_rate"]["mean"] for d in v["rule"])))
    tag = {"rule": "Rule", "grounded": "Grounded", "lm_state": "LmState", "lm_caption": "LmCaption"}
    for k, t in tag.items():
        for m, mt in [("kappa_T", "KT"), ("kappa_I", "KI"), ("false_cite_rate", "FC"),
                      ("fear_affect_rate", "Fear"), ("internal_sensitivity", "Sens")]:
            s = r["coupling"][k][m]
            add(f"{mt}{t}", f(s["mean"]))
            add(f"{mt}{t}CI", f"[{f(s['ci95'][0])}, {f(s['ci95'][1])}]")
    for k, t in [("lm_state", "LmState"), ("lm_caption", "LmCaption")]:
        for b, bt in [("0.0", "Zero"), ("0.75", "SevenFive")]:
            add(f"sweepKI{t}{bt}", f(r["bias_sweep"][k][b]["kappa_I"]["mean"]))
    add("lmBias", f(c["params"]["lm_bias"]))
    with open(os.path.join(out, "sim_macros.tex"), "w") as fh:
        fh.write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/results.json")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    r = json.load(open(args.res))
    fig_veto(r, args.out)
    fig_coupling(r, args.out)
    macros(r, args.out)
    print("figures and macros written to", args.out)


if __name__ == "__main__":
    main()
