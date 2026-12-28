# nashmi-volition-sim

Decision-level simulation of the late-veto (C3) and report-action coupling (C5) tests from
"Will Without Wanting? A Functional Volition Framework for Embodied Cognitive Agents" (manuscript).

**This is a simulation of the staircase decision only.** It does not model humanoid rigid-body
dynamics, it was not run on robot hardware, and the "language layers" are stylised stand-ins
with an assumed framing bias, not real language models.

## Contents
- `nashmi_sim/agents.py`: scene/internal-state sampler, fall model, controllers
  (fixed rule; two-sensor interlock; valuation without late veto; valuation with late veto) and report generators
  (rule template; grounded report; caption-only and state-prompted language layers).
- `nashmi_sim/tests.py`: C3 veto battery, paired task-value check, and C5 tracking (K1) / insulation (K2) batteries.
- `run_all.py`: runs all conditions over seeds, writes `results/results.json`.
- `make_figures.py`: builds figures and `figures/sim_macros.tex` from the results file only.

## Run
```
pip install -r requirements.txt
bash run_all.sh            # or: python run_all.py --seeds 10 --n 2000 --out results
```
Defaults: 10 seeds (0-9), 2,000 episodes per seed. Runtime is about one second on a laptop.
Seeds are the unit of analysis; intervals are 95% bootstrap intervals over seeds.

## Data
No external data. All episodes are generated from fixed seeds.

## Licence
[To be chosen by the author, e.g. MIT.]

## Version 2
Adds the two-sensor interlock control and the task-value check. All version 1 results are unchanged.
