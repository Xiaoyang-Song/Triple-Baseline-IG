"""Write report/toy_opt_numbers.tex (macros) from results/stage2_summary.json and stage2_traj.json."""
import json
import numpy as np

S = json.load(open("results/stage2_summary.json"))
TJ = json.load(open("results/stage2_traj.json"))
RL = S["RL + knowledge state (mean of 3 seeds)"]
NK = S["RL without knowledge state (mean of 3 seeds)"]
G = S["greedy over all knowledge"]
fixed_ev = np.mean([S[f"fixed {k}"]["evals"] for k in ["N", "O", "C 0.5"]])
use = S["_rl_action_share"]
# share of knowledge (non-GD) steps per reference, over all situations (weighted equally)
tot = {k: np.mean([use[s][k] for s in use]) for k in ["N", "O", "C 0.05", "C 0.2", "C 0.5"]}
kn = sum(tot.values())
b = S["_bootstrap_success_RL_minus"]
fmt = lambda c: f"${c[0]:+.2f}$ [{c[1]:.2f}, {c[2]:.2f}]"
M = {
    "RLsucc": f"{RL['success']:.2f}", "RLrange": f"{RL['success_range'][0]:.2f}--{RL['success_range'][1]:.2f}",
    "RLcost": f"{RL['cost_ratio']:.2f}", "RLevals": f"{RL['evals']:.0f}",
    "RLuseN": f"{tot['N'] / kn:.0%}".replace("%", "\\%"), "RLuseO": f"{tot['O'] / kn:.0%}".replace("%", "\\%"),
    "RLuseC": f"{(tot['C 0.05'] + tot['C 0.2'] + tot['C 0.5']) / kn:.0%}".replace("%", "\\%"),
    "FixedEvals": f"{fixed_ev:.0f}", "GreedyEvals": f"{G['evals']:.0f}", "GreedySucc": f"{G['success']:.2f}",
    "GreedyRatio": f"{G['evals'] / RL['evals']:.0f}", "RandSucc": f"{S['random selection']['success']:.2f}",
    "NoKSsucc": f"{NK['success']:.2f}", "NoKSdiff": fmt(b["RL without knowledge state"]),
    "TreeFid": f"{S['_tree']['fidelity']:.0%}".replace("%", "\\%"),
    "TreeSucc": f"{S['distilled tree (depth 3)']['success']:.2f}",
    "DataFirstSucc": f"{S['data-first rule']['success']:.2f}",
    "ExpertSucc": f"{S['expert rule']['success']:.2f}",
}
with open("../../report/toy_opt_numbers.tex", "w") as fh:
    for k, v in M.items():
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(json.dumps(M, indent=1))

# ------------------------------------------------------------------ per-situation results table (report/toy_opt_table_rl.tex)
from common import FAMILIES
B = S["_bootstrap_success_RL_minus"]
ROWS = [("stage1 GD", "gradient descent", "stage1 GD"), ("stage1 Adam", "Adam", "stage1 Adam"),
        ("stage1 copy good", "copy cheapest good part", "stage1 copy good"),
        ("fixed N", r"always \N", "fixed N"), ("fixed O", r"always \Ofam", "fixed O"),
        ("fixed C 0.5", r"always \C(0.5)", "fixed C 0.5"), ("random selection", "random selection", "random selection"),
        ("data-first rule", r"data-first rule (\Ofam, \N, \C{} on stall)", "data-first rule"),
        ("expert rule", "hand-written rule on the gaps", "expert rule"),
        ("greedy over all knowledge", "greedy over all knowledge", "greedy over all knowledge"),
        ("distilled tree (depth 3)", "selector distilled to depth-3 tree", None),
        ("RL without knowledge state (mean of 3 seeds)", "PPO selector, no knowledge state", "RL without knowledge state"),
        ("RL + knowledge state (mean of 3 seeds)", r"\textbf{PPO selector (ours)}", None)]
best = {fn: max(S[k][fn]["success"] for k, _, _ in ROWS if fn in S[k]) for fn in FAMILIES}
L = [r"\begin{tabular}{@{}l cccc ccc c@{}}", r"\toprule",
     r" & \multicolumn{4}{c}{success by situation} & \multicolumn{3}{c}{all 522 reachable parts} & ours minus row \\",
     r"\cmidrule(lr){2-5}\cmidrule(lr){6-8}",
     r"method & sudden & stale good & slow & tooling & success & cost ratio & evaluations & [95\% CI] \\ \midrule"]
for k, lab, bk in ROWS:
    d = S[k]
    cells = []
    for fn in FAMILIES:
        v = d.get(fn, {}).get("success")
        cells.append("--" if v is None else (rf"\textbf{{{v:.2f}}}" if v >= best[fn] - 0.005 else f"{v:.2f}"))
    ci = "" if bk is None else rf"${B[bk][0]:+.3f}$ [{B[bk][1]:.3f}, {B[bk][2]:.3f}]"
    L.append(f"{lab} & " + " & ".join(cells) + f" & {d['success']:.3f} & {d['cost_ratio']:.2f} & {d['evals']:.0f} & {ci} \\\\")
    if k in ("stage1 copy good", "fixed C 0.5", "greedy over all knowledge"):
        L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}"]
open("../../report/toy_opt_table_rl.tex", "w").write("\n".join(L) + "\n")
print("\n".join(L))
