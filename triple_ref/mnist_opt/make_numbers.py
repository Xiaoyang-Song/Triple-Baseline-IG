"""Write report/mnist_opt_numbers.tex (macros) and report/mnist_opt_table_rl.tex from the result JSONs."""
import json
import numpy as np

SITUATIONS = ["sudden fault", "sudden fault, new scanner", "persistent fault", "attacked input"]
S = json.load(open("results/stage2_summary.json"))
S1 = json.load(open("results/stage1_summary.json"))
TJ = json.load(open("results/stage2_traj.json"))
EPS = json.load(open("results/episode_counts.json"))
RL = S["RL + knowledge state (mean of 3 seeds)"]; NK = S["RL without knowledge state (mean of 3 seeds)"]
G = S["greedy over all knowledge"]
B = S["_bootstrap_success_RL_minus"]
use = S["_rl_action_share"]
tot = {a: np.mean([use[s][a] for s in SITUATIONS]) for a in use[SITUATIONS[0]]}
kn = sum(v for a, v in tot.items() if a != "GD")
pct = lambda v: f"{v:.0%}".replace("%", "\\%")
fmt = lambda b: f"${b[0]:+.3f}$ [{b[1]:.3f}, {b[2]:.3f}]"
M = {
    "Nepisodes": str(EPS["total"]), "Ntest": str(S["_n_test"]), "Nreach": str(S["_n_reach"]),
    "RLsucc": f"{RL['success']:.2f}", "RLrange": f"{RL['success_range'][0]:.2f}--{RL['success_range'][1]:.2f}",
    "RLtarget": f"{RL['target']:.2f}", "RLevals": f"{RL['evals']:.0f}",
    "Osucc": f"{S['always O']['success']:.2f}", "Nsucc": f"{S['always N']['success']:.2f}",
    "Csucc": f"{S['always C 0.1']['success']:.2f}", "GDsucc": f"{S['always GD']['success']:.2f}",
    "GDtarget": f"{S['always GD']['target']:.2f}", "GDsparseSucc": f"{S['GD sparse']['success']:.2f}",
    "GDsparseTarget": f"{S['GD sparse']['target']:.2f}",
    "GreedySucc": f"{G['success']:.2f}", "GreedyEvals": f"{G['evals']:.0f}", "GreedyRatio": f"{G['evals'] / RL['evals']:.1f}",
    "RandSucc": f"{S['random selection']['success']:.2f}", "DataFirstSucc": f"{S['data-first rule']['success']:.2f}",
    "GapSwitchSucc": f"{S['gap-switch rule']['success']:.2f}", "OthenCSucc": f"{S['O then C rule']['success']:.2f}",
    "ExpertSucc": f"{S['expert rule']['success']:.2f}",
    "NoKSsucc": f"{NK['success']:.2f}", "NoKSdiff": fmt(B["RL without knowledge state (mean of 3 seeds)"]),
    "TreeFid": pct(S["_tree"]["fidelity"]), "TreeSucc": f"{S['distilled tree (depth 3)']['success']:.2f}",
    "RLuseN": pct(tot["N"] / kn), "RLuseO": pct(tot["O"] / kn),
    "RLuseC": pct((tot["C 0.1"] + tot["C 0.3"] + tot["C 0.5"]) / kn),
    "OdiffRL": fmt(B["always O"]), "GreedyDiff": fmt(B["greedy over all knowledge"]),
    "GapSwitchDiff": fmt(B["O, then N or C by the N gap"]), "DataFirstDiff": fmt(B["data-first rule"]),
}
open("../../report/mnist_opt_numbers.tex", "w").write("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()) + "\n")
print(json.dumps(M, indent=1))

ROWS = [("always GD", "gradient descent", "always GD"), ("GD sparse", "sparse gradient descent", "GD sparse"),
        ("always N", r"always \N", "always N"), ("always O", r"always \Ofam", "always O"),
        ("always C 0.1", r"always \C(0.1)", "always C 0.1"), ("random selection", "random selection", "random selection"),
        ("data-first rule", r"data-first (\Ofam, \N, \C{} on stall)", "data-first rule"),
        ("O then C rule", r"\Ofam, then \C{} on stall", "O, then C on stall"),
        ("gap-switch rule", r"gap-switch (\Ofam, then \N{} or \C{} by \N{} gap)", "O, then N or C by the N gap"),
        ("expert rule", "hand rule on the gaps", "hand-written rule on the gaps"),
        ("greedy over all knowledge", "greedy over all knowledge", "greedy over all knowledge"),
        ("distilled tree (depth 3)", "selector distilled to depth-3 tree", "distilled tree (depth 3)"),
        ("RL without knowledge state (mean of 3 seeds)", "PPO selector, no knowledge state", "RL without knowledge state (mean of 3 seeds)"),
        ("RL + knowledge state (mean of 3 seeds)", r"\textbf{PPO selector (ours)}", None)]
best = {s: max(S[k][s]["success"] for k, _, _ in ROWS if s in S[k]) for s in SITUATIONS}
L = [r"\begin{tabular}{@{}l cccc ccc c@{}}", r"\toprule",
     r" & \multicolumn{4}{c}{repair success by situation} & \multicolumn{3}{c}{all reachable parts} & ours minus row \\",
     r"\cmidrule(lr){2-5}\cmidrule(lr){6-8}",
     r"method & sudden & new scanner & persistent & attacked & model fixed & repaired & evaluations & [95\% CI] \\ \midrule"]
for k, lab, bk in ROWS:
    d = S[k]
    cells = []
    for s in SITUATIONS:
        v = d.get(s, {}).get("success")
        cells.append("--" if v is None else (rf"\textbf{{{v:.2f}}}" if v >= best[s] - 0.005 else f"{v:.2f}"))
    ci = "" if bk is None else fmt(B[bk]) if bk in B else ""
    L.append(f"{lab} & " + " & ".join(cells) + f" & {d['target']:.2f} & {d['success']:.3f} & {d['evals']:.0f} & {ci} \\\\")
    if k in ("always C 0.1", "greedy over all knowledge"):
        L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}"]
open("../../report/mnist_opt_table_rl.tex", "w").write("\n".join(L) + "\n")
print("\n".join(L))
