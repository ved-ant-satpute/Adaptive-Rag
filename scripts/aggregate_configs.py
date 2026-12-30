"""Cross-setting summary: read every <root>/*/paper_results.json (one per model/dataset setting) and report ALL of them.

Why: when you try many models/datasets, reporting only the best setting is cherry-picking. This script lists every
(setting, lambda) cell, the oracle headroom, each method's paired reward difference to the validation-selected best fixed tier,
and applies a Holm-Bonferroni correction over ALL tested comparisons, so a "win" must survive the number of things tried.

  python scripts/aggregate_configs.py --root <results folder> --out <results folder>/cross
"""
import argparse, glob, json, os

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--out", default=None)
args = ap.parse_args()
out = args.out or os.path.join(args.root, "cross")
os.makedirs(out, exist_ok=True)

cfgs = {}
for p in sorted(glob.glob(os.path.join(args.root, "*", "paper_results.json"))):
    name = os.path.basename(os.path.dirname(p))
    if name == os.path.basename(out):
        continue
    cfgs[name] = json.load(open(p))
if not cfgs:
    print("no paper_results.json found under", args.root); raise SystemExit(0)

cells = []                                    # (config, lam, method, delta, lo, hi, p)
for name, r in cfgs.items():
    for lam, d in r["paired_vs_best_fixed"].items():
        for m, v in d.items():
            if isinstance(v, dict) and "p" in v:
                cells.append([name, float(lam), m, v["delta"], v["ci_lo"], v["ci_hi"], v["p"]])
# Holm-Bonferroni over every comparison that was run
order = sorted(range(len(cells)), key=lambda i: cells[i][6])
n, alive, holm = len(cells), True, {}
for rank, i in enumerate(order):
    alive = alive and cells[i][6] * 1.0 <= 0.05 / (n - rank)
    holm[i] = alive
lines = [f"settings: {list(cfgs)}", f"comparisons tested (setting x lambda x method): {n}  -> Holm-Bonferroni at alpha=0.05", ""]
for name, r in cfgs.items():
    a = r.get("args", {})
    lines.append(f"=== {name}   llm={a.get('llm')}  4bit={a.get('load_4bit')}  seeds={a.get('seeds')}  data: hotpot={a.get('n_hotpot')} squad={a.get('n_squad')} wiki2={a.get('n_wiki2', 0)} musique={a.get('n_musique', 0)}")
    for lam, d in r["paired_vs_best_fixed"].items():
        lines.append(f"  lambda={lam}: oracle headroom {d['oracle_headroom']:+.3f} (best fixed reward {d['best_fixed_reward']:.3f})")
        for i, c in enumerate(cells):
            if c[0] == name and c[1] == float(lam):
                mark = "  <-- significant after Holm" if holm[i] and c[3] > 0 else ("  (significantly WORSE)" if holm[i] and c[3] < 0 else "")
                lines.append(f"      {c[2]:24s} {c[3]:+.3f} [{c[4]:+.3f},{c[5]:+.3f}] p={c[6]:.3f}{mark}")
wins = [c for i, c in enumerate(cells) if holm[i] and c[3] > 0]
lines += ["", f"SUMMARY: {len(wins)} of {n} comparisons show a reward gain over the best fixed tier that survives Holm correction."]
by_m = {}
for c in cells:
    by_m.setdefault(c[2], []).append(c[3])
for m, v in sorted(by_m.items()):
    lines.append(f"  {m:24s} mean delta {sum(v)/len(v):+.3f}  positive in {sum(x > 0 for x in v)}/{len(v)} cells")
open(os.path.join(out, "cross_summary.txt"), "w").write("\n".join(lines))
print("\n".join(lines))

mid = {}
for name, r in cfgs.items():
    ls = sorted(r["paired_vs_best_fixed"], key=float)
    mid[name] = ls[len(ls) // 2]
cols = ["proposed", "ladder", "ladder3", "xrouter_style", "adaptive_rag_style"]
tex = ["\\begin{table}[t]\\centering\\small\\begin{tabular}{l" + "c" * (1 + len(cols)) + "}\\toprule",
       "Setting & Oracle & " + " & ".join(c.replace("_", "\\_") for c in cols) + " \\\\ \\midrule"]
for name, r in cfgs.items():
    d = r["paired_vs_best_fixed"][mid[name]]
    cells_tex = [f"{d[c]['delta']:+.3f}" if c in d else "--" for c in cols]
    tex.append(f"{name.replace('_', chr(92) + '_')} ($\\lambda$={float(mid[name]):g}) & {d['oracle_headroom']:+.3f} & " + " & ".join(cells_tex) + " \\\\")
tex.append("\\bottomrule\\end{tabular}\\caption{Reward difference to the best fixed tier (chosen on validation) at the middle $\\lambda$ of each setting; "
           "all settings that were run are listed. Oracle = perfect per-query router (upper bound).}\\label{tab:cross}\\end{table}")
open(os.path.join(out, "cross_table.tex"), "w").write("\n".join(tex))
print("\nwrote", os.path.join(out, "cross_summary.txt"), "and cross_table.tex")
