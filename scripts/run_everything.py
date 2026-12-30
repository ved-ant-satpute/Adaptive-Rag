"""ONE resumable command for the whole project (built for free Colab, where sessions disconnect).

    python scripts/run_everything.py --out /content/drive/MyDrive/rag_results_v4 --profile all

Stages (each writes <out>/status/<stage>.done when finished and is skipped next time):
  real_baselines  fixed tiers, heuristic, Adaptive-RAG-style, cond. controller           (3B, uses the cache -> minutes)
  real_train      train the lambda-conditioned controller and compare stopping rules
  oracle          headroom of a perfect per-query router + paired tier differences
  confidence      is the no-retrieval answer's confidence informative? DIRECT->BASIC cascade table
  ceiling         predictability ceiling: how much of the oracle headroom can ANY router capture (cross-validated)
  paper3b         multi-seed, ablations, significance tests, LaTeX tables (3B)
  paper7b         the same with Qwen2.5-7B in 4-bit                       (profile 'all' only; hours the first time)

If the runtime dies, just run the SAME command again: finished stages are skipped, the cache is mirrored to Drive,
and run_paper resumes inside a seed (every baseline / variant is checkpointed).
At the end (or with --bundle) <out>/results_bundle.zip is written: upload that single file to get your results reviewed.
"""
import argparse, glob, json, os, re, shutil, subprocess, sys, time, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--profile", choices=["lite", "all", "scale", "priority", "explore"], default="all",
                help="lite = 3B stages only | all = + Qwen2.5-7B | scale = lite + 3B on ~2400 questions (HotpotQA+2Wiki+MuSiQue+SQuAD) | priority = all + hybrid retriever + scale + 7B on the multi-dataset mix (best information per GPU hour) | explore = everything")
ap.add_argument("--retriever", choices=["contriever", "bge", "e5", "hybrid"], default="contriever", help="retriever preset for the paper stages (bge/e5/hybrid untested on real data)")
ap.add_argument("--n_wiki2", type=int, default=300)
ap.add_argument("--n_musique", type=int, default=300)
ap.add_argument("--n_hotpot_multi", type=int, default=300)
ap.add_argument("--n_squad_multi", type=int, default=150)
ap.add_argument("--only", nargs="*", default=None, help="run only these stages")
ap.add_argument("--redo", nargs="*", default=[], help="stages to run again even if marked done")
ap.add_argument("--status", action="store_true", help="show progress and exit")
ap.add_argument("--bundle", action="store_true", help="only (re)build results_bundle.zip and exit")
ap.add_argument("--dry_run", action="store_true")
ap.add_argument("--backend", choices=["hf", "mock"], default="hf")
ap.add_argument("--llm3b", default="Qwen/Qwen2.5-3B-Instruct")
ap.add_argument("--llm7b", default="Qwen/Qwen2.5-7B-Instruct")
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--n_hotpot", type=int, default=400)
ap.add_argument("--n_squad", type=int, default=200)
ap.add_argument("--n_hotpot_7b", type=int, default=500)
ap.add_argument("--time_budget_min", type=float, default=0, help="total minutes for this invocation (applies to the long paper stages)")
ap.add_argument("--hf_repo", default=None, help="private Hugging Face dataset repo (user/name) used as an off-platform backup of the results folder (needs HF_TOKEN with write access)")
ap.add_argument("--sync_every", type=float, default=10, help="minutes between small backups (big caches are uploaded every 6th backup and after every stage)")
ap.add_argument("--grid", default=None, help="JSON file with extra experiments (models / datasets / retrievers / parameters); see grid_example.json")
ap.add_argument("--core", action="store_true", help="time saver for paper stages: skip variants that lost in earlier runs (see run_paper.py --core)")
ap.add_argument("--no_ablate", action="store_true", help="skip the 5 ablation variants in paper stages (saves roughly 20-25%% of a cold 7B run)")
ap.add_argument("--quick", action="store_true", help="tiny smoke version of every stage (for testing)")
args = ap.parse_args()

OUT = args.out
for d in ("status", "logs", "full", "paper3b", "paper7b"):   # (explore/scale folders are created by their stages)
    os.makedirs(os.path.join(OUT, d), exist_ok=True)
REAL, PAPER = os.path.join(HERE, "run_real.py"), os.path.join(HERE, "run_paper.py")
SHARED = os.path.join(OUT, "cache_main.jsonl")
env = dict(os.environ)
ON_KAGGLE, ON_COLAB = os.path.isdir("/kaggle/working"), os.path.isdir("/content") and not os.path.isdir("/kaggle/working")
if args.backend == "hf" and ON_COLAB:       # Colab: keep the cache on fast local disk and mirror it to Drive. Kaggle: OUT is already local disk.
    env.setdefault("RAG_LOCAL_CACHE_DIR", "/content/cache_local")
if ON_KAGGLE:
    env.setdefault("HF_HOME", "/tmp/hf_home")
q = ["--quick"] if args.quick else []
be = ["--backend", args.backend]


def real(stage, extra=()):
    return [sys.executable, "-u", REAL, "--stage", stage, "--out", os.path.join(OUT, "full"), "--cache_path", SHARED,
            "--n_hotpot", str(args.n_hotpot), "--n_squad", str(args.n_squad), *be, *q, *extra]


def paper(sub, llm, n_hotpot, shared, extra=(), n_squad=None):
    cmd = [sys.executable, "-u", PAPER, "--out", os.path.join(OUT, sub), "--llm", llm, "--seeds", *map(str, args.seeds),
           "--epochs", str(args.epochs), *([] if args.no_ablate else ["--ablate"]), *(["--core"] if args.core else []), "--n_hotpot", str(n_hotpot),
           "--n_squad", str(args.n_squad if n_squad is None else n_squad), "--retriever", args.retriever, "--ceiling", *be, *q, *extra]
    if shared:
        cmd += ["--cache_path", SHARED]
    return cmd


STAGES = [
    ("real_baselines", lambda: real("baselines"), True),
    ("real_train", lambda: real("train", ["--epochs", str(args.epochs)]), True),
    ("oracle", lambda: real("oracle"), True),
    ("confidence", lambda: real("confidence"), True),
    ("ceiling", lambda: real("ceiling"), True),
    ("paper3b", lambda: paper("paper3b", args.llm3b, args.n_hotpot, True), True),
    ("paper7b", lambda: paper("paper7b", args.llm7b, args.n_hotpot_7b, False, ["--load_4bit"]), args.profile in ("all", "priority", "explore")),
    ("paper3b_hybrid", lambda: paper("paper3b_hybrid", args.llm3b, args.n_hotpot, True, ["--retriever", "hybrid"]), args.profile in ("priority", "explore")),
    ("paper7b_hybrid", lambda: paper("paper7b_hybrid", args.llm7b, args.n_hotpot_7b, False, ["--load_4bit", "--retriever", "hybrid"]), args.profile in ("priority", "explore")),
    ("scale3b", lambda: paper("scale3b", args.llm3b, 1200, False, ["--n_wiki2", "400", "--n_musique", "400"], n_squad=400), args.profile in ("scale", "priority", "explore")),
]
# ---- EXPLORE profile: more datasets (HotpotQA + 2Wiki + MuSiQue + SQuAD) and more models. Every setting is run and REPORTED
# (aggregate_configs.py summarises all of them); never report only the best one. 4-bit for everything >= 7B.
MULTI = ["--n_wiki2", str(args.n_wiki2), "--n_musique", str(args.n_musique)]
EXPLORE = [
    ("multi3b", args.llm3b, []),
    ("multi7b", args.llm7b, ["--load_4bit"]),
    ("multi_llama8b", "meta-llama/Llama-3.1-8B-Instruct", ["--load_4bit"]),            # gated: accept the licence + HF login
    ("multi_qwen3_8b", "Qwen/Qwen3-8B", ["--load_4bit"]),
    ("multi_mistral7b", "mistralai/Mistral-7B-Instruct-v0.3", ["--load_4bit"]),
]
for _n, _llm, _x in EXPLORE:
    STAGES.append((_n, (lambda n=_n, l=_llm, x=_x: paper(n, l, args.n_hotpot_multi, False, MULTI + x, n_squad=args.n_squad_multi)),
                   args.profile == "explore" or (args.profile == "priority" and _n == "multi7b")))
# ---- GRID: any number of extra experiments from a JSON file. Every one is run, resumable, and enters the Holm-corrected cross report.
if args.grid:
    KEYMAP = {"llm": "--llm", "retriever": "--retriever", "n_hotpot": "--n_hotpot", "n_squad": "--n_squad", "n_wiki2": "--n_wiki2",
              "n_musique": "--n_musique", "tau": "--tau", "epochs": "--epochs", "stop_rule": "--stop_rule", "multi_min_steps": "--multi_min_steps"}
    for e in json.load(open(args.grid))["experiments"]:
        cmd_extra = []
        for k, flag in KEYMAP.items():
            if k in e:
                cmd_extra += [flag, str(e[k])]
        if e.get("train_lams"):
            cmd_extra += ["--train_lams", *map(str, e["train_lams"])]
        if e.get("eval_lams"):
            cmd_extra += ["--eval_lams", *map(str, e["eval_lams"])]
        if e.get("load_4bit"):
            cmd_extra += ["--load_4bit"]
        cmd_extra += list(e.get("extra", []))
        gname = "grid_" + e["name"]
        def _mk(gname=gname, ex=cmd_extra, e=e):
            c = [sys.executable, "-u", PAPER, "--out", os.path.join(OUT, gname), "--seeds", *map(str, e.get("seeds", args.seeds)),
                 *([] if (args.no_ablate or not e.get("ablate", False)) else ["--ablate"]), "--ceiling", *be, *q]
            return c + ex
        STAGES.append((gname, _mk, True))

NOISE = re.compile(r"ownloading|econstruct|Loading weights|Fetching|Generating (train|validation)|it/s\]|\.safetensors|\.json: |\.txt: |\.bin: |Warning: You are sending")


def flag(name):
    return os.path.join(OUT, "status", name + ".done")


def paper_progress(sub):
    seeds = sorted(glob.glob(os.path.join(OUT, sub, "seed_*.json")))
    seeds = [s for s in seeds if not s.endswith(".partial.json")]
    parts = glob.glob(os.path.join(OUT, sub, "seed_*.partial.json"))
    p = ""
    for f in parts:
        try:
            p += f" (+seed {os.path.basename(f).split('_')[1].split('.')[0]}: {len(json.load(open(f)).get('done', []))} items checkpointed)"
        except Exception:
            pass
    return f"{len(seeds)}/{len(args.seeds)} seeds finished{p}"


def show_status():
    print(f"results folder: {OUT}")
    for name, _, enabled in STAGES:
        st = "DONE" if os.path.exists(flag(name)) else ("pending" if enabled else "off (profile lite)")
        extra = f"   {paper_progress(name)}" if name.startswith("paper") and st != "DONE" and enabled else ""
        print(f"  {name:15s} {st}{extra}")
    if os.path.exists(SHARED):
        print(f"  shared cache: {os.path.getsize(SHARED)/1e6:.0f} MB")


def seed_shared_cache():
    """First run only: merge caches from earlier runs (3B stages share the same data configuration)."""
    if os.path.exists(SHARED):
        return
    olds = [os.path.join(OUT, p, "cache.jsonl") for p in ("full", "quick", "diag")] + [os.path.join(OUT, "cache.jsonl")]
    olds = [o for o in olds if os.path.exists(o)]
    if olds:
        with open(SHARED, "wb") as w:
            for o in olds:
                with open(o, "rb") as r:
                    shutil.copyfileobj(r, w)
        print(f"seeded shared cache from {len(olds)} earlier cache file(s): {os.path.getsize(SHARED)/1e6:.0f} MB")


def bundle():
    zp = os.path.join(OUT, "results_bundle.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for lg in sorted(glob.glob(os.path.join(OUT, "logs", "*.log"))):
            lines = [l for l in open(lg, errors="replace") if not NOISE.search(l) and l.strip()]
            z.writestr("logs/" + os.path.basename(lg), "".join(lines[-600:]))
        for sub in [s for s in os.listdir(OUT) if s.startswith(("paper", "multi", "scale", "grid"))] + ["cross", "full"]:
            for fn in ("summary.txt", "tables.tex", "paper_results.json", "pareto.png", "ceiling.json", "cross_summary.txt", "cross_table.tex"):
                p = os.path.join(OUT, sub, fn)
                if os.path.exists(p):
                    z.write(p, f"{sub}/{fn}")
        for p in glob.glob(os.path.join(OUT, "status", "*.done")):
            z.write(p, "status/" + os.path.basename(p))
    print(f"\nBUNDLE READY: {zp}  ({os.path.getsize(zp)/1e3:.0f} KB)  <- send this one file")
    return zp


if args.status:
    show_status(); sys.exit(0)
if args.bundle:
    bundle(); sys.exit(0)

T0 = time.time()
sys.path.insert(0, HERE)
import sync_hf
if args.hf_repo:
    if not any(os.path.exists(flag(n)) for n, _, _ in STAGES):      # fresh working folder: restore from the backup first
        sync_hf.pull(OUT, args.hf_repo)
    import threading

    def _sync_loop():
        k = 0
        while True:
            time.sleep(max(args.sync_every, 1) * 60)
            k += 1
            sync_hf.push(OUT, args.hf_repo, full=(k % 6 == 0), message=f"auto backup {k}")

    threading.Thread(target=_sync_loop, daemon=True).start()
if args.backend == "hf":
    seed_shared_cache()
rc_final = 0
for name, mk, enabled in STAGES:
    if not enabled or (args.only and name not in args.only):
        continue
    if os.path.exists(flag(name)) and name not in args.redo:
        print(f"[skip] {name} (already done)")
        continue
    cmd = mk()
    if args.time_budget_min:
        left = args.time_budget_min - (time.time() - T0) / 60
        if left <= 1:
            print(f"[stop] time budget used up before {name}; run the same command again to continue"); rc_final = 3; break
        if name.startswith(("paper", "multi", "scale", "grid")):
            cmd += ["--time_budget_min", f"{left:.1f}"]
    print(f"\n{'=' * 90}\n[run] {name}\n  {' '.join(cmd)}\n{'=' * 90}", flush=True)
    if args.dry_run:
        continue
    log = open(os.path.join(OUT, "logs", name + ".log"), "a", encoding="utf-8")
    log.write(f"\n\n##### {time.strftime('%Y-%m-%d %H:%M:%S')} start {name}\n")
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, bufsize=1)
    for line in p.stdout:
        log.write(line)
        if not NOISE.search(line):
            print(line, end="", flush=True)
    rc = p.wait(); log.close()
    if args.hf_repo:
        sync_hf.push(OUT, args.hf_repo, full=True, message=f"after stage {name}")
    if rc == 0:
        json.dump({"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "minutes": round((time.time() - T0) / 60, 1)}, open(flag(name), "w"))
    elif rc == 3:
        print(f"\n[paused] {name}: time budget reached. Progress is saved. Run the same command again to continue."); rc_final = 3; break
    else:
        print(f"\n[FAILED] {name} exited with code {rc}. Fix or send me the error above (also in {OUT}/logs/{name}.log). Finished stages stay done.")
        rc_final = rc; break

print()
show_status()
if args.hf_repo and not args.dry_run:
    sync_hf.push(OUT, args.hf_repo, full=True, message="final")
if not args.dry_run:
    subprocess.run([sys.executable, os.path.join(HERE, "aggregate_configs.py"), "--root", OUT, "--out", os.path.join(OUT, "cross")])
    bundle()
sys.exit(rc_final)
