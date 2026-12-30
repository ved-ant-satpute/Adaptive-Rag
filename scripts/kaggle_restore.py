"""Kaggle: continue a previous run.

A Kaggle notebook keeps /kaggle/working only inside SAVED VERSIONS. To resume in a new session: Add Input -> "Notebook Output" of your
previous version (it appears under /kaggle/input/...), then run this script. It copies every file of a previous `rag_results`
folder into the working output folder (a larger / newer file wins), so run_everything.py skips finished stages and seeds.

  python scripts/kaggle_restore.py --out /kaggle/working/rag_results
"""
import argparse, os, shutil

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="/kaggle/working/rag_results")
ap.add_argument("--inputs", default="/kaggle/input")
args = ap.parse_args()
name = os.path.basename(os.path.normpath(args.out))
srcs = []
for root, dirs, _ in os.walk(args.inputs):
    if os.path.basename(root) == name:
        srcs.append(root)
        dirs[:] = []                           # do not descend into a match
    elif root.count(os.sep) - args.inputs.count(os.sep) > 4:
        dirs[:] = []
if not srcs:
    print(f"no previous '{name}' folder found under {args.inputs} (fine on the first run)")
    raise SystemExit(0)
n = mb = 0
for src in srcs:
    for root, _, files in os.walk(src):
        for fn in files:
            s = os.path.join(root, fn)
            d = os.path.join(args.out, os.path.relpath(s, src))
            if os.path.exists(d) and os.path.getsize(d) >= os.path.getsize(s) and os.path.getmtime(d) >= os.path.getmtime(s):
                continue
            os.makedirs(os.path.dirname(d), exist_ok=True)
            shutil.copy2(s, d)
            n += 1
            mb += os.path.getsize(s) / 1e6
print(f"restored {n} files ({mb:.0f} MB) from {srcs}")
