"""Off-platform backup of a results folder to a PRIVATE Hugging Face dataset repo, so a Kaggle/Colab session ending never loses work.

  python scripts/sync_hf.py push --out <results folder> --repo <user>/<name> [--full]
  python scripts/sync_hf.py pull --out <results folder> --repo <user>/<name>

Needs a Hugging Face account and a token with WRITE access in env HF_TOKEN (Kaggle: Add-ons > Secrets > HF_TOKEN; Colab: os.environ).
`push` (small) skips the big caches (*.jsonl, *.npy); `push --full` also uploads them (needed to resume cold runs cheaply).
Every function returns False instead of raising: a failed backup must never crash an experiment.
"""
import argparse, os, sys

SMALL_IGNORE = ["*.jsonl", "*.npy", ".local_cache/*", "*.tmp", "results_bundle.zip", "__pycache__/*"]
FULL_IGNORE = [".local_cache/*", "*.tmp", "results_bundle.zip", "__pycache__/*"]


def push(out, repo, full=False, message=None):
    try:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(repo_id=repo, repo_type="dataset", private=True, exist_ok=True)
        api.upload_folder(folder_path=out, repo_id=repo, repo_type="dataset",
                          ignore_patterns=FULL_IGNORE if full else SMALL_IGNORE,
                          commit_message=message or ("results (full)" if full else "results (small)"))
        return True
    except Exception as e:  # noqa: BLE001
        print(f"[sync_hf] push failed (continuing): {e!r}"[:300])
        return False


def pull(out, repo):
    try:
        from huggingface_hub import snapshot_download
        os.makedirs(out, exist_ok=True)
        snapshot_download(repo_id=repo, repo_type="dataset", local_dir=out)
        print(f"[sync_hf] restored {repo} -> {out}")
        return True
    except Exception as e:  # noqa: BLE001
        print(f"[sync_hf] nothing restored ({e!r})"[:300])
        return False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["push", "pull"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()
    ok = push(a.out, a.repo, a.full) if a.action == "push" else pull(a.out, a.repo)
    sys.exit(0 if ok else 1)
