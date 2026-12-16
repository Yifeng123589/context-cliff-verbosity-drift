"""Batch download 2025/2026 next-generation models from ModelScope with per-model error-skip.

Downloads into /media/a/AI/exp_p3_granularity/models/<local_dir>:
  1. Qwen/Qwen3-8B                       (~16 GB BF16, Qwen3 dense)
  2. THUDM/GLM-4-9B-0414                 (~18 GB BF16, GLM-4-0414 dense)
  3. LLM-Research/gemma-3-12b-it         (~24 GB BF16, Gemma-3 12B, 5:1 sliding window)
  4. moonshotai/Moonlight-16B-A3B-Instruct (~32 GB BF16, 2025 MoE + MLA)

Usage:
  /home/a/miniconda3/envs/p3_exp/bin/python -u download_nextgen_models.py
  # Optional subset:
  /home/a/miniconda3/envs/p3_exp/bin/python -u download_nextgen_models.py --only qwen3_8b glm4_9b
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

MODELS = [
    ("qwen3_8b", "Qwen/Qwen3-8B", "Qwen3-8B"),
    ("glm4_9b", "ZhipuAI/GLM-4-9B-0414", "GLM-4-9B-0414"),
    ("gemma3_12b", "LLM-Research/gemma-3-12b-it", "gemma-3-12b-it"),
    ("moonlight_16b", "moonshotai/Moonlight-16B-A3B-Instruct", "Moonlight-16B-A3B-Instruct"),
]


def _ensure_modelscope() -> None:
    try:
        import modelscope  # noqa: F401
    except ImportError:
        print("[INIT] modelscope not installed; installing via pip...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "modelscope"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models_root", default="/media/a/AI/exp_p3_granularity/models")
    ap.add_argument("--only", nargs="*", default=None, help="Subset tags: qwen3_8b glm4_9b gemma3_12b moonlight_16b")
    args = ap.parse_args()

    _ensure_modelscope()
    from modelscope.hub.snapshot_download import snapshot_download

    root = Path(args.models_root)
    root.mkdir(parents=True, exist_ok=True)

    usage = shutil.disk_usage(root)
    free_gb = usage.free / (1024 ** 3)
    print(f"[DISK] Target={root} | Free={free_gb:.1f} GB", flush=True)

    ok_list, fail_list = [], []
    for tag, repo_id, local_name in MODELS:
        if args.only and tag not in args.only:
            continue
        dst = root / local_name
        if dst.exists() and (dst / "config.json").exists() and any(dst.glob("*.safetensors")):
            print(f"[SKIP-EXISTS] {tag} already present at {dst}", flush=True)
            ok_list.append(tag)
            continue
        print(f"\n[DL] Downloading {repo_id} -> {dst} ...", flush=True)
        t0 = time.time()
        try:
            snapshot_download(
                model_id=repo_id,
                local_dir=str(dst),
                ignore_file_pattern=["*.gguf", "*.bin", "original/*", "metal/*"],
            )
            print(f"[OK] {tag} downloaded in {(time.time() - t0)/60:.1f} min -> {dst}", flush=True)
            ok_list.append(tag)
        except Exception as e:
            print(f"[ERROR-SKIP] Failed downloading {repo_id}: {e}", flush=True)
            traceback.print_exc()
            fail_list.append((tag, repo_id, str(e)))

    print("\n" + "#" * 76, flush=True)
    print(f"DONE  |  Downloaded/Ready: {ok_list} | Skipped/Failed: {[x[0] for x in fail_list]}", flush=True)
    if fail_list:
        for t, r, msg in fail_list:
            print(f"  [FAILED] {t} ({r}): {msg}", flush=True)
    print("#" * 76, flush=True)


if __name__ == "__main__":
    main()
