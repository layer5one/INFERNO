#!/usr/bin/env python3
"""Download Qwen2.5-72B-Instruct GGUF model files."""
import os
import sys

from huggingface_hub import hf_hub_download

REPO_ID = "Qwen/Qwen2.5-72B-Instruct-GGUF"
LOCAL_DIR = "/home/taylo/models"
NUM_PARTS = 12


def main():
    os.makedirs(LOCAL_DIR, exist_ok=True)
    for i in range(1, NUM_PARTS + 1):
        fname = f"qwen2.5-72b-instruct-q4_k_m-{i:05d}-of-{NUM_PARTS:05d}.gguf"
        target = os.path.join(LOCAL_DIR, fname)
        if os.path.exists(target):
            size_mb = os.path.getsize(target) / (1024 * 1024)
            print(f"[{i}/{NUM_PARTS}] Already exists: {fname} ({size_mb:.0f} MB)")
            continue
        print(f"[{i}/{NUM_PARTS}] Downloading {fname}...")
        sys.stdout.flush()
        hf_hub_download(repo_id=REPO_ID, filename=fname, local_dir=LOCAL_DIR)
        size_mb = os.path.getsize(target) / (1024 * 1024)
        print(f"[{i}/{NUM_PARTS}] Done: {fname} ({size_mb:.0f} MB)")
        sys.stdout.flush()
    print("\nAll 12 files downloaded.")
    total = sum(
        os.path.getsize(os.path.join(LOCAL_DIR, f"qwen2.5-72b-instruct-q4_k_m-{i:05d}-of-{NUM_PARTS:05d}.gguf"))
        for i in range(1, NUM_PARTS + 1)
    )
    print(f"Total size: {total / (1024**3):.1f} GB")


if __name__ == "__main__":
    main()
