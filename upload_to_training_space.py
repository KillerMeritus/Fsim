"""
upload_to_training_space.py
===========================
Uploads the GRPO v2 training files to the HF Training Space.

Usage:
    python upload_to_training_space.py

You'll be prompted for your HF token (or set HF_TOKEN env var).
Space: https://huggingface.co/spaces/Athric/Training
"""

import os
import sys
from pathlib import Path

try:
    from huggingface_hub import HfApi
except ImportError:
    print("Installing huggingface_hub...")
    os.system("pip install -q huggingface_hub")
    from huggingface_hub import HfApi

# ── Config ────────────────────────────────────────────────────────────────────

# The Training Space repo (from the screenshot)
# Update SPACE_REPO if your space name differs
SPACE_REPO = "SinghHSA/Training"   # ← change to if needed

REPO_ROOT = Path(__file__).parent  # Fsim/ directory

# Files to upload: (local path relative to Fsim/, target path in Space)
UPLOAD_MAP = [
    ("train_grpo_v2.py",                "train_grpo_v2.py"),
    ("notebooks/train_grpo_v2.ipynb",   "notebooks/train_grpo_v2.ipynb"),
    ("server/tasks.py",                 "server/tasks.py"),
    ("models.py",                       "models.py"),
]

# ── Upload ────────────────────────────────────────────────────────────────────

def main():
    token = os.environ.get("HF_TOKEN", "")

    if not token:
        print("No token provided. Exiting.")
        sys.exit(1)

    api = HfApi(token=token)

    # Verify who we are
    try:
        me = api.whoami()
        print(f"Logged in as: {me['name']}")
    except Exception as e:
        print(f"Auth failed: {e}")
        sys.exit(1)

    print(f"\nUploading to Space: {SPACE_REPO}\n")

    for local_rel, space_path in UPLOAD_MAP:
        local_path = REPO_ROOT / local_rel
        if not local_path.exists():
            print(f"  SKIP (not found): {local_rel}")
            continue

        print(f"  Uploading {local_rel} → {space_path} ...", end=" ", flush=True)
        try:
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=space_path,
                repo_id=SPACE_REPO,
                repo_type="space",
                commit_message=f"feat: add GRPO v2 training files ({space_path})",
            )
            print("✓")
        except Exception as e:
            print(f"✗ ERROR: {e}")

    print(f"\nDone! View at: https://huggingface.co/spaces/{SPACE_REPO}/tree/main")


if __name__ == "__main__":
    main()
