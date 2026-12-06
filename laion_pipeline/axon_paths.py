"""Resolve archived inputs and keep new outputs in the selected runtime profile."""
import os
from braindive_site import REPO as WORKTREE, path

PROFILE = os.environ.get("BRAINDIVE_PROFILE", "research")
if PROFILE not in ("base-v1", "research"):
    raise ValueError("Unknown dataset profile")
PROJECT = path("workspace") / "outputs" / PROFILE / "legacy-method"
ORIGINAL = path("original")
