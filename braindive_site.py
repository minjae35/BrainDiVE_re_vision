"""Site paths for the portable pipeline. Relative paths would depend on the job's cwd."""
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent
CONFIG = Path(os.environ.get("BRAINDIVE_CONFIG", REPO / "config/axon.json")).expanduser()
with CONFIG.open() as stream:
    settings = json.load(stream)


def path(key):
    value = Path(settings[key]).expanduser()
    if not value.is_absolute():
        raise ValueError(f"{key} must be absolute in {CONFIG}")
    return value


if __name__ == "__main__":
    import shlex
    for key in ("workspace", "loader", "python", "model_cache"):
        print(f"bd_{key}={shlex.quote(str(path(key)))}")
