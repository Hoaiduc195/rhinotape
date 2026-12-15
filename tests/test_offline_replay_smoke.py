"""Exercise the local replay smoke example as a subprocess."""

import os
import subprocess
import sys
from pathlib import Path


def test_offline_replay_smoke() -> None:
    root = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    python_paths = [str(root / "src")]
    if existing_path := environment.get("PYTHONPATH"):
        python_paths.append(existing_path)
    environment["PYTHONPATH"] = os.pathsep.join(python_paths)

    result = subprocess.run(
        [sys.executable, "-B", str(root / "examples" / "offline_replay_smoke.py")],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )

    assert result.returncode == 0, result.stderr or result.stdout
    assert result.stdout.strip() == "Offline replay smoke check passed."
    assert result.stderr == ""
