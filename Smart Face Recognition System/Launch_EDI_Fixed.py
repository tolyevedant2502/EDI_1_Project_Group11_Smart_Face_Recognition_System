"""Launch the Smart Face Recognition System Streamlit dashboard."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
APP_FILE = PROJECT_DIR / "app.py"
VENV_PYTHON = PROJECT_DIR / ".venv" / "Scripts" / "python.exe"


def _is_usable_interpreter(interpreter: Path) -> bool:
    """Return whether an interpreter exists and can execute a small command."""
    if not interpreter.is_file():
        return False
    try:
        check = subprocess.run(
            [str(interpreter), "-c", "import sys"],
            cwd=PROJECT_DIR,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return False
    return check.returncode == 0


def main() -> int:
    """Start Streamlit with the project's installed Python environment."""
    if not APP_FILE.is_file():
        print(f"Missing application file: {APP_FILE}", file=sys.stderr)
        return 1

    interpreter = next(
        (
            candidate
            for candidate in (VENV_PYTHON, Path(sys.executable))
            if _is_usable_interpreter(candidate)
        ),
        None,
    )
    if interpreter is None:
        print(
            "No usable Python interpreter was found. Create the project .venv "
            "or select a valid Python interpreter in VS Code.",
            file=sys.stderr,
        )
        return 1

    check = subprocess.run(
        [str(interpreter), "-c", "import streamlit"],
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
    )
    if check.returncode != 0:
        print(
            "Streamlit is not installed in the selected Python environment. "
            f"Install dependencies with: {interpreter} -m pip install -r requirements.txt",
            file=sys.stderr,
        )
        if check.stderr:
            print(check.stderr.strip(), file=sys.stderr)
        return 1

    command = [str(interpreter), "-m", "streamlit", "run", str(APP_FILE)]
    return subprocess.call(command, cwd=PROJECT_DIR)


if __name__ == "__main__":
    raise SystemExit(main())
