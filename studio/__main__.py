"""Command-line entry point for the studio."""

import os
import subprocess
import sys
from pathlib import Path

# Set in the relaunched process (and usable by hand) to stay on the current Python.
NO_SWITCH_VARIABLE = "STUDIO_NO_VENV_SWITCH"


def project_venv_python(project_root: Path) -> Path | None:
    """The project's own virtual-environment Python, if it has one."""
    for candidate in (
        project_root / ".venv" / "Scripts" / "python.exe",
        project_root / ".venv" / "bin" / "python",
    ):
        if candidate.is_file():
            return candidate
    return None


def venv_to_switch_to(project_root: Path) -> Path | None:
    """The .venv Python to rerun under, or None when already in it (or told not to).

    The painter's libraries (torch, diffusers) live in the project's .venv. Started
    with another Python, ``python -m studio`` could not paint at all, so it
    reruns itself with the .venv Python instead.
    """
    if os.environ.get(NO_SWITCH_VARIABLE):
        return None
    venv_python = project_venv_python(project_root)
    if venv_python is None:
        return None
    venv_dir = venv_python.parent.parent.resolve()
    if Path(sys.prefix).resolve() == venv_dir:
        return None
    return venv_python


def run() -> int:
    venv_python = venv_to_switch_to(Path(__file__).resolve().parent.parent)
    if venv_python is None:
        # Imported here so another Python without the studio's libraries can still switch.
        from .cli import main

        return main()
    print(f"Switching to the project's Python: {venv_python}", file=sys.stderr)
    environment = dict(os.environ, **{NO_SWITCH_VARIABLE: "1"})
    try:
        return subprocess.call([str(venv_python), "-m", "studio", *sys.argv[1:]], env=environment)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(run())
