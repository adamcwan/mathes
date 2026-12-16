"""Expose self-contained runtime modules only when the CLI is invoked."""
from pathlib import Path
import sys


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from native3d.cli import main as run
    return run()
