"""Result and error formatting for isolated Blender evaluations."""
import re
from dataclasses import dataclass


_EXC_LINE_RE = re.compile(r"^(?:[A-Za-z_][\w.]*Error|Exception)\b.*$")


def blender_exception_headline(log: str) -> str:
    """Last Python exception line in a Blender stdout/stderr tail (empty if none)."""
    last = ""
    for raw in str(log or "").splitlines():
        line = raw.strip()
        if _EXC_LINE_RE.match(line):
            last = line
    return last


def blender_fail_summary(code: str, message: str, *, extra: str = "", log_tail: str = "") -> str:
    """LLM-facing execute failure: exception first, then marker message, then log tail."""
    headline = blender_exception_headline(log_tail)
    head = f"{code}: {headline}. {message}" if headline else f"{code}: {message}"
    extra = str(extra or "").strip()
    if extra:
        if head[-1:] not in ".!?:":
            head = f"{head}."
        head = f"{head} {extra}"
    snippet = str(log_tail)[-900:] if log_tail else ""
    if snippet:
        return f"{head} Blender log tail:\n{snippet}"
    return head


@dataclass
class ExecutionResult:
    """Outcome of an isolated Blender script before publication."""

    ok: bool
    stdout: str = ""
    stderr: str = ""
    duration_ms: int = 0
    error_code: str | None = None
    error_message: str | None = None
