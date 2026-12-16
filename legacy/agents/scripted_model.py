"""A tool selection returned to the Creator loop."""
from dataclasses import dataclass
from typing import Any


@dataclass
class ScriptedDecision:

    tool: str
    arguments: dict[str, Any]
    thought: str = ""
