"""Unified ToolResult envelope for all 8 top-level tools."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from state.schemas import is_retryable


class ArtifactRef(BaseModel):
    kind: str
    path: str
    sha256: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


class ImageRef(BaseModel):
    path: str
    camera_id: str | None = None
    frame: int | None = None
    pass_name: str = "beauty"
    purpose: str | None = None


class StateChanges(BaseModel):
    checkpoint_id: int | None = None
    manifest_version: int | None = None
    run_state_version: int | None = None
    assets_created: list[str] = Field(default_factory=list)
    assets_modified: list[str] = Field(default_factory=list)
    manifest_diff_summary: str | None = None


class ToolError(BaseModel):
    code: str
    message: str
    retryable: bool = False
    details: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def of(cls, code: str, message: str, **details: Any) -> "ToolError":
        return cls(
            code=code,
            message=message,
            retryable=is_retryable(code),
            details=details,
        )


class ToolFailure(Exception):
    """Exception carrying a structured ToolError."""

    def __init__(self, error: ToolError):
        super().__init__(f"{error.code}: {error.message}")
        self.error = error

    @classmethod
    def of(cls, code: str, message: str, **details: Any) -> "ToolFailure":
        return cls(ToolError.of(code, message, **details))


class PaginationMeta(BaseModel):
    cursor: str | None = None
    next_cursor: str | None = None
    page_size: int
    total_estimate: int | None = None
    truncated: bool = False


class ToolResult(BaseModel):
    ok: bool
    tool: str
    action_id: int | None = None
    summary: str
    artifacts: list[ArtifactRef] = Field(default_factory=list)
    state_changes: StateChanges = Field(default_factory=StateChanges)
    images: list[ImageRef] = Field(default_factory=list)
    data: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    error: ToolError | None = None
    pagination: PaginationMeta | None = None

    def clamp_summary(self, max_chars: int = 800) -> "ToolResult":
        if len(self.summary) > max_chars:
            self.summary = self.summary[: max_chars - 3] + "..."
        return self


def to_mcp_response(result: ToolResult) -> dict[str, Any]:
    result.clamp_summary()
    output: dict[str, Any] = {
        "text": [result.summary],
        "tool_result": result.model_dump(mode="json"),
    }
    if result.error:
        output["text"].append(f"{result.error.code}: {result.error.message}")
    if result.images:
        output["image"] = [img.path for img in result.images]
    return {
        "status": "success" if result.ok else "error",
        "output": output,
    }
