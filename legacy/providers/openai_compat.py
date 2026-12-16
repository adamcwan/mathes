"""Small request-shape helpers for OpenAI-compatible providers."""

from __future__ import annotations

from typing import Any


def _base_url_text(*, base_url: str | None = None, client: Any = None) -> str:
    if base_url:
        return str(base_url).strip().lower()
    return str(getattr(client, "base_url", "") or "").strip().lower()


def is_deepseek_api(*, base_url: str | None = None, client: Any = None) -> bool:
    return "api.deepseek.com" in _base_url_text(base_url=base_url, client=client)


def reasoning_request_kwargs(
    *,
    effort: str,
    base_url: str | None = None,
    client: Any = None,
    enabled: bool = True,
) -> dict[str, Any]:
    """Return provider-specific thinking controls for Chat Completions."""
    normalized_effort = str(effort or "minimal").strip().lower()
    if normalized_effort in {"disabled", "none", "off"}:
        enabled = False
    if is_deepseek_api(base_url=base_url, client=client):
        if not enabled:
            return {"extra_body": {"thinking": {"type": "disabled"}}}
        return {
            "extra_body": {
                "thinking": {"type": "enabled"},
                "reasoning_effort": normalized_effort,
            }
        }
    if not enabled:
        return {}
    return {
        "extra_body": {
            "reasoning": {"effort": normalized_effort},
        }
    }
