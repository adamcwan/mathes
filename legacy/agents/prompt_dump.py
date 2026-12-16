"""Format local tool transcripts with inline image payloads removed."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _redact_content_part(part: Any) -> Any:
    if not isinstance(part, dict):
        return part
    if part.get("type") == "image_url":
        url = ""
        img = part.get("image_url")
        if isinstance(img, dict):
            url = str(img.get("url") or "")
        kind = "data_url" if url.startswith("data:") else "url"
        b64_len = 0
        mime = None
        if url.startswith("data:") and ";base64," in url:
            header, b64 = url.split(";base64,", 1)
            mime = header.replace("data:", "") or None
            b64_len = len(b64)
        return {
            "type": "image_url",
            "image_url": {
                "redacted": True,
                "kind": kind,
                "mime": mime,
                "base64_chars": b64_len,
                "url_prefix": url[:48] if url and not url.startswith("data:") else None,
            },
        }
    return part


def redact_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        item = {"role": m.get("role"), "content": m.get("content")}
        content = item["content"]
        if isinstance(content, list):
            item["content"] = [_redact_content_part(p) for p in content]
        out.append(item)
    return out


def messages_to_readable_md(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> str:
    lines: list[str] = ["# Prompt dump (images redacted)\n"]
    for m in messages:
        role = m.get("role")
        lines.append(f"## role={role}\n")
        content = m.get("content")
        if isinstance(content, str):
            lines.append("```text")
            lines.append(content)
            lines.append("```\n")
        elif isinstance(content, list):
            for i, part in enumerate(content):
                if isinstance(part, dict) and part.get("type") == "text":
                    lines.append(f"### text part {i}\n")
                    lines.append("```text")
                    lines.append(str(part.get("text", "")))
                    lines.append("```\n")
                elif isinstance(part, dict) and part.get("type") == "image_url":
                    meta = part.get("image_url") or {}
                    lines.append(
                        f"### image part {i}\n"
                        f"- redacted={meta.get('redacted')}\n"
                        f"- mime={meta.get('mime')}\n"
                        f"- base64_chars={meta.get('base64_chars')}\n"
                    )
                else:
                    lines.append(f"### part {i}\n```json\n{json.dumps(part, ensure_ascii=False)}\n```\n")
        else:
            lines.append(f"```json\n{json.dumps(content, ensure_ascii=False)}\n```\n")

    lines.append("## tools= (function schemas)\n")
    lines.append(
        "_Note: LLM API receives full JSON Schema in the `tools` parameter; "
        "summaries below are for human review._\n"
    )
    for t in tools:
        fn = (t.get("function") or {}) if isinstance(t, dict) else {}
        lines.append(f"### `{fn.get('name')}`\n")
        lines.append(f"**description:** {fn.get('description')}\n")
        params = fn.get("parameters")
        if params:
            lines.append("**parameters (JSON Schema):**")
            lines.append("```json")
            lines.append(json.dumps(params, ensure_ascii=False, indent=2))
            lines.append("```\n")
    lines.append("")
    return "\n".join(lines)
