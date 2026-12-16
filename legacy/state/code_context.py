from __future__ import annotations

from typing import Any


def _as_entries(ledger: Any) -> list[dict[str, Any]]:
    if ledger is None:
        return []
    if isinstance(ledger, list):
        return [x for x in ledger if isinstance(x, dict)]
    # object with .entries / .history / .records
    for attr in ("entries", "history", "records", "items"):
        val = getattr(ledger, attr, None)
        if callable(val):
            try:
                val = val()
            except Exception:
                val = None
        if isinstance(val, list):
            return [x if isinstance(x, dict) else _entry_to_dict(x) for x in val]
    if hasattr(ledger, "model_dump"):
        dumped = ledger.model_dump()
        if isinstance(dumped, list):
            return [x for x in dumped if isinstance(x, dict)]
        if isinstance(dumped, dict):
            for key in ("entries", "history", "records"):
                if isinstance(dumped.get(key), list):
                    return [x for x in dumped[key] if isinstance(x, dict)]
    return []


def _entry_to_dict(obj: Any) -> dict[str, Any]:
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "model_dump"):
        return dict(obj.model_dump())
    return {
        "ok": bool(getattr(obj, "ok", getattr(obj, "success", False))),
        "code": str(getattr(obj, "code", "") or ""),
        "traceback": str(
            getattr(obj, "traceback", None)
            or getattr(obj, "error", None)
            or getattr(obj, "stderr", None)
            or ""
        ),
        "action_id": getattr(obj, "action_id", None),
        "intent": str(getattr(obj, "intent", "") or ""),
        "tool": str(getattr(obj, "tool", "") or ""),
    }


def _clip(text: str, max_chars: int) -> str:
    text = text or ""
    if len(text) <= max_chars:
        return text
    keep_head = max_chars // 2
    keep_tail = max_chars - keep_head - 24
    return text[:keep_head] + "\n# ... truncated ...\n" + text[-keep_tail:]


def _load_code_from_entry(e: dict[str, Any]) -> str:
    code = str(e.get("code") or e.get("script") or "")
    if code.strip():
        return code
    script_path = e.get("script_path")
    if script_path:
        try:
            from pathlib import Path

            p = Path(str(script_path))
            if p.is_file():
                return p.read_text(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            return ""
    return ""


def _entry_ok(e: dict[str, Any]) -> bool | None:
    if "ok" in e:
        return bool(e["ok"])
    if "success" in e:
        return bool(e["success"])
    status = str(e.get("status") or "").lower()
    if status in {"committed", "success", "ok", "pass"}:
        return True
    if status in {"failed", "error", "fail", "rolled_back", "rollback"}:
        return False
    if e.get("error_code"):
        return False
    return None


def extract_recent_code_context(
    ledger: Any,
    *,
    max_success: int = 2,
    max_failure: int = 1,
    char_budget: int = 4000,
    scope_label: str = "scene",
) -> dict[str, Any]:
    # Prefer CodeLedger.tail / _load if present
    if hasattr(ledger, "_load") and callable(ledger._load):
        try:
            raw = ledger._load()
            entries = [_entry_to_dict(x) for x in raw]
        except Exception:  # noqa: BLE001
            entries = _as_entries(ledger)
    else:
        entries = _as_entries(ledger)

    successes: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for e in reversed(entries):
        status = str(e.get("status") or "").lower()
        if status == "undone":
            continue
        ok = _entry_ok(e)
        if ok is None:
            continue
        code = _load_code_from_entry(e)
        if not code.strip():
            continue
        item = {
            "action_id": e.get("action_id") or e.get("id"),
            "intent": str(e.get("intent") or e.get("summary") or "")[:200],
            "tool": str(e.get("tool") or ""),
            "code": code,
            "traceback": str(
                e.get("traceback")
                or e.get("error")
                or e.get("stderr_tail")
                or e.get("stderr")
                or ""
            ),
        }
        if ok:
            if len(successes) < max_success:
                successes.append(item)
        else:
            if len(failures) < max_failure:
                failures.append(item)
        if len(successes) >= max_success and len(failures) >= max_failure:
            break

    # Allocate budget: failures first, then newest success
    remaining = char_budget
    rendered_fail: list[dict[str, Any]] = []
    for f in failures:
        # failures get up to 45% each (usually one)
        allot = max(400, int(char_budget * 0.45)) if max_failure <= 1 else remaining // 2
        allot = min(allot, remaining)
        block = {
            **f,
            "code": _clip(f["code"], max(200, allot - 200)),
            "traceback": _clip(f["traceback"], min(600, allot // 3)),
        }
        used = len(block["code"]) + len(block["traceback"])
        remaining -= used
        rendered_fail.append(block)

    rendered_ok: list[dict[str, Any]] = []
    if successes:
        per = max(300, remaining // max(1, len(successes)))
        for s in successes:
            allot = min(per, remaining)
            block = {
                **s,
                "code": _clip(s["code"], max(200, allot)),
                "traceback": "",
            }
            remaining -= len(block["code"])
            rendered_ok.append(block)

    return {
        "scope": scope_label,
        "successes": rendered_ok,
        "failures": rendered_fail,
        "char_budget": char_budget,
        "chars_used": char_budget - remaining,
    }


def format_code_context_markdown(ctx: dict[str, Any]) -> str:
    if not ctx:
        return ""
    lines = [f"## Recent Blender code ({ctx.get('scope', 'scene')})"]
    fails = ctx.get("failures") or []
    oks = ctx.get("successes") or []
    if not fails and not oks:
        lines.append("_No recent execute_code entries._")
        return "\n".join(lines)
    for f in fails:
        lines.append(
            f"### Last failure (action_id={f.get('action_id')}) "
            f"— {f.get('intent') or ''}"
        )
        lines.append("```python")
        lines.append(f.get("code") or "")
        lines.append("```")
        if f.get("traceback"):
            lines.append("Traceback / error:")
            lines.append("```")
            lines.append(f["traceback"])
            lines.append("```")
    for s in oks:
        lines.append(
            f"### Recent success (action_id={s.get('action_id')}) "
            f"— {s.get('intent') or ''}"
        )
        lines.append("```python")
        lines.append(s.get("code") or "")
        lines.append("```")
    return "\n".join(lines)
