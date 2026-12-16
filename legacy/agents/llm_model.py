"""Request one tool decision and record public usage metadata."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openai import OpenAI

from agents.prompt_contracts import extract_rationale
from providers.openai_compat import is_deepseek_api, reasoning_request_kwargs


@dataclass
class ToolDecision:
    tool: str
    arguments: dict[str, Any]
    thought: str = ""


@dataclass
class LLMCallRecord:
    """Usage and outcome of one model request."""

    round_index: int
    model: str
    ok: bool
    latency_ms: int
    thought: str = ""
    tool: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_content: str | None = None
    finish_reason: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    reasoning_mode: str = ""
    error: str | None = None


class LLMDecisionModel:

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://openrouter.ai/api/v1",
        model: str,
        max_retries: int = 1,
        max_completion_tokens: int = 2048,
        temperature: float = 0.2,
        log_dir: Path | None = None,
        reasoning_effort: str = "minimal",
        timeout_seconds: float = 300.0,
    ):
        self.model = model
        self.base_url = str(base_url)
        self.max_retries = max(0, int(max_retries))
        self.max_completion_tokens = max_completion_tokens
        self.temperature = temperature
        self.reasoning_effort = str(reasoning_effort or "minimal")
        self.log_dir = Path(log_dir) if log_dir else None
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            max_retries=0,
            timeout=float(timeout_seconds),
        )
        self.records: list[LLMCallRecord] = []
        self._round = 0
        self._record_lock = threading.RLock()
        self._local = threading.local()

    def last_record(self) -> LLMCallRecord | None:
        """Return the latest call made by the current worker thread."""
        return getattr(self._local, "last_record", None)

    def _reserve_round(self) -> int:
        with self._record_lock:
            round_index = self._round
            self._round += 1
            return round_index

    def _save_record(
        self,
        record: LLMCallRecord,
        *,
        resp_dump: dict[str, Any] | None,
    ) -> None:
        self._local.last_record = record
        with self._record_lock:
            self.records.append(record)
            self._persist(record, resp_dump=resp_dump)

    def decide(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ToolDecision:
        round_index = self._reserve_round()
        last_err: Exception | None = None
        attempts = 1 + self.max_retries
        fallback_non_thinking = False
        for attempt in range(attempts):
            t0 = time.perf_counter()
            resp_dump: dict[str, Any] | None = None
            response_finish_reason: str | None = None
            response_usage: dict[str, Any] = {}
            reasoning_mode = (
                "non_thinking" if fallback_non_thinking else self.reasoning_effort
            )
            try:
                create_kwargs: dict[str, Any] = {
                    "model": self.model,
                    "messages": messages,
                    "tools": tools,
                    "temperature": self.temperature,
                    "max_tokens": self.max_completion_tokens,
                }
                is_deepseek = is_deepseek_api(base_url=self.base_url)
                # DeepSeek thinking mode rejects an explicit tool_choice. The
                # bounded non-thinking fallback can safely require a tool.
                if is_deepseek and fallback_non_thinking:
                    create_kwargs["tool_choice"] = "required"
                elif not is_deepseek:
                    create_kwargs["tool_choice"] = (
                        "required" if attempt == 0 else "auto"
                    )
                create_kwargs.update(
                    reasoning_request_kwargs(
                        effort=self.reasoning_effort,
                        base_url=self.base_url,
                        enabled=not fallback_non_thinking,
                    )
                )
                from native3d.runtime.inference import complete
                resp = complete(self.client, create_kwargs)
                resp_dump = _safe_dump(resp)
                response_finish_reason, response_usage = _response_metadata(resp)
                latency_ms = int((time.perf_counter() - t0) * 1000)
                decision, record = self._parse_response(
                    resp,
                    latency_ms=latency_ms,
                    round_index=round_index,
                    reasoning_mode=reasoning_mode,
                )
                from native3d.runtime.protocol import validate_decision
                validate_decision(decision, tools)
                self._save_record(record, resp_dump=resp_dump)
                return decision
            except Exception as e:  # noqa: BLE001
                last_err = e
                latency_ms = int((time.perf_counter() - t0) * 1000)
                record = LLMCallRecord(
                    round_index=round_index,
                    model=self.model,
                    ok=False,
                    latency_ms=latency_ms,
                    finish_reason=response_finish_reason,
                    usage=response_usage,
                    reasoning_mode=reasoning_mode,
                    error=f"attempt={attempt + 1}/{attempts}: {e}",
                )
                self._save_record(record, resp_dump=resp_dump)
                if attempt + 1 >= attempts:
                    break
                output_failure = isinstance(e, ValueError) or (
                    response_finish_reason == "length"
                )
                if output_failure:
                    if fallback_non_thinking:
                        break
                    fallback_non_thinking = True
                else:
                    time.sleep(3.0)
        raise RuntimeError(f"LLM decide failed after {attempts} attempt(s): {last_err}")

    def _parse_response(
        self,
        resp: Any,
        *,
        latency_ms: int,
        round_index: int,
        reasoning_mode: str,
    ) -> tuple[ToolDecision, LLMCallRecord]:
        choice = resp.choices[0]
        msg = choice.message
        content = getattr(msg, "content", None) or ""
        tool_calls = getattr(msg, "tool_calls", None) or []
        _, usage = _response_metadata(resp)

        if not tool_calls and getattr(msg, "function_call", None):
            fc = msg.function_call
            tool_calls = [
                type(
                    "TC",
                    (),
                    {
                        "function": type(
                            "F",
                            (),
                            {"name": fc.name, "arguments": fc.arguments},
                        )()
                    },
                )()
            ]

        if not tool_calls:
            refusal = getattr(msg, "refusal", None)
            finish = getattr(choice, "finish_reason", None)
            raise ValueError(
                f"LLM returned no tool_calls. finish_reason={finish!r} "
                f"refusal={refusal!r} content={content[:500]!r}"
            )

        if len(tool_calls) != 1:
            raise ValueError("Expected exactly one specialist tool call")
        tc = tool_calls[0]
        name = tc.function.name
        raw_args = tc.function.arguments or "{}"
        try:
            args = json.loads(raw_args)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid tool arguments JSON: {raw_args[:400]}") from e
        if not isinstance(args, dict):
            raise ValueError(f"Tool arguments must be object, got {type(args)}")

        rationale = extract_rationale(args)
        model_note = str(content).strip() if content else ""
        thought = rationale or model_note

        decision = ToolDecision(tool=name, arguments=args, thought=thought[:2000])
        record = LLMCallRecord(
            round_index=round_index,
            model=self.model,
            ok=True,
            latency_ms=latency_ms,
            thought=thought[:2000],
            tool=name,
            arguments=args,
            raw_content=str(content)[:4000] if content else None,
            finish_reason=getattr(choice, "finish_reason", None),
            usage=usage,
            reasoning_mode=reasoning_mode,
        )
        return decision, record

    def _persist(self, record: LLMCallRecord, resp_dump: dict[str, Any] | None) -> None:
        if self.log_dir is None:
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        path = self.log_dir / "llm_rounds.jsonl"
        payload = {
            "round_index": record.round_index,
            "model": record.model,
            "ok": record.ok,
            "latency_ms": record.latency_ms,
            "thought": record.thought,
            "tool": record.tool,
            "arguments": record.arguments,
            "raw_content": record.raw_content,
            "finish_reason": record.finish_reason,
            "usage": record.usage,
            "reasoning_mode": record.reasoning_mode,
            "error": record.error,
        }
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        if resp_dump is not None:
            (self.log_dir / f"llm_raw_round_{record.round_index:02d}.json").write_text(
                json.dumps(resp_dump, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )


def load_api_key(path=None):
    """Native project: credentials only from process environment, never source files."""
    import os
    value = os.environ.get("NATIVE3D_API_KEY", "")
    if not value:
        raise ValueError("Set NATIVE3D_API_KEY for specialist model calls")
    return value


def _safe_dump(resp: Any) -> dict[str, Any]:
    try:
        return resp.model_dump()
    except Exception:  # noqa: BLE001
        return {"repr": repr(resp)[:4000]}


def _response_metadata(resp: Any) -> tuple[str | None, dict[str, Any]]:
    finish_reason = None
    choices = getattr(resp, "choices", None) or []
    if choices:
        finish_reason = getattr(choices[0], "finish_reason", None)
    usage_obj = getattr(resp, "usage", None)
    if usage_obj is None:
        return finish_reason, {}
    if hasattr(usage_obj, "model_dump"):
        usage = dict(usage_obj.model_dump())
    elif isinstance(usage_obj, dict):
        usage = dict(usage_obj)
    else:
        usage = {
            key: value
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
            if (value := getattr(usage_obj, key, None)) is not None
        }
        details = getattr(usage_obj, "completion_tokens_details", None)
        if details is not None:
            if hasattr(details, "model_dump"):
                details = details.model_dump()
            if isinstance(details, dict):
                usage["completion_tokens_details"] = dict(details)
    return finish_reason, usage
