"""Helper for Hermes' HTTP AI trade-decision endpoint."""

from __future__ import annotations

import json
import logging
from typing import Any, Optional, Tuple

from hermes_cli.ai_decision_models import TradeDecisionRequest, TradeDecisionResponse

_log = logging.getLogger(__name__)

_DECISION_FALLBACK = {
    "request_id": None,
    "decision": "WAIT",
    "stance": "NEUTRAL",
    "confidence": 0.0,
    "summary": "Model execution failed or produced invalid output; defaulting to WAIT/NEUTRAL.",
    "rationale": ["Fail-closed fallback engaged."],
    "risk_flags": ["model_unavailable_or_invalid"],
    "model_name": None,
    "fallback_used": True,
    "fallback_reason": None,
}


class TradeDecisionServiceError(RuntimeError):
    """Raised when the AI decision service cannot produce structured output."""


def _strip_code_fences(text: str) -> str:
    s = (text or "").strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].startswith("```"):
            return "\n".join(lines[1:-1]).strip()
    return s


def _coerce_payload(payload: dict[str, Any]) -> dict[str, Any]:
    coerced = dict(payload)

    # Accept common synonyms from model output while still enforcing the contract.
    if "decision" not in coerced and "action" in coerced:
        coerced["decision"] = coerced.pop("action")
    if "stance" not in coerced and "market_stance" in coerced:
        coerced["stance"] = coerced.pop("market_stance")
    if "stance" not in coerced and "bias" in coerced:
        coerced["stance"] = coerced.pop("bias")

    if isinstance(coerced.get("decision"), str):
        coerced["decision"] = coerced["decision"].strip().upper()
    if isinstance(coerced.get("stance"), str):
        coerced["stance"] = coerced["stance"].strip().upper()

    if isinstance(coerced.get("rationale"), str):
        coerced["rationale"] = [coerced["rationale"].strip()]
    if isinstance(coerced.get("risk_flags"), str):
        coerced["risk_flags"] = [coerced["risk_flags"].strip()]

    return coerced


def _extract_response_text(response: Any) -> str:
    if response is None:
        raise TradeDecisionServiceError("empty model response")
    if isinstance(response, str):
        return response

    for attr in ("output_text", "text"):
        value = getattr(response, attr, None)
        if isinstance(value, str) and value.strip():
            return value

    choices = getattr(response, "choices", None)
    if choices:
        first = choices[0]
        message = getattr(first, "message", None)
        if message is not None:
            content = getattr(message, "content", None)
            if isinstance(content, str) and content.strip():
                return content
            if isinstance(content, list):
                parts = []
                for block in content:
                    if isinstance(block, dict):
                        text = block.get("text")
                        if isinstance(text, str) and text.strip():
                            parts.append(text)
                    else:
                        text = getattr(block, "text", None)
                        if isinstance(text, str) and text.strip():
                            parts.append(text)
                if parts:
                    return "".join(parts)
        for attr in ("text", "output_text"):
            value = getattr(first, attr, None)
            if isinstance(value, str) and value.strip():
                return value

    output = getattr(response, "output", None)
    if isinstance(output, list):
        parts = []
        for item in output:
            content = getattr(item, "content", None)
            if isinstance(content, list):
                for block in content:
                    text = getattr(block, "text", None)
                    if isinstance(text, str) and text.strip():
                        parts.append(text)
            text = getattr(item, "text", None)
            if isinstance(text, str) and text.strip():
                parts.append(text)
        if parts:
            return "".join(parts)

    raise TradeDecisionServiceError(f"unsupported model response shape: {type(response).__name__}")


def _build_prompt(body: TradeDecisionRequest) -> tuple[str, str]:
    system_prompt = (
        "You are Hermes' trade decision engine. Return ONLY valid JSON. "
        "Do not use markdown, code fences, or prose outside JSON. "
        "Choose exactly one decision from BUY, SELL, WAIT and exactly one stance from BULLISH, BEARISH, NEUTRAL. "
        "If information is missing, contradictory, or unsafe, choose WAIT + NEUTRAL. "
        "Be conservative and fail closed."
    )
    user_prompt = json.dumps(
        {
            "request": body.dict(),
            "response_schema": {
                "request_id": "string|null",
                "decision": "BUY|SELL|WAIT",
                "stance": "BULLISH|BEARISH|NEUTRAL",
                "confidence": "number from 0.0 to 1.0",
                "summary": "short string",
                "rationale": ["short bullet strings"],
                "risk_flags": ["short strings"],
                "model_name": "string|null",
            },
        },
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    )
    return system_prompt, user_prompt


async def _invoke_trade_decision_model(body: TradeDecisionRequest) -> Tuple[str, Optional[str]]:
    """Call the configured auxiliary model and return its raw text output."""
    try:
        from agent.auxiliary_client import get_async_text_auxiliary_client
    except Exception as exc:  # pragma: no cover - import failure is environment-specific
        raise TradeDecisionServiceError(f"auxiliary client unavailable: {exc}") from exc

    client, model_name = get_async_text_auxiliary_client(task="trade_decision")
    if client is None:
        raise TradeDecisionServiceError("no auxiliary model client available")

    system_prompt, user_prompt = _build_prompt(body)
    try:
        response = await client.chat.completions.create(
            model=model_name or None,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
            max_tokens=512,
        )
    except Exception as exc:
        raise TradeDecisionServiceError(f"model execution failed: {exc}") from exc

    raw_text = _extract_response_text(response)
    return raw_text, model_name


def _fallback_response(body: TradeDecisionRequest, reason: str, model_name: Optional[str]) -> TradeDecisionResponse:
    return TradeDecisionResponse(**{
        **_DECISION_FALLBACK,
        "request_id": body.request_id,
        "model_name": model_name,
        "fallback_reason": reason,
    })


async def generate_trade_decision(body: TradeDecisionRequest) -> TradeDecisionResponse:
    """Generate a structured trade decision or fail closed to WAIT/NEUTRAL."""
    model_name: Optional[str] = None
    try:
        raw_text, model_name = await _invoke_trade_decision_model(body)
        cleaned = _strip_code_fences(raw_text)
        try:
            payload = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise TradeDecisionServiceError(f"invalid JSON output: {exc}") from exc
        if not isinstance(payload, dict):
            raise TradeDecisionServiceError("model output was not a JSON object")
        payload = _coerce_payload(payload)
        parsed = TradeDecisionResponse(**payload)
        copier = getattr(parsed, "model_copy", None)
        if callable(copier):
            return copier(update={
                "request_id": body.request_id,
                "model_name": model_name,
                "fallback_used": False,
                "fallback_reason": None,
            })
        return parsed.copy(update={
            "request_id": body.request_id,
            "model_name": model_name,
            "fallback_used": False,
            "fallback_reason": None,
        })
    except Exception as exc:
        _log.warning("trade-decision failed closed: %s", exc)
        return _fallback_response(body, str(exc), model_name)
