from __future__ import annotations

from typing import Any

from .llm import LLMClient
from .models import Action, Intent


class IntentParser:
    """意图识别的唯一入口：所有解析都交给 LLM，程序不做规则匹配。"""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def parse(self, text: str, context: dict[str, Any] | None = None) -> Intent:
        data = self.llm.parse_intent(text, context)
        return Intent(
            action=_to_action(data.get("action")),
            origin=data.get("origin"),
            destination=data.get("destination"),
            city=data.get("city"),
            product_preference=data.get("product_preference"),
            order_id=data.get("order_id"),
            missing=list(data.get("missing") or []),
            clarification=data.get("clarification"),
            source="llm",
            raw_text=text,
        )


def _to_action(value: str | None) -> Action:
    try:
        return Action(str(value))
    except ValueError:
        return Action.UNKNOWN