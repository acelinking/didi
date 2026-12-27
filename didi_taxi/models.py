from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Action(str, Enum):
    """用户意图对应的动作。"""

    RIDE = "ride"
    ESTIMATE = "estimate"
    QUERY = "query_order"
    CANCEL = "cancel_order"
    UNKNOWN = "unknown"


@dataclass
class Intent:
    """LLM 解析出的意图与槽位，只描述"要做什么"，不包含任何执行动作。"""

    action: Action = Action.UNKNOWN
    origin: str | None = None
    destination: str | None = None
    city: str | None = None
    product_preference: str | None = None
    order_id: str | None = None
    missing: list[str] = field(default_factory=list)
    clarification: str | None = None
    source: str = "llm"
    raw_text: str = ""

    def to_dict(self) -> dict:
        return {
            "action": self.action.value,
            "origin": self.origin,
            "destination": self.destination,
            "city": self.city,
            "product_preference": self.product_preference,
            "order_id": self.order_id,
            "missing": self.missing,
            "clarification": self.clarification,
            "source": self.source,
        }


@dataclass(frozen=True)
class Place:
    name: str
    address: str
    lng: str
    lat: str
    city: str | None = None

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "address": self.address,
            "lng": self.lng,
            "lat": self.lat,
            "city": self.city,
        }


@dataclass(frozen=True)
class ProductOption:
    name: str
    category: str
    price: float | None = None
    coupon_price: float | None = None

    @property
    def effective_price(self) -> float:
        if self.coupon_price is not None:
            return self.coupon_price
        if self.price is not None:
            return self.price
        return float("inf")

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "category": self.category,
            "price": self.price,
            "coupon_price": self.coupon_price,
        }


@dataclass
class Estimate:
    products: list[ProductOption] = field(default_factory=list)
    trace_id: str | None = None
    raw: str = ""


@dataclass
class OrderResult:
    order_id: str | None
    status: str | None
    raw: str


@dataclass
class Located:
    """定位结果。"""

    lng: float
    lat: float
    city: str | None = None
    source: str = "unknown"