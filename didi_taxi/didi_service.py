from __future__ import annotations

import json
import re
from typing import Any

from .mcp_client import MCPClient
from .models import Estimate, OrderResult, Place, ProductOption


class DidiServiceError(RuntimeError):
    pass


_PRICE_LINE = re.compile(
    r"^\s*\d+[.、]\s*(?P<name>[^:：\n]+?)\s*[:：]\s*约\s*"
    r"(?P<price>\d+(?:\.\d+)?)\s*元(?P<rest>[^\n]*)$"
)
_CATEGORY_LINE = re.compile(r"(?P<name>\S+?)\s*\(product_category[:：]\s*(?P<code>\d+)\)")
_COUPON = re.compile(r"券后约\s*(\d+(?:\.\d+)?)\s*元")
_CATEGORY = re.compile(r"品类代码[:：]\s*(\d+)")
_TRACE_ID = re.compile(r"预估流程ID[:：]\s*([0-9A-Za-z_-]+)")
_ORDER_ID_PATTERNS = (
    re.compile(r'"order_id"\s*:\s*"?([A-Za-z0-9_-]{6,})"?'),
    re.compile(r"订单(?:ID|id|号|编号)\s*[:：]?\s*([A-Za-z0-9_-]{6,})"),
    re.compile(r"\b([0-9a-f]{24,})\b"),
)
_STATUS_PATTERNS = (
    re.compile(r'"order_status"\s*:\s*"([^"]+)"'),
    re.compile(r"(?:订单)?状态\s*[:：]\s*([^\n,，;；]+)"),
)
_STATUS_HINTS = (
    ("匹配司机", "匹配司机中"),
    ("司机已接单", "司机已接单"),
    ("正在接驾", "司机接驾中"),
    ("行程中", "行程中"),
    ("已完成", "已完成"),
    ("已取消", "已取消"),
    ("已支付", "已支付"),
)


def _fmt_coord(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{number:.6f}".rstrip("0").rstrip(".")


def _unwrap_place_list(text: str) -> list[dict[str, Any]]:
    text = text.strip()
    if not text:
        return []
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("[")
        end = text.rfind("]")
        if start == -1 or end <= start:
            return []
        try:
            data = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return []

    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if isinstance(data, dict):
        for key in ("data", "pois", "results", "list"):
            value = data.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
    return []


def parse_places(text: str, keyword: str = "", city: str | None = None) -> list[Place]:
    """解析 maps_textsearch 的返回，并按匹配度排序。"""

    items = _unwrap_place_list(text)
    scored: list[tuple[int, int, Place]] = []
    for index, item in enumerate(items):
        location = item.get("location") or {}
        lng = location.get("lng", item.get("lng"))
        lat = location.get("lat", item.get("lat"))
        if lng is None or lat is None:
            continue
        name = (
            item.get("display_name")
            or item.get("name")
            or item.get("address_all")
            or item.get("address")
            or keyword
        )
        name = str(name)
        address = str(item.get("address_all") or item.get("address") or "")
        item_city = item.get("city")
        item_city = str(item_city) if item_city else None

        score = 0
        if keyword:
            if name == keyword:
                score += 100
            elif keyword in name:
                score += 60
            elif name in keyword:
                score += 50
            if keyword in address:
                score += 20
        if city and item_city and city.rstrip("市") in item_city:
            score += 15
        # 同分时保留接口原始顺序
        scored.append((-score, index, Place(name, address, _fmt_coord(lng), _fmt_coord(lat), item_city)))

    scored.sort(key=lambda entry: (entry[0], entry[1]))
    return [entry[2] for entry in scored]


def parse_estimate(text: str) -> Estimate:
    """解析 taxi_estimate 的文本结果（车型、价格、品类代码、预估流程 ID）。"""

    category_map = {
        match.group("name").strip(): match.group("code")
        for match in _CATEGORY_LINE.finditer(text)
    }
    products: list[ProductOption] = []
    seen: set[str] = set()
    for line in text.splitlines():
        match = _PRICE_LINE.search(line)
        if not match:
            continue
        name = match.group("name").strip()
        rest = match.group("rest") or ""
        category_match = _CATEGORY.search(rest) or _CATEGORY.search(line)
        category = (
            category_match.group(1)
            if category_match
            else category_map.get(name)
        )
        if not category or category in seen:
            continue
        coupon = _COUPON.search(rest)
        products.append(
            ProductOption(
                name=name,
                category=category,
                price=float(match.group("price")),
                coupon_price=float(coupon.group(1)) if coupon else None,
            )
        )
        seen.add(category)

    if not products:
        products = _parse_estimate_json(text)

    trace_match = _TRACE_ID.search(text)
    return Estimate(
        products=products,
        trace_id=trace_match.group(1) if trace_match else None,
        raw=text,
    )


def _parse_estimate_json(text: str) -> list[ProductOption]:
    """兜底：部分服务端可能直接返回 JSON。"""

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return []

    candidates: list[dict[str, Any]] = []
    if isinstance(data, list):
        candidates = [item for item in data if isinstance(item, dict)]
    elif isinstance(data, dict):
        for key in ("products", "data", "list", "options"):
            value = data.get(key)
            if isinstance(value, list):
                candidates = [item for item in value if isinstance(item, dict)]
                break

    result: list[ProductOption] = []
    for item in candidates:
        category = item.get("product_category") or item.get("category") or item.get("category_code")
        name = item.get("name") or item.get("product_name") or item.get("display_name")
        if category is None or not name:
            continue
        price = item.get("price") or item.get("estimate_price")
        coupon = item.get("coupon_price")
        result.append(
            ProductOption(
                name=str(name),
                category=str(category),
                price=float(price) if price is not None else None,
                coupon_price=float(coupon) if coupon is not None else None,
            )
        )
    return result


def extract_order_id(text: str) -> str | None:
    for pattern in _ORDER_ID_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group(1)
    return None


def extract_status(text: str) -> str | None:
    for pattern in _STATUS_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group(1).strip()
    for keyword, status in _STATUS_HINTS:
        if keyword in text:
            return status
    return None


class DidiService:
    """滴滴 MCP 工具的薄封装：负责参数拼装与结果解析。"""

    def __init__(self, client: MCPClient) -> None:
        self.client = client

    def search_place(self, keywords: str, city: str | None, near: str | None = None) -> list[Place]:
        arguments: dict[str, Any] = {"keywords": keywords, "city": city or "全国"}
        if near:
            arguments["location"] = near
        text = self.client.call_tool("maps_textsearch", arguments)
        return parse_places(text, keyword=keywords, city=city)

    def reverse_geocode(self, lng: str, lat: str) -> str | None:
        """尽力获取地址名；体验版不支持该工具时返回 None。"""

        try:
            text = self.client.call_tool("maps_regeocode", {"location": f"{lng},{lat}"})
        except Exception:
            return None
        if not text or any(word in text for word in ("不支持", "失败", "错误", "error")):
            return None
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            single_line = text.strip()
            return single_line[:60] if len(single_line) <= 60 and "\n" not in single_line else None
        return _find_address(data)

    def estimate(self, origin: Place, destination: Place) -> Estimate:
        text = self.client.call_tool(
            "taxi_estimate",
            {
                "from_lng": origin.lng,
                "from_lat": origin.lat,
                "from_name": origin.name,
                "to_lng": destination.lng,
                "to_lat": destination.lat,
                "to_name": destination.name,
            },
        )
        estimate = parse_estimate(text)
        if not estimate.products:
            raise DidiServiceError(f"未能解析车型预估结果：{text[:300]}")
        return estimate

    def create_order(
        self,
        product_category: str,
        estimate_trace_id: str,
        caller_car_phone: str | None = None,
    ) -> OrderResult:
        if not estimate_trace_id:
            raise DidiServiceError("缺少预估流程 ID，无法创建订单，请重新预估。")
        arguments: dict[str, Any] = {
            "product_category": product_category,
            "estimate_trace_id": estimate_trace_id,
        }
        if caller_car_phone:
            arguments["caller_car_phone"] = caller_car_phone
        text = self.client.call_tool("taxi_create_order", arguments)
        return OrderResult(extract_order_id(text), extract_status(text), text)

    def query_order(self, order_id: str | None = None) -> OrderResult:
        arguments: dict[str, Any] = {}
        if order_id:
            arguments["order_id"] = order_id
        text = self.client.call_tool("taxi_query_order", arguments)
        return OrderResult(extract_order_id(text) or order_id, extract_status(text), text)

    def cancel_order(self, order_id: str, reason: str | None = None) -> OrderResult:
        arguments: dict[str, Any] = {"order_id": order_id}
        if reason:
            arguments["reason"] = reason
        text = self.client.call_tool("taxi_cancel_order", arguments)
        return OrderResult(order_id, extract_status(text), text)


def _find_address(data: Any) -> str | None:
    keys = ("formatted_address", "address", "display_name", "regeocode", "name")
    if isinstance(data, dict):
        for key in keys:
            value = data.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        for value in data.values():
            found = _find_address(value)
            if found:
                return found
    elif isinstance(data, list):
        for item in data:
            found = _find_address(item)
            if found:
                return found
    return None