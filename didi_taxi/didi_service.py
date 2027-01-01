from __future__ import annotations

import json
import re
import sys
import time
from typing import Any

from .mcp_client import MCPClient
from .models import Estimate, OrderResult, Place, ProductOption
from .tencent_places import TencentPlaces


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

    # 地点搜索缓存：实测一轮对话里同一批词会被反复搜（"虹桥火车站"两种写法各搜
    # 两圈、加上"落客平台/进站口"共 9 次），单轮因此要 8.15 秒。地名不会几秒内
    # 改变，5 分钟内的同参查询直接命中缓存。
    _SEARCH_CACHE_TTL = 300.0
    _SEARCH_CACHE_MAX = 200
    _search_cache: dict[tuple[str, str, str], tuple[float, list[dict[str, Any]]]] = {}

    def __init__(
        self,
        client: MCPClient,
        tencent: TencentPlaces | None = None,
        provider: str = "didi",
    ) -> None:
        self.client = client
        self.tencent = tencent
        self.provider = (provider or "didi").strip().lower()

    def _cache_get(self, key: tuple[str, str, str]) -> list[dict[str, Any]] | None:
        hit = self._search_cache.get(key)
        if hit is None:
            return None
        stamp, items = hit
        if time.monotonic() - stamp > self._SEARCH_CACHE_TTL:
            self._search_cache.pop(key, None)
            return None
        return items

    def _cache_put(self, key: tuple[str, str, str], items: list[dict[str, Any]]) -> None:
        if len(self._search_cache) >= self._SEARCH_CACHE_MAX:
            self._search_cache.clear()
        self._search_cache[key] = (time.monotonic(), items)

    def search_place(self, keywords: str, city: str | None, near: str | None = None) -> list[Place]:
        if (
            self.provider in ("tencent", "auto")
            and self.tencent is not None
            and self.tencent.available
        ):
            cache_key = (keywords.strip(), (city or "").strip(), (near or "").strip())
            cached = self._cache_get(cache_key)
            if cached is not None:
                places = parse_places(
                    json.dumps({"data": cached}, ensure_ascii=False),
                    keyword=keywords,
                    city=city,
                )
                print(
                    f"[MAP] 腾讯搜索「{keywords}」命中缓存 {len(places)} 条",
                    file=sys.stderr,
                )
                return places
            try:
                items = self.tencent.search(keywords, city, near)
                self._cache_put(cache_key, items)
                places = parse_places(
                    json.dumps({"data": items}, ensure_ascii=False),
                    keyword=keywords,
                    city=city,
                )
                print(
                    f"[MAP] 腾讯搜索「{keywords}」命中 {len(places)} 条",
                    file=sys.stderr,
                )
                # 腾讯正常返回就到此为止：空结果是有效答案，不该再回头打滴滴的
                # maps_textsearch（那边配额耗尽会直接抛错，把整轮对话带崩）
                return places
            except Exception as exc:  # 腾讯源任何异常都不影响滴滴源兜底
                print(f"[MAP] 腾讯搜索「{keywords}」失败：{exc}", file=sys.stderr)
                if self.provider == "tencent":
                    raise
        arguments: dict[str, Any] = {"keywords": keywords, "city": city or "全国"}
        if near:
            arguments["location"] = near
        text = self.client.call_tool("maps_textsearch", arguments)
        return parse_places(text, keyword=keywords, city=city)

    def reverse_geocode(self, lng: str, lat: str) -> str | None:
        """尽力获取地址名；体验版不支持该工具时返回 None。"""

        info = self.reverse_geocode_info(lng, lat)
        return info.get("formatted_address") or None

    def reverse_geocode_info(self, lng: str, lat: str) -> dict[str, Any]:
        """逆地理编码的完整结果：地址、点位名、城市。

        只拿 formatted_address 会得到"苏州市江苏省苏州市吴中区…白塘路"这种
        带省份、城市重复的街道串：念出来又长又不是上车点。display_name 才是
        离坐标最近的楼栋/POI，address 则是后面找附近上车点的搜索词来源。
        """

        try:
            text = self.client.call_tool("maps_regeocode", {"location": f"{lng},{lat}"})
        except Exception:
            return {}
        if not text or any(word in text for word in ("不支持", "失败", "错误", "error")):
            return {}
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            line = text.strip()
            return {"formatted_address": line[:60]} if line and "\n" not in line else {}
        if isinstance(data, list):
            data = data[0] if data else {}
        if not isinstance(data, dict) or data.get("status") == "fail":
            return {}
        return {
            "address": str(data.get("address") or "").strip(),
            "address_all": str(data.get("address_all") or "").strip(),
            "display_name": str(data.get("display_name") or "").strip(),
            "formatted_address": str(
                data.get("formatted_address") or data.get("address") or ""
            ).strip(),
            "city": str(data.get("city") or "").strip() or None,
        }

    def nearby_places(
        self, lng: str, lat: str, keywords: str, radius: int = 500
    ) -> list[Place]:
        """定位点周边的 POI（maps_place_around），按距离由近到远。

        滴滴没有"推荐上车点"工具：逆地理编码只给一条街名，而一条街几百米到
        几公里长，根本不是一个上车点。能落到具体点位的只有周边搜索——
        小区的大门、停车场、公交站、商业街。
        """

        if not keywords:
            return []
        try:
            text = self.client.call_tool(
                "maps_place_around",
                {
                    "keywords": keywords,
                    "location": f"{lng},{lat}",
                    "max_distance": str(radius),
                },
            )
        except Exception:
            return []
        return parse_nearby_places(text, radius)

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


def parse_nearby_places(text: str, radius: int = 500) -> list[Place]:
    """解析周边搜索：只留搜索半径内的点，按距离由近到远。"""

    items = _unwrap_place_list(text)
    scored: list[tuple[float, int, Place]] = []
    for index, item in enumerate(items):
        location = item.get("location") or {}
        lng = location.get("lng", item.get("lng"))
        lat = location.get("lat", item.get("lat"))
        if lng is None or lat is None:
            continue
        try:
            distance = float(item.get("distance"))
        except (TypeError, ValueError):
            distance = float(radius)
        if radius and distance > radius:
            continue
        name = str(
            item.get("display_name") or item.get("name") or item.get("address") or ""
        ).strip()
        if not name:
            continue
        address = str(item.get("address_all") or item.get("address") or "")
        item_city = str(item.get("city") or "") or None
        scored.append(
            (
                distance,
                index,
                Place(name, address, _fmt_coord(lng), _fmt_coord(lat), item_city),
            )
        )

    scored.sort(key=lambda entry: (entry[0], entry[1]))
    return [entry[2] for entry in scored]
