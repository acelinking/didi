"""腾讯位置服务地点搜索：滴滴 MCP 地图工具配额耗尽时的替代数据源。

只做一件事——把关键词变成 POI 列表（名称/地址/经纬度），交给 parse_places 统一打分排序。
签名有两个坑，必须照下面写：
1. 参数按参数名升序、用「未编码的原始值」拼串算 md5，末尾直接接 SK；
2. 请求时参数也必须按同样的升序发送、sig 放 query 里，乱序或放 header 一律 111 签名失败。
"""

from __future__ import annotations

import hashlib
from typing import Any

import httpx

_SEARCH_PATH = "/ws/place/v1/search"
_BASE = "https://apis.map.qq.com"


class TencentPlaceError(RuntimeError):
    pass


class TencentPlaces:
    """地点搜索客户端；未配置 key/SK 时 available 为 False。"""

    def __init__(self, key: str | None, sk: str | None, timeout: float = 6.0) -> None:
        self.key = (key or "").strip()
        self.sk = (sk or "").strip()
        self._client = httpx.Client(timeout=timeout, trust_env=False)

    @property
    def available(self) -> bool:
        return bool(self.key and self.sk)

    @classmethod
    def from_settings(cls, settings: Any) -> "TencentPlaces":
        return cls(
            getattr(settings, "tencent_lbs_key", None),
            getattr(settings, "tencent_lbs_sk", None),
            timeout=min(8.0, float(getattr(settings, "http_timeout", 30.0))),
        )

    @staticmethod
    def _sig(path: str, params: dict[str, Any], sk: str) -> str:
        raw = "&".join(f"{key}={params[key]}" for key in sorted(params))
        return hashlib.md5(f"{path}?{raw}{sk}".encode("utf-8")).hexdigest()

    @staticmethod
    def _boundary(city: str | None, near: str | None) -> str:
        """near 是 "lng,lat"；腾讯 nearby 要求「纬度,经度,半径」。

        有城市就按城市搜：nearby 会把搜索圈死在设备周边，用户说的是"苏州火车站"
        这类市域名时反而搜不到（实测只回附近的小 POI）。
        """

        clean_city = (city or "").rstrip("市").strip()
        if clean_city:
            return f"region({clean_city},0)"
        if near and "," in near:
            parts = [item.strip() for item in near.split(",", 1)]
            if len(parts) == 2 and all(parts):
                return f"nearby({parts[1]},{parts[0]},800)"
        return "region(全国,0)"

    def search(
        self, keywords: str, city: str | None = None, near: str | None = None
    ) -> list[dict[str, Any]]:
        if not self.available:
            raise TencentPlaceError("未配置 TENCENT_LBS_KEY / TENCENT_LBS_SecretKey")
        params = {
            "boundary": self._boundary(city, near),
            "keyword": keywords,
            "key": self.key,
            "page_size": 10,
        }
        ordered = {key: params[key] for key in sorted(params)}
        sig = self._sig(_SEARCH_PATH, ordered, self.sk)
        response = self._client.get(
            _BASE + _SEARCH_PATH, params={**ordered, "sig": sig}
        )
        response.raise_for_status()
        data = response.json()
        status = data.get("status")
        if status != 0:
            raise TencentPlaceError(
                f"腾讯地点搜索失败 status={status} {data.get('message')}"
            )

        items: list[dict[str, Any]] = []
        for entry in data.get("data") or []:
            location = entry.get("location") or {}
            lng, lat = location.get("lng"), location.get("lat")
            if lng is None or lat is None:
                continue
            ad_info = entry.get("ad_info") or {}
            items.append(
                {
                    "name": str(entry.get("title") or ""),
                    "address": str(entry.get("address") or ""),
                    "location": {"lng": lng, "lat": lat},
                    "city": ad_info.get("city") or None,
                }
            )
        return items
