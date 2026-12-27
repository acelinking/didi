from __future__ import annotations

import os
import re
import subprocess

import httpx

from .models import Located


class LocationError(RuntimeError):
    pass


_cached: Located | None = None

_WINDOWS_SCRIPT = r"""
Add-Type -AssemblyName System.Device
$w = New-Object System.Device.Location.GeoCoordinateWatcher
$w.Start()
$deadline = (Get-Date).AddSeconds(8)
while ((Get-Date) -lt $deadline -and $w.Position.Location.IsUnknown) {
    Start-Sleep -Milliseconds 300
}
$p = $w.Position
if (-not $p.Location.IsUnknown) {
    Write-Output ("LAT=" + $p.Location.Latitude + ";LON=" + $p.Location.Longitude)
}
$w.Stop()
"""


def _parse_pair(value: str) -> tuple[float, float]:
    parts = [part.strip() for part in value.replace("，", ",").split(",")]
    if len(parts) != 2:
        raise LocationError("坐标格式应为：经度,纬度，例如 120.728606,31.328687")
    try:
        first, second = float(parts[0]), float(parts[1])
    except ValueError as exc:
        raise LocationError("坐标必须是数字，例如 120.728606,31.328687") from exc

    # 兼容误写成「纬度,经度」的情况
    if abs(first) <= 90 and abs(second) > 90:
        first, second = second, first

    lng, lat = first, second
    if not (-180 <= lng <= 180 and -90 <= lat <= 90):
        raise LocationError(f"坐标超出范围：经度 {lng}，纬度 {lat}")
    if lng == 0 and lat == 0:
        raise LocationError("定位结果无效（0,0），请设置 DIDI_FIXED_LOCATION")
    return lng, lat


def _windows_location() -> Located | None:
    if os.name != "nt":
        return None
    try:
        completed = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", _WINDOWS_SCRIPT],
            capture_output=True,
            text=True,
            timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired):
        return None

    match = re.search(r"LAT=([-\d.]+);LON=([-\d.]+)", completed.stdout or "")
    if not match:
        return None
    try:
        lat, lng = float(match.group(1)), float(match.group(2))
    except ValueError:
        return None
    if lng == 0 and lat == 0:
        return None
    return Located(lng=lng, lat=lat, city=None, source="Windows 系统定位")


def _ip_location(timeout: float) -> Located | None:
    endpoints = (
        (
            "http://ip-api.com/json/?lang=zh-CN&fields=status,message,lat,lon,city",
            lambda data: (
                float(data["lat"]),
                float(data["lon"]),
                data.get("city"),
            )
            if data.get("status") == "success"
            else None,
        ),
        (
            "https://ipapi.co/json/",
            lambda data: (
                float(data["latitude"]),
                float(data["longitude"]),
                data.get("city"),
            )
            if data.get("latitude") is not None and data.get("longitude") is not None
            else None,
        ),
    )

    for url, parser in endpoints:
        try:
            response = httpx.get(url, timeout=timeout, follow_redirects=True)
            response.raise_for_status()
            parsed = parser(response.json())
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            continue
        if not parsed:
            continue
        lat, lng, city = parsed
        if lng == 0 and lat == 0:
            continue
        return Located(lng=lng, lat=lat, city=city, source=f"IP 定位（{url.split('/')[2]}）")
    return None


def resolve_location(
    explicit: str | None = None,
    fixed: str | None = None,
    ip_timeout: float = 4.0,
    allow_server: bool = True,
) -> Located:
    """读取定位坐标。

    explicit 是终端设备随请求传入的坐标；allow_server=False 时禁止使用
    服务器自身的系统定位/IP 定位，避免把服务器的位置当成用户位置。
    """

    if explicit:
        lng, lat = _parse_pair(explicit)
        return Located(lng=lng, lat=lat, city=None, source="终端设备定位")

    if not allow_server:
        raise LocationError(
            "未收到终端设备的定位坐标。请在请求中携带 device_location=经度,纬度，"
            "或让用户提供出发地名称。"
        )

    if fixed:
        lng, lat = _parse_pair(fixed)
        return Located(lng=lng, lat=lat, city=None, source="DIDI_FIXED_LOCATION")

    global _cached
    if _cached:
        return _cached

    located = _windows_location()
    if located:
        _cached = located
        return located

    located = _ip_location(ip_timeout)
    if located:
        _cached = located
        return located

    raise LocationError(
        "无法获取当前位置。请设置环境变量 DIDI_FIXED_LOCATION=经度,纬度，"
        "或使用 --device-location 120.728606,31.328687"
    )