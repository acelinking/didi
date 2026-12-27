from __future__ import annotations

import itertools
import json
import sys
import threading
import time
from typing import Any

import httpx


class MCPError(RuntimeError):
    """MCP 调用失败。"""


class MCPClient:
    """极简 MCP Streamable HTTP 客户端。

    只实现本项目需要的 initialize / tools/call，不引入 Agent 框架。
    刻意不对 tools/call 做重试：下单接口重复调用可能产生重复订单。
    """

    def __init__(self, url: str, timeout: float = 30.0) -> None:
        self._url = url
        self._ids = itertools.count(1)
        self._http = httpx.Client(timeout=timeout)
        self._initialized = False
        self._session_id: str | None = None
        self._protocol_version = "2025-06-18"
        # 交互模式下会有后台线程轮询订单，串行化底层 HTTP 调用。
        self._lock = threading.RLock()

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "MCPClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ HTTP
    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": self._protocol_version,
        }
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        return headers

    def _post(self, payload: dict[str, Any]) -> tuple[dict[str, Any], httpx.Response]:
        try:
            response = self._http.post(self._url, headers=self._headers(), json=payload)
        except httpx.HTTPError as exc:
            raise MCPError(f"无法连接滴滴 MCP 服务：{exc}") from exc

        session_id = response.headers.get("mcp-session-id")
        if session_id:
            self._session_id = session_id

        content_type = response.headers.get("content-type", "")
        if "text/event-stream" in content_type:
            message = self._parse_sse(response.text, payload.get("id"))
        else:
            try:
                message = response.json()
            except ValueError as exc:
                snippet = response.text.strip()[:300]
                raise MCPError(f"MCP 返回非 JSON（HTTP {response.status_code}）：{snippet}") from exc

        error = message.get("error")
        if error:
            code = error.get("code")
            text = error.get("message") or str(error)
            hint = ""
            if code == -32010:
                hint = "（体验版查询/取消订单需要提供订单 ID）"
            raise MCPError(f"{text}{hint} (code={code})")
        if response.status_code >= 400:
            raise MCPError(f"MCP HTTP {response.status_code}：{response.text[:300]}")
        return message, response

    @staticmethod
    def _parse_sse(text: str, request_id: Any) -> dict[str, Any]:
        """解析 SSE 流，取与请求 id 匹配的 JSON-RPC 消息。"""

        blocks = text.replace("\r\n", "\n").split("\n\n")
        fallback: dict[str, Any] | None = None
        for block in blocks:
            data_lines = [
                line[5:].strip()
                for line in block.split("\n")
                if line.startswith("data:")
            ]
            if not data_lines:
                continue
            try:
                message = json.loads("\n".join(data_lines))
            except json.JSONDecodeError:
                continue
            if message.get("id") == request_id:
                return message
            fallback = fallback or message
        if fallback is not None:
            return fallback
        raise MCPError("SSE 响应中没有可解析的 JSON-RPC 消息")

    # ------------------------------------------------------------------- MCP
    def _initialize(self) -> None:
        payload = {
            "jsonrpc": "2.0",
            "id": next(self._ids),
            "method": "initialize",
            "params": {
                "protocolVersion": self._protocol_version,
                "capabilities": {},
                "clientInfo": {"name": "didi-taxi-cli", "version": "0.1.0"},
            },
        }
        last_error: Exception | None = None
        for attempt in range(2):
            try:
                message, _ = self._post(payload)
                result = message.get("result") or {}
                self._protocol_version = result.get("protocolVersion") or self._protocol_version
                break
            except MCPError as exc:
                last_error = exc
                if attempt == 0:
                    time.sleep(0.5)
        else:
            raise last_error or MCPError("MCP 初始化失败")

        # 部分服务端会返回 202 且无响应体，这里失败不影响后续调用。
        try:
            self._post({"jsonrpc": "2.0", "method": "notifications/initialized"})
        except MCPError:
            pass
        self._initialized = True

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        with self._lock:
            if not self._initialized:
                self._initialize()

            payload = {
                "jsonrpc": "2.0",
                "id": next(self._ids),
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments or {}},
            }
            started = time.perf_counter()
            try:
                message, _ = self._post(payload)
            finally:
                print(
                    f"[MCP] {name} {time.perf_counter() - started:.2f}s",
                    file=sys.stderr,
                )
            result = message.get("result") or {}

            parts = [
                item.get("text") or ""
                for item in result.get("content") or []
                if item.get("type") == "text"
            ]
            text = "\n".join(part for part in parts if part).strip()
            if result.get("isError"):
                raise MCPError(text or f"工具 {name} 返回错误")
            return text