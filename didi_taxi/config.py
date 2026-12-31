from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

DIDI_SERVER_NAMES = {
    "sandbox": "didi-mcp-sandbox",
    "prod": "didi-mcp",
}


class ConfigError(RuntimeError):
    pass


def _mcp_config_candidates() -> list[Path]:
    appdata = os.environ.get("APPDATA")
    paths: list[Path] = []
    if appdata:
        paths.append(Path(appdata) / "Trae CN" / "User" / "mcp.json")
    home = Path.home()
    paths.extend(
        [
            home / ".trae-cn" / "mcp.json",
            home / ".trae" / "mcp.json",
            Path.cwd() / ".trae" / "mcp.json",
        ]
    )
    return paths


def discover_mcp_url(env: str = "sandbox") -> str:
    """优先读取环境变量，其次复用本机 Trae 的 MCP 配置，避免把 key 写进代码。"""

    env_key = "DIDI_MCP_URL" if env == "sandbox" else "DIDI_PROD_MCP_URL"
    if os.environ.get(env_key):
        return os.environ[env_key].strip()

    server_name = DIDI_SERVER_NAMES.get(env)
    if not server_name:
        raise ConfigError(f"未知环境：{env}，可选 sandbox / prod")

    for path in _mcp_config_candidates():
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        server = (data.get("mcpServers") or {}).get(server_name) or {}
        url = (server.get("url") or "").strip()
        if url:
            return url

    raise ConfigError(
        f"未找到滴滴 MCP 服务（{server_name}）。请设置环境变量 {env_key}，"
        f"或在 Trae 的 mcp.json 中配置该服务。"
    )


def _dotenv_candidates() -> list[Path]:
    candidates = [
        Path.cwd() / ".env",
        Path(__file__).resolve().parent.parent / ".env",
    ]
    unique: list[Path] = []
    for path in candidates:
        if path not in unique:
            unique.append(path)
    return unique


def load_dotenv() -> None:
    """读取项目根目录 .env，已存在的环境变量优先，不覆盖。"""

    for path in _dotenv_candidates():
        if not path.is_file():
            continue
        try:
            content = path.read_text(encoding="utf-8-sig")
        except OSError:
            continue
        for raw_line in content.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            if key and value and key not in os.environ:
                os.environ[key] = value


@dataclass
class Settings:
    mcp_url: str
    mcp_env: str = "sandbox"
    city: str | None = None
    default_product: str | None = None
    caller_phone: str | None = None
    fixed_location: str | None = None
    http_timeout: float = 30.0
    llm_api_key: str | None = None
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_model: str = "deepseek-chat"
    skip_cancel_confirm: bool = False
    map_provider: str = "didi"
    tencent_lbs_key: str | None = None
    tencent_lbs_sk: str | None = None

    @classmethod
    def from_env(cls, mcp_env: str = "sandbox") -> "Settings":
        load_dotenv()
        return cls(
            mcp_url=discover_mcp_url(mcp_env),
            mcp_env=mcp_env,
            city=(os.environ.get("DIDI_CITY") or "").strip() or None,
            default_product=(os.environ.get("DIDI_DEFAULT_PRODUCT") or "").strip() or None,
            caller_phone=(os.environ.get("DIDI_CALLER_PHONE") or "").strip() or None,
            fixed_location=(os.environ.get("DIDI_FIXED_LOCATION") or "").strip() or None,
            http_timeout=float(os.environ.get("DIDI_HTTP_TIMEOUT", "30")),
            llm_api_key=(
                os.environ.get("DIDI_LLM_API_KEY")
                or os.environ.get("OPENAI_API_KEY")
                or ""
            ).strip()
            or None,
            llm_base_url=(
                os.environ.get("DIDI_LLM_BASE_URL")
                or os.environ.get("OPENAI_BASE_URL")
                or "https://api.deepseek.com/v1"
            ).rstrip("/"),
            llm_model=(
                os.environ.get("DIDI_LLM_MODEL")
                or os.environ.get("OPENAI_MODEL")
                or "deepseek-chat"
            ),
            skip_cancel_confirm=(
                os.environ.get("DIDI_SKIP_CANCEL_CONFIRM") or ""
            ).strip().lower() in ("1", "true", "yes", "on"),
            map_provider=(os.environ.get("MAP_PROVIDER") or "didi").strip().lower(),
            tencent_lbs_key=(os.environ.get("TENCENT_LBS_KEY") or "").strip() or None,
            tencent_lbs_sk=(
                os.environ.get("TENCENT_LBS_SecretKey")
                or os.environ.get("TENCENT_LBS_SK")
                or ""
            ).strip()
            or None,
        )