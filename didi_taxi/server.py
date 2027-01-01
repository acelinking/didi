from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Iterator

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from dotenv import load_dotenv

from .config import ConfigError, Settings
from .didi_service import DidiService, DidiServiceError
from .engine import Engine, FlowConfig, FlowError, SessionState, UserInputError
from .intent import IntentParser
from .llm import LLMClient, LLMError, LLMUnavailable
from .location import LocationError
from .mcp_client import MCPClient, MCPError
from .tencent_places import TencentPlaces

app = FastAPI(title="Didi Taxi Dify API", version="0.1.0")


@app.exception_handler(HTTPException)
async def _http_error(request: Request, exc: HTTPException) -> JSONResponse:
    codes = {400: "invalid_param", 401: "unauthorized", 404: "not_found", 500: "server_error"}
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "code": codes.get(exc.status_code, "error"),
            "message": str(exc.detail),
            "status": exc.status_code,
        },
    )

_CONVERSATIONS: dict[str, "Conversation"] = {}
_CONVERSATIONS_LOCK = threading.Lock()
load_dotenv()
_SERVER_API_KEY = (os.environ.get("DIDI_SERVER_API_KEY") or "").strip()
_SESSION_TTL = 2 * 60 * 60
# 提前解析结果的时效：超过这个时间说明用户中间又说了别的，不能复用
SPECULATIVE_TTL_SECONDS = 8.0


class ChatMessageRequest(BaseModel):
    """Dify chat-messages 请求体。"""

    query: str = ""
    inputs: dict[str, Any] = Field(default_factory=dict)
    response_mode: str = "blocking"
    conversation_id: str = ""
    user: str = "terminal"


@dataclass
class Conversation:
    id: str
    user: str
    env: str
    settings: Settings
    client: MCPClient
    llm: LLMClient
    engine: Engine | None
    parser: IntentParser | None
    flow: Any = None
    device_location: str | None = None
    city: str | None = None
    order_id: str | None = None
    status: str | None = None
    last_message: str | None = None
    messages: list[str] = field(default_factory=list)
    # 语音网关“提前解析”的结果：只解析、不执行，等终稿指纹一致才复用
    speculative: dict | None = None
    events: list[dict] = field(default_factory=list)
    lock: Any = field(default_factory=threading.RLock)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def close(self) -> None:
        if self.engine is not None:
            self.engine.shutdown()
        self.client.close()


def _authorize(authorization: str | None) -> None:
    if not _SERVER_API_KEY:
        return
    if authorization != f"Bearer {_SERVER_API_KEY}":
        raise HTTPException(status_code=401, detail="Access token is invalid")


def _text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in ("1", "true", "yes", "y", "是")


def _purge_expired() -> None:
    now = time.time()
    with _CONVERSATIONS_LOCK:
        for conversation_id, conversation in list(_CONVERSATIONS.items()):
            if now - conversation.updated_at > _SESSION_TTL:
                conversation.close()
                del _CONVERSATIONS[conversation_id]


def _create_conversation(user: str, inputs: dict[str, Any]) -> Conversation:
    created_started = time.perf_counter()
    env = (_text(inputs.get("env")) or os.environ.get("DIDI_ENV") or "sandbox").lower()
    if env not in ("sandbox", "prod"):
        env = "sandbox"

    try:
        settings = Settings.from_env(env)
    except ConfigError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    timeout = inputs.get("timeout")
    if timeout is not None:
        try:
            settings.http_timeout = max(5.0, float(timeout))
        except (TypeError, ValueError):
            pass

    llm = LLMClient(settings)
    if not llm.available:
        raise LLMUnavailable(
            "未配置 LLM。请设置 DIDI_LLM_API_KEY（或 OPENAI_API_KEY）。"
        )

    client = MCPClient(settings.mcp_url, timeout=settings.http_timeout)
    conversation = Conversation(
        id="conv_" + uuid.uuid4().hex,
        user=user,
        env=env,
        settings=settings,
        client=client,
        llm=llm,
        engine=None,
        parser=None,
        device_location=_text(inputs.get("device_location")),
        city=_text(inputs.get("city")),
    )

    buffer = conversation.messages

    def emit(message: str, speak: bool = True) -> None:
        # speak=False 是给终端看的流程日志（含原始返回、坐标等），
        # 进了 messages 就会被语音念出来，必须挡在语音链路之外
        if not speak:
            return
        buffer.append(message)
        with conversation.lock:
            if conversation.flow is None:
                conversation.events.append(
                    {"text": message, "created_at": int(time.time())}
                )
                if len(conversation.events) > 200:
                    del conversation.events[:-200]

    conversation.engine = Engine(
        DidiService(
            client,
            tencent=TencentPlaces.from_settings(settings),
            provider=settings.map_provider,
        ),
        settings,
        llm,
        emit=emit,
        state=SessionState(),
    )
    conversation.parser = IntentParser(llm)
    print(
        f"[会话创建] {time.perf_counter() - created_started:.2f}s",
        file=sys.stderr,
    )
    return conversation


def _get_or_create(req: ChatMessageRequest) -> Conversation:
    _purge_expired()
    conversation_id = (req.conversation_id or "").strip()
    if not conversation_id:
        conversation = _create_conversation(req.user or "terminal", req.inputs)
        with _CONVERSATIONS_LOCK:
            _CONVERSATIONS[conversation.id] = conversation
        return conversation

    with _CONVERSATIONS_LOCK:
        conversation = _CONVERSATIONS.get(conversation_id)
    if conversation is None or conversation.user != (req.user or "terminal"):
        raise HTTPException(status_code=404, detail="Conversation Not Exists.")
    return conversation


def _get_conversation(conversation_id: str, user: str) -> Conversation:
    with _CONVERSATIONS_LOCK:
        conversation = _CONVERSATIONS.get(conversation_id)
    if conversation is None or conversation.user != user:
        raise HTTPException(status_code=404, detail="Conversation Not Exists.")
    return conversation


def _update_inputs(conversation: Conversation, inputs: dict[str, Any]) -> None:
    device_location = _text(inputs.get("device_location"))
    if device_location:
        conversation.device_location = device_location
    city = _text(inputs.get("city"))
    if city:
        conversation.city = city


def _flow_config(
    conversation: Conversation,
    inputs: dict[str, Any],
) -> FlowConfig:
    return FlowConfig(
        city=conversation.city,
        origin=_text(inputs.get("origin")),
        destination=_text(inputs.get("destination")),
        product=_text(inputs.get("product")),
        order_id=_text(inputs.get("order_id")),
        caller_phone=_text(inputs.get("caller_phone")),
        device_location=conversation.device_location,
        server_location=False,
        yes=_as_bool(inputs.get("yes")),
        auto=_as_bool(inputs.get("auto")),
        dry_run=_as_bool(inputs.get("dry_run")),
        wait=0,
        poll_interval=max(3, int(inputs.get("interval") or 10)),
        interactive=True,
        push=not _as_bool(inputs.get("no_push")),
    )


def _sync_order(conversation: Conversation, result: dict | None) -> None:
    engine = conversation.engine
    if engine is not None:
        conversation.order_id = engine.state.last_order_id or conversation.order_id
        conversation.status = (
            engine.state.last_order_status or conversation.status
        )
        conversation.last_message = (
            engine.state.last_order_message or conversation.last_message
        )
    if result:
        conversation.order_id = result.get("order_id") or conversation.order_id
        conversation.status = result.get("status") or conversation.status
        if not conversation.last_message:
            conversation.last_message = result.get("raw")


# 订单真正结束的状态关键词：只有命中这些（或本来就没有订单）才算这一单走完。
# 下单成功只是流程的一部分，之后用户还可能说“取消订单”“查询订单”，
# 所以不能一下单就把会话收尾。
_ORDER_CLOSED_WORDS = (
    "已取消", "取消", "已完成", "行程完成", "行程结束", "已结束",
    "订单完成", "已支付", "已到达", "终止", "失败",
    # 滴滴 MCP 有时回英文状态（实测取消成功回的是 status=cancelled），
    # 只收中文会让会话以为订单还在进行中，一直等到空闲上限才收尾
    "cancel", "closed", "completed", "finished", "ended", "expired",
)


def _order_active(order_id: str | None, status: str | None) -> bool:
    """订单是否仍在进行中（需要继续聆听用户指令）。"""

    if not order_id:
        return False
    text = (status or "").strip()
    if not text:
        # 刚下单、状态还没拿到，按进行中处理
        return True
    return not any(word in text for word in _ORDER_CLOSED_WORDS)


def _intent_fingerprint(intent) -> str:
    """把意图压成可比较的字符串：动作 + 关键槽位，空槽位也占位。

    预解析和终稿各自算一次，只有完全相等才允许复用——
    这样“预解析听成确认、终稿其实是取消”时不会串。
    """

    action = getattr(intent.action, "value", intent.action)
    parts = [
        str(action or ""),
        (intent.order_id or "").strip(),
        (intent.product_preference or "").strip(),
        (intent.origin or "").strip(),
        (intent.destination or "").strip(),
        (intent.city or "").strip(),
    ]
    return "|".join(parts)


def _speculative_parse(conversation: Conversation, query: str) -> dict:
    """只跑意图解析，不建流程、不调 MCP：给语音网关的提前解析用。"""

    engine = conversation.engine
    parser = conversation.parser
    assert engine is not None and parser is not None
    text = (query or "").strip()
    if not text:
        raise UserInputError("query 不能为空。")
    with conversation.lock:
        # 刻意不写进 transcript：同一句终稿还会再来一次，
        # 记两遍会让 LLM 以为用户说了两次，追问逻辑会乱。
        intent = parser.parse(text, engine.intent_context())
    fingerprint = _intent_fingerprint(intent)
    conversation.speculative = {
        "fp": fingerprint,
        "intent": intent,
        "text": text,
        "at": time.time(),
    }
    return {
        "intent_fp": fingerprint,
        "action": str(getattr(intent.action, "value", intent.action) or ""),
        "text": text,
    }


def _take_speculative(
    conversation: Conversation, text: str, inputs: dict[str, Any]
) -> Any | None:
    """终稿与预解析一致时复用预解析的意图，省掉一次 LLM 解析。"""

    spec = conversation.speculative
    conversation.speculative = None
    hint = (_text(inputs.get("intent_fingerprint")) or "").strip()
    if not spec or not hint:
        return None
    if spec["fp"] != hint:
        return None
    if time.time() - spec["at"] > SPECULATIVE_TTL_SECONDS:
        return None
    earlier = (spec["text"] or "").strip()
    final = (text or "").strip()
    if earlier and earlier not in final and final not in earlier:
        return None
    return spec["intent"]


def _process_turn(
    conversation: Conversation,
    query: str,
    inputs: dict[str, Any],
) -> tuple[str, dict]:
    """推进一轮对话，返回本轮回答和 Dify metadata。"""

    engine = conversation.engine
    parser = conversation.parser
    assert engine is not None and parser is not None

    turn_started = time.perf_counter()
    conversation.messages.clear()
    conversation.updated_at = time.time()
    _update_inputs(conversation, inputs)

    with conversation.lock:
        try:
            if conversation.flow is None:
                text = (query or "").strip()
                if not text:
                    raise UserInputError("query 不能为空。请告诉我要去哪里。")
                engine.remember_user(text)
                mark = time.perf_counter()
                intent = _take_speculative(conversation, text, inputs)
                if intent is not None:
                    print("[分段] 意图解析 0.00s 复用预解析", file=sys.stderr)
                else:
                    intent = parser.parse(text, engine.intent_context())
                    print(f"[分段] 意图解析 {time.perf_counter() - mark:.2f}s", file=sys.stderr)
                mark = time.perf_counter()
                cfg = _flow_config(conversation, inputs)
                conversation.flow = engine.begin_flow(intent, cfg)
                print(f"[分段] 建立流程 {time.perf_counter() - mark:.2f}s", file=sys.stderr)
                mark = time.perf_counter()
                prompt, result = Engine.advance(conversation.flow, None)
                print(f"[分段] 首轮推进 {time.perf_counter() - mark:.2f}s", file=sys.stderr)
            else:
                prompt, result = Engine.advance(conversation.flow, query)

            if prompt is not None:
                awaiting = True
                stage = "awaiting_input"
                answer_parts = list(conversation.messages)
                answer_parts.append(prompt.question)
                result = None
            else:
                conversation.flow = None
                answer_parts = list(conversation.messages)
                # 不再用服务端原始返回兜底：那段文本里带"如需取消/不用车"之类的
                # 提示语，语音播出来是噪音。没有任何可说话术时只回一句"已完成"。
                if not answer_parts:
                    answer_parts.append("已完成。")
                _sync_order(conversation, result)
                # 这一轮流程走完，但订单还在（未取消/未完成）就继续等用户指令，
                # 只有订单终结或本来没有订单时才把会话标记为完成。
                if _order_active(conversation.order_id, conversation.status):
                    awaiting = True
                    stage = "ordered"
                else:
                    awaiting = False
                    stage = "completed"

            answer = "\n".join(part for part in answer_parts if part).strip()
            if prompt is not None:
                _sync_order(conversation, result)
            conversation.updated_at = time.time()
            print(
                f"[轮次] 总 {time.perf_counter() - turn_started:.2f}s 阶段={stage}",
                file=sys.stderr,
            )
            return answer, {
                "awaiting_input": awaiting,
                "stage": stage,
                "order_id": conversation.order_id,
                "status": conversation.status,
                "last_message": conversation.last_message,
                "env": conversation.env,
            }
        except Exception:
            conversation.flow = None
            raise


def _metadata(didi: dict) -> dict:
    return {
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "didi": didi,
    }


def _message_payload(
    conversation: Conversation,
    task_id: str,
    message_id: str,
    answer: str,
    didi: dict,
) -> dict:
    return {
        "event": "message",
        "task_id": task_id,
        "id": message_id,
        "message_id": message_id,
        "conversation_id": conversation.id,
        "mode": "chat",
        "answer": answer,
        "metadata": _metadata(didi),
        "created_at": int(time.time()),
    }


def _message_end_payload(
    conversation: Conversation,
    task_id: str,
    message_id: str,
    didi: dict,
) -> dict:
    return {
        "event": "message_end",
        "task_id": task_id,
        "id": message_id,
        "message_id": message_id,
        "conversation_id": conversation.id,
        "metadata": _metadata(didi),
        "created_at": int(time.time()),
    }


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _stream_turn(
    conversation: Conversation,
    task_id: str,
    message_id: str,
    answer: str,
    didi: dict,
) -> StreamingResponse:
    def generate() -> Iterator[str]:
        yield _sse(
            _message_payload(conversation, task_id, message_id, answer, didi)
        )
        yield _sse(
            _message_end_payload(conversation, task_id, message_id, didi)
        )

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _stream_error(
    conversation: Conversation,
    task_id: str,
    message_id: str,
    message: str,
    status_code: int = 400,
) -> StreamingResponse:
    payload = {
        "event": "error",
        "task_id": task_id,
        "message_id": message_id,
        "conversation_id": conversation.id,
        "status": status_code,
        "code": "didi_flow_error",
        "message": message,
    }

    def generate() -> Iterator[str]:
        yield _sse(payload)

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/v1/chat-messages")
def chat_messages(
    req: ChatMessageRequest,
    authorization: str | None = Header(default=None),
):
    """Dify 风格的对话接口，支持 blocking 和 streaming。"""

    _authorize(authorization)
    if req.response_mode not in ("blocking", "streaming"):
        raise HTTPException(
            status_code=400, detail="response_mode 只支持 blocking 或 streaming。"
        )

    try:
        conversation = _get_or_create(req)
    except LLMUnavailable as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    task_id = str(uuid.uuid4())
    message_id = str(uuid.uuid4())
    if _as_bool((req.inputs or {}).get("speculative")):
        # 提前解析：只解析、不执行。语音网关用它把“取消/查询”这类话的
        # 意图解析（实测 0.9~1.7 秒）提前到用户说完之前完成。
        try:
            info = _speculative_parse(conversation, req.query)
        except (FlowError, UserInputError, LLMError, LLMUnavailable) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        info.update(
            {
                "speculative": True,
                "stage": "speculative",
                "awaiting_input": conversation.flow is not None,
                "order_id": conversation.order_id,
                "status": conversation.status,
                "last_message": conversation.last_message,
                "env": conversation.env,
            }
        )
        return JSONResponse(
            _message_payload(conversation, task_id, message_id, "", info)
        )
    try:
        answer, didi = _process_turn(conversation, req.query, req.inputs or {})
    except HTTPException:
        raise
    except (
        FlowError,
        UserInputError,
        LLMError,
        LLMUnavailable,
        MCPError,
        DidiServiceError,
        LocationError,
    ) as exc:
        if req.response_mode == "streaming":
            return _stream_error(conversation, task_id, message_id, str(exc))
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # 未预期错误也返回可读信息，不泄露堆栈
        if req.response_mode == "streaming":
            return _stream_error(
                conversation, task_id, message_id, f"服务端错误：{exc}", 500
            )
        raise HTTPException(
            status_code=500, detail=f"服务端错误：{exc}"
        ) from exc

    if req.response_mode == "streaming":
        return _stream_turn(
            conversation, task_id, message_id, answer, didi
        )
    return JSONResponse(
        _message_payload(conversation, task_id, message_id, answer, didi)
    )


@app.get("/v1/conversations/{conversation_id}")
def conversation_status(
    conversation_id: str,
    user: str = Query(default="terminal"),
    authorization: str | None = Header(default=None),
) -> dict:
    """供终端轮询订单状态；Dify 主接口之外的轻量扩展。"""

    _authorize(authorization)
    conversation = _get_conversation(conversation_id, user)
    return {
        "conversation_id": conversation.id,
        "user": conversation.user,
        "env": conversation.env,
        "awaiting_input": conversation.flow is not None,
        "order_id": conversation.order_id,
        "status": conversation.status,
        "last_message": conversation.last_message,
        "updated_at": int(conversation.updated_at),
    }


@app.get("/v1/conversations/{conversation_id}/events")
async def conversation_events(
    conversation_id: str,
    user: str = Query(default="terminal"),
    since: int = Query(default=0),
    authorization: str | None = Header(default=None),
):
    """订阅订单状态推送（SSE）；终端可长期挂着接收司机接单、车牌、ETA。

    since（时间戳秒）之前的属于历史事件，只跳读不推送：否则新订阅者
    一连接就会把“司机已接单”这类旧消息重播一遍。
    """

    _authorize(authorization)
    conversation = _get_conversation(conversation_id, user)

    async def generate():
        index = 0
        while True:
            with conversation.lock:
                pending = conversation.events[index:]
            for item in pending:
                index += 1
                if int(item.get("created_at") or 0) <= since:
                    continue
                payload = {
                    "event": "didi_status",
                    "conversation_id": conversation.id,
                    "answer": item["text"],
                    "created_at": item["created_at"],
                    "order_id": conversation.order_id,
                    "status": conversation.status,
                }
                yield _sse(payload)
            await asyncio.sleep(1)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ------------------------------------------------------------ 技能进程协议
# 语音网关只认这一组端点（见 contracts 包）：/turn /state /reset /speculate /events。
# Dify 那套 /v1/chat-messages 留给终端调试，两套共用同一个会话池，
# 所以网关换成新协议后行为完全不变，engine 一行没动。
class TurnRequest(BaseModel):
    text: str = ""
    session_id: str = ""
    device_id: str = ""
    intent_fp: str = ""
    inputs: dict[str, Any] = Field(default_factory=dict)


class SkillError(Exception):
    """按协议回三类错误：not_understood / business / unavailable。"""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message


@app.exception_handler(SkillError)
async def _skill_error(request: Request, exc: SkillError) -> JSONResponse:
    return JSONResponse(
        status_code=400,
        content={"code": exc.kind, "message": exc.message, "status": 400},
    )


# 网关会话 -> 滴滴会话。网关重启后凭 session_id 就能接上原来的流程，
# 不再依赖客户端自己记住 conversation_id。
_SESSION_CONVERSATIONS: dict[str, str] = {}
_SESSIONS_LOCK = threading.Lock()


def _conversation_of_session(session_id: str, device_id: str) -> Conversation | None:
    with _SESSIONS_LOCK:
        conversation_id = _SESSION_CONVERSATIONS.get(session_id, "")
    if not conversation_id:
        return None
    with _CONVERSATIONS_LOCK:
        conversation = _CONVERSATIONS.get(conversation_id)
    if conversation is None or conversation.user != (device_id or "device"):
        return None
    return conversation


def _session_conversation(req: TurnRequest) -> Conversation:
    """取（或新建）这个网关会话对应的滴滴会话。"""

    _purge_expired()
    conversation = _conversation_of_session(req.session_id, req.device_id)
    if conversation is None:
        try:
            conversation = _create_conversation(req.device_id or "device", req.inputs)
        except LLMUnavailable as exc:
            raise SkillError("unavailable", str(exc)) from exc
        with _CONVERSATIONS_LOCK:
            _CONVERSATIONS[conversation.id] = conversation
    with _SESSIONS_LOCK:
        _SESSION_CONVERSATIONS[req.session_id] = conversation.id
    return conversation


def _skill_error(exc: Exception) -> SkillError:
    message = str(exc) or "服务出错了"
    if "未能识别" in message:
        return SkillError("not_understood", message)
    return SkillError("business", message)


@app.post("/turn")
def turn(req: TurnRequest, authorization: str | None = Header(default=None)):
    """推进一轮对话：返回可播文本、最新状态和会话标识。"""

    _authorize(authorization)
    if not (req.session_id or "").strip():
        raise HTTPException(status_code=400, detail="session_id 不能为空")
    conversation = _session_conversation(req)
    inputs = dict(req.inputs or {})
    if req.intent_fp:
        inputs["intent_fingerprint"] = req.intent_fp
    try:
        answer, didi = _process_turn(conversation, req.text, inputs)
    except HTTPException:
        raise
    except SkillError:
        raise
    except (
        FlowError,
        UserInputError,
        LLMError,
        LLMUnavailable,
        MCPError,
        DidiServiceError,
        LocationError,
    ) as exc:
        raise _skill_error(exc) from exc
    except Exception as exc:  # 未预期错误：让网关播兜底，别把堆栈念出去
        raise SkillError("unavailable", f"服务端错误：{exc}") from exc
    return {
        "speech": answer,
        "state": didi,
        "conversation_id": conversation.id,
    }


@app.get("/state")
def skill_state(
    session_id: str = Query(default=""),
    device_id: str = Query(default=""),
    authorization: str | None = Header(default=None),
) -> dict:
    """只读状态快照；网关重启后用它恢复流程判断。"""

    _authorize(authorization)
    conversation = _conversation_of_session(session_id, device_id)
    if conversation is None:
        return {}
    if conversation.flow is not None:
        stage = "awaiting_input"
    elif _order_active(conversation.order_id, conversation.status):
        stage = "ordered"
    else:
        stage = "completed"
    return {
        "stage": stage,
        "awaiting_input": conversation.flow is not None,
        "order_id": conversation.order_id or "",
        "status": conversation.status or "",
    }


@app.post("/reset")
def skill_reset(req: TurnRequest, authorization: str | None = Header(default=None)):
    """丢掉这个网关会话的流程（用户换话题或连续没听懂）。"""

    _authorize(authorization)
    with _SESSIONS_LOCK:
        conversation_id = _SESSION_CONVERSATIONS.pop(req.session_id, "")
    if conversation_id:
        with _CONVERSATIONS_LOCK:
            conversation = _CONVERSATIONS.pop(conversation_id, None)
        if conversation is not None:
            conversation.close()
    return {}


@app.post("/speculate")
def skill_speculate(
    req: TurnRequest, authorization: str | None = Header(default=None)
):
    """只解析意图、不执行动作（终稿前预解析用）。"""

    _authorize(authorization)
    conversation = _conversation_of_session(req.session_id, req.device_id)
    if conversation is None:
        # 首轮还没有会话：预解析会白建一个，还会丢掉订单上下文
        return {}
    try:
        info = _speculative_parse(conversation, req.text)
    except (FlowError, UserInputError, LLMError, LLMUnavailable) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"intent_fp": info.get("intent_fp", ""), "action": info.get("action", "")}


@app.get("/events")
async def skill_events(
    conversation_id: str = Query(default=""),
    device_id: str = Query(default=""),
    since: int = Query(default=0),
    authorization: str | None = Header(default=None),
):
    """订单事件流，和 /v1/conversations/{id}/events 同一条实现。"""

    return await conversation_events(
        conversation_id, device_id or "terminal", since, authorization
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.environ.get("DIDI_SERVER_HOST", "0.0.0.0"),
        port=int(os.environ.get("DIDI_SERVER_PORT", "8000")),
    )