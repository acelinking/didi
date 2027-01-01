from __future__ import annotations

import json
import re
import sys
import time
from typing import Any

from openai import OpenAI

from taxi_rules import place_match

from .config import Settings
from .models import Place, ProductOption

_ALLOWED_ACTIONS = {"ride", "estimate", "query_order", "cancel_order", "unknown"}

_SYSTEM_PROMPT = """你是中文打车助手的语义解析器。把用户的话解析成 JSON，只输出 JSON 对象，不要输出解释或 Markdown。

字段：
- action: "ride"（打车/叫车/去某地）、"estimate"（只想先问价格/预估）、"query_order"（查订单状态、司机位置、车牌等）、"cancel_order"（取消订单）、"unknown"
- origin: 用户明确说出的出发地；没提到，或只说“我的位置/当前位置/这里”时填 null
- destination: 用户明确说出的目的地；没提到填 null，绝对不要猜测
- city: 用户提到的城市，或能从地名中确定的城市；没有填 null
- product_preference: 用户对车型的原话或偏好描述，完整保留用户意思，例如“最便宜的”“要专车”“七座”“能报销”“最快的”；没提到填 null
- order_id: 用户提到的订单号；没有填 null
- missing: 完成本次 action 还缺少的必要信息数组，例如 ["destination"]；没有缺失填 []
- clarification: 如果需要向用户追问，给出自然、简短的一句追问；否则填 null

要求：
1. 用户没提到的字段必须为 null，不要编造地名、城市或订单号；
2. origin 缺失不算 missing，程序会自动定位后再让用户确认；
3. ride 和 estimate 必须有 destination，缺少时写入 missing 并给出 clarification；
4. 程序会在用户消息中附带会话上下文：{"context": {...}, "text": "用户原话"}；
5. 如果 context.active_order 存在：
   - 用户在问“有车了吗/司机到哪了/还有多久/车牌多少/订单状态”等关于当前订单的问题时，action 必须是 "query_order"，绝对不要要求用户重新输入目的地；
   - 用户表达“不叫了/不坐了/停止叫车/取消用车/算了”等终止意图时，action 必须是 "cancel_order"，并把 context.active_order.order_id 填入 order_id；
   - 只有用户明确说出新的目的地、或明确表示要重新叫车时，action 才是 "ride"；
6. context.conversation 是本次会话的完整对话（用户输入和程序输出），请结合它理解用户当前这句话，不要重复询问已经确认过的信息；
7. 只输出一个 JSON 对象。"""

_ORDER_UPDATE_SYSTEM_PROMPT = """你在解读滴滴订单查询结果，并生成给用户的主动推送。
根据服务端返回的原始文本，提取订单状态和司机信息，只输出 JSON：
{
  "status": "订单状态（简短原文，如 匹配司机中/司机已接单/司机接驾中/行程中/已完成）或null",
  "driver_accepted": true/false/null,
  "driver_name": 字符串或null,
  "plate_number": 字符串或null,
  "eta_minutes": 数字或null,
  "message": "面向用户的一句中文推送，包含本次最有价值的新信息；没有值得推送的新信息时为null"
}

规则：
- 不要编造原文里没有的车牌、司机姓名或时间；
- 原文没有明确说明时，driver_accepted 填 null；
- 司机已接单时，message 要包含司机是否已接单、车牌号、预计还有多少分钟到达（原文有就写，没有就不编）；
- 如果相比 previous 没有新信息，message 填 null。"""

_ORIGIN_SYSTEM_PROMPT = """你在帮用户确认打车出发位置。程序已自动定位到一个位置，用户会回复一句话。
请判断用户的意思：
- decision = "accept"：同意使用当前定位（包括直接回车、说“对/可以/就这里/嗯”等）
- decision = "replace"：想换一个出发地，此时把新起点名称填入 origin
- decision = "cancel"：用户明确表示不想叫车了、要退出或终止本次叫车
- decision = "clarify"：意思不明确或无法判断，此时 message 给出自然的追问

只输出 JSON：{"decision":"accept|replace|cancel|clarify","origin":字符串或null,"message":字符串或null}。
history 是本次叫车会话的完整对话，请结合它理解用户当前回复，不要编造用户没说过的地点；用户直接回车时视为 accept。"""

_DESTINATION_SYSTEM_PROMPT = """你负责从用户的回复中提取打车目的地。
- 如果用户明确说出目的地，destination 填地名（不要带“去/到”等动词），cancelled 为 false，message 填 null。
- 如果用户表示不想叫车了、要退出或终止本次叫车，cancelled 为 true，destination 填 null，message 给一句简短确认。
- 如果无法确定目的地，cancelled 为 false，destination 填 null，message 用自然的一句话追问目的地。
只输出 JSON：{"cancelled":true/false,"destination":字符串或null,"message":字符串或null}。
history 是本次叫车会话的完整对话，请结合它理解用户当前回复，不要猜测用户没说的地点。"""

_ORIGIN_TEXT_SYSTEM_PROMPT = """你负责从用户的回复中提取打车出发地。
- 如果用户明确说出出发地，origin 填地名（不要带“从/在”等介词），cancelled 为 false，message 填 null。
- 如果用户表示不想叫车了、要退出或终止本次叫车，cancelled 为 true，origin 填 null，message 给一句简短确认。
- 如果无法确定出发地，cancelled 为 false，origin 填 null，message 用自然的一句话追问出发地。
只输出 JSON：{"cancelled":true/false,"origin":字符串或null,"message":字符串或null}。
history 是本次叫车会话的完整对话，请结合它理解用户当前回复，不要猜测用户没说的地点。"""

_CITY_SYSTEM_PROMPT = """你负责确定用户打车所在的城市，或从地址文本中提取城市。
输入包含 history（本次会话对话）、reply（用户最新回复或地址文本）。
- 能确定城市时，city 填城市名（例如“苏州”，不要带“市”），cancelled 为 false，message 填 null；
- 用户明确表示不叫车了、要退出或终止时，cancelled 为 true，city 填 null；
- 无法确定时，cancelled 为 false，city 填 null，message 用自然的一句话请用户补充城市名称。
只输出 JSON：{"cancelled":true/false,"city":字符串或null,"message":字符串或null}。不要编造城市。"""

_PRODUCT_SYSTEM_PROMPT = """你在帮用户选择打车车型。程序会提供当前可用车型列表（含 index、name、category、price）。
你必须只从列表中选择，输出所选车型的 category 字段值，绝不能编造列表外的车型或代码。

判断规则：
- auto 为 true 表示用户让你直接决定、不要再追问：根据 preference、价格和常见选择挑一个最合适的；
- 用户明确放弃/不叫车了，cancelled 为 true；
- 无法理解用户的选择时，category 为 null，并在 message 中用自然的话追问。

只输出 JSON：{"category":字符串或null,"cancelled":true/false,"message":字符串或null}。
history 是本次叫车会话的完整对话，请结合它理解用户当前的选择。"""

_CONFIRM_SYSTEM_PROMPT = """你在判断用户对一次操作的确认结果。用户回复可能是同意、拒绝或含糊。
- confirmed = true：明确同意
- confirmed = false：明确拒绝或放弃
- confirmed = null：意思不明确，此时 message 给出自然的追问

电话语音识别会吞字，注意这两条：
- 回复里出现「发单/下单/发吧/确认/可以/好」且没有否定词（不/别/不用/取消），confirmed = true；
- 只回「不」「现在不」「不发」这类没有宾语的截断句（很可能是「现在发单」被识别丢了字），
  confirmed 必须是 null，并在 message 里问一次「是要现在发单，还是先不叫了」。

只输出 JSON：{"confirmed":true/false/null,"message":字符串或null}。不要猜测。
history 是本次叫车会话的完整对话，请结合它理解用户当前回复。"""


_PLACE_PICK_SYSTEM_PROMPT = """你在帮用户确认打车地点。places 是程序搜索到的候选位置，reply 是用户的一句话。

规则：
- 只能从 places 里选择，输出所选位置的 index，绝不能编造列表外的位置；
- 用户表述不明确、或者听起来都不像他说的那个位置时，index 为 null，并在 message 里自然追问；
- 不要猜测用户没说过的地点。

只输出 JSON：{"index":整数或null,"message":字符串或null}。"""


_PLACE_ANSWER_SYSTEM_PROMPT = """你在帮用户叫车。程序刚问了一个地点（上车点或目的地，或者让用户从候选里选一个），
reply 是用户这一句回答。请判断它属于哪一类：

- place：用户在说一个地点，包括半截名字（"白塘景苑"）、序号（"第二个"）、点位词（"东门""进站口"）；
- abort：用户不想叫车了（"不用了""先不叫了""算了""改天""不去了""不需要用车"）；
- other：其它情况（听不清的语气词、问价格/问进度、抱怨、和地点无关的话）。

只输出 JSON：{"kind":"place"或"abort"或"other","message":字符串或null}。
不要因为句子里出现"车""站"就判成 place，要看用户是不是在回答地点。"""


class LLMUnavailable(RuntimeError):
    """未配置 LLM 或 LLM 返回不可用。"""


class LLMError(RuntimeError):
    """LLM 调用失败或返回无法解析。"""


class LLMClient:
    """所有自然语言理解都由这个 OpenAI 兼容客户端完成。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client = None

    @property
    def available(self) -> bool:
        return bool(self.settings.llm_api_key)

    def _build_client(self):
        if self._client is not None:
            return self._client

        self._client = OpenAI(
            api_key=self.settings.llm_api_key,
            base_url=self.settings.llm_base_url,
            timeout=60.0,
            max_retries=0,
        )
        return self._client

    # ------------------------------------------------------------------ 对外接口
    def parse_intent(self, text: str, context: dict[str, Any] | None = None) -> dict[str, Any]:
        user = json.dumps({"context": context or {}, "text": text}, ensure_ascii=False)
        data = self._call_json(_SYSTEM_PROMPT, user, max_tokens=900)
        return _normalize_intent(data)

    def interpret_origin_reply(
        self,
        text: str,
        origin: Place,
        history: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        user = json.dumps(
            {
                "current_origin": origin.to_dict(),
                "reply": text,
                "history": history or [],
            },
            ensure_ascii=False,
        )
        data = self._call_json(_ORIGIN_SYSTEM_PROMPT, user, max_tokens=500)
        decision = str(data.get("decision") or "clarify").strip().lower()
        if decision not in ("accept", "replace", "cancel", "clarify"):
            decision = "clarify"
        return {
            "decision": decision,
            "origin": _text(data.get("origin")),
            "message": _text(data.get("message")),
        }

    def interpret_destination_reply(
        self,
        text: str,
        history: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        data = self._call_json(
            _DESTINATION_SYSTEM_PROMPT,
            json.dumps({"reply": text, "history": history or []}, ensure_ascii=False),
            max_tokens=500,
        )
        return {
            "cancelled": data.get("cancelled") is True,
            "destination": _text(data.get("destination")),
            "message": _text(data.get("message")),
        }

    def interpret_origin_text(
        self,
        text: str,
        history: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        data = self._call_json(
            _ORIGIN_TEXT_SYSTEM_PROMPT,
            json.dumps({"reply": text, "history": history or []}, ensure_ascii=False),
            max_tokens=500,
        )
        return {
            "cancelled": data.get("cancelled") is True,
            "origin": _text(data.get("origin")),
            "message": _text(data.get("message")),
        }

    def interpret_city_reply(
        self,
        text: str,
        history: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        data = self._call_json(
            _CITY_SYSTEM_PROMPT,
            json.dumps({"reply": text, "history": history or []}, ensure_ascii=False),
            max_tokens=400,
        )
        return {
            "cancelled": data.get("cancelled") is True,
            "city": _text(data.get("city")),
            "message": _text(data.get("message")),
        }

    def choose_product(
        self,
        text: str,
        products: list[ProductOption],
        preference: str | None,
        history: list[dict[str, Any]] | None = None,
        auto: bool = False,
    ) -> dict[str, Any]:
        payload = {
            "reply": text,
            "preference": preference,
            "auto": auto,
            "history": history or [],
            "products": [
                {
                    "index": index,
                    "name": product.name,
                    "category": product.category,
                    "price": product.price,
                    "coupon_price": product.coupon_price,
                }
                for index, product in enumerate(products, start=1)
            ],
        }
        data = self._call_json(
            _PRODUCT_SYSTEM_PROMPT,
            json.dumps(payload, ensure_ascii=False),
            max_tokens=500,
        )
        cancelled = data.get("cancelled") is True
        return {
            "category": None if cancelled else _text(data.get("category")),
            "cancelled": cancelled,
            "message": _text(data.get("message")),
        }

    def interpret_confirmation(
        self,
        text: str,
        action: str,
        summary: dict[str, Any],
        history: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        payload = {
            "action": action,
            "summary": summary,
            "reply": text,
            "history": history or [],
        }
        data = self._call_json(
            _CONFIRM_SYSTEM_PROMPT,
            json.dumps(payload, ensure_ascii=False),
            max_tokens=500,
        )
        return {
            "confirmed": _to_confirmation(data.get("confirmed")),
            "message": _text(data.get("message")),
        }

    def pick_place(self, text: str, places: list[Place]) -> int | None:
        """在程序给定的候选里选一个；选不出来返回 None，由流程继续追问。"""

        options = places[:5]
        payload = {
            "reply": text,
            "places": [
                {"index": index, "name": place.name, "address": place.address}
                for index, place in enumerate(options, start=1)
            ],
        }
        data = self._call_json(
            _PLACE_PICK_SYSTEM_PROMPT,
            json.dumps(payload, ensure_ascii=False),
            max_tokens=300,
        )
        index = data.get("index")
        if not isinstance(index, int) or index < 1 or index > len(options):
            return None
        return index

    def classify_place_answer(self, text: str) -> str:
        """判断用户对"请说地名"的回答是哪一类：place / abort / other。"""

        try:
            data = self._call_json(
                _PLACE_ANSWER_SYSTEM_PROMPT,
                json.dumps({"reply": text}, ensure_ascii=False),
                max_tokens=120,
            )
        except LLMError:
            return "other"
        kind = _text(data.get("kind")).lower()
        return kind if kind in ("place", "abort", "other") else "other"

    def choose_place(
        self,
        utterance: str,
        candidates: list[dict[str, Any]],
        constraints: str = "",
        last_question: str = "",
    ) -> dict[str, Any]:
        """规则打不出高置信度时，让模型在候选里做一次消歧。

        提示词和解析都在 shared/taxi_rules/place_match，跑腿/快递共用同一份，
        这里只注入本进程的模型调用。返回 {"pick": 序号(1 起) 或 None, "ask": 追问话术}。
        """

        pick, ask = place_match.choose_place(
            utterance,
            candidates,
            lambda system, user: self._call_json(system, user, max_tokens=200),
            constraints=constraints,
            last_question=last_question,
        )
        return {"pick": pick, "ask": ask}

    def interpret_order_update(
        self,
        order_id: str,
        raw_text: str,
        previous: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload = {
            "order_id": order_id,
            "raw_result": raw_text,
            "previous": previous or {},
        }
        data = self._call_json(
            _ORDER_UPDATE_SYSTEM_PROMPT,
            json.dumps(payload, ensure_ascii=False),
            max_tokens=500,
        )
        return {
            "status": _text(data.get("status")),
            "driver_accepted": _to_confirmation(data.get("driver_accepted")),
            "driver_name": _text(data.get("driver_name")),
            "plate_number": _text(data.get("plate_number")),
            "eta_minutes": _to_minutes(data.get("eta_minutes")),
            "message": _text(data.get("message")),
        }

    # ------------------------------------------------------------------ 内部
    def _call_json(self, system: str, user: str, *, max_tokens: int) -> dict[str, Any]:
        if not self.available:
            raise LLMUnavailable(
                "未配置 LLM。请在 .env 中设置 DIDI_LLM_API_KEY（或 OPENAI_API_KEY）。"
            )

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        # 记录调用方方法名，用于耗时统计（形如 [LLM] interpret_origin_reply 1.42s）
        label = sys._getframe(1).f_code.co_name
        try:
            content = self._request(messages, max_tokens, label)
        except LLMError:
            # 语义理解请求是只读的，网络抖动时重试一次。
            content = self._request(messages, max_tokens, label)
        data = _loads_json(content)
        if data is None:
            # 给模型一次纠错机会：空响应或非 JSON 都重试，且只要求输出 JSON。
            retry_messages = messages + [
                {"role": "assistant", "content": content or "（空响应）"},
                {
                    "role": "user",
                    "content": "上一条回答为空或不是合法 JSON。请只输出一个 JSON 对象，不要任何其他文字。",
                },
            ]
            content = self._request(retry_messages, max_tokens, label)
            data = _loads_json(content)
        if data is None:
            detail = content[:200] if content else "（空响应）"
            raise LLMError(f"LLM 未返回合法 JSON：{detail}")
        return data

    def _request(self, messages: list[dict[str, str]], max_tokens: int, label: str = "") -> str:
        client = self._build_client()
        prompt_chars = sum(len(m.get("content") or "") for m in messages)
        started = time.perf_counter()
        try:
            try:
                response = client.chat.completions.create(
                    model=self.settings.llm_model,
                    messages=messages,
                    temperature=0,
                    max_tokens=max_tokens,
                    response_format={"type": "json_object"},
                )
            except Exception:
                # 部分 OpenAI 兼容服务不支持 response_format，降级重试一次。
                response = client.chat.completions.create(
                    model=self.settings.llm_model,
                    messages=messages,
                    temperature=0,
                    max_tokens=max_tokens,
                )
            content = (response.choices[0].message.content or "").strip()
        except Exception as exc:  # 网络/鉴权/模型错误统一抛出
            raise LLMError(f"LLM 调用失败：{exc}") from exc
        finally:
            elapsed = time.perf_counter() - started
            print(
                f"[LLM] {label or '?'} {elapsed:.2f}s 输入{prompt_chars}字",
                file=sys.stderr,
            )
        return content


def _normalize_intent(data: dict[str, Any]) -> dict[str, Any]:
    action = str(data.get("action") or "unknown").strip().lower()
    if action not in _ALLOWED_ACTIONS:
        action = "unknown"

    raw_missing = data.get("missing")
    missing: list[str] = []
    if isinstance(raw_missing, list):
        for item in raw_missing:
            value = _text(item)
            if value:
                missing.append(value)

    return {
        "action": action,
        "origin": _text(data.get("origin")),
        "destination": _text(data.get("destination")),
        "city": _text(data.get("city")),
        "product_preference": _text(data.get("product_preference")),
        "order_id": _text(data.get("order_id")),
        "missing": missing,
        "clarification": _text(data.get("clarification")),
    }


def _text(value: Any) -> str | None:
    if value is None or isinstance(value, (dict, list, bool)):
        return None
    text = str(value).strip()
    return text or None


def _to_confirmation(value: Any) -> bool | None:
    if value is True or value is False:
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "yes"):
            return True
        if lowered in ("false", "no"):
            return False
    return None


def _to_minutes(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        match = re.search(r"\d+", value)
        if match:
            return int(match.group(0))
    return None


def _loads_json(content: str) -> dict[str, Any] | None:
    if not content:
        return None
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.IGNORECASE)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    return data if isinstance(data, dict) else None