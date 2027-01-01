from __future__ import annotations

import random
import re
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable

from .config import Settings
from .didi_service import DidiService, DidiServiceError
from .llm import LLMClient, LLMError
from .location import Located, resolve_location
from .mcp_client import MCPError
from .models import Action, Estimate, Intent, OrderResult, Place, ProductOption
from taxi_rules.place_match import extract_landmark, score_place, search_variants
from taxi_rules import places as building

_TERMINAL_STATUS = ("已完成", "已取消", "已结束", "行程结束", "订单完成", "已支付", "已到达")

# 起点/终点反复说不清时最多让用户重说几次。方言识别容易把地名听错，
# 两次就放弃太早了（实测用户连着重说两次被直接终止叫车）。
CHOICE_ATTEMPTS = 5
# 地图搜索被限流（-32001）时重试的基准等待秒数：官方建议"等待后重试，指数退避"，
# 实际按 1s、2s、4s 递增并叠加 ±30% 抖动，避免多个请求同一时刻一起回撞
_RATE_LIMIT_BACKOFF = 1.0
# 地图搜索的节流：这个接口对频率很敏感，一次叫车光起点/终点/枢纽补搜就要打
# 3~5 枪，连着打十几枪就会被判限流（Rate limit exceeded ... -32001）。
# 全局最小间隔 + 限流后的冷却期，避免自己把自己一直按在限流里。
_SEARCH_MIN_INTERVAL = 1.0
_SEARCH_PACE_LOCK = threading.Lock()
_SEARCH_LAST_AT = 0.0
_SEARCH_LIMIT_RETRIES = 2
# 连续被限流时进入冷却：这期间所有搜索直接排队等，不再往上游打（冷却 2/4/8…秒，封顶 30 秒）
_SEARCH_COOLDOWN_UNTIL = 0.0
_SEARCH_LIMIT_STRIKES = 0
_SEARCH_COOLDOWN_MAX = 30.0
# 搜索结果的进程级缓存（跨对话共享）。地图接口额度极小，同一句话在十分钟内
# 重复搜（同一个火车站/小区）没有必要每次都打一枪。
_SEARCH_CACHE: dict[tuple[str, str, str], tuple[float, list]] = {}
_SEARCH_CACHE_TTL = 600.0
_SEARCH_CACHE_MAX = 200
# 设备坐标 -> 所在城市。终端只给经纬度，跨城时要靠它决定起点用哪个城市搜，
# 同一个坐标只逆地理一次（一次叫车里 _device_city 会被问好几次）。
_DEVICE_CITY_CACHE: dict[str, str] = {}


def _pace_search() -> None:
    """真搜之前排队：满足最小间隔，并等完限流冷却期（全局，跨对话）。"""

    global _SEARCH_LAST_AT
    with _SEARCH_PACE_LOCK:
        now = time.monotonic()
        wait = max(_SEARCH_MIN_INTERVAL - (now - _SEARCH_LAST_AT), _SEARCH_COOLDOWN_UNTIL - now)
        if wait > 0:
            time.sleep(wait)
        _SEARCH_LAST_AT = time.monotonic()


def _note_rate_limited() -> None:
    """记录一次限流并设置冷却期：连续被打回时冷却 2/4/8… 秒（封顶 30 秒）。"""

    global _SEARCH_COOLDOWN_UNTIL, _SEARCH_LIMIT_STRIKES
    _SEARCH_LIMIT_STRIKES += 1
    cooldown = min(2.0 ** _SEARCH_LIMIT_STRIKES, _SEARCH_COOLDOWN_MAX)
    _SEARCH_COOLDOWN_UNTIL = time.monotonic() + cooldown


def _note_search_ok() -> None:
    """搜索成功：清掉限流计数与冷却。"""

    global _SEARCH_COOLDOWN_UNTIL, _SEARCH_LIMIT_STRIKES
    _SEARCH_LIMIT_STRIKES = 0
    _SEARCH_COOLDOWN_UNTIL = 0.0


class FlowError(RuntimeError):
    """流程执行错误。"""


class UserInputError(FlowError):
    """用户输入不足或非法。"""


@dataclass(frozen=True)
class Prompt:
    """流程暂停时交给外部的提问；HTTP 会话下一次请求用用户回复继续。"""

    question: str


@dataclass
class FlowConfig:
    city: str | None = None
    origin: str | None = None
    destination: str | None = None
    product: str | None = None
    order_id: str | None = None
    caller_phone: str | None = None
    device_location: str | None = None
    server_location: bool = False
    yes: bool = False
    auto: bool = False
    dry_run: bool = False
    wait: int = 0
    poll_interval: int = 10
    interactive: bool = True
    push: bool = True


@dataclass
class SessionState:
    last_order_id: str | None = None
    last_order_status: str | None = None
    last_order_raw: str | None = None
    last_order_message: str | None = None
    # 本次叫车已经确认的起终点与车型：凡是涉及点位的播报都用这里的 Place 渲染，
    # 不让模型自由复述地名（否则会出现"话术说改了、状态没改"）
    origin: Place | None = None
    destination: Place | None = None
    product: str | None = None
    # 设备定位所在城市：起点永远按这个城市搜。目的地跨城（上海虹桥）之后
    # city 会变成上海，如果拿它搜起点就会出现"上海没有找到白塘景苑东门"
    home_city: str | None = None


class Engine:
    """确定性流程编排器：步骤固定，自然语言理解全部交给 LLM。"""

    def __init__(
        self,
        service: DidiService,
        settings: Settings,
        llm: LLMClient,
        *,
        emit: Callable[[str], None] = print,
        prompt: Callable[[str], str] = input,
        locator: Callable[..., Located] = resolve_location,
        state: SessionState | None = None,
    ) -> None:
        self.service = service
        self.settings = settings
        self.llm = llm
        self._emit_callback = emit
        self.prompt = prompt
        self.locator = locator
        self.state = state or SessionState()
        self._transcript: list[dict[str, str]] = []
        self._transcript_lock = threading.Lock()
        self.emit = self._emit_and_remember
        self._monitor: threading.Thread | None = None
        self._monitor_stop: threading.Event | None = None
        self._monitor_order_id: str | None = None
        # 起点候选阶段用户直接报的目的地说法：还没做候选确认，等起点定了再用
        self._pending_destination: str | None = None
        # 地名消歧时模型给出的追问话术，用来替换默认的"是不是 X？"
        self._last_place_ask: str = ""
        # 用户对地名的补充约束（"就是在东沙湖邻里中心里面的"），后面重排候选时加权
        self._place_constraint: str = ""
        # 选车型阶段用户纠正了起终点时，重估后的报价放这里，交回主流程继续
        self._estimate_override: Estimate | None = None
        # 车型阶段用户要求整轮重来时置位，用来结束车型选择
        self._reset_requested = False
        # 发单确认阶段用户改了点位：主流程据此重估后重新确认，而不是终止
        self._place_fixed_at_confirm = False
        # 本次流程是否已经播过具体的终止原因
        self._custom_abort = False

    # ------------------------------------------------------------------ 会话
    def intent_context(self) -> dict:
        """把当前订单和本次会话记录交给 LLM，避免失忆或误判成重新叫车。"""

        # 只喂最近 10 条、每条 300 字：实测把整段会话（3500~4000 字）塞进意图
        # 解析，单轮要多花 1.8~4.05 秒，而这些长回复对"这句是叫车/查单/取消"
        # 的判定几乎没有帮助，报价明细里的长文案尤其没用。
        recent = [
            {"role": item["role"], "content": item["content"][:300]}
            for item in self.conversation()[-10:]
        ]
        context: dict = {"conversation": recent}
        if self.state.last_order_id:
            order: dict = {"order_id": self.state.last_order_id}
            if self.state.last_order_status:
                order["status"] = self.state.last_order_status
            if self.state.last_order_raw:
                order["last_result"] = self.state.last_order_raw[:1000]
            context["active_order"] = order
        return context

    def conversation(self) -> list[dict[str, str]]:
        with self._transcript_lock:
            return list(self._transcript)

    def remember_user(self, text: str) -> None:
        self._remember("user", text)

    def remember_assistant(self, text: str) -> None:
        self._remember("assistant", text)

    def _remember(self, role: str, content: str) -> None:
        text = (content or "").strip()
        if not text:
            return
        with self._transcript_lock:
            self._transcript.append({"role": role, "content": text[:600]})
            if len(self._transcript) > 50:
                del self._transcript[:-50]

    def _emit_and_remember(self, message: str, speak: bool = True) -> None:
        """输出一句话。

        speak=False 表示只给命令行看（例如服务端原始返回），
        不进会话记录——语音链路只播 conversation.messages 里的内容。
        """
        if speak:
            self._remember("assistant", message)
        try:
            self._emit_callback(message, speak)
        except TypeError:
            # 终端/测试里的回调只接受一个参数
            self._emit_callback(message)

    def shutdown(self) -> None:
        self._stop_monitor()

    def _emit_abort_notice(self) -> None:
        """流程中止：具体原因如果已经播过，就不再补一句干巴巴的"已终止"。"""

        if self._custom_abort:
            self._custom_abort = False
            return
        self.emit("已终止叫车流程。")

    def _emit_unresolved_place(self, label: str) -> None:
        """重试到上限仍定不下来时，把终止原因说清楚。"""

        what = "出发地点" if label == "起点" else "目的地"
        self.emit(
            f"现在无法定位您说的{what}，先终止本次叫车。"
            "您可以稍后重新叫车，从推荐的地点中选择一个。"
        )
        self._custom_abort = True

    # ------------------------------------------------------------- 点位播报
    def reset_points(self) -> None:
        """清空起点和终点两个槽位，并让用户从起点重新说一遍。"""

        self.state.origin = None
        self.state.destination = None
        self.state.product = None
        self.emit("好的，起点和终点都清掉了，请先说从哪里出发？")
        # 中止原因已经播过，别再补一句干巴巴的"已终止叫车流程"
        self._custom_abort = True

    def reset_all(self) -> None:
        """整轮重置：起终点、车型、报价一起清掉，回到"请说从哪里出发"。"""

        self.state.origin = None
        self.state.destination = None
        self.state.product = None
        self._pending_destination = None
        self._estimate_override = None
        self.emit("好的，重新来：请说从哪里出发？")
        # 中止原因已经播过，别再补一句"已终止叫车流程"
        self._custom_abort = True

    def _points_text(self) -> str:
        """按状态渲染起终点，例如"起点白塘景苑-东门，终点苏州站-南广场出站口"。"""

        parts: list[str] = []
        if self.state.origin is not None:
            parts.append(f"起点{self.state.origin.name}")
        if self.state.destination is not None:
            parts.append(f"终点{self.state.destination.name}")
        return "，".join(parts)

    def _render_points(self, suffix: str) -> str:
        """起终点相关播报统一从这里出，地名只认状态里的 Place。"""

        head = self._points_text()
        return f"{head}，{suffix}" if head else suffix

    def _render_order_summary(self, option: ProductOption | None) -> str:
        """订单摘要：起点、终点、车型都来自状态，不用模型复述。"""

        parts: list[str] = []
        if self.state.origin is not None:
            parts.append(f"起点：{self.state.origin.name}")
        if self.state.destination is not None:
            parts.append(f"终点：{self.state.destination.name}")
        if option is not None:
            parts.append(f"车型：{option.name}，约{_price(option)}")
        return "，".join(parts)

    def _order_summary(self, option: ProductOption, estimate: Estimate) -> dict:
        """发单确认交给模型看的摘要，点位同样取自状态。"""

        origin = self.state.origin
        destination = self.state.destination
        return {
            "origin": origin.name if origin else "",
            "destination": destination.name if destination else "",
            "product": option.name,
            "category": option.category,
            "price": _price(option),
            "trace_id": estimate.trace_id,
        }

    def _render_order_created(self, option: ProductOption) -> str:
        """下单成功的播报必须带起点名、终点名、车型。"""

        origin = self.state.origin.name if self.state.origin else ""
        destination = self.state.destination.name if self.state.destination else ""
        if origin and destination:
            return (
                f"已下单，{origin}上车，到{destination}，"
                f"车型{option.name}，等司机来了通知您。"
            )
        return f"已下单，车型{option.name}，等司机来了通知您。"

    def _state_message(self, message: str | None, fallback: str) -> str:
        """模型回复只要谈到起终点，就换成状态渲染的话术。

        模型很容易顺着用户把不存在的地名复述一遍（"好的，起点改为白糖景苑127的东门"），
        语音里必须只念状态里的 Place。
        """

        text = (message or "").strip()
        if not text:
            return fallback
        if (self.state.origin or self.state.destination) and any(
            word in text
            for word in ("起点", "终点", "上车", "下车", "目的地", "出发地")
        ):
            head = self._points_text()
            return f"{head}，{fallback}" if head else fallback
        return text

    # ------------------------------------------------------------------ 入口
    def execute(self, intent: Intent, cfg: FlowConfig) -> dict:
        """同步执行：CLI 和测试使用，遇到提问时直接读输入。"""

        return self._drive(self.begin_flow(intent, cfg))

    def begin_flow(self, intent: Intent, cfg: FlowConfig):
        """返回可暂停的流程生成器；HTTP 会话用它实现多轮对话。"""

        return self._flow(intent, cfg)

    def _flow(self, intent: Intent, cfg: FlowConfig):
        if intent.action in (Action.RIDE, Action.ESTIMATE):
            return (yield from self._ride(intent, cfg))
        if intent.action == Action.QUERY:
            return self._query(intent, cfg)
        if intent.action == Action.CANCEL:
            return (yield from self._cancel(intent, cfg))
        raise UserInputError(
            "未能识别操作意图。可以说：帮我从西二旗打车到中关村 / 取消订单 / 查询订单。"
        )

    def _drive(self, flow) -> dict:
        try:
            event = next(flow)
            while True:
                if not isinstance(event, Prompt):
                    event = next(flow)
                    continue
                try:
                    answer = self.prompt(event.question)
                except EOFError as exc:
                    raise UserInputError(
                        "当前环境无法读取输入。非交互模式请加 --yes，"
                        "或显式指定 --origin / --product。"
                    ) from exc
                event = flow.send(answer)
        except StopIteration as stop:
            return stop.value

    @staticmethod
    def advance(flow, answer: str | None = None):
        """HTTP 会话推进一步：返回 (Prompt, None) 或 (None, 最终结果)。"""

        try:
            event = flow.send(answer) if answer is not None else next(flow)
        except StopIteration as stop:
            return None, stop.value
        return event, None

    # ------------------------------------------------------------------ 打车
    def _ride(self, intent: Intent, cfg: FlowConfig):
        total = 3 if intent.action == Action.ESTIMATE else 7
        result: dict = {
            "action": intent.action.value,
            "intent_source": intent.source,
            "dry_run": cfg.dry_run,
        }
        # 中止原因已经单独播过（"无法定位您说的出发地点…"）时，不再补一句"已终止叫车流程"
        self._custom_abort = False
        # 新一轮叫车先清掉上一轮留下的点位，避免旧槽位被当成这一轮的结果
        self.state.origin = None
        self.state.destination = None
        self.state.product = None
        self._pending_destination = None
        self._estimate_override = None
        self._reset_requested = False
        self._place_fixed_at_confirm = False

        city = _normalize_city(cfg.city or intent.city or self.settings.city)

        # 目的地：缺失时由 LLM 解析用户的补充回复（交互模式），也允许随时终止叫车。
        destination_text = cfg.destination or intent.destination
        if not destination_text and cfg.interactive:
            destination_text = yield from self._ask_destination(intent.clarification)
            if destination_text is None:
                self._emit_abort_notice()
                result["status"] = "aborted"
                return result
        if not destination_text:
            raise UserInputError("缺少目的地。请补充「去 XX」，或使用 --destination 指定。")

        # 1. 起点
        origin_text = cfg.origin or intent.origin
        if not origin_text and not (cfg.device_location or cfg.server_location):
            if not cfg.interactive:
                raise UserInputError(
                    "未收到出发位置。终端设备应在请求中携带 device_location=经度,纬度，"
                    "或让用户提供出发地名称，也可使用 --origin 指定。"
                )
            origin_text = yield from self._ask_origin(intent.clarification)
            if origin_text is None:
                self._emit_abort_notice()
                result["status"] = "aborted"
                return result

        if origin_text:
            # 起点优先按设备所在城市搜：用户这句话里若提到外地城市（"去上海虹桥火车站"），
            # 意图城市会被解析成目的地城市，拿它搜起点只会搜出"上海没有白塘景苑东门"。
            origin_city = city
            if city and cfg.device_location:
                device_city = self._device_city(cfg)
                if device_city and device_city != city:
                    origin_city = device_city
            origin, city = yield from self._search_place(
                origin_text, origin_city, None, "起点", cfg
            )
            if origin is None:
                if city is None:
                    self._emit_abort_notice()
                    result["status"] = "aborted"
                    return result
                raise FlowError(f"找不到起点「{origin_text}」，请换个更具体的名称。")
            self._step(1, total, f"起点：{origin.name}（{origin.lng},{origin.lat}）", speak=False)
            if not self.state.home_city and city:
                self.state.home_city = city
        else:
            located = self._locate(cfg)
            city = city or _normalize_city(located.city)
            if not self.state.home_city and city:
                # 记住设备所在城市：后面用户跨城去上海，起点还得回苏州搜
                self.state.home_city = city
            info = self._reverse_geocode_info(located)
            # 逆地理编码只用来取城市和兜底地址：它给的是"…工业园区白塘路"这样一条街，
            # 街从几百米到几公里长，不能当上车点。真正的点位要另外去周边搜。
            candidates = self._pickup_candidates(located, info)
            # 系统定位不带城市时，用 LLM 从地址中提取，避免后续搜索用“全国”报错。
            if not city and info:
                city = _normalize_city(
                    self.llm.interpret_city_reply(
                        info.get("address") or info.get("formatted_address") or "",
                        self.conversation(),
                    ).get("city")
                )
            self._step(
                1,
                total,
                f"定位成功：{_fmt(located.lng)},{_fmt(located.lat)}（{located.source}），"
                f"附近点位：{'、'.join(place.name for place in candidates) or '无'}",
                speak=False,
            )
            if "IP" in located.source:
                self.emit("现在用的是网络定位，位置可能不太准，请您说一下从哪里上车。")
            origin, city = yield from self._confirm_located_origin(
                located, candidates, info, cfg, city
            )
            if origin is None:
                self._emit_abort_notice()
                result["status"] = "aborted"
                return result
        result["origin"] = origin.to_dict()
        self.state.origin = origin

        # 2. 终点
        if self.state.destination is not None:
            # 起点候选阶段用户已经直接报了目的地：用状态里的点位，不再重新搜
            destination = self.state.destination
            self._step(
                2,
                total,
                f"终点：{destination.name}（{destination.lng},{destination.lat}）",
                speak=False,
            )
        else:
            # 起点候选阶段用户已经直接报了目的地：用他说的那句话做终点候选确认
            if self._pending_destination:
                destination_text = self._pending_destination
                self._pending_destination = None
            destination, city = yield from self._search_place(
                destination_text,
                city,
                f"{origin.lng},{origin.lat}",
                "目的地",
                cfg,
            )
            if destination is None:
                if city is None:
                    self._emit_abort_notice()
                    result["status"] = "aborted"
                    return result
                raise FlowError(f"找不到目的地「{destination_text}」，请换个更具体的名称。")
            self._step(
                2,
                total,
                f"终点：{destination.name}（{destination.lng},{destination.lat}）",
                speak=False,
            )
        # 候选确认阶段用户可能改口说了另一个槽位，以状态里的点位为准再对齐一次
        if self.state.origin is not None:
            origin = self.state.origin
        result["origin"] = origin.to_dict()
        result["destination"] = destination.to_dict()
        self.state.origin = origin
        self.state.destination = destination

        # 3. 预估：先报一遍起点终点，避免用户以为没听清而重复说地址
        self.emit(self._render_points("正在查询价格"))
        estimate = self.service.estimate(origin, destination)
        self._step(3, total, "车型与预估价：")
        self._print_estimate(estimate)
        result["estimate"] = {
            "trace_id": estimate.trace_id,
            "products": [product.to_dict() for product in estimate.products],
        }

        if intent.action == Action.ESTIMATE:
            self.emit("仅执行预估，未发单。")
            result["status"] = "estimated"
            return result

        # 4. 选车型：偏好由 LLM 理解；--auto 让 LLM 直接决定，否则交互追问。
        preference = (
            cfg.product or intent.product_preference or self.settings.default_product
        )
        option = yield from self._select_product(
            estimate.products,
            preference,
            cfg,
            city,
            f"{origin.lng},{origin.lat}",
        )
        if option is None:
            self._emit_abort_notice()
            result["status"] = "aborted"
            return result
        if self._estimate_override is not None:
            # 选车型阶段用户纠正了起终点：用重估后的报价继续，别拿旧 trace id 下单
            estimate = self._estimate_override
            self._estimate_override = None
            result["estimate"] = {
                "trace_id": estimate.trace_id,
                "products": [product.to_dict() for product in estimate.products],
            }
            if self.state.origin is not None:
                origin = self.state.origin
            if self.state.destination is not None:
                destination = self.state.destination
            result["origin"] = origin.to_dict()
            result["destination"] = destination.to_dict()

        self._step(
            4,
            total,
            f"已选择：{option.name}（品类代码 {option.category}，约 {_price(option)}）",
        )
        result["selected"] = option.to_dict()
        self.state.product = option.name

        if cfg.dry_run:
            self._step(5, total, "dry-run：校验通过，已跳过发单。")
            result["status"] = "dry_run"
            return result

        if not estimate.trace_id:
            raise FlowError("预估结果缺少「预估流程ID」，无法发单，请重新执行。")

        # 5. 确认
        self._step(5, total, "订单确认：")
        self.emit(self._render_order_summary(option))
        self.emit(f"  预估流程ID：{estimate.trace_id}", speak=False)
        if not cfg.yes:
            if not cfg.interactive:
                raise UserInputError("非交互模式发单必须显式加 --yes。")
            near_origin = f"{origin.lng},{origin.lat}"
            while True:
                summary = self._order_summary(option, estimate)
                if (yield from self._confirm("create_order", summary, cfg, city, near_origin)):
                    break
                if not self._place_fixed_at_confirm:
                    self._emit_abort_notice()
                    result["status"] = "aborted"
                    return result
                # 用户在确认阶段改了起点/终点：重估后重新确认，保留已选车型和会话
                self._place_fixed_at_confirm = False
                estimate = self._estimate_override or estimate
                self._estimate_override = None
                option = _pick_category(option.category, estimate.products) or option
                origin = self.state.origin or origin
                destination = self.state.destination or destination
                result.update(
                    origin=origin.to_dict(),
                    destination=destination.to_dict(),
                    estimate={
                        "trace_id": estimate.trace_id,
                        "products": [product.to_dict() for product in estimate.products],
                    },
                    selected=option.to_dict(),
                )
                self._step(5, total, "订单确认：")
                self.emit(self._render_order_summary(option))
                self.emit(f"  预估流程ID：{estimate.trace_id}", speak=False)

        # 6. 下单
        # 这一步不进会话记录：语音回复只要一句"已下单"，不要"正在创建订单"这类过程话
        self._step(6, total, "正在创建订单...", speak=False)
        order = yield from self._create_order(option, estimate, cfg)
        if order is None:
            self._emit_abort_notice()
            result["status"] = "aborted"
            return result
        self._remember_order(order)
        result.update(
            order_id=order.order_id,
            status=order.status or ("created" if order.order_id else "unknown"),
            raw=order.raw,
        )
        if order.order_id:
            # 语音场景不报订单号：用户听一遍记不住，需要时再查询
            self.emit(self._render_order_created(option))
        self.emit(f"服务端返回：{order.raw}", speak=False)
        if not order.order_id:
            self.emit("警告：未能从返回中解析订单号，请用「查询订单」确认订单状态。")

        # 7. 追踪
        if cfg.wait > 0 and order.order_id:
            self._step(7, total, f"开始追踪订单（最长 {cfg.wait} 秒）：")
            self._track(order.order_id, cfg, result)
        elif order.order_id and cfg.interactive and cfg.push:
            self._start_monitor(order.order_id, cfg)
            self.emit(
                "已开启订单状态推送：司机接单、车牌号和预计到达时间会自动提示。"
                "输入「查询订单」可随时查看，输入 exit 退出。",
                speak=False,
            )
        elif order.order_id:
            # 这条是给命令行看的用法提示，语音里念出来只有"python -m …"的噪音
            self.emit(
                f"提示：可用「python -m didi_taxi 查询订单 --order-id {order.order_id}」查看状态。",
                speak=False,
            )
        return result

    # ------------------------------------------------------------------ 查询
    def _query(self, intent: Intent, cfg: FlowConfig) -> dict:
        order_id = cfg.order_id or intent.order_id or self.state.last_order_id
        self.emit(f"查询订单：{order_id or '当前未完成订单'}")
        order = self.service.query_order(order_id)
        self._remember_order(order)
        self._emit_order_update(order)
        return {
            "action": Action.QUERY.value,
            "order_id": order.order_id,
            "status": order.status,
            "raw": order.raw,
        }

    # ------------------------------------------------------------------ 取消
    def _cancel(self, intent: Intent, cfg: FlowConfig) -> dict:
        order_id = cfg.order_id or intent.order_id or self.state.last_order_id
        if not order_id:
            self.emit("未指定订单号，尝试查询当前未完成订单...")
            current = self.service.query_order(None)
            order_id = current.order_id
        if not order_id:
            raise UserInputError("请提供订单号：--order-id <订单ID>")

        # 语音场景下“取消”往往要立刻生效：DIDI_SKIP_CANCEL_CONFIRM=1 时跳过二次确认。
        # 发单确认不受影响，仍然是 --yes / AGENT_YES 控制。
        if not cfg.yes and not self.settings.skip_cancel_confirm:
            if not cfg.interactive:
                raise UserInputError("非交互模式取消订单必须显式加 --yes。")
            if not (yield from self._confirm("cancel_order", {"order_id": order_id})):
                self.emit("已放弃取消。")
                return {
                    "action": Action.CANCEL.value,
                    "order_id": order_id,
                    "status": "aborted",
                }

        order = self.cancel_order(order_id)
        return {
            "action": Action.CANCEL.value,
            "order_id": order_id,
            "status": order.status or "cancelled",
            "raw": order.raw,
        }

    def cancel_order(self, order_id: str, reason: str = "用户主动取消") -> OrderResult:
        """取消订单，同时停止该订单的后台推送并清理会话状态。"""

        order = self.service.cancel_order(order_id, reason=reason)
        self.emit(f"订单 {order_id} 已取消。")
        self.emit(order.raw, speak=False)
        if self._monitor_order_id == order_id:
            self._stop_monitor()
        if self.state.last_order_id == order_id:
            self.state.last_order_id = None
        self.state.last_order_message = None
        if order.status:
            self.state.last_order_status = order.status
        return order

    # ------------------------------------------------------------------ 内部
    def _locate(self, cfg: FlowConfig) -> Located:
        # 不再先念一句"未指定起点，正在读取定位…"：定位一般 1 秒内就回来，
        # 那句话本身要念 3 秒，用户只能干等。
        return self.locator(
            explicit=cfg.device_location,
            fixed=self.settings.fixed_location if cfg.server_location else None,
            allow_server=cfg.server_location,
        )

    def _device_city(self, cfg: FlowConfig) -> str:
        """设备定位所在城市；拿不到就返回空串，调用方退回意图城市。"""

        try:
            located = self._locate(cfg)
        except Exception:
            return ""
        if not located:
            return ""
        city = _normalize_city(located.city)
        if city:
            return city
        # 终端设备只上报经纬度（city=None），而跨城时"起点该用哪个城市搜"全靠这个值：
        # 拿不到就只能拿目的地城市去搜，结果是"上海没有找到起点白塘景苑东门"。
        # 这里逆地理补一次，结果按坐标记住，同一单不会重复打枪。
        key = f"{_fmt(located.lng)},{_fmt(located.lat)}"
        if key in _DEVICE_CITY_CACHE:
            return _DEVICE_CITY_CACHE[key]
        info = self._reverse_geocode_info(located)
        city = _normalize_city(info.get("city"))
        if not city and info:
            city = _normalize_city(
                self.llm.interpret_city_reply(
                    info.get("address") or info.get("formatted_address") or "",
                    self.conversation(),
                ).get("city")
            )
        if len(_DEVICE_CITY_CACHE) > 64:
            _DEVICE_CITY_CACHE.clear()
        _DEVICE_CITY_CACHE[key] = city
        return city

    def _ask_destination(self, clarification: str | None) -> str | None:
        """目的地缺失时，让 LLM 从用户的每一句补充里提取目的地。"""

        question = clarification or "请问您要去哪里？"
        while True:
            answer = yield from self._ask(question)
            data = self.llm.interpret_destination_reply(answer, self.conversation())
            if data.get("cancelled"):
                return None
            destination = (data.get("destination") or "").strip()
            if destination:
                return destination
            self.emit(data.get("message") or "请问您要去哪里？")
            question = "请问您要去哪里？"

    def _ask_origin(self, clarification: str | None) -> str | None:
        """没有终端定位坐标时，让 LLM 从用户回复中提取出发地。"""

        question = clarification or "请问您从哪里出发？"
        while True:
            answer = yield from self._ask(question)
            data = self.llm.interpret_origin_text(answer, self.conversation())
            if data.get("cancelled"):
                return None
            origin = (data.get("origin") or "").strip()
            if origin:
                return origin
            self.emit(data.get("message") or "请问您从哪里出发？")
            question = "请问您从哪里出发？"

    def _ask_city(self, question: str) -> str | None:
        """城市缺失或城市无效时，用 LLM 从用户回复中提取城市。"""

        while True:
            answer = yield from self._ask(question)
            data = self.llm.interpret_city_reply(answer, self.conversation())
            if data.get("cancelled"):
                return None
            city = _normalize_city(data.get("city"))
            if city:
                self.emit(f"好的，城市按{city}来。")
                return city
            self.emit(data.get("message") or "请问在哪个城市？")
            question = "请问在哪个城市？"

    def _search_place(
        self,
        keywords: str,
        city: str | None,
        near: str | None,
        label: str,
        cfg: FlowConfig,
    ) -> tuple[Place | None, str | None]:
        """搜索地点；城市缺失或服务端报 CITY_NOT_FOUND 时，让 LLM 引导用户补充城市。"""

        search_city = _normalize_city(city)
        if label in ("起点", "上车点"):
            # 起点在城市这件事上永远跟着设备走：目的地跨到上海以后，city 已经变成上海，
            # 再拿上海去搜"白塘景苑东门"就是"上海没有找到起点…最接近的是苏州的…"。
            home_city = self.state.home_city or (
                self._device_city(cfg) if cfg.device_location else ""
            )
            if home_city:
                search_city = home_city
        guard_rounds = 0
        detail_rounds = 0
        verify_rounds = 0
        while True:
            if search_city:
                # "苏州的白塘景苑东门""上海的虹桥火车站"：城市前缀留在搜索词里，
                # 名字贴合度会被拉低（9 个字里只中 6 个），白白多问一轮
                keywords = _strip_city_prefix(keywords, search_city)
            request_city = search_city or "全国"
            try:
                places = self._search_with_retry(keywords, request_city, near)
                if not places:
                    # 用户口述的地名和地图 POI 很少逐字一致（"橘子酒店问津路店"、
                    # "白塘景苑127的山庄"）。一次搜不到就按"归一化 → 地名主干 →
                    # 分店路名"逐级改写重搜，别直接判"没找到"再让用户重说。
                    for variant in search_variants(keywords):
                        try:
                            found = self._search_with_retry(variant, request_city, near)
                        except (MCPError, DidiServiceError):
                            found = []
                        if found:
                            print(
                                f"[MAP] 改写重搜「{keywords}」->「{variant}」",
                                file=sys.stderr,
                            )
                            keywords = variant
                            places = found
                            break
            except (MCPError, DidiServiceError) as exc:
                if not _is_city_error(exc):
                    if _is_rate_limited(exc):
                        # 地图限流/配额用尽：语音场景不能回 400，让用户过几秒再说
                        self.emit("地图服务暂时忙不过来，请稍等几秒再说一次。")
                        return None, None
                    raise FlowError(f"搜索{label}「{keywords}」失败：{exc}") from exc
                if not cfg.interactive:
                    raise FlowError(
                        f"缺少可用的城市信息，无法搜索{label}「{keywords}」。请用 --city 指定城市。"
                    ) from exc
                search_city = yield from self._ask_city(
                    f"没找到{label}所在的城市，请问在哪个城市？"
                )
                if search_city is None:
                    return None, None
                continue

            cross_city = False
            if search_city:
                # 用户说的地点可能就在别的城市（定位在苏州、目的地是上海虹桥火车站）：
                # 限定城市搜出来的全是"沾边但不叫这个名字"的点（虹桥/虹桥酒店…），
                # 这里按名字贴合度判断，贴不上就放开城市再搜一次。
                best = max(
                    (_name_score(_strip_point_words(keywords), place.name) for place in places),
                    default=0.0,
                )
                if not places or best < 0.7:
                    try:
                        fallback = self._search_with_retry(keywords, "全国", near)
                    except (MCPError, DidiServiceError):
                        fallback = []
                    # 名字对不上就不要（否则会出现"苏州叫车、订单落在北京"）。
                    # 再加一道：外地命中必须"用户自己说了那个城市"，或者候选名里
                    # 原样包含查询词——否则"学校用车"会匹配到潍坊的"…用车点…学院…"
                    matched = [
                        place
                        for place in fallback
                        if _name_matches(keywords, place.name)
                        and (
                            _mentions_city(keywords, place.city)
                            or _clean_place_reply(keywords) in (place.name or "")
                        )
                    ]
                    if matched:
                        places = matched
                        cross_city = True

            if places:
                candidates = _dedupe_places(places)[:5]
                # 枢纽目的地（火车站/机场…）补搜落客平台与进站口：
                # 主搜索的头几条常常是"出站口/地铁站"，根本不是下车点。
                # 标签有两种写法（"目的地"/"终点"），漏一种就会有路径绕过补搜。
                if (
                    label in ("目的地", "终点")
                    and _is_hub(keywords)
                    and not _point_words(keywords)
                ):
                    candidates = self._hub_destination_candidates(
                        keywords,
                        candidates,
                        # 全国搜来的候选，补搜也得放开城市，否则一个都补不到
                        None if cross_city else search_city,
                        near,
                    )
                preset: Place | None = None
                # 地名校验：搜索结果和用户说的对不上（方言、ASR 把"一二期"听成"127"）
                # 时不写入状态，先问一句"是不是 XX"，认可了才用。
                # 比对前先去掉"出发平台/东门"这类点位词：枢纽名对得上就算对得上。
                match_key = _strip_point_words(keywords)
                if not candidates:
                    # 搜索一条都没返回（"苏州火车站二楼"这种组合地图常给空）：
                    # 不能在空列表上取 [0]，直接让用户换个说法
                    verify_rounds += 1
                    if verify_rounds > CHOICE_ATTEMPTS:
                        self._emit_unresolved_place(label)
                        return None, None
                    self.emit(
                        f"没找到{_short_place_text(keywords)}，"
                        "您再说一次具体名称，或者换个附近的地标？"
                    )
                    answer = yield from self._ask(f"请再说一次{label}的名称：")
                    if answer is None:
                        return None, None
                    kind = self._gate_place_answer(answer)
                    if kind == "abort":
                        self._abort_now()
                        return None, None
                    if kind == "other":
                        # "是的是的""现在不需要""什么"这类不是地名：拿去搜只会搜出
                        # "是阿绳阿的民宿""联动云用车点潍坊学院…"这种噪音
                        self.emit("没听清，麻烦说一下具体的路名或者小区名。")
                        answer = yield from self._ask(f"请再说一次{label}的名称：")
                        if answer is None:
                            return None, None
                        kind = self._gate_place_answer(answer)
                        if kind == "abort":
                            self._abort_now()
                            return None, None
                        if kind != "place":
                            self._emit_unresolved_place(label)
                            return None, None
                    landmark = extract_landmark(answer)
                    if landmark:
                        # "就是在东沙湖邻里中心里面的"：把地标记下来，重排候选时加权
                        self._place_constraint = landmark
                    keywords = _clean_place_reply(answer) or answer
                    continue
                matched = any(
                    _name_matches(match_key, place.name) for place in candidates
                )
                # 不论字面是否"过了线"都算一遍贴合度：用户说"白塘景苑东区东门"、
                # 候选叫"白塘景苑东区-东门"时 _name_matches 会认成"对上"，然后只把
                # 候选念一遍让用户报序号，白白多问一句。分数够高且明显领先就直接定。
                constraint = self._place_constraint
                scored: list[float] = []
                for place in candidates:
                    value = score_place(match_key, place.name, place.address or "")
                    if constraint and constraint in (
                        (place.name or "") + (place.address or "")
                    ):
                        # 用户补充的地标（"在东沙湖邻里中心里面的"）命中候选的
                        # 名称或地址时直接加权：这比字面相似度可信得多
                        value = min(1.0, value + 0.35)
                    scored.append(value)
                best = max(range(len(scored)), key=lambda i: scored[i])
                second = sorted(scored)[-2] if len(scored) > 1 else 0.0
                if scored[best] >= 0.78 and (
                    len(candidates) == 1 or scored[best] - second >= 0.12
                ):
                    # 同音字/楼栋写法对得上（"橘子酒店"/"桔子酒店"、"127的山庄"/
                    # "1273幢"），或者归一化后完全一致，直接认，不用再问一句
                    preset = candidates[best]
                    print(
                        f"[MAP] 模糊命中「{keywords}」≈「{preset.name}」"
                        f"（{scored[best]:.2f}）",
                        file=sys.stderr,
                    )
                    matched = True
                elif not matched and scored[best] >= 0.45:
                    # 中间地带（分店名对不齐、地址相近）：让模型在候选里裁决，
                    # 它要说没把握就返回 None，退回原来的追问
                    preset = self._disambiguate_place(
                        keywords, candidates, scored, label
                    )
                    matched = preset is not None
                if not matched:
                    verify_rounds += 1
                    if verify_rounds > CHOICE_ATTEMPTS:
                        self._emit_unresolved_place(label)
                        return None, None
                    suggestion = _order_candidates(keywords, candidates, label)[0]
                    if _name_score(match_key, suggestion.name) < 0.5:
                        # 候选全是"沾边"的点（"是不是满是福德HomeBar(打浦桥店)"就是这么来的）：
                        # 名字根本对不上时不要拿一个不相干的地点去问。
                        # 模型已经给出更具体的追问（"只找到白塘景苑东区-东门…您指的是哪一个"）时
                        # 优先用它，别丢回生硬的"没找到"。
                        if self._last_place_ask:
                            self.emit(self._last_place_ask)
                            self._last_place_ask = ""
                        else:
                            self.emit(
                                f"没找到{_short_place_text(keywords)}，"
                                "您再说一次具体名称，或者换个附近的地标？"
                            )
                        answer = yield from self._ask(f"请再说一次{label}的名称：")
                        if answer is None:
                            return None, None
                        kind = self._gate_place_answer(answer)
                        if kind == "abort":
                            self._abort_now()
                            return None, None
                        if kind == "other":
                            self.emit("没听清，麻烦说一下具体的路名或者小区名。")
                            continue
                        keywords = _clean_place_reply(answer) or keywords
                        continue
                    if not cfg.interactive:
                        raise FlowError(
                            f"没有找到{label}「{keywords}」，最接近的是{suggestion.name}，"
                            "请用更完整的名称指定。"
                        )
                    # 追问只念清洗后的地名，别把用户整句原话复读一遍；
                    # 模型给了更具体的追问就优先用它的
                    if self._last_place_ask:
                        self.emit(self._last_place_ask)
                        self._last_place_ask = ""
                    else:
                        self.emit(
                            f"没找到{_short_place_text(keywords)}，是不是{suggestion.name}？"
                        )
                    answer = yield from self._ask(
                        "是的话就说可以，不是的话再说一下名称："
                    )
                    if answer is None:
                        return None, None
                    if _is_affirmative(answer):
                        preset = suggestion
                    else:
                        kind = self._gate_place_answer(answer)
                        if kind == "abort":
                            self._abort_now()
                            return None, None
                        if kind == "other":
                            self.emit("没听清，麻烦说一下具体的路名或者小区名。")
                            continue
                        landmark = extract_landmark(answer)
                        if landmark:
                            # 用户用"在里面/旁边"补充位置时，把它记成约束重排候选，
                            # 之前这句解释是被直接丢掉、继续用旧候选的
                            self._place_constraint = landmark
                        keywords = _clean_place_reply(answer) or keywords
                        continue
                if preset is not None:
                    place = preset
                else:
                    decision = _needs_place_choice(keywords, candidates, label)
                    if decision == "choose":
                        place, chosen_city = yield from self._choose_place(
                            keywords,
                            label,
                            _order_candidates(keywords, candidates, label),
                            cfg,
                            search_city,
                            near,
                        )
                        if place is None:
                            return None, None
                        # 纠正过程中可能换到了别的城市，跟着用户的意思走
                        search_city = chosen_city or search_city
                    elif decision == "more":
                        # 命中一片地方或一栋楼：不允许程序挑一个点顶上，
                        # 否则播报的地名和实际上下车点会完全不是一回事
                        # （实测“苏州工业园区”的坐标落在现代大厦）。
                        detail_rounds += 1
                        if detail_rounds > CHOICE_ATTEMPTS:
                            self._emit_unresolved_place(label)
                            return None, None
                        if not cfg.interactive:
                            raise FlowError(
                                f"{label}「{keywords}」不够具体，无法确定具体点位，"
                                "请改用带门牌或出入口的名称。"
                            )
                        self.emit(
                            f"「{keywords}」范围太大，地图会随便挑一个点当"
                            f"{'上车点' if label == '起点' else '目的地'}。"
                            "请说一个具体的地方，比如哪个门、哪个出入口或哪栋楼。"
                        )
                        answer = yield from self._ask(f"请说一个具体的{label}：")
                        if answer is None:
                            return None, None
                        keywords = _clean_place_reply(answer) or keywords
                        continue
                    else:
                        place = candidates[0]
                place_city = _normalize_city(place.city)
                # 语音识别常把地名听成同音异地（福田→莆田），一旦解析出的地点
                # 不在既定城市，先反问确认，避免按跨城路线估价。
                if search_city and place_city and place_city != search_city:
                    if _mentions_city(keywords, place_city):
                        # 用户自己说了外地城市名（"到苏州火车站"），这不是同音听错。
                        # 再念一遍"深圳没有找到…"只会让人困惑，直接把城市跟过去。
                        self.emit(f"好的，就按{place_city}的{place.name}来。")
                        return place, place_city
                    if guard_rounds >= 1:
                        # 已经反问过一次，用户仍指向这里，就按他的意思继续
                        self.emit(f"好的，就按{place_city}的{place.name}来。")
                        return place, _normalize_city(search_city)
                    guard_rounds = 1
                    message = (
                        f"{search_city}没有找到{label}「{keywords}」，"
                        f"最接近的是{place_city}的{place.name}。"
                    )
                    if not cfg.interactive:
                        raise FlowError(
                            f"{message}如果确实要去{place_city}，请用 --city 指定城市。"
                        )
                    self.emit(message)
                    answer = yield from self._ask(
                        f"请问是{place_city}的{place.name}吗？"
                        f"是的话就说可以，不是的话再说一下{label}："
                    )
                    if answer is None:
                        return None, None
                    if _is_affirmative(answer) and not _has_building_number(answer):
                        # 用户答"是的/可以/就是这个"：说的就是这个外地候选，直接采纳并跟城市，
                        # 不能再把"是的是的"当地名去重搜一遍（会搜出"没找到是是，是不是…"）
                        self.emit(f"好的，就按{place_city}的{place.name}来。")
                        return place, _normalize_city(place_city)
                    keywords = _clean_place_reply(answer) or keywords
                    continue
                return place, _normalize_city(search_city or place_city)

            if cfg.interactive and search_city is None:
                search_city = yield from self._ask_city(
                    f"没有找到{label}「{keywords}」，请问在哪个城市？"
                )
                if search_city is None:
                    return None, None
                continue
            if cfg.interactive:
                # 一个候选都没有：同样不能落库，让用户换个说法再说一次
                verify_rounds += 1
                if verify_rounds > CHOICE_ATTEMPTS:
                    self._emit_unresolved_place(label)
                    return None, None
                self.emit(
                    f"没找到{_short_place_text(keywords)}，"
                    "您再说一次具体名称，或者换个附近的地标？"
                )
                answer = yield from self._ask(f"请再说一次{label}的名称：")
                if answer is None:
                    return None, None
                keywords = _clean_place_reply(answer) or keywords
                continue
            return None, search_city

    def _abort_now(self) -> None:
        """用户放弃叫车：清槽位收尾，不再补"重新来：请说从哪里出发"。"""

        self.emit("好的，这单先不叫了。")
        self.state.origin = None
        self.state.destination = None
        self.state.product = None
        self._pending_destination = None
        self._estimate_override = None
        self._custom_abort = True

    def _abort_if_asked(self, answer: str) -> bool:
        """等地点/选候选时用户说"先不叫了/不用了"：直接收尾，别再当地名去搜。"""

        if not _is_abort(answer):
            return False
        self._abort_now()
        return True

    def _gate_place_answer(self, answer: str) -> str:
        """判断这句话是不是地名：place / abort / other。

        规则先行（覆盖"不需要用车""第一个""东门"这类绝大多数回答），
        只有既不像地名也不像放弃的模糊句子才问一次模型，避免每句都多花一次 LLM。
        """

        raw = answer or ""
        text = _clean_place_reply(raw) or raw
        if _is_abort(text) or _is_abort(raw):
            return "abort"
        if _looks_like_place(text):
            return "place"
        classifier = getattr(self.llm, "classify_place_answer", None)
        if callable(classifier) and getattr(self.llm, "available", False):
            kind = classifier(raw)
            if kind in ("place", "abort"):
                return kind
            return "other"
        return "other"

    def _disambiguate_place(
        self,
        keywords: str,
        candidates: list[Place],
        scored: list[float],
        label: str,
    ) -> Place | None:
        """模糊区的地名消歧：让模型在候选里挑一个，挑不了就给出追问话术。

        规则分数算不准的典型场景：用户说"橘子酒店问津路店"，地图返回
        "桔子酒店(山塘街店)"和"桔子酒店(东沙湖邻里中心店)"，字面上分不出是哪家。
        只在 0.45~0.78 之间才走到这里，常规路径不花这次 LLM 时间。
        """

        self._last_place_ask = ""
        payload = [
            {
                "序号": index + 1,
                "名称": place.name,
                "地址": place.address or "",
                "城市": place.city or "",
            }
            for index, place in enumerate(candidates)
        ]
        known: list[str] = []
        if self.state.origin is not None:
            known.append(f"起点已定：{self.state.origin.name}")
        if self.state.destination is not None:
            known.append(f"终点已定：{self.state.destination.name}")
        if self._place_constraint:
            known.append(f"用户补充的位置线索：{self._place_constraint}")
        try:
            choice = self.llm.choose_place(
                keywords,
                payload,
                constraints="；".join(known),
                last_question=f"请说出{label}的名称",
            )
        except LLMError:
            return None
        pick = choice.get("pick")
        if isinstance(pick, int) and 1 <= pick <= len(candidates):
            place = candidates[pick - 1]
            print(
                f"[MAP] 模型消歧「{keywords}」-> 「{place.name}」"
                f"（规则分 {scored[pick - 1]:.2f}）",
                file=sys.stderr,
            )
            return place
        ask = (choice.get("ask") or "").strip()
        if ask:
            print(f"[MAP] 模型消歧「{keywords}」需要追问：{ask}", file=sys.stderr)
            self._last_place_ask = ask
        return None

    def _choose_place(
        self,
        keywords: str,
        label: str,
        candidates: list[Place],
        cfg: FlowConfig,
        city: str | None = None,
        near: str | None = None,
    ) -> tuple[Place | None, str | None]:
        """多个候选并存时必须让用户自己选，绝不默认取第一条。

        唯一的例外是用户已经说到具体楼栋号（"白塘景苑20幢""3号楼"）：这时
        再让他从一列名字里挑一遍纯属折腾，直接收敛到最相近的那一条，
        只做一句确认（"请问是XXX吗？"）。
        """

        # 兜底：枢纽目的地进入候选前必须拿到落客/进站口这类下车点。首轮搜索
        # 已经补过，但订单确认阶段的纠正重开会从别的入口带着旧候选进来（实测
        # 那时只念"停车场、售票处"），这里按同一个标准再补一次。
        if (
            label in ("目的地", "终点")
            and _is_hub(keywords)
            and not _point_words(keywords)
            and not any(_place_has_point(place.name, _DROPOFF_POINTS) for place in candidates)
        ):
            candidates = self._hub_destination_candidates(keywords, candidates, city, near)

        # 播报最多念两个候选：念三个以上用户记不住，第三个开始说序号也能选。
        names = "、".join(place.name for place in candidates[:2])
        closest = (
            _pick_closest_place(keywords, candidates)
            if _has_building_number(keywords)
            else None
        )
        # 用户说了"东门/南广场/出发平台"这类点位词时，候选先按这个词收敛：
        # 拿"白塘景苑一二期"这种大区名顶替，等于把他说的"东门"丢了。
        missing_point: str | None = None
        points = _point_words(keywords)
        if points:
            focused = _filter_by_points(candidates, points)
            if not focused:
                # 原话再搜一次：点位词可能只出现在别的候选里（"…二楼出发平台"）
                focused = _filter_by_points(
                    self._lookup(_clean_place_reply(keywords) or keywords, city, near),
                    points,
                )
            if len(focused) == 1:
                return focused[0], city
            if focused:
                candidates = focused
                names = "、".join(place.name for place in candidates[:2])
            else:
                # 一个候选都不含这个点位词：明确说"附近没有"，不再按普通候选问
                missing_point = points[0]
        # 用户这句话本身已经点名了某个候选（"白塘景苑东区的东门"→"白塘景苑东区-东门"，
        # "苏州火车站2F进站口"→"苏州站(2F北进站口)"）：候选里能唯一定到一个就直接采纳。
        # 他已经把这个位置说过一遍了，再念一遍候选列表让他挑就是重复追问。
        if points or _has_building_number(keywords):
            named = [
                place for place in candidates if self._named_place(keywords, place.name)
            ]
            if len(named) == 1:
                return self._accept_candidate(named[0], missing_point), city
        # 只问了一个具体点位（"是不是X"）时，用户回"可以/是的/对"就直接认这个
        yes_no_place: Place | None = (
            closest if closest is not None else (candidates[0] if len(candidates) == 1 else None)
        )
        if closest is not None and not cfg.interactive:
            return closest, city
        if not cfg.interactive:
            raise FlowError(
                f"{label}「{keywords}」匹配到多个位置（{names}），"
                "无法自动选择具体点位，请用更完整的名称指定。"
            )
        first_answer: str | None = None
        if closest is not None and self._named_place(keywords, closest.name):
            # 用户自己已经把点位说出来了（"白塘景苑东门"→"白塘景苑-东门"）：
            # 直接采用，不再多问一轮"是不是X"
            return self._accept_candidate(closest, missing_point), city
        if closest is not None:
            self.emit(f"请问是{closest.name}吗？")
            first_answer = yield from self._ask("是的话就说可以，不是的话再说一下具体位置：")
            if first_answer is None:
                return None, city
            if _is_affirmative(first_answer):
                return self._accept_candidate(closest, missing_point), city
        question: str | None = (
            _missing_point_message(missing_point, candidates) if missing_point else None
        )
        researched = False
        for attempt in range(CHOICE_ATTEMPTS):
            if first_answer is not None:
                answer, first_answer = first_answer, None
            else:
                if question is None:
                    if missing_point:
                        # 用户说的点位一个候选都没有：每轮都明确说"附近没有"
                        question = _missing_point_message(missing_point, candidates)
                    elif len(candidates) == 1:
                        self.emit(f"请问是{candidates[0].name}吗？")
                        question = "是的话就说可以，不是的话再说一下具体位置："
                    else:
                        # 一次把候选念全并带上序号：只说"还有N个可选，说名称或序号"
                        # 等于让用户猜名字（实测用户只能追问"还有哪三个"，程序又重念
                        # 同一批前两个，永远拿不到完整列表）
                        self.emit(
                            f"{keywords}附近有：{_numbered_candidates(candidates)}。"
                        )
                        question = "您说名称或序号都行："
                answer = yield from self._ask(question)
                question = None
                if answer is None:
                    return None, city
                kind = self._gate_place_answer(answer)
                if kind == "abort":
                    self._abort_now()
                    return None, None
                if kind == "other" and not _is_affirmative(answer) and not _asks_for_others(answer):
                    # "现在不需要用车/什么"这类不是候选名：别拿它去匹配、也别重念同一批候选
                    self.emit("没听清，您报个序号或者说下名字就行。")
                    continue
            if _asks_for_others(answer):
                # 用户要听完整候选（"还有哪三个"）：把带序号的列表念一遍再问，
                # 不当作"选不出来"，也不消耗 CHOICE_ATTEMPTS 的次数
                self.emit(f"{keywords}附近有：{_numbered_candidates(candidates)}。")
                answer = yield from self._ask("您说名称或序号都行：")
                if answer is None:
                    return None, city
            if _wants_reset_both(answer) or _wants_reset_ride(answer):
                # 起点和终点都要重说（或整轮重来）：一起清空，回到"请先说起点"
                self.reset_all()
                return None, None
            if yes_no_place is not None and _is_affirmative(answer):
                # 用户确认"可以/是的/对"：必须落到槽位，不能又回去问起点
                return self._accept_candidate(yes_no_place, missing_point), city
            if _is_noncommittal(answer):
                suggestion = candidates[0]
                self.emit(f"那我建议{suggestion.name}，可以吗？")
                reply = yield from self._ask("可以就说可以，想换别的直接说名字：")
                if reply is None:
                    return None, city
                if _is_affirmative(reply):
                    return self._accept_candidate(suggestion, missing_point), city
                answer = reply
            # 用户这次的回答已经把候选里的某一条点名了（"苏州火车站2F进站口"
            # →"苏州站(2F北进站口)"）：直接采纳，别让规则挑到名字相近的别的点，
            # 更不要因为"没对上"再念一遍同一批候选。
            # 回答里带"2F/T2"这类字母数字标识时，先在候选里按标识收敛：
            # 否则"苏州火车站2F进站口"会被规则挑成"苏州火车站南进站口"。
            pool = candidates
            marked: list[Place] = []
            marks = re.findall(r"[0-9A-Za-z]{1,4}", answer or "")
            if marks:
                marked = [
                    place
                    for place in candidates
                    if all(mark.lower() in (place.name or "").lower() for mark in marks)
                ]
                if marked:
                    pool = marked
            named = [place for place in pool if self._named_place(answer, place.name)]
            if len(named) == 1:
                return self._accept_candidate(named[0], missing_point), city
            if marks and not marked and not researched:
                # 回答里带了候选全都没有的标识（"苏州火车站2F进站口"里的 2F）：
                # 按这句话重搜一次，别让规则硬挑一个名字相近的点（实测被挑成"南进站口"）
                retext = _clean_place_reply(answer) or answer
                if retext and retext != keywords:
                    researched = True
                    place, new_city = yield from self._search_place(
                        retext, city, near, label, cfg
                    )
                    if place is not None:
                        return place, new_city or city
            # 先按候选本身匹配（名称/点位词/序号/方位）：能对上就是在回答候选
            if _has_building_number(answer):
                chosen = _pick_closest_place(answer, candidates)
                if chosen is None:
                    chosen = _pick_candidate_by_rules(answer, candidates)
            else:
                chosen = _pick_candidate_by_rules(answer, candidates)
            if chosen is not None:
                return self._accept_candidate(chosen, missing_point), city
            # 用户补充了具体点位（"二楼出发平台"）：只有还在说同一个地方时才按
            # 新说法再搜一次，搜到就收敛，搜不到明确说"附近没有这个点"。
            answer_points = _point_words(answer)
            if (
                answer_points
                and _refines_current(keywords, answer)
                and not _filter_by_points(candidates, answer_points)
            ):
                fresh = _filter_by_points(
                    self._lookup(_clean_place_reply(answer) or keywords, city, near),
                    answer_points,
                )
                if not fresh:
                    # 回答只有"东门"这种点位词，单搜点位词什么也搜不到：
                    # 把它拼回原地名再搜一次（"白塘景苑"+"东门"），
                    # 否则会误答"附近没有东门"，而它明明就在同名小区里
                    combined = f"{_short_place_text(keywords)}{answer_points[0]}"
                    if combined != _strip_point_words(keywords):
                        fresh = _filter_by_points(
                            self._lookup(combined, city, near), answer_points
                        )
                if len(fresh) == 1:
                    return fresh[0], city
                if fresh:
                    candidates = fresh[:5]
                    question = (
                        f"{answer_points[0]}这边有："
                        f"{_numbered_candidates(candidates)}，您要哪个？"
                    )
                    continue
                question = _missing_point_message(answer_points[0], candidates)
                continue
            # 改口说了另一个槽位的地点（确认起点时说"苏州火车站二楼出发平台"）：
            # 不能拿当前候选去硬套，先记到另一个槽位，再回头问当前槽位。
            other_text = _extract_correction_place(answer)
            if (
                not _refines_current(keywords, answer)
                and _points_to_other_slot(answer, label)
                and _looks_like_place(other_text)
            ):
                moved = yield from self._hand_over_place(label, other_text, cfg, city, near)
                if moved is not None:
                    moved_name, city = moved
                    question = (
                        f"{'目的地' if label == '起点' else '起点'}记下了：{moved_name}；"
                        f"{label}还差一个："
                        f"{_candidates_question([item.name for item in candidates[:2]])}"
                    )
                    continue
            if answer_points:
                # 用户点名了具体点位：只在含该点位的候选里收敛，绝不交给模型
                # 去挑名字最像的那个（实测"二楼出发口"被挑成模糊的"苏州火车站"）
                focused = _filter_by_points(candidates, answer_points)
                if len(focused) == 1:
                    return self._accept_candidate(focused[0], missing_point), city
                if focused:
                    candidates = focused
                    question = (
                        f"{answer_points[0]}这边有："
                        f"{_numbered_candidates(candidates)}，您要哪个？"
                    )
                    continue
                # 先别急着说"附近没有"：把点位词拼回原地名再搜一次
                # （"白塘景苑"+"东门"→"白塘景苑东门"），同名小区多半有这个门
                if not researched:
                    combined = f"{_short_place_text(keywords)}{answer_points[0]}"
                    if combined != _strip_point_words(keywords):
                        researched = True
                        fresh = _filter_by_points(
                            self._lookup(combined, city, near), answer_points
                        )
                        if len(fresh) == 1:
                            return self._accept_candidate(fresh[0], missing_point), city
                        if fresh:
                            candidates = fresh[:5]
                            question = (
                                f"{answer_points[0]}这边有："
                                f"{_numbered_candidates(candidates)}，您要哪个？"
                            )
                            continue
                question = _missing_point_message(answer_points[0], candidates)
                continue
            chosen = self._pick_candidate_by_llm(answer, candidates)
            if chosen is not None:
                return self._accept_candidate(chosen, missing_point), city
            # 用户重新报了一个地名（"我要去的地方是苏州火车站"）：按新名字重搜一次，
            # 枢纽名必须重新走补搜与排序，别沿用上一批候选
            if any(word in answer for word in _HUB_KEYWORDS):
                retext = _extract_correction_place(answer) or _strip_point_words(
                    _short_place_text(answer)
                )
                if retext and retext != _strip_point_words(keywords):
                    place, city = yield from self._search_place(
                        retext, city, near, label, cfg
                    )
                    if place is not None:
                        return place, city
            if attempt < CHOICE_ATTEMPTS - 1:
                # 不额外"没听清"一句：下一轮直接把候选再念一遍就是追问，
                # 同一批候选不要念两遍
                question = None
        self._emit_unresolved_place(label)
        return None, city

    @staticmethod
    def _named_place(text: str, name: str) -> bool:
        """用户这句话是否已经点名了这个地点。

        点名了就别再问"请问是X吗"——实测用户说"白塘景苑东门"，重搜出来的
        候选里本来就有"白塘景苑-东门"，再让他从同一批里挑一遍是纯重复。
        """

        def core(value: str) -> str:
            value = re.sub(r"[（(].*?[)）]", "", value or "")
            value = re.sub(r"出发|上车|附近|接我", "", value)
            return re.sub(r"[的我你从在到去要把请就啊吧呢，,。.、\-—·\s]", "", value)

        user, target = core(text), core(name)
        if len(user) < 2 or len(target) < 2:
            return False
        if target in user or user in target:
            return True
        # "白塘景苑一期二期的东门" vs "白塘景苑-东门"：允许中间夹修饰词，
        # 按候选名字的字符覆盖率判断，避免"东区东门西侧停车场"被误认。
        covered = sum(1 for char in set(target) if char in user)
        return covered / len(set(target)) >= 0.8

    def _accept_candidate(self, place: Place, missing_point: str | None) -> Place:
        """用户选的候选里没有他说的那个点位：播报里必须把这件事说清楚。

        状态存什么就说什么，不能一边念"出发平台"一边把"南广场出站口"落库。
        """

        if missing_point and not _place_has_point(place.name, [missing_point]):
            self.emit(f"没找到{missing_point}，按您选的{place.name}算。")
        return place

    def _hand_over_place(
        self,
        label: str,
        answer: str,
        cfg: FlowConfig,
        city: str | None,
        near: str | None,
    ):
        """候选确认时用户改口说了另一个槽位的地点：写进那个槽位。

        返回 (要播出来的名字, city)；没定下来返回 None，交回原流程继续追问。
        """

        other_label = "目的地" if label == "起点" else "起点"
        text = _clean_place_reply(answer) or (answer or "").strip()
        if not text:
            return None
        if other_label == "目的地" and not cfg.yes:
            # 起点还没定：终点先按用户原话记下，等起点定了再由主流程做候选确认，
            # 免得用户在这一轮里连着回答两串候选。
            found = self._lookup(text, city, near)
            pick = found[0] if len(found) == 1 else None
            if pick is None:
                pointed = _filter_by_points(found, _point_words(text))
                pick = pointed[0] if len(pointed) == 1 else None
            if pick is not None:
                self.state.destination = pick
                return pick.name, city
            self._pending_destination = text
            return text, city
        place, new_city = yield from self._search_place(
            text, city, near, other_label, cfg
        )
        if place is None:
            return None
        if other_label == "起点":
            self.state.origin = place
        else:
            self.state.destination = place
        return place.name, new_city or city

    def _search_with_retry(
        self, keywords: str, city: str, near: str | None
    ) -> list[Place]:
        """地图搜索：同名搜索走进程级缓存；真搜之间节流，限流时退避重试。

        这个接口对频率很敏感：连着打十几枪就会返回 Rate limit exceeded（-32001），
        而一次叫车光起点/终点/枢纽补搜就要打 3~5 枪。缓存（跨对话 10 分钟）
        + 全局最小间隔 + 退避重试，既避免自己把自己打进限流，也省额度。
        """

        cache_key = (keywords, city, near or "")
        cached = _SEARCH_CACHE.get(cache_key)
        if cached is not None and time.monotonic() - cached[0] < _SEARCH_CACHE_TTL:
            return list(cached[1])
        # 限流是"打得又快又密"触发的：每次真搜之前先排队（最小间隔 + 冷却期），
        # 被判定限流时按 1s、2s、4s 指数退避并叠加抖动，而不是立刻再撞一次
        for attempt in range(_SEARCH_LIMIT_RETRIES + 1):
            _pace_search()
            try:
                places = self.service.search_place(keywords, city, near)
                _note_search_ok()
                break
            except (MCPError, DidiServiceError) as exc:
                if not _is_rate_limited(exc):
                    raise
                _note_rate_limited()
                if attempt >= _SEARCH_LIMIT_RETRIES:
                    raise
                wait = _RATE_LIMIT_BACKOFF * 2 ** attempt
                time.sleep(wait * random.uniform(0.7, 1.3))
        if len(_SEARCH_CACHE) >= _SEARCH_CACHE_MAX:
            _SEARCH_CACHE.clear()
        _SEARCH_CACHE[cache_key] = (time.monotonic(), list(places))
        return places

    def _lookup(
        self, keywords: str, city: str | None, near: str | None
    ) -> list[Place]:
        """纠正点位时只做一次搜索，不再走完整的候选确认流程。"""

        try:
            places = self._search_with_retry(
                keywords, _normalize_city(city) or "全国", near
            )
        except (MCPError, DidiServiceError):
            return []
        return _dedupe_places(places)[:5]

    def _hub_destination_candidates(
        self,
        keywords: str,
        candidates: list[Place],
        city: str | None,
        near: str | None,
    ) -> list[Place]:
        """枢纽目的地补搜落客平台/进站口，并按"能不能下车"排序。

        主搜索对"苏州火车站"只回出站口、地铁站这类名字，直接念出来等于让用户
        在出站口下车。补两枪以后按落客>进站>上车点>停车场>出站口>地铁排。
        """

        base = _short_place_text(keywords) or keywords
        # 站名只认用户说的那个站：腾讯的模糊搜索会顺带回"苏州火车北站/苏州园区火车站"，
        # 若拿候选里的站名反推关键词，补搜就会把别的车站混进来（实测念出"苏州园区站"）。
        tokens = _station_variants(base)
        # 关键词清洗不干净（还残留"目的地/终点"这类前缀）时，token 一个候选都匹配不上，
        # 会把搜到的候选全过滤成空、误报"没找到"。这里兜底保留原候选，不让补搜帮倒忙。
        tokens = [token for token in tokens if not any(w in token for w in ("目的地", "终点", "出发"))]
        if not tokens:
            return candidates

        def keep(place: Place) -> bool:
            name = place.name or ""
            return any(token in name for token in tokens) and not _is_noise_poi(name)

        merged = [place for place in candidates if keep(place)]
        queries = sorted(tokens, key=len, reverse=True)

        def add_from(query: str) -> None:
            for place in self._lookup(f"{query}落客平台", city, near):
                if keep(place):
                    merged.append(place)

        # "落客平台"这一枪通常就能带回下客区/进站口；只有还缺下车点时才补第二枪，
        # 少打一次地图接口（实测这个接口有很紧的配额）。
        for query in queries[:2]:
            add_from(query)
            if any(_place_has_point(place.name, _DROPOFF_POINTS) for place in merged):
                break
        if not any(_place_has_point(place.name, _DROPOFF_POINTS) for place in merged):
            add_from(f"{queries[0]}进站口")
        return _order_candidates(keywords, _dedupe_places(merged)[:10], "目的地")


    def _pick_candidate_by_llm(self, answer: str, candidates: list[Place]) -> Place | None:
        """模型只能在候选里选；越界或解析失败一律当没听懂。"""

        if self.llm is None or not getattr(self.llm, "available", False):
            return None
        try:
            index = self.llm.pick_place(answer, candidates)
        except LLMError:
            return None
        if index is None or index < 1 or index > len(candidates):
            return None
        return candidates[index - 1]

    def _reverse_geocode_info(self, located: Located) -> dict:
        """逆地理编码：只用于取城市和兜底地址，不直接拿去当起点名。"""

        detail = getattr(self.service, "reverse_geocode_info", None)
        info: dict = {}
        if callable(detail):
            info = detail(_fmt(located.lng), _fmt(located.lat)) or {}
        if not info.get("formatted_address"):
            label = self.service.reverse_geocode(_fmt(located.lng), _fmt(located.lat))
            if label:
                info.setdefault("formatted_address", label)
                info.setdefault("address", label)
        return info

    def _pickup_candidates(self, located: Located, info: dict) -> list[Place]:
        """用定位坐标搜附近能上车的点位（小区门、停车场、公交站、商业街）。"""

        finder = getattr(self.service, "nearby_places", None)
        if not callable(finder):
            return []
        keyword = _road_keyword(info.get("address") or "") or _road_keyword(
            info.get("formatted_address") or ""
        )
        if not keyword:
            return []
        try:
            places = finder(_fmt(located.lng), _fmt(located.lat), keyword)
        except (MCPError, DidiServiceError):
            return []
        return _order_pickup_points(places)[:2]

    def _confirm_located_origin(
        self,
        located: Located,
        candidates: list[Place],
        info: dict,
        cfg: FlowConfig,
        city: str | None,
    ) -> tuple[Place | None, str | None]:
        """定位得到的起点必须确认，且只说一句话；附近有多个点就让用户挑。"""

        if not candidates:
            # 附近没搜到点位（例如体验版不支持周边搜索）：退回用定位地址确认，
            # 但只念到道路名，不念"省+市+区"整串。
            origin = Place(
                name=_short_place_name(info) or "当前位置",
                address=f"{_fmt(located.lng)},{_fmt(located.lat)}",
                lng=_fmt(located.lng),
                lat=_fmt(located.lat),
                city=located.city or city,
            )
            return (yield from self._confirm_origin(origin, cfg, city))

        names = [place.name for place in candidates]
        if cfg.yes:
            return candidates[0], city
        if not cfg.interactive:
            raise UserInputError(
                f"已按定位找到附近的上车点：{'、'.join(names)}，"
                "请确认后重试：交互模式可直接确认，非交互模式请加 --yes 或显式指定 --origin。"
            )

        question = _pickup_question(names)
        while True:
            answer = yield from self._ask(question)
            if answer is None:
                return None, city
            # 用户已经点名了列表里的某个位置（"白塘景苑东门"对应候选"白塘景苑东区-东门"）：
            # 直接采用，不能拿同一批候选再问一遍——他已经回答过这个问题了
            named = [
                item for item in candidates if self._named_place(answer, item.name)
            ]
            if len(named) == 1:
                return named[0], city
            chosen = _pick_candidate_by_rules(answer, candidates)
            # 用户报了"XX的东门"，附近同一小区有好几个门/停车场时不要替他挑一个，
            # 把这两个念出来让他选（"白塘景苑-东门 还是 东区东门西侧停车场"）
            related = _related_candidates(answer, candidates)
            exact = chosen is not None and chosen.name in _clean_place_reply(answer)
            if len(related) >= 2 and not exact:
                candidates = related
                names = [place.name for place in related[:2]]
                question = f"附近有：{names[0]}、{names[1]}，您选哪个？说名称或序号都行："
                continue
            if chosen is None and _is_affirmative(answer):
                chosen = candidates[0]
            if chosen is not None:
                return chosen, city
            if _is_noncommittal(answer):
                suggestion = candidates[0]
                reply = yield from self._ask(f"那我建议您从{suggestion.name}上车，可以吗？")
                if reply is None:
                    return None, city
                if _is_affirmative(reply):
                    return suggestion, city
                answer = reply
            keywords = _clean_place_reply(answer)
            if not keywords:
                question = "您从哪儿上车？说个门口或楼下的名字就行："
                continue
            near = f"{_fmt(located.lng)},{_fmt(located.lat)}"
            # 用户报的是目的地名字（"我要去苏州火车站"），不是上车点：记到终点槽位，
            # 再回来接着确认起点，别把它当成上车点去搜。
            # 用户说的明显是另一个地点（"苏州火车站二楼出发平台"），不是上车点：
            # 记到终点槽位，再回来确认起点，别拿上车点候选去硬套。
            other_text = _extract_correction_place(answer)
            if (
                not _refines_current(names[0], answer)
                and _points_to_other_slot(answer, "起点")
                and _looks_like_place(other_text)
            ):
                moved = yield from self._hand_over_place("起点", other_text, cfg, city, near)
                if moved is not None:
                    moved_name, city = moved
                    question = (
                        f"目的地记下了：{moved_name}；"
                        f"起点还差一个：{_candidates_question(names)}"
                    )
                    continue
            # 用户说了别的地方：按正常地点搜索处理，不再猜
            place, city = yield from self._search_place(keywords, city, near, "起点", cfg)
            if place is None:
                return place, city
            # 用户自己报的起点，且搜出来的点位就是他说的那个（"白塘景苑东门"
            # →"白塘景苑-东门"）：念一遍继续往下走，不该再让他确认一轮。
            if self._named_place(keywords, place.name):
                self.emit(f"好的，{place.name}。")
                return place, city
            # 用户给的说法比点位粗（"白塘景苑"→"白塘景苑-东门"）：念一遍让他确认再问终点，
            # 别在同一轮里连问两件事
            reply = yield from self._ask(f"将从{place.name}上车，对吗？")
            if reply is None or _is_affirmative(reply) or _is_noncommittal(reply):
                return place, city
            again = _clean_place_reply(reply)
            if not again:
                return place, city
            place, city = yield from self._search_place(again, city, near, "起点", cfg)
            return place, city

    def _confirm_origin(
        self, origin: Place, cfg: FlowConfig, city: str | None
    ) -> tuple[Place | None, str | None]:
        """自动定位的起点必须经过确认，才能继续估价；确认语义由 LLM 判断。"""

        if cfg.yes:
            return origin, city
        if not cfg.interactive:
            raise UserInputError(
                f"已自动定位起点「{origin.name}」（{origin.lng},{origin.lat}），"
                "请确认后重试：交互模式可直接确认，非交互模式请加 --yes 或显式指定 --origin。"
            )

        # 只说目的地时，直接问一句"是不是从定位的地方出发"，用户答"是"就继续，
        # 不再让用户从头报一遍起点；地名是逆地理编码出来的，坐标不念。
        question = f"您是从{origin.name}出发吗？"
        while True:
            answer = yield from self._ask(question)
            if _wants_reset_both(answer):
                # 起点和终点都要重说：清空两个槽位，从起点重新问
                self.reset_points()
                self._custom_abort = False
                question = "请先说从哪里上车？"
                continue
            data = self.llm.interpret_origin_reply(answer, origin, self.conversation())
            decision = data.get("decision")
            if decision == "accept":
                return origin, city
            if decision == "cancel":
                return None, city
            if decision == "replace":
                replacement = (data.get("origin") or "").strip()
                if not replacement:
                    self.emit(
                        self._state_message(
                            data.get("message"), "那您说一下新的起点在哪里。"
                        )
                    )
                    question = "请问从哪里上车？"
                    continue
                chosen, city = yield from self._search_place(
                    replacement, city, None, "起点", cfg
                )
                if chosen is None:
                    if city is None:
                        return None, None
                    self.emit(f"找不到起点「{replacement}」，麻烦说得再具体一点。")
                    question = "请问从哪里上车？"
                    continue
                # 只声称改过的那一个槽位，不说成终点也确认好了
                self.emit(f"好的，起点改为{chosen.name}。")
                return chosen, city
            self.emit(
                self._state_message(
                    data.get("message"), "请问用这个位置上车可以吗？"
                )
            )
            question = "请问用这个位置上车可以吗？想换的话直接说新的起点："

    def _select_product(
        self,
        products: list[ProductOption],
        preference: str | None,
        cfg: FlowConfig,
        city: str | None = None,
        near: str | None = None,
    ) -> ProductOption | None:
        """偏好、--auto 或交互回复都交给 LLM 映射到真实车型列表。"""

        if cfg.auto or preference:
            data = self.llm.choose_product(
                "", products, preference, self.conversation(), auto=True
            )
            if data.get("cancelled"):
                return None
            option = _pick_category(data.get("category"), products)
            if option is None:
                raise FlowError(data.get("message") or "无法从可用车型中确定选择。")
            return option

        if not cfg.interactive:
            raise UserInputError(
                "未指定车型。非交互模式请用 --product 描述偏好，或加 --auto。"
            )
        return (
            yield from self._choose_product_interactive(
                products, preference, cfg, city, near
            )
        )

    def _choose_product_interactive(
        self,
        products: list[ProductOption],
        preference: str | None,
        cfg: FlowConfig,
        city: str | None = None,
        near: str | None = None,
    ) -> ProductOption | None:
        # 播报里不念序号：网关会把"车型+价格"融成一句再念，序号会被丢掉，
        # 剩下的"说序号都行"就是句空话，用户根本无号可选
        self.emit("您要坐哪种车？说名字就行：")
        for index, product in enumerate(products, start=1):
            self.emit(f"  {index}. {product.name} 约 {_price(product)}")
        question = "您选哪种车？"
        while True:
            raw = yield from self._ask(question)
            if not raw.strip():
                question = "您选哪种车？说名字就行："
                continue
            # 选车型时用户经常直接改口说地点：先按词表判断，别让 LLM 兜底成"没听清"
            handled, option = yield from self._handle_product_stage_reply(
                raw, products, cfg, city, near
            )
            if handled:
                if self._reset_requested:
                    # 整轮重来：车型选择到此结束，主流程不再下单
                    self._reset_requested = False
                    return None
                if option is not None:
                    return option
                question = "您选哪种车？说名字就行："
                continue
            quick = _quick_pick(raw, products)
            if quick is not None:
                return quick
            data = self.llm.choose_product(
                raw, products, preference, self.conversation()
            )
            if data.get("cancelled"):
                return None
            option = _pick_category(data.get("category"), products)
            if option is not None:
                return option
            self.emit(
                self._state_message(
                    data.get("message"), "没听清您想坐哪种车，再说一次？"
                )
            )
            question = "您选哪种车？"

    def _handle_product_stage_reply(
        self,
        raw: str,
        products: list[ProductOption],
        cfg: FlowConfig,
        city: str | None,
        near: str | None,
    ):
        """车型阶段的跨槽位纠错；返回 (是否已处理, 可直接返回的车型)。

        处理四类话：整轮重来、先不选车、改终点/起点、拿不准改哪一项。
        """

        text = (raw or "").strip()
        if not text:
            return False, None
        if _wants_reset_ride(text):
            self.reset_all()
            self._reset_requested = True
            return True, None
        slot = _place_fix_slot(text)
        place_text = _extract_correction_place(text)
        if _is_product_skip(text) and not _looks_like_place(place_text):
            # "先不要选哪种车，我现在是要告诉你…"：先停下选车，别当成没听清
            self.emit("好，先不选车，您说。")
            return True, None
        if not _mentions_place_fix(text):
            return False, None
        if slot is None:
            if not _looks_like_place(place_text):
                # 说了地点但没说改哪一项：问清楚，别猜
                self.emit("您是想改终点，还是想换车型？")
                return True, None
            if self.state.destination is None and self.state.origin is None:
                self.emit("您是想改终点，还是想换车型？")
                return True, None
            # 有地名但分不清槽位：按没定过的那个槽位处理
            slot = "目的地" if self.state.destination is None else "起点"
        if not _looks_like_place(place_text):
            self.emit(f"好，您说一下新的{slot}？")
            answer = yield from self._ask(f"请问新的{slot}是哪里？")
            place_text = _extract_correction_place(answer or "") or (
                _clean_place_reply(answer or "")
            )
            if not place_text:
                self.emit("没听清新的地点，您再说一次？")
                return True, None
        place, city = yield from self._search_place(
            place_text, city, near, slot, cfg
        )
        if place is None:
            if self._custom_abort:
                # 里面已经整轮重置过了，别再追问"目的地还没定"
                self._reset_requested = True
                return True, None
            self.emit(f"{slot}还没定，您再说一次要去哪儿？")
            return True, None
        if slot == "起点":
            self.state.origin = place
        else:
            self.state.destination = place
        origin, destination = self.state.origin, self.state.destination
        if origin is None or destination is None:
            self.emit(f"好的，{slot}改为{place.name}。")
            return True, None
        fresh = self.service.estimate(origin, destination)
        if not fresh.products:
            # 上游偶发返回空列表：先重试一次，别只喊"重新报价"让用户干等
            fresh = self.service.estimate(origin, destination)
        if not fresh.products:
            # 还是空：不能承诺"我重新报一下价"，否则用户会一直等一段不存在的价格
            self.emit(f"好的，{slot}改为{place.name}。价格暂时没查出来，稍后再说一次要哪种车。")
            return True, None
        self.emit(f"好的，{slot}改为{place.name}，我重新报一下价。")
        self._estimate_override = fresh
        self._print_estimate(fresh)
        products[:] = fresh.products
        return True, None

    def _create_order(self, option: ProductOption, estimate: Estimate, cfg: FlowConfig):
        """下单；上游回 -32021（预估已过期）时自动重估并重新确认一次。

        这个错误对用户没有意义，不能以 HTTP 400 抛给语音网关，
        否则用户听到的是一句"系统错误"，只能挂断重来。
        """

        def place_order(trace_id: str | None):
            return self.service.create_order(
                option.category,
                trace_id,
                cfg.caller_phone or self.settings.caller_phone,
            )

        try:
            return place_order(estimate.trace_id)
        except (DidiServiceError, MCPError) as exc:
            if not _is_estimate_expired(exc):
                raise

        origin = self.state.origin
        destination = self.state.destination
        if origin is None or destination is None:
            raise FlowError("缺少起终点信息，无法重新预估，请重新叫车。")
        self.emit("刚才的价格已经过期了，我重新算一下。")
        fresh = self.service.estimate(origin, destination)
        self._print_estimate(fresh)
        if not fresh.trace_id:
            raise FlowError("重新预估结果缺少「预估流程ID」，无法发单，请重新执行。")
        self.emit(self._render_order_summary(option))
        if not cfg.yes:
            if not cfg.interactive:
                raise UserInputError("非交互模式重新预估后发单必须显式加 --yes。")
            if not (yield from self._confirm("create_order", self._order_summary(option, fresh))):
                return None
        return place_order(fresh.trace_id)

    def _confirm(
        self,
        action: str,
        summary: dict,
        cfg: FlowConfig | None = None,
        city: str | None = None,
        near: str | None = None,
    ) -> bool:
        """发单/取消确认：由 LLM 判断用户回复是同意、拒绝还是需要追问。

        发单确认时用户说"终点搞错了"要回到终点确认，不能把整轮叫车终止掉。
        """

        if action == "create_order":
            question = "现在发单吗？"
        else:
            question = "确定取消这个订单吗？"
        # 用户明明要发单、却被语音识别吞成"现在不/现在不在"的情况，不能一次就终止整轮：
        # 实测「现在发单」被识别成「现在不在」「现在不」，一句话就把起终点车型全丢了。
        # 只有出现明确放弃词（取消/不叫了/算了/改天…）或连续两次拒绝才收尾。
        misses = 0
        while True:
            answer = yield from self._ask(question)
            if action == "create_order" and _wants_reset_both(answer):
                # 起点和终点都要重说：两个槽位一起清空，别再确认这单了
                self.reset_points()
                return False
            if action == "create_order" and _wants_reset_ride(answer):
                self.reset_all()
                return False
            if action == "create_order" and _is_product_skip(answer):
                self.emit("好，先不发单，您说。")
                question = "您说，是要改起点还是终点？"
                continue
            if (
                action == "create_order"
                and _mentions_place_fix(answer)
                and not _is_affirmative(answer)
            ):
                fixed = yield from self._fix_place_at_confirm(answer, cfg, city, near)
                if fixed:
                    return False
                question = "那您说一下终点是哪里？"
                continue
            data = self.llm.interpret_confirmation(
                answer, action, summary, self.conversation()
            )
            confirmed = data.get("confirmed")
            if confirmed is True:
                return True
            if confirmed is False:
                if action == "create_order" and not _is_abort(answer):
                    misses += 1
                    if misses < 2:
                        # 缺宾语的"不"很可能只是"发单"两个字被识别丢了，再确认一次
                        self.emit(
                            "您是要现在发单，还是先不叫了？说“发单”我就下单。"
                        )
                        question = "要现在发单吗？"
                        continue
                return False
            self.emit(
                self._state_message(data.get("message"), "是就说是，不是就说不是。")
            )

    def _fix_place_at_confirm(
        self,
        answer: str,
        cfg: FlowConfig | None,
        city: str | None,
        near: str | None,
    ):
        """发起单确认时用户改口说地点：重开对应槽位的候选确认并重估。"""

        slot = _place_fix_slot(answer) or "目的地"
        text = _extract_correction_place(answer)
        if not _looks_like_place(text):
            self.emit(f"好，您说一下新的{slot}是哪里？")
            reply = yield from self._ask(f"请问新的{slot}是哪里？")
            text = _extract_correction_place(reply or "") or _clean_place_reply(reply or "")
            if not _looks_like_place(text):
                return False
        if cfg is None:
            return False
        place, city = yield from self._search_place(text, city, near, slot, cfg)
        if place is None:
            return False
        if slot == "起点":
            self.state.origin = place
        else:
            self.state.destination = place
        origin, destination = self.state.origin, self.state.destination
        if origin is None or destination is None:
            return False
        fresh = self.service.estimate(origin, destination)
        if not fresh.products:
            fresh = self.service.estimate(origin, destination)
            if not fresh.products:
                # 同上：查不到价格就直说，别让用户等一段不会来的报价
                self.emit(f"好的，{slot}改为{place.name}。价格暂时没查出来，稍后再说一次要哪种车。")
                return False
        self.emit(f"好的，{slot}改为{place.name}，我重新报一下价。")
        self._estimate_override = fresh
        self._print_estimate(fresh)
        self._place_fixed_at_confirm = True
        return True

    def _print_estimate(self, estimate: Estimate) -> None:
        for product in estimate.products:
            line = f"  - {product.name}：约 {_price(product)}（品类代码 {product.category}）"
            self.emit(line)
        self.emit(f"  预估流程ID：{estimate.trace_id or '未返回'}")

    def _track(self, order_id: str, cfg: FlowConfig, result: dict) -> None:
        interval = max(3, cfg.poll_interval)
        deadline = time.monotonic() + cfg.wait
        last_status: str | None = None
        while True:
            try:
                current = self.service.query_order(order_id)
            except (MCPError, DidiServiceError) as exc:
                self.emit(f"查询失败，停止追踪：{exc}")
                result["track_error"] = str(exc)
                return
            self._remember_order(current)
            status = current.status or current.raw.strip()[:120]
            if status == last_status:
                self.emit(f"  状态未变化：{status}")
            else:
                self.emit(f"  订单状态：{status}")
                last_status = status
            result["last_status"] = current.status or last_status
            if _is_terminal(current.status or current.raw):
                self.emit("订单已结束，停止追踪。")
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.emit("已达追踪时限，停止追踪。")
                return
            time.sleep(min(interval, remaining))

    # ------------------------------------------------------------------ 主动推送
    def _remember_order(self, order: OrderResult) -> None:
        if order.order_id:
            self.state.last_order_id = order.order_id
        if order.status:
            self.state.last_order_status = order.status
        if order.raw:
            self.state.last_order_raw = order.raw

    def _emit_order_update(self, order: OrderResult) -> None:
        """查询订单时，把服务端原文交给 LLM 解读成用户能看懂的一句话。"""

        try:
            info = self.llm.interpret_order_update(
                order.order_id or "",
                order.raw or "",
                {"status": self.state.last_order_status},
            )
        except LLMError:
            info = {}
        message = (info.get("message") or "").strip()
        if message:
            self.state.last_order_message = message
            self.emit(message)
        elif order.status:
            self.emit(f"当前状态：{order.status}")
        self.emit(f"原始返回：{order.raw}", speak=False)

    def _start_monitor(self, order_id: str, cfg: FlowConfig) -> None:
        self._stop_monitor()
        stop = threading.Event()
        seen = {
            "raw": self.state.last_order_raw or "",
            "status": self.state.last_order_status,
            "pushed_status": self.state.last_order_status,
            "failures": 0,
            # 下单后的第一次轮询只同步状态、不推送：紧跟"已下单"再念一句
            # "订单状态更新：等待应答"是噪音，真正的变化从第二次轮询开始推
            "first": True,
        }
        thread = threading.Thread(
            target=self._monitor_loop,
            args=(order_id, cfg, stop, seen),
            name="didi-order-monitor",
            daemon=True,
        )
        self._monitor_stop = stop
        self._monitor_order_id = order_id
        self._monitor = thread
        thread.start()

    def _stop_monitor(self) -> None:
        stop = self._monitor_stop
        if stop is not None:
            stop.set()
        thread = self._monitor
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.0)
        self._monitor = None
        self._monitor_stop = None
        self._monitor_order_id = None

    def _monitor_loop(
        self,
        order_id: str,
        cfg: FlowConfig,
        stop: threading.Event,
        seen: dict,
    ) -> None:
        interval = max(3, cfg.poll_interval)
        limit = cfg.wait if cfg.wait > 0 else 1800
        deadline = time.monotonic() + limit
        while not stop.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.emit(f"订单 {order_id} 的实时推送已结束，可输入「查询订单」继续查看。")
                return
            try:
                keep = self._monitor_tick(order_id, seen)
            except Exception as exc:  # 后台线程不能把异常抛到主流程
                self.emit(f"订单状态推送已停止：{exc}")
                return
            if not keep:
                return
            # 被限流时拉长间隔接着查：订单在途好几分钟，停掉就再也收不到
            # "司机已接单"这类变化（实测整单漏播，还反过来问用户要继续等吗）。
            wait = max(interval, 60) if seen.pop("slow", False) else interval
            if stop.wait(min(wait, remaining)):
                return

    def _monitor_tick(self, order_id: str, seen: dict) -> bool:
        """轮询一次并推送新信息；返回是否继续轮询。"""

        try:
            current = self.service.query_order(order_id)
        except (MCPError, DidiServiceError) as exc:
            lowered = str(exc).lower()
            if "quota" in lowered or "rate limit" in lowered:
                # 限流不是订单错误：不能累计失败次数把推送停掉，只记日志、慢点再查
                self.emit(f"  查询订单被限流，稍后继续：{exc}", speak=False)
                seen["slow"] = True
                return True
            seen["failures"] = int(seen.get("failures") or 0) + 1
            if seen["failures"] >= 3:
                self.emit(f"订单状态推送已停止：{exc}")
                return False
            return True

        seen["failures"] = 0
        self._remember_order(current)
        raw = current.raw or ""
        if seen.pop("first", False):
            seen["raw"] = raw
            initial = (current.status or "").strip()
            if initial:
                seen["status"] = initial
                seen["pushed_status"] = initial
            return not _is_terminal(current.status or raw)
        if raw == seen.get("raw"):
            return not _is_terminal(current.status or raw)
        seen["raw"] = raw

        try:
            info = self.llm.interpret_order_update(
                order_id,
                raw,
                {"status": seen.get("status")},
            )
        except LLMError:
            info = {}

        status = (info.get("status") or current.status or "").strip()
        if status:
            seen["status"] = status
        message = (info.get("message") or "").strip()
        if not message and status and status != seen.get("pushed_status"):
            message = f"订单状态更新：{status}"
        if message and message != self.state.last_order_message:
            self.state.last_order_message = message
            seen["pushed_status"] = status or seen.get("pushed_status")
            self.emit(message)
        return not _is_terminal(status or raw)

    def _step(self, index: int, total: int, message: str, speak: bool = True) -> None:
        self.emit(f"[{index}/{total}] {message}", speak=speak)

    def _ask(self, message: str):
        """暂停流程并记录提问；用户回复由 CLI 或 HTTP 会话送回。"""

        self._remember("assistant", message)
        answer = yield Prompt(message)
        self._remember("user", answer)
        return answer


def _normalize_city(value: str | None) -> str | None:
    text = (value or "").strip()
    if text.endswith("市"):
        text = text[:-1]
    return text or None


def _mentions_city(text: str, city: str | None) -> bool:
    """用户话里是否直接点了这个城市的名（"苏州"/"苏州市"）。"""

    if not city:
        return False
    return _normalize_city(city) in (text or "")


def _is_city_error(exc: Exception) -> bool:
    text = str(exc).upper()
    return "CITY_NOT_FOUND" in text or "CITY CENTER NOT FOUND" in text


def _is_terminal(text: str | None) -> bool:
    return any(word in (text or "") for word in _TERMINAL_STATUS)


def _pick_category(category: str | None, products: list[ProductOption]) -> ProductOption | None:
    target = str(category).strip() if category is not None else ""
    if not target:
        return None
    for product in products:
        if product.category == target:
            return product
    # 容错：模型偶尔返回车型名而不是品类代码。
    for product in products:
        if product.name == target:
            return product
    return None


def _fmt(value: float) -> str:
    return f"{value:.6f}".rstrip("0").rstrip(".")


def _price(product: ProductOption) -> str:
    if product.price is None:
        return "价格未知"
    if product.coupon_price is not None and product.coupon_price != product.price:
        return f"{product.price:g} 元，券后约 {product.coupon_price:g} 元"
    return f"{product.price:g} 元"


_NEGATIVE_HINTS = ("不要", "不用", "不坐", "别", "换一个", "重新", "取消")

_VAGUE_AREA_SUFFIXES = (
    "园区",
    "工业园",
    "开发区",
    "高新区",
    "新区",
    "城区",
    "区",
    "县",
    "镇",
    "街道",
)


def _is_vague_area(text: str) -> bool:
    """判断用户说的是不是“区/县/街道”这类没法直接上车的泛地名。"""

    value = (text or "").strip().strip("，,。 ")
    if not value or len(value) > 12:
        return False
    return value.endswith(_VAGUE_AREA_SUFFIXES)


# 名称里带这些后缀，说明已经是能上车/下车的具体点位
_SPECIFIC_PLACE_SUFFIXES = (
    "出入口",
    "进站口",
    "出站口",
    "上车点",
    "下车点",
    "落客区",
    "落客点",
    "停车场",
    "航站楼",
    "站台",
    "码头",
    "门",
    "口",
    "号楼",
    "栋",
    "座",
    "层",
)
# 交通枢纽：用户说“火车站/机场”多半是要进站，绝不能默认落到“地铁站”
_HUB_KEYWORDS = ("火车站", "高铁站", "汽车站", "客运站", "机场", "航站楼", "码头", "站")

# 交通枢纽候选的展示顺序：进站/出站 > 落客 > 网约车上车点 > 停车场 > 地铁站。
# 只决定先念哪个、建议哪个，绝不代替用户选择。
_HUB_PRIORITY = ("进站口", "出站口", "落客", "上车点", "停车场", "地铁站")
# 这些后缀说明关键词是一片地方或一栋楼，不是一个具体的上下车点
_VAGUE_PLACE_SUFFIXES = (
    "大厦",
    "中心",
    "广场",
    "园区",
    "工业园",
    "小区",
    "花园",
    "医院",
    "商场",
    "学校",
    "大学",
    "学院",
    "厂区",
    "火车站",
    "高铁站",
    "汽车站",
    "机场",
    "客运站",
    "景区",
)


def _place_is_specific(name: str) -> bool:
    """名称是否已经落到具体点位（某个门、出入口、上车点）。"""

    value = (name or "").strip()
    if not value or value.endswith("地铁站"):
        # 地铁站只是“车站点”，用户说火车站时它不是要去的地方
        return False
    return value.endswith(_SPECIFIC_PLACE_SUFFIXES)


def _is_hub(text: str) -> bool:
    return any(word in (text or "") for word in _HUB_KEYWORDS)


def _is_vague_place(text: str) -> bool:
    value = (text or "").strip().strip("，,。 ")
    if not value:
        return False
    return value.endswith(_VAGUE_PLACE_SUFFIXES)


def _hub_rank(place: Place) -> int:
    name = place.name or ""
    for index, word in enumerate(_HUB_PRIORITY):
        if word in name:
            return index
    return len(_HUB_PRIORITY) + 1


# 终点在枢纽时的排序：先能下车的地方，再是上车点/停车场，最后是出站口/地铁
_DROPOFF_PRIORITY = (
    "落客", "下客", "出发平台", "进站口",
    "广场",
    "网约车", "上车点",
    "停车场", "停车",
)
# 明显不是下车点：地铁站、售票处、充电站一律垫底，别排在"苏州火车站"前面
_DROPOFF_DEMOTE = ("地铁", "售票", "检票", "出口", "充电", "派出所")
_PLAIN_DROPOFF_RANK = 50


def _destination_rank(place: Place) -> int:
    name = place.name or ""
    for index, word in enumerate(_DROPOFF_PRIORITY):
        if word in name:
            return index
    if any(word in name for word in _DROPOFF_DEMOTE):
        return 100
    return _PLAIN_DROPOFF_RANK


# 能下车的点位词：用来判断补搜是否已经够用
_DROPOFF_POINTS = ("落客", "下客", "出发平台", "进站口")


def _station_variants(text: str) -> list[str]:
    """同一车站的几种叫法："苏州火车站" ↔ "苏州站" ↔ "苏州高铁站"。"""

    base = (text or "").strip()
    variants: list[str] = []

    def push(value: str) -> None:
        value = value.strip()
        if len(value) >= 2 and value not in variants:
            variants.append(value)

    push(base)
    for word in ("火车站", "高铁站", "汽车站", "客运站"):
        if word in base:
            stripped = base.replace(word, "")
            push(stripped + "站")
            if word != "火车站":
                push(stripped + "火车站")
    if base.endswith("站") and "火车站" not in base and "高铁站" not in base:
        push(base[:-1] + "火车站")
    return variants


# 名字里带这些的多半不是上下车点（腾讯搜"苏州火车站"会捎回酒店、派出所）
_NOISE_POI_WORDS = ("酒店", "宾馆", "饭店", "公寓", "旅馆", "招待所", "派出所", "充电")


def _is_noise_poi(name: str) -> bool:
    return any(word in (name or "") for word in _NOISE_POI_WORDS)


# 用户嘴里的具体点位词：说了这些词，候选名里就必须真的有它，
# 不能用同名小区/大区顶替（"一二期的东门"不能收成"白塘景苑一二期"）
_POINT_WORDS = (
    "东门", "西门", "南门", "北门", "东南门", "西南门", "东北门", "西北门",
    "南广场", "北广场", "东广场", "西广场",
    "出发平台", "出发层", "出发口", "到达层", "落客平台", "落客区", "落客点",
    "进站口", "出站口", "出入口", "入口", "上车点", "上客点", "下车点", "下客点",
    "售票处", "停车场", "航站楼",
)


def _point_words(text: str) -> list[str]:
    """取出用户话里的具体点位词（东门/南广场/出发平台…）。"""

    value = (text or "").strip()
    if not value:
        return []
    return [word for word in _POINT_WORDS if word in value]


def _place_has_point(name: str, words: list[str]) -> bool:
    value = name or ""
    return any(word in value for word in words)


def _filter_by_points(places: list[Place], words: list[str]) -> list[Place]:
    """只保留名字里带这些点位词的候选；没说话位词时原样返回。"""

    if not words:
        return list(places)
    return [place for place in places if _place_has_point(place.name, words)]


def _missing_point_message(word: str, places: list[Place]) -> str:
    """用户说的门/平台在候选里一个都没有：明确说没有，不许降级换点。"""

    names = "和".join(place.name for place in places[:2])
    if not names:
        return f"附近没有{word}，您再说一个更具体的位置？"
    if len(places) == 1:
        return f"附近没有{word}，只有{names}，要这个吗？"
    return f"附近没有{word}，只有{names}，您要哪个？"


def _exact_place_name(keywords: str, name: str) -> bool:
    """候选名是否就是用户原话（去掉"从/去"这类前后缀后比较）。"""

    return _clean_place_reply(keywords).replace(" ", "") == (name or "").replace(" ", "")


# 明显的地点类型词：说了这些词，基本不是在回答"哪个门/哪个出口"
_PLACE_TYPE_WORDS = (
    "火车站", "高铁站", "机场", "汽车站", "客运站", "地铁站", "站",
    "酒店", "宾馆", "大厦", "广场", "中心", "医院", "小区", "园区",
    "学校", "大学", "码头", "景区", "商场", "公园",
)
# 指向词：明确表示"我要去/到某处"
_PLACE_POINTING_WORDS = ("去", "到", "往", "目的地", "终点")


def _mentions_other_place(text: str) -> bool:
    """这句话像不像在报"另一个地点的名字"，而不是回答当前候选。"""

    value = (text or "").strip()
    if not value:
        return False
    if any(word in value for word in _PLACE_TYPE_WORDS):
        return True
    return _mentions_pointing(value)


def _mentions_pointing(text: str) -> bool:
    """有没有"去/到/往/目的地"这类明确指向说法。"""

    value = (text or "").strip()
    return any(word in value for word in _PLACE_POINTING_WORDS)


# 比较"是不是同一个地点"时要先去掉的点位词和分期修饰
_REFINE_STRIP = _POINT_WORDS + (
    "的", "一期", "二期", "三期", "东区", "西区", "南区", "北区",
)


def _refines_current(base: str, answer: str) -> bool:
    """用户这句话是不是在给当前槽位补细节（"苏州火车站"→"苏州火车站二楼出发平台"）。"""

    base_text = (base or "").strip()
    text = _clean_place_reply(answer)
    if not base_text or not text:
        return False
    # "苏州火车站"和"苏州站"是同一个地方：归一化后再比
    for word in ("火车站", "高铁站", "汽车站", "客运站"):
        base_text = base_text.replace(word, "站")
        text = text.replace(word, "站")
    if base_text in text or text in base_text:
        return True
    core = base_text
    for word in _REFINE_STRIP:
        core = core.replace(word, "")
    core = core.strip()
    if core and core in text:
        return True
    # 首两个字相同也大概率是同一地点（"苏州火车站" vs "苏州站二楼出发平台"）
    return len(core) >= 2 and text[:2] == core[:2]


def _candidates_question(names: list[str]) -> str:
    """把候选念成一句问话：最多两个，一个就直接问是不是。"""

    values = [name for name in names if name][:2]
    if not values:
        return "您选哪个位置？"
    if len(values) == 1:
        return f"是{values[0]}吗？"
    return f"{values[0]}还是{values[1]}？"


# 用户想听剩下的候选（"还有哪些""剩下什么""再念一遍"）：这不是在选择，
# 不能当成没听懂重新问一遍同一批。实测用户连问两次，程序每次都只念前两个。
_ASK_OTHERS_WORDS = (
    "还有哪些", "还有哪个", "还有啥", "还有什么", "还有哪几", "还有几个",
    "剩下", "另外几", "其他几", "其它几", "别的呢", "全部说", "都说说",
    "再念一遍", "再说一遍", "念一下",
)


def _asks_for_others(text: str) -> bool:
    value = (text or "").strip()
    return any(word in value for word in _ASK_OTHERS_WORDS)


def _numbered_candidates(candidates: list[Place], limit: int = 5) -> str:
    """把候选念成"1 XXX，2 YYY"：只说"还有N个可选"用户没法选。"""

    return "，".join(
        f"{index} {place.name}" for index, place in enumerate(candidates[:limit], 1)
    )



# 整轮重来
_RESET_RIDE_HINTS = (
    "重新叫车", "重新来", "重来", "重叫", "重新打", "重新下单", "重新开始叫",
)
# 先不选车/先听我说
_PRODUCT_SKIP_HINTS = (
    "先不要选", "先别选", "先不选", "不选车", "别选车", "先不买车",
    "别急着", "等一下", "先听我说", "先别急", "不是选车",
)
# 地点纠正的说法
_PLACE_FIX_HINTS = (
    "终点", "起点", "目的地", "上车点", "下车点", "出发地", "地址",
    "搞错", "弄错", "错了", "不对", "改一下", "改成", "改到", "换到", "应该是",
)
_DESTINATION_HINTS = ("终点", "目的地", "下车点", "要去", "我要去", "想去的")
_ORIGIN_HINTS = ("起点", "上车点", "出发地", "从哪里上车", "上车的位置", "从哪出发")
# 取"改哪儿"时用的分隔词：取其后面的地名
_PLACE_MARKERS = (
    "终点是", "目的地是", "起点是", "上车点是", "我要去的终点是", "我要去的终点",
    "我要去的地方是", "我要去", "我想去", "我要到", "改到", "改成", "换到",
    "应该是", "是", "去", "到",
)


def _wants_reset_ride(text: str) -> bool:
    """用户是不是要求整轮重新叫车。"""

    value = (text or "").strip()
    return bool(value) and any(word in value for word in _RESET_RIDE_HINTS)


def _is_product_skip(text: str) -> bool:
    """用户是不是明确表示先别选车型。"""

    value = (text or "").strip()
    return bool(value) and any(word in value for word in _PRODUCT_SKIP_HINTS)


def _mentions_place_fix(text: str) -> bool:
    """这句话有没有在说地点/槽位（而不是在选择车型）。"""

    value = (text or "").strip()
    if not value:
        return False
    if any(word in value for word in _PLACE_FIX_HINTS):
        return True
    return any(word in value for word in _PLACE_TYPE_WORDS)


def _place_fix_slot(text: str) -> str | None:
    """纠正的是哪个槽位：返回"起点"/"目的地"，说不清返回 None。"""

    value = (text or "").strip()
    if any(word in value for word in _ORIGIN_HINTS):
        return "起点"
    if any(word in value for word in _DESTINATION_HINTS):
        return "目的地"
    if any(word in value for word in ("上车", "从", "出发地", "从哪")):
        return "起点"
    if any(word in value for word in ("去", "到", "往")):
        return "目的地"
    return None


def _related_candidates(answer: str, candidates: list[Place]) -> list[Place]:
    """用户这句话能同时对上的附近候选（同小区、门/出入口说得通）。

    返回 0/1 个说明能确定或压根对不上；返回多个说明必须先问用户。
    """

    if not candidates:
        return []
    text = _short_place_text(_clean_place_reply(answer))
    if len(text) < 2:
        return []
    head = text[:4]
    points = _point_words(answer)
    related = []
    for place in candidates:
        name = place.name or ""
        if head not in name:
            continue
        if points and not _place_has_point(name, points):
            continue
        related.append(place)
    return related


def _points_to_other_slot(text: str, current_label: str) -> bool:
    """这句话是不是在说另一个槽位。

    语句里出现"从…出发/上车/起点"就算起点、"去/到/终点/目的地"就算终点；
    指向当前槽位的一律不切（"我从…东门出发"绝不能被当成终点）。
    两边都没指向时，再看有没有明显的地点类型词（老逻辑兜底）。
    """

    hint = _place_fix_slot(text)
    if hint is not None:
        return hint != current_label
    return _mentions_other_place(_clean_place_reply(text))


def _looks_like_place(text: str) -> bool:
    """这段文字像不像一个地名，而不是"搞错了/不选车"这类评论。"""

    value = (text or "").strip()
    if len(value) < 2:
        return False
    if any(word in value for word in ("告诉你", "搞错", "弄错", "错了", "不选", "选车")):
        return False
    if any(word in value for word in _PLACE_TYPE_WORDS):
        return True
    if any(word in value for word in _POINT_WORDS):
        return True
    return len(value) >= 3


def _extract_correction_place(text: str) -> str:
    """从"你的终点搞错了，我要去的终点是苏州站的"里取出"苏州站"。"""

    value = (text or "").strip().strip("，,。！？!?、 ")
    if not value:
        return ""
    for marker in _PLACE_MARKERS:
        index = value.rfind(marker)
        if index >= 0:
            tail = value[index + len(marker) :].strip("，,。！？!?、 的")
            if tail:
                return _short_place_text(tail)
    # 没有"去/是"这类标记：先去掉"改/错"这些评判词，剩下的当地名试一次
    cleaned = _clean_place_reply(value)
    for word in ("搞错了", "弄错了", "错了", "不对", "搞错", "弄错", "改一下", "改", "换"):
        cleaned = cleaned.replace(word, "")
    cleaned = cleaned.strip("，,。！？!?、 的")
    return _short_place_text(cleaned) if cleaned else ""


# 追问时报地名用的清洗词：口语填充词不该出现在"没找到X"里
_PLACE_FILLER_WORDS = (
    "这边", "那边", "这里", "那里", "这个", "那个", "附近", "旁边",
    "一期二期", "一期、二期", "一、二期", "二期这边", "一期", "二期", "三期",
)


def _strip_point_words(text: str) -> str:
    """去掉"出发平台/东门"这类点位词，只留下主地名，用于判断"是不是同一个地方"。"""

    value = (text or "").strip()
    if not value:
        return value
    for word in _POINT_WORDS:
        value = value.replace(word, "")
    return value.strip() or (text or "")


def _short_place_text(text: str) -> str:
    """把"我从白塘景苑一期二期这边的东门出发。"洗成"白塘景苑东门"。"""

    value = _clean_place_reply(text).strip("，,。！？!?、 ")
    value = value.replace("，", "").replace(",", "").replace("。", "")
    for word in _PLACE_FILLER_WORDS:
        value = value.replace(word, "")
    value = value.replace("的", "").strip()
    return value or _clean_place_reply(text)


def _dedupe_places(places: list[Place]) -> list[Place]:
    # 同名视为同一个点：主搜索与补搜的坐标常有几十米的差，念两遍"苏州火车站"没有意义
    seen: set[str] = set()
    unique: list[Place] = []
    for place in places:
        key = (place.name or "").strip()
        if key in seen:
            continue
        seen.add(key)
        unique.append(place)
    return unique


def _place_score(keywords: str, place: Place) -> float:
    """候选和用户说法的贴合度，用来决定追问时先念哪个（不代表自动选择）。"""

    name = (place.name or "").strip()
    query = _clean_place_reply(keywords)
    if not name or not query:
        return 0.0
    score = 0.0
    if name == query:
        score += 100
    if query in name:
        score += 40
    elif name in query:
        score += 30
    chars = {ch for ch in query if ch.strip()}
    if chars:
        score += 20 * sum(1 for ch in chars if ch in name) / len(chars)
    if _place_is_specific(name):
        score += 5
    return score


def _order_candidates(
    keywords: str, places: list[Place], label: str | None = None
) -> list[Place]:
    """追问顺序：交通枢纽按"出站口/上车点优先、地铁站最后"，其余按贴合度。"""

    ordered = _dedupe_places(places)
    if _is_hub(keywords) and label == "目的地":
        # 终点是枢纽时，能下车的点位（落客平台/进站口）排前面，出站口/地铁站靠后
        ordered.sort(key=_destination_rank)
    elif _is_hub(keywords):
        ordered.sort(key=_hub_rank)
    else:
        ordered.sort(key=lambda place: _place_score(keywords, place), reverse=True)
    return ordered


_ROAD_PATTERN = re.compile(r"[\u4e00-\u9fa5]{2,6}(?:大道|路|街|巷|弄)")
# 行政区划层级：地址里切掉省市区镇街道，剩下的才是能搜周边的一级
_ADMIN_SPLIT = re.compile(r"省|自治区|市|区|县|镇|街道|乡")
# "工业园区白塘路"这类前缀对搜索和播报都没有意义
_AREA_PREFIXES = ("经济开发区", "工业园区", "开发区", "高新区", "新区", "城区")
# 排序用的“像不像上车点”：小区门/停车场最好，路口、门牌号最差（只决定先念哪个）
_PICKUP_KEYWORDS = (
    "出入口",
    "上车点",
    "门",
    "停车场",
    "公交站",
    "地铁",
    "广场",
    "大厦",
    "商业街",
    "中心",
    "口",
    "栋",
    "幢",
)


def _road_keyword(address: str) -> str:
    """从地址里取最后一级道路名（"…吴中区工业园区白塘路" → "白塘路"）。"""

    value = (address or "").strip()
    if not value:
        return ""
    tail = _ADMIN_SPLIT.split(value)[-1].strip()
    for prefix in _AREA_PREFIXES:
        if tail.startswith(prefix) and len(tail) > len(prefix):
            tail = tail[len(prefix) :]
    if tail.endswith(("大道", "路", "街", "巷", "弄")):
        return tail
    # 最后一段带着门牌号（"白塘路33号"）时，从里面再取一次道路名
    hits = _ROAD_PATTERN.findall(value)
    return hits[-1] if hits else ""


def _short_place_name(info: dict) -> str:
    """兜底确认时念的名字：优先楼栋/POI 名，其次最后一级道路名。"""

    for key in ("display_name", "address_all", "address", "formatted_address"):
        value = str(info.get(key) or "").strip()
        if not value:
            continue
        if key == "display_name":
            return value
        road = _road_keyword(value)
        if road:
            return road
    return ""


def _pickup_rank(place: Place) -> int:
    name = place.name or ""
    for index, word in enumerate(_PICKUP_KEYWORDS):
        if word in name:
            return index
    return len(_PICKUP_KEYWORDS)


def _order_pickup_points(places: list[Place]) -> list[Place]:
    """先按“像不像上车点”分档，同档内保持接口给的距离顺序；同坐标只留一个。

    周边搜索最近的点常常是楼下的餐厅、便利店，那不是一个上车点；
    而"XX-东门""XX-停车场"才是。分档只决定先念哪个，绝不代替用户选。
    """

    ordered = sorted(places, key=_pickup_rank)
    seen: set[tuple[str, str]] = set()
    result: list[Place] = []
    for place in ordered:
        key = (place.lng, place.lat)
        if key in seen:
            continue
        seen.add(key)
        result.append(place)
    return result


def _pickup_question(names: list[str]) -> str:
    """确认起点只念一句：两个候选封顶，越短越好。"""

    values = [name for name in names if name][:2]
    if not values:
        return "您从哪儿上车？"
    if len(values) == 1:
        return f"您是从{values[0]}上车吗？"
    return f"您是从{values[0]}还是{values[1]}上车吗？"


def _has_building_number(text: str) -> bool:
    return building.has_building_number(text)


def _pick_closest_place(text: str, candidates: list[Place]) -> Place | None:
    """用户说的是"地名+楼栋号"时，从候选里挑最相近的一个。

    规则放在 shared/taxi_rules，网关和这里共用同一份，避免两边各改一遍。
    挑不出来返回 None，交给原来的"列候选让用户选"流程兜底。
    """

    cleaned = _clean_place_reply(text)
    index = building.pick_closest(cleaned, [place.name or "" for place in candidates])
    return candidates[index] if index is not None else None


def _needs_place_choice(keywords: str, candidates: list[Place], label: str) -> str | None:
    """判断搜索结果能不能直接当点位用。

    "choose"：多条都和用户说的一致，必须让用户自己选；
    "more"：命中的是一片地方或一栋楼，要用户再给具体位置；
    None：已经落到具体点，可以直接用。
    """

    if not candidates:
        return "more"
    matched = [place for place in candidates if _name_matches(keywords, place.name)]
    if len(matched) >= 2:
        return "choose"
    top = candidates[0]
    if _is_vague_area(keywords):
        return "more"
    if label == "起点" and _is_vague_place(keywords):
        return "more"
    if _is_hub(keywords) or _is_vague_place(keywords):
        # 火车站/机场/商场/医院/小区这类面状地名：搜索结果第一条往往是程序
        # 自己挑的某个出入口（用户从没说过"南广场出站口"），必须让用户确认。
        if len(candidates) >= 2 or not _exact_place_name(keywords, top.name):
            return "choose"
    if _place_is_specific(top.name):
        return None
    if label == "目的地" and len(candidates) >= 2 and not _exact_place_name(
        keywords, top.name
    ):
        # 目的地有多条候选时一律确认，绝不直接取搜索结果第一条
        return "choose"
    return None


_NONCOMMITTAL_HINTS = ("随便", "都行", "都可以", "你定", "你看着办", "无所谓", "不知道", "哪个都")
_AFFIRMATIVE_HINTS = ("可以", "行", "好", "对", "是", "没问题", "确认", "就这个", "就这样")


def _is_noncommittal(text: str) -> bool:
    """用户是否放弃了选择（"随便""都行"），这种情况只能给建议、不能替他拍板。"""

    value = (text or "").strip()
    return any(hint in value for hint in _NONCOMMITTAL_HINTS)


_NEGATIVE_HINTS = ("不对", "不是", "不要", "不用", "不行", "不可以", "错了", "并非")

# 等地点回答的阶段没有 LLM 参与，全靠规则：用户说"先不叫了/不用了"必须能直接收尾，
# 否则会被当地名丢进搜索（实测连念同一批候选，用户只能一直重复"不需要用车"）
_ABORT_HINTS = (
    "不需要用车", "不用叫车", "不叫了", "先不叫", "取消叫车", "不去了", "不用了",
    "不需要了", "算了", "改天", "取消订单", "不打了", "先不要", "不要了",
)


def _is_abort(text: str) -> bool:
    """用户是否在放弃这次叫车（不是在描述地点）。"""

    value = (text or "").strip()
    if not value or len(value) > 24:
        return False
    return any(hint in value for hint in _ABORT_HINTS)


_PLACE_FEATURE_HINTS = (
    "门", "站", "路", "街", "苑", "区", "号", "楼", "广场", "大厦", "机场", "小区",
    "村", "镇", "县", "城", "园", "馆", "口", "中心", "酒店", "停车场", "附近",
    "旁边", "对面", "东", "南", "西", "北", "幢", "弄", "巷", "大道", "广场",
)
# 这些词一出，基本可以断定不是在说地点（不用再花一次模型调用）
_NON_PLACE_HINTS = (
    "不需要", "不用", "不要", "不想", "取消", "算了", "改天", "不去了", "听不清",
    "你说什么", "多少钱", "多久", "为什么", "怎么办", "好的", "可以", "是的", "嗯",
)


def _looks_like_place(text: str) -> bool:
    value = (text or "").strip()
    if len(value) < 2:
        return False
    if re.match(r"^(第?[一二三四五六七八九十0-9]{1,3}[个号条]?|[0-9]{1,2})$", value):
        return True  # "第一个""2"这类序号回答
    if any(hint in value for hint in _NON_PLACE_HINTS):
        return False
    if any(hint in value for hint in _PLACE_FEATURE_HINTS):
        return True
    # 没有地名特征词，但足够长（"白塘景苑"这类半截名字）
    return len(value) >= 4



def _is_affirmative(text: str) -> bool:
    value = (text or "").strip()
    if not value or _is_noncommittal(value):
        return False
    # "不是，是29幢"里有"是"字，但这是在否定，不能当同意
    if any(hint in value for hint in _NEGATIVE_HINTS):
        return False
    return any(hint in value for hint in _AFFIRMATIVE_HINTS)


# 一句话里同时否定起点和终点（"起点和终点都不对""两个都错了"）
_BOTH_SLOTS = re.compile(
    r"(起点|上车点|出发地)[^，。！？]{0,10}(终点|目的地)"
    r"|(终点|目的地)[^，。！？]{0,10}(起点|上车点|出发地)"
)
_BOTH_RESET_WORDS = ("都错了", "都不对", "都错", "重新来", "重来", "重新说", "重新叫")


def _wants_reset_both(text: str) -> bool:
    """用户是不是一次否掉了起点和终点（"起点和终点都不对/重新来"）。"""

    value = (text or "").strip()
    if not value:
        return False
    if any(word in value for word in _BOTH_RESET_WORDS):
        return True
    if not _BOTH_SLOTS.search(value):
        return False
    return any(word in value for word in ("不对", "错", "改", "换", "重新"))


def _is_estimate_expired(exc: Exception) -> bool:
    """上游是否提示预估结果已过期（错误码 -32021）。"""

    text = str(exc)
    return "-32021" in text or ("预估" in text and "过期" in text)


def _is_rate_limited(exc: Exception) -> bool:
    """地图搜索是否被限流（-32001 / Rate limit）。"""

    text = str(exc)
    return "-32001" in text or "rate limit" in text.lower()


_CN_NUMERALS = {
    "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9,
}
# 整句只有一个序号才算"选第几个"：允许"2""第二个""选2""就3吧"
_ORDINAL_ONLY = re.compile(
    r"^[就选要是我]*(?:第)?([1-9一二两三四五六七八九])(?:个|号|条|项)?[吧了的。，,！!]*$"
)


def _pick_candidate_by_rules(answer: str, candidates: list[Place]) -> Place | None:
    """按序号/名称/方位把用户的话对上候选，对不上返回 None，交给模型判断。"""

    text = (answer or "").strip()
    if not text:
        return None
    # 只有整句就是一个序号（"2""第二个""选2"）才把它当选项序号。
    # "白塘景苑12期""18号楼"里的数字是地名的一部分：按旧规则取首位数字，
    # 用户明确说的"一二期东门"会被错配成第一条候选（实测被认成商业街）。
    cleaned = _clean_place_reply(text).replace(" ", "")
    ordinal = _ORDINAL_ONLY.match(cleaned)
    if ordinal:
        value = ordinal.group(1)
        index = int(value) if value.isdigit() else _CN_NUMERALS[value]
        if 1 <= index <= len(candidates):
            return candidates[index - 1]
    # 用户说了"东门/出发平台"这类点位词时，只能匹配名字里同样带这些词的候选，
    # 否则"苏州火车站二楼出发平台"会被"苏州火车站"这四个字带到南广场出站口。
    points = _point_words(text)
    pool = _filter_by_points(candidates, points) if points else list(candidates)
    hits = [place for place in pool if place.name and place.name in text]
    if len(hits) == 1:
        return hits[0]
    for word in ("南", "北", "东", "西"):
        if word in text:
            side = [place for place in pool if word in (place.name or "")]
            if len(side) == 1:
                return side[0]
    # "北广场网约车上车点"这种说法：候选名里通常只有"北广场""上车点"片段
    for place in pool:
        name = place.name or ""
        for sep in ("-", "—", "(", ")", "（", "）", " "):
            name = name.replace(sep, " ")
        parts = [part for part in name.split() if len(part) >= 2]
        if any(part in text for part in parts):
            return place
    return None

_PLACE_PREFIXES = (
    "不对", "不是", "错了", "我说的是", "应该是",
    "我是主人", "主人是我", "是我本人", "我是机主", "是我是我",
    "现在的话",
    "目的地是", "终点是", "目的地", "终点", "上车点是", "下车点是",
    "我的起点是", "起点是", "出发地是", "出发点是",
    "我要去", "我想去", "我要从", "我想从", "我是从", "我是在", "我是要",
    "我在", "我从", "从", "去", "现在",
)
_PLACE_SUFFIXES = ("出发", "上车", "走吧")

_DIGIT_TO_CN = {
    "0": "零", "1": "一", "2": "二", "3": "三", "4": "四", "5": "五",
    "6": "六", "7": "七", "8": "八", "9": "九",
}
_PHASE_DIGITS = re.compile(r"(\d+)(?=\s*期)")


def _phase_digits_to_cn(text: str) -> str:
    """ASR 常把"一二期"写成"12期"，按位还原成中文，否则搜不到真实点位名。"""

    return _PHASE_DIGITS.sub(
        lambda match: "".join(_DIGIT_TO_CN[ch] for ch in match.group(1)), text
    )


def _clean_place_reply(text: str) -> str:
    """把「不对，是从福田香格里拉大酒店出发」清洗成「福田香格里拉大酒店」。"""

    # ASR 常把"目的地"听成"目地"，先归一，否则前缀永远剥不掉
    cleaned = text.strip().replace("目地", "目的地")
    changed = True
    while changed:
        changed = False
        for prefix in _PLACE_PREFIXES:
            if cleaned.startswith(prefix) and len(cleaned) > len(prefix):
                cleaned = cleaned[len(prefix) :].lstrip("，,。 ")
                changed = True
    for suffix in _PLACE_SUFFIXES:
        if cleaned.endswith(suffix) and len(cleaned) > len(suffix):
            cleaned = cleaned[: -len(suffix)]
    # "目的地是上海市的上海虹桥火车站"：城市名后面又重复了一遍地名，
    # 去掉"上海市的"才不会拿整句去搜（实测整句搜出来全是沾边但不叫这个名字的点）。
    # ASR 偶尔会把"的"吞掉，所以"市"和"的"都允许缺省一个。
    repeat_city = re.match(
        r"^(?P<city>[\u4e00-\u9fa5]{2,4})(?:市的|市|的)(?=.*(?P=city))", cleaned
    )
    if repeat_city:
        cleaned = cleaned[repeat_city.end() :]
    return _phase_digits_to_cn(cleaned.strip("，,。 "))


def _strip_city_prefix(keywords: str, city: str | None) -> str:
    """去掉地名前的城市前缀（"苏州的白塘景苑东门" → "白塘景苑东门"）。"""

    text = (keywords or "").strip()
    if not text or not city:
        return text
    for name in {city, city.rstrip("市")}:
        if not name:
            continue
        for prefix in (f"{name}的", f"{name}市"):
            if text.startswith(prefix) and len(text) > len(prefix) + 1:
                return text[len(prefix) :].lstrip("的")
        # "苏州白塘景苑东门"（ASR/模型把"的"吃掉）：去掉城市名后剩下的还像个地名才去，
        # "苏州火车站"这种以城市命名的枢纽不能去（剩下的"火车站"会搜出一堆别的站）
        rest = text[len(name) :]
        if text.startswith(name) and len(rest) >= 4 and not _is_hub(rest):
            return rest
    return text


def _name_score(keywords: str, name: str) -> float:
    """查询词与候选名的贴合度（0~1）：用来判断"本市搜出来的到底是不是你要的那个点"。"""

    query = _clean_place_reply(keywords)
    for mark in ("（", "("):
        index = query.find(mark)
        if index > 0:
            query = query[:index]
    query = query.strip()
    if not query or not name:
        return 0.0
    chars = {ch for ch in query if ch.strip()}
    if not chars:
        return 0.0
    # 注意不能反过来用"短名字出现在长查询里"当满分：用户说"上海虹桥火车站"时，
    # 本市的"虹桥""虹桥村"都会命中，就会误判成本市已经找到了。
    if query in name:
        return 1.0
    return sum(1 for ch in chars if ch in name) / len(chars)


def _name_matches(keywords: str, name: str) -> bool:
    """跨城回退时校验候选地名是否真的对应查询词。

    不限城市搜索会把「东沙湖邻里中心」匹配成「北京通州站」这种毫不相干的点，
    进而真的在异地叫车。这里要求两名字符有足够重合才接受。
    """

    query = _clean_place_reply(keywords)
    for mark in ("（", "("):
        index = query.find(mark)
        if index > 0:
            query = query[:index]
    query = query.strip()
    if not query or not name:
        return False
    if query in name or name in query:
        return True
    # 地名的首字通常是关键区分（苏州站 vs 北京通州站），首字不在候选里就当没匹配上
    if query[0] not in name:
        return False
    chars = {ch for ch in query if ch.strip()}
    hits = sum(1 for ch in chars if ch in name)
    return hits >= max(2, len(chars) // 2 + 1)


def _quick_pick(text: str, products: list[ProductOption]) -> ProductOption | None:
    """用户直接说出车型名称时跳过 LLM，缩短语音应答间隔。

    只在命中明确的车型名（或其简写）时生效，任何否定或不确定的说法都交回 LLM。
    """

    normalized = "".join(text.split())
    if not normalized or any(hint in normalized for hint in _NEGATIVE_HINTS):
        return None

    best: tuple[int, ProductOption] | None = None
    for product in products:
        for alias in _aliases(product.name):
            if alias and alias in normalized:
                if best is None or len(alias) > best[0]:
                    best = (len(alias), product)
    if best is not None:
        return best[1]

    # 语音识别常把车型名听差一个字（惊喜特价→精品特价），用字符重合度兜底，
    # 否则会回一句"列表里没有这个车型"，用户就得重说一遍。
    fuzzy: tuple[float, ProductOption] | None = None
    for product in products:
        chars = {ch for ch in product.name.strip() if ch.strip()}
        if len(chars) < 2:
            continue
        hits = sum(1 for ch in chars if ch in normalized)
        ratio = hits / len(chars)
        if hits >= 2 and ratio >= 0.5 and (fuzzy is None or ratio > fuzzy[0]):
            fuzzy = (ratio, product)
    return fuzzy[1] if fuzzy is not None else None


def _aliases(name: str) -> list[str]:
    """车型名及其口语简写：特惠快车 -> 特惠，优选快车 -> 优选。"""

    name = name.strip()
    if not name:
        return []
    aliases = [name]
    for suffix in ("快车", "专车", "车"):
        if name.endswith(suffix) and len(name) > len(suffix):
            aliases.append(name[: -len(suffix)])
            break
    return aliases
