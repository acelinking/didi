from __future__ import annotations

import re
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

_TERMINAL_STATUS = ("已完成", "已取消", "已结束", "行程结束", "订单完成", "已支付", "已到达")

# 起点/终点反复说不清时最多让用户重说几次。方言识别容易把地名听错，
# 两次就放弃太早了（实测用户连着重说两次被直接终止叫车）。
CHOICE_ATTEMPTS = 5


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
        # 本次流程是否已经播过具体的终止原因
        self._custom_abort = False

    # ------------------------------------------------------------------ 会话
    def intent_context(self) -> dict:
        """把当前订单和本次会话记录交给 LLM，避免失忆或误判成重新叫车。"""

        context: dict = {"conversation": self.conversation()}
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
            origin, city = yield from self._search_place(
                origin_text, city, None, "起点", cfg
            )
            if origin is None:
                if city is None:
                    self._emit_abort_notice()
                    result["status"] = "aborted"
                    return result
                raise FlowError(f"找不到起点「{origin_text}」，请换个更具体的名称。")
            self._step(1, total, f"起点：{origin.name}（{origin.lng},{origin.lat}）", speak=False)
        else:
            located = self._locate(cfg)
            city = city or _normalize_city(located.city)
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

        # 2. 终点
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
        result["destination"] = destination.to_dict()

        # 3. 预估：先报一遍起点终点，避免用户以为没听清而重复说地址
        self.emit(f"起点{origin.name}，终点{destination.name}，正在查询价格")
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
        option = yield from self._select_product(estimate.products, preference, cfg)
        if option is None:
            self._emit_abort_notice()
            result["status"] = "aborted"
            return result

        self._step(
            4,
            total,
            f"已选择：{option.name}（品类代码 {option.category}，约 {_price(option)}）",
        )
        result["selected"] = option.to_dict()

        if cfg.dry_run:
            self._step(5, total, "dry-run：校验通过，已跳过发单。")
            result["status"] = "dry_run"
            return result

        if not estimate.trace_id:
            raise FlowError("预估结果缺少「预估流程ID」，无法发单，请重新执行。")

        # 5. 确认
        self._step(5, total, "订单确认：")
        self.emit(f"  起点：{origin.name}")
        self.emit(f"  终点：{destination.name}")
        self.emit(f"  车型：{option.name}（品类代码 {option.category}，约 {_price(option)}）")
        self.emit(f"  预估流程ID：{estimate.trace_id}")
        if not cfg.yes:
            if not cfg.interactive:
                raise UserInputError("非交互模式发单必须显式加 --yes。")
            summary = {
                "origin": origin.name,
                "destination": destination.name,
                "product": option.name,
                "category": option.category,
                "price": _price(option),
                "trace_id": estimate.trace_id,
            }
            if not (yield from self._confirm("create_order", summary)):
                self._emit_abort_notice()
                result["status"] = "aborted"
                return result

        # 6. 下单
        # 这一步不进会话记录：语音回复只要一句"已下单"，不要"正在创建订单"这类过程话
        self._step(6, total, "正在创建订单...", speak=False)
        order = self.service.create_order(
            option.category,
            estimate.trace_id,
            cfg.caller_phone or self.settings.caller_phone,
        )
        self._remember_order(order)
        result.update(
            order_id=order.order_id,
            status=order.status or ("created" if order.order_id else "unknown"),
            raw=order.raw,
        )
        if order.order_id:
            # 语音场景不报订单号：用户听一遍记不住，需要时再查询
            self.emit("已下单，等司机来了通知您。")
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
        guard_rounds = 0
        detail_rounds = 0
        while True:
            request_city = search_city or "全国"
            try:
                places = self.service.search_place(keywords, request_city, near)
            except (MCPError, DidiServiceError) as exc:
                if not _is_city_error(exc):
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

            if not places and search_city:
                # 用户说的地点可能就在别的城市（定位在深圳、目的地是苏州火车站），
                # 限定城市必然搜不到。先不限城市再搜一次，命中外地后走下面的跨城确认，
                # 而不是直接回“深圳没有苏州火车站”。
                try:
                    fallback = self.service.search_place(keywords, "全国", near)
                except (MCPError, DidiServiceError):
                    fallback = []
                # 名字对不上就不要（否则会出现"苏州叫车、订单落在北京"）
                places = [p for p in fallback if _name_matches(keywords, p.name)]

            if places:
                candidates = _dedupe_places(places)[:5]
                decision = _needs_place_choice(keywords, candidates, label)
                if decision == "choose":
                    place = yield from self._choose_place(
                        keywords, label, _order_candidates(keywords, candidates), cfg
                    )
                    if place is None:
                        return None, None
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
            return None, search_city

    def _choose_place(
        self,
        keywords: str,
        label: str,
        candidates: list[Place],
        cfg: FlowConfig,
    ):
        """多个候选并存时必须让用户自己选，绝不默认取第一条。

        唯一的例外是用户已经说到具体楼栋号（"白塘景苑20幢""3号楼"）：这时
        再让他从一列名字里挑一遍纯属折腾，直接收敛到最相近的那一条，
        只做一句确认（"请问是XXX吗？"）。
        """

        names = "、".join(place.name for place in candidates[:3])
        closest = _pick_closest_place(keywords, candidates)
        if closest is not None and not cfg.interactive:
            return closest
        if not cfg.interactive:
            raise FlowError(
                f"{label}「{keywords}」匹配到多个位置（{names}），"
                "无法自动选择具体点位，请用更完整的名称指定。"
            )
        first_answer: str | None = None
        if closest is not None:
            self.emit(f"请问是{closest.name}吗？")
            first_answer = yield from self._ask("是的话就说可以，不是的话再说一下具体位置：")
            if first_answer is None:
                return None
            if _is_affirmative(first_answer):
                return closest
        for attempt in range(CHOICE_ATTEMPTS):
            if first_answer is not None:
                answer, first_answer = first_answer, None
            else:
                self.emit(f"{keywords}附近有多个位置：{names}。")
                answer = yield from self._ask("您选哪个位置？说名称或序号都行：")
                if answer is None:
                    return None
            if _is_noncommittal(answer):
                suggestion = candidates[0]
                self.emit(f"那我建议{suggestion.name}，可以吗？")
                reply = yield from self._ask("可以就说可以，想换别的直接说名字：")
                if reply is None:
                    return None
                if _is_affirmative(reply):
                    return suggestion
                answer = reply
            # 带楼栋号时先按楼栋号挑：否则"29幢"会被当成序号 2 选到第二条候选
            if _has_building_number(answer):
                chosen = _pick_closest_place(answer, candidates)
                if chosen is None:
                    chosen = _pick_candidate_by_rules(answer, candidates)
            else:
                chosen = _pick_candidate_by_rules(answer, candidates)
            if chosen is None:
                chosen = self._pick_candidate_by_llm(answer, candidates)
            if chosen is not None:
                return chosen
            if attempt < CHOICE_ATTEMPTS - 1:
                self.emit("没听清，您从刚才那几个名字里挑一个吧。")
        self._emit_unresolved_place(label)
        return None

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
            chosen = _pick_candidate_by_rules(answer, candidates)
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
            # 用户说了别的地方：按正常地点搜索处理，不再猜
            near = f"{_fmt(located.lng)},{_fmt(located.lat)}"
            place, city = yield from self._search_place(keywords, city, near, "起点", cfg)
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
            data = self.llm.interpret_origin_reply(answer, origin, self.conversation())
            decision = data.get("decision")
            if decision == "accept":
                return origin, city
            if decision == "cancel":
                return None, city
            if decision == "replace":
                replacement = (data.get("origin") or "").strip()
                if not replacement:
                    self.emit(data.get("message") or "那您说一下新的起点在哪里。")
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
                self.emit(f"好的，从{chosen.name}上车。")
                return chosen, city
            self.emit(data.get("message") or "请问用这个位置上车可以吗？")
            question = "请问用这个位置上车可以吗？想换的话直接说新的起点："

    def _select_product(
        self,
        products: list[ProductOption],
        preference: str | None,
        cfg: FlowConfig,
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
        return (yield from self._choose_product_interactive(products, preference))

    def _choose_product_interactive(
        self, products: list[ProductOption], preference: str | None
    ) -> ProductOption | None:
        self.emit("您要坐哪种车？说名字或者序号都行：")
        for index, product in enumerate(products, start=1):
            self.emit(f"  {index}. {product.name} 约 {_price(product)}")
        question = "您选哪种车？"
        while True:
            raw = yield from self._ask(question)
            if not raw.strip():
                question = "您选哪种车？说名字或者序号都行："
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
            self.emit(data.get("message") or "没听清您想坐哪种车，再说一次？")
            question = "您选哪种车？"

    def _confirm(self, action: str, summary: dict) -> bool:
        """发单/取消确认：由 LLM 判断用户回复是同意、拒绝还是需要追问。"""

        if action == "create_order":
            question = "现在发单吗？"
        else:
            question = "确定取消这个订单吗？"
        while True:
            answer = yield from self._ask(question)
            data = self.llm.interpret_confirmation(
                answer, action, summary, self.conversation()
            )
            confirmed = data.get("confirmed")
            if confirmed is True:
                return True
            if confirmed is False:
                return False
            self.emit(data.get("message") or "是就说是，不是就说不是。")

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
_HUB_KEYWORDS = ("火车站", "高铁站", "汽车站", "客运站", "机场", "航站楼")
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


def _dedupe_places(places: list[Place]) -> list[Place]:
    seen: set[tuple[str, str, str]] = set()
    unique: list[Place] = []
    for place in places:
        key = ((place.name or "").strip(), str(place.lng), str(place.lat))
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


def _order_candidates(keywords: str, places: list[Place]) -> list[Place]:
    """追问顺序：交通枢纽按“出站口/上车点优先、地铁站最后”，其余按贴合度。"""

    ordered = _dedupe_places(places)
    if _is_hub(keywords):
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


# 具体楼栋号：用户已经说到"3幢""20幢""5号楼"这种能钉死到一栋楼的说法
_BUILDING_TOKEN = re.compile(
    r"(?:[0-9]+|[一二三四五六七八九十百零]+)\s*(?:号楼|号院|单元|幢|栋|室)"
)


def _norm_building(token: str) -> str:
    return re.sub(r"\s+", "", token or "").replace("栋", "幢").replace("号楼", "幢")


def _has_building_number(text: str) -> bool:
    return bool(_BUILDING_TOKEN.search(text or ""))


def _overlap_ratio(left: str, right: str) -> float:
    """两个名字的字重合度（按较长的一边归一），0~1。"""

    if not left or not right:
        return 0.0
    pool = list(right)
    hit = 0
    for ch in left:
        if ch in pool:
            pool.remove(ch)
            hit += 1
    return hit / max(len(left), len(right))


def _pick_closest_place(text: str, candidates: list[Place]) -> Place | None:
    """用户说的是"地名+楼栋号"时，从候选里挑最相近的一个。

    楼栋号必须对上（说 20 幢不能挑成 29 幢），再按小区名的字重合度挑；
    挑不出来返回 None，交给原来的"列候选让用户选"流程兜底。
    """

    core = _clean_place_reply(text).replace(" ", "")
    if not core or not candidates:
        return None
    user_building = _BUILDING_TOKEN.search(core)
    user_token = _norm_building(user_building.group(0)) if user_building else ""
    user_base = _BUILDING_TOKEN.sub("", core) if user_building else core
    best: Place | None = None
    best_score = 0.0
    for place in candidates:
        name = place.name or ""
        cand_building = _BUILDING_TOKEN.search(name)
        cand_token = _norm_building(cand_building.group(0)) if cand_building else ""
        base = name.split("-")[0].split("(")[0].split("（")[0]
        base = _BUILDING_TOKEN.sub("", base)
        score = _overlap_ratio(user_base, base) if user_base and base else 0.0
        if user_token and cand_token:
            score += 0.6 if user_token == cand_token else -0.4
        if score > best_score:
            best, best_score = place, score
    return best if best_score >= 0.6 else None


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
    if _place_is_specific(top.name):
        return None
    if _is_vague_area(keywords):
        return "more"
    if label == "起点" and _is_vague_place(keywords):
        return "more"
    return None


_NONCOMMITTAL_HINTS = ("随便", "都行", "都可以", "你定", "你看着办", "无所谓", "不知道", "哪个都")
_AFFIRMATIVE_HINTS = ("可以", "行", "好", "对", "是", "没问题", "确认", "就这个", "就这样")


def _is_noncommittal(text: str) -> bool:
    """用户是否放弃了选择（"随便""都行"），这种情况只能给建议、不能替他拍板。"""

    value = (text or "").strip()
    return any(hint in value for hint in _NONCOMMITTAL_HINTS)


_NEGATIVE_HINTS = ("不对", "不是", "不要", "不用", "不行", "不可以", "错了", "并非")


def _is_affirmative(text: str) -> bool:
    value = (text or "").strip()
    if not value or _is_noncommittal(value):
        return False
    # "不是，是29幢"里有"是"字，但这是在否定，不能当同意
    if any(hint in value for hint in _NEGATIVE_HINTS):
        return False
    return any(hint in value for hint in _AFFIRMATIVE_HINTS)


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
    hits = [place for place in candidates if place.name and place.name in text]
    if len(hits) == 1:
        return hits[0]
    for word in ("南", "北", "东", "西"):
        if word in text:
            side = [place for place in candidates if word in (place.name or "")]
            if len(side) == 1:
                return side[0]
    # "北广场网约车上车点"这种说法：候选名里通常只有"北广场""上车点"片段
    for place in candidates:
        name = place.name or ""
        for sep in ("-", "—", "(", ")", "（", "）", " "):
            name = name.replace(sep, " ")
        parts = [part for part in name.split() if len(part) >= 2]
        if any(part in text for part in parts):
            return place
    return None

_PLACE_PREFIXES = (
    "不对", "不是", "错了", "我说的是", "应该是", "我的起点是", "起点是",
    "我要去", "我想去", "我要从", "我想从", "我是从", "我是在", "我是要",
    "我在", "我从", "从", "去",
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

    cleaned = text.strip()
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
    return _phase_digits_to_cn(cleaned.strip("，,。 "))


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
