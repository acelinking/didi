import unittest
from unittest.mock import patch

from didi_taxi.cli import _exit_session
from didi_taxi import engine as engine_module
from didi_taxi.config import Settings
from didi_taxi.didi_service import DidiServiceError
from didi_taxi.engine import Engine, FlowConfig, SessionState, UserInputError
from didi_taxi.models import (
    Action,
    Estimate,
    Intent,
    Located,
    OrderResult,
    Place,
    ProductOption,
)


def flow(**kwargs):
    """测试默认模拟终端设备已上报定位，避免使用服务器自身位置。"""

    kwargs.setdefault("device_location", "120.7,31.3")
    return FlowConfig(**kwargs)


class FakeService:
    def __init__(self, products=None, query_results=None, label=None, city_error=None):
        self.calls = []
        self.query_results = list(query_results or [])
        self.label = label
        self.city_error = city_error
        self.search_count = 0
        self.products = products or [
            ProductOption("特惠快车", "201", 10, 7),
            ProductOption("快车", "1", 15, 10),
            ProductOption("专车", "8", 30, 25),
            ProductOption("豪华车", "17", 100, 85),
        ]

    def search_place(self, keywords, city, near=None):
        self.calls.append(("search_place", keywords, city, near))
        self.search_count += 1
        if self.city_error and self.search_count == 1:
            raise DidiServiceError(self.city_error)
        return [Place(keywords, f"{city or ''}{keywords}", "116.31", "39.98", city)]

    def reverse_geocode(self, lng, lat):
        return self.label

    def estimate(self, origin, destination):
        self.calls.append(("estimate", origin.name, destination.name))
        return Estimate(self.products, "trace-123", "estimate raw")

    def create_order(self, product_category, estimate_trace_id, caller_car_phone=None):
        self.calls.append(("create_order", product_category, estimate_trace_id))
        return OrderResult("order-abc", None, '{"order_id":"order-abc"}')

    def query_order(self, order_id=None):
        self.calls.append(("query_order", order_id))
        if self.query_results:
            return self.query_results.pop(0)
        return OrderResult(order_id, "已完成", "订单状态：已完成")

    def cancel_order(self, order_id, reason=None):
        self.calls.append(("cancel_order", order_id))
        return OrderResult(order_id, "已取消", "订单已取消")


class FakeLLM:
    """模拟 LLM 理解层，所有回复都来自测试脚本，不在引擎里做规则匹配。"""

    def __init__(
        self,
        *,
        origin=None,
        destination=None,
        product=None,
        confirm=None,
        order_update=None,
        city=None,
        origin_text=None,
    ):
        self.origin_replies = list(origin or [])
        self.destination_replies = list(destination or [])
        self.city_replies = list(city or [])
        self.origin_text_replies = list(origin_text or [])
        self.product_replies = list(product or [])
        self.confirm_replies = list(confirm or [])
        self.order_update_replies = list(order_update or [])
        self.calls = []
        self.histories = []

    def _history(self, kind, history):
        self.histories.append((kind, list(history or [])))

    def interpret_origin_reply(self, text, origin, history=None):
        self.calls.append(("origin", text))
        self._history("origin", history)
        if self.origin_replies:
            return self.origin_replies.pop(0)
        return {"decision": "accept", "origin": None, "message": None}

    def interpret_origin_text(self, text, history=None):
        self.calls.append(("origin_text", text))
        self._history("origin_text", history)
        if self.origin_text_replies:
            return self.origin_text_replies.pop(0)
        return {"cancelled": False, "origin": None, "message": "请告诉我出发地。"}

    def interpret_destination_reply(self, text, history=None):
        self.calls.append(("destination", text))
        self._history("destination", history)
        if self.destination_replies:
            return self.destination_replies.pop(0)
        return {"cancelled": False, "destination": None, "message": "请告诉我目的地。"}

    def interpret_city_reply(self, text, history=None):
        self.calls.append(("city", text))
        self._history("city", history)
        if self.city_replies:
            return self.city_replies.pop(0)
        return {"cancelled": False, "city": None, "message": "请告诉我城市名称。"}

    def choose_product(self, text, products, preference, history=None, auto=False):
        self.calls.append(("product", text, preference, auto))
        self._history("product", history)
        if self.product_replies:
            return self.product_replies.pop(0)
        return {"category": products[0].category, "cancelled": False, "message": None}

    def interpret_confirmation(self, text, action, summary, history=None):
        self.calls.append(("confirm", text, action))
        self._history("confirm", history)
        if self.confirm_replies:
            return self.confirm_replies.pop(0)
        return {"confirmed": True, "message": None}

    def interpret_order_update(self, order_id, raw_text, previous=None):
        self.calls.append(("order_update", order_id, raw_text))
        if self.order_update_replies:
            return self.order_update_replies.pop(0)
        return {
            "status": None,
            "driver_accepted": None,
            "driver_name": None,
            "plate_number": None,
            "eta_minutes": None,
            "message": None,
        }


def make_engine(service, llm=None, prompt=None, emitted=None, city="北京"):
    settings = Settings(mcp_url="http://test", city=city)
    sink = emitted if emitted is not None else []
    return Engine(
        service,
        settings,
        llm or FakeLLM(),
        emit=sink.append,
        prompt=prompt or (lambda message: ""),
        locator=lambda **kwargs: Located(120.7, 31.3, "苏州", "fake"),
        state=SessionState(),
    )


def ride_intent(**overrides):
    data = {
        "action": Action.RIDE,
        "origin": "西二旗",
        "destination": "中关村",
    }
    data.update(overrides)
    return Intent(**data)


class EngineFlowTest(unittest.TestCase):
    def setUp(self) -> None:
        # 搜索结果现在是进程级缓存（跨对话省地图额度），用例之间必须清掉：
        # 否则前一个用例缓存的空结果会让后面的 search_place 断言看不到调用。
        # 同时把搜索节流关掉，单元测试不需要真的等 1 秒。
        engine_module._SEARCH_CACHE.clear()
        engine_module._SEARCH_MIN_INTERVAL = 0.0

    def test_dry_run_auto_uses_llm_choice(self):
        service = FakeService()
        llm = FakeLLM(
            product=[{"category": "201", "cancelled": False, "message": None}]
        )
        engine = make_engine(service, llm)
        cfg = flow(auto=True, dry_run=True, interactive=False)

        result = engine.execute(ride_intent(), cfg)

        self.assertEqual(result["status"], "dry_run")
        self.assertEqual(result["selected"]["category"], "201")
        self.assertNotIn("create_order", [call[0] for call in service.calls])
        product_call = [call for call in llm.calls if call[0] == "product"][0]
        self.assertTrue(product_call[3])  # auto=True

    def test_create_order_uses_llm_selected_product(self):
        service = FakeService()
        llm = FakeLLM(
            product=[{"category": "8", "cancelled": False, "message": None}]
        )
        engine = make_engine(service, llm)
        intent = ride_intent(product_preference="想要宽敞一点的专车")
        cfg = flow(yes=True, interactive=False)

        result = engine.execute(intent, cfg)

        self.assertEqual(result["order_id"], "order-abc")
        create_calls = [call for call in service.calls if call[0] == "create_order"]
        self.assertEqual(create_calls, [("create_order", "8", "trace-123")])

    def test_estimate_only_stops_before_order(self):
        service = FakeService()
        engine = make_engine(service)
        intent = ride_intent(action=Action.ESTIMATE)
        cfg = flow(auto=True, yes=True, interactive=False)

        result = engine.execute(intent, cfg)

        self.assertEqual(result["status"], "estimated")
        self.assertNotIn("create_order", [call[0] for call in service.calls])

    def test_cancel_uses_explicit_order_id(self):
        service = FakeService()
        engine = make_engine(service)
        intent = Intent(action=Action.CANCEL)
        cfg = flow(order_id="123456789012", yes=True, interactive=False)

        result = engine.execute(intent, cfg)

        self.assertIn(result["status"], ("cancelled", "已取消"))
        self.assertIn(("cancel_order", "123456789012"), service.calls)

    def test_non_interactive_requires_yes(self):
        service = FakeService()
        engine = make_engine(service)
        cfg = flow(auto=True, yes=False, interactive=False)

        with self.assertRaises(UserInputError):
            engine.execute(ride_intent(), cfg)
        self.assertNotIn("create_order", [call[0] for call in service.calls])

    def test_located_origin_is_confirmed_before_estimate(self):
        service = FakeService()
        prompts = []
        llm = FakeLLM()
        engine = make_engine(
            service, llm, prompt=lambda message: prompts.append(message) or ""
        )
        intent = ride_intent(origin=None)
        cfg = flow(auto=True, dry_run=True, interactive=True)

        result = engine.execute(intent, cfg)

        # 确认起点只念一句，不再先播"未指定起点，正在读取定位…"再补一长串改口说明
        self.assertTrue(any("您是从当前位置出发吗" in message for message in prompts))
        self.assertTrue(any(call[0] == "origin" for call in llm.calls))
        self.assertEqual(result["origin"]["name"], "当前位置")
        self.assertIn("estimate", [call[0] for call in service.calls])

    def test_located_origin_uses_nearby_pickup_point(self):
        """起点要落到能上车的点位（某个门/停车场），不能拿一条街名当上车点。"""

        class PickupService(FakeService):
            def reverse_geocode_info(self, lng, lat):
                return {
                    "address": "江苏省苏州市吴中区工业园区白塘路",
                    "display_name": "白塘景苑一2期-37幢",
                    "formatted_address": "苏州市江苏省苏州市吴中区工业园区白塘路",
                }

            def nearby_places(self, lng, lat, keywords, radius=500):
                self.calls.append(("nearby_places", keywords))
                return [
                    Place("好彩头新加坡料理(白塘店)", "", "120.7384", "31.3348", "苏州市"),
                    Place("白塘景苑-东门", "", "120.7431", "31.3346", "苏州市"),
                    Place("白塘景苑-停车场", "", "120.7405", "31.3354", "苏州市"),
                    Place("白塘景苑商业街", "", "120.7385", "31.3344", "苏州市"),
                ]

        service = PickupService()
        prompts = []
        engine = make_engine(
            service,
            FakeLLM(),
            prompt=lambda message: prompts.append(message) or "第一个",
        )

        result = engine.execute(ride_intent(origin=None), flow(auto=True, dry_run=True))

        self.assertIn(("nearby_places", "白塘路"), service.calls)
        # 一句话、两个候选问完，最近的餐厅不应挤掉小区大门
        self.assertEqual(
            prompts[0], "您是从白塘景苑-东门还是白塘景苑-停车场上车吗？"
        )
        self.assertEqual(result["origin"]["name"], "白塘景苑-东门")

    def test_located_origin_blocks_non_interactive_without_yes(self):
        service = FakeService()
        engine = make_engine(service)
        intent = ride_intent(origin=None)
        cfg = flow(auto=True, dry_run=True, interactive=False, yes=False)

        with self.assertRaises(UserInputError):
            engine.execute(intent, cfg)
        self.assertNotIn("estimate", [call[0] for call in service.calls])

    def test_llm_can_replace_located_origin(self):
        service = FakeService()
        llm = FakeLLM(
            origin=[{"decision": "replace", "origin": "西二旗", "message": None}]
        )
        engine = make_engine(service, llm)
        intent = ride_intent(origin=None)
        cfg = flow(auto=True, dry_run=True, interactive=True)

        result = engine.execute(intent, cfg)

        self.assertEqual(result["origin"]["name"], "西二旗")
        self.assertIn(("search_place", "西二旗", "北京", None), service.calls)

    def test_interactive_product_selection_uses_llm(self):
        service = FakeService()
        llm = FakeLLM(
            product=[
                {"category": None, "cancelled": False, "message": "请说得更具体"},
                {"category": "1", "cancelled": False, "message": None},
            ]
        )
        engine = make_engine(service, llm, prompt=lambda message: "你帮我挑一个吧")
        intent = ride_intent()
        cfg = flow(auto=False, dry_run=True, interactive=True)

        result = engine.execute(intent, cfg)

        self.assertEqual(result["selected"]["category"], "1")
        product_calls = [call for call in llm.calls if call[0] == "product"]
        self.assertEqual(len(product_calls), 2)

    def test_preference_is_resolved_by_llm_without_prompt(self):
        service = FakeService()
        llm = FakeLLM(
            product=[{"category": "201", "cancelled": False, "message": None}]
        )
        engine = make_engine(
            service,
            llm,
            prompt=lambda message: self.fail("有偏好时不应再提示用户选择"),
        )
        intent = ride_intent(product_preference="要最便宜的")
        cfg = flow(auto=False, dry_run=True, interactive=False)

        result = engine.execute(intent, cfg)

        self.assertEqual(result["selected"]["category"], "201")

    def test_order_confirmation_can_be_refused_through_llm(self):
        service = FakeService()
        llm = FakeLLM(
            product=[{"category": "1", "cancelled": False, "message": None}],
            confirm=[
                {"confirmed": None, "message": "请明确回答是否发单"},
                {"confirmed": False, "message": None},
            ],
        )
        answers = iter(["嗯……", "算了不叫了"])
        engine = make_engine(service, llm, prompt=lambda message: next(answers))
        intent = ride_intent(product_preference="快车")
        cfg = flow(auto=False, yes=False, interactive=True)

        result = engine.execute(intent, cfg)

        self.assertEqual(result["status"], "aborted")
        self.assertNotIn("create_order", [call[0] for call in service.calls])
        confirm_calls = [call for call in llm.calls if call[0] == "confirm"]
        self.assertEqual(len(confirm_calls), 2)

    def test_cancel_confirmation_can_be_refused_through_llm(self):
        service = FakeService()
        llm = FakeLLM(confirm=[{"confirmed": False, "message": None}])
        engine = make_engine(service, llm, prompt=lambda message: "先别取消")
        intent = Intent(action=Action.CANCEL)
        cfg = flow(order_id="123456789012", yes=False, interactive=True)

        result = engine.execute(intent, cfg)

        self.assertEqual(result["status"], "aborted")
        self.assertNotIn("cancel_order", [call[0] for call in service.calls])

    def test_destination_missing_is_resolved_by_llm(self):
        service = FakeService()
        llm = FakeLLM(
            destination=[
                {"destination": None, "message": "请告诉我你要去哪里"},
                {"destination": "中关村", "message": None},
            ]
        )
        answers = iter(["嗯", "去中关村", ""])
        engine = make_engine(service, llm, prompt=lambda message: next(answers))
        intent = ride_intent(origin=None, destination=None)
        cfg = flow(auto=True, dry_run=True, interactive=True)

        result = engine.execute(intent, cfg)

        self.assertEqual(result["destination"]["name"], "中关村")
        destination_calls = [call for call in llm.calls if call[0] == "destination"]
        self.assertEqual(len(destination_calls), 2)

    def test_llm_can_cancel_product_selection(self):
        service = FakeService()
        llm = FakeLLM(
            product=[{"category": None, "cancelled": True, "message": None}]
        )
        engine = make_engine(service, llm)
        intent = ride_intent(product_preference="算了不叫了")
        cfg = flow(dry_run=True, interactive=False)

        result = engine.execute(intent, cfg)

        self.assertEqual(result["status"], "aborted")
        self.assertNotIn("create_order", [call[0] for call in service.calls])

    def test_destination_reply_can_terminate_ride(self):
        service = FakeService()
        llm = FakeLLM(
            destination=[
                {"cancelled": True, "destination": None, "message": "好的，已终止"}
            ]
        )
        engine = make_engine(service, llm, prompt=lambda message: "不要叫车了")
        intent = ride_intent(origin=None, destination=None)
        cfg = flow(auto=True, dry_run=True, interactive=True)

        result = engine.execute(intent, cfg)

        self.assertEqual(result["status"], "aborted")
        self.assertNotIn("estimate", [call[0] for call in service.calls])
        self.assertNotIn("create_order", [call[0] for call in service.calls])

    def test_origin_confirmation_can_terminate_ride(self):
        service = FakeService()
        llm = FakeLLM(
            origin=[{"decision": "cancel", "origin": None, "message": "好的"}]
        )
        engine = make_engine(service, llm, prompt=lambda message: "不叫了")
        intent = ride_intent(origin=None)
        cfg = flow(auto=True, dry_run=True, interactive=True)

        result = engine.execute(intent, cfg)

        self.assertEqual(result["status"], "aborted")
        self.assertNotIn("estimate", [call[0] for call in service.calls])

    def test_query_uses_active_order_without_restarting(self):
        service = FakeService()
        engine = make_engine(service)
        engine.state.last_order_id = "order-active"
        intent = Intent(action=Action.QUERY)

        result = engine.execute(intent, flow(interactive=False))

        self.assertEqual(result["order_id"], "order-active")
        self.assertIn(("query_order", "order-active"), service.calls)
        self.assertNotIn("estimate", [call[0] for call in service.calls])

    def test_intent_context_exposes_active_order(self):
        engine = make_engine(FakeService())
        engine.state.last_order_id = "order-active"
        engine.state.last_order_status = "司机已接单"
        engine.state.last_order_raw = "司机已接单，车牌 苏A12345"

        context = engine.intent_context()

        self.assertEqual(context["active_order"]["order_id"], "order-active")
        self.assertEqual(context["active_order"]["status"], "司机已接单")
        self.assertIn("苏A12345", context["active_order"]["last_result"])

    def test_monitor_pushes_driver_accepted_update(self):
        service = FakeService(
            query_results=[
                OrderResult(
                    "order-1",
                    "司机已接单",
                    "司机已接单，车牌 苏A12345，预计 5 分钟到达",
                )
            ]
        )
        llm = FakeLLM(
            order_update=[
                {
                    "status": "司机已接单",
                    "driver_accepted": True,
                    "driver_name": "张师傅",
                    "plate_number": "苏A12345",
                    "eta_minutes": 5,
                    "message": "司机已接单，车牌苏A12345，预计5分钟后到达",
                }
            ]
        )
        emitted = []
        engine = make_engine(service, llm, emitted=emitted)
        engine.state.last_order_id = "order-1"
        seen = {"raw": "创建成功", "status": "created", "pushed_status": "created", "failures": 0}

        keep = engine._monitor_tick("order-1", seen)

        self.assertTrue(keep)
        self.assertIn("司机已接单，车牌苏A12345，预计5分钟后到达", emitted)
        self.assertEqual(engine.state.last_order_status, "司机已接单")
        self.assertEqual(engine.state.last_order_raw, "司机已接单，车牌 苏A12345，预计 5 分钟到达")

    def test_monitor_does_not_repeat_identical_push(self):
        raw = "司机已接单，车牌 苏A12345"
        service = FakeService(
            query_results=[
                OrderResult("order-1", "司机已接单", raw),
                OrderResult("order-1", "司机已接单", raw),
            ]
        )
        llm = FakeLLM(
            order_update=[
                {
                    "status": "司机已接单",
                    "driver_accepted": True,
                    "plate_number": "苏A12345",
                    "eta_minutes": 5,
                    "message": "司机已接单，车牌苏A12345",
                }
            ]
        )
        emitted = []
        engine = make_engine(service, llm, emitted=emitted)
        seen = {"raw": "创建成功", "status": "created", "pushed_status": "created", "failures": 0}

        engine._monitor_tick("order-1", seen)
        engine._monitor_tick("order-1", seen)

        self.assertEqual(emitted.count("司机已接单，车牌苏A12345"), 1)

    def test_monitor_stops_on_terminal_status(self):
        service = FakeService(
            query_results=[OrderResult("order-1", "已完成", "订单状态：已完成")]
        )
        engine = make_engine(service)
        seen = {"raw": "创建成功", "status": "created", "pushed_status": "created", "failures": 0}

        keep = engine._monitor_tick("order-1", seen)

        self.assertFalse(keep)

    def test_located_city_is_inferred_from_address(self):
        service = FakeService(label="苏州市吴中区白塘路")
        llm = FakeLLM(
            city=[{"cancelled": False, "city": "苏州市", "message": None}],
            origin=[{"decision": "replace", "origin": "白塘景苑东门", "message": None}],
        )
        engine = make_engine(service, llm, prompt=lambda message: "", city=None)
        engine.locator = lambda **kwargs: Located(120.7, 31.3, None, "fake")
        intent = ride_intent(origin=None)
        cfg = flow(auto=True, dry_run=True, interactive=True)

        result = engine.execute(intent, cfg)

        self.assertEqual(result["origin"]["name"], "白塘景苑东门")
        self.assertIn(
            ("search_place", "白塘景苑东门", "苏州", None), service.calls
        )
        city_calls = [call for call in llm.calls if call[0] == "city"]
        self.assertTrue(city_calls)

    def test_city_not_found_prompts_for_city_and_retries(self):
        service = FakeService(
            city_error='{"code":"CITY_NOT_FOUND","message":"city center not found"}'
        )
        llm = FakeLLM(
            city=[{"cancelled": False, "city": "苏州市", "message": None}]
        )
        answers = iter(["", "苏州"])
        engine = make_engine(
            service, llm, prompt=lambda message: next(answers), city=None
        )
        engine.locator = lambda **kwargs: Located(120.7, 31.3, None, "fake")
        intent = ride_intent(origin=None, destination="东沙湖邻里中心")
        cfg = flow(auto=True, dry_run=True, interactive=True)

        result = engine.execute(intent, cfg)

        self.assertEqual(result["destination"]["name"], "东沙湖邻里中心")
        searches = [call for call in service.calls if call[0] == "search_place"]
        self.assertEqual(searches[0][2], "全国")
        self.assertEqual(searches[1][2], "苏州")

    def test_conversation_history_is_passed_to_llm(self):
        service = FakeService()
        llm = FakeLLM()
        engine = make_engine(service, llm, prompt=lambda message: "")
        engine.remember_user("帮我叫个车到东沙湖邻里中心")
        intent = ride_intent(origin=None)
        cfg = flow(auto=True, dry_run=True, interactive=True)

        engine.execute(intent, cfg)

        origin_histories = [item for kind, item in llm.histories if kind == "origin"]
        self.assertTrue(origin_histories)
        contents = [entry["content"] for entry in origin_histories[0]]
        self.assertTrue(any("东沙湖邻里中心" in text for text in contents))
        self.assertTrue(any("您是从" in text for text in contents))

    def test_missing_device_location_non_interactive_errors(self):
        service = FakeService()
        engine = make_engine(service)
        intent = ride_intent(origin=None)
        cfg = FlowConfig(auto=True, dry_run=True, interactive=False)

        with self.assertRaises(UserInputError) as context:
            engine.execute(intent, cfg)

        self.assertIn("device_location", str(context.exception))

    def test_missing_device_location_interactive_asks_origin(self):
        service = FakeService()
        llm = FakeLLM(
            origin_text=[
                {"cancelled": False, "origin": "白塘景苑东门", "message": None}
            ]
        )
        engine = make_engine(service, llm, prompt=lambda message: "白塘景苑东门")
        intent = ride_intent(origin=None)
        cfg = FlowConfig(auto=True, dry_run=True, interactive=True)

        result = engine.execute(intent, cfg)

        self.assertEqual(result["origin"]["name"], "白塘景苑东门")
        self.assertIn(("origin_text", "白塘景苑东门"), llm.calls)

    def test_stop_intent_cancels_active_order_after_driver_accepted(self):
        service = FakeService()
        engine = make_engine(service)
        engine.state.last_order_id = "order-active"
        engine.state.last_order_status = "司机已接单"
        intent = Intent(action=Action.CANCEL)
        cfg = flow(yes=True, interactive=False)

        result = engine.execute(intent, cfg)

        self.assertIn(("cancel_order", "order-active"), service.calls)
        self.assertIsNone(engine.state.last_order_id)
        self.assertEqual(result["order_id"], "order-active")

    def test_exit_confirmed_cancels_active_order(self):
        service = FakeService()
        llm = FakeLLM(confirm=[{"confirmed": True, "message": None}])
        engine = make_engine(service, llm)
        engine.state.last_order_id = "order-active"
        engine.state.last_order_status = "司机已接单"

        with patch("builtins.input", return_value="取消吧"):
            code = _exit_session(engine, can_ask=True)

        self.assertEqual(code, 0)
        self.assertIn(("cancel_order", "order-active"), service.calls)
        self.assertIsNone(engine.state.last_order_id)

    def test_exit_declined_keeps_active_order(self):
        service = FakeService()
        llm = FakeLLM(confirm=[{"confirmed": False, "message": None}])
        engine = make_engine(service, llm)
        engine.state.last_order_id = "order-active"

        with patch("builtins.input", return_value="先留着"):
            code = _exit_session(engine, can_ask=True)

        self.assertEqual(code, 0)
        self.assertNotIn("cancel_order", [call[0] for call in service.calls])
        self.assertEqual(engine.state.last_order_id, "order-active")


if __name__ == "__main__":
    unittest.main()