import unittest

from didi_taxi.intent import IntentParser
from didi_taxi.llm import _loads_json, _normalize_intent
from didi_taxi.models import Action


class FakeLLM:
    def __init__(self, data):
        self.data = data
        self.texts = []
        self.contexts = []

    def parse_intent(self, text, context=None):
        self.texts.append(text)
        self.contexts.append(context)
        return self.data


class IntentParserTest(unittest.TestCase):
    def test_returns_all_llm_slots(self):
        llm = FakeLLM(
            {
                "action": "ride",
                "origin": "西二旗",
                "destination": "中关村",
                "city": "北京",
                "product_preference": "要能报销的专车",
                "order_id": None,
                "missing": [],
                "clarification": None,
            }
        )

        intent = IntentParser(llm).parse("帮我从西二旗打车到中关村，要能报销的专车")

        self.assertEqual(llm.texts, ["帮我从西二旗打车到中关村，要能报销的专车"])
        self.assertEqual(intent.action, Action.RIDE)
        self.assertEqual(intent.origin, "西二旗")
        self.assertEqual(intent.destination, "中关村")
        self.assertEqual(intent.city, "北京")
        self.assertEqual(intent.product_preference, "要能报销的专车")
        self.assertEqual(intent.missing, [])
        self.assertIsNone(intent.clarification)
        self.assertEqual(intent.source, "llm")

    def test_missing_destination_and_clarification_are_preserved(self):
        llm = FakeLLM(
            {
                "action": "ride",
                "origin": None,
                "destination": None,
                "city": None,
                "product_preference": "最便宜",
                "order_id": None,
                "missing": ["destination"],
                "clarification": "你要去哪里？",
            }
        )

        intent = IntentParser(llm).parse("帮我叫个最便宜的车")

        self.assertEqual(intent.action, Action.RIDE)
        self.assertIsNone(intent.destination)
        self.assertEqual(intent.missing, ["destination"])
        self.assertEqual(intent.clarification, "你要去哪里？")
        self.assertEqual(intent.product_preference, "最便宜")

    def test_unknown_action_falls_back_to_unknown(self):
        llm = FakeLLM({"action": "怎么都行", "missing": [], "clarification": None})

        intent = IntentParser(llm).parse("你好呀")

        self.assertEqual(intent.action, Action.UNKNOWN)

    def test_parser_does_not_apply_rule_matching(self):
        # 即使文本里有“去中关村”，也只能使用 LLM 给出的槽位。
        llm = FakeLLM(
            {
                "action": "unknown",
                "origin": None,
                "destination": None,
                "city": None,
                "product_preference": None,
                "order_id": None,
                "missing": [],
                "clarification": None,
            }
        )

        intent = IntentParser(llm).parse("去中关村")

        self.assertEqual(intent.action, Action.UNKNOWN)
        self.assertIsNone(intent.destination)

    def test_session_context_is_forwarded_to_llm(self):
        llm = FakeLLM({"action": "query_order", "missing": [], "clarification": None})
        context = {"active_order": {"order_id": "order-1", "status": "已接单"}}

        intent = IntentParser(llm).parse("有车了吗", context)

        self.assertEqual(intent.action, Action.QUERY)
        self.assertEqual(llm.contexts, [context])


class NormalizeIntentTest(unittest.TestCase):
    def test_normalizes_fields(self):
        data = _normalize_intent(
            {
                "action": "RIDE",
                "origin": " 西二旗 ",
                "destination": "",
                "city": None,
                "product_preference": " 最便宜 ",
                "order_id": 123,
                "missing": ["destination", ""],
                "clarification": " 去哪？ ",
            }
        )

        self.assertEqual(data["action"], "ride")
        self.assertEqual(data["origin"], "西二旗")
        self.assertIsNone(data["destination"])
        self.assertEqual(data["product_preference"], "最便宜")
        self.assertEqual(data["order_id"], "123")
        self.assertEqual(data["missing"], ["destination"])
        self.assertEqual(data["clarification"], "去哪？")

    def test_invalid_action_becomes_unknown(self):
        data = _normalize_intent({"action": "fly"})
        self.assertEqual(data["action"], "unknown")

    def test_loads_fenced_json(self):
        data = _loads_json('```json\n{"action": "ride"}\n```')
        self.assertEqual(data, {"action": "ride"})


if __name__ == "__main__":
    unittest.main()