from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

import didi_taxi.server as server
from didi_taxi.engine import Prompt, SessionState
from didi_taxi.models import Action, Intent


class FakeFlow:
    def __init__(self) -> None:
        self.first = True

    def __iter__(self):
        return self

    def __next__(self):
        if self.first:
            self.first = False
            return Prompt("请问目的地？")
        raise StopIteration({"status": "dry_run", "raw": "预估完成"})

    def send(self, value):
        raise StopIteration({"status": "dry_run", "raw": "预估完成"})


class FakeEngine:
    def __init__(self) -> None:
        self.state = SessionState()

    def remember_user(self, text: str) -> None:
        pass

    def intent_context(self) -> dict:
        return {}

    def begin_flow(self, intent: Intent, cfg) -> FakeFlow:
        return FakeFlow()

    def shutdown(self) -> None:
        pass


class FakeParser:
    def parse(self, text: str, context: dict) -> Intent:
        return Intent(action=Action.RIDE, raw_text=text)


class FakeClient:
    def close(self) -> None:
        pass


class ServerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.conversation = server.Conversation(
            id="conv_test",
            user="device-1",
            env="sandbox",
            settings=None,
            client=FakeClient(),
            llm=None,
            engine=FakeEngine(),
            parser=FakeParser(),
        )
        self.original_create = server._create_conversation
        server._create_conversation = lambda user, inputs: self.conversation
        server._CONVERSATIONS.clear()
        self.client = TestClient(server.app)

    def tearDown(self) -> None:
        server._create_conversation = self.original_create
        server._CONVERSATIONS.clear()

    def test_dify_multiturn_blocking(self) -> None:
        first = self.client.post(
            "/v1/chat-messages",
            json={
                "query": "帮我叫个车",
                "user": "device-1",
                "response_mode": "blocking",
                "inputs": {"device_location": "120.7,31.3"},
            },
        )
        self.assertEqual(first.status_code, 200)
        body = first.json()
        self.assertEqual(body["event"], "message")
        self.assertEqual(body["conversation_id"], "conv_test")
        self.assertIn("请问目的地", body["answer"])
        self.assertTrue(body["metadata"]["didi"]["awaiting_input"])

        second = self.client.post(
            "/v1/chat-messages",
            json={
                "query": "东沙湖邻里中心",
                "user": "device-1",
                "conversation_id": "conv_test",
                "response_mode": "blocking",
            },
        )
        self.assertEqual(second.status_code, 200)
        body = second.json()
        self.assertIn("预估完成", body["answer"])
        self.assertFalse(body["metadata"]["didi"]["awaiting_input"])

    def test_dify_streaming(self) -> None:
        response = self.client.post(
            "/v1/chat-messages",
            json={
                "query": "帮我叫个车",
                "user": "device-1",
                "response_mode": "streaming",
                "inputs": {"device_location": "120.7,31.3"},
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn('"event": "message"', response.text)
        self.assertIn('"event": "message_end"', response.text)


if __name__ == "__main__":
    unittest.main()