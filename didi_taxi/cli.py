from __future__ import annotations

import argparse
import json
import sys

from .config import ConfigError, Settings
from .didi_service import DidiService, DidiServiceError
from .engine import Engine, FlowConfig, FlowError, SessionState
from .intent import IntentParser
from .llm import LLMClient, LLMError, LLMUnavailable
from .location import LocationError
from .mcp_client import MCPClient, MCPError
from .tencent_places import TencentPlaces


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="didi_taxi",
        description="滴滴打车 CLI：所有自然语言理解交给 LLM，程序按固定流程调用滴滴 MCP。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例：\n"
            "  python -m didi_taxi \"帮我从西二旗打车到中关村\" --city 北京 --auto --dry-run\n"
            "  python -m didi_taxi \"去北京南站\" --product \"要能报销的专车\" -y\n"
            "  python -m didi_taxi \"查询订单\" --order-id <订单ID>\n"
            "  python -m didi_taxi \"取消订单\" --order-id <订单ID> -y\n"
            "  python -m didi_taxi --interactive\n"
        ),
    )
    parser.add_argument("text", nargs="*", help="自然语言指令，例如：帮我打车去中关村")
    parser.add_argument("--env", choices=["sandbox", "prod"], default="sandbox", help="MCP 环境，默认 sandbox")
    parser.add_argument("--city", help="城市，例如 北京")
    parser.add_argument("--origin", help="显式指定起点，覆盖意图中的起点")
    parser.add_argument("--destination", help="显式指定终点")
    parser.add_argument("--product", help="车型偏好（自由文本），例如 快车、最便宜、要能报销的专车")
    parser.add_argument("--order-id", dest="order_id", help="订单 ID")
    parser.add_argument("--caller-phone", dest="caller_phone", help="叫车人手机号")
    parser.add_argument(
        "--device-location",
        "--fixed-location",
        dest="device_location",
        help="终端设备定位坐标：经度,纬度；服务端默认不会使用自身位置",
    )
    parser.add_argument(
        "--server-location",
        action="store_true",
        help="开发/单机调试时允许使用服务器自身的系统或 IP 定位，默认关闭",
    )
    parser.add_argument("-y", "--yes", action="store_true", help="跳过出发位置、发单和取消确认")
    parser.add_argument("--auto", action="store_true", help="让 LLM 根据偏好自动选择合适车型，不再询问")
    parser.add_argument("--dry-run", action="store_true", help="只预估并校验参数，不发单")
    parser.add_argument("--wait", type=int, default=0, metavar="SECONDS", help="下单后前台追踪订单的时长，0 表示交给交互模式的后台推送")
    parser.add_argument("--interval", type=int, default=10, metavar="SECONDS", help="订单轮询间隔，默认 10 秒")
    parser.add_argument("--no-push", dest="push", action="store_false", help="交互模式下不后台推送订单状态")
    parser.add_argument("--timeout", type=float, default=30.0, help="MCP 请求超时，默认 30 秒")
    parser.add_argument("--json", action="store_true", help="以 JSON 输出最终结果（过程日志走 stderr）")
    parser.add_argument("-i", "--interactive", action="store_true", help="进入交互模式，可连续发指令")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.text and not args.interactive and not sys.stdin.isatty():
        parser.print_help()
        return 2
    interactive = args.interactive or (not args.text and sys.stdin.isatty())
    can_prompt = sys.stdin.isatty()

    try:
        settings = Settings.from_env(args.env)
    except ConfigError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    settings.http_timeout = args.timeout

    try:
        llm = LLMClient(settings)
        if not llm.available:
            raise LLMUnavailable(
                "未配置 LLM。请在 .env 中设置 DIDI_LLM_API_KEY（或 OPENAI_API_KEY）。"
                "本程序的意图识别、槽位提取与交互回复全部依赖 LLM。"
            )
    except LLMUnavailable as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1

    intent_parser = IntentParser(llm)

    cfg = FlowConfig(
        city=args.city,
        origin=args.origin,
        destination=args.destination,
        product=args.product,
        order_id=args.order_id,
        caller_phone=args.caller_phone,
        device_location=args.device_location,
        server_location=args.server_location,
        yes=args.yes,
        auto=args.auto,
        dry_run=args.dry_run,
        wait=max(0, args.wait),
        poll_interval=max(3, args.interval),
        interactive=can_prompt,
        push=args.push,
    )

    emit = (lambda message: print(message, file=sys.stderr)) if args.json else print
    state = SessionState()
    client = MCPClient(settings.mcp_url, timeout=settings.http_timeout)
    engine = Engine(
        DidiService(
            client,
            tencent=TencentPlaces.from_settings(settings),
            provider=settings.map_provider,
        ), settings, llm, emit=emit, state=state)

    try:
        if interactive:
            return _repl(engine, intent_parser, cfg, args)
        return _run_once(engine, intent_parser, cfg, " ".join(args.text), args)
    except (FlowError, LLMError, MCPError, DidiServiceError, LocationError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    finally:
        engine.shutdown()
        client.close()


def _run_once(
    engine: Engine,
    intent_parser: IntentParser,
    cfg: FlowConfig,
    text: str,
    args: argparse.Namespace,
) -> int:
    engine.remember_user(text)
    intent = intent_parser.parse(text, engine.intent_context())
    result = engine.execute(intent, cfg)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _repl(
    engine: Engine,
    intent_parser: IntentParser,
    cfg: FlowConfig,
    args: argparse.Namespace,
) -> int:
    print("滴滴打车助手（输入 exit 退出）")
    print("示例：从西二旗打车到中关村 / 查询订单 / 取消订单")
    print("叫车过程中随时可以说“不叫了”终止；已有司机接单时会同步取消用车。")
    while True:
        try:
            text = input("didi> ").strip()
        except KeyboardInterrupt:
            print()
            return _exit_session(engine, can_ask=True)
        except EOFError:
            print()
            return _exit_session(engine, can_ask=False)
        if text.lower() in ("exit", "quit", "q", "退出"):
            return _exit_session(engine, can_ask=True)
        if not text:
            continue
        engine.remember_user(text)
        try:
            intent = intent_parser.parse(text, engine.intent_context())
            result = engine.execute(intent, cfg)
            if args.json:
                print(json.dumps(result, ensure_ascii=False, indent=2))
        except (FlowError, LLMError, MCPError, DidiServiceError, LocationError) as exc:
            print(f"错误：{exc}", file=sys.stderr)
        except Exception as exc:  # 交互模式不应因单次异常退出
            print(f"未预期错误：{exc}", file=sys.stderr)


def _exit_session(engine: Engine, can_ask: bool) -> int:
    """退出前处理仍在进行的订单，避免用户以为已停止、实际订单还在跑。"""

    order_id = engine.state.last_order_id
    try:
        if order_id:
            print(f"当前还有进行中的订单：{order_id}")
            try:
                cancel = _ask_cancel_on_exit(engine, order_id) if can_ask else False
            except LLMError as exc:
                print(f"无法确认是否取消：{exc}", file=sys.stderr)
                cancel = False
            if cancel:
                try:
                    engine.cancel_order(order_id)
                except (LLMError, MCPError, DidiServiceError) as exc:
                    print(f"取消失败：{exc}", file=sys.stderr)
                    print(
                        f"订单 {order_id} 可能仍在进行，请尽快在滴滴 App 中处理。",
                        file=sys.stderr,
                    )
            elif can_ask:
                print(f"已保留订单 {order_id}，可稍后用「查询订单」查看。")
            else:
                print(
                    f"已退出，订单 {order_id} 仍在进行；如需取消请重新运行并说“取消订单”。",
                    file=sys.stderr,
                )
    finally:
        engine.shutdown()
    return 0


def _ask_cancel_on_exit(engine: Engine, order_id: str) -> bool:
    question = "退出前是否取消这个订单？"
    while True:
        engine.remember_assistant(question)
        try:
            answer = input(question)
        except (EOFError, KeyboardInterrupt):
            print()
            return False
        engine.remember_user(answer)
        data = engine.llm.interpret_confirmation(
            answer,
            "cancel_order",
            {"order_id": order_id},
            engine.conversation(),
        )
        if data.get("confirmed") is True:
            return True
        if data.get("confirmed") is False:
            return False
        print(data.get("message") or "请明确回答是否取消订单。")