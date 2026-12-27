# 滴滴打车 CLI

一个把「定位 → 找地点 → 预估 → 选车型 → 确认 → 下单 → 追踪/取消」串成固定流程的滴滴打车命令行程序。

**核心设计：所有自然语言理解都交给 LLM，程序只按固定流程调用滴滴 MCP 工具。** 用户说的每一句话、以及交互过程中对起点、目的地、车型、发单/取消确认的每一条回复，都由 LLM 做意图识别与槽位提取；程序不再内置关键词表、车型别名表或写死的选项映射。

## 架构

```
用户自然语言 / 交互回复
    │
    ▼
LLMClient（OpenAI 兼容接口，唯一的语义理解层）
    ├─ parse_intent            意图 + 槽位 + 缺失项 + 追问
    ├─ interpret_origin_reply  起点确认：接受 / 更换 / 追问
    ├─ interpret_destination_reply  从补充回复中提取目的地
    ├─ choose_product          把任意说法映射到真实车型列表
    └─ interpret_confirmation  发单 / 取消确认：同意 / 拒绝 / 追问
    │
    ▼ Intent(action/origin/destination/city/product_preference/order_id/missing)
Engine ── 确定性流程编排（只执行步骤，不做语义判断）
    ├─ 1. 起点：显式地点搜索，否则使用终端设备坐标 + 逆地理编码，并等待用户确认
    ├─ 2. 终点：POI 搜索并按匹配度排序
    ├─ 3. 预估：taxi_estimate，解析车型/价格/品类代码/流程ID
    ├─ 4. 选车型：LLM 综合偏好与真实可选列表决定
    ├─ 5. 确认：打印完整订单信息，LLM 判断用户回复
    ├─ 6. 下单：taxi_create_order，成功后在交互模式自动开启后台推送
    └─ 7. 追踪/查询/取消：taxi_query_order / taxi_cancel_order
    │
    ▼
DidiService（参数拼装 + 返回解析） → MCPClient（JSON-RPC） → 滴滴 MCP
```

LLM 不直接调用工具，也无法改变执行顺序；它只负责“听懂用户”，程序负责“按流程执行”。

## 快速开始

要求 Python 3.10+，并且必须配置 LLM（没有 Key 会直接报错退出）。

```powershell
python -m pip install -r requirements.txt

# 1) 只预估，不发单
python -m didi_taxi "帮我从西二旗打车到中关村" --city 北京 --auto --dry-run

# 2) 用自然语言描述车型偏好并发单（非交互必须 -y 确认）
python -m didi_taxi "去北京南站" --city 北京 --product "要能报销的专车" -y

# 3) 查询 / 取消
python -m didi_taxi "查询订单" --order-id <订单ID>
python -m didi_taxi "取消订单" --order-id <订单ID> -y

# 4) 交互模式（可连续输入指令）
python -m didi_taxi -i
```

首次使用建议始终加 `--dry-run` 验证地点和价格，再去掉该参数正式发单。

## HTTP 服务（终端设备 / Dify 风格 API）

终端通过 HTTP 接入时，服务端只负责调用 LLM 和滴滴 MCP，定位必须由终端上报。

```powershell
# 启动服务
python -m didi_taxi.server

# 或指定端口
uvicorn didi_taxi.server:app --host 0.0.0.0 --port 8000
```

可选鉴权：设置 `DIDI_SERVER_API_KEY`，请求头带 `Authorization: Bearer <key>`。

### POST /v1/chat-messages

兼容 Dify 的 `chat-messages` 请求格式：

```json
{
  "query": "帮我叫个车到东沙湖邻里中心",
  "inputs": {
    "device_location": "120.739258,31.334957",
    "city": "苏州",
    "env": "prod",
    "auto": true,
    "dry_run": true,
    "yes": false
  },
  "response_mode": "blocking",
  "conversation_id": "",
  "user": "device-001"
}
```

阻塞模式返回 Dify message 对象：

```json
{
  "event": "message",
  "conversation_id": "conv_...",
  "answer": "未指定起点，正在读取定位...\n...",
  "metadata": {
    "didi": {
      "awaiting_input": true,
      "stage": "awaiting_input",
      "order_id": null,
      "status": null,
      "env": "prod"
    }
  }
}
```

多轮对话时，把响应中的 `conversation_id` 原样带回；`metadata.didi.awaiting_input=true` 表示服务端在等用户回答，下一条 `query` 就是回答。

流式模式：`"response_mode": "streaming"`，返回 SSE，事件为 `message`、`message_end`、`error`。

### 订单状态与推送

```text
GET /v1/conversations/{conversation_id}?user=device-001
```

返回 `order_id`、`status`、`last_message`、`awaiting_input`，供终端轮询。

```text
GET /v1/conversations/{conversation_id}/events?user=device-001
```

SSE 订阅后台订单推送，用于接收司机接单、车牌号和预计到达时间。

注意：

- 服务端默认不会使用服务器自身的系统/IP 定位；终端必须在 `inputs.device_location` 里上报坐标，否则 LLM 会追问出发地。
- 会话保存在内存中，适合单进程 uvicorn；多 worker 或重启后要保持会话，需要接 Redis 或数据库。
- `env` 支持 `sandbox` 和 `prod`，正式叫车请由终端明确传 `prod`。

## 命令行参数

| 参数 | 说明 |
| --- | --- |
| `text` | 自然语言指令，例如「从西二旗打车到中关村」 |
| `--env sandbox\|prod` | 使用体验版（默认）或正式版 MCP |
| `--city` | 城市，如 `北京` |
| `--origin` / `--destination` | 显式覆盖意图中的起点/终点 |
| `--product` | 车型偏好，自由文本，例如 `快车`、`最便宜`、`要能报销的专车`、`七座` |
| `--order-id` | 查询、取消订单时使用 |
| `--caller-phone` | 叫车人手机号（可选） |
| `--device-location` | 终端设备上报的定位坐标 `经度,纬度`；服务端默认只认这个坐标 |
| `--server-location` | 开发/单机调试用：允许使用服务器自身的系统或 IP 定位，默认关闭 |
| `-y, --yes` | 跳过出发位置、发单和取消确认 |
| `--auto` | 让 LLM 根据偏好自动选择合适车型，不再询问 |
| `--dry-run` | 只预估与校验，不创建订单 |
| `--wait SECONDS` | 下单后在前台追踪订单的时长；0 表示交互模式使用后台推送 |
| `--interval SECONDS` | 订单轮询间隔，默认 10 秒 |
| `--no-push` | 交互模式下不后台推送订单状态 |
| `--json` | 最终结果以 JSON 输出，过程日志走 stderr |
| `-i, --interactive` | 交互模式 |

## 意图识别策略

程序内没有任何规则解析或关键词匹配：

- **每次输入都调用 LLM**：LLM 输出 `action`、`origin`、`destination`、`city`、`product_preference`、`order_id`、`missing`、`clarification`。
- **每轮都携带完整会话记录**：本轮的意图解析、起点/目的地/城市/车型/确认回复，都会把本次叫车流程已有的输入输出作为 `history` 一并提交，LLM 不会“失忆”。
- **完整性检查由 LLM 完成**：例如打车缺少目的地时，`missing` 会包含 `destination`，并给出 `clarification`；交互模式下程序直接把用户的补充回复再交给 LLM 提取目的地。
- **车型偏好保留原话**：`product_preference` 是用户的原始表达（如“最便宜”“能报销”“七座”“最快的”），选车型时连同 `taxi_estimate` 返回的真实车型列表一起交给 LLM 决定。
- **确认语义由 LLM 判断**：发单、取消、起点确认都支持任意自然语言回复；LLM 无法确定时返回追问，程序继续等待用户输入。
- **LLM 不可用时直接报错**，不会退回规则猜测。

LLM 使用 OpenAI 兼容接口。推荐直接编辑项目根目录的 `.env`（已被 `.gitignore` 忽略），程序启动时自动读取，真实环境变量优先级更高：

```ini
DIDI_LLM_API_KEY=sk-...
DIDI_LLM_BASE_URL=https://api.deepseek.com/v1
DIDI_LLM_MODEL=deepseek-chat
```

也可以在 PowerShell 中临时设置：

```powershell
$env:DIDI_LLM_API_KEY="sk-..."
$env:DIDI_LLM_BASE_URL="https://api.deepseek.com/v1"
$env:DIDI_LLM_MODEL="deepseek-chat"
```

## 定位策略（服务端 / 终端设备分离）

本程序定位的是**终端设备**，不是服务器。服务端只负责调用 LLM 和滴滴 MCP。

按以下顺序处理起点：

1. `--origin`：直接按地点名搜索；
2. `--device-location`（终端设备随请求上报的 `经度,纬度`）：服务端用该坐标逆地理编码，再请用户确认；
3. 没有坐标、但交互可用：由 LLM 追问「你的出发位置」并从回复中提取；
4. 没有坐标且非交互：直接报错，要求客户端上报 `device_location`，或让用户提供出发地名称。

服务端自身的 Windows/IP 定位仅在显式加 `--server-location`（开发、单机调试）时启用，默认关闭，避免把服务器位置误当成用户位置。

城市优先取 `--city` > 意图中的城市 > `DIDI_CITY` > 从终端坐标逆地理地址中提取 > 追问用户。

### 出发位置确认

终端设备上报坐标后，程序会先逆地理编码，然后**暂停并等待确认**，确认后才进入车型估价：

- 直接回车：使用定位结果（由 LLM 判断为接受）
- 「对」「就这里」「可以」：使用定位结果
- 「不对，我在西二旗」：LLM 识别为更换起点并提取新地点
- 「你看着办」之类的含糊回复：LLM 返回追问，程序继续等待
- 非交互环境（脚本/管道）必须加 `-y` 表示确认，或显式传 `--origin`
- 使用 `--server-location` 时可能落到 IP 定位，程序会额外给出警告

### 车型选择

未通过 `--product` 指定偏好、也没有加 `--auto` 时，程序会列出真实可选车型并等待选择。用户可以用任何说法表达，例如：

- 序号：`2`
- 车型名：`快车`、`专车`
- 自然语言偏好：`最便宜的`、`要最好的车`、`找最快的那个`、`赶时间`、`能坐七个人`

LLM 会结合当前估价返回的车型与价格，选择对应的 `category`；如果说法无法映射到真实车型，会继续追问而不是猜测。

### 订单状态主动推送

交互模式下，订单创建成功后程序会自动开启一个后台轮询线程（默认每 10 秒查询一次，最长 30 分钟）：

- 订单创建成功会立即提示订单号；
- 司机接单后自动推送「司机已接单、车牌号、预计还有多久到达」；
- 状态或司机信息发生变化时才推送，不会重复刷屏；
- 订单完成/取消后自动停止；输入 `exit` 退出时也会停止；
- 加上 `--no-push` 可关闭后台推送，改用 `--wait` 在前台追踪。

### 会话上下文

交互模式会把当前订单的订单号、状态、最近一次查询结果，以及**本次会话的完整输入输出记录**一起传给 LLM。因此：

- 输入「有车了吗」「司机到哪了」「还有多久」会识别为查询当前订单，不会重新走一遍叫车流程；
- 只有明确说出新目的地（如「重新叫一辆去机场」）时才会开始新行程；
- 取消订单时，LLM 也会结合上下文理解「取消这个订单」指的是哪一单；
- 用户在多轮追问中补充的信息（例如先说目的地、后被问起点）不会因为“LLM 失忆”而丢失。

### 城市信息缺失

终端设备定位只返回经纬度时，城市可能为空。程序会：

1. 把逆地理编码得到的地址交给 LLM 提取城市，例如从「苏州市吴中区白塘路」提取「苏州」；
2. 若仍无法确定，或滴滴返回 `CITY_NOT_FOUND`，会提示用户输入城市，并由 LLM 从回复中提取；
3. 用户在城市提示里说「不叫了」，同样会终止本次叫车流程。

### 中途终止叫车

在用户上车之前都可以终止，规则如下：

- 补充目的地时终止：不再继续定位、预估
- 确认起点时终止：不会进入估价
- 选择车型时终止：不会创建订单
- 订单确认时拒绝：直接终止，不下单
- **订单已创建、甚至司机已接单后**：在 `didi>` 提示下说「不叫了」「不坐了」「停止叫车」「取消用车」等，会被识别为取消订单，确认后调用 `taxi_cancel_order` 取消用车，同时停止后台推送并清理当前订单状态
- 输入 `exit`/`quit`/`q`/`退出` 或按 Ctrl+C 时，如果还有进行中的订单，程序会先询问是否取消；取消则同步退单，保留则提示订单号后退出

这些判断同样由 LLM 完成，不依赖关键词匹配；流程中止后统一提示「已终止叫车流程。」。

## 环境变量

| 变量 | 说明 |
| --- | --- |
| `DIDI_MCP_URL` | 覆盖体验版 MCP 地址 |
| `DIDI_PROD_MCP_URL` | 覆盖正式版 MCP 地址 |
| `DIDI_CITY` | 默认城市 |
| `DIDI_DEFAULT_PRODUCT` | 默认车型偏好，自由文本，如 `快车` |
| `DIDI_CALLER_PHONE` | 默认叫车人手机号 |
| `DIDI_FIXED_LOCATION` | 开发/单机调试的固定坐标，仅配合 `--server-location` 生效 |
| `DIDI_HTTP_TIMEOUT` | MCP 请求超时秒数，默认 30 |
| `DIDI_LLM_API_KEY` / `OPENAI_API_KEY` | LLM Key（必须） |
| `DIDI_LLM_BASE_URL` / `OPENAI_BASE_URL` | OpenAI 兼容地址 |
| `DIDI_LLM_MODEL` / `OPENAI_MODEL` | 模型名 |
| `DIDI_ENV` | HTTP 服务默认 MCP 环境：`sandbox` 或 `prod` |
| `DIDI_SERVER_API_KEY` | HTTP 服务鉴权 Key；设置后要求 `Authorization: Bearer <key>` |
| `DIDI_SERVER_HOST` / `DIDI_SERVER_PORT` | HTTP 服务监听地址与端口，默认 `0.0.0.0:8000` |

MCP 地址默认自动读取本机 Trae 的 `mcp.json`（`didi-mcp-sandbox` / `didi-mcp`），无需把 key 写进代码。

## 安全说明

- 默认连接 **sandbox 体验版**；正式版请显式传 `--env prod`。
- 自动定位的出发位置必须先确认才能估价；非交互场景需显式 `-y` 或指定 `--origin`。
- 发单和取消都需要确认；非交互场景必须显式 `-y`，且未指定车型时要配合 `--auto`，避免“静默下单”。
- `--dry-run` 会完成定位、POI 搜索、预估、选车型和参数校验，但不会调用下单接口。
- 程序不对 `tools/call` 做自动重试，避免网络抖动导致重复下单。

## 测试

```powershell
python -m unittest discover -s tests -v
```

覆盖：LLM 意图槽位封装与上下文传递、完整会话历史传递、城市推断与 CITY_NOT_FOUND 兜底、POI/预估/订单返回解析、确定性流程（dry-run 不下单、LLM 选车型、LLM 起点确认/更换、LLM 确认拒绝、中途终止叫车、司机接单后取消用车、退出时订单处理、非交互保护）、订单状态主动推送（司机接单信息、去重、终态停止）、Dify 风格 HTTP 接口（blocking、streaming、多轮 conversation_id）。

## 目录结构

```
didi_taxi/
  cli.py          命令行与交互模式
  config.py       环境变量与 MCP 地址发现
  intent.py       LLM 意图解析的薄封装
  llm.py          所有自然语言理解的 OpenAI 兼容客户端
  engine.py       确定性流程编排
  didi_service.py 滴滴 MCP 工具封装与返回解析
  mcp_client.py   极简 MCP Streamable HTTP 客户端
  location.py     终端设备坐标解析（默认不使用服务器位置）
  server.py       Dify 风格 HTTP 服务（会话、SSE、状态查询）
  models.py       数据结构
tests/            单元测试
```

## 已知限制

- 体验版不支持 `maps_regeocode`，起点名称会显示为「我的位置」。
- 体验版返回的是固定模拟 POI；查询/取消订单需要显式 `--order-id`。
- 正式版会真实发单并产生费用，请先用 `--dry-run` 验证。
- 每次交互都需要调用 LLM，离线环境无法使用。