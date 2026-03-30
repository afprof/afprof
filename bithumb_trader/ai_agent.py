"""
Claude AI 기반 빗썸 트레이딩 에이전트

Claude의 tool_use 기능을 활용해 시장 데이터를 수집하고
스스로 매수/매도/보류 결정을 내립니다.
"""

import json
import logging
from typing import Any

import anthropic

from .bithumb_api import BithumbClient

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Claude에게 제공할 Tool 정의
# ──────────────────────────────────────────────

TOOLS: list[dict] = [
    {
        "name": "get_ticker",
        "description": "빗썸에서 특정 코인의 현재가, 전일 종가, 거래량 등 시세 정보를 가져옵니다.",
        "input_schema": {
            "type": "object",
            "properties": {
                "order_currency": {"type": "string", "description": "코인 심볼 (예: BTC, ETH, XRP)"},
                "payment_currency": {"type": "string", "description": "기준 통화 (기본값: KRW)", "default": "KRW"},
            },
            "required": ["order_currency"],
        },
    },
    {
        "name": "get_orderbook",
        "description": "매수/매도 호가 정보를 가져옵니다. 시장 depth를 파악하는 데 사용합니다.",
        "input_schema": {
            "type": "object",
            "properties": {
                "order_currency": {"type": "string", "description": "코인 심볼"},
                "payment_currency": {"type": "string", "default": "KRW"},
                "count": {"type": "integer", "description": "조회할 호가 개수 (기본값: 5)", "default": 5},
            },
            "required": ["order_currency"],
        },
    },
    {
        "name": "get_candlestick",
        "description": "캔들스틱(OHLCV) 차트 데이터를 가져옵니다. 기술적 분석에 사용합니다.",
        "input_schema": {
            "type": "object",
            "properties": {
                "order_currency": {"type": "string"},
                "payment_currency": {"type": "string", "default": "KRW"},
                "chart_intervals": {
                    "type": "string",
                    "description": "캔들 간격: 1m, 3m, 5m, 10m, 30m, 1h, 6h, 12h, 24h",
                    "default": "1h",
                },
            },
            "required": ["order_currency"],
        },
    },
    {
        "name": "get_balance",
        "description": "빗썸 계좌의 특정 통화 잔고를 조회합니다.",
        "input_schema": {
            "type": "object",
            "properties": {
                "currency": {"type": "string", "description": "잔고 조회할 통화 심볼 (예: BTC, KRW)"},
            },
            "required": ["currency"],
        },
    },
    {
        "name": "place_buy_order",
        "description": "지정가 매수 주문을 생성합니다. DRY_RUN 모드에서는 실제 주문을 생성하지 않습니다.",
        "input_schema": {
            "type": "object",
            "properties": {
                "order_currency": {"type": "string", "description": "매수할 코인 심볼"},
                "units": {"type": "number", "description": "매수 수량"},
                "price": {"type": "integer", "description": "지정가 (KRW)"},
            },
            "required": ["order_currency", "units", "price"],
        },
    },
    {
        "name": "place_sell_order",
        "description": "지정가 매도 주문을 생성합니다. DRY_RUN 모드에서는 실제 주문을 생성하지 않습니다.",
        "input_schema": {
            "type": "object",
            "properties": {
                "order_currency": {"type": "string", "description": "매도할 코인 심볼"},
                "units": {"type": "number", "description": "매도 수량"},
                "price": {"type": "integer", "description": "지정가 (KRW)"},
            },
            "required": ["order_currency", "units", "price"],
        },
    },
    {
        "name": "get_transaction_history",
        "description": "최근 체결 내역을 조회합니다. 매수/매도 압력 분석에 활용합니다.",
        "input_schema": {
            "type": "object",
            "properties": {
                "order_currency": {"type": "string"},
                "payment_currency": {"type": "string", "default": "KRW"},
                "count": {"type": "integer", "default": 20},
            },
            "required": ["order_currency"],
        },
    },
]


class TradingAgent:
    """Claude AI를 이용한 빗썸 자동 트레이딩 에이전트"""

    SYSTEM_PROMPT = """당신은 빗썸 암호화폐 거래소에서 운용되는 전문 트레이딩 AI입니다.

역할:
1. 제공된 도구를 사용해 시장 데이터(현재가, 호가, 캔들차트, 체결내역)를 수집합니다.
2. 수집한 데이터를 종합 분석해 매수/매도/보류 결정을 내립니다.
3. 결정을 내렸다면 주문 도구를 호출해 실행합니다.

분석 기준:
- 현재가와 이동평균 비교 (추세 파악)
- 호가 불균형 (매수 압력 vs 매도 압력)
- 최근 체결 방향성 (상승/하락 모멘텀)
- 거래량 변화

리스크 원칙:
- 1회 주문은 설정된 MAX_TRADE_AMOUNT를 초과하지 않습니다.
- 잔고 확인 후 보유량 이상 매도하지 않습니다.
- 불확실한 상황에서는 보류(hold) 결정을 선택합니다.

최종 응답에는 반드시 다음을 포함하세요:
- 결정: [매수 / 매도 / 보류]
- 근거: (간결한 분석 요약)
- 실행한 주문 정보 (있을 경우)
"""

    def __init__(
        self,
        bithumb: BithumbClient,
        anthropic_api_key: str,
        coin: str = "BTC",
        currency: str = "KRW",
        max_trade_amount: int = 100_000,
        dry_run: bool = True,
    ):
        self.bithumb = bithumb
        self.client = anthropic.Anthropic(api_key=anthropic_api_key)
        self.coin = coin
        self.currency = currency
        self.max_trade_amount = max_trade_amount
        self.dry_run = dry_run

        if dry_run:
            logger.warning("DRY RUN 모드: 실제 주문이 실행되지 않습니다.")

    # ──────────────────────────────────────────
    # Tool 실행 디스패처
    # ──────────────────────────────────────────

    def _execute_tool(self, tool_name: str, tool_input: dict) -> Any:
        coin = tool_input.get("order_currency", self.coin)
        cur = tool_input.get("payment_currency", self.currency)

        if tool_name == "get_ticker":
            return self.bithumb.get_ticker(coin, cur)

        if tool_name == "get_orderbook":
            return self.bithumb.get_orderbook(coin, cur, tool_input.get("count", 5))

        if tool_name == "get_candlestick":
            return self.bithumb.get_candlestick(coin, cur, tool_input.get("chart_intervals", "1h"))

        if tool_name == "get_balance":
            return self.bithumb.get_balance(tool_input["currency"])

        if tool_name == "get_transaction_history":
            return self.bithumb.get_transaction_history(coin, cur, tool_input.get("count", 20))

        if tool_name == "place_buy_order":
            units = float(tool_input["units"])
            price = int(tool_input["price"])
            total = units * price
            if total > self.max_trade_amount:
                return {"error": f"주문 금액({total:,.0f}원)이 최대 허용 금액({self.max_trade_amount:,}원)을 초과합니다."}
            if self.dry_run:
                logger.info(f"[DRY RUN] 매수 주문: {coin} {units}개 @ {price:,}원 (합계: {total:,.0f}원)")
                return {"status": "0000", "message": f"[DRY RUN] 매수 시뮬레이션 완료 — {units} {coin} @ {price:,} KRW"}
            return self.bithumb.place_order(coin, cur, units, price, "bid")

        if tool_name == "place_sell_order":
            units = float(tool_input["units"])
            price = int(tool_input["price"])
            if self.dry_run:
                logger.info(f"[DRY RUN] 매도 주문: {coin} {units}개 @ {price:,}원")
                return {"status": "0000", "message": f"[DRY RUN] 매도 시뮬레이션 완료 — {units} {coin} @ {price:,} KRW"}
            return self.bithumb.place_order(coin, cur, units, price, "ask")

        return {"error": f"알 수 없는 tool: {tool_name}"}

    # ──────────────────────────────────────────
    # 에이전트 실행 루프
    # ──────────────────────────────────────────

    def run(self) -> str:
        """에이전트를 한 사이클 실행하고 최종 결정 텍스트를 반환합니다."""
        logger.info(f"에이전트 시작: {self.coin}/{self.currency}")

        user_message = (
            f"현재 {self.coin}/{self.currency} 시장을 분석하고 거래 결정을 내려주세요. "
            f"최대 거래 금액은 {self.max_trade_amount:,}원입니다."
        )

        messages: list[dict] = [{"role": "user", "content": user_message}]

        # agentic loop: tool_use가 없을 때까지 반복
        while True:
            response = self.client.messages.create(
                model="claude-opus-4-6",
                max_tokens=4096,
                system=self.SYSTEM_PROMPT,
                tools=TOOLS,
                messages=messages,
            )

            logger.debug(f"Claude stop_reason: {response.stop_reason}")

            # 어시스턴트 응답을 메시지 히스토리에 추가
            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "end_turn":
                # 최종 텍스트 응답 추출
                final_text = " ".join(
                    block.text for block in response.content if hasattr(block, "text")
                )
                logger.info("에이전트 완료.")
                return final_text

            if response.stop_reason == "tool_use":
                tool_results = []
                for block in response.content:
                    if block.type != "tool_use":
                        continue

                    logger.info(f"Tool 호출: {block.name}({json.dumps(block.input, ensure_ascii=False)})")
                    result = self._execute_tool(block.name, block.input)
                    logger.debug(f"Tool 결과: {json.dumps(result, ensure_ascii=False, default=str)[:300]}")

                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": json.dumps(result, ensure_ascii=False, default=str),
                        }
                    )

                messages.append({"role": "user", "content": tool_results})
                continue

            # 예상치 못한 stop_reason
            logger.warning(f"예상치 못한 stop_reason: {response.stop_reason}")
            break

        return "에이전트가 비정상 종료되었습니다."
