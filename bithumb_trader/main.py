"""
빗썸 AI 트레이딩 에이전트 — 진입점

사용법:
    python -m bithumb_trader.main

환경변수 (.env 파일 또는 직접 설정):
    BITHUMB_API_KEY, BITHUMB_SECRET_KEY, ANTHROPIC_API_KEY
    TRADE_COIN, TRADE_CURRENCY, MAX_TRADE_AMOUNT, DRY_RUN
"""

import logging
import os
import sys

from dotenv import load_dotenv

from .bithumb_api import BithumbClient
from .ai_agent import TradingAgent


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def main() -> None:
    load_dotenv()

    setup_logging(os.getenv("LOG_LEVEL", "INFO"))
    logger = logging.getLogger(__name__)

    # ── 환경변수 읽기 ──
    bithumb_api_key = os.getenv("BITHUMB_API_KEY", "")
    bithumb_secret = os.getenv("BITHUMB_SECRET_KEY", "")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY", "")

    coin = os.getenv("TRADE_COIN", "BTC")
    currency = os.getenv("TRADE_CURRENCY", "KRW")
    max_amount = int(os.getenv("MAX_TRADE_AMOUNT", "100000"))
    dry_run = os.getenv("DRY_RUN", "true").lower() not in ("false", "0", "no")

    # ── 필수값 검증 ──
    missing = []
    if not anthropic_key:
        missing.append("ANTHROPIC_API_KEY")
    if not dry_run and (not bithumb_api_key or not bithumb_secret):
        missing.append("BITHUMB_API_KEY / BITHUMB_SECRET_KEY (실거래 모드에서는 필수)")

    if missing:
        logger.error("누락된 환경변수: %s", ", ".join(missing))
        logger.error(".env.example 파일을 참고해 .env 파일을 작성하세요.")
        sys.exit(1)

    # ── 클라이언트 & 에이전트 초기화 ──
    bithumb = BithumbClient(api_key=bithumb_api_key, secret_key=bithumb_secret)
    agent = TradingAgent(
        bithumb=bithumb,
        anthropic_api_key=anthropic_key,
        coin=coin,
        currency=currency,
        max_trade_amount=max_amount,
        dry_run=dry_run,
    )

    logger.info("=" * 60)
    logger.info(f"빗썸 AI 트레이딩 에이전트 시작")
    logger.info(f"  대상 코인  : {coin}/{currency}")
    logger.info(f"  최대 금액  : {max_amount:,} KRW")
    logger.info(f"  DRY RUN   : {dry_run}")
    logger.info("=" * 60)

    result = agent.run()

    print("\n" + "=" * 60)
    print("[ 에이전트 최종 결정 ]")
    print("=" * 60)
    print(result)
    print("=" * 60)


if __name__ == "__main__":
    main()
