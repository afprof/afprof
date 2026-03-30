"""
빗썸(Bithumb) REST API 클라이언트
Public API: 시세 조회, 호가 조회
Private API: 잔고 조회, 주문 생성/취소
"""

import hashlib
import hmac
import time
import urllib.parse
import requests


BITHUMB_BASE_URL = "https://api.bithumb.com"


class BithumbError(Exception):
    pass


class BithumbClient:
    def __init__(self, api_key: str = "", secret_key: str = ""):
        self.api_key = api_key
        self.secret_key = secret_key
        self.session = requests.Session()
        self.session.headers.update({"Accept": "application/json"})

    # ──────────────────────────────────────────
    # 공개 API (인증 불필요)
    # ──────────────────────────────────────────

    def get_ticker(self, order_currency: str = "BTC", payment_currency: str = "KRW") -> dict:
        """현재가 정보 조회"""
        resp = self.session.get(
            f"{BITHUMB_BASE_URL}/public/ticker/{order_currency}_{payment_currency}"
        )
        return self._handle(resp)

    def get_orderbook(self, order_currency: str = "BTC", payment_currency: str = "KRW", count: int = 10) -> dict:
        """호가 정보 조회"""
        resp = self.session.get(
            f"{BITHUMB_BASE_URL}/public/orderbook/{order_currency}_{payment_currency}",
            params={"count": count},
        )
        return self._handle(resp)

    def get_transaction_history(self, order_currency: str = "BTC", payment_currency: str = "KRW", count: int = 20) -> dict:
        """최근 체결 내역 조회"""
        resp = self.session.get(
            f"{BITHUMB_BASE_URL}/public/transaction_history/{order_currency}_{payment_currency}",
            params={"count": count},
        )
        return self._handle(resp)

    def get_candlestick(self, order_currency: str = "BTC", payment_currency: str = "KRW", chart_intervals: str = "24h") -> dict:
        """캔들스틱(OHLCV) 데이터 조회
        chart_intervals: 1m, 3m, 5m, 10m, 30m, 1h, 6h, 12h, 24h
        """
        resp = self.session.get(
            f"{BITHUMB_BASE_URL}/public/candlestick/{order_currency}_{payment_currency}/{chart_intervals}"
        )
        return self._handle(resp)

    # ──────────────────────────────────────────
    # 비공개 API (API Key + Signature 필요)
    # ──────────────────────────────────────────

    def _sign(self, endpoint: str, params: dict, nonce: str) -> str:
        """HMAC-SHA512 서명 생성"""
        query = urllib.parse.urlencode(params)
        message = endpoint + chr(0) + query + chr(0) + nonce
        signature = hmac.new(
            self.secret_key.encode("utf-8"),
            message.encode("utf-8"),
            hashlib.sha512,
        ).hexdigest()
        return signature

    def _private_post(self, endpoint: str, params: dict) -> dict:
        nonce = str(int(time.time() * 1000))
        params["endpoint"] = endpoint
        signature = self._sign(endpoint, params, nonce)

        headers = {
            "Api-Key": self.api_key,
            "Api-Sign": signature,
            "Api-Nonce": nonce,
            "api-client-type": "0",
        }
        resp = self.session.post(
            BITHUMB_BASE_URL + endpoint,
            data=params,
            headers=headers,
        )
        return self._handle(resp)

    def get_balance(self, currency: str = "BTC") -> dict:
        """잔고 조회"""
        return self._private_post("/info/balance", {"currency": currency})

    def get_orders(self, order_currency: str = "BTC", payment_currency: str = "KRW",
                   order_id: str = "", order_status: str = "", count: int = 10) -> dict:
        """주문 목록 조회"""
        params = {
            "order_currency": order_currency,
            "payment_currency": payment_currency,
            "count": count,
        }
        if order_id:
            params["order_id"] = order_id
        if order_status:
            params["order_status"] = order_status
        return self._private_post("/info/orders", params)

    def place_order(
        self,
        order_currency: str,
        payment_currency: str,
        units: float,
        price: int,
        order_type: str,  # "bid" (매수) | "ask" (매도)
    ) -> dict:
        """지정가 주문 생성
        order_type: "bid" = 매수, "ask" = 매도
        """
        return self._private_post(
            "/trade/place",
            {
                "order_currency": order_currency,
                "payment_currency": payment_currency,
                "units": str(units),
                "price": str(price),
                "type": order_type,
            },
        )

    def market_buy(self, order_currency: str, payment_currency: str, units: float) -> dict:
        """시장가 매수"""
        return self._private_post(
            "/trade/market_buy",
            {
                "order_currency": order_currency,
                "payment_currency": payment_currency,
                "units": str(units),
            },
        )

    def market_sell(self, order_currency: str, payment_currency: str, units: float) -> dict:
        """시장가 매도"""
        return self._private_post(
            "/trade/market_sell",
            {
                "order_currency": order_currency,
                "payment_currency": payment_currency,
                "units": str(units),
            },
        )

    def cancel_order(self, order_id: str, order_currency: str,
                     payment_currency: str, order_type: str) -> dict:
        """주문 취소"""
        return self._private_post(
            "/trade/cancel",
            {
                "order_id": order_id,
                "order_currency": order_currency,
                "payment_currency": payment_currency,
                "type": order_type,
            },
        )

    # ──────────────────────────────────────────
    # 내부 유틸리티
    # ──────────────────────────────────────────

    @staticmethod
    def _handle(resp: requests.Response) -> dict:
        try:
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            raise BithumbError(f"HTTP error: {e}") from e

        status = data.get("status")
        if status and status != "0000":
            raise BithumbError(f"Bithumb API error [{status}]: {data.get('message', '')}")
        return data
