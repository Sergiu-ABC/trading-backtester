"""Trading 212 PRACTICE (demo) account: read the account, find instrument codes, place orders.

Written against Trading 212's public API reference (https://docs.trading212.com/api) as it
stood on 2026-11-16. The API is marked "beta" there, so field names can change.

- Practice address: https://demo.trading212.com/api/v0. The real-money address is
  https://live.trading212.com/api/v0 and this module refuses to talk to it.
- Every request carries an API key and an API secret (HTTP Basic). They are read from the
  environment (.env): T212_PRACTICE_API_KEY and T212_PRACTICE_API_SECRET. No other variable is
  read, and there is none for a real-money key.
- Invest accounts only: long only, no leverage. A sale is a market order with a negative quantity.
- Each kind of request has its own speed limit, counted per account. The limits below are the
  documented ones; the reply headers (x-ratelimit-*) are obeyed as well.
- Instruments have Trading 212's own codes (AAPL is AAPL_US_EQ). The code is looked up in
  Trading 212's instrument list by the short name, never guessed.

Nothing here is wired into the engine yet. The daily run will do that, and it has to settle
two things this module leaves open: the account is in RON while the bot sizes trades in USD,
and where the protective stop lives (an order at Trading 212, or a daily check by the bot).
"""
from __future__ import annotations

import base64
import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

PRACTICE_URL = "https://demo.trading212.com/api/v0"
LIVE_HOST = "live.trading212.com"
KEY_VARIABLE = "T212_PRACTICE_API_KEY"
SECRET_VARIABLE = "T212_PRACTICE_API_SECRET"

# Documented speed limits, as the shortest wait in seconds between two requests of one kind.
SPACING = {
    "summary": 5.0,       # 1 request / 5 s
    "positions": 1.0,     # 1 / 1 s
    "instruments": 50.0,  # 1 / 50 s
    "orders": 5.0,        # 1 / 5 s   (list of waiting orders)
    "order": 1.0,         # 1 / 1 s   (one waiting order)
    "history": 3.0,       # 20 / minute
    "market": 1.2,        # 50 / minute
    "cancel": 1.2,        # 50 / minute
}

# The permission each kind of request needs, under the name Trading 212's documentation uses.
# The "Generate API key" form may word them a little differently.
PERMISSION = {
    "summary": "account", "positions": "portfolio", "instruments": "metadata",
    "orders": "orders:read", "order": "orders:read", "history": "history:orders",
    "market": "orders:execute", "cancel": "orders:execute",
}


class Trading212Error(RuntimeError):
    pass


class MissingKeys(Trading212Error):
    pass


class LiveAccountRefused(Trading212Error):
    pass


class RateLimited(Trading212Error):
    pass


HOW_TO_ADD_KEYS = (
    f"{KEY_VARIABLE} and {SECRET_VARIABLE} are not set.\n"
    "To connect the PRACTICE account:\n"
    "  1. Open Trading 212 and switch to the Practice account (not Invest with real money).\n"
    "  2. Menu -> Settings -> API (Beta) -> Generate API key.\n"
    "  3. Give the key a name and tick the permissions: account, portfolio, metadata, orders, history.\n"
    "     (It is practice money, and the bot places no orders until that is switched on in its code.)\n"
    "  4. Copy the API key and the API secret (the secret is shown only once).\n"
    "  5. Open the file .env in the project folder and add these two lines:\n"
    f"       {KEY_VARIABLE}=your key\n"
    f"       {SECRET_VARIABLE}=your secret\n"
    "  6. Run `bot account` again."
)


@dataclass(slots=True)
class Reply:
    status: int
    headers: dict[str, str]  # names in lower case
    body: str


# (method, url, headers, body, timeout seconds) -> Reply. Tests pass a fake one: no network.
Transport = Callable[[str, str, dict[str, str], bytes | None, float], Reply]


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect would carry the key to another address, so none is followed."""

    def redirect_request(self, *args, **kwargs):
        return None


def _urllib_transport(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float) -> Reply:
    request = urllib.request.Request(url, data=body, method=method, headers=headers)
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        with opener.open(request, timeout=timeout) as reply:
            return Reply(reply.status, {k.lower(): v for k, v in reply.headers.items()},
                         reply.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as error:
        return Reply(error.code, {k.lower(): v for k, v in error.headers.items()},
                     error.read().decode("utf-8", "replace"))
    except urllib.error.URLError as error:
        raise Trading212Error(f"Could not reach Trading 212: {error.reason}") from None
    except (OSError, ValueError) as error:  # connection dropped or timed out mid-reply
        raise Trading212Error(f"Could not reach Trading 212: {type(error).__name__}") from None


@dataclass(slots=True)
class AccountSummary:
    """All amounts are in the account's own currency (`currency`)."""

    account_id: int | None
    currency: str
    cash_available: float      # free to invest
    cash_reserved: float       # held for orders that are waiting
    cash_in_pies: float
    investments_value: float   # open positions at current prices
    investments_cost: float    # what was paid for them
    unrealised: float          # result of the open positions so far
    realised: float            # result of all closed trades
    total_value: float


@dataclass(slots=True)
class Holding:
    """One open position. Prices are in the instrument's currency, the rest in the account's."""

    code: str                  # Trading 212's instrument code, for example AAPL_US_EQ
    name: str
    instrument_currency: str
    quantity: float
    quantity_available: float  # not tied up in pies or waiting orders
    average_price: float
    current_price: float
    opened_at: str
    account_currency: str
    value: float | None
    cost: float | None
    unrealised: float | None
    fx_impact: float | None    # part of the result that came from the exchange rate


@dataclass(slots=True)
class OrderState:
    id: int
    code: str
    side: str                  # BUY | SELL
    type: str                  # MARKET | LIMIT | STOP | STOP_LIMIT
    status: str                # Trading 212's own word: NEW, FILLED, CANCELLED, REJECTED...
    quantity: float            # negative for a sale
    filled_quantity: float
    fill_price: float | None   # known once the order has left the waiting list
    created_at: str
    pending: bool              # True while Trading 212 still lists it as waiting


def require_practice(base_url: str) -> None:
    """Only the practice address passes. Real money is the owner's own step, never the bot's."""
    host = urllib.parse.urlsplit(base_url).hostname or ""
    if host == LIVE_HOST:
        raise LiveAccountRefused(
            f"Refused: {LIVE_HOST} is the REAL-MONEY account. This connection works only with the "
            f"practice account ({PRACTICE_URL})."
        )
    if base_url.rstrip("/") != PRACTICE_URL:
        raise LiveAccountRefused(f"Refused: only the practice address {PRACTICE_URL} is allowed, not '{host}'.")


def _number(value, default: float | None = 0.0) -> float | None:
    return default if value is None else float(value)


def _plain(text: str) -> str:
    """BRK.B, BRK/B, BRK_B and brk-b all become BRKB."""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def match_tickers(tickers: list[str], instruments: list[dict]) -> tuple[dict[str, dict], dict[str, str]]:
    """Find Trading 212's instrument for each plain ticker (AAPL, BRK.B).

    Returns (found, problems): found maps ticker -> the instrument (its "ticker" field is the
    code to trade), problems maps ticker -> why it was not matched. Only US-dollar stocks and
    funds count. A ticker with several possible matches is a problem, not a guess: the wrong
    code would buy the wrong company."""
    by_name: dict[str, list[dict]] = {}
    by_code: dict[str, dict] = {}
    for item in instruments:
        if item.get("type") not in ("STOCK", "ETF") or item.get("currencyCode") != "USD" or not item.get("ticker"):
            continue
        by_code[item["ticker"]] = item
        by_name.setdefault(_plain(item.get("shortName") or ""), []).append(item)
    found: dict[str, dict] = {}
    problems: dict[str, str] = {}
    for ticker in tickers:
        candidates = by_name.get(_plain(ticker), [])
        if not candidates:
            usual = by_code.get(re.sub(r"[^A-Z0-9]+", "_", ticker.upper()) + "_US_EQ")
            candidates = [usual] if usual else []
        if len(candidates) > 1:
            american = [c for c in candidates if c["ticker"].endswith("_US_EQ")]
            if len(american) == 1:
                candidates = american
        if len(candidates) == 1:
            found[ticker] = candidates[0]
        elif not candidates:
            problems[ticker] = "not in Trading 212's list of US-dollar stocks"
        else:
            problems[ticker] = "several possible matches: " + ", ".join(sorted(c["ticker"] for c in candidates))
    return found, problems


def _order_state(order: dict, pending: bool, fill: dict | None = None) -> OrderState:
    fill = fill or {}
    return OrderState(
        id=int(order["id"]),
        code=order.get("ticker") or (order.get("instrument") or {}).get("ticker", ""),
        side=order.get("side", ""),
        type=order.get("type", ""),
        status=order.get("status", ""),
        quantity=_number(order.get("quantity")),
        filled_quantity=_number(order.get("filledQuantity"), None) or _number(fill.get("quantity")),
        fill_price=_number(fill.get("price"), None),
        created_at=order.get("createdAt", ""),
        pending=pending,
    )


class Trading212:
    """The practice account. Reading is always allowed; orders only if `allow_orders` is True."""

    def __init__(
        self,
        api_key: str,
        api_secret: str,
        base_url: str = PRACTICE_URL,
        *,
        allow_orders: bool = False,
        transport: Transport | None = None,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
        max_wait: float = 60.0,
        timeout: float = 20.0,
    ):
        require_practice(base_url)
        if not api_key or not api_secret:
            raise MissingKeys(HOW_TO_ADD_KEYS)
        self.allow_orders = allow_orders
        self._authorization = "Basic " + base64.b64encode(f"{api_key}:{api_secret}".encode()).decode()
        self._transport = transport or _urllib_transport
        self._clock = clock
        self._sleep = sleep
        self._max_wait = max_wait  # never sleep longer than this for a speed limit; raise instead
        self._timeout = timeout
        self._next_allowed: dict[str, float] = {}  # kind of request -> earliest time for the next one

    @classmethod
    def from_env(cls, **options) -> "Trading212":
        """Keys come from the environment. The address is not configurable there: always practice."""
        key = os.environ.get(KEY_VARIABLE, "").strip()
        secret = os.environ.get(SECRET_VARIABLE, "").strip()
        if not key or not secret:
            raise MissingKeys(HOW_TO_ADD_KEYS)
        return cls(key, secret, **options)

    # --- reading --------------------------------------------------------------------------
    def account_summary(self) -> AccountSummary:
        data = self._request("GET", "/equity/account/summary", "summary")
        cash, invested = data.get("cash") or {}, data.get("investments") or {}
        return AccountSummary(
            account_id=data.get("id"),
            currency=data.get("currency", ""),
            cash_available=_number(cash.get("availableToTrade")),
            cash_reserved=_number(cash.get("reservedForOrders")),
            cash_in_pies=_number(cash.get("inPies")),
            investments_value=_number(invested.get("currentValue")),
            investments_cost=_number(invested.get("totalCost")),
            unrealised=_number(invested.get("unrealizedProfitLoss")),
            realised=_number(invested.get("realizedProfitLoss")),
            total_value=_number(data.get("totalValue")),
        )

    def positions(self, code: str | None = None) -> list[Holding]:
        """Open positions; with `code`, only the one in that instrument."""
        data = self._request("GET", "/equity/positions", "positions", params={"ticker": code} if code else None)
        out = []
        for item in data:
            instrument, impact = item.get("instrument") or {}, item.get("walletImpact") or {}
            out.append(Holding(
                code=instrument.get("ticker", ""),
                name=instrument.get("name", ""),
                instrument_currency=instrument.get("currency", ""),
                quantity=_number(item.get("quantity")),
                quantity_available=_number(item.get("quantityAvailableForTrading")),
                average_price=_number(item.get("averagePricePaid")),
                current_price=_number(item.get("currentPrice")),
                opened_at=item.get("createdAt", ""),
                account_currency=impact.get("currency", ""),
                value=_number(impact.get("currentValue"), None),
                cost=_number(impact.get("totalCost"), None),
                unrealised=_number(impact.get("unrealizedProfitLoss"), None),
                fx_impact=_number(impact.get("fxImpact"), None),
            ))
        return out

    def instruments(self, cache: Path | None = None, max_age_hours: float = 24.0) -> list[dict]:
        """Everything Trading 212 lets this account trade. The list is large and may be asked for
        only once in 50 seconds, so it is kept in `cache` (a file under data/) for a day."""
        if cache is not None and cache.exists() and self._clock() - cache.stat().st_mtime < max_age_hours * 3600:
            try:
                return json.loads(cache.read_text(encoding="utf-8"))
            except ValueError:
                pass  # a damaged file is simply downloaded again
        data = self._request("GET", "/equity/metadata/instruments", "instruments")
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(data), encoding="utf-8")
        return data

    def lookup(self, tickers: list[str], cache: Path | None = None) -> tuple[dict[str, dict], dict[str, str]]:
        """See `match_tickers`."""
        return match_tickers(tickers, self.instruments(cache))

    def pending_orders(self) -> list[OrderState]:
        return [_order_state(item, pending=True) for item in self._request("GET", "/equity/orders", "orders")]

    def order_status(self, order_id: int, code: str | None = None, pages: int = 3) -> OrderState | None:
        """Where an order stands. Trading 212 keeps waiting orders and finished ones in two
        places, so a finished order (filled, cancelled, rejected) is searched for in the history;
        `code` narrows that search. None means Trading 212 lists the order nowhere."""
        data = self._request("GET", f"/equity/orders/{int(order_id)}", "order", missing_ok=True)
        if data is not None:
            return _order_state(data, pending=True)
        params = {"limit": 50, **({"ticker": code} if code else {})}
        path: str | None = "/equity/history/orders"
        for _ in range(pages):
            page = self._request("GET", path, "history", params=params)
            for item in page.get("items") or []:
                order = item.get("order") or {}
                if order.get("id") == int(order_id):
                    return _order_state(order, pending=False, fill=item.get("fill"))
            path, params = page.get("nextPagePath"), None  # the next page's path carries its own parameters
            if not path:
                break
        return None

    # --- orders ---------------------------------------------------------------------------
    def buy(self, code: str, quantity: float) -> OrderState:
        """Market order to buy `quantity` shares (fractions allowed). If the market is closed,
        Trading 212 keeps the order and fills it at the next open."""
        return self._market(code, self._positive(quantity))

    def sell(self, code: str, quantity: float) -> OrderState:
        """Market order to sell shares that are held. Long only: selling more than is held is refused here."""
        quantity = self._positive(quantity)
        self._require_orders()
        held = sum(h.quantity_available for h in self.positions(code) if h.code == code)
        if quantity > held + 1e-9:
            raise Trading212Error(
                f"Refused: asked to sell {quantity:g} {code} but only {held:g} is held and free. "
                "This account is long only: it never sells what it does not own."
            )
        return self._market(code, -quantity)

    def cancel(self, order_id: int) -> None:
        """Ask to cancel a waiting order. Trading 212 does not promise it: an order already being filled stays."""
        self._require_orders()
        self._request("DELETE", f"/equity/orders/{int(order_id)}", "cancel")

    def _positive(self, quantity: float) -> float:
        quantity = round(float(quantity), 6)
        if not math.isfinite(quantity) or quantity <= 0:
            raise Trading212Error(f"Refused: the quantity must be above zero, not {quantity!r}.")
        return quantity

    def _require_orders(self) -> None:
        if not self.allow_orders:
            raise Trading212Error(
                "Refused: this connection is read-only. Orders need Trading212(..., allow_orders=True), "
                "which nothing in the bot switches on yet."
            )

    def _market(self, code: str, signed_quantity: float) -> OrderState:
        self._require_orders()
        if not code:
            raise Trading212Error("Refused: no instrument code given.")
        # extendedHours stays off: the tested rule buys at the regular open, not before it.
        body = {"ticker": code, "quantity": signed_quantity, "extendedHours": False}
        return _order_state(self._request("POST", "/equity/orders/market", "market", body=body), pending=True)

    # --- plumbing -------------------------------------------------------------------------
    def _url(self, path: str, params: dict | None) -> str:
        # A "next page" path from Trading 212 already starts with /api/v0.
        url = PRACTICE_URL[: -len("/api/v0")] + path if path.startswith("/api/v0/") else PRACTICE_URL + path
        if params:
            url += ("&" if "?" in url else "?") + urllib.parse.urlencode(params)
        if not url.startswith(PRACTICE_URL + "/"):
            raise LiveAccountRefused("Refused: the request would leave the practice address.")
        return url

    def _wait(self, kind: str) -> None:
        wait = self._next_allowed.get(kind, 0.0) - self._clock()
        if wait > self._max_wait:
            raise RateLimited(f"Trading 212 allows the next '{kind}' request only in {wait:.0f} seconds. Try again then.")
        if wait > 0:
            self._sleep(wait)

    def _note(self, kind: str, reply: Reply) -> None:
        """Remember when the next request of this kind may go: the documented gap, or later if
        the reply says this period's allowance is used up."""
        now = self._clock()
        allowed = now + SPACING[kind]
        try:
            used_up = reply.status == 429 or int(reply.headers.get("x-ratelimit-remaining", "1")) <= 0
            reset = float(reply.headers["x-ratelimit-reset"])
        except (KeyError, ValueError):
            used_up, reset = False, 0.0
        if used_up:
            allowed = max(allowed, reset + 0.25)
        self._next_allowed[kind] = allowed

    def _send(self, method: str, url: str, kind: str, body: dict | None) -> Reply:
        headers = {"Authorization": self._authorization, "Accept": "application/json", "User-Agent": "tradingbot/0.1"}
        data = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body).encode()
        self._wait(kind)
        reply = self._transport(method, url, headers, data, self._timeout)
        self._note(kind, reply)
        return reply

    def _request(self, method: str, path: str, kind: str, *, params: dict | None = None,
                 body: dict | None = None, missing_ok: bool = False):
        url = self._url(path, params)
        reply = self._send(method, url, kind, body)
        if reply.status == 429 and method == "GET":
            reply = self._send(method, url, kind, body)  # reading again is harmless; waits first
        status = reply.status
        if status == 200:
            if not reply.body.strip():
                return None
            try:
                return json.loads(reply.body)
            except ValueError:
                raise Trading212Error("Trading 212 sent a reply that is not valid JSON.") from None
        if status == 404 and missing_ok:
            return None
        detail = " ".join(reply.body.split())[:200]
        if status == 429:
            # An order is never sent twice automatically: Trading 212 warns that a repeated
            # order request can become a second order.
            raise RateLimited(f"Trading 212 refused the '{kind}' request: too many requests (429). "
                              "Nothing was repeated. Wait a minute and try again.")
        if status == 401:
            raise Trading212Error(
                f"Trading 212 did not accept the key (401). Check that {KEY_VARIABLE} and {SECRET_VARIABLE} "
                "in .env are the pair generated in the PRACTICE account. A key from the real-money account "
                "does not work here."
            )
        if status == 403:
            raise Trading212Error(
                f"The API key lacks a permission (403). This request needs the one Trading 212 calls "
                f"'{PERMISSION[kind]}'. Generate a new key in Trading 212 with that box ticked."
            )
        if status == 404:
            raise Trading212Error("Trading 212 does not know that order (404). It may be filled or cancelled already.")
        if status == 408:
            raise Trading212Error(
                f"Trading 212 timed out on the '{kind}' request (408). If this was an order, check the "
                "account before sending it again: it may have gone through."
            )
        if status == 400:
            raise Trading212Error(f"Trading 212 refused the request as invalid (400). {detail}".rstrip())
        raise Trading212Error(f"Unexpected reply from Trading 212 ({status}). {detail}".rstrip())
