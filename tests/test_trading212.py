"""The Trading 212 practice connection, tested against a fake HTTP layer: no network, no key."""
import base64
import json
import time

import pytest
from typer.testing import CliRunner

from bot.broker import trading212
from bot.broker.trading212 import (
    KEY_VARIABLE, PRACTICE_URL, SECRET_VARIABLE, LiveAccountRefused, MissingKeys, RateLimited, Reply,
    Trading212, Trading212Error, match_tickers,
)

KEY, SECRET = "key-123", "secret-456"


def reply(data=None, status=200, **headers) -> Reply:
    return Reply(status, {name.replace("_", "-"): str(value) for name, value in headers.items()},
                 "" if data is None else json.dumps(data))


class FakeHttp:
    """Stands in for the internet: hands out prepared replies and records what was asked."""

    def __init__(self, *replies: Reply, now: float = 1_000_000.0):
        self.replies = list(replies)
        self.calls: list[tuple[str, str, dict, dict | None]] = []
        self.now = now
        self.slept: list[float] = []

    def __call__(self, method, url, headers, body, timeout) -> Reply:
        self.calls.append((method, url, headers, json.loads(body) if body else None))
        return self.replies.pop(0)

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def connect(http: FakeHttp, **options) -> Trading212:
    return Trading212(KEY, SECRET, transport=http, clock=http.clock, sleep=http.sleep, **options)


SUMMARY = {
    "id": 4242, "currency": "RON", "totalValue": 50000.0,
    "cash": {"availableToTrade": 48512.3, "reservedForOrders": 100.0, "inPies": 0},
    "investments": {"currentValue": 1387.7, "totalCost": 1350.0, "unrealizedProfitLoss": 37.7, "realizedProfitLoss": -12.5},
}
POSITION = {
    "instrument": {"ticker": "AAPL_US_EQ", "name": "Apple", "currency": "USD", "isin": "US0378331005"},
    "quantity": 1.5, "quantityAvailableForTrading": 1.5, "quantityInPies": 0,
    "averagePricePaid": 190.12, "currentPrice": 195.3, "createdAt": "2026-11-12T14:30:00Z",
    "walletImpact": {"currency": "RON", "currentValue": 1387.7, "totalCost": 1350.0,
                     "unrealizedProfitLoss": 37.7, "fxImpact": 2.1},
}
ORDER = {"id": 77, "ticker": "AAPL_US_EQ", "side": "BUY", "type": "MARKET", "status": "NEW",
         "quantity": 0.5, "filledQuantity": 0, "createdAt": "2026-11-16T21:05:00Z"}


def stock(code: str, short: str, name: str = "", currency: str = "USD", kind: str = "STOCK") -> dict:
    return {"ticker": code, "shortName": short, "name": name or short, "currencyCode": currency, "type": kind}


# Made-up list in Trading 212's format. The odd codes are invented to exercise the matching.
INSTRUMENTS = [
    stock("AAPL_US_EQ", "AAPL", "Apple"),
    stock("AAPLd_EQ", "AAPL", "Apple (Germany)", currency="EUR"),
    stock("BRK_B_US_EQ", "BRK.B", "Berkshire Hathaway"),
    stock("FB_US_EQ", "META", "Meta Platforms"),          # code kept from an older company name
    stock("T_US_EQ", "T", "AT&T"),
    stock("TELl_EQ", "T", "Another T, in dollars elsewhere"),
    stock("DUPa_EQ", "DD", "One DD"),
    stock("DUPb_EQ", "DD", "Another DD"),
    stock("GE_US_EQ", "GEC", "General Electric"),         # short name differs, the usual code exists
    stock("XOM_US_EQ", "XOM", "Not a share", kind="WARRANT"),
]


# --- reading ----------------------------------------------------------------------------------
def test_account_summary_goes_to_the_practice_address_with_the_key_pair():
    http = FakeHttp(reply(SUMMARY))
    summary = connect(http).account_summary()
    assert (summary.account_id, summary.currency) == (4242, "RON")
    assert (summary.cash_available, summary.cash_reserved) == (48512.3, 100.0)
    assert (summary.investments_value, summary.unrealised, summary.realised) == (1387.7, 37.7, -12.5)
    assert summary.total_value == 50000.0
    method, url, headers, body = http.calls[0]
    assert (method, url, body) == ("GET", "https://demo.trading212.com/api/v0/equity/account/summary", None)
    assert headers["Authorization"] == "Basic " + base64.b64encode(f"{KEY}:{SECRET}".encode()).decode()


def test_positions_are_read():
    http = FakeHttp(reply([POSITION]), reply([]))
    client = connect(http)
    (held,) = client.positions()
    assert (held.code, held.name, held.quantity, held.quantity_available) == ("AAPL_US_EQ", "Apple", 1.5, 1.5)
    assert (held.average_price, held.current_price, held.instrument_currency) == (190.12, 195.3, "USD")
    assert (held.value, held.unrealised, held.account_currency) == (1387.7, 37.7, "RON")
    assert client.positions("MSFT_US_EQ") == []
    assert http.calls[1][1] == f"{PRACTICE_URL}/equity/positions?ticker=MSFT_US_EQ"


def test_ticker_lookup_matches_by_short_name_and_never_guesses():
    found, problems = match_tickers(["AAPL", "BRK.B", "META", "T", "GE", "DD", "XOM", "ZZZZ"], INSTRUMENTS)
    assert {ticker: item["ticker"] for ticker, item in found.items()} == {
        "AAPL": "AAPL_US_EQ",    # the euro listing is ignored
        "BRK.B": "BRK_B_US_EQ",  # the dot does not matter
        "META": "FB_US_EQ",      # found by short name although the code differs
        "T": "T_US_EQ",          # of two dollar matches, the US one
        "GE": "GE_US_EQ",        # found by its usual code
    }
    assert "several possible matches: DUPa_EQ, DUPb_EQ" in problems["DD"]
    assert "not in Trading 212's list" in problems["XOM"]  # a warrant is not a share
    assert "not in Trading 212's list" in problems["ZZZZ"]


def test_instrument_list_is_downloaded_once_and_kept_for_a_day(tmp_path):
    cache = tmp_path / "data" / "instruments.json"
    http = FakeHttp(reply(INSTRUMENTS), reply(INSTRUMENTS))
    client = connect(http)
    found, _ = client.lookup(["AAPL"], cache=cache)
    assert found["AAPL"]["ticker"] == "AAPL_US_EQ" and cache.exists()
    http.now = time.time() + 60
    client.lookup(["AAPL"], cache=cache)
    assert len(http.calls) == 1  # second time from the file
    http.now = time.time() + 2 * 86400
    client.lookup(["AAPL"], cache=cache)
    assert len(http.calls) == 2  # two days later it is downloaded again
    assert http.calls[1][1] == f"{PRACTICE_URL}/equity/metadata/instruments"


# --- orders -----------------------------------------------------------------------------------
def test_buy_sends_a_market_order_for_regular_hours():
    http = FakeHttp(reply(ORDER))
    state = connect(http, allow_orders=True).buy("AAPL_US_EQ", 0.5)
    assert http.calls == [("POST", f"{PRACTICE_URL}/equity/orders/market", http.calls[0][2],
                           {"ticker": "AAPL_US_EQ", "quantity": 0.5, "extendedHours": False})]
    assert http.calls[0][2]["Content-Type"] == "application/json"
    assert (state.id, state.status, state.pending, state.quantity) == (77, "NEW", True, 0.5)


def test_sell_checks_what_is_held_then_sends_a_negative_quantity():
    sold = {**ORDER, "id": 78, "side": "SELL", "quantity": -1.5}
    http = FakeHttp(reply([POSITION]), reply(sold))
    state = connect(http, allow_orders=True).sell("AAPL_US_EQ", 1.5)
    assert [call[0] for call in http.calls] == ["GET", "POST"]
    assert http.calls[0][1] == f"{PRACTICE_URL}/equity/positions?ticker=AAPL_US_EQ"
    assert http.calls[1][3] == {"ticker": "AAPL_US_EQ", "quantity": -1.5, "extendedHours": False}
    assert (state.side, state.quantity) == ("SELL", -1.5)


def test_selling_more_than_is_held_is_refused_before_any_order_goes_out():
    http = FakeHttp(reply([POSITION]))
    with pytest.raises(Trading212Error, match="long only"):
        connect(http, allow_orders=True).sell("AAPL_US_EQ", 2.0)
    http = FakeHttp(reply([]))
    with pytest.raises(Trading212Error, match="only 0 is held"):
        connect(http, allow_orders=True).sell("MSFT_US_EQ", 1.0)
    assert [call[0] for call in http.calls] == ["GET"]


def test_orders_are_refused_unless_switched_on_and_for_bad_quantities():
    http = FakeHttp()
    read_only = connect(http)
    for action in (lambda: read_only.buy("AAPL_US_EQ", 1), lambda: read_only.sell("AAPL_US_EQ", 1),
                   lambda: read_only.cancel(77)):
        with pytest.raises(Trading212Error, match="read-only"):
            action()
    trading = connect(http, allow_orders=True)
    for quantity in (0, -1, float("nan"), float("inf")):
        with pytest.raises(Trading212Error, match="above zero"):
            trading.buy("AAPL_US_EQ", quantity)
    assert http.calls == []


def test_cancel_deletes_the_order():
    http = FakeHttp(reply())
    connect(http, allow_orders=True).cancel(77)
    assert http.calls[0][:2] == ("DELETE", f"{PRACTICE_URL}/equity/orders/77")


def test_status_of_a_waiting_order():
    http = FakeHttp(reply({**ORDER, "status": "PARTIALLY_FILLED", "filledQuantity": 0.2}))
    state = connect(http).order_status(77)
    assert (state.status, state.filled_quantity, state.pending, state.fill_price) == ("PARTIALLY_FILLED", 0.2, True, None)
    assert http.calls[0][:2] == ("GET", f"{PRACTICE_URL}/equity/orders/77")


def test_status_of_a_finished_order_comes_from_the_history():
    other = {"order": {**ORDER, "id": 70, "status": "FILLED"}, "fill": {"price": 1.0, "quantity": 0.5}}
    filled = {"order": {**ORDER, "status": "FILLED", "filledQuantity": 0.5}, "fill": {"price": 196.4, "quantity": 0.5}}
    next_page = "/api/v0/equity/history/orders?limit=50&cursor=1760346100000&ticker=AAPL_US_EQ"
    http = FakeHttp(reply(status=404), reply({"items": [other], "nextPagePath": next_page}),
                    reply({"items": [filled], "nextPagePath": None}))
    state = connect(http).order_status(77, code="AAPL_US_EQ")
    assert (state.status, state.filled_quantity, state.fill_price, state.pending) == ("FILLED", 0.5, 196.4, False)
    assert http.calls[1][1] == f"{PRACTICE_URL}/equity/history/orders?limit=50&ticker=AAPL_US_EQ"
    assert http.calls[2][1] == "https://demo.trading212.com" + next_page

    http = FakeHttp(reply(status=404), reply({"items": [other], "nextPagePath": None}))
    assert connect(http).order_status(77) is None  # listed nowhere


# --- speed limits -----------------------------------------------------------------------------
def test_requests_of_one_kind_are_spaced_as_documented():
    http = FakeHttp(reply(SUMMARY), reply([]), reply(SUMMARY))
    client = connect(http)
    client.account_summary()
    client.positions()         # another kind of request: no wait
    assert http.slept == []
    client.account_summary()   # the same kind again: 1 request per 5 seconds
    assert http.slept == [5.0]


def test_a_used_up_allowance_waits_for_the_reset_time():
    http = FakeHttp(reply([], x_ratelimit_remaining=0, x_ratelimit_reset=1_000_030), reply([]))
    client = connect(http)
    client.positions()
    client.positions()
    assert http.slept == [30.25]


def test_a_refused_read_waits_and_tries_once_more():
    http = FakeHttp(reply(status=429, x_ratelimit_remaining=0, x_ratelimit_reset=1_000_004), reply(SUMMARY))
    assert connect(http).account_summary().currency == "RON"
    assert len(http.calls) == 2 and http.slept == [5.0]  # the documented 5 s, longer than the reset time

    http = FakeHttp(reply(status=429), reply(status=429))
    with pytest.raises(RateLimited):
        connect(http).account_summary()
    assert len(http.calls) == 2  # one retry, not a loop


def test_a_refused_order_is_never_sent_twice():
    http = FakeHttp(reply(status=429, x_ratelimit_reset=1_000_010), reply(ORDER))
    with pytest.raises(RateLimited, match="Nothing was repeated"):
        connect(http, allow_orders=True).buy("AAPL_US_EQ", 0.5)
    assert len(http.calls) == 1 and http.slept == []


def test_a_very_long_wait_is_reported_instead_of_slept():
    http = FakeHttp(reply([], x_ratelimit_remaining=0, x_ratelimit_reset=1_000_600))
    client = connect(http)
    client.positions()
    with pytest.raises(RateLimited, match="600 seconds"):
        client.positions()
    assert http.slept == [] and len(http.calls) == 1


# --- safety -----------------------------------------------------------------------------------
@pytest.mark.parametrize("address", [
    "https://live.trading212.com/api/v0",
    "https://live.trading212.com/api/v0/",
    "https://LIVE.trading212.com/api/v0",
    "http://demo.trading212.com/api/v0",            # not encrypted
    "https://demo.trading212.com.example.org/api/v0",
    "https://demo.trading212.com/api/v1",
    "https://example.org/api/v0",
])
def test_anything_but_the_practice_address_is_refused(address, monkeypatch):
    http = FakeHttp()
    with pytest.raises(LiveAccountRefused):
        Trading212(KEY, SECRET, address, transport=http)
    monkeypatch.setenv(KEY_VARIABLE, KEY)
    monkeypatch.setenv(SECRET_VARIABLE, SECRET)
    with pytest.raises(LiveAccountRefused):
        Trading212.from_env(base_url=address, transport=http)
    assert http.calls == []


def test_the_real_money_address_is_named_in_the_refusal():
    with pytest.raises(LiveAccountRefused, match="REAL-MONEY"):
        Trading212(KEY, SECRET, "https://live.trading212.com/api/v0")


def test_missing_keys_explain_which_variables_to_add(monkeypatch):
    monkeypatch.delenv(KEY_VARIABLE, raising=False)
    monkeypatch.setenv(SECRET_VARIABLE, "  ")
    with pytest.raises(MissingKeys) as error:
        Trading212.from_env()
    assert KEY_VARIABLE in str(error.value) and SECRET_VARIABLE in str(error.value) and ".env" in str(error.value)


@pytest.mark.parametrize("status, words", [
    (401, "did not accept the key"), (403, "'account'"), (408, "timed out"), (400, "invalid"), (500, "Unexpected reply"),
])
def test_errors_are_explained_without_showing_the_key(status, words):
    http = FakeHttp(reply({"detail": "nope"}, status=status))
    with pytest.raises(Trading212Error) as error:
        connect(http).account_summary()
    message = str(error.value)
    assert words in message
    assert KEY not in message and SECRET not in message and "Basic" not in message


# --- the `bot account` command ----------------------------------------------------------------
@pytest.fixture
def command_line(monkeypatch, tmp_path):
    """`bot account` with the real .env out of reach and the project folder replaced by a temporary one."""
    from bot import cli

    monkeypatch.setattr(cli, "load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.delenv(KEY_VARIABLE, raising=False)
    monkeypatch.delenv(SECRET_VARIABLE, raising=False)
    return lambda *args: CliRunner().invoke(cli.app, ["account", *args])


def test_account_command_without_keys_says_what_to_add(command_line, monkeypatch):
    http = FakeHttp()
    monkeypatch.setattr(trading212, "_urllib_transport", http)
    result = command_line()
    assert result.exit_code == 1
    assert KEY_VARIABLE in result.output and SECRET_VARIABLE in result.output and "Generate API key" in result.output
    assert http.calls == []


def test_account_command_prints_cash_and_positions(command_line, monkeypatch):
    http = FakeHttp(reply(SUMMARY), reply([POSITION]))
    monkeypatch.setattr(trading212, "_urllib_transport", http)
    monkeypatch.setenv(KEY_VARIABLE, KEY)
    monkeypatch.setenv(SECRET_VARIABLE, SECRET)
    result = command_line()
    assert result.exit_code == 0, result.output
    assert "PRACTICE account 4242" in result.output and "Amounts in RON" in result.output
    assert "48,512.30" in result.output and "50,000.00" in result.output
    assert "Open positions: 1" in result.output and "AAPL_US_EQ (Apple): 1.5 shares" in result.output
    assert [call[0] for call in http.calls] == ["GET", "GET"]  # it only reads
    assert KEY not in result.output and SECRET not in result.output


def test_account_command_checks_the_systems_tickers(command_line, monkeypatch, tmp_path):
    from bot.config import load_config

    symbols = load_config(system=load_config().settings.active_system).settings.universe.symbols
    listed = [stock(f"{s.replace('.', '_')}_US_EQ", s) for s in symbols[1:]]  # the first one is missing
    http = FakeHttp(reply({**SUMMARY, "investments": {}}), reply([]), reply(listed))
    monkeypatch.setattr(trading212, "_urllib_transport", http)
    monkeypatch.setenv(KEY_VARIABLE, KEY)
    monkeypatch.setenv(SECRET_VARIABLE, SECRET)
    result = command_line("--tickers")
    assert result.exit_code == 0, result.output
    assert "No open positions." in result.output
    assert f"Found {len(symbols) - 1} of {len(symbols)}." in result.output
    assert f"NOT MATCHED {symbols[0]}" in result.output
    assert (tmp_path / "data" / "trading212_instruments.json").exists()
