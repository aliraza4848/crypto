"""Public market-data adapters (no API key needed).

tickers() -> {BASE: dict(sym, price, vol24, chg24, bid, ask)}
klines()  -> float array, oldest first: [time_ms, open, high, low, close, quote_vol, taker_buy_quote]
             (taker_buy_quote is NaN where the exchange does not publish it)
"""
import asyncio
import re
import time

import aiohttp
import numpy as np

STABLES = set("""USDC FDUSD TUSD BUSD DAI USDP USDD USDE USD1 EUR EURI AEUR GBP TRY BRL XUSD PYUSD USDS
USDB USDJ GUSD FRAX LUSD SUSD RLUSD BFUSD USDX USDY USDF USDG EURC EURT XAUT PAXG WBTC WBETH BNSOL STETH
WSTETH WEETH CBBTC BTCB WETH METH SOLVBTC USDTB USR USD0 USDQ USDR U KGST EURS JST_ UST USTC XAU XAG MBG_""".split())
LEVERAGED = re.compile(r"^[A-Z0-9]{2,}(?:[2-5][LS]|UP|DOWN|BULL|BEAR)$")
KEEP = {"JUP", "SYRUP", "PUMP", "UP"}
# tokenised stocks: bStocks / xStocks / Ondo, listed as e.g. AAPLX, TSLAON, RNVDA
STOCKS = "AAPL|TSLA|NVDA|MSTR|COIN|AMZN|GOOGL?|META|MSFT|SPY|QQQ|CRCL|HOOD|AMD|INTC|NFLX|MU|SNDK|GLD|SLV|TQQQ|PLTR|ORCL|AVGO"
STOCK = re.compile(rf"^(?:R?(?:{STOCKS})(?:X|ON|B|STOCK)?)$")


def good_base(b):
    if not b.isascii() or b in STABLES or STOCK.match(b):
        return False
    return b in KEEP or not LEVERAGED.match(b)


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


class Exchange:
    name = ""
    concurrency = 8
    tf_map = {"15m": "15m", "1h": "1h"}

    def __init__(self, session):
        self.s = session
        self.sem = asyncio.Semaphore(self.concurrency)
        self.blocked_until = 0.0

    async def get(self, url, **params):
        async with self.sem:
            for attempt in range(4):
                wait = self.blocked_until - time.time()
                if wait > 0:
                    await asyncio.sleep(wait)
                try:
                    async with self.s.get(url, params=params, timeout=aiohttp.ClientTimeout(total=25)) as r:
                        if r.status in (429, 418, 403):
                            # Respect the exchange's limit; hammering gets the IP banned.
                            ra = _f(r.headers.get("Retry-After")) or 10
                            self.blocked_until = time.time() + min(ra, 120)
                            continue
                        if r.status >= 500:
                            await asyncio.sleep(1 + attempt)
                            continue
                        r.raise_for_status()
                        return await r.json(content_type=None)
                except (aiohttp.ClientConnectionError, asyncio.TimeoutError):
                    await asyncio.sleep(1 + attempt)
            raise RuntimeError(f"{self.name}: request failed {url}")

    def pack(self, rows):
        a = np.array(rows, dtype=float).reshape(-1, 7)
        return a[np.argsort(a[:, 0])]


class Binance(Exchange):
    name, concurrency, B = "Binance", 12, "https://api.binance.com"

    async def tickers(self):
        out = {}
        for d in await self.get(self.B + "/api/v3/ticker/24hr"):
            s = d["symbol"]
            if s.endswith("USDT") and _f(d["bidPrice"]) > 0:
                out[s[:-4]] = dict(sym=s, price=_f(d["lastPrice"]), vol24=_f(d["quoteVolume"]),
                                   chg24=_f(d["priceChangePercent"]), bid=_f(d["bidPrice"]), ask=_f(d["askPrice"]))
        return out

    async def klines(self, sym, tf, limit=1000, end=None):
        p = dict(symbol=sym, interval=tf, limit=limit)
        if end:
            p["endTime"] = int(end)
        d = await self.get(self.B + "/api/v3/klines", **p)
        return self.pack([[k[0], k[1], k[2], k[3], k[4], k[7], k[10]] for k in d])

    async def book(self, sym):
        d = await self.get(self.B + "/api/v3/depth", symbol=sym, limit=500)
        return d["bids"], d["asks"]


class BinancePerp(Binance):
    name, concurrency, B = "Binance Futures", 10, "https://fapi.binance.com"

    async def tickers(self):
        return {d["symbol"][:-4]: dict(sym=d["symbol"], price=_f(d["lastPrice"]), vol24=_f(d["quoteVolume"]),
                                       chg24=_f(d["priceChangePercent"]), bid=0, ask=0)
                for d in await self.get(self.B + "/fapi/v1/ticker/24hr") if d["symbol"].endswith("USDT")}

    async def klines(self, sym, tf, limit=1000, end=None):
        p = dict(symbol=sym, interval=tf, limit=limit)
        if end:
            p["endTime"] = int(end)
        return self.pack([[k[0], k[1], k[2], k[3], k[4], k[7], k[10]] for k in await self.get(self.B + "/fapi/v1/klines", **p)])

    async def book(self, sym):
        d = await self.get(self.B + "/fapi/v1/depth", symbol=sym, limit=500)
        return d["bids"], d["asks"]

    async def funding(self):
        return {x["symbol"]: _f(x["lastFundingRate"]) * 100 for x in await self.get(self.B + "/fapi/v1/premiumIndex")}

    async def oi_change(self, sym):
        """% change in open interest over the last 4 hours."""
        d = await self.get(self.B + "/futures/data/openInterestHist", symbol=sym, period="15m", limit=17)
        v = [_f(x["sumOpenInterest"]) for x in d]
        return (v[-1] / v[0] - 1) * 100 if len(v) > 5 and v[0] > 0 else None


class Alpha(Exchange):
    """Binance Wallet tokens (Binance Alpha public API)."""
    name, concurrency, B = "Binance Wallet", 6, "https://www.binance.com/bapi/defi/v1/public"

    async def tickers(self):
        out = {}
        for d in (await self.get(self.B + "/wallet-direct/buw/wallet/cex/alpha/all/token/list"))["data"]:
            b = d["symbol"].upper()
            if d["stockState"] or d["fullyDelisted"] or d["rwaInfo"] or not good_base(b):
                continue
            x = dict(sym=d["alphaId"] + "USDT", price=_f(d["price"]), vol24=_f(d["volume24h"]), chg24=_f(d["percentChange24h"]),
                     bid=0, ask=0, liq=_f(d["liquidity"]), chain=d["chainName"], holders=int(_f(d["holders"])),
                     mcap=_f(d["marketCap"]), fdv=_f(d["fdv"]), name=d["name"], contract=d["contractAddress"],
                     offsell=bool(d["offsell"]))
            if b not in out or x["liq"] > out[b]["liq"]:
                out[b] = x
        return out

    async def klines(self, sym, tf, limit=1000, end=None):
        p = dict(symbol=sym, interval=tf, limit=limit)
        if end:
            p["endTime"] = int(end)
        d = await self.get(self.B + "/alpha-trade/klines", **p)
        return self.pack([[k[0], k[1], k[2], k[3], k[4], k[7], k[10]] for k in d.get("data") or []])


class GateFutures(Exchange):
    """Public Gate.io USDT futures data: which coins are tradable there, and live bid/ask."""
    name, concurrency, B = "Gate Futures", 6, "https://api.gateio.ws/api/v4/futures/usdt"

    async def tickers(self):
        return {x["contract"][:-5]: dict(sym=x["contract"], price=_f(x["last"]), vol24=_f(x["volume_24h_quote"]),
                                         bid=_f(x["highest_bid"]), ask=_f(x["lowest_ask"]), funding=_f(x["funding_rate"]) * 100)
                for x in await self.get(self.B + "/tickers") if x["contract"].endswith("_USDT")}


async def universe(spot, perp, alpha):
    """All Binance Wallet coins plus Binance spot coins -> {BASE: info incl. venue used for candles}.
    Best venue wins: spot, then futures, then the Wallet's own feed. A same-named coin whose price differs
    by more than 5% is a different token and is not matched."""
    import asyncio as aio
    S, P, A = await aio.gather(spot.tickers(), perp.tickers(), alpha.tickers())
    out = {}
    same = lambda x, y: y["price"] > 0 and abs(x["price"] / y["price"] - 1) < 0.05
    for b, a in A.items():
        u = dict(a, base=b, wallet=True, venue="alpha", perp=None, dexvol=a["vol24"])
        if b in P and same(P[b], a):
            u.update(P[b], venue="perp", perp=P[b]["sym"])
        if b in S and same(S[b], a):
            u.update(S[b], venue="spot")
        out[b] = u
    for b, s in S.items():
        # every Binance stock token ends in B and is not a known coin; require a matching perp for those
        if b in out or not good_base(b) or (b.endswith("B") and len(b) > 3 and b not in P):
            continue
        p = P.get(b)
        out[b] = dict(s, base=b, wallet=False, venue="spot", perp=p["sym"] if p and same(p, s) else None)
    return out
