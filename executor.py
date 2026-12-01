"""Places signals on Binance USDT-M futures with hard risk limits.

Safety rules
 - Every position gets a stop on Binance itself. If the stop cannot be confirmed, the position is closed at once.
 - Order requests are never blindly repeated: after a timeout the order is looked up by its client id first.
 - Only positions recorded in live_trades.json are touched. A symbol that already has a position or orders is skipped.
 - A STOP file in this folder blocks new trades (open ones stay protected).
"""
import asyncio
import hashlib
import hmac
import json
import os
import time
import uuid
from decimal import ROUND_DOWN, ROUND_UP, Decimal
from urllib.parse import urlencode

import aiohttp

HERE = os.path.dirname(os.path.abspath(__file__))
URLS = dict(live="https://fapi.binance.com", demo="https://demo-fapi.binance.com")
ALIVE, DEAD = {"NEW"}, {"CANCELED", "CANCELLED", "EXPIRED", "REJECTED"}


class ApiError(Exception):
    """Binance answered and refused: the request definitely did not happen."""
    def __init__(self, code, msg):
        super().__init__(f"{code} {msg}")
        self.code = code


class Unknown(Exception):
    """Network problem: the request may or may not have happened."""


def floor(x, step, up=False):
    s = Decimal(str(step))
    return (Decimal(str(x)) / s).to_integral_value(ROUND_UP if up else ROUND_DOWN) * s


def txt(d):
    return format(d.normalize(), "f")


class Executor:
    def __init__(self, session, cfg, notify, base=None, folder=HERE, keys=None):
        self.s, self.c, self.notify, self.folder = session, cfg, notify, folder
        self.base = base or URLS.get(cfg["mode"], "")
        self.keys = keys if keys is not None else self.read_keys()
        self.offset, self.filters, self.lock = 0, {}, asyncio.Lock()
        self.ready, self.status, self.warned = False, "off", 0
        self.st = self.load()

    def path(self, f):
        return os.path.join(self.folder, f)

    def read_keys(self):
        try:
            return json.load(open(self.path("keys.json"), encoding="utf-8-sig"))
        except FileNotFoundError:
            return {}
        except ValueError:
            raise SystemExit("keys.json ka format ghalat hai")

    def load(self):
        f = self.path("live_trades.json")
        if not os.path.exists(f):
            return dict(open=[], closed=[], start_balance=None, balance=None)
        return json.load(open(f, encoding="utf8"))        # a corrupt file must stop the program, not be reset

    def save(self):
        with open(self.path("live_trades.json.tmp"), "w", encoding="utf8") as f:
            json.dump(self.st, f, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(self.path("live_trades.json.tmp"), self.path("live_trades.json"))

    # ---------- signed requests ----------
    async def call(self, method, path, **p):
        p = {k: v for k, v in p.items() if v is not None}
        p.update(timestamp=int(time.time() * 1000 + self.offset), recvWindow=5000)
        q = urlencode(p)
        sig = hmac.new(self.keys["api_secret"].encode(), q.encode(), hashlib.sha256).hexdigest()
        from yarl import URL
        try:
            async with self.s.request(method, URL(f"{self.base}{path}?{q}&signature={sig}", encoded=True),
                                      headers={"X-MBX-APIKEY": self.keys["api_key"]},
                                      timeout=aiohttp.ClientTimeout(total=12)) as r:
                d = await r.json(content_type=None)
                if r.status >= 500 or (isinstance(d, dict) and d.get("code") in (-1000, -1001, -1006, -1007)):
                    raise Unknown(f"{path} {r.status}")
                if r.status >= 400:
                    raise ApiError(d.get("code", r.status), d.get("msg", ""))
                return d
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as ex:
            raise Unknown(f"{path} {type(ex).__name__}") from None      # never print the signed URL

    async def public(self, path):
        async with self.s.get(self.base + path, timeout=aiohttp.ClientTimeout(total=20)) as r:
            r.raise_for_status()
            return await r.json()

    # ---------- start-up checks ----------
    async def connect(self):
        if self.c["mode"] not in URLS:
            self.status = "off"
            return
        if not self.keys.get("api_key") or not self.keys.get("api_secret"):
            self.status = "keys.json mein API key nahi hai"
            return
        try:
            t0 = time.time()
            srv = (await self.public("/fapi/v1/time"))["serverTime"]
            self.offset = srv - (t0 + time.time()) / 2 * 1000
            for x in (await self.public("/fapi/v1/exchangeInfo"))["symbols"]:
                f = {y["filterType"]: y for y in x["filters"]}
                if x["status"] == "TRADING" and "LOT_SIZE" in f and x.get("quoteAsset") == "USDT":
                    lot, mk = f["LOT_SIZE"], f.get("MARKET_LOT_SIZE", f["LOT_SIZE"])
                    self.filters[x["symbol"]] = dict(step=max(lot["stepSize"], mk["stepSize"], key=float), min=lot["minQty"],
                                                     max=mk["maxQty"], tick=f["PRICE_FILTER"]["tickSize"],
                                                     notional=float(f.get("MIN_NOTIONAL", {}).get("notional", 5)))
            if (await self.call("GET", "/fapi/v1/positionSide/dual"))["dualSidePosition"]:
                self.status = "Binance par Position Mode ko One-way karein"
                return
            if (await self.call("GET", "/fapi/v1/multiAssetsMargin"))["multiAssetsMargin"]:
                self.status = "Binance par Asset Mode ko Single-Asset karein"
                return
            await self.balance()
            if self.st["start_balance"] is None:
                self.st["start_balance"] = self.st["balance"]
                self.save()
            self.ready, self.status = True, self.c["mode"].upper() + " auto-trade on"
            await self.notify(f"Executor {self.status}, balance {self.st['balance']:.2f} USDT")
        except ApiError as ex:
            self.status = f"Binance ne inkar kiya: {ex}"
        except Exception as ex:
            self.status = f"connect nahi hua: {type(ex).__name__}"

    async def balance(self):
        for a in (await self.call("GET", "/fapi/v3/account"))["assets"]:
            if a["asset"] == "USDT":
                self.st["balance"], self.st["available"] = float(a["walletBalance"]), float(a["availableBalance"])
                return
        self.st["balance"] = self.st["available"] = 0.0

    # ---------- risk limits ----------
    def blocked(self, side, symbol):
        st, c = self.st, self.c
        if not self.ready:
            return self.status
        if os.path.exists(self.path("STOP")):
            return "STOP file mojood hai"
        if side not in c["sides"]:
            return f"{side} band hai"
        if symbol not in self.filters:
            return "Binance par trade nahi hota"
        if len(st["open"]) >= c["max_open"]:
            return "pehle se trade khuli hai"
        day = int(time.time() // 86400)
        lost = -sum(min(x["pnl"], 0) for x in st["closed"] if int(x["closed"] // 86400) == day)
        if lost + c["max_loss_per_trade"] > c["max_daily_loss"] + 1e-9:
            return "aaj ki loss limit"
        if sum(x["pnl"] for x in st["closed"]) <= -c["max_total_loss"]:
            return "total loss limit: bot band"
        return None

    def size(self, symbol, price, risk):
        """Smallest order Binance allows (near the target). None if it would risk too much."""
        f = self.filters[symbol]
        qty = floor(max(self.c["position_usdt"], f["notional"] * 1.06) / price, f["step"], up=True)
        # TP1 closes half, so both halves must be valid quantities
        half = floor(qty / 2, f["step"])
        if half < Decimal(f["min"]) or half <= 0 or qty > Decimal(f["max"]):
            return None, None, "order ka size mumkin nahi"
        cost = float(qty) * price
        loss = float(qty) * risk + cost * 0.0025
        if loss > self.c["max_loss_per_trade"]:
            return None, None, f"risk ${loss:.2f} limit se zyada"
        if cost / self.c["leverage"] * 1.15 > self.st.get("available", 0):
            return None, None, "balance kam hai"
        return qty, half, None

    # ---------- orders ----------
    async def algo(self, cid, **p):
        """Place a conditional order and CONFIRM it. Returns True when it is live on Binance."""
        for _ in range(3):
            try:
                await self.call("POST", "/fapi/v1/algoOrder", algoType="CONDITIONAL", clientAlgoId=cid, workingType="CONTRACT_PRICE", **p)
                return True
            except ApiError:
                raise
            except Unknown:
                await asyncio.sleep(1)
                if await self.algo_status(cid) in ALIVE:
                    return True
        return False

    async def algo_status(self, cid):
        """NEW / ... / 'MISSING', or None when Binance could not be asked."""
        try:
            return (await self.call("GET", "/fapi/v1/algoOrder", clientAlgoId=cid)).get("algoStatus")
        except ApiError as ex:
            return "MISSING" if ex.code in (-2013, -2011) else None
        except Unknown:
            return None

    async def cancel(self, cid):
        try:
            await self.call("DELETE", "/fapi/v1/algoOrder", clientAlgoId=cid)
        except (ApiError, Unknown):
            pass

    async def position(self, symbol):
        for x in await self.call("GET", "/fapi/v3/positionRisk", symbol=symbol):
            if x.get("positionSide", "BOTH") == "BOTH":
                return float(x["positionAmt"]), float(x["entryPrice"])
        return 0.0, 0.0

    async def flatten(self, t, why):
        """Market-close what is left. reduceOnly, so repeating it can never open a position."""
        t["closing"] = t.get("closing") or why
        self.save()
        for _ in range(5):
            try:
                amt, _e = await self.position(t["symbol"])
                if amt == 0 or (amt > 0) != (t["side"] == "LONG"):
                    return True
                await self.call("POST", "/fapi/v1/order", symbol=t["symbol"], side="SELL" if amt > 0 else "BUY", type="MARKET",
                                quantity=txt(Decimal(str(abs(amt)))), reduceOnly="true")
            except (ApiError, Unknown) as ex:
                print("close retry:", ex, flush=True)
            await asyncio.sleep(1)
        await self.notify(f"KHATRA: {t['symbol']} band nahi ho saka. Binance app se khud band karein!")
        return False

    def cid(self, t, kind):
        return f"bws{t['id']}{kind}{uuid.uuid4().hex[:4]}"

    async def set_stop(self, t, price, whole=True):
        """Put a stop on Binance. Returns 'ok', 'now' (price is already past it) or 'fail'."""
        long = t["side"] == "LONG"
        # round away from the entry for a loss stop, so it never sits closer than planned
        pr = txt(floor(price, t["tick"], up=not long))
        cid = self.cid(t, "s")
        t["sl_try"] = cid
        self.save()
        p = dict(closePosition="true") if whole else dict(quantity=t["rest"], reduceOnly="true")
        try:
            ok = await self.algo(cid, symbol=t["symbol"], side="SELL" if long else "BUY", type="STOP_MARKET", triggerPrice=pr, **p)
        except ApiError as ex:
            print("stop refused:", ex, flush=True)
            return "now" if ex.code == -2021 else "fail"
        if not ok:
            return "fail"
        t["sl_ids"].append(cid)
        t["sl"], t["sl_price"] = cid, float(pr)
        self.save()
        return "ok"

    async def open(self, symbol, side, ref, stop):
        """Open one protected trade. Returns a short text describing what happened."""
        async with self.lock:
            why = self.blocked(side, symbol)
            if why:
                return "auto-trade nahi: " + why
            long = side == "LONG"
            risk = (ref - stop) * (1 if long else -1)
            if risk <= 0:
                return "auto-trade nahi: price stop se guzar gayi"
            try:
                await self.balance()
                if any(x["symbol"] == symbol for x in self.st["open"]) or (await self.position(symbol))[0] != 0 \
                        or await self.call("GET", "/fapi/v1/openOrders", symbol=symbol):
                    return "auto-trade nahi: is coin par pehle se position ya order hai"
                qty, half, why = self.size(symbol, ref, risk)
                if why:
                    return "auto-trade nahi: " + why
                try:
                    await self.call("POST", "/fapi/v1/marginType", symbol=symbol, marginType="ISOLATED")
                except ApiError as ex:
                    if ex.code != -4046:                               # -4046: already isolated
                        raise
                await self.call("POST", "/fapi/v1/leverage", symbol=symbol, leverage=self.c["leverage"])
            except (ApiError, Unknown) as ex:
                return f"auto-trade nahi: {ex}"
            f = self.filters[symbol]
            t = dict(id=uuid.uuid4().hex[:10], symbol=symbol, side=side, qty=txt(qty), half=txt(half), rest=txt(qty - half),
                     stop=stop, tick=f["tick"], opened=time.time(), state="sending", sl=None, sl_ids=[], tp_ids=[], be=False, odd=0)
            t["entry_id"] = "bws" + t["id"] + "e"
            self.st["open"].append(t)
            self.save()                                                # recorded BEFORE sending: survives a crash
            try:
                await self.call("POST", "/fapi/v1/order", symbol=symbol, side="BUY" if long else "SELL", type="MARKET",
                                quantity=t["qty"], newClientOrderId=t["entry_id"], newOrderRespType="RESULT")
            except ApiError as ex:
                self.st["open"].remove(t)
                self.save()
                return f"auto-trade nahi: {ex}"
            except Unknown:
                pass                                                   # protect() finds out what happened
            return await self.protect(t)

    async def protect(self, t):
        """After sending the entry (or after a crash): find the fill, then put stop and targets."""
        fill = None
        for _ in range(6):
            try:
                o = await self.call("GET", "/fapi/v1/order", symbol=t["symbol"], origClientOrderId=t["entry_id"])
                if float(o["executedQty"]) > 0 and o["status"] in ("FILLED", "EXPIRED", "CANCELED", "EXPIRED_IN_MATCH"):
                    fill = o
                    break
                if o["status"] in ("EXPIRED", "CANCELED", "REJECTED"):
                    break
            except ApiError as ex:
                if ex.code != -2013:
                    print("entry lookup:", ex, flush=True)
            except Unknown:
                pass
            await asyncio.sleep(0.5)
        if not fill:
            try:
                amt, e = await self.position(t["symbol"])
            except (ApiError, Unknown):
                return "entry ka pata nahi chala, dobara dekha jayega"  # record stays; manage() retries
            if amt == 0:
                if time.time() - t["opened"] > 60:
                    self.st["open"].remove(t)
                    self.save()
                    return "entry fill nahi hui"
                return "entry ka pata nahi chala, dobara dekha jayega"
            # symbol was empty before, so this position is ours
            t["entry"], qty = e, abs(amt)
        else:
            t["entry"], qty = float(fill["avgPrice"]), float(fill["executedQty"])
        f = self.filters[t["symbol"]]
        q = floor(qty, f["step"])
        half = floor(q / 2, f["step"])
        t.update(qty=txt(q), half=txt(half), rest=txt(q - half), state="unprotected")
        self.save()
        sg = 1 if t["side"] == "LONG" else -1
        risk = sg * (t["entry"] - t["stop"])
        t["risk_usdt"] = max(risk, 0) * float(q)
        r = await self.set_stop(t, t["stop"]) if risk > 0 else "now"
        if r != "ok":
            await self.notify(f"{t['symbol']}: stop nahi laga, position foran band kar raha hun")
            await self.flatten(t, "stop nahi laga")
            return "stop nahi laga, position band ki"
        t["state"] = "open"
        self.save()
        close = "SELL" if sg > 0 else "BUY"
        t["tp1"], t["tp2"] = t["entry"] + sg * risk, t["entry"] + sg * 2.5 * risk
        for kind, px, extra in (("a", t["tp1"], dict(quantity=t["half"], reduceOnly="true")), ("b", t["tp2"], dict(closePosition="true"))):
            cid = self.cid(t, kind)
            t["tp_ids"].append(cid)
            self.save()
            try:
                if half <= 0 and kind == "a":
                    continue
                ok = await self.algo(cid, symbol=t["symbol"], side=close, type="TAKE_PROFIT_MARKET",
                                     triggerPrice=txt(floor(px, t["tick"], up=sg < 0)), **extra)
            except ApiError as ex:
                ok = False
                print("target refused:", ex, flush=True)
            if not ok:
                await self.notify(f"{t['symbol']}: target nahi laga (SL laga hua hai). TP{1 if kind == 'a' else 2}: {px:.6g}")
        msg = f"{t['side']} {t['symbol']} khul gayi @ {t['entry']:.6g}, SL {t['sl_price']:.6g}, TP1 {t['tp1']:.6g}, TP2 {t['tp2']:.6g}, risk ${t['risk_usdt']:.2f}"
        await self.notify(msg)
        return msg

    # ---------- watch open trades ----------
    async def manage(self):
        if not self.ready:
            if time.time() - self.warned > 60:
                self.warned = time.time()
                await self.connect()
            return
        async with self.lock:
            for t in list(self.st["open"]):
                try:
                    await self.manage_one(t)
                except (ApiError, Unknown) as ex:
                    print(f"manage {t['symbol']}: {ex}", flush=True)

    async def manage_one(self, t):
        if t["state"] in ("sending", "unprotected"):
            if t["state"] == "unprotected":
                if (await self.position(t["symbol"]))[0] == 0:
                    await self.finish(t)
                    return
                if t.get("closing"):
                    await self.flatten(t, t["closing"])
                    return
                # an interrupted attempt may have left orders behind: clear them, protect() places a full set
                for c in [t.get("sl_try")] + t["tp_ids"]:
                    if c:
                        await self.cancel(c)
                t["tp_ids"] = []
            await self.protect(t)
            return
        amt, _ = await self.position(t["symbol"])
        long = t["side"] == "LONG"
        if amt == 0 or (amt > 0) != long:
            await self.finish(t)
            return
        if t.get("closing"):
            await self.flatten(t, t["closing"])
            return
        if time.time() - t["opened"] > self.c["max_hours"] * 3600:
            await self.flatten(t, "time exit")
            return
        # TP1 filled: first add the break-even stop, only then remove the old one
        if not t["be"] and Decimal(t["half"]) > 0 and abs(amt) <= float(t["rest"]) * 1.001:
            old = t["sl"]
            r = await self.set_stop(t, t["entry"], whole=False)
            if r == "now":
                await self.flatten(t, "breakeven")
            elif r == "ok":
                t["be"] = True
                self.save()
                await self.cancel(old)
                await self.notify(f"{t['symbol']}: TP1 hit, adhi band, SL ab entry {t['entry']:.6g} par")
            return                                                     # on failure the old stop is still there; retried next loop
        s = await self.algo_status(t["sl"])
        if s is None or s in ALIVE:
            t["odd"] = 0
            return
        t["odd"] += 1                                                  # triggered orders need a moment to fill
        if s in DEAD or s == "MISSING" or t["odd"] >= 3:
            await self.notify(f"{t['symbol']}: stop Binance par nahi mila, dobara laga raha hun")
            if await self.set_stop(t, t["entry"] if t["be"] else t["stop"], whole=not t["be"]) != "ok":
                await self.flatten(t, "stop gum ho gaya")
            t["odd"] = 0

    async def finish(self, t):
        for c in t["sl_ids"] + t["tp_ids"] + ([t["sl_try"]] if t.get("sl_try") else []):
            await self.cancel(c)
        pnl = 0.0
        for x in await self.call("GET", "/fapi/v1/income", symbol=t["symbol"], startTime=int(t["opened"] * 1000) - 5000, limit=1000):
            if x["incomeType"] in ("REALIZED_PNL", "COMMISSION", "FUNDING_FEE") and x["asset"] == "USDT":
                pnl += float(x["income"])
        await self.balance()
        why = t.get("closing") or ("TP1 ke baad" if t["be"] else "SL / TP / haath se band")
        self.st["open"].remove(t)
        self.st["closed"].append(dict(symbol=t["symbol"], side=t["side"], entry=t.get("entry"), pnl=pnl, why=why,
                                      opened=t["opened"], closed=time.time()))
        self.save()
        await self.notify(f"{t['symbol']} {t['side']} band: {pnl:+.3f} USDT ({why}), balance {self.st['balance']:.2f}")
        if sum(x["pnl"] for x in self.st["closed"]) <= -self.c["max_total_loss"]:
            await self.notify("Total loss limit poori. Bot ab nayi trade nahi lega.")

    def view(self):
        return dict(status=self.status, stop=os.path.exists(self.path("STOP")), balance=self.st["balance"],
                    start=self.st["start_balance"], open=[{k: t.get(k) for k in ("symbol", "side", "qty", "entry", "sl_price", "tp1", "tp2", "be", "state")}
                                                          for t in self.st["open"]],
                    closed=self.st["closed"][-30:][::-1], total=sum(x["pnl"] for x in self.st["closed"]))
