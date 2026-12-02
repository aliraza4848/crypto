"""Binance Wallet coin scanner -> LONG / SHORT signals on Binance futures. Signals only: no API keys, no orders.
Every signal is followed on real prices afterwards so its true result is recorded."""
import asyncio
import json
import os
import time
import traceback
from collections import deque

import aiohttp
import numpy as np
import pandas as pd
from aiohttp import web

import engine as E
from coldwatch import ColdWatch
from exchanges import Alpha, Binance, BinancePerp, universe

HERE = os.path.dirname(os.path.abspath(__file__))


def P(name):
    return os.path.join(HERE, name)


CFG = json.load(open(P("config.json"), encoding="utf8"))
MODEL = json.load(open(P("model.json"), encoding="utf8"))
HOUR = 3600
FEE = E.COST / 2                       # per side, same cost as the backtest
MAX_AGE_MIN = 20                       # a signal older than this is not traded
# Pump radar on 1-minute candles: last 3 minutes up >= 1.5%, volume >= 5x the normal minute, buyers >= 60%.
# Tested on 25h of data: it catches pumps as they start, but afterwards 28% went +3% first and 36% went -2% first.
RADAR_MOVE, RADAR_VOL, RADAR_BUY = 1.5, 5.0, 0.60


def load_state():
    try:
        return json.load(open(P("results.json"), encoding="utf8"))
    except FileNotFoundError:
        return dict(open=[], closed=[], cooldown={})


class Scanner:
    def __init__(self, session):
        self.s = session
        self.V = dict(spot=Binance(session), perp=BinancePerp(session), alpha=Alpha(session))
        self.st = load_state()
        self.cold = ColdWatch(session, CFG.get("cold_wallets", []), self.notify)
        self.U, self.zones = {}, {}
        self.signals, self.watch, self.near = [], [], []
        self.radar = self.st.setdefault("radar", [])
        self.hist, self.market, self.info = {}, {}, dict(status="starting", errors=0, scanned=0)
        self.funding, self.lock, self.pumped = {}, asyncio.Lock(), []

    def save(self):
        with open(P("results.json.tmp"), "w", encoding="utf8") as f:
            json.dump(self.st, f)
        os.replace(P("results.json.tmp"), P("results.json"))

    async def notify(self, text):
        print(text, flush=True)
        if CFG["telegram_token"] and CFG["telegram_chat_id"]:
            try:
                url = f"https://api.telegram.org/bot{CFG['telegram_token']}/sendMessage"
                async with self.s.post(url, json=dict(chat_id=CFG["telegram_chat_id"], text=text),
                                       timeout=aiohttp.ClientTimeout(total=10)) as r:
                    if r.status != 200:
                        print("telegram error", r.status)
            except Exception:
                print("telegram failed")

    # ---------- full scan, once per closed 1h candle ----------
    async def scan(self):
        self.info["status"] = "scanning"
        self.U = await universe(self.V["spot"], self.V["perp"], self.V["alpha"])
        U = {b: u for b, u in self.U.items() if b == "BTC" or u["vol24"] >= (2e5 if u["wallet"] else 1e6)}
        K, errors = {}, 0
        now_bar = int(time.time() * 1000) // E.BAR_MS * E.BAR_MS
        gate = asyncio.Semaphore(8)

        async def fetch(b, u):
            nonlocal errors
            try:
                async with gate:
                    k = await self.V[u["venue"]].klines(u["sym"], "1h", E.WINDOW)
                k = k[k[:, 0] < now_bar]                             # closed candles only
                if len(k) and k[-1, 0] == now_bar - E.BAR_MS:        # stale feed -> skip
                    K[b] = k
            except Exception:
                errors += 1

        await asyncio.gather(*(fetch(b, u) for b, u in U.items()))
        if "BTC" not in K or len(K) < 0.5 * len(U):
            raise RuntimeError(f"not enough fresh data ({len(K)}/{len(U)})")
        m = E.market_context(K["BTC"], pd.DataFrame({b: pd.Series(k[:, 4], index=k[:, 0]) for b, k in K.items()}))
        btc = K["BTC"][:, 4]
        self.market = dict(btc=float(btc[-1]), btc4=float(m["btc4"][-1]), btc24=float((btc[-1] / btc[-25] - 1) * 100),
                           breadth=float(m["breadth"][-1]))
        try:
            self.funding = await self.V["perp"].funding()
        except Exception:
            self.funding = {}
        found, zones = [], {}
        for b, k in K.items():
            u = U[b]
            if not u["wallet"] or u["venue"] != "perp" or len(k) < E.MIN_BARS:
                continue
            F = E.features(k, m)
            i = len(k) - 1
            zones[b] = dict(z=[z for z in E.zones(F, i, "s") if z[2] >= 3 and z[0] < F["c"][i]], atr=float(F["atr"][i]),
                            rsi=float(F["rsi"][i]), vr=float(F["vr"][i]), flow=float(F["flow"][i]),
                            lo72=float(F["l"][-72:].min()), hi72=float(F["h"][-72:].max()), e20=float(F["e20"][i]))
            best = None
            for setup, mask in E.candidates(F).items():
                p = E.build(F, i, setup) if mask[i] else None
                if not p:
                    continue
                if setup not in E.ACTIVE or setup not in MODEL["setups"]:
                    continue
                prob = E.predict(MODEL, setup, p["x"])
                sm = MODEL["setups"][setup]
                score = min(float(np.searchsorted(sm["grid"], prob)), 100)
                p.update(score=score, coin=b, dayvol=float(k[-24:, 5].sum()), grade="A" if prob >= sm["q"]["0.95"] else "B" if prob >= sm["q"]["0.9"] else "")
                if best is None or score > best["score"]:
                    best = p
            if best:
                found.append(best)
            await asyncio.sleep(0)
        self.zones = zones
        found.sort(key=lambda p: -p["score"])
        sig, watch = [], []
        for p in found[:40]:
            p["checks"] = await self.verify(p, U[p["coin"]])
            (sig if all(c[1] for c in p["checks"]) else watch).append(p)
        self.watch = [self.view(p) for p in watch[:25]]
        for p in sig:
            v = self.view(p)
            if not await self.track(p, v, U[p["coin"]]):
                continue
            self.signals.insert(0, v)
            await self.notify(f"{v['side']} {v['coin']} grade {v['grade']} - {v['setup']}  entry {v['entry']:.6g}  stop {v['stop']:.6g} "
                              f"({v['risk']:.1f}%)  TP1 {v['tp1']:.6g}  TP2 {v['tp2']:.6g}  size ${v['size']:.0f}  max leverage {v['lev']}x\nWajah: {v['why']}")
        self.signals = self.signals[:50]
        self.info.update(status="live", errors=errors, scanned=len(zones), last_scan=time.time(), found=len(found))
        print(f"scan: {len(zones)} wallet coins, {len(found)} setups, {len(sig)} passed, {errors} errors", flush=True)

    def why(self, p):
        x = p.get("x")
        if not x:
            return ""
        if p["side"] == "SHORT":
            return (f"72h mein {x['pump']:.0f}% pump, high se {x['offhigh']:.1f}%, RSI {x['rsi']:.0f}, volume {x['vr']:.1f}x, "
                    f"flow {x['flow']:+.2f}, neeche support tak {x['room_r']:.1f}R jagah")
        z = f"support {p['zone'][0]:.5g} - {p['zone'][1]:.5g} ({p['touches']} touches), " if p.get("zone") else ""
        return f"{z}RSI {x['rsi']:.0f}, volume {x['vr']:.1f}x, 4h trend {x['h1s']:+.1f}%, upar resistance tak {x['room_r']:.1f}R jagah"

    def view(self, p):
        """Levels as shown to the user. Size: lose about risk_per_trade_pct at the stop."""
        g = p.get("ratio", 1)
        loss = p["risk_pct"] / 100 + E.COST
        size = min(CFG["account_size"] * CFG["risk_per_trade_pct"] / 100 / loss, CFG["account_size"] * CFG["max_position_pct"] / 100)
        # liquidation must stay far beyond the stop
        return dict(side=p["side"], grade=p["grade"], size=size, lev=max(1, min(5, int(100 / (p["risk_pct"] * 3)))), coin=p["coin"], setup=E.SETUP_NAMES[p["setup"]], t=p["t"] + E.BAR_MS, entry=p["entry"] * g, stop=p["stop"] * g,
                    tp1=p["tp1"] * g, tp2=p["tp2"] * g, risk=p["risk_pct"], touches=p["touches"], score=p["score"], why=self.why(p),
                    checks=p["checks"], venue=self.V[self.U[p["coin"]]["venue"]].name)

    async def verify(self, p, u):
        """Every check must pass. Missing data counts as a FAIL, never a pass."""
        long = p["side"] == "LONG"
        ck = [("Model top 10%", p["grade"] != "", f"score {p['score']:.0f}/100"),
              ("24h volume", p["dayvol"] >= 1e6, f"${p['dayvol'] / 1e6:.1f}M"),
              ("On-chain liquidity", u.get("liq", 0) >= 5e5 and not u.get("offsell"), f"${u.get('liq', 0) / 1e6:.2f}M"),
              ("BTC not against", self.market["btc4"] > -1.5 if long else self.market["btc4"] < 1.5, f"{self.market['btc4']:+.1f}% / 4h")]
        age = (time.time() * 1000 - p["t"] - E.BAR_MS) / 60000
        ck.append(("Fresh", age <= MAX_AGE_MIN, f"{age:.0f} min"))
        try:
            bids, asks = await self.V[u["venue"]].book(u["sym"])
            bids, asks = np.array([x[:2] for x in bids], float), np.array([x[:2] for x in asks], float)
            bb, ba = float(bids[0, 0]), float(asks[0, 0])
            mid = (bb + ba) / 2
            bd = float(bids[bids[:, 0] > mid * 0.99].prod(1).sum())
            ad = float(asks[asks[:, 0] < mid * 1.01].prod(1).sum())
            p["fill"] = float(ba if long else bb)
            drift = (p["fill"] - p["entry"]) / (p["entry"] - p["stop"])
            ck += [("Spread", bool((ba - bb) / mid < 0.0015), f"{(ba - bb) / mid * 100:.3f}%"),
                   ("Order book", bool(min(bd, ad) >= 2e4 and (bd >= 0.7 * ad if long else ad >= 0.7 * bd)), f"buy ${bd / 1e3:.0f}k / sell ${ad / 1e3:.0f}k"),
                   ("Price not chased", bool(abs(drift) <= 0.3), f"{drift:+.2f}R")]
        except Exception:
            ck.append(("Order book", False, "no data"))
        if u.get("perp"):
            fr = self.funding.get(u["perp"])
            ck.append(("Funding not crowded", fr is not None and (fr < 0.05 if long else fr > -0.05), "no data" if fr is None else f"{fr:.3f}%"))
            try:
                oi = await self.V["perp"].oi_change(u["perp"])
            except Exception:
                oi = None
            ck.append(("Open interest", oi is not None and (oi > -8 if long else oi < 15), "no data" if oi is None else f"{oi:+.1f}% / 4h"))
        return ck

    # ---------- follow every signal to its real result ----------
    async def track(self, p, v, u):
        async with self.lock:
            st, key = self.st, p["coin"] + p["side"]
            if any(x["coin"] == p["coin"] for x in st["open"]) or st["cooldown"].get(key, 0) > time.time():
                return False
            sg = 1 if p["side"] == "LONG" else -1
            e = p["fill"]
            risk = sg * (e - p["stop"])
            st["open"].append(dict(coin=p["coin"], side=p["side"], grade=p["grade"], venue=u["venue"], sym=u["sym"], setup=v["setup"],
                                   ratio=1, entry=e, stop=p["stop"], risk=risk, tp1=e + sg * E.TP1_R * risk,
                                   tp2=e + sg * E.TP2_R * risk, left=1.0, R=-E.COST * e / risk, hit1=False, opened=time.time(),
                                   seen=int(time.time() * 1000), last=e))
            st["cooldown"][key] = time.time() + 8 * HOUR
            self.save()
            return True

    def step(self, x, t, o, h, l, c):
        """Advance one candle; stop assumed first. A short is a long on negated prices."""
        sg = 1 if x["side"] == "LONG" else -1
        if sg < 0:
            o, h, l, c = -o, -l, -h, -c
        e, stop, tp1, tp2 = (sg * x[k] for k in ("entry", "stop", "tp1", "tp2"))

        def fill(px, part):
            x["R"] += part * float(px - e) / x["risk"]
            x["left"] -= part

        if l <= stop:
            fill(min(stop, o), x["left"])
            return "breakeven stop" if x["hit1"] else "stop loss"
        if not x["hit1"] and h >= tp1:
            fill(tp1, 0.5)
            x["hit1"], x["stop"] = True, x["entry"]
            if c < e:
                fill(e, x["left"])
                return "breakeven stop"
        if x["hit1"] and h >= tp2:
            fill(tp2, x["left"])
            return "TP2"
        if t / 1000 - x["opened"] > E.MAX_HOLD * HOUR:
            fill(c, x["left"])
            return "time exit"
        return None

    async def manage(self):
        for x in list(self.st["open"]):
            gap = (time.time() * 1000 - x["seen"]) / 60000
            tf, ms = ("1m", 60000) if gap < 900 else ("15m", 900000) if gap < 13000 else ("1h", 3600000)
            try:
                k = await self.V[x["venue"]].klines(x["sym"], tf, min(1000, int(gap * 60000 / ms) + 3))
            except Exception:
                continue
            async with self.lock:
                done = None
                # only whole candles that started after the signal / after the last one processed
                for t, o, h, l, c in k[(k[:, 0] >= x["seen"]) & (k[:, 0] + ms <= time.time() * 1000)][:, :5].tolist():
                    x["seen"], x["last"] = int(t + ms), c
                    before = x["hit1"]
                    done = self.step(x, t, o, h, l, c)
                    if x["hit1"] and not before and not done:
                        await self.notify(f"{x['coin']} {x['side']}: TP1 hit. Adha close karein, stop entry par le aayen.")
                    if done:
                        break
                if done:
                    self.st["open"].remove(x)
                    self.st["closed"].append(dict(coin=x["coin"], side=x["side"], grade=x["grade"], setup=x["setup"], entry=x["entry"],
                                                  result=done, R=x["R"], opened=x["opened"], closed=time.time()))
                    await self.notify(f"{x['coin']} {x['side']} result: {done} {x['R']:+.2f}R")
                self.save()

    # ---------- fast loop: prices, pump radar, coins sitting on support ----------
    async def tick(self):
        spot, perp = await asyncio.gather(self.V["spot"].tickers(), self.V["perp"].tickers())
        T, now, near, pumped = dict(spot=spot, perp=perp), time.time(), [], []
        for b, u in self.U.items():
            if not u["wallet"] or u["venue"] != "perp":
                continue
            x = T[u["venue"]].get(b)
            if not x or x["price"] <= 0:
                continue
            u["vol_now"], u["chg_now"] = x["vol24"], x["chg24"]
            z = self.zones.get(b)
            if z and x["vol24"] > 1e6 and max(z["hi72"], x["price"]) / z["lo72"] >= 1.3 and x["price"] / z["lo72"] >= 1.2:
                top = max(z["hi72"], x["price"])
                pumped.append(dict(coin=b, price=x["price"], pump=(x["price"] / z["lo72"] - 1) * 100, off=(x["price"] / top - 1) * 100,
                                   rsi=z["rsi"], chg24=x["chg24"], funding=self.funding.get(u["perp"], 0), below=x["price"] < z["e20"], e20=z["e20"]))
            if z and x["vol24"] > 1e6:
                for lo, hi, n, _ in z["z"]:
                    if x["price"] >= lo and x["price"] - hi <= 0.8 * z["atr"]:
                        near.append(dict(coin=b, price=x["price"], lo=float(lo), hi=float(hi), touches=int(n),
                                         dist=max(0, (x["price"] / hi - 1) * 100), rsi=z["rsi"], vr=z["vr"], flow=z["flow"],
                                         chg24=x["chg24"]))
                        break
        self.near = sorted(near, key=lambda q: (-q["touches"], q["dist"]))[:25]
        self.pumped = sorted(pumped, key=lambda q: -q["pump"])[:20]
        self.info["tick"] = now

    async def radar_scan(self):
        """Read the last hour of 1-minute candles of every coin; alert when a pump is starting, and record what happened next."""
        coins = [(b, u) for b, u in self.U.items() if u["wallet"] and u["venue"] == "perp" and u.get("vol_now", u["vol24"]) >= 1e6]
        gate = asyncio.Semaphore(10)

        async def one(b, u):
            async with gate:
                try:
                    return b, u, await self.V["perp"].klines(u["sym"], "1m", 64)
                except Exception:
                    return b, u, None

        now, changed = time.time(), False
        for b, u, k in await asyncio.gather(*(one(b, u) for b, u in coins)):
            if k is None or len(k) < 64:
                continue
            t, o, h, l, c, v, tb = k.T
            for r in self.radar:                                 # outcome of earlier alerts on this coin
                if r["coin"] != b or r.get("done"):
                    continue
                for key, mins in (("15", 15), ("60", 60)):
                    m = (t >= r["bar"] + 60000) & (t < r["bar"] + 60000 + mins * 60000)
                    if m.any():
                        r["up" + key] = float((h[m].max() / r["price"] - 1) * 100)
                        r["dn" + key] = float((l[m].min() / r["price"] - 1) * 100)
                r["now"] = float((c[-1] / r["price"] - 1) * 100)
                if now - r["t"] > 61 * 60:
                    r["done"] = True
                changed = True
            base = float(np.median(v[-63:-3]))
            v3 = float(v[-3:].sum())                             # includes the minute still forming: faster alert
            vr = v3 / 3 / max(base, 1e-9)
            chg = float((c[-1] / o[-3] - 1) * 100)
            buy = float(np.nansum(tb[-3:]) / max(v3, 1e-9)) if not np.isnan(tb[-3:]).all() else 0.5
            if chg < RADAR_MOVE or vr < RADAR_VOL or buy < RADAR_BUY:
                continue
            if any(r["coin"] == b and now - r["t"] < 1800 for r in self.radar):
                continue
            hi24 = float(h.max())
            r = dict(coin=b, t=now, bar=float(t[-1]), price=float(c[-1]), chg=chg, vol=vr, buy=buy * 100,
                     chg24=float(u.get("chg_now", u.get("chg24", 0))), fund=self.funding.get(u["perp"]))
            self.radar.insert(0, r)
            changed = True
            await self.notify(f"PUMP RADAR {b}: {chg:+.1f}% 3 min mein, volume {vr:.0f}x, buyers {buy * 100:.0f}%, price {c[-1]:.6g}. "
                              f"Ye pump shuru hone ki khabar hai, aage jaane ki guarantee nahi.")
        del self.radar[200:]
        if changed:
            self.save()

    async def scan_loop(self):
        fails = 0
        while True:
            try:
                await self.scan()
                fails = 0
                await asyncio.sleep(HOUR - time.time() % HOUR + 8)
            except Exception as ex:
                fails += 1
                self.info["status"] = f"error: {ex}"
                traceback.print_exc()
                await asyncio.sleep(min(60 * fails, 300))

    async def tick_loop(self):
        while True:
            try:
                if self.U:
                    await self.tick()
                    await self.radar_scan()
                await self.manage()
            except Exception:
                traceback.print_exc()
            await asyncio.sleep(20)

    def radar_stats(self):
        d = [r for r in self.radar if r.get("done") and "up60" in r]
        if not d:
            return dict(n=0)
        return dict(n=len(d), up3=sum(r["up60"] >= 3 for r in d), dn2=sum(r["dn60"] <= -2 for r in d),
                    end=float(np.mean([r["now"] for r in d])))

    async def api(self, _):
        c = self.st["closed"]
        stats = {}
        for side in ("LONG", "SHORT"):
            d = [x["R"] for x in c if x["side"] == side]
            stats[side] = dict(n=len(d), wins=sum(r > 0 for r in d), sum=float(sum(d)))
        return web.json_response(dict(info=self.info, market=self.market, signals=self.signals, watch=self.watch, near=self.near,
                                      pumped=self.pumped, radar=self.radar[:60], radar_stats=self.radar_stats(), open=self.st["open"], closed=c[-40:][::-1],
                                      stats=stats, oos=MODEL["oos_side"], span=MODEL["oos_span"], account=CFG["account_size"],
                                      risk=CFG["risk_per_trade_pct"], cold=self.cold.view()))


async def home(_):
    return web.FileResponse(P("dashboard.html"))


async def main():
    async with aiohttp.ClientSession() as s:
        sc = Scanner(s)
        app = web.Application()
        app.router.add_get("/api/state", sc.api)
        app.router.add_get("/", home)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", CFG["port"]).start()
        print(f"Dashboard: http://127.0.0.1:{CFG['port']}", flush=True)
        await asyncio.gather(sc.scan_loop(), sc.tick_loop(), sc.cold.loop())


if __name__ == "__main__":
    if os.name == "nt":                     # keep Windows awake while the scanner runs
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
