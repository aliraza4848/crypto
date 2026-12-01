"""Signal engine. The SAME code runs in the backtest and live, on closed 1h candles only.

Every value at bar i uses only data up to and including bar i's close (no look-ahead).
"""
import numpy as np
import pandas as pd

BAR_MIN = 60             # signal candle size in minutes
BAR_MS = BAR_MIN * 60000
ZONE_LOOKBACK = 480      # 20 days of 1h candles searched for support / resistance
PIVOT = 6                # candles on each side that define a swing point
MIN_BARS = 600
WINDOW = 1000            # live scans see at most this many candles

TP1_R, TP2_R = 1.0, 2.5  # half at TP1 (stop -> entry), rest at TP2
MAX_HOLD = 192           # 8 days
COST = 0.0025            # round trip: 0.1% fee each side + slippage


def ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def rma(x, n):
    return pd.Series(x).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


def rsi(c, n=14):
    d = np.diff(c, prepend=c[0])
    up, dn = rma(np.maximum(d, 0), n), rma(np.maximum(-d, 0), n)
    return 100 - 100 / (1 + up / np.maximum(dn, 1e-12))


def atr(h, l, c, n=14):
    pc = np.r_[c[0], c[:-1]]
    return rma(np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc))), n)


def ret(c, n):
    out = np.zeros(len(c))
    out[n:] = c[n:] / c[:-n] - 1
    return out


def htf(t, c, minutes):
    """Trend on a higher timeframe, mapped to base bars from CLOSED higher candles only.
    Returns (distance of close from EMA20 in %, EMA20 slope in %, RSI)."""
    ms = minutes * 60000
    bucket = (t // ms).astype(np.int64)
    last = np.r_[bucket[1:] != bucket[:-1], (t[-1] + BAR_MS) % ms == 0]   # last base bar of each bucket
    idx = np.flatnonzero(last)
    if len(idx) < 25:
        z = np.zeros(len(t))
        return z, z, z + 50
    hc = c[idx]
    e = ema(hc, 20)
    slope = np.r_[np.zeros(3), e[3:] / e[:-3] - 1] * 100
    r = rsi(hc)
    pos = np.searchsorted(idx, np.arange(len(t)), side="right") - 1
    ok = pos >= 0
    p = np.maximum(pos, 0)
    return (np.where(ok, (hc / e - 1)[p] * 100, 0), np.where(ok, slope[p], 0), np.where(ok, r[p], 50))


def features(k, market):
    """k: (n,7) kline array. market: dict from market_context() (aligned by timestamp)."""
    t, o, h, l, c, v, tb = k.T
    F = dict(t=t, o=o, h=h, l=l, c=c, v=v)
    F["atr"] = atr(h, l, c)
    F["rsi"] = rsi(c)
    s = pd.Series(c)
    F["e20"], F["e50"], F["e200"] = ema(c, 20), ema(c, 50), ema(c, 200)
    vs = pd.Series(v)
    base = vs.rolling(96).mean().shift(1).to_numpy()
    F["vr"] = v / np.maximum(base, 1e-9)                                # this candle vs 24h average
    F["vr4"] = vs.rolling(4).mean().to_numpy() / np.maximum(base, 1e-9)  # last hour vs 24h average
    sd = s.rolling(20).std()
    bw = 4 * sd / s.rolling(20).mean()
    F["bw_rank"] = bw.rolling(288).rank(pct=True).shift(1).to_numpy()   # low = squeeze before this candle
    rng = np.maximum(h - l, 1e-12)
    F["clv"] = (c - l) / rng                                            # close location: 1 = closed at high
    F["lwick"] = (np.minimum(o, c) - l) / rng
    F["body"] = (c - o) / np.maximum(F["atr"], 1e-12)
    buy = np.where(np.isnan(tb), 0.5, tb / np.maximum(v, 1e-9))
    F["buy"] = pd.Series(buy).rolling(4).mean().to_numpy()
    sgn = np.sign(c - o) * v
    F["flow"] = pd.Series(sgn).rolling(24).sum().to_numpy() / np.maximum(vs.rolling(24).sum().to_numpy(), 1e-9)
    F["r4"], F["r16"], F["r96"] = ret(c, 4) * 100, ret(c, 16) * 100, ret(c, 96) * 100
    F["r24"] = ret(c, 24) * 100
    F["pump"] = (pd.Series(h).rolling(72, min_periods=1).max().to_numpy() / pd.Series(l).rolling(72, min_periods=1).min().to_numpy() - 1) * 100
    F["offhigh"] = (c / pd.Series(h).rolling(72, min_periods=1).max().to_numpy() - 1) * 100
    F["uwick"] = (h - np.maximum(o, c)) / rng
    F["hh"] = pd.Series(h).rolling(192).max().shift(1).to_numpy()
    F["atrp"] = F["atr"] / c * 100
    F["h1d"], F["h1s"], F["h1r"] = htf(t, c, 4 * BAR_MIN)
    F["h4d"], F["h4s"], F["h4r"] = htf(t, c, 16 * BAR_MIN)
    pos = np.searchsorted(market["t"], t)
    pos = np.clip(pos, 0, len(market["t"]) - 1)
    for key in ("btc4", "btc16", "btc96", "btch4s", "btch1d", "breadth", "breadth_chg"):
        F[key] = market[key][pos]
    F["rs16"] = F["r16"] - F["btc16"]
    F["rs96"] = F["r96"] - F["btc96"]
    w = 2 * PIVOT + 1
    F["plow"] = (pd.Series(l).rolling(w, center=True).min() == l).to_numpy()
    F["phigh"] = (pd.Series(h).rolling(w, center=True).max() == h).to_numpy()
    return F


def market_context(btc, closes):
    """btc: BTC klines. closes: DataFrame (time x coin) of 15m closes -> BTC regime and market breadth."""
    t, c = btc[:, 0], btc[:, 4]
    m = dict(t=t, btc4=ret(c, 4) * 100, btc16=ret(c, 16) * 100, btc96=ret(c, 96) * 100)
    m["btch1d"], _, _ = htf(t, c, 4 * BAR_MIN)
    _, m["btch4s"], _ = htf(t, c, 16 * BAR_MIN)
    cl = closes.reindex(t)
    e = cl.ewm(span=80, adjust=False, min_periods=80).mean()
    up = (cl > e).where(cl.notna() & e.notna())
    b = up.mean(axis=1).astype(float).ffill().fillna(0.5).to_numpy() * 100
    m["breadth"] = b
    m["breadth_chg"] = b - np.r_[np.full(16, b[0]), b[:-16]][: len(b)]
    return m


def zones(F, i, kind):
    """Cluster confirmed swing points before bar i into price zones -> [(low, high, touches, last_idx)]."""
    a = max(0, i - ZONE_LOOKBACK)
    b = i - PIVOT                                      # a pivot is only known PIVOT bars later
    if b <= a:
        return []
    idx = a + np.flatnonzero(F["plow" if kind == "s" else "phigh"][a:b + 1])
    px = F["l" if kind == "s" else "h"][idx]
    tol = 0.6 * F["atr"][i]
    out = []
    for j in np.argsort(px):
        if out and px[j] - out[-1][0] <= 2 * tol and px[j] - out[-1][1] <= tol:
            z = out[-1]
            # touches close together are one visit, not two
            new = all(abs(idx[j] - q) >= 12 for q in z[3])
            z[1], z[2] = max(z[1], px[j]), z[2] + (1 if new else 0)
            z[3].append(idx[j])
        else:
            out.append([px[j], px[j], 1, [idx[j]]])
    return [(z[0], z[1], z[2], max(z[3])) for z in out]


SETUP_NAMES = dict(BOUNCE="Support Bounce", SWEEP="Liquidity Sweep + Reclaim", BREAKOUT="Squeeze Breakout",
                   IGNITION="Volume Ignition", PULLBACK="Trend Pullback", CAPITULATION="Capitulation Reversal",
                   TOP_REJECT="Pump Top Rejection", PUMP_BREAK="Pump Breakdown")
SHORTS = {"TOP_REJECT", "PUMP_BREAK"}
ACTIVE = {"BOUNCE", "SWEEP", "CAPITULATION"} | SHORTS      # only these become signals


def candidates(F):
    """Cheap vectorised pre-filters per setup. Returns {setup: bool array}."""
    c, o, l, h = F["c"], F["o"], F["l"], F["h"]
    green = c > o
    prevlow = pd.Series(l).rolling(3).min().to_numpy()
    liquid = (F["atrp"] > 0.15) & (F["atrp"] < 4)
    C = {}
    C["BOUNCE"] = liquid & green & (F["clv"] > 0.6) & (F["rsi"] < 55) & (F["vr"] > 1.0)
    C["SWEEP"] = liquid & green & (F["clv"] > 0.6) & (F["vr"] > 1.3) & (prevlow < pd.Series(l).rolling(48).min().shift(3).to_numpy())
    C["BREAKOUT"] = liquid & green & (F["clv"] > 0.65) & (c > F["hh"]) & (F["vr"] > 2) & (F["bw_rank"] < 0.6)
    C["IGNITION"] = liquid & green & (F["vr"] > 4) & (F["body"] > 1.0) & (F["clv"] > 0.7) & (F["r96"] < 12) & (c > F["e50"])
    C["PULLBACK"] = liquid & green & (F["h4s"] > 0.3) & (F["h1d"] > -1.5) & (prevlow <= F["e50"]) & (c > F["e20"]) & (F["e50"] > F["e200"]) & (F["vr"] > 1.2)
    C["CAPITULATION"] = liquid & green & (pd.Series(F["rsi"]).rolling(4).min().to_numpy() < 24) & (F["vr4"] > 1.8) & (F["clv"] > 0.6)
    # shorts: only after a big pump, and only once price has actually turned down
    red = c < o
    h6 = pd.Series(h).rolling(6).max().to_numpy()
    h72 = pd.Series(h).rolling(72).max().to_numpy()
    low72 = pd.Series(l).rolling(72).min().to_numpy()
    pumped = (h72 / low72 - 1 >= 0.30) & (h72 / c - 1 < 0.15) & (c / low72 - 1 >= 0.20) & (F["atrp"] > 0.15)
    prev_c, prev_e = np.r_[c[0], c[:-1]], np.r_[F["e20"][0], F["e20"][:-1]]
    C["TOP_REJECT"] = pumped & red & (h6 >= h72) & (F["clv"] < 0.35) & (F["vr"] > 1.3) & (c > F["e20"])
    C["PUMP_BREAK"] = pumped & red & (c < F["e20"]) & (prev_c >= prev_e) & (F["clv"] < 0.4)
    for k in C:
        C[k] = C[k] & (np.arange(len(c)) >= MIN_BARS - 1)
    return C


FEATS = ["rsi", "vr", "vr4", "bw_rank", "clv", "lwick", "body", "flow", "r4", "r16", "r96", "atrp", "h1d", "h1s",
         "h1r", "h4d", "h4s", "h4r", "btc4", "btc16", "btc96", "btch4s", "btch1d", "breadth", "breadth_chg", "rs16",
         "rs96", "e200d", "touches", "room_r", "risk_p", "hour_s", "hour_c", "log_vol"]


def feats(setup):
    return FEATS + ["r24", "pump", "offhigh", "uwick"] if setup in SHORTS else FEATS


def build_short(F, i, setup):
    c, a = F["c"][i], F["atr"][i]
    top = F["h"][max(0, i - 5): i + 1].max()
    risk = max(top + 0.35 * a - c, 1.3 * a, c * 0.008)
    if risk > c * 0.15 or risk > 5 * a:
        return None
    sup = [z for z in zones(F, i, "s") if z[1] < c - 0.2 * a and z[2] >= 2]
    room = (c - max(z[1] for z in sup)) / risk if sup else 6.0
    if room < 0.8:
        return None
    return dict(setup=setup, i=i, t=float(F["t"][i]), side="SHORT", entry=c, stop=c + risk, tp1=c - TP1_R * risk,
                tp2=c - TP2_R * risk, risk_pct=risk / c * 100, touches=0, room=room, x=row(F, i, setup, 0, room, risk))


def row(F, i, setup, touches, room, risk):
    c = F["c"][i]
    hr = (F["t"][i] / 3600000) % 24 * 2 * np.pi / 24
    x = {f: float(F[f][i]) for f in feats(setup) if f in F}
    x.update(e200d=(c / F["e200"][i] - 1) * 100, touches=touches, room_r=min(room, 6), risk_p=risk / c * 100,
             hour_s=np.sin(hr), hour_c=np.cos(hr),
             log_vol=np.log10(max(F["v"][max(0, i - 95): i + 1].sum(), 1)))
    return x


def build(F, i, setup):
    """Confirm setup at bar i and build the trade plan, or return None."""
    if setup in SHORTS:
        return build_short(F, i, setup)
    c, a = F["c"][i], F["atr"][i]
    recent_low = F["l"][max(0, i - 2): i + 1].min()
    sup = zones(F, i, "s")
    res = zones(F, i, "r")
    zone, touches = None, 0
    if setup in ("BOUNCE", "SWEEP"):
        best = None
        for lo, hi, n, last in sup:
            if n < 2 or last > i - 10:
                continue
            if setup == "BOUNCE":
                hit = lo - 0.4 * a <= recent_low <= hi + 0.4 * a and c > hi
            else:
                hit = recent_low < lo - 0.1 * a and recent_low > lo - 2.5 * a and c > lo
            if hit and c - hi < 1.8 * a and (best is None or n > best[2]):
                best = (lo, hi, n, last)
        if not best:
            return None
        zone, touches = best[:2], best[2]
        # the level must have held: no closes clearly below it since the last touch
        if setup == "BOUNCE" and (F["c"][best[3]: i + 1] < best[0] - 0.5 * a).any():
            return None
        stop = min(recent_low, best[0]) - 0.35 * a
    else:
        near = [z for z in sup if z[1] < c and c - z[0] < 4 * a]
        if near:
            z = max(near, key=lambda q: q[2])
            zone, touches = z[:2], z[2]
        stop = recent_low - 0.35 * a
        if setup in ("BREAKOUT", "IGNITION"):
            stop = max(stop, c - 3.0 * a)
    risk = c - stop
    risk = max(risk, 1.3 * a, c * 0.008)               # too-tight stops only feed fees and noise
    if risk > c * 0.08 or risk > 5 * a:
        return None
    stop = c - risk
    above = [z for z in res if z[0] > c + 0.2 * a and z[2] >= 2]
    room = (min(z[0] for z in above) - c) / risk if above else 6.0
    if setup != "BREAKOUT" and room < 0.8:
        return None
    return dict(setup=setup, i=i, t=float(F["t"][i]), side="LONG", entry=c, stop=stop, tp1=c + TP1_R * risk, tp2=c + TP2_R * risk,
                risk_pct=risk / c * 100, zone=zone, touches=int(touches), room=room,
                x=row(F, i, setup, touches, room, risk))


def outcome(F, i, p, half=True):
    """Simulate from the next candle. Stop is assumed hit first if a candle touches both. Returns net R, bars, tp1 hit."""
    o, h, l, c, stop0 = F["o"], F["h"], F["l"], F["c"], p["stop"]
    if p["side"] == "SHORT":                           # a short is a long on negated prices
        o, h, l, c, stop0 = -o, -l, -h, -c, -stop0
    n = len(c)
    if i + 1 >= n:
        return None
    entry = o[i + 1]
    risk = entry - stop0
    if risk <= 0:
        return None
    tp1, tp2, stop, got = entry + TP1_R * risk, entry + TP2_R * risk, stop0, 0.0
    hit1, end = False, min(n - 1, i + MAX_HOLD)
    if end - i < MAX_HOLD:
        return None                                    # not enough future data to judge
    cost = COST * abs(entry) / risk
    for j in range(i + 1, end + 1):
        if l[j] <= stop:
            px = min(stop, o[j])
            rem = 0.5 if hit1 else 1.0
            return got + rem * (px - entry) / risk - cost, j - i, hit1
        if not hit1 and h[j] >= tp1:
            hit1, got = True, 0.5 * TP1_R
            stop = entry
            if l[j] <= entry and j > i + 1 and c[j] < entry:
                return got - cost, j - i, True
        if hit1 and h[j] >= tp2:
            return got + 0.5 * TP2_R - cost, j - i, True
    rem = 0.5 if hit1 else 1.0
    return got + rem * (c[end] - entry) / risk - cost, end - i, hit1


# ---- probability model: weighted ensemble of logistic regressions, no external ML dependency ----
def predict(model, setup, x):
    m = model["setups"].get(setup)
    if not m:
        return None
    v = np.array([x[f] for f in feats(setup)])
    z = np.clip((v - np.array(m["mean"])) / np.array(m["std"]), -3, 3)
    return float(1 / (1 + np.exp(-(np.dot(z, m["w"]) + m["b"]))))
