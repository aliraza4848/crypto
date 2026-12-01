"""Collect every candidate signal in history with its real outcome -> data/_samples.pkl, then report."""
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import engine as E
from exchanges import good_base

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
NOT_CRYPTO = {"SPCXB", "EWYB", "DRAMB", "NBISB", "SOXLB", "SKHYB", "KORUB", "SNXXB", "SOXSB", "ANTB", "RWUSD"}


def load():
    D = {}
    for f in sorted(glob.glob(os.path.join(DATA, "*.npy"))):
        b = os.path.basename(f)[:-4]
        a = np.load(f)
        if good_base(b) and b not in NOT_CRYPTO and len(a) > 24 * 60:
            D[b] = a
    return D


def market(D):
    closes = pd.DataFrame({b: pd.Series(a[:, 4], index=a[:, 0]) for b, a in D.items()})
    return E.market_context(D["BTC"], closes)


def run_coin(args):
    b, k, m, fund = args
    F = E.features(k, m)
    out = []
    day_vol = pd.Series(k[:, 5]).rolling(24).sum().to_numpy()
    for setup, mask in E.candidates(F).items():
        next_ok = 0
        for i in np.flatnonzero(mask & (day_vol > 1e6)):
            if i < next_ok:
                continue
            p = E.build(F, i, setup)
            if not p:
                continue
            r = E.outcome(F, i, p)
            if not r:
                continue
            next_ok = i + 8
            # real funding paid (+) by a long / received by a short while the position was open
            fr = 0.0
            if fund is not None:
                a = p["t"] + E.BAR_MS
                w = (fund[:, 0] > a) & (fund[:, 0] <= a + r[1] * E.BAR_MS)
                fr = float(fund[w, 1].sum()) * (1 if p["side"] == "LONG" else -1)
            net = r[0] - fr * 100 / p["risk_pct"]
            out.append(dict(coin=b, setup=setup, i=i, t=p["t"], R=net, fund=fr * 100, bars=r[1], win=net > 0, side=p["side"], hit1=r[2],
                            risk=p["risk_pct"], **p["x"]))
    return out


if __name__ == "__main__":
    D = load()
    print(len(D), "coins")
    m = market(D)
    meta = json.load(open(os.path.join(DATA, "_meta.json")))
    FU = {b: np.load(f) for b in D if os.path.exists(f := os.path.join(DATA, "funding", b + ".npy"))}
    print(len(FU), "coins with funding history")
    rows = []
    with ProcessPoolExecutor() as ex:
        for r in ex.map(run_coin, [(b, k, m, FU.get(b)) for b, k in D.items()]):
            rows += r
    df = pd.DataFrame(rows).sort_values("t").reset_index(drop=True)
    df.to_pickle(os.path.join(DATA, "_samples.pkl"))
    df["month"] = pd.to_datetime(df.t, unit="ms").dt.strftime("%y-%m")
    df["qtr"] = pd.to_datetime(df.t, unit="ms").dt.to_period("Q").astype(str)
    g = df.groupby("setup").agg(n=("R", "size"), win=("win", "mean"), hit1=("hit1", "mean"), avgR=("R", "mean"), risk=("risk", "mean"))
    print(g.round(3))
    print(df.pivot_table(index="setup", columns="qtr", values="R", aggfunc="mean").round(2))
    b = D["BTC"]
    print(pd.Series(b[:, 4], index=pd.to_datetime(b[:, 0], unit="ms")).resample("QE").last())
