"""Walk-forward test: each month is predicted by a model trained only on EARLIER data. Then fit the final model.

A signal's R must be fully known before the test month starts (8-day purge), so no leakage.
"""
import json
import os

import numpy as np
import pandas as pd

import engine as E

HERE = os.path.dirname(os.path.abspath(__file__))
QUANTILES = (0.80, 0.90, 0.95)          # fixed in advance: take the top 20 / 10 / 5 %


def fit(X, y, w, l2=300.0):
    mean, std = X.mean(0), X.std(0) + 1e-9
    Z = np.clip((X - mean) / std, -3, 3)
    b, beta = 0.0, np.zeros(Z.shape[1])
    A = np.c_[Z, np.ones(len(Z))]
    P = np.diag(np.r_[np.full(Z.shape[1], l2), 0])
    th = np.r_[beta, b]
    for _ in range(12):
        p = 1 / (1 + np.exp(-A @ th))
        g = A.T @ (w * (y - p)) - P @ th
        H = (A * (w * p * (1 - p))[:, None]).T @ A + P
        th = th + np.linalg.solve(H, g)
    return dict(mean=mean.tolist(), std=std.tolist(), w=th[:-1].tolist(), b=float(th[-1]))


def score(m, X):
    Z = np.clip((X - np.array(m["mean"])) / np.array(m["std"]), -3, 3)
    return 1 / (1 + np.exp(-(Z @ np.array(m["w"]) + m["b"])))


def boot(d, n=2000):
    """90% interval of mean R, resampling whole DAYS: coins move together, so trades are not independent."""
    g = d.groupby((d.t // 86400000).astype(int)).R.agg(["sum", "size"]).to_numpy()
    if len(g) < 5:
        return np.nan, np.nan
    rs = np.random.default_rng(0).integers(0, len(g), (n, len(g)))
    v = g[rs, 0].sum(1) / g[rs, 1].sum(1)
    return np.percentile(v, 5), np.percentile(v, 95)


def stats(d):
    lo, hi = boot(d)
    return dict(n=len(d), win=float((d.R > 0).mean()), avgR=float(d.R.mean()), lo=float(lo), hi=float(hi),
                days=int((d.t // 86400000).nunique()))


if __name__ == "__main__":
    df = pd.read_pickle(os.path.join(HERE, "data", "_samples.pkl"))
    meta = json.load(open(os.path.join(HERE, "data", "_meta.json")))
    df = df[df.coin.map(lambda b: meta[b]["wallet"] and meta[b]["gate"] and meta[b]["venue"] == "perp")].reset_index(drop=True)   # Wallet coins tradable on Gate futures
    df["month"] = pd.to_datetime(df.t, unit="ms").dt.strftime("%y-%m")
    months = sorted(df.month.unique())
    tests = []
    for mth in months[6:]:
        te0 = df[df.month == mth]
        cut = te0.t.min() - 193 * 3600000
        for s in df.setup.unique():
            tr, te = df[(df.setup == s) & (df.t < cut)], te0[te0.setup == s].copy()
            if len(tr) < 300 or not len(te):
                continue
            m = fit(tr[E.feats(s)].to_numpy(), (tr.R > 0).to_numpy(float), np.ones(len(tr)))
            ptr = score(m, tr[E.feats(s)].to_numpy())
            te["p"] = score(m, te[E.feats(s)].to_numpy())
            te["rank"] = np.searchsorted(np.sort(ptr), te.p) / len(ptr)
            tests.append(te)
    oos = pd.concat(tests)
    print("OUT OF SAMPLE  months", months[6], "to", months[-1], " n", len(oos), " avgR all", round(oos.R.mean(), 3))
    res = {}
    for q in QUANTILES:
        d = oos[oos["rank"] >= q]
        print(f"\n== top {100 - q * 100:.0f}% ==", {k: round(v, 3) for k, v in stats(d).items()})
        print(d.groupby("month").R.agg(["size", "mean"]).round(2).T.to_string())
        for s, g in d.groupby("setup"):
            st = stats(g)
            res.setdefault(s, {})[str(q)] = st
            print(f"  {s:13s}", {k: round(v, 3) for k, v in st.items()})
    for nm, d in oos.assign(sh=oos.setup.isin(E.SHORTS)).groupby("sh"):
        print("\nSHORT" if nm else "\nLONG", "all", {k: round(v, 3) for k, v in stats(d).items()})
        for q in QUANTILES:
            print("  top", round(100 - q * 100), {k: round(v, 3) for k, v in stats(d[d["rank"] >= q]).items()})
    for sh in (False, True):
        print("ACTIVE", "SHORT" if sh else "LONG", "unfiltered", stats(oos[oos.setup.isin(E.ACTIVE) & (oos.setup.isin(E.SHORTS) == sh)]))
    side = lambda sh: stats(oos[(oos["rank"] >= 0.9) & oos.setup.isin(E.ACTIVE) & (oos.setup.isin(E.SHORTS) == sh)])
    out = dict(oos_side=dict(LONG=side(False), SHORT=side(True)), setups={}, features=E.FEATS, oos=res, oos_top10=stats(oos[oos["rank"] >= 0.9]),
               oos_span=[str(oos.month.min()), str(oos.month.max())])
    for s, g in df.groupby("setup"):
        m = fit(g[E.feats(s)].to_numpy(), (g.R > 0).to_numpy(float), np.ones(len(g)))
        p = score(m, g[E.feats(s)].to_numpy())
        m["grid"] = np.quantile(p, np.linspace(0, 1, 101)).tolist()
        m["q"] = {str(q): float(np.quantile(p, q)) for q in QUANTILES}
        out["setups"][s] = m
    json.dump(out, open(os.path.join(HERE, "model.json"), "w"))
