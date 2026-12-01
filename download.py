"""Download 1h history of the live universe for the backtest -> data/<BASE>.npy  (usage: python download.py [days])"""
import asyncio
import json
import os
import sys
import time

import aiohttp
import numpy as np

from exchanges import Alpha, Binance, BinancePerp, universe

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")


async def main(days=730, min_vol=1e6):
    os.makedirs(DATA, exist_ok=True)
    async with aiohttp.ClientSession() as s:
        V = dict(spot=Binance(s), perp=BinancePerp(s), alpha=Alpha(s))
        U = await universe(V["spot"], V["perp"], V["alpha"])
        # Wallet coins: any activity counts (avoid picking only today's hot coins); spot coins: 24h volume filter
        U = {b: u for b, u in U.items() if (u["vol24"] >= (2e5 if u["wallet"] else min_vol)) or b == "BTC"}
        print(len(U), "coins,", sum(u["wallet"] for u in U.values()), "Binance Wallet", flush=True)
        start = (time.time() - days * 86400) * 1000
        gate = asyncio.Semaphore(8)

        async def one(b, u):
            async with gate:
                parts, end = [], None
                while True:
                    k = await V[u["venue"]].klines(u["sym"], "1h", 1000, end)
                    if not len(k) or (end and k[-1, 0] > end):
                        break
                    parts.append(k)
                    end = k[0, 0] - 1
                    if k[0, 0] <= start or len(k) < 1000:
                        break
                a = np.concatenate(parts[::-1])[:-1]
                np.save(os.path.join(DATA, b + ".npy"), a[a[:, 0] >= start])

        r = await asyncio.gather(*(one(b, u) for b, u in U.items()), return_exceptions=True)
        json.dump({b: dict(wallet=u["wallet"], venue=u["venue"]) for b, u in U.items()}, open(os.path.join(DATA, "_meta.json"), "w"))
        print("errors:", sum(x is not None for x in r), [repr(x) for x in r if x][:3])


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]) if len(sys.argv) > 1 else 730))
