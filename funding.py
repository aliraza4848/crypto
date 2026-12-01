"""Download funding history and mark which coins exist on Gate.io futures (adds to data/_meta.json)."""
import asyncio
import json
import os
import time

import aiohttp
import numpy as np

from exchanges import BinancePerp, GateFutures

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


async def main(days=730):
    os.makedirs(os.path.join(DATA, "funding"), exist_ok=True)
    meta = json.load(open(os.path.join(DATA, "_meta.json")))
    async with aiohttp.ClientSession() as s:
        px, gt = BinancePerp(s), GateFutures(s)
        P, G = await px.tickers(), await gt.tickers()
        for b, v in meta.items():
            v["gate"] = b in G and b in P and abs(G[b]["price"] / P[b]["price"] - 1) < 0.05
        json.dump(meta, open(os.path.join(DATA, "_meta.json"), "w"))
        todo = [b for b, v in meta.items() if v["wallet"] and v["venue"] == "perp"]
        print(len(todo), "perp wallet coins,", sum(meta[b]["gate"] for b in todo), "on Gate futures")
        for b in todo:
            rows, start = [], int((time.time() - days * 86400) * 1000)
            while True:
                d = await px.get(px.B + "/fapi/v1/fundingRate", symbol=P[b]["sym"], startTime=start, limit=1000)
                rows += [[x["fundingTime"], float(x["fundingRate"])] for x in d]
                if len(d) < 1000:
                    break
                start = d[-1]["fundingTime"] + 1
                await asyncio.sleep(0.65)
            if rows:
                np.save(os.path.join(DATA, "funding", b + ".npy"), np.array(rows))
            await asyncio.sleep(0.65)                # endpoint limit: 500 requests / 5 min


asyncio.run(main())
