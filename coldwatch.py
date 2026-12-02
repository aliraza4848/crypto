"""Which Binance Wallet coins are moving into Binance cold wallets.

Every 30 minutes the balance of every Binance Wallet token is read in each cold wallet.
A higher balance than last time = coins went into cold storage (lower = coins left it).
On EVM chains the sender is looked up from the token's transfer logs.
"""
import asyncio
import json
import os
import time

import aiohttp

HERE = os.path.dirname(os.path.abspath(__file__))
FILE = os.path.join(HERE, "coldflow.json")
TOKENS = "https://www.binance.com/bapi/defi/v1/public/wallet-direct/buw/wallet/cex/alpha/all/token/list"
RPC = {"56": "https://bsc-rpc.publicnode.com", "1": "https://ethereum-rpc.publicnode.com",
       "8453": "https://base-rpc.publicnode.com", "CT_501": "https://api.mainnet-beta.solana.com"}
CHAIN = {"56": "BSC", "1": "Ethereum", "8453": "Base", "CT_501": "Solana"}
SPL = ("TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA", "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb")
TRANSFER = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"
MIN_USD = 1000                    # smaller changes are ignored
EVERY = 1800


def pad(a):
    return "0x" + "0" * 24 + a[2:].lower()


class ColdWatch:
    def __init__(self, session, wallets, notify):
        self.s, self.wallets, self.notify = session, wallets, notify
        try:
            self.st = json.load(open(FILE, encoding="utf8"))
        except FileNotFoundError:
            self.st = dict(bal={}, block={}, events=[], last=0)
        self.holdings, self.status = [], "starting"

    def save(self):
        with open(FILE + ".tmp", "w", encoding="utf8") as f:
            json.dump(self.st, f)
        os.replace(FILE + ".tmp", FILE)

    async def rpc(self, chain, body):
        async with self.s.post(RPC[chain], json=body, timeout=aiohttp.ClientTimeout(total=60)) as r:
            r.raise_for_status()
            return await r.json(content_type=None)

    async def evm_balances(self, chain, wallet, toks):
        out = {}
        for i in range(0, len(toks), 150):
            part = toks[i:i + 150]
            body = [dict(jsonrpc="2.0", id=j, method="eth_call",
                         params=[dict(to=t["contractAddress"], data="0x70a08231" + pad(wallet)[2:]), "latest"])
                    for j, t in enumerate(part)]
            res = await self.rpc(chain, body)
            if not isinstance(res, list):
                raise RuntimeError(f"{chain} rpc: {str(res)[:80]}")
            for x in res:
                v = x.get("result")
                if v and v != "0x":
                    t = part[x["id"]]
                    out[t["contractAddress"].lower()] = int(v, 16) / 10 ** int(t["decimals"])
                elif "error" in x:
                    raise RuntimeError(f"{chain} rpc error")      # never mistake a failed read for a zero balance
        return out

    async def sol_balances(self, wallet, toks):
        mints = {t["contractAddress"] for t in toks}
        out = {}
        for prog in SPL:
            r = await self.rpc("CT_501", dict(jsonrpc="2.0", id=1, method="getTokenAccountsByOwner",
                                              params=[wallet, {"programId": prog}, {"encoding": "jsonParsed"}]))
            if "result" not in r:
                raise RuntimeError(f"solana: {str(r.get('error'))[:80]}")
            for a in r["result"]["value"]:
                i = a["account"]["data"]["parsed"]["info"]
                if i["mint"] in mints:
                    out[i["mint"].lower()] = out.get(i["mint"].lower(), 0) + float(i["tokenAmount"]["uiAmount"] or 0)
        return out

    async def senders(self, chain, wallet, token, since):
        """Who sent this token to the cold wallet since block `since` (EVM only)."""
        try:
            n = int((await self.rpc(chain, dict(jsonrpc="2.0", id=1, method="eth_blockNumber", params=[])))["result"], 16)
            who = {}
            for a in range(max(since, n - 40000), n + 1, 9000):
                r = await self.rpc(chain, dict(jsonrpc="2.0", id=1, method="eth_getLogs", params=[dict(
                    address=token, fromBlock=hex(a), toBlock=hex(min(a + 8999, n)), topics=[TRANSFER, None, pad(wallet)])]))
                for x in r.get("result") or []:
                    s = "0x" + x["topics"][1][-40:]
                    who[s] = who.get(s, 0) + 1
            return sorted(who, key=lambda k: -who[k])[:3]
        except Exception:
            return []

    async def blocknum(self, chain):
        r = await self.rpc(chain, dict(jsonrpc="2.0", id=1, method="eth_blockNumber", params=[]))
        return int(r["result"], 16)

    async def run_once(self):
        async with self.s.get(TOKENS, timeout=aiohttp.ClientTimeout(total=30)) as r:
            data = (await r.json(content_type=None))["data"]
        toks = [t for t in data if t.get("contractAddress") and t["chainId"] in RPC and not t.get("stockState") and not t.get("rwaInfo")]
        now, holdings, events, errors = time.time(), [], [], 0
        for w in self.wallets:
            for chain in w["chains"]:
                mine = [t for t in toks if t["chainId"] == chain]
                key = f"{chain}:{w['address'].lower()}"
                try:
                    if chain == "CT_501":
                        bal = await self.sol_balances(w["address"], mine)
                    else:
                        block = await self.blocknum(chain)
                        bal = await self.evm_balances(chain, w["address"], mine)
                except Exception as ex:
                    errors += 1
                    print("coldwatch", key, ex, flush=True)
                    continue
                prev = self.st["bal"].get(key)
                by = {t["contractAddress"].lower(): t for t in mine}
                for addr, amt in bal.items():
                    t = by[addr]
                    usd = amt * float(t["price"] or 0)
                    if usd >= MIN_USD:
                        holdings.append(dict(coin=t["symbol"], name=t["name"], chain=CHAIN[chain], wallet=w["name"], amount=amt, usd=usd,
                                             chg24=float(t["percentChange24h"] or 0), supply=amt / max(float(t["circulatingSupply"] or 0), 1e-9) * 100))
                if prev is not None:
                    for addr in set(bal) | set(prev):
                        d = bal.get(addr, 0) - prev.get(addr, 0)
                        t = by.get(addr)
                        if not t or abs(d) * float(t["price"] or 0) < MIN_USD:
                            continue
                        e = dict(t=now, coin=t["symbol"], chain=CHAIN[chain], wallet=w["name"], dir="IN" if d > 0 else "OUT",
                                 amount=abs(d), usd=abs(d) * float(t["price"] or 0), price=float(t["price"] or 0),
                                 supply=abs(d) / max(float(t["circulatingSupply"] or 0), 1e-9) * 100, since=self.st["last"], frm=[])
                        if d > 0 and chain != "CT_501" and key in self.st["block"]:
                            e["frm"] = await self.senders(chain, w["address"], t["contractAddress"], self.st["block"][key])
                        events.append(e)
                self.st["bal"][key] = bal
                if chain != "CT_501":
                    self.st["block"][key] = block
        for e in sorted(events, key=lambda e: -e["usd"]):
            if e["dir"] == "IN":
                await self.notify(f"COLD WALLET: {e['coin']} ({e['chain']}) ${e['usd']:,.0f} Binance cold wallet mein gaya "
                                  f"({e['supply']:.2f}% supply)")
        self.st["events"] = (events + self.st["events"])[:300]
        self.st["last"] = now
        self.holdings = sorted(holdings, key=lambda h: -h["usd"])
        self.status = f"{len(self.wallets)} wallets, {len(holdings)} coins" + (f", {errors} errors" if errors else "")
        self.save()

    async def loop(self):
        while True:
            try:
                await self.run_once()
            except Exception as ex:
                self.status = f"error: {type(ex).__name__}"
                print("coldwatch", ex, flush=True)
            await asyncio.sleep(EVERY)

    def view(self):
        return dict(status=self.status, last=self.st["last"], events=self.st["events"][:100], holdings=self.holdings[:60])
