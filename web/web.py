"""Runs scanner.py inside the browser (Pyodide).

The scanner code is used unchanged; only aiohttp is replaced by a small layer over the browser's fetch().
Results are kept in this browser's localStorage, so signal results and cold-wallet changes carry over between visits.
"""
import asyncio
import json
import sys
import types
from urllib.parse import urlencode

import js
from pyodide.http import pyfetch


class ClientError(Exception):
    pass


class ClientConnectionError(ClientError):
    pass


class ClientResponseError(ClientError):
    pass


class ClientTimeout:
    def __init__(self, total=None):
        self.total = total or 30


class Response:
    def __init__(self, status, headers, body):
        self.status, self.headers, self._body = status, headers, body

    async def json(self, content_type=None):
        return json.loads(self._body)

    def raise_for_status(self):
        if self.status >= 400:
            raise ClientResponseError(f"HTTP {self.status}")


class Call:
    def __init__(self, coro):
        self.coro = coro

    async def __aenter__(self):
        return await self.coro

    async def __aexit__(self, *_):
        return False


class Session:
    """Just enough of aiohttp.ClientSession for exchanges.py, scanner.py and coldwatch.py."""

    def get(self, url, params=None, timeout=None, headers=None):
        return Call(self.go("GET", url, params, None, timeout, headers))

    def post(self, url, json=None, timeout=None, headers=None):
        return Call(self.go("POST", url, None, json, timeout, headers))

    async def go(self, method, url, params, body, timeout, headers):
        if params:
            url += ("&" if "?" in url else "?") + urlencode(params)
        h = dict(headers or {})
        kw = dict(method=method, headers=h)
        if body is not None:
            h["Content-Type"] = "application/json"
            kw["body"] = json.dumps(body)
        try:
            r = await asyncio.wait_for(pyfetch(url, **kw), timeout.total if timeout else 30)
            text = await r.string()
        except (asyncio.TimeoutError, OSError, Exception) as ex:
            if isinstance(ex, ClientError):
                raise
            raise ClientConnectionError(str(ex)[:100]) from None
        try:
            hd = {k.lower(): v for k, v in dict(r.headers).items()}
        except Exception:
            hd = {}
        return Response(r.status, hd, text)


aiohttp = types.ModuleType("aiohttp")
web = types.ModuleType("aiohttp.web")
web.json_response = lambda d, **_: d
for name in ("Application", "AppRunner", "TCPSite", "FileResponse"):
    setattr(web, name, None)
for name, v in dict(ClientError=ClientError, ClientConnectionError=ClientConnectionError, ClientResponseError=ClientResponseError,
                    ClientTimeout=ClientTimeout, ClientSession=Session, web=web).items():
    setattr(aiohttp, name, v)
sys.modules["aiohttp"], sys.modules["aiohttp.web"] = aiohttp, web

import coldwatch  # noqa: E402
import scanner    # noqa: E402

KEEP = {"results.json": "cs_results", coldwatch.FILE: "cs_coldflow"}


def keeper(cls, path):
    original = cls.save

    def save(self):
        original(self)
        try:
            js.localStorage.setItem(KEEP[path], open(path, encoding="utf8").read())
        except Exception:
            pass                                    # storage full or blocked: the page still works
    cls.save = save


keeper(scanner.Scanner, "results.json")
keeper(coldwatch.ColdWatch, coldwatch.FILE)
SC = None


def start():
    global SC
    SC = scanner.Scanner(Session())
    for job in (SC.scan_loop(), SC.tick_loop(), SC.cold.loop()):
        asyncio.ensure_future(job)


def state():
    co = SC.api(None)
    try:
        co.send(None)
    except StopIteration as done:
        return json.dumps(done.value, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    raise RuntimeError("api() awaited something")
