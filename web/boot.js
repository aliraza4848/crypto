// Loads Python in the browser and answers the dashboard's /api/state requests from it.
(function () {
  const PY = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
  const FILES = ["engine.py", "exchanges.py", "coldwatch.py", "scanner.py", "web.py", "model.json", "config.json"];
  const realFetch = window.fetch.bind(window);
  let state = null, model = null, boot = "Python load ho raha hai (pehli dafa 20 se 60 second)...";

  function waiting() {
    const z = { n: 0, wins: 0, sum: 0 };
    const o = { n: 0, win: 0, avgR: 0, lo: 0, hi: 0 };
    return {
      info: { status: boot, errors: 0, scanned: 0 }, market: {}, signals: [], watch: [], near: [], pumped: [], radar: [],
      open: [], closed: [], stats: { LONG: z, SHORT: z }, oos: model ? model.oos_side : { LONG: o, SHORT: o },
      span: model ? model.oos_span : ["-", "-"], cold: { events: [], holdings: [], status: "-" }
    };
  }

  window.fetch = async function (url, opts) {
    if (url === "/api/state") {
      let s;
      try { s = state ? JSON.parse(state()) : waiting(); } catch (e) { s = waiting(); s.info.status = "error: " + e; }
      return new Response(JSON.stringify(s), { headers: { "Content-Type": "application/json" } });
    }
    return realFetch(url, opts);
  };

  async function run() {
    model = await (await realFetch("model.json")).json();
    const s = document.createElement("script");
    s.src = PY + "pyodide.js";
    await new Promise((ok, bad) => { s.onload = ok; s.onerror = () => bad(new Error("Pyodide load nahi hua")); document.head.append(s); });
    const py = await loadPyodide({ indexURL: PY });
    boot = "numpy aur pandas load ho rahe hain...";
    await py.loadPackage(["numpy", "pandas"]);
    for (const f of FILES) py.FS.writeFile(f, await (await realFetch(f)).text());
    const saved = { cs_results: "results.json", cs_coldflow: "coldflow.json" };
    for (const k in saved) { const v = localStorage.getItem(k); if (v) py.FS.writeFile(saved[k], v); }
    const web = py.pyimport("web");
    web.start();
    state = () => web.state();
  }
  run().catch(e => { boot = "Load nahi hua: " + e.message + ". Page refresh karein."; console.error(e); });
})();
