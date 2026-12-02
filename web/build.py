"""Build the GitHub Pages site into _site/ (usage: python web/build.py)."""
import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "_site")

shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(OUT)
for f in ("engine.py", "exchanges.py", "coldwatch.py", "scanner.py", "model.json"):
    shutil.copy(os.path.join(ROOT, f), OUT)
for f in ("web.py", "boot.js"):
    shutil.copy(os.path.join(ROOT, "web", f), OUT)
cfg = json.load(open(os.path.join(ROOT, "config.example.json"), encoding="utf8"))
# Solana's free public server refuses every request from a web page, so the website skips Solana wallets
cfg["cold_wallets"] = [w for w in cfg.get("cold_wallets", []) if w["chains"] != ["CT_501"]]
json.dump(cfg, open(os.path.join(OUT, "config.json"), "w", encoding="utf8"), indent=2)

html = open(os.path.join(ROOT, "dashboard.html"), encoding="utf8").read()
note = ('<div class="m" style="margin-top:6px">Online version: scan aap ke browser mein chalti hai, sirf jab tak ye page khula ho. '
        'Signal ke results isi browser mein save hote hain. Solana cold wallet sirf PC wale scanner mein dikhta hai. Ye financial advice nahi.</div>')
for old, new in (("<script>", '<script src="boot.js"></script>\n<script>'),
                 ('<div class="stats" id="stats"></div>', '<div class="stats" id="stats"></div>' + note)):
    assert html.count(old) == 1, old
    html = html.replace(old, new)
open(os.path.join(OUT, "index.html"), "w", encoding="utf8").write(html)
open(os.path.join(OUT, ".nojekyll"), "w").close()
print("built", sorted(os.listdir(OUT)))
