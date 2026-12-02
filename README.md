# Crypto scanner

Scans Binance Wallet (Alpha) coins on Binance USDT-M futures for support-bounce LONGs and after-pump SHORTs.
Signals only: it never places orders. A profitable edge is **not proven**; expect losses.

## Online

https://aliraza4848.github.io/crypto/ runs the same scanner in your browser (Pyodide) while the page is open.
Solana cold wallets are skipped there because Solana's free public server blocks browser requests.

## Setup

1. `pip install -r requirements.txt`
2. Copy `config.example.json` to `config.json`.
3. Run `run.bat` (or `python scanner.py`) and open http://127.0.0.1:8765

## Rebuild the model

`python download.py`, `python funding.py`, `python backtest.py`, `python train.py`
