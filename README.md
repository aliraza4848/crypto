# Crypto scanner

Scans Binance Wallet (Alpha) coins on Binance USDT-M futures for support-bounce LONGs and after-pump SHORTs.
Optional auto-trading (`executor.py`) with hard risk limits. A profitable edge is **not proven**; expect losses.

## Setup

1. `pip install -r requirements.txt`
2. Copy `config.example.json` to `config.json` and `keys.example.json` to `keys.json`.
3. Run `run.bat` (or `python scanner.py`) and open http://127.0.0.1:8765

Auto-trading is off by default. To enable it, set `auto_trade.mode` in `config.json` to `demo` or `live` and fill in
`keys.json` (futures permission only, withdrawals off). Never commit `keys.json` or `config.json`.
Create a file named `STOP` in this folder to block new trades.

## Rebuild the model

`python download.py`, `python funding.py`, `python backtest.py`, `python train.py`
