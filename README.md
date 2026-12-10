# llm-stock-test-refinement

Graduation project (İnönü University, Computer Engineering).

A two-layer system:

1. **Prediction layer** – produces buy / sell / hold signals for Borsa Istanbul (BIST) stocks from daily prices and technical indicators, and evaluates them with a walk-forward backtest that includes transaction costs.
2. **Test layer** – asks an LLM to write unit tests for the prediction layer's own code, measures their quality with mutation testing (mutmut), and feeds the surviving mutants back to the LLM until the mutation score stops improving. It compares three feedback formats (score only / changed line / full mutant code) and closed vs. open-source models.

## Project layout

```
app/          FastAPI service, settings, database schema
prediction/   data, indicators, model, signals, backtest   (owner: Eren)
testgen/      LLM client, test runner, mutation loop        (owner: Yusuf)
scripts/      one-off commands (e.g. init_db)
tests/        pytest suite
frontend/     BIST AI Lab React interface (from the Figma Make export)
```

## Getting started

### Local BIST AI Lab interface

Start the API from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.download_prices THYAO ASELS TUPRS BIMAS AKBNK XU100
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In a second terminal from the repository root (Node.js 20.19+ or 22.12+, pnpm):

```bash
pnpm --dir frontend install --frozen-lockfile
pnpm --dir frontend dev --port 5173
```

Open [BIST AI Lab](http://127.0.0.1:5173/) or the [API docs](http://127.0.0.1:8000/docs).
Vite proxies `/api` to port 8000. Set `BIST_API_ORIGIN` before starting Vite if
the API uses a different address. Prediction and experiment views use local
files and do not require PostgreSQL. They require downloaded CSVs for market
analysis; skip the download command when these files are already present.

The dashboard, price and indicator charts, probability cards, strategy curves
and CSV downloads use real API responses. The LLM Test Center reads the saved
files in `results/` and is read-only in the hosted app.

### Yerel demo (Windows/PowerShell)

Proje kök klasöründe tek komutla API'yi ve derlenmiş arayüzü başlatın:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start_demo.ps1
```

Betik `.venv` oluşturur, gerekli çalışma paketleri yoksa `requirements-app.txt`
dosyasından kurar, frontend'i derler ve FastAPI'yi tek süreç olarak çalıştırır.
İlk çalıştırmada eksik veya eski günlük fiyatlar Yahoo Finance'tan indirilebilir;
bu nedenle internet bağlantısı gerekir. Siteyi
[http://127.0.0.1:8000/#live](http://127.0.0.1:8000/#live), API dokümanlarını
[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) adresinden açın.
Durdurmak için PowerShell penceresinde `Ctrl+C` kullanın. Oracle, PostgreSQL,
LLM anahtarı veya ödeme bilgisi gerekmez. Yahoo'nun Borsa İstanbul verileri
gecikmeli olabilir.

### With Docker

```bash
docker build -t bist-ai-lab .
docker run --rm -p 8000:8000 \
  -e MARKET_DATA_DIR=/var/data \
  -e PREDICTION_RUNS_DIR=/var/data/runs \
  -v "$PWD/data:/var/data" \
  bist-ai-lab
```

The container serves both the built frontend and API. Open http://localhost:8000
or http://localhost:8000/docs. For the public HTTPS deployment, use the
instructions below.

### Without Docker

Requires Python 3.11+. Prediction and live-signal APIs use CSV files and do not
need PostgreSQL. The database health endpoint is available for local setups
that configure a database.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # set DATABASE_URL
python -m scripts.init_db
uvicorn app.main:app --reload
```

### LLM providers

Set `LLM_API_KEY` (and optionally `LLM_API_MODEL`) in `.env` for the closed model,
and run Ollama locally for open models (`ollama pull llama3.1:8b`). Quick check:

```bash
python -m scripts.llm_smoke openai
python -m scripts.llm_smoke ollama
```

### Tests

```bash
pytest
```

The suite uses in-memory SQLite, so it does not need PostgreSQL.

```bash
pnpm --dir frontend exec tsc --noEmit
pnpm --dir frontend build
```

### Prediction layer

Run a three-class buy/hold/sell baseline and next-open, long/cash backtest
from a local daily OHLCV CSV (no database or LLM required):

```bash
python -m prediction data/THYAO.csv --symbol THYAO.IS \
  --train-size 252 --test-size 21 --output-dir data/results/THYAO
```

Download completed daily data first if needed:

```bash
python -m scripts.download_prices THYAO ASELS TUPRS BIMAS AKBNK XU100
```

This exports class probabilities, accuracy/F1, fold boundaries, daily equity,
closed positions, orders and a complete UI JSON report. The FastAPI service also
exposes prediction endpoints under `/api` (see `/docs`); its reports persist under
`data/runs`. See
[prediction/README.md](prediction/README.md) for the CSV schema, indicator
conventions, execution timing, leakage controls and API usage.

## Workflow

- `main` is protected by habit: work on a branch (`feature/...`, `fix/...`) and open a pull request.
- The other person reviews before merge; CI must be green.
- Never commit `.env` or downloaded market data (`data/` is ignored).

## Canlı site

The public deployment uses one Oracle Cloud Always Free VM, Docker Compose and
Caddy. Choose only Always Free eligible resources; do not upgrade the tenancy
or create paid resources. The API container runs one Uvicorn worker; Compose
keeps one container running. Caddy terminates HTTPS and proxies the site and
`/api` to FastAPI. Market CSVs and prediction reports share a persistent Docker
volume.

### Public URL

The URL is `https://<public-ip-with-hyphens>.sslip.io`, for example a hostname
formed from the VM's public IPv4 address. `sslip.io` resolves that hostname to
the embedded address; Caddy requests and renews the HTTPS certificate
automatically. A custom domain can replace this address later.

### Deploy steps

1. Create an Always Free eligible OCI Ampere A1 VM in the tenancy's home region.
2. Allow inbound TCP 80 and 443 in the OCI network rules; restrict SSH (TCP 22)
   to the administrator's address.
3. Install Docker Engine and its Compose plugin, then clone this repository's
   `main` branch.
4. Create a server-side `.env` containing `SITE_ADDRESS=<hostname from the VM IP>`.
5. Start the services with `docker compose up -d --build`. Caddy exposes ports
   80/443; FastAPI stays on the private Compose network.
6. Verify `https://${SITE_ADDRESS}/health`, then inspect
   `https://${SITE_ADDRESS}/api/live/signals` and the browser's **Canlı Sinyaller** page.
7. Add an HTTP(S) monitor in UptimeRobot Free for `/health` with a 5-minute interval.

Compose sets these application values:

```text
MARKET_DATA_DIR=/var/data
PREDICTION_RUNS_DIR=/var/data/runs
BOOTSTRAP_MARKET_DATA=true
```

The `market_data` volume persists both paths. On startup, missing or older-than-
24-hour price files are downloaded for THYAO, ASELS, TUPRS, BIMAS, AKBNK and
XU100. The service then saves walk-forward analysis reports for available stock
files through `PredictionService`. Network and per-symbol evaluation errors are
logged and do not stop the API from starting. The daily post-close task refreshes
the files and reports. No PostgreSQL service or `LLM_API_KEY` is configured.

## Local paper portfolio (Stage 1)

The **Sanal Portföy** screen compares the existing three-class logistic
regression with Random Forest and scikit-learn's `HistGradientBoostingClassifier`.
The latter uses the already installed scikit-learn package; no XGBoost or new
runtime dependency is added. All models use the frozen `prediction` label,
features and execution assumptions through their public functions. The new
walk-forward adapter fits only on past labels, purges two rows before each
evaluation fold, and uses the same folds for every model and feature set.

The BIST 30 catalogue is the Borsa İstanbul constituent CSV snapshot dated
2026-12-04: [official constituent CSV](https://www.borsaistanbul.com/datum/hisse_endeks_ds.csv)
and [periodic review notice](https://www.borsaistanbul.com/duyuru/15598/bist-pay-endeksleri-donemsel-degisiklikleri).
Yahoo Finance daily-chart availability was checked for all 30 `.IS` symbols on
2026-12-04 using `range=5y`; all 30 returned daily history. Actual history
length varies by listing date (the shortest checked series contained 970 bars).
Missing local stock files are downloaded when a simulation is first requested and stored in
the ignored `data/` directory. BIST 30 constituents change periodically, so the
committed catalogue must be refreshed from the official source each review.

Market features use daily XU100, USD/TRY (`USDTRY=X`), Brent (`BZ=F`) and gold
(`GC=F`) history. Each contributes 1-day and 5-day returns plus 5- and 20-day
return volatility. To avoid time-of-day leakage, the aligned feature values are
lagged by one BIST session. The screen displays each source's latest date and
close and daily change. Current stock quotes use Yahoo's 1-minute chart when available, are
cached for 60 seconds, and may be delayed. On provider failure the page uses the latest successful Yahoo quote or the
latest local close and labels it as stale. The backtest uses the selected dates.
The next-session signal uses the most recent continuous series, applying the
partial session bar in memory. A recent missing session can be filled from
Yahoo's minute history for inference. The app labels gaps it cannot fill.
The fitted model is reused within a day as successive quotes arrive.

Next-session dates skip weekends and the official 2026 Borsa İstanbul equity
holidays. The currently known 2027 date is January 1. The UI labels dates after
2027-01-01 as unconfirmed until an official calendar is available
([Borsa İstanbul holidays](https://www.borsaistanbul.com/en/official-holidays)).

The virtual portfolio buys whole shares at the shown quote, charges the
backtest's default 10 bps commission and 5 bps slippage on entry, and keeps the
remaining virtual cash. AL/TUT/SAT predictions never place an order. Simulation
snapshots are stored in SQLite at `APP_DB_PATH` (default `data/app.db`); the
database and downloaded price history are local demo data and are not committed.

API routes are under `/api/paper`: `/stocks`, `/stocks/{symbol}/prepare`,
`/stocks/{symbol}/quote`, `/stocks/{symbol}/signal`,
`/models`, `/market-events`, and `/simulations`. The `/simulations` collection
stores the selected backtest, its equity curve, the six-model comparison, the
latest available signal, and the paper position snapshot.


### Local accounts (Stage 2)

Start the local API and frontend as documented above, then open **Sanal Portföy**.
Create an account with an email address and a password of at least eight
characters. Email delivery is not part of the local demo. Each account can list
and reopen its own saved simulations. Existing anonymous simulations stay in
SQLite and are not assigned to an account.

The same `APP_DB_PATH` file stores salted scrypt hashes, hashed session
identifiers and account-owned simulations. Sessions expire in 12 hours and
sign-out revokes the server session. Local HTTP uses an HttpOnly, SameSite=Lax
session cookie. Set `APP_SESSION_SECURE=true` when serving over HTTPS.
State-changing account and simulation requests send the token from
`GET /api/auth/csrf` in the `X-CSRF-Token` header. Sign-in attempts are limited
in a 15-minute window.

### Recent company developments

The paper portfolio reads curated KAP and news records from
`MARKET_DATA_DIR/developments.csv`. Copy `docs/examples/developments.csv`
there to try three sourced THYAO examples. Add new rows to keep the file current;
the application does not fetch or scrape publishers. Include the ticker,
publication time in ISO format, kind (`KAP` or `Haber`), title, source,
HTTPS link, verified fact and a conditional scenario.

The default window is 14 calendar days including today. The selector also
offers 7 and 30 days. Records older than the window or published after the
current Istanbul time are omitted. The scenarios provide research context
alongside the signal and are not model inputs.
