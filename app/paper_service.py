"""Application service for model comparisons and virtual BIST portfolios."""

from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import pandas as pd

from app.bist30 import BIST30, BIST30_AS_OF, BIST30_NAMES, BIST30_REVIEW_URL, BIST30_SOURCE_URL
from app.market_data import (
    MarketDataUnavailable, current_quote, ensure_stock_history, extend_with_recent_sessions,
    load_market_factors,
)
from app.market_calendar import next_bist_session
from app.market_models import MODEL_NAMES, compare_models, predict_latest
from app.paper_store import PaperStore, default_store_path
from prediction.data import load_prices, normalize_symbol

DEFAULT_COMMISSION_BPS = 10.0
DEFAULT_SLIPPAGE_BPS = 5.0


def virtual_position(initial_cash: float, price: float, *, commission_bps: float,
                     slippage_bps: float) -> dict:
    """Buy the maximum whole-share quantity and retain all fees and residual cash."""
    cash = Decimal(str(initial_cash))
    quote = Decimal(str(price))
    if not cash.is_finite() or cash <= 0 or not quote.is_finite() or quote <= 0:
        raise ValueError("Başlangıç parası ve fiyat pozitif olmalıdır.")
    total_bps = Decimal(str(commission_bps)) + Decimal(str(slippage_bps))
    fee = cash * total_bps / Decimal("10000")
    quantity = int((cash - fee) // quote)
    if quantity < 1:
        raise ValueError("Başlangıç tutarı seçilen hisseden en az bir tam adet almaya yetmiyor.")
    gross = quote * quantity
    residual = cash - fee - gross
    return mark_position({
        "initial_cash": float(cash), "shares": quantity, "entry_price": float(quote),
        "gross_position_value": _money(gross), "cash": float(residual),
        "entry_commission_and_slippage": _money(fee),
        "commission_bps": float(commission_bps), "slippage_bps": float(slippage_bps),
    }, price)


def _money(value: Decimal) -> float:
    return float(value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def mark_position(position: dict, price: float) -> dict:
    value = Decimal(position["shares"]) * Decimal(str(price))
    total = value + Decimal(str(position["cash"]))
    initial = Decimal(str(position["initial_cash"]))
    return {
        **position, "position_value": _money(value), "total_value": _money(total),
        "profit_loss": _money(total - initial), "return_pct": float((total - initial) / initial),
    }


class PaperPortfolioService:
    """Coordinate local price data, model reports, quotes and saved simulations."""

    def __init__(self, data_dir: Path, store_path: Path | None = None, *, owner_id: int | None = None):
        self.data_dir = Path(data_dir)
        self.store = PaperStore(store_path or default_store_path())
        self.owner_id = owner_id

    def stocks(self) -> dict:
        items = []
        for symbol, name in BIST30:
            path = self.data_dir / f"{symbol}.csv"
            items.append({"symbol": normalize_symbol(symbol), "ticker": symbol,
                          "name": name, "has_local_history": path.is_file()})
        return {"as_of": BIST30_AS_OF, "source_url": BIST30_SOURCE_URL,
                "review_url": BIST30_REVIEW_URL, "items": items}

    def prepare_stock(self, symbol: str) -> dict:
        frame, source = ensure_stock_history(self.data_dir, symbol)
        return {"symbol": normalize_symbol(symbol), "name": BIST30_NAMES[normalize_symbol(symbol)[:-3]],
                "rows": len(frame), "first_date": frame.index[0].date().isoformat(),
                "as_of": frame.index[-1].date().isoformat(), "source": source}

    def _quote(self, symbol: str, *, force: bool = False) -> dict:
        return current_quote(self.data_dir, symbol, force=force)

    def quote(self, symbol: str) -> dict:
        return self._quote(symbol)

    def latest_signal(self, symbol: str, model: str, with_market_factors: bool) -> dict:
        prices, _ = ensure_stock_history(self.data_dir, symbol)
        quote = self._quote(symbol)
        factors, _ = load_market_factors(self.data_dir) if with_market_factors else ({}, [])
        return self._signal(prices, factors, quote, model, with_market_factors, {})

    def _signal(self, prices, factors, quote, model, with_market_factors, metrics) -> dict:
        current, warning = extend_with_recent_sessions(quote["symbol"], prices, quote)
        prediction = predict_latest(current, factors, model, with_market_factors)
        day = pd.Timestamp(prediction["date"]).date()
        session = next_bist_session(day)
        quote_bar = quote.get("bar") or {}
        from_intraday = quote_bar.get("date") == prediction["date"]
        as_of = quote["as_of"] if from_intraday else f"{day.isoformat()}T18:10:00+03:00"
        return {
            **prediction, "model": model, "target_session": session["date"],
            "calendar_confirmed": session["calendar_confirmed"],
            "calendar_note": session["calendar_note"],
            "as_of": as_of, "provisional": from_intraday and quote_bar["market_open"],
            "stale": bool(warning or quote["stale"]),
            "warning": warning or (quote["message"] if quote["stale"] else None),
            "accuracy": metrics.get("accuracy"),
            "majority_accuracy": metrics.get("majority_accuracy"),
        }

    def run_simulation(
        self, *, symbol: str, model: str, start, end, initial_cash: float,
        with_market_factors: bool = True, train_size: int = 252, test_size: int = 21,
        commission_bps: float = DEFAULT_COMMISSION_BPS,
        slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    ) -> dict:
        ticker = normalize_symbol(symbol)
        base = ticker[:-3]
        if base not in BIST30_NAMES:
            raise ValueError("Bu hisse BIST 30 kataloğunda bulunmuyor.")
        if model not in MODEL_NAMES:
            raise ValueError("Seçilen model desteklenmiyor.")
        prices, price_source = ensure_stock_history(self.data_dir, base)
        factors, market_sources = load_market_factors(self.data_dir)
        options = {"start": start, "end": end, "train_size": train_size,
                   "test_size": test_size, "initial_cash": initial_cash,
                   "commission_bps": commission_bps, "slippage_bps": slippage_bps}
        comparison = compare_models(prices, factors, **options)
        feature_name = "market" if with_market_factors else "price"
        run_key = f"{model}:{feature_name}"
        selected = comparison["runs"][run_key]
        quote = self._quote(ticker)
        position = virtual_position(initial_cash, quote["price"],
                                    commission_bps=commission_bps,
                                    slippage_bps=slippage_bps)
        position.update({"entry_as_of": quote["as_of"], "quote": quote})
        signal = self._signal(prices, factors, quote, model, with_market_factors,
                              selected["classification_metrics"])
        snapshot = {
            "symbol": ticker, "name": BIST30_NAMES[base], "model": model,
            "model_name": selected["config"]["model_name"],
            "with_market_factors": with_market_factors,
            "start": str(start), "end": str(end), "initial_cash": float(initial_cash),
            "data_as_of": price_source["as_of"], "price_source": price_source,
            "quote": quote, "signal": signal,
            "portfolio": position,
            "backtest": selected["backtest"],
            "classification_metrics": selected["classification_metrics"],
            "comparison": comparison["items"], "market_events": market_sources,
            "disclaimer": "Sanal geçmiş simülasyonudur; yatırım tavsiyesi değildir.",
        }
        return self.store.save(snapshot, owner_id=self.owner_id)

    def history(self, *, limit: int = 50) -> list[dict]:
        snapshots = self.store.list(limit=limit, owner_id=self.owner_id)
        return [{
            "id": item["id"], "created_at": item["created_at"],
            "symbol": item["symbol"], "name": item["name"],
            "model": item["model"], "model_name": item["model_name"],
            "start": item["start"], "end": item["end"],
            "backtest": {"metrics": {"total_return": item["backtest"]["metrics"]["total_return"]}},
        } for item in snapshots]

    def simulation(self, identifier: str, *, refresh_quote: bool = True) -> dict:
        saved = self.store.get(identifier, owner_id=self.owner_id)
        if saved is None:
            raise FileNotFoundError("Kayıtlı simülasyon bulunamadı.")
        if refresh_quote:
            try:
                quote = self._quote(saved["symbol"])
                saved["quote"] = quote
                saved["portfolio"] = {**mark_position(saved["portfolio"], quote["price"]), "quote": quote}
                prices = load_prices(self.data_dir / f'{saved["symbol"][:-3]}.csv', symbol=saved["symbol"])
                factors, _ = load_market_factors(self.data_dir) if saved["with_market_factors"] else ({}, [])
                saved["signal"] = self._signal(prices, factors, quote, saved["model"],
                                               saved["with_market_factors"], saved["classification_metrics"])
            except (OSError, ValueError, MarketDataUnavailable):
                saved["signal"] = {**saved["signal"], "stale": True,
                                   "warning": "Güncel sinyal alınamadı. Kayıtlı sinyal gösteriliyor."}
        return saved

    def market_events(self) -> dict:
        _, sources = load_market_factors(self.data_dir)
        return {"items": sources}
