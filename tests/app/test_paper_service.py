from app.paper_service import virtual_position
from app.paper_store import PaperStore


def test_virtual_portfolio_uses_whole_shares_and_entry_costs():
    result = virtual_position(10_000, 1_900, commission_bps=10, slippage_bps=5)

    assert result["shares"] == 5
    assert result["entry_commission_and_slippage"] == 15.0
    assert result["cash"] == 485.0
    assert result["total_value"] == 9_985.0
    assert result["profit_loss"] == -15.0
    assert result["return_pct"] == -0.0015


def test_simulation_history_persists_in_local_sqlite(tmp_path):
    store = PaperStore(tmp_path / "data" / "paper.db")
    saved = store.save({"symbol": "THYAO.IS", "model": "logistic_signal", "value": 42})

    assert store.get(saved["id"]) == saved
    assert store.list() == [saved]
    assert (tmp_path / "data" / "paper.db").is_file()


def test_virtual_portfolio_rejects_cash_that_cannot_buy_one_share():
    try:
        virtual_position(1, 100, commission_bps=10, slippage_bps=5)
    except ValueError as exc:
        assert "tam adet" in str(exc)
    else:
        raise AssertionError("less than one share was accepted")



def test_simulation_signal_uses_latest_session_independently_of_backtest(tmp_path, monkeypatch):
    import pandas as pd

    from app import paper_service

    price_dates = pd.to_datetime(["2026-11-02", "2026-12-03"])
    daily = pd.DataFrame(index=price_dates)
    latest = pd.DataFrame(index=price_dates.append(pd.DatetimeIndex(["2026-12-04"])))
    quote = {"symbol": "THYAO.IS", "price": 100, "as_of": "2026-12-04T13:15:00+03:00",
             "stale": False, "bar": {"date": "2026-12-04", "market_open": True}}
    metrics = {"accuracy": .4, "majority_accuracy": .45}
    monkeypatch.setattr(paper_service, "ensure_stock_history", lambda *_: (daily, {"as_of": "2026-12-03"}))
    monkeypatch.setattr(paper_service, "load_market_factors", lambda *_: ({}, []))
    monkeypatch.setattr(paper_service, "extend_with_recent_sessions", lambda *_: (latest, None))
    monkeypatch.setattr(paper_service, "current_quote", lambda *_, **__: quote)

    def comparison(prices, factors, **options):
        assert prices is daily
        assert options["end"] == "2026-11-02"
        return {"items": [], "runs": {"logistic_signal:market": {
            "config": {"model_name": "Lojistik Regresyon"},
            "classification_metrics": metrics, "backtest": {"metrics": {"total_return": .1}},
        }}}

    def predict(prices, *_):
        assert prices is latest
        return {"date": "2026-12-04", "action": "hold",
                "prob_buy": .2, "prob_hold": .6, "prob_sell": .2}

    monkeypatch.setattr(paper_service, "compare_models", comparison)
    monkeypatch.setattr(paper_service, "predict_latest", predict)
    service = paper_service.PaperPortfolioService(tmp_path, tmp_path / "paper.db")
    result = service.run_simulation(symbol="THYAO", model="logistic_signal",
                                    start="2025-01-01", end="2026-11-02", initial_cash=10_000)
    assert result["signal"]["target_session"] == "2026-12-07"
    assert result["signal"]["provisional"] is True
    assert result["signal"]["as_of"] == quote["as_of"]
    assert result["backtest"]["metrics"]["total_return"] == .1
