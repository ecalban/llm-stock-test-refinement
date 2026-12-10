import numpy as np
import pandas as pd

from app.market_models import _market_features, compare_models, run_model_variant
from prediction.model import CLASSES


def make_prices(count=390, seed=19):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=count, name="date")
    close = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.015, count)))
    opening = close * np.exp(rng.normal(0, 0.004, count))
    return pd.DataFrame({
        "open": opening, "high": np.maximum(opening, close) * 1.01,
        "low": np.minimum(opening, close) * 0.99, "close": close,
        "adj_close": close, "volume": rng.integers(1000, 10000, count),
        "symbol": "THYAO.IS",
    }, index=dates)


def make_factors(prices):
    rng = np.random.default_rng(27)
    return {
        key: pd.Series(50 * np.exp(np.cumsum(rng.normal(0, 0.01, len(prices)))),
                       index=prices.index, name=key)
        for key in ("xu100", "usdtry", "brent", "gold")
    }


def test_all_models_compare_with_and_without_factors_on_same_dates():
    prices = make_prices()
    factors = make_factors(prices)
    result = compare_models(prices, factors, train_size=252, test_size=60,
                            start="2024-01-01", end=prices.index[-1].date(),
                            initial_cash=100_000)

    assert len(result["items"]) == 6
    assert len(result["runs"]) == 6
    spans = {(run["config"]["evaluation_start"], run["config"]["evaluation_end"])
             for run in result["runs"].values()}
    assert len(spans) == 1
    for run in result["runs"].values():
        for prediction in run["predictions"]:
            probabilities = [prediction[f"prob_{label}"] for label in CLASSES]
            assert all(0 <= probability <= 1 for probability in probabilities)
            assert np.isclose(sum(probabilities), 1)
        assert run["classification_metrics"]["samples"] > 0
        assert run["backtest"]["metrics"]["total_return"] is not None


def test_market_factors_are_lagged_before_each_bist_decision():
    prices = make_prices(90)
    close = pd.Series(np.arange(90, dtype=float) + 100, index=prices.index)
    features = _market_features(prices.index, {"usdtry": close})
    date = prices.index[50]
    previous_return = close.pct_change(fill_method=None).loc[prices.index[49]]

    assert features.loc[date, "usdtry_return_1"] == previous_return


def test_future_market_data_does_not_change_prediction_at_that_date():
    prices = make_prices()
    factors = make_factors(prices)
    before = run_model_variant(
        prices, factors, model_id="random_forest", with_market_factors=True,
        train_size=252, test_size=30, initial_cash=100_000,
    )
    chosen_date = before["predictions"][len(before["predictions"]) // 2]["date"]
    changed = {key: series.copy() for key, series in factors.items()}
    for series in changed.values():
        series.loc[pd.Timestamp(chosen_date):] *= 4
    after = run_model_variant(
        prices, changed, model_id="random_forest", with_market_factors=True,
        train_size=252, test_size=30, initial_cash=100_000,
    )
    first = next(row for row in before["predictions"] if row["date"] == chosen_date)
    second = next(row for row in after["predictions"] if row["date"] == chosen_date)

    assert [first[f"prob_{label}"] for label in CLASSES] == [
        second[f"prob_{label}"] for label in CLASSES
    ]



def test_latest_signal_reuses_daily_fit_when_only_partial_close_changes(monkeypatch):
    from app import market_models

    market_models.clear_model_cache()
    prices = make_prices()
    fitted = []
    actual_fit = market_models._fit_classifier

    def fit(model, features, labels):
        fitted.append((features.index[-1], labels.index[-1]))
        assert features.notna().all().all()
        return actual_fit(model, features, labels)

    monkeypatch.setattr(market_models, "_fit_classifier", fit)
    first = market_models.predict_latest(prices, {}, "logistic_signal", False)
    prices.loc[prices.index[-1], ["close", "adj_close"]] *= 0.995
    second = market_models.predict_latest(prices, {}, "logistic_signal", False)

    assert fitted == [(prices.index[-3], prices.index[-3])]
    assert first["date"] == second["date"] == str(prices.index[-1].date())
    assert first != second
