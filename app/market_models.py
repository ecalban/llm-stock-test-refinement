"""Leakage-safe model comparison using the frozen prediction package API."""

from collections import OrderedDict
from copy import deepcopy
import hashlib
import threading

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from threadpoolctl import threadpool_limits

from prediction.backtest import run_backtest
from prediction.data import validate_prices
from prediction.evaluation import evaluate_predictions
from prediction.features import build_class_target, build_features
from prediction.model import CLASSES, SignalModel
from prediction.reporting import backtest_report, records

MODEL_CATALOG = (
    {"id": "logistic_signal", "name": "Lojistik Regresyon", "available": True},
    {"id": "random_forest", "name": "Random Forest", "available": True},
    {"id": "hist_gradient_boosting", "name": "HistGradientBoosting", "available": True},
)
MODEL_NAMES = {model["id"]: model["name"] for model in MODEL_CATALOG}
FEATURE_SETS = (False, True)
_RUN_CACHE = OrderedDict()
_RUN_CACHE_LOCK = threading.Lock()
_RUN_CACHE_LIMIT = 96
_HISTOGRAM_LOCK = threading.Lock()


def _frame_hash(frame: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    digest.update(pd.util.hash_pandas_object(frame, index=True).values.tobytes())
    digest.update("|".join(map(str, frame.columns)).encode())
    return digest.hexdigest()


def _market_features(stock_index: pd.DatetimeIndex, factors: dict[str, pd.Series]) -> pd.DataFrame:
    """Align only prior-session market-factor values to each BIST decision date."""
    features = {}
    for name, raw in factors.items():
        series = pd.to_numeric(raw, errors="raise").astype(float).sort_index()
        series.index = pd.DatetimeIndex(series.index).normalize()
        returns = series.pct_change(fill_method=None)
        source = pd.DataFrame({
            f"{name}_return_1": returns,
            f"{name}_return_5": series.pct_change(5, fill_method=None),
            f"{name}_volatility_5": returns.rolling(5, min_periods=5).std(),
            f"{name}_volatility_20": returns.rolling(20, min_periods=20).std(),
        })
        aligned = source.reindex(stock_index, method="ffill").shift(1)
        features.update({column: aligned[column] for column in aligned.columns})
    return pd.DataFrame(features, index=stock_index)


def _feature_sets(prices: pd.DataFrame, factors: dict[str, pd.Series]):
    base = build_features(prices)
    market = _market_features(base.index, factors)
    all_features = pd.concat([base, market], axis=1).dropna()
    if all_features.empty:
        raise ValueError("not enough aligned price and market-factor history")
    return base.loc[all_features.index], all_features


def _new_classifier(model_id: str):
    if model_id == "logistic_signal":
        return SignalModel()
    if model_id == "random_forest":
        return RandomForestClassifier(
            n_estimators=160, min_samples_leaf=4, class_weight="balanced_subsample",
            random_state=0, n_jobs=1,
        )
    if model_id == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            max_iter=100, learning_rate=0.05, l2_regularization=1.0, random_state=0,
        )
    raise ValueError("unsupported model")


def _fit_classifier(model_id: str, train_x: pd.DataFrame, train_y: pd.Series):
    if train_y.nunique() == 1:
        return str(train_y.iloc[0])
    classifier = _new_classifier(model_id)
    if isinstance(classifier, HistGradientBoostingClassifier):
        # Training many small folds with all OpenMP threads is slower on a desktop.
        with _HISTOGRAM_LOCK, threadpool_limits(limits=1, user_api="openmp"):
            return classifier.fit(train_x, train_y)
    return classifier.fit(train_x, train_y)


def _predict_probabilities(model, test_x: pd.DataFrame) -> pd.DataFrame:
    output = pd.DataFrame(0.0, index=test_x.index, columns=list(CLASSES))
    if isinstance(model, str):
        output[model] = 1.0
        return output
    if isinstance(model, HistGradientBoostingClassifier):
        with _HISTOGRAM_LOCK, threadpool_limits(limits=1, user_api="openmp"):
            values = model.predict_proba(test_x)
    else:
        values = model.predict_proba(test_x)
    if isinstance(values, pd.DataFrame):
        return values.reindex(columns=list(CLASSES), fill_value=0.0)
    output.loc[:, model.classes_] = values
    return output


def _probabilities(model_id: str, train_x: pd.DataFrame, train_y: pd.Series,
                   test_x: pd.DataFrame) -> pd.DataFrame:
    return _predict_probabilities(_fit_classifier(model_id, train_x, train_y), test_x)


_SIGNAL_CACHE = OrderedDict()


def predict_latest(prices: pd.DataFrame, factors: dict[str, pd.Series],
                   model_id: str, with_market_factors: bool) -> dict:
    """Fit on known targets once per daily input, then score the latest session row."""
    base, extended = _feature_sets(prices, factors) if with_market_factors else (build_features(prices).dropna(), None)
    features = extended if with_market_factors else base
    latest = features.iloc[[-1]]
    labels = build_class_target(prices, neutral_band=0.003).dropna()
    train_x = features.iloc[:-1].loc[lambda frame: frame.index.isin(labels.index)]
    if len(train_x) < 252:
        raise ValueError("Güncel sinyal için en az 252 etiketli gözlem gerekli.")
    train_y = labels.loc[train_x.index]
    key = (prices.symbol.iloc[-1], latest.index[-1], model_id, with_market_factors,
           _frame_hash(train_x), _frame_hash(train_y.to_frame()))
    with _RUN_CACHE_LOCK:
        if key not in _SIGNAL_CACHE:
            _SIGNAL_CACHE[key] = _fit_classifier(model_id, train_x, train_y)
        model = _SIGNAL_CACHE[key]
        _SIGNAL_CACHE.move_to_end(key)
        while len(_SIGNAL_CACHE) > _RUN_CACHE_LIMIT:
            _SIGNAL_CACHE.popitem(last=False)
    probabilities = _predict_probabilities(model, latest).iloc[0]
    return {"date": latest.index[-1].date().isoformat(),
            "action": probabilities.loc[["hold", "buy", "sell"]].idxmax(),
            **{f"prob_{name}": float(probabilities[name]) for name in CLASSES}}


def _cache_key(prices: pd.DataFrame, factors: dict[str, pd.Series], model_id: str,
               with_market_factors: bool, start, end, train_size, test_size,
               neutral_band, initial_cash, commission_bps, slippage_bps) -> tuple:
    digest = hashlib.sha256(_frame_hash(prices).encode())
    for key in sorted(factors):
        digest.update(key.encode())
        digest.update(pd.util.hash_pandas_object(factors[key], index=True).values.tobytes())
    symbol = str(prices.symbol.iloc[0]) if "symbol" in prices else "UNKNOWN"
    return (symbol, prices.index[-1].date().isoformat(), digest.hexdigest(), model_id,
            with_market_factors, str(start), str(end), train_size, test_size,
            neutral_band, float(initial_cash), float(commission_bps), float(slippage_bps))


def run_model_variant(
    prices: pd.DataFrame,
    factors: dict[str, pd.Series],
    *,
    model_id: str,
    with_market_factors: bool,
    start=None,
    end=None,
    train_size: int = 252,
    test_size: int = 21,
    neutral_band: float = 0.003,
    initial_cash: float = 100_000.0,
    commission_bps: float = 10.0,
    slippage_bps: float = 5.0,
) -> dict:
    """Run the same purged expanding-window folds for every model/feature pair."""
    if model_id not in MODEL_NAMES:
        raise ValueError("unsupported model")
    data = validate_prices(prices)
    start_date = pd.Timestamp(start).normalize() if start is not None else None
    end_date = pd.Timestamp(end).normalize() if end is not None else None
    if start_date is not None and end_date is not None and start_date > end_date:
        raise ValueError("start must be on or before end")
    if end_date is not None:
        data = data.loc[:end_date]
    if data.empty:
        raise ValueError("no price data in requested period")
    key = _cache_key(data, factors, model_id, with_market_factors, start_date, end_date,
                     train_size, test_size, neutral_band, initial_cash,
                     commission_bps, slippage_bps)
    with _RUN_CACHE_LOCK:
        cached = _RUN_CACHE.get(key)
        if cached is not None:
            _RUN_CACHE.move_to_end(key)
            return deepcopy(cached)

    base, all_features = _feature_sets(data, factors)
    selected = all_features if with_market_factors else base
    target = build_class_target(data, neutral_band)
    start_index = int(selected.index.searchsorted(start_date)) if start_date is not None else 0
    first_test = max(train_size + 2, start_index)
    if len(selected) <= first_test:
        raise ValueError("not enough observations after warm-up, training and two-row purge")

    batches, folds = [], []
    for fold, first in enumerate(range(first_test, len(selected), test_size)):
        train_x = selected.iloc[:first - 2]
        test_x = selected.iloc[first:first + test_size]
        train_y = target.reindex(train_x.index)
        if train_y.isna().any():
            raise ValueError("training labels must be known before the prediction fold")
        probabilities = _probabilities(model_id, train_x, train_y, test_x)
        prediction = probabilities.rename(columns={name: f"prob_{name}" for name in CLASSES})
        prediction["predicted_class"] = probabilities.loc[:, ["hold", "buy", "sell"]].idxmax(axis=1)
        prediction["action"] = prediction["predicted_class"]
        prediction["actual_class"] = target.reindex(test_x.index)
        prediction["correct"] = prediction["predicted_class"].eq(prediction["actual_class"]).astype("boolean")
        prediction.loc[prediction.actual_class.isna(), "correct"] = pd.NA
        prediction["fold"] = fold
        prediction["close"] = data.close.reindex(test_x.index)
        prediction["model_name"] = model_id
        batches.append(prediction)
        folds.append({
            "fold": fold, "train_start": train_x.index[0], "train_end": train_x.index[-1],
            "test_start": test_x.index[0], "test_end": test_x.index[-1],
            "train_samples": len(train_x), "test_samples": len(test_x),
        })

    predictions = pd.concat(batches)
    classification = evaluate_predictions(predictions)
    backtest = run_backtest(
        data.loc[predictions.index], predictions.action, initial_cash=initial_cash,
        commission_bps=commission_bps, slippage_bps=slippage_bps,
    )
    config = {
        "model": model_id, "model_name": MODEL_NAMES[model_id],
        "market_factors": with_market_factors, "feature_names": list(selected.columns),
        "neutral_band": neutral_band, "train_size": train_size,
        "test_size": test_size, "purge_rows": 2, "initial_cash": initial_cash,
        "commission_bps": commission_bps, "slippage_bps": slippage_bps,
        "evaluation_start": predictions.index[0].date().isoformat(),
        "evaluation_end": predictions.index[-1].date().isoformat(),
        "source_as_of": data.index[-1].date().isoformat(),
    }
    report = {
        "config": config, "classification_metrics": classification,
        "backtest": backtest_report(backtest, config),
        "predictions": records(predictions, index=True),
        "folds": records(pd.DataFrame(folds)),
    }
    with _RUN_CACHE_LOCK:
        _RUN_CACHE[key] = deepcopy(report)
        _RUN_CACHE.move_to_end(key)
        while len(_RUN_CACHE) > _RUN_CACHE_LIMIT:
            _RUN_CACHE.popitem(last=False)
    return report


def compare_models(prices: pd.DataFrame, factors: dict[str, pd.Series], **options) -> dict:
    """Compare all three classifiers with and without factors on common folds."""
    rows, runs = [], {}
    for model in MODEL_CATALOG:
        for with_factors in FEATURE_SETS:
            result = run_model_variant(
                prices, factors, model_id=model["id"],
                with_market_factors=with_factors, **options,
            )
            key = f"{model['id']}:{'market' if with_factors else 'price'}"
            runs[key] = result
            metrics = result["backtest"]["metrics"]
            classification = result["classification_metrics"]
            rows.append({
                "model": model["id"], "model_name": model["name"],
                "market_factors": with_factors,
                "accuracy": classification["accuracy"],
                "majority_accuracy": classification["majority_accuracy"],
                "macro_f1": classification["macro_f1"],
                "total_return": metrics["total_return"],
                "sharpe_ratio": metrics["sharpe_ratio"],
                "max_drawdown": metrics["max_drawdown"],
                "closed_trade_count": metrics["closed_trade_count"],
            })
    return {"items": rows, "runs": runs}


def clear_model_cache() -> None:
    """Clear cached model results for isolated tests."""
    with _RUN_CACHE_LOCK:
        _RUN_CACHE.clear()
        _SIGNAL_CACHE.clear()
