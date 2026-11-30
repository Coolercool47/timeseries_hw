"""Chronological validation, forecasting models and error metrics for assignment 2."""

from itertools import product
import warnings

from catboost import CatBoostRegressor
import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from sales_data import WEEKLY_PERIOD


HORIZONS = {"daily": (1, 7, 31, 61), "weekly": (1, 4, 8), "monthly": (1, 2)}
NO_SEASON = (0, 0, 0, 0)
LAGS = {"daily": (1, WEEKLY_PERIOD, 2 * WEEKLY_PERIOD), "weekly": (1, 2, 4), "monthly": (1,)}
WINDOWS = {"daily": (WEEKLY_PERIOD, 4 * WEEKLY_PERIOD), "weekly": (4,), "monthly": (2,)}


def chronological_split(values, frequency):
    size = max(HORIZONS[frequency])
    if len(values) <= 2 * size:
        raise ValueError("Недостаточно данных для train, validation и test.")
    if (
        not isinstance(values.index, pd.DatetimeIndex)
        or values.index.freq is None
        or not values.index.is_monotonic_increasing
        or not values.index.is_unique
        or not np.isfinite(values).all()
    ):
        raise ValueError("Нужен полный ряд с регулярным возрастающим индексом.")
    return values.iloc[:-2 * size], values.iloc[-2 * size:-size], values.iloc[-size:]


def make_features(values, frequency):
    past = values.shift(1)
    features = pd.DataFrame({f"lag_{lag}": values.shift(lag) for lag in LAGS[frequency]})
    for window in WINDOWS[frequency]:
        features[f"mean_{window}"] = past.rolling(window).mean()
    if frequency in ("daily", "weekly"):
        window = WINDOWS[frequency][0]
        features[f"std_{window}"] = past.rolling(window).std()
    if frequency == "daily":
        features["weekday"] = values.index.day_of_week
    return features


def catboost_forecast(history, dates, frequency, depth, iterations):
    features = make_features(history, frequency).dropna()
    target = history.loc[features.index]
    if target.nunique() == 1:
        return pd.Series(target.iloc[0], index=dates, dtype=float)
    model = CatBoostRegressor(
        depth=depth,
        iterations=iterations,
        learning_rate=0.08,
        random_seed=42,
        thread_count=2,
        verbose=False,
        allow_writing_files=False,
    )
    cat_features = ["weekday"] if frequency == "daily" else None
    model.fit(features, target, cat_features=cat_features)

    extended = history.astype(float).copy()
    for date in dates:
        extended.loc[date] = np.nan
        next_features = make_features(extended, frequency).iloc[[-1]]
        extended.loc[date] = np.maximum(0, model.predict(next_features)[0])
    return extended.loc[dates]


def holt_forecast(history, dates, period):
    if history.nunique() == 1:
        return pd.Series(history.iloc[0], index=dates, dtype=float)
    model = ExponentialSmoothing(
        history,
        trend="add",
        seasonal="add" if period else None,
        seasonal_periods=period,
        initialization_method="estimated",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        fitted = model.fit()
    if fitted.mle_retvals.success:
        return fitted.forecast(len(dates)).reindex(dates)
    return None


def sarimax_forecast(history, dates, order, seasonal_order):
    trend = "c" if order[1] + seasonal_order[1] == 0 else "n"
    model = SARIMAX(history, order=order, seasonal_order=seasonal_order, trend=trend)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        fitted = model.fit(disp=False)
    if fitted.mle_retvals["converged"]:
        return fitted.forecast(len(dates)).reindex(dates)
    return None


def candidates(frequency):
    daily = frequency == "daily"
    max_order = 1 if frequency == "monthly" else 2
    orders = [(p, q) for p, q in product(range(max_order + 1), repeat=2) if p + q <= max_order]
    seasonal_orders = [
        (1, 0, 0, WEEKLY_PERIOD),
        (0, 0, 1, WEEKLY_PERIOD),
        (0, 1, 0, WEEKLY_PERIOD),
        (0, 1, 1, WEEKLY_PERIOD),
    ]
    if daily:
        arima_orders = [
            ((p, d, q), seasonal)
            for (p, q), d, seasonal in product(orders, (0, 1), seasonal_orders)
            if d + seasonal[1] <= 1
        ]
    else:
        arima_orders = [((p, 1, q), NO_SEASON) for p, q in orders]
    return {
        "Holt–Winters" if daily else "Holt": [(WEEKLY_PERIOD if daily else None,)],
        "ARMA": [((p, 0, q), NO_SEASON) for p, q in orders if p + q > 0],
        "SARIMA" if daily else "ARIMA": arima_orders,
        "CatBoost": [(1, 40)] if frequency == "monthly" else [(2, 80), (3, 160)],
    }


def forecast(name, params, history, dates, frequency):
    if name == "CatBoost":
        prediction = catboost_forecast(history, dates, frequency, *params)
    elif name in ("Holt–Winters", "Holt"):
        prediction = holt_forecast(history, dates, *params)
    else:
        prediction = sarimax_forecast(history, dates, *params)
    if prediction is None or not np.isfinite(prediction).all():
        return None
    return prediction.clip(lower=0)


def fit_and_forecast(frequency, train, validation, test_dates, model_names=None):
    history = pd.concat([train, validation])
    forecasts = {}
    selected = []
    configurations = candidates(frequency)
    if model_names is not None:
        configurations = {name: configurations[name] for name in model_names}
    for name, configs in configurations.items():
        scores = []
        for params in configs:
            prediction = forecast(name, params, train, validation.index, frequency)
            if prediction is not None:
                scores.append(((validation - prediction).abs().mean(), params))
        for mae, params in sorted(scores, key=lambda item: item[0]):
            prediction = forecast(name, params, history, test_dates, frequency)
            if prediction is not None:
                forecasts[name] = prediction
                selected.append({"Модель": name, "Параметры": params, "MAE validation": mae})
                break
        else:
            raise RuntimeError(f"Для модели {name} ({frequency}) не получен корректный прогноз.")
    return pd.DataFrame(forecasts, index=test_dates), selected


def evaluate(predicted, test, history, frequency):
    if not predicted.index.equals(test.index) or len(test) < max(HORIZONS[frequency]):
        raise ValueError("Индексы прогноза и факта должны совпадать и покрывать все горизонты.")
    if not np.isfinite(predicted.to_numpy()).all() or not np.isfinite(test).all():
        raise ValueError("Для расчёта метрик нужны конечные значения факта и прогноза.")

    scale_lag = WEEKLY_PERIOD if frequency == "daily" else 1
    scale = history.diff(scale_lag).abs().mean()
    errors = predicted.rsub(test, axis=0)
    rows = []
    for horizon in HORIZONS[frequency]:
        for name, error in errors.iloc[:horizon].items():
            mae = error.abs().mean()
            rows.append({
                "Горизонт": horizon,
                "Модель": name,
                "Дата шага h": test.index[horizon - 1].date(),
                "Факт на h": test.iloc[horizon - 1],
                "Прогноз на h": predicted[name].iloc[horizon - 1],
                "MAE": mae,
                "RMSE": np.sqrt(error.pow(2).mean()),
                "MASE": mae / scale if scale > 0 else np.nan,
            })
    return rows
