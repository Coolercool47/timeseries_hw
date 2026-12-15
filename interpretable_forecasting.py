"""Global N-BEATSx forecasts and additive diagnostics for Online Retail."""

import holidays
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from neuralforecast.models import NBEATSx

from probabilistic_forecasting import BASELINE, fit_seasonal_naive, rolling_forecast
from sales_data import WEEKLY_PERIOD


MODEL = "N-BEATSx"
KEY = ["StockCode", "origin", "date"]
COMPONENTS = ["level", "trend", "seasonality", "calendar", "correction"]
LABELS = ["Уровень", "Тренд", "Сезонность", "Календарь", "Поправка до нуля"]


def holiday_features(dates, config):
    """Calendar known before each origin, shared by all product series."""
    calendar = holidays.country_holidays(
        config["country"], subdiv=config["subdivision"], years=dates.year.unique().tolist()
    )
    christmas = pd.to_datetime({"year": dates.year, "month": 12, "day": 25})
    days_left = (pd.DatetimeIndex(christmas) - dates).days
    return pd.DataFrame(
        {
            "bank_holiday": dates.isin(pd.to_datetime(list(calendar))),
            "before_christmas": (days_left > 0) & (days_left <= config["before_christmas"]),
        },
        index=dates,
        dtype="float32",
    )


def _batch(history, calendar):
    return {
        "insample_y": history.nan_to_num().unsqueeze(-1),
        "insample_mask": history.isfinite().float().unsqueeze(-1),
        "futr_exog": calendar,
        "hist_exog": None,
        "stat_exog": None,
    }


def fit_nbeatsx(history, calendar, context, horizon, settings, seed):
    """Sample complete target windows. Only the left side of the context can be padded."""
    torch.set_num_threads(settings["cpu_threads"])
    torch.manual_seed(seed)
    width = settings["hidden_size"]
    model = NBEATSx(
        h=horizon,
        input_size=context,
        futr_exog_list=list(calendar.columns),
        stack_types=["trend", "seasonality", "exogenous"],
        n_blocks=[1, 1, 1],
        mlp_units=[[width, width] for _ in range(3)],
        n_polynomials=settings["polynomial_degree"],
        n_harmonics=settings["harmonics"],
        scaler_type="identity",
        random_seed=seed,
    )
    scale = history.mean().clip(lower=1)
    target = torch.tensor(history.div(scale).to_numpy().T, dtype=torch.float32)
    features = torch.tensor(calendar.loc[history.index].to_numpy())
    # Window i starts with the last known day at i and forecasts i+1, ..., i+h.
    products, starts = torch.where(target[:, :-horizon].isfinite())
    padded = torch.nn.functional.pad(target, (context - 1, 0), value=float("nan"))
    past = padded.unfold(1, context, 1)
    future = target[:, 1:].unfold(1, horizon, 1)
    features = torch.nn.functional.pad(features, (0, 0, context - 1, 0))
    calendars = features.unfold(0, context + horizon, 1).transpose(1, 2)

    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    model.train()
    for _ in range(settings["steps"]):
        sample = torch.randint(len(products), (settings["batch_size"],))
        item, start = products[sample], starts[sample]
        batch = _batch(past[item, start], calendars[start])
        forecast = model(batch).squeeze(-1)
        loss = torch.nn.functional.l1_loss(forecast, future[item, start])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model.eval(), scale


@torch.no_grad()
def forecast_window(model, scale, history, calendar, origin):
    """Independently run the ordinary and decomposed forward passes in the same units."""
    context = history.iloc[-model.input_size:]
    dates = pd.date_range(origin, periods=model.h, name="date")
    if context.index[-1] + pd.Timedelta(days=1) != origin:
        raise ValueError("История должна заканчиваться за день до прогноза.")
    scale = scale.loc[context.columns]
    inputs = torch.tensor(context.div(scale).to_numpy().T, dtype=torch.float32)
    features = torch.tensor(calendar.loc[context.index.append(dates)].to_numpy())
    batch = _batch(inputs, features.expand(len(inputs), -1, -1))
    units = scale.to_numpy(dtype=float)[:, None]
    raw = model(batch).squeeze(-1).numpy() * units
    model.decompose_forecast = True
    try:
        parts = model(batch).numpy() * units[:, None, :]
    finally:
        model.decompose_forecast = False

    # All blocks see the calendar. A second forward pass measures the full response.
    without_flag = features.clone()
    without_flag[-model.h:, calendar.columns.get_loc("before_christmas")] = 0
    alternative = model(_batch(inputs, without_flag.expand(len(inputs), -1, -1)))
    raw_alternative = alternative.squeeze(-1).numpy() * units

    keys = pd.MultiIndex.from_product([context.columns, dates], names=["StockCode", "date"])
    result = pd.DataFrame(index=keys)
    result["origin"] = origin
    for name, contribution in zip(COMPONENTS[:-1], parts.transpose(1, 0, 2), strict=True):
        result[name] = contribution.ravel()
    result["correction"] = np.maximum(-raw.ravel(), 0)
    result[MODEL] = np.maximum(raw.ravel(), 0)
    result["without_christmas"] = np.maximum(raw_alternative.ravel(), 0)
    result["residual"] = result[COMPONENTS].sum(axis=1) - result[MODEL]
    np.testing.assert_allclose(parts[:, 0, 0], history.iloc[-1], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(parts.sum(axis=1), raw, rtol=1e-5, atol=1e-3)
    if not np.isfinite(result[COMPONENTS + [MODEL, "without_christmas"]]).all().all():
        raise ValueError("В прогнозе есть пропуски или бесконечные значения.")
    return result.reset_index()


def rolling_components(model, scale, panel, calendar, origins):
    windows = []
    for origin in origins:
        observed = panel.loc[panel.index < origin]
        frame = forecast_window(model, scale, observed, calendar, origin)
        dates = pd.date_range(origin, periods=model.h)
        frame["actual"] = panel.loc[dates].to_numpy().T.ravel()
        windows.append(frame)
    return pd.concat(windows, ignore_index=True)


def compare_to_baseline(forecasts, panel, training, origins, horizon, profile):
    """Reuse the original probabilistic baseline and require an exact key match."""
    predict = fit_seasonal_naive(training, horizon)
    reference = rolling_forecast(panel, origins, horizon, BASELINE, predict)
    joined = forecasts.merge(
        reference[KEY + ["P50", "actual"]], on=KEY, how="outer", validate="one_to_one",
        suffixes=("", "_reference"),
    )
    expected = len(training.columns) * len(origins) * horizon
    if len(joined) != expected or not joined.actual.eq(joined.actual_reference).all():
        raise ValueError("Наборы прогнозов или фактические продажи различаются.")
    joined = joined.drop(columns="actual_reference").rename(columns={"P50": BASELINE})
    joined["step"] = (joined.date - joined.origin).dt.days + 1
    joined["group"] = joined.StockCode.map(profile.group)
    denominator = training.diff(WEEKLY_PERIOD).abs().mean()
    joined["scale"] = joined.StockCode.map(denominator.where(denominator > 0))
    return joined


def point_errors(results):
    errors = results.melt(
        id_vars=KEY + ["group", "step", "actual", "scale"],
        value_vars=[BASELINE, MODEL], var_name="model", value_name="prediction",
    )
    errors["MAE"] = (errors.actual - errors.prediction).abs()
    errors["MASE"] = errors.MAE / errors.scale
    return errors


def plot_quality(by_product, by_step):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), layout="constrained")
    for row, metric in enumerate(["MAE", "MASE"]):
        spread, horizon = axes[row]
        for model, color in [(BASELINE, "#64748b"), (MODEL, "#00796b")]:
            series = by_product.xs(model, level="model")[metric].dropna()
            spread.ecdf(series, color=color, label=model)
            curve = by_step.xs(model, level="model")[metric]
            horizon.plot(curve.index, curve, marker="o", markersize=4, color=color, label=model)
        spread.set_xscale("symlog", linthresh=1)
        spread.set(xlabel=metric, ylabel="Доля товаров с ошибкой ≤ x", ylim=(0, 1.03), xlim=(0, None))
        horizon.set(xlabel="Шаг прогноза, дни", ylabel=metric, xticks=curve.index)
        for ax in (spread, horizon):
            ax.grid(alpha=0.2)
    axes[0, 0].set_title("Распределение средних ошибок по товарам")
    axes[0, 1].set_title("Средняя ошибка по шагам")
    axes[0, 0].legend(loc="lower right")
    axes[0, 1].legend()
    return fig


def plot_components(panel, results, code, origins):
    """Keep the forecast and signed contributions aligned within each window."""
    fig, axes = plt.subplots(2, len(origins), figsize=(14, 5.6), layout="constrained", squeeze=False)
    colors = ["#475569", "#c65c14", "#175cb3", "#96278d", "#898f18"]
    product = results.loc[results.StockCode.eq(code)]
    for column, origin in enumerate(origins):
        main, detail = axes[:, column]
        window = product.loc[product.origin.eq(origin)].sort_values("date")
        history = panel.loc[panel.index < origin, code].tail(21)
        main.plot(history.index, history, color="#94a3b8", label="История")
        main.plot(window.date, window.actual, color="#161c27", marker=".", label="Факт")
        main.plot(window.date, window[MODEL], color="#00796b", linewidth=2, label=MODEL)
        main.axvline(origin, color="0.5", linestyle=":", linewidth=1)
        main.set_title(f"{code}  ·  с {origin:%d.%m} по {window.date.max():%d.%m}")
        main.set_ylabel("Продажи, шт.")
        detail.axhline(0, color="0.7", linewidth=0.8)
        for name, label, color in zip(COMPONENTS, LABELS, colors):
            detail.plot(window.date, window[name], color=color, label=label,
                        linestyle="--" if name in ("level", "correction") else "-",
                        marker="." if name == "calendar" else None)
        detail.set(xlabel="Дата прогноза", ylabel="Вклад, шт.")
        for ax in (main, detail):
            ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=6))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
            ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8, loc="best")
    fig.legend(*axes[1, 0].get_legend_handles_labels(), loc="outside lower center", ncols=5)
    return fig
