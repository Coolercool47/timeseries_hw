"""Diagnostics and time-series plots used in the assignments."""

import warnings

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from scipy.signal import detrend
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, adfuller, kpss

from sales_data import FREQUENCY_LABELS, WEEKLY_PERIOD


def aggregation_summary(sales_data):
    return pd.DataFrame({
        FREQUENCY_LABELS[name]: {
            "Периодов": len(table),
            "Полных": int(table.full_period.sum()),
            "Без продаж": int(table.rows.eq(0).sum()),
            "Продано единиц": table.units.sum(),
        }
        for name, table in sales_data.tables.items()
    }).T


def data_quality(sales_data):
    product = sales_data.product
    daily = sales_data.tables["daily"]
    missing = product.isna().sum().to_frame("Пропусков")
    for column in product.columns:
        dates = product.loc[product[column].isna(), "InvoiceDate"]
        missing.loc[column, "Первая дата пропуска"] = dates.min()
        missing.loc[column, "Последняя дата пропуска"] = dates.max()

    calendar = pd.DataFrame(index=daily.index)
    calendar["any_operations"] = calendar.index.isin(sales_data.raw.InvoiceDate.dt.normalize())
    calendar["product_sales"] = daily.rows.gt(0)
    checks = pd.Series({
        "Дубликатов строк товара": int(product.duplicated().sum()),
        "NaN в дневном ряду": int(daily.units.isna().sum()),
        "Дней без операций во всём датасете": int((~calendar.any_operations).sum()),
        "Дней с операциями, но без продаж товара": int(
            (calendar.any_operations & ~calendar.product_sales).sum()
        ),
    })
    return missing, checks, calendar


def upper_iqr_limit(values):
    q1, q3 = values.quantile([0.25, 0.75])
    return q3 + 1.5 * (q3 - q1)


def sales_outliers(sales_data):
    result = {}
    for frequency in ("daily", "weekly"):
        table = sales_data.tables[frequency]
        limit = upper_iqr_limit(sales_data.full_series(frequency))
        result[frequency] = (limit, table.loc[table.units.gt(limit)])
    return result


def descriptive_statistics(sales_data):
    result = {}
    for frequency, label in FREQUENCY_LABELS.items():
        values = sales_data.full_series(frequency)
        stats = values.agg(["count", "mean", "median", "std", "min", "max"])
        stats["CV"] = stats["std"] / stats["mean"] if stats["mean"] else float("nan")
        stats["zero_pct"] = values.eq(0).mean() * 100
        result[label] = stats
    return pd.DataFrame(result).T


def weekly_profile(daily):
    weekday_means = daily.groupby(daily.index.day_of_week).mean().rename(
        index=dict(enumerate(["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]))
    )
    without_trend = detrend(daily.to_numpy(), type="linear")
    return weekday_means, without_trend


def decompose_daily(daily):
    result = STL(daily, period=WEEKLY_PERIOD, seasonal=13, trend=29, robust=True).fit()
    return pd.DataFrame({
        "Продажи": daily,
        "Тренд": result.trend,
        "Недельная компонента": result.seasonal,
        "Остаток": result.resid,
    })


def check_stationarity(daily):
    difference = daily.diff(WEEKLY_PERIOD).iloc[WEEKLY_PERIOD:]
    rows = []
    for name, values in [("Исходный", daily), ("Разность 7", difference)]:
        a_stat, a_p, a_lags, _, _, _ = adfuller(
            values, regression="c", autolag="AIC", result_object=False
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InterpolationWarning)
            k_stat, k_p, k_lags, critical = kpss(
                values, regression="c", nlags=2 * WEEKLY_PERIOD, result_object=False
            )
        if k_stat > critical["1%"]:
            k_label = "< 0.01"
        elif k_stat < critical["10%"]:
            k_label = "> 0.10"
        else:
            k_label = f"{k_p:.4f}"
        rows.extend([
            [name, "ADF", len(values), a_stat, f"{a_p:.4g}", a_lags],
            [name, "KPSS", len(values), k_stat, k_label, k_lags],
        ])
    columns = ["Ряд", "Тест", "N", "Статистика", "p-value", "Лаги"]
    return difference, pd.DataFrame(rows, columns=columns)


def format_dates(ax, weeks=None, *, show_iso_week=True):
    """Use the same calendar labels across analysis and forecast plots."""
    if weeks is None:
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m.%Y"))
        ax.set_xlabel("Дата")
    elif show_iso_week:
        ax.set_xticks(weeks, [f"{date:%d.%m.%Y}\nнед. {date.isocalendar().week:02d}" for date in weeks])
        ax.set_xlabel("Воскресенье / номер недели ISO")
    else:
        ax.set_xticks(weeks, [f"{date:%d.%m}" for date in weeks])
        ax.set_xlabel("Неделя, воскресенье")
    ax.tick_params(axis="x", labelrotation=45, labelsize=9)
    ax.grid(alpha=0.2)
    ax.margins(x=0.015)


def plot_rolling_statistics(values, label, unit, level_title, spread_title, zero_line=False):
    window = 4 * WEEKLY_PERIOD
    rolling = values.rolling(window, min_periods=window)
    fig, (level, spread) = plt.subplots(2, 1, figsize=(16, 7), layout="constrained")
    level.plot(values.index, values, alpha=0.4, label=label)
    level.plot(values.index, rolling.mean(), color="tab:red", label=f"Среднее за {window} дней")
    if zero_line:
        level.axhline(0, color="grey", linewidth=0.7)
    level.set(title=level_title, ylabel=unit)

    spread.plot(
        values.index, rolling.std(), color="tab:purple",
        label=f"Стандартное отклонение за {window} дней",
    )
    spread.set(title=spread_title, ylabel="Стандартное отклонение, шт.")
    for ax in (level, spread):
        format_dates(ax)
        ax.legend()
    return fig
