"""Build weekly sales hierarchies and reconcile forecasts with Bottom-Up and Top-Down."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from forecast_models import fit_and_forecast
from sales_analysis import format_dates


LEVELS = ("Суммарно", "Группа стран", "Страна")
TOTAL = "total"
MODELS = ("Holt", "CatBoost")
BASE = "Базовый"
BOTTOM_UP = "Bottom-Up"
TOP_DOWN = "Top-Down"


def _summing_matrix(nodes):
    leaves = nodes.index[nodes["level"].eq(LEVELS[-1])]
    summing = pd.DataFrame(0, index=nodes.index, columns=leaves)
    for leaf in leaves:
        node = leaf
        while pd.notna(node):
            summing.at[node, leaf] = 1
            node = nodes.at[node, "parent"]
    return summing


def build_weekly_hierarchy(sales, weeks, country_groups):
    """Aggregate one product's sales by country, country group and total."""
    countries = [country for group in country_groups.values() for country in group]
    if len(countries) != len(set(countries)):
        raise ValueError("Страна должна входить ровно в одну группу.")

    weekly = (
        sales.groupby([pd.Grouper(key="InvoiceDate", freq=weeks.freq), "Country"], dropna=False)
        .Quantity.sum().unstack(fill_value=0).reindex(weeks, fill_value=0)
    )
    observed = weekly.columns[weekly.sum(axis=0).gt(0)]
    missing = observed.difference(countries)
    if len(missing):
        raise ValueError(f"Страны без группы: {missing.tolist()}")

    records = [{"node": TOTAL, "parent": None, "level": LEVELS[0], "label": "Все страны"}]
    country_ids = {}
    for group, members in country_groups.items():
        group_id = f"group/{group}"
        records.append({"node": group_id, "parent": TOTAL, "level": LEVELS[1], "label": group})
        for country in members:
            country_id = f"country/{country}"
            country_ids[country] = country_id
            records.append({
                "node": country_id, "parent": group_id, "level": LEVELS[2], "label": country,
            })

    nodes = pd.DataFrame(records).set_index("node")
    summing = _summing_matrix(nodes)
    bottom = weekly.reindex(columns=countries, fill_value=0).rename(columns=country_ids)
    actual = bottom.dot(summing.T)
    return nodes, summing, actual


def forecast_nodes(train, validation, test_dates):
    """Fit the weekly models from assignment 2 independently at every node."""
    predictions = {model: {} for model in MODELS}
    for node in train:
        try:
            forecasts, _ = fit_and_forecast(
                "weekly", train[node], validation[node], test_dates, model_names=MODELS
            )
        except RuntimeError as exc:
            raise RuntimeError(f"Узел «{node}»: {exc}") from exc
        for model in MODELS:
            predictions[model][node] = forecasts[model]
    return {
        model: pd.DataFrame(columns, index=test_dates)
        for model, columns in predictions.items()
    }


def reconcile(base, summing, train):
    """Sum the leaf forecasts and split the total forecast by historical leaf shares."""
    shares = train.loc[:, summing.columns].sum(axis=0)
    total_train = shares.sum()
    if total_train <= 0:
        raise ValueError("Для Top-Down нужны положительные продажи на train.")

    bottom_up = base.loc[:, summing.columns].dot(summing.T)
    node_shares = summing.dot(shares / total_train)
    top_down = pd.DataFrame(
        np.outer(base[TOTAL], node_shares),
        index=base.index,
        columns=summing.index,
    )
    return {BASE: base, BOTTOM_UP: bottom_up, TOP_DOWN: top_down}


def coherence_errors(values, nodes):
    """Return the absolute parent–children gaps for each date and parent."""
    return pd.DataFrame({
        parent: values[parent].sub(values.loc[:, children.index].sum(axis=1)).abs()
        for parent, children in nodes.groupby("parent", sort=False)
    }, index=values.index)


def evaluate_hierarchy(actual, forecasts, nodes):
    """Compute MAE and WAPE by hierarchy level on the common test block."""
    level_tables = []
    actual_volume = actual.sum(axis=0)
    levels = nodes["level"]
    level_volume = actual_volume.groupby(levels, sort=False).sum()
    level_counts = levels.value_counts().reindex(level_volume.index)

    for model, methods in forecasts.items():
        for method, predicted in methods.items():
            if not predicted.index.equals(actual.index) or set(predicted.columns) != set(actual.columns):
                raise ValueError("Факт и прогноз должны содержать одни и те же даты и узлы.")
            errors = predicted.sub(actual).abs()
            node_error = errors.sum(axis=0).reindex(nodes.index)
            level_error = node_error.groupby(levels, sort=False).sum()
            level_tables.append(pd.DataFrame({
                "Модель": model,
                "Согласование": method,
                "Уровень": level_volume.index,
                "MAE": level_error / (len(actual) * level_counts),
                "WAPE, %": 100 * level_error.div(level_volume.where(level_volume.gt(0))),
            }))
    return pd.concat(level_tables, ignore_index=True)


def plot_forecast_comparison(history, test, forecasts, nodes, examples):
    """Plot one full-width panel per node, with the test boundary visible."""
    fig, axes = plt.subplots(len(examples), 1, figsize=(15, 4 * len(examples)), layout="constrained")
    colors = {BASE: "tab:orange", BOTTOM_UP: "tab:green", TOP_DOWN: "tab:red"}
    timeline = history.index.union(test.index)
    ticks = timeline[::2].union(test.index[-1:])
    for ax, (node, title) in zip(np.atleast_1d(axes), examples.items()):
        ax.plot(history.index, history[node], color="steelblue", label="История до теста")
        ax.plot(test.index, test[node], color="black", marker="o", linewidth=2, label="Факт на тесте")
        labels = {method: method for method in forecasts}
        if node == TOTAL:
            labels[BASE] = f"{BASE} / {TOP_DOWN}"
            del labels[TOP_DOWN]
        elif nodes.at[node, "level"] == LEVELS[-1]:
            labels[BASE] = f"{BASE} / {BOTTOM_UP}"
            del labels[BOTTOM_UP]
        for method, label in labels.items():
            ax.plot(
                test.index, forecasts[method][node],
                color=colors[method], linestyle="--", marker="s", markersize=4, label=label,
            )
        ax.axvline(test.index[0], color="gray", linestyle=":", label="Начало теста")
        ax.set_title(title, pad=29)
        ax.set_ylabel("Продажи, шт.")
        format_dates(ax, ticks, show_iso_week=False)
        ax.legend(
            loc="lower left", bbox_to_anchor=(0, 1.01),
            ncols=len(labels) + 3, fontsize=9, frameon=False,
        )
    return fig
