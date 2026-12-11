"""Prepare and evaluate probabilistic daily forecasts for Online Retail."""

import logging
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from sales_data import PRODUCT_CODE, WEEKLY_PERIOD, positive_sales


QUANTILES = (0.10, 0.50, 0.90)
QUANTILE_COLUMNS = ("P10", "P50", "P90")
GROUPS = ("Редкие", "Умеренные", "Регулярные")
BASELINE = "Seasonal naive"
DEEPAR = "DeepAR"
PROPHET = "Prophet"


def build_daily_panel(raw):
    """Keep regular merchandise codes and mask days before the first sale."""
    calendar = raw.InvoiceDate.dt.normalize()
    dates = pd.date_range(
        calendar.min() + pd.Timedelta(days=1),
        calendar.max() - pd.Timedelta(days=1),
        freq="D",
        name="date",
    )
    sales = positive_sales(raw)
    codes = sales.StockCode.str.strip().str.upper()
    sale_dates = sales.InvoiceDate.dt.normalize()
    is_product = codes.str.fullmatch(r"[0-9]{5}[A-Z]*", na=False)
    daily = (
        sales.loc[is_product]
        .groupby([sale_dates[is_product], codes[is_product]])
        .Quantity.sum()
        .unstack(fill_value=0)
    )
    first_sales = daily.gt(0).idxmax()
    panel = daily.reindex(dates, fill_value=0).astype("float32")
    panel.columns.name = "StockCode"
    observed = dates.to_numpy()[:, None] >= first_sales.to_numpy()
    return panel.where(observed).dropna(axis=1, how="all")


def product_profile(panel, activity_cutoffs, spike_quantile):
    """Summarize activity and positive quantities over the supplied history."""
    active_days = panel.gt(0).sum()
    observed_days = panel.count()
    profile = pd.DataFrame(
        {
            "history_days": observed_days,
            "active_days": active_days,
            "active_share": active_days / observed_days,
            "mean_daily_units": panel.mean(),
            "spike_threshold": panel.where(panel.gt(0)).quantile(spike_quantile),
        }
    ).dropna(subset=["active_share"])
    profile["group"] = pd.cut(
        profile.active_share, [-np.inf, *activity_cutoffs, np.inf], labels=GROUPS
    )
    return profile


def example_products(profile, products_per_group):
    """Select products near the median activity of each train group."""
    examples = []
    for _, group in profile.groupby("group", observed=True, sort=True):
        distance = group.active_share.sub(group.active_share.median()).abs()
        chosen = distance.sort_values(kind="stable").head(products_per_group).index.tolist()
        if PRODUCT_CODE in group.index and PRODUCT_CODE not in chosen:
            chosen[-1] = PRODUCT_CODE
        examples.extend(chosen)
    return examples


def forecast_origins(dates, horizon, stride):
    """Return the first forecast date of each complete evaluation window."""
    complete_starts = max(0, len(dates) - horizon + 1)
    return dates[:complete_starts:stride]


def fit_seasonal_naive(history, horizon):
    """Estimate signed error quantiles by forecast week and target weekday."""
    offsets = {}
    for lag in range(WEEKLY_PERIOD, horizon + WEEKLY_PERIOD, WEEKLY_PERIOD):
        errors = history - history.shift(lag)
        for weekday, daily_errors in errors.groupby(errors.index.dayofweek):
            offsets[lag, weekday] = daily_errors.quantile(QUANTILES).T

    def predict(observed, dates):
        weekly_profile = observed.iloc[-WEEKLY_PERIOD:].to_numpy()
        values = []
        for step, date in enumerate(dates):
            week_lag = (step // WEEKLY_PERIOD + 1) * WEEKLY_PERIOD
            errors = offsets[week_lag, date.dayofweek].loc[observed.columns].to_numpy()
            values.append(weekly_profile[step % WEEKLY_PERIOD, :, None] + errors)
        return np.maximum(np.stack(values), 0)

    return predict


def _gluonts_dataset(panel):
    from gluonts.dataset.common import ListDataset

    data = []
    for code, series in panel.items():
        history = series.dropna()
        data.append({"item_id": str(code), "start": history.index[0], "target": history.to_numpy()})
    return ListDataset(data, freq="D")


def fit_deepar(history, horizon, settings, candidate, seed):
    """Train one recurrent network with a count distribution across products."""
    import torch
    from gluonts.torch import DeepAREstimator
    from gluonts.torch.distributions import NegativeBinomialOutput
    from lightning.pytorch import seed_everything

    torch.set_num_threads(settings["cpu_threads"])
    seed_everything(seed, verbose=False)
    estimator = DeepAREstimator(
        freq="D",
        prediction_length=horizon,
        context_length=candidate["context_length"],
        distr_output=NegativeBinomialOutput(),
        scaling=True,
        lags_seq=settings["lags_seq"],
        hidden_size=settings["hidden_size"],
        num_layers=settings["num_layers"],
        dropout_rate=settings["dropout_rate"],
        lr=settings["lr"],
        batch_size=settings["batch_size"],
        num_batches_per_epoch=settings["num_batches_per_epoch"],
        trainer_kwargs={
            "accelerator": "cpu",
            "max_epochs": settings["epochs"],
            "deterministic": True,
            "enable_progress_bar": False,
            "enable_model_summary": False,
            "logger": False,
        },
    )
    with TemporaryDirectory(prefix="dz4-deepar-") as training_dir:
        estimator.trainer_kwargs["default_root_dir"] = training_dir
        predictor = estimator.train(_gluonts_dataset(history))

    def predict(observed, dates):
        torch.manual_seed(seed + dates[0].toordinal())
        forecasts = predictor.predict(_gluonts_dataset(observed), num_samples=settings["num_samples"])
        quantiles = {}
        for forecast in forecasts:
            if forecast.start_date.to_timestamp() != dates[0]:
                raise ValueError(f"Неверная дата прогноза DeepAR для {forecast.item_id}.")
            quantiles[forecast.item_id] = np.column_stack(
                [forecast.quantile(q) for q in QUANTILES]
            )
        return np.stack([quantiles[code] for code in observed.columns], axis=1)

    return predict


def predict_prophet(observed, dates, settings, seed):
    """Fit local weekly Prophet models using history available at the origin."""
    from prophet import Prophet

    future = pd.DataFrame({"ds": dates})
    cmdstan_logger = logging.getLogger("cmdstanpy")
    old_level = cmdstan_logger.level
    random_state = np.random.get_state()
    cmdstan_logger.setLevel(logging.WARNING)
    np.random.seed(seed + dates[0].toordinal())
    paths = []
    try:
        for _, series in observed.items():
            history = series.dropna().rename_axis("ds").reset_index(name="y")
            model = Prophet(
                weekly_seasonality=True,
                yearly_seasonality=False,
                daily_seasonality=False,
                uncertainty_samples=settings["uncertainty_samples"],
                changepoint_prior_scale=settings["changepoint_prior_scale"],
            )
            model.fit(history, seed=seed)
            samples = model.predictive_samples(future)["yhat"]
            paths.append(np.quantile(np.maximum(samples, 0), QUANTILES, axis=1).T)
    finally:
        np.random.set_state(random_state)
        cmdstan_logger.setLevel(old_level)
    return np.stack(paths, axis=1)


def rolling_forecast(panel, origins, horizon, model, predict):
    """Provide only pre-origin history and align forecasts with dated facts."""
    results = []
    for origin in origins:
        dates = pd.date_range(origin, periods=horizon, freq="D", name="date")
        observed = panel.loc[panel.index < origin]
        actual = panel.loc[dates]
        values = predict(observed, dates)
        expected_shape = (len(dates), len(panel.columns), len(QUANTILES))
        if (
            values.shape != expected_shape
            or not np.isfinite(values).all()
            or (values < 0).any()
            or (np.diff(values, axis=-1) < 0).any()
            or actual.isna().any().any()
        ):
            raise ValueError(f"Некорректный прогноз или факт для {model} на {origin.date()}.")
        keys = pd.MultiIndex.from_product([dates, panel.columns])
        frame = pd.DataFrame(values.reshape(-1, len(QUANTILES)), index=keys, columns=QUANTILE_COLUMNS)
        frame["actual"] = actual.to_numpy().ravel()
        frame["origin"] = origin
        frame["model"] = model
        results.append(frame.reset_index())
    return pd.concat(results, ignore_index=True)


def forecast_errors(forecasts):
    """Compute one loss, coverage indicator and interval width per forecast."""
    errors = forecasts.actual.to_numpy()[:, None] - forecasts[list(QUANTILE_COLUMNS)].to_numpy()
    pinball = np.maximum(QUANTILES * errors, (np.asarray(QUANTILES) - 1) * errors)
    return pd.DataFrame(
        {
            "MAE": np.abs(errors[:, 1]),
            "Pinball P10": pinball[:, 0],
            "Pinball P50": pinball[:, 1],
            "Pinball P90": pinball[:, 2],
            "Coverage": forecasts.actual.between(forecasts.P10, forecasts.P90),
            "Width": forecasts.P90 - forecasts.P10,
        },
        index=forecasts.index,
    )


def summarize_errors(forecasts, by):
    """Average each metric over the same forecast instances within each group."""
    scores = forecast_errors(forecasts)
    grouped = forecasts[list(by)].join(scores).groupby(list(by), observed=True, sort=False)
    summary = grouped.mean()
    summary["N"] = grouped.size()
    return summary
