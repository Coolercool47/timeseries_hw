"""Load Online Retail and build the sales series shared by the assignments."""

from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd


PRODUCT_CODE = "20727"
WEEKLY_PERIOD = 7
FREQUENCY_LABELS = {"daily": "Дни", "weekly": "Недели", "monthly": "Месяцы"}
DATA_PATH = Path(__file__).resolve().parent / "data" / "raw" / "Online Retail.xlsx"
DATA_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"


def load_online_retail(path=DATA_PATH):
    """Read the local workbook, downloading it from UCI on the first run."""
    path = Path(path)
    if not path.exists():
        with urlopen(DATA_URL, timeout=120) as response:
            with ZipFile(BytesIO(response.read())) as archive:
                workbook = archive.read(DATA_PATH.name)

        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            temporary_path = Path(temporary.name)
        try:
            temporary_path.write_bytes(workbook)
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)

    return pd.read_excel(
        path,
        engine="openpyxl",
        parse_dates=["InvoiceDate"],
        dtype={"InvoiceNo": "string", "StockCode": "string", "CustomerID": "string"},
    )


def cancelled_invoices(transactions):
    return transactions.InvoiceNo.str.upper().str.startswith("C", na=False)


def positive_sales(transactions):
    """Select paid, positive sales outside cancelled invoices."""
    return transactions.loc[
        transactions.Quantity.gt(0)
        & transactions.UnitPrice.gt(0)
        & ~cancelled_invoices(transactions)
    ]


class SalesData:
    """Hold source rows, selected sales and calendar aggregations for one product."""

    def __init__(self, raw, product_code=PRODUCT_CODE):
        self.raw = raw
        self.product = raw.loc[raw.StockCode.eq(product_code)].copy()
        self.cancelled = cancelled_invoices(self.product)
        self.sales = positive_sales(self.product).copy()
        self.tables = self._aggregate()

    def _aggregate(self):
        start = self.raw.InvoiceDate.min().normalize()
        end = self.raw.InvoiceDate.max().normalize()
        dates = pd.date_range(start, end, freq="D", name="date")
        daily = (
            self.sales.groupby(self.sales.InvoiceDate.dt.normalize())
            .agg(units=("Quantity", "sum"), rows=("Quantity", "size"))
            .reindex(dates, fill_value=0)
        )
        daily["full_period"] = (dates > start) & (dates < end)

        tables = {"daily": daily}
        for name, frequency, period in (
            ("weekly", "W-SUN", "W-SUN"),
            ("monthly", "MS", "M"),
        ):
            table = daily[["units", "rows"]].resample(frequency).sum()
            periods = table.index.to_period(period)
            table["full_period"] = (
                (periods.start_time > start) & (periods.end_time.normalize() < end)
            )
            tables[name] = table
        return tables

    def full_series(self, frequency):
        """Return a regularly indexed series with potentially incomplete edges removed."""
        table = self.tables[frequency]
        return table.loc[table.full_period, "units"].asfreq(table.index.freq).astype(float)
