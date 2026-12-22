"""A small simulated market. Every number here is invented."""
import datetime as dt

import numpy as np
import polars as pl


def simulate(symbols=("AAA", "BBB"), days=160, seed=0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    dates, d = [], dt.date(2020, 1, 1)
    while len(dates) < days:
        if d.weekday() < 5:
            dates.append(d)
        d += dt.timedelta(1)
    out = []
    for s in symbols:
        close = 80 * np.exp(np.cumsum(rng.normal(0, 0.015, days)))
        open_ = close * np.exp(rng.normal(0, 0.006, days))
        high = np.maximum(open_, close) * (1 + rng.uniform(0.001, 0.012, days))
        low = np.minimum(open_, close) * (1 - rng.uniform(0.001, 0.012, days))
        out.append(pl.DataFrame({"sym": [s] * days, "date": dates, "open": open_.round(2), "high": high.round(2), "low": low.round(2),
                                 "close": close.round(2), "volume": rng.integers(1e5, 9e6, days).astype(float)}))
    return pl.concat(out)


def put(df: pl.DataFrame, sym: str, i: int, **values) -> pl.DataFrame:
    """Overwrite some fields of the i-th day of a symbol."""
    day = df.filter(pl.col("sym") == sym)["date"][i]
    here = (pl.col("sym") == sym) & (pl.col("date") == day)
    return df.with_columns([pl.when(here).then(pl.lit(v)).otherwise(pl.col(k)).alias(k) for k, v in values.items()])


def row(df: pl.DataFrame, sym: str, i: int) -> dict:
    return df.filter(pl.col("sym") == sym).row(i, named=True)
