"""What bad rows do to a study that nobody suspects.

The study is deliberately simple: does today's return rank tomorrow's? The answer for
large US stocks is close to nothing. If the signal comes from a file whose rows hold
the future, the study finds something. This is a measurement of the damage, not a
trading strategy, and it includes no cost of trading.
"""
from __future__ import annotations

import polars as pl


def daily_ic(signal: pl.DataFrame, outcome: pl.DataFrame) -> pl.DataFrame:
    """Rank correlation, each day, between a vendor's return today and the outcome tomorrow."""
    s = signal.sort("sym", "date").with_columns(x=(pl.col("close") / pl.col("close").shift(1).over("sym")).log()).select("sym", "date", "x")
    o = outcome.sort("sym", "date").with_columns(z=(pl.col("close").shift(-1).over("sym") / pl.col("close")).log()).select("sym", "date", "z")
    j = s.join(o, on=["sym", "date"]).filter(pl.col("x").is_finite() & pl.col("z").is_finite() & (pl.col("x").abs() < 0.5) & (pl.col("z").abs() < 0.5))
    return j.group_by("date").agg(pl.corr("x", "z", method="spearman").alias("ic"), pl.len().alias("names")).filter(pl.col("names") >= 50).sort("date")
