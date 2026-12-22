"""Bring two vendors to the same price level before comparing them.

One vendor rewrites history after a stock split, the other keeps the price as it
traded. Their ratio is then a staircase. Each step is found from the data and
snapped to a simple fraction (1/7 for Apple in 2014). A symbol whose ratio never
settles is not a scaling problem: the two vendors are pricing different companies.
"""
from __future__ import annotations

from fractions import Fraction

import polars as pl

from . import FIELDS

TICK = 0.01
MIN_PLATEAU = 15      # days a ratio must hold to count as a level
SETTLED = 0.90        # share of days that must sit on a level


def snap(ratio: float) -> float:
    """1/7, 4, 0.98039 (a 2% stock dividend) are plausible corporate actions; keep others as measured."""
    for den in (1, 2, 3, 4, 5, 7, 10, 20, 21, 50, 51):
        f = Fraction(ratio).limit_denominator(den)
        if f > 0 and abs(float(f) / ratio - 1) < 2e-4:
            return float(f)
    return ratio


def align(a: pl.DataFrame, b: pl.DataFrame, suffix: str = "_b") -> pl.DataFrame:
    """Join a and b, rescale b to a's level, and measure the gap field by field.

    Adds `level` (a / b), `settled` (share of the symbol's days on a level) and, for
    each field, `gap_<field>` in units of a's cents.
    """
    j = a.join(b.select("sym", "date", *FIELDS, "volume"), on=["sym", "date"], suffix=suffix).sort("sym", "date")
    j = j.with_columns(_r=(pl.col("close") / pl.col("close" + suffix)).log())
    j = j.with_columns(_k=pl.col("_r").round(3))
    plate = (
        j.filter(pl.col("_r").is_finite())
        .group_by("sym", "_k").agg(pl.len().alias("n"), pl.col("_r").median().exp().alias("lvl"))
        .filter(pl.col("n") >= MIN_PLATEAU)
    )
    if plate.is_empty():
        plate = j.group_by("sym", "_k").agg(pl.len().alias("n"), pl.col("_r").median().exp().alias("lvl")).head(0)
    plate = plate.with_columns(lvl=pl.col("lvl").map_elements(snap, return_dtype=pl.Float64))
    j = j.join(plate.select("sym", "_k", "lvl"), on=["sym", "_k"], how="left").sort("sym", "date")
    j = j.with_columns(
        _f=pl.col("lvl").forward_fill().over("sym"),
        _g=pl.col("lvl").backward_fill().over("sym"),
        settled=pl.col("lvl").is_not_null().mean().over("sym"),
    ).with_columns(_f=pl.coalesce("_f", "_g"), _g=pl.coalesce("_g", "_f"))
    near_f = (pl.col("_r") - pl.col("_f").log()).abs() <= (pl.col("_r") - pl.col("_g").log()).abs()
    j = j.with_columns(level=pl.when(near_f).then("_f").otherwise("_g").fill_null(1.0))
    unit = TICK * pl.max_horizontal(pl.lit(1.0), pl.col("level"))
    return j.with_columns(
        *[((pl.col(c) - pl.col(c + suffix) * pl.col("level")) / unit).alias("gap_" + c) for c in FIELDS]
    ).drop("_r", "_k", "lvl", "_f", "_g")


def verdict(gap: str) -> pl.Expr:
    """Same (within rounding), one tick apart, or a real disagreement."""
    g = pl.col(gap).abs()
    return pl.when(g.is_null() | g.is_nan()).then(pl.lit("missing")).when(g <= 0.52).then(pl.lit("same")).when(g <= 1.1).then(pl.lit("tick")).otherwise(pl.lit("real"))


def levels(j: pl.DataFrame) -> pl.DataFrame:
    """The staircase: one row per symbol and level different from one."""
    return (
        j.filter((pl.col("level") - 1).abs() > 1e-3)
        .group_by("sym", "level").agg(pl.col("date").min().alias("first"), pl.col("date").max().alias("last"), pl.len().alias("days"))
        .sort("sym", "first")
    )
