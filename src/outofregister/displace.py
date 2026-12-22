"""Rows that carry the right numbers under the wrong date.

A wrong row is searched for in the other vendor's own calendar, 120 sessions
either side. If all four prices are found on another day, the row is not noise:
it was filed under the wrong date. An offset of +1 means the row holds tomorrow.
"""
from __future__ import annotations

import polars as pl

from . import FIELDS

REACH = 120


def displaced(j: pl.DataFrame, suffix: str = "_b") -> pl.DataFrame:
    """Return the displaced rows of vendor a, given an aligned join with vendor b."""
    j = j.sort("sym", "date").with_columns(ix=pl.int_range(pl.len()).over("sym"))
    wrong = pl.sum_horizontal([(pl.col("gap_" + c).abs() > 1.1).cast(pl.Int8) for c in FIELDS])
    bad = j.with_columns(nbad=wrong).filter(pl.col("nbad") >= 2)
    other = j.select("sym", "ix", pl.col("date").alias("found"), "level", *[(pl.col(c + suffix) * pl.col("level")).alias("o_" + c) for c in FIELDS])
    reach = pl.DataFrame({"offset": [k for k in range(-REACH, REACH + 1) if k]}, schema={"offset": pl.Int64})
    pairs = (
        bad.select("sym", "date", "ix", *FIELDS, "volume").join(reach, how="cross")
        .with_columns(ix=pl.col("ix").cast(pl.Int64) + pl.col("offset"))
        .join(other.with_columns(pl.col("ix").cast(pl.Int64)), on=["sym", "ix"])
    )
    unit = pl.max_horizontal(pl.lit(1.0), pl.col("level"))
    hits = pl.sum_horizontal([((pl.col(c) - pl.col("o_" + c)).abs() <= 0.0052 * unit).cast(pl.Int8) for c in FIELDS])
    return (
        pairs.with_columns(hits=hits).filter(pl.col("hits") == len(FIELDS))
        .sort("sym", "date", pl.col("offset").abs(), "offset")
        .unique(["sym", "date"], keep="first", maintain_order=True)
        .select("sym", "date", "found", "offset")
    )


def repeats_next(a: pl.DataFrame) -> pl.DataFrame:
    """The same fault seen from inside one file: four prices identical to the next session."""
    s = a.sort("sym", "date")
    same = pl.all_horizontal([pl.col(c) == pl.col(c).shift(-1).over("sym") for c in FIELDS])
    return s.filter(same.fill_null(False) & (pl.col("high") > pl.col("low")) & (pl.col("volume") > 0)).select("sym", "date")
