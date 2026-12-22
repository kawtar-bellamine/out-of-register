"""Who is this ticker, really?

A ticker is a label, and labels move. The daily returns of a stock are its
fingerprint: two files describing the same company match almost every day, two
companies almost never do. Matching fingerprints across the whole market says
which company a vendor's ticker stands for. Company names are compared as text
separately, because names and prices sometimes tell opposite stories.
"""
from __future__ import annotations

import re

import polars as pl

MOVE = 0.004   # smaller daily moves are too common to identify anyone
STEP = 1e-4    # returns are compared in steps of one hundredth of a percent
NOISE = r"\b(the|inc|incorporated|corp|corporation|company|co|plc|ltd|limited|holdings?|group|class [a-z]|new|d b a|n v|s a|common stock)\b"


def returns(d: pl.DataFrame) -> pl.DataFrame:
    return (
        d.sort("sym", "date")
        .with_columns(r=pl.col("close").log().diff().over("sym"))
        .filter(pl.col("r").is_finite() & (pl.col("r").abs() > MOVE))
        .with_columns(bin=(pl.col("r") / STEP).round().cast(pl.Int32), period=pl.col("date").dt.truncate("1q"))
        .select("sym", "date", "period", "bin")
    )


def fingerprint(a: pl.DataFrame, b: pl.DataFrame) -> pl.DataFrame:
    """For each symbol of a and each quarter, the symbol of b sharing most daily returns.

    `share` is the part of the days on which the two returns are equal within two
    hundredths of a percent. Quarters are matched one at a time to keep memory flat.
    """
    left, right = returns(a), returns(b)
    out = []
    for period in left["period"].unique().sort():
        x, y = left.filter(pl.col("period") == period), right.filter(pl.col("period") == period)
        if y.is_empty():
            continue
        # neighbouring bins, so a value on a bin edge still meets its twin
        y = pl.concat([y.with_columns(pl.col("bin") + k) for k in (-1, 0, 1)])
        days = x.group_by("sym").agg(pl.len().alias("days"))
        out.append(
            x.join(y, on=["date", "bin"], suffix="_o")
            .group_by("sym", pl.col("sym_o").alias("match")).agg(pl.len().alias("hits"))
            .join(days, on="sym")
            .with_columns(period=pl.lit(period), share=pl.col("hits") / pl.col("days"), own=pl.col("sym") == pl.col("match"))
            .sort("sym", "share", "own", "match", descending=[False, True, True, False])
            .unique("sym", keep="first", maintain_order=True)
        )
    if not out:
        raise ValueError("the two files share no quarter, so no ticker can be identified")
    return pl.concat(out).sort("sym", "period")


def resolve(a: pl.DataFrame, b: pl.DataFrame, prints: pl.DataFrame, sure: float = 0.80) -> pl.DataFrame:
    """Give b's rows the symbols a uses, day by day, wherever the fingerprint is sure.

    When a change of ticker falls inside a quarter, both candidates are present for a
    few weeks. Each day keeps the one whose price is closest to a's.
    """
    pairs = prints.filter(pl.col("share") >= sure).select("sym", "match").unique()
    own = a.select("sym").unique().with_columns(match=pl.col("sym"))
    known = pairs.filter(pl.col("sym") != pl.col("match"))["sym"].unique()
    pairs = pl.concat([pairs, own.filter(~pl.col("sym").is_in(known.implode())), pairs.select("sym").unique().with_columns(match=pl.col("sym"))]).unique()
    cand = b.rename({"sym": "match"}).join(pairs, on="match")
    ref = a.select("sym", "date", pl.col("close").alias("_ref"))
    return (
        cand.join(ref, on=["sym", "date"])
        .with_columns(_d=(pl.col("close") / pl.col("_ref")).log().abs())
        .sort("sym", "date", "_d", "match").unique(["sym", "date"], keep="first", maintain_order=True)
        .drop("_d", "_ref").rename({"match": "label"})
    )


def normalise(name: str) -> str:
    s = re.sub(r"[^a-z0-9 ]", " ", name.lower().replace("&", " and "))
    s = re.sub(r"\s+", " ", s)
    s = re.sub(NOISE, " ", s)
    return re.sub(r"\s+", " ", s).strip()


def similarity(a: str, b: str) -> float:
    """Dice score on character trigrams of the normalised names."""
    def grams(s: str) -> set[str]:
        s = f"  {normalise(s)} "
        return {s[i:i + 3] for i in range(len(s) - 2)}
    x, y = grams(a), grams(b)
    return 2 * len(x & y) / (len(x) + len(y)) if x and y else 0.0
