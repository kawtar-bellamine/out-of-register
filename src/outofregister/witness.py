"""How much is each vendor's word worth, and do two of them speak with one voice?"""
from __future__ import annotations

import math

import polars as pl

from . import FIELDS

VENDORS = ["yahoo", "google", "kaggle"]


def wide(k: pl.DataFrame, others: dict[str, pl.DataFrame], how: str = "left", ref: str = "kaggle") -> pl.DataFrame:
    """One row per symbol and day, every vendor at the reference level.

    `others` holds frames already aligned with the reference vendor by `align`,
    whose columns carry the suffix `_b`.
    """
    out = k.rename({c: f"{ref}_{c}" for c in [*FIELDS, "volume"]})
    for name, j in others.items():
        cols = [(pl.col(c + "_b") * pl.col("level")).alias(f"{name}_{c}") for c in FIELDS]
        out = out.join(
            j.select("sym", "date", *cols, pl.col("volume_b").alias(f"{name}_volume"), pl.col("level").alias(f"{name}_level")),
            on=["sym", "date"], how=how,
        )
    return out.sort("sym", "date")


def gap(a: str, b: str, field: str, w: pl.DataFrame) -> pl.Expr:
    """Distance between two vendors in cents, widened where a level above one magnifies rounding."""
    lv = [pl.col(f"{v}_level") for v in (a, b) if f"{v}_level" in w.columns]
    unit = 0.01 * pl.max_horizontal(pl.lit(1.0), *lv)
    return (pl.col(f"{a}_{field}") - pl.col(f"{b}_{field}")).abs() / unit


def odd_one_out(w: pl.DataFrame, tick: float = 1.1) -> pl.DataFrame:
    """With three vendors, count who stands alone against the two others, field by field."""
    rows = []
    for f in FIELDS:
        gk, gy, ky = (gap("google", "kaggle", f, w), gap("google", "yahoo", f, w), gap("kaggle", "yahoo", f, w))
        d = w.select(gk=gk, gy=gy, ky=ky).drop_nulls()
        rows.append({
            "field": f, "cells": d.height,
            "yahoo": d.filter((pl.col("gk") <= tick) & (pl.col("gy") > tick) & (pl.col("ky") > tick)).height,
            "google": d.filter((pl.col("ky") <= tick) & (pl.col("gy") > tick) & (pl.col("gk") > tick)).height,
            "kaggle": d.filter((pl.col("gy") <= tick) & (pl.col("ky") > tick) & (pl.col("gk") > tick)).height,
            "all_differ": d.filter((pl.col("gy") > tick) & (pl.col("ky") > tick) & (pl.col("gk") > tick)).height,
        })
    return pl.DataFrame(rows)


def outside_bar(w: pl.DataFrame, tick: float = 1.1) -> dict:
    """An opening price outside the day's own low and high is impossible.

    Keep the days on which all three vendors agree on low and high, and Google and
    Kaggle agree against Yahoo on the open. Which open breaks the bar?
    """
    agree = [gap(a, b, f, w) <= tick for f in ("low", "high") for a, b in (("google", "kaggle"), ("google", "yahoo"))]
    d = w.filter(pl.all_horizontal(agree) & (gap("google", "kaggle", "open", w) <= tick) & (gap("google", "yahoo", "open", w) > tick))
    out = lambda v: d.filter((pl.col(f"{v}_open") > pl.col("google_high") + 0.011) | (pl.col(f"{v}_open") < pl.col("google_low") - 0.011)).height  # noqa: E731
    return {"cases": d.height, "yahoo_impossible": out("yahoo"), "google_impossible": out("google")}


def three_cornered_hat(w: pl.DataFrame) -> dict:
    """Noise of each vendor's volume without a reference, as for three clocks.

    var(a-b) = var(a) + var(b) if the errors are independent. Three pairs give three
    unknowns. The spread is a robust one, so a few absurd days do not decide.
    """
    d = w.select([pl.col(f"{v}_volume").alias(v) for v in VENDORS]).drop_nulls().filter(pl.all_horizontal(pl.all() > 0))
    if d.height < 30:
        raise ValueError(f"only {d.height} days carry a volume from all three vendors")

    def var(a: str, b: str) -> float:
        x = (d[a] / d[b]).log()
        q = (x.quantile(0.95) - x.quantile(0.05)) / 3.29
        return float(q) ** 2
    y, g, k = VENDORS
    vyg, vyk, vgk = var(y, g), var(y, k), var(g, k)
    est = {y: (vyg + vyk - vgk) / 2, g: (vyg + vgk - vyk) / 2, k: (vyk + vgk - vyg) / 2}
    same = {f"{a}={b}": float((d[a] == d[b]).mean()) for a, b in ((g, k), (y, g), (y, k))}
    # Yahoo rounds volume to the hundred, so equality is also tested at that resolution
    r = d.with_columns((pl.all() / 100).round())
    near = {f"{a}={b}": float((r[a] == r[b]).mean()) for a, b in ((g, k), (y, g), (y, k))}
    return {
        "days": d.height, "identical_to_the_share": same, "identical_to_the_hundred": near,
        "noise_pct": {v: (100 * math.sqrt(e) if e > 0 else None) for v, e in est.items()},
        "pair_spread_pct": {"yahoo-google": 100 * math.sqrt(vyg), "yahoo-kaggle": 100 * math.sqrt(vyk), "google-kaggle": 100 * math.sqrt(vgk)},
    }
