"""What was known, and when. Captures, late reports, and names that will not sit still."""
from __future__ import annotations

import polars as pl

from . import FIELDS


def revisions(captures: pl.DataFrame) -> dict:
    """The same vendor, the same day of trading, captured twice. What moved overnight?"""
    v = (
        captures.sort("sym", "date", "cap").group_by("sym", "date")
        .agg(pl.len().alias("n"), pl.col("cap").n_unique().alias("caps"),
             *[pl.col(c).first().alias(c + "_0") for c in [*FIELDS, "volume"]], *[pl.col(c).last().alias(c + "_1") for c in [*FIELDS, "volume"]])
        .filter(pl.col("caps") > 1)
    )
    moved = pl.any_horizontal([(pl.col(c + "_0") - pl.col(c + "_1")).abs() > 0.0055 for c in FIELDS])
    seen = (pl.col("volume_0") > 0) & (pl.col("volume_1") > 0)
    vol = seen & (pl.col("volume_0") != pl.col("volume_1"))
    vol1 = seen & ((pl.col("volume_1") / pl.col("volume_0") - 1).abs() > 0.01)
    v = v.with_columns(price=moved.fill_null(False), vol=vol.fill_null(False), vol1=vol1.fill_null(False))
    month = v.group_by(pl.col("date").dt.strftime("%Y-%m").alias("month")).agg(pl.len().alias("rows"), pl.sum("price", "vol", "vol1")).sort("month")
    return {"rows": v.height, "price": int(v["price"].sum()), "volume": int(v["vol"].sum()), "volume_1pct": int(v["vol1"].sum()), "months": month.to_dicts()}


def filing_lag(reports: pl.DataFrame) -> pl.DataFrame:
    """Days between the end of a period and the first day its numbers could be seen."""
    r = reports.with_columns(cap=pl.col("cap").str.to_date("%Y%m%d"), end=pl.col("end_date").str.to_date("%Y-%m-%d", strict=False))
    return (
        r.filter(pl.col("doc_type").is_in(["10-Q", "10-K"]) & (pl.col("amend") == "False"))
        .group_by("symbol", "end", "doc_type").agg(pl.col("cap").min())
        .with_columns(lag=(pl.col("cap") - pl.col("end")).dt.total_days())
        .filter(pl.col("lag").is_between(1, 200))
    )


def name_changes(names: dict[str, dict[str, str]]) -> pl.DataFrame:
    """Every time a ticker's company name changed between two captures, and whether it came back."""
    last: dict[str, str] = {}
    log = []
    for cap in sorted(names):
        for sym, name in names[cap].items():
            if sym in last and last[sym] != name:
                log.append((sym, cap, last[sym], name))
            last[sym] = name
    df = pl.DataFrame(log, schema=["sym", "cap", "before", "after"], orient="row")
    final = pl.DataFrame({"sym": list(last), "final": list(last.values())})
    back = {(s, a, b) for s, _, a, b in log}
    return df.join(final, on="sym").with_columns(
        reverted=pl.struct("sym", "before", "after").map_elements(lambda r: (r["sym"], r["after"], r["before"]) in back, return_dtype=pl.Boolean)
    )
