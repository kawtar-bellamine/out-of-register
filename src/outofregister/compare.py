"""The same method on any two price files."""
from __future__ import annotations

import re
from pathlib import Path

import polars as pl

from . import FIELDS
from .align import SETTLED, align, levels
from .arbitrate import arbitrate, golden
from .displace import displaced
from .sources import read_vendor_csv
from .witness import wide


def _label(path: Path) -> str:
    return re.sub(r"\W+", "_", path.stem).strip("_").lower() or "file"


def compare(first: Path, second: Path, out: Path) -> dict:
    a, b = read_vendor_csv(first), read_vendor_csv(second)
    la, lb = _label(first), _label(second)
    if la == lb:
        la, lb = la + "_1", lb + "_2"
    if not a["sym"].is_in(b["sym"].unique().implode()).any():
        raise ValueError("the two files have no symbol in common")
    doubles = {n: int(d.select("sym", "date").is_duplicated().sum()) for n, d in ((la, a), (lb, b))}
    a, b = [d.unique(["sym", "date"], keep="last", maintain_order=True).sort("sym", "date") for d in (a, b)]
    j = align(a, b)
    if j.is_empty():
        raise ValueError("the two files share symbols but no day")
    short = j.group_by("sym").agg(pl.len().alias("days")).filter(pl.col("days") < 30)["sym"].to_list()
    unsettled = j.filter((pl.col("settled") < SETTLED) & ~pl.col("sym").is_in(short))["sym"].unique().sort().to_list()
    keep = ~pl.col("sym").is_in(unsettled)
    j = j.filter(keep)
    if j.is_empty():
        raise ValueError(f"no symbol settles on a price level, so these look like different companies: {', '.join(unsettled)}")
    back = align(b, a).filter(keep)
    moved = {la: displaced(j), lb: displaced(back)}
    w = wide(a.join(j.select("sym", "date"), on=["sym", "date"], how="semi"), {lb: j}, ref=la)
    d = arbitrate(w, [la, lb], moved, kin=[])
    g = golden(w, d, [la, lb])
    out.mkdir(parents=True, exist_ok=True)
    rounded = [pl.col(c).round(4) for c in (la, lb, "kept")]
    d.with_columns(rounded).write_csv(out / "disputes.csv")
    g.with_columns([pl.col(c).round(4) for c in FIELDS]).write_csv(out / "golden.csv")
    levels(j).write_csv(out / "levels.csv")
    return {
        "vendors": [la, lb], "rows": w.height, "symbols": w["sym"].n_unique(), "duplicates": doubles, "unsettled": unsettled, "short": sorted(short),
        "levels": levels(j).height, "cells": 4 * w.height, "disputed": d.height,
        "verdicts": d.group_by("why", "blame").len().sort("len", "why", descending=True).rows(),
    }
