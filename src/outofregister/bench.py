"""Plant known faults in clean rows and count verdicts: right, wrong, or withheld."""
from __future__ import annotations

import numpy as np
import polars as pl

from . import FIELDS
from .align import align
from .arbitrate import arbitrate
from .displace import displaced
from .witness import gap, wide

KINDS = {
    "future row": "the whole bar comes from 1 to 10 sessions later",
    "stale row": "the whole bar repeats the previous session",
    "decimal slip": "one price is ten times too large or too small",
    "swapped digits": "two neighbouring digits of one price are exchanged",
    "small nudge": "one price moves by 0.2% to 2%",
    "shared future row": "Google and Kaggle carry the same future bar",
    "shared nudge": "Google and Kaggle carry the same wrong price",
}


def swap_digits(x: float, rng: np.random.Generator) -> float:
    s = f"{x:.2f}"
    spots = [i for i in range(len(s) - 1) if s[i].isdigit() and s[i + 1].isdigit() and s[i] != s[i + 1] and not (i == 0 and s[1] == "0")]
    if not spots:
        return round(x * 1.09, 2)
    i = int(rng.choice(spots))
    return float(s[:i] + s[i + 1] + s[i] + s[i + 2:])


def plant(frames: dict[str, pl.DataFrame], rate: float, seed: int, kinds=None) -> tuple[dict[str, pl.DataFrame], pl.DataFrame]:
    """Return damaged copies and the list of planted cells. Frames share the same rows."""
    rng = np.random.default_rng(seed)
    kinds = list(kinds or KINDS)
    names = list(frames)
    keys = frames[names[0]].select("sym", "date").with_columns(ix=pl.int_range(pl.len()).over("sym"), n=pl.len().over("sym"))
    sym, ix, n, date = keys["sym"].to_numpy(), keys["ix"].to_numpy(), keys["n"].to_numpy(), keys["date"].to_list()
    val = {v: frames[v].select(FIELDS).to_numpy().copy() for v in names}
    src = {v: a.copy() for v, a in val.items()}
    rows = rng.choice(len(sym), int(rate * len(sym)), replace=False)
    log = []
    for r in rows:
        kind = str(rng.choice(kinds))
        if kind.startswith("shared"):
            victims = [v for v in ("google", "kaggle") if v in names]
            if len(victims) < 2:
                continue
        else:
            victims = [str(rng.choice(names))]
        if "row" in kind:
            step = -1 if kind == "stale row" else int(rng.integers(1, 11))
            if not 0 <= ix[r] + step < n[r]:
                continue
            for v in victims:
                val[v][r] = src[v][r + step]
        else:
            c = int(rng.integers(0, 4))
            base = src[victims[0]][r, c]
            if kind == "decimal slip":
                new = base * (10 if rng.random() < 0.5 else 0.1)
            elif kind == "swapped digits":
                new = swap_digits(base, rng)
            else:
                new = base * (1 + rng.choice([-1, 1]) * rng.uniform(0.002, 0.02))
            for v in victims:
                val[v][r, c] = round(new, 2)
        for c, f in enumerate(FIELDS):
            for v in victims:
                if abs(val[v][r, c] - src[v][r, c]) > 0.0115:
                    log.append((sym[r], date[r], f, v, kind))
    out = {v: frames[v].with_columns([pl.Series(f, val[v][:, c]) for c, f in enumerate(FIELDS)]) for v in names}
    truth = pl.DataFrame(log, schema=["sym", "date", "field", "victim", "kind"], orient="row")
    truth = truth.group_by("sym", "date", "field", "kind").agg(pl.col("victim").sort().str.join(","))
    return out, truth


def clean_rows(k: pl.DataFrame, others: dict[str, pl.DataFrame]) -> dict[str, pl.DataFrame]:
    """Rows on which every vendor agrees on every field, all at the reference level."""
    al = {v: align(k, o) for v, o in others.items()}
    w = wide(k, al, how="inner")
    names = ["kaggle", *others]
    w = w.filter(pl.all_horizontal([gap(a, b, f, w) <= 1.1 for i, a in enumerate(names) for b in names[i + 1:] for f in FIELDS]))
    return {v: w.select("sym", "date", *[pl.col(f"{v}_{f}").alias(f) for f in FIELDS], pl.col(f"{v}_volume").alias("volume")) for v in names}


def judge(frames: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Run the real pipeline on a set of frames and return its verdicts."""
    names = list(frames)
    k = frames["kaggle"]
    al = {v: align(k, frames[v]) for v in names[1:]}
    moved = {"kaggle": displaced(al["yahoo"]), "yahoo": displaced(align(frames["yahoo"], k))}
    if "google" in names:
        moved["google"] = displaced(align(frames["google"], frames["yahoo"]))
    return arbitrate(wide(k, al), names, moved)


def majority(frames: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """The usual rule: two against one, whoever the two are."""
    names = list(frames)
    w = wide(frames["kaggle"], {v: frames[v].rename({c: c + "_b" for c in [*FIELDS, "volume"]}).with_columns(level=pl.lit(1.0)) for v in names[1:]})
    out = []
    for f in FIELDS:
        for v in names:
            a, b = [o for o in names if o != v]
            x = w.filter((gap(a, b, f, w) <= 1.1) & (gap(v, a, f, w) > 1.1) & (gap(v, b, f, w) > 1.1))
            out.append(x.select("sym", "date", pl.lit(f).alias("field"), pl.lit(v).alias("blame"), pl.lit("majority").alias("why")))
    return pl.concat(out)


def score(truth: pl.DataFrame, verdicts: pl.DataFrame) -> pl.DataFrame:
    j = truth.join(verdicts.select("sym", "date", "field", "blame"), on=["sym", "date", "field"], how="left")
    guilty = pl.col("victim").str.split(",").list.contains(pl.col("blame"))
    j = j.with_columns(res=pl.when(pl.col("blame").is_null()).then(pl.lit("withheld")).when(guilty).then(pl.lit("right")).otherwise(pl.lit("wrong")))
    return j.group_by("kind").agg(
        pl.len().alias("cells"), *[(pl.col("res") == r).sum().alias(r) for r in ("right", "wrong", "withheld")],
    )


def run(frames: dict[str, pl.DataFrame], seeds: int = 5, rate: float = 0.03) -> pl.DataFrame:
    rows = []
    methods = {"evidence": judge} | ({"majority": majority} if len(frames) == 3 else {})
    kinds = [k for k in KINDS if len(frames) == 3 or not k.startswith("shared")]
    for seed in range(seeds):
        bad, truth = plant(frames, rate, seed, kinds)
        for name, fn in methods.items():
            v = fn(bad)
            rows.append(score(truth, v).with_columns(method=pl.lit(name)))
            stray = v.filter(pl.col("blame").is_not_null()).join(truth, on=["sym", "date", "field"], how="anti").height
            rows.append(pl.DataFrame({"kind": ["untouched cells blamed"], "cells": [bad["kaggle"].height * 4 - truth.height], "right": [0], "wrong": [stray], "withheld": [0], "method": [name]}).cast({"cells": pl.UInt32, "right": pl.UInt32, "wrong": pl.UInt32, "withheld": pl.UInt32}))
    return pl.concat(rows, how="diagonal_relaxed").group_by("method", "kind").agg(pl.sum("cells", "right", "wrong", "withheld")).sort("method", "kind")
